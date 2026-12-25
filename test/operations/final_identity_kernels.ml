(* What a final identity says of the kernels a schedule gave (ahrefs/ocannl#1000 §4). It is read off
   the segments the backend recorded for code generation, so every program here is compiled, on the
   ambient backend, and none is linked.

   What a fission's promotion does to aliasing depends on where it cuts, so the cache key says
   nothing of it: programs that only a cut tells apart share one, and the final identity decides
   whether a cached winner is theirs. [view] is an observable virtual node whose replay reads
   buffers: once it can be replayed they are kept from the liveness planner. A scratch node it reads
   blocks that replay, whichever kernel holds the scratch, so one kernel alone cannot answer. *)

open Base
open Verdict.Claims
open Ll_test
module Tn = Ir.Tnode
module LL = Ir.Low_level
module SC = Ir.Schedule_cache
module Sched = Ir.Schedule

let n = 4
let site = Tn.Site "1000:test-spelling"

(* Every program builds its own nodes: an identity is of the kernels, not of the nodes' names. *)
let fresh_nodes =
  let next = ref 1_000_800 in
  fun () ->
    next := !next + 10;
    node_factory ~first_id:!next ~dims:[| n |] ()

(* The settings a seal and the planner read here, stated so that no ambient one decides a claim. *)
let () =
  List.iter
    [ ("stack_threshold_in_bytes", "16384"); ("buffer_aliasing", "false") ]
    ~f:(fun (key, data) -> Utils.state_config ~key ~data)

let with_aliasing f = Utils.with_stated_config [ ("buffer_aliasing", "true") ] f

type compiled = { identity : SC.final_identity; segments : LL.sealed_routine list }

(* The kernels of a plan that cuts the program's top-level loops, or of the program whole. *)
let compile =
  let ordinal = ref 0 in
  fun ?plan (opt : LL.optimized) ->
    Int.incr ordinal;
    let lowered_transform opt =
      match plan with
      | None -> LL.Scheduled.whole opt
      | Some plan ->
          let result =
            Sched.or_raise_transform
              (Sched.replay_result
                 ~plan:(List.map plan ~f:(fun units -> (`Solo, units)))
                 ~schedule:(fun _ _ -> Ok (Some []))
                 ~preset:(fun _ -> Ok [])
                 ~zero_sched:(fun _ -> [])
                 ~static_indices:[] opt)
          in
          result.scheduled
    in
    let lowering = Context.lowering_as_written ~name:(Printf.sprintf "fik_%d" !ordinal) opt in
    let code =
      Context.compile_lowered ~kernels_transform:lowered_transform (Lazy.force base_ctx) lowering
    in
    let segments = Context.code_segments code in
    { identity = SC.final_identity ~static_indices:[] segments; segments }

let accepts ~stored ~by =
  Result.is_ok (SC.check_final_identity ~recorded:stored.identity ~found:by.identity)

(* The backend registers its candidates on every kernel alike. *)
let aliased compiled tn =
  List.map compiled.segments ~f:(fun seg -> Set.mem seg.LL.optimize_ctx.LL.alias_candidates tn)
  |> List.all_equal ~equal:Bool.equal
  |> Option.value_exn ~message:"the kernels disagree, or there are none"

type program = {
  joined : bool;  (** The scratch is written and read in one loop, which no fission cuts. *)
  apart : bool;  (** The scratch and [mid] are read by statements of their own. *)
  mid_as : Tn.memory_mode;
  reads_mid : bool;
  observe_mid : bool;
}

let program { joined; apart; mid_as; reads_mid; observe_mid } =
  let node = fresh_nodes () in
  let x = node "fik_x" and mid = node "fik_mid" and scratch = node "fik_scratch" in
  let out = node "fik_out" and out2 = node "fik_out2" and view = node "fik_view" in
  let declare tn mode = Tn.update_memory_mode tn mode site in
  List.iter [ x; out; out2 ] ~f:(fun tn -> declare tn Tn.On_device);
  declare mid mid_as;
  (* Only a constraint: the compile's one seal makes it scratch, by its size. *)
  declare scratch (if apart then Tn.Never_virtual else Tn.Local);
  declare view Tn.Virtual;
  let copy source target k =
    let i = sym () in
    loop_n i n (set target [| iter i |] (add (get source [| iter i |]) (c k)))
  in
  let fill at = set scratch [| iter at |] (add (get x [| iter at |]) (c 3.)) in
  let use at = set out [| iter at |] (add (get mid [| iter at |]) (get scratch [| iter at |])) in
  let k = sym () in
  let rest =
    if apart then seq (copy mid out 2.) (seq (copy x scratch 3.) (copy scratch out2 4.))
    else if joined then loop_n k n (seq (fill k) (use k))
    else
      let j = sym () in
      seq (loop_n j n (fill j)) (loop_n k n (use k))
  in
  let opt = optimize ~name:"fik" ~dump:false (seq (copy x mid 1.) rest) in
  let v = sym () in
  let read = get scratch [| iter v |] in
  let read = if reads_mid then add read (get mid [| iter v |]) else read in
  let octx = opt.LL.optimize_ctx in
  let computations =
    Map.set octx.LL.computations ~key:view ~data:[ (None, loop_n v n (set view [| iter v |] read)) ]
  in
  Tn.set_observable view;
  if observe_mid then Tn.set_observable mid;
  (mid, { opt with LL.optimize_ctx = { octx with LL.computations } })

let base =
  { joined = false; apart = false; mid_as = Tn.Local; reads_mid = false; observe_mid = false }

(* [aliases]: whether the backend may alias [mid] in each. *)
let check what ~plan ~aliases ~accepted one other =
  let mid, one = program one and mid', other = program other in
  let key opt = SC.digest (SC.canonicalize opt) in
  with_aliasing (fun () ->
      p (what ^ ": the programs share a key") (String.equal (key one) (key other));
      let stored = compile ~plan one and by = compile ~plan other in
      p
        (what ^ ": (premise) which kernels may alias the node")
        (Poly.equal (aliased stored mid, aliased by mid') aliases);
      p
        (what
        ^ if accepted then ": they share a winner" else ": a winner of one is refused to the other"
        )
        (Bool.equal accepted (accepts ~stored ~by)));
  p
    (what ^ ": without buffer_aliasing they share a winner")
    (accepts ~stored:(compile ~plan one) ~by:(compile ~plan other))

let () =
  check "a cut that promotes the observed node" ~plan:[ 1; 2 ] ~aliases:(true, false)
    ~accepted:false base { base with observe_mid = true };
  check "a cut that promotes one of two scratch nodes" ~plan:[ 1; 2 ] ~aliases:(true, false)
    ~accepted:false { base with reads_mid = true }
    { base with reads_mid = true; observe_mid = true };
  check "a cut that promotes neither" ~plan:[ 3 ] ~aliases:(false, false) ~accepted:true base
    { base with observe_mid = true };
  let inseparable = { base with joined = true; mid_as = Tn.On_device } in
  check "scratch that no cut separates" ~plan:[ 1; 1 ] ~aliases:(true, true) ~accepted:true
    inseparable
    { inseparable with reads_mid = true };
  (* The scratch lives in a kernel that never touches [mid], and is scratch only by the seal of the
     whole routine: asked alone, the kernels of [mid] take [view] for replayable, whose reads they
     then keep from the planner. *)
  let apart = { base with apart = true } in
  check "scratch in another kernel, the node observed" ~plan:[ 1; 1; 2 ] ~aliases:(true, false)
    ~accepted:false { apart with reads_mid = true }
    { apart with reads_mid = true; observe_mid = true };
  check "scratch in another kernel, the node read by the view" ~plan:[ 1; 1; 2 ]
    ~aliases:(true, true) ~accepted:true apart { apart with reads_mid = true }

let whole p = compile ~plan:[ 3 ] (snd (program p))

let () =
  let stored = whole base in
  p "a final identity says where each node lives"
    (not (accepts ~stored ~by:(whole { base with mid_as = Tn.On_device })));
  p_all "an entry that records no identity is refused, even against another such"
    [ stored.identity; SC.unrecorded ] ~f:(fun found ->
      Result.is_error (SC.check_final_identity ~recorded:SC.unrecorded ~found))

(* An earlier routine committed the scratch, or this compile's seal made it: a schedule could do
   different things with the two, and has none left to do. *)
let () =
  let mid, opt = program { base with mid_as = Tn.Never_virtual } in
  let committed =
    LL.with_placements opt
      (Tn.Placements.commit (LL.place opt.LL.optimize_ctx mid Tn.Local site).LL.placements)
  in
  let key opt = SC.digest (SC.canonicalize opt) in
  p "premise: a Local the lineage committed has its own key"
    (not (String.equal (key opt) (key committed)));
  p "but no final identity of its own: what a schedule could still do is no part of the kernels"
    (accepts ~stored:(compile opt) ~by:(compile committed))
