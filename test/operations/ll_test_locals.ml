(** A node asked for in both [~locals] and [~never_virtual] is [Local], by every route that takes
    the two and in either order (gh-ocannl-3222): over the stack threshold, where [~never_virtual]
    alone leaves it on the device. A request the [Local] seed contradicts is refused by name. *)

open Base
open Verdict.Claims
module L = Ll_test
module LL = Ir.Low_level
module Tn = Ir.Tnode
module Asgns = Assignments

let limit = 16384
let () = Utils.state_config ~key:"stack_threshold_in_bytes" ~data:(Int.to_string limit)

(* Single-precision cells, one more than fill the threshold. *)
let n = (limit / Ir.Ops.prec_in_bytes Ir.Ops.single) + 1
let node = L.node_factory ~first_id:3_166_000 ~dims:[| 1 |] ()

(* [scratch[i] = 1 + i; out[j] = scratch[j] * 2] *)
let program label =
  let scratch = node ~dims:[| n |] (label ^ "_scratch")
  and out = node ~dims:[| n |] (label ^ "_out") in
  let i = L.sym () and j = L.sym () in
  let llc =
    L.seq
      (L.loop_n i n (L.set_at scratch (L.iter i) (L.tick i)))
      (L.loop_n j n (L.set_at out (L.iter j) (L.mul (L.get scratch [| L.iter j |]) (L.c 2.))))
  in
  (scratch, out, llc)

(* [program] with the scratch declared a slice, whose storage requests the admission defers until
   the views are resolved. It has none here, so they land on the slice itself. *)
let slice_program label =
  let parent = node ~dims:[| 2; n |] (label ^ "_parent") in
  let batch, _ = Ir.Indexing.get_static_symbol ~static_range:2 Ir.Indexing.Empty in
  let scratch =
    Tn.Create.node ~slice_of:(parent, batch) (Tn.Specified Ir.Ops.single) ~id:3_166_900
      ~label:(Tn.Label.of_string (label ^ "_scratch"))
      ~unpadded_dims:(lazy [| n |])
      ~padding:(lazy None)
      ()
  in
  let i = L.sym () in
  (scratch, L.loop_n i n (L.set_at scratch (L.iter i) (L.tick i)))

let decision (ctx : LL.optimize_ctx) tn = Tn.Placements.seal_node ctx.placements tn
let is_local ctx tn = Tn.equal_decision (decision ctx tn) Tn.Local
let on_device ctx tn = Tn.equal_decision (decision ctx tn) Tn.On_device

let refusal f =
  match f () with
  | _ -> None
  | exception (Invalid_argument msg | Utils.User_error msg) ->
      Stdio.eprintf "%s (not part of the golden)\n%!" msg;
      Some msg

let names msg parts =
  Option.exists msg ~f:(fun msg ->
      List.for_all parts ~f:(fun substring -> String.is_substring msg ~substring))

(* A case each, so that one unexpected refusal does not hide the others' claims. *)
let () =
  case "optimize" (fun () ->
      let scratch, out, llc = program "over" in
      let optimized ?locals ?never_virtual name =
        (L.optimize ~requests:(L.stored out) ?locals ?never_virtual ~name llc).optimize_ctx
      in
      let both = [ scratch ] in
      p "(control) over the threshold ~never_virtual alone leaves the node on the device"
        (on_device (optimized ~never_virtual:both "ltl_never_virtual") scratch);
      p "(control) over the threshold ~locals alone makes it Local"
        (is_local (optimized ~locals:both "ltl_locals") scratch);
      p "optimize: over the threshold both together make it Local"
        (is_local (optimized ~locals:both ~never_virtual:both "ltl_both") scratch));
  case "admit" (fun () ->
      let scratch = node ~dims:[| n |] "admit_scratch" in
      let seeds = [ scratch ] in
      p "admit: both together make the node Local"
        (is_local (L.admit ~locals:seeds ~never_virtual:seeds (LL.empty_optimize_ctx ())) scratch);
      (* [admit] lists its seeds in one order, so the other is given to the admission it calls. *)
      let admitted seeds =
        let ctx = LL.empty_optimize_ctx () in
        let prov = Tn.Site "3222:test-setup" in
        {
          ctx with
          placements =
            Tn.Placements.admit_computation ctx.placements ~requests:[]
              ~seed_proposals:(List.map seeds ~f:(fun seed -> (scratch, seed, prov)))
              ~resolve_slices:Fn.id;
        }
      in
      p "admission: Local then Never_virtual is Local"
        (is_local (admitted [ `Local; `Never_virtual ]) scratch);
      p "admission: Never_virtual then Local is Local"
        (is_local (admitted [ `Never_virtual; `Local ]) scratch));
  case "with_scratch_proposals" (fun () ->
      let scratch = node ~dims:[| n |] "comp_scratch" in
      let local = L.with_scratch_proposals ~locals:[ scratch ]
      and never_virtual = L.with_scratch_proposals ~never_virtual:[ scratch ] in
      let resolves_local comp =
        let resolved = Asgns.resolve_comp (LL.empty_optimize_ctx ()) comp in
        Tn.equal_decision
          (Tn.Placements.seal_node (Asgns.resolved_placements resolved) scratch)
          Tn.Local
      in
      let empty = Asgns.empty_comp in
      p "(control) with_scratch_proposals: ~never_virtual alone is not Local"
        (not (resolves_local (never_virtual empty)));
      p "with_scratch_proposals: both in one call make the node Local"
        (resolves_local
           (L.with_scratch_proposals ~locals:[ scratch ] ~never_virtual:[ scratch ] empty));
      p "with_scratch_proposals: ~locals then ~never_virtual is Local"
        (resolves_local (never_virtual (local empty)));
      p "with_scratch_proposals: ~never_virtual then ~locals is Local"
        (resolves_local (local (never_virtual empty)));
      p "sequence: a ~locals member before a ~never_virtual one is Local"
        (resolves_local (Asgns.sequence [ local empty; never_virtual empty ]));
      p "sequence: a ~never_virtual member before a ~locals one is Local"
        (resolves_local (Asgns.sequence [ never_virtual empty; local empty ])));
  case "refusals" (fun () ->
      let refused ~requests name =
        let scratch, out, llc = program name in
        refusal (fun () ->
            L.optimize
              ~requests:(requests scratch @ L.stored out)
              ~locals:[ scratch ] ~never_virtual:[ scratch ] ~name:("ltl_" ^ name) llc)
      in
      p "a node required virtual is refused, naming the node and both placements"
        (names (refused ~requests:L.inlined "inlined") [ "inlined_scratch"; "Virtual"; "Local" ]);
      p "an observed node is refused, naming the node and both requests"
        (names
           (refused ~requests:(fun tn -> [ (tn, Tn.Observe) ]) "observed")
           [ "observed_scratch"; "observable"; "Local" ]);
      let scratch, llc = slice_program "slice" in
      let materialized = [ (scratch, Tn.Materialize) ] and seeds = [ scratch ] in
      let both = [ "slice_scratch"; "Local"; "On_device" ] in
      p "optimize: a slice whose Materialize is deferred is refused, naming the node and both"
        (names
           (refusal (fun () ->
                L.optimize ~requests:materialized ~locals:seeds ~never_virtual:seeds
                  ~name:"ltl_slice" llc))
           both);
      p "admit: the same slice is refused, asked to be stored"
        (names
           (refusal (fun () ->
                L.admit ~requests:(L.stored scratch) ~locals:seeds (LL.empty_optimize_ctx ())))
           both))
