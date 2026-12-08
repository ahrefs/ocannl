(* gh-ocannl-2625: a schedule probe runs its transform on {!Ir.Low_level.hermetic_copy}, which
   copies the traced-store TABLE but shares its records with the code probed. The probes leave that
   code's records as they were only because a schedule transform writes the record of no node except
   one it minted in the same application -- the invariant stated beside [hermetic_copy] in
   low_level.mli.

   Two legs, each over code lowered as a compile would hand it to its transform, each snapshotting
   every traced record before its probes and reading them again after. The first runs the
   split-reduce search's probes over a bias gradient [for b, s, o: g[o] += dy[b,s,o]]:
   [Autotune.split_reduce_sites] (which runs the split and its interchanges on hermetic copies),
   then [Sched.schedule_legality] and [Sched.op_legality] over the site's prelude, and the prelude
   applied to a hermetic copy, which mints the partials' record in the copy only. The second runs
   the probes of a [Split_reduce] of an embedding gradient's scatter (the gh-466 form), which WRITES
   the record of the partials it mints ([zeroed_out]): [Sched.split_reduce_hoist],
   [Sched.op_legality], [Sched.schedule_legality], and the op applied to a hermetic copy.

   Discriminating: each leg's applied copy holds the partials' minted record, which the probed code
   does not, and the second leg's reads [zeroed_out]. Isolation: after the probes, the probed code's
   store holds the same nodes and every record reads as before them; a transform writing an existing
   node's record would move one, through whichever copy it wrote. The verdicts the probes return are
   not this test's business. Not covered: the other two record-writing transforms, [Stage]'s packed
   tile ([read_only]) and the scatter-mask rewrite -- the invariant holds there by reading.
   Structural only: nothing here runs. *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
module LL = Ir.Low_level
module Sched = Ir.Schedule
open Verdict.Claims

let named name (comp : Ir.Assignments.comp) : Ir.Assignments.comp =
  { comp with asgns = Ir.Assignments.Block_comment (name, comp.asgns) }

(* The lowered code of [comp] as a compile hands it to its transform, without linking anything. *)
let capture ?(ctx = Context.auto ()) comp =
  Context.lowered_transform_input (Context.lowered (Context.lower ctx comp Ir.Indexing.Empty))

(* A record as it reads, its node left out: every copy shares the node, record-level copies
   included, so the node is not what the invariant is about. *)
let placeholder =
  Ir.Tnode.create (Ir.Tnode.Specified Ir.Ops.single) ~id:262_500_000 ~label:[ "pri" ]
    ~unpadded_dims:(lazy [| 1 |])
    ~padding:(lazy None)
    ()

let reading (r : LL.traced_array) =
  Sexp.to_string (LL.sexp_of_traced_array { r with LL.tn = placeholder })

let records (store : LL.traced_store) =
  Hashtbl.to_alist store
  |> List.map ~f:(fun (tn, r) -> (tn.Ir.Tnode.uid, reading r))
  |> List.sort ~compare:(fun (a, _) (b, _) -> Int.compare a b)

let is_partials (tn : Ir.Tnode.t) = List.mem tn.Ir.Tnode.label "partials" ~equal:String.equal

(* [probes opt] runs a leg's probes on [opt] and returns its op(s) applied to a hermetic copy;
   [minted_ok] is what the partials' record minted in that copy must show. *)
let leg ~name ~minted_ok (opt : LL.optimized) ~probes =
  let before = records opt.LL.traced_store in
  let applied : LL.optimized = probes opt in
  let minted =
    Hashtbl.to_alist applied.LL.traced_store
    |> List.filter ~f:(fun (tn, _) -> not (Hashtbl.mem opt.LL.traced_store tn))
  in
  p_exists (name ^ ": the applied copy holds the partials' record, minted there") minted
    ~f:(fun (tn, r) -> is_partials tn && minted_ok r);
  let after = records opt.LL.traced_store in
  p
    (name ^ ": the probed code's store holds the same nodes after the probes")
    (List.equal Int.equal (List.map before ~f:fst) (List.map after ~f:fst));
  p_all (name ^ ": every record of the probed code reads as it did before the probes") before
    ~f:(fun (id, was) ->
      match List.Assoc.find after id ~equal:Int.equal with
      | Some now -> String.equal was now
      | None -> false)

(* Leg 1: the shape of [split_reduce_block_hoist]'s fixture, a split-reduce site on every
   backend. *)
let nb = 128
and ns = 64
and no = 64

let values ~n ~stride =
  Array.init n ~f:(fun c -> (Float.of_int (c * stride % 1009) /. 1009.) -. 0.5)

let () =
  let b =
    Operation.init ~l:"pri_b" ~prec:Ir.Ops.single ~o:[ no ]
      ~f:(fun idx -> Float.of_int (idx.(0) * 13 % 101) /. 101.)
      ~grad_spec:Tensor.Require_grad ()
  in
  let x =
    NTDSL.ndarray
      (values ~n:(nb * ns * no) ~stride:389)
      ~label:[ "pri_x" ] ~batch_dims:[ nb; ns ] ~output_dims:[ no ] ()
  in
  let dy =
    NTDSL.ndarray
      (values ~n:(nb * ns * no) ~stride:577)
      ~label:[ "pri_dy" ] ~batch_dims:[ nb; ns ] ~output_dims:[ no ] ()
  in
  let%op y = x + b in
  let%op loss = (y *. dy) ++ "... => 0" in
  let g = (Option.value_exn ~here:[%here] b.Tensor.diff).Tensor.grad in
  Train.set_materialized g;
  let opt = capture (named "pri_bias" (Train.grad_update loss)) in
  leg ~name:"bias gradient"
    ~minted_ok:(fun _ -> true)
    opt
    ~probes:(fun opt ->
      match
        List.find (Autotune.split_reduce_sites opt) ~f:(fun s ->
            Ir.Tnode.equal s.Autotune.sr_target g)
      with
      | None ->
          p "the bias gradient is a split-reduce site" false;
          opt
      | Some site ->
          p "the bias gradient is a split-reduce site" true;
          let prelude = Autotune.split_reduce_prelude [ (site, 32) ] in
          ignore (Sched.schedule_legality opt prelude : (Sched.optop * Sched.op_verdict) list);
          List.iter prelude ~f:(fun op -> ignore (Sched.op_legality opt op : Sched.op_verdict));
          Sched.apply prelude (LL.hermetic_copy opt))

(* Leg 2: [schedule_split_reduce]'s embedding fixture; its gradient is a [Set_dynamic] scatter. *)
let vocab = 5
and embed = 4
and positions = 10

let has_scatter grad (llc : LL.t) =
  Ll_test.count_stmt llc ~f:(function
    | LL.Set_dynamic { tn; _ } -> Ir.Tnode.equal tn grad
    | _ -> false)
  > 0

let () =
  let classes = TDSL.range vocab in
  let ids =
    TDSL.ndarray
      [| 1.; 3.; 0.; 1.; 4.; 2.; 0.; 3.; 1.; 2. |]
      ~label:[ "pri_ids" ] ~batch_dims:[ positions ] ~output_dims:[] ()
  in
  let%op one_hot = classes = ids in
  let c =
    TDSL.param
      ~values:(Array.init (embed * vocab) ~f:Float.of_int)
      "pri_c" ~input_dims:[ vocab ] ~output_dims:[ embed ] ()
  in
  let%op embedded = c * one_hot in
  let coeff =
    TDSL.ndarray
      (Array.init (positions * embed)
         ~f:(Ll_test.cycle_flat ~dims:[| positions; embed |] ~modulus:7 ~offset:1. ~stride:1.))
      ~label:[ "pri_coeff" ] ~batch_dims:[ positions ] ~output_dims:[ embed ] ()
  in
  let%op loss = (embedded *. coeff) ++ "...|... => |->0" in
  let grad = (Option.value_exn ~here:[%here] c.Tensor.diff).Tensor.grad in
  let ctx = Train.init_params (Context.auto ()) Train.IDX.empty loss in
  let opt = capture ~ctx (named "pri_embedding" (Train.grad_update loss)) in
  Context.release ctx;
  leg ~name:"embedding scatter"
    ~minted_ok:(fun r -> r.LL.zeroed_out)
    opt
    ~probes:(fun opt ->
      let stmt = List.find_exn (LL.flat_lines [ opt.LL.llc ]) ~f:(has_scatter grad) in
      let axis = Option.value_exn ~here:[%here] (Ll_test.find_loop_with_extent ~n:positions stmt) in
      let op, _, _, _ = Sched.split_reduce ~axis ~target:grad ~num_blocks:4 in
      ignore (Sched.split_reduce_hoist opt op : Ir.Indexing.symbol list);
      ignore (Sched.op_legality opt op : Sched.op_verdict);
      ignore (Sched.schedule_legality opt [ op ] : (Sched.optop * Sched.op_verdict) list);
      Sched.apply [ op ] (LL.hermetic_copy opt))
