(* gh-ocannl-2851: [Split_reduce] over a statement holding more than one copy of its reduction loop
   used to overwrite its [combine] ref per copy, silently dropping every earlier copy's partials and
   leaving those target cells unmodified.

   A materializing [Unroll] (or [Partition]) of a middle loop nested under an outer loop produces
   two copies of the inner reduction loop inside one top-level statement whenever the target cell
   mentions the unrolled loop (so [accumulate_in_scope] does not wrap them in a [Local_scope]). By
   contrast, unrolling a top-level loop leaves its copies as sibling top-level statements
   ([flat_lines] splits them), where [Split_reduce] splits only the first sibling and leaves the
   rest intact after the combine, so all cells stay right.

   Covered here, on every backend: - The unscheduled nested program matches the independent exact
   integer reference. - Materializing [Unroll] of the nested middle loop alone matches the reference
   and leaves two copies of the reduction loop inside one top-level statement (anti-vacuity pin). -
   Nested [Unroll ~materialize:true] followed by [Split_reduce] is refused up front with no minted
   state; if unexpectedly accepted (e.g. without the refusal), executing it fails the value claim
   against the unscheduled reference. - The remedy order ([Split_reduce] before materializing
   [Unroll]) applies and matches across two consecutive runs (pinning [partials] re-initialization).
   - Nested [Partition] followed by [Split_reduce] is refused up front with no minted state, while
   the remedy order ([Split_reduce] before [Partition]) applies and matches across two runs. -
   Top-level [Unroll ~materialize:true] followed by [Split_reduce] still applies to the first
   sibling statement, leaves the second unsplit, and matches across two runs. *)

open Base
open Ocannl.Operation.DSL_modules
open Ll_test
open Verdict.Claims
module Sched = Ir.Schedule
module Outcome = Ir.Schedule_outcome

let x_vals = Array.init 16 ~f:(fun n -> Float.of_int (n + 1))
let y_seed = [| 100.; 101.; 102.; 103. |]
let want1 = [| 110.; 127.; 144.; 161. |]
let want2 = [| 120.; 153.; 186.; 219. |]
let exact_tol _ = 0.

let snapshot (opt : LL.optimized) =
  ( Sexp.to_string (Tn.Placements.sexp_of_t opt.LL.optimize_ctx.placements),
    Hashtbl.keys opt.LL.traced_store
    |> List.map ~f:(fun (tn : Tn.t) -> tn.Tn.namespace ^ "/" ^ Int.to_string tn.Tn.id)
    |> List.sort ~compare:String.compare )

let make_program ~top_j ~first_id name =
  let node = node_factory ~first_id ~dims:[| 2; 2 |] () in
  let y = node (name ^ "_y") in
  let x = node ~dims:[| 2; 2; 4 |] (name ^ "_x") in
  let i = sym () and j = sym () and k = sym () in
  let body =
    loop_n k 4
      (set y
         [| iter i; iter j |]
         (add_own (get y [| iter i; iter j |]) (get x [| iter i; iter j; iter k |])))
  in
  let llc = if top_j then loop_n j 2 (loop_n i 2 body) else loop_n i 2 (loop_n j 2 body) in
  let opt = optimize ~materialized:[ y; x ] ~name llc in
  (opt, y, x, j, k)

let run_once ~name opt ~x ~y =
  match execute ~name opt ~seed:[ (x, x_vals); (y, y_seed) ] ~read:[ y ] with
  | [ got ] -> got
  | _ -> assert false

let run_twice ~name opt ~x ~y =
  let ctx, routine = link ~name opt in
  let ctx1 = run_linked (ctx, routine) ~seed:[ (x, x_vals); (y, y_seed) ] in
  let got1 = Context.get_values ctx1 y in
  let ctx2 = Context.run ctx1 routine in
  let got2 = Context.get_values ctx2 y in
  (got1, got2)

let remedy_phrase = "apply Split_reduce before materializing Unroll or Partition"

let is_copy_refusal = function
  | Error (check, detail) ->
      String.equal check "Schedule.apply"
      && String.is_substring detail ~substring:"2 copies"
      && String.is_substring detail ~substring:remedy_phrase
  | Ok _ -> false

let is_partials (tn : Tn.t) = Test_utils.Node_lookup.has_component tn "partials"

(* 1. Unscheduled baseline matches the independent exact reference. *)
let () =
  let opt, y, x, _, _ = make_program ~top_j:false ~first_id:285100 "srcv_unsched" in
  let got = run_once ~name:"srcv_unsched" opt ~x ~y in
  p_close "unscheduled nested nest matches exact reference" got want1 ~tol:exact_tol

(* 2. Materializing Unroll of nested middle loop alone matches and leaves two k copies in one
   top-level statement. *)
let () =
  let opt, y, x, j, k = make_program ~top_j:false ~first_id:285110 "srcv_unroll_only" in
  let unrolled =
    Sched.or_raise_transform
      (Sched.apply_classified [ Sched.Unroll { axis = j; materialize = true } ] opt)
  in
  p "materializing Unroll of nested middle loop leaves one top-level statement"
    (List.length (LL.flat_lines [ unrolled.LL.llc ]) = 1);
  p "materializing Unroll of nested middle loop leaves two copies of the reduction loop"
    (count_loops k unrolled.LL.llc = 2);
  let got = run_once ~name:"srcv_unroll_only" unrolled ~x ~y in
  p_close "materializing Unroll alone matches exact reference" got want1 ~tol:exact_tol

(* 3. Nested materializing Unroll followed by Split_reduce: must refuse up front without minting,
   and if unexpectedly accepted (e.g. without the refusal), executing it fails the value claim. *)
let () =
  let opt, y, x, j, k = make_program ~top_j:false ~first_id:285120 "srcv_nested_refuse" in
  let unrolled =
    Sched.or_raise_transform
      (Sched.apply_classified [ Sched.Unroll { axis = j; materialize = true } ] opt)
  in
  let sr_op, _, _, _ = Sched.split_reduce ~axis:k ~target:y ~num_blocks:2 in
  let before = snapshot unrolled in
  let outcome =
    match Sched.apply_classified [ sr_op ] unrolled with
    | Ok accepted -> Ok accepted
    | Error (Outcome.Illegal_schedule { check; detail }) -> Error (check, detail)
    | Error cause -> Error ("", Outcome.detail_of_cause cause)
  in
  let after = snapshot unrolled in
  (match outcome with
  | Error _ -> p "nested Unroll then Split_reduce produces no wrong executed value" true
  | Ok accepted ->
      let got = run_once ~name:"srcv_nested_bad" accepted ~x ~y in
      Stdio.eprintf
        "nested Unroll+Split_reduce unexpectedly accepted; executed values (not part of the \
         golden): %s\n\
         %!"
        (Sexp.to_string (Array.sexp_of_t Float.sexp_of_t got));
      p_close "nested Unroll then Split_reduce produces no wrong executed value" got want1
        ~tol:exact_tol);
  p "nested Unroll then Split_reduce refuses as Illegal_schedule naming copy count and remedy"
    (is_copy_refusal outcome);
  p "nested Unroll then Split_reduce refusal leaves placements and traced_store unchanged"
    (String.equal (fst before) (fst after) && List.equal String.equal (snd before) (snd after));
  p "op_legality reports Op_illegal on nested Unroll then Split_reduce"
    (match Sched.op_legality unrolled sr_op with Sched.Op_illegal _ -> true | _ -> false);
  (* Same composition applied in one schedule chain (no intermediate simplify/CSE). *)
  let opt_chain, y_c, x_c, j_c, k_c =
    make_program ~top_j:false ~first_id:285125 "srcv_nested_chain"
  in
  let sr_c, _, _, _ = Sched.split_reduce ~axis:k_c ~target:y_c ~num_blocks:2 in
  let before_c = snapshot opt_chain in
  let chain_outcome =
    match
      Sched.apply_classified [ Sched.Unroll { axis = j_c; materialize = true }; sr_c ] opt_chain
    with
    | Ok accepted -> Ok accepted
    | Error (Outcome.Illegal_schedule { check; detail }) -> Error (check, detail)
    | Error cause -> Error ("", Outcome.detail_of_cause cause)
  in
  let after_c = snapshot opt_chain in
  (match chain_outcome with
  | Error _ -> p "single-chain [Unroll; Split_reduce] produces no wrong executed value" true
  | Ok accepted ->
      let got = run_once ~name:"srcv_nested_chain_bad" accepted ~x:x_c ~y:y_c in
      Stdio.eprintf
        "single-chain [Unroll; Split_reduce] unexpectedly accepted; executed values (not part of \
         the golden): %s\n\
         %!"
        (Sexp.to_string (Array.sexp_of_t Float.sexp_of_t got));
      p_close "single-chain [Unroll; Split_reduce] produces no wrong executed value" got want1
        ~tol:exact_tol);
  p "single-chain [Unroll; Split_reduce] refuses as Illegal_schedule naming copy count and remedy"
    (is_copy_refusal chain_outcome);
  p "single-chain [Unroll; Split_reduce] refusal leaves placements and traced_store unchanged"
    (String.equal (fst before_c) (fst after_c)
    && List.equal String.equal (snd before_c) (snd after_c))

(* 4. Remedy order: Split_reduce before materializing Unroll applies and matches across two runs. *)
let () =
  let opt, y, x, j, k = make_program ~top_j:false ~first_id:285130 "srcv_nested_remedy" in
  let sr_op, _, _, _ = Sched.split_reduce ~axis:k ~target:y ~num_blocks:2 in
  let scheduled =
    Sched.or_raise_transform
      (Sched.apply_classified [ sr_op; Sched.Unroll { axis = j; materialize = true } ] opt)
  in
  let got1, got2 = run_twice ~name:"srcv_nested_remedy" scheduled ~x ~y in
  p_close "Split_reduce before nested Unroll matches exact reference on run 1" got1 want1
    ~tol:exact_tol;
  p_close "Split_reduce before nested Unroll matches exact reference on run 2" got2 want2
    ~tol:exact_tol

(* 5. Nested Partition followed by Split_reduce refuses cleanly; Split_reduce before Partition
   applies and matches across two runs. *)
let () =
  let opt, y, _x, j, k = make_program ~top_j:false ~first_id:285140 "srcv_part_refuse" in
  let part_op, _ = Sched.partition ~axis:j ~breakpoints:[ 1 ] in
  let partitioned = Sched.or_raise_transform (Sched.apply_classified [ part_op ] opt) in
  p "nested Partition leaves one top-level statement with two copies of the reduction loop"
    (List.length (LL.flat_lines [ partitioned.LL.llc ]) = 1 && count_loops k partitioned.LL.llc = 2);
  let sr_op, _, _, _ = Sched.split_reduce ~axis:k ~target:y ~num_blocks:2 in
  let before = snapshot partitioned in
  let outcome =
    match Sched.apply_classified [ sr_op ] partitioned with
    | Ok accepted -> Ok accepted
    | Error (Outcome.Illegal_schedule { check; detail }) -> Error (check, detail)
    | Error cause -> Error ("", Outcome.detail_of_cause cause)
  in
  let after = snapshot partitioned in
  p "nested Partition then Split_reduce refuses as Illegal_schedule naming copy count and remedy"
    (is_copy_refusal outcome);
  p "nested Partition then Split_reduce refusal leaves placements and traced_store unchanged"
    (String.equal (fst before) (fst after) && List.equal String.equal (snd before) (snd after));
  p "op_legality reports Op_illegal on nested Partition then Split_reduce"
    (match Sched.op_legality partitioned sr_op with Sched.Op_illegal _ -> true | _ -> false);
  p_empty "split_reduce_hoist returns empty on nested Partition then Split_reduce"
    ~over:(loop_sites partitioned.LL.llc)
    (Sched.split_reduce_hoist partitioned sr_op);
  let opt_pc, y_pc, _x_pc, j_pc, k_pc =
    make_program ~top_j:false ~first_id:285145 "srcv_part_chain"
  in
  let part_pc, _ = Sched.partition ~axis:j_pc ~breakpoints:[ 1 ] in
  let sr_pc, _, _, _ = Sched.split_reduce ~axis:k_pc ~target:y_pc ~num_blocks:2 in
  let before_pc = snapshot opt_pc in
  let pc_outcome =
    match Sched.apply_classified [ part_pc; sr_pc ] opt_pc with
    | Ok accepted -> Ok accepted
    | Error (Outcome.Illegal_schedule { check; detail }) -> Error (check, detail)
    | Error cause -> Error ("", Outcome.detail_of_cause cause)
  in
  let after_pc = snapshot opt_pc in
  p
    "single-chain [Partition; Split_reduce] refuses as Illegal_schedule naming copy count and \
     remedy"
    (is_copy_refusal pc_outcome);
  p "single-chain [Partition; Split_reduce] refusal leaves placements and traced_store unchanged"
    (String.equal (fst before_pc) (fst after_pc)
    && List.equal String.equal (snd before_pc) (snd after_pc));
  let opt2, y2, x2, j2, k2 = make_program ~top_j:false ~first_id:285150 "srcv_part_remedy" in
  let sr_op2, _, _, _ = Sched.split_reduce ~axis:k2 ~target:y2 ~num_blocks:2 in
  let part_op2, _ = Sched.partition ~axis:j2 ~breakpoints:[ 1 ] in
  let scheduled = Sched.or_raise_transform (Sched.apply_classified [ sr_op2; part_op2 ] opt2) in
  let got1, got2 = run_twice ~name:"srcv_part_remedy" scheduled ~x:x2 ~y:y2 in
  p_close "Split_reduce before nested Partition matches exact reference on run 1" got1 want1
    ~tol:exact_tol;
  p_close "Split_reduce before nested Partition matches exact reference on run 2" got2 want2
    ~tol:exact_tol

(* 6. Top-level control: unrolling top-level j yields sibling top-level statements; Split_reduce
   splits the first sibling, leaves the second unsplit, and matches across two runs. *)
let () =
  let opt, y, x, j, k = make_program ~top_j:true ~first_id:285160 "srcv_toplevel" in
  let unrolled =
    Sched.or_raise_transform
      (Sched.apply_classified [ Sched.Unroll { axis = j; materialize = true } ] opt)
  in
  p "materializing Unroll of top-level loop yields two sibling statements"
    (List.length (LL.flat_lines [ unrolled.LL.llc ]) = 2);
  let sr_op, block, _, combine_indices = Sched.split_reduce ~axis:k ~target:y ~num_blocks:2 in
  let combine_i = List.hd_exn combine_indices in
  let split = Sched.or_raise_transform (Sched.apply_classified [ sr_op ] unrolled) in
  let partials_count = List.count (Hashtbl.keys split.LL.traced_store) ~f:is_partials in
  let first_sibling_split =
    match LL.flat_lines [ split.LL.llc ] with
    | [ pass1; combine; second ] ->
        count_loops block pass1 = 1
        && count_loops k pass1 = 0
        && count_loops combine_i combine = 1
        && count_loops block combine = 0
        && count_loops k combine = 0
        && count_loops k second = 1
        && count_loops block second = 0
    | _ -> false
  in
  p "top-level Unroll then Split_reduce splits the first sibling and keeps the second unsplit"
    (first_sibling_split && partials_count = 1);
  let got1, got2 = run_twice ~name:"srcv_toplevel" split ~x ~y in
  p_close "top-level Unroll then Split_reduce matches exact reference on run 1" got1 want1
    ~tol:exact_tol;
  p_close "top-level Unroll then Split_reduce matches exact reference on run 2" got2 want2
    ~tol:exact_tol;
  (* Same top-level control as a single schedule chain. *)
  let opt_tc, y_tc, x_tc, j_tc, k_tc =
    make_program ~top_j:true ~first_id:285170 "srcv_toplevel_chain"
  in
  let sr_tc, block_tc, _, combine_tc = Sched.split_reduce ~axis:k_tc ~target:y_tc ~num_blocks:2 in
  let combine_i_tc = List.hd_exn combine_tc in
  let split_tc =
    Sched.or_raise_transform
      (Sched.apply_classified [ Sched.Unroll { axis = j_tc; materialize = true }; sr_tc ] opt_tc)
  in
  let partials_tc = List.count (Hashtbl.keys split_tc.LL.traced_store) ~f:is_partials in
  let first_sibling_tc =
    match LL.flat_lines [ split_tc.LL.llc ] with
    | [ pass1; combine; second ] ->
        count_loops block_tc pass1 = 1
        && count_loops k_tc pass1 = 0
        && count_loops combine_i_tc combine = 1
        && count_loops block_tc combine = 0
        && count_loops k_tc combine = 0
        && count_loops k_tc second = 1
        && count_loops block_tc second = 0
    | _ -> false
  in
  p "single-chain top-level [Unroll; Split_reduce] splits the first sibling and keeps the second"
    (first_sibling_tc && partials_tc = 1);
  let got1_tc, got2_tc = run_twice ~name:"srcv_toplevel_chain" split_tc ~x:x_tc ~y:y_tc in
  p_close "single-chain top-level [Unroll; Split_reduce] matches exact reference on run 1" got1_tc
    want1 ~tol:exact_tol;
  p_close "single-chain top-level [Unroll; Split_reduce] matches exact reference on run 2" got2_tc
    want2 ~tol:exact_tol
