(* gh-ocannl-2859: [Row.rename_constraint] gives [Fallback_broadcast_top] unit claims fresh
   per-instantiation [deduction] stamps: sibling claims from one deduction stay grouped within an
   instantiation, different instantiations (and the original claims) stay apart, [constraint_vars]
   mints no stamps, and [equal_constraint_up_to_origin] continues to ignore stamps.

   Why the primary reproducers live at the [Row] level: [Shape.Scheme.trace] records the raw
   [active_constraints] pushed during tracing ([Rows_constr (Total_elems ...)] from [term_init],
   [set_dim] on a row capture, or [set_equal] between a dim and a row) and discards the
   [Stage1]-deduced [Dim_size (Fallback_broadcast_top ...)] list; the only site appending
   solver-returned constraints to [active_constraints], [Shape.deduce_within], runs on freshly
   minted rows that hold no stored [Total_elems]. The final case also exercises a traced
   [Tensor.Scheme] with a 1-element closed row instantiated twice. *)

open Base
open Ocannl
open Nn_blocks.DSL_modules
open Verdict.Claims

let total_1 dims : Row.constraint_ =
  Rows_constr
    {
      r = One_row { beg_dims = []; dims; bcast = Broadcastable; prov = Row.empty_provenance };
      constr = Total_elems { numerator = Num_elems 1; divided_by = []; keep_axis = false };
      origin = [];
    }

let plain d = Row.get_default_dim ~d ()
let rgb_1 = Row.get_dim ~d:1 ~basis:"rgb" ()

let bound d v : Row.constraint_ =
  Dim_ineq { res = d; opnd = Var v; from_ = Sexp.Atom "use site"; origin = [] }

let stamp_of = function
  | Row.Dim_size { fallback = Fallback_broadcast_top { deduction; _ }; _ } -> Some deduction
  | _ -> None

let is_closed_row_unit_claim = function
  | Row.Dim_size { size = 1; fallback = Fallback_broadcast_top { eager = Eager_closed_row; _ }; _ }
    ->
      true
  | _ -> false

let basis_of env v =
  match Row.get_dim_from_env env v with Some (Dim { d = 1; basis; _ }) -> Some basis | _ -> None

let has_basis env expected v = Option.equal String.equal (basis_of env v) (Some expected)

(* Maps the given old dimension variables to fresh ones, keeping one renaming per instantiation. *)
let instantiate_vars claims vars =
  let pairs = List.map vars ~f:(fun v -> (v, Row.get_var ())) in
  let rn =
    Row.make_renaming
      ~rn_dim:(fun v ->
        match List.find pairs ~f:(fun (old_v, _) -> Row.equal_dim_var old_v v) with
        | Some (_, fresh_v) -> fresh_v
        | None -> v)
      ~rn_row:Fn.id
  in
  let renamed = List.map claims ~f:(Row.rename_constraint rn) in
  (List.map pairs ~f:snd, renamed)

let solve_stage1_and_2 constraints =
  let pending, env = Row.solve_inequalities ~stage:Stage1 constraints Row.empty_env in
  Row.solve_inequalities ~stage:Stage2 pending env

let () =
  Verdict.case "single-factor closed-row unit claim instantiated twice" (fun () ->
      let v = Row.get_var () in
      let claims0, _ = Row.solve_inequalities ~stage:Stage1 [ total_1 [ Var v ] ] Row.empty_env in
      p "Stage1 emits one closed-row unit claim" (List.length claims0 = 1);
      p_all ~min:1 "Stage1 claim is a closed-row unit claim" claims0 ~f:is_closed_row_unit_claim;
      let v1, inst1 =
        match instantiate_vars claims0 [ v ] with [ v1 ], cs -> (v1, cs) | _ -> assert false
      in
      let v2, inst2 =
        match instantiate_vars claims0 [ v ] with [ v2 ], cs -> (v2, cs) | _ -> assert false
      in
      let pending, env = solve_stage1_and_2 (inst1 @ inst2) in
      p_empty "two instances of a single-factor unit claim leave no pending constraints"
        ~over:(inst1 @ inst2) pending;
      p_all ~min:2 "both instances of a single-factor unit claim take the default basis" [ v1; v2 ]
        ~f:(has_basis env Row.default_basis);
      let pending_orig, env_orig = solve_stage1_and_2 (claims0 @ inst1) in
      p_empty "original and instantiated single-factor claims leave no pending constraints"
        ~over:(claims0 @ inst1) pending_orig;
      p_all ~min:2 "original and instantiated single-factor claims both take the default basis"
        [ v; v1 ]
        ~f:(has_basis env_orig Row.default_basis));
  Verdict.case
    "two-claim deduction instantiated twice: siblings stay together, instances stay apart"
    (fun () ->
      let a = Row.get_var () and b = Row.get_var () in
      let claims0, _ =
        Row.solve_inequalities ~stage:Stage1 [ total_1 [ Var a; Var b ] ] Row.empty_env
      in
      let stamps0 = List.filter_map claims0 ~f:stamp_of in
      p "Stage1 emits two claims sharing one deduction stamp"
        (match stamps0 with [ s1; s2 ] -> Int.equal s1 s2 | _ -> false);
      let s0 = List.hd_exn stamps0 in
      let r1, o1, inst1 =
        match instantiate_vars claims0 [ a; b ] with
        | [ r1; o1 ], cs -> (r1, o1, cs)
        | _ -> assert false
      in
      let r2, o2, inst2 =
        match instantiate_vars claims0 [ a; b ] with
        | [ r2; o2 ], cs -> (r2, o2, cs)
        | _ -> assert false
      in
      let stamps1 = List.filter_map inst1 ~f:stamp_of in
      let stamps2 = List.filter_map inst2 ~f:stamp_of in
      p "first instance siblings share one fresh deduction stamp"
        (match stamps1 with [ x; y ] -> Int.equal x y && not (Int.equal x s0) | _ -> false);
      p "second instance siblings share one fresh deduction stamp"
        (match stamps2 with [ x; y ] -> Int.equal x y && not (Int.equal x s0) | _ -> false);
      p "the two instances get distinct deduction stamps"
        (not (Int.equal (List.hd_exn stamps1) (List.hd_exn stamps2)));
      (* Coupled instance needs both siblings to commit to bcast_if_1 together (fails if split);
         reduced instance has one factor solved to 1_default, leaving the other alone to take
         default (turns into bcast_if_1 if merged with the coupled instance). *)
      let check_pair label ~coupled:(rc, oc, inst_c) ~reduced:(rr, or_, inst_r) =
        let constraints : Row.constraint_ list =
          inst_c @ inst_r
          @ [
              Row.Dim_eq { d1 = Concat [ Var rc; Var oc ]; d2 = plain 2; origin = [] };
              bound rgb_1 rc;
              bound rgb_1 oc;
              Row.Dim_eq { d1 = Var rr; d2 = plain 1; origin = [] };
            ]
        in
        match solve_stage1_and_2 constraints with
        | pending, env ->
            p (label ^ ": solves with siblings together") true;
            p_empty (label ^ ": leaves no pending constraints") ~over:constraints pending;
            p_all ~min:2
              (label ^ ": coupled siblings both take bcast_if_1")
              [ rc; oc ] ~f:(has_basis env Row.bcast_if_1);
            p_all ~min:2
              (label ^ ": reduced instance factors both take default")
              [ rr; or_ ] ~f:(has_basis env Row.default_basis)
        | exception Row.Shape_error (msg, _) ->
            Stdio.eprintf "(not part of the golden) %s refused: %s\n%!" label msg;
            p (label ^ ": solves with siblings together") false
      in
      check_pair "instance 1 coupled, instance 2 reduced" ~coupled:(r1, o1, inst1)
        ~reduced:(r2, o2, inst2);
      check_pair "instance 2 coupled, instance 1 reduced" ~coupled:(r2, o2, inst2)
        ~reduced:(r1, o1, inst1);
      check_pair "instance 1 coupled, original reduced" ~coupled:(r1, o1, inst1)
        ~reduced:(a, b, claims0);
      (* Two distinct deductions in one scheme stay distinct when renamed under one renaming. *)
      let x = Row.get_var () and y = Row.get_var () in
      let cx, _ = Row.solve_inequalities ~stage:Stage1 [ total_1 [ Var x ] ] Row.empty_env in
      let cy, _ = Row.solve_inequalities ~stage:Stage1 [ total_1 [ Var y ] ] Row.empty_env in
      let vars', both = instantiate_vars (cx @ cy) [ x; y ] in
      let pending, env = solve_stage1_and_2 both in
      p_empty "two distinct deductions renamed together leave no pending constraints" ~over:both
        pending;
      p_all ~min:2 "two distinct deductions renamed together both take default" vars'
        ~f:(has_basis env Row.default_basis));
  Verdict.case "constraint_vars does not mint deduction stamps" (fun () ->
      let v = Row.get_var () in
      let claims0, _ = Row.solve_inequalities ~stage:Stage1 [ total_1 [ Var v ] ] Row.empty_env in
      let claim = List.hd_exn claims0 in
      let fresh_stamp () =
        let rn = Row.make_renaming ~rn_dim:Fn.id ~rn_row:Fn.id in
        Option.value_exn (stamp_of (Row.rename_constraint rn claim))
      in
      let s1 = fresh_stamp () in
      let collected = List.init 10 ~f:(fun _ -> fst (Row.constraint_vars claim)) in
      p_all ~min:10 "constraint_vars collects the claim's dimension variable" collected ~f:(function
        | [ d ] -> Row.equal_dim_var d v
        | _ -> false);
      let s2 = fresh_stamp () in
      p "constraint_vars mints no deduction stamps" (Int.equal s2 (s1 + 1)));
  Verdict.case "renaming with identity variable maps changes only the deduction stamp" (fun () ->
      let v = Row.get_var () in
      let claims0, _ = Row.solve_inequalities ~stage:Stage1 [ total_1 [ Var v ] ] Row.empty_env in
      let claim = List.hd_exn claims0 in
      let rn = Row.make_renaming ~rn_dim:Fn.id ~rn_row:Fn.id in
      let renamed = Row.rename_constraint rn claim in
      p "renaming changes the deduction stamp"
        (not (Option.equal Int.equal (stamp_of claim) (stamp_of renamed)));
      let pending, _ = Row.solve_inequalities ~stage:Stage1 [ renamed ] Row.empty_env in
      p "Stage1 reaches fixpoint on the renamed claim"
        (match pending with
        | [ c ] -> Option.equal Int.equal (stamp_of c) (stamp_of renamed)
        | _ -> false));
  Verdict.case "Tensor.Scheme with a 1-element closed row instantiated twice" (fun () ->
      Tensor.unsafe_reinitialize ();
      let body = function
        | [ x ] ->
            let r = Shape.get_variable_ref "r" in
            let captured = NTDSL.einsum1 ~capture_dims:[ r ] "|->..r.. => |->..r.." x () in
            Shape.set_dim r 1;
            let y = NTDSL.einsum1 "|->a => |->a" captured () in
            [ y ]
        | _ -> assert false
      in
      let scheme = Tensor.Scheme.trace ~label:"unit_closed_row" 1 body in
      let arg1 = NTDSL.term ~label:[ "arg1" ] ~fetch_op:(Constant 2.) () in
      let arg2 = NTDSL.term ~label:[ "arg2" ] ~fetch_op:(Constant 2.) () in
      let res1 = Shape.make ~debug_name:"res1" ~id:(-1) () in
      let res2 = Shape.make ~debug_name:"res2" ~id:(-1) () in
      Tensor.Scheme.instantiate scheme ~args:[ arg1.Tensor.shape ] ~results:[ res1 ];
      Tensor.Scheme.instantiate scheme ~args:[ arg2.Tensor.shape ] ~results:[ res2 ];
      let check_default sh =
        Array.equal Int.equal (Shape.to_dims sh) [| 1 |]
        && Array.equal String.equal (Shape.to_bases sh) [| Row.default_basis |]
      in
      p_all ~min:2 "both Tensor.Scheme instances resolve to a 1_default axis" [ res1; res2 ]
        ~f:check_default)
