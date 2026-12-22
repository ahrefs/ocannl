open Base
open Ocannl.Operation.DSL_modules
open Verdict.Claims

(* gh-ocannl-2991 (ROW-5): [Row.unify_dim]'s lifted [Concat]/[Dim] arm must preserve the caller's
   [(dim1, dim2)] orientation in both [Dim_mismatch] error payloads and deferred [Dim_eq]
   constraints, and must solve identically in both [(Concat xs, Dim n)] and [(Dim n, Concat xs)]
   orientations. Solver-only, no execution backend. *)

let origin : Row.constraint_origin list = []
let plain d = Row.get_default_dim ~d ()
let rgb d = Row.get_dim ~d ~basis:"rgb" ()
let top_1 () = Row.get_dim ~d:1 ~basis:"bcast_if_1" ()
let eq d1 d2 = Row.Dim_eq { d1; d2; origin }
let is_concat = function Row.Concat _ -> true | _ -> false

let is_dim_with ~d ~basis = function
  | Row.Dim s -> s.d = d && String.equal s.basis basis
  | _ -> false

let check_refusal ~label ~lhs ~rhs ~expected_msg ~check_d1 ~check_d2 =
  match Row.solve_inequalities ~stage:Stage1 [ eq lhs rhs ] Row.empty_env with
  | _ -> p (label ^ ": refuses with exact message and ordered Dim_mismatch") false
  | exception Row.Shape_error (msg, trace) ->
      let msg_ok = String.equal msg expected_msg in
      let trace_ok =
        List.exists trace ~f:(function
          | Row.Dim_mismatch [ d1; d2 ] -> check_d1 d1 && check_d2 d2
          | _ -> false)
      in
      p (label ^ ": refuses with exact message") msg_ok;
      p (label ^ ": Dim_mismatch keeps input operand order") trace_ok

let check_deferred ~label ~lhs ~rhs ~check_d1 ~check_d2 =
  let pending, _env = Row.solve_inequalities ~stage:Stage1 [ eq lhs rhs ] Row.empty_env in
  let ok =
    match pending with [ Row.Dim_eq { d1; d2; _ } ] -> check_d1 d1 && check_d2 d2 | _ -> false
  in
  p (label ^ ": deferred Dim_eq keeps input operand order") ok

let () =
  Verdict.case "Concat/Dim refusal preserves Dim_mismatch operand order" (fun () ->
      let v = Row.get_var ~name:"v" () in
      let concat_exceed = Row.Concat [ plain 5; Row.Var v ] in
      check_refusal ~label:"Concat=Dim excess" ~lhs:concat_exceed ~rhs:(plain 3)
        ~expected_msg:"concat: components exceed the concatenated size" ~check_d1:is_concat
        ~check_d2:(is_dim_with ~d:3 ~basis:Row.default_basis);
      check_refusal ~label:"Dim=Concat excess" ~lhs:(plain 3) ~rhs:concat_exceed
        ~expected_msg:"concat: components exceed the concatenated size"
        ~check_d1:(is_dim_with ~d:3 ~basis:Row.default_basis)
        ~check_d2:is_concat;

      let v = Row.get_var ~name:"v" () in
      let concat_rgb = Row.Concat [ rgb 2; Row.Var v ] in
      check_refusal ~label:"Concat=Dim basis conflict" ~lhs:concat_rgb ~rhs:(plain 6)
        ~expected_msg:"concat: conflicting dimension bases" ~check_d1:is_concat
        ~check_d2:(is_dim_with ~d:6 ~basis:Row.default_basis);
      check_refusal ~label:"Dim=Concat basis conflict" ~lhs:(plain 6) ~rhs:concat_rgb
        ~expected_msg:"concat: conflicting dimension bases"
        ~check_d1:(is_dim_with ~d:6 ~basis:Row.default_basis)
        ~check_d2:is_concat;

      let v = Row.get_var ~name:"v" () and w = Row.get_var ~name:"w" () in
      let concat_open = Row.Concat [ Row.Var v; Row.Var w ] in
      check_refusal ~label:"Concat=Dim open vs broadcast top" ~lhs:concat_open ~rhs:(top_1 ())
        ~expected_msg:"solved dimensions for axis: different bases" ~check_d1:is_concat
        ~check_d2:(is_dim_with ~d:1 ~basis:"bcast_if_1");
      check_refusal ~label:"Dim=Concat open vs broadcast top" ~lhs:(top_1 ()) ~rhs:concat_open
        ~expected_msg:"solved dimensions for axis: different bases"
        ~check_d1:(is_dim_with ~d:1 ~basis:"bcast_if_1")
        ~check_d2:is_concat);

  Verdict.case "Concat/Dim deferral preserves held Dim_eq operand order" (fun () ->
      let v = Row.get_var ~name:"v" () in
      let concat_zero = Row.Concat [ plain 4; Row.Var v ] in
      check_deferred ~label:"Concat=Dim zero residual" ~lhs:concat_zero ~rhs:(plain 4)
        ~check_d1:is_concat
        ~check_d2:(is_dim_with ~d:4 ~basis:Row.default_basis);
      check_deferred ~label:"Dim=Concat zero residual" ~lhs:(plain 4) ~rhs:concat_zero
        ~check_d1:(is_dim_with ~d:4 ~basis:Row.default_basis)
        ~check_d2:is_concat;

      let v = Row.get_var ~name:"v" () and w = Row.get_var ~name:"w" () in
      let concat_multi = Row.Concat [ plain 4; Row.Var v; Row.Var w ] in
      check_deferred ~label:"Concat=Dim lost claim multi-var" ~lhs:concat_multi ~rhs:(rgb 4)
        ~check_d1:is_concat ~check_d2:(is_dim_with ~d:4 ~basis:"rgb");
      check_deferred ~label:"Dim=Concat lost claim multi-var" ~lhs:(rgb 4) ~rhs:concat_multi
        ~check_d1:(is_dim_with ~d:4 ~basis:"rgb") ~check_d2:is_concat);

  Verdict.case "Concat/Dim solves residual in both orientations" (fun () ->
      let check_solve label flip =
        let v = Row.get_var ~name:"v" () in
        let concat = Row.Concat [ plain 2; Row.Var v ] and target = plain 5 in
        let lhs, rhs = if flip then (target, concat) else (concat, target) in
        let pending, env = Row.solve_inequalities ~stage:Stage1 [ eq lhs rhs ] Row.empty_env in
        p
          (label ^ ": solves residual to 3_default")
          (match Row.get_dim_from_env env v with
          | Some (Row.Dim { d = 3; basis; _ }) -> String.equal basis Row.default_basis
          | _ -> false);
        p_empty (label ^ ": leaves no pending constraints") ~over:[ v ] pending
      in
      check_solve "Concat=Dim" false;
      check_solve "Dim=Concat" true)
