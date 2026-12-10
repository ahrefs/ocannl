open! Base
(** Two caught solver failures must retain their own diagnostics (gh-ocannl-2211). No kernel runs.
    Print the second exception, then revisit the first after the later solve. Then every converter
    must keep a declared name that spells a solver id, [block.$12], as written -- in the message, an
    origin's names and its operation -- while it still renames the solver's own variables
    (gh-ocannl-2769). *)

open Ocannl.Operation.DSL_modules
open Verdict.Claims

let caught_conflict name a b =
  Tensor.unsafe_reinitialize ();
  let input suffix size =
    Tensor.term ~grad_spec:Prohibit_grad ~label:[ name ^ suffix ] ~output_dims:[ size ] ()
  in
  let left = input "_left" a in
  let right = input "_right" b in
  match NTDSL.add left right () with
  | _ ->
      Verdict.fail "incompatible dimensions unexpectedly solved";
      assert false
  | exception (Row.Shape_error _ as exn) -> exn

let human = function
  | Row.Shape_error (msg, trace) -> Shape.error_to_string_hum msg trace
  | _ ->
      Verdict.fail "fixture caught an exception other than Shape_error";
      assert false

let renderers =
  [
    ("sexp_of_exn", fun exn -> Sexp.to_string_hum (sexp_of_exn exn));
    ("Exn.to_string", Exn.to_string);
    ("Printexc.to_string", Stdlib.Printexc.to_string);
  ]

let () =
  let first = caught_conflict "first_attempt" 2 3 in
  let before = List.map renderers ~f:(fun (_, render) -> render first) in
  let second = caught_conflict "second_attempt" 7 11 in
  p "second payload names its own solve"
    (String.is_substring (human second) ~substring:"second_attempt"
    && not (String.is_substring (human second) ~substring:"first_attempt"));
  List.iter renderers ~f:(fun (name, render) ->
      let text = render second in
      Stdio.printf "%s, second exception:\n%s\n" name text;
      p
        (name ^ " prints the second payload")
        (String.is_substring text ~substring:"second_attempt"
        && String.is_substring text ~substring:"7 vs 11"
        && not (String.is_substring text ~substring:"first_attempt")));
  List.iter2_exn renderers before ~f:(fun (name, render) before ->
      p
        (name ^ " preserves the first exception after a later solve")
        (String.equal before (render first)
        && String.is_substring before ~substring:"first_attempt"
        && String.is_substring before ~substring:"2 vs 3"))

(* Declared names spelling a solver variable [$<id>], a reserved tensor id [#<id>] and [n0<id>],
   which no allocated id spells: nothing was allocated, so they stay as written. A trace or check
   tensor's generated name [n<id>], whole or composed into a producer's name, is renamed. *)
let literal_name = "block.$12"
let reserved = Int.to_string Shape.reserved_id_base
let reserved_looking_name = "n0" ^ reserved ^ ".block.$12#" ^ reserved
let generated_name = "n" ^ reserved

(* The parameter's output row closes empty: the message quotes the declared name, the trace's origin
   names it, and its row variable is the only solver variable, so it is ['a]. *)
let caught_empty_parameter () =
  Tensor.unsafe_reinitialize ();
  match
    let c = TDSL.range_of_shape ~output_dims:[ 2 ] () in
    let w = TDSL.param ~param_init:(NTDSL.uniform1 ()) "w_lin" () in
    let x = TDSL.param ~param_init:(NTDSL.uniform1 ()) reserved_looking_name () in
    Shape.to_dims (TDSL.add c (TDSL.matmul w x ()) ()).Tensor.shape
  with
  | _ ->
      Verdict.fail "an empty parameter output unexpectedly closed";
      assert false
  | exception (Row.Shape_error _ as exn) -> exn

(* An origin's operation names what related the tensors, here a scheme that carries the declared
   name, applied ([Tensor.Scheme.application_name]) to a check's unlabeled tensor and [x]; the other
   side is that tensor's product-space proxy ([Shape.product_space_shape]). The solver's variable
   beside them is the only one, so it is ['a], and the tensor is [n'1] in both places. *)
let scheme_origin_conflict () =
  let origin : Row.constraint_origin =
    {
      lhs_name = literal_name;
      lhs_kind = `Output;
      rhs_name = "pspace:" ^ generated_name;
      rhs_kind = `Output;
      operation = Some ("the shape scheme " ^ literal_name ^ " applied to " ^ generated_name ^ ", x");
    }
  in
  let d1 = Row.Var (Row.get_var ()) in
  let d2 = Row.get_default_dim ~d:3 () in
  Row.Shape_error
    ( "solved dimensions for axis: mismatch",
      [ Row.Constraint_failed (Row.Dim_eq { d1; d2; origin = [ origin ] }) ] )

(* Two parameters bound one axis left unsized, so one message lists both; the first name holds a
   double quote, which must not end its quoted span early and expose the second name. *)
let quoting_name = "a\"b"

let caught_equated_parameters () =
  Tensor.unsafe_reinitialize ();
  let param_origin name : Row.constraint_origin list =
    [
      {
        lhs_name = name;
        lhs_kind = `Output;
        rhs_name = Row.param_origin_rhs;
        rhs_kind = `Output;
        operation = Some "set_terminal";
      };
    ]
  in
  let p = Row.get_var () and q = Row.get_var () in
  let constraints =
    [
      Row.Dim_eq { d1 = Var p; d2 = Var q; origin = [] };
      Row.Terminal_dim (true, Var p, param_origin quoting_name);
      Row.Terminal_dim (true, Var q, param_origin literal_name);
    ]
  in
  let row : Row.t =
    { beg_dims = []; dims = [ Var q ]; bcast = Broadcastable; prov = Row.empty_provenance }
  in
  match
    let _, env = Row.solve_inequalities ~stage:Stage1 constraints Row.empty_env in
    Row.solve_inequalities ~stage:Stage7 [ Row.Shape_row (row, []) ] env
  with
  | _ ->
      Verdict.fail "an unsized parameter axis unexpectedly closed";
      assert false
  | exception (Row.Shape_error _ as exn) -> exn

(* What [Row.check_parameter_outputs] raises for a parameter known by its tensor's generated name:
   the message quotes it and the parameter origin names it. *)
let generated_parameter_empty () =
  let row : Row.t =
    { beg_dims = []; dims = []; bcast = Row_var (Row.get_row_var ()); prov = Row.empty_provenance }
  in
  let origin : Row.constraint_origin =
    {
      lhs_name = generated_name;
      lhs_kind = `Output;
      rhs_name = Row.param_origin_rhs;
      rhs_kind = `Output;
      operation = Some "terminal";
    }
  in
  Row.Shape_error
    ( "You forgot to specify the hidden dimension(s): parameter \"" ^ generated_name
      ^ "\" (output) closed empty",
      [ Row.Constraint_failed (Row.Terminal_row (true, row, [ origin ])) ] )

let check_literal_kept ?(generated = []) ~what ~name:literal ~occurrences ~solver_var exn =
  Stdio.printf "error_to_string_hum, %s:\n%s\n" what (human exn);
  List.iter (("error_to_string_hum", human) :: renderers) ~f:(fun (name, render) ->
      let text = render exn in
      p
        (what ^ ": " ^ name ^ " keeps the declared name in every place it appears")
        (List.length (String.substr_index_all text ~may_overlap:false ~pattern:literal)
        = occurrences);
      p
        (what ^ ": " ^ name ^ " names the solver's variable 'a")
        (String.is_substring text ~substring:solver_var);
      p_none ~min:1
        (what ^ ": " ^ name ^ " leaves no raw or renamed spelling of the declared ids")
        ([ "block.'"; "$"; "#'"; "'b"; reserved ] @ if List.is_empty generated then [ "n'" ] else [])
        ~f:(fun needle ->
          String.is_substring
            (String.substr_replace_all text ~pattern:literal ~with_:"")
            ~substring:needle);
      if not (List.is_empty generated) then
        p_all ~min:1
          (what ^ ": " ^ name ^ " names the check's tensor n'1 where it appears")
          generated
          ~f:(fun needle -> String.is_substring text ~substring:needle))

let () =
  check_literal_kept ~what:"empty parameter output" ~name:reserved_looking_name ~occurrences:2
    ~solver_var:"terminal row ..'a.." (caught_empty_parameter ());
  check_literal_kept ~what:"scheme origin" ~name:literal_name ~occurrences:2
    ~generated:[ "pspace:n'1 (output)"; "applied to n'1, x" ]
    ~solver_var:"failed constraint: 'a = 3" (scheme_origin_conflict ());
  let equated = caught_equated_parameters () in
  check_literal_kept ~what:"parameters with a quoted name" ~name:literal_name ~occurrences:1
    ~solver_var:"'a" equated;
  p "parameters with a quoted name: the message escapes the quote and keeps both names"
    (String.is_substring (human equated)
       ~substring:("parameters \"a\\\"b\" (output), \"" ^ literal_name ^ "\" (output)"))

let () =
  let exn = generated_parameter_empty () in
  Stdio.printf "error_to_string_hum, generated parameter name:\n%s\n" (human exn);
  List.iter (("error_to_string_hum", human) :: renderers) ~f:(fun (name, render) ->
      let text = render exn in
      p
        ("generated parameter name: " ^ name ^ " renames it n'1 in the message and the origin")
        (List.length (String.substr_index_all text ~may_overlap:false ~pattern:"n'1") = 2
        && not (String.is_substring text ~substring:reserved)))
