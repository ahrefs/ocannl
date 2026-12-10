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

(* The parameter's output row closes empty: the message quotes the declared name, the trace's origin
   names it, and its row variable is the only solver variable, so it is ['a]. *)
let literal_name = "block.$12"

let caught_empty_parameter () =
  Tensor.unsafe_reinitialize ();
  match
    let c = TDSL.range_of_shape ~output_dims:[ 2 ] () in
    let w = TDSL.param ~param_init:(NTDSL.uniform1 ()) "w_lin" () in
    let x = TDSL.param ~param_init:(NTDSL.uniform1 ()) literal_name () in
    Shape.to_dims (TDSL.add c (TDSL.matmul w x ()) ()).Tensor.shape
  with
  | _ ->
      Verdict.fail "an empty parameter output unexpectedly closed";
      assert false
  | exception (Row.Shape_error _ as exn) -> exn

(* An origin's operation names what related the tensors, here a scheme that carries the declared
   name; the solver's variable beside it is the only one, so it is ['a]. *)
let scheme_origin_conflict () =
  let origin : Row.constraint_origin =
    {
      lhs_name = literal_name;
      lhs_kind = `Output;
      rhs_name = "use_site";
      rhs_kind = `Output;
      operation = Some ("the shape scheme " ^ literal_name ^ " applied to application #1");
    }
  in
  let d1 = Row.Var (Row.get_var ()) in
  let d2 = Row.get_default_dim ~d:3 () in
  Row.Shape_error
    ( "solved dimensions for axis: mismatch",
      [ Row.Constraint_failed (Row.Dim_eq { d1; d2; origin = [ origin ] }) ] )

let check_literal_kept ~what ~occurrences ~solver_var exn =
  Stdio.printf "error_to_string_hum, %s:\n%s\n" what (human exn);
  List.iter (("error_to_string_hum", human) :: renderers) ~f:(fun (name, render) ->
      let text = render exn in
      p
        (what ^ ": " ^ name ^ " keeps the declared name in every place it appears")
        (List.length (String.substr_index_all text ~may_overlap:false ~pattern:literal_name)
        = occurrences);
      p
        (what ^ ": " ^ name ^ " names the solver's variable 'a")
        (String.is_substring text ~substring:solver_var);
      p_none ~min:1
        (what ^ ": " ^ name ^ " leaves no raw or renamed spelling of the declared id")
        [ "block.'"; "$"; "'b" ]
        ~f:(fun needle ->
          String.is_substring
            (String.substr_replace_all text ~pattern:literal_name ~with_:"")
            ~substring:needle))

let () =
  check_literal_kept ~what:"empty parameter output" ~occurrences:2 ~solver_var:"terminal row ..'a.."
    (caught_empty_parameter ());
  check_literal_kept ~what:"scheme origin" ~occurrences:2 ~solver_var:"failed constraint: 'a = 3"
    (scheme_origin_conflict ())
