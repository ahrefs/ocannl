open Ocannl.Operation.DSL_modules
open Verdict.Claims

(* Each wrapper must translate its child and lift its parameter to the unit stage. *)
let%op under_try () fail =
  try if fail then [%oc raise Exit] else { normal } with Exit -> { recovered }
[@@ocannl.no_scheme]

let%op under_lazy () () = lazy { delayed } [@@ocannl.no_scheme]
let%op under_constructor () = Some { wrapped } [@@ocannl.no_scheme]
let%op under_variant () = `Tensor { tagged } [@@ocannl.no_scheme]
let ( let* ) x f = f x
let ( and* ) x y = (x, y)

let%op under_letop () =
  let* x = { first } and* y = { second } in
  x + y + { body }
[@@ocannl.no_scheme]

(* A sibling binding's pattern is not in scope in these right-hand sides. *)
let%op letop_outer_scope ~n () =
  let* n = { sized; o = [ n ] } and* other = { also_sized; o = [ n ] } in
  n + other
[@@ocannl.no_scheme]

let has_label_component name (t : Tensor.t) =
  match Ir.Tnode.Label.sexp_of_t t.Tensor.value.label with
  | Base.Sexp.List xs ->
      List.exists (function Base.Sexp.Atom s -> String.equal s name | _ -> false) xs
  | _ -> false

let () =
  let choose = under_try () in
  p "try body parameter is shared" (choose false == choose false);
  p "try handler parameter is shared" (choose true == choose true);
  p "try body and handler parameters differ" (choose false != choose true);
  let t = under_lazy () in
  p "lazy parameter is shared" (Lazy.force (t ()) == Lazy.force (t ()));
  let wrapped = under_constructor () in
  p "constructor contains a tensor"
    (match wrapped with Some t -> has_label_component "wrapped" t | None -> false);
  p "variant contains a tensor"
    (match under_variant () with `Tensor t -> has_label_component "tagged" t);
  p "let operators construct a tensor" (has_label_component "under_letop" (under_letop ()))

let () =
  p "let operator right-hand sides retain outer scope"
    (has_label_component "letop_outer_scope" (letop_outer_scope ~n:3 ()))

(* A binding operator's body is an implicit callback: captures belong to each invocation. *)
let capture_callbacks xs =
  let ( let* ) xs f = List.map f xs in
  [%op
    let* x = [%oc xs] in
    let y = x ++ "a => a" [ "a" ] in
    (y, a)]

let () =
  let outputs = capture_callbacks [ TDSL.range 3; TDSL.range 5 ] in
  p "binding operator callbacks get fresh dimension captures"
    (match outputs with [ (_, a); (_, b) ] -> a.Shape.uid <> b.Shape.uid | _ -> false)

type pair = Pair of Tensor.t * Tensor.t

let%op under_pair () = Pair ({ left }, { right }) [@@ocannl.no_scheme]

let%op under_tuple_option () = Some ({ optional_left }, ({ optional_right }, { nested }))
[@@ocannl.no_scheme]

let%op under_tuple_variant () = `Pair ({ variant_left }, { variant_right }) [@@ocannl.no_scheme]

let%op labelled_letop () =
  let* h = { operand } + 1.0 in
  h
[@@ocannl.no_scheme]

let named name (t : Tensor.t) = has_label_component name t

let () =
  p "constructor tuple payload expands both fields"
    (match under_pair () with Pair (a, b) -> named "left" a && named "right" b && a != b);
  p "nested tuple payloads preserve grouping"
    (match under_tuple_option () with
    | Some (a, (b, c)) -> named "optional_left" a && named "optional_right" b && named "nested" c
    | None -> false);
  p "variant tuple payload expands both fields"
    (match under_tuple_variant () with
    | `Pair (a, b) -> named "variant_left" a && named "variant_right" b && a != b);
  p "binding operator right-hand side carries its pattern label" (named "h" (labelled_letop ()))
