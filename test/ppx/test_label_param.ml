open Ocannl.Nn_blocks.DSL_modules
open Verdict.Claims

(* gh-ocannl-1987: where the [string list] of a parameter labelled [label] goes. Before a [()] it
   enriches the result and inline declarations, created at that application; without a [()] they are
   created once, at definition, and it enriches the result's label, at its position among the
   parameters. *)

let%op unit_layer ~label () x = { ul_w } * x
let%op unit_opt ?label () x = x + 1.0
let%op unit_default ?(label = [ "dflt" ]) () x = x + 1.0

let%op unit_shadow ~label () x =
  let label = { shadow_w } * x in
  label + x

let%op unit_after ~label () label = label + 1.0
let%op unit_tensor ~(label : Tensor.t) () x = label + x
let%op unit_operand ~label () x = label + x

let%op unit_tensor_opt ?(label : Tensor.t option) () x =
  match label with Some label -> label + x | None -> x + 1.0

let fallback = TDSL.range 3
let%op unit_tensor_default ?(label = fallback) () x = label + x
let%op unit_ignored ~label:_ () x = relu x

let%op unit_private_name ~label () x =
  let __ocannl_result_label = x + 1.0 in
  __ocannl_result_label + x

let __ocannl_result_label = TDSL.range 3
let%op unit_outer_name ~label () x = __ocannl_result_label + x
let%op unit_inline_name ~label () x = { __ocannl_result_label = 1.0 } + x
let%op late_layer ~label x = { ll_w } * x
let%op late_opt ?label x = x + 1.0
let%op late_default ?(label = [ "dflt" ]) x = x + 1.0
let%op late_after x ~label = relu x
let%op late_literal x = [ 1.; 2. ]

let label (t : Tensor.t) =
  match Ir.Tnode.Label.sexp_of_t t.value.label with
  | Base.Sexp.List xs ->
      List.map (function Base.Sexp.Atom s -> s | _ -> failwith "unexpected label sexp") xs
  | _ -> failwith "unexpected label sexp"

let show what l = Stdio.printf "%s: [%s]\n" what (String.concat "; " l)

let declared (t : Tensor.t) name =
  Test_utils.Node_lookup.find_by_component_exn
    ~tnode:(fun p -> p.Tensor.value)
    (Base.Set.to_list t.params) name

let claim what t expected =
  show what (label t);
  p (what ^ ": the label is as stated") (label t = expected)

(* A parameter's label also names its initialization: only the membership of [l] is claimed. *)
let claim_declared what t name ~has l =
  let d = declared t name in
  show what (label d);
  p
    (Printf.sprintf "%s: %s %s" what (if has then "it carries" else "it does not carry") l)
    (Test_utils.Node_lookup.has_component d.value l = has)

let () =
  let x = TDSL.range ~label:[ "x" ] 3 in
  let lx = label x in
  let y = unit_layer ~label:[ "L" ] () x in
  claim "with (): the result" y [ "*"; "unit_layer"; "L" ];
  claim_declared "with (): the inline declaration" y "ul_w" ~has:true "L";
  claim "with (): ?label given" (unit_opt ~label:[ "O" ] () x) [ "+"; "unit_opt"; "O" ];
  claim "with (): ?label omitted" (unit_opt () x) [ "+"; "unit_opt" ];
  claim "with (): default omitted" (unit_default () x) [ "+"; "unit_default"; "dflt" ];
  claim "with (): default given" (unit_default ~label:[ "G" ] () x) [ "+"; "unit_default"; "G" ];
  let y = unit_shadow ~label:[ "S" ] () x in
  claim "with (): shadowed label" y [ "+"; "unit_shadow"; "S" ];
  claim_declared "with (): shadowed inline declaration" y "shadow_w" ~has:true "S";
  claim "with (): tensor named label after unit" (unit_after ~label:[ "A" ] () x)
    [ "+"; "unit_after"; "A" ];
  claim "with (): annotated tensor label" (unit_tensor ~label:x () x) [ "+"; "unit_tensor" ];
  claim "with (): operand tensor label" (unit_operand ~label:x () x) [ "+"; "unit_operand" ];
  claim "with (): optional tensor given" (unit_tensor_opt ~label:x () x) [ "+"; "unit_tensor_opt" ];
  claim "with (): optional tensor omitted" (unit_tensor_opt () x) [ "+"; "unit_tensor_opt" ];
  claim "with (): default tensor omitted" (unit_tensor_default () x) [ "+"; "unit_tensor_default" ];
  claim "with (): default tensor given"
    (unit_tensor_default ~label:x () x)
    [ "+"; "unit_tensor_default" ];
  claim "with (): ignored label" (unit_ignored ~label:[ "I" ] () x) [ "relu"; "unit_ignored" ];
  claim "with (): capture avoids private-name binders"
    (unit_private_name ~label:[ "P" ] () x)
    [ "+"; "unit_private_name"; "P" ];
  claim "with (): capture avoids outer references"
    (unit_outer_name ~label:[ "R" ] () x)
    [ "+"; "unit_outer_name"; "R" ];
  claim "with (): capture avoids inline names"
    (unit_inline_name ~label:[ "N" ] () x)
    [ "+"; "unit_inline_name"; "N" ];
  let y = late_layer ~label:[ "L" ] x in
  claim "without (): the result" y ([ "*"; "late_layer"; "L" ] @ lx);
  claim_declared "without (): the inline declaration" y "ll_w" ~has:false "L";
  claim "?label given" (late_opt ~label:[ "O" ] x) ([ "+"; "late_opt"; "O" ] @ lx);
  claim "?label omitted" (late_opt x) ([ "+"; "late_opt" ] @ lx);
  claim "?(label = ...) omitted" (late_default x) ([ "+"; "late_default"; "dflt" ] @ lx);
  claim "?(label = ...) given" (late_default ~label:[ "G" ] x) ([ "+"; "late_default"; "G" ] @ lx);
  claim "~label after the tensor" (late_after x ~label:[ "A" ])
    (([ "relu"; "late_after" ] @ lx) @ [ "A" ]);
  claim "without (): numeric literal inherits parameter label" (late_literal x)
    ([ "1,2"; "late_literal" ] @ lx)

(* gh-ocannl-2175: a type constraint preserves translation and the result label. *)
let%op constrained_relu x = (relu x : Tensor.t)

let () =
  let x = TDSL.range ~label:[ "constrained_input" ] 3 in
  claim "type-constrained application" (constrained_relu x)
    ([ "relu"; "constrained_relu" ] @ label x)

let constrained_calls = ref 0

let%op constrained_no_scheme =
  (fun () x ->
     incr constrained_calls;
     relu x
    : unit -> Tensor.t -> Tensor.t)
[@@ocannl.no_scheme]

let () =
  let x = TDSL.range 3 in
  ignore (constrained_no_scheme () x);
  p "type-constrained opt-out: the body runs once" (!constrained_calls = 1)

(* gh-ocannl-2802: a [~binding_label] parameter stands for the binding's name in the result's label,
   so a private core shared by several [%op] functions labels each caller's result as that caller
   would. Inline declarations never take the binding's name, so the core's keep their labels. *)
let%op core_plain ~binding_label () x = relu x [@@ocannl.no_scheme]
let%op core_layer ~(binding_label : string list) ~label () x = { core_w } * x [@@ocannl.no_scheme]

let%op core_shadow ~binding_label () x =
  let binding_label = x + 1.0 in
  binding_label + x
[@@ocannl.no_scheme]

let%op core_late ~binding_label ~label x = x + 1.0 [@@ocannl.no_scheme]

let%op caller_one () =
  let core = core_plain ~binding_label:[ "caller_one" ] () in
  fun x -> core x

let%op caller_two ~label () =
  let core = core_layer ~binding_label:[ "caller_two" ] ~label () in
  fun x -> core x

let () =
  let x = TDSL.range ~label:[ "x" ] 3 in
  let lx = label x in
  claim "binding_label: one caller" (caller_one () x) [ "relu"; "caller_one" ];
  claim "binding_label: given directly"
    (core_plain ~binding_label:[ "direct" ] () x)
    [ "relu"; "direct" ];
  let y = caller_two ~label:[ "L" ] () x in
  claim "binding_label: another caller, with its label" y [ "*"; "caller_two"; "L" ];
  claim_declared "binding_label: the core's inline declaration" y "core_w" ~has:true "L";
  claim_declared "binding_label: the core's inline declaration" y "core_w" ~has:false "caller_two";
  claim "binding_label: shadowed in the body" (core_shadow ~binding_label:[ "S" ] () x) [ "+"; "S" ];
  claim "binding_label: without ()"
    (core_late ~binding_label:[ "B" ] ~label:[ "L" ] x)
    ([ "+"; "B"; "L" ] @ lx)

let%op core_late_shadow ~binding_label x =
  let binding_label = x + 1.0 in
  binding_label + x
[@@ocannl.no_scheme]

let%op core_late_cases ~binding_label = function x -> relu x [@@ocannl.no_scheme]

let () =
  let x = TDSL.range ~label:[ "x" ] 3 in
  claim "binding_label: without (), over function cases"
    (core_late_cases ~binding_label:[ "C" ] x)
    [ "relu"; "C" ];
  claim "binding_label: without (), shadowed in the body"
    (core_late_shadow ~binding_label:[ "S" ] x)
    ([ "+"; "S" ] @ label x)

(* gh-ocannl-2802: a tensor named [binding_label] stays a tensor, as one named [label] does. *)
let%op tensor_binding_label ~(binding_label : Tensor.t) x = binding_label + x
let%op tensor_binding_label_late () ~(binding_label : Tensor.t) x = binding_label + x

let () =
  let x = TDSL.range ~label:[ "x" ] 3 in
  claim "a tensor named binding_label: without ()"
    (tensor_binding_label ~binding_label:x x)
    ([ "+"; "tensor_binding_label" ] @ label x @ label x);
  claim "a tensor named binding_label: after ()"
    (tensor_binding_label_late () ~binding_label:x x)
    [ "+"; "tensor_binding_label_late" ]

let%op tensor_binding_label_returned () =
  let apply = Fun.id in
  fun ~(binding_label : Tensor.t) x -> binding_label + apply x

(* Unannotated, by its operand use in the returned function's own body. *)
let%op tensor_binding_label_returned_operand () =
  let apply = Fun.id in
  fun ~binding_label x -> binding_label + apply x

(* The operand of an operator that the returned function's scope binds, and not of the embedding of
   that name (gh-ocannl-3197). *)
let%op tensor_binding_label_own_operator () =
  let ( !.. ) t = neg t in
  fun ~binding_label x -> x + (binding_label *. 2.0 |> ( !.. ))

let%op tensor_binding_label_own_parameter () =
 fun ~embed:( !.. ) ~binding_label x -> x + (binding_label *. 2.0 |> ( !.. ))

let%op tensor_binding_label_late_operand () ~binding_label x = binding_label + x

let%op tensor_binding_label_returned_cases () =
  let apply = Fun.id in
  fun ~binding_label -> function x -> binding_label + apply x

let () =
  let x = TDSL.range ~label:[ "x" ] 3 in
  claim "a tensor named binding_label: in the function () returns"
    (tensor_binding_label_returned () ~binding_label:x x)
    [ "+"; "tensor_binding_label_returned" ];
  claim "a tensor named binding_label: an operand in the function () returns"
    (tensor_binding_label_returned_operand () ~binding_label:x x)
    [ "+"; "tensor_binding_label_returned_operand" ];
  claim "a tensor named binding_label: an operand of an operator bound around that function"
    (tensor_binding_label_own_operator () ~binding_label:x x)
    [ "+"; "tensor_binding_label_own_operator" ];
  claim "a tensor named binding_label: an operand of an operator that function takes"
    (tensor_binding_label_own_parameter () ~embed:(fun t -> NTDSL.O.(~-t)) ~binding_label:x x)
    [ "+"; "tensor_binding_label_own_parameter" ];
  claim "a tensor named binding_label: an operand in the cases () returns"
    (tensor_binding_label_returned_cases () ~binding_label:x x)
    [ "+"; "tensor_binding_label_returned_cases" ];
  claim "a tensor named binding_label: an operand after ()"
    (tensor_binding_label_late_operand () ~binding_label:x x)
    [ "+"; "tensor_binding_label_late_operand" ]
