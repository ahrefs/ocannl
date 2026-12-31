open Ocannl
open Nn_blocks.DSL_modules

(* An operator that [%op] replaces by the DSL's own ([**.], [!.], [!..], [|>] and the einsum
   operators) is the user's where the definition binds it, in an operand as in the result
   (gh-ocannl-3223). Every case also type-checks with the DSL's operator, so only the values tell.
   What is refused is in [test_param_errors].

   The reverse holds for a name that the program does not write: the einsum operators and the block
   tensors expand to calls of [einsum1], [stack] and the like, which are the DSL's whatever the
   definition binds under those names (gh-ocannl-3226). *)

(* A binding whose call goes to the DSL is unused, and so is the outer of two [open]s. Keep that a
   wrong value here, not an error of the dev profile. *)
[@@@warning "-26-27-32-33-39"]

(* The references: the same definitions, under names that the DSL does not have. *)

let%op other_power a =
  let my_op b _ = NTDSL.O.relu b in
  neg (my_op a 2.0)

let%op other_embedding a =
  let my_op x = NTDSL.O.neg x in
  a + my_op 2.0

let%op other_pipeline a =
  let double b = b + b in
  let my_op b f = NTDSL.O.neg (f b) in
  neg (my_op a double)

let%op other_einsum a =
  let my_op b _ = NTDSL.O.relu b in
  neg (my_op a "i => i")

(* Each operator that [%op] replaces. *)

let%op power a =
  let ( **. ) b _ = NTDSL.O.relu b in
  neg (a **. 2.0)

let%op embedding a =
  let ( !. ) x = NTDSL.O.neg x in
  a + !.2.0

let%op integer_embedding a =
  let ( !.. ) x = NTDSL.O.neg x in
  a + !..2

let%op pipeline a =
  let double b = b + b in
  let ( |> ) b f = NTDSL.O.neg (f b) in
  neg (a |> double)

let%op einsum_sum a =
  let ( ++ ) b _ = NTDSL.O.relu b in
  neg (a ++ "i => i")

let%op einsum_max a =
  let ( @^^ ) b _ = NTDSL.O.relu b in
  neg (a @^^ "i => i")

let%op concatenation a =
  let ( ++^ ) b _ = NTDSL.O.relu b in
  neg (a ++^ "i => i")

(* A local function named like an einsum form takes any string: it is no spec, and [stride] is a
   tensor beside it (gh-ocannl-3218). The local [concat] gets its array as the block tensor that any
   other function would. *)

let%op named_form a stride =
  let einsum1 (_ : string) x = NTDSL.O.neg x in
  einsum1 "stride*i => i" a + stride

let%op named_form_parameter ~einsum1 a stride = einsum1 "stride*i => i" a + stride

let%op piped_named_form a stride =
  let einsum1 (_ : string) x = NTDSL.O.neg x in
  (a |> einsum1 "stride*i => i") + stride

let%op named_concat a =
  let concat (_ : string) x = NTDSL.O.neg x in
  concat "i; j => i^j" [| a |] ++ "...|i => i"

let%op piped_named_concat a =
  let concat (_ : string) x = NTDSL.O.neg x in
  ([| a |] |> concat "i; j => i^j") ++ "...|i => i"

(* Under a DSL's [O], its operators and functions are the DSL's again (gh-ocannl-3218). *)
let%op power_under_dsl_open ~pow:( **. ) x = NTDSL.O.(x **. 2.0) + (x **. 2.0)

let%op power_initializer_under_dsl_open x () =
  {
    w =
      (let ( **. ) b _ = NTDSL.neg b in
       if false then x **. 0.0 else NTDSL.O.(x **. 2.0));
  }

let%op named_form_under_dsl_open ~einsum1 ~k:stride a =
  NTDSL.O.(einsum1 "stride*i => i" a) + einsum1 "i" a

(* And in an inline declaration, which is lifted out of an [open] around it. *)
let%op result_under_open_inside ~neg a () =
  {
    w =
      (let open! NTDSL.O in
       neg a);
  }
  + neg a

let%op arm_under_open_inside ~neg ~k a () =
  {
    w =
      (let open! NTDSL.O in
       match k with 0 -> neg a | _ -> relu a);
  }
  + neg a

let%op arm_under_open_around ~neg ~k a () =
  (let open! NTDSL.O in
   { w = (match k with 0 -> neg a | _ -> relu a) })
  + neg a

let%op operand_under_open_inside ~stretch a () =
  (let open! NTDSL.O in
   { w = NTDSL.neg NTDSL.O.(stretch a) })
  + stretch a

let%op operand_under_open_around a () =
  let stretch t = NTDSL.O.neg t in
  (let open! NTDSL.O in
   { w = NTDSL.neg (stretch a) })
  + stretch a

(* Each position of a call. *)

let%op result a =
  let ( **. ) b _ = NTDSL.O.relu b in
  a **. 2.0

let%op right_hand_side a =
  let ( **. ) b _ = NTDSL.O.relu b in
  let y = a **. 2.0 in
  neg y

let initializer_operand a =
  [%op
    {
      w =
        (let ( **. ) b _ = NTDSL.O.relu b in
         neg (a **. 2.0));
    }]

(* Each binding form, in its scope. *)

(* Not in scope in its own right-hand side: that power is the DSL's. *)
let%op let_outer_name a =
  let ( **. ) b _ = NTDSL.O.relu b - (b **. 2.0) in
  neg (a **. 2.0)

let%op let_rec ~again a =
  let rec ( **. ) b e =
    if Stdlib.(!again > 0) then (
      decr again;
      neg (b **. e))
    else NTDSL.O.relu b
  in
  neg (a **. 2.0)

(* The first use is the DSL's. *)
let%op branch_scope a =
  neg (a **. 2.0)
  +
  let ( **. ) b _ = NTDSL.O.relu b in
  neg (a **. 2.0)

let relu_power b _ = NTDSL.O.relu b
let%op parameter ~pow:( **. ) a = neg (a **. 2.0)
let%op inner_parameter ~pow a = (fun ( **. ) -> neg (a **. 2.0)) pow
let%op match_case ~pow a = match pow with ( **. ) -> neg (a **. 2.0)
let%op function_case ~pow a = (function ( **. ) -> neg (a **. 2.0)) pow

exception Power of (Tensor.t -> Tensor.t -> Tensor.t)

let%op try_case ~pow a = try raise (Power pow) with Power ( **. ) -> neg (a **. 2.0)
let ( let* ) x f = f x

let%op binding_operator ~pow a =
  let* ( **. ) = pow in
  neg (a **. 2.0)

(* A parameter before the [()] is in scope where the inline declaration is created. *)

let%op power_before_unit ~pow:( **. ) a () = { w = a **. 2.0 }
let%op embedding_before_unit ~embed:( !. ) () = { w = !.2.0 }

(* The names an [open] brings in are unknown to the PPX: the power is the DSL's. Bound outside the
   [open] too, the name is left to OCaml, for which the [open] wins. *)

module Own_power = struct
  let ( **. ) b _ = NTDSL.O.relu b
end

let%op name_from_open a =
  let open! Own_power in
  neg (a **. 2.0)

let%op let_then_open a =
  let ( **. ) b _ = b in
  let open! Own_power in
  neg (a **. 2.0)

(* A local function with the name of the DSL's that an operator or a block tensor stands for. *)

let%op beside_einsum1 a =
  let einsum1 ?label:_ _ x = NTDSL.O.relu x in
  neg (a ++ "i => i")

let%op beside_einmax1 a =
  let einmax1 ?label:_ _ x = NTDSL.O.relu x in
  neg (a @^^ "i => i")

let%op beside_einsum a =
  let einsum ?label:_ _ x _ = NTDSL.O.relu x in
  neg (a +* "i; i => i" a)

let%op beside_outer_sum a =
  let outer_sum ?label:_ _ x _ = NTDSL.O.relu x in
  neg (a +++ "i; i => i" a)

let%op beside_tropical a =
  let tropical ?label:_ _ x _ = NTDSL.O.relu x in
  neg (a @^+ "i; i => i" a)

let%op beside_concat a =
  let concat ?label:_ spec xs = NTDSL.O.(relu (concat spec xs)) in
  (a, a) ++^ "i; j => i^j" ++ "i => 0"

let%op beside_stack_list a =
  let stack ?label:_ axis xs = NTDSL.O.(relu (stack axis xs)) in
  [ a; a ] ++ "ji => i"

let%op beside_stack_array a =
  let stack ?label:_ axis xs = NTDSL.O.(relu (stack axis xs)) in
  [| a; a |] ++ "j|i => i"

let%op beside_stack_tuple a =
  let stack ?label:_ axis xs = NTDSL.O.(relu (stack axis xs)) in
  let y = [ (a, a) ] in
  y ++ "j->ki => i"

let%op beside_parameter ~einsum1 a =
  ignore einsum1;
  neg (a ++ "i => i")

let%op beside_open a =
  let open! struct
    let einsum1 ?label:_ _ x = NTDSL.O.relu x
  end in
  neg (a ++ "i => i")

(* In an initializer. A parameter bound after the [()] is in [test_param_errors]. *)
let%op beside_before_unit ~einsum1 a () = { w = neg (a ++ "i => i") }

(* [%cd] opens [NTDSL.O] around the definition, so its own parameter is what could capture. *)
let%cd assign_beside ~einsum1 dst a =
  ~~("assign_beside";
     dst =: a ++ "i => i")

(* [%cd] refuses an own operator where it would replace it (gh-ocannl-3227, see
   [test_cd_own_operators]). It calls one of another name, and one in an operand that keeps its
   name. Under [NTDSL.O] the DSL's operator is meant. *)
let%cd assign_other_name ~power dst a =
  ~~("assign_other_name";
     dst =: power a 2.0)

let%cd assign_operand ~times:( *. ) dst a =
  ~~("assign_operand";
     dst =: neg (a *. a))

let%cd assign_under_ntdsl ~pow:( **. ) dst a =
  ~~("assign_under_ntdsl";
     NTDSL.O.(dst =: a **. 2.0))

(* An [open] of a DSL's operators chooses the DSL of the operators that the PPX qualifies. *)
let%op under_ntdsl a = NTDSL.O.(a ++ "i => i")
let%op under_tdsl a = NTDSL.O.(TDSL.O.(a ++ "i => i"))
let%op stack_under_ntdsl a = NTDSL.O.[ a; a ]
let%op power_under_ntdsl x = x *. NTDSL.O.(x **. 2.0)

(* [relu] uses the [open], so no warning would tell that the power does not (gh-ocannl-3253). *)
let%op power_or_relu_under_ntdsl x = x *. NTDSL.O.(if true then x **. 2 else relu x)
let%op power_or_relu x = x *. if true then x **. 2 else relu x
let%op power_under_tdsl x = x *. NTDSL.O.(TDSL.O.(x **. 2.0))

(* The module path of the [open] may be longer than the generated one. *)
let%op power_initializer_under_ntdsl a () = { w = Ocannl.Nn_blocks.DSL_modules.NTDSL.O.(a **. 2.0) }

(* The [open] chooses the DSL also where its name has another meaning at the operator. *)
module type Exponent = sig
  val p : float
end

let%op power_dsl_rebound x =
  x
  *. NTDSL.O.(
       let module NTDSL = TDSL in
       ignore NTDSL.O.relu;
       x **. 2.0)

let%op power_alias_rebound x =
  x
  *. NTDSL.O.(
       let module Ocannl_opened_dsl = TDSL in
       ignore Ocannl_opened_dsl.O.relu;
       x **. 2.0)

(* The path of the [open] itself may name a module as the alias is named. Captured by the alias, the
   [open] would mean the inner [NTDSL], or no module at all. *)
module Path_with_inner_dsl = struct
  module Ocannl_opened_dsl = struct
    module NTDSL = struct
      include NTDSL
      module NTDSL = TDSL
    end
  end

  let%op power x =
    x
    *. Ocannl_opened_dsl.NTDSL.O.(
         let module E = struct
           let p = 2.0
         end in
         x + (x **. E.p))
end

module Path_without_inner_dsl = struct
  module Ocannl_opened_dsl = struct
    module NTDSL = NTDSL
  end

  let%op power x =
    x
    *. Ocannl_opened_dsl.NTDSL.O.(
         let module E = struct
           let p = 2.0
         end in
         x + (x **. E.p))
end

(* The alias's name is written only where a signature declares it. *)
module Has_alias_name = struct
  module Ocannl_opened_dsl = TDSL
end

let%op power_alias_in_signature x =
  x
  *. NTDSL.O.(
       if true then
         let open! (
           Has_alias_name :
             sig
               module Ocannl_opened_dsl : module type of TDSL
             end)
         in
         x **. 2.0
       else x **. 2.0)

let%op power_dsl_replaced x =
  x
  *. NTDSL.O.(
       let module NTDSL = struct
         let p = 2.0
       end in
       relu x **. NTDSL.p)

let%op power_dsl_unpacked ~exponent x =
  x *. NTDSL.O.(match exponent with (module NTDSL : Exponent) -> x **. NTDSL.p)

let%op einsum_dsl_rebound x =
  x
  *. NTDSL.O.(
       let open! struct
         module NTDSL = TDSL
       end in
       ignore NTDSL.O.relu;
       x ++ "i => i")

let%op power_initializer_nested_open a () =
  {
    w =
      NTDSL.O.(
        let open! Own_power in
        a **. 2.0);
  }

let%cd cd_power a = a **. 2.0
let%cd cd_power_under_tdsl a = TDSL.O.(a **. 2.0)
let%cd cd_integer_power_under_tdsl a = TDSL.O.(a **. 2)

[%%extend_dsls
let ext_other_power a =
  let my_op b _ = NTDSL.O.relu b in
  neg (my_op a 2.0)

let ext_power a =
  let ( **. ) b _ = NTDSL.O.relu b in
  neg (a **. 2.0)

let ext_parameter ~pow:( **. ) a = neg (a **. 2.0)

let ext_right_hand_side a =
  let ( **. ) b _ = NTDSL.O.relu b in
  let y = a **. 2.0 in
  neg y

let ext_embedding a =
  let ( !. ) x = NTDSL.O.neg x in
  a + !.2.0

let ext_pipeline a =
  let double b = b + b in
  let ( |> ) b f = NTDSL.O.neg (f b) in
  neg (a |> double)

let ext_einsum a =
  let ( ++ ) b _ = NTDSL.O.relu b in
  neg (a ++ "i => i")

let ext_beside_einsum1 a =
  let einsum1 ?label:_ _ x = NTDSL.O.relu x in
  neg (a ++ "i => i")

(* The escape around the result does not hide the definition's own name from its operands. *)
let ext_escaped a =
  let ( **. ) b _ = NTDSL.O.relu b in
  [%oc NTDSL.neg (a **. 2.0)]]

(* The [open] chooses the DSL of a definition's result, too (gh-ocannl-3272). Where the result
   itself does not need the [open], [relu] in the other branch uses it, so that no warning tells. *)
module Extended_result = struct
  [%%extend_dsls
  let own_sum x = x + x
  let power x = NTDSL.O.(if true then x **. 2.0 else relu x)
  let sum x = NTDSL.O.(if true then x + x else relu x)
  let tupled_sum x = NTDSL.O.(if true then add (x, x) else relu x)
  let sum_under_tdsl x = NTDSL.O.(TDSL.O.(if true then x + x else relu x))
  let sum_around_tdsl x = TDSL.O.(NTDSL.O.(if true then x + x else relu x))

  let sum_dsl_rebound x =
    NTDSL.O.(
      let open! struct
        module NTDSL = TDSL
      end in
      ignore NTDSL.O.relu;
      if true then x + x else relu x)]

  (* The head is a function that only an extension has. *)
  module Chained = struct
    open DSL_modules

    [%%extend_dsls let sum x = NTDSL.O.(if true then own_sum x else relu x)]
  end

  (* A definition is not recursive: in either extended module, the opened DSL is the one from before
     the extension, also where a definition has the name of the operation. *)
  module Override = struct
    [%%extend_dsls
    let sub a b =
      let open! TDSL.O in
      b - a]
  end

  module Sibling = struct
    [%%extend_dsls
    let add a b = a - b

    let twice x =
      let open! TDSL.O in
      x + x]
  end

  module Other_arity = struct
    [%%extend_dsls
    let add x =
      let open! TDSL.O in
      x + x]
  end
end

let () =
  let source = Tensor.term_init [| 2.; -4.; 8.; -16. |] ~grad_spec:Prohibit_grad () in
  (* The initializers read [source]. *)
  let ctx =
    Train.forward_once
      ~requests:[ (source.Tensor.value, Materialize) ]
      (Context.cpu ()) (TDSL.O.neg source)
  in
  let zero = NTDSL.number 0.0 in
  let relu = [| 2.; 0.; 8.; 0. |] and neg_relu = [| -2.; 0.; -8.; 0. |] in
  let minus_two = [| 0.; -6.; 6.; -18. |] and doubled = [| 4.; -8.; 16.; -32. |] in
  let negated = [| -2.; 4.; -8.; 16. |] and neg_doubled = [| -4.; 8.; -16.; 32. |] in
  let relu_einsum1 ?label:_ _ x = NTDSL.O.relu x in
  let neg_square = [| -4.; -16.; -64.; -256. |] in
  let pow = relu_power in
  let op =
    [
      ("a power of another name", other_power source, neg_relu);
      ("an embedding of another name", other_embedding source, minus_two);
      ("a pipeline of another name", other_pipeline source, doubled);
      ("an einsum of another name", other_einsum source, neg_relu);
      ("**.", power source, neg_relu);
      ("!.", embedding source, minus_two);
      ("!..", integer_embedding source, minus_two);
      ("|>", pipeline source, doubled);
      ("++", einsum_sum source, neg_relu);
      ("@^^", einsum_max source, neg_relu);
      ("++^", concatenation source, neg_relu);
      ("the result", result source, relu);
      ("a right-hand side", right_hand_side source, neg_relu);
      ("an operand of an initializer", initializer_operand source, neg_relu);
      ("let over the DSL's name", let_outer_name source, [| 2.; 16.; 56.; 256. |]);
      ("let rec, called again once", let_rec ~again:(ref 1) source, relu);
      ("a use outside the let", branch_scope source, [| -6.; -16.; -72.; -256. |]);
      ("parameter", parameter ~pow source, neg_relu);
      ("inner parameter", inner_parameter ~pow source, neg_relu);
      ("match case", match_case ~pow source, neg_relu);
      ("function case", function_case ~pow source, neg_relu);
      ("try case", try_case ~pow source, neg_relu);
      ("binding operator", binding_operator ~pow source, neg_relu);
      ( "**. before (), in an initializer",
        power_before_unit ~pow:(fun b _ -> NTDSL.relu b) source (),
        relu );
      ( "!. before (), in an initializer",
        embedding_before_unit ~embed:(fun _ -> NTDSL.relu source) (),
        relu );
      ("a name from an open", name_from_open source, neg_square);
      ("a local einsum1", named_form source zero, negated);
      ( "a parameter einsum1",
        named_form_parameter ~einsum1:(fun _ x -> NTDSL.O.neg x) source zero,
        negated );
      ("a pipeline into a local einsum1", piped_named_form source zero, negated);
      ("a local concat", named_concat source, negated);
      ("a pipeline into a local concat", piped_named_concat source, negated);
      ( "**. under NTDSL.O, beside a parameter **.",
        power_under_dsl_open ~pow:(fun x _ -> NTDSL.O.neg x) source,
        [| 2.; 20.; 56.; 272. |] );
      ( "**. under NTDSL.O, beside a local **. of an initializer",
        power_initializer_under_dsl_open source (),
        [| 4.; 16.; 64.; 256. |] );
      ( "einsum1 under NTDSL.O, beside a parameter einsum1",
        named_form_under_dsl_open ~einsum1:(fun _ x -> NTDSL.O.(x + x)) ~k:1 source,
        [| 6.; -12.; 24.; -48. |] );
      ( "neg under an open in an initializer, beside a parameter neg",
        result_under_open_inside ~neg:(fun ?label:_ x -> NTDSL.O.(x + x)) source (),
        [| 2.; -4.; 8.; -16. |] );
      ( "neg in an arm under an open in an initializer",
        arm_under_open_inside ~neg:(fun ?label:_ x -> NTDSL.O.(x + x)) ~k:0 source (),
        [| 2.; -4.; 8.; -16. |] );
      ( "neg in an arm of an initializer under an open",
        arm_under_open_around ~neg:(fun ?label:_ x -> NTDSL.O.(x + x)) ~k:0 source (),
        [| 2.; -4.; 8.; -16. |] );
      ( "stretch under an open in an operand of an initializer",
        operand_under_open_inside ~stretch:(fun x -> NTDSL.O.(x + x)) source (),
        [| 2.; -4.; 8.; -16. |] );
      ( "stretch in an initializer under an open, beside a local stretch",
        operand_under_open_around source (),
        [| -4.; 8.; -16.; 32. |] );
      ("let, then an open", let_then_open source, neg_relu);
      ("++ beside a local einsum1", beside_einsum1 source, negated);
      ("@^^ beside a local einmax1", beside_einmax1 source, negated);
      ("+* beside a local einsum", beside_einsum source, neg_square);
      ("+++ beside a local outer_sum", beside_outer_sum source, neg_doubled);
      ("@^+ beside a local tropical", beside_tropical source, neg_doubled);
      ("++^ beside a local concat", beside_concat source, [| -20. |]);
      ("[a; a] beside a local stack", beside_stack_list source, doubled);
      ("[|a; a|] beside a local stack", beside_stack_array source, doubled);
      ("(a, a) beside a local stack", beside_stack_tuple source, doubled);
      ("++ beside a parameter einsum1", beside_parameter ~einsum1:relu_einsum1 source, negated);
      ("++ beside an einsum1 from an open", beside_open source, negated);
      ( "++ in an initializer, beside a parameter einsum1",
        beside_before_unit ~einsum1:relu_einsum1 source (),
        negated );
      ( "**. under an open, in an initializer",
        power_initializer_under_ntdsl source (),
        [| 4.; 16.; 64.; 256. |] );
      ( "**. under two opens, in an initializer",
        power_initializer_nested_open source (),
        [| 4.; 16.; 64.; 256. |] );
    ]
  in
  let tdsl =
    let open DSL_modules.TDSL.O in
    [
      ("a power of another name", ext_other_power source, neg_relu);
      ("**.", ext_power source, neg_relu);
      ("parameter", ext_parameter ~pow source, neg_relu);
      ("a right-hand side", ext_right_hand_side source, neg_relu);
      ("!.", ext_embedding source, minus_two);
      ("|>", ext_pipeline source, doubled);
      ("++", ext_einsum source, neg_relu);
      ("++ beside a local einsum1", ext_beside_einsum1 source, negated);
      ("an escaped result", ext_escaped source, neg_relu);
      ("a sub that swaps", Extended_result.Override.DSL_modules.TDSL.O.sub source zero, negated);
      ("+ beside an own add", Extended_result.Sibling.DSL_modules.TDSL.O.twice source, doubled);
      ("+ in a unary add", Extended_result.Other_arity.DSL_modules.TDSL.O.add source, doubled);
    ]
  in
  let ntdsl =
    let open DSL_modules.NTDSL.O in
    [
      ("a power of another name", ext_other_power source, neg_relu);
      ("**.", ext_power source, neg_relu);
      ("parameter", ext_parameter ~pow source, neg_relu);
      ("a sub that swaps", Extended_result.Override.DSL_modules.NTDSL.O.sub source zero, negated);
      ("+ beside an own add", Extended_result.Sibling.DSL_modules.NTDSL.O.twice source, doubled);
      ("+ in a unary add", Extended_result.Other_arity.DSL_modules.NTDSL.O.add source, doubled);
    ]
  in
  let cases =
    List.concat_map
      (fun (dsl, cases) -> List.map (fun (name, t, expected) -> (dsl, name, t, expected)) cases)
      [ ("%op", op); ("extended TDSL", tdsl); ("extended NTDSL", ntdsl) ]
  in
  let requests =
    List.concat_map
      (fun (_, _, t, _) ->
        [ (t.Tensor.value, Ir.Tnode.Materialize); (t.Tensor.value, Ir.Tnode.Observe) ])
      cases
  in
  let combined = List.fold_left (fun acc (_, _, t, _) -> TDSL.O.add acc t) source cases in
  let ctx = Train.forward_once ~requests ctx combined in
  List.iter
    (fun (dsl, name, t, expected) ->
      Verdict.Claims.pf "%s, %s: the definition computes its expected values" dsl name
        (Array.for_all2 Float.equal (Context.get_values ctx t.Tensor.value) expected))
    cases;
  let differentiable t = Option.is_some t.Tensor.diff in
  let leaf = Tensor.term_init [| 1.; 2. |] ~output_dims:[ 2 ] ~grad_spec:Require_grad () in
  Verdict.Claims.p "NTDSL.O.(a ++ spec) takes no gradient" (not (differentiable (under_ntdsl leaf)));
  Verdict.Claims.p "NTDSL.O.([ a; a ]) takes no gradient"
    (not (differentiable (stack_under_ntdsl leaf)));
  Verdict.Claims.p "the innermost open chooses: TDSL.O.(a ++ spec) takes one"
    (differentiable (under_tdsl leaf));
  Verdict.Claims.p "%cd: a **. 2.0 takes no gradient" (not (differentiable (cd_power leaf)));
  Verdict.Claims.p "%cd: TDSL.O.(a **. 2.0) takes one" (differentiable (cd_power_under_tdsl leaf));
  Verdict.Claims.p "%cd: TDSL.O.(a **. 2) takes one"
    (differentiable (cd_integer_power_under_tdsl leaf));
  (* At x = 3 and -2, [x *. (x **. 2)] has the slope 3x², and x² where the power is cut. *)
  let slope_is what f expected =
    let x = Tensor.term_init [| 3.; -2. |] ~output_dims:[ 2 ] ~grad_spec:Require_grad () in
    let grad = (Option.get x.Tensor.diff).grad in
    let ctx, routine =
      Train.to_routine
        ~requests:[ (grad, Observe) ]
        (Context.cpu ()) Ir.Indexing.Empty
        (Train.grad_update (TDSL.O.einsum1 "i => 0" (f x)))
    in
    Train.run ctx routine;
    Verdict.Claims.pf "the gradient of %s" what
      (Array.for_all2 Float.equal (Context.get_values ctx grad) expected)
  in
  let whole = [| 27.; 12. |] and cut = [| 9.; 4. |] in
  slope_is "x *. NTDSL.O.(x **. 2.0) has nothing from the power" power_under_ntdsl cut;
  slope_is "the power beside a relu under NTDSL.O has nothing from the power"
    power_or_relu_under_ntdsl cut;
  slope_is "the same expression without NTDSL.O has the power's" power_or_relu whole;
  slope_is "the power under NTDSL.O.(TDSL.O.(...)) has the power's" power_under_tdsl whole;
  slope_is "the power where NTDSL is rebound to TDSL under NTDSL.O has nothing from the power"
    power_dsl_rebound cut;
  slope_is "the power where the body has a module of the alias's name has nothing from the power"
    power_alias_rebound cut;
  slope_is "the sum under an open whose path has the alias's name has nothing from the sum"
    Path_with_inner_dsl.power [| 12.; 2. |];
  slope_is "the sum under an open whose path has it, with no inner DSL, has nothing from the sum"
    Path_without_inner_dsl.power [| 12.; 2. |];
  slope_is "the power under a signature that declares the alias's name has nothing from the power"
    power_alias_in_signature cut;
  slope_is "the power where a module without O replaces NTDSL has nothing from the power"
    power_dsl_replaced [| 9.; 0. |];
  slope_is "the power where NTDSL is unpacked under NTDSL.O has nothing from the power"
    (power_dsl_unpacked
       ~exponent:
         (module struct
           let p = 2.0
         end))
    cut;
  slope_is "the einsum where an open rebinds NTDSL has nothing from the einsum" einsum_dsl_rebound
    [| 3.; -2. |];
  (* [x *. (x + x)] has the slope 4x, and 2x where the sum is cut. *)
  let extended_slope_is what f expected =
    slope_is ("x *. f x, where f is " ^ what) (fun x -> TDSL.O.(x *. f x)) expected
  in
  let whole_sum = [| 12.; -8. |] and cut_sum = [| 6.; -4. |] in
  let module Extended = Extended_result.DSL_modules in
  let module Chained = Extended_result.Chained.DSL_modules in
  extended_slope_is "an extended TDSL's power under NTDSL.O, has nothing from f"
    Extended.TDSL.O.power cut;
  extended_slope_is "an extended TDSL's sum under NTDSL.O, has nothing from f" Extended.TDSL.O.sum
    cut_sum;
  extended_slope_is "an extended TDSL's add of a tuple under NTDSL.O, has nothing from f"
    Extended.TDSL.O.tupled_sum cut_sum;
  extended_slope_is "an extended TDSL's sum under no open, has f's" Extended.TDSL.O.own_sum
    whole_sum;
  extended_slope_is "an extended TDSL's sum under NTDSL.O.(TDSL.O.(...)), has f's"
    Extended.TDSL.O.sum_under_tdsl whole_sum;
  extended_slope_is "an extended NTDSL's sum under NTDSL.O.(TDSL.O.(...)), has f's"
    Extended.NTDSL.O.sum_under_tdsl whole_sum;
  extended_slope_is "an extended TDSL's sum under TDSL.O.(NTDSL.O.(...)), has nothing from f"
    Extended.TDSL.O.sum_around_tdsl cut_sum;
  extended_slope_is "an extended TDSL's sum where an open rebinds NTDSL, has nothing from f"
    Extended.TDSL.O.sum_dsl_rebound cut_sum;
  extended_slope_is "an extended TDSL's call of an extension under NTDSL.O, has nothing from f"
    Chained.TDSL.O.sum cut_sum;
  (* [x *. (1 - x)] has the slope 1 - 2x. *)
  let swapped_slope = [| -5.; 5. |] in
  let module Override = Extended_result.Override.DSL_modules in
  extended_slope_is "an extended TDSL's sub that swaps under TDSL.O, has f's"
    (fun x -> Override.TDSL.O.sub x (NTDSL.number 1.0))
    swapped_slope;
  extended_slope_is "an extended NTDSL's sub that swaps under TDSL.O, has f's"
    (fun x -> Override.NTDSL.O.sub x (NTDSL.number 1.0))
    swapped_slope;
  let assigns ctx what assign expected =
    let dst = NTDSL.term ~label:[ "dst" ] () in
    let ctx, routine =
      Train.to_routine
        ~requests:[ (dst.Tensor.value, Materialize); (dst.Tensor.value, Observe) ]
        ctx Ir.Indexing.Empty (assign dst source)
    in
    Train.run ctx routine;
    Verdict.Claims.pf "%%cd: %s" what
      (Array.for_all2 Float.equal (Context.get_values ctx dst.Tensor.value) expected);
    ctx
  in
  let ctx =
    assigns ctx "++ beside a parameter einsum1 copies the source"
      (assign_beside ~einsum1:relu_einsum1)
      [| 2.; -4.; 8.; -16. |]
  in
  let ctx = assigns ctx "a power of another name is called" (assign_other_name ~power:pow) relu in
  let ctx =
    assigns ctx "an operator in an operand is called" (assign_operand ~times:pow) neg_relu
  in
  ignore
    (assigns ctx "under NTDSL.O, **. is the DSL's" (assign_under_ntdsl ~pow)
       [| 4.; 16.; 64.; 256. |])
