open Ocannl
open Nn_blocks.DSL_modules

let binary_tensor source other = [%op { w = source + other }]
let binary_literal source = [%op { w = source + 0.0 }]
let binary_sub source = [%op { w = source - 2.0 }]
let binary_mul source = [%op { w = source *. 2.0 }]
let binary_div source = [%op { w = source /. 2.0 }]
let power_int source = [%op { w = source **. 2 }]
let power_float source = [%op { w = source **. 2.0 }]
let power_expr source e = [%op { w = source **. e }]

let power_effectful source n =
  [%op
    {
      w =
        [%oc
          incr n;
          source]
        **. Float.of_int !n;
    }]

(* A power the user wrote with its qualifier keeps it: the initializer is this module's
   operation. *)
module Custom_power = struct
  module TDSL = struct
    include TDSL

    module O = struct
      include TDSL.O

      let ( **. ) base _exponent = NTDSL.relu base
    end
  end

  let explicit_power source e = [%op { w = TDSL.O.( **. ) source e }]
end

(* The constant-embedding heads take a float or an integer, not a tensor. *)
let number_float x = [%op { w = !.x }]
let number_int n = [%op { w = !..n }]
let number_nested source x = [%op { w = source + !.x }]

let%op number_let_local n () x =
  let n = [%oc Int.succ n] in
  {
    w =
      !..(let n = 3 in
          n);
  }
  * x
  + !..n

let%op number_object_local n () x =
  let n = [%oc Int.succ n] in
  {
    w =
      !..(object (n)
            method base = 3
            method value = n#base
          end
           #value);
  }
  * x
  + !..n

let%op number_object_field n () x =
  let n = [%oc Int.succ n] in
  {
    w =
      !..(let selected = ref 0 in
          let field =
            object
              val n = 3
              initializer selected := n
              method value = n
            end
              #value
          in
          Verdict.p "object method reads the preceding field value 3" (Int.equal field 3);
          !selected);
    o = [ 1 ];
  }
  *. x
  + !..n

let () =
  (* With x = 1 the output is the selected value plus the successor of the enclosing 41. *)
  let enclosing = 41 in
  let input = NTDSL.ndarray [| 1.0 |] ~output_dims:[ 1 ] () in
  let output = number_object_field enclosing () input in
  let ctx = Train.forward_once (Context.cpu ()) output in
  let selected =
    Context.get_value ctx output.Tensor.value [| 0 |] -. Float.of_int (Int.succ enclosing)
  in
  Verdict.p "object initializer reads the preceding field value 3" (Float.equal selected 3.0)

class alias_parent =
  object
    method value = 7
  end

let%op number_inherited_alias () x =
  let parent =
    [%oc
      object
        method value = 41
      end]
  in
  {
    w =
      !..(object
            inherit alias_parent as parent
            method! value = 97
            method selected = parent#value
          end
           #selected);
    o = [ 1 ];
  }
  *. x
  + !..(parent#value)

let () =
  let input = NTDSL.ndarray [| 1.0 |] ~output_dims:[ 1 ] () in
  let output = number_inherited_alias () input in
  let ctx = Train.forward_once (Context.cpu ()) output in
  Verdict.p "inherit alias selects the parent method value 7"
    (Float.equal (Context.get_value ctx output.Tensor.value [| 0 |]) (7.0 +. 41.0))

let named_binary source other = [%op { w = add source other }]
let named_unary source = [%op { w = relu source }]
let named_ternary source = [%op { w = fma source 2.0 3.0 }]

(* The named [O] spellings that [Make_DSL] calls by another name (ahrefs/ocannl#2758). *)
let named_mul source other = [%op { w = mul source other }]
let named_div source other = [%op { w = div source other }]
let named_le source other = [%op { w = source <= other }]
let named_exp2 source = [%op { w = exp2 source }]
let binary_head x y = [%op (add : _) (x, y)]
let binary_both x y = [%op (add : _) ((x, y) : Tensor.t * Tensor.t)]
let ternary_head x = [%op (fma : _) (x, 2.0, 3.0)]
let ternary_both x = [%op ((fma : _) : _) (((x, 2.0, 3.0) : Tensor.t * Tensor.t * Tensor.t) : _)]

let _ =
  ( binary_tensor,
    binary_literal,
    binary_sub,
    binary_mul,
    binary_div,
    power_int,
    power_float,
    power_expr,
    power_effectful,
    Custom_power.explicit_power,
    number_float,
    number_int,
    number_nested,
    number_let_local,
    number_object_local,
    number_object_field,
    named_binary,
    named_unary,
    named_ternary,
    named_mul,
    named_div,
    named_le,
    named_exp2,
    binary_head,
    binary_both,
    ternary_head,
    ternary_both )

let record_operand order name operand =
  order := name :: !order;
  operand

let slice_initializer order source idx =
  [%op { w = [%oc record_operand order "source" source] @| [%oc record_operand order "index" idx] }]

[%%extend_dsls
let take_slice ~order ~idx source =
  [%oc record_operand order "source" source] @| [%oc record_operand order "index" idx]]

(* [%extend_dsls] qualifies before translation, through the same table. A module of its own keeps
   [take_slice]'s [DSL_modules] in scope below. *)
module Extended_mul = struct
  [%%extend_dsls let scaled_product factor source = mul source factor]

  let _ = (DSL_modules.TDSL.O.scaled_product, DSL_modules.NTDSL.O.scaled_product)
end

let check_slice name make_slice =
  let order = ref [] in
  let idx, _ = Ir.Indexing.get_static_symbol ~static_range:2 Ir.Indexing.Empty in
  let source = NTDSL.ndarray [| 1.0; 2.0; 3.0; 4.0 |] ~batch_dims:[ 2 ] ~output_dims:[ 2 ] () in
  let sliced = make_slice order source idx in
  Verdict.Claims.pf "%s evaluates the index once before the source" name
    (List.equal String.equal (List.rev !order) [ "index"; "source" ]);
  Verdict.Claims.pf "%s slices the supplied tensor at the supplied index" name
    (match Ir.Tnode.slice_of sliced.Tensor.value with
    | Some (parent, index) -> parent == source.Tensor.value && index == idx
    | None -> false)

let () =
  check_slice "initializer" slice_initializer;
  check_slice "TDSL helper" (fun order source idx ->
      DSL_modules.TDSL.O.take_slice ~order ~idx source);
  check_slice "NTDSL helper" (fun order source idx ->
      DSL_modules.NTDSL.O.take_slice ~order ~idx source)

let constrained_head a b = [%op { w = (add : _) a b }]
let constrained_call a b = [%op { w = (add a b : _) }]
let constrained_tuple a b = [%op { w = add ((a, b) : Tensor.t * Tensor.t) }]
let nested_constraints a b c = [%op { w = ((((fma : _) : _) (((a, b, c) : _) : _) : _) : _) }]

module Extended_tuple = struct
  [%%extend_dsls
  let f a b = add (a, b)

  (* These closures return tensors. Keep the constrained calls under the DSL's [O]. *)
  let returned a b =
   fun ?label:(_ : string list option) ?node_label:(_ : Ir.Tnode.Label.t option) () ->
    (add a b : Tensor.t)

  let returned_head a b =
   fun ?label:(_ : string list option) ?node_label:(_ : Ir.Tnode.Label.t option) () ->
    (add : _) (a, b)]

  let _ = (DSL_modules.TDSL.O.f, DSL_modules.NTDSL.O.f)

  let _check a b : Tensor.t list =
    let open DSL_modules in
    [
      TDSL.O.returned a b; NTDSL.O.returned a b; TDSL.O.returned_head a b; NTDSL.O.returned_head a b;
    ]
end

let _ = (constrained_head, constrained_call, constrained_tuple, nested_constraints)

(* A constraint around an initializer, or along its operator's head, stays in place and the operator
   under it is qualified (gh-ocannl-3167). *)
let constrained_pointmul a b = [%op { w = (a *. b : _) }]
let constrained_pointdiv a b = [%op { w = (a /. b : _) }]
let constrained_partial a b = [%op { w = (add a : _) b }]
let constrained_partial_type a b = [%op { w = (div a : Tensor.t -> Tensor.op_fun) b }]
let constrained_nested a b = [%op { w = ((((( /. ) : _) a : _) b : Tensor.op_fun) : _) }]
let constrained_partial_ternary a b c = [%op { w = (fma a b : _) c }]
let constrained_neg a = [%op { w = (-a : _) }]
let constrained_power a = [%op { w = (a **. 2 : _) }]
let constrained_slice a idx = [%op { w = (a @| idx : _) }]

(* Deeper in an initializer a constrained call stays with the names in scope there: this [add] is
   the binding's, and the body of a returned function is a tensor. *)
let constrained_shadowed a b =
  [%op
    {
      w =
        (let add ?label:_ a b = NTDSL.sub a b in
         (add a b : _));
    }]

let constrained_function_body a b =
  [%op
    {
      w =
        (fun ?label:_
          ?node_label:_
          ?top_down_prec:_
          ?batch_dims:_
          ?batch_axes:_
          ?input_dims:_
          ?output_dims:_
          ?input_axes:_
          ?output_axes:_
          ?deduced:_
          ()
        -> (a *. b : Tensor.t));
    }]

module Extended_pointwise = struct
  (* As in [Extended_tuple], closures that return tensors: all of these stay under the DSL's [O]. *)
  [%%extend_dsls
  let returned_mul a b =
   fun ?label:(_ : string list option) ?node_label:(_ : Ir.Tnode.Label.t option) () ->
    (a *. b : Tensor.t)

  let returned_div a b =
   fun ?label:(_ : string list option) ?node_label:(_ : Ir.Tnode.Label.t option) () ->
    (a /. b : Tensor.t)

  let returned_partial a b =
   fun ?label:(_ : string list option) ?node_label:(_ : Ir.Tnode.Label.t option) () -> (add a : _) b]

  let _check a b : Tensor.t list =
    let open DSL_modules in
    [
      TDSL.O.returned_mul a b;
      NTDSL.O.returned_mul a b;
      TDSL.O.returned_div a b;
      NTDSL.O.returned_div a b;
      TDSL.O.returned_partial a b;
      NTDSL.O.returned_partial a b;
    ]
end

(* Calls of a name that the initializer binds itself (gh-ocannl-3200), in the forms that do not
   type-check when the call goes to the DSL or gets its label. The forms that do are in
   [test_initializer_own_names]. *)
let own_function a =
  [%op
    {
      w =
        (let my_init () = NTDSL.neg a in
         my_init ());
    }]

let own_constrained a b =
  [%op
    {
      w =
        (let add a b = NTDSL.sub a b in
         (add a b : _));
    }]

let own_constrained_head a b =
  [%op
    {
      w =
        (let add a b = NTDSL.sub a b in
         ((add : _) a : _) b);
    }]

let own_constrained_let a b =
  [%op
    {
      w =
        (let add a b = NTDSL.sub a b in
         add a b
          : _);
    }]

let own_pair a b =
  [%op
    {
      w =
        (let add (a, b) = NTDSL.sub a b in
         add (a, b));
    }]

(* The local [einsum1] takes any string: no [stride] is read from the scope. *)
let own_named_form a =
  [%op
    {
      w =
        (let einsum1 (_ : string) a = NTDSL.neg a in
         einsum1 "stride*o => o" a);
    }]

let own_bits a =
  [%op
    {
      w =
        (let ( !% ) a = NTDSL.neg a in
         !%a);
    }]

let own_try a b =
  [%op
    {
      w =
        (let add a b = NTDSL.sub a b in
         try add a b with _ -> add b a);
    }]

let own_local_module a b =
  [%op
    {
      w =
        (let add a b = NTDSL.sub a b in
         let module M = NTDSL.O in
         add a (M.relu b));
    }]

let own_escaped_pipeline a b =
  [%op
    {
      w =
        (let sub b a = NTDSL.sub a b in
         [%oc a |> sub b]);
    }]

let own_binding_operator a b =
  let ( let* ) x f = f x in
  [%op
    {
      w =
        (let add a b = NTDSL.sub a b in
         let* sub = [%oc add] in
         sub a b);
    }]

let own_value a b =
  [%op
    {
      w =
        (let add = NTDSL.sub a b in
         add);
    }]

let own_parameter a b = [%op { w = (fun add -> add a b) (fun a b -> NTDSL.sub a b) }]
let own_case a b = [%op { w = (function Some add -> add a b | None -> NTDSL.sub a b) None }]

(* The first arm's [add] is not in scope in the second, whose [add] is the DSL's. *)
let own_match a b f =
  [%op
    {
      w =
        (match f with
        | Some add -> add a b
        | None ->
            fun ?label:_
              ?node_label:_
              ?top_down_prec:_
              ?batch_dims:_
              ?batch_axes:_
              ?input_dims:_
              ?output_dims:_
              ?input_axes:_
              ?output_axes:_
              ?deduced:_
              ()
            -> add a b);
    }]

(* An operand gets the ordinary translation: a primitive's name takes a [?label] there. *)
let own_operand a b =
  [%op
    {
      w =
        (let add ?label:_ a b = TDSL.O.sub a b in
         NTDSL.neg (add a b));
    }]

(* OCaml's own operators under a nested escape are called as written (gh-ocannl-3218). *)
let escaped_pipeline a b =
  [%op
    {
      w =
        (let x = b in
         [%oc a |> NTDSL.sub x]);
    }]

let escaped_application a b =
  [%op
    {
      w =
        (let x = b in
         [%oc NTDSL.sub x @@ a]);
    }]

let escaped_reference init =
  [%op
    {
      w =
        (let r = init in
         [%oc !r]);
    }]

let own_escaped_application a b =
  [%op
    {
      w =
        (let sub b a = NTDSL.sub a b in
         [%oc sub b @@ a]);
    }]

let own_bits_under_exception a =
  [%op
    {
      w =
        (let exception E in
         let ( !% ) y = try NTDSL.neg y with E -> raise E in
         !%a);
    }]

(* The DSL's functions in the arms of an initializer (gh-ocannl-3218). *)
let einsum_result a = [%op { w = a ++ "i => i" }]
let match_arms k = [%op { w = (match k with 0 -> uniform () | _ -> uniform1 ()) }]
let function_arms k = [%op { w = (function 0 -> uniform () | _ -> uniform1 ()) k }]
let piped_arms k = [%op { w = (k |> function 0 -> uniform () | _ -> uniform1 ()) }]
let try_arms f = [%op { w = (try uniform () with Stdlib.Exit -> f () | _ -> uniform1 ()) }]

let operator_arms k a b idx =
  [%op
    {
      w =
        (match k with
        | 0 -> a + 2.0
        | 1 -> a **. 2.0
        | 2 -> a ++ "i => i"
        | 3 -> add (a, b)
        | 4 -> [ a; b ]
        | 5 -> a @| idx
        | _ -> -a);
    }]

let nested_arms k flag a =
  [%op
    {
      w =
        (let b = [%oc a] in
         match k with
         | 0 -> if flag then uniform () else relu b
         | 1 ->
             ignore b;
             uniform1 ()
         | _ -> ( match flag with true -> NTDSL.O.(b ++ "i => i") | false -> neg b));
    }]

(* A constrained call of a function that [TDSL.O] binds is the DSL's; of any other name, the
   caller's. *)
let my_init () = NTDSL.uniform ()

(* An arm is not the place where every name is prefixed: the user's function needs no escape. *)
let user_function_arms k = [%op { w = (match k with 0 -> my_init () | _ -> uniform ()) }]

(* The same rule holds in the forms that were once left as written: the DSL's functions did not
   type-check there, and the user's did. *)
let dsl_under_exception flag =
  [%op
    {
      w =
        (let exception E in
         try if flag then raise E else uniform () with E -> uniform1 ());
    }]

let dsl_under_module a =
  [%op
    {
      w =
        (let module M = NTDSL.O in
         neg (M.relu a));
    }]

(* The operator takes a tensor from its body and returns the initializer. *)
let converting_binding_operator k a =
  let ( let* ) x f = NTDSL.neg (f x) in
  [%op
    {
      w =
        (let* x = a in
         relu x);
    }
    + {
        v =
          (match k with
          | 0 ->
              let* x = a in
              relu x
          | _ ->
              let* _ = a in
              !%5L);
      }]

let dsl_under_constraint k a = [%op { w = (match k with 0 -> (neg a : _) | _ -> uniform ()) }]

let user_function_wrapped a =
  let my_neg a = NTDSL.neg a in
  let ( let* ) x f = f x in
  [%op
    {
      w =
        (let* x = a in
         let module M = NTDSL.O in
         (my_neg (M.relu x) : _));
    }]

let constrained_uniform () = [%op { w = (uniform () : _) }]
let constrained_uniform_head () = [%op { w = ((uniform : _) () : Tensor.op_fun) }]
let constrained_stretch a = [%op { w = (stretch a : _) }]
let constrained_user_function () = [%op { w = (my_init () : _) }]
let constrained_block_function () = [%op { w = (NTDSL.kaiming uniform () : _) }]

let _ =
  ( own_function,
    own_constrained,
    own_constrained_head,
    own_constrained_let,
    own_pair,
    own_named_form,
    own_bits,
    own_try,
    own_local_module,
    own_escaped_pipeline,
    own_binding_operator,
    own_value,
    own_parameter,
    own_case,
    own_match,
    own_operand,
    escaped_pipeline,
    escaped_application,
    escaped_reference,
    own_escaped_application,
    own_bits_under_exception,
    einsum_result,
    match_arms,
    function_arms,
    piped_arms,
    try_arms,
    operator_arms,
    nested_arms,
    user_function_arms,
    dsl_under_exception,
    dsl_under_module,
    converting_binding_operator,
    dsl_under_constraint,
    user_function_wrapped,
    constrained_uniform,
    constrained_uniform_head,
    constrained_stretch,
    constrained_user_function,
    constrained_block_function )

let _ =
  ( constrained_pointmul,
    constrained_pointdiv,
    constrained_partial,
    constrained_partial_type,
    constrained_nested,
    constrained_partial_ternary,
    constrained_neg,
    constrained_power,
    constrained_slice,
    constrained_shadowed,
    constrained_function_body )

(* The same calls in definitions of [%extend_dsls] (gh-ocannl-3212). The forms that type-check
   either way are in [test_extend_dsls_own_names]. *)
module Extended_own = struct
  (* Only their types are checked. *)
  [@@@warning "-unused-value-declaration"]

  let ( let* ) x f = f x

  [%%extend_dsls
  let own_function a =
    let my_init a = NTDSL.neg a in
    my_init a

  let own_pipeline a b =
    let sub b a = NTDSL.sub a b in
    a |> sub b

  let own_constrained_pipeline a b =
    let sub b a = NTDSL.sub a b in
    a |> (sub b : _)

  (* The function of the pipeline is a larger expression, and each of its results is a name that the
     definition binds (gh-ocannl-3218). *)
  let own_let_pipeline a b =
    a
    |>
    let sub b a = NTDSL.sub a b in
    sub b

  let own_if_pipeline ~flag a b =
    let sub b a = NTDSL.sub a b in
    let add b a = NTDSL.add a b in
    a |> if flag then sub b else add b

  let own_match_pipeline ~f a b =
    let sub b a = NTDSL.sub a b in
    a |> match f with Some f -> f b | None -> sub b

  let own_function_pipeline a b =
    let sub b a = NTDSL.sub a b in
    a |> fun x -> sub b x

  let own_nested_pipeline a b =
    let sub b a = NTDSL.sub a b in
    a |> (b |> sub)

  (* Each application keeps its own arguments: the pipeline is not the outermost one, and the [2.0]
     is not before the [()] of its application. *)
  let own_applied_pipeline a b =
    let add a b = NTDSL.sub a b in
    (a |> add) b

  let own_unit_stage a =
    let add x () = NTDSL.sub a x in
    (add 2.0) ()

  let own_let_head a =
    ((let add x () = NTDSL.sub a x in
      add)
       2.0)
      ()

  let own_constrained a b =
    let add a b = NTDSL.sub a b in
    (add a b : Tensor.op_fun)

  let own_pair a b =
    let add (a, b) = NTDSL.sub a b in
    add (a, b)

  let own_named_form a =
    let einsum1 (_ : string) a = NTDSL.neg a in
    einsum1 "stride*o => o" a

  let own_comparison a b =
    let ( > ) a b = NTDSL.sub a b in
    a > b

  let own_match ~f a b = match f with Some add -> add a b | None -> NTDSL.sub a b

  let own_try a b =
    let add a b = NTDSL.sub a b in
    try add a b with _ -> add b a

  let own_local_module a b =
    let add a b = NTDSL.sub a b in
    let module M = NTDSL.O in
    add a (M.relu b)

  let own_binding_operator a b =
    let add a b = NTDSL.sub a b in
    let* sub = [%oc add] in
    sub a b

  let own_inner_parameter a b = (fun add -> add a b) (fun a b -> NTDSL.sub a b)

  let own_value a b =
    let add = NTDSL.sub a b in
    add

  let own_escaped a b =
    let add a b = NTDSL.sub a b in
    [%oc add a b]

  let own_escaped_power a =
    let ( **. ) base _ = NTDSL.relu base in
    [%oc a **. 2.0]

  let own_under_escape a b =
    [%oc
      let add a b = NTDSL.sub a b in
      add a b]

  (* The qualifier does not enter a [match]: this escape reaches the translation. *)
  let own_escaped_case ~f a b = match f with add -> [%oc add a b]]
end
