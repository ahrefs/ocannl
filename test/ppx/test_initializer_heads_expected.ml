open Ocannl
open Nn_blocks.DSL_modules
let binary_tensor source other =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some (NTDSL.add source other)) "w") () in
    w
let binary_literal source =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some (NTDSL.add source (TDSL.number ?label:None 0.0)))
         "w") () in
    w
let binary_sub source =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some (NTDSL.sub source (TDSL.number ?label:None 2.0)))
         "w") () in
    w
let binary_mul source =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some
                        (NTDSL.pointmul source (TDSL.number ?label:None 2.0)))
         "w") () in
    w
let binary_div source =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some
                        (NTDSL.pointdiv source (TDSL.number ?label:None 2.0)))
         "w") () in
    w
let power_int source =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some (NTDSL.pointpow (Stdlib.Float.of_int 2) source))
         "w") () in
    w
let power_float source =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some (NTDSL.pointpow 2.0 source)) "w") () in
    w
let power_expr source e =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some (NTDSL.pointpow e source)) "w") () in
    w
let power_effectful source n =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some
                        (let __exponent1 = Float.of_int (!n) in
                         NTDSL.pointpow __exponent1 (incr n; source))) "w")
        () in
    w
module Custom_power =
  struct
    module TDSL =
      struct
        include TDSL
        module O =
          struct
            include TDSL.O
            let ( **. ) base _exponent = NTDSL.relu base
          end
      end
    let explicit_power source e =
      let open! TDSL.O in
        let w =
          (TDSL.param ?more_label:None ?value:None ?values:None
             ?param_init:(Some (TDSL.O.( **. ) source e)) "w") () in
        w
  end
let number_float x =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:(Some x) ?values:None
         ?param_init:None "w") () in
    w
let number_int n =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:(Some (Stdlib.Float.of_int n))
         ?values:None ?param_init:None "w") () in
    w
let number_nested source x =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some (NTDSL.add source (TDSL.O.(!.) x))) "w") () in
    w
let number_let_local =
  let open! TDSL.O in
    fun n () ->
      let w =
        (TDSL.param ?more_label:None
           ?value:(Some (Stdlib.Float.of_int (let n = 3 in n))) ?values:None
           ?param_init:None "w") () in
      let __ocannl_body x =
        let n = Int.succ n in
        (+) ?label:(Some ["number_let_local"]) (( * ) ?label:None w x)
          (TDSL.O.(!..) n) in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"number_let_local" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let number_object_local =
  let open! TDSL.O in
    fun n () ->
      let w =
        (TDSL.param ?more_label:None
           ?value:(Some
                     (Stdlib.Float.of_int
                        (object (n) method base = 3 method value = n#base end)#value))
           ?values:None ?param_init:None "w") () in
      let __ocannl_body x =
        let n = Int.succ n in
        (+) ?label:(Some ["number_object_local"]) (( * ) ?label:None w x)
          (TDSL.O.(!..) n) in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"number_object_local" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let number_object_field =
  let open! TDSL.O in
    fun n () ->
      let w =
        ((TDSL.param ?more_label:None
            ?value:(Some
                      (Stdlib.Float.of_int
                         (let selected = ref 0 in
                          let field =
                            (object
                               val n = 3
                               initializer selected := n
                               method value = n
                             end)#value in
                          Verdict.p
                            "object method reads the preceding field value 3"
                            (Int.equal field 3);
                          !selected))) ?values:None ?param_init:None "w")
           ~output_dims:[1]) () in
      let __ocannl_body x =
        let n = Int.succ n in
        (+) ?label:(Some ["number_object_field"]) (( *. ) ?label:None w x)
          (TDSL.O.(!..) n) in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"number_object_field" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let () =
  let enclosing = 41 in
  let input = NTDSL.ndarray [|1.0|] ~output_dims:[1] () in
  let output = number_object_field enclosing () input in
  let ctx = Train.forward_once (Context.cpu ()) output in
  let selected =
    (Context.get_value ctx output.Tensor.value [|0|]) -.
      (Float.of_int (Int.succ enclosing)) in
  Verdict.p "object initializer reads the preceding field value 3"
    (Float.equal selected 3.0)
class alias_parent = object method value = 7 end
let number_inherited_alias =
  let open! TDSL.O in
    fun () ->
      let w =
        ((TDSL.param ?more_label:None
            ?value:(Some
                      (Stdlib.Float.of_int
                         (object
                            inherit  alias_parent as parent
                            method! value = 97
                            method selected = parent#value
                          end)#selected)) ?values:None ?param_init:None "w")
           ~output_dims:[1]) () in
      let __ocannl_body x =
        let parent = object method value = 41 end in
        (+) ?label:(Some ["number_inherited_alias"]) (( *. ) ?label:None w x)
          (TDSL.O.(!..) parent#value) in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"number_inherited_alias" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let () =
  let input = NTDSL.ndarray [|1.0|] ~output_dims:[1] () in
  let output = number_inherited_alias () input in
  let ctx = Train.forward_once (Context.cpu ()) output in
  Verdict.p "inherit alias selects the parent method value 7"
    (Float.equal (Context.get_value ctx output.Tensor.value [|0|])
       (7.0 +. 41.0))
let named_binary source other =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some (NTDSL.add source other)) "w") () in
    w
let named_unary source =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some (NTDSL.relu source)) "w") () in
    w
let named_ternary source =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some
                        (NTDSL.fma source (TDSL.number ?label:None 2.0)
                           (TDSL.number ?label:None 3.0))) "w") () in
    w
let named_mul source other =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some (NTDSL.pointmul source other)) "w") () in
    w
let named_div source other =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some (NTDSL.pointdiv source other)) "w") () in
    w
let named_le source other =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some (NTDSL.le source other)) "w") () in
    w
let named_exp2 source =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some (NTDSL.exp2 source)) "w") () in
    w
let binary_head x y = let open! TDSL.O in ((add : _) ?label:(Some [])) x y
let binary_both x y =
  let open! TDSL.O in
    let (__fn, (__a, __b)) =
      (((add : _) ?label:(Some [])), ((x, y) : (Tensor.t * Tensor.t))) in
    __fn __a __b
let ternary_head x =
  let open! TDSL.O in
    ((fma : _) ?label:(Some [])) x (TDSL.number ?label:None 2.0)
      (TDSL.number ?label:None 3.0)
let ternary_both x =
  let open! TDSL.O in
    let (__fn, (__a, __b, __c)) =
      ((((fma : _) : _) ?label:(Some [])),
        (((x, (TDSL.number ?label:None 2.0), (TDSL.number ?label:None 3.0)) : 
        (Tensor.t * Tensor.t * Tensor.t)) : _)) in
    __fn __a __b __c
let _ =
  (binary_tensor, binary_literal, binary_sub, binary_mul, binary_div,
    power_int, power_float, power_expr, power_effectful,
    Custom_power.explicit_power, number_float, number_int, number_nested,
    number_let_local, number_object_local, number_object_field, named_binary,
    named_unary, named_ternary, named_mul, named_div, named_le, named_exp2,
    binary_head, binary_both, ternary_head, ternary_both)
let record_operand order name operand = order := (name :: (!order)); operand
let slice_initializer order source idx =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some
                        (let __slice_arg1 = record_operand order "index" idx in
                         NTDSL.slice __slice_arg1
                           (record_operand order "source" source))) "w") () in
    w
module DSL_modules =
  struct
    module Ir = Ir
    module Shape = Shape
    module Tensor = Tensor
    open
      struct
        module Ocannl_extended_tdsl =
          struct
            include TDSL
            let take_slice =
              let open! TDSL.O in
                fun ~order ~idx source ->
                  let __slice_arg1 = record_operand order "index" idx in
                  Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                    (fun () ->
                       TDSL.slice __slice_arg1
                         (record_operand order "source" source))
            module O =
              struct
                open
                  struct
                    module Ocannl_ext_callees =
                      struct let ext_0 = take_slice end
                  end
                include TDSL.O
                let take_slice ?label ?node_label ~order ~idx source =
                  Ocannl_ext_callees.ext_0 ~order ~idx source ?label
                    ?node_label ()
              end
          end
      end
    module NTDSL =
      struct
        include NTDSL
        let take_slice =
          let open! NTDSL.O in
            fun ~order ~idx source ->
              let __slice_arg1 = record_operand order "index" idx in
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () ->
                   NTDSL.slice __slice_arg1
                     (record_operand order "source" source))
        module O =
          struct
            open
              struct
                module Ocannl_ext_callees = struct let ext_0 = take_slice end
              end
            include NTDSL.O
            let take_slice ?label ?node_label ~order ~idx source =
              Ocannl_ext_callees.ext_0 ~order ~idx source ?label ?node_label
                ()
          end
      end
    module TDSL = Ocannl_extended_tdsl
  end
module Extended_mul =
  struct
    module DSL_modules =
      struct
        module Ir = Ir
        module Shape = Shape
        module Tensor = Tensor
        open
          struct
            module Ocannl_extended_tdsl =
              struct
                include TDSL
                let scaled_product =
                  let open! TDSL.O in
                    let __ocannl_body factor source =
                      Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                        (fun () -> TDSL.pointmul source factor) in
                    let __ocannl_scheme =
                      Tensor.Scheme.For_ppx.deferred
                        ~name:"%op function at ./test_initializer_heads.ml:187"
                        ~arity:2
                        (function
                         | factor::source::[] -> __ocannl_body factor source
                         | _ -> assert false) in
                    fun factor source ->
                      Tensor.Scheme.For_ppx.apply __ocannl_scheme
                        [factor; source]
                        (fun () -> __ocannl_body factor source)
                module O =
                  struct
                    open
                      struct
                        module Ocannl_ext_callees =
                          struct let ext_0 = scaled_product end
                      end
                    include TDSL.O
                    let scaled_product ?label ?node_label factor source =
                      Ocannl_ext_callees.ext_0 factor source ?label
                        ?node_label ()
                  end
              end
          end
        module NTDSL =
          struct
            include NTDSL
            let scaled_product =
              let open! NTDSL.O in
                fun factor source ->
                  Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                    (fun () -> NTDSL.pointmul source factor)
            module O =
              struct
                open
                  struct
                    module Ocannl_ext_callees =
                      struct let ext_0 = scaled_product end
                  end
                include NTDSL.O
                let scaled_product ?label ?node_label factor source =
                  Ocannl_ext_callees.ext_0 factor source ?label ?node_label
                    ()
              end
          end
        module TDSL = Ocannl_extended_tdsl
      end
    let _ =
      (DSL_modules.TDSL.O.scaled_product, DSL_modules.NTDSL.O.scaled_product)
  end
let check_slice name make_slice =
  let order = ref [] in
  let (idx, _) =
    Ir.Indexing.get_static_symbol ~static_range:2 Ir.Indexing.Empty in
  let source =
    NTDSL.ndarray [|1.0;2.0;3.0;4.0|] ~batch_dims:[2] ~output_dims:[2] () in
  let sliced = make_slice order source idx in
  Verdict.Claims.pf "%s evaluates the index once before the source" name
    (List.equal String.equal (List.rev (!order)) ["index"; "source"]);
  Verdict.Claims.pf "%s slices the supplied tensor at the supplied index"
    name
    (match Ir.Tnode.slice_of sliced.Tensor.value with
     | Some (parent, index) ->
         (parent == source.Tensor.value) && (index == idx)
     | None -> false)
let () =
  check_slice "initializer" slice_initializer;
  check_slice "TDSL helper"
    (fun order source idx -> DSL_modules.TDSL.O.take_slice ~order ~idx source);
  check_slice "NTDSL helper"
    (fun order source idx ->
       DSL_modules.NTDSL.O.take_slice ~order ~idx source)
let constrained_head a b =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some ((NTDSL.add : _) a b)) "w") () in
    w
let constrained_call a b =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some (NTDSL.add a b : _)) "w") () in
    w
let constrained_tuple a b =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some
                        ((fun (__a, __b) -> NTDSL.add __a __b)
                           ((a, b) : (Tensor.t * Tensor.t)))) "w") () in
    w
let nested_constraints a b c =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some
                        (((fun (__a, __b, __c) ->
                             ((NTDSL.fma : _) : _) __a __b __c)
                            (((a, b, c) : _) : _) : _) : _)) "w") () in
    w
module Extended_tuple =
  struct
    module DSL_modules =
      struct
        module Ir = Ir
        module Shape = Shape
        module Tensor = Tensor
        open
          struct
            module Ocannl_extended_tdsl =
              struct
                include TDSL
                let f =
                  let open! TDSL.O in
                    let __ocannl_body a b =
                      Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                        (fun () -> TDSL.add a b) in
                    let __ocannl_scheme =
                      Tensor.Scheme.For_ppx.deferred
                        ~name:"%op function at ./test_initializer_heads.ml:218"
                        ~arity:2
                        (function
                         | a::b::[] -> __ocannl_body a b
                         | _ -> assert false) in
                    fun a b ->
                      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a; b]
                        (fun () -> __ocannl_body a b)
                and returned =
                  let open! TDSL.O in
                    let __ocannl_body a b =
                      fun ?label:(_ : string list option)
                        ?node_label:(_ : Ir.Tnode.Label.t option) () ->
                        (add
                           ?node_label:(Some
                                          (Ir.Tnode.Label.concat
                                             [Ir.Tnode.Label.of_list [];
                                             (a.Tensor.value).Ir.Tnode.label;
                                             (b.Tensor.value).Ir.Tnode.label]))
                           a b : Tensor.t) in
                    let __ocannl_scheme =
                      Tensor.Scheme.For_ppx.deferred
                        ~name:"%op function at ./test_initializer_heads.ml:221"
                        ~arity:2
                        (function
                         | a::b::[] -> __ocannl_body a b
                         | _ -> assert false) in
                    fun a b ->
                      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a; b]
                        (fun () -> __ocannl_body a b)
                and returned_head =
                  let open! TDSL.O in
                    let __ocannl_body a b =
                      fun ?label:(_ : string list option)
                        ?node_label:(_ : Ir.Tnode.Label.t option) () ->
                        ((add : _)
                           ?node_label:(Some
                                          (Ir.Tnode.Label.concat
                                             [Ir.Tnode.Label.of_list [];
                                             (a.Tensor.value).Ir.Tnode.label;
                                             (b.Tensor.value).Ir.Tnode.label])))
                          a b in
                    let __ocannl_scheme =
                      Tensor.Scheme.For_ppx.deferred
                        ~name:"%op function at ./test_initializer_heads.ml:225"
                        ~arity:2
                        (function
                         | a::b::[] -> __ocannl_body a b
                         | _ -> assert false) in
                    fun a b ->
                      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a; b]
                        (fun () -> __ocannl_body a b)
                module O =
                  struct
                    open
                      struct
                        module Ocannl_ext_callees =
                          struct
                            let ext_0 = f
                            and ext_1 = returned
                            and ext_2 = returned_head
                          end
                      end
                    include TDSL.O
                    let f ?label ?node_label a b =
                      Ocannl_ext_callees.ext_0 a b ?label ?node_label ()
                    and returned ?label ?node_label a b =
                      Ocannl_ext_callees.ext_1 a b ?label ?node_label ()
                    and returned_head ?label ?node_label a b =
                      Ocannl_ext_callees.ext_2 a b ?label ?node_label ()
                  end
              end
          end
        module NTDSL =
          struct
            include NTDSL
            let f =
              let open! NTDSL.O in
                fun a b ->
                  Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                    (fun () -> NTDSL.add a b)
            and returned =
              let open! NTDSL.O in
                fun a b ->
                  fun ?label:(_ : string list option)
                    ?node_label:(_ : Ir.Tnode.Label.t option) () ->
                    (add
                       ?node_label:(Some
                                      (Ir.Tnode.Label.concat
                                         [Ir.Tnode.Label.of_list [];
                                         (a.Tensor.value).Ir.Tnode.label;
                                         (b.Tensor.value).Ir.Tnode.label])) a
                       b : Tensor.t)
            and returned_head =
              let open! NTDSL.O in
                fun a b ->
                  fun ?label:(_ : string list option)
                    ?node_label:(_ : Ir.Tnode.Label.t option) () ->
                    ((add : _)
                       ?node_label:(Some
                                      (Ir.Tnode.Label.concat
                                         [Ir.Tnode.Label.of_list [];
                                         (a.Tensor.value).Ir.Tnode.label;
                                         (b.Tensor.value).Ir.Tnode.label])))
                      a b
            module O =
              struct
                open
                  struct
                    module Ocannl_ext_callees =
                      struct
                        let ext_0 = f
                        and ext_1 = returned
                        and ext_2 = returned_head
                      end
                  end
                include NTDSL.O
                let f ?label ?node_label a b =
                  Ocannl_ext_callees.ext_0 a b ?label ?node_label ()
                and returned ?label ?node_label a b =
                  Ocannl_ext_callees.ext_1 a b ?label ?node_label ()
                and returned_head ?label ?node_label a b =
                  Ocannl_ext_callees.ext_2 a b ?label ?node_label ()
              end
          end
        module TDSL = Ocannl_extended_tdsl
      end
    let _ = (DSL_modules.TDSL.O.f, DSL_modules.NTDSL.O.f)
    let _check a b : Tensor.t list=
      let open DSL_modules in
        [TDSL.O.returned a b;
        NTDSL.O.returned a b;
        TDSL.O.returned_head a b;
        NTDSL.O.returned_head a b]
  end
let _ =
  (constrained_head, constrained_call, constrained_tuple, nested_constraints)
let constrained_pointmul a b =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some (NTDSL.pointmul a b : _)) "w") () in
    w
let constrained_pointdiv a b =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some (NTDSL.pointdiv a b : _)) "w") () in
    w
let constrained_partial a b =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some ((NTDSL.add a : _) b)) "w") () in
    w
let constrained_partial_type a b =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some ((NTDSL.pointdiv a : Tensor.t -> Tensor.op_fun) b))
         "w") () in
    w
let constrained_nested a b =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some
                        ((((NTDSL.pointdiv : _) a : _) b : Tensor.op_fun) : 
                        _)) "w") () in
    w
let constrained_partial_ternary a b c =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some ((NTDSL.fma a b : _) c)) "w") () in
    w
let constrained_neg a =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some (NTDSL.neg a : _)) "w") () in
    w
let constrained_power a =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some (NTDSL.pointpow (Stdlib.Float.of_int 2) a : _))
         "w") () in
    w
let constrained_slice a idx =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some (NTDSL.slice idx a : _)) "w") () in
    w
let constrained_shadowed a b =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some
                        (let add ?label:_ a b = NTDSL.sub a b in
                         (add a b : _))) "w") () in
    w
let constrained_function_body a b =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some
                        (fun ?label:_ ?node_label:_ ?top_down_prec:_
                           ?batch_dims:_ ?batch_axes:_ ?input_dims:_
                           ?output_dims:_ ?input_axes:_ ?output_axes:_
                           ?deduced:_ () ->
                           (( *. ) ?label:None a b : Tensor.t))) "w") () in
    w
module Extended_pointwise =
  struct
    module DSL_modules =
      struct
        module Ir = Ir
        module Shape = Shape
        module Tensor = Tensor
        open
          struct
            module Ocannl_extended_tdsl =
              struct
                include TDSL
                let returned_mul =
                  let open! TDSL.O in
                    let __ocannl_body a b =
                      fun ?label:(_ : string list option)
                        ?node_label:(_ : Ir.Tnode.Label.t option) () ->
                        (( *.
                           ) ?node_label:(Some
                                            (Ir.Tnode.Label.concat
                                               [Ir.Tnode.Label.of_list [];
                                               (a.Tensor.value).Ir.Tnode.label;
                                               (b.Tensor.value).Ir.Tnode.label]))
                           a b : Tensor.t) in
                    let __ocannl_scheme =
                      Tensor.Scheme.For_ppx.deferred
                        ~name:"%op function at ./test_initializer_heads.ml:283"
                        ~arity:2
                        (function
                         | a::b::[] -> __ocannl_body a b
                         | _ -> assert false) in
                    fun a b ->
                      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a; b]
                        (fun () -> __ocannl_body a b)
                and returned_div =
                  let open! TDSL.O in
                    let __ocannl_body a b =
                      fun ?label:(_ : string list option)
                        ?node_label:(_ : Ir.Tnode.Label.t option) () ->
                        ((/.) ?node_label:(Some
                                             (Ir.Tnode.Label.concat
                                                [Ir.Tnode.Label.of_list [];
                                                (a.Tensor.value).Ir.Tnode.label;
                                                (b.Tensor.value).Ir.Tnode.label]))
                           a b : Tensor.t) in
                    let __ocannl_scheme =
                      Tensor.Scheme.For_ppx.deferred
                        ~name:"%op function at ./test_initializer_heads.ml:287"
                        ~arity:2
                        (function
                         | a::b::[] -> __ocannl_body a b
                         | _ -> assert false) in
                    fun a b ->
                      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a; b]
                        (fun () -> __ocannl_body a b)
                and returned_partial =
                  let open! TDSL.O in
                    let __ocannl_body a b =
                      fun ?label:(_ : string list option)
                        ?node_label:(_ : Ir.Tnode.Label.t option) () ->
                        (add
                           ?node_label:(Some
                                          (Ir.Tnode.Label.concat
                                             [Ir.Tnode.Label.of_list [];
                                             (a.Tensor.value).Ir.Tnode.label;
                                             (b.Tensor.value).Ir.Tnode.label]))
                           a : _) b in
                    let __ocannl_scheme =
                      Tensor.Scheme.For_ppx.deferred
                        ~name:"%op function at ./test_initializer_heads.ml:291"
                        ~arity:2
                        (function
                         | a::b::[] -> __ocannl_body a b
                         | _ -> assert false) in
                    fun a b ->
                      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a; b]
                        (fun () -> __ocannl_body a b)
                module O =
                  struct
                    open
                      struct
                        module Ocannl_ext_callees =
                          struct
                            let ext_0 = returned_mul
                            and ext_1 = returned_div
                            and ext_2 = returned_partial
                          end
                      end
                    include TDSL.O
                    let returned_mul ?label ?node_label a b =
                      Ocannl_ext_callees.ext_0 a b ?label ?node_label ()
                    and returned_div ?label ?node_label a b =
                      Ocannl_ext_callees.ext_1 a b ?label ?node_label ()
                    and returned_partial ?label ?node_label a b =
                      Ocannl_ext_callees.ext_2 a b ?label ?node_label ()
                  end
              end
          end
        module NTDSL =
          struct
            include NTDSL
            let returned_mul =
              let open! NTDSL.O in
                fun a b ->
                  fun ?label:(_ : string list option)
                    ?node_label:(_ : Ir.Tnode.Label.t option) () ->
                    (( *.
                       ) ?node_label:(Some
                                        (Ir.Tnode.Label.concat
                                           [Ir.Tnode.Label.of_list [];
                                           (a.Tensor.value).Ir.Tnode.label;
                                           (b.Tensor.value).Ir.Tnode.label]))
                       a b : Tensor.t)
            and returned_div =
              let open! NTDSL.O in
                fun a b ->
                  fun ?label:(_ : string list option)
                    ?node_label:(_ : Ir.Tnode.Label.t option) () ->
                    ((/.) ?node_label:(Some
                                         (Ir.Tnode.Label.concat
                                            [Ir.Tnode.Label.of_list [];
                                            (a.Tensor.value).Ir.Tnode.label;
                                            (b.Tensor.value).Ir.Tnode.label]))
                       a b : Tensor.t)
            and returned_partial =
              let open! NTDSL.O in
                fun a b ->
                  fun ?label:(_ : string list option)
                    ?node_label:(_ : Ir.Tnode.Label.t option) () ->
                    (add
                       ?node_label:(Some
                                      (Ir.Tnode.Label.concat
                                         [Ir.Tnode.Label.of_list [];
                                         (a.Tensor.value).Ir.Tnode.label;
                                         (b.Tensor.value).Ir.Tnode.label])) a : 
                      _) b
            module O =
              struct
                open
                  struct
                    module Ocannl_ext_callees =
                      struct
                        let ext_0 = returned_mul
                        and ext_1 = returned_div
                        and ext_2 = returned_partial
                      end
                  end
                include NTDSL.O
                let returned_mul ?label ?node_label a b =
                  Ocannl_ext_callees.ext_0 a b ?label ?node_label ()
                and returned_div ?label ?node_label a b =
                  Ocannl_ext_callees.ext_1 a b ?label ?node_label ()
                and returned_partial ?label ?node_label a b =
                  Ocannl_ext_callees.ext_2 a b ?label ?node_label ()
              end
          end
        module TDSL = Ocannl_extended_tdsl
      end
    let _check a b : Tensor.t list=
      let open DSL_modules in
        [TDSL.O.returned_mul a b;
        NTDSL.O.returned_mul a b;
        TDSL.O.returned_div a b;
        NTDSL.O.returned_div a b;
        TDSL.O.returned_partial a b;
        NTDSL.O.returned_partial a b]
  end
let own_function a =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some (let my_init () = NTDSL.neg a in my_init ())) "w")
        () in
    w
let own_constrained a b =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some (let add a b = NTDSL.sub a b in (add a b : _)))
         "w") () in
    w
let own_constrained_head a b =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some
                        (let add a b = NTDSL.sub a b in ((add : _) a : _) b))
         "w") () in
    w
let own_constrained_let a b =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some (let add a b = NTDSL.sub a b in add a b : _)) "w")
        () in
    w
let own_pair a b =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some (let add (a, b) = NTDSL.sub a b in add (a, b)))
         "w") () in
    w
let own_named_form a =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some
                        (let einsum1 (_ : string) a = NTDSL.neg a in
                         einsum1 "stride*o => o" a)) "w") () in
    w
let own_bits a =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some (let (!%) a = NTDSL.neg a in !% a)) "w") () in
    w
let own_try a b =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some
                        (let add a b = NTDSL.sub a b in
                         try add a b with | _ -> add b a)) "w") () in
    w
let own_local_module a b =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some
                        (let add a b = NTDSL.sub a b in
                         let module M = NTDSL.O in add a (M.relu b))) "w") () in
    w
let own_escaped_pipeline a b =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some (let sub b a = NTDSL.sub a b in a |> (sub b))) "w")
        () in
    w
let own_binding_operator a b =
  let ( let* ) x f = f x in
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some
                        (let add a b = NTDSL.sub a b in
                         let* sub = add
                          in sub a b)) "w") () in
    w
let own_value a b =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some (let add = NTDSL.sub a b in add)) "w") () in
    w
let own_parameter a b =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some ((fun add -> add a b) (fun a b -> NTDSL.sub a b)))
         "w") () in
    w
let own_case a b =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some
                        ((function
                          | Some add -> add a b
                          | None -> NTDSL.sub a b) None)) "w") () in
    w
let own_match a b f =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some
                        (match f with
                         | Some add -> add a b
                         | None ->
                             (fun ?label:_ ?node_label:_ ?top_down_prec:_
                                ?batch_dims:_ ?batch_axes:_ ?input_dims:_
                                ?output_dims:_ ?input_axes:_ ?output_axes:_
                                ?deduced:_ () -> add ?label:None a b))) "w")
        () in
    w
let own_operand a b =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some
                        (let add ?label:_ a b = TDSL.O.sub a b in
                         NTDSL.neg (add ?label:None a b))) "w") () in
    w
let escaped_pipeline a b =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some (let x = b in a |> (NTDSL.sub x))) "w") () in
    w
let escaped_application a b =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some (let x = b in (NTDSL.sub x) @@ a)) "w") () in
    w
let escaped_reference init =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some (let r = init in !r)) "w") () in
    w
let own_escaped_application a b =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some (let sub b a = NTDSL.sub a b in (sub b) @@ a)) "w")
        () in
    w
let own_bits_under_exception a =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some
                        (let exception E  in
                           let (!%) y = try NTDSL.neg y with | E -> raise E in
                           !% a)) "w") () in
    w
let einsum_result a =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some (NTDSL.einsum1 "i => i" a)) "w") () in
    w
let match_arms k =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some
                        (match k with
                         | 0 -> NTDSL.uniform ()
                         | _ -> NTDSL.uniform1 ())) "w") () in
    w
let function_arms k =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some
                        ((function
                          | 0 -> NTDSL.uniform ()
                          | _ -> NTDSL.uniform1 ()) k)) "w") () in
    w
let piped_arms k =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some
                        (let __x = k in
                         (function
                          | 0 -> NTDSL.uniform ()
                          | _ -> NTDSL.uniform1 ()) __x)) "w") () in
    w
let try_arms f =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some
                        (try NTDSL.uniform ()
                         with | Stdlib.Exit -> f () | _ -> NTDSL.uniform1 ()))
         "w") () in
    w
let operator_arms k a b idx =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some
                        (match k with
                         | 0 -> NTDSL.add a (TDSL.number ?label:None 2.0)
                         | 1 -> NTDSL.pointpow 2.0 a
                         | 2 -> NTDSL.einsum1 "i => i" a
                         | 3 -> NTDSL.add a b
                         | 4 -> NTDSL.stack `Output [|a;b|]
                         | 5 -> NTDSL.slice idx a
                         | _ -> NTDSL.neg a)) "w") () in
    w
let nested_arms k flag a =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some
                        (let b = a in
                         match k with
                         | 0 ->
                             if flag then NTDSL.uniform () else NTDSL.relu b
                         | 1 -> (ignore b; NTDSL.uniform1 ())
                         | _ ->
                             (match flag with
                              | true ->
                                  let open! NTDSL.O in
                                    NTDSL.einsum1 "i => i" b
                              | false -> NTDSL.neg b))) "w") () in
    w
let my_init () = NTDSL.uniform ()
let user_function_arms k =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some
                        (match k with
                         | 0 -> my_init ()
                         | _ -> NTDSL.uniform ())) "w") () in
    w
let dsl_under_exception flag =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some
                        (let exception E  in
                           try if flag then raise E else NTDSL.uniform ()
                           with | E -> NTDSL.uniform1 ())) "w") () in
    w
let dsl_under_module a =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some (let module M = NTDSL.O in NTDSL.neg (M.relu a)))
         "w") () in
    w
let converting_binding_operator k a =
  let ( let* ) x f = NTDSL.neg (f x) in
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some (let* x = a
                             in relu ?label:None x)) "w") () in
    let v =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some
                        (match k with
                         | 0 -> let* x = a
                                 in relu ?label:None x
                         | _ -> let* _ = a
                                 in (!%) ?label:None 5L)) "v") () in
    (+) ?label:(Some []) w v
let dsl_under_constraint k a =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some
                        (match k with
                         | 0 -> (NTDSL.neg a : _)
                         | _ -> NTDSL.uniform ())) "w") () in
    w
let user_function_wrapped a =
  let my_neg a = NTDSL.neg a in
  let ( let* ) x f = f x in
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some
                        (let* x = a
                          in
                         let module M = NTDSL.O in (my_neg (M.relu x) : _)))
         "w") () in
    w
let constrained_uniform () =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some (NTDSL.uniform () : _)) "w") () in
    w
let constrained_uniform_head () =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some ((NTDSL.uniform : _) () : Tensor.op_fun)) "w") () in
    w
let constrained_stretch a =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some (NTDSL.stretch a : _)) "w") () in
    w
let constrained_user_function () =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some (my_init () : _)) "w") () in
    w
let constrained_block_function () =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some (NTDSL.kaiming uniform () : _)) "w") () in
    w
let _ =
  (own_function, own_constrained, own_constrained_head, own_constrained_let,
    own_pair, own_named_form, own_bits, own_try, own_local_module,
    own_escaped_pipeline, own_binding_operator, own_value, own_parameter,
    own_case, own_match, own_operand, escaped_pipeline, escaped_application,
    escaped_reference, own_escaped_application, own_bits_under_exception,
    einsum_result, match_arms, function_arms, piped_arms, try_arms,
    operator_arms, nested_arms, user_function_arms, dsl_under_exception,
    dsl_under_module, converting_binding_operator, dsl_under_constraint,
    user_function_wrapped, constrained_uniform, constrained_uniform_head,
    constrained_stretch, constrained_user_function,
    constrained_block_function)
let _ =
  (constrained_pointmul, constrained_pointdiv, constrained_partial,
    constrained_partial_type, constrained_nested,
    constrained_partial_ternary, constrained_neg, constrained_power,
    constrained_slice, constrained_shadowed, constrained_function_body)
module Extended_own =
  struct
    [@@@warning "-unused-value-declaration"]
    let ( let* ) x f = f x
    module DSL_modules =
      struct
        module Ir = Ir
        module Shape = Shape
        module Tensor = Tensor
        open
          struct
            module Ocannl_extended_tdsl =
              struct
                include TDSL
                let own_function =
                  let open! TDSL.O in
                    let __ocannl_body a =
                      let my_init a =
                        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                          (fun () -> NTDSL.neg a) in
                      Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                        (fun () -> my_init a) in
                    let __ocannl_scheme =
                      Tensor.Scheme.For_ppx.deferred
                        ~name:"%op function at ./test_initializer_heads.ml:647"
                        ~arity:1
                        (function
                         | a::[] -> __ocannl_body a
                         | _ -> assert false) in
                    fun a ->
                      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a]
                        (fun () -> __ocannl_body a)
                and own_pipeline =
                  let open! TDSL.O in
                    let __ocannl_body a b =
                      let sub b a =
                        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                          (fun () -> NTDSL.sub a b) in
                      let __x = a in
                      Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                        (fun () ->
                           (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                              (fun () -> sub b)) __x) in
                    let __ocannl_scheme =
                      Tensor.Scheme.For_ppx.deferred
                        ~name:"%op function at ./test_initializer_heads.ml:651"
                        ~arity:2
                        (function
                         | a::b::[] -> __ocannl_body a b
                         | _ -> assert false) in
                    fun a b ->
                      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a; b]
                        (fun () -> __ocannl_body a b)
                and own_constrained_pipeline =
                  let open! TDSL.O in
                    let __ocannl_body a b =
                      let sub b a =
                        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                          (fun () -> NTDSL.sub a b) in
                      let __x = a in
                      Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                        (fun () ->
                           (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                              (fun () -> sub b) : _) __x) in
                    let __ocannl_scheme =
                      Tensor.Scheme.For_ppx.deferred
                        ~name:"%op function at ./test_initializer_heads.ml:655"
                        ~arity:2
                        (function
                         | a::b::[] -> __ocannl_body a b
                         | _ -> assert false) in
                    fun a b ->
                      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a; b]
                        (fun () -> __ocannl_body a b)
                and own_let_pipeline =
                  let open! TDSL.O in
                    let __ocannl_body a b =
                      let __x = a in
                      Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                        (fun () ->
                           (let sub b a =
                              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                                (fun () -> NTDSL.sub a b) in
                            Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                              (fun () -> sub b)) __x) in
                    let __ocannl_scheme =
                      Tensor.Scheme.For_ppx.deferred
                        ~name:"%op function at ./test_initializer_heads.ml:661"
                        ~arity:2
                        (function
                         | a::b::[] -> __ocannl_body a b
                         | _ -> assert false) in
                    fun a b ->
                      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a; b]
                        (fun () -> __ocannl_body a b)
                and own_if_pipeline =
                  let open! TDSL.O in
                    fun ~flag a b ->
                      let sub b a =
                        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                          (fun () -> NTDSL.sub a b) in
                      let add b a =
                        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                          (fun () -> NTDSL.add a b) in
                      let __x = a in
                      Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                        (fun () ->
                           (if flag
                            then
                              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                                (fun () -> sub b)
                            else
                              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                                (fun () -> add b)) __x)
                and own_match_pipeline =
                  let open! TDSL.O in
                    fun ~f a b ->
                      let sub b a =
                        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                          (fun () -> NTDSL.sub a b) in
                      let __x = a in
                      Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                        (fun () ->
                           (match f with
                            | Some f ->
                                Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                                  (fun () -> f b)
                            | None ->
                                Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                                  (fun () -> sub b)) __x)
                and own_function_pipeline =
                  let open! TDSL.O in
                    let __ocannl_body a b =
                      let sub b a =
                        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                          (fun () -> NTDSL.sub a b) in
                      let __x = a in
                      Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                        (fun () ->
                           (fun x ->
                              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                                (fun () -> sub b x)) __x) in
                    let __ocannl_scheme =
                      Tensor.Scheme.For_ppx.deferred
                        ~name:"%op function at ./test_initializer_heads.ml:676"
                        ~arity:2
                        (function
                         | a::b::[] -> __ocannl_body a b
                         | _ -> assert false) in
                    fun a b ->
                      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a; b]
                        (fun () -> __ocannl_body a b)
                and own_nested_pipeline =
                  let open! TDSL.O in
                    let __ocannl_body a b =
                      let sub b a =
                        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                          (fun () -> NTDSL.sub a b) in
                      let __x_ = a in
                      (let __x = b in
                       Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                         (fun () -> sub __x)) __x_ in
                    let __ocannl_scheme =
                      Tensor.Scheme.For_ppx.deferred
                        ~name:"%op function at ./test_initializer_heads.ml:680"
                        ~arity:2
                        (function
                         | a::b::[] -> __ocannl_body a b
                         | _ -> assert false) in
                    fun a b ->
                      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a; b]
                        (fun () -> __ocannl_body a b)
                and own_applied_pipeline =
                  let open! TDSL.O in
                    let __ocannl_body a b =
                      let add a b =
                        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                          (fun () -> NTDSL.sub a b) in
                      (let __x = a in
                       Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                         (fun () -> add __x)) b in
                    let __ocannl_scheme =
                      Tensor.Scheme.For_ppx.deferred
                        ~name:"%op function at ./test_initializer_heads.ml:686"
                        ~arity:2
                        (function
                         | a::b::[] -> __ocannl_body a b
                         | _ -> assert false) in
                    fun a b ->
                      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a; b]
                        (fun () -> __ocannl_body a b)
                and own_unit_stage =
                  let open! TDSL.O in
                    let __ocannl_body a =
                      let add x () =
                        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                          (fun () -> NTDSL.sub a x) in
                      Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                        (fun () ->
                           Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                             (fun () -> add (TDSL.number ?label:None 2.0)) ()) in
                    let __ocannl_scheme =
                      Tensor.Scheme.For_ppx.deferred
                        ~name:"%op function at ./test_initializer_heads.ml:690"
                        ~arity:1
                        (function
                         | a::[] -> __ocannl_body a
                         | _ -> assert false) in
                    fun a ->
                      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a]
                        (fun () -> __ocannl_body a)
                and own_let_head =
                  let open! TDSL.O in
                    let __ocannl_body a =
                      Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                        (fun () ->
                           Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                             (fun () ->
                                (let add x () =
                                   Tensor.Scheme.For_ppx.at_site
                                     Stdlib.__POS__ (fun () -> NTDSL.sub a x) in
                                 add) (TDSL.number ?label:None 2.0)) ()) in
                    let __ocannl_scheme =
                      Tensor.Scheme.For_ppx.deferred
                        ~name:"%op function at ./test_initializer_heads.ml:694"
                        ~arity:1
                        (function
                         | a::[] -> __ocannl_body a
                         | _ -> assert false) in
                    fun a ->
                      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a]
                        (fun () -> __ocannl_body a)
                and own_constrained =
                  let open! TDSL.O in
                    let __ocannl_body a b =
                      let add a b =
                        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                          (fun () -> NTDSL.sub a b) in
                      (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                         (fun () -> add a b) : Tensor.op_fun) in
                    let __ocannl_scheme =
                      Tensor.Scheme.For_ppx.deferred
                        ~name:"%op function at ./test_initializer_heads.ml:700"
                        ~arity:2
                        (function
                         | a::b::[] -> __ocannl_body a b
                         | _ -> assert false) in
                    fun a b ->
                      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a; b]
                        (fun () -> __ocannl_body a b)
                and own_pair =
                  let open! TDSL.O in
                    let __ocannl_body a b =
                      let add (a, b) =
                        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                          (fun () -> NTDSL.sub a b) in
                      Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                        (fun () -> add (a, b)) in
                    let __ocannl_scheme =
                      Tensor.Scheme.For_ppx.deferred
                        ~name:"%op function at ./test_initializer_heads.ml:704"
                        ~arity:2
                        (function
                         | a::b::[] -> __ocannl_body a b
                         | _ -> assert false) in
                    fun a b ->
                      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a; b]
                        (fun () -> __ocannl_body a b)
                and own_named_form =
                  let open! TDSL.O in
                    let __ocannl_body a =
                      let einsum1 (_ : string) a =
                        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                          (fun () -> NTDSL.neg a) in
                      Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                        (fun () -> einsum1 "stride*o => o" a) in
                    let __ocannl_scheme =
                      Tensor.Scheme.For_ppx.deferred
                        ~name:"%op function at ./test_initializer_heads.ml:708"
                        ~arity:1
                        (function
                         | a::[] -> __ocannl_body a
                         | _ -> assert false) in
                    fun a ->
                      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a]
                        (fun () -> __ocannl_body a)
                and own_comparison =
                  let open! TDSL.O in
                    let __ocannl_body a b =
                      let (>) a b =
                        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                          (fun () -> NTDSL.sub a b) in
                      Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                        (fun () -> a > b) in
                    let __ocannl_scheme =
                      Tensor.Scheme.For_ppx.deferred
                        ~name:"%op function at ./test_initializer_heads.ml:712"
                        ~arity:2
                        (function
                         | a::b::[] -> __ocannl_body a b
                         | _ -> assert false) in
                    fun a b ->
                      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a; b]
                        (fun () -> __ocannl_body a b)
                and own_match =
                  let open! TDSL.O in
                    fun ~f a b ->
                      match f with
                      | Some add ->
                          Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                            (fun () -> add a b)
                      | None ->
                          Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                            (fun () -> NTDSL.sub a b)
                and own_try =
                  let open! TDSL.O in
                    let __ocannl_body a b =
                      let add a b =
                        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                          (fun () -> NTDSL.sub a b) in
                      try
                        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                          (fun () -> add a b)
                      with
                      | _ ->
                          Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                            (fun () -> add b a) in
                    let __ocannl_scheme =
                      Tensor.Scheme.For_ppx.deferred
                        ~name:"%op function at ./test_initializer_heads.ml:718"
                        ~arity:2
                        (function
                         | a::b::[] -> __ocannl_body a b
                         | _ -> assert false) in
                    fun a b ->
                      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a; b]
                        (fun () -> __ocannl_body a b)
                and own_local_module =
                  let open! TDSL.O in
                    let __ocannl_body a b =
                      let add a b =
                        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                          (fun () -> NTDSL.sub a b) in
                      let module M = NTDSL.O in
                        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                          (fun () ->
                             add a
                               (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                                  (fun () -> M.relu b))) in
                    let __ocannl_scheme =
                      Tensor.Scheme.For_ppx.deferred
                        ~name:"%op function at ./test_initializer_heads.ml:722"
                        ~arity:2
                        (function
                         | a::b::[] -> __ocannl_body a b
                         | _ -> assert false) in
                    fun a b ->
                      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a; b]
                        (fun () -> __ocannl_body a b)
                and own_binding_operator =
                  let open! TDSL.O in
                    let __ocannl_body a b =
                      let add a b =
                        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                          (fun () -> NTDSL.sub a b) in
                      let* sub = add
                       in
                      Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                        (fun () -> sub a b) in
                    let __ocannl_scheme =
                      Tensor.Scheme.For_ppx.deferred
                        ~name:"%op function at ./test_initializer_heads.ml:727"
                        ~arity:2
                        (function
                         | a::b::[] -> __ocannl_body a b
                         | _ -> assert false) in
                    fun a b ->
                      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a; b]
                        (fun () -> __ocannl_body a b)
                and own_inner_parameter =
                  let open! TDSL.O in
                    let __ocannl_body a b =
                      Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                        (fun () ->
                           (fun add ->
                              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                                (fun () -> add a b))
                             (fun a b ->
                                Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                                  (fun () -> NTDSL.sub a b))) in
                    let __ocannl_scheme =
                      Tensor.Scheme.For_ppx.deferred
                        ~name:"%op function at ./test_initializer_heads.ml:732"
                        ~arity:2
                        (function
                         | a::b::[] -> __ocannl_body a b
                         | _ -> assert false) in
                    fun a b ->
                      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a; b]
                        (fun () -> __ocannl_body a b)
                and own_value =
                  let open! TDSL.O in
                    let __ocannl_body a b =
                      let add =
                        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                          (fun () -> NTDSL.sub a b) in
                      add in
                    let __ocannl_scheme =
                      Tensor.Scheme.For_ppx.deferred
                        ~name:"%op function at ./test_initializer_heads.ml:734"
                        ~arity:2
                        (function
                         | a::b::[] -> __ocannl_body a b
                         | _ -> assert false) in
                    fun a b ->
                      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a; b]
                        (fun () -> __ocannl_body a b)
                and own_escaped =
                  let open! TDSL.O in
                    let __ocannl_body a b =
                      let add a b =
                        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                          (fun () -> NTDSL.sub a b) in
                      Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                        (fun () -> add a b) in
                    let __ocannl_scheme =
                      Tensor.Scheme.For_ppx.deferred
                        ~name:"%op function at ./test_initializer_heads.ml:738"
                        ~arity:2
                        (function
                         | a::b::[] -> __ocannl_body a b
                         | _ -> assert false) in
                    fun a b ->
                      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a; b]
                        (fun () -> __ocannl_body a b)
                and own_escaped_power =
                  let open! TDSL.O in
                    let __ocannl_body a =
                      let ( **. ) base _ =
                        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                          (fun () -> NTDSL.relu base) in
                      Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                        (fun () -> a **. (TDSL.number ?label:None 2.0)) in
                    let __ocannl_scheme =
                      Tensor.Scheme.For_ppx.deferred
                        ~name:"%op function at ./test_initializer_heads.ml:742"
                        ~arity:1
                        (function
                         | a::[] -> __ocannl_body a
                         | _ -> assert false) in
                    fun a ->
                      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a]
                        (fun () -> __ocannl_body a)
                and own_under_escape =
                  let open! TDSL.O in
                    let __ocannl_body a b =
                      let add a b =
                        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                          (fun () -> NTDSL.sub a b) in
                      Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                        (fun () -> add a b) in
                    let __ocannl_scheme =
                      Tensor.Scheme.For_ppx.deferred
                        ~name:"%op function at ./test_initializer_heads.ml:746"
                        ~arity:2
                        (function
                         | a::b::[] -> __ocannl_body a b
                         | _ -> assert false) in
                    fun a b ->
                      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a; b]
                        (fun () -> __ocannl_body a b)
                and own_escaped_case =
                  let open! TDSL.O in
                    fun ~f a b -> match f with | add -> add a b
                module O =
                  struct
                    open
                      struct
                        module Ocannl_ext_callees =
                          struct
                            let ext_0 = own_function
                            and ext_1 = own_pipeline
                            and ext_2 = own_constrained_pipeline
                            and ext_3 = own_let_pipeline
                            and ext_4 = own_if_pipeline
                            and ext_5 = own_match_pipeline
                            and ext_6 = own_function_pipeline
                            and ext_7 = own_nested_pipeline
                            and ext_8 = own_applied_pipeline
                            and ext_9 = own_unit_stage
                            and ext_10 = own_let_head
                            and ext_11 = own_constrained
                            and ext_12 = own_pair
                            and ext_13 = own_named_form
                            and ext_14 = own_comparison
                            and ext_15 = own_match
                            and ext_16 = own_try
                            and ext_17 = own_local_module
                            and ext_18 = own_binding_operator
                            and ext_19 = own_inner_parameter
                            and ext_20 = own_value
                            and ext_21 = own_escaped
                            and ext_22 = own_escaped_power
                            and ext_23 = own_under_escape
                            and ext_24 = own_escaped_case
                          end
                      end
                    include TDSL.O
                    let own_function ?label ?node_label a =
                      Ocannl_ext_callees.ext_0 a ?label ?node_label ()
                    and own_pipeline ?label ?node_label a b =
                      Ocannl_ext_callees.ext_1 a b ?label ?node_label ()
                    and own_constrained_pipeline ?label ?node_label a b =
                      Ocannl_ext_callees.ext_2 a b ?label ?node_label ()
                    and own_let_pipeline ?label ?node_label a b =
                      Ocannl_ext_callees.ext_3 a b ?label ?node_label ()
                    and own_if_pipeline ?label ?node_label ~flag a b =
                      Ocannl_ext_callees.ext_4 ~flag a b ?label ?node_label
                        ()
                    and own_match_pipeline ?label ?node_label ~f a b =
                      Ocannl_ext_callees.ext_5 ~f a b ?label ?node_label ()
                    and own_function_pipeline ?label ?node_label a b =
                      Ocannl_ext_callees.ext_6 a b ?label ?node_label ()
                    and own_nested_pipeline ?label ?node_label a b =
                      Ocannl_ext_callees.ext_7 a b ?label ?node_label ()
                    and own_applied_pipeline ?label ?node_label a b =
                      Ocannl_ext_callees.ext_8 a b ?label ?node_label ()
                    and own_unit_stage ?label ?node_label a =
                      Ocannl_ext_callees.ext_9 a ?label ?node_label ()
                    and own_let_head ?label ?node_label a =
                      Ocannl_ext_callees.ext_10 a ?label ?node_label ()
                    and own_constrained ?label ?node_label a b =
                      Ocannl_ext_callees.ext_11 a b ?label ?node_label ()
                    and own_pair ?label ?node_label a b =
                      Ocannl_ext_callees.ext_12 a b ?label ?node_label ()
                    and own_named_form ?label ?node_label a =
                      Ocannl_ext_callees.ext_13 a ?label ?node_label ()
                    and own_comparison ?label ?node_label a b =
                      Ocannl_ext_callees.ext_14 a b ?label ?node_label ()
                    and own_match ?label ?node_label ~f a b =
                      Ocannl_ext_callees.ext_15 ~f a b ?label ?node_label ()
                    and own_try ?label ?node_label a b =
                      Ocannl_ext_callees.ext_16 a b ?label ?node_label ()
                    and own_local_module ?label ?node_label a b =
                      Ocannl_ext_callees.ext_17 a b ?label ?node_label ()
                    and own_binding_operator ?label ?node_label a b =
                      Ocannl_ext_callees.ext_18 a b ?label ?node_label ()
                    and own_inner_parameter ?label ?node_label a b =
                      Ocannl_ext_callees.ext_19 a b ?label ?node_label ()
                    and own_value ?label ?node_label a b =
                      Ocannl_ext_callees.ext_20 a b ?label ?node_label ()
                    and own_escaped ?label ?node_label a b =
                      Ocannl_ext_callees.ext_21 a b ?label ?node_label ()
                    and own_escaped_power ?label ?node_label a =
                      Ocannl_ext_callees.ext_22 a ?label ?node_label ()
                    and own_under_escape ?label ?node_label a b =
                      Ocannl_ext_callees.ext_23 a b ?label ?node_label ()
                    and own_escaped_case ?label ?node_label ~f a b =
                      Ocannl_ext_callees.ext_24 ~f a b ?label ?node_label ()
                  end
              end
          end
        module NTDSL =
          struct
            include NTDSL
            let own_function =
              let open! NTDSL.O in
                fun a ->
                  let my_init a =
                    Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                      (fun () -> NTDSL.neg a) in
                  Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                    (fun () -> my_init a)
            and own_pipeline =
              let open! NTDSL.O in
                fun a b ->
                  let sub b a =
                    Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                      (fun () -> NTDSL.sub a b) in
                  let __x = a in
                  Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                    (fun () ->
                       (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                          (fun () -> sub b)) __x)
            and own_constrained_pipeline =
              let open! NTDSL.O in
                fun a b ->
                  let sub b a =
                    Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                      (fun () -> NTDSL.sub a b) in
                  let __x = a in
                  Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                    (fun () ->
                       (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                          (fun () -> sub b) : _) __x)
            and own_let_pipeline =
              let open! NTDSL.O in
                fun a b ->
                  let __x = a in
                  Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                    (fun () ->
                       (let sub b a =
                          Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                            (fun () -> NTDSL.sub a b) in
                        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                          (fun () -> sub b)) __x)
            and own_if_pipeline =
              let open! NTDSL.O in
                fun ~flag a b ->
                  let sub b a =
                    Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                      (fun () -> NTDSL.sub a b) in
                  let add b a =
                    Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                      (fun () -> NTDSL.add a b) in
                  let __x = a in
                  Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                    (fun () ->
                       (if flag
                        then
                          Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                            (fun () -> sub b)
                        else
                          Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                            (fun () -> add b)) __x)
            and own_match_pipeline =
              let open! NTDSL.O in
                fun ~f a b ->
                  let sub b a =
                    Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                      (fun () -> NTDSL.sub a b) in
                  let __x = a in
                  Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                    (fun () ->
                       (match f with
                        | Some f ->
                            Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                              (fun () -> f b)
                        | None ->
                            Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                              (fun () -> sub b)) __x)
            and own_function_pipeline =
              let open! NTDSL.O in
                fun a b ->
                  let sub b a =
                    Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                      (fun () -> NTDSL.sub a b) in
                  let __x = a in
                  Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                    (fun () ->
                       (fun x ->
                          Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                            (fun () -> sub b x)) __x)
            and own_nested_pipeline =
              let open! NTDSL.O in
                fun a b ->
                  let sub b a =
                    Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                      (fun () -> NTDSL.sub a b) in
                  let __x_ = a in
                  (let __x = b in
                   Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                     (fun () -> sub __x)) __x_
            and own_applied_pipeline =
              let open! NTDSL.O in
                fun a b ->
                  let add a b =
                    Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                      (fun () -> NTDSL.sub a b) in
                  (let __x = a in
                   Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                     (fun () -> add __x)) b
            and own_unit_stage =
              let open! NTDSL.O in
                fun a ->
                  let add x () =
                    Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                      (fun () -> NTDSL.sub a x) in
                  Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                    (fun () ->
                       Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                         (fun () -> add (NTDSL.number ?label:None 2.0)) ())
            and own_let_head =
              let open! NTDSL.O in
                fun a ->
                  Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                    (fun () ->
                       Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                         (fun () ->
                            (let add x () =
                               Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                                 (fun () -> NTDSL.sub a x) in
                             add) (NTDSL.number ?label:None 2.0)) ())
            and own_constrained =
              let open! NTDSL.O in
                fun a b ->
                  let add a b =
                    Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                      (fun () -> NTDSL.sub a b) in
                  (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                     (fun () -> add a b) : Tensor.op_fun)
            and own_pair =
              let open! NTDSL.O in
                fun a b ->
                  let add (a, b) =
                    Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                      (fun () -> NTDSL.sub a b) in
                  Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                    (fun () -> add (a, b))
            and own_named_form =
              let open! NTDSL.O in
                fun a ->
                  let einsum1 (_ : string) a =
                    Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                      (fun () -> NTDSL.neg a) in
                  Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                    (fun () -> einsum1 "stride*o => o" a)
            and own_comparison =
              let open! NTDSL.O in
                fun a b ->
                  let (>) a b =
                    Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                      (fun () -> NTDSL.sub a b) in
                  Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                    (fun () -> a > b)
            and own_match =
              let open! NTDSL.O in
                fun ~f a b ->
                  match f with
                  | Some add ->
                      Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                        (fun () -> add a b)
                  | None ->
                      Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                        (fun () -> NTDSL.sub a b)
            and own_try =
              let open! NTDSL.O in
                fun a b ->
                  let add a b =
                    Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                      (fun () -> NTDSL.sub a b) in
                  try
                    Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                      (fun () -> add a b)
                  with
                  | _ ->
                      Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                        (fun () -> add b a)
            and own_local_module =
              let open! NTDSL.O in
                fun a b ->
                  let add a b =
                    Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                      (fun () -> NTDSL.sub a b) in
                  let module M = NTDSL.O in
                    Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                      (fun () ->
                         add a
                           (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                              (fun () -> M.relu b)))
            and own_binding_operator =
              let open! NTDSL.O in
                fun a b ->
                  let add a b =
                    Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                      (fun () -> NTDSL.sub a b) in
                  let* sub = add
                   in
                  Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                    (fun () -> sub a b)
            and own_inner_parameter =
              let open! NTDSL.O in
                fun a b ->
                  Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                    (fun () ->
                       (fun add ->
                          Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                            (fun () -> add a b))
                         (fun a b ->
                            Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                              (fun () -> NTDSL.sub a b)))
            and own_value =
              let open! NTDSL.O in
                fun a b ->
                  let add =
                    Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                      (fun () -> NTDSL.sub a b) in
                  add
            and own_escaped =
              let open! NTDSL.O in
                fun a b ->
                  let add a b =
                    Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                      (fun () -> NTDSL.sub a b) in
                  Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                    (fun () -> add a b)
            and own_escaped_power =
              let open! NTDSL.O in
                fun a ->
                  let ( **. ) base _ =
                    Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                      (fun () -> NTDSL.relu base) in
                  Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                    (fun () -> a **. (NTDSL.number ?label:None 2.0))
            and own_under_escape =
              let open! NTDSL.O in
                fun a b ->
                  let add a b =
                    Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                      (fun () -> NTDSL.sub a b) in
                  Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                    (fun () -> add a b)
            and own_escaped_case =
              let open! NTDSL.O in
                fun ~f a b -> match f with | add -> add a b
            module O =
              struct
                open
                  struct
                    module Ocannl_ext_callees =
                      struct
                        let ext_0 = own_function
                        and ext_1 = own_pipeline
                        and ext_2 = own_constrained_pipeline
                        and ext_3 = own_let_pipeline
                        and ext_4 = own_if_pipeline
                        and ext_5 = own_match_pipeline
                        and ext_6 = own_function_pipeline
                        and ext_7 = own_nested_pipeline
                        and ext_8 = own_applied_pipeline
                        and ext_9 = own_unit_stage
                        and ext_10 = own_let_head
                        and ext_11 = own_constrained
                        and ext_12 = own_pair
                        and ext_13 = own_named_form
                        and ext_14 = own_comparison
                        and ext_15 = own_match
                        and ext_16 = own_try
                        and ext_17 = own_local_module
                        and ext_18 = own_binding_operator
                        and ext_19 = own_inner_parameter
                        and ext_20 = own_value
                        and ext_21 = own_escaped
                        and ext_22 = own_escaped_power
                        and ext_23 = own_under_escape
                        and ext_24 = own_escaped_case
                      end
                  end
                include NTDSL.O
                let own_function ?label ?node_label a =
                  Ocannl_ext_callees.ext_0 a ?label ?node_label ()
                and own_pipeline ?label ?node_label a b =
                  Ocannl_ext_callees.ext_1 a b ?label ?node_label ()
                and own_constrained_pipeline ?label ?node_label a b =
                  Ocannl_ext_callees.ext_2 a b ?label ?node_label ()
                and own_let_pipeline ?label ?node_label a b =
                  Ocannl_ext_callees.ext_3 a b ?label ?node_label ()
                and own_if_pipeline ?label ?node_label ~flag a b =
                  Ocannl_ext_callees.ext_4 ~flag a b ?label ?node_label ()
                and own_match_pipeline ?label ?node_label ~f a b =
                  Ocannl_ext_callees.ext_5 ~f a b ?label ?node_label ()
                and own_function_pipeline ?label ?node_label a b =
                  Ocannl_ext_callees.ext_6 a b ?label ?node_label ()
                and own_nested_pipeline ?label ?node_label a b =
                  Ocannl_ext_callees.ext_7 a b ?label ?node_label ()
                and own_applied_pipeline ?label ?node_label a b =
                  Ocannl_ext_callees.ext_8 a b ?label ?node_label ()
                and own_unit_stage ?label ?node_label a =
                  Ocannl_ext_callees.ext_9 a ?label ?node_label ()
                and own_let_head ?label ?node_label a =
                  Ocannl_ext_callees.ext_10 a ?label ?node_label ()
                and own_constrained ?label ?node_label a b =
                  Ocannl_ext_callees.ext_11 a b ?label ?node_label ()
                and own_pair ?label ?node_label a b =
                  Ocannl_ext_callees.ext_12 a b ?label ?node_label ()
                and own_named_form ?label ?node_label a =
                  Ocannl_ext_callees.ext_13 a ?label ?node_label ()
                and own_comparison ?label ?node_label a b =
                  Ocannl_ext_callees.ext_14 a b ?label ?node_label ()
                and own_match ?label ?node_label ~f a b =
                  Ocannl_ext_callees.ext_15 ~f a b ?label ?node_label ()
                and own_try ?label ?node_label a b =
                  Ocannl_ext_callees.ext_16 a b ?label ?node_label ()
                and own_local_module ?label ?node_label a b =
                  Ocannl_ext_callees.ext_17 a b ?label ?node_label ()
                and own_binding_operator ?label ?node_label a b =
                  Ocannl_ext_callees.ext_18 a b ?label ?node_label ()
                and own_inner_parameter ?label ?node_label a b =
                  Ocannl_ext_callees.ext_19 a b ?label ?node_label ()
                and own_value ?label ?node_label a b =
                  Ocannl_ext_callees.ext_20 a b ?label ?node_label ()
                and own_escaped ?label ?node_label a b =
                  Ocannl_ext_callees.ext_21 a b ?label ?node_label ()
                and own_escaped_power ?label ?node_label a =
                  Ocannl_ext_callees.ext_22 a ?label ?node_label ()
                and own_under_escape ?label ?node_label a b =
                  Ocannl_ext_callees.ext_23 a b ?label ?node_label ()
                and own_escaped_case ?label ?node_label ~f a b =
                  Ocannl_ext_callees.ext_24 ~f a b ?label ?node_label ()
              end
          end
        module TDSL = Ocannl_extended_tdsl
      end
  end
