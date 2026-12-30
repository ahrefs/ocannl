open Ocannl
open Nn_blocks.DSL_modules
[@@@warning "-26-27-32-39"]
let other_power =
  let open! TDSL.O in
    let __ocannl_body a =
      let my_op b _ =
        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
          (fun () -> NTDSL.O.relu b) in
      neg
        ?node_label:(Some
                       (Ir.Tnode.Label.concat
                          [Ir.Tnode.Label.of_list ["other_power"];
                          (a.Tensor.value).Ir.Tnode.label]))
        (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
           (fun () -> my_op a (TDSL.number ?label:None 2.0))) in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"other_power" ~arity:1
        (function | a::[] -> __ocannl_body a | _ -> assert false) in
    fun a ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a]
        (fun () -> __ocannl_body a)
let other_embedding =
  let open! TDSL.O in
    let __ocannl_body a =
      let my_op x =
        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
          (fun () -> NTDSL.O.neg x) in
      (+) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["other_embedding"];
                            (a.Tensor.value).Ir.Tnode.label]))
        a
        (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
           (fun () -> my_op (TDSL.number ?label:None 2.0))) in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"other_embedding" ~arity:1
        (function | a::[] -> __ocannl_body a | _ -> assert false) in
    fun a ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a]
        (fun () -> __ocannl_body a)
let other_pipeline =
  let open! TDSL.O in
    let __ocannl_body a =
      let double b = (+) ?label:(Some ["double"]) b b in
      let my_op b f =
        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
          (fun () ->
             NTDSL.O.neg
               (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__ (fun () -> f b))) in
      neg
        ?node_label:(Some
                       (Ir.Tnode.Label.concat
                          [Ir.Tnode.Label.of_list ["other_pipeline"];
                          (a.Tensor.value).Ir.Tnode.label]))
        (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
           (fun () -> my_op a double)) in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"other_pipeline" ~arity:1
        (function | a::[] -> __ocannl_body a | _ -> assert false) in
    fun a ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a]
        (fun () -> __ocannl_body a)
let other_einsum =
  let open! TDSL.O in
    let __ocannl_body a =
      let my_op b _ =
        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
          (fun () -> NTDSL.O.relu b) in
      neg
        ?node_label:(Some
                       (Ir.Tnode.Label.concat
                          [Ir.Tnode.Label.of_list ["other_einsum"];
                          (a.Tensor.value).Ir.Tnode.label]))
        (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
           (fun () -> my_op a "i => i")) in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"other_einsum" ~arity:1
        (function | a::[] -> __ocannl_body a | _ -> assert false) in
    fun a ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a]
        (fun () -> __ocannl_body a)
let power =
  let open! TDSL.O in
    let __ocannl_body a =
      let ( **. ) b _ =
        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
          (fun () -> NTDSL.O.relu b) in
      neg
        ?node_label:(Some
                       (Ir.Tnode.Label.concat
                          [Ir.Tnode.Label.of_list ["power"];
                          (a.Tensor.value).Ir.Tnode.label]))
        (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
           (fun () -> a **. (TDSL.number ?label:None 2.0))) in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"power" ~arity:1
        (function | a::[] -> __ocannl_body a | _ -> assert false) in
    fun a ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a]
        (fun () -> __ocannl_body a)
let embedding =
  let open! TDSL.O in
    let __ocannl_body a =
      let (!.) x =
        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
          (fun () -> NTDSL.O.neg x) in
      (+) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["embedding"];
                            (a.Tensor.value).Ir.Tnode.label]))
        a
        (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
           (fun () -> !. (TDSL.number ?label:None 2.0))) in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"embedding" ~arity:1
        (function | a::[] -> __ocannl_body a | _ -> assert false) in
    fun a ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a]
        (fun () -> __ocannl_body a)
let integer_embedding =
  let open! TDSL.O in
    let __ocannl_body a =
      let (!..) x =
        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
          (fun () -> NTDSL.O.neg x) in
      (+) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["integer_embedding"];
                            (a.Tensor.value).Ir.Tnode.label]))
        a
        (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
           (fun () -> !.. (TDSL.number (Stdlib.Float.of_int 2)))) in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"integer_embedding" ~arity:1
        (function | a::[] -> __ocannl_body a | _ -> assert false) in
    fun a ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a]
        (fun () -> __ocannl_body a)
let pipeline =
  let open! TDSL.O in
    let __ocannl_body a =
      let double b = (+) ?label:(Some ["double"]) b b in
      let (|>) b f =
        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
          (fun () ->
             NTDSL.O.neg
               (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__ (fun () -> f b))) in
      neg
        ?node_label:(Some
                       (Ir.Tnode.Label.concat
                          [Ir.Tnode.Label.of_list ["pipeline"];
                          (a.Tensor.value).Ir.Tnode.label]))
        (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__ (fun () -> a |> double)) in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"pipeline" ~arity:1
        (function | a::[] -> __ocannl_body a | _ -> assert false) in
    fun a ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a]
        (fun () -> __ocannl_body a)
let einsum_sum =
  let open! TDSL.O in
    let __ocannl_body a =
      let (++) b _ =
        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
          (fun () -> NTDSL.O.relu b) in
      neg
        ?node_label:(Some
                       (Ir.Tnode.Label.concat
                          [Ir.Tnode.Label.of_list ["einsum_sum"];
                          (a.Tensor.value).Ir.Tnode.label]))
        (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
           (fun () -> a ++ "i => i")) in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"einsum_sum" ~arity:1
        (function | a::[] -> __ocannl_body a | _ -> assert false) in
    fun a ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a]
        (fun () -> __ocannl_body a)
let einsum_max =
  let open! TDSL.O in
    let __ocannl_body a =
      let (@^^) b _ =
        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
          (fun () -> NTDSL.O.relu b) in
      neg
        ?node_label:(Some
                       (Ir.Tnode.Label.concat
                          [Ir.Tnode.Label.of_list ["einsum_max"];
                          (a.Tensor.value).Ir.Tnode.label]))
        (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
           (fun () -> a @^^ "i => i")) in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"einsum_max" ~arity:1
        (function | a::[] -> __ocannl_body a | _ -> assert false) in
    fun a ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a]
        (fun () -> __ocannl_body a)
let concatenation =
  let open! TDSL.O in
    let __ocannl_body a =
      let (++^) b _ =
        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
          (fun () -> NTDSL.O.relu b) in
      neg
        ?node_label:(Some
                       (Ir.Tnode.Label.concat
                          [Ir.Tnode.Label.of_list ["concatenation"];
                          (a.Tensor.value).Ir.Tnode.label]))
        (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
           (fun () -> a ++^ "i => i")) in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"concatenation" ~arity:1
        (function | a::[] -> __ocannl_body a | _ -> assert false) in
    fun a ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a]
        (fun () -> __ocannl_body a)
let result =
  let open! TDSL.O in
    let __ocannl_body a =
      let ( **. ) b _ =
        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
          (fun () -> NTDSL.O.relu b) in
      Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
        (fun () -> a **. (TDSL.number ?label:None 2.0)) in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"result" ~arity:1
        (function | a::[] -> __ocannl_body a | _ -> assert false) in
    fun a ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a]
        (fun () -> __ocannl_body a)
let right_hand_side =
  let open! TDSL.O in
    let __ocannl_body a =
      let ( **. ) b _ =
        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
          (fun () -> NTDSL.O.relu b) in
      let y =
        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
          (fun () -> a **. (TDSL.number ?label:None 2.0)) in
      neg
        ?node_label:(Some
                       (Ir.Tnode.Label.concat
                          [Ir.Tnode.Label.of_list ["right_hand_side"];
                          (a.Tensor.value).Ir.Tnode.label])) y in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"right_hand_side" ~arity:1
        (function | a::[] -> __ocannl_body a | _ -> assert false) in
    fun a ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a]
        (fun () -> __ocannl_body a)
let initializer_operand a =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some
                        (let ( **. ) b _ = NTDSL.O.relu b in
                         NTDSL.neg (a **. (TDSL.number ?label:None 2.0))))
         "w") () in
    w
let let_outer_name =
  let open! TDSL.O in
    let __ocannl_body a =
      let ( **. ) b _ =
        (-) ?label:(Some ["**."])
          (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
             (fun () -> NTDSL.O.relu b))
          (TDSL.O.( **. ) ?label:None b 2.0) in
      neg
        ?node_label:(Some
                       (Ir.Tnode.Label.concat
                          [Ir.Tnode.Label.of_list ["let_outer_name"];
                          (a.Tensor.value).Ir.Tnode.label]))
        (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
           (fun () -> a **. (TDSL.number ?label:None 2.0))) in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"let_outer_name" ~arity:1
        (function | a::[] -> __ocannl_body a | _ -> assert false) in
    fun a ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a]
        (fun () -> __ocannl_body a)
let let_rec =
  let open! TDSL.O in
    fun ~again a ->
      let rec ( **. ) b e =
        if let open Stdlib in (!again) > 0
        then
          (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
             (fun () -> decr again);
           neg ?label:(Some ["**."])
             (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () -> b **. e)))
        else
          Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
            (fun () -> NTDSL.O.relu b) in
      neg
        ?node_label:(Some
                       (Ir.Tnode.Label.concat
                          [Ir.Tnode.Label.of_list ["let_rec"];
                          (a.Tensor.value).Ir.Tnode.label]))
        (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
           (fun () -> a **. (TDSL.number ?label:None 2.0)))
let branch_scope =
  let open! TDSL.O in
    let __ocannl_body a =
      (+) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["branch_scope"];
                            (a.Tensor.value).Ir.Tnode.label]))
        (neg ?label:None (TDSL.O.( **. ) ?label:None a 2.0))
        (let ( **. ) b _ =
           Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
             (fun () -> NTDSL.O.relu b) in
         neg ?label:None
           (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
              (fun () -> a **. (TDSL.number ?label:None 2.0)))) in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"branch_scope" ~arity:1
        (function | a::[] -> __ocannl_body a | _ -> assert false) in
    fun a ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a]
        (fun () -> __ocannl_body a)
let relu_power b _ = NTDSL.O.relu b
let parameter =
  let open! TDSL.O in
    fun ~pow:( **. ) a ->
      neg
        ?node_label:(Some
                       (Ir.Tnode.Label.concat
                          [Ir.Tnode.Label.of_list ["parameter"];
                          (a.Tensor.value).Ir.Tnode.label]))
        (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
           (fun () -> a **. (TDSL.number ?label:None 2.0)))
let inner_parameter =
  let open! TDSL.O in
    fun ~pow a ->
      Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
        (fun () ->
           (fun ( **. ) ->
              neg
                ?node_label:(Some
                               (Ir.Tnode.Label.concat
                                  [Ir.Tnode.Label.of_list ["inner_parameter"];
                                  (a.Tensor.value).Ir.Tnode.label]))
                (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                   (fun () -> a **. (TDSL.number ?label:None 2.0)))) pow)
let match_case =
  let open! TDSL.O in
    fun ~pow a ->
      match pow with
      | ( **. ) ->
          neg
            ?node_label:(Some
                           (Ir.Tnode.Label.concat
                              [Ir.Tnode.Label.of_list ["match_case"];
                              (a.Tensor.value).Ir.Tnode.label]))
            (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
               (fun () -> a **. (TDSL.number ?label:None 2.0)))
let function_case =
  let open! TDSL.O in
    fun ~pow a ->
      Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
        (fun () ->
           ((function
             | ( **. ) ->
                 neg
                   ?node_label:(Some
                                  (Ir.Tnode.Label.concat
                                     [Ir.Tnode.Label.of_list
                                        ["function_case"];
                                     (a.Tensor.value).Ir.Tnode.label]))
                   (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                      (fun () -> a **. (TDSL.number ?label:None 2.0))))) pow)
exception Power of (Tensor.t -> Tensor.t -> Tensor.t) 
let try_case =
  let open! TDSL.O in
    fun ~pow a ->
      try
        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
          (fun () -> raise (Power pow))
      with
      | Power ( **. ) ->
          neg
            ?node_label:(Some
                           (Ir.Tnode.Label.concat
                              [Ir.Tnode.Label.of_list ["try_case"];
                              (a.Tensor.value).Ir.Tnode.label]))
            (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
               (fun () -> a **. (TDSL.number ?label:None 2.0)))
let ( let* ) x f = f x
let binding_operator =
  let open! TDSL.O in
    fun ~pow a ->
      let* ( **. ) = pow
       in
      neg
        ?node_label:(Some
                       (Ir.Tnode.Label.concat
                          [Ir.Tnode.Label.of_list ["binding_operator"];
                          (a.Tensor.value).Ir.Tnode.label]))
        (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
           (fun () -> a **. (TDSL.number ?label:None 2.0)))
let power_before_unit =
  let open! TDSL.O in
    fun ~pow:( **. ) a () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some (a **. (TDSL.number ?label:None 2.0))) "w") () in
      w
let embedding_before_unit =
  let open! TDSL.O in
    fun ~embed:(!.) () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some (!. (TDSL.number ?label:None 2.0))) "w") () in
      w
module Own_power = struct let ( **. ) b _ = NTDSL.O.relu b end
let name_from_open =
  let open! TDSL.O in
    let __ocannl_body a =
      let open! Own_power in
        neg
          ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["name_from_open"];
                            (a.Tensor.value).Ir.Tnode.label]))
          (TDSL.O.( **. ) ?label:None a 2.0) in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"name_from_open" ~arity:1
        (function | a::[] -> __ocannl_body a | _ -> assert false) in
    fun a ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a]
        (fun () -> __ocannl_body a)
let let_then_open =
  let open! TDSL.O in
    let __ocannl_body a =
      let ( **. ) b _ = b in
      let open! Own_power in
        neg
          ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["let_then_open"];
                            (a.Tensor.value).Ir.Tnode.label]))
          (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
             (fun () -> a **. (TDSL.number ?label:None 2.0))) in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"let_then_open" ~arity:1
        (function | a::[] -> __ocannl_body a | _ -> assert false) in
    fun a ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a]
        (fun () -> __ocannl_body a)
module DSL_modules =
  struct
    module Ir = Ir
    module Shape = Shape
    module Tensor = Tensor
    module TDSL =
      struct
        include TDSL
        let ext_other_power =
          let open! TDSL.O in
            let __ocannl_body a =
              let my_op b _ =
                Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                  (fun () -> NTDSL.O.relu b) in
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () ->
                   TDSL.neg
                     (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                        (fun () -> my_op a (TDSL.number ?label:None 2.0)))) in
            let __ocannl_scheme =
              Tensor.Scheme.For_ppx.deferred
                ~name:"%op function at ./test_operand_own_names.ml:142"
                ~arity:1
                (function | a::[] -> __ocannl_body a | _ -> assert false) in
            fun a ->
              Tensor.Scheme.For_ppx.apply __ocannl_scheme [a]
                (fun () -> __ocannl_body a)
        and ext_power =
          let open! TDSL.O in
            let __ocannl_body a =
              let ( **. ) b _ =
                Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                  (fun () -> NTDSL.O.relu b) in
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () ->
                   TDSL.neg
                     (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                        (fun () -> a **. (TDSL.number ?label:None 2.0)))) in
            let __ocannl_scheme =
              Tensor.Scheme.For_ppx.deferred
                ~name:"%op function at ./test_operand_own_names.ml:146"
                ~arity:1
                (function | a::[] -> __ocannl_body a | _ -> assert false) in
            fun a ->
              Tensor.Scheme.For_ppx.apply __ocannl_scheme [a]
                (fun () -> __ocannl_body a)
        and ext_parameter =
          let open! TDSL.O in
            fun ~pow:( **. ) a ->
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () ->
                   TDSL.neg
                     (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                        (fun () -> a **. (TDSL.number ?label:None 2.0))))
        and ext_right_hand_side =
          let open! TDSL.O in
            let __ocannl_body a =
              let ( **. ) b _ =
                Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                  (fun () -> NTDSL.O.relu b) in
              let y =
                Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                  (fun () -> a **. (TDSL.number ?label:None 2.0)) in
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () -> TDSL.neg y) in
            let __ocannl_scheme =
              Tensor.Scheme.For_ppx.deferred
                ~name:"%op function at ./test_operand_own_names.ml:152"
                ~arity:1
                (function | a::[] -> __ocannl_body a | _ -> assert false) in
            fun a ->
              Tensor.Scheme.For_ppx.apply __ocannl_scheme [a]
                (fun () -> __ocannl_body a)
        and ext_embedding =
          let open! TDSL.O in
            let __ocannl_body a =
              let (!.) x =
                Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                  (fun () -> NTDSL.O.neg x) in
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () ->
                   TDSL.add a
                     (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                        (fun () -> !. (TDSL.number ?label:None 2.0)))) in
            let __ocannl_scheme =
              Tensor.Scheme.For_ppx.deferred
                ~name:"%op function at ./test_operand_own_names.ml:157"
                ~arity:1
                (function | a::[] -> __ocannl_body a | _ -> assert false) in
            fun a ->
              Tensor.Scheme.For_ppx.apply __ocannl_scheme [a]
                (fun () -> __ocannl_body a)
        and ext_pipeline =
          let open! TDSL.O in
            let __ocannl_body a =
              let double b = (+) ?label:(Some ["double"]) b b in
              let (|>) b f =
                Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                  (fun () ->
                     NTDSL.O.neg
                       (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                          (fun () -> f b))) in
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () ->
                   TDSL.neg
                     (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                        (fun () -> a |> double))) in
            let __ocannl_scheme =
              Tensor.Scheme.For_ppx.deferred
                ~name:"%op function at ./test_operand_own_names.ml:161"
                ~arity:1
                (function | a::[] -> __ocannl_body a | _ -> assert false) in
            fun a ->
              Tensor.Scheme.For_ppx.apply __ocannl_scheme [a]
                (fun () -> __ocannl_body a)
        and ext_einsum =
          let open! TDSL.O in
            let __ocannl_body a =
              let (++) b _ =
                Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                  (fun () -> NTDSL.O.relu b) in
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () ->
                   TDSL.neg
                     (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                        (fun () -> a ++ "i => i"))) in
            let __ocannl_scheme =
              Tensor.Scheme.For_ppx.deferred
                ~name:"%op function at ./test_operand_own_names.ml:166"
                ~arity:1
                (function | a::[] -> __ocannl_body a | _ -> assert false) in
            fun a ->
              Tensor.Scheme.For_ppx.apply __ocannl_scheme [a]
                (fun () -> __ocannl_body a)
        and ext_escaped =
          let open! TDSL.O in
            let __ocannl_body a =
              let ( **. ) b _ =
                Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                  (fun () -> NTDSL.O.relu b) in
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () ->
                   NTDSL.neg
                     (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                        (fun () -> a **. (TDSL.number ?label:None 2.0)))) in
            let __ocannl_scheme =
              Tensor.Scheme.For_ppx.deferred
                ~name:"%op function at ./test_operand_own_names.ml:171"
                ~arity:1
                (function | a::[] -> __ocannl_body a | _ -> assert false) in
            fun a ->
              Tensor.Scheme.For_ppx.apply __ocannl_scheme [a]
                (fun () -> __ocannl_body a)
        module O =
          struct
            open
              struct
                module Ocannl_ext_callees =
                  struct
                    let ext_0 = ext_other_power
                    and ext_1 = ext_power
                    and ext_2 = ext_parameter
                    and ext_3 = ext_right_hand_side
                    and ext_4 = ext_embedding
                    and ext_5 = ext_pipeline
                    and ext_6 = ext_einsum
                    and ext_7 = ext_escaped
                  end
              end
            include TDSL.O
            let ext_other_power ?label ?node_label a =
              Ocannl_ext_callees.ext_0 a ?label ?node_label ()
            and ext_power ?label ?node_label a =
              Ocannl_ext_callees.ext_1 a ?label ?node_label ()
            and ext_parameter ?label ?node_label ~pow:( **. ) a =
              Ocannl_ext_callees.ext_2 ~pow:( **. ) a ?label ?node_label ()
            and ext_right_hand_side ?label ?node_label a =
              Ocannl_ext_callees.ext_3 a ?label ?node_label ()
            and ext_embedding ?label ?node_label a =
              Ocannl_ext_callees.ext_4 a ?label ?node_label ()
            and ext_pipeline ?label ?node_label a =
              Ocannl_ext_callees.ext_5 a ?label ?node_label ()
            and ext_einsum ?label ?node_label a =
              Ocannl_ext_callees.ext_6 a ?label ?node_label ()
            and ext_escaped ?label ?node_label a =
              Ocannl_ext_callees.ext_7 a ?label ?node_label ()
          end
      end
    module NTDSL =
      struct
        include NTDSL
        let ext_other_power =
          let open! NTDSL.O in
            fun a ->
              let my_op b _ =
                Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                  (fun () -> NTDSL.O.relu b) in
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () ->
                   NTDSL.neg
                     (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                        (fun () -> my_op a (NTDSL.number ?label:None 2.0))))
        and ext_power =
          let open! NTDSL.O in
            fun a ->
              let ( **. ) b _ =
                Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                  (fun () -> NTDSL.O.relu b) in
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () ->
                   NTDSL.neg
                     (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                        (fun () -> a **. (NTDSL.number ?label:None 2.0))))
        and ext_parameter =
          let open! NTDSL.O in
            fun ~pow:( **. ) a ->
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () ->
                   NTDSL.neg
                     (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                        (fun () -> a **. (NTDSL.number ?label:None 2.0))))
        and ext_right_hand_side =
          let open! NTDSL.O in
            fun a ->
              let ( **. ) b _ =
                Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                  (fun () -> NTDSL.O.relu b) in
              let y =
                Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                  (fun () -> a **. (NTDSL.number ?label:None 2.0)) in
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () -> NTDSL.neg y)
        and ext_embedding =
          let open! NTDSL.O in
            fun a ->
              let (!.) x =
                Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                  (fun () -> NTDSL.O.neg x) in
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () ->
                   NTDSL.add a
                     (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                        (fun () -> !. (NTDSL.number ?label:None 2.0))))
        and ext_pipeline =
          let open! NTDSL.O in
            fun a ->
              let double b = (+) ?label:(Some ["double"]) b b in
              let (|>) b f =
                Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                  (fun () ->
                     NTDSL.O.neg
                       (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                          (fun () -> f b))) in
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () ->
                   NTDSL.neg
                     (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                        (fun () -> a |> double)))
        and ext_einsum =
          let open! NTDSL.O in
            fun a ->
              let (++) b _ =
                Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                  (fun () -> NTDSL.O.relu b) in
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () ->
                   NTDSL.neg
                     (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                        (fun () -> a ++ "i => i")))
        and ext_escaped =
          let open! NTDSL.O in
            fun a ->
              let ( **. ) b _ =
                Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                  (fun () -> NTDSL.O.relu b) in
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () ->
                   NTDSL.neg
                     (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                        (fun () -> a **. (NTDSL.number ?label:None 2.0))))
        module O =
          struct
            open
              struct
                module Ocannl_ext_callees =
                  struct
                    let ext_0 = ext_other_power
                    and ext_1 = ext_power
                    and ext_2 = ext_parameter
                    and ext_3 = ext_right_hand_side
                    and ext_4 = ext_embedding
                    and ext_5 = ext_pipeline
                    and ext_6 = ext_einsum
                    and ext_7 = ext_escaped
                  end
              end
            include NTDSL.O
            let ext_other_power ?label ?node_label a =
              Ocannl_ext_callees.ext_0 a ?label ?node_label ()
            and ext_power ?label ?node_label a =
              Ocannl_ext_callees.ext_1 a ?label ?node_label ()
            and ext_parameter ?label ?node_label ~pow:( **. ) a =
              Ocannl_ext_callees.ext_2 ~pow:( **. ) a ?label ?node_label ()
            and ext_right_hand_side ?label ?node_label a =
              Ocannl_ext_callees.ext_3 a ?label ?node_label ()
            and ext_embedding ?label ?node_label a =
              Ocannl_ext_callees.ext_4 a ?label ?node_label ()
            and ext_pipeline ?label ?node_label a =
              Ocannl_ext_callees.ext_5 a ?label ?node_label ()
            and ext_einsum ?label ?node_label a =
              Ocannl_ext_callees.ext_6 a ?label ?node_label ()
            and ext_escaped ?label ?node_label a =
              Ocannl_ext_callees.ext_7 a ?label ?node_label ()
          end
      end
  end
let () =
  let source =
    Tensor.term_init [|2.;(-4.);8.;(-16.)|] ~grad_spec:Prohibit_grad () in
  let ctx =
    Train.forward_once ~requests:[((source.Tensor.value), Materialize)]
      (Context.cpu ()) (TDSL.O.neg source) in
  let relu = [|2.;0.;8.;0.|]
  and neg_relu = [|(-2.);0.;(-8.);0.|] in
  let minus_two = [|0.;(-6.);6.;(-18.)|]
  and doubled = [|4.;(-8.);16.;(-32.)|] in
  let neg_square = [|(-4.);(-16.);(-64.);(-256.)|] in
  let pow = relu_power in
  let op =
    [("a power of another name", (other_power source), neg_relu);
    ("an embedding of another name", (other_embedding source), minus_two);
    ("a pipeline of another name", (other_pipeline source), doubled);
    ("an einsum of another name", (other_einsum source), neg_relu);
    ("**.", (power source), neg_relu);
    ("!.", (embedding source), minus_two);
    ("!..", (integer_embedding source), minus_two);
    ("|>", (pipeline source), doubled);
    ("++", (einsum_sum source), neg_relu);
    ("@^^", (einsum_max source), neg_relu);
    ("++^", (concatenation source), neg_relu);
    ("the result", (result source), relu);
    ("a right-hand side", (right_hand_side source), neg_relu);
    ("an operand of an initializer", (initializer_operand source), neg_relu);
    ("let over the DSL's name", (let_outer_name source), [|2.;16.;56.;256.|]);
    ("let rec, called again once", (let_rec ~again:(ref 1) source), relu);
    ("a use outside the let", (branch_scope source),
      [|(-6.);(-16.);(-72.);(-256.)|]);
    ("parameter", (parameter ~pow source), neg_relu);
    ("inner parameter", (inner_parameter ~pow source), neg_relu);
    ("match case", (match_case ~pow source), neg_relu);
    ("function case", (function_case ~pow source), neg_relu);
    ("try case", (try_case ~pow source), neg_relu);
    ("binding operator", (binding_operator ~pow source), neg_relu);
    ("**. before (), in an initializer",
      (power_before_unit ~pow:(fun b _ -> NTDSL.relu b) source ()), relu);
    ("!. before (), in an initializer",
      (embedding_before_unit ~embed:(fun _ -> NTDSL.relu source) ()), relu);
    ("a name from an open", (name_from_open source), neg_square);
    ("let, then an open", (let_then_open source), neg_relu)] in
  let tdsl =
    let open DSL_modules.TDSL.O in
      [("a power of another name", (ext_other_power source), neg_relu);
      ("**.", (ext_power source), neg_relu);
      ("parameter", (ext_parameter ~pow source), neg_relu);
      ("a right-hand side", (ext_right_hand_side source), neg_relu);
      ("!.", (ext_embedding source), minus_two);
      ("|>", (ext_pipeline source), doubled);
      ("++", (ext_einsum source), neg_relu);
      ("an escaped result", (ext_escaped source), neg_relu)] in
  let ntdsl =
    let open DSL_modules.NTDSL.O in
      [("a power of another name", (ext_other_power source), neg_relu);
      ("**.", (ext_power source), neg_relu);
      ("parameter", (ext_parameter ~pow source), neg_relu)] in
  let cases =
    List.concat_map
      (fun (dsl, cases) ->
         List.map (fun (name, t, expected) -> (dsl, name, t, expected)) cases)
      [("%op", op); ("extended TDSL", tdsl); ("extended NTDSL", ntdsl)] in
  let requests =
    List.concat_map
      (fun (_, _, t, _) ->
         [((t.Tensor.value), Ir.Tnode.Materialize);
         ((t.Tensor.value), Ir.Tnode.Observe)]) cases in
  let combined =
    List.fold_left (fun acc (_, _, t, _) -> TDSL.O.add acc t) source cases in
  let ctx = Train.forward_once ~requests ctx combined in
  List.iter
    (fun (dsl, name, t, expected) ->
       Verdict.Claims.pf
         "%s, %s: the definition computes its expected values" dsl name
         (Array.for_all2 Float.equal (Context.get_values ctx t.Tensor.value)
            expected)) cases
