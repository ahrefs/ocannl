open Ocannl
open Nn_blocks.DSL_modules
[@@@warning "-26-27-32-33-39"]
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
let named_form =
  let open! TDSL.O in
    let __ocannl_body a stride =
      let einsum1 (_ : string) x =
        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
          (fun () -> NTDSL.O.neg x) in
      (+) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["named_form"];
                            (a.Tensor.value).Ir.Tnode.label;
                            (stride.Tensor.value).Ir.Tnode.label]))
        (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
           (fun () -> einsum1 "stride*i => i" a))
        stride in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"named_form" ~arity:2
        (function
         | a::stride::[] -> __ocannl_body a stride
         | _ -> assert false) in
    fun a stride ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a; stride]
        (fun () -> __ocannl_body a stride)
let named_form_parameter =
  let open! TDSL.O in
    fun ~einsum1 a stride ->
      (+) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["named_form_parameter"];
                            (a.Tensor.value).Ir.Tnode.label;
                            (stride.Tensor.value).Ir.Tnode.label]))
        (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
           (fun () -> einsum1 "stride*i => i" a))
        stride
let piped_named_form =
  let open! TDSL.O in
    let __ocannl_body a stride =
      let einsum1 (_ : string) x =
        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
          (fun () -> NTDSL.O.neg x) in
      (+) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["piped_named_form"];
                            (a.Tensor.value).Ir.Tnode.label;
                            (stride.Tensor.value).Ir.Tnode.label]))
        (let __x = a in
         Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
           (fun () ->
              (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                 (fun () -> einsum1 "stride*i => i")) __x))
        stride in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"piped_named_form" ~arity:2
        (function
         | a::stride::[] -> __ocannl_body a stride
         | _ -> assert false) in
    fun a stride ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a; stride]
        (fun () -> __ocannl_body a stride)
let named_concat =
  let open! TDSL.O in
    let __ocannl_body a =
      let concat (_ : string) x =
        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
          (fun () -> NTDSL.O.neg x) in
      TDSL.O.einsum1
        ?node_label:(Some
                       (Ir.Tnode.Label.concat
                          [Ir.Tnode.Label.of_list ["named_concat"];
                          (a.Tensor.value).Ir.Tnode.label])) "...|i => i"
        (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
           (fun () ->
              concat "i; j => i^j" ((TDSL.O.stack ?label:None) `Batch [|a|]))) in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"named_concat" ~arity:1
        (function | a::[] -> __ocannl_body a | _ -> assert false) in
    fun a ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a]
        (fun () -> __ocannl_body a)
let piped_named_concat =
  let open! TDSL.O in
    let __ocannl_body a =
      let concat (_ : string) x =
        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
          (fun () -> NTDSL.O.neg x) in
      TDSL.O.einsum1
        ?node_label:(Some
                       (Ir.Tnode.Label.concat
                          [Ir.Tnode.Label.of_list ["piped_named_concat"];
                          (a.Tensor.value).Ir.Tnode.label])) "...|i => i"
        (let __x = (TDSL.O.stack ?label:None) `Batch [|a|] in
         Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
           (fun () ->
              (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                 (fun () -> concat "i; j => i^j")) __x)) in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"piped_named_concat" ~arity:1
        (function | a::[] -> __ocannl_body a | _ -> assert false) in
    fun a ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a]
        (fun () -> __ocannl_body a)
let power_under_dsl_open =
  let open! TDSL.O in
    fun ~pow:( **. ) x ->
      (+) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["power_under_dsl_open"];
                            (x.Tensor.value).Ir.Tnode.label]))
        (let open! NTDSL.O in NTDSL.O.( **. ) ?label:None x 2.0)
        (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
           (fun () -> x **. (TDSL.number ?label:None 2.0)))
let power_initializer_under_dsl_open =
  let open! TDSL.O in
    fun x () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          (let ( **. ) b _ = NTDSL.neg b in
                           if false
                           then x **. (TDSL.number ?label:None 0.0)
                           else (let open! NTDSL.O in NTDSL.pointpow 2.0 x)))
           "w") () in
      w
let named_form_under_dsl_open =
  let open! TDSL.O in
    fun ~einsum1 ~k:stride a ->
      (+) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list
                               ["named_form_under_dsl_open"];
                            (a.Tensor.value).Ir.Tnode.label]))
        (let open NTDSL.O in
           einsum1 ~spec_source:"stride*i => i"
             (Stdlib.String.concat ""
                [Stdlib.Int.to_string stride; "*"; "i"; " => "; "i"]) a)
        (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
           (fun () -> einsum1 "i" a))
let result_under_open_inside =
  let open! TDSL.O in
    fun ~neg a () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some (let open! NTDSL.O in NTDSL.neg a)) "w") () in
      (+) ?label:(Some ["result_under_open_inside"]) w (neg ?label:None a)
let arm_under_open_inside =
  let open! TDSL.O in
    fun ~neg ~k a () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          (let open! NTDSL.O in
                             match k with
                             | 0 -> NTDSL.neg a
                             | _ -> NTDSL.relu a)) "w") () in
      (+) ?label:(Some ["arm_under_open_inside"]) w (neg ?label:None a)
let arm_under_open_around =
  let open! TDSL.O in
    fun ~neg ~k a () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          (match k with
                           | 0 -> NTDSL.neg a
                           | _ -> NTDSL.relu a)) "w") () in
      (+) ?label:(Some ["arm_under_open_around"]) (let open! NTDSL.O in w)
        (neg ?label:None a)
let operand_under_open_inside =
  let open! TDSL.O in
    fun ~stretch a () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some (NTDSL.neg (let open NTDSL.O in stretch a))) "w")
          () in
      (+) ?label:(Some ["operand_under_open_inside"])
        (let open! NTDSL.O in w)
        (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__ (fun () -> stretch a))
let operand_under_open_around =
  let open! TDSL.O in
    fun a () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some (NTDSL.neg (stretch a))) "w") () in
      let stretch t =
        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
          (fun () -> NTDSL.O.neg t) in
      (+) ?label:(Some ["operand_under_open_around"])
        (let open! NTDSL.O in w)
        (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__ (fun () -> stretch a))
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
let beside_einsum1 =
  let open! TDSL.O in
    let __ocannl_body a =
      let einsum1 ?label:_ _ x =
        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
          (fun () -> NTDSL.O.relu x) in
      neg
        ?node_label:(Some
                       (Ir.Tnode.Label.concat
                          [Ir.Tnode.Label.of_list ["beside_einsum1"];
                          (a.Tensor.value).Ir.Tnode.label]))
        (TDSL.O.einsum1 ?label:None "i => i" a) in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"beside_einsum1" ~arity:1
        (function | a::[] -> __ocannl_body a | _ -> assert false) in
    fun a ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a]
        (fun () -> __ocannl_body a)
let beside_einmax1 =
  let open! TDSL.O in
    let __ocannl_body a =
      let einmax1 ?label:_ _ x =
        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
          (fun () -> NTDSL.O.relu x) in
      neg
        ?node_label:(Some
                       (Ir.Tnode.Label.concat
                          [Ir.Tnode.Label.of_list ["beside_einmax1"];
                          (a.Tensor.value).Ir.Tnode.label]))
        (TDSL.O.einmax1 ?label:None "i => i" a) in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"beside_einmax1" ~arity:1
        (function | a::[] -> __ocannl_body a | _ -> assert false) in
    fun a ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a]
        (fun () -> __ocannl_body a)
let beside_einsum =
  let open! TDSL.O in
    let __ocannl_body a =
      let einsum ?label:_ _ x _ =
        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
          (fun () -> NTDSL.O.relu x) in
      neg
        ?node_label:(Some
                       (Ir.Tnode.Label.concat
                          [Ir.Tnode.Label.of_list ["beside_einsum"];
                          (a.Tensor.value).Ir.Tnode.label]))
        (TDSL.O.einsum ?label:None "i; i => i" a a) in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"beside_einsum" ~arity:1
        (function | a::[] -> __ocannl_body a | _ -> assert false) in
    fun a ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a]
        (fun () -> __ocannl_body a)
let beside_outer_sum =
  let open! TDSL.O in
    let __ocannl_body a =
      let outer_sum ?label:_ _ x _ =
        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
          (fun () -> NTDSL.O.relu x) in
      neg
        ?node_label:(Some
                       (Ir.Tnode.Label.concat
                          [Ir.Tnode.Label.of_list ["beside_outer_sum"];
                          (a.Tensor.value).Ir.Tnode.label]))
        (TDSL.O.outer_sum ?label:None "i; i => i" a a) in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"beside_outer_sum" ~arity:1
        (function | a::[] -> __ocannl_body a | _ -> assert false) in
    fun a ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a]
        (fun () -> __ocannl_body a)
let beside_tropical =
  let open! TDSL.O in
    let __ocannl_body a =
      let tropical ?label:_ _ x _ =
        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
          (fun () -> NTDSL.O.relu x) in
      neg
        ?node_label:(Some
                       (Ir.Tnode.Label.concat
                          [Ir.Tnode.Label.of_list ["beside_tropical"];
                          (a.Tensor.value).Ir.Tnode.label]))
        (TDSL.O.tropical ?label:None "i; i => i" a a) in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"beside_tropical" ~arity:1
        (function | a::[] -> __ocannl_body a | _ -> assert false) in
    fun a ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a]
        (fun () -> __ocannl_body a)
let beside_concat =
  let open! TDSL.O in
    let __ocannl_body a =
      let concat ?label:_ spec xs =
        let open NTDSL.O in relu ?label:(Some ["concat"]) (concat spec xs) in
      TDSL.O.einsum1
        ?node_label:(Some
                       (Ir.Tnode.Label.concat
                          [Ir.Tnode.Label.of_list ["beside_concat"];
                          (a.Tensor.value).Ir.Tnode.label])) "i => 0"
        ((TDSL.O.concat ?label:None) "i; j => i^j" [|a;a|]) in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"beside_concat" ~arity:1
        (function | a::[] -> __ocannl_body a | _ -> assert false) in
    fun a ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a]
        (fun () -> __ocannl_body a)
let beside_stack_list =
  let open! TDSL.O in
    let __ocannl_body a =
      let stack ?label:_ axis xs =
        let open NTDSL.O in
          relu ?label:(Some ["stack"])
            (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
               (fun () -> stack axis xs)) in
      TDSL.O.einsum1
        ?node_label:(Some
                       (Ir.Tnode.Label.concat
                          [Ir.Tnode.Label.of_list ["beside_stack_list"];
                          (a.Tensor.value).Ir.Tnode.label])) "ji => i"
        ((TDSL.O.stack ?label:None) `Output [|a;a|]) in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"beside_stack_list" ~arity:1
        (function | a::[] -> __ocannl_body a | _ -> assert false) in
    fun a ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a]
        (fun () -> __ocannl_body a)
let beside_stack_array =
  let open! TDSL.O in
    let __ocannl_body a =
      let stack ?label:_ axis xs =
        let open NTDSL.O in
          relu ?label:(Some ["stack"])
            (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
               (fun () -> stack axis xs)) in
      TDSL.O.einsum1
        ?node_label:(Some
                       (Ir.Tnode.Label.concat
                          [Ir.Tnode.Label.of_list ["beside_stack_array"];
                          (a.Tensor.value).Ir.Tnode.label])) "j|i => i"
        ((TDSL.O.stack ?label:None) `Batch [|a;a|]) in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"beside_stack_array" ~arity:1
        (function | a::[] -> __ocannl_body a | _ -> assert false) in
    fun a ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a]
        (fun () -> __ocannl_body a)
let beside_stack_tuple =
  let open! TDSL.O in
    let __ocannl_body a =
      let stack ?label:_ axis xs =
        let open NTDSL.O in
          relu ?label:(Some ["stack"])
            (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
               (fun () -> stack axis xs)) in
      let y =
        (TDSL.O.stack ?label:(Some ["y"])) `Output
          [|((TDSL.O.stack ?label:None) `Input [|a;a|])|] in
      TDSL.O.einsum1
        ?node_label:(Some
                       (Ir.Tnode.Label.concat
                          [Ir.Tnode.Label.of_list ["beside_stack_tuple"];
                          (a.Tensor.value).Ir.Tnode.label])) "j->ki => i" y in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"beside_stack_tuple" ~arity:1
        (function | a::[] -> __ocannl_body a | _ -> assert false) in
    fun a ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a]
        (fun () -> __ocannl_body a)
let beside_parameter =
  let open! TDSL.O in
    fun ~einsum1 a ->
      Tensor.Scheme.For_ppx.at_site Stdlib.__POS__ (fun () -> ignore einsum1);
      neg
        ?node_label:(Some
                       (Ir.Tnode.Label.concat
                          [Ir.Tnode.Label.of_list ["beside_parameter"];
                          (a.Tensor.value).Ir.Tnode.label]))
        (TDSL.O.einsum1 ?label:None "i => i" a)
let beside_open =
  let open! TDSL.O in
    let __ocannl_body a =
      let open! struct let einsum1 ?label:_ _ x = NTDSL.O.relu x end in
        neg
          ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["beside_open"];
                            (a.Tensor.value).Ir.Tnode.label]))
          (TDSL.O.einsum1 ?label:None "i => i" a) in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"beside_open" ~arity:1
        (function | a::[] -> __ocannl_body a | _ -> assert false) in
    fun a ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a]
        (fun () -> __ocannl_body a)
let beside_before_unit =
  let open! TDSL.O in
    fun ~einsum1 a () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          (NTDSL.neg (TDSL.O.einsum1 ?label:None "i => i" a)))
           "w") () in
      w
let assign_beside =
  let open! NTDSL.O in
    fun ~einsum1 dst a ->
      let __comment_block =
        let __cd_rhs1 = NTDSL.O.einsum1 "i => i" a in
        Ir.Assignments.sequence
          (let __cd_fwd1 =
             if Tensor.is_fwd_root dst
             then Tensor.embed_forward_code dst
             else Ir.Assignments.empty_comp in
           let __cd_fwd2 =
             if Tensor.is_fwd_root __cd_rhs1
             then Tensor.embed_forward_code __cd_rhs1
             else Ir.Assignments.empty_comp in
           [__cd_fwd1;
           __cd_fwd2;
           Ir.Assignments.to_comp
             (Tensor.raw_accum ~initialize_neutral:false ~accum:Ir.Ops.Arg2
                ~t:dst ~lhs_is_grad:false
                ~shape_logic:(Shape.Transpose
                                (Shape.Pointwise_un,
                                  (__cd_rhs1.Tensor.shape)))
                ~rhs:(Ir.Assignments.Unop
                        {
                          op = Ir.Ops.Identity;
                          rhs =
                            (Tensor.buffer_of ~is_grad:false ~is_merge:false
                               __cd_rhs1)
                        }))]) in
      {
        __comment_block with
        Ir.Assignments.asgns =
          (Ir.Assignments.Block_comment
             ("assign_beside", (__comment_block.Ir.Assignments.asgns)))
      }
let assign_other_name =
  let open! NTDSL.O in
    fun ~power dst a ->
      let __comment_block =
        let __cd_rhs1 = power a (NTDSL.number 2.0) in
        Ir.Assignments.sequence
          (let __cd_fwd1 =
             if Tensor.is_fwd_root dst
             then Tensor.embed_forward_code dst
             else Ir.Assignments.empty_comp in
           let __cd_fwd2 =
             if Tensor.is_fwd_root __cd_rhs1
             then Tensor.embed_forward_code __cd_rhs1
             else Ir.Assignments.empty_comp in
           [__cd_fwd1;
           __cd_fwd2;
           Ir.Assignments.to_comp
             (Tensor.raw_accum ~initialize_neutral:false ~accum:Ir.Ops.Arg2
                ~t:dst ~lhs_is_grad:false
                ~shape_logic:(Shape.Transpose
                                (Shape.Pointwise_un,
                                  (__cd_rhs1.Tensor.shape)))
                ~rhs:(Ir.Assignments.Unop
                        {
                          op = Ir.Ops.Identity;
                          rhs =
                            (Tensor.buffer_of ~is_grad:false ~is_merge:false
                               __cd_rhs1)
                        }))]) in
      {
        __comment_block with
        Ir.Assignments.asgns =
          (Ir.Assignments.Block_comment
             ("assign_other_name", (__comment_block.Ir.Assignments.asgns)))
      }
let assign_operand =
  let open! NTDSL.O in
    fun ~times:( *. ) dst a ->
      let __comment_block =
        let __cd_rhs1 = a *. a in
        Ir.Assignments.sequence
          (let __cd_fwd1 =
             if Tensor.is_fwd_root dst
             then Tensor.embed_forward_code dst
             else Ir.Assignments.empty_comp in
           let __cd_fwd2 =
             if Tensor.is_fwd_root __cd_rhs1
             then Tensor.embed_forward_code __cd_rhs1
             else Ir.Assignments.empty_comp in
           [__cd_fwd1;
           __cd_fwd2;
           Ir.Assignments.to_comp
             (Tensor.raw_accum ~initialize_neutral:false ~accum:Ir.Ops.Arg2
                ~t:dst ~lhs_is_grad:false
                ~shape_logic:(Shape.Transpose
                                (Shape.Pointwise_un,
                                  (__cd_rhs1.Tensor.shape)))
                ~rhs:(Ir.Assignments.Unop
                        {
                          op = Ir.Ops.Neg;
                          rhs =
                            (Tensor.buffer_of ~is_grad:false ~is_merge:false
                               __cd_rhs1)
                        }))]) in
      {
        __comment_block with
        Ir.Assignments.asgns =
          (Ir.Assignments.Block_comment
             ("assign_operand", (__comment_block.Ir.Assignments.asgns)))
      }
let assign_under_ntdsl =
  let open! NTDSL.O in
    fun ~pow:( **. ) dst a ->
      let __comment_block =
        let open! NTDSL.O in
          let __cd_rhs1 = NTDSL.O.( **. ) a 2.0 in
          Ir.Assignments.sequence
            (let __cd_fwd1 =
               if Tensor.is_fwd_root dst
               then Tensor.embed_forward_code dst
               else Ir.Assignments.empty_comp in
             let __cd_fwd2 =
               if Tensor.is_fwd_root __cd_rhs1
               then Tensor.embed_forward_code __cd_rhs1
               else Ir.Assignments.empty_comp in
             [__cd_fwd1;
             __cd_fwd2;
             Ir.Assignments.to_comp
               (Tensor.raw_accum ~initialize_neutral:false ~accum:Ir.Ops.Arg2
                  ~t:dst ~lhs_is_grad:false
                  ~shape_logic:(Shape.Transpose
                                  (Shape.Pointwise_un,
                                    (__cd_rhs1.Tensor.shape)))
                  ~rhs:(Ir.Assignments.Unop
                          {
                            op = Ir.Ops.Identity;
                            rhs =
                              (Tensor.buffer_of ~is_grad:false
                                 ~is_merge:false __cd_rhs1)
                          }))]) in
      {
        __comment_block with
        Ir.Assignments.asgns =
          (Ir.Assignments.Block_comment
             ("assign_under_ntdsl", (__comment_block.Ir.Assignments.asgns)))
      }
let under_ntdsl =
  let open! TDSL.O in
    let __ocannl_body a =
      let open! NTDSL.O in
        NTDSL.O.einsum1
          ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["under_ntdsl"];
                            (a.Tensor.value).Ir.Tnode.label])) "i => i" a in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"under_ntdsl" ~arity:1
        (function | a::[] -> __ocannl_body a | _ -> assert false) in
    fun a ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a]
        (fun () -> __ocannl_body a)
let under_tdsl =
  let open! TDSL.O in
    let __ocannl_body a =
      let open NTDSL.O in
        let open! TDSL.O in
          TDSL.O.einsum1
            ?node_label:(Some
                           (Ir.Tnode.Label.concat
                              [Ir.Tnode.Label.of_list ["under_tdsl"];
                              (a.Tensor.value).Ir.Tnode.label])) "i => i" a in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"under_tdsl" ~arity:1
        (function | a::[] -> __ocannl_body a | _ -> assert false) in
    fun a ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a]
        (fun () -> __ocannl_body a)
let stack_under_ntdsl =
  let open! TDSL.O in
    let __ocannl_body a =
      let open! NTDSL.O in
        (NTDSL.O.stack
           ?node_label:(Some
                          (Ir.Tnode.Label.concat
                             [Ir.Tnode.Label.of_list ["stack_under_ntdsl"];
                             (a.Tensor.value).Ir.Tnode.label]))) `Output
          [|a;a|] in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"stack_under_ntdsl" ~arity:1
        (function | a::[] -> __ocannl_body a | _ -> assert false) in
    fun a ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [a]
        (fun () -> __ocannl_body a)
let power_under_ntdsl =
  let open! TDSL.O in
    let __ocannl_body x =
      ( *.
        ) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["power_under_ntdsl"];
                            (x.Tensor.value).Ir.Tnode.label]))
        x (let open! NTDSL.O in NTDSL.O.( **. ) ?label:None x 2.0) in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"power_under_ntdsl" ~arity:1
        (function | x::[] -> __ocannl_body x | _ -> assert false) in
    fun x ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
        (fun () -> __ocannl_body x)
let power_or_relu_under_ntdsl =
  let open! TDSL.O in
    let __ocannl_body x =
      ( *.
        ) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list
                               ["power_or_relu_under_ntdsl"];
                            (x.Tensor.value).Ir.Tnode.label]))
        x
        (let open! NTDSL.O in
           if true
           then NTDSL.O.( **. ) ?label:None x (Stdlib.Float.of_int 2)
           else relu ?label:None x) in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"power_or_relu_under_ntdsl"
        ~arity:1 (function | x::[] -> __ocannl_body x | _ -> assert false) in
    fun x ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
        (fun () -> __ocannl_body x)
let power_or_relu =
  let open! TDSL.O in
    let __ocannl_body x =
      ( *.
        ) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["power_or_relu"];
                            (x.Tensor.value).Ir.Tnode.label]))
        x
        (if true
         then TDSL.O.( **. ) ?label:None x (Stdlib.Float.of_int 2)
         else relu ?label:None x) in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"power_or_relu" ~arity:1
        (function | x::[] -> __ocannl_body x | _ -> assert false) in
    fun x ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
        (fun () -> __ocannl_body x)
let power_under_tdsl =
  let open! TDSL.O in
    let __ocannl_body x =
      ( *.
        ) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["power_under_tdsl"];
                            (x.Tensor.value).Ir.Tnode.label]))
        x
        (let open NTDSL.O in
           let open! TDSL.O in TDSL.O.( **. ) ?label:None x 2.0) in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"power_under_tdsl" ~arity:1
        (function | x::[] -> __ocannl_body x | _ -> assert false) in
    fun x ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
        (fun () -> __ocannl_body x)
let power_initializer_under_ntdsl =
  let open! TDSL.O in
    fun a () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          (let open! Ocannl.Nn_blocks.DSL_modules.NTDSL.O in
                             NTDSL.pointpow 2.0 a)) "w") () in
      w
module type Exponent  = sig val p : float end
let power_dsl_rebound =
  let open! TDSL.O in
    let __ocannl_body x =
      ( *.
        ) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["power_dsl_rebound"];
                            (x.Tensor.value).Ir.Tnode.label]))
        x
        (let module Ocannl_opened_dsl = NTDSL in
           let open! NTDSL.O in
             let module NTDSL = TDSL in
               Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                 (fun () -> ignore NTDSL.O.relu);
               Ocannl_opened_dsl.O.( **. ) ?label:None x 2.0) in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"power_dsl_rebound" ~arity:1
        (function | x::[] -> __ocannl_body x | _ -> assert false) in
    fun x ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
        (fun () -> __ocannl_body x)
let power_alias_rebound =
  let open! TDSL.O in
    let __ocannl_body x =
      ( *.
        ) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["power_alias_rebound"];
                            (x.Tensor.value).Ir.Tnode.label]))
        x
        (let module Ocannl_opened_dsl_ = NTDSL in
           let open! NTDSL.O in
             let module Ocannl_opened_dsl = TDSL in
               Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                 (fun () -> ignore Ocannl_opened_dsl.O.relu);
               Ocannl_opened_dsl_.O.( **. ) ?label:None x 2.0) in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"power_alias_rebound" ~arity:1
        (function | x::[] -> __ocannl_body x | _ -> assert false) in
    fun x ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
        (fun () -> __ocannl_body x)
module Path_with_inner_dsl =
  struct
    module Ocannl_opened_dsl =
      struct module NTDSL = struct include NTDSL
                                   module NTDSL = TDSL end end
    let power =
      let open! TDSL.O in
        let __ocannl_body x =
          ( *.
            ) ?node_label:(Some
                             (Ir.Tnode.Label.concat
                                [Ir.Tnode.Label.of_list ["power"];
                                (x.Tensor.value).Ir.Tnode.label]))
            x
            (let module Ocannl_opened_dsl_ = Ocannl_opened_dsl.NTDSL in
               let open! Ocannl_opened_dsl.NTDSL.O in
                 let module E = struct let p = 2.0 end in
                   (+) ?label:None x
                     (Ocannl_opened_dsl_.O.( **. ) ?label:None x E.p)) in
        let __ocannl_scheme =
          Tensor.Scheme.For_ppx.deferred ~name:"power" ~arity:1
            (function | x::[] -> __ocannl_body x | _ -> assert false) in
        fun x ->
          Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
            (fun () -> __ocannl_body x)
  end
module Path_without_inner_dsl =
  struct
    module Ocannl_opened_dsl = struct module NTDSL = NTDSL end
    let power =
      let open! TDSL.O in
        let __ocannl_body x =
          ( *.
            ) ?node_label:(Some
                             (Ir.Tnode.Label.concat
                                [Ir.Tnode.Label.of_list ["power"];
                                (x.Tensor.value).Ir.Tnode.label]))
            x
            (let module Ocannl_opened_dsl_ = Ocannl_opened_dsl.NTDSL in
               let open! Ocannl_opened_dsl.NTDSL.O in
                 let module E = struct let p = 2.0 end in
                   (+) ?label:None x
                     (Ocannl_opened_dsl_.O.( **. ) ?label:None x E.p)) in
        let __ocannl_scheme =
          Tensor.Scheme.For_ppx.deferred ~name:"power" ~arity:1
            (function | x::[] -> __ocannl_body x | _ -> assert false) in
        fun x ->
          Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
            (fun () -> __ocannl_body x)
  end
module Has_alias_name = struct module Ocannl_opened_dsl = TDSL end
let power_alias_in_signature =
  let open! TDSL.O in
    let __ocannl_body x =
      ( *.
        ) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list
                               ["power_alias_in_signature"];
                            (x.Tensor.value).Ir.Tnode.label]))
        x
        (let module Ocannl_opened_dsl_ = NTDSL in
           let open! NTDSL.O in
             if true
             then
               let open! (Has_alias_name :
                           sig module Ocannl_opened_dsl : module type of TDSL
                           end) in
                 Ocannl_opened_dsl_.O.( **. ) ?label:None x 2.0
             else Ocannl_opened_dsl_.O.( **. ) ?label:None x 2.0) in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"power_alias_in_signature"
        ~arity:1 (function | x::[] -> __ocannl_body x | _ -> assert false) in
    fun x ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
        (fun () -> __ocannl_body x)
let power_dsl_replaced =
  let open! TDSL.O in
    let __ocannl_body x =
      ( *.
        ) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["power_dsl_replaced"];
                            (x.Tensor.value).Ir.Tnode.label]))
        x
        (let module Ocannl_opened_dsl = NTDSL in
           let open! NTDSL.O in
             let module NTDSL = struct let p = 2.0 end in
               Ocannl_opened_dsl.O.( **. ) ?label:None (relu ?label:None x)
                 NTDSL.p) in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"power_dsl_replaced" ~arity:1
        (function | x::[] -> __ocannl_body x | _ -> assert false) in
    fun x ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
        (fun () -> __ocannl_body x)
let power_dsl_unpacked =
  let open! TDSL.O in
    fun ~exponent x ->
      ( *.
        ) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["power_dsl_unpacked"];
                            (x.Tensor.value).Ir.Tnode.label]))
        x
        (let module Ocannl_opened_dsl = NTDSL in
           let open! NTDSL.O in
             match exponent with
             | ((module NTDSL)  : (module Exponent)) ->
                 Ocannl_opened_dsl.O.( **. ) ?label:None x NTDSL.p)
let einsum_dsl_rebound =
  let open! TDSL.O in
    let __ocannl_body x =
      ( *.
        ) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["einsum_dsl_rebound"];
                            (x.Tensor.value).Ir.Tnode.label]))
        x
        (let module Ocannl_opened_dsl = NTDSL in
           let open! NTDSL.O in
             let open! struct module NTDSL = TDSL end in
               Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                 (fun () -> ignore NTDSL.O.relu);
               Ocannl_opened_dsl.O.einsum1 ?label:None "i => i" x) in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"einsum_dsl_rebound" ~arity:1
        (function | x::[] -> __ocannl_body x | _ -> assert false) in
    fun x ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
        (fun () -> __ocannl_body x)
let power_initializer_nested_open =
  let open! TDSL.O in
    fun a () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          (let module Ocannl_opened_dsl = NTDSL in
                             let open! NTDSL.O in
                               let open! Own_power in NTDSL.pointpow 2.0 a))
           "w") () in
      w
let cd_power = let open! NTDSL.O in fun a -> NTDSL.O.( **. ) a 2.0
let cd_power_under_tdsl =
  let open! NTDSL.O in fun a -> let open! TDSL.O in TDSL.O.( **. ) a 2.0
let cd_integer_power_under_tdsl =
  let open! NTDSL.O in
    fun a -> let open! TDSL.O in TDSL.O.( **. ) a (Stdlib.Float.of_int 2)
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
                    ~name:"%op function at ./test_operand_own_names.ml:402"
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
                    ~name:"%op function at ./test_operand_own_names.ml:406"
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
                    ~name:"%op function at ./test_operand_own_names.ml:412"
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
                    ~name:"%op function at ./test_operand_own_names.ml:417"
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
                    ~name:"%op function at ./test_operand_own_names.ml:421"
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
                    ~name:"%op function at ./test_operand_own_names.ml:426"
                    ~arity:1
                    (function | a::[] -> __ocannl_body a | _ -> assert false) in
                fun a ->
                  Tensor.Scheme.For_ppx.apply __ocannl_scheme [a]
                    (fun () -> __ocannl_body a)
            and ext_beside_einsum1 =
              let open! TDSL.O in
                let __ocannl_body a =
                  let einsum1 ?label:_ _ x =
                    Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                      (fun () -> NTDSL.O.relu x) in
                  Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                    (fun () ->
                       TDSL.neg (TDSL.O.einsum1 ?label:None "i => i" a)) in
                let __ocannl_scheme =
                  Tensor.Scheme.For_ppx.deferred
                    ~name:"%op function at ./test_operand_own_names.ml:430"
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
                    ~name:"%op function at ./test_operand_own_names.ml:435"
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
                        and ext_7 = ext_beside_einsum1
                        and ext_8 = ext_escaped
                      end
                  end
                include TDSL.O
                let ext_other_power ?label ?node_label a =
                  Ocannl_ext_callees.ext_0 a ?label ?node_label ()
                and ext_power ?label ?node_label a =
                  Ocannl_ext_callees.ext_1 a ?label ?node_label ()
                and ext_parameter ?label ?node_label ~pow:( **. ) a =
                  Ocannl_ext_callees.ext_2 ~pow:( **. ) a ?label ?node_label
                    ()
                and ext_right_hand_side ?label ?node_label a =
                  Ocannl_ext_callees.ext_3 a ?label ?node_label ()
                and ext_embedding ?label ?node_label a =
                  Ocannl_ext_callees.ext_4 a ?label ?node_label ()
                and ext_pipeline ?label ?node_label a =
                  Ocannl_ext_callees.ext_5 a ?label ?node_label ()
                and ext_einsum ?label ?node_label a =
                  Ocannl_ext_callees.ext_6 a ?label ?node_label ()
                and ext_beside_einsum1 ?label ?node_label a =
                  Ocannl_ext_callees.ext_7 a ?label ?node_label ()
                and ext_escaped ?label ?node_label a =
                  Ocannl_ext_callees.ext_8 a ?label ?node_label ()
              end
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
        and ext_beside_einsum1 =
          let open! NTDSL.O in
            fun a ->
              let einsum1 ?label:_ _ x =
                Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                  (fun () -> NTDSL.O.relu x) in
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () -> NTDSL.neg (NTDSL.O.einsum1 ?label:None "i => i" a))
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
                    and ext_7 = ext_beside_einsum1
                    and ext_8 = ext_escaped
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
            and ext_beside_einsum1 ?label ?node_label a =
              Ocannl_ext_callees.ext_7 a ?label ?node_label ()
            and ext_escaped ?label ?node_label a =
              Ocannl_ext_callees.ext_8 a ?label ?node_label ()
          end
      end
    module TDSL = Ocannl_extended_tdsl
  end
module Extended_result =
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
                let own_sum =
                  let open! TDSL.O in
                    let __ocannl_body x =
                      Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                        (fun () -> TDSL.add x x) in
                    let __ocannl_scheme =
                      Tensor.Scheme.For_ppx.deferred
                        ~name:"%op function at ./test_operand_own_names.ml:443"
                        ~arity:1
                        (function
                         | x::[] -> __ocannl_body x
                         | _ -> assert false) in
                    fun x ->
                      Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
                        (fun () -> __ocannl_body x)
                and power =
                  let open! TDSL.O in
                    let __ocannl_body x =
                      let open! NTDSL.O in
                        if true
                        then
                          Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                            (fun () -> NTDSL.pointpow 2.0 x)
                        else
                          Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                            (fun () -> NTDSL.relu x) in
                    let __ocannl_scheme =
                      Tensor.Scheme.For_ppx.deferred
                        ~name:"%op function at ./test_operand_own_names.ml:444"
                        ~arity:1
                        (function
                         | x::[] -> __ocannl_body x
                         | _ -> assert false) in
                    fun x ->
                      Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
                        (fun () -> __ocannl_body x)
                and sum =
                  let open! TDSL.O in
                    let __ocannl_body x =
                      let open! NTDSL.O in
                        if true
                        then
                          Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                            (fun () -> NTDSL.add x x)
                        else
                          Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                            (fun () -> NTDSL.relu x) in
                    let __ocannl_scheme =
                      Tensor.Scheme.For_ppx.deferred
                        ~name:"%op function at ./test_operand_own_names.ml:445"
                        ~arity:1
                        (function
                         | x::[] -> __ocannl_body x
                         | _ -> assert false) in
                    fun x ->
                      Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
                        (fun () -> __ocannl_body x)
                and tupled_sum =
                  let open! TDSL.O in
                    let __ocannl_body x =
                      let open! NTDSL.O in
                        if true
                        then
                          Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                            (fun () -> NTDSL.add x x)
                        else
                          Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                            (fun () -> NTDSL.relu x) in
                    let __ocannl_scheme =
                      Tensor.Scheme.For_ppx.deferred
                        ~name:"%op function at ./test_operand_own_names.ml:446"
                        ~arity:1
                        (function
                         | x::[] -> __ocannl_body x
                         | _ -> assert false) in
                    fun x ->
                      Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
                        (fun () -> __ocannl_body x)
                and sum_under_tdsl =
                  let open! TDSL.O in
                    let __ocannl_body x =
                      let open NTDSL.O in
                        let open! TDSL.O in
                          if true
                          then
                            Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                              (fun () -> TDSL.add x x)
                          else
                            Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                              (fun () -> TDSL.relu x) in
                    let __ocannl_scheme =
                      Tensor.Scheme.For_ppx.deferred
                        ~name:"%op function at ./test_operand_own_names.ml:447"
                        ~arity:1
                        (function
                         | x::[] -> __ocannl_body x
                         | _ -> assert false) in
                    fun x ->
                      Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
                        (fun () -> __ocannl_body x)
                and sum_around_tdsl =
                  let open! TDSL.O in
                    let __ocannl_body x =
                      let open TDSL.O in
                        let open! NTDSL.O in
                          if true
                          then
                            Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                              (fun () -> NTDSL.add x x)
                          else
                            Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                              (fun () -> NTDSL.relu x) in
                    let __ocannl_scheme =
                      Tensor.Scheme.For_ppx.deferred
                        ~name:"%op function at ./test_operand_own_names.ml:448"
                        ~arity:1
                        (function
                         | x::[] -> __ocannl_body x
                         | _ -> assert false) in
                    fun x ->
                      Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
                        (fun () -> __ocannl_body x)
                and sum_dsl_rebound =
                  let open! TDSL.O in
                    let __ocannl_body x =
                      let module Ocannl_opened_dsl = NTDSL in
                        let open! NTDSL.O in
                          let open! struct module NTDSL = TDSL end in
                            Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                              (fun () -> ignore NTDSL.O.relu);
                            if true
                            then
                              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                                (fun () -> Ocannl_opened_dsl.add x x)
                            else
                              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                                (fun () -> Ocannl_opened_dsl.relu x) in
                    let __ocannl_scheme =
                      Tensor.Scheme.For_ppx.deferred
                        ~name:"%op function at ./test_operand_own_names.ml:450"
                        ~arity:1
                        (function
                         | x::[] -> __ocannl_body x
                         | _ -> assert false) in
                    fun x ->
                      Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
                        (fun () -> __ocannl_body x)
                module O =
                  struct
                    open
                      struct
                        module Ocannl_ext_callees =
                          struct
                            let ext_0 = own_sum
                            and ext_1 = power
                            and ext_2 = sum
                            and ext_3 = tupled_sum
                            and ext_4 = sum_under_tdsl
                            and ext_5 = sum_around_tdsl
                            and ext_6 = sum_dsl_rebound
                          end
                      end
                    include TDSL.O
                    let own_sum ?label ?node_label x =
                      Ocannl_ext_callees.ext_0 x ?label ?node_label ()
                    and power ?label ?node_label x =
                      Ocannl_ext_callees.ext_1 x ?label ?node_label ()
                    and sum ?label ?node_label x =
                      Ocannl_ext_callees.ext_2 x ?label ?node_label ()
                    and tupled_sum ?label ?node_label x =
                      Ocannl_ext_callees.ext_3 x ?label ?node_label ()
                    and sum_under_tdsl ?label ?node_label x =
                      Ocannl_ext_callees.ext_4 x ?label ?node_label ()
                    and sum_around_tdsl ?label ?node_label x =
                      Ocannl_ext_callees.ext_5 x ?label ?node_label ()
                    and sum_dsl_rebound ?label ?node_label x =
                      Ocannl_ext_callees.ext_6 x ?label ?node_label ()
                  end
              end
          end
        module NTDSL =
          struct
            include NTDSL
            let own_sum =
              let open! NTDSL.O in
                fun x ->
                  Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                    (fun () -> NTDSL.add x x)
            and power =
              let open! NTDSL.O in
                fun x ->
                  let open! NTDSL.O in
                    if true
                    then
                      Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                        (fun () -> NTDSL.pointpow 2.0 x)
                    else
                      Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                        (fun () -> NTDSL.relu x)
            and sum =
              let open! NTDSL.O in
                fun x ->
                  let open! NTDSL.O in
                    if true
                    then
                      Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                        (fun () -> NTDSL.add x x)
                    else
                      Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                        (fun () -> NTDSL.relu x)
            and tupled_sum =
              let open! NTDSL.O in
                fun x ->
                  let open! NTDSL.O in
                    if true
                    then
                      Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                        (fun () -> NTDSL.add x x)
                    else
                      Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                        (fun () -> NTDSL.relu x)
            and sum_under_tdsl =
              let open! NTDSL.O in
                fun x ->
                  let open NTDSL.O in
                    let open! TDSL.O in
                      if true
                      then
                        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                          (fun () -> TDSL.add x x)
                      else
                        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                          (fun () -> TDSL.relu x)
            and sum_around_tdsl =
              let open! NTDSL.O in
                fun x ->
                  let open TDSL.O in
                    let open! NTDSL.O in
                      if true
                      then
                        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                          (fun () -> NTDSL.add x x)
                      else
                        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                          (fun () -> NTDSL.relu x)
            and sum_dsl_rebound =
              let open! NTDSL.O in
                fun x ->
                  let module Ocannl_opened_dsl = NTDSL in
                    let open! NTDSL.O in
                      let open! struct module NTDSL = TDSL end in
                        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                          (fun () -> ignore NTDSL.O.relu);
                        if true
                        then
                          Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                            (fun () -> Ocannl_opened_dsl.add x x)
                        else
                          Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                            (fun () -> Ocannl_opened_dsl.relu x)
            module O =
              struct
                open
                  struct
                    module Ocannl_ext_callees =
                      struct
                        let ext_0 = own_sum
                        and ext_1 = power
                        and ext_2 = sum
                        and ext_3 = tupled_sum
                        and ext_4 = sum_under_tdsl
                        and ext_5 = sum_around_tdsl
                        and ext_6 = sum_dsl_rebound
                      end
                  end
                include NTDSL.O
                let own_sum ?label ?node_label x =
                  Ocannl_ext_callees.ext_0 x ?label ?node_label ()
                and power ?label ?node_label x =
                  Ocannl_ext_callees.ext_1 x ?label ?node_label ()
                and sum ?label ?node_label x =
                  Ocannl_ext_callees.ext_2 x ?label ?node_label ()
                and tupled_sum ?label ?node_label x =
                  Ocannl_ext_callees.ext_3 x ?label ?node_label ()
                and sum_under_tdsl ?label ?node_label x =
                  Ocannl_ext_callees.ext_4 x ?label ?node_label ()
                and sum_around_tdsl ?label ?node_label x =
                  Ocannl_ext_callees.ext_5 x ?label ?node_label ()
                and sum_dsl_rebound ?label ?node_label x =
                  Ocannl_ext_callees.ext_6 x ?label ?node_label ()
              end
          end
        module TDSL = Ocannl_extended_tdsl
      end
    module Chained =
      struct
        open DSL_modules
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
                    let sum =
                      let open! TDSL.O in
                        let __ocannl_body x =
                          let open! NTDSL.O in
                            if true
                            then
                              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                                (fun () -> NTDSL.own_sum x)
                            else
                              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                                (fun () -> NTDSL.relu x) in
                        let __ocannl_scheme =
                          Tensor.Scheme.For_ppx.deferred
                            ~name:"%op function at ./test_operand_own_names.ml:462"
                            ~arity:1
                            (function
                             | x::[] -> __ocannl_body x
                             | _ -> assert false) in
                        fun x ->
                          Tensor.Scheme.For_ppx.apply __ocannl_scheme 
                            [x] (fun () -> __ocannl_body x)
                    module O =
                      struct
                        open
                          struct
                            module Ocannl_ext_callees =
                              struct let ext_0 = sum end
                          end
                        include TDSL.O
                        let sum ?label ?node_label x =
                          Ocannl_ext_callees.ext_0 x ?label ?node_label ()
                      end
                  end
              end
            module NTDSL =
              struct
                include NTDSL
                let sum =
                  let open! NTDSL.O in
                    fun x ->
                      let open! NTDSL.O in
                        if true
                        then
                          Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                            (fun () -> NTDSL.own_sum x)
                        else
                          Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                            (fun () -> NTDSL.relu x)
                module O =
                  struct
                    open
                      struct
                        module Ocannl_ext_callees =
                          struct let ext_0 = sum end
                      end
                    include NTDSL.O
                    let sum ?label ?node_label x =
                      Ocannl_ext_callees.ext_0 x ?label ?node_label ()
                  end
              end
            module TDSL = Ocannl_extended_tdsl
          end
      end
    module Override =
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
                    let sub =
                      let open! TDSL.O in
                        let __ocannl_body a b =
                          let open! TDSL.O in
                            Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                              (fun () -> TDSL.sub b a) in
                        let __ocannl_scheme =
                          Tensor.Scheme.For_ppx.deferred
                            ~name:"%op function at ./test_operand_own_names.ml:469"
                            ~arity:2
                            (function
                             | a::b::[] -> __ocannl_body a b
                             | _ -> assert false) in
                        fun a b ->
                          Tensor.Scheme.For_ppx.apply __ocannl_scheme 
                            [a; b] (fun () -> __ocannl_body a b)
                    module O =
                      struct
                        open
                          struct
                            module Ocannl_ext_callees =
                              struct let ext_0 = sub end
                          end
                        include TDSL.O
                        let sub ?label ?node_label a b =
                          Ocannl_ext_callees.ext_0 a b ?label ?node_label ()
                      end
                  end
              end
            module NTDSL =
              struct
                include NTDSL
                let sub =
                  let open! NTDSL.O in
                    fun a b ->
                      let open! TDSL.O in
                        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                          (fun () -> TDSL.sub b a)
                module O =
                  struct
                    open
                      struct
                        module Ocannl_ext_callees =
                          struct let ext_0 = sub end
                      end
                    include NTDSL.O
                    let sub ?label ?node_label a b =
                      Ocannl_ext_callees.ext_0 a b ?label ?node_label ()
                  end
              end
            module TDSL = Ocannl_extended_tdsl
          end
      end
    module Sibling =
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
                    let add =
                      let open! TDSL.O in
                        let __ocannl_body a b =
                          Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                            (fun () -> TDSL.sub a b) in
                        let __ocannl_scheme =
                          Tensor.Scheme.For_ppx.deferred
                            ~name:"%op function at ./test_operand_own_names.ml:476"
                            ~arity:2
                            (function
                             | a::b::[] -> __ocannl_body a b
                             | _ -> assert false) in
                        fun a b ->
                          Tensor.Scheme.For_ppx.apply __ocannl_scheme 
                            [a; b] (fun () -> __ocannl_body a b)
                    and twice =
                      let open! TDSL.O in
                        let __ocannl_body x =
                          let open! TDSL.O in
                            Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                              (fun () -> TDSL.add x x) in
                        let __ocannl_scheme =
                          Tensor.Scheme.For_ppx.deferred
                            ~name:"%op function at ./test_operand_own_names.ml:478"
                            ~arity:1
                            (function
                             | x::[] -> __ocannl_body x
                             | _ -> assert false) in
                        fun x ->
                          Tensor.Scheme.For_ppx.apply __ocannl_scheme 
                            [x] (fun () -> __ocannl_body x)
                    module O =
                      struct
                        open
                          struct
                            module Ocannl_ext_callees =
                              struct let ext_0 = add
                                     and ext_1 = twice end
                          end
                        include TDSL.O
                        let add ?label ?node_label a b =
                          Ocannl_ext_callees.ext_0 a b ?label ?node_label ()
                        and twice ?label ?node_label x =
                          Ocannl_ext_callees.ext_1 x ?label ?node_label ()
                      end
                  end
              end
            module NTDSL =
              struct
                include NTDSL
                let add =
                  let open! NTDSL.O in
                    fun a b ->
                      Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                        (fun () -> NTDSL.sub a b)
                and twice =
                  let open! NTDSL.O in
                    fun x ->
                      let open! TDSL.O in
                        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                          (fun () -> TDSL.add x x)
                module O =
                  struct
                    open
                      struct
                        module Ocannl_ext_callees =
                          struct let ext_0 = add
                                 and ext_1 = twice end
                      end
                    include NTDSL.O
                    let add ?label ?node_label a b =
                      Ocannl_ext_callees.ext_0 a b ?label ?node_label ()
                    and twice ?label ?node_label x =
                      Ocannl_ext_callees.ext_1 x ?label ?node_label ()
                  end
              end
            module TDSL = Ocannl_extended_tdsl
          end
      end
    module Other_arity =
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
                    let add =
                      let open! TDSL.O in
                        let __ocannl_body x =
                          let open! TDSL.O in
                            Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                              (fun () -> TDSL.add x x) in
                        let __ocannl_scheme =
                          Tensor.Scheme.For_ppx.deferred
                            ~name:"%op function at ./test_operand_own_names.ml:485"
                            ~arity:1
                            (function
                             | x::[] -> __ocannl_body x
                             | _ -> assert false) in
                        fun x ->
                          Tensor.Scheme.For_ppx.apply __ocannl_scheme 
                            [x] (fun () -> __ocannl_body x)
                    module O =
                      struct
                        open
                          struct
                            module Ocannl_ext_callees =
                              struct let ext_0 = add end
                          end
                        include TDSL.O
                        let add ?label ?node_label x =
                          Ocannl_ext_callees.ext_0 x ?label ?node_label ()
                      end
                  end
              end
            module NTDSL =
              struct
                include NTDSL
                let add =
                  let open! NTDSL.O in
                    fun x ->
                      let open! TDSL.O in
                        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                          (fun () -> TDSL.add x x)
                module O =
                  struct
                    open
                      struct
                        module Ocannl_ext_callees =
                          struct let ext_0 = add end
                      end
                    include NTDSL.O
                    let add ?label ?node_label x =
                      Ocannl_ext_callees.ext_0 x ?label ?node_label ()
                  end
              end
            module TDSL = Ocannl_extended_tdsl
          end
      end
  end
let () =
  let source =
    Tensor.term_init [|2.;(-4.);8.;(-16.)|] ~grad_spec:Prohibit_grad () in
  let ctx =
    Train.forward_once ~requests:[((source.Tensor.value), Materialize)]
      (Context.cpu ()) (TDSL.O.neg source) in
  let zero = NTDSL.number 0.0 in
  let relu = [|2.;0.;8.;0.|]
  and neg_relu = [|(-2.);0.;(-8.);0.|] in
  let minus_two = [|0.;(-6.);6.;(-18.)|]
  and doubled = [|4.;(-8.);16.;(-32.)|] in
  let negated = [|(-2.);4.;(-8.);16.|]
  and neg_doubled = [|(-4.);8.;(-16.);32.|] in
  let relu_einsum1 ?label:_ _ x = NTDSL.O.relu x in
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
    ("a local einsum1", (named_form source zero), negated);
    ("a parameter einsum1",
      (named_form_parameter ~einsum1:(fun _ x -> NTDSL.O.neg x) source zero),
      negated);
    ("a pipeline into a local einsum1", (piped_named_form source zero),
      negated);
    ("a local concat", (named_concat source), negated);
    ("a pipeline into a local concat", (piped_named_concat source), negated);
    ("**. under NTDSL.O, beside a parameter **.",
      (power_under_dsl_open ~pow:(fun x _ -> NTDSL.O.neg x) source),
      [|2.;20.;56.;272.|]);
    ("**. under NTDSL.O, beside a local **. of an initializer",
      (power_initializer_under_dsl_open source ()), [|4.;16.;64.;256.|]);
    ("einsum1 under NTDSL.O, beside a parameter einsum1",
      (named_form_under_dsl_open
         ~einsum1:(fun _ x -> let open NTDSL.O in x + x) ~k:1 source),
      [|6.;(-12.);24.;(-48.)|]);
    ("neg under an open in an initializer, beside a parameter neg",
      (result_under_open_inside
         ~neg:(fun ?label:_ x -> let open NTDSL.O in x + x) source ()),
      [|2.;(-4.);8.;(-16.)|]);
    ("neg in an arm under an open in an initializer",
      (arm_under_open_inside
         ~neg:(fun ?label:_ x -> let open NTDSL.O in x + x) ~k:0 source ()),
      [|2.;(-4.);8.;(-16.)|]);
    ("neg in an arm of an initializer under an open",
      (arm_under_open_around
         ~neg:(fun ?label:_ x -> let open NTDSL.O in x + x) ~k:0 source ()),
      [|2.;(-4.);8.;(-16.)|]);
    ("stretch under an open in an operand of an initializer",
      (operand_under_open_inside
         ~stretch:(fun x -> let open NTDSL.O in x + x) source ()),
      [|2.;(-4.);8.;(-16.)|]);
    ("stretch in an initializer under an open, beside a local stretch",
      (operand_under_open_around source ()), [|(-4.);8.;(-16.);32.|]);
    ("let, then an open", (let_then_open source), neg_relu);
    ("++ beside a local einsum1", (beside_einsum1 source), negated);
    ("@^^ beside a local einmax1", (beside_einmax1 source), negated);
    ("+* beside a local einsum", (beside_einsum source), neg_square);
    ("+++ beside a local outer_sum", (beside_outer_sum source), neg_doubled);
    ("@^+ beside a local tropical", (beside_tropical source), neg_doubled);
    ("++^ beside a local concat", (beside_concat source), [|(-20.)|]);
    ("[a; a] beside a local stack", (beside_stack_list source), doubled);
    ("[|a; a|] beside a local stack", (beside_stack_array source), doubled);
    ("(a, a) beside a local stack", (beside_stack_tuple source), doubled);
    ("++ beside a parameter einsum1",
      (beside_parameter ~einsum1:relu_einsum1 source), negated);
    ("++ beside an einsum1 from an open", (beside_open source), negated);
    ("++ in an initializer, beside a parameter einsum1",
      (beside_before_unit ~einsum1:relu_einsum1 source ()), negated);
    ("**. under an open, in an initializer",
      (power_initializer_under_ntdsl source ()), [|4.;16.;64.;256.|]);
    ("**. under two opens, in an initializer",
      (power_initializer_nested_open source ()), [|4.;16.;64.;256.|])] in
  let tdsl =
    let open DSL_modules.TDSL.O in
      [("a power of another name", (ext_other_power source), neg_relu);
      ("**.", (ext_power source), neg_relu);
      ("parameter", (ext_parameter ~pow source), neg_relu);
      ("a right-hand side", (ext_right_hand_side source), neg_relu);
      ("!.", (ext_embedding source), minus_two);
      ("|>", (ext_pipeline source), doubled);
      ("++", (ext_einsum source), neg_relu);
      ("++ beside a local einsum1", (ext_beside_einsum1 source), negated);
      ("an escaped result", (ext_escaped source), neg_relu);
      ("a sub that swaps",
        (Extended_result.Override.DSL_modules.TDSL.O.sub source zero),
        negated);
      ("+ beside an own add",
        (Extended_result.Sibling.DSL_modules.TDSL.O.twice source), doubled);
      ("+ in a unary add",
        (Extended_result.Other_arity.DSL_modules.TDSL.O.add source), doubled)] in
  let ntdsl =
    let open DSL_modules.NTDSL.O in
      [("a power of another name", (ext_other_power source), neg_relu);
      ("**.", (ext_power source), neg_relu);
      ("parameter", (ext_parameter ~pow source), neg_relu);
      ("a sub that swaps",
        (Extended_result.Override.DSL_modules.NTDSL.O.sub source zero),
        negated);
      ("+ beside an own add",
        (Extended_result.Sibling.DSL_modules.NTDSL.O.twice source), doubled);
      ("+ in a unary add",
        (Extended_result.Other_arity.DSL_modules.NTDSL.O.add source),
        doubled)] in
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
            expected)) cases;
  (let differentiable t = Option.is_some t.Tensor.diff in
   let leaf =
     Tensor.term_init [|1.;2.|] ~output_dims:[2] ~grad_spec:Require_grad () in
   Verdict.Claims.p "NTDSL.O.(a ++ spec) takes no gradient"
     (not (differentiable (under_ntdsl leaf)));
   Verdict.Claims.p "NTDSL.O.([ a; a ]) takes no gradient"
     (not (differentiable (stack_under_ntdsl leaf)));
   Verdict.Claims.p
     "the innermost open chooses: TDSL.O.(a ++ spec) takes one"
     (differentiable (under_tdsl leaf));
   Verdict.Claims.p "%cd: a **. 2.0 takes no gradient"
     (not (differentiable (cd_power leaf)));
   Verdict.Claims.p "%cd: TDSL.O.(a **. 2.0) takes one"
     (differentiable (cd_power_under_tdsl leaf));
   Verdict.Claims.p "%cd: TDSL.O.(a **. 2) takes one"
     (differentiable (cd_integer_power_under_tdsl leaf));
   (let slope_is what f expected =
      let x =
        Tensor.term_init [|3.;(-2.)|] ~output_dims:[2]
          ~grad_spec:Require_grad () in
      let grad = (Option.get x.Tensor.diff).grad in
      let (ctx, routine) =
        Train.to_routine ~requests:[(grad, Observe)] (Context.cpu ())
          Ir.Indexing.Empty
          (Train.grad_update (TDSL.O.einsum1 "i => 0" (f x))) in
      Train.run ctx routine;
      Verdict.Claims.pf "the gradient of %s" what
        (Array.for_all2 Float.equal (Context.get_values ctx grad) expected) in
    let whole = [|27.;12.|]
    and cut = [|9.;4.|] in
    slope_is "x *. NTDSL.O.(x **. 2.0) has nothing from the power"
      power_under_ntdsl cut;
    slope_is
      "the power beside a relu under NTDSL.O has nothing from the power"
      power_or_relu_under_ntdsl cut;
    slope_is "the same expression without NTDSL.O has the power's"
      power_or_relu whole;
    slope_is "the power under NTDSL.O.(TDSL.O.(...)) has the power's"
      power_under_tdsl whole;
    slope_is
      "the power where NTDSL is rebound to TDSL under NTDSL.O has nothing from the power"
      power_dsl_rebound cut;
    slope_is
      "the power where the body has a module of the alias's name has nothing from the power"
      power_alias_rebound cut;
    slope_is
      "the sum under an open whose path has the alias's name has nothing from the sum"
      Path_with_inner_dsl.power [|12.;2.|];
    slope_is
      "the sum under an open whose path has it, with no inner DSL, has nothing from the sum"
      Path_without_inner_dsl.power [|12.;2.|];
    slope_is
      "the power under a signature that declares the alias's name has nothing from the power"
      power_alias_in_signature cut;
    slope_is
      "the power where a module without O replaces NTDSL has nothing from the power"
      power_dsl_replaced [|9.;0.|];
    slope_is
      "the power where NTDSL is unpacked under NTDSL.O has nothing from the power"
      (power_dsl_unpacked ~exponent:(module struct let p = 2.0 end)) cut;
    slope_is
      "the einsum where an open rebinds NTDSL has nothing from the einsum"
      einsum_dsl_rebound [|3.;(-2.)|];
    (let extended_slope_is what f expected =
       slope_is ("x *. f x, where f is " ^ what)
         (fun x -> let open TDSL.O in x *. (f x)) expected in
     let whole_sum = [|12.;(-8.)|]
     and cut_sum = [|6.;(-4.)|] in
     let module Extended = Extended_result.DSL_modules in
       let module Chained = Extended_result.Chained.DSL_modules in
         extended_slope_is
           "an extended TDSL's power under NTDSL.O, has nothing from f"
           Extended.TDSL.O.power cut;
         extended_slope_is
           "an extended TDSL's sum under NTDSL.O, has nothing from f"
           Extended.TDSL.O.sum cut_sum;
         extended_slope_is
           "an extended TDSL's add of a tuple under NTDSL.O, has nothing from f"
           Extended.TDSL.O.tupled_sum cut_sum;
         extended_slope_is "an extended TDSL's sum under no open, has f's"
           Extended.TDSL.O.own_sum whole_sum;
         extended_slope_is
           "an extended TDSL's sum under NTDSL.O.(TDSL.O.(...)), has f's"
           Extended.TDSL.O.sum_under_tdsl whole_sum;
         extended_slope_is
           "an extended NTDSL's sum under NTDSL.O.(TDSL.O.(...)), has f's"
           Extended.NTDSL.O.sum_under_tdsl whole_sum;
         extended_slope_is
           "an extended TDSL's sum under TDSL.O.(NTDSL.O.(...)), has nothing from f"
           Extended.TDSL.O.sum_around_tdsl cut_sum;
         extended_slope_is
           "an extended TDSL's sum where an open rebinds NTDSL, has nothing from f"
           Extended.TDSL.O.sum_dsl_rebound cut_sum;
         extended_slope_is
           "an extended TDSL's call of an extension under NTDSL.O, has nothing from f"
           Chained.TDSL.O.sum cut_sum;
         (let swapped_slope = [|(-5.);5.|] in
          let module Override = Extended_result.Override.DSL_modules in
            extended_slope_is
              "an extended TDSL's sub that swaps under TDSL.O, has f's"
              (fun x -> Override.TDSL.O.sub x (NTDSL.number 1.0))
              swapped_slope;
            extended_slope_is
              "an extended NTDSL's sub that swaps under TDSL.O, has f's"
              (fun x -> Override.NTDSL.O.sub x (NTDSL.number 1.0))
              swapped_slope;
            (let assigns ctx what assign expected =
               let dst = NTDSL.term ~label:["dst"] () in
               let (ctx, routine) =
                 Train.to_routine
                   ~requests:[((dst.Tensor.value), Materialize);
                             ((dst.Tensor.value), Observe)] ctx
                   Ir.Indexing.Empty (assign dst source) in
               Train.run ctx routine;
               Verdict.Claims.pf "%%cd: %s" what
                 (Array.for_all2 Float.equal
                    (Context.get_values ctx dst.Tensor.value) expected);
               ctx in
             let ctx =
               assigns ctx "++ beside a parameter einsum1 copies the source"
                 (assign_beside ~einsum1:relu_einsum1) [|2.;(-4.);8.;(-16.)|] in
             let ctx =
               assigns ctx "a power of another name is called"
                 (assign_other_name ~power:pow) relu in
             let ctx =
               assigns ctx "an operator in an operand is called"
                 (assign_operand ~times:pow) neg_relu in
             ignore
               (assigns ctx "under NTDSL.O, **. is the DSL's"
                  (assign_under_ntdsl ~pow) [|4.;16.;64.;256.|]))))))
