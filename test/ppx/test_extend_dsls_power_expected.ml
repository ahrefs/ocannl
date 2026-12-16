open Ocannl.Nn_blocks.DSL_modules
let counter = ref 2
let exponent = ref 2.0
module DSL_modules =
  struct
    module Ir = Ir
    module Shape = Shape
    module Tensor = Tensor
    module TDSL =
      struct
        include TDSL
        let squared =
          let open! TDSL.O in
            let __ocannl_body ?node_label:__ocannl_node_label x =
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () ->
                   TDSL.pointpow ?node_label:__ocannl_node_label
                     (Float.of_int 2) x) in
            let __ocannl_scheme =
              Tensor.Scheme.For_ppx.deferred
                ~name:"%op function at ./test_extend_dsls_power.ml:7"
                ~arity:1
                (function
                 | x::[] -> __ocannl_body ?node_label:None x
                 | _ -> assert false) in
            fun ?node_label:__ocannl_node_label x ->
              Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
                (fun () -> __ocannl_body ?node_label:__ocannl_node_label x)
        and counted_power =
          let open! TDSL.O in
            let __ocannl_body ?node_label:__ocannl_node_label x =
              let __exponent1 = Float.of_int (!counter) in
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () ->
                   TDSL.pointpow ?node_label:__ocannl_node_label __exponent1
                     (Stdlib.incr counter; x)) in
            let __ocannl_scheme =
              Tensor.Scheme.For_ppx.deferred
                ~name:"%op function at ./test_extend_dsls_power.ml:9"
                ~arity:1
                (function
                 | x::[] -> __ocannl_body ?node_label:None x
                 | _ -> assert false) in
            fun ?node_label:__ocannl_node_label x ->
              Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
                (fun () -> __ocannl_body ?node_label:__ocannl_node_label x)
        and escaped_power =
          let open! TDSL.O in
            let __ocannl_body ?node_label:__ocannl_node_label x =
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () ->
                   TDSL.pointpow ?node_label:__ocannl_node_label (!exponent)
                     x) in
            let __ocannl_scheme =
              Tensor.Scheme.For_ppx.deferred
                ~name:"%op function at ./test_extend_dsls_power.ml:15"
                ~arity:1
                (function
                 | x::[] -> __ocannl_body ?node_label:None x
                 | _ -> assert false) in
            fun ?node_label:__ocannl_node_label x ->
              Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
                (fun () -> __ocannl_body ?node_label:__ocannl_node_label x)
        and nested_power =
          let open! TDSL.O in
            let __ocannl_body ?node_label:__ocannl_node_label x =
              let square =
                TDSL.O.( **. ) ?label:(Some ["square"]) x (Float.of_int 2) in
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () ->
                   TDSL.relu ?node_label:__ocannl_node_label
                     (TDSL.O.( **. ) ?label:None square (!exponent))) in
            let __ocannl_scheme =
              Tensor.Scheme.For_ppx.deferred
                ~name:"%op function at ./test_extend_dsls_power.ml:17"
                ~arity:1
                (function
                 | x::[] -> __ocannl_body ?node_label:None x
                 | _ -> assert false) in
            fun ?node_label:__ocannl_node_label x ->
              Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
                (fun () -> __ocannl_body ?node_label:__ocannl_node_label x)
        and power_of_two =
          let open! TDSL.O in
            fun ?node_label:__ocannl_node_label () ->
              let __exponent1 = Float.of_int (!counter) in
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () ->
                   TDSL.pointpow ?node_label:__ocannl_node_label __exponent1
                     (TDSL.number ?label:None 2.0))
        module O =
          struct
            open
              struct
                let __ocannl_ext_0 = squared
                and __ocannl_ext_1 = counted_power
                and __ocannl_ext_2 = escaped_power
                and __ocannl_ext_3 = nested_power
                and __ocannl_ext_4 = power_of_two
              end
            include TDSL.O
            let squared ?label ?node_label x =
              __ocannl_ext_0 ?node_label x ?label ()
            and counted_power ?label ?node_label x =
              __ocannl_ext_1 ?node_label x ?label ()
            and escaped_power ?label ?node_label x =
              __ocannl_ext_2 ?node_label x ?label ()
            and nested_power ?label ?node_label x =
              __ocannl_ext_3 ?node_label x ?label ()
            and power_of_two ?label ?node_label () =
              __ocannl_ext_4 ?node_label () ?label ()
          end
      end
    module NTDSL =
      struct
        include NTDSL
        let squared =
          let open! NTDSL.O in
            fun ?node_label:__ocannl_node_label x ->
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () ->
                   NTDSL.pointpow ?node_label:__ocannl_node_label
                     (Float.of_int 2) x)
        and counted_power =
          let open! NTDSL.O in
            fun ?node_label:__ocannl_node_label x ->
              let __exponent1 = Float.of_int (!counter) in
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () ->
                   NTDSL.pointpow ?node_label:__ocannl_node_label __exponent1
                     (Stdlib.incr counter; x))
        and escaped_power =
          let open! NTDSL.O in
            fun ?node_label:__ocannl_node_label x ->
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () ->
                   NTDSL.pointpow ?node_label:__ocannl_node_label (!exponent)
                     x)
        and nested_power =
          let open! NTDSL.O in
            fun ?node_label:__ocannl_node_label x ->
              let square =
                NTDSL.O.( **. ) ?label:(Some ["square"]) x (Float.of_int 2) in
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () ->
                   NTDSL.relu ?node_label:__ocannl_node_label
                     (NTDSL.O.( **. ) ?label:None square (!exponent)))
        and power_of_two =
          let open! NTDSL.O in
            fun ?node_label:__ocannl_node_label () ->
              let __exponent1 = Float.of_int (!counter) in
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () ->
                   NTDSL.pointpow ?node_label:__ocannl_node_label __exponent1
                     (NTDSL.number ?label:None 2.0))
        module O =
          struct
            open
              struct
                let __ocannl_ext_0 = squared
                and __ocannl_ext_1 = counted_power
                and __ocannl_ext_2 = escaped_power
                and __ocannl_ext_3 = nested_power
                and __ocannl_ext_4 = power_of_two
              end
            include NTDSL.O
            let squared ?label ?node_label x =
              __ocannl_ext_0 ?node_label x ?label ()
            and counted_power ?label ?node_label x =
              __ocannl_ext_1 ?node_label x ?label ()
            and escaped_power ?label ?node_label x =
              __ocannl_ext_2 ?node_label x ?label ()
            and nested_power ?label ?node_label x =
              __ocannl_ext_3 ?node_label x ?label ()
            and power_of_two ?label ?node_label () =
              __ocannl_ext_4 ?node_label () ?label ()
          end
      end
  end
let escaped_integer_initializer source =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some (NTDSL.pointpow 2 source)) "w") () in
    w
