open Ocannl.Nn_blocks.DSL_modules
let counter = ref 2
let exponent = ref 2.0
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
            let squared =
              let open! TDSL.O in
                let __ocannl_body x =
                  Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                    (fun () -> TDSL.pointpow (Stdlib.Float.of_int 2) x) in
                let __ocannl_scheme =
                  Tensor.Scheme.For_ppx.deferred
                    ~name:"%op function at ./test_extend_dsls_power.ml:7"
                    ~arity:1
                    (function | x::[] -> __ocannl_body x | _ -> assert false) in
                fun x ->
                  Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
                    (fun () -> __ocannl_body x)
            and counted_power =
              let open! TDSL.O in
                let __ocannl_body x =
                  let __exponent1 = Float.of_int (!counter) in
                  Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                    (fun () ->
                       TDSL.pointpow __exponent1 (Stdlib.incr counter; x)) in
                let __ocannl_scheme =
                  Tensor.Scheme.For_ppx.deferred
                    ~name:"%op function at ./test_extend_dsls_power.ml:9"
                    ~arity:1
                    (function | x::[] -> __ocannl_body x | _ -> assert false) in
                fun x ->
                  Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
                    (fun () -> __ocannl_body x)
            and escaped_power =
              let open! TDSL.O in
                let __ocannl_body x =
                  Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                    (fun () -> TDSL.pointpow (!exponent) x) in
                let __ocannl_scheme =
                  Tensor.Scheme.For_ppx.deferred
                    ~name:"%op function at ./test_extend_dsls_power.ml:15"
                    ~arity:1
                    (function | x::[] -> __ocannl_body x | _ -> assert false) in
                fun x ->
                  Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
                    (fun () -> __ocannl_body x)
            and nested_power =
              let open! TDSL.O in
                let __ocannl_body x =
                  let square =
                    TDSL.O.( **. ) ?label:(Some ["square"]) x
                      (Stdlib.Float.of_int 2) in
                  Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                    (fun () ->
                       TDSL.relu
                         (TDSL.O.( **. ) ?label:None square (!exponent))) in
                let __ocannl_scheme =
                  Tensor.Scheme.For_ppx.deferred
                    ~name:"%op function at ./test_extend_dsls_power.ml:17"
                    ~arity:1
                    (function | x::[] -> __ocannl_body x | _ -> assert false) in
                fun x ->
                  Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
                    (fun () -> __ocannl_body x)
            and power_of_two =
              let open! TDSL.O in
                fun () ->
                  let __exponent1 = Float.of_int (!counter) in
                  Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                    (fun () ->
                       TDSL.pointpow __exponent1
                         (TDSL.number ?label:None 2.0))
            and piped_open =
              let open! TDSL.O in
                let __ocannl_body x =
                  Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                    (fun () -> TDSL.(|>) x (let open! M in relu ?label:None)) in
                let __ocannl_scheme =
                  Tensor.Scheme.For_ppx.deferred
                    ~name:"%op function at ./test_extend_dsls_power.ml:26"
                    ~arity:1
                    (function | x::[] -> __ocannl_body x | _ -> assert false) in
                fun x ->
                  Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
                    (fun () -> __ocannl_body x)
            and piped_mixed =
              let open! TDSL.O in
                fun ~flag x ->
                  let own a =
                    Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                      (fun () -> NTDSL.neg a) in
                  Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                    (fun () -> TDSL.(|>) x (if flag then own else M.relu))
            module O =
              struct
                open
                  struct
                    module Ocannl_ext_callees =
                      struct
                        let ext_0 = squared
                        and ext_1 = counted_power
                        and ext_2 = escaped_power
                        and ext_3 = nested_power
                        and ext_4 = power_of_two
                        and ext_5 = piped_open
                        and ext_6 = piped_mixed
                      end
                  end
                include TDSL.O
                let squared ?label ?node_label x =
                  Ocannl_ext_callees.ext_0 x ?label ?node_label ()
                and counted_power ?label ?node_label x =
                  Ocannl_ext_callees.ext_1 x ?label ?node_label ()
                and escaped_power ?label ?node_label x =
                  Ocannl_ext_callees.ext_2 x ?label ?node_label ()
                and nested_power ?label ?node_label x =
                  Ocannl_ext_callees.ext_3 x ?label ?node_label ()
                and power_of_two ?label ?node_label () =
                  Ocannl_ext_callees.ext_4 () ?label ?node_label ()
                and piped_open ?label ?node_label x =
                  Ocannl_ext_callees.ext_5 x ?label ?node_label ()
                and piped_mixed ?label ?node_label ~flag x =
                  Ocannl_ext_callees.ext_6 ~flag x ?label ?node_label ()
              end
          end
      end
    module NTDSL =
      struct
        include NTDSL
        let squared =
          let open! NTDSL.O in
            fun x ->
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () -> NTDSL.pointpow (Stdlib.Float.of_int 2) x)
        and counted_power =
          let open! NTDSL.O in
            fun x ->
              let __exponent1 = Float.of_int (!counter) in
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () ->
                   NTDSL.pointpow __exponent1 (Stdlib.incr counter; x))
        and escaped_power =
          let open! NTDSL.O in
            fun x ->
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () -> NTDSL.pointpow (!exponent) x)
        and nested_power =
          let open! NTDSL.O in
            fun x ->
              let square =
                NTDSL.O.( **. ) ?label:(Some ["square"]) x
                  (Stdlib.Float.of_int 2) in
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () ->
                   NTDSL.relu
                     (NTDSL.O.( **. ) ?label:None square (!exponent)))
        and power_of_two =
          let open! NTDSL.O in
            fun () ->
              let __exponent1 = Float.of_int (!counter) in
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () ->
                   NTDSL.pointpow __exponent1 (NTDSL.number ?label:None 2.0))
        and piped_open =
          let open! NTDSL.O in
            fun x ->
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () -> NTDSL.(|>) x (let open! M in relu ?label:None))
        and piped_mixed =
          let open! NTDSL.O in
            fun ~flag x ->
              let own a =
                Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                  (fun () -> NTDSL.neg a) in
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () -> NTDSL.(|>) x (if flag then own else M.relu))
        module O =
          struct
            open
              struct
                module Ocannl_ext_callees =
                  struct
                    let ext_0 = squared
                    and ext_1 = counted_power
                    and ext_2 = escaped_power
                    and ext_3 = nested_power
                    and ext_4 = power_of_two
                    and ext_5 = piped_open
                    and ext_6 = piped_mixed
                  end
              end
            include NTDSL.O
            let squared ?label ?node_label x =
              Ocannl_ext_callees.ext_0 x ?label ?node_label ()
            and counted_power ?label ?node_label x =
              Ocannl_ext_callees.ext_1 x ?label ?node_label ()
            and escaped_power ?label ?node_label x =
              Ocannl_ext_callees.ext_2 x ?label ?node_label ()
            and nested_power ?label ?node_label x =
              Ocannl_ext_callees.ext_3 x ?label ?node_label ()
            and power_of_two ?label ?node_label () =
              Ocannl_ext_callees.ext_4 () ?label ?node_label ()
            and piped_open ?label ?node_label x =
              Ocannl_ext_callees.ext_5 x ?label ?node_label ()
            and piped_mixed ?label ?node_label ~flag x =
              Ocannl_ext_callees.ext_6 ~flag x ?label ?node_label ()
          end
      end
    module TDSL = Ocannl_extended_tdsl
  end
let escaped_integer_initializer source =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some (NTDSL.pointpow 2 source)) "w") () in
    w
