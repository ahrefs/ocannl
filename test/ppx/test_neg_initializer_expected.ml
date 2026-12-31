open Ocannl.Nn_blocks.DSL_modules
let source = NTDSL.range 4
let parameter =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some (NTDSL.neg source)) "w") () in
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
            let negative =
              let open! TDSL.O in
                let __ocannl_body x =
                  Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                    (fun () -> TDSL.neg x) in
                let __ocannl_scheme =
                  Tensor.Scheme.For_ppx.deferred
                    ~name:"%op function at ./test_neg_initializer.ml:6"
                    ~arity:1
                    (function | x::[] -> __ocannl_body x | _ -> assert false) in
                fun x ->
                  Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
                    (fun () -> __ocannl_body x)
            module O =
              struct
                open
                  struct
                    module Ocannl_ext_callees =
                      struct let ext_0 = negative end
                  end
                include TDSL.O
                let negative ?label ?node_label x =
                  Ocannl_ext_callees.ext_0 x ?label ?node_label ()
              end
          end
      end
    module NTDSL =
      struct
        include NTDSL
        let negative =
          let open! NTDSL.O in
            fun x ->
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () -> NTDSL.neg x)
        module O =
          struct
            open
              struct
                module Ocannl_ext_callees = struct let ext_0 = negative end
              end
            include NTDSL.O
            let negative ?label ?node_label x =
              Ocannl_ext_callees.ext_0 x ?label ?node_label ()
          end
      end
    module TDSL = Ocannl_extended_tdsl
  end
