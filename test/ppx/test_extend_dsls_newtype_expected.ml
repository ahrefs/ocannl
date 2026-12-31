open Ocannl.Nn_blocks.DSL_modules
type tag = int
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
            let tagged =
              let open! TDSL.O in
                fun (type a) (_tag : a) x ->
                  Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                    (fun () -> TDSL.pointmul x x)
            and tagged_unit =
              let open! TDSL.O in
                fun (type a) (_tag : a) () ->
                  Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                    (fun () ->
                       TDSL.pointmul (TDSL.number ?label:None 2.0)
                         (TDSL.number ?label:None 3.0))
            and shadowed =
              let open! TDSL.O in
                fun (_before : tag) (type tag) (_after : tag) x ->
                  Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                    (fun () -> TDSL.pointmul x x)
            module O =
              struct
                open
                  struct
                    module Ocannl_ext_callees =
                      struct
                        let ext_0 = tagged
                        and ext_1 = tagged_unit
                        and ext_2 = shadowed
                      end
                  end
                include TDSL.O
                let tagged ?label ?node_label (type a) (_tag : a) x =
                  Ocannl_ext_callees.ext_0 _tag x ?label ?node_label ()
                and tagged_unit ?label ?node_label (type a) (_tag : a) () =
                  Ocannl_ext_callees.ext_1 _tag () ?label ?node_label ()
                and shadowed ?label ?node_label (_before : tag) (type tag)
                  (_after : tag) x =
                  Ocannl_ext_callees.ext_2 _before _after x ?label
                    ?node_label ()
              end
          end
      end
    module NTDSL =
      struct
        include NTDSL
        let tagged =
          let open! NTDSL.O in
            fun (type a) (_tag : a) x ->
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () -> NTDSL.pointmul x x)
        and tagged_unit =
          let open! NTDSL.O in
            fun (type a) (_tag : a) () ->
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () ->
                   NTDSL.pointmul (NTDSL.number ?label:None 2.0)
                     (NTDSL.number ?label:None 3.0))
        and shadowed =
          let open! NTDSL.O in
            fun (_before : tag) (type tag) (_after : tag) x ->
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () -> NTDSL.pointmul x x)
        module O =
          struct
            open
              struct
                module Ocannl_ext_callees =
                  struct
                    let ext_0 = tagged
                    and ext_1 = tagged_unit
                    and ext_2 = shadowed
                  end
              end
            include NTDSL.O
            let tagged ?label ?node_label (type a) (_tag : a) x =
              Ocannl_ext_callees.ext_0 _tag x ?label ?node_label ()
            and tagged_unit ?label ?node_label (type a) (_tag : a) () =
              Ocannl_ext_callees.ext_1 _tag () ?label ?node_label ()
            and shadowed ?label ?node_label (_before : tag) (type tag)
              (_after : tag) x =
              Ocannl_ext_callees.ext_2 _before _after x ?label ?node_label ()
          end
      end
    module TDSL = Ocannl_extended_tdsl
  end
let _applied_tdsl () =
  DSL_modules.TDSL.O.shadowed 1 'c'
    (DSL_modules.TDSL.O.tagged 'c' (DSL_modules.TDSL.O.tagged_unit 0 ()))
let _applied_ntdsl () =
  DSL_modules.NTDSL.O.shadowed 2 "s"
    (DSL_modules.NTDSL.O.tagged "s" (DSL_modules.NTDSL.O.tagged_unit 0.5 ()))
