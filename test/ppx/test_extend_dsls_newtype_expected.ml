open Ocannl.Nn_blocks.DSL_modules
type tag = int
module DSL_modules =
  struct
    module Ir = Ir
    module Shape = Shape
    module Tensor = Tensor
    module TDSL =
      struct
        include TDSL
        let tagged =
          let open! TDSL.O in
            fun ?node_label:__ocannl_node_label (type a) (_tag : a) x ->
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () -> TDSL.pointmul ?node_label:__ocannl_node_label x x)
        and tagged_unit =
          let open! TDSL.O in
            fun ?node_label:__ocannl_node_label (type a) (_tag : a) () ->
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () ->
                   TDSL.pointmul ?node_label:__ocannl_node_label
                     (TDSL.number ?label:None 2.0)
                     (TDSL.number ?label:None 3.0))
        and shadowed =
          let open! TDSL.O in
            fun ?node_label:__ocannl_node_label (_before : tag) (type tag)
              (_after : tag) x ->
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () -> TDSL.pointmul ?node_label:__ocannl_node_label x x)
        module O =
          struct
            open
              struct
                let __ocannl_ext_0 = tagged
                and __ocannl_ext_1 = tagged_unit
                and __ocannl_ext_2 = shadowed
              end
            include TDSL.O
            let tagged ?label ?node_label (type a) (_tag : a) x =
              __ocannl_ext_0 ?node_label _tag x ?label ()
            and tagged_unit ?label ?node_label (type a) (_tag : a) () =
              __ocannl_ext_1 ?node_label _tag () ?label ()
            and shadowed ?label ?node_label (_before : tag) (type tag)
              (_after : tag) x =
              __ocannl_ext_2 ?node_label _before _after x ?label ()
          end
      end
    module NTDSL =
      struct
        include NTDSL
        let tagged =
          let open! NTDSL.O in
            fun ?node_label:__ocannl_node_label (type a) (_tag : a) x ->
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () -> NTDSL.pointmul ?node_label:__ocannl_node_label x x)
        and tagged_unit =
          let open! NTDSL.O in
            fun ?node_label:__ocannl_node_label (type a) (_tag : a) () ->
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () ->
                   NTDSL.pointmul ?node_label:__ocannl_node_label
                     (NTDSL.number ?label:None 2.0)
                     (NTDSL.number ?label:None 3.0))
        and shadowed =
          let open! NTDSL.O in
            fun ?node_label:__ocannl_node_label (_before : tag) (type tag)
              (_after : tag) x ->
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () -> NTDSL.pointmul ?node_label:__ocannl_node_label x x)
        module O =
          struct
            open
              struct
                let __ocannl_ext_0 = tagged
                and __ocannl_ext_1 = tagged_unit
                and __ocannl_ext_2 = shadowed
              end
            include NTDSL.O
            let tagged ?label ?node_label (type a) (_tag : a) x =
              __ocannl_ext_0 ?node_label _tag x ?label ()
            and tagged_unit ?label ?node_label (type a) (_tag : a) () =
              __ocannl_ext_1 ?node_label _tag () ?label ()
            and shadowed ?label ?node_label (_before : tag) (type tag)
              (_after : tag) x =
              __ocannl_ext_2 ?node_label _before _after x ?label ()
          end
      end
  end
let _applied_tdsl () =
  DSL_modules.TDSL.O.shadowed 1 'c'
    (DSL_modules.TDSL.O.tagged 'c' (DSL_modules.TDSL.O.tagged_unit 0 ()))
let _applied_ntdsl () =
  DSL_modules.NTDSL.O.shadowed 2 "s"
    (DSL_modules.NTDSL.O.tagged "s" (DSL_modules.NTDSL.O.tagged_unit 0.5 ()))
