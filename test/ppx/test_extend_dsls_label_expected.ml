open Ocannl.Nn_blocks.DSL_modules
module DSL_modules =
  struct
    module Ir = Ir
    module Shape = Shape
    module Tensor = Tensor
    module TDSL =
      struct
        include TDSL
        let optional =
          let open! TDSL.O in
            fun ?label x ->
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () -> TDSL.pointmul x x)
        and defaulted =
          let open! TDSL.O in
            fun ?(label= ["a"]) x ->
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () -> TDSL.pointmul x x)
        and labelled =
          let open! TDSL.O in
            fun ~label:_ x ->
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () -> TDSL.pointmul x x)
        and accepted =
          let open! TDSL.O in
            fun ?labels x ->
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () -> TDSL.pointmul x x)
        module O =
          struct
            include TDSL.O
            let optional =
              [%ocaml.error
                "%%extend_dsls: optional declares a parameter labelled label, which its O wrapper adds itself as ?label (the tensor label); rename the parameter"]
            and defaulted =
              [%ocaml.error
                "%%extend_dsls: defaulted declares a parameter labelled label, which its O wrapper adds itself as ?label (the tensor label); rename the parameter"]
            and labelled =
              [%ocaml.error
                "%%extend_dsls: labelled declares a parameter labelled label, which its O wrapper adds itself as ?label (the tensor label); rename the parameter"]
            and accepted ?label ?labels x = accepted ?labels x ?label ()
          end
      end
    module NTDSL =
      struct
        include NTDSL
        let optional =
          let open! NTDSL.O in
            fun ?label x ->
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () -> NTDSL.pointmul x x)
        and defaulted =
          let open! NTDSL.O in
            fun ?(label= ["a"]) x ->
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () -> NTDSL.pointmul x x)
        and labelled =
          let open! NTDSL.O in
            fun ~label:_ x ->
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () -> NTDSL.pointmul x x)
        and accepted =
          let open! NTDSL.O in
            fun ?labels x ->
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () -> NTDSL.pointmul x x)
        module O =
          struct
            include NTDSL.O
            let optional =
              [%ocaml.error
                "%%extend_dsls: optional declares a parameter labelled label, which its O wrapper adds itself as ?label (the tensor label); rename the parameter"]
            and defaulted =
              [%ocaml.error
                "%%extend_dsls: defaulted declares a parameter labelled label, which its O wrapper adds itself as ?label (the tensor label); rename the parameter"]
            and labelled =
              [%ocaml.error
                "%%extend_dsls: labelled declares a parameter labelled label, which its O wrapper adds itself as ?label (the tensor label); rename the parameter"]
            and accepted ?label ?labels x = accepted ?labels x ?label ()
          end
      end
  end
