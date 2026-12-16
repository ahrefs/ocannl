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
            fun ?node_label:__ocannl_node_label ?label x ->
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () -> TDSL.pointmul ?node_label:__ocannl_node_label x x)
        and defaulted =
          let open! TDSL.O in
            fun ?node_label:__ocannl_node_label ?(label= ["a"]) x ->
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () -> TDSL.pointmul ?node_label:__ocannl_node_label x x)
        and labelled =
          let open! TDSL.O in
            fun ?node_label:__ocannl_node_label ~label:_ x ->
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () -> TDSL.pointmul ?node_label:__ocannl_node_label x x)
        and constrained =
          let open! TDSL.O in
            (fun ?label x ->
               ( *.
                 ) ?node_label:(Some
                                  (Ir.Tnode.Label.concat
                                     [Ir.Tnode.Label.of_list [];
                                     Ir.Tnode.Label.of_list
                                       (match label with
                                        | Some label -> (label : string list)
                                        | None -> []);
                                     (x.Tensor.value).Ir.Tnode.label]))
                 x x : _)
        and returned =
          let open! TDSL.O in
            let __ocannl_body ?node_label:__ocannl_node_label x =
              fun ?label () ->
                Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                  (fun () ->
                     TDSL.pointmul ?node_label:__ocannl_node_label x x ?label
                       ()) in
            let __ocannl_scheme =
              Tensor.Scheme.For_ppx.deferred
                ~name:"%op function at ./test_extend_dsls_label.ml:14"
                ~arity:1
                (function
                 | x::[] -> __ocannl_body ?node_label:None x
                 | _ -> assert false) in
            fun ?node_label:__ocannl_node_label x ->
              Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
                (fun () -> __ocannl_body ?node_label:__ocannl_node_label x)
        and accepted =
          let open! TDSL.O in
            fun ?node_label:__ocannl_node_label ?labels x ->
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () -> TDSL.pointmul ?node_label:__ocannl_node_label x x)
        and node_label_clash =
          let open! TDSL.O in
            fun ?node_label x ->
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () -> TDSL.pointmul x x)
        module O =
          struct
            open
              struct
                let __ocannl_ext_4 = returned
                and __ocannl_ext_5 = accepted
              end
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
            and constrained =
              [%ocaml.error
                "%%extend_dsls: constrained declares a parameter labelled label, which its O wrapper adds itself as ?label (the tensor label); rename the parameter"]
            and returned ?label ?node_label x =
              __ocannl_ext_4 ?node_label x ?label ()
            and accepted ?label ?node_label ?labels x =
              __ocannl_ext_5 ?node_label ?labels x ?label ()
            and node_label_clash =
              [%ocaml.error
                "%%extend_dsls: node_label_clash declares a parameter labelled node_label, which its O wrapper adds itself as ?node_label (the inherited tensor label); rename the parameter"]
          end
      end
    module NTDSL =
      struct
        include NTDSL
        let optional =
          let open! NTDSL.O in
            fun ?node_label:__ocannl_node_label ?label x ->
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () -> NTDSL.pointmul ?node_label:__ocannl_node_label x x)
        and defaulted =
          let open! NTDSL.O in
            fun ?node_label:__ocannl_node_label ?(label= ["a"]) x ->
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () -> NTDSL.pointmul ?node_label:__ocannl_node_label x x)
        and labelled =
          let open! NTDSL.O in
            fun ?node_label:__ocannl_node_label ~label:_ x ->
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () -> NTDSL.pointmul ?node_label:__ocannl_node_label x x)
        and constrained =
          let open! NTDSL.O in
            (fun ?label x ->
               ( *.
                 ) ?node_label:(Some
                                  (Ir.Tnode.Label.concat
                                     [Ir.Tnode.Label.of_list [];
                                     Ir.Tnode.Label.of_list
                                       (match label with
                                        | Some label -> (label : string list)
                                        | None -> []);
                                     (x.Tensor.value).Ir.Tnode.label]))
                 x x : _)
        and returned =
          let open! NTDSL.O in
            fun ?node_label:__ocannl_node_label x ->
              fun ?label () ->
                Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                  (fun () ->
                     NTDSL.pointmul ?node_label:__ocannl_node_label x x
                       ?label ())
        and accepted =
          let open! NTDSL.O in
            fun ?node_label:__ocannl_node_label ?labels x ->
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () -> NTDSL.pointmul ?node_label:__ocannl_node_label x x)
        and node_label_clash =
          let open! NTDSL.O in
            fun ?node_label x ->
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () -> NTDSL.pointmul x x)
        module O =
          struct
            open
              struct
                let __ocannl_ext_4 = returned
                and __ocannl_ext_5 = accepted
              end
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
            and constrained =
              [%ocaml.error
                "%%extend_dsls: constrained declares a parameter labelled label, which its O wrapper adds itself as ?label (the tensor label); rename the parameter"]
            and returned ?label ?node_label x =
              __ocannl_ext_4 ?node_label x ?label ()
            and accepted ?label ?node_label ?labels x =
              __ocannl_ext_5 ?node_label ?labels x ?label ()
            and node_label_clash =
              [%ocaml.error
                "%%extend_dsls: node_label_clash declares a parameter labelled node_label, which its O wrapper adds itself as ?node_label (the inherited tensor label); rename the parameter"]
          end
      end
  end
