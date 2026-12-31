open Base
open Ocannl
open Nn_blocks.DSL_modules
let late_field =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None ?param_init:None
         "w") () in
    let b =
      ((TDSL.param ?more_label:None ?value:None ?values:None ?param_init:None
          "b")
         ~output_dims:([%ocaml.error
                         "ppx_ocannl %op: the inline declaration { b } is created once, when the function is defined, where the parameter hid_dim is not bound. Give the function a unit parameter with hid_dim before it -- fun ~hid_dim () ... -- so that the declaration is created at each () application"]))
        () in
    let __ocannl_body hid_dim x =
      (+) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["late_field"];
                            (hid_dim.Tensor.value).Ir.Tnode.label;
                            (x.Tensor.value).Ir.Tnode.label]))
        (( * ) ?label:None w x) b in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"late_field" ~arity:2
        (function
         | hid_dim::x::[] -> __ocannl_body hid_dim x
         | _ -> assert false) in
    fun hid_dim x ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [hid_dim; x]
        (fun () -> __ocannl_body hid_dim x)
let late_field_labelled =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None ?param_init:None
         "w") () in
    let b =
      ((TDSL.param ?more_label:None ?value:None ?values:None ?param_init:None
          "b")
         ~output_dims:([%ocaml.error
                         "ppx_ocannl %op: the inline declaration { b } is created once, when the function is defined, where the parameter hid_dim is not bound. Give the function a unit parameter with hid_dim before it -- fun ~hid_dim () ... -- so that the declaration is created at each () application"]))
        () in
    fun ~hid_dim x ->
      (+) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["late_field_labelled"];
                            (x.Tensor.value).Ir.Tnode.label]))
        (( * ) ?label:None w x) b
let late_init =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some
                        ([%ocaml.error
                           "ppx_ocannl %op: the inline declaration { w } is created once, when the function is defined, where the parameter scale is not bound. Give the function a unit parameter with scale before it -- fun ~scale () ... -- so that the declaration is created at each () application"]))
         "w") () in
    fun ~scale x ->
      ( *
        ) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["late_init"];
                            (x.Tensor.value).Ir.Tnode.label]))
        w x
let late_number =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None
         ?value:(Some
                   ([%ocaml.error
                      "ppx_ocannl %op: the inline declaration { w } is created once, when the function is defined, where the parameter scale is not bound. Give the function a unit parameter with scale before it -- fun ~scale () ... -- so that the declaration is created at each () application"]))
         ?values:None ?param_init:None "w") () in
    fun ~scale x ->
      ( *
        ) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["late_number"];
                            (x.Tensor.value).Ir.Tnode.label]))
        w x
let late_constrained_call =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some
                        ([%ocaml.error
                           "ppx_ocannl %op: the inline declaration { w } is created once, when the function is defined, where the parameter scale is not bound. Give the function a unit parameter with scale before it -- fun ~scale () ... -- so that the declaration is created at each () application"]))
         "w") () in
    let __ocannl_body ~scale x =
      ( *
        ) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["late_constrained_call"];
                            (scale.Tensor.value).Ir.Tnode.label;
                            (x.Tensor.value).Ir.Tnode.label]))
        w x in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"late_constrained_call" ~arity:2
        (function
         | scale::x::[] -> __ocannl_body ~scale x
         | _ -> assert false) in
    fun ~scale x ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [scale; x]
        (fun () -> __ocannl_body ~scale x)
let late_constrained_partial =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some
                        ([%ocaml.error
                           "ppx_ocannl %op: the inline declaration { w } is created once, when the function is defined, where the parameter scale is not bound. Give the function a unit parameter with scale before it -- fun ~scale () ... -- so that the declaration is created at each () application"]))
         "w") () in
    fun ~scale x ->
      ( *
        ) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list
                               ["late_constrained_partial"];
                            (x.Tensor.value).Ir.Tnode.label]))
        w x
let field_after_unit =
  let open! TDSL.O in
    fun () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:None "w") () in
      let b =
        ((TDSL.param ?more_label:None ?value:None ?values:None
            ?param_init:None "b")
           ~output_dims:([%ocaml.error
                           "ppx_ocannl %op: the inline declaration { b } is created where the enclosing () is applied (without a unit parameter: when the function is defined), where the parameter hid_dim is not bound yet. Bind hid_dim before the unit parameter: fun ~hid_dim () ..."]))
          () in
      fun ~hid_dim x ->
        (+) ?label:(Some ["field_after_unit"]) (( * ) ?label:None w x) b
let field_in_nested =
  let open! TDSL.O in
    fun () ->
      let b =
        ((TDSL.param ?more_label:None ?value:None ?values:None
            ?param_init:None "b")
           ~output_dims:([%ocaml.error
                           "ppx_ocannl %op: the inline declaration { b } is created where the enclosing () is applied (without a unit parameter: when the function is defined), where the parameter n is not bound yet. Bind n before the unit parameter: fun ~n () ..."]))
          () in
      let __ocannl_body x =
        let g n y = (+) ?label:(Some ["g"]) y b in
        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
          (fun () -> g (TDSL.number (Stdlib.Float.of_int 3)) x) in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"field_in_nested" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let field_before_unit =
  let open! TDSL.O in
    fun ~hid_dim () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:None "w") () in
      let b =
        ((TDSL.param ?more_label:None ?value:None ?values:None
            ?param_init:None "b") ~output_dims:[hid_dim]) () in
      let __ocannl_body x =
        (+) ?label:(Some ["field_before_unit"]) (( * ) ?label:None w x) b in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"field_before_unit" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let field_rebinds =
  let open! TDSL.O in
    let b =
      ((TDSL.param ?more_label:None ?value:None ?values:None ?param_init:None
          "b") ~output_dims:(List.map [3] ~f:(fun hid_dim -> hid_dim))) () in
    let __ocannl_body hid_dim x =
      (+) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["field_rebinds"];
                            (hid_dim.Tensor.value).Ir.Tnode.label;
                            (x.Tensor.value).Ir.Tnode.label]))
        x b in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"field_rebinds" ~arity:2
        (function
         | hid_dim::x::[] -> __ocannl_body hid_dim x
         | _ -> assert false) in
    fun hid_dim x ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [hid_dim; x]
        (fun () -> __ocannl_body hid_dim x)
let field_let_bound =
  let open! TDSL.O in
    fun ~dims () ->
      let b =
        ((TDSL.param ?more_label:None ?value:None ?values:None
            ?param_init:None "b")
           ~output_dims:([%ocaml.error
                           "ppx_ocannl %op: the inline declaration { b } is created where the enclosing () is applied (without a unit parameter: when the function is defined), outside the let that binds n. Bind n before the unit parameter -- fun ~n () ... -- or outside %op"]))
          () in
      let __ocannl_body x =
        let n =
          Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
            (fun () -> List.length dims) in
        (+) ?label:(Some ["field_let_bound"]) x b in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"field_let_bound" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let field_let_bound_no_unit =
  let open! TDSL.O in
    let b =
      ((TDSL.param ?more_label:None ?value:None ?values:None ?param_init:None
          "b")
         ~output_dims:([%ocaml.error
                         "ppx_ocannl %op: the inline declaration { b } is created where the enclosing () is applied (without a unit parameter: when the function is defined), outside the let that binds n. Bind n before the unit parameter -- fun ~n () ... -- or outside %op"]))
        () in
    let __ocannl_body x =
      let n = 3 in
      (+) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list
                               ["field_let_bound_no_unit"];
                            (x.Tensor.value).Ir.Tnode.label]))
        x b in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"field_let_bound_no_unit" ~arity:1
        (function | x::[] -> __ocannl_body x | _ -> assert false) in
    fun x ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
        (fun () -> __ocannl_body x)
let field_let_shadows =
  let open! TDSL.O in
    fun ~n () ->
      let b =
        ((TDSL.param ?more_label:None ?value:None ?values:None
            ?param_init:None "b")
           ~output_dims:([%ocaml.error
                           "ppx_ocannl %op: the inline declaration { b } is created where the enclosing () is applied (without a unit parameter: when the function is defined), outside the let that binds n. Bind n before the unit parameter -- fun ~n () ... -- or outside %op"]))
          () in
      let __ocannl_body x =
        let n = n + 1 in (+) ?label:(Some ["field_let_shadows"]) x b in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"field_let_shadows" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let init_let_bound =
  let open! TDSL.O in
    fun () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          ([%ocaml.error
                             "ppx_ocannl %op: the inline declaration { w } is created where the enclosing () is applied (without a unit parameter: when the function is defined), outside the let that binds scale. Bind scale before the unit parameter -- fun ~scale () ... -- or outside %op"]))
           "w") () in
      let __ocannl_body x =
        let scale = 7 in ( * ) ?label:(Some ["init_let_bound"]) w x in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"init_let_bound" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let field_let_tuple =
  let open! TDSL.O in
    fun () ->
      let b =
        ((TDSL.param ?more_label:None ?value:None ?values:None
            ?param_init:None "b")
           ~output_dims:([%ocaml.error
                           "ppx_ocannl %op: the inline declaration { b } is created where the enclosing () is applied (without a unit parameter: when the function is defined), outside the let that binds n. Bind n before the unit parameter -- fun ~n () ... -- or outside %op"]))
          () in
      let __ocannl_body x =
        let (_, n) as _pair = (2, 3) in
        (+) ?label:(Some ["field_let_tuple"]) x b in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"field_let_tuple" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let field_let_rec =
  let open! TDSL.O in
    fun () ->
      let b =
        ((TDSL.param ?more_label:None ?value:None ?values:None
            ?param_init:None "b")
           ~output_dims:([%ocaml.error
                           "ppx_ocannl %op: the inline declaration { b } is created where the enclosing () is applied (without a unit parameter: when the function is defined), outside the let that binds n. Bind n before the unit parameter -- fun ~n () ... -- or outside %op"]))
          () in
      let __ocannl_body x =
        let rec n = 3
        and f y = (+) ?label:(Some ["f"]) y b in
        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__ (fun () -> f x) in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"field_let_rec" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let let_above_unit =
  let open! TDSL.O in
    let b =
      ((TDSL.param ?more_label:None ?value:None ?values:None ?param_init:None
          "b")
         ~output_dims:([%ocaml.error
                         "ppx_ocannl %op: the inline declaration { b } is created where the enclosing () is applied (without a unit parameter: when the function is defined), outside the let that binds n. Bind n before the unit parameter -- fun ~n () ... -- or outside %op"]))
        () in
    let n = 3 in fun () x -> (+) ?label:(Some ["let_above_unit"]) x b
let field_match_case =
  let open! TDSL.O in
    fun ~dims () ->
      let b =
        ((TDSL.param ?more_label:None ?value:None ?values:None
            ?param_init:None "b")
           ~output_dims:([%ocaml.error
                           "ppx_ocannl %op: the inline declaration { b } is created where the enclosing () is applied (without a unit parameter: when the function is defined), outside the match case that binds n. Bind n before the unit parameter -- fun ~n () ... -- or outside %op"]))
          () in
      let __ocannl_body x =
        match dims with
        | n::_ -> (+) ?label:(Some ["field_match_case"]) x b
        | [] -> x in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"field_match_case" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let field_function_case =
  let open! TDSL.O in
    fun ~dims () ->
      let b =
        ((TDSL.param ?more_label:None ?value:None ?values:None
            ?param_init:None "b")
           ~output_dims:([%ocaml.error
                           "ppx_ocannl %op: the inline declaration { b } is created where the enclosing () is applied (without a unit parameter: when the function is defined), outside the function case that binds n. Bind n before the unit parameter -- fun ~n () ... -- or outside %op"]))
          () in
      let __ocannl_body x =
        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
          (fun () ->
             List.fold dims ~init:x
               ~f:(fun x -> function | n -> (+) ?label:None x b)) in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"field_function_case" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let field_for_loop =
  let open! TDSL.O in
    fun () ->
      let b =
        ((TDSL.param ?more_label:None ?value:None ?values:None
            ?param_init:None "b")
           ~output_dims:([%ocaml.error
                           "ppx_ocannl %op: the inline declaration { b } is created where the enclosing () is applied (without a unit parameter: when the function is defined), outside the for loop that binds n. Bind n before the unit parameter -- fun ~n () ... -- or outside %op"]))
          () in
      let __ocannl_body x =
        for n = 1 to 2 do
          Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
            (fun () -> ignore ((+) ?label:None x b))
        done;
        x in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"field_for_loop" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let let_unnamed =
  let open! TDSL.O in
    fun ~hid_dim () ->
      let b =
        ((TDSL.param ?more_label:None ?value:None ?values:None
            ?param_init:None "b") ~output_dims:[hid_dim]) () in
      let __ocannl_body x =
        let n = 2 * hid_dim in
        let y = (+) ?label:(Some ["y"]) x b in
        (+) ?label:(Some ["let_unnamed"]) y (TDSL.O.(!..) n) in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"let_unnamed" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let let_in_field =
  let open! TDSL.O in
    fun () ->
      let b =
        ((TDSL.param ?more_label:None ?value:None ?values:None
            ?param_init:None "b") ~output_dims:(let n = 3 in [n])) () in
      let __ocannl_body x = (+) ?label:(Some ["let_in_field"]) x b in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"let_in_field" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let spec_stride =
  let open! TDSL.O in
    [%ocaml.error
      "ppx_ocannl %op: the unlabelled parameter stride is taken for a tensor, but the einsum spec \"stride*o<+k; k => o\" reads it as an integer. Label it (~stride), or bind it before a unit parameter: fun stride () ..."]
let spec_dilation =
  let open! TDSL.O in
    [%ocaml.error
      "ppx_ocannl %op: the unlabelled parameter dil is taken for a tensor, but the einsum spec \"o<+dil*k; k => o\" reads it as an integer. Label it (~dil), or bind it before a unit parameter: fun dil () ..."]
let embedded_float =
  let open! TDSL.O in
    [%ocaml.error
      "ppx_ocannl %op: the unlabelled parameter scale is taken for a tensor, but it is the float that !. embeds. Label it (~scale), or bind it before a unit parameter: fun scale () ..."]
let embedded_int =
  let open! TDSL.O in
    [%ocaml.error
      "ppx_ocannl %op: the unlabelled parameter count is taken for a tensor, but it is the integer that !.. embeds. Label it (~count), or bind it before a unit parameter: fun count () ..."]
let embedded_bits =
  let open! TDSL.O in
    [%ocaml.error
      "ppx_ocannl %op: the unlabelled parameter n is taken for a tensor, but it is the int64 that !% embeds. Label it (~n), or bind it before a unit parameter: fun n () ..."]
let embedded_bits_after_unit =
  let open! TDSL.O in
    fun () ->
      [%ocaml.error
        "ppx_ocannl %op: the unlabelled parameter n is taken for a tensor, but it is the int64 that !% embeds. Label it (~n), or bind it before a unit parameter: fun n () ..."]
let embedded_piped =
  let open! TDSL.O in
    [%ocaml.error
      "ppx_ocannl %op: the unlabelled parameter n is taken for a tensor, but it is the int64 that !% embeds. Label it (~n), or bind it before a unit parameter: fun n () ..."]
let embedded_qualified =
  let open! TDSL.O in
    [%ocaml.error
      "ppx_ocannl %op: the unlabelled parameter scale is taken for a tensor, but it is the float that !. embeds. Label it (~scale), or bind it before a unit parameter: fun scale () ..."]
let float_exponent =
  let open! TDSL.O in
    [%ocaml.error
      "ppx_ocannl %op: the unlabelled parameter n is taken for a tensor, but it is the float exponent of **.. Label it (~n), or bind it before a unit parameter: fun n () ..."]
let stride_after_unit =
  let open! TDSL.O in
    fun () ->
      let kernel =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:None "kernel") () in
      [%ocaml.error
        "ppx_ocannl %op: the unlabelled parameter stride is taken for a tensor, but the einsum spec \"stride*o<+k; k => o\" reads it as an integer. Label it (~stride), or bind it before a unit parameter: fun stride () ..."]
let exponent_rebound =
  let open! TDSL.O in
    let __ocannl_body n x =
      let pow n = TDSL.O.( **. ) ?label:(Some ["pow"]) x n in
      (+) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["exponent_rebound"];
                            (n.Tensor.value).Ir.Tnode.label;
                            (x.Tensor.value).Ir.Tnode.label]))
        (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__ (fun () -> pow 2.0)) n in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"exponent_rebound" ~arity:2
        (function | n::x::[] -> __ocannl_body n x | _ -> assert false) in
    fun n x ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [n; x]
        (fun () -> __ocannl_body n x)
let stride_unschemed =
  let open! TDSL.O in
    fun () ->
      let kernel =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:None "kernel") () in
      fun stride x ->
        TDSL.O.einsum ?label:(Some ["stride_unschemed"])
          ~spec_source:"stride*o<+k; k => o"
          (Stdlib.String.concat ""
             [Stdlib.Int.to_string stride;
             "*";
             "o";
             "<";
             "+";
             "k";
             "; ";
             "k";
             " => ";
             "o"]) x kernel
let own_exponent =
  let open! TDSL.O in
    let __ocannl_body n x =
      let ( **. ) a b = (-) ?label:(Some ["**."]) a b in
      (+) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["own_exponent"];
                            (n.Tensor.value).Ir.Tnode.label;
                            (x.Tensor.value).Ir.Tnode.label]))
        x (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__ (fun () -> x **. n)) in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"own_exponent" ~arity:2
        (function | n::x::[] -> __ocannl_body n x | _ -> assert false) in
    fun n x ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [n; x]
        (fun () -> __ocannl_body n x)
let own_embedding =
  let open! TDSL.O in
    fun ~embed:(!.) n x ->
      ( *.
        ) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["own_embedding"];
                            (n.Tensor.value).Ir.Tnode.label;
                            (x.Tensor.value).Ir.Tnode.label]))
        x (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__ (fun () -> !. n))
let own_embedding_bits =
  let open! TDSL.O in
    fun ~embed:(!%) n x ->
      ( *.
        ) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["own_embedding_bits"];
                            (n.Tensor.value).Ir.Tnode.label;
                            (x.Tensor.value).Ir.Tnode.label]))
        x ((!%) ?label:None n)
let own_embedding_piped =
  let open! TDSL.O in
    fun ~embed:(!..) n x ->
      ( *.
        ) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["own_embedding_piped"];
                            (n.Tensor.value).Ir.Tnode.label;
                            (x.Tensor.value).Ir.Tnode.label]))
        x
        (let __x = n in
         Tensor.Scheme.For_ppx.at_site Stdlib.__POS__ (fun () -> !.. __x))
let own_pipeline_embedding =
  let open! TDSL.O in
    fun ~pipe:(|>) n x ->
      ( *.
        ) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list
                               ["own_pipeline_embedding"];
                            (n.Tensor.value).Ir.Tnode.label;
                            (x.Tensor.value).Ir.Tnode.label]))
        x
        (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
           (fun () -> n |> ((!..) ?label:None)))
let own_operator_elsewhere =
  let open! TDSL.O in
    [%ocaml.error
      "ppx_ocannl %op: the unlabelled parameter n is taken for a tensor, but it is the float exponent of **.. Label it (~n), or bind it before a unit parameter: fun n () ..."]
let named_einsum =
  let open! TDSL.O in
    [%ocaml.error
      "ppx_ocannl %op: the unlabelled parameter stride is taken for a tensor, but the einsum spec \"stride*o<+k; k => o\" reads it as an integer. Label it (~stride), or bind it before a unit parameter: fun stride () ..."]
let named_einsum1 =
  let open! TDSL.O in
    [%ocaml.error
      "ppx_ocannl %op: the unlabelled parameter stride is taken for a tensor, but the einsum spec \"stride*o => o\" reads it as an integer. Label it (~stride), or bind it before a unit parameter: fun stride () ..."]
let named_outer_sum =
  let open! TDSL.O in
    [%ocaml.error
      "ppx_ocannl %op: the unlabelled parameter dil is taken for a tensor, but the einsum spec \"o<+dil*k; k => o\" reads it as an integer. Label it (~dil), or bind it before a unit parameter: fun dil () ..."]
let named_tropical =
  let open! TDSL.O in
    [%ocaml.error
      "ppx_ocannl %op: the unlabelled parameter stride is taken for a tensor, but the einsum spec \"stride*o<+k; k => o\" reads it as an integer. Label it (~stride), or bind it before a unit parameter: fun stride () ..."]
let named_einmax1 =
  let open! TDSL.O in
    [%ocaml.error
      "ppx_ocannl %op: the unlabelled parameter stride is taken for a tensor, but the einsum spec \"stride*o => o\" reads it as an integer. Label it (~stride), or bind it before a unit parameter: fun stride () ..."]
let named_concat =
  let open! TDSL.O in
    [%ocaml.error
      "ppx_ocannl %op: the unlabelled parameter stride is taken for a tensor, but the einsum spec \"stride*a; b => a^b\" reads it as an integer. Label it (~stride), or bind it before a unit parameter: fun stride () ..."]
let named_concat_sum =
  let open! TDSL.O in
    [%ocaml.error
      "ppx_ocannl %op: the unlabelled parameter stride is taken for a tensor, but the einsum spec \"stride*a; b => a^b\" reads it as an integer. Label it (~stride), or bind it before a unit parameter: fun stride () ..."]
let float_of_int_module =
  let open! TDSL.O in
    [%ocaml.error
      "ppx_ocannl %op: the unlabelled parameter n is taken for a tensor, but it is the integer that Float.of_int converts. Label it (~n), or bind it before a unit parameter: fun n () ..."]
let float_of_int_stdlib =
  let open! TDSL.O in
    [%ocaml.error
      "ppx_ocannl %op: the unlabelled parameter n is taken for a tensor, but it is the integer that float_of_int converts. Label it (~n), or bind it before a unit parameter: fun n () ..."]
let int_to_float =
  let open! TDSL.O in
    [%ocaml.error
      "ppx_ocannl %op: the unlabelled parameter n is taken for a tensor, but it is the integer that Int.to_float converts. Label it (~n), or bind it before a unit parameter: fun n () ..."]
let named_after_unit =
  let open! TDSL.O in
    fun () ->
      [%ocaml.error
        "ppx_ocannl %op: the unlabelled parameter stride is taken for a tensor, but the einsum spec \"stride*o => o\" reads it as an integer. Label it (~stride), or bind it before a unit parameter: fun stride () ..."]
let conversion_after_unit =
  let open! TDSL.O in
    fun () ->
      [%ocaml.error
        "ppx_ocannl %op: the unlabelled parameter n is taken for a tensor, but it is the integer that Float.of_int converts. Label it (~n), or bind it before a unit parameter: fun n () ..."]
let named_labelled =
  let open! TDSL.O in
    fun ~stride x ->
      einsum1 ~spec_source:"stride*o => o"
        (Stdlib.String.concat ""
           [Stdlib.Int.to_string stride; "*"; "o"; " => "; "o"]) x
let named_before_unit =
  let open! TDSL.O in
    fun stride () ->
      let __ocannl_body x =
        einsum1 ~spec_source:"stride*o => o"
          (Stdlib.String.concat ""
             [Stdlib.Int.to_string stride; "*"; "o"; " => "; "o"]) x in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"named_before_unit" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let named_unschemed =
  let open! TDSL.O in
    fun () ->
      fun stride x ->
        einsum1 ~spec_source:"stride*o => o"
          (Stdlib.String.concat ""
             [Stdlib.Int.to_string stride; "*"; "o"; " => "; "o"]) x
let named_axis_label =
  let open! TDSL.O in
    let __ocannl_body o x =
      (+) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["named_axis_label"];
                            (o.Tensor.value).Ir.Tnode.label;
                            (x.Tensor.value).Ir.Tnode.label]))
        (einsum1 "2*o => o" x) o in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"named_axis_label" ~arity:2
        (function | o::x::[] -> __ocannl_body o x | _ -> assert false) in
    fun o x ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [o; x]
        (fun () -> __ocannl_body o x)
let named_no_identifier =
  let open! TDSL.O in
    let __ocannl_body x = einsum1 "o => o" x in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"named_no_identifier" ~arity:1
        (function | x::[] -> __ocannl_body x | _ -> assert false) in
    fun x ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
        (fun () -> __ocannl_body x)
let conversion_in_oc =
  let open! TDSL.O in
    let __ocannl_body n x =
      ( *.
        ) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["conversion_in_oc"];
                            (n.Tensor.value).Ir.Tnode.label;
                            (x.Tensor.value).Ir.Tnode.label]))
        x (TDSL.O.(!.) (Float.of_int n)) in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"conversion_in_oc" ~arity:2
        (function | n::x::[] -> __ocannl_body n x | _ -> assert false) in
    fun n x ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [n; x]
        (fun () -> __ocannl_body n x)
let conversion_qualified =
  let open! TDSL.O in
    let __ocannl_body n x =
      ( *.
        ) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["conversion_qualified"];
                            (n.Tensor.value).Ir.Tnode.label;
                            (x.Tensor.value).Ir.Tnode.label]))
        x (TDSL.O.(!.) (Stdlib.Float.of_int n)) in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"conversion_qualified" ~arity:2
        (function | n::x::[] -> __ocannl_body n x | _ -> assert false) in
    fun n x ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [n; x]
        (fun () -> __ocannl_body n x)
let forwarded =
  let open! TDSL.O in
    let __ocannl_body n x =
      ( *.
        ) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["forwarded"];
                            (n.Tensor.value).Ir.Tnode.label;
                            (x.Tensor.value).Ir.Tnode.label]))
        x (TDSL.O.(!.) (Float.of_string (Int.to_string n))) in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"forwarded" ~arity:2
        (function | n::x::[] -> __ocannl_body n x | _ -> assert false) in
    fun n x ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [n; x]
        (fun () -> __ocannl_body n x)
let own_power_in_declaration =
  let open! TDSL.O in
    fun () ->
      let p =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          ([%ocaml.error
                             "ppx_ocannl %op: the inline declaration { p } is created where the enclosing () is applied (without a unit parameter: when the function is defined), outside the let that binds **.. Bind **. before the unit parameter -- fun ~f:( **. ) () ..."]))
           "p") () in
      let __ocannl_body x =
        let ( **. ) a _ = relu ?label:(Some ["**."]) a in
        (+) ?label:(Some ["own_power_in_declaration"]) x p in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"own_power_in_declaration"
          ~arity:1 (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let own_embedding_in_declaration =
  let open! TDSL.O in
    fun () ->
      let q =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          ([%ocaml.error
                             "ppx_ocannl %op: the inline declaration { q } is created where the enclosing () is applied (without a unit parameter: when the function is defined), outside the let that binds !.. Bind !. before the unit parameter -- fun ~f:( !. ) () ..."]))
           "q") () in
      let __ocannl_body x =
        let (!.) _ = x in
        (+) ?label:(Some ["own_embedding_in_declaration"]) x q in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"own_embedding_in_declaration"
          ~arity:1 (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let field_try_case =
  let open! TDSL.O in
    fun () ->
      let caught =
        ((TDSL.param ?more_label:None ?value:None ?values:None
            ?param_init:None "caught")
           ~label:([%ocaml.error
                     "ppx_ocannl %op: the inline declaration { caught } is created where the enclosing () is applied (without a unit parameter: when the function is defined), outside the try case that binds n. Bind n before the unit parameter -- fun ~n () ... -- or outside %op"]))
          () in
      let __ocannl_body x =
        try x
        with | Failure n -> (+) ?label:(Some ["field_try_case"]) x caught in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"field_try_case" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let field_letop =
  let open! TDSL.O in
    fun () ->
      let first =
        ((TDSL.param ?more_label:None ?value:None ?values:None
            ?param_init:None "first")
           ~output_dims:([%ocaml.error
                           "ppx_ocannl %op: the inline declaration { first } is created where the enclosing () is applied (without a unit parameter: when the function is defined), outside the let operator that binds n. Bind n before the unit parameter -- fun ~n () ... -- or outside %op"]))
          () in
      let second =
        ((TDSL.param ?more_label:None ?value:None ?values:None
            ?param_init:None "second")
           ~output_dims:([%ocaml.error
                           "ppx_ocannl %op: the inline declaration { second } is created where the enclosing () is applied (without a unit parameter: when the function is defined), outside the let operator that binds m. Bind m before the unit parameter -- fun ~m () ... -- or outside %op"]))
          () in
      let __ocannl_body x =
        let* n = 3
        and* m = 4 in
        (+) ?label:(Some ["field_letop"]) ((+) ?label:None x first) second in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"field_letop" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let number_let_rhs =
  let open! TDSL.O in
    fun n () ->
      let w =
        (TDSL.param ?more_label:None
           ?value:(Some
                     ([%ocaml.error
                        "ppx_ocannl %op: the inline declaration { w } is created where the enclosing () is applied (without a unit parameter: when the function is defined), outside the let that binds n. Bind n before the unit parameter -- fun ~n () ... -- or outside %op"]))
           ?values:None ?param_init:None "w") () in
      let __ocannl_body x =
        let n = Int.succ n in ( * ) ?label:(Some ["number_let_rhs"]) w x in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"number_let_rhs" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let init_let_rhs =
  let open! TDSL.O in
    fun n () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          ([%ocaml.error
                             "ppx_ocannl %op: the inline declaration { w } is created where the enclosing () is applied (without a unit parameter: when the function is defined), outside the let that binds n. Bind n before the unit parameter -- fun ~n () ... -- or outside %op"]))
           "w") () in
      let __ocannl_body x =
        let n = Int.succ n in ( * ) ?label:(Some ["init_let_rhs"]) w x in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"init_let_rhs" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let number_beside_object =
  let open! TDSL.O in
    fun () ->
      let w =
        (TDSL.param ?more_label:None
           ?value:(Some
                     ([%ocaml.error
                        "ppx_ocannl %op: the inline declaration { w } is created where the enclosing () is applied (without a unit parameter: when the function is defined), outside the let that binds n. Bind n before the unit parameter -- fun ~n () ... -- or outside %op"]))
           ?values:None ?param_init:None "w") () in
      let __ocannl_body x =
        let n = 3 in
        (+) ?label:(Some ["number_beside_object"]) (( * ) ?label:None w x)
          (TDSL.O.(!..) n) in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"number_beside_object" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let number_in_val_rhs =
  let open! TDSL.O in
    fun () ->
      let w =
        (TDSL.param ?more_label:None
           ?value:(Some
                     ([%ocaml.error
                        "ppx_ocannl %op: the inline declaration { w } is created where the enclosing () is applied (without a unit parameter: when the function is defined), outside the let that binds n. Bind n before the unit parameter -- fun ~n () ... -- or outside %op"]))
           ?values:None ?param_init:None "w") () in
      let __ocannl_body x =
        let n = 3 in
        (+) ?label:(Some ["number_in_val_rhs"]) (( * ) ?label:None w x)
          (TDSL.O.(!..) n) in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"number_in_val_rhs" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let number_before_val =
  let open! TDSL.O in
    fun n () ->
      let w =
        (TDSL.param ?more_label:None
           ?value:(Some
                     ([%ocaml.error
                        "ppx_ocannl %op: the inline declaration { w } is created where the enclosing () is applied (without a unit parameter: when the function is defined), outside the let that binds n. Bind n before the unit parameter -- fun ~n () ... -- or outside %op"]))
           ?values:None ?param_init:None "w") () in
      let __ocannl_body x =
        let n = Int.succ n in
        (+) ?label:(Some ["number_before_val"]) (( * ) ?label:None w x)
          (TDSL.O.(!..) n) in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"number_before_val" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let number_initializer_before_val =
  let open! TDSL.O in
    fun n () ->
      let w =
        (TDSL.param ?more_label:None
           ?value:(Some
                     ([%ocaml.error
                        "ppx_ocannl %op: the inline declaration { w } is created where the enclosing () is applied (without a unit parameter: when the function is defined), outside the let that binds n. Bind n before the unit parameter -- fun ~n () ... -- or outside %op"]))
           ?values:None ?param_init:None "w") () in
      let __ocannl_body x =
        let n = Int.succ n in
        (+) ?label:(Some ["number_initializer_before_val"])
          (( * ) ?label:None w x) (TDSL.O.(!..) n) in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"number_initializer_before_val"
          ~arity:1 (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
class initializer_parent = object val n = 2 end
let number_in_inherited_method =
  let open! TDSL.O in
    fun () ->
      let w =
        (TDSL.param ?more_label:None
           ?value:(Some
                     ([%ocaml.error
                        "ppx_ocannl %op: the inline declaration { w } is created where the enclosing () is applied (without a unit parameter: when the function is defined), outside the let that binds n. Bind n before the unit parameter -- fun ~n () ... -- or outside %op"]))
           ?values:None ?param_init:None "w") () in
      let __ocannl_body x =
        let n = 3 in
        (+) ?label:(Some ["number_in_inherited_method"])
          (( * ) ?label:None w x) (TDSL.O.(!..) n) in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"number_in_inherited_method"
          ~arity:1 (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
class alias_parent = object method value = 7 end
let number_without_inherited_alias =
  let open! TDSL.O in
    fun () ->
      let w =
        (TDSL.param ?more_label:None
           ?value:(Some
                     ([%ocaml.error
                        "ppx_ocannl %op: the inline declaration { w } is created where the enclosing () is applied (without a unit parameter: when the function is defined), outside the let that binds parent. Bind parent before the unit parameter -- fun ~parent () ... -- or outside %op"]))
           ?values:None ?param_init:None "w") () in
      let __ocannl_body x =
        let parent = object method value = 41 end in
        (+) ?label:(Some ["number_without_inherited_alias"])
          (( * ) ?label:None w x) (TDSL.O.(!..) parent#value) in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"number_without_inherited_alias"
          ~arity:1 (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let number_before_inherited_alias =
  let open! TDSL.O in
    fun () ->
      let w =
        (TDSL.param ?more_label:None
           ?value:(Some
                     ([%ocaml.error
                        "ppx_ocannl %op: the inline declaration { w } is created where the enclosing () is applied (without a unit parameter: when the function is defined), outside the let that binds parent. Bind parent before the unit parameter -- fun ~parent () ... -- or outside %op"]))
           ?values:None ?param_init:None "w") () in
      let __ocannl_body x =
        let parent = object method value = 41 end in
        (+) ?label:(Some ["number_before_inherited_alias"])
          (( * ) ?label:None w x) (TDSL.O.(!..) parent#value) in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"number_before_inherited_alias"
          ~arity:1 (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let number_default_earlier_param =
  let open! TDSL.O in
    fun () ->
      let w =
        (TDSL.param ?more_label:None
           ?value:(Some
                     (Stdlib.Float.of_int
                        ((fun n ?(scale= n) () -> scale) 2 ()))) ?values:None
           ?param_init:None "w") () in
      let __ocannl_body x =
        let n = 3 in
        (+) ?label:(Some ["number_default_earlier_param"])
          (( * ) ?label:None w x) (TDSL.O.(!..) n) in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"number_default_earlier_param"
          ~arity:1 (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let number_default_own_param =
  let open! TDSL.O in
    fun () ->
      let w =
        (TDSL.param ?more_label:None
           ?value:(Some
                     ([%ocaml.error
                        "ppx_ocannl %op: the inline declaration { w } is created where the enclosing () is applied (without a unit parameter: when the function is defined), outside the let that binds n. Bind n before the unit parameter -- fun ~n () ... -- or outside %op"]))
           ?values:None ?param_init:None "w") () in
      let __ocannl_body x =
        let n = 3 in
        (+) ?label:(Some ["number_default_own_param"])
          (( * ) ?label:None w x) (TDSL.O.(!..) n) in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"number_default_own_param"
          ~arity:1 (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let number_guard_case_param =
  let open! TDSL.O in
    fun () ->
      let w =
        (TDSL.param ?more_label:None
           ?value:(Some
                     (Stdlib.Float.of_int
                        (match Some 2 with | Some n when n > 0 -> n | _ -> 1)))
           ?values:None ?param_init:None "w") () in
      let __ocannl_body x =
        let n = 3 in
        (+) ?label:(Some ["number_guard_case_param"]) (( * ) ?label:None w x)
          (TDSL.O.(!..) n) in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"number_guard_case_param"
          ~arity:1 (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let number_guard_free_param =
  let open! TDSL.O in
    fun () ->
      let w =
        (TDSL.param ?more_label:None
           ?value:(Some
                     ([%ocaml.error
                        "ppx_ocannl %op: the inline declaration { w } is created where the enclosing () is applied (without a unit parameter: when the function is defined), outside the let that binds n. Bind n before the unit parameter -- fun ~n () ... -- or outside %op"]))
           ?values:None ?param_init:None "w") () in
      let __ocannl_body x =
        let n = 3 in
        (+) ?label:(Some ["number_guard_free_param"]) (( * ) ?label:None w x)
          (TDSL.O.(!..) n) in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"number_guard_free_param"
          ~arity:1 (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let bits_initializer =
  let open! TDSL.O in
    fun ~bits () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          ([%ocaml.error
                             "ppx_ocannl %op: !% embeds raw bits as a tensor and cannot initialize the inline declaration { w }. Embed a number with !. (a float) or !.. (an integer)"]))
           "w") () in
      let __ocannl_body x = ( * ) ?label:(Some ["bits_initializer"]) w x in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"bits_initializer" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let bits_initializer_open =
  let open! TDSL.O in
    fun ~bits () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          (let open Int64 in
                             [%ocaml.error
                               "ppx_ocannl %op: !% embeds raw bits as a tensor and cannot initialize the inline declaration { w }. Embed a number with !. (a float) or !.. (an integer)"]))
           "w") () in
      let __ocannl_body x = ( * ) ?label:(Some ["bits_initializer_open"]) w x in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"bits_initializer_open" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let bits_initializer_let =
  let open! TDSL.O in
    fun ~bits () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          (let b = bits in
                           ();
                           [%ocaml.error
                             "ppx_ocannl %op: !% embeds raw bits as a tensor and cannot initialize the inline declaration { w }. Embed a number with !. (a float) or !.. (an integer)"]))
           "w") () in
      let __ocannl_body x = ( * ) ?label:(Some ["bits_initializer_let"]) w x in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"bits_initializer_let" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let bits_initializer_if =
  let open! TDSL.O in
    fun ~flag ~bits () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          (if flag
                           then
                             [%ocaml.error
                               "ppx_ocannl %op: !% embeds raw bits as a tensor and cannot initialize the inline declaration { w }. Embed a number with !. (a float) or !.. (an integer)"]
                           else
                             [%ocaml.error
                               "ppx_ocannl %op: !% embeds raw bits as a tensor and cannot initialize the inline declaration { w }. Embed a number with !. (a float) or !.. (an integer)"]))
           "w") () in
      let __ocannl_body x = ( * ) ?label:(Some ["bits_initializer_if"]) w x in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"bits_initializer_if" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let bits_initializer_match =
  let open! TDSL.O in
    fun ~opt ~bits () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          (match opt with
                           | Some b ->
                               [%ocaml.error
                                 "ppx_ocannl %op: !% embeds raw bits as a tensor and cannot initialize the inline declaration { w }. Embed a number with !. (a float) or !.. (an integer)"]
                           | None ->
                               [%ocaml.error
                                 "ppx_ocannl %op: !% embeds raw bits as a tensor and cannot initialize the inline declaration { w }. Embed a number with !. (a float) or !.. (an integer)"]))
           "w") () in
      let __ocannl_body x =
        ( * ) ?label:(Some ["bits_initializer_match"]) w x in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"bits_initializer_match" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let bits_initializer_try =
  let open! TDSL.O in
    fun ~bits () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          (try
                             [%ocaml.error
                               "ppx_ocannl %op: !% embeds raw bits as a tensor and cannot initialize the inline declaration { w }. Embed a number with !. (a float) or !.. (an integer)"]
                           with
                           | _ ->
                               [%ocaml.error
                                 "ppx_ocannl %op: !% embeds raw bits as a tensor and cannot initialize the inline declaration { w }. Embed a number with !. (a float) or !.. (an integer)"]))
           "w") () in
      let __ocannl_body x = ( * ) ?label:(Some ["bits_initializer_try"]) w x in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"bits_initializer_try" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let bits_initializer_local =
  let open! TDSL.O in
    fun ~bits () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          (let module M = Int64 in
                             let exception E  in
                               [%ocaml.error
                                 "ppx_ocannl %op: !% embeds raw bits as a tensor and cannot initialize the inline declaration { w }. Embed a number with !. (a float) or !.. (an integer)"]))
           "w") () in
      let __ocannl_body x =
        ( * ) ?label:(Some ["bits_initializer_local"]) w x in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"bits_initializer_local" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let binding_label_after_unit =
  let open! TDSL.O in
    [%ocaml.error
      "ppx_ocannl %op: a ~binding_label parameter must come before the unit parameter (), where the result's label is fixed"]
let binding_label_rebound =
  let open! TDSL.O in
    [%ocaml.error
      "ppx_ocannl %op: a parameter after ~binding_label rebinds binding_label, which the result's label reads; rename one of them"]
let binding_label_rebound_no_unit =
  let open! TDSL.O in
    [%ocaml.error
      "ppx_ocannl %op: a parameter after ~binding_label rebinds binding_label, which the result's label reads; rename one of them"]
let binding_label_operand_rebound =
  let open! TDSL.O in
    [%ocaml.error
      "ppx_ocannl %op: a parameter after ~binding_label rebinds p, which the result's label reads; rename one of them"]
let binding_label_operand_rebound_no_unit =
  let open! TDSL.O in
    [%ocaml.error
      "ppx_ocannl %op: a parameter after ~binding_label rebinds p, which the result's label reads; rename one of them"]
let binding_label_operand_rebound_late =
  let open! TDSL.O in
    [%ocaml.error
      "ppx_ocannl %op: a ~binding_label parameter must come before the unit parameter (), where the result's label is fixed"]
let binding_label_returned =
  let open! TDSL.O in
    [%ocaml.error
      "ppx_ocannl %op: a ~binding_label parameter must come before the unit parameter (), where the result's label is fixed"]
let binding_label_returned_own_operator =
  let open! TDSL.O in
    fun () ->
      let (!..) t = neg ?label:(Some ["!.."]) t in
      let __ocannl_body ~binding_label:b x =
        (+) ?label:(Some ["binding_label_returned_own_operator"]) x
          (let __x = ( *. ) ?label:None b (TDSL.number ?label:None 2.0) in
           Tensor.Scheme.For_ppx.at_site Stdlib.__POS__ (fun () -> !.. __x)) in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure
          ~name:"binding_label_returned_own_operator" ~arity:2
          (function
           | b::x::[] -> __ocannl_body ~binding_label:b x
           | _ -> assert false) in
      fun ~binding_label:b x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [b; x]
          (fun () -> __ocannl_body ~binding_label:b x)
let binding_label_returned_own_parameter =
  let open! TDSL.O in
    fun () ->
      fun ~embed:(!..) ~binding_label:b x ->
        (+) ?label:(Some ["binding_label_returned_own_parameter"]) x
          (let __x = ( *. ) ?label:None b (TDSL.number ?label:None 2.0) in
           Tensor.Scheme.For_ppx.at_site Stdlib.__POS__ (fun () -> !.. __x))
let binding_label_returned_reopened =
  let open! TDSL.O in
    [%ocaml.error
      "ppx_ocannl %op: a ~binding_label parameter must come before the unit parameter (), where the result's label is fixed"]
let binding_label_returned_cases =
  let open! TDSL.O in
    [%ocaml.error
      "ppx_ocannl %op: a ~binding_label parameter must come before the unit parameter (), where the result's label is fixed"]
let shadowed_parameter =
  let open! TDSL.O in
    fun uniform () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          (([%ocaml.error
                              "ppx_ocannl %op: the initializer of { w } calls uniform, which stands for the DSL's function there and not for the parameter uniform. To call your own, escape the whole initializer: { w = [%oc uniform ()] }. To call the DSL's, rename your own"])
                             ())) "w") () in
      let __ocannl_body x = ( * ) ?label:(Some ["shadowed_parameter"]) w x in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"shadowed_parameter" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let shadowed_labelled =
  let open! TDSL.O in
    fun ~uniform_at () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          (([%ocaml.error
                              "ppx_ocannl %op: the initializer of { w } calls uniform_at, which stands for the DSL's function there and not for the parameter uniform_at. To call your own, escape the whole initializer: { w = [%oc ...] }. Nothing in it is translated: prefix the DSL's functions with NTDSL, embed numbers with ( !. ) or ( !.. ), and build a spec with runtime sizes as a string. To call the DSL's, rename your own"])
                             2.0 ())) "w") () in
      let __ocannl_body x = ( * ) ?label:(Some ["shadowed_labelled"]) w x in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"shadowed_labelled" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let shadowed_no_unit =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some
                        ([%ocaml.error
                           "ppx_ocannl %op: the initializer of { w } calls uniform, which stands for the DSL's function there and not for the parameter uniform. To call your own, bind it before a unit parameter -- fun ~uniform () ... -- and escape the whole initializer: { w = [%oc uniform ()] }. To call the DSL's, rename your own"]))
         "w") () in
    fun ~uniform x ->
      ( *
        ) ?node_label:(Some
                         (Ir.Tnode.Label.concat
                            [Ir.Tnode.Label.of_list ["shadowed_no_unit"];
                            (x.Tensor.value).Ir.Tnode.label]))
        w x
let shadowed_nested =
  let open! TDSL.O in
    fun () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          ([%ocaml.error
                             "ppx_ocannl %op: the initializer of { w } calls uniform, which stands for the DSL's function there and not for the parameter uniform. To call your own, bind it before a unit parameter -- fun ~uniform () ... -- and escape the whole initializer: { w = [%oc uniform ()] }. To call the DSL's, rename your own"]))
           "w") () in
      let __ocannl_body x =
        let layer uniform y = ( * ) ?label:(Some ["layer"]) w y in
        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
          (fun () -> layer NTDSL.uniform x) in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"shadowed_nested" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let shadowed_let =
  let open! TDSL.O in
    fun () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          ([%ocaml.error
                             "ppx_ocannl %op: the initializer of { w } calls uniform, which stands for the DSL's function there and not for the uniform that the let binds. To call your own, bind it before a unit parameter -- fun ~uniform () ... -- and escape the whole initializer: { w = [%oc uniform ()] }. To call the DSL's, rename your own"]))
           "w") () in
      let __ocannl_body x =
        let uniform = NTDSL.uniform1 in
        ( * ) ?label:(Some ["shadowed_let"]) w x in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"shadowed_let" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let shadowed_case =
  let open! TDSL.O in
    fun ~init () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          ([%ocaml.error
                             "ppx_ocannl %op: the initializer of { w } calls uniform, which stands for the DSL's function there and not for the uniform that the match case binds. To call your own, bind it before a unit parameter -- fun ~uniform () ... -- and escape the whole initializer: { w = [%oc uniform ()] }. To call the DSL's, rename your own"]))
           "w") () in
      let __ocannl_body x =
        match init with
        | Some uniform -> ( * ) ?label:(Some ["shadowed_case"]) w x
        | None -> x in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"shadowed_case" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let shadowed_primitive =
  let open! TDSL.O in
    fun add a b () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          (([%ocaml.error
                              "ppx_ocannl %op: the initializer of { w } calls add, which stands for the DSL's function there and not for the parameter add. To call your own, escape the whole initializer: { w = [%oc ...] }. Nothing in it is translated: prefix the DSL's functions with NTDSL, embed numbers with ( !. ) or ( !.. ), and build a spec with runtime sizes as a string. To call the DSL's, rename your own"])
                             a b)) "w") () in
      let __ocannl_body x = ( * ) ?label:(Some ["shadowed_primitive"]) w x in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"shadowed_primitive" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let shadowed_operator =
  let open! TDSL.O in
    fun (-) a b () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          (([%ocaml.error
                              "ppx_ocannl %op: the initializer of { w } calls -, which stands for the DSL's function there and not for the parameter -. To call your own, escape the whole initializer: { w = [%oc ...] }. Nothing in it is translated: prefix the DSL's functions with NTDSL, embed numbers with ( !. ) or ( !.. ), and build a spec with runtime sizes as a string. To call the DSL's, rename your own"])
                             a b)) "w") () in
      let __ocannl_body x = ( * ) ?label:(Some ["shadowed_operator"]) w x in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"shadowed_operator" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let shadowed_negation =
  let open! TDSL.O in
    fun (~-) a () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          (([%ocaml.error
                              "ppx_ocannl %op: the initializer of { w } calls ~-, which stands for the DSL's function there and not for the parameter ~-. To call your own, escape the whole initializer: { w = [%oc ...] }. Nothing in it is translated: prefix the DSL's functions with NTDSL, embed numbers with ( !. ) or ( !.. ), and build a spec with runtime sizes as a string. To call the DSL's, rename your own"])
                             a)) "w") () in
      let __ocannl_body x = ( * ) ?label:(Some ["shadowed_negation"]) w x in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"shadowed_negation" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let shadowed_slice =
  let open! TDSL.O in
    fun (@|) a i () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          (([%ocaml.error
                              "ppx_ocannl %op: the initializer of { w } calls @|, which stands for the DSL's function there and not for the parameter @|. To call your own, escape the whole initializer: { w = [%oc ...] }. Nothing in it is translated: prefix the DSL's functions with NTDSL, embed numbers with ( !. ) or ( !.. ), and build a spec with runtime sizes as a string. To call the DSL's, rename your own"])
                             i a)) "w") () in
      let __ocannl_body x = ( * ) ?label:(Some ["shadowed_slice"]) w x in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"shadowed_slice" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let shadowed_unknown =
  let open! TDSL.O in
    fun make_init () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          (([%ocaml.error
                              "ppx_ocannl %op: the initializer of { w } calls make_init, which stands for the DSL's function there and not for the parameter make_init. To call your own, escape the whole initializer: { w = [%oc ...] }. Nothing in it is translated: prefix the DSL's functions with NTDSL, embed numbers with ( !. ) or ( !.. ), and build a spec with runtime sizes as a string. To call the DSL's, rename your own"])
                             3 ())) "w") () in
      let __ocannl_body x = ( * ) ?label:(Some ["shadowed_unknown"]) w x in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"shadowed_unknown" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let shadowed_pipeline =
  let open! TDSL.O in
    fun sub a b () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          (let __x = a in
                           ([%ocaml.error
                              "ppx_ocannl %op: the initializer of { w } calls sub, which stands for the DSL's function there and not for the parameter sub. To call your own, escape the whole initializer: { w = [%oc ...] }. Nothing in it is translated: prefix the DSL's functions with NTDSL, embed numbers with ( !. ) or ( !.. ), and build a spec with runtime sizes as a string. To call the DSL's, rename your own"])
                             b __x)) "w") () in
      let __ocannl_body x = ( * ) ?label:(Some ["shadowed_pipeline"]) w x in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"shadowed_pipeline" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let shadowed_pair =
  let open! TDSL.O in
    fun add a b () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          (([%ocaml.error
                              "ppx_ocannl %op: the initializer of { w } calls add, which stands for the DSL's function there and not for the parameter add. To call your own, escape the whole initializer: { w = [%oc ...] }. Nothing in it is translated: prefix the DSL's functions with NTDSL, embed numbers with ( !. ) or ( !.. ), and build a spec with runtime sizes as a string. To call the DSL's, rename your own"])
                             a b)) "w") () in
      let __ocannl_body x = ( * ) ?label:(Some ["shadowed_pair"]) w x in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"shadowed_pair" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let shadowed_constrained =
  let open! TDSL.O in
    fun add a b () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          (([%ocaml.error
                              "ppx_ocannl %op: the initializer of { w } calls add, which stands for the DSL's function there and not for the parameter add. To call your own, escape the whole initializer: { w = [%oc ...] }. Nothing in it is translated: prefix the DSL's functions with NTDSL, embed numbers with ( !. ) or ( !.. ), and build a spec with runtime sizes as a string. To call the DSL's, rename your own"])
                             a b : _)) "w") () in
      let __ocannl_body x = ( * ) ?label:(Some ["shadowed_constrained"]) w x in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"shadowed_constrained" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let shadowed_constrained_late =
  let open! TDSL.O in
    fun a b () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          (([%ocaml.error
                              "ppx_ocannl %op: the initializer of { w } calls add, which stands for the DSL's function there and not for the parameter add. To call your own, bind it before a unit parameter -- fun ~add () ... -- and escape the whole initializer: { w = [%oc ...] }. Nothing in it is translated: prefix the DSL's functions with NTDSL, embed numbers with ( !. ) or ( !.. ), and build a spec with runtime sizes as a string. To call the DSL's, rename your own"])
                             a b : _)) "w") () in
      let __ocannl_body (add : Tensor.t) =
        (+) ?label:(Some ["shadowed_constrained_late"]) w add in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"shadowed_constrained_late"
          ~arity:1
          (function | add::[] -> __ocannl_body add | _ -> assert false) in
      fun add ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [add]
          (fun () -> __ocannl_body add)
let shadowed_constrained_head_late =
  let open! TDSL.O in
    fun a b () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          (([%ocaml.error
                              "ppx_ocannl %op: the initializer of { w } calls add, which stands for the DSL's function there and not for the parameter add. To call your own, bind it before a unit parameter -- fun ~add () ... -- and escape the whole initializer: { w = [%oc ...] }. Nothing in it is translated: prefix the DSL's functions with NTDSL, embed numbers with ( !. ) or ( !.. ), and build a spec with runtime sizes as a string. To call the DSL's, rename your own"] : 
                             _) a b)) "w") () in
      let __ocannl_body (add : Tensor.t) =
        (+) ?label:(Some ["shadowed_constrained_head_late"]) w add in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"shadowed_constrained_head_late"
          ~arity:1
          (function | add::[] -> __ocannl_body add | _ -> assert false) in
      fun add ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [add]
          (fun () -> __ocannl_body add)
let shadowed_branch =
  let open! TDSL.O in
    fun ~flag uniform () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          (if flag
                           then
                             ([%ocaml.error
                                "ppx_ocannl %op: the initializer of { w } calls uniform, which stands for the DSL's function there and not for the parameter uniform. To call your own, escape the whole initializer: { w = [%oc ...] }. Nothing in it is translated: prefix the DSL's functions with NTDSL, embed numbers with ( !. ) or ( !.. ), and build a spec with runtime sizes as a string. To call the DSL's, rename your own"])
                               ()
                           else NTDSL.uniform1 ())) "w") () in
      let __ocannl_body x = ( * ) ?label:(Some ["shadowed_branch"]) w x in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"shadowed_branch" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let shadowed_inner_escape =
  let open! TDSL.O in
    fun uniform () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          (let _unused = TDSL.number (Stdlib.Float.of_int 1) in
                           ([%ocaml.error
                              "ppx_ocannl %op: the initializer of { w } calls uniform, which stands for the DSL's function there and not for the parameter uniform. To call your own, escape the whole initializer: { w = [%oc ...] }. Nothing in it is translated: prefix the DSL's functions with NTDSL, embed numbers with ( !. ) or ( !.. ), and build a spec with runtime sizes as a string. To call the DSL's, rename your own"])
                             ())) "w") () in
      let __ocannl_body x = ( * ) ?label:(Some ["shadowed_inner_escape"]) w x in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"shadowed_inner_escape" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let shadowed_inner_power =
  let open! TDSL.O in
    fun a ( **. ) () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          (let _unused = TDSL.number (Stdlib.Float.of_int 1) in
                           ([%ocaml.error
                              "ppx_ocannl %op: the initializer of { w } calls **., which stands for the DSL's function there and not for the parameter **.. To call your own, escape the whole initializer: { w = [%oc ...] }. Nothing in it is translated: prefix the DSL's functions with NTDSL, embed numbers with ( !. ) or ( !.. ), and build a spec with runtime sizes as a string. To call the DSL's, rename your own"])
                             a 2.0)) "w") () in
      let __ocannl_body x = ( * ) ?label:(Some ["shadowed_inner_power"]) w x in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"shadowed_inner_power" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let shadowed_bare =
  let open! TDSL.O in
    fun relu () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          ([%ocaml.error
                             "ppx_ocannl %op: the initializer of { w } calls relu, which stands for the DSL's function there and not for the parameter relu. To call your own, escape the whole initializer: { w = [%oc ...] }. Nothing in it is translated: prefix the DSL's functions with NTDSL, embed numbers with ( !. ) or ( !.. ), and build a spec with runtime sizes as a string. To call the DSL's, rename your own"]))
           "w") () in
      let __ocannl_body x = ( * ) ?label:(Some ["shadowed_bare"]) w x in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"shadowed_bare" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let shadowed_bare_constrained =
  let open! TDSL.O in
    fun (+) () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          ([%ocaml.error
                             "ppx_ocannl %op: the initializer of { w } calls +, which stands for the DSL's function there and not for the parameter +. To call your own, escape the whole initializer: { w = [%oc ...] }. Nothing in it is translated: prefix the DSL's functions with NTDSL, embed numbers with ( !. ) or ( !.. ), and build a spec with runtime sizes as a string. To call the DSL's, rename your own"] : 
                          _)) "w") () in
      let __ocannl_body x =
        ( * ) ?label:(Some ["shadowed_bare_constrained"]) w x in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"shadowed_bare_constrained"
          ~arity:1 (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let shadowed_runtime_spec =
  let open! TDSL.O in
    fun ~stride einsum1 a () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          (([%ocaml.error
                              "ppx_ocannl %op: the initializer of { w } calls einsum1, which stands for the DSL's function there and not for the parameter einsum1. To call your own, escape the whole initializer: { w = [%oc ...] }. Nothing in it is translated: prefix the DSL's functions with NTDSL, embed numbers with ( !. ) or ( !.. ), and build a spec with runtime sizes as a string. To call the DSL's, rename your own"])
                             "stride*o => o" a)) "w") () in
      let __ocannl_body x = ( * ) ?label:(Some ["shadowed_runtime_spec"]) w x in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"shadowed_runtime_spec" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let shadowed_concat =
  let open! TDSL.O in
    fun concat a b () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          (([%ocaml.error
                              "ppx_ocannl %op: the initializer of { w } calls concat, which stands for the DSL's function there and not for the parameter concat. To call your own, escape the whole initializer: { w = [%oc ...] }. Nothing in it is translated: prefix the DSL's functions with NTDSL, embed numbers with ( !. ) or ( !.. ), and build a spec with runtime sizes as a string. To call the DSL's, rename your own"])
                             "a; b => a^b" [|(a *. 2);b|] ())) "w") () in
      let __ocannl_body x = ( * ) ?label:(Some ["shadowed_concat"]) w x in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"shadowed_concat" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let shadowed_concat_escape =
  let open! TDSL.O in
    fun concat a b () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          (([%ocaml.error
                              "ppx_ocannl %op: the initializer of { w } calls concat, which stands for the DSL's function there and not for the parameter concat. To call your own, escape the whole initializer: { w = [%oc ...] }. Nothing in it is translated: prefix the DSL's functions with NTDSL, embed numbers with ( !. ) or ( !.. ), and build a spec with runtime sizes as a string. To call the DSL's, rename your own"])
                             "a; b => a^b" [|a;b|] ())) "w") () in
      let __ocannl_body x =
        ( * ) ?label:(Some ["shadowed_concat_escape"]) w x in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"shadowed_concat_escape" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let shadowed_argument_escape =
  let open! TDSL.O in
    fun make_init n () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          (([%ocaml.error
                              "ppx_ocannl %op: the initializer of { w } calls make_init, which stands for the DSL's function there and not for the parameter make_init. To call your own, escape the whole initializer: { w = [%oc ...] }. Nothing in it is translated: prefix the DSL's functions with NTDSL, embed numbers with ( !. ) or ( !.. ), and build a spec with runtime sizes as a string. To call the DSL's, rename your own"])
                             n ())) "w") () in
      let __ocannl_body x =
        ( * ) ?label:(Some ["shadowed_argument_escape"]) w x in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"shadowed_argument_escape"
          ~arity:1 (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let shadowed_literal =
  let open! TDSL.O in
    fun add a () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          (([%ocaml.error
                              "ppx_ocannl %op: the initializer of { w } calls add, which stands for the DSL's function there and not for the parameter add. To call your own, escape the whole initializer: { w = [%oc ...] }. Nothing in it is translated: prefix the DSL's functions with NTDSL, embed numbers with ( !. ) or ( !.. ), and build a spec with runtime sizes as a string. To call the DSL's, rename your own"])
                             a (TDSL.number ?label:None 1.0))) "w") () in
      let __ocannl_body x = ( * ) ?label:(Some ["shadowed_literal"]) w x in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"shadowed_literal" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let unshadowed =
  let open! TDSL.O in
    fun init () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some (NTDSL.uniform ())) "w") () in
      let b =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some init) "b") () in
      let __ocannl_body x =
        (+) ?label:(Some ["unshadowed"]) (( * ) ?label:None w x) b in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"unshadowed" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let unshadowed_escaped =
  let open! TDSL.O in
    fun uniform () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some (uniform ())) "w") () in
      let __ocannl_body x = ( * ) ?label:(Some ["unshadowed_escaped"]) w x in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"unshadowed_escaped" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let unshadowed_constrained =
  let open! TDSL.O in
    fun uniform () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some (uniform () : _)) "w") () in
      let __ocannl_body x =
        ( * ) ?label:(Some ["unshadowed_constrained"]) w x in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"unshadowed_constrained" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let unshadowed_match =
  let open! TDSL.O in
    fun ~init uniform () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          (match init with
                           | Some init -> init
                           | None -> uniform ())) "w") () in
      let __ocannl_body x = ( * ) ?label:(Some ["unshadowed_match"]) w x in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"unshadowed_match" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let unshadowed_argument =
  let open! TDSL.O in
    fun uniform () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some (NTDSL.kaiming uniform ())) "w") () in
      let __ocannl_body x = ( * ) ?label:(Some ["unshadowed_argument"]) w x in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"unshadowed_argument" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let unshadowed_operand =
  let open! TDSL.O in
    fun a uniform () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some (NTDSL.add a (uniform ()))) "w") () in
      let __ocannl_body x = ( * ) ?label:(Some ["unshadowed_operand"]) w x in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"unshadowed_operand" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let unshadowed_power =
  let open! TDSL.O in
    fun a ( **. ) () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some (a **. (TDSL.number ?label:None 2.0))) "w") () in
      let __ocannl_body x = ( * ) ?label:(Some ["unshadowed_power"]) w x in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"unshadowed_power" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let unshadowed_own_pipeline =
  let open! TDSL.O in
    fun a (|>) g () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some (a |> g)) "w") () in
      let __ocannl_body x =
        ( * ) ?label:(Some ["unshadowed_own_pipeline"]) w x in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"unshadowed_own_pipeline"
          ~arity:1 (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let unshadowed_bare =
  let open! TDSL.O in
    fun init () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some init) "w") () in
      let __ocannl_body x = ( * ) ?label:(Some ["unshadowed_bare"]) w x in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"unshadowed_bare" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let unshadowed_rebound =
  let open! TDSL.O in
    fun uniform () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          (let uniform () = NTDSL.uniform1 () in uniform ()))
           "w") () in
      let __ocannl_body x = ( * ) ?label:(Some ["unshadowed_rebound"]) w x in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"unshadowed_rebound" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let unshadowed_generated =
  let open! TDSL.O in
    fun a einsum1 () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some (NTDSL.einsum1 "i => i" a)) "w") () in
      let __ocannl_body x =
        ( * ) ?label:(Some ["unshadowed_generated"]) w
          (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__ (fun () -> einsum1 x)) in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"unshadowed_generated" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let unshadowed_inner_pipeline =
  let open! TDSL.O in
    fun a (|>) g () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          (let _unused = TDSL.number (Stdlib.Float.of_int 1) in
                           a |> g)) "w") () in
      let __ocannl_body x =
        ( * ) ?label:(Some ["unshadowed_inner_pipeline"]) w x in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"unshadowed_inner_pipeline"
          ~arity:1 (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let unshadowed_inner_application =
  let open! TDSL.O in
    fun a (@@) g () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          (let _unused = TDSL.number (Stdlib.Float.of_int 1) in
                           g @@ a)) "w") () in
      let __ocannl_body x =
        ( * ) ?label:(Some ["unshadowed_inner_application"]) w x in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"unshadowed_inner_application"
          ~arity:1 (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let unshadowed_arm =
  let open! TDSL.O in
    fun ~stride ~k einsum1 a () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          (match k with
                           | 0 -> NTDSL.uniform ()
                           | _ -> einsum1 "stride*o => o" a)) "w") () in
      let __ocannl_body x = ( * ) ?label:(Some ["unshadowed_arm"]) w x in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"unshadowed_arm" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let comparison a b =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some (let x = b in NTDSL.(>) a x)) "w") () in
    w
let comparison_or_equal a b =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some (let x = b in NTDSL.(>=) a x)) "w") () in
    w
let comparison_arm k a b =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some
                        (match k with
                         | 0 -> NTDSL.(>) ?label:None a b
                         | _ -> NTDSL.(>=) a b)) "w") () in
    w
let unknown_operator a b =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some (let x = b in NTDSL.(<+>) a x)) "w") () in
    w
let unshadowed_generated_late =
  let open! TDSL.O in
    fun a () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          (NTDSL.neg (TDSL.O.einsum1 ?label:None "i => i" a)))
           "w") () in
      let __ocannl_body einsum1 x =
        ( * ) ?label:(Some ["unshadowed_generated_late"]) w
          (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__ (fun () -> einsum1 x)) in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"unshadowed_generated_late"
          ~arity:2
          (function
           | einsum1::x::[] -> __ocannl_body einsum1 x
           | _ -> assert false) in
      fun einsum1 x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [einsum1; x]
          (fun () -> __ocannl_body einsum1 x)
let opened_operand =
  let open! TDSL.O in
    fun ~stretch a () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          ([%ocaml.error
                             "ppx_ocannl %op: the inline declaration { w } is created where the enclosing () is applied, outside the open of NTDSL.O that gives stretch its meaning here: there it is the parameter stretch. To use the one of NTDSL.O, open it inside the declaration -- NTDSL.O.( ... ) -- or rename the parameter. To use the parameter, move the declaration out of the open"]))
           "w") () in
      let __ocannl_body x =
        ( * ) ?label:(Some ["opened_operand"]) (let open! NTDSL.O in w)
          (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__ (fun () -> stretch x)) in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"opened_operand" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let opened_operand_after_let =
  let open! TDSL.O in
    fun ~stretch a () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          ([%ocaml.error
                             "ppx_ocannl %op: the inline declaration { w } is created where the enclosing () is applied, outside the open of NTDSL.O that gives stretch its meaning here: there it is the parameter stretch. To use the one of NTDSL.O, open it inside the declaration -- NTDSL.O.( ... ) -- or rename the parameter. To use the parameter, move the declaration out of the open"]))
           "w") () in
      let __ocannl_body x =
        let stretch t =
          Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
            (fun () -> NTDSL.O.relu t) in
        (+) ?label:(Some ["opened_operand_after_let"])
          (let open! NTDSL.O in w)
          (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__ (fun () -> stretch x)) in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"opened_operand_after_let"
          ~arity:1 (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let opened_operator =
  let open! TDSL.O in
    fun (+) a () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          ([%ocaml.error
                             "ppx_ocannl %op: the inline declaration { w } is created where the enclosing () is applied, outside the open of NTDSL.O that gives + its meaning here: there it is the parameter +. To use the one of NTDSL.O, open it inside the declaration -- NTDSL.O.( ... ) -- or rename the parameter. To use the parameter, move the declaration out of the open"]))
           "w") () in
      let __ocannl_body x =
        ( * ) ?label:(Some ["opened_operator"]) (let open! NTDSL.O in w) x in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"opened_operator" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let opened_field =
  let open! TDSL.O in
    fun ~offsets () ->
      let b =
        ((TDSL.param ?more_label:None ?value:None ?values:None
            ?param_init:None "b")
           ~output_dims:([%ocaml.error
                           "ppx_ocannl %op: the inline declaration { b } is created where the enclosing () is applied, outside the open of NTDSL.O that gives offsets its meaning here: there it is the parameter offsets. To use the one of NTDSL.O, open it inside the declaration -- NTDSL.O.( ... ) -- or rename the parameter. To use the parameter, move the declaration out of the open"]))
          () in
      let __ocannl_body x =
        (+) ?label:(Some ["opened_field"]) (let open! NTDSL.O in b) x in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"opened_field" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let opened_result =
  let open! TDSL.O in
    fun ~uniform () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some (NTDSL.uniform ())) "w") () in
      let __ocannl_body x =
        ( * ) ?label:(Some ["opened_result"]) (let open! NTDSL.O in w)
          (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__ (fun () -> uniform x)) in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"opened_result" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let open_in_initializer =
  let open! TDSL.O in
    fun ~uniform () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some (let open! NTDSL.O in NTDSL.uniform ())) "w") () in
      let __ocannl_body x =
        ( * ) ?label:(Some ["open_in_initializer"]) w
          (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__ (fun () -> uniform x)) in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"open_in_initializer" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let open_in_operand =
  let open! TDSL.O in
    fun ~stretch a () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some (NTDSL.neg (let open NTDSL.O in stretch a))) "w")
          () in
      let __ocannl_body x =
        ( * ) ?label:(Some ["open_in_operand"]) (let open! NTDSL.O in w)
          (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__ (fun () -> stretch x)) in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"open_in_operand" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let opened_let_only =
  let open! TDSL.O in
    fun a () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some (NTDSL.neg (stretch a))) "w") () in
      let __ocannl_body x =
        let stretch t =
          Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
            (fun () -> NTDSL.O.relu t) in
        (+) ?label:(Some ["opened_let_only"]) (let open! NTDSL.O in w)
          (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__ (fun () -> stretch x)) in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"opened_let_only" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let rebound_in_initializer =
  let open! TDSL.O in
    fun ~stretch a () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          (let open! NTDSL.O in
                             let stretch t = NTDSL.neg t in stretch a)) "w")
          () in
      let __ocannl_body x =
        ( * ) ?label:(Some ["rebound_in_initializer"]) w
          (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__ (fun () -> stretch x)) in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"rebound_in_initializer" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let rebound_under_open =
  let open! TDSL.O in
    fun a () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          ([%ocaml.error
                             "ppx_ocannl %op: the inline declaration { w } is created where the enclosing () is applied (without a unit parameter: when the function is defined), outside the let that binds stretch. Bind stretch before the unit parameter -- fun ~stretch () ... -- or outside %op"]))
           "w") () in
      let __ocannl_body x =
        let open! NTDSL.O in
          let stretch t = relu ?label:(Some ["stretch"]) t in
          ( * ) ?label:(Some ["rebound_under_open"]) w
            (Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
               (fun () -> stretch x)) in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"rebound_under_open" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let opened_stride =
  let open! TDSL.O in
    [%ocaml.error
      "ppx_ocannl %op: the unlabelled parameter stride is taken for a tensor, but the einsum spec \"stride*i => i\" reads it as an integer. Label it (~stride), or bind it before a unit parameter: fun stride () ..."]
let opened_exponent =
  let open! TDSL.O in
    [%ocaml.error
      "ppx_ocannl %op: the unlabelled parameter p is taken for a tensor, but it is the float exponent of **.. Label it (~p), or bind it before a unit parameter: fun p () ..."]
let opened_exponent_after_let =
  let open! TDSL.O in
    [%ocaml.error
      "ppx_ocannl %op: the unlabelled parameter p is taken for a tensor, but it is the float exponent of **.. Label it (~p), or bind it before a unit parameter: fun p () ..."]
let rebound_exponent =
  let open! TDSL.O in
    let __ocannl_body x p =
      let open! NTDSL.O in
        let ( **. ) b e = (-) ?label:(Some ["**."]) b e in
        Tensor.Scheme.For_ppx.at_site Stdlib.__POS__ (fun () -> x **. p) in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"rebound_exponent" ~arity:2
        (function | x::p::[] -> __ocannl_body x p | _ -> assert false) in
    fun x p ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [x; p]
        (fun () -> __ocannl_body x p)
let user_operator_arms k a b =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some
                        (match k with
                         | 0 -> a <+> b
                         | 1 -> a mod b
                         | 2 -> a |> ((mod) b)
                         | _ -> NTDSL.add a b)) "w") () in
    w
let own_operator_arm =
  let open! TDSL.O in
    fun ~k (<+>) a b () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          (match k with
                           | 0 -> a <+> b
                           | 1 -> my_init a
                           | _ -> NTDSL.add a b)) "w") () in
      let __ocannl_body x = ( * ) ?label:(Some ["own_operator_arm"]) w x in
      let __ocannl_scheme =
        Tensor.Scheme.For_ppx.closure ~name:"own_operator_arm" ~arity:1
          (function | x::[] -> __ocannl_body x | _ -> assert false) in
      fun x ->
        Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
          (fun () -> __ocannl_body x)
let operator_argument_arms k n =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some
                        (match k with
                         | 0 -> my_init (n mod 2)
                         | 1 -> my_init (n mod 2)
                         | _ -> NTDSL.uniform_at (n mod 2) ())) "w") () in
    w
