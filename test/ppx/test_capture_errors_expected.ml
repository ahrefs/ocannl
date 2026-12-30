open Ocannl.Nn_blocks.DSL_modules
let unary =
  let open! TDSL.O in
    let __ocannl_body x =
      let ab =
        [%ocaml.error
          "ppx_ocannl: capture label \"ab\" is absent from einsum spec \"ab => a\"; a multi-letter capture label needs multichar mode: write `ab,` and separate the other axes with commas"] in
      TDSL.O.einsum1
        ?node_label:(Some
                       (Ir.Tnode.Label.concat
                          [Ir.Tnode.Label.of_list ["unary"];
                          (x.Tensor.value).Ir.Tnode.label]))
        ~capture_dims:[ab] "ab => a" x in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"unary" ~arity:1
        (function | x::[] -> __ocannl_body x | _ -> assert false) in
    fun x ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
        (fun () -> __ocannl_body x)
let digit =
  let open! TDSL.O in
    let __ocannl_body x =
      let f0 =
        [%ocaml.error
          "ppx_ocannl: capture label \"f0\" is absent from einsum spec \"f0 => f0\"; a multi-letter capture label needs multichar mode: write `f0,` and separate the other axes with commas"] in
      TDSL.O.einsum1
        ?node_label:(Some
                       (Ir.Tnode.Label.concat
                          [Ir.Tnode.Label.of_list ["digit"];
                          (x.Tensor.value).Ir.Tnode.label]))
        ~capture_dims:[f0] "f0 => f0" x in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"digit" ~arity:1
        (function | x::[] -> __ocannl_body x | _ -> assert false) in
    fun x ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
        (fun () -> __ocannl_body x)
let multichar =
  let open! TDSL.O in
    let __ocannl_body x =
      let ab =
        [%ocaml.error
          "ppx_ocannl: capture label \"ab\" is absent from einsum spec \"a, b => a\""] in
      TDSL.O.einsum1
        ?node_label:(Some
                       (Ir.Tnode.Label.concat
                          [Ir.Tnode.Label.of_list ["multichar"];
                          (x.Tensor.value).Ir.Tnode.label]))
        ~capture_dims:[ab] "a, b => a" x in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"multichar" ~arity:1
        (function | x::[] -> __ocannl_body x | _ -> assert false) in
    fun x ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
        (fun () -> __ocannl_body x)
let missing =
  let open! TDSL.O in
    let __ocannl_body x =
      let c =
        [%ocaml.error
          "ppx_ocannl: capture label \"c\" is absent from einsum spec \"ab => a\""] in
      TDSL.O.einsum1
        ?node_label:(Some
                       (Ir.Tnode.Label.concat
                          [Ir.Tnode.Label.of_list ["missing"];
                          (x.Tensor.value).Ir.Tnode.label]))
        ~capture_dims:[c] "ab => a" x in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"missing" ~arity:1
        (function | x::[] -> __ocannl_body x | _ -> assert false) in
    fun x ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
        (fun () -> __ocannl_body x)
let placeholder =
  let open! TDSL.O in
    let __ocannl_body x =
      TDSL.O.einsum1
        ?node_label:(Some
                       (Ir.Tnode.Label.concat
                          [Ir.Tnode.Label.of_list ["placeholder"];
                          (x.Tensor.value).Ir.Tnode.label]))
        ~capture_dims:[[%ocaml.error
                         "ppx_ocannl: capture label \"_\" is a placeholder in einsum spec \"__ => 0\", not a variable: each _ is an axis of its own"]]
        "__ => 0" x in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"placeholder" ~arity:1
        (function | x::[] -> __ocannl_body x | _ -> assert false) in
    fun x ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
        (fun () -> __ocannl_body x)
let cd_placeholder =
  let open! NTDSL.O in
    fun x ->
      Tensor.consume_forward_code
        (NTDSL.O.einsum1
           ~capture_dims:[[%ocaml.error
                            "ppx_ocannl: capture label \"_\" is a placeholder in einsum spec \"__ => 0\", not a variable: each _ is an axis of its own"]]
           "__ => 0" x)
let binary =
  let open! TDSL.O in
    let __ocannl_body x y =
      let missing =
        [%ocaml.error
          "ppx_ocannl: capture label \"missing\" is absent from einsum spec \"ab; bc => ac\"; a multi-letter capture label needs multichar mode: write `missing,` and separate the other axes with commas"] in
      TDSL.O.einsum
        ?node_label:(Some
                       (Ir.Tnode.Label.concat
                          [Ir.Tnode.Label.of_list ["binary"];
                          (x.Tensor.value).Ir.Tnode.label;
                          (y.Tensor.value).Ir.Tnode.label]))
        ~capture_dims:[missing] "ab; bc => ac" x y in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"binary" ~arity:2
        (function | x::y::[] -> __ocannl_body x y | _ -> assert false) in
    fun x y ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [x; y]
        (fun () -> __ocannl_body x y)
let mixfix =
  let open! TDSL.O in
    let __ocannl_body x y =
      let missing =
        [%ocaml.error
          "ppx_ocannl: capture label \"missing\" is absent from einsum spec \"ab; bc => ac\"; a multi-letter capture label needs multichar mode: write `missing,` and separate the other axes with commas"] in
      TDSL.O.einsum
        ?node_label:(Some
                       (Ir.Tnode.Label.concat
                          [Ir.Tnode.Label.of_list ["mixfix"];
                          (x.Tensor.value).Ir.Tnode.label;
                          (y.Tensor.value).Ir.Tnode.label]))
        ~capture_dims:[missing] "ab; bc => ac" x y in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"mixfix" ~arity:2
        (function | x::y::[] -> __ocannl_body x y | _ -> assert false) in
    fun x y ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [x; y]
        (fun () -> __ocannl_body x y)
let concat =
  let open! TDSL.O in
    let __ocannl_body x y =
      let missing =
        [%ocaml.error
          "ppx_ocannl: capture label \"missing\" is absent from einsum spec \"a; b => a^b\""] in
      (TDSL.O.concat
         ?node_label:(Some
                        (Ir.Tnode.Label.concat
                           [Ir.Tnode.Label.of_list ["concat"];
                           (x.Tensor.value).Ir.Tnode.label;
                           (y.Tensor.value).Ir.Tnode.label])))
        ~capture_dims:[missing] "a; b => a^b" [|x;y|] in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"concat" ~arity:2
        (function | x::y::[] -> __ocannl_body x y | _ -> assert false) in
    fun x y ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [x; y]
        (fun () -> __ocannl_body x y)
let cd_unary =
  let open! NTDSL.O in
    fun x ->
      let ab =
        [%ocaml.error
          "ppx_ocannl: capture label \"ab\" is absent from einsum spec \"ab => a\"; a multi-letter capture label needs multichar mode: write `ab,` and separate the other axes with commas"] in
      Tensor.consume_forward_code
        (NTDSL.O.einsum1 ~capture_dims:[ab] "ab => a" x)
let cd_binary =
  let open! NTDSL.O in
    fun x y ->
      let missing =
        [%ocaml.error
          "ppx_ocannl: capture label \"missing\" is absent from einsum spec \"ab; bc => ac\"; a multi-letter capture label needs multichar mode: write `missing,` and separate the other axes with commas"] in
      Tensor.consume_forward_code
        (NTDSL.O.einsum ~capture_dims:[missing] "ab; bc => ac" x y)
let cd_mixfix =
  let open! NTDSL.O in
    fun x y ->
      let missing =
        [%ocaml.error
          "ppx_ocannl: capture label \"missing\" is absent from einsum spec \"ab; bc => ac\"; a multi-letter capture label needs multichar mode: write `missing,` and separate the other axes with commas"] in
      Tensor.consume_forward_code
        (NTDSL.O.einsum ~capture_dims:[missing] "ab; bc => ac" x y)
let rows =
  let open! TDSL.O in
    let __ocannl_body x =
      let batch = Shape.get_variable_ref "batch" in
      let input = Shape.get_variable_ref "input" in
      let output = Shape.get_variable_ref "output" in
      TDSL.O.einsum1
        ?node_label:(Some
                       (Ir.Tnode.Label.concat
                          [Ir.Tnode.Label.of_list ["rows"];
                          (x.Tensor.value).Ir.Tnode.label]))
        ~capture_dims:[batch; input; output]
        "..batch..|..input..->..output.., a => a" x in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"rows" ~arity:1
        (function | x::[] -> __ocannl_body x | _ -> assert false) in
    fun x ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
        (fun () -> __ocannl_body x)
let result_only =
  let open! TDSL.O in
    let __ocannl_body x =
      let b = Shape.get_variable_ref "b" in
      TDSL.O.einsum1
        ?node_label:(Some
                       (Ir.Tnode.Label.concat
                          [Ir.Tnode.Label.of_list ["result_only"];
                          (x.Tensor.value).Ir.Tnode.label]))
        ~capture_dims:[b] "a => b" x in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"result_only" ~arity:1
        (function | x::[] -> __ocannl_body x | _ -> assert false) in
    fun x ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
        (fun () -> __ocannl_body x)
let window =
  let open! TDSL.O in
    fun ~stride ~dilation x ->
      let o = Shape.get_variable_ref "o" in
      let k = Shape.get_variable_ref "k" in
      TDSL.O.einsum1
        ?node_label:(Some
                       (Ir.Tnode.Label.concat
                          [Ir.Tnode.Label.of_list ["window"];
                          (x.Tensor.value).Ir.Tnode.label]))
        ~capture_dims:[o; k] ~spec_source:"stride*o<+dilation*k => o"
        (Stdlib.String.concat ""
           [Stdlib.Int.to_string stride;
           "*";
           "o";
           "<";
           "+";
           Stdlib.Int.to_string dilation;
           "*";
           "k";
           " => ";
           "o"]) x
let segments =
  let open! TDSL.O in
    let __ocannl_body x =
      let left = Shape.get_variable_ref "left" in
      let middle = Shape.get_variable_ref "middle" in
      let right = Shape.get_variable_ref "right" in
      TDSL.O.einsum1
        ?node_label:(Some
                       (Ir.Tnode.Label.concat
                          [Ir.Tnode.Label.of_list ["segments"];
                          (x.Tensor.value).Ir.Tnode.label]))
        ~capture_dims:[left; middle; right] "left^middle^right => middle" x in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"segments" ~arity:1
        (function | x::[] -> __ocannl_body x | _ -> assert false) in
    fun x ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
        (fun () -> __ocannl_body x)
let multichar_ok =
  let open! TDSL.O in
    let __ocannl_body x =
      let ab = Shape.get_variable_ref "ab" in
      TDSL.O.einsum1
        ?node_label:(Some
                       (Ir.Tnode.Label.concat
                          [Ir.Tnode.Label.of_list ["multichar_ok"];
                          (x.Tensor.value).Ir.Tnode.label]))
        ~capture_dims:[ab] "ab, => ab," x in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"multichar_ok" ~arity:1
        (function | x::[] -> __ocannl_body x | _ -> assert false) in
    fun x ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
        (fun () -> __ocannl_body x)
let cd_multichar_ok =
  let open! NTDSL.O in
    fun x ->
      let ab = Shape.get_variable_ref "ab" in
      Tensor.consume_forward_code
        (NTDSL.O.einsum1 ~capture_dims:[ab] "ab, => ab," x)
let row_only =
  let open! TDSL.O in
    let __ocannl_body x =
      let axes = Shape.get_variable_ref "axes" in
      TDSL.O.einsum1
        ?node_label:(Some
                       (Ir.Tnode.Label.concat
                          [Ir.Tnode.Label.of_list ["row_only"];
                          (x.Tensor.value).Ir.Tnode.label]))
        ~capture_dims:[axes] "..axes,.. => ..axes,.." x in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"row_only" ~arity:1
        (function | x::[] -> __ocannl_body x | _ -> assert false) in
    fun x ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
        (fun () -> __ocannl_body x)
let coefficient =
  let open! TDSL.O in
    let __ocannl_body x =
      let stride =
        [%ocaml.error
          "ppx_ocannl: capture label \"stride\" is absent from einsum spec \"stride*o<+k => o\""] in
      TDSL.O.einsum1
        ?node_label:(Some
                       (Ir.Tnode.Label.concat
                          [Ir.Tnode.Label.of_list ["coefficient"];
                          (x.Tensor.value).Ir.Tnode.label]))
        ~capture_dims:[stride] ~spec_source:"stride*o<+k => o"
        (Stdlib.String.concat ""
           [Stdlib.Int.to_string stride;
           "*";
           "o";
           "<";
           "+";
           "k";
           " => ";
           "o"]) x in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"coefficient" ~arity:1
        (function | x::[] -> __ocannl_body x | _ -> assert false) in
    fun x ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
        (fun () -> __ocannl_body x)
let dilation_coefficient =
  let open! TDSL.O in
    let __ocannl_body x =
      let dilation =
        [%ocaml.error
          "ppx_ocannl: capture label \"dilation\" is absent from einsum spec \"o<+dilation*k => o\""] in
      TDSL.O.einsum1
        ?node_label:(Some
                       (Ir.Tnode.Label.concat
                          [Ir.Tnode.Label.of_list ["dilation_coefficient"];
                          (x.Tensor.value).Ir.Tnode.label]))
        ~capture_dims:[dilation] ~spec_source:"o<+dilation*k => o"
        (Stdlib.String.concat ""
           ["o";
           "<";
           "+";
           Stdlib.Int.to_string dilation;
           "*";
           "k";
           " => ";
           "o"]) x in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"dilation_coefficient" ~arity:1
        (function | x::[] -> __ocannl_body x | _ -> assert false) in
    fun x ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
        (fun () -> __ocannl_body x)
let logic_unary =
  let open! NTDSL.O in
    fun tgt x ->
      let missing =
        [%ocaml.error
          "ppx_ocannl: capture label \"missing\" is absent from einsum spec \"a^c => a^b^c\""] in
      Ir.Assignments.sequence
        (let __cd_fwd1 =
           if Tensor.is_fwd_root tgt
           then Tensor.embed_forward_code tgt
           else Ir.Assignments.empty_comp in
         let __cd_fwd2 =
           if Tensor.is_fwd_root x
           then Tensor.embed_forward_code x
           else Ir.Assignments.empty_comp in
         [__cd_fwd1;
         __cd_fwd2;
         Ir.Assignments.to_comp
           (Tensor.raw_accum ~initialize_neutral:false ~accum:Ir.Ops.Arg2
              ~t:tgt ~lhs_is_grad:false
              ~shape_logic:(Shape.Transpose
                              ((Shape.Permute
                                  ((Shape.einsum_spec "a^c => a^b^c"),
                                    [missing])), (x.Tensor.shape)))
              ~rhs:(Ir.Assignments.Unop
                      {
                        op = Ir.Ops.Identity;
                        rhs =
                          (Tensor.buffer_of ~is_grad:false ~is_merge:false x)
                      }))])
let logic_binary =
  let open! NTDSL.O in
    fun tgt x y ->
      let a = Shape.get_variable_ref "a" in
      Ir.Assignments.sequence
        (let __cd_fwd1 =
           if Tensor.is_fwd_root tgt
           then Tensor.embed_forward_code tgt
           else Ir.Assignments.empty_comp in
         let __cd_fwd2 =
           if Tensor.is_fwd_root x
           then Tensor.embed_forward_code x
           else Ir.Assignments.empty_comp in
         let __cd_fwd3 =
           if Tensor.is_fwd_root y
           then Tensor.embed_forward_code y
           else Ir.Assignments.empty_comp in
         [__cd_fwd1;
         __cd_fwd2;
         __cd_fwd3;
         Ir.Assignments.to_comp
           (Tensor.raw_accum ~initialize_neutral:false ~accum:Ir.Ops.Arg2
              ~t:tgt ~lhs_is_grad:false
              ~shape_logic:(Shape.Broadcast
                              ((Shape.Einsum
                                  ((Shape.einsum_spec "a; a => a"), [a])),
                                (x.Tensor.shape), (y.Tensor.shape)))
              ~rhs:(Ir.Assignments.Binop
                      {
                        op = Ir.Ops.Mul;
                        rhs1 =
                          (Tensor.buffer_of ~is_grad:false ~is_merge:false x);
                        rhs2 =
                          (Tensor.buffer_of ~is_grad:false ~is_merge:false y)
                      }))])
let logic_binary_tuple =
  let open! NTDSL.O in
    fun tgt x y ->
      let a = Shape.get_variable_ref "a" in
      Ir.Assignments.sequence
        (let __cd_fwd1 =
           if Tensor.is_fwd_root tgt
           then Tensor.embed_forward_code tgt
           else Ir.Assignments.empty_comp in
         let __cd_fwd2 =
           if Tensor.is_fwd_root x
           then Tensor.embed_forward_code x
           else Ir.Assignments.empty_comp in
         let __cd_fwd3 =
           if Tensor.is_fwd_root y
           then Tensor.embed_forward_code y
           else Ir.Assignments.empty_comp in
         [__cd_fwd1;
         __cd_fwd2;
         __cd_fwd3;
         Ir.Assignments.to_comp
           (Tensor.raw_accum ~initialize_neutral:false ~accum:Ir.Ops.Arg2
              ~t:tgt ~lhs_is_grad:false
              ~shape_logic:(Shape.Broadcast
                              ((Shape.Einsum
                                  ((Shape.einsum_spec "a; a => a"), [a])),
                                (x.Tensor.shape), (y.Tensor.shape)))
              ~rhs:(Ir.Assignments.Binop
                      {
                        op = Ir.Ops.Mul;
                        rhs1 =
                          (Tensor.buffer_of ~is_grad:false ~is_merge:false x);
                        rhs2 =
                          (Tensor.buffer_of ~is_grad:false ~is_merge:false y)
                      }))])
let logic_ternary =
  let open! NTDSL.O in
    fun tgt x y z ->
      let a = Shape.get_variable_ref "a" in
      Ir.Assignments.sequence
        (let __cd_fwd1 =
           if Tensor.is_fwd_root tgt
           then Tensor.embed_forward_code tgt
           else Ir.Assignments.empty_comp in
         let __cd_fwd2 =
           if Tensor.is_fwd_root x
           then Tensor.embed_forward_code x
           else Ir.Assignments.empty_comp in
         let __cd_fwd3 =
           if Tensor.is_fwd_root y
           then Tensor.embed_forward_code y
           else Ir.Assignments.empty_comp in
         let __cd_fwd4 =
           if Tensor.is_fwd_root z
           then Tensor.embed_forward_code z
           else Ir.Assignments.empty_comp in
         [__cd_fwd1;
         __cd_fwd2;
         __cd_fwd3;
         __cd_fwd4;
         Ir.Assignments.to_comp
           (Tensor.raw_accum ~initialize_neutral:false ~accum:Ir.Ops.Arg2
              ~t:tgt ~lhs_is_grad:false
              ~shape_logic:(Shape.Broadcast_tern
                              ((Shape.Einsum_tern
                                  ((Shape.einsum_spec "a; a; a => a"), [a])),
                                (x.Tensor.shape), (y.Tensor.shape),
                                (z.Tensor.shape)))
              ~rhs:(Ir.Assignments.Ternop
                      {
                        op = Ir.Ops.Where;
                        rhs1 =
                          (Tensor.buffer_of ~is_grad:false ~is_merge:false x);
                        rhs2 =
                          (Tensor.buffer_of ~is_grad:false ~is_merge:false y);
                        rhs3 =
                          (Tensor.buffer_of ~is_grad:false ~is_merge:false z)
                      }))])
let logic_ternary_tuple =
  let open! NTDSL.O in
    fun tgt x y z ->
      let a = Shape.get_variable_ref "a" in
      Ir.Assignments.sequence
        (let __cd_fwd1 =
           if Tensor.is_fwd_root tgt
           then Tensor.embed_forward_code tgt
           else Ir.Assignments.empty_comp in
         let __cd_fwd2 =
           if Tensor.is_fwd_root x
           then Tensor.embed_forward_code x
           else Ir.Assignments.empty_comp in
         let __cd_fwd3 =
           if Tensor.is_fwd_root y
           then Tensor.embed_forward_code y
           else Ir.Assignments.empty_comp in
         let __cd_fwd4 =
           if Tensor.is_fwd_root z
           then Tensor.embed_forward_code z
           else Ir.Assignments.empty_comp in
         [__cd_fwd1;
         __cd_fwd2;
         __cd_fwd3;
         __cd_fwd4;
         Ir.Assignments.to_comp
           (Tensor.raw_accum ~initialize_neutral:false ~accum:Ir.Ops.Arg2
              ~t:tgt ~lhs_is_grad:false
              ~shape_logic:(Shape.Broadcast_tern
                              ((Shape.Einsum_tern
                                  ((Shape.einsum_spec "a; a; a => a"), [a])),
                                (x.Tensor.shape), (y.Tensor.shape),
                                (z.Tensor.shape)))
              ~rhs:(Ir.Assignments.Ternop
                      {
                        op = Ir.Ops.Where;
                        rhs1 =
                          (Tensor.buffer_of ~is_grad:false ~is_merge:false x);
                        rhs2 =
                          (Tensor.buffer_of ~is_grad:false ~is_merge:false y);
                        rhs3 =
                          (Tensor.buffer_of ~is_grad:false ~is_merge:false z)
                      }))])
let logic_unary_parens =
  let open! NTDSL.O in
    fun tgt x ->
      let a = Shape.get_variable_ref "a" in
      Ir.Assignments.sequence
        (let __cd_fwd1 =
           if Tensor.is_fwd_root tgt
           then Tensor.embed_forward_code tgt
           else Ir.Assignments.empty_comp in
         let __cd_fwd2 =
           if Tensor.is_fwd_root x
           then Tensor.embed_forward_code x
           else Ir.Assignments.empty_comp in
         [__cd_fwd1;
         __cd_fwd2;
         Ir.Assignments.to_comp
           (Tensor.raw_accum ~initialize_neutral:false ~accum:Ir.Ops.Arg2
              ~t:tgt ~lhs_is_grad:false
              ~shape_logic:(Shape.Transpose
                              ((Shape.Permute
                                  ((Shape.einsum_spec "a => a"), [a])),
                                (x.Tensor.shape)))
              ~rhs:(Ir.Assignments.Unop
                      {
                        op = Ir.Ops.Identity;
                        rhs =
                          (Tensor.buffer_of ~is_grad:false ~is_merge:false x)
                      }))])
let logic_empty =
  let open! NTDSL.O in
    fun tgt x ->
      Ir.Assignments.sequence
        (let __cd_fwd1 =
           if Tensor.is_fwd_root tgt
           then Tensor.embed_forward_code tgt
           else Ir.Assignments.empty_comp in
         let __cd_fwd2 =
           if Tensor.is_fwd_root x
           then Tensor.embed_forward_code x
           else Ir.Assignments.empty_comp in
         [__cd_fwd1;
         __cd_fwd2;
         Ir.Assignments.to_comp
           (Tensor.raw_accum ~initialize_neutral:false ~accum:Ir.Ops.Arg2
              ~t:tgt ~lhs_is_grad:false
              ~shape_logic:(Shape.Transpose
                              ((Shape.Permute
                                  ((Shape.einsum_spec "a => a"), [])),
                                (x.Tensor.shape)))
              ~rhs:(Ir.Assignments.Unop
                      {
                        op = Ir.Ops.Identity;
                        rhs =
                          (Tensor.buffer_of ~is_grad:false ~is_merge:false x)
                      }))])
let logic_pointwise_capture =
  let _ =
    [%ocaml.error
      "ppx_ocannl %cd: captures apply to einsum specs only; ~logic:\".\" has no einsum labels"] in
  let open! NTDSL.O in
    fun tgt x ->
      Ir.Assignments.sequence
        (let __cd_fwd1 =
           if Tensor.is_fwd_root tgt
           then Tensor.embed_forward_code tgt
           else Ir.Assignments.empty_comp in
         let __cd_fwd2 =
           if Tensor.is_fwd_root x
           then Tensor.embed_forward_code x
           else Ir.Assignments.empty_comp in
         [__cd_fwd1;
         __cd_fwd2;
         Ir.Assignments.to_comp
           (Tensor.raw_accum ~initialize_neutral:false ~accum:Ir.Ops.Arg2
              ~t:tgt ~lhs_is_grad:false
              ~shape_logic:(Shape.Transpose
                              (Shape.Pointwise_un, (x.Tensor.shape)))
              ~rhs:(Ir.Assignments.Unop
                      {
                        op = Ir.Ops.Identity;
                        rhs =
                          (Tensor.buffer_of ~is_grad:false ~is_merge:false x)
                      }))])
let logic_transpose_capture =
  let _ =
    [%ocaml.error
      "ppx_ocannl %cd: captures apply to einsum specs only; ~logic:\"T\" has no einsum labels"] in
  let open! NTDSL.O in
    fun tgt x ->
      Ir.Assignments.sequence
        (let __cd_fwd1 =
           if Tensor.is_fwd_root tgt
           then Tensor.embed_forward_code tgt
           else Ir.Assignments.empty_comp in
         let __cd_fwd2 =
           if Tensor.is_fwd_root x
           then Tensor.embed_forward_code x
           else Ir.Assignments.empty_comp in
         [__cd_fwd1;
         __cd_fwd2;
         Ir.Assignments.to_comp
           (Tensor.raw_accum ~initialize_neutral:false ~accum:Ir.Ops.Arg2
              ~t:tgt ~lhs_is_grad:false
              ~shape_logic:(Shape.Transpose
                              (Shape.Transpose, (x.Tensor.shape)))
              ~rhs:(Ir.Assignments.Unop
                      {
                        op = Ir.Ops.Identity;
                        rhs =
                          (Tensor.buffer_of ~is_grad:false ~is_merge:false x)
                      }))])
let logic_compose_capture =
  let _ =
    [%ocaml.error
      "ppx_ocannl %cd: captures apply to einsum specs only; ~logic:\"@\" has no einsum labels"] in
  let open! NTDSL.O in
    fun tgt x y ->
      Ir.Assignments.sequence
        (let __cd_fwd1 =
           if Tensor.is_fwd_root tgt
           then Tensor.embed_forward_code tgt
           else Ir.Assignments.empty_comp in
         let __cd_fwd2 =
           if Tensor.is_fwd_root x
           then Tensor.embed_forward_code x
           else Ir.Assignments.empty_comp in
         let __cd_fwd3 =
           if Tensor.is_fwd_root y
           then Tensor.embed_forward_code y
           else Ir.Assignments.empty_comp in
         [__cd_fwd1;
         __cd_fwd2;
         __cd_fwd3;
         Ir.Assignments.to_comp
           (Tensor.raw_accum ~initialize_neutral:false ~accum:Ir.Ops.Arg2
              ~t:tgt ~lhs_is_grad:false
              ~shape_logic:(Shape.Broadcast
                              (Shape.Compose, (x.Tensor.shape),
                                (y.Tensor.shape)))
              ~rhs:(Ir.Assignments.Binop
                      {
                        op = Ir.Ops.Mul;
                        rhs1 =
                          (Tensor.buffer_of ~is_grad:false ~is_merge:false x);
                        rhs2 =
                          (Tensor.buffer_of ~is_grad:false ~is_merge:false y)
                      }))])
let logic_pointwise_empty =
  let open! NTDSL.O in
    fun tgt x ->
      Ir.Assignments.sequence
        (let __cd_fwd1 =
           if Tensor.is_fwd_root tgt
           then Tensor.embed_forward_code tgt
           else Ir.Assignments.empty_comp in
         let __cd_fwd2 =
           if Tensor.is_fwd_root x
           then Tensor.embed_forward_code x
           else Ir.Assignments.empty_comp in
         [__cd_fwd1;
         __cd_fwd2;
         Ir.Assignments.to_comp
           (Tensor.raw_accum ~initialize_neutral:false ~accum:Ir.Ops.Arg2
              ~t:tgt ~lhs_is_grad:false
              ~shape_logic:(Shape.Transpose
                              (Shape.Pointwise_un, (x.Tensor.shape)))
              ~rhs:(Ir.Assignments.Unop
                      {
                        op = Ir.Ops.Identity;
                        rhs =
                          (Tensor.buffer_of ~is_grad:false ~is_merge:false x)
                      }))])
let logic_transpose_empty =
  let open! NTDSL.O in
    fun tgt x ->
      Ir.Assignments.sequence
        (let __cd_fwd1 =
           if Tensor.is_fwd_root tgt
           then Tensor.embed_forward_code tgt
           else Ir.Assignments.empty_comp in
         let __cd_fwd2 =
           if Tensor.is_fwd_root x
           then Tensor.embed_forward_code x
           else Ir.Assignments.empty_comp in
         [__cd_fwd1;
         __cd_fwd2;
         Ir.Assignments.to_comp
           (Tensor.raw_accum ~initialize_neutral:false ~accum:Ir.Ops.Arg2
              ~t:tgt ~lhs_is_grad:false
              ~shape_logic:(Shape.Transpose
                              (Shape.Transpose, (x.Tensor.shape)))
              ~rhs:(Ir.Assignments.Unop
                      {
                        op = Ir.Ops.Identity;
                        rhs =
                          (Tensor.buffer_of ~is_grad:false ~is_merge:false x)
                      }))])
let logic_binary_pointwise_empty =
  let open! NTDSL.O in
    fun tgt x y ->
      Ir.Assignments.sequence
        (let __cd_fwd1 =
           if Tensor.is_fwd_root tgt
           then Tensor.embed_forward_code tgt
           else Ir.Assignments.empty_comp in
         let __cd_fwd2 =
           if Tensor.is_fwd_root x
           then Tensor.embed_forward_code x
           else Ir.Assignments.empty_comp in
         let __cd_fwd3 =
           if Tensor.is_fwd_root y
           then Tensor.embed_forward_code y
           else Ir.Assignments.empty_comp in
         [__cd_fwd1;
         __cd_fwd2;
         __cd_fwd3;
         Ir.Assignments.to_comp
           (Tensor.raw_accum ~initialize_neutral:false ~accum:Ir.Ops.Arg2
              ~t:tgt ~lhs_is_grad:false
              ~shape_logic:(Shape.Broadcast
                              (Shape.Pointwise_bin, (x.Tensor.shape),
                                (y.Tensor.shape)))
              ~rhs:(Ir.Assignments.Binop
                      {
                        op = Ir.Ops.Mul;
                        rhs1 =
                          (Tensor.buffer_of ~is_grad:false ~is_merge:false x);
                        rhs2 =
                          (Tensor.buffer_of ~is_grad:false ~is_merge:false y)
                      }))])
let logic_compose_empty =
  let open! NTDSL.O in
    fun tgt x y ->
      Ir.Assignments.sequence
        (let __cd_fwd1 =
           if Tensor.is_fwd_root tgt
           then Tensor.embed_forward_code tgt
           else Ir.Assignments.empty_comp in
         let __cd_fwd2 =
           if Tensor.is_fwd_root x
           then Tensor.embed_forward_code x
           else Ir.Assignments.empty_comp in
         let __cd_fwd3 =
           if Tensor.is_fwd_root y
           then Tensor.embed_forward_code y
           else Ir.Assignments.empty_comp in
         [__cd_fwd1;
         __cd_fwd2;
         __cd_fwd3;
         Ir.Assignments.to_comp
           (Tensor.raw_accum ~initialize_neutral:false ~accum:Ir.Ops.Arg2
              ~t:tgt ~lhs_is_grad:false
              ~shape_logic:(Shape.Broadcast
                              (Shape.Compose, (x.Tensor.shape),
                                (y.Tensor.shape)))
              ~rhs:(Ir.Assignments.Binop
                      {
                        op = Ir.Ops.Mul;
                        rhs1 =
                          (Tensor.buffer_of ~is_grad:false ~is_merge:false x);
                        rhs2 =
                          (Tensor.buffer_of ~is_grad:false ~is_merge:false y)
                      }))])
let logic_ternary_pointwise_empty =
  let open! NTDSL.O in
    fun tgt x y z ->
      Ir.Assignments.sequence
        (let __cd_fwd1 =
           if Tensor.is_fwd_root tgt
           then Tensor.embed_forward_code tgt
           else Ir.Assignments.empty_comp in
         let __cd_fwd2 =
           if Tensor.is_fwd_root x
           then Tensor.embed_forward_code x
           else Ir.Assignments.empty_comp in
         let __cd_fwd3 =
           if Tensor.is_fwd_root y
           then Tensor.embed_forward_code y
           else Ir.Assignments.empty_comp in
         let __cd_fwd4 =
           if Tensor.is_fwd_root z
           then Tensor.embed_forward_code z
           else Ir.Assignments.empty_comp in
         [__cd_fwd1;
         __cd_fwd2;
         __cd_fwd3;
         __cd_fwd4;
         Ir.Assignments.to_comp
           (Tensor.raw_accum ~initialize_neutral:false ~accum:Ir.Ops.Arg2
              ~t:tgt ~lhs_is_grad:false
              ~shape_logic:(Shape.Broadcast_tern
                              (Shape.Pointwise_tern, (x.Tensor.shape),
                                (y.Tensor.shape), (z.Tensor.shape)))
              ~rhs:(Ir.Assignments.Ternop
                      {
                        op = Ir.Ops.Where;
                        rhs1 =
                          (Tensor.buffer_of ~is_grad:false ~is_merge:false x);
                        rhs2 =
                          (Tensor.buffer_of ~is_grad:false ~is_merge:false y);
                        rhs3 =
                          (Tensor.buffer_of ~is_grad:false ~is_merge:false z)
                      }))])
let logic_accumulate_empty =
  let open! NTDSL.O in
    fun tgt x y z ->
      Ir.Assignments.sequence
        (let __cd_fwd1 =
           if Tensor.is_fwd_root tgt
           then Tensor.embed_forward_code tgt
           else Ir.Assignments.empty_comp in
         let __cd_fwd2 =
           if Tensor.is_fwd_root x
           then Tensor.embed_forward_code x
           else Ir.Assignments.empty_comp in
         let __cd_fwd3 =
           if Tensor.is_fwd_root y
           then Tensor.embed_forward_code y
           else Ir.Assignments.empty_comp in
         let __cd_fwd4 =
           if Tensor.is_fwd_root z
           then Tensor.embed_forward_code z
           else Ir.Assignments.empty_comp in
         [__cd_fwd1;
         __cd_fwd2;
         __cd_fwd3;
         __cd_fwd4;
         Ir.Assignments.to_comp
           (Tensor.raw_accum ~initialize_neutral:false ~accum:Ir.Ops.Arg2
              ~t:tgt ~lhs_is_grad:false
              ~shape_logic:(Shape.Broadcast_tern
                              (Shape.Compose_accumulate, (x.Tensor.shape),
                                (y.Tensor.shape), (z.Tensor.shape)))
              ~rhs:(Ir.Assignments.Ternop
                      {
                        op = Ir.Ops.FMA;
                        rhs1 =
                          (Tensor.buffer_of ~is_grad:false ~is_merge:false x);
                        rhs2 =
                          (Tensor.buffer_of ~is_grad:false ~is_merge:false y);
                        rhs3 =
                          (Tensor.buffer_of ~is_grad:false ~is_merge:false z)
                      }))])
let logic_unary_compose =
  let open! NTDSL.O in
    fun tgt x ->
      Ir.Assignments.sequence
        (let __cd_fwd1 =
           if Tensor.is_fwd_root tgt
           then Tensor.embed_forward_code tgt
           else Ir.Assignments.empty_comp in
         let __cd_fwd2 =
           if Tensor.is_fwd_root x
           then Tensor.embed_forward_code x
           else Ir.Assignments.empty_comp in
         [__cd_fwd1;
         __cd_fwd2;
         Ir.Assignments.to_comp
           (Tensor.raw_accum ~initialize_neutral:false ~accum:Ir.Ops.Arg2
              ~t:tgt ~lhs_is_grad:false
              ~shape_logic:(Shape.Transpose
                              (([%ocaml.error
                                  "ppx_ocannl %cd: ~logic:\"@\" is a shortcut valid only for binary and ternary assignments"]),
                                (x.Tensor.shape)))
              ~rhs:(Ir.Assignments.Unop
                      {
                        op = Ir.Ops.Identity;
                        rhs =
                          (Tensor.buffer_of ~is_grad:false ~is_merge:false x)
                      }))])
let logic_unary_compose_empty =
  let open! NTDSL.O in
    fun tgt x ->
      Ir.Assignments.sequence
        (let __cd_fwd1 =
           if Tensor.is_fwd_root tgt
           then Tensor.embed_forward_code tgt
           else Ir.Assignments.empty_comp in
         let __cd_fwd2 =
           if Tensor.is_fwd_root x
           then Tensor.embed_forward_code x
           else Ir.Assignments.empty_comp in
         [__cd_fwd1;
         __cd_fwd2;
         Ir.Assignments.to_comp
           (Tensor.raw_accum ~initialize_neutral:false ~accum:Ir.Ops.Arg2
              ~t:tgt ~lhs_is_grad:false
              ~shape_logic:(Shape.Transpose
                              (([%ocaml.error
                                  "ppx_ocannl %cd: ~logic:\"@\" is a shortcut valid only for binary and ternary assignments"]),
                                (x.Tensor.shape)))
              ~rhs:(Ir.Assignments.Unop
                      {
                        op = Ir.Ops.Identity;
                        rhs =
                          (Tensor.buffer_of ~is_grad:false ~is_merge:false x)
                      }))])
let logic_binary_transpose =
  let open! NTDSL.O in
    fun tgt x y ->
      Ir.Assignments.sequence
        (let __cd_fwd1 =
           if Tensor.is_fwd_root tgt
           then Tensor.embed_forward_code tgt
           else Ir.Assignments.empty_comp in
         let __cd_fwd2 =
           if Tensor.is_fwd_root x
           then Tensor.embed_forward_code x
           else Ir.Assignments.empty_comp in
         let __cd_fwd3 =
           if Tensor.is_fwd_root y
           then Tensor.embed_forward_code y
           else Ir.Assignments.empty_comp in
         [__cd_fwd1;
         __cd_fwd2;
         __cd_fwd3;
         Ir.Assignments.to_comp
           (Tensor.raw_accum ~initialize_neutral:false ~accum:Ir.Ops.Arg2
              ~t:tgt ~lhs_is_grad:false
              ~shape_logic:(Shape.Broadcast
                              (([%ocaml.error
                                  "ppx_ocannl %cd: ~logic:\"T\" is a shortcut valid only for unary assignments"]),
                                (x.Tensor.shape), (y.Tensor.shape)))
              ~rhs:(Ir.Assignments.Binop
                      {
                        op = Ir.Ops.Mul;
                        rhs1 =
                          (Tensor.buffer_of ~is_grad:false ~is_merge:false x);
                        rhs2 =
                          (Tensor.buffer_of ~is_grad:false ~is_merge:false y)
                      }))])
let logic_binary_transpose_empty =
  let open! NTDSL.O in
    fun tgt x y ->
      Ir.Assignments.sequence
        (let __cd_fwd1 =
           if Tensor.is_fwd_root tgt
           then Tensor.embed_forward_code tgt
           else Ir.Assignments.empty_comp in
         let __cd_fwd2 =
           if Tensor.is_fwd_root x
           then Tensor.embed_forward_code x
           else Ir.Assignments.empty_comp in
         let __cd_fwd3 =
           if Tensor.is_fwd_root y
           then Tensor.embed_forward_code y
           else Ir.Assignments.empty_comp in
         [__cd_fwd1;
         __cd_fwd2;
         __cd_fwd3;
         Ir.Assignments.to_comp
           (Tensor.raw_accum ~initialize_neutral:false ~accum:Ir.Ops.Arg2
              ~t:tgt ~lhs_is_grad:false
              ~shape_logic:(Shape.Broadcast
                              (([%ocaml.error
                                  "ppx_ocannl %cd: ~logic:\"T\" is a shortcut valid only for unary assignments"]),
                                (x.Tensor.shape), (y.Tensor.shape)))
              ~rhs:(Ir.Assignments.Binop
                      {
                        op = Ir.Ops.Mul;
                        rhs1 =
                          (Tensor.buffer_of ~is_grad:false ~is_merge:false x);
                        rhs2 =
                          (Tensor.buffer_of ~is_grad:false ~is_merge:false y)
                      }))])
let logic_ternary_transpose =
  let open! NTDSL.O in
    fun tgt x y z ->
      Ir.Assignments.sequence
        (let __cd_fwd1 =
           if Tensor.is_fwd_root tgt
           then Tensor.embed_forward_code tgt
           else Ir.Assignments.empty_comp in
         let __cd_fwd2 =
           if Tensor.is_fwd_root x
           then Tensor.embed_forward_code x
           else Ir.Assignments.empty_comp in
         let __cd_fwd3 =
           if Tensor.is_fwd_root y
           then Tensor.embed_forward_code y
           else Ir.Assignments.empty_comp in
         let __cd_fwd4 =
           if Tensor.is_fwd_root z
           then Tensor.embed_forward_code z
           else Ir.Assignments.empty_comp in
         [__cd_fwd1;
         __cd_fwd2;
         __cd_fwd3;
         __cd_fwd4;
         Ir.Assignments.to_comp
           (Tensor.raw_accum ~initialize_neutral:false ~accum:Ir.Ops.Arg2
              ~t:tgt ~lhs_is_grad:false
              ~shape_logic:(Shape.Broadcast_tern
                              (([%ocaml.error
                                  "ppx_ocannl %cd: ~logic:\"T\" is a shortcut valid only for unary assignments"]),
                                (x.Tensor.shape), (y.Tensor.shape),
                                (z.Tensor.shape)))
              ~rhs:(Ir.Assignments.Ternop
                      {
                        op = Ir.Ops.Where;
                        rhs1 =
                          (Tensor.buffer_of ~is_grad:false ~is_merge:false x);
                        rhs2 =
                          (Tensor.buffer_of ~is_grad:false ~is_merge:false y);
                        rhs3 =
                          (Tensor.buffer_of ~is_grad:false ~is_merge:false z)
                      }))])
let logic_ternary_transpose_empty =
  let open! NTDSL.O in
    fun tgt x y z ->
      Ir.Assignments.sequence
        (let __cd_fwd1 =
           if Tensor.is_fwd_root tgt
           then Tensor.embed_forward_code tgt
           else Ir.Assignments.empty_comp in
         let __cd_fwd2 =
           if Tensor.is_fwd_root x
           then Tensor.embed_forward_code x
           else Ir.Assignments.empty_comp in
         let __cd_fwd3 =
           if Tensor.is_fwd_root y
           then Tensor.embed_forward_code y
           else Ir.Assignments.empty_comp in
         let __cd_fwd4 =
           if Tensor.is_fwd_root z
           then Tensor.embed_forward_code z
           else Ir.Assignments.empty_comp in
         [__cd_fwd1;
         __cd_fwd2;
         __cd_fwd3;
         __cd_fwd4;
         Ir.Assignments.to_comp
           (Tensor.raw_accum ~initialize_neutral:false ~accum:Ir.Ops.Arg2
              ~t:tgt ~lhs_is_grad:false
              ~shape_logic:(Shape.Broadcast_tern
                              (([%ocaml.error
                                  "ppx_ocannl %cd: ~logic:\"T\" is a shortcut valid only for unary assignments"]),
                                (x.Tensor.shape), (y.Tensor.shape),
                                (z.Tensor.shape)))
              ~rhs:(Ir.Assignments.Ternop
                      {
                        op = Ir.Ops.Where;
                        rhs1 =
                          (Tensor.buffer_of ~is_grad:false ~is_merge:false x);
                        rhs2 =
                          (Tensor.buffer_of ~is_grad:false ~is_merge:false y);
                        rhs3 =
                          (Tensor.buffer_of ~is_grad:false ~is_merge:false z)
                      }))])
let logic_one_char =
  let open! NTDSL.O in
    fun tgt x ->
      Ir.Assignments.sequence
        (let __cd_fwd1 =
           if Tensor.is_fwd_root tgt
           then Tensor.embed_forward_code tgt
           else Ir.Assignments.empty_comp in
         let __cd_fwd2 =
           if Tensor.is_fwd_root x
           then Tensor.embed_forward_code x
           else Ir.Assignments.empty_comp in
         [__cd_fwd1;
         __cd_fwd2;
         Ir.Assignments.to_comp
           (Tensor.raw_accum ~initialize_neutral:false ~accum:Ir.Ops.Arg2
              ~t:tgt ~lhs_is_grad:false
              ~shape_logic:(Shape.Transpose
                              ((Shape.Permute ((Shape.einsum_spec "a"), [])),
                                (x.Tensor.shape)))
              ~rhs:(Ir.Assignments.Unop
                      {
                        op = Ir.Ops.Identity;
                        rhs =
                          (Tensor.buffer_of ~is_grad:false ~is_merge:false x)
                      }))])
let logic_transpose_label =
  let open! NTDSL.O in
    fun tgt x ->
      Ir.Assignments.sequence
        (let __cd_fwd1 =
           if Tensor.is_fwd_root tgt
           then Tensor.embed_forward_code tgt
           else Ir.Assignments.empty_comp in
         let __cd_fwd2 =
           if Tensor.is_fwd_root x
           then Tensor.embed_forward_code x
           else Ir.Assignments.empty_comp in
         [__cd_fwd1;
         __cd_fwd2;
         Ir.Assignments.to_comp
           (Tensor.raw_accum ~initialize_neutral:false ~accum:Ir.Ops.Arg2
              ~t:tgt ~lhs_is_grad:false
              ~shape_logic:(Shape.Transpose
                              ((Shape.Permute
                                  ((Shape.einsum_spec "T => T"), [])),
                                (x.Tensor.shape)))
              ~rhs:(Ir.Assignments.Unop
                      {
                        op = Ir.Ops.Identity;
                        rhs =
                          (Tensor.buffer_of ~is_grad:false ~is_merge:false x)
                      }))])
let upper_single =
  let open! TDSL.O in
    let __ocannl_body x =
      TDSL.O.einsum1
        ?node_label:(Some
                       (Ir.Tnode.Label.concat
                          [Ir.Tnode.Label.of_list ["upper_single"];
                          (x.Tensor.value).Ir.Tnode.label]))
        ~capture_dims:[[%ocaml.error
                         "ppx_ocannl: capture label \"A\" is not a valid OCaml value identifier; a capture binds an OCaml variable of that name"]]
        "Ab => A" x in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"upper_single" ~arity:1
        (function | x::[] -> __ocannl_body x | _ -> assert false) in
    fun x ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
        (fun () -> __ocannl_body x)
let upper_multi =
  let open! TDSL.O in
    let __ocannl_body x =
      TDSL.O.einsum1
        ?node_label:(Some
                       (Ir.Tnode.Label.concat
                          [Ir.Tnode.Label.of_list ["upper_multi"];
                          (x.Tensor.value).Ir.Tnode.label]))
        ~capture_dims:[[%ocaml.error
                         "ppx_ocannl: capture label \"Batch\" is not a valid OCaml value identifier; a capture binds an OCaml variable of that name"]]
        "Batch, feat => Batch" x in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"upper_multi" ~arity:1
        (function | x::[] -> __ocannl_body x | _ -> assert false) in
    fun x ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
        (fun () -> __ocannl_body x)
let keyword_in =
  let open! TDSL.O in
    let __ocannl_body x =
      TDSL.O.einsum1
        ?node_label:(Some
                       (Ir.Tnode.Label.concat
                          [Ir.Tnode.Label.of_list ["keyword_in"];
                          (x.Tensor.value).Ir.Tnode.label]))
        ~capture_dims:[[%ocaml.error
                         "ppx_ocannl: capture label \"in\" is not a valid OCaml value identifier; a capture binds an OCaml variable of that name"]]
        "in, out => out" x in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"keyword_in" ~arity:1
        (function | x::[] -> __ocannl_body x | _ -> assert false) in
    fun x ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
        (fun () -> __ocannl_body x)
let keyword_mod =
  let open! TDSL.O in
    let __ocannl_body x =
      TDSL.O.einsum1
        ?node_label:(Some
                       (Ir.Tnode.Label.concat
                          [Ir.Tnode.Label.of_list ["keyword_mod"];
                          (x.Tensor.value).Ir.Tnode.label]))
        ~capture_dims:[[%ocaml.error
                         "ppx_ocannl: capture label \"mod\" is not a valid OCaml value identifier; a capture binds an OCaml variable of that name"]]
        "mod, out => out" x in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"keyword_mod" ~arity:1
        (function | x::[] -> __ocannl_body x | _ -> assert false) in
    fun x ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
        (fun () -> __ocannl_body x)
let keyword_effect =
  let open! TDSL.O in
    let __ocannl_body x =
      TDSL.O.einsum1
        ?node_label:(Some
                       (Ir.Tnode.Label.concat
                          [Ir.Tnode.Label.of_list ["keyword_effect"];
                          (x.Tensor.value).Ir.Tnode.label]))
        ~capture_dims:[[%ocaml.error
                         "ppx_ocannl: capture label \"effect\" is not a valid OCaml value identifier; a capture binds an OCaml variable of that name"]]
        "effect, out => out" x in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"keyword_effect" ~arity:1
        (function | x::[] -> __ocannl_body x | _ -> assert false) in
    fun x ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
        (fun () -> __ocannl_body x)
let empty_label =
  let open! TDSL.O in
    let __ocannl_body x =
      TDSL.O.einsum1
        ?node_label:(Some
                       (Ir.Tnode.Label.concat
                          [Ir.Tnode.Label.of_list ["empty_label"];
                          (x.Tensor.value).Ir.Tnode.label]))
        ~capture_dims:[[%ocaml.error
                         "ppx_ocannl: capture label \"\" is not a valid OCaml value identifier; a capture binds an OCaml variable of that name"]]
        "a => a" x in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"empty_label" ~arity:1
        (function | x::[] -> __ocannl_body x | _ -> assert false) in
    fun x ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
        (fun () -> __ocannl_body x)
let non_ident_chars =
  let open! TDSL.O in
    let __ocannl_body x =
      TDSL.O.einsum1
        ?node_label:(Some
                       (Ir.Tnode.Label.concat
                          [Ir.Tnode.Label.of_list ["non_ident_chars"];
                          (x.Tensor.value).Ir.Tnode.label]))
        ~capture_dims:[[%ocaml.error
                         "ppx_ocannl: capture label \"1\" is not a valid OCaml value identifier; a capture binds an OCaml variable of that name"];
                      [%ocaml.error
                        "ppx_ocannl: capture label \"a-b\" is not a valid OCaml value identifier; a capture binds an OCaml variable of that name"];
                      [%ocaml.error
                        "ppx_ocannl: capture label \"M.x\" is not a valid OCaml value identifier; a capture binds an OCaml variable of that name"]]
        "a => a" x in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"non_ident_chars" ~arity:1
        (function | x::[] -> __ocannl_body x | _ -> assert false) in
    fun x ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
        (fun () -> __ocannl_body x)
let mixed_valid_invalid =
  let open! TDSL.O in
    let __ocannl_body x =
      let b = Shape.get_variable_ref "b" in
      TDSL.O.einsum1
        ?node_label:(Some
                       (Ir.Tnode.Label.concat
                          [Ir.Tnode.Label.of_list ["mixed_valid_invalid"];
                          (x.Tensor.value).Ir.Tnode.label]))
        ~capture_dims:[[%ocaml.error
                         "ppx_ocannl: capture label \"A\" is not a valid OCaml value identifier; a capture binds an OCaml variable of that name"];
                      b] "Ab => A" x in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"mixed_valid_invalid" ~arity:1
        (function | x::[] -> __ocannl_body x | _ -> assert false) in
    fun x ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
        (fun () -> __ocannl_body x)
let cd_upper =
  let open! NTDSL.O in
    fun x ->
      Tensor.consume_forward_code
        (NTDSL.O.einsum1
           ~capture_dims:[[%ocaml.error
                            "ppx_ocannl: capture label \"A\" is not a valid OCaml value identifier; a capture binds an OCaml variable of that name"]]
           "Ab => A" x)
let logic_upper =
  let open! NTDSL.O in
    fun tgt x ->
      Ir.Assignments.sequence
        (let __cd_fwd1 =
           if Tensor.is_fwd_root tgt
           then Tensor.embed_forward_code tgt
           else Ir.Assignments.empty_comp in
         let __cd_fwd2 =
           if Tensor.is_fwd_root x
           then Tensor.embed_forward_code x
           else Ir.Assignments.empty_comp in
         [__cd_fwd1;
         __cd_fwd2;
         Ir.Assignments.to_comp
           (Tensor.raw_accum ~initialize_neutral:false ~accum:Ir.Ops.Arg2
              ~t:tgt ~lhs_is_grad:false
              ~shape_logic:(Shape.Transpose
                              ((Shape.Permute
                                  ((Shape.einsum_spec "A => A"),
                                    [[%ocaml.error
                                       "ppx_ocannl: capture label \"A\" is not a valid OCaml value identifier; a capture binds an OCaml variable of that name"]])),
                                (x.Tensor.shape)))
              ~rhs:(Ir.Assignments.Unop
                      {
                        op = Ir.Ops.Identity;
                        rhs =
                          (Tensor.buffer_of ~is_grad:false ~is_merge:false x)
                      }))])
let camel_case_ok =
  let open! TDSL.O in
    let __ocannl_body x =
      let aB = Shape.get_variable_ref "aB" in
      TDSL.O.einsum1
        ?node_label:(Some
                       (Ir.Tnode.Label.concat
                          [Ir.Tnode.Label.of_list ["camel_case_ok"];
                          (x.Tensor.value).Ir.Tnode.label]))
        ~capture_dims:[aB] "aB, => aB," x in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"camel_case_ok" ~arity:1
        (function | x::[] -> __ocannl_body x | _ -> assert false) in
    fun x ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
        (fun () -> __ocannl_body x)
let valid_ident_absent =
  let open! TDSL.O in
    let __ocannl_body x =
      let _a =
        [%ocaml.error
          "ppx_ocannl: capture label \"_a\" is absent from einsum spec \"a => a\""] in
      let a' =
        [%ocaml.error
          "ppx_ocannl: capture label \"a'\" is absent from einsum spec \"a => a\""] in
      TDSL.O.einsum1
        ?node_label:(Some
                       (Ir.Tnode.Label.concat
                          [Ir.Tnode.Label.of_list ["valid_ident_absent"];
                          (x.Tensor.value).Ir.Tnode.label]))
        ~capture_dims:[_a; a'] "a => a" x in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"valid_ident_absent" ~arity:1
        (function | x::[] -> __ocannl_body x | _ -> assert false) in
    fun x ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
        (fun () -> __ocannl_body x)
let uppercase_stride =
  let open! TDSL.O in
    let __ocannl_body x =
      TDSL.O.einsum1
        ?node_label:(Some
                       (Ir.Tnode.Label.concat
                          [Ir.Tnode.Label.of_list ["uppercase_stride"];
                          (x.Tensor.value).Ir.Tnode.label]))
        ([%ocaml.error
           "ppx_ocannl: einsum stride \"Stride\" is not a valid OCaml value identifier in spec \"Stride*o<+k => o\""])
        x in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"uppercase_stride" ~arity:1
        (function | x::[] -> __ocannl_body x | _ -> assert false) in
    fun x ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
        (fun () -> __ocannl_body x)
let keyword_dilation =
  let open! NTDSL.O in
    fun x ->
      Tensor.consume_forward_code
        (NTDSL.O.einsum1
           ([%ocaml.error
              "ppx_ocannl: einsum dilation \"in\" is not a valid OCaml value identifier in spec \"o<+in*k => o\""])
           x)
let named_keyword_stride =
  let open! TDSL.O in
    let __ocannl_body x =
      einsum1
        ([%ocaml.error
           "ppx_ocannl: einsum stride \"in\" is not a valid OCaml value identifier in spec \"in*o<+k => o\""])
        x in
    let __ocannl_scheme =
      Tensor.Scheme.For_ppx.deferred ~name:"named_keyword_stride" ~arity:1
        (function | x::[] -> __ocannl_body x | _ -> assert false) in
    fun x ->
      Tensor.Scheme.For_ppx.apply __ocannl_scheme [x]
        (fun () -> __ocannl_body x)
