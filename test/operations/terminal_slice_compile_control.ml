(* gh-ocannl-2853: terminal [Fetch (Slice _)] is retired from [Tensor.fetch_op] and
   [Shape.terminal_fetch_op], while [Ir.Assignments.Slice] remains for [Operation.slice] ([@|]) and
   low-level IR. That exclusion is a property of the interface, which nothing executed can observe:
   this control hands real ocamlc programs against the built Tensor, Shape and Ir interfaces.
   Positive legs (valid terminal fetches, [Shape.Terminal], and [Ir.Assignments.Fetch] with [Slice])
   must compile; each negative leg attempting to construct a terminal [Slice] or call the retired
   [Shape.register_node_shape] must be rejected with its expected compiler diagnostic. *)
open Base

let () =
  let compiler = Stdlib.Sys.argv.(1) in
  let include_dirs =
    List.map (List.drop (Array.to_list Stdlib.Sys.argv) 2) ~f:Stdlib.Filename.dirname
  in
  let compile = Compile_control.compile ~prefix:"terminal_slice_control" ~compiler ~include_dirs in
  Compile_control.assert_compiles
    ~name:"valid terminal fetches, Shape.Terminal, and Ir.Assignments.Slice compile"
    (compile
       "let ok_const () = Ocannl_tensor.Tensor.term ~fetch_op:(Constant 1.) ()\n\
        let ok_range () = Ocannl_tensor.Tensor.term ~fetch_op:Range_over_offsets ()\n\
        let ok_shape_term : Ocannl_tensor.Shape.logic =\n\
       \  Ocannl_tensor.Shape.Terminal { is_param = false; logic = Fetch (Constant 0.) }\n\
        let ok_ir_slice (array : Ir.Tnode.t) (sliced : Ir.Tnode.t)\n\
       \    (batch_idx : Ir.Indexing.static_symbol) : Ir.Assignments.leaf =\n\
       \  Ir.Assignments.Fetch { array; fetch_op = Slice { batch_idx; sliced }; dims = lazy [||] }\n");
  let rejected ?anywhere name code expected =
    Compile_control.assert_rejected ?anywhere ~name ~expected (compile code)
  in
  rejected ~anywhere:true "Tensor.term with unqualified Slice is rejected"
    "let bad (sliced : Ir.Tnode.t) (batch_idx : Ir.Indexing.static_symbol) =\n\
    \  Ocannl_tensor.Tensor.term ~fetch_op:(Slice { batch_idx; sliced }) ()\n"
    [
      "There";
      "is";
      "no";
      "constructor";
      "Slice";
      "within";
      "type";
      "Ocannl_tensor";
      "Tensor";
      "fetch_op";
    ];
  rejected ~anywhere:true "Tensor.term with Ir.Assignments.Slice is rejected as a type error"
    "let bad (sliced : Ir.Tnode.t) (batch_idx : Ir.Indexing.static_symbol) =\n\
    \  Ocannl_tensor.Tensor.term ~fetch_op:(Ir.Assignments.Slice { batch_idx; sliced }) ()\n"
    [
      "but";
      "a";
      "constructor";
      "was";
      "expected";
      "belonging";
      "to";
      "the";
      "variant";
      "type";
      "Ocannl_tensor";
      "Tensor";
      "fetch_op";
    ];
  rejected ~anywhere:true "Shape.Terminal Fetch with unqualified Slice is rejected"
    "let bad (sliced : Ir.Tnode.t) (batch_idx : Ir.Indexing.static_symbol) :\n\
    \    Ocannl_tensor.Shape.logic =\n\
    \  Ocannl_tensor.Shape.Terminal\n\
    \    { is_param = false; logic = Fetch (Slice { batch_idx; sliced }) }\n"
    [
      "There";
      "is";
      "no";
      "constructor";
      "Slice";
      "within";
      "type";
      "Ocannl_tensor";
      "Shape";
      "terminal_fetch_op";
    ];
  rejected ~anywhere:true
    "Shape.Terminal Fetch with Ir.Assignments.Slice is rejected as a type error"
    "let bad (sliced : Ir.Tnode.t) (batch_idx : Ir.Indexing.static_symbol) :\n\
    \    Ocannl_tensor.Shape.logic =\n\
    \  Ocannl_tensor.Shape.Terminal\n\
    \    { is_param = false; logic = Fetch (Ir.Assignments.Slice { batch_idx; sliced }) }\n"
    [
      "but";
      "a";
      "constructor";
      "was";
      "expected";
      "belonging";
      "to";
      "the";
      "variant";
      "type";
      "Ocannl_tensor";
      "Shape";
      "terminal_fetch_op";
    ];
  rejected "Shape.register_node_shape is retired"
    "let gone = Ocannl_tensor.Shape.register_node_shape\n"
    [ "Unbound"; "value"; "Ocannl_tensor"; "Shape"; "register_node_shape" ]
