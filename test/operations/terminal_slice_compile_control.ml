(* gh-ocannl-2853: terminal [Fetch (Slice _)] is retired from [Tensor.fetch_op] and
   [Shape.terminal_fetch_op], while [Ir.Assignments.Slice] remains for [Operation.slice] ([@|]) and
   low-level IR. That exclusion is a property of the interface, which nothing executed can observe:
   this control hands real ocamlc programs against the built Tensor, Shape and Ir interfaces.
   Positive legs (valid terminal fetches, [Shape.Terminal], and [Ir.Assignments.Fetch] with [Slice])
   must compile; each negative leg attempting to construct a terminal [Slice] or call the retired
   [Shape.register_node_shape] must be rejected with its expected compiler diagnostic. *)
open Base
open Stdio
open Verdict.Claims

let compile ~compiler ~include_dirs code =
  let source = Stdlib.Filename.temp_file "terminal_slice_control" ".ml" in
  let output = Stdlib.Filename.chop_suffix source ".ml" ^ ".cmo" in
  Exn.protect
    ~f:(fun () ->
      Out_channel.write_all source ~data:code;
      let ((status, _, _) as child) =
        Fresh_process.run ~exe:compiler
          ([ "-color"; "never"; "-w"; "-a" ]
          @ List.concat_map include_dirs ~f:(fun dir -> [ "-I"; dir ])
          @ [ "-c"; "-o"; output; source ])
      in
      (status, Fresh_process.output child))
    ~finally:(fun () ->
      List.iter
        [ source; output; Stdlib.Filename.chop_suffix source ".ml" ^ ".cmi" ]
        ~f:(fun path -> if Stdlib.Sys.file_exists path then Stdlib.Sys.remove path))

let words text =
  String.split_on_chars text ~on:[ ' '; '\t'; '\n'; '\r'; ':'; '"'; '.'; ','; '('; ')' ]
  |> List.filter ~f:(Fn.non String.is_empty)

let contains_run text run =
  let rec go = function
    | [] -> false
    | _ :: rest as ws -> List.is_prefix ws ~prefix:run ~equal:String.equal || go rest
  in
  go (words text)

let () =
  let compiler = Stdlib.Sys.argv.(1) in
  let include_dirs =
    List.map (List.drop (Array.to_list Stdlib.Sys.argv) 2) ~f:Stdlib.Filename.dirname
  in
  let positive, positive_log =
    compile ~compiler ~include_dirs
      "let ok_const () = Ocannl_tensor.Tensor.term ~fetch_op:(Constant 1.) ()\n\
       let ok_range () = Ocannl_tensor.Tensor.term ~fetch_op:Range_over_offsets ()\n\
       let ok_shape_term : Ocannl_tensor.Shape.logic =\n\
      \  Ocannl_tensor.Shape.Terminal { is_param = false; logic = Fetch (Constant 0.) }\n\
       let ok_ir_slice (array : Ir.Tnode.t) (sliced : Ir.Tnode.t)\n\
      \    (batch_idx : Ir.Indexing.static_symbol) : Ir.Assignments.leaf =\n\
      \  Ir.Assignments.Fetch { array; fetch_op = Slice { batch_idx; sliced }; dims = lazy [||] }\n"
  in
  if not (Poly.equal positive (Unix.WEXITED 0)) then eprintf "%s" positive_log;
  p "valid terminal fetches, Shape.Terminal, and Ir.Assignments.Slice compile"
    (Poly.equal positive (Unix.WEXITED 0));
  let rejected ?(anywhere = false) name code expected =
    let status, log = compile ~compiler ~include_dirs code in
    let matched =
      if anywhere then contains_run log [ "Error" ] && contains_run log expected
      else contains_run log ("Error" :: expected)
    in
    let ok = Poly.equal status (Unix.WEXITED 2) && matched in
    if not ok then eprintf "%s:\n%s\n" name log;
    p name ok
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
