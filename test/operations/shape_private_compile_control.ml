(* gh-ocannl-1506: Shape.t is a private record, so the closed-shape guard's setters are the only way
   to write a shape. gh-ocannl-1573 extended the same to the rest of gh-ocannl-903's frontier: an
   update step (its projections), a capture reference ([var]) and the [Ir.Indexing.variable_ref] it
   carries ([solved_dim], [solved_sym]). gh-ocannl-1624 closed the frontier: a static symbol's
   fields (its roles [used_as_extent] / [used_as_slice] above all), a tensor node's delayed
   precision, and the Indexing setters, which take the shape writer only [Shape] holds. That is a
   property of the INTERFACE, which nothing executed can observe: this control hands real ocamlc
   programs against the built Shape interface. Reads and pattern matches must compile; an assignment
   to each mutable field, a record literal, a record update and the retired [t_of_sexp] must each be
   rejected with their own diagnostic. Every rejected leg that writes, builds or calls an existing
   name compiled on the base, where the record was public; the two that name what the implementation
   keeps hidden (the writer's constructor, the precision cell's raw setter) were unbound there too,
   and pin that they stay so. A failed compiler launch or a missing include directory cannot pass as
   a rejection: the positive leg runs through the same path, and each negative leg names the
   diagnostic it expects. *)
open Base
open Stdio

let compile ?flags ~compiler ~include_dirs code =
  Compile_control.compile ~prefix:"shape_private_control" ?flags ~compiler ~include_dirs code

(* Compile a real preprocessed frontend module with an appended in-file probe (gh-ocannl-2876).
   Workspace interfaces come from the declared globs and [%{lib:...}] paths (staged inside the copy
   sandbox), while external opam library directories come from the absolute paths recorded in each
   module's [.cmt] load path. *)
let load_in_file_target ~include_dirs ~pp_file ~cmt_file =
  let is_external_dir dir = (not (String.is_empty dir)) && not (Stdlib.Filename.is_relative dir) in
  let infos = Cmt_format.read_cmt cmt_file in
  let visible = include_dirs @ List.filter infos.cmt_loadpath.visible ~f:is_external_dir in
  let hidden = List.filter infos.cmt_loadpath.hidden ~f:is_external_dir in
  (* [Pparse.parse_implementation] reads a marshalled [.pp.ml] without unlinking it;
     [Pparse.read_ast] deletes its input file. *)
  let base_ast = Pparse.parse_implementation ~tool_name:"shape_private_compile_control" pp_file in
  (base_ast, visible, hidden)

let compile_in_file ~flags ~compiler (base_ast, visible, hidden) probe_code =
  Compile_control.compile_file ~prefix:"shape_in_file_control" ~suffix:".pp.ml"
    ~flags:([ "-no-alias-deps"; "-opaque"; "-open"; "Ocannl_tensor" ] @ flags)
    ~compiler ~include_dirs:visible ~hidden_dirs:hidden
    ~write:(fun source ->
      let lexbuf = Lexing.from_string probe_code in
      Lexing.set_filename lexbuf "<in-file-probe>";
      let probe_ast = Parse.implementation lexbuf in
      Pparse.write_ast Pparse.Structure source (base_ast @ probe_ast))
    ()

let prelude =
  "type shape = Ocannl_tensor.Shape.t\n\
   type step = Ocannl_tensor.Shape.update_step\n\
   type dref = Ocannl_tensor.Shape.delayed_var_ref\n\
   type vref = Ir.Indexing.variable_ref\n\
   type ssym = Ir.Indexing.static_symbol\n\
   type tnode = Ir.Tnode.t\n"

let private_write field = [ "Cannot"; "assign"; "field"; field; "of"; "the"; "private"; "type" ]
let private_construction = [ "Cannot"; "create"; "values"; "of"; "the"; "private"; "type" ]

(* gh-ocannl-2993: OCaml 5.4+ reports a constructor at a non-variant type as "This
   pattern/expression should not be a constructor, the expected type is Base.float", whereas OCaml
   5.3 reports the older type-mismatch wording. Each arm requires exit status 2, an [Error]
   diagnostic, and a [Base.float] type error of the matching syntactic kind. *)
let constructor_error_alternatives = function
  | `Pattern ->
      [
        ( false,
          [
            "This";
            "pattern";
            "should";
            "not";
            "be";
            "a";
            "constructor";
            "the";
            "expected";
            "type";
            "is";
            "Base";
            "float";
          ] );
        ( true,
          [
            "but";
            "a";
            "pattern";
            "was";
            "expected";
            "which";
            "matches";
            "values";
            "of";
            "type";
            "Base";
            "float";
          ] );
      ]
  | `Expression ->
      [
        ( false,
          [
            "This";
            "expression";
            "should";
            "not";
            "be";
            "a";
            "constructor";
            "the";
            "expected";
            "type";
            "is";
            "Base";
            "float";
          ] );
        (true, [ "but"; "an"; "expression"; "was"; "expected"; "of"; "type"; "Base"; "float" ]);
      ]

let assert_constructor_rejected ~name kind result =
  let alternatives = constructor_error_alternatives kind in
  let anywhere, expected =
    List.find alternatives ~f:(fun (anywhere, expected) ->
        Compile_control.is_rejected ~anywhere ~expected result)
    |> Option.value ~default:(List.hd_exn alternatives)
  in
  Compile_control.assert_rejected ~anywhere ~name ~expected result

let () =
  let compiler = Stdlib.Sys.argv.(1) in
  (* The frontend library's own alert flags, from the file tensor/dune includes: the words of its
     one list, comment lines dropped. *)
  let dune_words file =
    In_channel.read_lines file
    |> List.filter ~f:(fun l -> not (String.is_prefix (String.lstrip l) ~prefix:";"))
    |> String.concat ~sep:" "
    |> String.map ~f:(function '(' | ')' -> ' ' | c -> c)
    |> String.split_on_chars ~on:[ ' '; '\t' ]
    |> List.filter ~f:(Fn.non String.is_empty)
  in
  let frontend_flags = dune_words Stdlib.Sys.argv.(2) in
  (* The alerts the root [dune] file makes errors in every directory. *)
  let repository_alerts =
    let rec pairs = function
      | "-alert" :: spec :: rest -> "-alert" :: spec :: pairs rest
      | _ :: rest -> pairs rest
      | [] -> []
    in
    pairs (dune_words Stdlib.Sys.argv.(3))
  in
  let row_pp = Stdlib.Sys.argv.(4) in
  let row_cmt = Stdlib.Sys.argv.(5) in
  let shape_pp = Stdlib.Sys.argv.(6) in
  let shape_cmt = Stdlib.Sys.argv.(7) in
  let tensor_pp = Stdlib.Sys.argv.(8) in
  let tensor_cmt = Stdlib.Sys.argv.(9) in
  (* The directories of the interfaces the snippets reach: Shape's own, Ir's (for the capture
     reference's [variable_ref] and a step's projections), and Base's for field types. *)
  let include_dirs =
    List.map (List.drop (Array.to_list Stdlib.Sys.argv) 10) ~f:Stdlib.Filename.dirname
  in
  Compile_control.assert_compiles ~name:"reading and pattern-matching a shape's fields compiles"
    (compile ~compiler ~include_dirs
       (prelude
      ^ "let read (sh : shape) = sh.closed && sh.id >= 0 && Option.is_none sh.discarded_by\n\
         let matched (sh : shape) = match sh with { closed; batch = _; _ } -> closed\n"));
  Compile_control.assert_compiles
    ~name:
      "reading and matching an update step, a capture reference and its variable_ref, a static \
       symbol and a node's delayed precision compiles, and so do their public constructors"
    (compile ~compiler ~include_dirs
       (prelude
      ^ "let read_step (s : step) = Option.is_none s.unsafe_projections && s.neutral_elem = None\n\
         let match_step (s : step) = match s with { unsafe_projections = None; _ } -> true | _ -> \
         false\n\
         let read_ref (r : dref) =\n\
        \  match r with\n\
        \  | { var = `Not_set_yet; var_ref = { solved_dim = None; _ }; _ } -> true\n\
        \  | _ -> Option.is_some r.var_ref.solved_sym\n\
         let read_vref (v : vref) = v.ref_label\n\
         let fresh_ref : dref = Ocannl_tensor.Shape.get_variable_ref \"d\"\n\
         let fresh_vref : vref = Ir.Indexing.variable_ref \"d\"\n\
         let make = Ocannl_tensor.Shape.make_update_step\n\
         let read_ssym (s : ssym) = s.used_as_extent || s.used_as_slice || Option.is_some \
         s.static_range\n\
         let match_ssym (s : ssym) = match s with { used_as_extent = true; _ } -> true | _ -> false\n\
         let fresh_ssym : ssym =\n\
        \  Ir.Indexing.make_static_symbol ~static_range:2 ~used_as:`Extent (Ir.Indexing.get_symbol \
         ())\n\
         let range (s : ssym) = Ir.Indexing.set_static_range s (Some 3)\n\
         let read_prec (tn : tnode) = Ir.Tnode.Prec_cell.get tn.delayed_prec_unsafe\n"));
  let rejected ?anywhere ?flags name code expected =
    Compile_control.assert_rejected ?anywhere ~name ~expected
      (compile ?flags ~compiler ~include_dirs (prelude ^ code))
  in
  List.iter
    [
      "batch";
      "input";
      "output";
      "batch_padding";
      "input_padding";
      "output_padding";
      "padding_elem";
      "closed";
      "discarded_by";
    ] ~f:(fun field ->
      rejected
        (Printf.sprintf "assigning the %s field is rejected as a private-type write" field)
        (Printf.sprintf "let write (sh : shape) = sh.%s <- sh.%s\n" field field)
        [ "Cannot"; "assign"; "field"; field; "of"; "the"; "private"; "type" ]);
  rejected "a record update of a shape is rejected as a private-type construction"
    "let copy (sh : shape) : shape = { sh with id = 0 }\n"
    [ "Cannot"; "create"; "values"; "of"; "the"; "private"; "type" ];
  rejected "a record literal of a shape is rejected as a private-type construction"
    "let fresh (sh : shape) : shape =\n\
    \  { batch = sh.batch; input = sh.input; output = sh.output; batch_padding = None;\n\
    \    input_padding = None; output_padding = None; padding_elem = None; closed = false;\n\
    \    discarded_by = None; id = 0; debug_name = \"forged\" }\n"
    [ "Cannot"; "create"; "values"; "of"; "the"; "private"; "type" ];
  (* gh-ocannl-1573: the rest of the frontier. *)
  rejected ~anywhere:true "get_projections rejects an unregistered update step"
    "let read (s : step) = Ocannl_tensor.Shape.get_projections s\n"
    [ "expected"; "of"; "type"; "Ocannl_tensor"; "Shape"; "registered_step" ];
  rejected "assigning an update step's projections is rejected as a private-type write"
    "let write (s : step) = s.unsafe_projections <- None\n"
    (private_write "unsafe_projections");
  rejected "a record update of an update step is rejected as a private-type construction"
    "let copy (s : step) : step = { s with unsafe_projections = None }\n" private_construction;
  rejected "a record literal of an update step is rejected as a private-type construction"
    "let forge (s : step) : step =\n\
    \  { shape = s.shape; logic = s.logic; id = s.id; unsafe_projections = None; neutral_elem = \
     None }\n"
    private_construction;
  rejected "assigning a capture reference's binding is rejected as a private-type write"
    "let write (r : dref) = r.var <- `Not_set_yet\n" (private_write "var");
  rejected "a record update of a capture reference is rejected as a private-type construction"
    "let copy (r : dref) : dref = { r with var = `Not_set_yet }\n" private_construction;
  rejected "a record literal of a capture reference is rejected as a private-type construction"
    "let forge (r : dref) : dref = { var_ref = r.var_ref; var = `Not_set_yet; uid = 0 }\n"
    private_construction;
  rejected "assigning a capture reference's solved dimension is rejected as a private-type write"
    "let write (r : dref) = r.var_ref.solved_dim <- Some 3\n" (private_write "solved_dim");
  rejected "assigning a variable_ref's solved symbol is rejected as a private-type write"
    "let write (v : vref) = v.solved_sym <- None\n" (private_write "solved_sym");
  rejected "a record literal of a variable_ref is rejected as a private-type construction"
    "let forge : vref = { ref_label = \"x\"; solved_dim = None; solved_sym = None }\n"
    private_construction;
  rejected "a record update of a variable_ref is rejected as a private-type construction"
    "let copy (v : vref) : vref = { v with solved_dim = Some 1 }\n" private_construction;
  (* gh-ocannl-1624: a static symbol's fields, the shape writer, and a node's delayed precision. *)
  List.iter [ "used_as_extent"; "used_as_slice"; "static_range" ] ~f:(fun field ->
      rejected
        (Printf.sprintf "assigning a static symbol's %s is rejected as a private-type write" field)
        (Printf.sprintf "let write (s : ssym) = s.%s <- s.%s\n" field field)
        (private_write field));
  rejected "a record literal of a static symbol is rejected as a private-type construction"
    "let forge (s : ssym) : ssym =\n\
    \  { static_symbol = s.static_symbol; static_range = None; used_as_extent = true; \
     used_as_slice = false }\n"
    private_construction;
  rejected "a record update of a static symbol is rejected as a private-type construction"
    "let copy (s : ssym) : ssym = { s with used_as_extent = true }\n" private_construction;
  (* The setters' first argument is the writer: a call without it is a type error naming it. The
     words before the expected type vary across compiler releases, so the run is matched alone. *)
  let wanting_writer =
    [ "but"; "an"; "expression"; "was"; "expected"; "of"; "type"; "Ir"; "Indexing"; "shape_writer" ]
  in
  rejected ~anywhere:true "solving a variable_ref without the shape writer is a type error"
    "let write (v : vref) = Ir.Indexing.set_solved_dim v 3\n" wanting_writer;
  rejected ~anywhere:true
    "solving a variable_ref to a symbol without the shape writer is a type error"
    "let write (v : vref) (s : ssym) = Ir.Indexing.set_solved_sym v s\n" wanting_writer;
  rejected ~anywhere:true "committing a role without the shape writer is a type error"
    "let write (s : ssym) = Ir.Indexing.commit_role s `Extent\n" wanting_writer;
  rejected "the shape writer has no constructor to forge it with"
    "let forge : Ir.Indexing.shape_writer = Ir.Indexing.Shape_writer\n"
    [ "Unbound"; "constructor"; "Ir"; "Indexing"; "Shape_writer" ];
  rejected "assigning a node's delayed precision is rejected as a private-type write"
    "let write (tn : tnode) = tn.delayed_prec_unsafe <- tn.delayed_prec_unsafe\n"
    (private_write "delayed_prec_unsafe");
  rejected "a node's precision cell offers no raw setter"
    "let write (tn : tnode) = Ir.Tnode.Prec_cell.set tn.delayed_prec_unsafe (Ir.Tnode.Specified \
     Ir.Ops.half)\n"
    [ "Unbound"; "value"; "Ir"; "Tnode"; "Prec_cell"; "set" ];
  rejected "deserializing a shape is no longer offered"
    "let parse = Ocannl_tensor.Shape.t_of_sexp\n"
    [ "Unbound"; "value"; "Ocannl_tensor"; "Shape"; "t_of_sexp" ];
  (* Row E5 (FND-15): Tnode.t is a private record, so construction and mutation go through Tnode. *)
  Compile_control.assert_compiles
    ~name:"reading and pattern-matching a tensor node's fields compiles"
    (compile ~compiler ~include_dirs
       (prelude
      ^ "let read_tn (tn : tnode) =\n\
        \  tn.id >= 0 && tn.uid >= 0 && Ir.Tnode.known_host_constant tn\n\
        \  && tn.zero_valid\n\
        \  && Option.is_none tn.slice_of && Option.is_none tn.code_name\n\
         let match_tn (tn : tnode) = match tn with { zero_valid; bounds = _; kind_cell = _; _ } -> \
         zero_valid\n\
         let mutate_tn (tn : tnode) =\n\
        \  Ir.Tnode.register_before_accessibility_snapshot (fun () -> ())\n"));
  List.iter [ "bounds"; "kind_cell"; "zero_valid"; "slice_of"; "code_name" ] ~f:(fun field ->
      rejected
        (Printf.sprintf "assigning a tensor node's %s is rejected as a private-type write" field)
        (Printf.sprintf "let write (tn : tnode) = tn.%s <- tn.%s\n" field field)
        (private_write field));
  List.iter
    [ ("memory mode intent", "None"); ("observable", "true") ]
    ~f:(fun (label, rhs) ->
      let field = String.tr label ~target:' ' ~replacement:'_' in
      rejected ~anywhere:true
        ("a tensor node has no " ^ label ^ " field to write")
        (Printf.sprintf "let write (tn : tnode) = tn.Ir.Tnode.%s <- %s\n" field rhs)
        [ "Unbound"; "record"; "field"; "Ir"; "Tnode"; field ]);
  rejected ~anywhere:true "writing an element of a tensor node's dimensions is rejected"
    "let write (tn : tnode) = (Lazy.force tn.dims).(0) <- 9\n" [ "Indexing"; "Dims"; "t" ];
  rejected "a record update of a tensor node is rejected as a private-type construction"
    "let copy (tn : tnode) : tnode = { tn with id = 0 }\n" private_construction;
  rejected "a record literal of a tensor node is rejected as a private-type construction"
    "let forge (tn : tnode) : tnode =\n\
    \  { storage_prec = tn.storage_prec; dims = tn.dims; padding = tn.padding;\n\
    \    precision_from_data = false; layout_at_creation = false;\n\
    \    id = 0; namespace = \"ocannl\"; uid = 0; label = tn.label;\n\
    \    delayed_prec_unsafe = tn.delayed_prec_unsafe; bounds = Ir.Tnode.Bounds_unknown;\n\
    \    kind_cell = tn.kind_cell;\n\
    \    zero_valid = false; slice_of = None;\n\
    \    code_name = None }\n"
    private_construction;
  rejected "a tensor node's before_accessibility_snapshot ref is hidden"
    "let hook = Ir.Tnode.before_accessibility_snapshot\n"
    [ "Unbound"; "value"; "Ir"; "Tnode"; "before_accessibility_snapshot" ];
  (* gh-ocannl-2846: [Tnode.Create] carries the [frontend_unrecorded] alert, which the frontend
     library compiles as an error, so a frontend node is created only by Tensor's recording
     constructor, the one site that waives it. The probes compile under the root dune's silencing
     followed by the flags the frontend library includes from [tensor/frontend_alert_flags.sexp].
     The alert is on the module, so no creator in it is reached without it: not applied, not
     aliased, not through an alias or an open of the module. The waived reference compiles under the
     same flags. *)
  let frontend = [ "-alert"; "-frontend_unrecorded" ] @ frontend_flags in
  Compile_control.assert_compiles
    ~name:"a waived reference to each node creator compiles under the frontend's alert flags"
    (compile ~flags:frontend ~compiler ~include_dirs
       (prelude
      ^ "let create = (Ir.Tnode.Create.node [@alert \"-frontend_unrecorded\"])\n\
         let padded = (Ir.Tnode.Create.from_padded [@alert \"-frontend_unrecorded\"])\n\
         let reshaped = (Ir.Tnode.Create.with_reshape [@alert \"-frontend_unrecorded\"])\n"));
  rejected ~flags:frontend "an applied node creator is refused by the frontend's alert"
    "let make d = Ir.Tnode.Create.node d ~id:0 ~label:Ir.Tnode.Label.empty ~unpadded_dims:(lazy \
     [||]) ~padding:(lazy None) ()\n"
    [ "alert"; "frontend_unrecorded"; "module"; "Ir"; "Tnode"; "Create" ];
  List.iter
    [
      ("an unapplied node creator", "let alias = Ir.Tnode.Create.from_padded\n");
      ( "an alias of the creators' module",
        "module C = Ir.Tnode.Create\nlet alias = C.with_reshape\n" );
      ("an open of the creators' module", "let alias = Ir.Tnode.Create.(node)\n");
    ]
    ~f:(fun (what, source) ->
      rejected ~flags:frontend
        (what ^ " is refused by the frontend's alert")
        source
        [ "alert"; "frontend_unrecorded"; "module"; "Ir"; "Tnode"; "Create" ]);
  (* The inference session's uncounted writers carry the [session_boundary] alert, an error in the
     frontend library: an ordinary writer that reaches for one in place of [Session.set] does not
     compile, and a boundary that waives it does. *)
  let frontend = [ "-alert"; "-session_boundary" ] @ frontend in
  Compile_control.assert_compiles
    ~name:
      "a boundary waiving the alert writes the session uncounted under the frontend's alert flags"
    (compile ~flags:frontend ~compiler ~include_dirs
       (prelude
      ^ "let reset (c : int Ocannl_tensor.Session.cell) =\n\
        \  (Ocannl_tensor.Session.set_at_boundary [@alert \"-session_boundary\"]) c 0\n\
         let rollback s = (Ocannl_tensor.Session.restore [@alert \"-session_boundary\"]) s\n\
         let drop () = Ocannl_tensor.Row.drop_symbol_roles () [@@alert \"-session_boundary\"]\n"));
  rejected ~flags:frontend "an ordinary writer's uncounted write is refused by the frontend's alert"
    "let claim (c : int Ocannl_tensor.Session.cell) = Ocannl_tensor.Session.set_at_boundary c 1\n"
    [ "alert"; "session_boundary"; "Ocannl_tensor"; "Session"; "set_at_boundary" ];
  List.iter
    [
      ("Session", "restore");
      ("Row", "restore_globals");
      ("Row", "drop_symbol_roles");
      ("Row", "commit_symbol_roles");
      ("Row", "retire_closed_variables");
      ("Shape", "unsafe_reinitialize");
      ("Shape.Checkpoint", "rewind");
    ]
    ~f:(fun (m, writer) ->
      rejected ~flags:frontend
        (Printf.sprintf "an unwaived %s.%s is refused by the frontend's alert" m writer)
        (Printf.sprintf "let alias = Ocannl_tensor.%s.%s\n" m writer)
        ([ "alert"; "session_boundary"; "Ocannl_tensor" ] @ String.split m ~on:'.' @ [ writer ]));
  (* gh-ocannl-2876: in-file later callers of internal and nested raw boundaries are refused against
     the real preprocessed frontend modules, while explicitly waived references compile. *)
  let in_file_ok name target probe =
    Compile_control.assert_compiles ~name (compile_in_file ~flags:frontend ~compiler target probe)
  in
  let in_file_rejected name target probe expected =
    Compile_control.assert_rejected ~name ~expected
      (compile_in_file ~flags:frontend ~compiler target probe)
  in
  let shape_target = load_in_file_target ~include_dirs ~pp_file:shape_pp ~cmt_file:shape_cmt in
  in_file_ok "in-file waived references to Shape's internal boundaries compile" shape_target
    "let _w1 = (close_session [@alert \"-session_boundary\"])\n\
     let _w2 = (restore_after_check [@alert \"-session_boundary\"])\n\
     let _w3 = (Checkpoint.rewind [@alert \"-session_boundary\"])\n";
  in_file_rejected "an in-file unwaived Shape close_session is refused by the frontend's alert"
    shape_target "let _bad = close_session\n"
    [ "alert"; "session_boundary"; "close_session" ];
  in_file_rejected
    "an in-file unwaived Shape restore_after_check is refused by the frontend's alert" shape_target
    "let _bad = restore_after_check\n"
    [ "alert"; "session_boundary"; "restore_after_check" ];
  in_file_rejected "an in-file unwaived Shape Checkpoint.rewind is refused by the frontend's alert"
    shape_target "let _bad = Checkpoint.rewind\n"
    [ "alert"; "session_boundary"; "Checkpoint"; "rewind" ];
  in_file_rejected "Shape Scheme.restore_after_check is no longer bound outside Boundary"
    shape_target "let _bad = Scheme.restore_after_check\n"
    [ "Unbound"; "value"; "Scheme"; "restore_after_check" ];
  (* gh-ocannl-2990 (SHP-9): padding_elem is float option; the unreachable Some None state is
     gone. *)
  Compile_control.assert_compiles ~name:"reading and matching padding_elem as float option compiles"
    (compile ~compiler ~include_dirs
       (prelude
      ^ "let read_pad (sh : shape) : float option = sh.padding_elem\n\
         let match_pad (sh : shape) = match sh.padding_elem with None -> 0. | Some v -> v\n"));
  assert_constructor_rejected
    ~name:"matching padding_elem against Some None is rejected as a type error" `Pattern
    (compile ~compiler ~include_dirs
       (prelude
      ^ "let bad (sh : shape) = match sh.padding_elem with Some None -> true | _ -> false\n"));
  assert_constructor_rejected
    ~name:"an in-file set_padding_elem with Some None is rejected as a type error" `Expression
    (compile_in_file ~flags:frontend ~compiler shape_target
       "let _bad (sh : t) = set_padding_elem sh (Some None)\n");
  let tensor_target = load_in_file_target ~include_dirs ~pp_file:tensor_pp ~cmt_file:tensor_cmt in
  in_file_ok "in-file waived references to Tensor's internal boundaries compile" tensor_target
    "let _w1 = (Boundary.record_checkpoint [@alert \"-session_boundary\"])\n\
     let _w2 = (Boundary.restore_checkpoint [@alert \"-session_boundary\"])\n";
  in_file_rejected
    "an in-file unwaived Tensor Boundary.record_checkpoint is refused by the frontend's alert"
    tensor_target "let _bad = Boundary.record_checkpoint\n"
    [ "alert"; "session_boundary"; "Boundary"; "record_checkpoint" ];
  in_file_rejected
    "an in-file unwaived Tensor Boundary.restore_checkpoint is refused by the frontend's alert"
    tensor_target "let _bad = Boundary.restore_checkpoint\n"
    [ "alert"; "session_boundary"; "Boundary"; "restore_checkpoint" ];
  in_file_rejected "bare Tensor record_checkpoint is unbound outside Boundary" tensor_target
    "let _bad = record_checkpoint\n"
    [ "Unbound"; "value"; "record_checkpoint" ];
  in_file_rejected "bare Tensor restore_checkpoint is unbound outside Boundary" tensor_target
    "let _bad = restore_checkpoint\n"
    [ "Unbound"; "value"; "restore_checkpoint" ];
  let row_target = load_in_file_target ~include_dirs ~pp_file:row_pp ~cmt_file:row_cmt in
  in_file_ok "in-file waived references to Row's boundaries compile" row_target
    "let _w1 = (Restore.globals [@alert \"-session_boundary\"])\n\
     let _w2 = (retire_closed_variables [@alert \"-session_boundary\"])\n";
  in_file_rejected "an in-file unwaived Row Restore.globals is refused by the frontend's alert"
    row_target "let _bad = Restore.globals\n"
    [ "alert"; "session_boundary"; "Restore"; "globals" ];
  in_file_rejected
    "an in-file unwaived Row retire_closed_variables is refused by the frontend's alert" row_target
    "let _bad = retire_closed_variables\n"
    [ "alert"; "session_boundary"; "retire_closed_variables" ];
  (* The node registry and the session hooks are reached only through Tnode's named functions. *)
  List.iter [ "registry"; "prec_write_hook"; "session_gate"; "validity_check" ] ~f:(fun hidden ->
      rejected
        (Printf.sprintf "Tnode.%s is hidden" hidden)
        (Printf.sprintf "let hidden = Ir.Tnode.%s\n" hidden)
        [ "Unbound"; "value"; "Ir"; "Tnode"; hidden ]);
  rejected "Tnode.Registry is hidden" "module R = Ir.Tnode.Registry\n"
    [ "Unbound"; "module"; "Ir"; "Tnode"; "Registry" ];
  (* gh-ocannl-2846 (Y4c-1): Ir.Tnode.Label.t is abstract with no equality or string projection.
     Composition, rendering, and sexp serialization compile; matching tn.label as a list, calling
     the retired label/label_name projections, or passing a debug name where a Label.t is expected
     are rejected at compile time. *)
  Compile_control.assert_compiles ~name:"composing, printing, serializing Ir.Tnode.Label.t compiles"
    (compile ~compiler ~include_dirs
       (prelude
      ^ "let compose (tn : tnode) =\n\
        \  let l1 = Ir.Tnode.Label.of_string \"w\" in\n\
        \  let l2 = Ir.Tnode.Label.of_list [ \"a\"; \"b\" ] in\n\
        \  let l3 = Ir.Tnode.Label.cons \"tile\" tn.label in\n\
        \  let l4 = Ir.Tnode.Label.append l1 l2 in\n\
        \  let l5 = Ir.Tnode.Label.concat [ Ir.Tnode.Label.empty; l3; l4 ] in\n\
        \  let _s = Stdlib.Format.asprintf \"%a %a\" (Ir.Tnode.Label.pp ~sep:\"_\") l5 \
         Ir.Tnode.pp_label_name tn in\n\
        \  Ir.Tnode.Label.sexp_of_t l5\n"));
  Compile_control.assert_compiles
    ~name:
      "NTDSL.offsets and partially applied Tensor.term preserve Tensor.op_fun for param \
       initializers"
    (compile ~compiler ~include_dirs
       (prelude
      ^ "open Ocannl_tensor.Operation.DSL_modules\n\
         let offsets_init () = TDSL.param ~param_init:NTDSL.offsets \"w\" ~output_dims:[ 4 ] ()\n\
         let custom_term_init () =\n\
        \  Tensor.param\n\
        \    ~t:(Tensor.term ?init_data:None ~fetch_op:(Constant 0.) ~grad_spec:Prohibit_grad)\n\
        \    \"w\" ~output_dims:[ 4 ] ()\n"));
  rejected ~anywhere:true "matching tn.label as a string list is rejected as a type error"
    "let is_fragment (tn : tnode) = match tn.label with \"fragment\" :: _ -> true | _ -> false\n"
    [ "which"; "matches"; "values"; "of"; "type"; "Ir"; "Tnode"; "Label"; "t" ];
  rejected ~anywhere:true "joining tn.label with String.concat is rejected as a type error"
    "let joined (tn : tnode) = Stdlib.String.concat \"_\" tn.label\n"
    [ "but"; "an"; "expression"; "was"; "expected"; "of"; "type"; "string"; "list" ];
  rejected "retired Ir.Tnode.label projection is unbound" "let f (tn : tnode) = Ir.Tnode.label tn\n"
    [ "Unbound"; "value"; "Ir"; "Tnode"; "label" ];
  rejected "retired Ir.Tnode.label_name projection is unbound"
    "let f (tn : tnode) = Ir.Tnode.label_name tn\n"
    [ "Unbound"; "value"; "Ir"; "Tnode"; "label_name" ];
  rejected "Ir.Tnode.Label exports no equal"
    "let eq (a : Ir.Tnode.Label.t) (b : Ir.Tnode.Label.t) = Ir.Tnode.Label.equal a b\n"
    [ "Unbound"; "value"; "Ir"; "Tnode"; "Label"; "equal" ];
  rejected "Ir.Tnode.Label exports no to_string"
    "let s (l : Ir.Tnode.Label.t) = Ir.Tnode.Label.to_string l\n"
    [ "Unbound"; "value"; "Ir"; "Tnode"; "Label"; "to_string" ];
  rejected ~anywhere:true "passing debug_name where Ir.Tnode.Label.t is expected is a type error"
    "let bad (tn : tnode) = Ir.Tnode.Label.cons \"tile\" (Ir.Tnode.debug_name tn)\n"
    [ "expected"; "of"; "type"; "Ir"; "Tnode"; "Label"; "t" ];
  (* gh-ocannl-2846 (Y4c-2): Ir.Tnode.Debug_name.t is abstract with no equality, ordering, or string
     projection, sealing Tnode.debug_name, tn.code_name, and Tensor.debug_name. *)
  Compile_control.assert_compiles
    ~name:
      "rendering and serializing Ir.Tnode.Debug_name.t (debug_name, code_name, Tensor.debug_name) \
       compiles"
    (compile ~compiler ~include_dirs
       (prelude
      ^ "let render (tn : tnode) (t : Ocannl_tensor.Tensor.t) =\n\
        \  let dn : Ir.Tnode.Debug_name.t = Ir.Tnode.debug_name tn in\n\
        \  let tdn : Ir.Tnode.Debug_name.t = Ocannl_tensor.Tensor.debug_name t in\n\
        \  let _s = Stdlib.Format.asprintf \"%a %a\" Ir.Tnode.Debug_name.pp dn \
         Ir.Tnode.Debug_name.pp tdn in\n\
        \  Stdlib.Printf.fprintf Stdlib.stderr \"%a\" Ir.Tnode.Debug_name.output dn;\n\
        \  let _sx = Ir.Tnode.Debug_name.sexp_of_t dn in\n\
        \  Option.iter (fun cn -> Stdlib.Printf.fprintf Stdlib.stderr \"%a\" \
         Ir.Tnode.Debug_name.output cn) tn.code_name\n"));
  rejected ~anywhere:true "matching Ir.Tnode.debug_name as a string is rejected as a type error"
    "let is_fragment (tn : tnode) = match Ir.Tnode.debug_name tn with \"fragment\" -> true | _ -> \
     false\n"
    [ "which"; "matches"; "values"; "of"; "type"; "Ir"; "Tnode"; "Debug_name"; "t" ];
  rejected ~anywhere:true
    "comparing Ir.Tnode.debug_name with String.equal is rejected as a type error"
    "let eq (tn : tnode) = Stdlib.String.equal (Ir.Tnode.debug_name tn) \"w\"\n"
    [ "This"; "expression"; "has"; "type"; "Ir"; "Tnode"; "Debug_name"; "t" ];
  rejected ~anywhere:true "matching tn.code_name payload as a string is rejected as a type error"
    "let is_x (tn : tnode) = match tn.code_name with Some \"x\" -> true | _ -> false\n"
    [ "which"; "matches"; "values"; "of"; "type"; "Ir"; "Tnode"; "Debug_name"; "t" ];
  rejected ~anywhere:true
    "comparing Tensor.debug_name with String.starts_with is rejected as a type error"
    "let pref (t : Ocannl_tensor.Tensor.t) = Stdlib.String.starts_with ~prefix:\"w\" \
     (Ocannl_tensor.Tensor.debug_name t)\n"
    [ "but"; "an"; "expression"; "was"; "expected"; "of"; "type"; "string" ];
  rejected ~anywhere:true "passing debug_name as a string component of Label.cons is a type error"
    "let bad (tn : tnode) = Ir.Tnode.Label.cons (Ir.Tnode.debug_name tn) tn.label\n"
    [ "This"; "expression"; "has"; "type"; "Ir"; "Tnode"; "Debug_name"; "t" ];
  rejected "Ir.Tnode.Debug_name exports no equal"
    "let eq (a : Ir.Tnode.Debug_name.t) (b : Ir.Tnode.Debug_name.t) = Ir.Tnode.Debug_name.equal a b\n"
    [ "Unbound"; "value"; "Ir"; "Tnode"; "Debug_name"; "equal" ];
  rejected "Ir.Tnode.Debug_name exports no compare"
    "let cmp (a : Ir.Tnode.Debug_name.t) (b : Ir.Tnode.Debug_name.t) = Ir.Tnode.Debug_name.compare \
     a b\n"
    [ "Unbound"; "value"; "Ir"; "Tnode"; "Debug_name"; "compare" ];
  rejected "Ir.Tnode.Debug_name exports no to_string"
    "let s (d : Ir.Tnode.Debug_name.t) = Ir.Tnode.Debug_name.to_string d\n"
    [ "Unbound"; "value"; "Ir"; "Tnode"; "Debug_name"; "to_string" ];
  (* gh-ocannl-2665: a node's namespace and the backend name the autotuner sees are abstract, with
     nothing to decide by. The rejected bodies are the dispatches the retired label-dispatch scan
     was written against: a role read off the namespace (gh-ocannl-1722), a backend's kind read off
     its name (gh-ocannl-1723). *)
  let driver body =
    "module F (D : Autotune_core.Driver) = struct\n  let f (ctx : D.ctx) = " ^ body ^ "\nend\n"
  in
  Compile_control.assert_compiles
    ~name:
      "showing a node's namespace and looking a node up by one compiles, and so does showing the \
       tuner's backend name beside asking the driver for its facts"
    (compile ~compiler ~include_dirs
       (prelude
      ^ "let show (tn : tnode) =\n\
        \  let _sx = Ir.Tnode.Namespace.sexp_of_t tn.namespace in\n\
        \  Stdlib.Format.asprintf \"%a\" Ir.Tnode.Namespace.pp tn.namespace\n\
         let lookup id = Ir.Tnode.find_namespaced ~namespace:\"tile\" ~id\n"
       ^ driver
           "\n\
           \    let _s = Stdlib.Format.asprintf \"%a\" Ir.Backend_intf.Backend_name.pp\n\
           \      (D.backend_name ctx) in\n\
           \    D.same_backend ctx ctx\n\
           \    && Ir.Backend_intf.binds_hardware_grid (D.backend_facts ctx)"));
  rejected ~anywhere:true "comparing tn.namespace with String.equal is rejected as a type error"
    "let is_tile (tn : tnode) = Base.String.equal tn.namespace \"tile\"\n"
    [ "has"; "type"; "Ir"; "Tnode"; "Namespace"; "t" ];
  rejected ~anywhere:true "matching tn.namespace as a string is rejected as a type error"
    "let is_tile (tn : tnode) = match tn.namespace with \"tile\" -> true | _ -> false\n"
    [ "which"; "matches"; "values"; "of"; "type"; "Ir"; "Tnode"; "Namespace"; "t" ];
  rejected ~anywhere:true "keying a string-keyed table by tn.namespace is rejected as a type error"
    "let remember (table : (string, tnode) Base.Hashtbl.t) (tn : tnode) =\n\
    \  Base.Hashtbl.set table ~key:tn.namespace ~data:tn\n"
    [ "has"; "type"; "Ir"; "Tnode"; "Namespace"; "t" ];
  List.iter [ "equal"; "compare"; "to_string"; "of_string" ] ~f:(fun value ->
      rejected
        ("Ir.Tnode.Namespace exports no " ^ value)
        (Printf.sprintf "let f = Ir.Tnode.Namespace.%s\n" value)
        [ "Unbound"; "value"; "Ir"; "Tnode"; "Namespace"; value ]);
  rejected ~anywhere:true
    "testing the tuner's backend name for a substring is rejected as a type error"
    (driver "Base.String.is_substring (D.backend_name ctx) ~substring:\"cuda\"")
    [ "has"; "type"; "Ir"; "Backend_intf"; "Backend_name"; "t" ];
  rejected ~anywhere:true "matching the tuner's backend name is rejected as a type error"
    (driver "match D.backend_name ctx with \"metal\" -> true | _ -> false")
    [ "which"; "matches"; "values"; "of"; "type"; "Ir"; "Backend_intf"; "Backend_name"; "t" ];
  List.iter [ "equal"; "compare"; "to_string" ] ~f:(fun value ->
      rejected
        ("Ir.Backend_intf.Backend_name exports no " ^ value)
        (Printf.sprintf "let f = Ir.Backend_intf.Backend_name.%s\n" value)
        [ "Unbound"; "value"; "Ir"; "Backend_intf"; "Backend_name"; value ]);
  let differing =
    {|let disagree (tn:tnode) (o:Ir.Low_level.optimized) =
      let place (mode:Ir.Tnode.memory_mode) = Ir.Low_level.with_placements o
        (Ir.Tnode.Placements.update o.optimize_ctx.placements tn mode (Ir.Tnode.Site "99:test-setup")) in
      [place Local; place On_device]
|}
  in
  rejected ~anywhere:true "a transform cannot return kernels with independent placements"
    (differing ^ "let bad tn : Ir.Backend_intf.lowered_transform = fun o -> Ok (disagree tn o)\n")
    [ "expected"; "of"; "type"; "Ir"; "Low_level"; "Scheduled" ];
  Compile_control.assert_compiles ~name:"routine construction and kernel code update compile"
    (compile ~compiler ~include_dirs
       (prelude ^ differing
      ^ {|let good : Ir.Backend_intf.lowered_transform = fun o -> Ok (Ir.Low_level.Scheduled.whole o)
        let code (k:Ir.Low_level.kernel) : Ir.Low_level.kernel = { k with llc = Noop }
|}
       ));
  rejected ~anywhere:true "a kernel cannot carry a placement context"
    "let bad (k:Ir.Low_level.kernel) (o:Ir.Low_level.optimized) : Ir.Low_level.kernel = {k with \
     optimize_ctx=o.optimize_ctx}\n"
    [ "expected"; "of"; "type"; "Base"; "unit" ];
  rejected ~anywhere:true "a kernel cannot carry traced records"
    "let bad (k:Ir.Low_level.kernel) (o:Ir.Low_level.optimized) : Ir.Low_level.kernel = {k with \
     traced_store=o.traced_store}\n"
    [ "expected"; "of"; "type"; "Ir"; "Tnode"; "t_set" ];
  (* ahrefs/ocannl#1000 Slice 3 (Y1a, §8.1 Reader purity): Placements.open_ and Placements.sealed
     are abstract and distinct types, and Never_virtual cannot inhabit Tnode.decision. *)
  Compile_control.assert_compiles
    ~name:"two-phase Placements.open_ / sealed and Tnode.decision API compiles"
    (compile ~compiler ~include_dirs
       (prelude
      ^ "let roundtrip (tn : tnode) (nodes : Ir.Tnode.t_set) =\n\
        \  let prov = Ir.Tnode.Site \"99:test-setup\" in\n\
        \  let o = Ir.Tnode.Placements.start Ir.Tnode.Placements.empty_sealed in\n\
        \  let _p : Ir.Tnode.decision option = Ir.Tnode.Placements.peek o tn in\n\
        \  let _r1 = Ir.Tnode.Placements.propose o tn Ir.Tnode.Local prov in\n\
        \  let _r2 = Ir.Tnode.Placements.propose_never_virtual o tn prov in\n\
        \  let _d : Ir.Tnode.decision = Ir.Tnode.Placements.seal_node o tn in\n\
        \  let s = Ir.Tnode.Placements.seal o ~nodes ~writers:nodes ~provenance:prov in\n\
        \  let _d2 : Ir.Tnode.decision = Ir.Tnode.Placements.decided_exn s tn in\n\
        \  Ir.Tnode.Placements.decided s tn\n"));
  rejected ~anywhere:true "passing Placements.open_ to Placements.decided is a type error"
    "let bad (o : Ir.Tnode.Placements.open_) (tn : tnode) = Ir.Tnode.Placements.decided o tn\n"
    [ "expected"; "of"; "type"; "Ir"; "Tnode"; "Placements"; "sealed" ];
  rejected ~anywhere:true "passing Placements.open_ to Placements.decided_exn is a type error"
    "let bad (o : Ir.Tnode.Placements.open_) (tn : tnode) = Ir.Tnode.Placements.decided_exn o tn\n"
    [ "expected"; "of"; "type"; "Ir"; "Tnode"; "Placements"; "sealed" ];
  rejected ~anywhere:true "passing Placements.open_ to Placements.start is a type error"
    "let bad (o : Ir.Tnode.Placements.open_) = Ir.Tnode.Placements.start o\n"
    [ "expected"; "of"; "type"; "Ir"; "Tnode"; "Placements"; "sealed" ];
  rejected ~anywhere:true "passing Placements.sealed to Placements.propose is a type error"
    "let bad (s : Ir.Tnode.Placements.sealed) (tn : tnode) =\n\
    \  Ir.Tnode.Placements.propose s tn Ir.Tnode.On_device (Ir.Tnode.Site \"99:test-setup\")\n"
    [ "expected"; "of"; "type"; "Ir"; "Tnode"; "Placements"; "open_" ];
  rejected ~anywhere:true
    "passing Placements.sealed to Placements.propose_never_virtual is a type error"
    "let bad (s : Ir.Tnode.Placements.sealed) (tn : tnode) =\n\
    \  Ir.Tnode.Placements.propose_never_virtual s tn (Ir.Tnode.Site \"99:test-setup\")\n"
    [ "expected"; "of"; "type"; "Ir"; "Tnode"; "Placements"; "open_" ];
  rejected ~anywhere:true "passing Placements.sealed to Placements.peek is a type error"
    "let bad (s : Ir.Tnode.Placements.sealed) (tn : tnode) = Ir.Tnode.Placements.peek s tn\n"
    [ "expected"; "of"; "type"; "Ir"; "Tnode"; "Placements"; "open_" ];
  rejected ~anywhere:true "passing Placements.sealed to Placements.seal is a type error"
    "let bad (s : Ir.Tnode.Placements.sealed) (nodes : Ir.Tnode.t_set) =\n\
    \  Ir.Tnode.Placements.seal s ~nodes ~writers:nodes ~provenance:(Ir.Tnode.Site \
     \"99:test-setup\")\n"
    [ "expected"; "of"; "type"; "Ir"; "Tnode"; "Placements"; "open_" ];
  rejected ~anywhere:true "passing Placements.sealed to Placements.seal_node is a type error"
    "let bad (s : Ir.Tnode.Placements.sealed) (tn : tnode) = Ir.Tnode.Placements.seal_node s tn\n"
    [ "expected"; "of"; "type"; "Ir"; "Tnode"; "Placements"; "open_" ];
  rejected ~anywhere:true "Never_virtual cannot inhabit Tnode.decision"
    "let bad : Ir.Tnode.decision = Ir.Tnode.Never_virtual\n"
    [ "expected"; "belonging"; "to"; "the"; "variant"; "type"; "Ir"; "Tnode"; "decision" ];
  rejected ~anywhere:true "Placements.sealed is abstract and has no accessible decisions field"
    "let bad (s : Ir.Tnode.Placements.sealed) = s.decisions\n"
    [ "Unbound"; "record"; "field"; "decisions" ];
  rejected ~anywhere:true "Placements.open_ is abstract and has no accessible proposals field"
    "let bad (o : Ir.Tnode.Placements.open_) = o.proposals\n"
    [ "Unbound"; "record"; "field"; "proposals" ];
  (* ahrefs/ocannl#1000 Slice 6 (Y1c, §8.1 Reader purity): layout, validation and code generation
     take a sealed routine only, and a schedule transform an open one only. The compiled leg spells
     every form the refused ones do, so a refusal is of the stage and not of the spelling. *)
  let sealed_readers ~stage =
    Printf.sprintf
      "module Render (B : Ir.C_syntax.C_syntax_config) = struct\n\
      \  module S = Ir.C_syntax.C_syntax (B)\n\
      \  let ctx (r : %s) = S.create_render_ctx ~name:\"r\" r\n\
       end\n"
      stage
    :: Printf.sprintf
         "module Compile (B : Ir.Backend_impl.Lowered_backend) = struct\n\
         \  let code (r : %s) = B.compile ~name:\"r\" Ir.Indexing.Empty r\n\
          end\n"
         stage
    :: Printf.sprintf
         "let validate (r : %s) =\n\
         \  Ir.Schedule.check_parallel ~warp_size:0 ~reassociable:(fun _ -> false)\n\
         \    ~fork_join:false r.optimize_ctx.placements r.llc\n"
         stage
    :: [ Printf.sprintf "let interface (r : %s) = Ir.Low_level.input_and_output_nodes r\n" stage ]
  in
  let sealed_routine = [ "Low_level"; "sealed_routine" ] in
  let transform ~stage = Printf.sprintf "let transform (r : %s) = Ir.Schedule.apply [] r\n" stage in
  Compile_control.assert_compiles
    ~name:"sealed routines reach code generation and open ones reach schedule transforms"
    (compile ~compiler ~include_dirs
       (prelude
       ^ String.concat (sealed_readers ~stage:"Ir.Low_level.sealed_routine")
       ^ transform ~stage:"Ir.Low_level.optimized"
       ^ "let candidate (r : Ir.Low_level.sealed_routine) =\n\
         \  Ir.Schedule.apply [] (Ir.Low_level.reopen r)\n"));
  List.iter2_exn
    [
      ("C_syntax", sealed_routine);
      ("Lowered_backend.compile", sealed_routine);
      ("Schedule.check_parallel", [ "Tnode"; "Placements"; "sealed" ]);
      ("input_and_output_nodes", sealed_routine);
    ]
    (sealed_readers ~stage:"Ir.Low_level.optimized")
    ~f:(fun (reader, wanted) source ->
      rejected ~anywhere:true
        ("passing an open placement to " ^ reader ^ " is a type error")
        source
        ([ "expected"; "of"; "type"; "Ir" ] @ wanted));
  (* ahrefs/ocannl#2665: a renderer has nothing to decline. A kernel is compiled from the evidence
     that it is legal, the evidence comes from the judgment alone, and so does every way of building
     a typed decline at [Backend_codegen]. *)
  let render body =
    "module Render (B : Ir.C_syntax.C_syntax_config) (B2 : Ir.C_syntax.C_syntax_config) = struct\n\
    \  module S = Ir.C_syntax.C_syntax (B)\n\
    \  module S2 = Ir.C_syntax.C_syntax (B2)\n\
    \  let code (r : Ir.Low_level.sealed_routine) = " ^ body ^ "\nend\n"
  in
  let illegal = "(Ir.Schedule_outcome.Illegal_schedule { check = \"c\"; detail = \"d\" })" in
  Compile_control.assert_compiles
    ~name:
      "judging a kernel then rendering it compiles, and so do matching a violation, matching a \
       typed cause, and raising one at another phase"
    (compile ~flags:repository_alerts ~compiler ~include_dirs
       (prelude
       ^ render "S.compile_proc (Ir.Schedule.or_decline_kernel (S.check_kernel ~name:\"r\" [] r))"
       ^ "let is_race = function Ir.Schedule.Hardware_binding_race _ -> true | _ -> false\n\
          let cause f = try f (); None with Ir.Schedule_outcome.Cause_at (_, c) -> Some c\n\
          let decline () = raise (Ir.Schedule_outcome.transform_decline " ^ illegal ^ ")\n"));
  rejected ~anywhere:true "rendering a sealed routine without its judgment is a type error"
    (render "S.compile_proc r")
    [ "expected"; "of"; "type"; "S"; "legal_kernel" ];
  rejected ~anywhere:true "rendering the judgment's result without asking it is a type error"
    (render "S.compile_proc (S.check_kernel ~name:\"r\" [] r)")
    [ "expected"; "of"; "type"; "S"; "legal_kernel" ];
  rejected ~anywhere:true "rendering another backend's evidence is a type error"
    (render "S2.compile_proc (Ir.Schedule.or_decline_kernel (S.check_kernel ~name:\"r\" [] r))")
    [ "expected"; "of"; "type"; "S2"; "legal_kernel" ];
  rejected "raising Cause_at outside Schedule_outcome is rejected as a private construction"
    ("let decline () = raise (Ir.Schedule_outcome.Cause_at (Ir.Schedule_outcome.Backend_codegen, "
   ^ illegal ^ "))\n")
    [ "Cannot"; "use"; "private"; "constructor"; "Cause_at"; "to"; "create"; "values" ];
  rejected "rebinding Cause_at under another name is rejected"
    "exception Decline = Ir.Schedule_outcome.Cause_at\n"
    [ "The"; "constructor"; "Ir"; "Schedule_outcome"; "Cause_at"; "is"; "private" ];
  rejected "a renderer's own legality violation is rejected as a private construction"
    "let bad (tn : tnode) =\n\
    \  Ir.Schedule.or_decline_kernel\n\
    \    (Error (Ir.Schedule.Dynamic_access_of_transformed_tile { tn; is_write = true }))\n"
    private_construction;
  let codegen_alert = [ "alert"; "codegen_decline"; "Ir"; "Schedule_outcome"; "codegen_decline" ] in
  rejected ~flags:repository_alerts
    "building a render-time decline is refused by the repository's alert"
    ("let decline () = raise (Ir.Schedule_outcome.codegen_decline " ^ illegal ^ ")\n")
    codegen_alert;
  rejected ~flags:repository_alerts
    "a waiver at one render-time decline does not cover the next one in its file"
    ("let waived c = (Ir.Schedule_outcome.codegen_decline [@alert \"-codegen_decline\"]) c\n\
      let decline () = raise (Ir.Schedule_outcome.codegen_decline " ^ illegal ^ ")\n")
    codegen_alert;
  rejected ~anywhere:true "passing a sealed routine to Schedule.apply is a type error"
    (transform ~stage:"Ir.Low_level.sealed_routine")
    [ "expected"; "of"; "type"; "Ir"; "Low_level"; "optimized" ];
  (* ahrefs/ocannl#2923 (row Y3, stage a): lowered IR index vectors are abstract read-only
     [Ir.Indexing.Index_vec.t] and store [debug] fields are immutable. Reading and functional
     updates compile; in-place array writes on [Set]/[Read_get] indices, coercion to [axis_index
     array] (catching a regression to a private alias), and [debug <-] assignments on
     [Set]/[Set_dynamic]/[Set_from_vec] are rejected at compile time. *)
  Compile_control.assert_compiles
    ~name:"reading lowered IR Index_vec.t and store debug fields compiles"
    (compile ~compiler ~include_dirs
       (prelude
      ^ "let read_stmt (stmt : Ir.Low_level.t) =\n\
        \  match stmt with\n\
        \  | Ir.Low_level.Set { idcs; debug; _ }\n\
        \  | Ir.Low_level.Set_dynamic { idcs; debug; _ }\n\
        \  | Ir.Low_level.Set_from_vec { idcs; debug; _ } ->\n\
        \      let _len = Ir.Indexing.Index_vec.length idcs in\n\
        \      let _v2 = Ir.Indexing.Index_vec.with_axis idcs 0 (Ir.Indexing.Fixed_idx 0) in\n\
        \      Stdlib.String.length debug\n\
        \  | _ -> 0\n\
         let read_r (r : Ir.Low_level.read) =\n\
        \  match r with\n\
        \  | Ir.Low_level.Read_get (_, idcs) -> Ir.Indexing.Index_vec.length idcs\n\
        \  | _ -> 0\n"));
  rejected ~anywhere:true "in-place array write on Low_level.Set.idcs is rejected as a type error"
    "let bad (stmt : Ir.Low_level.t) =\n\
    \  match stmt with\n\
    \  | Ir.Low_level.Set { idcs; _ } -> idcs.(0) <- Ir.Indexing.Fixed_idx 0\n\
    \  | _ -> ()\n"
    [
      "Ir"; "Indexing"; "Index_vec"; "t"; "but"; "an"; "expression"; "was"; "expected"; "of"; "type";
    ];
  rejected ~anywhere:true
    "in-place array write on Low_level.Read_get indices is rejected as a type error"
    "let bad (r : Ir.Low_level.read) =\n\
    \  match r with\n\
    \  | Ir.Low_level.Read_get (_, idcs) -> idcs.(0) <- Ir.Indexing.Fixed_idx 0\n\
    \  | _ -> ()\n"
    [
      "Ir"; "Indexing"; "Index_vec"; "t"; "but"; "an"; "expression"; "was"; "expected"; "of"; "type";
    ];
  rejected ~anywhere:true "coercing Index_vec.t to axis_index array is rejected as a type error"
    "let bad (v : Ir.Indexing.Index_vec.t) = (v :> Ir.Indexing.axis_index array)\n"
    [ "Type"; "Ir"; "Indexing"; "Index_vec"; "t"; "is"; "not"; "a"; "subtype"; "of" ];
  rejected "mutating Low_level.Set.debug is rejected as a non-mutable field write"
    "let bad (stmt : Ir.Low_level.t) =\n\
    \  match stmt with\n\
    \  | Ir.Low_level.Set r -> r.debug <- \"x\"\n\
    \  | _ -> ()\n"
    [ "The"; "record"; "field"; "debug"; "is"; "not"; "mutable" ];
  rejected "mutating Low_level.Set_dynamic.debug is rejected as a non-mutable field write"
    "let bad (stmt : Ir.Low_level.t) =\n\
    \  match stmt with\n\
    \  | Ir.Low_level.Set_dynamic r -> r.debug <- \"x\"\n\
    \  | _ -> ()\n"
    [ "The"; "record"; "field"; "debug"; "is"; "not"; "mutable" ];
  rejected "mutating Low_level.Set_from_vec.debug is rejected as a non-mutable field write"
    "let bad (stmt : Ir.Low_level.t) =\n\
    \  match stmt with\n\
    \  | Ir.Low_level.Set_from_vec r -> r.debug <- \"x\"\n\
    \  | _ -> ()\n"
    [ "The"; "record"; "field"; "debug"; "is"; "not"; "mutable" ]
