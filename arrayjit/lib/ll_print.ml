open Base
open Ll_ir
module Lazy = Utils.Lazy
module Tn = Tnode
open Indexing.Doc_helpers

let function_header_doc ?name ?static_indices () =
  let open PPrint in
  match (name, static_indices) with
  | Some name, Some static_indices ->
      !^name ^^ space
      ^^ parens (separate comma_sep (List.map ~f:pp_static_symbol static_indices))
      ^^ colon ^^ space
  | Some name, None -> !^name ^^ colon ^^ space
  | _ -> empty

let build_ident_minter ?no_dots ?blacklist ?reserved_prefixes ?reserved llcs =
  let ident_style = Tn.get_style ~arg_name:"ll_ident_style" ?no_dots () in
  let minter =
    Tn.Ident_minter.create ?blacklist ?reserved_prefixes ?reserved ~reserve_id_namespace:true
      ident_style
  in
  let visit = Tn.Ident_minter.visit minter in
  let rec loop (c : t) =
    (match classify_statement c with
    | Scan -> (
        match c with
        | Scan_loop { carried; _ } -> List.iter carried ~f:(fun cr -> visit cr.prev.tn)
        | _ -> ())
    | Zero_write tn | Indexed_write (tn, _) | Dynamic_write tn -> visit tn
    | Local_write -> ( match c with Set_local ({ tn; _ }, _) -> visit tn | _ -> ())
    | Local_decl -> ( match c with Declare_local { id = { tn; _ }; _ } -> visit tn | _ -> ())
    | Cooperative_write { d = d_tn; a = a_tn; b = b_tn } ->
        visit d_tn;
        visit a_tn;
        visit b_tn
    | Benign | Structural | Guard | Sync_effect | Opaque_effect -> ());
    fold_stmt_children ~stmt:(fun () s -> loop s) ~scalar:(fun () s -> loop_scalar s) ~init:() c
  and loop_scalar fc =
    (match fc with
    | Local_scope { id = { tn; _ }; _ }
    | Get_merge_buffer (tn, _)
    | Get (tn, _)
    | Get_dynamic { tn; _ }
    | Get_local { tn; _ } ->
        visit tn
    | _ -> ());
    fold_scalar_children ~stmt:(fun () s -> loop s) ~scalar:(fun () s -> loop_scalar s) ~init:() fc
  in
  Array.iter ~f:loop llcs;
  minter

(* {!get_ident_within_code} without the code-name registration: the identifiers alone, for a reader
   that must spell nodes as a dump does without recording names a dump was never asked for. *)
let mint_idents ?no_dots ?blacklist ?reserved_prefixes ?reserved llcs =
  Tn.Ident_minter.finish ~register:false
    (build_ident_minter ?no_dots ?blacklist ?reserved_prefixes ?reserved llcs)

let get_ident_within_code ?no_dots ?blacklist ?reserved_prefixes ?reserved llcs =
  Tn.Ident_minter.finish ~register:true
    (build_ident_minter ?no_dots ?blacklist ?reserved_prefixes ?reserved llcs)

(* A node's storage precision as a printer may read it: forced already, or specified (which forcing
   cannot change); [None] otherwise. Forcing [storage_prec] settles the precision, after which
   [Tn.update_prec] refuses a change (the forced-read refusal,
   docs/agent-notes/graph-and-autodiff.md), so the public printers never force it. *)
let settled_prec (tn : Tn.t) =
  if Lazy.is_val tn.storage_prec then Some (Lazy.force tn.storage_prec)
  else Tn.get_specified_prec tn

(* The [<prec>] text [output_prec_in_ll_files] appends to a node's name in the public printers. *)
let unforced_prec_text tn =
  match settled_prec tn with Some prec -> Ops.prec_string prec | None -> "unsettled"

(* The precision [to_doc_cstyle] spells a statement's C syntax at, and the note it appends: a node
   whose precision is unsettled is shown at single precision, and the statement says so. *)
let cstyle_prec tn =
  match settled_prec tn with
  | Some prec -> (prec, PPrint.empty)
  | None -> (Ops.single, PPrint.string " /* precision unsettled */")

(* How the public printers show a [Staged_compilation]: its text is its callback's output, and a
   printer that called the callback would run code the renderer calls for the emitted text. *)
let opaque_staged _callback = PPrint.string "/* staged compilation */"

(* Operator spelling and per-statement precision policy for {!doc_of_code_with}: one value for
   C-style dumps ({!cstyle_syntax}) and one for [%cd] dumps ({!cd_syntax}). *)
type ll_syntax = {
  stmt_prec : Tn.t -> Ops.prec * PPrint.document;
  vec_unop :
    Ops.prec -> Ops.vec_unop -> length_doc:PPrint.document -> PPrint.document -> PPrint.document;
  ternop :
    Ops.prec ->
    Ops.ternop ->
    PPrint.document ->
    PPrint.document ->
    PPrint.document ->
    PPrint.document;
  binop : Ops.prec -> Ops.binop -> PPrint.document -> PPrint.document -> PPrint.document;
  unop : Ops.prec -> Ops.unop -> PPrint.document -> PPrint.document;
}

let cstyle_syntax : ll_syntax =
  let open PPrint in
  {
    stmt_prec = cstyle_prec;
    vec_unop =
      (fun prec op ~length_doc:_ arg_doc ->
        let prefix, postfix = Ops.vec_unop_c_syntax prec op in
        string prefix ^^ arg_doc ^^ string postfix);
    ternop =
      (fun prec op v1 v2 v3 ->
        let prefix, comma1, comma2, postfix = Ops.ternop_c_syntax prec op in
        group
          (string prefix ^^ v1 ^^ string comma1 ^^ space ^^ v2 ^^ string comma2 ^^ space ^^ v3
         ^^ string postfix));
    binop =
      (fun prec op v1 v2 ->
        let prefix, infix, postfix = Ops.binop_c_syntax prec op in
        group (string prefix ^^ v1 ^^ string infix ^^ space ^^ v2 ^^ string postfix));
    unop =
      (fun prec op v ->
        let prefix, postfix = Ops.unop_c_syntax prec op in
        string prefix ^^ v ^^ string postfix);
  }

let cd_syntax : ll_syntax =
  let open PPrint in
  {
    stmt_prec = (fun _ -> (Ops.Void_prec, empty));
    vec_unop =
      (fun _prec op ~length_doc arg_doc ->
        string (Ops.vec_unop_cd_syntax op)
        ^^ string "(" ^^ arg_doc ^^ string ", " ^^ length_doc ^^ string ")");
    ternop =
      (fun _prec op v1 v2 v3 ->
        let prefix = Ops.ternop_cd_syntax op in
        group
          (string prefix ^^ parens (v1 ^^ string "," ^^ space ^^ v2 ^^ string "," ^^ space ^^ v3)));
    binop =
      (fun _prec op v1 v2 ->
        if Ops.is_binop_nice_infix op then
          let infix = Ops.binop_cd_syntax op in
          group (parens (v1 ^^ space ^^ string infix ^^ space ^^ v2))
        else
          let prefix = Ops.binop_cd_fallback_syntax op in
          group (string prefix ^^ parens (v1 ^^ string "," ^^ space ^^ v2)));
    unop =
      (fun _prec op v ->
        let prefix = Ops.unop_cd_syntax op in
        string prefix ^^ parens v);
  }

(* The shared printer behind {!to_doc_cstyle}, {!to_doc}, {!ll_dump_doc}, and
   {!store_source_printer}, spelling nodes through [ident_label] and operators through [syntax].
   [staged] prints a [Staged_compilation] from its callback. *)
let doc_of_code_with ~syntax ~(ident_label : Tn.t -> string) ~staged =
  let open PPrint in
  let doc_ident la =
    let base = string (ident_label la) in
    if Utils.get_global_flag ~default:false ~arg_name:"output_prec_in_ll_files" then
      base ^^ string ("<" ^ unforced_prec_text la ^ ">")
    else base
  in
  let doc_local { tn; scope_id } = string (scope_local_prefix scope_id) ^^ doc_ident tn in

  let rec doc_of_code c =
    match c with
    | Noop -> empty
    | Seq (c1, c2) ->
        let docs =
          List.filter_map [ c1; c2 ] ~f:(function Noop -> None | c -> Some (doc_of_code c))
        in
        separate hardline docs
    | For_loop { index = i; from_; to_; body; axis } ->
        let header =
          string (axis_type_label axis ^ " ")
          ^^ pp_symbol i ^^ string " = " ^^ int from_ ^^ string " to " ^^ int to_ ^^ string " {"
        in
        let body_doc = nest 2 (break 1 ^^ doc_of_code body) in
        group (header ^^ body_doc ^^ break 1 ^^ string "}")
    | Scan_loop { index = i; from_; to_; direction; carried; body } ->
        let dir = match direction with Forward -> "" | Backward -> " backward" in
        let carry { prev; next; init } =
          let prec, note = syntax.stmt_prec prev.tn in
          doc_local prev ^^ string " <- " ^^ doc_local next ^^ string " := "
          ^^ doc_of_float prec init ^^ note
        in
        let header =
          string ("scan" ^ dir ^ " ")
          ^^ pp_symbol i ^^ string " = " ^^ int from_ ^^ string " to " ^^ int to_
          ^^ string " carrying ["
          ^^ separate (string "; ") (List.map carried ~f:carry)
          ^^ string "] {"
        in
        let body_doc = nest 2 (break 1 ^^ doc_of_code body) in
        group (header ^^ body_doc ^^ break 1 ^^ string "}")
    | Workgroup_barrier -> string "workgroup_barrier;"
    | Tile_mma
        { d = d_tn, d_idcs; a = a_tn, a_idcs; b = b_tn, b_idcs; ta; tb; m; n; k; lane; fallback; _ }
      ->
        let transposed t = if t then string "^T" else empty in
        let header =
          string (Printf.sprintf "tile_mma<%dx%dx%d>@" m n k)
          ^^ pp_symbol lane ^^ string " " ^^ doc_ident d_tn
          ^^ brackets (pp_indices d_idcs)
          ^^ string " += " ^^ doc_ident a_tn
          ^^ brackets (pp_indices a_idcs)
          ^^ transposed ta ^^ string " * " ^^ doc_ident b_tn
          ^^ brackets (pp_indices b_idcs)
          ^^ transposed tb ^^ string " fallback {"
        in
        group (header ^^ nest 2 (break 1 ^^ doc_of_code fallback) ^^ break 1 ^^ string "}")
    | If { cond = c, cprec; body } ->
        let header = string "if " ^^ doc_of_float cprec c ^^ string " != 0 {" in
        group (header ^^ nest 2 (break 1 ^^ doc_of_code body) ^^ break 1 ^^ string "}")
    | Zero_out tn -> string "zero_out " ^^ doc_ident tn ^^ string ";"
    | Set p ->
        let prec, note = syntax.stmt_prec p.tn in
        group
          (doc_ident p.tn
          ^^ brackets (pp_indices p.idcs)
          ^^ string " := " ^^ doc_of_float prec p.llsc ^^ string ";" ^^ note)
    | Set_dynamic p ->
        let prec, note = syntax.stmt_prec p.tn in
        let v, vprec = p.dyn_value in
        group
          (doc_ident p.tn
          ^^ brackets (pp_indices p.idcs)
          ^^ string (Printf.sprintf "@dyn[%d]=" p.dyn_axis)
          ^^ parens (doc_of_float vprec v)
          ^^ string " := " ^^ doc_of_float prec p.llsc ^^ string ";" ^^ note)
    | Set_from_vec p ->
        let prec, note = syntax.stmt_prec p.tn in
        (* TODO: this assumes argument is generated from the high-level code, which means it is
           either Get or Local_scope -- they don't need precision. *)
        let arg_scalar, _arg_prec = p.arg in
        let length_doc = string ("<" ^ Int.to_string p.length ^ ">") in
        let vec_result =
          syntax.vec_unop prec p.vec_unop ~length_doc (doc_of_float Ops.Void_prec arg_scalar)
        in
        group
          (doc_ident p.tn
          ^^ brackets (pp_indices p.idcs)
          ^^ length_doc ^^ string " := " ^^ vec_result ^^ string ";" ^^ note)
    | Comment message -> string ("/* " ^ message ^ " */")
    | Staged_compilation callback -> staged callback
    | Set_local (id, llsc) ->
        let prec, note = syntax.stmt_prec id.tn in
        group (doc_local id ^^ string " := " ^^ doc_of_float prec llsc ^^ string ";" ^^ note)
    | Declare_local { id; _ } -> group (string "declare " ^^ doc_local id ^^ string ";")
  and doc_of_float prec value =
    match value with
    | Local_scope { id; body; _ } ->
        group
          (doc_local id ^^ string " {"
          ^^ nest 2 (break 1 ^^ doc_of_code body)
          ^^ break 1 ^^ string "}")
    | Get_local id -> doc_local id
    | Get_merge_buffer (source, idcs) ->
        group (doc_ident source ^^ string ".merge" ^^ brackets (pp_indices idcs))
    | Get (tn, idcs) -> group (doc_ident tn ^^ brackets (pp_indices idcs))
    | Get_dynamic { tn; idcs; dyn_axis; dyn_value = v, vprec } ->
        group
          (doc_ident tn
          ^^ brackets (pp_indices idcs)
          ^^ string (Printf.sprintf "@dyn[%d]=" dyn_axis)
          ^^ parens (doc_of_float vprec v))
    | Constant c -> string (Utils.decimal_float_literal c)
    | Constant_bits i -> string (Printf.sprintf "0x%LX" i)
    | Embed_index idx ->
        let idx_doc = pp_axis_index idx in
        if PPrint.is_empty idx_doc then string "0" else idx_doc
    | Ternop (op, (v1, _), (v2, _), (v3, _)) ->
        syntax.ternop prec op (doc_of_float prec v1) (doc_of_float prec v2) (doc_of_float prec v3)
    | Binop (Arg1, (v1, _), _v2) -> doc_of_float prec v1
    | Binop (Arg2, _v1, (v2, _)) -> doc_of_float prec v2
    | Binop (op, (v1, _), (v2, _)) ->
        syntax.binop prec op (doc_of_float prec v1) (doc_of_float prec v2)
    | Unop (Identity, (v, _)) -> doc_of_float prec v
    | Round_read (r, t) ->
        string ("round_" ^ Ops.prec_string t) ^^ parens (doc_of_float t (scalar_of_read r))
    | Unop (op, (v, _)) -> syntax.unop prec op (doc_of_float prec v)
  in
  doc_of_code

let to_doc_with ~syntax ~staged ?name ?static_indices () llc =
  let doc_of_code = doc_of_code_with ~syntax ~ident_label:(mint_idents [| llc |]) ~staged in
  PPrint.(hardline ^^ nest 2 (function_header_doc ?name ?static_indices () ^^ doc_of_code llc))

let to_doc_cstyle ?name ?static_indices () llc =
  to_doc_with ~syntax:cstyle_syntax ~staged:opaque_staged ?name ?static_indices () llc

let to_doc ?name ?static_indices () llc =
  to_doc_with ~syntax:cd_syntax ~staged:opaque_staged ?name ?static_indices () llc

(* The [.ll] dumps [optimize] writes: {!to_doc}'s text, except that a [Staged_compilation] prints
   its callback's output. Uses {!mint_idents} and {!unforced_prec_text} (via {!settled_prec}) so
   dumping registers no code names and forces no unsettled storage precision. *)
let ll_dump_doc ~name ~static_indices llc =
  to_doc_with ~syntax:cd_syntax ~staged:(fun callback -> callback ()) ~name ~static_indices () llc

let store_source_text doc =
  let b = Buffer.create 100 in
  PPrint.ToBuffer.pretty 0.7 100 b doc;
  Buffer.contents b

let store_source_printer ?reserved llcs =
  let doc_of_code =
    doc_of_code_with ~syntax:cd_syntax ~ident_label:(mint_idents ?reserved llcs)
      ~staged:opaque_staged
  in
  fun stmt -> store_source_text (doc_of_code stmt)

module For_optimize = struct
  let dump source ~name ~static_indices llc =
    Option.iter source ~f:(fun callback -> callback (ll_dump_doc ~name ~static_indices llc))
end
