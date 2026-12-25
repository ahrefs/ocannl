open Base
open Ll_ir
module Tn = Tnode

(* gh-563: the one canonical rendering of lowered code, shared by both digest consumers —
   [analysis_digest] (the analysis cache, consulted inside [optimize]) and
   [Schedule_cache.canonicalize] (schedule replay across sessions). The walk is the same for both:
   index / scalar / statement emission, loop-binder tokens, local-scope alpha renaming, comment
   skipping, opaque-statement handling. What deliberately differs is the {i identity policy} — the
   analysis cache keys tensor nodes and static symbols by identity (a hit reuses the stored code
   verbatim), the schedule cache alpha-renames everything (a hit replays a schedule onto a
   different-but-isomorphic lowering) — and that is exactly what {!Canonical_render.policy}
   parameterizes. Both digests are correctness-critical, so keep the split honest: a new [t] /
   [scalar_t] construct is rendered here and only here (the matches are exhaustive, so it breaks the
   build); a new digest-relevant {i fact} enters here if it belongs to the code itself, or in one
   policy field / one consumer preamble if it is an identity choice or a consumer-specific
   companion. *)
type mma_policy = Opaque_mma | Structural_mma

type policy = {
  emit_tn : Tn.t -> unit;
  emit_free_sym : Indexing.symbol -> unit;
  on_bind_loop : Indexing.symbol -> id:int -> shadowed:bool -> unit;
  mark_incomplete : unit -> unit;
  mma : mma_policy;
  initial_tokens : (Indexing.symbol * string) list;
}

(** Appends the canonical rendering of [llc] to [buf]. Deterministic and allocation-light: the
    caller digests [buf] (usually after its own preamble and companion sections). *)
let emit ~(buf : Buffer.t) (p : policy) (llc : t) : unit =
  let add = Buffer.add_string buf in
  (* The in-scope rendering token per symbol (shadow-aware: inner binders overwrite, and a loop's
     exit restores what its binder overwrote — gh-ocannl-1403 — so a reference after the loop
     reaches [emit_free_sym] rather than rendering as the exited binder's token). *)
  let tokens = Hashtbl.create (module Indexing.Symbol) in
  List.iter p.initial_tokens ~f:(fun (key, data) -> Hashtbl.set tokens ~key ~data);
  (* Every symbol ever bound in this walk, in scope or not: a binder re-binding one is [shadowed]
     even after the earlier binder exited, since a consumer's symbol resolution (the schedule
     cache's first-binding map) is ambiguous either way. *)
  let ever_bound = Hash_set.create (module Indexing.Symbol) in
  List.iter p.initial_tokens ~f:(fun (key, _) -> Hash_set.add ever_bound key);
  let base_count = ref 0 in
  (* Binds [s] for the extent of [in_scope ()], then restores the token it overwrote. *)
  let with_loop_binder s ~in_scope =
    let id = !base_count in
    Int.incr base_count;
    p.on_bind_loop s ~id ~shadowed:(Hash_set.mem ever_bound s);
    Hash_set.add ever_bound s;
    let outer = Hashtbl.find tokens s in
    let tok = "b" ^ Int.to_string id in
    Hashtbl.set tokens ~key:s ~data:tok;
    in_scope tok;
    match outer with
    | Some data -> Hashtbl.set tokens ~key:s ~data
    | None -> Hashtbl.remove tokens s
  in
  let emit_sym s =
    match Hashtbl.find tokens s with Some tok -> add tok | None -> p.emit_free_sym s
  in
  let emit_tn = p.emit_tn in
  (* Local scope ids come from a process-global counter freshly on each lowering (like loop
     symbols), so render their first-occurrence alpha index, not the raw id — otherwise sibling
     lowerings of one local-heavy routine would never agree on a digest. *)
  let scope_alpha = Hashtbl.create (module Scope_id) in
  let emit_scope (id : scope_id) =
    emit_tn id.tn;
    let a = Hashtbl.find_or_add scope_alpha id ~default:(fun () -> Hashtbl.length scope_alpha) in
    add ("." ^ Int.to_string a)
  in
  let emit_idx = function
    | Indexing.Fixed_idx i -> add ("#" ^ Int.to_string i)
    | Indexing.Iterator s -> emit_sym s
    | Indexing.Affine { symbols; offset } ->
        add "(";
        List.iter symbols ~f:(fun (c, s) ->
            add (Int.to_string c ^ "*");
            emit_sym s;
            add "+");
        add (Int.to_string offset ^ ")")
    | Indexing.Sub_axis -> add "_"
    | Indexing.Concat syms ->
        add "cat(";
        List.iter syms ~f:(fun s ->
            emit_sym s;
            add ",");
        add ")"
  in
  let emit_idcs idcs =
    add "[";
    Indexing.Index_vec.iter idcs ~f:(fun idx ->
        emit_idx idx;
        add ",");
    add "]"
  in
  let rec emit_scalar (sc : scalar_t) =
    match sc with
    | Local_scope { id; body; orig_indices; mint } ->
        (* gh-ocannl-687: the mint is part of the program's identity -- it decides which loops the
           action menu may target -- but only the newer, schedule-minted form takes a marker, so
           digests of the code the optimizer produces are unchanged. *)
        add (match mint with Inlined_computation -> "scope(" | Schedule_minted -> "sscope(");
        emit_scope id;
        add ")";
        emit_idcs orig_indices;
        add "{";
        emit body;
        add "}"
    | Get_local id ->
        add "getl(";
        emit_scope id;
        add ")"
    | Get (tn, idcs) ->
        add "get ";
        emit_tn tn;
        emit_idcs idcs
    | Get_dynamic { tn; idcs; dyn_axis; dyn_value } ->
        add "getd ";
        emit_tn tn;
        emit_idcs idcs;
        add ("/" ^ Int.to_string dyn_axis ^ ":");
        emit_arg dyn_value
    | Get_merge_buffer (tn, idcs) ->
        add "getm ";
        emit_tn tn;
        emit_idcs idcs
    | Round_read (r, p) ->
        (* Preserve the pre-gh-ocannl-2871 [Round_prec] wire token so canonical digests of
           rounded-read routines stay unchanged; [Ops.Round_prec] is gone, so no [Unop] can emit
           this token. *)
        add "Round_prec(";
        emit_arg (scalar_of_read r, p);
        add ")"
    | Ternop (op, a, b, c) ->
        add (Sexp.to_string (Ops.sexp_of_ternop op));
        add "(";
        emit_arg a;
        add ",";
        emit_arg b;
        add ",";
        emit_arg c;
        add ")"
    | Binop (op, a, b) ->
        add (Sexp.to_string (Ops.sexp_of_binop op));
        add "(";
        emit_arg a;
        add ",";
        emit_arg b;
        add ")"
    | Unop (op, a) ->
        add (Sexp.to_string (Ops.sexp_of_unop op));
        add "(";
        emit_arg a;
        add ")"
    | Constant f -> add (Float.to_string f)
    | Constant_bits b -> add ("bits:" ^ Int64.to_string b)
    | Embed_index idx ->
        add "ix:";
        emit_idx idx
  and emit_arg ((sc, prec) : scalar_arg) =
    emit_scalar sc;
    add ("@" ^ Sexp.to_string (Ops.sexp_of_prec prec))
  and emit (llc : t) =
    match llc with
    | Noop -> add "nop;"
    (* Comment text is presentational (routine names, debug names): identical code under different
       names shares one digest. *)
    | Comment _ -> add "c;"
    | Staged_compilation _ ->
        p.mark_incomplete ();
        add "staged;"
    | Seq (a, b) ->
        emit a;
        emit b
    | For_loop { index; from_; to_; body; axis } ->
        with_loop_binder index ~in_scope:(fun tok ->
            add
              (Printf.sprintf "for %s=%d..%d@%s{" tok from_ to_
                 (Sexp.to_string (sexp_of_axis_type axis)));
            emit body;
            add "}")
    | Scan_loop { index; from_; to_; direction; carried; body } ->
        (* gh-ocannl-696: the inits render before the binder, in the order they evaluate; a carried
           pair renders as [prev<-next], so swapping the two ids changes the digest. *)
        List.iter carried ~f:(fun { prev; next; init } ->
            add "carry ";
            emit_scope prev;
            add "<-";
            emit_scope next;
            add ":=";
            emit_scalar init;
            add ";");
        with_loop_binder index ~in_scope:(fun tok ->
            add
              (Printf.sprintf "scan %s=%d..%d@%s{" tok from_ to_
                 (Sexp.to_string (sexp_of_scan_direction direction)));
            emit body;
            add "}")
    | Zero_out tn ->
        add "zero ";
        emit_tn tn;
        add ";"
    | Set { tn; idcs; llsc; debug = _ } ->
        add "set ";
        emit_tn tn;
        emit_idcs idcs;
        add ":=";
        emit_scalar llsc;
        add ";"
    | Set_dynamic { tn; idcs; dyn_axis; dyn_value; llsc; debug = _ } ->
        add "setdyn ";
        emit_tn tn;
        emit_idcs idcs;
        add ("@" ^ Int.to_string dyn_axis ^ "=");
        emit_arg dyn_value;
        add ":=";
        emit_scalar llsc;
        add ";"
    | Set_from_vec { tn; idcs; length; vec_unop; arg; debug = _ } ->
        add ("setv" ^ Int.to_string length ^ " ");
        emit_tn tn;
        emit_idcs idcs;
        add (":=" ^ Sexp.to_string (Ops.sexp_of_vec_unop vec_unop));
        add "(";
        emit_arg arg;
        add ");"
    | Set_local (id, sc) ->
        add "setl ";
        emit_scope id;
        add ":=";
        emit_scalar sc;
        add ";"
    | Declare_local { id; needs_init } ->
        add "decl ";
        emit_scope id;
        add (if needs_init then "0;" else ";")
    | Workgroup_barrier -> add "bar;"
    | If { cond; body } ->
        add "if(";
        emit_arg cond;
        add "){";
        emit body;
        add "}"
    | Tile_mma { d; a; b; ta; tb; m; n; k; ldd; lda; ldb; lane; tile; fallback } -> (
        match p.mma with
        | Opaque_mma ->
            p.mark_incomplete ();
            add "mma;"
        | Structural_mma ->
            let operand (tn, idcs) =
              emit_tn tn;
              emit_idcs idcs
            in
            add "mma ";
            operand d;
            operand a;
            operand b;
            add (Printf.sprintf " %b %b %d %d %d %d %d %d " ta tb m n k ldd lda ldb);
            (* A requested geometry is part of the statement's identity; the renderer's own choice
               is not, so [None] renders as before gh-ocannl-619. *)
            Option.iter tile ~f:(fun t ->
                add (Printf.sprintf "tile{%s} " (Register_tile.to_string t)));
            emit_sym lane;
            add "{";
            emit fallback;
            add "}")
  in
  emit llc
