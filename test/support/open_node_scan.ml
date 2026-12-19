(** The reader behind [test/operations/open_node_scan] (gh-ocannl-1579, narrowed by gh-ocannl-2846):
    every value [arrayjit/lib/tnode.mli] exports that creates a tensor node carries the
    [frontend_unrecorded] alert.

    A rewind discards exactly the nodes the frontend allocated since the last closure, tracked in
    [Tensor.open_nodes] (gh-ocannl-1505); a frontend creation that is not entered there leaves its
    node alive as a handle across a rewind. The compiler holds the frontend side: the frontend
    library ([tensor/dune]) compiles the [frontend_unrecorded] alert as an error, and [Tensor]'s one
    recording constructor is the only site that waives it. That holds only for the creators that
    carry the alert, and a new exported creator -- a wrapper of [create] -- carries none unless its
    author adds it. This scan holds that half: which values create a node is derived from
    [tnode.ml], never listed, and each one [tnode.mli] exports must carry the alert.

    {1 What it reads}

    - {b The creators are derived.} [arrayjit/lib/tnode.ml]'s top-level values that mint a uid:
      those whose definition mentions its top-level [fresh_uid] (the one source of a node's
      identity), closed over mentions of each other, names resolved lexically through
      {!Lexical_scope} (a local [fresh_uid] is not the real one). A mention is any occurrence of the
      name resolving to that top-level binding, applied or not, so a wrapper or an alias of a
      creator is a creator. Refused: no top-level [fresh_uid]; a mention reaching [fresh_uid] from
      outside a top-level value binding with a variable pattern (a nested module, an extension
      payload, a tuple pattern, module initialization), since the scan would not know what to call
      it.
    - {b The exports} are [arrayjit/lib/tnode.mli]'s [val] declarations at its top level, a literal
      [include sig ... end] read as its items; where a name is declared more than once, the last
      declaration is the export, as the compiler reads it. A creator declared there must carry an
      [[\@\@alert frontend_unrecorded]] attribute (also spelled [ocaml.alert]) in a payload form the
      compiler reads: the name alone or applied to one string literal. A derived creator declared
      nowhere the scan reads is internal to [tnode.ml] and reported as such -- unless the interface
      also holds an include of a named module type ([include Comparator.S ...]), which could export
      it unread: then it is refused, fail-closed.

    {1 What it deliberately does not read}

    - The values an [include] in [tnode.ml] brings in (none reaches [fresh_uid] today), any other
      module of [arrayjit], declarations nested in a module or module type of [tnode.mli] (a creator
      [tnode.ml] defines inside a module is refused by the derivation), and the contents of an
      included named module type.
    - The frontend side: that is the compiler's, through the alert. Nothing checks that
      [tensor/dune] keeps the alert an error or that a waiver sits only in the recording
      constructor; both are spelled in the open where they are made. *)

open Base
open Ppxlib

type creators = {
  names : string list;  (** The derived creators, sorted. *)
  derivation_findings : string list;
}

(** The one source of a node's identity in [tnode.ml]. *)
let seed = "fresh_uid"

(** The alert the frontend library compiles as an error. *)
let alert_name = "frontend_unrecorded"

let parse ~file source = Ocaml_source.parse ~file source

let rec pattern_var (p : pattern) =
  match p.ppat_desc with
  | Ppat_var { txt; _ } -> Some txt
  | Ppat_constraint (inner, _) -> pattern_var inner
  | _ -> None

let line = Ocaml_source.line

(* ---- The creators, from tnode.ml ---- *)

type top = Top of string | Local

let outside = "<outside a top-level value binding>"
let pattern_binding = "<a top-level binding with a non-variable pattern>"

let derive_creators ~file source =
  let structure = parse ~file source in
  let edges = ref [] in
  let current = ref outside in
  let final_env = ref None in
  let top_name (b : value_binding) =
    Option.value (pattern_var b.pvb_pat) ~default:pattern_binding
  in
  let walker =
    object (self)
      inherit [top, unit] Lexical_scope.scoped as super
      method local = Local
      method module_path _ _ = None

      method! ident env { txt; _ } =
        match txt with
        | Lident name -> (
            match Lexical_scope.lookup env name with
            | Some (Top defined) -> edges := (!current, defined) :: !edges
            | Some Local | None -> ())
        | Ldot _ | Lapply _ -> ()

      method! recursive_denotes ~top env bindings =
        if top then List.map bindings ~f:(fun b -> Top (top_name b))
        else super#recursive_denotes ~top env bindings

      method! define ~top env rec_flag bindings ~walk =
        if not top then super#define ~top env rec_flag bindings ~walk
        else
          let denotes = List.map bindings ~f:(fun b -> Top (top_name b)) in
          let inner =
            match rec_flag with
            | Nonrecursive -> env
            | Recursive -> self#bind_group env bindings denotes
          in
          List.iter bindings ~f:(fun b ->
              current := top_name b;
              walk inner b);
          current := outside;
          denotes

      method! finished env = final_env := Some env
    end
  in
  ignore
    (walker#structure { frames = []; modules = Map.empty (module String) } structure : structure);
  let findings = ref [] in
  (match Option.bind !final_env ~f:(fun env -> Lexical_scope.lookup env seed) with
  | Some (Top name) when String.equal name seed -> ()
  | _ ->
      findings :=
        Printf.sprintf "%s: no top-level %s binds a variable, so no creator can be derived from it"
          file seed
        :: !findings);
  let reach = Hash_set.of_list (module String) [ seed ] in
  let rec close () =
    let grew =
      List.fold !edges ~init:false ~f:(fun grew (src, dst) ->
          if Hash_set.mem reach dst && not (Hash_set.mem reach src) then (
            Hash_set.add reach src;
            true)
          else grew)
    in
    if grew then close ()
  in
  close ();
  List.iter [ outside; pattern_binding ] ~f:(fun pseudo ->
      if Hash_set.mem reach pseudo then
        findings :=
          Printf.sprintf "%s: a uid is minted %s, which the scan cannot name as a creator" file
            pseudo
          :: !findings);
  let names =
    Hash_set.to_list reach
    |> List.filter ~f:(fun n ->
        not (List.mem [ seed; outside; pattern_binding ] n ~equal:String.equal))
    |> List.sort ~compare:String.compare
  in
  if List.is_empty names then
    findings := Printf.sprintf "%s: no creator mentions %s" file seed :: !findings;
  { names; derivation_findings = List.rev !findings }
(* ---- The exports, from tnode.mli ---- *)

type export = { creator : string; alerted : bool }

type exports = {
  exported : export list;  (** Each derived creator [tnode.mli] declares, in derivation order. *)
  internal : string list;  (** The derived creators it does not declare. *)
  findings : string list;  (** Each refusal, as [file:line: message]. *)
}

(* An [alert] attribute naming [alert_name], in a payload form the compiler reads: the name alone,
   or the name applied to one unlabelled string literal (its message). *)
let names_the_alert (attr : attribute) =
  let named (e : expression) =
    match e.pexp_desc with
    | Pexp_ident { txt = Lident name; _ } -> String.equal name alert_name
    | _ -> false
  in
  (String.equal attr.attr_name.txt "alert" || String.equal attr.attr_name.txt "ocaml.alert")
  &&
  match attr.attr_payload with
  | PStr [ { pstr_desc = Pstr_eval (e, _); _ } ] -> (
      match e.pexp_desc with
      | Pexp_ident _ -> named e
      | Pexp_apply (head, [ (Nolabel, { pexp_desc = Pexp_constant (Pconst_string _); _ }) ]) ->
          named head
      | _ -> false)
  | _ -> false

let check_exports ~file ~(creators : creators) source =
  let signature = Ocaml_source.parse_interface ~file source in
  (* The top-level declarations, a literal [include sig ... end] read as its items; any other
     include names values this scan cannot see. *)
  let unread_includes = ref [] in
  let rec declarations items =
    List.concat_map items ~f:(fun item ->
        match item.psig_desc with
        | Psig_value vd -> [ (vd.pval_name.txt, vd) ]
        | Psig_include { pincl_mod = { pmty_desc = Pmty_signature inner; _ }; _ } ->
            declarations inner
        | Psig_include { pincl_loc; _ } ->
            unread_includes := line pincl_loc :: !unread_includes;
            []
        | _ -> [])
  in
  (* A later declaration of a name shadows an earlier one: the interface exports the last, so the
     lookups below read the declarations last first. *)
  let declared = List.rev (declarations signature) in
  let findings = ref [] in
  let exported =
    List.filter_map creators.names ~f:(fun creator ->
        match List.Assoc.find declared creator ~equal:String.equal with
        | None -> None
        | Some vd ->
            let alerted = List.exists vd.pval_attributes ~f:names_the_alert in
            if not alerted then
              findings :=
                Printf.sprintf
                  "%s:%d: Tnode.%s creates a node (it reaches %s) but carries no [@@alert %s], so \
                   the frontend can create a node a rewind would miss"
                  file (line vd.pval_loc) creator seed alert_name
                :: !findings;
            Some { creator; alerted })
  in
  let internal =
    List.filter creators.names ~f:(fun creator ->
        not (List.Assoc.mem declared creator ~equal:String.equal))
  in
  (* A creator declared nowhere the scan reads is internal only if nothing unread could export it:
     fail closed while the interface holds an include of a named module type. *)
  List.iter internal ~f:(fun creator ->
      List.iter (List.rev !unread_includes) ~f:(fun include_line ->
          findings :=
            Printf.sprintf
              "%s:%d: Tnode.%s creates a node (it reaches %s) and is not declared where the scan \
               reads, but this include could export it unread -- declare it with its alert"
              file include_line creator seed
            :: !findings));
  { exported; internal; findings = List.rev !findings }
