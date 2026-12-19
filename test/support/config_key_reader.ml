(** Minimal OCaml source reader shared between the build-time eager-key generator
    ([arrayjit/lib/gen_config_keys/generate_eager_config_keys.ml]) and {!Config_key_scan}.

    Kept separate from the rest of [config_key_scan.ml] so that edits to scanner-only checks do not
    invalidate [arrayjit/lib/gen_config_keys], [arrayjit.utils] and ~1,100 downstream test aliases.

    {b Boundary (closed).} Parses OCaml implementation syntax through ppxlib's [Ast_502] tree
    (inlining a locally defined functor included once at top level) and reads literal [~arg_name] /
    [?arg_name] configuration keys, simple pattern names, and [settings.<field> <- …] initializers.
    Links [base] and [ppxlib] alone. *)

open Base
open Ppxlib.Parsetree

(* ppxlib's parse tree rather than [compiler-libs]'. Both read a source with the same parser --
   ppxlib calls the compiler's -- but ppxlib then migrates the result to an AST of its own version,
   which does not move when the compiler's does.

   That is what a scanner needs, and what the compiler's own tree could not give it: these modules
   are the one part of this repository a compiler release can break, and the 5.4/5.5 boundary broke
   them twice -- [Ldot] gaining located components, then [let module M = … in] ceasing to be
   [Pexp_letmodule] and becoming an ordinary structure item inside an expression. Neither was a
   change in what the sources say; both were changes in how the tree spells it.

   The selected AST is [Astlib.Ast_502], BELOW the floor the opam files declare, so a parse on any
   supported compiler is a downgrade and the question is what a downgrade costs a scanner.

   Not data: the 5.x chain performs no migration_error at all. What a newer AST spells differently
   is either mapped onto the older constructor -- 5.5's structure-item-in-an-expression becomes the
   [Pexp_letmodule] that {!Cache_dir_scan} matches -- or carried across in an attribute encoding.
   And not recognition either, for what is matched here: applications, labelled arguments, string
   constants, field accesses and module bindings all predate 5.2 and map across directly.

   Checked rather than argued: the censuses built on these scanners are byte-identical to what
   matching the compiler's own tree produced, over every source in the repository.

   What this DOES rest on is the AST staying [Ast_502], which is a property of ppxlib rather than of
   the compiler -- hence the upper bound on ppxlib in [dune-project], whose note explains why the
   bound rather than a pinned versioned AST. *)
module Ast_traverse = Ppxlib.Ast_traverse
module Asttypes = Ppxlib.Asttypes
module Location = Ppxlib.Location
module Longident = Ppxlib.Longident
module Parse = Ppxlib.Parse

(** The label whose argument names a configuration key. *)
let label = "arg_name"

let is_our_label = function
  | Asttypes.Labelled name | Asttypes.Optional name -> String.equal name label
  | Asttypes.Nolabel -> false

(** The value of a string literal as the parser resolved it: [{|k|}], ["k"] and a continuation
    spelled over two lines all arrive here decoded. *)
let string_literal expr =
  match expr.pexp_desc with Pexp_constant (Pconst_string (value, _, _)) -> Some value | _ -> None

(* The library's own function rather than a match on the constructors. Matching [Ldot] would pin a
   constructor shape into this file, which is the coupling the header has just moved off: ppxlib
   guarantees the shape of the tree, not that any given spelling of it stays convenient.

   [Longident.flatten_exn] fatal-errors on a functor application, and it is worth recording why that
   cannot arise here rather than guarding against it (Codex P2 on PR #342, whose premise this is):
   in EXPRESSION position OCaml gives no [Pexp_ident] an applied path. [Set.Make(String).empty] and
   [F(X).Utils.settings.large_models] both parse as [Pexp_field] over a constructor application,
   with a qualified label -- checked against the parser, not assumed. Since {!longident_of} runs on
   [Pexp_ident] alone, and a record-field label is never an application, every path reaching here is
   [Lident] or [Ldot]. A future parser that changed this would take the test down loudly, which
   beats a fallback silently dropping a read. *)
let flatten_longident = Longident.flatten_exn

let longident_of expr =
  match expr.pexp_desc with Pexp_ident { txt; _ } -> Some (flatten_longident txt) | _ -> None

(* A path is flattened defensively here, unlike {!longident_of}: this one runs over MODULE paths,
   where a functor application is a shape the language admits, and a scan that raised on one would
   refuse a file for containing an unrelated [module M = F (X)]. *)
let flatten_module_path txt = try Some (flatten_longident txt) with _ -> None

(** Strip nested signature constraints from a module expression. *)
let rec unwrap_module_expr module_expr =
  match module_expr.pmod_desc with
  | Pmod_constraint (inner, _) -> unwrap_module_expr inner
  | _ -> module_expr

(** Strip nested signature constraints and functor binders to the body structure, if any. *)
let rec functor_body module_expr =
  match (unwrap_module_expr module_expr).pmod_desc with
  | Pmod_functor (_, inner) -> functor_body inner
  | Pmod_structure items -> Some items
  | _ -> None

(** A top-level [include F (A)] of a functor [F] this structure defines -- [Autotune]'s
    [include Make (Context_driver)], gh-ocannl-1754 -- read as [F]'s body in place: the
    instantiation's values ARE the module's top-level values, so a scan asking what the module's
    [tune] reads, or which of its top-level functions a use sits in, finds them there, and its
    parameter's values ([D.f]) name nothing local, as any other module's do. [F]'s own binding is
    dropped, so the body is read once. Only a functor included exactly once is inlined: two
    instantiations would read one body twice, and a functor no top-level [include] applies stays
    opaque, as before. A functor nested in another module, or applied anywhere but a top-level
    [include], is left alone. {!instantiations} keeps each inlined body grouped under the functor it
    came from, for a scan that addresses sites by their source module path. *)
let instantiations structure =
  let functor_of item =
    match item.pstr_desc with
    | Pstr_module { pmb_name = { txt = Some name; _ }; pmb_expr; _ } -> (
        match (unwrap_module_expr pmb_expr).pmod_desc with
        | Pmod_functor _ -> Option.map (functor_body pmb_expr) ~f:(fun items -> (name, items))
        | _ -> None)
    | _ -> None
  in
  let applied item =
    match item.pstr_desc with
    | Pstr_include { pincl_mod; _ } -> (
        match (unwrap_module_expr pincl_mod).pmod_desc with
        | Pmod_apply ({ pmod_desc = Pmod_ident { txt = Lident name; _ }; _ }, _) -> Some name
        | _ -> None)
    | _ -> None
  in
  let functors = List.filter_map structure ~f:functor_of in
  let included = List.filter_map structure ~f:applied in
  let inlined name =
    List.Assoc.mem functors name ~equal:String.equal
    && List.count included ~f:(String.equal name) = 1
  in
  List.filter_map structure ~f:(fun item ->
      match (functor_of item, applied item) with
      | Some (name, _), _ when inlined name -> None
      | _, Some name when inlined name ->
          Some (`Inlined (name, List.Assoc.find_exn functors name ~equal:String.equal))
      | _ -> Some (`Item item))

let inline_instantiation structure =
  List.concat_map (instantiations structure) ~f:(function
    | `Item item -> [ item ]
    | `Inlined (_, items) -> items)

(** A lexbuf over [content], optionally stamped with [file] (so parse errors and AST locations name
    the source) and a byte [offset] (so a second source parsed beside another shares no character
    positions while keeping its own line numbers). *)
let lexbuf ?file ?offset content =
  let buf = Stdlib.Lexing.from_string content in
  Option.iter file ~f:(Stdlib.Lexing.set_filename buf);
  Option.iter offset ~f:(fun offset ->
      buf.lex_abs_pos <- offset;
      buf.lex_curr_p <- { buf.lex_curr_p with pos_cnum = offset; pos_bol = offset });
  buf

(** Plain OCaml implementation parse through ppxlib's [Ast_502] tree, with no functor-inlining
    rewrite. Raises on syntax or lexical errors. Re-exported as {!Ocaml_source.parse}; lives here so
    [arrayjit/lib/gen_config_keys] can copy this file standalone without depending on [test_scan].
*)
let parse ?file ?offset content = Parse.implementation (lexbuf ?file ?offset content)

(** Plain OCaml interface ([.mli]) parse through ppxlib's [Ast_502] tree. Raises on syntax or
    lexical errors. Re-exported as {!Ocaml_source.parse_interface}. *)
let parse_interface ?file ?offset content = Parse.interface (lexbuf ?file ?offset content)

(** Config-read flavour of parsing: {!parse} followed by {!inline_instantiation}, so a top-level
    [include F (...)] of a locally defined functor reads as its body. Callers outside configuration
    scans that need this rewrite name it explicitly; callers that do not use {!Ocaml_source.parse}.
*)
let structure_with_inlined_functors ?file ?offset content =
  inline_instantiation (parse ?file ?offset content)

(** Unlabelled entry point kept for [arrayjit/lib/gen_config_keys/generate_eager_config_keys.ml],
    which copies this file standalone. *)
let structure_of content = structure_with_inlined_functors content

(** The simple name a pattern binds, where it has one. Best-effort by design: a pattern this does
    not recognise yields no name, and every client of it treats a nameless binding as the answer
    that costs least. *)
let rec pattern_name pattern =
  match pattern.ppat_desc with
  | Ppat_var { txt; _ } -> Some txt
  | Ppat_constraint (inner, _) | Ppat_alias (inner, _) -> pattern_name inner
  | _ -> None

type keyed_read = {
  read_key : string;
  reader : string list option;
  defaulted : bool;
  default_value : string option;
  at : int;
}
(** A configuration key named by a string literal, with what reads it (gh-ocannl-1332): at an
    application site [~arg_name:"k"], [reader] is the applied function's path ([None] when it is no
    plain identifier) and [defaulted] whether the same application passes [~default] or [?default];
    as a parameter's default ([?(arg_name = "k")]), [reader] is [None] and [defaulted] is [true] --
    a helper that reads [k] unless told otherwise. [at] is where the literal sits.

    [default_value] is the value the passed default resolves the key to when it is spelled as a
    literal (gh-ocannl-1766): a string literal's contents, or ["true"]/["false"] for a boolean
    constructor, which [Utils.get_global_flag] renders that way before it reads. [None] when no
    default is passed or it is any other expression. *)

let keyed_reads content =
  let reads = ref [] in
  let is_default = function
    | Asttypes.Labelled "default" | Asttypes.Optional "default" -> true
    | _ -> false
  in
  let literal_value expr =
    match expr.pexp_desc with
    | Pexp_construct ({ txt; _ }, None) -> (
        match Ppxlib.Longident.flatten_exn txt with
        | [ (("true" | "false") as b) ] -> Some b
        | _ -> None)
    | _ -> string_literal expr
  in
  let iterator =
    object
      inherit Ast_traverse.iter as super

      method! expression expr =
        (match expr.pexp_desc with
        | Pexp_apply (fn, args) ->
            let defaulted = List.exists args ~f:(fun (lbl, _) -> is_default lbl) in
            let default_value =
              List.find_map args ~f:(fun (lbl, arg) ->
                  if is_default lbl then literal_value arg else None)
            in
            List.iter args ~f:(fun (lbl, arg) ->
                if is_our_label lbl then
                  Option.iter (string_literal arg) ~f:(fun read_key ->
                      reads :=
                        {
                          read_key;
                          reader = longident_of fn;
                          defaulted;
                          default_value;
                          at = arg.pexp_loc.loc_start.pos_cnum;
                        }
                        :: !reads))
        | Pexp_function (params, _, _) ->
            List.iter params ~f:(fun param ->
                match param.pparam_desc with
                | Pparam_val (lbl, Some default, _) when is_our_label lbl ->
                    Option.iter (string_literal default) ~f:(fun read_key ->
                        reads :=
                          {
                            read_key;
                            reader = None;
                            defaulted = true;
                            default_value = None;
                            at = param.pparam_loc.loc_start.pos_cnum;
                          }
                          :: !reads)
                | _ -> ())
        | _ -> ());
        super#expression expr
    end
  in
  iterator#structure (structure_with_inlined_functors content);
  List.rev !reads

(** Every configuration key that initializes each field of a record called [settings]: the literal
    [~arg_name] reads in the value of each [settings.field <- …] assignment, so that a field a
    compatibility alias can also set ([large_models], from [big_models]) is answered for by both
    keys. *)
let settings_field_initializers content =
  let found = ref [] in
  let iterator =
    object
      inherit Ast_traverse.iter as super

      method! expression expr =
        (match expr.pexp_desc with
        | Pexp_setfield ({ pexp_desc = Pexp_ident { txt; _ }; _ }, { txt = field; _ }, value)
          when Option.value_map (flatten_module_path txt) ~default:false ~f:(fun path ->
                   String.equal (List.last_exn path) "settings") -> (
            let keys = ref [] in
            let reads =
              object
                inherit Ast_traverse.iter as super

                method! expression e =
                  (match e.pexp_desc with
                  | Pexp_apply (_, args) ->
                      List.iter args ~f:(fun (lbl, arg) ->
                          if is_our_label lbl then
                            Option.iter (string_literal arg) ~f:(fun key -> keys := key :: !keys))
                  | _ -> ());
                  super#expression e
              end
            in
            reads#expression value;
            match List.last (flatten_longident field) with
            | Some field -> found := (field, !keys) :: !found
            | None -> ())
        | _ -> ());
        super#expression expr
    end
  in
  iterator#structure (structure_with_inlined_functors content);
  List.rev !found
