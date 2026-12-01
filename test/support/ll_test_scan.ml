open Base
(** A deliberately syntactic ratchet, not a type checker. Constructor names are derived from
    Low_level's t/scalar_t declarations, independent of qualifier spelling (including opens and
    aliases). A same-named foreign constructor is conservatively counted. Expressions and patterns
    are separate: one record construction or one recursive binding inspecting at least two distinct
    IR constructors warrants the harness. Quoted fixtures and comments are not AST nodes. Adoption
    is linking the harness AND calling into its IR surface ({!surface}); linking it for an operand
    helper alone adopts nothing (gh-ocannl-1052). In {!surface}, exported module bindings come only
    from top-level [module], [module rec], and [include] of an earlier harness module, never from
    [open] (see {!surface} for the closed set of recognised forms and deliberate exclusions). This
    does not ban test-specific match arms. For selected sources, the owning stanza's direct library
    names and the source's own positive arm conditions can earn the link. The other arms are checked
    with their own conditions.

    Beside that refusing census, a census-only column counts private traversals of [Assignments.t]
    ({!assignments_census}), by the constructors recursive in that type's own declaration: one such
    constructor in a recursive binding's patterns is a traversal, so a finder naming [Seq] alone is
    counted. Nothing requires adopting a harness for it. *)

open Ppxlib
module Dune = Dune_stanza_scan
module Text = Codegen_text_scan

type census = { records : int; traversals : int }
type exemption = Migration of census | Permanent

(** How far a test with detected debt has come: its stanzas do not link the harness, they link it
    but the source calls nothing of its IR surface (the gh-ocannl-1052 state: linked for
    [Ll_test.cycle] alone), or it links the harness and uses it. Only the last is adoption. *)
type adoption = Unlinked | Linked_unused | Adopted

(** The harness, as each module's name and its source relative to the workspace root, in dependency
    order ([Ll_test] includes [Ll_builders]). The names are also how a test reaches the harness's
    values — a qualifier, alias, [open] or [include] of one — beside the libraries {!links_harness}
    reads. *)
let harness_sources =
  [ ("Ll_builders", "test/support/ll_builders.ml"); ("Ll_test", "test/support/ll_test.ml") ]

type module_denotes = Harness_module of string | Ir_root

type harness_module = {
  values : bool Map.M(String).t;
  modules : module_denotes option Map.M(String).t;
}
(** One harness module as classified: every value it exports mapped to whether it belongs to the IR
    surface, and every top-level module binding it exports (from [module], [module rec], and
    [include] of an earlier harness module, never from [open]) mapped to what it denotes in the
    scope model ([Some Ir_root], [Some (Harness_module h)], or [None] when it shadows an earlier
    name with an unmodelled module). Kept per module because two modules can disagree on a name:
    [Ll_test] includes [Ll_builders] and may redefine what it included, and the later definition is
    the one [Ll_test.name] calls. *)

type surface = harness_module Map.M(String).t

(** [members surface module_name ~ir] is the sorted names [module_name] exports inside ([~ir:true])
    or outside the IR surface. *)
let members (surface : surface) module_name ~ir =
  Option.value_map (Map.find surface module_name) ~default:[] ~f:(fun m ->
      Map.keys (Map.filter m.values ~f:(Bool.equal ir)))

let is_ir (surface : surface) module_name name =
  Option.value ~default:false
    (Option.bind (Map.find surface module_name) ~f:(fun m -> Map.find m.values name))

(** {2 Lexical scope}

    Both halves of the adoption check — classifying the harness's own values and crediting a test's
    calls — resolve names over {!Lexical_scope}'s model, so the class a use is judged by is the
    class of the binding it actually reaches:

    - a value name reaches a binding the source makes itself ([Local], or the harness's own
      top-level definitions with their class), or the values of a harness module an [open]/[include]
      brought in.
    - a module name reaches the harness modules by their exact names, aliases of them
      ([module L = Ll_test], [let module L = Ll_test in], through a signature constraint), and
      aliases of [Ir]; a binding to anything else removes it. Only an exact path counts:
      [Outer.Ll_test.seq] is a module named [Ll_test] inside [Outer], not the harness.

    One boundary is deliberate. An [open] of a module the scan cannot read ([Base],
    [Verdict.Claims]) is opaque: its exported names are not modeled, so a later such open is not
    taken to shadow a harness name opened before it. Taking it to would refuse every adopted test in
    the tree, which writes [open Ll_test] then [open Verdict.Claims]; shadowing a builder needs a
    module exporting a value of the builder's name, which no module those tests open does. *)

type denotes = Local | Harness of bool
type env = (denotes, module_denotes) Lexical_scope.env

let open_denoted (surface : surface) (env : env) denoted : env =
  match denoted with
  | Some (Harness_module h) ->
      let m = Map.find_exn surface h in
      {
        frames = Map.map m.values ~f:(fun ir -> Harness ir) :: env.frames;
        modules =
          Map.fold m.modules ~init:env.modules ~f:(fun ~key ~data modules ->
              match data with
              | Some denotes -> Map.set modules ~key ~data:denotes
              | None -> Map.remove modules key);
      }
  | Some Ir_root | None -> env

let rec resolve_module_path (surface : surface) (env : env) = function
  | Longident.Lident name -> Map.find env.modules name
  | Ldot (prefix, sub) -> (
      match resolve_module_path surface env prefix with
      | Some Ir_root -> Some Ir_root
      | Some (Harness_module h) ->
          Option.bind (Map.find surface h) ~f:(fun m -> Option.join (Map.find m.modules sub))
      | None -> None)
  | Lapply _ -> None

(** What a value identifier reaches: [Some (Harness ir)] for a harness value, [Some Local] for the
    source's own binding, [None] for anything the scope model does not know. *)
let resolve (surface : surface) (env : env) = function
  | Longident.Lident name -> Lexical_scope.lookup env name
  | Ldot (qualifier, name) -> (
      match resolve_module_path surface env qualifier with
      | Some (Harness_module h) -> Some (Harness (is_ir surface h name))
      | _ -> None)
  | _ -> None

(** Walks a structure under {!env}, calling [use] on every value identifier with what it resolves to
    and [mentions_ir] on every path rooted at an [Ir] alias. [define] decides how a top-level
    binding group enters scope for the items after it: it walks the group itself, through [walk],
    and returns what each of its names denotes. *)
class virtual scoped (surface : surface) =
  object (self)
    inherit [denotes, module_denotes] Lexical_scope.scoped as super
    method virtual use : denotes option -> unit
    method virtual mentions_ir : unit
    method local = Local
    method module_path env path = resolve_module_path surface env path
    method! ident env { txt; _ } = self#use (resolve surface env txt)

    method included (_ : string) = ()
    (** Called for each top-level [include] of a harness module, in order with {!define}. *)

    method! opened ~top ~include_ env denoted =
      (match denoted with
      | Some (Harness_module h) when top && include_ -> self#included h
      | _ -> ());
      open_denoted surface env denoted

    method private check_ir_module env path =
      match resolve_module_path surface env path with Some Ir_root -> self#mentions_ir | _ -> ()

    method! module_expr env me =
      (match me.pmod_desc with Pmod_ident { txt; _ } -> self#check_ir_module env txt | _ -> ());
      super#module_expr env me

    method! module_type env mt =
      (match mt.pmty_desc with Pmty_alias { txt; _ } -> self#check_ir_module env txt | _ -> ());
      super#module_type env mt

    method! with_constraint env wc =
      (match wc with
      | Pwith_module (_, { txt; _ }) | Pwith_modsubst (_, { txt; _ }) ->
          self#check_ir_module env txt
      | _ -> ());
      super#with_constraint env wc

    method! open_description env od =
      self#check_ir_module env od.popen_expr.txt;
      super#open_description env od

    method! module_substitution env ms =
      self#check_ir_module env ms.pms_manifest.txt;
      super#module_substitution env ms

    method! class_expr env ce =
      (match ce.pcl_desc with
      | Pcl_open ({ popen_expr = { txt; _ }; _ }, _) -> self#check_ir_module env txt
      | _ -> ());
      super#class_expr env ce

    method! pattern env p =
      match p.ppat_desc with
      | Ppat_open ({ txt; _ }, inner) ->
          self#check_ir_module env txt;
          ignore
            (self#pattern
               (self#opened ~top:false ~include_:false env (self#module_path env txt))
               inner
              : pattern);
          p
      | _ -> super#pattern env p

    method! core_type env ty =
      match ty.ptyp_desc with
      | Ptyp_open ({ txt; _ }, inner) ->
          self#check_ir_module env txt;
          ignore
            (self#core_type
               (self#opened ~top:false ~include_:false env (self#module_path env txt))
               inner
              : core_type);
          ty
      | _ -> super#core_type env ty

    (* Non-module paths (values, constructors, labels, types) mention [Ir] only through their module
       qualifier; full-path checks stay confined to all module-position AST nodes above
       ([Pmod_ident], [Pmty_alias], [Pwith_module]/[Pwith_modsubst], [open_description],
       [module_substitution], [Pcl_open], [Ppat_open], [Ptyp_open]) so a constructor sharing a
       module alias's name ([Ll_builders.LL]) is not read as [Ir]. *)
    method! longident env l =
      (match l with
      | Ldot (qualifier, _) -> self#check_ir_module env qualifier
      | Lident _ | Lapply _ -> ());
      l
  end

let root_env (surface : surface) : env =
  {
    frames = [];
    modules =
      Map.of_alist_exn
        (module String)
        (("Ir", Ir_root) :: List.map (Map.keys surface) ~f:(fun h -> (h, Harness_module h)));
  }

(** [surface sources] classifies each harness module's top-level values and exported module aliases,
    DERIVED from their definitions rather than listed, so the next helper added to [Ll_test] lands
    in the right class without anyone deciding it: a value is IR when its definition mentions a path
    rooted at [Ir] or an alias of it ([module LL = Ir.Low_level], its own or one an [open]/[include]
    brought into scope) — body, type annotation, record field — or calls a value that resolves, in
    {!env}, to an IR value of a harness module or of this one. That puts every builder, traversal
    and pipeline helper in the surface ([tick] only through [add]/[c]/[embed]), and leaves the
    operand-data helpers ([cycle], [cycle_flat], [weighted], [drift], [flat]) and the value checks
    ([blank], [close], [same]) outside: integer and float arithmetic with no IR in it. Each binding
    of a group is classified on its own; a [let rec] group, whose members can reach each other,
    together; a pattern binding several names credits none of them. An [external] is classified by
    its declared type.

    Exported module bindings are tracked separately from internal lexical scope ({!env}):
    - Recognised exports (closed): top-level named [module M = <expr>] (following path aliases,
      dotted paths into earlier harness modules' exported aliases, and signature constraints,
      recording [Some Ir_root], [Some (Harness_module h)], or [None] for other module expressions),
      top-level [module rec] declarations (recorded as [None]), and top-level [include] of an
      earlier harness module (merging its exported values and modules over earlier bindings).
    - Top-level [open] of an earlier harness module updates internal lexical scope only, never
      exports (though a subsequent top-level [module M = LL] referencing an opened alias exports
      [M]).
    - Deliberately excluded: nested submodules, anonymous [module _ = ...], [open struct ... end],
      [include] of non-harness modules or inline structures, sibling [.mli] filtering, functor
      applications in module paths, and signature constraints hiding exported bindings. *)
let surface sources : surface =
  List.fold sources
    ~init:(Map.empty (module String))
    ~f:(fun (classified : surface) (module_name, source) ->
      let reaches = ref false in
      let exported = ref (Map.empty (module String))
      and exported_modules = ref (Map.empty (module String)) in
      let classifier =
        object (self)
          inherit scoped classified
          method use = function Some (Harness true) -> reaches := true | _ -> ()
          method mentions_ir = reaches := true

          (* A nested definition's evidence also counts for the top-level binding containing it. *)
          method! define ~top env rec_flag bindings ~walk =
            let classify group =
              let outer = !reaches in
              reaches := false;
              List.iter group ~f:(walk env);
              let ir = !reaches in
              reaches := outer || ir;
              ir
            in
            let classes =
              match rec_flag with
              | Recursive ->
                  let ir = classify bindings in
                  List.map bindings ~f:(fun _ -> ir)
              | Nonrecursive -> List.map bindings ~f:(fun b -> classify [ b ])
            in
            (* A pattern binding several names ([let a, b = ...]) gets one piece of evidence for all
               of them, so none is credited: the class would be a guess for each component. *)
            let classes =
              List.map2_exn bindings classes ~f:(fun b ir ->
                  ir && List.length (Lexical_scope.pattern_vars [ b.pvb_pat ]) <= 1)
            in
            if top then
              List.iter2_exn bindings classes ~f:(fun b ir ->
                  List.iter (Lexical_scope.pattern_vars [ b.pvb_pat ]) ~f:(fun name ->
                      exported := Map.set !exported ~key:name ~data:ir));
            List.map classes ~f:(fun ir -> Harness ir)

          method! declare ~top env declaration =
            let outer = !reaches in
            reaches := false;
            ignore (self#value_description env declaration : value_description);
            let ir = !reaches in
            reaches := outer || ir;
            if top then exported := Map.set !exported ~key:declaration.pval_name.txt ~data:ir;
            Harness ir

          (* An include re-exports what it brings in, over what was defined before it. *)
          method! included h =
            let m = Map.find_exn classified h in
            exported :=
              Map.merge_skewed !exported m.values ~combine:(fun ~key:_ _ included -> included);
            exported_modules :=
              Map.merge_skewed !exported_modules m.modules ~combine:(fun ~key:_ _ included ->
                  included)

          method! item_scope ~top env item =
            (if top then
               match item.pstr_desc with
               | Pstr_module { pmb_name = { txt = Some name; _ }; _ } ->
                   exported_modules :=
                     Map.set !exported_modules ~key:name ~data:(Map.find env.modules name)
               | Pstr_recmodule declarations ->
                   List.iter declarations ~f:(fun d ->
                       Option.iter d.pmb_name.txt ~f:(fun name ->
                           exported_modules := Map.set !exported_modules ~key:name ~data:None))
               | _ -> ());
            env
        end
      in
      ignore (classifier#structure (root_env classified) (Text.structure_of source) : structure);
      Map.set classified ~key:module_name ~data:{ values = !exported; modules = !exported_modules })

(** [uses_surface ~surface source]: whether the test calls an IR value of the harness — a call that
    resolves, in {!env}, to one: qualified by a harness module or an alias of one ([Ll_test.set],
    [module B = Ll_builders] then [B.loop_n]), or unqualified under an [open]/[include] of one, by
    the class that module gives the name. A name the test binds for itself, where that binding is in
    scope, is its own and not the builder's. *)
let uses_surface ~(surface : surface) source =
  let found = ref false in
  let consumer =
    object
      inherit scoped surface
      method use = function Some (Harness true) -> found := true | _ -> ()
      method mentions_ir = ()
    end
  in
  ignore (consumer#structure (root_env surface) (Text.structure_of source) : structure);
  !found

let constructors source =
  let names = ref [] and records = ref [] in
  Parse.implementation (Lexing.from_string source)
  |> List.iter ~f:(fun item ->
      match item.pstr_desc with
      | Pstr_type (_, declarations) ->
          List.iter declarations ~f:(fun declaration ->
              if List.mem [ "t"; "scalar_t" ] declaration.ptype_name.txt ~equal:String.equal then
                match declaration.ptype_kind with
                | Ptype_variant ctors ->
                    List.iter ctors ~f:(fun c ->
                        names := c.pcd_name.txt :: !names;
                        match c.pcd_args with
                        | Pcstr_record _ -> records := c.pcd_name.txt :: !records
                        | _ -> ())
                | _ -> ())
      | _ -> ());
  (Set.of_list (module String) !names, Set.of_list (module String) !records)

(** [recursive_constructors source]: the constructors of [source]'s top-level [type t] that carry a
    [t] argument (unqualified, anywhere in the argument: [Seq of t * t],
    [Block_comment of string * t]) -- the constructors a traversal of that type recurses through.
    DERIVED from the declaration in [arrayjit/lib/assignments.ml], not listed, so a new nesting
    constructor of [Assignments.t] joins the census without anyone deciding it. As for
    {!constructors}, a [t] declared in a nested module and every other top-level type are not read.
*)
let recursive_constructors source =
  let names = ref [] in
  Parse.implementation (Lexing.from_string source)
  |> List.iter ~f:(fun item ->
      match item.pstr_desc with
      | Pstr_type (_, declarations) ->
          List.iter declarations ~f:(fun declaration ->
              match declaration.ptype_kind with
              | Ptype_variant ctors when String.equal declaration.ptype_name.txt "t" ->
                  List.iter ctors ~f:(fun c ->
                      let carries_t = ref false in
                      object
                        inherit Ast_traverse.iter as super

                        method! core_type ty =
                          (match ty.ptyp_desc with
                          | Ptyp_constr ({ txt = Lident "t"; _ }, _) -> carries_t := true
                          | _ -> ());
                          super#core_type ty
                      end
                        #constructor_arguments
                        c.pcd_args;
                      if !carries_t then names := c.pcd_name.txt :: !names)
              | _ -> ())
      | _ -> ());
  Set.of_list (module String) !names

(** Every binding of every recursive group in [structure], top-level or nested, each once. *)
let recursive_bindings structure =
  let found = ref [] in
  let walker =
    object
      inherit Ast_traverse.iter as super

      method! structure_item item =
        (match item.pstr_desc with
        | Pstr_value (Recursive, bindings) -> found := List.rev_append bindings !found
        | _ -> ());
        super#structure_item item

      method! expression expr =
        (match expr.pexp_desc with
        | Pexp_let (Recursive, bindings, _) -> found := List.rev_append bindings !found
        | _ -> ());
        super#expression expr
    end
  in
  walker#structure structure;
  List.rev !found

(** The constructor names (last component) the binding's own patterns inspect, among those whose
    path [keep] accepts (any qualifier, by default). *)
let pattern_constructors ?(keep = fun (_ : Longident.t) -> true) binding =
  let names = Hash_set.create (module String) in
  let walker =
    object (self)
      inherit Ast_traverse.iter as super

      method! structure_item item =
        match item.pstr_desc with Pstr_value (Recursive, _) -> () | _ -> super#structure_item item

      method! expression expr =
        match expr.pexp_desc with
        | Pexp_let (Recursive, _, body) -> self#expression body
        | _ -> super#expression expr

      method! pattern p =
        (match p.ppat_desc with
        | Ppat_construct ({ txt; _ }, _) when keep txt ->
            Hash_set.add names (Longident.last_exn txt)
        | _ -> ());
        (* Nested subpatterns matter; nested value definitions have their own census. *)
        super#pattern p
    end
  in
  walker#expression binding.pvb_expr;
  Set.of_list (module String) (Hash_set.to_list names)

(** The Low_level rule: a recursive binding whose patterns name at least two distinct constructors
    of [Low_level]'s [t]/[scalar_t]. *)
let low_level_traversal constructors binding =
  Set.length (Set.inter (pattern_constructors binding) constructors) >= 2

let census ~constructors:(constructors, record_constructors) source =
  let records = ref 0 in
  let structure = Parse.implementation (Lexing.from_string source) in
  let walker =
    object
      inherit Ast_traverse.iter as super

      method! expression expr =
        (match expr.pexp_desc with
        | Pexp_construct ({ txt; _ }, Some { pexp_desc = Pexp_record _; _ })
          when Set.mem record_constructors (Longident.last_exn txt) ->
            Int.incr records
        | _ -> ());
        super#expression expr
    end
  in
  walker#structure structure;
  {
    records = !records;
    traversals = List.count (recursive_bindings structure) ~f:(low_level_traversal constructors);
  }

(** The module names that denote [Low_level] in [structure]: [Low_level] itself (as the last
    component of a path, [Ir.Low_level]) and every module alias bound in the file to such a path
    ([module LL = Ir.Low_level], [let module L = LL in], through a signature constraint), to a
    fixpoint. File-wide, not scoped: an alias name bound to [Low_level] anywhere counts everywhere,
    which can only drop a pattern from the census-only column. *)
let low_level_modules structure =
  let aliases = ref [] in
  let rec target = function
    | { pmod_desc = Pmod_ident { txt; _ }; _ } -> Some (Longident.last_exn txt)
    | { pmod_desc = Pmod_constraint (me, _); _ } -> target me
    | _ -> None
  in
  let bind name me =
    match (name, target me) with
    | Some name, Some target -> aliases := (name, target) :: !aliases
    | _ -> ()
  in
  let walker =
    object
      inherit Ast_traverse.iter as super

      method! module_binding mb =
        bind mb.pmb_name.txt mb.pmb_expr;
        super#module_binding mb

      method! expression expr =
        (match expr.pexp_desc with Pexp_letmodule ({ txt; _ }, me, _) -> bind txt me | _ -> ());
        super#expression expr
    end
  in
  walker#structure structure;
  let rec close known =
    let grown =
      List.fold !aliases ~init:known ~f:(fun known (name, target) ->
          if Set.mem known target then Set.add known name else known)
    in
    if Set.length grown = Set.length known then known else close grown
  in
  close (Set.singleton (module String) "Low_level")

(** [assignments_census ~constructors ~recursive source]: the private traversals of [Assignments.t]
    in [source], a census column that requires nothing (no harness exists for that type). A
    recursive binding counts when its patterns name a constructor of [recursive] (the nesting
    constructors {!recursive_constructors} derives) and the Low_level rule did NOT count it, so the
    two columns are disjoint and the Low_level column reads exactly as without this one.
    [Assignments.t] shares [Noop] and [Seq] with [Low_level.t], and a syntactic scan cannot tell
    whose [Seq] a pattern names: a binding with two Low_level names stays the Low_level rule's (a
    finder with [Noop] and [Seq] arms among them), since that column is the one that refuses and
    reads a same-named constructor conservatively; what this column adds is the binding the
    Low_level rule cannot see, such as a finder naming [Seq] alone. A constructor whose qualifier
    denotes [Low_level] ({!low_level_modules}: [LL.Seq], [Ir.Low_level.Seq]) is that type's, so it
    is no evidence here: a Low_level walker naming [LL.Seq] alone is in neither column. An
    unqualified [Seq] (type-directed, or under an [open]) is read as [Assignments.t]'s. *)
let assignments_census ~constructors:(constructors, _) ~recursive source =
  let structure = Parse.implementation (Lexing.from_string source) in
  let low_level = low_level_modules structure in
  let keep = function
    | Longident.Ldot (qualifier, _) -> not (Set.mem low_level (Longident.last_exn qualifier))
    | _ -> true
  in
  recursive_bindings structure
  |> List.count ~f:(fun binding ->
      (not (low_level_traversal constructors binding))
      && not (Set.is_empty (Set.inter (pattern_constructors ~keep binding) recursive)))

let needs_harness { records; traversals } = records >= 1 || traversals >= 1

(** Remaining hand-built IR after adoption is informative, not a refusing cap. Keep both metrics
    visible in the golden, using the same census and adoption boundary as the migration ratchet. *)
let adopted_census rows =
  List.filter_map rows ~f:(fun (path, counts, adoption) ->
      match adoption with
      | Adopted when needs_harness counts -> Some (path, counts)
      | Adopted | Unlinked | Linked_unused -> None)
  |> List.sort ~compare:(fun (a, _) (b, _) -> String.compare a b)

let stanza_owns ~directory_modules ~module_name ~stanzas stanza =
  Option.value_map (Dune.head stanza) ~default:false ~f:(fun head ->
      List.mem Dune.module_bearing_heads head ~equal:String.equal)
  && List.exists (Dune.modules_of ~directory_modules stanzas stanza) ~f:(fun name ->
      String.Caseless.equal name module_name)

let harness_library name = List.mem [ "ll_test"; "arrayjit.ll_builders" ] name ~equal:String.equal

let links_harness stanza =
  Option.value_map (Dune.field stanza "libraries") ~default:false ~f:(fun libraries ->
      List.exists libraries ~f:(function
        | Sexp.Atom name -> harness_library name
        | Sexp.List _ -> false))

let stanza_links ~directory_modules ~module_name ~stanzas stanza =
  stanza_owns ~directory_modules ~module_name ~stanzas stanza && links_harness stanza

let linked ~directory_modules ~module_name stanzas =
  List.exists stanzas ~f:(stanza_links ~directory_modules ~module_name ~stanzas)

(** Fold physical dune files and parent subdir blocks into the same directory groups before
    resolving defaults. Directory-spanning ownership modes remain explicit refusals, as in
    env_var_deps; silently treating them as unlinked would misdiagnose an adopted test. *)
let test_source path =
  (String.is_prefix path ~prefix:"test/" || String.is_prefix path ~prefix:"arrayjit/test/")
  && String.is_suffix path ~suffix:".ml"
  && not
       (String.equal (Stdlib.Filename.dirname path) "test/ppx"
       && String.is_suffix path ~suffix:"_expected.ml")

(** Literal copy forms used by this tree. Do not silently guess at globs, pforms or generated inputs
    outside the declared test corpus. Non-ML copies do not affect module ownership. *)
let copy_input stanza =
  match Dune.head stanza with
  | Some ("copy_files" | "copy_files#") -> (
      let input =
        match stanza with
        | Sexp.List [ _; Sexp.Atom input ] -> Some input
        | _ -> (
            match Dune.field stanza "files" with
            | Some [ Sexp.Atom input ] -> Some input
            | _ -> None)
      in
      match input with
      | None -> Error "unsupported copy_files source form"
      | Some input ->
          let dynamic s = String.exists s ~f:(fun c -> String.mem "*?[]{}%" c) in
          let extension = Stdlib.Filename.extension input in
          if
            (not (String.is_empty extension))
            && (not (dynamic extension))
            && not (String.equal extension ".ml")
          then Ok None
          else if dynamic input then Error "unsupported copy_files glob or dynamic source"
          else Ok (Option.some_if (String.is_suffix input ~suffix:".ml") input))
  | _ -> Ok None

let ownership ~sources ~dune_files =
  let groups =
    List.concat_map dune_files ~f:(fun (path, content) ->
        let dir = Stdlib.Filename.dirname path in
        Dune.walk dir (Dune.stanzas content) ~f:(fun dir stanza ->
            let dir = Dune.normalize_path dir in
            [ ((if String.is_empty dir then "." else dir), stanza) ]))
    |> Map.of_alist_multi (module String)
  in
  let problems =
    Map.to_alist groups
    |> List.concat_map ~f:(fun (dir, stanzas) ->
        if
          List.exists sources ~f:(fun path ->
              String.equal dir "." || String.is_prefix path ~prefix:(dir ^ "/"))
        then
          List.filter_map stanzas ~f:(fun stanza ->
              match stanza with
              | Sexp.List [ Sexp.Atom "include_subdirs"; Sexp.Atom "no" ] -> None
              | Sexp.List (Sexp.Atom (("include_subdirs" | "include") as directive) :: _) ->
                  Some (dir ^ ": unsupported module ownership directive " ^ directive)
              | _ -> None)
        else [])
  in
  (* A select arm supplies the owning stanza's generated target module. Retain its conditions
     because a reused source must earn adoption from each owner and arm independently. *)
  let selections =
    Map.to_alist groups
    |> List.concat_map ~f:(fun (dir, stanzas) ->
        List.concat_map stanzas ~f:(fun stanza ->
            Dune.select_choices stanza
            |> List.map ~f:(fun (target, condition, arm) ->
                (dir, stanza, target, Dune.normalize_path (Dune.in_subdir dir arm), condition))))
  in
  let copy_errors = ref [] in
  let copies =
    Map.to_alist groups
    |> List.concat_map ~f:(fun (dir, stanzas) ->
        List.filter_map stanzas ~f:(fun stanza ->
            match copy_input stanza with
            | Error reason ->
                if test_source (Dune.normalize_path (Dune.in_subdir dir "probe.ml")) then
                  copy_errors := (dir ^ ": " ^ reason) :: !copy_errors;
                None
            | Ok None -> None
            | Ok (Some input) ->
                Some
                  ( Dune.normalize_path (Dune.in_subdir dir input),
                    Dune.normalize_path (Dune.in_subdir dir (Stdlib.Filename.basename input)) )))
  in
  let inputs =
    copies
    @ List.map selections ~f:(fun (dir, _, target, arm, _) ->
        (arm, Dune.normalize_path (Dune.in_subdir dir target)))
  in
  let rec declared_origin seen path =
    if List.mem sources path ~equal:String.equal then true
    else if List.mem seen path ~equal:String.equal then false
    else
      let origins =
        List.filter_map inputs ~f:(fun (input, target) ->
            Option.some_if (String.equal target path) input)
      in
      (not (List.is_empty origins)) && List.for_all origins ~f:(declared_origin (path :: seen))
  in
  let input_errors =
    List.filter_map inputs ~f:(fun (input, target) ->
        if test_source target && not (declared_origin [] input) then
          Some (target ^ ": source input outside declared test corpus: " ^ input)
        else None)
  in
  let module_name path = Stdlib.Filename.remove_extension (Stdlib.Filename.basename path) in
  let directory_modules dir =
    List.filter_map
      (sources @ List.map copies ~f:snd)
      ~f:(fun source ->
        if
          String.equal (Stdlib.Filename.dirname source) dir
          && not (List.exists selections ~f:(fun (_, _, _, arm, _) -> String.equal source arm))
        then Some (module_name source)
        else None)
    @ List.filter_map selections ~f:(fun (owner_dir, _, target, _, _) ->
        Option.some_if (String.equal owner_dir dir) (module_name target))
    |> List.dedup_and_sort ~compare:String.compare
  in
  let stanzas_at dir = Option.value (Map.find groups dir) ~default:[] in
  let rec owners seen path =
    if List.mem seen path ~equal:String.equal then [ false ]
    else
      let seen = path :: seen in
      let direct =
        match List.filter selections ~f:(fun (_, _, _, arm, _) -> String.equal path arm) with
        | [] ->
            if not (test_source path) then []
            else
              let dir = Stdlib.Filename.dirname path in
              List.filter (stanzas_at dir)
                ~f:
                  (stanza_owns ~directory_modules:(directory_modules dir)
                     ~module_name:(module_name path) ~stanzas:(stanzas_at dir))
              |> List.map ~f:links_harness
        | selected ->
            List.concat_map selected ~f:(fun (dir, stanza, target, _, condition) ->
                (stanza_owns ~directory_modules:(directory_modules dir)
                   ~module_name:(module_name target) ~stanzas:(stanzas_at dir) stanza
                && (links_harness stanza || List.exists condition ~f:harness_library))
                :: copied_owners seen (Dune.normalize_path (Dune.in_subdir dir target)))
      in
      direct @ copied_owners seen path
  and copied_owners seen path =
    List.filter copies ~f:(fun (source, _) -> String.equal source path)
    |> List.concat_map ~f:(fun (_, target) -> owners seen target)
  in
  let is_linked path =
    match owners [] path with [] -> false | owners -> List.for_all owners ~f:Fn.id
  in
  (is_linked, problems @ List.rev !copy_errors @ input_errors)

let violations ~exemptions rows =
  let debt =
    List.filter rows ~f:(fun (_, counts, adoption) ->
        needs_harness counts && match adoption with Adopted -> false | _ -> true)
  in
  let missing =
    List.filter_map debt ~f:(fun (path, counts, adoption) ->
        match List.find exemptions ~f:(fun (name, _, _) -> String.equal name path) with
        | None -> (
            match adoption with
            | Linked_unused ->
                Some
                  (path
                 ^ ": links ll_test but calls none of its IR surface, so its hand-built Low_level \
                    is still debt; use the harness's builders or name a migration exemption")
            | Unlinked | Adopted -> Some (path ^ ": requires ll_test or a named migration exemption")
            )
        | Some (_, Permanent, _) -> None
        | Some (_, Migration cap, _) ->
            if counts.records <= cap.records && counts.traversals <= cap.traversals then None
            else
              Some
                (Printf.sprintf
                   "%s: migration debt grew beyond ll_test baseline (records %d/%d, traversals \
                    %d/%d)"
                   path counts.records cap.records counts.traversals cap.traversals))
  in
  let stale =
    List.filter_map exemptions ~f:(fun (path, _, _) ->
        if List.exists debt ~f:(fun (name, _, _) -> String.equal name path) then None
        else Some (path ^ ": stale ll_test exemption"))
  in
  missing @ stale
