(** Whose an identifier is: [Verdict]'s, or not -- the one resolver every [Verdict] reader asks
    (gh-ocannl-1361).

    [verdict_ratchet] runs several readers over the tree: the quantified-claim provenance layer
    ({!Verdict_provenance}), the line-break and dialect readers built on
    {!Verdict_scan.claim_calls}, and the gate reader ({!Verdict_scan.val-gate_census}). Each used to
    decide for itself whether a callee was [Verdict]'s, and they disagreed at the edges: the
    provenance layer read a [module Verdict = Local_printer] as [Verdict] and an unqualified [p]
    past an [open] of another module as certainly [Verdict]'s, the gate reader took any unbound
    [gated_all] for [Verdict]'s, and staging#1150 spent six review rounds fixing the line-break
    reader one edge at a time. So the question is answered once, here, by one walk of the source,
    and the readers look the answer up by the identifier's location.

    {1 What it decides}

    For every value identifier whose last component is a {!members} name (a member of
    [Verdict.Claims]), one {!type-ownership}, resolved through {!Lexical_scope} at the point the
    identifier is spelled:

    - A QUALIFIED identifier ([Verdict.p], [V.p], [Verdict.Claims.p], [C.p]) is [Verdict]'s when its
      module path denotes [Verdict]: the head [Verdict] with no binding of that name in scope, a
      module the source binds to such a path ([module V = Verdict], [module V = Verdict.Claims]), or
      any submodule of either. A structure of this source ([module C = struct ... end]) exports a
      claim name as [Verdict]'s when it [include]s such a module and binds no value of that name
      after the include. Any other path is not [Verdict]'s: [Other.Verdict.p], a [Verdict] the
      source took over ([module Verdict = Local_printer]), a functor parameter, a module nested in a
      structure ([M.N.p]).
    - An UNQUALIFIED identifier resolves through the scope's frames, innermost first. A binding of
      the source (a [let], a parameter, a pattern, an [external], a class's names, an [open] of a
      structure of the source that binds the name) makes it not [Verdict]'s; an [open] or [include]
      of a module denoting [Verdict] makes it [Verdict]'s; an [open] of a module this resolver
      cannot read is passed over, and makes the name {!Ambiguous} if an open of [Verdict] is reached
      past it. A name nothing binds and no open of [Verdict] brings in is {!Free}.

    {1 Ambiguity}

    What a module this resolver cannot read exports is unknowable: it may define a value named [p],
    or a submodule named [Verdict]. Staging#1150 met both failure directions of that one fact --
    read as "not [Verdict]'s", every claim after an [open Ll_test] went silently unchecked; read as
    "certainly [Verdict]'s", a module exporting its own [p] would be refused with no way out but
    renaming. So a name that reaches [Verdict] only past such an [open] is {!Ambiguous}: every
    reader still reads it, and a refusal of one adds the remedy, to qualify the call if it is the
    other module's. That covers qualified paths too: past an [open] of an unreadable module,
    [Verdict.p] (and an alias of [Verdict]) may name that module's own [Verdict].

    The modules this resolver can read are [Verdict] itself, the structures of the source, and the
    standard libraries ({!standard_libraries}: [Base], [Core], [Stdlib], [Caml], [Stdio]), which
    export neither a claim name nor a module named [Verdict]. Any other module -- [Ocannl], [Ir],
    [Test_utils], a fixture's [Other] -- is unreadable.

    {1 What is not decided here}

    Which of the {!type-ownership}s a reader reads: the line-break and provenance readers read
    [Verdicts] and [Ambiguous]; the gate reader reads [Free] too, since a [gated_*] name exists
    nowhere but in [Verdict.Claims]. And everything beyond the callee's identity -- labels,
    populations, values bound to a wrapper -- stays each reader's own. *)

open Base
open Ppxlib
module Read = Config_key_scan

(** The source census used by the Verdict readers. It reads the value bindings inside the top-level
    [module Claims = struct ... end] in [test/support/verdict.ml]. Only variable patterns supply
    names. Other items or patterns (including [include] inside [Claims]) produce an unreadable entry
    so coverage checks fail. An absent or differently declared module returns [None]. *)
let claims_members verdict_source =
  List.find_map (Ocaml_source.parse ~file:"test/support/verdict.ml" verdict_source) ~f:(fun item ->
      match item.pstr_desc with
      | Pstr_module
          {
            pmb_name = { txt = Some "Claims"; _ };
            pmb_expr = { pmod_desc = Pmod_structure items; _ };
            _;
          } ->
          Some
            (List.concat_map items ~f:(fun item ->
                 let unreadable () =
                   [ Printf.sprintf "<unreadable item, line %d>" item.pstr_loc.loc_start.pos_lnum ]
                 in
                 match item.pstr_desc with
                 | Pstr_value (_, bindings) ->
                     List.concat_map bindings ~f:(fun binding ->
                         match binding.pvb_pat.ppat_desc with
                         | Ppat_var { txt; _ } -> [ txt ]
                         | _ -> unreadable ())
                 | _ -> unreadable ()))
      | _ -> None)

(** The [Verdict.Claims] members, the names whose identifiers this resolver decides. Held equal to
    the module in [test/support/verdict.ml] by [verdict_ratchet]. *)
let members =
  [
    "fail";
    "claim";
    "p";
    "pf";
    "claimf";
    "p_all";
    "p_all2";
    "pf_all2";
    "p_close";
    "pf_close";
    "p_none";
    "p_alli";
    "p_empty";
    "p_exists";
    "p_pairwise_distinct";
    "skipped";
    "p_unless";
    "gated";
    "gated_all";
    "gated_alli";
    "gated_exists";
    "gated_all2";
    "pass_fail";
    "pass_fail_all2";
    "pass_fail_close";
    "in_leg";
    "in_legf";
    "case";
  ]

let member name = List.mem members name ~equal:String.equal

(** The leg constructors declared in [test/support/verdict.mli], read from the parsed interface
    ([Ppxlib.Parse.interface]) rather than from line suffixes in [verdict.ml]: [type leg] is
    abstract in [verdict.mli], so every exported leg constructor must declare return type [leg]
    there regardless of how [verdict.ml] or [verdict.mli] is wrapped or annotated.

    Recognised forms (closed, fail-closed):
    - [val <name> : <ty>]: peels [Ptyp_arrow], [Ptyp_poly] and [Ptyp_alias] to the return type; bare
      [leg] ([Lident "leg"]) records [<name>]; a compound return type mentioning [leg] (e.g.
      [leg option], [leg * ...]) or a [Ptyp_alias] mentioning [leg] anywhere in [<ty>] (e.g.
      [?parent:(leg as 'a) -> unit -> 'a]) emits an [<unreadable ...>] sentinel so coverage fails
      loudly.
    - [type ...]: allowed only when [type leg] remains abstract and no declaration's manifest or
      body mentions [leg]; a non-abstract [type leg] or an alias mentioning [leg] emits an
      [<unreadable ...>] sentinel.
    - [module <Name> : sig ... end]: its signature items are walked under the same rules, and
      [<Name>] is recorded so a subsequent [include module type of <Name>] is recognised without
      re-walking or double-counting.
    - [Psig_attribute] (odoc comments and attributes) and [Psig_exception]: ignored.
    - Every other signature item (external [include], non-signature [module], [open], [modtype],
      [recmodule], [extension], etc.) emits an [<unreadable ...>] sentinel.

    Deliberately not read: unaliased [leg] appearing only in a [val]'s parameter positions (e.g.
    [in_leg : leg:leg -> ... -> unit], callbacks, or [format4] continuation arguments whose return
    type is a type variable ['a]). *)
let declared_leg_constructors verdict_mli =
  let rec return_type (ct : core_type) =
    match ct.ptyp_desc with
    | Ptyp_arrow (_, _, rhs) -> return_type rhs
    | Ptyp_poly (_, inner) -> return_type inner
    | Ptyp_alias (inner, _) -> return_type inner
    | _ -> ct
  in
  let mentions_leg_iter found =
    object
      inherit Ast_traverse.iter as super

      method! core_type_desc desc =
        (match desc with Ptyp_constr ({ txt = Lident "leg"; _ }, _) -> found := true | _ -> ());
        super#core_type_desc desc
    end
  in
  let core_type_mentions_leg ct =
    let found = ref false in
    (mentions_leg_iter found)#core_type ct;
    !found
  in
  let core_type_aliases_leg ct =
    let found = ref false in
    let iter =
      object
        inherit Ast_traverse.iter as super

        method! core_type_desc desc =
          (match desc with
          | Ptyp_alias (inner, _) when core_type_mentions_leg inner -> found := true
          | _ -> ());
          super#core_type_desc desc
      end
    in
    iter#core_type ct;
    !found
  in
  let type_decl_mentions_leg decl =
    let found = ref false in
    (mentions_leg_iter found)#type_declaration decl;
    !found
  in
  let non_abstract_leg decl =
    String.equal decl.ptype_name.txt "leg"
    && (Option.is_some decl.ptype_manifest
       || match decl.ptype_kind with Ptype_abstract -> false | _ -> true)
  in
  let rec walk_items ~seen_modules items =
    let _, found_rev =
      List.fold items ~init:(seen_modules, []) ~f:(fun (seen_modules, acc) item ->
          let line = item.psig_loc.loc_start.pos_lnum in
          match item.psig_desc with
          | Psig_value { pval_name = { txt; _ }; pval_type; pval_loc; _ } -> (
              let ret = return_type pval_type in
              match ret.ptyp_desc with
              | Ptyp_constr ({ txt = Lident "leg"; _ }, []) -> (seen_modules, txt :: acc)
              | _ when core_type_mentions_leg ret || core_type_aliases_leg pval_type ->
                  ( seen_modules,
                    Printf.sprintf "<unreadable leg-returning value %s, line %d>" txt
                      pval_loc.loc_start.pos_lnum
                    :: acc )
              | _ -> (seen_modules, acc))
          | Psig_type (_, decls) ->
              if List.exists decls ~f:non_abstract_leg then
                ( seen_modules,
                  Printf.sprintf "<unreadable non-abstract type leg, line %d>" line :: acc )
              else if List.exists decls ~f:type_decl_mentions_leg then
                (seen_modules, Printf.sprintf "<unreadable leg type alias, line %d>" line :: acc)
              else (seen_modules, acc)
          | Psig_module
              {
                pmd_name = { txt = Some name; _ };
                pmd_type = { pmty_desc = Pmty_signature inner; _ };
                _;
              } ->
              let nested = walk_items ~seen_modules inner in
              (Set.add seen_modules name, List.rev_append nested acc)
          | Psig_include
              {
                pincl_mod =
                  {
                    pmty_desc = Pmty_typeof { pmod_desc = Pmod_ident { txt = Lident name; _ }; _ };
                    _;
                  };
                _;
              }
            when Set.mem seen_modules name ->
              (seen_modules, acc)
          | Psig_attribute _ | Psig_exception _ -> (seen_modules, acc)
          | _ -> (seen_modules, Printf.sprintf "<unreadable signature item, line %d>" line :: acc))
    in
    List.rev found_rev
  in
  walk_items
    ~seen_modules:(Set.empty (module String))
    (Ocaml_source.parse_interface ~file:"test/support/verdict.mli" verdict_mli)

(** The functions of [Verdict] that build a leg ({!Verdict.val-leg}, {!Verdict.sub_leg}), which
    [Verdict.Claims] does not export: decided apart from {!members}, and only QUALIFIED
    ([Verdict.leg], [V.sub_leg] under [module V = Verdict]), since an unqualified [leg] is the name
    every test binds its leg to (gh-ocannl-1794). Held equal by [verdict_ratchet] to the values of
    [test/support/verdict.mli] whose return type is [leg] ({!declared_leg_constructors}). *)
let leg_constructors = [ "leg"; "sub_leg" ]

(** The gated claim forms declared inside [module Claims : sig ... end] in
    [test/support/verdict.mli], read from the parsed interface ([Ppxlib.Parse.interface]) rather
    than from a name-prefix guess over [verdict.ml].

    Recognised forms (closed, fail-closed):
    - Top-level [module Claims : sig ... end]: its signature items are walked; if absent or given a
      non-signature module type, returns an [<no Claims signature ...>] sentinel so coverage fails
      loudly.
    - Inside [Claims]:
    - [val <name> : <ty>]: walks the top-level arrow spine (peeling [Ptyp_poly] and [Ptyp_alias]);
      records [<name>] when any top-level arrow takes [when_] ([Labelled "when_"] or
      [Optional "when_"]). If [when_] does not appear on the top-level spine but appears nested
      inside [<ty>] (e.g., in a [format4] continuation or callback), emits an
      [<unreadable nested when_ parameter ...>] sentinel.
    - [Psig_attribute] (odoc comments and attributes): ignored.
    - Every other signature item inside [Claims] ([include], [module], [type], etc.) emits an
      [<unreadable Claims signature item ...>] sentinel.

    Deliberately not read: values outside [module Claims] (such as {!Verdict.val-leg} and
    {!Verdict.sub_leg}, which are leg constructors covered by {!declared_leg_constructors}) and
    arguments of non-[when_] labels. *)
let declared_gated_forms verdict_mli =
  let is_when_label = function
    | Asttypes.Labelled "when_" | Optional "when_" -> true
    | Labelled _ | Optional _ | Nolabel -> false
  in
  let rec has_top_when (ct : core_type) =
    match ct.ptyp_desc with
    | Ptyp_arrow (label, _, rhs) -> is_when_label label || has_top_when rhs
    | Ptyp_poly (_, inner) | Ptyp_alias (inner, _) -> has_top_when inner
    | _ -> false
  in
  let mentions_when ct =
    let found = ref false in
    let iter =
      object
        inherit Ast_traverse.iter as super

        method! core_type_desc desc =
          (match desc with
          | Ptyp_arrow (label, _, _) when is_when_label label -> found := true
          | _ -> ());
          super#core_type_desc desc
      end
    in
    iter#core_type ct;
    !found
  in
  let top_items = Ocaml_source.parse_interface ~file:"test/support/verdict.mli" verdict_mli in
  match
    List.find_map top_items ~f:(fun item ->
        match item.psig_desc with
        | Psig_module
            {
              pmd_name = { txt = Some "Claims"; _ };
              pmd_type = { pmty_desc = Pmty_signature items; _ };
              _;
            } ->
            Some items
        | _ -> None)
  with
  | None -> [ "<no Claims signature in test/support/verdict.mli>" ]
  | Some items ->
      List.filter_map items ~f:(fun item ->
          let line = item.psig_loc.loc_start.pos_lnum in
          match item.psig_desc with
          | Psig_value { pval_name = { txt; _ }; pval_type; pval_loc; _ } ->
              if has_top_when pval_type then Some txt
              else if mentions_when pval_type then
                Some
                  (Printf.sprintf "<unreadable nested when_ parameter in %s, line %d>" txt
                     pval_loc.loc_start.pos_lnum)
              else None
          | Psig_attribute _ -> None
          | _ -> Some (Printf.sprintf "<unreadable Claims signature item, line %d>" line))

(** Libraries whose exports this resolver knows: no claim name, and no module named [Verdict]. *)
let standard_libraries = [ "Base"; "Core"; "Stdlib"; "Caml"; "Stdio" ]

type ownership =
  | Verdicts  (** Certainly [Verdict]'s. *)
  | Ambiguous
      (** [Verdict]'s only past an [open] of a module this resolver cannot read, which may export a
          name or a [Verdict] module of its own. *)
  | Free  (** Unqualified, and nothing in scope binds it or brings it in from [Verdict]. *)
  | Not_verdicts  (** The source's own, or another module's. *)

type resolution = {
  member : string;  (** The member the identifier names, its last component. *)
  ownership : ownership;
  spelled : string;  (** The identifier as written. *)
}

(* What a claim name denotes in a frame. *)
type value = Source | From_verdict of { ambiguous : bool } | From_elsewhere

(* What a module name denotes. *)
type module_ =
  | Verdict_library of { ambiguous : bool }
  | Structure of { values : value Map.M(String).t; modules : module_ Map.M(String).t }
      (** A structure of the source: the claim names it exports and what each denotes, and the
          modules it binds or includes. *)
  | Standard
  | Unknown

(* A module-environment key no source can bind: present once an open of an unreadable module is in
   scope, after which an unbound [Verdict] may be that module's. *)
let opened_elsewhere = "<opened-elsewhere>"

let all_members denotes =
  Map.of_alist_exn (module String) (List.map members ~f:(fun name -> (name, denotes)))

let rec ambiguate = function
  | Verdict_library _ -> Verdict_library { ambiguous = true }
  | Structure { values; modules } ->
      Structure
        {
          values =
            Map.map values ~f:(function
              | From_verdict _ -> From_verdict { ambiguous = true }
              | other -> other);
          modules = Map.map modules ~f:ambiguate;
        }
  | (Standard | Unknown) as other -> other

let later_wins earlier later = Map.merge_skewed earlier later ~combine:(fun ~key:_ _ later -> later)

let ownership_of_value = function
  | From_verdict { ambiguous } -> if ambiguous then Ambiguous else Verdicts
  | Source | From_elsewhere -> Not_verdicts

type t = {
  values : (int * int, resolution) Hashtbl.t;
  legs : (int * int, resolution) Hashtbl.t;
      (** Every qualified {!leg_constructors} identifier, resolved as a qualified member is. *)
  modules : (int * int, ownership) Hashtbl.t;
      (** Every module path spelled as a module expression -- opened, included, bound, a functor's
          argument -- that denotes [Verdict] ([Verdicts] or [Ambiguous]). *)
}

let key (loc : Location.t) = (loc.loc_start.pos_cnum, loc.loc_end.pos_cnum)

let of_structure ast : t =
  let table = Hashtbl.Poly.create () and modules = Hashtbl.Poly.create () in
  let legs = Hashtbl.Poly.create () in
  let walker =
    object (self)
      inherit [value, module_] Lexical_scope.scoped as super
      method local = Source
      method! shadowed = Some Unknown
      method! attribute _ attr = attr

      (* The head through the module bindings in scope, then each further component through the
         modules a structure of the source binds: [Verdict.Claims] is [Verdict], [Other.Verdict] is
         another module, and [M.Verdict] is whatever the structure [M] binds under that name. *)
      method module_path env path =
        let components =
          Option.value ~default:[] (Option.try_with (fun () -> Read.flatten_longident path))
        in
        let head = Lexical_scope.head path in
        let head_denotes =
          match Map.find env.Lexical_scope.modules head with
          | Some denotes -> denotes
          | None when String.equal head "Verdict" ->
              Verdict_library { ambiguous = Map.mem env.Lexical_scope.modules opened_elsewhere }
          | None when List.mem standard_libraries head ~equal:String.equal -> Standard
          | None -> Unknown
        in
        Some
          (List.fold (List.drop components 1) ~init:head_denotes ~f:(fun denotes component ->
               match denotes with
               | Structure { modules; _ } ->
                   Option.value (Map.find modules component) ~default:Unknown
               | (Verdict_library _ | Standard | Unknown) as denotes -> denotes))

      (* A structure of the source, by what it exports: a value it binds is its own, a module it
         binds is what that module denotes, and an include of [Verdict] exports every claim name as
         [Verdict]'s (of an unreadable module, as anyone's; of a structure, what that exports), each
         over what came before. Its items resolve in the scope the structure builds up as it goes,
         its own modules and opens included. *)
      method! module_of env module_expr =
        match module_expr.pmod_desc with
        | Pmod_structure items ->
            let _, values, structure_modules =
              List.fold items
                ~init:(env, Map.empty (module String), Map.empty (module String))
                ~f:(fun (scope, values, structure_modules) item ->
                  let own names =
                    List.fold names ~init:values ~f:(fun values name ->
                        if member name then Map.set values ~key:name ~data:Source else values)
                  in
                  let bind_module scope structure_modules name denotes =
                    let denotes = Option.value denotes ~default:Unknown in
                    ( {
                        scope with
                        Lexical_scope.modules =
                          Map.set scope.Lexical_scope.modules ~key:name ~data:denotes;
                      },
                      Map.set structure_modules ~key:name ~data:denotes )
                  in
                  match item.pstr_desc with
                  | Pstr_value (_, bindings) ->
                      let patterns = List.map bindings ~f:(fun b -> b.pvb_pat) in
                      (* A module a pattern unpacks shadows its name for the items after it, as the
                         lexical walk has it. *)
                      ( self#forget scope (Lexical_scope.pattern_unpacks patterns),
                        own (Lexical_scope.pattern_vars patterns),
                        structure_modules )
                  | Pstr_primitive { pval_name = { txt; _ }; _ } ->
                      (scope, own [ txt ], structure_modules)
                  | Pstr_module { pmb_name = { txt = Some name; _ }; pmb_expr; _ } ->
                      let scope, structure_modules =
                        bind_module scope structure_modules name (self#module_of scope pmb_expr)
                      in
                      (scope, values, structure_modules)
                  | Pstr_recmodule declarations ->
                      let scope, structure_modules =
                        List.fold declarations ~init:(scope, structure_modules)
                          ~f:(fun (scope, structure_modules) declaration ->
                            match declaration.pmb_name.txt with
                            | Some name -> bind_module scope structure_modules name None
                            | None -> (scope, structure_modules))
                      in
                      (scope, values, structure_modules)
                  | Pstr_open { popen_expr; _ } ->
                      ( self#opened ~top:false ~include_:false scope
                          (self#module_of scope popen_expr),
                        values,
                        structure_modules )
                  | Pstr_include { pincl_mod; _ } ->
                      let denotes = self#module_of scope pincl_mod in
                      let values, structure_modules =
                        match denotes with
                        | Some (Verdict_library { ambiguous }) ->
                            ( later_wins values (all_members (From_verdict { ambiguous })),
                              structure_modules )
                        | Some (Structure included) ->
                            ( later_wins values included.values,
                              later_wins structure_modules included.modules )
                        | Some Standard -> (values, structure_modules)
                        | Some Unknown | None ->
                            (* An unreadable module may or may not export a name: one the structure
                               had from Verdict stays Verdict's, ambiguously, and every other is
                               anyone's; a module it binds may be shadowed too. *)
                            ( Map.of_alist_exn
                                (module String)
                                (List.map members ~f:(fun name ->
                                     ( name,
                                       match Map.find values name with
                                       | Some (From_verdict _) -> From_verdict { ambiguous = true }
                                       | Some (Source | From_elsewhere) | None -> From_elsewhere ))),
                              (* ...and it may bring a [Verdict] of its own: the marker an
                                 unreadable open leaves, which an open of this structure carries
                                 on. *)
                              Map.set
                                (Map.map structure_modules ~f:ambiguate)
                                ~key:opened_elsewhere ~data:Unknown )
                      in
                      ( self#opened ~top:false ~include_:true scope denotes,
                        values,
                        structure_modules )
                  | _ -> (scope, values, structure_modules))
            in
            Some (Structure { values; modules = structure_modules })
        | _ -> super#module_of env module_expr

      (* A module path spelled as a module expression, recorded where it denotes [Verdict]: what a
         reader that carries modules through functor applications needs, since inside the functor's
         body the parameter is not [Verdict] to a lexical resolver. *)
      method! module_expr env module_expr =
        (match module_expr.pmod_desc with
        | Pmod_ident { txt; loc } -> (
            match self#module_path env txt with
            | Some (Verdict_library { ambiguous }) ->
                Hashtbl.set modules ~key:(key loc) ~data:(if ambiguous then Ambiguous else Verdicts)
            | _ -> ())
        | _ -> ());
        super#module_expr env module_expr

      method! opened ~top:_ ~include_:_ env denotes =
        match denotes with
        | Some (Verdict_library { ambiguous }) ->
            Lexical_scope.push_frame env (all_members (From_verdict { ambiguous }))
        | Some (Structure { values; modules }) ->
            let env = Lexical_scope.push_frame env values in
            (* A structure that included an unreadable module may bring a [Verdict] of its own:
               every module denoting Verdict in scope becomes ambiguous, as under that open. *)
            let outer =
              if Map.mem modules opened_elsewhere then
                Map.map env.Lexical_scope.modules ~f:ambiguate
              else env.Lexical_scope.modules
            in
            { env with Lexical_scope.modules = later_wins outer modules }
        | Some Standard -> env
        | Some Unknown | None ->
            let env = Lexical_scope.push_frame env (all_members From_elsewhere) in
            {
              env with
              Lexical_scope.modules =
                Map.set
                  (Map.map env.Lexical_scope.modules ~f:ambiguate)
                  ~key:opened_elsewhere ~data:Unknown;
            }

      method! ident env ident =
        let record ?(table = table) name ownership =
          Hashtbl.set table ~key:(key ident.loc)
            ~data:
              {
                member = name;
                ownership;
                spelled =
                  String.concat ~sep:"."
                    (Option.value ~default:[ name ]
                       (Option.try_with (fun () -> Read.flatten_longident ident.txt)));
              }
        in
        match ident.txt with
        | Longident.Lident name when member name ->
            let rec decide passed = function
              | [] -> Free
              | From_elsewhere :: outer -> decide true outer
              | From_verdict { ambiguous } :: _ ->
                  if passed || ambiguous then Ambiguous else Verdicts
              | Source :: _ -> Not_verdicts
            in
            record name
              (decide false
                 (List.filter_map env.Lexical_scope.frames ~f:(fun frame -> Map.find frame name)))
        | Ldot (prefix, name) when member name ->
            record name
              (match self#module_path env prefix with
              | Some (Verdict_library { ambiguous }) -> if ambiguous then Ambiguous else Verdicts
              | Some (Structure { values; _ }) ->
                  Option.value_map (Map.find values name) ~default:Not_verdicts
                    ~f:ownership_of_value
              | Some (Standard | Unknown) | None -> Not_verdicts)
        | Ldot (prefix, name) when List.mem leg_constructors name ~equal:String.equal ->
            (* A structure's export of a leg constructor is not tracked: such a path is not
               [Verdict]'s here, and the leg it builds goes unread rather than misread. *)
            record ~table:legs name
              (match self#module_path env prefix with
              | Some (Verdict_library { ambiguous }) -> if ambiguous then Ambiguous else Verdicts
              | Some (Structure _ | Standard | Unknown) | None -> Not_verdicts)
        | _ -> ()
    end
  in
  ignore
    (walker#structure { Lexical_scope.frames = []; modules = Map.empty (module String) } ast
      : structure);
  { values = table; legs; modules }

(** Adds [t]'s resolutions to [into]'s, for a reader walking a second source beside the first
    (gh-ocannl-2286): keyed by character positions, which the reader keeps apart across the two. *)
let absorb ~(into : t) (t : t) =
  let copy source target =
    Hashtbl.iteri source ~f:(fun ~key ~data -> Hashtbl.set target ~key ~data)
  in
  copy t.values into.values;
  copy t.legs into.legs;
  copy t.modules into.modules

(* A callee under type constraints or coercions is the path it wraps. *)
let peel = Ocaml_source.peel

(** The resolution of [expr], a claim name's identifier under any constraints, where it is one. *)
let resolve (t : t) expr =
  match (peel expr).pexp_desc with
  | Pexp_ident { loc; _ } -> Hashtbl.find t.values (key loc)
  | _ -> None

(** The resolution of the claim name spelled at [loc], where it is one. *)
let resolve_at (t : t) (loc : Location.t) = Hashtbl.find t.values (key loc)

(** The resolution of [expr] as a {!leg_constructors} identifier, where it is one. *)
let resolve_leg (t : t) expr =
  match (peel expr).pexp_desc with
  | Pexp_ident { loc; _ } -> Hashtbl.find t.legs (key loc)
  | _ -> None

(** Whether [module_expr], under any constraints, is a path denoting [Verdict]: [Verdicts],
    [Ambiguous], or [Not_verdicts] for anything else. *)
let rec module_ownership (t : t) module_expr =
  match module_expr.pmod_desc with
  | Pmod_constraint (inner, _) -> module_ownership t inner
  | Pmod_ident { loc; _ } -> Option.value (Hashtbl.find t.modules (key loc)) ~default:Not_verdicts
  | _ -> Not_verdicts
