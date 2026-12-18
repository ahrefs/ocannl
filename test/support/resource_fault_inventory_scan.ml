(** Machine-check of [docs/resource-fault-injection-inventory.md] against the live
    [Ir.Resource_fault_injection.point] type, repository test files, and cited module hooks
    (gh-ocannl-778).

    {1 Recognised forms (closed boundary)}

    - {b Table structure}: Markdown pipe-table lines (stripped line starting and ending with ['|']),
      skipping the first header row and any separator row whose cells contain only ['-'], [':'], and
      whitespace. Every data row must have exactly four pipe-delimited cells
      ([Seam | Failure mode | Status and acceptance evidence | Remaining leg]).
    - {b Inline code tokens}: single-line, single-backtick spans ([`...`]) inside table data rows.
      Unclosed backticks on a row are refused; double-backtick fences and prose outside the pipe
      table are deliberately not read.
    - {b Point coverage}: the complete constructor set is derived directly from
      [Ir.Resource_fault_injection.all_of_point] (never a copied list). Every constructor must
      appear as a backticked token ([`<Point>`] or [`Resource_fault_injection.<Point>`]) in at least
      one table data row.
    - {b Qualified fault-injector references}: every backticked token starting with
      [Resource_fault_injection.] or [FI.] in a table row must name a live constructor of
      [all_of_point] or a full qualified exported path of
      [arrayjit/lib/resource_fault_injection.mli].
    - {b Cited repository paths}: every backticked token in a table row containing ['/'] and ending
      in [".ml"], [".mli"], [".md"], or [".sh"] must exist in the repository's [Source_inventory].
    - {b Covered-row test requirement}: every data row whose [Status and acceptance evidence] cell
      starts with ["Covered"] must cite at least one existing [".ml"] test file under ["test/"] or
      ["arrayjit/test/"] in that cell.
    - {b Cited [Autotune.*] hooks}: every backticked token starting with ["Autotune."] in a table
      row must name a full qualified value, module, type, or exception path (including nested
      submodules such as [Autotune.Seam.<name>], [Autotune.Family_decision.<name>],
      [Autotune.Driver.<name>], or [Autotune.Context_driver.<name>]) declared in
      [arrayjit/autotune/autotune.mli] or its transitive includes.
    - {b Interface and implementation export resolution (closed boundary)}: sibling resolution is
      source-parsed ([Ppxlib.Parse.interface] for [.mli], [Ppxlib.Parse.implementation] for [.ml]),
      not compiled-interface ([.cmi]) based (cf. [test/operations/ppx_dsl_cmi.ml]; migrating scans
      to [.cmi] inspection belongs to ahrefs/ocannl#2665). {!resolve_in_dir} /
      {!resolve_in_inventory} looks up [<dir>/<uncapitalized_name>.mli] first and falls back to
      [<dir>/<uncapitalized_name>.ml] only when no sibling [.mli] exists.
    - Recognised [.mli] items: [Psig_value], [Psig_type], [Psig_exception], [Psig_module],
      [Psig_recmodule], [Psig_modtype], [Psig_include].
    - Recognised [.ml] items: top-level and submodule [Pstr_value] (bound variable names extracted
      from [pvb_pat] via {!Dead_export_scan.pattern_names}, ignoring wildcard [_] and local
      [let ... in ...] expressions), [Pstr_primitive], [Pstr_type], [Pstr_exception], [Pstr_module],
      [Pstr_recmodule], [Pstr_modtype], [Pstr_include]. [Pstr_open] exports nothing; modules
      mentioned only in type expressions (such as [type seeded_memo = Seeded_memo.t]) stay hidden;
      signature-constrained module expressions ([Pmod_constraint (_, mty)], including constrained
      functors) export only [mty] and hide implementation-only helpers.
    - Recognised [include] targets: [Pmty_signature], [Pmty_functor] (binding named parameters in a
      lexical scope before walking the body), [Pmty_with], [Pmty_typeof] (over [Pmod_constraint] —
      validating the constrained module expression without exporting its unexposed items before
      exporting the constraining signature — [Pmod_structure], [Pmod_functor], and unqualified
      [Pmod_ident] / [Pmod_apply] resolved against lexical [module] scopes or [~resolve_module]),
      and unqualified [Pmty_ident] resolved against lexical [module type] scopes. Local module and
      module-type aliases capture their declaration environment so nested shadowing does not rebind
      them.
    - Fail-closed rule: any [include] target outside those resolved forms — an absent sibling
      module, a qualified module or module-type path, an unknown module-type name, or an
      unrecognised module expression or module type — is recorded in [unresolved_includes] with both
      the including file path and the unresolved module name, and fails the scan.

    Deliberately out of scope: relative Markdown links (enforced by [markdown_links]), prose outside
    the pipe table, bare unbackticked identifiers, runtime test execution, PPX-generated exports
    ([@@deriving ...], extension payloads), class/class-type/type-extension items, cross-directory
    qualified module paths outside [~resolve_module], and type-checker semantics beyond AST
    structure. *)

open Base

type finding =
  | Malformed_row of { line : int; cells : int }
  | Unclosed_backtick of { line : int }
  | Missing_point of { point : string }
  | Unknown_fi_member of { line : int; token : string }
  | Missing_cited_file of { line : int; path : string }
  | Covered_without_test of { line : int; seam : string }
  | Unknown_autotune_hook of { line : int; token : string }

let describe = function
  | Malformed_row { line; cells } ->
      Printf.sprintf "line %d: expected 4 pipe-table cells, found %d" line cells
  | Unclosed_backtick { line } -> Printf.sprintf "line %d: unclosed backtick span in table row" line
  | Missing_point { point } ->
      Printf.sprintf
        "Resource_fault_injection.point constructor `%s` is not named in any inventory table row"
        point
  | Unknown_fi_member { line; token } ->
      Printf.sprintf "line %d: `%s` is not a live constructor or export of Resource_fault_injection"
        line token
  | Missing_cited_file { line; path } ->
      Printf.sprintf "line %d: cited file `%s` does not exist in the repository" line path
  | Covered_without_test { line; seam } ->
      Printf.sprintf
        "line %d: Covered row %s cites no test `.ml` path under `test/` or `arrayjit/test/`" line
        seam
  | Unknown_autotune_hook { line; token } ->
      Printf.sprintf "line %d: cited hook `%s` is not declared in arrayjit/autotune/autotune.mli"
        line token

(** All constructor names of {!Ir.Resource_fault_injection.point}, derived directly from the type.
*)
let derived_points () =
  List.map Ir.Resource_fault_injection.all_of_point ~f:(fun pt ->
      Sexp.to_string (Ir.Resource_fault_injection.sexp_of_point pt))

type resolved_module =
  | Interface of { path : string; content : string }
  | Implementation of { path : string; content : string }

type resolved_include = { includer : string; module_name : string; target_path : string }
type unresolved_include = { includer : string; module_name : string }

type exports_result = {
  exports : Set.M(String).t;
  resolved_includes : resolved_include list;
  unresolved_includes : unresolved_include list;
}

let describe_unresolved_include { includer; module_name } =
  Printf.sprintf "%s: unresolved included module `%s`" includer module_name

(** Resolves a sibling module name in [dir] through [~read_file], preferring [<name>.mli] when
    present and falling back to [<name>.ml] only when no [.mli] exists.

    Sibling resolution reads source files ([Ppxlib.Parse.interface] /
    [Ppxlib.Parse.implementation]), not compiled [.cmi] interfaces (cf.
    [test/operations/ppx_dsl_cmi.ml]); migrating scans to [.cmi] inspection belongs to
    ahrefs/ocannl#2665. *)
let resolve_in_dir ~read_file ~dir mod_name =
  let base = String.uncapitalize mod_name in
  let stem = if String.is_empty dir || String.equal dir "." then base else dir ^ "/" ^ base in
  let mli_path = stem ^ ".mli" in
  match read_file mli_path with
  | Some content -> Some (Interface { path = mli_path; content })
  | None ->
      let ml_path = stem ^ ".ml" in
      Option.map (read_file ml_path) ~f:(fun content -> Implementation { path = ml_path; content })

let resolve_in_inventory inventory ~dir =
  let files = Source_inventory.files inventory in
  let read_file target =
    Option.map
      (List.find files ~f:(fun f -> String.equal f.Source_inventory.path target))
      ~f:(fun f -> Stdio.In_channel.read_all f.on_disk)
  in
  resolve_in_dir ~read_file ~dir

type local_module = Local_mty of Ppxlib.module_type | Local_me of Ppxlib.module_expr

type env = {
  modules : (int * string * local_module * env Lazy.t) Map.M(String).t;
  modtypes : (int * string * Ppxlib.module_type * env Lazy.t) Map.M(String).t;
}

let empty_env = { modules = Map.empty (module String); modtypes = Map.empty (module String) }

let merge_env ~base ~added =
  {
    modules = Map.merge_skewed base.modules added.modules ~combine:(fun ~key:_ _ v -> v);
    modtypes = Map.merge_skewed base.modtypes added.modtypes ~combine:(fun ~key:_ _ v -> v);
  }

let bind_functor_param ~next_id ~current_source ~env (param : Ppxlib.functor_parameter) =
  match param with
  | Unit -> env
  | Named ({ txt = Some param_name; _ }, param_mty) ->
      {
        env with
        modules =
          Map.set env.modules ~key:param_name
            ~data:(next_id (), current_source, Local_mty param_mty, Lazy.from_val env);
      }
  | Named ({ txt = None; _ }, _) -> env

type module_head = Head_ident of string | Head_qualified of string | Head_other

let rec longident_name (lid : Ppxlib.Longident.t) =
  match lid with
  | Lident s -> s
  | Ldot (parent, s) -> longident_name parent ^ "." ^ s
  | Lapply (fn, arg) -> Printf.sprintf "%s(%s)" (longident_name fn) (longident_name arg)

let rec module_head (me : Ppxlib.module_expr) =
  match me.pmod_desc with
  | Pmod_ident { txt = Lident name; _ } -> Head_ident name
  | Pmod_ident { txt = lid; _ } -> Head_qualified (longident_name lid)
  | Pmod_apply (fn, _) -> module_head fn
  | _ -> Head_other

let lexbuf_of ~source content =
  let lexbuf = Lexing.from_string content in
  lexbuf.lex_curr_p <- { lexbuf.lex_curr_p with pos_fname = source };
  lexbuf

(** Collects all value, module, module-type, type, and exception paths declared in an OCaml [.mli]
    interface or [.ml] implementation, retaining nested module qualification (e.g.
    ["Seam.with_hook"], ["Driver.rollback_execution"], ["Context_driver.rollback_execution"]),
    expanding same-file and included-module declarations as well as external sibling [.mli] / [.ml]
    includes supplied by [~resolve_module], and recording any unresolved [include] target in
    [unresolved_includes]. *)
let module_exports ?(resolve_module = fun _ -> None) root =
  let names = Hash_set.create (module String) in
  let next_id_counter = ref 0 in
  let next_id () =
    Int.incr next_id_counter;
    !next_id_counter
  in
  let resolved_rev = ref [] in
  let resolved_seen = Hash_set.create (module String) in
  let unresolved_rev = ref [] in
  let unresolved_seen = Hash_set.create (module String) in
  let add ~record_exports prefix name =
    if record_exports then
      let qualified =
        match prefix with [] -> name | _ -> String.concat ~sep:"." (List.rev (name :: prefix))
      in
      Hash_set.add names qualified
  in
  let record_resolved ~includer ~module_name ~target_path =
    let key = includer ^ "\000" ^ module_name ^ "\000" ^ target_path in
    if not (Hash_set.mem resolved_seen key) then (
      Hash_set.add resolved_seen key;
      resolved_rev := { includer; module_name; target_path } :: !resolved_rev)
  in
  let record_unresolved ~includer ~module_name =
    let key = includer ^ "\000" ^ module_name in
    if not (Hash_set.mem unresolved_seen key) then (
      Hash_set.add unresolved_seen key;
      unresolved_rev := { includer; module_name } :: !unresolved_rev)
  in
  let rec visit_unit ~record_exports ~visiting prefix unit =
    match unit with
    | Interface { path; content } ->
        let sig_items = Ppxlib.Parse.interface (lexbuf_of ~source:path content) in
        visit_sig ~record_exports ~current_source:path ~visiting:(Set.add visiting path)
          ~visiting_locals:(Set.empty (module Int))
          ~visiting_modtypes:(Set.empty (module Int))
          ~env:empty_env prefix sig_items
    | Implementation { path; content } ->
        let str_items = Ppxlib.Parse.implementation (lexbuf_of ~source:path content) in
        visit_structure ~record_exports ~current_source:path ~visiting:(Set.add visiting path)
          ~visiting_locals:(Set.empty (module Int))
          ~visiting_modtypes:(Set.empty (module Int))
          ~env:empty_env prefix str_items
  and visit_sig ~record_exports ~current_source ~visiting ~visiting_locals ~visiting_modtypes ~env
      prefix items =
    let _final_env, exported =
      List.fold items ~init:(env, empty_env)
        ~f:(fun (env, exported) (item : Ppxlib.signature_item) ->
          match item.psig_desc with
          | Psig_value vd ->
              add ~record_exports prefix vd.pval_name.txt;
              (env, exported)
          | Psig_type (_, tds) ->
              List.iter tds ~f:(fun td -> add ~record_exports prefix td.ptype_name.txt);
              (env, exported)
          | Psig_exception te ->
              add ~record_exports prefix te.ptyexn_constructor.pext_name.txt;
              (env, exported)
          | Psig_module md -> (
              match md.pmd_name.txt with
              | Some mod_name ->
                  add ~record_exports prefix mod_name;
                  ignore
                    (visit_mty ~record_exports ~current_source ~visiting ~visiting_locals
                       ~visiting_modtypes ~in_include:false ~env (mod_name :: prefix) md.pmd_type
                      : env);
                  let entry =
                    (next_id (), current_source, Local_mty md.pmd_type, Lazy.from_val env)
                  in
                  ( { env with modules = Map.set env.modules ~key:mod_name ~data:entry },
                    { exported with modules = Map.set exported.modules ~key:mod_name ~data:entry }
                  )
              | None ->
                  ignore
                    (visit_mty ~record_exports ~current_source ~visiting ~visiting_locals
                       ~visiting_modtypes ~in_include:false ~env prefix md.pmd_type
                      : env);
                  (env, exported))
          | Psig_recmodule mds ->
              let ids =
                List.map mds ~f:(fun md ->
                    Option.map md.pmd_name.txt ~f:(fun mod_name -> (mod_name, next_id (), md)))
              in
              let rec rec_env =
                lazy
                  (List.fold ids ~init:env ~f:(fun acc entry ->
                       match entry with
                       | Some (mod_name, id, md) ->
                           {
                             acc with
                             modules =
                               Map.set acc.modules ~key:mod_name
                                 ~data:(id, current_source, Local_mty md.pmd_type, rec_env);
                           }
                       | None -> acc))
              in
              let env' = Lazy.force rec_env in
              let exported' =
                List.fold ids ~init:exported ~f:(fun acc entry ->
                    match entry with
                    | Some (mod_name, id, md) ->
                        add ~record_exports prefix mod_name;
                        ignore
                          (visit_mty ~record_exports ~current_source ~visiting ~visiting_locals
                             ~visiting_modtypes ~in_include:false ~env:env' (mod_name :: prefix)
                             md.pmd_type
                            : env);
                        {
                          acc with
                          modules =
                            Map.set acc.modules ~key:mod_name
                              ~data:(id, current_source, Local_mty md.pmd_type, rec_env);
                        }
                    | None -> acc)
              in
              (env', exported')
          | Psig_modtype mtd -> (
              add ~record_exports prefix mtd.pmtd_name.txt;
              match mtd.pmtd_type with
              | None -> (env, exported)
              | Some mty ->
                  ignore
                    (visit_mty ~record_exports ~current_source ~visiting ~visiting_locals
                       ~visiting_modtypes ~in_include:false ~env (mtd.pmtd_name.txt :: prefix) mty
                      : env);
                  let entry = (next_id (), current_source, mty, Lazy.from_val env) in
                  ( { env with modtypes = Map.set env.modtypes ~key:mtd.pmtd_name.txt ~data:entry },
                    {
                      exported with
                      modtypes = Map.set exported.modtypes ~key:mtd.pmtd_name.txt ~data:entry;
                    } ))
          | Psig_include id ->
              let added =
                visit_mty ~record_exports ~current_source ~visiting ~visiting_locals
                  ~visiting_modtypes ~in_include:true ~env prefix id.pincl_mod
              in
              (merge_env ~base:env ~added, merge_env ~base:exported ~added)
          | Psig_typesubst _ | Psig_typext _ | Psig_modsubst _ | Psig_modtypesubst _ | Psig_open _
          | Psig_class _ | Psig_class_type _ | Psig_attribute _ | Psig_extension _ ->
              (env, exported))
    in
    exported
  and visit_structure ~record_exports ~current_source ~visiting ~visiting_locals ~visiting_modtypes
      ~env prefix items =
    let _final_env, exported =
      List.fold items ~init:(env, empty_env)
        ~f:(fun (env, exported) (item : Ppxlib.structure_item) ->
          match item.pstr_desc with
          | Pstr_value (_, bindings) ->
              List.iter bindings ~f:(fun binding ->
                  List.iter
                    (Dead_export_scan.pattern_names binding.pvb_pat)
                    ~f:(add ~record_exports prefix));
              (env, exported)
          | Pstr_primitive vd ->
              add ~record_exports prefix vd.pval_name.txt;
              (env, exported)
          | Pstr_type (_, tds) ->
              List.iter tds ~f:(fun td -> add ~record_exports prefix td.ptype_name.txt);
              (env, exported)
          | Pstr_exception te ->
              add ~record_exports prefix te.ptyexn_constructor.pext_name.txt;
              (env, exported)
          | Pstr_module mb -> (
              match mb.pmb_name.txt with
              | Some mod_name ->
                  add ~record_exports prefix mod_name;
                  ignore
                    (visit_module_expr ~record_exports ~current_source ~visiting ~visiting_locals
                       ~visiting_modtypes ~in_include:false ~env (mod_name :: prefix) mb.pmb_expr
                      : env);
                  let entry =
                    (next_id (), current_source, Local_me mb.pmb_expr, Lazy.from_val env)
                  in
                  ( { env with modules = Map.set env.modules ~key:mod_name ~data:entry },
                    { exported with modules = Map.set exported.modules ~key:mod_name ~data:entry }
                  )
              | None -> (env, exported))
          | Pstr_recmodule mbs ->
              let ids =
                List.map mbs ~f:(fun mb ->
                    Option.map mb.pmb_name.txt ~f:(fun mod_name -> (mod_name, next_id (), mb)))
              in
              let rec rec_env =
                lazy
                  (List.fold ids ~init:env ~f:(fun acc entry ->
                       match entry with
                       | Some (mod_name, id, mb) ->
                           {
                             acc with
                             modules =
                               Map.set acc.modules ~key:mod_name
                                 ~data:(id, current_source, Local_me mb.pmb_expr, rec_env);
                           }
                       | None -> acc))
              in
              let env' = Lazy.force rec_env in
              let exported' =
                List.fold ids ~init:exported ~f:(fun acc entry ->
                    match entry with
                    | Some (mod_name, id, mb) ->
                        add ~record_exports prefix mod_name;
                        ignore
                          (visit_module_expr ~record_exports ~current_source ~visiting
                             ~visiting_locals ~visiting_modtypes ~in_include:false ~env:env'
                             (mod_name :: prefix) mb.pmb_expr
                            : env);
                        {
                          acc with
                          modules =
                            Map.set acc.modules ~key:mod_name
                              ~data:(id, current_source, Local_me mb.pmb_expr, rec_env);
                        }
                    | None -> acc)
              in
              (env', exported')
          | Pstr_modtype mtd -> (
              add ~record_exports prefix mtd.pmtd_name.txt;
              match mtd.pmtd_type with
              | None -> (env, exported)
              | Some mty ->
                  ignore
                    (visit_mty ~record_exports ~current_source ~visiting ~visiting_locals
                       ~visiting_modtypes ~in_include:false ~env (mtd.pmtd_name.txt :: prefix) mty
                      : env);
                  let entry = (next_id (), current_source, mty, Lazy.from_val env) in
                  ( { env with modtypes = Map.set env.modtypes ~key:mtd.pmtd_name.txt ~data:entry },
                    {
                      exported with
                      modtypes = Map.set exported.modtypes ~key:mtd.pmtd_name.txt ~data:entry;
                    } ))
          | Pstr_include id ->
              let added =
                visit_module_expr ~record_exports ~current_source ~visiting ~visiting_locals
                  ~visiting_modtypes ~in_include:true ~env prefix id.pincl_mod
              in
              (merge_env ~base:env ~added, merge_env ~base:exported ~added)
          | Pstr_open _ | Pstr_eval _ | Pstr_typext _ | Pstr_class _ | Pstr_class_type _
          | Pstr_attribute _ | Pstr_extension _ ->
              (env, exported))
    in
    exported
  and resolve_and_visit_named_module ~record_exports ~current_source ~visiting ~visiting_locals
      ~visiting_modtypes ~in_include ~env prefix mod_name =
    match Map.find env.modules mod_name with
    | Some (id, origin_source, body, decl_env) ->
        if in_include then
          record_resolved ~includer:current_source ~module_name:mod_name ~target_path:origin_source;
        if Set.mem visiting_locals id then empty_env
        else
          let visiting_locals = Set.add visiting_locals id in
          let decl_env = Lazy.force decl_env in
          let added =
            match body with
            | Local_mty mty ->
                visit_mty ~record_exports ~current_source:origin_source ~visiting ~visiting_locals
                  ~visiting_modtypes ~in_include ~env:decl_env prefix mty
            | Local_me me ->
                visit_module_expr ~record_exports ~current_source:origin_source ~visiting
                  ~visiting_locals ~visiting_modtypes ~in_include ~env:decl_env prefix me
          in
          if in_include then added else empty_env
    | None -> (
        match resolve_module mod_name with
        | Some ((Interface { path; _ } | Implementation { path; _ }) as unit) ->
            if in_include then
              record_resolved ~includer:current_source ~module_name:mod_name ~target_path:path;
            if Set.mem visiting path then empty_env
            else
              let included_env = visit_unit ~record_exports ~visiting prefix unit in
              if in_include then included_env else empty_env
        | None ->
            if in_include then record_unresolved ~includer:current_source ~module_name:mod_name;
            empty_env)
  and visit_module_expr ~record_exports ~current_source ~visiting ~visiting_locals
      ~visiting_modtypes ~in_include ~env prefix (me : Ppxlib.module_expr) =
    match me.pmod_desc with
    | Pmod_constraint (inner_me, body) ->
        ignore
          (visit_module_expr ~record_exports:false ~current_source ~visiting ~visiting_locals
             ~visiting_modtypes ~in_include ~env prefix inner_me
            : env);
        visit_mty ~record_exports ~current_source ~visiting ~visiting_locals ~visiting_modtypes
          ~in_include ~env prefix body
    | Pmod_structure items ->
        visit_structure ~record_exports ~current_source ~visiting ~visiting_locals
          ~visiting_modtypes ~env prefix items
    | Pmod_functor (param, body) ->
        let body_env = bind_functor_param ~next_id ~current_source ~env param in
        visit_module_expr ~record_exports ~current_source ~visiting ~visiting_locals
          ~visiting_modtypes ~in_include ~env:body_env prefix body
    | _ -> (
        match module_head me with
        | Head_ident mod_name ->
            resolve_and_visit_named_module ~record_exports ~current_source ~visiting
              ~visiting_locals ~visiting_modtypes ~in_include ~env prefix mod_name
        | Head_qualified qname ->
            if in_include then record_unresolved ~includer:current_source ~module_name:qname;
            empty_env
        | Head_other ->
            if in_include then
              record_unresolved ~includer:current_source
                ~module_name:"<unrecognised module expression>";
            empty_env)
  and visit_mty ~record_exports ~current_source ~visiting ~visiting_locals ~visiting_modtypes
      ~in_include ~env prefix (mty : Ppxlib.module_type) =
    match mty.pmty_desc with
    | Pmty_signature items ->
        visit_sig ~record_exports ~current_source ~visiting ~visiting_locals ~visiting_modtypes ~env
          prefix items
    | Pmty_functor (param, body) ->
        let body_env = bind_functor_param ~next_id ~current_source ~env param in
        visit_mty ~record_exports ~current_source ~visiting ~visiting_locals ~visiting_modtypes
          ~in_include ~env:body_env prefix body
    | Pmty_with (body, _) ->
        visit_mty ~record_exports ~current_source ~visiting ~visiting_locals ~visiting_modtypes
          ~in_include ~env prefix body
    | Pmty_typeof me ->
        visit_module_expr ~record_exports ~current_source ~visiting ~visiting_locals
          ~visiting_modtypes ~in_include ~env prefix me
    | Pmty_ident { txt = Lident name; _ } -> (
        match Map.find env.modtypes name with
        | Some (id, origin_source, body, decl_env) ->
            if in_include then
              record_resolved ~includer:current_source ~module_name:name ~target_path:origin_source;
            if Set.mem visiting_modtypes id then empty_env
            else
              let visiting_modtypes = Set.add visiting_modtypes id in
              let added =
                visit_mty ~record_exports ~current_source:origin_source ~visiting ~visiting_locals
                  ~visiting_modtypes ~in_include ~env:(Lazy.force decl_env) prefix body
              in
              if in_include then added else empty_env
        | None ->
            if in_include then record_unresolved ~includer:current_source ~module_name:name;
            empty_env)
    | Pmty_ident { txt = lid; _ } ->
        if in_include then
          record_unresolved ~includer:current_source ~module_name:(longident_name lid);
        empty_env
    | Pmty_alias { txt = Lident mod_name; _ } ->
        resolve_and_visit_named_module ~record_exports ~current_source ~visiting ~visiting_locals
          ~visiting_modtypes ~in_include ~env prefix mod_name
    | Pmty_alias { txt = lid; _ } ->
        if in_include then
          record_unresolved ~includer:current_source ~module_name:(longident_name lid);
        empty_env
    | Pmty_extension _ ->
        if in_include then
          record_unresolved ~includer:current_source ~module_name:"<module type extension>";
        empty_env
  in
  ignore (visit_unit ~record_exports:true ~visiting:(Set.empty (module String)) [] root : env);
  {
    exports = Set.of_list (module String) (Hash_set.to_list names);
    resolved_includes = List.rev !resolved_rev;
    unresolved_includes = List.rev !unresolved_rev;
  }

let mli_exports ?(source = "<interface>") ?resolve_module content =
  module_exports ?resolve_module (Interface { path = source; content })

let is_separator_cell cell =
  let s = String.strip cell in
  (not (String.is_empty s))
  && String.for_all s ~f:(fun c -> Char.equal c '-' || Char.equal c ':' || Char.is_whitespace c)

let split_table_row line =
  let stripped = String.strip line in
  if not (String.is_prefix stripped ~prefix:"|" && String.is_suffix stripped ~suffix:"|") then None
  else
    let inner = String.sub stripped ~pos:1 ~len:(String.length stripped - 2) in
    Some (String.split inner ~on:'|' |> List.map ~f:String.strip)

let backtick_tokens text =
  let len = String.length text in
  let rec loop i acc =
    if i >= len then Ok (List.rev acc)
    else if Char.equal text.[i] '`' then
      match String.index_from text (i + 1) '`' with
      | None -> Error ()
      | Some j ->
          let tok = String.sub text ~pos:(i + 1) ~len:(j - i - 1) in
          let acc = if String.is_empty tok then acc else tok :: acc in
          loop (j + 1) acc
    else loop (i + 1) acc
  in
  loop 0 []

let is_source_path tok =
  String.contains tok '/'
  && (not (String.contains tok ' '))
  && List.exists [ ".ml"; ".mli"; ".md"; ".sh" ] ~f:(fun suffix -> String.is_suffix tok ~suffix)

let is_test_source_path tok =
  String.is_suffix tok ~suffix:".ml"
  && (String.is_prefix tok ~prefix:"test/" || String.is_prefix tok ~prefix:"arrayjit/test/")

let head_path tok =
  let len = String.length tok in
  let stop =
    String.lfindi tok ~f:(fun _ c ->
        not (Char.is_alphanum c || Char.equal c '_' || Char.equal c '\'' || Char.equal c '.'))
    |> Option.value ~default:len
  in
  String.prefix tok stop

type result = { data_rows : int; findings : finding list }

let check ~points ~fi_exports ~autotune_exports ~file_exists doc =
  let point_set = Set.of_list (module String) points in
  let seen_points = Hash_set.create (module String) in
  let findings = ref [] in
  let add f = findings := f :: !findings in
  let lines = String.split_lines doc in
  let header_seen = ref false in
  let data_rows = ref 0 in
  List.iteri lines ~f:(fun idx line ->
      let line_no = idx + 1 in
      match split_table_row line with
      | None -> ()
      | Some cells ->
          if List.for_all cells ~f:is_separator_cell then ()
          else if not !header_seen then (
            header_seen := true;
            if List.length cells <> 4 then
              add (Malformed_row { line = line_no; cells = List.length cells }))
          else (
            Int.incr data_rows;
            match cells with
            | [ seam; _failure_mode; status; _remaining ] ->
                let row_tokens_of cell =
                  match backtick_tokens cell with
                  | Ok toks -> toks
                  | Error () ->
                      add (Unclosed_backtick { line = line_no });
                      []
                in
                let all_cell_tokens = List.map cells ~f:row_tokens_of in
                let status_tokens = List.nth_exn all_cell_tokens 2 in
                let row_tokens = List.concat all_cell_tokens in
                (if String.is_prefix status ~prefix:"Covered" then
                   let has_existing_test =
                     List.exists status_tokens ~f:(fun tok ->
                         is_test_source_path tok && file_exists tok)
                   in
                   if not has_existing_test then add (Covered_without_test { line = line_no; seam }));
                List.iter row_tokens ~f:(fun tok ->
                    if Set.mem point_set tok then Hash_set.add seen_points tok;
                    (match
                       Option.first_some
                         (String.chop_prefix tok ~prefix:"Resource_fault_injection.")
                         (String.chop_prefix tok ~prefix:"FI.")
                     with
                    | Some rest ->
                        let member = head_path rest in
                        if Set.mem point_set member then Hash_set.add seen_points member
                        else if String.is_empty member || not (Set.mem fi_exports member) then
                          add (Unknown_fi_member { line = line_no; token = tok })
                    | None -> ());
                    (match String.chop_prefix tok ~prefix:"Autotune." with
                    | Some rest ->
                        let member = head_path rest in
                        if String.is_empty member || not (Set.mem autotune_exports member) then
                          add (Unknown_autotune_hook { line = line_no; token = tok })
                    | None -> ());
                    if is_source_path tok && not (file_exists tok) then
                      add (Missing_cited_file { line = line_no; path = tok }))
            | _ -> add (Malformed_row { line = line_no; cells = List.length cells })));
  List.iter points ~f:(fun point ->
      if not (Hash_set.mem seen_points point) then add (Missing_point { point }));
  { data_rows = !data_rows; findings = List.rev !findings }
