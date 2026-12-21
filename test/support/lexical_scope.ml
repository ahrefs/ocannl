(** A lexical scope model for the scans that resolve names in OCaml sources: which binding an
    identifier reaches at the point it is spelled, the way OCaml decides it, rather than whichever
    binding of that name the file happens to hold somewhere.

    Extracted from [Ll_test_scan] (staging#815), whose review rounds found file-wide resolution
    wrong three times over, so that [Codegen_text_scan] resolves over the same model
    (gh-ocannl-1079): there, a module alias looked up file-wide and a literal [let] keyed by its
    name alone made [codegen_text_inventory] record another binding's text for a pin, and drop the
    pins of two same-named bindings outright.

    The model is parameterised over what a name DENOTES, since each scan asks its own question of it
    -- a harness value and its class, a string literal, a module whose calls are attributed:

    - a value name resolves through [frames], innermost first: the bindings the source makes itself,
      with what each denotes, and whatever an [open]/[include] brought in, where the scan can model
      it. Every binding form scopes its names -- [let] (and [let rec] over its own right-hand
      sides), function parameters in order, match and [try] cases, [for] indices, binding operators,
      [external]s, class parameters and [let]s, an object's self and (for subsequent methods and
      initializers, never [val] initializers or [inherit] expressions) its instance variables and
      ancestor aliases -- and a later structure item sees the earlier ones.
    - a module name resolves through [modules]. A later binding of the name to anything else
      replaces what it denoted -- a module, a recursive module, a functor parameter in its body, a
      [(module B)] unpack -- and a nested structure's or signature's bindings die with it, as do its
      opens.

    {b Recognised open and signature forms (closed).} All seven OCaml AST open forms propagate
    [self#opened]: [Pstr_open], [Pexp_open], [Pcl_open], [Ppat_open], [Ptyp_open], [Pcty_open], and
    [Psig_open] (plus [Pstr_include] for structure includes). Within a [signature], [Psig_open],
    [Psig_module] (binding [Pmty_alias] paths and shadowing other module types), [Psig_modsubst],
    and [Psig_recmodule] scope over later items of that signature alone; [Pmty_functor] parameters
    shadow their name in the result module type. Deliberately not modelled: [Psig_include] (carries
    a module type, not a module path), [Pmty_with] external constraints, and instance variables
    inherited implicitly from a parent class.

    What an [open] of a module the scan cannot read brings in is not modelled: its exported names
    are unknown, so it is not taken to shadow anything. Each scan states what that costs it. *)

open Base
open Ppxlib

type ('v, 'm) env = { frames : 'v Map.M(String).t list; modules : 'm Map.M(String).t }

let head = Ocaml_source.head

let pattern_vars patterns =
  let found = ref [] in
  let collector =
    object
      inherit Ast_traverse.iter as super

      method! pattern p =
        (match p.ppat_desc with
        | Ppat_var { txt; _ } | Ppat_alias (_, { txt; _ }) -> found := txt :: !found
        | _ -> ());
        super#pattern p
    end
  in
  List.iter patterns ~f:collector#pattern;
  !found

(** Every value name a pattern binds (variables and [as] aliases), deduplicated and sorted. *)
let pattern_names pattern = pattern_vars [ pattern ] |> List.dedup_and_sort ~compare:String.compare

(** Every value name bound directly to the whole matched value (through variables, type constraints,
    pattern-local opens, [as]-alias chains, and or-patterns where every branch binds the whole
    value; never destructuring sub-patterns), deduplicated and sorted. *)
let pattern_whole_names pattern =
  let rec go acc pattern =
    match pattern.ppat_desc with
    | Ppat_var { txt; _ } -> txt :: acc
    | Ppat_constraint (inner, _) | Ppat_open (_, inner) -> go acc inner
    | Ppat_alias (inner, { txt; _ }) -> go (txt :: acc) inner
    | Ppat_or (left, right) ->
        let right_names = go [] right in
        List.filter (go [] left) ~f:(List.mem right_names ~equal:String.equal) @ acc
    | Ppat_any | Ppat_constant _ | Ppat_interval _ | Ppat_tuple _ | Ppat_construct _
    | Ppat_variant _ | Ppat_record _ | Ppat_array _ | Ppat_type _ | Ppat_lazy _ | Ppat_unpack _
    | Ppat_exception _ | Ppat_extension _ ->
        acc
  in
  go [] pattern |> List.dedup_and_sort ~compare:String.compare

let pattern_unpacks patterns =
  let found = ref [] in
  let collector =
    object
      inherit Ast_traverse.iter as super

      method! pattern p =
        (match p.ppat_desc with
        | Ppat_unpack { txt = Some name; _ } -> found := name :: !found
        | _ -> ());
        super#pattern p
    end
  in
  List.iter patterns ~f:collector#pattern;
  !found

let bind_values env names denotes =
  match names with
  | [] -> env
  | _ ->
      let frame =
        Map.of_alist_reduce
          (module String)
          (List.map names ~f:(fun name -> (name, denotes)))
          ~f:(fun _ later -> later)
      in
      { env with frames = frame :: env.frames }

(** A frame of names brought in together, as an [open] of a module the scan can read brings its
    values. *)
let push_frame env frame = { env with frames = frame :: env.frames }

let lookup env name = List.find_map env.frames ~f:(fun frame -> Map.find frame name)

(** Walks a structure under {!env}. A scan instantiates it with what a name denotes ({!local}, a
    binding group's {!define}, a module path's {!module_path}) and observes the walk through
    {!ident}, called on every value identifier with the scope it is spelled in. *)
class virtual ['v, 'm] scoped =
  object (self)
    inherit [('v, 'm) env] Ast_traverse.map_with_context as super

    method virtual local : 'v
    (** What a name a pattern binds denotes: a parameter, a match case, a [for] index. *)

    method virtual module_path : ('v, 'm) env -> Longident.t -> 'm option
    (** What a module path denotes in scope, [None] for what the scan does not model. *)

    method shadowed : 'm option = None
    (** What a module name denotes once a binding the scan cannot see into -- a functor parameter,
        an unpack, a recursive module, a [struct] -- takes it over. [None] forgets the name, which
        is right where an unmodelled name means "not ours"; a scan to which an unbound name means
        the library module of that name answers a denotation of its own here instead. *)

    method ident (_ : ('v, 'm) env) (_ : longident_loc) = ()
    (** Called on every value identifier, and on a binding operator's name, with its scope. *)

    method let_denotes (_ : value_binding) : 'v = self#local
    (** What the names of one [let] binding denote, for a [let] in expression or class position. *)

    method binding_denotes (_ : ('v, 'm) env) binding = self#let_denotes binding
    (** The lexical form of {!let_denotes}, for a scan following an identifier in the RHS. *)

    method recursive_denotes ~top:(_ : bool) env bindings = self#denotations env Recursive bindings
    (** Bindings visible in recursive RHSs; defaults to the group's ordinary denotations. *)

    method define ~top:(_ : bool) env rec_flag bindings ~walk =
      let inner =
        match rec_flag with
        | Nonrecursive -> env
        | Recursive -> self#bind_group env bindings (self#denotations env rec_flag bindings)
      in
      List.iter bindings ~f:(walk inner);
      self#denotations env rec_flag bindings
    (** How a structure's binding group enters scope for the items after it: it walks the group
        itself, through [walk], and returns what each binding's names denote. [top] is whether the
        group is in the file's own structure. *)

    method declare ~top:(_ : bool) (_ : ('v, 'm) env) (_ : value_description) : 'v = self#local
    (** What an [external] declares, as {!define} for a binding group. *)

    method opened ~top:(_ : bool) ~include_:(_ : bool) env (_ : 'm option) : ('v, 'm) env = env
    (** The scope after an [open] (or, with [include_], a structure's [include]) of a module
        denoting what is given. The default brings nothing in. *)

    method item_scope ~top:(_ : bool) env (_ : structure_item) = env
    (** Scan-specific declarations entering scope after one structure item, such as constructors.
        Called after the item's own traversal and ordinary value/module/open bindings. *)

    method finished (_ : ('v, 'm) env) = ()
    (** Called with the scope at the end of the top-level structure. *)

    method module_of env module_expr =
      match module_expr.pmod_desc with
      | Pmod_constraint (inner, _) -> self#module_of env inner
      | Pmod_ident { txt; _ } -> self#module_path env txt
      | _ -> self#shadowed

    method forget env names =
      {
        env with
        modules =
          List.fold names ~init:env.modules ~f:(fun modules name ->
              match self#shadowed with
              | Some denotes -> Map.set modules ~key:name ~data:denotes
              | None -> Map.remove modules name);
      }

    method bind_module env name module_expr =
      {
        env with
        modules =
          (match self#module_of env module_expr with
          | Some denotes -> Map.set env.modules ~key:name ~data:denotes
          | None -> Map.remove env.modules name);
      }

    method bind_patterns env patterns =
      self#forget (bind_values env (pattern_vars patterns) self#local) (pattern_unpacks patterns)
    (** A pattern's value variables enter scope as {!local}, and the modules it unpacks
        ([(module B : S)]) shadow whatever those names denoted. *)

    method bind_parameters env patterns = self#bind_patterns env patterns
    (** The parameter-specific form of {!bind_patterns}, defaulting to the same local denotation. *)

    method bind_parameter env (_ : arg_label) pattern = self#bind_parameters env [ pattern ]
    (** One ordinary function parameter, with its argument label available to a scan. *)

    method bind_group env bindings denotes =
      List.fold2_exn
        (List.map bindings ~f:(fun b -> pattern_vars [ b.pvb_pat ]))
        denotes
        ~init:(self#forget env (pattern_unpacks (List.map bindings ~f:(fun b -> b.pvb_pat))))
        ~f:(fun env names denotes -> bind_values env names denotes)
    (** A binding group's names, each binding's with what {!let_denotes} gives it. *)

    method denotations env rec_flag bindings =
      let rhs_scope =
        match rec_flag with
        | Nonrecursive -> env
        | Recursive -> self#bind_patterns env (List.map bindings ~f:(fun b -> b.pvb_pat))
      in
      List.map bindings ~f:(self#binding_denotes rhs_scope)
    (** Recursive RHS names shadow the outer group before any RHS-dependent denotation is read. *)

    method bindings env rec_flag bindings =
      let denotes = self#denotations env rec_flag bindings in
      let inner =
        match rec_flag with
        | Recursive -> self#bind_group env bindings denotes
        | Nonrecursive -> env
      in
      List.iter bindings ~f:(fun b -> ignore (self#value_binding inner b : value_binding));
      self#bind_group env bindings denotes

    method! case env c =
      let inner = self#bind_patterns env [ c.pc_lhs ] in
      ignore (self#pattern env c.pc_lhs : pattern);
      Option.iter c.pc_guard ~f:(fun g -> ignore (self#expression inner g : expression));
      ignore (self#expression inner c.pc_rhs : expression);
      c

    val mutable depth = 0

    method! structure env items =
      depth <- depth + 1;
      let top = depth = 1 in
      let final =
        List.fold items ~init:env ~f:(fun env item ->
            let next =
              match item.pstr_desc with
              | Pstr_value (rec_flag, bindings) ->
                  let inner =
                    match rec_flag with
                    | Nonrecursive -> env
                    | Recursive ->
                        self#bind_group env bindings (self#recursive_denotes ~top env bindings)
                  in
                  let denotes =
                    self#define ~top env rec_flag bindings ~walk:(fun _ b ->
                        ignore (self#value_binding inner b : value_binding))
                  in
                  self#bind_group env bindings denotes
              | Pstr_primitive ({ pval_name = { txt = name; _ }; _ } as declaration) ->
                  bind_values env [ name ] (self#declare ~top env declaration)
              | Pstr_recmodule declarations ->
                  let env =
                    self#forget env (List.filter_map declarations ~f:(fun d -> d.pmb_name.txt))
                  in
                  ignore (self#structure_item env item : structure_item);
                  env
              | Pstr_module { pmb_name = { txt = Some name; _ }; pmb_expr; _ } ->
                  ignore (self#structure_item env item : structure_item);
                  self#bind_module env name pmb_expr
              | Pstr_open { popen_expr = m; _ } ->
                  ignore (self#structure_item env item : structure_item);
                  self#opened ~top ~include_:false env (self#module_of env m)
              | Pstr_include { pincl_mod = m; _ } ->
                  ignore (self#structure_item env item : structure_item);
                  self#opened ~top ~include_:true env (self#module_of env m)
              | _ ->
                  ignore (self#structure_item env item : structure_item);
                  env
            in
            self#item_scope ~top next item)
      in
      if top then self#finished final;
      depth <- depth - 1;
      items

    method! expression env e =
      match e.pexp_desc with
      | Pexp_ident ident ->
          self#ident env ident;
          super#expression env e
      | Pexp_let (rec_flag, bindings, body) ->
          ignore (self#expression (self#bindings env rec_flag bindings) body : expression);
          e
      | Pexp_function (params, constraint_, body) ->
          let env =
            List.fold params ~init:env ~f:(fun env param ->
                match param.pparam_desc with
                | Pparam_val (label, default, pattern) ->
                    Option.iter default ~f:(fun d -> ignore (self#expression env d : expression));
                    ignore (self#pattern env pattern : pattern);
                    self#bind_parameter env label pattern
                | Pparam_newtype _ -> env)
          in
          Option.iter constraint_ ~f:(fun c ->
              ignore (self#type_constraint env c : type_constraint));
          (match body with
          | Pfunction_body b -> ignore (self#expression env b : expression)
          | Pfunction_cases (cases, _, _) ->
              List.iter cases ~f:(fun c -> ignore (self#case env c : case)));
          e
      | Pexp_match (scrutinee, cases) | Pexp_try (scrutinee, cases) ->
          ignore (self#expression env scrutinee : expression);
          List.iter cases ~f:(fun c -> ignore (self#case env c : case));
          e
      | Pexp_for (pattern, low, high, _, body) ->
          ignore (self#expression env low : expression);
          ignore (self#expression env high : expression);
          ignore (self#expression (self#bind_patterns env [ pattern ]) body : expression);
          e
      | Pexp_letop { let_; ands; body } ->
          let operands = let_ :: ands in
          List.iter operands ~f:(fun b ->
              self#ident env { txt = Lident b.pbop_op.txt; loc = b.pbop_op.loc };
              ignore (self#expression env b.pbop_exp : expression);
              ignore (self#pattern env b.pbop_pat : pattern));
          let inner = self#bind_patterns env (List.map operands ~f:(fun b -> b.pbop_pat)) in
          ignore (self#expression inner body : expression);
          e
      | Pexp_open ({ popen_expr; _ }, body) ->
          ignore (self#module_expr env popen_expr : module_expr);
          let inner = self#opened ~top:false ~include_:false env (self#module_of env popen_expr) in
          ignore (self#expression inner body : expression);
          e
      | Pexp_letmodule ({ txt = Some name; _ }, module_expr, body) ->
          ignore (self#module_expr env module_expr : module_expr);
          ignore (self#expression (self#bind_module env name module_expr) body : expression);
          e
      | _ -> super#expression env e

    method! pattern_desc env desc =
      match desc with
      | Ppat_open (lid, inner) ->
          ignore (self#longident_loc env lid : longident_loc);
          let inner_env =
            self#opened ~top:false ~include_:false env (self#module_path env lid.txt)
          in
          ignore (self#pattern inner_env inner : pattern);
          desc
      | _ -> super#pattern_desc env desc

    method! core_type_desc env desc =
      match desc with
      | Ptyp_open (lid, inner) ->
          ignore (self#longident_loc env lid : longident_loc);
          let inner_env =
            self#opened ~top:false ~include_:false env (self#module_path env lid.txt)
          in
          ignore (self#core_type inner_env inner : core_type);
          desc
      | _ -> super#core_type_desc env desc

    (* A functor's parameter shadows whatever its name denoted, in the functor's body. *)
    method! module_expr env me =
      match me.pmod_desc with
      | Pmod_functor (Named ({ txt = Some name; _ }, parameter_type), body) ->
          ignore (self#module_type env parameter_type : module_type);
          ignore (self#module_expr (self#forget env [ name ]) body : module_expr);
          me
      | _ -> super#module_expr env me

    method! module_type_desc env desc =
      match desc with
      | Pmty_functor (Named ({ txt = Some name; _ }, parameter_type), body) ->
          ignore (self#module_type env parameter_type : module_type);
          ignore (self#module_type (self#forget env [ name ]) body : module_type);
          desc
      | _ -> super#module_type_desc env desc

    (* Module-level bindings in a signature scope over subsequent items of that signature alone;
       [Psig_include] (which carries a module type, not a module path) and value declarations are
       not modelled. *)
    method! signature env items =
      let bind_path env name path =
        match self#module_path env path with
        | Some denotes -> { env with modules = Map.set env.modules ~key:name ~data:denotes }
        | None -> self#forget env [ name ]
      in
      ignore
        (List.fold items ~init:env ~f:(fun env item ->
             match item.psig_desc with
             | Psig_open { popen_expr = { txt = path; _ }; _ } ->
                 ignore (self#signature_item env item : signature_item);
                 self#opened ~top:false ~include_:false env (self#module_path env path)
             | Psig_module { pmd_name = { txt = Some name; _ }; pmd_type; _ } -> (
                 ignore (self#signature_item env item : signature_item);
                 match pmd_type.pmty_desc with
                 | Pmty_alias { txt; _ } -> bind_path env name txt
                 | _ -> self#forget env [ name ])
             | Psig_modsubst { pms_name = { txt = name; _ }; pms_manifest = { txt; _ }; _ } ->
                 ignore (self#signature_item env item : signature_item);
                 bind_path env name txt
             | Psig_recmodule declarations ->
                 let env =
                   self#forget env (List.filter_map declarations ~f:(fun d -> d.pmd_name.txt))
                 in
                 ignore (self#signature_item env item : signature_item);
                 env
             | _ ->
                 ignore (self#signature_item env item : signature_item);
                 env)
          : ('v, 'm) env);
      items

    method! class_type_desc env desc =
      match desc with
      | Pcty_open (od, body) ->
          ignore (self#open_description env od : open_description);
          let inner =
            self#opened ~top:false ~include_:false env (self#module_path env od.popen_expr.txt)
          in
          ignore (self#class_type inner body : class_type);
          desc
      | _ -> super#class_type_desc env desc

    method! class_expr env ce =
      match ce.pcl_desc with
      | Pcl_fun (_, default, pattern, body) ->
          Option.iter default ~f:(fun d -> ignore (self#expression env d : expression));
          ignore (self#pattern env pattern : pattern);
          ignore (self#class_expr (self#bind_patterns env [ pattern ]) body : class_expr);
          ce
      | Pcl_let (rec_flag, bindings, body) ->
          ignore (self#class_expr (self#bindings env rec_flag bindings) body : class_expr);
          ce
      | Pcl_open (({ popen_expr = { txt = path; _ }; _ } as od), body) ->
          ignore (self#open_description env od : open_description);
          let inner = self#opened ~top:false ~include_:false env (self#module_path env path) in
          ignore (self#class_expr inner body : class_expr);
          ce
      | _ -> super#class_expr env ce

    (* In OCaml, [val] initializers and [inherit] expressions are evaluated in the outer scope
       before [self] or instance variables enter scope, and each [val] or [inherit ... as alias]
       enters scope only for methods and class initializers that follow it. Inherited instance
       variables from parent classes are not modelled. *)
    method! class_structure env cs =
      ignore (self#pattern env cs.pcstr_self : pattern);
      let body_env = self#bind_patterns env [ cs.pcstr_self ] in
      ignore
        (List.fold cs.pcstr_fields ~init:body_env ~f:(fun body_env field ->
             match field.pcf_desc with
             | Pcf_val ({ txt; _ }, _, _) ->
                 ignore (self#class_field env field : class_field);
                 bind_values body_env [ txt ] self#local
             | Pcf_inherit (_, _, alias) ->
                 ignore (self#class_field env field : class_field);
                 Option.fold alias ~init:body_env ~f:(fun body_env { txt; _ } ->
                     bind_values body_env [ txt ] self#local)
             | _ ->
                 ignore (self#class_field body_env field : class_field);
                 body_env)
          : ('v, 'm) env);
      cs
  end

type functor_module = Path of string list | Instance | Shadowed

(** Qualified value references through a lexically bound application of [functor_path]. Each result
    carries the member's name and the byte range of its enclosing top-level item, in item order. The
    original syntax keeps functor parameters in scope. Opens, re-exports and unpacked modules are
    opaque. *)
let functor_value_sites content ~functor_path ~members =
  let found = ref [] in
  let found_in_item = ref [] in
  let reader =
    object (self)
      inherit [unit, functor_module] scoped as super
      method local = ()
      method! shadowed = Some Shadowed

      method module_path env path =
        match Longident.flatten_exn path with
        | head :: tail -> (
            match Map.find env.modules head with
            | None -> Some (Path (head :: tail))
            | Some (Path prefix) -> Some (Path (prefix @ tail))
            | Some Instance when List.is_empty tail -> Some Instance
            | Some (Instance | Shadowed) -> Some Shadowed)
        | [] | (exception Invalid_argument _) -> None

      method! module_of env expr =
        match expr.pmod_desc with
        | Pmod_apply (fn, _) -> (
            match self#module_of env fn with
            | Some (Path path) when List.equal String.equal path functor_path -> Some Instance
            | _ -> self#shadowed)
        | _ -> super#module_of env expr

      method! ident env ident =
        match ident.txt with
        | Ldot (qualifier, member) when List.mem members member ~equal:String.equal -> (
            match self#module_path env qualifier with
            | Some Instance -> found_in_item := member :: !found_in_item
            | _ -> ())
        | _ -> ()

      method! item_scope ~top env item =
        if top then (
          let loc = item.pstr_loc in
          let range = (loc.loc_start.pos_cnum, loc.loc_end.pos_cnum) in
          List.iter !found_in_item ~f:(fun member -> found := (member, range) :: !found);
          found_in_item := []);
        env
    end
  in
  let env = { frames = []; modules = Map.empty (module String) } in
  ignore (reader#structure env (Ocaml_source.parse content) : structure);
  List.rev !found
