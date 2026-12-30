open Base
open Ppxlib
open Ppx_shared

(* Whether a pattern in [body] binds [name]. *)
let rebinds name body =
  let found = ref false in
  let visitor =
    object
      inherit Ast_traverse.iter as super

      method! pattern p =
        (match p.ppat_desc with
        | (Ppat_var { txt; _ } | Ppat_alias (_, { txt; _ })) when String.equal txt name ->
            found := true
        | _ -> ());
        super#pattern p
    end
  in
  visitor#expression body;
  !found

(* Where a name that is bound too late for the inline declarations was written: as a parameter of
   the function directly under [%op] when it has no [()], or of a function below -- after the [()],
   or nested; or by a binder of the body below the lift point, named by the construct ([let], a
   [match] or [function] case, a [for] loop; gh-ocannl-2058). [Before_unit] is the one that is not
   too late: a parameter before the [()], in scope where the declarations are created. It is listed
   because it shadows the DSL's [O], which is opened around the function. *)
type late_kind = Before_unit | No_unit | Under_function | Body_binder of string

let params_idents params =
  List.concat_map params ~f:(fun param ->
      match param.pparam_desc with
      | Pparam_val (_, _, pat) -> Set.to_list (collect_pat_idents pat)
      | Pparam_newtype _ -> [])

(* Visits an expression with [bound], the names that its own binders put in scope. *)
class scoped_iter =
  let bind_pattern bound pat = Set.union bound (collect_pat_idents pat) in
  object (self)
    inherit Ast_traverse.iter as super
    val bound = Set.empty (module String)

    method private visit_bindings bound rec_flag bindings =
      let body_bound =
        List.fold bindings ~init:bound ~f:(fun bound vb -> bind_pattern bound vb.pvb_pat)
      in
      let rhs_bound = match rec_flag with Recursive -> body_bound | Nonrecursive -> bound in
      let rhs_scope = {<bound = rhs_bound>} in
      List.iter bindings ~f:rhs_scope#value_binding;
      body_bound

    method! expression_desc desc =
      match desc with
      | Pexp_let (rec_flag, bindings, body) ->
          let bound = self#visit_bindings bound rec_flag bindings in
          {<bound>}#expression body
      | Pexp_function (params, constraint_, body) ->
          let bound =
            List.fold params ~init:bound ~f:(fun bound param ->
                {<bound>}#function_param param;
                match param.pparam_desc with
                | Pparam_val (_, _, pat) -> bind_pattern bound pat
                | Pparam_newtype _ -> bound)
          in
          let body_scope = {<bound>} in
          Option.iter constraint_ ~f:body_scope#type_constraint;
          body_scope#function_body body
      | Pexp_for (pat, lo, hi, _, body) ->
          self#pattern pat;
          self#expression lo;
          self#expression hi;
          {<bound = bind_pattern bound pat>}#expression body
      | _ ->
          (* An open can import names that are unknown to the PPX. Only syntactic value binders
             establish a scope here. A local module name binds in its own namespace. *)
          super#expression_desc desc

    method! case { pc_lhs; pc_guard; pc_rhs } =
      self#pattern pc_lhs;
      let scope = {<bound = bind_pattern bound pc_lhs>} in
      Option.iter pc_guard ~f:scope#expression;
      scope#expression pc_rhs

    method! letop { let_; ands; body } =
      let bindings = let_ :: ands in
      List.iter bindings ~f:self#binding_op;
      let bound =
        List.fold bindings ~init:bound ~f:(fun bound binding -> bind_pattern bound binding.pbop_pat)
      in
      {<bound>}#expression body

    method! class_expr_desc =
      function
      | Pcl_fun (_, default, pat, body) ->
          Option.iter default ~f:self#expression;
          self#pattern pat;
          {<bound = bind_pattern bound pat>}#class_expr body
      | Pcl_let (rec_flag, bindings, body) ->
          let bound = self#visit_bindings bound rec_flag bindings in
          {<bound>}#class_expr body
      | desc -> super#class_expr_desc desc

    method! class_structure { pcstr_self; pcstr_fields } =
      self#pattern pcstr_self;
      (* Methods and initializer clauses see self, preceding instance variables and explicit
         ancestor aliases. Inherited variables depend on the parent class. *)
      ignore
        (List.fold pcstr_fields ~init:(bind_pattern bound pcstr_self) ~f:(fun object_bound field ->
             match field.pcf_desc with
             | Pcf_method _ | Pcf_initializer _ ->
                 {<bound = object_bound>}#class_field field;
                 object_bound
             | Pcf_val ({ txt = name; _ }, _, _) | Pcf_inherit (_, _, Some { txt = name; _ }) ->
                 self#class_field field;
                 Set.add object_bound name
             | _ ->
                 self#class_field field;
                 object_bound))

    method! module_expr_desc =
      function
      | Pmod_structure items ->
          ignore
            (List.fold items ~init:bound ~f:(fun bound item ->
                 match item.pstr_desc with
                 | Pstr_value (rec_flag, bindings) -> self#visit_bindings bound rec_flag bindings
                 | Pstr_primitive decl ->
                     {<bound>}#structure_item item;
                     Set.add bound decl.pval_name.txt
                 | _ ->
                     {<bound>}#structure_item item;
                     bound))
      | desc -> super#module_expr_desc desc
  end

(* A parameter that takes the name [n], in an error's example. *)
let parameter n = if is_operator n then Printf.sprintf "~f:( %s )" n else "~" ^ n

(* The error for an initializer [source] that applies [n], where the definition binds [n] in [late]:
   prefixing it with the DSL would ignore that binding without a word (gh-ocannl-3219). *)
let refuse_shadowed_head ~late ~decl ~source ~loc n =
  let unescape =
    object
      inherit Ast_traverse.map as super

      method! expression e =
        match e with [%expr [%oc [%e? e]]] -> super#expression e | _ -> super#expression e
    end
  in
  Option.map (List.Assoc.find late ~equal:String.equal n) ~f:(fun kind ->
      let binding, bind_early =
        let early = Printf.sprintf " bind it before a unit parameter -- fun %s () ... -- and" in
        match kind with
        | Before_unit -> ("the parameter " ^ n, "")
        | No_unit | Under_function -> ("the parameter " ^ n, early (parameter n))
        | Body_binder construct ->
            (Printf.sprintf "the %s that the %s binds" n construct, early (parameter n))
      in
      let source =
        (* On one line, by the margin: a break replaced afterwards could be a string literal's. *)
        let buffer = Buffer.create 64 in
        let formatter = Stdlib.Format.formatter_of_buffer buffer in
        Stdlib.Format.pp_set_geometry formatter ~max_indent:999_999 ~margin:1_000_000;
        Pprintast.expression formatter (unescape#expression source);
        Stdlib.Format.pp_print_flush formatter ();
        Buffer.contents buffer
      in
      Ast_builder.Default.pexp_extension ~loc
      @@ Location.error_extensionf ~loc
           "ppx_ocannl %%op: the initializer of { %s } applies %s, which stands for the DSL's \
            function there and not for %s. To call your own,%s escape the whole initializer: { %s \
            = [%%oc %s] }. To call the DSL's, rename your own"
           decl n binding bind_early decl source)

(* An inline declaration is lifted: bound where the enclosing [()] is applied, or without one where
   the function is defined. A field of it that names a parameter bound later than that would be
   OCaml's "Unbound value" at the parameter's use, or a silent capture of an outer value of the same
   name (gh-ocannl-1987); and so would a name bound in the body (gh-ocannl-2058). [late]: those
   names, and the [Before_unit] ones, innermost first. *)
let guard_late ~late ~decl (e : expression) =
  let found = ref None in
  let visitor =
    object
      inherit scoped_iter as super

      method! expression e =
        if Option.is_none !found then
          match e.pexp_desc with
          | Pexp_ident { txt = Lident n; loc } when not (Set.mem bound n) ->
              found :=
                Option.bind (List.Assoc.find late ~equal:String.equal n) ~f:(function
                  | Before_unit -> None
                  | kind -> Some (n, kind, loc, shadowed_head_refusal e))
          | _ -> super#expression e
    end
  in
  if not (List.is_empty late) then visitor#expression e;
  match !found with
  | None | Some (_, Before_unit, _, _) -> e
  | Some (_, _, _, Some refusal) -> refusal
  | Some (n, No_unit, loc, None) ->
      Ast_builder.Default.pexp_extension ~loc
      @@ Location.error_extensionf ~loc
           "ppx_ocannl %%op: the inline declaration { %s } is created once, when the function is \
            defined, where the parameter %s is not bound. Give the function a unit parameter with \
            %s before it -- fun %s () ... -- so that the declaration is created at each () \
            application"
           decl n n (parameter n)
  | Some (n, Under_function, loc, None) ->
      Ast_builder.Default.pexp_extension ~loc
      @@ Location.error_extensionf ~loc
           "ppx_ocannl %%op: the inline declaration { %s } is created where the enclosing () is \
            applied (without a unit parameter: when the function is defined), where the parameter \
            %s is not bound yet. Bind %s before the unit parameter: fun %s () ..."
           decl n n (parameter n)
  | Some (n, Body_binder construct, loc, None) ->
      Ast_builder.Default.pexp_extension ~loc
      @@ Location.error_extensionf ~loc
           "ppx_ocannl %%op: the inline declaration { %s } is created where the enclosing () is \
            applied (without a unit parameter: when the function is defined), outside the %s that \
            binds %s. Bind %s before the unit parameter -- fun %s () ...%s"
           decl construct n n (parameter n)
           (* The DSL's operators are opened around the definition and hide one bound outside. *)
           (if is_operator n then "" else " -- or outside %op")

(* [late] extended with the names [pat] binds, by the body's [construct]. *)
let late_binder ~late construct pat =
  List.map (Set.to_list (collect_pat_idents pat)) ~f:(fun n -> (n, Body_binder construct)) @ late
