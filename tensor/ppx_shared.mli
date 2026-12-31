(** Helpers shared by the [%op], [%cd] and [%extend_dsls] translators: AST-to-string conversions,
    the primitive and einsum operator tables, ndarray literals, and inline-binding management. *)

open Base
open Ppxlib

val collect_list : expression list -> expression -> expression list
(** The elements of list literal [e] after [List.rev acc]; a non-literal tail is an error node. *)

val ndarray_constant :
  expression ->
  expression
  * (expression * string option) list
  * (expression * string option) list
  * (expression * string option) list
(** Parses an ndarray literal into its flat values and batch, output, input [(dim, basis)] axes. *)

val substitute_identifiers_in_einsum_spec : loc:location -> string -> expression
(** An expression building an einsum or axis-labels spec, reading stride and dilation identifiers at
    run time. A spec that reads no runtime value is returned as the literal the user wrote
    (gh-ocannl-2163). A parse error or invalid coefficient identifier yields an error expression. *)

val einsum_spec_identifiers : string -> string list
(** The identifiers [substitute_identifiers_in_einsum_spec] reads as integers at run time: the
    strides and dilations that name OCaml values. Empty for a spec that does not parse. *)

val string_expr : loc:location -> string -> expression
(** The string literal expression [s] at [loc]. *)

val pat2string : pattern -> expression
(** A string literal naming a pattern: its variable, alias, constant or constructor, else [""]. *)

val collect_pat_idents : pattern -> Set.M(String).t
(** The variables a pattern binds; under an [as] alias, only the alias name is collected. *)

val collect_idents_visitor : string Hash_set.t -> Ast_traverse.iter
(** An AST iterator adding every identifier occurring in patterns (including [as] aliases and
    first-class module unpacks), longidents (all components), and module bindings to the set. *)

val fresh_in_set : string Hash_set.t -> string -> string
(** Appends ["_"] to [base] until the result is absent from [used]. *)

val string_tokens_visitor : string Hash_set.t -> Ast_traverse.iter
(** An AST iterator adding identifier-shaped tokens from string literals to the set. *)

val make_fresh_ident : expression -> string -> string
(** Builds a binder name absent from [expr] (both AST identifiers and identifier-shaped tokens in
    string literals, which {!rebuild_einsum_spec} can turn into coefficient references). *)

val expr2string_or_empty : expression -> expression
(** A string literal rendering an identifier, constant, constructor, tuple or array; else [""]. *)

val opt_pat2string_list : loc:location -> pattern option -> expression
(** The list expression holding {!pat2string} of the pattern, or [[]] for [None]. *)

val opt_expr : loc:location -> expression option -> expression
(** Lifts an optional expression into the expression [Some e] or [None]. *)

val pat2expr : pattern -> expression
(** The expression mirroring a pattern ([x as y] gives [y]); unsupported patterns give an error. *)

val is_operator : string -> bool
(** Whether an identifier is an operator: non-empty, with no ASCII letter or digit. *)

val is_assignment : string -> bool
(** Whether an identifier is [=] followed by more, excluding [==], [===], [=>], [==>] and [=>>]. *)

val binary_ops : (string, location -> expression * expression) Hashtbl.t
(** Binary primitives, by operator and by name, to their [Shape] logic and [Ir.Ops] operator. *)

val unary_ops : (string, location -> expression * expression) Hashtbl.t
(** Unary primitives, by name, to their [Shape] logic and [Ir.Ops] operator. *)

val vec_unary_ops : (string, location -> expression * expression) Hashtbl.t
(** Vector unary primitives, by name, to their [Shape] logic and [Ir.Ops] vector operator. *)

val ternary_ops : (string, location -> expression * expression) Hashtbl.t
(** Ternary primitives, by name, to their [Shape] logic and [Ir.Ops] operator. *)

val assignment_ops : (string, location -> bool * expression) Hashtbl.t
(** Assignment operators to whether the target starts at the op's neutral element, and the op. *)

val einsum_binary_ops : (string, string) Hashtbl.t
(** Binary einsum operators ([+*], [@^+], [+++]) to the name of the DSL function they apply. *)

val einsum_unary_ops : (string, string) Hashtbl.t
(** Unary einsum operators ([++], [@^^]) to the name of the DSL function they apply. *)

val is_named_spec_function : expression -> bool
(** Whether the expression names a named einsum form ([Einsum_parser.named_spec_functions],
    unqualified). *)

val named_form_spec : expression -> expression option
(** The spec of an application of a named einsum form ([Einsum_parser.named_spec_functions],
    unqualified): its first positional argument. *)

val with_spec_source : spec_str:string -> spec:expression -> expression -> expression
(** [with_spec_source ~spec_str ~spec e]: the application [e] of an einsum-family function to
    [spec], the {!substitute_identifiers_in_einsum_spec} expression for the literal [spec_str], with
    [~spec_source:spec_str] added when [spec] is built at run time, so Shape's messages quote what
    the user wrote (gh-ocannl-2163). [e] itself for a spec emitted as its literal. *)

val substitute_named_form_spec : expression -> expression
(** The application of a named einsum form with its literal spec substituted as an operator's is
    ({!substitute_identifiers_in_einsum_spec}), when the spec reads a runtime value: a stride or
    dilation identifier, or a plain [+] window reading [use_padding] (gh-ocannl-2060). Invalid
    coefficient names yield an error expression. Other specs keep their original expression. *)

val is_primitive_op : string -> bool
(** Whether a name is in {!binary_ops}, {!unary_ops} or {!ternary_ops}. *)

val let_opt : loc:location -> value_binding list -> expression -> expression
(** Binds [vbs] around [e] as nested [let]s in order; a repeated or capture-hiding name errors. *)

val bind_captures :
  loc:location -> value_binding list -> expression -> value_binding list * expression
(** Binds the dimension captures in [vbs] atop a function body; returns the rest, plus markers. *)

val collect_capture_labels :
  loc:location -> spec:string -> expression -> expression -> value_binding list * expression
(** For capture list [head :: rest]: a [Shape.get_variable_ref] binding per label, and the list.
    Refuses ["_"], any label that is not a valid OCaml value identifier, and any label absent from
    the literal source [spec], at the capture literal's location. *)

val no_vbs : 'a list
(** The empty list of collected bindings. *)

val reduce_vbss : 'a list list -> 'a list
(** Concatenates lists of collected bindings. *)

(** An einsum operator's spec as written: an identifier, or a string literal with the capture list
    [head :: rest] the literal is applied to, if any. *)
type einsum_spec =
  | Spec_ident of expression
  | Spec_literal of {
      spec_str : string;
      spec_loc : location;
      captures : (expression * expression) option;
    }

type einsum_operands = Einsum_binary of expression * expression | Einsum_unary of expression

type einsum_form = { op_ident : string; spec : einsum_spec; operands : einsum_operands }
(** An application of an operator of {!einsum_binary_ops} or {!einsum_unary_ops}. *)

val recognize_einsum : expression -> einsum_form option
(** The einsum-operator surface forms of both [%op] and [%cd]: [op e1 (spec e2)] and
    [op e1 (e2 spec)] for a binary operator, [op e1 spec] for a unary one, with the literal applied
    to a capture list where present. A literal spec counts only if it contains [>]. Recognition has
    no effects. *)

type concat_form = {
  concat_rhses : expression list;
  concat_spec : string;
  concat_spec_loc : location;
  concat_captures : (expression * expression) option;
}
(** An application of [++^] to one operand, or a tuple of them, and a literal spec. *)

val recognize_concat : expression -> concat_form option
(** The surface forms of [++^] in [%op]: [(e1, e2) ++^ spec], with the literal applied to a capture
    list where present. The spec counts only if it contains [>]. *)

val replaced_operator : expression -> string option
(** The operator that an application applies, if [%op] replaces it by the DSL's own whatever the
    name is bound to: an einsum form's, [!.], [!..], [**.], [|>] or [++^]. [%cd] replaces the same
    ones but the last two. *)

val einsum_captures : loc:location -> einsum_form -> value_binding list * expression option
(** {!collect_capture_labels} of the form's capture list, if any; call it before translating the
    operands, which keeps the captures' references in source order. *)

val einsum_application :
  loc:location ->
  dsl_name:string ->
  ?labelled:(arg_label * expression) list ->
  capture_dims:expression option ->
  einsum_form ->
  expression list ->
  expression
(** The form's function in [dsl_name]'s [O] ({!dsl_o_op}) applied to [labelled], [~capture_dims],
    the spec and the translated operands. A literal spec is substituted
    ({!substitute_identifiers_in_einsum_spec}) and carries its source ({!with_spec_source}). *)

type numeric_literal =
  | Float_literal
  | Bits_literal
  | Int_literal  (** [Bits_literal]: suffix [L] or [l]. *)

val recognize_numeric_literal :
  expression -> (numeric_literal * expression * expression option) option
(** A numeric literal, bare or annotated [(c : basis)] with the output dimension basis of its size-1
    axis: its kind, the constant, and the basis as a string expression. *)

val in_source_order :
  loc:location ->
  prefix:string ->
  expression list ->
  f:(expression list -> expression) ->
  expression
(** [f exprs'] under [let]s that run the effects of [exprs] in source order: every member but a
    variable, a constant or the last is bound to [prefix ^ "<position>"], [prefix] extended with
    underscores until no identifier or string-literal token in [exprs] or [f exprs] starts with it.
    [f] must be pure. *)

val expr_expander_with_punning :
  (?ident_label:pattern -> expression -> value_binding list * expression) ->
  loc:location ->
  path:'a ->
  expression ->
  expression
(** An expression expander from [translate]; a [let] payload's bindings are labelled by pattern. *)

val str_expander_with_punning :
  (?ident_label:pattern -> expression -> value_binding list * expression) ->
  loc:location ->
  path:'a ->
  structure_item list ->
  structure_item
(** A structure expander from [translate] over [let] bindings (labelled by pattern) and [eval]s. *)

val axes_or_dims_named :
  loc:location -> kind:string -> (expression * string option) list -> string * expression
(** One axis kind's argument: [<kind>_axes] of [(basis, dim)] if labelled, else [<kind>_dims]. *)

val ndarray_op :
  ?axis_labels:expression ->
  ?label:expression ->
  ?node_label:expression ->
  ndarray_fn:expression ->
  expression ->
  expression
(** Applies [ndarray_fn] to an ndarray literal's values, then batch/input/output axes and [()]. *)

val operators : (string, string) Hashtbl.t
(** Maps [Operation.Make_DSL.O] operator spellings to their [Operation.Make_DSL] function names. *)

val unmapped_operators : string list
(** The operators that [Operation.Make_DSL.O] binds and {!operators} does not map. *)

val ocaml_operators : string list
(** The operators of OCaml's standard library that can return an initializer. [Operation.Make_DSL.O]
    binds none of them. *)

val dsl_o_op : loc:location -> dsl_name:string -> string -> expression
(** The active DSL's [O.<op>] head with a ghost location. *)

val dsl_function_names : string list
(** The other names [Operation.Make_DSL.O] and [Operation.Make_DSL] both bind: those that are
    neither in {!operators} nor primitives of [%op]. *)

val op_primitive_names : string list
(** The primitive names [is_op_primitive] restricts [%op] to, pinned against [Operation.Make_DSL.O].
*)

val is_op_primitive : string -> bool
(** Whether [name] is a shared primitive that [Operation.Make_DSL.O] binds. *)

val bound_by_dsl_o : string -> bool
(** Whether [Operation.Make_DSL.O] binds [name]. *)

val opened_dsl_o : open_declaration -> (longident * longident) option
(** The [TDSL] or [NTDSL] whose [O] a [let open] opens, and that [O], where it is spelled so. *)

type number_embedding = {
  embedding : string;  (** [!.], [!..] or [!%]. *)
  embedding_head : expression;  (** The operator as written, bare or qualified. *)
  embedding_labelled : (arg_label * expression) list;
  embedded : expression;  (** The number: OCaml code, not a tensor expression. *)
}

val recognize_number_embedding : own:(string -> bool) -> expression -> number_embedding option
(** The surface forms of a number embedding in [%op], for [( op )] either the bare operator or one
    qualified by the [O] of a [TDSL] or [NTDSL], spelled so: [op e], and [e |> ( op )]. A bare
    operator that is [own] is the definition's, and so is a [|>]: neither makes an embedding. Not
    seen through are a type constraint on the operator, and arguments that a pipeline's operator
    already has. *)

val retarget_opened_dsl : expression -> open_declaration -> expression -> expression
(** [retarget_opened_dsl open_expr decl body] is the [let open] [open_expr] of [decl] around its
    translated [body]. Where the opened module is the [O] of a [TDSL] or [NTDSL], the heads that the
    translation generated by {!dsl_o_op} are taken from it: those of the einsum operators, block
    tensors, [**.] and [%op]'s number embeddings; and so is the head of a result that
    {!add_module_qualifier_to_applied_function} prefixed in an [`Extension]. That module is meant
    also where [body] binds its name anew. *)

val power_head : loc:location -> dsl_name:string -> expression
(** The active DSL's [O.( **. )] head, applied in base-then-exponent order. *)

val tuple_arity : expression -> int option
(** Arity of a tuple through any type constraints. *)

val qualify_primitive_application :
  target:[ `Initializer | `Extension of string ] ->
  is_primitive:(string -> bool) ->
  expression ->
  expression option
(** Qualify constrained initializer calls and tupled primitive calls before translation obscures the
    source head. Extensions leave constraints on a head or call to [O]. *)

val map_results :
  expression ->
  f:
    ([ `Arm | `Binding | `Block | `Constraint | `Dsl_open | `Escape | `Function | `Open | `Wrapped ] ->
    pattern list ->
    expression ->
    expression) ->
  expression option
(** The expression with [f] applied to each one next below it whose value is its result, given what
    leads there and the patterns that bind names on the way; [None] where it is the result itself.
    The one list of the forms that an initializer's result is followed through. *)

val mark_own_name : expression -> expression
(** Marks an applied name as the user's: the translation and
    {!add_module_qualifier_to_applied_function} leave it as written. *)

val shadowed_head_refusal : expression -> expression option
(** The error that {!mark_own_names} attached to a name. *)

val mark_own_names :
  ?refuse_shadowed:(applied:bool -> loc:location -> string -> expression option) ->
  expression ->
  expression
(** An inline initializer, or a definition of [%extend_dsls], before translation, with the names
    that it binds itself marked where they head its result, for
    {!add_module_qualifier_to_applied_function} to leave as written. Another name there gets the
    error that [refuse_shadowed] (default: none) gives for it, which replaces the name where it
    would be prefixed with the DSL; [applied] tells whether the source applies the name. Neither is
    done under an [open] of a DSL's [O] for a name that {!bound_by_dsl_o} holds of. *)

val unmark_own_names : Ast_traverse.map
(** Removes what {!mark_own_name}, {!mark_own_names} and {!add_module_qualifier_to_applied_function}
    attached: the last step of [%op]'s translation. *)

val add_module_qualifier_to_applied_function :
  target:[ `Initializer | `Extension of string ] ->
  ?is_primitive:(string -> bool) ->
  ?shadows_dsl:(string -> bool) ->
  expression ->
  expression
(** Qualifies tail applications' functions, [*] as [matmul]: by [NTDSL] in an [`Initializer], after
    translation; by the extended module in a definition of an [`Extension] ([%extend_dsls]), before
    it. There {!retarget_opened_dsl} gives the prefix of an opened DSL's [O] instead. Removes absent
    optional labels on mapped operators and heads recognized by [is_primitive] (default: none),
    preserving the full initializer signature after [%op] translation. A head that {!mark_own_names}
    marked stays as written, and so do one of the {!ocaml_operators}, a constrained call of a
    {!dsl_function_names} member that [shadows_dsl] (default: none) holds of, and in an arm of an
    initializer's [match], [function] or [try] every name that is not the DSL's, of a function or an
    operator alike. A {!power_head} application becomes the module's [pointpow], exponent first.
    Type constraints around an initializer, or along the head of its operator application, are kept
    in place and seen through; one deeper in it is read as an arm is, and an extension's leaves its
    expression to [O]. An [`Extension] does the same for a bare [**.] one, and wraps the exponent in
    [%oc], so that the [translate] run afterwards keeps it a float. *)
