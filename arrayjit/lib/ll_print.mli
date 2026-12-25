(** {1 Printing lowered code}

    Both dumps render a [Constant] through {!Utils.decimal_float_literal}: a floating literal that
    parses back to exactly the double it names, so the dump distinguishes [-0.0] from [+0.0] and a
    constant whose 17th significant digit matters from one whose does not (gh-ocannl-713). The dumps
    are the surface a constant bug is chased on, so normalizing the values away there costs a
    session before anyone suspects the view. The C-dialect spellings — [INFINITY], the hexadecimal
    literal for an f32 tie — belong to [C_syntax.c_float_literal] and are deliberately not carried
    here: a dump is not C. *)

open Ll_ir

val get_ident_within_code :
  ?no_dots:bool ->
  ?blacklist:string list ->
  ?reserved_prefixes:string list ->
  ?reserved:(string -> bool) ->
  t array ->
  Tnode.t ->
  string
(** The code-name minter for the nodes [llcs] mention. A node whose label ident is in [blacklist],
    starts with one of [reserved_prefixes], or satisfies [reserved] (a namespace given by rule, such
    as the implementation's [__x] / [_X], gh-ocannl-1338), is treated as a repeating ident: it takes
    the disambiguated [n<id>_<label>] form rather than the bare label, so it cannot equal a name the
    emitter declares. A prefix reserves a namespace whose members are minted on the fly -- the
    C-family emitters' [ocannl_vec<lanes><suffix>] typedefs, one per lane count (gh-ocannl-1102) --
    which no finite blacklist can list.

    The minter also keeps out of its own namespace whatever the caller passes (gh-ocannl-2103): a
    label spelled like a name minted from a node id ([n5_x], [n5], or [<ns>__n5...], reserved by
    {!Tnode.Ident_minter}) is a repeat, and so, under the [_grad] gradient separator, is a
    non-gradient label [x_grad] when the code holds a gradient of ident [x], so no two nodes mint
    the same identifier. *)

val to_doc_cstyle :
  ?name:string -> ?static_indices:Indexing.static_symbol list -> unit -> t -> PPrint.document
(** Supported debugging dump of lowered code in C operator spellings ({!Ops.unop_c_syntax},
    {!Ops.binop_c_syntax}, {!Ops.ternop_c_syntax}, {!Ops.vec_unop_c_syntax}) dispatched on each
    statement's settled destination precision (and on condition / dynamic-index precisions in [If],
    [Set_dynamic], and [Get_dynamic]), before scheduling and backend rendering. Emits no implicit
    type casts (those belong to backend rendering in [C_syntax] through each backend's
    [convert_precision] hook, defaulting to {!Ops.c_convert_precision}). Pure, like {!to_doc}
    (writes no [debug] field, registers no code name, calls no [Staged_compilation] callback, and
    settles no precision): a statement whose node's precision is unsettled is shown at [single]
    precision and marked [/* precision unsettled */]. Operator spellings and precision threading are
    pinned by [test/operations/ll_printer_styles.ml]. *)

val to_doc :
  ?name:string -> ?static_indices:Indexing.static_symbol list -> unit -> t -> PPrint.document
(** Adheres to the %cd syntax. Pure: printing writes no [debug] field (routine-log source lines are
    rendered at codegen time by {!store_source_printer}), registers no code name (nodes are spelled
    as {!get_ident_within_code} spells them, without its registration), calls no
    [Staged_compilation] callback, printing [/* staged compilation */] in its place, and settles no
    precision: under [output_prec_in_ll_files] an unsettled node prints [<unsettled>]. The [.ll]
    dumps {!Low_level.optimize} writes show the same text, except that there a [Staged_compilation]
    callback's output is printed; like {!to_doc}, they register no code names and force no unsettled
    precision. *)

val store_source_printer : ?reserved:(string -> bool) -> t array -> t -> string
(** [store_source_printer ?reserved programs] mints display identifiers once over [programs] and
    returns a pure printer rendering a single statement in {!to_doc}'s [%cd] syntax. Used by
    [C_syntax] for every routine-logged store without an explicit non-blank [debug] annotation, so
    pre-schedule stores and post-schedule synthesized stores share one batch-wide naming. Passing
    the batch's programs with [reserved] matching emitter-temporary names ensures a node keeps one
    identifier across all segments, including segments serialized by
    [Serial_workgroup.serialize_workgroup_barriers]. Registers no code name, forces no precision,
    calls no [Staged_compilation] callback, and writes no [debug] field. *)

module For_optimize : sig
  val dump :
    (PPrint.document -> unit) option ->
    name:string ->
    static_indices:Indexing.static_symbol list ->
    t ->
    unit
  (** Only optimizer dumps run staged callbacks, and only with a destination. *)
end
