(** {1 Tensor shape types, shape inference, projection inference.} *)

(** {2 Labels specifications and einsum notation.}

    The syntax of labels specifications and einsum specs is defined by the grammar in
    [tensor/parser.mly], whose lexer ([tensor/lexer.mll]) selects the single-character or the
    multicharacter mode. The user-facing reference, with the semantics of rows, row variables, the
    context ellipsis, affine (convolution) axes and concatenation, is the section "Syntax of the
    generalized einsum notation" of [docs/syntax_extensions.md]; [docs/shape_inference.md] covers
    how a spec turns into shape and projection constraints. *)

(** {2 User-ish API.} *)

open Base

type padding = Row.axis_padding array option [@@deriving sexp, equal]

type t = private {
  mutable batch : Row.t;
  mutable input : Row.t;
  mutable output : Row.t;
  mutable batch_padding : padding;
  mutable input_padding : padding;
  mutable output_padding : padding;
  mutable padding_elem : float option;
      (** The padding neutral element for this shape's tensors. [None] means unknown (not yet
          committed), [Some v] means margin-touching operations use neutral element [v]. A conflict
          between neutral elements is refused with [Row.Shape_error] during projection derivation
          ([update_padding_elem] in [derive_projections], and [fresh_proj_ids] against an
          already-padded buffer). *)
  mutable closed : bool; [@sexp_drop_if fun _ -> true] [@default false] [@equal.ignore]
      (** Set by a successful [finish_inference] on every shape of the steps it commits
          (gh-ocannl-1301): a closed shape's rows (modulo projection ids), paddings and
          [padding_elem] no longer change -- a write that would change them raises before writing
          anything. Not part of the shape's value: dropped from sexps, ignored by [equal]. *)
  mutable discarded_by : string option;
      [@sexp_drop_if fun _ -> true] [@default None] [@equal.ignore]
      (** Set by [Tensor.rewind_to_last_closure] on every open shape it discards, to the rewind's
          provenance: a step over a discarded shape is refused before it is registered. Not part of
          the shape's value. *)
  id : int;  (** A node that has the same shape as this shape, or [-1]. *)
  debug_name : string;
}
[@@deriving equal, sexp_of]
(** Private (gh-ocannl-1506): fields are read and matched freely, but only [Shape]'s guarded setters
    write them and only [Shape] constructs a shape, so the closed-shape guard cannot be bypassed.
    The privacy is shallow: a padding array read off a shape is still a mutable array. *)

type deduce_within_shape = Not_constrained | Input_equals_output [@@deriving compare, sexp]

val infer_equal : t -> t -> unit

val infer_equal_batch : t -> t -> unit
(** Require the same batch axes in order, leaving the input and output rows independent. *)

type delayed_var_ref = private {
  var_ref : Ir.Indexing.variable_ref;
  mutable var : [ `Row of Row.row_var | `Dim of Row.dim_var | `Not_set_yet ];
  mutable carried_row : Row.dim list option;
      (** The axes of the row the reference was bound to when its inference closed, if it was bound
          to a row that resolved (gh-ocannl-1689), outer to inner, [Sym] axes included: across the
          closure it stands in for that row. A concatenated axis of concrete components is its sum
          (gh-ocannl-1969). [None] when the binding at the closure was a dimension, or the row held
          a concatenated or affine axis over a symbolic extent. Omitted from sexps when [None]. *)
  mutable carried_marker : int;
      (** Number of leading axes in [carried_row]. Zero when no row is carried. *)
  mutable solved_basis : string option;
      (** [Some basis] carries a published dimension's tag, including [default] and the broadcast
          top. [None] is a size-only value from {!set_dim} or a row product. A later dimension
          capture checks the size without claiming a basis; once it resolves, publication records
          its actual tag. Omitted from sexps when [None]. *)
  uid : int;  (** The reference's identity for rewind tracking; ignored by [equal] and sexps. *)
  mutable discarded_by : string option;
      (** The provenance of the rewind that discarded the reference, which every setter then refuses
          (gh-ocannl-1789); ignored by [equal] and sexps. *)
}
[@@deriving equal, sexp_of]
(** Private (gh-ocannl-1573): read and matched freely, written only by [Shape] -- through guarded
    setters that refuse a reference a rewind discarded and count the write as a session mutation --
    and built only by {!get_variable_ref}. The [Ir.Indexing.variable_ref] it carries is solved only
    by [Shape] too: [Ir.Indexing.set_solved_dim] and [set_solved_sym] take the process's one
    [Ir.Indexing.shape_writer], which [Shape] claims as it initializes (gh-ocannl-1624). *)

val get_variable_ref : string -> delayed_var_ref
(** Returns a fully unset variable reference with the given label.

    A reference passed through [~capture_dims] to several operations names one dimension, in
    whichever order inference solves them (gh-ocannl-1545): within one inference (up to the next
    [finish_inference]) the operations' dimension variables are equated, as are their row variables,
    and a dimension variable with a row variable has the row's product. Across a closure the
    reference carries its solved value: a dimension's size or symbol, and a row's axes
    ([carried_row], gh-ocannl-1689) together with their product ([solved_dim], see {!set_dim}). A
    later row capture is the same row -- [[2; 3]] does not become [[6]] or [[3; 2]] -- and a later
    dimension capture has the row's product. A reference bound to a dimension when its inference
    closed carries only the number, so a row captured from it afterwards is tied by product, as it
    would be within one inference.

    That tie is not transitive (gh-ocannl-1969): row, dimension, row leaves the two rows with one
    product, not one row, on one reference as on two ([set_equal row1 dim; set_equal dim row2]).
    Only an explicit {!set_equal} of two row references identifies them.

    A row holding a symbolic extent has no numeric product: across its closure it can be captured
    again as a row, or related to a row reference by {!set_equal}, but capturing it as a dimension,
    or relating it by {!set_dim}, {!set_sym_dim}, a dimension {!set_equal} or {!set_scale}, raises
    [Row.Shape_error] naming the closure (gh-ocannl-1655). *)

val set_dim : delayed_var_ref -> int -> unit
(** Sets the dimension resp. total elements of the dim resp. row variable reference to the given
    value. This will propagate through shape inference. A numeric size makes no basis claim: a
    tagged axis of that size remains tagged. An axis left unnamed at closure takes [default].

    For row variables, this means the product of the dimensions, via the [Total_elems] constraint.
*)

val set_sym_dim : delayed_var_ref -> Ir.Indexing.static_symbol -> unit
(** Sets the dim variable reference to a symbolic extent (gh-490): during shape inference the axis
    is a rigid constant equal only to itself, and it is materialized at its declared maximum extent
    ([static_range], which is required and must be positive) for Tnode dims and projections.

    Row variables are not supported: a symbolic total-elements constraint would require symbolic
    arithmetic (raises [Row.Shape_error]). Conflicts with a prior {!set_dim}, or a different symbol
    set on the same reference, also raise [Row.Shape_error]. *)

val set_equal : delayed_var_ref -> delayed_var_ref -> unit
(** Sets the two variable references to be equal (in some sense). This will propagate through shape
    inference.

    When both references are dimension variables or both are row variables, this means they are
    precisely equal: two rows get the same axes, not only the same product, whatever either
    reference has been solved to so far (gh-ocannl-1617). When one is a dimension variable and the
    other is a row variable, this means they have the same number of total elements.

    A row reference bound by an inference that has since closed takes part in a Row-Row call with
    the row it carries ([carried_row], gh-ocannl-1689): the other row is made equal to it. Two such
    references are compared at the call, by the solver: rows of different rank, sizes or bases raise
    [Row.Shape_error] there, naming both references, and change nothing (gh-ocannl-1969). A closed
    row reference that carries no row (its row held a concatenated or affine axis over a symbolic
    extent) raises [Row.Shape_error]: relate such rows before the closure.

    An unbound reference (from {!get_variable_ref}, not yet passed to [~capture_dims]) paired with a
    row reference takes or gives a number, the row's product. Binding it to a row afterwards would
    leave the two rows tied by product alone, so that binding raises [Row.Shape_error]
    (gh-ocannl-1655): bind it first to have the rows equal. Binding it to a dimension stands. *)

val set_scale : factor:int -> delayed_var_ref -> delayed_var_ref -> unit
(** Asserts a multiplicative relation between two dimension variable references: the first ref
    equals [factor] times the second. Mirrors {!set_equal} in spirit but expresses non-convolutional
    scaling -- the motivating use case is hourglass-style networks where one dimension is a constant
    multiple of another (e.g. an MLP hidden width that is twice the input width).

    Concretely, if the first ref ends up bound to dimension [d_large] and the second to [d_small],
    this asserts [d_large = factor * d_small].

    Restrictions:
    - Both refs must be (or resolve to) dimension variables. Row-variable and mixed dim/row variants
      are not currently supported and raise [Row.Shape_error] regardless of which side is solved (no
      silent routing through {!set_dim}'s row total-elements path).
    - [factor] must be a positive integer ([>= 1]). [factor = 1] is accepted and behaves exactly
      like {!set_equal}; callers should prefer {!set_equal} in that case for clarity.
    - Convolutional scaling (kernel/dilation/padding) is expressed via einsum convolution notation,
      not via this function.
    - As with {!set_equal}, calling on two fresh refs from {!get_variable_ref} (both still
      [`Not_set_yet]) raises [Row.Shape_error]; use {!set_dim} on one side first, or capture both
      refs through einsum notation (e.g. [+*]) so that shape propagation can bind them to dimension
      variables before this call.

    On a both-solved mismatch, on a one-solved-larger case where the solved dimension is not
    divisible by [factor], on insufficient information (both refs are [`Not_set_yet]), or when
    either ref resolves to a row variable, this raises [Row.Shape_error]. *)

type parsed_einsum
(** Opaque lazily-parsed and arity-classified representation of an einsum specification on
    {!type-einsum_spec}. *)

type einsum_spec = private {
  exec : string;
  source : string option;
  parsed : parsed_einsum Lazy.t; [@sexp_drop_if fun _ -> true] [@equal.ignore]
      (** Lazily parsed and arity-classified slots of [exec], forced by {!propagate_shapes}'s
          preflight (or by {!product_space_shape} when forced inside an operation's assignments) so
          each spec is parsed and classified once while construction neither raises nor taints.
          Omitted from sexps and ignored by [equal]. *)
}
[@@deriving equal, sexp_of]
(** The spec of an einsum-family operation (gh-ocannl-2163). [exec] is the spec Shape parses, infers
    and projects with. [source] is the spec as the user wrote it, when that differs from [exec]: the
    [%op]/[%cd] translators supply it for a spec that reads runtime values (a stride or dilation
    identifier, a [+] window reading [use_padding]), whose [exec] they build at run time. A spec
    reading no runtime value reaches Shape as written, so its [source] is [None]. Messages quote
    [source] when present, else [exec]; nothing parses [source]. *)

val einsum_spec : ?source:string -> string -> einsum_spec
(** [einsum_spec ?source exec]; a [source] equal to [exec] is dropped. *)

type compose_type =
  | Pointwise_bin
      (** Marker-directed broadcasting as in [s1 + s2]. By default batch axes align from the left
          and input and output axes from the right. *)
  | Compose
      (** Compose the outputs of the second shape with the inputs of the first shape, i.e. the shape
          of [fun x -> s1(s2(x))], or [s1 * s2] where [*] is the inner product (e.g. matrix
          multiply). *)
  | Einsum of einsum_spec * delayed_var_ref list
      (** The binary "einsum" syntax: RHS1;RHS2=>LHS, where RHSi, LHS are labels specifications.
          OCANNL's extended einsum notation supports both axis variables and row variables. The
          spec's labels are pseudo-labels local to the notation, to line up the axes and row
          variables.

          Unlike [Pointwise_bin] and [Compose], einsum operations use equations only (not
          inequalities), so they do NOT permit broadcasting. This makes einsum more restrictive but
          also more precise for operations where exact shape matching is required.

          The {!delayed_var_ref}s capture the dimension or row variables of the spec labels equal to
          their [var_ref.ref_label]; see {!get_variable_ref} for what a capture binds.

          Note: The "right-hand-side" is on the left! I.e. the syntax is "rhs=>lhs",
          "rhs1;rhs2=>lhs". *)
  | Defined_by_cd_logic
      (** A placeholder for operations where the shape logic is defined by the %cd extension. *)
[@@deriving sexp_of, equal]

type transpose_type =
  | Transpose  (** Swaps inputs and outputs of a shape, preserves batch axes. *)
  | Pointwise_un  (** Preserves the shape. *)
  | Permute of einsum_spec * delayed_var_ref list
      (** The unary "einsum" syntax: RHS1=>LHS.

          Unlike [Pointwise_un], permute operations use equations only (not inequalities), so they
          do NOT permit broadcasting. This makes permute more restrictive but also more precise for
          operations where exact shape matching is required.

          The {!delayed_var_ref}s capture the dimension or row variables of the spec labels equal to
          their [var_ref.ref_label]; see {!get_variable_ref} for what a capture binds. *)
  | Batch_slice of Ir.Indexing.static_symbol  (** Removes the leftmost batch axis. *)
  | Uint4x32_to_prec
      (** Converts precision in a bit-effient way, with a corresponding conversion in total number
          of elements: the packing factor, the number of output values per 128-bit block
          ([16 / prec_in_bytes], e.g. four single or eight half values), is computed from the result
          node's storage precision, read from the step's {!field-result_prec}. Currently, assumes
          the incoming tensor (RHS) has just a single axis to not force unnecessary minimum sizes on
          output axes. *)
  | Defined_by_cd_logic
      (** A placeholder for operations where the shape logic is defined by the %cd extension. *)
[@@deriving equal, sexp_of]

type ternary_type =
  | Pointwise_tern  (** As in the operation [Where]. *)
  | Compose_accumulate  (** As in the operation [FMA]. *)
  | Defined_by_cd_logic
      (** A placeholder for operations where the shape logic is defined by the %cd extension. *)
  | Einsum_tern of einsum_spec * delayed_var_ref list
      (** Ternary einsum contraction. The spec string has three RHS slots separated by [;] and one
          LHS slot after [=>]. Axis labels absent from the LHS become reduction axes. E.g.
          ["ij;jk;km=>im"] for a chain contraction (note: O(N⁴) — prefer binary chains for chain
          contractions; ["p;a;b=>out"] for select-before-reduce with [where]. *)
[@@deriving equal, sexp_of]

(** Terminal fetches accepted by {!Tensor.term}. Excludes {!Ir.Assignments.Slice}, whose only
    frontend producer is {!Operation.slice} ([\@|]), which records {!Ir.Tnode.set_slice_of} and
    relates shapes through {!Batch_slice}. *)
type terminal_fetch_op =
  | Constant of float
  | Constant_bits of int64
  | Constant_fill of float array
  | Range_over_offsets
  | Embed_symbol of Ir.Indexing.static_symbol
  | Embed_self_id
  | Embed_dim of Ir.Indexing.variable_ref
[@@deriving equal, sexp_of]

(** Extracts any available shape information from the initialization or fetch. *)
type terminal_type = Data of Ir.Assignments.init_data | Fetch of terminal_fetch_op
[@@deriving equal, sexp_of]

val make :
  ?batch_alignment:[ `Prefix | `Suffix ] ->
  ?batch_dims:int list ->
  ?input_dims:int list ->
  ?output_dims:int list ->
  ?batch_axes:(string * int) list ->
  ?input_axes:(string * int) list ->
  ?output_axes:(string * int) list ->
  ?deduced:deduce_within_shape ->
  debug_name:string ->
  id:int ->
  unit ->
  t
(** Creates a shape. Declared batch axes align from the left by default. [~batch_alignment:`Suffix]
    anchors them at the right, for example on a causal mask. Input and output axes align from the
    right. [id] should be the id the associated tensor (if any). At most one of the pairs
    [batch_dims], [batch_axes] etc. should be given: if none, the corresponding row will be
    inferred. [batch_axes] etc. provide bases (semantic annotations) for the dimensions of the
    corresponding axes. Note that these are dimension bases and not axis labels: they need not be
    unique for a row, are inferred when provided, and must match whenever the axis sizes must match.
*)

val to_string_hum : ?style:Row.print_style -> t -> string

val unsafe_reinitialize : unit -> unit
[@@alert
  session_boundary
    "an uncounted write to the inference session: only a commit, a reset, a rewind or a scoped \
     restore makes one, waiving this alert where it is defined"]
(** Bring global state to its initialization values. This invalidates any unfinished inference. *)

(** {2 Internal-ish API.} *)

val refuse_unsolved : where:string -> Row.constraint_ list -> unit
(** Validate the residual constraints of a fully staged solve, as the inference finalizers do.
    Raises [Row.Shape_error] if any remain, with [where] identifying the finalizer. *)

val set_terminal : ?implicit_input:bool -> ?param_name:string -> is_param:bool -> t -> unit
(** Mark the shape as terminal, so that its rows can be closed to Greatest Lower Bounds (GLBs). This
    function is only intended for parameters shapes, which would otherwise not be terminal because
    of the initialization expressions of the parameters. [implicit_input] marks an omitted input row
    in the parameter declaration, which may close empty independently of its initializer.
    [param_name] supplies the declared name for diagnostics and defaults to the shape's debug name.
    [is_param] controls the solver's parameter-specific closure and provenance. *)

val set_resolve_at_use : t -> unit
(** Mark the shape's rows as resolved by their use sites (gh-ocannl-544): at the final solver stages
    their row variables may close to the GLB of the use sites' rows, where operation results close
    to an empty remainder by default. Used by [Tensor.param] for parameter-initialization cones and
    by the [stretch] operation; terminal shapes (leaves, parameters) are marked automatically. *)

(** How to propagate shape updates and do the last update of [Tensor.t.shape] when finalizing the
    tensor. Axes are broadcast-expanded on a bottom-up update to fit the incoming shape. *)
type logic =
  | Broadcast of compose_type * t * t
      (** Matches the shapes for a binary operation.

          For [Broadcast (Einsum (spec, _), s1, s2)], the axes of [s1] and [s2] must match according
          to the lineup of the spec's two operand slots, and the resulting shape inherits them
          according to the lineup of its result slot. *)
  | Transpose of transpose_type * t
      (** Permutes the axes of a shape. One case of [Transpose] is to swap inputs with outputs of
          [s1], hence the name. *)
  | Broadcast_tern of ternary_type * t * t * t  (** Matches the shapes for a ternary operation. *)
  | Terminal of { is_param : bool; logic : terminal_type }
      (** Extracts any available shape information from the initialization. The [is_param] field
          indicates if this is a parameter tensor that requires gradients. *)
  | Block of { spec : einsum_spec; delayed_vars : delayed_var_ref list; rhses : t list }
      (** Block tensor / concatenation operation. Takes an n-ary einsum specification where
          concatenated axes use the [a^b^c] syntax, e.g., ["x;y;z => x^y^z"]. *)
[@@deriving equal, sexp_of]

type update_id [@@deriving equal, compare, hash, sexp]

val logic_to_spec : logic -> string
(** Converts a shape logic to its string specification for debugging/display purposes: for an
    einsum-family logic, its spec text ([source] when present, else [exec]). *)

type parsed_einsum_step
(** Opaque arity-checked parsed specification for an einsum-family update step, cached lazily on
    {!type-update_step}. *)

type update_step = private {
  shape : t;
  logic : logic;
  id : update_id;
  mutable unsafe_projections : Ir.Indexing.projections option;
  neutral_elem : float option;
      (** The neutral element of the operation's accumulation, fixed at creation: [Some v] when all
          assignment ops in the update step use the same neutral element [v], [None] when different
          operations have different neutral elements or when there are no accumulator operations.
          [derive_projections] reads it for the clamped-window decision (gh-504) and to commit the
          margins' neutral ([padding_elem]), so a step is only created once its operation's
          assignments are known -- see [Tensor.op]. *)
  result_prec : Ir.Ops.prec Lazy.t option;
      (** The storage precision of the node the step writes, where the caller has that node (every
          [Tensor] step does): {!constructor-Uint4x32_to_prec}'s packing factor reads it, so
          {!make_update_step} refuses a step of that logic made with [None], before anything is
          registered. Lazy, as the node's precision may settle after the step is made; left out of
          sexps. *)
  parsed_einsum : parsed_einsum_step option Lazy.t;
      (** Arity-checked parsed spec for an einsum-family step ([None] for other logics), forced by
          {!propagate_shapes}'s preflight so every preflight and reader below it consumes one
          arity-typed value; left out of sexps. *)
  mutable discarded_by : string option;
      (** The provenance of the rewind that discarded the step, which {!get_projections} then
          refuses (gh-ocannl-1789); left out of sexps. *)
}
[@@deriving sexp_of]
(** Data required for a shape inference update step. {!propagate_shapes} generates the step's
    constraints as the tensor is constructed and solves them eagerly (the first solver stage). The
    constraints stay active until the closure: [finish_inference], forced when dimensions or
    projections are first needed, re-solves the active constraints through the later stages (which
    ones: the [finish_inference] entry of docs/shape_inference.md), applies the final solution to
    every active step and derives the steps' projections.

    Private (gh-ocannl-1573): read and matched freely; built only by {!make_update_step}, and only
    [Shape]'s projection derivation publishes [unsafe_projections], once. *)

val make_update_step :
  shape:t ->
  logic:logic ->
  neutral_elem:float option ->
  result_prec:Ir.Ops.prec Lazy.t option ->
  update_step
(** A fresh update step with a new id and no projections yet. It is not registered, and
    {!get_projections} refuses it, until {!propagate_shapes} runs on it. Raises [Invalid_argument]
    for a [Transpose (Uint4x32_to_prec, _)] logic without [result_prec]: refused here, the step
    never reaches a solver it could mutate. *)

val to_dims : t -> int array
(** Uses the matrix convention of putting the input axes last. *)

val product_space_shape : shape:t -> logic:logic -> t
(** The product-space proxy shape of an einsum-family operation (gh-512): the result's axes followed
    by the reduced-over (contracted) axes, in the product-space order of the derived projections.
    The proxy shares the operation's shape-inference solution (its constraints are emitted on
    construction), so [infer_equal]-ing a [%cd] [*_pspace] intermediate against it gives the
    intermediate the dimensions of the operation's full product space (e.g. the (output x kernel)
    pair space of a windowed reduction). Must be called before the operation's inference completes.
    Raises [Row.Shape_error] when the product space is not expressible as a shape: a non-einsum
    operation, more than one reduced-over row variable, or a reduced-over row variable combined with
    an open result input row. *)

val to_padding : t -> (Ir.Ops.axis_padding array * float) option
(** Returns the padding of the shape and its committed neutral element, if any. Raises
    [Row.Shape_error] if the shape has committed padding but no neutral element (an internal
    invariant violation; conflicting neutral elements are refused during projection derivation).
    Uses the matrix convention of putting the input axes last. *)

val with_construction_window : (unit -> 'a) -> 'a
(** Runs [f] with the construction-in-progress depth raised. While it is positive, every entry point
    that finalizes inference ([to_dims], [to_padding], [get_projections]) raises [Row.Shape_error]
    at the finalizer, before anything is committed: [Tensor.op] runs its [op_asn] under it, since
    the operation has not registered its constraints yet and a finalization there would close its
    operands without them (gh-ocannl-830). *)

val propagate_shapes : update_step -> unit
(** Registers the step and solves its constraints eagerly. Refused while the session is tainted; a
    failure after registering taints it. *)

(** {3 Session consistency (gh-ocannl-1301)}

    [finish_inference] is the session's only commit point: it marks every shape of the steps it
    commits {!field:closed}. A construction that fails after mutating the inference session (see
    [Session]) taints it; while tainted, constructions, finalization and compilation raise
    [Row.Shape_error] naming the first failure. [Tensor.rewind_to_last_closure] restores a usable
    session. *)

module For_testing : sig
  val with_closure_publication_hook : (unit -> unit) -> (unit -> 'a) -> 'a
  (** Runs the hook after a closure publishes capture solutions, before it commits. A raised
      exception leaves the closure available to rewind. *)

  val with_einsum_parse_counter : (unit -> 'a) -> 'a * int
  (** Runs [f] and returns its result together with how many times {!einsum_spec} specs were parsed
      and arity-classified into {!type-parsed_einsum} during [f]. *)
end

val check_untainted : unit -> unit
(** Raises [Row.Shape_error] when the session is tainted. *)

val finish_inference : unit -> unit
(** Finalizes open shape inference for the session: solves active constraints through the closing
    stages, applies the solution to every active step and scheme instance, derives projections,
    marks their shapes {!field-closed}, commits symbol roles, and records the closure checkpoint.
    Raises while tracing a shape scheme or inside an [op_asn] construction window, or when the
    session is tainted; a failure taints the session without marking anything closed. *)

val taint_provenance : unit -> string option
(** The first failure's provenance, when the session is tainted. *)

val exn_summary : exn -> string
(** The message of a [Row.Shape_error] or [Utils.User_error], else the printed exception. *)

val reserved_id_base : int
(** The base of the reserved range from which a window that is always rewound -- a shape-scheme
    trace, a definition check -- allocates its tensors' ids, above every session id
    (gh-ocannl-1751). [Tensor] allocates from it; {!error_to_string_hum} recognizes such ids. *)

val error_to_string_hum : string -> Row.error_trace list -> string
(** [error_to_string_hum msg trace] renders a [Row.Shape_error (msg, trace)] for a person
    (gh-ocannl-1799): the message, then one indented line per finding -- the conflicting sizes or
    rows (or the one axis or row the message is about), the shapes involved, the failed constraint
    (with [⊑] for "refines", as in [Tensor.Scheme.to_string]), and the tensors it relates with their
    axis kinds and the operation that related them. Variables are named by first appearance (['a],
    ..['b].., followed by [:<name>] for a named dimension variable), and a tensor of a trace or a
    check, whose id comes from the reserved range, by first appearance too ([n'1], [#'1]), so the
    text depends on neither the session's id counters nor the reserved ones; a session tensor keeps
    its id. A name -- a shape's, a constraint origin's names and operation, or a span the message
    quotes in double quotes (a parameter name, an einsum spec) -- is kept as written but for the
    generated names of trace or check tensors in it, so a declared name such as ["block.$12"] is not
    read as a variable. This is what [Printexc.to_string] -- and so the toplevel -- prints for a
    [Row.Shape_error] (prefixed ["Shape_error: "]), and what its sexp converter ([Exn.to_string])
    carries, one atom per line; the setting [shape_error_full_sexp=true] restores the full
    constraint sexp to both. *)

val with_taint_on_failure : describe:(exn -> string) -> (unit -> 'a) -> 'a
(** Runs [f]; if it raises after the session was mutated, taints the session with [describe exn],
    then re-raises with the original backtrace. *)

val set_on_closure : (unit -> unit) -> unit
(** Installs the hook called at the end of every successful closure ([Tensor] records its checkpoint
    there). *)

val check_can_rewind : ?what:string -> unit -> unit
(** Raises when called within a construction window; [what] names the caller in the message. *)

val can_checkpoint : unit -> bool
(** Whether an explicit checkpoint can be taken now: outside a construction window and untainted. *)

exception Untraceable_scheme of string
(** A shape-scheme trace refused by design (gh-ocannl-1751): the function is valid, but a scheme
    cannot carry what it does -- a precision-dependent total-elements constraint (random number
    generation), [set_dim], [set_sym_dim], [set_equal] or [set_scale] on a capture reference made
    outside the trace (gh-ocannl-1791; binding one is an input), or forcing dims or projections
    during the trace. Raised by {!Scheme.trace}, prefixed ["tracing the shape scheme <label>: "]; a
    contradiction raises [Row.Shape_error] instead. *)

val tracing_in_progress : unit -> bool
(** Whether a shape-scheme trace is running. *)

val as_tracing : label:string -> (unit -> 'a) -> 'a
(** [as_tracing ~label f] runs [f] as part of the shape-scheme trace [label]: its update steps are
    not counted or timed as inline registrations. {!Scheme.trace} runs its function this way, and
    [Tensor.Scheme] makes a trace's tracers this way just before the trace starts. *)

type registration_counts = {
  checked_applications : int;
  inline_registrations : int;
  instantiated_constraints : int;
  instantiated_solutions : int;
  instantiated_boundary : int;
  inline_constraints : int;
  closures : int;
  closure_constraints : int;
  rank_search_visits : int;
  dim_cycle_visits : int;
  subst_visits : int;
  row_visit_emissions : int;
}
[@@deriving sexp_of]
(** Registration statistics (gh-ocannl-1752), process-wide since the last reset: checked [%op]
    applications, and every registration outside a trace that ran [get_inequalities]. Projection
    derivation is not counted.

    The constraint counts (gh-ocannl-1752) say what each source adds to the open constraint store: a
    scheme instantiation's renamed trace constraints (C'), its renamed solution equations (E'), and
    its boundary and anchor equations -- checked instantiations included, though their window is
    rewound -- and every registration's own inequalities outside a trace. [closure_constraints] sums
    the store's size at the entry of each [finish_inference] ([closures] counts them).

    [rank_search_visits] is the rank-cycle search's work counter (gh-ocannl-1802): the states it
    visited, for every rank fact recorded since the reset, inside traces too. [dim_cycle_visits] is
    the dimension-cycle search's (gh-ocannl-1891): the variables it visited. [subst_visits] is
    solution substitution's (gh-ocannl-1904): the environment entries solutions visited.
    [row_visit_emissions] is what the row solutions' visits emitted (gh-ocannl-1977). *)

type registration_times = {
  tracing_s : float;
  instantiation_s : float;
  inline_steps_s : float;
  closure_s : float;
}
[@@deriving sexp_of]
(** Where shape-registration wall time goes (gh-ocannl-1752), process-wide since the last reset, in
    seconds: tracing schemes (the body on tracers, and the rewind), instantiating them (checked
    applications and explicit instantiations), every step registered outside a trace, and
    [finish_inference]. A phase nested in another (an instantiation inside a closure built
    mid-construction, say) is charged to the inner phase alone. Construction work that is not shape
    registration (building tensors, their code) is in none of them. *)

type phase = [ `Tracing | `Instantiation | `Inline_step | `Closure ]

val timed : phase -> (unit -> 'a) -> 'a
(** Runs the function, charging its wall time, less that of nested timed phases, to the phase. *)

val registration_times : unit -> registration_times
val reset_registration_times : unit -> unit
val registration_counts : unit -> registration_counts
val reset_registration_counts : unit -> unit
val note_checked_application : unit -> unit

(** {3 Checkpoints (gh-ocannl-903)}

    The shape-inference half of [Tensor.checkpoint]: use that. A checkpoint snapshots the open
    frontier -- this module's and [Row]'s module-level session state (persistent values, captured as
    pointers), and the mutable fields of the shapes and steps of the active update steps and of
    every live capture reference -- and a rewind puts them back and discards what the window
    created. *)
module Checkpoint : sig
  type t

  val label : t -> string

  val refusal : t -> string option
  (** Why the checkpoint can no longer be rewound to: a closure since it was taken, a rewind past it
      (or to the last closure, or a reset), a raising committed-state read of a shape open at the
      checkpoint, or a shape older than it outside its frontier. [None] when it can be. Checked
      before a rewind writes anything. *)

  val categories : string list
  (** The restore categories {!rewind} can be told to [omit]: negative controls only. *)

  val rewind : ?omit:string -> t -> provenance:string -> unit
  [@@alert
    session_boundary
      "an uncounted write to the inference session: only a commit, a reset, a rewind or a scoped \
       restore makes one, waiving this alert where it is defined"]
  (** Discards the window's shapes, update steps and the capture references it made and touched
      (with [provenance]); restores the frontier's objects and the module-level state; clears the
      taint. The caller checks {!refusal} first. *)

  val differences : t -> string list
  (** The components of the session that differ from the checkpoint, by name: a diagnostic. *)

  val sizes : t -> (string * int) list
  (** The open frontier's sizes at the checkpoint: a diagnostic. *)
end

val checkpoint : label:string -> id_mark:int -> Checkpoint.t
(** An explicit checkpoint; [id_mark] is the next tensor id. Refuse it while tainted or within a
    construction window first ([Tensor.checkpoint] does). *)

val closure_checkpoint : id_mark:int -> Checkpoint.t
(** The last closure's checkpoint (empty frontier), which stays valid until the next closure. *)

val discarded_registry_sizes : unit -> (string * int) list
(** The records the session holds of what rewinds discarded, by kind: a diagnostic for tests. *)

val with_memoized_draw_coefficient : (unit -> 'a) -> 'a
(** A negative control for tests (gh-ocannl-1890): while [f] runs, every packed uint4x32 conversion
    reuses the first coefficient registered, instead of a lazy over its own result node's precision.
*)

val get_projections : update_step -> Ir.Indexing.projections
(** The projections of a step registered by {!propagate_shapes}. For a step no closure has committed
    yet this triggers [finish_inference], which derives them. Raises [Row.Shape_error] for a step
    that is not registered in the current session and has no projections, before closing or writing
    anything (gh-ocannl-3010); and when the dims the projections iterate disagree with what the
    step's result or operands closed to, rather than let stale projections reach a kernel
    (gh-ocannl-1970). *)

val of_spec : ?deduced:deduce_within_shape -> debug_name:string -> id:int -> string -> t
val default_display_indices : t -> int array

val to_bases : t -> string array
(** The per-axis dimension bases (semantic annotations); the basis is total, so unannotated axes
    read back as ["default"] and the broadcast top as ["bcast_if_1"]. Uses the matrix convention of
    putting the input axes last. *)

val to_bases_bio : t -> string array * string array * string array
(** Per-kind dimension bases [(batch, input, output)], so callers can check which row a basis landed
    on rather than only that it appears somewhere in the flattened {!to_bases} list. *)

(** {2 Shape schemes (gh-ocannl-404)}

    The shape-inference half of [Tensor.Scheme]: use that. A scheme is the constraints a traced
    function registers, read off the session before the trace's rewind, with the solution equations
    of their variables; an instantiation renames the variables the trace minted (the generalized
    ones), keeps the older ones (shared parameters' and every other pre-existing tensor's: fixed),
    and relates the scheme's boundary rows to given argument and result shapes. It runs no function
    body and registers no update step: the next closure applies the solution to the boundary shapes
    and closes them, and finalizes the scheme's internal rows (renamed) as it finalizes an update
    step's rows. *)
module Scheme : sig
  type shape := t
  type t

  (** Negative controls for the tests: each disables one part of the mechanism. *)
  type sabotage =
    | No_generalization  (** Rename nothing: applications share the trace's variables. *)
    | Sever_shared
        (** Rename every variable and drop the anchors: no application stays tied to pre-existing
            shapes. *)
    | No_marks  (** Re-add none of the trace's policy marks ([instantiate] only). *)
    | No_internal_rows
        (** Register none of the scheme's internal rows with the closure ([instantiate] only). *)
    | No_end_validation  (** Skip the end-of-trace solve of the whole window ([trace] only). *)
    | No_ref_inputs
        (** Relate and bind none of the scheme's capture inputs ([instantiate] and [check]). *)
    | No_draw_holes
        (** Keep the trace's own draw coefficients, and their nodes, in the scheme ([trace] only).
        *)
    | No_draw_refusal  (** Instantiate a scheme with random draws ([instantiate] only). *)

  val label : t -> string
  val arity : t -> int
  val num_results : t -> int

  val to_string : t -> string
  (** See [Tensor.Scheme.to_string]. *)

  val trace :
    ?sabotage:sabotage ->
    ?site:string ->
    var_mark:int ->
    label:string ->
    args:shape list ->
    (unit -> shape list) ->
    t
  (** [trace ~var_mark ~label ~args f] runs [f], which returns the result shapes, and reads the
      scheme off the session. [args] are the tracers' shapes, made after [var_mark] was read with
      [Row.var_mark] (so their variables are generalized) and before this call (so their own
      constraints are not the scheme's). Must run inside a rewound window ([Tensor.with_rewind]),
      which undoes the trace. While [f] runs, [finish_inference] raises. Refuses, with
      [Untraceable_scheme] on what a scheme cannot carry: a total-elements constraint with a lazy
      coefficient of unknown provenance, a capture reference made outside the window and set or
      related in it ([set_dim] and the like), or forcing dims or projections; and [Row.Shape_error]
      on a contradiction among the window's constraints (solved at Stage1 once more at the end, so a
      trailing [set_dim] is checked too). Both are prefixed ["tracing the shape scheme <label>: "].
      When [site] is supplied, a contradiction instead names ["<label> <site>: "]; refusals keep
      their site-independent text so fallback warnings remain deduplicated by function and reason.

      A capture reference made outside the window that [f]'s operations bind ([~capture_dims]) is an
      input of the scheme (gh-ocannl-1791): during the trace it reads as unbound and unsolved, so
      the scheme does not depend on its state then, and each application relates the variable of its
      first binding in [f] to its state at that application -- an open binding, or a solution held
      across a closure -- as the body's own first binding of it would.

      A random draw in [f] (a packed uint4x32 conversion, gh-ocannl-1890) is carried with its
      coefficient -- values per 128-bit block -- as a hole. The coefficient is a lazy over the
      conversion node's own [storage_prec], which the node's consumers set top-down
      ([update_infer_prec]) as they register, and which only Stage2 and later stages force: so it
      reads its call site's precision at closure, with no step of its own. A scheme never forces it,
      since its trace, its checks and its instances solve Stage1 only; the conversion node the body
      registers at an application fills it there. The hole holds none of the trace's nodes. *)

  val instantiate :
    ?sabotage:sabotage ->
    ?site:string ->
    t ->
    application:string ->
    args:shape list ->
    results:shape list ->
    unit
  (** Adds the scheme's renamed constraints and the equalities of its boundary rows with [args] and
      [results] (and of its anchored pre-existing shapes with their current rows), solves them at
      Stage1, and registers the boundary shapes and the internal rows with the next closure. Every
      added constraint carries an origin naming the scheme and [application] (followed by [site],
      where the application is in the source, when given: gh-ocannl-2007), so a closure-time failure
      names them too. Raises [Row.Shape_error] prefixed
      ["applying the shape scheme <label> to <application>[ <site>]: "]: before anything is written,
      on an arity mismatch, a boundary or anchored shape discarded by a rewind, or a closure since
      the trace when the scheme depends on open state no anchored shape holds; after registering
      (tainting the session, as a failed construction does), on a contradiction. The scheme's
      capture inputs are related to the references' current state and bound, to the variable of
      their last binding in the trace, so their solutions are published -- after the Stage1 solve
      and at the closure -- as the body's would be. A scheme with random draws is refused before
      anything is written: the closure forces a draw's coefficient, which only the conversion node
      of the body's own application settles (raised as [Untraceable_scheme] while a trace runs). *)

  val check :
    ?sabotage:sabotage -> ?site:string -> t -> application:string -> args:shape list -> unit
  (** [instantiate] against [args] alone, relating none of the scheme's results, binding no capture
      reference (its capture inputs are only related to their current state), then puts back
      everything it wrote (the session and solver globals, the taint, the rows of the arguments and
      anchored shapes): an argument-dependent shape error raises as [instantiate]'s does, and the
      session is unchanged either way. Costs what [instantiate] does, independent of the open
      frontier. *)

  val stale : t -> bool
  (** Whether {!instantiate} would refuse the scheme for a closure since its trace (the scheme
      depends on open state no anchored shape holds): trace it again. *)
end
