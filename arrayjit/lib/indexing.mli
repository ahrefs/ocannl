(** Symbols and projections used to lower tensor indexing. *)

open Base

type symbol = Symbol of int [@@deriving compare, equal, sexp, hash, variants]

module Symbol : sig
  type t = symbol

  val compare : t -> t -> int
  val equal : t -> t -> bool
  val t_of_sexp : Sexp.t -> t
  val sexp_of_t : t -> Sexp.t
  val hash_fold_t : Ppx_hash_lib.Std.Hash.state -> t -> Ppx_hash_lib.Std.Hash.state
  val hash : t -> Ppx_hash_lib.Std.Hash.hash_value

  include Comparator.S with type t := t
end

val get_symbol : unit -> symbol

val discarding_symbols : (unit -> 'a) -> 'a
(** [discarding_symbols f] runs [f] and then rewinds the symbol counter to where it was: for dry
    runs whose minted symbols are all discarded (a schedule probe), so they shift no later minted
    name. Sound only when no symbol [f] mints outlives it. *)

val symbol_ident : symbol -> string
(** A C-family identifier in the [i] plus digits namespace. Symbol 386 spells [i0386] to avoid the
    predefined [i386] macro and its free-name exclusion from kernel-key canonicalization. *)

val in_symbol_ident_namespace : string -> bool
(** Whether a name is spelled like {!symbol_ident} of some symbol, alone or behind a [_] suffix:
    ["i"], one or more digits, then the end or ["_"] and anything. The C-family emitters declare
    loop indices and static-index parameters under {!symbol_ident} and derive names from it (a
    pool-chunked [Grid] loop's [i<n>_chunk], [i<n>_lo], [i<n>_hi]), so their node-name minter
    reserves this namespace (gh-ocannl-2103). *)

type 'a environment = 'a Map.M(Symbol).t [@@deriving sexp]

type static_symbol = private {
  static_symbol : symbol;
  mutable static_range : int option;
  mutable used_as_extent : bool;
  mutable used_as_slice : bool;
}
[@@deriving compare, equal, sexp, hash]
(** Private (gh-ocannl-1624): read and matched freely, built by {!make_static_symbol} or
    {!get_static_symbol}, and written only through the setters below. The roles ([used_as_extent],
    [used_as_slice]) are shape-inference state of a caller-retained symbol: after its birth a role
    is written only by {!commit_role}, which takes {!shape_writer}. The declared range is not
    inference state; {!set_static_range} writes it. *)

val make_static_symbol :
  ?static_range:int -> ?used_as:[ `Extent | `Slice ] -> symbol -> static_symbol
(** A static symbol over [symbol], holding the role [used_as] from birth (default: none). A role
    given at birth is not a write to a symbol anything else holds yet, so it needs no writer --
    hand-built IR uses it for a symbolic extent no shape inference claimed. *)

val set_static_range : static_symbol -> int option -> unit
(** Re-declares the symbol's range. The analysis caches key on it, so a changed range misses. *)

type 'a bindings = Empty | Bind of static_symbol * (int -> 'a) bindings [@@deriving sexp_of]

val bound_symbols : 'a bindings -> static_symbol list

type ('r, 'idcs, 'p1, 'p2) variadic =
  | Result of 'r
  | Param_idx of int ref * (int -> 'r, int -> 'idcs, 'p1, 'p2) variadic
  | Param_1 of 'p1 option ref * ('p1 -> 'r, 'idcs, 'p1, 'p2) variadic
  | Param_2 of 'p2 option ref * ('p2 -> 'r, 'idcs, 'p1, 'p2) variadic
  | Param_2f :
      ('p2f -> 'p2) * 'p2f option ref * ('p2 -> 'r, 'idcs, 'p1, 'p2) variadic
      -> ('r, 'idcs, 'p1, 'p2) variadic

type unit_bindings = (unit -> unit) bindings [@@deriving sexp_of]
type lowered_bindings = (static_symbol, int ref) List.Assoc.t [@@deriving sexp_of]

val apply : ('r, 'idcs, 'p1, 'p2) variadic -> 'r
val lowered_bindings : 'a bindings -> ('b, 'a, 'p1, 'p2) variadic -> lowered_bindings
val find_exn : lowered_bindings -> static_symbol -> int ref
val get_static_symbol : ?static_range:int -> (int -> 'a) bindings -> static_symbol * 'a bindings

val fresh_launch_param : unit -> int ref
(** A launch parameter's cell as backend linking mints it: UNASSIGNED (gh-ocannl-940), holding a
    value outside every legal one, which {!validate_bound_value} refuses naming the parameter. A
    caller assigns it through [find_exn bindings sym := v]; a caller that means 0 writes 0. *)

val launch_param_assigned : int ref -> bool
(** Whether the cell holds a value someone assigned, rather than the one {!fresh_launch_param} left
    there. *)

val validate_bound_value : ?width64:bool -> static_symbol -> int -> unit
(** Bind-time validation of one launch-parameter value: refuses an unassigned one (gh-ocannl-940), a
    negative one, one outside the declared range (below [range] for an index, up to [range]
    inclusive for a symbolic extent) and, unless [width64], one past the int32 index width. *)

val validate_lowered_bindings : ?width64:bool -> lowered_bindings -> unit
(** {!validate_bound_value} over every parameter, reporting all the unassigned ones in one message
    first. *)

val set_launch_value :
  ?width64:bool -> caller:string -> lowered_bindings -> static_symbol -> int -> unit
(** [set_launch_value ~caller bs sym v] validates [v] ({!validate_bound_value}) and writes it into
    [sym]'s cell of [bs]; a symbol [bs] does not bind is refused, naming [caller]. *)

val resolve_launch_values :
  caller:string ->
  hint:string ->
  ranged:(static_symbol -> string option) ->
  (static_symbol * int) list ->
  static_symbol list ->
  lowered_bindings
(** The launch values of a routine that a library entry point compiles and runs on the caller's
    behalf (gh-ocannl-1629): a fresh cell per symbol, the caller's values written into it (a symbol
    it does not bind, or given twice, is refused; the values themselves are validated by the run,
    once lowering has committed the role -- index or extent -- each is validated against), then
    every parameter left unassigned set to 0 -- unless [ranged] names its kind (a batch-slice index,
    a ranged static index, a symbolic extent), which is refused instead, naming each one and its
    kind and ending with [hint]: 0 is its first slice or empty extent, the silent default
    gh-ocannl-940 refuses. Hand the result to {!copy_launch_values} once the routine is linked. *)

val copy_launch_values : from:lowered_bindings -> lowered_bindings -> unit
(** [copy_launch_values ~from bs] writes into each cell of [bs] the value [from] holds for the same
    symbol; every symbol of [bs] must be bound by [from]. *)

val dims_to_string : ?with_axis_numbers:bool -> int array -> string

(** Physical extents shared by validation and emission. Both array conversions copy. *)
module Dims : sig
  type t [@@deriving sexp_of, equal]

  val of_array : int array -> t
  val equal_array : t -> int array -> bool
  val to_array : t -> int array
  val to_list : t -> int list
  val to_string : t -> string
  val length : t -> int
  val is_empty : t -> bool
  val get : t -> int -> int
  val fold : t -> init:'a -> f:('a -> int -> 'a) -> 'a
  val exists : t -> f:(int -> bool) -> bool
  val for_all : t -> f:(int -> bool) -> bool
  val for_alli : t -> f:(int -> int -> bool) -> bool
  val map : t -> f:(int -> 'a) -> 'a array
  val map2_exn : t -> 'a array -> f:(int -> 'a -> 'b) -> 'b array
end

type affine_index = private { symbols : (int * symbol) list; offset : int }
[@@deriving compare, equal, sexp_of]

type axis_index =
  | Fixed_idx of int
  | Iterator of symbol
  | Affine of affine_index
  | Sub_axis
  | Concat of symbol list
[@@deriving compare, equal, sexp]

val affine : symbols:(int * symbol) list -> offset:int -> axis_index
(** Coalesce repeated symbols, remove zero terms, and use [Fixed_idx] or [Iterator] whenever
    possible. The private payload prevents bypassing this normalization. Raises [Invalid_argument],
    naming the overflowing symbol, when coalescing repeated symbols overflows [int]. *)

val affine_opt : symbols:(int * symbol) list -> offset:int -> axis_index option
(** Fallible counterpart of {!affine}: returns [None] when coalescing repeated symbols overflows
    [int]. *)

val index_alike : axis_index -> axis_index -> bool
(** Whether two indices index alike: [equal_axis_index], or an [Iterator s] and the [Concat [s]] of
    that one iterator, which select the same positions. Projection solving compares the indices one
    projection meets by it (gh-ocannl-2803). *)

val axis_index_mentions_symbol : symbol -> axis_index -> bool
val axis_index_mentions_any : symbol list -> axis_index -> bool

(** {2 Index algebra}

    The one home of the arithmetic on [axis_index] values the optimizer and the rewrite tier share:
    which symbols an index mentions, its affine decomposition, substitution into it and the integer
    range it spans. *)

val symbols_of_index : axis_index -> symbol list
(** The symbols [idx]'s value depends on, in payload order: the iterator, the affine terms' symbols,
    or a [Concat]'s segment iterators; none for [Fixed_idx] and [Sub_axis]. *)

val mentions_nonstatic : statics:Set.M(Symbol).t -> axis_index -> bool
(** Whether some symbol of {!symbols_of_index} is outside [statics]: [idx] varies with a loop. *)

(** The per-axis affine decomposition of one access component. Only [Fixed_idx], [Iterator] and
    [Affine] have one ([Terms]). A [Sub_axis] is NAMED rather than decomposed (gh-ocannl-1293): read
    as the empty sum at offset 0 it is [Fixed_idx 0] -- the same rendered address, but an ordinary
    in-bounds coordinate where the axis actually keeps its stride and makes the component after it a
    flattened index over the run (see [Sub_axis]). So every caller says, in its own match arm, what
    a flattened run means for it. [Concatenated] is the [Concat] lowering resolves. *)
type index_terms =
  | Terms of (int * symbol) list * int  (** The terms and the offset. *)
  | Flattened  (** A [Sub_axis]. *)
  | Concatenated  (** A [Concat]. *)

val terms_of_index : axis_index -> index_terms
(** The decomposition of [idx]; an [Affine]'s terms are already coalesced and sorted ({!affine}). *)

val affine_terms : axis_index -> ((int * symbol) list * int) option
(** {!terms_of_index}'s [Terms] payload; [None] for a [Sub_axis] or a [Concat]. *)

val rename_symbols : f:(symbol -> symbol) -> axis_index -> axis_index
(** [idx] with every symbol renamed by [f], [Concat] segments included. A rename has nothing to
    rewrite in a [Sub_axis] or a [Fixed_idx], so it keeps them by construction: a transform that
    re-derives an existing access over fresh loops renames its components rather than rebuilding
    them from their decompositions, which would turn a [Sub_axis] into [Fixed_idx 0]
    (gh-ocannl-1165). *)

val subst_affine : (symbol -> axis_index option) -> axis_index -> axis_index option
(** [idx] with each symbol [sub] maps replaced by its image, affinely: a term [c * s] whose image
    decomposes as [Σ c' * s' + o] becomes [Σ (c * c') * s' + c * o], and the result is normalized
    like {!affine}. [None] when [idx], or an image actually substituted, has no affine decomposition
    (a [Sub_axis] or a [Concat]), or when any coefficient product, offset product, offset sum or
    coalesced coefficient overflows [int]. An index none of whose symbols [sub] maps is returned as
    it is. *)

val subst_symbol : symbol -> by:axis_index -> axis_index -> axis_index
(** {!subst_affine} of the one symbol [sym] by [by]. A [Sub_axis] or a [Concat] [idx] comes back
    unchanged, so a caller to whom a [Concat] mentioning [sym] is an error matches it first. Raises
    [Invalid_argument] when [idx] mentions [sym] and [by] has no affine decomposition or when the
    substituted arithmetic overflows [int]. *)

(** Overflow-checked integer arithmetic: the one kit for index, range and launch arithmetic. *)
module Checked : sig
  module type S = sig
    type t

    val in_range : ?lo:t -> ?hi:t -> t -> t option
    (** [Some v] when [lo <= v <= hi] (default: the type's whole range). *)

    val add : ?lo:t -> ?hi:t -> t -> t -> t option
    (** The exact sum, [Some] only when both operands and the result lie in [[lo, hi]]: a tightened
        bound is a magnitude policy over every value the computation touches, not only its result.
        [sub], [neg] and [mul] likewise. *)

    val sub : ?lo:t -> ?hi:t -> t -> t -> t option
    val neg : ?lo:t -> ?hi:t -> t -> t option
    val mul : ?lo:t -> ?hi:t -> t -> t -> t option

    val sum : ?lo:t -> ?hi:t -> t list -> t option
    (** A left fold of {!add} from zero. *)

    val product : ?lo:t -> ?hi:t -> t list -> t option
    (** A left fold of {!mul} from one. *)
  end

  module Make (I : Int.S) : S with type t = I.t
  module Int : S with type t = int
  module Int64 : S with type t = int64
end

type affine_range =
  | Bounded of (int * int)  (** The inclusive range, every intermediate value representable. *)
  | Unbounded  (** Some symbol's range is unknown, and no overflow was detected. *)
  | Overflow
      (** A product, a sum or the offset left [[lo, hi]]. Never evidence: a wrapped fold can return
          an inverted or wrongly ordered range that reads as a proof. *)

val affine_range :
  ?lo:int -> ?hi:int -> range:('s -> (int * int) option) -> (int * 's) list * int -> affine_range
(** The inclusive integer range of [Σ c * s + offset] when each [s] ranges over the inclusive
    [range s], computed with {!Checked.Int} under the bounds [lo]/[hi] (default: the whole [int]
    range). The partial sums run left to right over the terms with a known range, so [Overflow]
    outranks [Unbounded] wherever the unknown terms sit. Polymorphic in the symbol type so a caller
    may range over its own variables or over pre-resolved ranges ([~range:Option.some]). *)

val statics_set : static_symbol list -> Set.M(Symbol).t
(** The symbols of [statics]. *)

type str_osym_map = (string, symbol option, String.comparator_witness) Map.t

type projections_debug = { spec : string; derived_for : Sexp.t; trace : (string * int) list }
[@@deriving sexp]

val unique_debug_id : unit -> int

type component = (int * symbol) list [@@deriving compare, equal, sexp]

type projections = {
  components : component array;
  lhs_dims : int array;
  rhs_dims : int array array;
  project_lhs : axis_index array;
  project_rhs : axis_index array array;
  extent_syms : (symbol option * static_symbol) list;
  debug_info : projections_debug;
}
[@@deriving compare, equal, sexp]

val iterated : int -> bool
val all_iterators : projections -> symbol list
val iterator_sizes : projections -> int Map.M(Symbol).t

val coalesce_affine_terms : (int * symbol) list -> (int * symbol) list
(** Coalesce repeated symbols (summing their coefficients left to right) and drop zero terms. Raises
    [Invalid_argument], naming the overflowing symbol, when a partial coefficient sum overflows
    [int]. *)

val coalesce_affine_terms_opt : (int * symbol) list -> (int * symbol) list option
(** Fallible counterpart of {!coalesce_affine_terms}: returns [None] when a partial coefficient sum
    overflows [int]. *)

val mixed_radix_injective : (int * int) list -> bool
(** [mixed_radix_injective [(c_k, w_k); ...]]: [Σ c_k * x_k] is injective over [0 <= x_k < w_k] by
    the mixed-radix criterion — each [abs c_k], in ascending order, exceeds the largest value
    [Σ_{i<k} abs c_i * (w_i - 1)] the smaller digits reach. Sufficient, not necessary. Checked: a
    threshold or span the integer cannot hold, or an [Int.min_value] coefficient, answers [false].
    The one criterion {!affine_injective} and [Affine]'s pairwise forced equalities share. *)

val affine_injective : symbol_range:(symbol -> int) -> axis_index array -> bool

(** Read-only index vector held by lowered IR nodes (ahrefs/ocannl#2923, row Y3). Abstract so no
    caller can mutate or coerce the backing array: {!Index_vec.of_array} copies in,
    {!Index_vec.to_array} copies out, and every constructor allocates fresh storage. Serialization
    matches [sexp_of_array sexp_of_axis_index] (preserving the inline-record [Affine] wire format).
*)
module Index_vec : sig
  type t

  val sexp_of_t : t -> Sexp.t
  val equal : t -> t -> bool
  val compare : t -> t -> int

  val equal_by : (axis_index -> axis_index -> bool) -> t -> t -> bool
  (** Elementwise equality with a custom predicate, e.g. alpha-equivalence renaming. *)

  val empty : t
  val singleton : axis_index -> t
  val of_array : axis_index array -> t
  val to_array : t -> axis_index array
  val of_list : axis_index list -> t
  val of_list_rev : axis_index list -> t
  val of_list_map : 'a list -> f:('a -> axis_index) -> t
  val of_array_map : 'a array -> f:('a -> axis_index) -> t
  val init : int -> f:(int -> axis_index) -> t
  val create : len:int -> axis_index -> t
  val get : t -> int -> axis_index
  val length : t -> int
  val is_empty : t -> bool
  val last : t -> axis_index

  val with_axis : t -> int -> axis_index -> t
  (** Functional single-slot replacement returning a fresh vector. Raises [Invalid_argument] if the
      index is out of bounds. *)

  val map : t -> f:(axis_index -> axis_index) -> t
  val mapi : t -> f:(int -> axis_index -> axis_index) -> t
  val append : t -> t -> t
  val concat : t list -> t
  val sub : t -> pos:int -> len:int -> t
  val to_list : t -> axis_index list
  val iter : t -> f:(axis_index -> unit) -> unit
  val iteri : t -> f:(int -> axis_index -> unit) -> unit
  val fold : t -> init:'acc -> f:('acc -> axis_index -> 'acc) -> 'acc
  val foldi : t -> init:'acc -> f:(int -> 'acc -> axis_index -> 'acc) -> 'acc
  val exists : t -> f:(axis_index -> bool) -> bool
  val existsi : t -> f:(int -> axis_index -> bool) -> bool
  val for_all : t -> f:(axis_index -> bool) -> bool
  val for_alli : t -> f:(int -> axis_index -> bool) -> bool
  val findi : t -> f:(int -> axis_index -> bool) -> (int * axis_index) option
  val find_mapi : t -> f:(int -> axis_index -> 'a option) -> 'a option
  val count : t -> f:(axis_index -> bool) -> int
  val affine_injective : symbol_range:(symbol -> int) -> t -> bool
end

val prod_project_for : projections -> dims:int array -> axis_index array

val reflect_projection : dims:int array -> projection:Index_vec.t -> axis_index
(** The row-major flat offset of [projection] into an array of [dims], as one affine index. Raises
    [Utils.User_error] on a [Concat] axis and [Invalid_argument] when any stride product, scaled
    coefficient/offset, offset sum or coalesced coefficient overflows [int]. *)

type variable_ref = private {
  ref_label : string;
  mutable solved_dim : int option;
  mutable solved_sym : static_symbol option;
}
[@@deriving sexp_of, equal]
(** Private (gh-ocannl-1573): read and matched freely, written only through the setters below. A
    solution is reached once: at most one of [solved_dim], [solved_sym] is ever set, and a set field
    keeps its value. Shape inference is the only writer: the setters take {!shape_writer}, which
    [Shape] holds, and its capture references wrap them with the session's accounting
    (gh-ocannl-1624). The cell is shared, so an [Assignments.Embed_dim] built before inference
    observes the solution it later reaches. *)

val variable_ref : string -> variable_ref
(** A fresh, unsolved reference with the given label. *)

type shape_writer
(** The capability to write shape-inference state held by this module's records: solve a
    {!type-variable_ref}, commit a static symbol's role (gh-ocannl-1624). A process has at most one:
    the first {!claim_shape_writer} returns it and every later one raises. In a program linking the
    tensor frontend, [Shape] claims it as it initializes, so the setters taking it are [Shape]'s
    alone -- a write through them could not skip the session's accounting (liveness of a rewound
    reference, the open set, the mutation serial). *)

val claim_shape_writer : unit -> shape_writer
(** Returns the process's {!shape_writer}; raises [Utils.User_error] when it was already claimed. *)

val set_solved_dim : shape_writer -> variable_ref -> int -> unit
(** Records a concrete solution. Setting the value it already holds is a no-op; a different value,
    or a reference already solved to a symbol, raises. *)

val set_solved_sym : shape_writer -> variable_ref -> static_symbol -> unit
(** Records a symbolic-extent solution, guarded like {!set_solved_dim}. *)

type variable_ref_snapshot
(** A reference's solution at a checkpoint, bound to that reference (gh-ocannl-903). *)

val snapshot_variable_ref : variable_ref -> variable_ref_snapshot

val restore_variable_ref : shape_writer -> variable_ref_snapshot -> unit
(** Puts the recorded solution back on its reference -- unsolving it if it was unsolved: a rewind's
    write, so it takes the writer. *)

val variable_ref_snapshot_changed : variable_ref_snapshot -> bool
(** Whether the reference's solution differs from the recorded one: a diagnostic. *)

val commit_role : shape_writer -> static_symbol -> [ `Extent | `Slice ] -> unit
(** Sets the symbol's role flag. Committing the role it holds is a no-op; the other role raises (a
    binding cannot be validated both inclusively and strictly). [Shape] calls it only from a
    successful [finish_inference], for the claims [Row.claim_symbol_role] counted. *)

module Doc_helpers : sig
  val ( ^^ ) : PPrint.document -> PPrint.document -> PPrint.document
  val ( !^ ) : string -> PPrint.document
  val int : int -> PPrint.document
  val comma_sep : PPrint.document
  val pp_comma : unit -> PPrint.document

  val brace_block : PPrint.document -> PPrint.document
  (** The C compound statement every emitted block takes: the document in braces, indented by two on
      lines of its own. *)

  val pp_symbol : symbol -> PPrint.document
  val pp_static_symbol : static_symbol -> PPrint.document
  val pp_axis_index : axis_index -> PPrint.document
  val pp_indices : Index_vec.t -> PPrint.document
end
