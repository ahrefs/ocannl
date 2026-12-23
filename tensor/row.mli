(** The row type, shape inference related types and constraint solving. *)

open Base

type axis_padding = Ir.Ops.axis_padding [@@deriving equal, sexp]
type kind = [ `Batch | `Input | `Output ] [@@deriving equal, compare, sexp, hash, variants]
type dim_var [@@deriving equal, hash, compare, sexp]
type proj_id [@@deriving equal, hash, compare, sexp]
type dim_cmp
type dim_var_set = (dim_var, dim_cmp) Base.Set.t [@@deriving equal, sexp]
type 'a dim_map = (dim_var, 'a, dim_cmp) Base.Map.t [@@deriving equal, sexp]

val get_var : ?name:string -> unit -> dim_var
val dim_var_set_empty : dim_var_set
val dim_map_empty : 'a dim_map

val bcast_if_1 : string
(** The reserved basis tag of the claim-free broadcast top. An axis tagged [bcast_if_1] broadcasts
    to any size while it remains size 1 ([1_(bcast_if_1)] is the top of the broadcast order), and is
    an ordinary inert atom at sizes > 1. Scalars and rank-broadening fill carry it; a user may also
    write it deliberately as an explicit stretch-when-1 affordance. *)

val default_basis : string
(** The basis tag the frontend supplies for any axis the user writes without naming a basis. It is
    an ordinary atom, incompatible with every other named basis (including [bcast_if_1]). *)

val is_reserved_basis : string -> bool
(** Whether a basis tag is one of the reserved (claim-free) tags [default_basis] / [bcast_if_1],
    i.e. carries no user-meaningful naming claim. *)

(** Which minting site of the solver produced a dimension: provenance for reading solver traces. A
    type of its own, so a site never reaches projection inference as a projection id
    (gh-ocannl-2630). *)
type site_tag = Site of int [@@deriving equal, hash, compare, sexp]

type solved_dim = { d : int; basis : string; proj_id : proj_id option; site : site_tag option }
[@@deriving equal, hash, compare, sexp]
(** A single axis in a shape. [basis] is the (total) semantic annotation on the dimension (e.g.
    ["rgb"] on a size-3 axis); two dimensions that must agree in size must also agree on [basis].
    Unannotated user axes carry [default_basis]; the broadcast top carries [bcast_if_1]. [proj_id]
    is used for projection inference only; [site] records provenance during shape inference. *)

type convolution = { dilation : int; kernel : dim; use_padding : bool }
[@@deriving equal, hash, compare, sexp]
(** Convolution parameters. The offset is implicit, automatically derived. If [use_padding] is
    [true], the offset is the left part of the dimensionality-preserving padding,
    [(effective_kernel_span - 1) / 2], otherwise it is 0. *)

and dim =
  | Var of dim_var
  | Dim of solved_dim
  | Sym of sym_dim
      (** A symbolic dimension: a launch-time-bound extent (gh-490). During shape inference it is a
          rigid constant -- equal only to a [Sym] with the same static symbol; it never unifies with
          a concrete [Dim] (but the broadcast top [1_(bcast_if_1)] broadcasts to it). It is
          materialized at its declared maximum extent ([static_range]) for Tnode dims and
          projections. *)
  | Affine of { stride : int; over : dim; conv : convolution option; stride_offset : int }
      (** An affine transformation of a dimension. When [conv] is [None], this is a simple strided
          dimension. When [conv] is [Some], this includes convolution parameters. Invariants:
          [stride > 0], [dilation > 0] (when present), [0 <= stride_offset],
          [stride_offset < stride] on an axis without a window, [stride_offset = 0] on an unpadded
          window, and [kernel >= 1] on an unpadded valid window ([use_padding = false], enforced by
          one solver rule in both forward evaluation and kernel inversion as well as at projection
          derivation, gh-ocannl-2914, gh-ocannl-2950); a padded window takes any offset, a tap moved
          past its margins reading the padding value. Solver validation runs at constraint entry, on
          stored bindings and substitutions, in kernel inversion, and on concrete nested kernels
          before a padded fold discards [conv]; an unresolved valid window nested directly inside a
          padded window's [conv.kernel] in a hand-built [Row] AST (not emitted by [Shape], which
          always places a [Var] in [conv.kernel]) is not retained across padded extent folds.
          [Shape] refuses an einsum spec that breaks the syntax invariants (gh-ocannl-1618,
          gh-ocannl-1657). *)
  | Concat of dim list  (** Concatenation of multiple dimensions into a single axis. *)
  | Window_pair_offset of { stride : int; over : dim; span : int }
      (** Solver-internal signed-offset relation [stride * (over - 1) + span] with [stride > 0] and
          [span <= 0], minted only by [window_pair_equation] when reducing two strided windows whose
          span difference is non-positive (gh-ocannl-2950). Never reaches projections: the original
          window pair stays in the constraint list, and projection derivation reads the real windows
          directly. *)

and sym_dim = { sym : Ir.Indexing.static_symbol; sym_basis : string; sym_proj_id : proj_id option }
[@@deriving equal, hash, compare, sexp]

val get_dim : d:int -> basis:string -> ?site:int -> unit -> dim
(** Mint a dimension with an explicit (required) basis tag and no projection id: projection
    inference mints its own. [site] tags the minting site (see {!site_tag}). *)

val get_bcast_dim : d:int -> ?site:int -> unit -> dim
(** Mint the claim-free broadcast top [d_(bcast_if_1)] (at [d = 1] the top of the broadcast order;
    at sizes > 1 an inert atom). Use at scalar / rank-broadening / GLB-demotion sites. *)

val get_default_dim : d:int -> ?site:int -> unit -> dim
(** Mint an unannotated user/derived atom [d_(default)]. *)

val get_sym_dim : ?basis:string -> Ir.Indexing.static_symbol -> dim
(** Mint a symbolic dimension from a static-indexing symbol. The symbol must have a declared
    [static_range] (raises {!Utils.User_error} otherwise): the range is the maximum extent, used to
    size allocations and projections until launch-time extent binding lands. *)

(** {2 Session bookkeeping (gh-ocannl-1301)} *)

val is_used_as_extent : Ir.Indexing.static_symbol -> bool
(** Whether the symbol's extent role is committed or claimed since the last closure. *)

val is_used_as_slice : Ir.Indexing.static_symbol -> bool

val claim_symbol_role : Ir.Indexing.static_symbol -> [ `Extent | `Slice ] -> unit
(** Records a role claim; it reaches the symbol's flag at the next successful closure. *)

val commit_symbol_roles : commit:(Ir.Indexing.static_symbol -> [ `Extent | `Slice ] -> unit) -> unit
[@@alert
  session_boundary
    "an uncounted write to the inference session: only a commit, a reset, a rewind or a scoped \
     restore makes one, waiving this alert where it is defined"]
(** Hands every pending claim to [commit] -- [Shape]'s [Ir.Indexing.commit_role] -- and empties the
    pending set. *)

val drop_symbol_roles : unit -> unit
[@@alert
  session_boundary
    "an uncounted write to the inference session: only a commit, a reset, a rewind or a scoped \
     restore makes one, waiving this alert where it is defined"]

type globals
(** The solver's part of the inference session ({!Session}) -- the pending role claims, the
    safe-to-guess, use-site-resolution and concatenation-component sets, parameter-output checks,
    the rank graph and the template cache -- with the closing search's trial index and log, as
    persistent values (gh-ocannl-903). *)

val capture_globals : unit -> globals
(** A pointer capture of each cell: what a checkpoint records. *)

val restore_globals : globals -> unit
[@@alert
  session_boundary
    "an uncounted write to the inference session: only a commit, a reset, a rewind or a scoped \
     restore makes one, waiving this alert where it is defined"]
(** Puts a capture back, as part of a rewind. *)

val globals_differences : globals -> string list
(** The session cells whose value differs (physically) from the capture's, by name: a diagnostic. *)

val retire_closed_variables : unit -> unit
[@@alert
  session_boundary
    "an uncounted write to the inference session: only a commit, a reset, a rewind or a scoped \
     restore makes one, waiving this alert where it is defined"]
(** Empties the per-variable tables {!globals} holds, all but the pending role claims, which
    {!commit_symbol_roles} drains: the marks, the rank graph and the template cache
    (gh-ocannl-1859). Called by a successful closure, past every reader of its environment, and by a
    session reset: a closure leaves no open variable, and a scheme carries its own marks
    ({!marks_since}), so what these tables hold about a closed variable is never asked for again. A
    session's solver state therefore grows with its open work, not with the graphs it has built. The
    setting [debug_check_retired_solver_vars] refuses a read of a retired variable, which an emptied
    table would answer with a silent "no". *)

val solver_census : unit -> (string * int) list
(** Each table of {!globals}, by name, with its current size: a diagnostic (gh-ocannl-1859). *)

val sym_dim_extent_exn : sym_dim -> int
(** The maximum extent of a symbolic dimension: the declared range of its static symbol. *)

val dim_to_int_exn : dim -> int
val vars_of_dim : dim -> dim_var_set

type print_style = Only_bases | Axis_size | Axis_number_and_size | Projection_and_size
[@@deriving equal, compare, sexp]

val solved_dim_to_string : print_style -> solved_dim -> string

val dim_to_string : ?var_to_string:(dim_var -> string) -> print_style -> dim -> string
(** [var_to_string] renders the dimension variables, nested ones included (default: [$<id>]). *)

type provenance [@@deriving sexp, compare, equal, hash]

val provenance : sh_id:int -> kind:kind -> provenance
val empty_provenance : provenance

type row_var [@@deriving sexp, compare, equal, hash]

val get_row_var : unit -> row_var

(** A bcast specifies how axes of a single kind in a shape (i.e. the row) can adapt to other shapes.
*)
type bcast =
  | Row_var of row_var
      (** The row can be inferred to have more axes (between [t.beg_dims] and [t.dims]). *)
  | Broadcastable  (** The shape does not have more axes of this kind, but is "polymorphic". *)
[@@deriving equal, hash, compare, sexp, variants]

type t = {
  beg_dims : dim list;
      (** The outer-left anchored flank; the first dimensions of the row. May be non-empty for both
          closed and open rows. *)
  dims : dim list;
      (** The outer-right anchored flank; the last dimensions of the row. May be non-empty for both
          closed and open rows. *)
  bcast : bcast;
      (** [Row_var v] absorbs only the middle gap between [beg_dims] and [dims]; [Broadcastable]
          means no rank-broadening slack between the two anchored flanks. *)
  prov : provenance;
}
[@@deriving equal, hash, compare, sexp]

val get_row_for_var : provenance -> row_var -> t
val row_shapes : t -> int list

type environment [@@deriving sexp_of]

type fixed_index_site = { spec : string; kind : kind } [@@deriving sexp_of, compare]
(** A fixed-index axis of an einsum spec, the only source of an [At_least_dim] bound. *)

type dim_constraint =
  | Unconstrained_dim
  | At_least_dim of { d_min : int; sites : fixed_index_site list }
      (** [sites]: the fixed-index axes the bound came from, carried on the bound (uncapped) for
          diagnostics; equality, comparison, hashing and the sexp ignore them (gh-ocannl-2044). *)
[@@deriving equal, hash, compare, sexp_of, variants]

type total_elems =
  | Num_elems of int
  | Range_elems of { lo : int; hi : int }
      (** The total is any value in the inclusive range [lo..hi]. Arises only from substituting the
          solved variable of a round-up [Strided_var] (the leftover slack window); when the total is
          otherwise unconstrained, late stages prefer [hi]. *)
  | Strided_var of { coeff : int Utils.safe_lazy; var : dim_var; denom : int; round_up : bool }
      (** The total number of elements is (coefficient * variable) / denominator. When [round_up],
          the variable is instead the ceiling of the division: solving for the variable from a known
          total [n] gives [var = ceil(n * denom / coeff)], i.e. the constraint tolerates a final
          partial block ([coeff * (var - 1) < n * denom <= coeff * var]). Minted only by the
          [Uint4x32_to_prec] constraint, where the last 128-bit random block may be consumed
          partially. *)
[@@deriving equal, hash, compare, sexp_of]

type row_constraint =
  | Unconstrained
  | Total_elems of { numerator : total_elems; divided_by : dim_var list; keep_axis : bool }
      (** The rows, inclusive of the further row spec, have this many elements. The total is
          numerator / (product of divided_by variables). divided_by has multiset semantics - the
          same variable can appear multiple times. [keep_axis] means the constraint comes from a
          data terminal that prefers, when the constrained rows receive no other shape information,
          keeping a single dim-1 axis over closing the leftover row variable to the empty row
          ("identity reshape"); it is reset once the constraint is reduced by consuming axes or
          variables. *)
  | Exact of dim list  (** The concatenated rows have these axes. *)
[@@deriving equal, hash, compare, sexp_of]

type constraint_origin = {
  lhs_name : string;
  lhs_kind : kind;
  rhs_name : string;
  rhs_kind : kind;
  operation : string option;
}
[@@deriving sexp_of]

val param_origin_rhs : string
(** Sentinel [rhs_name] on {!constraint_origin} entries that mark a parameter terminal, recognized
    by the solver's uncapped parameter provenance tracking (gh-ocannl-2680). *)

(** An entry implements inequalities [res ⊑ v ⊑ opnd] and/or an equality [v = solved]. [res] and
    [opnd] must be sorted using the [@@deriving compare] comparison. Both entry types are [private]:
    the [is_in_param] propagation invariant ("every [Bounds_*] entry in a flagged entry's [res] is
    flagged") and [has_uniq_constr_unless] preservation are held by [Row]'s sealed writers
    (gh-ocannl-2679). *)
type dim_entry = private
  | Solved_dim of dim
  | Bounds_dim of {
      is_in_param : bool;
      has_uniq_constr_unless : dim_var_set option;
          (** If set, the variable should not be guessed 1 unless a variable from the set is also
              prevented from being guessed 1. *)
      res : dim_var list;
      opnd : dim_var list;
      glb : dim option;
      constr : dim_constraint;
      origin : constraint_origin list;
    }
[@@deriving sexp_of]

type row_entry = private
  | Solved_row of t
  | Bounds_row of {
      is_in_param : bool;
      res : row_var list;
      opnd : row_var list;
      glb : t option;
      closing_flanks : (int * int) option; [@sexp.option]
          (** Common outer lengths for a closing choice only. The full bound checks pins. *)
      may_inherit : bool; [@sexp_drop_if fun _ -> true]
          (** A result upstream may have a sizing hint. False guarantees no such path. *)
      constr : row_constraint;
      origin : constraint_origin list;
    }
[@@deriving sexp_of]

(** The non-empty group of at most three rows a {!Rows_constr} constrains: a single row, a pair, or
    a shape's three rows ([batch; output; input]). Bounding the group in the type eliminates
    arbitrary-length lists and makes the single-axis [Exact] peel structurally non-recursive
    (gh-ocannl-2679, gh-ocannl-2635). *)
type row_group = One_row of t | Two_rows of t * t | Three_rows of t * t * t
[@@deriving compare, equal, sexp_of]

val row_group_to_list : row_group -> t list

(** What the deduction bound before gh-ocannl-2677: the top always ([Eager_top]), or, for a closed
    row's total, [default] when one factor is left open and the top otherwise ([Eager_closed_row]),
    as its singleton and product arms did. *)
type eager_choice = Eager_top | Eager_closed_row [@@deriving compare, equal, sexp_of]

(** The basis a {!constraint_.Dim_size} claim takes when an ordinary equation has not solved its
    dimension first: for a setter's number, a use-site GLB's basis of its size on a [Var], else
    [default] -- including on a composite [Concat] or valid-window [Affine] target still open at
    Stage 2, so an arithmetically compatible held size (with a valid-window kernel of at least 1;
    non-positive valid-window kernels are refused first by the solver rule, gh-ocannl-2950) that
    falls back to [default] on a named [Concat] or valid-window [Affine] (either directly on the
    composite target, or on a deferred open-kernel valid-window capture variable with no matching
    use-site GLB) is refused for conflicting bases unless the open component is sized first
    (gh-ocannl-2847); for a total's unit quotient, a size fact only, the claim-free broadcast top
    [1_(bcast_if_1)] it has always produced, which every size-1 bound admits (gh-ocannl-2677).
    [Fallback_broadcast_top]'s site is trace provenance. *)
type size_fallback =
  | Fallback_default
  | Fallback_broadcast_top of { site : site_tag; deduction : int; eager : eager_choice }
      (** [deduction] identifies the deduction: the claims one total's quotient emitted share it,
          and two emissions stay apart, even over the same factors. It is compared, never ordered
          (gh-ocannl-2787). [eager] is how the deduction bound its factors before gh-ocannl-2677,
          the answer the solver's search tries first for it. *)
[@@deriving compare, equal, sexp_of]

type constraint_ =
  | Dim_eq of { d1 : dim; d2 : dim; origin : constraint_origin list }
  | Dim_size of { dim : dim; size : int; fallback : size_fallback; origin : constraint_origin list }
      (** A numeric size without a basis claim. Stage1 checks solved axes and defers open ones;
          closure sizes an axis still open as [fallback] says. *)
  | Row_eq of { r1 : t; r2 : t; origin : constraint_origin list }
  | Dim_ineq of { res : dim; opnd : dim; from_ : Sexp.t; origin : constraint_origin list }
  | Row_ineq of { res : t; opnd : t; origin : constraint_origin list }
  | Dim_constr of { d : dim; constr : dim_constraint; origin : constraint_origin list }
  | Rows_constr of { r : row_group; constr : row_constraint; origin : constraint_origin list }
      (** The constraint applies to the concatenation of the rows. Note: broadcasting does not
          affect the constraint (i.e. there is no "subtyping", it resembles Row_eq). *)
  | Terminal_dim of bool * dim * constraint_origin list
      (** A terminal dimension with is_param flag indicating if it's a parameter requiring gradient.
      *)
  | Terminal_row of bool * t * constraint_origin list
      (** A row of the shape of a terminal tensor (i.e. a tensor that does not have sub-tensors).
          The bool flag indicates if it's a parameter requiring gradient. *)
  | Shape_row of t * constraint_origin list  (** A row of a shape of interest. *)
[@@deriving compare, equal, sexp_of, variants]

type row = t

(** The constraints [Shape] mints for a step: what projection derivation reads
    ({!get_proj_equations}). A total here is as minted, never one the solver derived, whose stride
    would be a wrong index: no constructor holds a denominator, a divisor, a range or a size, and
    nothing converts a {!constraint_} back (gh-ocannl-2717). *)
module Minted : sig
  type t =
    | Dim_eq of { d1 : dim; d2 : dim; origin : constraint_origin list }
    | Row_eq of { r1 : row; r2 : row; origin : constraint_origin list }
    | Row_ineq of { res : row; opnd : row; origin : constraint_origin list }
    | Dim_constr of { d : dim; constr : dim_constraint; origin : constraint_origin list }
    | Exact of { r : row_group; dims : dim list; origin : constraint_origin list }
        (** The rows, concatenated, have exactly these axes. *)
    | Num_elems of { r : row_group; n : int; keep_axis : bool; origin : constraint_origin list }
        (** The rows hold [n] elements; [keep_axis] as in {!Total_elems}. *)
    | Strided_total of {
        r : row_group;
        coeff : int Utils.safe_lazy;
        var : dim_var;
        round_up : bool;
        origin : constraint_origin list;
      }  (** The rows hold [coeff * var] elements; [round_up] as in {!Strided_var}. *)
    | Terminal_dim of bool * dim * constraint_origin list
    | Terminal_row of bool * row * constraint_origin list
  [@@deriving sexp_of]

  val to_constraint : t -> constraint_
  (** The same constraint for the solver. Shares [coeff] without forcing it. *)
end

type error_trace = ..

type error_trace +=
  | Row_mismatch of t list
  | Dim_mismatch of dim list
  | Index_mismatch of Ir.Indexing.axis_index list
  | Rows_constr_failed of { constr : row_constraint }
  | Constraint_failed of constraint_

val sexp_of_error_trace : error_trace -> Sexp.t

exception Shape_error of string * error_trace list [@@deriving sexp_of]

val with_origin_focus : (constraint_origin -> bool) -> (unit -> 'a) -> 'a
(** [with_origin_focus focus f] runs [f] with [focus] as the innermost relevance predicate on
    constraint origins (gh-ocannl-1903): where the solver merges two origin lists, the origins that
    [focus] accepts come first -- those of an enclosing focus next, then the rest, each group in
    arrival order -- and the [max_shape_error_origins] cap keeps the first ones. [Shape] focuses a
    shape-scheme trace and application on the scheme's own tensors. *)

(** Stage 6 is two stages: in [Stage6a] rows that resolve at their use sites take their bounds and
    no operation result closes; in [Stage6b] the results close. A closing runs both, in order. *)
type stage = Stage1 | Stage2 | Stage3 | Stage4 | Stage5 | Stage6a | Stage6b | Stage7
[@@deriving sexp, equal, compare]

val add_safe_to_guess : row_var -> unit
(** Mark a row variable as allowed to be empty even if it's in a parameter. *)

val register_parameter_output : t -> constraint_origin list -> unit
(** Require an inferred parameter output to have axes; an explicit scalar rank stays valid. *)

val check_parameter_outputs : environment -> unit
(** Validate registered parameter outputs after the closing stages. *)

val add_used_in_spec_or_compose : row_var -> unit
(** Mark a row variable as used in an einsum spec or compose shape update. Meant specifically for
    input rows, to indicate that the variable should not be guessed empty when it ends up in a
    parameter. *)

val add_used_in_pointwise : row_var -> unit
(** Mark a row variable as used in a pointwise shape update. Meant specifically for input rows, to
    indicate that the variable can be guessed empty when it ends up in a parameter. *)

val add_concat_component : dim_var -> unit
(** Mark a dimension variable as naming a component of a concatenated einsum axis: closure refuses
    to guess it to dimension 1 (gh-ocannl-1656), including through aliases. *)

val add_resolve_at_use : row_var -> unit
(** Mark a row variable as resolved by its use sites: at the final solver stages it may close to the
    GLB of its use sites' rows, acquiring axes its own arguments do not have. Unmarked variables
    close to an empty remainder instead — a use site broadcasts an operation result in but cannot
    silently widen it beyond its arguments' shapes (gh-ocannl-544). Registered automatically for
    terminal rows (leaf tensors and parameters) and for parameter-initialization cones; requested
    explicitly by the [stretch] operation. *)

val is_resolve_at_use : row_var -> bool

val add_resolve_at_use_dim : dim_var -> unit
(** The dim-level counterpart of {!add_resolve_at_use}: a marked dimension variable may close to the
    GLB of its use sites; unmarked, unconstrained ones are guessed minimal (dim-1) instead.
    [At_least_dim]-constrained variables keep GLB closing regardless — direct indexing is a
    dim-carrying use. *)

val is_resolve_at_use_dim : dim_var -> bool
val subst_row : environment -> t -> t

val unify_row :
  stage:stage -> constraint_origin list -> t * t -> environment -> constraint_ list * environment

val empty_env : environment
val get_dim_val : environment -> dim_var -> int option

val get_dim_from_env : environment -> dim_var -> dim option
(** The variable's solution of any form (a concrete [Dim], a symbolic [Sym], ...), or [None] while
    it is unsolved (absent or only bounded). {!get_dim_val} is its concrete-size projection. *)

val get_row_from_env : environment -> row_var -> t option

val find_dim_entry : environment -> dim_var -> dim_entry option
(** A dimension variable's entry: solved, or its bounds. *)

val find_row_entry : environment -> row_var -> row_entry option
(** A row variable's entry: solved, or its bounds. *)

val unsolved_constraints : environment -> constraint_ list

val add_zero_permissions :
  ?discardable_vars:dim_var_set ->
  ?emptiable_vars:dim_var_set ->
  ?non_zero_vars:dim_var_set ->
  environment ->
  environment
(** Register zero permissions in [env], holding [discardable_vars ⊆ emptiable_vars] and refusing any
    [non_zero_vars] member already solved to 0 (gh-ocannl-2418). *)

val solve_inequalities :
  stage:stage ->
  ?discardable_vars:dim_var_set ->
  ?emptiable_vars:dim_var_set ->
  ?non_zero_vars:dim_var_set ->
  constraint_ list ->
  environment ->
  constraint_ list * environment
(** [discardable_vars] are safe for closure to guess dimension = 0 (and may be empty), used by
    [Block] specs where the component does not participate in projections. [emptiable_vars] may be
    bound to a stated or forced 0 by constraints and concatenation arithmetic, without licensing
    closure to guess them to 0 (gh-ocannl-2418). Every discardable variable is emptiable
    ([discardable_vars] is unioned into [emptiable_vars] on entry). [non_zero_vars] are variables
    appearing both as a concatenation component and as a required standalone or affine axis of a
    spec, overriding [emptiable_vars] / [discardable_vars] across shared captures and aliases.
    Concatenation arithmetic sizes no other component to 0 (gh-ocannl-2316). *)

val solve_closing_stages :
  stages:stage list -> constraint_ list -> environment -> constraint_ list * environment
(** [solve_inequalities] over [stages] in order, as one search over the stage-6 balanced-flank
    trials' overlaps (gh-ocannl-2154): the first run is the plain fold, so a store it accepts
    returns unchanged; when a run is refused, the last trial on its path short of its principal
    overlap is replayed one overlap larger, the earlier ones pinned, up to a bound. When no choice
    is left the first run's error is raised. Only a [Shape_error] rejects a run. *)

val trial_replays : unit -> int
(** The replays [solve_closing_stages] ran since the last reset: a work counter, process-wide. *)

val reset_trial_replays : unit -> unit
val row_to_bases : environment -> t -> string array

type proj [@@deriving compare, equal, sexp]

type committed_padding = {
  padding : axis_padding;
  operand : string;  (** The operand's id and name, for the refusal. *)
  at_creation : bool;
      (** The operand keeps an array it was given, so its layout committed at creation rather than
          at its first compilation or host access ([Ir.Tnode.layout_at_creation]). *)
}
[@@deriving sexp_of]
(** The padding of an operand axis whose buffer layout is already committed (gh-ocannl-2041). *)

type proj_env [@@deriving sexp_of]

val fresh_row_proj : t -> t

val equal_modulo_proj : t -> t -> bool
(** Row equality ignoring projection ids and site tags: the ids are scratch metadata each projection
    derivation re-mints ({!fresh_row_proj}), and the tags provenance; neither is part of a row's
    committed content. *)

val populate_dim_proj_in_solved : environment -> environment

type proj_equation =
  | Proj_eq of proj * proj
      (** Two projections are the same, e.g. two axes share the same iterator. *)
  | Iterated of proj
      (** The projection needs to be an iterator even if an axis is not matched with another axis,
          e.g. for broadcasted-to axes of a tensor assigned a constant. *)
[@@deriving compare, equal, sexp]

val unsized_kernel_error : ?spec:string -> use_padding:bool -> dim_var -> dim -> exn
(** The refusal of a window kernel nothing sized: what construction raises for one the spec and
    captures already condemn (gh-ocannl-1983), and projection derivation for the rest. [spec] names
    the einsum spec in the message. *)

val get_proj_equations :
  ?spec:string ->
  Minted.t list ->
  Ir.Indexing.axis_index dim_map ->
  environment ->
  proj_equation list
(** [spec] is the step's einsum spec, for the refusal of a window kernel nothing sized. *)

val solve_proj_equations :
  ?clamp_padded:bool ->
  proj_equation list ->
  resolved_padding:(proj_id, committed_padding) List.Assoc.t ->
  proj_env
(** [resolved_padding] is used for verification only: a padded window demanding more margins than a
    committed entry has is refused, naming that entry's operand.

    [clamp_padded] (default [false], gh-504): the operation's accumulation identity is non-finite
    (max/tropical family), so its padded ([=]-mode) window projections register no margin demand
    (and skip the exceeds-resolved check): they lower with clamped window bounds — the assignments
    lowering guards the accumulation to the operand's valid range, an out-of-range position
    contributing the accumulation identity, which is the same as not visiting it. *)

val get_proj_index : proj_env -> proj -> Ir.Indexing.axis_index
val get_dim_index : proj_env -> dim -> Ir.Indexing.axis_index

val get_product_proj : proj_env -> dim -> (proj_id * int * Ir.Indexing.symbol) option
(** [get_product_proj proj_env dim] is [Some (repr, d, iterator)] when [dim] is iterated over the
    product space: its projection class's representative, its extent and its iterator. Note that
    symbols go through substitution when lowering, so these iterators are not the same as the ones
    in the generated code. *)

val get_dim_padding : proj_env -> dim -> axis_padding option
(** [resolved_padding] from [proj_env] is ignored (it is meant for verification only). *)

val product_dim_iterators : proj_env -> (proj_id * int * Ir.Indexing.symbol) list
(** Iterated projections, including concat components with dim 1. *)

(** {2 Shape-scheme support (gh-ocannl-404)}

    What [Shape.Scheme] needs to carry a trace's constraints past its rewind and rename them per
    application. Dimension and row variables share one counter, monotonic within the session's range
    and within the reserved range of {!with_reserved_vars}. *)

val with_reserved_vars : (unit -> 'a) -> 'a
(** Runs the function with row and dimension variables minted from a reserved range (an id-neutral
    window, gh-ocannl-1751): every variable it mints must be discarded with it. *)

val var_mark : unit -> int
(** The id of the most recently minted variable: a variable with a larger id was minted since. *)

val dim_var_id : dim_var -> int
val row_var_id : row_var -> int
val discardable_vars : environment -> dim_var_set
val emptiable_vars : environment -> dim_var_set
val non_zero_vars : environment -> dim_var_set

type renaming

val make_renaming : rn_dim:(dim_var -> dim_var) -> rn_row:(row_var -> row_var) -> renaming
(** A renaming for one instantiation. Maps each deduction stamp in {!Fallback_broadcast_top} claims
    to one fresh stamp, keeping sibling claims of one deduction together while separating
    instantiations and keeping each instantiation apart from the original claims (gh-ocannl-2859).
*)

val rename_dim_var : renaming -> dim_var -> dim_var
val rename_row_var : renaming -> row_var -> row_var
val rename_row : renaming -> t -> t

val rename_constraint : renaming -> constraint_ -> constraint_
(** Every variable position of every constructor, plus fresh per-instantiation deduction stamps on
    {!Fallback_broadcast_top} claims; static symbols stay rigid. *)

val constraint_vars : constraint_ -> dim_var list * row_var list
val row_vars : t -> dim_var list * row_var list

val add_constraint_origin : constraint_origin -> constraint_ -> constraint_
(** Prepends a provenance entry. *)

val map_draw_coefficients :
  f:(int Utils.safe_lazy -> int Utils.safe_lazy) -> constraint_ -> constraint_
(** Maps the coefficient of a packed conversion's draw: a round-up [Strided_var] total, which only
    [Uint4x32_to_prec] mints, whose coefficient is a lazy over its result node's precision. *)

val map_env_draw_coefficients :
  f:(int Utils.safe_lazy -> int Utils.safe_lazy) -> environment -> environment
(** {!map_draw_coefficients} over the row constraints the environment's bounds hold. *)

val has_lazy_coefficient : constraint_ -> bool
(** Whether the constraint holds a lazy [Strided_var] coefficient that is not a draw's: of unknown
    provenance. The product ties of capture references are constants. *)

type marks
(** The additions to the per-variable policy sets, parameter-output checks and symbol-role claims
    since a {!capture_globals}. *)

val marks_since : ?parameter_is_used:(t -> bool) -> globals -> marks

val add_marks : renaming -> marks -> unit
(** Re-adds the marks through the sets' writers, renaming the variables. *)

(** {2 Work counters and test references} *)

val rank_search_visits : unit -> int
(** The rank-cycle check's work counter since the last reset, process-wide (gh-ocannl-1802): the
    variables whose potentials it moved (gh-ocannl-1891), and under {!with_unbounded_rank_search}
    the states the walk visited too. *)

val reset_rank_search_visits : unit -> unit

val with_unbounded_rank_search : (unit -> 'a) -> 'a
(** Runs the function with every new rank edge also walked from its target, as the check did before
    gh-ocannl-1802 and gh-ocannl-1891, and raises if the walk and the potentials disagree on whether
    the edge closes a positive cycle: a test's reference. *)

val row_visit_emissions : unit -> int
(** The inequalities the row solutions' visits of the entries bounded by them emitted since the last
    reset (gh-ocannl-1977): their work counter, process-wide. *)

val reset_row_visit_emissions : unit -> unit

val with_transitive_row_emissions : (unit -> 'a) -> 'a
(** Restores the original row-visit emissions: the entry's GLB to the value, its other results to
    the value, and the value to its operands even for a bare variable (gh-ocannl-1977,
    gh-ocannl-2182). The store sweep and [scheme_payoff] use this reference, which stores the
    transitive closure of the row bounds. Test control only. A transitive comparison may fail across
    a marker change even when both local comparisons hold (gh-ocannl-2982). *)

val dim_cycle_visits : unit -> int
(** The variables the dimension-cycle search of [Dim_ineq] visited since the last reset
    (gh-ocannl-1891): its work counter, process-wide. *)

val reset_dim_cycle_visits : unit -> unit

val with_unmemoized_cycle_search : (unit -> 'a) -> 'a
(** Runs the function with the dimension-cycle search walking every path and repeating a recorded
    edge's search, as it did before gh-ocannl-1891: a test's reference, exponential in the residual
    connections of a body traced on unsized arguments. *)

val subst_visits : unit -> int
(** The environment entries solutions visited to substitute themselves since the last reset
    (gh-ocannl-1904): substitution's work counter, process-wide. *)

val reset_subst_visits : unit -> unit

val with_whole_env_substitution : (unit -> 'a) -> 'a
(** Runs the function with every solution visiting the whole environment, as it did before
    gh-ocannl-1904 indexed the entries a solution can change: a test's reference, which leaves the
    same environments and constraints. *)

val with_substitution_cross_check : (unit -> 'a) -> 'a
(** Runs the function with every solution cross-checked, as under the
    [shape_substitution_cross_check] setting: substituted both through the index and into the whole
    environment, failing ([Failure], not a [Shape_error]) unless the two leave the same environment
    and emit the same constraints. *)

val substitution_cross_checked : unit -> bool
(** Whether solutions are cross-checked now: by the setting or {!with_substitution_cross_check}. *)

module For_testing : sig
  val zero_pinned : proj_equation list -> proj_id list
  (** The projections the equations equate directly to [Fixed_idx 0]. *)

  val default_dim_with_proj_id : d:int -> proj_id:int -> dim
  (** An unannotated dimension carrying the literal projection id [proj_id], for tests that
      hand-build projection equations. Literal ids share the namespace projection inference mints
      from 1, so keep them away from the ids a test's own projections mint. No solver site can mint
      one: they tag dimensions with a {!site_tag} instead (gh-ocannl-2630). *)
end
