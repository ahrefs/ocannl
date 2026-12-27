open Base
open Ll_ir

val scope_purity_violation : t -> string option
(** gh-ocannl-584: the predicate form of {!validate_scope_bodies} — [None] when every [Local_scope]
    body in [llc] is pure, else a description of the first violation. [hoist_cross_statement_cse]
    uses it to guard its own precondition (it is the one pass that can move an effect out of a
    scope, so an impure body reaching it would be laundered past the codegen gate); tests use it to
    assert that a body was left where it was. *)

val validate_scope_bodies : t -> unit
(** gh-ocannl-584: enforces the scope-purity contract stated at {!Ll_ir.scalar_t.Local_scope} — a
    scope body's only effect is on the locals it owns (its own scope id, plus ids [Declare_local]d
    lexically within it). Raises [Invalid_argument] on anything else inside a [Local_scope] body at
    any nesting depth: a tensor-node write ([Set], [Set_from_vec], [Set_dynamic], [Zero_out],
    [Tile_mma]), a [Set_local] of a sibling or enclosing scope's local, a [Workgroup_barrier], or a
    [Staged_compilation]. Applied at both ends of the pipeline — {!Low_level.optimize} on the way in
    (before a pass can launder a violation out of any body) and [C_syntax.compile_proc] on the way
    out. The raw analysis entry points {!Low_level.analyze_proc} / {!Low_level.specialize_proc}
    deliberately do not validate, being the probes that must stay conservative on IR they may not
    trust. The optimization pipeline satisfies the contract by construction. *)

val unbound_local_violation : ?emission:Access_fold.emission -> t -> string option
(** gh-ocannl-1973: the predicate form of {!validate_local_binders} — [None] when every scope local
    the rendered code accesses has a binder, else a description of the first access without one,
    naming the local, the access, and the scope body it sits in with that scope's
    {!Ll_ir.scope_mint}. [emission] (gh-ocannl-2213): the backend's scope emission order, under
    which an explicit declaration must precede its accesses in the order the code renders, hoisted
    definitions included, and a conditional definition's declarations are seen only inside its [if];
    without it, a declaration inside a hoisted definition counts as preceding every access outside
    it. *)

val validate_local_binders : ?site:string -> ?emission:Access_fold.emission -> t -> unit
(** gh-ocannl-1973: every [Get_local] and [Set_local] the code renders names a local the routine
    binds SOMEWHERE — by a [Local_scope] of that {!Ll_ir.type-scope_id} (the whole id, as codegen
    spells it), a [Declare_local], or a [Scan_loop]'s carried pair. Raises [Invalid_argument],
    prefixed with [site], on the first access that names none: the local a pass stranded by removing
    or renaming its binder, which would otherwise surface as the backend compiler's undeclared
    identifier.

    Under [emission] (the tree that renders), a [Local_scope] binder serves only the accesses that
    its statement and every scope body enclosing it enclose too (gh-ocannl-2258, gh-ocannl-2743: the
    renderer declares it inside those C blocks, so a sibling statement cannot read it); a
    [Declare_local] or scan-carried one must also be lexically visible and precede the access
    (gh-ocannl-2050, gh-ocannl-2100). It never checks that a [Local_scope] definition is emitted
    ahead of the access: that order belongs to [C_syntax.pp_local_defs], and a rule second-guessing
    it rejects valid pipeline output (gh-ocannl-584 review rounds 4-5). A projection's discarded
    operand is skipped on both sides, as the renderer skips it. Applied by [C_syntax.compile_proc]
    on the way out, where every pass and schedule transform has run and a as-written routine arrives
    too. *)

val unguarded_read_violation :
  ?inline_single_assignments:bool ->
  ?static_indices:Indexing.static_symbol list ->
  t ->
  string option
(** gh-ocannl-2258: the predicate form of {!validate_guarded_reads} -- [None] when every tensor read
    the loop ranges can place outside its node sits under an index guard that protects it where it
    renders, else a description of the first one, naming the node, the axis and its interval, the
    scope bodies it sits in and the construct each runs unprotected in. [inline_single_assignments]
    (default [false]): judge a single-assignment scope no [Get_local] reads as its value where it
    stands, as [C_syntax.collapse_exact_scopes] may render it -- the view of the tree ahead of the
    collapse, which [optimize_proc]'s entry gate reads; the exit gate reads the collapsed tree. *)

val validate_guarded_reads :
  ?site:string ->
  ?inline_single_assignments:bool ->
  ?static_indices:Indexing.static_symbol list ->
  t ->
  unit
(** gh-ocannl-2258: the invariant [speculable_select]'s blends and [C_syntax]'s gate hoisting rely
    on: lowering emits a read that can leave its node only under an index guard of its own -- an
    [If] or a [Where] arm whose condition tests an index and reads no scope local, or, for an inline
    read, any select or gated operator whose condition mentions an index (it never blends, so it
    short-circuits on every backend). A gate guards no definition (its definitions no select holds
    render ahead of its test), and a value condition guards nothing (a backend may blend it). Out of
    range is proved over the loop ranges and declared static ranges against the node's buffer
    extent, never presumed; protection is structural (a guard is not checked to imply the range).
    Raises [Invalid_argument], prefixed with [site]. Applied at both ends of the pipeline, like
    {!validate_scope_bodies}. The full boundary is at the implementation. *)

val local_reads : t -> int list
(** The distinct scope locals a statement reads when rendered, by [scope_id], ascending: at any
    depth (including [Local_scope] bodies, dead loops, gated operands, [Tile_mma] fallbacks, and
    [Scan_loop] carried inits and rotations), locals bound inside the statement included, and a
    projection's discarded operand excluded — [C_syntax.pp_scalar] never renders the discarded
    operand, so a dependency it does not have could reverse a valid emission order. *)

(** gh-ocannl-2213: the order a statement's scope definitions are emitted in, in one place for the
    renderer and the analyses. [C_syntax.pp_local_defs] renders {!Scope_order.val-plan} of the
    entries its [pp_scalar] collects; [Access_fold]'s [Emitted] mode walks the order of
    {!Scope_order.val-plan} of the entries {!Scope_order.entries} derives from the IR. The two
    derivations meet the same backend facts through an {!Scope_order.oracle}, and the renderer
    asserts on every statement it renders that they agree ([C_syntax.pp_local_defs]' consistency
    check), so they cannot drift silently.

    The emission order (gh-ocannl-2145, gh-ocannl-1895): the unconditional definitions, ascending by
    scope id except that a definition follows the sibling definitions its body reads; then the
    conditional ones' zero-initialized declarations, ascending; then the conditional bodies in one
    such dependency order, consecutive ones under the same conditions sharing one [if]. A definition
    runs under the disjunction of the conditions of its occurrences, of the reads of its local at
    operand position and, to a fixpoint, of the definitions reading it.

    The renderer partitions its conditions by their rendered tests ({!Scope_order.val-plan}'s
    [same]); the derivation keys them by IR, and the renderer's check holds the two to one partition
    ({!Scope_order.same_plan}). The IR key: the condition and the precision it renders at for a
    short-circuiting [Where] ({!Scope_order.key.Select}); the operator, its first operand, the
    precision that operand renders at and the operator's evaluation precision for a short-circuiting
    gate ({!Scope_order.key.Gate}, whose test is that the second operand matters: at an integer
    compute precision the operand renders at the integer precision and the test at a float one).
    Float constants compare by their bits. Two conditions keyed alike are one value: a condition
    reads no scope local (the [cond_defs] rule of {!Scope_order.arms}), and the bodies run before it
    write only their own locals. *)
module Scope_order : sig
  type key =
    | Select of { cond : scalar_t; prec : Ops.prec; unconverted : bool }
        (** [unconverted]: a float-valued operator condition at an integer compute precision, which
            [C_syntax]'s [integer_op] renders as it stands where the float path converts it to
            [prec]; any other renders alike on both paths. *)
    | Gate of { op : Ops.binop; prec : Ops.prec; first : scalar_t; first_prec : Ops.prec }

  val equal_key : ?comp_prec:(Ops.prec -> Ops.prec) -> key -> key -> bool
  (** Normalize heterogeneous operand annotations through the backend's [comp_prec] (identity by
      default). Projection-discarded operands are ignored; [Round_read] keeps its exact target. *)

  type 'p lit = { key : key; holds : bool; anywhere : bool; payload : 'p }
  (** One condition an occurrence is evaluated under: [holds] in the then-arm, not in the else-arm.
      [anywhere]: the condition can be evaluated in any iteration -- it reads no memory and no
      local, and divides nothing. [payload] is the caller's (the renderer's rendered test); equality
      ignores it. *)

  type ('p, 'd) entry = { scope : int; guard : 'p lit list; def : 'd option }
  (** A scope's definition ([def = Some _]) or, with [def = None], a read of its local at operand
      position, under [guard], outermost first. *)

  val evaluable_anywhere : scalar_t -> bool

  val arms :
    key:key ->
    payload:'p ->
    v1:scalar_t ->
    cond_defs:('p, 'd) entry list ->
    ('p, 'd) entry list ->
    ('p, 'd) entry list ->
    ('p, 'd) entry list
  (** The entries of a short-circuiting [Where]'s arms, under its condition [v1] (keyed [key]),
      whose own entries are [cond_defs]. A condition reading a scope local guards nothing: the arms
      keep only their conditions evaluable anywhere. *)

  val gate :
    key:key ->
    payload:(unit -> 'p) ->
    v1:scalar_t ->
    cond_defs:('p, 'd) entry list ->
    ('p, 'd) entry list ->
    ('p, 'd) entry list
  (** The entries of a short-circuiting gate's second operand: its definitions that run under a
      [Where]'s condition keep that condition behind the gate's test. *)

  type ('p, 'd) plan = {
    unconditional : (int * 'd) list;  (** In emission order. *)
    conditional : (int * 'd) list;  (** Ascending: the order of their zeroed declarations. *)
    groups : ('p lit list list * (int * 'd) list) list;
        (** In emission order: each group's conditions (a disjunction of conjunctions) and its
            definitions. *)
  }

  val plan :
    ?same:('p lit -> 'p lit -> bool) ->
    reads:('d -> int list) ->
    ('p, 'd) entry list ->
    ('p, 'd) plan
  (** [same] (default: equal {!type-key}s, polarity aside) tells which literals test one condition.
      The renderer passes equality of their rendered tests: what it emits is then partitioned by
      what it spells, and {!same_plan} checks the IR-keyed derivation against it. *)

  val same_plan :
    ?same_a:('p lit -> 'p lit -> bool) ->
    ?same_b:('q lit -> 'q lit -> bool) ->
    ('p, 'd) plan ->
    ('q, 'e) plan ->
    bool
  (** Equal orders, placements and declaration orders, and groups of the same shape and polarities
      whose literals are one condition under [same_a] exactly where they are under [same_b]. *)

  type oracle = {
    short_circuits : prec:Ops.prec -> scalar_t -> bool;
        (** Whether a [Where] or a [Relu_gate] / [Satur01_gate] node rendered at [prec]
            short-circuits rather than blending its arms (the renderer's [blend_for]); [true] at
            every integer precision. *)
    comp_prec : Ops.prec -> Ops.prec;
    int_math_prec : Ops.prec;
        (** The float precision a float-valued subexpression at an integer compute precision is
            computed in. *)
    root_precs : t -> Ops.prec list;
        (** The precision each scalar of a rendering unit renders at, in [Access_fold]'s root order:
            a [Set_dynamic]'s index, then its value. *)
  }
  (** The backend facts the emission order reads: [C_syntax]'s [scope_order_oracle]. *)

  val entries : oracle -> Ops.prec -> scalar_t -> (unit, int list Lazy.t) entry list
  (** The entries of a scalar rendered at a precision: the renderer's own descent. *)

  val derived_plan : oracle -> (Ops.prec * scalar_t) list -> (unit, int list Lazy.t) plan

  val emission : oracle -> Access_fold.emission
  (** [Access_fold]'s [Emitted] mode under [oracle]. *)
end

module For_low_level : sig
  val scope_purity_violation_scalar : scalar_t -> string option
end
