(** The Winograd F(2x2, 3x3) convolution rewrite (gh-ocannl-505): a member of the algebraic-rewrite
    tier over lowered code ({!Rewrites}), gated by the config key [winograd_conv] (default off, on
    in the [approximate] profile, pinned off in [reproducible]).

    A 2-D 3x3 stride-1 convolution lowers to one nest
    [d[.., oh, ow, oc] += a[.., oh + kh, ow + kw, ic] * b[oc, kh, kw, ic]] (the input physically
    padded for a padded conv, so its reads are offset-free). The rewrite replaces that nest with
    two:

    - the kernel transform [U = G b G^T], per reduction and output channel, stored and recomputed
      every call (so a trained kernel's update is always seen);
    - the tile nest, which takes each 2x2 output tile start to finish: the input transform
      [V = B^T a B] of the 4x4 input tile read at [(2 th, 2 tw)], the sixteen per-position
      contractions [M[p, oc] += V[p, ic] * U[ic, p, oc]], and the inverse transform [A^T M A],
      ACCUMULATED into [d], so the zeroing ahead of the original nest (or any prior contents) keeps
      its meaning.

    [V] and [M] live for one tile: no buffer of theirs grows with the batch or the image
    (gh-ocannl-1548). What the tile nest computes is the same under either {!type-order}; the orders
    differ in which loops a backend can run in parallel. Both leave the contraction out of the
    matmul sketches' reach, since they schedule a statement that is one product.

    An odd output extent is covered by Winograd on its even prefix and by the original statement,
    over fresh symbols, on the last row and the last column (disjoint strips). For an even covered
    extent [E] the last tile reads input coordinate [E + 1], exactly the direct form's maximum, so
    the rewrite reads nothing the direct form does not.

    {b Recognition}, on one perfect serial nest with a single [Set] of the form [d = d + x * y]
    (either order, or [fma]): exactly two axes of one operand read [o + k] (unit coefficients,
    offset 0), with [o] a plain output iterator of [d] and [k] a loop over [0..2] that the other
    operand reads plainly; each of those four symbols occurs only there (separability); besides
    them, exactly one output-channel symbol (in [d] and the kernel) and one reduction-channel symbol
    (in the input and the kernel), every other loop a batch axis of [d] and the input, all indices
    plain iterators or fixed; all loops from 0 with positive representable extents
    ([0 <= to_ < max_int]), both output extents at least 2; three distinct single-precision nodes.
    Everything else -- other windows, strides, dilations, padding offsets, precisions, channel rows
    of several axes -- is left alone. [Autotune.detect_conv] answers the scheduling question for the
    same nests but lives above this library (and refuses singleton axes, which this rewrite carries
    through: a batch of one is a fixed index here); [test/operations/winograd_conv] pins the two to
    agree on the eligible sites.

    Only the forward accumulation is rewritten: a conv's data gradient writes at affine indices and
    its weight gradient's "window" is the feature map, so both keep the direct form.

    The transformed-domain arithmetic changes rounding beyond reassociation (the kernel transform
    scales by halves and quarters, the tile transforms add and subtract), so results move within the
    [approximate] tier's tolerance; on inputs whose every partial sum is exactly representable the
    two forms agree bitwise, since every coefficient is dyadic. The rewrite is idempotent, as the
    tier's fixpoint requires: transformed reads index [2 t + i], the contractions have no window,
    and a remainder strip's output loop does not start at 0. *)

type order =
  | Tile_scratch
      (** [for batch, th, tw]: [V] and [M] are [16 * channels] arrays, rewritten whole in every
          tile, so a host thread owns a copy. The loops inside a tile run over channels, for the C
          compiler to vectorize. *)
  | Registers
      (** [for batch, oc, th, tw]: [V] and [M] are sixteen scalars each, with [V] recomputed per
          output channel. [d] is written at [2 th + r, 2 tw + r'], and the GPU annotators spread
          only loops a write is plainly indexed by, so [oc] must be outside the tile loops for
          anything but the batch to be parallel. *)
[@@deriving sexp_of, equal]

val retained : unit -> int
(** What the module's tables hold now, memo buckets and markers alike: a diagnostic. Their entries
    go with their nodes (gh-ocannl-1859). *)

val enabled : unit -> bool
(** Whether the rewrite applies: the programmatic override if one is set, else the config key
    [winograd_conv]. *)

val set_enabled : bool option -> unit
(** Programmatic override of the config key, for experiments and tests; [None] restores the key.
    Takes effect at the next lowering. *)

val minted_role : Tnode.t -> [ `Kernel | `Input | `Product ] option
(** Whether a node is one the rewrite minted -- [U], or one tile's [V] or [M] -- and which. Under
    {!Registers} the tile's nodes only name and type scalar locals. The test is membership among the
    nodes this module minted. *)

val reset : unit -> unit
(** Drops the memoized minted nodes (the tier's session-reset hook; also run ahead of an
    accessibility snapshot). Sibling lowerings of one program mint the same nodes, keyed by the
    whole matched site, which keeps them on one analysis-cache key. *)

val rewrite : order:order -> Low_level.t -> Low_level.t
(** The pass over raw lowered code (no gate: the tier consults {!enabled}). Every eligible conv nest
    is rewritten; a routine without one is returned as is. The minted nodes carry the memory-mode
    provenance ["505:winograd-transform"]. *)

module For_testing : sig
  val subst_idx :
    (Indexing.symbol * Indexing.axis_index) list ->
    Indexing.Index_vec.t ->
    Indexing.Index_vec.t option
  (** [subst_idx m idcs] substitutes [m] affinely into every component of [idcs], returning [None]
      rather than retaining stale indices whenever {!Indexing.subst_affine} declines. *)

  val with_subst_idx_hook :
    ((Indexing.symbol * Indexing.axis_index) list ->
    Indexing.Index_vec.t ->
    Indexing.Index_vec.t option) ->
    f:(unit -> 'a) ->
    'a
  (** Scoped, domain-local fault-injection seam for {!rewrite}'s index substitution step. Restores
      the prior hook on return or exception. *)
end
