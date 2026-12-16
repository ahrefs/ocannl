(** The frontend inference session's module-level state (gh-ocannl-1301, gh-ocannl-903).

    Every module-level value of [Row], [Shape] and [Tensor] that a failed construction can leave
    behind, and that a checkpoint captures and a rewind puts back, is a {!cell} of this module. A
    cell is persistent data replaced on every write, so a capture is a pointer copy.

    {b The serial.} {!serial} counts the writes a failed construction can leave behind. A
    construction compares a {!fingerprint} on exit: one that raises after the session moved taints
    it, one that raises before it does not. A cell's kind, fixed when it is made, decides how its
    writes reach the fingerprint:
    - a {!counted} cell's write through {!set} advances the serial;
    - a {!fingerprinted} cell's write does not, and the fingerprint compares the cell's value
      physically instead, so a write that a scoped restore takes back leaves no trace.

    {!note_mutation} counts a write the session's open work makes outside the cells: to a capture
    reference, or to a node's precision ([Ir.Tnode]'s precision hook).

    {b Boundaries.} The commit of a closure, a rewind, a session reset and a scoped restore write
    the cells without counting: {!restore} puts a {!capture} back, and {!set_at_boundary} writes one
    cell. Both carry the [session_boundary] alert, which the frontend library (the owner of every
    session cell) compiles as an error: only a definition that waives it -- each a commit, a reset,
    a rewind or a scoped restore -- writes uncounted, and every other write goes through {!set}.
    Each frontend module ([Row], [Shape], [Tensor]) groups all of its raw boundaries in one sealed
    [Boundary] submodule declared before its first caller, so later callers in the same file also
    require the waiver and no unalerted binding exists before it.

    What this module cannot hold: session state declared outside it, as a plain [ref] of [Row],
    [Shape] or [Tensor], is neither counted nor captured; and whether a waiving definition really is
    a boundary is the waiver's claim, which review reads. *)

val note_mutation : unit -> unit
(** Counts a write to state the open work holds outside the cells. *)

val serial : unit -> int
(** The number of counted writes so far. It only moves forward: no rewind restores it. *)

type layer
(** The cells one module owns: a {!capture} is per layer. *)

val layer : string -> layer
(** A new layer; its name prefixes its cells' names in {!differences}. *)

type 'a cell

val counted : layer -> string -> 'a -> 'a cell
(** A cell whose every {!set} advances the serial. *)

val fingerprinted : layer -> string -> 'a -> 'a cell
(** A cell whose writes advance no serial: {!mutated_since} compares its value physically. *)

val get : 'a cell -> 'a

val set : 'a cell -> 'a -> unit
(** The session's mutator: writes the cell, first advancing the serial if the cell is counted. *)

type fingerprint

val fingerprint : unit -> fingerprint

val mutated_since : fingerprint -> bool
(** Whether the serial moved, or a fingerprinted cell's value is no longer physically the one the
    fingerprint took. *)

type snapshot
(** The values of every cell of one layer. *)

val capture : layer -> snapshot

val find : snapshot -> 'a cell -> 'a
(** The value the snapshot holds for the cell. Raises [Invalid_argument] for a cell of another
    layer, or one made after the snapshot. *)

val replace : snapshot -> 'a cell -> 'a -> snapshot
(** [replace snapshot cell v] is the snapshot holding [v] for the cell. Raises [Invalid_argument]
    for a cell of another layer, or one made after the snapshot. *)

val differences : snapshot -> string list
(** The names of the snapshot's cells whose current value is not physically the captured one: a
    diagnostic. *)

val restore : snapshot -> unit
[@@alert
  session_boundary
    "an uncounted write to the inference session: only a commit, a reset, a rewind or a scoped \
     restore makes one, waiving this alert where it is defined"]
(** A boundary: puts every cell of the snapshot's layer back, counting nothing. *)

val set_at_boundary : 'a cell -> 'a -> unit
[@@alert
  session_boundary
    "an uncounted write to the inference session: only a commit, a reset, a rewind or a scoped \
     restore makes one, waiving this alert where it is defined"]
(** A boundary's write -- a commit, a reset, a rewind's restore, a scoped restore -- counting
    nothing, fingerprinted or not. *)
