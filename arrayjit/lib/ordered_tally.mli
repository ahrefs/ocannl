(** Totals and groups by key, read back in the order the keys were first added. *)

open Base

val tally :
  ('k, 'total) Hashtbl.t ->
  first:('x -> 'total) ->
  combine:('total -> 'x -> 'total) ->
  ('k -> 'x -> unit) * (f:('k -> 'total -> 'r) -> 'r list)
(** An insertion-ordered tally into the empty table given: [add key x] starts [key]'s total at
    [first x] or folds [x] into it with [combine]; [totals ~f] maps [f key total] over the keys in
    first-[add] order, applying [f] from the last key back. *)

val groups : ('k, 'x list) Hashtbl.t -> ('k -> 'x -> unit) * (f:('k -> 'x list -> 'r) -> 'r list)
(** A {!tally} grouping values in their [add] order. *)
