(* A locally abstract type among the parameters of an [%%extend_dsls] function (gh-ocannl-2653). It
   binds a type, not a value: the [O] wrapper re-binds it among its own parameters and passes no
   argument for it. Before the fix the expansion aborted the ppx with [assert false]. The wrapper
   forwards each value without its annotation: in [shadowed], the outer [tag] of [_before] would
   otherwise be read as the later [(type tag)]. Both sides of the golden are compiled, and the
   wrappers are applied below at different tag types, so the expansion and its call shape are
   checked to type-check. *)
open Ocannl.Nn_blocks.DSL_modules

type tag = int

[%%extend_dsls
let tagged (type a) (_tag : a) x = x *. x
let tagged_unit (type a) (_tag : a) () = 2.0 *. 3.0
let shadowed (_before : tag) (type tag) (_after : tag) x = x *. x]

let _applied_tdsl () =
  DSL_modules.TDSL.O.shadowed 1 'c'
    (DSL_modules.TDSL.O.tagged 'c' (DSL_modules.TDSL.O.tagged_unit 0 ()))

let _applied_ntdsl () =
  DSL_modules.NTDSL.O.shadowed 2 "s"
    (DSL_modules.NTDSL.O.tagged "s" (DSL_modules.NTDSL.O.tagged_unit 0.5 ()))
