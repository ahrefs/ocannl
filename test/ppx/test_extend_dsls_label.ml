(* A parameter labelled [label] in an [%%extend_dsls] function (gh-ocannl-2755). The [O] wrapper
   adds its own [?label], the tensor label, so a binding's own one -- optional, defaulted or
   labelled -- is refused at that parameter, naming the binding, rather than expanding to a wrapper
   with two [?label] parameters. A label that merely starts with [label] is accepted. This file is
   only expanded: the refusals would not compile. *)
open Ocannl.Nn_blocks.DSL_modules

[%%extend_dsls
let optional ?label x = x *. x
let defaulted ?(label = [ "a" ]) x = x *. x
let labelled ~label:_ x = x *. x
let accepted ?labels x = x *. x]
