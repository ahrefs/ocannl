(* A parameter labelled [label] in an [%%extend_dsls] function (gh-ocannl-2755). The [O] wrapper
   adds its own [?label], the tensor label, so a binding's own one -- optional, defaulted or
   labelled, also under a type constraint -- is refused at that parameter, naming the binding,
   rather than expanding to a wrapper with two [?label] parameters. A label that merely starts with
   [label] is accepted, and so is a [?label] of the operation the body returns. This file is only
   expanded: the refusals would not compile. *)
open Ocannl.Nn_blocks.DSL_modules

[%%extend_dsls
let optional ?label x = x *. x
let defaulted ?(label = [ "a" ]) x = x *. x
let labelled ~label:_ x = x *. x
let constrained = (fun ?label x -> x *. x : _)
let returned x = fun ?label ?node_label () -> (x *. x) ?label ?node_label ()
let accepted ?labels x = x *. x
let node_label_clash ?node_label x = x *. x]
