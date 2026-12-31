open Ocannl.Nn_blocks.DSL_modules

let counter = ref 2
let exponent = ref 2.0

[%%extend_dsls
let squared x = x **. 2

let counted_power x =
  [%oc
    Stdlib.incr counter;
    x]
  **. Float.of_int !counter

let escaped_power x = x **. [%oc !exponent]

let nested_power x =
  let square = x **. 2 in
  relu (square **. [%oc !exponent])

let power_of_two () = 2.0 **. Float.of_int !counter

(* Expansion only: a pipeline into a function that the definition does not bind goes to a [|>] that
   the DSL does not have (gh-ocannl-3212). Left as written it would call [M.relu] without a word,
   where [relu x] under the same [open] is the DSL's. *)
let piped_open x =
  x
  |>
  let open! M in
  relu

(* So does one into a function that returns a name of the definition in one branch only
   (gh-ocannl-3218). *)
let piped_mixed ~flag x =
  let own a = NTDSL.neg a in
  x |> if flag then own else M.relu]

(* This expansion-only probe leaves the escaped integer for OCaml's float type check. *)
let escaped_integer_initializer source = [%op { w = source **. [%oc 2] }]
