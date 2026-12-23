(** The text of a [Row.Shape_error], and the exception printers that show it (gh-ocannl-1799).

    [Shape.t] is defined above this module, so a caller says how to read the shapes a trace entry
    carries: [mismatched_shapes] is [None] on an entry that carries none. *)

open Base

val reserved_id_base : int
(** See [Shape.reserved_id_base]. *)

val letter_name : int -> string
(** The name of the [n]th variable in order of first appearance, without its quote. *)

val error_to_string_hum :
  mismatched_shapes:(Row.error_trace -> Shape_display.view list option) ->
  string ->
  Row.error_trace list ->
  string
(** See [Shape.error_to_string_hum]. *)

val register_printers :
  mismatched_shapes:(Row.error_trace -> Shape_display.view list option) ->
  sexp_of_error_trace:(Row.error_trace -> Sexp.t) ->
  unit
(** Installs the sexp converter and the [Printexc] printer of [Row.Shape_error]. [Shape] calls it
    when it is initialized: a call, unlike a top-level effect here, keeps this module linked.
    [sexp_of_error_trace] renders the full trace under [shape_error_full_sexp=true]. *)
