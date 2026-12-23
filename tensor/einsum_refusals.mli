(** What an einsum spec is refused for on its text and captures alone.

    Nothing here takes a shape, so a verdict holds for every application of the spec. A caller that
    has shapes to report passes them in [error_trace], which a refusal attaches and does not read.
    No check writes the inference session: they run before a step is registered, so a refused
    construction taints nothing. *)

open Base
open Einsum_parser

type step = {
  spec : string;  (** The spec as its author wrote it, for messages. *)
  exec : string;  (** The spec as parsed. *)
  captures : string list;  (** The labels of the capture references, in order. *)
  ls_rhs_list : parsed_axis_labels list;
  ls_lhs : parsed_axis_labels;
  block : bool;
      (** Whether the step is a block, whose operands lowering selects by position, rather than an
          einsum, which multiplies them. *)
}
(** An einsum-family step without its shapes. *)

(** {2 The checks of a step} *)

val refuse_invalid_einsum_spec : error_trace:Row.error_trace list -> step -> unit
(** Name clashes, then {!check_capture_labels}, then affine parameters and empty concatenation
    components. *)

val refuse_result_side_padded_window : error_trace:Row.error_trace list -> step -> unit
(** Padded ([=+]) windows in the result slot (gh-ocannl-1550). *)

val refuse_unsized_kernels : step -> unit
(** Kernels of padded windows that nothing in the spec or its captures can size (gh-ocannl-1803). *)

val refuse_meaningless_concats : error_trace:Row.error_trace list -> step -> unit
(** Concatenations with no meaning, whatever the shapes (gh-ocannl-2017). *)

(** {2 Checks elaboration shares} *)

val check_dim_row_var_name_clash :
  spec:string ->
  error_trace:Row.error_trace list ->
  (string, 'dim) Hashtbl.t ->
  (string, 'row) Hashtbl.t ->
  unit

val check_capture_labels :
  spec:string ->
  exec:string ->
  dim_var_env:(string, 'dim) Hashtbl.t ->
  row_var_env:(string, 'row) Hashtbl.t ->
  error_trace:Row.error_trace list ->
  string list ->
  unit
(** Refuses a capture label that is a placeholder or names no variable of the environments. *)

val refuse_empty_concat_component : spec:string -> int -> unit

val affine_parameters :
  spec:string -> axis_spec -> int * string * (int * string * bool) option * int
(** The validated [(stride, over label, (dilation, kernel label, use_padding), offset)] of an
    [Affine_spec]; raises [Invalid_argument] on any other axis. *)
