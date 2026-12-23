(** How a shape is shown to a person: its text, and which axes a tensor printout spreads. *)

type view = { debug_name : string; batch : Row.t; input : Row.t; output : Row.t }
(** What display reads of a [Shape.t], which is defined above this module. *)

val to_string_hum : ?style:Row.print_style -> view -> string

val default_display_indices : view -> int array
(** One entry per axis, in the order of [Shape.to_dims]: [-1] to [-5] assign the axis to a dimension
    of the printout, [0] shows its first position. Raises [Utils.User_error] on a shape with an open
    row. *)
