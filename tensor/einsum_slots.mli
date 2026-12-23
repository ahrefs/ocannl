(** Readings of the slots of a parsed einsum spec, with no shapes, no row or dimension variables and
    no session state. *)

open Base
open Einsum_parser

val axis_map_to_dims_bio :
  'a axis_map -> ('a array * 'a array * 'a array) * ('a array * 'a array * 'a array)
(** The values of an axes-keyed map as [(batch, input, output)] arrays: first the axes counted from
    the end, then those counted from the front. Gaps in an incomplete map are filled with an
    arbitrary one of its values. *)

val axis_map_to_dims_index : 'a axis_map -> 'a array
(** The values of an axes-keyed map in the axis order of [Shape.to_dims]; gaps as in
    {!axis_map_to_dims_bio}. *)

val is_placeholder_name : string -> bool
(** Whether the name is one {!anonymize_placeholders} gives: [_] followed by digits. *)

val anonymize_placeholders : parsed_axis_labels list -> parsed_axis_labels list
(** Renames each occurrence of the placeholder [_] in the slots of one spec to a name of its own. *)

val concat_labels : concat_component list -> string list

val slot_names : parsed_axis_labels -> string list * string list
(** The dimension and the row variable names the slot introduces. *)

val concat_component_text : concat_component -> string

val render_affine_axis : axis_spec -> string
(** The axis as the einsum grammar reads it back, for refusal messages. *)
