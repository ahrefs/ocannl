open Base
open Einsum_parser

(** Converts an axes-keyed map into three arrays of values: batch axes, input axes, output axes. If
    the map is incomplete, the result will likely be invalid: gaps in the array are filled with an
    arbitrary one of the provided values. *)
let axis_map_to_dims_bio (type a) (idcs : a axis_map) =
  if Map.is_empty idcs then (([||], [||], [||]), ([||], [||], [||]))
  else
    let witness = snd @@ Map.min_elt_exn idcs in
    let bch_axes, other =
      Map.partition_mapi idcs ~f:(fun ~key:{ in_axes; _ } ~data ->
          if Row.is_batch in_axes then Either.First data else Either.Second data)
    in
    let inp_axes, out_axes =
      Map.partition_mapi other ~f:(fun ~key:{ in_axes; _ } ~data ->
          if Row.is_input in_axes then Either.First data else Either.Second data)
    in
    let make_row axes =
      let back_axes, front_axes =
        Map.to_alist axes
        |> List.partition_map ~f:(fun ({ AxisKey.from_end; pos = i; _ }, v) ->
            if from_end then Either.First (i, v) else Second (i, v))
      in
      let back_size = List.fold back_axes ~init:0 ~f:(fun accu (i, _) -> max i accu) in
      let front_size = List.fold front_axes ~init:0 ~f:(fun accu (i, _) -> max i accu) in
      let back = Array.create ~len:back_size witness in
      let front = Array.create ~len:front_size witness in
      List.iter back_axes ~f:(fun (i, v) -> back.(back_size - i) <- v);
      List.iter front_axes ~f:(fun (i, v) -> front.(i - 1) <- v);
      (back, front)
    in
    let bch, beg_bch = make_row bch_axes in
    let inp, beg_inp = make_row inp_axes in
    let out, beg_out = make_row out_axes in
    ((bch, inp, out), (beg_bch, beg_inp, beg_out))

(** Converts an axes-keyed map into an array of values in the axis order of [Shape.to_dims] (batch,
    output, input). If the map is incomplete, the result might be invalid: gaps in the array are
    filled with an arbitrary one of the provided values. *)
let axis_map_to_dims_index (type a) (idcs : a axis_map) : a array =
  let (bch, inp, out), (beg_bch, beg_inp, beg_out) = axis_map_to_dims_bio idcs in
  Array.concat [ beg_bch; bch; beg_out; out; beg_inp; inp ]

(** A name {!anonymize_placeholders} gives a placeholder: [_] followed by digits. No lexed label has
    this form -- a multichar identifier starts with a letter, a single-char label is one character
    -- so it never meets a user-written label, and a capture naming it is refused
    ([Einsum_refusals.check_capture_labels]). *)
let is_placeholder_name name =
  String.length name > 1
  && Char.equal name.[0] '_'
  && String.for_all (String.drop_prefix name 1) ~f:Char.is_digit

(** The placeholder [_] is not a variable (gh-ocannl-2637): each occurrence is an axis no other axis
    names, so [x ++ "__ => 0"] sums a 2x3 tensor. The parser reads it as [Label "_"], which every
    elaborator keys by name, so all of a spec's placeholders would share one dimension variable.
    Renaming each occurrence to a label of its own ([_1], [_2], ... in slot order; see
    {!is_placeholder_name}) before any elaboration gives it a fresh variable in every environment
    keyed by label -- the constraint elaboration, the projection elaboration and the product-space
    proxy alike. The [given_] lists are rebuilt from the renamed [labels] map by
    {!axis_map_to_dims_bio}, the ordering elaboration itself reads, so the two stay one view of the
    slot. *)
let anonymize_placeholders (slots : parsed_axis_labels list) =
  let counter = ref 0 in
  let anonymize (slot : parsed_axis_labels) =
    if not (Map.exists slot.labels ~f:(function Label "_" -> true | _ -> false)) then slot
    else
      let labels =
        Map.map slot.labels ~f:(function
          | Label "_" ->
              Int.incr counter;
              Label ("_" ^ Int.to_string !counter)
          | axis -> axis)
      in
      let (batch, input, output), (beg_batch, beg_input, beg_output) =
        axis_map_to_dims_bio labels
      in
      {
        slot with
        labels;
        given_batch = Array.to_list batch;
        given_input = Array.to_list input;
        given_output = Array.to_list output;
        given_beg_batch = Array.to_list beg_batch;
        given_beg_input = Array.to_list beg_input;
        given_beg_output = Array.to_list beg_output;
      }
  in
  List.map slots ~f:anonymize

(* Names a slot introduces, independently of dimension construction and solver bookkeeping. *)
let concat_labels components =
  List.filter_map components ~f:(function Concat_label l -> Some l | Concat_size _ -> None)

let slot_names (slot : parsed_axis_labels) =
  let dims =
    List.concat_map (Map.data slot.labels) ~f:(function
      | Label name -> [ name ]
      | Fixed_index _ -> []
      | Affine_spec { over_label; conv; _ } ->
          over_label :: Option.to_list (Option.map conv ~f:(fun c -> c.kernel_label))
      | Concat_spec components -> concat_labels components)
  in
  (dims, List.filter_opt [ slot.bcast_batch; slot.bcast_input; slot.bcast_output ])

let concat_component_text = function Concat_label l -> l | Concat_size n -> Int.to_string n

(** Renders an affine axis spec as the einsum grammar reads it back ([[s*]o[=|<][+off]+[d*]k], or
    [s*o[+off]] without a window), for refusal messages. *)
let render_affine_axis = function
  | Affine_spec { stride; over_label; conv; stride_offset } -> (
      let coeff c = if String.equal c "1" then "" else c ^ "*" in
      let offset = if stride_offset = 0 then "" else "+" ^ Int.to_string stride_offset in
      match conv with
      | None -> [%string "%{stride}*%{over_label}%{offset}"]
      | Some { dilation; kernel_label; use_padding } ->
          let marker = match use_padding with `True -> "=" | `False -> "<" | `Unspecified -> "" in
          [%string
            "%{coeff stride}%{over_label}%{marker}%{offset}+%{coeff dilation}%{kernel_label}"])
  | Label s -> s
  | Fixed_index i -> Int.to_string i
  | Concat_spec components -> String.concat ~sep:"^" (List.map components ~f:concat_component_text)
