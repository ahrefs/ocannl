open Base
open Einsum_parser
open Einsum_slots

type step = {
  spec : string;
  exec : string;
  captures : string list;
  ls_rhs_list : parsed_axis_labels list;
  ls_lhs : parsed_axis_labels;
  block : bool;
}

let check_dim_row_var_name_clash ~spec ~error_trace dim_var_env row_var_env =
  Hashtbl.iter_keys dim_var_env ~f:(fun name ->
      if Hashtbl.mem row_var_env name then
        raise
        @@ Row.Shape_error
             ( "Name '" ^ name
               ^ "' is used as both a dimension variable and a row variable in spec: " ^ spec,
               error_trace ))

let refuse_empty_concat_component ~spec n =
  if n <= 0 then
    raise
    @@ Row.Shape_error
         ( [%string
             "einsum spec %{spec}: a concatenation component of size %{n#Int} is empty; drop it \
              from the concatenation"],
           [] )

(** Refuses an affine axis whose constant offset reaches past the axis's extent (gh-ocannl-1618), in
    any slot of an einsum spec. Shape inference sizes an affine axis without its offset
    ([stride * n] without a window, [stride * (n - 1) +] the dilated kernel extent for an unpadded
    window), so the offset is in bounds only below the stride and without an unpadded window.
    Unrefused, such a spec would run: on the result side the out-of-extent cells would be silently
    dropped, on an operand they would be read past the extent, and a stride-1 offset would die with
    an internal projection error. A padded ([=+]) operand window keeps its offset: the padding
    absorbs it. *)
let refuse_out_of_extent_offset ~spec ~stride ~stride_offset ~(conv : bool option) ~axis =
  let refuse reason =
    raise
    @@ Row.Shape_error
         ( [%string
             "affine axis `%{Lazy.force axis}` in einsum spec \"%{spec}\" has offset \
              %{stride_offset#Int}, which %{reason}"],
           [] )
  in
  match conv with
  | None when stride_offset >= stride ->
      refuse
        [%string
          "is not smaller than its stride %{stride#Int}: the axis's extent is stride * n for an \
           extent n of the strided label, so the last positions would fall outside it. Write an \
           offset below the stride; to shift by whole strides, slice or pad the tensor separately."]
  | Some false when stride_offset > 0 ->
      refuse
        "an unpadded (<+) window cannot take: its extent, stride * (n - 1) + the dilated kernel \
         extent, has no room for an offset, so the last kernel positions would fall outside it. \
         Drop the offset, and slice or pad the tensor separately to shift it."
  | None | Some _ -> ()

(** Refuses a stride or a dilation below 1 (gh-ocannl-1657), invariants [Row.Affine] documents.
    Unrefused, a zero dilation would run ([o=+0*k] multiplies one cell by every kernel tap) or die
    in the dimension solver ([o<+0*k], an [Invalid_argument] dividing by zero). Integer literals in
    the grammar are nonnegative, but a stride or a dilation spelled by an identifier under [%op] and
    [%cd] takes its runtime value. *)
let refuse_nonpositive_coefficient ~spec ~axis ~what value =
  if value < 1 then
    raise
    @@ Row.Shape_error
         ( [%string
             "affine axis `%{Lazy.force axis}` in einsum spec \"%{spec}\" has %{what} \
              %{value#Int}, which must be at least 1: at 0 every position of its label would map \
              to the same cell"],
           [] )

(** Pure validation of a parsed affine axis, shared by registration preflight and elaboration. Do
    not create rows or variables here: their bookkeeping mutates the inference session. *)
let affine_parameters ~spec axis_spec =
  match axis_spec with
  | Affine_spec { stride; over_label; conv; stride_offset } ->
      let axis = lazy (render_affine_axis axis_spec) in
      let stride_int =
        try Int.of_string stride
        with _ -> failwith ("Invalid stride value (expected integer): " ^ stride)
      in
      refuse_nonpositive_coefficient ~spec ~axis ~what:"stride" stride_int;
      let conv =
        Option.map conv ~f:(fun { dilation; kernel_label; use_padding } ->
            let dilation_int =
              try Int.of_string dilation
              with _ -> failwith ("Invalid dilation value (expected integer): " ^ dilation)
            in
            refuse_nonpositive_coefficient ~spec ~axis ~what:"dilation" dilation_int;
            let use_padding_bool =
              match use_padding with
              | `True -> true
              | `False -> false
              | `Unspecified ->
                  failwith
                    "use_padding must be specified in convolution spec (use = for true, < for \
                     false)"
            in
            (dilation_int, kernel_label, use_padding_bool))
      in
      refuse_out_of_extent_offset ~spec ~stride:stride_int ~stride_offset
        ~conv:(Option.map conv ~f:(fun (_, _, padding) -> padding))
        ~axis;
      (stride_int, over_label, conv, stride_offset)
  | Label _ | Fixed_index _ | Concat_spec _ -> invalid_arg "affine_parameters: not an affine axis"

let refuse_invalid_axis_spec ~spec = function
  | Affine_spec _ as axis -> ignore (affine_parameters ~spec axis)
  | Concat_spec components ->
      List.iter components ~f:(function
        | Concat_size n -> refuse_empty_concat_component ~spec n
        | Concat_label _ -> ())
  | Label _ | Fixed_index _ -> ()

(** The hint for a capture label a single-char spec split (gh-ocannl-2092): there every character is
    an axis of its own -- a label, or a digit's fixed index -- so a multi-letter label is never one
    of the spec's labels. The test is on the spec's labels, not on its mode: callers can pass a
    comma-rendered spec whose source mode is no longer known here. A label with a character the spec
    does not hold gets no hint. The ppx checks literal captures against their source spec. *)
let split_capture_label_hint ~spec ~dim_var_env label =
  let is_axis c =
    if Char.is_digit c then String.mem spec c else Hashtbl.mem dim_var_env (String.of_char c)
  in
  if
    String.length label > 1
    && String.for_all label ~f:is_axis
    && String.exists label ~f:(fun c -> not (Char.is_digit c))
  then
    "; hint: the spec has an axis for each character of `" ^ label ^ "`"
    ^ Einsum_parser.multichar_note ~what:"capture label" ~written:(label ^ ",")
  else ""

(* Check the whole capture list before binding any reference. Also used by the read-only spec
   preflight, whose environments contain names only. *)
let check_capture_labels ~spec ~exec ~dim_var_env ~row_var_env ~error_trace captures =
  List.iter captures ~f:(fun label ->
      if is_placeholder_name label then
        raise
        @@ Row.Shape_error
             ( [%string
                 "Capture label \"%{label}\" is a reserved placeholder name, not a variable, for \
                  spec: %{spec}"],
               error_trace )
      else if not (Hashtbl.mem dim_var_env label || Hashtbl.mem row_var_env label) then
        if String.equal label "_" then
          raise
          @@ Row.Shape_error
               ( [%string
                   "Capture label \"_\" is a placeholder, not a variable (each _ is an axis of its \
                    own), for spec: %{spec}"],
                 error_trace )
        else
          raise
          @@ Row.Shape_error
               ( "Variable " ^ label ^ " not found in environments for spec: " ^ spec
                 ^ split_capture_label_hint ~spec:exec ~dim_var_env label,
                 error_trace ))

(* Read parsed axes only: check names, affine parameters and empty concat components without
   building rows, which would itself write the solver's used-in-spec and safe-to-guess sets. No
   capture may be bound until all labels pass. *)
let refuse_invalid_einsum_spec ~error_trace { spec; exec; captures; ls_rhs_list; ls_lhs; block = _ }
    =
  let dim_var_env = Hashtbl.create (module String) in
  let row_var_env = Hashtbl.create (module String) in
  List.iter (ls_rhs_list @ [ ls_lhs ]) ~f:(fun slot ->
      let dims, rows = slot_names slot in
      List.iter dims ~f:(fun name -> Hashtbl.set dim_var_env ~key:name ~data:());
      List.iter rows ~f:(fun name -> Hashtbl.set row_var_env ~key:name ~data:()));
  check_dim_row_var_name_clash ~spec ~error_trace dim_var_env row_var_env;
  check_capture_labels ~spec ~exec ~dim_var_env ~row_var_env ~error_trace captures;
  List.iter (ls_rhs_list @ [ ls_lhs ]) ~f:(fun slot ->
      Map.iter slot.labels ~f:(refuse_invalid_axis_spec ~spec))

(** Refuses a padded ([=+]) window in the result slot of an einsum spec (gh-ocannl-1550). A padded
    window on the result would be a padded transposed convolution: the result's index is the affine
    combination, so its projection is never iterated, and projection inference has no semantics for
    it. The check is structural over the parsed result slot (every kind and position of its [labels]
    map) and runs from [Shape.propagate_shapes], before shape inference writes anything, so a
    refusal leaves the session untainted (gh-ocannl-2042). Operand-side padded windows, unpadded
    ([<+]) and stride-only result axes are unaffected; the backward of an operand-side padded window
    reuses the forward's projections and never comes here with a reversed spec. The message gives
    the two-step recipe (gh-ocannl-1619): the full transposed convolution, then a crop by a slice of
    a concatenated axis (gh-ocannl-1656), executed against PyTorch's [ConvTranspose1d] semantics in
    [test/einsum/result_side_affine_forms.ml]. *)
let refuse_result_side_padded_window ~error_trace { spec; ls_lhs; _ } =
  Map.iter ls_lhs.labels ~f:(function
    | Affine_spec { conv = Some { use_padding = `True; _ }; _ } as axis ->
        let window = render_affine_axis axis in
        raise
        @@ Row.Shape_error
             ( [%string
                 "result-side padded window `%{window}` in einsum spec \"%{spec}\" is not \
                  supported: a padded (=+) window on the result is a padded transposed \
                  convolution, which OCANNL does not implement in one step. Build it in two: the \
                  full transposed convolution, with the result-side window unpadded (<+; its \
                  result extent is stride*(n-1) + the dilated kernel extent for an operand extent \
                  n), then a crop of `padding` cells at its start and `padding - output_padding` \
                  at its end (PyTorch's ConvTranspose arguments), written as a slice of a \
                  concatenated axis: \"s, p^o^q => s, o\" with the components p = padding and q = \
                  padding - output_padding captured and set (Shape.set_dim), or written as integer \
                  components (\"s, 2^o^1 => s, o\"); when output_padding > padding, slice only the \
                  start and pad the end with the output_padding - padding extra zero cells by a \
                  replacement (\"s, a => s, a^r\"); see docs/syntax_extensions.md. With stride 1, \
                  dilation 1 and an odd kernel size, the padded window on an operand with the \
                  kernel reversed (e.g. \"s, o=+k; k => s, o\") is the same map in one step."],
               error_trace )
    | Label _ | Fixed_index _ | Affine_spec _ | Concat_spec _ -> ())

(** The kernels of [spec] that projection derivation can never size (gh-ocannl-1803): those that
    occur only as the kernel of a padded window and are bound by none of [captures]. Each derivation
    re-reads the spec with fresh variables ([Shape.get_inequalities]), and [Row.unify_dim] drops a
    padded window's kernel, so such a kernel has a size only if the label occurs some other way (a
    plain axis, an [over], a concatenation component, an unpadded window's kernel) or a capture
    reference's solved value reaches it ([Shape.bind_delayed_vars_to_envs]). Any capture counts, set
    or not: it may be set later. The answer reads no shape, so it holds for every application. Only
    operand windows count: a result-side padded window is {!refuse_result_side_padded_window}'s to
    refuse, whatever its kernel. *)
let unsized_padded_kernels { ls_rhs_list; ls_lhs; captures; _ } =
  let operand_axes = List.concat_map ls_rhs_list ~f:(fun ls -> Map.data ls.labels) in
  let axes = Map.data ls_lhs.labels @ operand_axes in
  let sizing =
    List.concat_map axes ~f:(function
      | Label l -> [ l ]
      | Fixed_index _ -> []
      | Affine_spec { over_label; conv = None | Some { use_padding = `True; _ }; _ } ->
          [ over_label ]
      | Affine_spec { over_label; conv = Some { kernel_label; _ }; _ } ->
          [ over_label; kernel_label ]
      | Concat_spec components -> concat_labels components)
    @ captures
  in
  List.filter_map operand_axes ~f:(function
    | Affine_spec { conv = Some { kernel_label; use_padding = `True; _ }; _ }
      when not (List.mem sizing kernel_label ~equal:String.equal) ->
        Some kernel_label
    | _ -> None)
  |> List.dedup_and_sort ~compare:String.compare

(* What projection derivation would refuse at every closure (gh-ocannl-1803). *)
let refuse_unsized_kernels step =
  Option.iter
    (List.hd (unsized_padded_kernels step))
    ~f:(fun name ->
      let v = Row.get_var ~name () in
      raise @@ Row_proj.unsized_kernel_error ~spec:step.spec ~use_padding:true v (Row.Var v))

(** The concatenations of a spec that have no meaning, whatever the shapes (gh-ocannl-2017). A
    concatenated axis is one axis of alternatives: a position lies in one segment, and an integer
    component is a segment the spec skips. Refused before anything is written, like
    [refuse_unsized_kernels], and from the spec, not the rows: closure sums a concatenated axis
    away, so a check on them would see a different program for a closed operand than for an open
    one.

    - One tensor's axes needing two components of a concatenation: no position has both, so
      lowering's segment blocks reach that access for none of them, at any extent but 1.
    - One tensor's axes needing two alternatives of a fused product component ([a^b; a^c => b, c],
      gh-ocannl-2198): concatenations sharing labels form connected components across the whole
      spec, so [b] and [c] cannot be selected together either.
    - A result concatenation no component of which an operand names: nothing says what its segments
      hold. Iterated like a plain axis, every cell would take the reduced operand, against what the
      components say everywhere else ([2^b => 2^b] skips the [2]). An operand concatenation no
      component of which the result names is a reduction over every cell, and stays.
    - A concatenation listing one component twice ([a => a^a], [a^b^a => a^b]): a segment is one
      range of positions with one index, so lowering would read or write one copy only, at the last
      copy's offset, silently (gh-ocannl-2087). A tensor repeated along an axis is that tensor
      passed once per copy, under distinct components. Integer components are distinct skipped
      segments, and may repeat.
    - One tensor's concatenated axes sharing a component but not the same concatenation
      ([a^b, a^c => a], [a^b, b^a => a^b], gh-ocannl-2167): the shared symbol fuses the two
      concatenations into one product component of alternatives, so lowering reaches only the blocks
      where both axes are in the shared segment, their diagonal, dropping the off-diagonal blocks
      silently. The same concatenation on two axes ([a^b, a^b => a^b]) is that axis's plain
      diagonal, like [aa => a], and stays; so does a component shared with a plain axis
      ([a^b, b => b], a slice's diagonal) or with another tensor.
    - Block operands out of the order of the segments they fill: an operand of a width-1 segment
      indexes at [Fixed_idx 0] and names no segment, so the lowering of a block selects its operand
      by position (in [Assignments]), and two swapped width-1 operands would swap silently. Other
      einsums multiply their operands, which may share a segment. *)
let refuse_meaningless_concats ~error_trace { spec; ls_rhs_list; ls_lhs; block; _ } =
  let refuse msg =
    raise @@ Row.Shape_error ([%string "einsum spec \"%{spec}\": %{msg}"], error_trace)
  in
  let axes_of (ls : parsed_axis_labels) = Map.data ls.labels in
  let outside_concats axes =
    List.concat_map axes ~f:(function
      | Label l -> [ l ]
      | Affine_spec { over_label; conv; _ } ->
          over_label
          :: Option.value_map conv ~default:[] ~f:(fun { kernel_label; _ } -> [ kernel_label ])
      | Fixed_index _ | Concat_spec _ -> [])
    |> List.dedup_and_sort ~compare:String.compare
  in
  let in_concats axes =
    List.concat_map axes ~f:(function
      | Concat_spec components -> concat_labels components
      | Label _ | Fixed_index _ | Affine_spec _ -> [])
  in
  let concats axes =
    List.filter_map axes ~f:(function Concat_spec components -> Some components | _ -> None)
  in
  let concat_text components =
    String.concat ~sep:"^" (List.map components ~f:concat_component_text)
  in
  let slots = List.map (ls_lhs :: ls_rhs_list) ~f:axes_of in
  List.iter (List.concat_map slots ~f:concats) ~f:(fun components ->
      Option.iter
        (List.find_a_dup (in_concats [ Concat_spec components ]) ~compare:String.compare)
        ~f:(fun label ->
          refuse
            [%string
              "the component %{label} appears twice in the concatenated axis %{concat_text \
               components}, but a segment is one range of positions with one index, so only one of \
               its copies would be read or written. To repeat a tensor along an axis, pass it once \
               per copy under distinct components: (x, x) ++^ \"a; b => a^b\""]));
  (* A slot's axes in the order the spec writes them, so the message names the concatenations as
     written: batch, input, output, and within a kind the axes counted from the front, then those
     counted from the end, the last one last. *)
  let in_spec_order (ls : parsed_axis_labels) =
    Map.to_alist ls.labels
    |> List.sort ~compare:(fun ((k1 : AxisKey.t), _) ((k2 : AxisKey.t), _) ->
        let rank (k : AxisKey.t) = (k.from_end, if k.from_end then -k.pos else k.pos) in
        match AxisKey.compare_kind k1.in_axes k2.in_axes with
        | 0 -> [%compare: bool * int] (rank k1) (rank k2)
        | c -> c)
    |> List.map ~f:snd
  in
  List.iter (ls_lhs :: ls_rhs_list) ~f:(fun ls ->
      let rec check = function
        | [] -> ()
        | components :: rest ->
            List.iter rest ~f:(fun other ->
                let same c c' =
                  match (c, c') with
                  | Concat_label l, Concat_label l' -> String.equal l l'
                  | Concat_size n, Concat_size n' -> n = n'
                  | Concat_label _, Concat_size _ | Concat_size _, Concat_label _ -> false
                in
                if not (List.equal same components other) then
                  let labels = in_concats [ Concat_spec other ] in
                  Option.iter
                    (List.find
                       (in_concats [ Concat_spec components ])
                       ~f:(List.mem labels ~equal:String.equal))
                    ~f:(fun label ->
                      refuse
                        [%string
                          "the component %{label} names segments of two different concatenated \
                           axes of one tensor, %{concat_text components} and %{concat_text other}, \
                           so only the blocks where both axes are in segment %{label} would be \
                           reached (their diagonal), and the two concatenations would become one \
                           set of alternatives. On one tensor, a component may repeat only with \
                           its whole concatenation (a^b, a^b => a^b is its diagonal, like aa => \
                           a). For the diagonal of two segments, extract them under distinct \
                           labels first: x ++ \"a^b, d^c => a, d\", then ++ \"aa => a\""]));
            check rest
      in
      check (concats (in_spec_order ls)));
  let result_axes = axes_of ls_lhs in
  let operands = List.map ls_rhs_list ~f:axes_of in
  List.iter (List.concat_map slots ~f:concats) ~f:(fun components ->
      let labels = in_concats [ Concat_spec components ] in
      List.iter slots ~f:(fun axes ->
          match List.filter (outside_concats axes) ~f:(List.mem labels ~equal:String.equal) with
          | first :: second :: _ ->
              refuse
                [%string
                  "one tensor's axes need both %{first} and %{second}, components of the same \
                   concatenation %{concat_text components}, but a position of that axis lies in \
                   one segment, so no position has both and the operation would compute nothing. \
                   Name one component per tensor (x ++ \"a^b => a\" takes a segment; (x, y) ++^ \
                   \"a; b => a^b\" joins two)"]
          | _ -> ()));
  (* Keep the per-concatenation check above for its more specific diagnostic; the fused check
     subsumes its refusals. Concatenations sharing a label, even transitively and across slots,
     select alternatives of one product component. Integer segments have no symbols and join
     nothing. The accumulated components are disjoint, so a new concatenation merges every one it
     meets. *)
  let product_components =
    List.fold (List.concat_map slots ~f:concats) ~init:[] ~f:(fun fused components ->
        let labels = in_concats [ Concat_spec components ] in
        let touching, separate =
          List.partition_tf fused ~f:(fun other ->
              List.exists labels ~f:(List.mem other ~equal:String.equal))
        in
        let merged = List.dedup_and_sort (labels @ List.concat touching) ~compare:String.compare in
        if List.is_empty merged then separate else merged :: separate)
  in
  List.iter product_components ~f:(fun labels ->
      List.iter slots ~f:(fun axes ->
          match List.filter (outside_concats axes) ~f:(List.mem labels ~equal:String.equal) with
          | first :: second :: _ ->
              let component = String.concat ~sep:", " labels in
              refuse
                [%string
                  "one tensor's axes need both %{first} and %{second}, alternatives of the fused \
                   product component {%{component}}. Concatenations sharing labels select one \
                   alternative of that component, so no position has both and the operation would \
                   compute nothing. Name one alternative per tensor"]
          | _ -> ()));
  let operand_labels =
    List.concat_map operands ~f:(fun axes -> outside_concats axes @ in_concats axes)
  in
  let result_concats = concats result_axes in
  List.iter result_concats ~f:(fun components ->
      if
        not
          (List.exists
             (in_concats [ Concat_spec components ])
             ~f:(List.mem operand_labels ~equal:String.equal))
      then
        let text = concat_text components in
        refuse
          [%string
            "no operand names a component of the concatenated result axis %{text}, so nothing says \
             what its segments hold. To write part of the axis, name the segment (a => 2^a^3 \
             writes a between two skipped segments); to repeat a reduced operand in every cell, \
             use a plain axis and size it (x ++ \"a => b\" [\"b\"], then Shape.set_dim b 5)"]);
  match (block, result_concats) with
  | true, [ components ] when List.length components = List.length operands ->
      let position label =
        List.findi components ~f:(fun _ c ->
            match c with Concat_label l -> String.equal l label | Concat_size _ -> false)
        |> Option.map ~f:fst
      in
      let filled =
        List.filter_map operands ~f:(fun axes ->
            match
              List.filter_map
                (List.dedup_and_sort ~compare:String.compare
                   (outside_concats axes @ in_concats axes))
                ~f:position
            with
            | [ position ] -> Some position
            | _ -> None)
      in
      if not (List.is_sorted filled ~compare:Int.compare) then
        let text = concat_text components in
        refuse
          [%string
            "the operands are not in the order of the segments of the concatenated result axis \
             %{text}. List them in that order: (y, x) ++^ \"a; b => a^b\" rather than (x, y) ++^ \
             \"b; a => a^b\""]
  | _ -> ()
