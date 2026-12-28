open Base

module Make (Read : sig
  type t

  val dims : t -> int array

  val fold_as_float :
    ?padding:Ops.axis_padding array ->
    init:'acc ->
    f:('acc -> int array -> float -> 'acc) ->
    t ->
    'acc

  val get_as_float : ?padding:Ops.axis_padding array -> t -> int array -> float

  val int_dims_to_string :
    ?with_axis_numbers:bool -> ?padding:Ops.axis_padding array -> int array -> string
end) =
struct
  open Read

  let concise_float ~prec v =
    (* The C99 standard requires at least two digits for the exponent, but the leading zero is a
       waste of space. Also handles e+0. String-based approach to avoid rounding issues I noticed on
       Windows. *)
    let s = Printf.sprintf "%.*e" (prec + 3) v in
    let s = Str.global_replace (Str.regexp "[0-9][0-9][0-9]e") "e" s in
    let s = Str.global_replace (Str.regexp "e[+-]0+$") "" s in
    let s = Str.global_replace (Str.regexp "e\\([+-]\\)0+\\([1-9]\\)") "e\\1\\2" s in
    s

  let render_array ?(brief = false) ?(prefix = "") ?(entries_per_axis = 4) ?(labels = [||]) ~indices
      arr =
    let module B = PrintBox in
    let dims = dims arr in
    let has_nan = fold_as_float ~init:false ~f:(fun has_nan _ v -> has_nan || Float.is_nan v) arr in
    let has_inf =
      fold_as_float ~init:false ~f:(fun has_inf _ v -> has_inf || Float.(v = infinity)) arr
    in
    let has_neg_inf =
      fold_as_float ~init:false
        ~f:(fun has_neg_inf _ v -> has_neg_inf || Float.(v = neg_infinity))
        arr
    in
    let header =
      prefix
      ^ (if has_nan || has_inf || has_neg_inf then " includes" else "")
      ^ (if has_nan then " NaN" else "")
      ^ (if has_inf then " pos. inf." else "")
      ^ if has_neg_inf then " neg. inf." else ""
    in
    if Array.is_empty dims then
      B.vlist ~bars:false
        [
          B.text header;
          B.line
            ("scalar "
            ^ concise_float ~prec:Utils.settings.print_decimals_precision (get_as_float arr [||]));
        ]
    else
      let indices = Array.copy indices in
      let entries_per_axis =
        if entries_per_axis % 2 = 0 then entries_per_axis + 1 else entries_per_axis
      in
      let var_indices =
        Array.filter_mapi indices ~f:(fun i d -> if d <= -1 then Some (5 + d, i) else None)
      in
      let extra_indices =
        [| (0, -1); (1, -1); (2, -1); (3, -1); (4, -1) |]
        |> Array.filter
             ~f:(Fn.non @@ Array.mem var_indices ~equal:(fun (a, _) (b, _) -> Int.equal a b))
      in
      let var_indices = Array.append extra_indices var_indices in
      Array.sort ~compare:(fun (a, _) (b, _) -> Int.compare a b) var_indices;
      let var_indices = Array.map ~f:snd @@ var_indices in
      let ind0, ind1, ind2, ind3, ind4 =
        match var_indices with
        | [| ind0; ind1; ind2; ind3; ind4 |] -> (ind0, ind1, ind2, ind3, ind4)
        | _ -> raise @@ Utils.User_error "render: indices should contain at most 5 negative numbers"
      in
      let labels = Array.map labels ~f:(fun l -> if String.is_empty l then "" else l ^ "=") in
      let entries_per_axis = (entries_per_axis / 2 * 2) + 1 in
      let size0 = if ind0 = -1 then 1 else min dims.(ind0) entries_per_axis in
      let size1 = if ind1 = -1 then 1 else min dims.(ind1) entries_per_axis in
      let size2 = if ind2 = -1 then 1 else min dims.(ind2) entries_per_axis in
      let size3 = if ind3 = -1 then 1 else min dims.(ind3) entries_per_axis in
      let size4 = if ind4 = -1 then 1 else min dims.(ind4) entries_per_axis in
      let no_label ind = Array.length labels <= ind in
      let label0 = if ind0 = -1 || no_label ind0 then "" else labels.(ind0) in
      let label1 = if ind1 = -1 || no_label ind1 then "" else labels.(ind1) in
      let label2 = if ind2 = -1 || no_label ind2 then "" else labels.(ind2) in
      let label3 = if ind3 = -1 || no_label ind3 then "" else labels.(ind3) in
      let label4 = if ind4 = -1 || no_label ind4 then "" else labels.(ind4) in
      (* FIXME: handle ellipsis. *)
      let halfpoint = (entries_per_axis / 2) + 1 in
      let expand i ~ind =
        if dims.(ind) <= entries_per_axis then i
        else if i < halfpoint then i
        else dims.(ind) - entries_per_axis + i
      in
      let update_indices v i j k l =
        if ind0 <> -1 then indices.(ind0) <- expand v ~ind:ind0;
        if ind1 <> -1 then indices.(ind1) <- expand i ~ind:ind1;
        if ind2 <> -1 then indices.(ind2) <- expand j ~ind:ind2;
        if ind3 <> -1 then indices.(ind3) <- expand k ~ind:ind3;
        if ind4 <> -1 then indices.(ind4) <- expand l ~ind:ind4
      in
      let elide_for i ~ind = ind >= 0 && dims.(ind) > entries_per_axis && i + 1 = halfpoint in
      let is_ellipsis () = Array.existsi indices ~f:(fun ind i -> elide_for i ~ind) in
      let inner_grid v i j =
        B.init_grid ~bars:false ~line:size3 ~col:size4 (fun ~line ~col ->
            update_indices v i j line col;
            try
              B.hpad 1 @@ B.line
              @@
              if is_ellipsis () then "..."
              else
                concise_float ~prec:Utils.settings.print_decimals_precision
                  (get_as_float arr indices)
            with Invalid_argument _ ->
              failwith
                [%string
                  "Invalid indices: %{int_dims_to_string indices} into array: \
                   %{(int_dims_to_string dims)}"])
      in
      let tag ?pos label ind =
        if ind = -1 then ""
        else
          match pos with
          | Some pos when elide_for pos ~ind -> "~~~~~"
          | Some pos when pos >= 0 ->
              Int.to_string (expand pos ~ind) ^ " @ " ^ label ^ Int.to_string ind
          | _ -> "axis " ^ label ^ Int.to_string ind
      in
      let nlines = if brief then size1 else size1 + 1 in
      let ncols = if brief then size2 else size2 + 1 in
      let outer_grid v =
        (if brief then Fn.id else B.frame ~stretch:false)
        @@ B.init_grid ~bars:true ~line:nlines ~col:ncols (fun ~line ~col ->
            if (not brief) && line = 0 && col = 0 then
              B.lines @@ List.filter ~f:(Fn.non String.is_empty) @@ [ tag ~pos:v label0 ind0 ]
            else if (not brief) && line = 0 then
              B.lines
              @@ List.filter ~f:(Fn.non String.is_empty)
              @@ [ tag ~pos:(col - 1) label2 ind2; tag label4 ind4 ]
            else if (not brief) && col = 0 then
              B.lines
              @@ List.filter ~f:(Fn.non String.is_empty)
              @@ [ tag ~pos:(line - 1) label1 ind1; tag label3 ind3 ]
            else
              let nline = if brief then line else line - 1 in
              let ncol = if brief then col else col - 1 in
              if elide_for ncol ~ind:ind2 || elide_for nline ~ind:ind1 then B.hpad 1 @@ B.line "..."
              else inner_grid v nline ncol)
      in
      let screens =
        B.init_grid ~bars:true ~line:size0 ~col:1 (fun ~line ~col:_ ->
            if elide_for line ~ind:ind0 then B.hpad 1 @@ B.line "..." else outer_grid line)
      in
      (if brief then Fn.id else B.frame ~stretch:false)
      @@ B.vlist ~bars:false [ B.text header; screens ]

  let to_doc ?prefix ?entries_per_axis ?labels ~indices arr =
    let box = render_array ?prefix ?entries_per_axis ?labels ~indices arr in
    PPrint.(separate hardline @@ lines (PrintBox_text.to_string box))

  let to_doc_inline ~num_batch_axes ~num_output_axes ~num_input_axes ?axes_spec arr =
    let dims = dims arr in
    let num_all_axes = num_batch_axes + num_output_axes + num_input_axes in
    let open PPrint in
    let ind = Array.copy dims in
    let spec_doc =
      match axes_spec with None -> empty | Some spec -> dquotes (string spec) ^^ space
    in
    let rec loop axis =
      let sep =
        if axis < num_batch_axes then string ";"
        else if axis < num_batch_axes + num_output_axes then string ";"
        else string ","
      in
      let open_delim =
        if axis < num_batch_axes then string "[|"
        else if axis < num_batch_axes + num_output_axes then string "["
        else if axis = num_batch_axes + num_output_axes then empty
        else string "("
      in
      let close_delim =
        if axis < num_batch_axes then string "|]"
        else if axis < num_batch_axes + num_output_axes then string "]"
        else if axis = num_batch_axes + num_output_axes then empty
        else string ")"
      in
      if axis = num_all_axes then
        string
          (Printf.sprintf "%.*f" Utils.settings.print_decimals_precision (get_as_float arr ind))
      else
        group
          (open_delim
          ^^ nest 2
               (break 1
               ^^ separate_map
                    (break 1 ^^ sep ^^ space)
                    (fun i ->
                      ind.(axis) <- i;
                      loop (axis + 1))
                    (List.init dims.(axis) ~f:(fun i -> i)))
          ^^ break 1 ^^ close_delim)
    in
    spec_doc ^^ loop 0
end
