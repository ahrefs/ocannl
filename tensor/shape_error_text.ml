open Base

let reserved_id_base = 1 lsl 40

(* The name of the [n]th variable in order of first appearance: [a] .. [z], then [a1] .. [z1], ...
   Shared by the scheme printer and the error printer. *)
let letter_name n =
  let letter = String.make 1 (Char.of_int_exn (Char.to_int 'a' + (n % 26))) in
  if n < 26 then letter else letter ^ Int.to_string (n / 26)

let kind_to_string = function `Batch -> "batch" | `Input -> "input" | `Output -> "output"

let error_to_string_hum ~mismatched_shapes msg trace =
  let names = Hashtbl.create (module String) in
  let n_vars = ref 0 and n_tensors = ref 0 in
  let fresh counter ~mk key =
    Hashtbl.find_or_add names key ~default:(fun () ->
        let n = !counter in
        Int.incr counter;
        mk n)
  in
  let var_id id = fresh n_vars ~mk:(fun n -> "'" ^ letter_name n) ("d" ^ Int.to_string id) in
  let tensor_id id =
    fresh n_tensors ~mk:(fun n -> Int.to_string (n + 1)) ("t" ^ Int.to_string id)
  in
  (* The ids a text spells: a dimension variable [$<id>] (its name, if any, follows as [:<name>]),
     and a tensor of a trace or check, [n<id>] (an unlabeled tensor's name) or [#<id>], whose id
     comes from the reserved range. A session tensor's id stays: it is the user's to look up. A name
     ([in_name]) -- a shape's, a constraint origin's names and operation, a span a message quotes --
     never spells a dimension variable or [#<id>], nor an id other than as [Int.to_string] spells
     it, so a declared name such as [block.$12#1099511627776] or [n01099511627776] stays as written
     (gh-ocannl-2769). A name holds a trace or check tensor as an [n<id>] word, whole or composed
     ([pspace:n<id>], a scheme's [applied to n<id>, x]); such a word is renamed wherever it stands,
     as in solver text, since a name's spelling carries no provenance. *)
  let rename_ids ~in_name s =
    let len = String.length s in
    let buf = Buffer.create len in
    let is_word c = Char.is_alphanum c || Char.equal c '_' || Char.equal c '\'' in
    let rec digits_end j = if j < len && Char.is_digit s.[j] then digits_end (j + 1) else j in
    let rec go i =
      if i < len then
        let c = s.[i] in
        let starts =
          match c with
          | '$' | '#' -> not in_name
          | 'n' -> i = 0 || not (is_word s.[i - 1])
          | _ -> false
        in
        if starts && i + 1 < len && Char.is_digit s.[i + 1] then (
          let j = digits_end (i + 1) in
          let ends_word = j >= len || not (is_word s.[j]) in
          let digits = String.sub s ~pos:(i + 1) ~len:(j - i - 1) in
          (match Int.of_string_opt digits with
          | Some id when in_name && not (String.equal digits (Int.to_string id)) ->
              Buffer.add_substring buf s ~pos:i ~len:(j - i)
          | Some id when Char.equal c '$' -> Buffer.add_string buf (var_id id)
          | Some id when id >= reserved_id_base && ends_word ->
              Buffer.add_char buf c;
              Buffer.add_char buf '\'';
              Buffer.add_string buf (tensor_id id)
          | _ -> Buffer.add_substring buf s ~pos:i ~len:(j - i));
          go j)
        else (
          Buffer.add_char buf c;
          go (i + 1))
    in
    go 0;
    Buffer.contents buf
  in
  let rename_text = rename_ids ~in_name:false and rename_name = rename_ids ~in_name:true in
  (* A message quotes what it names -- a parameter, an einsum spec, a capture label -- so a
     double-quoted span is a name. [Row.format_param_sites] escapes a quote or backslash inside a
     parameter's name, so a backslash escapes the next character; an unmatched quote quotes nothing.
     A name a message interpolates unquoted is read as solver text. *)
  let rename_message s =
    let len = String.length s in
    let buf = Buffer.create len in
    let solver_text ~pos ~until =
      Buffer.add_string buf (rename_text (String.sub s ~pos ~len:(until - pos)))
    in
    (* Just past the closing quote of a span whose contents start at [j]. *)
    let rec closing j =
      if j >= len then None
      else match s.[j] with '"' -> Some (j + 1) | '\\' -> closing (j + 2) | _ -> closing (j + 1)
    in
    let rec go start i =
      if i >= len then solver_text ~pos:start ~until:len
      else if Char.equal s.[i] '"' then (
        match closing (i + 1) with
        | None -> solver_text ~pos:start ~until:len
        | Some j ->
            solver_text ~pos:start ~until:i;
            Buffer.add_char buf '"';
            Buffer.add_string buf (rename_name (String.sub s ~pos:(i + 1) ~len:(j - i - 2)));
            Buffer.add_char buf '"';
            go j j)
      else go start (i + 1)
    in
    go 0 0;
    Buffer.contents buf
  in
  (* Names are given in reading order, so everything below is sequenced: [List.rev_map] applies [f]
     front to back, while OCaml evaluates a list literal's (and [%string]'s) parts back to front. *)
  let map_seq l ~f = List.rev (List.rev_map l ~f) in
  let concat_seq ~sep l ~f = String.concat ~sep (map_seq l ~f) in
  let pair f a b =
    let a = f a in
    (a, f b)
  in
  let dim_var v = rename_text (Row.dim_to_string Row.Axis_size (Var v)) in
  let dim = Row.dim_to_string ~var_to_string:dim_var Row.Axis_size in
  let row_var v =
    fresh n_vars ~mk:(fun n -> "'" ^ letter_name n) ("r" ^ Int.to_string (Row.row_var_id v))
  in
  let row (r : Row.t) =
    let beg = map_seq r.beg_dims ~f:dim in
    let middle =
      match r.bcast with Row.Row_var v -> [ ".." ^ row_var v ^ ".." ] | Broadcastable -> []
    in
    match beg @ middle @ map_seq r.dims ~f:dim with
    | [] -> "()"
    | items -> String.concat ~sep:"," items
  in
  let total = function
    | Row.Num_elems n -> Int.to_string n
    | Range_elems { lo; hi } -> [%string "%{lo#Int}..%{hi#Int}"]
    | Strided_var { coeff; var; denom; round_up } ->
        let coeff =
          if Utils.is_safe_val coeff then Int.to_string (Utils.safe_force coeff) else "?"
        in
        let div = if round_up then "/^" else "/" in
        [%string "%{coeff}*%{dim_var var}%{div}%{denom#Int}"]
  in
  let row_constraint = function
    | Row.Unconstrained -> "unconstrained"
    | Total_elems { numerator; divided_by; keep_axis = _ } ->
        let numerator = total numerator in
        let divisor = concat_seq ~sep:"" divided_by ~f:(fun v -> "/" ^ dim_var v) in
        [%string "%{numerator}%{divisor} elements"]
    | Exact dims -> "exactly " ^ concat_seq ~sep:"," dims ~f:dim
  in
  let relation f a op b origin =
    let a, b = pair f a b in
    ([%string "%{a} %{op} %{b}"], origin)
  in
  let constraint_ (c : Row.constraint_) =
    match c with
    | Dim_eq { d1; d2; origin } -> relation dim d1 "=" d2 origin
    | Dim_size { dim = d; size; origin; _ } -> (dim d ^ " has size " ^ Int.to_string size, origin)
    | Row_eq { r1; r2; origin } -> relation row r1 "=" r2 origin
    | Dim_ineq { res; opnd; from_ = _; origin } -> relation dim res "⊑" opnd origin
    | Row_ineq { res; opnd; origin } -> relation row res "⊑" opnd origin
    | Dim_constr { d; constr; origin } ->
        let constr =
          match constr with
          | Unconstrained_dim -> "unconstrained"
          | At_least_dim { d_min = n; _ } -> [%string ">= %{n#Int}"]
        in
        (dim d ^ " " ^ constr, origin)
    | Rows_constr { r; constr; origin } ->
        let rows = concat_seq ~sep:" ^ " (Row.row_group_to_list r) ~f:row in
        ([%string "%{rows} has %{row_constraint constr}"], origin)
    | Terminal_dim (_, d, origin) -> ("terminal axis " ^ dim d, origin)
    | Terminal_row (_, r, origin) -> ("terminal row " ^ row r, origin)
    | Shape_row (r, origin) -> ("row " ^ row r, origin)
  in
  let origin (o : Row.constraint_origin) =
    let name n = if String.is_empty n then "_" else rename_name n in
    let lhs, rhs = pair name o.lhs_name o.rhs_name in
    let op = Option.value_map o.operation ~default:"" ~f:(fun op -> ": " ^ rename_name op) in
    [%string
      "%{lhs} (%{kind_to_string o.lhs_kind}) with %{rhs} (%{kind_to_string o.rhs_kind})%{op}"]
  in
  let shape (sh : Shape_display.view) =
    let name = rename_name sh.debug_name in
    let b = row sh.batch in
    let i = row sh.input in
    let o = row sh.output in
    [%string "%{name}: %{b}|%{i}->%{o}"]
  in
  (* The sizes in conflict first, then the shapes, then the constraint and where it came from. *)
  let rank = function
    | Row.Dim_mismatch _ | Row.Row_mismatch _ | Row.Index_mismatch _ -> 0
    | Row.Constraint_failed _ | Row.Rows_constr_failed _ -> 2
    | other -> if Option.is_some (mismatched_shapes other) then 1 else 3
  in
  let ordered = List.stable_sort trace ~compare:(fun a b -> Int.compare (rank a) (rank b)) in
  let header = rename_message msg in
  let lines =
    map_seq ordered ~f:(function
      | Row.Dim_mismatch [ d ] -> [ "the axis: " ^ dim d ]
      | Row.Dim_mismatch ds -> [ "conflicting sizes: " ^ concat_seq ~sep:" vs " ds ~f:dim ]
      | Row.Row_mismatch [ r ] -> [ "the row: " ^ row r ]
      | Row.Row_mismatch rs -> [ "conflicting rows: " ^ concat_seq ~sep:" vs " rs ~f:row ]
      | Row.Index_mismatch idcs ->
          [
            "conflicting indices: "
            ^ concat_seq ~sep:" vs " idcs ~f:(fun i ->
                rename_text (Sexp.to_string (Ir.Indexing.sexp_of_axis_index i)));
          ]
      | Row.Constraint_failed c ->
          let text, origins = constraint_ c in
          ("failed constraint: " ^ text) :: map_seq origins ~f:(fun o -> "  from " ^ origin o)
      | Row.Rows_constr_failed { constr } ->
          [ "failed row constraint: the rows have " ^ row_constraint constr ]
      | other -> (
          match mismatched_shapes other with
          | Some shapes -> map_seq shapes ~f:(fun sh -> "shape of " ^ shape sh)
          | None -> [ rename_text (Sexp.to_string_hum (Row.sexp_of_error_trace other)) ]))
    |> List.concat
  in
  String.concat ~sep:"\n" (header :: List.map lines ~f:(fun l -> "  " ^ l))

let shape_error_full_sexp () =
  Utils.get_global_flag ~default:false ~arg_name:"shape_error_full_sexp"

let register_printers ~mismatched_shapes ~sexp_of_error_trace =
  let error_to_string_hum = error_to_string_hum ~mismatched_shapes in
  Sexplib0.Sexp_conv.Exn_converter.add [%extension_constructor Row.Shape_error] (function
    | Row.Shape_error (msg, trace) -> (
        let full () =
          Sexp.List
            [
              Sexp.Atom "lib/shape.ml.Shape_error";
              sexp_of_string msg;
              sexp_of_list sexp_of_error_trace trace;
            ]
        in
        match if shape_error_full_sexp () then None else Some (error_to_string_hum msg trace) with
        | None -> full ()
        | Some text ->
            Sexp.List
              (Sexp.Atom "Shape_error"
              :: List.map (String.split_lines text) ~f:(fun l -> Sexp.Atom (String.strip l)))
        | exception _ -> full ())
    | _ -> assert false);
  (* What the toplevel prints for an uncaught exception, and [Printexc.to_string]: registered after
     Base's sexp printer, so tried first. *)
  Stdlib.Printexc.register_printer (function
    | Row.Shape_error (msg, trace) -> (
        try
          if shape_error_full_sexp () then None
          else Some ("Shape_error: " ^ error_to_string_hum msg trace)
        with _ -> None)
    | _ -> None)
