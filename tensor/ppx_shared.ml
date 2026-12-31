open Base
open Ppxlib

(* {1 Coupling to ppxlib's selected AST}

   ppxlib parses with the compiler's own parser and then migrates to its SELECTED ast, which is
   Astlib.Ast_502 for every ppxlib this project permits. Where a shape is fixed, the four ppx
   modules state it as a quotation -- %expr lhs, %expr [%e? _] :: [%e? _], %expr [], %expr [||],
   %expr (), %pat? (), %expr [%oc [%e? e]] -- because metaquot is regenerated for whichever ast is
   selected and so cannot go stale. Write any new fixed shape that way.

   What is left names constructors, and this is the map of it, so that raising the ppxlib bound in
   [dune-project] is a known quantity rather than a discovery. Measured against Ast_503..Ast_506,
   which are the candidates a selection move can land on:

   - {b Literal values} ([Pconst_string], [Pconst_float], [Pconst_integer], [Pconst_char]) -- about
   fifty occurrences, mostly in [ppx_cd] and [ppx_op]. {b Moves at Ast_503}, where [constant] stops
   being a flat variant and becomes [{ pconst_desc; pconst_loc }]; the payloads themselves are
   unchanged. Not expressible: a quotation pins one literal, and there is no way to write "any
   string literal, and give me its text", which is what these arms need; [Ast_pattern.estring] says
   it but raises on an attributed node rather than declining to match (see [string_literal] below).
   Reads that stand alone are funnelled through [string_literal] and [string_of_constant]; the rest
   sit inside quotation-shaped arms in [ppx_cd]/[ppx_op]. Per-site fix: [Pconst_X (..)] becomes [{
   pconst_desc = Pconst_X (..); _ }]. Mechanical.

   - {b Tuple payloads} ([Pexp_tuple], [Ppat_tuple]) -- about fifteen occurrences. {b Moves at
   Ast_504}, which adds labelled tuples: [Pexp_tuple of (string option * expression) list] and
   [Ppat_tuple of (string option * pattern) list * closed_flag]. Not expressible: all but one bind a
   variable-length element list, and no quotation states one. Construction already goes through
   [Ast_builder.Default.pexp_tuple] where it can ([pat2expr]). Per-site fix: pair each element with
   [None] -- and decide, per site, whether a labelled tuple should be accepted as an axis container
   or refused. That is a design question, not a rename.

   - {b [Pexp_open] and [Pexp_letmodule]} -- ten occurrences. {b Moves at Ast_505}, which deletes
   both: [let open M in e] and [let module M = .. in e] become [Pexp_struct_item (Pstr_open
   ../Pstr_module .., e)]. Not expressible: the arms match a binder and rebuild it around a
   translated body, and neither a quotation nor a builder states "the body of whatever binder this
   is". This is the one residue class whose fix is a restructure rather than a rename;
   lukstafi/ocannl-staging#408 met the same deletion from the compiler side, in [Cache_dir_scan].

   - {b "Any node of this kind" tests} -- [Pexp_ident _], [Pexp_array _], [Pexp_apply (fn, args)],
   [Pexp_record (..)], [Pexp_function (..)], [Pstr_value], [Ppat_var] and friends. A quotation pins
   a shape; it cannot say "any identifier" or "an array of any length". These are coupling to a grep
   and not to a version: every one of them is byte-identical from Ast_502 through Ast_506,
   [Pexp_function]'s [params * constraint * body] triple included. *)

let rec collect_list accu = function
  | [%expr [%e? hd] :: [%e? tl]] -> collect_list (hd :: accu) tl
  | [%expr []] -> List.rev accu
  | expr ->
      let error_expr =
        Ast_builder.Default.pexp_extension ~loc:expr.pexp_loc
        @@ Location.error_extensionf ~loc:expr.pexp_loc
             "Arrayjit: expected a list literal, cannot parse a non-literal list value"
      in
      List.rev (error_expr :: accu)

let dim_spec_to_string = function
  | `Input_dims (dim, _) -> "input (tuple) of dim " ^ Int.to_string dim
  | `Output_dims (dim, _) -> "output (list) of dim " ^ Int.to_string dim
  | `Batch_dims (dim, _) -> "batch (array) of dim " ^ Int.to_string dim

(* Extract a tensor-literal axis-label basis from a type annotation: only a bare type-constructor
   name (e.g. [rgb], [heads]) is a label; anything else (qualified / parameterised / arrow / tuple /
   variant) is not, and the annotation is ignored. *)
let axis_basis_of_type (typ : core_type) : string option =
  match typ.ptyp_desc with Ptyp_constr ({ txt = Lident b; _ }, []) -> Some b | _ -> None

(* Reads of a literal outside the quotation-shaped arms of [ppx_cd] and [ppx_op] go through the two
   helpers below, so that ppxlib moving its selected AST off [Astlib.Ast_502] -- where [constant]
   stops being a flat variant and becomes a record [{ pconst_desc; pconst_loc }], from [Ast_503] on
   -- costs these two definitions rather than every call site.

   [Ast_pattern.estring] would say "a string literal" without naming a constructor at all, but its
   generated combinators assert the node carries no attributes and RAISE when it does, where a plain
   match simply does not select the arm. That would turn several friendly "expected a string
   literal" error extensions into hard failures, so it is declined here. *)
let string_literal expr =
  match expr.pexp_desc with Pexp_constant (Pconst_string (s, _, _)) -> Some s | _ -> None

let string_of_constant = function
  | Pconst_string (s, _, _) | Pconst_integer (s, _) | Pconst_float (s, _) -> s
  | Pconst_char c -> Char.to_string c

let ndarray_constant expr =
  let loc = expr.pexp_loc in
  (* Traverse the backbone of the ndarray to collect the dimensions and any per-axis basis labels. A
     [(container : tag)] type-annotation labels that axis's dimension basis: [([…] : rgb)] for an
     output (list) axis, [((…) : feat)] for an input (tuple) axis, [([|…|] : batch)] for a batch
     (array) axis. [?basis] carries the label of the container currently being matched. *)
  let rec loop_dims ?basis accu = function
    | { pexp_desc = Pexp_constraint (inner, typ); _ } ->
        loop_dims ?basis:(axis_basis_of_type typ) accu inner
    | { pexp_desc = Pexp_tuple (exp :: _ as exps); _ } ->
        loop_dims (`Input_dims (List.length exps, basis) :: accu) exp
    | { pexp_desc = Pexp_array (exp :: _ as exps); _ } ->
        loop_dims (`Batch_dims (List.length exps, basis) :: accu) exp
    | { pexp_desc = Pexp_tuple []; _ } -> `Input_dims (0, basis) :: accu
    | [%expr [||]] -> `Batch_dims (0, basis) :: accu
    | [%expr [%e? _] :: [%e? _]] as expr -> (
        let exps = collect_list [] expr in
        match exps with
        | exp :: _ -> loop_dims (`Output_dims (List.length exps, basis) :: accu) exp
        | [] -> `Output_dims (0, basis) :: accu)
    | _ -> accu
  in
  let dims_spec = Array.of_list_rev @@ loop_dims [] expr in
  let open Ast_builder.Default in
  let rec loop_values depth accu expr =
    (* See through an axis-label type-annotation to the container it wraps. *)
    match expr with
    | { pexp_desc = Pexp_constraint (inner, _); _ } -> loop_values depth accu inner
    | _ -> (
        if depth >= Array.length dims_spec then
          match expr with
          | { pexp_desc = Pexp_constant (Pconst_float _); _ } -> expr :: accu
          | { pexp_desc = Pexp_constant (Pconst_integer _); _ } ->
              [%expr Stdlib.Float.of_int [%e expr]] :: accu
          | { pexp_desc = Pexp_tuple _; pexp_loc = loc; _ } ->
              (pexp_extension ~loc
              @@ Location.error_extensionf ~loc
                   "Arrayjit: ndarray literal found input axis (tuple), expected number")
              :: accu
          | { pexp_desc = Pexp_array _; pexp_loc = loc; _ } ->
              (pexp_extension ~loc
              @@ Location.error_extensionf ~loc
                   "Arrayjit: ndarray literal found batch axis (array), expected number")
              :: accu
          | [%expr [%e? _] :: [%e? _]] ->
              (pexp_extension ~loc
              @@ Location.error_extensionf ~loc
                   "Arrayjit: ndarray literal found output axis (list), expected number")
              :: accu
          | expr -> expr :: accu (* it either computes a number, or becomes a type error *)
        else
          match expr with
          | { pexp_desc = Pexp_tuple exps; _ } -> (
              match dims_spec.(depth) with
              | `Input_dims (dim, _) when dim = List.length exps ->
                  List.fold_left exps ~init:accu ~f:(loop_values @@ (depth + 1))
              | dim_spec ->
                  (pexp_extension ~loc
                  @@ Location.error_extensionf ~loc
                       "Arrayjit: ndarray literal axis mismatch, got %s, expected %s"
                       (dim_spec_to_string @@ `Input_dims (List.length exps, None))
                       (dim_spec_to_string dim_spec))
                  :: accu)
          | { pexp_desc = Pexp_array exps; _ } -> (
              match dims_spec.(depth) with
              | `Batch_dims (dim, _) when dim = List.length exps ->
                  List.fold_left exps ~init:accu ~f:(loop_values @@ (depth + 1))
              | dim_spec ->
                  (pexp_extension ~loc
                  @@ Location.error_extensionf ~loc
                       "Arrayjit: ndarray literal axis mismatch, got %s, expected %s"
                       (dim_spec_to_string @@ `Batch_dims (List.length exps, None))
                       (dim_spec_to_string dim_spec))
                  :: accu)
          | [%expr [%e? _] :: [%e? _]] -> (
              let exps = collect_list [] expr in
              match dims_spec.(depth) with
              | `Output_dims (dim, _) when dim = List.length exps ->
                  List.fold_left exps ~init:accu ~f:(loop_values @@ (depth + 1))
              | dim_spec ->
                  (pexp_extension ~loc
                  @@ Location.error_extensionf ~loc
                       "Arrayjit: ndarray literal axis mismatch, got %s, expected %s"
                       (dim_spec_to_string @@ `Output_dims (List.length exps, None))
                       (dim_spec_to_string dim_spec))
                  :: accu)
          | { pexp_loc = loc; _ } ->
              (pexp_extension ~loc
              @@ Location.error_extensionf ~loc
                   "Arrayjit: ndarray literal: expected an axis (tuple, list or array)")
              :: accu)
  in
  let result = loop_values 0 [] expr in
  let values = { expr with pexp_desc = Pexp_array (List.rev result) } in
  (* Each kind's axes are returned as [(dim_expr, basis option)] pairs (outer-to-inner order). *)
  let batch_dims, output_dims, input_dims =
    Array.fold dims_spec ~init:([], [], [])
      ~f:(fun (batch_dims, output_dims, input_dims) -> function
      | `Input_dims (dim, basis) -> (batch_dims, output_dims, (eint ~loc dim, basis) :: input_dims)
      | `Output_dims (dim, basis) -> (batch_dims, (eint ~loc dim, basis) :: output_dims, input_dims)
      | `Batch_dims (dim, basis) -> ((eint ~loc dim, basis) :: batch_dims, output_dims, input_dims))
  in
  (values, List.rev batch_dims, List.rev output_dims, List.rev input_dims)

(* ASCII OCaml value identifier: lowercase or [_] start (excluding the wildcard [_]), followed by
   alphanumeric, [_] or ['], and not an OCaml keyword ([Ppxlib.Keyword] tracks Ast_502; OCaml >= 5.3
   also reserves [effect]). Only these can be bound by [pvar] and referenced by [evar] in user code
   (gh-ocannl-2714). *)
let is_ocaml_value_ident s =
  String.length s > 0
  && (not (String.equal s "_"))
  && (Char.is_lowercase s.[0] || Char.equal s.[0] '_')
  && String.for_all s ~f:(fun c -> Char.is_alphanum c || Char.equal c '_' || Char.equal c '\'')
  && not (Ppxlib.Keyword.is_keyword s || String.equal s "effect")

let is_int_literal s =
  try
    ignore (Int.of_string s);
    true
  with _ -> false

(** Convert an einsum spec string to an OCaml expression that constructs the runtime string.

    This function parses the einsum spec using the Einsum_parser, then reconstructs a runtime string
    expression, handling:
    - stride and dilation values: if they look like integer literals, emit them directly; otherwise
      emit [Stdlib.Int.to_string identifier] to convert at runtime
    - use_padding: if unspecified (legacy syntax), emit [if use_padding then "=" else "<"] to read
      the value from [Row.use_padding] at runtime

    Example: ["stride*x=+k; y => z"] where [stride] is a variable, generates an expression that
    evaluates to e.g. ["2*x=+k; y => z"] if [stride = 2]. *)
let rebuild_einsum_spec ~loc str_input =
  let open Ast_builder.Default in
  let open Einsum_parser in
  let exception Invalid_coefficient of string * string in
  let int_value_expr ~kind s =
    if is_int_literal s then estring ~loc s
    else if is_ocaml_value_ident s then
      [%expr Stdlib.Int.to_string [%e pexp_ident ~loc (Located.mk ~loc (Lident s))]]
    else raise (Invalid_coefficient (kind, s))
  in
  (* Convert use_padding_spec to a string expression *)
  let use_padding_expr = function
    | `True -> estring ~loc "="
    | `False -> estring ~loc "<"
    | `Unspecified -> [%expr if use_padding then "=" else "<"]
  in
  (* Convert a conv_spec to string segments *)
  let conv_to_segments conv =
    let dilation_expr = int_value_expr ~kind:"dilation" conv.dilation in
    let padding_expr = use_padding_expr conv.use_padding in
    if String.equal conv.dilation "1" then
      [ padding_expr; estring ~loc "+"; estring ~loc conv.kernel_label ]
    else
      [
        padding_expr;
        estring ~loc "+";
        dilation_expr;
        estring ~loc "*";
        estring ~loc conv.kernel_label;
      ]
  in
  (* Convert axis_spec to string segments *)
  let axis_spec_to_segments spec =
    match spec with
    | Label s -> [ estring ~loc s ]
    | Fixed_index i -> [ estring ~loc (Int.to_string i) ]
    | Affine_spec { stride; over_label; conv; stride_offset } ->
        let stride_expr = int_value_expr ~kind:"stride" stride in
        (* The grammar reads the offset between the use_padding marker and the window ([2*o<+1+k]),
           and needs the stride written on a window-less offset form ([1*i+1]: a bare [i+1] does not
           parse) (gh-ocannl-1618). *)
        let base_segments =
          if String.equal stride "1" && (Option.is_some conv || stride_offset = 0) then
            [ estring ~loc over_label ]
          else [ stride_expr; estring ~loc "*"; estring ~loc over_label ]
        in
        let offset_segments =
          if stride_offset = 0 then []
          else [ estring ~loc "+"; estring ~loc (Int.to_string stride_offset) ]
        in
        let marker_segments, window_segments =
          match conv with
          | None -> ([], [])
          | Some c -> (
              match conv_to_segments c with
              | marker :: window -> ([ marker ], window)
              | [] -> ([], []))
        in
        base_segments @ marker_segments @ offset_segments @ window_segments
    | Concat_spec components ->
        (* Join components with " ^ " separator *)
        List.concat_mapi components ~f:(fun i component ->
            let prefix = if i > 0 then [ estring ~loc " ^ " ] else [] in
            let text =
              match component with Concat_label l -> l | Concat_size n -> Int.to_string n
            in
            prefix @ [ estring ~loc text ])
  in
  (* Convert a list of axis_spec to segments with comma separators *)
  let axes_to_segments axes =
    List.concat_mapi axes ~f:(fun i spec ->
        let prefix = if i > 0 then [ estring ~loc ", " ] else [] in
        prefix @ axis_spec_to_segments spec)
  in
  (* Convert a row (bcast, given, given_beg) to segments *)
  let row_to_segments ~kind bcast given_beg given =
    let bcast_segment =
      match bcast with
      | None ->
          (* Preserve a closed non-default split when substituting runtime strides. *)
          let default =
            if String.equal kind "batch" then List.is_empty given else List.is_empty given_beg
          in
          if default then [] else [ estring ~loc "~" ]
      | Some s ->
          if String.equal s ("..." ^ kind) then [ estring ~loc "..." ]
          else [ estring ~loc ".."; estring ~loc s; estring ~loc ".." ]
    in
    let beg_segments = axes_to_segments given_beg in
    let end_segments = axes_to_segments given in
    let comma_before_bcast =
      if List.is_empty beg_segments || List.is_empty bcast_segment then []
      else [ estring ~loc ", " ]
    in
    let comma_after_bcast =
      if List.is_empty bcast_segment || List.is_empty end_segments then []
      else [ estring ~loc ", " ]
    in
    beg_segments @ comma_before_bcast @ bcast_segment @ comma_after_bcast @ end_segments
  in
  (* Convert parsed_axis_labels to segments *)
  let parsed_to_segments parsed =
    let batch_segments =
      row_to_segments ~kind:"batch" parsed.bcast_batch parsed.given_beg_batch parsed.given_batch
    in
    let input_segments =
      row_to_segments ~kind:"input" parsed.bcast_input parsed.given_beg_input parsed.given_input
    in
    let output_segments =
      row_to_segments ~kind:"output" parsed.bcast_output parsed.given_beg_output parsed.given_output
    in
    (* Minimal-form rendering: a row parsed as implicit (omitted together with its kind separator)
       is rendered as omitted again — reparsing restores it. Any explicitly written row, including a
       closed (empty) one and an explicit ellipsis, must keep its separator so that the
       reconstructed string preserves the closed-vs-implicit distinction. *)
    (if parsed.implicit_batch then [] else batch_segments @ [ estring ~loc "|" ])
    @ (if parsed.implicit_input then [] else input_segments @ [ estring ~loc "->" ])
    @ output_segments
  in
  (* A spec that reads no runtime value is emitted as written (gh-ocannl-2163): Shape parses it with
     the same parser, exactly as a direct call's, and its refusals then quote what the user wrote,
     not a comma-separated re-rendering. Only a spec with a runtime substitution is rebuilt. *)
  let concat_segments segments =
    match Option.all (List.map segments ~f:string_literal) with
    | Some _ -> estring ~loc str_input
    | None -> [%expr Stdlib.String.concat "" [%e elist ~loc segments]]
  in
  let build () =
    try
      let rhs_labels, labels_r = einsum_of_spec str_input in
      let rhs_segments =
        List.mapi rhs_labels ~f:(fun i labels ->
            let segs = parsed_to_segments labels in
            if i = 0 then segs else [ estring ~loc "; " ] @ segs)
        |> List.concat
      in
      let segments_r = [ estring ~loc " => " ] @ parsed_to_segments labels_r in
      concat_segments (rhs_segments @ segments_r)
    with Parse_error _ -> concat_segments (parsed_to_segments (axis_labels_of_spec str_input))
  in
  match build () with
  | expression -> Ok expression
  | exception Parse_error msg -> Error msg
  | exception Invalid_coefficient (kind, name) ->
      Ok
        (pexp_extension ~loc
        @@ Location.error_extensionf ~loc
             "ppx_ocannl: einsum %s %S is not a valid OCaml value identifier in spec %S" kind name
             str_input)

let substitute_identifiers_in_einsum_spec ~loc str_input =
  match rebuild_einsum_spec ~loc str_input with
  | Ok expression -> expression
  | Error msg ->
      Ast_builder.Default.pexp_extension ~loc
      @@ Location.error_extensionf ~loc "Failed to parse einsum spec: %s" msg

(** The stride and dilation identifiers that the PPX can substitute. Empty if the spec fails to
    parse. *)
let einsum_spec_identifiers str_input =
  let open Einsum_parser in
  let of_axis = function
    | Affine_spec { stride; conv; _ } ->
        stride :: (match conv with Some c -> [ c.dilation ] | None -> [])
    | Label _ | Fixed_index _ | Concat_spec _ -> []
  in
  let of_parsed parsed =
    List.concat_map
      [
        parsed.given_beg_batch;
        parsed.given_batch;
        parsed.given_beg_input;
        parsed.given_input;
        parsed.given_beg_output;
        parsed.given_output;
      ]
      ~f:(List.concat_map ~f:of_axis)
  in
  let all =
    try
      let rhs_labels, labels_r = einsum_of_spec str_input in
      List.concat_map (rhs_labels @ [ labels_r ]) ~f:of_parsed
    with Parse_error _ -> (
      try of_parsed (axis_labels_of_spec str_input) with Parse_error _ -> [])
  in
  List.filter all ~f:is_ocaml_value_ident

let string_expr ~loc s = Ast_helper.Exp.constant @@ Ast_helper.Const.string ~loc s

let string_of_pat pat =
  let rec lident = function Lident s | Ldot (_, s) -> s | Lapply (_, i) -> lident i in
  let rec loop pat =
    match pat.ppat_desc with
    | Ppat_open (_, pat) | Ppat_lazy pat | Ppat_constraint (pat, _) -> loop pat
    | Ppat_alias (_, ident) -> ident.txt
    | Ppat_var ident -> ident.txt
    | Ppat_any -> "_"
    | Ppat_variant (s, _) -> s
    | Ppat_constant c -> string_of_constant c
    | Ppat_tuple pats -> "(" ^ String.concat ~sep:", " (List.map ~f:loop pats) ^ ")"
    | Ppat_array pats -> "[|" ^ String.concat ~sep:", " (List.map ~f:loop pats) ^ "|]"
    | Ppat_construct (c, _) -> lident c.txt
    | Ppat_interval (_, _)
    | Ppat_record (_, _)
    | Ppat_or (_, _)
    | Ppat_type _ | Ppat_unpack _ | Ppat_exception _ | Ppat_extension _ ->
        ""
  in
  loop pat

let pat2string pat =
  let loc = pat.ppat_loc in
  string_expr ~loc @@ string_of_pat pat

let collect_pat_idents pat =
  let one = Set.singleton (module String) in
  let none = Set.empty (module String) in
  let rec loop pat =
    let all pats = Set.union_list (module String) @@ List.map ~f:loop pats in
    match pat.ppat_desc with
    | Ppat_open (_, pat) | Ppat_lazy pat | Ppat_constraint (pat, _) -> loop pat
    | Ppat_alias (pat, ident) -> Set.add (loop pat) ident.txt
    | Ppat_var ident -> one ident.txt
    | Ppat_any -> none
    | Ppat_variant (_, None) -> none
    | Ppat_variant (_, Some pat) -> loop pat
    | Ppat_constant _ -> none
    | Ppat_tuple pats | Ppat_array pats -> all pats
    | Ppat_construct (_, None) -> none
    | Ppat_construct (_, Some (_, pat)) -> loop pat
    | Ppat_interval (_, _) -> none
    | Ppat_record (lpats, _) -> all @@ List.map ~f:snd lpats
    | Ppat_or (p1, p2) -> all [ p1; p2 ]
    | Ppat_exception pat -> loop pat
    | Ppat_type _ | Ppat_unpack _ | Ppat_extension _ -> none
  in
  loop pat

let rec collect_longident used = function
  | Lident name -> Hash_set.add used name
  | Ldot (lhs, name) ->
      Hash_set.add used name;
      collect_longident used lhs
  | Lapply (fn, arg) ->
      collect_longident used fn;
      collect_longident used arg

let collect_idents_visitor used =
  object
    inherit Ast_traverse.iter as super

    method! longident_loc lid =
      collect_longident used lid.txt;
      super#longident_loc lid

    method! pattern p =
      (match p.ppat_desc with
      | Ppat_var { txt; _ } | Ppat_alias (_, { txt; _ }) -> Hash_set.add used txt
      | Ppat_unpack { txt = Some txt; _ } -> Hash_set.add used txt
      | _ -> ());
      super#pattern p

    method! module_binding mb =
      Option.iter mb.pmb_name.txt ~f:(Hash_set.add used);
      super#module_binding mb
  end

let fresh_in_set used base =
  let rec find name = if Hash_set.mem used name then find (name ^ "_") else name in
  find base

let collect_ident_tokens used s =
  let is_start c = Char.is_alpha c || Char.equal c '_' in
  let is_cont c = Char.is_alphanum c || Char.equal c '_' || Char.equal c '\'' in
  let len = String.length s in
  let rec scan i =
    if i >= len then ()
    else if is_start s.[i] then (
      let j = ref (i + 1) in
      while !j < len && is_cont s.[!j] do
        Int.incr j
      done;
      let tok = String.sub s ~pos:i ~len:(!j - i) in
      if (Char.is_lowercase tok.[0] || Char.equal tok.[0] '_') && not (String.equal tok "_") then
        Hash_set.add used tok;
      scan !j)
    else scan (i + 1)
  in
  scan 0

let string_tokens_visitor used =
  object
    inherit Ast_traverse.iter as super

    method! expression e =
      (match e.pexp_desc with
      | Pexp_constant (Pconst_string (s, _, _)) -> collect_ident_tokens used s
      | _ -> ());
      super#expression e
  end

(* Builds a binder name guaranteed absent from the enclosing quotation expression (including
   identifier-shaped tokens inside string literals, which [rebuild_einsum_spec] can turn into
   coefficient references), so generated bindings never capture a user's variable (gh-ocannl-2918,
   gh-ocannl-2956). *)
let make_fresh_ident expr =
  let used =
    lazy
      (let used = Hash_set.create (module String) in
       (collect_idents_visitor used)#expression expr;
       (string_tokens_visitor used)#expression expr;
       used)
  in
  fun base -> fresh_in_set (Lazy.force used) base

let expr2string_or_empty expr =
  let rec lident = function
    | Lident s -> s
    | Ldot (li, s) -> lident li ^ "." ^ s
    | Lapply (_, i) -> lident i
  in
  let rec loop expr =
    match expr.pexp_desc with
    | Pexp_open (_, expr) | Pexp_lazy expr | Pexp_constraint (expr, _) -> loop expr
    | Pexp_ident ident -> lident ident.txt
    | Pexp_variant (s, _) -> s
    | Pexp_constant c -> string_of_constant c
    | Pexp_tuple exprs -> "(" ^ String.concat ~sep:", " (List.map ~f:loop exprs) ^ ")"
    | Pexp_array exprs -> "[|" ^ String.concat ~sep:", " (List.map ~f:loop exprs) ^ "|]"
    | Pexp_construct (c, _) -> lident c.txt
    | _ -> ""
  in
  string_expr ~loc:expr.pexp_loc @@ loop expr

let opt_pat2string_list ~loc = function
  | None -> [%expr []]
  | Some pat -> [%expr [ [%e pat2string pat] ]]

let opt_expr ~loc = function None -> [%expr None] | Some expr -> [%expr Some [%e expr]]

let rec pat2expr pat =
  let module Ast = Ast_builder.Default in
  let loc = pat.ppat_loc in
  match pat.ppat_desc with
  | Ppat_constraint (pat', typ) -> Ast.pexp_constraint ~loc (pat2expr pat') typ
  | Ppat_alias (_, ident) | Ppat_var ident ->
      Ast.pexp_ident ~loc { ident with txt = Lident ident.txt }
  | Ppat_variant (ident, e_opt) -> Ast.pexp_variant ~loc ident @@ Option.map e_opt ~f:pat2expr
  | Ppat_constant c -> Ast.pexp_constant ~loc c
  | Ppat_construct (c, None) -> Ast.pexp_construct ~loc c None
  | Ppat_construct (c, Some ([], args)) -> Ast.pexp_construct ~loc c @@ Some (pat2expr args)
  | Ppat_record (fields, Asttypes.Closed) ->
      Ast.pexp_record ~loc (List.map fields ~f:(fun (label, field) -> (label, pat2expr field))) None
  | Ppat_tuple pats -> Ast.pexp_tuple ~loc @@ List.map pats ~f:pat2expr
  | Ppat_array pats -> Ast.pexp_array ~loc @@ List.map pats ~f:pat2expr
  | _ ->
      Ast.pexp_extension ~loc
      @@ Location.error_extensionf ~loc
           "ppx_ocannl does not recognize/support the pattern; maybe try using an `as` alias."

let non_alphanum_regexp = Str.regexp "^[^a-zA-Z0-9]+$"
let is_operator ident = Str.string_match non_alphanum_regexp ident 0

(* Whether OCaml reads the value name [ident] as an operator, which its printer then parenthesizes:
   [mod] and [let*] are ones, unlike for [is_operator], and [__] is none. [is_operator] also decides
   which calls get a label, and [n mod 2] must get none. Pinned against OCaml's lexer and parser by
   [test/operations/ppx_dsl_operators.ml]. *)
let is_operator_in_ocaml ident =
  let loc = Location.none in
  Ast_builder.Default.pexp_ident ~loc { txt = Lident ident; loc }
  |> Pprintast.string_of_expression |> String.is_prefix ~prefix:"("

let is_assignment ident =
  String.length ident > 1
  && Char.equal ident.[0] '='
  && (not @@ List.mem [ "=="; "==="; "=>"; "==>"; "=>>" ] ident ~equal:String.equal)

(** Binary primitive ops, both infix operator and function name variants. *)
let binary_ops =
  Hashtbl.of_alist_exn
    (module String)
    [
      ("-@>", fun loc -> ([%expr Shape.Pointwise_bin], [%expr Ir.Ops.Arg1]));
      ("fst", fun loc -> ([%expr Shape.Pointwise_bin], [%expr Ir.Ops.Arg1]));
      ("-/>", fun loc -> ([%expr Shape.Pointwise_bin], [%expr Ir.Ops.Arg2]));
      ("snd", fun loc -> ([%expr Shape.Pointwise_bin], [%expr Ir.Ops.Arg2]));
      ("+", fun loc -> ([%expr Shape.Pointwise_bin], [%expr Ir.Ops.Add]));
      ("add", fun loc -> ([%expr Shape.Pointwise_bin], [%expr Ir.Ops.Add]));
      ("-", fun loc -> ([%expr Shape.Pointwise_bin], [%expr Ir.Ops.Sub]));
      ("sub", fun loc -> ([%expr Shape.Pointwise_bin], [%expr Ir.Ops.Sub]));
      ( "*",
        fun loc ->
          ( Ast_builder.Default.pexp_extension ~loc
            @@ Location.error_extensionf ~loc
                 "No default compose type for binary `*`, try e.g. ~logic:\".\" for pointwise, %s"
                 "~logic:\"@\" for matrix multiplication",
            [%expr Ir.Ops.Mul] ) );
      ("mul", fun loc -> ([%expr Shape.Pointwise_bin], [%expr Ir.Ops.Mul]));
      ( "/",
        fun loc ->
          ( Ast_builder.Default.pexp_extension ~loc
            @@ Location.error_extensionf ~loc
                 "For clarity, no default compose type for binary `/`, use ~logic:\".\" for \
                  pointwise division",
            [%expr Ir.Ops.Div] ) );
      ("div", fun loc -> ([%expr Shape.Pointwise_bin], [%expr Ir.Ops.Div]));
      ("**", fun loc -> ([%expr Shape.Pointwise_bin], [%expr Ir.Ops.ToPowOf]));
      ("pow", fun loc -> ([%expr Shape.Pointwise_bin], [%expr Ir.Ops.ToPowOf]));
      ("-?/", fun loc -> ([%expr Shape.Pointwise_bin], [%expr Ir.Ops.Relu_gate]));
      ("relu_gate", fun loc -> ([%expr Shape.Pointwise_bin], [%expr Ir.Ops.Relu_gate]));
      ("-?^", fun loc -> ([%expr Shape.Pointwise_bin], [%expr Ir.Ops.Satur01_gate]));
      ("sat01_gate", fun loc -> ([%expr Shape.Pointwise_bin], [%expr Ir.Ops.Satur01_gate]));
      ("<", fun loc -> ([%expr Shape.Pointwise_bin], [%expr Ir.Ops.Cmplt]));
      ("lt", fun loc -> ([%expr Shape.Pointwise_bin], [%expr Ir.Ops.Cmplt]));
      ("<=", fun loc -> ([%expr Shape.Pointwise_bin], [%expr Ir.Ops.Cmple]));
      ("le", fun loc -> ([%expr Shape.Pointwise_bin], [%expr Ir.Ops.Cmple]));
      ("=", fun loc -> ([%expr Shape.Pointwise_bin], [%expr Ir.Ops.Cmpeq]));
      ("eq", fun loc -> ([%expr Shape.Pointwise_bin], [%expr Ir.Ops.Cmpeq]));
      ("<>", fun loc -> ([%expr Shape.Pointwise_bin], [%expr Ir.Ops.Cmpne]));
      ("ne", fun loc -> ([%expr Shape.Pointwise_bin], [%expr Ir.Ops.Cmpne]));
      ("||", fun loc -> ([%expr Shape.Pointwise_bin], [%expr Ir.Ops.Or]));
      ("or_", fun loc -> ([%expr Shape.Pointwise_bin], [%expr Ir.Ops.Or]));
      ("&&", fun loc -> ([%expr Shape.Pointwise_bin], [%expr Ir.Ops.And]));
      ("and_", fun loc -> ([%expr Shape.Pointwise_bin], [%expr Ir.Ops.And]));
      ("%", fun loc -> ([%expr Shape.Pointwise_bin], [%expr Ir.Ops.Mod]));
      ("mod_", fun loc -> ([%expr Shape.Pointwise_bin], [%expr Ir.Ops.Mod]));
      ("@^", fun loc -> ([%expr Shape.Pointwise_bin], [%expr Ir.Ops.Max]));
      ("max", fun loc -> ([%expr Shape.Pointwise_bin], [%expr Ir.Ops.Max]));
      ("@-", fun loc -> ([%expr Shape.Pointwise_bin], [%expr Ir.Ops.Min]));
      ("min", fun loc -> ([%expr Shape.Pointwise_bin], [%expr Ir.Ops.Min]));
      ("^^^^", fun loc -> ([%expr Shape.Pointwise_bin], [%expr Ir.Ops.Threefry4x32_crypto]));
      ( "threefry4x32_crypto",
        fun loc -> ([%expr Shape.Pointwise_bin], [%expr Ir.Ops.Threefry4x32_crypto]) );
      ("^^", fun loc -> ([%expr Shape.Pointwise_bin], [%expr Ir.Ops.Threefry4x32_light]));
      ( "threefry4x32_light",
        fun loc -> ([%expr Shape.Pointwise_bin], [%expr Ir.Ops.Threefry4x32_light]) );
    ]

(** Unary primitive ops. *)
let unary_ops =
  Hashtbl.of_alist_exn
    (module String)
    [
      ("id", fun loc -> ([%expr Shape.Pointwise_un], [%expr Ir.Ops.Identity]));
      ("relu", fun loc -> ([%expr Shape.Pointwise_un], [%expr Ir.Ops.Relu]));
      ("sat01", fun loc -> ([%expr Shape.Pointwise_un], [%expr Ir.Ops.Satur01]));
      ("exp", fun loc -> ([%expr Shape.Pointwise_un], [%expr Ir.Ops.Exp]));
      ("log", fun loc -> ([%expr Shape.Pointwise_un], [%expr Ir.Ops.Log]));
      ("exp2", fun loc -> ([%expr Shape.Pointwise_un], [%expr Ir.Ops.Exp2]));
      ("log2", fun loc -> ([%expr Shape.Pointwise_un], [%expr Ir.Ops.Log2]));
      ("sin", fun loc -> ([%expr Shape.Pointwise_un], [%expr Ir.Ops.Sin]));
      ("cos", fun loc -> ([%expr Shape.Pointwise_un], [%expr Ir.Ops.Cos]));
      ("sqrt", fun loc -> ([%expr Shape.Pointwise_un], [%expr Ir.Ops.Sqrt]));
      ("recip", fun loc -> ([%expr Shape.Pointwise_un], [%expr Ir.Ops.Recip]));
      ("recip_sqrt", fun loc -> ([%expr Shape.Pointwise_un], [%expr Ir.Ops.Recip_sqrt]));
      ("neg", fun loc -> ([%expr Shape.Pointwise_un], [%expr Ir.Ops.Neg]));
      ("tanh", fun loc -> ([%expr Shape.Pointwise_un], [%expr Ir.Ops.Tanh_approx]));
      ("not", fun loc -> ([%expr Shape.Pointwise_un], [%expr Ir.Ops.Not]));
      ( "uint4x32_to_prec_uniform1",
        fun loc -> ([%expr Shape.Pointwise_un], [%expr Ir.Ops.Uint4x32_to_prec_uniform1]) );
    ]

(** Vector unary primitive ops. *)
let vec_unary_ops =
  Hashtbl.of_alist_exn
    (module String)
    [
      ( "uint4x32_to_prec_uniform",
        fun loc -> ([%expr Shape.Uint4x32_to_prec], [%expr Ir.Ops.Uint4x32_to_prec_uniform]) );
    ]

(** Ternary primitive ops. *)
let ternary_ops =
  Hashtbl.of_alist_exn
    (module String)
    [
      ("where", fun loc -> ([%expr Shape.Pointwise_tern], [%expr Ir.Ops.Where]));
      ("fma", fun loc -> ([%expr Shape.Compose_accumulate], [%expr Ir.Ops.FMA]));
      ("mul3", fun loc -> ([%expr Shape.Pointwise_tern], [%expr Ir.Ops.Mul3]));
    ]

(** Assignment binary ops, and whether assignment reduction is zero-initialized. Pinned against
    [Ir.Ops.assign_op_cd_syntax] by [test/operations/ppx_dsl_operators.ml]. *)
let assignment_ops =
  Hashtbl.of_alist_exn
    (module String)
    [
      ("=:", fun loc -> (false, [%expr Ir.Ops.Arg2]));
      ("=+", fun loc -> (false, [%expr Ir.Ops.Add]));
      ("=-", fun loc -> (false, [%expr Ir.Ops.Sub]));
      ("=*", fun loc -> (false, [%expr Ir.Ops.Mul]));
      ("=/", fun loc -> (false, [%expr Ir.Ops.Div]));
      ("=**", fun loc -> (false, [%expr Ir.Ops.ToPowOf]));
      ("=?/", fun loc -> (false, [%expr Ir.Ops.Relu_gate]));
      ("=?^", fun loc -> (false, [%expr Ir.Ops.Satur01_gate]));
      ("=||", fun loc -> (false, [%expr Ir.Ops.Or]));
      ("=&&", fun loc -> (false, [%expr Ir.Ops.And]));
      ("=@^", fun loc -> (false, [%expr Ir.Ops.Max]));
      ("=@-", fun loc -> (false, [%expr Ir.Ops.Min]));
      ("=:+", fun loc -> (true, [%expr Ir.Ops.Add]));
      ("=:-", fun loc -> (true, [%expr Ir.Ops.Sub]));
      ("=:*", fun loc -> (true, [%expr Ir.Ops.Mul]));
      ("=:/", fun loc -> (true, [%expr Ir.Ops.Div]));
      ("=:**", fun loc -> (true, [%expr Ir.Ops.ToPowOf]));
      ("=:?/", fun loc -> (true, [%expr Ir.Ops.Relu_gate]));
      ("=:?^", fun loc -> (true, [%expr Ir.Ops.Satur01_gate]));
      ("=:||", fun loc -> (true, [%expr Ir.Ops.Or]));
      ("=:&&", fun loc -> (true, [%expr Ir.Ops.And]));
      ("=:@^", fun loc -> (true, [%expr Ir.Ops.Max]));
      ("=:@-", fun loc -> (true, [%expr Ir.Ops.Min]));
    ]

let einsum_binary_ops = Hashtbl.of_alist_exn (module String) Einsum_parser.binary_operator_functions
let einsum_unary_ops = Hashtbl.of_alist_exn (module String) Einsum_parser.unary_operator_functions

(* Named forms keep their runtime parse error for unparseable specs. A parsed coefficient that
   cannot name an OCaml value must surface its PPX error here as it does for operators. *)
let named_form_spec_replacement (spec : expression) =
  match spec.pexp_desc with
  | Pexp_constant (Pconst_string (spec_str, _, _)) -> (
      match rebuild_einsum_spec ~loc:spec.pexp_loc spec_str with
      | Ok { pexp_desc = Pexp_constant _; _ } | Error _ -> None
      | Ok substituted -> Some substituted)
  | _ -> None

(* The mark that [mark_own_name] leaves on a name that is the user's and not the DSL's. *)
let own_name_attr = "ocannl.own_name"
let is_own_name_attr a = String.equal a.attr_name.txt own_name_attr

let with_own_name_attr e =
  let loc = e.pexp_loc in
  let attr =
    Ast_builder.Default.attribute ~loc ~name:{ txt = own_name_attr; loc } ~payload:(PStr [])
  in
  { e with pexp_attributes = attr :: e.pexp_attributes }

let mark_own_name e =
  let loc = e.pexp_loc in
  [%expr [%oc [%e with_own_name_attr e]]]

let is_own_name e = List.exists e.pexp_attributes ~f:is_own_name_attr

(* The mark on a name that heads an initializer's result and that the definition binds outside the
   initializer. Its payload is the error that takes the head's place where the qualifier would
   prefix it with the DSL. *)
let shadowed_head_attr = "ocannl.shadowed_head"
let is_shadowed_head_attr a = String.equal a.attr_name.txt shadowed_head_attr

let mark_shadowed_head ~refusal e =
  let loc = e.pexp_loc in
  let attr =
    Ast_builder.Default.attribute ~loc ~name:{ txt = shadowed_head_attr; loc }
      ~payload:(PStr [ Ast_builder.Default.pstr_eval ~loc refusal [] ])
  in
  { e with pexp_attributes = attr :: e.pexp_attributes }

let shadowed_head_refusal e =
  List.find_map e.pexp_attributes ~f:(function
    | { attr_payload = PStr [ { pstr_desc = Pstr_eval (refusal, _); _ } ]; _ } as attr
      when is_shadowed_head_attr attr ->
        Some refusal
    | _ -> None)

let is_named_spec_function (fn : expression) =
  match fn.pexp_desc with
  | Pexp_ident { txt = Lident name; _ } when not (is_own_name fn) ->
      List.mem Einsum_parser.named_spec_functions name ~equal:String.equal
  | _ -> false

(** The first positional argument of an application of a named einsum form ([einsum], [einsum1],
    ..., [concat_sum]: [Einsum_parser.named_spec_functions], unqualified): its spec. *)
let named_form_spec (e : expression) =
  match e.pexp_desc with
  | Pexp_apply (fn, args) when is_named_spec_function fn ->
      List.find_map args ~f:(function Nolabel, a -> Some a | _ -> None)
  | _ -> None

(** [e], an application of an einsum-family function to the spec [spec] built from the literal
    [spec_str], with [~spec_source:spec_str] added before its positional arguments when [spec] reads
    a runtime value (gh-ocannl-2163): Shape quotes the source in its messages, and parses [spec]. A
    spec emitted as the literal itself, or a parse error, needs nothing. *)
let with_spec_source ~spec_str ~(spec : expression) (e : expression) =
  match (spec.pexp_desc, e.pexp_desc) with
  | (Pexp_constant _ | Pexp_extension _), _ -> e
  | _, Pexp_apply (fn, args) ->
      let loc = spec.pexp_loc in
      let labelled, positional =
        List.split_while args ~f:(fun (label, _) ->
            match label with Nolabel -> false | Labelled _ | Optional _ -> true)
      in
      let source = (Labelled "spec_source", Ast_builder.Default.estring ~loc spec_str) in
      { e with pexp_desc = Pexp_apply (fn, labelled @ (source :: positional)) }
  | _ -> e

(** [e] with the literal spec of a named einsum form substituted as an operator's is, when it reads
    a runtime value or contains an invalid coefficient name ([named_form_spec_replacement]). Runtime
    substitutions also carry [~spec_source] ({!with_spec_source}); otherwise [e] itself. Both PPXs
    apply it to the applications they rebuild or pass through, which keep the spec literal as
    written. *)
let substitute_named_form_spec (e : expression) =
  match e.pexp_desc with
  | Pexp_apply (fn, args) when is_named_spec_function fn -> (
      match
        List.findi args ~f:(fun _ (label, _) -> match label with Nolabel -> true | _ -> false)
      with
      | Some (i, (_, spec)) -> (
          match (named_form_spec_replacement spec, spec.pexp_desc) with
          | Some substituted, Pexp_constant (Pconst_string (spec_str, _, _)) ->
              let args =
                List.mapi args ~f:(fun j arg -> if j = i then (Nolabel, substituted) else arg)
              in
              with_spec_source ~spec_str ~spec:substituted
                { e with pexp_desc = Pexp_apply (fn, args) }
          | _ -> e)
      | None -> e)
  | _ -> e

let is_primitive_op op_ident =
  List.exists ~f:(Fn.flip Hashtbl.mem op_ident) [ ternary_ops; unary_ops; binary_ops ]

include (
  struct
    (* The collected bindings ([vbs]) are of two kinds with different lifetimes (gh-ocannl-1507). An
       inline declaration lives as long as the model instance, so it is lifted to the unit parameter
       or the definition. A dimension capture names a variable of one einsum application's shape, so
       it lives as long as one call: it is tagged [ocannl.capture] and bound at the top of its
       innermost enclosing function body by [bind_captures]. In its place, the lifted list carries
       an [ocannl.bound_capture] marker, which [let_opt] never emits but checks the lifted
       declarations against. Captures shadow one another lexically, as any binding does: each one
       names its own call's dimension, so only a capture that hides a declaration is a clash. *)
    let capture_attr = "ocannl.capture"
    let bound_capture_attr = "ocannl.bound_capture"

    let has_attr name vb =
      List.exists vb.pvb_attributes ~f:(fun a -> String.equal a.attr_name.txt name)

    let with_attr ~name vb =
      let loc = vb.pvb_loc in
      let attr = Ast_builder.Default.attribute ~loc ~name:{ txt = name; loc } ~payload:(PStr []) in
      { vb with pvb_attributes = [ attr ] }

    let is_capture_vb = has_attr capture_attr
    let vb_name vb = match vb.pvb_pat.ppat_desc with Ppat_var { txt; _ } -> txt | _ -> "_"

    let clash_error vb =
      let loc = vb.pvb_loc in
      let error_expr =
        Ast_builder.Default.pexp_extension ~loc
        @@ Location.error_extensionf ~loc
             "ppx_ocannl: name clash for inline definition or variable capture '%s' - the name is \
              already defined"
             (vb_name vb)
      in
      { vb with pvb_expr = error_expr }

    let let_opt ~loc vbs expr =
      (* Check for duplicates and create nested let bindings preserving definition order *)
      let markers, vbs = List.partition_tf vbs ~f:(has_attr bound_capture_attr) in
      let captured = Hash_set.of_list (module String) (List.map markers ~f:vb_name) in
      let seen = Hashtbl.create (module String) in
      List.fold_right vbs ~init:expr ~f:(fun vb acc ->
          let hides_capture = Hash_set.mem captured (vb_name vb) && not (is_capture_vb vb) in
          let vb = { vb with pvb_attributes = [] } in
          let name = vb_name vb in
          match Hashtbl.add seen ~key:name ~data:() with
          | `Ok when not hides_capture -> Ast_helper.Exp.let_ ~loc Nonrecursive [ vb ] acc
          | `Ok | `Duplicate -> Ast_helper.Exp.let_ ~loc Nonrecursive [ clash_error vb ] acc)

    (** Binds the captures among [vbs] at the top of [body], a function body, and returns the
        bindings still to be lifted together with a marker per bound capture. A capture named like a
        declaration still to be lifted is a clash: it would shadow that declaration. *)
    let bind_captures ~loc vbs body =
      let captures, lifted = List.partition_tf vbs ~f:is_capture_vb in
      if List.is_empty captures then (vbs, body)
      else
        let lifted_names =
          Hash_set.of_list
            (module String)
            (List.filter_map lifted ~f:(fun vb ->
                 if has_attr bound_capture_attr vb then None else Some (vb_name vb)))
        in
        let clashes vb = Hash_set.mem lifted_names (vb_name vb) in
        let markers =
          List.filter_map captures ~f:(fun vb ->
              if clashes vb then None else Some (with_attr ~name:bound_capture_attr vb))
        in
        let captures = List.map captures ~f:(fun vb -> if clashes vb then clash_error vb else vb) in
        (lifted @ markers, let_opt ~loc captures body)

    (* Match the environments Shape builds: dimension labels (also inside windows and concats) and
       named row variables, never coefficients, fixed indices or the placeholder [_], which Shape
       gives a variable of its own per occurrence (gh-ocannl-2637). Parse the source text before
       identifier substitution, so the refusal can distinguish single-char and multichar specs. *)
    let capture_labels_in_spec spec =
      let open Einsum_parser in
      let axis_labels = function
        | Label "_" | Fixed_index _ -> []
        | Label name -> [ name ]
        | Affine_spec { over_label; conv; _ } ->
            over_label :: Option.to_list (Option.map conv ~f:(fun c -> c.kernel_label))
        | Concat_spec components ->
            List.filter_map components ~f:(function
              | Concat_label name -> Some name
              | Concat_size _ -> None)
      in
      let slot_labels slot =
        List.filter_opt [ slot.bcast_batch; slot.bcast_input; slot.bcast_output ]
        @ List.concat_map (Map.data slot.labels) ~f:axis_labels
      in
      try
        let rhses, lhs = einsum_of_spec spec in
        Some (Set.of_list (module String) (List.concat_map (lhs :: rhses) ~f:slot_labels))
      with Parse_error _ -> None (* The spec substitution reports the parse error itself. *)

    let collect_capture_labels ~loc ~spec head rest =
      let spec_labels = capture_labels_in_spec spec in
      let capture_labels = head :: collect_list [] rest in
      let capture_labels, errors =
        List.partition_map capture_labels ~f:(fun expr ->
            match string_literal expr with
            | Some label -> Either.First (expr.pexp_loc, label)
            | None ->
                Either.Second
                  (Ast_builder.Default.pexp_extension ~loc:expr.pexp_loc
                  @@ Location.error_extensionf ~loc:expr.pexp_loc
                       "ppx_ocannl: expected a string literal"))
      in
      let capture_labels, more_errors =
        List.fold_left capture_labels ~init:([], [])
          ~f:(fun (labels, errors) ((loc, label) as arg) ->
            if List.mem labels arg ~equal:(fun (_, a) (_, b) -> String.equal a b) then
              ( labels,
                (Ast_builder.Default.pexp_extension ~loc
                @@ Location.error_extensionf ~loc "ppx_ocannl: repeated variable capture '%s'" label
                )
                :: errors )
            else (arg :: labels, errors))
      in
      (* In the order written (gh-ocannl-1869): the references are minted, and passed on, first
         capture first. *)
      let capture_labels = List.rev capture_labels in
      (* Refused here, before anything binds the label: neither [_] nor a non-identifier names an
         OCaml value variable, so they get no binder and no reference, only the error at their
         literal (gh-ocannl-2637, gh-ocannl-2714). *)
      let invalid_errors, capture_labels =
        List.partition_map capture_labels ~f:(fun ((loc, label) as arg) ->
            if String.equal label "_" then
              Either.First
                (Ast_builder.Default.pexp_extension ~loc
                @@ Location.error_extensionf ~loc
                     "ppx_ocannl: capture label \"_\" is a placeholder in einsum spec %S, not a \
                      variable: each _ is an axis of its own"
                     spec)
            else if not (is_ocaml_value_ident label) then
              Either.First
                (Ast_builder.Default.pexp_extension ~loc
                @@ Location.error_extensionf ~loc
                     "ppx_ocannl: capture label %S is not a valid OCaml value identifier; a \
                      capture binds an OCaml variable of that name"
                     label)
            else Either.Second arg)
      in
      let errors = invalid_errors @ errors in
      let capture_refs, capture_bindings =
        List.map capture_labels ~f:(fun (loc, label) ->
            let ref_expr =
              match spec_labels with
              | Some labels when not (Set.mem labels label) ->
                  let hint =
                    if
                      (not (Einsum_parser.is_multichar spec))
                      && String.length label > 1
                      && Einsum_parser.is_multichar_identifier label
                    then Einsum_parser.multichar_note ~what:"capture label" ~written:(label ^ ",")
                    else ""
                  in
                  Ast_builder.Default.pexp_extension ~loc
                  @@ Location.error_extensionf ~loc
                       "ppx_ocannl: capture label %S is absent from einsum spec %S%s" label spec
                       hint
              | _ -> [%expr Shape.get_variable_ref [%e Ast_builder.Default.estring ~loc label]]
            in
            let binding =
              with_attr ~name:capture_attr
              @@ Ast_builder.Default.value_binding ~loc
                   ~pat:(Ast_builder.Default.pvar ~loc label)
                   ~expr:ref_expr
            in
            (Ast_builder.Default.evar ~loc label, (label, binding)))
        |> List.unzip
      in
      let capture_dims_expr =
        Ast_builder.Default.elist ~loc (more_errors @ errors @ capture_refs)
      in
      let capture_vbs = List.map capture_bindings ~f:snd in
      (capture_vbs, capture_dims_expr)
  end :
    sig
      val let_opt : loc:location -> value_binding list -> expression -> expression

      val bind_captures :
        loc:location -> value_binding list -> expression -> value_binding list * expression

      val collect_capture_labels :
        loc:location -> spec:string -> expression -> expression -> value_binding list * expression
    end)

let no_vbs = []
let reduce_vbss vbss = List.concat vbss

(* Shared by both PPXs' einsum-operator arms. A literal spec counts only if it holds [>]. *)
type einsum_spec =
  | Spec_ident of expression
  | Spec_literal of {
      spec_str : string;
      spec_loc : location;
      captures : (expression * expression) option;
    }

type einsum_operands = Einsum_binary of expression * expression | Einsum_unary of expression
type einsum_form = { op_ident : string; spec : einsum_spec; operands : einsum_operands }

let recognize_einsum expr =
  let literal ?captures spec_str spec_loc = Spec_literal { spec_str; spec_loc; captures } in
  let binary op_ident spec expr1 expr2 =
    Some { op_ident; spec; operands = Einsum_binary (expr1, expr2) }
  in
  let unary op_ident spec expr1 = Some { op_ident; spec; operands = Einsum_unary expr1 } in
  match expr with
  | [%expr
      [%e? { pexp_desc = Pexp_ident { txt = Lident op_ident; _ }; _ }]
        [%e? expr1]
        ([%e? { pexp_desc = Pexp_ident _; _ } as spec] [%e? expr2])]
    when Hashtbl.mem einsum_binary_ops op_ident ->
      binary op_ident (Spec_ident spec) expr1 expr2
  | [%expr
      [%e? { pexp_desc = Pexp_ident { txt = Lident op_ident; _ }; _ }]
        [%e? expr1]
        ([%e?
           { pexp_desc = Pexp_constant (Pconst_string (spec_str, _, _)); pexp_loc = spec_loc; _ }]
           [%e? expr2])]
    when String.contains spec_str '>' && Hashtbl.mem einsum_binary_ops op_ident ->
      binary op_ident (literal spec_str spec_loc) expr1 expr2
  (* Not in one or-pattern with the form above: on [op e1 ("a" "b->c")] that form's guard fails, and
     this one must still be tried. *)
  | [%expr
      [%e? { pexp_desc = Pexp_ident { txt = Lident op_ident; _ }; _ }]
        [%e? expr1]
        ([%e? expr2]
           [%e?
             { pexp_desc = Pexp_constant (Pconst_string (spec_str, _, _)); pexp_loc = spec_loc; _ }])]
    when String.contains spec_str '>' && Hashtbl.mem einsum_binary_ops op_ident ->
      binary op_ident (literal spec_str spec_loc) expr1 expr2
  | [%expr
      [%e? { pexp_desc = Pexp_ident { txt = Lident op_ident; _ }; _ }]
        [%e? expr1]
        ([%e?
           { pexp_desc = Pexp_constant (Pconst_string (spec_str, _, _)); pexp_loc = spec_loc; _ }]
           ([%e? { pexp_desc = Pexp_constant (Pconst_string _); _ } as head] :: [%e? rest])
           [%e? expr2])]
  | [%expr
      [%e? { pexp_desc = Pexp_ident { txt = Lident op_ident; _ }; _ }]
        [%e? expr1]
        ([%e? expr2]
           [%e?
             { pexp_desc = Pexp_constant (Pconst_string (spec_str, _, _)); pexp_loc = spec_loc; _ }]
           ([%e? { pexp_desc = Pexp_constant (Pconst_string _); _ } as head] :: [%e? rest]))]
    when String.contains spec_str '>' && Hashtbl.mem einsum_binary_ops op_ident ->
      binary op_ident (literal ~captures:(head, rest) spec_str spec_loc) expr1 expr2
  | [%expr
      [%e? { pexp_desc = Pexp_ident { txt = Lident op_ident; _ }; _ }]
        [%e? expr1]
        [%e? { pexp_desc = Pexp_ident _; _ } as spec]]
    when Hashtbl.mem einsum_unary_ops op_ident ->
      unary op_ident (Spec_ident spec) expr1
  | [%expr
      [%e? { pexp_desc = Pexp_ident { txt = Lident op_ident; _ }; _ }]
        [%e? expr1]
        [%e? { pexp_desc = Pexp_constant (Pconst_string (spec_str, _, _)); pexp_loc = spec_loc; _ }]]
    when String.contains spec_str '>' && Hashtbl.mem einsum_unary_ops op_ident ->
      unary op_ident (literal spec_str spec_loc) expr1
  | [%expr
      [%e? { pexp_desc = Pexp_ident { txt = Lident op_ident; _ }; _ }]
        [%e? expr1]
        ([%e?
           { pexp_desc = Pexp_constant (Pconst_string (spec_str, _, _)); pexp_loc = spec_loc; _ }]
           ([%e? { pexp_desc = Pexp_constant (Pconst_string _); _ } as head] :: [%e? rest]))]
    when String.contains spec_str '>' && Hashtbl.mem einsum_unary_ops op_ident ->
      unary op_ident (literal ~captures:(head, rest) spec_str spec_loc) expr1
  | _ -> None

type concat_form = {
  concat_rhses : expression list;
  concat_spec : string;
  concat_spec_loc : location;
  concat_captures : (expression * expression) option;
}

let recognize_concat expr =
  let form ?captures rhses spec_str spec_loc =
    let concat_rhses = match rhses.pexp_desc with Pexp_tuple elems -> elems | _ -> [ rhses ] in
    Some
      {
        concat_rhses;
        concat_spec = spec_str;
        concat_spec_loc = spec_loc;
        concat_captures = captures;
      }
  in
  let is_concat = String.equal Einsum_parser.concat_operator_with_generated_specs in
  match expr with
  | [%expr
      [%e? { pexp_desc = Pexp_ident { txt = Lident op_ident; _ }; _ }]
        [%e? rhses]
        [%e? { pexp_desc = Pexp_constant (Pconst_string (spec_str, _, _)); pexp_loc = spec_loc; _ }]]
    when String.contains spec_str '>' && is_concat op_ident ->
      form rhses spec_str spec_loc
  | [%expr
      [%e? { pexp_desc = Pexp_ident { txt = Lident op_ident; _ }; _ }]
        [%e? rhses]
        ([%e?
           { pexp_desc = Pexp_constant (Pconst_string (spec_str, _, _)); pexp_loc = spec_loc; _ }]
           ([%e? { pexp_desc = Pexp_constant (Pconst_string _); _ } as head] :: [%e? rest]))]
    when String.contains spec_str '>' && is_concat op_ident ->
      form ~captures:(head, rest) rhses spec_str spec_loc
  | _ -> None

(* The operator that [%op] calls the DSL's own for, whatever the name is bound to: the operator of
   an einsum form, or of an application of [!.], [!..], [**.], [|>] or [++^] that [Ppx_op.translate]
   rewrites. Every other operator or primitive keeps its name, which OCaml resolves. *)
let replaced_operator expr =
  match expr with
  | [%expr !.[%e? _]] -> Some "!."
  | [%expr !..[%e? _]] -> Some "!.."
  | [%expr [%e? _] **. [%e? _]] -> Some "**."
  | [%expr [%e? _] |> [%e? _]] -> Some "|>"
  | _ when Option.is_some (recognize_concat expr) ->
      Some Einsum_parser.concat_operator_with_generated_specs
  | _ -> Option.map (recognize_einsum expr) ~f:(fun form -> form.op_ident)

let einsum_captures ~loc = function
  | { spec = Spec_literal { spec_str; captures = Some (head, rest); _ }; _ } ->
      let vbs, capture_dims = collect_capture_labels ~loc ~spec:spec_str head rest in
      (vbs, Some capture_dims)
  | _ -> (no_vbs, None)

let dsl_o_op ~loc ~dsl_name op =
  let loc = { loc with loc_ghost = true } in
  let txt = Ldot (Ldot (Lident dsl_name, "O"), op) in
  Ast_builder.Default.pexp_ident ~loc { txt; loc }

let einsum_application ~loc ~dsl_name ?(labelled = []) ~capture_dims { op_ident; spec; operands }
    args =
  let table =
    match operands with Einsum_binary _ -> einsum_binary_ops | Einsum_unary _ -> einsum_unary_ops
  in
  let fn = dsl_o_op ~loc ~dsl_name (Hashtbl.find_exn table op_ident) in
  let capture_dims =
    Option.value_map capture_dims ~default:[] ~f:(fun dims -> [ (Labelled "capture_dims", dims) ])
  in
  let apply spec =
    Ast_builder.Default.pexp_apply ~loc fn
      (labelled @ capture_dims @ List.map (spec :: args) ~f:(fun arg -> (Nolabel, arg)))
  in
  match spec with
  | Spec_ident spec -> apply spec
  | Spec_literal { spec_str; spec_loc; _ } ->
      let spec = substitute_identifiers_in_einsum_spec ~loc:spec_loc spec_str in
      with_spec_source ~spec_str ~spec (apply spec)

type numeric_literal = Float_literal | Bits_literal | Int_literal

let recognize_numeric_literal expr =
  let kind = function
    | Pconst_float _ -> Some Float_literal
    | Pconst_integer (_, Some ('L' | 'l')) -> Some Bits_literal
    | Pconst_integer _ -> Some Int_literal
    | _ -> None
  in
  match expr with
  | { pexp_desc = Pexp_constant constant; _ } ->
      Option.map (kind constant) ~f:(fun kind -> (kind, expr, None))
  | { pexp_desc = Pexp_constraint (({ pexp_desc = Pexp_constant constant; _ } as value), typ); _ }
    ->
      Option.map
        (Option.both (kind constant) (axis_basis_of_type typ))
        ~f:(fun (kind, basis) ->
          (kind, value, Some (Ast_builder.Default.estring ~loc:typ.ptyp_loc basis)))
  | _ -> None

(* Whether evaluating [e] can have no effect: a variable or a constant. *)
let has_no_effect e = match e.pexp_desc with Pexp_ident _ | Pexp_constant _ -> true | _ -> false

(** [in_source_order ~loc ~prefix exprs ~f] is [f exprs'], with the effects of [exprs] run in source
    order (gh-ocannl-1770, gh-ocannl-1869). OCaml evaluates the elements of a list, array or tuple
    literal, and the arguments of an application, right to left, so effectful expressions spliced
    into one run in reverse: tensors get their ids, and capture references their uids, back to
    front, and a [%cd] sequence's members take a root's forward code in the wrong order. So every
    member that can have an effect -- anything but a variable or a constant -- is let-bound, in
    order, to [prefix ^ "<position>"], and [exprs'] names it; the last member stays in place, since
    it is evaluated after the bindings anyway. [f] must put every one of [exprs'] in ONE literal or
    argument list, with nothing effectful beside them.

    A binding scopes over the members after it and over the surrounding expression [f] constructs
    (such as a result label reading a function parameter or an einsum spec), so its name must avoid
    every identifier and string-literal token in [exprs] and [f exprs] (gh-ocannl-2956). [prefix] is
    extended with underscores until none starts with it. [f] must be pure. *)
let in_source_order ~loc ~prefix exprs ~f =
  let last = List.length exprs - 1 in
  let needs_binding = List.existsi exprs ~f:(fun i e -> i <> last && not (has_no_effect e)) in
  if not needs_binding then f exprs
  else
    let used = Hash_set.create (module String) in
    let idents = collect_idents_visitor used in
    let tokens = string_tokens_visitor used in
    let visit e =
      idents#expression e;
      tokens#expression e
    in
    List.iter exprs ~f:visit;
    visit (f exprs);
    let rec unmentioned prefix =
      if Hash_set.exists used ~f:(String.is_prefix ~prefix) then unmentioned (prefix ^ "_")
      else prefix
    in
    let prefix = unmentioned prefix in
    let named =
      List.mapi exprs ~f:(fun i e ->
          if i = last || has_no_effect e then (None, e)
          else
            let name = prefix ^ Int.to_string (i + 1) in
            (Some (name, e), Ast_builder.Default.evar ~loc name))
    in
    List.fold_right named
      ~init:(f (List.map named ~f:snd))
      ~f:(fun (binding, _) body ->
        match binding with
        | None -> body
        | Some (name, e) ->
            [%expr
              let [%p Ast_builder.Default.pvar ~loc name] = [%e e] in
              [%e body]])

let expr_expander_with_punning translate ~loc ~path:_ payload =
  match payload with
  | { pexp_desc = Pexp_let (recflag, bindings, body); _ } ->
      (* We are at the %op/%cd annotation level: do not tranlsate the body. *)
      let vbss, bindings =
        List.unzip
        @@ List.map bindings ~f:(fun vb ->
            let vbs, v = translate ?ident_label:(Some vb.pvb_pat) vb.pvb_expr in
            (vbs, { vb with pvb_expr = v }))
      in
      let expr = { payload with pexp_desc = Pexp_let (recflag, bindings, body) } in
      let_opt ~loc (reduce_vbss vbss) expr
  | expr ->
      let vbs, expr = translate ?ident_label:None expr in
      let_opt ~loc vbs expr

let flatten_str ~loc ~path:_ items =
  match items with
  | [ x ] -> x
  | _ ->
      Ast_helper.Str.include_
        { pincl_mod = Ast_helper.Mod.structure items; pincl_loc = loc; pincl_attributes = [] }

let translate_str translate ({ pstr_desc; pstr_loc = loc; _ } as str) =
  match pstr_desc with
  | Pstr_eval (expr, attrs) ->
      let expr = expr_expander_with_punning translate ~loc ~path:() expr in
      { str with pstr_desc = Pstr_eval (expr, attrs) }
  | Pstr_value (recf, bindings) ->
      let f vb =
        let loc = vb.pvb_loc in
        let vbs, v = translate ?ident_label:(Some vb.pvb_pat) vb.pvb_expr in
        let v = let_opt ~loc vbs v in
        { vb with pvb_expr = v }
      in
      { str with pstr_desc = Pstr_value (recf, List.map bindings ~f) }
  | _ -> str

let str_expander_with_punning translate ~loc ~path (payload : structure_item list) =
  flatten_str ~loc ~path @@ List.map payload ~f:(translate_str translate)

(* Build the [(arg-name, expr)] for one axis kind from its [(dim_expr, basis option)] pairs. If any
   axis carries a tensor-literal basis label, emit [<kind>_axes = [(basis, dim); …]] (unlabelled
   axes in that kind take the reserved ["default"] tag); otherwise [<kind>_dims = [dim; …]]. *)
let axes_or_dims_named ~loc ~kind (pairs : (expression * string option) list) : string * expression
    =
  let open Ast_builder.Default in
  if List.exists pairs ~f:(fun (_, b) -> Option.is_some b) then
    let axes =
      List.map pairs ~f:(fun (dim, b) ->
          let basis = Option.value b ~default:"default" in
          [%expr [%e estring ~loc basis], [%e dim]])
    in
    (kind ^ "_axes", elist ~loc axes)
  else (kind ^ "_dims", elist ~loc (List.map pairs ~f:fst))

let axes_or_dims_arg ~loc ~kind pairs : Ppxlib.arg_label * expression =
  let name, expr = axes_or_dims_named ~loc ~kind pairs in
  (Labelled name, expr)

let ndarray_op ?axis_labels ?label ?node_label ~ndarray_fn expr =
  let loc = expr.pexp_loc in
  let values, batch, output, input = ndarray_constant expr in
  let w_val = [%expr [%e ndarray_fn] [%e values]] in
  let op =
    match axis_labels with
    | None -> w_val
    | Some axis_labels -> [%expr [%e w_val] ~axis_labels:[%e axis_labels]]
  in
  let op = match label with None -> op | Some label -> [%expr [%e op] ~label:[%e label]] in
  let op =
    match node_label with
    | None -> op
    | Some node_label -> [%expr [%e op] ~node_label:[%e node_label]]
  in
  Ast_builder.Default.pexp_apply ~loc op
    [
      axes_or_dims_arg ~loc ~kind:"batch" batch;
      axes_or_dims_arg ~loc ~kind:"input" input;
      axes_or_dims_arg ~loc ~kind:"output" output;
      (Nolabel, [%expr ()]);
    ]

(* Maps [Operation.Make_DSL.O] operator spellings to their [Operation.Make_DSL] function names.
   [ppx_ocannl] preprocesses [ocannl_tensor] and cannot link it; pinned against [Make_DSL.O] and
   [Make_DSL] by [test/operations/ppx_dsl_operators.ml]. *)
let operators =
  Hashtbl.of_alist_exn
    (module String)
    [
      ("*", "matmul");
      ("*.", "pointmul");
      ("+", "add");
      ("**.", "pointpow");
      ("!.", "number");
      ("!..", "number_int");
      ("!%", "bits");
      ("!@", "embed_symbol");
      ("dim", "embed_dim");
      ("-", "sub");
      ("~-", "neg");
      ("/.", "pointdiv");
      ("mul", "pointmul");
      ("div", "pointdiv");
      ("@|", "slice");
      ("<", "lt");
      ("<=", "le");
      ("=", "eq");
      ("<>", "ne");
    ]

(* The operators that [Operation.Make_DSL.O] binds and [operators] does not map: [<] and [<=] with
   the operands swapped. One is qualified as it is spelled, which no DSL binds: written bare it
   would be [O]'s, a tensor with a gradient. Pinned like [operators]. *)
let unmapped_operators = [ ">"; ">=" ]

(* OCaml's operators that can return an initializer, as their result has any type. [Make_DSL.O]
   binds none of them, so each is called as written. An operator that is neither here nor the DSL's
   may be one that [%extend_dsls] added, and is qualified: where it was not added, that is an
   unbound name. Pinned against [Stdlib] and [Make_DSL.O] by the same test. *)
let ocaml_operators = [ "|>"; "@@"; "!" ]
let is_ocaml_operator name = List.mem ocaml_operators name ~equal:String.equal

(* The functions [Operation.Make_DSL.O] binds, beside its primitives, under the name of the
   [Operation.Make_DSL] operation they apply. [%op]'s [open! TDSL.O] shadows any function of such a
   name but one bound under it, so another unqualified call of one is the DSL's. Pinned like
   [operators]. *)
let dsl_function_names =
  [
    "concat";
    "concat_sum";
    "deinterleave_even";
    "deinterleave_odd";
    "einmax1";
    "einsum";
    "einsum1";
    "einsum3";
    "embed_self_id";
    "interleave";
    "offsets";
    "outer_sum";
    "stack";
    "stop_gradient";
    "stretch";
    "threefry4x32";
    "tropical";
    "uint4x32_to_prec_uniform";
    "uniform";
    "uniform1";
    "uniform_at";
    "uniform_at1";
  ]

let dsl_functions = Hash_set.of_list (module String) dsl_function_names

(* The shared primitive tables also serve [%cd]. Restrict their [%op] entries to names [Make_DSL.O]
   binds; the other alphabetic names remain ordinary OCaml functions. Pinned against [Make_DSL.O]
   and the shared primitive tables by [test/operations/ppx_dsl_operators.ml]. *)
let op_primitive_names =
  [
    "+";
    "-";
    "*";
    "<";
    "<=";
    "=";
    "<>";
    "add";
    "sub";
    "mul";
    "div";
    "lt";
    "le";
    "eq";
    "ne";
    "relu";
    "sat01";
    "exp";
    "log";
    "exp2";
    "log2";
    "sin";
    "cos";
    "sqrt";
    "recip";
    "recip_sqrt";
    "neg";
    "tanh";
    "not";
    "uint4x32_to_prec_uniform1";
    "where";
    "fma";
  ]

let op_primitives = Hash_set.of_list (module String) op_primitive_names
let is_op_primitive name = is_primitive_op name && Hash_set.mem op_primitives name

(* Whether the [O] of a DSL binds [name]. *)
let bound_by_dsl_o name =
  Hashtbl.mem operators name || is_op_primitive name
  || List.mem (unmapped_operators @ dsl_function_names) name ~equal:String.equal

(* The name under [O] of a head that the translation generated by [dsl_o_op]. The ghost location
   tells it from one the user qualified. *)
let generated_dsl_head e =
  match e.pexp_desc with
  | Pexp_ident { txt = Ldot (Ldot (_, "O"), name); loc } when loc.loc_ghost -> Some name
  | _ -> None

(* The generated head of an einsum operator or a block tensor, whose named operation has the same
   name and argument order. *)
let generated_dsl_function e = Option.filter (generated_dsl_head e) ~f:(Hash_set.mem dsl_functions)

(* The generated head of [**.] ([power_head]), whose named operation has neither. *)
let is_power_head e = Option.equal String.equal (generated_dsl_head e) (Some "**.")

(* The DSL whose [O] [decl] opens, and that [O], where it is one by its spelling. *)
let opened_dsl_o decl =
  match decl.popen_expr.pmod_desc with
  | Pmod_ident
      {
        txt = Ldot (((Lident ("TDSL" | "NTDSL") | Ldot (_, ("TDSL" | "NTDSL"))) as dsl), "O") as o;
        _;
      } ->
      Some (dsl, o)
  | _ -> None

(* Whether a module name can have another meaning somewhere in [body] than in front of it. In an
   expression only these bind one: [let module], an [open], and an unpacking pattern. The [O] of a
   DSL has no modules. *)
let may_bind_module body =
  let visitor =
    object
      inherit [bool] Ast_traverse.fold as super

      method! expression e found =
        match e.pexp_desc with
        | Pexp_letmodule _ -> true
        | Pexp_open (decl, _) when Option.is_none (opened_dsl_o decl) -> true
        | _ -> found || super#expression e found

      method! pattern p found =
        match p.ppat_desc with Ppat_unpack _ -> true | _ -> found || super#pattern p found
    end
  in
  visitor#expression body false

(* [base], extended until no string in the syntax tree of [expr] equals it. Every name that [expr]
   writes is such a string, in whatever form it is bound or used, so no list of forms can miss one.
   A label or a constant that is no module name only costs a longer name. *)
let fresh_from_strings expr base =
  let used = Hash_set.create (module String) in
  let strings =
    object
      inherit Ast_traverse.iter
      method! string s = Hash_set.add used s
    end
  in
  strings#expression expr;
  fresh_in_set used base

(* [open_expr] is a [let open <decl>] whose [body] is translated. Where the opened module is the [O]
   of a DSL, the generated heads in [body] are taken from it: in [NTDSL.O.(x ++ "i => ")] the user
   chose the DSL. Any other open leaves the heads alone, as the names it brings in are unknown here.
   A DSL opened deeper in [body] has already claimed its own heads. The qualified heads no longer
   use the [open], so it becomes an [open!], which is not reported as unused. Where [body] may
   rebind the DSL's name, the heads go through an alias bound in front of the [open]. The alias
   encloses the path of the [open] and [body], and is named apart from all that is written in
   either; a name that an [open] inside brings in is not seen. Its ghost location tells it from a
   [let module] of the user's. *)
let retarget_opened_dsl open_expr decl body =
  let opened decl body = { open_expr with pexp_desc = Pexp_open (decl, body) } in
  match opened_dsl_o decl with
  | None -> opened decl body
  | Some (dsl, o) ->
      let alias =
        Option.some_if (may_bind_module body)
          (fresh_from_strings (opened decl body) "Ocannl_opened_dsl")
      in
      let o = Option.value_map alias ~default:o ~f:(fun alias -> Ldot (Lident alias, "O")) in
      let found = ref false in
      let retarget =
        object
          inherit Ast_traverse.map as super

          method! expression e =
            match (e.pexp_desc, generated_dsl_head e) with
            | Pexp_open (decl, _), _ when Option.is_some (opened_dsl_o decl) -> e
            | Pexp_ident id, Some name ->
                found := true;
                { e with pexp_desc = Pexp_ident { id with txt = Ldot (o, name) } }
            | _ -> super#expression e
        end
      in
      let body = retarget#expression body in
      if not !found then opened decl body
      else
        let result = opened { decl with popen_override = Override } body in
        Option.value_map alias ~default:result ~f:(fun alias ->
            let loc = { decl.popen_loc with loc_ghost = true } in
            Ast_builder.Default.pexp_letmodule ~loc:open_expr.pexp_loc { txt = Some alias; loc }
              (Ast_builder.Default.pmod_ident ~loc { txt = dsl; loc })
              result)

(* [Ppx_op.translate] applies this head in [**.]'s infix order, base then exponent, keeping a
   literal exponent a float rather than a tensor. Its ghost location tells it from a qualified [**.]
   the user wrote, which keeps its explicit qualifier. *)
let power_head ~loc ~dsl_name = dsl_o_op ~loc ~dsl_name "**."

(* Only tuple grouping looks through these constraints. Numeric and array/list annotations still
   belong to [translate]'s axis-annotation arms, before its general constraint arm. *)
let rec tuple_arity expr =
  match expr.pexp_desc with
  | Pexp_constraint (inner, _) -> tuple_arity inner
  | Pexp_tuple elems -> Some (List.length elems)
  | _ -> None

let qualify_ident ~module_name fn =
  match (shadowed_head_refusal fn, generated_dsl_function fn, fn.pexp_desc) with
  | Some refusal, _, _ -> refusal
  | None, Some name, _ ->
      let loc = fn.pexp_loc in
      Ast_builder.Default.pexp_ident ~loc { txt = Ldot (Lident module_name, name); loc }
  | None, None, Pexp_ident { txt = Lident name; loc } ->
      let op_name = Option.value ~default:name @@ Hashtbl.find operators name in
      Ast_builder.Default.pexp_ident ~loc { txt = Ldot (Lident module_name, op_name); loc }
  | _ -> fn

(* The one walk over the positions where the result of an initializer, or of a definition of
   [%extend_dsls], can sit (gh-ocannl-3218): [e] with [f via binds] applied to each expression next
   below it whose value is that of [e], or [None] where there is none and [e] is the result itself.
   [binds] are the patterns whose names are in scope there and not around [e]. [via] is what leads
   there. [`Block] is a [let], a sequence or an [if]. [`Arm] is a case of a [match], a [try] or an
   applied [function], and the body of a [try]. [`Wrapped] is [let module] or [let exception].
   [`Binding] is the body of a binding operator: the operator is given it as a function, and may
   make another value of its result. [`Constraint] is a type constraint, a coercion or a locally
   abstract type. [`Function] is the body of a function, or a case of one that is not applied.
   [`Dsl_open] and [`Open] are an [open] of a DSL's [O] and of another module. [`Escape] is [[%oc]].

   The function of an application is the caller's to follow.

   [mark_own_names], the qualifier and [Ppx_op.refuse_bits_initializer] each kept a list of these
   forms, and the lists differed. So this one names every form of expression, without a wildcard: a
   new one is a compile error here. *)
let map_results e ~f =
  let map_cases via binds =
    List.map ~f:(fun case -> { case with pc_rhs = f via (case.pc_lhs :: binds) case.pc_rhs })
  in
  let desc =
    match e.pexp_desc with
    | Pexp_let (recflag, bindings, body) ->
        let binds = List.map bindings ~f:(fun vb -> vb.pvb_pat) in
        Some (Pexp_let (recflag, bindings, f `Block binds body))
    | Pexp_sequence (first, body) -> Some (Pexp_sequence (first, f `Block [] body))
    | Pexp_ifthenelse (cond, then_, else_) ->
        Some (Pexp_ifthenelse (cond, f `Block [] then_, Option.map else_ ~f:(f `Block [])))
    | Pexp_match (scrutinee, cases) -> Some (Pexp_match (scrutinee, map_cases `Arm [] cases))
    | Pexp_try (body, cases) -> Some (Pexp_try (f `Arm [] body, map_cases `Arm [] cases))
    | Pexp_apply
        ( ({ pexp_desc = Pexp_function ([], typ, Pfunction_cases (cases, loc, attrs)); _ } as fn),
          ([ (Nolabel, _) ] as args) ) ->
        let cases = Pfunction_cases (map_cases `Arm [] cases, loc, attrs) in
        Some (Pexp_apply ({ fn with pexp_desc = Pexp_function ([], typ, cases) }, args))
    | Pexp_function (params, typ, body) ->
        let binds =
          List.filter_map params ~f:(fun param ->
              match param.pparam_desc with
              | Pparam_val (_, _, pat) -> Some pat
              | Pparam_newtype _ -> None)
        in
        let body =
          match body with
          | Pfunction_body body -> Pfunction_body (f `Function binds body)
          | Pfunction_cases (cases, loc, attrs) ->
              Pfunction_cases (map_cases `Function binds cases, loc, attrs)
        in
        Some (Pexp_function (params, typ, body))
    | Pexp_newtype (name, body) -> Some (Pexp_newtype (name, f `Constraint [] body))
    | Pexp_open (decl, body) ->
        let via = if Option.is_some (opened_dsl_o decl) then `Dsl_open else `Open in
        Some (Pexp_open (decl, f via [] body))
    | Pexp_letmodule (name, module_expr, body) ->
        (* A ghost name is the alias that [retarget_opened_dsl] puts in front of an [open]. *)
        let via = if name.loc.loc_ghost then `Block else `Wrapped in
        Some (Pexp_letmodule (name, module_expr, f via [] body))
    | Pexp_letexception (constructor, body) ->
        Some (Pexp_letexception (constructor, f `Wrapped [] body))
    | Pexp_letop { let_; ands; body } ->
        let binds = List.map (let_ :: ands) ~f:(fun binding -> binding.pbop_pat) in
        Some (Pexp_letop { let_; ands; body = f `Binding binds body })
    | Pexp_constraint (inner, typ) -> Some (Pexp_constraint (f `Constraint [] inner, typ))
    | Pexp_coerce (inner, from, typ) -> Some (Pexp_coerce (f `Constraint [] inner, from, typ))
    | Pexp_extension
        (({ txt = "oc"; _ } as oc), PStr [ ({ pstr_desc = Pstr_eval (body, attrs); _ } as item) ])
      ->
        let item = { item with pstr_desc = Pstr_eval (f `Escape [] body, attrs) } in
        Some (Pexp_extension (oc, PStr [ item ]))
    | Pexp_ident _ | Pexp_constant _ | Pexp_apply _ | Pexp_tuple _ | Pexp_construct _
    | Pexp_variant _ | Pexp_record _ | Pexp_field _ | Pexp_setfield _ | Pexp_array _ | Pexp_while _
    | Pexp_for _ | Pexp_send _ | Pexp_new _ | Pexp_setinstvar _ | Pexp_override _ | Pexp_assert _
    | Pexp_lazy _ | Pexp_poly _ | Pexp_object _ | Pexp_pack _ | Pexp_extension _ | Pexp_unreachable
      ->
        None
  in
  Option.map desc ~f:(fun pexp_desc -> { e with pexp_desc })

(* Where a name that an initializer binds itself heads its result, it is the user's function and not
   the DSL's (gh-ocannl-3200), and so it is in a definition of [%extend_dsls] (gh-ocannl-3212). This
   is read on the source, before [translate] adds a label to the head, uncurries its tuple or
   replaces the head of [**.]: [[%oc]] prevents all three. The attribute outlives it and keeps the
   head from being qualified, or read as a named einsum form. Under the user's own [[%oc]] the head
   gets one too, as the qualifier removes the user's from the result of a definition before
   [translate] runs; [unmark_own_names] drops the one that is left over otherwise. Calls elsewhere,
   in an operand or in a binding's right-hand side, are never qualified: there [translate] marks the
   [replaced_operator]s that the definition binds, and the other names get the ordinary translation.

   The binders are [let], [let rec], binding operators, function parameters, and [match], [function]
   and [try] patterns, each in its own scope. The names an [open] brings in are unknown here. A name
   bound outside the [open] stays marked under it, so that OCaml picks between the two. Only under
   the [O] of a DSL are the names known, by [bound_by_dsl_o]: they are the DSL's again.

   The result is followed by [map_results], and through the function of an application, of a [|>]
   and of a [@@].

   A [|>] whose function returns only names of its own gets the attribute itself: in [%extend_dsls]
   the qualifier then leaves it to [translate], which reads it like one without the attribute
   (gh-ocannl-3218). A [|>] of any other function stays refused there.

   A name that the initializer does not bind but the definition around it does is ambiguous where
   the qualifier would prefix it: [refuse_shadowed] gives the error for it, which the name carries
   to the qualifier (gh-ocannl-3219), but not under the [O] of a DSL that the initializer opens and
   that has the name. It is told whether the source applies the name, as the translation applies
   some that it does not. Only the qualifier knows whether it prefixes a name -- in a [match] it
   leaves this one. One of the [ocaml_operators] is never prefixed. A [replaced_operator] is called
   as written too, but not under an [[%oc]]: [translate] does not enter that one, and the qualifier
   does. *)
let mark_own_names ?(refuse_shadowed = fun ~applied:_ ~loc:_ _ -> None) expr =
  let bind own pats = Set.union_list (module String) (own :: List.map pats ~f:collect_pat_idents) in
  (* Whether the walk has met a result that is no name of the user's own. *)
  let foreign = ref false in
  let rec mark ~applied ~escaped ~under_dsl_o own e =
    let mark_applied = mark ~applied:true ~escaped ~under_dsl_o own in
    let mark_inner via binds inner =
      let own = if List.is_empty binds then own else bind own binds in
      match via with
      | `Escape -> mark ~applied ~escaped:true ~under_dsl_o own inner
      | `Dsl_open ->
          let own = Set.filter own ~f:(Fn.non bound_by_dsl_o) in
          mark ~applied ~escaped ~under_dsl_o:true own inner
      | `Block | `Arm | `Wrapped | `Binding | `Constraint | `Function | `Open ->
          mark ~applied ~escaped ~under_dsl_o own inner
    in
    match e.pexp_desc with
    | Pexp_ident { txt = Lident name; _ } when Set.mem own name -> mark_own_name e
    | Pexp_ident { txt = Lident name; loc } when not (is_ocaml_operator name) ->
        foreign := true;
        if under_dsl_o && bound_by_dsl_o name then e
        else
          Option.value_map (refuse_shadowed ~applied ~loc name) ~default:e ~f:(fun refusal ->
              mark_shadowed_head ~refusal e)
    | Pexp_apply
        (({ pexp_desc = Pexp_ident { txt = Lident "|>"; _ }; _ } as pipe), [ arg; (label, fn) ])
      when not (Set.mem own "|>") ->
        let foreign_before = !foreign in
        foreign := false;
        let fn = mark_applied fn in
        let pipe = if !foreign then pipe else with_own_name_attr pipe in
        foreign := !foreign || foreign_before;
        { e with pexp_desc = Pexp_apply (pipe, [ arg; (label, fn) ]) }
    | Pexp_apply
        (({ pexp_desc = Pexp_ident { txt = Lident "@@"; _ }; _ } as apply), [ (label, fn); arg ])
      when not (Set.mem own "@@") ->
        let fn = mark_applied fn in
        foreign := true;
        { e with pexp_desc = Pexp_apply (apply, [ (label, fn); arg ]) }
    | Pexp_apply (fn, args) when (not escaped) && Option.is_some (replaced_operator e) ->
        let own_operator = Option.exists (replaced_operator e) ~f:(Set.mem own) in
        if not own_operator then foreign := true;
        { e with pexp_desc = Pexp_apply ((if own_operator then mark_own_name fn else fn), args) }
    | Pexp_apply (fn, args) -> { e with pexp_desc = Pexp_apply (mark_applied fn, args) }
    | _ ->
        Option.value_or_thunk (map_results e ~f:mark_inner) ~default:(fun () ->
            foreign := true;
            e)
  in
  mark ~applied:false ~escaped:false ~under_dsl_o:false (Set.empty (module String)) expr

let unmark_own_names =
  object
    inherit Ast_traverse.map as super

    method! expression e =
      match e with
      | [%expr [%oc [%e? name]]] when is_own_name name -> super#expression name
      | _ -> super#expression e

    method! attributes attrs =
      List.filter attrs ~f:(fun a -> not (is_own_name_attr a || is_shadowed_head_attr a))
  end

(* After translation the head of a destructured tuple call is a local binder. Qualify the primitives
   of such calls on the source instead, and those of constrained calls with them. A constrained
   tuple stays a single application argument so [loop_grouping] translates its elements and OCaml
   checks its type before the curried call. *)
let qualify_primitive_application ~target ~is_primitive expr =
  (* An extension can return a closure whose body needs a tensor. A constraint on its call or head
     has always left that call to [O], even in tail position. *)
  let rec peel e =
    match (target, e.pexp_desc) with
    | `Initializer, Pexp_constraint (inner, typ) ->
        let bare, restore = peel inner in
        (bare, fun inner -> { e with pexp_desc = Pexp_constraint (restore inner, typ) })
    | _ -> (e, Fn.id)
  in
  let constrained e = match e.pexp_desc with Pexp_constraint _ -> true | _ -> false in
  let app, restore_call = peel expr in
  let loc = app.pexp_loc in
  match app.pexp_desc with
  | Pexp_apply (fn, args) -> (
      let bare, restore_head = peel fn in
      match bare.pexp_desc with
      | Pexp_ident { txt = Lident name; _ } when is_primitive name -> (
          let module_name = match target with `Initializer -> "NTDSL" | `Extension m -> m in
          let head = restore_head (qualify_ident ~module_name bare) in
          let apply head args =
            Some (restore_call { app with pexp_desc = Pexp_apply (head, args) })
          in
          let tuple =
            match args with
            | [ (Nolabel, arg) ] -> (
                match tuple_arity arg with
                | Some 2 when Hashtbl.mem binary_ops name -> Some (`Binary, arg)
                | Some 3 when Hashtbl.mem ternary_ops name -> Some (`Ternary, arg)
                | _ -> None)
            | _ -> None
          in
          match tuple with
          | Some (_, { pexp_desc = Pexp_tuple elems; _ }) -> (
              match target with
              | `Initializer when not (constrained expr || constrained fn) -> None
              | _ -> apply head (List.map elems ~f:(fun e -> (Nolabel, e))))
          | Some (`Binary, _) -> apply [%expr fun (__a, __b) -> [%e head] __a __b] args
          | Some (`Ternary, _) -> apply [%expr fun (__a, __b, __c) -> [%e head] __a __b __c] args
          | None when constrained expr || constrained fn -> apply head args
          | None -> None)
      | _ -> None)
  | _ -> None

let add_module_qualifier_to_applied_function ?(module_name = "NTDSL")
    ?(is_primitive = fun _ -> false) ?(shadows_dsl = fun _ -> false) ?(before_translation = false)
    expr =
  let is_ident_of names e =
    match e.pexp_desc with
    | Pexp_ident { txt = Lident name; _ } -> List.mem names name ~equal:String.equal
    | _ -> false
  in
  let rec decompose_app expr acc =
    match expr.pexp_desc with
    | Pexp_apply (fn, args) -> decompose_app fn (args @ acc)
    | _ -> (expr, acc)
  in
  (* Whether the DSL's [O] has the name of this head, bare or generated, or can have it by an
     extension as an operator that is not OCaml's, and nothing around the initializer binds it. *)
  let is_dsl_head ~shadows_dsl fn =
    match fn.pexp_desc with
    | Pexp_ident { txt = Lident name; _ } ->
        (is_operator_in_ocaml name || Hashtbl.mem operators name || is_primitive name
       || Hash_set.mem dsl_functions name)
        && not (is_ocaml_operator name || shadows_dsl name)
    | _ -> Option.is_some (generated_dsl_function fn)
  in
  (* An operator that no DSL has, and that is not OCaml's nor bound around the initializer. *)
  let is_unknown_operator ~shadows_dsl name =
    is_operator_in_ocaml name
    && not (bound_by_dsl_o name || is_ocaml_operator name || shadows_dsl name)
  in
  (* An application with nothing to qualify is left whole, as the translation reads a [()] and a
     [|>] of one application at a time. *)
  let is_left_whole ~shadows_dsl ~position expr =
    let fn = fst (decompose_app expr []) in
    match fn.pexp_desc with
    | Pexp_ident { txt; _ } -> (
        (is_own_name fn && Option.is_none (shadowed_head_refusal fn))
        || ((not before_translation)
           && match txt with Lident name -> is_ocaml_operator name | _ -> false)
        ||
        match (position, txt) with
        | `Arm, _ -> not (is_dsl_head ~shadows_dsl fn)
        | `Operators, Lident name -> not (is_unknown_operator ~shadows_dsl name)
        | (`Operators | `As_written), _ -> true
        | (`Result | `Function | `Opened), _ -> false)
    | _ -> true
  in
  let drop_absent_label =
    List.filter ~f:(function Optional "label", [%expr None] -> false | _ -> true)
  in
  (* A constraint along the head of an operator application stays in place (gh-ocannl-3167). *)
  let rec constrained_head e =
    match e.pexp_desc with
    | Pexp_constraint _ -> true
    | Pexp_apply (fn, _) -> constrained_head fn
    | _ -> false
  in
  let rec qualify_head e =
    match e.pexp_desc with
    | Pexp_constraint (inner, typ) ->
        { e with pexp_desc = Pexp_constraint (qualify_head inner, typ) }
    | Pexp_apply (fn, args) -> (
        let fn = qualify_head fn in
        match drop_absent_label args with
        | [] -> fn
        | args -> { e with pexp_desc = Pexp_apply (fn, args) })
    | _ -> qualify_ident ~module_name e
  in
  let is_constrained_dsl_call ~shadows_dsl ~position expr =
    let rec head e =
      match e.pexp_desc with Pexp_constraint (e, _) | Pexp_apply (e, _) -> head e | _ -> e
    in
    let head = head expr in
    (match position with `Result | `Arm -> true | _ -> false)
    && constrained_head expr
    && (not (is_own_name head))
    && is_dsl_head ~shadows_dsl head
    (* The named forms of these take their operands in the other order. *)
    && not (is_power_head head || is_ident_of [ "**."; "@|" ] head)
  in
  (* Where [expr] stands says what is qualified there (gh-ocannl-3218). At [`Result], and in the
     body of a function at [`Function], it is the head of an application, whatever its name. At an
     [`Arm] it is a name of the DSL or an unknown operator: the user's own functions are called
     there without an escape, as under a constraint and in the forms that were once not entered. At
     [`Operators] it is an unknown operator only, as a function in an arm may return a tensor, and
     the body of a binding operator too. [`Opened] is as [`Result], but what is not directly in a
     [`Block] below stays as written: under an [open], as the module can bring in any name, and in
     [%extend_dsls]. [`As_written] is nothing.

     So an unknown operator is an unbound name of the DSL wherever no [open] can have brought it in,
     and never a call of a function around the definition. [shadows_dsl] is the parameter of that
     name, less what an [open] of a DSL's [O] gives back to the DSL. *)
  let enter position via =
    match (via, position) with
    | (`Block | `Escape | `Dsl_open), _ -> position
    | _, `As_written -> `As_written
    | `Open, (`Result | `Function | `Opened) -> `Opened
    | `Open, (`Arm | `Operators) -> `As_written
    | `Function, (`Result | `Function) -> `Function
    | `Function, `Opened -> `Opened
    | `Function, (`Arm | `Operators) | `Binding, (`Result | `Function | `Arm | `Operators) ->
        `Operators
    | (`Arm | `Wrapped | `Constraint), (`Result | `Arm) -> `Arm
    | (`Arm | `Wrapped | `Constraint), (`Function | `Operators) -> `Operators
    | (`Arm | `Wrapped | `Binding | `Constraint), `Opened -> `As_written
  in
  let rec process_expr ~shadows_dsl ~position expr =
    match position with
    | `As_written -> expr
    | _ when before_translation ->
        qualify_primitive_application ~target:(`Extension module_name) ~is_primitive expr
        |> Option.value_or_thunk ~default:(fun () -> process_other ~shadows_dsl ~position expr)
    | _ -> process_other ~shadows_dsl ~position expr
  (* The unknown operators in the function of an application, where that is no name. At [`Opened]
     only a [|>] or a [@@] is a call of the result's own function: another can be the module's. *)
  and process_function ~shadows_dsl ~position expr =
    let operators = process_expr ~shadows_dsl ~position:`Operators in
    let rec process expr =
      match expr.pexp_desc with
      | Pexp_apply (({ pexp_desc = Pexp_ident { txt = Lident name; _ }; _ } as fn), args) -> (
          let is_ocaml = not (is_own_name fn || shadows_dsl name) in
          match (name, args) with
          | "|>", [ arg; (label, fn') ] when is_ocaml ->
              { expr with pexp_desc = Pexp_apply (fn, [ arg; (label, operators fn') ]) }
          | "@@", [ (label, fn'); arg ] when is_ocaml ->
              { expr with pexp_desc = Pexp_apply (fn, [ (label, operators fn'); arg ]) }
          | _ -> expr)
      | Pexp_apply (({ pexp_desc = Pexp_apply _; _ } as fn), args) ->
          { expr with pexp_desc = Pexp_apply (process fn, args) }
      | Pexp_apply (fn, args) when not (Poly.equal position `Opened) ->
          { expr with pexp_desc = Pexp_apply (operators fn, args) }
      | _ -> expr
    in
    process expr
  and process_other ~shadows_dsl ~position expr =
    let loc = expr.pexp_loc in
    let process_inner via _ inner =
      let shadows_dsl =
        match via with
        | `Dsl_open -> fun name -> shadows_dsl name && not (bound_by_dsl_o name)
        | _ -> shadows_dsl
      in
      process_expr ~shadows_dsl ~position:(enter position via) inner
    in
    match expr.pexp_desc with
    | Pexp_apply (({ pexp_desc = Pexp_ident { txt; _ }; _ } as head), args)
      when (is_power_head head || (before_translation && Poly.equal txt (Lident "**.")))
           && List.count args ~f:(function Nolabel, _ -> true | _ -> false) = 2
           && not (Poly.equal position `Operators) -> (
        (* An initializer reaches this rewrite with a generated ghost head (gh-ocannl-2274).
           [%extend_dsls] reaches it earlier, with the bare [**.] (gh-ocannl-2320). The named
           [pointpow] takes the exponent first and uses the target module's gradient policy. Leave
           the absent label for [param] to supply. *)
        let labelled, operands =
          List.partition_tf args ~f:(function Nolabel, _ -> false | _ -> true)
        in
        let labelled = drop_absent_label labelled in
        (* Before translation, moving the exponent out of the infix form takes it away from the arm
           that converts bare integers. Convert here and wrap the OCaml value in [%oc] for generic
           translation. A user escape already supplies that layer. After translation a bare integer
           was already converted, so an integer here came from an escape. *)
        let exponent_value exponent =
          if not before_translation then exponent
          else
            match exponent.pexp_desc with
            | Pexp_extension ({ txt = "oc"; _ }, _) -> exponent
            | desc ->
                let loc = exponent.pexp_loc in
                let exponent =
                  match desc with
                  | Pexp_constant (Pconst_integer (_, None)) ->
                      [%expr Stdlib.Float.of_int [%e exponent]]
                  | _ -> exponent
                in
                [%expr [%oc [%e exponent]]]
        in
        (* Before translation a numeric base is not yet the [number] call [translate] makes of it,
           which allocates a tensor: only a variable stays free of effects. *)
        let base_has_no_effect base =
          if before_translation then match base.pexp_desc with Pexp_ident _ -> true | _ -> false
          else has_no_effect base
        in
        let pointpow exponent base =
          Ast_builder.Default.pexp_apply ~loc
            (Ast_builder.Default.pexp_ident ~loc
               { txt = Ldot (Lident module_name, "pointpow"); loc })
            (labelled @ [ (Nolabel, exponent_value exponent); (Nolabel, base) ])
        in
        (* The infix application evaluates the exponent first, as OCaml runs arguments right to
           left. Swapped, an effectful base would run first: bind the exponent before it. *)
        match operands with
        | [ (_, base); (_, exponent) ] when base_has_no_effect base -> pointpow exponent base
        | [ (_, base); (_, exponent) ] ->
            (* An effectful exponent is let-bound, so its right-hand side is the converted, wrapped
               value. The name standing for it is no integer literal, so it is not converted again;
               before translation it gets an [%oc] wrap of its own, which [translate] strips. *)
            let bound = if has_no_effect exponent then exponent else exponent_value exponent in
            in_source_order ~loc ~prefix:"__exponent" [ bound; base ] ~f:(function
              | [ exponent; base ] -> pointpow exponent base
              | _ -> expr)
        | _ -> expr)
    | Pexp_apply ({ pexp_desc = Pexp_function ([], _, Pfunction_cases _); _ }, [ (Nolabel, _) ]) ->
        Option.value (map_results expr ~f:process_inner) ~default:expr
    | Pexp_apply _ when is_constrained_dsl_call ~shadows_dsl ~position expr -> qualify_head expr
    | Pexp_apply _ when is_left_whole ~shadows_dsl ~position expr ->
        process_function ~shadows_dsl ~position expr
    | Pexp_apply (_, _) -> (
        let fn, args = decompose_app expr [] in
        let qualified_fn = qualify_ident ~module_name fn in
        let args =
          match fn with
          | { pexp_desc = Pexp_ident { txt = Lident name; _ }; _ }
            when Hashtbl.mem operators name || ((not before_translation) && is_primitive name) ->
              (* [Ppx_op.translate] supplies the O operator's absent label. Leave it unapplied on
                 the qualified operation: the initializer still needs a full [Tensor.op_fun], whose
                 label will be supplied by [param]. The extend_dsls caller reaches this helper
                 before translation, so has no generated label to remove. *)
              drop_absent_label args
          | _ when Option.is_some (generated_dsl_function fn) -> drop_absent_label args
          | _ -> args
        in
        let apply args = Ast_builder.Default.pexp_apply ~loc qualified_fn args in
        let is_positional = function Nolabel, _ -> true | _ -> false in
        match fn.pexp_desc with
        | Pexp_ident { txt = Lident "@|"; _ } -> (
            let positional, labelled = List.partition_tf args ~f:is_positional in
            match positional with
            | [ (_, source); (_, index) ] ->
                (* [(@|)] declares its optional label first, so OCaml evaluates the index, then the
                   source, then the label, regardless of where the label was passed. [slice] takes
                   the index first and declares its label after both operands. *)
                let labels, values = List.unzip labelled in
                in_source_order ~loc ~prefix:"__slice_arg" (index :: source :: values) ~f:(function
                  | index :: source :: values ->
                      apply (List.zip_exn labels values @ [ (Nolabel, index); (Nolabel, source) ])
                  | _ -> apply args)
            | _ -> apply args)
        | _ -> apply args)
    | Pexp_ident { txt = Lident name; _ } when is_unknown_operator ~shadows_dsl name -> (
        match position with
        | (`Result | `Function | `Arm | `Operators) when not (is_own_name expr) ->
            qualify_ident ~module_name expr
        | _ -> expr)
    | Pexp_extension ({ txt = "oc"; _ }, PStr [ { pstr_desc = Pstr_eval (e, _); _ } ])
      when not (is_own_name e) ->
        if before_translation then e else process_expr ~shadows_dsl ~position e
    | Pexp_extension _ -> expr
    | _ -> Option.value (map_results expr ~f:process_inner) ~default:expr
  in
  (* A type constraint around an initializer, or along its operator's head, keeps its place
     (gh-ocannl-3167). Only the initializer itself is read this way: a constrained call in the body
     of a [let], an [open] or a function may name the user's own function, or return a tensor. So
     may one of a head that the DSL does not bind: it stays as written. *)
  let rec operator_head e =
    match e.pexp_desc with
    | Pexp_constraint (e, _) | Pexp_apply (e, _) -> operator_head e
    | Pexp_ident { txt = Lident name; _ }
      when Hashtbl.mem operators name || is_primitive name
           || (Hash_set.mem dsl_functions name && not (shadows_dsl name)) ->
        Some name
    | _ when is_power_head e -> Some "**."
    | _ -> generated_dsl_function e
  in
  let process_result =
    process_expr ~shadows_dsl ~position:(if before_translation then `Opened else `Result)
  in
  let rec process_initializer expr =
    match (expr.pexp_desc, operator_head expr) with
    | Pexp_constraint (inner, typ), Some _ ->
        { expr with pexp_desc = Pexp_constraint (process_initializer inner, typ) }
    (* The named forms of these two take their operands in the other order, while a constraint on
       the head or between the operands is written for the infix order: it cannot stay in place. *)
    | Pexp_apply _, Some ("**." | "@|") -> process_result expr
    | Pexp_apply _, Some _ when constrained_head expr -> qualify_head expr
    | _ -> process_result expr
  in
  match expr with
  | _ when before_translation -> process_result expr
  (* The escape of a whole initializer turns the qualifier off. *)
  | [%expr [%oc [%e? e]]] -> if is_own_name e then expr else e
  | _ -> process_initializer expr
