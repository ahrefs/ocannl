open Base

type site = {
  file : string;
  start_line : int;
  end_line : int;
  start_char : int option;
  end_char : int option;
  example : string;
}

let compare_int_opt = Option.compare Int.compare

let compare_file_def (f1, d1) (f2, d2) =
  Comparable.lexicographic
    [ (fun (a, _) (b, _) -> String.compare a b); (fun (_, a) (_, b) -> String.compare a b) ]
    (f1, d1) (f2, d2)

let compare_site =
  Comparable.lexicographic
    [
      (fun (a : site) (b : site) -> String.compare a.file b.file);
      (fun a b -> Int.compare a.start_line b.start_line);
      (fun a b -> Int.compare a.end_line b.end_line);
      (fun a b -> compare_int_opt a.start_char b.start_char);
      (fun a b -> compare_int_opt a.end_char b.end_char);
      (fun a b -> String.compare a.example b.example);
    ]

type parsed_log = { raw_count : int; sites : site list }
type attributed_site = { site : site; enclosing_def : string }
type def_count = { file : string; enclosing_def : string; count : int; lines : int list }
type report = { raw_count : int; unique_count : int; filtered_out : int; by_def : def_count list }
type tsv_row = { file : string; enclosing_def : string; count : int }

let compare_tsv_row (a : tsv_row) (b : tsv_row) =
  match compare_file_def (a.file, a.enclosing_def) (b.file, b.enclosing_def) with
  | 0 -> Int.compare a.count b.count
  | c -> c

let equal_tsv_row a b = compare_tsv_row a b = 0

type diff_result = {
  base_total : int;
  head_total : int;
  removed : tsv_row list;
  added : tsv_row list;
  changed : (string * string * int * int) list;
  unchanged_defs : int;
  unchanged_sites : int;
}

let is_ident_char = function
  | 'A' .. 'Z' | 'a' .. 'z' | '0' .. '9' | '_' | '\'' -> true
  | _ -> false

let validate_ctor_name name =
  if String.is_empty name then Error "constructor name must not be empty"
  else if not (Char.is_uppercase name.[0]) then
    Error (Printf.sprintf "constructor name %S must start with an uppercase ASCII letter" name)
  else if not (String.for_all name ~f:is_ident_char) then
    Error (Printf.sprintf "constructor name %S contains non-identifier characters" name)
  else Ok ()

let contains_whole_ident ~ident text =
  let n = String.length ident in
  let len = String.length text in
  let rec loop pos =
    if pos + n > len then false
    else
      match String.substr_index text ~pos ~pattern:ident with
      | None -> false
      | Some idx ->
          let before_ok = idx = 0 || not (is_ident_char text.[idx - 1]) in
          let after_idx = idx + n in
          let after_ok = after_idx = len || not (is_ident_char text.[after_idx]) in
          if before_ok && after_ok then true else loop (idx + 1)
  in
  loop 0

let filter_by_ctor ~ctor sites =
  match validate_ctor_name ctor with
  | Error _ as e -> e
  | Ok () ->
      let kept, dropped =
        List.partition_tf sites ~f:(fun s -> contains_whole_ident ~ident:ctor s.example)
      in
      Ok (kept, List.length dropped)

type pending_loc = {
  p_file : string;
  p_start_line : int;
  p_end_line : int;
  p_start_char : int option;
  p_end_char : int option;
}

let parse_pos_int s = match Int.of_string_opt s with Some n when n >= 1 -> Some n | _ -> None
let parse_nonneg_int s = match Int.of_string_opt s with Some n when n >= 0 -> Some n | _ -> None

let parse_line_range rest =
  match String.chop_prefix rest ~prefix:"line " with
  | Some after -> ( match parse_pos_int after with Some l -> Some (l, l) | None -> None)
  | None -> (
      match String.chop_prefix rest ~prefix:"lines " with
      | Some after -> (
          match String.lsplit2 after ~on:'-' with
          | Some (a, b) -> (
              match (parse_pos_int a, parse_pos_int b) with
              | Some l1, Some l2 when l2 >= l1 -> Some (l1, l2)
              | _ -> None)
          | None -> None)
      | None -> None)

let parse_char_range s =
  match String.chop_prefix s ~prefix:"characters " with
  | None -> None
  | Some after -> (
      match String.lsplit2 after ~on:'-' with
      | Some (a, b) -> (
          match (parse_nonneg_int a, parse_nonneg_int b) with
          | Some c1, Some c2 -> Some (c1, c2)
          | _ -> None)
      | None -> None)

let parse_file_header line =
  match String.chop_prefix line ~prefix:"File \"" with
  | None -> None
  | Some rest -> (
      match String.chop_suffix rest ~suffix:":" with
      | None -> None
      | Some body -> (
          match String.substr_index body ~pattern:"\", line" with
          | None -> None
          | Some quote_idx -> (
              let file = String.prefix body quote_idx in
              let after_quote = String.drop_prefix body (quote_idx + 3) in
              if String.is_empty file then None
              else
                match String.lsplit2 after_quote ~on:',' with
                | None -> (
                    match parse_line_range after_quote with
                    | Some (p_start_line, p_end_line) ->
                        Some
                          {
                            p_file = file;
                            p_start_line;
                            p_end_line;
                            p_start_char = None;
                            p_end_char = None;
                          }
                    | None -> None)
                | Some (line_part, char_part) -> (
                    match
                      (parse_line_range line_part, parse_char_range (String.lstrip char_part))
                    with
                    | Some (p_start_line, p_end_line), Some (c1, c2) ->
                        Some
                          {
                            p_file = file;
                            p_start_line;
                            p_end_line;
                            p_start_char = Some c1;
                            p_end_char = Some c2;
                          }
                    | _ -> None))))

let is_contextual_excerpt_line line =
  if String.equal line "..." then true
  else
    let stripped = String.lstrip line in
    if String.is_empty stripped then false
    else if
      String.for_all stripped ~f:(fun c -> Char.equal c '^' || Char.equal c '~' || Char.equal c ' ')
      && String.exists stripped ~f:(fun c -> Char.equal c '^' || Char.equal c '~')
    then true
    else
      match String.lsplit2 stripped ~on:'|' with
      | None -> false
      | Some (lhs, _) ->
          let num = String.rstrip lhs in
          (not (String.is_empty num)) && String.for_all num ~f:Char.is_digit

let is_warning_8_header line =
  String.is_prefix line ~prefix:"Warning 8 [partial-match]:"
  || String.is_prefix line ~prefix:"Warning 8:"

let is_nonzero_command_exit line =
  match String.chop_prefix line ~prefix:"Command exited with code " with
  | None -> (
      match String.chop_prefix line ~prefix:"exit: " with
      | None -> false
      | Some rest -> (
          match Int.of_string_opt (String.strip rest) with
          | Some 0 -> false
          | Some _ -> true
          | None -> false))
  | Some rest -> (
      let code_str = String.rstrip rest ~drop:(fun c -> Char.equal c '.' || Char.is_whitespace c) in
      match Int.of_string_opt code_str with Some 0 -> false | Some _ -> true | None -> true)

let parse_log text =
  let lines = String.split_lines text in
  let rec check_fatal idx = function
    | [] -> Ok ()
    | line :: rest ->
        if String.is_substring line ~substring:"...TRUNCATED BY DUNE..." then
          Error
            (Printf.sprintf
               "log line %d: Dune truncated action output (...TRUNCATED BY DUNE..., ~100 KB \
                per-action buffer cap); re-run with OCAMLPARAM='_,warn-error=-a,error-style=short' \
                or dune build --no-buffer -j 1"
               idx)
        else if String.mem line '\027' then
          Error
            (Printf.sprintf "log line %d: log contains ANSI escape codes; re-run with CLICOLOR=0"
               idx)
        else if String.is_prefix line ~prefix:"Error:" || String.is_prefix line ~prefix:"Error ("
        then
          Error
            (Printf.sprintf
               "log line %d: compiler error in probe log (%s); ensure \
                OCAMLPARAM='_,warn-error=-a,error-style=short' and fix any type errors before \
                counting"
               idx line)
        else if is_nonzero_command_exit line || String.is_prefix line ~prefix:"Command got signal "
        then
          Error
            (Printf.sprintf
               "log line %d: build command failed (%s); fix build errors before counting" idx line)
        else check_fatal (idx + 1) rest
  in
  match check_fatal 1 lines with
  | Error _ as e -> e
  | Ok () -> (
      let rec scan idx pending acc = function
        | [] -> Ok (List.rev acc)
        | line :: rest -> (
            match parse_file_header line with
            | Some loc -> scan (idx + 1) (Some loc) acc rest
            | None ->
                if is_warning_8_header line then
                  match pending with
                  | None ->
                      Error
                        (Printf.sprintf
                           "log line %d: Warning 8 without a preceding parsed File location header"
                           idx)
                  | Some loc ->
                      let is_example_stop l =
                        String.is_empty (String.strip l)
                        || Option.is_some (parse_file_header l)
                        || String.is_prefix l ~prefix:"Warning "
                        || String.is_prefix l ~prefix:"(cd "
                        || String.is_prefix l ~prefix:"exit: "
                        || String.is_prefix l ~prefix:"test-run:"
                        || String.is_prefix l ~prefix:"EXECUTION "
                      in
                      let rec take_example ex_acc rem cur_idx =
                        match rem with
                        | l :: tl when not (is_example_stop l) ->
                            take_example (l :: ex_acc) tl (cur_idx + 1)
                        | _ -> (List.rev ex_acc, rem, cur_idx)
                      in
                      let ex_lines, rem, next_idx = take_example [] rest (idx + 1) in
                      let site =
                        {
                          file = loc.p_file;
                          start_line = loc.p_start_line;
                          end_line = loc.p_end_line;
                          start_char = loc.p_start_char;
                          end_char = loc.p_end_char;
                          example = String.concat ~sep:"\n" ex_lines;
                        }
                      in
                      scan next_idx None (site :: acc) rem
                else if String.is_prefix line ~prefix:"Warning " then scan (idx + 1) None acc rest
                else if Option.is_some pending && is_contextual_excerpt_line line then
                  scan (idx + 1) pending acc rest
                else scan (idx + 1) None acc rest)
      in
      match scan 1 None [] lines with
      | Error _ as e -> e
      | Ok raw_sites ->
          let raw_count = List.length raw_sites in
          let sites = List.dedup_and_sort raw_sites ~compare:compare_site in
          Ok { raw_count; sites })

let rec pat_name (pat : Ppxlib.Parsetree.pattern) =
  match pat.ppat_desc with
  | Ppat_var { txt; _ } -> txt
  | Ppat_constraint (p, _) | Ppat_open (_, p) -> pat_name p
  | Ppat_alias (_, { txt; _ }) -> txt
  | Ppat_construct ({ txt = Lident "()"; _ }, None) -> "()"
  | Ppat_constant (Pconst_string (s, _, _))
    when (not (String.is_empty s))
         && not
              (String.exists s ~f:(fun c ->
                   Char.equal c '\t' || Char.equal c '\n' || Char.equal c '\r')) ->
      s
  | Ppat_tuple ps -> (
      let names =
        List.filter_map ps ~f:(fun p ->
            let n = pat_name p in
            if String.equal n "_" || String.equal n "()" then None else Some n)
      in
      match names with [] -> "_" | _ -> String.concat ~sep:"," names)
  | _ -> "_"

let rec is_function_expr (expr : Ppxlib.Parsetree.expression) =
  match expr.pexp_desc with
  | Pexp_function _ -> true
  | Pexp_constraint (e, _)
  | Pexp_coerce (e, _, _)
  | Pexp_newtype (_, e)
  | Pexp_poly (e, _)
  | Pexp_open (_, e)
  | Pexp_letmodule (_, _, e)
  | Pexp_let (_, _, e) ->
      is_function_expr e
  | Pexp_extension (_, PStr [ { pstr_desc = Pstr_eval (e, _); _ } ]) -> is_function_expr e
  | _ -> false

let pos_in_loc ~(loc : Ppxlib.Location.t) (line, col_opt) =
  let sl = loc.loc_start.pos_lnum in
  let el = loc.loc_end.pos_lnum in
  match col_opt with
  | None -> sl <= line && line <= el
  | Some col ->
      let sc = loc.loc_start.pos_cnum - loc.loc_start.pos_bol in
      let ec = loc.loc_end.pos_cnum - loc.loc_end.pos_bol in
      let after_start = line > sl || (line = sl && col >= sc) in
      let before_end = line < el || (line = el && col <= ec) in
      after_start && before_end

let pos_key (line, col_opt) =
  match col_opt with None -> Printf.sprintf "%d:*" line | Some c -> Printf.sprintf "%d:%d" line c

let enclosing_defs_of_source ~filename ~source ~positions =
  let lexbuf = Lexing.from_string source in
  Lexing.set_filename lexbuf filename;
  match Ppxlib.Parse.implementation lexbuf with
  | exception exn ->
      Error (Printf.sprintf "%s: failed to parse OCaml source: %s" filename (Exn.to_string exn))
  | structure ->
      let unique_positions =
        List.dedup_and_sort positions ~compare:(fun (l1, c1) (l2, c2) ->
            match Int.compare l1 l2 with 0 -> compare_int_opt c1 c2 | c -> c)
      in
      let best : (int * int * string) Hashtbl.M(String).t = Hashtbl.create (module String) in
      let record_scope ~depth ~(loc : Ppxlib.Location.t) ~path =
        if (not loc.loc_ghost) && not (List.is_empty path) then
          let span = Int.max 0 (loc.loc_end.pos_cnum - loc.loc_start.pos_cnum) in
          let label = String.concat ~sep:"." (List.rev path) in
          List.iter unique_positions ~f:(fun pos ->
              if pos_in_loc ~loc pos then
                let key = pos_key pos in
                match Hashtbl.find best key with
                | None -> Hashtbl.set best ~key ~data:(depth, span, label)
                | Some (prev_depth, prev_span, _) ->
                    if depth > prev_depth || (depth = prev_depth && span < prev_span) then
                      Hashtbl.set best ~key ~data:(depth, span, label))
      in
      let path_ref = ref [] in
      let with_scope name ~loc f =
        let prev = !path_ref in
        let next = name :: prev in
        record_scope ~depth:(List.length next) ~loc ~path:next;
        path_ref := next;
        Exn.protect ~f ~finally:(fun () -> path_ref := prev)
      in
      let walker =
        object (self)
          inherit Ppxlib.Ast_traverse.iter as super

          method! structure_item item =
            match item.pstr_desc with
            | Pstr_module { pmb_name = { txt = Some name; _ }; pmb_expr; pmb_loc; _ } ->
                with_scope name ~loc:pmb_loc (fun () -> self#module_expr pmb_expr)
            | Pstr_recmodule mbs ->
                List.iter mbs ~f:(fun mb ->
                    match mb.pmb_name.txt with
                    | Some name ->
                        with_scope name ~loc:mb.pmb_loc (fun () -> self#module_expr mb.pmb_expr)
                    | None -> self#module_expr mb.pmb_expr)
            | Pstr_value (_, vbs) ->
                List.iter vbs ~f:(fun vb ->
                    let name = pat_name vb.pvb_pat in
                    with_scope name ~loc:vb.pvb_loc (fun () -> self#expression vb.pvb_expr))
            | Pstr_class cds ->
                List.iter cds ~f:(fun cd ->
                    with_scope cd.pci_name.txt ~loc:cd.pci_loc (fun () ->
                        self#class_expr cd.pci_expr))
            | _ -> super#structure_item item

          method! class_field cf =
            match cf.pcf_desc with
            | Pcf_method ({ txt = name; _ }, _, kind) ->
                with_scope name ~loc:cf.pcf_loc (fun () -> self#class_field_kind kind)
            | _ -> super#class_field cf

          method! expression expr =
            match expr.pexp_desc with
            | Pexp_let (_, vbs, body) ->
                List.iter vbs ~f:(fun vb ->
                    let name = pat_name vb.pvb_pat in
                    if
                      is_function_expr vb.pvb_expr
                      && (not (String.equal name "_"))
                      && not (String.equal name "()")
                    then with_scope name ~loc:vb.pvb_loc (fun () -> self#expression vb.pvb_expr)
                    else self#expression vb.pvb_expr);
                self#expression body
            | Pexp_letmodule ({ txt = Some name; _ }, me, body) ->
                with_scope name ~loc:me.pmod_loc (fun () -> self#module_expr me);
                self#expression body
            | _ -> super#expression expr
        end
      in
      walker#structure structure;
      let resolved =
        List.map positions ~f:(fun ((line, col_opt) as pos) ->
            let label =
              match Hashtbl.find best (pos_key pos) with
              | Some (_, _, l) -> l
              | None -> "<top-level>"
            in
            (line, col_opt, label))
      in
      Ok resolved

let build_report ?ctor ~read_file log_text =
  match parse_log log_text with
  | Error _ as e -> e
  | Ok { raw_count; sites } -> (
      let filtered_res =
        match ctor with None -> Ok (sites, 0) | Some ctor -> filter_by_ctor ~ctor sites
      in
      match filtered_res with
      | Error _ as e -> e
      | Ok (kept_sites, filtered_out) -> (
          let by_file =
            List.fold kept_sites
              ~init:(Map.empty (module String))
              ~f:(fun acc s -> Map.add_multi acc ~key:s.file ~data:s)
          in
          let attributed_res =
            Map.fold by_file ~init:(Ok []) ~f:(fun ~key:file ~data:file_sites acc ->
                match acc with
                | Error _ as e -> e
                | Ok prev -> (
                    match read_file file with
                    | Error msg -> Error (Printf.sprintf "cannot read source file %s: %s" file msg)
                    | Ok source -> (
                        let req_positions =
                          List.map file_sites ~f:(fun s -> (s.start_line, s.start_char))
                        in
                        match
                          enclosing_defs_of_source ~filename:file ~source ~positions:req_positions
                        with
                        | Error _ as e -> e
                        | Ok triples ->
                            let by_pos = Hashtbl.create (module String) in
                            List.iter triples ~f:(fun (line, col_opt, label) ->
                                Hashtbl.set by_pos ~key:(pos_key (line, col_opt)) ~data:label);
                            let items =
                              List.map file_sites ~f:(fun site ->
                                  {
                                    site;
                                    enclosing_def =
                                      Hashtbl.find_exn by_pos
                                        (pos_key (site.start_line, site.start_char));
                                  })
                            in
                            Ok (List.rev_append items prev))))
          in
          match attributed_res with
          | Error _ as e -> e
          | Ok attributed ->
              let grouped =
                List.fold attributed
                  ~init:(Map.empty (module String))
                  ~f:(fun acc a ->
                    let key = a.site.file ^ "\t" ^ a.enclosing_def in
                    Map.add_multi acc ~key ~data:a)
              in
              let by_def =
                Map.to_alist grouped
                |> List.map ~f:(fun (_key, items) ->
                    let first = List.hd_exn items in
                    let lines =
                      List.map items ~f:(fun a -> a.site.start_line)
                      |> List.sort ~compare:Int.compare
                    in
                    {
                      file = first.site.file;
                      enclosing_def = first.enclosing_def;
                      count = List.length items;
                      lines;
                    })
                |> List.sort ~compare:(fun (a : def_count) (b : def_count) ->
                    compare_file_def (a.file, a.enclosing_def) (b.file, b.enclosing_def))
              in
              Ok { raw_count; unique_count = List.length kept_sites; filtered_out; by_def }))

let render_tsv ?(allow_filtered = false) report =
  if (not allow_filtered) && report.filtered_out > 0 then
    Error
      (Printf.sprintf
         "refusing TSV output: %d warning-8 site(s) did not match --ctor (possible masking from a \
          second probe constructor; pass --allow-filtered to emit anyway)"
         report.filtered_out)
  else
    let text =
      report.by_def
      |> List.map ~f:(fun (d : def_count) ->
          Printf.sprintf "%s\t%s\t%d" d.file d.enclosing_def d.count)
      |> String.concat ~sep:"\n"
      |> fun s -> if String.is_empty s then "" else s ^ "\n"
    in
    Ok text

let render_human report =
  let buf = Buffer.create 1024 in
  let file_counts =
    List.fold report.by_def
      ~init:(Map.empty (module String))
      ~f:(fun acc (d : def_count) ->
        Map.update acc d.file ~f:(function None -> d.count | Some prev -> prev + d.count))
  in
  let num_files = Map.length file_counts in
  Buffer.add_string buf
    (Printf.sprintf "Total: %d unique warning-8 sites across %d files (%d raw; %d filtered out)\n"
       report.unique_count num_files report.raw_count report.filtered_out);
  if num_files > 0 then (
    Buffer.add_string buf "\nBy file:\n";
    Map.iteri file_counts ~f:(fun ~key:file ~data:count ->
        Buffer.add_string buf (Printf.sprintf "  %4d  %s\n" count file));
    Buffer.add_string buf "\nBy enclosing definition:\n";
    List.iter report.by_def ~f:(fun (d : def_count) ->
        let lines_str = List.map d.lines ~f:Int.to_string |> String.concat ~sep:"," in
        Buffer.add_string buf
          (Printf.sprintf "  %4d  %s: %s  (lines %s)\n" d.count d.file d.enclosing_def lines_str)));
  Buffer.contents buf

let parse_tsv text =
  let lines = String.split_lines text in
  let seen = Hash_set.create (module String) in
  let rec loop idx acc = function
    | [] ->
        Ok
          (List.sort acc ~compare:(fun (a : tsv_row) (b : tsv_row) ->
               compare_file_def (a.file, a.enclosing_def) (b.file, b.enclosing_def)))
    | line :: rest -> (
        if String.is_empty line then loop (idx + 1) acc rest
        else
          match String.split line ~on:'\t' with
          | [ file; enclosing_def; count_s ]
            when (not (String.is_empty file)) && not (String.is_empty enclosing_def) -> (
              match parse_pos_int count_s with
              | None ->
                  Error
                    (Printf.sprintf "TSV line %d: expected positive integer count, got %S" idx
                       count_s)
              | Some count ->
                  let key = file ^ "\t" ^ enclosing_def in
                  if Hash_set.mem seen key then
                    Error
                      (Printf.sprintf "TSV line %d: duplicate entry for %s: %s" idx file
                         enclosing_def)
                  else (
                    Hash_set.add seen key;
                    loop (idx + 1) ({ file; enclosing_def; count } :: acc) rest))
          | _ ->
              Error
                (Printf.sprintf
                   "TSV line %d: expected 3 tab-separated columns (file, enclosing_def, count), \
                    got %S"
                   idx line))
  in
  loop 1 [] lines

let diff_tsv ~base ~head =
  let to_map rows =
    List.fold rows
      ~init:(Map.empty (module String))
      ~f:(fun acc r -> Map.set acc ~key:(r.file ^ "\t" ^ r.enclosing_def) ~data:r)
  in
  let bmap = to_map base in
  let hmap = to_map head in
  let all_keys = List.dedup_and_sort ~compare:String.compare (Map.keys bmap @ Map.keys hmap) in
  let removed = ref [] in
  let added = ref [] in
  let changed = ref [] in
  let unchanged_defs = ref 0 in
  let unchanged_sites = ref 0 in
  List.iter all_keys ~f:(fun k ->
      match (Map.find bmap k, Map.find hmap k) with
      | Some b, None -> removed := b :: !removed
      | None, Some h -> added := h :: !added
      | Some b, Some h ->
          if b.count = h.count then (
            Int.incr unchanged_defs;
            unchanged_sites := !unchanged_sites + b.count)
          else changed := (b.file, b.enclosing_def, b.count, h.count) :: !changed
      | None, None -> ());
  let sort_rows =
    List.sort ~compare:(fun (a : tsv_row) (b : tsv_row) ->
        compare_file_def (a.file, a.enclosing_def) (b.file, b.enclosing_def))
  in
  let sort_changed =
    List.sort ~compare:(fun (f1, d1, _, _) (f2, d2, _, _) -> compare_file_def (f1, d1) (f2, d2))
  in
  let sum rows = List.fold rows ~init:0 ~f:(fun acc r -> acc + r.count) in
  {
    base_total = sum base;
    head_total = sum head;
    removed = sort_rows !removed;
    added = sort_rows !added;
    changed = sort_changed !changed;
    unchanged_defs = !unchanged_defs;
    unchanged_sites = !unchanged_sites;
  }

let render_diff d =
  let buf = Buffer.create 1024 in
  let delta = d.head_total - d.base_total in
  let delta_s = if delta > 0 then Printf.sprintf "+%d" delta else Int.to_string delta in
  Buffer.add_string buf
    (Printf.sprintf "Base: %d sites, Head: %d sites (delta: %s)\n" d.base_total d.head_total delta_s);
  let removed_sites = List.fold d.removed ~init:0 ~f:(fun acc r -> acc + r.count) in
  let added_sites = List.fold d.added ~init:0 ~f:(fun acc r -> acc + r.count) in
  if not (List.is_empty d.removed) then (
    Buffer.add_string buf
      (Printf.sprintf "\nRemoved (%d definitions, -%d sites):\n" (List.length d.removed)
         removed_sites);
    List.iter d.removed ~f:(fun r ->
        Buffer.add_string buf (Printf.sprintf "  -%3d  %s: %s\n" r.count r.file r.enclosing_def)));
  if not (List.is_empty d.added) then (
    Buffer.add_string buf
      (Printf.sprintf "\nAdded (%d definitions, +%d sites):\n" (List.length d.added) added_sites);
    List.iter d.added ~f:(fun r ->
        Buffer.add_string buf (Printf.sprintf "  +%3d  %s: %s\n" r.count r.file r.enclosing_def)));
  if not (List.is_empty d.changed) then (
    Buffer.add_string buf (Printf.sprintf "\nChanged (%d definitions):\n" (List.length d.changed));
    List.iter d.changed ~f:(fun (file, def, bc, hc) ->
        Buffer.add_string buf (Printf.sprintf "  %d -> %d  %s: %s\n" bc hc file def)));
  Buffer.add_string buf
    (Printf.sprintf "\nUnchanged: %d definitions (%d sites)\n" d.unchanged_defs d.unchanged_sites);
  Buffer.contents buf
