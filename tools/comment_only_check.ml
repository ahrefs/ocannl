(* tools/comment-only-check.sh's engine (gh-ocannl-2798): whether two versions of one OCaml source
   differ only in comments and whitespace. Each version is parsed through ppxlib (the compiler's own
   parser, the tree migrated to ppxlib's AST, as every repository scan reads sources), so nested
   comments, string, quoted-string and character literals are read exactly as the compiler reads
   them. Two versions are code-identical when their parse trees are equal once every location is
   reduced to its file name and every documentation attribute ([(** ... *)], i.e. [ocaml.doc] /
   [ocaml.text]) is dropped, and their line directives agree. Parentheses the parser does not keep
   in the tree compare equal too.

   Usage: comment_only_check.exe (PATH BASE-FILE HEAD-FILE)...

   PATH ends in [.ml] (an implementation) or [.mli] (an interface); BASE-FILE and HEAD-FILE hold its
   two versions. PATH is echoed as given, so it may hold no tab or newline. One tab-separated line
   per PATH goes to stdout, in argument order, and its first field is one of the classes below.

   SAME PATH: the trees are equal, and so is every position (line and column) in them.

   MOVED PATH READERS: the trees are equal, the positions are not. READERS counts what in the head
   version can see a position: [__LOC__]-family identifiers, [assert], and every extension node by
   name (a ppx such as [%here] or [%op] may embed its location), as [name xN] items joined by [",
   "], or [-] for none.

   DIRECTIVE PATH: the trees are equal, the line directives ([# 1 "file.ml"]) are not. They are the
   ones the lexer honours (Prose_lexemes.line_directives), compared by text and by the number of
   tokens before each, so a directive inserted, removed, edited or moved is no comment edit even
   where the tree holds no position it changes (an empty file, a directive restating the physical
   line).

   CODE PATH BASE-LINE HEAD-LINE: the trees differ; the lines are where the first differing
   top-level item starts on each side ([-] past the end of that side).

   UNPARSED PATH SIDE MESSAGE: a version does not lex or parse; the message is the parser's own
   one-line report.

   Exit status: 0 every PATH was classified; 64 (EX_USAGE) a command-line usage error (missing or
   incomplete triple, PATH outside [.ml]/[.mli], or PATH holding a tab or newline); 2 an unreadable
   file, or an exception other than the parser's or the lexer's own errors (Test_scan.Scan_attempt
   tells them apart): the engine's failure, never the source's. *)

open Ppxlib

let is_doc (a : attribute) =
  match a.attr_name.txt with "ocaml.doc" | "ocaml.text" -> true | _ -> false

(* [keep_positions]: positions are reduced to (file, line, column), so a comment edit that changes
   the character offset of what follows without moving it compares equal; otherwise each location
   keeps only its file name, which a line directive can change. Either way the parenthesis location
   stacks are dropped. *)
let normalizer ~keep_positions =
  let position (p : Lexing.position) =
    if keep_positions then { p with pos_cnum = p.pos_cnum - p.pos_bol; pos_bol = 0 }
    else { Lexing.dummy_pos with pos_fname = p.pos_fname }
  in
  object
    inherit Ast_traverse.map as super

    method! location l =
      {
        loc_start = position l.loc_start;
        loc_end = position l.loc_end;
        loc_ghost = keep_positions && l.loc_ghost;
      }

    method! location_stack _ = []
    method! attributes attrs = super#attributes (List.filter (fun a -> not (is_doc a)) attrs)

    method! structure items =
      super#structure
        (List.filter
           (function { pstr_desc = Pstr_attribute a; _ } -> not (is_doc a) | _ -> true)
           items)

    method! signature items =
      super#signature
        (List.filter
           (function { psig_desc = Psig_attribute a; _ } -> not (is_doc a) | _ -> true)
           items)

    method! class_structure c =
      super#class_structure
        {
          c with
          pcstr_fields =
            List.filter
              (function { pcf_desc = Pcf_attribute a; _ } -> not (is_doc a) | _ -> true)
              c.pcstr_fields;
        }

    method! class_signature c =
      super#class_signature
        {
          c with
          pcsig_fields =
            List.filter
              (function { pctf_desc = Pctf_attribute a; _ } -> not (is_doc a) | _ -> true)
              c.pcsig_fields;
        }
  end

let position_idents =
  [ "__LOC__"; "__FILE__"; "__LINE__"; "__POS__"; "__LOC_OF__"; "__LINE_OF__"; "__POS_OF__" ]

(* What can see a position, by name, sorted, as "name xN" items. *)
let readers iterate =
  let counts = Hashtbl.create 8 in
  let bump k = Hashtbl.replace counts k (1 + Option.value ~default:0 (Hashtbl.find_opt counts k)) in
  let it =
    object
      inherit Ast_traverse.iter as super

      method! extension ((name, _) as e) =
        bump ("%" ^ name.txt);
        super#extension e

      method! expression e =
        (match e.pexp_desc with
        | Pexp_ident { txt = Lident id; _ } when List.mem id position_idents -> bump id
        | Pexp_assert _ -> bump "assert"
        | _ -> ());
        super#expression e
    end
  in
  iterate it;
  match List.sort compare (Hashtbl.fold (fun k n acc -> (k, n) :: acc) counts []) with
  | [] -> "-"
  | l -> String.concat ", " (List.map (fun (k, n) -> Printf.sprintf "%s x%d" k n) l)

type 'a source = {
  parse : Lexing.lexbuf -> 'a list;
  normalize : Ast_traverse.map -> 'a list -> 'a list;
  line : 'a -> int;
  iterate : 'a list -> Ast_traverse.iter -> unit;
}

let implementation =
  {
    parse = Parse.implementation;
    normalize = (fun m s -> m#structure s);
    line = (fun (i : structure_item) -> i.pstr_loc.loc_start.pos_lnum);
    iterate = (fun s it -> it#structure s);
  }

let interface =
  {
    parse = Parse.interface;
    normalize = (fun m s -> m#signature s);
    line = (fun (i : signature_item) -> i.psig_loc.loc_start.pos_lnum);
    iterate = (fun s it -> it#signature s);
  }

let usage_refuse msg = Usage_refusal.refuse ("comment_only_check: " ^ msg)

let fail msg =
  prerr_endline ("comment_only_check: " ^ msg);
  exit 2

let read_file path =
  try In_channel.with_open_bin path In_channel.input_all with Sys_error msg -> fail msg

let one_line s = String.trim (String.map (function '\t' | '\n' | '\r' -> ' ' | c -> c) s)

let classify src path base_file head_file =
  let attempt side what f =
    match Test_scan.Scan_attempt.run f with
    | Scanned x -> Ok x
    | Unparsed report -> Error (side, report)
    | Raised exn -> fail (Printf.sprintf "the %s of %s (%s) raised %s" what path side exn)
  in
  let parse side file =
    let text = read_file file in
    let lexbuf = Lexing.from_string text in
    Lexing.set_filename lexbuf path;
    Result.bind
      (attempt side "parse" (fun () -> src.parse lexbuf))
      (fun tree ->
        Result.map
          (fun directives -> (tree, directives))
          (attempt side "lexing" (fun () -> Prose_lexemes.line_directives text)))
  in
  match (parse "base" base_file, parse "head" head_file) with
  | Error (side, msg), _ | _, Error (side, msg) ->
      Printf.printf "UNPARSED\t%s\t%s\t%s\n" path side (one_line msg)
  | Ok (base, base_directives), Ok (head, head_directives) ->
      let erased = normalizer ~keep_positions:false in
      let kept = normalizer ~keep_positions:true in
      let b = src.normalize erased base and h = src.normalize erased head in
      if b = h then
        if base_directives <> head_directives then Printf.printf "DIRECTIVE\t%s\n" path
        else if src.normalize kept base = src.normalize kept head then
          Printf.printf "SAME\t%s\n" path
        else Printf.printf "MOVED\t%s\t%s\n" path (readers (src.iterate head))
      else
        (* Doc attributes are dropped item by item, so the normalized lists and the parsed ones need
           not align: the first differing item is located on the normalized lists, through a
           position-keeping normalization of the same items. *)
        let bl = src.normalize kept base and hl = src.normalize kept head in
        let rec first bs hs bls hls =
          match (bs, hs, bls, hls) with
          | x :: bs, y :: hs, _ :: bls, _ :: hls when x = y -> first bs hs bls hls
          | _ ->
              let at = function [] -> "-" | i :: _ -> string_of_int (src.line i) in
              (at bls, at hls)
        in
        let bline, hline = first b h bl hl in
        Printf.printf "CODE\t%s\t%s\t%s\n" path bline hline

let () =
  let args = List.tl (Array.to_list Sys.argv) in
  let usage () = usage_refuse "usage: comment_only_check.exe (PATH BASE-FILE HEAD-FILE)..." in
  let rec go = function
    | [] -> ()
    | path :: base_file :: head_file :: rest ->
        if String.contains path '\t' || String.contains path '\n' then
          usage_refuse ("a PATH holds a tab or a newline: " ^ String.escaped path);
        if Filename.check_suffix path ".mli" then classify interface path base_file head_file
        else if Filename.check_suffix path ".ml" then
          classify implementation path base_file head_file
        else usage_refuse ("not an .ml or .mli path: " ^ path);
        go rest
    | _ -> usage ()
  in
  if args = [] then usage ();
  go args
