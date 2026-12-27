(** The prose of an OCaml source: its comments and its string literals, read by the compiler's own
    lexer (gh-ocannl-1729).

    A scan that reads what a source SAYS, rather than what it computes, needs the comments, and the
    parse tree has none: a plain [(* … *)] is not a node, and only a documentation comment survives
    as an attribute. So this reads the token stream instead, with the lexer the compiler uses, which
    is what keeps the classic approximations out — a quoted string inside a comment, a character
    literal of a double quote opening nothing, a quoted-string literal holding a comment's closing
    delimiter (the reasons [Config_key_scan]'s header gives for parsing rather than matching text).
    The lexer records every comment it skips, documentation comments included, and hands every
    string literal over as a token carrying its DECODED value.

    Its own library because it reads through [compiler-libs], whose top-level [Location] and
    [Parser] are not ppxlib's: the scans in [test_scan] parse through ppxlib, and keeping the two in
    separate compilation units keeps each file's spelling unambiguous (the reason [emitter_frontier]
    stands apart too). The interface is plain data, so a consumer never sees either. *)

open Base

type kind = Comment | String_literal

type t = {
  kind : kind;
  text : string;
      (** A comment's text between its delimiters, verbatim; a string literal's decoded value. *)
  start : int;  (** Byte offset of the lexeme's first character in the source. *)
  line : int;  (** 1-based line on which the lexeme starts. *)
}

let of_location kind text (loc : Location.t) =
  { kind; text; start = loc.loc_start.pos_cnum; line = loc.loc_start.pos_lnum }

(** [of_source content] is every comment and string literal of [content], in source order. It raises
    the lexer's own error where [content] does not lex, which [Scan_attempt.run] reports as the
    input's fault with its location. Lexing is all it does: a source that lexes but does not parse
    still yields its prose. *)
let of_source content =
  let lexbuf = Lexing.from_string content in
  Lexer.init ();
  let strings = ref [] in
  let rec loop () =
    match Lexer.token lexbuf with
    | Parser.EOF -> ()
    | Parser.STRING (text, loc, _)
    | Parser.QUOTED_STRING_EXPR (_, _, text, loc, _)
    | Parser.QUOTED_STRING_ITEM (_, _, text, loc, _) ->
        strings := of_location String_literal text loc :: !strings;
        loop ()
    | _ -> loop ()
  in
  loop ();
  let comments =
    List.map (Lexer.comments ()) ~f:(fun (text, loc) -> of_location Comment text loc)
  in
  List.sort (comments @ !strings) ~compare:(fun a b -> Int.compare a.start b.start)

(** [line_directives content] is every line directive ([# 12 "file.ml"]) the lexer honours in
    [content], in source order, each as the number of tokens before it (comments not counted) and
    its text after the [#]: the line number, the quoted file name byte for byte, and the fields of
    the rest of the line (cpp's flags), joined by single blanks. A directive is no token: the lexer
    applies it to the positions of what follows and skips it, so it is found where the lexer
    skipped. That is a line lying outside every token and comment, starting with blanks and a [#]
    followed by a digit, which a comment or a string literal holding the same characters never is.
    Read for tools/comment_only_check.ml (gh-ocannl-2798): a directive changes positions without
    changing the parse tree, so whether one was edited is read here. It raises the lexer's own error
    where [content] does not lex. *)
let line_directives content =
  let lexbuf = Lexing.from_string content in
  Lexer.init ();
  (* Spans [start, stop) of the tokens, each with the number of tokens before it. *)
  let rec loop k acc =
    match Lexer.token lexbuf with
    | Parser.EOF -> List.rev ((lexbuf.lex_start_p.pos_cnum, String.length content, k) :: acc)
    | _ -> loop (k + 1) ((lexbuf.lex_start_p.pos_cnum, lexbuf.lex_curr_p.pos_cnum, k) :: acc)
  in
  let tokens = loop 0 [] in
  let comments =
    List.map (Lexer.comments ()) ~f:(fun (_, (loc : Location.t)) ->
        (loc.loc_start.pos_cnum, loc.loc_end.pos_cnum))
  in
  let covered = Array.create ~len:(String.length content) false in
  List.iter
    (List.map tokens ~f:(fun (start, stop, _) -> (start, stop)) @ comments)
    ~f:(fun (start, stop) ->
      for i = Int.max 0 start to Int.min (String.length content) stop - 1 do
        covered.(i) <- true
      done);
  let tokens_before offset =
    List.count tokens ~f:(fun (start, stop, _) -> stop <= offset && start < stop)
  in
  let n = String.length content in
  let rec lines pos acc =
    if pos >= n then List.rev acc
    else
      let eol = Option.value (String.index_from content pos '\n') ~default:n in
      let line = String.sub content ~pos ~len:(eol - pos) in
      let blank = String.length line - String.length (String.lstrip line) in
      let acc =
        match String.chop_prefix (String.lstrip line) ~prefix:"#" with
        | Some rest
          when (not covered.(pos + blank))
               &&
               let rest = String.lstrip rest in
               (not (String.is_empty rest)) && Char.is_digit rest.[0] ->
            (* The line number, then the quoted file name byte for byte (the lexer reads it up to
               the next quote, blanks included), then whatever follows, which the lexer ignores. *)
            let rest = String.lstrip rest in
            let digits =
              Option.value
                (String.lfindi rest ~f:(fun _ c -> not (Char.is_digit c)))
                ~default:(String.length rest)
            in
            let number = String.prefix rest digits in
            let after = String.lstrip (String.drop_prefix rest digits) in
            let name, tail =
              match String.chop_prefix after ~prefix:"\"" with
              | Some quoted -> (
                  match String.index quoted '"' with
                  | Some i ->
                      ( "\"" ^ String.prefix quoted (i + 1),
                        String.strip (String.drop_prefix quoted (i + 1)) )
                  | None -> ("", String.strip after))
              | None -> ("", String.strip after)
            in
            (* The tail (cpp's flags, say) is compared field by field: the blanks between fields
               carry nothing. *)
            let fields =
              String.split_on_chars tail ~on:[ ' '; '\t'; '\r' ]
              |> List.filter ~f:(fun w -> not (String.is_empty w))
            in
            (tokens_before pos, String.concat ~sep:" " (number :: name :: fields)) :: acc
        | _ -> acc
      in
      lines (eol + 1) acc
  in
  lines 0 []
