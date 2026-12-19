(** Shared OCaml source-parsing, AST-peeling, and [Longident] helpers for repository scans (audit
    TS-2, ahrefs/ocannl#2939).

    {b Boundary (closed).} Parses OCaml [.ml] implementations and [.mli] interfaces through ppxlib's
    [Ast_502] tree without applying any rewrite pass: callers that want top-level functor inlining
    call {!Config_key_reader.structure_with_inlined_functors} explicitly. The single raw
    [Ppxlib.Parse.implementation] / [Ppxlib.Parse.interface] calls live in {!Config_key_reader} so
    [arrayjit/lib/gen_config_keys] can continue copying [config_key_reader.ml] standalone without
    depending on [test_scan]; this module is the neutral public entry point for all scanners. *)

open Base
open Ppxlib.Parsetree

let lexbuf = Config_key_reader.lexbuf
let parse = Config_key_reader.parse
let parse_interface = Config_key_reader.parse_interface
let string_literal = Config_key_reader.string_literal
let flatten_longident = Config_key_reader.flatten_longident
let longident_of = Config_key_reader.longident_of

(** Strip nested type constraints ([Pexp_constraint]) and coercions ([Pexp_coerce]) from an
    expression. *)
let rec peel expr =
  match expr.pexp_desc with
  | Pexp_constraint (inner, _) | Pexp_coerce (inner, _, _) -> peel inner
  | _ -> expr

(** Path components of a plain [Lident]/[Ldot] longident; [None] when any [Lapply] appears. *)
let components_opt = Config_key_reader.flatten_module_path

(** All identifier components of a longident, descending into both functor and argument of [Lapply].
*)
let rec all_components : Ppxlib.longident -> string list = function
  | Lident s -> [ s ]
  | Ldot (path, s) -> all_components path @ [ s ]
  | Lapply (functor_, argument) -> all_components functor_ @ all_components argument

(** Final name of an [Lident]/[Ldot] longident; [None] on [Lapply]. *)
let last_opt : Ppxlib.longident -> string option = function
  | Lident s | Ldot (_, s) -> Some s
  | Lapply _ -> None

(** Leading module or identifier name of a longident. *)
let rec head : Ppxlib.longident -> string = function
  | Lident s -> s
  | Ldot (path, _) | Lapply (path, _) -> head path

(** Starting 1-based line number of a source location. *)
let line (loc : Ppxlib.Location.t) = loc.loc_start.pos_lnum

(** Shared [Printf] format-directive reader (audit TS-6, ahrefs/ocannl#2939).

    {b Boundary (closed).} Reads one ['%']-introduced directive starting at [pos]:
    - optional flag/width/precision characters (['-'], ['0'..'9'], ['+'], [' '], ['#'], ['.'],
      ['*'], plus ['_'] when [~allow_underscore:true]), counting ['*'] dynamic-width arguments;
    - an optional OCaml integer length modifier (['l'], ['L'], ['n']) immediately followed by an
      ASCII letter;
    - the conversion character. Returns [Trailing_percent] when ['%'] is the final byte,
      [Unterminated] when modifiers run to the end of the string with no conversion character, or
      [Directive d] otherwise. *)
module Printf_format = struct
  type directive = {
    start : int;
    stop : int;
    conversion : char;
    length_modifier : char option;
    stars : int;
    has_modifiers : bool;
  }

  type step = Trailing_percent | Unterminated | Directive of directive

  let scan_directive ~allow_underscore format pos =
    let length = String.length format in
    if pos + 1 >= length then Trailing_percent
    else
      let rec modifiers index stars =
        if index >= length then None
        else
          match format.[index] with
          | '*' -> modifiers (index + 1) (stars + 1)
          | '-' | '0' .. '9' | '+' | ' ' | '#' | '.' -> modifiers (index + 1) stars
          | '_' when allow_underscore -> modifiers (index + 1) stars
          | _ -> Some (index, stars)
      in
      match modifiers (pos + 1) 0 with
      | None -> Unterminated
      | Some (index, stars) -> (
          let has_modifiers = index > pos + 1 in
          match format.[index] with
          | ('l' | 'L' | 'n') as lm when index + 1 < length && Char.is_alpha format.[index + 1] ->
              Directive
                {
                  start = pos;
                  stop = index + 1;
                  conversion = format.[index + 1];
                  length_modifier = Some lm;
                  stars;
                  has_modifiers;
                }
          | conversion ->
              Directive
                {
                  start = pos;
                  stop = index;
                  conversion;
                  length_modifier = None;
                  stars;
                  has_modifiers;
                })
end
