open Base

(* [closed]: the text ends outside any comment or literal, so the tokens of it joined to more text
   by a newline are its tokens followed by that text's. *)
type t = { tokens : string array; closed : bool }

(* Single-character tokens, shared rather than allocated per occurrence. *)
let char_tokens = Array.init 256 ~f:(fun c -> String.of_char (Char.of_int_exn c))

let scan source =
  let n = String.length source in
  let closed = ref true in
  let ident c = Char.is_alphanum c || Char.equal c '_' in
  let rec quoted quote i =
    if i >= n then (
      closed := false;
      n)
    else if Char.equal source.[i] '\\' then quoted quote (i + 2)
    else if Char.equal source.[i] quote then i + 1
    else quoted quote (i + 1)
  in
  let rec block i =
    if i + 1 >= n then (
      closed := false;
      n)
    else if Char.equal source.[i] '*' && Char.equal source.[i + 1] '/' then i + 2
    else block (i + 1)
  in
  let rec line i = if i >= n || Char.equal source.[i] '\n' then i else line (i + 1) in
  let rec word i = if i < n && ident source.[i] then word (i + 1) else i in
  let rec scan i acc =
    if i >= n then List.rev acc
    else if Char.is_whitespace source.[i] then scan (i + 1) acc
    else if i + 1 < n && Char.equal source.[i] '/' && Char.equal source.[i + 1] '*' then
      scan (block (i + 2)) acc
    else if i + 1 < n && Char.equal source.[i] '/' && Char.equal source.[i + 1] '/' then
      scan (line (i + 2)) acc
    else if Char.equal source.[i] '"' || Char.equal source.[i] '\'' then
      scan (quoted source.[i] (i + 1)) ("<literal>" :: acc)
    else if ident source.[i] then
      let j = word (i + 1) in
      scan j (String.sub source ~pos:i ~len:(j - i) :: acc)
    else scan (i + 1) (char_tokens.(Char.to_int source.[i]) :: acc)
  in
  let tokens = Array.of_list (scan 0 []) in
  { tokens; closed = !closed }

(* gh-ocannl-1675: the scans of text that does not change between preludes -- a backend's includes
   and builtin definitions -- kept per domain, by content: a backend may rebuild the same text
   afresh for every render (CUDA's includes), and a hash and a comparison of it are still far
   cheaper than its scan. Bounded by entry count: a caller that keeps passing new text only refills
   it. *)
let static_scans =
  let key : (string, t) Hashtbl.t Stdlib.Domain.DLS.key =
    Stdlib.Domain.DLS.new_key (fun () -> Hashtbl.create (module String))
  in
  fun () -> Stdlib.Domain.DLS.get key

let static_scans_capacity = 1024

let scan_static source =
  let table = static_scans () in
  match Hashtbl.find table source with
  | Some t -> t
  | None ->
      let t = scan source in
      if Hashtbl.length table >= static_scans_capacity then Hashtbl.clear table;
      Hashtbl.set table ~key:source ~data:t;
      t

(* The tokens of [parts] joined by newlines, when that is the parts' tokens in order: every part but
   the last ends outside any comment or literal (a newline ends a line comment and separates
   tokens). [None] otherwise, and the joined text has to be scanned. *)
let joined parts =
  match List.rev parts with
  | [] -> Some { tokens = [||]; closed = true }
  | last :: earlier ->
      if List.for_all earlier ~f:(fun t -> t.closed) then
        Some { tokens = Array.concat (List.map parts ~f:(fun t -> t.tokens)); closed = last.closed }
      else None

let follows tokens j pattern =
  let n = Array.length tokens in
  let rec go j = function
    | [] -> true
    | p :: ps -> j < n && String.equal p tokens.(j) && go (j + 1) ps
  in
  go j pattern

let mentions { tokens; _ } marker =
  let pattern = Array.to_list (scan marker).tokens in
  (not (List.is_empty pattern)) && Array.existsi tokens ~f:(fun i _ -> follows tokens i pattern)

(* [mentions] for many markers over one scan: where each token occurs, computed once. *)
let mentions_indexed { tokens; _ } =
  let at = Hashtbl.create (module String) in
  for i = Array.length tokens - 1 downto 0 do
    Hashtbl.add_multi at ~key:tokens.(i) ~data:i
  done;
  fun marker ->
    match Array.to_list (scan marker).tokens with
    | [] -> false
    | first :: rest ->
        List.exists (Hashtbl.find_multi at first) ~f:(fun i -> follows tokens (i + 1) rest)
