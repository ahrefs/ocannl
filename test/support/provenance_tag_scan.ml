(** The reader behind [test/operations/provenance_tag_inventory]: whether what cites a
    placement-provenance tag cites one that exists (gh-ocannl-1015, gh-ocannl-1081).

    A tag is [<number>:<reason>], the reason kebab-case with at least two words, which is what tells
    a tag from other colon-joined text. Which stage may report which rejection code is not read
    here: [Tnode.rejection] holds it (gh-ocannl-2665).

    {1 What is read}

    - A MINT is a string literal of a [.ml] file outside the test directories whose whole text is a
      tag. Comments mint nothing.
    - A CITATION is a tag anywhere in any file's text, not continuing a word, a path, a version or
      another number; or [Non_virtual] or [provenance], whitespace (a line break included), optional
      Markdown emphasis or backquotes, and a number.
    - A test's OWN tag has a reason starting with [test-], and exists while some test applies [Site]
      to it. It is outside the library's numbers.

    {1 What is refused}

    - A citation of a tag that does not exist: retired, or a typo. No syntax is exempted, so the
      shape is reserved for tags in every file. [provenance N] cites any library tag's number,
      [Non_virtual N] a rejection code's.
    - A library source minting a [test-] tag.
    - A number minted under two tags, unless pinned, and a pin that no longer holds.
    - A library [Site] applied to a string literal that is not a tag.

    {1 What is not read}

    Which decision a tag records, and where: two sites may mint one tag. A tag computed at run time,
    and a bare numeral in prose ("refused as 148 first"). *)

open Base
open Ppxlib

let is_ident_char c = Char.is_alphanum c || Char.equal c '_' || Char.equal c '\''
let is_reason_char c = Char.is_lowercase c || Char.is_digit c || Char.equal c '-'
let rec skip text i ~f = if i < String.length text && f text.[i] then skip text (i + 1) ~f else i

(** The number of the tag [s] is, if it is one. *)
let tag_number s =
  match String.lsplit2 s ~on:':' with
  | Some (digits, reason)
    when String.for_all digits ~f:Char.is_digit
         && String.for_all reason ~f:is_reason_char
         && String.mem reason '-'
         && Char.is_lowercase reason.[0]
         && List.for_all (String.split reason ~on:'-') ~f:(Fn.non String.is_empty) ->
      Int.of_string_opt digits
  | _ -> None

let is_test_tag tag = String.is_substring tag ~substring:":test-"

(** The tags in [text], as spelled. *)
let tag_tokens text =
  let rec go i acc =
    let i = skip text i ~f:(Fn.non Char.is_digit) in
    if i = String.length text then List.rev acc
    else
      let colon = skip text i ~f:Char.is_digit in
      let stop =
        if colon < String.length text then skip text (colon + 1) ~f:is_reason_char else colon
      in
      let token = String.sub text ~pos:i ~len:(stop - i) in
      let continues =
        i > 0
        &&
        let c = text.[i - 1] in
        is_ident_char c || String.mem ".:/-" c
      in
      let continued = stop < String.length text && is_ident_char text.[stop] in
      if (not (continues || continued)) && Option.is_some (tag_number token) then
        go stop (token :: acc)
      else go colon acc
  in
  go 0 []

(** The numbers [text] cites as [<word> N]. *)
let spelled_numbers ~word text =
  String.substr_index_all text ~may_overlap:false ~pattern:word
  |> List.filter_map ~f:(fun i ->
      let after = i + String.length word in
      let spaced = skip text after ~f:Char.is_whitespace in
      let digits = skip text spaced ~f:(fun c -> Char.equal c '*' || Char.equal c '`') in
      let stop = skip text digits ~f:Char.is_digit in
      if
        (i = 0 || not (is_ident_char text.[i - 1]))
        && spaced > after && stop > digits
        && (stop = String.length text || not (is_ident_char text.[stop]))
      then Int.of_string_opt (String.sub text ~pos:digits ~len:(stop - digits))
      else None)

(** The tags among the string literals of [content], and the literals it applies [Site] to. *)
let literals content =
  let tags = ref [] and sites = ref [] in
  let walk =
    object
      inherit Ast_traverse.iter as super

      method! expression e =
        (match e.pexp_desc with
        | Pexp_constant (Pconst_string (s, _, _)) when Option.is_some (tag_number s) ->
            tags := s :: !tags
        | Pexp_construct
            ({ txt; _ }, Some { pexp_desc = Pexp_constant (Pconst_string (s, _, _)); _ })
          when Option.equal String.equal (Ocaml_source.last_opt txt) (Some "Site") ->
            sites := s :: !sites
        | _ -> ());
        super#expression e
    end
  in
  walk#structure (Ocaml_source.parse content);
  (List.rev !tags, List.rev !sites)

(** The tags the library sources among [files] mint, by number, and what is refused. [files] are
    [(path, content)]; [rejections] the tags of the rejection codes; [pinned] the tolerated
    collisions, each with all its tags. *)
let check ~rejections ~pinned files =
  let tests, library =
    List.filter files ~f:(fun (path, _) -> String.is_suffix path ~suffix:".ml")
    |> List.partition_tf ~f:(fun (path, _) -> Source_inventory.is_test_dir path)
  in
  let library =
    List.filter library ~f:(fun (_, content) ->
        String.is_substring content ~substring:"Site" || not (List.is_empty (tag_tokens content)))
    |> List.map ~f:(fun (path, content) -> (path, literals content))
  in
  let test_tags =
    List.filter tests ~f:(fun (_, content) -> is_test_tag content)
    |> List.concat_map ~f:(fun (_, content) -> List.filter (snd (literals content)) ~f:is_test_tag)
  in
  let tags =
    List.concat_map library ~f:(fun (_, (tags, _)) -> tags)
    |> List.dedup_and_sort ~compare:(fun a b ->
        Option.compare Int.compare (tag_number a) (tag_number b) |> function
        | 0 -> String.compare a b
        | c -> c)
  in
  let number tag = Option.value_exn (tag_number tag) in
  let malformed =
    List.concat_map library ~f:(fun (path, (tags, sites)) ->
        List.filter_map sites ~f:(fun s ->
            Option.some_if (Option.is_none (tag_number s))
            @@ Printf.sprintf "%s applies Site to %S, which is not a tag (<number>:<kebab-reason>)"
                 path s)
        @ List.filter_map tags ~f:(fun tag ->
            Option.some_if (is_test_tag tag)
              (Printf.sprintf "%s mints %s: the `test-` prefix is a test's own" path tag)))
  in
  let collisions =
    List.group tags ~break:(fun a b -> number a <> number b)
    |> List.filter ~f:(fun group -> List.length group > 1)
  in
  let differs these those = List.filter these ~f:(Fn.non (List.mem those ~equal:Poly.equal)) in
  let show = String.concat ~sep:" and " in
  let numbers =
    List.map (differs collisions pinned) ~f:(fun group ->
        Printf.sprintf
          "one number is minted as %s, so a numeric citation of it is ambiguous: give the new tag \
           a free number"
          (show group))
    @ List.map (differs pinned collisions) ~f:(fun group ->
        Printf.sprintf "the pinned collision of %s no longer holds" (show group))
  in
  let known_tags = Set.of_list (module String) (test_tags @ tags) in
  let words =
    List.map
      [ ("Non_virtual", rejections); ("provenance", tags) ]
      ~f:(fun (word, tags) -> (word, Set.of_list (module Int) (List.map tags ~f:number)))
  in
  let stale =
    List.concat_map files ~f:(fun (path, content) ->
        List.filter (tag_tokens content) ~f:(Fn.non (Set.mem known_tags))
        @ List.concat_map words ~f:(fun (word, numbers) ->
            List.filter (spelled_numbers ~word content) ~f:(Fn.non (Set.mem numbers))
            |> List.map ~f:(Printf.sprintf "%s %d" word))
        |> List.dedup_and_sort ~compare:String.compare
        |> List.map ~f:(fun citation ->
            Printf.sprintf
              "%s: `%s` cites a tag no source mints (the shape is reserved for tags, in every \
               file: respell anything else)"
              path citation))
  in
  (tags, malformed @ numbers @ stale)
