(* The provenance-tag reader on synthetic sources (gh-ocannl-1015, gh-ocannl-1081): each refusal,
   and the nearest text it must let pass. Every tag-shaped token in the tree is read, this file
   included, so an invented tag is spelled in two pieces. *)

open Base
open Verdict.Claims
module Scan = Test_scan.Provenance_tag_scan

let tag n reason = Int.to_string n ^ ":" ^ reason
let alpha = tag 3 "fixture-alpha"
let beta = tag 4 "fixture-beta"
let library = ("lib/a.ml", Printf.sprintf "let x = Site %S\nlet y = %S" alpha beta)
let check = Scan.check ~rejections:[ beta ]
let refused ?(pinned = []) files = snd (check ~pinned (library :: files))
let doc text = [ ("docs/a.md", text) ]

let refuses ~naming files =
  match refused files with [ line ] -> String.is_substring line ~substring:naming | _ -> false

let () =
  p "a library literal mints its tag, applied to a constructor or not"
    (List.equal String.equal (fst (check ~pinned:[] [ library ])) [ alpha; beta ]);
  p_empty "a citation of a minted tag or number passes" ~over:(Scan.tag_tokens alpha)
    (refused
       (doc
          (String.concat ~sep:"\n"
             [
               "see `" ^ alpha ^ "`,";
               "[Non_virtual";
               "4] and provenance " ^ "**3**";
               "(" ^ beta ^ ")";
             ])));
  p "a citation of an unminted tag is refused, naming its file and text"
    (refuses
       ~naming:("docs/a.md: `" ^ tag 3 "fixture-retired" ^ "`")
       (doc ("was " ^ tag 3 "fixture-retired")));
  p_all "a spelled number no tag has is refused" [ "Non_virtual"; "provenance" ] ~f:(fun word ->
      refuses ~naming:("`" ^ word ^ " 5`") (doc (word ^ "\n  5 fired")));
  p "the exception's name beside the number of a tag that is no rejection code is refused"
    (refuses ~naming:("`Non_virtual " ^ "3`") (doc ("Non_virtual " ^ "3 fired")));
  p "a comment mints nothing: a retired tag there is refused"
    (refuses ~naming:"lib/b.ml" [ ("lib/b.ml", "(* " ^ tag 5 "fixture-gone" ^ " *)") ]);
  p "a test mints nothing: a retired tag it constructs is refused"
    (refuses ~naming:"test/t.ml"
       [ ("test/t.ml", Printf.sprintf "let x = Site %S" (tag 5 "fixture-gone")) ]);
  p_all "text that is no citation passes"
    [
      "0000:01:00." ^ alpha;
      "v1." ^ alpha;
      "x" ^ alpha;
      alpha ^ "_x";
      tag 5 "word";
      tag 5 "two-";
      tag 5 "Two-words";
      "provenance 5x";
      "Non_virtual_5 5";
      "my_provenance 5";
    ]
    ~f:(fun text -> List.is_empty (refused (doc text)));
  (let own = tag 5 "test-own" in
   let constructs = ("test/t.ml", Printf.sprintf "let x = Tn.Site %S" own) in
   p_empty "a test's own tag may be cited while a test constructs it" ~over:[ constructs ]
     (refused (constructs :: doc own));
   p_all "and is refused once the tests only mention it"
     [ "(* " ^ own ^ " *)"; Printf.sprintf "let x = %S" own ]
     ~f:(fun text -> refuses ~naming:("test/t.ml: `" ^ own ^ "`") [ ("test/t.ml", text) ]));
  p "a library source may not mint a test's tag"
    (refuses ~naming:"lib/b.ml mints"
       [ ("lib/b.ml", Printf.sprintf "let x = %S" (tag 5 "test-own")) ]);
  p_all "Site applied to a literal that is no tag is refused"
    [ "nope"; tag 5 "word" ]
    ~f:(fun s ->
      refuses ~naming:"applies Site" [ ("lib/b.ml", Printf.sprintf "let x = Tn.Site %S" s) ]);
  let other = tag 3 "fixture-other" in
  let collides = [ ("lib/b.ml", Printf.sprintf "let x = %S" other) ] in
  p "a number minted under two tags is refused" (refuses ~naming:(alpha ^ " and " ^ other) collides);
  p_empty "a pinned collision passes" ~over:(refused collides)
    (refused ~pinned:[ [ alpha; other ] ] collides);
  p "a pin that no longer holds is refused"
    (List.length (refused ~pinned:[ [ alpha; other ] ] []) = 1)
