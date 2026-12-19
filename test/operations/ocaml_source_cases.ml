(* ahrefs/ocannl#2939 (row T1): pins [Test_scan.Ocaml_source] (parse ?file ?offset, parse_interface,
   peel, longident helpers). *)

open Base
open Verdict.Claims
module Src = Test_scan.Ocaml_source

let error_fname f =
  match f () with
  | _ -> None
  | exception exn ->
      Option.map (Ppxlib.Location.Error.of_exn exn) ~f:(fun err ->
          (Ppxlib.Location.Error.get_location err).loc_start.pos_fname)

let first_expr source =
  match Src.parse source with
  | [ { pstr_desc = Pstr_eval (expr, _); _ } ] -> expr
  | _ -> failwith "expected single expression"

let () =
  Verdict.case "Ocaml_source.parse ?file stamps locations and parse errors" (fun () ->
      p "parse error in a scanned .ml names the file"
        (Option.equal String.equal
           (error_fname (fun () -> ignore (Src.parse ~file:"planted/broken.ml" "let =")))
           (Some "planted/broken.ml"));
      p "parse error in a scanned .mli names the file"
        (Option.equal String.equal
           (error_fname (fun () -> ignore (Src.parse_interface ~file:"planted/broken.mli" "val :")))
           (Some "planted/broken.mli"));
      let items = Src.parse ~file:"sample.ml" ~offset:100 "let x = 1\n" in
      let loc = (List.hd_exn items).pstr_loc in
      p "parsed AST location carries the stamped file name"
        (String.equal loc.loc_start.pos_fname "sample.ml");
      p "parsed AST location shifts byte offsets while keeping line 1"
        (loc.loc_start.pos_cnum >= 100 && Src.line loc = 1));
  Verdict.case "Ocaml_source.peel strips constraints and coercions" (fun () ->
      let check label source expected =
        let peeled = Src.peel (first_expr source) in
        p label
          (Option.equal (List.equal String.equal) (Src.longident_of peeled) (Some [ expected ]))
      in
      check "strips Pexp_constraint" "(x : int)" "x";
      check "strips Pexp_coerce" "(x :> t)" "x";
      check "strips Pexp_coerce with subtype" "(x : a :> b)" "x";
      check "strips mixed nested constraint and coercion" "(((x : a) :> b) : b)" "x");
  Verdict.case "Ocaml_source longident helpers" (fun () ->
      let open Ppxlib.Longident in
      let plain = Ldot (Ldot (Lident "A", "B"), "c") in
      let applied = Ldot (Lapply (Lident "F", Lident "X"), "v") in
      p "components_opt flattens plain paths"
        (Option.equal (List.equal String.equal) (Src.components_opt plain) (Some [ "A"; "B"; "c" ]));
      p "components_opt returns None on Lapply" (Option.is_none (Src.components_opt applied));
      p "all_components descends through Lapply"
        (List.equal String.equal (Src.all_components applied) [ "F"; "X"; "v" ]);
      p "last_opt reads plain terminal component"
        (Option.equal String.equal (Src.last_opt plain) (Some "c"));
      p "last_opt returns None on Lapply"
        (Option.is_none (Src.last_opt (Lapply (Lident "F", Lident "X"))));
      p "head finds leading identifier across Ldot and Lapply"
        (String.equal (Src.head plain) "A" && String.equal (Src.head applied) "F"))
