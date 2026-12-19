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
        (String.equal (Src.head plain) "A" && String.equal (Src.head applied) "F"));
  Verdict.case "Test_utils.with_tree and remove_tree" (fun () ->
      let seen_root = ref "" in
      let seen_data =
        Test_utils.with_tree
          [ ("nested/a.ml", "let a = 1\n"); ("b.ml", "let b = 2\n") ]
          (fun root ->
            seen_root := root;
            Stdio.In_channel.read_all (Stdlib.Filename.concat root "nested/a.ml"))
      in
      p "with_tree writes nested relative files" (String.equal seen_data "let a = 1\n");
      p "with_tree removes its scratch tree after returning"
        (not (Stdlib.Sys.file_exists !seen_root));
      let raises_invalid_arg f =
        match f () with _ -> false | exception Invalid_argument _ -> true
      in
      p "with_tree refuses an absolute path"
        (raises_invalid_arg (fun () -> Test_utils.with_tree [ ("/tmp/escape.ml", "x") ] ignore));
      p "with_tree refuses a parent-traversal path"
        (raises_invalid_arg (fun () -> Test_utils.with_tree [ ("../escape.ml", "x") ] ignore));
      let scratch = Stdlib.Filename.temp_dir "ocannl_remove_src_" "" in
      let locked = Stdlib.Filename.concat scratch "readonly_dir" in
      Unix.mkdir locked 0o700;
      let readonly_file = Stdlib.Filename.concat locked "f.txt" in
      Stdio.Out_channel.write_all readonly_file ~data:"x";
      if not Stdlib.Sys.win32 then (
        Unix.chmod readonly_file 0o444;
        Unix.chmod locked 0o500);
      Test_utils.remove_tree scratch;
      p "remove_tree removes a tree containing a read-only directory"
        (not (Stdlib.Sys.file_exists scratch));
      Test_utils.remove_tree scratch;
      p "remove_tree is a no-op on an absent path" (not (Stdlib.Sys.file_exists scratch));
      let outside = Stdlib.Filename.temp_dir "ocannl_remove_target_" "" in
      let keep_file = Stdlib.Filename.concat outside "keep.txt" in
      Stdio.Out_channel.write_all keep_file ~data:"intact\n";
      Exn.protect
        ~finally:(fun () -> Test_utils.remove_tree outside)
        ~f:(fun () ->
          let link_root = Stdlib.Filename.temp_dir "ocannl_remove_link_" "" in
          let link = Stdlib.Filename.concat link_root "dir_link" in
          let symlink_ok =
            match Unix.symlink ~to_dir:true outside link with
            | () -> true
            | exception Unix.Unix_error ((EACCES | EPERM | ENOSYS | EOPNOTSUPP), _, _) -> false
            | exception Unix.Unix_error _ when Stdlib.Sys.win32 && not (Unix.has_symlink ()) ->
                false
          in
          let symlink_leg =
            Verdict.leg ~aggregation:`Environment ~when_:symlink_ok
              ~on:"environment without directory symlinks" ()
          in
          Exn.protect
            ~finally:(fun () -> Test_utils.remove_tree link_root)
            ~f:(fun () ->
              in_leg ~leg:symlink_leg "remove_tree removes a tree containing a directory symlink"
                (fun label ->
                  Test_utils.remove_tree link_root;
                  p label (not (Stdlib.Sys.file_exists link_root)));
              in_leg ~leg:symlink_leg
                "remove_tree never follows a directory symlink into its target" (fun label ->
                  p label (Stdlib.Sys.file_exists keep_file)));
          (* Also pin that local-functor inlining stays intact for Verdict_scan and
             Tensorized_census_scan (local Codex review findings). *)
          let functor_verdict =
            {|module Make (_ : sig end) = struct module V = Verdict.Claims end
include Make (struct end)
let () = V.p_all ~min:0 "check" [ true ] ~f:(fun x -> x)|}
          in
          p
            "Verdict_scan.floor_census resolves Verdict claims exported by an included local \
             functor"
            (not (List.is_empty (Test_scan.Verdict_scan.floor_census functor_verdict).below_one));
          let functor_census =
            {|module Make (_ : sig end) = struct let execute = Context.run end
include Make (struct end)
let check ctx routine =
  ignore (execute ctx routine : Context.t);
  Verdict.p "tensorized matches reference" true|}
          in
          p
            "Tensorized_census_scan.unjudged tracks execution helpers exported by an included \
             local functor"
            (not (List.is_empty (Test_scan.Tensorized_census_scan.unjudged functor_census)))));
  Verdict.case "Ocaml_source.Printf_format.scan_directive" (fun () ->
      let open Src.Printf_format in
      p "reads length modifier and conversion together"
        (match scan_directive ~allow_underscore:false "%04ld" 0 with
        | Directive
            { start = 0; stop = 4; conversion = 'd'; length_modifier = Some 'l'; stars = 0; _ } ->
            true
        | _ -> false);
      p "counts dynamic * width and precision arguments"
        (match scan_directive ~allow_underscore:true "%*.*f" 0 with
        | Directive { stop = 4; conversion = 'f'; stars = 2; has_modifiers = true; _ } -> true
        | _ -> false);
      p "distinguishes trailing % from unterminated modifiers"
        (Poly.equal (scan_directive ~allow_underscore:false "end%" 3) Trailing_percent
        && Poly.equal (scan_directive ~allow_underscore:false "%-12" 0) Unterminated));
  Verdict.case "Source_inventory test-source selectors" (fun () ->
      let module Inv = Test_scan.Source_inventory in
      p "is_test_dir recognizes test/ and */test/ paths"
        (Inv.is_test_dir "test/operations/a.ml"
        && Inv.is_test_dir "arrayjit/test/a.mli"
        && not (Inv.is_test_dir "arrayjit/lib/a.ml"));
      p "is_test_source selects test/ and arrayjit/test/ .ml files, excluding ppx _expected.ml"
        (Inv.is_test_source "test/operations/a.ml"
        && Inv.is_test_source "arrayjit/test/a.ml"
        && (not (Inv.is_test_source "test/operations/a.mli"))
        && not (Inv.is_test_source "test/ppx/foo_expected.ml"));
      p "is_test_source honors include_arrayjit_test and include_ppx_expected flags"
        ((not (Inv.is_test_source ~include_arrayjit_test:false "arrayjit/test/a.ml"))
        && Inv.is_test_source ~include_ppx_expected:true "test/ppx/foo_expected.ml"))
