(* gh-ocannl-778: synthetic positive and negative controls for
   [Test_scan.Resource_fault_inventory_scan], exercising every refusal class beside the nearest
   valid inventory table. *)

open Base
open Verdict.Claims
module Scan = Test_scan.Resource_fault_inventory_scan

let points = [ "Point_a"; "Point_b" ]
let fi_exports = Set.of_list (module String) [ "with_callback"; "hit" ]

let autotune_mli =
  {|
include module type of struct
  include Sketch_families
end
include module type of struct
  include Autotune_types
end
val on_candidate_measured : unit -> unit
module Seam : sig
  val with_hook : unit -> unit
end
module Context_driver : Driver with type ctx = unit
module Make (D : Driver) : sig
  val tune : unit -> unit
end
include module type of Make (Context_driver)
|}

let sketch_families_mli =
  {|
val with_sketch_builder_fault : (unit -> unit) -> (unit -> 'a) -> 'a
module Family_decision : sig
  type t
end
|}

let autotune_types_ml =
  {|
open Other_module

type seeded_memo = Seeded_memo.t

let exported_helper x =
  let private_local = x + 1 in
  private_local

let _ = ()

external prim_op : unit -> unit = "prim_op"

exception Types_error

module Sub = struct
  let sub_val = 1
end

module Sealed : sig
  val pub : int
end = struct
  let secret = 0
  let pub = secret
end

module type Driver = sig
  type ctx
  val rollback_execution : ctx -> int -> unit
end
|}

let resolve_module = function
  | "Sketch_families" ->
      Some
        (Scan.Interface { path = "arrayjit/lib/sketch_families.mli"; content = sketch_families_mli })
  | "Autotune_types" ->
      Some
        (Scan.Implementation
           { path = "arrayjit/lib/autotune_types.ml"; content = autotune_types_ml })
  | _ -> None

let autotune_res =
  Scan.mli_exports ~source:"arrayjit/autotune/autotune.mli" ~resolve_module autotune_mli

let autotune_exports = autotune_res.exports
let autotune_res_unresolved = Scan.mli_exports ~source:"arrayjit/autotune/autotune.mli" autotune_mli
let autotune_exports_unresolved = autotune_res_unresolved.exports

let existing_files =
  Set.of_list (module String) [ "test/operations/real_test.ml"; "arrayjit/test/other_test.ml" ]

let run doc =
  Scan.check ~points ~fi_exports ~autotune_exports ~file_exists:(Set.mem existing_files) doc

let valid_doc =
  {|# Inventory

| Seam | Failure mode | Status and acceptance evidence | Remaining leg |
| --- | --- | --- | --- |
| Seam A | Fails A | Covered: `test/operations/real_test.ml` hits `Point_a`, `Autotune.on_candidate_measured`, `Autotune.tune`, and `Autotune.Seam.with_hook`. | None. |
| Seam B | Fails B | Covered: `arrayjit/test/other_test.ml` hits `Resource_fault_injection.Point_b` via `Resource_fault_injection.with_callback`. | None. |
| Seam C | Uncovered | Structural guard only. | Hardware leg pending. |
|}

let () =
  let ok = run valid_doc in
  p "valid inventory reports exact row count" (ok.data_rows = 3);
  p_empty "valid inventory passes with zero findings" ~over:points ok.findings;

  (* 1. Missing point constructor *)
  let missing_point =
    {|
| Seam | Failure mode | Status and acceptance evidence | Remaining leg |
| --- | --- | --- | --- |
| Seam A | Fails A | Covered: `test/operations/real_test.ml` hits `Point_a`. | None. |
|}
  in
  p "missing point constructor is refused"
    (List.exists (run missing_point).findings ~f:(function
      | Scan.Missing_point { point = "Point_b" } -> true
      | _ -> false));

  (* 2. Unknown qualified Resource_fault_injection member *)
  let unknown_fi =
    valid_doc
    ^ "| Seam D | Bad FI | Covered: `test/operations/real_test.ml` hits \
       `Resource_fault_injection.Retired_point`. | None. |\n"
  in
  p "retired or unknown Resource_fault_injection member is refused"
    (List.exists (run unknown_fi).findings ~f:(function
      | Scan.Unknown_fi_member { token = "Resource_fault_injection.Retired_point"; _ } -> true
      | _ -> false));

  (* 3. Renamed or missing test file *)
  let renamed_test =
    valid_doc
    ^ "| Seam E | Renamed | Covered: `test/operations/renamed_test.ml` hits `Point_a`. | None. |\n"
  in
  p "missing cited test file is refused"
    (List.exists (run renamed_test).findings ~f:(function
      | Scan.Missing_cited_file { path = "test/operations/renamed_test.ml"; _ } -> true
      | _ -> false));

  (* 4. Covered row without a cited test path *)
  let covered_no_test =
    valid_doc
    ^ "| Seam F | No path | Covered on `cc`: hits `Point_a` without naming a test file. | None. |\n"
  in
  p "Covered row without a cited test file is refused"
    (List.exists (run covered_no_test).findings ~f:(function
      | Scan.Covered_without_test _ -> true
      | _ -> false));

  (* 5. Unknown Autotune hook (top-level and nested submodule) *)
  let bad_hook =
    valid_doc
    ^ "| Seam G | Bad hook | Covered: `test/operations/real_test.ml` uses \
       `Autotune.nonexistent_hook`. | None. |\n"
  in
  p "unknown Autotune hook is refused"
    (List.exists (run bad_hook).findings ~f:(function
      | Scan.Unknown_autotune_hook { token = "Autotune.nonexistent_hook"; _ } -> true
      | _ -> false));

  let bad_nested_hook =
    valid_doc
    ^ "| Seam G2 | Bad nested hook | Covered: `test/operations/real_test.ml` uses \
       `Autotune.Seam.nonexistent_hook`. | None. |\n"
  in
  p "unknown nested Autotune submodule hook is refused"
    (List.exists (run bad_nested_hook).findings ~f:(function
      | Scan.Unknown_autotune_hook { token = "Autotune.Seam.nonexistent_hook"; _ } -> true
      | _ -> false));

  (* 6. Malformed row *)
  let malformed = valid_doc ^ "| Seam H | Too few cells |\n" in
  p "malformed pipe-table row is refused"
    (List.exists (run malformed).findings ~f:(function
      | Scan.Malformed_row { cells = 2; _ } -> true
      | _ -> false));

  (* 7. Unclosed backtick *)
  let unclosed =
    valid_doc
    ^ "| Seam I | Unclosed | Covered: `test/operations/real_test.ml` `unclosed | None. |\n"
  in
  p "unclosed backtick in table row is refused"
    (List.exists (run unclosed).findings ~f:(function
      | Scan.Unclosed_backtick _ -> true
      | _ -> false));

  (* 8. Included sibling .mli hooks (include module type of struct include Sketch_families end) *)
  let included_hook_doc =
    valid_doc
    ^ "| Seam J | Sketch fault | Covered: `test/operations/real_test.ml` uses \
       `Autotune.with_sketch_builder_fault` and `Autotune.Family_decision.t`. | None. |\n"
  in
  p_empty "included sibling .mli hooks resolve" ~over:points (run included_hook_doc).findings;
  let unresolved =
    Scan.check ~points ~fi_exports ~autotune_exports:autotune_exports_unresolved
      ~file_exists:(Set.mem existing_files) included_hook_doc
  in
  p "without sibling resolution, included hooks are refused (negative control)"
    (List.exists unresolved.findings ~f:(function
      | Scan.Unknown_autotune_hook { token = "Autotune.with_sketch_builder_fault"; _ } -> true
      | _ -> false));
  let bad_included_nested =
    valid_doc
    ^ "| Seam J2 | Bad included nested hook | Covered: `test/operations/real_test.ml` uses \
       `Autotune.Family_decision.nonexistent`. | None. |\n"
  in
  p "unknown member of included sibling submodule is refused"
    (List.exists (run bad_included_nested).findings ~f:(function
      | Scan.Unknown_autotune_hook { token = "Autotune.Family_decision.nonexistent"; _ } -> true
      | _ -> false));

  (* 9. Included sibling .ml hooks and privacy (gh-ocannl-2725) *)
  p_empty "resolved sibling .mli and .ml includes produce zero unresolved entries"
    ~over:autotune_res.resolved_includes autotune_res.unresolved_includes;
  let ml_included_doc =
    valid_doc
    ^ "| Seam K | ML-backed include | Covered: `test/operations/real_test.ml` uses \
       `Autotune.Driver.rollback_execution`, `Autotune.Context_driver.rollback_execution`, \
       `Autotune.seeded_memo`, `Autotune.exported_helper`, `Autotune.prim_op`, \
       `Autotune.Types_error`, `Autotune.Sub.sub_val`, and `Autotune.Sealed.pub`. | None. |\n"
  in
  p_empty "included sibling .ml signature items and Driver members resolve" ~over:points
    (run ml_included_doc).findings;
  let hidden_tokens =
    [
      "Autotune.Seeded_memo";
      "Autotune.Seeded_memo.t";
      "Autotune.private_local";
      "Autotune.Sealed.secret";
      "Autotune.Other_module";
    ]
  in
  p_all "private helpers, opened modules, and type-only Seeded_memo stay hidden" hidden_tokens
    ~f:(fun token ->
      let doc =
        valid_doc
        ^ Printf.sprintf
            "| Seam K2 | Hidden | Covered: `test/operations/real_test.ml` uses `%s`. | None. |\n"
            token
      in
      List.exists (run doc).findings ~f:(function
        | Scan.Unknown_autotune_hook { token = found; _ } -> String.equal found token
        | _ -> false));

  (* 10. resolve_in_dir prefers .mli over .ml and falls back to .ml *)
  let dir_files =
    Map.of_alist_exn
      (module String)
      [
        ("arrayjit/lib/both.mli", "val from_mli : unit -> unit\n");
        ("arrayjit/lib/both.ml", "let from_ml () = ()\nlet from_mli () = ()\n");
        ("arrayjit/lib/impl_only.ml", "let from_impl () = ()\n");
      ]
  in
  let dir_resolver = Scan.resolve_in_dir ~read_file:(Map.find dir_files) ~dir:"arrayjit/lib" in
  let both_res =
    Scan.mli_exports ~source:"root.mli" ~resolve_module:dir_resolver
      "include module type of struct include Both end\n\
       include module type of struct include Impl_only end\n"
  in
  p_empty "resolve_in_dir resolves both .mli and .ml siblings with zero unresolved entries"
    ~over:both_res.resolved_includes both_res.unresolved_includes;
  p "resolve_in_dir prefers .mli over .ml and hides implementation-only bindings"
    (Set.mem both_res.exports "from_mli"
    && (not (Set.mem both_res.exports "from_ml"))
    && Set.mem both_res.exports "from_impl");
  p "resolve_in_dir returns None when neither .mli nor .ml exists"
    (Option.is_none (dir_resolver "Absent_module"));

  (* 11. Fail-closed unresolved includes naming module and includer (gh-ocannl-2725) *)
  p "without sibling resolution, every unresolved include names its module and .mli"
    (List.exists autotune_res_unresolved.unresolved_includes ~f:(fun u ->
         String.equal u.includer "arrayjit/autotune/autotune.mli"
         && String.equal u.module_name "Sketch_families")
    && List.exists autotune_res_unresolved.unresolved_includes ~f:(fun u ->
        String.equal u.includer "arrayjit/autotune/autotune.mli"
        && String.equal u.module_name "Autotune_types"));
  let nested_missing_res =
    let resolve = function
      | "Inner" ->
          Some
            (Scan.Interface
               {
                 path = "arrayjit/lib/inner.mli";
                 content = "include module type of struct include Does_not_exist end\n";
               })
      | _ -> None
    in
    Scan.mli_exports ~source:"arrayjit/autotune/autotune.mli" ~resolve_module:resolve
      "include module type of struct include Inner end\n"
  in
  p "unresolved include inside an included .mli names the inner .mli and module"
    (match nested_missing_res.unresolved_includes with
    | [ { includer = "arrayjit/lib/inner.mli"; module_name = "Does_not_exist" } ] -> true
    | _ -> false);
  let ml_missing_res =
    let resolve = function
      | "Impl_with_missing" ->
          Some
            (Scan.Implementation
               { path = "arrayjit/lib/impl_with_missing.ml"; content = "include Missing_in_ml\n" })
      | _ -> None
    in
    Scan.mli_exports ~source:"arrayjit/lib/autotune.mli" ~resolve_module:resolve
      "include module type of struct include Impl_with_missing end\n"
  in
  p "unresolved include inside an included .ml names that .ml and module"
    (match ml_missing_res.unresolved_includes with
    | [ { includer = "arrayjit/lib/impl_with_missing.ml"; module_name = "Missing_in_ml" } ] -> true
    | _ -> false);
  let qualified_missing_res =
    Scan.mli_exports ~source:"arrayjit/lib/autotune.mli"
      "include module type of Foo.Bar\ninclude Unknown_sig\n"
  in
  p "qualified and unknown module-type includes fail closed naming each target"
    (List.exists qualified_missing_res.unresolved_includes ~f:(fun u ->
         String.equal u.includer "arrayjit/lib/autotune.mli" && String.equal u.module_name "Foo.Bar")
    && List.exists qualified_missing_res.unresolved_includes ~f:(fun u ->
        String.equal u.includer "arrayjit/lib/autotune.mli"
        && String.equal u.module_name "Unknown_sig"));

  (* 12. Mutual include cycles and module shadowing terminate cleanly *)
  let cyclic_res =
    let resolve = function
      | "Cycle_b" ->
          Some
            (Scan.Interface
               {
                 path = "cycle_b.mli";
                 content = "val from_b : unit\ninclude module type of struct include Cycle_a end\n";
               })
      | "Cycle_a" ->
          Some
            (Scan.Interface
               {
                 path = "cycle_a.mli";
                 content = "val from_a : unit\ninclude module type of struct include Cycle_b end\n";
               })
      | _ -> None
    in
    Scan.mli_exports ~source:"cycle_a.mli" ~resolve_module:resolve
      "val from_a : unit\ninclude module type of struct include Cycle_b end\n"
  in
  p_empty "mutual include cycle produces zero unresolved entries" ~over:cyclic_res.resolved_includes
    cyclic_res.unresolved_includes;
  p "mutual include cycle terminates and collects both modules' exports"
    (Set.mem cyclic_res.exports "from_a" && Set.mem cyclic_res.exports "from_b");
  let alias_shadow_res =
    Scan.mli_exports ~source:"alias_shadow.mli"
      {|
module M : sig
  val from_first : int
end
module Nested : sig
  module M = M
end
|}
  in
  p_empty "nested self-shadowing module alias produces zero unresolved entries"
    ~over:(Set.to_list alias_shadow_res.exports)
    alias_shadow_res.unresolved_includes;
  p "nested self-shadowing module alias resolves the outer module's exports"
    (Set.mem alias_shadow_res.exports "Nested.M.from_first");

  (* 13. Lexical declaration scope on module-type aliases under nested shadowing *)
  let nested_shadow_res =
    Scan.mli_exports ~source:"nested_shadow.mli"
      {|
module type S = sig
  val a : int
end
module type T = S
module Nested : sig
  module type S = sig
    val b : int
  end
  include T
end
|}
  in
  p_empty "module-type alias under nested shadowing produces zero unresolved entries"
    ~over:nested_shadow_res.resolved_includes nested_shadow_res.unresolved_includes;
  p "module-type alias preserves its declaration scope under nested shadowing"
    (Set.mem nested_shadow_res.exports "Nested.a"
    && not (Set.mem nested_shadow_res.exports "Nested.b"));

  (* 14. Functor parameters bind in lexical scope and shadow siblings (mli and ml) *)
  let functor_resolve = function
    | "X" -> Some (Scan.Interface { path = "x.mli"; content = "val from_sibling : int\n" })
    | "Impl_functor" ->
        Some
          (Scan.Implementation
             {
               path = "impl_functor.ml";
               content =
                 "module G (X : sig val from_ml_param : int end) = struct\n  include X\nend\n";
             })
    | _ -> None
  in
  let functor_res =
    Scan.mli_exports ~source:"functor.mli" ~resolve_module:functor_resolve
      {|
module F (X : sig
  val from_mli_param : int
end) : sig
  include module type of X
end
include module type of struct
  include Impl_functor
end
|}
  in
  p_empty "functor parameter includes resolve with zero unresolved entries"
    ~over:functor_res.resolved_includes functor_res.unresolved_includes;
  p "functor parameter bindings shadow same-named sibling modules in .mli and .ml"
    (Set.mem functor_res.exports "F.from_mli_param"
    && (not (Set.mem functor_res.exports "F.from_sibling"))
    && Set.mem functor_res.exports "G.from_ml_param"
    && not (Set.mem functor_res.exports "G.from_sibling"));

  (* 15. Constrained includes validate the target without leaking unsealed helpers *)
  let constrained_missing_res =
    Scan.mli_exports ~source:"constrained_missing.mli"
      {|
include module type of struct
  include (Missing_target : sig
    val hook : int
  end)
end
|}
  in
  p "constrained include of a missing module fails closed naming the target and .mli"
    (match constrained_missing_res.unresolved_includes with
    | [ { includer = "constrained_missing.mli"; module_name = "Missing_target" } ] -> true
    | _ -> false);
  let constrained_present_res =
    let resolve = function
      | "Impl_mod" ->
          Some
            (Scan.Implementation
               { path = "impl_mod.ml"; content = "let secret = 0\nlet pub = secret\n" })
      | _ -> None
    in
    Scan.mli_exports ~source:"constrained_present.mli" ~resolve_module:resolve
      {|
include module type of struct
  include (Impl_mod : sig
    val pub : int
  end)
end
|}
  in
  p_empty "constrained include of a present .ml module resolves with zero unresolved entries"
    ~over:constrained_present_res.resolved_includes constrained_present_res.unresolved_includes;
  p "constrained include exports only the constraining signature and hides unsealed bindings"
    (Set.mem constrained_present_res.exports "pub"
    && not (Set.mem constrained_present_res.exports "secret"));

  (* 16. Functor applications and parameter signatures fail closed on unresolved includes *)
  let functor_app_missing_res =
    Scan.mli_exports ~source:"app_missing.mli"
      {|
module Make (D : sig end) : sig
  val tune : unit -> unit
end
include module type of Make (Missing_driver)
|}
  in
  p "functor application with a missing module argument fails closed naming the argument"
    (match functor_app_missing_res.unresolved_includes with
    | [ { includer = "app_missing.mli"; module_name = "Missing_driver" } ] -> true
    | _ -> false);
  let functor_app_struct_missing_res =
    Scan.mli_exports ~source:"app_struct_missing.mli"
      {|
module Make (D : sig end) : sig
  val tune : unit -> unit
end
include module type of Make (struct
  include Missing_driver
end)
|}
  in
  p "functor application with an inline struct include of a missing module fails closed"
    (match functor_app_struct_missing_res.unresolved_includes with
    | [ { includer = "app_struct_missing.mli"; module_name = "Missing_driver" } ] -> true
    | _ -> false);
  let functor_param_missing_res =
    let resolve = function
      | "Impl_functor_params" ->
          Some
            (Scan.Implementation
               {
                 path = "impl_functor_params.ml";
                 content =
                   {|
module G (X : sig
  include module type of Missing_ml_param
end) = struct end
module G2 (_ : sig
  include module type of Missing_anon_ml
end) = struct end
|};
               })
      | _ -> None
    in
    Scan.mli_exports ~source:"param_missing.mli" ~resolve_module:resolve
      {|
module F (X : sig
  include module type of Missing_mli_param
end) : sig end
module F2 (_ : sig
  include module type of Missing_anon_mli
end) : sig end
include module type of struct
  include Impl_functor_params
end
|}
  in
  p "unused named and anonymous functor parameter includes fail closed in .mli and .ml"
    (List.exists functor_param_missing_res.unresolved_includes ~f:(fun u ->
         String.equal u.includer "param_missing.mli"
         && String.equal u.module_name "Missing_mli_param")
    && List.exists functor_param_missing_res.unresolved_includes ~f:(fun u ->
        String.equal u.includer "param_missing.mli" && String.equal u.module_name "Missing_anon_mli")
    && List.exists functor_param_missing_res.unresolved_includes ~f:(fun u ->
        String.equal u.includer "impl_functor_params.ml"
        && String.equal u.module_name "Missing_ml_param")
    && List.exists functor_param_missing_res.unresolved_includes ~f:(fun u ->
        String.equal u.includer "impl_functor_params.ml"
        && String.equal u.module_name "Missing_anon_ml"));

  (* 17. Destructive with-substitutions are refused naming form and site; ordinary = stays
     supported *)
  let destructive_refused_res =
    Scan.mli_exports ~source:"destructive.mli"
      {|
module type S = sig
  type t
  module M : sig
    val x : int
  end
  module type T = sig
    val y : int
  end
  val hook : int
end
module Other : sig
  val x : int
end
module type Other_sig = sig
  val y : int
end
module Public_type : sig
  include S with type t := int
end
module Public_mod : sig
  include S with module M := Other
end
module Public_mty : sig
  include S with module type T := Other_sig
end
|}
  in
  p "destructive with-substitutions are refused naming form, path, and site"
    (List.exists destructive_refused_res.unresolved_includes ~f:(fun u ->
         String.equal u.includer "destructive.mli"
         && String.is_prefix u.module_name ~prefix:"destructive with type t := ... (line ")
    && List.exists destructive_refused_res.unresolved_includes ~f:(fun u ->
        String.equal u.includer "destructive.mli"
        && String.is_prefix u.module_name ~prefix:"destructive with module M := ... (line ")
    && List.exists destructive_refused_res.unresolved_includes ~f:(fun u ->
        String.equal u.includer "destructive.mli"
        && String.is_prefix u.module_name ~prefix:"destructive with module type T := ... (line ")
    && (not (Set.mem destructive_refused_res.exports "Public_type.t"))
    && (not (Set.mem destructive_refused_res.exports "Public_mod.M"))
    && not (Set.mem destructive_refused_res.exports "Public_mty.T"));
  let equality_with_res =
    Scan.mli_exports ~source:"equality_with.mli"
      {|
module type S = sig
  type t
  val hook : int
end
module Public_eq : sig
  include S with type t = int
end
|}
  in
  p_empty "ordinary with-type equality produces zero unresolved entries"
    ~over:equality_with_res.resolved_includes equality_with_res.unresolved_includes;
  p "ordinary with-type equality keeps the equated type exported"
    (Set.mem equality_with_res.exports "Public_eq.t"
    && Set.mem equality_with_res.exports "Public_eq.hook");

  (* 18. Open brings known local modules and module types into scope without exporting them *)
  let sibling_seeded_memo_calls = ref 0 in
  let open_shadow_res =
    let resolve = function
      | "Seeded_memo" ->
          Int.incr sibling_seeded_memo_calls;
          Some
            (Scan.Interface
               {
                 path = "arrayjit/lib/seeded_memo.mli";
                 content =
                   "val create : unit -> unit\n\
                    module Sub : sig\n\
                   \  val from_sibling_sub : int\n\
                    end\n";
               })
      | "Impl_open" ->
          Some
            (Scan.Implementation
               {
                 path = "arrayjit/lib/impl_open.ml";
                 content =
                   {|
module Sub = struct
  let from_outer_sub = 1
end
module Wrapper = struct
  module Seeded_memo = struct
    let hook = 1
  end
  let unincluded = 2
end
module Public = struct
  open! Wrapper
  include Seeded_memo
end
module Ext_open = struct
  open Unknown_ext.Seeded_memo
  include Sub
end
|};
               })
      | _ -> None
    in
    Scan.mli_exports ~source:"open_shadow.mli" ~resolve_module:resolve
      {|
include module type of struct
  include Impl_open
end
module type Local_sig = sig
  val outer_val : int
end
module Sig_wrapper : sig
  module type Local_sig = sig
    val inner_val : int
  end
end
module Public_sig : sig
  open Sig_wrapper
  include Local_sig
end
|}
  in
  p_empty "opened local modules and module types resolve with zero unresolved entries"
    ~over:open_shadow_res.resolved_includes open_shadow_res.unresolved_includes;
  p "open in .ml resolves local shadowed module instead of same-named sibling"
    (Set.mem open_shadow_res.exports "Public.hook"
    && (not (Set.mem open_shadow_res.exports "Public.create"))
    && not (Set.mem open_shadow_res.exports "Public.unincluded"));
  p "qualified open with unknown prefix never falls back to a same-named sibling"
    (!sibling_seeded_memo_calls = 0
    && Set.mem open_shadow_res.exports "Ext_open.from_outer_sub"
    && not (Set.mem open_shadow_res.exports "Ext_open.from_sibling_sub"));
  p "open in .mli resolves opened module type instead of outer same-named module type"
    (Set.mem open_shadow_res.exports "Public_sig.inner_val"
    && not (Set.mem open_shadow_res.exports "Public_sig.outer_val"));

  (* 19. Abstract module types shadow in both directions and cannot be included *)
  let abstract_local_shadows_open_res =
    Scan.mli_exports ~source:"abstract_local.mli"
      {|
module Wrapper : sig
  module type S = sig
    val ghost : int
  end
end
module Public : sig
  open Wrapper
  module Before : S
  module type S
  module After : S
end
|}
  in
  p_empty "abstract module type shadowing an opened concrete one produces zero unresolved entries"
    ~over:(Set.to_list abstract_local_shadows_open_res.exports)
    abstract_local_shadows_open_res.unresolved_includes;
  p "abstract module type shadows an opened concrete module type"
    (Set.mem abstract_local_shadows_open_res.exports "Public.Before.ghost"
    && Set.mem abstract_local_shadows_open_res.exports "Public.After"
    && not (Set.mem abstract_local_shadows_open_res.exports "Public.After.ghost"));
  let abstract_open_shadows_outer_res =
    Scan.mli_exports ~source:"abstract_open.mli"
      {|
module type S = sig
  val outer_ghost : int
end
module Wrapper : sig
  module type S
end
module Public : sig
  open Wrapper
  module After : S
end
|}
  in
  p_empty
    "opened abstract module type shadowing an outer concrete one produces zero unresolved entries"
    ~over:(Set.to_list abstract_open_shadows_outer_res.exports)
    abstract_open_shadows_outer_res.unresolved_includes;
  p "opened abstract module type shadows an enclosing concrete module type"
    (Set.mem abstract_open_shadows_outer_res.exports "Public.After"
    && not (Set.mem abstract_open_shadows_outer_res.exports "Public.After.outer_ghost"));
  let abstract_include_res =
    Scan.mli_exports ~source:"abstract_include.mli"
      {|
module type S
module Public : sig
  include S
end
|}
  in
  p "including an abstract module type fails closed naming the abstract module type"
    (match abstract_include_res.unresolved_includes with
    | [ { includer = "abstract_include.mli"; module_name = "abstract module type S" } ] -> true
    | _ -> false);

  (* 20. Ordinary type equalities resolve; with module and with module type equalities fail
     closed *)
  let with_type_eq_res =
    Scan.mli_exports ~source:"with_type_eq.mli"
      {|
module type S = sig
  type t
  val hook : t -> unit
end
module Public : sig
  include S with type t = int
end
|}
  in
  p_empty "ordinary with type equality produces zero unresolved entries"
    ~over:with_type_eq_res.resolved_includes with_type_eq_res.unresolved_includes;
  p "ordinary with type equality exports the constrained signature"
    (Set.mem with_type_eq_res.exports "Public.t" && Set.mem with_type_eq_res.exports "Public.hook");
  let unsupported_with_eq_res =
    Scan.mli_exports ~source:"unsupported_with_eq.mli"
      {|
module type S = sig
  val hook : int
end
module type Box = sig
  module type S
  module M : S
end
module Real : sig
  val hidden : int
end
module type Mod_box = sig
  module M : sig end
end
module type Outer = sig
  module Inner : sig
    module type S
  end
end
module Public_mty : sig
  include Box with module type S = S
end
module Public_mod : sig
  include Mod_box with module M = Real
end
module Public_nested_mty : sig
  include Outer with module type Inner.S = S
end
|}
  in
  p "with module type equalities fail closed without partially resolving dependent bindings"
    (List.exists unsupported_with_eq_res.unresolved_includes ~f:(fun u ->
         String.equal u.includer "unsupported_with_eq.mli"
         && String.is_prefix u.module_name ~prefix:"unsupported with module type S = ... (line ")
    && List.exists unsupported_with_eq_res.unresolved_includes ~f:(fun u ->
        String.equal u.includer "unsupported_with_eq.mli"
        && String.is_prefix u.module_name
             ~prefix:"unsupported with module type Inner.S = ... (line ")
    && (not (Set.mem unsupported_with_eq_res.exports "Public_mty.M.hook"))
    && not (Set.mem unsupported_with_eq_res.exports "Public_mty.S.hook"));
  p "with module equalities fail closed without leaking RHS members"
    (List.exists unsupported_with_eq_res.unresolved_includes ~f:(fun u ->
         String.equal u.includer "unsupported_with_eq.mli"
         && String.is_prefix u.module_name ~prefix:"unsupported with module M = ... (line ")
    && (not (Set.mem unsupported_with_eq_res.exports "Public_mod.M.hidden"))
    && not (Set.mem unsupported_with_eq_res.exports "Public_mod.hidden"))
