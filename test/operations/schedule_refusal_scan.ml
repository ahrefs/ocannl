(* gh-ocannl-1323, gh-ocannl-1463: a schedule op refuses via [Result.t], or the raise is an
   invariant -- never a bare [invalid_arg] in between.

   [Schedule.apply_classified] returns [Result.t] directly for the refusals the ops return through
   [Schedule.refuse] ([Error (Illegal_schedule _)]); any exception escaping schedule application is
   a transform bug, fatal under [strict_failure_classification]. Because OCaml has no checked
   exceptions, a new op precondition written the old way, as a bare [invalid_arg], still type-checks
   inside a [Result.t]-returning transform and would end a search instead of declining one candidate
   -- loudly on the C backends, but on the GPU-only paths (Tensorize, cooperative Stage, Fold_mma)
   only on a GPU sweep. The scan stays active for both schedule ops and sketch builders.

   Boundary (gh-ocannl-3025): scan the parsed structure before the first top-level binding of
   [apply_classified] in schedule_transforms.ml or [sketch_schedule] in sketch_families.ml, plus
   that binding itself. Scan all of schedule_presets.ml, requiring [plan_nest] to anchor the file.
   In schedule.ml scan only the bindings named in [fission] below, including their local functions.
   All names are required. We use [Read.pattern_name] after the reader's top-level functor inlining.
   Other later bindings (including [or_raise_transform]) are outside the scan. We do not follow
   callees or resolve aliases. Internal failures ([_exn], bounds, [assert], backtrace rethrows) stay
   fatal during ordinary search.

   Match expression identifiers ending in [invalid_arg], [invalid_argf], [failwith], [failwithf],
   [failwiths], [raise_s] or [raise_cause], and constructor expressions ending in [Invalid_argument]
   or [Failure], however qualified. Other exceptions are outside this list. Comments and strings
   naming raises are not sites. Markers alone are textual: the literal prefix [marker] on the site's
   line or up to four lines above, one site per marker line, nearest first in source order.

   Why this scan stays active (gh-ocannl-2923 stage b, [docs/design/gh-ocannl-1463.md] §§6.2–6.3):
   OCaml has no checked exceptions or typed effects; [-nopervasives -open] leaves qualified and
   compilation-unit raises reachable (and shadowing [Stdlib]/[Base] breaks PPX expansions), a
   monad/effect surface cannot stop raises inside continuations, and [-nostdlib] + [-H] requires
   splitting both [arrayjit.ir] and [arrayjit.autotune_core], maintaining a curated facade over
   [Base], [Stdlib], and lower [Ir] (plus either dropping PPXs from transform modules or
   re-exporting their generated-code dependencies), while still leaving [external "%raise"] and
   unwrapped [Ir] helpers reachable. Reopen retirement only if OCaml gains checked exceptions/typed
   effects or a future refactoring isolates transform libraries with a minimal dependency
   surface. *)

open Base
open Stdio
open Verdict.Claims
module Read = Test_scan.Config_key_scan
module Ast_traverse = Ppxlib.Ast_traverse

let marker = "(* invariant:"
let marker_window = 4

let untyped_idents =
  [ "invalid_arg"; "invalid_argf"; "failwith"; "failwithf"; "failwiths"; "raise_s"; "raise_cause" ]

let untyped_constructors = [ "Invalid_argument"; "Failure" ]

type site = { line : int; what : string }
type region = Through of string | Named of string list | Whole of string

let transforms = Through "apply_classified"
let presets = Whole "plan_nest"

(* Include [fission_segmented], [fission_replay] and their helpers that return a refusal or build a
   thunk that can return one. Once G11 moves fission into its own module, scan that file in full and
   drop this list. *)
let fission =
  Named
    [
      "collect_units";
      "group_units";
      "promoted_placements";
      "promote";
      "reduction_zero_fold";
      "misfit_segmentation";
      "segments_of_plan";
      "fission_state";
      "schedule_by_kind";
      "fallback_single";
      "promote_and_schedule";
      "finalize_segments";
      "resolve_derived_segments";
      "resolve_replayed_segments";
      "fission_result";
      "replay_result";
      "fission_segmented";
      "fission_replay";
    ]

let sketches = Through "sketch_schedule"
let roots = function Through bound | Whole bound -> [ bound ] | Named names -> names
let describe = function Through bound | Whole bound -> bound | Named _ -> "fission"

let bindings (item : Ppxlib.structure_item) =
  match item.pstr_desc with Pstr_value (_, values) -> values | _ -> []

let binds name (vb : Ppxlib.value_binding) =
  Option.equal String.equal (Read.pattern_name vb.pvb_pat) (Some name)

(* Keep the whole prefix, including nested modules. From the boundary onwards select individual
   bindings, so neither a raising wrapper nor an unrelated [and] sibling comes into scope. *)
let select region structure =
  let required = roots region in
  let prefix, rest =
    match region with
    | Whole _ -> (structure, [])
    | Named _ -> ([], structure)
    | Through bound ->
        List.split_while structure ~f:(fun item ->
            not (List.exists (bindings item) ~f:(binds bound)))
  in
  let before = List.concat_map prefix ~f:bindings in
  let named =
    List.concat_map rest ~f:bindings
    |> List.filter ~f:(fun vb -> List.exists required ~f:(fun name -> binds name vb))
  in
  let over = before @ named in
  match List.find required ~f:(fun name -> not (List.exists over ~f:(binds name))) with
  | Some name -> Error ("the source binds no " ^ name)
  | None -> (
      match region with
      | Through bound when not (List.exists before ~f:(binds "refuse")) ->
          Error ("the source must bind refuse before " ^ bound)
      | _ -> Ok (prefix, named, over))

let untyped_sites prefix named =
  let found = ref [] in
  let iterator =
    object
      inherit Ast_traverse.iter as super

      method! expression expression =
        let line = expression.pexp_loc.loc_start.pos_lnum in
        (match expression.pexp_desc with
        | Pexp_ident _ -> (
            match Option.bind (Read.longident_of expression) ~f:List.last with
            | Some name when List.mem untyped_idents name ~equal:String.equal ->
                found := { line; what = name } :: !found
            | _ -> ())
        | Pexp_construct ({ txt; _ }, _) -> (
            match List.last (Read.flatten_longident txt) with
            | Some name when List.mem untyped_constructors name ~equal:String.equal ->
                found := { line; what = name } :: !found
            | _ -> ())
        | _ -> ());
        super#expression expression
    end
  in
  iterator#structure prefix;
  List.iter named ~f:iterator#value_binding;
  List.sort !found ~compare:(fun a b -> Int.compare a.line b.line)

let classify ?file region content =
  let structure = Read.structure_with_inlined_functors ?file content in
  Result.map (select region structure) ~f:(fun (prefix, named, over) ->
      let lines = Array.of_list (String.split_lines content) in
      let has_marker n =
        n >= 1 && n <= Array.length lines && String.is_substring lines.(n - 1) ~substring:marker
      in
      let used = Hash_set.create (module Int) in
      let unmarked =
        List.filter (untyped_sites prefix named) ~f:(fun site ->
            let candidates = List.init (marker_window + 1) ~f:(fun d -> site.line - d) in
            match List.find candidates ~f:(fun n -> has_marker n && not (Hash_set.mem used n)) with
            | Some n ->
                Hash_set.add used n;
                false
            | None -> true)
      in
      (over, unmarked))

let scan ?file label region content =
  let source = Option.value file ~default:label in
  match classify ?file region content with
  | Error e -> fail (source ^ ": " ^ e)
  | Ok (over, unmarked) -> (
      let diagnostic site =
        Printf.sprintf
          "%s:%d: a bare %s: return a typed refusal with [refuse], or mark it (* invariant: why \
           reaching it is a bug *)"
          source site.line site.what
      in
      match region with
      | Whole _ ->
          (* [select] requires the anchor binding even when the file has no raises. *)
          List.iter unmarked ~f:(fun site -> fail (diagnostic site))
      | Through _ | Named _ ->
          List.iter unmarked ~f:(fun site -> eprintf "%s\n" (diagnostic site));
          let where = match region with Through _ -> "through" | _ -> "in" in
          p_empty
            (Printf.sprintf "%s: no unmarked raises %s %s" label where (describe region))
            ~over unmarked)

(* One expression per source, so a miss cannot be hidden by a second match. *)
let spellings =
  [
    "invalid_arg \"x\"";
    "Stdlib.invalid_arg \"x\"";
    "Base.Printf.invalid_argf \"%d\" 1 ()";
    "failwith \"x\"";
    "Printf.ksprintf failwith \"%d\" 1";
    "Base__Printf.failwithf \"%d\" 1 ()";
    "let failwiths = Base.Error.raise in failwiths cause";
    "Base.Error.raise_s (Base.Sexp.Atom \"x\")";
    "Schedule_outcome.raise_cause cause";
    "raise (Invalid_argument \"x\")";
    "raise (Stdlib.Failure \"x\")";
  ]

let controls region =
  let required = roots region in
  let fixture names ~body =
    "let refuse x = Error x\n"
    ^ String.concat ~sep:"\n"
        (List.map names ~f:(fun name -> Printf.sprintf "let %s cause = %s" name (body name)))
  in
  let names = match region with Through _ -> "op" :: required | Named _ | Whole _ -> required in
  let clean _ = "Ok ()" in
  scan ("control: raise-free " ^ describe region) region (fixture names ~body:clean);
  List.iter names ~f:(fun target ->
      p_all
        (Printf.sprintf "control: %s detects every spelling in %s" (describe region) target)
        spellings
        ~f:(fun expr ->
          let body name = if String.equal target name then expr else clean name in
          match classify region (fixture names ~body) with
          | Ok (_, [ _ ]) -> true
          | _ ->
              eprintf "expected one unmarked site in %s for %s\n" target expr;
              false));
  List.iter required ~f:(fun missing ->
      let remaining = List.filter names ~f:(fun name -> not (String.equal name missing)) in
      pf "control: missing %s is refused" missing
        (Result.is_error (classify region (fixture remaining ~body:clean))))

let marker_cases =
  [
    ("a marked site", "(* invariant: unreachable. *)\nlet f () = invalid_arg \"x\"", 0);
    ( "two sites under one marker",
      "(* invariant: one of them. *)\nlet f () = invalid_arg \"x\"\nlet g () = failwith \"y\"",
      1 );
    ( "a marker beyond the window",
      "(* invariant: too far. *)\n\n\n\n\n\nlet f () = invalid_arg \"x\"",
      1 );
    ("a comment naming invalid_arg", "(* invalid_arg \"x\" *)\nlet f () = ()", 0);
  ]

let () =
  controls transforms;
  controls fission;
  controls sketches;
  let late_raise =
    {|let plan_nest () = ()
                     let zero_expansion () = invalid_arg "x"|}
  in
  claim "the preset scan reaches beyond plan_nest"
    (match classify presets late_raise with
    | Ok (_, [ { what = "invalid_arg"; _ } ]) -> true
    | _ -> false);
  claim "the preset scan requires plan_nest"
    (Result.is_error (classify presets "let zero_expansion () = ()"));
  p "control: refuse must precede the entry point"
    (Result.is_error (classify sketches "let sketch_schedule x = x\nlet refuse x = Error x"));
  p "control: empty source is refused" (Result.is_error (classify transforms ""));
  List.iter marker_cases ~f:(fun (label, prefix, expected) ->
      let content = prefix ^ "\nlet refuse x = Error x\nlet sketch_schedule x = x\n" in
      pf "control: %s leaves %d unmarked site(s)" label expected
        (match classify sketches content with
        | Ok (_, sites) -> List.length sites = expected
        | Error _ -> false));
  scan "control: raising wrappers outside the region" transforms
    {|let refuse x = Error x
      let apply_classified x = x
      let or_raise_transform cause = Schedule_outcome.raise_cause cause|};
  scan "control: only named fission bindings" fission
    ("let unrelated () = invalid_arg \"x\"\n"
    ^ String.concat ~sep:"\n" (List.map (roots fission) ~f:(fun name -> "let " ^ name ^ " x = x")));
  let scan_file file region =
    scan ~file (Stdlib.Filename.basename file) region (In_channel.read_all file)
  in
  match Array.to_list Stdlib.Sys.argv with
  | [ _; ops; preset_file; schedule; builders ] ->
      scan_file ops transforms;
      scan_file preset_file presets;
      scan_file schedule fission;
      scan_file builders sketches
  | _ ->
      fail
        "usage: schedule_refusal_scan schedule_transforms.ml schedule_presets.ml schedule.ml \
         sketch_families.ml"
