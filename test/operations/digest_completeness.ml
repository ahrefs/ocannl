(* gh-ocannl-572: every codegen-affecting knob is in the cache identity, or explicitly exempted.

   The search reach uses Config_key_scan's OCaml syntax walk over library .ml files. It follows
   named bindings, qualified paths and supported includes. Name resolution through open is outside
   the walk's boundary. The seeding and transform claims use the same walk as the classification
   checks.

   gh-ocannl-568 found the schedule disk cache keying on the canonical digest and the backend name
   while the numerics policy — consulted at codegen, invisible to the lowered code — was absent, so
   a default-flags run replayed a tf32-tuned winner at 5.9x slower than not tuning at all. That is
   one instance of a general hazard: any knob that changes emitted code, schedule semantics or
   placement decisions and does NOT reach the identity a cache keys on produces silent cross-regime
   replay. A key is registered only into a class ([Utils.config_key_registry]: a group's constructor
   is its class, and a [Keyed] group names a component that exists), so adding a knob forces the
   question; this test holds what the types do not, the way [test_config_consistency] does for
   documentation and registration:

   - every component of [Schedule_cache.key_components] other than the digest and the device is
   claimed by at least one key, so a component cannot quietly become vestigial, - and no key READ AT
   CODEGEN is classified as code-borne: those reads happen after the lowered code the digest names,
   so they cannot reach it — which is exactly how gh-ocannl-568 happened. Which modules read at
   codegen is a hand-written list, so every library module that reads a key is on it or on
   [Codegen_stage_modules.other_readers], and a new reader fails until it is placed (check 5,
   gh-ocannl-3181; the boundary is in that module's header).

   The exemptions (search-shaping, placement-shaping, untimed-model and execution-neutral) are
   deliberately not machine-checkable: they are the reviewable text the issue asks for, printed
   below so that a diff shows when one changes. One edge of them is (gh-ocannl-1331): the
   search-shaping class keys [Autotune.tune]'s cached trajectory, so each of its keys must be read
   within [tune]'s static reach, and each key of the two classes that left that identity because no
   [tune] call reads them (placement-shaping, untimed-model) must not be -- check 4.

   Whether a classification is TRUE of the cache key -- a [Keyed] key moves its own component, no
   other key is read while the key is computed -- is [cache_key_agreement]'s sweep (gh-ocannl-596),
   which needs a backend this scan does not link. *)

open Base
open Stdio

(* Failures go through [Verdict]: reported on both channels, and the run exits nonzero from its
   teardown. A golden-diff test that prints its failures and exits 0 can be `dune promote`d into
   passing, blessing the FAIL text as the expected output (Codex P2, round 10 of PR #343); since a
   nonzero exit means dune never writes the redirected stdout, the same lines go to stderr, where
   they survive to be read (gh-ocannl-601). *)
open Verdict.Claims

(* The dependency set arrives as a `@<path>` response file, because a list that grows with the
   repository does not belong on a Windows command line (gh-ocannl-1748); see
   [Test_scan.Scan_argv]. *)
let argv = Test_scan.Scan_argv.expand Stdlib.Sys.argv

module SC = Ir.Schedule_cache
module Config_key_scan = Test_scan.Config_key_scan

(* Shared with [cache_key_agreement] so the two checks stay held to one codegen-stage module set
   (gh-ocannl-2440). *)
let codegen_stage_modules = Test_scan.Codegen_stage_modules.modules

(* A lower bound on the keys the codegen-stage modules read: a floor, not a count, so that adding a
   key moves nothing (gh-ocannl-1046). There were 30 on 2026-09-25; leave it well below that. *)
let codegen_read_floor = 15

(* The directories whose key readers check 5 places, and a floor under how many it finds (64 on
   2026-12-29). The other scanned roots hold programs, which no cached schedule is keyed on. *)
let placed_roots = [ "arrayjit/lib"; "context"; "lib"; "tensor" ]
let placed_reader_floor = 40

(* gh-ocannl-1331: the search whose trajectory the [Search_shaping] class keys, as a path into the
   library [library_root] holds. Wrapper modules are owned centrally by
   [Config_key_scan.library_wrappers] (gh-ocannl-2833). Floors under the two key sets the check
   holds, as above: 30 and 16 keys on 2026-10-19. *)
let tune_entry = [ "Autotune"; "tune" ]
let library_roots = [ "context"; "arrayjit/lib" ]
let search_key_floor = 20
let unread_class_floor = 6

(* The keys of the two classes that DO lie within [tune]'s reach, each with why it stays out of the
   trajectory identity anyway. A judgment list, held to staying true below: an entry [tune] stops
   reaching is stale. *)
let reached_unread_exemptions =
  [
    ( "model_cache_capacity",
      "read by the seeded plan's auto gate, which tune seeds first; the plan it resolves to joins \
       the identity as its digest (gh-ocannl-1253)" );
    ( "model_cache_bandwidth",
      "read by the seeded plan's auto gate, which tune seeds first; the plan it resolves to joins \
       the identity as its digest (gh-ocannl-1253)" );
    ( "model_issue_rate",
      "read by the seeded plan's auto gate, which tune seeds first; the plan it resolves to joins \
       the identity as its digest, and the staffed start's gate tag carries the rate \
       (gh-ocannl-1442)" );
    ( "model_dram_bandwidth",
      "read by the seeded plan's auto gate, which tune seeds first; the plan it resolves to joins \
       the identity as its digest, and the staffed start's gate tag carries the rate \
       (gh-ocannl-1442)" );
    ( "model_mma_rate",
      "read by the seeded plan's auto gate, which tune seeds first; the plan it resolves to joins \
       the identity as its digest, and the staffed start's gate tag carries the rate \
       (gh-ocannl-1495)" );
    ( "model_device_gather_rate",
      "read by the seeded plan's auto gate, which tune seeds first; the plan it resolves to joins \
       the identity as its digest, and the staffed start's gate tag carries the rate \
       (gh-ocannl-1495)" );
    ( "model_multiprocessors",
      "read by the seeded plan's auto gate, which tune seeds first; the plan it resolves to joins \
       the identity as its digest, and the staffed start's gate tag carries the launch fill \
       (gh-ocannl-1479)" );
    ( "model_fill_threads",
      "read by the seeded plan's auto gate, which tune seeds first; the plan it resolves to joins \
       the identity as its digest, and the staffed start's gate tag carries the launch fill \
       (gh-ocannl-1479)" );
    ( "model_fill_chains",
      "read by the seeded plan's auto gate, which tune seeds first; the plan it resolves to joins \
       the identity as its digest, and the staffed start's gate tag carries the launch fill's ILP \
       cap (gh-ocannl-1639)" );
    ( "model_transaction_rate",
      "read by the seeded plan's auto gate, which tune seeds first; the plan it resolves to joins \
       the identity as its digest, and the staffed start's gate tag carries the rate \
       (gh-ocannl-1600)" );
    ( "model_workgroup_bytes_per_multiprocessor",
      "read by the seeded plan's auto gate, which tune seeds first; the plan it resolves to joins \
       the identity as its digest, and the staffed start's gate tag carries the capacity \
       (gh-ocannl-1600)" );
    ( "model_staged_copy_rate",
      "read by the seeded plan's auto gate, which tune seeds first; the plan it resolves to joins \
       the identity as its digest, and the staffed start's gate tag carries the rate \
       (gh-ocannl-2279)" );
    ( "model_staged_idle_rate",
      "read by model-ordered untuned seeding and the auto gate's delivery score; the plan tune \
       seeds joins the identity as its digest, and the staffed start's gate tag carries the rate \
       (gh-ocannl-2280, gh-ocannl-2516)" );
    ( "model_shared_load_rate",
      "read by model-ordered untuned seeding; the plan tune seeds joins the identity as its \
       digest, and the staffed start's gate tag carries the rate (gh-ocannl-2262, gh-ocannl-2516)"
    );
    ( "model_fill_lane_width",
      "read by model-ordered untuned seeding; the plan tune seeds joins the identity as its \
       digest, and the staffed start's gate tag carries the width (gh-ocannl-2262, gh-ocannl-2516)"
    );
    ( "model_barrier_rate",
      "read by model-ordered untuned seeding and the auto gate's delivery score; the plan tune \
       seeds joins the identity as its digest, and the staffed start's gate tag carries the rate \
       (gh-ocannl-2516)" );
  ]

let class_name : Utils.config_key_class -> string = function
  | Utils.Aggregate -> "aggregate"
  | Utils.Code_borne -> "code-borne (digest)"
  | Utils.Keyed component -> "keyed: " ^ Utils.key_component_name component
  | Utils.Search_shaping -> "search-shaping"
  | Utils.Placement_shaping -> "placement-shaping"
  | Utils.Untimed_model -> "untimed-model"
  | Utils.Execution_neutral -> "execution-neutral"

let () =
  if Array.length argv < 2 then (
    eprintf "Usage: %s <dependency...>\n" argv.(0);
    Stdlib.exit 1);
  (* The arguments are the rule's whole dependency set, globbed over the library directories rather
     than enumerated by hand (gh-ocannl-592). *)
  let source_files = Config_key_scan.sources_among (Array.to_list (Array.subo argv ~pos:1)) in
  if List.is_empty source_files then (
    eprintf "%s: no sources among the arguments -- the rule's globs match nothing\n" argv.(0);
    Stdlib.exit 1);
  let by_file = Config_key_scan.keys_by_file source_files in
  let listing keys = String.concat ~sep:", " (Set.to_list keys) in
  (* [codegen_stage_modules] selects by basename, so two scanned files sharing a name would make the
     selection ambiguous -- possible only since the globs replaced the enumerated list.
     [context/autotune.ml] is the thin [Context_driver] wrapper re-exporting
     [arrayjit/lib/autotune.ml] (gh-ocannl-2929); neither sits in [codegen_stage_modules]. *)
  let is_autotune_wrapper path = String.is_suffix path ~suffix:"context/autotune.ml" in
  let duplicate_basenames =
    Config_key_scan.duplicate_basenames (List.filter source_files ~f:(Fn.non is_autotune_wrapper))
  in
  if not (List.is_empty duplicate_basenames) then
    fail
      (Printf.sprintf
         "scanned files share a basename, which the codegen-stage list is keyed by -- rename one \
          or key the list by path: %s"
         (String.concat ~sep:", " duplicate_basenames));
  (* 2. Every component is claimed. That a claimed component exists is [Utils.Keyed]'s type; that
     each is claimed is not, since a variant does not force its constructors to be used. The lowered
     digest and concrete device/toolchain identity are facts, not config keys; every other component
     must be claimed by configuration. *)
  (* A component is claimed by a key, not by a group: a [Keyed] group left with no keys claims
     nothing. *)
  let claimed =
    List.filter_map Utils.config_key_classification ~f:(function
      | Utils.Keyed component, _, _ :: _ -> Some component
      | _ -> None)
  in
  let unclaimed =
    List.filter SC.key_components ~f:(fun c ->
        (not (List.mem [ Utils.Digest; Utils.Device ] c ~equal:Utils.equal_key_component))
        && not (List.mem claimed c ~equal:Utils.equal_key_component))
  in
  if not (List.is_empty unclaimed) then
    fail
      (Printf.sprintf
         "cache-key components no key is classified against: %s -- either a key belongs there or \
          the component is dead weight"
         (String.concat ~sep:", " (List.map unclaimed ~f:Utils.key_component_name)));
  (* 3. A key read at codegen cannot be code-borne. *)
  let codegen_read =
    List.filter_map by_file ~f:(fun (basename, keys) ->
        if List.mem codegen_stage_modules basename ~equal:String.equal then Some keys else None)
    |> Set.union_list (module String)
  in
  let miscl =
    Set.filter codegen_read ~f:(fun key ->
        match Utils.classify_config_key key with Some (Utils.Code_borne, _) -> true | _ -> false)
  in
  if not (Set.is_empty miscl) then
    fail
      (Printf.sprintf
         "keys read at codegen but classified code-borne: %s -- a codegen read happens after the \
          lowered code the canonical digest names, so it cannot reach the digest"
         (listing miscl));
  (* 4. gh-ocannl-1331: the search-shaping keys are read within [Autotune.tune]'s reach, and the
     classes that left its trajectory identity are not. [Config_key_scan.library_reach] follows
     literal reads through top-level definitions, including bare calls through [include] but not
     [open]. The converse claim checks that the reach discriminates: [tune] reaches
     [Autotune_seeded] for the seeded plan but never names the definitions reading
     [model_default_schedule] and [model_default_geometry_lattice]. The model keys the plan does
     read have their reasons in [reached_unread_exemptions]. *)
  let library_modules =
    List.concat_map library_roots ~f:(fun root ->
        List.filter_map source_files ~f:(fun path ->
            if String.equal (Test_scan.Scan_floors.directory_of path) root then
              Some
                ( String.capitalize
                    (Stdlib.Filename.remove_extension (Stdlib.Filename.basename path)),
                  path )
            else None))
  in
  (* A key-set comparison could pass through [seeded_menu], which also reads the sketch seed
     settings. Tag the definition itself to pin [enumerate_seeds]'s reach. *)
  let enumerate_seeds = "Search_state_parts.enumerate_seeds" in
  let binding_tags ~file name =
    if
      String.equal name "enumerate_seeds"
      && String.equal (Test_scan.Scan_floors.directory_of file) "arrayjit/lib"
      && String.equal (Stdlib.Filename.basename file) "autotune_search_state.ml"
    then [ enumerate_seeds ]
    else []
  in
  let { Config_key_scan.external_keys; settings_field_keys = _; unknown_wrappers } =
    Config_key_scan.library_reach ~binding_tags ~library_modules ()
  in
  let tune_reach = Set.of_list (module String) (external_keys tune_entry) in
  p "Autotune.tune reaches Search_state_parts.enumerate_seeds" (Set.mem tune_reach enumerate_seeds);
  let tune_reach = Set.remove tune_reach enumerate_seeds in
  eprintf "Autotune.tune reach (%d keys, not part of the golden): %s\n" (Set.length tune_reach)
    (listing tune_reach);
  let unknown_wrapper_paths = unknown_wrappers () in
  List.iter unknown_wrapper_paths ~f:(fun item ->
      eprintf "%s\n" (Config_key_scan.format_unknown_wrapper item));
  Verdict.p_empty
    "no path in Autotune.tune's reach goes through an unknown library wrapper or unresolved \
     wrapper submodule"
    ~over:library_modules unknown_wrapper_paths;
  let class_keys cls =
    List.concat_map Utils.config_key_classification ~f:(fun (c, _, keys) ->
        if Poly.equal c cls then keys else [])
  in
  let search_keys = class_keys Utils.Search_shaping in
  let exempt key = List.Assoc.mem reached_unread_exemptions key ~equal:String.equal in
  let unread_class_keys =
    List.filter
      (class_keys Utils.Placement_shaping @ class_keys Utils.Untimed_model)
      ~f:(Fn.non exempt)
  in
  (* A key it misses is named on stderr: classify it where its readers are (placement- or
     untimed-model-shaping), or read it where the search can. *)
  p_all ~min:search_key_floor "every search-shaping key is read within Autotune.tune's reach"
    search_keys ~f:(fun key ->
      let reached = Set.mem tune_reach key in
      if not reached then eprintf "%s is search-shaping but outside Autotune.tune's reach\n" key;
      reached);
  p_none ~min:unread_class_floor
    "no placement-shaping or untimed-model key outside the exemptions is read within \
     Autotune.tune's reach"
    unread_class_keys ~f:(fun key ->
      let reached = Set.mem tune_reach key in
      if reached then eprintf "%s is read within Autotune.tune's reach\n" key;
      reached);
  p_all ~min:1 "each exempted placement-shaping or untimed-model key is still within tune's reach"
    reached_unread_exemptions ~f:(fun (key, _) -> Set.mem tune_reach key);
  (* Seeding also reaches the presets, so [tune_reach] alone can miss a broken call from the
     candidate transform. Check that route independently. *)
  let transform_keys =
    Set.of_list (module String) (external_keys [ "Autotune_transform"; "candidate_transform" ])
  in
  p_all "candidate_transform reaches every key read by segment_preset"
    (external_keys [ "Autotune_replay"; "segment_preset" ])
    ~f:(fun key ->
      let reached = Set.mem transform_keys key in
      if not reached then eprintf "%s is outside candidate_transform's reach\n" key;
      reached);
  (* [include Ll_print] makes an unqualified [For_optimize.dump] type-check, but the source walk
     only follows the explicitly qualified calls across this boundary. *)
  let optimize_keys = Set.of_list (module String) (external_keys [ "Low_level"; "optimize" ]) in
  p_all "Low_level.optimize reaches every key read by the IR dump"
    (external_keys [ "Ll_print"; "For_optimize"; "dump" ])
    ~f:(fun key ->
      let reached = Set.mem optimize_keys key in
      if not reached then eprintf "%s is outside Low_level.optimize's reach\n" key;
      reached);
  (* Which directories the census came from is part of the golden, so that a glob which stops
     matching -- a renamed directory, a source layout change -- reads as a diff rather than as a
     quietly smaller census (gh-ocannl-592). By NAME: the file count was a tally of the repository,
     so every correct addition under these directories owed a promote round for it, and two branches
     adding a file to the same directory merged cleanly to a wrong total (gh-ocannl-701). What the
     count was for is kept by a floor per scan root, asserted below; the exact numbers go to stderr,
     which a `(test)` stanza's golden does not see. *)
  Config_key_scan.report_counts source_files;
  let floor_violations = Config_key_scan.floor_violations source_files in
  List.iter floor_violations ~f:fail;
  printf "Sources scanned: %s\n" (String.concat ~sep:", " (Config_key_scan.scan_roots source_files));
  (* The reviewable part: the classification itself, and which keys the scan found at codegen. The
     census counts both spellings of a read, [get_global_arg] call sites and [Utils.settings]
     fields, so a settings-borne key cannot slip past check 3 (Codex P2 on PR #337). *)
  printf "Cache-key components (Schedule_cache.key_components): %s\n"
    (String.concat ~sep:", " (List.map SC.key_components ~f:Utils.key_component_name));
  (* Which keys, not how many: the tags below are the census, and its size is a tally every PR
     adding a codegen-read key moved (gh-ocannl-1046). The count goes to stderr, and the floor under
     it is asserted with check 3 below. *)
  (* One module per line, so that two PRs each adding a module do not conflict on one line. Not
     indented: [benchmarks/cells.py] reads this golden and takes an indented line for a key of a
     classification group. *)
  printf "Keys read at codegen, tagged [read at codegen] below, in:\n";
  List.iter codegen_stage_modules ~f:(printf "%s\n");
  eprintf "Keys read at codegen: %d (not part of the golden).\n" (Set.length codegen_read);
  List.iter Utils.config_key_classification ~f:(fun (cls, why, keys) ->
      printf "\n%s -- %s\n" (class_name cls) why;
      List.iter (List.sort keys ~compare:String.compare) ~f:(fun key ->
          printf "  %s%s\n" key (if Set.mem codegen_read key then " [read at codegen]" else "")));
  printf "\n";
  Verdict.p_empty "every scanned root meets its source-count floor" ~over:source_files
    floor_violations;
  (* Check 3 as a claim with a floor under it, where this golden used to pin a count: a tally every
     PR adding a key moved, and two such PRs merged cleanly to a wrong total (gh-ocannl-1046). The
     number goes to stderr. The codegen census is the scanned population that can go blind, and
     check 3 holds over an empty one. *)
  p_none ~min:codegen_read_floor "no config key read at codegen is classified code-borne"
    (Set.to_list codegen_read) ~f:(Set.mem miscl);
  (* 5. gh-ocannl-3181: check 3 and [cache_key_agreement] see only the modules on the codegen-stage
     list, so a reader missing from it passes both unseen. *)
  let placed_readers =
    List.zip_exn source_files by_file
    |> List.filter_map ~f:(fun (path, ((_, keys) as reader)) ->
        Option.some_if
          (List.mem placed_roots (Config_key_scan.scan_root_of path) ~equal:String.equal
          && not (Set.is_empty keys))
          reader)
  in
  let placements = codegen_stage_modules @ Test_scan.Codegen_stage_modules.other_readers in
  let misplaced =
    List.filter placed_readers ~f:(fun (basename, keys) ->
        let lists = List.count placements ~f:(String.equal basename) in
        if lists <> 1 then
          eprintf
            "%s reads %s and is listed %d times: place it once in \
             test/support/codegen_stage_modules.ml, in [modules] if it renders, compiles or \
             dispatches lowered code or builds the cache identity, else in [other_readers]\n"
            basename (listing keys) lists;
        lists <> 1)
  in
  eprintf "Library modules reading a key: %d (not part of the golden).\n"
    (List.length placed_readers);
  p_empty ~min:placed_reader_floor
    "every library module that reads a config key is on exactly one of the codegen-stage and \
     other-readers lists"
    ~over:placed_readers misplaced;
  Test_scan.Refusal_control_manifest.print "digest_completeness.ml"
