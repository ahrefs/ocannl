(** The resolution half of [test/operations/config_dep_completeness] (gh-ocannl-603): given the dune
    files of a tree and where its [ocannl_config] files are, which configuration each test-running
    site's process will read, whether the site's dependencies name THAT one, whether a change of the
    ambient environment reaches the run, and which exemptions were spent.

    The scanner half, {!Dune_stanza_scan}, is pinned by [test/operations/dune_scan_cases] on text
    built to break it. This half used to live inside the check's [let () =] main, where its only
    test was a golden over the live repository -- which can say "today's tree is consistent" and
    never "a tree where X is wrong gets rejected". Twenty-odd review rounds of resolution fixes (a
    sibling directory's config, a cross-directory [copy_files], exemption-after-availability
    ordering, the root normalization and the root exclusion) were each validated by planting files
    by hand and reverting them, and none left a test behind. Here the resolution reads nothing from
    the filesystem: it takes the tree as data and returns its verdicts as data, so
    [test/operations/config_dep_resolution_cases] can hand it synthetic trees with known answers.

    What it returns is typed rather than worded: the check's main turns each verdict into its
    refusal, keeping every diagnostic a literal in the scanner source, where the refusal-control
    catalogue ([Refusal_control_manifest]) finds and holds it.

    Test exemptions (gh-ocannl-3128) cover declared [libraries] in the supplied dune stanzas. Follow
    literal names, [re_export] and every positive [select] alternative. Refuse unreadable edges and
    unresolved names under [arrayjit.] or [neural_nets_lib.]. Other unknown names are external
    leaves. This does not model rule exemptions, PPX runtime libraries, copied sources or what a
    process reads from files. *)

open Base
module Scan = Dune_stanza_scan

(** Where the ambient record and the configuration carrying it are produced (gh-ocannl-1149). *)
let ambient_home = "test/config"

let ambient_subdir = "ambient"

let ambient_config_source =
  String.concat ~sep:"/" [ ambient_home; ambient_subdir; Scan.config_file ]

let ambient_record_source = ambient_home ^ "/" ^ Scan.ambient_file

(** gh-ocannl-1038: the host half of the ambient record -- what the backends' own probes found,
    written under [(universe)] by [tools/host_caps.exe] and read by the rule producing
    [ocannl_ambient]. *)
let host_record_file = "ocannl_host_capabilities"

(** What [test/config/dune] produces of the ambient record. *)
type producer =
  | Producer_ok
  | Environment_unrecorded
      (** no rule targeting [ocannl_ambient] under [(universe)], or none in [(subdir ambient …)]
          appending it to the shared configuration (gh-ocannl-1149) *)
  | Host_unrecorded
      (** the environment is recorded but not the host: no [(universe)] rule targeting
          {!host_record_file}, or the record's producer does not read it IN ITS ACTION
          (gh-ocannl-1038) *)

(** The repository root in one spelling: [""], where [Filename.dirname] says ["."]. *)
let root_normalized directory = match directory with "." -> "" | directory -> directory

(** [path], written relative to the repository-relative directory [dir], made repository-relative.
    [dir] is split into its components first: handed over whole, as one component, a [..] in [path]
    would pop all of [test/a] rather than [a] alone, so a [(chdir ../b ...)] in [test/a] would run
    in a top-level [b]. That held wherever the dune file sits one level deep, which is where the
    sibling [chdir] fixes were validated by hand, and no deeper (gh-ocannl-603). *)
let under dir path = Scan.repo_relative (Scan.split_path dir) path

(** The directories a process running in [directory] searches for its configuration, nearest first:
    [directory] and every ancestor BELOW the repository root, as [Utils.config_file_args] walks
    them.

    The root itself is not one of those stops, even though the executable's own search does end
    there. A root [ocannl_config] is gitignored personal dev settings, so letting one satisfy a site
    would make the check pass on the developer's machine and fail in CI, for the very directory
    whose missing [(copy_files ../config/ocannl_config)] it exists to catch
    (lukstafi/ocannl-staging#346). Only a config a checked-in stanza puts in reach counts. *)
let search_path directory =
  let rec ancestors directory =
    if String.is_empty directory then []
    else
      (* A root is its own dirname ("/", or "C:/" on Windows, where a fixture's absolute site
         reaches it): the walk ends there instead of recursing on it forever. *)
      directory
      ::
      (match Stdlib.Filename.dirname directory with
      | "." -> []
      | parent when String.equal parent directory -> []
      | parent -> ancestors parent)
  in
  ancestors (root_normalized directory)

(** The first directory on [directory]'s {!search_path} that [has_config]: both the file that must
    exist and the one the dependency must name, whether the process runs in a descendant of the
    stanza's directory, a sibling, or the stanza's own (Codex P2, rounds 9 to 11 of PR #343). *)
let nearest_config ~has_config directory = List.find (search_path directory) ~f:has_config

(** Whether one of [declared] -- dependency paths as the stanza in [stanza_dir] writes them -- names
    the config in [nearest]: the one the process will actually read, not merely some ancestor's
    (Codex P2, round 10 of PR #343). Paths are resolved from the stanza's directory before
    comparing. *)
let declares_nearest ~stanza_dir ~nearest declared =
  List.exists declared ~f:(fun path ->
      String.equal
        (Stdlib.Filename.dirname (under stanza_dir path))
        (if String.is_empty nearest then "." else nearest))

type verdict =
  | Counted  (** declares the config its process reads, and the ambient environment reaches it *)
  | Exempt  (** accepted exemption. For a test, no declared library path reaches the reader *)
  | Links_config of string list
      (** chain from the test member to the reader, with library names as declared *)
  | Unreadable_libraries of string list
      (** chain from the test member ending in the unreadable form or unresolved library name *)
  | Missing_config_owner
      (** a test spent an exemption but no library publishes the configuration reader's name *)
  | No_config_in_reach  (** no directory on its search path has a config to depend on *)
  | Unestablished_directory
      (** a shell action, not exempt: which config the process finds cannot be established *)
  | Ambient_unreached of string
      (** declares the config in this directory (["."] for the root), which carries no record of the
          ambient environment, and depends on neither that record nor [(universe)] *)
  | Unreadable_undeclared  (** runs a command the scan cannot read, and declares no config *)
  | Unclassified_undeclared  (** has an action head the scan cannot place, and declares no config *)
  | Undeclared  (** declares no config, or not the one its process reads *)

type site_report = {
  site : Scan.site;
  member_name : string;
      (** the structured member name for a {!Scan.Test} site (from {!Scan.site.test_names}), or
          {!Scan.site.name} for every other site kind; keeps {!site} identical to what {!Scan.sites}
          returned for callers matching [site] against [marked_sites] *)
  key : string;
      (** ["<directory>:<member_name>"], what an exemption is keyed by: the execution directory for
          rules and the declaring stanza directory for [(test)]/[(tests)] members *)
  directory : string;  (** the directory the process runs in, repository-relative *)
  nearest : string option;  (** {!nearest_config} of [directory] *)
  needs_isolating_sandbox : bool;
      (** what it runs is past the scan's reach, and it runs outside a sandbox that copies
          (gh-ocannl-1359) -- whether or not it is exempt from the config dep *)
  verdict : verdict;
}

(** Where the raw-text reader ({!Scan.raw_stanzas}) saw more than the sexp walk placed: the walk is
    reading the file with a hole in it. *)
type floor_hole =
  | Test_hole of { cwd : string; in_text : int; in_walk : int }
  | Inline_hole of { dir : string; in_text : int; in_walk : int }
  | Unnameable_hole of { dir : string; in_text : int; in_walk : int }
  | Run_hole of { cwd : string; exe : string; in_text : int; in_walk : int }

type file_report = {
  dune_file : string;
  unclassified_heads : string list;
  path_rewriting : string list;
  sites : site_report list;
  floor_holes : floor_hole list;
  floor_applies : bool;  (** whether the raw text showed anything for the floors to hold *)
  test_floor : int;
  inline_floor : int;
  run_floor : int;
}

type report = {
  ambient_producer : producer;
      (** whether [test/config/dune] still produces the ambient record, the host's half of it, and
          the configuration carrying it *)
  ambient_config_dirs : string list;  (** where a copy of {!ambient_config_source} lands *)
  ambient_record_dirs : string list;
      (** where {!ambient_record_source} is in reach, [ambient_home] included *)
  files : file_report list;
  stale_exemptions : string list;  (** rule exemption keys no rule site spent *)
  stale_test_exemptions : string list;  (** test exemption keys no [(test)]/[(tests)] site spent *)
}

let string_set = Set.of_list (module String)

(** The ambient producer (gh-ocannl-1149): [test/config/dune] records the ambient [OCANNL_*]
    environment in [ocannl_ambient], under [(universe)], and appends that record to the shared
    configuration as [test/config/ambient/ocannl_config]. The whole guarantee rests on both rules,
    so they are checked rather than trusted -- and, since gh-ocannl-1038, the host record too. *)
let ambient_producer dune_files =
  let producer =
    List.find dune_files ~f:(fun (path, _) -> String.equal path (ambient_home ^ "/dune"))
  in
  let rules =
    match producer with
    | None -> []
    | Some (_, content) ->
        Scan.walk "" (Scan.stanzas content) ~f:(fun subdir stanza ->
            match Scan.head stanza with Some "rule" -> [ (subdir, stanza) ] | _ -> [])
  in
  let target_of stanza =
    match Scan.field stanza "target" with Some [ Sexp.Atom target ] -> Some target | _ -> None
  in
  let produces ~subdir ~target ~deps_ok =
    List.exists rules ~f:(fun (at, stanza) ->
        String.equal at subdir
        && Option.equal String.equal (target_of stanza) (Some target)
        && deps_ok (Scan.field stanza "deps"))
  in
  let environment_ok =
    produces ~subdir:"" ~target:Scan.ambient_file ~deps_ok:Scan.depends_on_universe
    && produces ~subdir:ambient_subdir ~target:Scan.config_file ~deps_ok:(fun deps ->
        List.mem
          (Scan.declared_config_paths ~name:Scan.ambient_file deps)
          ("../" ^ Scan.ambient_file) ~equal:String.equal)
  in
  (* The host half: its own [(universe)] rule, and the record's producer naming it IN ITS ACTION. A
     dependency alone is not enough: it reruns the producer when the host moves, but an action that
     never reads the host record writes the same bytes, and dune's early cutoff then serves every
     test's cached verdict. Asked only of a producer whose environment half passed, so a tree
     lacking both reports the environment's refusal alone. *)
  let rec mentions sexp =
    match sexp with
    | Sexp.Atom atom -> String.is_substring atom ~substring:host_record_file
    | Sexp.List items -> List.exists items ~f:mentions
  in
  let host_ok () =
    produces ~subdir:"" ~target:host_record_file ~deps_ok:Scan.depends_on_universe
    && List.exists rules ~f:(fun (at, stanza) ->
        String.is_empty at
        && Option.equal String.equal (target_of stanza) (Some Scan.ambient_file)
        && Option.exists (Scan.field stanza "action") ~f:(List.exists ~f:mentions))
  in
  if not environment_ok then Environment_unrecorded
  else if not (host_ok ()) then Host_unrecorded
  else Producer_ok

let tally_of keys =
  List.fold keys
    ~init:(Map.empty (module String))
    ~f:(fun counts key -> Map.update counts key ~f:(fun n -> 1 + Option.value n ~default:0))

let config_owner = "arrayjit.utils"

(* Resolve each name to ALL declaring stanzas. The public name identifies the owner even when a
   dependency uses its local name. An absent owner must never certify a clean closure. *)
let library_index files =
  List.concat_map files ~f:(fun (_, _, stanzas) ->
      Scan.walk "" stanzas ~f:(fun _ stanza ->
          match Scan.head stanza with
          | Some "library" ->
              List.map
                (Scan.names_of stanza @ Scan.public_names stanza)
                ~f:(fun name -> (name, stanza))
          | _ -> []))
  |> Map.of_alist_multi (module String)

let test_exemption libraries member_name stanza =
  let is_owner stanza = List.mem (Scan.public_names stanza) config_owner ~equal:String.equal in
  if not (List.exists (Map.find_multi libraries config_owner) ~f:is_owner) then Missing_config_owner
  else
    With_return.with_return (fun { return } ->
        let seen = Hash_set.create (module String) in
        let rec visit path stanza =
          if is_owner stanza then return (Links_config (List.rev path));
          let unreadable form =
            return (Unreadable_libraries (List.rev (Sexp.to_string_hum form :: path)))
          in
          Scan.library_dependencies ~unreadable stanza
          |> List.iter ~f:(fun name ->
              if not (Hash_set.mem seen name) then (
                Hash_set.add seen name;
                let targets = Map.find_multi libraries name in
                if
                  List.is_empty targets
                  && (String.is_prefix name ~prefix:"arrayjit."
                     || String.is_prefix name ~prefix:"neural_nets_lib.")
                then unreadable (Sexp.Atom name);
                List.iter targets ~f:(visit (name :: path))))
        in
        visit [ member_name ] stanza;
        Exempt)

(** [analyze ?test_exemption_keys ~exemption_keys ~config_files dune_files]: [dune_files] are
    [(path, content)] pairs and [config_files] paths, all repository-relative; [exemption_keys] are
    the rule {!site_report.key}s a rule site may spend instead of declaring the config, and
    [test_exemption_keys] are the declaring-directory {!site_report.key}s a [(test)]/[(tests)]
    member may spend. Keeping the two sets disjoint prevents a rule running [%{bin:<name>}] or a
    same-named test [chdir]'d from another directory from inheriting a test exemption. *)
let analyze ?(test_exemption_keys = []) ~exemption_keys ~config_files dune_files =
  let dune_files =
    List.dedup_and_sort dune_files ~compare:(fun (a, _) (b, _) -> String.compare a b)
  in
  (* Where an `ocannl_config` resolves: a file present next to the dune file -- checked in, or one a
     `(copy_files ...)` put there, since the glob that supplies these paths matches dune's targets
     as well as its sources -- or one a stanza copies there, read from the stanzas so that a
     directory whose config has simply never been built still counts. Gathered over every dune file
     before anything is checked: a stanza in one directory may run something in another, whose
     config a THIRD file materializes (Codex P2, round 14 of PR #343). *)
  let config_dirs =
    List.map config_files ~f:(fun path -> root_normalized (Stdlib.Filename.dirname path))
    |> string_set
  in
  let copied_config_dirs =
    List.concat_map dune_files ~f:(fun (dune_file, content) ->
        let dir = Stdlib.Filename.dirname dune_file in
        Scan.config_copy_dirs content |> List.map ~f:(fun subdir -> under dir subdir))
    |> string_set
  in
  let has_config directory =
    Set.mem config_dirs directory || Set.mem copied_config_dirs directory
  in
  let copies name =
    List.concat_map dune_files ~f:(fun (dune_file, content) ->
        let dir = Stdlib.Filename.dirname dune_file in
        Scan.copy_sources content ~name
        |> List.map ~f:(fun (subdir, source) ->
            let into = under dir subdir in
            (into, under into source)))
  in
  let copied_from name source =
    List.filter_map (copies name) ~f:(fun (into, from) ->
        Option.some_if (String.equal from source) into)
    |> string_set
  in
  (* A copy of the ambient configuration changes whenever the environment does, so a rule depending
     on it reruns; a configuration checked in beside its tests carries no record, and a rule reading
     one depends on `ocannl_ambient` itself. *)
  let ambient_config_dirs = copied_from Scan.config_file ambient_config_source in
  let ambient_record_dirs =
    Set.add (copied_from Scan.ambient_file ambient_record_source) ambient_home
  in
  let exemptions = string_set exemption_keys in
  let test_exemptions = string_set test_exemption_keys in
  let spent = ref (Set.empty (module String)) in
  let spent_tests = ref (Set.empty (module String)) in
  let parsed =
    List.map dune_files ~f:(fun (path, content) -> (path, content, Scan.stanzas content))
  in
  let libraries = lazy (library_index parsed) in
  let files =
    List.map parsed ~f:(fun (dune_file, content, stanzas) ->
        let dir = Stdlib.Filename.dirname dune_file in
        (* Both displacements matter and they compose: a `(subdir …)` stanza applies elsewhere, and
           a `chdir` action runs elsewhere again. The config an executable finds is the one in the
           directory the PROCESS runs in. *)
        let stanza_dir site = under dir site.Scan.subdir in
        let effective site = Scan.in_subdir site.Scan.subdir site.Scan.cwd in
        let sites_with_stanzas =
          Scan.walk "" stanzas ~f:(fun subdir stanza ->
              List.map (Scan.sites_of_stanza subdir stanza) ~f:(fun site -> (site, stanza)))
        in
        let scanned_sites = List.map sites_with_stanzas ~f:fst in
        let sites =
          List.concat_map sites_with_stanzas ~f:(fun (site, stanza) ->
              let directory = under dir (effective site) in
              let kind = site.Scan.kind in
              let nearest = nearest_config ~has_config directory in
              let declares_config =
                Option.exists nearest ~f:(fun nearest ->
                    declares_nearest ~stanza_dir:(stanza_dir site) ~nearest
                      site.Scan.declared_config_paths)
              in
              (* Whether a change of the environment reaches this run (gh-ocannl-1149): through the
                 configuration it depends on, when that is a copy carrying the ambient record;
                 through the record itself, depended on beside a configuration checked in; or
                 through `(universe)`, which reruns the rule on every invocation anyway. *)
              let ambient_covered =
                site.Scan.depends_on_universe
                || Option.exists nearest ~f:(Set.mem ambient_config_dirs)
                || List.exists site.Scan.declared_ambient_paths ~f:(fun declared ->
                    Set.mem ambient_record_dirs
                      (Stdlib.Filename.dirname (under (stanza_dir site) declared)))
              in
              (* Plural `(tests (names a b))` stanzas share one `(deps ...)` field, but each member
                 executable is checked independently against `test_exemption_keys` using the
                 structured `test_names` from `Dune_stanza_scan.names_of`, never the joined display
                 name (gh-ocannl-3030). *)
              let members =
                match kind with
                | Scan.Test -> (
                    match site.Scan.test_names with [] -> [ site.Scan.name ] | names -> names)
                | Scan.Unreadable_directory | Scan.Runs_executable | Scan.Inline_tests
                | Scan.Unreadable_command | Scan.Unclassified_action ->
                    [ site.Scan.name ]
              in
              List.map members ~f:(fun member_name ->
                  (* Rules are keyed by execution directory; `(test)`/`(tests)` members are keyed by
                     declaring directory so a same-named test `chdir`'d from another directory
                     cannot inherit an exemption (gh-ocannl-3030). *)
                  let key =
                    match kind with
                    | Scan.Test -> stanza_dir site ^ ":" ^ member_name
                    | Scan.Unreadable_directory | Scan.Runs_executable | Scan.Inline_tests
                    | Scan.Unreadable_command | Scan.Unclassified_action ->
                        directory ^ ":" ^ member_name
                  in
                  (* An exemption is spent only where the dep is actually absent, so declaring it
                     anyway makes the entry stale and the list gets pruned rather than growing
                     quietly. A shell action needs one even where the dep is declared, since the dep
                     cannot be shown to be the right one. The closed list of exemptible kinds is
                     [Unreadable_directory] and [Runs_executable] (from [exemption_keys]), and
                     [Test] (from [test_exemption_keys]); [Inline_tests], [Unreadable_command], and
                     [Unclassified_action] stay refused (gh-ocannl-3030). *)
                  let exempt =
                    match kind with
                    | Scan.Unreadable_directory ->
                        let hit = Set.mem exemptions key in
                        if hit then spent := Set.add !spent key;
                        hit
                    | Scan.Runs_executable ->
                        let hit = (not declares_config) && Set.mem exemptions key in
                        if hit then spent := Set.add !spent key;
                        hit
                    | Scan.Test ->
                        let hit = (not declares_config) && Set.mem test_exemptions key in
                        if hit then spent_tests := Set.add !spent_tests key;
                        hit
                    | Scan.Inline_tests | Scan.Unreadable_command | Scan.Unclassified_action ->
                        false
                  in
                  (* What the check requires is the dependency; an extra one harms nothing. So a
                     stanza the scan cannot read through matters only where the dependency is
                     ABSENT. Except when what is unknown is WHERE it runs: no dependency can be
                     shown to build the config that process will find, so declaring one settles
                     nothing (Codex P2, round 8). An exempt site needs no config where it runs --
                     that is what the exemption says -- so availability is checked after it, not
                     over every site (Codex P2, round 11). *)
                  let verdict =
                    match (declares_config, exempt, kind) with
                    | _, true, Scan.Test -> test_exemption (Lazy.force libraries) member_name stanza
                    | _, true, _ -> Exempt
                    | _, false, _ when Option.is_none nearest -> No_config_in_reach
                    | _, false, Scan.Unreadable_directory -> Unestablished_directory
                    | true, _, _ when not ambient_covered ->
                        Ambient_unreached
                          (Option.value_map nearest ~default:"." ~f:(fun d ->
                               if String.is_empty d then "." else d))
                    | true, _, _ -> Counted
                    | false, false, Scan.Unreadable_command -> Unreadable_undeclared
                    | false, false, Scan.Unclassified_action -> Unclassified_undeclared
                    | false, false, _ -> Undeclared
                  in
                  {
                    site;
                    member_name;
                    key;
                    directory;
                    nearest;
                    needs_isolating_sandbox =
                      (match kind with
                      | Scan.Unreadable_directory -> not site.Scan.isolating_sandbox
                      | _ -> false);
                    verdict;
                  }))
        in
        (* The floor the raw text puts under the sexp walk: a second reader sharing none of the
           walk's machinery. Evaluated against [scanned_sites] (one [Scan.Test] site per stanza per
           working directory, before per-member exemption expansion) so a plural `(tests)` stanza
           contributes no slack against `raw_test_cwds`. Sites count including exempt ones -- an
           exemption is about the config dependency, not about whether the stanza was seen. Tests
           and inline-test libraries compare per working directory (a test action can run `%{test}`
           under several `chdir`s, each its own site), PATH-rewritten bare commands per directory on
           the site's own identity, and rules as a MULTISET over (working directory, executable),
           the pair the walk makes one site of -- coarser fails to detect, finer fails a correct
           scan (Codex P2, rounds 1 to 10 of PR #343). *)
        let raw = Scan.raw_stanzas content in
        let placed ~f = List.filter_map scanned_sites ~f |> tally_of in
        let holes floor ~placed ~hole =
          Map.to_alist (tally_of floor)
          |> List.filter_map ~f:(fun (key, in_text) ->
              let in_walk = Option.value (Map.find placed key) ~default:0 in
              Option.some_if (in_walk < in_text) (hole key ~in_text ~in_walk))
        in
        let test_floor = List.concat_map raw ~f:(fun r -> r.Scan.raw_test_cwds) in
        let inline_floor =
          List.filter_map raw ~f:(fun r ->
              Option.some_if
                (String.equal r.Scan.raw_head "library" && r.Scan.raw_inline_tests)
                r.Scan.raw_subdir)
        in
        let unnameable_floor = List.concat_map raw ~f:(fun r -> r.Scan.raw_unnameable) in
        let run_key (cwd, exe) = cwd ^ "\000" ^ exe in
        let run_floor = List.concat_map raw ~f:(fun r -> r.Scan.raw_runs) in
        let floor_holes =
          holes test_floor
            ~placed:
              (placed ~f:(fun site ->
                   match site.Scan.kind with Scan.Test -> Some (effective site) | _ -> None))
            ~hole:(fun cwd ~in_text ~in_walk -> Test_hole { cwd; in_text; in_walk })
          @ holes inline_floor
              ~placed:
                (placed ~f:(fun site ->
                     match site.Scan.kind with
                     | Scan.Inline_tests -> Some (effective site)
                     | _ -> None))
              ~hole:(fun dir ~in_text ~in_walk -> Inline_hole { dir; in_text; in_walk })
          @ holes unnameable_floor
              ~placed:
                (placed ~f:(fun site -> Option.some_if site.Scan.path_rewritten (effective site)))
              ~hole:(fun dir ~in_text ~in_walk -> Unnameable_hole { dir; in_text; in_walk })
          @ holes (List.map run_floor ~f:run_key)
              ~placed:
                (List.concat_map scanned_sites ~f:(fun site ->
                     List.map site.Scan.executables ~f:(fun exe -> run_key (effective site, exe)))
                |> tally_of)
              ~hole:(fun key ~in_text ~in_walk ->
                let cwd, exe = String.lsplit2_exn key ~on:'\000' in
                Run_hole { cwd; exe; in_text; in_walk })
        in
        {
          dune_file;
          unclassified_heads = Scan.unclassified_heads content;
          path_rewriting = Scan.path_rewriting_stanzas content;
          sites;
          floor_holes;
          floor_applies =
            not
              (List.is_empty test_floor && List.is_empty inline_floor && List.is_empty run_floor
             && List.is_empty unnameable_floor);
          test_floor = List.length test_floor;
          inline_floor = List.length inline_floor;
          run_floor = List.length run_floor;
        })
  in
  {
    ambient_producer = ambient_producer dune_files;
    ambient_config_dirs = Set.to_list ambient_config_dirs;
    ambient_record_dirs = Set.to_list ambient_record_dirs;
    files;
    stale_exemptions = Set.to_list (Set.diff exemptions !spent);
    stale_test_exemptions = Set.to_list (Set.diff test_exemptions !spent_tests);
  }
