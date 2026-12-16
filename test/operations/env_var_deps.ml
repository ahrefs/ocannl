(* gh-ocannl-628: the ambient variables a dune rule declares, against the ones a run reads.

   A dune rule is invalidated by an environment variable only if it says so -- or if it depends on a
   file that changes with it. Since gh-ocannl-1149 the second is how OCANNL's configuration
   variables reach a test: `test/config/dune` records every one the environment holds, under
   `(universe)`, into the `ocannl_config` every test directory copies (and the `ocannl_ambient` a
   directory with its own configuration lists), and `config_dep_completeness` asks that dependency
   of every rule running a program that reads configuration. What is left for a rule to declare is
   what the record leaves out, and that is what this file checks.

   {1 A declaration the record already carries}

   A rule declaring `(env_var OCANNL_<KEY>)` for a key the record carries restates it: the rule
   reruns when the variable changes either way. The declarations predate the record and were written
   by hand -- review found one missing key per round, which is what the record answered -- and the
   derivations that once asked for them (the keys a named schedule value reaches, the cc vector
   width, an ambient guard's keys, `Generated.init`'s `build_files_prefix`) were retired with them
   (gh-ocannl-1425). So a declaration of a name `Utils.env_var_in_ambient_record` is true of -- the
   predicate `ocannl_ambient_env` writes the record from, so the two cannot disagree -- is refused,
   which is also what catches the misspellings an older check here looked for: an `(env_var
   ocannl_backend)` names a variable the record carries too, and invalidates nothing more.

   {2 Suites a rejected spelling never reaches}

   No rule declares the REJECTED spellings, by design, so before the record nothing reran for one: a
   cached `@test/einsum/runtest` would serve its previous passes with `ocannl_backend=cuda` ambient
   and the fatal startup check never reached (gh-ocannl-652, Codex P1 round 2). The record now
   reruns every rule depending on it; the gate is what reaches the check from an alias whose rules
   do not, and it predates the record. Each test directory carries an `env_spelling_gate` whose
   `(universe)` dependency makes dune rerun it every invocation; this check is what keeps the set
   whole, since dune aliases are per directory and the next test directory would otherwise be added
   without one.

   Per ALIAS, not per directory (Codex P1 round 3). A `(test)` stanza is a runtest action and
   nothing else, so a directory whose gate is a test stanza is ungated for `@slow` -- a separately
   documented entry point that `dune build @slow` reaches without building one `(test)`. Asking the
   question per directory let a runtest gate vouch for the slow rules beside it, which is the shape
   of the hole it was written to prevent. And per EVERY alias a build can start from, not a fixed
   list of two: each slow rule sits on its own `slow-<name>` alias, so that one slow test can be
   rerun after a change without the ~30 minutes the whole `@slow` suite takes, and
   `ocannl_backend=cuda dune build @test/training/slow-cifar_conv` is the same entry point with the
   same hole. A gate "reaches" an alias when building the alias builds the gate: the gate's own
   alias, a rule whose `deps` name it (which runs the gate BEFORE the rule, so a rejected spelling
   fails before the slow run rather than beside it), a rule reading an output whose rule's `deps`
   name it (a per-test golden pair, gh-ocannl-1378), or an `(alias (name …) (deps …))` stanza
   aggregating any of these. That last shape is what keeps `dune build @slow` the whole suite, and
   the check here is also what keeps the aggregation whole: a `slow-<name>` rule the `slow` alias
   does not list is one `@slow` skips, silently.

   {2 Gates the build does not see}

   The other direction: a variable that IS read and is declared nowhere. ppx_minidebug's per-module
   tracing gates (`OCANNL_LOG_LEVEL_ROW` and eighteen siblings) are read while PREPROCESSING, so a
   library that does not declare them hands back the modules it built with the trace statements
   stripped -- `OCANNL_LOG_LEVEL_ROW=9 dune build` returning a silent binary, which reads as "the
   trace shows nothing" rather than as "the trace was never compiled in". Each gate is checked
   against the library whose modules read it.

   {1 The backend: declared, or named in place}

   `OCANNL_BACKEND` is the one configuration variable the record leaves out, so that switching
   backends between sweep legs does not rerun the stanzas pinned to one. A backend-sensitive test
   added with no `(env_var ...)` at all is invisible to a check phrased over the declarations that
   exist, and dune then serves the previous backend's output as a pass under `OCANNL_BACKEND=cuda
   dune build @…` -- the exact failure this file exists to prevent, arrived at from the other side
   (gh-ocannl-659, found on lukstafi/ocannl-staging#374 where `simd_lane_choice` was added with no
   declaration; it is genuinely backend-free, and nothing in the build would have said otherwise had
   it been a `Context.auto` test).

   So the rule below is an exclusive or, asked of every stanza that runs an executable: either it
   declares `(env_var OCANNL_BACKEND)`, or it carries a marker comment inside its parentheses naming
   the backend it is pinned to -- or `none` -- and why. Both absent is the hole; both present is
   contradictory intent, since a stanza that names its backend has nothing to invalidate on.

   The conditional rule is kept, deliberately. Declaring the variable universally would be simpler
   to check and would claim a sensitivity most of these stanzas do not have: `test_einsum_parser`
   calls a parser, `test_metal_pool_bindings` pins Metal's emission, and the seven `Context.auto`
   rules in this directory pin `--ocannl_backend=cc` on the command line, which outranks the
   environment. A declaration on those would be noise, and noise is what the next reader learns to
   skip. What the marker costs instead is a sentence of classification per stanza, written where the
   next author will copy it from.

   And the marker has to be true of the action (gh-ocannl-1518): every consumer of the markers reads
   a stanza's backends off its marker and never analyses what it runs, so a backend the action fixes
   -- a `setenv`, a command-line flag -- must be one the marker names. `Scan.backend_pins` reads the
   pins from a closed list of forms, refusing anything else in a pinning position as unread, and a
   directory-wide `env-vars` binding of the backend is refused outright.

   {1 Verdict population output in captured stderr}

   This check reads rule and test [action] fields and short [rule] actions in the scanned dune
   files, including [subdir] stanzas. It follows [with-stderr-to] and [with-outputs-to] to directly
   named [run] and [dynamic-run] commands using the shared executable resolver (including [%{test}]
   in a custom test action and bare workspace public names). A program is in scope when its literal
   Dune library dependencies, including re-exports and positive [select] alternatives, reach the
   Verdict library. This is a declaration check: shell and external launchers, computed paths and
   dependencies, unevaluated includes, and pipe-only stderr transfers are outside its corpus.

   Every covered run needs an enclosing literal empty [setenv] of the population variable or an
   [env_var] in the action's own [deps]. A shadowing binding or a clear on a sibling branch cannot
   protect a run. This applies to parsed stderr streams as well as goldens.

   {1 Hand-run manual aliases and real-stall isolation}

   Hand-run [manual-<name>] aliases and deliberate GPU-stall executables linking [gpu_recovery]
   (gh-ocannl-2895) stay outside [slow], [runtest], [train], plain [dune build], and every other
   aggregate or file-producing rule. This check reads all scanned dune files (including [subdir]
   stanzas): - [deps], [preprocessor_deps], [link_deps] and [inline_tests (deps ...)] fields,
   refusing any [(alias …)] or [(alias_rec …)] dependency whose basename starts with [manual-]; -
   every [(rule)] attached to a [manual-*] alias, requiring no explicit [target]/[targets] and every
   action form outside [(no-infer …)] to come from the closed target-free allowlist ([run],
   [dynamic-run], [diff], [diff?], [cmp], [echo], [progn], [setenv], [chdir], [ignore-stdout],
   [ignore-stderr], [ignore-outputs]); - library dependencies (direct, [re_export], positive
   [select] arms) reaching [gpu_recovery] transitively, refusing any [(test)], [(tests)] or
   inline-test [(library)] that links it; - every [(rule)], [(test)] and [(tests)] command site
   resolved across all scanned dune files by
   [Scan.classified_command_sites_with_pins_preserving_multiplicity] (normalized repo-relative
   [.exe] paths and declared workspace public names), requiring every runner of a
   [gpu_recovery]-linked executable to be a target-free [(rule)] attached exclusively to a single
   [manual-*] alias.

   Shell launchers ([bash]/[system]), computed paths and dependencies, and unevaluated [(include …)]
   files are outside this declaration check's corpus.

   {1 Routine logging coverage}

   The [routine-logging] family reads literal enabling arguments of Dune [run]/[dynamic-run] actions
   and literal action-local [setenv] bindings, the nearest [ocannl_config] of each located test run,
   and test programs' own parsed OCaml modules. In OCaml, under [Test_scan.Lexical_scope], it
   recognizes a closed allowlist of four enabling forms: - writes to
   [settings.debug_log_from_routines] other than literal [false]; - concatenation with unshadowed
   [^] of a literal flag prefix from [Utils.cmdline_var_prefixes "debug_log_from_routines"] with any
   value (the fresh-process notice probe); - resolved calls to [Ocannl.Train.CDSL.enable_all_debugs]
   (through qualified paths, module aliases, [open]/[include], local [struct] wrappers filtered by
   literal [sig ... end] without [include], local value aliases, partial applications, and
   unshadowed [|>]/[@@]) once a unit (positional) argument is supplied, when [~debug_logs:e] is not
   literal [false] or [?debug_logs:e] is not literal [None] or [Some false] — omitting [debug_logs],
   passing a statically disabled value, leaving a partial application uncalled, or calling a
   shadowed/unrelated same-named helper is not credited; - complete true routine-logging flag
   literals ([Utils.cmdline_arg_value] accepted by [Utils.canonical_config_value Flag = Some
   "true"]) reaching the argv slot of a fully applied resolved subprocess launcher
   ([Fresh_process.run] arity 1, argv at positional 0; [Unix.create_process] arity 5,
   [Unix.create_process_env] arity 6, [Unix.open_process_args{,_in,_out}] arity 2,
   [Unix.open_process_args_full] arity 3, [Unix.execv]/[Unix.execvp] arity 2,
   [Unix.execve]/[Unix.execvpe] arity 3, argv at positional 1; including local aliases, partial
   applications credited only once all required arguments are supplied, and single-file wrapper
   functions — including [::]/[Some] destructuring of parameter patterns and scrutinized parameters
   — whose parameter flows into a fully applied launcher's argv slot) directly or through lexical
   bindings, list/array/[Some] constructors, unshadowed
   [@]/[Stdlib.List.{append,concat,flatten,rev_append,cons,rev}]/
   [Base.List.{append,concat,rev_append,cons,filter_opt,rev}]/
   [Array.{of_list,append,concat,to_list}] (including partial applications), [let]/[let module]/
   [let open], sequence RHS, [if] branches, [match] case RHSs, and [try] bodies and handlers —
   display text, uncalled partial launcher applications, non-argv arguments, discarded sequence
   LHSs, branch conditions, [match] scrutinees, and false flags are not credited. Opening any
   modeled module ([Stdlib], [Base], [Unix], [List], [Array], [Fresh_process], [Ocannl],
   [Ocannl.Train], [Ocannl.Train.CDSL]) shadows earlier bindings for every value and submodule that
   module exports.

   This is a census of enabling inputs: it does not solve precedence, control flow or the companion
   log-level condition, interpret shell or computed Dune arguments, inspect shell-command launchers
   ([Sys.command]/[Unix.system]/[Unix.open_process{,_in,_out,_full}]), environment arrays,
   [Unix.putenv], higher-order iteration ([List.iter]/[List.map]), functor applications, first-class
   or recursive modules, opaque signature opens/includes, or OCaml calls into linked libraries, nor
   read personal configuration and ambient overrides. Test runs are Dune tests and inline tests,
   rules with per-test aliases, and producers of files judged by a same-directory golden diff.
   Literal workspace executable paths and public names link runs to their source declarations.

   {1 What decides "addressed to the configuration"}

   `Utils.classify_env_var`, the same function the startup check uses (gh-ocannl-629), so a name a
   rule tracks and a name a run reports cannot be classified two ways. It also supplies the reserved
   namespaces the record leaves out: `OCANNL_TOOL_...` is the tooling's, read by name and declared
   where a module reads one, and `OCANNL_LOG_LEVEL_<MODULE>` is a gate, checked by the tracing half
   of this test. Both are uppercase-only, as configuration keys now are too. *)

open Base
open Stdio
open Verdict.Claims

(* Every file this scan reads arrives as a `@<path>` response file, because the list is longer than
   a Windows command line may be; see [Test_scan.Scan_argv]. *)
let argv = Test_scan.Scan_argv.expand Stdlib.Sys.argv

module Scan = Test_scan.Dune_stanza_scan
module Lifecycle = Test_scan.Lifecycle_scan
module Policy = Test_scan.Policy_invariance_scan
module Sources = Test_scan.Config_key_scan
module Refusals = Test_scan.Refusal_control_scan
module Refusal_manifest = Test_scan.Refusal_control_manifest

(* gh-ocannl-1425: the stable fragment of the refusal of a declaration the ambient record makes
   redundant, which the controls look for. *)
let recorded_diagnostic = "which the ambient record already carries"
let verdict_population = "OCANNL_TOOL_VERDICT_POPULATION"

(* Run-time reads of a reserved tooling variable that deliberately decide nothing a stanza could
   track -- or, for the one entry saying so, a library read whose consumers declare it -- keyed by
   "<source>:<name>". A declaration buys a rerun when the value changes; a variable naming only
   WHERE a copy of a run's output goes changes no result, and the reader here is a library, whose
   stanza has no deps to declare it in -- declaring it on every stanza that links the library would
   claim a sensitivity none of them has. Each read an entry exempts is listed in the golden, and an
   entry whose read disappears is refused, like a stale declaration exemption: every synthetic
   control tree carries a stand-in reader for each entry (`control_context`), so the refusal never
   fires on a tree that holds no library source (gh-ocannl-1233). *)
let exempt_reads =
  [
    ( "test/support/verdict.ml:" ^ verdict_population,
      "selects passing quantified claims whose population and floor Verdict echoes to its \
       pre-capture stderr descriptor (gh-ocannl-2390); stderr-golden actions clear it explicitly, \
       so the verdict and every golden are the same with it set or not, and a control editing the \
       source under test or running via `tools/test-run.sh fresh` reruns the action anyway" );
    ( "test/support/verdict.ml:OCANNL_TOOL_VERDICT_RECORDS",
      "names the directory Verdict copies each action's machine records into (gh-ocannl-1114); the \
       verdict and the stdout a golden diffs are the same with it set or not, and only a forced \
       sweep, which reruns every action anyway, reads the copies" );
    (* The one entry that DOES decide a result: a hook the library reads on behalf of whichever test
       runs under it, so the declaration belongs to those stanzas rather than to the library's,
       which has no deps to put it in. *)
    ( "arrayjit/lib/utils.ml:OCANNL_TOOL_TEST_FORCE_TILE_MMA_DECLINE",
      "the test-only forced Tile_mma decline (gh-ocannl-1308), read by the library for every \
       program linking it; the census-judging test stanzas that run under it as a negative-control \
       leg declare it themselves, and a stanza that does not is a leg reading a cached result, \
       which reads as a surviving census claim -- the loud direction" );
  ]

(* Directories with runtest actions that carry no ambient gate, and why. Same shape as the
   declaration exemptions above: each is checked for still being needed. *)
let gateless_dirs =
  [
    ( "benchmarks/runners/ocannl/dune",
      ( Some [ "bin-smoke"; "metal-codegen" ],
        "its bin-smoke action runs metal_queue_probe, linking metal, ctypes, integers, sexplib0 \
         and unix without an OCANNL configuration reader; universe makes the canary rerun, but \
         cannot check spellings" ) );
    ( "benchmarks/dune",
      ( None,
        "its one runtest action runs python3 over the benchmark orchestrator's own unit tests, \
         which import no OCANNL executable -- there is no startup check in reach to gate, the same \
         reason `config_dep_completeness` exempts it from the ocannl_config dependency" ) );
    ( "arrayjit/vendor_stubs/cudajit/dune",
      ( None,
        "its actions diff checked-in interface copies against the installed cudajit's, or echo a \
         skip line where it is absent (gh-ocannl-1652): they spawn no program, so no startup check \
         is in reach to gate" ) );
    ( "arrayjit/vendor_stubs/hipjit/dune",
      ( None,
        "its actions diff checked-in interface copies against the installed hipjit's, or echo a \
         skip line where it is absent (gh-ocannl-1652): they spawn no program, so no startup check \
         is in reach to gate" ) );
    ( "arrayjit/vendor_stubs/metal/dune",
      ( None,
        "its actions diff a checked-in interface copy against the installed metal's, depend on the \
         compiled signature check of its hand-written runtime stub, or echo a skip line where \
         metal is absent (gh-ocannl-1688): they spawn no program, so no startup check is in reach \
         to gate" ) );
  ]

(* gh-ocannl-1280: the credential variables no stanza may declare. Dune writes the environment of
   every process it spawns into `_build/trace.csexp`, inside the checkout, so tools/test-run.sh,
   tools/sweep.sh and tools/machine-verify.sh strip a deny-list of them from dune's environment --
   and a test declaring one as `(env_var ...)` would depend on a value no runner lets through, or,
   under a bare `dune`, on a token. The deny-list is READ from the runners' shared helper rather
   than restated here: its one `credential_env_patterns='...'` line, `|`-separated shell case
   patterns, each an exact name or `*` and a suffix. A pattern of any other shape is refused rather
   than approximated, since the shell would match it some way this reader does not. *)
let credential_env_file = "tools/credential-env.sh"

type credential_pattern = Credential_name of string | Credential_suffix of string

let credential_patterns_of_text text =
  let prefix = "credential_env_patterns='" in
  let name_like s =
    (not (String.is_empty s))
    && String.for_all s ~f:(fun c -> Char.is_alphanum c || Char.equal c '_')
  in
  let parse pattern =
    match String.chop_prefix pattern ~prefix:"*" with
    | Some suffix when name_like suffix -> Ok (Credential_suffix suffix)
    | None when name_like pattern -> Ok (Credential_name pattern)
    | _ -> Error (Printf.sprintf "`%s` is neither a variable name nor `*` and a suffix" pattern)
  in
  match List.filter (String.split_lines text) ~f:(String.is_prefix ~prefix) with
  | [] -> Error "it has no `credential_env_patterns='...'` line"
  | _ :: _ :: _ -> Error "it has more than one `credential_env_patterns=` line"
  | [ line ] -> (
      match String.chop_suffix (String.chop_prefix_exn line ~prefix) ~suffix:"'" with
      | None -> Error "its `credential_env_patterns=` line is not one single-quoted word"
      | Some "" -> Error "its `credential_env_patterns=` line names no pattern"
      | Some body -> Result.all (List.map (String.split body ~on:'|') ~f:parse))

let credential_pattern_text = function
  | Credential_name name -> name
  | Credential_suffix suffix -> "*" ^ suffix

(* The variables a dune atom reads through the `%{env:NAME=default}` pform, which expands a
   variable's value into a stanza without declaring it as a dependency. *)
let env_pform_names atom =
  let prefix = "%{env:" in
  let rec from i acc =
    match String.substr_index atom ~pattern:prefix ~pos:i with
    | None -> List.rev acc
    | Some at ->
        let start = at + String.length prefix in
        let stop =
          match
            String.lfindi atom ~pos:start ~f:(fun _ c -> Char.equal c '=' || Char.equal c '}')
          with
          | Some stop -> stop
          | None -> String.length atom
        in
        from stop (String.sub atom ~pos:start ~len:(stop - start) :: acc)
  in
  from 0 []

(* Shell case semantics: `*` matches any prefix, the empty one included. *)
let is_credential patterns name =
  List.exists patterns ~f:(function
    | Credential_name exact -> String.equal exact name
    | Credential_suffix suffix -> String.is_suffix name ~suffix)

(* A universe dependency prevents caching. It does not identify an ambient gate: a compiler census
   or a backend-free probe can legitimately need unconditional execution too. *)
let rec depends_on_universe = function
  | Sexp.List [ Sexp.Atom "universe" ] -> true
  | Sexp.List l -> List.exists l ~f:depends_on_universe
  | Sexp.Atom _ -> false

(* The lock a directory's actions share, where it has one. A gate added to such a directory has to
   take it too (Codex P1 round 4): not because the gate contends -- it links `arrayjit.utils` and
   starts no OpenMP pool -- but because the one unlocked action in a file of locked ones is what the
   next person copies when writing a real training test. Asked of the file rather than hard-coded
   per directory, so a directory that adopts the lock later brings its gate along.

   GLOBAL, spelled with its leading [/]. Dune resolves any other lock name against the directory the
   stanza applies to, so [(locks ocannl_training_test)] in test/operations and in test/training were
   two locks, and the OpenMP pools the lock exists to keep apart overlapped across the two
   directories (verified on dune 3.23 and 3.24: two sleeper actions under one relative name in two
   directories ran concurrently, under [/name] in sequence; build-and-test.md#dune-mechanics). So
   any other spelling of this lock -- the bare name, [./]- or [../]-qualified -- is refused wherever
   it appears, rather than read as taking the lock. *)
let training_lock_name = "ocannl_training_test"
let training_lock = "/" ^ training_lock_name

let rec takes_training_lock = function
  | Sexp.List (Sexp.Atom "locks" :: args) ->
      List.exists args ~f:(function Sexp.Atom a -> String.equal a training_lock | _ -> false)
  | Sexp.List l -> List.exists l ~f:takes_training_lock
  | Sexp.Atom _ -> false

(* The lock names in a stanza's [(locks …)] fields that name the training lock under any spelling
   but the global one: a path whose last component is its name. *)
let rec misspelled_training_locks = function
  | Sexp.List (Sexp.Atom "locks" :: args) ->
      List.filter_map args ~f:(function
        | Sexp.Atom a
          when (not (String.equal a training_lock))
               && String.equal (Stdlib.Filename.basename a) training_lock_name ->
            Some a
        | _ -> None)
  | Sexp.List l -> List.concat_map l ~f:misspelled_training_locks
  | Sexp.Atom _ -> []

(* The lock names in a stanza's [(locks …)] fields written without a leading [/]: the ones dune
   resolves against the directory the stanza applies to. The same mechanism as the training lock's,
   asked of every lock: one relative spelling in two directories is two locks, which is rarely what
   its author meant (staging#1593). *)
let rec relative_locks = function
  | Sexp.List (Sexp.Atom "locks" :: args) ->
      List.filter_map args ~f:(function
        | Sexp.Atom a when not (String.is_prefix a ~prefix:"/") -> Some a
        | _ -> None)
  | Sexp.List l -> List.concat_map l ~f:relative_locks
  | Sexp.Atom _ -> []

(* The alias vocabulary -- what a stanza attaches to, what its `deps` build, what an `(alias …)`
   stanza defines -- lives in the shared scanner, which tools/batch-backends.sh's reachability
   question (Test_scan.Slot_kind) reads too: two readers of one dune grammar must not drift. *)
let aliases_of = Scan.aliases_of
let alias_deps = Scan.alias_deps
let alias_stanza_name = Scan.alias_stanza_name

(* gh-ocannl-920: a gate runs a program explicitly linking the startup environment reader. Resolve
   runners through the shared scanner, including implicit test actions, public names, `%{test}` and
   chdir. A name or `(universe)` alone cannot vouch for that startup check. The dedicated
   `arrayjit.utils` dependency distinguishes these lightweight gates from tests linking a backend
   through `ocannl`, such as the unconditionally rerun cc compiler census. *)
(* A direct archive dependency can be omitted by the OCaml linker when unused. Only an
   explicit, effective -linkall makes startup independent of the program's own OCaml references.
   Evaluate grouping/subtraction through the shared ordered-set reader; do not flatten flags. *)
let force_links_reader stanza =
  match Scan.field stanza "link_flags" with
  | None -> false
  | Some flags ->
      let unresolved flag =
        invalid_arg
          ("ambient gate link_flags cannot be resolved statically: " ^ flag
         ^ "; use an explicit effective -linkall")
      in
      let rec validate ~subtracted = function
        | Sexp.Atom ":standard" when subtracted -> unresolved ":standard on subtraction's right"
        | Sexp.Atom ":standard" | Sexp.Atom "\\" -> ()
        | Sexp.Atom flag
          when String.is_prefix flag ~prefix:":" || String.is_substring flag ~substring:"%{" ->
            unresolved flag
        | Sexp.Atom _ -> ()
        | Sexp.List terms -> validate_terms ~subtracted terms
      and validate_terms ~subtracted terms =
        match List.split_while terms ~f:(fun term -> not (Sexp.equal term (Sexp.Atom "\\"))) with
        | left, [] -> List.iter left ~f:(validate ~subtracted)
        | left, _ :: right ->
            List.iter left ~f:(validate ~subtracted);
            validate_terms ~subtracted:true right
      in
      validate_terms ~subtracted:false flags;
      List.mem (Scan.eval_ordered_set flags).included "-linkall" ~equal:String.equal

let gate_program stanza =
  List.mem
    [ "test"; "tests"; "executable"; "executables" ]
    (Option.value (Scan.head stanza) ~default:"")
    ~equal:String.equal
  && Option.value_map (Scan.field stanza "libraries") ~default:false ~f:(fun libraries ->
      List.exists libraries ~f:(function Sexp.Atom "arrayjit.utils" -> true | _ -> false))
  && force_links_reader stanza

let is_gate ?(subdir = "") ?programs ~stanzas stanza =
  let programs = Option.value programs ~default:(List.map stanzas ~f:(fun s -> (subdir, s))) in
  let runners = [ (subdir, stanza) ] in
  Option.value_map (Scan.field stanza "deps") ~default:false ~f:(List.exists ~f:depends_on_universe)
  && (not (List.is_empty (aliases_of stanza)))
  && (gate_program stanza
      && List.mem [ "test"; "tests" ]
           (Option.value (Scan.head stanza) ~default:"")
           ~equal:String.equal
      && (Option.is_none (Scan.field stanza "action")
         || List.exists (Scan.executables_run stanza) ~f:(function
           | _, Scan.Runs "%{test}" -> true
           | _ -> false))
     || List.exists programs ~f:(fun (program_dir, program) ->
         gate_program program
         && List.exists
              (Scan.program_runners ~subdir:program_dir ~runner_stanzas:runners stanzas program)
              ~f:(fun (_, runners) ->
                List.exists runners ~f:(fun (runner, _) -> Sexp.equal runner stanza))))

(* The canary owner's closed library contract; synthetic fixtures derive their linkage from it. *)
let configuration_free_canary_libraries = [ "ctypes"; "integers"; "metal"; "sexplib0"; "unix" ]

let configuration_free_canary_linkage =
  "(libraries " ^ String.concat ~sep:" " configuration_free_canary_libraries ^ ")"

(* The mixed-file exemption belongs to one configuration-free canary, not to arbitrary members of
   its aliases. Resolve every reachable action and keep the owner's explicit module/library contract
   closed. Unsupported launchers cannot inherit the exemption. *)
let configuration_free_canary_alias ~subdir ~stanzas alias =
  let atoms field stanza =
    match Scan.field stanza field with
    | Some terms ->
        List.filter_map terms ~f:(function Sexp.Atom atom -> Some atom | _ -> None)
        |> List.sort ~compare:String.compare
    | None -> []
  in
  let owners =
    List.filter stanzas ~f:(fun stanza ->
        List.mem [ "executable"; "executables" ]
          (Option.value (Scan.head stanza) ~default:"")
          ~equal:String.equal
        && List.mem (Scan.names_of stanza) "metal_queue_probe" ~equal:String.equal)
  in
  match owners with
  | [ owner ]
    when String.equal (Option.value (Scan.head owner) ~default:"") "executable"
         && List.equal String.equal (Scan.names_of owner) [ "metal_queue_probe" ]
         && Option.equal (List.equal Sexp.equal) (Scan.field owner "modules")
              (Some [ Sexp.Atom "metal_queue_probe" ])
         && List.equal String.equal (atoms "libraries" owner) configuration_free_canary_libraries
         && Option.value_map (Scan.field owner "libraries") ~default:false
              ~f:(List.for_all ~f:(function Sexp.Atom _ -> true | _ -> false)) ->
      let reached = Scan.aliases_reached_from stanzas alias in
      let attached stanza = aliases_of stanza @ Option.to_list (alias_stanza_name stanza) in
      let subjects =
        List.filter stanzas ~f:(fun stanza -> List.exists (attached stanza) ~f:(Set.mem reached))
      in
      let resolved =
        Set.for_all reached ~f:(fun alias ->
            List.exists subjects ~f:(fun stanza ->
                List.mem (attached stanza) alias ~equal:String.equal))
      in
      let transparent_deps stanza =
        Option.value_map (Scan.field stanza "deps") ~default:true
          ~f:
            (List.for_all ~f:(function
              | Sexp.List [ Sexp.Atom "universe" ]
              | Sexp.List [ Sexp.Atom "env_var"; Sexp.Atom _ ]
              | Sexp.List [ Sexp.Atom "alias"; Sexp.Atom _ ] ->
                  true
              | _ -> false))
      in
      let saw_canary = ref false in
      let safe =
        List.for_all subjects ~f:(fun stanza ->
            transparent_deps stanza
            &&
            match (Scan.head stanza, Scan.field stanza "action") with
            | Some "alias", None -> true
            | Some "rule", Some [ Sexp.List (Sexp.Atom "run" :: arguments) ]
              when List.for_all arguments ~f:(function Sexp.Atom _ -> true | _ -> false) ->
                let runs_owner =
                  List.exists
                    (Scan.program_runners ~subdir
                       ~runner_stanzas:[ (subdir, stanza) ]
                       stanzas owner)
                    ~f:(fun (_, runners) ->
                      List.exists runners ~f:(fun (runner, _) -> Sexp.equal runner stanza))
                in
                if runs_owner then saw_canary := true;
                runs_owner
            | _ -> false)
      in
      resolved && safe && !saw_canary
  | _ -> false

(* Every alias a build can start from: those rules and tests attach to, and those `(alias …)`
   stanzas define. *)
let entry_points stanzas =
  List.concat_map stanzas ~f:(fun s -> aliases_of s @ Option.to_list (alias_stanza_name s))
  |> List.dedup_and_sort ~compare:String.compare

let aliases_reached_from = Scan.aliases_reached_from

(* The suite a per-test alias belongs to, by the naming convention: `<suite>-<name>` is one test and
   `<suite>` the suite, an `(alias (name <suite>) (deps …))` stanza listing its members -- so a
   member the list omits is one `dune build @<suite>` skips, silently. The main suites are built this
   way. `slow` is the one gh-ocannl-667 introduced. `train` carries the training integration runs --
   toy problems by intent, but serialized on the training lock, so on their own entry point (two
   ubuntu CI shards, a daily-sweep unit) rather than in `runtest` where they set every full run's
   wall-clock tail. `runtest` is the same arrangement for the golden-diff rules (gh-ocannl-726):
   dune generates `runtest-<name>` for `(test)`/`(tests)` stanzas and inline-test libraries only, so
   an `(executable)` plus a `(rule)` that diffs has to be given one -- and it has to be given it
   ALONE, since a rule attached to two aliases makes building either build both, which would put the
   whole directory behind every per-test alias. Aggregating the members here is then the only thing
   that keeps them in `dune runtest`. *)
(* Expansion membership comes from the per-fixture rules, sharing the existing inventory in
   test/ppx/dune rather than adding another list beside runtest. *)
let suites = [ "slow"; "train"; "runtest"; "ppx-expansions" ]

(* gh-ocannl-2895: hand-run aliases (`manual-<name>`) sit outside every suite and every aggregate
   alias. Golden-diff rules may attach to them without being aggregated into a suite; no aggregate
   alias (nor `slow`, `runtest`, `train`) may reach a `manual-*` alias or any deliberate GPU-stall
   stanza linking [stall_probe_library]. *)
let manual_prefix = "manual-"
let is_manual_alias alias = String.is_prefix alias ~prefix:manual_prefix
let stall_probe_library = "gpu_recovery"

let member_of suite alias =
  if String.equal suite "ppx-expansions" then
    String.is_prefix alias ~prefix:"runtest-" && String.is_suffix alias ~suffix:"-ppx"
  else String.is_prefix alias ~prefix:(suite ^ "-")

(* The repo-wide scans and the family alias that runs them (gh-ocannl-703). Which rules are in the
   family is DERIVED rather than listed here: a rule that recursively globs the repository, or takes
   its source tree for [Source_inventory], is reading the repository -- so a scan lands in the
   family the day it lands in the file, and this check cannot go stale against the stanza it is
   checking the way a second copy of the list would. *)
let scans_suite = "scans"

let rec inventories_repository = function
  | Sexp.List (Sexp.Atom ("glob_files_rec" | "source_tree") :: _) -> true
  | Sexp.List l -> List.exists l ~f:inventories_repository
  | Sexp.Atom _ -> false

let is_repo_wide_scan stanza =
  match stanza with
  | Sexp.List (Sexp.Atom "rule" :: _) ->
      Option.value_map (Scan.field stanza "deps") ~default:false ~f:(fun args ->
          List.exists args ~f:inventories_repository)
  | _ -> false

(* ... and the glob has to LEAVE the directory to be reading the repository (Codex P2, round 6). A
   test that recursively reads a fixture tree of its own uses the same form and is nobody's
   repo-wide scan; classifying it as one would demand a `scans` family beside it and fail the check
   until an unrelated suite appeared. *)
let rec escapes_directory = function
  | Sexp.List (Sexp.Atom ("glob_files_rec" | "source_tree") :: args) ->
      List.exists args ~f:(function
        | Sexp.Atom pattern -> String.is_prefix pattern ~prefix:"../"
        | _ -> false)
  | Sexp.List l -> List.exists l ~f:escapes_directory
  | Sexp.Atom _ -> false

let is_repo_wide_scan stanza =
  is_repo_wide_scan stanza
  && Option.value_map (Scan.field stanza "deps") ~default:false ~f:(fun args ->
      List.exists args ~f:escapes_directory)

(* A recursive glob is not the only corpus a repo-wide scan can have. One whose subject is a single
   file at the repository ROOT -- `CHANGES.md`, `AGENTS.md`, `.gitignore`, `ocannl_config.reference`
   -- reads the repository just as much: it is a rule in a test directory that answers for a
   document the whole repository shares, it goes stale on exactly the changes `@scans` exists to
   revalidate, and nothing else in the tree would run it. Left out of the derivation, such a scan
   sits in the family list by hand and drops out of it silently the day someone edits that list
   (Codex P2, round 5 on lukstafi/ocannl-staging#603).

   A root file is `../../<name>` with nothing further: `../../tools/sweep.sh` is a script a harness
   happens to drive, not a document the repository is about, and reading one says nothing about
   whether the rule scans anything. *)
let rec reads_repository_root_file = function
  | Sexp.Atom path ->
      let path = String.substr_replace_all path ~pattern:"\\" ~with_:"/" in
      let path =
        match String.chop_prefix path ~prefix:"%{dep:" with
        | Some rest -> String.chop_suffix_if_exists rest ~suffix:"}"
        | None -> path
      in
      Option.value_map (String.chop_prefix path ~prefix:"../../") ~default:false ~f:(fun name ->
          (not (String.is_empty name))
          && (not (String.contains name '/'))
          && not (String.contains name '*'))
  | Sexp.List (Sexp.Atom "glob_files_rec" :: _) -> false
  | Sexp.List l -> List.exists l ~f:reads_repository_root_file

let is_repo_wide_scan stanza =
  is_repo_wide_scan stanza
  ||
  match stanza with
  | Sexp.List (Sexp.Atom "rule" :: _) ->
      Option.value_map (Scan.field stanza "deps") ~default:false ~f:(fun args ->
          List.exists args ~f:reads_repository_root_file)
  | _ -> false

(* The focused aggregates beyond `scans` (gh-ocannl-783), and the same completeness question asked
   of them. A family is an `(alias (name <family>) (deps …))` stanza per directory, aggregating the
   per-test aliases of the tests that belong to it, so that `dune build @<family>` from the
   workspace root runs that class of test wherever it lives; a member the stanza omits is one the
   family skips, silently, which is exactly the failure gh-ocannl-703 closed for `scans`.

   Membership is DERIVED from what the member stanza itself declares -- never from a second copy of
   the list here, which could only confirm that the copy still says what it says. The derivation is
   a FLOOR: a family may list more (see `test_slab_free_on_grow` in `arrayjit/test/dune`), because
   what this check is for is the member that silently falls out, not the member someone chose to
   include. *)
type family = {
  family_alias : string;  (** the alias, spelled identically in every directory with members *)
  family_is : string;  (** what makes a stanza a member, for the diagnostic *)
  family_floor : int;
      (** how few members its own derivation may find across the repository before the derivation is
          taken to have stopped working. PER FAMILY, not one floor over the union: five healthy
          Metal members would otherwise satisfy a shared floor while the lifecycle derivation found
          nothing at all, and "every member is aggregated" would hold of the empty family exactly as
          loudly as of a complete one (Codex P2, round 3). Set well under the members there are, so
          that it says the derivation is about something rather than counting what it finds. *)
}

let metal_family =
  {
    family_alias = "metal-codegen";
    family_is =
      "names `metal` as its backend, so no other box can judge it -- the executed Metal-only \
       guards and the emitted-MSL structural tests";
    (* Five on 2026-08-27, in two directories. *)
    family_floor = 3;
  }

let lifecycle_family =
  {
    family_alias = "lifecycle";
    family_is =
      "declares a resource-lifecycle probe on a named unit whose libraries reach the \
       instrumentation";
    (* Two on 2026-08-27. One is the floor that matters -- the failure it guards against is the
       derivation finding NOTHING, and a floor equal to today's count would fail the day a probe is
       retired, which is the tally gh-ocannl-665 took out of the sibling goldens. *)
    family_floor = 1;
  }

(* gh-ocannl-1104: the tests the daily sweep's policy units run under every non-default fp16/bf16
   mode -- derived from what their own modules NAME ([Policy] owns the reading and its boundary),
   less the members whose stanza opts out with a reason. Unlike the two families above, the alias is
   held to the derivation in both directions: a listed test that names no policy runs under five
   modes for nothing and reads as coverage, and an opted-out one the alias still reaches makes its
   opt-out a lie. *)
let policy_family =
  {
    family_alias = Policy.family_alias;
    family_is =
      "names the numerics policy (Ir.Numerics, or a Test_utils value reaching it) in its own \
       modules, with no opt-out";
    (* About forty on 2026-11-19, all in test/operations. *)
    family_floor = 20;
  }

let routine_logging_family =
  {
    family_alias = "routine-logging";
    family_is = "enables debug_log_from_routines in its action, configuration, or own source";
    family_floor = 1;
  }

let families = [ metal_family; lifecycle_family; routine_logging_family; policy_family ]

(* A family member is not a STANZA but one of the things a stanza builds: `(tests (names a b))` is
   two tests with an alias each, and `(executables (names a b))` two executables with their own
   runners. Reading a stanza as one member accepts a family that reaches half of it, and asks a
   family to reach the half that is no member at all (Codex P2, round 2). So the unit of this whole
   check is the named test/executable/inline-test library -- or, for a rule, the rule itself, which
   is what an `(executable)`'s backend marker sits on. *)
type member_unit = {
  unit_subdir : string;  (** the `(subdir …)` it sits under, relative to the dune file *)
  unit_stanza : Sexp.t;
  unit_name : string option;  (** the name dune builds it under, where it has one *)
  unit_identity : string;  (** how the diagnostics and the report name it *)
  unit_aliases : (string * string) list;
      (** the aliases that reach THIS unit, each with the DIRECTORY it is defined in -- an alias is
          per directory, and the rule that runs an executable declared in `(subdir child …)` may
          perfectly well sit at the top level, where the family stanza aggregating it sits too
          (Codex P2, round 3). Any one of them will do: two rules running one executable are two
          ways of running it *)
}

(* Path arithmetic, so that a runner is credited to the executable it actually runs. `(chdir other
   (run ./probe.exe))` runs `other/probe.exe`, and a comparison that dropped either the cwd or the
   command's own directory would credit the LOCAL `probe` with it (Codex P2, rounds 1 and 2). *)
let normalize_path path =
  (* An absolute path keeps its root: `/probe.exe` is not this directory's `probe.exe`, and dropping
     the leading empty component made the two one identity (Codex P2, round 13). *)
  let root = if String.is_prefix path ~prefix:"/" then "/" else "" in
  root
  ^ (String.split path ~on:'/'
    |> List.fold ~init:[] ~f:(fun acc component ->
        match component with
        | "" | "." -> acc
        | ".." -> (
            match acc with
            | above :: rest when not (String.equal above "..") -> rest
            | _ -> ".." :: acc)
        | component -> component :: acc)
    |> List.rev |> String.concat ~sep:"/")

let library_dependencies stanza =
  let direct =
    Option.value (Scan.field stanza "libraries") ~default:[]
    |> List.filter_map ~f:(function
      | Sexp.Atom name | Sexp.List [ Sexp.Atom "re_export"; Sexp.Atom name ] -> Some name
      | _ -> None)
  in
  let selected =
    List.concat_map (Scan.library_select_choices stanza) ~f:(fun (_, conditions, _) ->
        List.filter conditions ~f:(fun name -> not (String.is_prefix name ~prefix:"!")))
  in
  direct @ selected

let library_linkage ~is_owner ?(extra_seeds = []) dune_files =
  let stanzas =
    List.concat_map dune_files ~f:(fun (path, content) ->
        Scan.walk (Stdlib.Filename.dirname path) (Scan.stanzas content) ~f:(fun dir stanza ->
            [ (normalize_path dir, stanza) ]))
  in
  let owners, edges =
    List.fold stanzas ~init:(extra_seeds, []) ~f:(fun (owners, edges) (dir, stanza) ->
        match Scan.head stanza with
        | Some "library" ->
            let names = Scan.names_of stanza in
            let aliases = names @ Scan.public_names stanza in
            if is_owner ~dir ~names then (aliases @ owners, edges)
            else
              ( owners,
                List.map (library_dependencies stanza) ~f:(fun name -> (name, aliases)) @ edges )
        | _ -> (owners, edges))
  in
  let edges = Map.of_alist_multi (module String) edges in
  let rec closure seen = function
    | [] -> seen
    | name :: rest when Set.mem seen name -> closure seen rest
    | name :: rest ->
        let dependents = List.concat (Map.find_multi edges name) in
        closure (Set.add seen name) (dependents @ rest)
  in
  let libraries = closure (Set.empty (module String)) owners in
  let links stanza = List.exists (library_dependencies stanza) ~f:(Set.mem libraries) in
  let programs =
    List.concat_map stanzas ~f:(fun (dir, stanza) ->
        match Scan.head stanza with
        | Some head when List.mem Scan.program_heads head ~equal:String.equal && links stanza ->
            let names =
              match Scan.names_of stanza with [] -> Scan.public_names stanza | names -> names
            in
            List.mapi names ~f:(fun index name ->
                if String.equal name "-" then []
                else
                  `File (normalize_path (Scan.in_subdir dir (name ^ ".exe")))
                  :: Option.to_list
                       (Option.map (Scan.program_public_name stanza ~index) ~f:(fun n -> `Public n)))
            |> List.concat
        | _ -> [])
    |> Set.Poly.of_list
  in
  (links, programs)

let verdict_linkage =
  library_linkage ~is_owner:(fun ~dir ~names ->
      String.equal dir "test/support" && List.mem names "verdict" ~equal:String.equal)

(* gh-ocannl-2895: libraries and executables transitively linking [stall_probe_library]
   (`gpu_recovery`, shared only by the deliberate Metal GPU-stall probes). Seeded with the bare
   library name so synthetic control trees need not duplicate `test/support/dune`. *)
let stall_probe_linkage =
  library_linkage
    ~is_owner:(fun ~dir ~names ->
      String.equal dir "test/support" && List.mem names stall_probe_library ~equal:String.equal)
    ~extra_seeds:[ stall_probe_library ]

let linked_program_of_site ~links ~programs ~public_names ~dir ~head (cwd, _, site, command) =
  match (site, command) with
  | Scan.Program (name, _), _ when Scan.is_path_lookup_token name && Set.mem public_names name ->
      Option.some_if (Set.mem programs (`Public name)) name
  | _, Scan.Runs name when String.equal name Scan.test_pform ->
      Option.some_if ((not (String.equal head "rule")) && links ()) name
  | _, Scan.Runs_public name -> Option.some_if (Set.mem programs (`Public name)) name
  | _, command ->
      Option.bind (Scan.command_file_path ~cwd command) ~f:(fun path ->
          let file = normalize_path (Scan.in_subdir dir path) in
          Option.some_if ((not (Scan.is_absolute path)) && Set.mem programs (`File file)) file)

let rec dep_fields_for_aliases = function
  | Sexp.List (Sexp.Atom ("deps" | "preprocessor_deps" | "link_deps") :: args) -> args
  | Sexp.List l -> List.concat_map l ~f:dep_fields_for_aliases
  | Sexp.Atom _ -> []

let rec alias_refs_in acc = function
  | Sexp.List [ Sexp.Atom ("alias" | "alias_rec"); Sexp.Atom n ] -> n :: acc
  | Sexp.List items -> List.fold items ~init:acc ~f:alias_refs_in
  | Sexp.Atom _ -> acc

let stanza_alias_deps stanza = List.fold (dep_fields_for_aliases stanza) ~init:[] ~f:alias_refs_in

let check_verdict_capture ~links_verdict ~programs ~public_names ~where ~dir stanza =
  match Scan.head stanza with
  | Some (("rule" | "test" | "tests") as head)
    when not (Scan.declares_env_var (Scan.field stanza "deps") verdict_population) ->
      let linked_program =
        linked_program_of_site
          ~links:(fun () -> links_verdict stanza)
          ~programs ~public_names ~dir ~head
      in
      Scan.classified_command_sites_with_pins_preserving_multiplicity
        ~stderr_capture:verdict_population stanza
      |> List.filter_map ~f:linked_program
      |> List.dedup_and_sort ~compare:String.compare
      |> List.iter ~f:(fun program ->
          fail
            (Printf.sprintf
               "%s captures stderr from Verdict-linked `%s` without clearing or declaring \
                `OCANNL_TOOL_VERDICT_POPULATION` -- wrap this run in `(setenv \
                OCANNL_TOOL_VERDICT_POPULATION \"\" ...)` or declare it in this action's deps"
               where program))
  | _ -> ()

(* An executable's identities: the file dune builds, and the public name it installs under. A
   companion rule may run either -- `%{dep:probe.exe}` or `%{bin:pkg.probe}`, which
   `Scan.executables_run` reports as `Runs "probe.exe"` and `Runs "pkg.probe"` -- and accepting only
   the first leaves a correctly aggregated family reported as incomplete (Codex P2, round 3). The
   same pair `Scan.program_runners` matches its runners on.

   The two are matched DIFFERENTLY, and it matters: the file is compared after resolving the
   action's cwd against it, so `(chdir nested (run ./probe.exe))` is another directory's file; the
   public name is a workspace-wide identifier that no cwd relocates, so it is compared as written. A
   fallback that compared the raw command against the file too would undo the cwd fix of round 2. *)
let executable_identities stanza ~subdir ~name =
  let declared =
    List.concat_map [ "public_name"; "public_names" ] ~f:(fun field ->
        match Scan.field stanza field with
        | None -> []
        | Some args -> List.filter_map args ~f:(function Sexp.Atom a -> Some a | _ -> None))
  in
  (* POSITIONALLY, which is how dune pairs them: `(executables (names a b) (public_names pa pb))`
     installs `a` as `pa`, and handing every unit the whole list would make a rule running `pa` a
     runner for `b` too (Codex P2, round 4). `-` is dune's placeholder for a name that is not
     installed, and a list that does not line up yields no public name at all -- the fail-closed
     direction, which reports rather than credits. *)
  let public =
    match List.findi (Scan.names_of stanza) ~f:(fun _ n -> String.equal n name) with
    | None -> []
    | Some (index, _) -> (
        match List.nth declared index with
        | Some public when not (String.equal public "-") -> [ public ]
        | _ -> [])
  in
  (normalize_path (Scan.in_subdir subdir (name ^ ".exe")), public)

(* The aliases of the rules that run one of those identities, WITH the directory each rule sits in.
   Searched over the whole dune file rather than one `(subdir …)` group: an executable declared in
   `(subdir child …)` is perfectly well run by a top-level rule naming `child/probe.exe`, and it is
   that rule's own directory whose family alias has to aggregate it (Codex P2, round 3). An
   `(executable)` has no alias of its own, so its runner's is the one a family lists -- the same
   placement the `ocannl_config` dep and the backend marker take. A command this comparison declines
   leaves the unit unaggregated, which is reported: the direction that asks the author to say what
   they meant rather than passing on a coincidence of names. *)
let runs_identity ~identities:(file, public) (runner_subdir, stanza) =
  List.exists (Scan.executables_run stanza) ~f:(fun (cwd, command) ->
      match command with
      | (Scan.Runs _ | Scan.Runs_dependency _) as command ->
          Option.exists (Scan.command_file_path ~cwd command) ~f:(fun path ->
              String.equal (normalize_path (Scan.in_subdir runner_subdir path)) file)
      (* And a public name only where the command RESOLVED one. `(run ./pkg.probe)` and `(run
         %{bin:pkg.probe})` carry the same string and name different things -- a file here, an
         installed program -- so reading the first as a public-name runner would credit an unrelated
         rule with this executable (Codex P2, round 8). *)
      | Scan.Runs_public name -> List.mem public name ~equal:String.equal
      | _ -> false)

let runner_aliases file_stanzas ~identities =
  List.concat_map file_stanzas ~f:(fun (runner_subdir, stanza) ->
      if runs_identity ~identities (runner_subdir, stanza) then
        (* A `(test)` with a custom action can be the runner, and its focused entry point is the
           `runtest-<name>` dune generates -- `aliases_of` reports the directory-wide `runtest` for
           it, which is filtered out as a suite alias and would leave the executable reachable by
           nothing (Codex P2, round 15). *)
        let attached =
          match Scan.head stanza with
          | Some ("test" | "tests") ->
              List.map (Scan.names_of stanza) ~f:(fun name -> "runtest-" ^ name)
          | _ -> aliases_of stanza
        in
        List.map attached ~f:(fun alias -> (runner_subdir, alias))
      else [])

(* The units a stanza contributes, with the aliases that reach each. A directory-wide suite alias is
   never one of them: a family whose stanza depended on `(alias runtest)` would run the whole
   directory, which is precisely the run these aggregates exist to avoid -- and an arbitrary marked
   rule attached only to `runtest` would otherwise offer exactly that as its member alias (Codex P2,
   round 3). Such a rule is reported until it is given a dedicated alias. *)
let family_units file_stanzas ~subdir stanza =
  let head = Option.value (Scan.head stanza) ~default:"<not a stanza>" in
  let focused aliases =
    List.filter aliases ~f:(fun (_, alias) -> not (List.mem suites alias ~equal:String.equal))
  in
  let unit ?name aliases =
    {
      unit_subdir = subdir;
      unit_stanza = stanza;
      unit_name = name;
      unit_identity = Printf.sprintf "%s %s" head (Option.value name ~default:"<unnamed>");
      unit_aliases = focused aliases;
    }
  in
  let generated name = unit ~name [ (subdir, "runtest-" ^ name) ] in
  match Scan.head stanza with
  (* dune >= 3.20 generates `runtest-<name>` per `(test)`/`(tests)` name AND per inline-test library
     -- the namespace `generated_runtest_names` already knows. A Metal-marked inline-test library
     reaches its family through exactly that alias (Codex P2, round 2). *)
  | Some ("test" | "tests") -> List.map (Scan.names_of stanza) ~f:generated
  | Some "library" when Option.is_some (Scan.field stanza "inline_tests") ->
      List.map (Scan.names_of stanza) ~f:generated
  | Some ("executable" | "executables") ->
      List.map (Scan.names_of stanza) ~f:(fun name ->
          unit ~name
            (runner_aliases file_stanzas ~identities:(executable_identities stanza ~subdir ~name)))
  | Some _ -> [ unit (List.map (aliases_of stanza) ~f:(fun alias -> (subdir, alias))) ]
  | None -> []

(* Dune's named dependencies: `(deps (:golden foo.expected))` binds `%{golden}` to that path. A
   pform naming one carries no colon, so without the binding `golden_stem` would take the BINDING's
   name for the golden's -- rejecting the alias a reader would write and accepting one that names
   nothing (Codex P2, round 6). *)
let named_deps stanza =
  match Scan.field stanza "deps" with
  | None -> []
  | Some args ->
      List.filter_map args ~f:(function
        | Sexp.List (Sexp.Atom name :: Sexp.Atom path :: _) when String.is_prefix name ~prefix:":"
          ->
            Some (String.drop_prefix name 1, path)
        | _ -> None)

(* A file NAMED by a pform -- `%{dep:verdict_ratchet.expected}`, dune's ordinary way of writing a
   dependency inline, or `%{golden}` for a named one -- still names a file. Unwrap the leading
   pform: what follows the last `:` inside the braces is the path, and a pform with no colon is a
   named dependency, resolvable only from the stanza that bound it (Codex P2, rounds 4 and 6).
   Shared by the alias check and by the scans family's target matching (round 7), so the two agree
   about what a name is. *)
let unwrap_pform ?(named = []) file =
  match String.chop_prefix file ~prefix:"%{" with
  | None -> file
  | Some rest -> (
      match String.substr_index rest ~pattern:"}" with
      | None -> rest
      | Some close ->
          let inside = String.prefix rest close in
          let after = String.drop_prefix rest (close + 1) in
          let path =
            match String.rindex inside ':' with
            | Some colon -> String.drop_prefix inside (colon + 1)
            (* An unbound named dependency resolves to nothing, which the callers refuse by name
               rather than guessing. *)
            | None -> Option.value (List.Assoc.find named inside ~equal:String.equal) ~default:""
          in
          path ^ after)

(* What a rule writes, so that the rule DIFFING it can be found: a scan produces `<name>.actual` and
   a second rule holds it against the golden. It is that second rule the family alias has to
   aggregate, since it is the one that fails when the scan reports something. *)
let targets_of stanza =
  List.concat_map [ "target"; "targets" ] ~f:(fun field ->
      match Scan.field stanza field with
      | None -> []
      | Some args -> List.filter_map args ~f:(function Sexp.Atom a -> Some a | _ -> None))

(* Closed allowlist of target-free Dune action forms outside `(no-infer ...)`. *)
let rec action_is_target_free = function
  | Sexp.List (Sexp.Atom "no-infer" :: _) -> true
  | Sexp.List (Sexp.Atom ("run" | "dynamic-run" | "diff" | "diff?" | "cmp" | "echo") :: _) -> true
  | Sexp.List (Sexp.Atom "progn" :: body) -> List.for_all body ~f:action_is_target_free
  | Sexp.List [ Sexp.Atom "setenv"; _; _; body ] -> action_is_target_free body
  | Sexp.List [ Sexp.Atom "chdir"; _; body ] -> action_is_target_free body
  | Sexp.List (Sexp.Atom ("ignore-stdout" | "ignore-stderr" | "ignore-outputs") :: body) ->
      List.for_all body ~f:action_is_target_free
  | _ -> false

let rule_is_target_free stanza =
  List.is_empty (targets_of stanza)
  && Option.value_map (Scan.field stanza "action") ~default:true ~f:(fun args ->
      List.for_all args ~f:action_is_target_free)

let rec mentions_atom text = function
  | Sexp.Atom a -> String.equal a text
  | Sexp.List items -> List.exists items ~f:(mentions_atom text)

let rec mentions_atom_where ~f = function
  | Sexp.Atom a -> f a
  | Sexp.List items -> List.exists items ~f:(mentions_atom_where ~f)

(* Whether an action makes dune build a file [f] accepts before running: a `%{dep:…}` anywhere, or
   an operand of `diff`/`diff?` where dune infers the dependency -- not under `no-infer`, which
   drops the inference, and not under `chdir`, where a plain name is relative to another directory.
   A plain atom elsewhere is an argument, not a dependency (Codex P2, local review of
   gh-ocannl-1378). *)
let rec action_reads ~inferred ~f = function
  | Sexp.Atom a -> String.is_prefix a ~prefix:"%{dep:" && f a
  | Sexp.List (Sexp.Atom "no-infer" :: rest) ->
      List.exists rest ~f:(action_reads ~inferred:false ~f)
  | Sexp.List (Sexp.Atom "chdir" :: _ :: rest) ->
      List.exists rest ~f:(action_reads ~inferred:false ~f)
  | Sexp.List (Sexp.Atom ("diff" | "diff?") :: args) ->
      List.exists args ~f:(function
        | Sexp.Atom a when inferred -> f a
        | arg -> action_reads ~inferred ~f arg)
  | Sexp.List items -> List.exists items ~f:(action_reads ~inferred ~f)

(* The aliases `dune build @<alias>` runs a gate for: those a gate attaches to, closed under what
   building an alias builds -- the `deps` of every rule attached to it and of the `(alias …)` stanza
   defining it, and the outputs its rules read. A slow rule whose `deps` name the gate's alias is
   gated as much as one the gate sits beside, and runs it first. So is a golden-diff alias whose
   rule reads an output made by a rule whose `deps` name it (gh-ocannl-1378): building the alias
   builds that output, which builds the gate before the test runs. That is where a per-test golden
   pair carries its gate, because `dune rules` -- and so `tools/test-run.sh affected` -- shows a
   file rule's dependencies and never an alias rule's. *)
let gated_aliases ?(subdir = "") ?programs stanzas =
  let rec close gated =
    let gated_outputs =
      List.concat_map stanzas ~f:(fun stanza ->
          if List.exists (alias_deps stanza) ~f:(Set.mem gated) then targets_of stanza else [])
      |> Set.of_list (module String)
    in
    let reads_gated_output stanza =
      let named = named_deps stanza in
      let gated_file atom = Set.mem gated_outputs (unwrap_pform ~named atom) in
      let in_deps =
        Option.exists (Scan.field stanza "deps") ~f:(fun args ->
            List.exists args ~f:(mentions_atom_where ~f:gated_file))
      in
      in_deps
      || Option.exists (Scan.field stanza "action") ~f:(fun args ->
          List.exists args ~f:(action_reads ~inferred:true ~f:gated_file))
    in
    let next =
      List.fold stanzas ~init:gated ~f:(fun gated stanza ->
          if
            is_gate ~subdir ?programs ~stanzas stanza
            || List.exists (alias_deps stanza) ~f:(Set.mem gated)
            || reads_gated_output stanza
          then
            List.fold
              (aliases_of stanza @ Option.to_list (alias_stanza_name stanza))
              ~init:gated ~f:Set.add
          else gated)
    in
    if Set.equal next gated then gated else close next
  in
  close (Set.empty (module String))

(* A target a rule hands straight back to its OWN action is an input it wrote for itself, not a
   verdict anybody diffs. The one shape this covers is the response file a repo-wide scan writes to
   get its file list off the command line: dune's `echo` spawns nothing and so has no length limit,
   while `CreateProcess` on Windows caps a whole command line at 32,767 characters, which three of
   these scans had crossed (`test/support/scan_argv.ml`). Recognized by the `@<target>` REFERENCE in
   the rule's own action rather than by the target's name, so a rule cannot opt a real output out of
   the golden-diff requirement by calling it something. *)
let is_own_response_file stanza target =
  Option.value_map (Scan.field stanza "action") ~default:false ~f:(fun args ->
      List.exists args ~f:(mentions_atom ("@" ^ target)))

let rec diffs_file ?(named = []) target = function
  | Sexp.List (Sexp.Atom ("diff" | "diff?") :: args) ->
      (* Modulo the pform spelling: `(diff foo.expected %{dep:foo.actual})` is dune's ordinary way
         of naming the dependency, and comparing it literally against the producer's `foo.actual`
         would report a correctly aggregated scan as missing (Codex P2, round 7). *)
      List.exists args ~f:(function
        | Sexp.Atom a -> String.equal (unwrap_pform ~named a) target
        | _ -> false)
  | Sexp.List l -> List.exists l ~f:(diffs_file ~named target)
  | Sexp.Atom _ -> false

(* A rule whose action holds a golden against a run's output: the shape that has no alias of its own
   unless someone writes one, since dune generates `runtest-<name>` for `(test)`/`(tests)` stanzas
   and for inline-test libraries, and for nothing else (gh-ocannl-726). *)
let rec is_diff_action = function
  | Sexp.List (Sexp.Atom ("diff" | "diff?") :: _) -> true
  | Sexp.List l -> List.exists l ~f:is_diff_action
  | Sexp.Atom _ -> false

(* The golden a diff rule holds a run's output against: the first operand of its `diff`. What the
   alias is checked against below -- an alias whose name has nothing to do with its golden is an
   entry point nobody constructs, since what a reader has in hand is the golden that just failed
   (Codex P2, round 3, after `runtest-n3_fwd_with_prec` had shortened away the `-unoptimized` its
   golden carries). *)
let rec goldens_in = function
  | Sexp.List (Sexp.Atom ("diff" | "diff?") :: Sexp.Atom golden :: _) -> [ golden ]
  | Sexp.List l -> List.concat_map l ~f:goldens_in
  | Sexp.Atom _ -> []

(* The part of a golden's name a reader would type: everything before the first dune pform or
   extension, less a trailing `_expected` and any separator left dangling. So
   `verdict_ratchet.expected` is `verdict_ratchet`, `n3_fwd_with_prec-unoptimized.ll.expected` is
   `n3_fwd_with_prec-unoptimized`, `top_down_prec.%{read:…}.expected` is `top_down_prec`,
   `micrograd_demo_logging-%{read:…}-0-0.log.expected` is `micrograd_demo_logging`, and the ppx
   convention's `test_ppx_op_expected.ml` is `test_ppx_op`. The alias may go on to say WHICH golden
   of a subject it checks -- `-extension`, `-unoptimized`, `-ppx` -- which is why the relation asked
   for is a prefix rather than equality: one run can write several goldens, and each needs an alias
   of its own. *)
let golden_stem ?(named = []) golden =
  let cut_at s ~on =
    match String.substr_index s ~pattern:on with None -> s | Some i -> String.prefix s i
  in
  let golden = unwrap_pform ~named golden in
  (* A pform INSIDE the name goes the other way, and is cut before the basename is taken: a
     `%{read:config/…}` carries a path, so taking the basename first would leave the CONFIG file's
     name as the stem. *)
  let stem = cut_at (Stdlib.Filename.basename (cut_at golden ~on:"%{")) ~on:"." in
  let stem = Option.value (String.chop_suffix stem ~suffix:"_expected") ~default:stem in
  String.rstrip stem ~drop:(fun c -> Char.equal c '-' || Char.equal c '_')

let is_golden_diff stanza =
  match stanza with
  | Sexp.List (Sexp.Atom "rule" :: _) ->
      Option.value_map (Scan.field stanza "action") ~default:false ~f:(fun args ->
          List.exists args ~f:is_diff_action)
  | _ -> false

(* gh-ocannl-1104: the aliases of the golden-diff rules that judge what an executable WRITES -- the
   `(rule (target x.actual) … (run %{dep:x.exe}))` plus `(rule (alias runtest-x) (action (diff
   x.expected x.actual)))` shape, where the rule running the program has no alias of its own and the
   one that fails is the diff. Same directory only: a target is named relative to its rule. The
   policy family credits an executable with these, so a program run as a test that way is a member
   rather than a program the derivation cannot see. *)
let judges_of_runner file_stanzas (runner_subdir, runner) =
  List.concat_map (targets_of runner) ~f:(fun target ->
      List.concat_map file_stanzas ~f:(fun (subdir, judge) ->
          if
            String.equal subdir runner_subdir && is_golden_diff judge
            && Option.value_map (Scan.field judge "action") ~default:false ~f:(fun args ->
                List.exists args ~f:(diffs_file ~named:(named_deps judge) target))
          then
            List.filter_map (aliases_of judge) ~f:(fun alias ->
                Option.some_if (not (List.mem suites alias ~equal:String.equal)) (subdir, alias))
          else []))

let diff_judge_aliases file_stanzas ~identities =
  List.filter file_stanzas ~f:(runs_identity ~identities)
  |> List.concat_map ~f:(judges_of_runner file_stanzas)
  |> List.dedup_and_sort ~compare:Poly.compare

let routine_logging_key = "debug_log_from_routines"
let routine_logging_prefixes = Utils.cmdline_var_prefixes routine_logging_key
let routine_logging_arg_value = Utils.cmdline_arg_value routine_logging_key

let enables_flag value =
  Option.equal String.equal (Utils.canonical_config_value Flag value) (Some "true")

let enables_logging_arg argument =
  Option.exists (routine_logging_arg_value argument) ~f:enables_flag

let rec enables_logging_in_action = function
  | Sexp.List (Sexp.Atom ("run" | "dynamic-run") :: _program :: args) ->
      List.exists args ~f:(function
        | Sexp.Atom argument -> enables_logging_arg argument
        | Sexp.List _ -> false)
  | Sexp.List [ Sexp.Atom "setenv"; Sexp.Atom name; Sexp.Atom value; action ]
    when Poly.equal (Utils.classify_env_var name) (Utils.Env_config_key routine_logging_key) ->
      (enables_flag value && not (List.is_empty (Scan.commands_in action)))
      || enables_logging_in_action action
  | Sexp.List children -> List.exists children ~f:enables_logging_in_action
  | Sexp.Atom _ -> false

let logging_action stanza =
  match (Scan.field stanza "action", stanza) with
  | Some actions, _ -> List.exists actions ~f:enables_logging_in_action
  | None, Sexp.List [ Sexp.Atom "rule"; action ] -> enables_logging_in_action action
  | None, _ -> false

module Routine_logging_source = struct
  open Ppxlib
  module Scope = Test_scan.Lexical_scope

  type arg_slot = Positional of int | Labelled_arg of string

  let equal_arg_slot a b =
    match (a, b) with
    | Positional i, Positional j -> Int.equal i j
    | Labelled_arg a, Labelled_arg b -> String.equal a b
    | Positional _, Labelled_arg _ | Labelled_arg _, Positional _ -> false

  type proj_step = Nth of int | Drop of int | Rev | Any

  let equal_proj_step a b =
    match (a, b) with
    | Nth i, Nth j | Drop i, Drop j -> Int.equal i j
    | Rev, Rev | Any, Any -> true
    | _ -> false

  type slot_proj = proj_step list

  let whole_proj : slot_proj = []
  let equal_slot_proj = List.equal equal_proj_step

  type slot_binding = arg_slot * slot_proj

  let equal_slot_binding (s1, p1) (s2, p2) = equal_arg_slot s1 s2 && equal_slot_proj p1 p2

  type param_slot = { owner : int; slot : arg_slot; proj : slot_proj }

  let equal_param_slot a b =
    Int.equal a.owner b.owner && equal_arg_slot a.slot b.slot && equal_slot_proj a.proj b.proj

  type arg_flow = { carries_flag : bool; params : param_slot list }

  let empty_flow = { carries_flag = false; params = [] }
  let add_param params p = if List.mem params p ~equal:equal_param_slot then params else p :: params

  let union_flow a b =
    {
      carries_flag = a.carries_flag || b.carries_flag;
      params = List.fold b.params ~init:a.params ~f:add_param;
    }

  let flow_nonempty flow = flow.carries_flag || not (List.is_empty flow.params)

  let append_step proj step =
    match step with
    | Drop 0 -> Some proj
    | _ -> (
        match List.rev proj with
        | [] -> Some [ step ]
        | Any :: _ | Nth _ :: _ -> Some proj
        | Drop a :: rev_init -> (
            match step with
            | Drop b -> Some (List.rev (Drop (a + b) :: rev_init))
            | Nth b -> Some (List.rev (Nth (a + b) :: rev_init))
            | Rev | Any -> Some (proj @ [ step ]))
        | Rev :: rev_init -> (
            match step with
            | Rev -> Some (List.rev rev_init)
            | Nth _ | Drop _ | Any -> Some (proj @ [ step ])))

  let compose_proj outer inner =
    List.fold inner ~init:(Some outer) ~f:(fun acc step ->
        Option.bind acc ~f:(fun proj -> append_step proj step))

  let shift_flow delta flow =
    {
      carries_flag = flow.carries_flag;
      params =
        List.filter_map flow.params ~f:(fun p ->
            Option.map (compose_proj p.proj delta) ~f:(fun proj -> { p with proj }));
    }

  type list_shape = { prefix : arg_flow list; tail : arg_flow; closed : bool }

  let empty_list_shape = { prefix = []; tail = empty_flow; closed = true }
  let opaque_shape flow = { prefix = []; tail = flow; closed = false }
  let whole_flow { prefix; tail; _ } = List.fold prefix ~init:tail ~f:union_flow
  let shape_nonempty shape = flow_nonempty (whole_flow shape)
  let cons_shape hd tl = { prefix = hd :: tl.prefix; tail = tl.tail; closed = tl.closed }

  let apply_step_shape step ({ prefix; tail; closed } as shape) =
    let prefix_len = List.length prefix in
    match step with
    | Drop 0 -> shape
    | Drop n ->
        if n <= prefix_len then { prefix = List.drop prefix n; tail; closed }
        else if closed then empty_list_shape
        else { prefix = []; tail = shift_flow [ Drop (n - prefix_len) ] tail; closed = false }
    | Nth n ->
        if n < prefix_len then opaque_shape (List.nth_exn prefix n)
        else if closed then opaque_shape empty_flow
        else opaque_shape (shift_flow [ Nth (n - prefix_len) ] tail)
    | Rev ->
        if closed then { prefix = List.rev prefix; tail = empty_flow; closed = true }
        else if List.is_empty prefix then opaque_shape (shift_flow [ Rev ] tail)
        else opaque_shape (shift_flow [ Any ] (whole_flow shape))
    | Any -> opaque_shape (shift_flow [ Any ] (whole_flow shape))

  let project_shape proj shape =
    whole_flow (List.fold proj ~init:shape ~f:(fun acc step -> apply_step_shape step acc))

  let rev_shape s = apply_step_shape Rev s
  let head_flow_of_shape s = project_shape [ Nth 0 ] s
  let tail_shape_of_shape s = apply_step_shape (Drop 1) s

  let union_shape a b =
    let len_a = List.length a.prefix and len_b = List.length b.prefix in
    if a.closed && b.closed then
      let rec zip_pad p1 p2 =
        match (p1, p2) with
        | h1 :: t1, h2 :: t2 -> union_flow h1 h2 :: zip_pad t1 t2
        | rem, [] | [], rem -> rem
      in
      { prefix = zip_pad a.prefix b.prefix; tail = empty_flow; closed = Int.equal len_a len_b }
    else
      let rec zip p1 p2 =
        match (p1, p2) with
        | h1 :: t1, h2 :: t2 ->
            let p, extra = zip t1 t2 in
            (union_flow h1 h2 :: p, extra)
        | rem, [] | [], rem ->
            ( [],
              List.fold rem ~init:empty_flow ~f:(fun acc f -> union_flow acc (shift_flow [ Any ] f))
            )
      in
      let prefix, extra = zip a.prefix b.prefix in
      let tail_a = if len_a > len_b then shift_flow [ Any ] a.tail else a.tail in
      let tail_b = if len_b > len_a then shift_flow [ Any ] b.tail else b.tail in
      { prefix; tail = union_flow (union_flow tail_a tail_b) extra; closed = false }

  let append_shape a b =
    if a.closed then { prefix = a.prefix @ b.prefix; tail = b.tail; closed = b.closed }
    else if b.closed && List.is_empty b.prefix then a
    else
      {
        prefix = a.prefix;
        tail = union_flow (shift_flow [ Any ] a.tail) (shift_flow [ Any ] (whole_flow b));
        closed = false;
      }

  type debug_logs_state = Unset | Enabled | Disabled

  type supplied_arg =
    | Supplied_shape of list_shape
    | Supplied_default
    | Supplied_optional_or_default of list_shape

  type subprocess_spec = {
    owner : int;
    slots : slot_binding list;
    pos_arity : int;
    pos_consumed : int;
    req_labels : string list;
    opt_defaults : (string * list_shape) list;
    supplied : (arg_slot * supplied_arg) list;
  }

  let launcher ~pos_arity ~argv_pos =
    {
      owner = 0;
      slots = [ (Positional argv_pos, whole_proj) ];
      pos_arity;
      pos_consumed = 0;
      req_labels = [];
      opt_defaults = [];
      supplied = [];
    }

  type combinator_kind =
    | Comb_id
    | Comb_rev
    | Comb_concat
    | Comb_filter_opt
    | Comb_cons
    | Comb_cons_hd of arg_flow
    | Comb_append
    | Comb_append_lhs of list_shape
    | Comb_rev_append
    | Comb_rev_append_lhs of list_shape

  type option_shape = Opt_none | Opt_some of list_shape | Opt_maybe of list_shape

  let union_option_shape a b =
    match (a, b) with
    | Opt_none, Opt_none -> Opt_none
    | Opt_some s1, Opt_some s2 -> Opt_some (union_shape s1 s2)
    | Opt_none, (Opt_some s | Opt_maybe s) | (Opt_some s | Opt_maybe s), Opt_none -> Opt_maybe s
    | (Opt_some s1 | Opt_maybe s1), (Opt_some s2 | Opt_maybe s2) -> Opt_maybe (union_shape s1 s2)

  type value_denotes =
    | Val_other
    | Val_enable_all_debugs of debug_logs_state
    | Val_flow of list_shape
    | Val_option of option_shape
    | Val_subprocess of subprocess_spec
    | Val_pipe_right
    | Val_pipe_left
    | Val_arg_combinator of combinator_kind
    | Val_string_concat

  type module_denotes =
    | Exports of { mods : module_denotes Map.M(String).t; vals : value_denotes Map.M(String).t }
    | May_be_hidden of module_denotes

  let empty_exports = Exports { mods = Map.empty (module String); vals = Map.empty (module String) }

  let words text =
    String.split_on_chars text ~on:[ ' '; '\n'; '\t' ] |> List.filter ~f:(Fn.non String.is_empty)

  let mod_of_lists ~shadowed_mods ~shadowed_vals ?(mods = []) ?(vals = []) () =
    let mods_map =
      List.fold shadowed_mods
        ~init:(Map.empty (module String))
        ~f:(fun acc name -> Map.set acc ~key:name ~data:empty_exports)
    in
    let mods_map =
      List.fold mods ~init:mods_map ~f:(fun acc (key, data) ->
          if not (Map.mem acc key) then
            failwith ("Routine_logging_source: unshadowed submodule " ^ key);
          Map.set acc ~key ~data)
    in
    let vals_map =
      List.fold shadowed_vals
        ~init:(Map.empty (module String))
        ~f:(fun acc name -> Map.set acc ~key:name ~data:Val_other)
    in
    let vals_map =
      List.fold vals ~init:vals_map ~f:(fun acc (key, data) ->
          if not (Map.mem acc key) then failwith ("Routine_logging_source: unshadowed value " ^ key);
          Map.set acc ~key ~data)
    in
    Exports { mods = mods_map; vals = vals_map }

  let mod_of ?(shadowed_mods = "") ?(shadowed_vals = "") ?(mods = []) ?(vals = []) () =
    mod_of_lists ~shadowed_mods:(words shadowed_mods) ~shadowed_vals:(words shadowed_vals) ~mods
      ~vals ()

  type export_names = { val_names : string list; mod_names : string list }

  type repo_exports = {
    fresh_process : export_names;
    ocannl : export_names;
    train : export_names;
    cdsl : export_names;
  }

  let fresh_process_interface_file = "test/support/fresh_process.mli"
  let ocannl_module_file = "lib/ocannl.ml"
  let train_interface_file = "lib/train.mli"

  let minimal_repo_exports =
    {
      fresh_process = { val_names = [ "run" ]; mod_names = [] };
      ocannl = { val_names = []; mod_names = [ "Train" ] };
      train = { val_names = []; mod_names = [ "CDSL" ] };
      cdsl = { val_names = [ "enable_all_debugs" ]; mod_names = [] };
    }

  let rec signature_exports items =
    List.fold items
      ~init:(Ok ({ val_names = []; mod_names = [] }, []))
      ~f:(fun acc item ->
        match acc with
        | Error _ as err -> err
        | Ok (exports, submods) -> (
            match item.psig_desc with
            | Psig_value { pval_name = { txt; _ }; _ } ->
                Ok ({ exports with val_names = txt :: exports.val_names }, submods)
            | Psig_module { pmd_name = { txt = Some name; _ }; pmd_type; _ } -> (
                let exports = { exports with mod_names = name :: exports.mod_names } in
                match pmd_type.pmty_desc with
                | Pmty_signature sub_items -> (
                    match signature_exports sub_items with
                    | Error _ as err -> err
                    | Ok (sub_exports, _) -> Ok (exports, (name, sub_exports) :: submods))
                | _ -> Ok (exports, submods))
            | Psig_recmodule decls ->
                List.fold decls
                  ~init:(Ok (exports, submods))
                  ~f:(fun acc decl ->
                    match acc with
                    | Error _ as err -> err
                    | Ok (exports, submods) -> (
                        match decl.pmd_name.txt with
                        | None -> Ok (exports, submods)
                        | Some name -> (
                            let exports = { exports with mod_names = name :: exports.mod_names } in
                            match decl.pmd_type.pmty_desc with
                            | Pmty_signature sub_items -> (
                                match signature_exports sub_items with
                                | Error _ as err -> err
                                | Ok (sub_exports, _) -> Ok (exports, (name, sub_exports) :: submods)
                                )
                            | _ -> Ok (exports, submods))))
            | Psig_include _ -> Error "unsupported top-level include in interface"
            | _ -> Ok (exports, submods)))

  let signature_exports_of_text text =
    try signature_exports (Parse.interface (Stdlib.Lexing.from_string text))
    with exn -> Error (Exn.to_string exn)

  let structure_exports_of_text text =
    try
      List.fold (Sources.structure_of text)
        ~init:(Ok { val_names = []; mod_names = [] })
        ~f:(fun acc item ->
          match acc with
          | Error _ as err -> err
          | Ok exports -> (
              match item.pstr_desc with
              | Pstr_value (_, bindings) ->
                  let names = Scope.pattern_vars (List.map bindings ~f:(fun b -> b.pvb_pat)) in
                  Ok { exports with val_names = names @ exports.val_names }
              | Pstr_module { pmb_name = { txt = Some name; _ }; _ } ->
                  Ok { exports with mod_names = name :: exports.mod_names }
              | Pstr_recmodule bindings ->
                  let names = List.filter_map bindings ~f:(fun b -> b.pmb_name.txt) in
                  Ok { exports with mod_names = names @ exports.mod_names }
              | Pstr_include _ -> Error "unsupported top-level include in module structure"
              | _ -> Ok exports))
    with exn -> Error (Exn.to_string exn)

  let repo_exports_of_texts ~fresh_process_mli ~ocannl_ml ~train_mli =
    match signature_exports_of_text fresh_process_mli with
    | Error why -> Error (Printf.sprintf "%s: %s" fresh_process_interface_file why)
    | Ok (fresh_process, _) -> (
        match structure_exports_of_text ocannl_ml with
        | Error why -> Error (Printf.sprintf "%s: %s" ocannl_module_file why)
        | Ok ocannl -> (
            match signature_exports_of_text train_mli with
            | Error why -> Error (Printf.sprintf "%s: %s" train_interface_file why)
            | Ok (train, submods) -> (
                match List.Assoc.find submods "CDSL" ~equal:String.equal with
                | None ->
                    Error (Printf.sprintf "%s: missing module CDSL signature" train_interface_file)
                | Some cdsl -> Ok { fresh_process; ocannl; train; cdsl })))

  let repo_exports_of_files ~fresh_process_path ~ocannl_path ~train_path =
    try
      repo_exports_of_texts
        ~fresh_process_mli:(In_channel.read_all fresh_process_path)
        ~ocannl_ml:(In_channel.read_all ocannl_path) ~train_mli:(In_channel.read_all train_path)
    with exn -> Error (Exn.to_string exn)

  let repo_exports_of_root root =
    repo_exports_of_files
      ~fresh_process_path:(Stdlib.Filename.concat root fresh_process_interface_file)
      ~ocannl_path:(Stdlib.Filename.concat root ocannl_module_file)
      ~train_path:(Stdlib.Filename.concat root train_interface_file)

  let unix_argv_launchers =
    [
      ("create_process", 5);
      ("create_process_env", 6);
      ("open_process_args", 2);
      ("open_process_args_in", 2);
      ("open_process_args_out", 2);
      ("open_process_args_full", 3);
      ("execv", 2);
      ("execve", 3);
      ("execvp", 2);
      ("execvpe", 3);
    ]

  let mod_unix =
    mod_of ~shadowed_mods:"LargeFile"
      ~shadowed_vals:
        "_exit accept access alarm bind chdir chmod chown chroot clear_close_on_exec \
         clear_nonblock close close_process close_process_full close_process_in close_process_out \
         closedir connect create_process create_process_env descr_of_in_channel \
         descr_of_out_channel domain_of_sockaddr dup dup2 environment error_message \
         establish_server execv execve execvp execvpe fchmod fchown fork fstat fsync ftruncate \
         getaddrinfo getcwd getegid getenv geteuid getgid getgrgid getgrnam getgroups \
         gethostbyaddr gethostbyname gethostname getitimer getlogin getnameinfo getpeername getpid \
         getppid getprotobyname getprotobynumber getpwnam getpwuid getservbyname getservbyport \
         getsockname getsockopt getsockopt_error getsockopt_float getsockopt_int getsockopt_optint \
         gettimeofday getuid gmtime handle_unix_error has_symlink in_channel_of_descr \
         inet6_addr_any inet6_addr_loopback inet_addr_any inet_addr_loopback inet_addr_of_string \
         initgroups is_inet6_addr isatty kill link listen localtime lockf lseek lstat map_file \
         mkdir mkfifo mktime nice open_connection open_process open_process_args \
         open_process_args_full open_process_args_in open_process_args_out open_process_full \
         open_process_in open_process_out opendir openfile out_channel_of_descr pause pipe \
         process_full_pid process_in_pid process_out_pid process_pid putenv read read_bigarray \
         readdir readlink realpath recv recvfrom rename rewinddir rmdir select send send_substring \
         sendto sendto_substring set_close_on_exec set_nonblock setgid setgroups setitimer setsid \
         setsockopt setsockopt_float setsockopt_int setsockopt_optint setuid shutdown \
         shutdown_connection sigpending sigprocmask sigsuspend sigwait single_write \
         single_write_bigarray single_write_substring sleep sleepf socket socketpair stat stderr \
         stdin stdout string_of_inet_addr symlink system tcdrain tcflow tcflush tcgetattr \
         tcsendbreak tcsetattr time times truncate umask unlink unsafe_environment unsafe_getenv \
         unsetenv utimes wait waitpid write write_bigarray write_substring"
      ~vals:
        (List.map unix_argv_launchers ~f:(fun (name, pos_arity) ->
             (name, Val_subprocess (launcher ~pos_arity ~argv_pos:1))))
      ()

  let stdlib_list_combinator_vals =
    [
      ("append", Val_arg_combinator Comb_append);
      ("concat", Val_arg_combinator Comb_concat);
      ("flatten", Val_arg_combinator Comb_concat);
      ("rev_append", Val_arg_combinator Comb_rev_append);
      ("cons", Val_arg_combinator Comb_cons);
      ("rev", Val_arg_combinator Comb_rev);
    ]

  let base_list_combinator_vals =
    [
      ("append", Val_arg_combinator Comb_append);
      ("concat", Val_arg_combinator Comb_concat);
      ("rev_append", Val_arg_combinator Comb_rev_append);
      ("cons", Val_arg_combinator Comb_cons);
      ("filter_opt", Val_arg_combinator Comb_filter_opt);
      ("rev", Val_arg_combinator Comb_rev);
    ]

  let array_combinator_vals =
    [
      ("of_list", Val_arg_combinator Comb_id);
      ("append", Val_arg_combinator Comb_append);
      ("concat", Val_arg_combinator Comb_concat);
      ("to_list", Val_arg_combinator Comb_id);
    ]

  let mod_stdlib_list =
    mod_of
      ~shadowed_vals:
        "append assoc assoc_opt assq assq_opt combine compare compare_length_with compare_lengths \
         concat concat_map cons drop drop_while equal exists exists2 fast_sort filter filter_map \
         filter_mapi filteri find find_all find_index find_map find_mapi find_opt flatten \
         fold_left fold_left2 fold_left_map fold_right fold_right2 for_all for_all2 hd init \
         is_empty iter iter2 iteri length map map2 mapi mem mem_assoc mem_assq memq merge nth \
         nth_opt of_seq partition partition_map remove_assoc remove_assq rev rev_append rev_map \
         rev_map2 singleton sort sort_uniq split split_map stable_sort take take_while tl to_seq"
      ~vals:stdlib_list_combinator_vals ()

  let mod_base_list =
    mod_of ~shadowed_mods:"Assoc Cartesian_product Infix Let_syntax Monad_infix Or_unequal_lengths"
      ~shadowed_vals:
        ">>= >>| all all_equal all_unit append bind cartesian_product chunks_of compare \
         compare__local concat concat_map concat_mapi concat_no_order cons contains_dup count \
         counti dedup_and_sort drop drop_last drop_last_exn drop_while equal equal__local exists \
         exists2 exists2_exn existsi filter filter_map filter_mapi filter_opt filteri find \
         find_a_dup find_all_dups find_consecutive_duplicate find_exn find_map find_map_exn \
         find_mapi find_mapi_exn findi findi_exn fold fold2 fold2_exn fold_left fold_map fold_mapi \
         fold_result fold_right fold_right2 fold_right2_exn fold_until foldi folding_map \
         folding_mapi for_all for_all2 for_all2_exn for_alli globalize group groupi hash_fold_t hd \
         hd_exn ignore_m init intersperse invariant is_empty is_prefix is_sorted \
         is_sorted_strictly is_suffix iter iter2 iter2_exn iteri join last last_exn length map \
         map2 map2_exn map3 map3_exn mapi max_elt mem merge min_elt nth nth_exn of_array of_list \
         partition3_map partition_map partition_result partition_tf permute random_element \
         random_element_exn range range' reduce reduce_balanced reduce_balanced_exn reduce_exn \
         remove_consecutive_duplicates return rev rev_append rev_filter rev_filter_map \
         rev_filter_mapi rev_map rev_map2 rev_map2_exn rev_map3 rev_map3_exn rev_map_append \
         rev_mapi sexp_of_t singleton sort sort_and_group split_n split_while stable_dedup \
         stable_sort sub sum t_of_sexp t_sexp_grammar take take_while tl tl_exn to_array to_list \
         transpose transpose_exn unordered_append unzip unzip3 zip zip_exn"
      ~vals:base_list_combinator_vals ()

  let mod_stdlib_array =
    mod_of ~shadowed_mods:"Floatarray"
      ~shadowed_vals:
        "append blit combine compare concat copy create_float equal exists exists2 fast_sort fill \
         find_index find_map find_mapi find_opt fold_left fold_left_map fold_right for_all \
         for_all2 get init init_matrix iter iter2 iteri length make make_matrix map map2 \
         map_inplace mapi mapi_inplace mem memq of_list of_seq set shuffle sort split stable_sort \
         stable_sort_sub sub to_list to_seq to_seqi unsafe_get unsafe_set"
      ~vals:array_combinator_vals ()

  let mod_base_array =
    mod_of ~shadowed_mods:"Private"
      ~shadowed_vals:
        "append binary_search binary_search_segmented blit blito cartesian_product compare \
         compare__local concat concat_map concat_mapi copy copy_matrix count counti create \
         create_float_uninitialized create_local equal equal__local exists exists2_exn existsi \
         fill filter filter_map filter_mapi filter_opt filteri find find_consecutive_duplicate \
         find_exn find_map find_map_exn find_mapi find_mapi_exn findi findi_exn fold fold2_exn \
         fold_map fold_mapi fold_result fold_right fold_until foldi folding_map folding_mapi \
         for_all for_all2_exn for_alli get globalize init invariant is_empty is_sorted \
         is_sorted_strictly iter iter2_exn iteri last length make_matrix map map2_exn map_inplace \
         mapi max_elt max_length mem merge min_elt of_array of_list of_list_map of_list_mapi \
         of_list_rev of_list_rev_map of_list_rev_mapi partition_map partition_tf partitioni_tf \
         permute random_element random_element_exn reduce reduce_exn rev rev_inplace set sexp_of_t \
         sort sorted_copy stable_sort sub subo sum swap t_of_sexp t_sexp_grammar to_array to_list \
         to_sequence to_sequence_mutable transpose transpose_exn unsafe_blit unsafe_get unsafe_set \
         unzip zip zip_exn"
      ~vals:array_combinator_vals ()

  let std_vals =
    [
      ("|>", Val_pipe_right);
      ("@@", Val_pipe_left);
      ("@", Val_arg_combinator Comb_append);
      ("^", Val_string_concat);
    ]

  let stdlib_shadowed_mods =
    "Arg Array ArrayLabels Atomic Bigarray Bool Buffer Bytes BytesLabels Callback Char Complex \
     Condition Digest Domain Dynarray Effect Either Ephemeron Filename Float Format Fun Gc Hashtbl \
     Iarray In_channel Int Int32 Int64 LargeFile Lazy Lexing List ListLabels Map Marshal \
     MoreLabels Mutex Nativeint Obj Oo Option Out_channel Pair Parsing Pqueue Printexc Printf \
     Queue Random Repr Result Scanf Semaphore Seq Set Stack StdLabels String StringLabels Sys Type \
     Uchar Unit Weak"

  let stdlib_shadowed_vals =
    "! != && * ** *. + +. - -. / /. := < <= <> = == > >= @ @@ ^ ^^ __FILE__ __FUNCTION__ \
     __LINE_OF__ __LINE__ __LOC_OF__ __LOC__ __MODULE__ __POS_OF__ __POS__ abs abs_float acos \
     acosh asin asinh asr at_exit atan atan2 atanh bool_of_string bool_of_string_opt ceil \
     char_of_int classify_float close_in close_in_noerr close_out close_out_noerr compare copysign \
     cos cosh decr do_at_exit do_domain_local_at_exit epsilon_float exit exp expm1 failwith float \
     float_of_int float_of_string float_of_string_opt floor flush flush_all format_of_string frexp \
     fst hypot ignore in_channel_length incr infinity input input_binary_int input_byte input_char \
     input_line input_value int_of_char int_of_float int_of_string int_of_string_opt invalid_arg \
     land ldexp lnot log log10 log1p lor lsl lsr lxor max max_float max_int min min_float min_int \
     mod mod_float modf nan neg_infinity not open_in open_in_bin open_in_gen open_out open_out_bin \
     open_out_gen out_channel_length output output_binary_int output_byte output_bytes output_char \
     output_string output_substring output_value pos_in pos_out pred prerr_bytes prerr_char \
     prerr_endline prerr_float prerr_int prerr_newline prerr_string print_bytes print_char \
     print_endline print_float print_int print_newline print_string raise raise_notrace read_float \
     read_float_opt read_int read_int_opt read_line really_input really_input_string ref seek_in \
     seek_out set_binary_mode_in set_binary_mode_out sin sinh snd sqrt stderr stdin stdout \
     string_of_bool string_of_float string_of_format string_of_int succ tan tanh truncate \
     unsafe_really_input valid_float_lexem |> || ~+ ~+. ~- ~-."

  let mod_stdlib =
    mod_of ~shadowed_mods:stdlib_shadowed_mods ~shadowed_vals:stdlib_shadowed_vals
      ~mods:[ ("List", mod_stdlib_list); ("Array", mod_stdlib_array) ]
      ~vals:std_vals ()

  let mod_base =
    mod_of
      ~shadowed_mods:
        (stdlib_shadowed_mods
       ^ " Applicative Avltree Backtrace Binary_search Binary_searchable Blit Caml Comparable \
          Comparator Comparisons Container Continue_or_stop Dictionary_immutable \
          Dictionary_mutable Equal Error Exn Export Exported_for_specific_uses Field Floatable Fn \
          Formatter Hash Hash_set Hashable Hasher Identifiable Indexed_container Info Int63 \
          Int_conversions Int_math Intable Invariant Linked_queue Maybe_bound Monad Nothing \
          Option_array Or_error Ordered_collection_common Ordering Poly Pretty_printer Ref \
          Sequence Sexp Sexpable Sign Sign_or_nan Source_code_position Staged Stringable T \
          Type_equal Uniform_array Variant With_return Word_size")
      ~shadowed_vals:
        (stdlib_shadowed_vals
       ^ " % %. **. /% // array_of_sexp array_sexp_grammar ascending bool_of_sexp \
          bool_sexp_grammar bytes_of_sexp bytes_sexp_grammar char_of_sexp char_sexp_grammar \
          compare__local compare_array compare_array__local compare_bool compare_bool__local \
          compare_bytes compare_bytes__local compare_char compare_char__local compare_float \
          compare_float__local compare_int compare_int32 compare_int32__local compare_int64 \
          compare_int64__local compare_int__local compare_list compare_list__local \
          compare_nativeint compare_nativeint__local compare_option compare_option__local \
          compare_ref compare_ref__local compare_string compare_string__local compare_unit \
          compare_unit__local descending equal equal__local equal_array equal_array__local \
          equal_bool equal_bool__local equal_bytes equal_bytes__local equal_char equal_char__local \
          equal_float equal_float__local equal_int equal_int32 equal_int32__local equal_int64 \
          equal_int64__local equal_int__local equal_list equal_list__local equal_nativeint \
          equal_nativeint__local equal_option equal_option__local equal_ref equal_ref__local \
          equal_string equal_string__local equal_unit equal_unit__local float_of_sexp \
          float_sexp_grammar force globalize_array globalize_bool globalize_bytes globalize_char \
          globalize_float globalize_int globalize_int32 globalize_int64 globalize_list \
          globalize_nativeint globalize_option globalize_ref globalize_string globalize_unit \
          hash_bool hash_char hash_float hash_fold_bool hash_fold_char hash_fold_float \
          hash_fold_int hash_fold_int32 hash_fold_int64 hash_fold_list hash_fold_nativeint \
          hash_fold_option hash_fold_string hash_fold_unit hash_int hash_int32 hash_int64 \
          hash_nativeint hash_string hash_unit int32_of_sexp int32_sexp_grammar int64_of_sexp \
          int64_sexp_grammar int_of_sexp int_sexp_grammar list_of_sexp list_sexp_grammar \
          nativeint_of_sexp nativeint_sexp_grammar neg option_of_sexp option_sexp_grammar \
          phys_equal raise_s ref_of_sexp ref_sexp_grammar sexp_of_array sexp_of_bool sexp_of_bytes \
          sexp_of_char sexp_of_exn sexp_of_float sexp_of_int sexp_of_int32 sexp_of_int64 \
          sexp_of_list sexp_of_nativeint sexp_of_option sexp_of_ref sexp_of_string sexp_of_unit \
          string_of_sexp string_sexp_grammar unit_of_sexp unit_sexp_grammar zero")
      ~mods:[ ("List", mod_base_list); ("Array", mod_base_array) ]
      ~vals:std_vals ()

  let initial_env_of_repo_exports repo_exports =
    let mod_cdsl =
      mod_of_lists ~shadowed_mods:repo_exports.cdsl.mod_names
        ~shadowed_vals:repo_exports.cdsl.val_names
        ~vals:[ ("enable_all_debugs", Val_enable_all_debugs Unset) ]
        ()
    in
    let mod_train =
      mod_of_lists ~shadowed_mods:repo_exports.train.mod_names
        ~shadowed_vals:repo_exports.train.val_names
        ~mods:[ ("CDSL", mod_cdsl) ]
        ()
    in
    let mod_ocannl =
      mod_of_lists ~shadowed_mods:repo_exports.ocannl.mod_names
        ~shadowed_vals:repo_exports.ocannl.val_names
        ~mods:[ ("Train", mod_train) ]
        ()
    in
    let mod_fresh_process =
      mod_of_lists ~shadowed_mods:repo_exports.fresh_process.mod_names
        ~shadowed_vals:repo_exports.fresh_process.val_names
        ~vals:[ ("run", Val_subprocess (launcher ~pos_arity:1 ~argv_pos:0)) ]
        ()
    in
    let modules =
      Map.of_alist_exn
        (module String)
        [
          ("Ocannl", mod_ocannl);
          ("Fresh_process", mod_fresh_process);
          ("Unix", mod_unix);
          ("Base", mod_base);
          ("Stdlib", mod_stdlib);
          ("List", mod_stdlib_list);
          ("Array", mod_stdlib_array);
        ]
    in
    { Scope.frames = []; modules }

  let initial_value = function
    | "|>" -> Val_pipe_right
    | "@@" -> Val_pipe_left
    | "@" -> Val_arg_combinator Comb_append
    | "^" -> Val_string_concat
    | _ -> Val_other

  let overlay base top = Map.merge_skewed base top ~combine:(fun ~key:_ _ later -> later)
  let rec unhide = function May_be_hidden m -> unhide m | Exports _ as m -> m

  let member m name =
    match unhide m with
    | Exports { mods; _ } -> Map.find mods name |> Option.value ~default:empty_exports
    | May_be_hidden _ -> assert false

  let value_member m name =
    match unhide m with
    | Exports { vals; _ } -> Map.find vals name |> Option.value ~default:Val_other
    | May_be_hidden _ -> assert false

  let rec visible signature m =
    match signature.pmty_desc with
    | Pmty_signature items -> (
        match unhide m with
        | Exports { mods; vals } ->
            let declared_mods, declared_vals, readable =
              List.fold items ~init:([], [], true) ~f:(fun (dm, dv, readable) item ->
                  match item.psig_desc with
                  | Psig_module { pmd_name = { txt = Some name; _ }; pmd_type; _ } ->
                      ((name, pmd_type) :: dm, dv, readable)
                  | Psig_recmodule ds ->
                      let added =
                        List.filter_map ds ~f:(fun d ->
                            Option.map d.pmd_name.txt ~f:(fun name -> (name, d.pmd_type)))
                      in
                      (added @ dm, dv, readable)
                  | Psig_value { pval_name = { txt = name; _ }; _ } -> (dm, name :: dv, readable)
                  | Psig_include _ -> (dm, dv, false)
                  | _ -> (dm, dv, readable))
            in
            let kept_mods =
              List.fold (List.rev declared_mods)
                ~init:(Map.empty (module String))
                ~f:(fun acc (name, mt) ->
                  let data =
                    Map.find mods name |> Option.value ~default:empty_exports |> visible mt
                  in
                  Map.set acc ~key:name ~data)
            in
            let kept_vals =
              List.fold (List.rev declared_vals)
                ~init:(Map.empty (module String))
                ~f:(fun acc name ->
                  let data = Map.find vals name |> Option.value ~default:Val_other in
                  Map.set acc ~key:name ~data)
            in
            if readable then Exports { mods = kept_mods; vals = kept_vals }
            else
              May_be_hidden
                (Exports { mods = overlay mods kept_mods; vals = overlay vals kept_vals })
        | May_be_hidden _ -> assert false)
    | _ -> May_be_hidden (unhide m)

  let open_module env = function
    | Exports { mods; vals } ->
        let env = { env with Scope.modules = overlay env.Scope.modules mods } in
        if Map.is_empty vals then env else Scope.push_frame env vals
    | May_be_hidden _ -> env

  let rec resolve_module_path env = function
    | Longident.Lident name ->
        Map.find env.Scope.modules name |> Option.value ~default:empty_exports
    | Ldot (parent, name) -> member (resolve_module_path env parent) name
    | Lapply _ -> empty_exports

  let resolve_value env = function
    | Longident.Lident name -> (
        match Scope.lookup env name with Some d -> d | None -> initial_value name)
    | Ldot (parent, name) -> value_member (resolve_module_path env parent) name
    | Lapply _ -> Val_other

  let rec unwrap_expr expr =
    match expr.pexp_desc with
    | Pexp_constraint (e, _) | Pexp_coerce (e, _, _) -> unwrap_expr e
    | _ -> expr

  let rec unwrap_pat pat =
    match pat.ppat_desc with Ppat_constraint (p, _) -> unwrap_pat p | _ -> pat

  let simple_pat_names pat =
    let rec collect acc p =
      match (unwrap_pat p).ppat_desc with
      | Ppat_var { txt; _ } -> Some (txt :: acc)
      | Ppat_alias (inner, { txt; _ }) -> collect (txt :: acc) inner
      | _ -> None
    in
    collect [] pat

  let is_static_false expr =
    match (unwrap_expr expr).pexp_desc with
    | Pexp_construct ({ txt = Lident "false"; _ }, None) -> true
    | _ -> false

  let is_static_disabled_optional expr =
    match (unwrap_expr expr).pexp_desc with
    | Pexp_construct ({ txt = Lident "None" | Ldot (Lident ("Stdlib" | "Base"), "None"); _ }, None)
      ->
        true
    | Pexp_construct
        ({ txt = Lident "Some" | Ldot (Lident ("Stdlib" | "Base"), "Some"); _ }, Some inner) ->
        is_static_false inner
    | _ -> false

  let enabling_debug_logs_arg = function
    | Asttypes.Labelled "debug_logs", arg -> not (is_static_false arg)
    | Asttypes.Optional "debug_logs", arg -> not (is_static_disabled_optional arg)
    | _ -> false

  let has_debug_logs_arg args =
    List.exists args ~f:(function
      | Asttypes.Labelled "debug_logs", _ | Asttypes.Optional "debug_logs", _ -> true
      | _ -> false)

  let advance_debug_logs_state state args =
    if List.exists args ~f:enabling_debug_logs_arg then Enabled
    else if has_debug_logs_arg args then Disabled
    else state

  let is_none_expr expr =
    match (unwrap_expr expr).pexp_desc with
    | Pexp_construct ({ txt = Lident "None" | Ldot (Lident ("Stdlib" | "Base"), "None"); _ }, None)
      ->
        true
    | _ -> false

  let unwrap_some_expr expr =
    match (unwrap_expr expr).pexp_desc with
    | Pexp_construct
        ({ txt = Lident "Some" | Ldot (Lident ("Stdlib" | "Base"), "Some"); _ }, Some inner) ->
        Some inner
    | _ -> None

  let rec literal_list_elements expr =
    match (unwrap_expr expr).pexp_desc with
    | Pexp_construct ({ txt = Lident "[]"; _ }, None) -> Some []
    | Pexp_construct ({ txt = Lident "::"; _ }, Some { pexp_desc = Pexp_tuple [ hd; tl ]; _ }) ->
        Option.map (literal_list_elements tl) ~f:(fun rest -> hd :: rest)
    | _ -> None

  let apply_subprocess ~shape_of ~option_shape_of spec args =
    let positional =
      List.filter_map args ~f:(function Asttypes.Nolabel, arg -> Some arg | _ -> None)
    in
    let labelled =
      List.filter_map args ~f:(function
        | Asttypes.Labelled name, arg -> Some (name, `Labelled arg)
        | Asttypes.Optional name, arg -> Some (name, `Optional arg)
        | Asttypes.Nolabel, _ -> None)
    in
    let supplied =
      List.foldi positional ~init:spec.supplied ~f:(fun i acc arg ->
          List.Assoc.add acc
            (Positional (spec.pos_consumed + i))
            (Supplied_shape (shape_of arg))
            ~equal:equal_arg_slot)
    in
    let supplied =
      List.fold labelled ~init:supplied ~f:(fun acc (name, arg) ->
          let value =
            match arg with
            | `Labelled e -> Supplied_shape (shape_of e)
            | `Optional e -> (
                match option_shape_of e with
                | Opt_none -> Supplied_default
                | Opt_some shape -> Supplied_shape shape
                | Opt_maybe shape -> Supplied_optional_or_default shape)
          in
          List.Assoc.add acc (Labelled_arg name) value ~equal:equal_arg_slot)
    in
    let pos_consumed = spec.pos_consumed + List.length positional in
    let supplied_labels = List.map labelled ~f:fst in
    let rem_labels =
      List.filter spec.req_labels ~f:(fun l -> not (List.mem supplied_labels l ~equal:String.equal))
    in
    if pos_consumed < spec.pos_arity || not (List.is_empty rem_labels) then
      `Partial { spec with pos_consumed; req_labels = rem_labels; supplied }
    else
      let rec resolve_slot visiting slot proj =
        let default_flow () =
          match slot with
          | Positional _ -> empty_flow
          | Labelled_arg name ->
              Option.value_map
                (List.Assoc.find spec.opt_defaults name ~equal:String.equal)
                ~default:empty_flow ~f:(resolve_shape visiting proj)
        in
        match List.Assoc.find supplied slot ~equal:equal_arg_slot with
        | Some (Supplied_shape shape) -> project_shape proj shape
        | Some Supplied_default | None -> default_flow ()
        | Some (Supplied_optional_or_default shape) ->
            union_flow (project_shape proj shape) (default_flow ())
      and resolve_shape visiting proj shape =
        let flow = project_shape proj shape in
        let own, outer = List.partition_tf flow.params ~f:(fun p -> Int.equal p.owner spec.owner) in
        let base = { carries_flag = flow.carries_flag; params = outer } in
        List.fold own ~init:base ~f:(fun acc p ->
            let key = (p.slot, p.proj) in
            if List.mem visiting key ~equal:equal_slot_binding then acc
            else union_flow acc (resolve_slot (key :: visiting) p.slot p.proj))
      in
      let flow =
        List.fold spec.slots ~init:empty_flow ~f:(fun acc (slot, proj) ->
            union_flow acc (resolve_slot [] slot proj))
      in
      `Launched flow

  let bind_patterns_other env patterns =
    let env = Scope.bind_values env (Scope.pattern_vars patterns) Val_other in
    {
      env with
      Scope.modules =
        List.fold (Scope.pattern_unpacks patterns) ~init:env.Scope.modules ~f:(fun mods name ->
            Map.set mods ~key:name ~data:empty_exports);
    }

  let rec collect_shape_bindings shape pat =
    match (unwrap_pat pat).ppat_desc with
    | Ppat_var { txt; _ } -> [ (txt, shape) ]
    | Ppat_alias (inner, { txt; _ }) -> (txt, shape) :: collect_shape_bindings shape inner
    | Ppat_construct ({ txt = Lident "::"; _ }, Some (_, { ppat_desc = Ppat_tuple [ hd; tl ]; _ }))
      ->
        collect_shape_bindings (opaque_shape (head_flow_of_shape shape)) hd
        @ collect_shape_bindings (tail_shape_of_shape shape) tl
    | Ppat_construct
        ({ txt = Lident "Some" | Ldot (Lident ("Stdlib" | "Base"), "Some"); _ }, Some (_, inner)) ->
        collect_shape_bindings shape inner
    | Ppat_or (p1, p2) ->
        let b1 = collect_shape_bindings shape p1 in
        let b2 = collect_shape_bindings shape p2 in
        List.fold b2 ~init:b1 ~f:(fun acc (name, s2) ->
            match List.Assoc.find acc name ~equal:String.equal with
            | None -> (name, s2) :: acc
            | Some s1 -> List.Assoc.add acc name (union_shape s1 s2) ~equal:String.equal)
    | _ -> []

  let bind_shape_pattern env shape pat =
    let env = bind_patterns_other env [ pat ] in
    List.fold (collect_shape_bindings shape pat) ~init:env ~f:(fun env (name, bound_shape) ->
        let den =
          if shape_nonempty bound_shape || bound_shape.closed then Val_flow bound_shape
          else Val_other
        in
        Scope.bind_values env [ name ] den)

  let bind_param_pattern env owner slot proj pat =
    bind_shape_pattern env
      (opaque_shape { carries_flag = false; params = [ { owner; slot; proj } ] })
      pat

  let bind_value_group env bindings denotes =
    let init =
      {
        env with
        Scope.modules =
          List.fold
            (Scope.pattern_unpacks (List.map bindings ~f:(fun b -> b.pvb_pat)))
            ~init:env.Scope.modules
            ~f:(fun mods name -> Map.set mods ~key:name ~data:empty_exports);
      }
    in
    List.fold2_exn bindings denotes ~init ~f:(fun env binding den ->
        Scope.bind_values env (Scope.pattern_vars [ binding.pvb_pat ]) den)

  let env_has_symbolic_params (env : (value_denotes, module_denotes) Scope.env) =
    let shape_has_params shape = not (List.is_empty (whole_flow shape).params) in
    List.exists env.Scope.frames ~f:(fun frame ->
        Map.exists frame ~f:(function
          | Val_flow shape | Val_option (Opt_some shape | Opt_maybe shape) -> shape_has_params shape
          | Val_subprocess spec ->
              List.exists spec.opt_defaults ~f:(fun (_, shape) -> shape_has_params shape)
              || List.exists spec.supplied ~f:(function
                | _, (Supplied_shape shape | Supplied_optional_or_default shape) ->
                    shape_has_params shape
                | _, Supplied_default -> false)
          | _ -> false))

  let enables ~initial_env content =
    let structure = Sources.structure_of content in
    let has_flag_literal =
      let seen = ref false in
      let scanner =
        object
          inherit Ast_traverse.iter as super

          method! expression e =
            if not !seen then (
              (match Sources.string_literal e with
              | Some s when enables_logging_arg s -> seen := true
              | _ -> ());
              if not !seen then super#expression e)
        end
      in
      scanner#structure structure;
      !seen
    in
    let next_owner = ref 0 in
    let fn_slots_cache = Hashtbl.Poly.create () in
    let rec flatten_apply env expr =
      match (unwrap_expr expr).pexp_desc with
      | Pexp_apply (op, [ (Nolabel, x); (Nolabel, f) ]) -> (
          match expr_denotes env op with
          | Val_pipe_right ->
              let fn, args = flatten_apply env f in
              (fn, args @ [ (Asttypes.Nolabel, x) ])
          | Val_pipe_left ->
              let fn, args = flatten_apply env x in
              (fn, args @ [ (Asttypes.Nolabel, f) ])
          | _ ->
              let fn, args = flatten_apply env op in
              (fn, args @ [ (Asttypes.Nolabel, x); (Asttypes.Nolabel, f) ]))
      | Pexp_apply (f, more_args) ->
          let fn, args = flatten_apply env f in
          (fn, args @ more_args)
      | _ -> (unwrap_expr expr, [])
    and module_of env me =
      match me.pmod_desc with
      | Pmod_ident { txt; _ } -> resolve_module_path env txt
      | Pmod_constraint (inner, signature) -> visible signature (module_of env inner)
      | Pmod_structure items -> struct_exports env items
      | _ -> empty_exports
    and struct_exports env items =
      let _, mods, vals =
        List.fold items
          ~init:(env, Map.empty (module String), Map.empty (module String))
          ~f:(fun (env, mods, vals) item ->
            match item.pstr_desc with
            | Pstr_value (rec_flag, bindings) ->
                let denotes = denotations_of env rec_flag bindings in
                let next_env = bind_value_group env bindings denotes in
                let vals =
                  List.fold2_exn bindings denotes ~init:vals ~f:(fun vals binding den ->
                      List.fold (Scope.pattern_vars [ binding.pvb_pat ]) ~init:vals
                        ~f:(fun vals name -> Map.set vals ~key:name ~data:den))
                in
                (next_env, mods, vals)
            | Pstr_primitive { pval_name = { txt = name; _ }; _ } ->
                ( Scope.bind_values env [ name ] Val_other,
                  mods,
                  Map.set vals ~key:name ~data:Val_other )
            | Pstr_module { pmb_name = { txt = Some name; _ }; pmb_expr; _ } ->
                let m = module_of env pmb_expr in
                ( { env with Scope.modules = Map.set env.Scope.modules ~key:name ~data:m },
                  Map.set mods ~key:name ~data:m,
                  vals )
            | Pstr_recmodule ds ->
                let names = List.filter_map ds ~f:(fun d -> d.pmb_name.txt) in
                let next_env =
                  {
                    env with
                    Scope.modules =
                      List.fold names ~init:env.Scope.modules ~f:(fun acc name ->
                          Map.set acc ~key:name ~data:empty_exports);
                  }
                in
                let mods =
                  List.fold names ~init:mods ~f:(fun acc name ->
                      Map.set acc ~key:name ~data:empty_exports)
                in
                (next_env, mods, vals)
            | Pstr_open { popen_expr; _ } -> (open_module env (module_of env popen_expr), mods, vals)
            | Pstr_include { pincl_mod; _ } -> (
                let m = module_of env pincl_mod in
                let next_env = open_module env m in
                match m with
                | Exports { mods = inc_mods; vals = inc_vals } ->
                    (next_env, overlay mods inc_mods, overlay vals inc_vals)
                | May_be_hidden _ -> (next_env, mods, vals))
            | _ -> (env, mods, vals))
      in
      Exports { mods; vals }
    and denotations_of env rec_flag bindings =
      let rhs_scope =
        match rec_flag with
        | Nonrecursive -> env
        | Recursive -> bind_patterns_other env (List.map bindings ~f:(fun b -> b.pvb_pat))
      in
      List.map bindings ~f:(fun binding ->
          match simple_pat_names binding.pvb_pat with
          | Some _ -> expr_denotes rhs_scope binding.pvb_expr
          | None -> Val_other)
    and concat_shape_of env arg =
      let elems_opt =
        match (unwrap_expr arg).pexp_desc with
        | Pexp_array elems -> Some elems
        | _ -> literal_list_elements arg
      in
      match elems_opt with
      | Some elems ->
          List.fold elems ~init:empty_list_shape ~f:(fun acc e ->
              append_shape acc (arg_shape_of env e))
      | None -> opaque_shape (shift_flow [ Any ] (arg_flow_of env arg))
    and filter_opt_shape_of env arg =
      match literal_list_elements arg with
      | None -> opaque_shape (shift_flow [ Any ] (arg_flow_of env arg))
      | Some elems ->
          let rec build prefix = function
            | [] -> { prefix = List.rev prefix; tail = empty_flow; closed = true }
            | e :: rest -> (
                match option_shape_of env e with
                | Opt_none -> build prefix rest
                | Opt_some shape -> build (whole_flow shape :: prefix) rest
                | Opt_maybe _ ->
                    let tail =
                      List.fold (e :: rest) ~init:empty_flow ~f:(fun acc x ->
                          union_flow acc (shift_flow [ Any ] (arg_flow_of env x)))
                    in
                    { prefix = List.rev prefix; tail; closed = false })
          in
          build [] elems
    and option_shape_of env expr =
      let expr = unwrap_expr expr in
      if is_none_expr expr then Opt_none
      else
        match unwrap_some_expr expr with
        | Some inner -> Opt_some (arg_shape_of env inner)
        | None -> (
            match expr.pexp_desc with
            | Pexp_ident { txt; _ } -> (
                match resolve_value env txt with
                | Val_option opt -> opt
                | Val_flow shape -> Opt_maybe shape
                | _ -> Opt_maybe (opaque_shape empty_flow))
            | Pexp_sequence (_, e2) -> option_shape_of env e2
            | Pexp_let (rec_flag, bindings, body) ->
                let denotes = denotations_of env rec_flag bindings in
                option_shape_of (bind_value_group env bindings denotes) body
            | Pexp_letmodule ({ txt = Some name; _ }, me, body) ->
                let env =
                  {
                    env with
                    Scope.modules = Map.set env.Scope.modules ~key:name ~data:(module_of env me);
                  }
                in
                option_shape_of env body
            | Pexp_open ({ popen_expr; _ }, body) ->
                option_shape_of (open_module env (module_of env popen_expr)) body
            | Pexp_ifthenelse (_, then_, Some else_) ->
                union_option_shape (option_shape_of env then_) (option_shape_of env else_)
            | Pexp_match (_, []) -> Opt_maybe (opaque_shape empty_flow)
            | Pexp_match (scrutinee, first :: rest) ->
                let case_opt c =
                  option_shape_of (bind_match_pattern env scrutinee c.pc_lhs) c.pc_rhs
                in
                List.fold rest ~init:(case_opt first) ~f:(fun acc c ->
                    union_option_shape acc (case_opt c))
            | Pexp_try (body, cases) ->
                List.fold cases ~init:(option_shape_of env body) ~f:(fun acc c ->
                    union_option_shape acc
                      (option_shape_of (bind_patterns_other env [ c.pc_lhs ]) c.pc_rhs))
            | _ -> Opt_maybe (arg_shape_of env expr))
    and bind_match_pattern env scrutinee pat =
      match simple_pat_names pat with
      | Some names ->
          let den = expr_denotes env scrutinee in
          Scope.bind_values (bind_patterns_other env [ pat ]) names den
      | None -> bind_shape_pattern env (arg_shape_of env scrutinee) pat
    and apply_combinator env kind args =
      let positional =
        List.filter_map args ~f:(function Asttypes.Nolabel, arg -> Some arg | _ -> None)
      in
      match (kind, positional) with
      | Comb_id, [] -> `Partial Comb_id
      | Comb_id, arg :: _ -> `Done (arg_shape_of env arg)
      | Comb_rev, [] -> `Partial Comb_rev
      | Comb_rev, arg :: _ -> `Done (rev_shape (arg_shape_of env arg))
      | Comb_concat, [] -> `Partial Comb_concat
      | Comb_concat, arg :: _ -> `Done (concat_shape_of env arg)
      | Comb_filter_opt, [] -> `Partial Comb_filter_opt
      | Comb_filter_opt, arg :: _ -> `Done (filter_opt_shape_of env arg)
      | Comb_cons, [] -> `Partial Comb_cons
      | Comb_cons, [ hd ] -> `Partial (Comb_cons_hd (arg_flow_of env hd))
      | Comb_cons, hd :: tl :: _ -> `Done (cons_shape (arg_flow_of env hd) (arg_shape_of env tl))
      | Comb_cons_hd hd_flow, [] -> `Partial (Comb_cons_hd hd_flow)
      | Comb_cons_hd hd_flow, tl :: _ -> `Done (cons_shape hd_flow (arg_shape_of env tl))
      | Comb_append, [] -> `Partial Comb_append
      | Comb_append, [ lhs ] -> `Partial (Comb_append_lhs (arg_shape_of env lhs))
      | Comb_append, lhs :: rhs :: _ ->
          `Done (append_shape (arg_shape_of env lhs) (arg_shape_of env rhs))
      | Comb_append_lhs lhs_shape, [] -> `Partial (Comb_append_lhs lhs_shape)
      | Comb_append_lhs lhs_shape, rhs :: _ -> `Done (append_shape lhs_shape (arg_shape_of env rhs))
      | Comb_rev_append, [] -> `Partial Comb_rev_append
      | Comb_rev_append, [ lhs ] -> `Partial (Comb_rev_append_lhs (arg_shape_of env lhs))
      | Comb_rev_append, lhs :: rhs :: _ ->
          `Done (append_shape (rev_shape (arg_shape_of env lhs)) (arg_shape_of env rhs))
      | Comb_rev_append_lhs lhs_shape, [] -> `Partial (Comb_rev_append_lhs lhs_shape)
      | Comb_rev_append_lhs lhs_shape, rhs :: _ ->
          `Done (append_shape (rev_shape lhs_shape) (arg_shape_of env rhs))
    and arg_shape_of env expr =
      let expr = unwrap_expr expr in
      match Sources.string_literal expr with
      | Some s -> opaque_shape { carries_flag = enables_logging_arg s; params = [] }
      | None -> (
          match expr.pexp_desc with
          | Pexp_ident { txt; _ } -> (
              match resolve_value env txt with
              | Val_flow shape | Val_option (Opt_some shape | Opt_maybe shape) -> shape
              | _ -> opaque_shape empty_flow)
          | Pexp_sequence (_, e2) -> arg_shape_of env e2
          | Pexp_let (rec_flag, bindings, body) ->
              let denotes = denotations_of env rec_flag bindings in
              arg_shape_of (bind_value_group env bindings denotes) body
          | Pexp_letmodule ({ txt = Some name; _ }, me, body) ->
              let env =
                {
                  env with
                  Scope.modules = Map.set env.Scope.modules ~key:name ~data:(module_of env me);
                }
              in
              arg_shape_of env body
          | Pexp_open ({ popen_expr; _ }, body) ->
              arg_shape_of (open_module env (module_of env popen_expr)) body
          | Pexp_ifthenelse (_, then_, else_) ->
              union_shape (arg_shape_of env then_)
                (Option.value_map else_ ~default:(opaque_shape empty_flow) ~f:(arg_shape_of env))
          | Pexp_match (_, []) -> opaque_shape empty_flow
          | Pexp_match (scrutinee, first :: rest) ->
              let case_shape c =
                arg_shape_of (bind_match_pattern env scrutinee c.pc_lhs) c.pc_rhs
              in
              List.fold rest ~init:(case_shape first) ~f:(fun acc c ->
                  union_shape acc (case_shape c))
          | Pexp_try (body, cases) ->
              List.fold cases ~init:(arg_shape_of env body) ~f:(fun acc c ->
                  union_shape acc (arg_shape_of (bind_patterns_other env [ c.pc_lhs ]) c.pc_rhs))
          | Pexp_array elems ->
              { prefix = List.map elems ~f:(arg_flow_of env); tail = empty_flow; closed = true }
          | Pexp_construct ({ txt = Lident "[]"; _ }, None) -> empty_list_shape
          | Pexp_construct ({ txt = Lident "::"; _ }, Some { pexp_desc = Pexp_tuple [ hd; tl ]; _ })
            ->
              cons_shape (arg_flow_of env hd) (arg_shape_of env tl)
          | Pexp_construct
              ({ txt = Lident "Some" | Ldot (Lident ("Stdlib" | "Base"), "Some"); _ }, Some e) ->
              arg_shape_of env e
          | Pexp_apply _ -> (
              let fn, args = flatten_apply env expr in
              match expr_denotes env fn with
              | Val_arg_combinator kind -> (
                  match apply_combinator env kind args with
                  | `Done shape -> shape
                  | `Partial _ -> opaque_shape empty_flow)
              | _ -> opaque_shape empty_flow)
          | _ -> opaque_shape empty_flow)
    and arg_flow_of env expr = whole_flow (arg_shape_of env expr)
    and subprocess_spec_of_function env expr =
      if not has_flag_literal then None
      else
        let loc = expr.pexp_loc in
        if loc.loc_ghost || loc.loc_start.pos_cnum < 0 || env_has_symbolic_params env then
          compute_subprocess_spec env expr
        else
          let key = (loc.loc_start.pos_cnum, loc.loc_end.pos_cnum) in
          match Hashtbl.find fn_slots_cache key with
          | Some spec -> spec
          | None ->
              let spec = compute_subprocess_spec env expr in
              Hashtbl.set fn_slots_cache ~key ~data:spec;
              spec
    and compute_subprocess_spec env expr =
      Int.incr next_owner;
      let owner = !next_owner in
      let fold_params (pos, req_labels, opt_defaults, param_env, has_named) params =
        List.fold params ~init:(pos, req_labels, opt_defaults, param_env, has_named)
          ~f:(fun (pos, req_labels, opt_defaults, param_env, has_named) param ->
            match param.pparam_desc with
            | Pparam_val (label, default_opt, pat) ->
                let next_pos, req_labels, opt_defaults, slot =
                  match label with
                  | Asttypes.Nolabel -> (pos + 1, req_labels, opt_defaults, Positional pos)
                  | Labelled name -> (pos, name :: req_labels, opt_defaults, Labelled_arg name)
                  | Optional name ->
                      let opt_defaults =
                        match default_opt with
                        | None -> opt_defaults
                        | Some default_expr ->
                            let default_shape = arg_shape_of param_env default_expr in
                            if shape_nonempty default_shape || default_shape.closed then
                              (name, default_shape) :: opt_defaults
                            else opt_defaults
                      in
                      (pos, req_labels, opt_defaults, Labelled_arg name)
                in
                let param_env = bind_param_pattern param_env owner slot whole_proj pat in
                let has_named = has_named || not (List.is_empty (Scope.pattern_vars [ pat ])) in
                (next_pos, req_labels, opt_defaults, param_env, has_named)
            | Pparam_newtype _ -> (pos, req_labels, opt_defaults, param_env, has_named))
      in
      let rec collect_params state e =
        match (unwrap_expr e).pexp_desc with
        | Pexp_function (params, None, Pfunction_body body) ->
            collect_params (fold_params state params) body
        | Pexp_function (params, _, Pfunction_body body) ->
            let pos, req_labels, opt_defaults, param_env, has_named = fold_params state params in
            (pos, List.rev req_labels, List.rev opt_defaults, param_env, has_named, `Body body)
        | Pexp_function (params, _, Pfunction_cases (cases, _, _)) ->
            let pos, req_labels, opt_defaults, param_env, has_named = fold_params state params in
            let has_named =
              has_named
              || List.exists cases ~f:(fun c ->
                  not (List.is_empty (Scope.pattern_vars [ c.pc_lhs ])))
            in
            ( pos + 1,
              List.rev req_labels,
              List.rev opt_defaults,
              param_env,
              has_named,
              `Cases (Positional pos, cases) )
        | _ ->
            let pos, req_labels, opt_defaults, param_env, has_named = state in
            (pos, List.rev req_labels, List.rev opt_defaults, param_env, has_named, `Body e)
      in
      let pos_arity, req_labels, opt_defaults, param_env, has_named_param, body_kind =
        collect_params (0, [], [], env, false) expr
      in
      if not has_named_param then None
      else
        let found_slots = ref [] in
        let record_slot binding =
          if not (List.mem !found_slots binding ~equal:equal_slot_binding) then
            found_slots := binding :: !found_slots
        in
        let collector =
          object (self)
            inherit [value_denotes, module_denotes] Scope.scoped as super
            method local = Val_other
            method! shadowed = Some empty_exports
            method module_path env path = Some (resolve_module_path env path)
            method! module_of env me = Some (module_of env me)
            method! opened ~top:_ ~include_:_ env m = Option.fold m ~init:env ~f:open_module

            method! binding_denotes env binding =
              match simple_pat_names binding.pvb_pat with
              | Some _ -> expr_denotes env binding.pvb_expr
              | None -> Val_other

            method! expression env e =
              match e.pexp_desc with
              | Pexp_match (scrutinee, cases) ->
                  ignore (self#expression env scrutinee : expression);
                  List.iter cases ~f:(fun c ->
                      let inner = bind_match_pattern env scrutinee c.pc_lhs in
                      Option.iter c.pc_guard ~f:(fun g ->
                          ignore (self#expression inner g : expression));
                      ignore (self#expression inner c.pc_rhs : expression));
                  e
              | Pexp_apply _ ->
                  (let fn, args = flatten_apply env e in
                   match expr_denotes env fn with
                   | Val_subprocess spec -> (
                       match
                         apply_subprocess ~shape_of:(arg_shape_of env)
                           ~option_shape_of:(option_shape_of env) spec args
                       with
                       | `Launched flow ->
                           List.iter flow.params ~f:(fun p ->
                               if Int.equal p.owner owner then record_slot (p.slot, p.proj))
                       | `Partial _ -> ())
                   | _ -> ());
                  super#expression env e
              | _ -> super#expression env e
          end
        in
        (match body_kind with
        | `Body body -> ignore (collector#expression param_env body : expression)
        | `Cases (case_slot, cases) ->
            List.iter cases ~f:(fun c ->
                let case_env = bind_param_pattern param_env owner case_slot whole_proj c.pc_lhs in
                Option.iter c.pc_guard ~f:(fun g ->
                    ignore (collector#expression case_env g : expression));
                ignore (collector#expression case_env c.pc_rhs : expression)));
        match List.rev !found_slots with
        | _ :: _ as slots ->
            Some
              { owner; slots; pos_arity; pos_consumed = 0; req_labels; opt_defaults; supplied = [] }
        | [] -> (
            match body_kind with
            | `Cases _ -> None
            | `Body body -> (
                match expr_denotes param_env body with
                | Val_subprocess inner_spec -> (
                    let record_from_shape proj shape =
                      List.iter (project_shape proj shape).params ~f:(fun p ->
                          if Int.equal p.owner owner then record_slot (p.slot, p.proj))
                    in
                    let record_inner_default inner_slot proj =
                      match inner_slot with
                      | Positional _ -> ()
                      | Labelled_arg name ->
                          Option.iter
                            (List.Assoc.find inner_spec.opt_defaults name ~equal:String.equal)
                            ~f:(record_from_shape proj)
                    in
                    List.iter inner_spec.slots ~f:(fun (inner_slot, inner_proj) ->
                        match
                          List.Assoc.find inner_spec.supplied inner_slot ~equal:equal_arg_slot
                        with
                        | Some (Supplied_shape shape) -> record_from_shape inner_proj shape
                        | Some (Supplied_optional_or_default shape) ->
                            record_from_shape inner_proj shape;
                            record_inner_default inner_slot inner_proj
                        | Some Supplied_default -> record_inner_default inner_slot inner_proj
                        | None -> (
                            match inner_slot with
                            | Positional j when j >= inner_spec.pos_consumed ->
                                record_slot
                                  ( Positional (pos_arity + (j - inner_spec.pos_consumed)),
                                    inner_proj )
                            | Positional _ -> ()
                            | Labelled_arg name -> record_slot (Labelled_arg name, inner_proj)));
                    let inner_rem_pos =
                      Int.max 0 (inner_spec.pos_arity - inner_spec.pos_consumed)
                    in
                    let merged_opt_defaults =
                      List.fold inner_spec.opt_defaults ~init:opt_defaults ~f:(fun acc (name, sh) ->
                          if
                            List.Assoc.mem acc name ~equal:String.equal
                            || List.Assoc.mem inner_spec.supplied (Labelled_arg name)
                                 ~equal:equal_arg_slot
                          then acc
                          else (name, sh) :: acc)
                    in
                    match List.rev !found_slots with
                    | [] -> None
                    | slots ->
                        Some
                          {
                            owner;
                            slots;
                            pos_arity = pos_arity + inner_rem_pos;
                            pos_consumed = 0;
                            req_labels = req_labels @ inner_spec.req_labels;
                            opt_defaults = merged_opt_defaults;
                            supplied = [];
                          })
                | _ -> None))
    and expr_denotes env expr =
      match (unwrap_expr expr).pexp_desc with
      | Pexp_ident { txt; _ } -> resolve_value env txt
      | Pexp_let (rec_flag, bindings, body) ->
          let denotes = denotations_of env rec_flag bindings in
          expr_denotes (bind_value_group env bindings denotes) body
      | Pexp_letmodule ({ txt = Some name; _ }, me, body) ->
          let env =
            {
              env with
              Scope.modules = Map.set env.Scope.modules ~key:name ~data:(module_of env me);
            }
          in
          expr_denotes env body
      | Pexp_open ({ popen_expr; _ }, body) ->
          expr_denotes (open_module env (module_of env popen_expr)) body
      | Pexp_sequence (_, e2) -> expr_denotes env e2
      | Pexp_apply _ -> (
          let fn, args = flatten_apply env expr in
          match expr_denotes env fn with
          | Val_enable_all_debugs state ->
              let has_positional =
                List.exists args ~f:(function Asttypes.Nolabel, _ -> true | _ -> false)
              in
              if has_positional then Val_other
              else Val_enable_all_debugs (advance_debug_logs_state state args)
          | Val_subprocess spec -> (
              match
                apply_subprocess ~shape_of:(arg_shape_of env) ~option_shape_of:(option_shape_of env)
                  spec args
              with
              | `Launched _ -> Val_other
              | `Partial remaining -> Val_subprocess remaining)
          | Val_arg_combinator kind -> (
              match apply_combinator env kind args with
              | `Partial next_kind -> Val_arg_combinator next_kind
              | `Done shape ->
                  if shape_nonempty shape || shape.closed then Val_flow shape else Val_other)
          | _ ->
              let shape = arg_shape_of env expr in
              if shape_nonempty shape || shape.closed then Val_flow shape else Val_other)
      | Pexp_function _ -> (
          match subprocess_spec_of_function env expr with
          | None -> Val_other
          | Some spec -> Val_subprocess spec)
      | _ -> (
          match option_shape_of env expr with
          | (Opt_none | Opt_some _) as opt -> Val_option opt
          | Opt_maybe shape ->
              if shape_nonempty shape || shape.closed then Val_flow shape else Val_other)
    in
    let found = ref false in
    let visitor =
      object (self)
        inherit [value_denotes, module_denotes] Scope.scoped as super
        method local = Val_other
        method! shadowed = Some empty_exports
        method module_path env path = Some (resolve_module_path env path)
        method! module_of env me = Some (module_of env me)
        method! opened ~top:_ ~include_:_ env m = Option.fold m ~init:env ~f:open_module

        method! binding_denotes env binding =
          match simple_pat_names binding.pvb_pat with
          | Some _ -> expr_denotes env binding.pvb_expr
          | None -> Val_other

        method! expression env expr =
          (if not !found then
             match expr.pexp_desc with
             | Pexp_match (scrutinee, cases) ->
                 ignore (self#expression env scrutinee : expression);
                 if not !found then
                   List.iter cases ~f:(fun c ->
                       if not !found then (
                         let inner = bind_match_pattern env scrutinee c.pc_lhs in
                         Option.iter c.pc_guard ~f:(fun g ->
                             ignore (self#expression inner g : expression));
                         if not !found then ignore (self#expression inner c.pc_rhs : expression)))
             | _ ->
                 (match expr.pexp_desc with
                 | Pexp_setfield (receiver, { txt = field; _ }, value)
                   when String.equal
                          (List.last_exn (Sources.flatten_longident field))
                          routine_logging_key
                        && Option.exists (Sources.longident_of receiver) ~f:(fun path ->
                            String.equal (List.last_exn path) "settings") ->
                     if not (is_static_false value) then found := true
                 | Pexp_apply (operator, [ (Nolabel, prefix); (Nolabel, _) ])
                   when Poly.equal (expr_denotes env operator) Val_string_concat
                        && Option.exists (Sources.string_literal prefix) ~f:(fun value ->
                            List.mem routine_logging_prefixes value ~equal:String.equal) ->
                     found := true
                 | Pexp_apply _ -> (
                     let fn, args = flatten_apply env expr in
                     match expr_denotes env fn with
                     | Val_enable_all_debugs state ->
                         let has_positional =
                           List.exists args ~f:(function Asttypes.Nolabel, _ -> true | _ -> false)
                         in
                         if
                           has_positional
                           && Poly.equal (advance_debug_logs_state state args) Enabled
                         then found := true
                     | Val_subprocess spec -> (
                         match
                           apply_subprocess ~shape_of:(arg_shape_of env)
                             ~option_shape_of:(option_shape_of env) spec args
                         with
                         | `Launched flow when flow.carries_flag -> found := true
                         | `Launched _ | `Partial _ -> ())
                     | _ -> ())
                 | _ -> ());
                 if not !found then ignore (super#expression env expr : expression));
          expr
      end
    in
    ignore (visitor#structure initial_env structure : structure);
    !found
end

let enables_logging_in_source = Routine_logging_source.enables

let logging_source_or_refusal ~read ~fail path =
  match Test_scan.Scan_attempt.run read with
  | Scanned enables -> enables
  | Unparsed why ->
      fail (Printf.sprintf "%s cannot be checked for routine logging: %s" path why);
      false
  | Raised why ->
      fail (Printf.sprintf "routine logging reader raised on %s: %s" path why);
      false

(* The names dune generates a `runtest-<name>` alias for by itself (>= 3.20): every `(test)`/
   `(tests)` stanza name, and every inline-test library's name. A hand-written alias must not reuse
   one (Codex P2, round 5): the two aliases MERGE, so the targeted entry point runs that test as
   well as the rule, which is the isolation this whole arrangement is for -- and once the rule also
   names `runtest`, dune calls the pair a dependency cycle. The `runtest-env_spelling_gate` rule is
   the deliberate exception, and is recognized structurally rather than by name: it is the ambient
   gate, whose whole purpose is to run the same binary the `(test)` stanza does. *)
let is_test_stanza = function Sexp.List (Sexp.Atom ("test" | "tests") :: _) -> true | _ -> false

(* The generated names that belong to an ambient gate: a `(test)` stanza running the startup
   environment reader without caching is a gate, so a rule sharing ITS alias runs the same binary,
   which is the one deliberate collision. Recognized this way rather than by the literal name
   `env_spelling_gate` (which a rename would silently unexempt) and rather than by the rule alone
   (which let any universe-dependent rule claim the exemption -- Codex P2, rounds 6 and 7). *)
let gate_generated_names stanzas =
  List.concat_map stanzas ~f:(fun stanza ->
      if is_test_stanza stanza && gate_program stanza && is_gate ~stanzas stanza then
        Scan.names_of stanza
      else [])
  |> Set.of_list (module String)

let generated_runtest_names stanzas =
  List.concat_map stanzas ~f:(fun stanza ->
      match stanza with
      | Sexp.List (Sexp.Atom ("test" | "tests") :: _) -> Scan.names_of stanza
      | Sexp.List (Sexp.Atom "library" :: _) when Option.is_some (Scan.field stanza "inline_tests")
        ->
          Scan.names_of stanza
      | _ -> [])
  |> Set.of_list (module String)

(* gh-ocannl-1037: per-module entry points into inline tests. Dune's generated `runtest-<library>`
   runs every module of an inline-test library, so verifying ONE tutorial used to cost the whole
   library -- on a GPU box, a reserved slot for a directory. Each module holding inline tests gets a
   hand-written rule instead: it runs the library's generated runner restricted to that module by
   `-only-test <module>.ml`, sits on `runtest-<module>` alone, and diffs `<module>.ml` against the
   `.corrected` the runner writes -- the same diff dune's own action applies, so it promotes the
   same way. The runner is addressed at the path dune generates it under, which is what makes such a
   rule recognizable here without trusting its alias. *)
let inline_runner_path library = Printf.sprintf ".%s.inline-tests/inline-test-runner.exe" library

let inline_test_libraries stanzas =
  List.concat_map stanzas ~f:(fun stanza ->
      match stanza with
      | Sexp.List (Sexp.Atom "library" :: _) when Option.is_some (Scan.field stanza "inline_tests")
        ->
          List.map (Scan.names_of stanza) ~f:(fun name -> (name, stanza))
      | _ -> [])

(* The `-only-test` operands of a command line, in order. *)
let rec only_test_operands = function
  | "-only-test" :: operand :: rest -> operand :: only_test_operands rest
  | _ :: rest -> only_test_operands rest
  | [] -> []

(* Each run, in [stanza], of the runner of one of [libraries]: the library, and the `-only-test`
   operands the run was given. Resolved against the command's working directory, so a `(chdir …)`
   running another directory's runner of the same name is not this library's. *)
let inline_runner_runs ~libraries stanza =
  match Scan.head stanza with
  | Some "rule" ->
      List.filter_map (Scan.classified_command_sites_with_pins_preserving_multiplicity stanza)
        ~f:(fun (cwd, _pinned, site, command) ->
          match (site, command) with
          | Scan.Program (_, args), ((Scan.Runs _ | Scan.Runs_dependency _) as command) ->
              let resolved =
                Option.value_exn (Scan.command_file_path ~cwd command) |> normalize_path
              in
              List.find libraries ~f:(fun library ->
                  String.equal resolved (inline_runner_path library))
              |> Option.map ~f:(fun library -> (library, only_test_operands args))
          | _ -> None)
  | _ -> []

(* Whether a module's source holds inline tests: the extension points `ppx_inline_test` and
   `ppx_expect` register. A mention in a comment over-asks, which is the loud direction. *)
let holds_inline_tests source =
  List.exists [ "let%expect_test"; "let%test"; "module%test" ] ~f:(fun substring ->
      String.is_substring source ~substring)

(* The prefix `Utils.classify_env_var` reports for a per-module tracing gate. *)
let gate_prefix = "ocannl_log_level_"

(* A lower bound on how many scanner refusal diagnostics the repository census extracts statically
   (gh-ocannl-800). The exact count used to sit in this scan's golden, where every PR adding a
   scanner refusal moved it, concurrent PRs collided on it, and two branches that each moved it
   merged cleanly to a wrong total (gh-ocannl-1046). What the number was for -- an extractor that
   goes blind finds nothing, and the coverage claim over nothing holds -- is kept by this floor; the
   count goes to stderr. There were 408 on 2026-09-25; leave the floor well below that rather than
   raising it to the day's count, which would bring the tally back. *)
let refusal_diagnostic_floor = 200

(* The stanza kinds that name their own modules, and so can be asked what those modules read. *)
let module_stanzas = [ "library"; "test"; "tests"; "executable"; "executables" ]

(* The cc vector width's configuration key, which a search's seeding reads (gh-ocannl-1368
   below). *)
let width_key = "cc_vector_bytes"

(* gh-ocannl-1368: a search on cc runs at the width the host auto-probes, unless the program pins
   it.

   CI's x86 runners draw AVX2 or AVX-512 CPUs at random, and the width changes which sketches the
   autotune search seeds and which its roofline pre-filter keeps: a claim built on the menu passed
   at 32 bytes and failed at 64 (gh-ocannl-1363, staging#1162). The ambient record makes a rerun at
   another width happen (gh-ocannl-1149); this rule asks that the default run not depend on the host
   at all. Every program that starts a search and has a run that can select cc either PINS the
   vector file ([vector_file_keys]: the width and the register count) for the whole process -- per
   key, every such run must omit command-line settings and either set the key with `(setenv …)` to a
   pinning value or run a program whose initialization calls a blessed helper
   ([vector_file_pin_values]) -- or its stanza carries the marker `; cc-vector-width: independent --
   <reason>`, saying at the site why its claims hold at every width.

   The rule guards against a program that forgets the width, not against one written to deceive a
   lint: what it credits is narrow on purpose -- a reviewed helper, called in plain sight before the
   first search, or a literal in the stanza -- and everything else needs the marker (Codex P2,
   rounds 1-3 of staging#1263, where proving arbitrary statements of a setting kept finding new ways
   to write one). The helper must precede any item naming a search or a qualified value with a
   sibling module head (compared case-insensitively with Dune's module names). An initialization pin
   is invalidated if any item from the pinning one onward in the initialization view spells a
   vector-file key literal, or any required sibling implementation is unreadable or spells one
   anywhere. An in-process `Utils.state_config` can outrank the environment, so a `(setenv …)` pin
   for a key requires every implementation of the program, including all select arms, to be readable
   and free of that key literal. Whole-file checks read decoded string constants from the original
   OCaml AST without attributes. A literal matches the config key exactly or the env-var name
   case-insensitively, since Windows treats case variants as the same variable. Read-only mentions
   count as well as writes. Interface-only modules need no implementation. Dynamic keys, comments,
   and linked library modules outside the program's own module set are outside the literal pass.

   "Starts a search" is derived from the search's entry points [search_value] (and
   [search_values_extra]) of [search_home] and the values of the framework library
   ([search_wrapper_root]) that reach it, transitively (`Train.tune_placements`): the paths a
   program names them by, under an alias or an `open` too, or any path ending in one, whatever
   qualifies it. The functor form is read from qualified value references such as `Search.tune`
   after `module Search = Autotune.Make (Driver)`, including local bindings and module aliases. The
   reader follows lexical shadowing. Bare `Make` introduced by `open Autotune`, opens of the result,
   re-exports through structures or first-class modules, and wrapper discovery through an
   instantiation in a different file are outside this source pass. "Can select cc" is the backend
   rule's own answer for the run: `(env_var OCANNL_BACKEND)`, or a backend marker naming cc or
   multidev_cc, the two backends rendering through `Cc_backend`.

   "A run" is read from a fail-closed allowlist of shapes (gh-ocannl-1901). A program's runs are:
   for a `(test)`/`(tests)` program, the stanza's own run AND every stanza running that program by
   name; for an `(executable)`, every stanza running it by name -- in its own dune file
   (`Scan.program_runners`) or in any other ([cc_program_runs]). "By name" is that reading of
   command position: a literal path ending in `.exe`, a
   `%{dep:…}`/`%{exe:…}`/`%{path:…}`/`%{file:…}` of one, a named dependency binding one, or
   `%{bin:<public name>}`, resolved through `(subdir …)` and `(chdir …)`. A stanza that can select
   cc -- by the backend rule's reading, or because that rule reads it as running nothing and so it
   names no backend at all -- and runs anything else this reading cannot attribute to a program -- a
   shell line, a text-valued pform in command position, a PATH tool handed an executable of ours
   (`env probe.exe`), a bare command under a rewritten PATH, an action head off dune's vocabulary --
   is refused, never read as running nothing. The one shape accepted without a program is a PATH
   tool handed only arguments this reading can show name no executable of ours -- literals spelling
   no `.exe`, path pforms of files that are not one, `%{target}` (`python3 %{dep:reader.py}`): what
   a script launches is past what dune's text says, and stated here as the boundary. A text-valued
   pform (`%{read:…}`, `%{deps}`) may name one, so it is refused. *)
let search_home = "arrayjit/lib/autotune.ml"
let search_module = "Autotune"
let search_value = [ search_module; "tune" ]
let search_functor = "Make"

(* Further entry points, followed where [search_home] defines them: [tune_deferred]
   (gh-ocannl-1408), which [Train.tune_placements] searches through. [search_value] alone is the
   anchor the derivation refuses to lose. *)
let search_values_extra = [ [ search_module; "tune_deferred" ] ]
let search_wrapper_root = "lib/"
let search_wrapper_library = "Ocannl"

(* The test support libraries, each an unwrapped one-module library a program names by its module: a
   value of one that reaches the search is a search too (Codex P2, round 3). *)
let search_support_root = "test/support/"

(* The support values blessed as pinning the whole vector file (round 3). A program pins at
   initialization only by calling one of them -- its own statements of the keys are no pin -- so the
   recognition stays one reviewed helper wide rather than a proof over every way a program can write
   a setting. Held equal to the derivation: the values outside the compiler whose bodies state every
   key are exactly these, so a new pinning helper is blessed here in review, and a blessed one that
   stops stating a key is refused. *)
let vector_file_pin_home = "test/support/fissioned_chain.ml"
let vector_file_pin_values = [ "small_menu"; "small_menu_envelope" ]
let width_marker_sentinel = "cc-vector-width:"
let width_marker_declaration = "independent"
let width_cc_backends = [ "cc"; "multidev_cc" ]

(* What makes a literal a statement rather than a mention: an in-process statement
   ([Utils.state_config]: how a test states a key, gh-ocannl-2354), or a write into the environment
   a child process inherits ([Sources.stating_reach]; a read of either states nothing, Codex P2
   round 1). A write into the configuration-file table is no pin: the environment and a `setenv`
   around the run outrank it (and [Utils] does not export the table). A scoped
   [Utils.with_stated_config] is no pin either: it restores the key when its body returns, before
   the caller's search. *)
let width_pin_tables = []
let width_pin_table_writes = [ "set"; "add"; "add_exn"; "replace" ]
let width_pin_writers = [ "putenv"; "state_config" ]

(* What a search's seeding reads of the cc vector FILE, each key with the values that pin it: the
   width, and the register count the register tile is capped to -- at a pinned 32 bytes AVX2 has 16
   registers and AVX-512 32, so pinning the width alone leaves the menu on the host (Codex P2, round
   2). `Cc_backend.vector_bytes_setting` takes a non-negative integer and `vector_registers_setting`
   one up to 256; anything else that parses -- [-1] is the auto spelling -- goes to the host's
   probe, and an empty variable reads as unset, so a statement or a `(setenv …)` of any other
   literal pins nothing (round 1). A deliberately independent restatement of those two guards: the
   scan reads no compiled library behavior. *)
let registers_key = "cc_vector_registers"

let vector_file_keys =
  [ (width_key, fun n -> n >= 0); (registers_key, fun n -> n >= 0 && n <= 256) ]

let vector_file_pins key value =
  match
    ( List.Assoc.find vector_file_keys key ~equal:String.equal,
      Int.of_string_opt (String.strip value) )
  with
  | Some accepts, Some n -> accepts n
  | _ -> false

let vector_file_literals key = [ key; Utils.env_var_name key ]

let matches_vector_file_key key literal =
  String.equal key literal || String.Caseless.equal (Utils.env_var_name key) literal

let vector_file_stating_reach ~key content =
  Sources.stating_reach ~literals:(vector_file_literals key) ~tables:width_pin_tables
    ~table_writes:width_pin_table_writes ~writers:width_pin_writers ~pins:(vector_file_pins key)
    content

(* The identities a run can name one program of a stanza under (gh-ocannl-1901), workspace-relative:
   its executable's path, as {!Scan.program_runners} resolves it within the dune file in [dir], and
   its public name where it has one. *)
let program_identities ~dir ~subdir stanza (p : Scan.program) =
  let path =
    `File
      (Scan.normalize_path (Scan.in_subdir dir (Scan.in_subdir subdir (p.Scan.program ^ ".exe"))))
  in
  match List.findi (Scan.names_of stanza) ~f:(fun _ name -> String.equal name p.Scan.program) with
  | Some (index, _) -> (
      match Scan.program_public_name stanza ~index with
      | Some public -> [ path; `Public public ]
      | None -> [ path ])
  | None -> [ path ]

(* gh-ocannl-1368: whether a run can select cc, by the backend rule's own reading of the stanza
   running it, in the marker contract of its own dune file. *)
let runs_cc_in marker_contract runner =
  List.exists marker_contract.Scan.contract_stanzas ~f:(fun m ->
      Sexp.equal m.Scan.marker_stanza.Scan.marked_sexp runner
      &&
      match Scan.backend_rule_of m with
      | Scan.Declares_variable -> true
      | Scan.Names_backend (_, body) ->
          List.exists (String.split body.Scan.backend ~on:',') ~f:(fun word ->
              List.mem width_cc_backends word ~equal:String.equal)
      | _ -> false)

(* A value named by its module and its name. *)
let compare_names (m, v) (m', v') =
  match String.compare m m' with 0 -> String.compare v v' | c -> c

(* The compiler's and the framework's roots: a source under one is the library's, never a program's
   own pinning helper. *)
let width_compiler_roots = [ "arrayjit/lib/"; "tensor/"; "lib/" ]

(* Dune resolves aliases, module defaults, and action paths within the directory a stanza is applied
   to. Keep that descent in one place: checks plug into [checks], and this iterator hands every one
   the same [(subdir, stanzas)] groups. A new check therefore starts per-directory instead of having
   to rediscover [(subdir ...)] traversal for itself (gh-ocannl-813). *)
let per_directory file_stanzas ~checks =
  List.stable_sort file_stanzas ~compare:(fun (a, _) (b, _) -> String.compare a b)
  |> List.group ~break:(fun (a, _) (b, _) -> not (String.equal a b))
  |> List.iter ~f:(fun group ->
      let subdir = fst (List.hd_exn group) in
      let stanzas = List.map group ~f:snd in
      List.iter checks ~f:(fun check -> check subdir stanzas))

(* A control of the iteration seam itself. The callback stands for a check added after the refactor:
   it contains no descent, yet receives the root and both nested directories from
   [per_directory]. *)
let per_directory_control () =
  let stanzas =
    Scan.stanzas
      {dune|(rule (target root))
(subdir child
 (rule (target child))
 (subdir grandchild
  (rule (target grandchild))))
|dune}
  in
  let file_stanzas = Scan.walk "" stanzas ~f:(fun subdir stanza -> [ (subdir, stanza) ]) in
  let seen = ref [] in
  let new_check subdir _stanzas = seen := subdir :: !seen in
  per_directory file_stanzas ~checks:[ new_check ];
  printf
    "The per-directory seam is put to a root stanza and two nested `(subdir ...)` groups. The\n\
     checker plugged into it contains no traversal of its own.\n\n";
  Verdict.p
    "a newly plugged-in check receives the root and every nested directory without adding descent"
    (List.equal String.equal (List.rev !seen) [ ""; "child"; "child/grandchild" ]);
  let one_stanza source = List.hd_exn (Scan.stanzas source) in
  Verdict.p "an escaping source_tree dependency identifies a repository-wide scan"
    (is_repo_wide_scan (one_stanza "(rule (deps (source_tree ../..)) (action (run scan.exe)))"));
  Verdict.p_none "a local source_tree fixture does not identify a repository-wide scan"
    [ one_stanza "(rule (deps (source_tree fixture)) (action (run scan.exe)))" ]
    ~f:is_repo_wide_scan;
  printf "\n"

(* gh-ocannl-800's own negative control. The repository is normally complete, so an empty orphan
   list there cannot tell the live relationship from one that stopped deciding anything. Put the
   relationship to one extracted refusal and two synthetic control corpora instead. *)
let refusal_control () =
  let source =
    {ocaml|let fail = Verdict.fail
let refuse name =
  fail
    (Printf.sprintf
       "%s: appears in no permanent control golden -- add a negative control"
       name)
|ocaml}
  in
  let diagnostics = Refusals.diagnostics source in
  let absent =
    Refusals.orphans ~control_text:"a legitimate control about something else" diagnostics
  in
  let covered =
    Refusals.orphans ~control_text:(Refusals.marker (List.hd_exn diagnostics)) diagnostics
  in
  let duplicate =
    let diagnostic = List.hd_exn diagnostics in
    Refusals.orphans ~control_text:(Refusals.marker diagnostic) [ diagnostic; diagnostic ]
  in
  printf
    "The refusal relationship is put to a synthesized `Verdict.fail` format. Its stable fragment\n\
     appears in no permanent control golden in the negative arm, and appears in the positive arm.\n\n";
  Verdict.p "a diagnostic absent from every control golden is an orphan" (List.length absent = 1);
  Verdict.p_empty "the same diagnostic fragment in a control golden is covered" ~over:diagnostics
    covered;
  Verdict.p "one control marker occurrence covers only one identical diagnostic"
    (List.length duplicate = 1);
  Verdict.p "a scanner absent from the manifest is detected by the population equality"
    (not (List.equal String.equal [ "scanner_a.ml" ] [ "scanner_a.ml"; "scanner_b.ml" ]));
  let same_basename = [ "a/scanner.ml"; "b/scanner.ml" ] in
  Verdict.p "repo-relative scanner paths keep equal basenames distinct"
    (Set.length (Set.of_list (module String) same_basename) = 2
    && Set.length (Set.of_list (module String) (List.map same_basename ~f:Stdlib.Filename.basename))
       = 1);
  printf "\n"

(* What one module of a stanza's explicit `(modules …)` reads: the tracing gates its preprocessor
   consults and the variables it reads by name at run time, or [None] after a refusal
   (gh-ocannl-1500). A module that does not parse is the module's to fix and is named with the
   parser's own located report; any other exception is this scan's own defect, and calling it a
   parse failure would send the reader to a file that is fine (gh-ocannl-1292). Either way the walk
   goes on to the next module rather than taking the whole check down with an uncaught exception,
   which used to leave every later dune file unchecked. [read] is the reader, a parameter so the
   refusal control can plant the defect. *)
let module_reads_or_refusal
    ?(read =
      fun content ->
        (Sources.tracing_gates_in_source content, Sources.env_var_reads_in_source content)) ~fail
    ~source content =
  match Test_scan.Scan_attempt.run (fun () -> read content) with
  | Scanned reads -> Some reads
  | Unparsed where ->
      fail
        (Printf.sprintf
           "%s does not parse as OCaml, so the tracing gates and by-name environment reads of its \
            stanza cannot be established: %s"
           source where);
      None
  | Raised exn ->
      fail
        (Printf.sprintf
           "the tracing-gate walk raised %s on %s, which parses -- a defect in this scan rather \
            than in the source, so its gates and environment reads went unchecked"
           exn source);
      None

let main () =
  let exports_root, raw_args =
    match Array.to_list argv with
    | _ :: "--exports-root" :: dir :: rest -> (Some dir, rest)
    | _ :: rest -> (None, rest)
    | [] -> (None, [])
  in
  let base_arg, file_args =
    match raw_args with
    | base_arg :: file_args -> (base_arg, file_args)
    | [] ->
        eprintf "Usage: %s [--exports-root <dir>] <workspace_root> <dune file or .ml source...>\n"
          argv.(0);
        Stdlib.exit 1
  in
  let base = Scan.base_dir base_arg in
  let paths =
    file_args
    |> List.map ~f:(fun path -> (Scan.repo_relative base path, path))
    |> List.dedup_and_sort ~compare:(fun (a, _) (b, _) -> String.compare a b)
  in
  let dune_files =
    List.filter paths ~f:(fun (path, _) -> String.equal (Stdlib.Filename.basename path) "dune")
  in
  let routine_logging_env =
    let read =
      match exports_root with
      | Some dir -> Routine_logging_source.repo_exports_of_root dir
      | None -> (
          let lookup file =
            match List.Assoc.find paths ~equal:String.equal file with
            | Some on_disk -> Ok on_disk
            | None -> Error (Printf.sprintf "%s is not among the arguments" file)
          in
          match
            ( lookup Routine_logging_source.fresh_process_interface_file,
              lookup Routine_logging_source.ocannl_module_file,
              lookup Routine_logging_source.train_interface_file )
          with
          | Ok fresh_process_path, Ok ocannl_path, Ok train_path ->
              Routine_logging_source.repo_exports_of_files ~fresh_process_path ~ocannl_path
                ~train_path
          | Error reason, _, _ | _, Error reason, _ | _, _, Error reason -> Error reason)
    in
    let build exports =
      try Ok (Routine_logging_source.initial_env_of_repo_exports exports)
      with exn -> Error (Exn.to_string exn)
    in
    match Result.bind read ~f:build with
    | Ok env -> env
    | Error reason ->
        fail
          (Printf.sprintf
             "routine-logging repo module export tables cannot be derived from %s, %s, %s: %s"
             Routine_logging_source.fresh_process_interface_file
             Routine_logging_source.ocannl_module_file Routine_logging_source.train_interface_file
             reason);
        Routine_logging_source.initial_env_of_repo_exports
          Routine_logging_source.minimal_repo_exports
  in
  let credential_patterns =
    let read =
      match List.Assoc.find paths ~equal:String.equal credential_env_file with
      | None -> Error "it is not among the arguments"
      | Some on_disk -> credential_patterns_of_text (In_channel.read_all on_disk)
    in
    match read with
    | Ok patterns -> patterns
    | Error reason ->
        fail
          (Printf.sprintf
             "the credential deny-list in %s cannot be read, so no `(env_var ...)` declaration can \
              be checked against it: %s"
             credential_env_file reason);
        []
  in
  (* Through `Sources.sources_among`, the same filter the sibling scans apply: dune's globs run over
     the BUILD tree, where a preprocessed `<name>.pp.ml` sits beside every ppx-using `<name>.ml`.
     Reading both would double the census, and a `.pp.ml` is not OCaml the compiler's own parser
     accepts -- it carries the ppx's output verbatim -- so the pair has to be resolved to the
     source, not merely deduplicated. *)
  let source_files =
    let all = List.filter paths ~f:(fun (path, _) -> String.is_suffix path ~suffix:".ml") in
    let kept = Set.of_list (module String) (Sources.sources_among (List.map all ~f:fst)) in
    List.filter all ~f:(fun (path, _) -> Set.mem kept path)
  in
  let expected_files =
    List.filter paths ~f:(fun (path, _) -> String.is_suffix path ~suffix:".expected")
  in
  let control_goldens =
    List.filter expected_files ~f:(fun (path, on_disk) ->
        (not (String.is_suffix path ~suffix:"refusal_control_scan_cases.expected"))
        && (String.is_suffix path ~suffix:"_cases.expected"
           || String.is_suffix path ~suffix:"_control.expected"
           || String.is_substring (In_channel.read_all on_disk) ~substring:"Synthetic controls:"))
  in
  let control_text =
    String.concat ~sep:"\n"
      (List.map control_goldens ~f:(fun (_, path) -> In_channel.read_all path))
  in
  let sources =
    List.map source_files ~f:(fun (path, on_disk) -> (String.lowercase path, on_disk))
  in
  if List.is_empty dune_files || List.is_empty sources then (
    Verdict.fail "no dune files or no sources among the arguments -- the rule's globs match nothing";
    Stdlib.exit 1);
  (* Directories whose sources this scan was handed. A library elsewhere cannot have its gates
     checked, and says so rather than passing for lack of evidence. *)
  let scanned_dirs =
    List.map sources ~f:(fun (path, _) -> Stdlib.Filename.dirname path)
    |> Set.of_list (module String)
  in
  (* Every checked-in source file that compiles as [module_name] in [stanza]: the direct
     [<module>.ml], or every arm of a [(select <module>.ml from …)] (gh-ocannl-2482). *)
  let module_source_files ~dir stanza module_name =
    Policy.module_sources stanza module_name
    |> List.map ~f:(fun file -> (file, String.lowercase (Scan.in_subdir dir file)))
  in
  (* gh-ocannl-1368: the search's entry points, derived. The anchor is refused when it moves, as the
     width's are: a renamed `tune` would otherwise retire the rule with an empty population. *)
  let search_home_defines =
    match List.Assoc.find source_files ~equal:String.equal search_home with
    | None -> fun _ -> false
    | Some on_disk ->
        let definitions = Sources.definitions (In_channel.read_all on_disk) in
        fun value ->
          List.exists definitions ~f:(fun d ->
              d.Sources.top_level
              && Option.equal String.equal d.Sources.name (Some (List.last_exn value)))
  in
  let search_anchor_found = search_home_defines search_value in
  let search_values = search_value :: List.filter search_values_extra ~f:search_home_defines in
  let applied_search_sites content =
    if
      String.is_substring content ~substring:search_module
      && String.is_substring content ~substring:search_functor
    then
      Test_scan.Lexical_scope.functor_value_sites content
        ~functor_path:[ search_module; search_functor ]
        ~members:(List.map search_values ~f:List.last_exn)
    else []
  in
  let applied_spelling value = Printf.sprintf "%s.%s(_).%s" search_module search_functor value in
  (* The framework library's values reaching the search, by module and name: a value reaches it when
     it names a qualified path ending in the entry point or in an earlier-found wrapper, or a value
     of its own module that does, closed to its fixpoint across the library's modules. A call
     spelled bare under an `open` of another module is not followed -- the golden's entry-point line
     is where a missing wrapper shows. *)
  let search_wrappers =
    let library =
      List.filter_map source_files ~f:(fun (path, on_disk) ->
          let dir = Stdlib.Filename.dirname path ^ "/" in
          if
            String.equal dir search_wrapper_root
            && not (String.equal (Stdlib.Filename.basename path) "ocannl.ml")
            || String.equal dir search_support_root
          then
            Some
              ( String.capitalize (Stdlib.Filename.remove_extension (Stdlib.Filename.basename path)),
                In_channel.read_all on_disk )
          else None)
    in
    let tag = "<search>" in
    let rec close found =
      let tails = search_values @ List.map found ~f:(fun (m, v) -> m :: String.split v ~on:'.') in
      let next =
        List.concat_map library ~f:(fun (module_name, content) ->
            if
              not
                (List.exists tails ~f:(fun tail ->
                     String.is_substring content ~substring:(List.last_exn tail)))
            then []
            else
              (Sources.top_level_key_reach
                 ~external_keys:(fun path ->
                   if
                     List.exists tails ~f:(fun tail ->
                         List.length path >= List.length tail
                         && List.equal String.equal tail
                              (List.drop path (List.length path - List.length tail)))
                   then [ tag ]
                   else [])
                 content)
                .reach
              |> List.filter_map ~f:(fun (name, keys) ->
                  Option.some_if (List.mem keys tag ~equal:String.equal) (module_name, name)))
        |> List.dedup_and_sort ~compare:compare_names
      in
      if List.length next = List.length found then found else close next
    in
    if search_anchor_found then close [] else []
  in
  (* Every spelling a program names a search by: the entry point, and each wrapper through the
     library's wrapper module; and the tails any qualification of them ends in. *)
  let wrapper_path (m, v) =
    (if
       List.exists source_files ~f:(fun (path, _) ->
           String.equal path (search_wrapper_root ^ String.uncapitalize m ^ ".ml"))
     then [ search_wrapper_library ]
     else [])
    @ (m :: String.split v ~on:'.')
  in
  let search_paths = search_values @ List.map search_wrappers ~f:wrapper_path in
  let search_tails =
    search_values @ List.map search_wrappers ~f:(fun (m, v) -> m :: String.split v ~on:'.')
  in
  let search_reach =
    List.filter_map source_files ~f:(fun (path, on_disk) ->
        let content = In_channel.read_all on_disk in
        if
          String.equal path search_home
          || not
               (List.exists search_tails ~f:(fun tail ->
                    String.is_substring content ~substring:(List.last_exn tail)))
        then None
        else
          let named =
            List.map (Sources.module_references_in_source content ~paths:search_paths)
              ~f:(fun spelling ->
                Option.value
                  (String.chop_prefix spelling ~prefix:(search_wrapper_library ^ "."))
                  ~default:spelling)
          in
          let suffixed =
            List.filter_map (Sources.value_paths_in_source content) ~f:(fun path ->
                List.find search_tails ~f:(fun tail ->
                    List.length path >= List.length tail
                    && List.equal String.equal tail
                         (List.drop path (List.length path - List.length tail))))
            |> List.map ~f:(String.concat ~sep:".")
          in
          let applied =
            List.map (applied_search_sites content) ~f:(fun (value, _) -> applied_spelling value)
          in
          match List.dedup_and_sort (named @ suffixed @ applied) ~compare:String.compare with
          | [] -> None
          | spellings -> Some (String.lowercase path, spellings))
    |> Map.of_alist_reduce (module String) ~f:(fun a _ -> a)
  in
  (* The helpers that pin each key of the vector file: top-level values of a program's own code by
     extension -- every source outside [width_compiler_roots] -- whose body states the key, by
     module and name. *)
  let could_state ~key content =
    List.exists (vector_file_literals key) ~f:(fun l -> String.is_substring content ~substring:l)
  in
  let vector_file_helpers =
    List.map vector_file_keys ~f:(fun (key, _) ->
        ( key,
          List.concat_map source_files ~f:(fun (path, on_disk) ->
              if
                List.exists width_compiler_roots ~f:(fun root -> String.is_prefix path ~prefix:root)
              then []
              else
                let content = In_channel.read_all on_disk in
                if not (could_state ~key content) then []
                else
                  let m =
                    String.capitalize
                      (Stdlib.Filename.remove_extension (Stdlib.Filename.basename path))
                  in
                  List.map (vector_file_stating_reach ~key content) ~f:(fun v -> (m, v))) ))
  in
  (* The derived side of the blessing: the values stating every key of the vector file. *)
  let vector_file_pinners =
    match vector_file_helpers with
    | [] -> []
    | (_, first) :: rest ->
        List.filter first ~f:(fun helper ->
            List.for_all rest ~f:(fun (_, helpers) ->
                List.mem helpers helper ~equal:(fun a b -> compare_names a b = 0)))
        |> List.dedup_and_sort ~compare:compare_names
  in
  let vector_file_pin_module =
    String.capitalize
      (Stdlib.Filename.remove_extension (Stdlib.Filename.basename vector_file_pin_home))
  in
  let vector_file_blessed =
    List.map vector_file_pin_values ~f:(fun v -> (vector_file_pin_module, v))
    |> List.dedup_and_sort ~compare:compare_names
  in
  (* Per source: its top-level items in order, and how to read a path in it -- as a call of a
     blessed helper, or as a search. A helper is followed by what the reference RESOLVES to under
     the source's aliases, opens and shadowing ([Sources.module_reference_sites]), never by its last
     two components: a `Vendor.Fissioned_chain.small_menu` or a local `module Fissioned_chain = …`
     is not the helper (Codex P2, round 1). And a spelling is credited only where EVERY occurrence
     of it resolves to the helper, so one that means the helper in one scope and a namesake in
     another is not followed (round 2). *)
  let vector_file_init_order =
    List.filter_map source_files ~f:(fun (path, on_disk) ->
        let content = In_channel.read_all on_disk in
        if
          not
            (List.exists vector_file_pin_values ~f:(fun v ->
                 String.is_substring content ~substring:v))
        then None
        else
          let items = Sources.initialization_items content in
          let paths = List.map vector_file_blessed ~f:(fun (m, v) -> [ m; v ]) in
          let sites = Sources.module_reference_sites content ~paths in
          let all_paths = List.concat_map items ~f:(fun item -> item.Sources.paths) in
          let resolves spelled =
            let resolved =
              List.count sites ~f:(fun (components, _) ->
                  List.equal String.equal components spelled)
            in
            resolved > 0 && resolved >= List.count all_paths ~f:(List.equal String.equal spelled)
          in
          (* Qualified only: a bare `small_menu ()` under `open Fissioned_chain` could name a value
             a later binding shadows, which the module-level resolver does not track (Codex P2,
             round 6), while a module path cannot be rebound by a value. *)
          let helper_of spelled =
            List.find_map sites ~f:(fun (components, helper) ->
                Option.some_if
                  (List.length spelled >= 2
                  && resolves spelled
                  && List.equal String.equal components spelled)
                  helper)
          in
          let search_sites = Sources.module_reference_sites content ~paths:search_paths in
          let is_search path =
            List.exists search_tails ~f:(fun tail ->
                List.length path >= List.length tail
                && List.equal String.equal tail
                     (List.drop path (List.length path - List.length tail)))
            || List.exists search_sites ~f:(fun (components, _) ->
                List.equal String.equal components path)
          in
          let items, first_applied =
            match applied_search_sites content with
            | [] -> (items, None)
            | (_, (start, stop)) :: _ ->
                (* The initializer reader inlines some includes. Read the prefix, the search item,
                   and the suffix separately so an include cannot move the lexical search boundary
                   while later items remain visible to the reset check. *)
                let before = Sources.initialization_items (String.prefix content start) in
                let first =
                  Sources.initialization_items (String.sub content ~pos:start ~len:(stop - start))
                in
                let after = Sources.initialization_items (String.drop_prefix content stop) in
                (before @ first @ after, Some (List.length before))
          in
          Some (String.lowercase path, (items, helper_of, is_search, first_applied)))
    |> Map.of_alist_reduce (module String) ~f:(fun a _ -> a)
  in
  let search_table = ref [] in
  (* gh-ocannl-1901: every run that can select cc, in every dune file, by the identity of the
     program it names and with what it pins around that run -- so a program's runs include those
     written in another dune file, which its own file's reading never sees. *)
  (* The public names the workspace's program stanzas declare: a `%{bin:…}` naming one runs that
     program, and one naming anything else resolves to a tool on PATH. *)
  let declared_public_names =
    List.concat_map dune_files ~f:(fun (_, on_disk) ->
        Scan.walk ""
          (Scan.stanzas (In_channel.read_all on_disk))
          ~f:(fun _ stanza ->
            match Scan.head stanza with
            | Some head when List.mem Scan.program_heads head ~equal:String.equal ->
                List.filter (Scan.public_names stanza) ~f:(fun p -> not (String.equal p "-"))
            | _ -> []))
    |> Set.of_list (module String)
  in
  let cc_program_runs =
    List.concat_map dune_files ~f:(fun (dune_file, on_disk) ->
        let dir = match Stdlib.Filename.dirname dune_file with "." -> "" | dir -> dir in
        let marker_contract = Scan.backend_marker_contract (In_channel.read_all on_disk) in
        List.concat_map marker_contract.Scan.contract_stanzas ~f:(fun m ->
            let marked = m.Scan.marker_stanza in
            let runner = marked.Scan.marked_sexp in
            if not (runs_cc_in marker_contract runner) then []
            else
              List.map (Scan.runs_of ~subdir:marked.Scan.marked_subdir runner)
                ~f:(fun (identity, pins) ->
                  ( (match identity with
                    | `File path -> `File (Scan.normalize_path (Scan.in_subdir dir path))
                    | `Public name -> `Public name),
                    dune_file,
                    (runner, pins, Printf.sprintf "%s:%d" dune_file marked.Scan.marked_line) ))))
  in
  (* Whether this run was handed the repository, established the way the sibling scans establish it:
     every scan root the globs are written for contributed its floor of sources. The relationship
     below is about whatever tree is in front of the scan and is checked either way; the CENSUS
     floor is a statement about the repository, so it is asked only of a run that has it. Which mode
     a run was in goes into the golden, so a glob that breaks flips that line rather than quietly
     retiring the floor. *)
  let repository_census = List.is_empty (Sources.floor_violations (List.map source_files ~f:fst)) in
  (* gh-ocannl-1368's anchors: the search's entry point, and the helper that pins the width for the
     searches whose claims depend on it. A rename or a narrowed glob that loses one of them would
     empty the derivation, and a promoted golden would then retire every requirement in silence. So
     on the repository, and in any tree holding the entry point's home, each must be found. *)
  (if repository_census || List.Assoc.mem source_files ~equal:String.equal search_home then
     let missing =
       List.filter_map
         (( not search_anchor_found,
            Printf.sprintf "%s defines no top-level `%s`" search_home (List.last_exn search_value)
          )
         :: List.map vector_file_helpers ~f:(fun (key, helpers) ->
             (List.is_empty helpers, Printf.sprintf "no helper outside the library states `%s`" key))
         )
         ~f:(fun (absent, what) -> Option.some_if absent what)
     in
     if not (List.is_empty missing) then
       fail
         (Printf.sprintf
            "the cc search derivation lost an anchor: %s -- the rule would find no search, or no \
             pin, and pass or fail every program for the wrong reason; follow the rename in \
             `search_home`/`search_value`, or extend the rule's globs"
            (String.concat ~sep:"; " missing)));
  (* The blessing, held equal to the derivation (see [vector_file_pin_values]). *)
  (if repository_census || List.Assoc.mem source_files ~equal:String.equal vector_file_pin_home then
     let show helpers =
       match helpers with
       | [] -> "none"
       | _ -> String.concat ~sep:", " (List.map helpers ~f:(fun (m, v) -> m ^ "." ^ v))
     in
     if not (List.equal (fun a b -> compare_names a b = 0) vector_file_pinners vector_file_blessed)
     then
       fail
         (Printf.sprintf
            "the support values whose bodies state every key of the cc vector file (%s) are not \
             the blessed pin helpers (%s) -- bless a new helper in `vector_file_pin_values` once \
             review has seen it pin every key, or restore the statement a blessed one lost"
            (show vector_file_pinners) (show vector_file_blessed)));
  (* gh-ocannl-1104: the policy wrappers a test may name instead of [Ir.Numerics], derived from the
     support module that owns them; and, per source, whether it names either. On the repository, and
     in any tree holding that module, the derivation must find a wrapper: losing it would drop every
     test reaching the policy only through one out of the family without a word. *)
  let policy_wrappers =
    match List.Assoc.find source_files ~equal:String.equal Policy.support_source with
    | None -> []
    | Some on_disk -> (
        match
          Test_scan.Scan_attempt.run (fun () -> Policy.wrappers (In_channel.read_all on_disk))
        with
        | Scanned wrappers -> wrappers
        | Unparsed where ->
            fail (Policy.reading_refused ~source:Policy.support_source ~where);
            []
        | Raised exn ->
            fail (Policy.reading_raised ~source:Policy.support_source ~exn);
            [])
  in
  (let found = List.Assoc.mem source_files ~equal:String.equal Policy.support_source in
   if (repository_census || found) && List.is_empty policy_wrappers then
     fail (Policy.support_lost ~found));
  let policy_named_sources = Hashtbl.create (module String) in
  let names_policy source on_disk =
    Hashtbl.find_or_add policy_named_sources source ~default:(fun () ->
        match
          Test_scan.Scan_attempt.run (fun () ->
              Policy.policy_references ~wrappers:policy_wrappers (In_channel.read_all on_disk))
        with
        | Scanned references -> not (List.is_empty references)
        | Unparsed where ->
            fail (Policy.reading_refused ~source ~where);
            false
        | Raised exn ->
            fail (Policy.reading_raised ~source ~exn);
            false)
  in
  let policy_opt_out_table = ref [] in
  let gateless = Map.of_alist_exn (module String) gateless_dirs in
  let gateless_used = ref [] in
  let gated = ref [] in
  (* The gh-ocannl-659 half: one line per stanza that runs an executable, and the per-file summary
     the golden holds. *)
  let classification = ref [] in
  let by_file = ref [] in
  (* gh-ocannl-783: one entry per derived family member -- the file, the family, the stanza, and
     whether that family's alias reaches it. The claim below is quantified over this population, so
     a derivation that stopped finding members reports an empty family rather than passing. *)
  let family_table = ref [] in
  let manual_aliases = ref [] in
  let stall_probe_units = ref [] in
  let manual_isolation_violations = ref (Set.empty (module String)) in
  let placed_subjects = ref 0 in
  let subject_floor = ref 0 in
  (* The two readers' POPULATIONS, each stanza by the file and line it opens at, so that the
     relationship checked below is "the same stanzas" and not "as many stanzas". Two totals compared
     as numbers say nothing about WHICH stanza either reader is alone on, and a gap of one absorbs a
     different stanza dropping out of enforcement (Codex P2, round 2), which is why gh-ocannl-690
     itemised the gap on stderr rather than leaving it as arithmetic. Identities rather than counts
     is also what keeps this off the churn treadmill gh-ocannl-701 took the scans off: a test added
     anywhere moves both lists together. *)
  let walk_places = ref [] in
  let floor_names = ref [] in
  (* Kept apart on purpose: a stanza declaring neither is the hole gh-ocannl-659 is about, while a
     marker the scan could not place is the scan going blind to it -- and a claim that conflated the
     two would pass while the second was true. *)
  let xor_violations = ref 0 in
  let marker_holes = ref 0 in
  let recorded_violations = ref 0 in
  let gate_table = ref [] in
  let read_table = ref [] in
  let exempt_read_table = ref [] in
  (* The scanner sources are derived from the same repo-wide rule property that makes a rule a
     member of [@scans], but their directory descent comes from [per_directory] below. A new scan
     therefore joins the diagnostic check with no source list to update. *)
  let scanner_sources = ref (Set.empty (module String)) in
  (* Every relative lock name of the walk -- as spelled, the directory it applies to, the path dune
     resolves it to, and where it was written -- compared across directories once every dune file is
     read. *)
  let relative_lock_sites = ref [] in
  (* gh-ocannl-2382: backend-default definitions (on library stanzas) and readers (on program
     stanzas), cross-checked after every dune file is read. *)
  let backend_default_defs = ref [] in
  let backend_default_readers = ref [] in
  (* Every `(env_var ...)` under a sexp, at any depth. *)
  let rec env_vars_in = function
    | Sexp.List [ Sexp.Atom "env_var"; Sexp.Atom name ] -> [ name ]
    | Sexp.List l -> List.concat_map l ~f:env_vars_in
    | Sexp.Atom _ -> []
  in
  (* The dependency fields, at any depth -- `(deps ...)` of a rule inside a `(subdir ...)` as much
     as of a top-level test, and `(preprocessor_deps ...)` of a library. Not recursing INTO one
     keeps the count below a partition of the file's declarations rather than a double count. *)
  let rec dep_fields = function
    | Sexp.List (Sexp.Atom (("deps" | "preprocessor_deps") as field) :: args) -> [ (field, args) ]
    | Sexp.List l -> List.concat_map l ~f:dep_fields
    | Sexp.Atom _ -> []
  in
  (* Gates can be borrowed across dune files: the optional source exporter runs bin's gate. Preserve
     every declaration's workspace-relative directory instead of comparing basenames. *)
  let gate_programs =
    List.concat_map dune_files ~f:(fun (file, on_disk) ->
        let dir = Stdlib.Filename.dirname file in
        Scan.walk dir
          (Scan.stanzas (In_channel.read_all on_disk))
          ~f:(fun dir stanza -> if gate_program stanza then [ (dir, stanza) ] else []))
  in
  let lifecycle_dune_files =
    List.map dune_files ~f:(fun (path, on_disk) -> (path, In_channel.read_all on_disk))
  in
  let module Config = Test_scan.Config_dep_resolution in
  let logging_configs =
    List.filter_map paths ~f:(fun (path, on_disk) ->
        if
          String.equal path Scan.config_file
          || not (String.equal (Stdlib.Filename.basename path) Scan.config_file)
        then None
        else
          let lines = String.split_lines (In_channel.read_all on_disk) in
          let settings = Utils.parse_config_lines ~source:path lines in
          let enabled =
            Option.exists
              (List.Assoc.find settings routine_logging_key ~equal:String.equal)
              ~f:enables_flag
          in
          Some (path, enabled))
    |> Map.of_alist_exn (module String)
  in
  let copies =
    (Config.ambient_config_source, Scan.in_subdir Config.ambient_home Scan.config_file)
    :: List.concat_map lifecycle_dune_files ~f:(fun (path, content) ->
        let dir = Stdlib.Filename.dirname path in
        Scan.copy_sources content ~name:Scan.config_file
        |> List.map ~f:(fun (subdir, source) ->
            let into = Config.under dir subdir in
            (Config.under into Scan.config_file, Config.under into source)))
  in
  (* The shared ambient copy appends comments, so its checked-in source decides this setting. Follow
     literal copies even before any test has built its directory's copy. *)
  let rec propagate_logging configs =
    let next =
      List.fold copies ~init:configs ~f:(fun acc (into, from) ->
          match Map.find configs from with
          | Some enabled when not (Map.mem acc into) -> Map.set acc ~key:into ~data:enabled
          | _ -> acc)
    in
    if Int.equal (Map.length next) (Map.length configs) then configs else propagate_logging next
  in
  let logging_configs = propagate_logging logging_configs in
  let any_logging_configs = Map.exists logging_configs ~f:Fn.id in
  let config_path directory = Config.under directory Scan.config_file in
  let has_config directory = Map.mem logging_configs (config_path directory) in
  let logging_sources = Hashtbl.create (module String) in
  let logging_units = Hash_set.Poly.create () in
  let logging_programs = Hash_set.Poly.create () in
  let source_paths = List.map source_files ~f:fst in
  (* Build identities before checking runners: a rule can run a binary from another dune file. *)
  List.iter lifecycle_dune_files ~f:(fun (dune_file, content) ->
      let dir = Config.root_normalized (Stdlib.Filename.dirname dune_file) in
      let stanzas =
        Scan.walk "" (Scan.stanzas content) ~f:(fun subdir stanza -> [ (subdir, stanza) ])
      in
      per_directory stanzas
        ~checks:
          [
            (fun subdir group ->
              let here = Config.under dir subdir in
              let directory_modules =
                Scan.directory_modules ~stanzas:group ~dir:here source_paths
              in
              List.iter group ~f:(fun stanza ->
                  if Policy.runnable stanza then
                    let head = Scan.head stanza in
                    let shared = Scan.modules_of ~directory_modules group stanza in
                    List.iter (Scan.names_of stanza) ~f:(fun name ->
                        let modules = Scan.program_modules stanza ~modules:shared ~name in
                        let source_enables_logging m =
                          List.exists (module_source_files ~dir:here stanza m) ~f:(fun (_, path) ->
                              Option.exists (List.Assoc.find sources ~equal:String.equal path)
                                ~f:(fun on_disk ->
                                  Hashtbl.find_or_add logging_sources path ~default:(fun () ->
                                      logging_source_or_refusal ~fail path ~read:(fun () ->
                                          enables_logging_in_source ~initial_env:routine_logging_env
                                            (In_channel.read_all on_disk)))))
                        in
                        if List.exists modules ~f:source_enables_logging then (
                          Hash_set.add logging_units (here, head, name);
                          if Option.exists head ~f:(List.mem Scan.program_heads ~equal:String.equal)
                          then (
                            let file, public = executable_identities stanza ~subdir:here ~name in
                            Hash_set.add logging_programs (`File file);
                            List.iter public ~f:(fun name ->
                                Hash_set.add logging_programs (`Public name)))))));
          ]);
  let links_verdict, verdict_programs = verdict_linkage lifecycle_dune_files in
  let links_stall_probe, stall_programs = stall_probe_linkage lifecycle_dune_files in
  List.iter dune_files ~f:(fun (dune_file, on_disk) ->
      let dir = match Stdlib.Filename.dirname dune_file with "." -> "" | dir -> dir in
      let content = In_channel.read_all on_disk in
      let stanzas = Scan.stanzas content in
      (* gh-ocannl-659: the exclusive or, over every stanza that runs an executable. *)
      let marker_contract = Scan.backend_marker_contract content in
      let marked =
        List.map marker_contract.Scan.contract_stanzas ~f:(fun m -> m.Scan.marker_stanza)
      in
      List.iter marked ~f:(fun m ->
          check_verdict_capture ~links_verdict ~programs:verdict_programs
            ~public_names:declared_public_names
            ~where:(Printf.sprintf "%s:%d" dune_file m.Scan.marked_line)
            ~dir:(Scan.in_subdir dir m.Scan.marked_subdir)
            m.Scan.marked_sexp);
      (* gh-ocannl-1518: a directory-wide pin reaches stanzas in other dune files, whose markers
         this one cannot speak for. *)
      List.iter (Scan.backend_env_vars_scopes content) ~f:(fun subdir ->
          Int.incr xor_violations;
          fail
            (Printf.sprintf
               "%s%s binds %s in an `(env … (env-vars …))` stanza, which fixes the backend of \
                every stanza below it, in other dune files too -- no stanza's marker can name a \
                pin made there. Pin it in the action of each stanza that needs it, and name it in \
                that stanza's marker"
               dune_file
               (if String.is_empty subdir then "" else Printf.sprintf " in `(subdir %s …)`" subdir)
               Scan.backend_env_var));
      let runs_cc = runs_cc_in marker_contract in
      (* Where a stanza of this file sits, for naming a run. *)
      let runner_where runner =
        match
          List.find marker_contract.Scan.contract_stanzas ~f:(fun m ->
              phys_equal m.Scan.marker_stanza.Scan.marked_sexp runner)
        with
        | Some m -> Printf.sprintf "%s:%d" dune_file m.Scan.marker_stanza.Scan.marked_line
        | None -> dune_file
      in
      (* gh-ocannl-1901: a program's runs are read off the command sites naming it (the boundary in
         the rule's header, above [search_home]). A stanza that can select cc and runs a command
         this reading cannot attribute to a program may be running any program, a searching one
         included, so it is refused rather than read as running none. A PATH tool handed only what
         provably names no executable of ours -- `python3 %{dep:reader.py}` -- is not such a
         command: what a script launches is beyond any reading of dune text, and the backend rule
         already holds the stanza to a declaration of what it can select. *)
      List.iter marker_contract.Scan.contract_stanzas ~f:(fun m ->
          let marked = m.Scan.marker_stanza in
          let runner = marked.Scan.marked_sexp in
          (* A stanza the backend rule reads as running nothing names no backend either, so a
             program it launches unseen runs on the configured one, cc by default (Codex P2, local
             review round 2). *)
          let runs_nothing =
            match Scan.backend_rule_of m with Scan.Runs_nothing -> true | _ -> false
          in
          if runs_cc runner || runs_nothing then
            let named_deps = Scan.named_deps_of runner in
            (* An argument this reading can say names no executable of ours: every piece of it a
               literal spelling no `.exe`, a path pform naming a file that is not one, or the target
               the rule writes. Anything else -- a text-valued pform such as `%{read:runner}`,
               `%{deps}`, a named binding -- may expand to one, so it is not (Codex P2, local
               review). *)
            let names_none_of_ours argument =
              List.for_all (Scan.pieces argument) ~f:(function
                | Scan.Literal text -> not (String.is_substring text ~substring:".exe")
                | Scan.Pform pform -> (
                    match String.lsplit2 pform ~on:':' with
                    | Some (prefix, path) ->
                        List.mem Scan.path_pforms prefix ~equal:String.equal
                        && not (String.is_substring path ~substring:".exe")
                    | None -> List.mem [ "target"; "targets" ] pform ~equal:String.equal))
            in
            let unattributed =
              List.filter_map
                (Scan.classified_command_sites_with_pins_preserving_multiplicity runner)
                ~f:(fun (_, _, site, command) ->
                  match (command, site) with
                  | (Scan.Runs _ | Scan.Runs_dependency _), _ -> None
                  | Scan.Runs_public name, _ when Set.mem declared_public_names name -> None
                  (* A PATH tool is one only while its arguments, too, provably name nothing of
                     ours: `(run cmd /c "probe.exe …")` launches one from a quoted line the shared
                     classifier reads as no path (Codex P2, local review round 2). A public name no
                     stanza of the workspace declares is such a tool too: `%{bin:env}` resolves to
                     the system's `env`, which runs what it is handed (Codex P2, staging#1681 round
                     1). *)
                  | (Scan.External | Scan.Runs_public _), _ ->
                      let rec spelled = function
                        | Scan.Program (cmd, arguments) ->
                            if List.for_all arguments ~f:names_none_of_ours then None
                            else Some (String.concat ~sep:" " (cmd :: arguments))
                        | Scan.Shell line -> Some line
                        | Scan.Elsewhere (_, site) | Scan.Unnameable (_, site) -> spelled site
                      in
                      Option.map (spelled site) ~f:(fun line -> "`" ^ line ^ "`")
                  | Scan.Unknown_directory _, Scan.Program (cmd, arguments)
                    when (match Scan.classify_command ~named_deps cmd with
                           | Scan.External -> true
                           | _ -> false)
                         && List.for_all arguments ~f:names_none_of_ours ->
                      None
                  | ( ( Scan.Unrecognized what
                      | Scan.Unknown_directory what
                      | Scan.Path_rewritten what ),
                      _ ) ->
                      Some ("`" ^ what ^ "`"))
              @ List.map (Scan.unclassified_action_heads runner) ~f:(fun (_, head) ->
                  Printf.sprintf "the action `%s`" head)
              |> List.dedup_and_sort ~compare:String.compare
            in
            if not (List.is_empty unattributed) then
              fail
                (Printf.sprintf
                   "%s:%d, the %s, can select cc and runs %s, which this check cannot attribute to \
                    a program -- it may run one that starts a search, and nothing then asks that \
                    run to pin the cc vector file. Name the program in command position, `(run \
                    %%{dep:<name>.exe} …)`, so the width rule can read which program the run is \
                    (gh-ocannl-1901)"
                   dune_file marked.Scan.marked_line marked.Scan.marked_head
                   (String.concat ~sep:", " unattributed)));
      (* And the width marker, on the stanza naming the program's modules. *)
      let width_contract =
        Scan.contained_marker_contract content ~sentinel:width_marker_sentinel
          ~parse_declaration:(fun _ ~declaration ~reason ->
            if String.equal declaration width_marker_declaration then Ok reason
            else
              Error
                [
                  Printf.sprintf "`%s` is not `%s` -- a program that depends on the width pins it"
                    declaration width_marker_declaration;
                ])
          ~belongs:(fun stanza _ ->
            match stanza.Scan.marked_head with
            | "test" | "tests" | "executable" | "executables" -> Ok ()
            | head ->
                Error
                  [
                    Printf.sprintf
                      "a `%s` stanza names no program's modules -- the width marker goes on the \
                       `(test)` or `(executable)` whose modules start the search"
                      head;
                  ])
      in
      let width_marker_where line = Printf.sprintf "%s:%d" dune_file line in
      List.iter width_contract.Scan.contract_issues ~f:(function
        | Scan.Malformed_marker { issue_line; issue_text; issue_malformed } ->
            fail
              (Printf.sprintf
                 "%s has a `%s` comment that does not parse as a marker: %s. The line reads `;%s`"
                 (width_marker_where issue_line) width_marker_sentinel
                 (Scan.marker_malformed_reason ~sentinel:width_marker_sentinel
                    ~separator_subject:"declaration"
                    ~grammar:
                      (Printf.sprintf "%s %s -- <reason>" width_marker_sentinel
                         width_marker_declaration)
                    issue_malformed)
                 issue_text)
        | Scan.Marker_in_wrong_stanza { issue_line; issue_why; _ } ->
            fail
              (Printf.sprintf "%s carries a width marker on the wrong stanza: %s"
                 (width_marker_where issue_line) issue_why)
        | Scan.Marker_outside_stanza { issue_line; _ } ->
            fail
              (Printf.sprintf
                 "%s has a width marker that sits inside no stanza -- move it inside the \
                  parentheses of the program it is about"
                 (width_marker_where issue_line))
        | Scan.Marker_outside_comment
            { issue_text_occurrences = in_text; issue_comment_occurrences = in_comments } ->
            fail
              (Printf.sprintf
                 "%s spells `%s` %d times and only %d of them are in a comment -- a width marker \
                  outside a comment declares nothing"
                 dune_file width_marker_sentinel in_text in_comments));
      let width_markers_used = ref [] in
      let width_markers_of stanza =
        List.concat_map width_contract.Scan.contract_stanzas ~f:(fun m ->
            if Sexp.equal m.Scan.marker_stanza.Scan.marked_sexp stanza then m.Scan.stanza_markers
            else [])
      in
      let words = ref (Set.empty (module String)) in
      let any_declared = ref false in
      let what_of_stanza stanza =
        (* A `(rule ...)` has no `(name ...)`, so it is named by what it runs -- which is what the
           reader has to go and look at anyway. *)
        if not (String.is_empty stanza.Scan.marked_name) then stanza.Scan.marked_name
        else
          match
            List.map stanza.Scan.marked_sites ~f:(fun s -> s.Scan.name)
            |> List.dedup_and_sort ~compare:String.compare
          with
          | [] -> "<unnamed>"
          | names -> "running " ^ String.concat ~sep:", " names
      in
      let where_of_stanza stanza =
        Printf.sprintf "%s:%d, the %s %s" dune_file stanza.Scan.marked_line stanza.Scan.marked_head
          (what_of_stanza stanza)
      in
      List.iter marker_contract.Scan.contract_issues ~f:(function
        | Scan.Malformed_marker
            { issue_line = line; issue_text = text; issue_malformed = malformed } ->
            let why = Scan.backend_marker_malformed_reason malformed in
            Int.incr xor_violations;
            fail
              (Printf.sprintf
                 "%s:%d has a `%s` comment that does not parse as a marker: %s. The line reads \
                  `;%s`"
                 dune_file line Scan.marker_sentinel why text)
        | Scan.Marker_in_wrong_stanza { issue_line = line; issue_stanza = stanza; _ } ->
            Int.incr xor_violations;
            fail
              (Printf.sprintf
                 "%s carries a backend marker at line %d and runs no executable -- the marker \
                  belongs on the stanza that RUNS it, which for an `(executable)` is its companion \
                  rule, the same placement as the `%s` dep"
                 (where_of_stanza stanza) line Scan.config_file)
        | Scan.Marker_outside_stanza _ | Scan.Marker_outside_comment _ -> ());
      List.iter marker_contract.Scan.contract_stanzas ~f:(fun marked_stanza ->
          let stanza = marked_stanza.Scan.marker_stanza in
          let where = where_of_stanza stanza in
          (* The rule itself is [Scan.backend_rule_of]: this check owns the wording of the
             diagnostics and the tallies, and the DECISION lives with the scan so that it can be put
             to a stanza the repository does not contain (gh-ocannl-690). *)
          let rule = Scan.backend_rule_of marked_stanza in
          (* gh-ocannl-1518: a backend the action fixes is the marker's to name, since every
             consumer of the markers -- `Slot_kind`'s width and slot above all -- reads the backends
             a stanza holds off its marker and never analyses its action. The decision is
             [Scan.backend_pin_issues]; the forms it reads are listed with [Scan.backend_pins]. *)
          List.iter
            (Scan.backend_pin_issues rule (Scan.backend_pins stanza.Scan.marked_sexp))
            ~f:(fun issue ->
              Int.incr xor_violations;
              match issue with
              | Scan.Pin_unread form ->
                  fail
                    (Printf.sprintf
                       "%s may fix its backend in its action through `%s`, a form this check does \
                        not read -- so no marker can be held to it. Pin the backend with `(setenv \
                        %s <backend> …)` around the run, or with `--ocannl_backend=<backend>` on a \
                        program of this workspace, and name it in the marker (gh-ocannl-1518)"
                       where form Scan.backend_env_var)
              | Scan.Pin_off_vocabulary { off_backend; off_form } ->
                  fail
                    (Printf.sprintf
                       "%s fixes its backend to `%s` through `%s`, which is none of the backends a \
                        marker can name (%s) -- pin it by its canonical name"
                       where off_backend off_form
                       (String.concat ~sep:", "
                          (List.filter Scan.marker_backends ~f:(fun b ->
                               not (String.equal b "none")))))
              | Scan.Pin_unnamed { unnamed_backend; unnamed_form; named } ->
                  fail
                    (Printf.sprintf
                       "%s pins the backend %s through `%s`, and %s -- every consumer of the \
                        markers reads a stanza's backends off its marker alone, so a batch \
                        reaching it would run %s without its slot or width. Name it: `; %s %s -- \
                        <reason>`"
                       where unnamed_backend unnamed_form
                       (match named with
                       | None -> "carries no backend marker naming it"
                       | Some words -> "its marker names " ^ String.concat ~sep:"," words)
                       unnamed_backend Scan.marker_sentinel
                       (match named with
                       | Some words when not (List.mem words "none" ~equal:String.equal) ->
                           String.concat ~sep:"," (words @ [ unnamed_backend ])
                       | _ -> unnamed_backend)));
          match rule with
          | Scan.Runs_nothing -> ()
          | Scan.Names_twice line ->
              Int.incr xor_violations;
              fail
                (Printf.sprintf
                   "%s carries more than one backend marker (the second at line %d) -- one stanza \
                    runs on one backend, so say so once"
                   where line)
          | Scan.Declares_and_names (line, m) ->
              Int.incr xor_violations;
              fail
                (Printf.sprintf
                   "%s both declares `(env_var %s)` and carries a marker at line %d saying `%s` -- \
                    those are contradictory: a stanza that names its backend has nothing for the \
                    variable to invalidate, and a stanza that selects one has no business claiming \
                    otherwise. Keep whichever is true"
                   where Scan.backend_env_var line m.Scan.backend)
          | Scan.Declares_variable ->
              Int.incr placed_subjects;
              any_declared := true;
              classification :=
                Printf.sprintf "  %-58s declares %s" where Scan.backend_env_var :: !classification
          | Scan.Names_backend (_, m) ->
              Int.incr placed_subjects;
              List.iter (String.split m.Scan.backend ~on:',') ~f:(fun word ->
                  words := Set.add !words word);
              classification :=
                Printf.sprintf "  %-58s %s -- %s" where m.Scan.backend m.Scan.reason
                :: !classification
          | Scan.Names_neither ->
              Int.incr placed_subjects;
              Int.incr xor_violations;
              fail
                (Printf.sprintf
                   "%s runs an executable and declares neither `(env_var %s)` nor a backend marker \
                    -- so `%s=cuda dune build @…` would serve this stanza's previous result as a \
                    pass. Add the declaration if the run SELECTS a backend, or the marker `; %s \
                    <%s> -- <reason>` if it names one or links none"
                   where Scan.backend_env_var Scan.backend_env_var Scan.marker_sentinel
                   (String.concat ~sep:"|" Scan.marker_backends)));
      List.iter marker_contract.Scan.contract_issues ~f:(function
        | Scan.Marker_outside_stanza { issue_line = line; issue_text = text } ->
            Int.incr marker_holes;
            fail
              (Printf.sprintf
                 "%s:%d has a backend marker that sits inside no stanza -- a comment between \
                  stanzas declares nothing; move it inside the parentheses of the stanza it is \
                  about. The line reads `;%s`"
                 dune_file line text)
        | Scan.Marker_outside_comment
            { issue_text_occurrences = in_text; issue_comment_occurrences = in_comments } ->
            Int.incr marker_holes;
            fail
              (Printf.sprintf
                 "%s spells `%s` %d times and only %d of them are in a comment this scan places -- \
                  a marker outside a comment declares nothing, and one in a comment this scan \
                  cannot see is one it will not read"
                 dune_file Scan.marker_sentinel in_text in_comments)
        | Scan.Malformed_marker _ | Scan.Marker_in_wrong_stanza _ -> ());
      (* The floor under the walk, read by the second reader that shares none of its classification
         machinery: a stanza the walk stops seeing is a stanza the rule above stops applying to,
         which looks exactly like a file with nothing to check (the gh-ocannl-665 argument, and
         config_dep_completeness' floors).

         Checked STANZA BY STANZA, not as two totals over the file. A total has slack in it, and the
         slack is not hypothetical: the raw reader recognises fewer shapes than `sites_of_stanza`
         does -- no `bash`/`system`, nothing under an unresolvable `chdir` -- so a stanza the walk
         places and this reader misses adds one to the walk's count and nothing to the floor, which
         is exactly enough to absorb a DIFFERENT stanza silently dropping out of enforcement (Codex
         P2, round 2). Asked per stanza, the two answers are about the same stanza and cannot be
         traded against a third; and the raw reader's narrower vocabulary degrades to a weaker floor
         for the stanzas it cannot see, rather than to a hole somewhere else in the file. *)
      List.iter marked ~f:(fun stanza ->
          let identity =
            Printf.sprintf "%s:%d, the %s %s" dune_file stanza.Scan.marked_line
              stanza.Scan.marked_head
              (if String.is_empty stanza.Scan.marked_name then "<unnamed>"
               else stanza.Scan.marked_name)
          in
          if stanza.Scan.marked_raw_subject && List.is_empty stanza.Scan.marked_sites then (
            Int.incr marker_holes;
            fail
              (Printf.sprintf
                 "%s: the raw text shows it running an executable and the walk placed no site for \
                  it -- it is reading the file with a hole in it, and a stanza it stops seeing is \
                  one this rule stops applying to"
                 identity));
          if stanza.Scan.marked_raw_subject then (
            Int.incr subject_floor;
            floor_names := identity :: !floor_names);
          if not (List.is_empty stanza.Scan.marked_sites) then
            walk_places :=
              ( identity,
                Printf.sprintf "%s running %s" identity
                  (String.concat ~sep:", "
                     (List.map stanza.Scan.marked_sites ~f:(fun s -> s.Scan.name))) )
              :: !walk_places);
      by_file :=
        ( dune_file,
          (if !any_declared then [ "declares " ^ Scan.backend_env_var ] else [])
          @
          match Set.to_list !words with
          | [] -> []
          | words -> [ "markers: " ^ String.concat ~sep:", " words ] )
        :: !by_file;
      (* The stanzas as dune applies them, each with the [(subdir ...)] it sits under.
         [marked_stanzas] makes the same descent as the backend subject scan; this is the one input
         to [per_directory] below, so every directory-scoped check consumes the same groups. *)
      let file_stanzas = List.map marked ~f:(fun m -> (m.Scan.marked_subdir, m.Scan.marked_sexp)) in
      let directory_checks = ref [] in
      let check_per_directory check = directory_checks := check :: !directory_checks in
      (* Runner identities are written relative to the DUNE FILE, so the raw `(subdir …)` path is
         what qualifies them -- not the repository-relative directory the modules are looked up
         in. *)
      (* Each candidate runner with the SUBDIRECTORY it was found in: the path a rule writes is
         relative to where the rule lives, so `(subdir a (rule … probe.exe))` and
         `(subdir b (rule … probe.exe))` name different programs and only the pair says which
         (gh-ocannl-747, Codex P2 round 3). *)
      let all_group_runners = file_stanzas in
      (* gh-ocannl-2382: backend-default dependency markers, checked through the shared
         contained-marker contract and cross-checked across files after the walk. *)
      let default_contract = Scan.default_marker_contract content in
      List.iter default_contract.Scan.contract_issues ~f:(function
        | Scan.Malformed_marker { issue_line; issue_text; issue_malformed } ->
            fail
              (Printf.sprintf
                 "%s:%d has a `%s` comment that does not parse as a marker: %s. The line reads \
                  `;%s`"
                 dune_file issue_line Scan.default_marker_sentinel
                 (Scan.default_marker_malformed_reason issue_malformed)
                 issue_text)
        | Scan.Marker_in_wrong_stanza { issue_line; issue_why; _ } ->
            fail
              (Printf.sprintf "%s:%d carries a backend-default marker on the wrong stanza: %s"
                 dune_file issue_line issue_why)
        | Scan.Marker_outside_stanza { issue_line; _ } ->
            fail
              (Printf.sprintf
                 "%s:%d has a backend-default marker that sits inside no stanza -- move it inside \
                  the parentheses of the stanza it is about"
                 dune_file issue_line)
        | Scan.Marker_outside_comment
            { issue_text_occurrences = in_text; issue_comment_occurrences = in_comments } ->
            fail
              (Printf.sprintf
                 "%s spells `%s` %d times and only %d of them are in a comment -- a \
                  backend-default marker outside a comment declares nothing"
                 dune_file Scan.default_marker_sentinel in_text in_comments));
      let backend_reach_of_marked_contract m =
        match Scan.backend_rule_of m with
        | Scan.Declares_variable -> `Any
        | Scan.Names_backend (_, body) | Scan.Declares_and_names (_, body) ->
            `Fixed (String.split body.Scan.backend ~on:',')
        | Scan.Runs_nothing | Scan.Names_twice _ | Scan.Names_neither -> `Fixed []
      in
      let backend_reach_of_location ~subdir ~line =
        match
          List.find marker_contract.Scan.contract_stanzas ~f:(fun m ->
              String.equal m.Scan.marker_stanza.Scan.marked_subdir subdir
              && Int.equal m.Scan.marker_stanza.Scan.marked_line line)
        with
        | None -> `Fixed []
        | Some m -> backend_reach_of_marked_contract m
      in
      let backend_reach_of_runner runner =
        match
          List.find marker_contract.Scan.contract_stanzas ~f:(fun m ->
              phys_equal m.Scan.marker_stanza.Scan.marked_sexp runner)
        with
        | None -> `Fixed []
        | Some m -> backend_reach_of_marked_contract m
      in
      let merge_reach a b =
        match (a, b) with
        | `Any, _ | _, `Any -> `Any
        | `Fixed xs, `Fixed ys -> `Fixed (List.dedup_and_sort (xs @ ys) ~compare:String.compare)
      in
      List.iter default_contract.Scan.contract_stanzas ~f:(fun m ->
          let stanza = m.Scan.marker_stanza in
          let seen_reader_names = ref (Set.empty (module String)) in
          List.iter m.Scan.stanza_markers ~f:(fun marker ->
              match marker.Scan.contained_value with
              | Scan.Default_definition
                  { default_name; default_backends; default_targets; default_reason = _ } ->
                  let def_dir = Scan.in_subdir dir stanza.Scan.marked_subdir in
                  let select_arms = Scan.select_arms stanza.Scan.marked_sexp in
                  backend_default_defs :=
                    ( default_name,
                      default_backends,
                      default_targets,
                      dune_file,
                      marker.Scan.contained_line,
                      def_dir,
                      select_arms )
                    :: !backend_default_defs
              | Scan.Default_reader { default_name; default_reason = _ } ->
                  if Set.mem !seen_reader_names default_name then
                    fail
                      (Printf.sprintf
                         "%s:%d names the backend default `%s` more than once on the same stanza \
                          -- drop the duplicate reader marker"
                         dune_file marker.Scan.contained_line default_name)
                  else (
                    seen_reader_names := Set.add !seen_reader_names default_name;
                    let reach =
                      match stanza.Scan.marked_head with
                      | "executable" | "executables" ->
                          let runners =
                            Scan.program_runners ~subdir:stanza.Scan.marked_subdir
                              ~runner_stanzas:all_group_runners stanzas stanza.Scan.marked_sexp
                            |> List.concat_map ~f:snd |> List.map ~f:fst
                          in
                          List.fold runners ~init:(`Fixed []) ~f:(fun acc runner ->
                              merge_reach acc (backend_reach_of_runner runner))
                      | _ ->
                          backend_reach_of_location ~subdir:stanza.Scan.marked_subdir
                            ~line:stanza.Scan.marked_line
                    in
                    backend_default_readers :=
                      ( default_name,
                        dune_file,
                        marker.Scan.contained_line,
                        Printf.sprintf "%s %s" stanza.Scan.marked_head
                          (if String.is_empty stanza.Scan.marked_name then "<unnamed>"
                           else stanza.Scan.marked_name),
                        reach )
                      :: !backend_default_readers)));
      (* gh-ocannl-800: collect the executable each repository-wide scan rule runs. Dune's main
         module contract makes [foo.exe] come from [foo.ml]; the source lookup below holds that
         relationship against the files this run was actually handed. This is deliberately a
         callback on the gh-ocannl-813 seam: a scan rule under [(subdir ...)] cannot fall out by
         needing one more private descent. The relationship is asked of any tree, as the header of
         [repository_census] says relationships are: only the census equality over the collected set
         is a statement about the repository, so a synthetic tree can carry the refusals' controls
         (gh-ocannl-1233). *)
      check_per_directory (fun subdir group ->
          List.iter group ~f:(fun stanza ->
              if is_repo_wide_scan stanza then (
                let executables =
                  Scan.sites_of_stanza subdir stanza
                  |> List.concat_map ~f:(fun site -> site.Scan.executables)
                  |> List.dedup_and_sort ~compare:String.compare
                in
                if List.is_empty executables then
                  fail
                    (Printf.sprintf
                       "%s%s is a repository-wide scan rule and this check cannot name the scanner \
                        executable it runs -- a scanner source it cannot name is one whose refusal \
                        diagnostics it cannot cover"
                       dune_file
                       (if String.is_empty subdir then "" else " in `(subdir " ^ subdir ^ " ...)`"));
                List.iter executables ~f:(fun executable ->
                    let executable_path =
                      Scan.in_subdir (Scan.in_subdir dir subdir) executable |> normalize_path
                    in
                    match String.chop_suffix executable_path ~suffix:".exe" with
                    | None ->
                        fail
                          (Printf.sprintf
                             "%s%s runs `%s` from a repository-wide scan rule, which is not an \
                              executable name this check can relate to a scanner source"
                             dune_file
                             (if String.is_empty subdir then ""
                              else " in `(subdir " ^ subdir ^ " ...)`")
                             executable)
                    | Some stem ->
                        let source = String.lowercase (stem ^ ".ml") in
                        if List.Assoc.mem sources source ~equal:String.equal then
                          scanner_sources := Set.add !scanner_sources source
                        else
                          fail
                            (Printf.sprintf
                               "%s runs the repository scanner `%s`, and this check was handed no \
                                `%s` source to inspect for refusal diagnostics -- add the \
                                scanner's directory to the source globs"
                               dune_file executable source)))));
      (* The ambient gate, per directory AND per alias (gh-ocannl-652). Per SUBDIRECTORY too: a
         `(subdir child …)` group defines aliases in `child`, and a gate at the top level is a gate
         for the top level -- so a family alias written inside the group could otherwise serve its
         member from cache with a rejected spelling ambient, which is the whole failure
         gh-ocannl-652 closed (Codex P1, round 4). *)
      check_per_directory (fun subdir here ->
          let where =
            if String.is_empty subdir then dune_file
            else Printf.sprintf "%s, in `(subdir %s …)`" dune_file subdir
          in
          let gated_here =
            gated_aliases ~subdir:(Scan.in_subdir dir subdir) ~programs:gate_programs here
          in
          let entries = entry_points here in
          List.iter here ~f:(fun s ->
              List.iter (misspelled_training_locks s) ~f:(fun spelled ->
                  fail
                    (Printf.sprintf
                       "%s%s names the training lock as `%s` on %s -- dune resolves a lock name \
                        without a leading `/` against the directory the stanza applies to, so it \
                        is a different lock from every other directory's and the OpenMP pools it \
                        keeps apart overlap across directories; spell it `%s`"
                       dune_file
                       (if String.is_empty subdir then ""
                        else Printf.sprintf ", in `(subdir %s …)`" subdir)
                       spelled
                       (match aliases_of s with
                       | [] -> "a stanza on no alias"
                       | aliases -> String.concat ~sep:", " aliases)
                       training_lock)));
          (* Every other relative lock name, for the cross-directory comparison after the walk. A
             misspelled training lock is refused above already. A pform is refused here: dune
             expands it before resolving the name, so which lock it is -- and whether another
             directory's spelling is the same one -- cannot be read from the file. *)
          List.iter here ~f:(fun s ->
              List.iter (relative_locks s) ~f:(fun spelled ->
                  if String.is_substring spelled ~substring:"%{" then
                    fail
                      (Printf.sprintf
                         "%s%s names the lock `%s`, built from a pform this scan does not expand \
                          -- whether it is one lock with another directory's cannot be read; spell \
                          the lock literally"
                         dune_file
                         (if String.is_empty subdir then ""
                          else Printf.sprintf ", in `(subdir %s …)`" subdir)
                         spelled)
                  else if not (String.equal (Stdlib.Filename.basename spelled) training_lock_name)
                  then
                    let directory = Scan.in_subdir dir subdir in
                    relative_lock_sites :=
                      ( spelled,
                        directory,
                        normalize_path (Scan.in_subdir directory spelled),
                        if String.is_empty subdir then dune_file
                        else Printf.sprintf "%s, in `(subdir %s …)`" dune_file subdir )
                      :: !relative_lock_sites));
          (* The lock (Codex P1 round 4): a gate in a directory whose actions take it has to take it
             too. Since this check receives a directory group, a group's unlocked gate cannot hide
             behind the outer [(subdir ...)] form (Codex P2, round 5). *)
          if List.exists here ~f:takes_training_lock then
            List.iter here ~f:(fun s ->
                if
                  is_gate ~subdir:(Scan.in_subdir dir subdir) ~programs:gate_programs ~stanzas:here
                    s
                  && not (takes_training_lock s)
                then
                  fail
                    (Printf.sprintf
                       "%s%s serializes its actions on `%s` and its gate on `%s` does not take the \
                        lock -- the one unlocked action in a directory of locked ones is what the \
                        next training test gets copied from; add `(locks %s)` to it"
                       dune_file
                       (if String.is_empty subdir then ""
                        else Printf.sprintf ", in `(subdir %s …)`" subdir)
                       training_lock
                       (String.concat ~sep:", " (aliases_of s))
                       training_lock));
          List.iter entries ~f:(fun alias ->
              if Set.mem gated_here alias then gated := (where, alias) :: !gated
                (* The exemption is a statement about ONE directory -- `benchmarks/dune` runs
                   python3 over the orchestrator's own tests and links no OCANNL executable -- and a
                   `(subdir …)` group of that file is a different directory, whose stanzas the
                   recorded reason says nothing about (Codex P2, round 7). Applying it there would
                   exempt a nested OCANNL-linked test on the strength of its parent's reason. *)
              else if
                String.is_empty subdir
                && Option.exists (Map.find gateless dune_file) ~f:(fun (aliases, _) ->
                    Option.value_map aliases ~default:true ~f:(fun aliases ->
                        List.mem aliases alias ~equal:String.equal
                        && configuration_free_canary_alias ~subdir:(Scan.in_subdir dir subdir)
                             ~stanzas:here alias))
              then
                let aliases, _ = Map.find_exn gateless dune_file in
                gateless_used :=
                  (dune_file, Option.map aliases ~f:(fun _ -> alias)) :: !gateless_used
              else
                fail
                  (Printf.sprintf
                     "%s has actions on the `%s` alias and no ambient gate reaches it -- nothing \
                      there declares a rejected environment spelling, so `ocannl_backend=cuda dune \
                      build @%s` would serve that directory's cached results with the fatal \
                      startup check never reached; copy the `env_spelling_gate` stanza for that \
                      alias from a neighbour, depend on the gate's alias from the rule, or exempt \
                      the directory by name with the reason"
                     where alias
                     (if String.equal alias "runtest" then
                        Scan.in_subdir
                          (Stdlib.Filename.dirname dune_file)
                          (Scan.in_subdir subdir alias)
                      else alias)));
          (* Each suite's members, against what it aggregates -- in the directory that defines
             it. *)
          (* Less the per-module inline-test aliases (gh-ocannl-1037), which go the other way: the
             library's generated action already runs every module on `runtest`, so aggregating one
             would run its tests twice. An alias only such rules attach to is left out here, and the
             inline-test check below refuses it in the aggregate. *)
          let inline_only =
            let libraries = List.map (inline_test_libraries here) ~f:fst in
            let runs_inline_tests stanza =
              not (List.is_empty (inline_runner_runs ~libraries stanza))
            in
            List.filter entries ~f:(fun alias ->
                match
                  List.filter here ~f:(fun s -> List.mem (aliases_of s) alias ~equal:String.equal)
                with
                | [] -> false
                | attached -> List.for_all attached ~f:runs_inline_tests)
          in
          List.iter suites ~f:(fun suite ->
              let reaches = aliases_reached_from here suite in
              List.iter entries ~f:(fun alias ->
                  if
                    member_of suite alias
                    && (not (Set.mem reaches alias))
                    && not (List.mem inline_only alias ~equal:String.equal)
                  then
                    fail
                      (Printf.sprintf
                         "%s attaches a rule to `%s` that the `%s` alias does not aggregate -- \
                          `dune build @%s` would skip it silently; list `(alias %s)` in the \
                          `(alias (name %s) (deps …))` stanza"
                         dune_file alias suite suite alias suite)));
          (* gh-ocannl-2895: hand-run `manual-*` aliases and deliberate GPU-stall executables
             linking `gpu_recovery` stay unreachable from `slow`, `runtest`, `train`, plain `dune
             build` and every other rule: no stanza may depend on a `manual-*` alias, every
             `manual-*` rule must be target-free, and every runner of a `gpu_recovery`-linked
             executable across all scanned dune files must be an exclusively `manual-*`, target-free
             `(rule)`. *)
          let record_manual_violation () =
            manual_isolation_violations := Set.add !manual_isolation_violations dune_file
          in
          List.iter entries ~f:(fun alias ->
              if is_manual_alias alias then manual_aliases := (where, alias) :: !manual_aliases);
          let stanza_dir = normalize_path (Scan.in_subdir dir subdir) in
          let refuse_attached_to_runtest ~names head =
            List.iter names ~f:(fun name ->
                stall_probe_units := (where, name) :: !stall_probe_units);
            record_manual_violation ();
            fail
              (Printf.sprintf
                 "%s declares `%s` as a (%s) stanza linking `%s`, which attaches it to `runtest` \
                  -- real GPU-stall tests must be hand-run `(executable)` stanzas on `manual-*` \
                  aliases (gh-ocannl-2895)"
                 where (String.concat ~sep:", " names) head stall_probe_library)
          in
          List.iter here ~f:(fun stanza ->
              List.iter (stanza_alias_deps stanza) ~f:(fun dep ->
                  if is_manual_alias (Stdlib.Filename.basename dep) then (
                    record_manual_violation ();
                    fail
                      (Printf.sprintf
                         "%s depends on hand-run alias `%s` -- no stanza may depend on a \
                          `manual-*` alias (gh-ocannl-2895)"
                         where dep)));
              List.iter (aliases_of stanza) ~f:(fun alias ->
                  if is_manual_alias alias && not (rule_is_target_free stanza) then (
                    record_manual_violation ();
                    fail
                      (Printf.sprintf
                         "%s attaches `%s` to a rule that declares or may infer targets -- a \
                          hand-run `manual-*` rule must be target-free (`(no-infer ...)` with no \
                          `target`/`targets`) so plain `dune build` cannot run it (gh-ocannl-2895)"
                         where alias)));
              (if links_stall_probe stanza then
                 match Scan.head stanza with
                 | Some (("test" | "tests") as head) ->
                     refuse_attached_to_runtest ~names:(Scan.names_of stanza) head
                 | Some "library" when Option.is_some (Scan.field stanza "inline_tests") ->
                     refuse_attached_to_runtest ~names:(Scan.names_of stanza) "library inline_tests"
                 | Some ("executable" | "executables") ->
                     List.iter (Scan.names_of stanza) ~f:(fun name ->
                         stall_probe_units := (where, name) :: !stall_probe_units)
                 | _ -> ());
              match Scan.head stanza with
              | Some (("rule" | "test" | "tests") as head) ->
                  let linked_stall =
                    linked_program_of_site
                      ~links:(fun () -> links_stall_probe stanza)
                      ~programs:stall_programs ~public_names:declared_public_names ~dir:stanza_dir
                      ~head
                  in
                  let stall_runs =
                    Scan.classified_command_sites_with_pins_preserving_multiplicity stanza
                    |> List.filter_map ~f:linked_stall
                    |> List.dedup_and_sort ~compare:String.compare
                  in
                  let is_exclusively_manual_rule =
                    String.equal head "rule"
                    && (match aliases_of stanza with
                      | [ alias ] -> is_manual_alias alias
                      | _ -> false)
                    && rule_is_target_free stanza
                  in
                  if not is_exclusively_manual_rule then
                    List.iter stall_runs ~f:(fun program ->
                        record_manual_violation ();
                        fail
                          (Printf.sprintf
                             "%s runs real-stall executable `%s` (linking `%s`) outside an \
                              exclusively `manual-*`, target-free `(rule)` -- stall executables \
                              must run only from target-free `(rule (alias manual-...))` stanzas \
                              (gh-ocannl-2895)"
                             where program stall_probe_library))
              | _ -> ()));
      (* The scans family, the same question asked of the repo-wide scans (gh-ocannl-703): the rule
         that diffs a scan's output against its golden is the one that fails, so it is the one
         `@scans` has to reach. The producers are recognized by what they read rather than by name,
         so a scan added tomorrow is asked about too. *)
      let scans_reaches = aliases_reached_from stanzas scans_suite in
      List.iter stanzas ~f:(fun producer ->
          if is_repo_wide_scan producer then
            (* A producer the family already aggregates directly needs no separate checker at all:
               declaring a target says where its diagnostics go, not that a second rule judges them
               -- a scan can assert by exit status and still write one (Codex P2, round 8). Asked
               before the target hunt, so both shapes are accepted the same way. *)
            (* The targets a second rule could be JUDGING. A response file the rule wrote for its
               own action is not one, and it is subtracted before the emptiness question rather
               than inside the iteration: a scan whose only target is its response file would
               otherwise reach the loop, iterate over nothing and pass -- the round-4 fail-open
               again, one shape over. *)
            let judged_targets =
              List.filter (targets_of producer) ~f:(Fn.non (is_own_response_file producer))
            in
            if List.exists (aliases_of producer) ~f:(Set.mem scans_reaches) then ()
            else if List.is_empty judged_targets then
              (* A scan that declares no target writes and checks in one action -- the `no-infer`
                 shape this repository uses elsewhere, or an assertion by exit status. There is no
                 second rule to look for, so the family has to aggregate THIS rule's own alias;
                 iterating over its (empty) target list would have passed it silently, which is the
                 fail-open Codex found in round 4. *)
              if not (List.exists (aliases_of producer) ~f:(Set.mem scans_reaches)) then
                fail
                  (Printf.sprintf
                     "%s has a rule that inventories the repository -- a repo-wide scan -- and \
                      declares no target, so it checks its own output in its action, and the `%s` \
                      alias does not aggregate the alias it sits on (%s): `dune build @%s/%s` \
                      would skip it silently. List its alias in the `(alias (name %s) (deps …))` \
                      stanza"
                     dune_file scans_suite
                     (match aliases_of producer with
                     | [] -> "none"
                     | aliases -> String.concat ~sep:", " aliases)
                     (Stdlib.Filename.dirname dune_file)
                     scans_suite scans_suite)
              else ()
            else
              List.iter judged_targets ~f:(fun target ->
                  let checkers =
                    List.filter stanzas ~f:(fun s ->
                        is_golden_diff s
                        && Option.value_map (Scan.field s "action") ~default:false ~f:(fun args ->
                            List.exists args ~f:(diffs_file ~named:(named_deps s) target)))
                  in
                  let aliases = List.concat_map checkers ~f:aliases_of in
                  if not (List.exists aliases ~f:(Set.mem scans_reaches)) then
                    fail
                      (Printf.sprintf
                         "%s inventories the repository to produce `%s` -- a repo-wide scan -- and \
                          no rule the `%s` alias aggregates diffs it against its golden: `dune \
                          build @%s/%s` would skip it silently. Give the diff rule `(alias \
                          runtest-<name>)` -- that alias and no other -- and list `(alias \
                          runtest-<name>)` in BOTH the `(alias (name runtest) (deps …))` and the \
                          `(alias (name %s) (deps …))` stanzas"
                         dune_file target scans_suite
                         (Stdlib.Filename.dirname dune_file)
                         scans_suite scans_suite)));
      (* The focused aggregates (gh-ocannl-783): the same completeness question, asked of two more
         families whose membership is derived from what the member stanza declares. `file_stanzas`
         uses the same per-directory reading the gate check above uses.

         Every unit the file builds, each in the subdirectory dune applies it to. The whole file's
         stanzas go in, since the rule that runs an executable need not sit in its group. *)
      let units =
        List.concat_map file_stanzas ~f:(fun (subdir, stanza) ->
            family_units file_stanzas ~subdir stanza)
      in
      (* The Metal derivation reads the MARKED stanza, whatever kind it is. For an `(executable)`
         the marker's required placement is the rule that runs it (gh-ocannl-659), so a Metal test
         in that form carries its marker on an unnamed `(rule …)`: asking the question of the
         executable stanza instead would find no marker and let the family omit the test while this
         scan passed (Codex P2, round 1). Whatever stanza carries the marker is the member -- every
         unit of it, since a marker is a statement about the stanza. *)
      let metal_stanzas =
        List.filter_map marker_contract.Scan.contract_stanzas ~f:(fun marked_stanza ->
            let stanza = marked_stanza.Scan.marker_stanza in
            match Scan.backend_rule_of marked_stanza with
            | Scan.Names_backend (_, body) | Scan.Declares_and_names (_, body) ->
                (* The marker admits several words, comma-separated, where a stanza honestly names
                   two backends -- so membership is "names metal among them", not "is spelled
                   metal". *)
                if List.mem (String.split body.Scan.backend ~on:',') "metal" ~equal:String.equal
                then Some (stanza.Scan.marked_subdir, stanza.Scan.marked_sexp)
                else None
            | Scan.Runs_nothing | Scan.Declares_variable | Scan.Names_twice _ | Scan.Names_neither
              ->
                None)
      in
      let metal_members =
        List.filter units ~f:(fun u ->
            List.exists metal_stanzas ~f:(fun (subdir, stanza) ->
                String.equal subdir u.unit_subdir && phys_equal stanza u.unit_stanza))
      in
      let lifecycle_contract = Lifecycle.contract ~files:lifecycle_dune_files content in
      List.iter (Lifecycle.issues lifecycle_contract) ~f:(fun why -> fail (dune_file ^ ": " ^ why));
      let declared_lifecycle = Lifecycle.members lifecycle_contract in
      let lifecycle_members =
        List.filter units ~f:(fun u ->
            List.exists declared_lifecycle ~f:(fun (subdir, stanza, name) ->
                String.equal subdir u.unit_subdir && Sexp.equal stanza u.unit_stanza
                && Option.equal String.equal (Some name) u.unit_name))
      in
      let logging_config subdir stanza =
        any_logging_configs
        && List.exists (Scan.sites_of_stanza subdir stanza) ~f:(fun site ->
            match site.Scan.kind with
            | Scan.Test | Scan.Inline_tests | Scan.Runs_executable ->
                let here = Config.under dir (Scan.in_subdir site.Scan.subdir site.Scan.cwd) in
                Option.exists (Config.nearest_config ~has_config here) ~f:(fun directory ->
                    Map.find_exn logging_configs (config_path directory))
            | Scan.Unreadable_command | Scan.Unreadable_directory | Scan.Unclassified_action ->
                false)
      in
      let logging_members =
        List.concat_map units ~f:(fun u ->
            let stanza = u.unit_stanza in
            let head = Scan.head stanza in
            let here = Config.under dir u.unit_subdir in
            let source_enables =
              Option.exists u.unit_name ~f:(fun name ->
                  Hash_set.mem logging_units (here, head, name))
              || List.exists (Scan.runs_of ~subdir:here stanza) ~f:(fun (program, _) ->
                  Hash_set.mem logging_programs program)
            in
            if source_enables || logging_action stanza || logging_config u.unit_subdir stanza then
              let aliases =
                match head with
                | Some ("test" | "tests" | "library") -> u.unit_aliases
                | Some "rule" ->
                    u.unit_aliases @ judges_of_runner file_stanzas (u.unit_subdir, stanza)
                | _ -> []
              in
              List.filter_map aliases ~f:(fun ((subdir, alias) as entry) ->
                  Option.some_if
                    (List.exists [ "runtest"; "slow"; "train" ] ~f:(fun suite ->
                         member_of suite alias))
                    { u with unit_subdir = subdir; unit_aliases = [ entry ]; unit_identity = alias })
            else [])
        |> List.dedup_and_sort ~compare:(fun a b ->
            Poly.compare (a.unit_subdir, a.unit_identity) (b.unit_subdir, b.unit_identity))
      in
      (* gh-ocannl-1104: the programs whose own modules name the numerics policy, each by its
         [(subdir …)], stanza and name; the opt-outs the file declares; and what each directory's
         family stanza lists, for the reverse direction of the check. *)
      let policy_contract = Policy.opt_out_contract content in
      List.iter (Policy.issues policy_contract) ~f:(fun why -> fail (dune_file ^ ": " ^ why));
      let logging_listed = ref [] in
      let policy_named = ref [] in
      let policy_listed = ref [] in
      check_per_directory (fun subdir group ->
          let here = Scan.in_subdir dir subdir in
          let directory_modules =
            Scan.directory_modules ~stanzas:group ~dir:here (List.map source_files ~f:fst)
          in
          (* The ambient gate's own aliases are the one entry no member answers for: every family
             stanza lists one, so the stanza is rerun when the environment changes. *)
          let gates =
            List.concat_map group ~f:(fun stanza ->
                if is_gate ~subdir ~stanzas:group stanza then aliases_of stanza else [])
            @ List.map (Set.to_list (gate_generated_names group)) ~f:(fun name -> "runtest-" ^ name)
          in
          List.iter group ~f:(fun stanza ->
              if
                Option.equal String.equal (Scan.alias_stanza_name stanza)
                  (Some routine_logging_family.family_alias)
              then
                List.iter (Scan.alias_deps stanza) ~f:(fun alias ->
                    if not (List.mem gates alias ~equal:String.equal) then
                      logging_listed :=
                        (subdir, alias, Scan.field stanza "enabled_if") :: !logging_listed));
          policy_listed :=
            ( subdir,
              List.filter (Policy.listed group) ~f:(fun (_, alias) ->
                  not (List.mem gates alias ~equal:String.equal)) )
            :: !policy_listed;
          List.iter group ~f:(fun stanza ->
              if Policy.runnable stanza then
                let programs =
                  match
                    Scan.stanza_programs ~subdir ~runner_stanzas:all_group_runners
                      ~directory_modules group stanza
                  with
                  | Some declared ->
                      List.map declared.Scan.programs ~f:(fun p ->
                          (p.Scan.program, p.Scan.own_modules))
                  | None ->
                      let modules = Scan.modules_of ~directory_modules group stanza in
                      List.map (Scan.names_of stanza) ~f:(fun name -> (name, modules))
                in
                List.iter programs ~f:(fun (name, modules) ->
                    if
                      List.exists modules ~f:(fun m ->
                          List.exists (Policy.module_sources stanza m) ~f:(fun file ->
                              let source = String.lowercase (Scan.in_subdir here file) in
                              Option.value_map
                                (List.Assoc.find sources ~equal:String.equal source)
                                ~default:false ~f:(names_policy source)))
                    then policy_named := (subdir, stanza, name) :: !policy_named)));
      let policy_opt_outs = Policy.opt_outs policy_contract in
      let opt_out_of u =
        List.find_map policy_opt_outs ~f:(fun (subdir, stanza, opt_out) ->
            Option.some_if
              (String.equal subdir u.unit_subdir && Sexp.equal stanza u.unit_stanza)
              opt_out)
      in
      (* An executable's units also count the golden diffs judging what it writes
         ([diff_judge_aliases]): for this family that is how such a program is run as a test, and
         the alias that reaches it. *)
      let policy_units () =
        List.map units ~f:(fun u ->
            match (Scan.head u.unit_stanza, u.unit_name) with
            | Some ("executable" | "executables"), Some name ->
                let judges =
                  diff_judge_aliases file_stanzas
                    ~identities:(executable_identities u.unit_stanza ~subdir:u.unit_subdir ~name)
                in
                { u with unit_aliases = u.unit_aliases @ judges }
            | _ -> u)
        |> List.filter ~f:(fun u ->
            Policy.runs_as_test u.unit_stanza ~aliases:(List.map u.unit_aliases ~f:snd)
            && List.exists !policy_named ~f:(fun (subdir, stanza, name) ->
                String.equal subdir u.unit_subdir && Sexp.equal stanza u.unit_stanza
                && Option.equal String.equal (Some name) u.unit_name))
      in
      let family_reaches = Hashtbl.create (module String) in
      let family_directory family subdir = family.family_alias ^ "\t" ^ subdir in
      check_per_directory (fun subdir here ->
          List.iter families ~f:(fun family ->
              Hashtbl.set family_reaches ~key:(family_directory family subdir)
                ~data:(aliases_reached_from here family.family_alias)));
      let check_family_members () =
        List.iter !logging_listed ~f:(fun (subdir, alias, condition) ->
            if
              not
                (List.exists logging_members ~f:(fun u ->
                     List.mem u.unit_aliases (subdir, alias) ~equal:Poly.equal))
            then
              fail
                (Printf.sprintf
                   "%s: @routine-logging lists %s, which has no detected routine logging input"
                   dune_file alias)
            else if
              not
                (List.exists file_stanzas ~f:(fun (member_subdir, member) ->
                     String.equal member_subdir subdir
                     && (List.mem (aliases_of member) alias ~equal:String.equal
                        || Option.exists
                             (String.chop_prefix alias ~prefix:"runtest-")
                             ~f:(Set.mem (generated_runtest_names [ member ])))
                     && Policy.same_condition ~listing:condition ~member))
            then
              fail
                (Printf.sprintf
                   "%s: @routine-logging lists %s under a different enabled_if than its test alias"
                   dune_file alias));
        let policy_units = policy_units () in
        let policy_members = List.filter policy_units ~f:(fun u -> Option.is_none (opt_out_of u)) in
        List.iter
          [
            (metal_family, metal_members);
            (lifecycle_family, lifecycle_members);
            (routine_logging_family, logging_members);
            (policy_family, policy_members);
          ]
          ~f:(fun (family, members) ->
            (* Reachability PER DIRECTORY, from the stanzas dune applies there: a `(subdir child …)`
               group may carry its own `(alias (name <family>) …)`, and the root recursive
               `@<family>` build reaches it, so a member there is correctly wired (Codex P2, round
               2). Which directory is asked comes from the ALIAS, not from the member: an executable
               in a subdirectory run by a top-level rule is aggregated by a top-level family stanza
               (Codex P2, round 3). What is never right is reaching an alias from a directory that
               does not define it, which is what asking the file as a whole would have allowed. *)
            let reached (subdir, alias) =
              match Hashtbl.find family_reaches (family_directory family subdir) with
              | Some reached -> Set.mem reached alias
              | None -> false
            in
            List.iter members ~f:(fun u ->
                let aggregated = List.exists u.unit_aliases ~f:reached in
                family_table :=
                  (dune_file, family.family_alias, u.unit_identity, aggregated) :: !family_table;
                if not aggregated then
                  fail
                    (Printf.sprintf
                       "%s: the %s%s %s, and the `%s` alias does not reach it -- `dune build @%s` \
                        would skip it silently. List %s, adding an `(alias (name %s) (deps …))` \
                        stanza in that directory if it has no member yet"
                       dune_file u.unit_identity
                       (if String.is_empty u.unit_subdir then ""
                        else Printf.sprintf " in `(subdir %s …)`" u.unit_subdir)
                       family.family_is family.family_alias family.family_alias
                       (match u.unit_aliases with
                       | [] ->
                           "the alias of a rule that runs it -- it has none of its own, being an \
                            `(executable)` no rule in this file runs under a dedicated alias"
                       | aliases ->
                           String.concat ~sep:" or "
                             (List.map aliases ~f:(fun (subdir, alias) ->
                                  if String.is_empty subdir then Printf.sprintf "`(alias %s)`" alias
                                  else Printf.sprintf "`(alias %s)` in `(subdir %s …)`" alias subdir)))
                       family.family_alias)));
        (* gh-ocannl-1104, the reverse direction, asked of the policy family alone: an opted-out
           member the alias still reaches, an opt-out on a stanza that is no member, and an entry of
           a directory's family stanza that names no member. *)
        let reaches_policy (subdir, alias) =
          Option.value_map
            (Hashtbl.find family_reaches (family_directory policy_family subdir))
            ~default:false
            ~f:(fun reached -> Set.mem reached alias)
        in
        List.iter policy_units ~f:(fun u ->
            Option.iter (opt_out_of u) ~f:(fun opt_out ->
                policy_opt_out_table :=
                  (dune_file, opt_out.Policy.opt_out_line, u.unit_identity, opt_out.opt_out_reason)
                  :: !policy_opt_out_table;
                if List.exists u.unit_aliases ~f:reaches_policy then
                  fail
                    (Policy.opted_out_listed ~dune_file ~identity:u.unit_identity
                       ~line:opt_out.opt_out_line)));
        List.iter policy_opt_outs ~f:(fun (subdir, stanza, opt_out) ->
            if
              not
                (List.exists policy_units ~f:(fun u ->
                     String.equal subdir u.unit_subdir && Sexp.equal stanza u.unit_stanza))
            then fail (Policy.opt_out_on_non_member ~dune_file ~line:opt_out.Policy.opt_out_line));
        List.iter !policy_listed ~f:(fun (subdir, listed) ->
            List.iter listed ~f:(fun (listing, alias) ->
                match
                  List.find policy_members ~f:(fun u ->
                      List.mem u.unit_aliases (subdir, alias) ~equal:Poly.equal)
                with
                | None -> fail (Policy.stale ~dune_file ~alias)
                | Some u ->
                    if not (Policy.same_condition ~listing ~member:u.unit_stanza) then
                      fail (Policy.condition_mismatch ~dune_file ~alias)))
      in
      (* A hand-written per-test alias must not reuse a name dune generates one for: the aliases
         merge, and the targeted run stops being one test (Codex P2, round 5). Asked of every rule
         in the file rather than of the golden diffs alone, since any rule can be given such an
         alias; the ambient gate is the one rule that means to share it. *)
      (* Per `(subdir …)` group, like the gate, lock and family checks: dune generates a stanza's
         alias in the directory it applies the stanza to, and a top-level reading of a file with a
         group sees neither the group's `(test)` names nor the rules that could collide with them
         (Codex P2, round 10). *)
      check_per_directory (fun subdir here ->
          let generated = generated_runtest_names here in
          let gate_names = gate_generated_names here in
          List.iter here ~f:(fun stanza ->
              List.iter (aliases_of stanza) ~f:(fun alias ->
                  match String.chop_prefix alias ~prefix:"runtest-" with
                  (* The one deliberate collision: a rule sharing the alias dune generates for a
                     `(test)` stanza BECAUSE IT RUNS THE SAME BINARY -- the ambient gate, whose rule
                     exists so that every per-test alias can depend on it. Three things have to
                     hold, and the third is what the earlier rounds were missing: the rule is a
                     gate, the name belongs to a gate `(test)` stanza, and the rule's action runs
                     that stanza's executable, so the merged alias runs one program either way
                     (Codex P2, rounds 6 to 8). *)
                  | Some name
                    when is_gate ~subdir:(Scan.in_subdir dir subdir) ~programs:gate_programs
                           ~stanzas:here stanza
                         && Set.mem gate_names name
                         && List.exists (Scan.executables_run stanza) ~f:(fun (cwd, command) ->
                             match command with
                             (* Resolved, not by basename: `(chdir other (run ./gate.exe))` runs
                                another directory's binary, and granting the exemption to it would
                                let the merged alias run the generated test AND something unrelated
                                (Codex P2, round 11). The same resolution the family's runner
                                matching makes. *)
                             | (Scan.Runs _ | Scan.Runs_dependency _) as command ->
                                 Option.exists (Scan.command_file_path ~cwd command) ~f:(fun path ->
                                     String.equal
                                       (normalize_path (Scan.in_subdir subdir path))
                                       (normalize_path (Scan.in_subdir subdir (name ^ ".exe"))))
                             | _ -> false) ->
                      ()
                  | Some name when Set.mem generated name ->
                      fail
                        (Printf.sprintf
                           "%s attaches a rule to `%s`, the alias dune generates for the `%s` \
                            stanza in this directory -- the two merge, so `dune build @%s/%s` \
                            would run that test as well as this rule, and naming `runtest` beside \
                            it is a dependency cycle. Name the alias after the GOLDEN this rule \
                            checks, qualified where a run writes several"
                           (if String.is_empty subdir then dune_file
                            else Printf.sprintf "%s, in `(subdir %s …)`" dune_file subdir)
                           alias name
                           (Scan.in_subdir (Stdlib.Filename.dirname dune_file) subdir)
                           alias)
                  | _ -> ())));
      (* And one alias checks one golden: two golden diffs sharing an alias make the targeted run
         two tests, which is the isolation this arrangement is for -- and the prefix relation above
         admits the pair, since `foo.expected` and `foo-extension.expected` both accept
         `runtest-foo-extension` (Codex P2, round 7). A producer rule sharing its checker's alias is
         a different thing and stays allowed: it is what MAKES the output the checker reads. *)
      List.iter
        (List.concat_map stanzas ~f:(fun s ->
             (* One entry per GOLDEN, not per rule: a single rule whose `progn` diffs two goldens
                puts two checks behind one alias just as two rules would (Codex P2, round 8). *)
             if is_golden_diff s then
               List.concat_map (aliases_of s) ~f:(fun alias ->
                   List.map (goldens_in s) ~f:(fun _ -> alias))
             else [])
        |> List.sort ~compare:String.compare
        |> List.group ~break:(fun a b -> not (String.equal a b))
        |> List.filter ~f:(fun group -> List.length group > 1))
        ~f:(fun group ->
          fail
            (Printf.sprintf
               "%s checks %d goldens on the alias `%s` -- `dune build @%s/%s` would run them all, \
                so the alias no longer names one test. Give each its own, named after the golden \
                it checks"
               dune_file (List.length group) (List.hd_exn group)
               (Stdlib.Filename.dirname dune_file)
               (List.hd_exn group)));
      (* Every golden diff sits on a per-test alias, and on that alias ALONE (gh-ocannl-726). Dune
         generates `runtest-<name>` for `(test)`/`(tests)` stanzas and inline-test libraries and for
         nothing else, so a rule that diffs a golden and names `runtest` itself can only be run by
         running the whole directory -- and validating it targeted then means building its `.actual`
         and diffing by hand, outside dune, which fails open. Naming BOTH aliases does not fix it
         either, and is the trap worth checking for: a rule attached to two aliases makes building
         either one build both, so the per-test alias would drag the directory in behind it, and
         where the name is one dune generates the pair is a dependency cycle outright. *)
      List.iter stanzas ~f:(fun stanza ->
          if is_golden_diff stanza then
            match aliases_of stanza with
            (* One alias, and it names a member of a suite: that is the whole convention. Asked of
               the alias SET rather than of the name `runtest` alone (Codex P2, round 1), since a
               rule with no alias at all, or with an alias of its own invention, has neither the
               targeted entry point nor a place in a suite -- and its golden stops being checked
               without anything saying so. *)
            | [ alias ]
              when (List.exists suites ~f:(fun suite -> member_of suite alias)
                   || is_manual_alias alias)
                   && List.for_all (goldens_in stanza) ~f:(fun golden ->
                       let suffix =
                         List.find_map suites ~f:(fun suite ->
                             String.chop_prefix alias ~prefix:(suite ^ "-"))
                         |> Option.first_some (String.chop_prefix alias ~prefix:manual_prefix)
                         |> Option.value ~default:alias
                       in
                       let stem = golden_stem ~named:(named_deps stanza) golden in
                       (* The stem itself, or the stem and then a qualifier saying WHICH golden of
                          the run this is. A bare prefix would accept `runtest-foobar` for
                          `foo.expected`, leaving the alias a reader constructs empty (Codex P2,
                          round 8). *)
                       (not (String.is_empty stem))
                       && (String.equal suffix stem || String.is_prefix suffix ~prefix:(stem ^ "-")))
              ->
                ()
            | aliases ->
                let what =
                  match aliases with
                  | [] -> "attaches a golden diff to no alias at all"
                  | [ alias ]
                    when (not (List.exists suites ~f:(fun s -> member_of s alias)))
                         && not (is_manual_alias alias) ->
                      Printf.sprintf "attaches a golden diff to `%s`, which is no suite's member"
                        alias
                  | [ alias ]
                    when List.exists (goldens_in stanza) ~f:(fun g ->
                             String.is_empty (golden_stem ~named:(named_deps stanza) g)) ->
                      Printf.sprintf
                        "attaches `%s` to a golden this check cannot name -- %s reduces to an \
                         empty stem, so nothing constrains the alias. Spell the golden as a plain \
                         path, or teach `golden_stem` the form"
                        alias
                        (String.concat ~sep:", "
                           (List.filter (goldens_in stanza) ~f:(fun g ->
                                String.is_empty (golden_stem ~named:(named_deps stanza) g))))
                  | [ alias ] ->
                      Printf.sprintf
                        "attaches `%s` to a golden its name does not name: the goldens are %s, so \
                         the alias should begin `<suite>-%s`. A reader reaches for the alias with \
                         the failing GOLDEN in hand, and an alias that renames it is one they \
                         construct empty"
                        alias
                        (String.concat ~sep:", " (goldens_in stanza))
                        (String.concat ~sep:"` or `<suite>-"
                           (List.map (goldens_in stanza)
                              ~f:(golden_stem ~named:(named_deps stanza))))
                  | aliases ->
                      Printf.sprintf
                        "attaches a golden diff to %d aliases (%s) -- and a rule on two aliases \
                         makes building either one build both"
                        (List.length aliases) (String.concat ~sep:", " aliases)
                in
                fail
                  (Printf.sprintf
                     "%s %s. Give it `(alias <suite>-<name>)` -- that alias and no other, with \
                      <suite> one of %s -- and list it in this file's `(alias (name <suite>) (deps \
                      …))` stanza, which is what runs it as part of the suite. <name> is the \
                      golden the rule checks, and for `runtest` must not be the name of a `(test)` \
                      stanza in this directory, since dune generates `runtest-<name>` for those"
                     dune_file what (String.concat ~sep:", " suites)));
      let fields = List.concat_map stanzas ~f:dep_fields in
      let declared =
        List.concat_map fields ~f:(fun (_, args) -> List.concat_map args ~f:env_vars_in)
      in
      (* A declaration this scan did not look inside a dependency field for is one it cannot check,
         so the two counts have to agree. Dune admits `(env_var ...)` only in a dependency
         specification, so a disagreement means a field spelling this scan does not know. *)
      let all = List.concat_map stanzas ~f:env_vars_in in
      if List.length all <> List.length declared then
        fail
          (Printf.sprintf
             "%s declares %d `(env_var ...)` dependencies but only %d of them are in a `deps` or \
              `preprocessor_deps` field -- teach this check the field that holds the others"
             dune_file (List.length all) (List.length declared));
      (* A credential, declared as a dependency or read through `%{env:...}` anywhere in a stanza,
         is refused by name (gh-ocannl-1280). *)
      let refuse_credential what =
        fail
          (Printf.sprintf
             "%s %s, a credential variable on the deny-list of %s (gh-ocannl-1280): the runners \
              strip it from dune's environment, which dune records in `_build/trace.csexp`, so no \
              stanza may depend on one -- drop it and read no credential from a test"
             dune_file what credential_env_file)
      in
      let rec pform_reads = function
        | Sexp.Atom atom -> env_pform_names atom
        | Sexp.List l -> List.concat_map l ~f:pform_reads
      in
      List.iter (List.concat_map stanzas ~f:pform_reads) ~f:(fun name ->
          if is_credential credential_patterns name then
            refuse_credential (Printf.sprintf "reads `%%{env:%s=...}`" name));
      List.iter fields ~f:(fun (_field, args) ->
          let names = List.concat_map args ~f:env_vars_in in
          List.iter names ~f:(fun name ->
              if is_credential credential_patterns name then
                refuse_credential (Printf.sprintf "declares `(env_var %s)`" name));
          (* gh-ocannl-1425: a declaration of a variable the ambient record carries restates it.
             Every rule depending on `ocannl_config` -- which `config_dep_completeness` asks of
             every rule running a program that reads configuration -- or on `ocannl_ambient` or
             `(universe)` reruns when any such variable changes, so the declaration invalidates
             nothing more, and the next author copies it. Asked by the predicate the record is
             written from, so the two cannot disagree on which names those are; what it leaves out
             -- someone else's variables, the reserved tooling and tracing-gate namespaces, and
             `OCANNL_BACKEND`, whose rule above stays -- is what a stanza may still declare. *)
          List.iter names ~f:(fun name ->
              if Utils.env_var_in_ambient_record name then (
                Int.incr recorded_violations;
                fail
                  (Printf.sprintf
                     "%s declares `(env_var %s)`, %s: every rule depending on `%s` (or \
                      `ocannl_ambient`, or `(universe)`) reruns when it changes (gh-ocannl-1149), \
                      so the declaration restates the record -- drop it"
                     dune_file name recorded_diagnostic Scan.config_file))));
      (* What a stanza's own modules read, against what the stanza declares: the gates, read while
         PREPROCESSING them, and the ambient variables they read by name at RUN time. *)
      (* Per `(subdir …)` group, like every other reading in this file: a nested stanza's modules
         live in that directory, and a top-level walk saw the `(subdir …)` wrapper instead of them
         -- so a child module could read a tracing gate or an ambient variable undeclared (Codex P2,
         round 16). *)
      check_per_directory (fun subdir stanzas ->
          let dir = Scan.in_subdir dir subdir in
          List.iter stanzas ~f:(fun stanza ->
              match (Scan.head stanza, Scan.field stanza "modules") with
              | Some kind, Some modules when List.mem module_stanzas kind ~equal:String.equal ->
                  let name =
                    match Scan.names_of stanza with name :: _ -> name | [] -> "<unnamed>"
                  in
                  let where =
                    Printf.sprintf "%s%s, %s %s" dune_file
                      (if String.is_empty subdir then ""
                       else Printf.sprintf " in `(subdir %s …)`" subdir)
                      kind name
                  in
                  let env_vars_of field =
                    match Scan.field stanza field with
                    | None -> []
                    | Some args -> List.concat_map args ~f:env_vars_in
                  in
                  let declared_gates =
                    List.filter (env_vars_of "preprocessor_deps") ~f:(fun name ->
                        match Utils.classify_env_var name with
                        | Utils.Env_reserved prefix -> String.equal prefix gate_prefix
                        | _ -> false)
                  in
                  let sources =
                    List.concat_map modules ~f:(function
                      | Sexp.Atom module_name ->
                          List.filter_map (module_source_files ~dir stanza module_name)
                            ~f:(fun (file, key) ->
                              Option.map (List.Assoc.find sources ~equal:String.equal key)
                                ~f:(fun on_disk -> (file, In_channel.read_all on_disk)))
                      | _ -> [])
                  in
                  (* Each module read once, through its refusal (gh-ocannl-1500): an unparsable
                     module used to raise out of the whole check here. *)
                  let module_reads =
                    List.filter_map sources ~f:(fun (source, content) ->
                        Option.map
                          (module_reads_or_refusal ~fail ~source:(Scan.in_subdir dir source) content)
                          ~f:(fun (gates, env_reads) -> (source, gates, env_reads)))
                  in
                  let read_gates =
                    List.concat_map module_reads ~f:(fun (source, gates, _) ->
                        List.map gates ~f:(fun gate -> (gate, source)))
                  in
                  if (not (List.is_empty declared_gates)) && not (Set.mem scanned_dirs dir) then
                    fail
                      (Printf.sprintf
                         "%s declares tracing gates, and this check was handed no sources from %s \
                          to check them against -- add the directory to the rule\'s globs"
                         where
                         (if String.is_empty dir then "the repository root" else dir))
                  else (
                    List.iter read_gates ~f:(fun (gate, source) ->
                        if not (List.mem declared_gates gate ~equal:String.equal) then
                          fail
                            (Printf.sprintf
                               "%s/%s reads the tracing gate %s while being preprocessed, and %s \
                                does not declare it -- setting the variable then returns the \
                                modules already built without the trace statements"
                               dir source gate where)
                        else gate_table := (where, gate, dir ^ "/" ^ source) :: !gate_table);
                    List.iter declared_gates ~f:(fun gate ->
                        if not (List.Assoc.mem read_gates gate ~equal:String.equal) then
                          fail
                            (Printf.sprintf
                               "%s declares the tracing gate %s, which none of its modules reads \
                                -- drop it, or move it to the library whose modules do"
                               where gate)));
                  (* The run-time half (Codex P2, round 2). A gate is read while the module is
                     built; `Sys.getenv "OCANNL_TOOL_TEST_RESTRICT_MASK"` is read while it RUNS, and
                     the consequence of not declaring it is the same one this whole check is about
                     -- `test_cpu_topology` was reusable across a change of the mask that decides
                     what it does. Asked only of the names the ambient record leaves out -- the
                     reserved tooling namespace and `OCANNL_BACKEND`: a configuration key read by
                     name is in the record, which every rule depending on `ocannl_config` reruns for
                     (gh-ocannl-1425).

                     An `(executable)` stanza has no `deps` field at all -- its companion rule
                     carries them -- so for those the declaration is looked for anywhere in the dune
                     file, the same latitude `config_dep_completeness` gives the `ocannl_config`
                     dep. *)
                  let declared_for_stanza =
                    match Scan.field stanza "deps" with
                    | Some _ -> env_vars_of "deps"
                    | None -> declared
                  in
                  List.iter module_reads ~f:(fun (source, _, env_reads) ->
                      env_reads
                      |> List.iter ~f:(fun read ->
                          let exempt_key = dir ^ "/" ^ source ^ ":" ^ read in
                          (* A credential read by name is refused before the classification, which
                             would pass it as someone else's variable (gh-ocannl-1280). *)
                          if is_credential credential_patterns read then
                            fail
                              (Printf.sprintf
                                 "%s/%s reads %s by name, a credential variable on the deny-list \
                                  of %s (gh-ocannl-1280): the runners strip it from dune's \
                                  environment, so a test reading one depends on a value no runner \
                                  passes -- read no credential from a test"
                                 dir source read credential_env_file)
                          else
                            match Utils.classify_env_var read with
                            | Utils.Env_not_addressed -> ()
                            (* The ambient record carries it, and with it every rule depending on
                               `ocannl_config` (gh-ocannl-1425). *)
                            | _ when Utils.env_var_in_ambient_record read -> ()
                            | _ when List.Assoc.mem exempt_reads exempt_key ~equal:String.equal ->
                                exempt_read_table := exempt_key :: !exempt_read_table
                            | _ ->
                                if not (List.mem declared_for_stanza read ~equal:String.equal) then
                                  fail
                                    (Printf.sprintf
                                       "%s/%s reads the environment variable %s by name, and %s \
                                        does not declare it -- dune then reuses the previous \
                                        result across a change of the variable that decides what \
                                        the run does"
                                       dir source read where)
                                else read_table := (where, read, dir ^ "/" ^ source) :: !read_table))
              | _ -> ()));
      (* gh-ocannl-1368's census is per PROGRAM, not per stanza: a stanza reaching for dune's default
         module set never entered the gate walk above, which is guarded on `(modules …)` being
         written down, so a `(test (name probe))` whose implicit `probe.ml` starts a search would be
         accepted in silence. `Scan.modules_of` resolves the default set. Over the SUBDIRECTORY
         groups, and not the top-level stanzas: a `(subdir gen …)` applies its stanzas to another
         directory, so a nested program's modules live there and its runners may sit at either
         level. *)
      (* `(include_subdirs unqualified)` puts a descendant directory's modules into a stanza's
         module set, which the per-directory census below does not model -- and the module would then
         be claimed by nobody, taking its reads out of the check silently. Refused rather than
         approximated: a scan that cannot place a file's modules should say so. It is a STANZA, not a
         field of one, reached through `Scan.walk` so that a directive inside a `(subdir gen …)` is
         seen too. *)
      check_per_directory (fun _subdir stanzas ->
          List.iter stanzas ~f:(fun stanza ->
              match stanza with
              | Sexp.List (Sexp.Atom "include_subdirs" :: args)
                when not (List.mem (List.concat_map args ~f:Scan.atoms) "no" ~equal:String.equal) ->
                  fail
                    (Printf.sprintf
                       "%s declares `(include_subdirs %s)`, which puts a descendant directory's \
                        modules into its stanzas' module sets -- this check derives a stanza's \
                        modules from its own directory, so it cannot say which modules those \
                        stanzas own, nor which reads go with them. Teach it the mode, or keep the \
                        program's modules beside their dune file"
                       dune_file
                       (String.concat ~sep:" " (List.concat_map args ~f:Scan.atoms)))
              | _ -> ()));
      check_per_directory (fun subdir group ->
          let here = Scan.in_subdir dir subdir in
          let directory = if String.is_empty here then "." else here in
          let directory_modules =
            Scan.directory_modules ~stanzas:group ~dir:here (List.map source_files ~f:fst)
          in
          List.iter group ~f:(fun stanza ->
              match
                Scan.stanza_programs ~subdir ~runner_stanzas:all_group_runners ~directory_modules
                  group stanza
              with
              | None -> ()
              | Some declared ->
                  let kind = declared.Scan.programs_head in
                  (* Which rules run the program is dune's semantics: a `(test)` runs itself, while
                     an `(executable)` is run by every rule naming it, each under its own `(deps …)`
                     and `(setenv …)` scope. A stanza dune runs itself may still pin: `(test …
                     (action (setenv OCANNL_X 16 (run %{test}))))` fixes the value for every run of
                     it -- by SCOPE, intersected over the runs its action makes. *)
                  let own_pins stanza =
                    match List.map (Scan.runs_of ~subdir stanza) ~f:(fun (_, pins) -> pins) with
                    | [] -> Set.empty (module String)
                    | first :: rest -> List.fold rest ~init:first ~f:Set.inter
                  in
                  let programs =
                    if declared.Scan.runs_itself then
                      (* One subject for the whole stanza, run by itself: the reading of its modules
                         below is per stanza. The rules that also run one of its programs by name
                         ([rule_runners]) are runs of that program alone, so the search below, which
                         splits the stanza per program again, adds each program's own
                         (gh-ocannl-1901). *)
                      [
                        ( (match declared.Scan.programs with
                          | p :: _ -> p.Scan.program
                          | [] -> "<unnamed>"),
                          declared.Scan.stanza_modules,
                          [ (stanza, own_pins stanza) ] );
                      ]
                    else
                      List.map declared.Scan.programs ~f:(fun p ->
                          (* The pins come with the runner, scoped to the runs of THIS program: a
                             `setenv` around a helper beside the subject pins nothing here, and one
                             around the subject is not undone by an unpinned helper. *)
                          (p.Scan.program, p.Scan.own_modules, p.Scan.rule_runners))
                  in
                  List.iter programs ~f:(fun (name, own_modules, run_stanzas) ->
                      let where =
                        Printf.sprintf "%s%s, %s %s" dune_file
                          (if String.is_empty subdir then "" else " (subdir " ^ subdir ^ ")")
                          kind name
                      in
                      (* A module the scan was handed no source for is one it cannot answer for, and
                         reading it as a module that starts no search is the silent direction: a new
                         source root added without extending this rule's globs would take its
                         programs out of the check without anything saying so. It is reported,
                         except where the directory itself was never scanned -- that boundary is
                         stated in the golden and reported by the gate half above. A module dune is
                         TOLD has no implementation is not a missing input: an `.mli` runs
                         nothing. *)
                      List.iter own_modules ~f:(fun module_name ->
                          let has_all_sources =
                            List.for_all (module_source_files ~dir:here stanza module_name)
                              ~f:(fun (_, key) -> List.Assoc.mem sources key ~equal:String.equal)
                          in
                          if
                            (not has_all_sources)
                            && Scan.needs_source declared module_name
                            && Set.mem scanned_dirs directory
                          then
                            fail
                              (Printf.sprintf
                                 "%s names the module `%s`, and this check was handed no `%s.ml` \
                                  from %s to read -- a module it cannot see is one whose reads it \
                                  cannot check, which looks exactly like a module that makes none. \
                                  Add the directory to the rule's globs, or name the generated \
                                  source among them"
                                 where module_name (String.lowercase module_name) directory));
                      (* gh-ocannl-1368: a program starting a search, with a run that can select cc,
                         pins the vector file or says at its stanza why its claims hold at every
                         width. *)
                      let module_keys module_name =
                        List.map (module_source_files ~dir:here stanza module_name) ~f:snd
                      in
                      (* One subject per program: a `(tests (names a b))` stanza builds a separate
                         executable per name, linking each one's main module and the shared ones but
                         not its siblings' mains (Codex P2, round 2). A stanza dune runs itself has
                         each program's runs completed by the rules that re-run it by name: a `(rule
                         (alias runtest-probe-cc) … (run %{dep:probe.exe}))` beside a metal-only
                         `(test)` selects cc on a run the stanza's own reading never sees
                         (gh-ocannl-1901). A rule naming one program of a plural stanza runs that
                         one, not its siblings. *)
                      let reruns (p : Scan.program) =
                        if declared.Scan.runs_itself then
                          List.filter p.Scan.rule_runners ~f:(fun (r, _) ->
                              not (phys_equal r stanza))
                        else []
                      in
                      let subjects =
                        match (kind, declared.Scan.programs) with
                        | "tests", (_ :: _ :: _ as programs) ->
                            List.map programs ~f:(fun p ->
                                ( Printf.sprintf "%s (%s)" where p.Scan.program,
                                  p.Scan.own_modules,
                                  [ p ],
                                  run_stanzas @ reruns p ))
                        | _ ->
                            let mine =
                              if declared.Scan.runs_itself then declared.Scan.programs
                              else
                                List.filter declared.Scan.programs ~f:(fun p ->
                                    String.equal p.Scan.program name)
                            in
                            [
                              ( where,
                                own_modules,
                                mine,
                                run_stanzas @ List.concat_map mine ~f:reruns );
                            ]
                      in
                      (* A program's runs that can select cc: those of this file, and those of every
                         other dune file naming it ([cc_program_runs]), each with where it is
                         written. *)
                      let cc_runs_of runs mine =
                        List.filter_map runs ~f:(fun (r, pins) ->
                            if runs_cc r then Some (r, pins, runner_where r) else None)
                        @ List.concat_map mine ~f:(fun p ->
                            let identities = program_identities ~dir ~subdir stanza p in
                            List.filter_map cc_program_runs ~f:(fun (identity, run_file, run) ->
                                if
                                  (not (String.equal run_file dune_file))
                                  && List.mem identities identity ~equal:Poly.equal
                                then Some run
                                else None))
                      in
                      (* The pin set names the variable a `setenv` fixes, not the value it fixes it
                         to, and `""` or `-1` leaves the key on the host's probe: every `setenv` of
                         it in the run's stanza has to set a value (Codex P2, round 1). *)
                      let sets_a_value runner ~key =
                        let var = Utils.env_var_name key in
                        let rec values = function
                          | Sexp.List (Sexp.Atom "setenv" :: Sexp.Atom name :: value :: rest)
                            when String.equal (String.uppercase name) var ->
                              value :: List.concat_map rest ~f:values
                          | Sexp.List items -> List.concat_map items ~f:values
                          | Sexp.Atom _ -> []
                        in
                        List.for_all (values runner) ~f:(function
                          | Sexp.Atom value -> vector_file_pins key value
                          | Sexp.List _ -> false)
                      in
                      (* A command-line setting outranks both the environment and the configuration
                         file (Codex P2, round 3), under any spelling the runtime reads
                         ([Utils.cmdline_var_prefixes], round 4). The scan credits none: one
                         anywhere in the run's stanza leaves the key to the command line, which
                         needs the marker. *)
                      let on_command_line runner ~key =
                        let prefixes = Utils.cmdline_var_prefixes key in
                        let rec atoms = function
                          | Sexp.Atom atom -> [ atom ]
                          | Sexp.List items -> List.concat_map items ~f:atoms
                        in
                        List.exists (atoms runner) ~f:(fun atom ->
                            List.exists prefixes ~f:(fun prefix -> String.is_prefix atom ~prefix))
                      in
                      let module_has_key_or_unreadable ~matches_key m =
                        if not (Scan.needs_source declared m) then false
                        else
                          match module_source_files ~dir:here stanza m with
                          | [] -> true
                          | arms ->
                              List.exists arms ~f:(fun (_, key) ->
                                  match List.Assoc.find sources key ~equal:String.equal with
                                  | None -> true
                                  | Some on_disk -> (
                                      match
                                        Test_scan.Scan_attempt.run (fun () ->
                                            (* Normalizing initialization items drops arguments of
                                               inlined functor applications. *)
                                            Test_scan.Agent_notes_scan.source_literals
                                              (In_channel.read_all on_disk))
                                      with
                                      | Scanned literals ->
                                          List.exists literals ~f:(fun (_, text) ->
                                              matches_key text)
                                      | Unparsed _ | Raised _ -> true))
                      in
                      (* Whether a program's initialization pins the file: one of its modules CALLS
                         a blessed helper in statement position of a top-level item that runs at
                         initialization (a helper in a closure or an argument is not a call, round
                         4), every item before it names neither a search nor another of the
                         program's modules -- a search seeds from whatever the file is when it
                         starts, so a pin after it is no pin (round 3) -- and no item from the
                         pinning one onward (including the search item and later items) spells a key
                         of the file, which could reset it (round 4, gh-ocannl-2458). No other
                         module of the program names a search at all, since its initializers may run
                         before the pinning one, nor spells a vector-file key literal or lacks a
                         parsable implementation source when it needs one (gh-ocannl-2490). *)
                      let init_pin modules =
                        let names_search m =
                          List.exists (module_keys m) ~f:(Map.mem search_reach)
                        in
                        let matches_key literal =
                          List.exists vector_file_keys ~f:(fun (key, _) ->
                              matches_vector_file_key key literal)
                        in
                        let spells_key item = List.exists item.Sources.literals ~f:matches_key in
                        let arm_pin ~others (file, key) =
                          match Map.find vector_file_init_order key with
                          | Some (items, helper_of, is_search, first_applied) ->
                              let barrier = function
                                | path when is_search path -> true
                                | first :: _ :: _ ->
                                    List.mem others first ~equal:String.Caseless.equal
                                | _ -> false
                              in
                              let rec scan index pinned = function
                                | [] -> pinned
                                | item :: rest
                                  when Option.exists first_applied ~f:(Int.equal index)
                                       || List.exists item.Sources.paths ~f:barrier ->
                                    (* No later pin counts after a search or cross-module barrier,
                                       and a key literal in this item or any later one may still
                                       reset the pin before a search runs. *)
                                    if List.exists (item :: rest) ~f:spells_key then None
                                    else pinned
                                | item :: rest ->
                                    let pinned =
                                      match
                                        if item.Sources.runs then
                                          List.filter_map item.Sources.called ~f:helper_of
                                        else []
                                      with
                                      | [] -> pinned
                                      | helpers -> Some helpers
                                    in
                                    let pinned = if spells_key item then None else pinned in
                                    scan (index + 1) pinned rest
                              in
                              Option.map (scan 0 None items) ~f:(fun helpers ->
                                  Printf.sprintf "%s calls %s at initialization, before any search"
                                    file
                                    (String.concat ~sep:", "
                                       (List.map
                                          (List.dedup_and_sort helpers ~compare:String.compare)
                                          ~f:(fun helper -> "`" ^ helper ^ "`"))))
                          | None -> None
                        in
                        List.find_map modules ~f:(fun m ->
                            let others =
                              List.filter modules ~f:(fun m' -> not (String.Caseless.equal m m'))
                            in
                            if
                              List.exists others ~f:names_search
                              || List.exists others ~f:(module_has_key_or_unreadable ~matches_key)
                            then None
                            else
                              match module_source_files ~dir:here stanza m with
                              | [ single ] -> arm_pin ~others single
                              | arms -> (
                                  let searching_arms =
                                    List.filter arms ~f:(fun (_, key) -> Map.mem search_reach key)
                                  in
                                  match searching_arms with
                                  | [] -> None
                                  | _ ->
                                      Option.map
                                        (Option.all (List.map searching_arms ~f:(arm_pin ~others)))
                                        ~f:(String.concat ~sep:"; ")))
                      in
                      (* How a subject pins the whole file on every cc run, or [None]. Per key and
                         run, by precedence: a command-line setting leaves it unpinned (the
                         initializer's statement then refuses to start, a failure of its own), then
                         the initializer's pin, which a blessed helper states in process above any
                         environment variable (gh-ocannl-2354: a `setenv` of `-1` no longer undoes
                         it, as it did in round 2), and only without one, a `setenv` around the run
                         whose key no program implementation can visibly override. *)
                      let pinned_by modules cc_runs =
                        let init = init_pin modules in
                        let answers =
                          List.concat_map vector_file_keys ~f:(fun (key, _) ->
                              let var = Utils.env_var_name key in
                              let env_untrusted =
                                lazy
                                  (List.exists modules
                                     ~f:
                                       (module_has_key_or_unreadable
                                          ~matches_key:(matches_vector_file_key key)))
                              in
                              List.map cc_runs ~f:(fun (r, pins, _) ->
                                  (* A `setenv` of the key anywhere in the stanza that sets no
                                     pinning value leaves this run unpinned, even one wrapping only
                                     some of its invocations: the pin set it is read from intersects
                                     them (Codex P2, round 7). *)
                                  if on_command_line r ~key then None
                                  else if Option.is_some init then init
                                  else if
                                    Set.mem pins var && sets_a_value r ~key
                                    && not (Lazy.force env_untrusted)
                                  then
                                    Some
                                      (Printf.sprintf "every run that can select cc pins `%s`" var)
                                  else None))
                        in
                        Option.map (Option.all answers) ~f:(fun hows ->
                            String.concat ~sep:"; "
                              (List.dedup_and_sort hows ~compare:String.compare))
                      in
                      let searching =
                        List.filter_map subjects ~f:(fun (subject, modules, mine, runs) ->
                            match
                              List.concat_map modules ~f:(fun m ->
                                  List.filter_map (module_keys m) ~f:(Map.find search_reach))
                              |> List.concat
                              |> List.dedup_and_sort ~compare:String.compare
                            with
                            | [] -> None
                            | searches -> (
                                match cc_runs_of runs mine with
                                | [] -> None
                                | cc_runs ->
                                    Some
                                      ( subject,
                                        String.concat ~sep:", " searches,
                                        pinned_by modules cc_runs,
                                        List.map cc_runs ~f:(fun (_, _, where) -> where)
                                        |> List.dedup_and_sort ~compare:String.compare )))
                      in
                      let markers = width_markers_of stanza in
                      if not (List.is_empty searching) then (
                        List.iter markers ~f:(fun m ->
                            width_markers_used := m.Scan.contained_line :: !width_markers_used);
                        let record subject via answer =
                          search_table := (subject, via, answer) :: !search_table
                        in
                        match markers with
                        | _ :: second :: _ ->
                            fail
                              (Printf.sprintf
                                 "%s carries more than one width marker (the second at line %d) -- \
                                  say it once"
                                 where second.Scan.contained_line)
                        | [ marker ] -> (
                            match
                              List.filter_map searching ~f:(fun (_, _, pinned, _) -> pinned)
                            with
                            | hows when List.length hows = List.length searching ->
                                fail
                                  (Printf.sprintf
                                     "%s pins the cc vector file (%s) and carries a width marker \
                                      at line %d saying its claims hold at every width -- a pinned \
                                      program's runs see one width, so keep whichever is true"
                                     where (String.concat ~sep:"; " hows) marker.Scan.contained_line)
                            | _ ->
                                List.iter searching ~f:(fun (subject, via, pinned, _) ->
                                    record subject via
                                      (match pinned with
                                      | Some how -> "pinned: " ^ how
                                      | None -> "independent, by its marker")))
                        | [] ->
                            List.iter searching ~f:(fun (subject, via, pinned, runs) ->
                                match pinned with
                                | Some how -> record subject via ("pinned: " ^ how)
                                | None ->
                                    fail
                                      (Printf.sprintf
                                         "%s starts a search (%s) with a run that can select cc \
                                          (%s), at the width the host auto-probes -- 16 bytes on \
                                          ARM, 32 or 64 on the x86 runners CI draws at random, \
                                          with a register count that differs again -- so a claim \
                                          on what the search seeds or keeps passes on one host and \
                                          fails on the next. Pin the vector file (%s) by calling \
                                          `Fissioned_chain.small_menu` or `small_menu_envelope` in \
                                          a top-level item before the first search, or with \
                                          `(setenv …)` of each on every such run, or add `; %s %s \
                                          -- <why its claims hold at every width>` inside the \
                                          stanza"
                                         subject via (String.concat ~sep:", " runs)
                                         (String.concat ~sep:", "
                                            (List.map vector_file_keys ~f:(fun (key, _) ->
                                                 Printf.sprintf "`%s`" key)))
                                         width_marker_sentinel width_marker_declaration))))));
      (* gh-ocannl-723's placement half, which the ambient record does not retire: the initializer
         empties the artifact directory of the process that calls it, so it belongs to an
         executable's own modules. Called from a library module's initialization, it runs in every
         executable linking the library -- unrelated ones included -- and can sweep artifacts an
         earlier-initialized module already produced. A `(select …)` arm is the stanza's module as
         much as its plain source is. Refused per library module; a repository with no library
         calling it passes, which is the point. *)
      check_per_directory (fun subdir group ->
          let here = Scan.in_subdir dir subdir in
          let directory_modules =
            Scan.directory_modules ~stanzas:group ~dir:here (List.map source_files ~f:fst)
          in
          List.iter group ~f:(fun stanza ->
              match Scan.head stanza with
              | Some "library" ->
                  let library =
                    match Scan.names_of stanza with name :: _ -> name | [] -> "<unnamed>"
                  in
                  let arms = Scan.select_arms stanza in
                  List.iter (Scan.modules_of ~directory_modules group stanza) ~f:(fun m ->
                      let target = m ^ ".ml" in
                      let files =
                        target
                        :: List.filter_map arms ~f:(fun (selected, arm) ->
                            Option.some_if (String.equal selected target) arm)
                      in
                      List.iter files ~f:(fun file ->
                          let key = String.lowercase (Scan.in_subdir here file) in
                          match List.Assoc.find sources ~equal:String.equal key with
                          | None -> ()
                          | Some on_disk -> (
                              let content = In_channel.read_all on_disk in
                              if Sources.could_call_generated_init content then
                                match Sources.generated_init_calls_in_source content with
                                | [] -> ()
                                | calls ->
                                    fail
                                      (Printf.sprintf
                                         "%s, library %s: %s calls %s from a library module -- the \
                                          initializer empties the artifact directory of the \
                                          process that calls it, so it belongs to an executable's \
                                          own modules; from a library it runs in every executable \
                                          linking it (gh-ocannl-723)"
                                         dune_file library key
                                         (String.concat ~sep:", "
                                            (List.map calls ~f:(fun c -> "`" ^ c ^ "`"))))
                                | exception exn ->
                                    fail
                                      (Printf.sprintf
                                         "%s names `Test_utils.Generated` and does not parse, so \
                                          whether library %s calls the initializer cannot be \
                                          established: %s"
                                         key library (Exn.to_string exn)))))
              | _ -> ()));
      (* gh-ocannl-1037: the per-module entry points into inline tests. Every module of an
         inline-test library that holds tests has one, every rule running such a runner IS one, and
         none is aggregated onto `runtest`, where the library's generated action already runs it.
         Derived from the library's own module set and its modules' sources, so a tutorial added
         tomorrow is asked for its alias the day it lands. *)
      check_per_directory (fun subdir group ->
          let here = Scan.in_subdir dir subdir in
          let directory_modules =
            Scan.directory_modules ~stanzas:group ~dir:here (List.map source_files ~f:fst)
          in
          let where =
            if String.is_empty subdir then dune_file
            else Printf.sprintf "%s, in `(subdir %s …)`" dune_file subdir
          in
          let libraries = inline_test_libraries group in
          let runs =
            List.concat_map group ~f:(fun stanza ->
                inline_runner_runs ~libraries:(List.map libraries ~f:fst) stanza
                |> List.map ~f:(fun (library, operands) -> (stanza, library, operands)))
          in
          let modules_of_library library =
            match List.Assoc.find libraries library ~equal:String.equal with
            | None -> []
            | Some stanza -> Scan.modules_of ~directory_modules group stanza
          in
          List.iter runs ~f:(fun (stanza, library, operands) ->
              let entry_point =
                match operands with
                | [ operand ] -> (
                    match String.chop_suffix operand ~suffix:".ml" with
                    | Some module_name ->
                        List.mem (modules_of_library library) module_name ~equal:String.equal
                        && List.equal String.equal (aliases_of stanza) [ "runtest-" ^ module_name ]
                        && List.equal String.equal (goldens_in stanza) [ operand ]
                    | None -> false)
                | _ -> false
              in
              if not entry_point then
                fail
                  (Printf.sprintf
                     "%s: a rule runs the inline-test runner of `%s` with `-only-test` operands \
                      [%s] on the aliases [%s], diffing [%s] -- a per-module entry point restricts \
                      the runner to ONE module of that library by `-only-test <module>.ml`, sits \
                      on `runtest-<module>` alone, and diffs `<module>.ml` against the \
                      `.corrected` the runner writes"
                     where library
                     (String.concat ~sep:", " operands)
                     (String.concat ~sep:", " (aliases_of stanza))
                     (String.concat ~sep:", " (goldens_in stanza))));
          List.iter libraries ~f:(fun (library, lib_stanza) ->
              List.iter (modules_of_library library) ~f:(fun module_name ->
                  let holds =
                    List.exists (module_source_files ~dir:here lib_stanza module_name)
                      ~f:(fun (_, key) ->
                        Option.value_map (List.Assoc.find sources ~equal:String.equal key)
                          ~default:false ~f:(fun on_disk ->
                            holds_inline_tests (In_channel.read_all on_disk)))
                  in
                  let served =
                    List.exists runs ~f:(fun (_, runs_library, operands) ->
                        String.equal runs_library library
                        && List.equal String.equal operands [ module_name ^ ".ml" ])
                  in
                  if holds && not served then
                    fail
                      (Printf.sprintf
                         "%s: `%s.ml` holds inline tests of the `%s` library and no rule gives it \
                          a per-module alias, so checking it alone means running every module \
                          behind `runtest-%s`. Add a rule on `runtest-%s` that runs `%s` with \
                          `-only-test %s.ml` and diffs the module against its `.corrected`, as the \
                          neighbouring modules' rules do"
                         where module_name library library module_name (inline_runner_path library)
                         module_name)));
          let reaches = aliases_reached_from group "runtest" in
          List.iter runs ~f:(fun (stanza, library, _) ->
              List.iter (aliases_of stanza) ~f:(fun alias ->
                  if Set.mem reaches alias then
                    fail
                      (Printf.sprintf
                         "%s puts `%s` on `runtest`, but its rule runs inline tests of `%s`, which \
                          the library's generated action already runs there -- `dune runtest` \
                          would run them twice. Leave the alias out of the `(alias (name runtest) \
                          (deps …))` stanza"
                         where alias library))));
      (* Every directory-scoped check above plugs into this one traversal. Keep the reverse: checks
         run in source order, so diagnostics and tables remain stable while the seam changes. *)
      per_directory file_stanzas ~checks:(List.rev !directory_checks);
      (* A width marker no program of its stanza needs: it says something about a search that is not
         there, or that cannot run on cc, and the next reader copies it as if it did. *)
      List.iter width_contract.Scan.contract_stanzas ~f:(fun m ->
          List.iter m.Scan.stanza_markers ~f:(fun marker ->
              if not (List.mem !width_markers_used marker.Scan.contained_line ~equal:Int.equal) then
                fail
                  (Printf.sprintf
                     "%s carries a width marker, and no program of its stanza starts a search with \
                      a run that can select cc -- drop the marker"
                     (width_marker_where marker.Scan.contained_line))));
      check_family_members ());
  (* gh-ocannl-2382: cross-file validation of backend-default definitions and readers. *)
  (let defs = List.rev !backend_default_defs in
   let readers = List.rev !backend_default_readers in
   let defs_by_name = Hashtbl.create (module String) in
   List.iter defs ~f:(fun ((name, _, _, _, _, _, _) as def) ->
       Hashtbl.add_multi defs_by_name ~key:name ~data:def);
   let def_map = Hashtbl.create (module String) in
   Hashtbl.to_alist defs_by_name
   |> List.sort ~compare:(fun (a, _) (b, _) -> String.compare a b)
   |> List.iter ~f:(fun (name, entries) ->
       let entries = List.rev entries in
       if List.length entries > 1 then
         let places =
           List.map entries ~f:(fun (_, _, _, file, line, _, _) -> Printf.sprintf "%s:%d" file line)
           |> String.concat ~sep:", "
         in
         fail
           (Printf.sprintf
              "the backend default `%s` is defined more than once (%s) -- each default name must \
               have one library definition"
              name places)
       else Hashtbl.set def_map ~key:name ~data:(List.hd_exn entries));
   let parsed_defs_cache = Hashtbl.create (module String) in
   let defs_of_source path on_disk =
     Hashtbl.find_or_add parsed_defs_cache path ~default:(fun () ->
         Test_scan.Scan_attempt.run (fun () ->
             Sources.top_level_definition_names (In_channel.read_all on_disk)))
   in
   let reader_names =
     List.map readers ~f:(fun (name, _, _, _, _) -> name) |> Set.of_list (module String)
   in
   List.iter defs ~f:(fun (name, _backends, targets, file, line, def_dir, select_arms) ->
       if not (Set.mem reader_names name) then
         fail
           (Printf.sprintf
              "the backend default `%s` defined at %s:%d has no reader stanza -- add a reader \
               marker or drop the unused definition"
              name file line);
       List.iter targets ~f:(fun (mod_name, def_name) ->
           let stem = String.uncapitalize mod_name ^ ".ml" in
           let direct_path = Scan.in_subdir def_dir stem in
           let candidate_paths =
             match List.Assoc.find source_files ~equal:String.equal direct_path with
             | Some on_disk -> [ (direct_path, on_disk) ]
             | None ->
                 List.filter_map select_arms ~f:(fun (target, arm) ->
                     if String.equal (String.lowercase target) (String.lowercase stem) then
                       let arm_path = Scan.in_subdir def_dir arm in
                       Option.map (List.Assoc.find source_files ~equal:String.equal arm_path)
                         ~f:(fun on_disk -> (arm_path, on_disk))
                     else None)
           in
           match candidate_paths with
           | [] ->
               fail
                 (Printf.sprintf
                    "the backend default `%s` at %s:%d names `%s.%s`, but `%s` is not in the \
                     scanned sources"
                    name file line mod_name def_name direct_path)
           | candidates ->
               let found = ref false in
               let had_error = ref false in
               List.iter candidates ~f:(fun (path, on_disk) ->
                   match defs_of_source path on_disk with
                   | Test_scan.Scan_attempt.Scanned names ->
                       if Set.mem names def_name then found := true
                   | (Test_scan.Scan_attempt.Unparsed _ | Test_scan.Scan_attempt.Raised _) as err ->
                       let detail =
                         match err with
                         | Test_scan.Scan_attempt.Unparsed where -> where
                         | Test_scan.Scan_attempt.Raised msg -> msg
                         | Test_scan.Scan_attempt.Scanned _ -> assert false
                       in
                       had_error := true;
                       fail
                         (Printf.sprintf
                            "the backend default `%s` at %s:%d could not parse `%s`: %s" name file
                            line path detail));
               if (not !found) && not !had_error then
                 fail
                   (Printf.sprintf
                      "the backend default `%s` at %s:%d names `%s.%s`, which is not a top-level \
                       definition in `%s`"
                      name file line mod_name def_name direct_path)));
   List.iter readers ~f:(fun (name, file, line, stanza_desc, reach) ->
       match Hashtbl.find def_map name with
       | None ->
           fail
             (Printf.sprintf
                "the backend-default reader at %s:%d names `%s`, which no `(library)` stanza \
                 defines"
                file line name)
       | Some (_, def_backends, _, _, _, _, _) -> (
           match reach with
           | `Any -> ()
           | `Fixed allowed ->
               if
                 not (List.exists def_backends ~f:(fun b -> List.mem allowed b ~equal:String.equal))
               then
                 fail
                   (Printf.sprintf
                      "the backend-default reader at %s:%d (%s) reads `%s` (%s), which does not \
                       overlap the backends it can run on (%s)"
                      file line stanza_desc name
                      (String.concat ~sep:", " def_backends)
                      (match allowed with [] -> "none" | xs -> String.concat ~sep:", " xs)))));
  (* One relative lock spelling, many locks (staging#1593): dune keys a relative name by the
     directory it resolves in, so the same spelling written in two directories serializes each
     directory's actions and nothing across them -- the training lock's failure, for any lock.
     Judged on the RESOLVED paths, so `../shared/name` written from two sibling directories, which
     is one lock, stays accepted. *)
  List.sort !relative_lock_sites ~compare:(fun (a, _, _, _) (b, _, _, _) -> String.compare a b)
  |> List.group ~break:(fun (a, _, _, _) (b, _, _, _) -> not (String.equal a b))
  |> List.iter ~f:(fun sites ->
      let spelled, _, _, _ = List.hd_exn sites in
      let resolved =
        List.map sites ~f:(fun (_, _, path, _) -> path)
        |> List.dedup_and_sort ~compare:String.compare
      in
      if List.length resolved > 1 then
        let places =
          List.map sites ~f:(fun (_, directory, _, where) ->
              Printf.sprintf "%s (directory `%s`)" where
                (if String.is_empty directory then "." else directory))
          |> List.dedup_and_sort ~compare:String.compare
        in
        fail
          (Printf.sprintf
             "the lock `%s` is spelled without a leading `/` in %s -- dune resolves a relative \
              lock name against the directory the stanza applies to, so these are %d locks (%s) \
              and the actions under them overlap across the directories; spell it `/%s` for one \
              global lock, or give each directory's lock a name of its own"
             spelled
             (String.concat ~sep:" and " places)
             (List.length resolved)
             (String.concat ~sep:", " (List.map resolved ~f:(Printf.sprintf "`%s`")))
             (Stdlib.Filename.basename spelled)));
  (* Every static format a repository scanner hands to a Verdict refusal or claim, related to all
     permanent control goldens. The filename conventions are the repository's existing control
     vocabulary; a scan whose live golden embeds its controls announces the same thing with the
     heading [Synthetic controls:]. Production goldens without either signal cannot accidentally
     answer. *)
  let refusal_diagnostics =
    Set.to_list !scanner_sources
    |> List.concat_map ~f:(fun source ->
        match List.Assoc.find sources ~equal:String.equal source with
        | None -> [] (* already refused at the derivation site above *)
        | Some on_disk ->
            Refusals.diagnostics (In_channel.read_all on_disk)
            |> List.map ~f:(fun diagnostic -> (source, diagnostic)))
  in
  let refusal_exemptions : (string * string) list = [] in
  let exemption_map = Map.of_alist_exn (module String) refusal_exemptions in
  let refusal_exemptions_used = ref (Set.empty (module String)) in
  let refusal_key source diagnostic =
    Printf.sprintf "%s:%d:%s" source diagnostic.Refusals.line diagnostic.Refusals.identity
  in
  let refusal_coverage = Refusals.coverage ~control_text (List.map refusal_diagnostics ~f:snd) in
  let orphan_refusals =
    List.zip_exn refusal_diagnostics refusal_coverage
    |> List.filter_map ~f:(fun ((source, diagnostic), covered) ->
        if covered then None
        else
          let key = refusal_key source diagnostic in
          if Map.mem exemption_map key then (
            refusal_exemptions_used := Set.add !refusal_exemptions_used key;
            None)
          else Some (source, diagnostic))
  in
  List.iter orphan_refusals ~f:(fun (source, diagnostic) ->
      fail
        (Printf.sprintf
           "%s:%d scanner refusal `%s` appears in no permanent control golden -- exercise that \
            refusal in a *_cases.expected or *_control.expected test, add it to an embedded \
            `Synthetic controls:` section, or exempt the exact fragment with a reason; an embedded \
            section also needs the source's row in `raw_entries` of \
            test/support/refusal_control_manifest.ml, which `Refusal_control_manifest.print` \
            writes ready to paste on stderr while the row is missing or empty; after a rewording, \
            tools/refusal-manifest-sync.sh rewrites a stale row with its keys and goldens"
           source diagnostic.Refusals.line diagnostic.fragment));
  let stale_refusal_exemptions =
    Set.diff
      (Set.of_list (module String) (List.map refusal_exemptions ~f:fst))
      !refusal_exemptions_used
  in
  if not (Set.is_empty stale_refusal_exemptions) then
    fail
      (Printf.sprintf
         "scanner-refusal exemptions no extracted diagnostic needs any more -- drop them: %s"
         (String.concat ~sep:", " (Set.to_list stale_refusal_exemptions)));
  (* gh-ocannl-1233: the same question of `exempt_reads`. Every control tree carries each entry's
     reader ([control_context]), so a tree with no library source cannot trip this. *)
  let stale_reads =
    Set.diff
      (Set.of_list (module String) (List.map exempt_reads ~f:fst))
      (Set.of_list (module String) !exempt_read_table)
  in
  if not (Set.is_empty stale_reads) then
    fail
      (Printf.sprintf
         "exempted run-time reads no source makes any more -- drop them from `exempt_reads`: %s"
         (String.concat ~sep:", " (Set.to_list stale_reads)));
  (* The coverage of the gate half, stated rather than assumed: a library outside these directories
     has no sources here to check its `preprocessor_deps` against, and says so above if it declares
     a gate at all -- but a gate it FAILS to declare is invisible from here, so the boundary belongs
     in the golden where widening it is a reviewable diff. *)
  printf "Directories whose sources this scan reads:\n";
  Set.iter scanned_dirs ~f:(fun dir -> printf "  %s\n" (if String.is_empty dir then "." else dir));
  printf "\nPer-module tracing gates, and the library whose preprocessor_deps declares each:\n";
  List.sort !gate_table ~compare:(fun (_, a, _) (_, b, _) -> String.compare a b)
  |> List.iter ~f:(fun (where, gate, source) -> printf "  %-30s %s (%s)\n" gate where source);
  printf
    "\nAmbient variables a module reads by name at run time, and the stanza that declares each:\n";
  List.sort !read_table ~compare:(fun (_, a, _) (_, b, _) -> String.compare a b)
  |> List.iter ~f:(fun (where, read, source) -> printf "  %-30s %s (%s)\n" read where source);
  printf "\nRun-time reads exempted from declaration, each for the reason `exempt_reads` gives:\n";
  List.dedup_and_sort !exempt_read_table ~compare:String.compare |> List.iter ~f:(printf "  %s\n");
  printf
    "\n\
     Programs starting a search with a run that can select cc, each pinning the cc vector file\n\
     (%s) or saying why its claims hold at every width (gh-ocannl-1368):\n"
    (String.concat ~sep:", " (List.map vector_file_keys ~f:(fun (key, _) -> "`" ^ key ^ "`")));
  (* The derivations, so an entry point or a pinning helper that appears or vanishes is a reviewable
     diff. *)
  printf "  (the search's entry points: %s)\n"
    (String.concat ~sep:", "
       (List.map search_values ~f:(String.concat ~sep:".")
       @ List.map search_values ~f:(fun path -> applied_spelling (List.last_exn path))
       @ List.map search_wrappers ~f:(fun w -> String.concat ~sep:"." (wrapper_path w))));
  printf "  (the blessed support values pinning the file: %s)\n"
    (String.concat ~sep:", " (List.map vector_file_blessed ~f:(fun (m, v) -> m ^ "." ^ v)));
  List.sort !search_table ~compare:(fun (a, _, _) (b, _, _) -> String.compare a b)
  |> List.iter ~f:(fun (where, via, answer) -> printf "  %s (%s): %s\n" where via answer);
  let stale_gateless =
    List.concat_map gateless_dirs ~f:(fun (file, (aliases, _)) ->
        Option.value_map aliases
          ~default:[ (file, None) ]
          ~f:(fun aliases -> List.map aliases ~f:(fun alias -> (file, Some alias))))
    |> List.filter ~f:(fun expected ->
        not
          (List.mem !gateless_used expected ~equal:(fun (file, alias) (used_file, used_alias) ->
               String.equal file used_file && Option.equal String.equal alias used_alias)))
  in
  if not (List.is_empty stale_gateless) then
    fail
      (Printf.sprintf
         "directories exempted from the ambient gate that no longer run tests -- drop them from \
          the exemption list: %s"
         (String.concat ~sep:", "
            (List.map stale_gateless ~f:(fun (file, alias) ->
                 file ^ Option.value_map alias ~default:"" ~f:(fun alias -> " @" ^ alias)))));
  printf "\nAmbient environment gates, by dune file and every alias whose build runs one:\n";
  List.sort !gated ~compare:(fun (a, x) (b, y) ->
      match String.compare a b with 0 -> String.compare x y | c -> c)
  |> List.iter ~f:(fun (dune_file, alias) -> printf "  %-40s @%s\n" dune_file alias);
  List.iter gateless_dirs ~f:(fun (dir, (aliases, why)) ->
      printf "  %s%s -- no gate: %s\n" dir
        (Option.value_map aliases ~default:"" ~f:(fun aliases ->
             " (" ^ String.concat ~sep:", " aliases ^ ")"))
        why);
  printf "\nCredential variables no stanza may declare (%s, gh-ocannl-1280):\n  %s\n"
    credential_env_file
    (String.concat ~sep:" | " (List.map credential_patterns ~f:credential_pattern_text));
  (* gh-ocannl-659. The golden holds which backend WORDS a dune file's markers use, not how many
     stanzas carry each: a tally there would move on every test added anywhere in the repository,
     which is the churn gh-ocannl-665 took out of `config_dep_completeness` for the same reason. The
     per-stanza classification is not centralized here at all -- it lives in the marker comment next
     to the stanza, which is the point of putting it there; what this file pins is that a directory
     did not quietly lose a whole class of them. *)
  printf
    "\n\
     Backend declarations, by dune file. Every stanza that runs an executable either declares\n\
     `(env_var %s)`, or carries the marker comment\n\
    \    ; %s <%s> -- <reason>\n\
     inside its parentheses. What is held here is which WORDS a file's markers use, not how many\n\
     stanzas carry each: the per-stanza reasons live next to the stanzas, where the next author\n\
     will copy them from, and the tallies go to stderr (gh-ocannl-659, gh-ocannl-665).\n"
    Scan.backend_env_var Scan.marker_sentinel
    (String.concat ~sep:"|" Scan.marker_backends);
  List.sort !by_file ~compare:(fun (a, _) (b, _) -> String.compare a b)
  |> List.iter ~f:(fun (dune_file, present) ->
      printf "  %s: %s\n" dune_file
        (if List.is_empty present then "nothing that runs a test executable"
         else String.concat ~sep:"; " present));
  (* gh-ocannl-783. The golden holds which FAMILIES a dune file has derived members of, not how many
     stanzas each has -- the same reason the two sections above hold words and verdicts rather than
     tallies: a count would move whenever a Metal test or a lifecycle probe is added, and what is
     worth a reviewable diff is a directory acquiring or losing a family. The per-member table, with
     the alias that reaches each, goes to stderr. *)
  printf
    "\n\
     Focused aggregate families, by dune file (gh-ocannl-783). Each family alias is spelled\n\
     identically in every directory that has members, so `dune build @<family>` from the workspace\n\
     root runs the whole family; membership is derived from what a member stanza declares, and a\n\
     member the family's `(alias (name <family>) (deps ...))` stanza omits fails this scan.\n";
  List.map !family_table ~f:(fun (dune_file, family, _, _) -> (dune_file, family))
  |> List.dedup_and_sort ~compare:Poly.compare
  |> List.group ~break:(fun (a, _) (b, _) -> not (String.equal a b))
  |> List.iter ~f:(fun group ->
      printf "  %s: %s\n"
        (fst (List.hd_exn group))
        (String.concat ~sep:", " (List.map group ~f:snd)));
  printf
    "\n\
     Policy-invariance opt-outs (gh-ocannl-1104): members of @%s whose stanza leaves them out of\n\
     the numerics-mode matrix, each with its reason.\n"
    Policy.family_alias;
  List.iter (List.sort !policy_opt_out_table ~compare:Poly.compare)
    ~f:(fun (dune_file, _line, identity, reason) ->
      (* No line: an edit above the stanza would move every entry of the golden. *)
      printf "  %s, the %s -- %s\n" dune_file identity reason);
  eprintf
    "Focused-aggregate members, and the family alias that reaches each (not diffed -- see \
     gh-ocannl-665):\n\
     %s\n"
    (String.concat ~sep:"\n"
       (List.map (List.sort !family_table ~compare:Poly.compare)
          ~f:(fun (dune_file, family, identity, aggregated) ->
            Printf.sprintf "  %-24s %-40s the %s%s" ("@" ^ family) dune_file identity
              (if aggregated then "" else " -- NOT AGGREGATED"))));
  eprintf
    "Backend classification of every stanza that runs an executable (not diffed -- see \
     gh-ocannl-665):\n\
     %s\n"
    (String.concat ~sep:"\n" (List.rev !classification));
  eprintf "Totals: %d such stanzas, against a raw-text floor of %d.\n" !placed_subjects
    !subject_floor;
  (* The two populations, compared as SORTED LISTS OF STANZAS rather than as totals. A number would
     say "one short" and leave which stanza to arithmetic; these say which file and line each reader
     is alone on, and the claim below is about the stanzas themselves (gh-ocannl-708). Both
     directions, because they fail differently: a stanza only the floor names is the walk going
     blind, and one only the walk places is a stanza whose enforcement nothing independent vouches
     for. *)
  let placed_identities = List.sort (List.map !walk_places ~f:fst) ~compare:String.compare in
  let floored_identities = List.sort !floor_names ~compare:String.compare in
  let detail = Map.of_alist_multi (module String) !walk_places in
  let describe identity =
    match Map.find detail identity with Some (what :: _) -> what | _ -> identity
  in
  (* As MULTISETS, not sets. Two stanzas opening on the same line of the same file share an
     identity, and comparing deduplicated lists would let the floored one answer for the other --
     the collapse `config_dep_completeness` compares (directory, executable) pairs with multiplicity
     to avoid (Codex P2, rounds 2 and 3 of PR #343). *)
  let counts identities =
    List.fold identities
      ~init:(Map.empty (module String))
      ~f:(fun tally identity ->
        Map.update tally identity ~f:(fun n -> 1 + Option.value n ~default:0))
  in
  let excess these those =
    let those = counts those in
    Map.to_alist (counts these)
    |> List.concat_map ~f:(fun (identity, mine) ->
        let theirs = Option.value (Map.find those identity) ~default:0 in
        List.init (Int.max 0 (mine - theirs)) ~f:(fun _ -> identity))
  in
  let walk_only = excess placed_identities floored_identities in
  let floor_only = excess floored_identities placed_identities in
  (* The claim is quantified over the UNION, through `Verdict.p_all`, which carries the
     non-emptiness guard with it: a scan that stopped reading dune files altogether would leave two
     empty populations, and "the same stanzas" holds vacuously of nothing (gh-ocannl-729). *)
  let population =
    List.dedup_and_sort (placed_identities @ floored_identities) ~compare:String.compare
  in
  let placed_counts = counts placed_identities and floored_counts = counts floored_identities in
  let named_by_both identity =
    Option.value (Map.find placed_counts identity) ~default:0
    = Option.value (Map.find floored_counts identity) ~default:0
  in
  (match walk_only with
  | [] -> eprintf "Every one of them has a second reader's floor under it.\n"
  | walk_only ->
      eprintf
        "The %d standing on the walk alone -- a site is placed and the raw reader names nothing \
         there. Teach `Scan.raw_stanza_of` the shape, or the rule applies to a stanza nothing \
         independent vouches for:\n\
         %s\n"
        (List.length walk_only)
        (String.concat ~sep:"\n" (List.map walk_only ~f:(fun i -> "  " ^ describe i))));
  (match floor_only with
  | [] -> ()
  | floor_only ->
      eprintf
        "And the %d the raw reader names with no site placed -- the walk reading the file with a \
         hole in it:\n\
         %s\n"
        (List.length floor_only)
        (String.concat ~sep:"\n" (List.map floor_only ~f:(fun i -> "  " ^ i))));
  printf "\n";
  Verdict.p
    "every stanza that runs an executable either declares the backend variable or says in place \
     why it does not"
    (!xor_violations = 0);
  Verdict.p
    "no `(env_var ...)` declares a variable the ambient record carries, which every rule depending \
     on `ocannl_config` reruns for already"
    (!recorded_violations = 0);
  Verdict.p
    "every marker the text spells was read as one, and every stanza the raw text shows running an \
     executable has a site placed for it"
    (!marker_holes = 0);
  Verdict.p_all
    "every stanza either reader names as running an executable is named by the other too" population
    ~f:named_by_both;
  (* The relationship, and a floor under the population that carries it (gh-ocannl-729): a
     derivation that stopped finding members -- a marker grammar change, a renamed instrumentation
     module, a glob that stopped reaching the sources -- would leave "every member is aggregated"
     true of nothing and print the line a healthy repository prints. The floor is a statement about
     the REPOSITORY, so it is asked only of a run that has it: the control's synthetic trees
     legitimately contain one member or none, and the relationship is checked over them either way.
     Same shape, and the same reasoning, as the refusal census floor below. *)
  let family_members = List.sort !family_table ~compare:Poly.compare in
  let family_unaggregated = List.filter family_members ~f:(fun (_, _, _, reached) -> not reached) in
  let found family =
    List.count family_members ~f:(fun (_, alias, _, _) -> String.equal alias family.family_alias)
  in
  let family_floor_met =
    (not repository_census) || List.for_all families ~f:(fun f -> found f >= f.family_floor)
  in
  List.iter families ~f:(fun family ->
      if repository_census && found family < family.family_floor then
        fail
          (Printf.sprintf
             "the repository's `%s` derivation finds %d member%s, against a floor of %d -- that \
              derivation has stopped finding them, and a family whose membership is empty is \
              aggregated completely by an empty stanza"
             family.family_alias (found family)
             (if found family = 1 then "" else "s")
             family.family_floor));
  eprintf "Focused-aggregate members derived, per family, against each family's own floor:\n%s\n"
    (String.concat ~sep:"\n"
       (List.map families ~f:(fun family ->
            Printf.sprintf "  %-20s %d (floor %d)" ("@" ^ family.family_alias) (found family)
              family.family_floor)));
  (* Quantified over the dune files scanned -- non-empty in every run, the controls' synthetic trees
     included -- rather than over the members, which a control tree legitimately has none of: the
     member population's own floor is the repository-gated one folded in beside it. *)
  let unaggregated_files =
    Set.of_list
      (module String)
      (List.map family_unaggregated ~f:(fun (dune_file, _, _, _) -> dune_file))
  in
  Verdict.p_all
    "every focused-aggregate member is reached by its family alias, and a repository-wide \
     derivation finds enough of them for the rule to be about something"
    dune_files ~f:(fun (dune_file, _) ->
      (not (Set.mem unaggregated_files dune_file)) && family_floor_met);
  let manual_count = List.length !manual_aliases in
  let stall_count = List.length !stall_probe_units in
  let manual_floor_met = (not repository_census) || (manual_count >= 2 && stall_count >= 2) in
  eprintf
    "Manual-only aliases and `%s` stall units: %d alias(es), %d unit(s) (floor 2 each; not part of \
     the golden)\n"
    stall_probe_library manual_count stall_count;
  Verdict.p_all
    "no manual alias or gpu_recovery stall test is reachable from slow, runtest, train, or any \
     aggregate alias"
    dune_files ~f:(fun (dune_file, _) ->
      (not (Set.mem !manual_isolation_violations dune_file)) && manual_floor_met);
  if repository_census then (
    let derived_scanner_sources =
      Set.to_list !scanner_sources |> List.sort ~compare:String.compare
    in
    let manifest_sources = List.sort Refusal_manifest.sources ~compare:String.compare in
    printf
      "\n\
       Scanner refusal controls (gh-ocannl-800). Sources come from repository-wide scan rules;\n\
       controls are *_cases.expected, *_control.expected, or a live scan golden with an explicit\n\
       `Synthetic controls:` section. Printf substitutions do not decide coverage.\n";
    printf "  statically extracted diagnostics: at least %d (count and details on stderr)\n"
      refusal_diagnostic_floor;
    printf "  named exemptions with reasons:\n";
    if List.is_empty refusal_exemptions then printf "    (none)\n"
    else List.iter refusal_exemptions ~f:(fun (key, reason) -> printf "    %s -- %s\n" key reason);
    eprintf "Repository scanner refusal diagnostics: %d (not part of the golden):\n"
      (List.length refusal_diagnostics);
    List.iter2_exn refusal_diagnostics refusal_coverage ~f:(fun (source, diagnostic) covered ->
        eprintf "  %s:%d  %s%s\n" source diagnostic.Refusals.line diagnostic.fragment
          (if covered then ""
           else if Map.mem exemption_map (refusal_key source diagnostic) then " -- EXEMPT"
           else " -- ORPHAN"));
    Verdict.p_all ~min:10 "repository-wide scan rules resolve to scanner sources"
      (Set.to_list !scanner_sources) ~f:(fun source ->
        List.Assoc.mem sources source ~equal:String.equal);
    Verdict.p "the refusal-control manifest source set equals the derived scanner census"
      (List.equal String.equal manifest_sources derived_scanner_sources);
    let not_among these those =
      List.filter these ~f:(fun source -> not (List.mem those source ~equal:String.equal))
    in
    List.iter (not_among derived_scanner_sources manifest_sources) ~f:(fun source ->
        eprintf
          "  %s has no row in `raw_entries` of test/support/refusal_control_manifest.ml -- its \
           golden run's `Refusal_control_manifest.print` writes the row on stderr\n"
          source);
    List.iter (not_among manifest_sources derived_scanner_sources) ~f:(fun source ->
        eprintf "  %s has a manifest row but is no repository-wide scan's source\n" source);
    Verdict.p_all ~min:10 "the permanent control-golden corpus is present" control_goldens
      ~f:(fun (_path, on_disk) -> not (String.is_empty (In_channel.read_all on_disk)));
    let orphan_keys =
      Set.of_list
        (module String)
        (List.map orphan_refusals ~f:(fun (source, diagnostic) -> refusal_key source diagnostic))
    in
    Verdict.p_all ~min:refusal_diagnostic_floor
      "every statically recoverable scanner refusal diagnostic appears in a control golden or has \
       a named reasoned exemption"
      refusal_diagnostics ~f:(fun (source, diagnostic) ->
        (not (Set.mem orphan_keys (refusal_key source diagnostic)))
        && Set.is_empty stale_refusal_exemptions));
  Verdict.success_trailer ~blank_line:true
    [
      "no `(env_var ...)` restates a variable the ambient record carries, every test directory \
       carries the ambient gate, and every per-module tracing gate is declared by the library \
       whose modules read it.";
    ];
  if repository_census then
    List.Assoc.find sources "test/operations/env_var_deps.ml" ~equal:String.equal
    |> Option.iter ~f:(fun source -> Refusal_manifest.print source)

(* gh-ocannl-1425's negative control, and why it runs the checker rather than inspecting it.

   A control written from today's corpus encodes the ABSENCE of the shape it is about: no stanza in
   this repository declares a variable the ambient record carries, so a check that reported nothing
   and a check that decided nothing would both pass over it, and the second is what an unexercised
   rule quietly becomes. So the rule is put to a tree the repository does not contain: one dune file
   and two sources, handed to THIS executable in a child process, once declaring only variables the
   record leaves out -- someone else's, a reserved tooling name, the backend -- and once declaring
   two it carries besides: a key inside a `(subdir …)` group, and an unknown lowercase name at the
   top level.

   Everything but those two declarations is held fixed between the two runs, so the difference in
   verdict is the rule's and nothing else's. The tree is built to satisfy the file's other rules --
   the fixtures for the gateless list are DERIVED from that list, so they cannot drift from it --
   which buys the sharper claim: the violating tree exits 1 and names both variables, and the
   legitimate one exits 0. *)

let control_root_paths = [ "t/dune"; "t/probe.ml"; "t/nested/probe2.ml" ]
let control_probe = "let () = ()\n"

(* The key the violating arm declares inside the group, and the unknown name it declares at the top
   level: lowercase, so the record's `Env_unknown_key` arm is the one asked. *)
let control_recorded_key = "OCANNL_BUILD_FILES_PREFIX"
let control_recorded_unknown = "ocannl_backedn"

let control_subject ~declares =
  Printf.sprintf
    {dune|(executable
 (name probe)
 (modules probe))

(rule
 ; ocannl-backend: none -- a synthetic control fixture, which runs on no device at all.
 (target probe.actual)
 (deps
  ocannl_config
  (env_var HOME)
  (env_var OCANNL_TOOL_PROBE_DIR)
%s  %%{dep:probe.exe})
 (action
  (with-stdout-to
   %%{target}
   (run ./probe.exe))))

; The same pair inside a `(subdir …)`: the declaration under control sits here in the violating run,
; so that a scan reading only the top level would pass it.
(subdir
 nested
 (executable
  (name probe2)
  (modules probe2))
 (rule
  (target probe2.actual)
  (deps
   ocannl_config
   (env_var %s)
%s   %%{dep:probe2.exe})
  (action
   (with-stdout-to
    %%{target}
    (run ./probe2.exe)))))
|dune}
    (if declares then Printf.sprintf "  (env_var %s)\n" control_recorded_unknown else "")
    Scan.backend_env_var
    (if declares then Printf.sprintf "   (env_var %s)\n" control_recorded_key else "")

(* The rest of the tree exists only so that the two runs differ in ONE verdict. The gateless list is
   checked for staleness against the files that make it necessary, so a tree without those files
   fails for reasons that have nothing to do with the rule under control. *)
let control_context () =
  let gateless_files =
    List.map gateless_dirs ~f:(fun (file, (aliases, _)) ->
        let content =
          match aliases with
          | None ->
              Printf.sprintf
                "(test (name gateless) (deps (universe) (env_var %s)) (modules gateless))\n"
                Scan.backend_env_var
          | Some aliases ->
              "(executable (name metal_queue_probe) (modules metal_queue_probe) "
              ^ configuration_free_canary_linkage ^ ")\n"
              ^ String.concat ~sep:""
                  (List.map aliases ~f:(fun alias ->
                       Printf.sprintf
                         "(rule (alias %s) (deps (universe) (env_var %s)) (action (run \
                          %%{exe:metal_queue_probe.exe})))\n"
                         alias Scan.backend_env_var))
        in
        (file, content))
  in
  (* gh-ocannl-1233: each `exempt_reads` entry's reader, a library source making that one read, so
     that the refusal of a stale entry is asked of every control tree as it is of the repository. *)
  let read_files =
    List.map exempt_reads ~f:(fun (key, _) ->
        match String.rsplit2 key ~on:':' with Some pair -> pair | None -> (key, key))
    |> Map.of_alist_multi (module String)
    |> Map.to_alist
    |> List.map ~f:(fun (file, names) ->
        ( file,
          String.concat (List.map names ~f:(Printf.sprintf "let _ = Stdlib.Sys.getenv_opt %S\n")) ))
  in
  let library_dunes =
    List.map read_files ~f:(fun (file, _) ->
        let name = Stdlib.Filename.(chop_extension (basename file)) in
        ( Stdlib.Filename.dirname file ^ "/dune",
          Printf.sprintf "(library (name %s) (modules %s))\n" name name ))
    |> Map.of_alist_multi (module String)
    |> Map.to_alist
    |> List.map ~f:(fun (dune, stanzas) -> (dune, String.concat stanzas))
  in
  gateless_files @ library_dunes @ read_files

let write_file path data =
  let dir = Stdlib.Filename.dirname path in
  let rec mkdirs dir =
    if not (String.equal dir Stdlib.Filename.current_dir_name || Stdlib.Sys.file_exists dir) then (
      mkdirs (Stdlib.Filename.dirname dir);
      try Unix.mkdir dir 0o755 with Unix.Unix_error (Unix.EEXIST, _, _) -> ())
  in
  mkdirs dir;
  Out_channel.write_all path ~data

(* The tree is this process's to remove: it was made by `Filename.temp_dir`, which creates a fresh
   directory nothing else holds. Removal is best effort -- a control that failed to tidy up is not a
   control that decided wrongly, and the temporary directory is the operating system's to reclaim
   either way. *)
let rec remove_tree path =
  match Unix.lstat path with
  | { Unix.st_kind = Unix.S_DIR; _ } ->
      Array.iter (Stdlib.Sys.readdir path) ~f:(fun entry ->
          remove_tree (Stdlib.Filename.concat path entry));
      Unix.rmdir path
  | _ -> Unix.unlink path
  | exception Unix.Unix_error _ -> ()

let describe_status = function
  | Unix.WEXITED n -> Printf.sprintf "exited %d" n
  | Unix.WSIGNALED n -> Printf.sprintf "was killed by signal %d" n
  | Unix.WSTOPPED n -> Printf.sprintf "was stopped by signal %d" n

(* Through temporary FILES rather than pipes, for the reason `generated_provenance` gives: the child
   writes to both streams, and reading two pipes in sequence deadlocks as soon as the one not being
   read fills its buffer. *)
(* Every control tree carries the runners' credential deny-list, without which the checker refuses
   to run (gh-ocannl-1280): the shipping helper's own text, copied in from the file this rule depends
   on, so each tree reads the list the repository does. [`Absent] and [`Text] are the credential
   control's own arms. *)
let shipped_credential_env =
  lazy (In_channel.read_all (Stdlib.Filename.concat "../.." credential_env_file))

let shipped_repo_root = lazy (Stdlib.Filename.concat (Stdlib.Sys.getcwd ()) "../..")

let shipped_routine_logging_env =
  lazy
    (match Routine_logging_source.repo_exports_of_root (Lazy.force shipped_repo_root) with
    | Ok exports -> Routine_logging_source.initial_env_of_repo_exports exports
    | Error reason ->
        failwith ("env_var_deps --control: failed to derive repo module exports: " ^ reason))

let run_checker ?(credentials = `Shipped) ?(exports_root = `Shipped) ~root ~exe args =
  let repo_root = Lazy.force shipped_repo_root in
  let args =
    let place text =
      write_file (Stdlib.Filename.concat root credential_env_file) text;
      if List.mem args credential_env_file ~equal:String.equal then args
      else args @ [ credential_env_file ]
    in
    match credentials with
    | `Shipped -> place (Lazy.force shipped_credential_env)
    | `Text text -> place text
    | `Absent -> args
  in
  let args =
    match exports_root with `Shipped -> "--exports-root" :: repo_root :: args | `Absent -> args
  in
  let capture suffix = Stdlib.Filename.temp_file "evd_control" suffix in
  let out_path = capture ".out" and err_path = capture ".err" in
  let open_capture p = Unix.openfile p [ Unix.O_WRONLY; Unix.O_TRUNC ] 0o600 in
  let out = open_capture out_path and err = open_capture err_path in
  let here = Stdlib.Sys.getcwd () in
  Stdlib.Sys.chdir root;
  let pid = Unix.create_process exe (Array.of_list (exe :: args)) Unix.stdin out err in
  let _, status = Unix.waitpid [] pid in
  Stdlib.Sys.chdir here;
  Unix.close out;
  Unix.close err;
  let text = In_channel.read_all out_path ^ In_channel.read_all err_path in
  (try Unix.unlink out_path with Unix.Unix_error _ -> ());
  (try Unix.unlink err_path with Unix.Unix_error _ -> ());
  (* What the child refused -- exited 1, not stopped by an exception -- is what a mapped control
     claim may answer for (gh-ocannl-1207). *)
  if Poly.equal status (Unix.WEXITED 1) then
    Refusal_manifest.observe_refused_run ~source:"test/operations/env_var_deps.ml" text;
  (status, text)

(* gh-ocannl-1233: the runs a control claim asserts on, attributed to it by its label, so that a
   `raw_direct_evidence` entry naming the claim is checked against what THOSE runs refused rather
   than against every run of this process. Each call names the claim it sits beside. Supplemental
   claims use [offer] where the manifest assigns evidence to a different claim. *)
let attribute ?offer claim runs =
  Refusal_manifest.attribute ?offer ~source:"test/operations/env_var_deps.ml" ~claim
    (List.map runs ~f:snd)

(* The sources [control_root_paths] names beside its dune file. *)
let write_control_sources root =
  write_file (Stdlib.Filename.concat root "t/probe.ml") control_probe;
  write_file (Stdlib.Filename.concat root "t/nested/probe2.ml") control_probe

let control () =
  (* Absolute before the chdir: `Sys.executable_name` resolves the name this process was started
     with, and a relative one would name nothing from inside the temporary tree. *)
  let exe =
    let name = Stdlib.Sys.executable_name in
    if Stdlib.Filename.is_relative name then Stdlib.Filename.concat (Stdlib.Sys.getcwd ()) name
    else name
  in
  let root = Stdlib.Filename.temp_dir "evd_control" "" in
  let context = control_context () in
  List.iter context ~f:(fun (file, content) ->
      write_file (Stdlib.Filename.concat root file) content);
  write_control_sources root;
  let paths = control_root_paths @ List.map context ~f:fst in
  let run ~declares =
    write_file (Stdlib.Filename.concat root "t/dune") (control_subject ~declares);
    run_checker ~root ~exe ("." :: paths)
  in
  let report label (status, text) =
    eprintf "the control's %s run %s. Its captured output:\n%s\n" label (describe_status status)
      text
  in
  let violating = run ~declares:true in
  let legitimate = run ~declares:false in
  (* The exact sentence the rule produces, naming each variable, so that the control observes THIS
     rule failing and not merely the child's misfortune -- the argument gh-ocannl-692 made for
     `generated_provenance`. *)
  let refuses name =
    String.is_substring (snd violating)
      ~substring:(Printf.sprintf "declares `(env_var %s)`, %s" name recorded_diagnostic)
  in
  let violating_reported =
    (match fst violating with Unix.WEXITED 1 -> true | _ -> false) && refuses control_recorded_key
  in
  let unknown_reported = refuses control_recorded_unknown in
  let legitimate_passed =
    (match fst legitimate with Unix.WEXITED 0 -> true | _ -> false)
    && not (String.is_substring (snd legitimate) ~substring:recorded_diagnostic)
  in
  if not (violating_reported && unknown_reported) then report "violating" violating;
  if not legitimate_passed then report "legitimate" legitimate;
  printf
    "The rule is put to a tree this repository does not contain: two rules declaring only\n\
     variables the ambient record leaves out (`HOME`, a reserved tooling name, `%s`), and\n\
     the same tree declaring `(env_var %s)` inside a `(subdir …)` group and\n\
     `(env_var %s)` at the top level besides. Nothing else differs between the two runs.\n\n"
    Scan.backend_env_var control_recorded_key control_recorded_unknown;
  attribute
    "the checker exits 1 and names a key the ambient record carries, declared inside a `(subdir \
     …)` group"
    [ violating ];
  attribute ~offer:true "an unknown lowercase name the record carries too is named in the same run"
    [ violating ];
  Verdict.p
    "the checker exits 1 and names a key the ambient record carries, declared inside a `(subdir \
     …)` group"
    violating_reported;
  Verdict.p "an unknown lowercase name the record carries too is named in the same run"
    unknown_reported;
  Verdict.p
    "the same tree declaring only someone else's variable, a reserved tooling name and the backend \
     passes and says nothing about it"
    legitimate_passed;
  try remove_tree root with Unix.Unix_error _ -> ()

(* gh-ocannl-1280's control. No stanza in this repository declares a credential, so a control read
   off today's corpus would pass whether the rule had teeth or not. The tree is the one above in its
   legitimate arm -- which passes -- plus one rule declaring a single `(env_var ...)`; the arms
   differ in that one name, or in the deny-list the checker is handed, and in nothing else. *)

let credential_subject ?(pform = false) name =
  control_subject ~declares:false
  ^
  if pform then
    Printf.sprintf
      "\n\
       (rule\n\
      \ (target credential.fixture)\n\
      \ (action\n\
      \  (with-stdout-to\n\
      \   %%{target}\n\
      \   (echo \"%%{env:%s=}\"))))\n"
      name
  else
    Printf.sprintf
      "\n\
       (rule\n\
      \ (target credential.fixture)\n\
      \ (deps\n\
      \  (env_var %s))\n\
      \ (action\n\
      \  (with-stdout-to\n\
      \   %%{target}\n\
      \   (echo \"\"))))\n"
      name

let credential_control () =
  let exe =
    let name = Stdlib.Sys.executable_name in
    if Stdlib.Filename.is_relative name then Stdlib.Filename.concat (Stdlib.Sys.getcwd ()) name
    else name
  in
  let root = Stdlib.Filename.temp_dir "evd_credential" "" in
  let context = control_context () in
  List.iter context ~f:(fun (file, content) ->
      write_file (Stdlib.Filename.concat root file) content);
  write_control_sources root;
  let paths = control_root_paths @ List.map context ~f:fst in
  let run ?credentials ?pform name =
    write_file (Stdlib.Filename.concat root "t/dune") (credential_subject ?pform name);
    run_checker ?credentials ~root ~exe ("." :: paths)
  in
  let refused ~diagnostic (status, text) =
    Poly.equal status (Unix.WEXITED 1) && String.is_substring text ~substring:diagnostic
  in
  let passed (status, text) =
    Poly.equal status (Unix.WEXITED 0)
    && not (String.is_substring text ~substring:"a credential variable on the deny-list")
  in
  let declared name = Printf.sprintf "declares `(env_var %s)`, a credential variable" name in
  let read name = Printf.sprintf "reads `%%{env:%s=...}`, a credential variable" name in
  let unreadable = "the credential deny-list in " ^ credential_env_file ^ " cannot be read" in
  let report label (status, text) =
    eprintf "the credential control's %s run %s. Its captured output:\n%s\n" label
      (describe_status status) text
  in
  let exact = run "GH_TOKEN" in
  let pattern = run "FOO_API_KEY" in
  let near_miss = run "FOO_API_KEYS" in
  let pform_read = run ~pform:true "GH_TOKEN" in
  let pform_near_miss = run ~pform:true "FOO_API_KEYS" in
  (* The program itself reading one by name, with nothing declared: its module gains the read, then
     goes back to the plain probe. *)
  let source_read =
    write_file
      (Stdlib.Filename.concat root "t/probe.ml")
      (control_probe ^ "let _ = Sys.getenv_opt \"GH_TOKEN\"\n");
    let result = run "FOO_API_KEYS" in
    write_file (Stdlib.Filename.concat root "t/probe.ml") control_probe;
    result
  in
  let absent = run ~credentials:`Absent "FOO_API_KEYS" in
  let odd_pattern =
    run ~credentials:(`Text "credential_env_patterns='GH_TOKEN|GH_*_KEY'\n") "FOO_API_KEYS"
  in
  let claims =
    [
      ( "a stanza declaring `(env_var GH_TOKEN)`, a name on the deny-list, is refused by name",
        "exact",
        exact,
        refused ~diagnostic:(declared "GH_TOKEN") exact );
      ( "a stanza declaring `(env_var FOO_API_KEY)`, matched by the deny-list's `*_API_KEY`, is \
         refused by name",
        "pattern",
        pattern,
        refused ~diagnostic:(declared "FOO_API_KEY") pattern );
      ( "the same tree declaring `(env_var FOO_API_KEYS)`, which no pattern matches, passes",
        "near-miss",
        near_miss,
        passed near_miss );
      ( "a stanza reading `%{env:GH_TOKEN=}`, declaring nothing, is refused by name",
        "pform",
        pform_read,
        refused ~diagnostic:(read "GH_TOKEN") pform_read );
      ( "the same stanza reading `%{env:FOO_API_KEYS=}` passes",
        "pform-near-miss",
        pform_near_miss,
        passed pform_near_miss );
      ( "a module reading `Sys.getenv_opt \"GH_TOKEN\"`, under the passing tree, is refused by name",
        "source-read",
        source_read,
        refused ~diagnostic:"reads GH_TOKEN by name, a credential variable" source_read );
      ( "a run handed no deny-list is refused rather than passing every declaration",
        "absent",
        absent,
        refused ~diagnostic:unreadable absent );
      ( "a deny-list pattern of a shape the reader cannot match like the shell is refused",
        "odd-pattern",
        odd_pattern,
        refused ~diagnostic:unreadable odd_pattern );
    ]
  in
  List.iter claims ~f:(fun (_, label, result, ok) -> if not ok then report label result);
  printf
    "\n\
     The credential rule is put to the passing tree above plus one rule whose only dependency is\n\
     a single `(env_var ...)`: a deny-listed name, a name matched by a pattern, and a near miss;\n\
     then to the same rule reading a name through `%%{env:...}` instead, to the program's module\n\
     reading one by name, and to the near miss again with no deny-list and with one the reader\n\
     refuses (gh-ocannl-1280).\n\n";
  List.iter claims ~f:(fun (claim, case, result, ok) ->
      let offer = match case with "pattern" | "pform" | "odd-pattern" -> true | _ -> false in
      attribute ~offer claim [ result ];
      Verdict.p claim ok);
  try remove_tree root with Unix.Unix_error _ -> ()

(* gh-ocannl-708's control, and why it is a second tree rather than a stanza added to the one above.

   The rule under control here is the RELATIONSHIP between the two readers: a stanza the walk places
   a site for is a stanza the raw-text floor names. This repository contains exactly one stanza of
   the shape that used to break it -- `benchmarks/dune` running its orchestrator as `(run python3
   %{dep:test_orchestrate.py})` -- so a control read off today's corpus would pass whether the floor
   learned the shape or the shape left the repository. Put to a tree of its own, the claim is about
   the rule: the same tool handed a file this workspace builds is seen by both readers, and handed
   nothing of ours is seen by neither. *)

let floor_subject ~handed ~declares =
  Printf.sprintf
    {dune|(rule
%s (target orchestrated.actual)
 (deps ocannl_config %s)
 (action
  (with-stdout-to
   %%{target}
   (run python3 %s))))
|dune}
    (if declares then
       " ; ocannl-backend: none -- hands a script to python3, which links no backend.\n"
     else "")
    (if handed then "%{dep:orchestrate.py}" else "orchestrate.py")
    (if handed then "%{dep:orchestrate.py}" else "orchestrate.py")

let floor_control () =
  let exe =
    let name = Stdlib.Sys.executable_name in
    if Stdlib.Filename.is_relative name then Stdlib.Filename.concat (Stdlib.Sys.getcwd ()) name
    else name
  in
  let root = Stdlib.Filename.temp_dir "evd_floor" "" in
  let context = control_context () in
  List.iter context ~f:(fun (file, content) ->
      write_file (Stdlib.Filename.concat root file) content);
  (* One source, so that the run is handed both a dune file and a source: the checker refuses a tree
     with neither, since its globs matching nothing is the failure it reports first. It calls
     nothing and reads no configuration key, which keeps the tree's only subject the rule above. *)
  write_file (Stdlib.Filename.concat root "t/noop.ml") "let () = ()\n";
  let paths = "t/dune" :: "t/noop.ml" :: List.map context ~f:fst in
  let run ~handed ~declares =
    write_file (Stdlib.Filename.concat root "t/dune") (floor_subject ~handed ~declares);
    run_checker ~root ~exe ("." :: paths)
  in
  let report label (status, text) =
    eprintf "the floor control's %s run %s. Its captured output:\n%s\n" label
      (describe_status status) text
  in
  let exited n (status, _) = match status with Unix.WEXITED m -> m = n | _ -> false in
  (* The rule reaches the stanza at all: without a marker or a declaration, the checker reports it
     by name. That is the walk's half. *)
  let reported = run ~handed:true ~declares:false in
  (* And the floor's half: with the marker, the run passes AND says every stanza it placed has a
     second reader's floor under it -- the sentence that named this stanza as the exception before
     the two readers shared the pform lists. *)
  let floored = run ~handed:true ~declares:true in
  (* The negative control. The same command handed nothing this workspace provides is a stanza
     NEITHER reader sees, so the rule does not apply and no marker is asked for. A floor that
     over-claimed here would fail this correct tree. *)
  let invisible = run ~handed:false ~declares:false in
  let unfloored_sentence = "standing on the walk alone" in
  let floored_sentence = "second reader's floor under it" in
  let reported_ok =
    exited 1 reported
    && String.is_substring (snd reported) ~substring:"runs an executable and declares neither"
    && String.is_substring (snd reported) ~substring:"t/dune"
  in
  let floored_ok =
    exited 0 floored
    && String.is_substring (snd floored) ~substring:floored_sentence
    && not (String.is_substring (snd floored) ~substring:unfloored_sentence)
  in
  let invisible_ok =
    exited 0 invisible
    && (not
          (String.is_substring (snd invisible) ~substring:"runs an executable and declares neither"))
    && not (String.is_substring (snd invisible) ~substring:unfloored_sentence)
  in
  if not reported_ok then report "reported" reported;
  if not floored_ok then report "floored" floored;
  if not invisible_ok then report "invisible" invisible;
  printf
    "\n\
     The relationship is put to a tree of one rule, which runs `python3` on a file that is or is\n\
     not one this workspace builds. Nothing else differs between the three runs.\n\n";
  attribute
    "an external command handed a file this workspace builds is a stanza the rule reaches, \
     reported by name when it declares neither"
    [ reported ];
  Verdict.p
    "an external command handed a file this workspace builds is a stanza the rule reaches, \
     reported by name when it declares neither"
    reported_ok;
  Verdict.p "the same stanza, declaring its backend, passes with the raw-text floor naming it too"
    floored_ok;
  Verdict.p "the same command handed nothing of this workspace is a stanza neither reader sees"
    invisible_ok;
  try remove_tree root with Unix.Unix_error _ -> ()

(* gh-ocannl-783's control, and why it is a third tree.

   Every family in this repository is complete -- that is what the rule is for -- so a control read
   off today's corpus would pass whether the rule decides anything or not, which is the argument
   both controls above make. Put to a tree of its own, what is asserted is the rule: a stanza the
   derivation calls a member is reported when its family alias does not reach it, the same tree with
   the alias listing it passes, and a stanza the derivation calls no member is asked for nothing.

   Both derivations are exercised, because they are independent: the Metal one reads the stanza's
   backend marker, the lifecycle one validates a local declaration, and a control that ran only the
   first would leave the second able to stop finding anything. *)

let family_gate ~elsewhere =
  Printf.sprintf
    {dune|(test
 ; ocannl-backend: none -- the ambient gate of this synthetic tree; it runs on no device.
 (name gate)
 (modules gate)
 (deps ocannl_config (universe))
 (libraries base arrayjit.utils)
 (link_flags -linkall))

(rule
 ; ocannl-backend: none -- the same gate, on the alias the family stanza depends on.
 (alias runtest-gate)
 (deps ocannl_config (universe))
 (action
  %s))

(alias
 (name runtest)
 (deps (alias runtest-gate)))
|dune}
    (if elsewhere then "(chdir nested (run ./gate.exe))" else "(run %{dep:gate.exe})")

(* The three shapes a member stanza takes, because the derivation reads each of them differently and
   the differences are where it went wrong (Codex P2, round 1). A `(test)` carries its marker itself
   and dune generates its alias; an `(executable)` runs nothing, so its marker is REQUIRED to sit on
   the rule that runs it and the alias to list is that rule's; and a `(tests)` is several tests
   behind one stanza, each with an alias the family has to reach. *)
type family_shape =
  | Single_test  (** `(test (name probe) …)` *)
  | Exe_with_runner  (** `(executable (name probe) …)` plus the `(rule)` that runs it *)
  | Runner_elsewhere  (** the same pair, whose rule `(chdir nested …)` runs ANOTHER `probe.exe` *)
  | Plural_tests  (** `(tests (names probe probe2) …)` -- two units behind one stanza *)
  | Inline_library  (** `(library (name probelib) (inline_tests …))`, whose alias dune generates *)
  | Subdir_member  (** the member, and its family alias, inside a `(subdir child …)` group *)
  | Public_name_runner  (** an installed executable, run by its `(public_name …)` *)
  | Public_names_crossed
      (** two installed executables, and a rule running the SECOND one's public name *)
  | Public_name_by_path
      (** an installed executable, and a rule running a FILE that shares its public name *)
  | Subdir_exe_top_runner  (** the executable in a group, the rule that runs it at the top level *)
  | Runtest_only_rule  (** a marked rule whose only alias is the directory-wide `runtest` *)
  | Subdir_ungated  (** the member and its family alias in a group with no gate of its own *)
  | Subdir_unlocked_gate
      (** a group whose actions take the training lock and whose gate does not *)
  | Subdir_alias_collision
      (** a group with a `(test (name probe))` and a hand-written rule on `runtest-probe` *)
  | Gate_elsewhere
      (** the rule on `runtest-gate` runs ANOTHER directory's `gate.exe`, so it is no gate *)
  | Sibling_defaults  (** two stanzas that omit `(modules …)`, each with its own main *)
  | Test_stanza_runner  (** an `(executable)` run by a `(test)` stanza's custom action *)
  | Runner_absolute  (** a rule running an ABSOLUTE path that ends in the local executable's name *)

let family_marker ~metal =
  Printf.sprintf
    " ; ocannl-backend: %s -- a synthetic control fixture, judged on this marker alone.\n"
    (if metal then "metal" else "cc")

let family_member_stanza ~shape ~metal =
  let marker = family_marker ~metal in
  match shape with
  | Single_test | Gate_elsewhere ->
      Printf.sprintf
        "(test\n%s (name probe)\n (modules probe)\n (deps ocannl_config)\n (libraries base))\n"
        marker
  | Plural_tests ->
      Printf.sprintf
        "(tests\n\
         %s (names probe probe2)\n\
        \ (modules probe probe2)\n\
        \ (deps ocannl_config)\n\
        \ (libraries base))\n"
        marker
  | Inline_library ->
      Printf.sprintf
        "(library\n\
         %s (name probelib)\n\
        \ (modules probe)\n\
        \ (inline_tests\n\
        \  (deps ocannl_config))\n\
        \ (libraries base))\n"
        marker
  | Subdir_member | Subdir_ungated | Subdir_unlocked_gate | Subdir_alias_collision ->
      (* Dune lets a `(subdir …)` group carry its own alias stanza, and the recursive `@<family>`
         build from the root reaches it. The family stanza therefore goes INSIDE the group here,
         which is the arrangement the check used to reject -- and the group needs an ambient gate of
         its OWN, since a gate at the top level gates the top level's aliases and nothing else. The
         `Subdir_ungated` variant omits exactly that gate. *)
      let gate =
        match shape with
        | Subdir_ungated -> ""
        | _ ->
            " (test\n\
            \  ; ocannl-backend: none -- this group's ambient gate; it runs on no device.\n\
            \  (name childgate)\n\
            \  (modules childgate)\n\
            \  (deps ocannl_config (universe))\n\
            \  (libraries base arrayjit.utils)\n\
            \  (link_flags -linkall))\n\
            \ (rule\n\
            \  ; ocannl-backend: none -- the same gate, on the alias the group's aliases depend on.\n\
            \  (alias runtest-childgate)\n\
            \  (deps ocannl_config (universe))\n\
            \  (action\n\
            \   (run %{dep:childgate.exe})))\n\
            \ (alias\n\
            \  (name runtest)\n\
            \  (deps (alias runtest-childgate)))\n"
      in
      let gate_dep = match shape with Subdir_ungated -> "" | _ -> "(alias runtest-childgate) " in
      (* The lock the training tests serialize on. Taken by the member and by nothing else in the
         `Subdir_unlocked_gate` variant, which is the arrangement the repository's own rule forbids:
         one unlocked action in a directory of locked ones. *)
      let locks =
        match shape with Subdir_unlocked_gate -> "  (locks /ocannl_training_test)\n" | _ -> ""
      in
      (* The collision: a hand-written rule on the alias dune generates for the group's own `(test)`
         stanza. Building that alias would run both. *)
      let collision =
        match shape with
        | Subdir_alias_collision ->
            " (rule\n\
            \  ; ocannl-backend: none -- a synthetic control fixture, judged on this marker alone.\n\
            \  (alias runtest-probe)\n\
            \  (deps ocannl_config (alias runtest-childgate))\n\
            \  (action\n\
            \   (run %{dep:childgate.exe})))\n"
        | _ -> ""
      in
      Printf.sprintf
        "(subdir\n\
        \ child\n\
         %s (test\n\
         %s  (name probe)\n\
        \  (modules probe)\n\
         %s  (deps ocannl_config)\n\
        \  (libraries base))\n\
         %s (alias\n\
        \  (name %s)\n\
        \  (deps %s(alias runtest-probe))))\n"
        gate
        (String.substr_replace_all marker ~pattern:" ; " ~with_:"  ; ")
        locks collision metal_family.family_alias gate_dep
  | Public_names_crossed ->
      (* Two installed executables behind one stanza, and a rule running the SECOND one's public
         name. Nothing here runs `probe`, so a family listing that rule aggregates `probe2` and
         nothing else. *)
      Printf.sprintf
        "(executables\n\
        \ (names probe probe2)\n\
        \ (public_names pkg.probe pkg.probe2)\n\
        \ (modules probe probe2)\n\
        \ (libraries base))\n\n\
         (rule\n\
         %s (alias probe_run)\n\
        \ (deps ocannl_config (alias runtest-gate))\n\
        \ (action\n\
        \  (run %%{bin:pkg.probe2})))\n"
        marker
  | Test_stanza_runner ->
      (* A `(test)` with a custom action as the runner: dune's focused entry point for it is the
         `runtest-harness` alias it generates. *)
      Printf.sprintf
        "(executable\n\
        \ (name probe)\n\
        \ (modules probe)\n\
        \ (libraries base))\n\n\
         (test\n\
         %s (name harness)\n\
        \ (modules harness)\n\
        \ (deps ocannl_config %%{dep:probe.exe})\n\
        \ (libraries base)\n\
        \ (action\n\
        \  (run ./probe.exe)))\n"
        marker
  | Sibling_defaults ->
      (* Two tests, neither naming its modules: dune gives each its own main and shares the rest, so
         only the one whose main reads the instrumentation is a member. *)
      Printf.sprintf
        "(test\n\
         %s (name probe)\n\
        \ (deps ocannl_config)\n\
        \ (libraries base))\n\n\
         (test\n\
         %s (name probe2)\n\
        \ (deps ocannl_config)\n\
        \ (libraries base))\n"
        marker marker
  | Runner_absolute ->
      (* The same basename, reached by an absolute path: `/probe.exe` is the system's, not ours. *)
      Printf.sprintf
        "(executable\n\
        \ (name probe)\n\
        \ (modules probe)\n\
        \ (libraries base))\n\n\
         (rule\n\
         %s (alias probe_run)\n\
        \ (deps ocannl_config (alias runtest-gate))\n\
        \ (action\n\
        \  (run /probe.exe)))\n"
        marker
  | Public_name_by_path ->
      (* The same public name, run as a path: `(run ./pkg.probe)` names a file in this directory,
         not the installed program, and `classify_command` reports both as the same string. *)
      Printf.sprintf
        "(executable\n\
        \ (name probe)\n\
        \ (public_name pkg.probe)\n\
        \ (modules probe)\n\
        \ (libraries base))\n\n\
         (rule\n\
         %s (alias probe_run)\n\
        \ (deps ocannl_config (alias runtest-gate))\n\
        \ (action\n\
        \  (run ./pkg.probe)))\n"
        marker
  | Public_name_runner ->
      (* An installed executable, whose companion rule runs it by the name it installs under --
         which is what `Scan.executables_run` reports, and not the `.exe` file. *)
      Printf.sprintf
        "(executable\n\
        \ (name probe)\n\
        \ (public_name pkg.probe)\n\
        \ (modules probe)\n\
        \ (libraries base))\n\n\
         (rule\n\
         %s (alias probe_run)\n\
        \ (deps ocannl_config (alias runtest-gate))\n\
        \ (action\n\
        \  (run %%{bin:pkg.probe})))\n"
        marker
  | Subdir_exe_top_runner ->
      (* The executable in a group, the rule that runs it at the top level -- so the family stanza
         that aggregates it belongs at the top level too, where the rule is. *)
      Printf.sprintf
        "(subdir\n\
        \ child\n\
        \ (executable\n\
        \  (name probe)\n\
        \  (modules probe)\n\
        \  (libraries base)))\n\n\
         (rule\n\
         %s (alias probe_run)\n\
        \ (deps ocannl_config (alias runtest-gate) %%{dep:child/probe.exe})\n\
        \ (action\n\
        \  (run ./child/probe.exe)))\n"
        marker
  | Runtest_only_rule ->
      (* A marked rule whose only alias is the directory-wide suite: it has no focused alias for a
         family to list, and a family listing `runtest` would run the directory. *)
      Printf.sprintf
        "(executable\n\
        \ (name probe)\n\
        \ (modules probe)\n\
        \ (libraries base))\n\n\
         (rule\n\
         %s (alias runtest)\n\
        \ (deps ocannl_config %%{dep:probe.exe})\n\
        \ (action\n\
        \  (run ./probe.exe)))\n"
        marker
  | Exe_with_runner | Runner_elsewhere ->
      (* The runner depends on the gate's alias, since its own alias is a build entry point like any
         other -- the same reason the family stanzas below do. *)
      Printf.sprintf
        "(executable\n\
        \ (name probe)\n\
        \ (modules probe)\n\
        \ (libraries base))\n\n\
         (rule\n\
         %s (alias probe_run)\n\
        \ (deps ocannl_config (alias runtest-gate) %%{dep:probe.exe})\n\
        \ (action\n\
        \  %s))\n"
        marker
        (match shape with
        | Runner_elsewhere -> "(chdir nested (run ./probe.exe))"
        | _ -> "(run ./probe.exe)")

(* Which aliases the family stanza lists, when there is one. `Every` is what a correct dune file
   writes; `First_only` lists one alias of a plural stanza, which is both the half-listed error and
   -- when only one of the two mains is a member -- the correct listing. *)
type family_listing = Every | First_only

let family_listed_aliases ~shape ~listing =
  match (shape, listing) with
  | (Subdir_member | Subdir_ungated | Subdir_unlocked_gate | Subdir_alias_collision), _ -> []
  | Runtest_only_rule, _ -> [ "runtest" ]
  | Sibling_defaults, _ -> [ "runtest-probe" ]
  | Test_stanza_runner, _ -> [ "runtest-harness" ]
  | Runner_absolute, _ -> [ "probe_run" ]
  | Gate_elsewhere, _ -> [ "runtest-probe" ]
  | ( ( Exe_with_runner | Runner_elsewhere | Public_name_runner | Public_names_crossed
      | Public_name_by_path | Subdir_exe_top_runner ),
      _ ) ->
      [ "probe_run" ]
  | Single_test, _ -> [ "runtest-probe" ]
  | Inline_library, _ -> [ "runtest-probelib" ]
  | Plural_tests, First_only -> [ "runtest-probe" ]
  | Plural_tests, Every -> [ "runtest-probe"; "runtest-probe2" ]

(* The subject: one member stanza which is, or is not, a member of the family named -- by its
   backend marker for `metal-codegen`, by its validated local declaration for `lifecycle` -- and,
   optionally, the family alias stanza that aggregates it. Everything else is held fixed across the
   runs. *)
let family_subject ~shape ~metal ~lifecycle ~family ~listing =
  let member = family_member_stanza ~shape ~metal in
  let member =
    if lifecycle then
      let name = match shape with Inline_library -> "probelib" | _ -> "probe" in
      let token =
        match shape with
        | Plural_tests | Public_names_crossed -> "(names probe probe2)"
        | _ -> "(name " ^ name ^ ")"
      in
      String.substr_replace_all member ~pattern:token
        ~with_:(token ^ "\n ; ocannl-lifecycle: " ^ name ^ " -- exercises resource cleanup seams")
      |> fun member ->
      String.substr_replace_all member ~pattern:"(libraries base)"
        ~with_:"(libraries base fixture.ir)"
    else member
  in
  Printf.sprintf "%s\n%s%s"
    (family_gate ~elsewhere:(match shape with Gate_elsewhere -> true | _ -> false))
    member
    (match (family, family_listed_aliases ~shape ~listing) with
    | None, _ | _, [] -> ""
    | Some family, aliases ->
        Printf.sprintf "\n(alias\n (name %s)\n (deps\n  (alias runtest-gate)\n%s))\n" family
          (String.concat ~sep:"\n" (List.map aliases ~f:(Printf.sprintf "  (alias %s)"))))

(* Sources do not decide lifecycle membership. A complicated module expression and a prose mention
   are equally irrelevant to the explicit Dune declaration. *)
type family_probe_source = Reads | Mentions_only | Neither

let family_probe = function
  | Reads -> "module I = struct include Ir end\nlet () = ignore (I.Alloc_census.snapshot ())\n"
  | Mentions_only -> "(* Ir.Alloc_census *)\nlet note = \"Ir.Alloc_census\"\nlet () = ignore note\n"
  | Neither -> "let () = ()\n"

let lifecycle_contract_control () =
  let owner =
    "(library (name ir) (public_name fixture.ir) (modules alloc_census resource_fault_injection))"
  in
  let files =
    [
      ("arrayjit/lib/dune", owner); ("helper/dune", "(library (name helper) (libraries fixture.ir))");
    ]
  in
  let marker = "; ocannl-lifecycle: probe -- tests resource cleanup seams\n" in
  let subject ?(libs = "fixture.ir") ?(kind = "test") ?(names = "(name probe)") marker =
    "(" ^ kind ^ "\n" ^ marker ^ names ^ " (libraries " ^ libs ^ "))"
  in
  let problems ?(files = files) content = Lifecycle.contract ~files content |> Lifecycle.issues in
  let cases =
    [
      ( "a local probe declaration is valid with its actual instrumentation owner",
        subject marker,
        false );
      ( "a transitive library path proves the probe can link instrumentation",
        subject ~libs:"helper" marker,
        false );
      ("linking instrumentation alone does not declare lifecycle intent", subject "", false);
      ( "a probe without an instrumentation-capable library is refused",
        subject ~libs:"base" marker,
        true );
      ( "an expansion in a marked probe's libraries is refused",
        subject ~libs:"%{env:LIBS}" marker,
        true );
      ( "a select in a marked probe's libraries is explicitly unsupported",
        subject ~libs:"(select x.ml from (ir -> yes.ml) (-> no.ml))" marker,
        true );
      ( "a marker must name a unit its stanza actually builds",
        subject (String.substr_replace_all marker ~pattern:"probe --" ~with_:"other --"),
        true );
      ( "an empty unit entry is refused",
        subject (String.substr_replace_all marker ~pattern:"probe --" ~with_:"probe, --"),
        true );
      ( "a repeated unit is refused",
        subject (String.substr_replace_all marker ~pattern:"probe --" ~with_:"probe,probe --"),
        true );
      ("a repeated marker on one stanza is refused", subject (marker ^ marker), true);
      ("a marker between stanzas is refused", marker ^ subject "", true);
      ( "a marker inside a subdir wrapper but outside its children is refused",
        "(subdir child\n" ^ marker ^ subject "" ^ ")",
        true );
      ("a marker on a rule is refused", "(rule\n" ^ marker ^ "(action (echo x)))", true);
      ("a marker on a library without inline tests is refused", subject ~kind:"library" marker, true);
      ( "an inline-test library can declare a lifecycle probe",
        "(library\n" ^ marker ^ "(name probe) (inline_tests) (libraries fixture.ir))",
        false );
      ( "a marker inside a string cannot declare a probe",
        subject "(deps \"ocannl-lifecycle: probe -- tests resource seams\")",
        true );
      ("a marker without a reason separator is refused", subject "; ocannl-lifecycle: probe\n", true);
      ( "a marker with a one-word reason is refused",
        subject "; ocannl-lifecycle: probe -- cleanup\n",
        true );
      ( "a marker may select one unit of a plural stanza",
        subject ~kind:"tests" ~names:"(names probe other)" marker,
        false );
      ( "a marker may select both units of a plural stanza",
        subject ~kind:"executables" ~names:"(names probe other)"
          (String.substr_replace_all marker ~pattern:"probe --" ~with_:"probe,other --"),
        false );
    ]
  in
  List.iter cases ~f:(fun (claim, content, rejected) ->
      Verdict.p claim (match problems content with [] -> not rejected | _ :: _ -> rejected));
  let declared =
    Lifecycle.contract ~files (subject ~kind:"tests" ~names:"(names probe other)" marker)
    |> Lifecycle.members
  in
  Verdict.p "one plural-unit declaration yields exactly that unit's membership"
    (match declared with [ (_, _, name) ] -> String.equal name "probe" | _ -> false);
  let unrelated = [ ("elsewhere/dune", owner) ] in
  Verdict.p "a same-named module outside the instrumentation's Dune directory lends no capability"
    (not (List.is_empty (problems ~files:unrelated (subject marker))));
  let removed =
    [
      ("arrayjit/lib/dune", String.substr_replace_all owner ~pattern:"alloc_census" ~with_:"other");
    ]
  in
  Verdict.p "removing instrumentation ownership invalidates a probe declaration"
    (not (List.is_empty (problems ~files:removed (subject marker))));
  let opaque = ("helper/dune", "(library (name opaque) (libraries %{env:LIBS}))") :: files in
  Verdict.p "an opaque dependency path without an established owner is refused"
    (not (List.is_empty (problems ~files:opaque (subject ~libs:"opaque" marker))));
  let cyclic = ("helper/dune", "(library (name cyclic) (libraries cyclic))") :: files in
  Verdict.p "a dependency cycle cannot fabricate instrumentation capability"
    (not (List.is_empty (problems ~files:cyclic (subject ~libs:"cyclic" marker))))

let family_control () =
  let exe =
    let name = Stdlib.Sys.executable_name in
    if Stdlib.Filename.is_relative name then Stdlib.Filename.concat (Stdlib.Sys.getcwd ()) name
    else name
  in
  let root = Stdlib.Filename.temp_dir "evd_family" "" in
  (* Files of one path are merged, not overwritten: a stand-in reader `control_context` adds for an
     `exempt_reads` entry under `arrayjit/lib` (gh-ocannl-1308) brings its own library stanza to the
     same dune file as the instrumentation owner here. *)
  let context =
    ( "arrayjit/lib/dune",
      "(library (name fixture_ir) (public_name fixture.ir) (modules alloc_census \
       resource_fault_injection))\n" )
    :: control_context ()
    |> Map.of_alist_multi (module String)
    |> Map.to_alist
    |> List.map ~f:(fun (file, contents) -> (file, String.concat contents))
  in
  List.iter context ~f:(fun (file, content) ->
      write_file (Stdlib.Filename.concat root file) content);
  write_file (Stdlib.Filename.concat root "t/gate.ml") "let () = ()\n";
  (* The plural shape's second module. Written once and always present: which stanza CLAIMS it is
     what differs between the shapes, and an unclaimed source is not itself a finding here. *)
  write_file (Stdlib.Filename.concat root "t/probe2.ml") "let () = ()\n";
  (* The remaining shapes' own modules. A stanza names its modules, and a module this scan is handed
     no source for is a finding of its own -- so a fixture tree that declares one without providing
     it fails for a reason that has nothing to do with the family relationship. Inert, present
     always, and claimed only by the shape that names them. *)
  write_file (Stdlib.Filename.concat root "t/harness.ml") "let () = ()\n";
  write_file (Stdlib.Filename.concat root "t/child/childgate.ml") "let () = ()\n";
  let paths =
    "t/dune" :: "t/gate.ml" :: "t/probe.ml" :: "t/probe2.ml" :: "t/child/probe.ml" :: "t/harness.ml"
    :: "t/child/childgate.ml" :: "t/ocannl_config" :: List.map context ~f:fst
  in
  let run ?(shape = Single_test) ?(listing = Every) ?probe ?source ?(config = "") ?(extra = [])
      ?(transform = Fn.id) ?exports_root ~metal ~lifecycle ~family () =
    let declares = lifecycle in
    let probe =
      match probe with Some probe -> probe | None -> if lifecycle then Reads else Neither
    in
    write_file
      (Stdlib.Filename.concat root "t/dune")
      (transform (family_subject ~shape ~metal ~lifecycle:declares ~family ~listing));
    (* The same source in both directories, so that a shape putting the member in `(subdir child …)`
       is put the same question as one at the top level. *)
    List.iter [ "t/probe.ml"; "t/child/probe.ml" ] ~f:(fun path ->
        write_file
          (Stdlib.Filename.concat root path)
          (Option.value source ~default:(family_probe probe)));
    write_file (Stdlib.Filename.concat root "t/ocannl_config") config;
    List.iter extra ~f:(fun (path, content) ->
        write_file (Stdlib.Filename.concat root path) content);
    run_checker ?exports_root ~root ~exe (("." :: paths) @ List.map extra ~f:fst)
  in
  let report label (status, text) =
    eprintf "the family control's %s run %s. Its captured output:\n%s\n" label
      (describe_status status) text
  in
  let exited n (status, _) = match status with Unix.WEXITED m -> m = n | _ -> false in
  let unreached = "alias does not reach" in
  let metal = Some metal_family.family_alias and lifecycle = Some lifecycle_family.family_alias in
  let metal_omitted = run ~metal:true ~lifecycle:false ~family:None () in
  let metal_listed = run ~metal:true ~lifecycle:false ~family:metal () in
  let lifecycle_omitted = run ~metal:false ~lifecycle:true ~family:None () in
  let lifecycle_listed = run ~metal:false ~lifecycle:true ~family:lifecycle () in
  let run_logging ?family ?source ?config ?extra ?(transform = Fn.id) () =
    run ~metal:false ~lifecycle:false ~family ?source ?config ?extra ~transform ()
  in
  let logging_action value content =
    String.substr_replace_all content ~pattern:"(name probe)"
      ~with_:("(name probe) (action (run %{test} --ocannl_debug_log_from_routines=" ^ value ^ "))")
  in
  let logging_variant_omitted = run_logging ~transform:(logging_action "true") () in
  let logging_variant_listed =
    run_logging ~family:routine_logging_family.family_alias ~transform:(logging_action "true") ()
  in
  let logging_false_listed =
    run_logging ~family:routine_logging_family.family_alias ~transform:(logging_action "false") ()
  in
  let logging_condition_mismatch =
    run_logging ~family:routine_logging_family.family_alias
      ~transform:(fun content ->
        String.substr_replace_all (logging_action "true" content) ~pattern:"(name routine-logging)"
          ~with_:"(name routine-logging) (enabled_if (= %{env:OCANNL_BACKEND=cc} cuda))")
      ()
  in
  let logging_config_omitted = run_logging ~config:"debug_log_from_routines=1\n" () in
  let logging_fixture_config =
    run_logging
      ~extra:[ ("t/fixtures/ocannl_config", "debug_log_from_routines=true\n") ]
      ~transform:(fun content ->
        String.substr_replace_all content ~pattern:"(deps ocannl_config)"
          ~with_:"(deps ocannl_config fixtures/ocannl_config)")
      ()
  in
  let logging_tool =
    run_logging
      ~transform:(fun content ->
        content
        ^ {|
(rule
 ; ocannl-backend: none -- the fixture links no backend.
 (alias tool-smoke)
 (deps ocannl_config (alias runtest-gate))
 (action (run %{dep:probe.exe} --ocannl_debug_log_from_routines=true)))
|})
      ()
  in
  let logging_source_omitted =
    let variant_dune =
      family_gate ~elsewhere:false
      ^ {|
(rule
 ; ocannl-backend: none -- the fixture links no backend.
 (target probe-variant.actual)
 (deps ocannl_config (alias runtest-gate))
 (action (with-stdout-to %{target} (run %{dep:../probe.exe}))))
(rule (alias runtest-probe-variant) (action (diff probe.expected probe-variant.actual)))
(alias (name runtest) (deps (alias runtest-probe-variant)))
|}
    in
    run_logging ~family:routine_logging_family.family_alias
      ~source:"let () = Utils.settings.debug_log_from_routines <- true\n"
      ~extra:[ ("t/variants/dune", variant_dune); ("t/variants/gate.ml", "let () = ()\n") ]
      ~transform:
        (String.substr_replace_all ~pattern:"(libraries base))"
           ~with_:"(libraries base arrayjit.utils))")
      ()
  in
  let logging_source_unreadable =
    run_logging ~source:"let () = Utils.settings.debug_log_from_routines <-\n" ()
  in
  let logging_missing_repo_exports =
    run ~exports_root:`Absent ~metal:false ~lifecycle:false ~family:None ()
  in
  let logging_helper_omitted =
    run_logging
      ~source:
        "open Ocannl\n\
         module CDSL = Train.CDSL\n\
         let () = CDSL.enable_all_debugs ~debug_logs:true ()\n"
      ()
  in
  let logging_subprocess_flag_omitted =
    run_logging
      ~source:
        "let () = ignore (Fresh_process.run [ \"--child\"; \
         \"--ocannl_debug_log_from_routines=true\" ])\n"
      ()
  in
  let logging_helper_disabled =
    run_logging
      ~source:
        "open Ocannl\n\
         module CDSL = Train.CDSL\n\
         let () =\n\
        \  CDSL.enable_all_debugs ();\n\
        \  CDSL.enable_all_debugs ~debug_logs:false ();\n\
        \  CDSL.enable_all_debugs ?debug_logs:None ();\n\
        \  CDSL.enable_all_debugs ?debug_logs:(Some false) ()\n"
      ()
  in
  let logging_helper_unrelated =
    run_logging
      ~source:
        "open Ocannl\n\
         module CDSL = struct\n\
        \  let enable_all_debugs ?debug_logs:_ () = ()\n\
         end\n\
         let enable_all_debugs ~debug_logs:_ () = ()\n\
         let () =\n\
        \  CDSL.enable_all_debugs ~debug_logs:true ();\n\
        \  enable_all_debugs ~debug_logs:true ()\n"
      ()
  in
  let logging_flag_display_only =
    run_logging
      ~source:
        "let () =\n\
        \  let msg = \"--ocannl_debug_log_from_routines=true\" in\n\
        \  Stdio.printf \"hint: %s\\n\" msg;\n\
        \  ignore (Fresh_process.run ~exe:\"--ocannl_debug_log_from_routines=true\" [ \"--child\" ])\n"
      ()
  in
  let marker_only_omitted = run ~probe:Neither ~metal:false ~lifecycle:true ~family:None () in
  let marker_only_listed = run ~probe:Neither ~metal:false ~lifecycle:true ~family:lifecycle () in
  (* The marker's placement on an `(executable)` is the RULE that runs it, so the derivation has to
     read it there and the alias to list is the rule's. *)
  let runner_omitted = run ~shape:Exe_with_runner ~metal:true ~lifecycle:false ~family:None () in
  let runner_listed = run ~shape:Exe_with_runner ~metal:true ~lifecycle:false ~family:metal () in
  (* A plural stanza is several units: a marker covers both of them, so listing one alias leaves the
     other out of the family -- while the lifecycle declaration names one unit, so listing that one
     alias is COMPLETE. Same stanza, same listing, opposite verdicts: what differs is which
     derivation put it in the family. *)
  let plural_half =
    run ~shape:Plural_tests ~listing:First_only ~metal:true ~lifecycle:false ~family:metal ()
  in
  let plural_whole = run ~shape:Plural_tests ~metal:true ~lifecycle:false ~family:metal () in
  let plural_one_main =
    run ~shape:Plural_tests ~listing:First_only ~metal:false ~lifecycle:true ~family:lifecycle ()
  in
  (* An inline-test library's alias is generated too, so a Metal-marked one reaches its family
     through `runtest-<library-name>`. *)
  let library_omitted = run ~shape:Inline_library ~metal:true ~lifecycle:false ~family:None () in
  let library_listed = run ~shape:Inline_library ~metal:true ~lifecycle:false ~family:metal () in
  (* A `(subdir …)` group carrying its own family alias is correctly wired, and the recursive build
     from the root reaches it. *)
  let subdir_listed = run ~shape:Subdir_member ~metal:true ~lifecycle:false ~family:None () in
  (* And the runner that runs SOMEONE ELSE's executable: listing its alias does not put this
     directory's lifecycle probe in the family, however alike the two basenames are. *)
  let runner_elsewhere =
    run ~shape:Runner_elsewhere ~metal:false ~lifecycle:true ~family:lifecycle ()
  in
  let runner_here = run ~shape:Exe_with_runner ~metal:false ~lifecycle:true ~family:lifecycle () in
  (* An installed executable run by its public name, and one declared in a group whose runner sits
     at the top level: both are correct wirings whose runner link the earlier readings dropped. *)
  let public_runner =
    run ~shape:Public_name_runner ~metal:false ~lifecycle:true ~family:lifecycle ()
  in
  let cross_group_runner =
    run ~shape:Subdir_exe_top_runner ~metal:false ~lifecycle:true ~family:lifecycle ()
  in
  (* And the alias a family must never be given: the directory-wide suite. *)
  let runtest_only = run ~shape:Runtest_only_rule ~metal:true ~lifecycle:false ~family:metal () in
  (* A public name belongs to ITS executable: a rule running the second one's public name runs the
     second one, whatever the first is called. *)
  let crossed_public =
    run ~shape:Public_names_crossed ~metal:false ~lifecycle:true ~family:lifecycle ()
  in
  (* Naming the instrumentation is not reading it: a doc comment, a string literal and a longer
     identifier put the name in the source and put nothing in the family. *)
  let mention_only = run ~probe:Mentions_only ~metal:false ~lifecycle:false ~family:None () in
  (* The group's own ambient gate: an alias defined inside `(subdir child …)` is `child`'s, and a
     gate at the top level does not reach it. *)
  let subdir_ungated = run ~shape:Subdir_ungated ~metal:true ~lifecycle:false ~family:None () in
  (* Nor does a top-level reading see a group's training lock: `is_gate` is false of the `(subdir
     …)` form, so the group's unlocked gate passed unseen. *)
  let subdir_unlocked =
    run ~shape:Subdir_unlocked_gate ~metal:true ~lifecycle:false ~family:None ()
  in
  (* The same group with the member's lock spelled relative: dune makes that a lock of the group's
     own directory, shared with nothing outside it, so it is refused as a misspelling -- and does
     not count as taking the lock, so the gate beside it owes none. *)
  let relative_lock =
    run ~shape:Subdir_unlocked_gate
      ~transform:
        (String.substr_replace_all ~pattern:"(locks /ocannl_training_test)"
           ~with_:"(locks ocannl_training_test)")
      ~metal:true ~lifecycle:false ~family:None ()
  in
  (* Any other lock, under one relative spelling (staging#1593). Written on the top-level gate and
     on the group's gate it is two locks, `t/probe_lock` and `t/child/probe_lock`, and refused; on
     the top-level gate and its rule, one directory, it is one lock; and `../shared_lock` from the
     group and from a sibling group resolves to the one `t/shared_lock` from both. *)
  let lock_on (indent, pattern) lock content =
    String.substr_replace_all content ~pattern ~with_:(pattern ^ indent ^ "(locks " ^ lock ^ ")\n")
  in
  let top_gate = (" ", " (name gate)\n") and top_rule = (" ", " (alias runtest-gate)\n") in
  let child_gate = ("  ", "  (name childgate)\n") in
  let lock_two_directories =
    run ~shape:Subdir_member
      ~transform:(fun content ->
        lock_on top_gate "probe_lock" content |> lock_on child_gate "probe_lock")
      ~metal:true ~lifecycle:false ~family:None ()
  in
  let lock_one_directory =
    run ~shape:Subdir_member
      ~transform:(fun content ->
        lock_on top_gate "probe_lock" content |> lock_on top_rule "probe_lock")
      ~metal:true ~lifecycle:false ~family:None ()
  in
  let lock_pform =
    run ~shape:Subdir_member
      ~transform:(lock_on top_gate "%{env:PROBE_LOCK=probe_lock}")
      ~metal:true ~lifecycle:false ~family:None ()
  in
  let sibling_group =
    "\n\
     (subdir\n\
    \ sibling\n\
    \ (rule\n\
    \  (targets sibling_out)\n\
    \  (locks ../shared_lock)\n\
    \  (action\n\
    \   (with-stdout-to sibling_out (echo sibling)))))\n"
  in
  let lock_one_resolved_path =
    run ~shape:Subdir_member
      ~transform:(fun content -> lock_on child_gate "../shared_lock" content ^ sibling_group)
      ~metal:true ~lifecycle:false ~family:None ()
  in
  (* The same tree with the spelling written at the top level too, where it resolves to
     `shared_lock`: refused, naming the sibling group as well -- so the group the passing run relies
     on is one the walk reads. *)
  let lock_shared_and_top =
    run ~shape:Subdir_member
      ~transform:(fun content ->
        (lock_on child_gate "../shared_lock" content |> lock_on top_gate "../shared_lock")
        ^ sibling_group)
      ~metal:true ~lifecycle:false ~family:None ()
  in
  (* And a `(test)` stanza as the runner of a lifecycle executable. *)
  let test_stanza_runner =
    run ~shape:Test_stanza_runner ~metal:false ~lifecycle:true ~family:lifecycle ()
  in
  (* Two default-module tests, only one of which is declared a lifecycle probe: listing that one
     alias is complete. *)
  let sibling_defaults =
    run ~shape:Sibling_defaults ~metal:false ~lifecycle:true ~family:lifecycle ()
  in
  (* And an absolute path that ends in the local executable's name. *)
  let runner_absolute =
    run ~shape:Runner_absolute ~metal:false ~lifecycle:true ~family:lifecycle ()
  in
  (* And a rule on the gate's generated alias that runs another directory's binary: not the gate, so
     the collision is not the deliberate one. *)
  let gate_elsewhere = run ~shape:Gate_elsewhere ~metal:true ~lifecycle:false ~family:metal () in
  (* And the alias collision one directory down: dune generates a `(test)` stanza's alias in the
     directory it applies the stanza to, so a rule in the same group can merge with it. *)
  let subdir_collision =
    run ~shape:Subdir_alias_collision ~metal:true ~lifecycle:false ~family:None ()
  in
  (* A rule running a FILE that shares the executable's public name is not its runner. *)
  let public_by_path =
    run ~shape:Public_name_by_path ~metal:false ~lifecycle:true ~family:lifecycle ()
  in
  (* The negative control: neither derivation calls this stanza a member, so no family alias is
     asked for. A derivation that over-claimed would fail this correct tree. *)
  let no_member = run ~metal:false ~lifecycle:false ~family:None () in
  let recorded_declaration =
    run ~metal:false ~lifecycle:false ~family:None
      ~transform:(fun content ->
        String.substr_replace_all content ~pattern:"(deps ocannl_config)"
          ~with_:"(deps ocannl_config (env_var OCANNL_BUILD_FILES_PREFIX))")
      ()
  in
  let stale_trace =
    run ~metal:false ~lifecycle:false ~family:None
      ~transform:(fun content ->
        content
        ^ "\n\
           (library (name traced) (modules probe) (preprocessor_deps (env_var \
           OCANNL_LOG_LEVEL_PROBE)))\n")
      ()
  in
  (* The same tree with the stand-in reader of each `exempt_reads` entry reading nothing. *)
  let readers =
    List.filter context ~f:(fun (path, _) ->
        List.exists exempt_reads ~f:(fun (key, _) -> String.is_prefix key ~prefix:(path ^ ":")))
  in
  List.iter readers ~f:(fun (path, _) ->
      write_file (Stdlib.Filename.concat root path) "let () = ()\n");
  let stale_read = run ~metal:false ~lifecycle:false ~family:None () in
  List.iter readers ~f:(fun (path, content) ->
      write_file (Stdlib.Filename.concat root path) content);
  let omitted_ok family (result : Unix.process_status * string) =
    exited 1 result
    && String.is_substring (snd result) ~substring:unreached
    && String.is_substring (snd result) ~substring:family
    && String.is_substring (snd result) ~substring:"t/dune"
  in
  let listed_ok result =
    exited 0 result && not (String.is_substring (snd result) ~substring:unreached)
  in
  let metal_omitted_ok = omitted_ok metal_family.family_alias metal_omitted in
  let lifecycle_omitted_ok = omitted_ok lifecycle_family.family_alias lifecycle_omitted in
  let logging_omitted result =
    omitted_ok routine_logging_family.family_alias result
    && String.is_substring (snd result) ~substring:"runtest-probe"
  in
  if not (logging_omitted logging_variant_omitted) then
    report "routine logging set by an action" logging_variant_omitted;
  if not (listed_ok logging_variant_listed) then
    report "routine logging action listed" logging_variant_listed;
  if not (logging_omitted logging_config_omitted) then
    report "routine logging set by a config" logging_config_omitted;
  let logging_source_variant_omitted =
    exited 1 logging_source_omitted
    && String.is_substring (snd logging_source_omitted) ~substring:"t/variants/dune"
    && String.is_substring (snd logging_source_omitted)
         ~substring:"routine-logging` alias does not reach"
    && String.is_substring (snd logging_source_omitted) ~substring:"`(alias runtest-probe-variant)`"
  in
  if not logging_source_variant_omitted then
    report "routine logging set by its source" logging_source_omitted;
  let runner_omitted_ok = omitted_ok metal_family.family_alias runner_omitted in
  let plural_half_ok =
    omitted_ok metal_family.family_alias plural_half
    && String.is_substring (snd plural_half) ~substring:"runtest-probe2"
  in
  let metal_listed_ok = listed_ok metal_listed in
  let lifecycle_listed_ok = listed_ok lifecycle_listed in
  let runner_listed_ok = listed_ok runner_listed in
  let plural_whole_ok = listed_ok plural_whole in
  let plural_one_main_ok = listed_ok plural_one_main in
  let library_omitted_ok = omitted_ok metal_family.family_alias library_omitted in
  let library_listed_ok = listed_ok library_listed in
  let subdir_listed_ok = listed_ok subdir_listed in
  let runner_elsewhere_ok = omitted_ok lifecycle_family.family_alias runner_elsewhere in
  let runner_here_ok = listed_ok runner_here in
  let public_runner_ok = listed_ok public_runner in
  let cross_group_runner_ok = listed_ok cross_group_runner in
  let runtest_only_ok = omitted_ok metal_family.family_alias runtest_only in
  let crossed_public_ok = omitted_ok lifecycle_family.family_alias crossed_public in
  let mention_only_ok = listed_ok mention_only in
  let subdir_ungated_ok =
    exited 1 subdir_ungated
    && String.is_substring (snd subdir_ungated) ~substring:"no ambient gate reaches it"
    && String.is_substring (snd subdir_ungated) ~substring:"(subdir child"
  in
  let subdir_unlocked_ok =
    exited 1 subdir_unlocked
    && String.is_substring (snd subdir_unlocked) ~substring:"does not take the lock"
    && String.is_substring (snd subdir_unlocked) ~substring:"(subdir child"
  in
  let relative_lock_ok =
    exited 1 relative_lock
    && String.is_substring (snd relative_lock)
         ~substring:"names the training lock as `ocannl_training_test`"
    && String.is_substring (snd relative_lock) ~substring:"(subdir child"
    && not (String.is_substring (snd relative_lock) ~substring:"does not take the lock")
  in
  let lock_two_directories_ok =
    exited 1 lock_two_directories
    && String.is_substring (snd lock_two_directories)
         ~substring:"the lock `probe_lock` is spelled without a leading `/`"
    && String.is_substring (snd lock_two_directories) ~substring:"(directory `t`)"
    && String.is_substring (snd lock_two_directories) ~substring:"(directory `t/child`)"
    && String.is_substring (snd lock_two_directories) ~substring:"spell it `/probe_lock`"
  in
  let lock_one_directory_ok = listed_ok lock_one_directory in
  let lock_pform_ok =
    exited 1 lock_pform
    && String.is_substring (snd lock_pform)
         ~substring:"names the lock `%{env:PROBE_LOCK=probe_lock}`, built from a pform"
  in
  let lock_one_resolved_path_ok = listed_ok lock_one_resolved_path in
  let lock_shared_and_top_ok =
    exited 1 lock_shared_and_top
    && String.is_substring (snd lock_shared_and_top) ~substring:"(directory `t`)"
    && String.is_substring (snd lock_shared_and_top) ~substring:"(directory `t/child`)"
    && String.is_substring (snd lock_shared_and_top) ~substring:"(directory `t/sibling`)"
    && String.is_substring (snd lock_shared_and_top) ~substring:"`shared_lock`, `t/shared_lock`"
  in
  let public_by_path_ok = omitted_ok lifecycle_family.family_alias public_by_path in
  let test_stanza_runner_ok = listed_ok test_stanza_runner in
  let sibling_defaults_ok = listed_ok sibling_defaults in
  let runner_absolute_ok = omitted_ok lifecycle_family.family_alias runner_absolute in
  let gate_elsewhere_ok =
    exited 1 gate_elsewhere
    && String.is_substring (snd gate_elsewhere) ~substring:"the alias dune generates"
  in
  let subdir_collision_ok =
    exited 1 subdir_collision
    && String.is_substring (snd subdir_collision) ~substring:"the alias dune generates"
    && String.is_substring (snd subdir_collision) ~substring:"(subdir child"
  in
  let no_member_ok = listed_ok no_member in
  if not metal_omitted_ok then report "metal, family stanza omitted" metal_omitted;
  if not metal_listed_ok then report "metal, family stanza listing it" metal_listed;
  if not lifecycle_omitted_ok then report "lifecycle, family stanza omitted" lifecycle_omitted;
  if not lifecycle_listed_ok then report "lifecycle, family stanza listing it" lifecycle_listed;
  if not runner_omitted_ok then report "executable + runner, family stanza omitted" runner_omitted;
  if not runner_listed_ok then report "executable + runner, runner listed" runner_listed;
  if not plural_half_ok then report "plural stanza, one alias listed" plural_half;
  if not plural_whole_ok then report "plural stanza, both aliases listed" plural_whole;
  if not plural_one_main_ok then report "plural stanza, one main is the probe" plural_one_main;
  if not library_omitted_ok then report "inline-test library, family stanza omitted" library_omitted;
  if not library_listed_ok then report "inline-test library, generated alias listed" library_listed;
  if not subdir_listed_ok then report "member and family alias inside a subdir group" subdir_listed;
  if not runner_elsewhere_ok then report "runner running another directory's exe" runner_elsewhere;
  if not runner_here_ok then report "runner running this directory's exe" runner_here;
  if not public_runner_ok then report "runner naming the public name" public_runner;
  if not cross_group_runner_ok then report "subdir executable, top-level runner" cross_group_runner;
  if not runtest_only_ok then report "marked rule whose only alias is runtest" runtest_only;
  if not crossed_public_ok then report "runner naming the other unit's public name" crossed_public;
  if not mention_only_ok then report "the instrumentation named but not read" mention_only;
  if not subdir_ungated_ok then report "family alias in a group with no gate" subdir_ungated;
  if not subdir_unlocked_ok then report "locked group whose gate takes no lock" subdir_unlocked;
  if not relative_lock_ok then report "the training lock spelled relative" relative_lock;
  if not lock_two_directories_ok then
    report "one relative lock name in two directories" lock_two_directories;
  if not lock_one_directory_ok then
    report "one relative lock name in one directory" lock_one_directory;
  if not lock_shared_and_top_ok then
    report "one relative lock name, two siblings and the parent" lock_shared_and_top;
  if not lock_pform_ok then report "a relative lock name built from a pform" lock_pform;
  if not lock_one_resolved_path_ok then
    report "one relative lock name resolving to one path" lock_one_resolved_path;
  if not public_by_path_ok then report "a file sharing the public name" public_by_path;
  if not test_stanza_runner_ok then report "a test stanza as the runner" test_stanza_runner;
  if not sibling_defaults_ok then report "two default-module stanzas" sibling_defaults;
  if not runner_absolute_ok then report "an absolute runner path" runner_absolute;
  if not gate_elsewhere_ok then report "a gate alias running another binary" gate_elsewhere;
  if not subdir_collision_ok then report "an alias collision inside a group" subdir_collision;
  if not no_member_ok then report "neither derivation's member" no_member;
  printf
    "\n\
     The focused-aggregate rule is put to a tree of one member stanza and a family alias that does\n\
     or does not list it. Nothing else differs between the runs of a pair; the member takes each of\n\
     the shapes dune builds a member in -- a test, an executable with its runner, a plural stanza,\n\
     an inline-test library, a `(subdir …)` group -- and the last run is a stanza neither\n\
     derivation calls a member.\n\n";
  Verdict.p
    "a stanza whose backend marker names metal is reported, naming its family, when the \
     metal-codegen alias does not reach it"
    metal_omitted_ok;
  Verdict.p "the same tree with the member listed in the family stanza passes" metal_listed_ok;
  Verdict.p
    "a stanza declaring a lifecycle probe with instrumentation-capable libraries is reported the \
     same way when the lifecycle alias does not reach it"
    lifecycle_omitted_ok;
  Verdict.p "the same tree with that member listed passes too" lifecycle_listed_ok;
  Verdict.p
    "a test action enabling debug_log_from_routines fails when the routine-logging alias does not \
     reach it"
    (logging_omitted logging_variant_omitted);
  Verdict.p "the logging action passes when the routine-logging alias lists it"
    (listed_ok logging_variant_listed);
  let stale_logging = "a false flag does not qualify a listed routine-logging member" in
  attribute stale_logging [ logging_false_listed ];
  Verdict.p stale_logging
    (exited 1 logging_false_listed
    && String.is_substring (snd logging_false_listed)
         ~substring:
           "@routine-logging lists runtest-probe, which has no detected routine logging input");
  let mismatched_condition = "a backend condition cannot narrow a logging test's alias" in
  attribute mismatched_condition [ logging_condition_mismatch ];
  Verdict.p mismatched_condition
    (exited 1 logging_condition_mismatch
    && String.is_substring (snd logging_condition_mismatch)
         ~substring:"@routine-logging lists runtest-probe under a different enabled_if");
  Verdict.p "an unselected fixture config leaves the test outside routine-logging"
    (listed_ok logging_fixture_config);
  Verdict.p "an ungoldened tooling action can enable logging without joining routine-logging"
    (listed_ok logging_tool);
  Verdict.p "an enabling config input makes an unlisted test a missing routine-logging member"
    (logging_omitted logging_config_omitted);
  Verdict.p "an enabling source assignment makes an unlisted test a missing routine-logging member"
    logging_source_variant_omitted;
  if not (logging_omitted logging_helper_omitted) then
    report "resolved CDSL.enable_all_debugs ~debug_logs:true" logging_helper_omitted;
  if not (logging_omitted logging_subprocess_flag_omitted) then
    report "complete true flag passed to subprocess" logging_subprocess_flag_omitted;
  if not (listed_ok logging_helper_disabled) then
    report "disabled enable_all_debugs helper" logging_helper_disabled;
  if not (listed_ok logging_helper_unrelated) then
    report "unrelated same-named enable_all_debugs helper" logging_helper_unrelated;
  if not (listed_ok logging_flag_display_only) then
    report "flag literal used only as display text" logging_flag_display_only;
  Verdict.p
    "a resolved CDSL.enable_all_debugs ~debug_logs:true call makes an unlisted test a missing \
     routine-logging member"
    (logging_omitted logging_helper_omitted);
  Verdict.p
    "a complete true routine-logging flag passed as a subprocess argument makes an unlisted test a \
     missing routine-logging member"
    (logging_omitted logging_subprocess_flag_omitted);
  Verdict.p "a disabled enable_all_debugs helper leaves an unlisted test outside routine-logging"
    (listed_ok logging_helper_disabled);
  Verdict.p
    "an unrelated same-named enable_all_debugs helper leaves an unlisted test outside \
     routine-logging"
    (listed_ok logging_helper_unrelated);
  Verdict.p
    "a routine-logging flag literal used only as display text leaves the test outside \
     routine-logging"
    (listed_ok logging_flag_display_only);
  let indirect_enabling_cases =
    [
      ( "qualified Ocannl.Train.CDSL.enable_all_debugs ~debug_logs:true",
        "let () = Ocannl.Train.CDSL.enable_all_debugs ~debug_logs:true ()\n" );
      ( "opened chain Ocannl/Train/CDSL",
        "open Ocannl\nopen Train\nopen CDSL\nlet () = enable_all_debugs ~debug_logs:true ()\n" );
      ( "module include wrapper of CDSL",
        "module W = struct include Ocannl.Train.CDSL end\n\
         let () = W.enable_all_debugs ~debug_logs:true ()\n" );
      ( "value alias of enable_all_debugs",
        "open Ocannl\n\
         let enable = Train.CDSL.enable_all_debugs\n\
         let () = enable ~debug_logs:true ()\n" );
      ( "optional Some true debug_logs argument",
        "open Ocannl\nlet () = Train.CDSL.enable_all_debugs ?debug_logs:(Some true) ()\n" );
      ( "pipe application of enable_all_debugs",
        "open Ocannl\n\
         module CDSL = Train.CDSL\n\
         let () = () |> CDSL.enable_all_debugs ~debug_logs:true\n" );
      ( "Unix.create_process array literal flag",
        "let exe = \"probe\"\n\
         let () = ignore (Unix.create_process exe [| exe; \"--ocannl_debug_log_from_routines=1\" \
         |] Unix.stdin Unix.stdout Unix.stderr)\n" );
      ( "Unix.create_process_env via Array.of_list and local let args",
        "let exe = \"probe\"\n\
         let env = [||]\n\
         let args = [ \"--child\"; \"--debug-log-from-routines=true\" ]\n\
         let () = ignore (Unix.create_process_env exe (Array.of_list (exe :: args)) env Unix.stdin \
         Unix.stdout Unix.stderr)\n" );
      ( "local subprocess wrapper forwarding argv parameter",
        "let run_child ?env args = Fresh_process.run ?env (\"--child\" :: args)\n\
         let () = ignore (run_child [ \"--ocannl_debug_log_from_routines=true\" ])\n" );
      ( "destructuring list wrapper with flag in args tail",
        "let launch = function exe :: args -> Fresh_process.run ~exe args | [] -> invalid_arg \
         \"argv\"\n\
         let () = ignore (launch [ \"probe\"; \"--ocannl_debug_log_from_routines=true\" ])\n" );
      ( "match-destructuring wrapper with flag in args tail",
        "let launch argv = match argv with exe :: args -> Fresh_process.run ~exe args | [] -> \
         invalid_arg \"argv\"\n\
         let () = ignore (launch [ \"probe\"; \"--ocannl_debug_log_from_routines=true\" ])\n" );
      ( "destructuring wrapper with locally bound list carrying flag in args tail",
        "let launch = function exe :: args -> Fresh_process.run ~exe args | [] -> invalid_arg \
         \"argv\"\n\
         let argv = [ \"probe\"; \"--ocannl_debug_log_from_routines=true\" ]\n\
         let () = ignore (launch argv)\n" );
      ( "destructuring wrapper with List.rev moving flag into args tail",
        "let launch = function hint :: args -> Printf.eprintf \"%s\" hint; Fresh_process.run args \
         | [] -> invalid_arg \"argv\"\n\
         let () = ignore (launch (List.rev [ \"--ocannl_debug_log_from_routines=true\"; \
         \"--child\" ]))\n" );
      ( "wrapper reversing symbolic argv parameter preserves flag moved to args tail",
        "let launch argv = match List.rev argv with _ :: args -> Fresh_process.run args | [] -> \
         invalid_arg \"argv\"\n\
         let () = ignore (launch [ \"--ocannl_debug_log_from_routines=true\"; \"--child\" ])\n" );
      ( "wrapper double-reversing symbolic argv parameter restores original head/tail order",
        "let launch argv = match List.rev (List.rev argv) with _ :: args -> Fresh_process.run args \
         | [] -> invalid_arg \"argv\"\n\
         let () = ignore (launch [ \"--child\"; \"--ocannl_debug_log_from_routines=true\" ])\n" );
      ( "wrapper double-reversing prefixed symbolic argv preserves flag",
        "let launch argv = match List.rev (List.rev (\"--child\" :: argv)) with _ :: args -> \
         Fresh_process.run args | [] -> invalid_arg \"argv\"\n\
         let () = ignore (launch [ \"--ocannl_debug_log_from_routines=true\" ])\n" );
      ( "forwarding wrapper preserves destructured tail projection when flag is in tail",
        "let launch = function _ :: args -> Fresh_process.run args | [] -> invalid_arg \"argv\"\n\
         let forward args = launch args\n\
         let () = ignore (forward [ \"--child\"; \"--ocannl_debug_log_from_routines=true\" ])\n" );
      ( "forwarding wrapper prepending literal preserves flag passed in first position",
        "let launch = function _ :: args -> Fresh_process.run args | [] -> invalid_arg \"argv\"\n\
         let forward args = launch (\"probe\" :: args)\n\
         let () = ignore (forward [ \"--ocannl_debug_log_from_routines=true\" ])\n" );
      ( "Fresh_process local open does not shadow private implementation name",
        "let dune_action_variables = [ \"--ocannl_debug_log_from_routines=true\" ]\n\
         let () = ignore Fresh_process.(run dune_action_variables)\n" );
      ( "wrapper passing match-unwrapped optional argv into launcher",
        "let launch argv = Fresh_process.run (match argv with Some args -> args | None -> [])\n\
         let () = ignore (launch (Some [ \"--ocannl_debug_log_from_routines=true\" ]))\n" );
      ( "wrapper optional argv default supplies logging flag when omitted",
        "let launch ?(args = [ \"--ocannl_debug_log_from_routines=true\" ]) () = Fresh_process.run \
         args\n\
         let () = ignore (launch ())\n" );
      ( "wrapper optional argv default supplies logging flag on explicit None",
        "let launch ?(args = [ \"--ocannl_debug_log_from_routines=true\" ]) () = Fresh_process.run \
         args\n\
         let () = ignore (launch ?args:None ())\n" );
      ( "wrapper optional argv default referencing earlier parameter",
        "let launch args ?(argv = args) () = Fresh_process.run argv\n\
         let () = ignore (launch [ \"--ocannl_debug_log_from_routines=true\" ] ())\n" );
      ( "wrapper optional argv default referencing earlier parameter across partial application",
        "let launch args ?(argv = args) () = Fresh_process.run argv\n\
         let f = launch ?argv:None\n\
         let () = ignore (f [ \"--ocannl_debug_log_from_routines=true\" ] ())\n" );
      ( "wrapper optional argv supplied via bound None uses logging default",
        "let launch ?(args = [ \"--ocannl_debug_log_from_routines=true\" ]) () = Fresh_process.run \
         args\n\
         let argv = None\n\
         let () = ignore (launch ?args:argv ())\n" );
      ( "nested wrapper optional default captures outer wrapper parameter",
        "let launch args = let inner ?(argv = args) () = Fresh_process.run argv in inner ()\n\
         let () = ignore (launch [ \"--ocannl_debug_log_from_routines=true\" ])\n" );
      ( "wrapper destructuring if-branch with different prefix lengths preserves flag in shifted \
         tail",
        "let launch cond argv = match (if cond then \"--child\" :: argv else argv) with _ :: args \
         -> Fresh_process.run args | [] -> invalid_arg \"argv\"\n\
         let () = ignore (launch true [ \"--ocannl_debug_log_from_routines=true\" ])\n" );
      ( "Base.List.filter_opt preserves flag option into subprocess argv",
        "open Base\n\
         let () = ignore (Fresh_process.run (List.filter_opt [ Some \
         \"--ocannl_debug_log_from_routines=true\" ]))\n" );
      ( "pipe to partial Fresh_process.run ~env",
        "let env = [||]\n\
         let () = ignore ([ \"--ocannl_debug_log_from_routines=true\" ] |> Fresh_process.run ~env)\n"
      );
      ( "partial Unix.create_process invoked later with file descriptors",
        "let spawn = Unix.create_process \"probe\" [| \"probe\"; \
         \"--ocannl_debug_log_from_routines=true\" |]\n\
         let () = ignore (spawn Unix.stdin Unix.stdout Unix.stderr)\n" );
      ( "wrapper returning partial Unix.create_process credited when completed",
        "let start argv = Unix.create_process \"probe\" argv\n\
         let spawn = start [| \"probe\"; \"--ocannl_debug_log_from_routines=true\" |]\n\
         let pid = spawn Unix.stdin Unix.stdout Unix.stderr\n\
         let () = ignore pid\n" );
      ( "destructuring wrapper merging nonempty closed list with empty list credits tail flag",
        "let launch = function hint :: args -> Printf.eprintf \"%s\" hint; Fresh_process.run args \
         | [] -> Fresh_process.run []\n\
         let cond = true\n\
         let () = ignore (launch (if cond then [ \"hint\"; \
         \"--ocannl_debug_log_from_routines=true\" ] else []))\n" );
      ( "open Stdlib preserves unexported launcher alias",
        "let run_child = Fresh_process.run\n\
         open Stdlib\n\
         let () = ignore (run_child [ \"--ocannl_debug_log_from_routines=true\" ])\n" );
      ( "partial enable_all_debugs ~debug_logs:true invoked later with unit",
        "open Ocannl\n\
         let enable = Train.CDSL.enable_all_debugs ~debug_logs:true\n\
         let () = enable ()\n" );
      ( "type-annotated argv flag literal",
        "let () = ignore (Fresh_process.run [ (\"--ocannl_debug_log_from_routines=true\" : string) \
         ])\n" );
      ( "partially applied List.cons prefix passing flag in tail",
        "let prepend = List.cons \"--child\"\n\
         let () = ignore (Fresh_process.run (prepend [ \"--ocannl_debug_log_from_routines=true\" ]))\n"
      );
      ( "partially applied List.cons capturing flag literal",
        "let prepend = List.cons \"--ocannl_debug_log_from_routines=true\"\n\
         let () = ignore (Fresh_process.run (prepend [ \"--child\" ]))\n" );
      ( "try body returning argv flag literal",
        "let () = ignore (Fresh_process.run (try [ \"--ocannl_debug_log_from_routines=true\" ] \
         with _ -> []))\n" );
    ]
  in
  let indirect_non_enabling_cases =
    [
      ( "uncalled partial enable_all_debugs ~debug_logs:true",
        "open Ocannl\nlet _unused = Train.CDSL.enable_all_debugs ~debug_logs:true\n" );
      ( "uncalled partial Unix.create_process waiting for file descriptors",
        "let _unused = Unix.create_process \"probe\" [| \"probe\"; \
         \"--ocannl_debug_log_from_routines=true\" |]\n" );
      ( "wrapper returning partial Unix.create_process not credited when uncalled",
        "let start argv = Unix.create_process \"probe\" argv\n\
         let _spawn = start [| \"probe\"; \"--ocannl_debug_log_from_routines=true\" |]\n" );
      ( "destructuring wrapper merging singleton display list with empty list drops flag",
        "let launch = function hint :: args -> Printf.eprintf \"%s\" hint; Fresh_process.run args \
         | [] -> Fresh_process.run []\n\
         let cond = true\n\
         let () = ignore (launch (if cond then [ \"--ocannl_debug_log_from_routines=true\" ] else \
         []))\n" );
      ( "destructuring list wrapper with flag only in exe head",
        "let launch = function exe :: args -> Fresh_process.run ~exe args | [] -> invalid_arg \
         \"argv\"\n\
         let () = ignore (launch [ \"--ocannl_debug_log_from_routines=true\"; \"--child\" ])\n" );
      ( "match-destructuring wrapper with flag only in exe head",
        "let launch argv = match argv with exe :: args -> Fresh_process.run ~exe args | [] -> \
         invalid_arg \"argv\"\n\
         let () = ignore (launch [ \"--ocannl_debug_log_from_routines=true\"; \"--child\" ])\n" );
      ( "destructuring wrapper with locally bound list carrying flag only in hint head",
        "let launch = function hint :: args -> Printf.eprintf \"%s\" hint; Fresh_process.run args \
         | [] -> invalid_arg \"argv\"\n\
         let argv = [ \"--ocannl_debug_log_from_routines=true\"; \"--child\" ]\n\
         let () = ignore (launch argv)\n" );
      ( "destructuring wrapper with List.rev moving flag into discarded hint head",
        "let launch = function hint :: args -> Printf.eprintf \"%s\" hint; Fresh_process.run args \
         | [] -> invalid_arg \"argv\"\n\
         let () = ignore (launch (List.rev [ \"--child\"; \
         \"--ocannl_debug_log_from_routines=true\" ]))\n" );
      ( "wrapper reversing symbolic argv parameter drops flag moved to discarded head",
        "let launch argv = match List.rev argv with hint :: args -> Printf.eprintf \"%s\" hint; \
         Fresh_process.run args | [] -> invalid_arg \"argv\"\n\
         let () = ignore (launch [ \"--child\"; \"--ocannl_debug_log_from_routines=true\" ])\n" );
      ( "forwarding wrapper preserves destructured tail projection when flag is only in head",
        "let launch = function _ :: args -> Fresh_process.run args | [] -> invalid_arg \"argv\"\n\
         let forward args = launch args\n\
         let () = ignore (forward [ \"--ocannl_debug_log_from_routines=true\"; \"--child\" ])\n" );
      ( "Fresh_process local open shadows outer launcher alias with derived mli export",
        "let prefixed = Fresh_process.run\n\
         let () = ignore Fresh_process.(prefixed \"--ocannl_debug_log_from_routines=true\")\n" );
      ( "wrapper passing match-unwrapped optional argv receives None",
        "let launch argv = Fresh_process.run (match argv with Some args -> args | None -> [])\n\
         let () = ignore (launch None)\n" );
      ( "wrapper passing match-destructured argv tail drops flag in head",
        "let launch argv = Fresh_process.run (match argv with _ :: args -> args | [] -> [])\n\
         let () = ignore (launch [ \"--ocannl_debug_log_from_routines=true\"; \"--child\" ])\n" );
      ( "wrapper optional argv default overridden by non-logging caller args",
        "let launch ?(args = [ \"--ocannl_debug_log_from_routines=true\" ]) () = Fresh_process.run \
         args\n\
         let () = ignore (launch ~args:[ \"--child\" ] ())\n" );
      ( "uncalled partial wrapper with optional logging argv default",
        "let launch ?(other = 0) ?(args = [ \"--ocannl_debug_log_from_routines=true\" ]) () = \
         ignore other; Fresh_process.run args\n\
         let _unused = launch ~other:1\n" );
      ( "wrapper earlier parameter shadows outer flag binding in optional argv default",
        "let args = [ \"--ocannl_debug_log_from_routines=true\" ]\n\
         let launch args ?(argv = args) () = Fresh_process.run argv\n\
         let () = ignore (launch [ \"--child\" ] ())\n" );
      ( "wrapper optional argv default referencing earlier parameter overridden by caller",
        "let launch args ?(argv = args) () = Fresh_process.run argv\n\
         let () = ignore (launch [ \"--ocannl_debug_log_from_routines=true\" ] ~argv:[ \"--child\" \
         ] ())\n" );
      ( "wrapper optional argv supplied via bound Some suppresses logging default",
        "let launch ?(args = [ \"--ocannl_debug_log_from_routines=true\" ]) () = Fresh_process.run \
         args\n\
         let argv = Some [ \"--child\" ]\n\
         let () = ignore (launch ?args:argv ())\n" );
      ( "nested wrapper optional default does not credit non-logging outer argument",
        "let launch args = let inner ?(argv = args) () = Fresh_process.run argv in inner ()\n\
         let () = ignore (launch [ \"--child\" ])\n" );
      ( "wrapper destructuring if-branch with equal prefix lengths still drops flag in head",
        "let launch cond argv = match (if cond then argv else argv) with _ :: args -> \
         Fresh_process.run args | [] -> invalid_arg \"argv\"\n\
         let () = ignore (launch true [ \"--ocannl_debug_log_from_routines=true\"; \"--child\" ])\n"
      );
      ( "Stdlib.List open does not shadow local filter_opt with a Base combinator",
        "let filter_opt _ = []\n\
         let () = ignore (Fresh_process.run Stdlib.List.(rev (filter_opt [ \
         \"--ocannl_debug_log_from_routines=true\" ])))\n" );
      ( "literal signature open shadows outer launcher alias",
        "let print_endline = Fresh_process.run\n\
         module Display : sig val print_endline : string -> unit end = Stdlib\n\
         open Display\n\
         let () = print_endline \"--ocannl_debug_log_from_routines=true\"\n" );
      ( "open Stdlib shadows outer launcher alias named print_endline",
        "let print_endline = Fresh_process.run\n\
         open Stdlib\n\
         let () = print_endline \"--ocannl_debug_log_from_routines=true\"\n" );
      ( "shadowed Ocannl module",
        "module Ocannl = struct module Train = struct module CDSL = struct let enable_all_debugs \
         ?debug_logs:_ () = () end end end\n\
         let () = Ocannl.Train.CDSL.enable_all_debugs ~debug_logs:true ()\n" );
      ( "include CDSL then override enable_all_debugs",
        "module W = struct include Ocannl.Train.CDSL let enable_all_debugs ?debug_logs:_ () = () end\n\
         let () = W.enable_all_debugs ~debug_logs:true ()\n" );
      ( "open CDSL inside nested struct does not leak over outer helper",
        "let enable_all_debugs ?debug_logs:_ () = ()\n\
         module Inner = struct open Ocannl.Train.CDSL let x = 1 end\n\
         let () = enable_all_debugs ~debug_logs:true ()\n" );
      ( "partial enable_all_debugs fixed to debug_logs:false",
        "open Ocannl\n\
         let enable = Train.CDSL.enable_all_debugs ~debug_logs:false\n\
         let () = enable ()\n" );
      ( "flag literal only in branch condition",
        "let s = \"\"\n\
         let () = ignore (Fresh_process.run (if String.equal s \
         \"--ocannl_debug_log_from_routines=true\" then [ \"--child\" ] else []))\n" );
      ( "flag literal only in discarded sequence LHS",
        "let () = ignore (Fresh_process.run (Printf.eprintf \"%s\" \
         \"--ocannl_debug_log_from_routines=true\"; [ \"--child\" ]))\n" );
      ( "flag literal in Unix.create_process program position not argv",
        "let () = ignore (Unix.create_process \"--ocannl_debug_log_from_routines=true\" [| \
         \"prog\" |] Unix.stdin Unix.stdout Unix.stderr)\n" );
      ( "false flag in subprocess argv",
        "let () = ignore (Fresh_process.run [ \"--ocannl_debug_log_from_routines=false\" ])\n" );
      ( "shadowed Fresh_process module",
        "module Fresh_process = struct let run _ = () end\n\
         let () = Fresh_process.run [ \"--ocannl_debug_log_from_routines=true\" ]\n" );
      ( "shadowed pipe operator",
        "let ( |> ) _ _ = ()\n\
         let () = [ \"--ocannl_debug_log_from_routines=true\" ] |> Fresh_process.run\n" );
      ( "wrapper non-argv parameter passed flag literal",
        "let run_child label args = Printf.eprintf \"%s\" label; Fresh_process.run args\n\
         let () = ignore (run_child \"--ocannl_debug_log_from_routines=true\" [ \"--child\" ])\n" );
    ]
  in
  let control_logging_env = Lazy.force shipped_routine_logging_env in
  Verdict.p_all
    "indirect routine-logging source forms resolve through aliases, opens, wrappers and subprocess \
     argv"
    indirect_enabling_cases ~f:(fun (label, source) ->
      let ok = enables_logging_in_source ~initial_env:control_logging_env source in
      if not ok then eprintf "expected routine-logging input to be recognized: %s\n" label;
      ok);
  Verdict.p_none
    "shadowed helpers, disabled calls, false flags, and non-argv or display flag literals do not \
     trigger routine-logging"
    indirect_non_enabling_cases ~f:(fun (label, source) ->
      let triggered = enables_logging_in_source ~initial_env:control_logging_env source in
      if triggered then eprintf "unexpected routine-logging input recognized: %s\n" label;
      triggered);
  let unreadable_logging = "a source that cannot be checked for routine logging fails the scan" in
  attribute unreadable_logging [ logging_source_unreadable ];
  Verdict.p unreadable_logging
    (exited 1 logging_source_unreadable
    && String.is_substring (snd logging_source_unreadable)
         ~substring:"cannot be checked for routine logging");
  let missing_repo_exports =
    "missing repo module interfaces fail routine-logging export derivation"
  in
  attribute missing_repo_exports [ logging_missing_repo_exports ];
  Verdict.p missing_repo_exports
    (exited 1 logging_missing_repo_exports
    && String.is_substring
         (snd logging_missing_repo_exports)
         ~substring:"routine-logging repo module export tables cannot be derived");
  let messages = ref [] in
  let enabled =
    logging_source_or_refusal "probe.ml"
      ~read:(fun () -> raise Stdlib.Exit)
      ~fail:(fun message -> messages := message :: !messages)
  in
  let reader_raised =
    (not enabled)
    && List.equal String.equal !messages
         [ "routine logging reader raised on probe.ml: " ^ Stdlib.Printexc.to_string Stdlib.Exit ]
  in
  if reader_raised then
    Refusal_manifest.observe_failure ~source:"test/operations/env_var_deps.ml"
      ~format:"routine logging reader raised on %s: %s";
  Verdict.p "a routine logging reader exception reports a scanner defect" reader_raised;
  Verdict.p "a local declaration remains a member without any OCaml module reference"
    (omitted_ok lifecycle_family.family_alias marker_only_omitted);
  Verdict.p "the same declared unit with its family alias listed passes without resolving OCaml"
    (listed_ok marker_only_listed);
  Verdict.p
    "an executable whose RUNNER carries the metal marker is a member too, reported when the family \
     does not reach that rule"
    runner_omitted_ok;
  Verdict.p "the same tree with the runner's own alias listed passes" runner_listed_ok;
  Verdict.p
    "a plural stanza with only one of its two generated aliases listed is reported, naming the one \
     still missing"
    plural_half_ok;
  Verdict.p "the same plural stanza with both listed passes" plural_whole_ok;
  Verdict.p
    "the same one-alias listing is COMPLETE when only that unit is declared a lifecycle probe, so \
     the lifecycle family is not asked for its neighbour"
    plural_one_main_ok;
  Verdict.p
    "an inline-test library carrying the metal marker is a member, reported when the family does \
     not reach the alias dune generates for it"
    library_omitted_ok;
  Verdict.p "the same library listed under its generated alias passes" library_listed_ok;
  Verdict.p
    "a member inside a `(subdir …)` group is aggregated by a family alias in that same group, \
     which the recursive build from the root reaches"
    subdir_listed_ok;
  attribute
    "a runner that runs another directory's executable of the same name does not aggregate this \
     directory's member"
    [ runner_elsewhere ];
  Verdict.p
    "a runner that runs another directory's executable of the same name does not aggregate this \
     directory's member"
    runner_elsewhere_ok;
  Verdict.p "the same runner running this directory's executable does" runner_here_ok;
  Verdict.p
    "a runner naming the executable's `(public_name …)` aggregates it as much as one naming its \
     .exe"
    public_runner_ok;
  Verdict.p
    "an executable declared in a `(subdir …)` group is aggregated by the top-level family stanza \
     when the rule that runs it sits at the top level"
    cross_group_runner_ok;
  Verdict.p
    "a marked rule whose only alias is the directory-wide `runtest` has no focused alias to offer, \
     and a family listing `runtest` does not aggregate it"
    runtest_only_ok;
  attribute ~offer:true
    "a public name belongs to its own executable, so a rule running the second unit's public name \
     does not aggregate the first"
    [ crossed_public ];
  Verdict.p
    "a public name belongs to its own executable, so a rule running the second unit's public name \
     does not aggregate the first"
    crossed_public_ok;
  Verdict.p
    "a source that names the instrumentation in a comment, a string and a longer identifier reads \
     none of it, and is no member"
    mention_only_ok;
  Verdict.p
    "a family alias defined inside a `(subdir …)` group needs that group's own ambient gate, and \
     is reported without one"
    subdir_ungated_ok;
  attribute
    "a `(subdir …)` group whose actions take the training lock and whose gate does not is reported \
     there too"
    [ subdir_unlocked ];
  Verdict.p
    "a `(subdir …)` group whose actions take the training lock and whose gate does not is reported \
     there too"
    subdir_unlocked_ok;
  attribute
    "the training lock spelled without its leading `/` is a per-directory lock, and is refused"
    [ relative_lock ];
  Verdict.p
    "the training lock spelled without its leading `/` is a per-directory lock, and is refused"
    relative_lock_ok;

  attribute
    "one relative lock name written in two directories is two locks, and is refused naming both"
    [ lock_two_directories ];
  Verdict.p
    "one relative lock name written in two directories is two locks, and is refused naming both"
    lock_two_directories_ok;
  Verdict.p "the same relative lock name written twice in one directory is one lock, and passes"
    lock_one_directory_ok;
  Verdict.p
    "one relative lock name that two sibling directories resolve to the same path is one lock, and \
     passes"
    lock_one_resolved_path_ok;
  attribute ~offer:true
    "the same `../` spelling written in the parent as well resolves to a second lock there, and is \
     refused naming the parent and both siblings"
    [ lock_shared_and_top ];
  Verdict.p
    "the same `../` spelling written in the parent as well resolves to a second lock there, and is \
     refused naming the parent and both siblings"
    lock_shared_and_top_ok;
  attribute "a lock name built from a pform cannot be compared across directories, and is refused"
    [ lock_pform ];
  Verdict.p "a lock name built from a pform cannot be compared across directories, and is refused"
    lock_pform_ok;
  Verdict.p
    "a rule running a file that shares the executable's public name is not its runner, however \
     alike the two strings are"
    public_by_path_ok;

  Verdict.p
    "an executable run by a `(test)` stanza's custom action is aggregated through the \
     `runtest-<name>` dune generates for that test"
    test_stanza_runner_ok;
  Verdict.p
    "two stanzas that omit `(modules …)` get a main each, so only the declared unit is a lifecycle \
     member"
    sibling_defaults_ok;
  Verdict.p "an absolute path ending in the local executable's name is not the local executable"
    runner_absolute_ok;
  attribute
    "a rule on a `(test)`'s generated alias that runs ANOTHER directory's binary is not the \
     deliberate gate collision, and is reported"
    [ gate_elsewhere ];
  Verdict.p
    "a rule on a `(test)`'s generated alias that runs ANOTHER directory's binary is not the \
     deliberate gate collision, and is reported"
    gate_elsewhere_ok;
  attribute
    "a rule reusing the alias dune generates for a `(test)` in the same `(subdir …)` group is \
     reported there too"
    [ subdir_collision ];
  Verdict.p
    "a rule reusing the alias dune generates for a `(test)` in the same `(subdir …)` group is \
     reported there too"
    subdir_collision_ok;
  Verdict.p "a stanza neither derivation calls a member is asked for no family alias" no_member_ok;
  attribute ~offer:true
    "declaring a configuration variable the ambient record already carries is refused"
    [ recorded_declaration ];
  Verdict.p "declaring a configuration variable the ambient record already carries is refused"
    (exited 1 recorded_declaration
    && String.is_substring (snd recorded_declaration) ~substring:recorded_diagnostic);
  attribute "a tracing dependency without a module reading it is refused" [ stale_trace ];
  Verdict.p "a tracing dependency without a module reading it is refused"
    (exited 1 stale_trace
    && String.is_substring (snd stale_trace) ~substring:"declares the tracing gate");
  attribute "an exemption whose read disappears is refused" [ stale_read ];
  Verdict.p "an exemption whose read disappears is refused"
    (exited 1 stale_read
    && (not (List.is_empty readers))
    && String.is_substring (snd stale_read)
         ~substring:"exempted run-time reads no source makes any more");
  try remove_tree root with Unix.Unix_error _ -> ()

(* gh-ocannl-1104's control, a tree of its own: the repository's policy members are all listed, and
   its one opt-out is honoured, so a control read off it would pass whether the rule decides
   anything or not. The tree holds a test naming [Ir.Numerics] through a module alias, one reaching
   it only through a [Test_utils] wrapper (derived from the tree's own
   [test/support/test_utils.ml]), and one that spells [Ir.Numerics] only in a comment and a string;
   what varies is what the family stanza lists and where an opt-out sits. *)
let policy_family_control () =
  let exe =
    let name = Stdlib.Sys.executable_name in
    if Stdlib.Filename.is_relative name then Stdlib.Filename.concat (Stdlib.Sys.getcwd ()) name
    else name
  in
  let root = Stdlib.Filename.temp_dir "evd_policy" "" in
  let context = control_context () in
  let sources =
    [
      ("t/gate.ml", "let () = ()\n");
      ("t/direct.ml", "module N = Ir.Numerics\nlet () = N.set_policy (N.get ())\n");
      ("t/wrapped.ml", "let () = Test_utils.with_policy Fn.id (fun () -> ())\n");
      ("t/mention.ml", "(* Ir.Numerics *)\nlet note = \"Ir.Numerics.get\"\nlet () = ignore note\n");
      ("t/judged.ml", "let () = ignore (Ir.Numerics.get ())\n");
      ( Policy.support_source,
        "let with_policy adjust f =\n\
        \  let saved = Ir.Numerics.get () in\n\
        \  Ir.Numerics.set_policy (adjust saved);\n\
        \  Exn.protect ~f ~finally:(fun () -> Ir.Numerics.set_policy saved)\n" );
    ]
  in
  List.iter (context @ sources) ~f:(fun (file, content) ->
      write_file (Stdlib.Filename.concat root file) content);
  let paths = "t/dune" :: List.map (sources @ context) ~f:fst in
  let opt_out =
    Printf.sprintf " ; %s %s -- its claims follow the default policy\n" Policy.sentinel
  in
  let condition = "(enabled_if (= %{system} linux))" in
  (* [conditional] members carry [condition]; with [~separate], the family lists them in a second
     stanza behind the same condition rather than in the main one. *)
  (* [~judged]: the tree also holds an `(executable)` naming the policy whose only run writes a
     target a golden-diff rule on `runtest-judged` checks -- the shape the derivation has to credit
     through the diff rather than through an alias of the running rule. *)
  let judged_stanzas =
    "\n\
     (executable\n\
    \ (name judged)\n\
    \ (modules judged)\n\
    \ (libraries base))\n\n\
     (rule\n\
    \ ; ocannl-backend: none -- a synthetic control fixture, judged on its sources alone.\n\
    \ (target judged.actual)\n\
    \ (deps ocannl_config)\n\
    \ (action\n\
    \  (with-stdout-to\n\
    \   %{target}\n\
    \   (run %{dep:judged.exe}))))\n\n\
     (rule\n\
    \ (alias runtest-judged)\n\
    \ (deps (alias runtest-gate))\n\
    \ (action\n\
    \  (diff judged.expected judged.actual)))\n\n\
     (alias\n\
    \ (name runtest)\n\
    \ (deps (alias runtest-judged)))\n"
  in
  let run ?(exempt = []) ?(declaration = Policy.declaration) ?(conditional = []) ?(separate = false)
      ?(judged = false) listed =
    let is_conditional name = List.mem conditional name ~equal:String.equal in
    let member name =
      Printf.sprintf
        "(test\n\
        \ ; ocannl-backend: none -- a synthetic control fixture, judged on its sources alone.\n\
         %s (name %s)\n\
         %s (modules %s)\n\
        \ (deps ocannl_config)\n\
        \ (libraries base))\n"
        (if List.mem exempt name ~equal:String.equal then opt_out declaration else "")
        name
        (if is_conditional name then " " ^ condition ^ "\n" else "")
        name
    in
    let entries names =
      String.concat ~sep:"\n" (List.map names ~f:(Printf.sprintf "  (alias runtest-%s)"))
    in
    let behind, main = List.partition_tf listed ~f:(fun name -> separate && is_conditional name) in
    write_file
      (Stdlib.Filename.concat root "t/dune")
      (Printf.sprintf "%s\n%s%s\n(alias\n (name %s)\n (deps\n  (alias runtest-gate)\n%s))\n%s"
         (family_gate ~elsewhere:false)
         (String.concat ~sep:"\n" (List.map [ "direct"; "wrapped"; "mention" ] ~f:member))
         (if judged then judged_stanzas else "")
         Policy.family_alias (entries main)
         (if List.is_empty behind then ""
          else
            Printf.sprintf "\n(alias\n (name %s)\n %s\n (deps\n%s))\n" Policy.family_alias condition
              (entries behind)));
    run_checker ~root ~exe ("." :: paths)
  in
  let exited n (status, _) = match status with Unix.WEXITED m -> m = n | _ -> false in
  let says fragment (_, text) = String.is_substring text ~substring:fragment in
  let unreached = Printf.sprintf "the `%s` alias does not reach it" Policy.family_alias in
  let complete = run [ "direct"; "wrapped" ] in
  let direct_omitted = run [ "wrapped" ] in
  let wrapped_omitted = run [ "direct" ] in
  let stale = run [ "direct"; "wrapped"; "mention" ] in
  let opted_out = run ~exempt:[ "direct" ] [ "wrapped" ] in
  let opted_out_listed = run ~exempt:[ "direct" ] [ "direct"; "wrapped" ] in
  let opt_out_non_member = run ~exempt:[ "mention" ] [ "direct"; "wrapped" ] in
  let mislabelled = run ~exempt:[ "direct" ] ~declaration:"every-mode" [ "wrapped" ] in
  let unconditioned = run ~conditional:[ "direct" ] [ "direct"; "wrapped" ] in
  let conditioned = run ~conditional:[ "direct" ] ~separate:true [ "direct"; "wrapped" ] in
  let judged_omitted = run ~judged:true [ "direct"; "wrapped" ] in
  let judged_listed = run ~judged:true [ "direct"; "wrapped"; "judged" ] in
  printf
    "\n\
     The policy-invariance family (gh-ocannl-1104), put to a tree of three tests -- one naming\n\
     Ir.Numerics through a module alias, one reaching it through a Test_utils wrapper, one spelling\n\
     it only in a comment and a string -- under ten listings, opt-outs and conditions -- and to an\n\
     executable naming it whose only run writes a target a golden diff checks.\n";
  List.iter
    [
      ("complete", complete);
      ("direct omitted", direct_omitted);
      ("wrapped omitted", wrapped_omitted);
      ("stale", stale);
      ("opted out", opted_out);
      ("opted out, listed", opted_out_listed);
      ("opt-out on a non-member", opt_out_non_member);
      ("mislabelled opt-out", mislabelled);
      ("conditional member, main stanza", unconditioned);
      ("conditional member, own stanza", conditioned);
      ("diff-judged executable omitted", judged_omitted);
      ("diff-judged executable listed", judged_listed);
    ]
    ~f:(fun (label, (status, text)) ->
      eprintf "the policy control's %s run %s. Its captured output:\n%s\n" label
        (describe_status status) text);
  Verdict.p "a family stanza listing every test that names the numerics policy is accepted"
    (exited 0 complete);
  Verdict.p
    "a test naming Ir.Numerics through a module alias that the policy family omits is refused"
    (exited 1 direct_omitted && says unreached direct_omitted);
  Verdict.p
    "a test reaching the policy only through a derived Test_utils wrapper that the family omits is \
     refused"
    (exited 1 wrapped_omitted && says unreached wrapped_omitted);
  Verdict.p "a family entry naming a test that names the numerics policy only in prose is refused"
    (exited 1 stale && says "no test there names the numerics policy" stale);
  Verdict.p "an opted-out member the family leaves out is accepted, and its reason is listed"
    (exited 0 opted_out && says "its claims follow the default policy" opted_out);
  Verdict.p "an opted-out member the family still lists is refused"
    (exited 1 opted_out_listed && says "still reaches it" opted_out_listed);
  Verdict.p "an opt-out on a stanza that is no member is refused"
    (exited 1 opt_out_non_member && says "is no member to opt out" opt_out_non_member);
  Verdict.p "an opt-out declaring anything but `exempt` is refused"
    (exited 1 mislabelled && says "is not `exempt`" mislabelled);
  Verdict.p "a conditional member listed by an unconditional family stanza is refused"
    (exited 1 unconditioned && says "is not enabled under the member's own" unconditioned);
  Verdict.p "a conditional member listed behind its own condition is accepted"
    (exited 0 conditioned);
  Verdict.p
    "an executable naming the policy, run only through a target a golden diff checks, that the \
     family omits is refused"
    (exited 1 judged_omitted
    && says "executable judged" judged_omitted
    && says unreached judged_omitted);
  Verdict.p "the same executable listed through its golden diff's alias is accepted"
    (exited 0 judged_listed);
  try remove_tree root with Unix.Unix_error _ -> ()

(* gh-ocannl-1037's control, a tree of its own for the reason the others give: the repository's
   inline-test modules all have their aliases, so a control read off it would pass whether the rule
   decides anything or not. Put to a synthetic library of two tested modules and one untested
   helper, what is asserted is the rule: the complete wiring passes -- without aggregating its
   aliases and without asking anything of the helper -- and each way of breaking it is reported. *)

type inline_alias_variant =
  | Inline_complete  (** a rule per tested module, none aggregated *)
  | Inline_missing  (** the second tested module has no rule *)
  | Inline_crossed  (** the second module's alias runs the FIRST module's tests *)
  | Inline_aggregated  (** the complete wiring, with one alias listed in the `runtest` stanza *)

let inline_alias_rule ~alias ~only =
  Printf.sprintf
    {dune|
(rule
 ; ocannl-backend: none -- a synthetic control fixture, judged on this marker alone.
 (alias runtest-%s)
 (deps ocannl_config (alias runtest-gate))
 (action
  (progn
   (run %%{dep:.probelib.inline-tests/inline-test-runner.exe} inline-test-runner probelib
    -only-test %s.ml -source-tree-root %%{workspace_root} -diff-cmd -)
   (diff? %s.ml %s.ml.corrected))))
|dune}
    alias only alias alias

let inline_alias_subject variant =
  let second =
    match variant with
    | Inline_missing -> ""
    | Inline_crossed -> inline_alias_rule ~alias:"probe2" ~only:"probe"
    | Inline_complete | Inline_aggregated -> inline_alias_rule ~alias:"probe2" ~only:"probe2"
  in
  let aggregated = match variant with Inline_aggregated -> " (alias runtest-probe)" | _ -> "" in
  Printf.sprintf
    {dune|(test
 ; ocannl-backend: none -- the ambient gate of this synthetic tree; it runs on no device.
 (name gate)
 (modules gate)
 (deps ocannl_config (universe))
 (libraries base arrayjit.utils)
 (link_flags -linkall))

(rule
 ; ocannl-backend: none -- the same gate, on the alias the per-module rules depend on.
 (alias runtest-gate)
 (deps ocannl_config (universe))
 (action
  (run %%{dep:gate.exe})))

(alias
 (name runtest)
 (deps (alias runtest-gate)%s))

(library
 ; ocannl-backend: none -- a synthetic control fixture, judged on this marker alone.
 (name probelib)
 (modules probe probe2 helper)
 (inline_tests
  (deps ocannl_config))
 (libraries base))
%s%s|dune}
    aggregated
    (inline_alias_rule ~alias:"probe" ~only:"probe")
    second

let inline_alias_control () =
  let exe =
    let name = Stdlib.Sys.executable_name in
    if Stdlib.Filename.is_relative name then Stdlib.Filename.concat (Stdlib.Sys.getcwd ()) name
    else name
  in
  let root = Stdlib.Filename.temp_dir "evd_inline" "" in
  let context = control_context () in
  List.iter context ~f:(fun (file, content) ->
      write_file (Stdlib.Filename.concat root file) content);
  let tested = "let%expect_test \"probe\" = print_string \"x\"; [%expect {| x |}]\n" in
  write_file (Stdlib.Filename.concat root "t/gate.ml") "let () = ()\n";
  write_file (Stdlib.Filename.concat root "t/probe.ml") tested;
  write_file (Stdlib.Filename.concat root "t/probe2.ml") tested;
  write_file (Stdlib.Filename.concat root "t/helper.ml") "let helper = ()\n";
  let paths =
    "t/dune" :: "t/gate.ml" :: "t/probe.ml" :: "t/probe2.ml" :: "t/helper.ml"
    :: List.map context ~f:fst
  in
  let run variant =
    write_file (Stdlib.Filename.concat root "t/dune") (inline_alias_subject variant);
    run_checker ~root ~exe ("." :: paths)
  in
  let report label (status, text) =
    eprintf "the inline-alias control's %s run %s. Its captured output:\n%s\n" label
      (describe_status status) text
  in
  let exited n (status, _) = match status with Unix.WEXITED m -> m = n | _ -> false in
  let says substring (_, text) = String.is_substring text ~substring in
  let complete = run Inline_complete in
  let missing = run Inline_missing in
  let crossed = run Inline_crossed in
  let aggregated = run Inline_aggregated in
  let complete_ok =
    exited 0 complete && (not (says "helper" complete)) && not (says "does not aggregate" complete)
  in
  let missing_ok = exited 1 missing && says "`probe2.ml` holds inline tests" missing in
  let crossed_ok = exited 1 crossed && says "a per-module entry point restricts" crossed in
  let aggregated_ok = exited 1 aggregated && says "puts `runtest-probe` on `runtest`" aggregated in
  if not complete_ok then report "complete" complete;
  if not missing_ok then report "missing" missing;
  if not crossed_ok then report "crossed" crossed;
  if not aggregated_ok then report "aggregated" aggregated;
  printf
    "The per-module inline-test aliases (gh-ocannl-1037) are put to a synthetic library of two\n\
     tested modules and an untested helper, once wired completely and once broken each way.\n\n";
  Verdict.p
    "a rule per tested module passes unaggregated, and the untested helper is asked for nothing"
    complete_ok;
  attribute "a tested module with no per-module rule is reported, and the checker exits 1"
    [ missing ];
  Verdict.p "a tested module with no per-module rule is reported, and the checker exits 1"
    missing_ok;
  attribute "a rule whose alias names one module and whose run tests another is reported"
    [ crossed ];
  Verdict.p "a rule whose alias names one module and whose run tests another is reported" crossed_ok;
  attribute "a per-module alias listed in the `runtest` aggregate is reported as a double run"
    [ aggregated ];
  Verdict.p "a per-module alias listed in the `runtest` aggregate is reported as a double run"
    aggregated_ok;
  try remove_tree root with Unix.Unix_error _ -> ()

(* Repo-wide inventory diagnostics cover source_tree as well as recursive globs. *)
let repository_inventory_control () =
  let exe =
    let name = Stdlib.Sys.executable_name in
    if Stdlib.Filename.is_relative name then Stdlib.Filename.concat (Stdlib.Sys.getcwd ()) name
    else name
  in
  let root = Stdlib.Filename.temp_dir "evd_inventory" "" in
  let context = control_context () in
  List.iter context ~f:(fun (file, content) ->
      write_file (Stdlib.Filename.concat root file) content);
  write_file (Stdlib.Filename.concat root "t/gate.ml") "let () = ()\n";
  let paths = "t/dune" :: "t/gate.ml" :: List.map context ~f:fst in
  let run ~target ~action =
    write_file
      (Stdlib.Filename.concat root "t/dune")
      (family_gate ~elsewhere:false
     ^ "\n(rule (alias audit) (deps (alias runtest-gate) (source_tree ../..)) " ^ target
     ^ " (action " ^ action ^ "))\n");
    run_checker ~root ~exe ("." :: paths)
  in
  let refused (status, text) diagnostic =
    let passed =
      (match status with Unix.WEXITED 1 -> true | _ -> false)
      && String.is_substring text ~substring:diagnostic
    in
    if not passed then
      eprintf "inventory control %s: %s\n%s\n" diagnostic (describe_status status) text;
    passed
  in
  let targetless = run ~target:"" ~action:"(echo checked)" in
  let undiffed = run ~target:"(target inventory.actual)" ~action:"(echo checked)" in
  (* gh-ocannl-1233: the scanner a repository-wide rule runs, related to the source the check was
     handed -- a relationship asked of whatever tree is in front of the check, so these three need
     no census of the repository: the rule above runs nothing nameable, a script is no executable a
     source answers for, and an executable whose source was not handed over is one whose refusals
     nothing can read. *)
  let script = run ~target:"" ~action:"(run ./scan.sh)" in
  let unhanded = run ~target:"" ~action:"(run %{dep:scan.exe})" in
  printf "\nSynthetic controls: escaping source_tree rules must join the scans aggregate.\n";
  attribute "an unaggregated targetless source_tree scan reports that it inventories the repository"
    [ targetless ];
  Verdict.p "an unaggregated targetless source_tree scan reports that it inventories the repository"
    (refused targetless "has a rule that inventories the repository");
  attribute "an undiffed source_tree output reports that it inventories the repository" [ undiffed ];
  Verdict.p "an undiffed source_tree output reports that it inventories the repository"
    (refused undiffed "inventories the repository to produce");
  attribute "a repository-wide scan rule running nothing this check can name is refused"
    [ targetless ];
  Verdict.p "a repository-wide scan rule running nothing this check can name is refused"
    (refused targetless "this check cannot name the scanner executable it runs");
  attribute "a repository-wide scan rule running a script rather than an executable is refused"
    [ script ];
  Verdict.p "a repository-wide scan rule running a script rather than an executable is refused"
    (refused script "which is not an executable name this check can relate to a scanner source");
  attribute
    "a repository-wide scan rule running an executable whose source the check was not handed is \
     refused"
    [ unhanded ];
  Verdict.p
    "a repository-wide scan rule running an executable whose source the check was not handed is \
     refused"
    (refused unhanded "and this check was handed no `t/scan.ml` source");
  try remove_tree root with Unix.Unix_error _ -> ()

let gateless_scope_control () =
  let exe =
    let name = Stdlib.Sys.executable_name in
    if Stdlib.Filename.is_relative name then Stdlib.Filename.concat (Stdlib.Sys.getcwd ()) name
    else name
  in
  let root = Stdlib.Filename.temp_dir "evd_gateless" "" in
  let context = control_context () in
  List.iter context ~f:(fun (file, content) ->
      write_file (Stdlib.Filename.concat root file) content);
  let file = "benchmarks/runners/ocannl/dune" in
  let existing = In_channel.read_all (Stdlib.Filename.concat root file) in
  write_file
    (Stdlib.Filename.concat root file)
    (existing ^ "(executable (name reader) (modules reader) (libraries arrayjit.utils))\n"
   ^ "(rule\n ; ocannl-backend: none -- only reads configuration, with no backend.\n"
   ^ " (alias unrelated-reader) (deps ocannl_config) (action (run %{dep:reader.exe})))\n");
  let source = "benchmarks/runners/ocannl/reader.ml" in
  write_file (Stdlib.Filename.concat root source) "let () = ignore (Utils.unread_env_vars ())\n";
  let canary_source = "benchmarks/runners/ocannl/metal_queue_probe.ml" in
  write_file (Stdlib.Filename.concat root canary_source) "let () = ()\n";
  let status, text =
    run_checker ~root ~exe ("." :: source :: canary_source :: List.map context ~f:fst)
  in
  let reported =
    (match status with Unix.WEXITED 1 -> true | _ -> false)
    && String.is_substring text ~substring:"`unrelated-reader` alias and no ambient gate reaches it"
  in
  if not reported then eprintf "gateless scope control %s:\n%s\n" (describe_status status) text;
  printf "\nSynthetic controls: mixed-file gateless exemptions apply only to their named aliases.\n";
  Verdict.p "an unrelated configuration-reading alias cannot inherit the probe's gateless exemption"
    reported;
  let aggregated =
    Scan.stanzas existing
    |> List.filter ~f:(fun stanza ->
        not (List.mem (aliases_of stanza) "metal-codegen" ~equal:String.equal))
    |> List.map ~f:Sexp.to_string_hum |> String.concat ~sep:"\n"
  in
  Verdict.p_all
    "the original canary and local alias aggregation retain their configuration-free exemption"
    [ existing; aggregated ^ "\n(alias (name metal-codegen) (deps (alias bin-smoke)))\n" ]
    ~f:(fun content ->
      write_file (Stdlib.Filename.concat root file) content;
      let status, text =
        run_checker ~root ~exe ("." :: source :: canary_source :: List.map context ~f:fst)
      in
      let passed = match status with Unix.WEXITED 0 -> true | _ -> false in
      if not passed then eprintf "legitimate canary control %s:\n%s\n" (describe_status status) text;
      passed);
  let rejects_canary_drift ~content ~alias =
    write_file (Stdlib.Filename.concat root file) content;
    let status, text =
      run_checker ~root ~exe ("." :: source :: canary_source :: List.map context ~f:fst)
    in
    let rejected =
      (match status with Unix.WEXITED 1 -> true | _ -> false)
      && String.is_substring text ~substring:("`" ^ alias ^ "` alias and no ambient gate reaches it")
    in
    if not rejected then
      eprintf "canary drift control %s %s:\n%s\n" alias (describe_status status) text;
    rejected
  in
  Verdict.p_all
    "a configuration reader attached to either existing canary alias still requires a gate"
    [ "bin-smoke"; "metal-codegen" ] ~f:(fun alias ->
      rejects_canary_drift ~alias
        ~content:
          (existing ^ "(executable (name reader) (modules reader) (libraries arrayjit.utils))\n"
         ^ "(rule\n ; ocannl-backend: none -- only reads configuration.\n" ^ " (alias " ^ alias
         ^ ") (deps ocannl_config) (action (run %{dep:reader.exe})))\n"));
  Verdict.p_all "canary owner linkage or module drift cannot inherit a configuration-free exemption"
    [
      ( configuration_free_canary_linkage,
        "(libraries "
        ^ String.concat ~sep:" " (configuration_free_canary_libraries @ [ "arrayjit.utils" ])
        ^ ")" );
      ("(modules metal_queue_probe)", "(modules metal_queue_probe reader)");
    ]
    ~f:(fun (original, replacement) ->
      rejects_canary_drift ~alias:"bin-smoke"
        ~content:(String.substr_replace_all existing ~pattern:original ~with_:replacement));
  Verdict.p_all
    "unsupported canary launchers or unresolved alias dependencies cannot claim the exemption"
    [
      String.substr_replace_all existing ~pattern:"(run %{exe:metal_queue_probe.exe})"
        ~with_:"(system \"metal_queue_probe.exe\")";
      existing ^ "(alias (name bin-smoke) (deps (alias unknown)))\n";
      existing ^ "(alias (name bin-smoke) (deps (alias_rec elsewhere)))\n";
      existing
      ^ "(executable (name metal_queue_probe) (modules reader) (libraries arrayjit.utils))\n";
    ]
    ~f:(fun content -> rejects_canary_drift ~alias:"bin-smoke" ~content);
  Verdict.p_all "each missing scoped exemption is stale even while its sibling alias remains"
    [ "bin-smoke"; "metal-codegen" ] ~f:(fun missing ->
      let remaining =
        Scan.stanzas existing
        |> List.filter ~f:(fun stanza ->
            not (List.mem (aliases_of stanza) missing ~equal:String.equal))
        |> List.map ~f:Sexp.to_string_hum |> String.concat ~sep:"\n"
      in
      write_file (Stdlib.Filename.concat root file) remaining;
      let ((status, text) as result) =
        run_checker ~root ~exe ("." :: source :: canary_source :: List.map context ~f:fst)
      in
      attribute "each missing scoped exemption is stale even while its sibling alias remains"
        [ result ];
      let stale =
        (match status with Unix.WEXITED 1 -> true | _ -> false)
        && String.is_substring text ~substring:"directories exempted from the ambient gate"
        && String.is_substring text ~substring:(file ^ " @" ^ missing)
      in
      if not stale then
        eprintf "stale alias control %s %s:\n%s\n" missing (describe_status status) text;
      stale);
  try remove_tree root with Unix.Unix_error _ -> ()

(* The ambient classifier's nearest legitimate universe users beside a renamed gate. The executable
   identities are deliberately alike; only linkage and the actual runner distinguish them, and all
   three consumers of gate identity use this predicate. *)
let ambient_gate_control () =
  let stanza text = List.hd_exn (Scan.stanzas text) in
  let gate =
    stanza
      "(test (name renamed) (modules renamed) (libraries arrayjit.utils) (link_flags -linkall) \
       (deps (universe)))"
  in
  let census = stanza "(test (name census) (libraries ocannl) (deps (universe)))" in
  let free = stanza "(test (name free) (libraries unix) (deps (universe)))" in
  let runner command =
    stanza ("(rule (alias runtest-renamed) (deps (universe)) (action " ^ command ^ "))")
  in
  let real = runner "(run %{dep:renamed.exe})" in
  let other = runner "(chdir elsewhere (run ./renamed.exe))" in
  let unrelated = runner "(run %{dep:free.exe})" in
  let no_run = runner "(progn)" in
  let cached = stanza "(rule (alias cached) (action (run %{dep:renamed.exe})))" in
  let stanzas = [ gate; census; free; real; other; unrelated; no_run; cached ] in
  printf "\nSynthetic controls: ambient gates derive identity from the program actually run.\n";
  Verdict.p "a renamed direct-utils universe test and its resolved runner are gates"
    (is_gate ~stanzas gate && is_gate ~stanzas real);
  Verdict.p_none "a universe-dependent compiler census and backend-free test are not ambient gates"
    [ census; free ] ~f:(is_gate ~stanzas);
  Verdict.p_none "a runner of another directory's same-named binary is not an ambient gate"
    [ other ] ~f:(is_gate ~stanzas);
  Verdict.p_none "a universe rule running an unrelated binary or no program is not an ambient gate"
    [ unrelated; no_run ] ~f:(is_gate ~stanzas);
  Verdict.p_none "a cached runner of the real gate cannot provide an ambient gate" [ cached ]
    ~f:(is_gate ~stanzas);
  Verdict.p "only the actual gate's test name receives the generated-alias collision exemption"
    (Set.equal (gate_generated_names stanzas) (Set.singleton (module String) "renamed"));
  let external_gate =
    stanza
      "(executable (name renamed) (public_name pkg.gate) (libraries arrayjit.utils) (link_flags \
       -linkall))"
  in
  let borrowed = runner "(run %{dep:../other/renamed.exe})" in
  let public = runner "(run %{bin:pkg.gate})" in
  let self =
    stanza
      "(test (name renamed) (libraries arrayjit.utils) (link_flags -linkall) (deps (universe)) \
       (action (run %{test})))"
  in
  Verdict.p
    "a gate borrowed from another dune file, its public name and an explicit self-run resolve"
    (is_gate ~subdir:"t" ~programs:[ ("other", external_gate) ] ~stanzas:[ borrowed ] borrowed
    && is_gate ~subdir:"t" ~programs:[ ("other", external_gate) ] ~stanzas:[ public ] public
    && is_gate ~stanzas:[ self ] self);
  let ordinary = stanza "(test (name ordinary) (libraries arrayjit.utils) (deps (universe)))" in
  let removed =
    stanza
      "(test (name removed) (libraries arrayjit.utils) (link_flags (-linkall \\ -linkall)) (deps \
       (universe)))"
  in
  let restored =
    stanza
      "(test (name restored) (libraries arrayjit.utils) (link_flags (-linkall \\ -linkall) \
       -linkall) (deps (universe)))"
  in
  Verdict.p_none "an ordinary direct-utils test and a subtracted linkall flag do not declare a gate"
    [ ordinary; removed ]
    ~f:(is_gate ~stanzas:[ ordinary; removed ]);
  Verdict.p "a linkall flag restored outside a subtraction is an effective gate declaration"
    (is_gate ~stanzas:[ restored ] restored);
  let preprocessing_only =
    List.map [ "(test (name cached))"; "(tests (names cached))" ] ~f:(fun head ->
        let fields = String.drop_suffix head 1 in
        stanza
          (fields
         ^ " (libraries arrayjit.utils) (link_flags -linkall) (preprocessor_deps (universe)))"))
  in
  Verdict.p_none "preprocessing-only universe dependencies leave force-linked tests cached"
    preprocessing_only
    ~f:(is_gate ~stanzas:preprocessing_only);
  let refuses flags =
    try
      ignore
        (force_links_reader (stanza ("(executable (name unresolved) (link_flags " ^ flags ^ "))")));
      false
    with Invalid_argument message ->
      String.is_substring message ~substring:"ambient gate link_flags cannot be resolved statically"
  in
  Verdict.p_all
    "unresolved flag includes, expansions and subtracted standard sets are refused clearly"
    [ "(:include flags.sexp)"; "%{read:flags.sexp}"; "-linkall \\ :standard" ]
    ~f:refuses;
  let reach = gated_aliases [ census; free; unrelated; no_run ] in
  Verdict.p "universe users alone leave their alias entry points ungated" (Set.is_empty reach);
  (* gh-ocannl-1378: a golden pair carries its gate on the rule making the output, where `dune
     rules` shows it; the alias diffing that output is gated through it, and only through it. *)
  let producer ?(gated = true) target =
    stanza
      ("(rule (target " ^ target ^ ")"
      ^ (if gated then " (deps (alias runtest-renamed) ocannl_config)" else " (deps ocannl_config)")
      ^ " (action (with-stdout-to %{target} (run %{dep:free.exe}))))")
  in
  let differ alias actual =
    stanza ("(rule (alias " ^ alias ^ ") (action (diff " ^ alias ^ ".expected " ^ actual ^ ")))")
  in
  let pair_stanzas =
    [
      gate;
      real;
      producer "x.actual";
      producer ~gated:false "y.actual";
      differ "runtest-x" "x.actual";
      differ "runtest-x_dep" "%{dep:x.actual}";
      differ "runtest-y" "y.actual";
      stanza "(rule (alias runtest-x_noinfer) (action (no-infer (diff x.expected x.actual))))";
      stanza
        "(rule (alias runtest-x_noinfer_dep) (action (no-infer (diff x.expected %{dep:x.actual}))))";
      stanza "(rule (alias runtest-x_chdir) (action (chdir sub (diff x.expected x.actual))))";
      stanza "(rule (alias runtest-x_arg) (action (run %{dep:free.exe} x.actual)))";
    ]
  in
  let reach = gated_aliases pair_stanzas in
  Verdict.p_all "a diff reading an output whose rule depends on the gate is gated"
    [ "runtest-x"; "runtest-x_dep"; "runtest-x_noinfer_dep" ]
    ~f:(Set.mem reach);
  Verdict.p_none
    "a diff reading an output whose rule does not depend on the gate, or naming a gated output \
     under no-infer, under chdir or as a plain argument, stays ungated"
    [ "runtest-y"; "runtest-x_noinfer"; "runtest-x_chdir"; "runtest-x_arg" ]
    ~f:(Set.mem reach)

(* gh-ocannl-1207: refusals of the marker grammar and the declaration checks that no control above
   reaches, executed rather than vouched for by a neighbouring control that passes. One dune file
   trips them together -- a marker between stanzas, one naming no backend, one on a stanza that runs
   nothing, two on one stanza, one contradicting an `(env_var OCANNL_BACKEND)`, the marker's text
   outside a comment, a declaration of a variable the ambient record carries, one alias diffing two
   goldens, an undeclared tracing gate, an undeclared by-name read of a reserved tooling variable, a
   test naming a module no source was handed for, the initializer called from a library module, a
   library source naming it that does not parse, a library listing a module that does not parse in
   its own `(modules …)`, and the backend pins of gh-ocannl-1518 -- beside a second dune file
   declaring a gate over a directory the checker was handed no source from, and a third putting its
   descendants' modules into its stanzas with `(include_subdirs …)`. A second run hands the checker
   nothing at all. The claims are gates -- incidental refusals would keep the child at exit 1 on
   their own -- and each refusal's own `FAIL:` line is the evidence `raw_direct_evidence` attributes
   to them. *)
let malformed_tree_subject =
  {dune|; ocannl-backend: none -- between stanzas, about none of them.
(rule
 ; ocannl-backend: bogus -- no backend this grammar knows.
 (target a.actual)
 (deps ocannl_config (env_var OCANNL_DEMO_KEY))
 (action (with-stdout-to %{target} (run ./noop.exe))))

(library
 ; ocannl-backend: none -- a library runs nothing.
 (name noop_lib)
 (modules noop))

(rule
 ; ocannl-backend: none -- the first marker.
 ; ocannl-backend: cc -- a second marker on the same stanza.
 (target b.actual)
 (deps ocannl_config)
 (action (with-stdout-to %{target} (run ./noop.exe))))

(rule
 ; ocannl-backend: none -- contradicting the declaration below.
 (target c.actual)
 (deps ocannl_config (env_var OCANNL_BACKEND))
 (action (with-stdout-to %{target} (run ./noop.exe))))

(rule
 (target d.actual)
 (action (with-stdout-to %{target} (echo "ocannl-backend: none"))))

(rule
 (alias runtest-two)
 (action (progn (diff a.expected a.actual) (diff b.expected b.actual))))

(library (name gated) (modules gated))
(test (name envread) (modules envread))
(test (name ghost) (modules ghost))
; dune's default module set: initlib and broken, which no other stanza claims (the tracing walk
; reads only an explicit `(modules …)`).
(library (name initlib))
; An explicit `(modules …)` naming a module that does not parse: the tracing walk refuses it by name
; and goes on, where it used to raise out of the whole check (gh-ocannl-1500).
(library (name torn) (modules torn))

; gh-ocannl-1518: backends the actions fix, against what the markers name -- a pin the marker
; leaves out, a pin by a name no marker can carry, a pin through a launcher this check does not
; read, and a directory-wide binding.
(rule
 ; ocannl-backend: cc -- names cc around a run the action pins to hip.
 (target e.actual)
 (deps ocannl_config)
 (action (with-stdout-to %{target} (setenv OCANNL_BACKEND hip (run ./noop.exe)))))

(rule
 ; ocannl-backend: cc -- the command line names the backend by a deprecated alias.
 (target f.actual)
 (deps ocannl_config)
 (action (with-stdout-to %{target} (run ./noop.exe --ocannl_backend=sync_cc))))

(rule
 ; ocannl-backend: none -- an env launcher sets a backend this check does not read.
 (target g.actual)
 (deps ocannl_config)
 (action (with-stdout-to %{target} (run env OCANNL_BACKEND=cuda ./noop.exe))))

(env (_ (env-vars (OCANNL_BACKEND cuda))))
|dune}

let malformed_tree_sources =
  [
    ("t/noop.ml", "let () = ()\n");
    ("t/gated.ml", "[%%global_debug_log_level_from_env_var \"OCANNL_LOG_LEVEL_PROBE\"]\n");
    ("t/envread.ml", "let _ = Sys.getenv_opt \"OCANNL_TOOL_PROBE_MASK\"\n");
    ("t/initlib.ml", "let () = Test_utils.Generated.init ~backend_name:\"cc\"\n");
    ("t/broken.ml", "let = Test_utils.Generated.init\n");
    ("t/torn.ml", "let torn =\n");
    ( "far/dune",
      "(library (name far) (modules far) (preprocessor_deps (env_var OCANNL_LOG_LEVEL_PROBE)))\n" );
    ("inc/dune", "(include_subdirs unqualified)\n");
  ]

(* gh-ocannl-1368's control. Every program in the repository answers for the width once this rule
   lands, so a control drawn from the corpus would pass whether the rule decides anything or not;
   put to a tree of its own, one `(test)` starts a search -- or does not -- under each way of
   answering for the width.

   The stand-in `autotune.ml` defines the entry point, the stand-in `train.ml` a framework value
   reaching it through a helper of its own, and a stand-in `Fissioned_chain` at the blessed helpers'
   home states the vector file the way the real one does: a literal in a list its local helper
   writes into the configuration table. It also starts a search of its own, as a support value
   reaching the entry point. The probe's arms differ in how it starts the search, whether and where
   it pins the file, and what its stanza says. *)
let search_wrapper_home = search_wrapper_root ^ "train.ml"

let search_helper_stub ?(envelope_keys = [ (width_key, "32"); (registers_key, "16") ]) ?(extra = "")
    () =
  Printf.sprintf
    "let state settings =\n\
    \  List.iter settings ~f:(fun (key, data) -> Utils.state_config ~key ~data)\n\
     let small_menu_envelope () = state [ %s ]\n\
     let small_menu () = small_menu_envelope ()\n\
     let report () = Printf.printf \"%s=%%d\\n\" 16\n\
     let peek () = Hashtbl.mem Utils.config_file_args %S\n\
     let search () = Autotune.tune ()\n\
     %s"
    (String.concat ~sep:"; "
       (List.map envelope_keys ~f:(fun (key, value) -> Printf.sprintf "(%S, %S)" key value)))
    width_key width_key extra

(* How the probe's stanza answers. *)
let search_subject ?(marker = "") ?(action = "") ?(backend = `Selects) ?(rule_marker = "")
    ?(preamble = "") ?(head = "test") ?(programs = "(name probe)\n (modules probe)") ?(rules = "")
    () =
  Printf.sprintf
    "%s(%s\n\
    \ %s\n\
    \ %s\n\
    \ (deps ocannl_config%s)\n\
    \ (libraries arrayjit.ir)%s)\n\n\
     (rule\n\
    \ ; ocannl-backend: none -- runs the direct-utils ambient gate.\n\
    \ %s\n\
    \ (alias runtest)\n\
    \ (deps ocannl_config (universe))\n\
    \ (action\n\
    \  (run %%{dep:ambient.exe})))\n\n\
     (executable\n\
    \ (name ambient)\n\
    \ (modules ambient)\n\
    \ (link_flags -linkall)\n\
    \ (libraries arrayjit.utils))\n\
     %s"
    preamble head
    (match backend with
    | `Selects -> marker
    | `None -> "; ocannl-backend: none -- the probe runs on no device at all.\n " ^ marker)
    programs
    (match backend with `Selects -> " (env_var OCANNL_BACKEND)" | `None -> "")
    action rule_marker rules

(* gh-ocannl-1901: a rule re-running the probe by name, on cc, with [action] around the run; written
   from [dir] relative to `t/`. *)
let rerun_rule ?(dir = ".")
    ?(marker = "\n ; ocannl-backend: cc -- re-runs the probe on cc by name.")
    ?(wrap = fun run -> run) () =
  Printf.sprintf "\n(rule%s\n (alias runtest)\n (deps ocannl_config (universe))\n (action\n  %s))\n"
    marker
    (wrap (Printf.sprintf "(run %%{dep:%s/probe.exe})" dir))

let search_control () =
  let exe =
    let name = Stdlib.Sys.executable_name in
    if Stdlib.Filename.is_relative name then Stdlib.Filename.concat (Stdlib.Sys.getcwd ()) name
    else name
  in
  let root = Stdlib.Filename.temp_dir "evd_search" "" in
  let context = control_context () in
  List.iter context ~f:(fun (file, content) ->
      write_file (Stdlib.Filename.concat root file) content);
  write_file (Stdlib.Filename.concat root "t/ambient.ml") "let () = ()\n";
  write_file
    (Stdlib.Filename.concat root search_wrapper_home)
    "let arm () = Autotune.tune ()\nlet tune_placements () = arm ()\n";
  let paths =
    "t/dune" :: "t/ambient.ml" :: "t/probe.ml" :: search_home :: search_wrapper_home
    :: vector_file_pin_home :: List.map context ~f:fst
  in
  let run ?(home = "let tune () = ()\nmodule Make (_ : sig end) = struct let tune () = () end\n")
      ?(stub = search_helper_stub ()) ?marker ?action ?backend ?rule_marker ?preamble ?head
      ?programs ?rules ?(extra = []) ~probe () =
    write_file (Stdlib.Filename.concat root search_home) home;
    write_file (Stdlib.Filename.concat root vector_file_pin_home) stub;
    write_file (Stdlib.Filename.concat root "t/probe.ml") probe;
    List.iter extra ~f:(fun (file, content) ->
        write_file (Stdlib.Filename.concat root file) content);
    write_file
      (Stdlib.Filename.concat root "t/dune")
      (search_subject ?marker ?action ?backend ?rule_marker ?preamble ?head ?programs ?rules ());
    let result = run_checker ~root ~exe (("." :: paths) @ List.map extra ~f:fst) in
    List.iter extra ~f:(fun (file, _) -> Stdlib.Sys.remove (Stdlib.Filename.concat root file));
    result
  in
  let marker = "; cc-vector-width: independent -- the probe makes no claim on the menu." in
  let var = Utils.env_var_name width_key in
  let registers_var = Utils.env_var_name registers_key in
  let tune = "let () = Autotune.tune ()\n" in
  let named = tune in
  let applied_setup = "module Driver = struct end\nmodule Search = Autotune.Make (Driver)\n" in
  let applied = applied_setup ^ "let () = Search.tune ()\n" in
  let local_applied =
    "module Driver = struct end\n\
     module Tuner = Autotune\n\
     let () = let module Search = Tuner.Make (Driver) in let module Alias = Search in Alias.tune ()\n"
  in
  let shadowed_applied =
    applied_setup
    ^ "module Other = struct let tune () = () end\n\
       let () = let module Search = Other in Search.tune ()\n"
  in
  let shadowed_parameter =
    applied_setup
    ^ "module Other = struct let tune () = () end\n\
       module Run (Search : sig val tune : unit -> unit end) = struct\n\
       let () = Search.tune ()\n\
       end\n\
       include Run (Other)\n"
  in
  let wrapped = "open Ocannl\nlet () = Train.tune_placements ()\n" in
  let pin = "let () = Fissioned_chain.small_menu ()\n" in
  let helper = pin ^ tune in
  let sibling_program = "(name probe)\n (modules probe helper)" in
  let sibling_setup = "let () = Helper.setup ()\n" in
  let clean_sibling =
    [ ("t/helper.ml", Printf.sprintf "(* %s *)\nlet setup () = ()\n" width_key) ]
  in
  let state key value = Printf.sprintf "let () = Utils.state_config ~key:%S ~data:%S\n" key value in
  let direct = state width_key "16" ^ state registers_key "32" ^ tune in
  (* The width set to [value], the register count to a pin. *)
  let setenv value =
    Printf.sprintf "\n (action (setenv %s %s (setenv %s 16 (run %%{test}))))" var value
      registers_var
  in
  let read =
    Printf.sprintf
      "let width () = Utils.get_global_arg ~arg_name:%S ~default:\"-1\"\n\
       let () = ignore (width ()); Fissioned_chain.report (); Autotune.tune ()\n"
      width_key
  in
  let report label (status, text) =
    eprintf "the search control's %s run %s. Its captured output:\n%s\n" label
      (describe_status status) text
  in
  let exited n (status, _) = match status with Unix.WEXITED m -> m = n | _ -> false in
  let says substring (_, text) = String.is_substring text ~substring in
  let diagnostic = "at the width the host auto-probes" in
  let refused ?(why = diagnostic) result = (result, exited 1 result && says why result) in
  let passed result = (result, exited 0 result && not (says diagnostic result)) in
  let unblessed = "are not the blessed pin helpers" in
  (* gh-ocannl-1901: the probe's own run names no cc, and a rule beside it re-runs it on cc. *)
  let rerun ?marker ?(rules = rerun_rule ()) ?extra probe =
    run ?marker ~backend:`None ~rules ?extra ~probe ()
  in
  let pinning run = Printf.sprintf "(setenv %s 32 (setenv %s 16 %s))" var registers_var run in
  let unattributed = "which this check cannot attribute to a program" in
  let foreign = [ ("u/dune", rerun_rule ~dir:"../t" ()) ] in
  let arms =
    [
      ("unanswered", refused (run ~probe:named ()));
      ("applied_unanswered", refused (run ~probe:applied ()));
      ("applied_marked", passed (run ~marker ~probe:applied ()));
      ("applied_local", refused (run ~probe:local_applied ()));
      ("applied_shadowed", passed (run ~probe:shadowed_applied ()));
      ("applied_shadowed_parameter", passed (run ~probe:shadowed_parameter ()));
      ("applied_early_pin", passed (run ~probe:(pin ^ applied) ()));
      ("applied_late_pin", refused (run ~probe:(applied ^ pin) ()));
      ( "applied_reset",
        refused
          (run
             ~probe:
               (pin ^ applied_setup
               ^ Printf.sprintf "let () = Utils.state_config ~key:%S ~data:\"-1\"; Search.tune ()\n"
                   width_key)
             ()) );
      ( "applied_later_clean",
        passed
          (run
             ~probe:(pin ^ applied_setup ^ "let search () = Search.tune ()\nlet () = search ()\n")
             ()) );
      ( "applied_later_reset",
        refused
          (run
             ~probe:
               (pin ^ applied_setup ^ "let search () = Search.tune ()\n"
               ^ Printf.sprintf "let () = Utils.state_config ~key:%S ~data:\"-1\"; search ()\n"
                   width_key)
             ()) );
      ( "direct_reset",
        refused
          (run
             ~probe:
               (pin
               ^ Printf.sprintf
                   "let () = Utils.state_config ~key:%S ~data:\"-1\"; Autotune.tune ()\n" width_key
               )
             ()) );
      ( "later_reset",
        refused
          (run
             ~probe:
               (pin ^ "let search () = Autotune.tune ()\n"
               ^ Printf.sprintf "let () = Utils.state_config ~key:%S ~data:\"-1\"; search ()\n"
                   width_key)
             ()) );
      ( "sibling_reset",
        refused
          (run ~programs:"(name probe)\n (modules probe helper)"
             ~extra:
               [
                 ( "t/helper.ml",
                   Printf.sprintf "let reset () = Utils.state_config ~key:%S ~data:\"-1\"\n"
                     width_key );
               ]
             ~probe:(pin ^ "let () = Helper.reset ()\n" ^ tune)
             ()) );
      ( "sibling_registers_reset",
        refused
          (run ~programs:"(name probe)\n (modules probe helper)"
             ~extra:
               [ ("t/helper.ml", Printf.sprintf "let () = Unix.putenv %S \"-1\"\n" registers_var) ]
             ~probe:helper ()) );
      ( "sibling_unparsable",
        refused
          (run ~programs:"(name probe)\n (modules probe helper)"
             ~extra:[ ("t/helper.ml", "let broken =\n") ]
             ~probe:(pin ^ "let () = Helper.setup ()\n" ^ tune)
             ()) );
      ( "sibling_missing",
        refused (run ~programs:"(name probe)\n (modules probe missing)" ~probe:helper ()) );
      ( "sibling_clean",
        passed
          (run ~programs:sibling_program ~extra:clean_sibling
             ~probe:(pin ^ sibling_setup ^ tune)
             ()) );
      ( "sibling_before_pin",
        refused
          (run ~programs:sibling_program ~extra:clean_sibling
             ~probe:(sibling_setup ^ pin ^ tune)
             ()) );
      ( "sibling_interface_only",
        passed
          (run
             ~programs:"(name probe)\n (modules probe sigs)\n (modules_without_implementation sigs)"
             ~probe:helper ()) );
      ("marked", passed (run ~marker ~probe:named ()));
      ("setenv", passed (run ~action:(setenv "32") ~probe:named ()));
      ("setenv_read_only", refused (run ~action:(setenv "32") ~probe:read ()));
      ( "setenv_main_reset",
        refused (run ~action:(setenv "32") ~probe:(state width_key "-1" ^ named) ()) );
      ( "setenv_functor_argument_reset",
        refused
          (run ~action:(setenv "32")
             ~probe:
               ("module Include (_ : sig end) = struct end\ninclude Include (struct\n"
              ^ state width_key "-1" ^ "end)\n" ^ named)
             ()) );
      ( "setenv_case_variant_reset",
        refused
          (run ~action:(setenv "32")
             ~probe:
               (Printf.sprintf "let () = Unix.putenv %S \"-1\"\n" (String.lowercase var) ^ named)
             ()) );
      ( "setenv_sibling_clean",
        passed
          (run ~action:(setenv "32") ~programs:sibling_program ~extra:clean_sibling
             ~probe:(sibling_setup ^ tune) ()) );
      ( "setenv_sibling_reset",
        refused
          (run ~action:(setenv "32") ~programs:sibling_program
             ~extra:
               [
                 ( "t/helper.ml",
                   Printf.sprintf "let setup () = Utils.state_config ~key:%S ~data:\"-1\"\n"
                     registers_key );
               ]
             ~probe:(sibling_setup ^ tune) ()) );
      ("helper", passed (run ~probe:helper ()));
      ("direct", refused (run ~probe:direct ()));
      ("read", refused (run ~probe:read ()));
      ("wrapped", refused (run ~probe:wrapped ()));
      ("deviceless", passed (run ~backend:`None ~probe:named ()));
      ("stale", refused ~why:"drop the marker" (run ~marker ~probe:"let () = ()\n" ()));
      ("both", refused ~why:"keep whichever is true" (run ~marker ~probe:helper ()));
      ( "malformed",
        refused ~why:"does not parse as a marker"
          (run ~marker:"; cc-vector-width: unrelated -- the probe makes no claim." ~probe:named ())
      );
      ( "twice",
        refused ~why:"more than one width marker"
          (run ~marker:(marker ^ "\n " ^ marker) ~probe:named ()) );
      ( "argument",
        refused ~why:"outside a comment"
          (run ~marker ~action:"\n (action (run %{test} cc-vector-width:))" ~probe:named ()) );
      ( "on_rule",
        refused ~why:"on the wrong stanza" (run ~marker ~rule_marker:marker ~probe:named ()) );
      ( "between",
        refused ~why:"sits inside no stanza"
          (run ~marker ~preamble:(marker ^ "\n\n") ~probe:named ()) );
      ( "anchor",
        refused ~why:"lost an anchor" (run ~home:"let tuned () = ()\n" ~marker ~probe:named ()) );
      (* Codex P2, rounds 1-3 of staging#1263. *)
      ( "peek",
        refused
          (run ~probe:"let () = ignore (Fissioned_chain.peek ())\nlet () = Autotune.tune ()\n" ())
      );
      ("setenv_auto", refused (run ~action:(setenv "-1") ~probe:named ()));
      ("setenv_empty", refused (run ~action:(setenv "\"\"") ~probe:named ()));
      ("vendor", refused (run ~probe:("let () = Vendor.Fissioned_chain.small_menu ()\n" ^ tune) ()));
      ( "shadowed",
        refused
          (run
             ~probe:("module Fissioned_chain = struct let small_menu () = () end\n" ^ pin ^ tune)
             ()) );
      ( "aliased",
        passed (run ~probe:("module M = Fissioned_chain\nlet () = M.small_menu ()\n" ^ tune) ()) );
      ( "registers",
        refused
          (run
             ~action:(Printf.sprintf "\n (action (setenv %s 32 (run %%{test})))" var)
             ~probe:named ()) );
      ("override", passed (run ~action:(setenv "-1") ~probe:helper ()));
      ( "scoped",
        refused
          (run
             ~probe:
               ("let leg () = Fissioned_chain.small_menu ()\n\
                 module Fissioned_chain = struct let small_menu () = () end\n" ^ pin ^ tune)
             ()) );
      ( "plural",
        refused
          (run ~head:"tests" ~programs:"(names probe pin)\n (modules probe pin)"
             ~extra:[ ("t/pin.ml", pin) ]
             ~probe:named ()) );
      ( "plural_own",
        passed
          (run ~head:"tests" ~programs:"(names probe pin)\n (modules probe pin)"
             ~extra:[ ("t/pin.ml", "let () = ()\n") ]
             ~probe:helper ()) );
      ("late", refused (run ~probe:(tune ^ pin) ()));
      ( "command_line",
        refused
          (run ~action:"\n (action (run %{test} --ocannl_cc_vector_bytes=-1))" ~probe:helper ()) );
      (* Round 4: any spelling the runtime reads, a call rather than a mention, and no reset before
         the search; a conditional call is the supported `if is_cpu` shape. *)
      ( "command_line_dashed",
        refused
          (run ~action:"\n (action (run %{test} --ocannl-cc-vector-bytes=-1))" ~probe:helper ()) );
      ( "closure",
        refused
          (run ~probe:("let () = ignore (fun () -> Fissioned_chain.small_menu ())\n" ^ tune) ()) );
      ( "reset",
        refused
          (run
             ~probe:
               (pin
               ^ Printf.sprintf "let () = Utils.state_config ~key:%S ~data:\"-1\"\n" width_key
               ^ tune)
             ()) );
      (* Round 6: a bare call under an `open` is not credited, since a value binding could shadow
         it. *)
      ( "opened",
        refused
          (run
             ~probe:("open Fissioned_chain\nlet small_menu () = ()\nlet () = small_menu ()\n" ^ tune)
             ()) );
      (* Round 7: a non-pinning `setenv` around one invocation of several unpinned the run; since
         gh-ocannl-2354 the helper's in-process statement outranks it. *)
      ( "setenv_partial",
        passed
          (run
             ~action:
               (Printf.sprintf "\n (action (progn (run %%{test}) (setenv %s -1 (run %%{test}))))"
                  var)
             ~probe:helper ()) );
      ( "conditional",
        passed (run ~probe:("let () = if is_cpu then Fissioned_chain.small_menu ()\n" ^ tune) ()) );
      ("support_search", refused (run ~probe:"let () = Fissioned_chain.search ()\n" ()));
      ( "lapsed",
        refused ~why:unblessed
          (run
             ~stub:(search_helper_stub ~envelope_keys:[ (width_key, "32") ] ())
             ~marker ~probe:named ()) );
      ( "unblessed",
        refused ~why:unblessed
          (run
             ~stub:(search_helper_stub ~extra:"let other_pin () = small_menu_envelope ()\n" ())
             ~marker ~probe:named ()) );
      (* gh-ocannl-1901: a rule re-running a `(test)`'s program by name is one of its runs. *)
      ("rerun_unanswered", refused ~why:"select cc (t/dune:" (rerun named));
      ("rerun_marked", passed (rerun ~marker named));
      ("rerun_pinned", passed (rerun ~rules:(rerun_rule ~wrap:pinning ()) named));
      ( "rerun_override",
        passed (rerun ~rules:(rerun_rule ~wrap:(Printf.sprintf "(setenv %s -1 %s)" var) ()) helper)
      );
      ("rerun_foreign", refused ~why:"select cc (u/dune:" (rerun ~rules:"" ~extra:foreign named));
      ( "rerun_shell",
        refused ~why:unattributed
          (rerun ~rules:(rerun_rule ~wrap:(fun _ -> "(system \"./probe.exe\")") ()) named) );
      ( "rerun_quoted",
        refused ~why:unattributed
          (rerun
             ~rules:(rerun_rule ~marker:"" ~wrap:(fun _ -> "(run cmd /c \"probe.exe --x\")") ())
             named) );
      ( "rerun_bin_tool",
        refused ~why:unattributed
          (rerun ~rules:(rerun_rule ~wrap:(fun _ -> "(run %{bin:env} %{dep:probe.exe})") ()) named)
      );
      ( "rerun_read",
        refused ~why:unattributed
          (rerun ~rules:(rerun_rule ~wrap:(fun _ -> "(run env %{read:runner})") ()) named) );
      ( "rerun_launcher",
        refused ~why:unattributed
          (rerun ~rules:(rerun_rule ~wrap:(fun _ -> "(run env %{dep:probe.exe})") ()) named) );
      ( "script",
        passed
          (rerun ~marker
             ~rules:
               (rerun_rule
                  ~wrap:(fun run -> "(progn (run python3 %{dep:reader.py}) " ^ run ^ ")")
                  ())
             named) );
    ]
  in
  List.iter arms ~f:(fun (label, (result, ok)) -> if not ok then report label result);
  let ok label = snd (List.Assoc.find_exn arms label ~equal:String.equal) in
  let runs labels =
    List.map labels ~f:(fun label -> fst (List.Assoc.find_exn arms label ~equal:String.equal))
  in
  printf
    "\n\
     The cc search rule (gh-ocannl-1368) is put to a tree of one `(test)` whose module starts a\n\
     search of a stand-in `Autotune`, directly or through a stand-in framework or support wrapper,\n\
     beside a stand-in `Fissioned_chain` stating `%s` and `%s`\n\
     the way the small menu does. The arms differ in where the program pins the file, in what its\n\
     stanza says, in one renamed entry point, and in what the stand-in helpers state.\n\n"
    width_key registers_key;
  attribute
    "a program starting a search with a run that can select cc is reported when it neither pins \
     the width nor carries the marker"
    (runs [ "unanswered" ]);
  Verdict.p
    "a program starting a search with a run that can select cc is reported when it neither pins \
     the width nor carries the marker"
    (ok "unanswered" && ok "sibling_before_pin" && ok "setenv_main_reset"
   && ok "setenv_sibling_reset" && ok "setenv_read_only"
    && ok "setenv_functor_argument_reset"
    && ok "setenv_case_variant_reset");
  Verdict.p "an unmarked search through an Autotune.Make instance is refused"
    (ok "applied_unanswered");
  Verdict.p "a search through an Autotune.Make instance can carry the width marker"
    (ok "applied_marked");
  Verdict.p "local module aliases follow the functor instance until shadowed"
    (ok "applied_local" && ok "applied_shadowed" && ok "applied_shadowed_parameter");
  Verdict.p "an initialization pin must precede a search through the functor instance"
    (ok "applied_early_pin" && ok "applied_later_clean" && ok "applied_late_pin");
  Verdict.p "a width reset in the functor search item invalidates an earlier pin"
    (ok "applied_reset");
  Verdict.p "a width reset in a direct search item invalidates an earlier pin" (ok "direct_reset");
  Verdict.p "a width reset in a later item after a search invalidates an earlier pin"
    (ok "later_reset" && ok "applied_later_reset");
  Verdict.p
    "a sibling module spelling a vector-file key literal or lacking a parsable source invalidates \
     an initialization pin"
    (ok "sibling_reset" && ok "sibling_registers_reset" && ok "sibling_unparsable"
   && ok "sibling_missing");
  Verdict.p "a clean or interface-only sibling module does not invalidate an initialization pin"
    (ok "sibling_clean" && ok "sibling_interface_only");
  Verdict.p "the same stanza carrying `; cc-vector-width: independent -- <reason>` passes"
    (ok "marked");
  Verdict.p "and so does one pinning the variable with `setenv` around its run"
    (ok "setenv" && ok "setenv_sibling_clean");
  Verdict.p "and so does a program whose initialization calls a support helper stating the width"
    (ok "helper");
  Verdict.p "a program's own statements of the keys are no pin: only a blessed helper or a run's is"
    (ok "direct");
  Verdict.p "nor does a read of the key, or a helper printing its name" (ok "read");
  Verdict.p "a search started through a framework wrapper of the entry point is a search too"
    (ok "wrapped");
  Verdict.p "a program whose only run names a backend other than cc is not asked" (ok "deviceless");
  attribute "a marker on a program that starts no search is refused as stale" (runs [ "stale" ]);
  Verdict.p "a marker on a program that starts no search is refused as stale" (ok "stale");
  attribute "a marker on a program that pins the width is refused as contradictory"
    (runs [ "both" ]);
  Verdict.p "a marker on a program that pins the width is refused as contradictory" (ok "both");
  attribute "a marker declaring anything but `independent` is refused" (runs [ "malformed" ]);
  Verdict.p "a marker declaring anything but `independent` is refused" (ok "malformed");
  attribute "two markers on one stanza are refused" (runs [ "twice" ]);
  Verdict.p "two markers on one stanza are refused" (ok "twice");
  attribute "the marker's sentinel outside a comment is refused" (runs [ "argument" ]);
  Verdict.p "the marker's sentinel outside a comment is refused" (ok "argument");
  attribute "a marker on a rule, which names no program's modules, is refused" (runs [ "on_rule" ]);
  Verdict.p "a marker on a rule, which names no program's modules, is refused" (ok "on_rule");
  attribute "a marker between stanzas is refused rather than attributed" (runs [ "between" ]);
  Verdict.p "a marker between stanzas is refused rather than attributed" (ok "between");
  attribute "an entry point renamed away is refused as a lost anchor, not read as no search"
    (runs [ "anchor" ]);
  Verdict.p "an entry point renamed away is refused as a lost anchor, not read as no search"
    (ok "anchor");
  Verdict.p "a helper that only reads the configuration table pins nothing" (ok "peek");
  Verdict.p "nor a `setenv` of `-1` or of the empty string, which reads as unset"
    (ok "setenv_auto" && ok "setenv_empty");
  Verdict.p
    "a call through another module's or a local module's namesake of the helper pins nothing"
    (ok "vendor" && ok "shadowed");
  Verdict.p "while one through an alias of the helper's module does" (ok "aliased");
  Verdict.p "a program pinning the width but not the register count is reported" (ok "registers");
  Verdict.p
    "a `setenv` of `-1` around a run does not undo an initializer's statement of the width, which \
     is stated above the environment"
    (ok "override");
  Verdict.p
    "a helper spelling that a later namesake module rebinds is not credited at the rebinding"
    (ok "scoped");
  Verdict.p
    "in a plural `(tests)` stanza, one program's pin is not another's, while a program pinning \
     itself passes"
    (ok "plural" && ok "plural_own");
  Verdict.p "a helper called after the first search pins nothing" (ok "late");
  Verdict.p "nor does one under a command-line `--ocannl_cc_vector_bytes=-1`" (ok "command_line");
  Verdict.p "a search started through a support value reaching the entry point is a search too"
    (ok "support_search");
  Verdict.p "a command-line setting in another spelling the runtime reads unpins too"
    (ok "command_line_dashed");
  Verdict.p "a helper in a closure the initializer builds but never calls pins nothing"
    (ok "closure");
  Verdict.p "nor does one whose key a later item spells again before the first search" (ok "reset");
  Verdict.p "while a call under a condition, the `if is_cpu` shape, does" (ok "conditional");
  Verdict.p
    "a bare call under an `open` of the helper's module, which a value can shadow, pins nothing"
    (ok "opened");
  Verdict.p "nor does one around one of a run's invocations undo the helper's pin"
    (ok "setenv_partial");
  attribute
    "a blessed helper that stops stating a key, and a support value stating every key unblessed, \
     are both refused"
    (runs [ "lapsed"; "unblessed" ]);
  Verdict.p
    "a blessed helper that stops stating a key, and a support value stating every key unblessed, \
     are both refused"
    (ok "lapsed" && ok "unblessed");
  attribute ~offer:true
    "a rule re-running a `(test)`'s program by name on cc is a run of it: unanswered, it is \
     reported, naming the rule"
    (runs [ "rerun_unanswered" ]);
  Verdict.p
    "a rule re-running a `(test)`'s program by name on cc is a run of it: unanswered, it is \
     reported, naming the rule"
    (ok "rerun_unanswered");
  Verdict.p "while the program's marker, or a `setenv` pin around the rule's run, answers for it"
    (ok "rerun_marked" && ok "rerun_pinned");
  Verdict.p "and a `setenv` of `-1` around the rule's run does not undo the initializer's pin"
    (ok "rerun_override");
  attribute ~offer:true
    "a rule in another dune file re-running the program on cc is a run of it too"
    (runs [ "rerun_foreign" ]);
  Verdict.p "a rule in another dune file re-running the program on cc is a run of it too"
    (ok "rerun_foreign");
  attribute
    "a stanza that can select cc and runs a command naming no program in command position -- a \
     shell line, a PATH tool handed an executable of ours -- is refused, not read as running none"
    (runs [ "rerun_shell"; "rerun_launcher"; "rerun_bin_tool" ]);
  Verdict.p
    "a stanza that can select cc and runs a command naming no program in command position -- a \
     shell line, a PATH tool handed an executable of ours -- is refused, not read as running none"
    (ok "rerun_shell" && ok "rerun_launcher" && ok "rerun_bin_tool");
  attribute ~offer:true
    "and so is one handing a PATH tool a text-valued pform, which may expand to one, or a line \
     spelling `.exe`"
    (runs [ "rerun_read"; "rerun_quoted" ]);
  Verdict.p
    "and so is one handing a PATH tool a text-valued pform, which may expand to one, or a line \
     spelling `.exe`"
    (ok "rerun_read" && ok "rerun_quoted");
  Verdict.p "while an interpreter handed only a script passes" (ok "script");
  try remove_tree root with Unix.Unix_error _ -> ()

(* gh-ocannl-1500: the tracing walk's two ways of failing on one module, each reaching its own
   refusal and only that one (the `routed_case` pattern of gh-ocannl-1292). The observation is
   recorded only for the message the format names, so a parse failure reported as a scanner defect,
   or the reverse, records nothing. The malformed tree above puts the parse refusal to a child run
   too, where the uncaught exception it replaced exited 2. *)
let module_reads_control () =
  let source = "test/operations/env_var_deps.ml" in
  let routed_case label ~format ~fragment run =
    let messages = ref [] in
    run (fun message -> messages := message :: !messages);
    let routed =
      match !messages with [ m ] -> String.is_substring m ~substring:fragment | _ -> false
    in
    if routed then Refusal_manifest.observe_failure ~source ~format;
    Verdict.p label routed
  in
  printf
    "The tracing walk is handed one module that does not parse, and one that parses with a planted\n\
     defect in its reader.\n\n";
  routed_case "a module of an explicit `(modules …)` that does not parse reaches the parse refusal"
    ~format:
      "%s does not parse as OCaml, so the tracing gates and by-name environment reads of its \
       stanza cannot be established: %s" ~fragment:"t/torn.ml does not parse as OCaml" (fun fail ->
      ignore (module_reads_or_refusal ~fail ~source:"t/torn.ml" "let torn =\n"));
  routed_case
    "a reader exception on a module that parses reaches the scanner-defect refusal, not the parse \
     one"
    ~format:
      "the tracing-gate walk raised %s on %s, which parses -- a defect in this scan rather than in \
       the source, so its gates and environment reads went unchecked"
    ~fragment:"raised Invalid_argument(\"planted\") on t/good.ml, which parses" (fun fail ->
      ignore
        (module_reads_or_refusal
           ~read:(fun _ -> invalid_arg "planted")
           ~fail ~source:"t/good.ml" "let good = 1\n"));
  printf "\n"

let malformed_tree_control () =
  let exe =
    let name = Stdlib.Sys.executable_name in
    if Stdlib.Filename.is_relative name then Stdlib.Filename.concat (Stdlib.Sys.getcwd ()) name
    else name
  in
  let root = Stdlib.Filename.temp_dir "evd_malformed" "" in
  let context = control_context () in
  let files = (("t/dune", malformed_tree_subject) :: malformed_tree_sources) @ context in
  List.iter files ~f:(fun (file, content) -> write_file (Stdlib.Filename.concat root file) content);
  let exited n (status, _) = match status with Unix.WEXITED m -> m = n | _ -> false in
  let malformed = run_checker ~root ~exe ("." :: List.map files ~f:fst) in
  let empty = run_checker ~root ~exe [ "." ] in
  List.iter
    [ ("malformed", malformed); ("empty", empty) ]
    ~f:(fun (label, (status, text)) ->
      if not (exited 1 (status, text)) then
        eprintf "the malformed-tree control's %s run %s. Its captured output:\n%s\n" label
          (describe_status status) text);
  printf
    "The checker is put to one dune file built to trip the marker grammar and the declaration\n\
     checks, and to a run handed nothing at all.\n\n";
  attribute "a dune file built to trip the marker grammar and the declaration checks is refused"
    [ malformed ];
  Verdict.p "a dune file built to trip the marker grammar and the declaration checks is refused"
    (exited 1 malformed);
  attribute "a run handed no dune file and no source is refused" [ empty ];
  Verdict.p "a run handed no dune file and no source is refused" (exited 1 empty);
  try remove_tree root with Unix.Unix_error _ -> ()

let verdict_capture_control () =
  let exe =
    let name = Stdlib.Sys.executable_name in
    if Stdlib.Filename.is_relative name then Stdlib.Filename.concat (Stdlib.Sys.getcwd ()) name
    else name
  in
  let root = Stdlib.Filename.temp_dir "evd_verdict_capture" "" in
  Exn.protect
    ~finally:(fun () -> remove_tree root)
    ~f:(fun () ->
      let context = control_context () in
      let write file contents = write_file (Stdlib.Filename.concat root file) contents in
      List.iter context ~f:(fun (file, contents) -> write file contents);
      let sources = [ "t/gate.ml"; "t/probe.ml"; "t/child/probe.ml"; "t/bridge.ml"; "t/self.ml" ] in
      List.iter sources ~f:(fun file -> write file control_probe);
      let paths = "t/dune" :: (sources @ List.map context ~f:fst) in
      let bind value action = Printf.sprintf "(setenv %s %S %s)" verdict_population value action in
      let self = "(run %{test})" in
      let cleared_self = bind "" self in
      let child = "(chdir child (run ./probe.exe))" in
      let cleared_child = bind "" child in
      let run ?(self_action = cleared_self) ?(extra_rule = "") ~deps action =
        write "t/dune"
          (family_gate ~elsewhere:false
          ^ Printf.sprintf
              {dune|
(executable (name probe) (modules probe))
(library
 (name bridge)
 (modules bridge)
 (libraries (select bridge.mli from (verdict -> bridge.with.mli) (-> bridge.without.mli))))
(subdir child (executable (public_name probe) (modules probe) (libraries bridge)))

(rule
 ; ocannl-backend: none -- these synthetic programs open no device.
 (deps ocannl_config (alias runtest-gate) %s)
 (action
  (with-outputs-to probe.log
   (progn
    (run %%{dep:probe.exe})
    (ignore-stderr (run %%{dep:child/probe.exe}))
    (with-stderr-to %%{null} (run %%{dep:child/probe.exe}))
    (setenv %s "" (run %%{dep:child/probe.exe}))
    %s))))

(test
 ; ocannl-backend: none -- the custom action runs a synthetic test that opens no device.
 (name self)
 (modules self)
 (libraries bridge)
 (deps ocannl_config (alias runtest-gate))
 (action
  (with-stderr-to self.log
   (progn %s %s))))
%s
|dune}
              deps verdict_population action cleared_self self_action extra_rule);
        run_checker ~root ~exe ("." :: paths)
      in
      let unprotected = run ~deps:"" child in
      let unprotected_bare = run ~deps:"" "(run probe)" in
      let unprotected_bin = run ~deps:"" "(run %{bin:probe})" in
      let unprotected_dynamic = run ~deps:"" "(dynamic-run %{dep:child/probe.exe})" in
      let unprotected_self = run ~deps:"" ~self_action:self cleared_child in
      let unprotected_short =
        run ~deps:"" ~extra_rule:"(rule (with-stderr-to short.log (run probe)))" cleared_child
      in
      let shadowed = run ~deps:"" (bind "" (bind "*" child)) in
      let cleared = run ~deps:"" cleared_child in
      let declared = run ~deps:("(env_var " ^ verdict_population ^ ")") child in
      let refusal = "captures stderr from Verdict-linked" in
      let refuses program (status, text) =
        Poly.equal status (Unix.WEXITED 1)
        && String.is_substring text ~substring:(Printf.sprintf "%s `%s`" refusal program)
      in
      let passes (status, text) =
        Poly.equal status (Unix.WEXITED 0) && not (String.is_substring text ~substring:refusal)
      in
      let file = "t/child/probe.exe" in
      let file_refused = refuses file unprotected in
      let bare_refused = refuses "probe" unprotected_bare in
      let bin_refused = refuses "probe" unprotected_bin in
      let dynamic_refused = refuses file unprotected_dynamic in
      let self_refused = refuses Scan.test_pform unprotected_self in
      let short_refused = refuses "probe" unprotected_short in
      printf "\nSynthetic controls: captured stderr from Verdict-linked programs.\n";
      attribute "a captured Verdict run is refused when only a sibling run clears the variable"
        [
          unprotected;
          unprotected_bare;
          unprotected_bin;
          unprotected_dynamic;
          unprotected_self;
          unprotected_short;
        ];
      Verdict.p "a captured Verdict run is refused when only a sibling run clears the variable"
        (file_refused && bare_refused && bin_refused && dynamic_refused && self_refused
       && short_refused);
      Verdict.p "an inner nonempty binding undoes the clear for a captured Verdict run"
        (refuses file shadowed);
      Verdict.p "a captured Verdict run passes with an empty binding or its own dependency"
        (passes cleared && passes declared);
      List.iter
        [
          (file_refused, unprotected);
          (bare_refused, unprotected_bare);
          (bin_refused, unprotected_bin);
          (dynamic_refused, unprotected_dynamic);
          (self_refused, unprotected_self);
          (short_refused, unprotected_short);
          (refuses file shadowed, shadowed);
          (passes cleared, cleared);
          (passes declared, declared);
        ]
        ~f:(fun (ok, (status, text)) ->
          if not ok then eprintf "Verdict capture control %s:\n%s\n" (describe_status status) text))

(* gh-ocannl-2482: every module-to-source lookup inspects every `(select …)` arm under its own
   checked-in file name, even when `sources_among` drops the generated target `<module>.ml` (or when
   no generated target exists on disk). *)
let select_arm_control () =
  let exe =
    let name = Stdlib.Sys.executable_name in
    if Stdlib.Filename.is_relative name then Stdlib.Filename.concat (Stdlib.Sys.getcwd ()) name
    else name
  in
  let root = Stdlib.Filename.temp_dir "evd_select_arm" "" in
  Exn.protect
    ~finally:(fun () -> try remove_tree root with Unix.Unix_error _ -> ())
    ~f:(fun () ->
      let context = control_context () in
      List.iter context ~f:(fun (file, content) ->
          write_file (Stdlib.Filename.concat root file) content);
      let context_paths = List.map context ~f:fst in
      let clean_dune =
        {dune|(rule
 ; ocannl-backend: none -- synthetic ambient-gate control fixture.
 (alias runtest-gate)
 (deps ocannl_config (universe))
 (action (run %{dep:gate.exe})))

(executable
 (name gate)
 (modules gate)
 (link_flags -linkall)
 (libraries arrayjit.utils))

(alias
 (name runtest)
 (deps (alias runtest-gate)))

(test
 ; ocannl-backend: cc -- synthetic select-arm control fixture.
 (name probe)
 (deps ocannl_config)
 (modules probe)
 (libraries base (select probe.ml from (cudajit.cuda -> probe.real.ml) (-> probe.missing.ml))))
|dune}
      in
      let inline_dune =
        {dune|(rule
 ; ocannl-backend: none -- synthetic ambient-gate control fixture.
 (alias runtest-gate)
 (deps ocannl_config (universe))
 (action (run %{dep:gate.exe})))

(executable
 (name gate)
 (modules gate)
 (link_flags -linkall)
 (libraries arrayjit.utils))

(alias
 (name runtest)
 (deps (alias runtest-gate)))

(library
 ; ocannl-backend: none -- synthetic select-arm inline-test fixture.
 (name probelib)
 (modules probe)
 (inline_tests (deps ocannl_config))
 (libraries base (select probe.ml from (cudajit.cuda -> probe.real.ml) (-> probe.missing.ml))))
|dune}
      in
      let run ~dune ~real_src ?generated_src () =
        write_file (Stdlib.Filename.concat root "t/dune") dune;
        write_file (Stdlib.Filename.concat root "t/gate.ml") "let () = ()\n";
        write_file (Stdlib.Filename.concat root "t/probe.real.ml") real_src;
        write_file (Stdlib.Filename.concat root "t/probe.missing.ml") "let () = ()\n";
        let extra =
          match generated_src with
          | None -> []
          | Some content ->
              write_file (Stdlib.Filename.concat root "t/probe.ml") content;
              [ "t/probe.ml" ]
        in
        let paths =
          ("t/dune" :: "t/gate.ml" :: "t/probe.real.ml" :: "t/probe.missing.ml" :: extra)
          @ context_paths
        in
        run_checker ~root ~exe ("." :: paths)
      in
      let exited n (status, _) = match status with Unix.WEXITED m -> m = n | _ -> false in
      let says substring (_, text) = String.is_substring text ~substring in
      let clean = run ~dune:clean_dune ~real_src:"let () = ()\n" () in
      let gate_arm =
        run ~dune:clean_dune
          ~real_src:"[%%global_debug_log_level_from_env_var \"OCANNL_LOG_LEVEL_PROBE\"]\n"
          ~generated_src:"let () = ()\n" ()
      in
      let env_arm =
        run ~dune:clean_dune ~real_src:"let _ = Sys.getenv_opt \"OCANNL_BACKEND\"\n"
          ~generated_src:"let () = ()\n" ()
      in
      let search_arm =
        run ~dune:clean_dune ~real_src:"let _ = Autotune.tune ()\n" ~generated_src:"let () = ()\n"
          ()
      in
      let pinned_search_arm =
        run ~dune:clean_dune
          ~real_src:"let () = Fissioned_chain.small_menu ()\nlet _ = Autotune.tune ()\n" ()
      in
      let inline_arm =
        run ~dune:inline_dune
          ~real_src:"let%expect_test \"arm\" = print_string \"x\"; [%expect {| x |}]\n"
          ~generated_src:"let () = ()\n" ()
      in
      let default_set_dune =
        {dune|(rule
 ; ocannl-backend: none -- synthetic ambient-gate control fixture.
 (alias runtest-gate)
 (deps ocannl_config (universe))
 (action (run %{dep:gate.exe})))

(executable
 (name gate)
 (modules gate)
 (link_flags -linkall)
 (libraries arrayjit.utils))

(alias
 (name runtest)
 (deps (alias runtest-gate)))

(test
 ; ocannl-backend: cc -- synthetic default-module-set select-arm control fixture.
 (name probe)
 (deps ocannl_config)
 (libraries base (select helper.ml from (cudajit.cuda -> helper.real.ml) (-> helper.missing.ml))))
|dune}
      in
      let default_set_arm =
        write_file (Stdlib.Filename.concat root "t/dune") default_set_dune;
        write_file (Stdlib.Filename.concat root "t/gate.ml") "let () = ()\n";
        write_file (Stdlib.Filename.concat root "t/probe.ml") "let () = ()\n";
        write_file (Stdlib.Filename.concat root "t/helper.real.ml") "let _ = Autotune.tune ()\n";
        write_file (Stdlib.Filename.concat root "t/helper.missing.ml") "let () = ()\n";
        let paths =
          "t/dune" :: "t/gate.ml" :: "t/probe.ml" :: "t/helper.real.ml" :: "t/helper.missing.ml"
          :: context_paths
        in
        run_checker ~root ~exe ("." :: paths)
      in
      let sibling_reset_arm =
        write_file (Stdlib.Filename.concat root "t/dune") default_set_dune;
        write_file (Stdlib.Filename.concat root "t/gate.ml") "let () = ()\n";
        write_file
          (Stdlib.Filename.concat root "t/probe.ml")
          "let () = Fissioned_chain.small_menu ()\nlet _ = Autotune.tune ()\n";
        write_file (Stdlib.Filename.concat root "t/helper.ml") "let () = ()\n";
        write_file
          (Stdlib.Filename.concat root "t/helper.real.ml")
          (Printf.sprintf "let reset () = Utils.state_config ~key:%S ~data:\"-1\"\n" width_key);
        write_file (Stdlib.Filename.concat root "t/helper.missing.ml") "let () = ()\n";
        let paths =
          "t/dune" :: "t/gate.ml" :: "t/probe.ml" :: "t/helper.ml" :: "t/helper.real.ml"
          :: "t/helper.missing.ml" :: context_paths
        in
        run_checker ~root ~exe ("." :: paths)
      in
      let clean_ok = exited 0 clean in
      let gate_ok =
        exited 1 gate_arm
        && says "t/probe.real.ml reads the tracing gate OCANNL_LOG_LEVEL_PROBE" gate_arm
      in
      let env_ok =
        exited 1 env_arm
        && says "t/probe.real.ml reads the environment variable OCANNL_BACKEND by name" env_arm
      in
      let search_ok = exited 1 search_arm && says "starts a search" search_arm in
      let pinned_ok = exited 0 pinned_search_arm in
      let inline_ok = exited 1 inline_arm && says "`probe.ml` holds inline tests" inline_arm in
      let default_set_ok = exited 1 default_set_arm && says "starts a search" default_set_arm in
      let sibling_reset_ok =
        exited 1 sibling_reset_arm && says "starts a search" sibling_reset_arm
      in
      List.iter
        [
          ("clean", clean_ok, clean);
          ("gate", gate_ok, gate_arm);
          ("env", env_ok, env_arm);
          ("search", search_ok, search_arm);
          ("pinned_search", pinned_ok, pinned_search_arm);
          ("inline", inline_ok, inline_arm);
          ("default_set", default_set_ok, default_set_arm);
          ("sibling_reset", sibling_reset_ok, sibling_reset_arm);
        ]
        ~f:(fun (label, ok, (status, text)) ->
          if not ok then
            eprintf "select-arm control (%s) %s:\n%s\n" label (describe_status status) text);
      printf "\nSynthetic controls: `(select …)` arms are checked under their own file names.\n";
      Verdict.p "a clean select stanza passes with no generated target on disk" clean_ok;
      Verdict.p "an undeclared tracing gate in a non-default select arm is refused by arm file name"
        gate_ok;
      Verdict.p
        "an undeclared ambient env read in a non-default select arm is refused by arm file name"
        env_ok;
      Verdict.p "an unpinned search in a non-default select arm is refused" search_ok;
      Verdict.p "a pinned search in a non-default select arm passes" pinned_ok;
      Verdict.p "an inline test in a non-default select arm requires a per-module alias" inline_ok;
      Verdict.p "a default-module-set stanza discovers a select target and checks its arms"
        default_set_ok;
      Verdict.p
        "a vector-file key literal in a sibling's non-default select arm invalidates an \
         initialization pin"
        sibling_reset_ok)

(* gh-ocannl-2382: synthetic controls for `; ocannl-backend-default:` validation. Exercises every
   grammar, placement, cross-file, target-resolution, and backend-reachability refusal plus their
   nearest valid declarations. *)
let backend_default_marker_control () =
  let exe =
    let name = Stdlib.Sys.executable_name in
    if Stdlib.Filename.is_relative name then Stdlib.Filename.concat (Stdlib.Sys.getcwd ()) name
    else name
  in
  let root = Stdlib.Filename.temp_dir "evd_backend_default" "" in
  Exn.protect
    ~finally:(fun () -> try remove_tree root with Unix.Unix_error _ -> ())
    ~f:(fun () ->
      let context = control_context () in
      List.iter context ~f:(fun (file, content) ->
          write_file (Stdlib.Filename.concat root file) content);
      let context_paths = List.map context ~f:fst in
      let ambient =
        {dune|(rule
 ; ocannl-backend: none -- synthetic ambient-gate control fixture.
 (alias runtest-gate)
 (deps ocannl_config (universe))
 (action (run %{dep:gate.exe})))

(executable
 (name gate)
 (modules gate)
 (link_flags -linkall)
 (libraries arrayjit.utils))

(alias
 (name runtest)
 (deps (alias runtest-gate)))
|dune}
      in
      let run ~lib_dune ~lib_ml ~test_dune ?(extra_files = []) () =
        write_file (Stdlib.Filename.concat root "lib/dune") lib_dune;
        write_file (Stdlib.Filename.concat root "lib/gate_mod.ml") lib_ml;
        write_file (Stdlib.Filename.concat root "t/dune") (ambient ^ "\n" ^ test_dune);
        write_file (Stdlib.Filename.concat root "t/gate.ml") "let () = ()\n";
        write_file (Stdlib.Filename.concat root "t/probe.ml") "let () = ()\n";
        List.iter extra_files ~f:(fun (file, content) ->
            write_file (Stdlib.Filename.concat root file) content);
        let paths =
          "lib/dune" :: "lib/gate_mod.ml" :: "t/dune" :: "t/gate.ml" :: "t/probe.ml"
          :: List.map extra_files ~f:fst
          @ context_paths
        in
        let res = run_checker ~root ~exe ("." :: paths) in
        List.iter extra_files ~f:(fun (file, _) ->
            try Stdlib.Sys.remove (Stdlib.Filename.concat root file) with Sys_error _ -> ());
        res
      in
      let exited n (status, _) = match status with Unix.WEXITED m -> m = n | _ -> false in
      let says substring (_, text) = String.is_substring text ~substring in
      let valid_lib_dune =
        {dune|(library
 ; ocannl-backend-default: seeded-plan = cuda,hip Gate_mod.seeded_ranker -- GPU seeding gate
 (name gatelib)
 (modules gate_mod))
|dune}
      in
      let valid_lib_ml = "let seeded_ranker x = x\n" in
      let valid_test =
        run ~lib_dune:valid_lib_dune ~lib_ml:valid_lib_ml
          ~test_dune:
            {dune|(test
 ; ocannl-backend-default: seeded-plan -- reads CUDA seeded plan
 (name probe)
 (deps ocannl_config (env_var OCANNL_BACKEND))
 (modules probe))
|dune}
          ()
      in
      let valid_exec_runner =
        run ~lib_dune:valid_lib_dune ~lib_ml:valid_lib_ml
          ~test_dune:
            {dune|(executable
 ; ocannl-backend-default: seeded-plan -- runner reads CUDA seeded plan
 (name probe)
 (modules probe))
(rule
 (alias runtest-probe)
 (deps (alias runtest-gate) ocannl_config (env_var OCANNL_BACKEND))
 (action (run %{dep:probe.exe})))
(alias
 (name runtest)
 (deps (alias runtest-probe)))
|dune}
          ()
      in
      let valid_cc_default =
        run
          ~lib_dune:
            {dune|(library
 ; ocannl-backend-default: cpu-plan = cc Gate_mod.seeded_ranker -- CPU default plan
 (name gatelib)
 (modules gate_mod))
|dune}
          ~lib_ml:valid_lib_ml
          ~test_dune:
            {dune|(test
 ; ocannl-backend: cc -- pins cc explicitly
 ; ocannl-backend-default: cpu-plan -- reads CPU default plan
 (name probe)
 (deps ocannl_config)
 (modules probe))
|dune}
          ()
      in
      let malformed =
        run
          ~lib_dune:
            {dune|(library
 ; ocannl-backend-default: seeded-plan = none Gate_mod.seeded_ranker -- none backend refused
 (name gatelib)
 (modules gate_mod))
|dune}
          ~lib_ml:valid_lib_ml ~test_dune:"" ()
      in
      let wrong_stanza =
        run ~lib_dune:"(library (name gatelib) (modules gate_mod))\n" ~lib_ml:valid_lib_ml
          ~test_dune:
            {dune|(rule
 ; ocannl-backend-default: seeded-plan -- rule cannot carry reader marker
 ; ocannl-backend: none -- no backend
 (alias runtest-r)
 (deps ocannl_config)
 (action (progn)))
|dune}
          ()
      in
      let outside_stanza =
        run
          ~lib_dune:
            {dune|; ocannl-backend-default: seeded-plan = cuda Gate_mod.seeded_ranker -- between stanzas
(library (name gatelib) (modules gate_mod))
|dune}
          ~lib_ml:valid_lib_ml ~test_dune:"" ()
      in
      let outside_comment =
        run ~lib_dune:"(library (name gatelib) (modules gate_mod))\n" ~lib_ml:valid_lib_ml
          ~test_dune:
            {dune|(rule
 (target x.actual)
 (action (with-stdout-to %{target} (echo "ocannl-backend-default: seeded-plan"))))
|dune}
          ()
      in
      let dup_reader =
        run ~lib_dune:valid_lib_dune ~lib_ml:valid_lib_ml
          ~test_dune:
            {dune|(test
 ; ocannl-backend-default: seeded-plan -- first reader marker
 ; ocannl-backend-default: seeded-plan -- duplicate reader marker
 (name probe)
 (deps ocannl_config (env_var OCANNL_BACKEND))
 (modules probe))
|dune}
          ()
      in
      let dup_def =
        run
          ~lib_dune:
            {dune|(library
 ; ocannl-backend-default: seeded-plan = cuda Gate_mod.seeded_ranker -- first def
 ; ocannl-backend-default: seeded-plan = hip Gate_mod.seeded_ranker -- duplicate def
 (name gatelib)
 (modules gate_mod))
|dune}
          ~lib_ml:valid_lib_ml
          ~test_dune:
            {dune|(test
 ; ocannl-backend-default: seeded-plan -- reads plan
 (name probe)
 (deps ocannl_config (env_var OCANNL_BACKEND))
 (modules probe))
|dune}
          ()
      in
      let orphan_def = run ~lib_dune:valid_lib_dune ~lib_ml:valid_lib_ml ~test_dune:"" () in
      let missing_mod =
        run
          ~lib_dune:
            {dune|(library
 ; ocannl-backend-default: seeded-plan = cuda Missing_mod.fn -- missing module file
 (name gatelib)
 (modules gate_mod))
|dune}
          ~lib_ml:valid_lib_ml
          ~test_dune:
            {dune|(test
 ; ocannl-backend-default: seeded-plan -- reads plan
 (name probe)
 (deps ocannl_config (env_var OCANNL_BACKEND))
 (modules probe))
|dune}
          ()
      in
      let unparseable_mod =
        run ~lib_dune:valid_lib_dune ~lib_ml:"let = broken\n"
          ~test_dune:
            {dune|(test
 ; ocannl-backend-default: seeded-plan -- reads plan
 (name probe)
 (deps ocannl_config (env_var OCANNL_BACKEND))
 (modules probe))
|dune}
          ()
      in
      let missing_def =
        run
          ~lib_dune:
            {dune|(library
 ; ocannl-backend-default: seeded-plan = cuda Gate_mod.renamed_fn -- missing top-level def
 (name gatelib)
 (modules gate_mod))
|dune}
          ~lib_ml:valid_lib_ml
          ~test_dune:
            {dune|(test
 ; ocannl-backend-default: seeded-plan -- reads plan
 (name probe)
 (deps ocannl_config (env_var OCANNL_BACKEND))
 (modules probe))
|dune}
          ()
      in
      let undef_reader =
        run ~lib_dune:"(library (name gatelib) (modules gate_mod))\n" ~lib_ml:valid_lib_ml
          ~test_dune:
            {dune|(test
 ; ocannl-backend-default: no-such-plan -- reads undefined default
 (name probe)
 (deps ocannl_config (env_var OCANNL_BACKEND))
 (modules probe))
|dune}
          ()
      in
      let incompatible_backend =
        run ~lib_dune:valid_lib_dune ~lib_ml:valid_lib_ml
          ~test_dune:
            {dune|(test
 ; ocannl-backend: cc -- CPU-only test cannot read CUDA/HIP default
 ; ocannl-backend-default: seeded-plan -- incompatible backend default
 (name probe)
 (deps ocannl_config)
 (modules probe))
|dune}
          ()
      in
      let subdir_disambiguation =
        run ~lib_dune:valid_lib_dune ~lib_ml:valid_lib_ml
          ~extra_files:[ ("t/a/probe.ml", "let () = ()\n"); ("t/b/probe.ml", "let () = ()\n") ]
          ~test_dune:
            {dune|(subdir a
 (rule
  ; ocannl-backend: none -- subdir a gate.
  (alias runtest-gate)
  (deps ocannl_config (universe))
  (action (run %{dep:../gate.exe})))
 (alias (name runtest) (deps (alias runtest-gate)))
 (test
  ; ocannl-backend: cuda -- subdir a runs on CUDA
  ; ocannl-backend-default: seeded-plan -- valid CUDA reader
  (name probe)
  (deps ocannl_config)
  (modules probe)))
(subdir b
 (rule
  ; ocannl-backend: none -- subdir b gate.
  (alias runtest-gate)
  (deps ocannl_config (universe))
  (action (run %{dep:../gate.exe})))
 (alias (name runtest) (deps (alias runtest-gate)))
 (test
  ; ocannl-backend: cc -- subdir b runs on CPU only
  ; ocannl-backend-default: seeded-plan -- must be refused despite identical sexp in subdir a
  (name probe)
  (deps ocannl_config)
  (modules probe)))
|dune}
          ()
      in
      let malformed_label = "malformed backend-default marker is refused" in
      let disambiguation_label =
        "identical stanza sexps in different subdirs check their own backend markers"
      in
      let checks =
        [
          ("valid test reader with env_var OCANNL_BACKEND passes", exited 0 valid_test, valid_test);
          ( "valid executable reader with env_var OCANNL_BACKEND runner passes",
            exited 0 valid_exec_runner,
            valid_exec_runner );
          ( "valid cc-only default read by ocannl-backend: cc test passes",
            exited 0 valid_cc_default,
            valid_cc_default );
          ( malformed_label,
            exited 1 malformed && says "comment that does not parse as a marker" malformed,
            malformed );
          ( "backend-default marker on wrong stanza is refused",
            exited 1 wrong_stanza
            && says "carries a backend-default marker on the wrong stanza" wrong_stanza,
            wrong_stanza );
          ( "backend-default marker outside any stanza is refused",
            exited 1 outside_stanza && says "sits inside no stanza" outside_stanza,
            outside_stanza );
          ( "backend-default sentinel outside a comment is refused",
            exited 1 outside_comment
            && says "a backend-default marker outside a comment declares nothing" outside_comment,
            outside_comment );
          ( "duplicate backend-default reader on one stanza is refused",
            exited 1 dup_reader && says "more than once on the same stanza" dup_reader,
            dup_reader );
          ( "duplicate backend-default definition is refused",
            exited 1 dup_def && says "is defined more than once" dup_def,
            dup_def );
          ( "backend-default definition with zero readers is refused",
            exited 1 orphan_def && says "has no reader stanza" orphan_def,
            orphan_def );
          ( "backend-default definition naming a missing module is refused",
            exited 1 missing_mod && says "is not in the scanned sources" missing_mod,
            missing_mod );
          ( "backend-default definition naming an unparseable module is refused",
            exited 1 unparseable_mod && says "could not parse" unparseable_mod,
            unparseable_mod );
          ( "backend-default definition naming a missing top-level definition is refused",
            exited 1 missing_def && says "is not a top-level definition in" missing_def,
            missing_def );
          ( "backend-default reader naming an undefined default is refused",
            exited 1 undef_reader && says "which no `(library)` stanza defines" undef_reader,
            undef_reader );
          ( "backend-default reader whose backends do not overlap the default is refused",
            exited 1 incompatible_backend
            && says "does not overlap the backends it can run on" incompatible_backend,
            incompatible_backend );
          ( disambiguation_label,
            exited 1 subdir_disambiguation
            && says "does not overlap the backends it can run on (cc)" subdir_disambiguation
            && (not
                  (says "does not overlap the backends it can run on (cuda)" subdir_disambiguation))
            && says "FAILED: 1 check did not hold:" subdir_disambiguation,
            subdir_disambiguation );
        ]
      in
      printf "\nSynthetic controls: `; ocannl-backend-default:` markers.\n";
      List.iter checks ~f:(fun (label, ok, ((status, text) as res)) ->
          if not ok then
            eprintf "backend-default control (%s) %s:\n%s\n" label (describe_status status) text;
          let offer =
            String.equal label malformed_label || String.equal label disambiguation_label
          in
          attribute ~offer label [ res ];
          Verdict.p label ok))

(* gh-ocannl-2895: synthetic controls for hand-run `manual-*` aliases and `gpu_recovery` stall-test
   isolation from `slow`, `runtest`, `train` and every aggregate alias. *)
let manual_isolation_control () =
  let exe =
    let name = Stdlib.Sys.executable_name in
    if Stdlib.Filename.is_relative name then Stdlib.Filename.concat (Stdlib.Sys.getcwd ()) name
    else name
  in
  let root = Stdlib.Filename.temp_dir "evd_manual_isolation" "" in
  Exn.protect
    ~finally:(fun () -> try remove_tree root with Unix.Unix_error _ -> ())
    ~f:(fun () ->
      let context = control_context () in
      List.iter context ~f:(fun (file, content) ->
          write_file (Stdlib.Filename.concat root file) content);
      let context_paths = List.map context ~f:fst in
      let ambient =
        {dune|(rule
 ; ocannl-backend: none -- synthetic ambient-gate control fixture.
 (alias runtest-gate)
 (deps ocannl_config (universe))
 (action (run %{dep:gate.exe})))

(executable
 (name gate)
 (modules gate)
 (link_flags -linkall)
 (libraries arrayjit.utils))

(alias
 (name runtest)
 (deps (alias runtest-gate)))
|dune}
      in
      let run ?(extra_files = []) test_dune =
        write_file (Stdlib.Filename.concat root "t/dune") (ambient ^ "\n" ^ test_dune);
        write_file (Stdlib.Filename.concat root "t/gate.ml") "let () = ()\n";
        write_file (Stdlib.Filename.concat root "t/stall.ml") "let () = ()\n";
        write_file (Stdlib.Filename.concat root "t/wrapper.ml") "let () = ()\n";
        List.iter extra_files ~f:(fun (file, content) ->
            write_file (Stdlib.Filename.concat root file) content);
        let paths =
          ("t/dune" :: "t/gate.ml" :: "t/stall.ml" :: "t/wrapper.ml" :: List.map extra_files ~f:fst)
          @ context_paths
        in
        let res = run_checker ~root ~exe ("." :: paths) in
        List.iter extra_files ~f:(fun (file, _) ->
            try Stdlib.Sys.remove (Stdlib.Filename.concat root file) with Sys_error _ -> ());
        res
      in
      let exited n (status, _) = match status with Unix.WEXITED m -> m = n | _ -> false in
      let says substring (_, text) = String.is_substring text ~substring in
      let valid_manual =
        run
          {dune|(executable
 (name stall)
 (modules stall)
 (libraries gpu_recovery))
(rule
 (alias manual-stall)
 (deps (alias runtest-gate) stall.expected ocannl_config (env_var OCANNL_BACKEND))
 (action (no-infer (progn (with-stdout-to stall.actual (run %{dep:stall.exe})) (diff stall.expected stall.actual)))))
|dune}
      in
      let manual_in_slow =
        run
          {dune|(executable
 (name stall)
 (modules stall)
 (libraries gpu_recovery))
(rule
 (alias manual-stall)
 (deps (alias runtest-gate) stall.expected ocannl_config (env_var OCANNL_BACKEND))
 (action (no-infer (progn (with-stdout-to stall.actual (run %{dep:stall.exe})) (diff stall.expected stall.actual)))))
(alias
 (name slow)
 (deps (alias runtest-gate) (alias manual-stall)))
|dune}
      in
      let stall_in_slow =
        run
          {dune|(executable
 (name stall)
 (modules stall)
 (libraries gpu_recovery))
(rule
 (alias slow-stall)
 (deps (alias runtest-gate) stall.expected ocannl_config (env_var OCANNL_BACKEND))
 (action (no-infer (progn (with-stdout-to stall.actual (run %{dep:stall.exe})) (diff stall.expected stall.actual)))))
(alias
 (name slow)
 (deps (alias runtest-gate) (alias slow-stall)))
|dune}
      in
      let stall_as_test =
        run
          {dune|(test
 (name stall)
 (modules stall)
 (deps ocannl_config (env_var OCANNL_BACKEND))
 (libraries gpu_recovery))
|dune}
      in
      let manual_in_train =
        run
          {dune|(executable
 (name stall)
 (modules stall))
(rule
 (alias manual-stall)
 (deps (alias runtest-gate) stall.expected ocannl_config (env_var OCANNL_BACKEND))
 (action (no-infer (progn (with-stdout-to stall.actual (run %{dep:stall.exe})) (diff stall.expected stall.actual)))))
(alias
 (name train)
 (deps (alias runtest-gate) (alias manual-stall)))
|dune}
      in
      let manual_in_file_dep =
        run
          {dune|(executable
 (name stall)
 (modules stall)
 (libraries gpu_recovery))
(rule
 (alias manual-stall)
 (deps (alias runtest-gate) stall.expected ocannl_config (env_var OCANNL_BACKEND))
 (action (no-infer (progn (with-stdout-to stall.actual (run %{dep:stall.exe})) (diff stall.expected stall.actual)))))
(rule
 (target produced.actual)
 (deps (alias manual-stall) ocannl_config)
 (action (with-stdout-to %{target} (echo "ok"))))
(rule
 ; ocannl-backend: none -- diff rule reading produced.actual.
 (alias runtest-produced)
 (deps (alias runtest-gate) produced.expected ocannl_config)
 (action (diff produced.expected %{dep:produced.actual})))
(alias
 (name runtest)
 (deps (alias runtest-produced)))
|dune}
      in
      let manual_in_slow_alias_rec =
        run
          {dune|(executable
 (name stall)
 (modules stall)
 (libraries gpu_recovery))
(rule
 (alias manual-stall)
 (deps (alias runtest-gate) stall.expected ocannl_config (env_var OCANNL_BACKEND))
 (action (no-infer (progn (with-stdout-to stall.actual (run %{dep:stall.exe})) (diff stall.expected stall.actual)))))
(alias
 (name slow)
 (deps (alias runtest-gate) (alias_rec manual-stall)))
|dune}
      in
      let stall_in_custom_test_action =
        run
          {dune|(executable
 (name stall)
 (modules stall)
 (libraries gpu_recovery))
(test
 (name wrapper)
 (modules wrapper)
 (deps ocannl_config (env_var OCANNL_BACKEND))
 (action (run %{dep:stall.exe})))
|dune}
      in
      let stall_cross_file_runner =
        run
          ~extra_files:
            [
              ( "other/dune",
                {dune|(rule
 ; ocannl-backend: none -- synthetic gate.
 (alias runtest-gate)
 (deps ocannl_config (universe))
 (action (run %{dep:../t/gate.exe})))
(alias
 (name runtest)
 (deps (alias runtest-gate)))
(rule
 (alias train-other)
 (deps (alias runtest-gate) other.expected ocannl_config (env_var OCANNL_BACKEND))
 (action (no-infer (progn (with-stdout-to other.actual (run %{dep:../t/stall.exe})) (diff other.expected other.actual)))))
(alias
 (name train)
 (deps (alias runtest-gate) (alias train-other)))
|dune}
              );
            ]
          {dune|(executable
 (name stall)
 (modules stall)
 (libraries gpu_recovery))
|dune}
      in
      let manual_inferred_target =
        run
          {dune|(executable
 (name stall)
 (modules stall))
(rule
 (alias manual-stall)
 (deps (alias runtest-gate) stall.expected ocannl_config (env_var OCANNL_BACKEND))
 (action (progn (with-stdout-to stall.actual (run %{dep:stall.exe})) (diff stall.expected stall.actual))))
|dune}
      in
      let manual_explicit_target =
        run
          {dune|(executable
 (name stall)
 (modules stall)
 (libraries gpu_recovery))
(rule
 (alias manual-stall)
 (target stall.actual)
 (deps (alias runtest-gate) ocannl_config (env_var OCANNL_BACKEND))
 (action (no-infer (with-stdout-to %{target} (run %{dep:stall.exe})))))
|dune}
      in
      let checks =
        [
          ( "a hand-run manual-* golden diff running a gpu_recovery executable outside every \
             aggregate passes",
            false,
            exited 0 valid_manual,
            valid_manual );
          ( "depending on a manual-* alias from slow is refused",
            true,
            exited 1 manual_in_slow
            && says "depends on hand-run alias `manual-stall`" manual_in_slow,
            manual_in_slow );
          ( "running a gpu_recovery stall executable on slow-* in slow is refused",
            true,
            exited 1 stall_in_slow
            && says
                 "runs real-stall executable `t/stall.exe` (linking `gpu_recovery`) outside an \
                  exclusively `manual-*`, target-free `(rule)`"
                 stall_in_slow,
            stall_in_slow );
          ( "declaring a gpu_recovery stall test as a (test) stanza on runtest is refused",
            true,
            exited 1 stall_as_test
            && says "declares `stall` as a (test) stanza linking `gpu_recovery`" stall_as_test,
            stall_as_test );
          ( "a manual-* rule without no-infer over with-stdout-to is refused as target-inferring",
            true,
            exited 1 manual_inferred_target
            && says "attaches `manual-stall` to a rule that declares or may infer targets"
                 manual_inferred_target,
            manual_inferred_target );
          ( "depending on a manual-* alias from train is refused",
            false,
            exited 1 manual_in_train
            && says "depends on hand-run alias `manual-stall`" manual_in_train,
            manual_in_train );
          ( "depending on a manual-* alias from a file-producing rule is refused",
            false,
            exited 1 manual_in_file_dep
            && says "depends on hand-run alias `manual-stall`" manual_in_file_dep,
            manual_in_file_dep );
          ( "depending on a manual-* alias through alias_rec in slow is refused",
            false,
            exited 1 manual_in_slow_alias_rec
            && says "depends on hand-run alias `manual-stall`" manual_in_slow_alias_rec,
            manual_in_slow_alias_rec );
          ( "running a gpu_recovery stall executable from a custom (test) action on runtest is \
             refused",
            false,
            exited 1 stall_in_custom_test_action
            && says
                 "runs real-stall executable `t/stall.exe` (linking `gpu_recovery`) outside an \
                  exclusively `manual-*`, target-free `(rule)`"
                 stall_in_custom_test_action,
            stall_in_custom_test_action );
          ( "running a gpu_recovery stall executable from another directory's dune file is refused",
            false,
            exited 1 stall_cross_file_runner
            && says
                 "runs real-stall executable `t/stall.exe` (linking `gpu_recovery`) outside an \
                  exclusively `manual-*`, target-free `(rule)`"
                 stall_cross_file_runner,
            stall_cross_file_runner );
          ( "a manual-* rule declaring an explicit target is refused",
            false,
            exited 1 manual_explicit_target
            && says "attaches `manual-stall` to a rule that declares or may infer targets"
                 manual_explicit_target
            && says
                 "runs real-stall executable `t/stall.exe` (linking `gpu_recovery`) outside an \
                  exclusively `manual-*`, target-free `(rule)`"
                 manual_explicit_target,
            manual_explicit_target );
        ]
      in
      printf
        "\nSynthetic controls: hand-run `manual-*` aliases and `gpu_recovery` stall isolation.\n";
      List.iter checks ~f:(fun (label, has_evidence, ok, ((status, text) as res)) ->
          if not ok then
            eprintf "manual-isolation control (%s) %s:\n%s\n" label (describe_status status) text;
          if has_evidence then attribute ~offer:false label [ res ];
          Verdict.p label ok))

let () =
  match Array.to_list argv with
  | _ :: [ "--control" ] ->
      per_directory_control ();
      refusal_control ();
      control ();
      credential_control ();
      floor_control ();
      lifecycle_contract_control ();
      family_control ();
      policy_family_control ();
      inline_alias_control ();
      search_control ();
      ambient_gate_control ();
      repository_inventory_control ();
      gateless_scope_control ();
      module_reads_control ();
      malformed_tree_control ();
      verdict_capture_control ();
      select_arm_control ();
      backend_default_marker_control ();
      manual_isolation_control ();
      (* Dune's repository-wide rule hands the same source to [main] as [./env_var_deps.ml] after a
         full build has materialized the local build-tree copy. Exercise that spelling here too: the
         manifest identity is repository-relative even when the file used to extract the diagnostics
         is local to the action's cwd. *)
      Refusal_manifest.print "./env_var_deps.ml"
  | _ -> main ()
