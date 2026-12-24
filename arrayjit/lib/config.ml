(* Startup order is observable on stderr. Reject misspelled environment variables before the early
   logging decision, read the file before selecting a profile, then set the initial log level before
   the artifact settings and debug runtime are initialized. Utils restores the remaining settings
   and checks unknown arguments last. *)
open Base

type settings = {
  mutable log_level : int;
  mutable debug_log_from_routines : bool;
      (** If the [debug_log_from_routines] flag is true _and_ the flag [log_level > 1], backends
          should generate code (e.g. fprintf statements) to log the execution, and arrange for the
          logs to be emitted via ppx_minidebug. *)
  mutable output_debug_files_in_build_directory : bool;
      (** Writes compilation related files in the [build_files] subdirectory of the run directory
          (additional files, or files that would otherwise be in temp directory). When both
          [output_debug_files_in_build_directory = true] and [log_level > 1], compilation should
          also preserve debug and line information for runtime debugging. *)
  mutable fixed_state_for_init : int option;
  mutable print_decimals_precision : int;
      (** When rendering arrays etc., outputs this many decimal digits. *)
  mutable check_half_prec_constants_cutoff : float option;
      (** If given, generic code optimization should fail if a half precision FP16 constant exceeds
          the cutoff. *)
  mutable default_prng_variant : string;
      (** The default variant of threefry4x32 PRNG to use. Options: "crypto" (20 rounds) or "light"
          (2 rounds). Defaults to "light" for better performance. *)
  mutable large_models : bool;
      (** If true, use uint64 for indexing arithmetic. If false, use uint32 for indexing arithmetic.
          This affects all backends' kernel index parameters and local index variables, and gates
          the per-pool offset width (uint32 caps a pool at 4 GB; see the pool allocator). Decoupled
          in intent from element indexing within a single tensor, though both currently follow it.
      *)
}
[@@deriving sexp_of]

let settings =
  {
    log_level = 0;
    debug_log_from_routines = false;
    output_debug_files_in_build_directory = false;
    fixed_state_for_init = None;
    print_decimals_precision = 2;
    check_half_prec_constants_cutoff = Some (2. **. 14.);
    default_prng_variant = "light";
    large_models = false;
  }

let accessed_global_args = Hash_set.create (module String)
let str_nonempty ~f s = if String.is_empty s then None else Some (f s)
let pair a b = (a, b)

include Config_keys

(** Whether to print where each configuration setting comes from (commandline, environment, config
    file, or the hard-coded default). It gates the logging of the config-reading functions
    themselves, so it is bootstrapped directly rather than via {!get_global_arg}: the initial value
    only reflects the commandline and the environment, and the config file setting is applied once
    the config file is read. Can also be set programmatically, e.g. to trace configs a test reads.

    Opt-in (gh-ocannl-595): the trace is a debugging tool -- some eighty lines on a run that reads a
    config file -- and it shares stderr with the unknown-config-key warning, the one startup message
    that means the user made a mistake. Enabling it traces every key, without a second dependence on
    [log_level]: it says "tell me where the configuration came from", and answering that for one key
    is not a useful reading of it. *)
let log_config_sourcing = ref false

(** Whether to print every resolved setting to stderr as one JSON line (gh-ocannl-1566): the
    machine-readable sibling of {!log_config_sourcing}, carrying the same records {!resolved_config}
    returns, rendered by {!config_record_to_json}. Bootstrapped the same way, and opt-in for the
    same reason. *)
let log_config_json = ref false

(** The environment spelling of a config key: [OCANNL_] followed by the key in uppercase, and
    nothing else. The prefix is mandatory here (unlike on the commandline and in a config file) so
    that OCANNL does not read an unrelated tool's variable.

    ONE spelling (gh-ocannl-652). A lowercase [ocannl_<key>] used to be read as well, and won over
    the uppercase one besides -- which [test/operations/profiles/dune] had to document as a real
    precedence trap. It bought nothing anyone could name: no caller in this repository spelled a
    variable that way and no documentation recommended it, while every dune rule that has to declare
    the ambient variables it is invalidated by paid two lines per key, 228 of them, forever
    (gh-ocannl-628). The reserved namespaces this file introduced alongside them ([OCANNL_TOOL_...],
    [OCANNL_LOG_LEVEL_<MODULE>]) were uppercase-only from the start, for the same reason: uppercase
    is what the shell convention is unambiguous about.

    Dropping a spelling someone may have exported is a silent demotion, so the spellings this file
    no longer reads are not merely ignored: {!classify_env_var} reports one as
    {!Env_unread_spelling}, and the check at the foot of this file makes it FATAL when it names a
    known key. See {!unread_env_vars}.

    Dashes are not a spelling either: [ocannl-log_level] and its uppercase form were dropped in
    gh-ocannl-605, documented nowhere and used by nobody, while costing every such dune rule four
    spellings per key -- of which the natural-looking all-dashed [ocannl-log-level] was never one.
    Dashes remain idiomatic on the commandline, where {!cmdline_var_names} accepts them. *)
let env_var_name n = "OCANNL_" ^ String.uppercase n

(** The [ocannl]-prefixed environment namespaces that are deliberately NOT configuration, so that a
    name in one of them is never reported as a misspelt key (gh-ocannl-629).

    Two of them, and each is a namespace someone else reads:

    - [ocannl_tool_…] belongs to this repository's own tooling and test harnesses --
      [tools/sweep.sh]'s state directory, [tools/test-run.sh]'s time cap, the hardware hook in
      [test/operations/test_cpu_topology.ml]. None of them is a library setting, and every one of
      them is exported into the environment of processes that link OCANNL.
    - [ocannl_log_level_…] is read by ppx_minidebug at PREPROCESSING time: the per-module tracing
      gates, one [%%global_debug_log_level_from_env_var] at the top of [tensor/row.ml] and of its
      eighteen siblings. The name after the prefix is a module, not a setting, and it is consumed
      before this file's initialization exists to have an opinion.

    A reserved prefix rather than a list of exempt names: a list is a second place to update when a
    tool grows a variable, nothing forces the update, and the failure mode is a warning the reader
    cannot act on -- which trains people to ignore the warning that matters, the exact outcome
    gh-ocannl-595 was fixed to prevent. A prefix costs the tooling a rename once and nothing
    thereafter. *)
let env_var_reserved_prefixes = [ "ocannl_tool_"; "ocannl_log_level_" ]

(** Whether the platform resolves environment variable names case-insensitively. On Windows
    [ocannl_Log_level] and [OCANNL_LOG_LEVEL] are ONE variable, so a spelling this file would call
    unread there is in fact read, and reporting it would be wrong on that platform only.

    Native Windows only, NOT Cygwin (Codex P1 on PR #389): a Cygwin runtime sets [Sys.cygwin] rather
    than [Sys.win32], and its POSIX environment is case-SENSITIVE -- [getenv "OCANNL_BACKEND"] does
    not find [ocannl_backend] there. Folding case on that runtime would call the lowercase spelling
    read while {!read_env_var} found nothing, which is the silent demotion this whole check exists
    to prevent, delivered by the check itself. What matters is what the runtime's own [getenv] does,
    not whether the host kernel is Windows.

    The DEFAULT of a parameter, rather than the only answer (gh-ocannl-661). Baked in from
    [Sys.win32] at definition, it made the Windows reading of {!classify_env_var} unreachable on
    every other host: Linux and macOS CI could not execute that branch, so a change collapsing it
    stayed green on the ordinary PR path and surfaced days later on a scheduled Windows run -- which
    is how the dashed spellings came to be classified as read there in the first place. Every caller
    in this file still takes the platform's answer; what the parameter buys is that
    [test/operations/config_var_spellings] pins BOTH readings on EVERY host. *)
let env_names_case_insensitive = Stdlib.Sys.win32

(** What an environment variable name is, to OCANNL. The classification is shared by the startup
    warning at the foot of this file and by [test/operations/env_var_deps], which asks it of every
    [(env_var …)] a dune file declares -- so a name a rule tracks and a name a run warns about are
    decided by one function. *)
type env_var_class =
  | Env_not_addressed  (** not [ocannl]-prefixed: someone else's variable entirely *)
  | Env_reserved of string  (** in a reserved non-configuration namespace, named by its prefix *)
  | Env_config_key of string  (** a spelling {!read_env_var} reads, of that key *)
  | Env_unread_spelling of string
      (** a known key, spelled in a way nothing reads: dashed, or not fully uppercase where case
          matters. A configuration ERROR rather than a warning -- see {!unread_env_vars}. *)
  | Env_unread_reserved of string
      (** in a reserved namespace, in a casing its reader does not consult *)
  | Env_unknown_key of string  (** addressed to the configuration, naming no key *)

(** Which family a name is in, and then -- for both families alike -- whether THIS spelling of it is
    one its reader actually consults. The second question is the one that carries the feature: an
    unread spelling is invisible in exactly the way a typo is, and answering it for keys while
    waving reserved names through would suppress the warning precisely where the name looks most
    like it should work (Codex P2 on PR #371). Each family has its own reader, so each answers it
    its own way -- {!env_var_name} for a key, and uppercase for a reserved name, which is what the
    shell scripts and the [%%global_debug_log_level_from_env_var] arguments spell. Since
    gh-ocannl-652 those two answers are the same one: uppercase, everywhere under the prefix.

    Case, and only case, collapses on Windows: the environment folds [ocannl_backend] onto
    [OCANNL_BACKEND] there, so the same name is read on one platform and not the other. It does NOT
    fold punctuation -- [getenv "OCANNL_LOG_LEVEL"] finds nothing set as [ocannl-log_level] on any
    platform -- so {!same_env_name} compares the whole name rather than answering "true" to every
    candidate wherever the environment is case-insensitive (Codex P1 on PR #389). The earlier form
    classified every dashed spelling as read on Windows, which is where the dashed spellings this
    file's goldens lean on would have stopped being unread.

    A key's separators are normalized before the known-key lookup, and only for it:
    [OCANNL_PRINT-DECIMALS-PRECISION] names [print_decimals_precision] recognizably, so it is an
    unread SPELLING of a known key -- fatal, per {!unread_env_vars} -- rather than an unknown key
    that would warn and let the run continue on the default (Codex P2 on PR #389). The dashes are
    idiomatic on the commandline, where {!cmdline_var_names} reads exactly this shape, which is why
    someone writes one here. What the normalization does not do is make it a spelling: the canonical
    name it is compared against is still the undashed one. *)

(** Whether two environment variable names denote the same variable on this platform: case-folded
    where the environment is, and otherwise exactly. [case_insensitive] defaults to
    {!env_names_case_insensitive} and is passed explicitly only by the test that pins both readings
    on every host -- see there for why the platform's answer is not the only one reachable. *)
let same_env_name ?(case_insensitive = env_names_case_insensitive) a b =
  if case_insensitive then String.Caseless.equal a b else String.equal a b

let classify_env_var ?(case_insensitive = env_names_case_insensitive) name =
  let same_env_name = same_env_name ~case_insensitive in
  let lower = String.lowercase name in
  let addressed =
    List.find_map [ "ocannl_"; "ocannl-" ] ~f:(fun prefix -> String.chop_prefix lower ~prefix)
  in
  match addressed with
  | None -> Env_not_addressed
  | Some key -> (
      match
        List.find env_var_reserved_prefixes ~f:(fun prefix -> String.is_prefix lower ~prefix)
      with
      (* A reserved name has no canonical spelling of its own -- the module or tool after the prefix
         names it -- so the question is whether THIS name is the uppercase its reader spells.
         Vacuously yes on Windows, which is the right answer there. *)
      | Some prefix ->
          if same_env_name name (String.uppercase name) then Env_reserved prefix
          else Env_unread_reserved (String.uppercase prefix)
      | None -> (
          let known =
            List.find
              [ key; String.tr key ~target:'-' ~replacement:'_' ]
              ~f:(Set.mem known_config_keys)
          in
          match known with
          (* Reported under the name as written, the normalization having recognized nothing. *)
          | None -> Env_unknown_key key
          | Some key ->
              if same_env_name name (env_var_name key) then Env_config_key key
              else Env_unread_spelling key))

(** Whether the test suite's ambient record carries the variable [name] (gh-ocannl-1149): every name
    {!classify_env_var} addresses to the configuration -- a key, an unknown key, an unread spelling
    -- except [OCANNL_BACKEND], whose invalidation each dune stanza states itself, and the reserved
    tooling and tracing-gate namespaces. [test/config/ocannl_ambient_env.ml] writes the record from
    this answer and [test/operations/env_var_deps] refuses an [(env_var …)] declaration of a name it
    is [true] of, so the two cannot disagree on which variables a declaration would duplicate
    (gh-ocannl-1425). *)
let env_var_in_ambient_record ?case_insensitive name =
  match classify_env_var ?case_insensitive name with
  | Env_not_addressed | Env_reserved _ -> false
  | Env_config_key "backend" -> false
  | Env_config_key _ | Env_unknown_key _ | Env_unread_spelling _ | Env_unread_reserved _ -> true

(* The names of this process's environment variables holding a non-empty value, sorted and
   deduplicated: an empty value counts as unset at every source. A binding with no [=] at all is
   listed under [~bare:true] as a name of its own. *)
let nonempty_env_var_names ~bare =
  Unix.environment () |> Array.to_list
  |> List.filter_map ~f:(fun binding ->
      match String.lsplit2 binding ~on:'=' with
      | Some (_, "") -> None
      | Some (name, _) -> Some name
      | None -> Option.some_if bare binding)
  |> List.dedup_and_sort ~compare:String.compare

(** Every environment variable that addresses OCANNL's configuration and that nothing reads: the
    name, whether it is fatal, and the reason, in the order the names sort.

    {b Fatal} for a known key spelled in a way nothing reads, and a warning for everything else
    (gh-ocannl-652). The distinction is whether a VALUE that was meant to decide something is being
    dropped: [ocannl_backend=cuda] names a real key, so somebody wrote it to choose a backend, and
    silently running on the default instead is the failure mode this whole check exists to prevent
    -- it is also what dropping the lowercase spelling would otherwise have inflicted on anyone who
    had exported one. A name that matches no key ([OCANNL_BACKEDN]) never decided anything to begin
    with, and a lowercase name in a reserved namespace belongs to a tool rather than to the
    configuration; both stay warnings, as they were.

    An EMPTY value is not reported at all, in either class: "" counts as unset at every source (see
    {!read_env_var}), a dune rule clears a variable by setting it empty, and a launcher expanding
    [$OCANNL_BACKEND] with nothing set must not thereby abort the run.

    Separate from the loop that consumes it (at the foot of this file) so that the walk is a value
    rather than an effect: what is reported is then a list something else -- a test, a tool refusing
    to run under a misconfigured environment -- can also ask for. Sorted so that a stream capturing
    the messages does not depend on the order the C library hands the environment over. *)
let unread_env_vars () =
  nonempty_env_var_names ~bare:true
  |> List.filter_map ~f:(fun name ->
      match classify_env_var name with
      | Env_not_addressed | Env_reserved _ | Env_config_key _ -> None
      | Env_unknown_key _ -> Some (name, false, "names no configuration key")
      | Env_unread_spelling key ->
          Some
            ( name,
              true,
              "is not a spelling OCANNL reads; the environment spelling of " ^ key ^ " is "
              ^ env_var_name key )
      | Env_unread_reserved prefix ->
          Some
            ( name,
              false,
              "is not a spelling anything reads; " ^ prefix ^ " names are read in uppercase only" ))

(* The same check on the other silent source (gh-ocannl-629). Of the three ways to set a
   configuration key, the environment was the one that said nothing about a mistake: a config file
   names the unknown key it holds (the warning at {!config_file_args}, which
   [test/operations/startup_streams] pins), the commandline warns just above, and
   `OCANNL_BACKEDN=cuda dune runtest` ran the whole suite on the default backend and reported
   success. It is also the source people reach for in CI and in one-off shell invocations, where a
   typo has no reviewer.

   Reading it costs one walk over the environment, and what makes the walk safe is
   {!env_var_reserved_prefixes}: without a namespace for the variables that are addressed to OCANNL
   without being configuration -- the tooling's, and ppx_minidebug's per-module gates -- this check
   would fire on every run of every OCANNL executable under `tools/sweep.sh`.

   Since gh-ocannl-652 the strongest case is fatal rather than merely reported, and the exit is here
   rather than inside {!unread_env_vars} so that the walk stays a value: every offending name is
   printed before the process ends, so one run fixes the whole environment instead of one variable
   per attempt. `Stdlib.exit` rather than an exception, this being the user's mistake and not a bug
   to hand a backtrace for -- the same shape as the fatal unknown profile name, whose `invalid_arg`
   predates the policy.

   Placed HERE, immediately after the walk it consumes and before every configuration-driven effect
   this file performs, rather than at the foot of the file where it started (Codex P2 on PR #389). A
   run that is going to abort must abort before it has DONE anything: the artifact cleanup (run at
   the first write since gh-ocannl-2570, at startup before it) deletes `log_files/` and
   `build_files/`, and it reads whether to do so through the ordinary config path -- so a rejected
   `ocannl_clean_up_build_files_on_startup=false` was ignored in favour of the default, the
   artifacts the user asked to keep were deleted, and only then did the run stop to say the spelling
   was wrong. The check needs nothing but the environment and the key set, so nothing forced it to
   be late. The commandline's unknown-argument warning stays at the foot: it is not fatal and
   destroys nothing, so its only cost is that the two warnings no longer share a neighbourhood in
   the output. *)
let () =
  let fatal = ref false in
  List.iter (unread_env_vars ()) ~f:(fun (name, is_fatal, reason) ->
      Stdio.eprintf "OCANNL %s: environment variable %S %s\n%!"
        (if is_fatal then "error" else "warning")
        name reason;
      fatal := !fatal || is_fatal);
  if !fatal then (
    Stdio.eprintf
      "OCANNL: aborting -- a configuration key set under a spelling nothing reads decides nothing, \
       and continuing would run on the default as if it had never been set\n\
       %!";
    Stdlib.exit 1)

(** The commandline spellings of a config key, up to the value separator: the [ocannl_]-qualified
    ones -- then, unless [qualified_only], the prefix-free ones.

    Every spelling carries a leading dash, one or two. A bare [ocannl_log_level=1] used to be read
    as well, and gh-ocannl-605 dropped it (Codex P2 on PR #363): a bare argument is a host
    application's positional, and an OCANNL-linked tool taking a path -- [ocannl_config] is the
    obvious one -- was one key name away from having it eaten. It also left the unknown-argument
    warning with a spelling it could not diagnose, since a bare argument is exactly what it must NOT
    claim to know about.

    The dashing is two independent choices, not one per separator: the prefix separator dashes on
    its own, and the key's own separators dash TOGETHER. For [log_level] that is [ocannl_log_level],
    [ocannl_log-level], [ocannl-log_level] and [ocannl-log-level] (each in lowercase and in
    uppercase, each with one leading dash or two). A key dashed halfway
    ([ocannl-print_decimals-precision]) is not a spelling -- and, since {!cmdline_var_prefixes} is
    also what the unknown-argument warning matches, it is reported as unknown rather than silently
    ignored, which is what makes the narrower contract safe to have (Codex P2 on PR #363).
    Enumerating every separator independently is the alternative, at 2^separators spellings per key;
    nothing asked for it.

    [qualified_only] exists because OCANNL is a library: it scans the host executable's [Sys.argv],
    so a prefix-free key claims an application's own option of that name. That is tolerable for keys
    nobody else would spell ([--virtualize_max_visits]) and not for [--profile], which is a common
    application flag and which OCANNL treats as fatal when it does not name a known bundle -- a host
    passing [--profile=prod] would die during module initialization (Codex P2 on PR #291). *)
let cmdline_var_names ?(qualified_only = false) n =
  let n_dash = String.tr ~target:'_' ~replacement:'-' n in
  let keys = if String.equal n n_dash then [ n ] else [ n; n_dash ] in
  (* Prefixed commandline variants first (backward compat), then prefix-free. *)
  let qualified =
    List.concat_map [ "ocannl_"; "ocannl-" ] ~f:(fun prefix ->
        List.concat_map keys ~f:(fun k ->
            let name = prefix ^ k in
            List.concat_map [ name; String.uppercase name ] ~f:(fun n -> [ "-" ^ n; "--" ^ n ])))
  in
  let unqualified =
    if qualified_only then [] else List.concat_map keys ~f:(fun k -> [ "--" ^ k; "-" ^ k ])
  in
  qualified @ unqualified

(** Candidate prefixes for an argument setting [n]: a spelling from {!cmdline_var_names} followed by
    [_], [-], [=] or nothing. {!cmdline_arg_value} decides whether a candidate belongs to [n] or to
    a longer registered key before taking the remainder as its value. *)
let cmdline_var_prefixes ?qualified_only n =
  List.concat_map (cmdline_var_names ?qualified_only n) ~f:(fun n ->
      [ n ^ "_"; n ^ "-"; n ^ "="; n ])

(* Keys whose prefix-free command-line spellings are never claimed: common application flags a host
   executable is likely to own ({!cmdline_var_names}' [qualified_only] doc; Codex P2 on PR #291).
   The single source of the policy — {!read_cmdline_var}'s default and {!cmdline_arg_is_config_key}
   both derive from it, so a spelling the resolver would ignore is never mistaken for a claimed
   argument (gh-ocannl-578). *)
let qualified_only_config_keys = Set.of_list (module String) [ "profile" ]

(** Read one argument for [n]. A longer registered key owns its spelling, even when the shorter key
    could interpret its suffix as a value separated by [_], [-], or nothing. [=] ends the name
    unambiguously. Unregistered suffixes retain the legacy value grammar.

    This is the single source of truth for reading an argument's value. For registered keys under
    their default qualification policy, the unknown-argument classifier uses the union of
    {!cmdline_var_prefixes}: ownership cannot change that union, because an argument a shorter key
    gives up is still claimed by its longest registered extension. Both paths use the same spelling
    table, so they cannot disagree about whether an argument is read. *)
let cmdline_arg_value ?qualified_only n =
  let qualified_only =
    Option.value qualified_only ~default:(Set.mem qualified_only_config_keys n)
  in
  let normalized = String.tr n ~target:'-' ~replacement:'_' in
  let longer_names =
    Set.to_list known_config_keys
    |> List.filter ~f:(fun key ->
        String.length key > String.length normalized && String.is_prefix key ~prefix:normalized)
    |> List.concat_map ~f:(fun key ->
        cmdline_var_names ~qualified_only:(Set.mem qualified_only_config_keys key) key)
  in
  let prefixes = cmdline_var_prefixes ~qualified_only n in
  fun arg ->
    if List.exists longer_names ~f:(fun longer -> String.is_prefix arg ~prefix:longer) then None
    else List.find_map prefixes ~f:(fun prefix -> String.chop_prefix arg ~prefix)

(** The commandline sublevel of {!get_global_arg}: returns the setting's value and the [Sys.argv]
    element it came from. Pure -- the sourcing log lives at the resolution seam, which is the only
    place that knows which sublevel actually won.

    [qualified_only] defaults per key from {!qualified_only_config_keys}, so a caller need not
    remember which keys renounce their prefix-free spellings. The first argument for that exact key
    wins, independent of arguments for longer registered keys. *)
let read_cmdline_var ?qualified_only n =
  let value_of_arg = cmdline_arg_value ?qualified_only n in
  Array.find_map Stdlib.Sys.argv ~f:(fun arg ->
      Option.map (value_of_arg arg) ~f:(fun value -> (value, arg)))

(** Whether a raw command-line argument addresses a known configuration key under {e any} spelling
    {!read_cmdline_var} accepts — prefixed or prefix-free, dashed or underscored, any separator. For
    executables that parse their own flags (tools/): such an argument belongs to the config
    machinery and should be passed over rather than rejected as unknown, while an argument matching
    no known key under any spelling can still be flagged as a probable typo. *)
let cmdline_arg_is_config_key arg =
  Set.exists known_config_keys ~f:(fun k ->
      let qualified_only = Set.mem qualified_only_config_keys k in
      List.exists (cmdline_var_prefixes ~qualified_only k) ~f:(fun prefix ->
          String.is_prefix arg ~prefix))

(** The environment sublevel of {!get_global_arg}: returns the setting's value and the variable it
    came from. An empty value counts as unset. *)
let read_env_var n =
  let env_n = env_var_name n in
  match Option.(join @@ map (Stdlib.Sys.getenv_opt env_n) ~f:(str_nonempty ~f:(pair env_n))) with
  | None | Some (_, "") -> None
  | Some (env_n, result) -> Some (result, env_n)

(** The source levels a setting can come from, in decreasing priority. Each level splits into two
    sublevels: the keys stated explicitly at that level, then the payload of a profile {e picked} at
    that level -- so a specific setting always beats an aggregate one of equal immediacy, and a
    profile named on the commandline still overrides an exhaustive config file. *)
type config_level = Cmdline_level | Env_level | Config_file_level [@@deriving equal]

let describe_config_level = function
  | Cmdline_level -> "the commandline"
  | Env_level -> "the environment"
  | Config_file_level -> "the config file"

(** Where {!get_global_arg} found a value; reported by the [log_config_sourcing] trace. *)
type config_source =
  | From_in_process
      (** stated by {!state_config}, above every other source (gh-ocannl-2354) -- a test's own
          statement of the configuration it tests *)
  | From_cmdline of string  (** the matching [Sys.argv] element *)
  | From_env of string  (** the matching environment variable *)
  | From_config_file
  | From_profile of config_level * string  (** the level that picked the profile, and its name *)
  | From_default
[@@deriving equal]

(** A short provenance tag, e.g. ["profile 'reproducible' via the commandline"]. *)
let config_source_label = function
  | From_in_process -> "in-process statement"
  | From_cmdline _ -> "commandline"
  | From_env _ -> "environment"
  | From_config_file -> "config file"
  | From_profile (level, name) ->
      Printf.sprintf "profile '%s' via %s" name (describe_config_level level)
  | From_default -> "default"

let describe_config_source ~value ~default = function
  | From_in_process -> Printf.sprintf "Found %s, stated in process (Utils.state_config)" value
  | From_cmdline arg -> Printf.sprintf "Found %s, commandline %s" value arg
  | From_env var -> Printf.sprintf "Found %s, environment %s" value var
  | From_config_file -> Printf.sprintf "Found %s, in the config file" value
  | From_profile (level, name) ->
      Printf.sprintf "Found %s, in the profile %S picked via %s" value name
        (describe_config_level level)
  | From_default -> Printf.sprintf "Not found, using default %s" default

(** The precedence walk, factored out of {!get_global_arg} so it can be exercised on synthetic
    sources (see test/operations/config_profiles.ml). The lookups are pure; logging happens at the
    call site, which is the only place that knows which sublevel won. *)
let resolve_config_value ~cmdline ~env ~file ~profile ~default ~arg_name =
  let from_profile level =
    match profile with
    | Some (l, name, lookup) when equal_config_level l level ->
        Option.map (lookup arg_name) ~f:(fun v -> (v, From_profile (level, name)))
    | _ -> None
  in
  let sublevels =
    [
      (fun () -> Option.map (cmdline arg_name) ~f:(fun (v, arg) -> (v, From_cmdline arg)));
      (fun () -> from_profile Cmdline_level);
      (fun () -> Option.map (env arg_name) ~f:(fun (v, var) -> (v, From_env var)));
      (fun () -> from_profile Env_level);
      (fun () -> Option.map (file arg_name) ~f:(fun v -> (v, From_config_file)));
      (fun () -> from_profile Config_file_level);
    ]
  in
  Option.value (List.find_map sublevels ~f:(fun f -> f ())) ~default:(default, From_default)

(** Bootstrap resolution uses the ordinary precedence walk, with no profile and, until the file
    exists, no file source. Keep the returned provenance for the deferred startup trace. *)
let resolve_bootstrap_config ?(file = fun _ -> None) ~default ~arg_name () =
  resolve_config_value ~cmdline:read_cmdline_var ~env:read_env_var ~file ~profile:None ~default
    ~arg_name

let no_config_file_resolution =
  resolve_bootstrap_config ~default:"false" ~arg_name:"no_config_file" ()

(* Originally from the library core.filename_base. *)
let filename_parts filename =
  let rec loop acc filename =
    match (Stdlib.Filename.dirname filename, Stdlib.Filename.basename filename) with
    | ("." as base), "." -> base :: acc
    | ("/" as base), "/" -> base :: acc
    | disk, base when String.is_suffix disk ~suffix:":\\" -> disk :: base :: acc
    | rest, dir -> loop (dir :: acc) rest
  in
  loop [] filename

(* Originally from the library core.filename_base. *)
let filename_of_parts = function
  | [] -> invalid_arg "Utils.filename_of_parts: empty parts list"
  | root :: rest -> List.fold rest ~init:root ~f:Stdlib.Filename.concat

let early_log_config_sourcing_resolution =
  resolve_bootstrap_config ~default:"false" ~arg_name:"log_config_sourcing" ()

let () =
  log_config_sourcing :=
    bool_of_config_string ~arg_name:"log_config_sourcing" (fst early_log_config_sourcing_resolution);
  log_config_json :=
    bool_of_config_string ~arg_name:"log_config_json"
      (fst (resolve_bootstrap_config ~default:"false" ~arg_name:"log_config_json" ()))

(** Parses the [ocannl_config] syntax: one [key=value] per line, [#] and [~~] lines are comments,
    empty values mean "unset", the [ocannl_] key prefix is optional and keys are case-insensitive.
    Shared by the config file and by the embedded profile payloads (which are literally partial
    config files); [source] names the origin in error messages. *)
let parse_config_lines ~source lines =
  lines
  |> List.filter ~f:(fun l ->
      not (String.is_prefix ~prefix:"~~" l || String.is_prefix ~prefix:"#" l))
  |> List.map ~f:(String.split ~on:'=')
  |> List.filter_map ~f:(function
    | [] -> None
    | [ s ] when String.is_empty (String.strip s) -> None
    | key :: [ v ] ->
        let key =
          String.(lowercase @@ strip ~drop:(fun c -> equal_char '-' c || equal_char ' ' c) key)
        in
        let key =
          if String.is_prefix key ~prefix:"ocannl" then
            String.drop_prefix key 6 |> String.strip ~drop:(equal_char '_')
          else key
        in
        str_nonempty ~f:(pair key) v
    | l ->
        failwith @@ "OCANNL: invalid syntax in " ^ source
        ^ ", should have a single '=' on each non-empty line, found: " ^ String.concat l)

let config_table_of_lines ~source lines =
  match Hashtbl.of_alist (module String) (parse_config_lines ~source lines) with
  | `Ok h -> h
  | `Duplicate_key key -> failwith @@ "OCANNL: duplicate key in " ^ source ^ ": " ^ key

(* [config_file_args] stays out of [utils.mli]: an ambient [OCANNL_<KEY>] outranks this table, so a
   program that wrote its setting here would run under the caller's value instead (gh-ocannl-2354);
   it states configuration with {!state_config}. *)
let config_file_args, config_file_path, suppress_welcome_message_resolution =
  let early_suppression =
    resolve_bootstrap_config ~default:"false" ~arg_name:"suppress_welcome_message" ()
  in
  let suppress_welcome_message () = Bool.of_string (fst early_suppression) in
  match fst no_config_file_resolution with
  | "false" ->
      let read = Stdio.In_channel.read_lines in
      let fname, config_lines =
        let rev_dirs = List.rev @@ filename_parts @@ Stdlib.Sys.getcwd () in
        let rec find_up = function
          | [] ->
              if not (suppress_welcome_message ()) then
                Stdio.eprintf
                  "\nWelcome to OCANNL! No ocannl_config file found along current path.\n%!";
              ("", [])
          | _ :: tl as rev_dirs -> (
              let fname = filename_of_parts (List.rev @@ ("ocannl_config" :: rev_dirs)) in
              try (fname, read fname) with Sys_error _ -> find_up tl)
        in
        find_up rev_dirs
      in
      let result = config_table_of_lines ~source:("the config file " ^ fname) config_lines in
      if String.length fname > 0 then
        Hashtbl.iter_keys result ~f:(fun key ->
            if not (Set.mem known_config_keys key) then
              Stdio.eprintf "OCANNL warning: unknown config key %S in %s\n%!" key fname);
      let suppression =
        resolve_bootstrap_config ~file:(Hashtbl.find result) ~default:"false"
          ~arg_name:"suppress_welcome_message" ()
      in
      if String.length fname > 0 && not (Bool.of_string (fst suppression)) then
        Stdio.eprintf "\nWelcome to OCANNL! Reading configuration defaults from %s.\n%!" fname;
      (result, fname, suppression)
  | _ ->
      if not (suppress_welcome_message ()) then
        Stdio.eprintf "\nWelcome to OCANNL! Configuration defaults file is disabled.\n%!";
      (Hashtbl.create (module String), "", early_suppression)

let log_config_sourcing_resolution =
  resolve_bootstrap_config ~file:(Hashtbl.find config_file_args) ~default:"false"
    ~arg_name:"log_config_sourcing" ()

let log_config_json_resolution =
  resolve_bootstrap_config ~file:(Hashtbl.find config_file_args) ~default:"false"
    ~arg_name:"log_config_json" ()

let () =
  log_config_sourcing :=
    bool_of_config_string ~arg_name:"log_config_sourcing" (fst log_config_sourcing_resolution);
  log_config_json :=
    bool_of_config_string ~arg_name:"log_config_json" (fst log_config_json_resolution)

(** {2 Configuration profiles (gh-ocannl-559)} *)

(** The keys a profile payload may not set: they are read before profiles are resolved (or would
    make the resolution recursive). *)
let profile_ineligible_keys =
  Set.of_list
    (module String)
    [
      "profile";
      "no_config_file";
      "log_config_sourcing";
      "log_config_json";
      "suppress_welcome_message";
    ]

(** {2 In-process statements (gh-ocannl-2354)} *)

let eager_config_keys = List.fold Eager_config_keys.keys ~init:profile_ineligible_keys ~f:Set.add

(* What a program states about its own configuration, above every source a run is given. The
   config-file table sits below the environment, so a test that wrote its setting there ran under
   the caller's [OCANNL_<KEY>] whenever one was exported -- the recipe AGENTS.md gives for a one-off
   configuration change -- and nothing said so. A statement here outranks the environment and every
   profile; a commandline argument contradicting it is refused at the statement, so the value stated
   is the value read, or the program stops naming the key. *)
let stated_config_args : (string, string) Hashtbl.t = Hashtbl.create (module String)

(* gh-ocannl-2748: any domain may read configuration (concurrent device opens of distinct ordinals,
   multi-domain callers of [Context]), and [read_defaults] and [accessed_global_args] are
   process-global [Base] tables, which are not safe to mutate from two domains. Nor is
   [stated_config_args]: every lookup reads it, and a statement may be made, withdrawn or scoped
   while another domain reads (gh-ocannl-2817), so its reads and writes all hold this lock too --
   the writes for the table update alone, never around a scoped statement's body, which reads
   configuration itself and would wait on the lock it holds. One lock spans the whole lookup, so a
   key's first-default check-and-set refuses exactly the later disagreeing read, and its sourcing
   trace prints once, with its two lines together. The lock is taken before
   [record_config_resolution]'s own, never the other way round, and nothing under it reads
   configuration back. *)
let global_args_lock = Stdlib.Mutex.create ()

(* gh-ocannl-2919: monotonic counter for tracked mutations of cache-identity-reaching settings
   ([Code_borne | Keyed _] in [stated_config_args], plus [Ir.Numerics.set_policy]). Both reads and
   mutation+increment commits hold [global_args_lock] so no domain observes a completed write paired
   with the old generation or starts an operation between an increment and its write. *)
let settings_generation_counter = ref 0

let key_affects_regime key =
  match classify_config_key key with
  | Some ((Code_borne | Keyed _), _) -> true
  | Some ((Aggregate | Search_shaping | Placement_shaping | Untimed_model | Execution_neutral), _)
  | None ->
      false

let settings_generation () =
  Stdlib.Mutex.protect global_args_lock (fun () -> !settings_generation_counter)

let with_settings_mutation f =
  Stdlib.Mutex.protect global_args_lock (fun () ->
      let result = f () in
      Int.incr settings_generation_counter;
      result)

exception Settings_changed of { operation : string; started_at : int; observed_at : int }

let () =
  Stdlib.Printexc.register_printer (function
    | Settings_changed { operation; started_at; observed_at } ->
        Some
          (Printf.sprintf
             "OCANNL: %s refused because regime-affecting settings changed during the operation \
              (generation %d -> %d; gh-ocannl-2919)"
             operation started_at observed_at)
    | _ -> None)

(* [stated_config_args]'s lookup and update helpers, for callers already holding
   [global_args_lock]. *)
let find_stated key = Hashtbl.find stated_config_args key
let stated_config key = Stdlib.Mutex.protect global_args_lock (fun () -> find_stated key)

let apply_stated_config_locked ~key next =
  let prev = find_stated key in
  if not (Option.equal String.equal prev next) then (
    (match next with
    | Some data -> Hashtbl.set stated_config_args ~key ~data
    | None -> Hashtbl.remove stated_config_args key);
    if key_affects_regime key then Int.incr settings_generation_counter)

let state_config ~key ~data =
  (* The reads look a key up as it is registered: lowercase letters, digits and underscores, without
     the [ocannl_] prefix. A statement under any other spelling would state nothing, silently. *)
  let read_spelling c = Char.is_lowercase c || Char.is_digit c || Char.equal c '_' in
  if
    String.is_empty key
    || (not (String.for_all key ~f:read_spelling))
    || String.is_prefix key ~prefix:"ocannl_"
  then
    invalid_arg
      (Printf.sprintf
         "OCANNL: Utils.state_config ~key:%S: a key is stated as the reads look it up -- lowercase \
          letters, digits and underscores, without the ocannl_ prefix"
         key);
  if not (Set.mem known_config_keys key) then
    invalid_arg
      (Printf.sprintf
         "OCANNL: Utils.state_config ~key:%S: no such configuration key is registered \
          (Utils.known_config_keys), so no read looks it up and the statement would change nothing"
         key);
  if Set.mem eager_config_keys key then
    invalid_arg
      (Printf.sprintf
         "OCANNL: Utils.state_config ~key:%S: this key is a startup setting and cannot be stated \
          in process. Set it on the command line, in the environment, or in ocannl_config where \
          supported. To change a field of Utils.settings in process, assign the field directly."
         key);
  Option.iter (read_cmdline_var key) ~f:(fun (value, arg) ->
      if not (String.equal value data) then
        invalid_arg
          (Printf.sprintf
             "OCANNL: Utils.state_config ~key:%S ~data:%S contradicts the commandline argument %s: \
              a program's statement of its configuration and its commandline must agree \
              (gh-ocannl-2354)"
             key data arg));
  Stdlib.Mutex.protect global_args_lock (fun () -> apply_stated_config_locked ~key (Some data))

let unstate_config key =
  Stdlib.Mutex.protect global_args_lock (fun () -> apply_stated_config_locked ~key None)

let with_stated_config settings f =
  let saved =
    Stdlib.Mutex.protect global_args_lock (fun () ->
        List.map settings ~f:(fun (key, _) -> (key, find_stated key)))
  in
  Exn.protect
    ~f:(fun () ->
      List.iter settings ~f:(fun (key, data) -> state_config ~key ~data);
      f ())
    ~finally:(fun () ->
      Stdlib.Mutex.protect global_args_lock (fun () ->
          List.iter (List.rev saved) ~f:(fun (key, prior) -> apply_stated_config_locked ~key prior)))

let parse_profile_payload ~name text =
  let source = Printf.sprintf "the built-in profile %S" name in
  let table = config_table_of_lines ~source (String.split_lines text) in
  Hashtbl.iter_keys table ~f:(fun key ->
      if Set.mem profile_ineligible_keys key then
        failwith @@ "OCANNL: " ^ source ^ " sets the key " ^ key
        ^ ", which is resolved before profiles are"
      else if not (Set.mem known_config_keys key) then
        failwith @@ "OCANNL: " ^ source ^ " sets the unknown config key " ^ key);
  table

(** Pick a normalized profile name through ordinary source precedence, without consulting a profile
    payload recursively. *)
let resolve_profile_selection ~cmdline ~env ~file =
  (* Normalize independently BEFORE resolving: an empty commandline profile must fall through to the
     environment or file, including when it was expanded from an unset shell variable. *)
  let normalize name = str_nonempty ~f:Fn.id (String.lowercase (String.strip name)) in
  let normalize_tagged lookup key =
    Option.bind (lookup key) ~f:(fun (value, tag) ->
        Option.map (normalize value) ~f:(fun value -> (value, tag)))
  in
  resolve_config_value ~cmdline:(normalize_tagged cmdline) ~env:(normalize_tagged env)
    ~file:(fun key -> Option.bind (file key) ~f:normalize)
    ~profile:None ~default:"" ~arg_name:"profile"

let profile_selection =
  resolve_profile_selection ~cmdline:read_cmdline_var ~env:read_env_var
    ~file:(Hashtbl.find config_file_args)

(** The profile picked for this run, if any: its level, name, and parsed payload. *)
let active_profile =
  let name, source = profile_selection in
  let picked =
    match source with
    | From_cmdline _ -> Some (Cmdline_level, name)
    | From_env _ -> Some (Env_level, name)
    | From_config_file -> Some (Config_file_level, name)
    | From_default -> None
    | From_in_process -> assert false (* Profile selection never consults a statement. *)
    | From_profile _ -> assert false (* Profile selection never consults a payload. *)
  in
  Option.map picked ~f:(fun (level, name) ->
      match List.Assoc.find profile_payloads name ~equal:String.equal with
      | None ->
          invalid_arg @@ "OCANNL: unknown ocannl_profile " ^ name ^ " (picked via "
          ^ describe_config_level level ^ "); known profiles: "
          ^ String.concat ~sep:", " (List.map profile_payloads ~f:fst)
      | Some text ->
          if !log_config_sourcing then
            Stdio.eprintf "\nOCANNL: using the configuration profile %S, picked via %s.\n%!" name
              (describe_config_level level);
          (level, name, parse_profile_payload ~name text))

(** {2 Resolved-configuration records (gh-ocannl-1566)} *)

type config_record = { key : string; value : string; source : config_source }
(** One resolution of one setting: the key, the raw string the precedence walk settled on (before a
    typed getter canonicalizes or refuses it), and where it came from. *)

(** A JSON string literal: the double quote, the backslash and the control characters below 0x20
    escaped, every other byte as it is (so UTF-8 passes intact). The same escaping as
    [Bench_out.json_string]. *)
let json_string_literal text =
  let buf = Buffer.create (String.length text + 10) in
  Buffer.add_char buf '"';
  String.iter text ~f:(fun c ->
      match c with
      | '"' -> Buffer.add_string buf "\\\""
      | '\\' -> Buffer.add_string buf "\\\\"
      | c when Char.to_int c < 0x20 ->
          Buffer.add_string buf (Printf.sprintf "\\u%04x" (Char.to_int c))
      | c -> Buffer.add_char buf c);
  Buffer.add_char buf '"';
  Buffer.contents buf

(** One record as the one-line JSON object the [log_config_json] stream carries -- schema version 1,
    every field always present, in this order:
    [{"ocannl_config":1,"key":K,"value":V,"source":S,"layer":L,"profile":P,"origin":O}]. [source] is
    the sublevel kind: [in_process], [commandline], [environment], [config_file], [profile] or
    [default]. [layer] is the precedence level the value came from: [source] itself, except for a
    profile value, whose layer is the level that picked the profile. [profile] is that profile's
    name, else [null]. [origin] is the concrete place that stated the value -- [Utils.state_config]
    for an in-process statement, the argv element, the environment variable's name, the config
    file's path, and for a profile value the place that picked the profile -- or [null] for a
    default. The leading field is both the tag a reader picks the lines out of stderr by and the
    schema version. *)
let config_record_to_json ({ key; value; source } : config_record) =
  let level_tag = function
    | Cmdline_level -> "commandline"
    | Env_level -> "environment"
    | Config_file_level -> "config_file"
  in
  let source_tag = function
    | From_in_process -> "in_process"
    | From_cmdline _ -> "commandline"
    | From_env _ -> "environment"
    | From_config_file -> "config_file"
    | From_profile _ -> "profile"
    | From_default -> "default"
  in
  (* The concrete place a non-profile source names: the argv element, the variable, the file. *)
  let explicit_origin = function
    | From_in_process -> Some "Utils.state_config"
    | From_cmdline arg -> Some arg
    | From_env var -> Some var
    | From_config_file -> Some config_file_path
    | From_profile _ | From_default -> None
  in
  let layer, profile, origin =
    match source with
    | From_profile (level, name) ->
        (level_tag level, Some name, explicit_origin (snd profile_selection))
    | _ -> (source_tag source, None, explicit_origin source)
  in
  let opt = function None -> "null" | Some s -> json_string_literal s in
  Printf.sprintf
    {|{"ocannl_config":1,"key":%s,"value":%s,"source":%s,"layer":%s,"profile":%s,"origin":%s}|}
    (json_string_literal key) (json_string_literal value)
    (json_string_literal (source_tag source))
    (json_string_literal layer) (opt profile) (opt origin)

(** [record_config_resolution ~key (value, source)] records one resolution, and prints it when
    [log_config_json] is on. A resolution identical to the key's last record adds nothing; one that
    differs (the sources changed under the process) is a new record, so the change stays visible.
    The bookkeeping and the line share one lock, so the stream's order is the records' order; each
    line goes out in one write.

    [resolved_config ()] is every setting this process has resolved so far, in the order it was
    first resolved (a changed re-resolution appended where it happened): exactly the records the
    [log_config_json] stream printed, whether or not the stream is on. Observational -- it looks
    nothing up and prints nothing. It covers every read through this module's getters, beginning
    with the bootstrap settings; a setting never read is absent, since most defaults belong to their
    read sites. *)
let record_config_resolution, resolved_config =
  let mutex = Stdlib.Mutex.create () in
  let records_rev : config_record list ref = ref [] in
  let last_record = Hashtbl.create (module String) in
  let record ~key (value, source) =
    Stdlib.Mutex.protect mutex (fun () ->
        match Hashtbl.find last_record key with
        | Some (last : config_record)
          when String.equal last.value value && equal_config_source last.source source ->
            ()
        | _ ->
            let r = { key; value; source } in
            Hashtbl.set last_record ~key ~data:r;
            records_rev := r :: !records_rev;
            if !log_config_json then (
              Stdio.Out_channel.output_string Stdio.stderr (config_record_to_json r ^ "\n");
              Stdio.Out_channel.flush Stdio.stderr))
  in
  let resolved () = Stdlib.Mutex.protect mutex (fun () -> List.rev !records_rev) in
  (record, resolved)

(* The settings resolved before the ordinary per-key reads, with the defaults they were read
   under. *)
let bootstrap_reads =
  [
    ("log_config_sourcing", "false", log_config_sourcing_resolution);
    ("log_config_json", "false", log_config_json_resolution);
    ("no_config_file", "false", no_config_file_resolution);
    ("suppress_welcome_message", "false", suppress_welcome_message_resolution);
    ("profile", "", profile_selection);
  ]

(** Bootstrap values cannot trace themselves until the sourcing switches are settled. Report the
    sourced resolutions already used above, without another precedence walk. [no_config_file]
    deliberately has no file source, and every bootstrap read has no profile source. *)
let () =
  if !log_config_sourcing then (
    Stdio.eprintf
      "\nOCANNL: settings resolved before the ordinary per-key trace could report them:\n%!";
    List.iter bootstrap_reads ~f:(fun (n, default, (value, source)) ->
        Stdio.eprintf "Retrieving commandline, environment, or config file variable ocannl_%s\n%!" n;
        Stdio.eprintf "%s\n%!" (describe_config_source ~value ~default source)));
  List.iter bootstrap_reads ~f:(fun (key, _, resolution) ->
      record_config_resolution ~key resolution)

let profile_lookup =
  Option.map active_profile ~f:(fun (level, name, table) ->
      (level, name, fun key -> Hashtbl.find table key))

(* gh-ocannl-1861: the default each key was first read under in this process, seeded with the
   bootstrap reads' ones. A key read under two defaults resolves one unset key two ways -- the
   resolved-configuration stream then carries two [From_default] records for it, and
   [benchmarks/config_records.py] refuses the process (gh-ocannl-1766) -- so the second read is
   refused whatever the key's source: a configuration that sets the key hides the disagreement
   without removing it. *)
let read_defaults : (string, string) Hashtbl.t =
  let table = Hashtbl.create (module String) in
  List.iter bootstrap_reads ~f:(fun (key, default, _) -> Hashtbl.set table ~key ~data:default);
  table

(* The full resolution of one key: an in-process statement, then the precedence walk over the
   process's commandline, environment, config file and profile. The caller holds
   [global_args_lock]. *)
let resolve_global_arg ~default ~arg_name =
  match find_stated arg_name with
  | Some value -> (value, From_in_process)
  | None ->
      resolve_config_value ~cmdline:read_cmdline_var ~env:read_env_var
        ~file:(Hashtbl.find config_file_args) ~profile:profile_lookup ~default ~arg_name

(* The lookup itself, for {!get_global_arg_with_source} and the typed getters below it. The lock is
   taken and released here rather than through [Stdlib.Mutex.protect], whose closure would move the
   key's forwarding into a nested function, out of the reach of [test_config_consistency]'s
   exemption for this top-level function. *)
let unchecked_global_arg_with_source ~default ~arg_name:n =
  Stdlib.Mutex.lock global_args_lock;
  match
    (match Hashtbl.find read_defaults n with
    | None -> Hashtbl.set read_defaults ~key:n ~data:default
    | Some earlier when String.equal earlier default -> ()
    | Some earlier ->
        invalid_arg
          (Printf.sprintf
             "OCANNL: ocannl_%s is read under the default %S after this process read it under %S: \
              one key has one default (gh-ocannl-1861). A site that means something else by an \
              unset key reads the common default and maps it itself"
             n default earlier));
    let with_debug = !log_config_sourcing && not (Hash_set.mem accessed_global_args n) in
    if with_debug then
      Stdio.eprintf "Retrieving commandline, environment, or config file variable ocannl_%s\n%!" n;
    let result, source = resolve_global_arg ~default ~arg_name:n in
    if with_debug then Stdio.eprintf "%s\n%!" (describe_config_source ~value:result ~default source);
    record_config_resolution ~key:n (result, source);
    Hash_set.add accessed_global_args n;
    (result, source)
  with
  | resolution ->
      Stdlib.Mutex.unlock global_args_lock;
      resolution
  | exception e ->
      let backtrace = Stdlib.Printexc.get_raw_backtrace () in
      Stdlib.Mutex.unlock global_args_lock;
      Stdlib.Printexc.raise_with_backtrace e backtrace

let registered_getter_of_kind = function
  | Flag -> "registered_flag"
  | Integer | Exact_integer -> "registered_int"
  | Integer_or_unset -> "registered_int_or_unset"
  | Float_number -> "registered_float"
  | Keyword -> "registered_keyword"
  | Text -> "registered_text"
  | Positive_float_or_unset -> "registered_positive_float_or_unset"
  | Float_at_least _ -> "registered_float_at_least"

(** Retrieves the [arg_name] setting from the commandline, the environment, the config file, or the
    payload of the profile picked at one of those levels; returns [default] if none has it, together
    with where the value came from. A key with a {!config_key_defaults} row is refused: its read
    goes through the typed getter of its kind, which owns its default (gh-ocannl-1332). *)
let get_global_arg_with_source ~default ~arg_name:n =
  Option.iter (registered_config_default n) ~f:(fun (kind, _) ->
      invalid_arg
        (Printf.sprintf
           "OCANNL: %s has a Utils.config_key_defaults row, so it is read through Utils.%s \
            ~arg_name:%S, which takes its default from that row and refuses a value its kind does \
            not parse"
           n (registered_getter_of_kind kind) n));
  unchecked_global_arg_with_source ~default ~arg_name:n

let get_global_arg ~default ~arg_name = fst (get_global_arg_with_source ~default ~arg_name)

(** {2 Typed getters of the registered keys (gh-ocannl-1332)} *)

exception Invalid_config_value of { key : string; value : string; expected : string }
(** A setting whose value does not parse as its key's kind. One shape for every registered key, so a
    caller that wants to report a bad setting matches one exception, and [key] names it: a silent
    fallback ([autotune_rounds=two] running as 2) would leave a run timing, and keying its cached
    trajectory by, a value nobody stated. *)

let () =
  Stdlib.Printexc.register_printer (function
    | Invalid_config_value { key; value; expected } ->
        Some
          (Printf.sprintf "OCANNL: invalid setting ocannl_%s=%S: expected %s" key
             (String.strip value) expected)
    | _ -> None)

(* The registered key [arg_name]'s value, canonical under its kind, read with the registered
   default. [getter] names the caller, which must be its kind's getter. *)
let registered_canonical ~getter ~arg_name =
  match registered_config_default arg_name with
  | None ->
      invalid_arg
        (Printf.sprintf
           "OCANNL: Utils.%s ~arg_name:%S: the key has no Utils.config_key_defaults row" getter
           arg_name)
  | Some (kind, default) -> (
      if not (String.equal getter (registered_getter_of_kind kind)) then
        invalid_arg
          (Printf.sprintf
             "OCANNL: Utils.%s ~arg_name:%S: the key's registered kind is read by Utils.%s" getter
             arg_name (registered_getter_of_kind kind));
      let value = fst (unchecked_global_arg_with_source ~default ~arg_name) in
      match canonical_config_value kind value with
      | Some canonical -> canonical
      | None ->
          (* What a value of [kind] looks like. *)
          let expected =
            match kind with
            | Flag -> "a boolean: true, false, 1 or 0"
            | Integer | Exact_integer -> "an integer"
            | Integer_or_unset -> "an integer, or nothing to leave it unset"
            | Float_number -> "a number"
            | Keyword -> "a mode name"
            | Text -> "text"
            | Positive_float_or_unset -> "a number, or nothing to leave it unset"
            | Float_at_least { floor } ->
                Printf.sprintf "a number (below %g it means %g)" floor floor
          in
          raise (Invalid_config_value { key = arg_name; value; expected }))

let registered_flag ~arg_name =
  String.equal "true" (registered_canonical ~getter:"registered_flag" ~arg_name)

let registered_int ~arg_name =
  Int.of_string (registered_canonical ~getter:"registered_int" ~arg_name)

let non_negative n = Option.some_if (n >= 0) n

let check_non_negative_int ~key n =
  match non_negative n with
  | Some n -> n
  | None ->
      raise
        (Invalid_config_value { key; value = Int.to_string n; expected = "a non-negative integer" })

let parse_compile_count = function
  | "auto" -> Some (Int.min 8 (Stdlib.Domain.recommended_domain_count ()))
  | value -> Option.bind (Int.of_string_opt value) ~f:non_negative

let registered_int_or_unset ~arg_name =
  match registered_canonical ~getter:"registered_int_or_unset" ~arg_name with
  | "" -> None
  | n -> Some (Int.of_string n)

let registered_float ~arg_name =
  Float.of_string (registered_canonical ~getter:"registered_float" ~arg_name)

let registered_text ~arg_name = registered_canonical ~getter:"registered_text" ~arg_name

let registered_positive_float_or_unset ~arg_name =
  match registered_canonical ~getter:"registered_positive_float_or_unset" ~arg_name with
  | "" -> None
  | positive -> Some (Float.of_string positive)

let registered_float_at_least ~arg_name =
  Float.of_string (registered_canonical ~getter:"registered_float_at_least" ~arg_name)

(** A [Keyword] key's mode, by the read site's own [parse] of the stripped, lowercased value; a
    value [parse] rejects is refused like any other, with [expected] listing the modes. *)
let registered_keyword ~arg_name ~expected ~parse =
  let value = registered_canonical ~getter:"registered_keyword" ~arg_name in
  match parse value with
  | Some mode -> mode
  | None -> raise (Invalid_config_value { key = arg_name; value; expected })

(** [profile_key_source] resolves one key with its source, and [profile_payload_sources] maps it
    over a payload: where each key of the named built-in profile's payload resolves from in this
    process, and to what unless it is the built-in default (whose value the read sites own, not this
    table): [(key, None)] for a key nothing sets, [(key, Some (value, source))] otherwise. The
    benchmark runners report this for the [approximate] payload (gh-ocannl-719): a cell's numerics
    regime is the resolution of these keys, not the name of the profile alone -- an ambient
    [OCANNL_TF32_MATMULS=true] makes an exact cell approximate with no profile picked, and an
    explicit [--ocannl_tf32_matmuls=false] beside [--ocannl_profile=approximate] makes an
    approximate cell neither regime. The key list is the payload's own, so a gate that adds a key to
    the profile is reported without a second list anywhere. Not logged and not recorded as an
    access: the read sites report their own reads. *)
let profile_key_source key =
  Stdlib.Mutex.lock global_args_lock;
  match resolve_global_arg ~default:"" ~arg_name:key with
  | exception e ->
      let backtrace = Stdlib.Printexc.get_raw_backtrace () in
      Stdlib.Mutex.unlock global_args_lock;
      Stdlib.Printexc.raise_with_backtrace e backtrace
  | resolution -> (
      Stdlib.Mutex.unlock global_args_lock;
      match resolution with _, From_default -> None | value, source -> Some (value, source))

(** Every key [classify_config_key] puts in [cls] whose resolved value is not its default, as
    [key=value;] in the classification's order: an identity for the resolved settings of one class.
    [Autotune.tune] keys a cached search trajectory by the [Search_shaping] class this way
    (gh-ocannl-1110), so a key classified into it later joins the identity with no second list to
    update.

    What is compared is the VALUE, not whether some source states it (gh-ocannl-1272): a key stated
    at its default -- in any spelling its read sites parse to the same value
    ({!canonical_config_value} of its kind in {!config_key_defaults}) -- renders exactly as a key
    nothing states, and a rendered value is spelled canonically. The reference point is the built-in
    default, not "what the key would resolve to without this statement": the identity is then a
    function of the resolved values alone, so a profile that moves a key off its default renders it
    (as a statement of the same value would), and a statement that restores the built-in default
    under such a profile renders nothing (as the profile-less process it then behaves like does).
    The profile's name is in no identity.

    [resolve] maps a key's canonical value to the value the device it runs on resolves it to, for a
    default that is itself device-dependent: [auto] lane modes, which [Ir.Schedule] resolves from
    the hardware limits. The value it receives and returns is canonical; the default is resolved the
    same way before the comparison, so [cooperative] stated where [auto] resolves to [cooperative]
    is at the default. A key with no registered default renders whenever some source sets it, as
    every key did before gh-ocannl-1272: conservative, never under-keyed.

    [reads] says whether the process the identity is for reads [key] at all (gh-ocannl-1331): a key
    it never reads -- [gpu_schedule_block_size] on a cc search -- renders nothing whatever it is set
    to, unparsable text included, since nothing that process does depends on it. By default every
    key is read. Not logged and not recorded as an access, like [profile_key_source]. *)
let config_class_fingerprint ?(resolve = fun ~key:_ value -> value) ?(reads = fun _ -> true) cls =
  List.concat_map config_key_classification ~f:(fun (c, _, keys) ->
      if Poly.equal c cls then keys else [])
  |> List.filter ~f:reads
  |> List.filter_map ~f:(fun key ->
      Option.bind (profile_key_source key) ~f:(fun (value, _) ->
          match registered_config_default key with
          | None -> Some (key ^ "=" ^ value ^ ";")
          | Some (kind, default) -> (
              match canonical_config_value kind value with
              (* Unparsable: no value to compare, so it renders as stated. Its read refuses it
                 (gh-ocannl-1332), so no search runs under this identity; rendering it keeps a
                 caller that compares identities without reading from equating it with the
                 default. *)
              | None -> Some (key ^ "=" ^ value ^ ";")
              | Some canonical ->
                  let resolved = resolve ~key canonical in
                  let default_resolved =
                    Option.value_map
                      (canonical_config_value kind default)
                      ~default ~f:(resolve ~key)
                  in
                  if String.equal resolved default_resolved then None
                  else Some (key ^ "=" ^ resolved ^ ";"))))
  |> String.concat

let profile_payload_sources name =
  match List.Assoc.find profile_payloads name ~equal:String.equal with
  | None -> invalid_arg ("OCANNL: unknown profile " ^ name)
  | Some text ->
      parse_config_lines ~source:("profile " ^ name) (String.split_lines text)
      |> List.map ~f:(fun (key, _) -> (key, profile_key_source key))

(** Every configuration key this process INHERITED a value for from its environment, with where the
    key actually resolved from (gh-ocannl-1337): [(variable, key, resolution)] per non-empty
    environment variable that {!classify_env_var} calls a spelling of a key, sorted by variable, the
    resolution as {!profile_key_source} gives it. Inherited is not applied: the commandline and a
    commandline-picked profile's payload both outrank the environment, so a variable resolved from
    anything but [From_env] was in the environment and decided nothing. The benchmark runners report
    this beside [regime_knobs], so the driver's stamp of which inherited variables a cell's command
    line outranks -- a prediction from the argv it built -- is checked against the process that ran.
    A variable in a reserved namespace, or naming no key, is no setting and is left out; an unread
    spelling of a key never gets here, being fatal at startup. Not logged and not recorded as an
    access, like [profile_key_source]. *)
let inherited_env_key_sources () =
  nonempty_env_var_names ~bare:false
  |> List.filter_map ~f:(fun name ->
      match classify_env_var name with
      | Env_config_key key -> Some (name, key, profile_key_source key)
      | Env_not_addressed | Env_reserved _ | Env_unread_spelling _ | Env_unread_reserved _
      | Env_unknown_key _ ->
          None)

let get_global_flag ~default ~arg_name:n =
  bool_of_config_string ~arg_name:n
  @@ get_global_arg ~default:(if default then "true" else "false") ~arg_name:n

(* Defaults to 0 (gh-ocannl-595): every [ocannl_config] in this repository chose 0, which is the
   measure of a suspect default. Level 1 is a verbosity the user asks for -- it adds the backend
   info to {!Tnode.header} and raises the ppx_minidebug runtime's threshold; the gates that change
   what a kernel computes ([with_runtime_debug], [debug_log_from_routines]) sit at level 2 and are
   unaffected. *)
let original_log_level =
  settings.log_level <- registered_int ~arg_name:"log_level";
  settings.log_level

module For_debug = struct
  let str_nonempty = str_nonempty
  let original_log_level = original_log_level
end
