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
(** Process-wide runtime settings, initialized from the configuration. *)

val settings : settings
(** The global settings record, set from the configuration at startup; see {!restore_settings}. *)

val accessed_global_args : String.t Hash_set.t
(** The configuration keys this process has read through the configuration getters so far. The
    getters update it under a lock, from any domain; any direct access -- a read, a snapshot or an
    edit -- happens while no other domain reads configuration. *)

include module type of Config_keys

val log_config_sourcing : bool ref
(** Whether to trace each setting's source to stderr; unused in-tree, a switch a program may flip.
*)

val log_config_json : bool ref
(** Whether to print each resolved setting to stderr as JSON; unused in-tree, a switch to flip. *)

val env_var_name : String.t -> String.t
(** The environment spelling of a config key: [OCANNL_] followed by the key in uppercase. *)

val env_names_case_insensitive : bool
(** Whether the runtime's [getenv] matches names case-insensitively (native Windows, not Cygwin). *)

(** What an environment variable name is to OCANNL's configuration. *)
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

val classify_env_var : ?case_insensitive:bool -> String.t -> env_var_class
(** Classifies a variable name; [case_insensitive] defaults to {!env_names_case_insensitive}. *)

val env_var_in_ambient_record : ?case_insensitive:bool -> String.t -> bool
(** Whether the test suite's ambient record carries the variable: config-addressed, not the backend.
*)

val unread_env_vars : unit -> (String.t * bool * String.t) List.t
(** Non-empty config-addressed variables nothing reads, as sorted [(name, is_fatal, reason)]. *)

val cmdline_var_names : ?qualified_only:bool -> String.t -> String.t List.t
(** A key's dash-led command-line spellings: prefixed, then prefix-free unless [qualified_only]. *)

val cmdline_var_prefixes : ?qualified_only:bool -> String.t -> String.t List.t
(** Argument prefixes: each {!cmdline_var_names} spelling followed by [_], [-], [=] or nothing. *)

val qualified_only_config_keys : (String.t, String.comparator_witness) Set.t
(** Keys whose prefix-free command-line spellings are never claimed, such as [profile]. *)

val cmdline_arg_value : ?qualified_only:bool -> String.t -> String.t -> String.t option
(** [cmdline_arg_value n arg] is [arg]'s value for key [n], unless a longer registered key owns
    [arg]. *)

val read_cmdline_var : ?qualified_only:bool -> String.t -> (String.t * String.t) option
(** The first command-line value for a key, with the [Sys.argv] element it came from. *)

val cmdline_arg_is_config_key : String.t -> bool
(** Whether a raw command-line argument addresses some known key under any spelling read. *)

val read_env_var : String.t -> (String.t * String.t) option
(** The environment value for a key, with the variable's name; an empty value counts as unset. *)

type config_level =
  | Cmdline_level
  | Env_level
  | Config_file_level  (** The source levels a setting can come from, in decreasing priority. *)

val describe_config_level : config_level -> string
(** A level's name in prose, such as ["the commandline"]. *)

type config_source =
  | From_in_process  (** stated by {!state_config}, above every other source *)
  | From_cmdline of string  (** the matching [Sys.argv] element *)
  | From_env of string  (** the matching environment variable *)
  | From_config_file
  | From_profile of config_level * string  (** the level that picked the profile, and its name *)
  | From_default  (** Where {!get_global_arg} found a value. *)

val config_source_label : config_source -> string
(** A short provenance tag, such as ["environment"] or
    ["profile 'reproducible' via the commandline"]. *)

val describe_config_source : value:string -> default:string -> config_source -> string
(** The sourcing-trace line for a resolved [value], or for the [default] used when nothing set it.
*)

val resolve_config_value :
  cmdline:('a -> ('b * string) Option.t) ->
  env:('a -> ('b * string) Option.t) ->
  file:('a -> 'b Option.t) ->
  profile:(config_level * string * ('a -> 'b Option.t)) option ->
  default:'b ->
  arg_name:'a ->
  'b * config_source
(** The precedence walk: each level's explicit value, then the profile picked there, else [default].
*)

val parse_config_lines : source:String.t -> String.t List.t -> (String.t * String.t) List.t
(** Parses [ocannl_config]-syntax lines into [(key, value)] pairs; [source] names them in errors. *)

val eager_config_keys : (String.t, String.comparator_witness) Set.t
(** Startup configuration keys resolved during [Utils] initialization (bootstrap keys, [profile],
    {!val-settings} inputs and other eager reads), which {!state_config} refuses to state in
    process. *)

val state_config : key:String.t -> data:String.t -> unit
(** [state_config ~key ~data] states [key] for this process above every source a run is given -- the
    commandline, the environment, the config file and any profile -- so a test that states the
    configuration it tests is not outranked by an ambient [OCANNL_<KEY>] (gh-ocannl-2354). Raises
    [Invalid_argument] naming the key when a commandline argument sets [key] to a different value,
    for the bootstrap keys, [profile], the keys initializing {!val-settings}, and keys read only
    during [Utils] initialization, including stderr detachment, debug-runtime settings, startup
    cleanup flags and the device-init deadline. It also refuses unregistered keys and spellings
    other than lowercase letters, digits and underscores without the [ocannl_] prefix. Supply
    initialization keys on the command line, in the environment, or in the config file where
    supported. To change a field of {!val-settings} in process, assign it directly. Since
    gh-ocannl-2395, a statement of a snapshot input is refused before {!restore_settings} can read
    it. State a key read by a lazy before its first force. *)

val unstate_config : String.t -> unit
(** Withdraws [key]'s in-process statement, if any; the other sources answer for it again. *)

val stated_config : String.t -> String.t option
(** [key]'s in-process statement, if any. *)

val with_stated_config : (String.t * String.t) List.t -> (unit -> 'a) -> 'a
(** [with_stated_config settings f] states each [(key, data)] of [settings] (as {!state_config}) for
    the duration of [f], then restores each key's prior statement, or its absence, even when [f]
    raises. Statements are the process's, not a domain's: any domain may state, withdraw or scope a
    key while others read configuration (gh-ocannl-2817), but a scope's restoration is seen by every
    domain, so two domains scoping the same key at once restore each other's statements. *)

val key_affects_regime : String.t -> bool
(** Whether a configuration key's {!config_key_classification} class reaches the compilation/cache
    identity ({!Code_borne} or {!Keyed}). Exhaustive over {!config_key_class}: [Aggregate],
    [Search_shaping], [Placement_shaping], [Untimed_model], [Execution_neutral], and unregistered
    keys return [false]. *)

val settings_generation : unit -> Int.t
(** Monotonic process-wide counter incremented atomically under the configuration lock on every
    tracked mutation of a cache-identity-reaching setting: {!state_config}, {!unstate_config}, and
    {!with_stated_config} restoration whenever the stored binding of a {!key_affects_regime} key
    changes, plus {!Ir.Numerics.set_policy} via {!with_settings_mutation} (gh-ocannl-2919).

    Untracked (outside this counter's contract): direct assignments to mutable fields of
    {!val-settings} — including the keyed fields [large_models], [debug_log_from_routines],
    [output_debug_files_in_build_directory], [log_level], and [default_prng_variant] — as well as
    {!set_log_level}, {!restore_settings}, {!force_tile_mma_decline}, and [Unix.putenv]. *)

val with_settings_mutation : (unit -> 'a) -> 'a
(** [with_settings_mutation f] runs [f ()] and increments the {!settings_generation} counter
    atomically under the configuration lock. Intended for non-config-reading process-wide regime
    setters ({!Ir.Numerics.set_policy}); [f] must not read configuration. *)

exception Settings_changed of { operation : String.t; started_at : Int.t; observed_at : Int.t }
(** Raised when a tracked regime-affecting setting changed (including changed and restored) between
    an operation's start ([started_at]) and its validation point ([observed_at]) (gh-ocannl-2919).
    Preserved by {!Ir.Schedule_outcome.must_propagate} so candidate, arm, and replay containment do
    not absorb it. *)

val config_file_path : string
(** The path of the config file read, or [""] when none was. *)

val parse_profile_payload : name:string -> String.t -> (String.t, String.t) Hashtbl.t
(** Parses a profile payload into a table; fails on an unknown or profile-ineligible key. *)

val resolve_profile_selection :
  cmdline:(string -> (String.t * string) Option.t) ->
  env:(string -> (String.t * string) Option.t) ->
  file:(string -> String.t Option.t) ->
  String.t * config_source
(** The normalized profile name picked by ordinary source precedence, with its source. *)

val active_profile : (config_level * String.t * (String.t, String.t) Hashtbl.t) Option.t
(** The profile picked for this run, if any: its level, name and parsed payload. *)

type config_record = { key : string; value : string; source : config_source }
(** One resolution of one setting: the key, the raw value settled on, and where it came from. *)

val json_string_literal : String.t -> string
(** A JSON string literal: quote, backslash and control characters escaped, other bytes as they are.
*)

val config_record_to_json : config_record -> string
(** The one-line JSON object (schema version 1) the [log_config_json] stream prints for a record. *)

val resolved_config : unit -> config_record List.t
(** Every setting this process has resolved so far, in first-resolution order. *)

val registered_getter_of_kind : config_value_kind -> string
(** The name of the typed getter reading keys of a kind, such as ["registered_int"]. *)

val get_global_arg_with_source : default:String.t -> arg_name:string -> String.t * config_source
(** {!get_global_arg} with the value's source; refuses a key with a {!config_key_defaults} row. *)

val get_global_arg : default:String.t -> arg_name:string -> String.t
(** The value of config key [arg_name] from the command line, environment, config file or profile,
    else [default]. Raises [Invalid_argument] when this process already read [arg_name] under
    another [default], whatever the key's source: one key has one default (gh-ocannl-1861). *)

exception Invalid_config_value of { key : string; value : string; expected : string }
(** Raised by a typed getter when a setting's value does not parse as its key's kind. *)

val registered_flag : arg_name:string -> bool
(** A registered [Flag] key's value, defaulting to its {!config_key_defaults} row. *)

val registered_int : arg_name:string -> Int.t
(** A registered [Integer] key's value; raises {!Invalid_config_value} on unparsable text. *)

val check_non_negative_int : key:string -> int -> int
(** Refuse a negative {!registered_int} result with {!Invalid_config_value} naming [key]. *)

val parse_compile_count : string -> int option
(** Parser for {!registered_keyword} on cc jobs and CUDA programs. Accepts non-negative counts and
    [auto] (the recommended domain count, at most eight). *)

val registered_int_or_unset : arg_name:string -> Int.t option
(** A registered [Integer_or_unset] key's value; [None] when empty after stripping, raises
    {!Invalid_config_value} on unparsable text. *)

val registered_float : arg_name:string -> Float.t
(** A registered [Float_number] key's value; raises {!Invalid_config_value} on unparsable text. *)

val registered_text : arg_name:string -> String.t
(** A registered [Text] key's stripped value. *)

val registered_positive_float_or_unset : arg_name:string -> Float.t option
(** A registered [Positive_float_or_unset] key's value; [None] when empty or not positive. *)

val registered_float_at_least : arg_name:string -> Float.t
(** A registered [Float_at_least] key's value, clamped up to its floor. *)

val registered_keyword : arg_name:string -> expected:string -> parse:(String.t -> 'a option) -> 'a
(** A registered [Keyword] key's mode by [parse] of the lowercased value; [expected] lists the
    modes. *)

val profile_key_source : String.t -> (String.t * config_source) option
(** A key's resolved value and source, [None] when nothing sets it; neither logged nor recorded. *)

val config_class_fingerprint :
  ?resolve:(key:String.t -> String.t -> string) ->
  ?reads:(string -> bool) ->
  config_key_class ->
  String.t
(** [key=value;] for each read key of the class resolved off its default: the class's identity. *)

val profile_payload_sources : String.t -> (String.t * (String.t * config_source) option) List.t
(** Each key of the named profile's payload with its {!profile_key_source} resolution. *)

val inherited_env_key_sources :
  unit -> (String.t * string * (String.t * config_source) option) List.t
(** Each environment variable spelling a key, with the key and where it actually resolved from. *)

val get_global_flag : default:bool -> arg_name:String.t -> bool
(** A boolean setting: {!get_global_arg} parsed by {!bool_of_config_string}. *)

module For_debug : sig
  val str_nonempty : f:(string -> 'a) -> string -> 'a option
  val original_log_level : int
end
