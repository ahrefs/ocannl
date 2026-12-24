open Base

val known_config_keys : (String.t, String.comparator_witness) Set.t
(** Every registered configuration key, each in one group of {!config_key_classification}; a source
    naming any other key is warned about. *)

(** The named components of a schedule-cache key, declared in the order [Ir.Schedule_cache]
    concatenates them. *)
type key_component = Digest | Backend | Numerics | Codegen | Pool | Device | Timing
[@@deriving equal, sexp_of, enumerate]

val key_component_name : key_component -> string
(** The component's name as reports print it, such as ["codegen"]. *)

(** What a configuration key does to the identity a compilation cache keys on. *)
type config_key_class =
  | Aggregate
      (** Selects values for other keys rather than acting itself; those keys carry the
          classification. *)
  | Code_borne
      (** Changes the lowered code or its placements, hence the canonical digest
          ([Ir.Schedule_cache.digest], the ["digest"] key component) that every cache key starts
          with. Nothing to add: the code {e is} the identity. *)
  | Keyed of key_component
      (** Not fully captured by the lowered code, so it has to be carried explicitly — by this
          component of the cache key. This is the class gh-ocannl-568 was an omission from. *)
  | Search_shaping
      (** Shapes which schedule a search proposes, times or crowns, but not what a crowned one means
          or how fast it then runs: a saved schedule carries its own ops and replay re-derives
          nothing from these. Two processes differing only here may find different winners; each is
          a valid winner for the other. *)
  | Placement_shaping
      (** Steers [Train.tune_placements] above any single search: which placement programs it
          searches (each a different program, keyed on its own digest) and which of them ships. No
          single [Autotune.tune] call reads it, so it is neither in the cache key nor in the search
          trajectory's identity ({!config_class_fingerprint} of [Search_shaping]): a search's timed
          record is the same record whatever the level above it was told (gh-ocannl-1192). *)
  | Untimed_model
      (** Steers the untuned regime's untimed pick: [Autotune.model_default], the pick by the
          analytic cost model -- whether a recipe's untuned compile routes through it, and how
          widely it searches. It times nothing and neither replays nor stores a schedule-cache
          entry, and no [Autotune.tune] call reads these keys, so they are neither in the cache key
          nor in the search trajectory's identity ({!config_class_fingerprint} of [Search_shaping]):
          a search's timed record is the same record whatever the untuned regime beside it was told
          (gh-ocannl-1241). [Autotune.seeded_default]'s keys started here and are [Search_shaping]
          since the search seeds its plan first (gh-ocannl-1388). *)
  | Execution_neutral
      (** Host-side behavior only: logging, debug artifacts, directories, validation and error
          reporting, allocation layout, launch mechanics. Nothing a kernel does depends on it. *)

val config_key_classification : (config_key_class * string * string list) list
(** The registry of configuration keys as [(class, reason, keys)] groups, in its order. The
    registry's groups are typed by their class: a key is registered only into a class, and a
    [Search_shaping] key only with its default. *)

val classify_config_key : string -> (config_key_class * string) option
(** The class and reason recorded for a key, or [None] when it is unclassified. *)

val bool_of_config_string : arg_name:String.t -> String.t -> bool
(** Parses [true]/[1] or [false]/[0], any case, stripped; raises [Invalid_argument] naming
    [arg_name]. *)

(** How a key's value parses: the one parse shared by the typed getters and the class fingerprint.
*)
type config_value_kind =
  | Flag  (** {!bool_of_config_string}: [true]/[1] and [false]/[0], any case, stripped *)
  | Integer  (** [Int.of_string] of the stripped text *)
  | Integer_or_unset
      (** an optional integer: empty after stripping means unset, otherwise [Int.of_string] of the
          stripped text *)
  | Exact_integer
      (** [Int.of_string] of the text as stated, unstripped: a key whose reader refuses surrounding
          whitespace rather than reading past it ([Assignments.limit_constant_fill_size]) *)
  | Float_number  (** [Float.of_string] of the stripped text, NaN excluded *)
  | Keyword
      (** a mode name, stripped and lowercased, such as [auto]; which names are modes is the read
          site's [~parse] ({!registered_keyword}), so the kind itself refuses nothing *)
  | Text  (** stripped text, such as a path *)
  | Positive_float_or_unset
      (** an override that only a positive float sets: empty and non-positive numbers mean "not
          overridden", as [Autotune.peak_override] reads it *)
  | Float_at_least of { floor : float }
      (** a float clamped up to [floor], NaN excluded: every spelling the read site cannot tell
          apart from another canonicalizes alike, so the read ([Sketch_families.pad_waste_max]) and
          the fingerprint share one owner of the clamp *)

val canonical_config_value : config_value_kind -> String.t -> String.t Option.t
(** The value's canonical spelling under the kind, or [None] when it does not parse as one. *)

val config_key_defaults : (string * (config_value_kind * string)) list
(** The built-in default and value kind of every key registered with one: every [Search_shaping]
    key, whose resolved value {!config_class_fingerprint} renders, and any other key whose reads go
    through its kind's typed getter. *)

val registered_config_default : string -> (config_value_kind * string) option
(** The key's {!config_key_defaults} row, if it has one. *)

val profile_payloads : (string * string) list
(** The embedded profile payloads by name, each a partial [ocannl_config] text. *)
