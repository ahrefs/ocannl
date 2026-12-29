(** Compiled-interface ([.cmi]) export resolution via [compiler-libs.common] (ahrefs/ocannl#2857).

    Kept in its own library so [compiler-libs]'s top-level [Parsetree], [Longident], [Asttypes] and
    [Location] modules never collide with [ppxlib] in {!Test_scan}; its interface exposes only plain
    data.

    {1 Recognised forms (closed)}

    - {b Compilation units}: every [.cmi] file handed to {!load} is indexed by its capitalised
      compilation-unit name ([autotune.cmi] -> ["Autotune"], [backends__Schedulers.cmi] ->
      ["Backends__Schedulers"]). Member units of a wrapped library not listed explicitly (as in
      package-filtered [-p] builds) are looked up beside any loaded [.cmi] of the same library
      (including its [.private/] directory); any unit still absent fails closed.
    - {b Signature navigation}: follows [Sig_module], [Sig_modtype], and [Sig_value] across
      [Mty_signature], [Mty_functor (_, body)] (stepping into the functor's result signature and
      binding named functor parameters in scope), [Mty_alias path], and [Mty_ident path]. External
      qualified lookups require [Types.Exported] visibility; local [Ident.t] lookups match by stamp
      ([Ident.same]) against enclosing signature and functor-parameter frames, while persistent
      idents ([Ident.persistent]) load top-level compilation units. Cycles in alias or module-type
      expansion fail closed.
    - {b Value vs module lookup}: {!resolve_value} accepts ONLY an exported [Sig_value] as the final
      segment (a type, module, or exception of the same name is rejected). {!resolve_module} accepts
      ONLY an exported [Sig_module] whose module type resolves to a concrete signature.

    {1 Deliberately not recognised}

    - [Sig_class], [Sig_class_type], [Sig_typext], abstract module types ([mtd_type = None]),
      functor-application paths ([Path.Papply]), [Path.Pextra_ty], unloaded external compilation
      units, Dune-internal mangled root names containing ["__"] (such as ["Backends__"] or
      ["Autotune_core__Seeded_memo"]), and unqualified paths (fewer than two segments). Each returns
      [Error] naming the offending path and reason. *)

type t
(** A set of loaded compiled interfaces, read lazily and cached per compilation unit. *)

type unresolved = {
  role : string;  (** Caller-supplied table or category name (e.g. ["compile_entries"]). *)
  entry : string list;  (** The entry path as written in the checked list. *)
  canonical : string list;  (** The entry path after [root_aliases] expansion. *)
  reason : string;  (** Why resolution failed. *)
}

val library_of_cmi : string -> string
(** The wrapped library name of a [.cmi] path, stripping Dune's [__<Member>] or [__] suffix
    ([ir__Backend_intf.cmi] -> ["Ir"], [autotune_core__.cmi] -> ["Autotune_core"]). *)

val load : string list -> t
(** Indexes the given [.cmi] paths for export resolution. *)

val resolve_value : t -> string list -> (unit, string) Base.Result.t
(** [resolve_value t segments] succeeds iff [segments] (length >= 2) resolves to an exported
    [Sig_value] in the loaded compiled interfaces. *)

val resolve_module : t -> string list -> (unit, string) Base.Result.t
(** [resolve_module t segments] succeeds iff [segments] (length >= 2) resolves to an exported
    [Sig_module] whose signature resolves cleanly in the loaded compiled interfaces. *)

val check_values :
  t ->
  root_aliases:(string * string list) list ->
  role:string ->
  string list list ->
  unresolved list
(** Checks every qualified value entry in a plain list of path segments against [t], expanding any
    leading shorthand module listed in [root_aliases]. Returns every entry that does not resolve to
    an exported value, in input order. *)

val check_modules :
  t ->
  root_aliases:(string * string list) list ->
  optional_roots:string list ->
  role:string ->
  (string * string list) list ->
  unresolved list
(** Checks every [(parent, subs)] module-export relationship against [t], skipping only parents in
    the closed [optional_roots] allowlist and expanding [parent] via [root_aliases]. Returns every
    [(parent, sub)] that does not resolve to an exported module, in input order. *)
