(** The tests that compile or execute kernel text they built themselves (gh-ocannl-1685).

    {!Codegen_text_scan} finds the tests that PIN emitted text. A second population breaks on a
    codegen change without pinning anything: the tests whose kernels did not come out of the
    [Assignments] pipeline. gh-ocannl-1338 renamed every GPU node identifier to [t_<name>] and ran
    all 103 text-pinning tests on CUDA and HIP; master still went red on CUDA, because
    [shipped_kernels_alone]'s staged callback writes [sk_staged[0] = 2.0f;] verbatim -- text no
    renderer renames -- and nothing listed it.

    A test reaches such text four ways, and the scan names which:

    - {b a staged callback}: it CONSTRUCTS a [Low_level.Staged_compilation], whose document the
      C-family renderers emit verbatim, invisible to every analysis and renamed by nothing — AND the
      file also reaches backend compilation or execution (gh-ocannl-2537). A pattern matching the
      constructor builds nothing and is not a member. Pure AST traversal, optimization, or in-memory
      rendering tests that construct a dummy [Staged_compilation] node to test opacity without
      reaching any backend compiler or executor are excluded so they do not inflate GPU
      kernel-execution targets.
    - {b an as-written lowering}: it makes a lowering of its own with [Context.lowering_as_written]
      (gh-ocannl-562) -- an IR shape the pipeline never emits, compiled as written by
      [Context.compile_lowered]. [Context.link_delta]'s [~as_written:true] links nothing and is not
      the seam.
    - {b a hand-built transform} (gh-ocannl-2669): a [lowered_transform] or [kernels_transform]
      argument to a Context or Context_driver compile returns a segment of its own. The closed
      reading follows whole-value local bindings, functions, segment-returning branches, lists,
      options, results, [map], [Scheduled.whole] and pipelines to [Low_level.Scheduled.cut],
      [build], [build_exn] or a record writing [llc]. Statement evidence comes from constructors or
      {!statement_builders} (including their [Ll_test] exports), also through [if], lists built by
      [::] and [@] joined by [Low_level.unflat_lines], and the combiner of [List.reduce_exn].
      Mapping input code, matching a statement or forwarding a parameter supplies no construction
      evidence. Recursive rewrites are excluded, including zero or barrier insertions in
      [model_default_fallback] and [schedule_pipelined_matmul]. The scan uses module-local syntax
      without types or argument substitution. A support value must reach the compile itself.
      [cpu_channel_vectors] leg 4 forwards a prefill through [run], so only the text census sees it.
    - {b through a harness}: it calls a value of a support module that does one of the above,
      directly or through further values -- [Ll_test.execute] reaches [Ll_test.link]'s seam call,
      and [Bench_harness.time_shipped_kernels] compiles each shipped kernel alone through it. A
      support value whose only kernel-text route is [Staged] (and which does not itself reach
      compilation or execution) counts only when the caller also reaches compilation or execution.

    The harness values are DERIVED, not listed: {!val-harness} reads the support modules handed over
    and closes both the kernel-text route set and the compilation-reach set under reference
    (preserving nested module paths such as [Kit.Inner.run]), so a new executing helper is on the
    frontier the day it is written. A support module's [include] or exported module alias passes its
    target module's values on, and a test reaches a harness module by a qualifier, an alias of one,
    an [open] or an [include].

    Module aliases, value bindings, and opens are resolved lexically in frame order through
    {!Lexical_scope}, so arbitrary-length alias chains ([module A = Context; ...; module E = D])
    resolve in one step, a later [open] of a known exporter overrides an earlier same-named binding,
    and nested opens or local shadowings stay scoped to their blocks.

    {1 Recognised forms (closed) for compilation/execution reach}

    A file (or harness value) reaches backend compilation or execution iff its AST contains at least
    one of:

    - a call of a {!seam_callees} value, the constructor of an {!As_written} lowering, together with
      an entry below that compiles it;
    - a direct backend compiler reference ({!compiler_entries});
    - an identifier matching {!compile_entries} (under lexical module-alias and [open]/[include]
      resolution, including functor applications such as [module A = Autotune.Make (D)] and
      [open Autotune; module Search = Make (D)]):
      [Context.{compile, compile_outcome, run, dispatch, compile_lowered, compile_lowered_outcome,
       link, link_outcome}],
      [Train.{to_routine, run, run_once, forward_once, update_once, init_params, tune_placements}],
      [Placement_tuning.tune_placements],
      [Autotune.Context_driver.{compile, compile_outcome, dispatch, compile_lowered_outcome,
       link_outcome}],
      [Autotune.{compile_advisory, model_default, seeded_default, untuned_compile, time_routine,
       tune, tune_deferred, compile_deferred}] (directly or via [Autotune.Make]),
      [Mixed_prec.{scaled_step, gated_step}],
      [Calibrate.{stream, working_set, issue_sweep, launch_sweep}], or
      [<Backend>_b.{compile_lowered, link}] for each backend in {!Rerun_aliases.backends} ([Cc_b],
      [Multidev_cc_b], [Cuda_b], [Hip_b], [Metal_b]);
    - a [compile_lowered] or [link] reference on an unpacked first-class backend module: one
      unpacked via [let (module B) = ...], [let module B = (val ...)], [match ...],
      [open (val ...)], or a parameter from
      [Backends.{backend_module, impl_of_backend, unwrap, pair_contexts}], from a [.bi_module] field
      of a backend-impl carrier (or qualified [Backends.bi_module]), from a packed named backend
      module, from an inline [{ f = ... }] / [{ q = ... }] callback passed directly to
      [Backends.{with_backend, query}] or to a lexical value alias of one (including chains through
      local [let] bindings, local modules, support modules, type constraints/coercions, and
      [let open]/[let module] wrappers), or carrying an [Ir.Backend_intf.Backend] /
      [Backends.backend_module] / [Backends.backend_impl] type annotation (looking up or unpacking
      the backend module without reaching [compile_lowered] or [link], or unpacking an unrelated
      record's bare [bi_module] field, does NOT qualify);
    - a reference to a support-library harness value whose derived closure reaches any of the above.

    {1 Deliberate boundaries}

    - Granularity is file-wide: any compilation/execution reach anywhere in a file qualifies every
      [Staged_compilation] construction in that file. A spurious member in a mixed file costs one
      run; a missing one is the gh-ocannl-1338 red.
    - In-memory renderers ([C_syntax.compile_proc], [C_syntax.compile_main], [Low_level.to_doc],
      [Canonical_render.emit]) are NOT backend compilation/execution entries; tests using them are
      covered by {!Codegen_text_scan}'s text-pinning census instead.
    - Support-module [open] shadowing derives nested submodule names from every exported value key
      in [harness.exported] (which records every exported key across [values], [compilers],
      [backend_carriers], [backend_callbacks], and pure bindings), so opening a support module
      shadows earlier same-named module bindings for any value-exporting submodule (pure or
      executing). Support-module [.mli] hiding and value-free (empty or type-only) submodules are
      not modelled separately (in well-typed OCaml a value-free submodule cannot be called for a
      value). A support submodule sharing a canonical library module's name ([Context], [Backends],
      [Cc_backend], ...) is still suffix-matched against library entries, because resolved harness
      paths and speculative library/open paths share the same candidate list.
    - Callback-dispatcher provenance tracks direct value aliases of [Backends.{with_backend, query}]
      (including lexical chains, local/support module exports, and transparent
      [open]/[let]/[let module]/constraint wrappers); partial applications (such as
      [let run = Backends.with_backend ctx]), eta-expanded wrapper functions
      ([let dispatch w op = Backends.with_backend w op]), and callback records bound to a variable
      outside the call site are outside this closed list.
    - Compilation hidden behind an unlisted library wrapper outside the scanned support roots (not
      in {!compile_entries} and not in a [(library)] module handed to {!val-harness}), or a
      first-class backend module passed across an unannotated helper function boundary, is outside
      this closed list. Attributes (such as docstrings) are skipped.

    {1 The tests calling a backend's compiler themselves}

    A third population breaks on a change that is not to the renderers at all -- to a backend's
    builtins prelude, its compiler flags, how its compiler is resolved -- and pins nothing either:
    the tests that hand source of their own to a backend's compiler, the way [test_shared_builtins]
    compiles [Builtins_cc.source] and a probe of its own with [Cc_backend.compiler_command]
    (gh-ocannl-1772). The scan recognises them by a separate route, {b a compiler call}: a reference
    to one of {!compiler_entries}, the values through which a test reaches a backend's compiler,
    which names the backend. The entries are spellings, as the two seams above are; what keeps them
    from going stale silently is [codegen_text_inventory]'s claim that each is still spelled by some
    source it reads ({!entries_named}). A harness value calling a compiler puts its callers on the
    list as it does for the other routes, and {!base_routes} tells the populations apart. *)

open Base
open Ppxlib.Parsetree
module Asttypes = Ppxlib.Asttypes
module Longident = Ppxlib.Longident

(** A route to self-built kernel text, as the inventory prints it. *)
type route =
  | Staged  (** constructs a [Staged_compilation] *)
  | As_written  (** makes a lowering of its own with [lowering_as_written] *)
  | Transform  (** hands a hand-built segment to a compile through a transform *)
  | Compiles of string  (** references a {!compiler_entries} value of this backend *)
  | Through of string  (** references this harness value, as [Module.value] *)

let compare_route : route -> route -> int = Poly.compare

let route_name = function
  | Staged -> "staged callback"
  | As_written -> "as-written lowering"
  | Transform -> "hand-built transform"
  | Compiles backend -> "calls " ^ backend ^ "'s compiler"
  | Through value -> "through " ^ value

(** Whether a base route is a kernel built outside the pipeline (the gh-ocannl-1685 population). *)
let builds_kernel_text = function
  | Staged | As_written | Transform -> true
  | Compiles _ | Through _ -> false

(** The backend whose compiler a base route calls (the gh-ocannl-1772 population). *)
let compiler_of = function
  | Compiles backend -> Some backend
  | Staged | As_written | Transform | Through _ -> None

type entry = { entry_backend : string; entry_path : string list }
(** A value through which a test reaches [entry_backend]'s compiler with source of its own, spelled
    as the module path suffix that names it: [Cc.compiler_command] under
    [module Cc = Context.Cc_backend] expands to a path ending in [Cc_backend.compiler_command]. *)

(** The compiler entry points. cc's are the backend's own interface: the command its kernels are
    built with and the flags passed after it, which a test pastes into a shell command of its own.
    The GPU backends' are where a test reaches the runtime compiler: [Nvrtc]'s call, HIP's
    production seam assembling hiprtc's options, and Metal's library-from-source. *)
let compiler_entries =
  [
    { entry_backend = "cc"; entry_path = [ "Cc_backend"; "compiler_command" ] };
    { entry_backend = "cc"; entry_path = [ "Cc_backend"; "kernel_compiler_flags" ] };
    { entry_backend = "cc"; entry_path = [ "Cc_backend"; "kernel_link_flags" ] };
    { entry_backend = "cuda"; entry_path = [ "Nvrtc"; "compile_to_ptx" ] };
    { entry_backend = "hip"; entry_path = [ "Hip_backend"; "Impl"; "hip_to_code" ] };
    { entry_backend = "metal"; entry_path = [ "Library"; "on_device" ] };
  ]

let entry_name entry = String.concat ~sep:"." entry.entry_path

let named_backend_modules =
  List.map Rerun_aliases.backends ~f:(fun backend -> String.capitalize backend ^ "_b")

let backend_ops = [ "compile_lowered"; "link" ]

(** Values that select or unpack a first-class backend module or backend impl without compiling on
    their own; a [compile_lowered] or [link] call on the resulting unpacked module qualifies
    [Staged]. *)
let backend_selector_entries =
  [
    [ "Backends"; "backend_module" ];
    [ "Backends"; "impl_of_backend" ];
    [ "Backends"; "unwrap" ];
    [ "Backends"; "pair_contexts" ];
  ]

let backend_callback_entries = [ [ "Backends"; "with_backend" ]; [ "Backends"; "query" ] ]

(** Role of a library compilation/execution entry point (audit TS-7, ahrefs/ocannl#2939):
    [Direct_execute] entries both qualify [Staged] kernel-execution reach here and serve as the
    library execution forms of {!Tensorized_census_scan.val-forms}; [Compile] entries qualify
    compilation/execution reach here only. *)
type entry_role = Compile | Direct_execute

type compile_entry = { entry_path : string list; role : entry_role }

(** Closed table of backend compilation and execution entry points outside the scanned support
    roots, each carrying its {!entry_role}. Every path is verified against compiled [.cmi]
    interfaces by [codegen_text_inventory]. *)
let entries : compile_entry list =
  let entry role entry_path = { entry_path; role } in
  let autotune_make_fns =
    [
      "compile_advisory";
      "model_default";
      "seeded_default";
      "untuned_compile";
      "time_routine";
      "tune";
      "tune_deferred";
      "compile_deferred";
    ]
  in
  (* [Autotune.Context_driver] is sealed to [Autotune_types.Driver], which executes through
     [dispatch] alone: [Context.run] is no member of it, so an open of the driver neither supplies
     [run] nor shadows another module's. *)
  let driver_fns = [ "compile"; "compile_outcome"; "dispatch" ] in
  let driver_stage_fns = [ "compile_lowered_outcome"; "link_outcome" ] in
  let stage_fns = [ "compile_lowered"; "link" ] @ driver_stage_fns in
  entry Direct_execute [ "Context"; "run" ]
  :: List.map (driver_fns @ stage_fns) ~f:(fun fn -> entry Compile [ "Context"; fn ])
  @ List.map (driver_fns @ driver_stage_fns) ~f:(fun fn ->
      entry Compile [ "Autotune"; "Context_driver"; fn ])
  @ [
      entry Compile [ "Train"; "to_routine" ];
      entry Direct_execute [ "Train"; "run" ];
      entry Direct_execute [ "Train"; "run_once" ];
      entry Direct_execute [ "Train"; "forward_once" ];
      entry Direct_execute [ "Train"; "update_once" ];
      entry Compile [ "Train"; "init_params" ];
      entry Compile [ "Train"; "tune_placements" ];
      entry Compile [ "Placement_tuning"; "tune_placements" ];
      entry Compile [ "Mixed_prec"; "scaled_step" ];
      entry Compile [ "Mixed_prec"; "gated_step" ];
      entry Compile [ "Calibrate"; "stream" ];
      entry Compile [ "Calibrate"; "working_set" ];
      entry Compile [ "Calibrate"; "issue_sweep" ];
      entry Compile [ "Calibrate"; "launch_sweep" ];
    ]
  @ List.concat_map named_backend_modules ~f:(fun m ->
      List.map backend_ops ~f:(fun op -> entry Compile [ m; op ]))
  @ List.map autotune_make_fns ~f:(fun fn -> entry Compile [ "Autotune"; fn ])
  @ List.map autotune_make_fns ~f:(fun fn -> entry Compile [ "Autotune"; "Make"; fn ])
  @ List.map autotune_make_fns ~f:(fun fn -> entry Compile [ "Autotune_core"; "Make"; fn ])

(** Closed list of backend compilation and execution entry points outside the scanned support roots.
    Derived from {!entries}. A [Staged_compilation] construction counts toward the GPU
    kernel-execution census only when its file also reaches at least one of these, a
    {!compiler_entries} reference, a [compile_lowered]/[link] call on an unpacked first-class
    backend module, or a support-library harness value closing onto one (gh-ocannl-2537). *)
let compile_entries : string list list = List.map entries ~f:(fun e -> e.entry_path)

(** The [Direct_execute] subset of {!entries}, consumed by {!Tensorized_census_scan.val-forms}. *)
let execute_entries : string list list =
  List.filter_map entries ~f:(function
    | { entry_path; role = Direct_execute } -> Some entry_path
    | { role = Compile; _ } -> None)

(** Known parent-module -> exported-submodule relationships among library modules, used so a later
    [open] of an exporting module overrides an earlier local module binding of that submodule name
    (for example [module Train = struct end; open Ocannl; Train.run_once]). *)
let known_library_exports : (string * string list) list =
  [
    ("Ocannl", [ "Train"; "Placement_tuning"; "Calibrate"; "Mixed_prec" ]);
    ("Context", [ "Backends"; "Cc_backend" ]);
    ("Backends", named_backend_modules);
    ("Autotune", [ "Make"; "Context_driver" ]);
    ("Autotune_core", [ "Make" ]);
    ("Hip_backend", [ "Impl" ]);
    ("Cudajit", [ "Nvrtc" ]);
    ("Metal", [ "Library" ]);
    ("Ir", [ "Backend_intf" ]);
  ]

(** The spellings the two direct routes are recognized by: [Low_level.t]'s constructor and
    [Context]'s function making a lowering of hand-built code. *)
let staged_constructor = "Staged_compilation"

let seam_callees = [ "lowering_as_written" ]

(** Shorthand leading modules used in {!compile_entries}, {!backend_selector_entries},
    {!backend_callback_entries}, and {!known_library_exports}, mapped to their top-level library
    paths for compiled-interface ([.cmi]) verification in [codegen_text_inventory]
    (ahrefs/ocannl#2857). Every intermediate module in these targets is itself verified through
    {!known_library_exports}. *)
let entry_root_aliases : (string * string list) list =
  [
    ("Backends", [ "Context"; "Backends" ]);
    ("Train", [ "Ocannl"; "Train" ]);
    ("Placement_tuning", [ "Ocannl"; "Placement_tuning" ]);
    ("Calibrate", [ "Ocannl"; "Calibrate" ]);
    ("Mixed_prec", [ "Ocannl"; "Mixed_prec" ]);
  ]
  @ List.map named_backend_modules ~f:(fun m -> (m, [ "Context"; "Backends"; m ]))

(** Closed allowlist of optional or external backend roots in {!known_library_exports} whose [.cmi]
    interfaces are not built on every host; their {!compiler_entries} are verified by
    {!entries_named} instead. Any other parent in {!known_library_exports} must resolve in the
    compiled interfaces. *)
let optional_backend_export_roots : string list = [ "Hip_backend"; "Cudajit"; "Metal" ]

(** A source module's name: [ll_test.ml] is [Ll_test], and a [(select)] arm [x.real.ml] or
    [x.missing.ml] is the module [X] it stands for. *)
let module_name_of_path path =
  let base = match String.rsplit2 path ~on:'/' with Some (_, base) -> base | None -> path in
  let stem = String.chop_suffix_if_exists base ~suffix:".ml" in
  let stem =
    List.fold [ ".real"; ".missing" ] ~init:stem ~f:(fun stem suffix ->
        String.chop_suffix_if_exists stem ~suffix)
  in
  String.capitalize stem

type harness = {
  modules : Set.M(String).t;  (** every support module read, executing or not *)
  values : route list Map.M(String).t;
      (** every value of them reaching self-built kernel text, as [Module(.Sub)*.value], with the
          routes that put it there: the frontier the census was taken with *)
  compilers : Set.M(String).t;
      (** every value of them reaching backend compilation or execution, as [Module(.Sub)*.value]:
          used to qualify [Staged_compilation] constructions in callers (gh-ocannl-2537) *)
  backend_carriers : Set.M(String).t;
      (** every exported value of them carrying a packed backend module or backend impl, as
          [Module(.Sub)*.value] *)
  backend_callbacks : Set.M(String).t;
      (** every exported value of them directly aliasing a {!backend_callback_entries} dispatcher,
          as [Module(.Sub)*.value] *)
  exported : Set.M(String).t;
      (** every exported value of them (including pure / empty-route bindings), as
          [Module(.Sub)*.value], so a later [open] of a pure support module shadows earlier opens *)
}

let empty_harness =
  {
    modules = Set.empty (module String);
    values = Map.empty (module String);
    compilers = Set.empty (module String);
    backend_carriers = Set.empty (module String);
    backend_callbacks = Set.empty (module String);
    exported = Set.empty (module String);
  }

(** The nested submodule paths present in [harness] (every [Parent.Sub] prefix of a key in
    [harness.exported], which records every exported value key across [values], [compilers],
    [backend_carriers], [backend_callbacks], and pure bindings), as a set of dot-joined module
    paths. *)
let harness_submodules harness =
  let add_key acc key =
    match List.rev (String.split key ~on:'.') with
    | _ :: rev_mods ->
        let rec add_prefixes acc prefix = function
          | [] -> acc
          | seg :: rest ->
              let next = if String.is_empty prefix then seg else prefix ^ "." ^ seg in
              let acc = if String.is_empty prefix then acc else Set.add acc next in
              add_prefixes acc next rest
        in
        add_prefixes acc "" (List.rev rev_mods)
    | [] -> acc
  in
  Set.fold harness.exported ~init:(Set.empty (module String)) ~f:add_key

(** Keep suffixes of length at most 2 when combining consecutive [open]s so the candidate set stays
    linear in the number of opens without dropping any 1- or 2-component entry prefix. Explicit
    [Ldot] chains are not truncated. *)
let cap_open_prefix path =
  let len = List.length path in
  if len <= 2 then path else List.drop path (len - 2)

let dedup_paths paths = List.dedup_and_sort paths ~compare:(List.compare String.compare)

type local_val_info = {
  name : string;
  is_carrier : bool;
  is_callback : bool;
  is_final : bool;
  routes : route list;
  compiles : bool;
}

type local_member =
  | Local_val of local_val_info
  | Local_mod of string * mod_denotes
  | Local_include of mod_denotes

and local_struct = local_member list
(** Exported members of a local [struct ... end], stored latest-first in lexical order. *)

and mod_denotes =
  | Paths of string list list
  | Self_sub of string list * bool * local_struct
      (** [(prefix, is_final_mod, members)] for a nested module inside the harness module currently
          being scanned *)
  | Local_struct of local_struct
      (** a local [struct ... end] whose exported values, submodules, and includes are known *)
  | Unpacked_backend
  | Shadowed

type entry_kind = Carrier | Callback | Library
type val_lookup = Val_hit | Val_shadowed | Val_not_found

let rec included_paths_of members =
  List.concat_map members ~f:(function
    | Local_include (Paths ps) -> ps
    | Local_include (Local_struct sub | Self_sub (_, _, sub)) -> included_paths_of sub
    | Local_val _ | Local_mod _ | Local_include (Unpacked_backend | Shadowed) -> [])

let with_parent_finality parent_final = function
  | Self_sub (prefix, is_final, members) -> Self_sub (prefix, parent_final && is_final, members)
  | (Paths _ | Local_struct _ | Unpacked_backend | Shadowed) as d -> d

(* Keep evidence of construction local to a binding. Publishing it as a route before seeing the
   compile would put every caller of a pure support builder on the frontier. *)
type construction = Statement | Segment | Neither

let statement_builders =
  [
    "set";
    "zero";
    "seq";
    "if_at";
    "if_";
    "loop";
    "loop_n";
    "set_at";
    "declare_local";
    "set_from_vec";
    "set_next";
    "scan";
    "scatter";
    "scatter_add";
    "tile_mma";
    "if_idx";
  ]
  |> List.concat_map ~f:(fun name -> [ [ "Ll_builders"; name ]; [ "Ll_test"; name ] ])

let transform_compiles =
  List.filter compile_entries ~f:(fun path ->
      match List.rev path with
      | ("compile" | "compile_outcome" | "compile_lowered" | "compile_lowered_outcome")
        :: ("Context" | "Context_driver")
        :: _ ->
          true
      | _ -> false)

type top_self_info = {
  construction : construction Lazy.t;
  bid : int;
  key : string;
  is_final : bool;
  routes : route list;
  compiles : bool;
  is_carrier : bool;
  is_callback : bool;
}
(** A binding of the harness module currently being scanned: its unique binding id, exported key,
    whether it is still the structure's final visible binding of that name (never rebound or
    followed by an [include]), the routes and compilation reach computed for that specific binding,
    and whether it carries a backend module/impl or directly aliases a callback dispatcher. *)

type val_denotes =
  | Local
  | Builder of construction Lazy.t
  | Backend_val
  | Backend_callback
  | Top_self of top_self_info
  | Opened of mod_denotes
  | Mod_bound of mod_denotes

(* Sentinel keys in [Lexical_scope.env.frames] carrying active [open]s and module bindings in exact
   lexical order; they contain ['$'] so they can never collide with an OCaml identifier. *)
let open_frame_key = "$open"
let mod_frame_key name = "$mod:" ^ name

let push_open env m =
  Lexical_scope.push_frame env (Map.singleton (module String) open_frame_key (Opened m))

let push_mod_frame env name m =
  Lexical_scope.push_frame env (Map.singleton (module String) (mod_frame_key name) (Mod_bound m))

let active_opens (env : (val_denotes, mod_denotes) Lexical_scope.env) =
  List.filter_map env.frames ~f:(fun frame ->
      match Map.find frame open_frame_key with Some (Opened m) -> Some m | _ -> None)

let matches_any_entry candidates entries =
  List.exists entries ~f:(fun entry_path ->
      List.exists candidates ~f:(fun candidate ->
          List.is_suffix candidate ~suffix:entry_path ~equal:String.equal))

let compiler_entries_matching candidates =
  List.filter compiler_entries ~f:(fun entry ->
      List.exists candidates ~f:(fun candidate ->
          List.is_suffix candidate ~suffix:entry.entry_path ~equal:String.equal))

(** If a non-empty prefix [pref] of [entry_path] (leaving a non-empty [rest]) is a suffix of
    [included_path], returns [Some rest]. For example, [~included_path:["Ocannl"; "Train"]] and
    [~entry_path:["Train"; "run_once"]] yields [Some ["run_once"]]. *)
let relative_suffix_under ~included_path ~entry_path =
  let rec split acc = function
    | [] | [ _ ] -> None
    | seg :: rest ->
        let pref = List.rev (seg :: acc) in
        if List.is_suffix included_path ~suffix:pref ~equal:String.equal then Some rest
        else split (seg :: acc) rest
  in
  split [] entry_path

(** The longest suffix of [path] starting at a known harness module in [known], joined with dots
    (for example [Test_support.Kit.Pure] -> [Some "Kit.Pure"]). Taking the leftmost known harness
    module preserves nested paths even when a nested submodule shares a name with another top-level
    support file. *)
let rec harness_path_of ~known = function
  | [] -> None
  | m :: rest when known m -> Some (String.concat ~sep:"." (m :: rest))
  | _ :: rest -> harness_path_of ~known rest

let is_backend_op name = List.mem backend_ops name ~equal:String.equal

let var_name_of_pat pat =
  match pat.ppat_desc with
  | Ppat_var { txt; _ } -> Some txt
  | Ppat_constraint ({ ppat_desc = Ppat_var { txt; _ }; _ }, _) -> Some txt
  | _ -> None

let structure_final_indices items =
  List.foldi items
    ~init:(Map.empty (module String), Map.empty (module String), -1)
    ~f:(fun idx (last_val, last_mod, last_inc) item ->
      match item.pstr_desc with
      | Pstr_value (_, bindings) ->
          let vs = Lexical_scope.pattern_vars (List.map bindings ~f:(fun b -> b.pvb_pat)) in
          let last_val = List.fold vs ~init:last_val ~f:(fun m v -> Map.set m ~key:v ~data:idx) in
          (last_val, last_mod, last_inc)
      | Pstr_primitive { pval_name = { txt; _ }; _ } ->
          (Map.set last_val ~key:txt ~data:idx, last_mod, last_inc)
      | Pstr_module { pmb_name = { txt = Some name; _ }; _ } ->
          (last_val, Map.set last_mod ~key:name ~data:idx, last_inc)
      | Pstr_recmodule mbs ->
          let last_mod =
            List.fold mbs ~init:last_mod ~f:(fun m mb ->
                match mb.pmb_name.txt with Some name -> Map.set m ~key:name ~data:idx | None -> m)
          in
          (last_val, last_mod, last_inc)
      | Pstr_include _ -> (last_val, last_mod, idx)
      | _ -> (last_val, last_mod, last_inc))

(** Walks a structure with {!Lexical_scope.scoped}, resolving module aliases, value bindings, and
    opens in lexical frame order while tracking nested harness module paths, unpacked first-class
    backend modules, kernel-text routes, compiler entries, and compilation reach. *)
let make_walker ~harness ~self ~on_item ~on_include ~on_clear_prefix =
  let known m = Set.mem harness.modules m in
  let submodules = harness_submodules harness in
  let routes = ref [] in
  let compiles = ref false in
  let entries_found = ref [] in
  let exclude_key : string option ref = ref None in
  let exclude_id : int option ref = ref None in
  let next_binding_id = ref 0 in
  let fresh_binding_id () =
    Int.incr next_binding_id;
    !next_binding_id
  in
  let expr_depth = ref 0 in
  let module_prefix : string list ref = ref [] in
  let cur_item_idx = ref 0 in
  let cur_last_val = ref (Map.empty (module String)) in
  let cur_last_mod = ref (Map.empty (module String)) in
  let cur_last_include = ref (-1) in
  let cur_self_members : local_member list ref = ref [] in
  let last_walked_members : local_member list option ref = ref None in
  let enclosing_final = ref true in
  let in_open = ref false in
  let is_harness_carrier_path ps v =
    List.exists ps ~f:(fun p ->
        match harness_path_of ~known p with
        | Some hp -> Set.mem harness.backend_carriers (hp ^ "." ^ v)
        | None -> false)
  in
  let is_harness_callback_path ps v =
    List.exists ps ~f:(fun p ->
        match harness_path_of ~known p with
        | Some hp -> Set.mem harness.backend_callbacks (hp ^ "." ^ v)
        | None -> false)
  in
  let is_harness_exported_path ps v =
    List.exists ps ~f:(fun p ->
        match harness_path_of ~known p with
        | Some hp -> Set.mem harness.exported (hp ^ "." ^ v)
        | None -> false)
  in
  let is_final_val_export v =
    !enclosing_final && !cur_item_idx > !cur_last_include
    && match Map.find !cur_last_val v with Some last -> !cur_item_idx >= last | None -> false
  in
  let is_final_mod_export name =
    !enclosing_final && !cur_item_idx > !cur_last_include
    && match Map.find !cur_last_mod name with Some last -> !cur_item_idx >= last | None -> false
  in
  let keep_key key =
    match !exclude_key with None -> true | Some self_key -> not (String.equal key self_key)
  in
  let record_harness_key key =
    if keep_key key then (
      let hit = ref false in
      if Map.mem harness.values key then (
        routes := Through key :: !routes;
        hit := true);
      if Set.mem harness.compilers key then (
        compiles := true;
        hit := true);
      !hit || Set.mem harness.exported key)
    else false
  in
  let record_candidates candidates =
    let direct = compiler_entries_matching candidates in
    let hit_direct = not (List.is_empty direct) in
    if hit_direct then (
      entries_found := direct @ !entries_found;
      routes := List.map direct ~f:(fun e -> Compiles e.entry_backend) @ !routes;
      compiles := true);
    let hit_compile = matches_any_entry candidates compile_entries in
    if hit_compile then compiles := true;
    hit_direct || hit_compile
  in
  let emit_lib_path_under target_prefix p =
    List.iter compile_entries ~f:(fun entry_path ->
        Option.iter (relative_suffix_under ~included_path:p ~entry_path) ~f:(fun rest ->
            on_item
              (target_prefix ^ "." ^ String.concat ~sep:"." rest)
              ~routes:[] ~compiles:true ~carrier:false ~callback:false));
    List.iter compiler_entries ~f:(fun entry ->
        Option.iter (relative_suffix_under ~included_path:p ~entry_path:entry.entry_path)
          ~f:(fun rest ->
            on_item
              (target_prefix ^ "." ^ String.concat ~sep:"." rest)
              ~routes:[ Compiles entry.entry_backend ] ~compiles:true ~carrier:false ~callback:false));
    List.iter backend_selector_entries ~f:(fun entry_path ->
        Option.iter (relative_suffix_under ~included_path:p ~entry_path) ~f:(fun rest ->
            on_item
              (target_prefix ^ "." ^ String.concat ~sep:"." rest)
              ~routes:[] ~compiles:false ~carrier:true ~callback:false));
    List.iter backend_callback_entries ~f:(fun entry_path ->
        Option.iter (relative_suffix_under ~included_path:p ~entry_path) ~f:(fun rest ->
            on_item
              (target_prefix ^ "." ^ String.concat ~sep:"." rest)
              ~routes:[] ~compiles:false ~carrier:false ~callback:true))
  in
  let emit_reexport_paths m_self rev_pref ps =
    let pref_str = String.concat ~sep:"." (m_self :: List.rev rev_pref) in
    List.iter ps ~f:(fun p ->
        Option.iter (harness_path_of ~known p) ~f:(fun inc -> on_include rev_pref inc);
        emit_lib_path_under pref_str p)
  in
  let rec emit_local_members m_self target_rev_prefix members =
    let target_prefix = String.concat ~sep:"." (m_self :: List.rev target_rev_prefix) in
    List.iter (List.rev members) ~f:(function
      | Local_val
          { name = v; is_carrier; is_callback; routes = item_routes; compiles = item_compiles; _ }
        ->
          on_item
            (target_prefix ^ "." ^ v)
            ~routes:item_routes ~compiles:item_compiles ~carrier:is_carrier ~callback:is_callback
      | Local_mod (sub, d) -> (
          let sub_rev = sub :: target_rev_prefix in
          let sub_prefix = target_prefix ^ "." ^ sub in
          on_clear_prefix sub_rev;
          match d with
          | Self_sub (prefix, true, _) -> on_include sub_rev (String.concat ~sep:"." prefix)
          | Local_struct sub_m | Self_sub (_, false, sub_m) ->
              emit_local_members m_self sub_rev sub_m
          | Paths ps -> emit_reexport_paths m_self sub_rev ps
          | Unpacked_backend ->
              List.iter backend_ops ~f:(fun op ->
                  on_item
                    (sub_prefix ^ "." ^ op)
                    ~routes:[] ~compiles:true ~carrier:false ~callback:false)
          | Shadowed -> ())
      | Local_include d -> (
          match d with
          | Self_sub (prefix, true, _) ->
              on_include target_rev_prefix (String.concat ~sep:"." prefix)
          | Local_struct sub_m | Self_sub (_, false, sub_m) ->
              emit_local_members m_self target_rev_prefix sub_m
          | Paths ps -> emit_reexport_paths m_self target_rev_prefix ps
          | Unpacked_backend ->
              List.iter backend_ops ~f:(fun op ->
                  on_item
                    (target_prefix ^ "." ^ op)
                    ~routes:[] ~compiles:true ~carrier:false ~callback:false)
          | Shadowed -> ()))
  in
  let rec is_inline_structure me =
    match me.pmod_desc with
    | Pmod_structure _ -> true
    | Pmod_constraint (inner, _) -> is_inline_structure inner
    | _ -> false
  in
  let record_reexport ~emit_local m =
    match self with
    | None -> ()
    | Some m_self -> (
        let prefix_str = String.concat ~sep:"." (m_self :: List.rev !module_prefix) in
        match m with
        | Some (Paths ps) -> emit_reexport_paths m_self !module_prefix ps
        | Some (Self_sub (prefix, true, _)) ->
            on_include !module_prefix (String.concat ~sep:"." prefix)
        | Some (Self_sub (_, false, members)) -> emit_local_members m_self !module_prefix members
        | Some (Local_struct members) when emit_local ->
            emit_local_members m_self !module_prefix members
        | Some Unpacked_backend ->
            List.iter backend_ops ~f:(fun op ->
                on_item
                  (prefix_str ^ "." ^ op)
                  ~routes:[] ~compiles:true ~carrier:false ~callback:false)
        | Some (Local_struct _ | Shadowed) | None -> ())
  in
  let is_known_module_export parent_path sub =
    let library_export =
      match List.last parent_path with
      | Some parent -> (
          match List.Assoc.find known_library_exports parent ~equal:String.equal with
          | Some exports -> List.mem exports sub ~equal:String.equal
          | None -> false)
      | None -> false
    in
    let harness_export =
      match harness_path_of ~known (parent_path @ [ sub ]) with
      | Some full -> Set.mem submodules full
      | None -> (
          match List.last parent_path with
          | Some ("Test_support" | "Test_utils") -> known sub
          | _ -> false)
    in
    library_export || harness_export
  in
  let rec sub_local_struct members name =
    match members with
    | [] -> []
    | Local_mod (n, (Local_struct s | Self_sub (_, _, s))) :: _ when String.equal n name -> s
    | Local_mod (n, _) :: _ when String.equal n name -> []
    | Local_include (Local_struct sub | Self_sub (_, _, sub)) :: rest -> (
        match sub_local_struct sub name with [] -> sub_local_struct rest name | s -> s)
    | _ :: rest -> sub_local_struct rest name
  in
  let lookup_mod_in_members ~allow_unqualified_include members name =
    let rec go = function
      | [] -> None
      | Local_mod (n, m) :: _ when String.equal n name -> Some m
      | Local_include (Local_struct sub) :: rest -> (
          match go sub with Some _ as found -> found | None -> go rest)
      | Local_include (Self_sub (prefix, is_final_mod, sub)) :: rest -> (
          match Option.map (go sub) ~f:(with_parent_finality is_final_mod) with
          | Some _ as found -> found
          | None ->
              let full = String.concat ~sep:"." (prefix @ [ name ]) in
              if is_final_mod && Set.mem submodules full then
                Some (Self_sub (prefix @ [ name ], is_final_mod, sub_local_struct sub name))
              else go rest)
      | Local_include (Paths ps) :: rest ->
          let exported =
            List.filter_map ps ~f:(fun p ->
                Option.some_if (is_known_module_export p name) (p @ [ name ]))
          in
          if not (List.is_empty exported) then Some (Paths (dedup_paths exported)) else go rest
      | _ :: rest -> go rest
    in
    match go members with
    | Some _ as found -> found
    | None when allow_unqualified_include -> (
        match included_paths_of members with
        | [] -> None
        | ps -> Some (Paths (dedup_paths (List.map ps ~f:(fun p -> p @ [ name ])))))
    | None -> None
  in
  let harness_entry_hit ~kind ps v =
    match kind with
    | Carrier -> is_harness_carrier_path ps v
    | Callback -> is_harness_callback_path ps v
    | Library -> false
  in
  let rec check_members_entries ~kind members v entries =
    match members with
    | [] -> Val_not_found
    | Local_val { name = n; is_carrier; is_callback; _ } :: _ when String.equal n v ->
        let hit =
          match kind with Carrier -> is_carrier | Callback -> is_callback | Library -> false
        in
        if hit then Val_hit else Val_shadowed
    | Local_include (Paths ps) :: rest ->
        let cands = dedup_paths (List.map ps ~f:(fun p -> p @ [ v ])) in
        if matches_any_entry cands entries || harness_entry_hit ~kind ps v then Val_hit
        else if is_harness_exported_path ps v then Val_shadowed
        else check_members_entries ~kind rest v entries
    | Local_include Unpacked_backend :: rest ->
        if is_backend_op v then Val_shadowed else check_members_entries ~kind rest v entries
    | Local_include (Local_struct sub | Self_sub (_, _, sub)) :: rest -> (
        match check_members_entries ~kind sub v entries with
        | (Val_hit | Val_shadowed) as r -> r
        | Val_not_found -> check_members_entries ~kind rest v entries)
    | _ :: rest -> check_members_entries ~kind rest v entries
  in
  let rec record_in_members ~self_prefix members name =
    match members with
    | [] -> Val_not_found
    | Local_val
        {
          name = n;
          is_final = is_final_val;
          routes = binding_routes;
          compiles = binding_compiles;
          _;
        }
      :: _
      when String.equal n name ->
        (if not (List.is_empty binding_routes) then
           match self_prefix with
           | Some (prefix, true) when is_final_val ->
               let key = prefix ^ "." ^ name in
               if keep_key key then routes := Through key :: !routes
           | _ -> routes := binding_routes @ !routes);
        if binding_compiles then compiles := true;
        if (not (List.is_empty binding_routes)) || binding_compiles then Val_hit else Val_shadowed
    | Local_include Unpacked_backend :: rest ->
        if is_backend_op name then (
          compiles := true;
          Val_hit)
        else record_in_members ~self_prefix rest name
    | Local_include (Self_sub (prefix, is_final_mod, sub)) :: rest -> (
        let pstr = String.concat ~sep:"." prefix in
        let parent_final = match self_prefix with Some (_, pf) -> pf | None -> true in
        match
          record_in_members ~self_prefix:(Some (pstr, parent_final && is_final_mod)) sub name
        with
        | (Val_hit | Val_shadowed) as r -> r
        | Val_not_found -> record_in_members ~self_prefix rest name)
    | Local_include (Local_struct sub) :: rest -> (
        match record_in_members ~self_prefix:None sub name with
        | (Val_hit | Val_shadowed) as r -> r
        | Val_not_found -> record_in_members ~self_prefix rest name)
    | Local_include (Paths ps) :: rest ->
        let candidates = dedup_paths (List.map ps ~f:(fun p -> p @ [ name ])) in
        let hit_entry = record_candidates candidates in
        let hit_harness =
          List.fold ps ~init:false ~f:(fun acc p ->
              match harness_path_of ~known p with
              | Some hp -> record_harness_key (hp ^ "." ^ name) || acc
              | None -> acc)
        in
        if hit_entry || hit_harness then Val_hit else record_in_members ~self_prefix rest name
    | _ :: rest -> record_in_members ~self_prefix rest name
  in
  let walker =
    object (self_obj)
      inherit [val_denotes, mod_denotes] Lexical_scope.scoped as super
      method local = Local
      method! shadowed = Some Shadowed
      method! attribute _ a = a

      method! structure env items =
        if Option.is_some self && !expr_depth = 0 then (
          let saved_idx = !cur_item_idx
          and saved_val = !cur_last_val
          and saved_mod = !cur_last_mod
          and saved_inc = !cur_last_include
          and saved_members = !cur_self_members in
          let last_val, last_mod, last_inc = structure_final_indices items in
          cur_item_idx := 0;
          cur_last_val := last_val;
          cur_last_mod := last_mod;
          cur_last_include := last_inc;
          cur_self_members := [];
          let res = super#structure env items in
          let walked = !cur_self_members in
          cur_item_idx := saved_idx;
          cur_last_val := saved_val;
          cur_last_mod := saved_mod;
          cur_last_include := saved_inc;
          cur_self_members := saved_members;
          last_walked_members := Some walked;
          res)
        else super#structure env items

      method! item_scope ~top env item =
        let _ = (top, item) in
        if Option.is_some self && !expr_depth = 0 then Int.incr cur_item_idx;
        env

      method set_module_denotes (env : (val_denotes, mod_denotes) Lexical_scope.env) name denotes =
        let env =
          {
            env with
            Lexical_scope.modules =
              (match denotes with
              | Some d -> Map.set env.Lexical_scope.modules ~key:name ~data:d
              | None -> Map.remove env.Lexical_scope.modules name);
          }
        in
        match denotes with Some d -> push_mod_frame env name d | None -> env

      method bind_local_module (env : (val_denotes, mod_denotes) Lexical_scope.env) name module_expr
          =
        self_obj#set_module_denotes env name (self_obj#module_of env module_expr)

      method! bind_module (env : (val_denotes, mod_denotes) Lexical_scope.env) name module_expr =
        let walked = !last_walked_members in
        last_walked_members := None;
        let denotes =
          match (self, !expr_depth, self_obj#module_of env module_expr) with
          | Some m, 0, Some (Local_struct ls) ->
              let members = Option.value walked ~default:ls in
              if !in_open then Some (Local_struct members)
              else
                Some
                  (Self_sub
                     ((m :: List.rev !module_prefix) @ [ name ], is_final_mod_export name, members))
          | _, _, d -> d
        in
        (match (self, !expr_depth, denotes) with
        | Some _, 0, Some d -> cur_self_members := Local_mod (name, d) :: !cur_self_members
        | _ -> ());
        self_obj#set_module_denotes env name denotes

      method! forget (env : (val_denotes, mod_denotes) Lexical_scope.env) names =
        let env = super#forget env names in
        List.fold names ~init:env ~f:(fun env name -> push_mod_frame env name Shadowed)

      method module_path (env : (val_denotes, mod_denotes) Lexical_scope.env) lid =
        let rec resolve = function
          | Longident.Lident name ->
              let key = mod_frame_key name in
              let rec walk_frames seen_opens = function
                | [] ->
                    let from_opens =
                      List.concat_map seen_opens ~f:(fun ps ->
                          List.map ps ~f:(fun p -> cap_open_prefix p @ [ name ]))
                    in
                    Some (Paths (dedup_paths ([ name ] :: from_opens)))
                | frame :: rest -> (
                    match Map.find frame key with
                    | Some (Mod_bound denotes) -> Some denotes
                    | Some
                        (Local | Builder _ | Backend_val | Backend_callback | Top_self _ | Opened _)
                    | None -> (
                        match Map.find frame open_frame_key with
                        | Some (Opened (Paths ps)) ->
                            let exported =
                              List.filter_map ps ~f:(fun p ->
                                  Option.some_if (is_known_module_export p name) (p @ [ name ]))
                            in
                            if not (List.is_empty exported) then Some (Paths (dedup_paths exported))
                            else walk_frames (ps :: seen_opens) rest
                        | Some (Opened (Self_sub (prefix, is_final_mod, ls))) -> (
                            match
                              Option.map
                                (lookup_mod_in_members ~allow_unqualified_include:false ls name)
                                ~f:(with_parent_finality is_final_mod)
                            with
                            | Some m -> Some m
                            | None ->
                                let full = String.concat ~sep:"." (prefix @ [ name ]) in
                                if is_final_mod && Set.mem submodules full then
                                  Some
                                    (Self_sub
                                       (prefix @ [ name ], is_final_mod, sub_local_struct ls name))
                                else walk_frames seen_opens rest)
                        | Some (Opened (Local_struct ls)) -> (
                            match
                              lookup_mod_in_members ~allow_unqualified_include:false ls name
                            with
                            | Some m -> Some m
                            | None ->
                                let ps = included_paths_of ls in
                                let seen_opens =
                                  if List.is_empty ps then seen_opens else ps :: seen_opens
                                in
                                walk_frames seen_opens rest)
                        | Some
                            ( Opened (Unpacked_backend | Shadowed)
                            | Local | Builder _ | Backend_val | Backend_callback | Top_self _
                            | Mod_bound _ )
                        | None ->
                            walk_frames seen_opens rest))
              in
              walk_frames [] env.Lexical_scope.frames
          | Longident.Ldot (parent, name) -> (
              match resolve parent with
              | Some (Paths ps) ->
                  Some (Paths (dedup_paths (List.map ps ~f:(fun p -> p @ [ name ]))))
              | Some (Self_sub (prefix, is_final_mod, ls)) -> (
                  match
                    Option.map
                      (lookup_mod_in_members ~allow_unqualified_include:true ls name)
                      ~f:(with_parent_finality is_final_mod)
                  with
                  | Some m -> Some m
                  | None ->
                      Some (Self_sub (prefix @ [ name ], is_final_mod, sub_local_struct ls name)))
              | Some (Local_struct ls) -> (
                  match lookup_mod_in_members ~allow_unqualified_include:true ls name with
                  | Some m -> Some m
                  | None -> Some Shadowed)
              | Some (Unpacked_backend | Shadowed) | None -> Some Shadowed)
          | Longident.Lapply (fn, _) -> resolve fn
        in
        resolve lid

      method ident_candidates env lid =
        match lid with
        | Longident.Lident name ->
            let from_opens =
              List.concat_map (active_opens env) ~f:(function
                | Paths ps -> List.map ps ~f:(fun p -> p @ [ name ])
                | Self_sub (_, _, ls) | Local_struct ls ->
                    List.map (included_paths_of ls) ~f:(fun p -> p @ [ name ])
                | Unpacked_backend | Shadowed -> [])
            in
            dedup_paths ([ name ] :: from_opens)
        | Longident.Ldot (qualifier, name) -> (
            match self_obj#module_path env qualifier with
            | Some (Paths ps) -> dedup_paths (List.map ps ~f:(fun p -> p @ [ name ]))
            | Some (Self_sub (_, _, ls) | Local_struct ls) ->
                dedup_paths (List.map (included_paths_of ls) ~f:(fun p -> p @ [ name ]))
            | Some (Unpacked_backend | Shadowed) | None -> [])
        | Longident.Lapply _ -> []

      method value_matches_entries ~kind env txt entries =
        match txt with
        | Longident.Lident v ->
            let rec walk_frames = function
              | [] -> false
              | frame :: rest -> (
                  match Map.find frame v with
                  | Some Backend_val -> Poly.equal kind Carrier
                  | Some Backend_callback -> Poly.equal kind Callback
                  | Some (Top_self { is_carrier; is_callback; _ }) -> (
                      match kind with
                      | Carrier -> is_carrier
                      | Callback -> is_callback
                      | Library -> false)
                  | Some (Local | Builder _ | Opened _ | Mod_bound _) -> false
                  | None -> (
                      match Map.find frame open_frame_key with
                      | Some (Opened (Paths ps)) ->
                          let cands = dedup_paths (List.map ps ~f:(fun p -> p @ [ v ])) in
                          if matches_any_entry cands entries || harness_entry_hit ~kind ps v then
                            true
                          else if is_harness_exported_path ps v then false
                          else walk_frames rest
                      | Some (Opened Unpacked_backend) ->
                          if is_backend_op v then false else walk_frames rest
                      | Some (Opened (Local_struct ls | Self_sub (_, _, ls))) -> (
                          match check_members_entries ~kind ls v entries with
                          | Val_hit -> true
                          | Val_shadowed -> false
                          | Val_not_found -> walk_frames rest)
                      | Some
                          ( Opened Shadowed
                          | Local | Builder _ | Backend_val | Backend_callback | Top_self _
                          | Mod_bound _ )
                      | None ->
                          walk_frames rest))
            in
            walk_frames env.Lexical_scope.frames
        | Longident.Ldot (qualifier, v) -> (
            match self_obj#module_path env qualifier with
            | Some (Paths ps) ->
                matches_any_entry (dedup_paths (List.map ps ~f:(fun p -> p @ [ v ]))) entries
                || harness_entry_hit ~kind ps v
            | Some (Local_struct ls | Self_sub (_, _, ls)) -> (
                match check_members_entries ~kind ls v entries with
                | Val_hit -> true
                | Val_shadowed | Val_not_found -> false)
            | Some (Unpacked_backend | Shadowed) | None -> false)
        | Longident.Lapply _ -> false

      method is_backend_callback env expr =
        match expr.pexp_desc with
        | Pexp_constraint (inner, _) | Pexp_coerce (inner, _, _) ->
            self_obj#is_backend_callback env inner
        | Pexp_ident { txt; _ } ->
            self_obj#value_matches_entries ~kind:Callback env txt backend_callback_entries
        | Pexp_let (rec_flag, bindings, body) ->
            let denotes = self_obj#denotations env rec_flag bindings in
            self_obj#is_backend_callback (self_obj#bind_group env bindings denotes) body
        | Pexp_open ({ popen_expr; _ }, body) ->
            let inner =
              match self_obj#module_of env popen_expr with Some m -> push_open env m | None -> env
            in
            self_obj#is_backend_callback inner body
        | Pexp_letmodule ({ txt = Some name; _ }, me, body) ->
            self_obj#is_backend_callback (self_obj#bind_local_module env name me) body
        | _ -> false

      method is_backend_module_type env mty =
        match mty.pmty_desc with
        | Pmty_ident { txt; _ } ->
            matches_any_entry (self_obj#ident_candidates env txt) [ [ "Backend_intf"; "Backend" ] ]
        | Pmty_with (inner, _) -> self_obj#is_backend_module_type env inner
        | _ -> false

      method is_backend_package_type env ct =
        match ct.ptyp_desc with
        | Ptyp_package ({ txt; _ }, _) ->
            matches_any_entry (self_obj#ident_candidates env txt) [ [ "Backend_intf"; "Backend" ] ]
        | Ptyp_constr ({ txt; _ }, _) ->
            matches_any_entry
              (self_obj#ident_candidates env txt)
              [ [ "Backends"; "backend_module" ]; [ "Backends"; "backend_impl" ] ]
        | Ptyp_alias (inner, _) | Ptyp_poly (_, inner) -> self_obj#is_backend_package_type env inner
        | _ -> false

      method is_qualified_backends_bi_module env lid =
        match lid with
        | Longident.Ldot _ ->
            String.equal (Longident.last_exn lid) "bi_module"
            && matches_any_entry (self_obj#ident_candidates env lid) [ [ "Backends"; "bi_module" ] ]
        | Longident.Lident _ | Longident.Lapply _ -> false

      method is_backend_carrier env expr =
        match expr.pexp_desc with
        | Pexp_constraint (inner, ct) | Pexp_coerce (inner, _, ct) ->
            self_obj#is_backend_package_type env ct || self_obj#is_backend_carrier env inner
        | Pexp_ident { txt; _ } ->
            self_obj#value_matches_entries ~kind:Carrier env txt backend_selector_entries
        | Pexp_apply (fn, _) -> self_obj#is_backend_carrier env fn
        | Pexp_field (record, { txt; _ }) ->
            String.equal (Longident.last_exn txt) "bi_module"
            && (self_obj#is_backend_carrier env record
               || self_obj#is_qualified_backends_bi_module env txt)
        | Pexp_pack me -> (
            match self_obj#module_of env me with
            | Some Unpacked_backend -> true
            | Some (Paths paths) ->
                List.exists paths ~f:(fun p ->
                    List.exists named_backend_modules ~f:(fun m ->
                        List.is_suffix p ~suffix:[ m ] ~equal:String.equal))
            | Some (Self_sub _ | Local_struct _ | Shadowed) | None -> false)
        | Pexp_let (rec_flag, bindings, body) ->
            let denotes = self_obj#denotations env rec_flag bindings in
            self_obj#is_backend_carrier (self_obj#bind_group env bindings denotes) body
        | Pexp_open ({ popen_expr; _ }, body) ->
            let inner =
              match self_obj#module_of env popen_expr with Some m -> push_open env m | None -> env
            in
            self_obj#is_backend_carrier inner body
        | Pexp_letmodule ({ txt = Some name; _ }, me, body) ->
            self_obj#is_backend_carrier (self_obj#bind_local_module env name me) body
        | Pexp_sequence (_, rhs) -> self_obj#is_backend_carrier env rhs
        | Pexp_ifthenelse (_, then_, else_) ->
            self_obj#is_backend_carrier env then_
            || Option.exists else_ ~f:(self_obj#is_backend_carrier env)
        | Pexp_match (scrutinee, cases) ->
            let carrier = self_obj#is_backend_carrier env scrutinee in
            List.exists cases ~f:(fun c ->
                let inner = self_obj#bind_pattern_with_carrier env ~carrier c.pc_lhs in
                self_obj#is_backend_carrier inner c.pc_rhs)
        | Pexp_try (body, cases) ->
            self_obj#is_backend_carrier env body
            || List.exists cases ~f:(fun c ->
                let inner = self_obj#bind_patterns env [ c.pc_lhs ] in
                self_obj#is_backend_carrier inner c.pc_rhs)
        | _ -> false

      method extract_local_struct (env : (val_denotes, mod_denotes) Lexical_scope.env) items =
        let members, _ =
          List.fold items ~init:([], env) ~f:(fun (members, cur_env) item ->
              match item.pstr_desc with
              | Pstr_value (rec_flag, bindings) ->
                  let denotes = self_obj#denotations cur_env rec_flag bindings in
                  let members =
                    List.fold2_exn bindings denotes ~init:members ~f:(fun members b denote ->
                        let carrier = match denote with Backend_val -> true | _ -> false in
                        let callback = match denote with Backend_callback -> true | _ -> false in
                        let vars, _ =
                          self_obj#pattern_bindings_classified cur_env ~carrier b.pvb_pat
                        in
                        List.fold vars ~init:members ~f:(fun acc (v, is_b) ->
                            Local_val
                              {
                                name = v;
                                is_carrier = is_b;
                                is_callback = callback && not is_b;
                                is_final = false;
                                routes = [];
                                compiles = false;
                              }
                            :: acc))
                  in
                  let cur_env = self_obj#bind_group cur_env bindings denotes in
                  (members, cur_env)
              | Pstr_primitive { pval_name = { txt; _ }; pval_type; _ } ->
                  let is_carrier = self_obj#is_backend_package_type cur_env pval_type in
                  let denotes = if is_carrier then Backend_val else Local in
                  let cur_env = Lexical_scope.bind_values cur_env [ txt ] denotes in
                  ( Local_val
                      {
                        name = txt;
                        is_carrier;
                        is_callback = false;
                        is_final = false;
                        routes = [];
                        compiles = false;
                      }
                    :: members,
                    cur_env )
              | Pstr_module { pmb_name = { txt = Some name; _ }; pmb_expr; _ } ->
                  let sub_denotes =
                    Option.value (self_obj#module_of cur_env pmb_expr) ~default:Shadowed
                  in
                  let cur_env =
                    push_mod_frame
                      {
                        cur_env with
                        Lexical_scope.modules =
                          Map.set cur_env.Lexical_scope.modules ~key:name ~data:sub_denotes;
                      }
                      name sub_denotes
                  in
                  (Local_mod (name, sub_denotes) :: members, cur_env)
              | Pstr_recmodule mbs ->
                  List.fold mbs ~init:(members, cur_env) ~f:(fun (members, cur_env) mb ->
                      match mb.pmb_name.txt with
                      | Some name ->
                          let cur_env =
                            push_mod_frame
                              {
                                cur_env with
                                Lexical_scope.modules =
                                  Map.set cur_env.Lexical_scope.modules ~key:name ~data:Shadowed;
                              }
                              name Shadowed
                          in
                          (Local_mod (name, Shadowed) :: members, cur_env)
                      | None -> (members, cur_env))
              | Pstr_open { popen_expr; _ } ->
                  let cur_env =
                    match self_obj#module_of cur_env popen_expr with
                    | Some m -> push_open cur_env m
                    | None -> cur_env
                  in
                  (members, cur_env)
              | Pstr_include { pincl_mod; _ } -> (
                  match self_obj#module_of cur_env pincl_mod with
                  | Some m -> (Local_include m :: members, push_open cur_env m)
                  | None -> (members, cur_env))
              | _ -> (members, cur_env))
        in
        members

      method! module_of env me =
        match me.pmod_desc with
        | Pmod_ident { txt; _ } -> self_obj#module_path env txt
        | Pmod_structure items -> Some (Local_struct (self_obj#extract_local_struct env items))
        | Pmod_constraint (inner, mty) -> (
            match self_obj#module_of env inner with
            | Some ((Unpacked_backend | Paths _ | Self_sub _) as m) -> Some m
            | Some (Local_struct _ as m) ->
                if self_obj#is_backend_module_type env mty then Some Unpacked_backend else Some m
            | _ ->
                if self_obj#is_backend_module_type env mty then Some Unpacked_backend
                else self_obj#shadowed)
        | Pmod_apply (fn, _) -> self_obj#module_of env fn
        | Pmod_unpack expr ->
            if self_obj#is_backend_carrier env expr then Some Unpacked_backend
            else self_obj#shadowed
        | _ -> self_obj#shadowed

      method! open_declaration env od =
        let saved_open = !in_open in
        let saved_enclosing_final = !enclosing_final in
        in_open := true;
        enclosing_final := false;
        last_walked_members := None;
        let res = super#open_declaration env od in
        in_open := saved_open;
        enclosing_final := saved_enclosing_final;
        res

      method! include_declaration env id =
        last_walked_members := None;
        super#include_declaration env id

      method! module_binding env mb =
        match (self, !expr_depth, mb.pmb_name.txt) with
        | Some m_self, 0, Some sub_name when not !in_open ->
            let rhs = self_obj#module_of env mb.pmb_expr in
            let saved = !module_prefix in
            let saved_enclosing_final = !enclosing_final in
            enclosing_final := saved_enclosing_final && is_final_mod_export sub_name;
            module_prefix := sub_name :: saved;
            let target_prefix = String.concat ~sep:"." (m_self :: List.rev !module_prefix) in
            let is_self_alias =
              match rhs with
              | Some (Self_sub (prefix, _, _)) ->
                  String.equal (String.concat ~sep:"." prefix) target_prefix
              | _ -> false
            in
            if not is_self_alias then on_clear_prefix !module_prefix;
            record_reexport ~emit_local:(not (is_inline_structure mb.pmb_expr)) rhs;
            last_walked_members := None;
            let res = super#module_binding env mb in
            module_prefix := saved;
            enclosing_final := saved_enclosing_final;
            res
        | _ ->
            last_walked_members := None;
            super#module_binding env mb

      method! opened ~top ~include_ env m =
        let _ = top in
        let walked = !last_walked_members in
        last_walked_members := None;
        let m =
          match (self, !expr_depth, m, walked) with
          | Some _, 0, Some (Local_struct _), Some members -> Some (Local_struct members)
          | _ -> m
        in
        if include_ && Option.is_some self && !expr_depth = 0 then (
          if not !in_open then record_reexport ~emit_local:(Option.is_none walked) m;
          Option.iter m ~f:(fun d -> cur_self_members := Local_include d :: !cur_self_members));
        match m with Some m -> push_open env m | None -> env

      method pattern_bindings_classified env ~carrier pat =
        let rec go carrier p (vars, unpacks) =
          match p.ppat_desc with
          | Ppat_var { txt; _ } -> ((txt, carrier) :: vars, unpacks)
          | Ppat_alias (inner, { txt; _ }) -> go carrier inner ((txt, carrier) :: vars, unpacks)
          | Ppat_unpack { txt = Some name; _ } -> (vars, (name, carrier) :: unpacks)
          | Ppat_constraint (inner, ct) ->
              go (carrier || self_obj#is_backend_package_type env ct) inner (vars, unpacks)
          | Ppat_lazy inner | Ppat_exception inner | Ppat_open (_, inner) ->
              go carrier inner (vars, unpacks)
          | Ppat_tuple ps | Ppat_array ps ->
              List.fold ps ~init:(vars, unpacks) ~f:(fun acc p -> go carrier p acc)
          | Ppat_construct (_, Some (_, inner)) | Ppat_variant (_, Some inner) ->
              go carrier inner (vars, unpacks)
          | Ppat_or (p1, p2) -> go carrier p2 (go carrier p1 (vars, unpacks))
          | Ppat_record (fields, _) ->
              List.fold fields ~init:(vars, unpacks) ~f:(fun acc ({ txt; _ }, sub) ->
                  let field_carrier = carrier || self_obj#is_qualified_backends_bi_module env txt in
                  go field_carrier sub acc)
          | _ -> (vars, unpacks)
        in
        go carrier pat ([], [])

      method bind_classified (env : (val_denotes, mod_denotes) Lexical_scope.env) ~default_denote
          ~carrier patterns =
        let all_vars, all_unpacks =
          List.fold patterns ~init:([], []) ~f:(fun (vs, us) pat ->
              let pvs, pus = self_obj#pattern_bindings_classified env ~carrier pat in
              (pvs @ vs, pus @ us))
        in
        let env =
          match all_vars with
          | [] -> env
          | _ ->
              let frame =
                Map.of_alist_reduce
                  (module String)
                  (List.map all_vars ~f:(fun (name, is_backend) ->
                       let denote =
                         if is_backend then
                           match default_denote name with
                           | Top_self info -> Top_self { info with is_carrier = true }
                           | _ -> Backend_val
                         else default_denote name
                       in
                       (name, denote)))
                  ~f:(fun _ later -> later)
              in
              Lexical_scope.push_frame env frame
        in
        List.fold all_unpacks ~init:env ~f:(fun env (name, is_backend) ->
            let denotes = if is_backend then Unpacked_backend else Shadowed in
            let env =
              {
                env with
                Lexical_scope.modules = Map.set env.Lexical_scope.modules ~key:name ~data:denotes;
              }
            in
            push_mod_frame env name denotes)

      method! bind_patterns env patterns =
        self_obj#bind_classified env ~default_denote:(fun _ -> Local) ~carrier:false patterns

      method! bind_parameter env _ pat = self_obj#bind_patterns env [ pat ]

      method bind_pattern_with_carrier env ~carrier pat =
        self_obj#bind_classified env ~default_denote:(fun _ -> Local) ~carrier [ pat ]

      method! binding_denotes env binding =
        let constraint_carrier =
          match binding.pvb_constraint with
          | Some (Pvc_constraint { typ; _ }) -> self_obj#is_backend_package_type env typ
          | Some (Pvc_coercion { coercion; _ }) -> self_obj#is_backend_package_type env coercion
          | None -> false
        in
        if constraint_carrier || self_obj#is_backend_carrier env binding.pvb_expr then Backend_val
        else if self_obj#is_backend_callback env binding.pvb_expr then Backend_callback
        else Local

      (* Demand only the return expressions of transforms. Looking anywhere in the file would pair
         structural probes with unrelated compiles in e.g. gpu_fission_mapping. *)
      method construction env e =
        let builds = self_obj#construction env in
        let segment es =
          if List.exists es ~f:(fun e -> Poly.equal (builds e) Segment) then Segment else Neither
        in
        (* Lists and alternatives share their element/result type. A single built element suffices,
           even when the other elements come from the original program. *)
        let rec built = function
          | [] -> Neither
          | x :: xs -> ( match builds x with Neither -> built xs | evidence -> evidence)
        in
        (* Statement matches commonly rebuild the input tree recursively (hardware_axes_parity).
           Follow case arms only for whole segments, never to infer a fresh statement. *)
        let cases env cs =
          if
            List.exists cs ~f:(fun c ->
                Poly.equal
                  (self_obj#construction (self_obj#bind_patterns env [ c.pc_lhs ]) c.pc_rhs)
                  Segment)
          then Segment
          else Neither
        in
        match e.pexp_desc with
        | Pexp_constraint (body, _) | Pexp_coerce (body, _, _) | Pexp_sequence (_, body) ->
            builds body
        | Pexp_let (flag, bindings, body) ->
            let env =
              match flag with
              | Nonrecursive -> env
              | Recursive -> self_obj#bind_patterns env (List.map bindings ~f:(fun b -> b.pvb_pat))
            in
            self_obj#construction
              (self_obj#bind_group env bindings (List.map bindings ~f:(fun _ -> Local)))
              body
        | Pexp_letmodule ({ txt = Some name; _ }, m, body) ->
            self_obj#construction (self_obj#bind_local_module env name m) body
        | Pexp_open ({ popen_expr; _ }, body) ->
            let inner =
              match self_obj#module_of env popen_expr with Some m -> push_open env m | None -> env
            in
            self_obj#construction inner body
        | Pexp_function (params, _, body) -> (
            let patterns =
              List.filter_map params ~f:(fun p ->
                  match p.pparam_desc with
                  | Pparam_val (_, _, pat) -> Some pat
                  | Pparam_newtype _ -> None)
            in
            let inner = self_obj#bind_patterns env patterns in
            match body with
            | Pfunction_body body -> self_obj#construction inner body
            | Pfunction_cases (cs, _, _) -> cases inner cs)
        | Pexp_match (_, cs) -> cases env cs
        | Pexp_try (body, cs) -> (
            match builds body with Neither -> cases env cs | built -> built)
        | Pexp_ifthenelse (_, yes, no) -> built (yes :: Option.to_list no)
        | Pexp_construct ({ txt; _ }, payload) -> (
            match (Longident.last_exn txt, payload) with
            | ("Ok" | "Some"), Some x -> builds x
            | "::", Some { pexp_desc = Pexp_tuple xs; _ } -> built xs
            | ( ( "Noop" | "Comment" | "Staged_compilation" | "Seq" | "For_loop" | "Scan_loop"
                | "Zero_out" | "Set" | "Set_dynamic" | "Set_from_vec" | "Set_local"
                | "Declare_local" | "Workgroup_barrier" | "If" | "Tile_mma" ),
                _ ) ->
                Statement
            | _ -> Neither)
        | Pexp_record (fields, _) ->
            if
              List.exists fields ~f:(fun ({ txt; _ }, value) ->
                  String.equal (Longident.last_exn txt) "llc" && Poly.equal (builds value) Statement)
            then Segment
            else Neither
        | Pexp_ident { txt = Lident name; _ } -> (
            match Lexical_scope.lookup env name with
            | Some (Builder origin | Top_self { construction = origin; _ }) -> Lazy.force origin
            | _ -> Neither)
        | Pexp_apply (({ pexp_desc = Pexp_ident { txt; _ }; _ } as fn), args) -> (
            let matches = self_obj#value_matches_entries ~kind:Library env txt in
            if matches statement_builders then Statement
            else if matches [ [ "Low_level"; "unflat_lines" ] ] then built (List.map args ~f:snd)
            else if matches [ [ "List"; "reduce_exn" ] ] then
              built
                (List.filter_map args ~f:(function Asttypes.Labelled "f", f -> Some f | _ -> None))
            else if
              matches
                [
                  [ "Low_level"; "Scheduled"; "cut" ];
                  [ "Low_level"; "Scheduled"; "build" ];
                  [ "Low_level"; "Scheduled"; "build_exn" ];
                ]
            then Segment
            else
              match Longident.last_exn txt with
              | "@" -> built (List.map args ~f:snd)
              | "map" | "whole" | "|>" | "@@" -> segment (List.map args ~f:snd)
              | _ -> builds fn)
        | Pexp_apply (fn, _) -> builds fn
        | _ -> Neither

      method! bind_group env bindings denotes =
        let outer = env in
        List.fold2_exn bindings denotes ~init:env ~f:(fun env b denote ->
            let construction = lazy (self_obj#construction outer b.pvb_expr) in
            let default_denote name =
              if List.mem (Lexical_scope.pattern_whole_names b.pvb_pat) name ~equal:String.equal
              then
                match denote with
                | Local -> Builder construction
                | Top_self info -> Top_self { info with construction }
                | _ -> denote
              else denote
            in
            let carrier =
              match denote with
              | Backend_val | Top_self { is_carrier = true; _ } -> true
              | _ -> false
            in
            self_obj#bind_classified env ~default_denote ~carrier [ b.pvb_pat ])

      method self_item_key v =
        match self with
        | Some m -> String.concat ~sep:"." ((m :: List.rev !module_prefix) @ [ v ])
        | None -> v

      method! define ~top env rec_flag bindings ~walk =
        let _ = top in
        let walk_isolated walk_env b ~bid ~keys =
          let saved_routes = !routes
          and saved_compiles = !compiles
          and saved_exclude_key = !exclude_key
          and saved_exclude_id = !exclude_id in
          routes := [];
          compiles := false;
          (exclude_key := match keys with [ k ] -> Some k | _ -> None);
          exclude_id := Some bid;
          ignore (self_obj#value_binding walk_env b : value_binding);
          let item_routes = List.dedup_and_sort !routes ~compare:compare_route in
          let item_compiles = !compiles in
          routes := saved_routes;
          compiles := saved_compiles;
          exclude_key := saved_exclude_key;
          exclude_id := saved_exclude_id;
          (item_routes, item_compiles)
        in
        match (self, !expr_depth) with
        | Some _, 0 ->
            let base = self_obj#denotations env rec_flag bindings in
            let meta =
              List.map bindings ~f:(fun b ->
                  let vs = Lexical_scope.pattern_vars [ b.pvb_pat ] in
                  let keys = List.map vs ~f:self_obj#self_item_key in
                  let key, final =
                    match var_name_of_pat b.pvb_pat with
                    | Some v -> (self_obj#self_item_key v, is_final_val_export v)
                    | None -> ("", false)
                  in
                  (fresh_binding_id (), keys, key, final))
            in
            let binding_results =
              match rec_flag with
              | Nonrecursive ->
                  List.map2_exn bindings meta ~f:(fun b (bid, keys, _, _) ->
                      match keys with
                      | _ :: _ -> Some (walk_isolated env b ~bid ~keys)
                      | [] ->
                          walk env b;
                          None)
              | Recursive ->
                  let eq_res (r1, c1) (r2, c2) = Bool.equal c1 c2 && List.equal Poly.equal r1 r2 in
                  let rec close_rec prev =
                    let rec_denotes =
                      List.map3_exn base meta prev ~f:(fun d (bid, _, key, final) (rs, cs) ->
                          let is_carrier = match d with Backend_val -> true | _ -> false in
                          let is_callback = match d with Backend_callback -> true | _ -> false in
                          Top_self
                            {
                              construction = lazy Neither;
                              bid;
                              key;
                              is_final = final;
                              routes = rs;
                              compiles = cs;
                              is_carrier;
                              is_callback;
                            })
                    in
                    let cur_inner = self_obj#bind_group env bindings rec_denotes in
                    let next =
                      List.map2_exn bindings meta ~f:(fun b (bid, keys, _, _) ->
                          match keys with
                          | _ :: _ -> walk_isolated cur_inner b ~bid ~keys
                          | [] ->
                              ignore (self_obj#value_binding cur_inner b : value_binding);
                              ([], false))
                    in
                    if List.equal eq_res next prev then next else close_rec next
                  in
                  let init = List.map bindings ~f:(fun _ -> ([], false)) in
                  List.map2_exn meta (close_rec init) ~f:(fun (_, keys, _, _) res ->
                      match keys with _ :: _ -> Some res | [] -> None)
            in
            List.map3_exn bindings base (List.zip_exn meta binding_results)
              ~f:(fun b d ((bid, _, key, final), result) ->
                let carrier = match d with Backend_val -> true | _ -> false in
                let callback = match d with Backend_callback -> true | _ -> false in
                let item_routes, item_compiles =
                  match result with Some r -> r | None -> ([], false)
                in
                let vars, _ = self_obj#pattern_bindings_classified env ~carrier b.pvb_pat in
                List.iter vars ~f:(fun (v, is_b) ->
                    let is_cb = callback && not is_b in
                    if not !in_open then
                      on_item (self_obj#self_item_key v) ~routes:item_routes ~compiles:item_compiles
                        ~carrier:is_b ~callback:is_cb;
                    cur_self_members :=
                      Local_val
                        {
                          name = v;
                          is_carrier = is_b;
                          is_callback = is_cb;
                          is_final = is_final_val_export v;
                          routes = item_routes;
                          compiles = item_compiles;
                        }
                      :: !cur_self_members);
                match (d, result) with
                | _, Some (item_routes, item_compiles) ->
                    Top_self
                      {
                        construction = lazy Neither;
                        bid;
                        key;
                        is_final = final;
                        routes = item_routes;
                        compiles = item_compiles;
                        is_carrier = carrier;
                        is_callback = callback;
                      }
                | _, None -> d)
        | _ ->
            List.iter bindings ~f:(walk env);
            self_obj#denotations env rec_flag bindings

      method! declare ~top env declaration =
        let _ = top in
        let is_carrier = self_obj#is_backend_package_type env declaration.pval_type in
        (match (self, !expr_depth) with
        | Some _, 0 ->
            let name = declaration.pval_name.txt in
            if not !in_open then
              on_item (self_obj#self_item_key name) ~routes:[] ~compiles:false ~carrier:is_carrier
                ~callback:false;
            cur_self_members :=
              Local_val
                {
                  name;
                  is_carrier;
                  is_callback = false;
                  is_final = is_final_val_export name;
                  routes = [];
                  compiles = false;
                }
              :: !cur_self_members
        | _ -> ());
        if is_carrier then Backend_val else Local

      method! ident env ident =
        match ident.txt with
        | Lident name ->
            (* Walk lexical frames innermost-first so a later [open] overrides an earlier value
               binding of a known export, while a later value binding still shadows an earlier
               [open]. *)
            let rec walk_frames = function
              | [] -> ()
              | frame :: rest -> (
                  match Map.find frame name with
                  | Some
                      (Top_self
                         {
                           bid;
                           key;
                           is_final;
                           routes = binding_routes;
                           compiles = binding_compiles;
                           _;
                         }) ->
                      if not (Option.equal Int.equal !exclude_id (Some bid)) then (
                        if not (List.is_empty binding_routes) then
                          if is_final && (not (String.is_empty key)) && keep_key key then
                            routes := Through key :: !routes
                          else routes := binding_routes @ !routes;
                        if binding_compiles then compiles := true)
                  | Some
                      (Local | Builder _ | Backend_val | Backend_callback | Opened _ | Mod_bound _)
                    ->
                      ()
                  | None -> (
                      match Map.find frame open_frame_key with
                      | Some (Opened Unpacked_backend) ->
                          if is_backend_op name then compiles := true else walk_frames rest
                      | Some (Opened (Self_sub (prefix, is_final_mod, ls))) -> (
                          let pstr = String.concat ~sep:"." prefix in
                          match
                            record_in_members ~self_prefix:(Some (pstr, is_final_mod)) ls name
                          with
                          | Val_hit | Val_shadowed -> ()
                          | Val_not_found -> walk_frames rest)
                      | Some (Opened (Local_struct ls)) -> (
                          match record_in_members ~self_prefix:None ls name with
                          | Val_hit | Val_shadowed -> ()
                          | Val_not_found -> walk_frames rest)
                      | Some (Opened (Paths ps)) ->
                          let candidates = dedup_paths (List.map ps ~f:(fun p -> p @ [ name ])) in
                          let hit_entry = record_candidates candidates in
                          let hit_harness =
                            List.fold ps ~init:false ~f:(fun acc p ->
                                match harness_path_of ~known p with
                                | Some hp -> record_harness_key (hp ^ "." ^ name) || acc
                                | None -> acc)
                          in
                          if not (hit_entry || hit_harness) then walk_frames rest
                      | Some
                          ( Opened Shadowed
                          | Local | Builder _ | Backend_val | Backend_callback | Top_self _
                          | Mod_bound _ )
                      | None ->
                          walk_frames rest))
            in
            walk_frames env.Lexical_scope.frames
        | Ldot (qualifier, name) -> (
            match self_obj#module_path env qualifier with
            | Some Unpacked_backend -> if is_backend_op name then compiles := true
            | Some (Self_sub (prefix, is_final_mod, ls)) ->
                let pstr = String.concat ~sep:"." prefix in
                ignore
                  (record_in_members ~self_prefix:(Some (pstr, is_final_mod)) ls name : val_lookup)
            | Some (Local_struct ls) ->
                ignore (record_in_members ~self_prefix:None ls name : val_lookup)
            | Some (Paths ps) ->
                let candidates = dedup_paths (List.map ps ~f:(fun p -> p @ [ name ])) in
                ignore (record_candidates candidates : bool);
                List.iter ps ~f:(fun p ->
                    Option.iter (harness_path_of ~known p) ~f:(fun hp ->
                        ignore (record_harness_key (hp ^ "." ^ name) : bool)))
            | Some Shadowed | None -> ())
        | Lapply _ -> ()

      method walk_backend_callback env fn_expr =
        match fn_expr.pexp_desc with
        | Pexp_function (params, constraint_, body) ->
            let env, first_val =
              List.fold params ~init:(env, true) ~f:(fun (env, first_val) param ->
                  match param.pparam_desc with
                  | Pparam_val (_, default, pattern) ->
                      Option.iter default ~f:(fun d ->
                          ignore (self_obj#expression env d : expression));
                      ignore (self_obj#pattern env pattern : pattern);
                      let env =
                        if first_val then
                          self_obj#bind_pattern_with_carrier env ~carrier:true pattern
                        else self_obj#bind_patterns env [ pattern ]
                      in
                      (env, false)
                  | Pparam_newtype _ -> (env, first_val))
            in
            Option.iter constraint_ ~f:(fun c ->
                ignore (self_obj#type_constraint env c : type_constraint));
            (match body with
            | Pfunction_body b -> ignore (self_obj#expression env b : expression)
            | Pfunction_cases (cases, _, _) ->
                List.iter cases ~f:(fun c ->
                    let inner =
                      if first_val then
                        self_obj#bind_pattern_with_carrier env ~carrier:true c.pc_lhs
                      else self_obj#bind_patterns env [ c.pc_lhs ]
                    in
                    ignore (self_obj#pattern env c.pc_lhs : pattern);
                    Option.iter c.pc_guard ~f:(fun g ->
                        ignore (self_obj#expression inner g : expression));
                    ignore (self_obj#expression inner c.pc_rhs : expression)));
            fn_expr
        | _ -> self_obj#expression env fn_expr

      method! expression env e =
        Int.incr expr_depth;
        let res =
          match e.pexp_desc with
          | Pexp_construct ({ txt; _ }, _)
            when String.equal (Longident.last_exn txt) staged_constructor ->
              routes := Staged :: !routes;
              super#expression env e
          | Pexp_ident { txt; _ }
            when List.mem seam_callees (Longident.last_exn txt) ~equal:String.equal ->
              routes := As_written :: !routes;
              super#expression env e
          | Pexp_apply ({ pexp_desc = Pexp_ident { txt; _ }; _ }, args)
            when List.exists args ~f:(function
                   | ( ( Asttypes.Labelled ("lowered_transform" | "kernels_transform")
                       | Optional ("lowered_transform" | "kernels_transform") ),
                       arg ) ->
                       self_obj#value_matches_entries ~kind:Library env txt transform_compiles
                       && Poly.equal (self_obj#construction env arg) Segment
                   | _ -> false) ->
              routes := Transform :: !routes;
              super#expression env e
          | Pexp_apply (callee, args) when self_obj#is_backend_callback env callee ->
              ignore (self_obj#expression env callee : expression);
              List.iter args ~f:(fun (_, arg) ->
                  match arg.pexp_desc with
                  | Pexp_record (fields, base) ->
                      Option.iter base ~f:(fun b -> ignore (self_obj#expression env b : expression));
                      List.iter fields ~f:(fun ({ txt = field; _ }, field_expr) ->
                          let field_name = Longident.last_exn field in
                          if String.equal field_name "f" || String.equal field_name "q" then
                            ignore (self_obj#walk_backend_callback env field_expr : expression)
                          else ignore (self_obj#expression env field_expr : expression))
                  | _ -> ignore (self_obj#expression env arg : expression));
              e
          | Pexp_match (scrutinee, cases) ->
              ignore (self_obj#expression env scrutinee : expression);
              let carrier = self_obj#is_backend_carrier env scrutinee in
              List.iter cases ~f:(fun c ->
                  let inner = self_obj#bind_pattern_with_carrier env ~carrier c.pc_lhs in
                  ignore (self_obj#pattern env c.pc_lhs : pattern);
                  Option.iter c.pc_guard ~f:(fun g ->
                      ignore (self_obj#expression inner g : expression));
                  ignore (self_obj#expression inner c.pc_rhs : expression));
              e
          | _ -> super#expression env e
        in
        Int.decr expr_depth;
        res
    end
  in
  let empty_env : (val_denotes, mod_denotes) Lexical_scope.env =
    { frames = []; modules = Map.empty (module String) }
  in
  (walker, empty_env, routes, compiles, entries_found)

(** The harness frontier, closed under reference over [modules] -- each a module name with its
    source. Every value's routes and compilation reach are recomputed each round until none changes;
    they only grow, so the closure ends. A module that does not parse raises: a harness the scan
    cannot read would leave its callers off the census silently. *)
let harness modules =
  let parsed =
    List.map modules ~f:(fun (name, contents) -> (name, Ocaml_source.parse ~file:name contents))
  in
  let names = Set.of_list (module String) (List.map parsed ~f:fst) in
  let step harness prev_exported =
    List.fold parsed
      ~init:
        ( Map.empty (module String),
          Set.empty (module String),
          Set.empty (module String),
          Set.empty (module String),
          Set.empty (module String) )
      ~f:(fun (values, compilers, carriers, callbacks, exported) (m, structure) ->
        let values_ref = ref values in
        let compilers_ref = ref compilers in
        let carriers_ref = ref carriers in
        let callbacks_ref = ref callbacks in
        let exported_ref = ref exported in
        let walker, empty_env, _, _, _ =
          make_walker ~harness ~self:(Some m)
            ~on_item:(fun
                key
                ~routes:item_routes
                ~compiles:item_compiles
                ~carrier:is_carrier
                ~callback:is_callback
              ->
              exported_ref := Set.add !exported_ref key;
              if List.is_empty item_routes then values_ref := Map.remove !values_ref key
              else values_ref := Map.set !values_ref ~key ~data:item_routes;
              if item_compiles then compilers_ref := Set.add !compilers_ref key
              else compilers_ref := Set.remove !compilers_ref key;
              if is_carrier then carriers_ref := Set.add !carriers_ref key
              else carriers_ref := Set.remove !carriers_ref key;
              if is_callback then callbacks_ref := Set.add !callbacks_ref key
              else callbacks_ref := Set.remove !callbacks_ref key)
            ~on_include:(fun rev_prefix inc ->
              let target_prefix = String.concat ~sep:"." (m :: List.rev rev_prefix) in
              let inc_prefix = inc ^ "." in
              if
                not
                  (String.equal target_prefix inc
                  || String.is_prefix target_prefix ~prefix:inc_prefix)
              then
                Set.iter prev_exported ~f:(fun key ->
                    match String.chop_prefix key ~prefix:inc_prefix with
                    | Some suffix ->
                        let dst = target_prefix ^ "." ^ suffix in
                        exported_ref := Set.add !exported_ref dst;
                        if Map.mem harness.values key then
                          values_ref := Map.set !values_ref ~key:dst ~data:[ Through key ]
                        else values_ref := Map.remove !values_ref dst;
                        if Set.mem harness.compilers key then
                          compilers_ref := Set.add !compilers_ref dst
                        else compilers_ref := Set.remove !compilers_ref dst;
                        if Set.mem harness.backend_carriers key then
                          carriers_ref := Set.add !carriers_ref dst
                        else carriers_ref := Set.remove !carriers_ref dst;
                        if Set.mem harness.backend_callbacks key then
                          callbacks_ref := Set.add !callbacks_ref dst
                        else callbacks_ref := Set.remove !callbacks_ref dst
                    | None -> ()))
            ~on_clear_prefix:(fun rev_prefix ->
              let prefix = String.concat ~sep:"." (m :: List.rev rev_prefix) ^ "." in
              exported_ref :=
                Set.filter !exported_ref ~f:(fun k -> not (String.is_prefix k ~prefix));
              values_ref :=
                Map.filter_keys !values_ref ~f:(fun k -> not (String.is_prefix k ~prefix));
              compilers_ref :=
                Set.filter !compilers_ref ~f:(fun k -> not (String.is_prefix k ~prefix));
              carriers_ref :=
                Set.filter !carriers_ref ~f:(fun k -> not (String.is_prefix k ~prefix));
              callbacks_ref :=
                Set.filter !callbacks_ref ~f:(fun k -> not (String.is_prefix k ~prefix)))
        in
        ignore (walker#structure empty_env structure : structure);
        (!values_ref, !compilers_ref, !carriers_ref, !callbacks_ref, !exported_ref))
  in
  let rec close harness =
    let values, compilers, backend_carriers, backend_callbacks, exported =
      step harness harness.exported
    in
    if
      Map.equal (List.equal Poly.equal) values harness.values
      && Set.equal compilers harness.compilers
      && Set.equal backend_carriers harness.backend_carriers
      && Set.equal backend_callbacks harness.backend_callbacks
      && Set.equal exported harness.exported
    then harness
    else close { harness with values; compilers; backend_carriers; backend_callbacks; exported }
  in
  close { empty_harness with modules = names }

(** The routes [routes] reach once every [Through] is followed to the harness values it names:
    [Staged], [As_written], [Transform] and [Compiles], deduplicated. *)
let base_routes harness routes =
  let rec go seen acc = function
    | [] -> acc
    | Through value :: rest ->
        if Set.mem seen value then go seen acc rest
        else
          go (Set.add seen value) acc
            (Option.value (Map.find harness.values value) ~default:[] @ rest)
    | route :: rest -> go seen (route :: acc) rest
  in
  go (Set.empty (module String)) [] routes |> List.dedup_and_sort ~compare:compare_route

(** The routes by which a test source reaches self-built kernel text; empty when it reaches none. A
    direct [Staged] construction, or a [Through] route reaching only [Staged], is kept only when the
    file also reaches backend compilation or execution (gh-ocannl-2537). Raises if [contents] does
    not parse. *)
let classify harness ~contents =
  let structure = Ocaml_source.parse contents in
  let walker, empty_env, routes_ref, compiles_ref, _ =
    make_walker ~harness ~self:None
      ~on_item:(fun _ ~routes:_ ~compiles:_ ~carrier:_ ~callback:_ -> ())
      ~on_include:(fun _ _ -> ())
      ~on_clear_prefix:(fun _ -> ())
  in
  ignore (walker#structure empty_env structure : structure);
  let routes = List.dedup_and_sort !routes_ref ~compare:compare_route in
  if !compiles_ref then routes
  else
    List.filter routes ~f:(function
      | Staged -> false
      | Through _ as route ->
          List.exists (base_routes harness [ route ]) ~f:(function
            | Staged -> false
            | As_written | Transform | Compiles _ | Through _ -> true)
      | As_written | Transform | Compiles _ -> true)

(** [routes] restricted to those reaching a base route [keep] holds of: a direct route kept as it
    is, a [Through] kept when the value it names reaches one. How one population is printed without
    the other's routes. *)
let restrict harness ~keep routes =
  List.filter routes ~f:(fun route -> List.exists (base_routes harness [ route ]) ~f:keep)

(** The compiler entries a source spells anywhere, as {!classify} would match them: the evidence
    that an entry is still a name the tree uses, whether or not the file is a member. Raises if
    [contents] does not parse. *)
let entries_named ~contents =
  let structure = Ocaml_source.parse contents in
  let walker, empty_env, _, _, entries_ref =
    make_walker ~harness:empty_harness ~self:None
      ~on_item:(fun _ ~routes:_ ~compiles:_ ~carrier:_ ~callback:_ -> ())
      ~on_include:(fun _ _ -> ())
      ~on_clear_prefix:(fun _ -> ())
  in
  ignore (walker#structure empty_env structure : structure);
  List.dedup_and_sort !entries_ref ~compare:Poly.compare
