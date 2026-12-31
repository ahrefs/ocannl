open Base

(* gh-ocannl-1440: completed backend compiles on this domain -- each code generation a [Context]
   compile completes, and each device compile a backend defers to link time (Metal's: a code value's
   first link on a device, which compiles its kernels or takes them from the kernel code cache,
   gh-ocannl-1605) -- the work a relink of retained code skips. Read through
   [Context.backend_compiles]. *)
let count_backend_compile, backend_compiles =
  let key = Stdlib.Domain.DLS.new_key (fun () -> ref 0) in
  ((fun () -> Int.incr (Stdlib.Domain.DLS.get key)), fun () -> !(Stdlib.Domain.DLS.get key))

include Config
open Config.For_debug
include Artifacts
open Artifacts.For_debug_log

(* The debug log's stem and the scope its path was resolved in, when the runtime writes a file; set
   once, while [get_local_debug_runtime] below initializes. *)
let debug_log_file : (string * string option) option ref = ref None
let debug_log_prepared = Atomic.make false

(* Prepares the debug log for writing -- its tree cleaned once, its directory created, its lock held
   -- in the scope its path was resolved in, the first time it is called. *)
let prepare_debug_log () =
  if not (Atomic.get debug_log_prepared) then (
    Option.iter !debug_log_file ~f:(fun (stem, scope) -> ignore (log_file_in ~scope stem : string));
    Atomic.set debug_log_prepared true)

type debug_runtime_config = {
  backend : [ `Flushing | `Db | `Printbox of [ `Text | `Html | `Markdown ] ];
  name : string;
  file_stem : string option;
  filename : string option;
  time_tagged : Minidebug_runtime.time_tagged;
  elapsed_times : Minidebug_runtime.elapsed_times;
  location_format : Minidebug_runtime.location_format;
  print_scope_ids : bool;
  verbose_scope_ids : bool;
  hyperlink : string;
  toc_entry : Minidebug_runtime.toc_entry_criteria;
  highlight_terms : Re.t;
  truncate_children : int option;
  prune_upto : int option;
  snapshot_every_sec : float option;
  prev_run_file : string option;
  diff_ignore_pattern : Re.t option;
  max_distance_factor : int option;
  scope_id_pairs : (int * int) list;
}

let make_runtime
    {
      backend;
      name;
      file_stem;
      filename;
      time_tagged;
      elapsed_times;
      location_format;
      print_scope_ids;
      verbose_scope_ids;
      hyperlink;
      toc_entry;
      highlight_terms;
      truncate_children;
      prune_upto;
      snapshot_every_sec;
      prev_run_file;
      diff_ignore_pattern;
      max_distance_factor;
      scope_id_pairs;
    } =
  (* The log a file-backed runtime writes: the database backend writes one even when the main domain
     logs to stdout. *)
  let log_stem = match (backend, file_stem) with `Db, None -> Some name | _, stem -> stem in
  debug_log_file := Option.map log_stem ~f:(fun stem -> (stem, artifacts_subdir ()));
  let runtime =
    match (backend, filename) with
    | `Flushing, None ->
        Minidebug_runtime.prefixed_runtime_flushing ~time_tagged ~elapsed_times ~location_format
          ~print_scope_ids ~verbose_scope_ids ~global_prefix:name ~for_append:false
          ~log_level:original_log_level ()
    | `Flushing, Some filename ->
        Minidebug_runtime.local_runtime_flushing ~time_tagged ~elapsed_times ~location_format
          ~print_scope_ids ~verbose_scope_ids ~global_prefix:name ~for_append:false
          ~log_level:original_log_level filename
    | `Printbox _, None ->
        Minidebug_runtime.prefixed_runtime ~time_tagged ~elapsed_times ~location_format
          ~print_scope_ids ~verbose_scope_ids ~global_prefix:name ~toc_entry
          ~toc_specific_hyperlink:"" ~highlight_terms ?truncate_children
          ~exclude_on_path:Re.(str "env")
          ~log_level:original_log_level ?snapshot_every_sec ()
    | `Printbox format, Some filename ->
        let toc_flame_graph, printbox_backend =
          match format with
          | `Text -> (false, `Text)
          | `Html -> (true, `Html Minidebug_runtime.default_html_config)
          | `Markdown -> (false, `Markdown Minidebug_runtime.default_md_config)
        in
        Minidebug_runtime.local_runtime ~time_tagged ~elapsed_times ~location_format
          ~print_scope_ids ~verbose_scope_ids ~global_prefix:name ~toc_flame_graph
          ~flame_graph_separation:50 ~toc_entry ~for_append:false ~max_inline_sexp_length:120
          ~hyperlink ~toc_specific_hyperlink:"" ~highlight_terms ?truncate_children
          ~exclude_on_path:Re.(str "env")
          ?prune_upto ~backend:printbox_backend ~log_level:original_log_level ?snapshot_every_sec
          ?prev_run_file ?diff_ignore_pattern ?max_distance_factor ~scope_id_pairs filename
    | `Db, _ ->
        let filename = Option.value ~default:(log_file_lookup name) filename in
        let db =
          Minidebug_db.debug_db_file ~time_tagged ~elapsed_times ~print_scope_ids ~verbose_scope_ids
            ~run_name:name ~log_level:original_log_level filename
        in
        fun () -> db
  in
  match log_stem with
  | None -> runtime
  | Some _ ->
      (* The log is prepared before ppx_minidebug can open a file, and no earlier. The printbox
         runtime opens its [.raw] companion when a thread first asks for it, so it is prepared at
         that request. The database and flushing runtimes open their files only at a log level above
         0 (the flushing one when a thread first asks for it, the database one at its first entry),
         so they are prepared at the first request that finds the level above 0 -- the configured
         level, at the first request, or one [set_log_level] raised since: a build with tracing
         compiled in asks for the runtime while [Utils] initializes ([restore_settings]), and at
         level 0 that prepares nothing, so a read-only lookup still removes nothing. [set_log_level]
         prepares the log before raising the level from 0. *)
      let opens_on_request = match backend with `Printbox _ -> true | `Flushing | `Db -> false in
      fun () ->
        (* Before the first request the runtime's level is the configured one. *)
        if opens_on_request || original_log_level > 0 then prepare_debug_log ();
        let rt = runtime () in
        (if not (Atomic.get debug_log_prepared) then
           let module D = (val rt) in
           if !D.log_level > 0 then prepare_debug_log ());
        rt

(* Keep the reads in an initializer: the eager-key census stops at function bodies. *)
let get_local_debug_runtime =
  let snapshot_every_sec =
    Option.join
    @@ str_nonempty ~f:Float.of_string_opt
    @@ get_global_arg ~default:"" ~arg_name:"snapshot_every_sec"
  in
  let time_tagged =
    match String.lowercase @@ get_global_arg ~default:"elapsed" ~arg_name:"time_tagged" with
    | "not_tagged" -> Minidebug_runtime.Not_tagged
    | "clock" -> Clock
    | "elapsed" -> Elapsed
    | s -> invalid_arg @@ "ocannl_time_tagged setting should be none, clock or elapsed; found: " ^ s
  in
  let elapsed_times =
    match String.lowercase @@ get_global_arg ~default:"not_reported" ~arg_name:"elapsed_times" with
    | "not_reported" -> Minidebug_runtime.Not_reported
    | "seconds" -> Seconds
    | "milliseconds" -> Milliseconds
    | "microseconds" -> Microseconds
    | "nanoseconds" -> Nanoseconds
    | s ->
        invalid_arg
        @@ "ocannl_elapsed_times setting should be not_reported, seconds or milliseconds, \
            microseconds or nanoseconds; found: " ^ s
  in
  let location_format =
    match String.lowercase @@ get_global_arg ~default:"beg_pos" ~arg_name:"location_format" with
    | "no_location" -> Minidebug_runtime.No_location
    | "file_only" -> File_only
    | "beg_line" -> Beg_line
    | "beg_pos" -> Beg_pos
    | "range_line" -> Range_line
    | "range_pos" -> Range_pos
    | s ->
        invalid_arg
        @@ "ocannl_location_format setting should be one of: no_location, file_only, beg_line, \
            beg_pos, range_line, range_pos; found: " ^ s
  in
  let backend =
    match
      String.lowercase @@ String.strip @@ get_global_arg ~default:"db" ~arg_name:"debug_backend"
    with
    | "text" -> `Printbox `Text
    | "html" -> `Printbox `Html
    | "markdown" -> `Printbox `Markdown
    | "flushing" -> `Flushing
    | "db" -> `Db
    | s ->
        invalid_arg
        @@ "ocannl_debug_backend setting should be text, html, markdown, flushing or db; found: "
        ^ s
  in
  let hyperlink = get_global_arg ~default:"./" ~arg_name:"hyperlink_prefix" in
  let print_scope_ids = get_global_flag ~default:false ~arg_name:"logs_print_scope_ids" in
  let verbose_scope_ids = get_global_flag ~default:false ~arg_name:"logs_verbose_scope_ids" in
  let log_main_domain_to_stdout =
    get_global_flag ~default:false ~arg_name:"log_main_domain_to_stdout"
  in
  let file_stem =
    if log_main_domain_to_stdout then None
    else Some (get_global_arg ~default:"debug" ~arg_name:"log_file_stem")
  in
  (* Paths only: the log tree is prepared for writing when the runtime is first asked for, not while
     [Utils] initializes (gh-ocannl-2570). *)
  let filename = Option.map file_stem ~f:log_file_lookup in
  let prev_run_file =
    let prefix = str_nonempty ~f:Fn.id @@ get_global_arg ~default:"" ~arg_name:"prev_run_prefix" in
    Option.map2 prefix file_stem ~f:(fun prefix stem -> log_file_lookup @@ prefix ^ stem ^ ".raw")
  in
  let toc_entry_minimal_depth =
    Option.to_list
    @@ Option.map ~f:(fun n -> Minidebug_runtime.Minimal_depth n)
    @@ registered_int_or_unset ~arg_name:"toc_entry_minimal_depth"
  in
  let toc_entry_minimal_size =
    Option.to_list
    @@ Option.map ~f:(fun n -> Minidebug_runtime.Minimal_size n)
    @@ registered_int_or_unset ~arg_name:"toc_entry_minimal_size"
  in
  let toc_entry_minimal_span =
    let parse arg =
      if String.is_empty arg then Some []
      else
        let len = String.length arg in
        if len < 3 then None
        else
          let count_s, unit_s = (String.prefix arg (len - 2), String.suffix arg 2) in
          let period =
            match unit_s with
            | "ns" -> Some Mtime.Span.ns
            | "us" -> Some Mtime.Span.us
            | "ms" -> Some Mtime.Span.ms
            | _ -> None
          in
          match (Int.of_string_opt count_s, period) with
          | Some n, Some p when n >= 0 -> Some [ Minidebug_runtime.Minimal_span Mtime.Span.(n * p) ]
          | _ -> None
    in
    registered_keyword ~arg_name:"toc_entry_minimal_span"
      ~expected:"a non-negative integer followed by ns, us or ms, or nothing to leave it unset"
      ~parse
  in
  let toc_entry =
    Minidebug_runtime.And (toc_entry_minimal_depth @ toc_entry_minimal_size @ toc_entry_minimal_span)
  in
  let debug_highlights =
    let arg = get_global_arg ~default:"" ~arg_name:"debug_highlights" in
    if String.is_empty arg then [] else String.split arg ~on:'|'
  in
  let highlight_re =
    let arg = get_global_arg ~default:"" ~arg_name:"debug_highlight_pcre" in
    Option.to_list @@ str_nonempty ~f:Re.Pcre.re arg
  in
  let highlight_terms = Re.(alt (highlight_re @ List.map debug_highlights ~f:str)) in
  let diff_ignore_pattern =
    str_nonempty ~f:Re.Pcre.re @@ get_global_arg ~default:"" ~arg_name:"diff_ignore_pattern_pcre"
  in
  let max_distance_factor = registered_int_or_unset ~arg_name:"diff_max_distance_factor" in
  let scope_id_pairs =
    let pairs_str = get_global_arg ~default:"" ~arg_name:"debug_scope_id_pairs" in
    if String.is_empty pairs_str then []
    else
      String.split pairs_str ~on:';'
      |> List.filter_map ~f:(fun pair_str ->
          match String.split pair_str ~on:',' with
          | [ id1; id2 ] ->
              Option.try_with (fun () ->
                  (Int.of_string (String.strip id1), Int.of_string (String.strip id2)))
          | _ -> None)
  in
  let truncate_children = registered_int_or_unset ~arg_name:"debug_log_truncate_children" in
  let prune_upto = registered_int_or_unset ~arg_name:"debug_log_prune_upto" in
  let name = get_global_arg ~default:"debug" ~arg_name:"log_file_stem" in
  make_runtime
    {
      backend;
      name;
      file_stem;
      filename;
      time_tagged;
      elapsed_times;
      location_format;
      print_scope_ids;
      verbose_scope_ids;
      hyperlink;
      toc_entry;
      highlight_terms;
      truncate_children;
      prune_upto;
      snapshot_every_sec;
      prev_run_file;
      diff_ignore_pattern;
      max_distance_factor;
      scope_id_pairs;
    }

let _get_local_debug_runtime = get_local_debug_runtime

[%%global_debug_log_level 0]

(* export OCANNL_LOG_LEVEL_UTILS=9 to enable debugging into the log_files/ directory. *)
[%%global_debug_log_level_from_env_var "OCANNL_LOG_LEVEL_UTILS"]

(* [%%global_debug_interrupts { max_nesting_depth = 100; max_num_children = 1000 }] *)

(* Whether a [set_log_level] call left the debug runtime at a level other than the configured one,
   which the runtime is created at. *)
let runtime_log_level_moved = Atomic.make false

let%diagn_sexp set_log_level level =
  settings.log_level <- level;
  Atomic.set runtime_log_level_moved (level <> original_log_level);
  [%log
    "Set log_level to",
    (* A level above 0 lets the runtime write: its log is prepared first (gh-ocannl-2570). *)
    (if level > 0 then prepare_debug_log ();
     Debug_runtime.log_level := level;
     level
      : int)]

(* A disabled routine-log request is diagnosed once per process, including repeated restores. *)
let routine_log_level_noticed = Atomic.make false

let routine_log_level_notice =
  "OCANNL notice: debug_log_from_routines=true is currently inactive: routine logging requires \
   log_level > 1. Set log_level=2 in the configuration, or raise it at runtime with \
   Utils.set_log_level / Train.CDSL.enable_all_debugs. This notice is printed once."

let restore_settings () =
  (* The traced [set_log_level] asks for the debug runtime, which can prepare its log for writing
     (gh-ocannl-2570); the runtime is created at the configured level, so it is called only when the
     level was moved since. *)
  if settings.log_level <> original_log_level || Atomic.get runtime_log_level_moved then
    set_log_level original_log_level;
  settings.debug_log_from_routines <-
    get_global_flag ~default:false ~arg_name:"debug_log_from_routines";
  if
    settings.debug_log_from_routines && settings.log_level <= 1
    && Atomic.compare_and_set routine_log_level_noticed false true
  then Stdio.eprintf "%s\n%!" routine_log_level_notice;
  settings.output_debug_files_in_build_directory <-
    get_global_flag ~default:false ~arg_name:"output_debug_files_in_build_directory";
  settings.fixed_state_for_init <-
    (let seed = get_global_arg ~arg_name:"fixed_state_for_init" ~default:"" in
     if String.is_empty seed then None
     else
       match Int.of_string_opt (String.strip seed) with
       | Some n -> Some n
       | None ->
           raise
             (Invalid_config_value
                { key = "fixed_state_for_init"; value = seed; expected = "an integer" }));
  settings.print_decimals_precision <- registered_int ~arg_name:"print_decimals_precision";
  settings.check_half_prec_constants_cutoff <-
    Some (registered_float ~arg_name:"check_half_prec_constants_cutoff");
  settings.default_prng_variant <- get_global_arg ~default:"light" ~arg_name:"default_prng_variant";
  (* [big_models] is the pre-gh-ocannl-344 name; read it as a fallback so existing configs / CLI /
     OCANNL_BIG_MODELS still enable 64-bit index and pool-offset widths when [large_models] is
     unset. The fallback is taken on the source, not by passing [big_models]' value as
     [large_models]' default: that would read [large_models] under a second default whenever
     [big_models] changed between two [restore_settings] (gh-ocannl-1861). *)
  settings.large_models <-
    (let big_models = get_global_flag ~default:false ~arg_name:"big_models" in
     match get_global_arg_with_source ~default:"false" ~arg_name:"large_models" with
     | _, From_default -> big_models
     | value, _ -> bool_of_config_string ~arg_name:"large_models" value)

(* At initialization the runtime is at the configured level already: restoring it asks for no
   runtime, so a process that never logs -- a read-only lookup -- prepares no log, in a build with
   tracing compiled in too. *)
let () =
  settings.log_level <- original_log_level;
  restore_settings ()

(* An argument that ADDRESSES OCANNL -- it carries the prefix -- and that no known key would be read
   from. Only the qualified spellings are eligible: a prefix-free `--verbose` belongs to the host
   application, and OCANNL has no standing to call it unknown.

   The test is "would some key read this argument", asked of {!cmdline_arg_is_config_key}. Its union
   of candidate prefixes is unchanged by the longest-key ownership in {!cmdline_arg_value}, so the
   warning and reader agree about which arguments are read. *)
let () =
  (* The leading dash is what makes an argument addressed rather than positional, which is why
     `cmdline_var_names` no longer reads bare qualified spellings: these four prefixes now cover
     every spelling it emits, so nothing is read that cannot also be diagnosed (Codex P2 on PR
     #363). A bare `ocannl_config` on a host tool's commandline is a path, and stays one.

     Case-folded, because the uppercase spellings are read too: `--OCANNL_LOG_LEVEL=1` is a setting,
     `--OCANNL_NOT_A_KEY=1` is a mistake, and both address OCANNL. *)
  let ocannl_prefixes = [ "--ocannl_"; "--ocannl-"; "-ocannl_"; "-ocannl-" ] in
  let addresses_ocannl arg =
    let lower = String.lowercase arg in
    List.exists ocannl_prefixes ~f:(fun p -> String.is_prefix ~prefix:p lower)
  in
  (* On an [ocannl]-prefixed argument the per-key [qualified_only] of {!cmdline_arg_is_config_key}
     coincides with matching every key's qualified spellings — unqualified spellings cannot match a
     prefixed argument — so the warning and the tools' pass-through share one predicate and cannot
     drift apart. *)
  Array.iter Stdlib.Sys.argv ~f:(fun arg ->
      if addresses_ocannl arg && not (cmdline_arg_is_config_key arg) then
        Stdio.eprintf "OCANNL warning: unknown commandline argument %S\n%!" arg)

let with_runtime_debug () = settings.output_debug_files_in_build_directory && settings.log_level > 1
let debug_log_from_routines () = settings.debug_log_from_routines && settings.log_level > 1
let never_capture_stdout () = get_global_flag ~default:false ~arg_name:"never_capture_stdout"

(* gh-ocannl-1308: the test-only forced [Tile_mma] decline; documented in the interface. *)
let force_tile_mma_decline_from_env =
  match Stdlib.Sys.getenv_opt "OCANNL_TOOL_TEST_FORCE_TILE_MMA_DECLINE" with
  | None | Some ("" | "0") -> Ok false
  | Some "1" -> Ok true
  | Some other -> Error other

let force_tile_mma_decline : bool option ref = ref None

let tile_mma_decline_forced () =
  match !force_tile_mma_decline with
  | Some forced -> forced
  | None -> (
      match force_tile_mma_decline_from_env with
      | Ok forced -> forced
      | Error value ->
          invalid_arg
            (Printf.sprintf
               "OCANNL_TOOL_TEST_FORCE_TILE_MMA_DECLINE=%S: expected 1 (force every Tile_mma to \
                decline), 0 or empty (off)"
               value))

let routine_logs_discarded () =
  match Stdlib.Sys.getenv_opt "OCANNL_TOOL_DISCARD_ROUTINE_LOGS" with
  | None | Some ("" | "0") -> false
  | Some "1" -> true
  | Some value ->
      invalid_arg
        (Printf.sprintf
           "OCANNL_TOOL_DISCARD_ROUTINE_LOGS=%S: expected 1 (C kernels compiled for logging write \
            no log), 0 or empty (off)"
           value)

external detach_c_stderr : unit -> bool = "ocannl_detach_c_stderr"
(** Move the C runtime's [stderr] onto its own descriptor, duplicated from the process's real
    stderr, so that foreign C libraries' diagnostics follow the real stderr rather than whatever
    later takes over fd 2 (gh-ocannl-1031). Reports whether it took effect.

    The chatter that forced it is ROCm's: Ubuntu 26.04 ships an assertions-enabled libhsa-runtime64
    7.1.0, whose live [debug_print] costs one [Signal 0x... time stamps may be invalid.] per
    [hipEventRecord] -- unavoidably, since ROCclr profiles every event marker regardless of
    [hipEventDisableTiming] and no runtime switch reaches the print. That belongs on stderr and the
    project already treats stderr as the chatter channel, but ppx_expect redirects fd 1 AND fd 2
    into the file it diffs, so the chatter lands in a [%%expect] golden. Nothing is filtered here:
    the lines still reach the real stderr and the run log, and OCaml's own [Stdlib.stderr] keeps
    writing to fd 2, so the library's own diagnostics are unchanged. *)

(* At module initialization, so the descriptor is duplicated from the real stderr before any test
   harness or capture wrapper has had a chance to redirect fd 2. *)
let c_stderr_detached =
  get_global_flag ~default:true ~arg_name:"detach_c_stderr" && detach_c_stderr ()

external host_is_darwin_stub : unit -> bool = "ocannl_host_is_darwin"
external host_is_arm64_stub : unit -> bool = "ocannl_host_is_arm64"

(* gh-ocannl-1741: the build target's answer, so no caller shells out to [uname]. See the
   interface. *)
let host_is_darwin = host_is_darwin_stub ()
let host_is_darwin_arm64 = host_is_darwin && host_is_arm64_stub ()

external c_stderr_replaceable : unit -> bool = "ocannl_c_stderr_replaceable"
(** Whether this C runtime's [stderr] can be replaced at all (glibc, Darwin): the predicate both
    {!detach_c_stderr} and {!collapse_c_stderr_noise} are compiled under, so a test can tell a host
    that cannot from a stub that failed. *)

external collapse_c_stderr_noise : unit -> bool = "ocannl_collapse_c_stderr_noise"
(** Replace the C runtime's [stderr] by a stream that writes through to the same descriptor but
    collapses the ROCm runtime's [Signal 0x... time stamps may be invalid.] lines into a count
    (gh-ocannl-1370): the first is written, with a note that later ones are counted, and the count
    is reported in one line at exit. Every other byte is written through at once and in order.
    Reports whether it took effect (glibc and Darwin only). Idempotent.

    {!c_stderr_detached} keeps the line out of a ppx_expect golden, but not off the run log, where
    an assertions-enabled ROCr prints one per recorded event -- 268,172 for one autotuning test --
    and Dune truncates a long action output from the middle, which is where the test's own
    diagnostics were. *)

(** Whether the C runtime's [stderr] collapses the ROCm runtime's per-event chatter, installing the
    filter on first force when [collapse_foreign_stderr_noise] (default true) asks for it. The HIP
    backend forces it when it opens a device, before creating its stream; nothing else does, so no
    other process's C stream is replaced. *)
let c_stderr_noise_collapsed =
  lazy
    (get_global_flag ~default:true ~arg_name:"collapse_foreign_stderr_noise"
    && collapse_c_stderr_noise ())

include Exit_teardown

let bounded_exit_teardown =
  Exit_teardown.bounded_exit_teardown ~read_timeout:(fun () ->
      get_global_arg
        ~default:(Float.to_string default_exit_stream_teardown_timeout)
        ~arg_name:"exit_stream_teardown_timeout")

include Device_deadline

(* Read once here, after stderr setup, while the process has one domain. The configuration reader
   records accesses in a table that guarded calls from other domains must not touch. Config_key_scan
   stops at the local module alias below, so it does not attribute this startup read to guarded
   callers that only use the saved value. *)
module Device_init_setting = struct
  let seconds =
    get_global_arg
      ~default:(Float.to_string default_device_init_deadline)
      ~arg_name:"device_init_deadline"
    |> Device_deadline.parse_seconds
end

let with_device_init_deadline ~backend_name f =
  let module Deadline = Device_init_setting in
  Device_deadline.with_device_init_deadline ~seconds:Deadline.seconds ~backend_name f

(** A fresh non-negative integer per call, wrapping to 0 on overflow. Backends use it to tell one
    run of a kernel from the next: cc names each dynamically loaded library by it (there can be only
    one library of a given name in a process), and the GPU backends prefix a launch's routine logs
    with it. Process-wide rather than per backend, so that ids never collide across the backends a
    process links. *)
let get_global_run_id =
  (* Atomic: cc library paths rely on these ids being unique within the process (gh-ocannl-1197). *)
  let next_id = Atomic.make 0 in
  fun () -> Atomic.fetch_and_add next_id 1 + 1

module Lazy = struct
  include Lazy

  let sexp_of_t = Minidebug_runtime.sexp_of_lazy_t
  let sexp_of_lazy_t = Minidebug_runtime.sexp_of_lazy_t
end

type requirement =
  | Skip
  | Required
  | Optional of { callback_if_missing : unit -> unit [@sexp.opaque] }
[@@deriving sexp_of]

(* The file is truncated at once, as before, but no descriptor outlives a call: the printer is
   dropped without a close, so a channel kept open across calls leaked one descriptor per artifact
   per compile -- three per lowered routine -- until a long test ran out of them
   (gh-ocannl-1784). *)
let output_to_build_file ?suffix ~extension name =
  if settings.output_debug_files_in_build_directory then (
    let path = routine_artifact_path ?suffix ~extension name in
    Stdio.Out_channel.with_file path ~f:(fun _ -> ());
    let print doc =
      Stdio.Out_channel.with_file ~append:true path ~f:(fun f ->
          PPrint.ToChannel.pretty 0.7 100 f doc)
    in
    Some print)
  else None

exception User_error of string

(* Whether the lines reached the debug trace: the block below is compiled out unless the build set
   [OCANNL_LOG_LEVEL_UTILS], and only its body sets [reached] (gh-ocannl-1999). Local to the call:
   the worker domains of [multidev_cc] deliver their routines' logs concurrently. *)
let%diagn_sexp log_trace_tree _logs =
  let reached = ref false in
  ([%log_block
     "trace tree";
     reached := true;
     let split_with_seps sep s =
       let tokens = Re.split_full sep s in
       List.map tokens ~f:(function `Text tok -> tok | `Delim sep -> Re.Group.get sep 0)
     in
     let header_sep =
       let open Re in
       compile (seq [ str " "; opt any; str "="; str " " ])
     in
     let sep s = String.concat ~sep:"\n" @@ String.split ~on:'$' s in
     let rec loop = function
       | [] -> []
       | line :: more when String.is_empty line -> loop more
       | "COMMENT: end" :: more -> more
       | comment :: more when String.is_prefix comment ~prefix:"COMMENT: " ->
           let more =
             [%log_entry
               sep @@ String.chop_prefix_exn ~prefix:"COMMENT: " comment;
               loop more]
           in
           loop more
       | source :: trace :: more when String.is_prefix source ~prefix:"# " ->
           (let source = sep @@ String.chop_prefix_exn ~prefix:"# " source in
            match split_with_seps header_sep @@ sep trace with
            | [] | [ "" ] -> [%log source]
            | header1 :: assign1 :: header2 :: body ->
                let header = String.concat [ header1; assign1; header2 ] in
                let body = String.concat body in
                let _message = Sexp.(List [ Atom header; Atom source; Atom body ]) in
                [%log (_message : Sexp.t)]
            | _ -> [%log source, trace]);
           loop more
       | _line :: more ->
           [%log sep _line];
           loop more
     in
     let rec loop_logs logs =
       let output = loop logs in
       if not (List.is_empty output) then
         [%log_block
           "TRAILING LOGS:";
           loop_logs output]
     in
     loop_logs _logs]);
  !reached

include Datatypes
module Cpu_topology = Cpu_topology

(* Re-exported rather than left as a bare sibling: [utils.ml] is the library's interface module, so
   [Utils.Atomic_file] is the only spelling a dependant can reach it by. *)
module Atomic_file = Atomic_file

(* Re-exported for the same reason (gh-ocannl-1558): the autotuner's co-tenant signal. *)
module Host_load = Host_load

type build_file_channel = { f_path : string; oc : Stdlib.out_channel; finalize : unit -> unit }

let open_build_file ?(suffix = "") ~extension name : build_file_channel =
  let f_path =
    if settings.output_debug_files_in_build_directory then
      routine_artifact_path ~suffix ~extension name
    else
      (* The kernel name cut as an owned artifact's is: a routine's name has no length limit, and a
         compiler names its own temporaries after the source, so an uncut name fails the compile
         with "File name too long" (gh-ocannl-1335). *)
      Stdlib.Filename.temp_file (library_kernel_name (name ^ suffix) ^ "_") extension
  in
  (* (try Stdlib.Sys.remove f_path with _ -> ()); *)
  let oc = Out_channel.open_text f_path in
  let finalize () =
    Stdio.Out_channel.flush oc;
    Stdio.Out_channel.close oc
  in
  { f_path; oc; finalize }

include Stdout_capture

let capture_stdout_logs arg =
  if never_capture_stdout () || not (debug_log_from_routines ()) then arg ()
  else Stdout_capture.capture_stdout_logs arg

(** [routine_log_window ~drain launch] runs a logged CUDA or HIP routine's [launch] -- which
    registers the routine's log processor and launches its kernel -- so that, while
    [debug_log_to_stream_files] is on, the kernel's device-side [printf] never reaches stdout
    (gh-ocannl-1636). Those runtimes write a kernel's [printf] to process stdout at whichever
    synchronization point, later launch or blocking copy comes next, and only a
    [capture_stdout_logs] window hands the lines to the processor that writes the stream file. So
    outside every window it opens one around [launch] followed by [drain], the synchronization that
    empties the device's printf buffer, and every line of this launch is in the stream file when it
    returns. Inside a window of the calling domain it only runs [launch]: that window collects the
    lines, as before. Beside another domain's live window it raises: one capture window is live per
    process at a time, and only its own domain may use it. With the key off the lines are relogged
    through the debug trace, which needs the caller's window, as before -- and a default build
    compiles that trace out, so there the lines are dropped with {!log_debug_routine_logs}'s one
    notice (gh-ocannl-1999); [never_capture_stdout] still turns every capture off. *)
let routine_log_window ~drain launch =
  Stdout_capture.routine_log_window
    ~to_stream_files:(fun () ->
      get_global_flag ~default:false ~arg_name:"debug_log_to_stream_files")
    ~capture:capture_stdout_logs ~drain launch

(* Whether this process has said that it drops routine log lines (gh-ocannl-1999). *)
let routine_logs_dropped_noticed = Atomic.make false

let routine_logs_dropped_notice =
  "OCANNL notice: routine log lines are being dropped. debug_log_from_routines is on, but \
   debug_log_to_stream_files is off and this build's debug trace is compiled out \
   (OCANNL_LOG_LEVEL_UTILS was not set at build time). Set debug_log_to_stream_files=true to read \
   them in the log files directory. The kernels are still compiled for logging: serial and \
   unvectorized, formatting every line. This notice is printed once."

let log_debug_routine_logs ~log_contents ~stream_name =
  if get_global_flag ~default:false ~arg_name:"debug_log_to_stream_files" then
    let stream_file_name = diagn_log_file @@ stream_name ^ ".log" in
    Stdio.Out_channel.with_file stream_file_name ~append:true ~f:(fun oc ->
        List.iter log_contents ~f:(fun line -> Stdio.Out_channel.output_line oc line))
  else
    let traced = log_trace_tree log_contents in
    (* A default build compiles the trace out, so the lines end here, unread: say so, once, rather
       than leave the user looking for them (gh-ocannl-1999). *)
    if
      (not traced)
      && (not (List.is_empty log_contents))
      && Atomic.compare_and_set routine_logs_dropped_noticed false true
    then Stdio.eprintf "%s\n%!" routine_logs_dropped_notice

let log_debug_routine_file ~log_file_name ~stream_name =
  let log_contents = Stdio.In_channel.read_lines log_file_name in
  log_debug_routine_logs ~log_contents ~stream_name;
  Stdlib.Sys.remove log_file_name

let gcd a b =
  let rec loop a b = if b = 0 then a else loop b (a % b) in
  loop (abs a) (abs b)

include Host_fingerprint

external reraise : exn -> 'a = "%reraise"

(* gh-ocannl-2850: non-allocating cleanup combinators matching [Stdlib.Mutex.protect]'s [@inline
   never] + [%reraise] discipline so [Sys.Break] cannot skip cleanup between a body's exception and
   its cleanup action. *)
let[@inline never] rec finish_cleanup f =
  match f () with
  | () -> ()
  | exception exn ->
      finish_cleanup f;
      reraise exn

let[@inline never] protect_cleanup ~finally f =
  match f () with
  | result ->
      finish_cleanup finally;
      result
  | exception exn ->
      finish_cleanup finally;
      reraise exn

let[@inline never] with_acquired ~acquire ~release f =
  let resource = acquire () in
  match f resource with
  | result ->
      release resource;
      result
  | exception exn ->
      release resource;
      reraise exn
