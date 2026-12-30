open Base

type stale_artifacts =
  | Stale_parts_cleared
  | Stale_outputs_cleared of { code : string; log : string }

type conventions = {
  facts : Backend_intf.backend_facts;
  compiler_writes_sources : bool;
  uncached_compile_locks : bool;
  stale_artifacts : stale_artifacts;
  at_link : bool;
}

type 'p t = {
  conventions : conventions;
  cache : ('p * string) Kernel_code_cache.t;
  lock : Stdlib.Mutex.t;
}

let create conventions ~capacity_bytes =
  { conventions; cache = Kernel_code_cache.create ~capacity_bytes; lock = Stdlib.Mutex.create () }

let stats t = Kernel_code_cache.stats t.cache
let compile_lock t = t.lock

type 'kparams batch = {
  artifact_name : string;
  full_source : string;
  symbols : string array;
  rendered : ('kparams C_syntax.rendered_batch[@sexp.opaque]);
}
[@@deriving sexp_of]

let prepare ~batch ~render =
  Compile_cost.record_reuse_capable ();
  let rendered : _ C_syntax.rendered_batch = render () in
  let n = Array.length rendered.entries in
  Compile_cost.record_kernels ~rendered:n ~compiled:0;
  let symbols = Array.map rendered.entries ~f:(fun (_, name, _) -> name) in
  let artifact_name =
    if batch then
      match String.(strip ~drop:(equal_char '_') @@ common_prefix (Array.to_list symbols)) with
      | "" -> "batch"
      | prefix -> prefix
    else symbols.(0)
  in
  { artifact_name; full_source = rendered.assemble (List.init n ~f:Fn.id); symbols; rendered }

type job = {
  suffix : string;
  kernels : int list;
  source : string;
  source_path : string option;
  options : string list;
  log_header : string;
}

type options = Per_batch of (unit -> string list) | Of_source of (string -> string list)

type ('c, 'w) concurrent = {
  split : Kernel_code_cache.split;
  worker : job -> unit -> 'w;
  collect : job -> 'w -> 'c;
}

let part_suffix = ".part"

(* Removes what an earlier compile of [name] left; an all-hit compile passes the [log_header] it has
   no compiler call to write. *)
let clear_stale conventions ~name ?log_header () =
  let clear ~ours =
    let extension = conventions.facts.source_extension in
    let dir = Stdlib.Filename.dirname (Utils.routine_artifact_path ~extension name) in
    try
      Array.iter (Stdlib.Sys.readdir dir) ~f:(fun file ->
          if ours file then
            try Stdlib.Sys.remove (Stdlib.Filename.concat dir file) with Sys_error _ -> ())
    with Sys_error _ -> ()
  in
  let part_prefix = Utils.routine_artifact_name ~suffix:part_suffix ~extension:"" name in
  (* [<k>] or [<k>.tu<j>] before the extension and nothing else: [<name>.part<k>_pid...] is a source
     copy or a library of a cc compile ([Utils.owned_artifact_file]), which may be running in
     another process, on whatever backend this one is; [lock] does not reach it. *)
  let is_part ~extensions file =
    let number s = (not (String.is_empty s)) && String.for_all s ~f:Char.is_digit in
    let is_index part =
      match String.split part ~on:'.' with
      | [ k ] -> number k
      | [ k; unit ] -> number k && Option.exists (String.chop_prefix unit ~prefix:"tu") ~f:number
      | _ -> false
    in
    Option.exists (String.chop_prefix file ~prefix:part_prefix) ~f:(fun rest ->
        List.exists extensions ~f:(fun suffix ->
            Option.exists (String.chop_suffix rest ~suffix) ~f:is_index))
  in
  let source = conventions.facts.source_extension in
  if Utils.settings.output_debug_files_in_build_directory then
    match conventions.stale_artifacts with
    | Stale_parts_cleared -> clear ~ours:(is_part ~extensions:[ source ])
    | Stale_outputs_cleared { code; log } ->
        clear ~ours:(fun file ->
            is_part ~extensions:[ source; code; log ] file
            || List.exists [ code; log ] ~f:(fun extension ->
                String.equal file (Utils.routine_artifact_name ~extension name)));
        Option.iter log_header ~f:(fun data ->
            Stdio.Out_channel.write_all (Utils.routine_artifact_path ~extension:log name) ~data)

let compile t (b : _ batch) ?(cacheable = fun () -> true) ~options ?(extra_key_parts = fun () -> [])
    ?(diagnose = fun _ _ -> None) ?concurrent ~start ~program_of () =
  let { conventions; cache; lock } = t in
  let name = b.artifact_name in
  let n = Array.length b.symbols in
  let all = List.init n ~f:Fn.id in
  let write_source ?suffix source =
    C_syntax.write_source_artifact conventions.facts ?suffix ~name source
  in
  (* The routine's full source is its source artifact whatever is compiled: the debug view of what
     codegen emitted, which tests read, does not depend on what the cache held. *)
  let full_path =
    if conventions.compiler_writes_sources then None else write_source b.full_source
  in
  let log_header n_compiled =
    Printf.sprintf "/* kernel code cache: compiled %d of %d kernels, reused %d */\n" n_compiled n
      (n - n_compiled)
  in
  (* Every kernel in batch order is the routine's own source. Any other set is a part, compiled
     under the name its artifact takes, so that diagnostics point at the text the compiler read. *)
  let job ~log_header ~group ~n_groups key_options kernels =
    (* [Per_batch] options only key the cache. *)
    let options = match options with Per_batch _ -> [] | Of_source _ -> key_options in
    let job =
      if n_groups = 1 && List.equal Int.equal kernels all then
        {
          suffix = "";
          kernels;
          source = b.full_source;
          source_path = full_path;
          options;
          log_header;
        }
      else
        let suffix = part_suffix ^ Int.to_string group in
        let source = b.rendered.assemble kernels in
        let source_path =
          if conventions.compiler_writes_sources then None else write_source ~suffix source
        in
        { suffix; kernels; source; source_path; options; log_header }
    in
    (* Before the compiler runs: a program it refuses was still given these kernels. *)
    Compile_cost.record_kernels ~rendered:0 ~compiled:(List.length kernels);
    job
  in
  let compile_group ~log_header ~group ~n_groups options kernels =
    let job = job ~log_header ~group ~n_groups options kernels in
    let run = start job in
    let compiled =
      if conventions.at_link then run ()
      else
        try Compile_cost.time_device run
        with exn ->
          let backtrace = Stdlib.Printexc.get_raw_backtrace () in
          let exn = Option.value (diagnose job exn) ~default:exn in
          b.rendered.attribute kernels exn backtrace
    in
    program_of job compiled
  in
  let enabled =
    Kernel_code_cache.enabled cache && (not (Utils.with_runtime_debug ())) && cacheable ()
  in
  if not enabled then
    let compile_all () =
      clear_stale conventions ~name ();
      let options = match options with Per_batch _ -> [] | Of_source f -> f b.full_source in
      let program, _ = compile_group ~log_header:(log_header n) ~group:0 ~n_groups:1 options all in
      Array.map b.symbols ~f:(fun symbol -> (program, symbol))
    in
    if conventions.uncached_compile_locks then Stdlib.Mutex.protect lock compile_all
    else compile_all ()
  else
    let options =
      match options with
      | Per_batch f -> Array.create ~len:n (f ())
      | Of_source f -> Array.init n ~f:(fun i -> f (b.rendered.assemble [ i ]))
    in
    let keys =
      let extra = extra_key_parts () in
      Array.init n ~f:(fun i ->
          Kernel_code_cache.key ~parts:(options.(i) @ [ b.rendered.key_text i ] @ extra))
    in
    let header = ref "" in
    (* The stages of [compile_group], as [Kernel_code_cache.resolve] splits them over domains. The
       device time is the concurrent phase's wall time, timed on the calling domain: the census is
       domain-local, and a sum over the overlapping compiles would overstate it. *)
    let concurrent =
      Option.map concurrent ~f:(fun make ->
          let { split; worker; collect } = make () in
          {
            Kernel_code_cache.split;
            prepare =
              (fun ~group ~n_groups options kernels ->
                let job = job ~log_header:!header ~group ~n_groups options kernels in
                let run = worker job in
                fun () -> (job, run ()));
            finish = (fun ~group:_ (job, result) -> program_of job (collect job result));
            (* Here and not on the compile's domain: attribution prints the exception, and a vendor
               binding's printer can use [Format.str_formatter], which is not domain-safe. *)
            reraise =
              (fun ~group:_ kernels exn backtrace -> b.rendered.attribute kernels exn backtrace);
            phase = Compile_cost.time_device;
          })
    in
    let resolved =
      Kernel_code_cache.resolve cache ~lock ~keys ~options ~symbols:b.symbols
        ~always_lock:Utils.settings.output_debug_files_in_build_directory
        ~before_compile:(fun ~n_compiled ~n_groups ->
          header := log_header n_compiled;
          clear_stale conventions ~name ?log_header:(Option.some_if (n_groups = 0) !header) ())
        ?concurrent
        ~compile_group:(fun ~group ~n_groups options kernels ->
          compile_group ~log_header:!header ~group ~n_groups options kernels)
        ()
    in
    if conventions.compiler_writes_sources then ignore (write_source b.full_source : string option);
    resolved
