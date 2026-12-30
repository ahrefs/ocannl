(* ahrefs/ocannl#2666, row H4: which [build_files/] artifacts [Batch_compile] writes and removes
   around a batch's compile, and when, under each backend's conventions. The rendering and the
   compiler are fakes, so every backend's rule is checked on every host;
   [arrayjit/test/test_backend_compile_driver] has the rest of the module's contract, and
   [routine_artifact_paths] the files of real compiles. *)
open Base
open Verdict.Claims
module BC = Ir.Batch_compile
module Generated = Test_utils.Generated

(* CUDA's conventions; the cases below vary one field at a time. *)
let gpu : BC.conventions =
  {
    facts = Ir.Backend_intf.cc_facts;
    compiler_writes_sources = false;
    uncached_compile_locks = true;
    stale_artifacts = Stale_outputs_cleared { code = ".fakecode"; log = ".fakelog" };
    at_link = false;
  }

let driver conventions : unit BC.t = BC.create conventions ~capacity_bytes:(fun () -> 1024)

(* A batch of kernels named [<name>_a], [<name>_b], ..., each with a one-line text. *)
let prepare name texts =
  let text = Array.of_list texts in
  let launch : Ir.Low_level.launch_dims = { grid = [| 1; 1; 1 |]; block = [| 1; 1; 1 |] } in
  BC.prepare ~batch:true ~render:(fun () ->
      {
        Ir.C_syntax.entries =
          Array.mapi text ~f:(fun i _ ->
              ((), name ^ "_" ^ String.of_char (Char.of_int_exn (Char.to_int 'a' + i)), launch));
        assemble =
          (fun kernels -> String.concat ~sep:"\n" (List.map kernels ~f:(fun i -> text.(i))));
        assemble_units = (fun _ ~max_units:_ ~min_unit_bytes:_ -> []);
        attribute = (fun _ exn backtrace -> Stdlib.Printexc.raise_with_backtrace exn backtrace);
        key_text = (fun i -> text.(i));
      })

let compile ?(on_call = fun _ -> ()) t batch =
  ignore
    (BC.compile t batch
       ~options:(Per_batch (fun () -> []))
       ~start:(fun job () -> on_call job)
       ~program_of:(fun _ () -> ((), 1))
       ()
      : (unit * string) array)

let exists ?suffix ?ext name = Stdlib.Sys.file_exists (Generated.path ?suffix ?ext name)

(* What the compiler of a batch's one missing kernel finds: the full source, its own part's source,
   and whether it is told where that is. *)
let found_by_compiler conventions name =
  let t = driver conventions in
  compile t (prepare name [ "a text" ]);
  Generated.arm name;
  let found = ref None in
  compile t
    (prepare name [ "a text"; "b text" ])
    ~on_call:(fun job ->
      found := Some [ exists name; exists ~suffix:job.suffix name; Option.is_some job.source_path ]);
  Option.value_exn !found

let () =
  Generated.init ~backend_name:"cc";
  Utils.settings.output_debug_files_in_build_directory <- true;
  (* With debug files on, an ambient [log_level] above 1 is device debugging, which bypasses the
     cache. *)
  Utils.settings.log_level <- 0;
  p "the full and part sources are written before the compiler runs"
    (List.equal Bool.equal (found_by_compiler gpu "before") [ true; true; true ]);
  p "the full source holds every kernel whatever was compiled"
    (String.equal (Generated.read "before") "a text\nb text");
  p "and the part what was compiled"
    (String.equal (Generated.read ~suffix:".part0" "before") "b text");
  p "a compiler that writes its own sources finds none"
    (List.equal Bool.equal
       (found_by_compiler { gpu with compiler_writes_sources = true } "after")
       [ false; false; false ]);
  p "and the full source is written after it"
    (String.equal (Generated.read "after") "a text\nb text" && not (exists ~suffix:".part0" "after"))

(* What an all-hit compile leaves of the files an earlier compile left, here planted: each one still
   as planted, or rewritten. *)
let planted =
  [
    ("", ".fakecode");
    ("", ".fakelog");
    (".part7", ".c");
    (".part7", ".fakecode");
    ("", ".unrelated");
  ]

let left conventions name =
  let t = driver conventions in
  let batch = prepare name [ "a text"; "b text" ] in
  compile t batch;
  List.iter planted ~f:(fun (suffix, ext) ->
      Stdio.Out_channel.write_all (Generated.path ~suffix ~ext name) ~data:"stale");
  compile t batch;
  List.filter_map planted ~f:(fun (suffix, ext) ->
      if not (exists ~suffix ~ext name) then None
      else
        let rewritten = not (String.equal (Generated.read ~suffix ~ext name) "stale") in
        Some (suffix ^ ext ^ if rewritten then " rewritten" else ""))

let p_left claim conventions name expected =
  let left = left conventions name in
  p claim (List.equal String.equal left expected) ~detail:(fun () -> String.concat ~sep:", " left)

let () =
  p_left "outputs and parts are cleared, and the all-hit log is written" gpu "outputs"
    [ ".fakelog rewritten"; ".unrelated" ];
  p "with its header alone"
    (String.equal
       (Generated.read ~ext:".fakelog" "outputs")
       "/* kernel code cache: compiled 0 of 2 kernels, reused 2 */\n");
  p_left "source parts alone are cleared"
    { gpu with stale_artifacts = Stale_parts_cleared }
    "parts"
    [ ".fakecode"; ".fakelog"; ".part7.fakecode"; ".unrelated" ];
  (* Processes on different backends can share the directory, so neither rule may take the files of
     a cc compile that is running in another. *)
  List.iter
    [
      ("source parts", BC.Stale_parts_cleared, "owned_cc");
      ("outputs", gpu.stale_artifacts, "owned_gpu");
    ]
    ~f:(fun (rule, stale_artifacts, name) ->
      let t = driver { gpu with stale_artifacts } in
      let batch = prepare name [ "a text"; "b text" ] in
      compile t batch;
      let plant path =
        Stdio.Out_channel.write_all path ~data:"planted";
        path
      in
      let unit_view = plant (Generated.path ~suffix:".part7.tu1" name) in
      let owned =
        List.map
          (List.cartesian_product [ ".part7"; ".part7.tu1" ]
             [ ".c"; Utils.dynamic_library_extension ])
          ~f:(fun (suffix, extension) ->
            plant (Utils.owned_artifact_file ~run_id:1 ~extension (name ^ suffix)))
      in
      compile t batch;
      p (rule ^ ": a part's compilation unit is cleared") (not (Stdlib.Sys.file_exists unit_view));
      p_all (rule ^ ": a cc compile's owner-named files are not") owned ~f:Stdlib.Sys.file_exists)

(* The locks taken by [n] all-hit compiles. The lock is held meanwhile, and a [Mutex] refuses its
   holder a second time. *)
let () =
  let locks ~debug_files n =
    let t = driver { gpu with stale_artifacts = Stale_parts_cleared } in
    let batch = prepare "locks" [ "a text"; "b text" ] in
    compile t batch;
    Utils.settings.output_debug_files_in_build_directory <- debug_files;
    Exn.protect
      ~f:(fun () ->
        Stdlib.Mutex.protect (BC.compile_lock t) (fun () ->
            List.count (List.range 0 n) ~f:(fun _ ->
                match compile t batch with () -> false | exception Sys_error _ -> true)))
      ~finally:(fun () -> Utils.settings.output_debug_files_in_build_directory <- true)
  in
  p "with debug files on, every all-hit compile takes the lock" (locks ~debug_files:true 3 = 3);
  p "with them off, none does" (locks ~debug_files:false 3 = 0)
