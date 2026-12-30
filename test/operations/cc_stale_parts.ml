(* ahrefs/ocannl#2639: the [.part<k>.c] views in [build_files/] after real cc compiles of one name
   are the last compile's. [batch_compile_artifacts] has the rule under each backend's conventions,
   with a fake compiler.

   A second process of this executable, run as [cc_stale_parts sibling], shares the directory: its
   part stays while it runs. *)
open Base
open Verdict.Claims
module CC = Ir.Compile_cost
module Generated = Test_utils.Generated

(* Read once a process, so stated before the first compile: an ambient value could turn the kernel
   cache off, and with it the parts. *)
let () =
  List.iter
    [ ("cc_kernel_cache_mib", "256"); ("output_dlls_in_build_directory", "false") ]
    ~f:(fun (key, data) -> Utils.state_config ~key ~data);
  Utils.settings.log_level <- 0;
  Utils.settings.output_debug_files_in_build_directory <- true

let cell = Ll_test.node_factory ~first_id:2639 ~dims:[| 1 |] () "cell"

(* The kernels compiled, of a batch named [stale] whose two kernels store these constants. *)
let compile constants =
  let names = [| "stale_a"; "stale_b" |] in
  let kernel name constant =
    Ll_builders.sealed
      (Ll_test.optimize ~requests:(Ll_test.stored cell) ~name
         (Ll_test.set cell [| Ll_test.fixed 0 |] (Ll_test.c constant)))
  in
  let (_ : Context.Cc_backend.procedure array), cost =
    CC.with_census (fun () ->
        Context.Cc_backend.compile_batch ~names Ir.Indexing.Empty
          (Array.map2_exn names constants ~f:kernel))
  in
  cost.kernels_compiled

let () =
  match Stdlib.Sys.argv with
  | [| _; "sibling" |] ->
      ignore (compile [| 7.; 8. |] : int);
      ignore (compile [| 7.; 9. |] : int);
      Stdlib.print_endline "ready";
      ignore (Stdlib.In_channel.input_line Stdlib.stdin : string option);
      Stdlib.exit 0
  | _ -> Generated.init ~backend_name:"cc"

(* The sources of the batch's parts in the directory, and the libraries kept for its part. *)
let parts () =
  let views =
    Stdlib.Sys.readdir (Stdlib.Filename.dirname (Generated.path "stale"))
    |> Array.to_list
    |> List.filter ~f:(fun file ->
        String.is_prefix file ~prefix:"stale.part" && String.is_suffix file ~suffix:".c")
  in
  (views, Generated.kept_libraries "stale.part0")

let () =
  let step claim ~compiled ~views constants =
    let n = compile constants in
    let found, libraries = parts () in
    p claim
      (n = compiled && List.equal String.equal found views)
      ~detail:(fun () -> Printf.sprintf "compiled %d; %s" n (String.concat ~sep:", " found));
    libraries
  in
  let part = [ "stale.part0.c" ] in
  let _ = step "a compile of the whole batch writes no part" ~compiled:2 ~views:[] [| 1.; 2. |] in
  let libraries =
    step "a partial compile leaves the view of its part" ~compiled:1 ~views:part [| 1.; 3. |]
  in
  let _ = step "a compile that misses every kernel clears it" ~compiled:2 ~views:[] [| 4.; 5. |] in
  let _ = step "another partial compile leaves its own" ~compiled:1 ~views:part [| 4.; 6. |] in
  let left = step "and one that misses none clears it" ~compiled:0 ~views:[] [| 4.; 6. |] in
  p_all "the first part's library stays" libraries ~f:(List.mem left ~equal:String.equal);

  (* Windows clears without asking for siblings. *)
  let leg = Verdict.leg ~aggregation:`Environment ~when_:(not Stdlib.Sys.win32) ~on:"windows" () in
  let sibling =
    lazy
      (* A clearing that raises, last before the process starts. *)
      ((try Utils.remove_build_files ~f:(fun _ -> raise Stdlib.Exit) with Stdlib.Exit -> ());
       let exe = Stdlib.Sys.executable_name in
       let release_r, release_w = Unix.pipe ~cloexec:true () in
       let ready_r, ready_w = Unix.pipe ~cloexec:true () in
       let pid = Unix.create_process exe [| exe; "sibling" |] release_r ready_w Unix.stderr in
       Unix.close release_r;
       Unix.close ready_w;
       (* Bounded: one that waits for this process's lock never answers. *)
       let ready =
         match Unix.select [ ready_r ] [] [] 60. with
         | [], _, _ ->
             Unix.kill pid Stdlib.Sys.sigkill;
             false
         | _ -> Unix.read ready_r (Bytes.create 1) 0 1 = 1
       in
       (pid, release_w, ready))
  in
  in_leg ~leg "a process that starts after a clearing that raised is not held up by it"
    (fun label ->
      let _, _, ready = Lazy.force sibling in
      p label (ready && List.equal String.equal (fst (parts ())) part));
  in_leg ~leg "while it runs, a compile that misses none leaves its part" (fun label ->
      ignore (step label ~compiled:0 ~views:part [| 4.; 6. |] : string list));
  in_leg ~leg "and once it has ended, the next one clears it" (fun label ->
      let pid, release, _ = Lazy.force sibling in
      Unix.close release;
      ignore (Unix.waitpid [] pid : int * Unix.process_status);
      ignore (step label ~compiled:0 ~views:[] [| 4.; 6. |] : string list))
