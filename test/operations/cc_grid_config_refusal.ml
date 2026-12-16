(* gh-ocannl-2626: malformed [cc_grid_private_bytes_cap] and [cc_grid_min_updates] fail one way --
   [Utils.Invalid_config_value] naming the key -- instead of silently falling back to the default
   (for the cap) or raising [Invalid_argument] (for the floor). Non-positive cap values ([0], [-1])
   are also refused, while non-positive floor values disable the launch floor as documented.

   Each probe runs in a fresh child process with ambient [OCANNL_*] stripped from the environment so
   every probe exercises the real startup configuration walk and the real read sites:
   [C_syntax.per_chunk_private_bytes_cap], [C_syntax.grid_min_updates],
   [Context.Cc_backend.codegen_tag], and a real cc [Grid] compile via [Ll_test.link]. *)

open Base
open Stdio
open Verdict.Claims

let run_probe_action f =
  match f () with
  | label ->
      printf "OK:%s\n%!" label;
      Stdlib.exit 0
  | exception (Utils.Invalid_config_value { key; value; expected } as exn) ->
      eprintf "INVALID_CONFIG key=%s value=%S expected=%s printed=%s\n%!" key value expected
        (Exn.to_string exn);
      Stdlib.exit 10
  | exception exn ->
      eprintf "OTHER_EXN %s\n%!" (Exn.to_string exn);
      Stdlib.exit 11

let compile_grid_kernel () =
  let open Ll_test in
  let mk = node_factory ~first_id:26260 ~dims:[| 1 |] () in
  let grid_extent = 2 in
  let n = 256 in
  let tile = mk ~dims:[| n |] "ccgcr_tile" in
  Ir.Tnode.update_memory_mode tile Ir.Tnode.Local (Site "99:test-setup");
  let out = mk ~dims:[| grid_extent; n |] "ccgcr_out" in
  materialize out;
  let g = sym () and x = sym () and y = sym () in
  let rev_y = aff [ (-1, y) ] (n - 1) in
  let llc =
    loop_n ~axis:Ir.Low_level.Grid g grid_extent
      (seq
         (loop_n x n (set tile [| iter x |] (tag g x)))
         (loop_n y n (set out [| iter g; iter y |] (get tile [| rev_y |]))))
  in
  let opt = optimize ~materialized:[ out ] ~name:"ccgcr_grid" llc in
  let ctx, routine = link ~ctx:(Context.cpu ()) ~name:"ccgcr_grid" opt in
  let summary = routine.Context.grid in
  Context.release ctx;
  match summary.Ir.C_syntax.loops with
  | [ { site = Ir.C_syntax.Grid_pool { private_bytes }; _ } ] ->
      Printf.sprintf "pool:%d" private_bytes
  | [
   { site = Ir.C_syntax.Grid_serial (Ir.C_syntax.Grid_private_over_cap { private_bytes; cap }); _ };
  ] ->
      Printf.sprintf "over_cap:%d:%d" private_bytes cap
  | _ -> Printf.sprintf "other:%s" (Ir.C_syntax.grid_summary_string summary)

let run_child mode =
  match mode with
  | "cap-read" ->
      run_probe_action (fun () ->
          Int.to_string (Lazy.force Ir.C_syntax.per_chunk_private_bytes_cap))
  | "cap-lazy" ->
      run_probe_action (fun () ->
          let first = Lazy.force Ir.C_syntax.per_chunk_private_bytes_cap in
          Utils.state_config ~key:"cc_grid_private_bytes_cap" ~data:"8192";
          let second = Lazy.force Ir.C_syntax.per_chunk_private_bytes_cap in
          Printf.sprintf "%d:%d" first second)
  | "floor-read" -> run_probe_action (fun () -> Int.to_string (Ir.C_syntax.grid_min_updates ()))
  | "floor-flip" ->
      run_probe_action (fun () ->
          let before = Ir.C_syntax.grid_min_updates () in
          let during =
            Utils.with_stated_config [ ("cc_grid_min_updates", "42") ] Ir.C_syntax.grid_min_updates
          in
          let after = Ir.C_syntax.grid_min_updates () in
          Printf.sprintf "%d:%d:%d" before during after)
  | "codegen-tag" -> run_probe_action (fun () -> Context.Cc_backend.codegen_tag ())
  | "pool-available" ->
      run_probe_action (fun () -> Bool.to_string (Context.Cc_backend.pool_parallel_grid ()))
  | "compile-grid" -> run_probe_action compile_grid_kernel
  | other ->
      eprintf "unknown probe mode: %s\n%!" other;
      Stdlib.exit 2

(* Strip ambient [OCANNL_*] variables case-insensitively (native Windows resolves env names
   case-insensitively while preserving the exported spelling, e.g. [ocannl_cc_parallel_grid=none]
   under Git Bash), so each child reads only [test/operations/ocannl_config] and the explicit
   settings its probe supplies. *)
let strip_ocannl_env env =
  Array.filter env ~f:(fun binding ->
      match String.lsplit2 binding ~on:'=' with
      | Some (name, _) -> not (String.Caseless.is_prefix name ~prefix:"ocannl_")
      | None -> true)

let clean_env = strip_ocannl_env (Unix.environment ())

let run_probe ?(extra_env = []) mode extra_args =
  let env = Array.append clean_env (Array.of_list extra_env) in
  Fresh_process.run ~env ("--probe" :: mode :: extra_args)

let refused_with ~label ~key ~expected_substrings result =
  let ok =
    Fresh_process.matches ~stream:`Stderr ~exit:10
      ~contains:(("INVALID_CONFIG key=" ^ key) :: ("ocannl_" ^ key) :: expected_substrings)
      result
  in
  if not ok then Fresh_process.report ~label result;
  ok

let succeeded_with ~label ~stdout_substring result =
  let ok = Fresh_process.matches ~stream:`Stdout ~exit:0 ~contains:[ stdout_substring ] result in
  if not ok then Fresh_process.report ~label result;
  ok

let run_parent () =
  (* 1. Single-owner defaults: the registry rows and [C_syntax] constants agree. *)
  p "cc_grid_private_bytes_cap's registered default matches C_syntax.chunk_stack_locals_bytes"
    (match Utils.registered_config_default "cc_grid_private_bytes_cap" with
    | Some (Utils.Integer, s) ->
        Option.equal Int.equal (Int.of_string_opt s) (Some Ir.C_syntax.chunk_stack_locals_bytes)
    | _ -> false);
  p "cc_grid_min_updates's registered default matches C_syntax.default_grid_min_updates"
    (match Utils.registered_config_default "cc_grid_min_updates" with
    | Some (Utils.Integer, s) ->
        Option.equal Int.equal (Int.of_string_opt s) (Some Ir.C_syntax.default_grid_min_updates)
    | _ -> false);
  p "clean_env strips OCANNL_ variables regardless of case while keeping unrelated bindings"
    (let filtered =
       strip_ocannl_env
         [|
           "OCANNL_CC_GRID_MIN_UPDATES=17";
           "ocannl_cc_grid_min_updates=17";
           "Ocannl_Cc_Parallel_Grid=none";
           "UNRELATED_OCANNL_VAR=keep";
           "PATH=/usr/bin";
         |]
       |> Array.to_list
     in
     List.equal String.equal filtered [ "UNRELATED_OCANNL_VAR=keep"; "PATH=/usr/bin" ]);

  (* 2. Direct reader and codegen-tag refusals in fresh child processes. *)
  p_all
    "malformed cc_grid_private_bytes_cap is refused at per_chunk_private_bytes_cap and codegen_tag"
    [
      ("cap-read", [ "--ocannl_cc_grid_private_bytes_cap=abc" ], [ "an integer" ]);
      ( "codegen-tag",
        [ "--ocannl_cc_parallel_grid=openmp"; "--ocannl_cc_grid_private_bytes_cap=abc" ],
        [ "an integer" ] );
    ]
    ~f:(fun (mode, args, expected_substrings) ->
      refused_with ~label:("cap=abc/" ^ mode) ~key:"cc_grid_private_bytes_cap" ~expected_substrings
        (run_probe mode args));
  p_all "non-positive cc_grid_private_bytes_cap (0 and -1) is refused at reader and codegen_tag"
    [
      ("cap-read", "0", []);
      ("cap-read", "-1", []);
      ("codegen-tag", "0", [ "--ocannl_cc_parallel_grid=openmp" ]);
      ("codegen-tag", "-1", [ "--ocannl_cc_parallel_grid=openmp" ]);
    ]
    ~f:(fun (mode, value, extra) ->
      refused_with
        ~label:(Printf.sprintf "cap=%s/%s" value mode)
        ~key:"cc_grid_private_bytes_cap" ~expected_substrings:[ "a positive integer" ]
        (run_probe mode (extra @ [ "--ocannl_cc_grid_private_bytes_cap=" ^ value ])));
  p_all "malformed cc_grid_min_updates is refused at grid_min_updates and codegen_tag"
    [
      ("floor-read", [ "--ocannl_cc_grid_min_updates=abc" ]);
      ("codegen-tag", [ "--ocannl_cc_parallel_grid=openmp"; "--ocannl_cc_grid_min_updates=abc" ]);
    ]
    ~f:(fun (mode, args) ->
      refused_with ~label:("floor=abc/" ^ mode) ~key:"cc_grid_min_updates"
        ~expected_substrings:[ "an integer" ] (run_probe mode args));

  (* 3. Valid spellings and read-timing semantics (process-wide lazy vs per-compile). *)
  p "cc_grid_private_bytes_cap accepts a stripped positive integer and stays a process-wide lazy"
    (succeeded_with ~label:"cap-lazy" ~stdout_substring:"OK:4096:4096"
       (run_probe ~extra_env:[ "OCANNL_CC_GRID_PRIVATE_BYTES_CAP= 4096 " ] "cap-lazy" []));
  p_all "cc_grid_min_updates accepts stripped integers and clamps 0 or negative to 0"
    [ (" 4096 ", "OK:4096"); ("0", "OK:0"); ("-5", "OK:0") ]
    ~f:(fun (value, expected_out) ->
      succeeded_with ~label:("floor=" ^ value) ~stdout_substring:expected_out
        (run_probe "floor-read" [ "--ocannl_cc_grid_min_updates=" ^ value ]));
  p "cc_grid_min_updates is read per call and flips under Utils.with_stated_config"
    (succeeded_with ~label:"floor-flip" ~stdout_substring:"OK:16384:42:16384"
       (run_probe "floor-flip" []));

  (* 4. End-to-end cc Grid compiles in fresh child processes. Probe pool availability in the same
     stripped environment the compile probes use so ambient [OCANNL_*] cannot make the gate disagree
     with the children. *)
  let pool_available =
    let ((status, out, _) as result) = run_probe "pool-available" [] in
    match (status, String.strip out) with
    | Unix.WEXITED 0, "OK:true" -> Some true
    | Unix.WEXITED 0, "OK:false" -> Some false
    | _ ->
        Fresh_process.report ~label:"pool-available" result;
        None
  in
  p "the clean-environment pool-availability probe exits 0 with a boolean"
    (Option.is_some pool_available);
  Option.iter pool_available ~f:(fun has_pool ->
      let leg =
        Verdict.leg ~aggregation:`Environment ~when_:has_pool
          ~on:"a host with no parallel-Grid runtime" ()
      in
      in_leg ~leg
        "OCANNL_CC_GRID_PRIVATE_BYTES_CAP=abc refuses a cc Grid compile with Invalid_config_value"
        (fun label ->
          p label
            (refused_with ~label:"compile/env-cap=abc" ~key:"cc_grid_private_bytes_cap"
               ~expected_substrings:[ "an integer" ]
               (run_probe
                  ~extra_env:[ "OCANNL_CC_GRID_PRIVATE_BYTES_CAP=abc" ]
                  "compile-grid"
                  [ "--ocannl_cc_grid_min_updates=0" ])));
      in_leg ~leg
        "non-positive cc_grid_private_bytes_cap (0 and -64) refuses a cc Grid compile with \
         Invalid_config_value" (fun label ->
          p_all label [ "0"; "-64" ] ~f:(fun value ->
              refused_with ~label:("compile/cap=" ^ value) ~key:"cc_grid_private_bytes_cap"
                ~expected_substrings:[ "a positive integer" ]
                (run_probe "compile-grid"
                   [
                     "--ocannl_cc_grid_private_bytes_cap=" ^ value; "--ocannl_cc_grid_min_updates=0";
                   ])));
      in_leg ~leg
        "OCANNL_CC_GRID_MIN_UPDATES=abc refuses a cc Grid compile with Invalid_config_value"
        (fun label ->
          p label
            (refused_with ~label:"compile/env-floor=abc" ~key:"cc_grid_min_updates"
               ~expected_substrings:[ "an integer" ]
               (run_probe ~extra_env:[ "OCANNL_CC_GRID_MIN_UPDATES=abc" ] "compile-grid" [])));
      in_leg ~leg
        "a valid cap and floor=0 or -1 compiles the Grid kernel onto the pool (1024 privatized \
         bytes)" (fun label ->
          p_all label [ "0"; "-1" ] ~f:(fun floor ->
              succeeded_with ~label:("compile/pool/floor=" ^ floor) ~stdout_substring:"OK:pool:1024"
                (run_probe "compile-grid"
                   [
                     "--ocannl_cc_grid_private_bytes_cap=4096";
                     "--ocannl_cc_grid_min_updates=" ^ floor;
                   ])));
      in_leg ~leg
        "a valid cap below the 1024-byte tile declines the Grid kernel with Grid_private_over_cap"
        (fun label ->
          p label
            (succeeded_with ~label:"compile/over-cap" ~stdout_substring:"OK:over_cap:1024:64"
               (run_probe "compile-grid"
                  [ "--ocannl_cc_grid_private_bytes_cap=64"; "--ocannl_cc_grid_min_updates=0" ]))))

let () =
  let argv = Stdlib.Sys.argv in
  let probe_mode = ref None in
  for i = 1 to Array.length argv - 2 do
    if String.equal argv.(i) "--probe" then probe_mode := Some argv.(i + 1)
  done;
  match !probe_mode with Some mode -> run_child mode | None -> run_parent ()
