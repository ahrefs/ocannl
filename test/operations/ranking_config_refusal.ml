(* gh-ocannl-2832: every ranking-score override registers itself at module initialization, so a
   fresh process that has read no override yet refuses any malformed registered key with exit 64 and
   the key's name before opening a device. Also pins that the four reporting-only [model_peak_mma_*]
   overrides stay outside the refusal registry (they degrade to [Mma_peak_unavailable]) and that
   existing refusal messages are unchanged. *)

open Base
open Verdict.Claims

let probe_direct_flag = "--ranking-config-refusal-direct"

let mma_keys =
  List.filter (Set.to_list Utils.known_config_keys) ~f:(String.is_prefix ~prefix:"model_peak_mma_")

(* An intentionally invalid backend ensures every calibration-tool probe fails with exit 2 if a tool
   ever selects a backend before calling [Autotune.ranking_config_refusal], enforcing this test's
   backend-free contract. *)
let invalid_backend_flag = "--ocannl_backend=ranking_config_refusal_no_such_backend"

let clean_child_env ~strip_keys =
  let prefixes = List.map strip_keys ~f:(fun key -> Utils.env_var_name key ^ "=") in
  Array.filter (Unix.environment ()) ~f:(fun binding ->
      not (List.exists prefixes ~f:(fun prefix -> String.Caseless.is_prefix binding ~prefix)))

let () =
  if Array.length Stdlib.Sys.argv >= 2 && String.equal Stdlib.Sys.argv.(1) probe_direct_flag then
    match Autotune.ranking_config_refusal () with
    | None ->
        Stdio.print_endline "none";
        Stdlib.exit 0
    | Some msg ->
        Stdio.eprintf "%s\n%!" msg;
        Stdlib.exit 64

let () =
  if Array.length Stdlib.Sys.argv < 4 then (
    Stdio.eprintf
      "usage: %s <calibrate_issue_rate.exe> <calibrate_cache_capacity.exe> <calibrate_bandwidth.exe>\n\
       %!"
      Stdlib.Sys.argv.(0);
    Stdlib.exit 2);
  let issue_exe = Stdlib.Sys.argv.(1)
  and capacity_exe = Stdlib.Sys.argv.(2)
  and bandwidth_exe = Stdlib.Sys.argv.(3) in
  let keys = Autotune.ranking_override_keys () in
  let env = clean_child_env ~strip_keys:(keys @ mma_keys) in
  Stdio.eprintf "Registered ranking overrides (not part of the golden): %d (%s)\n%!"
    (List.length keys) (String.concat ~sep:", " keys);

  (* 1. Every registered override refuses a malformed value with exit 64 and its key name in a fresh
     process before any device is opened. Floor of 15 guards against the registry shrinking without
     turning into a tally every new override must promote (18 on gh-ocannl-2832).
     [invalid_backend_flag] makes any tool that opens a device first fail with exit 2. *)
  p_all ~min:15
    "every registered ranking override refuses a malformed value with exit 64 and its key name in \
     a fresh process"
    keys ~f:(fun key ->
      let child =
        Fresh_process.run ~exe:issue_exe ~env
          [ invalid_backend_flag; "--no-launch"; "--ocannl_" ^ key ^ "=not_a_number" ]
      in
      let ok =
        Fresh_process.matches ~stream:`Stderr ~exit:64
          ~contains:[ "Autotune: ocannl_" ^ key ^ " should be "; "not_a_number" ]
          child
      in
      if not ok then Fresh_process.report ~label:("calibrate_issue_rate " ^ key) child;
      ok);

  (* 2. All three calibration tools refuse malformed envelope and count/rate overrides with exit 64
     before opening a device or creating any output file. *)
  let boundary_keys =
    match (List.hd keys, List.last keys) with Some first, Some last -> [ first; last ] | _ -> []
  in
  let cal_path = Stdlib.Filename.temp_file "ranking_config_refusal" ".tsv" in
  Stdlib.Sys.remove cal_path;
  Exn.protect
    ~finally:(fun () -> if Stdlib.Sys.file_exists cal_path then Stdlib.Sys.remove cal_path)
    ~f:(fun () ->
      let tools =
        [
          ("calibrate_issue_rate", issue_exe, [ invalid_backend_flag; "--no-launch" ]);
          ( "calibrate_cache_capacity",
            capacity_exe,
            [ invalid_backend_flag; "--m=4"; "--n=4"; "--ks=4"; "--repeats=1" ] );
          ( "calibrate_bandwidth",
            bandwidth_exe,
            [
              invalid_backend_flag;
              "--elems=4";
              "--repeats=1";
              "--ocannl_autotune_calibration_file=" ^ cal_path;
            ] );
        ]
      in
      let tool_cases =
        List.concat_map tools ~f:(fun (name, exe, extra) ->
            List.map boundary_keys ~f:(fun key -> (name, exe, extra, key)))
      in
      p_all ~min:6
        "all three calibration tools refuse malformed ranking overrides with exit 64 naming the key"
        tool_cases ~f:(fun (name, exe, extra, key) ->
          let child =
            Fresh_process.run ~exe ~env (extra @ [ "--ocannl_" ^ key ^ "=not_a_number" ])
          in
          let ok =
            Fresh_process.matches ~stream:`Stderr ~exit:64
              ~contains:[ "Autotune: ocannl_" ^ key ^ " should be "; "not_a_number" ]
              child
          in
          if not ok then Fresh_process.report ~label:(name ^ " " ^ key) child;
          ok));

  (* 3. Direct fresh-process probe: clean config returns None, and the four reporting-only
     model_peak_mma_* overrides stay outside the registry (malformed values do not refuse). *)
  let clean_child = Fresh_process.run ~env [ probe_direct_flag ] in
  let clean_ok = Fresh_process.matches ~stream:`Stdout ~exit:0 ~contains:[ "none" ] clean_child in
  if not clean_ok then Fresh_process.report ~label:"direct clean probe" clean_child;
  p "ranking_config_refusal returns None in a fresh process with clean ranking settings" clean_ok;

  p_all ~min:4
    "malformed reporting-only model_peak_mma_* overrides do not trigger ranking_config_refusal"
    mma_keys ~f:(fun key ->
      let child =
        Fresh_process.run ~env [ probe_direct_flag; "--ocannl_" ^ key ^ "=not_a_number" ]
      in
      let ok = Fresh_process.matches ~stream:`Stdout ~exit:0 ~contains:[ "none" ] child in
      if not ok then Fresh_process.report ~label:("direct mma probe " ^ key) child;
      ok);

  (* 4. Existing refusal messages for each parser family (Invalid_config_value envelope, cache
     capacity, rate, count) are preserved verbatim. *)
  let expected_messages =
    [
      ( "model_peak_flops",
        "Autotune: ocannl_model_peak_flops should be a number, or nothing to leave it unset; \
         found: bad" );
      ( "model_cache_capacity",
        "Autotune: ocannl_model_cache_capacity should be a non-negative byte count, or none; \
         found: bad" );
      ( "model_issue_rate",
        "Autotune: ocannl_model_issue_rate should be a positive rate in operations/s, or none; \
         found: bad" );
      ( "model_multiprocessors",
        "Autotune: ocannl_model_multiprocessors should be a positive multiprocessor count, or \
         none; found: bad" );
    ]
  in
  p_all ~min:4
    "refusal messages are preserved verbatim across envelope, capacity, rate and count overrides"
    expected_messages ~f:(fun (key, expected) ->
      let ((_, _, stderr) as child) =
        Fresh_process.run ~env [ probe_direct_flag; "--ocannl_" ^ key ^ "=bad" ]
      in
      let ok =
        Fresh_process.matches ~exit:64 ~contains:[] child
        && List.exists (String.split_lines stderr) ~f:(String.equal expected)
      in
      if not ok then Fresh_process.report ~label:("message probe " ^ key) child;
      ok);

  (* 5. When multiple overrides are malformed, the earlier-registered override wins regardless of
     command-line order. *)
  let order_ok =
    match (List.hd keys, List.last keys) with
    | Some first, Some last when not (String.equal first last) ->
        let ((_, _, stderr) as child) =
          Fresh_process.run ~env
            [ probe_direct_flag; "--ocannl_" ^ last ^ "=bad"; "--ocannl_" ^ first ^ "=bad" ]
        in
        let ok =
          Fresh_process.matches ~stream:`Stderr ~exit:64
            ~contains:[ "Autotune: ocannl_" ^ first ^ " should be " ]
            child
          && not (String.is_substring stderr ~substring:last)
        in
        if not ok then Fresh_process.report ~label:"registration order precedence" child;
        ok
    | _ -> false
  in
  p "when two overrides are malformed, ranking_config_refusal reports the earlier-registered key"
    order_ok
