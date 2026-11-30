(* gh-ocannl-2519: runners that do not implement [BENCH_PRECISION] ([bench_conv], [bench_conv_diag])
   must fail closed on unsupported precision and loss-scaling env vars instead of silently running
   in f32, while still accepting f32 and cleared defaults (including [orchestrate.py]'s [cell_env]
   shape). Also pins [Bench_harness.precision_leg]'s supported precision spellings. *)

open Base
open Verdict.Claims
module H = Bench_harness
module U = Yojson.Safe.Util

let getenv_of alist name = List.Assoc.find alist ~equal:String.equal name

let has_all_substrings text substrings =
  List.for_all substrings ~f:(fun substring -> String.is_substring text ~substring)

let raises_with_substrings ~substrings f =
  match f () with
  | () -> false
  | exception Failure msg -> has_all_substrings msg substrings
  | exception _ -> false

let alternative_substrings = [ "--ocannl_default_prec"; "bench_mlp"; "bench_gpt" ]

(* Minimal synthetic two-conv safetensors fixture matching gen_fixtures.py's [build_conv] layout:
   img=4, k=1, s1=s2=1, valid convs -> c1_out=4, p1=2, c2_out=2, fm=1. *)
let write_tiny_conv_fixture () =
  let path = Stdlib.Filename.temp_file "bench_precision_refusal" ".safetensors" in
  let meta =
    [
      ("name", "tiny_conv");
      ("model", "conv");
      ("batch_size", "1");
      ("lr", "0.01");
      ("parity_steps", "1");
      ("warmup_steps", "0");
      ("timed_steps", "1");
      ("image_size", "4");
      ("classes", "2");
      ("channels1", "1");
      ("channels2", "1");
      ("kernel_size", "1");
      ("fc1", "2");
      ("fc2", "2");
      ("in_channels", "1");
      ("use_padding", "false");
      ("stride1", "1");
      ("stride2", "1");
    ]
  in
  let tensors =
    [
      ("conv1_kernel", [ 1; 1; 1; 1 ]);
      ("conv1_bias", [ 1 ]);
      ("conv2_kernel", [ 1; 1; 1; 1 ]);
      ("conv2_bias", [ 1 ]);
      ("fc1_w", [ 2; 1; 1; 1 ]);
      ("fc1_b", [ 2 ]);
      ("fc2_w", [ 2; 2 ]);
      ("fc2_b", [ 2 ]);
      ("w_logits", [ 2; 2 ]);
      ("b_logits", [ 2 ]);
      ("x", [ 1; 4; 4; 1 ]);
      ("y", [ 1; 2 ]);
    ]
  in
  let size = ref 0 in
  let entries =
    List.map tensors ~f:(fun (name, shape) ->
        let start = !size in
        size := start + (4 * List.fold shape ~init:1 ~f:( * ));
        ( name,
          `Assoc
            [
              ("dtype", `String "F32");
              ("shape", `List (List.map shape ~f:(fun d -> `Int d)));
              ("data_offsets", `List [ `Int start; `Int !size ]);
            ] ))
  in
  let meta_json = `Assoc (List.map meta ~f:(fun (k, v) -> (k, `String v))) in
  let header = Yojson.Safe.to_string (`Assoc (("__metadata__", meta_json) :: entries)) in
  let header = header ^ String.make ((8 - ((8 + String.length header) % 8)) % 8) ' ' in
  let len = Bytes.create 8 in
  Stdlib.Bytes.set_int64_le len 0 (Int64.of_int (String.length header));
  Stdio.Out_channel.with_file path ~binary:true ~f:(fun oc ->
      Stdio.Out_channel.output_bytes oc len;
      Stdio.Out_channel.output_string oc header;
      Stdio.Out_channel.output_string oc (String.make !size '\000'));
  path

let capture_file suffix = Stdlib.Filename.temp_file "bench_precision_refusal" suffix

let read_and_remove path =
  let text = Stdio.In_channel.read_all path in
  (try Unix.unlink path with Unix.Unix_error _ -> ());
  text

let managed_env_vars =
  [
    "BENCH_PRECISION";
    "BENCH_STATIC_SCALE";
    "BENCH_GATE_INTERVAL";
    "BENCH_LOSS_SCALE";
    "BENCH_FIXTURE";
    "BENCH_TUNE";
    "BENCH_MATERIALIZE";
    "BENCH_DEBUG";
    "BENCH_DOMINANT_KERNEL";
    "BENCH_CENSUS_ONLY";
    "OCANNL_BACKEND";
    "OCANNL_DEFAULT_PREC";
  ]

let run_child ~exe ~extra_env ~args =
  let out_path = capture_file ".out" and err_path = capture_file ".err" in
  let open_capture path = Unix.openfile path [ Unix.O_WRONLY; Unix.O_TRUNC ] 0o600 in
  let out = open_capture out_path and err = open_capture err_path in
  let env =
    Array.append
      (Array.filter (Unix.environment ()) ~f:(fun binding ->
           not
             (List.exists managed_env_vars ~f:(fun var ->
                  String.Caseless.is_prefix binding ~prefix:(var ^ "=")))))
      (Array.of_list (List.map extra_env ~f:(fun (k, v) -> k ^ "=" ^ v)))
  in
  let pid = Unix.create_process_env exe (Array.of_list (exe :: args)) env Unix.stdin out err in
  let _, status = Unix.waitpid [] pid in
  Unix.close out;
  Unix.close err;
  let stdout_text = read_and_remove out_path and stderr_text = read_and_remove err_path in
  (status, stdout_text, stderr_text)

let is_nonzero_exit = function Unix.WEXITED n -> n <> 0 | _ -> false
let is_zero_exit = function Unix.WEXITED 0 -> true | _ -> false

let () =
  let bench_conv_exe = Stdlib.Sys.argv.(1) and bench_conv_diag_exe = Stdlib.Sys.argv.(2) in
  (* 1. Unit checks on Bench_harness.require_f32_precision *)
  let accepted_envs =
    [
      [];
      [ ("BENCH_PRECISION", "") ];
      [ ("BENCH_PRECISION", "0") ];
      [ ("BENCH_PRECISION", "f32") ];
      [
        ("BENCH_PRECISION", "f32");
        ("BENCH_STATIC_SCALE", "0");
        ("BENCH_GATE_INTERVAL", "0");
        ("BENCH_LOSS_SCALE", "");
      ];
    ]
  in
  p_all
    "Bench_harness.require_f32_precision accepts unset, empty, 0, and f32 spellings (including \
     cleared loss-scaling env vars)"
    accepted_envs ~f:(fun env ->
      match H.require_f32_precision ~getenv:(getenv_of env) ~runner:"bench_conv" () with
      | () -> true
      | exception _ -> false);
  let refused_cases =
    [
      ([ ("BENCH_PRECISION", "bf16") ], "BENCH_PRECISION=bf16");
      ([ ("BENCH_PRECISION", "f16") ], "BENCH_PRECISION=f16");
      ([ ("BENCH_PRECISION", "fp8") ], "BENCH_PRECISION=fp8");
      ([ ("BENCH_PRECISION", "f64") ], "BENCH_PRECISION=f64");
      ([ ("BENCH_PRECISION", "BF16") ], "BENCH_PRECISION=BF16");
      ([ ("BENCH_STATIC_SCALE", "1") ], "BENCH_STATIC_SCALE=1");
      ([ ("BENCH_PRECISION", "f32"); ("BENCH_STATIC_SCALE", "1") ], "BENCH_STATIC_SCALE=1");
      ([ ("BENCH_STATIC_SCALE", "true") ], "BENCH_STATIC_SCALE=true");
      ([ ("BENCH_GATE_INTERVAL", "16") ], "BENCH_GATE_INTERVAL=16");
      ([ ("BENCH_LOSS_SCALE", "65536") ], "BENCH_LOSS_SCALE=65536");
    ]
  in
  p_all
    "Bench_harness.require_f32_precision refuses non-f32 BENCH_PRECISION and active loss-scaling \
     env vars, naming the offending setting and alternatives"
    refused_cases ~f:(fun (env, binding) ->
      raises_with_substrings ~substrings:("bench_conv:" :: binding :: alternative_substrings)
        (fun () -> H.require_f32_precision ~getenv:(getenv_of env) ~runner:"bench_conv" ()));

  (* 2. Unit checks on Bench_harness.precision_leg for supported precisions *)
  let supported_legs =
    [
      ([], true, "f32", "f32", None, false, None);
      ([ ("BENCH_PRECISION", "") ], true, "f32", "f32", None, false, None);
      ([ ("BENCH_PRECISION", "0") ], true, "f32", "f32", None, false, None);
      ([ ("BENCH_PRECISION", "f32") ], true, "f32", "f32", None, false, None);
      ([ ("BENCH_PRECISION", "bf16") ], true, "bf16", "bf16", Some Ir.Ops.bfloat16, false, None);
      ([ ("BENCH_PRECISION", "f16") ], true, "f16", "f16", Some Ir.Ops.half, false, None);
      ( [ ("BENCH_PRECISION", "f16"); ("BENCH_STATIC_SCALE", "1") ],
        true,
        "f16-static",
        "f16",
        Some Ir.Ops.half,
        true,
        None );
      ( [ ("BENCH_PRECISION", "f16"); ("BENCH_GATE_INTERVAL", "16") ],
        true,
        "f16-gated16",
        "f16",
        Some Ir.Ops.half,
        false,
        Some 16 );
    ]
  in
  p_all "Bench_harness.precision_leg resolves every supported precision and f16 gate leg"
    supported_legs ~f:(fun (env, training, exp_label, exp_base, exp_prec, exp_static, exp_gate) ->
      let leg = H.precision_leg ~getenv:(getenv_of env) ~runner:"bench_mlp" ~training () in
      String.equal leg.label exp_label && String.equal leg.base exp_base
      && Option.equal Ir.Ops.equal_prec leg.prec exp_prec
      && Bool.equal leg.static_scale exp_static
      && Option.equal Int.equal leg.gate_interval exp_gate);
  let invalid_legs =
    [
      ([ ("BENCH_PRECISION", "fp8") ], true, "unknown BENCH_PRECISION: fp8");
      ( [ ("BENCH_PRECISION", "bf16"); ("BENCH_STATIC_SCALE", "1") ],
        true,
        "require BENCH_PRECISION=f16" );
      ( [ ("BENCH_PRECISION", "f16"); ("BENCH_STATIC_SCALE", "1") ],
        false,
        "forward-only (metadata mode=infer)" );
    ]
  in
  p_all "Bench_harness.precision_leg rejects unknown precisions and inapplicable gate legs"
    invalid_legs ~f:(fun (env, training, expected_msg) ->
      raises_with_substrings ~substrings:[ "bench_mlp:"; expected_msg ] (fun () ->
          ignore
            (H.precision_leg ~getenv:(getenv_of env) ~runner:"bench_mlp" ~training ()
              : H.precision_leg)));

  (* 3. End-to-end executable checks on bench_conv.exe and bench_conv_diag.exe *)
  let fixture = write_tiny_conv_fixture () in
  Exn.protect
    ~finally:(fun () -> try Unix.unlink fixture with Unix.Unix_error _ -> ())
    ~f:(fun () ->
      let base_args =
        [ "--ocannl_backend=cc"; "--ocannl_default_prec=single"; "--ocannl_no_config_file=true" ]
      in
      let conv_refusals =
        [
          ([ ("BENCH_PRECISION", "bf16") ], "BENCH_PRECISION=bf16");
          ([ ("BENCH_PRECISION", "f16") ], "BENCH_PRECISION=f16");
          ([ ("BENCH_PRECISION", "fp8") ], "BENCH_PRECISION=fp8");
          ([ ("BENCH_STATIC_SCALE", "1") ], "BENCH_STATIC_SCALE=1");
          ([ ("BENCH_GATE_INTERVAL", "16") ], "BENCH_GATE_INTERVAL=16");
          ([ ("BENCH_LOSS_SCALE", "1024") ], "BENCH_LOSS_SCALE=1024");
        ]
      in
      p_all
        "bench_conv.exe fails closed on unsupported BENCH_PRECISION and loss-scaling env vars \
         without emitting a result line"
        conv_refusals ~f:(fun (env, binding) ->
          let status, stdout_text, stderr_text =
            run_child ~exe:bench_conv_exe
              ~extra_env:(("BENCH_FIXTURE", fixture) :: ("BENCH_DOMINANT_KERNEL", "0") :: env)
              ~args:base_args
          in
          Stdio.eprintf "bench_conv refusal (%s): stderr=%s\n%!" binding (String.strip stderr_text);
          is_nonzero_exit status
          && String.is_empty (String.strip stdout_text)
          && has_all_substrings stderr_text ("bench_conv:" :: binding :: alternative_substrings));

      let diag_refusals =
        [
          ([ ("BENCH_PRECISION", "bf16") ], "BENCH_PRECISION=bf16");
          ([ ("BENCH_PRECISION", "f16") ], "BENCH_PRECISION=f16");
          ([ ("BENCH_STATIC_SCALE", "1") ], "BENCH_STATIC_SCALE=1");
        ]
      in
      p_all
        "bench_conv_diag.exe fails closed on unsupported BENCH_PRECISION and loss-scaling env vars \
         and names the alternatives"
        diag_refusals ~f:(fun (env, binding) ->
          let status, stdout_text, stderr_text =
            run_child ~exe:bench_conv_diag_exe
              ~extra_env:(("BENCH_FIXTURE", fixture) :: env)
              ~args:base_args
          in
          Stdio.eprintf "bench_conv_diag refusal (%s): stderr=%s\n%!" binding
            (String.strip stderr_text);
          is_nonzero_exit status
          && String.is_empty (String.strip stdout_text)
          && has_all_substrings stderr_text ("bench_conv_diag:" :: binding :: alternative_substrings));

      let ok_status, ok_out, ok_err =
        run_child ~exe:bench_conv_exe
          ~extra_env:
            [
              ("BENCH_FIXTURE", fixture);
              ("BENCH_PRECISION", "f32");
              ("BENCH_STATIC_SCALE", "0");
              ("BENCH_GATE_INTERVAL", "0");
              ("BENCH_LOSS_SCALE", "");
              ("BENCH_DOMINANT_KERNEL", "0");
            ]
          ~args:base_args
      in
      Stdio.eprintf "bench_conv f32 stdout (not part of the golden): %s\n%!" (String.strip ok_out);
      Stdio.eprintf "bench_conv f32 stderr: %s\n%!" (String.strip ok_err);
      let ok_json = try Some (Yojson.Safe.from_string (String.strip ok_out)) with _ -> None in
      let str_field j k = match U.member k j with `String s -> Some s | _ -> None in
      p
        "bench_conv.exe succeeds on BENCH_PRECISION=f32 with cleared loss-scaling env vars and \
         emits precision=f32, storage_precision=f32"
        (is_zero_exit ok_status
        && Option.value_map ok_json ~default:false ~f:(fun j ->
            Option.equal String.equal (str_field j "precision") (Some "f32")
            && Option.equal String.equal (str_field j "storage_precision") (Some "f32")));

      let cleared_debug_envs = [ []; [ ("BENCH_PRECISION", "") ]; [ ("BENCH_PRECISION", "0") ] ] in
      p_all "bench_conv.exe accepts unset, empty, and 0 BENCH_PRECISION" cleared_debug_envs
        ~f:(fun env ->
          let status, _, _ =
            run_child ~exe:bench_conv_exe
              ~extra_env:(("BENCH_FIXTURE", fixture) :: ("BENCH_DEBUG", "1") :: env)
              ~args:base_args
          in
          is_zero_exit status);

      let diag_ok_status, _, _ =
        run_child ~exe:bench_conv_diag_exe
          ~extra_env:
            [ ("BENCH_FIXTURE", fixture); ("BENCH_PRECISION", "f32"); ("BENCH_CENSUS_ONLY", "1") ]
          ~args:base_args
      in
      p "bench_conv_diag.exe succeeds on BENCH_PRECISION=f32" (is_zero_exit diag_ok_status))
