(* gh-ocannl-2624: the tuner's catch-all handlers each name the exception they expect.

   Pins: - An [autotune_calibration_file] the run cannot write is reported on stderr once,
   unconditionally (not under [autotune_log]), while the search carries on and offers it a row per
   timed candidate. - An interrupt raised while [Autotune.split_reduce_sites] sizes a site's written
   node propagates instead of reading as "no site". - A malformed [model_peak_flops] still makes
   [Autotune.mma_peak_leg] answer [Mma_peak_unavailable] naming the key, rather than raising past a
   benchmark report: the narrowed handler keeps the one exception its contract owns. *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
open Verdict.Claims
module BI = Ir.Backend_intf

let mma_probe_arg = "--autotune-handler-narrowing-mma-probe"

(* Child process: [model_peak_flops] is held by a process-lifetime lazy, so the malformed value is
   stated on this child's command line, away from the parent's search, which reads the same lazy. *)
let () =
  if Array.exists Stdlib.Sys.argv ~f:(String.equal mma_probe_arg) then (
    let limits =
      {
        BI.no_hardware_limits with
        mma = Some Ir.Metal_mma.capability;
        reporting = BI.seal_reporting { BI.no_reporting_limits with mma_uses_scalar_peak = true };
      }
    in
    (match Autotune.mma_peak_leg ~limits ~accum_prec:Ir.Ops.half BI.Mma_f16 with
    | Autotune.Mma_peak_unavailable reason -> Stdio.printf "unavailable: %s\n" reason
    | Autotune.Mma_peak_found _ -> Stdio.printf "found\n");
    Stdlib.exit 0)

let () =
  let status, stdout, _stderr =
    (* The per-format override is consulted first: unset it, so an ambient one cannot answer. *)
    Fresh_process.run
      [ mma_probe_arg; "--ocannl_model_peak_mma_f16="; "--ocannl_model_peak_flops=fast" ]
  in
  p "mma leg: a malformed model_peak_flops is reported as unavailable, naming the key"
    ((match status with Unix.WEXITED 0 -> true | _ -> false)
    && String.is_prefix stdout ~prefix:"unavailable: "
    && String.is_substring stdout ~substring:"ocannl_model_peak_flops=\"fast\"")

(* --- an unwritable calibration file --- *)

let rows_dim = 8
let cols_dim = 16

let () =
  let file = Utils.registered_text ~arg_name:"autotune_calibration_file" in
  let dir = Stdlib.Filename.dirname file in
  p "calibration: the configured file lies in a directory that does not exist"
    ((not (String.is_empty file)) && not (Stdlib.Sys.file_exists dir));
  let av =
    Array.init (rows_dim * cols_dim)
      ~f:(Ll_test.cycle_flat ~dims:[| rows_dim; cols_dim |] ~modulus:11 ~offset:(-2.5) ~stride:0.5)
  in
  let a = TDSL.ndarray av ~label:[ "narrowing_a" ] ~output_dims:[ rows_dim; cols_dim ] () in
  let%op y = a ++ "ij => i" in
  let comp = Train.forward y in
  let ctx = Context.cpu () in
  let report = ref None in
  (* [~log:false]: the report must hold with the tuner's log off, as it was when the rows were lost
     silently, whatever the ambient [autotune_log]. *)
  let (_ctx, _routine), lines =
    Stderr_capture.lines (fun () ->
        Autotune.with_uncontended_test_windows (fun () ->
            Autotune.Seam.with_value Autotune.on_candidate_measured
              (fun ~label:_ ~digest:_ _ -> 2.5)
              (fun () ->
                Autotune.tune ~name:"narrowing" ~log:false ~beam_width:1 ~rounds:0 ~repeats:1
                  ~cache_dir:""
                  ~report:(fun r -> report := Some r)
                  ctx comp Ir.Indexing.Empty)))
  in
  let report = Option.value_exn ~here:[%here] !report in
  p "calibration: the search timed at least two candidates, so the file was offered two rows"
    (report.Autotune.candidates_timed >= 2);
  let reports =
    List.filter lines ~f:(fun line ->
        String.is_substring line ~substring:"cannot append to autotune_calibration_file"
        && String.is_substring line ~substring:file)
  in
  p "calibration: the unwritable file is reported on stderr exactly once" (List.length reports = 1);
  p "calibration: no row reached the file" (not (Stdlib.Sys.file_exists file))

(* --- an interrupt while sizing a split-reduce site --- *)

let () =
  let open Ll_test in
  let node = node_factory ~first_id:262400 ~dims:[| 8; 8 |] () in
  let d = node "narrowing_d" and a = node ~dims:[| 8; 128 |] "narrowing_a" in
  let b = node ~dims:[| 128; 8 |] "narrowing_b" in
  let i = sym () and j = sym () and k = sym () in
  let nest out =
    let di = [| iter i; iter j |] in
    loop_n i 8
      (loop_n j 8
         (loop_n k 128
            (set out di
               (add (get out di) (mul (get a [| iter i; iter k |]) (get b [| iter k; iter j |]))))))
  in
  let base = optimize ~requests:(Ll_test.stored d) ~name:"narrowing_split_reduce" (nest d) in
  p "split-reduce: the reduction over k is a site"
    (not (List.is_empty (Autotune.split_reduce_sites base)));
  (* A node whose dims raise when forced stands in for a Ctrl-C delivered while they are read: the
     program is the same rmw reduction, writing this node instead. *)
  let interrupted =
    Ir.Tnode.Create.node (Ir.Tnode.Specified Ir.Ops.single) ~id:262499
      ~label:(Ir.Tnode.Label.of_string "narrowing_interrupted")
      ~unpadded_dims:(lazy (raise Stdlib.Sys.Break))
      ~padding:(lazy None)
      ()
  in
  p "split-reduce: an interrupt while sizing the written node propagates"
    (match Autotune.split_reduce_sites { base with Ir.Low_level.llc = nest interrupted } with
    | _ -> false
    | exception Stdlib.Sys.Break -> true)
