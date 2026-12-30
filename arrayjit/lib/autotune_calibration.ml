open Base
open Autotune_spec
open Autotune_timing
open Autotune_ranking
module CM = Ir.Cost_model
module LL = Ir.Low_level

(* Calibration output (gh-ocannl-491 task 4) and the bound-agreement invariant (gh-ocannl-514 phase
   0): the model score next to the measured time — every tuning run is free calibration data for the
   envelope constants, and every timed candidate is a test of the roofline bound's soundness.
   Human-readable stderr lines under config [autotune_log]; durable tab-separated rows (schema owned
   by {!CM.Calibration}) appended under config [autotune_calibration_file].

   The analysis runs on the candidate's actual compiled segments ([compiled.all_opts]), so a row
   prices exactly the code that was timed. For an exact-count candidate, a roofline LOWER bound
   exceeding a measured time can only mean the envelope constants understate this machine's
   achievable peaks — a search fathoming on that bound would prune true winners — so the violation
   warns unconditionally, not gated by [autotune_log]: per the gh-ocannl-498 lesson, an invariant
   between a scorer and reality is checked continuously against every sample, never spot-checked.
   Approximate counts ([CM.approximate]: guards-taken / union upper bounds) make an exceedance
   ambiguous — mostly-failing guards over-count without implicating the envelope — so those log as
   diagnostics and their rows are flagged for the fitter to exclude. Refitting the constants from
   the accumulated rows ([CM.Calibration.fit], [tools/fit_envelope.exe]) restores soundness. The
   analysis therefore also runs whenever envelope constants are present, even with logging and the
   calibration file off — one [CM.analyze] per compiled segment, trivial next to the compile and
   timing runs the candidate already paid for. *)
let calibration_file = lazy (Utils.registered_text ~arg_name:"autotune_calibration_file")

(* The same candidate can be timed repeatedly within a process (a test tuning the same preset in two
   arms, a re-tune after a cache miss). A repeat violation restates the first one — the implied
   minima move only by timing jitter — so the unconditional warning fires once per distinct
   (backend, device, digest tag), while every timing still contributes its own calibration row and
   autotune_log line. The backend and device belong in the key: the digest is schedule-level, so one
   process tuning the same code on another backend — or on another device of the same backend —
   produces an identical tag, and those measurements are exactly the ones [tune] refuses to
   substitute for each other (the [timing_ctx] backend-and-device check), so their implied minima
   are independent evidence. An unwritable calibration file claims a key here too
   ([calibration-file|<path>], disjoint from the [backend|...] keys), so it is reported once per
   path however many rows the run drops.

   Claiming a key is the module's only mutation of process-wide state, so it takes a mutex rather
   than assume its caller's threading: [tune] runs on whichever domain called it, and a test-and-set
   torn across two domains would both duplicate the warning and race Base's hash table internals.
   Uncontended, the lock is nothing next to the compile and timing runs the candidate already paid
   for. *)
let warned_keys = Hash_set.create (module String)
let warned_keys_mutex = Stdlib.Mutex.create ()

(* [true] exactly once per key per process: the winner of the test-and-set warns. *)
let claim_warning key =
  Stdlib.Mutex.protect warned_keys_mutex (fun () ->
      let fresh = not (Hash_set.mem warned_keys key) in
      if fresh then Hash_set.add warned_keys key;
      fresh)

(* Bound pruning against the measured incumbent (gh-ocannl-514 phase 4b): a sketch candidate whose
   schedule-invariant roofline floor meets the best measured time so far provably cannot win, so its
   compile and timing are skipped — the admissible-direction pruning of the issue's tuned regime.
   Default off: it changes which candidates get timed (reports, test goldens), and its soundness
   rests on honest envelope constants — the continuous agreement check guards them, but an
   understated envelope over-prunes, so the gate is explicit. Only the enumerative sketch flavors
   are prunable: presets, saved schedules and the baseline keep their reporting and cache-replay
   roles regardless of winnability, mirroring the keep-fraction pre-filter's exemptions. *)
let bound_pruning_enabled = lazy (Utils.registered_flag ~arg_name:"autotune_bound_pruning")

let bound_prunable = function
  | Whole (W_sketch _) | Fiss (F_sketch _) | Fiss (F_split _) -> true
  | _ -> false

let analyze_calibration ~peak_flops ~peak_memory_bandwidth (opts : LL.optimized list) =
  let summaries = List.map opts ~f:(fun o -> CM.analyze o.LL.llc) in
  let flops = List.sum (module Int) summaries ~f:(fun s -> s.CM.flops) in
  let bytes = List.sum (module Int) summaries ~f:CM.total_bytes in
  let opaque = List.exists summaries ~f:(fun s -> s.CM.opaque) in
  let flops_approx = List.exists summaries ~f:(fun s -> s.CM.flops_approx) in
  let bytes_approx = List.exists summaries ~f:CM.footprint_approximate in
  let model_ms =
    Option.map (summaries_roofline ~peak_flops ~peak_memory_bandwidth summaries) ~f:(fun s ->
        s *. 1e3)
  in
  let n_kernels = List.length summaries in
  (flops, bytes, opaque, flops_approx, bytes_approx, model_ms, n_kernels)

(* A file the user named and the run cannot write loses every row it measures, so that is said
   unconditionally, not under [autotune_log] (gh-ocannl-2624); the search itself does not depend on
   the rows, so it carries on. Only I/O failure is expected: [Exn.Finally] is the write and the
   closing flush both failing that way, and anything else in either position propagates. *)
let append_calibration_row file row =
  let line = Ir.Calibration.to_line row ^ "\n" in
  try
    Stdio.Out_channel.with_file file ~append:true ~f:(fun oc ->
        Stdio.Out_channel.output_string oc line)
  with Sys_error msg | Exn.Finally (Sys_error msg, Sys_error _) ->
    if claim_warning ("calibration-file|" ^ file) then
      Stdio.eprintf
        "autotune: cannot append to autotune_calibration_file %s (%s); every row it does not take \
         is dropped, and this is reported once per file\n\
         %!"
        file msg

(* [measured_ms] is [None] for a refused candidate, whose row still carries its admission and settle
   status (gh-ocannl-2523). *)
let append_calibration ~file ~backend ~routine ~label ~digest ~measured_ms ~admission ~settle
    (flops, bytes, opaque, flops_approx, bytes_approx, model_ms, kernels) =
  append_calibration_row file
    {
      Ir.Calibration.backend = Stdlib.Format.asprintf "%a" Ir.Backend_intf.Backend_name.pp backend;
      digest = dshort digest;
      routine;
      label;
      measured_ms;
      model_ms;
      kernels;
      flops;
      bytes;
      flops_approx;
      bytes_approx;
      opaque;
      admission;
      settle = Some settle;
    }

let emit_calibration_unchecked ~backend ~device ~limits ~routine ~label ~digest ~settle ~measured_ms
    (opts : LL.optimized list) =
  let file = Lazy.force calibration_file in
  (* Everything this emits names the computation as well as the candidate (gh-ocannl-635): a process
     tunes several routines, and a row (or a stderr line, or a fit witness quoting one) saying only
     [W_preset[bs=512]] cannot be traced back to the kernel it measured. *)
  let named = Ir.Calibration.qualified ~routine ~label in
  let peak_flops, peak_memory_bandwidth = envelope ~limits in
  let have_envelope = Option.is_some peak_flops || Option.is_some peak_memory_bandwidth in
  if log_enabled () || (not (String.is_empty file)) || have_envelope then (
    let analysis = analyze_calibration ~peak_flops ~peak_memory_bandwidth opts in
    let flops, bytes, opaque, flops_approx, bytes_approx, model_ms, n_kernels = analysis in
    let dtag = dshort digest in
    (let seconds = Float.max 1e-12 (measured_ms *. 1e-3) in
     (* Per-leg audit: an exact aggregate leg exceeding the measurement indicts the envelope no
        matter what the other leg's counts are (the aggregate leg lower-bounds the per-kernel sum).
        The whole-bound check additionally catches the fully-exact multi-kernel case where the
        per-kernel max-of-legs sum exceeds the measurement without either aggregate leg doing so.
        The implied minima name only legs that are configured AND exact — an absent leg cannot have
        caused the exceedance, and an approximate one is not evidence. *)
     let leg_exceeds exact count peak =
       match peak with
       | Some p -> exact && Float.(Float.of_int count /. seconds > p)
       | None -> false
     in
     let flops_leg = leg_exceeds (not flops_approx) flops peak_flops in
     let bytes_leg = leg_exceeds (not bytes_approx) bytes peak_memory_bandwidth in
     let bound_exceeds = match model_ms with Some m -> Float.(m > measured_ms) | None -> false in
     if flops_leg || bytes_leg || (bound_exceeds && (not flops_approx) && not bytes_approx) then
       let backend = Stdlib.Format.asprintf "%a" Ir.Backend_intf.Backend_name.pp backend in
       let warn_key = Printf.sprintf "%s|%d|%s" backend device dtag in
       if not (claim_warning warn_key) then ()
       else
         let minima =
           String.concat ~sep:" and "
             (List.filter_opt
                [
                  (if Option.is_some peak_flops && not flops_approx then
                     Some
                       (Printf.sprintf "model_peak_flops >= %.6g" (Float.of_int flops /. seconds))
                   else None);
                  (if Option.is_some peak_memory_bandwidth && not bytes_approx then
                     Some
                       (Printf.sprintf "model_peak_memory_bandwidth >= %.6g"
                          (Float.of_int bytes /. seconds))
                   else None);
                ])
         in
         Stdio.eprintf
           "autotune: BOUND VIOLATION: roofline lower bound %s ms > measured %.4f ms for %s \
            (digest %s) on %s device %d — the envelope constants understate this machine's peaks \
            (this row implies %s as necessary minima); refit with tools/fit_envelope.exe over \
            autotune_calibration_file data\n\
            %!"
           (match model_ms with Some m -> Printf.sprintf "%.6f" m | None -> "?")
           measured_ms named dtag backend device minima
     else if bound_exceeds then
       (* Only an approximate leg can explain the exceedance: possibly over-counting (guards-taken /
          union upper bounds), not the envelope — a diagnostic, no unconditional warning, no
          implied-minima claim. *)
       logf
         "model bound %.6f ms > measured %.4f ms for %s (digest %s), but its counts are \
          approximate upper bounds (guarded/masked code) — possibly over-counting, not the \
          envelope"
         (Option.value_exn model_ms) measured_ms named dtag);
    logf "calibration: %s measured %.4f ms, model %s, %d kernel%s, flops %d, bytes %d%s" named
      measured_ms
      (match model_ms with Some m -> Printf.sprintf "%.6f ms" m | None -> "n/a")
      n_kernels
      (if n_kernels = 1 then "" else "s")
      flops bytes
      (if opaque then " (opaque: counts may under-estimate)" else "");
    if not (String.is_empty file) then
      append_calibration ~file ~backend ~routine ~label ~digest ~measured_ms:(Some measured_ms)
        ~admission:Admitted ~settle analysis)

let emit_calibration ~backend ~device ~limits ~routine ~label ~digest ~settle ~timing_result opts =
  match admitted_timing_ms timing_result with
  | Some measured_ms ->
      emit_calibration_unchecked ~backend ~device ~limits ~routine ~label ~digest ~settle
        ~measured_ms opts
  | None ->
      (* gh-ocannl-2523: record refused candidates in the calibration TSV with their admission and
         settle status (and empty measured_ms) so offline readers can tell a refused candidate from
         one that was never timed. Skip the roofline bound audit and calibration log line: there is
         no admitted measurement to audit, and the refusal path already logs the refusal cause. *)
      let file = Lazy.force calibration_file in
      if not (String.is_empty file) then
        let peak_flops, peak_memory_bandwidth = envelope ~limits in
        append_calibration ~file ~backend ~routine ~label ~digest ~measured_ms:None
          ~admission:(timing_admission timing_result) ~settle
          (analyze_calibration ~peak_flops ~peak_memory_bandwidth opts)
