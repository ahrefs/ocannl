open Base
open Autotune_types
module Outcome = Ir.Schedule_outcome
module Host_load = Utils.Host_load
module SC = Ir.Schedule_cache

(* A diagnostic stream's switch: a config flag read once per process, which one {!tune} or
   [Train.tune_placements] call can override for its own duration through its argument. The override
   is domain-local, like the phase a timing decision carries (gh-ocannl-1199): a per-call argument
   must not switch the stream of a search in another domain. A call that passes nothing inherits the
   enclosing call's override, so a [tune_placements] argument reaches the searches it runs. *)
type stream_switch = { setting : bool Lazy.t; override : bool option Stdlib.Domain.DLS.key }

let stream_switch setting = { setting; override = Stdlib.Domain.DLS.new_key (fun () -> None) }

let stream_enabled { setting; override } =
  match Stdlib.Domain.DLS.get override with Some on -> on | None -> Lazy.force setting

(* Restores the enclosing setting on return or exception, so nested calls compose. *)
let with_stream { override; _ } on f =
  match on with
  | None -> f ()
  | Some _ ->
      let previous = Stdlib.Domain.DLS.get override in
      Exn.protect
        ~finally:(fun () -> Stdlib.Domain.DLS.set override previous)
        ~f:(fun () ->
          Stdlib.Domain.DLS.set override on;
          f ())

(* Config [autotune_log]'s level, read once per process: [`Off], [`Crown] (gh-ocannl-1718: only the
   one crown-and-finals line per call, see {!log_crown}) or [`Full] (every diagnostic, the crown
   line included). *)
let log_level =
  lazy
    (match
       String.lowercase
         (String.strip (Utils.get_global_arg ~arg_name:"autotune_log" ~default:"false"))
     with
    | "true" | "1" -> `Full
    | "crown" -> `Crown
    | _ -> `Off)

(* Per-candidate search diagnostics on stderr, gated by config [autotune_log] -- or, for the
   duration of one call, by its [?log] argument. Kept above the timing policy because a cap-bound
   queued batch reports the target wall it could not reach. *)
let log_switch =
  stream_switch (lazy (match Lazy.force log_level with `Full -> true | `Crown | `Off -> false))

let log_enabled () = stream_enabled log_switch

(* The crown line's switch: the [?log] override is [log_switch]'s own, so a call's [~log:true] adds
   the line to its full diagnostics and [~log:false] silences both; without an override, either
   level of the config turns it on. *)
let crown_switch =
  {
    setting = lazy (match Lazy.force log_level with `Full | `Crown -> true | `Off -> false);
    override = log_switch.override;
  }

let crown_enabled () = stream_enabled crown_switch

let logf fmt =
  Printf.ksprintf (fun s -> if log_enabled () then Stdio.eprintf "autotune: %s\n%!" s) fmt

(* gh-ocannl-1640: per-window host-load verdicts on stderr, gated by config
   [autotune_log_host_load]. Read per timing window so tests can state it in process; separate from
   [autotune_log], which pays for an extra untuned-default control compile. *)
let log_host_load_enabled () =
  Utils.get_global_flag ~default:false ~arg_name:"autotune_log_host_load"

(* gh-ocannl-1061: the search's cost record, gated by config [autotune_progress] -- or, for the
   duration of one call, by its [?progress] argument. A search can run for hours and be killed by a
   cap before it reports anything, and [autotune_log] is no substitute: it pays for an extra
   untuned-default control compile, so it moves the cost it would be recording. These lines cost a
   clock read per candidate, and each is flushed as it is written, so a kill keeps everything up to
   it.

   The per-candidate line is written at EVERY attempt's start, not at a time-bounded rate: the
   candidate a cap kills the search inside is the one the record most needs to name, and without a
   thread beside the blocking compile or timing call only the line written before it can name it. A
   time bound always leaves a window after the previous line (review rounds 2-3 on PR #817). The
   rate is bounded by the attempts themselves -- each is a candidate compile, a timing window or a
   pruning decision -- and the phase, arm and flip lines by the search's own structure. The format
   is the interface's contract; see {!progressf}. *)
let progress_switch =
  stream_switch (lazy (Utils.get_global_flag ~default:false ~arg_name:"autotune_progress"))

let progress_enabled () = stream_enabled progress_switch

let with_streams ?log ?progress f =
  with_stream log_switch log (fun () -> with_stream progress_switch progress f)

(* Taken when this module is initialized, i.e. at program start: [wall_s] places a line within the
   process, which for a benchmark cell is within the cell's own wall clock. *)
let process_clock = Mtime_clock.counter ()
let seconds_since counter = Mtime.Span.to_float_ns (Mtime_clock.count counter) /. 1e9

let progressf fmt =
  Printf.ksprintf
    (fun s ->
      if progress_enabled () then
        Stdio.eprintf "autotune-progress: wall_s=%.1f %s\n%!" (seconds_since process_clock) s)
    fmt

let progress_ms ms = if Float.is_finite ms then Printf.sprintf "%.4f" ms else "none"

let progress_stopwatch () =
  let c = Mtime_clock.counter () in
  fun () -> seconds_since c

let timing_string = function Isolated -> "isolated" | Queued -> "queued"
let timing_of_objective = function `Isolated -> Isolated | `Queued -> Queued

let timing_of_setting s =
  match SC.parse_timing_objective s with
  | Some obj -> timing_of_objective obj
  | None ->
      raise
        (Utils.Invalid_config_value
           { key = "autotune_timing"; value = s; expected = SC.timing_objective_expected })

let configured_timing () = timing_of_objective (SC.configured_timing_objective ())
let batch_settle_name = Ir.Calibration.settle_name
let batch_admission_name = Ir.Calibration.admission_name

(* The one admission verdict for a timing window, naming the cause of a refusal (gh-ocannl-1517). An
   unreadable reading is named before contention: a non-positive minimum is also the dispersion
   check's floor, against which every positive sample reads as a stall, so a clock that resolved
   nothing used to be counted as a contended host. [unbatched] comes first because it is set on the
   depth-1 reading calibration fell back to, whose own minimum and dispersion are beside the
   point. *)
let timing_admission { ms; contended; unbatched; _ } =
  if unbatched then Refused_unbatched
  else if (not (Float.is_finite ms)) || not (Float.is_positive ms) then Refused_unreadable
  else if contended then Refused_contended
  else Admitted

(* The one admission gate for a timing verdict, for the consumers that RANK: candidate selection,
   the calibration rows, the roofline consistency check, cache attribution. Keeping it next to the
   result type prevents such a caller from proving only one half of usability (usually [not
   contended]) and accidentally feeding an unresolved zero/NaN clock reading to ranking.

   Deliberately not the gate for [queued_batch_depth_with_cap] (gh-ocannl-888): a batch depth is a
   scale estimate, not a measurement, and both of its error directions are bounded. *)
let admitted_timing_ms result =
  match timing_admission result with
  | Admitted -> Some result.ms
  | Refused_unbatched | Refused_unreadable | Refused_contended -> None

(* What a refused window's log line says about it; one phrase per cause, so the line names it. *)
let refusal_reason = function
  | Refused_unbatched -> "queued calibration measured no batch within the target"
  | Refused_unreadable ->
      "a degenerate clock reading (a non-positive or non-finite minimum) made the sample window \
       unusable"
  | Refused_contended -> "host contention made the sample window unusable"
  | Admitted -> "admitted"

(* Fast routines get extra timed runs beyond [repeats], until this much accumulated PER-SAMPLE time
   (or [max_timing_runs]); every routine gets [min_timing_samples]. A caller's larger [repeats]
   floor still wins over that top-up limit. On sub-millisecond kernels a min-of-3 is dominated by
   launch jitter, and under contention a wall budget used to stop after the three worst samples
   because each host stall spent the whole budget. Noise only ever adds time, so min-of-N converges
   monotonically to the true best case and more samples reduce mis-selection. *)
let min_timing_ms = 25.
let min_timing_samples = 16
let max_timing_runs = 64

(* This is a refusal threshold, not an estimate of ordinary jitter. One slow outlier says nothing
   about the minimum; a MAJORITY this far above it says the sample window was mostly measuring host
   stalls. A 2x majority threshold catches a fixed 20 ms host stall on a calibrated ~10 ms queued
   batch, while a consistently slow routine has no dispersion and remains valid. *)
let contention_ratio = 2.

exception Timing_hopeless of hopeless

(* The policy seam shared by calibration and the timed loop. The budget accumulates [per_launch_ms],
   the quantity being ranked; contention is detected independently on [contention_ms], the raw batch
   wall before queued mode divides it by depth. A deep queue therefore neither spends the budget on
   a whole batch at once nor divides a fixed host stall out of the refusal signal. The sample floor
   keeps a burst from ending the min-of-N after the caller's usual three repeats.

   Resumable (gh-ocannl-1074): [prior] is a window already taken, oldest first, and the loop
   continues it under the same stopping rule rather than starting a fresh one -- so a resumed window
   stops exactly where one uninterrupted window over the same samples would. The timed loop resumes
   the queued calibration's synchronized singles this way when the depth settles at 1, where they
   are samples of the very quantity it would otherwise time again. Returns the whole window, oldest
   first.

   [hopeless] (gh-ocannl-1527, default never) is asked after every sample with the window so far,
   oldest first; when it answers, the loop raises {!Timing_hopeless} at once, so a window that
   already proves its candidate out of the running stops taking samples.

   [bounded] (gh-ocannl-1666, default never) is asked, with the window so far, once it holds the
   caller's [repeats]; when it answers [true] the window ends there, ADMITTED -- unlike [hopeless],
   whose window is unranked. Checked before each fresh sample, so a resumed window that already
   satisfies it takes none. *)
let sample_window ?(prior = []) ?(hopeless = fun _ -> None) ?(bounded = fun _ -> false) ~repeats
    ~sample () =
  let samples = ref (List.rev prior) in
  let total = ref (List.fold prior ~init:0. ~f:(fun total s -> total +. s.per_launch_ms)) in
  let count = ref (List.length prior) in
  while
    (!count < Int.max min_timing_samples (Int.max 1 repeats)
    || (Float.(!total < min_timing_ms) && !count < max_timing_runs))
    && not (!count >= Int.max 1 repeats && bounded (List.rev !samples))
  do
    let ({ per_launch_ms; _ } as timing_sample) = sample () in
    samples := timing_sample :: !samples;
    total := !total +. per_launch_ms;
    Int.incr count;
    Option.iter (hopeless (List.rev !samples)) ~f:(fun h -> raise (Timing_hopeless h))
  done;
  List.rev !samples

(* The median of a list of floats; [nan] for an empty one. *)
let median_float values =
  let sorted = Array.of_list values in
  Array.sort sorted ~compare:Float.compare;
  let n = Array.length sorted in
  if n = 0 then Float.nan
  else if n % 2 = 1 then sorted.(n / 2)
  else (sorted.((n / 2) - 1) +. sorted.(n / 2)) /. 2.

let window_result samples =
  let ms =
    List.fold samples ~init:Float.infinity ~f:(fun best s -> Float.min best s.per_launch_ms)
  in
  let contention_floor =
    List.fold samples ~init:Float.infinity ~f:(fun best s -> Float.min best s.contention_ms)
  in
  let stalled =
    List.count samples ~f:(fun s -> Float.(s.contention_ms > contention_floor * contention_ratio))
  in
  let count = List.length samples in
  (* Dispersion only. A window whose minimum is zero, NaN or infinite is a clock that resolved
     nothing -- a different fact, and one [admitted_timing_ms] already refuses on the number itself.
     Folding the two lost the distinction exactly where it is load-bearing (gh-ocannl-888): the
     depth policy consults one and must ignore the other. The verdict here is the dispersion-only
     policy; a CPU backend's caller then attributes it ([attribute_dispersion], gh-ocannl-1558). *)
  let dispersed = stalled * 2 >= count in
  let spread = median_float (List.map samples ~f:(fun s -> s.contention_ms)) /. contention_floor in
  { ms; contended = dispersed; unbatched = false; samples = count; dispersed; spread }

(* gh-ocannl-1527: when a timing window may end before its sample floor because its candidate is out
   of the running. A caller that knows what the reading will be ranked against passes it as the
   window's [reference]; the window is HOPELESS once its first [hopeless_min_samples] or more
   samples have a minimum over [hopeless_ratio] times that reference AND are not dispersed by the
   window's own 2x-majority rule ([window_result]).

   Why that cannot flip a ranking within the noise the timing rules already bound. Noise only adds
   time, so a window's minimum only falls as it grows: the full window could rank below the
   reference only if a later sample undercut every sample so far by more than [hopeless_ratio], i.e.
   only if every sample so far were inflated beyond twice the [contention_ratio] at which the
   admission rule calls a sample a stall. A stall that leaves some samples clean leaves the minimum
   clean; one that inflates most of them but not all disperses the prefix, which therefore never
   cuts -- the same composition as the admission rule itself, which trusts a non-dispersed window
   and refuses (or, on a CPU backend, attributes: gh-ocannl-1558) a dispersed one. Three samples is
   the depth at which the calibration's batch probes already refuse a single stall
   ([queue_batch_probe_min_runs]). The boundary, stated: a co-tenant that delays every one of the
   first samples uniformly by more than [hopeless_ratio] and then leaves is not detected -- exactly
   the uniform delay the admission rule already accepts as a valid reading of a whole window.

   [at_least_ms] gates the calibration's synchronized singles, which are the reading only when the
   depth settles at 1: on cc and Metal that is exactly when their minimum reaches the batch target
   ({!queued_batch_ms}), and a minimum only falls, so a cut there is a cut of the reading itself. On
   CUDA/HIP singles under {!slow_singles_ratio} times the target are followed by a depth-2 probe,
   which could, in principle, settle deeper on a fixed-dominated pair; the per-launch reading at any
   depth is at least the single's marginal part, so a single of at least the target over
   [hopeless_ratio] times the reference is out of the running unless the fixed per-batch
   synchronization term exceeds three quarters of it -- 7.5 ms at the target, two orders of
   magnitude above the ~60 us round trip the batching amortizes. *)
let hopeless_ratio = 4.
let hopeless_min_samples = 3

(* gh-ocannl-1697: the ratio a seeded single's window is cut at. A seeded single is the seeded plan
   with one choice swapped, so its reading is the running composite's give or take one segment's
   difference, and the reference it is cut against is the composite itself (or the beam's bar): at
   {!hopeless_ratio} no window of the gh-ocannl-1664 measurement would have been cut (the slowest of
   its 605 seeded singles read 1.6x the running best; the median, 1.035x). What rules the cut here
   is the window's own noise rather than a stall: noise only adds time, and every one of those
   windows read its median within 2% of its minimum ([spread] at most 1.02), so a full window under
   the reference needs every one of its first samples more than 5% over a later one -- all of them
   in a tail the windows' medians never reached. The stated boundary is the one {!hopeless_window}
   states, at this ratio: a uniform delay of more than 5% over the first samples (a co-tenant, a
   clock still ramping up) that then leaves. *)
let seeded_hopeless_ratio = 1.05

let hopeless_window ?(ratio = hopeless_ratio) ?(at_least_ms = 0.) ~reference_ms samples =
  if
    List.length samples < hopeless_min_samples
    || (not (Float.is_finite reference_ms))
    || Float.(reference_ms <= 0.)
  then None
  else
    let threshold_ms = ratio *. reference_ms in
    let r = window_result samples in
    if
      (not r.dispersed) && Float.is_finite r.ms
      && Float.(r.ms > threshold_ms)
      && Float.(r.ms >= at_least_ms)
    then
      Some
        { hopeless_ms = r.ms; hopeless_threshold_ms = threshold_ms; hopeless_samples = r.samples }
    else None

(* gh-ocannl-1666: the serial baseline's window bound. On cc every window takes at least
   [min_timing_samples] samples, a floor that exists for sub-millisecond kernels, whose min-of-3 is
   launch jitter; a slow serial baseline paid it in full -- sixteen synchronized singles of a
   [gpt2_mini_train] b8 step plus the warmup, 56-80 s per placement arm, more than the whole base
   compile once gh-ocannl-1603 outlined it. The baseline's window therefore ends, admitted, once it
   holds [hopeless_min_samples] (and the caller's [repeats]) samples that are not dispersed and
   whose [per_launch_ms] sum to at least [baseline_window_ms]: at most about that much sampled time,
   or three samples of a routine slower than a third of it. A window under the bound -- every
   millisecond-scale baseline -- keeps the floor exactly as before.

   What it gives up, stated: noise only adds time, so a min-of-3 reads at least the min-of-16 of the
   same samples, and the bounded baseline can only read slower than its full window would -- by the
   jitter of seconds-long samples, where one sample's relative spread is far below the
   sub-millisecond regime the floor was set for. It loses a near-tie it would have won, never wins
   one it would have lost. Only the baseline is bounded: the candidates' ranking among themselves is
   what the search is for, and it keeps the floor. [at_least_ms] gates a queued calibration's
   singles exactly as {!hopeless_window}'s does: they are cut only where they are the reading. *)
let baseline_window_ms = 3000.

(* gh-ocannl-2134: the host-side bound on one wait of a timing window, for a kernel that never ends
   and that no driver reports (macOS 27.2 let one run past 300 s with no status; CUDA and HIP
   compute GPUs have no watchdog at all). A wait closing [depth] launches gets [max
   wait_bound_floor_s (wait_bound_multiple * depth * reference)], where the reference is the largest
   of the incumbent's admitted per-launch reading and this window's own completed waits' per launch,
   and the floor alone applies with neither (the baseline, a GPU search's first seeds, any window's
   warmup before an incumbent exists). A wait out of line with every completed reading is the hang
   no status reports.

   The numbers, from what has been measured. The floor is 2x the longest legitimate kernel seen
   (gh-ocannl-2082: 10 s and 30 s kernels complete on macOS 27.2) and 12x the slowest cc serial
   single in the notes (gpt2_mini_train b8, ~5 s: gh-ocannl-1666), and costs a minute per real hang.
   The multiple is 5x [hopeless_ratio] and 10x [contention_ratio], so no jitter, stall or contention
   the timing rules already absorb approaches it; it governs only routines whose single exceeds 3 s.
   An expiry ends the search (the work may still be writing), so a false one is loud and the bound
   is deliberately generous; it never shortens a window that completes.

   Risk on macOS (gh-ocannl-2895): this floor stays at 60 s, which exceeds WindowServer's 40 s
   userspace watchdog. A never-ending kernel on a desktop Mac can therefore cost the login session
   before the wait expires; and because an expiry ends only the host wait, not the kernel (which
   keeps holding the GPU until the process exits), lowering the floor helps only a caller that exits
   immediately after the search dies, while leaving little room above legitimate 30 s kernels. *)
let wait_bound_floor_s = 60.
let wait_bound_multiple = 20.

let wait_bound_s ?reference_ms ~depth () =
  match reference_ms with
  | Some ms when Float.is_finite ms && Float.is_positive ms ->
      Float.max wait_bound_floor_s
        (wait_bound_multiple *. Float.of_int (Int.max 1 depth) *. ms /. 1000.)
  | Some _ | None -> wait_bound_floor_s

let window_bounded ?(at_least_ms = 0.) ~bound_ms samples =
  List.length samples >= hopeless_min_samples
  &&
  let r = window_result samples in
  (not r.dispersed) && Float.is_finite r.ms && Float.is_positive r.ms
  && Float.(r.ms >= at_least_ms)
  && Float.(List.sum (module Float) samples ~f:(fun s -> s.per_launch_ms) >= bound_ms)

let dispersion_policy_for_backend (facts : Ir.Backend_intf.backend_facts) =
  if facts.host_load_attributable then Attribute_dispersion else Refuse_dispersed

(* The attribution itself, pure. Only a dispersed window changes, and only on a [Quiet] verdict: a
   co-tenant keeps the refusal, and so does an [Unavailable] signal -- no evidence of quiet is not
   evidence of it. A window that is not dispersed is admitted under load exactly as before: a
   uniformly delayed window is a valid reading (Codex P2, round 4 on PR #735), and refusing on load
   alone would make every cc search on a busy box or a parallel CI run uncacheable. *)
let attribute_dispersion (verdict : Host_load.verdict) result =
  match verdict with
  | Quiet _ when result.dispersed && result.contended -> { result with contended = false }
  | Quiet _ | Cotenant _ | Unavailable -> result

(* A usable winner drawn from an incomplete measurement set may ship for this call, but must not
   become the answer to every later call through the schedule cache. A later idle process needs to
   retry any schedule whose timing was refused for contention. Kept as a policy seam so the cache
   gate is pinned without manufacturing a contended device run. *)
let search_measurements_cacheable ~nothing_timed ~timings_contended =
  (not nothing_timed) && timings_contended = 0

(* Queued mode's batch depth is calibrated per candidate rather than fixed. A fixed depth is either
   too shallow to amortize the round trip on a fast kernel, or minutes of uninterruptible dispatches
   on a slow one — and the tuner meets both within one search. [queued_batch_ms] is the wall time
   one batch aims for: at a ~60 us round trip it keeps the overhead under 1% of the reading, and it
   makes each sample long enough to amortize the host round trip. The sampling budget is per-launch,
   not batch wall (gh-ocannl-855), so [max_timing_runs] rather than [min_timing_ms] bounds the wall
   cost of queued timing once the caller's [repeats] floor is met. [max_queue_depth] stops a
   sub-microsecond CUDA/HIP kernel from minting an unbounded in-memory dispatch queue. The cc and
   Metal paths retain the historical 200 cap: Metal's observed target is already below it, and
   multiplying cc's timed batch did not serve this GPU dispatch-scale correction. A genuinely slow
   routine gets depth 1 and is then measured exactly as [Isolated] measures it; later target-sized
   batch probes require a depth-separated marginal confirmation, so one stall-inflated window does
   not silently take that same path. The 10 ms target is also the Metal long-command-buffer safety
   bound established by gh-ocannl-828: on M4 Max / macOS 26.6.2, two UNORDERED command buffers (the
   probe's raw-queued and wait-after-kernel arms -- the latter was misread as the backend's
   SharedEvent chain until gh-ocannl-909) changed scheduling at about 1.2 s per kernel, while
   [queued_batch_depth_with_cap] is already 1 at 10 ms -- about 120x below that regime. The
   backend's own launches wait for the previous all-work signal and serialize at every length. See
   [benchmarks/runners/ocannl/metal_queue_probe.ml] for the four-arm discriminator. *)
let queued_batch_ms = 10.
let max_queue_depth = 2048
let legacy_queue_depth = 200

let queue_depth_cap_for_backend (facts : Ir.Backend_intf.backend_facts) =
  match facts.queued_timing with
  | Queued_deep -> max_queue_depth
  | Queued_legacy -> legacy_queue_depth

let retry_contended_window_for_backend (facts : Ir.Backend_intf.backend_facts) =
  facts.retries_contended_window

(* The depth is calibrated from timed single launches, not from the warmup: the warmup absorbs lazy
   initialization and module loading, so on a fast kernel it can overestimate by enough to collapse
   the depth to 1 and silently turn a queued search into an isolated one. The synchronized-single
   estimate uses the shared 16-sample floor because it is dominated by round-trip jitter. A batch
   probe is already milliseconds long and only chooses scale rather than ranking a candidate, so
   twelve minima are enough; imposing the timed window's 16-sample floor on up to six probes added
   nearly 800 ms per candidate and exhausted CI's 45-minute suite ceiling. *)
let queue_calibration_runs = 3
let queue_batch_probe_runs = 12
let max_depth_validation_probes = 4

(* The fit's noise tolerance, as a fraction of the base batch's wall (gh-ocannl-1098). A pair whose
   inferred fixed term is more negative than this fraction of the base reading attributes more than
   125% of that reading to launch work -- the probe's slope contradicts the base by more than the
   25% confirmation step, which is a stall or a non-linearity rather than noise. Relative, not
   absolute: the absolute quarter-target it replaces (2.5 ms) was under 1% of a 64 ms launch's
   batch, so a slow candidate's slightly superlinear pairs never fit and its calibration doubled
   until the validation loop ran out (gh-ocannl-1096). Floored at the target's wall, so for batches
   up to the target the tolerance is the historical 2.5 ms exactly. *)
let fixed_fit_noise_fraction = 0.25

(* Wall budgets on the calibration's batch probes (gh-ocannl-1098). The affine refinement and its
   validation are budgeted in probes and launches, and a launch can cost anything: an unresolved 64
   ms candidate's doubling retries spent 760 launches (~49 s) before its fallback, and a device
   whose cost jumps past a queue threshold spent ~1600 s doubling toward the cap.

   Per probe: the twelve minima continue only while the probe's summed wall is under two
   target-sized probes, and never stop before three. Every probe whose batches are within twice the
   target -- every probe of a calibration that is converging -- still takes all twelve; an
   over-target batch is already evidence against its depth, and three minima still refuse a single
   stall.

   Per calibration: once the probes' summed wall reaches eight target-sized probes -- one for each
   probe that checks this budget, i.e. every probe [queue_calibration_max_probes] below counts
   except the rescue, which checks none -- no further validation, confirmation or retry starts, and
   the calibration ends unresolved, so the wall-bounded fallback decides the depth from what was
   measured. The synchronized singles are not charged: they are the timed window whenever the depth
   settles at 1. *)
let queue_batch_probe_min_runs = 3
let queue_batch_probe_wall_ms = 2. *. Float.of_int queue_batch_probe_runs *. queued_batch_ms
let queue_calibration_wall_ms = 8. *. Float.of_int queue_batch_probe_runs *. queued_batch_ms

(* The most batch probes one CUDA/HIP calibration dispatches: the provisional probe, four
   validations, a confirmation, its stall retry and a sampled shallower crossing -- eight -- then
   the rescue. The calibration's branches already stop there; the count is also enforced, as if the
   wall budget were spent, so that [time_routine]'s documented dispatch maximum is a bound the code
   keeps rather than a reading of its control flow. *)
let queue_calibration_max_probes = 9

(* gh-ocannl-1627: how far over the batch target a CUDA/HIP candidate's synchronized singles must
   read for the calibration to keep depth 1 without its provisional depth-2 probe. The probe exists
   to expose an inflated single window, and for singles of [S] over the target it can move the depth
   off 1 only through a fit whose marginal launch cost is below the target ([Fit_fixed_dominated],
   or a non-monotone pair's retries): a depth-2 batch costing less than [S + target], i.e. a fixed
   per-synchronization term above [S - target]. At twice the target that term is at least the target
   itself, 10 ms -- over a hundred times the ~60 us round trip the batching amortizes, the same
   order of implausibility {!hopeless_window}'s single gate already rests on; a stall that inflated
   every one of the sixteen singles uniformly by that much is the boundary, as it is there. Below
   the ratio the probe still runs: a ~16 ms candidate can genuinely be a few ms of fixed cost over a
   sub-target launch.

   What it saves is the probe's batches: three depth-2 batches, six launches, of the ~22 a slow
   candidate dispatches. On minix (gfx1151) a gpt2_mini_train per-segment single times its whole
   routine around an all-preset backdrop at ~130 ms, so the probe was ~0.8 s of its ~3 s timing,
   once per single and with no effect on the depth it settled on. *)
let slow_singles_ratio = 2.

(* How far past its deepest batch probe a CUDA/HIP calibration may settle, as a multiple of that
   depth (gh-ocannl-1100): one doubling, the step the calibration's own unresolved retries take into
   unmeasured depth. Several exits settle on a depth no probe measured -- the last validation's
   affine projection, a linear scale from a confirmation that read below the target, a fit that
   wants the cap -- and a fixed-dominated or non-monotone pair projects far past every measured
   batch (a pair (2, 12.25 ms) / (3, 12.5 ms) wants depth 40), where a queue cost can jump and
   neither the wall budget nor the fallback would ever look. The timed window would then run at a
   per-launch cost the calibration never saw, and its 2x contention rule would judge a wall it did
   not measure. A bound in depth, not in wall: a jump inside the factor is the bet it states, and no
   probe is spent confirming it. *)
let queue_depth_projection_factor = 2

(* The calibration policy itself, as a function of the estimate, so a test can pin it without a
   device: what [Queued] measures depends on it, and its two boundaries are the ones a regression
   would silently cross -- a depth stuck at 1 turns a queued search back into an isolated one, and
   an uncapped depth turns a microsecond kernel's batch into an unbounded dispatch. A non-positive
   or NaN estimate is a clock that resolved nothing, not a zero-cost kernel: batch as deeply as the
   cap allows rather than degenerating on the very routines queueing exists for. An infinite one is
   not that case and is left to the arithmetic, which floors it at depth 1 — an unboundedly slow
   routine is the far end of the scale the policy is FOR, not a reading it failed to take. The cap
   is applied to the FLOAT, before the conversion: [Float.iround_up_exn] raises on a value outside
   the integer range, and an estimate of a few times [Float.min_positive_subnormal_value] produces
   exactly such a value — the clamp has to happen while the quantity can still hold it.

   Total, and [contended] is deliberately unread (gh-ocannl-888). The 2x-majority contention rule is
   a statement about a ~10 ms batch; the estimate it judges here is ONE dispatch plus one host
   synchronization, whose dispersion on a GPU is the round trip's own tail rather than a host stall.
   Refusing on it starved every search on both GPU backends: the calibration was refused, the
   refusal was returned as the candidate's timing, and so nothing was ever timed on the machines
   queued batching exists for. A depth is not a measurement -- an overestimated one only shortens
   the batch and an underestimated one is capped -- and a deeper batch is precisely the remedy for
   the dispersion that made the estimate look contended. The refusal belongs downstream, in the
   timed loop, where the window being judged IS a batch. *)
let queued_batch_depth_with_cap ~max_depth { ms = est_ms; _ } =
  if Float.is_nan est_ms || Float.(est_ms <= 0.) then max_depth
  else
    let want = queued_batch_ms /. est_ms in
    if Float.(want >= of_int max_depth) then max_depth else Int.max 1 (Float.iround_up_exn want)

(* gh-ocannl-1697: whether a CUDA/HIP calibration settles at [prior_depth], the depth its caller's
   calibration of a near-identical routine settled at, on its synchronized singles alone. A seeded
   single is its plan with one segment's or split site's choice changed, read against the running
   composite, so its own probes re-learned the plan's synchronization cost -- on gpt2_mini_train/HIP
   (minix, unified) the depth-2 probe was ~258 ms of a ~550 ms single, and settled where the plan
   did. Reusing it also reads the single at its reference's depth, the objective it is ranked by.

   The singles must agree with the prior: [prior_depth] 1 only on singles that reach the target
   themselves (a provisional depth of 1), and a deeper prior only on singles that want a batch
   ([provisional_depth > 1]) no deeper than it -- the singles' estimate holds the round trip in
   every launch, so a candidate whose provisional depth exceeds the prior's would batch below the
   target there. Any other reading, a clock that resolved nothing included, calibrates as without a
   prior. The stated boundary: a single whose fixed synchronization term differs from its plan's by
   the probe's own detection margin, inside the band the singles agree on, is timed at the plan's
   depth -- the change is one segment's kernels, the launch structure the term belongs to is the
   plan's. *)
let prior_depth_agrees ~prior_depth single_estimate =
  match prior_depth with
  | None -> false
  | Some prior ->
      Float.is_finite single_estimate.ms
      && Float.is_positive single_estimate.ms
      &&
      let provisional = queued_batch_depth_with_cap ~max_depth:max_queue_depth single_estimate in
      if prior = 1 then provisional = 1 else prior > 1 && 1 < provisional && provisional <= prior

(* Split the synchronized single-launch and provisional-batch minima into fixed synchronization and
   marginal launch terms. Dividing the provisional wall by its depth leaves a share of the fixed
   term in every launch, so a shallow probe can still select a batch below the contention scale.
   When the marginal term is unresolved, the memory cap is the only honest depth bound. Return the
   predicted whole-batch wall too, so a cap-bound shortfall is logged from this affine model rather
   than from an overhead-polluted per-launch average.

   The third component is what the fit concluded, the decision metadata the timing trace reports
   (gh-ocannl-1199): each verdict names the branch below that produced the depth, so a consumer
   reads the policy's own conclusion rather than re-deriving it from the probe readings. *)
let fit_queued_batch_depth_between_with_cap ~keep_depth2_base ~max_depth ~base_depth ~base_ms
    ~probe_depth ~probe_ms =
  let retry_depth =
    if probe_depth >= max_depth / 2 then max_depth
    else Int.min max_depth (Int.max (probe_depth + 1) (2 * probe_depth))
  in
  let fit ?(fixed_ms = Float.nan) ?(marginal_ms = Float.nan) verdict =
    { base_depth; probe_depth; fixed_ms; marginal_ms; verdict }
  in
  if probe_depth <= base_depth then (retry_depth, Float.nan, fit Fit_unordered)
  else if
    (not (Float.is_finite base_ms))
    || (not (Float.is_positive base_ms))
    || (not (Float.is_finite probe_ms))
    || not (Float.is_positive probe_ms)
  then (retry_depth, Float.nan, fit Fit_unreadable)
  else
    let marginal_ms = (probe_ms -. base_ms) /. Float.of_int (probe_depth - base_depth) in
    if (not (Float.is_finite marginal_ms)) || not (Float.is_positive marginal_ms) then
      (retry_depth, Float.nan, fit ~marginal_ms Fit_nonpositive_marginal)
    else
      let fixed_ms = base_ms -. (marginal_ms *. Float.of_int base_depth) in
      let fit = fit ~fixed_ms ~marginal_ms in
      let tolerance_ms = fixed_fit_noise_fraction *. Float.max queued_batch_ms base_ms in
      if Float.(fixed_ms < -.tolerance_ms) then (retry_depth, Float.nan, fit Fit_negative_fixed)
      else if Float.(fixed_ms >= queued_batch_ms) then
        (* The whole-wall target is unattainable, but a positive depth-separated slope still gives a
           safe scale. Target one batch-wall worth of marginal launch work: accepting the shallow
           base would let a shared fixed stall mimic a confirmation, while treating the clean fit as
           unresolved can jump to a many-second cap batch on genuinely slow kernels. *)
        let wanted = queued_batch_ms /. marginal_ms in
        let depth =
          if (not (Float.is_finite wanted)) || Float.(wanted >= of_int max_depth) then max_depth
          else
            (* Positive [queued_batch_ms] and finite positive [marginal_ms] keep [wanted] strictly
               positive (above [Float.min_positive_normal_value]), so [iround_up_exn] is >= 1. *)
            Float.iround_up_exn wanted
        in
        (depth, fixed_ms +. (marginal_ms *. Float.of_int depth), fit Fit_fixed_dominated)
      else if
        Float.(base_ms >= queued_batch_ms)
        && (base_depth = 1
           || Float.(fixed_ms +. (marginal_ms *. of_int Int.(base_depth - 1)) < queued_batch_ms))
      then (base_depth, base_ms, fit Fit_base_crossing)
      else if Float.(base_ms >= queued_batch_ms) then
        (* A base the fit says is not the model's first target crossing: one launch fewer would
           still fill the target. Keeping it kept a batch of any length -- a slow candidate whose
           doubling retries reached depth 4 would be timed in 256 ms batches, whose launch work
           alone is 25 times the target (gh-ocannl-1098). The pair is resolved, so its crossing is
           the answer; the fixed term is below the target here, so the crossing is at least one
           launch and strictly shallower than the base.

           Exception (gh-ocannl-1184, gfx1102): when [keep_depth2_base] is set (synchronized singles
           below the target owed a queued batch), a depth-2 base whose marginal work still fits the
           target is retained rather than projecting back to depth 1. Returning to the singles would
           change the objective; refusing would make these ordinary boundary candidates permanently
           uncacheable. Fixed-dominated fits, unresolved fits, and marginal work above the target
           keep their existing fallback/refusal. *)
        (* [fixed_ms < queued_batch_ms] and finite positive [marginal_ms] keep the quotient strictly
           positive (above [Float.min_positive_subnormal_value]), so [iround_up_exn] is >= 1. *)
        let crossing = Float.iround_up_exn ((queued_batch_ms -. fixed_ms) /. marginal_ms) in
        let depth =
          if keep_depth2_base && base_depth = 2 && Float.(marginal_ms <= queued_batch_ms) then
            Int.max 2 crossing
          else crossing
        in
        ( depth,
          fixed_ms +. (marginal_ms *. Float.of_int depth),
          fit (if depth > crossing then Fit_boundary_floor else Fit_shallower_crossing) )
      else
        let wanted = (queued_batch_ms -. fixed_ms) /. marginal_ms in
        let depth =
          if (not (Float.is_finite wanted)) || Float.(wanted >= of_int max_depth) then max_depth
          else Int.max (base_depth + 1) (Float.iround_up_exn wanted)
        in
        (depth, fixed_ms +. (marginal_ms *. Float.of_int depth), fit Fit_deeper_crossing)

(* A bounded validation loop can end with two non-monotone batch minima even though its latest
   observation is itself usable scale evidence. Never return to the earlier, possibly inflated
   target crossing in that case. Project from the deepest measured batch wall; at this scale the
   fixed synchronization term is already amortized, and flooring at the measured depth means a
   target-sized result is never made shallower because of jitter. *)
let depth_from_batch_wall_with_cap ~max_depth ~depth ~wall_ms =
  if (not (Float.is_finite wall_ms)) || not (Float.is_positive wall_ms) then (max_depth, Float.nan)
  else
    let wanted = Float.of_int depth *. queued_batch_ms /. wall_ms in
    let depth' =
      if Float.(wanted >= of_int max_depth) then max_depth
      else Int.max depth (Float.iround_up_exn wanted)
    in
    (depth', wall_ms *. Float.of_int depth' /. Float.of_int depth)

let deepest_batch_within_target ~observed =
  List.fold observed ~init:None ~f:(fun best ((d, wall_ms) as measured) ->
      if d < 2 || not Float.(wall_ms <= queued_batch_ms) then best
      else
        match best with
        | Some (d', w') when d' > d || (d' = d && Float.(w' <= wall_ms)) -> best
        | _ -> Some measured)

(* The wall bound on a depth the affine fits did not choose (gh-ocannl-1096). When calibration ends
   unresolved -- every fit refused, or the cap taken without a measurement there -- the depth it
   returns is a bet that the per-launch cost is negligible against a fixed synchronization cost the
   fits could not separate. The cap bounds that bet in launches, not in wall: a ~61 ms gfx1151
   candidate whose superlinear batches never fit settled at 2048 and spent 126 s per batch, 2016 s
   on one timing call.

   [observed] is every finite positive [(depth, wall)] minimum the calibration measured, the
   synchronized singles as depth 1. The fallback never goes deeper than the deepest depth measured
   within the batch target, and is depth 1 when none was. That is sound for any cost that grows with
   depth -- the true wall is monotone in depth and a measured wall bounds the true one -- and it is
   the only bound that is. The readings that left the fits unresolved cannot tell a host stall from
   a cost growing faster than linearly past a queue threshold, so any bound extrapolated past the
   measured depths through a per-launch cost is defeated by the second (Codex P1, rounds 1 and 2 on
   PR #846: the least [wall / depth] kept a threshold kernel's cheap single-launch ratio, and
   restricting its refutation to depths at or below its own was dodged by an over-target probe one
   rounding step above, at ~600 ms). A slow candidate therefore falls back to depth 1 -- measured
   exactly as [Isolated] measures it -- and a fast one whose deeper probes stalled keeps the deepest
   batch it measured within the target, still batching rather than turning isolated.

   Only ever shortens the depth; with no finite positive reading at all (a clock that resolved
   nothing) there is no evidence and the depth stands, as [queued_batch_depth_with_cap] batches such
   estimates at the cap. *)
let wall_bounded_fallback_depth ~observed depth =
  if List.is_empty observed then depth
  else Int.min depth (Option.value_map (deepest_batch_within_target ~observed) ~default:1 ~f:fst)

let rescue_target_fraction = 0.8

(* The rescue probe's depth (gh-ocannl-1098), when calibration settles at depth 1 for a candidate
   whose single launch owed it a batch. The shallowest over-target batch [(d, w)] projected linearly
   to 80% of the target (gh-ocannl-2061), at least 2 (depth 1 is the singles, already measured) and
   below [d]. When the projection permits it, the margin leaves room for shared-device noise:
   projecting to the full target chose depth 25 from 26 at 10.3 ms, and the rescue itself still
   measured over 10 ms. Only the shallowest over-target batch is consulted. Its per-launch average
   can guide the probe depth, but only the rescue's measured wall can admit the batch. [None] when
   no depth lies strictly between 1 and [d]. *)
let rescue_depth ~observed =
  let shallowest =
    List.fold observed ~init:None ~f:(fun acc (d, wall_ms) ->
        if d < 2 || Float.(wall_ms <= queued_batch_ms) then acc
        else
          match acc with
          | Some (d', w') when d' < d || (d' = d && Float.(w' <= wall_ms)) -> acc
          | _ -> Some (d, wall_ms))
  in
  Option.bind shallowest ~f:(fun (d, wall_ms) ->
      let rescue_target_ms = rescue_target_fraction *. queued_batch_ms in
      let projected = Float.of_int d *. rescue_target_ms /. wall_ms in
      let rescue = Int.max 2 (Int.of_float projected) in
      if rescue < d then Some rescue else None)

(* The search's test seams, per domain (the treatment [timing_call_observer] got, gh-ocannl-1263): a
   value set in one domain is what that domain's searches call, a search running in another domain
   neither reaches nor disturbs it, and a newly spawned domain starts with the default. Unlike the
   timing-call observers, a seam holds ONE value -- a later setting replaces it rather than chaining
   -- because several of them return or raise into the search. *)
module Seam = struct
  type 'a t = 'a Stdlib.Domain.DLS.key

  let make default : 'a t = Stdlib.Domain.DLS.new_key (fun () -> default)
  let get = Stdlib.Domain.DLS.get
  let set = Stdlib.Domain.DLS.set

  let with_value seam value body =
    let previous = get seam in
    set seam value;
    Exn.protect ~f:body ~finally:(fun () -> set seam previous)
end

(* Trace-only observers, per domain (gh-ocannl-1263): a search in another domain neither reaches nor
   disturbs this domain's observers, and observing changes nothing a search measures or ranks.
   Unlike a {!Seam}, observers compose, each installation calling the enclosing observer first. Each
   is contained on its own (gh-ocannl-2246): one that raises is reported on stderr and dropped for
   this event, and the observers after it still see the event. *)
module Observer = struct
  type 'a t = { key : ('a -> unit) Stdlib.Domain.DLS.key; what : string }

  (* [what] names the observer in the stderr report of one that raised. *)
  let make ~what = { key = Stdlib.Domain.DLS.new_key (fun () _ -> ()); what }
  let notify t event = Stdlib.Domain.DLS.get t.key event

  (* Returns the enclosing chain, for a caller that restores it. *)
  let chain t f =
    let enclosing = Stdlib.Domain.DLS.get t.key in
    let contained event =
      try f event
      with exn when not (Outcome.is_process_fatal exn) ->
        Stdio.eprintf "autotune: a %s observer raised (ignored): %s\n%!" t.what (Exn.to_string exn)
    in
    Stdlib.Domain.DLS.set t.key (fun event ->
        enclosing event;
        contained event);
    enclosing

  let install t f = ignore (chain t f : _ -> unit)

  let with_observer t f body =
    let enclosing = chain t f in
    Exn.protect ~f:body ~finally:(fun () -> Stdlib.Domain.DLS.set t.key enclosing)
end

(* gh-ocannl-1352: one search at a time, process-wide. The compile path a search drives was never
   made safe for two domains at once -- [Tnode]'s uid counter, [Low_level]'s analysis cache and
   pricing counter, [Context]'s print proxies, a device's constant buffer cache, Base hash tables
   throughout (the codegen census counters alone are per domain) -- so a second domain's search is
   refused, loudly and typed, rather than left to race them. The holder is a domain, and the nesting
   depth is per domain, so a search nested in its own domain's search ([Train.tune_placements]'s
   arms, a [?report] callback that tunes) proceeds, while one from any other domain is refused for
   as long as the holder's outermost search runs. *)
exception Concurrent_search of { holder : int; caller : int }

let () =
  Stdlib.Printexc.register_printer (function
    | Concurrent_search { holder; caller } ->
        Some
          (Printf.sprintf
             "Autotune.Concurrent_search: domain %d started a search while domain %d's is running; \
              searches run one at a time (gh-ocannl-1352)"
             caller holder)
    | _ -> None)

let search_holder : int option Stdlib.Atomic.t = Stdlib.Atomic.make None
let search_depth : int Stdlib.Domain.DLS.key = Stdlib.Domain.DLS.new_key (fun () -> 0)

let exclusive_search f =
  let depth = Stdlib.Domain.DLS.get search_depth in
  (if depth = 0 then
     let self = (Stdlib.Domain.self () :> int) in
     let rec acquire () =
       match Stdlib.Atomic.get search_holder with
       | Some holder -> raise (Concurrent_search { holder; caller = self })
       | None ->
           (* [None] is an immediate, so the physical comparison is the value's. *)
           if not (Stdlib.Atomic.compare_and_set search_holder None (Some self)) then acquire ()
     in
     acquire ());
  Stdlib.Domain.DLS.set search_depth (depth + 1);
  Exn.protect ~f ~finally:(fun () ->
      Stdlib.Domain.DLS.set search_depth depth;
      if depth = 0 then Stdlib.Atomic.set search_holder None)

(* Sibling fault-injection seam to [on_candidate_attempt], at a timing run's pre-dispatch validation
   rather than at a candidate's compile (gh-ocannl-564). Default no-op, no config key selects it.
   Needed because the causes this phase contains — an unsatisfied dependency, an out-of-range
   binding — belong to the lineage and the bindings, so a genuine one hits every candidate at once
   and cannot express "this one declined, the search went on". *)
let on_candidate_preflight : (string -> unit) Seam.t = Seam.make (fun _routine_name -> ())

(* Observation seam for the containment tests (gh-ocannl-898), fired with a routine's name exactly
   where a timing run's window yields an ADMITTED measurement — the moment the [candidates_timed]
   accounting grows, for the dispatched baseline and candidates alike — and with [timed_so_far], the
   search's own accounting value after this admission (what a report cut at this instant would state
   as [candidates_timed]). A preflight is upstream of that verdict: under the queued objective a
   preflighted run can still be refused (a contended window, a degenerate clock reading;
   gh-ocannl-855), so a fault-injection precondition of the form "this arm has timed N candidates"
   counted in preflights fires on an arm the report says timed nothing. The count is passed rather
   than left to the observer to re-derive, so such a precondition pins the tuner's number instead of
   maintaining a second counter that can drift from it (PR #593 P1). Default a no-op; no
   configuration selects it. *)
let on_candidate_timed : (string -> timed_so_far:int -> unit) Seam.t =
  Seam.make (fun _routine_name ~timed_so_far:_ -> ())

(* Fault-injection seam at the two post-admission callback boundaries (gh-ocannl-975). The measured
   candidate and incumbent times let a cleanup probe select an actual nonwinner, rather than
   guessing from attempt order. Default no-op; no configuration selects it. *)
let on_candidate_callback :
    ([ `Timed | `Calibration ] -> candidate_ms:float -> incumbent_ms:float -> unit) Seam.t =
  Seam.make (fun _ ~candidate_ms:_ ~incumbent_ms:_ -> ())

(* Measurement seam (gh-ocannl-1027): the one place a test can decide what an ADMITTED window
   measured. Without it, whether a search ever admits a candidate slower than its incumbent is a
   property of the machine's timings, so a regression about the nonwinner paths (gh-ocannl-975)
   could only re-roll the search and skip when every roll came out monotone. Called once per
   admitted timing window -- the dispatched baseline's and each candidate's -- by
   [apply_measurement_seam] below, before the admission gate that everything ranking or recording
   the time goes through. Default the identity; no configuration selects it. *)
let physical_measurement ~label:_ ~digest:_ ms = ms

let on_candidate_measured : (label:string -> digest:string -> float -> float) Seam.t =
  Seam.make physical_measurement

(* gh-ocannl-1527: whether an admitted window's reading is the window's own. A scripted measurement
   decides what a candidate measured after its window, so the window's physical samples say nothing
   about how it will rank, and a hopeless cut on them would drop candidates the script ranks. *)
let measurement_is_physical () = phys_equal (Seam.get on_candidate_measured) physical_measurement

(* Explicit test-only admission seam (gh-ocannl-1156). Scripted candidate measurements need their
   branches to run even when the host stalls every physical window. The [Cleared] scope clears the
   contention flag before candidate admission and, when a script is in force, the [unbatched] flag
   (gh-ocannl-1995): a calibration's verdict on load as much as contention is, since the probes of a
   batch near the target read over it on a shared device, and it refuses a window for what its
   reading would rank by, which the script replaces. With no script that reading is what ranks, so
   the window stays refused. Calibration, dispatch and invalid clock readings retain their ordinary
   rules. No configuration selects it. Production callers of [on_candidate_measured] still see only
   admitted windows. Restore the prior mode even on an injected failure, including when test scopes
   nest.

   [Forced] is the opposite scope (gh-ocannl-1517): it sets the contention flag on every window, so
   a test can drive the contention refusal's own accounting on any host, as [on_candidate_measured]
   drives the degenerate-reading one. Only the flag: a reading that is unreadable or unbatched keeps
   that cause, which [timing_admission] names first.

   Either scope acts on the reading [time_routine] returns as well as at admission
   ([scoped_window_contention], applied by both): a test that times a routine itself then reads the
   scope's verdict, as the search does, and a hatched claim over that reading can be driven through
   its bypass on a host that never contends (cc, under any load). Applying it twice is a no-op.
   Never on the call's [timing_call] record, which stays the instrument's physical account. *)
type test_window_contention = Physical | Cleared | Forced

let test_window_contention : test_window_contention Seam.t = Seam.make Physical
let with_uncontended_test_windows f = Seam.with_value test_window_contention Cleared f
let with_contended_test_windows f = Seam.with_value test_window_contention Forced f

(* The host-load signal a CPU backend's timing call reads around its window (gh-ocannl-1558), as a
   seam so a test supplies load evidence independently of its clock: a scripted quiet host admits a
   dispersed window, a scripted co-tenant refuses it, on any machine. Default {!Host_load.read}; no
   configuration selects another. *)
let host_load_reading : (unit -> Host_load.reading option) Seam.t = Seam.make Host_load.read

(* The scripted clock for an executed search (gh-ocannl-1558): applied by [time_routine] to every
   batch wall it measures -- warmup excluded -- given the batch's depth and a per-call ordinal
   counted from 0, so a test can make a real cc routine's windows dispersed and drive the ordinary
   admission path end to end. Default the identity; no configuration selects another. *)
let on_batch_wall : (depth:int -> ordinal:int -> float -> float) Seam.t =
  Seam.make (fun ~depth:_ ~ordinal:_ wall -> wall)

(* The test scope's flags on a reading; idempotent, applied by [time_routine] and at admission. *)
let scoped_window_contention timing_result =
  match Seam.get test_window_contention with
  | Physical -> timing_result
  | Cleared ->
      {
        timing_result with
        contended = false;
        unbatched = timing_result.unbatched && measurement_is_physical ();
      }
  | Forced -> { timing_result with contended = true }

(* Unless the test-only scope above is active, only an admitted window reaches the seam; its result
   then passes the same [admitted_timing_ms] gate as a real reading, so a value that gate refuses
   (zero, negative, NaN, infinite) refuses the window exactly as a degenerate clock reading would --
   through the caller's ordinary refusal path, with nothing raised outside the search's cleanup
   boundaries. *)
let apply_measurement_seam ~label ~digest timing_result =
  let timing_result = scoped_window_contention timing_result in
  match admitted_timing_ms timing_result with
  | None -> timing_result
  | Some ms -> { timing_result with ms = Seam.get on_candidate_measured ~label ~digest ms }

(* Trace-only observation of every timing call (gh-ocannl-1263). Default a no-op; no configuration
   selects it. A search's own accounting goes through [time_routine]'s per-call [on_call] instead,
   so it never depends on who else observes. *)
let timing_call_observer : timing_call Observer.t = Observer.make ~what:"timing-call"

(* gh-ocannl-2246: a timing call whose record was published returns its reading, so it never also
   reaches the raised-call observers below. *)
let install_timing_call_observer f = Observer.install timing_call_observer f
let with_timing_call_observer f body = Observer.with_observer timing_call_observer f body

(* The call's own exception is the one that propagates, past every observer. *)
let timing_call_raised_observer : timing_call_raised Observer.t =
  Observer.make ~what:"raised-timing-call"

let install_timing_call_raised_observer f = Observer.install timing_call_raised_observer f

let with_timing_call_raised_observer f body =
  Observer.with_observer timing_call_raised_observer f body

(* Reports [exn] as it leaves a tagged call, unwrapping the phase tag [Outcome.tag] put on it; the
   caller re-raises it, with its backtrace, to the boundary that classifies it. *)
let report_timing_call_raised ~label ~search_phase ~timing_phase ~calibration ~finals exn =
  let raised_phase, raised_exn =
    match exn with
    | Outcome.Raised_at (phase, inner, _) -> (Some phase, inner)
    | Outcome.Cause_at (phase, _) -> (Some phase, exn)
    | _ -> (None, exn)
  in
  Observer.notify timing_call_raised_observer
    {
      raised_label = label;
      raised_search_phase = search_phase;
      raised_phase;
      raised_exn;
      raised_timing_phase = timing_phase;
      raised_calibration = calibration;
      raised_finals = finals;
    }

(* Trace-only, per domain, composed like [timing_call_observer]. *)
let compile_observer : compile_record Observer.t = Observer.make ~what:"compile"
let install_compile_observer f = Observer.install compile_observer f

(* Immutable result of Stage 1 (depth calibration): replaces the nested result tuple and
   [no_supported_batch] ref while keeping [cal_*]-prefixed fields distinct from [batch_decision]. *)
type calibration_outcome = {
  cal_depth : int;
  cal_estimated_wall_ms : float option;
  cal_singles : timing_sample list;
  cal_settle : batch_settle;
  cal_bounded_from : int option;
  cal_fallback_from : int option;
  cal_rescue : (int * float) option;
  cal_no_supported_batch : bool;
}

let unadjusted_calibration ?estimated_wall_ms ~singles ~settle depth =
  {
    cal_depth = depth;
    cal_estimated_wall_ms = estimated_wall_ms;
    cal_singles = singles;
    cal_settle = settle;
    cal_bounded_from = None;
    cal_fallback_from = None;
    cal_rescue = None;
    cal_no_supported_batch = false;
  }

let log_capped_depth_shortfall ~queue_depth_cap cal =
  Option.iter cal.cal_estimated_wall_ms ~f:(fun estimated_wall_ms ->
      if cal.cal_depth = queue_depth_cap then
        if Float.is_finite estimated_wall_ms && Float.is_positive estimated_wall_ms then (
          if Float.(estimated_wall_ms < queued_batch_ms) then
            logf
              "queued batch capped at depth %d: estimated wall %.4f ms, %.4f ms short of the %.1f \
               ms target"
              cal.cal_depth estimated_wall_ms
              (queued_batch_ms -. estimated_wall_ms)
              queued_batch_ms)
        else
          logf
            "queued batch capped at depth %d: batch wall estimate is unresolved, so the shortfall \
             from the %.1f ms target cannot be quantified"
            cal.cal_depth queued_batch_ms)

(* Read host load only when the dispersion policy consults it (gh-ocannl-1558). *)
let read_host_load = function
  | Refuse_dispersed -> None
  | Attribute_dispersion -> Seam.get host_load_reading ()

(* gh-ocannl-1558, gh-ocannl-1640: the attribution of a dispersed window. For a dispersed window
   shorter than [Host_load.min_span_s] the second reading waits out the remainder, so the
   tick-sampled busy counter covers a span it can resolve; the process is idle meanwhile, so the
   wait measures the co-tenant and not this routine. Every foreign CPU-second of the padded span is
   then charged to the window itself (worst case, [~window_s]): the padding can add evidence, never
   dilute a co-tenant that ran only during the window. *)
let attribute_window_host_load ~dispersion ~(load_before : Host_load.reading option) ~depth
    ~window_samples (result : timing_result) =
  let host_load_detail =
    match dispersion with
    | Refuse_dispersed -> None
    | Attribute_dispersion ->
        let padded, detail =
          match load_before with
          | None -> (false, Host_load.unavailable_detail)
          | Some before -> (
              let after, window_s =
                match read_host_load dispersion with
                | Some after
                  when result.dispersed
                       && Float.(after.wall_s -. before.wall_s < Host_load.min_span_s) ->
                    let window_s = after.wall_s -. before.wall_s in
                    Unix.sleepf (Host_load.min_span_s -. window_s);
                    (read_host_load dispersion, Some window_s)
                | after -> (after, None)
              in
              let padded = Option.is_some window_s in
              match after with
              | None -> (padded, Host_load.unavailable_detail)
              | Some after -> (padded, Host_load.classify_detail ?window_s ~before ~after ()))
        in
        Some (padded, detail)
  in
  let host_load = Option.map host_load_detail ~f:(fun (_, d) -> d.Host_load.verdict) in
  let result =
    match host_load with
    | None -> result
    | Some verdict ->
        let attributed = attribute_dispersion verdict result in
        (if result.dispersed then
           match verdict with
           | Quiet foreign when not attributed.contended ->
               logf
                 "admitted a dispersed window (spread %.2fx, foreign load %.2f cores): the \
                  routine's own variance, not a co-tenant (gh-ocannl-1558)"
                 result.spread foreign
           | Cotenant foreign ->
               logf
                 "a dispersed window (spread %.2fx) under a co-tenant (foreign load %.2f cores): \
                  refused as host contention"
                 result.spread foreign
           | Quiet _ | Unavailable -> ());
        attributed
  in
  (match host_load_detail with
  | Some (padded, detail) when log_host_load_enabled () ->
      let spread_str =
        if Float.is_finite result.spread then Printf.sprintf "%.2f" result.spread else "none"
      in
      Stdio.eprintf
        "autotune-host-load: %s padded=%b dispersed=%b spread=%s depth=%d samples=%d admission=%s\n\
         %!"
        (Host_load.format_detail detail) padded result.dispersed spread_str depth window_samples
        (batch_admission_name (timing_admission result))
  | _ -> ());
  (result, host_load)

(* Mutable probe state shared across one calibration call, kept private with [cs_*]-prefixed fields
   so it never shadows [batch_decision] or [calibration_probe]. *)
type calibration_state = {
  cs_queue_depth_cap : int;
  cs_batch : int -> float;
  mutable cs_observed : (int * float) list;
      (* Every finite positive batch minimum the calibration measured, as [(depth, wall)]: the
         evidence that bounds an unresolved calibration's fallback depth. *)
  mutable cs_probe_wall_ms : float;
      (* The probes' summed wall, against [queue_calibration_wall_ms]. Only finite positive readings
         are charged: a clock that resolved nothing spends no measurable wall, and must not end a
         probe on a NaN comparison. *)
  mutable cs_probes_started : int;
  mutable cs_probes_ended : calibration_probe list;
  mutable cs_last_fit : affine_fit option;
      (* The decision metadata a [timing_call] record reports (gh-ocannl-1199): the latest affine
         fit and the validation probes a fit wanting the unmeasured cap directed
         (gh-ocannl-1144). *)
  mutable cs_cap_directed_probes : int;
  mutable cs_deepest_probed : int;
      (* The deepest batch any probe dispatched, the synchronized singles as depth 1: what
         [queue_depth_projection_factor] multiplies. Every probe counts, whatever it read: a clock
         that resolved nothing still dispatched its provisional probe at the cap, which the bound
         must not shorten. *)
}

let make_calibration_state ~queue_depth_cap ~batch =
  {
    cs_queue_depth_cap = queue_depth_cap;
    cs_batch = batch;
    cs_observed = [];
    cs_probe_wall_ms = 0.;
    cs_probes_started = 0;
    cs_probes_ended = [];
    cs_last_fit = None;
    cs_cap_directed_probes = 0;
    cs_deepest_probed = 1;
  }

let observe_calibration_batch state ~depth wall_ms =
  if Float.is_finite wall_ms && Float.is_positive wall_ms then
    state.cs_observed <- (depth, wall_ms) :: state.cs_observed

let refine_calibration_depth state ~keep_depth2_base ~base_depth ~base_ms ~probe_depth ~probe_ms =
  let depth, wall_ms, fit =
    fit_queued_batch_depth_between_with_cap ~keep_depth2_base ~max_depth:state.cs_queue_depth_cap
      ~base_depth ~base_ms ~probe_depth ~probe_ms
  in
  state.cs_last_fit <- Some fit;
  (depth, wall_ms)

(* The last of [queue_calibration_max_probes] is kept for the rescue, which checks no budget. *)
let probe_budget_spent state =
  Float.(state.cs_probe_wall_ms >= queue_calibration_wall_ms)
  || state.cs_probes_started >= queue_calibration_max_probes - 1

let probe_batch state ~role depth =
  state.cs_probes_started <- state.cs_probes_started + 1;
  state.cs_deepest_probed <- Int.max state.cs_deepest_probed depth;
  let best_ms = ref Float.infinity and runs = ref 0 and wall_ms = ref 0. in
  while
    !runs < queue_batch_probe_runs
    && (!runs < queue_batch_probe_min_runs || Float.(!wall_ms < queue_batch_probe_wall_ms))
  do
    let wall = state.cs_batch depth in
    best_ms := Float.min !best_ms wall;
    if Float.is_finite wall && Float.is_positive wall then wall_ms := !wall_ms +. wall;
    Int.incr runs
  done;
  state.cs_probe_wall_ms <- state.cs_probe_wall_ms +. !wall_ms;
  observe_calibration_batch state ~depth !best_ms;
  let probe = { role; depth; runs = !runs; wall_ms = !wall_ms; min_ms = !best_ms } in
  state.cs_probes_ended <- probe :: state.cs_probes_ended;
  probe

let confirm_interpolated state ~keep_depth2_base depth ~upper_depth ~upper_ms =
  if probe_budget_spent state then (depth, Float.nan, Budget_exhausted)
  else
    let measured = probe_batch state ~role:Crossing_probe depth in
    let confirmed_depth, confirmed_wall_ms =
      refine_calibration_depth state ~keep_depth2_base ~base_depth:depth ~base_ms:measured.min_ms
        ~probe_depth:upper_depth ~probe_ms:upper_ms
    in
    if confirmed_depth = depth then (depth, measured.min_ms, Measured_batch)
    else if Float.is_finite confirmed_wall_ms && confirmed_depth > upper_depth then
      (* A resolved fit can project past the upper batch: a fixed-dominated pair targets a batch of
         marginal work, far deeper than either point (Codex P1, round 2 on PR #847). That depth is
         unmeasured and beyond every measured one, where a queue cost may jump, and nothing would
         check it -- neither the wall budget nor the fallback. Stay with the measured upper batch
         instead. *)
      (upper_depth, upper_ms, Measured_batch)
    else if Float.is_finite confirmed_wall_ms then
      (confirmed_depth, confirmed_wall_ms, Affine_projection)
    else if
      Float.(
        upper_ms >= queued_batch_ms
        && upper_ms < contention_ratio *. queued_batch_ms
        && upper_ms >= measured.min_ms)
      && Option.exists state.cs_last_fit ~f:(fun f -> Poly.equal f.verdict Fit_negative_fixed)
      && Float.(
           upper_ms /. Float.of_int upper_depth
           <= contention_ratio *. (measured.min_ms /. Float.of_int depth))
    then
      (* A mild boost-clock step between two nearby depths can make [fixed_ms] exceed
         [fixed_fit_noise_fraction] ([Fit_negative_fixed]). Because the slope is strictly
         superlinear and within [contention_ratio] per launch, the upper target-sized batch is not
         fixed-overhead dominated (gh-ocannl-2376). *)
      if Float.(measured.min_ms >= queued_batch_ms) then (depth, measured.min_ms, Measured_batch)
      else (upper_depth, upper_ms, Measured_batch)
    else if Float.(upper_ms >= queued_batch_ms && upper_ms >= measured.min_ms) then
      (state.cs_queue_depth_cap, Float.nan, Cap_unresolved)
    else
      let depth, wall_ms =
        depth_from_batch_wall_with_cap ~max_depth:state.cs_queue_depth_cap ~depth:upper_depth
          ~wall_ms:upper_ms
      in
      (depth, wall_ms, Wall_scaled)

(* A resolved pair whose target crossing is shallower than the batch it was measured against
   (gh-ocannl-1098): sample the crossing and fit it against the shallowest measured batch above it,
   exactly as an interpolation inside a bracket is checked. Depth 1 needs no probe -- the
   synchronized singles are its measurement. *)
let settle_shallower state ~keep_depth2_base ~single_ms depth ~upper_depth ~upper_ms =
  if depth = 1 then (1, single_ms, Measured_batch)
  else confirm_interpolated state ~keep_depth2_base depth ~upper_depth ~upper_ms

let rec confirm_or_scale state ?(retry_stall = true) ~keep_depth2_base ~single_ms ~base_resolved
    depth wall_ms =
  if depth = state.cs_queue_depth_cap then
    (* The cap itself cannot provide a depth-separated confirmation. Its directly measured wall is
       still the best scale evidence; repeating the same depth only spends another queue and can
       replace that observation with [nan] on noise. *)
    (depth, wall_ms, Cap_measured)
  else if probe_budget_spent state then (depth, Float.nan, Budget_exhausted)
  else
    let confirmation_depth = Int.min state.cs_queue_depth_cap (depth + Int.max 1 (depth / 4)) in
    let confirmation =
      probe_batch state
        ~role:(if retry_stall then Confirmation_probe else Stall_retry_probe)
        confirmation_depth
    in
    let confirmed_depth, confirmed_wall_ms =
      refine_calibration_depth state ~keep_depth2_base ~base_depth:depth ~base_ms:wall_ms
        ~probe_depth:confirmation_depth ~probe_ms:confirmation.min_ms
    in
    if confirmed_depth = depth then (depth, wall_ms, Measured_batch)
    else if confirmed_depth < depth && Float.is_finite confirmed_wall_ms then
      settle_shallower state ~keep_depth2_base ~single_ms confirmed_depth ~upper_depth:depth
        ~upper_ms:wall_ms
    else if
      Float.is_nan confirmed_wall_ms
      && Float.(confirmation.min_ms >= queued_batch_ms && confirmation.min_ms >= wall_ms)
    then
      if retry_stall && Float.(confirmation.min_ms > wall_ms * contention_ratio) then
        (* This confirmation is itself a contention outlier against the supported target-sized base.
           Retry the same depth once: jumping straight to the cap would inflate the timed batch and
           its 2x refusal threshold precisely when calibration observed the stall that rule is meant
           to reject. *)
        confirm_or_scale state ~retry_stall:false ~keep_depth2_base ~single_ms ~base_resolved depth
          wall_ms
      else if
        base_resolved
        && Float.(
             wall_ms < contention_ratio *. queued_batch_ms
             && confirmation.min_ms <= wall_ms *. contention_ratio)
        && Option.exists state.cs_last_fit ~f:(fun f -> Poly.equal f.verdict Fit_negative_fixed)
      then
        (* A +25% confirmation step amplifies a 4-15% per-launch boost-clock settle by 5-6x into a
           negative fitted intercept ([Fit_negative_fixed]). Because the slope is strictly
           superlinear and [confirmation.min_ms] stays within [contention_ratio] of [wall_ms], the
           confirmation rules out fixed-overhead dominance on the already-resolved target-sized base
           rather than indicating an unresolved queue cliff (gh-ocannl-2376). *)
        (depth, wall_ms, Measured_batch)
      else (state.cs_queue_depth_cap, Float.nan, Cap_unresolved)
    else
      let depth, wall_ms =
        depth_from_batch_wall_with_cap ~max_depth:state.cs_queue_depth_cap ~depth:confirmation_depth
          ~wall_ms:confirmation.min_ms
      in
      (depth, wall_ms, Wall_scaled)

let rec validate_depth state ~keep_depth2_base ~single_ms probes_left base_depth base_ms depth
    estimated_wall_ms =
  if depth = state.cs_queue_depth_cap && state.cs_deepest_probed = state.cs_queue_depth_cap then
    (depth, estimated_wall_ms, Cap_measured)
  else if probe_budget_spent state then (depth, Float.nan, Budget_exhausted)
  else
    (* A fit wanting the cap is not evidence at the cap (gh-ocannl-1144). Walk there through
       measured doublings while validation probes remain, including when the provisional pair
       already projects to the cap. Each probe spends the same wall and count budgets as every other
       validation. *)
    let depth =
      if depth = state.cs_queue_depth_cap then (
        state.cs_cap_directed_probes <- state.cs_cap_directed_probes + 1;
        Int.min state.cs_queue_depth_cap (queue_depth_projection_factor * state.cs_deepest_probed))
      else depth
    in
    let validation = probe_batch state ~role:Validation_probe depth in
    let next_depth, next_wall_ms =
      refine_calibration_depth state ~keep_depth2_base ~base_depth ~base_ms ~probe_depth:depth
        ~probe_ms:validation.min_ms
    in
    if next_depth = base_depth then
      (* A valid pair can confirm its earlier, already-target-sized observation. Stop there: probing
         that shallower depth again would reverse the refinement order and can oscillate until
         unrelated noise forces the cap. *)
      (base_depth, base_ms, Measured_batch)
    else if Float.(base_ms < queued_batch_ms && validation.min_ms >= queued_batch_ms) then
      if next_depth < depth then
        (* The measured pair brackets the target. Interpolate inside that bracket before confirming:
           retaining an overshooting validation would turn a well-resolved 10 ms target into a 20 ms
           batch and blunt the 2x rule. *)
        if probes_left <= 1 then
          confirm_interpolated state ~keep_depth2_base next_depth ~upper_depth:depth
            ~upper_ms:validation.min_ms
        else
          validate_depth state ~keep_depth2_base ~single_ms (probes_left - 1) base_depth base_ms
            next_depth next_wall_ms
      else
        confirm_or_scale state ~keep_depth2_base ~single_ms
          ~base_resolved:(Float.is_finite next_wall_ms) depth validation.min_ms
    else if next_depth < depth && Float.is_finite next_wall_ms then
      (* Past the bracket, so the base is itself over the target and the resolved pair puts the
         crossing below the validation, possibly below the base too. Probing it against the deeper
         point would reverse the pair's order and read as unresolved, doubling back up
         (gh-ocannl-1098). *)
      if next_depth < base_depth then
        settle_shallower state ~keep_depth2_base ~single_ms next_depth ~upper_depth:base_depth
          ~upper_ms:base_ms
      else
        settle_shallower state ~keep_depth2_base ~single_ms next_depth ~upper_depth:depth
          ~upper_ms:validation.min_ms
    else if
      next_depth = state.cs_queue_depth_cap && depth < state.cs_queue_depth_cap && probes_left > 1
    then
      validate_depth state ~keep_depth2_base ~single_ms (probes_left - 1) depth validation.min_ms
        next_depth next_wall_ms
    else if next_depth = state.cs_queue_depth_cap then
      if
        Float.is_nan next_wall_ms
        && Float.(validation.min_ms >= queued_batch_ms && validation.min_ms >= base_ms)
      then (state.cs_queue_depth_cap, Float.nan, Cap_unresolved)
      else if Float.is_nan next_wall_ms then
        let depth, wall_ms =
          depth_from_batch_wall_with_cap ~max_depth:state.cs_queue_depth_cap ~depth
            ~wall_ms:validation.min_ms
        in
        (depth, wall_ms, Wall_scaled)
      else (next_depth, next_wall_ms, Affine_projection)
    else if probes_left <= 1 && Float.is_nan next_wall_ms then
      (* Do not fall back to the earlier target crossing: it may be the inflated window this
         validation was meant to expose. Scale from the deepest measured batch when it is
         non-monotone; a monotone, fixed-dominated pair still binds at the cap. *)
      if Float.(validation.min_ms >= queued_batch_ms && validation.min_ms >= base_ms) then
        (state.cs_queue_depth_cap, Float.nan, Cap_unresolved)
      else
        let depth, wall_ms =
          depth_from_batch_wall_with_cap ~max_depth:state.cs_queue_depth_cap ~depth
            ~wall_ms:validation.min_ms
        in
        (depth, wall_ms, Wall_scaled)
    else if probes_left <= 1 then
      (* Keep the latest supported affine projection after the bounded validation loop. Jumping to
         the cap here would turn a noisy near-target probe into a 20--30 ms batch whose 2x
         contention threshold no longer catches the fixed host stall this policy exists to
         detect. *)
      (next_depth, next_wall_ms, Affine_projection)
    else
      validate_depth state ~keep_depth2_base ~single_ms (probes_left - 1) depth validation.min_ms
        next_depth next_wall_ms

(* gh-ocannl-1527: the cut of a hopeless window, against the reading the caller ranks it by, at the
   caller's ratio (gh-ocannl-1697). *)
let hopeless_predicate ~hopeless_against ~ratio ?at_least_ms () =
  Option.map hopeless_against ~f:(fun reference_ms samples ->
      hopeless_window ~ratio ?at_least_ms ~reference_ms samples)

(* gh-ocannl-1666: the admitted early end of a bounded window ({!window_bounded}). *)
let bounded_predicate ~window_bound_ms ?at_least_ms () =
  Option.map window_bound_ms ~f:(fun bound_ms samples ->
      window_bounded ?at_least_ms ~bound_ms samples)

(* Stage 1: calibrate batch depth. [cal_singles] is the calibration's window of synchronized single
   launches, kept rather than reduced to its minimum: they are depth-1 batches, sampled under the
   timed loop's own stopping rule, so when the depth settles at 1 they are the timed window's first
   samples. *)
let calibrate_depth state ~timing ~prior_depth ~hopeless ~bounded =
  match timing with
  | Isolated -> unadjusted_calibration ~singles:[] ~settle:Isolated_objective 1
  | Queued ->
      let singles =
        sample_window ~repeats:queue_calibration_runs ?hopeless ?bounded
          ~sample:(fun () ->
            let wall = state.cs_batch 1 in
            { per_launch_ms = wall; contention_ms = wall })
          ()
      in
      let single_estimate = window_result singles in
      observe_calibration_batch state ~depth:1 single_estimate.ms;
      if state.cs_queue_depth_cap <> max_queue_depth then
        (* The affine refinement repairs the CUDA/HIP dispatch-scale defect in gh-ocannl-892.
           Preserve the historical single-estimate policy on cc and Metal: Metal's measured depth is
           already below the old cap, while extra probes and a deeper timed queue on cc multiplied
           the repository's CPU autotune-suite wall past its CI ceiling. *)
        unadjusted_calibration ~singles ~settle:Single_estimate
          (queued_batch_depth_with_cap ~max_depth:state.cs_queue_depth_cap single_estimate)
      else if Float.(single_estimate.ms >= slow_singles_ratio *. queued_batch_ms) then
        (* gh-ocannl-1627: singles this far over the target settle at depth 1 whatever a depth-2
           probe reads, short of a fixed synchronization term of at least the target
           ({!slow_singles_ratio}); their window is the reading, as at every depth-1 settle. *)
        unadjusted_calibration ~estimated_wall_ms:single_estimate.ms ~singles
          ~settle:Singles_far_over_target 1
      else if prior_depth_agrees ~prior_depth single_estimate then
        (* gh-ocannl-1697: the caller's settled depth, which the singles agree with
           ({!prior_depth_agrees}), taken without the probes. At depth 1 the singles are the
           reading, as at every depth-1 settle; deeper, the window below is a fresh one at that
           depth, and the per-launch estimate is the singles'. *)
        let depth = Int.min state.cs_queue_depth_cap (Option.value_exn prior_depth) in
        unadjusted_calibration
          ~estimated_wall_ms:(single_estimate.ms *. Float.of_int depth)
          ~singles ~settle:Prior_depth depth
      else
        let provisional_depth =
          queued_batch_depth_with_cap ~max_depth:state.cs_queue_depth_cap single_estimate
        in
        let keep_depth2_base = provisional_depth > 1 in
        (* Depth 1 is probed at depth 2 before it is retained: a genuinely slow routine's affine
           pair confirms depth 1, while an inflated synchronized-single window enters the same retry
           path as every other suspect target crossing. *)
        let probe_depth = Int.max 2 provisional_depth in
        (* A synchronized single dispatch includes the round trip queueing is meant to amortize, so
           its estimate safely seeds a probe but is not the batch's steady-state per-launch cost. On
           HIP's STREAM kernels it selected 105--209 launches whose actual batch wall was only
           1.3--2.6 ms. Measure that provisional queue and split its wall into fixed synchronization
           and marginal launch costs; their affine model selects the depth whose whole batch reaches
           the target even when the provisional depth is shallow. Budget the probe on batch wall
           rather than per-launch time: it is calibration, not a candidate measurement, and need not
           spend 64 whole batches to learn the scale. *)
        let probe = probe_batch state ~role:Provisional_probe probe_depth in
        let depth, estimated_batch_wall_ms =
          (* [probe_depth] is at least 2, so this is the affine pair of the synchronized singles
             (depth 1) and the probe, recorded. *)
          refine_calibration_depth state ~keep_depth2_base:false ~base_depth:1
            ~base_ms:single_estimate.ms ~probe_depth ~probe_ms:probe.min_ms
        in
        let single_ms = single_estimate.ms in
        let depth, estimated_batch_wall_ms, settle =
          if provisional_depth = 1 && depth = 1 then (1, single_ms, Singles_reach_target)
          else if Float.(probe.min_ms >= queued_batch_ms) && depth < probe_depth then
            validate_depth state ~keep_depth2_base ~single_ms max_depth_validation_probes 1
              single_ms depth estimated_batch_wall_ms
          else if depth = probe_depth && Float.(probe.min_ms >= queued_batch_ms) then
            confirm_or_scale state ~keep_depth2_base ~single_ms
              ~base_resolved:(Float.is_finite estimated_batch_wall_ms)
              probe_depth probe.min_ms
          else
            validate_depth state ~keep_depth2_base ~single_ms max_depth_validation_probes
              probe_depth probe.min_ms depth estimated_batch_wall_ms
        in
        (* Every exit above, bounded at once rather than branch by branch (gh-ocannl-1100): no
           settle goes past [queue_depth_projection_factor] times the deepest probe. The wall
           estimate keeps its per-launch share; an unresolved one stays unresolved, for the stricter
           fallback below. *)
        let bounded_from = depth in
        let depth, estimated_batch_wall_ms =
          let bound = queue_depth_projection_factor * state.cs_deepest_probed in
          if depth <= bound then (depth, estimated_batch_wall_ms)
          else (
            logf
              "queued batch depth %d projected past the deepest calibration probe (%d): settled at \
               %d"
              depth state.cs_deepest_probed bound;
            (bound, estimated_batch_wall_ms *. Float.of_int bound /. Float.of_int depth))
        in
        (* An unresolved outcome is the only one whose depth no measured wall or fit supports; every
           resolved one carries its own wall estimate. *)
        let fallback_from = depth in
        let depth =
          if Float.is_nan estimated_batch_wall_ms then
            wall_bounded_fallback_depth ~observed:state.cs_observed depth
          else depth
        in
        (* What the two bounds changed, for the trace: the depth each started from, when it
           moved. *)
        let bounded_from = Option.some_if (fallback_from < bounded_from) bounded_from
        and fallback_from = Option.some_if (depth < fallback_from) fallback_from in
        (* When the single launch owed a batch, a depth-1 settle would rank the isolated objective
           (Codex P1, round 3 on PR #846). A resolved fit can contradict the singles just as an
           unresolved fallback can. Before refusing, the rescue tries a shallower batch where a
           kernel with a queue threshold may still be timed and cached. A missed rescue can still
           use a batch measured within the target before a fit projected to depth 1. Prefer the
           rescue's fresh measurement at the reduced scale after such a fit. If calibration still
           has no batch, [unbatched] names what was measured: host load stalling every probe can
           look like a genuine queue threshold. *)
        let depth, estimated_batch_wall_ms, rescue =
          if depth = 1 && provisional_depth > 1 then
            match rescue_depth ~observed:state.cs_observed with
            | None -> (depth, estimated_batch_wall_ms, None)
            | Some rescue -> (
                (* The reserved rescue probe still has to measure a batch within the original
                   target. The projection only selects the depth to try. *)
                let measured = probe_batch state ~role:Rescue_probe rescue in
                let probed = Some (rescue, measured.min_ms) in
                if
                  Float.is_finite measured.min_ms && Float.is_positive measured.min_ms
                  && Float.(measured.min_ms <= queued_batch_ms)
                then (rescue, measured.min_ms, probed)
                else
                  match deepest_batch_within_target ~observed:state.cs_observed with
                  | Some (depth, wall_ms) -> (depth, wall_ms, probed)
                  | None -> (depth, estimated_batch_wall_ms, probed))
          else (depth, estimated_batch_wall_ms, None)
        in
        {
          cal_depth = depth;
          cal_estimated_wall_ms = Some estimated_batch_wall_ms;
          cal_singles = singles;
          cal_settle = settle;
          cal_bounded_from = bounded_from;
          cal_fallback_from = fallback_from;
          cal_rescue = rescue;
          cal_no_supported_batch = depth = 1 && provisional_depth > 1;
        }

(* Immutable result of Stage 2 (timed window + optional contention retry). *)
type timed_window_outcome = {
  tw_result : timing_result;
  tw_window : timed_window;
  tw_discarded_window : timed_window option;
  tw_retried : bool;
  tw_load_before : Host_load.reading option;
}

(* Stage 2: time the calibrated window, resuming depth-1 singles and optionally retrying once on
   queued contention.

   The calibration's own contention verdict is not consulted (gh-ocannl-888): it judged single
   dispatches, and the window that gets judged for refusal is the batch below.

   At depth 1 that batch IS a synchronized single, so the calibration has already sampled the very
   quantity the timed loop would measure, under the same stopping rule -- which is also exactly what
   [Isolated] measures: a warmup, then a min-of-N over single launches. Timing a fresh depth-1
   window re-measured it, and on a search dominated by candidates slower than the batch target that
   repeat was a large share of the session's wall (gh-ocannl-1074: 215 of 220 calls of a gfx1151
   gpt2_mini search settled at depth 1). So the window resumes from the singles, topping up only as
   far as the caller's [repeats] floor asks beyond the calibration's, and the resumed window is
   judged for contention whole, exactly as a fresh one would be. At any other depth the singles are
   a different quantity from the batch and are left out.

   What reuse gives up is independence between the depth decision and the reading (Codex P2, round 1
   on PR #839): depth 1 is chosen because these singles' minimum reached the batch target, so a
   depth-1 reading cannot fall below the target the way an independent window's could. That
   conditioning moves a reading only for a candidate whose min-of-16 straddles the target, and only
   by less than that minimum's own spread -- the band in which an independent window's ordering was
   already decided by jitter. The reading has a larger discontinuity at the same place anyway: a
   candidate whose minimum falls just short settles at depth 2 and reads the batched, amortized
   cost. The candidates reuse exists for sit far above the target (55-70 ms gpt2_mini steps against
   10 ms), where the condition holds with or without the conditioning. *)
let time_calibrated_window ~batch ~depth ~singles ~repeats ~hopeless ~bounded ~timing
    ~retry_contended ~on_retry ~dispersion ~load_before ~no_supported_batch =
  let time_window reused =
    let timed_wall_ms = ref (List.fold reused ~init:0. ~f:(fun total s -> total +. s.contention_ms))
    and timed_batches = ref (List.length reused)
    and timed_walls = ref (List.rev_map reused ~f:(fun s -> s.contention_ms)) in
    let result =
      window_result
      @@ sample_window ~prior:reused ?hopeless ?bounded ~repeats
           ~sample:(fun () ->
             let wall = batch depth in
             timed_wall_ms := !timed_wall_ms +. wall;
             timed_walls := wall :: !timed_walls;
             Int.incr timed_batches;
             { per_launch_ms = wall /. Float.of_int depth; contention_ms = wall })
           ()
    in
    let median_wall_ms = if List.is_empty !timed_walls then 0. else median_float !timed_walls in
    ( result,
      {
        samples = !timed_batches;
        reused = List.length reused;
        wall_ms = !timed_wall_ms;
        median_wall_ms;
        spread = result.spread;
      } )
  in
  let reused = if depth = 1 then singles else [] in
  let load_before = if List.is_empty reused then read_host_load dispersion else load_before in
  let first, discarded = time_window reused in
  let retried =
    retry_contended && Poly.equal timing Queued && first.contended && Float.is_finite first.ms
    && Float.is_positive first.ms
  in
  let result, window, discarded_window, load_before =
    if retried then (
      (* Keep the depth and the 2x-majority rule. A fresh independent window can outlast a transient
         Metal scheduler burst; mixing windows would instead dilute its refusal evidence. Depth-1
         retries must likewise dispatch fresh singles rather than resume the refused ones. *)
      logf "queued timing retry: contention refused the first window (%d samples)" first.samples;
      on_retry ();
      (* A fresh window gets fresh load evidence: the refused one's must not vouch for it. *)
      let load_before = read_host_load dispersion in
      let result, window = time_window [] in
      (result, window, Some discarded, load_before))
    else (first, discarded, None, load_before)
  in
  let result =
    if no_supported_batch then (
      logf
        "queued timing refused: every batched calibration probe read over the %.1f ms target, so \
         only an isolated depth-1 reading was left"
        queued_batch_ms;
      { result with unbatched = true })
    else result
  in
  {
    tw_result = result;
    tw_window = window;
    tw_discarded_window = discarded_window;
    tw_retried = retried;
    tw_load_before = load_before;
  }

(* The end of Stage 1 as observers read it: the decision metadata and the probes. [phase] is the
   caller's to fill. *)
let completed_calibration ~timing ~state ~cal =
  {
    completed_decision =
      {
        phase = None;
        timing;
        depth = cal.cal_depth;
        cap = state.cs_queue_depth_cap;
        target_ms = queued_batch_ms;
        estimated_wall_ms = cal.cal_estimated_wall_ms;
        settle = cal.cal_settle;
        fit = state.cs_last_fit;
        cap_directed_probes = state.cs_cap_directed_probes;
        bounded_from = cal.cal_bounded_from;
        fallback_from = cal.cal_fallback_from;
        rescue = cal.cal_rescue;
        probes = state.cs_probes_started;
        probe_wall_ms = state.cs_probe_wall_ms;
        budget_spent = probe_budget_spent state;
      };
    completed_probes = List.rev state.cs_probes_ended;
  }

(* Stage 4: assemble the timing-call trace record, deriving calibration launches from singles plus
   completed probes. Caller-owned metadata ([phase], [tagged], and [timing_phase]) is filled by the
   caller before publication. *)
let assemble_timing_call ~cal ~completed ~timed ~result ~host_load ~setup_ms ~timed_ms =
  let calibration_singles = List.length cal.cal_singles in
  let calibration_probes = completed.completed_probes in
  let calibration_launches =
    List.fold calibration_probes ~init:calibration_singles ~f:(fun total (pr : calibration_probe) ->
        total + (pr.runs * pr.depth))
  in
  {
    call_label = None;
    decision = completed.completed_decision;
    window_verdict = { admission = timing_admission result; retried = timed.tw_retried; host_load };
    tagged = false;
    calibration_singles;
    calibration_launches;
    calibration_probes;
    discarded_window = timed.tw_discarded_window;
    window = timed.tw_window;
    setup_ms;
    timed_ms;
    timing_phase = None;
    finals = false;
  }

let publish_timing_call ~on_call call =
  on_call call;
  Observer.notify timing_call_observer call

(* The measurement proper, after the warmup: the calibration and the timed loop, with the device
   reduced to [batch depth], which dispatches [depth] launches back to back, synchronizes once and
   returns the wall in milliseconds. Separated from [time_routine] so a test can drive the whole
   policy -- which depth a call settles on, which window it times, how many launches each costs --
   on an injected clock, with no device and no machine-dependent routine (gh-ocannl-1074). Returns
   the physical reading and its unnotified {!timing_call} record ([setup_ms] counted continuously
   from [started] to the depth decision) so each caller fills its own metadata and publishes through
   {!publish_timing_call}. [on_calibrated] receives the calibration as it settles, so a caller still
   has it when the timed window raises; it is that caller's own bookkeeping, not an observer. *)
let calibrate_and_time_from ~window_bound_ms ~hopeless_against ~hopeless_ratio:ratio ~prior_depth
    ~started ~on_calibrated ~on_retry ~retry_contended ~dispersion ~timing ~repeats ~queue_depth_cap
    ~batch =
  (* The host-load reading the window's attribution starts from (gh-ocannl-1558): taken before
     calibration for a depth-1 window that resumes the singles; retaken inside
     [time_calibrated_window] for any fresh window. *)
  let load_before = read_host_load dispersion in
  let state = make_calibration_state ~queue_depth_cap ~batch in
  let cal =
    calibrate_depth state ~timing ~prior_depth
      ~hopeless:(hopeless_predicate ~hopeless_against ~ratio ~at_least_ms:queued_batch_ms ())
      ~bounded:(bounded_predicate ~window_bound_ms ~at_least_ms:queued_batch_ms ())
  in
  log_capped_depth_shortfall ~queue_depth_cap cal;
  let completed = completed_calibration ~timing ~state ~cal in
  on_calibrated completed;
  let setup_ms = Mtime.Span.to_float_ns (Mtime_clock.count started) /. 1e6
  and decided = Mtime_clock.counter () in
  let timed =
    time_calibrated_window ~batch ~depth:cal.cal_depth ~singles:cal.cal_singles ~repeats
      ~hopeless:(hopeless_predicate ~hopeless_against ~ratio ())
      ~bounded:(bounded_predicate ~window_bound_ms ())
      ~timing ~retry_contended ~on_retry ~dispersion ~load_before
      ~no_supported_batch:cal.cal_no_supported_batch
  in
  let result, host_load =
    attribute_window_host_load ~dispersion ~load_before:timed.tw_load_before ~depth:cal.cal_depth
      ~window_samples:timed.tw_window.samples timed.tw_result
  in
  let timed_ms = Mtime.Span.to_float_ns (Mtime_clock.count decided) /. 1e6 in
  let call = assemble_timing_call ~cal ~completed ~timed ~result ~host_load ~setup_ms ~timed_ms in
  (result, call)

(* Exposed for tests with an injected clock: the per-call observers [time_routine] gives a search,
   timed from this call's own start, and the dispersion policy it picks by backend. *)
let calibrate_and_time_with_retry_observer ~hopeless_against ~prior_depth ~on_retry ~on_call ~phase
    ~retry_contended ~dispersion ~timing ~repeats ~queue_depth_cap ~batch =
  let result, call =
    calibrate_and_time_from ~window_bound_ms:None ~hopeless_against ~hopeless_ratio ~prior_depth
      ~started:(Mtime_clock.counter ()) ~on_calibrated:ignore ~on_retry ~retry_contended ~dispersion
      ~timing ~repeats ~queue_depth_cap ~batch
  in
  publish_timing_call ~on_call { call with decision = { call.decision with phase } };
  result

(* gh-ocannl-1556: raised by [time_routine] when its [stop] answers [true] -- before the warmup, or
   before a batch -- abandoning the call with nothing dispatched past the last synchronized
   batch. *)
exception Timing_stopped

(* [Printexc] names an exception by the module that defines it, and the timing trace's [raised]
   records carry that text: the two cuts keep printing as {!Autotune_core}'s, which is how a caller
   spells them. *)
let () =
  Stdlib.Printexc.register_printer (function
    | Timing_hopeless _ -> Some "Autotune_core__Autotune.Timing_hopeless(_)"
    | Timing_stopped -> Some "Autotune_core__Autotune.Timing_stopped"
    | _ -> None)
