(** The calibration TSV schema (config [autotune_calibration_file], gh-ocannl-491 task 4) and the
    envelope fitter over it (gh-ocannl-514 phase 0): one row per timed candidate, the model's inputs
    and roofline score next to the measured time. This module is the schema's single owner — rows
    are emitted through {!to_line} (by [Autotune]) and read back through {!of_line} (by
    [tools/fit_envelope.exe]), so writer and reader cannot drift apart. *)

open Base

(** A timing window's admission verdict (gh-ocannl-1517), which [Autotune] re-exports as
    [Autotune.batch_admission]. Its sexp is the atom {!admission_name} spells. *)
type admission = Admitted | Refused_unbatched | Refused_contended | Refused_unreadable
[@@deriving sexp_of, equal]

val admission_name : admission -> string
(** The spelling the TSV, the benchmarks' timing trace and result line use: [admitted],
    [refused_unbatched], [refused_contended], [refused_unreadable]. *)

(** Which exit of a timing call's calibration chose its batch depth, which [Autotune] re-exports as
    [Autotune.batch_settle], documenting each exit there. Its sexp is the atom {!settle_name}
    spells. *)
type settle =
  | Isolated_objective
  | Single_estimate
  | Singles_reach_target
  | Singles_far_over_target
  | Prior_depth
  | Measured_batch
  | Affine_projection
  | Wall_scaled
  | Cap_measured
  | Cap_unresolved
  | Budget_exhausted
[@@deriving sexp_of, equal, enumerate]

val settle_name : settle -> string
(** The spelling the TSV, the benchmarks' timing trace and result line use: [isolated],
    [single_estimate], [singles_reach_target], [singles_far_over_target], [prior_depth],
    [measured_batch], [affine_projection], [wall_scaled], [cap_measured], [cap_unresolved],
    [budget_exhausted]. *)

type row = {
  backend : string;
  digest : string;  (** The candidate's digest tag, already shortened at emission. *)
  routine : string;
      (** The tuned computation's name (gh-ocannl-635) — the very name [Autotune.tune] gives its
          candidate compiles (its own [?name], or the comp's block comment when no name was passed),
          so it also names the candidate's generated sources. It is READ from there rather than
          derived a second time alongside them (gh-ocannl-669): the two agreed only while no compile
          of a search was ever given a name, and a divergence would have been silent — every row
          naming the block comment while the kernels it measured carried the other name. Without the
          column a row (and every fit witness quoting one) identifies the candidate but not the
          kernel it measured, which is what forced [tools/calibrate_bandwidth.exe] to reconstruct
          per-kernel rates outside the schema. Empty for rows recorded before the column existed;
          see {!of_line}. *)
  label : string;
  measured_ms : float option;
      (** [Some ms] for admitted timing rows; [None] for refused timing windows (gh-ocannl-2523),
          serialized as an empty cell so no reader can mistake a refused window for a measured time.
      *)
  model_ms : float option;
      (** The roofline bound under the envelope constants in force at recording time; [None] when
          the model had no coverage (opaque code or no envelope constants). *)
  kernels : int;
  flops : int;  (** Aggregated over the candidate's kernels, like [bytes]. *)
  bytes : int;
  flops_approx : bool;
      (** The op count is an upper bound rather than exact (guards-taken, any kernel): the compute
          leg of the fit skips this row; likewise [bytes_approx] for the memory leg
          ({!Cost_model.footprint_approximate}). Approximate legs are recorded for divergence
          analysis but excluded from envelope fitting. *)
  bytes_approx : bool;
  opaque : bool;
  admission : admission;
      (** Timing admission verdict (gh-ocannl-2523), written as its {!admission_name}. Legacy 11-
          and 12-column rows predate refusal recording and parse as [Admitted]. *)
  settle : settle option;
      (** Calibration settle exit (gh-ocannl-2523), written as its {!settle_name}; [None] for legacy
          11- and 12-column rows recorded before the column existed, written as an empty cell. *)
}
[@@deriving sexp_of]

val is_admitted : row -> bool
(** [true] iff [r.admission] is [Admitted] and [r.measured_ms] is [Some _]. Refused rows carry
    per-candidate refusal attribution in the TSV and are excluded from {!val-fit}. *)

val to_line : row -> string
(** Tab-separated (14 columns), no trailing newline. [of_line (to_line r)] recovers [r] up to float
    formatting: [measured_ms] and [model_ms] record 6 decimals, {e floored} rather than rounded — a
    stored time never exceeds the true measurement, so constants fit from a file remain conservative
    with respect to the original in-process measurement (round-to-nearest could overstate a 5 us
    kernel's time by a fitting-relevant 1e-4 relative). Refused rows write an empty [measured_ms]
    cell. Tabs and newlines in the free-text [routine] and [label] columns become spaces: a name
    carrying one would otherwise split its row into fragments no reader can parse. *)

val of_line : string -> row option
(** [None] on malformed lines (wrong column count, unparseable numbers, non-finite [measured_ms],
    unrecognized [admission], a non-empty [settle] cell outside {!settle_name}'s spellings, an
    [Admitted] row without [measured_ms], or a refused row carrying [measured_ms] or an empty
    [settle]). Diagnostic [model_ms] accepts any [Float.of_string] (including [inf] from a tiny peak
    override) so admitted measurements stay usable for refitting. Rows in the legacy 12-column
    schema (pre-gh-ocannl-2523) and 11-column schema (pre-gh-ocannl-635, empty [routine]) still
    parse as [Admitted] with no [settle]: they carry every exactness flag the fit needs, so a file
    accumulated across builds keeps its old rows. *)

val qualified : routine:string -> label:string -> string
(** How a row names itself in a report: ["routine/label"], or just the label when the routine is
    unknown (a legacy row). *)

val row_name : row -> string
(** {!qualified} of the row's own fields — the naming used by the {!val-fit} witnesses. *)

type fit = {
  fit_backend : string;
  fit_rows : int;  (** Non-opaque, positively timed rows; each leg uses its exact subset. *)
  fit_opaque : int;  (** Opaque rows, excluded — the model never scores them. *)
  fit_flops_approx : int;
      (** Among [fit_rows]: rows the compute leg skips (approximate op count — guards-taken
          over-counting can fake a throughput above any hardware peak, and one such row would
          inflate the envelope machine-wide); likewise [fit_bytes_approx] for the memory leg.
          Exactness is per leg, so a row with an exact op count but a multi-read (approximate)
          footprint still feeds the compute leg. *)
  fit_bytes_approx : int;
  fit_multi_kernel : int;  (** Among [fit_rows]; see {!val-fit} for the aggregate caveat. *)
  fit_violations : int;
      (** Fully-exact rows whose recorded [model_ms] exceeds [measured_ms]: the envelope in force
          when they were recorded understated this machine's peaks. Rows with an approximate leg are
          not counted — their exceedance may reflect over-counting instead, mirroring the runtime
          warning's gating. *)
  fit_fission_slack : (float * string) option;
      (** The uniform factor (> 1) applied to both legs so the aggregate sufficient condition holds
          on every multi-kernel row (see {!val-fit}), and the row forcing it; [None] when the
          per-leg maxima already suffice (or a leg is absent). *)
  fit_peak_flops : (float * string) option;
      (** The fitted constant (fission slack included) and the binding row's
          [routine/label (digest)] ({!row_name}); [None] when no scoreable row has a positive count
          for the leg. *)
  fit_peak_memory_bandwidth : (float * string) option;
}
[@@deriving sexp_of]

val fit : row list -> fit list
(** Grouped by backend in order of first appearance. The fitted constants are the tightest envelope
    under which the roofline bound respects every row it can be audited on: per row,
    [bound <= measured] requires [peak >= counts/measured] on each leg, so each leg starts as the
    maximum achieved [counts/time] over the rows where {e that leg's} counts are exact — the ratio
    is then a throughput the machine demonstrably reached. Multi-kernel rows aggregate per-kernel
    counts, making those maxima necessary for them but not sufficient ([Autotune]'s bound sums
    per-kernel max-of-legs, which can approach twice the aggregate legs on a compute-bound +
    bandwidth-bound mix), so both legs are then raised uniformly by the smallest
    {!field-fit_fission_slack} enforcing the aggregate sufficient condition
    [flops/peak_flops + bytes/peak_memory_bandwidth <= time] on every fully-exact multi-kernel row —
    after which the recomputed bound respects every row it was fit from (an over-counted leg is
    barred from forcing slack: it would inflate both constants). Raising a peak only weakens pruning
    (the bound stays a lower bound); understating one breaks fathoming.

    Sound on the data, not certified for the machine: fitted peaks are floors a kernel demonstrably
    reached, and a future candidate can achieve more. Between refits such a candidate's bound can
    exceed its would-be measured time — caught by the continuous agreement check when it is timed,
    but under [autotune_keep_fraction < 1] it may be model-pre-filtered before timing, where the
    check cannot see it. [tools/fit_envelope.exe]'s [--margin] trades pruning strength for headroom
    against exactly that. *)

val report : fit -> string
(** Config-pasteable: [model_peak_*=...] lines under [#] comment lines naming the binding rows and
    any fission slack (config comments must be whole lines). Printed constants carry a ~2e-6
    relative bump so that 7-significant-digit truncation cannot land below the implied minimum. *)
