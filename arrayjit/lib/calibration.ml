open Base

type admission = Admitted | Refused_unbatched | Refused_contended | Refused_unreadable
[@@deriving equal, enumerate]

let admission_name = function
  | Admitted -> "admitted"
  | Refused_unbatched -> "refused_unbatched"
  | Refused_contended -> "refused_contended"
  | Refused_unreadable -> "refused_unreadable"

(* A row's diagnostic sexp shows the admission as the TSV spells it. *)
let sexp_of_admission a = Sexp.Atom (admission_name a)
let admission_of_name s = List.find all_of_admission ~f:(fun a -> String.equal (admission_name a) s)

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
[@@deriving equal, enumerate]

let settle_name = function
  | Isolated_objective -> "isolated"
  | Single_estimate -> "single_estimate"
  | Singles_reach_target -> "singles_reach_target"
  | Singles_far_over_target -> "singles_far_over_target"
  | Prior_depth -> "prior_depth"
  | Measured_batch -> "measured_batch"
  | Affine_projection -> "affine_projection"
  | Wall_scaled -> "wall_scaled"
  | Cap_measured -> "cap_measured"
  | Cap_unresolved -> "cap_unresolved"
  | Budget_exhausted -> "budget_exhausted"

(* Like the admission, a row's diagnostic sexp shows the settle as the TSV spells it. *)
let sexp_of_settle s = Sexp.Atom (settle_name s)
let settle_of_name s = List.find all_of_settle ~f:(fun e -> String.equal (settle_name e) s)

type row = {
  backend : string;
  digest : string;
  routine : string;
      (** The tuned computation's name (gh-ocannl-635): the routine name the candidate compiles
          derive from the comp's block comment, the same name its generated sources carry. It is
          what makes a row — and every fit witness quoting one — say WHICH kernel demonstrated a
          rate, rather than only which candidate of an unnamed computation. Empty for rows recorded
          before the column existed (the 11-column schema), which stay fittable. *)
  label : string;
  measured_ms : float option;
  model_ms : float option;
  kernels : int;
  flops : int;
  bytes : int;
  flops_approx : bool;
  bytes_approx : bool;
  opaque : bool;
  admission : admission;
  settle : settle option;
}
[@@deriving sexp_of]

let is_admitted r = equal_admission r.admission Admitted && Option.is_some r.measured_ms

(* Milliseconds are serialized FLOORED at the 6th decimal (not rounded to nearest): a stored time
   never exceeds the true measurement, so constants fit from the file remain conservative with
   respect to the original in-process measurement — round-to-nearest could round a short kernel's
   time up by 0.5 ns, a 1e-4 relative error at 5 us, far above [report]'s 2e-6 bump. The floored
   decimal survives the round-trip: [d /. 1e6] for integral [d] is within ~1e-11 of the decimal, so
   ["%.6f"] prints [d] back exactly. *)
let floor6 v = Float.round_down (v *. 1e6) /. 1e6

(* The routine and label columns are the only free text in a row, hence the only place a stray tab
   or newline could split one line into fragments no reader can parse. A name carrying one loses the
   character, not the row. *)
let cell = String.map ~f:(function '\t' | '\n' | '\r' -> ' ' | c -> c)

let to_line r =
  Printf.sprintf "%s\t%s\t%s\t%s\t%s\t%s\t%d\t%d\t%d\t%b\t%b\t%b\t%s\t%s" r.backend r.digest
    (cell r.routine) (cell r.label)
    (match r.measured_ms with Some ms -> Printf.sprintf "%.6f" (floor6 ms) | None -> "")
    (match r.model_ms with Some m -> Printf.sprintf "%.6f" (floor6 m) | None -> "")
    r.kernels r.flops r.bytes r.flops_approx r.bytes_approx r.opaque (admission_name r.admission)
    (Option.value_map r.settle ~default:"" ~f:settle_name)

(* The Stdlib parsers accept what Base's do and raise only [Failure]: Base's wrappers re-raise every
   exception, [Out_of_memory] and [Sys.Break] included, as a parse failure, which [of_line] would
   read as a malformed row. *)
let parse_float = Stdlib.float_of_string
let parse_int = Stdlib.int_of_string

let parse_finite_float s =
  let f = parse_float s in
  if Float.is_finite f then f else invalid_arg "non-finite float"

let of_line line =
  let build backend digest routine label measured model kernels flops bytes flops_approx
      bytes_approx opaque admission settle =
    try
      let admission =
        match admission with
        | Some admission -> admission
        | None -> invalid_arg "unrecognized admission"
      in
      let settle =
        if String.is_empty settle then None
        else
          match settle_of_name settle with
          | Some settle -> Some settle
          | None -> invalid_arg "unrecognized settle"
      in
      let measured_ms =
        match admission with
        | Admitted ->
            if String.is_empty measured then invalid_arg "missing measured_ms"
            else Some (parse_finite_float measured)
        | Refused_unbatched | Refused_contended | Refused_unreadable ->
            if (not (String.is_empty measured)) || Option.is_none settle then
              invalid_arg "invalid refused calibration row"
            else None
      in
      let model_ms = if String.is_empty model then None else Some (parse_float model) in
      Some
        {
          backend;
          digest;
          routine;
          label;
          measured_ms;
          model_ms;
          kernels = parse_int kernels;
          flops = parse_int flops;
          bytes = parse_int bytes;
          flops_approx = Bool.of_string flops_approx;
          bytes_approx = Bool.of_string bytes_approx;
          opaque = Bool.of_string opaque;
          admission;
          settle;
        }
    with Invalid_argument _ | Failure _ -> None
  in
  match String.split line ~on:'\t' with
  | [
   backend;
   digest;
   routine;
   label;
   measured;
   model;
   kernels;
   flops;
   bytes;
   flops_approx;
   bytes_approx;
   opaque;
   admission;
   settle;
  ] ->
      build backend digest routine label measured model kernels flops bytes flops_approx
        bytes_approx opaque (admission_of_name admission) settle
  (* Rows recorded before the admission and settle columns (gh-ocannl-2523): all were admitted. *)
  | [
   backend;
   digest;
   routine;
   label;
   measured;
   model;
   kernels;
   flops;
   bytes;
   flops_approx;
   bytes_approx;
   opaque;
  ] ->
      build backend digest routine label measured model kernels flops bytes flops_approx
        bytes_approx opaque (Some Admitted) ""
  (* Rows recorded before the routine column (gh-ocannl-635). Unlike the 9-column rows that predate
     the approx flags, these carry everything a leg needs to prove its counts exact, so they still
     fit — they just cannot name the computation they measured. *)
  | [
   backend;
   digest;
   label;
   measured;
   model;
   kernels;
   flops;
   bytes;
   flops_approx;
   bytes_approx;
   opaque;
  ] ->
      build backend digest "" label measured model kernels flops bytes flops_approx bytes_approx
        opaque (Some Admitted) ""
  | _ -> None

(* How a row names itself in a report: the tuned computation, then the candidate within it. *)
let qualified ~routine ~label = if String.is_empty routine then label else routine ^ "/" ^ label
let row_name r = qualified ~routine:r.routine ~label:r.label

type fit = {
  fit_backend : string;
  fit_rows : int;
  fit_opaque : int;
  fit_flops_approx : int;
  fit_bytes_approx : int;
  fit_multi_kernel : int;
  fit_violations : int;
  fit_fission_slack : (float * string) option;
  fit_peak_flops : (float * string) option;
  fit_peak_memory_bandwidth : (float * string) option;
}
[@@deriving sexp_of]

let fit rows =
  (* Refused rows carry per-candidate attribution in the TSV and have no admitted measurement. *)
  let rows = List.filter rows ~f:is_admitted in
  let add, by_backend = Ordered_tally.groups (Hashtbl.create (module String)) in
  List.iter rows ~f:(fun r -> add r.backend r);
  by_backend ~f:(fun backend rows ->
      (* Each leg fits from the rows where THAT leg's counts are exact (and non-opaque, positively
         timed): guards-taken / union over-counting can "achieve" a counts/time ratio far above any
         hardware peak, and letting it drive a maximum would inflate the envelope machine-wide — but
         exactness is per leg (a multi-read footprint makes bytes approximate without touching an
         exact op count), so a row feeds whichever legs it can prove. The fitted constant per leg is
         the tightest sound one for those rows — [bound <= measured] needs [peak >= counts/measured]
         on every row — so it is the maximum achieved [counts/time]. *)
      let timed =
        List.filter_map rows ~f:(fun r ->
            match r.measured_ms with
            | Some ms when (not r.opaque) && Float.(ms > 0.) -> Some (r, ms)
            | _ -> None)
      in
      let leg ~exact count =
        List.fold timed ~init:None ~f:(fun acc (r, ms) ->
            let c = count r in
            if (not (exact r)) || c <= 0 then acc
            else
              let rate = Float.of_int c /. (ms *. 1e-3) in
              match acc with
              | Some (best, _) when Float.(best >= rate) -> acc
              | _ -> Some (rate, Printf.sprintf "%s (%s)" (row_name r) r.digest))
      in
      let peak_flops = leg ~exact:(fun r -> not r.flops_approx) (fun r -> r.flops) in
      let peak_bandwidth = leg ~exact:(fun r -> not r.bytes_approx) (fun r -> r.bytes) in
      (* Multi-kernel rows aggregate per-kernel counts, so the per-leg maxima above are necessary
         for them but not sufficient: [summaries_roofline] sums per-kernel max-of-legs, which can
         exceed the aggregate legs (a compute-bound + bandwidth-bound kernel mix approaches twice
         either). The aggregate SUFFICIENT condition is [flops/peak_flops + bytes/peak_bandwidth <=
         time] (max <= sum per kernel), so both legs are raised uniformly — preserving their ratio —
         by the smallest slack that enforces it on every multi-kernel row. Raising peaks is the safe
         direction: the bound stays a lower bound, only pruning weakens. With one leg absent the
         bound degenerates to the other leg's aggregate, which the necessary maximum already
         covers. *)
      let fission_slack =
        match (peak_flops, peak_bandwidth) with
        | Some (pf, _), Some (pb, _) ->
            List.fold timed ~init:None ~f:(fun acc (r, ms) ->
                (* Only fully-exact rows can force slack: an over-counted leg would inflate the
                   aggregate sum, and with it both fitted constants. *)
                if r.kernels <= 1 || r.flops_approx || r.bytes_approx then acc
                else
                  let t = ms *. 1e-3 in
                  let sum = (Float.of_int r.flops /. pf) +. (Float.of_int r.bytes /. pb) in
                  let s = sum /. t in
                  match acc with
                  | Some (best, _) when Float.(best >= s) -> acc
                  | _ when Float.(s <= 1.) -> acc
                  | _ -> Some (s, Printf.sprintf "%s (%s)" (row_name r) r.digest))
        | _ -> None
      in
      let apply_slack =
        match fission_slack with
        | None -> fun p -> p
        | Some (s, _) -> Option.map ~f:(fun (v, w) -> (v *. s, w))
      in
      {
        fit_backend = backend;
        fit_rows = List.length timed;
        fit_opaque = List.count rows ~f:(fun r -> r.opaque);
        fit_flops_approx = List.count timed ~f:(fun (r, _) -> r.flops_approx);
        fit_bytes_approx = List.count timed ~f:(fun (r, _) -> r.bytes_approx);
        fit_multi_kernel = List.count timed ~f:(fun (r, _) -> r.kernels > 1);
        fit_violations =
          (* Fully-exact rows only, matching the runtime warning: on a row with an approx leg the
             exceedance may reflect over-counting, not an understated envelope, and this counter
             prompts a refit. *)
          List.count rows ~f:(fun r ->
              match (r.model_ms, r.measured_ms) with
              | Some m, Some ms ->
                  Float.(m > ms) && (not r.flops_approx) && (not r.bytes_approx) && not r.opaque
              | _ -> false);
        fit_fission_slack = fission_slack;
        fit_peak_flops = apply_slack peak_flops;
        fit_peak_memory_bandwidth = apply_slack peak_bandwidth;
      })

let report f =
  let buf = Buffer.create 256 in
  let addf fmt = Printf.ksprintf (Buffer.add_string buf) fmt in
  addf
    "# backend %s: %d timed row%s (%d opaque excluded, %d approx-flops / %d approx-bytes excluded \
     per leg, %d multi-kernel), %d recorded bound violation%s\n"
    f.fit_backend f.fit_rows
    (if f.fit_rows = 1 then "" else "s")
    f.fit_opaque f.fit_flops_approx f.fit_bytes_approx f.fit_multi_kernel f.fit_violations
    (if f.fit_violations = 1 then "" else "s");
  Option.iter f.fit_fission_slack ~f:(fun (s, witness) ->
      addf "# fission slack %s applied to both legs, forced by multi-kernel row: %s\n"
        (Ndarray.concise_float ~prec:6 s) witness);
  let constant ~key ~leg = function
    | None -> addf "# no scoreable row constrains %s\n" key
    | Some (implied, witness) ->
        addf "# %s-leg binding row: %s\n" leg witness;
        (* [concise_float] truncates to [prec + 1] significant digits (relative error below
           [10^-prec] toward zero); the bump keeps the printed constant at or above the implied
           minimum, so the recorded rows satisfy the bound under the printed value too. *)
        addf "%s=%s\n" key (Ndarray.concise_float ~prec:6 (implied *. (1. +. 2e-6)))
  in
  constant ~key:"model_peak_flops" ~leg:"compute" f.fit_peak_flops;
  constant ~key:"model_peak_memory_bandwidth" ~leg:"memory" f.fit_peak_memory_bandwidth;
  Buffer.contents buf
