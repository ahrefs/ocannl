open Base

(* Registration statistics, for attributing construction cost (gh-ocannl-1752). *)
type registration_counts = {
  checked_applications : int;
  inline_registrations : int;
  instantiated_constraints : int;
  instantiated_solutions : int;
  instantiated_boundary : int;
  inline_constraints : int;
  closures : int;
  closure_constraints : int;
  rank_search_visits : int;
  dim_cycle_visits : int;
  subst_visits : int;
  row_visit_emissions : int;
}
[@@deriving sexp_of]

let zero_counts =
  {
    checked_applications = 0;
    inline_registrations = 0;
    instantiated_constraints = 0;
    instantiated_solutions = 0;
    instantiated_boundary = 0;
    inline_constraints = 0;
    closures = 0;
    closure_constraints = 0;
    rank_search_visits = 0;
    dim_cycle_visits = 0;
    subst_visits = 0;
    row_visit_emissions = 0;
  }

(* Not session state -- registration statistics. *)
let counts = ref zero_counts

module Counter = struct
  let update f = counts := f !counts
end

let registration_counts () =
  {
    !counts with
    rank_search_visits = Row.rank_search_visits ();
    dim_cycle_visits = Row.dim_cycle_visits ();
    subst_visits = Row.subst_visits ();
    row_visit_emissions = Row.row_visit_emissions ();
  }

let reset_registration_counts () =
  counts := zero_counts;
  Row.reset_rank_search_visits ();
  Row.reset_dim_cycle_visits ();
  Row.reset_subst_visits ();
  Row.reset_row_visit_emissions ()

(* Where shape-registration time goes (gh-ocannl-1752), process-wide since the last reset. *)
type registration_times = {
  tracing_s : float;
  instantiation_s : float;
  inline_steps_s : float;
  closure_s : float;
}
[@@deriving sexp_of]

let zero_times = { tracing_s = 0.; instantiation_s = 0.; inline_steps_s = 0.; closure_s = 0. }

(* Not session state -- registration timings. *)
let times = ref zero_times
let registration_times () = !times
let reset_registration_times () = times := zero_times

type phase = [ `Tracing | `Instantiation | `Inline_step | `Closure ]

let add_time (phase : phase) dt =
  let t = !times in
  times :=
    match phase with
    | `Tracing -> { t with tracing_s = t.tracing_s +. dt }
    | `Instantiation -> { t with instantiation_s = t.instantiation_s +. dt }
    | `Inline_step -> { t with inline_steps_s = t.inline_steps_s +. dt }
    | `Closure -> { t with closure_s = t.closure_s +. dt }

(* Nested timed phases (an instantiation inside a closure built mid-construction, say) are charged
   to the innermost only: the outer phase's clock pauses meanwhile. Not session state --
   registration timings. *)
let timing_paused = ref 0.

let timed (phase : phase) f =
  let started = Mtime_clock.counter () in
  let paused0 = !timing_paused in
  Exn.protect ~f ~finally:(fun () ->
      let total = Mtime.Span.to_float_ns (Mtime_clock.count started) /. 1e9 in
      let inner = !timing_paused -. paused0 in
      add_time phase (total -. inner);
      timing_paused := paused0 +. total)

let note_checked_application () =
  counts := { !counts with checked_applications = !counts.checked_applications + 1 }
