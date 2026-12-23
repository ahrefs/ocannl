(** Counts and timings of shape registration, for attributing construction cost (gh-ocannl-1752).
    Measurements, not session state: a rewind does not restore them, and nothing in inference reads
    them. *)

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
(** Registration statistics (gh-ocannl-1752), process-wide since the last reset: checked [%op]
    applications, and every registration outside a trace that ran [get_inequalities]. Projection
    derivation is not counted.

    The constraint counts (gh-ocannl-1752) say what each source adds to the open constraint store: a
    scheme instantiation's renamed trace constraints (C'), its renamed solution equations (E'), and
    its boundary and anchor equations -- checked instantiations included, though their window is
    rewound -- and every registration's own inequalities outside a trace. [closure_constraints] sums
    the store's size at the entry of each [finish_inference] ([closures] counts them).

    [rank_search_visits] is the rank-cycle search's work counter (gh-ocannl-1802): the states it
    visited, for every rank fact recorded since the reset, inside traces too. [dim_cycle_visits] is
    the dimension-cycle search's (gh-ocannl-1891): the variables it visited. [subst_visits] is
    solution substitution's (gh-ocannl-1904): the environment entries solutions visited.
    [row_visit_emissions] is what the row solutions' visits emitted (gh-ocannl-1977). *)

type registration_times = {
  tracing_s : float;
  instantiation_s : float;
  inline_steps_s : float;
  closure_s : float;
}
[@@deriving sexp_of]
(** Where shape-registration wall time goes (gh-ocannl-1752), process-wide since the last reset, in
    seconds: tracing schemes (the body on tracers, and the rewind), instantiating them (checked
    applications and explicit instantiations), every step registered outside a trace, and
    [finish_inference]. A phase nested in another (an instantiation inside a closure built
    mid-construction, say) is charged to the inner phase alone. Construction work that is not shape
    registration (building tensors, their code) is in none of them. *)

type phase = [ `Tracing | `Instantiation | `Inline_step | `Closure ]

val timed : phase -> (unit -> 'a) -> 'a
(** Runs the function, charging its wall time, less that of nested timed phases, to the phase. *)

val registration_times : unit -> registration_times
val reset_registration_times : unit -> unit
val registration_counts : unit -> registration_counts
val reset_registration_counts : unit -> unit
val note_checked_application : unit -> unit

(** The writer of the counts, for the module that registers. *)
module Counter : sig
  val update : (registration_counts -> registration_counts) -> unit
end
