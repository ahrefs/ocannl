(** The comp tier's lowering onto a backend: a program in, what
    {!Ir.Backend_intf.Backend.compile_lowered} takes out. *)

open Base

val rewrite_target :
  facts:Ir.Backend_intf.backend_facts ->
  limits:Ir.Backend_intf.hardware_limits ->
  Ir.Rewrites.target
(** What the algebraic-rewrite tier is told of a backend: the target every lowering here passes. *)

val lower_assignments :
  facts:Ir.Backend_intf.backend_facts ->
  limits:Ir.Backend_intf.hardware_limits ->
  accum_prec:(Ir.Ops.prec -> Ir.Ops.prec) ->
  Ir.Low_level.optimize_ctx ->
  ?name:string ->
  'a Ir.Indexing.bindings ->
  Assignments.t ->
  string * Ir.Low_level.optimized
(** The lowering itself, as {!lower} runs it: optimizes from the given lineage state, which is a
    value, so the compile's decisions reach only the code it returns; derives the routine name,
    wires the debug-file callbacks, and runs [Assignments.lower]. Exposed for analyze-only consumers
    (gh-560: {!Context.decision_surface}) that read the optimized code's decision surface without
    backend codegen. [limits], [facts], and [accum_prec] are required so every backend-aware
    lowering resolves device-dependent rewrites, the inline fan-in guard's charge of a value select
    ([select_blend_policy], gh-ocannl-1775), and narrow-scatter accumulation residency
    (gh-ocannl-2444) from the same facts as compilation. *)

val prior_demand : Assignments.comp -> Ir.Backend_intf.prior_demand option
(** What a program asks of the context its routine is linked on, read off the program alone: the
    node sets {!Ir.Backend_intf.Backend.compile_lowered} narrows once codegen has settled
    placements. [None] for an empty program, which promises nothing. *)

val lower :
  (module Ir.Backend_intf.Backend) ->
  Ir.Low_level.optimize_ctx ->
  ?name:string ->
  Ir.Indexing.unit_bindings ->
  Assignments.comp ->
  Ir.Backend_intf.lowering
(** The first compile stage, for a backend used without a {!Context}: {!lower_assignments} from the
    backend's own facts, limits and accumulation precision, timed as lowering cost
    ({!Ir.Compile_cost.time_lower}), together with the program's {!prior_demand} -- what
    {!Ir.Backend_intf.Backend.compile_lowered} takes. [name] names the routine; if omitted, it is
    derived via {!Assignments.get_name_exn}. *)

val lower_resolved_assignments :
  facts:Ir.Backend_intf.backend_facts ->
  limits:Ir.Backend_intf.hardware_limits ->
  accum_prec:(Ir.Ops.prec -> Ir.Ops.prec) ->
  ?name:string ->
  'a Ir.Indexing.bindings ->
  Assignments.resolved ->
  string * Ir.Low_level.optimized
(** Like {!lower_assignments} with slices already resolved. Optimization uses the context in
    {!Assignments.resolved}. *)

val lower_resolved :
  (module Ir.Backend_intf.Backend) ->
  Assignments.resolved ->
  ?name:string ->
  Ir.Indexing.unit_bindings ->
  Assignments.comp ->
  Ir.Backend_intf.lowering
(** Lower an admitted program using its resolved optimization context. Supply the same program for
    {!prior_demand}. Direct backend clients can use {!lower} to resolve and lower together. *)
