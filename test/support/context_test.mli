(** Scoped context-ownership and census-balance helpers shared by both packages
    (ahrefs/ocannl#2893).

    Lives beside {!Ll_builders} as [arrayjit.context_test] so tests in [arrayjit/test/] (which
    cannot link [Ll_test] because it depends on [ocannl]) and support libraries under
    [test/support/] share one exception-safe release discipline. *)

val release_quietly : Context.t -> unit
(** Releases [ctx] on an unwinding path: a release failure that does not satisfy
    {!Ir.Schedule_outcome.must_propagate} is logged to stderr rather than replacing the failure
    being unwound (the rule of [Placement_tuning.release_on_raise]). *)

val owning : (unit -> Context.t) -> (unit -> 'a) -> 'a
(** [owning held f] runs [f ()], then releases [held ()] whether [f] returned or raised. On normal
    return, {!Context.release} runs directly so an unexpected release failure propagates; on raise,
    {!release_quietly} runs and the original exception and backtrace are re-raised. *)

val release_on_raise : (unit -> Context.t) -> (unit -> 'a) -> 'a
(** [release_on_raise held f] runs [f ()]: on normal return, ownership of [held ()] stays with the
    caller; on raise, {!release_quietly} releases [held ()] and the original exception and backtrace
    are re-raised. *)

val with_root : ?ctx:Context.t -> make:(unit -> Context.t) -> (Context.t -> 'a) -> 'a
(** [with_root ?ctx ~make f] runs [f ctx] when [ctx] is supplied (leaving ownership with the
    caller), or creates a fresh root with [make ()] and releases it via {!owning} after [f] returns
    or raises. *)

val with_cpu_root : ?ctx:Context.t -> (Context.t -> 'a) -> 'a
(** {!with_root} with [~make:Context.cpu]. *)

val with_auto_root : ?ctx:Context.t -> (Context.t -> 'a) -> 'a
(** {!with_root} with [~make:Context.auto]. *)

val with_linked :
  ?ctx:Context.t ->
  ?make_root:(unit -> Context.t) ->
  compile:(Context.t -> Context.t * Context.routine) ->
  (Context.t ref -> Context.routine -> 'a) ->
  'a
(** [with_linked ?ctx ?make_root ~compile f] runs [compile root] on [?ctx] or a fresh root from
    [make_root ()] (default {!Context.cpu}), binds the returned child context in a ref [current],
    and calls [f current routine]. Callers update [current := ...] on each {!Context.set_values},
    {!Context.from_host}, or {!Context.run} so {!owning} releases the child's latest handle first,
    then the root (when created here), on return or raise. *)

val with_linked_lowered :
  ?ctx:Context.t ->
  ?make_root:(unit -> Context.t) ->
  ?lowered_transform:(Ir.Low_level.optimized -> Ir.Low_level.optimized list) ->
  Context.lowering ->
  (Context.t ref -> Context.routine -> 'a) ->
  'a
(** {!with_linked} compiling a {!Context.lowering} through {!Context.compile_lowered} (default
    identity [lowered_transform]) and {!Context.link}. *)

val run_lowered :
  ?ctx:Context.t ->
  ?make_root:(unit -> Context.t) ->
  ?lowered_transform:(Ir.Low_level.optimized -> Ir.Low_level.optimized list) ->
  seed:(Ir.Tnode.t * float array) list ->
  read:Ir.Tnode.t list ->
  Context.lowering ->
  float array list
(** Compiles and links [lowering] via {!with_linked_lowered}, uploads [seed] via
    {!Context.set_values}, runs the routine, reads [read] via {!Context.get_values}, and releases
    the child's latest handle then the root (when created here) on return or raise. *)

type census_delta = { created : int; released : int }

val census_delta : (unit -> 'a) -> 'a * census_delta
(** Runs [f ()] and returns its result alongside the {!Ir.Alloc_census} context-count delta across
    the call. *)

val census_delta_exn : (unit -> 'a) -> ('a, exn) Base.Result.t * census_delta
(** Like {!val-census_delta}, capturing any exception raised by [f ()] as [Error exn] so a raising
    path's context release balance can be asserted. *)

val is_balanced : census_delta -> bool
(** Two-sided balance check: at least one context was created and [created - released = 0]. *)
