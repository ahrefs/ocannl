(** Which outermost [Grid] loops of a kernel may render on a host thread pool, and what each chunk
    must own for that to be free of data races. The renderer ({!C_syntax}) decides whether there is
    a pool at all and emits the loops; this analysis reads only the lowered code and the arguments
    below. *)

open Base

val iter_local_accesses :
  access:
    (write:bool ->
    kind:[ `Exact | `Whole | `Vec of int ] ->
    Tnode.t ->
    Indexing.Index_vec.t ->
    unit) ->
  on_stmt:
    ([ `Opaque | `Declare_local of Low_level.scope_id | `Set_local of Low_level.scope_id ] -> unit) ->
  Low_level.t ->
  unit
(** Every tensor-node access the statement's rendering makes, in program order: the footprint
    {!collect} judges, by which the renderer also tells the privatized locals one loop declares.
    [`Whole] marks an access whose cells are not statically known, [`Vec length] a write of the
    [length]-cell run the index vector starts. *)

val collect :
  is_local:(Tnode.t -> bool) ->
  syntax:[ `None | `Dispatch | `Openmp ] ->
  min_updates:int ->
  private_bytes_cap:int Lazy.t ->
  record:(repeated:bool -> Indexing.symbol -> C_syntax_intf.grid_site -> unit) ->
  Low_level.t ->
  Set.M(Indexing.Symbol).t * Tnode.t list Map.M(Indexing.Symbol).t * Set.M(Tnode).t
(** The index symbols whose outermost [Grid] loops all render on the pool; per symbol, the locals
    each chunk declares its own copy of, in the order the loops first access them; and the
    function-scope locals the loops reach through a pointer alias.

    [is_local] tells the nodes stored in per-thread local arrays: the only ones judged here, the
    annotating pass having proved the materialized ones independent. Only [`Dispatch] needs pointer
    aliases. A loop launching fewer than [min_updates] estimated scalar updates stays serial ([0]
    admits all), and so does one whose chunks would each privatize more than [private_bytes_cap]
    bytes. [record] receives the decision for every outermost [Grid] loop of two or more iterations,
    in program order; [repeated] tells that an enclosing loop launches it more than once. *)
