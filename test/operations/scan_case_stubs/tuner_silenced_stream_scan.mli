(** [Scan_case_mirror] checks the [Mirror] subset against the production modules at [@check].
    [Scripted_search] and the free names below it model only what the snippets need. *)

module type Mirror = sig
  module Ir : sig
    module Assignments : sig
      type comp
    end

    module Backend_intf : sig
      type timing_identity
    end

    module Indexing : sig
      type static_symbol
      type 'a bindings = Empty | Bind of static_symbol * (int -> 'a) bindings
      type unit_bindings = (unit -> unit) bindings
    end
  end

  module Context : sig
    type t
    type routine

    val cpu : ?threads:int -> unit -> t
    val release : t -> unit
  end

  module Autotune : sig
    type timing_mode
    type abandon_rule
    type report

    module Seam : sig
      type 'a t

      val get : 'a t -> 'a
      val set : 'a t -> 'a -> unit
      val with_value : 'a t -> 'a -> (unit -> 'b) -> 'b
    end

    val on_batch_wall : (depth:int -> ordinal:int -> float -> float) Seam.t

    val tune :
      ?name:string ->
      ?search:bool ->
      ?beam_width:int ->
      ?rounds:int ->
      ?repeats:int ->
      ?timing:timing_mode ->
      ?seed_block_sizes:int list ->
      ?cache_dir:string ->
      ?keep_fraction:float ->
      ?max_split_reduce_sites:int ->
      ?timing_ctx:Context.t ->
      ?timing_identity:Ir.Backend_intf.timing_identity option Lazy.t ->
      ?abandon:abandon_rule ->
      ?log:bool ->
      ?progress:bool ->
      ?report:(report -> unit) ->
      Context.t ->
      Ir.Assignments.comp ->
      Ir.Indexing.unit_bindings ->
      Context.t * Context.routine
  end
end

include Mirror

module Scripted_search : sig
  type window
  type record
  type observed

  val scripted :
    ?settings:(string * string) list ->
    ?attempt_clock:bool ->
    measure:(window -> float) ->
    (unit -> 'a) ->
    'a * record

  val search :
    ?settings:(string * string) list ->
    ?attempt_clock:bool ->
    ?ctx:Context.t ->
    ?cache_dir:string ->
    ?beam_width:int ->
    ?rounds:int ->
    ?log:bool ->
    ?progress:bool ->
    tag:string ->
    measure:(window -> float) ->
    Ir.Assignments.comp ->
    observed
end

val comp : Ir.Assignments.comp
val ctx : Context.t
val measure : Scripted_search.window -> float
val helper : log:bool -> progress:bool -> int
val report : log:bool -> progress:bool -> Scripted_search.observed -> unit
val run : 'a -> log:bool -> progress:bool -> unit
