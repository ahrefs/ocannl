(** The stand-in names the [{ocaml|...|ocaml}] snippets of [tuner_silenced_stream_scan.ml] call, for
    [tools/typecheck-scan-cases.sh], which compiles this interface first and opens it at the top of
    every snippet. Signatures mirror [arrayjit/lib/autotune.mli], [arrayjit/lib/context.mli], and
    [test/support/scripted_search.ml] verbatim. *)

type comp
type routine

module Ir : sig
  module Indexing : sig
    type unit_bindings = Empty
  end
end

module Context : sig
  type t

  val cpu : ?threads:int -> unit -> t
  val release : t -> unit
end

module Autotune : sig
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
    ?cache_dir:string ->
    ?keep_fraction:float ->
    ?log:bool ->
    ?progress:bool ->
    Context.t ->
    comp ->
    Ir.Indexing.unit_bindings ->
    Context.t * routine
end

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
    comp ->
    observed
end

val comp : comp
val ctx : Context.t
val measure : Scripted_search.window -> float
val helper : log:bool -> progress:bool -> int
val report : log:bool -> progress:bool -> Scripted_search.observed -> unit
val run : 'a -> log:bool -> progress:bool -> unit
