(** The stand-in names the [{ocaml|...|ocaml}] snippets of [tuner_silenced_stream_scan.ml] call, for
    [tools/typecheck-scan-cases.sh], which compiles this interface first and opens it at the top of
    every snippet. Return shapes mirror [Autotune.tune] (returning a [ctx * routine] pair),
    [Scripted_search.scripted] (returning ['a * record]), [Scripted_search.search] (returning
    [observed]), and [Autotune.Seam.with_value] (returning the body's result). *)

type ctx
type comp
type routine

module Ir : sig
  module Indexing : sig
    type unit_bindings = Empty
  end
end

module Context : sig
  val cpu : unit -> ctx
end

module Autotune : sig
  type 'a seam

  val on_batch_wall : (unit -> float) seam

  module Seam : sig
    val with_value : 'a seam -> 'a -> (unit -> 'b) -> 'b
    val set : 'a seam -> 'a -> unit
  end

  val tune :
    ?name:string ->
    ?search:bool ->
    ?keep_fraction:float ->
    ?log:bool ->
    ?progress:bool ->
    ctx ->
    comp ->
    Ir.Indexing.unit_bindings ->
    ctx * routine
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
    ?ctx:ctx ->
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
val flag : bool
val measure : Scripted_search.window -> float
val live_helper : unit -> unit
val helper : log:bool -> progress:bool -> int
val report : log:bool -> progress:bool -> Scripted_search.observed -> unit
val run : 'a -> log:bool -> progress:bool -> unit
val dummy_scripted_result : unit * Scripted_search.record
