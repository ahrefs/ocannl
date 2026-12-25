(** Pool layouts shared by the footprint scorer, link probes and allocator. No device or pool
    ownership crosses this boundary. *)

open Base
open Ir
open Backend_intf

val plan_pool_segments :
  cap:int ->
  what:string ->
  debug_name:(int -> string) ->
  (int * int) list ->
  (int * int) list * int list

val plan_delta_bytes : working:int list -> shared:int list -> rooted:int list -> int * int

val plan_arena_offsets :
  cap:int -> (int * int * string * (int * int) option) list -> (int list * int) option

val plan_upload :
  cap:int ->
  ctx_buffers:Ir.Backend_intf.ctx_buffers ->
  Ir.Backend_intf.upload_arena list ->
  int * int ->
  [ `Extend of Ir.Backend_intf.upload_arena * int * int | `Allocate of int ]

val plan_floor_bytes :
  dedicated:Ir.Tnode.t list ->
  eligible:Ir.Tnode.t list ->
  cliques:Ir.Tnode.t list list ->
  kept:Ir.Tnode.t list ->
  int * int * int

val size_in_bytes_of : Tnode.t -> int
val layout_item : Tnode.t -> int * int
val layout_items : (Tnode.t * Low_level.traced_array) list -> (int * int) list

val arena_items :
  spans:(Tnode.t, int * int) Hashtbl.t ->
  (Tnode.t * Low_level.traced_array) list ->
  (int * int * string * (int * int) option) list

val checked_add_footprint : what:string -> int -> int -> int
val pool_bytes : int list -> int option

type floor_nodes = {
  dedicated : Tnode.t list;
  eligible : Tnode.t list;
  cliques : Tnode.t list list;
  off : Tnode.t list;
  kept : Tnode.t list;
  replaceable : Tnode.t list;
}
[@@deriving sexp_of]

(* gh-ocannl-1493: one layout group of a context's delta, laid out as the allocator lays it out --
   the pools it asks the device for, in allocation order, and where each node lands. The plan is
   pure (no pool id minted, no device touched), so the link ([allocate_delta]) and the link-free
   probe ([link_delta]) run the SAME plan: the probe asks the device for exactly the pools the link
   would, in the same order, sized alike. *)
type group_layout = {
  gl_group : (Tnode.t * Low_level.traced_array) list;
      (** Program order ([partition_layout_groups]). *)
  gl_constant : bool;
  gl_pools : int list;  (** [size_in_bytes] per pool, in allocation order. *)
  gl_places : (int * int) list;
      (** Per node of [gl_group]: the index of its pool in [gl_pools], and its byte offset. *)
  gl_arena : bool;  (** Laid out by the liveness planner (gh-ocannl-489) rather than bump-packed. *)
}
[@@deriving sexp_of]

type delta_plan = {
  dp_working : group_layout option;
  dp_cached_constants : (Tnode.t * buffer_loc) list;
      (** Constants a [constant_buffer_cache] hit already resolves on this device. *)
  dp_new_constants : group_layout option;
      (** New host-literal constants: device-wide ([Constant_key.Shared]), in pools of their own,
          freed once no live release unit of any root binds them (gh-ocannl-1762). *)
  dp_new_root_constants : group_layout option;
      (** New constants of the context's root ([Constant_key.Rooted]), in pools of their own: such a
          pool is freed once no live release unit binds it (gh-ocannl-1654), so it must hold nothing
          a device-wide entry points into. *)
}

val plan_delta :
  cap:int ->
  root:int ->
  find_constant:(root:int -> Tnode.t -> buffer_loc option) ->
  alias_spans:(Tnode.t, int * int) Hashtbl.t option ->
  working:(Tnode.t * Low_level.traced_array) list ->
  constants:(Tnode.t * Low_level.traced_array) list ->
  delta_plan
(** Both groups are in program order, with existing context bindings already excluded. *)

val delta_bytes : delta_plan -> int * int

val floor_layout :
  cap:int ->
  ctx_buffers:ctx_buffers ->
  find_constant:(Tnode.t -> buffer_loc option) ->
  floor_nodes ->
  link_floor * (bool * int list) list
(** Minimum bytes and the requests to probe, split at the positive pool cap. *)
