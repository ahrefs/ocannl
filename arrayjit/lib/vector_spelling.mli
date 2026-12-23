(** The GNU C vector-extension spelling of the explicit-SIMD renderings: the typedefs, broadcasts,
    accumulator grids, whole-vector operator arms and storage bridges a kernel body is assembled
    from. What depends on the backend is a functor over the few spellings it takes from the dialect
    ({!Dialect}); the rest is the same text for every backend. *)

open Base

val vec_splat : vtyp:string -> lanes:int -> string -> PPrint.document
(** The scalar variable broadcast across a [vtyp], preserving every bit pattern. *)

val registered_typedefs : (string, PPrint.document) Hashtbl.t -> PPrint.document list
(** The auxiliary typedefs {!Make.vec_bridge} registered, in name order. *)

val bf16_bit_typedefs :
  lanes:int -> need_typedef:(string -> PPrint.document -> unit) -> string * string
(** Registers the [lanes]-lane integer vectors a bf16 conversion works in; their names, the 16-bit
    one first. *)

val vec_acc_grid : prefix:string -> rows:int -> cols:int -> string array array
(** The names of a [rows] by [cols] grid of vector accumulator registers. *)

val vec_acc_combine :
  prec:Ops.prec -> lanes:int -> op:Ops.binop -> dst:string -> src:string -> PPrint.document
(** [dst = op(dst, src)] on whole vector registers. Raises [Invalid_argument] on an operator that
    does not accumulate. *)

val vec_acc_fma :
  prec:Ops.prec -> lanes:int -> dst:string -> a:string -> b:string -> PPrint.document
(** [dst = fma(a, b, dst)] over [lanes]-lane vectors, rounding once as the scalar path does. *)

val vec_acc_muladd :
  prec:Ops.prec -> lanes:int -> dst:string -> a:string -> b:string -> PPrint.document
(** [dst = dst + a * b] on vector registers, unfused. *)

val vec_acc_grid_fold :
  prec:Ops.prec -> lanes:int -> op:Ops.binop -> string array array -> PPrint.document list
(** Statements folding every register of the grid into its first; none for a 1 by 1 grid. *)

(** The spellings and the register file the renderings take from the backend; every
    {!C_syntax_intf.C_syntax_config} provides them. *)
module type Dialect = sig
  val typ_of_prec : Ops.prec -> string
  val vec_typ_of_prec : length:int -> Ops.prec -> string
  val convert_precision : from:Ops.prec -> to_:Ops.prec -> string * string
  val binop_syntax : Ops.prec -> Ops.binop -> PPrint.document -> PPrint.document -> PPrint.document
  val vector_file : Vector_file.t
end

module Make (_ : Dialect) : sig
  val packed_lanes : Ops.prec -> int
  (** How many elements of a precision fill the backend's vector register. *)

  val vec_ext_typ : prec:Ops.prec -> lanes:int -> string * PPrint.document
  (** The name and the typedef of the [lanes]-element vector of a compute precision. *)

  val vec_lanes_for : prec:Ops.prec -> extent:int -> int option
  (** The widest vector a loop of [extent] iterations fills; [None] where the narrowest does not
      fit. *)

  val packed_prec_ok : store_precs:Ops.prec list -> Ops.prec -> bool
  (** Whether the packed-struct rendering may move whole packs of this precision for stores of
      [store_precs]. *)

  val vec_bridge :
    store_prec:Ops.prec ->
    prec:Ops.prec ->
    lanes:int ->
    vtyp:string ->
    need_typedef:(string -> PPrint.document -> unit) ->
    (width:int -> dst:string -> mem:PPrint.document -> PPrint.document)
    * (width:int -> src:string -> mem:PPrint.document -> PPrint.document)
  (** The load and store statement builders between storage and compute precision. [width] is the
      number of valid lanes: nothing past it is read or written, and a partial load zeroes the rest.
  *)

  val vec_acc_lane_fold :
    prec:Ops.prec -> lanes:int -> op:Ops.binop -> vname:string -> out:string -> PPrint.document list
  (** Statements reducing one vector register into the fresh scalar [out], lane by lane. *)
end
