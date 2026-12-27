(** What the shapes of the online-softmax rewrite ({!Online_softmax}) share: the observation guard
    and its log lines, the one table of minted nodes, the role vocabulary relating nests, and the
    two recognizers every shape anchors on -- the normalizer and the value pass. *)

open Lowered_nests

(** {1 Observation and refusals} *)

(** Why a node's composed writers must stay. *)
type root =
  | Declared of Tnode.provenance
  | Slice_parent
  | Observable
  | Reader of int  (** The position of a statement reading it. *)

type intent_root_fn = Tnode.t -> (Tnode.t * root) option

val intent_root_of_placements : Tnode.Placements.open_ -> intent_root_fn
(** Placement-aware observation guard reading declared intent, current-compile [Materialize]
    requests, slice backing parents, and observation requests (never visit-cap/lineage search
    decisions). *)

val is_unobserved : intent_root:intent_root_fn -> Tnode.t -> bool

val report_refusal : rewrite:string -> Tnode.t * root -> unit
(** Logs, above [log_level] 1, that the named rewrite declined for the node. *)

val report_reader_shape : expected:string -> Tnode.t -> int list -> unit
(** Logs, above [log_level] 1, that the backward fusion declined on a node's readers. *)

val allow_unobserved : intent_root:intent_root_fn -> rewrite:string -> Tnode.t list -> unit option
(** [None], with the refusal reported, when one of the nodes is observed. *)

(** {1 Minted nodes} *)

(** The rewrite's one memo and namespace, whichever shape mints. *)
module Minted : sig
  val mint :
    kind:Tnode.kind ->
    like:Tnode.t ->
    key:string ->
    label:string ->
    dims:int array Lazy.t ->
    Ops.prec ->
    Tnode.t

  val retained : unit -> int
end

val scalar_node : label:string -> like:Tnode.t -> Ops.prec -> Tnode.t
(** The virtual node of a scope local, one per [like], label and precision. *)

(** {1 Axis roles} *)

type role =
  | Row of int  (** A loop of the max-reduction, named by the axis of the max it indexes. *)
  | Reduced  (** The max-reduction's other loop. *)
  | Chan of int
      (** A loop the max-reduction does not have: a contraction's channel (the value width is
          [Chan 0], the fused backward's head width [Chan 1]). *)
[@@deriving equal, compare]

type slot = Role of role | Fixed of int

type signature = slot array
(** What each axis of a node is. *)

type env = (Indexing.symbol * role) list
type vocabulary = { env : env; extents : (role * int) list  (** Each role's inclusive bound. *) }

val role_of : env -> Indexing.symbol -> role option

val bind : env -> signature -> Indexing.Index_vec.t -> env option
(** The environment extended with what a read at the indices of a node so signed imposes. *)

val sign : env -> Indexing.Index_vec.t -> signature option
(** The signature a write at the indices gives its node. *)

val roles_of : signature -> role list
val same_roles : signature -> signature -> bool
val has_role : signature -> role -> bool

val reads_in : vocabulary -> nest -> (signature * Indexing.Index_vec.t) list -> env option
(** The bindings the reads of signed nodes impose together on a fresh nest, when they bind exactly
    its loops, each over its role's full extent. *)

val with_channel :
  vocabulary ->
  env ->
  nest ->
  (signature * Indexing.Index_vec.t) list ->
  int ->
  (vocabulary * env) option
(** {!reads_in} for a nest with one loop more than the reads bind: that loop is the given channel.
*)

(** {1 Reading matches} *)

val one : 'a list -> 'a option
(** The element of a singleton. *)

val pos_of : int * 'a * 'b -> int

val product :
  Low_level.scalar_t -> ((Tnode.t * Indexing.Index_vec.t) * (Tnode.t * Indexing.Index_vec.t)) option
(** The two plain reads of a product, in its operand order. *)

val factor :
  Low_level.scalar_t -> Tnode.t -> (Indexing.Index_vec.t * (Tnode.t * Indexing.Index_vec.t)) option
(** Where a product of two plain reads reads the node, and the other read. *)

(** {1 The normalizer} *)

type normalizer = {
  a_init : int;  (** The position of [m]'s initialization. *)
  a : int;  (** The max-reduction. *)
  c_init : int;  (** [l]'s zeroing. *)
  c : int;  (** The sum-reduction. *)
  m : Tnode.t;
  l : Tnode.t;
  x : Tnode.t;
  x_idcs : Indexing.Index_vec.t;
  rows : loop list;  (** The max-reduction's loops other than [t], in their order. *)
  t : loop;
  m_idcs : Indexing.Index_vec.t;
  l_idcs : Indexing.Index_vec.t;  (** [l]'s cell in the max-reduction's symbols. *)
  voc : vocabulary;  (** The max-reduction's roles and their extents. *)
  sig_x : signature;
  sig_m : signature;
  sig_l : signature;
  n : Tnode.t;  (** The shifted scores [x - m]. *)
  e : Tnode.t;  (** The exponential [exp n]. *)
  e_pos : int;  (** [e]'s pointwise definition. *)
  sig_e : signature;
}
(** [m := max over t of x; n := x - m; e := exp n; l := sum over t of e]. *)

val find_normalizer : routine -> int -> normalizer option
(** The normalizer whose max-reduction is the nest at the position. *)

val state_prec : Tnode.t -> Ops.prec
(** The precision of a scalar carried for the node: the node's, widened to f32. *)

val floor_at : Ops.prec -> Low_level.scalar_t -> Low_level.scalar_t
(** A running max read through the precision's lowest finite value, so that [-inf] never meets
    itself in a subtraction. *)

(** {1 The value pass} *)

type value_pass = {
  p_tn : Tnode.t;
  sig_p : signature;
  p_pos : int;  (** The probabilities' definition. *)
  v_pos : int;
  vp_voc : vocabulary;  (** The normalizer's vocabulary with the value width [Chan 0]. *)
  o_tn : Tnode.t;
  sig_o : signature;
  v_tn : Tnode.t;
  sig_v : signature;
}
(** [P := e / l; O += P * v]. *)

val find_value_pass : routine -> normalizer -> value_pass option
