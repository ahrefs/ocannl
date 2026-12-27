open Base
(** The code for operating on n-dimensional arrays. *)

module Lazy = Utils.Lazy
module Tn = Tnode
module Nd = Ndarray

let _get_local_debug_runtime = Utils.get_local_debug_runtime

[%%global_debug_log_level 0]

(* export OCANNL_LOG_LEVEL_ASSIGNMENTS=9 to enable debugging into the log_files/ directory. *)
[%%global_debug_log_level_from_env_var "OCANNL_LOG_LEVEL_ASSIGNMENTS"]

type init_data =
  | Broadcast of float
      (** Host-backed scalar fill of the inferred shape, including its committed padding. Unlike
          [Reshape], this does not constrain the number of elements. *)
  | Reshape of Ndarray.t
  | Keep_shape_no_padding of Ndarray.t
  | Padded of { data : Nd.t; padding : Ops.axis_padding array; padded_value : float }
[@@deriving sexp_of, equal]

type buffer = Node of Tn.t | Merge_buffer of Tn.t [@@deriving sexp_of, equal]

(** Resets a array by performing the specified computation or data fetching. *)
type fetch_op =
  | Constant of float
  | Constant_bits of int64  (** Direct bit representation, primarily for uint4x32 *)
  | Constant_fill of float array
      (** Fills in the numbers where the rightmost axis is contiguous. Primes shape inference to
          require the assigned tensor to have the same number of elements as the array, but in case
          of "leaky" shape inference, will loop over the values. This unrolls all assignments and
          should be used only for small arrays: a larger array is host data, which [Tensor] makes of
          a literal longer than [limit_constant_fill_size]. A node to be written from the host
          ([Context.set_values]) is data-backed, not a literal. *)
  | Range_over_offsets
      (** Fills in the offset number of each cell, i.e. how many cells away it is from the
          beginning, in the logical representation of the tensor node. (The actual in-memory
          positions in a buffer instantiating the node can differ.) *)
  | Slice of { batch_idx : Indexing.static_symbol; sliced : Tn.t }
  | Embed_symbol of Indexing.static_symbol
  | Embed_self_id  (** Embeds the id of the [array] field of the [Fetch] constructor. *)
  | Embed_dim of Indexing.variable_ref
[@@deriving sexp_of, equal]

type accum_rhs =
  | Ternop of { op : Ops.ternop; rhs1 : buffer; rhs2 : buffer; rhs3 : buffer }
  | Binop of { op : Ops.binop; rhs1 : buffer; rhs2 : buffer }
  | Unop of { op : Ops.unop; rhs : buffer }
  | Block of { op : Ops.unop; rhses : buffer array }
      (** [Block] and [Rev_sides] are the only assignment types that allow [Concat] axes in
          projections.

          Similar to [Unop] except it's a projection of potentially multiple tensors, e.g.
          concatenation or block tensor; or with just a single RHS, it can be a slice taking part of
          an argument axis or producing part of a result axis. The corresponding [projections] must
          use [Concat] in such a way that every choice of [Concat] components uses at most one of
          the [rhses] (note: none is allowed). Note: it is also allowed that there is no LHS (i.e.
          no valid LHS projection) for some choices of the [Concat] components. Every operand must
          be used by some choice, though: one no choice reaches is refused at lowering
          (gh-ocannl-2017). Each [Concat] index resolves by its own segments, so the two sides may
          list a component's segments in different orders and different subsets: [a^b^c => c^a]
          writes nothing for the choice of [b], and [a^c => a^b^c] reads no operand there
          (gh-ocannl-2087). *)
  | Rev_sides of { op : Ops.unop; lhses : buffer option array }
      (** Causes the [Accum_op] to completely reverse its semantics: left-hand side and right-hand
          side are swapped. [lhs] becomes the read-from tensor and [rhs], i.e. [lhses] above, become
          the written-to tensors. A [None] target skips that operand position without removing its
          projection or segment. This is needed in particular for gradients of mixed-gradient
          concatenation. *)
[@@deriving sexp_of, equal]

type leaf =
  | Accum_op of {
      initialize_neutral : bool;
      accum : Ops.binop;
      lhs : Tn.t;
      rhs : accum_rhs;
      projections : Indexing.projections Lazy.t;
      projections_debug : string;
    }
  | Set_vec_unop of {
      op : Ops.vec_unop;
      lhs : Tn.t;
      rhs : buffer;
      projections : Indexing.projections Lazy.t;
      projections_debug : string;
    }
  | Fetch of { array : Tn.t; fetch_op : fetch_op; dims : int array Lazy.t }
[@@deriving sexp_of]

type t =
  | Noop
  | Seq of t * t
  | Block_comment of string * t  (** Same as the given code, with a comment. *)
  | Leaf of leaf

(* Written by hand so a leaf prints as it did before [leaf] was split out of [t] (gh-ocannl-818):
   [Leaf] adds no layer to the diagnostics and traces that print a computation. *)
let rec sexp_of_t : t -> Sexp.t = function
  | Noop -> Sexp.Atom "Noop"
  | Seq (t1, t2) -> Sexp.List [ Atom "Seq"; sexp_of_t t1; sexp_of_t t2 ]
  | Block_comment (s, t) -> Sexp.List [ Atom "Block_comment"; sexp_of_string s; sexp_of_t t ]
  | Leaf leaf -> sexp_of_leaf leaf

type side = Fwd | Bprop [@@deriving sexp, compare, equal]

(* A code fragment generated from a tensor, identified by its owner node and side (gh-ocannl-1724):
   [(t.value, Fwd)] is [t]'s forward code, the code defining [t.value]; [(t.grad, Bprop)] is [t]'s
   backprop code, the code propagating FROM [t.grad] into its children's gradients -- which other
   fragments write too, so a fragment is not identified by the node it writes. *)
module Fragment = struct
  module T = struct
    type t = Tn.t * side [@@deriving compare, sexp_of]
  end

  include T
  include Comparator.Make (T)

  let describe ((tn, side) : t) =
    match side with
    | Fwd ->
        Stdlib.Format.asprintf "the forward code of %a (defining it)" Tn.Debug_name.pp
          (Tn.debug_name tn)
    | Bprop ->
        Stdlib.Format.asprintf "the backprop code propagating from %a" Tn.Debug_name.pp
          (Tn.debug_name tn)
end

type comp = {
  asgns : t;
  embedded_nodes : Set.M(Tn).t;
      (** The nodes in {!field-asgns} that are not in [embedded_nodes] need to already be in
          contexts linked with the {!comp}. *)
  owned : Set.M(Fragment).t;
      (** The tensor-generated code fragments this computation carries (gh-ocannl-1724). *)
  requires : Set.M(Fragment).t;
      (** The backprop fragments this computation's gradient writes flow into, which it does not
          carry itself: some routine of the lineage must own each one. *)
  zeroes : Set.M(Tn).t;
      (** The gradients whose tensor-generated zeroing this computation carries (gh-ocannl-1744). *)
  accumulates : Set.M(Tn).t;
      (** The gradients its tensor-generated backprop accumulates into (gh-ocannl-1744). *)
  accumulation_runs : int Map.M(Tn).t;
      (** The runs one reset spans, for a gradient accumulated into without zeroing it
          (gh-ocannl-1781); absent means one. *)
  persists : Set.M(Tn).t;
      (** The nodes whose written value this computation means to last across runs: an optimizer
          step (gh-ocannl-2027). *)
  placement_requests : (Tn.t * Tn.request) list;
      (** Per-computation placement and observation requests (ahrefs/ocannl#1000 Slice 9). *)
  seed_proposals : (Tn.t * Tn.seed_proposal * Tn.provenance) list;
      (** Test-only current-compile placement seeds (ahrefs/ocannl#1000 §3.5). *)
}
[@@deriving sexp_of]
(** Computations based on assignments. Note: the [arrayjit] library makes use of, but does not
    produce the {!field-embedded_nodes}, {!field-owned}, {!field-requires}, {!field-zeroes} and
    {!field-accumulates} associated to some given {!field-asgns}; [Context] checks [owned] and
    [requires] per compilation lineage, and [zeroes] and [accumulates] for the gradients two
    routines of a lineage share. *)

let no_fragments = Set.empty (module Fragment)
let no_nodes = Set.empty (module Tn)

let normalize_requests reqs =
  if List.is_empty reqs then [] else Tn.Request_map.to_list (Tn.Request_map.of_list reqs)

let merge_request_lists a b =
  match (a, b) with
  | [], [] -> []
  | a, [] -> normalize_requests a
  | [], b -> normalize_requests b
  | a, b ->
      Tn.Request_map.merge (Tn.Request_map.of_list a) (Tn.Request_map.of_list b)
      |> Tn.Request_map.to_list

let normalize_seed_list seeds =
  if List.is_empty seeds then []
  else
    let map =
      List.fold seeds
        ~init:(Map.empty (module Tn))
        ~f:(fun acc (tn, seed, prov) -> Map.set acc ~key:tn ~data:(seed, prov))
    in
    Map.to_alist map |> List.map ~f:(fun (tn, (seed, prov)) -> (tn, seed, prov))

let merge_seed_lists a b =
  match (a, b) with
  | [], [] -> []
  | a, [] -> normalize_seed_list a
  | [], b -> normalize_seed_list b
  | a, b -> normalize_seed_list (a @ b)

let comp ?(owned = no_fragments) ?(requires = no_fragments) ?(zeroes = no_nodes)
    ?(accumulates = no_nodes) ?(accumulation_runs = Map.empty (module Tn)) ?(persists = no_nodes)
    ?(placement_requests = []) ?(seed_proposals = []) ~embedded asgns =
  {
    asgns;
    embedded_nodes = embedded;
    owned;
    requires;
    zeroes;
    accumulates;
    accumulation_runs;
    persists;
    placement_requests = normalize_requests placement_requests;
    seed_proposals;
  }

let embed_node node = comp ~embedded:(Set.singleton (module Tn) node) Noop
let persisting nodes c = { c with persists = Set.union c.persists (Set.of_list (module Tn) nodes) }

let with_requests reqs c =
  if List.is_empty reqs then c
  else { c with placement_requests = merge_request_lists c.placement_requests reqs }

let merge_requests_from comps c =
  if List.is_empty comps then c
  else
    let req_map =
      List.fold comps ~init:(Tn.Request_map.of_list c.placement_requests) ~f:(fun acc other ->
          if List.is_empty other.placement_requests then acc
          else Tn.Request_map.merge acc (Tn.Request_map.of_list other.placement_requests))
    in
    let seed_proposals =
      List.fold comps ~init:c.seed_proposals ~f:(fun acc other ->
          merge_seed_lists acc other.seed_proposals)
    in
    { c with placement_requests = Tn.Request_map.to_list req_map; seed_proposals }

let require_virtual_nodes (c : comp) : Tn.t_set =
  List.fold c.placement_requests ~init:no_nodes ~f:(fun acc (tn, req) ->
      match req with Tn.Require_virtual -> Set.add acc tn | _ -> acc)

module For_tests = struct
  let with_seed_proposals seeds c =
    { c with seed_proposals = merge_seed_lists c.seed_proposals seeds }

  let without_requests pred c =
    {
      c with
      placement_requests = List.filter c.placement_requests ~f:(fun (tn, _) -> not (pred tn));
    }
end

let to_comp asgns = comp ~embedded:(Set.empty (module Tnode)) asgns
let empty_comp = to_comp Noop

(** The present buffers an [accum_rhs] mentions, in argument order. This is not one entry per
    projection slot: absent [Rev_sides] targets are omitted, so it must not be used for projection
    arity. For [Rev_sides] these are the WRITTEN-TO buffers -- the constructor reverses the
    assignment's roles -- so a caller that cares about the direction still matches [Rev_sides], but
    only for the direction. Destructuring the arities lives here and nowhere else: before, four
    traversals each repeated it, so a new [accum_rhs] constructor meant four silent omissions
    waiting to happen. *)
let buffers_of_accum_rhs : accum_rhs -> buffer list = function
  | Ternop { rhs1; rhs2; rhs3; _ } -> [ rhs1; rhs2; rhs3 ]
  | Binop { rhs1; rhs2; _ } -> [ rhs1; rhs2 ]
  | Unop { rhs; _ } -> [ rhs ]
  | Block { rhses; _ } -> Array.to_list rhses
  | Rev_sides { lhses; _ } -> Array.filter_opt lhses |> Array.to_list

(** Whether the assignment's roles are reversed: [Rev_sides]' buffers are written and its enclosing
    [Accum_op]'s [lhs] is read. *)
let is_rev_sides = function Rev_sides _ -> true | _ -> false

(* Documented in the interface: the queries below and the tests' finders share it. *)
let fold_leaves (asgns : t) ~init ~f =
  let rec loop acc = function
    | Noop -> acc
    | Seq (t1, t2) -> loop (loop acc t1) t2
    | Block_comment (_, t) -> loop acc t
    | Leaf leaf -> f acc leaf
  in
  loop init asgns

let iter_leaves (asgns : t) ~f = fold_leaves asgns ~init:() ~f:(fun () leaf -> f leaf)

(* Documented in the interface: an early return out of the one walk, not a second recursion. *)
let find_map_leaves (asgns : t) ~f =
  With_return.with_return (fun r ->
      iter_leaves asgns ~f:(fun leaf ->
          Option.iter (f leaf) ~f:(fun found -> r.return (Some found)));
      None)

(* Documented in the interface: preserves [Seq] / [Block_comment] scaffolding and calls [f] in
   execution order. *)
let filter_leaves (asgns : t) ~f =
  let rec loop = function
    | Noop -> Noop
    | Seq (t1, t2) ->
        let t1 = loop t1 in
        let t2 = loop t2 in
        Seq (t1, t2)
    | Block_comment (s, t) -> Block_comment (s, loop t)
    | Leaf leaf as t -> if f leaf then t else Noop
  in
  loop asgns

(* A slice falls back to the materializing copy loop unless ALL hold: - leading-axis,
   rank-drop-by-one (the only shape [Slice] produces): parent rank = child rank + 1 and the trailing
   dims match elementwise; - parent and child share the same precision: the copy loop silently
   converts precision (e.g. a float buffer sliced then reinterpreted as uint4x32), which a
   shared-storage alias cannot do; - the parent has backing storage (not [Virtual] /
   [Effectively_constant]); - parent and child are both unpadded (aliasing would otherwise break the
   padding contract). *)
let slice_alias_eligible ~(array : Tn.t) ~(sliced : Tn.t) : bool =
  let pdims = Lazy.force sliced.Tn.dims and cdims = Lazy.force array.Tn.dims in
  Indexing.Dims.length pdims = Indexing.Dims.length cdims + 1
  && Indexing.Dims.for_alli cdims ~f:(fun i d -> Indexing.Dims.get pdims (i + 1) = d)
  && Ops.equal_prec (Lazy.force array.Tn.storage_prec) (Lazy.force sliced.Tn.storage_prec)
  (* Declaration-level eligibility is necessary. A sealed parent can still refuse storage. *)
  && (not (Tn.known_virtual sliced))
  && (not (Tn.known_constant sliced))
  && Option.is_none (Tn.get_padding sliced)
  && Option.is_none (Tn.get_padding array)

(* Documented in the interface: [Context.compile] and [Train.sgd_update] refuse by this one rule. *)
let forward_fetched ?(fetched_elsewhere = fun _ -> false)
    ?(view_aliases = fun ~array:_ ~sliced:_ -> true) (comp : comp) =
  fold_leaves comp.asgns ~init:no_nodes ~f:(fun acc -> function
    | Fetch { array; fetch_op; _ } when Set.mem comp.owned (array, Fwd) -> (
        match fetch_op with
        | Slice { sliced; _ }
          when (not (Set.mem acc sliced || fetched_elsewhere sliced)) && view_aliases ~array ~sliced
          ->
            acc
        | _ -> Set.add acc array)
    (* Exhaustive on purpose: a new leaf kind must say whether it carries a node's forward code. *)
    | Fetch _ | Accum_op _ | Set_vec_unop _ -> acc)

let can_skip_accumulation ~projections =
  (* We can skip accumulation (use = instead of +=) only if the projection is injective *)
  Affine.is_injective projections

(** The nodes a routine of [asgns] can need a context buffer for: every node its leaves write, read
    or fetch, a slice-alias view's parent included (it backs the view). A superset: the compile that
    owns the lowering keeps those the routine's sealed placements put in a context
    ({!Tnode.Placements.in_context}). That filter also drops the alias views themselves
    (gh-ocannl-293 293a). *)
let%debug3_sexp context_candidates (asgns : t) : Tn.t_set =
  let open Utils.Set_O in
  let empty = Set.empty (module Tn) in
  let one tn = Set.singleton (module Tn) tn in
  let of_node = function Node rhs -> one rhs | Merge_buffer _ -> empty in
  fold_leaves asgns ~init:empty ~f:(fun acc leaf ->
      match leaf with
      | Accum_op { lhs; rhs; _ } ->
          Set.union_list
            (module Tn)
            (acc :: one lhs :: List.map (buffers_of_accum_rhs rhs) ~f:of_node)
      | Set_vec_unop { lhs; rhs; _ } -> acc + one lhs + of_node rhs
      | Fetch { array; fetch_op = Slice { sliced; _ }; _ } -> acc + one array + one sliced
      | Fetch { array; _ } -> acc + one array)

(** The subtraction term is private: unlike value reads it excludes non-virtual slice parents, which
    the materialization guess retains to back potential alias views; a slice parent already declared
    virtual ({!Tnode.known_virtual}) cannot alias and enters the subtraction term as a read instead
    (gh-ocannl-2921). Keep the original recursive subtraction, including its treatment of reads on
    either side of a [Seq]. *)
let%debug3_sexp guess_materialized (asgns : t) : Tn.t_set =
  let open Utils.Set_O in
  let empty = Set.empty (module Tn) in
  let one = Set.singleton (module Tn) in
  let of_node = function Node rhs -> one rhs | Merge_buffer _ -> empty in
  let leaf_io = function
    | Accum_op { lhs; rhs; _ } ->
        let buffers =
          List.fold (buffers_of_accum_rhs rhs) ~init:empty ~f:(fun acc buf -> acc + of_node buf)
        in
        (* [Rev_sides] reverses the roles: its buffers are written, and the assignment's [lhs] is
           what it reads. *)
        if is_rev_sides rhs then (one lhs, buffers) else (buffers, one lhs)
    | Set_vec_unop { lhs; rhs; _ } -> (of_node rhs, one lhs)
    (* A slice reads its parent and defines the slice view. Parent storage for a confirmed alias
       view is proposed during slice resolution ({!resolve_slices}/{!resolve_comp}), never guessed
       here, so a copy-fallback slice never forces parent materialization (ahrefs/ocannl#1000 Slice
       9). *)
    | Fetch { array; fetch_op = Slice { sliced; _ }; _ } -> (one sliced, one array)
    | Fetch { array; _ } -> (empty, one array)
  in
  let rec loop = function
    | Noop -> (empty, empty)
    | Seq (t1, t2) ->
        let i1, o1 = loop t1 in
        let i2, o2 = loop t2 in
        (i1 + i2, o1 + o2 - (i1 + i2))
    | Block_comment (_, t) -> loop t
    | Leaf leaf -> leaf_io leaf
  in
  snd (loop asgns)

(* Documented in the interface (gh-ocannl-2205). *)
let collect_value_reads (asgns : t) : Tn.t_set =
  let of_node acc = function Node rhs -> Set.add acc rhs | Merge_buffer _ -> acc in
  fold_leaves asgns
    ~init:(Set.empty (module Tn))
    ~f:(fun acc leaf ->
      match leaf with
      (* [Rev_sides] reverses the roles: the assignment's [lhs] is its source. *)
      | Accum_op { lhs; rhs; _ } when is_rev_sides rhs -> Set.add acc lhs
      | Accum_op { rhs; _ } -> List.fold (buffers_of_accum_rhs rhs) ~init:acc ~f:of_node
      | Set_vec_unop { rhs; _ } -> of_node acc rhs
      (* A copying slice reads its parent's cells; an alias view reads them where it is read. *)
      | Fetch { fetch_op = Slice { sliced; _ }; _ } -> Set.add acc sliced
      | Fetch _ -> acc)

(** All nodes that any assignment writes to (unlike {!guess_materialized}, nodes also read within
    [asgns] are included). *)
let collect_written (asgns : t) : Tn.t_set =
  let open Utils.Set_O in
  let empty = Set.empty (module Tn) in
  let one = Set.singleton (module Tn) in
  let of_node = function Node rhs -> one rhs | Merge_buffer _ -> empty in
  fold_leaves asgns ~init:empty ~f:(fun acc leaf ->
      match leaf with
      (* [Rev_sides] reverses the roles: the written-to nodes are its buffers, not the [lhs]. *)
      | Accum_op { rhs = Rev_sides _ as rhs; _ } ->
          List.fold (buffers_of_accum_rhs rhs) ~init:acc ~f:(fun acc buf -> acc + of_node buf)
      | Accum_op { lhs; _ } | Set_vec_unop { lhs; _ } -> acc + one lhs
      | Fetch { array; _ } -> acc + one array)

(** Every mentioned node, including slice parents and views, but excluding merge buffers. *)
let collect_mentioned asgns = Set.union (collect_value_reads asgns) (collect_written asgns)

(* Keep the pattern exhaustive so every new comp field gets a validity decision. *)
let comp_nodes
    {
      asgns;
      embedded_nodes;
      owned;
      requires;
      zeroes;
      accumulates;
      accumulation_runs;
      persists;
      placement_requests;
      seed_proposals;
    } =
  let fragment_nodes fragments =
    Set.map (module Tn) fragments ~f:(fun ((tn, _) : Fragment.t) -> tn)
  in
  let primary =
    Set.union_list
      (module Tn)
      [
        collect_mentioned asgns;
        embedded_nodes;
        fragment_nodes owned;
        fragment_nodes requires;
        zeroes;
        accumulates;
      ]
  in
  let policies =
    Map.fold accumulation_runs ~init:persists ~f:(fun ~key ~data:_ nodes -> Set.add nodes key)
  in
  let policies =
    List.fold placement_requests ~init:policies ~f:(fun nodes (tn, _) -> Set.add nodes tn)
  in
  let policies =
    List.fold seed_proposals ~init:policies ~f:(fun nodes (tn, _, _) -> Set.add nodes tn)
  in
  (primary, Set.diff policies primary)
[@@warning "@9"]

(* Documented in the interface. *)
let accumulates_from_zero (comp : comp) =
  let nodes buffers =
    List.filter_map buffers ~f:(function Node tn -> Some tn | Merge_buffer _ -> None)
  in
  let touched_by = function
    | Accum_op { lhs; rhs; _ } -> lhs :: nodes (buffers_of_accum_rhs rhs)
    | Set_vec_unop { lhs; rhs; _ } -> lhs :: nodes [ rhs ]
    | Fetch { array; fetch_op = Slice { sliced; _ }; _ } -> [ array; sliced ]
    | Fetch { array; _ } -> [ array ]
  in
  fst
  @@ fold_leaves comp.asgns ~init:(no_nodes, no_nodes) ~f:(fun (from_zero, touched) leaf ->
      let touches = touched_by leaf in
      let opened_from_zero =
        match leaf with
        | Accum_op { initialize_neutral = false; accum = Add | Sub | Or; lhs; rhs; _ }
          when (not (is_rev_sides rhs))
               && (not (Set.mem touched lhs))
               && not (List.mem (List.tl_exn touches) lhs ~equal:Tn.equal) ->
            Some lhs
        | Accum_op _ | Set_vec_unop _ | Fetch _ -> None
      in
      ( Option.fold opened_from_zero ~init:from_zero ~f:Set.add,
        List.fold touches ~init:touched ~f:Set.add ))

(* A view's storage: a [Slice] is taken on trust as an alias of its parent, as [forward_fetched]
   takes it where shapes may still be open. *)
let rec slice_storage parents tn =
  Option.value_map (Map.find parents tn) ~default:tn ~f:(slice_storage parents)

(* Documented in the interface. [built_from] maps a storage to the incoming values its current value
   is built from, keeping only the storages [comp] writes: nothing else can be recomputed, and it
   keeps these sets small on a large forward, whose every node is otherwise built from all its
   inputs. A write through a view is a write to its parent. *)
let forward_recomputed (comp : comp) =
  let parents =
    fold_leaves comp.asgns
      ~init:(Map.empty (module Tn))
      ~f:(fun parents -> function
        | Fetch { array; fetch_op = Slice { sliced; _ }; _ } ->
            Map.set parents ~key:array ~data:sliced
        (* Exhaustive on purpose: a new leaf kind must say whether it makes a view. *)
        | Fetch _ | Accum_op _ | Set_vec_unop _ -> parents)
  in
  let storage = slice_storage parents in
  let written = Set.map (module Tn) (collect_written comp.asgns) ~f:storage in
  let step built_from leaf =
    let current tn =
      let tn = storage tn in
      match Map.find built_from tn with
      | Some sources -> sources
      | None -> if Set.mem written tn then Set.singleton (module Tn) tn else no_nodes
    in
    let current_of buffers =
      List.filter_map buffers ~f:(function Node tn -> Some tn | Merge_buffer _ -> None)
      |> List.map ~f:current
      |> Set.union_list (module Tn)
    in
    let write built_from tn sources = Map.set built_from ~key:(storage tn) ~data:sources in
    match leaf with
    | Accum_op { initialize_neutral; accum; lhs; rhs; _ } -> (
        let keeps_old, takes_new =
          match Ops.binop_conditionality accum with
          | Ops.Only_first -> (not initialize_neutral, false)
          | Ops.Only_second -> (false, true)
          | Ops.Both_operands | Ops.Gated_second -> (not initialize_neutral, true)
        in
        let accumulated tn sources =
          Set.union
            (if takes_new then sources else no_nodes)
            (if keeps_old then current tn else no_nodes)
        in
        match rhs with
        | Rev_sides { lhses; _ } ->
            let sources = current lhs in
            Array.fold lhses ~init:built_from ~f:(fun built_from -> function
              | Some (Node tn) -> write built_from tn (accumulated tn sources)
              | None | Some (Merge_buffer _) -> built_from)
        | Binop { op; rhs1; rhs2 } ->
            let operands =
              match Ops.binop_conditionality op with
              | Ops.Only_first -> [ rhs1 ]
              | Ops.Only_second -> [ rhs2 ]
              | Ops.Both_operands | Ops.Gated_second -> [ rhs1; rhs2 ]
            in
            write built_from lhs (accumulated lhs (current_of operands))
        | Ternop _ | Unop _ | Block _ ->
            write built_from lhs (accumulated lhs (current_of (buffers_of_accum_rhs rhs))))
    | Set_vec_unop { lhs; rhs; _ } -> write built_from lhs (current_of [ rhs ])
    | Fetch { fetch_op = Slice _; _ } -> built_from
    | Fetch { array; _ } -> write built_from array no_nodes
  in
  let recomputed =
    Map.fold
      (fold_leaves comp.asgns ~init:(Map.empty (module Tn)) ~f:step)
      ~init:no_nodes
      ~f:(fun ~key:tn ~data:sources acc -> if Set.mem sources tn then acc else Set.add acc tn)
  in
  Map.fold parents ~init:recomputed ~f:(fun ~key:view ~data:_ acc ->
      if Set.mem recomputed (storage view) then Set.add acc view else acc)

let sequential l =
  Option.value ~default:Noop @@ List.reduce l ~f:(fun sts another_st -> Seq (sts, another_st))

(* gh-ocannl-1746: [owned] is a set, so a fragment carried by two members of one sequence would
   merge into a single entry while [asgns] runs it twice -- out of sight of [Context.compile]'s
   lineage check, which compares sets. Refused here, naming the fragment and the members. *)
let refuse_shared_fragments l shared =
  let listed =
    Set.to_list shared
    |> List.map ~f:(fun fragment ->
        let members =
          List.filter_mapi l ~f:(fun i c ->
              if Set.mem c.owned fragment then Some (Int.to_string (i + 1)) else None)
        in
        Printf.sprintf "%s (members %s)" (Fragment.describe fragment)
          (String.concat ~sep:", " members))
    |> String.concat ~sep:"; "
  in
  raise
  @@ Utils.User_error
       (Printf.sprintf
          "Assignments.sequence: a tensor's code fragment occurs in more than one member of this \
           sequence (members counted from 1): %s. A backprop fragment accumulates into its \
           operands' gradients, so a second copy double-counts them; a second forward copy \
           recomputes, re-running any state update the forward carries. Sequence each fragment \
           once: a computation that embeds a fragment already carries it (Train.grad_update \
           carries its loss's forward and backprop code); in [%%cd], a statement naming a \
           forward-root tensor embeds its forward code, and statements are built in source order, \
           so an explicit [t.forward] after a statement naming [t] is a second copy -- drop it, or \
           move it first."
          listed)

(* A view's storage as construction records it ([Tn.slice_of], set eagerly): the parent a write
   through it reaches, taken on trust as [forward_recomputed] takes a view of its own comp. *)
let rec construction_storage tn =
  match Tn.slice_of tn with Some (parent, _) -> construction_storage parent | None -> tn

(* Documented in the interface. Over the whole computation, so how its members are grouped does not
   matter. *)
let persists_undone (comp : comp) =
  if Set.is_empty comp.persists then no_nodes
  else
    let recomputed = Set.map (module Tn) (forward_recomputed comp) ~f:construction_storage in
    Set.filter comp.persists ~f:(fun tn -> Set.mem recomputed (construction_storage tn))

let sequence l =
  let owned, shared =
    List.fold l ~init:(no_fragments, no_fragments) ~f:(fun (owned, shared) c ->
        (Set.union owned c.owned, Set.union shared (Set.inter owned c.owned)))
  in
  if not (Set.is_empty shared) then refuse_shared_fragments l shared;
  {
    asgns = sequential (List.map l ~f:(fun c -> c.asgns));
    embedded_nodes = Set.union_list (module Tn) (List.map l ~f:(fun c -> c.embedded_nodes));
    owned;
    requires = Set.union_list (module Fragment) (List.map l ~f:(fun c -> c.requires));
    zeroes = Set.union_list (module Tn) (List.map l ~f:(fun c -> c.zeroes));
    accumulates = Set.union_list (module Tn) (List.map l ~f:(fun c -> c.accumulates));
    accumulation_runs =
      (* A member accumulating into a stated gradient without zeroing it, and stating nothing, takes
         its implicit one into the minimum. *)
      List.fold l
        ~init:(Map.empty (module Tn))
        ~f:(fun runs c ->
          Map.merge_skewed runs c.accumulation_runs ~combine:(fun ~key:_ -> Int.min))
      |> Map.mapi ~f:(fun ~key:g ~data:runs ->
          if
            List.exists l ~f:(fun c ->
                Set.mem c.accumulates g
                && (not (Set.mem c.zeroes g))
                && not (Map.mem c.accumulation_runs g))
          then 1
          else runs);
    persists = Set.union_list (module Tn) (List.map l ~f:(fun c -> c.persists));
    placement_requests =
      List.fold l ~init:Tn.Request_map.empty ~f:(fun acc c ->
          if List.is_empty c.placement_requests then acc
          else Tn.Request_map.merge acc (Tn.Request_map.of_list c.placement_requests))
      |> Tn.Request_map.to_list;
    seed_proposals = List.fold l ~init:[] ~f:(fun acc c -> merge_seed_lists acc c.seed_proposals);
  }

let collect_neutral_elem (asgns : t) : float option =
  let folded =
    fold_leaves asgns ~init:None ~f:(fun acc leaf ->
        match leaf with
        | Accum_op { accum; _ } -> (
            let neutral = Ops.neutral_elem accum in
            match acc with
            | None -> Some (Some neutral)
            | Some (Some v) when Float.( = ) v neutral -> acc
            | Some (Some _) -> Some None
            | Some None -> acc)
        | Set_vec_unop _ | Fetch _ -> acc)
  in
  match folded with None -> None | Some v -> v

let limit_constant_fill_size () = Utils.registered_int ~arg_name:"limit_constant_fill_size"

(* The assignment named by [to_low_level]'s slice-alias refusal (gh-ocannl-1485). *)
let describe_leaf : leaf -> string = function
  | Accum_op { lhs; rhs; _ } ->
      let form =
        match rhs with
        | Ternop _ -> "Ternop"
        | Binop _ -> "Binop"
        | Unop _ -> "Unop"
        | Block _ -> "Block"
        | Rev_sides _ -> "Rev_sides"
      in
      Stdlib.Format.asprintf "Accum_op (%s) with lhs %a" form Tn.Debug_name.pp (Tn.debug_name lhs)
  | Set_vec_unop { lhs; _ } ->
      Stdlib.Format.asprintf "Set_vec_unop into %a" Tn.Debug_name.pp (Tn.debug_name lhs)
  | Fetch { array; fetch_op; _ } ->
      let op =
        match fetch_op with
        | Constant c -> "Constant " ^ Float.to_string c
        | Constant_bits _ -> "Constant_bits"
        | Constant_fill _ -> "Constant_fill"
        | Range_over_offsets -> "Range_over_offsets"
        | Slice _ -> "Slice"
        | Embed_symbol _ -> "Embed_symbol"
        | Embed_self_id -> "Embed_self_id"
        | Embed_dim _ -> "Embed_dim"
      in
      Stdlib.Format.asprintf "Fetch (%s) into %a" op Tn.Debug_name.pp (Tn.debug_name array)

type resolved = { code : t; optim_ctx : Low_level.optimize_ctx } [@@deriving sexp_of]

let resolved_placements r = r.optim_ctx.placements
let resolved_code r = r.code

let format_placement_refusal (refusal : Tn.Placements.refusal) : string =
  match refusal with
  | Already_sealed { node; inherited; inherited_by; proposed; proposed_by } ->
      Stdlib.Format.asprintf
        "Placement request conflict for %a: node is already sealed %s (by %s), incompatible with \
         %s (by %s)"
        Tn.Debug_name.pp (Tn.debug_name node)
        (Sexp.to_string (Tn.sexp_of_decision inherited))
        (Tn.provenance_to_string inherited_by)
        (Sexp.to_string
           (match proposed with
           | `Decision d -> Tn.sexp_of_decision d
           | `Never_virtual -> Sexp.Atom "Never_virtual"))
        (Tn.provenance_to_string proposed_by)
  | Incompatible_constraint { node; prior; prior_by; proposed; proposed_by } ->
      Stdlib.Format.asprintf
        "Placement request conflict for %a: prior constraint %s (by %s) is incompatible with %s \
         (by %s)"
        Tn.Debug_name.pp (Tn.debug_name node)
        (Sexp.to_string
           (match prior with
           | `Never_virtual -> Sexp.Atom "Never_virtual"
           | `Current_virtual -> Sexp.Atom "Current_virtual"
           | `Fixed_intent d -> Tn.sexp_of_decision d))
        (Tn.provenance_to_string prior_by)
        (Sexp.to_string
           (match proposed with
           | `Decision d -> Tn.sexp_of_decision d
           | `Never_virtual -> Sexp.Atom "Never_virtual"))
        (Tn.provenance_to_string proposed_by)
  | Observable_cannot_be_local { node; proposed_by } ->
      Stdlib.Format.asprintf
        "Placement request conflict for %a: an observable node cannot be placed Local (by %s)"
        Tn.Debug_name.pp (Tn.debug_name node)
        (Tn.provenance_to_string proposed_by)

let apply_requests_exn plc ?requests () =
  match Tn.Placements.apply_requests plc ?requests () with
  | Ok plc -> plc
  | Error refusal -> raise (Utils.User_error (format_placement_refusal refusal))

let apply_seed_proposals_exn plc seed_proposals =
  match Tn.Placements.For_internal.apply_seed_proposals plc seed_proposals with
  | Ok plc -> plc
  | Error refusal -> raise (Utils.User_error (format_placement_refusal refusal))

let resolve_slices (ctx : Low_level.optimize_ctx) code =
  let resolve_slice plc = function
    | Fetch { array; fetch_op = Slice { batch_idx; sliced }; _ }
      when slice_alias_eligible ~array ~sliced
           && (not (Tn.Placements.known_virtual plc sliced))
           && (not (Tn.Placements.is_require_virtual plc sliced))
           && not (Tn.Placements.is_inline_preferred plc sliced) -> (
        (* A sealed Virtual or Local parent cannot back a view. The copy loop can inline a virtual
           parent's stored computation. A cross-routine Local read still fails. *)
        match
          Tn.Placements.propose_alias plc array ~parent:sliced ~batch_idx
            ~provenance:(Site "27:slice-alias-parent")
        with
        | Ok next -> next
        | Error _ -> plc)
    | Fetch _ | Accum_op _ | Set_vec_unop _ -> plc
  in
  let placements = fold_leaves code ~init:ctx.placements ~f:resolve_slice in
  { code; optim_ctx = { ctx with placements } }

let rec backing_parent plc tn =
  match Tn.Placements.alias_of_open plc tn with
  | Some (parent, _) -> backing_parent plc parent
  | None -> tn

let resolve_comp (ctx : Low_level.optimize_ctx) (comp : comp) =
  (* Validate direct request consistency before touching slice shapes. *)
  let _normalized = Tn.Request_map.of_list comp.placement_requests in
  let pre_requests, deferred_slice_requests =
    List.partition_tf comp.placement_requests ~f:(fun (tn, req) ->
        if not (Tn.is_slice tn) then true
        else
          match req with
          | Tn.Inline | Tn.Footprint | Tn.Require_virtual -> true
          | Tn.Materialize | Tn.Observe -> false)
  in
  let placements = apply_requests_exn ctx.placements ~requests:pre_requests () in
  let placements = apply_seed_proposals_exn placements comp.seed_proposals in
  let resolved = resolve_slices { ctx with placements } comp.asgns in
  let placements =
    if List.is_empty deferred_slice_requests then resolved.optim_ctx.placements
    else
      let plc = resolved.optim_ctx.placements in
      let redirected =
        List.map deferred_slice_requests ~f:(fun (tn, req) -> (backing_parent plc tn, req))
      in
      apply_requests_exn plc ~requests:redirected ()
  in
  { resolved with optim_ctx = { resolved.optim_ctx with placements } }

(* The lowering of {!to_low_level}, as named stages. The loop-nest half, from here to
   [with_product_loops], builds loop nests from [Indexing.projections] and names no type of this
   file ([t], [leaf], [buffer], [accum_rhs]) in any signature: it is the projection-to-nest builder
   gh-ocannl-852 can move below the assignments layer. The comp half, from [get] on, lowers the
   leaves of [t] through it. The stages share [placements] and [static_indices]. *)

(* gh-490 symbolic extents: wrap a loop body in [index < value] when the loop iterates a
   symbolic-extent axis AND the extent's symbol is among the routine's bindings (so the value is a
   kernel parameter). An unbound extent symbol keeps the maximum-extent semantics: the loop covers
   the whole (max-sized) buffer, exactly as if the extent were written concretely. *)
let bound_extent ~static_indices ~(projections : Indexing.projections) iter =
  match
    List.Assoc.find projections.extent_syms ~equal:(Option.equal Indexing.equal_symbol) (Some iter)
  with
  | Some sym when List.mem static_indices sym ~equal:Indexing.equal_static_symbol -> Some sym
  | _ -> None

let guard_below_extent ~index (sym : Indexing.static_symbol) body =
  let iprec = Ops.index_prec () in
  let cond =
    Low_level.Binop
      ( Ops.Cmplt,
        (Low_level.Embed_index (Indexing.Iterator index), iprec),
        (Low_level.Embed_index (Indexing.Iterator sym.Indexing.static_symbol), iprec) )
  in
  Low_level.If { cond = (cond, iprec); body }

let extent_guard ~static_indices ~(projections : Indexing.projections) ~index ~iter body =
  match bound_extent ~static_indices ~projections iter with
  | Some sym -> guard_below_extent ~index sym body
  | None -> body

(* Apply left padding offsets to convert from semantic to buffer indices. Semantic indices can be
   negative (e.g., -1 for convolution padding), but buffer indices must be non-negative. Adding
   left_padding converts semantic to buffer space.

   A [Concat] axis cannot arrive here: the loop nest around this access iterates a concatenation's
   segments one at a time, so what reaches an access index is the segment's own iterator. Shifting
   the axis would have to shift every segment's loop bounds instead, which is not a rewrite of one
   index -- hence the explicit refusal rather than a guess. *)
let apply_padding_offset (tn : Tn.t) (idcs : Indexing.Index_vec.t) : Indexing.Index_vec.t =
  match Tn.get_padding tn with
  | None -> idcs
  | Some (padding_arr, _) ->
      Indexing.Index_vec.mapi idcs ~f:(fun i idx ->
          if i >= Array.length padding_arr then idx
          else
            let left_pad = padding_arr.(i).Ops.left in
            if left_pad = 0 then idx
            else
              match idx with
              | Fixed_idx n -> Fixed_idx (n + left_pad)
              | Iterator s -> Indexing.affine ~symbols:[ (1, s) ] ~offset:left_pad
              | Affine { symbols; offset } -> Indexing.affine ~symbols ~offset:(offset + left_pad)
              | Sub_axis -> Sub_axis
              | Concat _ ->
                  raise
                  @@ Utils.User_error
                       (Stdlib.Format.asprintf
                          "Assignments.to_low_level: a concatenated axis cannot carry a padding \
                           shift (node %a, axis %d); the segments of a concatenation are iterated \
                           one loop each, so an access index is always a segment's own iterator"
                          Tn.Debug_name.pp (Tn.debug_name tn) i))

let is_padded tn = Option.is_some (Tn.get_padding tn)

(* gh-504 clamped windows: a padded ([=]-mode) max-family window spec registers no margin demand
   (see [Row_proj.solve_proj_equations]'s [clamp_padded]), so its semantic indices can escape the
   operand's valid region; the clamp is rendered here as a range guard on the accumulation statement
   — an out-of-range position contributes the accumulation identity, which is the same as not
   visiting it. [index_interval] bounds a semantic index over the loop ranges of its symbols;
   [`Unbounded] when a symbol's range is unknown (e.g. a static routine binding), leaving the access
   unguarded (conservative: such accesses are in-range by construction). A bound the host integer
   cannot represent is [`Overflow], never a wrapped range: a wrapped bound can look in range and
   drop a guard the access needs, so the caller keeps both guards. *)
let index_interval ~sizes (idx : Indexing.axis_index) =
  match Indexing.affine_terms idx with
  | None -> `Unbounded
  | Some form -> (
      match
        Indexing.affine_range
          ~range:(fun s -> Option.map (Map.find sizes s) ~f:(fun d -> (0, d - 1)))
          form
      with
      | Bounded range -> `Bounded range
      | Unbounded -> `Unbounded
      | Overflow -> `Overflow)

(* Range-guard conditions for the axes of an access at (semantic, pre-padding-shift) [idcs] that can
   escape the operand's valid region [0, N) — unless the escape is covered by committed margins
   holding this accumulation's neutral element (the physical-halo mechanism). A covered READ is
   exact: the margins hold the neutral element, so the escaped positions contribute the identity. A
   covered WRITE (a padded window's transpose: a padded convolution's input gradient) stores the
   padding positions' contributions into the margins; it stays unguarded so the hot loop carries no
   per-element test, and sets [covered_write], whose writer re-establishes the committed value after
   its loop nest (gh-ocannl-1496, [margin_restores]). *)
let clamp_conds ?covered_write ~accum ~sizes (tn : Tn.t) (idcs : Indexing.Index_vec.t) :
    Low_level.scalar_arg list =
  let padding = Tn.get_padding tn in
  let sem_dims = Tn.dims_without_padding tn in
  let idcs, sem_dims =
    if Indexing.Index_vec.exists idcs ~f:(function Indexing.Sub_axis -> true | _ -> false) then (
      (* Sub_axis indices describe one flat address, not independently bounded coordinates. The
         renderer retains each axis's stride while dropping Sub_axis's contribution. *)
      (match padding with
      | Some (pads, _) when Array.exists pads ~f:(fun p -> p.Ops.left <> 0 || p.Ops.right <> 0) ->
          raise
          @@ Utils.User_error
               "Flattened Sub_axis access to a padded tensor has no supported logical-to-physical \
                layout; materialize an unpadded copy before flattening"
      | _ -> ());
      let flat_idx = Indexing.reflect_projection ~dims:sem_dims ~projection:idcs in
      let flat_dim =
        (* Right-to-left order matches [reflect_projection]'s stride fold so a trailing zero
           dimension agrees with it instead of overflowing a prefix product. *)
        match Indexing.Checked.Int.product (List.rev (Array.to_list sem_dims)) with
        | Some n -> n
        | None ->
            invalid_arg
              (Printf.sprintf "Assignments.clamp_conds: flattened extent for dims %s overflows int"
                 (Indexing.dims_to_string sem_dims))
      in
      (Indexing.Index_vec.singleton flat_idx, [| flat_dim |]))
    else (idcs, sem_dims)
  in
  let iprec = Ops.index_prec () in
  let embed idx = (Low_level.Embed_index idx, iprec) in
  List.filter_mapi (Indexing.Index_vec.to_list idcs) ~f:(fun i idx ->
      if i >= Array.length sem_dims then None
      else
        match index_interval ~sizes idx with
        | `Unbounded -> None
        | (`Bounded _ | `Overflow) as range -> (
            let n = sem_dims.(i) in
            let below, above =
              match range with `Bounded (lo, hi) -> (lo < 0, hi >= n) | `Overflow -> (true, true)
            in
            if not (below || above) then None
            else
              let covered =
                match (padding, range) with
                | Some (pads, v), `Bounded (lo, hi) ->
                    i < Array.length pads
                    && Float.(v = Ops.neutral_elem accum)
                    && lo >= -pads.(i).Ops.left
                    && hi < n + pads.(i).Ops.right
                | _ -> false
              in
              if covered then (
                Option.iter covered_write ~f:(fun r -> r := true);
                None)
              else
                (* One canonical shape per role: a lower bound is a direct [0 <= idx], an upper
                   bound the strict [idx < n]. *)
                let lower =
                  if below then
                    Some (Low_level.Binop (Ops.Cmple, embed (Indexing.Fixed_idx 0), embed idx))
                  else None
                in
                let upper =
                  if above then
                    Some (Low_level.Binop (Ops.Cmplt, embed idx, embed (Indexing.Fixed_idx n)))
                  else None
                in
                match (lower, upper) with
                | Some l, Some u -> Some (Low_level.Binop (Ops.And, (l, iprec), (u, iprec)), iprec)
                | Some c, None | None, Some c -> Some (c, iprec)
                | None, None -> None))

let and_all (conds : Low_level.scalar_arg list) : Low_level.scalar_arg =
  List.reduce_exn conds ~f:(fun a b -> (Low_level.Binop (Ops.And, a, b), Ops.index_prec ()))

(* Redirect a slice-alias view to its parent: a read/write of the alias at [idcs] becomes a
   read/write of the parent at [batch_idx :: idcs] -- exactly the index the materializing copy loop
   used to build for its RHS. Recursive to cover (currently impossible) alias chains. The parent is
   unpadded by alias eligibility, so the downstream padding logic runs correctly against it
   (gh-ocannl-293 293a). *)
let rec resolve_alias ~placements (tn : Tn.t) (idcs : Indexing.Index_vec.t) :
    Tn.t * Indexing.Index_vec.t =
  match Tn.Placements.alias_of_open placements tn with
  | Some (parent, { static_symbol; _ }) ->
      resolve_alias ~placements parent
        (Indexing.Index_vec.append
           (Indexing.Index_vec.singleton (Indexing.Iterator static_symbol))
           idcs)
  | None -> (tn, idcs)

(* Scalar projections can spell the one cell as [] or [0]. Lowered accesses use the rank of the
   resolved buffer, so consumers can compare or substitute their indices. *)
let conform_rank (tn : Tn.t) (idcs : Indexing.Index_vec.t) =
  let dims = Lazy.force tn.dims in
  let idcs =
    match (Indexing.Index_vec.length idcs, Indexing.Dims.length dims) with
    | 0, 1 when Indexing.Dims.get dims 0 = 1 -> Indexing.Index_vec.singleton (Indexing.Fixed_idx 0)
    | 1, 0 when Indexing.equal_axis_index (Indexing.Index_vec.get idcs 0) (Fixed_idx 0) ->
        Indexing.Index_vec.empty
    | _ -> idcs
  in
  (if Indexing.Index_vec.length idcs <> Indexing.Dims.length dims then
     let dims = Indexing.Dims.to_string dims in
     let idcs = Sexp.to_string_hum ([%sexp_of: Indexing.Index_vec.t] idcs) in
     invalid_arg
       (Stdlib.Format.asprintf "Assignments.to_low_level: indexing mismatch for %a: shape %s vs. %s"
          Tn.Debug_name.pp (Tn.debug_name tn) dims idcs));
  idcs

(* Conform at the view, before [resolve_alias] prepends its batch index: the parent's rank is the
   view's plus one ([slice_alias_eligible]), so the empty projection on a [1] view of a [3; 1]
   parent addresses parent[batch, 0], and [0] on a rank-0 view of a [3] parent addresses
   parent[batch]. On a node that is no view this is [conform_rank] alone. *)
let resolve_view ~placements (tn : Tn.t) (idcs : Indexing.Index_vec.t) =
  resolve_alias ~placements tn (conform_rank tn idcs)

let set ~placements ?clamp ?margin_writes (tn : Tn.t) (idcs : Indexing.Index_vec.t)
    (llsc : Low_level.scalar_t) : Low_level.t =
  (* Write-through a slice-alias view goes to the parent buffer (gh-ocannl-293 293a). *)
  let tn, idcs = resolve_view ~placements tn idcs in
  Option.iter clamp ~f:(fun (accum, sizes, conds) ->
      let covered_write = ref false in
      conds := clamp_conds ~covered_write ~accum ~sizes tn idcs @ !conds;
      if !covered_write then
        Option.iter margin_writes ~f:(fun r ->
            if not (List.mem !r tn ~equal:Tn.equal) then r := tn :: !r));
  let idcs = if is_padded tn then apply_padding_offset tn idcs else idcs in
  Low_level.Set { tn; idcs; llsc; debug = "" }

let reset_padding_regions tn neutral_value : Low_level.t list =
  match Tn.get_padding tn with
  | None -> []
  | Some (padding_arr, _) ->
      Low_level.Comment
        (Stdlib.Format.asprintf "reset padding margins of %a to %s" Tnode.Debug_name.pp
           (Tnode.debug_name tn) (Float.to_string neutral_value))
      :: [
           Low_level.loop_over_padding_region ~dims:(Tn.dims_array tn) ~padding:padding_arr
             ~body:(fun idcs ->
               (* Leave [debug] blank so [C_syntax.resolve_store_source] renders padding-reset
                  stores through the batch-wide [Low_level.store_source_printer], matching the
                  node's other stores. *)
               Low_level.Set { tn; idcs; llsc = Low_level.Constant neutral_value; debug = "" });
         ]

(* The fill of a padded node's margins with its committed value; nothing for an unpadded node. *)
let margin_fill tn =
  match Tn.get_padding tn with Some (_, v) -> reset_padding_regions tn v | None -> []

(* gh-ocannl-1496: the margins a writer stored into through a covered (unguarded) window write --
   the padding positions' contributions of a padded window's transpose -- are restored to the
   committed value right after its loop nest, so that the contract the leading resets serve holds
   after the writer too: a padded node's margins hold its padding value whenever no writer is
   running. Without it a reader of the node through the same padded window (a [%cd] assignment
   reading a gradient through a padded convolution) read the contributions as data. Each node is
   restored once, with fresh loop symbols (a second [reset_padding_regions] call, never the leading
   resets' statements again: a binder shared by sibling loops is misread, gh-ocannl-1384), in the
   order the writes were lowered (gh-ocannl-1974: [margin_writes] is consed; a uid sort made the
   statements follow the order the nodes were created in). *)
let margin_restores (margin_writes : Tn.t list ref) : Low_level.t list =
  List.stable_dedup (List.rev !margin_writes) ~compare:Tn.compare |> List.concat_map ~f:margin_fill

(* An accumulation's nest between the margin fills of the nodes it writes ([padding_resets]) and the
   restores of the margins its window writes landed in. *)
let with_margin_fills ~padding_resets ~margin_writes for_loops =
  let restores = margin_restores margin_writes in
  if List.is_empty padding_resets && List.is_empty restores then for_loops
  else Low_level.unflat_lines (padding_resets @ [ for_loops ] @ restores)

let default_padding_before array llc = Low_level.unflat_lines @@ margin_fill array @ [ llc ]

(* [fill array dims value] stores [value idcs] at every cell of [array], after its margin fill. *)
let fill ~placements array dims value =
  default_padding_before array
  @@ Low_level.loop_over_dims dims ~body:(fun idcs -> set ~placements array idcs (value idcs))

(* The two accumulation walkers' statement, [loop_accum]'s and [loop_accum_rev]'s alike. A read
   clamped out of range ([rhs_conds]) contributes the accumulation identity: exactly the semantics
   of a padded window spec, so clamping is semantically exact (gh-504). The target [tn] is stored to
   when [store_only], else read ([current]) and accumulated into; an out-of-range write target
   ([lhs_conds], the transposed clamp of a backward scatter) skips the whole statement. *)
let accumulate ~placements ~accum ~fresh_sizes ~lhs_conds ~rhs_conds ~margin_writes ~store_only tn
    idcs ~current value : Low_level.t =
  let value =
    match !rhs_conds with
    | [] -> value
    | conds ->
        let cond, _ = and_all conds in
        Low_level.apply_op (Ops.Ternop Ops.Where)
          [| cond; value; Low_level.neutral_scalar (Lazy.force tn.Tn.storage_prec) accum |]
  in
  let clamp = (accum, fresh_sizes, lhs_conds) in
  let stmt =
    if store_only then set ~placements ~clamp ~margin_writes tn idcs value
    else
      set ~placements ~clamp ~margin_writes tn idcs
      @@ Low_level.apply_op (Ops.Binop accum) [| current (); value |]
  in
  match !lhs_conds with [] -> stmt | conds -> Low_level.If { cond = and_all conds; body = stmt }

(* gh-ocannl-764: the product-loop machinery, written once. [Empty_block] is raised while
   substituting an index that needs a product iterator the current block did not descend into -- the
   index belongs to a different concat segment, so this block contributes no statement for it. That
   is what a partial block is, and it cannot define an access that needs two segments at once:
   [loop_accum] refuses an operand no block reached (gh-ocannl-2017). A [Concat] index that does not
   list the block's segment is the same case (gh-ocannl-2087): [a^b^c => a^c] writes nothing from
   the [b] block, [a^c => a^b^c] has no operand there. *)
exception Empty_block

(* The per-block substitution from product iterators to this block's fresh loop symbols, plus the
   loop widths of those fresh symbols (the gh-504 clamp bounds). Fresh loop symbols are needed
   because product iterators may be shared across different operations/tensors, but each lowered
   operation needs private loop symbols to avoid conflicts in low_level.ml's symbol-to-tensor
   tracking. [block_iters] are the product iterators of the segments descended into, [rev_iters]
   their loop symbols in reverse (innermost-first) order.

   [on_concat] is the one policy the three walkers below legitimately disagree on: the two
   accumulation walkers RESOLVE a [Concat] index to its active segment plus that segment's offset
   (this is what eliminates [Concat] during lowering), while [Set_vec_unop] REJECTS one. Each index
   resolves by its own symbols, so two sides of an assignment may list the segments of one product
   component in different orders ([a^b^c => c^b^a]) or list different subsets of them ([a^b^c =>
   c^a]): a segment an index does not list is a block that index takes no part in. *)
let block_subst ~(iter_sizes : int Map.M(Indexing.Symbol).t) ~all_prod_iters ~on_concat
    ~(block_iters : Indexing.symbol array) ~(rev_iters : Indexing.symbol list) =
  let subst_map =
    let loop_iters = Array.of_list_rev rev_iters in
    Array.map2_exn block_iters loop_iters ~f:(fun block_iter loop_iter -> (block_iter, loop_iter))
    |> Array.to_list
    |> Map.of_alist_exn (module Indexing.Symbol)
  in
  (* The flat offset at which [active]'s segment starts within its concatenated axis. *)
  let concat_offset_for syms active =
    let _, offset =
      List.fold syms ~init:(0, None) ~f:(fun (cumul, found) s ->
          let size =
            match Map.find iter_sizes s with
            | Some v -> v
            | None ->
                raise
                @@ Utils.User_error
                     ("concat_offset_for: iterator symbol " ^ Indexing.symbol_ident s
                    ^ " absent from projection iter_sizes; a projection component was dropped")
          in
          if Indexing.equal_symbol s active then (cumul + size, Some cumul)
          else (cumul + size, found))
    in
    Option.value ~default:0 offset
  in
  let inactive s =
    Set.mem all_prod_iters s && not (Array.mem ~equal:Indexing.equal_symbol block_iters s)
  in
  let subst_index = function
    | (Indexing.Fixed_idx _ | Indexing.Sub_axis) as idx -> idx
    | Indexing.Iterator s when inactive s -> raise Empty_block
    | Indexing.Affine { symbols; _ } when List.exists symbols ~f:(fun (_, s) -> inactive s) ->
        raise Empty_block
    | (Indexing.Iterator _ | Indexing.Affine _) as idx ->
        Indexing.rename_symbols idx ~f:(fun s -> Option.value ~default:s (Map.find subst_map s))
    | Indexing.Concat syms -> (
        match on_concat with
        | `Reject who -> raise @@ Utils.User_error ("Concat indexing not supported in " ^ who)
        | `Resolve (role, (components : Indexing.component array)) -> (
            let owner s =
              Array.find_mapi components ~f:(fun i comp ->
                  Option.some_if (List.exists comp ~f:(fun (_, s') -> Indexing.equal_symbol s s')) i)
            in
            (* A segment has one loop symbol, so a concatenation listing it twice would read or
               write one of its copies only, at the last copy's offset. Shape refuses the spec; this
               refuses any other route to such an index. *)
            if List.contains_dup syms ~compare:Indexing.compare_symbol then
              raise
              @@ Utils.User_error
                   ("Concat index lists a segment twice during " ^ role
                  ^ " lowering: a segment has one loop symbol, so only one copy would be used");
            (* Find the active segment (the one this block descended into) and resolve to its loop
               symbol, shifted by the segment's offset within the concatenated axis. *)
            let active =
              List.find_map syms ~f:(fun s ->
                  if Array.mem ~equal:Indexing.equal_symbol block_iters s then
                    Option.map (Map.find subst_map s) ~f:(fun s' -> (s', concat_offset_for syms s))
                  else None)
            in
            match active with
            | Some (s', 0) -> Indexing.Iterator s'
            | Some (s', offset) -> Indexing.affine ~symbols:[ (1, s') ] ~offset
            | None -> (
                (* The index's segments are those of one product component, and the block descended
                   into another of its segments, which the index does not list: the index takes no
                   part in this block (gh-ocannl-2087). Any other unresolved [Concat] -- symbols of
                   several components, or of none -- is a projection inference got wrong, and
                   turning it into a skipped write would hide that. *)
                match List.map syms ~f:owner with
                | Some i :: rest when List.for_all rest ~f:(Option.equal Int.equal (Some i)) ->
                    raise Empty_block
                | _ ->
                    raise
                    @@ Utils.User_error
                         ("Concat index could not be resolved to an active component during " ^ role
                        ^ " lowering: its segments are not the segments of one product component")))
        )
  in
  let fresh_sizes =
    Map.fold subst_map
      ~init:(Map.empty (module Indexing.Symbol))
      ~f:(fun ~key ~data acc ->
        match Map.find iter_sizes key with Some d -> Map.set acc ~key:data ~data:d | None -> acc)
  in
  (subst_index, fresh_sizes)

let segment_width (projections : Indexing.projections) sym =
  Array.find_map projections.components
    ~f:(List.find_map ~f:(fun (d, s) -> Option.some_if (Indexing.equal_symbol s sym) d))

(* Which operand each segment of a single LHS [Concat] selects, when there is one per operand: the
   operand at the segment's position (Shape refuses operands out of order). An operand that names no
   segment is a width-1 one, whose axis indexes at [Fixed_idx 0]. Any other operand -- naming
   another segment, or none where its position's segment is wider -- makes the positions
   meaningless, and every operand takes part, so that blocks are told apart by what they can
   substitute and two viable operands are refused as ambiguous. *)
let block_selector ~arity (projections : Indexing.projections) =
  match
    Array.filter_map projections.project_lhs ~f:(function
      | Indexing.Concat syms -> Some syms
      | _ -> None)
  with
  | [| syms |] when List.length syms = arity ->
      let syms = Array.of_list syms in
      let selects i idcs =
        let names s = Array.exists idcs ~f:(Indexing.axis_index_mentions_symbol s) in
        (names syms.(i) || Option.equal Int.equal (segment_width projections syms.(i)) (Some 1))
        && not (Array.existsi syms ~f:(fun j s -> j <> i && names s))
      in
      Option.some_if (Array.for_alli projections.project_rhs ~f:selects) syms
  | _ -> None

(* The block a refusal names, for a user who knows the spec rather than the product space: the
   segment it descended into of each concatenated component, counted within the first slot whose
   index lists that component's segments -- the result's, else an operand's -- so that the count
   points at a label of that slot in the spec. *)
let describe_block ~(projections : Indexing.projections) block_iters =
  let slots =
    ("the result", projections.project_lhs)
    :: Array.to_list
         (Array.mapi projections.project_rhs ~f:(fun i idcs ->
              ("operand " ^ Int.to_string (i + 1), idcs)))
  in
  let segment active =
    List.find_map slots ~f:(fun (slot, idcs) ->
        Array.find_map idcs ~f:(function
          | Indexing.Concat syms ->
              Option.map
                (List.findi syms ~f:(fun _ s -> Indexing.equal_symbol s active))
                ~f:(fun (k, _) ->
                  [%string
                    "segment %{k + 1#Int} of %{List.length syms#Int} of %{slot}'s concatenated axis"])
          | _ -> None))
  in
  Array.to_list projections.components
  |> List.filter_map ~f:(fun comp ->
      if List.length comp < 2 then None
      else
        List.find_mapi comp ~f:(fun k (_, s) ->
            if Array.mem ~equal:Indexing.equal_symbol block_iters s then
              Some
                (Option.value (segment s)
                   ~default:
                     [%string
                       "segment %{k + 1#Int} of %{List.length comp#Int} of a concatenated product \
                        component"])
            else None))
  |> String.concat ~sep:" and "

(* The product-space loop nest of one assignment: one loop per SEGMENT of each component (a fresh
   symbol each, gh-ocannl-765), extent-guarded, calling [f] at the innermost level of every block --
   i.e. once per choice of concat segments. [f] receives the block's substitution, the fresh
   symbols' loop widths, and [is_allowed i], which says whether block buffer [i] is the one this
   block selects: a single LHS [Concat] whose segment count matches [arity] selects among the
   buffers, otherwise every buffer participates, and [describe_block] names the block in a refusal.
   [f] raising [Empty_block] -- directly, or from [subst_index] -- means this block contributes
   nothing. *)
let%track4_sexp with_product_loops ~static_indices ~(projections : Indexing.projections) ~lhs ~arity
    ~role ~f : Low_level.t =
  let all_prod_iters = Set.of_list (module Indexing.Symbol) (Indexing.all_iterators projections) in
  (* gh-ocannl-878: [extent_guard] above is per-iterator, so a bound extent whose axis has NO
     product iterator gets no guard at all -- the axis is indexed at [Fixed_idx 0] whatever the
     runtime extent is. A maximum-one symbolic axis is exactly that shape (gh-ocannl-817 retains its
     metadata under [None]), and it is reachable from ordinary [%op] code: reducing over a
     maximum-one axis bound to zero yields the operand instead of the accumulation's neutral
     element, a wrong value in an in-extent output cell.

     An enclosing [0 < extent] guard around the nest is NOT a local repair: with no product iterator
     the assignment is surjective and injective, so [can_skip_accumulation] drops the
     neutral-element initialization, and skipping the write would leave the target holding whatever
     preceded it rather than the empty reduction's zero. Making that sound means coupling the guard
     to the accumulation-elision decision, for a declaration whose symbol can only ever take the
     values 0 and 1. Refuse it loudly instead, as [Set_vec_unop] below does for its own unguardable
     extents. An extent absent from [static_indices] keeps the standing maximum-shape semantics. *)
  let unguardable =
    List.filter_map projections.extent_syms ~f:(fun (iter, extent) ->
        if
          List.mem static_indices extent ~equal:Indexing.equal_static_symbol
          && not (Option.exists iter ~f:(Set.mem all_prod_iters))
        then Some (Indexing.symbol_ident extent.Indexing.static_symbol)
        else None)
  in
  if not (List.is_empty unguardable) then
    raise
    @@ Utils.User_error
         (Stdlib.Format.asprintf
            "Accum_op (%s lowering) of %a: bound symbolic extent(s) %s have no iterator, so the \
             runtime extent cannot be guarded and the axis is read and written at element zero \
             whatever the extent is bound to. This is the maximum-one symbolic axis: use a \
             concrete dimension of 1, or leave the extent unbound to generate the declared maximum \
             shape"
            role Tn.Debug_name.pp (Tn.debug_name lhs)
            (String.concat ~sep:", " unguardable));
  let iter_sizes = Indexing.iterator_sizes projections in
  let selector = block_selector ~arity projections in
  let basecase block_iters rev_iters =
    let block_iters = Array.of_list_rev block_iters in
    let subst_index, fresh_sizes =
      block_subst ~iter_sizes ~all_prod_iters
        ~on_concat:(`Resolve (role, projections.components))
        ~block_iters ~rev_iters
    in
    let is_allowed i =
      match selector with
      | None -> true
      | Some syms -> Array.mem ~equal:Indexing.equal_symbol block_iters syms.(i)
    in
    try
      f ~subst_index ~fresh_sizes ~is_allowed ~describe_block:(fun () ->
          describe_block ~projections block_iters)
    with Empty_block -> Low_level.Noop
  in
  let rec for_loop block_iters rev_iters = function
    | [] -> basecase block_iters rev_iters
    | comp :: product ->
        Low_level.unflat_lines
        @@ List.map comp ~f:(fun (d, iter) ->
            (* One fresh symbol per SEGMENT, not per component: a concatenation component's segments
               become sibling loops with DIFFERENT bounds, and a shared binder makes every flat
               symbol-keyed scanner misread them -- [def_loop_ranges] keeps only the last segment's
               width, [affine_accesses] collects two ranges for one symbol, and the canonical render
               reports the second binder as shadowed, declining the routine for both digest caches
               (gh-ocannl-765). *)
            let index = Indexing.get_symbol () in
            Low_level.For_loop
              {
                index;
                from_ = 0;
                to_ = d - 1;
                body =
                  extent_guard ~static_indices ~projections ~index ~iter
                    (for_loop (iter :: block_iters) (index :: rev_iters) product);
                axis = Serial;
              })
  in
  for_loop [] [] (Array.to_list projections.components)

(* [clamp] (gh-504): when [Some (accum, sizes, conds)], prepend to [conds] the clamp range guards of
   this access, computed on the semantic (pre-padding-shift) indices. *)
let get ~placements ?clamp (buffer : buffer) (idcs : Indexing.Index_vec.t) : Low_level.scalar_t =
  (* Only [Node] buffers can be slice-alias views; [Merge_buffer] is never redirected. *)
  let buffer, idcs =
    match buffer with
    | Node tn ->
        let parent, idcs = resolve_view ~placements tn idcs in
        (Node parent, idcs)
    | Merge_buffer tn -> (buffer, conform_rank tn idcs)
  in
  let tn = match buffer with Node tn -> tn | Merge_buffer tn -> tn in
  Option.iter clamp ~f:(fun (accum, sizes, conds) ->
      conds := clamp_conds ~accum ~sizes tn idcs @ !conds);
  (* The same projection can be used to access a padded or a non-padded tensor. *)
  let idcs = if is_padded tn then apply_padding_offset tn idcs else idcs in
  match buffer with
  | Node tn -> Low_level.Get (tn, idcs)
  | Merge_buffer tn -> Low_level.Get_merge_buffer (tn, idcs)

let%track4_sexp lower_fetch ~placements ~array ~(fetch_op : fetch_op) ~dims : Low_level.t =
  match fetch_op with
  | Constant 0.0 when not (Option.is_some (Tn.Placements.alias_of_open placements array)) ->
      (* [Zero_out] covers the whole buffer including the margins, so a nonzero committed neutral
         element must be re-established after it (a zero neutral is already correct). A slice-alias
         view owns no buffer, so a [Zero_out] of it would write nothing: it takes the [set] nest
         below, which [resolve_alias] redirects to the parent's slice, as every other write through
         a view (gh-ocannl-1475). *)
      let padding_after =
        match Tn.get_padding array with
        | Some (_, v) when Float.( <> ) v 0.0 -> reset_padding_regions array v
        | _ -> []
      in
      Low_level.unflat_lines (Low_level.Zero_out array :: padding_after)
  | Constant c -> fill ~placements array (Lazy.force dims) (fun _ -> Low_level.Constant c)
  | Constant_bits i -> fill ~placements array (Lazy.force dims) (fun _ -> Low_level.Constant_bits i)
  | Slice { batch_idx = { static_symbol = idx; _ }; sliced } ->
      if Option.is_some (Tn.Placements.alias_of_open placements array) then
        (* Zero-copy alias view: no materialization. Reads/writes of [array] are redirected to
           [sliced] (with [idx] prepended) by [get]/[set] (gh-ocannl-293 293a). *)
        Low_level.Noop
      else
        fill ~placements array (Lazy.force dims) (fun idcs ->
            get ~placements (Node sliced)
            @@ Indexing.Index_vec.append (Indexing.Index_vec.singleton (Indexing.Iterator idx)) idcs)
  | Embed_symbol s ->
      fill ~placements array (Lazy.force dims) (fun _ ->
          Low_level.Embed_index (Iterator s.static_symbol))
  | Embed_self_id ->
      fill ~placements array (Lazy.force dims) (fun _ ->
          Low_level.Constant_bits (Int64.of_int array.id))
  | Embed_dim variable_ref ->
      (* Forcing [dims] first forces shape inference to complete, which is what fills in
         [variable_ref]: it must happen before reading the solved dimension (this fetch may be the
         first statement lowered in the routine). *)
      let dims = Lazy.force dims in
      let dim_value =
        match (variable_ref.Indexing.solved_dim, variable_ref.Indexing.solved_sym) with
        | Some d, _ -> d
        | None, Some { Indexing.static_range = Some range; _ } ->
            (* A symbolic extent (gh-490) materializes at its declared maximum. *)
            range
        | None, Some { Indexing.static_range = None; _ } | None, None ->
            raise
            @@ Utils.User_error
                 ("Embed_dim: variable reference " ^ variable_ref.Indexing.ref_label
                ^ " has no solved dimension")
      in
      fill ~placements array dims (fun _ -> Low_level.Constant (Float.of_int dim_value))
  | Range_over_offsets ->
      let dims = Lazy.force dims in
      fill ~placements array dims (fun idcs ->
          Low_level.Embed_index (Indexing.reflect_projection ~dims ~projection:idcs))
  | Constant_fill values ->
      let dims = Lazy.force dims in
      (* TODO: consider failing here and strengthening shape inference. *)
      let size = Array.length values in
      let limit_constant_fill_size = limit_constant_fill_size () in
      if size > limit_constant_fill_size then
        raise
        @@ Utils.User_error
             (Stdlib.Format.asprintf
                "Constant_fill size is too large to unroll for %a (size: %d, limit: %d): either \
                 increase ocannl_limit_constant_fill_size, or build the values as host data -- a \
                 literal built while the limit is below its size is host-backed, and a node to be \
                 set with Context.set_values is built as mutable data (Operation.init \
                 ~mutable_:true)"
                Tn.Debug_name.pp (Tn.debug_name array) size limit_constant_fill_size);
      default_padding_before array
      @@ Low_level.unroll_dims dims ~body:(fun idcs ~offset ->
          set ~placements array idcs @@ Low_level.Constant values.(offset % size))

(* gh-ocannl-1485: each assignment's lowering is held to the slice-alias invariant where it is
   produced, so a write or read path that forgets [resolve_alias] is refused naming the assignment,
   rather than lowering to an access of a bufferless view (gh-ocannl-1475).
   [Low_level.optimize_proc] repeats the check on the whole routine for code built elsewhere. *)
let check_lowered ~placements (leaf : leaf) (llc : Low_level.t) : Low_level.t =
  Option.iter
    (Low_level.slice_alias_violation ~alias_of:(Tn.Placements.alias_of_open placements) llc)
    ~f:(fun msg ->
      invalid_arg ("Assignments.to_low_level: in the lowering of " ^ describe_leaf leaf ^ ", " ^ msg));
  llc

(* An initialization pass fills only the cells the accumulation can reach. An axis of [tn] indexed
   by a product iterator with a bound symbolic extent gets the body's own [iterator < extent] guard,
   so a run at extent [e] initializes the in-extent cells -- every cell the guarded body reads --
   and leaves the cells past the extent untouched. Stores, and the loops nested under a guarded
   axis, scale with the extent; the guarded axis's own loop still spans the declared maximum (bounds
   are static), exactly as the body's does. Those cells are unspecified after an initializing
   accumulation (docs/shape_inference.md, "Symbolic extents: cells past a bound extent"), so this
   changes no promise. It is deliberately NOT a [Fetch]: a fill covers the materialized buffer, a
   promise [zero_grads] keeps for gradient accumulation across extents, and the guarded
   initialization must stay distinguishable from it. A [tn] with no bound-extent axis keeps the
   [Fetch] (whose lowering redirects a slice-alias view to its parent). [projections] is [tn]'s view
   as the written side: [lhs_dims] its dims and [project_lhs] its index per axis -- for a
   [Rev_sides] target, that target's own projections. The unguarded [Fetch] also establishes a
   padded target's margins; the guarded nest stores only semantic cells, and leaves them to the
   margin resets both callers emit for every node they write ([loop_accum]'s [lhs],
   [loop_accum_rev]'s targets). The [Fetch] is lowered and checked as a leaf of its own, by
   [lower_fetch] directly: an initialization is never an accumulation, so it needs no way back into
   [lower_leaf]. *)
let%track4_sexp neutral_init ~placements ~static_indices ~(projections : Indexing.projections)
    (tn : Tn.t) accum : Low_level.t =
  let prec = Lazy.force tn.storage_prec in
  let extents =
    Array.map projections.project_lhs ~f:(function
      | Indexing.Iterator iter -> bound_extent ~static_indices ~projections iter
      | _ -> None)
  in
  if Array.for_all extents ~f:Option.is_none then
    let dims = lazy projections.lhs_dims in
    let fetch_op =
      Either.value_map (Ops.neutral_elem_at prec accum)
        ~first:(fun c -> Constant c)
        ~second:(fun bits -> Constant_bits bits)
    in
    check_lowered ~placements
      (Fetch { array = tn; fetch_op; dims })
      (lower_fetch ~placements ~array:tn ~fetch_op ~dims)
  else
    let rec init_loop rev_idcs = function
      | [] ->
          set ~placements tn
            (Indexing.Index_vec.of_list_rev rev_idcs)
            (Low_level.neutral_scalar prec accum)
      | (d, _) :: axes when not (Indexing.iterated d) ->
          init_loop (Indexing.Fixed_idx 0 :: rev_idcs) axes
      | (d, extent) :: axes ->
          let index = Indexing.get_symbol () in
          let body = init_loop (Indexing.Iterator index :: rev_idcs) axes in
          Low_level.For_loop
            {
              index;
              from_ = 0;
              to_ = d - 1;
              body =
                Option.value_map extent ~default:body ~f:(fun sym ->
                    guard_below_extent ~index sym body);
              axis = Serial;
            }
    in
    init_loop [] (List.zip_exn (Array.to_list projections.lhs_dims) (Array.to_list extents))

let%track4_sexp loop_accum ~placements ~static_indices ~initialize_neutral ~accum ~(op : Ops.op)
    ~lhs ~rhses projections : Low_level.t =
  let projections : Indexing.projections = Lazy.force projections in
  let margin_writes = ref [] in
  let reached = Array.create ~len:(Array.length rhses) false in
  let for_loops =
    with_product_loops ~static_indices ~projections ~lhs ~arity:(Array.length rhses) ~role:"Block"
      ~f:(fun ~subst_index ~fresh_sizes ~is_allowed ~describe_block ->
        let lhs_idcs : Indexing.Index_vec.t =
          Indexing.Index_vec.of_array_map projections.project_lhs ~f:subst_index
        in
        let open Low_level in
        let lhs_conds = ref [] and rhs_conds = ref [] in
        let lhs_ll = get ~placements (Node lhs) lhs_idcs in
        let present = Array.create ~len:(Array.length rhses) false in
        let rhses_ll =
          Array.filter_mapi projections.project_rhs ~f:(fun i rhs_idcs ->
              try
                if not (is_allowed i) then None
                else
                  let rhs_idcs = Indexing.Index_vec.of_array_map ~f:subst_index rhs_idcs in
                  reached.(i) <- true;
                  present.(i) <- true;
                  Some (get ~placements ~clamp:(accum, fresh_sizes, rhs_conds) rhses.(i) rhs_idcs)
              with Empty_block -> None)
        in
        if Array.is_empty rhses_ll then raise Empty_block;
        (* The operands present in a block are the ones that use its segment, so their count can
           miss the operation's arity both ways. More than it takes is a concatenation whose
           operands can fill one segment alike. Fewer is an operation combining operands that
           concatenation keeps apart (gh-ocannl-2088): a position of the axis lies in one segment,
           and an absent operand has nothing there to combine. It stays a refusal: dropping the
           block as empty would leave the result at its initialization, a silent wrong value. *)
        let arity = match op with Ops.Ternop _ -> 3 | Binop _ -> 2 | Unop _ -> 1 in
        let rhs2 =
          if Array.length rhses_ll < arity then
            let missing =
              Array.filter_mapi present ~f:(fun i present ->
                  Option.some_if (not present) (Int.to_string (i + 1)))
              |> String.concat_array ~sep:", "
            in
            raise
            @@ Utils.User_error
                 (Stdlib.Format.asprintf
                    "Concatenation in einsum spec \"%s\" of %a: operand(s) %s (counted from 1) \
                     take no part in the block of %s, but the operation combines %d operands at \
                     every position it writes. A position of a concatenated axis lies in one \
                     segment, and an operand that does not use that segment has nothing there to \
                     combine. To place tensors side by side along the axis, concatenate them: (x, \
                     y) ++^ \"a; b => a^b\"; to combine them, have every operand use each segment \
                     the result writes: x +* \"a^b; a^b => a^b\" y"
                    projections.debug_info.spec Tn.Debug_name.pp (Tn.debug_name lhs) missing
                    (describe_block ()) arity)
          else if Array.length rhses_ll > arity then
            raise
            @@ Utils.User_error
                 "Ambiguous indices in concatenation: multiple blocks viable for same position"
          else apply_op op rhses_ll
        in
        accumulate ~placements ~accum ~fresh_sizes ~lhs_conds ~rhs_conds ~margin_writes
          ~store_only:(initialize_neutral && can_skip_accumulation ~projections)
          lhs lhs_idcs
          ~current:(fun () -> lhs_ll)
          rhs2)
  in
  (* A block that substitutes neither the result nor an operand contributes nothing, and an
     assignment can be partial that way: a replacement leaves segments unwritten. But an operand no
     block reached was silently never read, and the result stayed at its initialization wherever it
     should have depended on it (gh-ocannl-2017): the access needs two segments, or the result and
     the operand need different ones. *)
  (match Array.filter_mapi reached ~f:(fun i reached -> Option.some_if (not reached) (i + 1)) with
  | [||] -> ()
  | unreached ->
      let unreached = String.concat_array ~sep:", " (Array.map unreached ~f:Int.to_string) in
      raise
      @@ Utils.User_error
           (Stdlib.Format.asprintf
              "Concatenation in einsum spec \"%s\" of %a: no segment of a concatenated axis \
               reaches operand(s) %s (counted from 1). A position of that axis lies in one \
               segment, and the result and each operand can only use the segment it lies in: the \
               result or the operand needs another one, or two at once, so the operand would never \
               be read"
              projections.debug_info.spec Tn.Debug_name.pp (Tn.debug_name lhs) unreached));
  (* Need initialization if: initialize_neutral is true AND (not surjective OR not injective)

     Not surjective: some positions never written (need init to avoid garbage)

     Not injective: accumulation needed (need init for first += operation) *)
  let needs_init =
    initialize_neutral && not (Affine.is_surjective projections && Affine.is_injective projections)
  in
  (* The padding neutral element is part of a padded tensor's identity: margins permanently hold the
     committed value (conflicting margin-touching demands are rejected at shape-inference time, and
     valid-window readers never see the margins), so operands need no resets here. Establish the
     committed neutral element in the lhs margins: only hosted / host-initialized buffers are
     creation-filled, device buffers are allocated raw — so the (idempotent) fill accompanies every
     writer of a padded node. A writer whose unguarded window write lands in the margins (a padded
     convolution's input gradient) fills them again after its loop nest ([margin_restores],
     gh-ocannl-1496). *)
  let for_loops_with_resets =
    with_margin_fills ~padding_resets:(margin_fill lhs) ~margin_writes for_loops
  in
  if needs_init then
    let init = neutral_init ~placements ~static_indices ~projections lhs accum in
    Low_level.Seq (init, for_loops_with_resets)
  else for_loops_with_resets

(* Each [Rev_sides] target's own view as the written side of the scatter, for the analyses that
   decide its initialization and accumulation: [None] for an absent target, and for a target whose
   writes cannot be attributed to it alone ([attributed] below), which keeps the read-add-write form
   (and, when initializing, its init). *)
let rev_target_projections ~placements ~(projections : Indexing.projections) ~lhses =
  let selector = block_selector ~arity:(Array.length lhses) projections in
  Array.mapi projections.project_rhs ~f:(fun i project_lhs ->
      Option.bind lhses.(i) ~f:(fun target ->
          let target_dims = projections.rhs_dims.(i) in
          (* Keep inactive symbols in the domain: removing one would make the source availability
             proof mistake it for an always-available static parameter. *)
          (* Each target's queries judge that target's writes alone, so they are sound only when no
             other target writes the same storage: [(t, t) ++^ ...] scatters both segments into one
             gradient, and two plain stores would keep only the later contribution. Storage is
             compared after [resolve_alias], as [set] and [get] resolve it, so two slice-alias
             views of one parent count as one. A storage named by more than one target keeps the
             read-add-write form and its init. *)
          let storage = function
            | Node tn | Merge_buffer tn ->
                fst (resolve_alias ~placements tn Indexing.Index_vec.empty)
          in
          let shared =
            Array.existsi lhses ~f:(fun j buf ->
                j <> i && Option.exists buf ~f:(fun buf -> Tn.equal (storage buf) (storage target)))
          in
          let attributed =
            match selector with
            | _ when shared -> None
            | None -> Some project_lhs
            | Some syms ->
                let selected = syms.(i) in
                (* A segment of dimension 1 iterates its symbol over [0] alone, so the target
                   indexes that axis at [Fixed_idx 0] and never mentions the symbol. [Iterator
                   selected] at that axis is the same index -- the writes are unchanged -- and it
                   lets the analyses below see that only the blocks choosing this segment write the
                   target. Without it, every block of the component looked like a writer, so the
                   target was never proven injective: a read-add-write plus an init where a store
                   would do. Any dimension-1 [Fixed_idx 0] axis is the same index for a symbol
                   ranging over [0]; with none, the target keeps the conservative path. *)
                let project_lhs =
                  if Array.exists project_lhs ~f:(Indexing.axis_index_mentions_symbol selected) then
                    Some project_lhs
                  else if Option.equal Int.equal (segment_width projections selected) (Some 1) then
                    Array.findi project_lhs ~f:(fun ax idx ->
                        match idx with Indexing.Fixed_idx 0 -> target_dims.(ax) = 1 | _ -> false)
                    |> Option.map ~f:(fun (ax, _) ->
                        Array.mapi project_lhs ~f:(fun ax' idx ->
                            if ax' = ax then Indexing.Iterator selected else idx))
                  else None
                in
                Option.filter project_lhs ~f:(fun project_lhs ->
                    Array.for_all projections.components ~f:(fun comp ->
                        if List.exists comp ~f:(fun (_, s) -> Indexing.equal_symbol s selected) then
                          let others =
                            List.filter_map comp ~f:(fun (_, s) ->
                                if Indexing.equal_symbol s selected then None else Some s)
                          in
                          not
                            (Array.exists project_lhs ~f:(Indexing.axis_index_mentions_any others))
                        else true))
          in
          Option.map attributed ~f:(fun project_lhs ->
              {
                projections with
                lhs_dims = target_dims;
                project_lhs;
                rhs_dims = [| projections.lhs_dims |];
                project_rhs = [| projections.project_lhs |];
              })))

let%track4_sexp loop_accum_rev ~placements ~static_indices ~initialize_neutral ~accum ~(op : Ops.op)
    ~lhs ~lhses projections : Low_level.t =
  let projections : Indexing.projections = Lazy.force projections in
  let target_projections = rev_target_projections ~placements ~projections ~lhses in
  let target_can_skip =
    Array.map target_projections ~f:(fun proj ->
        Option.value_map proj ~default:false ~f:(fun projections ->
            can_skip_accumulation ~projections))
  in
  let target_needs_init =
    Array.map target_projections ~f:(fun proj ->
        initialize_neutral
        && Option.value_map proj ~default:true ~f:(fun proj ->
            not (Affine.is_surjective proj && Affine.is_injective proj)))
  in
  let target_tn_exn = function
    | Node tn -> tn
    | Merge_buffer _ -> raise @@ Utils.User_error "Rev_sides cannot write to merge buffers"
  in
  (* Same walker as [loop_accum], the roles swapped: the assignment's [lhs] is read at [project_lhs]
     and the [lhses] are written at their [project_rhs]. *)
  let margin_writes = ref [] in
  let for_loops =
    with_product_loops ~static_indices ~projections ~lhs ~arity:(Array.length lhses)
      ~role:"Rev_sides" ~f:(fun ~subst_index ~fresh_sizes ~is_allowed ~describe_block:_ ->
        let rhs_idcs : Indexing.Index_vec.t =
          Indexing.Index_vec.of_array_map projections.project_lhs ~f:subst_index
        in
        let open Low_level in
        let lhs_conds = ref [] and rhs_conds = ref [] in
        let rhs_ll = get ~placements ~clamp:(accum, fresh_sizes, rhs_conds) (Node lhs) rhs_idcs in
        let targets =
          Array.filter_mapi projections.project_rhs ~f:(fun i lhs_idcs ->
              try
                match lhses.(i) with
                | None -> None
                | Some buf ->
                    if not (is_allowed i) then None
                    else
                      let lhs_idcs = Indexing.Index_vec.of_array_map ~f:subst_index lhs_idcs in
                      Some (i, buf, lhs_idcs)
              with Empty_block -> None)
        in
        if Array.is_empty targets then raise Empty_block;
        if Array.length targets > 1 then
          raise
          @@ Utils.User_error
               "Ambiguous indices in concatenation: multiple blocks viable for same position";
        let i, target_buf, lhs_idcs = targets.(0) in
        let rhs2 = apply_op op [| rhs_ll |] in
        let target_tn = target_tn_exn target_buf in
        accumulate ~placements ~accum ~fresh_sizes ~lhs_conds ~rhs_conds ~margin_writes
          ~store_only:(initialize_neutral && target_can_skip.(i))
          target_tn lhs_idcs
          ~current:(fun () -> get ~placements target_buf lhs_idcs)
          rhs2)
  in
  (* The padding contract, as [loop_accum] keeps it for its [lhs]: every writer of a padded node
     carries the (idempotent) fill of its margins, since device buffers are allocated raw. Here the
     written nodes are the targets, on every path: an initializing scatter whose init is elided or
     guarded stores only semantic cells, and so does a non-initializing one (a backprop [=+]), which
     used to lean on the target's own initializer -- [zero_grads]' [Fetch] -- for the margins. The
     node the scatter READS gets no resets: no reader resets its operand's margins ([loop_accum]'s
     comment), and writing it would make the lowered code write a node {!collect_written} says this
     assignment does not (gh-ocannl-1474). A node named by several targets ([(w, w) ++^ ...]) is
     reset once, at its first position among them (gh-ocannl-1974: not in uid order, which is the
     order the nodes were created in). *)
  let padding_resets =
    Array.to_list lhses
    |> List.filter_map ~f:(function
      | Some (Node tn) -> Some tn
      | None | Some (Merge_buffer _) -> None)
    |> List.stable_dedup ~compare:Tn.compare
    |> List.concat_map ~f:margin_fill
  in
  let for_loops_with_resets = with_margin_fills ~padding_resets ~margin_writes for_loops in
  let init_ops =
    Array.filter_mapi lhses ~f:(fun i buf ->
        match buf with
        | None -> None
        | Some _ when not target_needs_init.(i) -> None
        | Some buf ->
            let array =
              match buf with
              | Node tn -> tn
              | Merge_buffer _ ->
                  raise @@ Utils.User_error "Rev_sides cannot initialize merge buffers"
            in
            (* The target's own view as the written side, built whether or not the selector
               attributes the target ([target_projections] drops one that mentions another segment
               of its component, or whose width-1 segment has no dimension-1 [Fixed_idx 0] axis):
               the initialization needs only its dims, its index per axis and the extent table, and
               the body's writes to it are guarded by the same bound extents. *)
            let projections =
              {
                projections with
                lhs_dims = projections.rhs_dims.(i);
                project_lhs = projections.project_rhs.(i);
              }
            in
            Some (neutral_init ~placements ~static_indices ~projections array accum))
    |> Array.to_list
  in
  if List.is_empty init_ops then for_loops_with_resets
  else Low_level.unflat_lines (init_ops @ [ for_loops_with_resets ])

(* The product axis whose last iteration a packed vector store peels into a tail store of the
   remaining lanes, or [-1] when no axis is peeled: the target size is a multiple of the lane count,
   or one partial block is the whole target. *)
let vec_peel_axis ~(projections : Indexing.projections) ~total_elems ~full_length =
  if total_elems % full_length = 0 then -1
  else if total_elems <= full_length then
    (* A single (partial) block: the counter axis is dim-1 and typically has no iterator in the
       projections; every store is the tail store (handled by starting in tail mode below). *)
    -1
  else begin
    (* The counter operand is a single axis: exactly one product axis drives the argument's
       projection, and it is the one to peel. *)
    let rhs_symbols =
      Array.to_list projections.project_rhs.(0)
      |> List.concat_map ~f:(function
        | Indexing.Iterator s -> [ s ]
        | Indexing.Affine { symbols; _ } -> List.map symbols ~f:snd
        | Indexing.Fixed_idx _ | Indexing.Sub_axis | Indexing.Concat _ -> [])
    in
    let driving =
      Array.filter_mapi projections.components ~f:(fun i comp ->
          match comp with
          | [ (_, s) ] when List.mem rhs_symbols s ~equal:Indexing.Symbol.equal -> Some i
          | _ -> None)
    in
    match Array.to_list driving with
    | [ i ] ->
        (* The peel below assumes the flat store offset is driven solely by the peeled counter axis:
           every other product axis must be degenerate. *)
        let others_product =
          Array.foldi projections.components ~init:1 ~f:(fun j acc comp ->
              if j = i then acc else List.fold comp ~init:acc ~f:(fun acc (d, _) -> acc * d))
        in
        if others_product <> 1 then
          raise
          @@ Utils.User_error
               [%string
                 "Set_vec_unop (packed uniform): non-divisible target size %{total_elems#Int} \
                  (lanes per block: %{full_length#Int}) requires a 1-D counter iteration"]
        else i
    | _ ->
        raise
        @@ Utils.User_error
             [%string
               "Set_vec_unop (packed uniform): non-divisible target size %{total_elems#Int} (lanes \
                per block: %{full_length#Int}) but could not identify the counter axis to peel"]
  end

(* The targets a packed vector store refuses: [Set_from_vec] stores whole lane blocks at flat
   offsets, which neither a padded layout nor a runtime extent can clip. *)
let refuse_unclippable_vec_target ~static_indices ~(lhs : Tn.t)
    ~(projections : Indexing.projections) =
  (* [Set_from_vec] stores [length] lanes at flat consecutive offsets; a padded (halo) target breaks
     that assumption across rows, and would make the random stream layout-dependent. Reject
     explicitly with a remedy. *)
  (match Tn.get_padding lhs with
  | None -> ()
  | Some (pads, _) when Array.for_all pads ~f:(fun p -> p.Ops.left = 0 && p.Ops.right = 0) -> ()
  | Some _ ->
      raise
      @@ Utils.User_error
           (Stdlib.Format.asprintf
              "Set_vec_unop (packed uniform): target %a is padded; materialize the random tensor \
               into an unpadded node and copy it into the padded one instead"
              Tn.Debug_name.pp (Tn.debug_name lhs)));
  (* gh-ocannl-817: a packed vector store cannot be clipped at a runtime extent one lane at a time.
     Shape inference currently rejects this combination earlier because the packed sampler's
     round-up [Total_elems] relation cannot include [Row.Sym], but keep the lowering boundary loud:
     a future projection path must not make the combination reachable as an unguarded wrong-write.
     An extent absent from [static_indices] deliberately retains the standing maximum-extent
     semantics, just as [extent_guard] does above. *)
  let bound_extent_symbols =
    List.filter_map projections.extent_syms ~f:(fun (_, extent) ->
        if List.mem static_indices extent ~equal:Indexing.equal_static_symbol then
          Some (Indexing.symbol_ident extent.static_symbol)
        else None)
  in
  if not (List.is_empty bound_extent_symbols) then
    raise
    @@ Utils.User_error
         (Stdlib.Format.asprintf
            "Set_vec_unop (packed uniform): target %a has bound symbolic extent(s) %s; packed \
             vector stores cannot honor a runtime extent safely. Use a concrete extent or leave \
             the extent unbound to generate the declared maximum shape"
            Tn.Debug_name.pp (Tn.debug_name lhs)
            (String.concat ~sep:", " bound_extent_symbols))

let%track4_sexp lower_set_vec_unop ~placements ~static_indices ~(op : Ops.vec_unop) ~(lhs : Tn.t)
    ~(rhs : buffer) (projections : Indexing.projections Lazy.t) : Low_level.t =
  let projections = Lazy.force projections in
  let full_length =
    match op with Ops.Uint4x32_to_prec_uniform -> Ops.vec_unop_lanes (Lazy.force lhs.storage_prec)
  in
  refuse_unclippable_vec_target ~static_indices ~lhs ~projections;
  (* Tail peel: when the target's total element count is not a multiple of [full_length], the final
     counter iteration stores only the remaining lanes of its 128-bit block. *)
  let total_elems = Tn.num_elems lhs in
  let rem = total_elems % full_length in
  (* The third product-loop walker (gh-ocannl-764). It reuses [block_subst] -- so an index form is
     substituted in ONE place for all three -- but keeps its own loop nest, and the four ways it
     differs from [with_product_loops] are decisions, not drift:

     1. The nest is SPLIT, not uniform: the counter axis's last iteration is peeled into its own
     loop so the tail store writes only [rem] lanes. A shared walker would have to take a
     per-component split policy to express that, which is the whole of what is specific here. 2.
     [Concat] is REJECTED, not resolved ([`Reject]): [Set_from_vec] stores [length] lanes at flat
     consecutive offsets from one base index, which a segment offset would make straddle two
     segments. The non-singleton component is refused by [for_loop] below, and this refuses a
     [Concat] index arriving by any other route. 3. [Empty_block] cannot fire here: every component
     is a singleton (2) and every level is entered, so [block_iters] covers all product iterators.
     Going through the shared policy anyway means an iterator that somehow escaped that would fail
     the lowering rather than survive as a silently unsubstituted symbol. 4. No [extent_guard] and
     no gh-504 clamp: a bound symbolic extent is rejected above, while padded-window clamping
     reaches the accumulation walkers only. Wiring either in here would be a behavior change, not a
     dedup. *)
  let all_prod_iters = Set.of_list (module Indexing.Symbol) (Indexing.all_iterators projections) in
  let iter_sizes = Indexing.iterator_sizes projections in
  let basecase ~length block_iters rev_iters =
    let subst_index, _fresh_sizes =
      block_subst ~iter_sizes ~all_prod_iters ~on_concat:(`Reject "Set_vec_unop")
        ~block_iters:(Array.of_list_rev block_iters) ~rev_iters
    in
    let lhs_idcs = Indexing.Index_vec.of_array_map projections.project_lhs ~f:subst_index in
    let rhs_idcs = Indexing.Index_vec.of_array_map projections.project_rhs.(0) ~f:subst_index in
    let open Low_level in
    let rhs_ll = get ~placements rhs rhs_idcs in
    (* Redirect a vector store through a slice-alias view to the parent, mirroring [set] for scalar
       stores (gh-ocannl-293 293a). Without this the alias [lhs] -- which owns no buffer and is
       excluded from [ctx_buffers] -- would be a write target the backend cannot link. The parent is
       unpadded by alias eligibility, and its precision matches the slice's, so [length] (computed
       from [lhs.storage_prec] above) stays correct. *)
    let lhs, lhs_idcs = resolve_view ~placements lhs lhs_idcs in
    Set_from_vec
      {
        tn = lhs;
        idcs = lhs_idcs;
        length;
        vec_unop = op;
        arg = (rhs_ll, Low_level.scalar_precision rhs_ll);
        debug = "";
      }
  in
  let peel_axis = vec_peel_axis ~projections ~total_elems ~full_length in
  let rec for_loop ~tail block_iters rev_iters = function
    | [] -> basecase ~length:(if tail then rem else full_length) block_iters rev_iters
    | (i, [ (d, iter) ]) :: product when i = peel_axis ->
        (* Peel the final counter iteration: interior stores stay full-width and guard-free, the
           last store writes the [rem] remaining lanes. *)
        let make ~tail ~from_ ~to_ =
          let index = Indexing.get_symbol () in
          Low_level.For_loop
            {
              index;
              from_;
              to_;
              body = for_loop ~tail (iter :: block_iters) (index :: rev_iters) product;
              axis = Serial;
            }
        in
        let tail_loop = make ~tail:true ~from_:(d - 1) ~to_:(d - 1) in
        if d = 1 then tail_loop
        else Low_level.Seq (make ~tail:false ~from_:0 ~to_:(d - 2), tail_loop)
    | (_, [ (d, iter) ]) :: product ->
        let index = Indexing.get_symbol () in
        Low_level.For_loop
          {
            index;
            from_ = 0;
            to_ = d - 1;
            body = for_loop ~tail (iter :: block_iters) (index :: rev_iters) product;
            axis = Serial;
          }
    | _ -> raise @@ Utils.User_error "Concat indexing not supported in Set_vec_unop"
  in
  for_loop
    ~tail:(rem <> 0 && total_elems <= full_length)
    [] []
    (List.mapi ~f:(fun i comp -> (i, comp)) (Array.to_list projections.components))

let%track4_sexp lower_leaf ~placements ~static_indices (leaf : leaf) : Low_level.t =
  check_lowered ~placements leaf
  @@
  match leaf with
  | Accum_op { initialize_neutral; accum; lhs; rhs; projections; _ } -> (
      match rhs with
      | Rev_sides { op; lhses } ->
          loop_accum_rev ~placements ~static_indices ~initialize_neutral ~accum ~op:(Ops.Unop op)
            ~lhs ~lhses projections
      | Unop { op; rhs } ->
          loop_accum ~placements ~static_indices ~initialize_neutral ~accum ~op:(Ops.Unop op) ~lhs
            ~rhses:[| rhs |] projections
      | Binop { op; rhs1; rhs2 } ->
          loop_accum ~placements ~static_indices ~initialize_neutral ~accum ~op:(Ops.Binop op) ~lhs
            ~rhses:[| rhs1; rhs2 |] projections
      | Ternop { op; rhs1; rhs2; rhs3 } ->
          loop_accum ~placements ~static_indices ~initialize_neutral ~accum ~op:(Ops.Ternop op) ~lhs
            ~rhses:[| rhs1; rhs2; rhs3 |] projections
      | Block { op; rhses } ->
          loop_accum ~placements ~static_indices ~initialize_neutral ~accum ~op:(Ops.Unop op) ~lhs
            ~rhses projections)
  | Set_vec_unop { op; lhs; rhs; projections; _ } ->
      lower_set_vec_unop ~placements ~static_indices ~op ~lhs ~rhs projections
  | Fetch { array; fetch_op; dims } -> lower_fetch ~placements ~array ~fetch_op ~dims

let rec lower_code ~placements ~static_indices (code : t) : Low_level.t =
  match code with
  | Noop -> Low_level.Noop
  | Block_comment (s, c) ->
      Low_level.unflat_lines [ Comment s; lower_code ~placements ~static_indices c; Comment "end" ]
  | Seq (c1, c2) ->
      let c1 = lower_code ~placements ~static_indices c1 in
      let c2 = lower_code ~placements ~static_indices c2 in
      Low_level.Seq (c1, c2)
  | Leaf leaf -> lower_leaf ~placements ~static_indices leaf

let%track4_sexp to_low_level ?(placements = Tn.Placements.empty) ?(static_indices = []) code =
  lower_code ~placements ~static_indices code

let force_shapes_for_display ~placements (c : t) =
  let rec force_tn (tn : Tn.t) =
    ignore (Lazy.force tn.dims : Indexing.Dims.t);
    ignore (Tn.get_padding tn : (Ops.axis_padding array * float) option);
    Option.iter (Tn.Placements.alias_of_open placements tn) ~f:(fun (parent, _) -> force_tn parent)
  in
  let force_buf = function Node tn | Merge_buffer tn -> force_tn tn in
  iter_leaves c ~f:(function
    | Accum_op { lhs; rhs; projections; _ } ->
        force_tn lhs;
        List.iter (buffers_of_accum_rhs rhs) ~f:force_buf;
        ignore (Lazy.force projections : Indexing.projections)
    | Set_vec_unop { lhs; rhs; projections; _ } ->
        force_tn lhs;
        force_buf rhs;
        ignore (Lazy.force projections : Indexing.projections)
    | Fetch { array; fetch_op; dims } ->
        force_tn array;
        (match fetch_op with Slice { sliced; _ } -> force_tn sliced | _ -> ());
        ignore (Lazy.force dims : int array))

let to_low_level_doc ?(placements = Tn.Placements.empty) code =
  (* Force all lazy shapes and projections before rewinding the symbol counter, so iterator symbols
     memoized inside [projections] are preserved while ephemeral display-lowering loop symbols are
     discarded. *)
  force_shapes_for_display ~placements code;
  Indexing.discarding_symbols (fun () -> Low_level.to_doc () (to_low_level ~placements code))

let mint_idents ?no_dots c =
  let ident_style = Tn.get_style ~arg_name:"cd_ident_style" ?no_dots () in
  let minter = Tn.Ident_minter.create ident_style in
  let visit = Tn.Ident_minter.visit minter in
  let tn = function Node tn -> tn | Merge_buffer tn -> tn in
  iter_leaves c ~f:(function
    | Accum_op { lhs; rhs; _ } ->
        List.iter ~f:visit (lhs :: List.map (buffers_of_accum_rhs rhs) ~f:tn)
    | Set_vec_unop { lhs; rhs; _ } -> List.iter ~f:visit [ lhs; tn rhs ]
    | Fetch { array; fetch_op; _ } -> (
        visit array;
        match fetch_op with
        | Slice { sliced; _ } -> visit sliced
        | Constant _ | Constant_bits _ | Constant_fill _ | Range_over_offsets | Embed_symbol _
        | Embed_self_id | Embed_dim _ ->
            ()));
  Tn.Ident_minter.finish ~register:false minter

let to_doc ?name ?static_indices () c =
  let ident = mint_idents c in
  let buffer_ident = function Node tn -> ident tn | Merge_buffer tn -> ident tn ^ ".merge" in

  let open PPrint in
  let doc_of_fetch_op (op : fetch_op) =
    match op with
    | Constant f -> string (Float.to_string f)
    | Constant_bits i -> string (Printf.sprintf "bits(%LdLL)" i)
    | Constant_fill values ->
        let values_str =
          String.concat ~sep:", " (Array.to_list (Array.map values ~f:Float.to_string))
        in
        string ("constant_fill([" ^ values_str ^ "])")
    | Range_over_offsets -> string "range_over_offsets()"
    | Slice { batch_idx; sliced } ->
        string (ident sliced ^ " @| " ^ Indexing.symbol_ident batch_idx.static_symbol)
    | Embed_symbol { static_symbol; static_range = _; used_as_extent = _; used_as_slice = _ } ->
        string ("!@" ^ Indexing.symbol_ident static_symbol)
    | Embed_self_id -> string "self_id()"
    | Embed_dim { ref_label; _ } -> string ("(dim " ^ ref_label ^ ")")
  in

  (* A statement's [~logic] annotation: omitted at the default projection ["."] unless [always]. *)
  let logic_suffix ?(always = false) proj_spec =
    if always || not (String.equal proj_spec ".") then string (" ~logic:\"" ^ proj_spec ^ "\"")
    else empty
  in
  let unop_prefix op =
    if Ops.equal_unop op Ops.Identity then empty else string (Ops.unop_cd_syntax op ^ " ")
  in
  let terminator = string ";" ^^ break 1 in
  let rec doc_of_code = function
    | Noop -> empty
    | Seq (c1, c2) -> doc_of_code c1 ^^ doc_of_code c2
    | Block_comment (s, Noop) -> string ("# \"" ^ s ^ "\";") ^^ break 1
    | Block_comment (s, c) -> string ("# \"" ^ s ^ "\";") ^^ break 1 ^^ doc_of_code c
    | Leaf leaf -> doc_of_leaf leaf
  and doc_of_leaf = function
    | Accum_op { initialize_neutral; accum; lhs; rhs; projections_debug; _ } -> (
        let proj_spec = projections_debug in
        match rhs with
        | Ternop { op; rhs1; rhs2; rhs3 } ->
            (* Uncurried syntax for ternary operations. *)
            string (ident lhs)
            ^^ space
            ^^ string (Ops.assign_op_cd_syntax ~initialize_neutral accum)
            ^^ space
            ^^ string (Ops.ternop_cd_syntax op)
            ^^ string "("
            ^^ string (buffer_ident rhs1)
            ^^ string ", "
            ^^ string (buffer_ident rhs2)
            ^^ string ", "
            ^^ string (buffer_ident rhs3)
            ^^ string ")" ^^ logic_suffix proj_spec ^^ terminator
        | Binop { op; rhs1; rhs2 } ->
            string (ident lhs)
            ^^ space
            ^^ string (Ops.assign_op_cd_syntax ~initialize_neutral accum)
            ^^ space
            ^^ string (buffer_ident rhs1)
            ^^ space
            ^^ string (Ops.binop_cd_syntax op)
            ^^ space
            ^^ string (buffer_ident rhs2)
            ^^ logic_suffix ~always:(List.mem ~equal:Ops.equal_binop Ops.[ Mul; Div ] op) proj_spec
            ^^ terminator
        | Unop { op; rhs } ->
            string (ident lhs)
            ^^ space
            ^^ string (Ops.assign_op_cd_syntax ~initialize_neutral accum)
            ^^ space ^^ unop_prefix op
            ^^ string (buffer_ident rhs)
            ^^ logic_suffix proj_spec ^^ terminator
        | Block { op; rhses } ->
            (* TODO: Pretty-print Block operations *)
            string (ident lhs)
            ^^ string (Ops.assign_op_cd_syntax ~initialize_neutral accum)
            ^^ space ^^ unop_prefix op
            ^^ brackets
                 (separate (semi ^^ space)
                    (Array.to_list (Array.map rhses ~f:(Fn.compose string buffer_ident))))
            ^^ logic_suffix proj_spec ^^ terminator
        | Rev_sides { op; lhses } ->
            brackets
              (separate (semi ^^ space)
                 (Array.to_list
                    (Array.map lhses ~f:(function
                      | None -> string "_"
                      | Some buf -> string (buffer_ident buf)))))
            ^^ space
            ^^ string (Ops.assign_op_cd_syntax ~initialize_neutral accum)
            ^^ space ^^ unop_prefix op
            ^^ string (ident lhs)
            ^^ logic_suffix proj_spec ^^ terminator)
    | Set_vec_unop { op; lhs; rhs; projections = _; projections_debug } ->
        let proj_spec = projections_debug in
        string (ident lhs)
        ^^ space
        ^^ string (Ops.assign_op_cd_syntax ~initialize_neutral:false Arg2)
        ^^ space
        ^^ string (Ops.vec_unop_cd_syntax op)
        ^^ space
        ^^ string (buffer_ident rhs)
        ^^ logic_suffix proj_spec ^^ terminator
    | Fetch { array; fetch_op; dims = _ } ->
        string (ident array) ^^ string " =: " ^^ doc_of_fetch_op fetch_op ^^ terminator
  in

  (* Create the header document *)
  let header_doc =
    match (name, static_indices) with
    | Some n, Some si ->
        string (n ^ " (")
        ^^ separate (comma ^^ space) (List.map si ~f:Indexing.Doc_helpers.pp_static_symbol)
        ^^ string "):" ^^ space
    | Some n, None -> string (n ^ ":") ^^ space
    | _ -> empty
  in

  header_doc ^^ nest 2 (doc_of_code c)

let to_string c =
  let doc = to_doc () c in
  let b = Buffer.create 100 in
  PPrint.ToBuffer.pretty 0.7 100 b doc;
  Buffer.contents b

let derived_name asgns =
  let punct_or_sp = Str.regexp "[-@*/:.;, ]" in
  let punct_and_sp = Str.regexp {|[-@*/:.;,]\( |$\)|} in
  let rec loop = function
    | Block_comment (s, _) ->
        Str.global_replace punct_and_sp "" s |> Str.global_replace punct_or_sp "_"
    | Seq (t1, t2) ->
        let n1 = loop t1 and n2 = loop t2 in
        let prefix = String.common_prefix2_length n1 n2 in
        let suffix = String.common_suffix2_length n1 n2 in
        if String.is_empty n1 || String.is_empty n2 then n1 ^ n2
        else String.drop_suffix n1 suffix ^ "_then_" ^ String.drop_prefix n2 prefix
    | Noop | Leaf _ -> ""
  in
  let result = loop asgns in
  Option.some_if (not (String.is_empty result)) result

(* A routine's code can run to thousands of lines, and a refusal's excerpt only identifies which
   comp was nameless, so it is cut to its head. *)
let nameless_code_excerpt asgns =
  let max_code_lines = 20 in
  let code_lines = String.split_lines (to_string asgns) in
  match List.split_n code_lines max_code_lines with
  | head, [] -> String.concat ~sep:"\n" head
  | head, rest ->
      String.concat ~sep:"\n" head ^ Printf.sprintf "\n... (%d more lines)" (List.length rest)

let get_name_exn asgns =
  match derived_name asgns with
  | Some name -> name
  | None ->
      (* The fix first, so the refusal's first line is the whole story; the code follows it. No
         fallback name is derived: it would rename the build files. *)
      invalid_arg
        ("Assignments.get_name_exn: the routine has no name: its code carries no Block_comment \
          naming it. Compile [Train.forward t] rather than the bare [t.forward] (it wraps the code \
          in a comment naming the routine), or pass [~name] to the compile.\n\
          The code:\n" ^ nameless_code_excerpt asgns)

let%track6_sexp lower_resolved ?(rewrite_target = Rewrites.conservative_target)
    ?blends_value_selects ?accum_prec ~unoptim_ll_source ~ll_source ~cd_source ~name static_indices
    { code = proc; optim_ctx } : Low_level.optimized =
  (match cd_source with
  | None -> ()
  | Some callback -> callback (to_doc ~name ~static_indices () proc));
  let llc : Low_level.t = to_low_level ~placements:optim_ctx.placements ~static_indices proc in
  (* The algebraic-rewrite tier over raw lowered code (gh-ocannl-483): ahead of the analyses, so the
     traced store and the placements see the rewritten routine. *)
  let llc =
    Rewrites.apply ~target:rewrite_target
      ~intent_root:(Online_softmax_core.intent_root_of_placements optim_ctx.placements)
      llc
  in
  Low_level.optimize ?blends_value_selects ?accum_prec optim_ctx ~unoptim_ll_source ~ll_source ~name
    static_indices llc

let lower ?rewrite_target ?blends_value_selects ?accum_prec optim_ctx ~unoptim_ll_source ~ll_source
    ~cd_source ~name static_indices proc =
  lower_resolved ?rewrite_target ?blends_value_selects ?accum_prec ~unoptim_ll_source ~ll_source
    ~cd_source ~name static_indices (resolve_slices optim_ctx proc)
