open Base
open Ir
open Backend_intf
module Tn = Tnode

let checked_bump ~cap ~align ~size bump =
  Option.bind (Schedule.checked_align_up ~align bump) ~f:(fun offset ->
      Option.map (Indexing.Checked.Int.add ~lo:0 ~hi:cap offset size) ~f:(fun end_off ->
          (offset, end_off)))

(* gh-ocannl-344: pure planner for the pool allocator. Lays out a sequence of [(size, alignment)]
   allocations (in order) into one or more pools so that no pool's bumped extent exceeds [cap] bytes
   -- the per-pool 4 GB ceiling for uint32 offsets when [large_models = false]. Returns, per input
   item, its [(segment_index, byte_offset)], plus the byte size of each segment (pool). Raises
   [Utils.User_error] (naming [what] and [debug_name i]) if a single item exceeds [cap], since no
   pool can hold it without uint64 offsets. Factored out so the segmenting/cap behavior is unit
   testable with synthetic sizes (it does not need real device memory). *)
let plan_pool_segments ~(cap : int) ~(what : string) ~(debug_name : int -> string)
    (items : (int * int) list) : (int * int) list * int list =
  let seg = ref 0 and bump = ref 0 in
  let closed =
    ref []
    (* completed segment sizes, reversed *)
  in
  let assignments =
    List.mapi items ~f:(fun i (size, align) ->
        if size < 0 then
          raise
          @@ Utils.User_error
               (Printf.sprintf "%s: tensor node %s has negative byte size %d" what (debug_name i)
                  size);
        if size > cap then
          raise
          @@ Utils.User_error
               (Printf.sprintf
                  "%s: tensor node %s needs %d bytes, over the %d-byte per-pool cap; set \
                   large_models=true for uint64 offsets"
                  what (debug_name i) size cap);
        match checked_bump ~cap ~align ~size !bump with
        | Some (offset, end_off) ->
            bump := end_off;
            (!seg, offset)
        | None ->
            (* Close the current pool and open a new one starting this item at offset 0. *)
            closed := !bump :: !closed;
            Int.incr seg;
            bump := size;
            (!seg, 0))
  in
  let segment_sizes = if List.is_empty items then [] else List.rev (!bump :: !closed) in
  (assignments, segment_sizes)

(* gh-ocannl-489: liveness-aware companion of [plan_pool_segments] -- lays out a sequence of [(size,
   alignment, precision_class, live_span)] allocations into ONE pool where two allocations may
   occupy overlapping byte ranges iff both have a live span (planner-eligible), the spans are
   disjoint as closed intervals, and the precision classes are equal (sharing bytes across effective
   types would be C strict-aliasing UB in the single-procedure CPU backends). A [None] span means
   always-live: the node conflicts with everything, including other always-live nodes. Placement is
   greedy by decreasing size (ties broken by input order, keeping the layout deterministic): each
   item lands at the lowest suitably-aligned offset that avoids all conflicting placed items.
   Returns per-item byte offsets in input order plus the pool's total size, or [None] when the
   layout exceeds [cap] (the caller falls back to [plan_pool_segments]' bump packing, which segments
   at the cap). Pure, so the coloring is unit testable with synthetic sizes. *)
let plan_arena_offsets ~(cap : int) (items : (int * int * string * (int * int) option) list) :
    (int list * int) option =
  if cap < 0 then None
  else
    let arr = Array.of_list items in
    let n = Array.length arr in
    let order =
      List.sort (List.init n ~f:Fn.id) ~compare:(fun i j ->
          let si, _, _, _ = arr.(i) and sj, _, _, _ = arr.(j) in
          match compare_int sj si with 0 -> compare_int i j | c -> c)
    in
    let conflicts i j =
      let _, _, ci, spi = arr.(i) and _, _, cj, spj = arr.(j) in
      match (spi, spj) with
      | Some (lo1, hi1), Some (lo2, hi2) when String.equal ci cj -> not (hi1 < lo2 || hi2 < lo1)
      | _ -> true
    in
    let offsets = Array.create ~len:n 0 in
    let ends = Array.create ~len:n 0 in
    let placed = ref [] in
    let total = ref 0 in
    let ok =
      List.for_all order ~f:(fun i ->
          let size, align, _, _ = arr.(i) in
          if size < 0 || size > cap then false
          else
            let ranges =
              List.filter_map !placed ~f:(fun j ->
                  if conflicts i j then Some (offsets.(j), ends.(j)) else None)
              |> List.sort ~compare:(fun (a, _) (b, _) -> compare_int a b)
            in
            let off_opt =
              List.fold ranges ~init:(Schedule.checked_align_up ~align 0)
                ~f:(fun off_opt (lo, hi) ->
                  Option.bind off_opt ~f:(fun off ->
                      Option.bind (Indexing.Checked.Int.add ~lo:0 ~hi:cap off size)
                        ~f:(fun end_off ->
                          if end_off <= lo then Some off
                          else Option.map (Schedule.checked_align_up ~align hi) ~f:(max off))))
            in
            match
              Option.bind off_opt ~f:(fun off ->
                  Option.map (Indexing.Checked.Int.add ~lo:0 ~hi:cap off size) ~f:(fun end_off ->
                      (off, end_off)))
            with
            | None -> false
            | Some (off, end_off) ->
                offsets.(i) <- off;
                ends.(i) <- end_off;
                placed := i :: !placed;
                total := max !total end_off;
                true)
    in
    if ok && !total <= cap then Some (Array.to_list offsets, !total) else None

let size_in_bytes_of (key : Tn.t) = Tn.size_in_bytes_peek key

(* Within-pool offsets are padded to [Ops.buffer_alignment] (not just the element size) so that
   every node's buffer -- not only each pool's base -- is SIMD-aligned (gh-ocannl-164); ≤31 bytes of
   padding per node. *)
let layout_item (key : Tn.t) : int * int =
  ( size_in_bytes_of key,
    max (Ops.prec_in_bytes (Lazy.force key.Tn.storage_prec)) Ops.buffer_alignment )

let layout_items group = List.map group ~f:(fun (key, _) -> layout_item key)

(* The arena's precision class: nodes of different classes never share bytes ([plan_arena_offsets]),
   whatever their spans. *)
let alias_class (key : Tn.t) = Ops.prec_string (Lazy.force key.Tn.storage_prec)

let plan_upload ~cap ~ctx_buffers arenas (size, align) =
  let holds = Backend_intf.holds_tenant ctx_buffers in
  let extend (a : upload_arena) =
    let last = List.hd_exn a.tenants in
    if holds a last then
      Option.map (checked_bump ~cap:a.capacity ~align ~size last.bump) ~f:(fun (offset, bump) ->
          (a, offset, bump))
    else None
  in
  match List.find_map arenas ~f:extend with
  | Some slot -> `Extend slot
  | None when size >= cap -> `Allocate size
  | None ->
      (* Only arenas held by this value count toward growth (gh-ocannl-1204). Overflow of the
         speculative target means it already exceeds the cap. *)
      let minted =
        List.fold arenas ~init:(Some 0) ~f:(fun total (a : upload_arena) ->
            if List.exists a.tenants ~f:(holds a) then
              Option.bind total ~f:(Indexing.Checked.Int.add ~lo:0 ~hi:cap a.capacity)
            else total)
      in
      let target = Option.bind minted ~f:(Schedule.checked_align_up ~align) in
      `Allocate (min cap (max size (Option.value target ~default:cap)))

let checked_add_footprint ~what a b =
  match Indexing.Checked.Int.add a b with
  | Some total -> total
  | None ->
      raise
      @@ Utils.User_error
           (Printf.sprintf "%s: total footprint byte size (%d + %d) overflows int" what a b)

let pool_bytes pools = Indexing.Checked.Int.sum ~lo:0 pools

let plan_delta_bytes ~working ~shared ~rooted =
  let what = "Backends.plan_delta_bytes" in
  let bytes pools =
    match pool_bytes pools with
    | Some n -> n
    | None -> raise (Utils.User_error (what ^ ": total pool byte size overflows int"))
  in
  (bytes working, checked_add_footprint ~what (bytes shared) (bytes rooted))

let floor_sum ?(init = 0) nodes =
  List.fold nodes ~init ~f:(fun total tn ->
      checked_add_footprint ~what:"Backends.floor_layout" total (size_in_bytes_of tn))

let plan_floor_bytes ~dedicated ~eligible ~cliques ~kept =
  let add = checked_add_footprint ~what:"Backends.floor_layout" in
  let eligible_set = Set.of_list (module Tn) eligible in
  let class_weights nodes =
    Map.of_alist_fold
      (module String)
      (List.map nodes ~f:(fun tn -> (alias_class tn, size_in_bytes_of tn)))
      ~init:0 ~f:add
  in
  let largest =
    Map.of_alist_fold
      (module String)
      (List.map eligible ~f:(fun tn -> (alias_class tn, size_in_bytes_of tn)))
      ~init:0 ~f:Int.max
  in
  let bounds =
    List.fold cliques ~init:largest ~f:(fun bounds clique ->
        Map.fold
          (class_weights (List.filter clique ~f:(Set.mem eligible_set)))
          ~init:bounds
          ~f:(fun ~key ~data bounds ->
            Map.update bounds key ~f:(fun old -> max data (Option.value old ~default:0))))
  in
  let shared_bytes = Map.fold bounds ~init:0 ~f:(fun ~key:_ ~data acc -> add acc data) in
  (* The eligible subtotal can overflow even when both the reservation and the overlap fit. Starting
     at the negative reservation keeps every partial sum between that starting value and the
     overlap. *)
  let overlap = floor_sum ~init:(-shared_bytes) eligible in
  (add (floor_sum dedicated) shared_bytes, floor_sum kept, overlap)

(* The [plan_arena_offsets] input for a layout group under the given live [spans] (gh-ocannl-489):
   liveness-disjoint same-precision nodes may overlap. *)
let arena_items ~spans group =
  List.map group ~f:(fun ((key : Tn.t), _) ->
      let size, align = layout_item key in
      (size, align, alias_class key, Hashtbl.find spans key))

type floor_nodes = {
  dedicated : Tn.t list;
  eligible : Tn.t list;
  cliques : Tn.t list list;
  off : Tn.t list;
  kept : Tn.t list;
  replaceable : Tn.t list;
}
[@@deriving sexp_of]

type group_layout = {
  gl_group : (Tn.t * Low_level.traced_array) list;
  gl_constant : bool;
  gl_pools : int list;
  gl_places : (int * int) list;
  gl_arena : bool;
}
[@@deriving sexp_of]

type delta_plan = {
  dp_working : group_layout option;
  dp_cached_constants : (Tn.t * buffer_loc) list;
  dp_new_constants : group_layout option;
  dp_new_root_constants : group_layout option;
}

(* Lay a group out into pools. With a liveness plan (the working group under [buffer_aliasing]), the
   group is one arena where liveness-disjoint same-precision nodes overlap; it falls back to bump
   packing when the arena would exceed the per-pool cap. Bump packing segments at the cap; each
   node's offset is aligned to its element precision, and the slab's base by the backend's allocator
   ({!Backend_intf.Slab_alloc.alloc_pool}). *)
let plan_group ?arena ~cap ~constant (group : (Tn.t * Low_level.traced_array) list) :
    group_layout option =
  if List.is_empty group then None
  else
    let arena_layout =
      Option.bind arena ~f:(fun spans -> plan_arena_offsets ~cap (arena_items ~spans group))
    in
    match arena_layout with
    | Some (offsets, total) ->
        Some
          {
            gl_group = group;
            gl_constant = constant;
            gl_pools = [ total ];
            gl_places = List.map offsets ~f:(fun offset -> (0, offset));
            gl_arena = true;
          }
    | None ->
        let assignments, segment_sizes =
          plan_pool_segments ~cap ~what:"Backends.allocate_delta"
            ~debug_name:(fun i ->
              Stdlib.Format.asprintf "%a" Tn.Debug_name.pp
                (Tn.debug_name (fst (List.nth_exn group i))))
            (layout_items group)
        in
        Some
          {
            gl_group = group;
            gl_constant = constant;
            gl_pools = segment_sizes;
            gl_places = assignments;
            gl_arena = false;
          }

(* gh-ocannl-344 Phase B/C: plan a context's delta -- the in-context tnodes not already present in
   [context.ctx_buffers]. Working (non-constant) and constant/read-only nodes are EACH packed into
   pools sized to their group, replacing the one-pool-per-tnode policy. Only the working group is
   liveness-planned (gh-ocannl-489): constants are deduped per-device and outlive the context, so
   their lifetimes are not routine intervals. Constants already allocated on this device (a hit in
   [constant_buffer_cache], possibly from another context tree) resolve directly and are excluded
   from the new slab, so a fresh constant pool holds exactly this device's genuinely-new constants
   -- no wasted holes. Groups arrive in program order from [partition_layout_groups] -- the order
   [score_footprint] scores, which the order-sensitive planners must see identically
   (gh-ocannl-498). *)
let plan_delta ~cap ~root ~find_constant ~alias_spans ~working ~constants : delta_plan =
  let cached, fresh =
    List.partition_map constants ~f:(fun (key, node) ->
        match find_constant ~root key with
        | Some data -> First (key, data)
        | None -> Second (key, node))
  in
  let shared, rooted =
    List.partition_tf fresh ~f:(fun (key, _) ->
        match constant_key ~root key with
        | Constant_key.Shared _ -> true
        | Constant_key.Rooted _ -> false)
  in
  {
    dp_working = plan_group ?arena:alias_spans ~cap ~constant:false working;
    dp_cached_constants = cached;
    dp_new_constants = plan_group ~cap ~constant:true shared;
    dp_new_root_constants = plan_group ~cap ~constant:true rooted;
  }

let delta_bytes plan =
  let pools = Option.value_map ~default:[] ~f:(fun gl -> gl.gl_pools) in
  plan_delta_bytes ~working:(pools plan.dp_working) ~shared:(pools plan.dp_new_constants)
    ~rooted:(pools plan.dp_new_root_constants)

let floor_layout ~cap ~ctx_buffers ~find_constant floor =
  let missing tn = not (Map.mem ctx_buffers tn) in
  let fresh tn = missing tn && Option.is_none (find_constant tn) in
  let dedicated = List.filter floor.dedicated ~f:missing
  and eligible = List.filter floor.eligible ~f:missing in
  let kept = List.filter floor.kept ~f:fresh in
  let working_bytes, constant_bytes, overlap_bytes =
    plan_floor_bytes ~dedicated ~eligible ~cliques:floor.cliques ~kept
  in
  (* One request per group, cut only at the per-pool cap: with the cap a page multiple, the
     requests' page-rounded total is the floor's rounded up, never above the rounded total of a
     candidate's pools, which hold at least the floor's bytes. *)
  let pools bytes =
    let rec cut rest acc =
      if rest <= 0 then List.rev acc
      else
        let piece = min rest cap in
        cut (rest - piece) (piece :: acc)
    in
    cut bytes []
  in
  let groups = [ (false, pools working_bytes); (true, pools constant_bytes) ] in
  ( {
      lf_working_bytes = working_bytes;
      lf_constant_bytes = constant_bytes;
      lf_pools = List.sum (module Int) groups ~f:(fun (_, p) -> List.length p);
      lf_off_device_bytes = floor_sum (List.filter floor.off ~f:missing);
      lf_replaceable_bytes = floor_sum (List.filter floor.replaceable ~f:fresh);
      lf_overlap_bytes = overlap_bytes;
    },
    groups )
