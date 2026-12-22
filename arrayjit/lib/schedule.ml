(** Schedule IR: loop-nest transforms as values, applied to [Low_level.optimized] at the
    [?lowered_transform] seam of backend [compile]. See docs/design/schedule-ir-optops.md — that
    document records the normative pass-ordering contract (§2): the schedule runs after the whole
    [optimize_proc] pipeline, transforms fold their own guards by re-running [simplify_llc] (plus
    CSE/hoisting when a transform duplicated code), and there is no re-virtualization. *)

open Base
module Tn = Tnode

type optop =
  | Split of {
      axis : Indexing.symbol;  (** The loop to split, identified by its index symbol. *)
      factor : int;  (** Extent of the new inner loop. *)
      outer : Low_level.axis_type;  (** Axis type of the new outer loop. *)
      inner : Low_level.axis_type;  (** Axis type of the new inner loop. *)
      outer_index : Indexing.symbol;
      inner_index : Indexing.symbol;
    }
  | Swap of { outer : Indexing.symbol; inner : Indexing.symbol }
  | Retype of { axis : Indexing.symbol; ty : Low_level.axis_type }
  | Unroll of { axis : Indexing.symbol; materialize : bool }
  | Partition of {
      axis : Indexing.symbol;  (** The loop to partition, identified by its index symbol. *)
      breakpoints : int list;
          (** Strictly increasing segment starts, each strictly inside the loop range. *)
      segment_indices : Indexing.symbol list;
          (** Fresh symbols, one per segment ([length breakpoints + 1]); see {!partition}. *)
    }
  | Pad of {
      axis : Indexing.symbol;  (** The loop to pad, identified by its index symbol. *)
      to_multiple_of : int;  (** The padded extent is the least multiple [>=] the loop extent. *)
    }
  | Coalesce of { outer : Indexing.symbol; inner : Indexing.symbol; merged : Indexing.symbol }
  | Stage of {
      source : Tn.t;
      tile_loops : Indexing.symbol list;
      shared : bool;
      cooperative : int option;
      hoisted : bool;
      swizzle : Low_level.swizzle_kind option;
      pad_stride : int option;
      pipeline_depth : int;
      tile_prec : Ops.prec option;
    }
  | Privatize of { target : Tn.t; over : Indexing.symbol; acc_prec : Ops.prec }
  | Expand_zero of { tn : Tn.t; indices : Indexing.symbol list }
  | Tensorize of {
      i : Indexing.symbol;
      j : Indexing.symbol;
      k : Indexing.symbol;
      lane : Indexing.symbol;
      simd_width : int;
      tile : Register_tile.t option;
    }
  | Fold_mma of {
      query : Indexing.symbol;
      lane : Indexing.symbol;
      block : Indexing.symbol;
      width : int;
    }
  | Fuse_epilogue of { target : Tn.t; shared : bool }
  | Split_reduce of {
      axis : Indexing.symbol;  (** The Serial reduction loop to split, by its index symbol. *)
      target : Tn.t;  (** The accumulated node whose reduction over [axis] is split. *)
      num_blocks : int;  (** Number of per-block partials (the new block loop's extent). *)
      block_index : Indexing.symbol;
      inner_index : Indexing.symbol;
      combine_indices : Indexing.symbol list;
          (** Fresh symbols, one per [target] axis, binding the combine nest's loops; see
              {!split_reduce}. *)
    }
[@@deriving sexp_of, variants]

let optop_constructors = List.map Variants_of_optop.descriptions ~f:fst
let optop_name = Variants_of_optop.to_name

type schedule = optop list [@@deriving sexp_of]

(* gh-ocannl-1974: [List.init] with [f] called from the last index down, spelled. Where [f] mints (a
   symbol per segment, a scope per unrolled copy) the calling order numbers what it mints, and
   [Base.List.init] promises none; this is the order it has in practice, kept so that no kernel
   moves. *)
let init_last_first n ~f =
  (* Total: a nonpositive count yields no elements. Unroll returns early on dead loops. *)
  let rec loop i acc = if i <= 0 then acc else loop (i - 1) (f (i - 1) :: acc) in
  loop n []

(* gh-ocannl-2099: the most body copies one materializing [Unroll] may build. A fixed constant, not
   a configuration key: what it guards is a request that would exhaust memory or time (a huge but
   representable range), not a tuning choice -- the autotune menu proposes materializing unrolls of
   extent at most 8 and register tiles are a few elements wide. Refused before any copy is built. *)
let max_unroll_copies = 4096

(* gh-ocannl-487: the deepest [Stage] pipeline [apply_stage] implements; its refusal of a deeper one
   says why. *)
let max_pipeline_depth = 2

let split ~axis ~factor ~outer ~inner =
  let outer_index = Indexing.get_symbol () in
  let inner_index = Indexing.get_symbol () in
  (Split { axis; factor; outer; inner; outer_index; inner_index }, outer_index, inner_index)

let partition ~axis ~breakpoints =
  let segment_indices =
    init_last_first (List.length breakpoints + 1) ~f:(fun _ -> Indexing.get_symbol ())
  in
  (Partition { axis; breakpoints; segment_indices }, segment_indices)

let pad_edge_breakpoint ~extent ~block =
  let full = if block > 0 then extent / block else 0 in
  if full = 0 || extent % block = 0 then None else Some full

let pad_edge_partition ~block_loop ~extent ~block =
  match pad_edge_breakpoint ~extent ~block with
  | None -> []
  | Some breakpoint -> [ fst (partition ~axis:block_loop ~breakpoints:[ breakpoint ]) ]

let stage ?(shared = false) ?cooperative ?(hoisted = false) ?swizzle ?pad_stride
    ?(pipeline_depth = 1) ?tile_prec ~source ~tile_loops () =
  Stage
    {
      source;
      tile_loops;
      shared;
      cooperative;
      hoisted;
      swizzle;
      pad_stride;
      pipeline_depth;
      tile_prec;
    }

let tensorize ?tile ~i ~j ~k ~simd_width () =
  let lane = Indexing.get_symbol () in
  (Tensorize { i; j; k; lane; simd_width; tile }, lane)

let fold_mma ~query ~width =
  let lane = Indexing.get_symbol () in
  let block = Indexing.get_symbol () in
  (Fold_mma { query; lane; block; width }, lane, block)

let coalesce ~outer ~inner =
  let merged = Indexing.get_symbol () in
  (Coalesce { outer; inner; merged }, merged)

let expand_zero ~tn =
  let rank = Array.length (Lazy.force tn.Tn.dims) in
  let indices = init_last_first rank ~f:(fun _ -> Indexing.get_symbol ()) in
  (Expand_zero { tn; indices }, indices)

let privatize ~accum_prec ~target ~over =
  Privatize { target; over; acc_prec = accum_prec (Lazy.force target.Tn.storage_prec) }

let split_reduce ~axis ~target ~num_blocks =
  let block_index = Indexing.get_symbol () in
  let inner_index = Indexing.get_symbol () in
  let rank = Array.length (Lazy.force target.Tn.dims) in
  let combine_indices = init_last_first rank ~f:(fun _ -> Indexing.get_symbol ()) in
  ( Split_reduce { axis; target; num_blocks; block_index; inner_index; combine_indices },
    block_index,
    inner_index,
    combine_indices )

(** {2 Index substitution}

    A symbol is replaced by an affine combination [Σ terms + offset]: [Split] substitutes
    [i := factor*i_o + i_i], materializing [Unroll] substitutes [i := k]. The two places a loop
    symbol can occur are index vectors ([Indexing.Index_vec.t]) and [Embed_index] scalars; the
    traversals below cover both. *)

type affine_subst = { terms : (int * Indexing.symbol) list; offset : int }

let normalize_affine ~terms ~offset = Indexing.affine ~symbols:terms ~offset

let subst_axis_index ~sym ~(by : affine_subst) idx =
  Indexing.subst_symbol sym ~by:(normalize_affine ~terms:by.terms ~offset:by.offset) idx

let map_code ~fidx (llc : Low_level.t) : Low_level.t = Low_level.map_indices ~fidx llc

let map_scalar ~fidx (llsc : Low_level.scalar_t) : Low_level.scalar_t =
  Low_level.map_scalar_indices ~fidx llsc

(** {2 The transforms} *)

type floop = {
  index : Indexing.symbol;
  from_ : int;
  to_ : int;
  body : Low_level.t;
  axis : Low_level.axis_type;
}
(* A copy of [For_loop]'s inlined record (which cannot escape its match). *)

let for_loop { index; from_; to_; body; axis } =
  Low_level.For_loop { index; from_; to_; body; axis }

(* The range guard [idx < bound] at index precision [iprec]: the form of every constant upper-bound
   check this module builds, and the one {!range_guard_view} recognizes, where Tensorize reads pad
   masks and Privatize and Fuse_epilogue judge output masks per axis. *)
let range_guard ~iprec idx bound : Low_level.scalar_t =
  Binop (Ops.Cmplt, (Embed_index idx, iprec), (Constant (Float.of_int bound), iprec))

let range_guard_view : Low_level.scalar_t -> (Indexing.axis_index * float) option = function
  | Binop (Ops.Cmplt, (Embed_index idx, _), (Constant bound, _)) -> Some (idx, bound)
  | _ -> None

(* [for lane < width (Workgroup) { if lane == 0 { body } }]: [body] run by the workgroup's first
   lane only. *)
let lane0_loop ~iprec ~lane ~width body : Low_level.t =
  let cond =
    Low_level.Binop (Ops.Cmpeq, (Embed_index (Indexing.Iterator lane), iprec), (Constant 0., iprec))
  in
  For_loop
    {
      index = lane;
      from_ = 0;
      to_ = width - 1;
      body = If { cond = (cond, iprec); body };
      axis = Workgroup;
    }

(* EVERY [For_loop] binding [axis] (in preorder), each paired with an environment [~f] threaded over
   its enclosing loops (outermost first) — e.g. the loop ranges {!partition_breakpoints} needs to
   bound the non-axis symbols of a guard. Like [rewrite_loop] this does not descend into a match's
   own body (a loop cannot rebind the symbol it is nested in).

   Locating must cover exactly what rewriting covers, in BOTH directions, or a probe disagrees with
   the op it informs (gh-ocannl-668):

   - As deep. [in_scopes] (the default) descends into [Local_scope] bodies reached from the scalar
   positions of Set / Set_dynamic / Set_local / Set_from_vec, matching [rewrite_loop]'s reach since
   gh-ocannl-639 — the accumulation mints of [Unroll ~materialize:true] and [Partition] wrap
   segment/inner loops in the accumulator's scope, and a statement-only walk reports those absent.
   Pass [~in_scopes:false] only where statement nesting is part of the caller's contract (see
   [apply_split_reduce]). - As wide. [rewrite_loop] rewrites every copy, so a probe that stops at
   the first one speaks for a fraction of what the op does: a materializing [Unroll] leaves one copy
   of the inner loop per unrolled step, each with the outer index substituted by a different
   constant, so copies of one guard flip at different points.

   Neither walk enters [If] conditions or [Tile_mma] fallbacks. *)
let find_loops_env ?(in_scopes = true) axis ~(init : 'a) ~(f : 'a -> floop -> 'a)
    (llc : Low_level.t) : (Low_level.t * 'a) list =
  let open Low_level in
  let found = ref [] in
  let rec go env llc =
    match llc with
    | For_loop { index; _ } when Indexing.equal_symbol index axis -> found := (llc, env) :: !found
    | For_loop { index; from_; to_; body; axis = ty } ->
        go (f env { index; from_; to_; body; axis = ty }) body
    | Seq (a, b) ->
        go env a;
        go env b
    (* Not the condition: [rewrite_loop] skips it too, so a loop bound only in a condition's scope
       is no schedule target for the probe or the op (pinned in schedule_condition_walkers). *)
    | If { body; _ } -> go env body
    | Set { llsc; _ } | Set_local (_, llsc) -> scalar env llsc
    | Set_dynamic { dyn_value = v, _; llsc; _ } ->
        scalar env v;
        scalar env llsc
    | Set_from_vec { arg = a, _; _ } -> scalar env a
    | _ -> ()
  and scalar env (llsc : scalar_t) =
    if in_scopes then
      match llsc with
      | Local_scope { body; _ } -> go env body
      | Get_dynamic { dyn_value = v, _; _ } -> scalar env v
      | Ternop (_, (a, _), (b, _), (c, _)) ->
          scalar env a;
          scalar env b;
          scalar env c
      | Binop (_, (a, _), (b, _)) ->
          scalar env a;
          scalar env b
      | Unop (_, (a, _)) -> scalar env a
      | Round_read (r, _) -> scalar env (scalar_of_read r)
      | Get_local _ | Get _ | Get_merge_buffer _ | Constant _ | Constant_bits _ | Embed_index _ ->
          ()
  in
  go init llc;
  List.rev !found

let find_loops ?in_scopes axis (llc : Low_level.t) : Low_level.t list =
  List.map ~f:fst (find_loops_env ?in_scopes axis ~init:() ~f:(fun () _ -> ()) llc)

let find_loop ?in_scopes axis (llc : Low_level.t) : Low_level.t option =
  List.hd (find_loops ?in_scopes axis llc)

type refusal = Schedule_outcome.cause

module Result_syntax = struct
  let ( let* ) r f = Result.bind r ~f
  let ( let+ ) r f = Result.map r ~f
end

let result_list_iter xs ~f = List.fold_result xs ~init:() ~f:(fun () x -> f x)

let result_list_iteri xs ~f =
  let rec go i = function
    | [] -> Ok ()
    | x :: xs -> Result.bind (f i x) ~f:(fun () -> go (i + 1) xs)
  in
  go 0 xs

let result_list_map xs ~f =
  let rec go acc = function
    | [] -> Ok (List.rev acc)
    | x :: xs -> Result.bind (f x) ~f:(fun y -> go (y :: acc) xs)
  in
  go [] xs

let result_list_mapi xs ~f =
  let rec go i acc = function
    | [] -> Ok (List.rev acc)
    | x :: xs -> Result.bind (f i x) ~f:(fun y -> go (i + 1) (y :: acc) xs)
  in
  go 0 [] xs

let result_list_filter_map xs ~f =
  let rec go acc = function
    | [] -> Ok (List.rev acc)
    | x :: xs -> Result.bind (f x) ~f:(function Some y -> go (y :: acc) xs | None -> go acc xs)
  in
  go [] xs

let result_list_partition xs ~f =
  let rec go trues falses = function
    | [] -> Ok (List.rev trues, List.rev falses)
    | x :: xs ->
        Result.bind (f x) ~f:(fun keep ->
            if keep then go (x :: trues) falses xs else go trues (x :: falses) xs)
  in
  go [] [] xs

let result_array_iteri arr ~f =
  let len = Array.length arr in
  let rec go i = if i >= len then Ok () else Result.bind (f i arr.(i)) ~f:(fun () -> go (i + 1)) in
  go 0

let result_vec_iteri (v : Indexing.Index_vec.t) ~f =
  let len = Indexing.Index_vec.length v in
  let rec go i =
    if i >= len then Ok ()
    else Result.bind (f i (Indexing.Index_vec.get v i)) ~f:(fun () -> go (i + 1))
  in
  go 0

let result_array_iter arr ~f = result_array_iteri arr ~f:(fun _ x -> f x)

let result_array_filter_mapi arr ~f =
  let len = Array.length arr in
  let rec go i acc =
    if i >= len then Ok (Array.of_list_rev acc)
    else
      Result.bind
        (f i arr.(i))
        ~f:(function Some y -> go (i + 1) (y :: acc) | None -> go (i + 1) acc)
  in
  go 0 []

let result_vec_map (v : Indexing.Index_vec.t) ~f =
  let len = Indexing.Index_vec.length v in
  let rec go i acc =
    if i >= len then Ok (Array.of_list_rev acc)
    else Result.bind (f (Indexing.Index_vec.get v i)) ~f:(fun y -> go (i + 1) (y :: acc))
  in
  go 0 []

let result_vec_foldi (v : Indexing.Index_vec.t) ~init ~f =
  let len = Indexing.Index_vec.length v in
  let rec go i acc =
    if i >= len then Ok acc
    else Result.bind (f i acc (Indexing.Index_vec.get v i)) ~f:(fun acc' -> go (i + 1) acc')
  in
  go 0 init

let result_option_iter o ~f = match o with None -> Ok () | Some x -> f x

let result_option_map o ~f =
  match o with None -> Ok None | Some x -> Result.map (f x) ~f:Option.some

let fold_stmt_children_result ~stmt ~scalar llc =
  Low_level.fold_stmt_children
    ~stmt:(fun acc l -> Result.bind acc ~f:(fun () -> stmt l))
    ~scalar:(fun acc s -> Result.bind acc ~f:(fun () -> scalar s))
    ~init:(Ok ()) llc

let fold_scalar_children_result ~stmt ~scalar llsc =
  Low_level.fold_scalar_children
    ~stmt:(fun acc l -> Result.bind acc ~f:(fun () -> stmt l))
    ~scalar:(fun acc s -> Result.bind acc ~f:(fun () -> scalar s))
    ~init:(Ok ()) llsc

(* gh-ocannl-1323, gh-ocannl-1463 Slice 3: a deliberate schedule-op precondition refusal -- the op
   is not applicable to this code, which is a statement about the candidate, not about the
   transform. Returned as a typed [Result.Error] value at its own site, so {!apply_classified}
   returns it as data while any exception escaping a transform (an array bound, a [List.zip_exn], a
   bare [invalid_arg]) stays untyped and is fatal under [strict_failure_classification]: that is
   what lets a search find a transform bug instead of counting it as a decline. {!apply} re-renders
   the refusal as the [Invalid_argument] its direct callers expect. Every [invalid_arg]/[failwith]
   that schedule application can reach in this file still carries an [(* invariant: ... *)] marker,
   which [test/operations/schedule_refusal_scan] enforces until a mechanism types the raise
   surface. *)
let refuse ?(check = "Schedule.apply") detail =
  Error (Schedule_outcome.Illegal_schedule { check; detail })

(* Rewrites every [For_loop] whose index is [sym] (a materializing transform duplicates a loop per
   copy, and a later op must reach all the copies). Loops inside [Local_scope] bodies are IN scope
   since gh-ocannl-639: the accumulation mints of [Unroll ~materialize:true] and [Partition] wrap
   segment/inner loops in the accumulator's scope, and those loops must stay addressable by
   subsequent left-to-right schedule operations ([Schedule.partition] returns the segment symbols
   precisely so callers can target them). An op that annotates such a loop with a hardware type is
   refused by the scope grammar {!apply_opt_op} checks (gh-ocannl-1467). *)
let rewrite_loop_with_guards ~what ~sym
    ~(f : Low_level.scalar_arg list -> floop -> (Low_level.t, refusal) Result.t) (llc : Low_level.t)
    : (Low_level.t, refusal) Result.t =
  let open Low_level in
  let open Result_syntax in
  let found = ref false in
  let rec go guards llc =
    match llc with
    | For_loop { index; from_; to_; body; axis } when Indexing.equal_symbol index sym ->
        found := true;
        f guards { index; from_; to_; body; axis }
    | For_loop fc ->
        let+ body = go guards fc.body in
        For_loop { fc with body }
    | Seq (a, b) ->
        (* gh-ocannl-1974: last to first, spelled. [f] runs once per copy of the loop an earlier
           materializing operation left, and mints scopes or refuses there, so the order numbers the
           copies' scopes and picks the refusal; it is the one OCaml's unspecified argument
           evaluation gave in practice, kept so that no kernel moves. *)
        let* b = go guards b in
        let+ a = go guards a in
        Seq (a, b)
    | If { cond; body } ->
        let+ body = go (cond :: guards) body in
        If { cond; body }
    | Set s ->
        let+ llsc' = go_scalar guards s.llsc in
        if phys_equal llsc' s.llsc then llc else Set { s with llsc = llsc' }
    | Set_dynamic ({ dyn_value = v, vp; llsc; _ } as s) ->
        let* llsc = go_scalar guards llsc in
        let+ v = go_scalar guards v in
        Set_dynamic { s with dyn_value = (v, vp); llsc }
    | Set_local (id, llsc) ->
        let+ llsc = go_scalar guards llsc in
        Set_local (id, llsc)
    | Set_from_vec ({ arg = a, ap; _ } as s) ->
        let+ a = go_scalar guards a in
        Set_from_vec { s with arg = (a, ap) }
    | other -> Ok other
  and go_scalar guards (llsc : scalar_t) : (scalar_t, refusal) Result.t =
    match llsc with
    | Local_scope ls ->
        let+ body = go guards ls.body in
        Local_scope { ls with body }
    | Get_dynamic ({ dyn_value = v, vp; _ } as g) ->
        let+ v = go_scalar guards v in
        Get_dynamic { g with dyn_value = (v, vp) }
    | Ternop (op, (a, pa), (b, pb), (c, pc)) ->
        let* c' = go_scalar guards c in
        let* b' = go_scalar guards b in
        let+ a' = go_scalar guards a in
        if phys_equal a a' && phys_equal b b' && phys_equal c c' then llsc
        else Ternop (op, (a', pa), (b', pb), (c', pc))
    | Binop (op, (a, pa), (b, pb)) ->
        let* b' = go_scalar guards b in
        let+ a' = go_scalar guards a in
        if phys_equal a a' && phys_equal b b' then llsc else Binop (op, (a', pa), (b', pb))
    | Unop (op, (a, pa)) ->
        let+ a' = go_scalar guards a in
        if phys_equal a a' then llsc else Unop (op, (a', pa))
    | Round_read (r, t) ->
        let+ r' = go_read guards r in
        if phys_equal r r' then llsc else Round_read (r', t)
    | Get_local _ | Get _ | Get_merge_buffer _ | Constant _ | Constant_bits _ | Embed_index _ ->
        Ok llsc
  and go_read guards (r : read) : (read, refusal) Result.t =
    match r with
    | Read_local_scope ls ->
        let+ body = go guards ls.body in
        Read_local_scope { ls with body }
    | Read_get_dynamic ({ dyn_value = v, vp; _ } as g) ->
        let+ v = go_scalar guards v in
        Read_get_dynamic { g with dyn_value = (v, vp) }
    | Read_round (inner, t) ->
        let+ inner' = go_read guards inner in
        if phys_equal inner inner' then r else Read_round (inner', t)
    | Read_local _ | Read_get _ | Read_merge_buffer _ | Read_constant _ | Read_constant_bits _ ->
        Ok r
  in
  let* result = go [] llc in
  if not !found then
    refuse (what ^ ": no For_loop with index " ^ Indexing.symbol_ident sym ^ " in this routine")
  else Ok result

let rewrite_loop ~what ~sym ~f llc = rewrite_loop_with_guards ~what ~sym llc ~f:(fun _ -> f)

(* Rewrites, with [f], every STATEMENT-LEVEL node holding a [For_loop] whose index is [sym]: the
   loop itself where it sits among statements, or the statement whose [Local_scope] bodies bind it
   (gh-ocannl-1534). A scope body is hoisted out of its position, so code that must run ahead of
   such a loop without becoming part of the scope -- a shared [Stage]'s load nest and barriers --
   goes around the statement holding the scope. Covers every copy, like {!rewrite_loop}. *)
let rewrite_loop_holder ~what ~sym ~(f : Low_level.t -> (Low_level.t, refusal) Result.t)
    (llc : Low_level.t) : (Low_level.t, refusal) Result.t =
  let open Low_level in
  let open Result_syntax in
  let found = ref false in
  let hit llc =
    found := true;
    f llc
  in
  let rec go llc =
    match llc with
    | For_loop { index; _ } when Indexing.equal_symbol index sym -> hit llc
    | For_loop fc ->
        let+ body = go fc.body in
        For_loop { fc with body }
    | Seq (a, b) ->
        (* gh-ocannl-1974: last to first, spelled, as in {!rewrite_loop}. *)
        let* b = go b in
        let+ a = go a in
        Seq (a, b)
    | If { cond; body } ->
        let+ body = go body in
        If { cond; body }
    | (Set _ | Set_dynamic _ | Set_local _ | Set_from_vec _) when Option.is_some (find_loop sym llc)
      ->
        hit llc
    | other -> Ok other
  in
  let* result = go llc in
  if not !found then
    refuse (what ^ ": no For_loop with index " ^ Indexing.symbol_ident sym ^ " in this routine")
  else Ok result

(* Fresh scope ids for scalar locals declared within [llc] (binders: [Declare_local],
   [Local_scope]). Materializing [Unroll] duplicates its body: without refreshing, sibling copies
   would declare the same scope id — rendered as duplicate declarations in one C block — and confuse
   the scope-id-keyed CSE/hoisting passes. References to locals declared outside [llc] are left
   alone. *)
let refresh_scopes (llc : Low_level.t) : Low_level.t =
  let open Low_level in
  let mapping = ref [] in
  let bind id =
    if not (List.Assoc.mem !mapping ~equal:equal_scope_id id) then
      mapping := (id, get_scope id.tn) :: !mapping
  in
  let rec collect () llc =
    match llc with
    | Declare_local { id; _ } -> bind id
    | Scan_loop { carried; body; _ } ->
        (* gh-ocannl-696: the carried pair is a declaration of the construct -- a duplicated scan
           needs fresh state locals like a duplicated [Declare_local]. *)
        List.iter carried ~f:(fun c ->
            bind c.prev;
            bind c.next;
            collect_scalar () c.init);
        collect () body
    | _ -> fold_stmt_children ~stmt:collect ~scalar:collect_scalar ~init:() llc
  and collect_scalar () (llsc : scalar_t) =
    (match llsc with Local_scope { id; _ } -> bind id | _ -> ());
    fold_scalar_children ~stmt:collect ~scalar:collect_scalar ~init:() llsc
  in
  collect () llc;
  if List.is_empty !mapping then llc
  else
    let subst id =
      match List.Assoc.find !mapping ~equal:equal_scope_id id with Some id' -> id' | None -> id
    in
    (* Rename the scope ids a node names itself, then let the maps rename its children. *)
    let rec code llc =
      let llc =
        match llc with
        | Declare_local d -> Declare_local { d with id = subst d.id }
        | Set_local (id, llsc) -> Set_local (subst id, llsc)
        | Scan_loop sc ->
            Scan_loop
              {
                sc with
                carried =
                  List.map sc.carried ~f:(fun c ->
                      { c with prev = subst c.prev; next = subst c.next });
              }
        | _ -> llc
      in
      map_stmt_children ~stmt:code ~scalar llc
    and read (r : read) : read =
      match r with
      | Read_local id -> Read_local (subst id)
      | Read_local_scope ls ->
          map_read_children ~stmt:code ~scalar ~read (Read_local_scope { ls with id = subst ls.id })
      | _ -> map_read_children ~stmt:code ~scalar ~read r
    and scalar (llsc : scalar_t) : scalar_t =
      match llsc with
      | Get_local id -> Get_local (subst id)
      | Local_scope ls ->
          map_scalar_children ~stmt:code ~scalar ~read (Local_scope { ls with id = subst ls.id })
      | _ -> map_scalar_children ~stmt:code ~scalar ~read llsc
    in
    code llc

type pad_role = Pad_row | Pad_column | Pad_reduction

let acc_masked = function Pad_row | Pad_column -> true | Pad_reduction -> false

(* gh-ocannl-485 (PADTO): a pad guard recognized around the micro-kernel's accumulation, reduced to
   the accumulator's coordinates. The guarded index is [pm_terms + 1*role + pm_offset] where [role]
   is the [i] ([pm_row = true]) or [j] ([pm_row = false]) micro symbol; the guard holds iff that
   index is [< pm_bound]. [contract_tensorized_accumulator] re-emits the guard over its fresh
   fragment symbols at the accumulator transfer sites (Where-form 0-fill on the init-load, statement
   [If] on the store-back), so the intrinsic path computes the full padded block into scratch and
   only the valid region round-trips through the accumulator. Reduction-axis ([k]) guards are
   validated (both operands zero-fringe staged tiles, so the padded contributions are exact zeros)
   and dropped, not represented. *)
type pad_mask = {
  pm_row : bool;
  pm_terms : (int * Indexing.symbol) list;
  pm_offset : int;
  pm_bound : int;
}

(* docs/design/tensorize-mma.md §3: replace the innermost serial [i × j × k] matmul micro-kernel —
   whose body is a single accumulation [d[...] += a[...] * b[...]] (plain-add or FMA form, whichever
   the contraction licence left), possibly under pad/remainder guards (gh-ocannl-485) — with a
   [Tile_mma] block statement wrapped in a fresh extent-[simd_width] [Workgroup] lane loop. The
   statement covers the whole [m×n×k] block, so fragment residency across the reduction is an
   intra-statement codegen concern; the original (guarded) nest becomes the scalar [fallback], its
   accumulation in the form the licence left (the renderer fuses it unless the backend's compile
   pins contraction off, gh-ocannl-1457). Divisibility by the backend's intrinsic tile is checked at
   emission ([mma_syntax] declines per call and the fallback runs), since the schedule layer is
   backend-agnostic. Guards around the accumulation are parsed as pad masks (returned for the
   contraction) or rejected loudly. *)
type 'a mma_operand = 'a * Indexing.Index_vec.t

type 'a resolved_mma_operands = {
  mma_d_ld : int;
  mma_a : 'a mma_operand;
  mma_ta : bool;
  mma_a_ld : int;
  mma_b : 'a mma_operand;
  mma_tb : bool;
  mma_b_ld : int;
  mma_swapped : bool;
}

(* Micro-kernel operand-role and leading-dimension resolution for a [Tile_mma] over loops [i], [j],
   [k]. Polymorphic over the node representation so {!tensorize_llc} and {!fold_mma_plan} share one
   owner for the discipline without minting shared tiles ahead of the verdict (gh-ocannl-2852). *)
let resolve_mma_operands ~(dims : 'a -> int array) ~i ~j ~k ~(d : 'a mma_operand)
    ~(x : 'a mma_operand) ~(y : 'a mma_operand) :
    ('a resolved_mma_operands, [ `Sub_axis | `Bad_acc of 'a | `Bad_operands ]) Result.t =
  let d_node, d_idcs = d in
  (* A flattened access (a coalesced pair, gh-ocannl-1165) is declined in v1: the fragment geometry
     below reads the tile's roles axis by axis, and nothing here was taught the flattened coordinate
     a [Sub_axis] run makes of the component after it. *)
  if
    List.exists
      [ d_idcs; snd x; snd y ]
      ~f:(Indexing.Index_vec.exists ~f:(function Indexing.Sub_axis -> true | _ -> false))
  then Error `Sub_axis
  else
    let mentions = Indexing.axis_index_mentions_symbol in
    let coeff sym (idx : Indexing.axis_index) =
      match idx with
      | Indexing.Iterator s when Indexing.equal_symbol s sym -> 1
      | Indexing.Affine { symbols; _ } ->
          List.sum
            (module Int)
            symbols
            ~f:(fun (c, s) -> if Indexing.equal_symbol s sym then c else 0)
      | _ -> 0
    in
    (* Index discipline: the tile is a 2-D slice of the operand — [col] appears with coefficient 1
       exactly in the minor component [rank-1] (elements of a tile line are contiguous), [row] with
       coefficient 1 exactly in one earlier component (the tnode's second-to-last axis in the plain
       case; further out when interior batch axes sit between the roles, gh-ocannl-528), and the
       third symbol not at all. Outer-loop terms (the block base, batch coordinates included) may
       appear anywhere. Returns the major-axis leading-dimension stride in elements — the fragment
       loads' [ldm]. *)
    let role_ld (node, idcs) ~row ~col : int option =
      let rank = Indexing.Index_vec.length idcs in
      let owned_axis sym =
        let ps =
          Indexing.Index_vec.foldi idcs ~init:[] ~f:(fun p acc idx ->
              if mentions sym idx then p :: acc else acc)
        in
        match ps with
        | [ p ] when coeff sym (Indexing.Index_vec.get idcs p) = 1 -> Some p
        | _ -> None
      in
      if rank < 2 then None
      else
        match (owned_axis row, owned_axis col) with
        | Some pr, Some pc
          when pc = rank - 1
               && pr < pc
               && List.for_all [ i; j; k ] ~f:(fun s ->
                   Indexing.equal_symbol s row || Indexing.equal_symbol s col
                   || not (Indexing.Index_vec.exists idcs ~f:(mentions s))) ->
            let dims = dims node in
            let ld = ref 1 in
            for x = pr + 1 to rank - 1 do
              ld := !ld * dims.(x)
            done;
            Some !ld
        | _ -> None
    in
    match role_ld d ~row:i ~col:j with
    | None -> Error (`Bad_acc d_node)
    | Some mma_d_ld -> (
        (* Operand roles, including transposed storage: [a] is [..., i, ..., k] ([ta = false]) or
           [..., k, ..., i] ([ta = true]); [b] is [..., k, ..., j] ([tb = false]) or [..., j, ...,
           k] ([tb = true]). An operand matches at most one role and orientation ([role_ld] requires
           both role symbols owned at valid positions and the third absent), so the assignment is
           unambiguous. *)
        let a_role op =
          match role_ld op ~row:i ~col:k with
          | Some ld -> Some (false, ld)
          | None -> Option.map (role_ld op ~row:k ~col:i) ~f:(fun ld -> (true, ld))
        in
        let b_role op =
          match role_ld op ~row:k ~col:j with
          | Some ld -> Some (false, ld)
          | None -> Option.map (role_ld op ~row:j ~col:k) ~f:(fun ld -> (true, ld))
        in
        match (a_role x, b_role y) with
        | Some (mma_ta, mma_a_ld), Some (mma_tb, mma_b_ld) ->
            Ok
              {
                mma_d_ld;
                mma_a = x;
                mma_ta;
                mma_a_ld;
                mma_b = y;
                mma_tb;
                mma_b_ld;
                mma_swapped = false;
              }
        | _ -> (
            match (a_role y, b_role x) with
            | Some (mma_ta, mma_a_ld), Some (mma_tb, mma_b_ld) ->
                Ok
                  {
                    mma_d_ld;
                    mma_a = y;
                    mma_ta;
                    mma_a_ld;
                    mma_b = x;
                    mma_tb;
                    mma_b_ld;
                    mma_swapped = true;
                  }
            | _ -> Error `Bad_operands))

let tile_mma_of_resolved ~i ~j ~k ~m ~n ~k_ext ~tile ~lane ~(d : Tn.t mma_operand)
    ~(resolved : Tn.t resolved_mma_operands) ~fallback : Low_level.t =
  let zero = { terms = []; offset = 0 } in
  let base idcs =
    Indexing.Index_vec.map idcs ~f:(fun idx ->
        subst_axis_index ~sym:i ~by:zero
          (subst_axis_index ~sym:j ~by:zero (subst_axis_index ~sym:k ~by:zero idx)))
  in
  let d_tn, d_idcs = d in
  Low_level.Tile_mma
    {
      d = (d_tn, base d_idcs);
      a = (fst resolved.mma_a, base (snd resolved.mma_a));
      b = (fst resolved.mma_b, base (snd resolved.mma_b));
      ta = resolved.mma_ta;
      tb = resolved.mma_tb;
      m;
      n;
      k = k_ext;
      ldd = resolved.mma_d_ld;
      lda = resolved.mma_a_ld;
      ldb = resolved.mma_b_ld;
      tile;
      lane;
      fallback;
    }

(* The fallback retains pad/remainder guards. Recover its axes through exactly the wrappers
   Tensorize parsed for the transfer masks. *)
let rec skim_mma_guards ~on_guard body =
  match Low_level.nonempty_stmts body with
  | [ If { cond = c, _; body } ] ->
      on_guard c;
      skim_mma_guards ~on_guard body
  | stmts -> stmts

let tensorize_llc ~(zero_fringe : Tn.t -> bool) ~i ~j ~k ~lane ~simd_width ~tile (llc : Low_level.t)
    : (Low_level.t * pad_mask list, refusal) Result.t =
  let open Low_level in
  let open Result_syntax in
  let out_masks = ref [] in
  let enclosing_ranges = lazy (Low_level.loop_ranges llc) in
  let+ llc =
    rewrite_loop ~what:"Schedule.Tensorize" ~sym:i llc ~f:(fun ifc ->
        let* () =
          if simd_width <= 0 then refuse "Schedule.Tensorize: simd_width must be positive"
          else Ok ()
        in
        let guard_conds = ref [] in
        let skim = skim_mma_guards ~on_guard:(fun c -> guard_conds := c :: !guard_conds) in
        (* What the body actually is, one line per statement — without it a decline says only "not
           perfectly nested", which does not distinguish an intervening loop from a sibling
           statement (a staged tile copy, an inlined cast twin) that landed inside the nest. *)
        let describe stmts =
          String.concat ~sep:"; "
            (List.map stmts ~f:(function
              | For_loop { index; from_; to_; axis; _ } ->
                  Printf.sprintf "For_loop %s[%d..%d] %s" (Indexing.symbol_ident index) from_ to_
                    (Low_level.axis_type_label axis)
              | Set { tn; _ } -> Stdlib.Format.asprintf "Set %a" Tn.Debug_name.pp (Tn.debug_name tn)
              | Zero_out tn ->
                  Stdlib.Format.asprintf "Zero_out %a" Tn.Debug_name.pp (Tn.debug_name tn)
              | Tile_mma { d = tn, _; _ } ->
                  Stdlib.Format.asprintf "Tile_mma %a" Tn.Debug_name.pp (Tn.debug_name tn)
              | other -> List.hd_exn (String.split ~on:' ' (Sexp.to_string (sexp_of_t other)))))
        in
        let nested ~of_ sym body =
          match skim body with
          | [ For_loop { index; from_; to_; body; axis } ] when Indexing.equal_symbol index sym ->
              Ok { index; from_; to_; body; axis }
          | stmts ->
              refuse
                ("Schedule.Tensorize: loop " ^ Indexing.symbol_ident sym
               ^ " must be exactly the body of loop " ^ Indexing.symbol_ident of_
               ^ " (a perfectly nested i x j x k micro-kernel); that body is instead: "
               ^ describe stmts)
        in
        let* jfc = nested ~of_:i j ifc.body in
        let* kfc = nested ~of_:j k jfc.body in
        let* () =
          result_list_iter
            [ { ifc with body = Noop }; { jfc with body = Noop }; { kfc with body = Noop } ]
            ~f:(fun fc ->
              if (not (equal_axis_type fc.axis Serial)) || fc.from_ <> 0 then
                refuse
                  ("Schedule.Tensorize: loop " ^ Indexing.symbol_ident fc.index
                 ^ " must be Serial starting at 0")
              else Ok ())
        in
        let* d_tn, d_idcs, llsc =
          match skim kfc.body with
          | [ Set { tn; idcs; llsc; _ } ] -> Ok (tn, idcs, llsc)
          | _ ->
              refuse "Schedule.Tensorize: the micro-kernel body must be a single accumulation Set"
        in
        let is_d_read (sc : Low_level.scalar_t) =
          match sc with
          | Get (tn, idcs) -> Tn.equal tn d_tn && Indexing.Index_vec.equal idcs d_idcs
          | _ -> false
        in
        let get_operand (sc : Low_level.scalar_t) =
          match sc with Get (tn, idcs) -> Some (tn, idcs) | _ -> None
        in
        let operands =
          match llsc with
          | Ternop (Ops.FMA, (x, _), (y, _), (acc, _)) when is_d_read acc ->
              Option.both (get_operand x) (get_operand y)
          | Binop (Ops.Add, (acc, _), (Binop (Ops.Mul, (x, _), (y, _)), _)) when is_d_read acc ->
              Option.both (get_operand x) (get_operand y)
          | Binop (Ops.Add, (Binop (Ops.Mul, (x, _), (y, _)), _), (acc, _)) when is_d_read acc ->
              Option.both (get_operand x) (get_operand y)
          | _ -> None
        in
        let* x_op, y_op =
          match operands with
          | Some ops -> Ok ops
          | None ->
              refuse
                (Stdlib.Format.asprintf
                   "Schedule.Tensorize: the micro-kernel must accumulate a product of reads into \
                    %a (d[...] += a[...] * b[...], plain-add or FMA form)"
                   Tn.Debug_name.pp (Tn.debug_name d_tn))
        in
        let* resolved =
          match
            resolve_mma_operands
              ~dims:(fun tn -> Lazy.force tn.Tn.dims)
              ~i ~j ~k ~d:(d_tn, d_idcs) ~x:x_op ~y:y_op
          with
          | Ok r -> Ok r
          | Error `Sub_axis ->
              refuse
                "Schedule.Tensorize: a flattened (Sub_axis) micro-kernel access is unsupported (v1)"
          | Error (`Bad_acc tn) ->
              refuse
                (Stdlib.Format.asprintf
                   "Schedule.Tensorize: accumulator %a must be indexed [..., i, ..., j] with [j] \
                    on its last axis (unit coefficients)"
                   Tn.Debug_name.pp (Tn.debug_name tn))
          | Error `Bad_operands ->
              (* Naming the two tnodes is not enough to act on: the discipline is about the INDEX
                 EXPRESSIONS, so report them against the micro-kernel symbols. *)
              let show (tn, idcs) =
                let dims = Lazy.force tn.Tn.dims in
                Stdlib.Format.asprintf "%a:%s[%s]" Tn.Debug_name.pp (Tn.debug_name tn)
                  (Sexp.to_string ([%sexp_of: int array] dims))
                  (String.concat ~sep:", "
                     (Indexing.Index_vec.to_list idcs
                     |> List.map ~f:(fun idx -> Sexp.to_string (Indexing.sexp_of_axis_index idx))))
              in
              refuse
                ("Schedule.Tensorize: operands of the product must be indexed [..., i, ..., k] (or \
                  transposed [..., k, ..., i]) and [..., k, ..., j] (or transposed [..., j, ..., \
                  k]) with the second role symbol on the last axis (unit coefficients); with i="
               ^ Indexing.symbol_ident i ^ " j=" ^ Indexing.symbol_ident j ^ " k="
               ^ Indexing.symbol_ident k ^ " the operands are " ^ show x_op ^ ", " ^ show y_op)
        in
        let a_op = resolved.mma_a and b_op = resolved.mma_b in
        let mentions = Indexing.axis_index_mentions_symbol in
        (* Pad-mask parsing (gh-ocannl-485). Every skimmed guard must be a one-sided comparison
           [affine < bound] whose affine part carries exactly one micro symbol with coefficient 1
           (the shape [Pad] and [Split]'s remainder guard construct); anything else is rejected —
           the guard would silently change meaning if dropped. Masked roles require every operand
           mentioning the role symbol to be a zero-fringe staged tile read at the plain iterator
           with a covering dim: the intrinsic path reads the full padded extent, so out-of-range
           slots must exist and hold the additive identity. *)
        let extent_of s =
          if Indexing.equal_symbol s i then ifc.to_ + 1
          else if Indexing.equal_symbol s j then jfc.to_ + 1
          else kfc.to_ + 1
        in
        let validate_padded_operand s (tn, idcs) =
          if not (Indexing.Index_vec.exists idcs ~f:(mentions s)) then Ok ()
          else
            let* () =
              if not (zero_fringe tn) then
                refuse
                  (Stdlib.Format.asprintf
                     "Schedule.Tensorize: pad guard on %s requires operand %a to be a zero-fringe \
                      staged tile (Stage the operand over the padded loops first)"
                     (Indexing.symbol_ident s) Tn.Debug_name.pp (Tn.debug_name tn))
              else Ok ()
            in
            let dims = Lazy.force tn.Tn.dims in
            (* An affine read [s + outer terms] covers too when every value it takes over [s]'s
               padded extent and the enclosing loops' ranges lies inside the tile (gh-ocannl-1631):
               a tile staged over the block loop as well (the whole padded reduction axis of a
               [Grid_outermost] GEBP's B~) reads its padded slots at [bk*k_o + k_i], each one the
               zero-filled fringe slot of the source position the guard tests. *)
            let covering_affine p { Indexing.symbols; offset } =
              List.fold symbols
                ~init:(Some (offset, offset))
                ~f:(fun acc (c, sym) ->
                  let range =
                    if Indexing.equal_symbol sym s then Option.some_if (c = 1) (0, extent_of s - 1)
                    else Affine.Loop_ranges.find (Lazy.force enclosing_ranges) sym
                  in
                  match (acc, range) with
                  | Some (lo, hi), Some (rlo, rhi) ->
                      if c >= 0 then Some (lo + (c * rlo), hi + (c * rhi))
                      else Some (lo + (c * rhi), hi + (c * rlo))
                  | _ -> None)
              |> Option.exists ~f:(fun (lo, hi) -> lo >= 0 && hi < dims.(p))
            in
            result_vec_iteri idcs ~f:(fun p idx ->
                if mentions s idx then
                  match idx with
                  | Indexing.Iterator _ when dims.(p) >= extent_of s -> Ok ()
                  | Indexing.Affine aff when covering_affine p aff -> Ok ()
                  | _ ->
                      refuse
                        (Stdlib.Format.asprintf
                           "Schedule.Tensorize: pad guard on %s requires operand %a to read the \
                            padded axis as a plain covering iterator"
                           (Indexing.symbol_ident s) Tn.Debug_name.pp (Tn.debug_name tn))
                else Ok ())
        in
        let parse_mask (c : Low_level.scalar_t) =
          let reject () =
            refuse
              "Schedule.Tensorize: unrecognized guard around the micro-kernel (expected a pad or \
               remainder guard [affine(one micro symbol, unit coefficient) < constant])"
          in
          match range_guard_view c with
          | Some (idx, bound) when Float.is_integer bound -> (
              (* A [Fixed_idx] has no micro term, so the match below rejects it too. *)
              let* terms, offset =
                match Indexing.affine_terms idx with Some form -> Ok form | None -> reject ()
              in
              let is_micro s = List.exists [ i; j; k ] ~f:(Indexing.equal_symbol s) in
              let micro_terms, outer_terms =
                List.partition_tf terms ~f:(fun (_, s) -> is_micro s)
              in
              match micro_terms with
              | [ (1, s) ] ->
                  let bound = Float.to_int bound in
                  let* () = validate_padded_operand s a_op in
                  let* () = validate_padded_operand s b_op in
                  let role =
                    if Indexing.equal_symbol s i then Pad_row
                    else if Indexing.equal_symbol s j then Pad_column
                    else Pad_reduction
                  in
                  if not (acc_masked role) then
                    (* Both operands' padded [k] slots are exact zeros, so the extra accumulated
                       contributions are exact zeros: the guard is discharged, not represented. *)
                    Ok None
                  else
                    Ok
                      (Some
                         {
                           pm_row =
                             (match role with
                             | Pad_row -> true
                             | Pad_column | Pad_reduction -> false);
                           pm_terms = outer_terms;
                           pm_offset = offset;
                           pm_bound = bound;
                         })
              | _ -> reject ())
          | _ -> reject ()
        in
        let+ masks = result_list_filter_map !guard_conds ~f:parse_mask in
        out_masks := masks;
        (* The fallback states the block's arithmetic in the form the contraction licence left it
           (gh-ocannl-1457): the renderer fuses it ({!Low_level.fuse_tile_fallback}) unless the
           backend's compile pins contraction off, where the tile and its fallback both keep the
           serial loop's two roundings. *)
        For_loop
          {
            index = lane;
            from_ = 0;
            to_ = simd_width - 1;
            axis = Workgroup;
            body =
              tile_mma_of_resolved ~i ~j ~k ~m:(ifc.to_ + 1) ~n:(jfc.to_ + 1) ~k_ext:(kfc.to_ + 1)
                ~tile ~lane ~d:(d_tn, d_idcs) ~resolved ~fallback:(for_loop ifc);
          })
  in
  (llc, !out_masks)

(* [Coalesce]'s body rewrite (gh-ocannl-1165): every access mentioning [outer] or [inner] must read
   them as adjacent plain iterators on axes of dims exactly [p] and [q], and becomes [Sub_axis;
   Iterator merged] there; any other mention declines. The axes' dims are checked against the LOOP
   extents because the composed index is only the address when the inner axis's stride is [q] -- a
   padded inner axis (dim > q, or an offset iterator) is exactly the case that is not. *)
let coalesce_body ~outer ~inner ~merged ~p ~q (body : Low_level.t) : (Low_level.t, refusal) Result.t
    =
  let open Low_level in
  let open Result_syntax in
  let fail why = refuse ("Schedule.Coalesce: " ^ why) in
  let pair = Indexing.symbol_ident outer ^ ", " ^ Indexing.symbol_ident inner in
  let mentions idx = Indexing.axis_index_mentions_any [ outer; inner ] idx in
  let mentioned idcs = Indexing.Index_vec.exists idcs ~f:mentions in
  let show tn idcs =
    Stdlib.Format.asprintf "%a[%s]" Tn.Debug_name.pp (Tn.debug_name tn)
      (String.concat ~sep:"; "
         (List.map (Indexing.Index_vec.to_list idcs) ~f:Affine.axis_index_to_string))
  in
  let access what tn idcs =
    let hits =
      Indexing.Index_vec.foldi idcs ~init:[] ~f:(fun a acc idx ->
          if mentions idx then a :: acc else acc)
      |> List.rev
    in
    match hits with
    | [] -> Ok idcs
    | [ a; a' ]
      when a' = a + 1
           && Indexing.equal_axis_index (Indexing.Index_vec.get idcs a) (Indexing.Iterator outer)
           && Indexing.equal_axis_index (Indexing.Index_vec.get idcs a') (Indexing.Iterator inner)
      ->
        let dims = Lazy.force tn.Tn.dims in
        if Array.length dims <> Indexing.Index_vec.length idcs then
          fail (Printf.sprintf "the %s %s is not a full-rank access" what (show tn idcs))
        else if
          a > 0 && Indexing.equal_axis_index (Indexing.Index_vec.get idcs (a - 1)) Indexing.Sub_axis
        then
          (* After an existing [Sub_axis] run the outer iterator is already a flattened index over
             that run, and the merged one would flatten over it too: the view would read [merged]
             over the run's extent times [p * q], not the [p * q] it ranges over, and every per-axis
             bound derived from the view ([Affine.axis_extents]: Stage's edge guards, Privatize's
             transfer guards) would admit neighbouring cells as in range. *)
          fail
            (Printf.sprintf "the %s %s reads the pair right after a flattened (Sub_axis) run" what
               (show tn idcs))
        else if dims.(a) <> p || dims.(a') <> q then
          fail
            (Printf.sprintf
               "the %s %s reads the pair on axes of dims %d x %d, not the loop extents %d x %d (a \
                padded axis has no %d-strided composed index)"
               what (show tn idcs) dims.(a) dims.(a') p q q)
        else
          Ok
            (Indexing.Index_vec.mapi idcs ~f:(fun k idx ->
                 if k = a then Indexing.Sub_axis
                 else if k = a' then Indexing.Iterator merged
                 else idx))
    | _ ->
        fail
          (Printf.sprintf "the %s %s does not read (%s) as two adjacent plain iterators" what
             (show tn idcs) pair)
  in
  let opaque what = fail (Printf.sprintf "%s mentions (%s)" what pair) in
  (* Multi-child constructors spell the exact right-to-left evaluation order OCaml gave the
     pre-Result code (matching {!rewrite_loop_with_guards}, gh-ocannl-1974), so no competing refusal
     order changes silently. *)
  let rec code llc =
    match llc with
    | Noop | Comment _ | Declare_local _ | Workgroup_barrier | Zero_out _ -> Ok llc
    | Staged_compilation _ -> fail "opaque Staged_compilation in the nest"
    | Scan_loop _ -> fail "a Scan_loop in the nest"
    | Seq (a, b) ->
        let* b = code b in
        let+ a = code a in
        Seq (a, b)
    | For_loop fc ->
        let+ body = code fc.body in
        For_loop { fc with body }
    | Set { tn; idcs; llsc; debug } ->
        let* llsc = scalar llsc in
        let+ idcs = access "write" tn idcs in
        Set { tn; idcs; llsc; debug }
    | Set_dynamic ({ idcs; dyn_value = v, vp; llsc; _ } as sd) ->
        let* () = if mentioned idcs then opaque "a dynamic write" else Ok () in
        let* llsc = scalar llsc in
        let+ v = scalar v in
        Set_dynamic { sd with dyn_value = (v, vp); llsc }
    | Set_from_vec ({ idcs; arg = a, ap; _ } as sv) ->
        let* () = if mentioned idcs then opaque "a vector write" else Ok () in
        let+ a = scalar a in
        Set_from_vec { sv with arg = (a, ap) }
    | Set_local (id, llsc) ->
        let+ llsc = scalar llsc in
        Set_local (id, llsc)
    | Tile_mma _ -> fail "a Tile_mma in the nest (apply Coalesce before Tensorize)"
    | If { cond = c, cp; body } ->
        let* body = code body in
        let+ c = scalar c in
        If { cond = (c, cp); body }
  and scalar (llsc : scalar_t) : (scalar_t, refusal) Result.t =
    match llsc with
    | Local_scope ({ id; body; orig_indices; _ } as ls) ->
        let* orig_indices = access "scope" id.Scope_id.tn orig_indices in
        let+ body = code body in
        Local_scope { ls with body; orig_indices }
    | Get (tn, idcs) ->
        let+ idcs = access "read" tn idcs in
        Get (tn, idcs)
    | Get_dynamic ({ idcs; dyn_value = v, vp; _ } as gd) ->
        let* () = if mentioned idcs then opaque "a dynamic read" else Ok () in
        let+ v = scalar v in
        Get_dynamic { gd with dyn_value = (v, vp) }
    | Get_merge_buffer (_, idcs) ->
        let+ () = if mentioned idcs then opaque "a merge-buffer read" else Ok () in
        llsc
    | Embed_index idx ->
        let+ () = if mentions idx then opaque "an index expression" else Ok () in
        llsc
    | Get_local _ | Constant _ | Constant_bits _ -> Ok llsc
    | Ternop (op, (a, pa), (b, pb), (c, pc)) ->
        let* c = scalar c in
        let* b = scalar b in
        let+ a = scalar a in
        Ternop (op, (a, pa), (b, pb), (c, pc))
    | Binop (op, (a, pa), (b, pb)) ->
        let* b = scalar b in
        let+ a = scalar a in
        Binop (op, (a, pa), (b, pb))
    | Unop (op, (a, pa)) ->
        let+ a = scalar a in
        Unop (op, (a, pa))
    | Round_read (r, t) ->
        let+ r = read r in
        Round_read (r, t)
  and read (r : read) : (read, refusal) Result.t =
    match r with
    | Read_local_scope ({ id; body; orig_indices; _ } as ls) ->
        let* orig_indices = access "scope" id.Scope_id.tn orig_indices in
        let+ body = code body in
        Read_local_scope { ls with body; orig_indices }
    | Read_get (tn, idcs) ->
        let+ idcs = access "read" tn idcs in
        Read_get (tn, idcs)
    | Read_get_dynamic ({ idcs; dyn_value = v, vp; _ } as gd) ->
        let* () = if mentioned idcs then opaque "a dynamic read" else Ok () in
        let+ v = scalar v in
        Read_get_dynamic { gd with dyn_value = (v, vp) }
    | Read_merge_buffer (_, idcs) ->
        let+ () = if mentioned idcs then opaque "a merge-buffer read" else Ok () in
        r
    | Read_local _ | Read_constant _ | Read_constant_bits _ -> Ok r
    | Read_round (inner, t) ->
        let+ inner = read inner in
        Read_round (inner, t)
  in
  code body

(* The accumulation mints below ([Unroll ~materialize:true] and [Partition]) forward
   [Low_level.loop_ranges llc] to [Low_level.peel_accum_nest], so a runtime-extent guard ([i < s],
   gh-490) does not stop them: [s] is bound outside every loop and cannot select among enclosing
   iterations. Derived here rather than certified by [apply]'s caller, because declining is NOT
   neutral for these mints the way it is in codegen -- a refused mint makes [Unroll
   ~materialize:true] round-trip the accumulator through storage per copy and [Partition] turn its
   segment seams into narrowing points, so on narrow storage the candidate stops agreeing with the
   serial baseline, which is the very invariant they exist to keep (gh-ocannl-693 review rounds
   6-7). *)
(* gh-ocannl-639's scope-local form, shared by materializing [Unroll] and [Partition]: when [fc]'s
   body is (a nest ending in) a single accumulation statement, one [Local_scope] holds the running
   value across the copies [replicate] lays out, each copy one update, and one store closes it;
   otherwise the copies are plain copies of the body. [replicate] receives a thunk building one
   copy's body and calls it per copy, so the copies mint their scopes in [replicate]'s order. *)
let accumulate_in_scope ~program_ranges ~guards ~axis (fc : floop) ~replicate =
  let open Low_level in
  let mint =
    (* Under routine logging the per-iteration [Set] copies ARE the trace: each logs the source
       assignment and the node's cell it writes. A minted scope's updates log too (gh-ocannl-2111),
       but against a codegen-minted local, naming the cell only at the closing store. The serial
       baseline's widening declines under logging for the same reason
       (C_syntax.try_localize_serial_reduce), so within a logged regime the unrolled and serial
       candidates still agree — both per-step. *)
    if Utils.debug_log_from_routines () then None
    else
      Low_level.peel_accum_nest ~loop_ranges:(Lazy.force program_ranges) ~dominating_guards:guards
        ~free_of:[ axis ] fc.body
  in
  match mint with
  | Some (tn, idcs, base, debug, rebuild) ->
      let id, update_code =
        match base with
        | `Update llsc ->
            let id = Low_level.get_scope tn in
            (id, Low_level.Set_local (id, Low_level.subst_accum_read ~tn ~idcs ~id llsc))
        | `Scope (id, rest) ->
            (* A previous materializing unroll (of a deeper reduction axis) already minted the scope
               form: reuse its accumulator across this axis's copies too, or the whole-nest
               residency is lost — the enclosing loop is about to disappear, so codegen's scope-base
               hoist could not recover it. *)
            (id, unflat_lines rest)
      in
      let copies = replicate (fun () -> rebuild update_code) in
      Low_level.Set
        {
          tn;
          idcs;
          llsc =
            Local_scope
              {
                id;
                body = unflat_lines (Low_level.Set_local (id, Low_level.Get (tn, idcs)) :: copies);
                orig_indices = idcs;
                mint = Low_level.Schedule_minted;
              };
          debug;
        }
  | None -> unflat_lines (replicate (fun () -> fc.body))

let apply_split ~axis ~factor ~outer ~inner ~outer_index ~inner_index (llc : Low_level.t) :
    (Low_level.t, refusal) Result.t =
  let open Low_level in
  rewrite_loop ~what:"Schedule.Split" ~sym:axis llc ~f:(fun fc ->
      if factor <= 0 then refuse "Schedule.Split: factor must be positive"
      else if fc.from_ <> 0 then
        refuse
          ("Schedule.Split: loop " ^ Indexing.symbol_ident axis
         ^ " must start at 0 (lowering guarantees this)")
      else
        let n = fc.to_ + 1 in
        let terms = [ (factor, outer_index); (1, inner_index) ] in
        let by = { terms; offset = 0 } in
        let body = map_code ~fidx:(subst_axis_index ~sym:axis ~by) fc.body in
        let body =
          if n % factor = 0 then body
          else
            (* Remainder guard, construct-then-fold: [apply]'s trailing [simplify_llc] erases it
               when the loop extents prove it (i.e. exactly when [factor] divides [n]; here it does
               not, so the guard survives interval folding — but a later transform of an enclosing
               loop can still change the environment, so we keep the uniform discipline of always
               folding rather than special-casing). *)
            let iprec = Ops.index_prec () in
            let cond = range_guard ~iprec (Indexing.affine ~symbols:terms ~offset:0) n in
            If { cond = (cond, iprec); body }
        in
        Ok
          (For_loop
             {
               index = outer_index;
               from_ = 0;
               to_ = ((n + factor - 1) / factor) - 1;
               axis = outer;
               body =
                 For_loop { index = inner_index; from_ = 0; to_ = factor - 1; axis = inner; body };
             }))

let apply_swap ~outer ~inner (llc : Low_level.t) : (Low_level.t, refusal) Result.t =
  let open Low_level in
  rewrite_loop ~what:"Schedule.Swap" ~sym:outer llc ~f:(fun ofc ->
      match ofc.body with
      | For_loop { index; from_; to_; body; axis } when Indexing.equal_symbol index inner ->
          Ok (for_loop { index; from_; to_; axis; body = for_loop { ofc with body } })
      | _ ->
          refuse
            ("Schedule.Swap: loops " ^ Indexing.symbol_ident outer ^ " and "
           ^ Indexing.symbol_ident inner
           ^ " are not perfectly nested (the outer body must be exactly the inner loop)"))

let apply_retype ~axis ~ty (llc : Low_level.t) : (Low_level.t, refusal) Result.t =
  let open Low_level in
  rewrite_loop ~what:"Schedule.Retype" ~sym:axis llc ~f:(fun fc ->
      match ty with
      | (Grid | Workgroup | Workgroup_reduce) when fc.from_ <> 0 ->
          refuse
            ("Schedule.Retype: hardware-annotated loop " ^ Indexing.symbol_ident axis
           ^ " must start at 0")
      | Grid | Workgroup | Workgroup_reduce | Serial | Unrolled | Vectorized ->
          Ok (for_loop { fc with axis = ty }))

let apply_unroll ~axis ~materialize (llc : Low_level.t) : (Low_level.t, refusal) Result.t =
  let program_ranges = lazy (Low_level.loop_ranges llc) in
  let open Low_level in
  if not materialize then
    rewrite_loop ~what:"Schedule.Unroll" ~sym:axis llc ~f:(fun fc ->
        Ok (for_loop { fc with axis = Unrolled }))
  else
    rewrite_loop_with_guards ~what:"Schedule.Unroll" ~sym:axis llc ~f:(fun guards fc ->
        (* A dead loop has no effects: do not mint an accumulator load/store for it. Compare bounds
           before subtracting, so even extreme dead ranges stay empty. *)
        if fc.to_ < fc.from_ then Ok Noop
        else
          let span = fc.to_ - fc.from_ in
          if span < 0 then refuse "Schedule.Unroll: trip count exceeds the integer range"
          else if span >= max_unroll_copies then
            (* gh-ocannl-2099: bound the copies before building any of them. [span] is below
               [max_int] here, so [span + 1] cannot wrap. *)
            refuse
              (Printf.sprintf
                 "Schedule.Unroll: trip count %s exceeds the materialization budget of %d copies"
                 (if span = Int.max_value then "beyond max_int" else Int.to_string (span + 1))
                 max_unroll_copies)
          else
            let count = span + 1 in
            let copy k body =
              refresh_scopes
              @@ map_code
                   ~fidx:(subst_axis_index ~sym:axis ~by:{ terms = []; offset = fc.from_ + k })
                   body
            in
            (* gh-ocannl-639: when the unrolled loop is (a nest ending in) a single accumulation
               statement, unroll into the scope-local form virtualization gives virtual accumulators
               — one [Local_scope] holding the running value, one copy of the update per iteration,
               one store — instead of one read-modify-write [Set] per copy. This is where the
               provenance lives: only genuine unrolled copies of ONE source assignment may share an
               accumulator residency (a codegen pass looking at adjacent same-cell [Set]s cannot
               tell them apart from two user-authored assignments, whose separate stores are their
               semantics). The rewrite is numerics-neutral relative to the not-unrolled loop under
               every compute-precision policy: the scope renders at the same precision the policy
               gives a serial reduction's accumulator ([C_syntax.scope_prec_of], including the
               rng-census and storage=compute cases where that is the storage precision), so the
               unrolled candidate computes exactly what the serial baseline computes — which is the
               invariant autotune's menu depends on (candidates compete on speed, never
               numerics). *)
            Ok
              (accumulate_in_scope ~program_ranges ~guards ~axis fc ~replicate:(fun body ->
                   init_last_first count ~f:(fun k -> copy k (body ())))))

let apply_pad ~axis ~to_multiple_of (llc : Low_level.t) : (Low_level.t, refusal) Result.t =
  let open Low_level in
  let open Result_syntax in
  (* gh-ocannl-485 (PADTO): extend the loop extent to the next multiple of [to_multiple_of] and
     guard each effectful leaf statement of the body with [If (axis < N)] — the pad iterations are
     no-ops, so the op is unconditionally semantics-preserving. Guards go on the leaves, not around
     the whole body, so barriers inserted later (shared [Stage]) stay under uniform control flow,
     and downstream [Split]s of the padded loop divide cleanly (no remainder guard). [apply]'s
     trailing simplify interval-folds the guards wherever the narrowed environment proves them (e.g.
     after a [Partition] of a block loop at the last fully valid block); [Tensorize] recognizes them
     as pad masks (see {!optop}). *)
  rewrite_loop ~what:"Schedule.Pad" ~sym:axis llc ~f:(fun fc ->
      if to_multiple_of <= 0 then refuse "Schedule.Pad: to_multiple_of must be positive"
      else if not (equal_axis_type fc.axis Serial) then
        refuse ("Schedule.Pad: loop " ^ Indexing.symbol_ident axis ^ " must be Serial")
      else if fc.from_ <> 0 then
        refuse
          ("Schedule.Pad: loop " ^ Indexing.symbol_ident axis
         ^ " must start at 0 (lowering guarantees this)")
      else
        let n = fc.to_ + 1 in
        let m = (n + to_multiple_of - 1) / to_multiple_of * to_multiple_of in
        if m = n then Ok (for_loop fc)
        else
          let iprec = Ops.index_prec () in
          let cond = range_guard ~iprec (Indexing.Iterator axis) n in
          let guard body = If { cond = (cond, iprec); body } in
          let rec mask stmt =
            match stmt with
            | Seq (a, b) ->
                (* The second statement first, as the refusals below have always been reached: of
                   two refused statements, the later one is reported. *)
                let* b = mask b in
                let+ a = mask a in
                Seq (a, b)
            (* A guard's condition is kept; only its body is masked. *)
            | For_loop fc ->
                let+ body = mask fc.body in
                For_loop { fc with body }
            | If { cond; body } ->
                let+ body = mask body in
                If { cond; body }
            | Noop | Comment _ | Declare_local _ -> Ok stmt
            (* gh-ocannl-696: guarded whole -- a padded iteration runs none of the scan, and a guard
               inside its body would make the carried update conditional, which the construct
               forbids. *)
            | (Set _ | Set_dynamic _ | Set_from_vec _ | Set_local _ | Zero_out _ | Scan_loop _) as
              stmt ->
                Ok (guard stmt)
            | Workgroup_barrier ->
                (* Uniformly reached with or without the guard (the padded loop is Serial), and must
                   stay so: never guard a barrier. *)
                Ok stmt
            | Staged_compilation _ ->
                refuse
                  ("Schedule.Pad: opaque Staged_compilation in the body of "
                 ^ Indexing.symbol_ident axis)
            | Tile_mma _ ->
                refuse
                  ("Schedule.Pad: apply Pad before Tensorize (Tile_mma in the body of "
                 ^ Indexing.symbol_ident axis ^ ")")
          in
          let+ body = mask fc.body in
          for_loop { fc with to_ = m - 1; body })

let apply_coalesce ~outer ~inner ~merged (llc : Low_level.t) : (Low_level.t, refusal) Result.t =
  let open Low_level in
  let open Result_syntax in
  rewrite_loop ~what:"Schedule.Coalesce" ~sym:outer llc ~f:(fun ofc ->
      match ofc.body with
      | For_loop ({ index; _ } as ifc) when Indexing.equal_symbol index inner ->
          if not (equal_axis_type ofc.axis Serial && equal_axis_type ifc.axis Serial) then
            refuse "Schedule.Coalesce: both loops must be Serial"
          else if ofc.from_ <> 0 || ifc.from_ <> 0 then
            refuse "Schedule.Coalesce: both loops must start at 0"
          else
            let p = ofc.to_ + 1 and q = ifc.to_ + 1 in
            let+ body = coalesce_body ~outer ~inner ~merged ~p ~q ifc.body in
            For_loop { index = merged; from_ = 0; to_ = (p * q) - 1; axis = Serial; body }
      | _ ->
          refuse
            ("Schedule.Coalesce: loops " ^ Indexing.symbol_ident outer ^ " and "
           ^ Indexing.symbol_ident inner
           ^ " are not perfectly nested (the outer body must be exactly the inner loop)"))

let apply_partition ~axis ~breakpoints ~segment_indices (llc : Low_level.t) :
    (Low_level.t, refusal) Result.t =
  let program_ranges = lazy (Low_level.loop_ranges llc) in
  let open Low_level in
  (* gh-ocannl-508: index-set splitting. Segment ranges stay absolute (no rebasing to 0), so the
     substitution is a pure rename of the loop symbol and no index arithmetic changes; each
     segment's narrowed range then lets [apply]'s trailing [simplify_llc] interval-fold the guards
     it decides — statement [If]s and scalar [Where] range guards alike — giving guard-free
     specialized segment nests without any specialization logic here. *)
  rewrite_loop_with_guards ~what:"Schedule.Partition" ~sym:axis llc ~f:(fun guards fc ->
      if not (equal_axis_type fc.axis Serial) then
        refuse ("Schedule.Partition: loop " ^ Indexing.symbol_ident axis ^ " must be Serial")
      else if List.is_empty breakpoints then
        refuse "Schedule.Partition: breakpoints must be non-empty"
      else if List.length segment_indices <> List.length breakpoints + 1 then
        refuse "Schedule.Partition: needs one segment index per segment (see {!partition})"
      else
        let starts = fc.from_ :: breakpoints in
        let stops = List.map breakpoints ~f:(fun b -> b - 1) @ [ fc.to_ ] in
        if not (List.for_all2_exn starts stops ~f:(fun lo hi -> lo <= hi)) then
          refuse
            (Printf.sprintf
               "Schedule.Partition: breakpoints must be strictly increasing and strictly inside \
                the loop range [%d, %d]"
               fc.from_ fc.to_)
        else
          let segment s lo hi body =
            (* Sibling segments duplicate the body: refresh scalar-local scope ids exactly as
               materializing [Unroll] does, so copies do not redeclare the same scope id. *)
            let body =
              refresh_scopes
              @@ map_code
                   ~fidx:(subst_axis_index ~sym:axis ~by:{ terms = [ (1, s) ]; offset = 0 })
                   body
            in
            For_loop { index = s; from_ = lo; to_ = hi; body; axis = Serial }
          in
          (* gh-ocannl-639: partitioning a recognized accumulation nest carries ONE accumulator
             scope across all the segments — Partition is an index-set specialization, not a
             partial-reduction boundary, so the segment seams must not become narrowing points
             (unlike a Split, whose halves stay one nest the widening covers whole). *)
          Ok
            (accumulate_in_scope ~program_ranges ~guards ~axis fc ~replicate:(fun body ->
                 List.map3_exn segment_indices starts stops ~f:(fun s lo hi ->
                     segment s lo hi (body ())))))

let apply_expand_zero ~tn ~indices (llc : Low_level.t) : (Low_level.t, refusal) Result.t =
  let open Low_level in
  let open Result_syntax in
  (* Whole-node [Zero_out] is never distributed across hardware threads ([validate_parallel] rejects
     it in multi-threaded kernels); expand it into an ordinary loop nest — over the caller-supplied
     symbols, so subsequent ops in the schedule can split and annotate the zeroing with the same
     geometry as the computation. *)
  let dims = Lazy.force tn.Tn.dims in
  let* () =
    if Array.length dims <> List.length indices then
      refuse
        ("Schedule.Expand_zero: "
        ^ Int.to_string (List.length indices)
        ^ " indices for a rank-"
        ^ Int.to_string (Array.length dims)
        ^ " node")
    else Ok ()
  in
  let idcs = Indexing.Index_vec.of_list_map indices ~f:(fun s -> Indexing.Iterator s) in
  let nest =
    List.fold_right
      (List.zip_exn indices (Array.to_list dims))
      ~init:(Set { tn; idcs; llsc = Constant 0.; debug = "" })
      ~f:(fun (s, d) body -> For_loop { index = s; from_ = 0; to_ = d - 1; body; axis = Serial })
  in
  let found = ref false in
  let rec go llc =
    match llc with
    | Zero_out tn' when Tn.equal tn tn' ->
        if !found then
          refuse
            (Stdlib.Format.asprintf "Schedule.Expand_zero: multiple Zero_out statements for %a"
               Tn.Debug_name.pp (Tn.debug_name tn))
        else (
          found := true;
          Ok nest)
    | Seq (a, b) ->
        let* b = go b in
        let+ a = go a in
        Seq (a, b)
    | For_loop fc ->
        let+ body = go fc.body in
        For_loop { fc with body }
    | If { cond; body } ->
        let+ body = go body in
        If { cond; body }
    | other -> Ok other
  in
  let* result = go llc in
  if not !found then
    refuse
      (Stdlib.Format.asprintf "Schedule.Expand_zero: no Zero_out of %a" Tn.Debug_name.pp
         (Tn.debug_name tn))
  else Ok result

(** {2 [Stage]: tile staging (schedule-ir-optops §5)}

    The one transform that synthesizes code. [Stage { source; tile_loops; shared }] stages the reads
    of [source] whose index vector mentions a tile loop, and requires those to use one index vector
    (v1); any other read of [source] — a second consumer in another nest, gh-ocannl-1147 — keeps
    reading the source, which the routine never writes, so staging is a copy and the unstaged reads
    stay correct. Each source axis's index is decomposed into a tile part (terms over [tile_loops],
    positive coefficients) and an outer part; source axes with a nonempty tile part become tile
    axes, sized by the tile part's range over the tile loops' extents — except that a tile part
    whose coefficients share a factor [g > 1] (a strided window: a stride-2 conv's implicit-GEMM
    row, or a stride-2 1x1 conv's row, split or not) is {e compacted} (gh-ocannl-502,
    gh-ocannl-1148; {!stage_compaction_factor}): the tile axis is indexed by the tile part divided
    by [g] and sized by that quotient's range, while the load nest's source index (and edge guard)
    keeps the stride, so the packed tile is dense — a single strided term is stored and read at
    coefficient 1, which satisfies [Tensorize]'s unit-coefficient index discipline. Hoisted staging
    rejects compaction (v1). The tile's axes follow the {e tile_loops} order (the position of each
    axis's first tile-part symbol in the list; ties keep source order), not the source's: a packing
    Stage over a transposed operand normalizes its layout — [tile_loops = [k; j]] on a [j, k]-stored
    source packs a [k]-major tile — which is what lets packed tiles feed [Tensorize]'s
    register-tiled micro-kernel with [ta = tb = false] (gh-ocannl-469). Every in-tree pipeline
    before this passed [tile_loops] in source order, where the two orders coincide. The load nest is
    inserted at the deepest loop that must stay outside the tile — the innermost loop carrying an
    outer-part symbol or a reused [Workgroup] tile axis — by replacing that loop's body with
    [loads; barrier; body-with-reads-remapped; barrier] ([shared]) or [loads; remapped body]
    (packing). Cooperative loads reuse [Workgroup]-typed tile loops as the cooperating thread
    indices, iterate [Serial] tile loops under fresh symbols, guard each tile axis with an
    [If (index < dim)] edge guard (construct-then-fold), and — for [shared] — restrict redundant
    loading along non-participating workgroup axes with [If (w == 0)] guards. The tile is a fresh
    [Local]-mode node registered in the traced store (and in [workgroup_shared] when [shared]). *)

(* Schedule-minted tile/accumulator nodes live in their own reserved namespace, so their session ids
   are independent of tensor-land ids (allocated from 0 by the [Tensor] session counter). *)
let tile_namespace = "tile"

let fresh_tile_id =
  let c = ref (-1) in
  fun () ->
    Int.incr c;
    !c

(* A fresh schedule-minted node of precision [prec] with unpadded [dims], labelled [label] ahead of
   [owner]'s label. *)
let new_tile prec ~label ~owner dims =
  Tn.create ~namespace:tile_namespace prec ~id:(fresh_tile_id ())
    ~label:(Tn.Label.cons label owner.Tn.label)
    ~unpadded_dims:(lazy dims)
    ~padding:(lazy None)
    ()

(* Place a minted [tile] [Local] in [opt]'s placement table at [site], and return the updated traced
   store with its fresh entry (enforcing the add-only invariant via [Map.add_exn]). The caller
   spells [site]: a provenance tag's minter is the binding the tag is written in. *)
let place_local_tile (opt : Low_level.optimized) traced_store tile site =
  Tn.Placements.update opt.optimize_ctx.placements tile Tn.Local site;
  Map.add_exn traced_store ~key:tile ~data:(Low_level.default_traced_array tile)

(* The factor a [Stage] tile axis is compacted by (gh-ocannl-502, generalized by gh-ocannl-1148):
   the gcd of its tile part's coefficients, so [1] when the part is empty or any term is
   unit-coefficient. The tile coordinate is the tile part divided by this factor. Dividing every
   term by a common factor keeps the map from tile-loop values to tile coordinates injective exactly
   when the undivided one was, so the remap stays a bijection onto the cells actually read, and the
   tile shrinks by the factor along that axis: a single strided term [c*i] (a strided conv window,
   the row of a stride-2 1x1 conv) is stored and read at [i]; the same row split into a block and a
   register part ([2*tm*i_w + 2*i_t]) is stored densely at [tm*i_w + i_t] rather than in a tile
   twice the height with every other row empty. A part mixing coefficients without a common factor
   (a dilated window over two tile loops) keeps the range-sized layout. *)
let stage_compaction_factor (tile_part : (int * Indexing.symbol) list) : int =
  List.fold tile_part ~init:0 ~f:(fun g (c, _) -> Utils.gcd g c) |> Int.max 1

(* [idx] plus the fresh symbol [s] (coefficient 1): the tile coordinate a cooperative-tile transform
   adds to an accumulator's base index. [None] for an index with no per-axis affine form to extend,
   which each caller refuses in its own words: a [Concat], and a [Sub_axis] -- the latter has no
   per-axis affine form ({!Indexing.terms_of_index}), and extended as the empty sum it would come
   back as [Iterator s], an ordinary coordinate where the flattened component after it carries the
   address (gh-ocannl-1165). *)
let add_symbol (idx : Indexing.axis_index) (s : Indexing.symbol) : Indexing.axis_index option =
  match Indexing.terms_of_index idx with
  | Indexing.Flattened | Indexing.Concatenated -> None
  | Indexing.Terms (terms, offset) -> Some (normalize_affine ~terms:((1, s) :: terms) ~offset)

(* All reads [Get (source, idcs)] with their enclosing loop stacks (outermost-first; [floop.body] is
   dummied out) and the outermost [Local_scope] the read sits in: [Some (d, id)] when it is in the
   body of scope [id], whose enclosing statement is under the first [d] loops of the stack — so the
   loops from depth [d] on are bound inside that scope body (gh-ocannl-1534). Writes to [source] are
   rejected. The last component is the precision the read rounds to, if a [Round_prec] holds it
   directly (gh-ocannl-1975). *)
let collect_source_accesses ~source (llc : Low_level.t) :
    ( (Indexing.Index_vec.t * floop list * (int * Low_level.scope_id) option * Ops.prec option) list,
      refusal )
    Result.t =
  let open Low_level in
  let open Result_syntax in
  let acc = ref [] in
  let reject_write tn =
    if Tn.equal tn source then
      refuse
        (Stdlib.Format.asprintf "Schedule.Stage: source %a is written in the routine"
           Tn.Debug_name.pp (Tn.debug_name source))
    else Ok ()
  in
  let rec code stack scope_at llc =
    match llc with
    | Tile_mma _ ->
        (* Cooperative-tile operands are not remappable reads in v1. *)
        refuse "Schedule.Stage: apply Stage before Tensorize"
    | For_loop { index; from_; to_; body; axis } ->
        code ({ index; from_; to_; body = Noop; axis } :: stack) scope_at body
    | Scan_loop _ ->
        (* gh-ocannl-696: this walk covers the whole routine, so a scan is refused only when it
           touches the source -- staging its reads is out of scope for v1, and a write is refused
           like any other; a scan elsewhere in the routine is none of the op's business. *)
        if code_mentions_tn ~merge_buffer:false source llc then
          refuse
            (Stdlib.Format.asprintf
               "Schedule.Stage: a Scan_loop accesses the source %a, which is unsupported"
               Tn.Debug_name.pp (Tn.debug_name source))
        else Ok ()
    | _ ->
        let* () = result_option_iter (direct_write llc) ~f:reject_write in
        fold_stmt_children_result ~stmt:(code stack scope_at) ~scalar:(scalar stack scope_at) llc
  and scalar stack scope_at (llsc : scalar_t) =
    match llsc with
    | Local_scope { id; body; _ } ->
        let scope_at' =
          match scope_at with Some _ -> scope_at | None -> Some (List.length stack, id)
        in
        code stack scope_at' body
    | Round_read (Read_get (tn, idcs), t) when Tn.equal tn source ->
        acc := (idcs, List.rev stack, scope_at, Some t) :: !acc;
        Ok ()
    | _ ->
        let* () =
          match direct_read llsc with
          | Some (tn, idcs, Read_site.Static _) when Tn.equal tn source ->
              acc := (idcs, List.rev stack, scope_at, None) :: !acc;
              Ok ()
          | Some (tn, _, Read_site.Gather _) when Tn.equal tn source ->
              refuse "Schedule.Stage: dynamically indexed source reads are unsupported"
          | Some _ | None -> Ok ()
        in
        fold_scalar_children_result ~stmt:(code stack scope_at) ~scalar:(scalar stack scope_at) llsc
  in
  let+ () = code [] None llc in
  !acc

(* Replaces reads [Get (source, idcs)] — and, when [writes] is set, writes [Set { tn = source; idcs;
   _ }] — with [idcs] equal to [from_idcs] by accesses of [tile] at [tile_idcs]. A [Round_prec] read
   goes whole when [rounded] (gh-ocannl-1975): the tile holds the rounded value. *)
let remap_reads ?(writes = false) ?(rounded = false) ~source ~from_idcs ~tile ~tile_idcs
    (llc : Low_level.t) : Low_level.t =
  let open Low_level in
  let rec code llc =
    match llc with
    (* Unreachable: [collect_source_accesses] / Privatize's scan reject [Tile_mma] first. *)
    | Tile_mma _ -> llc
    (* Only an exact plain store moves: a dynamically-indexed write never matches [from_idcs], so it
       stays in place with its operands remapped. *)
    | Set ({ tn; idcs; _ } as set)
      when writes && Tn.equal tn source && Indexing.Index_vec.equal idcs from_idcs ->
        map_stmt_children ~stmt:code ~scalar (Set { set with tn = tile; idcs = tile_idcs })
    | _ -> map_stmt_children ~stmt:code ~scalar llc
  and read (r : read) : read =
    match r with
    | Read_round (Read_get (tn, idcs), _)
      when rounded && Tn.equal tn source && Indexing.Index_vec.equal idcs from_idcs ->
        Read_get (tile, tile_idcs)
    | Read_get (tn, idcs) when Tn.equal tn source && Indexing.Index_vec.equal idcs from_idcs ->
        Read_get (tile, tile_idcs)
    | _ -> map_read_children ~stmt:code ~scalar ~read r
  and scalar (llsc : scalar_t) : scalar_t =
    match llsc with
    | Round_read (Read_get (tn, idcs), _)
      when rounded && Tn.equal tn source && Indexing.Index_vec.equal idcs from_idcs ->
        Get (tile, tile_idcs)
    | Get (tn, idcs) when Tn.equal tn source && Indexing.Index_vec.equal idcs from_idcs ->
        Get (tile, tile_idcs)
    | _ -> map_scalar_children ~stmt:code ~scalar ~read llsc
  in
  code llc

(* A constant operand eligible for hoisted (out-of-routine) packing: declared value-constant with
   registered host-init data to pack from (gh-ocannl-470). Shared by the autotune sketch (which
   proposes hoisted candidates only for such operands) and the canonical digest
   ([Schedule_cache.canonicalize] renders it per tnode, so same-shape programs differing in operand
   constancy do not share cached schedules — a hoisted winner must not replay against a
   non-hoistable site, and a non-hoisted winner must not mask the hoisted candidates of a constant
   site; Codex P2 on PR #123). *)
let has_unpadded_host_init tn = Host_inits.mem tn && Option.is_none (Tn.get_padding tn)
let hoistable_constant tn = Tn.known_host_constant tn && has_unpadded_host_init tn

(* gh-ocannl-2079: host packing must perform the very conversion the read performs, before any
   widening into the panel. Admit only NaN-free f32 -> half: NaN payload conversion, f64 -> half and
   bf16/fp8 have backend-specific boundaries. *)
let hoisted_read_rounding ~source ~round_prec =
  match (Lazy.force source.Tn.storage_prec, round_prec) with
  | Ops.Single_prec _, Ops.Half_prec _ when Host_inits.single_nan_free source ->
      Some (fun v -> Ops.half_to_single (Ops.single_to_half v))
  | _ -> None

(* The constancy half of [apply_stage]'s hoisted-source preconditions, named so that what the op
   admits and what the device-memory floor leaves out ([may_replace_by_packed_tile]) are one
   test. *)
let hoist_known_constant plc tn = Tn.known_host_constant tn || Tn.Placements.known_constant plc tn

(* gh-ocannl-1554: whether some schedule can take every read of [tn] off the node: a hoisted [Stage]
   reads a host-packed tile instead and emits no load nest, so a candidate whose store is filtered
   to its code footprint ([segment_optimized]) holds the packed tile and not [tn]. The tile is sized
   by the staged accesses, not by [tn], so nothing below [tn]'s own size is known about it. Exactly
   [apply_stage]'s hoisted-source preconditions on the node itself. *)
let may_replace_by_packed_tile plc tn = hoist_known_constant plc tn && has_unpadded_host_init tn

(* Host-side packing for hoisted Stage (gh-ocannl-470): materialize the packed layout of a constant
   operand from its host-init data. Forced at link/upload time — through the packed node's own
   [Host_inits] lazy — and uploaded into the per-device constant pool like any other
   host-initialized constant. [src_prog]/[packed_prog] are the per-axis affine index programs:
   [(coefficient, position in sym_extents) array * offset], evaluated over the odometer enumeration
   of the tile and outer loop symbols. *)
let pack_constant_tile ~round_value ~debug ~(src_nd : Ndarray.t) ~(src_dims : int array)
    ~(src_prec : Ops.prec) ~(prec : Ops.prec) ~(packed_dims : int array) ~(sym_extents : int array)
    ~(src_prog : ((int * int) array * int) array) ~(packed_prog : ((int * int) array * int) array) :
    Ndarray.t =
  (* invariant: forced at link time, long after [apply] returned, against the precision and dims the
     hoisted Stage read off the very source node -- a mismatch is a broken host-init registry, not a
     property of the schedule. *)
  if not (Ops.equal_prec (Ndarray.get_prec src_nd) src_prec) then
    invalid_arg ("Schedule.Stage: hoisted staging: host-init precision mismatch for " ^ debug);
  (* invariant: as above. *)
  if not (Array.equal Int.equal (Ndarray.dims src_nd) src_dims) then
    invalid_arg ("Schedule.Stage: hoisted staging: host-init dims mismatch for " ^ debug);
  (* Zero-filled at creation: pad slots of edge tiles (never written below) must read as zeros. *)
  let dst = Ndarray.create_array ~debug prec ~dims:packed_dims ~padding:(Some ([||], 0.0)) in
  let n_syms = Array.length sym_extents in
  let vals = Array.create ~len:n_syms 0 in
  let eval (terms, off) = Array.fold terms ~init:off ~f:(fun acc (c, p) -> acc + (c * vals.(p))) in
  let src_idx = Array.create ~len:(Array.length src_dims) 0 in
  let dst_idx = Array.create ~len:(Array.length packed_dims) 0 in
  let pack ~set_elem =
    let rec go d =
      if d = n_syms then (
        Array.iteri src_prog ~f:(fun a pr -> src_idx.(a) <- eval pr);
        (* The edge guard: out-of-range coordinates arise only from edge tiles. *)
        if Array.for_alli src_idx ~f:(fun a i -> i < src_dims.(a)) then (
          Array.iteri packed_prog ~f:(fun a pr -> dst_idx.(a) <- eval pr);
          set_elem ()))
      else
        for v = 0 to sym_extents.(d) - 1 do
          vals.(d) <- v;
          go (d + 1)
        done
    in
    go 0
  in
  (* Integer sources take the typed branch: [hoisted_read_rounding] rejects their rounded reads, and
     [exact_widening] rejects every different panel precision. *)
  (if Option.is_none round_value && Ops.equal_prec src_prec prec then
     Ndarray.apply2
       {
         f2 =
           (fun src dstb ->
             pack ~set_elem:(fun () ->
                 Stdlib.Bigarray.Genarray.set dstb dst_idx
                   (Stdlib.Bigarray.Genarray.get src src_idx)));
       }
       src_nd dst
   else
     (* An unrounded pack only widens exactly (gh-ocannl-575). A rounded pack first narrows at the
        read's precision, even when source and panel are both f32. *)
     let round = Option.value round_value ~default:Fn.id in
     pack ~set_elem:(fun () ->
         Ndarray.set_from_float dst dst_idx (round (Ndarray.get_as_float src_nd src_idx))));
  dst

(* "[Tile_mma] is a barrier": the intrinsic's emission contract brackets the block in workgroup
   barriers on every barrier-capable backend ({!optop.Tensorize} docs) — every rendering form (the
   per-statement intrinsic, the fragment-scope update, the register-tiled and lane-0 scalar
   fallbacks) ENDS with one. Only the leading bracket is form-dependent: the fragment-update form
   emits it once, on the scope that wraps the anchor loop, rather than per iteration — so a barrier
   may be elided against what FOLLOWS it only when that is an explicit [Workgroup_barrier], never
   against a [Tile_mma]'s leading bracket. Conservative on every other statement: [If] is
   predicated, and a dead loop executes nothing. *)
let rec ends_with_barrier (llc : Low_level.t) : bool =
  match llc with
  | Low_level.Workgroup_barrier | Low_level.Tile_mma _ -> true
  | Low_level.Seq (_, b) -> ends_with_barrier b
  (* Hardware axes bind rather than iterate; a serial loop ends with its (non-empty) last
     iteration's end. A dead loop executes nothing, so it ends with no barrier. *)
  | Low_level.For_loop { body; from_; to_; _ } -> to_ >= from_ && ends_with_barrier body
  | _ -> false

(* The tensor nodes a statement writes, recursing into loop / guard / local-scope bodies. *)
let written_nodes (llc : Low_level.t) : Set.M(Tn).t =
  let open Low_level in
  let rec code acc llc =
    match llc with
    (* [Tile_mma] counts atomically as its write; its scalar fallback is not entered. *)
    | Tile_mma { d = tn, _; _ } -> Set.add acc tn
    | _ ->
        let init = Option.fold (direct_write llc) ~init:acc ~f:Set.add in
        fold_stmt_children ~stmt:code ~scalar ~init llc
  and scalar acc (llsc : scalar_t) = fold_scalar_children ~stmt:code ~scalar ~init:acc llsc in
  code (Set.empty (module Tn)) llc

(* The precision a schedule-minted scratch tile of [tn] may take: the precision its values hold,
   [tn]'s storage precision unless they are read rounded ([holds], gh-ocannl-1975), or an exact
   widening of it (a narrow float to f32/f64). [Stage.tile_prec] and [Privatize.acc_prec] share it:
   a narrowing tile would change values the schedule is not licensed to change. *)
let exact_widening ?holds ~what (tn : Tn.t) (p : Ops.prec) : (Ops.prec, refusal) Result.t =
  let storage = Option.value holds ~default:(Lazy.force tn.Tn.storage_prec) in
  match p with
  | _ when Ops.equal_prec p storage -> Ok p
  | (Ops.Single_prec _ | Ops.Double_prec _) when Ops.is_narrow_float storage -> Ok p
  | _ ->
      refuse
        (Stdlib.Format.asprintf "%s %s is not an exact widening of %s storage for %a" what
           (Ops.prec_string p) (Ops.prec_string storage) Tn.Debug_name.pp (Tn.debug_name tn))

(* One [Stage] op judged against one program: what both arms read, computed by {!stage_plan}, which
   refuses before either arm mints, so a refused [Stage] leaves the placements, the traced store and
   the tile-id counter as they were (gh-ocannl-2663). Every loop a tile part names encloses the
   staged read, and in the hoisted arm every outer-part symbol is an enclosing loop: the plan
   refused otherwise. *)
type stage_access = {
  st_source : Tn.t;
  st_idcs : Indexing.Index_vec.t;  (** The index vector of the staged reads. *)
  st_stack : floop array;  (** The loops enclosing a staged read, outermost-first. *)
  st_round : Ops.prec option;  (** The precision the staged reads round to, if a read rounds. *)
  st_prec : Ops.prec;  (** The tile's precision. *)
  st_decomp : ((int * Indexing.symbol) list * (int * Indexing.symbol) list * int) array;
      (** Per source axis: tile part (terms over tile loops), outer part, offset. *)
  st_tile_axes : (int * int) array;
      (** Source axes with a tile part and their dims, packed order. *)
  st_reused : Indexing.symbol list;  (** Workgroup tile loops, reused in the load nest. *)
  st_iterated : Indexing.symbol list;  (** Serial tile loops, iterated under fresh symbols. *)
}

(* Where the in-kernel load nest goes (the splice-target comment in {!stage_plan}). *)
type stage_splice =
  | Splice_root  (** The routine root: an unshared stage with no anchor. *)
  | Splice_holder of Indexing.symbol
      (** Around the statement holding the outermost tile loop: a shared stage with no anchor. *)
  | Splice_anchor of Indexing.symbol  (** The start of the anchor's body. *)
  | Splice_pipelined of Indexing.symbol  (** The anchor, as the rotor of a pipelined stage. *)

type stage_kernel = {
  sk_access : stage_access;
  sk_shared : bool;
  sk_cooperative : int option;
  sk_swizzle : Low_level.swizzle_kind option;
  sk_pipeline_depth : int;
  sk_tile_dims : int array;  (** The tile's dims, the minor one padded by [pad_stride]. *)
  sk_stage_axes : Low_level.hardware_axis_info list;  (** The kernel's hardware axes when shared. *)
  sk_dense_copy : bool;
  sk_in_scope : floop list;  (** The loops enclosing the staging point, outermost-first. *)
  sk_splice : stage_splice;
}

type stage_plan =
  | Stage_hoisted of {
      access : stage_access;
      round_value : (float -> float) option;
      outer_axes : ((int * Indexing.symbol) list * int * int) array;
    }
  | Stage_in_kernel of stage_kernel

(* The extent of an enclosing loop of the staged read. *)
let stage_extent st s =
  let fl =
    Option.value_exn (Array.find st.st_stack ~f:(fun fl -> Indexing.equal_symbol fl.index s))
  in
  fl.to_ - fl.from_ + 1

(* Compacting Stage (gh-ocannl-502, gh-ocannl-1148): see {!stage_compaction_factor}. The tile
   coordinate of axis [a] is its tile part divided by the factor when the factor exceeds 1; only the
   load's source index (and its edge guard) keeps the stride. *)
let stage_compacted decomp a =
  let tp, _, _ = decomp.(a) in
  let g = stage_compaction_factor tp in
  if g > 1 then Some (List.map tp ~f:(fun (c, s) -> (c / g, s))) else None

let stage_tile_terms decomp a =
  let tp, _, _ = decomp.(a) in
  Option.value (stage_compacted decomp a) ~default:tp

(* Pick a copy loop for a workgroup axis of [width] at hardware [slot]. Always prefer an innermost
   untouched dividing loop ([e % width = 0]) first so the full workgroup width stays active; when
   none divides evenly, dense copy allows higher slots to refold an already-folded dividing loop
   (supporting 3D workgroups folding two axes onto one tile dim, e.g. 64x64x8 with (8,2,16)), while
   the non-dense fallback drops onto an untouched [e <= width] loop (innermost for slot 0, longest
   for higher slots). *)
let stage_copy_candidate ~dense ~slot ~width loops =
  let pick_div pred =
    List.filter loops ~f:(fun (_, e, f) -> pred f && e % width = 0) |> List.last
  in
  match pick_div (fun f -> not f) with
  | Some _ as divide -> divide
  | None ->
      if dense then if slot = 0 then None else pick_div Fn.id
      else if slot = 0 then List.find (List.rev loops) ~f:(fun (_, e, f) -> (not f) && e <= width)
      else
        List.filter loops ~f:(fun (_, e, f) -> (not f) && e <= width)
        |> List.max_elt ~compare:(fun (_, e1, _) (_, e2, _) -> Int.compare e1 e2)

(* [Stage]'s judgment: every precondition of both arms, in the order the op has always checked them,
   and nothing minted -- no tile, no fresh symbol, no placement. *)
let stage_plan ~source ~tile_loops ~shared ~cooperative ~hoisted ~swizzle ~pad_stride
    ~pipeline_depth ~tile_prec (opt : Low_level.optimized) : (stage_plan, refusal) Result.t =
  let open Low_level in
  let open Result_syntax in
  let* () = if List.is_empty tile_loops then refuse "Schedule.Stage: empty tile_loops" else Ok () in
  let source_prec = Lazy.force source.Tn.storage_prec in
  let* () =
    result_option_iter cooperative ~f:(fun w ->
        if not shared then refuse "Schedule.Stage: cooperative staging requires shared = true"
        else if w <= 0 then refuse "Schedule.Stage: cooperative simd width must be positive"
        else Ok ())
  in
  let* () =
    if pipeline_depth < 1 then
      refuse (Printf.sprintf "Schedule.Stage: pipeline_depth must be >= 1, got %d" pipeline_depth)
    else if pipeline_depth > 1 && Option.is_none cooperative then
      refuse
        "Schedule.Stage: pipeline_depth > 1 requires cooperative staging (the rotation pipelines \
         the cooperative copy against the compute; packing and reused-workgroup stagings have no \
         prefetch to overlap)"
    else if pipeline_depth > max_pipeline_depth then
      refuse
        (Printf.sprintf
           "Schedule.Stage: pipeline_depth %d is not implemented in gh-ocannl-487: both the \
            portable form and the cp.async arm have single-step lookahead (one prefetch per \
            iteration, completed behind one barrier resp. one wait-all), keeping at most one block \
            in flight — copies beyond 2 would only consume shared memory; deeper pipelines need \
            commit-group/wait-group bookkeeping in the async arms"
           pipeline_depth)
    else if hoisted && shared then
      refuse "Schedule.Stage: hoisted staging requires shared = false (it emits no load nest)"
    else if Option.is_some swizzle && not shared then
      refuse
        "Schedule.Stage: swizzle is a shared-memory bank-conflict layout, it requires shared = true"
    else Ok ()
  in
  let* accesses = collect_source_accesses ~source opt.llc in
  (* The staged reads are the ones whose index vector mentions a tile loop (gh-ocannl-1147). Every
     other read of [source] keeps reading the source: a second consumer in another nest (the max
     pool or 3x3 conv beside a strided 1x1 shortcut, the K and V projections beside Q), or a read
     under the tile loops that does not vary with them. [source] is never written in the routine
     ([collect_source_accesses] refuses a write), so staging is a copy, not a move, and an unstaged
     read stays correct untouched; the remaps below match the staged index vector, which names a
     tile loop no unstaged read mentions. Only the staged reads must agree on one index vector (v1).
     With no staged read at all, the first read stands in, so the tile-loop occurrence check below
     names the missing loop. *)
  let staged =
    List.filter accesses ~f:(fun (idcs, _, _, _) ->
        Indexing.Index_vec.exists idcs ~f:(Indexing.axis_index_mentions_any tile_loops))
  in
  let* idcs0, stack0, scope0, round0 =
    match (staged, accesses) with
    | [], [] ->
        refuse
          (Stdlib.Format.asprintf "Schedule.Stage: no reads of %a in the routine" Tn.Debug_name.pp
             (Tn.debug_name source))
    | hd :: _, _ | [], hd :: _ -> Ok hd
  in
  let* () =
    result_list_iter staged ~f:(fun (idcs, _, _, round) ->
        if not (Indexing.Index_vec.equal idcs idcs0) then
          refuse
            (Stdlib.Format.asprintf
               "Schedule.Stage: v1 requires all reads of %a under the tile loops to use identical \
                index vectors"
               Tn.Debug_name.pp (Tn.debug_name source))
        else if not (Option.equal Ops.equal_prec round round0) then
          refuse
            (Stdlib.Format.asprintf
               "Schedule.Stage: reads of %a under the tile loops round differently, and one tile \
                holds one value per cell"
               Tn.Debug_name.pp (Tn.debug_name source))
        else Ok ())
  in
  (* A tile holds the read's rounded value. In-kernel staging rounds in the load nest; a hoisted
     panel must have a host conversion with the same one-step semantics. *)
  let* round_value =
    if not hoisted then Ok None
    else
      result_option_map round0 ~f:(fun round_prec ->
          match hoisted_read_rounding ~source ~round_prec with
          | Some round -> Ok round
          | None ->
              refuse
                (Stdlib.Format.asprintf
                   "Schedule.Stage: no verified host rounding for hoisted source %a"
                   Tn.Debug_name.pp (Tn.debug_name source)))
  in
  (* [tile_prec] admits exact widenings only (gh-ocannl-575): a widening is value-preserving and its
     round-trip is the identity, so the transform stays numerics-preserving no matter which
     precision the consumers compute at. *)
  let* stage_prec =
    match tile_prec with
    | None -> Ok (Option.value round0 ~default:source_prec)
    | Some p -> exact_widening ?holds:round0 ~what:"Schedule.Stage: tile_prec" source p
  in
  let stack0 =
    Array.of_list stack0
    (* outermost-first *)
  in
  let is_tile s = List.mem tile_loops s ~equal:Indexing.equal_symbol in
  let depth_of s = Array.findi stack0 ~f:(fun _ fl -> Indexing.equal_symbol fl.index s) in
  let floop_of s =
    match depth_of s with
    | Some (_, fl) -> Ok fl
    | None ->
        refuse
          ("Schedule.Stage: tile loop " ^ Indexing.symbol_ident s
         ^ " does not enclose the source access")
  in
  (* Per source axis: tile part (terms over tile loops), outer part, offset. A flattened
     ([Sub_axis]) axis carries no symbol of its own, so it has neither part and is no tile axis: the
     component after it holds the flattened coordinate, the load reads the source through
     {!Indexing.rename_symbols}, which keeps the [Sub_axis], and its edge guard bounds that
     component by the run's extent product ({!Affine.axis_extents}). The hoisted path refuses a
     flattened access below. *)
  let* decomp =
    result_vec_map idcs0 ~f:(fun idx ->
        match Indexing.terms_of_index idx with
        | Indexing.Concatenated -> refuse "Schedule.Stage: Concat indices are unsupported"
        | Indexing.Flattened -> Ok ([], [], 0)
        | Indexing.Terms (terms, offset) ->
            let tile_part, outer_part = List.partition_tf terms ~f:(fun (_, s) -> is_tile s) in
            Ok (tile_part, outer_part, offset))
  in
  let* () =
    result_array_iter decomp ~f:(fun (tp, _, _) ->
        result_list_iter tp ~f:(fun (c, s) ->
            let* () =
              if c <= 0 then refuse "Schedule.Stage: nonpositive coefficient on a tile loop index"
              else Ok ()
            in
            let* fl = floop_of s in
            if fl.from_ <> 0 then refuse "Schedule.Stage: tile loops must start at 0" else Ok ()))
  in
  let* () =
    result_list_iter tile_loops ~f:(fun s ->
        if
          not
            (Array.exists decomp ~f:(fun (tp, _, _) ->
                 List.exists tp ~f:(fun (_, s') -> Indexing.equal_symbol s s')))
        then
          refuse
            ("Schedule.Stage: tile loop " ^ Indexing.symbol_ident s
           ^ " does not occur in the source access")
        else Ok ())
  in
  (* Every tile-part symbol was validated in [stack0] above, and hoisted outer-part symbols are
     validated against [depth_of] before [outer_axes] calls [extent]. *)
  let extent s =
    let _, fl = Option.value_exn (depth_of s) in
    fl.to_ - fl.from_ + 1
  in
  let compacted = stage_compacted decomp and tile_terms = stage_tile_terms decomp in
  (* Tile axes: source axes with a nonempty tile part; dim = the range of the tile coordinate over
     the tile loops' extents (the loop extent for a compacted single strided term). Ordered by the
     position in [tile_loops] of each axis's first tile-part symbol (stable within source order), so
     the caller's [tile_loops] order picks the packed layout (see the section comment). *)
  let tile_axes =
    Array.filter_mapi decomp ~f:(fun a (tp, _, _) ->
        if List.is_empty tp then None
        else
          Some
            (a, List.fold (tile_terms a) ~init:1 ~f:(fun acc (c, s) -> acc + (c * (extent s - 1)))))
  in
  let tile_loop_pos s =
    match List.findi tile_loops ~f:(fun _ s' -> Indexing.equal_symbol s s') with
    | Some (p, _) -> p
    | None -> List.length tile_loops
  in
  let tile_axes =
    Array.sorted_copy tile_axes ~compare:(fun (a1, _) (a2, _) ->
        let key a =
          let tp, _, _ = decomp.(a) in
          List.map tp ~f:(fun (_, s) -> tile_loop_pos s)
          |> List.min_elt ~compare:Int.compare
          |> Option.value ~default:(List.length tile_loops)
        in
        match Int.compare (key a1) (key a2) with 0 -> Int.compare a1 a2 | c -> c)
  in
  (* Classify tile loops: Workgroup-typed loops are reused as cooperating thread indices in the load
     nest; Serial ones are iterated under fresh symbols. *)
  let* reused, iterated =
    result_list_partition tile_loops ~f:(fun s ->
        let* fl = floop_of s in
        match fl.axis with
        | Workgroup | Workgroup_reduce -> Ok true
        | Serial | Vectorized -> Ok false
        | Grid -> refuse "Schedule.Stage: a Grid-typed loop cannot be a tile loop"
        | Unrolled ->
            refuse "Schedule.Stage: apply Stage before (materializing) Unroll of a tile loop")
  in
  let* () =
    if (not shared) && not (List.is_empty reused) then
      refuse "Schedule.Stage: non-shared (packing) staging requires Serial tile loops"
    else if Option.is_some cooperative && not (List.is_empty reused) then
      refuse
        "Schedule.Stage: cooperative staging requires Serial tile loops (the fresh lane loop is \
         the cooperating axis; reusing Workgroup tile loops is the non-cooperative mode)"
    else Ok ()
  in
  let access =
    {
      st_source = source;
      st_idcs = idcs0;
      st_stack = stack0;
      st_round = round0;
      st_prec = stage_prec;
      st_decomp = decomp;
      st_tile_axes = tile_axes;
      st_reused = reused;
      st_iterated = iterated;
    }
  in
  if hoisted then
    (* Hoisted (out-of-routine) packing for a compile-time-constant source (gh-ocannl-470): the
       packed layout covers the whole source — one packed axis per outer coordinate followed by the
       tile axes — so no load nest is emitted; the reads are remapped to a fresh host-initialized
       constant whose buffer is packed on the host at link time and uploaded once per device into
       the constant pool. *)
    let* () =
      result_array_iteri decomp ~f:(fun a _ ->
          if Option.is_some (compacted a) then
            refuse
              "Schedule.Stage: hoisted staging does not support compacting a strided tile part \
               (v1) — its blocked outer decomposition assumes the tile part addresses the source \
               densely"
          else Ok ())
    in
    let* () =
      if Indexing.Index_vec.exists idcs0 ~f:(function Indexing.Sub_axis -> true | _ -> false) then
        refuse
          "Schedule.Stage: hoisted staging does not support a flattened (Sub_axis) source access \
           (v1) — its link-time packing program addresses each source axis by its own dim"
      else if not (Host_inits.mem source) then
        refuse
          (Stdlib.Format.asprintf
             "Schedule.Stage: hoisted staging requires registered host-init data for %a"
             Tn.Debug_name.pp (Tn.debug_name source))
      else if not (hoist_known_constant opt.Low_level.optimize_ctx.placements source) then
        refuse
          (Stdlib.Format.asprintf
             "Schedule.Stage: hoisted staging requires a known-constant source, got %a"
             Tn.Debug_name.pp (Tn.debug_name source))
      else
        match Lazy.force source.Tn.padding with
        | Some _ ->
            refuse
              (Stdlib.Format.asprintf
                 "Schedule.Stage: hoisted staging does not support a padded source: %a"
                 Tn.Debug_name.pp (Tn.debug_name source))
        | None -> Ok ()
    in
    (* Packing runs at link time, outside the routine: every outer-part symbol must be an enclosing
       loop with a known extent (static/dynamic indices have no binding there), and the affine maps
       below need nonnegative source coordinates. *)
    let* () =
      result_array_iter decomp ~f:(fun (_, op_, off) ->
          let* () =
            if off < 0 then
              refuse "Schedule.Stage: hoisted staging requires nonnegative index offsets"
            else Ok ()
          in
          result_list_iter op_ ~f:(fun (c, s) ->
              if c <= 0 then
                refuse "Schedule.Stage: hoisted staging requires positive outer-part coefficients"
              else if Option.is_none (depth_of s) then
                refuse
                  ("Schedule.Stage: hoisted staging requires outer-part symbol "
                 ^ Indexing.symbol_ident s ^ " to be bound by an enclosing loop")
              else Ok ()))
    in
    let tile_dim a = Array.find_map tile_axes ~f:(fun (a', d) -> Option.some_if (a = a') d) in
    (* Packed outer axes, in source-axis order: on a tiled axis the outer part (plus offset) divided
       by the tile dim is the tile-count coordinate (divisibility required — the standard blocked
       decomposition [k := bk*KT + k_i] satisfies it); an axis without a tile part keeps its outer
       index expression as-is. Raw [(terms, offset, extent)] — the terms drive both the consumer's
       remapped reads and the host-side packing program. *)
    let+ outer_axes =
      result_array_filter_mapi decomp ~f:(fun a (_tp, op_, off) ->
          if List.is_empty op_ && off = 0 then Ok None
          else
            match tile_dim a with
            | None ->
                let ext =
                  List.fold op_ ~init:(off + 1) ~f:(fun acc (c, s) -> acc + (c * (extent s - 1)))
                in
                Ok (Some (op_, off, ext))
            | Some t_a ->
                let* () =
                  result_list_iter op_ ~f:(fun (c, _) ->
                      if c % t_a <> 0 then
                        refuse
                          "Schedule.Stage: hoisted staging requires outer-part coefficients \
                           divisible by the tile dim of their axis"
                      else Ok ())
                in
                let* () =
                  if off % t_a <> 0 then
                    refuse
                      "Schedule.Stage: hoisted staging requires the index offset divisible by the \
                       tile dim of its axis"
                  else Ok ()
                in
                let q = List.map op_ ~f:(fun (c, s) -> (c / t_a, s)) in
                let qoff = off / t_a in
                let ext =
                  List.fold q ~init:(qoff + 1) ~f:(fun acc (c, s) -> acc + (c * (extent s - 1)))
                in
                Ok (Some (q, qoff, ext)))
    in
    Stage_hoisted { access; round_value; outer_axes }
  else
    (* The insertion point L*: the deepest loop that must stay outside the tile — carrying an
       outer-part symbol or a reused workgroup tile axis. *)
    let outer_sym_depths =
      Array.to_list decomp
      |> List.concat_map ~f:(fun (_, op_, _) -> op_)
      |> List.filter_map ~f:(fun (_, s) -> Option.map (depth_of s) ~f:fst)
    in
    let reused_depths = List.map reused ~f:(fun s -> fst (Option.value_exn (depth_of s))) in
    let lstar_depth = List.max_elt (outer_sym_depths @ reused_depths) ~compare:Int.compare in
    (* gh-ocannl-1534: an anchor bound inside a [Local_scope] body. The tile holds the source cells
       for ONE value of the anchor (and of every outer-part loop), so the loads must run once per
       anchor iteration -- inside the scope body, which may write no tensor node (gh-ocannl-1467:
       the body is hoisted out of its position). Hoisting them ahead of the statement holding the
       scope is unsound at this tile shape: the anchor is unbound there, and one slice of the source
       would stand in for all of them. Staging the scope's whole footprint ahead of it is a LARGER
       tile -- the same op with the scope-bound loops of the staged index added to [tile_loops] --
       which the caller can ask for; this op never grows the tile on its own (the tile is sized by
       [tile_loops], and shared-memory budgets and the cost model read it off the op). Refused here,
       named for the decline census and before any tile is minted, on every staged read's path
       (copies of a materializing mint share their binders).

       The splice below rewrites EVERY binder of the anchor, so a binder no staged read sits under
       escapes this check: inside a scope body it would get loads the body cannot hold. The post-op
       scope-grammar gate refuses that ({!apply_opt_op}; [schedule_op_scope_purity],
       gh-ocannl-2313), and no shipped chain reaches it (gh-ocannl-2366). Entry binders are unique
       ([Low_level.validate_loop_binders]); an op repeats one only by copying a loop body -- a
       materializing [Unroll], a [Partition], [Tensorize]'s contraction, [Fuse_epilogue]'s rebuilt
       nests -- or, for a pipelined [Stage], its own fresh load-nest loops, outside every scope. The
       copies one op makes share the scope placement, and each keeps its copy of the staged read
       until something folds them (the chain's trailing simplify, or [Fuse_epilogue]'s own, which
       runs mid-chain), so the uncovered binder needs a difference the copies acquire later -- that
       fold dropping the read from one copy, a materializing op minting its accumulator scope in one
       copy and declining in another, or tile loops naming one [Partition] segment's symbol so only
       that copy's reads are staged; the argument therefore rests on operation order. Every shipped
       chain puts its [Stage]s ahead of all the copying ops: the sketch families ([Sketch_families])
       emit Swap, Split, Pad, Retype, Expand_zero and Coalesce, then the Stages, then Privatize,
       Tensorize, the materializing Unrolls of tile loops and the k-block Partition; the CPU
       channel-vector preset follows the Grid retypes with Swap, Stage, Privatize and a Vectorized
       retype; autotune builds no [Stage], and appends its moves after a seed's ops (its
       split-reduce prelude ahead of the seeds is Swap, Coalesce and statement-level
       [Split_reduce]). So at a shipped [Stage] the anchor has one binder, the one on the staged
       reads' path, and the gate is a backstop for user-written chains. A selective splice (only the
       binders on staged reads' paths) waits for a chain that needs it. *)
    let* () =
      result_option_iter lstar_depth ~f:(fun ld ->
          let anchor = stack0.(ld).index in
          result_list_iter staged ~f:(fun (_, stack, scope, _) ->
              match scope with
              | None -> Ok ()
              | Some (d, id) -> (
                  match List.findi stack ~f:(fun _ fl -> Indexing.equal_symbol fl.index anchor) with
                  | Some (depth, _) when depth >= d ->
                      let bound_inside =
                        List.drop stack d
                        |> List.filter ~f:(fun fl ->
                            Array.exists decomp ~f:(fun (_, op_, _) ->
                                List.exists op_ ~f:(fun (_, s) -> Indexing.equal_symbol s fl.index)))
                        |> List.map ~f:(fun fl -> Indexing.symbol_ident fl.index)
                      in
                      refuse
                        (Stdlib.Format.asprintf
                           "Schedule.Stage: the staging anchor %s (the deepest loop the staged \
                            index of %a varies with outside tile_loops) is bound inside the body \
                            of local scope %s%a: the loads would land in a scope body, which \
                            writes no tensor node, and hoisted ahead of the scope they could not \
                            see the anchor (gh-ocannl-1534) -- add %s to tile_loops to stage the \
                            scope's whole footprint ahead of it"
                           (Indexing.symbol_ident anchor) Tn.Debug_name.pp (Tn.debug_name source)
                           (Low_level.scope_local_prefix id.Low_level.scope_id)
                           Tn.Debug_name.pp (Tn.debug_name id.Low_level.tn)
                           (String.concat ~sep:", " bound_inside))
                  | _ -> Ok ())))
    in
    (* Serial tile loops may sit above or below L*: the load nest iterates them under fresh symbols,
       so only outer-part symbols and reused workgroup axes pin the staging point. *)
    let prec = stage_prec in
    let tile_dims = Array.map tile_axes ~f:snd in
    (* [pad_stride] (gh-ocannl-481 item 4): round the tile's MINOR dim up to a multiple, so the
       tile's leading-dimension stride — which is that dim, and which every consumer reads off the
       node — becomes the padded one while the iterated index space stays the unpadded extents. Two
       payoffs, both about the stride rather than the data: shared-memory bank conflicts on a
       strided read of the tile, and layout rules stated on the stride (a fragment load's
       ld-multiple constraint; [Swizzle_b128]'s 16-byte-unit count, hence "pad first, then check" —
       the validation below runs on the padded dims).

       The padded slots hold nothing in the row-major case: no loop reaches them, so they are
       neither written nor read (the {!Low_level.zero_fringe} contract is about the fringe of the
       staged SOURCE region within the iterated space, which is unaffected). Under a swizzle they do
       carry data — the XOR is a bijection of the whole padded row — and reads use the same map, so
       that case is coherent too. *)
    let* tile_dims =
      match pad_stride with
      | None -> Ok tile_dims
      | Some p ->
          let n = Array.length tile_dims in
          if p <= 1 then refuse (Printf.sprintf "Schedule.Stage: pad_stride must be > 1, got %d" p)
          else if n < 2 then
            refuse
              "Schedule.Stage: pad_stride pads the minor dim against the row stride, so it \
               requires a tile with at least two axes"
          else begin
            let padded = Array.copy tile_dims in
            padded.(n - 1) <- (tile_dims.(n - 1) + p - 1) / p * p;
            Ok padded
          end
    in
    let* () =
      result_option_iter swizzle ~f:(fun kind ->
          let n = Array.length tile_dims in
          if n < 2 then
            refuse
              "Schedule.Stage: swizzle requires a tile with at least two axes (the minor axis is \
               XORed against the row prefix)"
          else
            let c = tile_dims.(n - 1) in
            (* Each flavor's XOR must stay inside the row, so the count of units it permutes must be
               a power of two > 1 — elements for [Swizzle_elem], 16-byte groups for [Swizzle_b128]
               (gh-ocannl-481 item 3, D1). The b128 count is NOT implied by the element one: it is
               coarser, so it admits minor extents the element flavor rejects (a 24-element f16 row
               is 3 units, rejected; a 12-element f32 row is 3 units, rejected) and rejects extents
               the element flavor accepts (a 2-element f32 row does not fill one unit). Item 4's
               [pad_stride] is the knob for shapes whose natural minor extent misses it: pad first,
               then check — this validation runs on the padded dims. *)
            match kind with
            | Low_level.Swizzle_elem ->
                if c < 2 || c land (c - 1) <> 0 then
                  refuse
                    (Printf.sprintf
                       "Schedule.Stage: swizzle requires a power-of-two minor tile dim > 1, got %d"
                       c)
                else Ok ()
            | Low_level.Swizzle_b128 ->
                let row_bytes = c * Ops.prec_in_bytes prec in
                if row_bytes % 16 <> 0 then
                  refuse
                    (Printf.sprintf
                       "Schedule.Stage: Swizzle_b128 requires the minor tile dim to span a \
                        multiple of 16 bytes, got %d elements of %s (%d bytes)"
                       c (Ops.prec_string prec) row_bytes)
                else
                  let units = row_bytes / 16 in
                  if units < 2 || units land (units - 1) <> 0 then
                    refuse
                      (Printf.sprintf
                         "Schedule.Stage: Swizzle_b128 requires a power-of-two count > 1 of \
                          16-byte units per row, got %d"
                         units)
                  else Ok ())
    in
    let stage_axes = if shared then hardware_axes opt.llc else [] in
    (* A dense, separable tile can use one copy coordinate per tile axis, independently of the
       Workgroup/register decomposition the consumer uses. Keep the allocation and reads unchanged:
       only the load's source and destination indices use these fresh coordinates. Copy loops follow
       source-axis order even for a transposed packed tile, so slot 0 addresses the source's minor
       axis rather than the consumer's packed minor axis.

       Transposed-tile bank-conflict guard (gh-ocannl-1842): when the source minor axis differs from
       the tile's packed minor axis, remapping slot 0 onto the source minor axis writes down the
       tile's major axis (stride = padded minor dim). On an unswizzled tile whose minor row bytes
       are a multiple of 32 bytes (e.g. 32 or 64 f32), that destroys [STS.128] vectorization and
       creates 8-way/16-way shared-store bank conflicts (measured 2-7% slower in staging#2047).
       Require a bank-deconflicting layout (swizzle or non-32B-multiple padded row) for transposed
       tiles; non-transposed tiles keep contiguous shared stores and always qualify. *)
    let transposed_source_minor =
      let n = Array.length tile_axes in
      if n < 2 then false
      else
        let a_tile_minor = fst tile_axes.(n - 1) in
        let a_src_minor = Array.fold tile_axes ~init:(-1) ~f:(fun acc (a, _) -> Int.max acc a) in
        a_src_minor <> a_tile_minor
    in
    let transposed_layout_ok =
      (not transposed_source_minor) || Option.is_some swizzle
      || tile_dims.(Array.length tile_dims - 1) * Ops.prec_in_bytes prec % 32 <> 0
    in
    let dense_copy =
      shared && Option.is_none cooperative && transposed_layout_ok
      && (not (List.is_empty reused))
      && Array.for_all decomp ~f:(fun (_, outer, _) ->
          List.for_all outer ~f:(fun (_, s) ->
              match depth_of s with
              | Some (_, { axis = Workgroup | Workgroup_reduce; _ }) -> false
              | _ -> true))
      && List.for_all tile_loops ~f:(fun s ->
          Array.count tile_axes ~f:(fun (a, _) ->
              List.exists (tile_terms a) ~f:(fun (_, t) -> Indexing.equal_symbol s t))
          = 1)
      && Array.for_all tile_axes ~f:(fun (a, e) ->
          List.sort (tile_terms a) ~compare:(fun (c, _) (d, _) -> Int.compare c d)
          |> List.fold ~init:(Some 1) ~f:(fun next (c, s) ->
              Option.bind next ~f:(fun n -> if c = n then Some (n * extent s) else None))
          |> Option.value_map ~default:false ~f:(Int.equal e))
      (* Every in-scope workgroup axis must divide a remaining copy loop so no axis falls back to a
         guard or representative thread. *)
      && Option.value_map lstar_depth ~default:false ~f:(fun ld ->
          let remaining =
            ref
              (Array.to_list tile_axes
              |> List.sort ~compare:(fun (a, _) (b, _) -> Int.compare a b)
              |> List.map ~f:(fun (a, e) -> (a, e, false)))
          in
          Array.to_list (Array.sub stack0 ~pos:0 ~len:(ld + 1))
          |> List.rev
          |> List.for_all ~f:(fun fl ->
              match fl.axis with
              | Workgroup | Workgroup_reduce -> (
                  let w = fl.to_ - fl.from_ + 1 in
                  if fl.from_ <> 0 || w < 1 then false
                  else if w = 1 then true
                  else
                    let slot =
                      List.find_exn stage_axes ~f:(fun a ->
                          Poly.equal a.ha_kind `Workgroup
                          && Indexing.equal_symbol a.ha_index fl.index)
                      |> fun a -> a.ha_slot
                    in
                    match stage_copy_candidate ~dense:true ~slot ~width:w !remaining with
                    | Some (a, e, _) when e % w = 0 ->
                        let q = e / w in
                        remaining :=
                          List.filter_map !remaining ~f:(fun (b, eb, fb) ->
                              if a <> b then Some (b, eb, fb)
                              else if q > 1 then Some (b, q, true)
                              else None);
                        true
                    | _ -> false)
              | Serial | Grid | Vectorized | Unrolled -> true))
    in
    (* The splice target. With an anchor L* (an outer-part symbol or reused workgroup axis), the
       load nest goes at the start of L*'s body. A shared stage with no anchor (e.g. staging a
       broadcast vector indexed only by serial tile loops) must NOT go to the routine root: every
       hardware thread executes top-level statements, and no workgroup index symbol is bound there
       to restrict the loads — so wrap the outermost tile loop instead, where the workgroup axes
       enclosing the consumer also enclose (and can guard) the loads (PR #90 review). Where that
       loop is bound inside a [Local_scope] body (gh-ocannl-1534), the loads and barriers wrap the
       statement holding the scope instead ({!rewrite_loop_holder}): the body is hoisted out of its
       position and may hold neither, and with no anchor the tile depends on no loop between that
       statement and the tile loop, so loading it there copies the same cells -- once per execution
       of the statement rather than once per execution of the tile loop. Packing (shared = false)
       writes per-thread scratch, so the root is fine. *)
    let outermost_tile_depth =
      List.map tile_loops ~f:(fun s -> fst (Option.value_exn (depth_of s)))
      |> List.min_elt ~compare:Int.compare |> Option.value_exn
    in
    let wrap_outermost_tile = shared && Option.is_none lstar_depth in
    (* Loops enclosing the staging point, outermost-first: for the wrap above, the loops outside the
       scope that may hold the outermost tile loop, so a [w == 0] restriction below never names a
       loop the scope binds. *)
    let in_scope =
      match lstar_depth with
      | Some ld -> Array.to_list (Array.sub stack0 ~pos:0 ~len:(ld + 1))
      | None when wrap_outermost_tile ->
          let len =
            match scope0 with
            | Some (d, _) -> Int.min d outermost_tile_depth
            | None -> outermost_tile_depth
          in
          Array.to_list (Array.sub stack0 ~pos:0 ~len)
      | None -> []
    in
    (* Every workgroup slot active in the kernel's launch must be either reused by this tile's
       cooperative load or bound by an enclosing loop at the staging point (restricted to [w == 0]
       below): hardware threads differing only in an uncovered slot would all execute the loads,
       writing the same shared addresses concurrently — a same-value race is still a race. *)
    let* () =
      if not shared then Ok ()
      else
        let axes = stage_axes in
        let wg_axes =
          List.filter axes ~f:(fun a -> match a.ha_kind with `Workgroup -> true | `Grid -> false)
        in
        let active_slots =
          List.filter_map wg_axes ~f:(fun a -> if a.ha_extent > 1 then Some a.ha_slot else None)
          |> List.dedup_and_sort ~compare:Int.compare
        in
        let covered =
          List.filter_map in_scope ~f:(fun fl ->
              match fl.axis with
              | Workgroup | Workgroup_reduce ->
                  List.find_map wg_axes ~f:(fun a ->
                      if Indexing.equal_symbol a.ha_index fl.index then Some a.ha_slot else None)
              | Serial | Grid | Unrolled | Vectorized -> None)
        in
        (* Cooperative staging covers slot 0 by construction: the fresh lane loop is the innermost
           Workgroup loop of the load nest, and extent agreement with the kernel's other slot-0
           loops is enforced downstream by [validate_parallel]'s barrier-strength uniformity. *)
        let covered = if Option.is_some cooperative then 0 :: covered else covered in
        let missing =
          List.filter active_slots ~f:(fun s -> not (List.mem covered s ~equal:Int.equal))
        in
        if not (List.is_empty missing) then
          refuse
            (Stdlib.Format.asprintf
               "Schedule.Stage: workgroup slot(s) %s are active in this kernel but no loop binding \
                them encloses the staging point for %a: their threads would race on the shared \
                tile; restructure the schedule so the workgroup loops enclose the staging point \
                (or reuse them as tile loops)"
               (String.concat ~sep:", " (List.map missing ~f:Int.to_string))
               Tn.Debug_name.pp (Tn.debug_name source))
        else Ok ()
    in
    (* The rotor of a pipelined stage (gh-ocannl-487; the restructure is in {!stage_in_kernel}). *)
    let* pipeline_rotor =
      if pipeline_depth = 1 then Ok None
      else
        match lstar_depth with
        | Some ld when match stack0.(ld).axis with Serial -> true | _ -> false ->
            (* The prologue fills copy 0 and the renderer's first-iteration read is copy [from_ mod
               depth], so a nonzero lower bound would read an uninitialized copy (Codex P1 on PR
               #303). Unreachable today — lowering emits 0-based loops and a Partition-segmented
               anchor fails the single-index-vector rule first — so this is a defensive rejection,
               not a supported-case gate. *)
            if stack0.(ld).from_ <> 0 then
              refuse
                ("Schedule.Stage: pipeline_depth > 1 requires the staging anchor loop "
                ^ Indexing.symbol_ident stack0.(ld).index
                ^ " to start at 0 (the prologue fills buffer copy 0)")
            else if stack0.(ld).to_ < stack0.(ld).from_ then
              (* A dead anchor ([to_ < from_], supported by the IR) never executes its body, so the
                 unconditional prologue would run a load the unpipelined form never runs — an
                 unreachable body may even carry accesses that are only valid because they never
                 execute (Codex P2 on PR #303). Unreachable from real tensors (a k-block loop has at
                 least one block); defensive like the bounds check above. *)
              refuse
                ("Schedule.Stage: pipeline_depth > 1 requires the staging anchor loop "
                ^ Indexing.symbol_ident stack0.(ld).index
                ^ " to have at least one iteration (a dead anchor cannot execute the prologue copy)"
                )
            else Ok (Some stack0.(ld).index)
        | Some ld ->
            refuse
              ("Schedule.Stage: pipeline_depth > 1 requires the staging anchor loop "
              ^ Indexing.symbol_ident stack0.(ld).index
              ^ " to be Serial (the buffer rotation needs a well-defined iteration order)")
        | None ->
            refuse
              (Stdlib.Format.asprintf
                 "Schedule.Stage: pipeline_depth > 1 requires an anchored staging point (a serial \
                  loop carrying an outer-part symbol) for %a; an unanchored (broadcast) staging \
                  has no loop to rotate the buffers with"
                 Tn.Debug_name.pp (Tn.debug_name source))
    in
    let splice =
      match (lstar_depth, pipeline_rotor) with
      | Some _, Some rotor -> Splice_pipelined rotor
      | Some ld, None -> Splice_anchor stack0.(ld).index
      | None, _ when wrap_outermost_tile -> Splice_holder stack0.(outermost_tile_depth).index
      | None, _ -> Splice_root
    in
    (* The splice's own walk must reach its binder: [collect_source_accesses] also reads the
       conditions of [If]s, which the rewriting walks do not descend into. Probed here with those
       very walks, so their refusal comes before the tile is minted. *)
    let+ (_ : Low_level.t) =
      match splice with
      | Splice_pipelined sym | Splice_anchor sym ->
          rewrite_loop ~what:"Schedule.Stage" ~sym opt.llc ~f:(fun fc -> Ok (for_loop fc))
      | Splice_holder sym ->
          rewrite_loop_holder ~what:"Schedule.Stage" ~sym opt.llc ~f:Result.return
      | Splice_root -> Ok opt.llc
    in
    Stage_in_kernel
      {
        sk_access = access;
        sk_shared = shared;
        sk_cooperative = cooperative;
        sk_swizzle = swizzle;
        sk_pipeline_depth = pipeline_depth;
        sk_tile_dims = tile_dims;
        sk_stage_axes = stage_axes;
        sk_dense_copy = dense_copy;
        sk_in_scope = in_scope;
        sk_splice = splice;
      }

(* Hoisted [Stage]'s rewrite: mint the packed constant, register its link-time packing, remap the
   reads. Refuses nothing: {!stage_plan} judged the op. *)
let stage_hoisted ~(site : Tn.provenance) (opt : Low_level.optimized) ~access ~round_value
    ~outer_axes : Low_level.optimized =
  let open Low_level in
  let {
    st_source = source;
    st_idcs = idcs0;
    st_round = round0;
    st_prec = stage_prec;
    st_decomp = decomp;
    st_tile_axes = tile_axes;
    _;
  } =
    access
  in
  let source_prec = Lazy.force source.Tn.storage_prec in
  let extent = stage_extent access in
  let packed_dims =
    Array.append (Array.map outer_axes ~f:(fun (_, _, ext) -> ext)) (Array.map tile_axes ~f:snd)
  in
  let packed_read_idcs =
    Indexing.Index_vec.concat
      [
        Indexing.Index_vec.of_array_map outer_axes ~f:(fun (terms, off, _) ->
            normalize_affine ~terms ~offset:off);
        Indexing.Index_vec.of_array_map tile_axes ~f:(fun (a, _) ->
            let tp, _, _ = decomp.(a) in
            normalize_affine ~terms:tp ~offset:0);
      ]
  in
  let prec = stage_prec in
  let tile = new_tile (Tn.Specified prec) ~label:"packed" ~owner:source packed_dims in
  (* A host-initialized constant: [Effectively_constant] intent, materialized in this lineage —
     [allocate_delta] routes it (read-only, host-init-backed) into the per-device constant pool, and
     [Host_inits.mem] keeps it out of the routine's required inputs. *)
  Tn.update_memory_mode tile Effectively_constant site;
  Tn.Placements.update opt.Low_level.optimize_ctx.placements tile Tn.On_device site;
  let traced_store =
    Map.add_exn opt.traced_store ~key:tile
      ~data:{ (default_traced_array tile) with read_only = true }
  in
  (* The packing program: odometer enumeration of every tile and outer symbol, evaluated through
     positional [(coefficient, symbol slot)] compiles of the affine maps. Captured eagerly — the
     lazy below must not reference the pre-remap loop structure. *)
  let syms =
    Array.to_list decomp
    |> List.concat_map ~f:(fun (tp, op_, _) -> List.map (tp @ op_) ~f:snd)
    |> List.dedup_and_sort ~compare:Indexing.Symbol.compare
    |> List.map ~f:(fun s -> (s, extent s))
    |> Array.of_list
  in
  let pos_of s =
    fst (Option.value_exn (Array.findi syms ~f:(fun _ (s', _) -> Indexing.equal_symbol s s')))
  in
  let compile_terms terms = Array.of_list_map terms ~f:(fun (c, s) -> (c, pos_of s)) in
  let src_prog = Array.map decomp ~f:(fun (tp, op_, off) -> (compile_terms (tp @ op_), off)) in
  let packed_prog =
    Array.append
      (Array.map outer_axes ~f:(fun (terms, off, _) -> (compile_terms terms, off)))
      (Array.map tile_axes ~f:(fun (a, _) ->
           let tp, _, _ = decomp.(a) in
           (compile_terms tp, 0)))
  in
  let sym_extents = Array.map syms ~f:snd in
  let src_dims = Lazy.force source.Tn.dims in
  let debug = Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name tile) in
  Host_inits.register tile
    (lazy
      (let src_nd =
         match Host_inits.find source with
         | Some l -> Lazy.force l
         | None ->
             (* invariant: forced at link time; [apply] refused a source without host-init data (the
                [Host_inits.mem] check above), so its absence here is a broken registry. *)
             invalid_arg
               (Stdlib.Format.asprintf
                  "Schedule.Stage: host-init data for %a disappeared before link" Tn.Debug_name.pp
                  (Tn.debug_name source))
       in
       (* Admission happened at apply, but a replacement registration may arrive before link. *)
       if Option.is_some round_value && not (Host_inits.single_nan_free source) then
         (* invariant: this panel was admitted for NaN-free f32 data; replacing that registration
            with incompatible data requires applying the schedule again before linking. *)
         invalid_arg
           (Stdlib.Format.asprintf
              "Schedule.Stage: host-init data for %a lost NaN-free f32 rounding eligibility before \
               link"
              Tn.Debug_name.pp (Tn.debug_name source));
       pack_constant_tile ~round_value ~debug ~src_nd ~src_dims ~src_prec:source_prec ~prec
         ~packed_dims ~sym_extents ~src_prog ~packed_prog));
  let llc =
    remap_reads ~rounded:(Option.is_some round0) ~source ~from_idcs:idcs0 ~tile
      ~tile_idcs:packed_read_idcs opt.llc
  in
  (* [pack_constant_tile] zero-fills pad slots of edge tiles, so the packed buffer satisfies the
     [zero_fringe] contract over its whole index space. *)
  { opt with llc; traced_store; zero_fringe = Set.add opt.zero_fringe tile }

(* In-kernel [Stage]'s rewrite: mint the tile, build its load nest and splice it where {!stage_plan}
   chose. Refuses nothing: the plan judged the op. *)
let stage_in_kernel ~(site : Tn.provenance) (opt : Low_level.optimized) (kp : stage_kernel) :
    (Low_level.optimized, refusal) Result.t =
  let open Low_level in
  let {
    sk_access = access;
    sk_shared = shared;
    sk_cooperative = cooperative;
    sk_swizzle = swizzle;
    sk_pipeline_depth = pipeline_depth;
    sk_tile_dims = tile_dims;
    sk_stage_axes = stage_axes;
    sk_dense_copy = dense_copy;
    sk_in_scope = in_scope;
    sk_splice = splice;
  } =
    kp
  in
  let {
    st_source = source;
    st_idcs = idcs0;
    st_round = round0;
    st_prec = prec;
    st_decomp = decomp;
    st_tile_axes = tile_axes;
    st_reused = reused;
    st_iterated = iterated;
    _;
  } =
    access
  in
  let extent = stage_extent access and tile_terms = stage_tile_terms decomp in
  let tile = new_tile (Tn.Specified prec) ~label:"tile" ~owner:source tile_dims in
  let traced_store = place_local_tile opt opt.traced_store tile site in
  let copy_loops, load_src_idcs, tile_store_idcs, copy_reused =
    if dense_copy then (
      let axes = Array.map tile_axes ~f:(fun (a, e) -> (a, Indexing.get_symbol (), e)) in
      let tiled_sym = Array.create ~len:(Indexing.Index_vec.length idcs0) None in
      Array.iter axes ~f:(fun (a, q, _) -> tiled_sym.(a) <- Some q);
      let source_idcs =
        Indexing.Index_vec.mapi idcs0 ~f:(fun a idx ->
            match tiled_sym.(a) with
            | None -> idx
            | Some q ->
                let tp, outer, offset = decomp.(a) in
                normalize_affine ~terms:((stage_compaction_factor tp, q) :: outer) ~offset)
      in
      ( Array.to_list axes
        |> List.sort ~compare:(fun (a, _, _) (b, _, _) -> Int.compare a b)
        |> List.map ~f:(fun (_, q, e) -> (q, e)),
        source_idcs,
        Indexing.Index_vec.of_array_map axes ~f:(fun (_, q, _) -> Indexing.Iterator q),
        [] ))
    else
      let fresh = List.map iterated ~f:(fun s -> (s, Indexing.get_symbol ())) in
      let load_sym s =
        match List.Assoc.find fresh ~equal:Indexing.equal_symbol s with Some s' -> s' | None -> s
      in
      let subst_terms terms = List.map terms ~f:(fun (c, s) -> (c, load_sym s)) in
      ( List.map fresh ~f:(fun (s, s') -> (s', extent s)),
        Indexing.Index_vec.map idcs0 ~f:(Indexing.rename_symbols ~f:load_sym),
        Indexing.Index_vec.of_array_map tile_axes ~f:(fun (a, _) ->
            normalize_affine ~terms:(subst_terms (tile_terms a)) ~offset:0),
        reused )
  in
  let tile_read_idcs =
    Indexing.Index_vec.of_array_map tile_axes ~f:(fun (a, _) ->
        normalize_affine ~terms:(tile_terms a) ~offset:0)
  in
  let iprec = Ops.index_prec () in
  (* Per axis, the extent its component ranges over: a component flattened over a [Sub_axis] run (a
     coalesced loop pair, gh-ocannl-1165) addresses the run's whole extent product. *)
  let src_dims = Affine.axis_extents ~dims:(Lazy.force source.Tn.dims) idcs0 in
  (* Edge guards per tile axis (construct-then-fold: [apply]'s trailing simplify erases the ones the
     loop extents prove, i.e. whenever the tile sizes divide the source extents). The guards are
     [Where]-form rather than statement [If]s: an out-of-range slot stores 0 — the add-reduce
     accumulation identity — instead of staying uninitialized, so edge tiles of a non-dividing or
     padded staging (gh-ocannl-485) are safe to read over their whole index space. The tile is
     recorded in {!Low_level.optimized.zero_fringe} accordingly. *)
  let load =
    match round0 with
    | Some t -> Round_read (Read_get (source, load_src_idcs), t)
    | None -> Get (source, load_src_idcs)
  in
  let guarded_get =
    Array.fold tile_axes ~init:load ~f:(fun rhs (a, _) ->
        let cond = range_guard ~iprec (Indexing.Index_vec.get load_src_idcs a) src_dims.(a) in
        Ternop (Ops.Where, (cond, iprec), (rhs, prec), (Constant 0., prec)))
  in
  let load_stmt = Set { tn = tile; idcs = tile_store_idcs; llsc = guarded_get; debug = "" } in
  (* Lane-aware cooperative staging (docs/design/tensorize-mma.md, "Lane-aware Stage"): a fresh
     extent-[w] [Workgroup] lane loop will wrap the load nest, so the loads are partitioned (or
     restricted) along the same hardware slot the tensorized micro-kernel's lane loop binds —
     positional slot assignment aligns the two loops at slot 0, and [validate_parallel]'s
     barrier-strength extent-uniformity rejects a width mismatch, so the only coordination with
     [Tensorize] is passing the same simd width. The partition folds the lane linearly into the
     innermost fresh copy loop (consecutive lanes touch consecutive minor-axis elements):
     division/modulo are not in the affine index algebra, so an extent that neither divides nor is
     bounded by the width falls back to the representative-lane ([w == 0]) discipline. *)
  let lane = Option.map cooperative ~f:(fun w -> (Indexing.get_symbol (), w)) in
  let lane_plan =
    match (lane, List.last copy_loops) with
    | None, _ | _, None -> `Serial_all
    | Some (w_sym, w), Some (s_inner, e) ->
        if e <= w then `Drop_inner (s_inner, e, w_sym)
        else if e % w = 0 then `Divide_inner (s_inner, e / w, w_sym, w)
        else `Restrict_lane0
  in
  let load_stmt =
    match lane_plan with
    | `Serial_all | `Restrict_lane0 -> load_stmt
    | `Drop_inner (s_inner, e, w_sym) ->
        (* The lane replaces the innermost copy loop; the edge guard folds exactly when the extent
           equals the width (construct-then-fold, as everywhere in this transform). *)
        let stmt =
          map_code
            ~fidx:(subst_axis_index ~sym:s_inner ~by:{ terms = [ (1, w_sym) ]; offset = 0 })
            load_stmt
        in
        let cond = range_guard ~iprec (Indexing.Iterator w_sym) e in
        If { cond = (cond, iprec); body = stmt }
    | `Divide_inner (s_inner, _, w_sym, w) ->
        (* [s_inner := w * s_inner + w_sym]: per copy step, the [w] lanes cover a contiguous chunk
           of the minor axis. *)
        map_code
          ~fidx:
            (subst_axis_index ~sym:s_inner ~by:{ terms = [ (w, s_inner); (1, w_sym) ]; offset = 0 })
          load_stmt
  in
  let load_nest =
    List.fold (List.rev copy_loops) ~init:load_stmt ~f:(fun body (s, e) ->
        match lane_plan with
        | `Drop_inner (si, _, _) when Indexing.equal_symbol s si -> body
        | `Divide_inner (si, ext', _, _) when Indexing.equal_symbol s si ->
            For_loop { index = s; from_ = 0; to_ = ext' - 1; body; axis = Serial }
        | _ -> For_loop { index = s; from_ = 0; to_ = e - 1; body; axis = Serial })
  in
  (* In-scope workgroup axes that do not participate in this tile would load redundantly. Each one
     is folded into a serial copy loop of its own (gh-ocannl-1661), the [Divide_inner] /
     [Drop_inner] partition of the lane-aware mode above with the axis's own threads as the lanes:
     [s := w * s + t] over [e / w] steps when the axis extent [w] divides the loop's extent [e] (the
     innermost such loop, so consecutive threads touch consecutive minor-axis elements), else [s :=
     t] under [t < e] when [e <= w] (the longest such loop). Only an axis no remaining loop admits
     keeps the representative-thread discipline: one thread ([t == 0]) loads for all. The
     restriction it replaces serialized the whole copy onto one row of threads, whose few loads in
     flight bound deep-K staged tiles (gh-ocannl-1661: 1.9x at gpt2_mini's outproj on CUDA). The
     lane-aware mode keeps the restriction: its lane loop already partitions the copy. *)
  let restrict t body =
    If
      {
        cond =
          ( Binop (Ops.Cmpeq, (Embed_index (Indexing.Iterator t), iprec), (Constant 0., iprec)),
            iprec );
        body;
      }
  in
  (* [fold_copy_loop ~s' ~f nest] replaces the copy loop [s'] of [nest] by [f] of its body. *)
  let rec fold_copy_loop ~s' ~f = function
    | For_loop { index; body; _ } when Indexing.equal_symbol index s' -> f body
    | For_loop fl -> For_loop { fl with body = fold_copy_loop ~s' ~f fl.body }
    | If { cond; body } -> If { cond; body = fold_copy_loop ~s' ~f body }
    | stmt -> stmt
  in
  let load_nest =
    if not shared then load_nest
    else
      let unfolded =
        ref
          (if Option.is_some cooperative then []
           else List.map copy_loops ~f:(fun (s', e) -> (s', e, false)))
      in
      let axes = stage_axes in
      (* Slots are assigned innermost-first by [hardware_axes]. Give slot 0 first choice of the
         minor copy loop; higher slots take the remaining dividing loops, re-folding an
         already-folded loop only when no untouched axis divides them (dense 3D workgroups). *)
      List.fold (List.rev in_scope) ~init:load_nest ~f:(fun body fl ->
          match fl.axis with
          | (Workgroup | Workgroup_reduce)
            when not (List.mem copy_reused fl.index ~equal:Indexing.equal_symbol) -> (
              let t = fl.index and w = fl.to_ - fl.from_ + 1 in
              let slot =
                List.find_exn axes ~f:(fun a ->
                    Poly.equal a.ha_kind `Workgroup && Indexing.equal_symbol a.ha_index t)
                |> fun a -> a.ha_slot
              in
              let candidate = stage_copy_candidate ~dense:dense_copy ~slot ~width:w !unfolded in
              let take s' =
                unfolded :=
                  List.filter !unfolded ~f:(fun (s'', _, _) -> not (Indexing.equal_symbol s' s''))
              in
              let replace s' q =
                unfolded :=
                  List.map !unfolded ~f:(fun (s'', e'', f'') ->
                      if Indexing.equal_symbol s' s'' then (s'', q, true) else (s'', e'', f''))
              in
              match (fl.from_, candidate) with
              | 0, Some (s', e, _) when w > 1 && e % w = 0 ->
                  let q = e / w in
                  if dense_copy && q = 1 then (
                    take s';
                    fold_copy_loop ~s'
                      ~f:(fun cbody ->
                        map_code
                          ~fidx:(subst_axis_index ~sym:s' ~by:{ terms = [ (1, t) ]; offset = 0 })
                          cbody)
                      body)
                  else (
                    if dense_copy then replace s' q else take s';
                    fold_copy_loop ~s'
                      ~f:(fun cbody ->
                        For_loop
                          {
                            index = s';
                            from_ = 0;
                            to_ = q - 1;
                            axis = Serial;
                            body =
                              map_code
                                ~fidx:
                                  (subst_axis_index ~sym:s'
                                     ~by:{ terms = [ (w, s'); (1, t) ]; offset = 0 })
                                cbody;
                          })
                      body)
              | 0, Some (s', e, _) when w > 1 ->
                  take s';
                  fold_copy_loop ~s'
                    ~f:(fun cbody ->
                      If
                        {
                          cond = (range_guard ~iprec (Indexing.Iterator t) e, iprec);
                          body =
                            map_code
                              ~fidx:
                                (subst_axis_index ~sym:s' ~by:{ terms = [ (1, t) ]; offset = 0 })
                              cbody;
                        })
                    body
              | _ -> restrict t body)
          | _ -> body)
  in
  (* The lane loop wraps the (possibly lane-restricted) load nest, including the [w == 0]
     restrictions along other in-scope workgroup axes; the barriers stay its siblings at the staging
     point — hardware [Workgroup] loops bind rather than iterate, so they remain uniformly
     reached. *)
  let load_nest =
    match lane with
    | None -> load_nest
    | Some (w_sym, w) ->
        let body =
          match lane_plan with
          | `Restrict_lane0 ->
              If
                {
                  cond =
                    ( Binop
                        ( Ops.Cmpeq,
                          (Embed_index (Indexing.Iterator w_sym), iprec),
                          (Constant 0., iprec) ),
                      iprec );
                  body = load_nest;
                }
          | `Serial_all | `Drop_inner _ | `Divide_inner _ -> load_nest
        in
        For_loop { index = w_sym; from_ = 0; to_ = w - 1; axis = Workgroup; body }
  in
  let remap llc =
    remap_reads ~rounded:(Option.is_some round0) ~source ~from_idcs:idcs0 ~tile
      ~tile_idcs:tile_read_idcs llc
  in
  (* Same-anchor load-phase grouping at depth 1 (gh-ocannl-567; the [build_pipelined] arm below is
     the same recognizer one depth up). A previous shared stage anchored at THIS loop left the body
     as [loads; barrier; compute...; barrier]. Wrapping it again would render the k-block as [loadA;
     barrier; loadB; barrier; compute; barrier; barrier]: the mid barrier serializes two independent
     copies (distinct tiles, no dependency between them), and the two trailing ones are adjacent
     with no work between. Group instead — [loadA; loadB; barrier; compute...; barrier] — one phase
     per k-block. Safety: the barrier we drop between the two load nests ordered this tile's writes
     against the previous phase's statements, so the recognizer requires that phase to read nothing
     that the remap turns into a read of THIS tile (the tile is freshly minted, so nothing else can
     reference it); and the trailing barrier we drop is redundant with the one the previous stage
     already appended. The tile's writes stay separated from its reads by the surviving mid barrier,
     and its reads from the next iteration's overwrites by the trailing one — the same two phases as
     before, in one bracket instead of two. *)
  let same_anchor_load_phase inner =
    let stmts = flat_lines [ inner ] in
    let rec split acc = function
      | Workgroup_barrier :: rest -> Some (List.rev acc, rest)
      | hd :: tl -> split (hd :: acc) tl
      | [] -> None
    in
    match split [] stmts with
    | Some (loads, rest) when (not (List.is_empty loads)) && not (List.is_empty rest) ->
        let is_staged_load stmt =
          let w = written_nodes stmt in
          (not (Set.is_empty w)) && Set.is_subset w ~of_:opt.workgroup_shared
        in
        if
          List.for_all loads ~f:is_staged_load
          (* No read of [source] in the load phase: otherwise the remap below would place a read of
             this stage's tile before the barrier that orders its writes. *)
          && List.for_all loads ~f:(fun s ->
              match collect_source_accesses ~source s with Ok [] -> true | Ok _ | Error _ -> false)
          && ends_with_barrier (unflat_lines rest)
        then Some (loads, rest)
        else None
    | _ -> None
  in
  (* [group]: the splice wraps an anchor loop's body, so an already-present load phase there belongs
     to a stage at the SAME anchor. The unanchored splices (routine root, outermost tile loop) wrap
     a whole loop nest instead and never group. *)
  let build ?(group = false) inner =
    if not shared then unflat_lines [ load_nest; remap inner ]
    else
      match if group then same_anchor_load_phase inner else None with
      | Some (loads, rest) ->
          (* [loads] read no [source], so remapping them is the identity. *)
          unflat_lines ((load_nest :: loads) @ [ Workgroup_barrier; remap (unflat_lines rest) ])
      | None -> unflat_lines [ load_nest; Workgroup_barrier; remap inner; Workgroup_barrier ]
  in
  (* Software pipelining (gh-ocannl-487): with [pipeline_depth > 1], the anchor L* — required
     [Serial], the rotor whose counter selects the buffer copy at rendering — gets the staging
     composition restructured from per-iteration [load(k); barrier; compute(k); barrier] to a
     prologue [load(from_)] before the loop, per-iteration [barrier; If (k < to_) load(k+1);
     compute(k)], and one trailing barrier after the loop. The compute subtree is remapped exactly
     as in the unpipelined form and never otherwise touched, and the loads write the same values
     into rotated copies the reads resolve to, so the rendering is bitwise identical to depth 1 —
     only the prefetch timing changes. Same-phase safety is the renderer's rotation: the in-loop
     copy targets buffer [(k+1) mod d] while the compute reads [k mod d], and the single barrier
     separates each buffer's write from its reads (one iteration apart) and from its next overwrite
     ([d - 1] iterations apart). The load nest contains no [Local_scope], so duplicating it needs no
     scope refresh; the [If] guard interval-folds to [Noop] on 1-trip loops (construct-then-fold, as
     for the edge guards above). *)
  let build_pipelined rotor fc =
    let subst by = map_code ~fidx:(subst_axis_index ~sym:rotor ~by) load_nest in
    let prologue = subst { terms = []; offset = fc.from_ } in
    let prefetch = subst { terms = [ (1, rotor) ]; offset = 1 } in
    let guard = range_guard ~iprec (Indexing.Iterator rotor) fc.to_ in
    let guarded_prefetch = If { cond = (guard, iprec); body = prefetch } in
    (* Same-anchor composition (Codex P2 on PR #303): a previous pipelined stage at this rotor
       already restructured the body to [barrier; prefetches...; compute] and appended the trailing
       barrier after the loop. Wrapping it again ([barrier; prefetch_B; barrier; prefetch_A;
       compute]) would place a barrier between the two prefetches — the copy issued before it must
       complete at that barrier, so its load no longer overlaps the compute. Instead, group this
       stage's prefetch into the SAME phase: one barrier per iteration, prefetches back to back,
       then the compute. Safety is unchanged — the prefetches write next-iteration copies of
       distinct tiles, and the single barrier still separates every copy's write from its reads (one
       iteration apart) and from its next overwrite. *)
    let same_anchor =
      Map.exists opt.pipelined ~f:(fun { pt_rotor; _ } -> Indexing.equal_symbol pt_rotor rotor)
    in
    match (same_anchor, flat_lines [ fc.body ]) with
    | true, Workgroup_barrier :: rest ->
        let body =
          unflat_lines [ Workgroup_barrier; guarded_prefetch; remap (unflat_lines rest) ]
        in
        (* The previous same-anchor stage's trailing barrier already follows the loop. *)
        unflat_lines [ prologue; for_loop { fc with body } ]
    | _ ->
        let body = unflat_lines [ Workgroup_barrier; guarded_prefetch; remap fc.body ] in
        unflat_lines [ prologue; for_loop { fc with body }; Workgroup_barrier ]
  in
  let open Result_syntax in
  let+ llc =
    match splice with
    | Splice_pipelined rotor ->
        rewrite_loop ~what:"Schedule.Stage" ~sym:rotor opt.llc ~f:(fun fc ->
            Ok (build_pipelined rotor fc))
    | Splice_anchor anchor ->
        rewrite_loop ~what:"Schedule.Stage" ~sym:anchor opt.llc ~f:(fun fc ->
            Ok (for_loop { fc with body = build ~group:true fc.body }))
    | Splice_holder sym ->
        rewrite_loop_holder ~what:"Schedule.Stage" ~sym opt.llc ~f:(fun s -> Ok (build s))
    | Splice_root -> Ok (build opt.llc)
  in
  {
    opt with
    llc;
    traced_store;
    workgroup_shared = (if shared then Set.add opt.workgroup_shared tile else opt.workgroup_shared);
    swizzled =
      (match swizzle with
      | Some kind -> Map.set opt.swizzled ~key:tile ~data:kind
      | None -> opt.swizzled);
    pipelined =
      (match splice with
      | Splice_pipelined rotor ->
          Map.set opt.pipelined ~key:tile ~data:{ pt_depth = pipeline_depth; pt_rotor = rotor }
      | Splice_root | Splice_holder _ | Splice_anchor _ -> opt.pipelined);
    zero_fringe = Set.add opt.zero_fringe tile;
  }

let apply_stage ~source ~tile_loops ~shared ~cooperative ~hoisted ~swizzle ~pad_stride
    ~pipeline_depth ~tile_prec (opt : Low_level.optimized) : (Low_level.optimized, refusal) Result.t
    =
  let open Result_syntax in
  let* plan =
    stage_plan ~source ~tile_loops ~shared ~cooperative ~hoisted ~swizzle ~pad_stride
      ~pipeline_depth ~tile_prec opt
  in
  match plan with
  | Stage_hoisted { access; round_value; outer_axes } ->
      Ok (stage_hoisted ~site:(Site "176:stage-packed-tile") opt ~access ~round_value ~outer_axes)
  | Stage_in_kernel kp -> stage_in_kernel ~site:(Site "175:stage-shared-tile") opt kp

(** {2 [Privatize]: accumulator privatization}

    Contract in schedule.mli. Tile shape: per [target] axis, the index terms over loops nested
    inside [over] form the tile part sizing that axis; those loops must be [Serial], since a
    workgroup-indexed private tile would make the store-back nest write other threads' elements.
    Terms over loops outside [over] are the per-thread element selection, kept in the init-load and
    store-back indices; no tile part at all yields a scalar accumulator (dims [|1|]). Init/store
    nests iterate fresh serial symbols with per-axis edge guards (construct-then-fold, as in
    [Stage]). A preceding covering zero initializer is removed, and the tile opens from zero, only
    when [zero_seed_candidate] proves it; other zeroings remain in place and the tile init-load
    observes their effect.

    Tile precision: [acc_prec] only where code generation's own accumulator-width decision would
    widen ([tile_prec] below, gh-ocannl-1151), storage precision otherwise. A tile minted at storage
    precision unconditionally narrowed every step of the privatized reduction where the serial and
    scope renderings did not, so a seeded [Privatize] silently changed a tuned reduction's width
    (gh-ocannl-1116). *)

let privatize_index_vectors_check = "privatize_index_vectors"
let privatize_guarded_scope_check = "privatize_guarded_scope"
let privatize_transfer_index_overflow_check = "privatize_transfer_index_overflow"

let is_privatize_index_vectors_refusal = function
  | Schedule_outcome.Illegal_schedule_key check -> String.equal check privatize_index_vectors_check
  | _ -> false

let privatize_index_vectors_refusal target =
  Stdlib.Format.asprintf
    "Schedule.Privatize: v1 requires all accesses of %a under the loop to use identical index \
     vectors"
    Tn.Debug_name.pp (Tn.debug_name target)

(* What one execution of a loop covers, relative to the loops of the program an {!apply} started
   from — the record [Privatize]'s width judgment needs of its [over] loop, since its tile narrows
   once per execution of [over]. *)
type loop_origin =
  | Covers of Indexing.symbol
      (** Every iteration of this loop of the entry program: the loop itself, the OUTER half of a
          [Split] of a loop that covers it — the outer loop runs the whole original range, with the
          inner half nested inside it; a [Split_reduce]'s block loop is one — or the loop a
          [Coalesce] merged from an outer loop that covers it, whose one execution runs every
          iteration of that outer loop. *)
  | Part
      (** Only part of the iterations of a loop of the entry program, per execution: the INNER half
          of a [Split] of a loop with a known origin (a [Split_reduce]'s in-block loop is one), or a
          segment of a [Partition] of one. *)

(* The state one {!apply_classified} carries across its ops: the program the schedule started from
   ([Privatize] judges its tile width there, gh-ocannl-1151), the wide tiles its [Privatize]s minted
   (re-checked after the ops), and the origin of each loop its [Split]s, [Split_reduce]s (the pass-1
   pair), [Coalesce]s and [Partition]s minted ([Unroll] and [Pad] mint no binder). A loop minted by
   any other op has no record. [privatized] holds every [(target, tile)] its [Privatize]s minted, at
   any width: each later op is checked against their per-thread lifetimes (gh-ocannl-1467). *)
type application = {
  entry : Low_level.t;
  entry_loops : Affine.Loop_ranges.t Lazy.t;
  static_indices : Indexing.static_symbol list;
  wide_tiles : (Tn.t * Tn.t) list ref;
  minted_origins : loop_origin Map.M(Indexing.Symbol).t ref;
}

(* [static_indices] is required here so every entry point that applies ops (notably [Privatize],
   which bounds static symbols from it) passes its static ranges explicitly (gh-ocannl-2662). *)
let start_application ~static_indices entry =
  {
    entry;
    entry_loops = lazy (Low_level.loop_ranges entry);
    static_indices;
    wide_tiles = ref [];
    minted_origins = ref (Map.empty (module Indexing.Symbol));
  }

let loop_origin app sym =
  if Affine.Loop_ranges.mem (Lazy.force app.entry_loops) sym then Some (Covers sym)
  else Map.find !(app.minted_origins) sym

(* Record the origins of the loops an op minted from the loop [axis]: [minted origin] lists each new
   loop with its origin given [axis]'s. Only a loop whose own origin is known passes one on: a loop
   minted from a loop with no record keeps none, like that loop. *)
let record_minted app ~axis minted =
  match loop_origin app axis with
  | None -> ()
  | Some origin ->
      app.minted_origins :=
        List.fold (minted origin) ~init:!(app.minted_origins) ~f:(fun m (key, data) ->
            Map.set m ~key ~data)

(* The halves of a [Split]: the outer covers what [axis] covered, the inner only part of it. A
   [Split_reduce]'s pass-1 pair is such a split — its block loop the outer half, its in-block loop
   the inner — so it records through here too. Its combine nest's loops get no record: no
   [Privatize] is admissible over one, as the only node the nest writes, the split target, is
   indexed by each of them, and the partials it reads are not written there. *)
let record_split app ~axis ~outer_index ~inner_index =
  record_minted app ~axis (fun origin -> [ (outer_index, origin); (inner_index, Part) ])

(* The loop a [Coalesce] merged: one execution runs every iteration of [outer] (and of the inner
   loop within each), so it covers whatever [outer] covered. *)
let record_coalesce app ~outer ~merged =
  record_minted app ~axis:outer (fun origin -> [ (merged, origin) ])

(* The segments of a [Partition]: each runs only part of [axis]'s range — at least two segments, as
   the breakpoints are non-empty and strictly inside it. *)
let record_partition app ~axis ~segment_indices =
  record_minted app ~axis (fun _ -> List.map segment_indices ~f:(fun s -> (s, Part)))

let rekey_scope_ids ~(base_ids : Low_level.scope_id list) ~(tile : Tn.t) (llc : Low_level.t) :
    Low_level.t =
  let open Low_level in
  match base_ids with
  | [] -> llc
  | _ ->
      let rekey (id : scope_id) =
        if List.mem base_ids id ~equal:equal_scope_id then { id with tn = tile } else id
      in
      let rec go (llc : t) : t =
        match llc with
        | Declare_local d -> Declare_local { d with id = rekey d.id }
        | Set_local (id, v) -> Set_local (rekey id, go_scalar v)
        | _ -> map_stmt_children ~stmt:go ~scalar:go_scalar llc
      and go_read (r : read) : read =
        match r with
        | Read_local_scope sc ->
            map_read_children ~stmt:go ~scalar:go_scalar ~read:go_read
              (Read_local_scope { sc with id = rekey sc.id })
        | Read_local id -> Read_local (rekey id)
        | _ -> map_read_children ~stmt:go ~scalar:go_scalar ~read:go_read r
      and go_scalar (v : scalar_t) : scalar_t =
        match v with
        | Local_scope sc ->
            map_scalar_children ~stmt:go ~scalar:go_scalar ~read:go_read
              (Local_scope { sc with id = rekey sc.id })
        | Get_local id -> Get_local (rekey id)
        | _ -> map_scalar_children ~stmt:go ~scalar:go_scalar ~read:go_read v
      in
      go llc

(* One copy of [Privatize]'s [over] loop judged: what {!privatize_rewrite} builds that copy's tile
   and transfers from. *)
type privatize_copy = {
  pc_loop : floop;
  pc_idcs : Indexing.Index_vec.t;  (** The index vector of the target's accesses. *)
  pc_decomp : ((int * Indexing.symbol) list * (int * Indexing.symbol) list * int) array;
      (** Per target axis: tile part (terms over inner loops), outer part, offset. *)
  pc_tile_axes : (int * int) array;
  pc_scalar_acc : bool;
  pc_tile_dims : int array;
  pc_extents : int Map.M(Indexing.Symbol).t;  (** The extent of each tile-part loop. *)
  pc_tgt_dims : int array;
  pc_transfer_conds : Low_level.scalar_arg list;  (** The guards the transfers carry. *)
  pc_dropped_conds : Low_level.scalar_arg list;  (** The masks left on the update alone. *)
  pc_wide : bool;
  pc_tile_prec : Ops.prec;
  pc_widened_scopes : Low_level.scope_id list;
  pc_needs_touched_flag : bool;
}

(* [Privatize]'s judgment: the program with a forwarded zero initializer removed, and one judged
   copy per [For_loop] over [over], in the order {!rewrite_loop} visits them. *)
type privatize_plan = {
  pp_program : Low_level.t;
  pp_zero_seeded : bool;  (** The tile opens from zero: its initializer was removed. *)
  pp_copies : privatize_copy list;
}

(* Every refusal of [Privatize], and nothing minted: the callback runs once per copy of [over] an
   earlier op left, so judging all of them before any is rewritten is what keeps a refusing copy
   from following a copy's mint (gh-ocannl-2663). *)
let privatize_plan ~app ~target ~over ~acc_prec (opt : Low_level.optimized) :
    (privatize_plan, refusal) Result.t =
  let entry = app.entry in
  let open Low_level in
  let open Result_syntax in
  let* acc_prec = exact_widening ~what:"Schedule.Privatize: acc_prec" target acc_prec in
  let iprec = Ops.index_prec () in
  let node_dims = Lazy.force target.Tn.dims in
  (* Every loop of the routine by index symbol, with its axis type, plus the enclosing loop ranges
     active at [over]. Guard classification below needs the axis type of symbols bound OUTSIDE
     [over] too (a lane restriction is the whole point of the rule), and transfer-bounds totality
     needs the active ranges of outer loops enclosing [over], because the [rewrite_loop] callback
     only sees the subtree. *)
  let loop_axes, outer_loop_bounds =
    let tbl = ref (Map.empty (module Indexing.Symbol)) in
    let outer_bounds = ref None in
    let merge_outer stack =
      outer_bounds :=
        match !outer_bounds with
        | None -> Some stack
        | Some prev ->
            Some (Map.merge_skewed prev stack ~combine:(fun ~key:_ a b -> Interval.join a b))
    in
    let rec go stack () llc =
      match llc with
      | For_loop { index; from_; to_; axis; body } ->
          tbl := Map.set !tbl ~key:index ~data:axis;
          if Indexing.equal_symbol index over then merge_outer stack;
          let stack' =
            Map.set stack ~key:index ~data:(Low_level.interval_of_loop_range ~from_ ~to_)
          in
          go stack' () body
      | Scan_loop { index; from_; to_; carried; body; _ } ->
          List.iter carried ~f:(fun c -> go_scalar stack () c.init);
          let stack' =
            Map.set stack ~key:index ~data:(Low_level.interval_of_loop_range ~from_ ~to_)
          in
          go stack' () body
      | _ -> fold_stmt_children ~stmt:(go stack) ~scalar:(go_scalar stack) ~init:() llc
    and go_scalar stack () (llsc : scalar_t) =
      fold_scalar_children ~stmt:(go stack) ~scalar:(go_scalar stack) ~init:() llsc
    in
    go (Map.empty (module Indexing.Symbol)) () opt.llc;
    (!tbl, Option.value !outer_bounds ~default:(Map.empty (module Indexing.Symbol)))
  in
  let static_bounds = Low_level.static_intervals app.static_indices in
  (* The serial localizer's zero-forwarding proof also licenses a private tile's opening value. The
     entire target RMW must be in [over], including EVERY repeated-cell loop; otherwise resetting
     the tile would drop contributions made by an enclosing reduction. The original initializer may
     already be an Expand_zero companion with hardware annotations. *)
  let stmts = flat_lines [ opt.llc ] in
  let meaningful =
    List.filter
      (List.mapi stmts ~f:(fun pos st -> (pos, st)))
      ~f:(function _, (Noop | Comment _) -> false | _ -> true)
  in
  let rec preceding_zero = function
    | (pos, init) :: ((_, next) :: _ as rest) -> (
        match zero_initializer_target init with
        | Some tn when Tn.equal tn target -> (
            match zero_seed_candidate ~allow_workgroup_barriers:true target next with
            | Some (write, repeated) ->
                let inside =
                  List.drop_while (Affine.Loop_chain.to_alist write.Affine.a_loops)
                    ~f:(fun (s, _) -> not (Indexing.equal_symbol s over))
                in
                if
                  (not (List.is_empty inside))
                  && List.for_all repeated ~f:(fun s ->
                      List.Assoc.mem inside s ~equal:Indexing.equal_symbol)
                then Some pos
                else preceding_zero rest
            | None -> preceding_zero rest)
        | _ -> preceding_zero rest)
    | _ -> None
  in
  let zero_pos = preceding_zero meaningful in
  let llc =
    unflat_lines
      (List.filteri stmts ~f:(fun pos _ -> not (Option.equal Int.equal zero_pos (Some pos))))
  in
  let program = llc in
  let copies = ref [] in
  let+ (_ : Low_level.t) =
    rewrite_loop ~what:"Schedule.Privatize" ~sym:over llc ~f:(fun fc ->
        let* () =
          if not (equal_axis_type fc.axis Serial) then
            refuse "Schedule.Privatize: the accumulation loop must be Serial"
          else Ok ()
        in
        (* Accesses of [target] within the loop's subtree, with their loop stacks and enclosing [If]
           guard chains relative to it. Guards matter (PR #91 review): the remap keeps a guard on
           the update itself, but a thread-identifying guard (e.g. [w == 0] lane restriction) means
           only some threads' private accumulators receive updates — the init-load and store-back
           must then run under the {e same} predicate, or stale lanes clobber the result. *)
        let accesses = ref [] in
        let write_sites = ref [] in
        let rec scan stack conds llc =
          match llc with
          | For_loop { index; from_; to_; body; axis } ->
              scan ({ index; from_; to_; body = Noop; axis } :: stack) conds body
          | If { cond = (c, _) as cond; body } ->
              let* () = scan_scalar stack conds c in
              scan stack (cond :: conds) body
          | _ ->
              let* () =
                match classify_statement llc with
                | Cooperative_write _ ->
                    refuse "Schedule.Privatize: apply Privatize before Tensorize"
                | Zero_write tn ->
                    if Tn.equal tn target then
                      refuse
                        "Schedule.Privatize: Zero_out of the target inside the accumulation loop"
                    else Ok ()
                | Scan ->
                    refuse
                      "Schedule.Privatize: a Scan_loop inside the privatized loop is unsupported"
                | Dynamic_write tn ->
                    if Tn.equal tn target then
                      refuse "Schedule.Privatize: dynamically indexed target writes are unsupported"
                    else Ok ()
                | Indexed_write (tn, _) when Tn.equal tn target -> (
                    match llc with
                    | Set { idcs; _ } ->
                        (* A hardware-typed loop the cell does not mention, between [over] and the
                           update, is a cross-thread reduction level: each thread would fold only
                           its own lanes' contributions into its private accumulator, and whether a
                           backend serializes the level instead (cc's [Workgroup_reduce]) is a
                           codegen fact this backend-independent transform cannot see (round 5). *)
                        let+ () =
                          result_list_iter stack ~f:(fun (fl : floop) ->
                              match fl.axis with
                              | (Grid | Workgroup | Workgroup_reduce)
                                when not
                                       (Indexing.Index_vec.exists idcs
                                          ~f:(Indexing.axis_index_mentions_symbol fl.index)) ->
                                  refuse
                                    ("Schedule.Privatize: the hardware-typed reduction loop "
                                   ^ Indexing.symbol_ident fl.index
                                   ^ " inside the privatized loop would split the accumulation \
                                      across threads")
                              | _ -> Ok ())
                        in
                        write_sites := (llc, stack) :: !write_sites;
                        accesses := (idcs, stack, conds) :: !accesses
                    | Set_from_vec _ ->
                        refuse "Schedule.Privatize: vector writes to the target are unsupported"
                    | _ ->
                        refuse
                          "Schedule.Privatize: unsupported target write inside the accumulation \
                           loop")
                | Indexed_write _ | Benign | Structural | Local_write | Local_decl | Guard
                | Sync_effect | Opaque_effect ->
                    Ok ()
              in
              fold_stmt_children_result ~stmt:(scan stack conds) ~scalar:(scan_scalar stack conds)
                llc
        and scan_scalar stack conds (llsc : scalar_t) =
          let* () =
            match direct_read llsc with
            | Some (tn, idcs, Read_site.Static _) when Tn.equal tn target ->
                accesses := (idcs, stack, conds) :: !accesses;
                Ok ()
            | Some (tn, _, Read_site.Gather _) when Tn.equal tn target ->
                refuse "Schedule.Privatize: dynamically indexed target accesses are unsupported"
            | Some _ | None -> Ok ()
          in
          fold_scalar_children_result ~stmt:(scan stack conds) ~scalar:(scan_scalar stack conds)
            llsc
        in
        let* () = scan [] [] fc.body in
        let* idcs0 =
          match !accesses with
          | [] ->
              refuse
                (Stdlib.Format.asprintf
                   "Schedule.Privatize: no accesses of %a under the accumulation loop"
                   Tn.Debug_name.pp (Tn.debug_name target))
          | (idcs, _, _) :: _ -> Ok idcs
        in
        let* () =
          if List.is_empty !write_sites then
            refuse
              (Stdlib.Format.asprintf "Schedule.Privatize: %a is not written (no accumulation)"
                 Tn.Debug_name.pp (Tn.debug_name target))
          else Ok ()
        in
        let* () =
          result_list_iter !accesses ~f:(fun (idcs, _, _) ->
              if not (Indexing.Index_vec.equal idcs idcs0) then
                refuse ~check:privatize_index_vectors_check (privatize_index_vectors_refusal target)
              else Ok ())
        in
        (* Per axis, the extent its component ranges over — a component flattened over a [Sub_axis]
           run (gh-ocannl-1165) addresses the run's whole extent product — for the transfers' edge
           guards and the output-mask bound below. *)
        let tgt_dims = Affine.axis_extents ~dims:node_dims idcs0 in
        (* Guard chains must agree across accesses; each condition is then classified for what it
           may do to the accumulator's lifecycle (PR #91 review; gh-ocannl-730). Three admissible
           kinds:

           - {e Invariant}: free of memory reads and of symbols bound by [over] or any loop inside
           its subtree. A thread-identifying guard (a [lane == 0] restriction) is of this kind, and
           it means only some threads update their private accumulator — so the init-load and the
           store-back must run under the {e same} predicate, or stale lanes clobber the result. - {e
           Iteration mask}: hardware-free (every symbol it mentions is bound by a [Serial] or
           [Unrolled] loop, or by no loop at all — a launch-uniform binding), mentioning at least
           one symbol bound inside. It selects which iterations of one thread's own accumulation
           fire; it cannot select threads. It stays on the update alone: a tile slot it never
           updates is init-loaded from [target] and stored back unchanged, and every slot belongs to
           the one thread that transfers it. A reduction-axis pad mask (gh-ocannl-485) is of this
           kind. - {e Output mask}: literally [target]'s own index on some axis, compared against a
           bound no larger than that axis's dimension — the shape a row/column pad mask takes once
           the block and register [Split]s have substituted their hardware symbols into it. The
           transfers already carry the per-axis edge guard [src_idcs.(a) < tgt_dims.(a)] over that
           same expression, so they transfer every slot the mask updates and no update is lost; a
           slot the mask skips round-trips through the accumulator unchanged. It too stays on the
           update alone.

           Anything else — a data-dependent guard, or one mixing a hardware symbol into a comparison
           that is not [target]'s own index — is rejected: it can restrict which threads accumulate
           while leaving the transfers to write back an accumulator that never received the
           update. *)
        let conds0 = match !accesses with (_, _, conds) :: _ -> conds | [] -> [] in
        let* () =
          result_list_iter !accesses ~f:(fun (_, _, conds) ->
              if not (List.equal equal_scalar_arg conds conds0) then
                refuse
                  (Stdlib.Format.asprintf
                     "Schedule.Privatize: accesses of %a sit under differing If guards"
                     Tn.Debug_name.pp (Tn.debug_name target))
              else Ok ())
        in
        let bound_inside =
          let rec go acc llc =
            match llc with
            | Tile_mma _ -> acc
            | _ ->
                let init =
                  match llc with
                  | For_loop { index; _ } | Scan_loop { index; _ } -> index :: acc
                  | _ -> acc
                in
                fold_stmt_children ~stmt:go ~scalar:go_scalar ~init llc
          and go_scalar acc (llsc : scalar_t) =
            fold_scalar_children ~stmt:go ~scalar:go_scalar ~init:acc llsc
          in
          go [ over ] fc.body
        in
        let sym_free s = not (List.mem bound_inside s ~equal:Indexing.equal_symbol) in
        (* The symbols a condition mentions, or [None] when it reads memory (or a [Concat] index,
           whose components this classification does not decompose). *)
        let idx_syms = function
          | Indexing.Fixed_idx _ | Indexing.Sub_axis -> Some []
          | Indexing.Iterator s -> Some [ s ]
          | Indexing.Affine { symbols; _ } -> Some (List.map symbols ~f:snd)
          | Indexing.Concat _ -> None
        in
        let union a b = match (a, b) with Some x, Some y -> Some (x @ y) | _ -> None in
        let rec cond_syms (llsc : scalar_t) =
          match llsc with
          | Constant _ | Constant_bits _ -> Some []
          | Embed_index idx -> idx_syms idx
          | Ternop (_, (a, _), (b, _), (c, _)) ->
              union (cond_syms a) (union (cond_syms b) (cond_syms c))
          | Binop (_, (a, _), (b, _)) -> union (cond_syms a) (cond_syms b)
          | Unop (_, (a, _)) -> cond_syms a
          | Round_read (r, _) -> cond_syms (scalar_of_read r)
          | Get _ | Get_local _ | Get_dynamic _ | Get_merge_buffer _ | Local_scope _ -> None
        in
        let hardware_free syms =
          List.for_all syms ~f:(fun s ->
              match Map.find loop_axes s with
              | None | Some Serial | Some Unrolled -> true
              | Some (Grid | Workgroup | Workgroup_reduce | Vectorized) -> false)
        in
        let output_mask (c : scalar_t) =
          match range_guard_view c with
          | Some (e, n) ->
              Indexing.Index_vec.existsi idcs0 ~f:(fun a idx ->
                  Indexing.equal_axis_index idx e && Float.(n <= of_int tgt_dims.(a)))
          | None -> false
        in
        (* Only the invariant conditions gate the transfers; the masks stay on the update, and
           [dropped_conds] records them so we can decide whether untouched cells need a per-cell
           touched guard on store-back when the tile widens (gh-ocannl-2546). *)
        let* transfer_conds, dropped_conds =
          result_list_partition conds0 ~f:(fun (c, _) ->
              match cond_syms c with
              | Some syms when List.for_all syms ~f:sym_free -> Ok true
              | Some syms when hardware_free syms || output_mask c -> Ok false
              | _ ->
                  refuse
                    (Stdlib.Format.asprintf
                       "Schedule.Privatize: accesses of %a sit under an If guard that is neither \
                        invariant across the accumulation nor a mask on one thread's own \
                        iterations (it reads memory, or restricts threads); cannot gate the \
                        init/store-back with it"
                       Tn.Debug_name.pp (Tn.debug_name target)))
        in
        (* Loops bound inside the subtree, by index symbol (union over access paths). *)
        let inner_loop s =
          List.find_map !accesses ~f:(fun (_, stack, _) ->
              List.find stack ~f:(fun fl -> Indexing.equal_symbol fl.index s))
        in
        (* Per axis: tile part (terms over inner loops) and outer part. The [over] symbol itself
           must not occur — the accumulator is carried across that loop. A flattened ([Sub_axis])
           axis carries no symbol of its own, so it has neither part and is no tile axis: the
           component after it holds the flattened coordinate, the transfers address the target
           through {!Indexing.rename_symbols}, which keeps the [Sub_axis], and their guards bound
           that component by the run's extent product ({!Affine.axis_extents}). *)
        let* decomp =
          result_vec_map idcs0 ~f:(fun idx ->
              match Indexing.terms_of_index idx with
              | Indexing.Concatenated -> refuse "Schedule.Privatize: Concat indices are unsupported"
              | Indexing.Flattened -> Ok ([], [], 0)
              | Indexing.Terms (terms, offset) ->
                  let* () =
                    if List.exists terms ~f:(fun (_, s) -> Indexing.equal_symbol s over) then
                      refuse
                        ("Schedule.Privatize: the target's indices mention the accumulation loop "
                       ^ Indexing.symbol_ident over ^ " — nothing to carry the accumulator across")
                    else Ok ()
                  in
                  let tile_part, outer_part =
                    List.partition_tf terms ~f:(fun (_, s) -> Option.is_some (inner_loop s))
                  in
                  let+ () =
                    result_list_iter tile_part ~f:(fun (c, s) ->
                        if c <= 0 then
                          refuse "Schedule.Privatize: nonpositive coefficient on an inner index"
                        else
                          let fl = Option.value_exn (inner_loop s) in
                          if (not (equal_axis_type fl.axis Serial)) || fl.from_ <> 0 then
                            refuse
                              ("Schedule.Privatize: inner index loop " ^ Indexing.symbol_ident s
                             ^ " must be Serial starting at 0 (a workgroup-indexed private tile \
                                would store back other threads' elements)")
                          else Ok ())
                  in
                  (tile_part, outer_part, offset))
        in
        let extent s =
          let fl = Option.value_exn (inner_loop s) in
          fl.to_ - fl.from_ + 1
        in
        let tile_axes =
          Array.filter_mapi decomp ~f:(fun a (tp, _, _) ->
              if List.is_empty tp then None
              else Some (a, List.fold tp ~init:1 ~f:(fun acc (c, s) -> acc + (c * (extent s - 1)))))
        in
        let scalar_acc = Array.is_empty tile_axes in
        let tile_dims = if scalar_acc then [| 1 |] else Array.map tile_axes ~f:snd in
        (* Which width the tile takes (gh-ocannl-1116, gh-ocannl-1151). A STORAGE-precision tile is
           rendered by code generation exactly as [target] would be — the same per-nest decision,
           the same declines — so it narrows wherever the unprivatized schedule does. The residency
           is for the case a reordering schedule breaks: a reduction the serial rendering holds
           wide, laid out so that the tile's cell varies under inner loops where no peel reaches it.
           Whether the serial rendering holds it wide is code generation's own decision
           ([Low_level.decide_accum_width]), asked of [entry] — the program the schedule was applied
           to, not the nest earlier ops of this schedule left — at every level code generation asks
           it ([Low_level.serial_accum_widths]): every accumulating write of [target] there must
           widen. Which hardware levels a backend renders serially is code generation's knowledge,
           so the question is asked vouching for none and for every one, and refused where the
           answers differ. The update as it now stands in [over]'s subtree must itself be a base the
           decision widens ([accum_base_widens]); a scope-form one names the scope to re-key below.
           Before gh-ocannl-1151 this rebuilt the peel's input from the privatized subtree (scratch
           statements classified away, mentioned loops dropped), and eight review rounds found it
           disagreeing with codegen one shape at a time. *)
        let storage = Lazy.force target.Tn.storage_prec in
        let updates = List.map !write_sites ~f:fst in
        let update_bases =
          List.map updates ~f:(fun st ->
              match peel_accum_nest ~loop_ranges:Affine.Loop_ranges.empty ~free_of:[] st with
              | Some (_, idcs, base, _, _) when accum_base_widens ~tn:target ~idcs base -> Some base
              | _ -> None)
        in
        let* wide =
          if Ops.equal_prec acc_prec storage then Ok false
          else
            match (updates, update_bases) with
            | [ update ], [ Some _ ] -> (
                (* ONE update: two sibling accumulations inside [over] narrow between each other in
                   the serial rendering, which a tile wide across [over] would erase. *)
                let judge serialized = serial_accum_widths ~serialized ~tn:target entry in
                let bound = judge (fun _ _ -> false) in
                let serialized =
                  judge (fun _ -> function
                    | Workgroup | Workgroup_reduce -> true
                    | Serial | Unrolled | Vectorized | Grid -> false)
                in
                let equal_sa a b =
                  Option.equal Indexing.equal_symbol a.sa_level b.sa_level
                  && Bool.equal a.sa_widens b.sa_widens
                in
                let* () =
                  if not (List.equal equal_sa bound serialized) then
                    refuse
                      (Stdlib.Format.asprintf
                         "Schedule.Privatize: whether the serial rendering widens %a's \
                          accumulation depends on whether the backend renders a hardware-typed \
                          level serially, which the transform cannot know"
                         Tn.Debug_name.pp (Tn.debug_name target))
                  else Ok ()
                in
                (* An untouched write still has its entry identity after a sibling Privatize removes
                   an accumulation to the same target. Otherwise use position when the counts agree:
                   schedule ops rewrite a statement's loops in place. When neither identifies the
                   entry write (e.g. materialization copied it), require every entry write to
                   widen. *)
                let unique_position writes =
                  match
                    List.filter_mapi writes ~f:(fun k st -> Option.some_if (phys_equal st update) k)
                  with
                  | [ k ] -> Some k
                  | _ -> None
                in
                let identified =
                  match unique_position (accumulating_writes ~tn:target entry) with
                  | Some _ as k -> k
                  | None -> (
                      let current = accumulating_writes ~tn:target program in
                      match unique_position current with
                      | Some _ as k when List.length current = List.length bound -> k
                      | _ -> None)
                in
                (* The tile narrows once per execution of [over], which matches the serial rendering
                   only where one execution of [over] covers exactly the level localizing the write:
                   [over] is that loop of [entry], the outer half of a [Split] of it (a
                   [Split_reduce]'s block loop), or the loop a [Coalesce] merged from it as the
                   outer of the pair. The inner half of a split (a [Split_reduce]'s in-block loop),
                   or a segment of a [Partition], narrows once per execution of that part, where the
                   serial rendering narrows once per execution of the whole loop, so its tile stays
                   at storage. A loop another op minted carries no record and is judged by the
                   decision alone. *)
                let localizes_over =
                  match loop_origin app over with
                  | Some (Covers level) ->
                      fun sa -> Option.equal Indexing.equal_symbol sa.sa_level (Some level)
                  | Some Part -> fun _ -> false
                  | None -> fun _ -> true
                in
                let widens sa = sa.sa_widens && localizes_over sa in
                match identified with
                | Some k -> Ok (widens (List.nth_exn bound k))
                | None ->
                    (* A rewritten write after sibling removal can no longer be assigned by
                       position. A conflicting entry decision cannot safely select a narrow tile. *)
                    let all_widen = List.for_all bound ~f:widens in
                    if (not all_widen) && List.exists bound ~f:widens then
                      refuse "Schedule.Privatize: the entry write's accumulator width is ambiguous"
                    else Ok ((not (List.is_empty bound)) && all_widen))
            | _ -> Ok false
        in
        let widened_scopes =
          if wide then
            List.filter_map update_bases ~f:(function
              | Some (`Scope (id, _)) -> Some id
              | _ -> None)
          else []
        in
        let tile_prec = if wide then acc_prec else storage in
        (* gh-ocannl-2546: codegen flags a guarded accumulator scope
           ([Low_level.guarded_accum_scope], gh-ocannl-2500) per cell. When a wide tile absorbs a
           pre-existing guarded [Schedule_minted] [Local_scope] (from materializing
           [Unroll]/[Partition] before [Privatize]), the scope can skip every [Set_local] inside its
           body while [scope_purity] forbids writing a per-cell touched flag inside a pure scope
           body. Refuse typed before minting any tile. A storage-precision tile ([wide = false])
           keeps plain same-precision transfers and delegates the scope's conditional write-back to
           codegen. *)
        let* () =
          if not wide then Ok ()
          else
            result_list_iter !write_sites ~f:(fun (st, _) ->
                match st with
                | Set { tn; idcs; llsc; _ }
                  when Tn.equal tn target
                       && Option.is_some (Low_level.guarded_accum_scope ~tn ~idcs llsc) ->
                    refuse ~check:privatize_guarded_scope_check
                      (Stdlib.Format.asprintf
                         "Schedule.Privatize: guarded Schedule_minted Local_scope update of %a \
                          cannot track per-cell writes inside a pure scope body; apply Privatize \
                          before materializing Unroll/Partition"
                         Tn.Debug_name.pp (Tn.debug_name target))
                | _ -> Ok ())
        in
        (* gh-ocannl-2546, gh-ocannl-2573: when [dropped_conds] is non-empty, [transfer] hoists [0
           <= src_idcs.(a) && src_idcs.(a) < tgt_dims.(a)] outside the dropped update guards.
           Require every hoisted coordinate's affine arithmetic and bound to stay representable at
           [Ops.index_prec ()] throughout the transfer's active domain
           ({!Low_level.axis_index_total}), so the bounds check itself cannot overflow on an
           iteration the original guard skipped. *)
        let* () =
          if List.is_empty dropped_conds then Ok ()
          else
            let sym_interval s =
              match inner_loop s with
              | Some fl -> Low_level.interval_of_loop_range ~from_:fl.from_ ~to_:fl.to_
              | None -> (
                  match Map.find outer_loop_bounds s with
                  | Some iv -> iv
                  | None -> (
                      match Map.find static_bounds s with Some iv -> iv | None -> Interval.top))
            in
            result_vec_iteri idcs0 ~f:(fun a idx ->
                match idx with
                | Indexing.Sub_axis -> Ok ()
                | _ ->
                    if
                      not
                        (Low_level.axis_index_total ~prec:iprec ~sym_interval idx
                        && Low_level.interval_safe_at iprec (Interval.of_int tgt_dims.(a)))
                    then
                      refuse ~check:privatize_transfer_index_overflow_check
                        (Stdlib.Format.asprintf
                           "Schedule.Privatize: target index on axis %d of %a cannot be proved \
                            overflow-free at index precision outside its dropped update guards; \
                            cannot hoist guarded transfer"
                           a Tn.Debug_name.pp (Tn.debug_name target))
                    else Ok ())
        in
        (* gh-ocannl-2546: whether every in-bounds cell transferred by [transfer] is guaranteed to
           receive at least one update inside [over]. Only needed when [wide = true]: a
           storage-width tile ([wide = false]) transfers via plain same-precision [Get] copies (no
           widening/narrowing round-trip) and must keep a single-statement body so codegen's
           [peel_accum_nest] still localizes scalar tiles with [C_syntax.guarded_accum_scope].
           Fail-closed on guard evaluation precision: only exact signed integer index precisions
           ([Int32]/[Int64]) are evaluated, and output masks match [transfer]'s edge guards only at
           [iprec]. *)
        let needs_touched_flag =
          wide
          && not
               (if Option.is_some zero_pos then true
                else if fc.to_ < fc.from_ then false
                else
                  let tile_syms =
                    Array.fold tile_axes
                      ~init:(Set.empty (module Indexing.Symbol))
                      ~f:(fun acc (a, _) ->
                        let tp, _, _ = decomp.(a) in
                        List.fold tp ~init:acc ~f:(fun acc (_, s) -> Set.add acc s))
                  in
                  let exact_output_mask (c, cprec) =
                    Ops.equal_prec cprec iprec
                    &&
                    match range_guard_view c with
                    | Some (e, n) ->
                        Array.exists tile_axes ~f:(fun (a, _) ->
                            Indexing.equal_axis_index (Indexing.Index_vec.get idcs0 a) e
                            && Float.equal n (Float.of_int tgt_dims.(a)))
                    | None -> false
                  in
                  let remaining_conds =
                    List.filter dropped_conds ~f:(fun cond -> not (exact_output_mask cond))
                  in
                  let write_site_guaranteed (_, stack) =
                    List.for_all stack ~f:(fun fl -> fl.to_ >= fl.from_)
                    && Set.for_all tile_syms ~f:(fun s ->
                        List.exists stack ~f:(fun fl -> Indexing.equal_symbol fl.index s))
                    &&
                    let red_env =
                      (over, Int64.of_int fc.from_)
                      :: List.filter_map stack ~f:(fun fl ->
                          if Set.mem tile_syms fl.index then None
                          else Some (fl.index, Int64.of_int fl.from_))
                    in
                    List.for_all remaining_conds ~f:(fun (c, cprec) ->
                        Option.equal Bool.equal
                          (Low_level.eval_index_condition ~prec:cprec ~env:red_env c)
                          (Some true))
                  in
                  List.exists !write_sites ~f:write_site_guaranteed)
        in
        let extents =
          Array.fold decomp
            ~init:(Map.empty (module Indexing.Symbol))
            ~f:(fun m (tp, _, _) ->
              List.fold tp ~init:m ~f:(fun m (_, s) -> Map.set m ~key:s ~data:(extent s)))
        in
        copies :=
          {
            pc_loop = fc;
            pc_idcs = idcs0;
            pc_decomp = decomp;
            pc_tile_axes = tile_axes;
            pc_scalar_acc = scalar_acc;
            pc_tile_dims = tile_dims;
            pc_extents = extents;
            pc_tgt_dims = tgt_dims;
            pc_transfer_conds = transfer_conds;
            pc_dropped_conds = dropped_conds;
            pc_wide = wide;
            pc_tile_prec = tile_prec;
            pc_widened_scopes = widened_scopes;
            pc_needs_touched_flag = needs_touched_flag;
          }
          :: !copies;
        Ok (for_loop fc))
  in
  { pp_program = program; pp_zero_seeded = Option.is_some zero_pos; pp_copies = List.rev !copies }

(* [Privatize]'s rewrite: per copy of [over], in the plan's order, mint the tile (and its touched
   flags) and wrap the copy in its init-load and store-back. Refuses nothing: {!privatize_plan}
   judged every copy. *)
let privatize_rewrite ~app ~target ~over ~(acc_site : Tn.provenance) ~(touched_site : Tn.provenance)
    (opt : Low_level.optimized) (plan : privatize_plan) : (Low_level.optimized, refusal) Result.t =
  let open Low_level in
  let open Result_syntax in
  let iprec = Ops.index_prec () in
  let pending = ref plan.pp_copies in
  let privatized_tiles = ref opt.Low_level.privatized_tiles in
  let traced_store = ref opt.Low_level.traced_store in
  let+ llc =
    rewrite_loop ~what:"Schedule.Privatize" ~sym:over plan.pp_program ~f:(fun fc ->
        let pc =
          match !pending with
          | pc :: rest when phys_equal pc.pc_loop.body fc.body ->
              pending := rest;
              pc
          | _ ->
              (* invariant: the plan walked this program with this walk, judging the copies in
                 visiting order. *)
              invalid_arg "Schedule.privatize_rewrite: the copies differ from the planned ones"
        in
        let {
          pc_idcs = idcs0;
          pc_decomp = decomp;
          pc_tile_axes = tile_axes;
          pc_scalar_acc = scalar_acc;
          pc_tile_dims = tile_dims;
          pc_extents = extents;
          pc_tgt_dims = tgt_dims;
          pc_transfer_conds = transfer_conds;
          pc_dropped_conds = dropped_conds;
          pc_wide = wide;
          pc_tile_prec = tile_prec;
          pc_widened_scopes = widened_scopes;
          pc_needs_touched_flag = needs_touched_flag;
          pc_loop = _;
        } =
          pc
        in
        let extent s = Map.find_exn extents s in
        let tile =
          new_tile
            (if wide then Tn.Default tile_prec else Tn.Specified tile_prec)
            ~label:"acc" ~owner:target tile_dims
        in
        traced_store := place_local_tile opt !traced_store tile acc_site;
        if wide then app.wide_tiles := (target, tile) :: !(app.wide_tiles);
        privatized_tiles := (target, tile) :: !privatized_tiles;
        let touched =
          if not needs_touched_flag then None
          else
            let flag =
              new_tile (Tn.Specified Ops.byte) ~label:"acc_touched" ~owner:target tile_dims
            in
            traced_store := place_local_tile opt !traced_store flag touched_site;
            Some flag
        in
        let tile_read_idcs =
          if scalar_acc then Indexing.Index_vec.singleton (Indexing.Fixed_idx 0)
          else
            Indexing.Index_vec.of_array_map tile_axes ~f:(fun (a, _) ->
                let tp, _, _ = decomp.(a) in
                normalize_affine ~terms:tp ~offset:0)
        in
        (* Init-load and store-back nests over fresh serial symbols (two independent sets). *)
        let transfer ~into_tile =
          let fresh_syms =
            Array.fold_right tile_axes
              ~init:(Map.empty (module Indexing.Symbol))
              ~f:(fun (a, _) m ->
                let tp, _, _ = decomp.(a) in
                List.fold tp ~init:m ~f:(fun m (_, s) ->
                    if Map.mem m s then m else Map.set m ~key:s ~data:(Indexing.get_symbol ())))
          in
          let load_sym s = Option.value (Map.find fresh_syms s) ~default:s in
          let subst_terms terms = List.map terms ~f:(fun (c, s) -> (c, load_sym s)) in
          (* [load_sym] renames only inner loops, which occur in tile parts alone. *)
          let src_idcs = Indexing.Index_vec.map idcs0 ~f:(Indexing.rename_symbols ~f:load_sym) in
          let t_idcs =
            if scalar_acc then Indexing.Index_vec.singleton (Indexing.Fixed_idx 0)
            else
              Indexing.Index_vec.of_array_map tile_axes ~f:(fun (a, _) ->
                  let tp, _, _ = decomp.(a) in
                  normalize_affine ~terms:(subst_terms tp) ~offset:0)
          in
          let stmt =
            if into_tile then
              let init_tile =
                Set
                  {
                    tn = tile;
                    idcs = t_idcs;
                    llsc = (if plan.pp_zero_seeded then Constant 0. else Get (target, src_idcs));
                    debug = "";
                  }
              in
              match touched with
              | None -> init_tile
              | Some flag ->
                  Seq (init_tile, Set { tn = flag; idcs = t_idcs; llsc = Constant 0.; debug = "" })
            else
              let store =
                Set { tn = target; idcs = src_idcs; llsc = Get (tile, t_idcs); debug = "" }
              in
              match touched with
              | None -> store
              | Some flag -> If { cond = (Get (flag, t_idcs), Ops.byte); body = store }
          in
          (* Per-axis bounds guards (construct-then-fold; [simplify_llc] folds statically in-bounds
             ones away). Tile axes always carry the upper bound [< tgt_dims.(a)] for non-dividing
             tiles. Whenever [dropped_conds] is non-empty, a dropped inner guard may have been what
             kept a shifted or non-tile coordinate in bounds (e.g. [if d < i then out[i - 1] +=
             ...], gh-ocannl-2546), so guard every non-flattened axis with [0 <= src_idcs.(a) <
             tgt_dims.(a)] on both init-load and store-back — keeping loads valid for
             [Low_level.validate_guarded_reads] and keeping store-back's outer bounds identical to
             init-load's so [acc_touched] is never read uninitialized. *)
          let stmt =
            if List.is_empty dropped_conds then
              Array.fold tile_axes ~init:stmt ~f:(fun stmt (a, _) ->
                  let cond = range_guard ~iprec (Indexing.Index_vec.get src_idcs a) tgt_dims.(a) in
                  If { cond = (cond, iprec); body = stmt })
            else
              Indexing.Index_vec.foldi src_idcs ~init:stmt ~f:(fun a stmt idx ->
                  match idx with
                  | Indexing.Sub_axis -> stmt
                  | _ ->
                      let upper = range_guard ~iprec idx tgt_dims.(a) in
                      let lower =
                        Binop (Ops.Cmple, (Constant 0., iprec), (Embed_index idx, iprec))
                      in
                      If { cond = (lower, iprec); body = If { cond = (upper, iprec); body = stmt } })
          in
          let nest =
            Map.fold fresh_syms ~init:stmt ~f:(fun ~key:s ~data:s' body ->
                For_loop { index = s'; from_ = 0; to_ = extent s - 1; body; axis = Serial })
          in
          (* Carry the invariant part of the accesses' guard chain onto the transfers: only the
             lanes that update their private accumulator may load and store it back (PR #91 review).
             The iteration and output masks are deliberately absent — see the classification
             above. *)
          List.fold transfer_conds ~init:nest ~f:(fun body cond -> If { cond; body })
        in
        let remapped =
          remap_reads ~writes:true ~source:target ~from_idcs:idcs0 ~tile ~tile_idcs:tile_read_idcs
            fc.body
        in
        (* A scope-form base keeps [target]'s scope id after the remap, and code generation types a
           scope local — and narrows its opening init — by its id's node: re-key the accumulating
           scope to the widened tile, or every iteration of [over] would re-narrow the tile's value
           through [target]'s storage on entry (the round-4 two-axis leg on CUDA read that). Only
           THE scope the peel accepted as the base: another scope keyed to [target] inside the
           contribution is not the accumulator and keeps its typing (round 5). *)
        let remapped = rekey_scope_ids ~base_ids:widened_scopes ~tile remapped in
        let remapped =
          match touched with
          | None -> remapped
          | Some flag ->
              let rec mark (llc : t) : t =
                match llc with
                | Set { tn; idcs; _ } as st when Tn.equal tn tile ->
                    Seq (st, Set { tn = flag; idcs; llsc = Constant 1.; debug = "" })
                | Scan_loop _ | Tile_mma _ -> llc
                (* Statement positions only: a tile store inside a scope body is not marked. *)
                | _ -> map_stmt_bodies ~stmt:mark llc
              in
              mark remapped
        in
        Ok
          (unflat_lines
             [
               transfer ~into_tile:true;
               for_loop { fc with body = remapped };
               transfer ~into_tile:false;
             ]))
  in
  { opt with llc; traced_store = !traced_store; privatized_tiles = !privatized_tiles }

let apply_privatize ~app ~target ~over ~acc_prec (opt : Low_level.optimized) :
    (Low_level.optimized, refusal) Result.t =
  let open Result_syntax in
  let* plan = privatize_plan ~app ~target ~over ~acc_prec opt in
  privatize_rewrite ~app ~target ~over ~acc_site:(Site "185:privatize-acc-tile")
    ~touched_site:(Site "2546:privatize-acc-touched") opt plan

(** {2 [Split_reduce]: deterministic two-pass split reduction (gh-ocannl-484)}

    Contract in schedule.mli. The static form's pinning discipline is what lets each block
    initialize its partial cell inside the block loop: distinct enclosing iterations write distinct
    partial cells, so no partial is re-initialized mid-accumulation, and the combine nest
    re-iterates exactly the written cells through per-component fresh symbols. *)

(** Returned by {!split_reduce_plan}'s static-form pinning discipline when the accumulation cell
    mentions symbols bound {e inside} the reduction loop — the one rejection cause a loop
    interchange can remove (gh-ocannl-537). Carries the offending symbols so seeding can build the
    enabling [Swap] chain from the recognizer's own verdict rather than from its message;
    {!apply_opt_op_unchecked} converts [Split_reduce_inner_cell] to the typed {!refuse} every other
    refusal returns. *)
type split_reduce_error =
  | Split_reduce_inner_cell of Indexing.symbol list
  | Split_reduce_refusal of refusal

let sr_refuse r = Result.map_error r ~f:(fun e -> Split_reduce_refusal e)

(* The accesses of [target] under a [Split_reduce] loop, latest first: the static writes as [(idcs,
   value)], the dynamic ones as [(idcs, dyn_axis, dyn_value, value)], then the static and dynamic
   reads. *)
type split_reduce_accesses = {
  sr_writes : (Indexing.Index_vec.t * Low_level.scalar_t) list;
  sr_dyn_writes : (Indexing.Index_vec.t * int * Low_level.scalar_t * Low_level.scalar_t) list;
  sr_reads : Indexing.Index_vec.t list;
  sr_dyn_reads : (Indexing.Index_vec.t * int) list;
}

(* Refuses a statement under the reduction loop that the op cannot carry. *)
let split_reduce_accesses ~target (body : Low_level.t) : (split_reduce_accesses, refusal) Result.t =
  let open Low_level in
  let open Result_syntax in
  let writes = ref [] and dyn_writes = ref [] in
  let reads = ref [] and dyn_reads = ref [] in
  let rec scan llc =
    let* () =
      match classify_statement llc with
      | Opaque_effect ->
          refuse "Schedule.Split_reduce: opaque Staged_compilation under the reduction loop"
      | Cooperative_write _ -> refuse "Schedule.Split_reduce: apply Split_reduce before Tensorize"
      | Zero_write tn ->
          if Tn.equal tn target then
            refuse "Schedule.Split_reduce: Zero_out of the target inside the reduction loop"
          else Ok ()
      | Scan -> refuse "Schedule.Split_reduce: a Scan_loop under the reduction loop is unsupported"
      | Indexed_write (tn, _) when Tn.equal tn target -> (
          match llc with
          | Set { idcs; llsc; _ } ->
              writes := (idcs, llsc) :: !writes;
              Ok ()
          | Set_from_vec _ ->
              refuse "Schedule.Split_reduce: vector writes to the target are unsupported"
          | _ ->
              refuse
                "Schedule.Split_reduce: unsupported write to the target inside the reduction loop")
      | Dynamic_write tn when Tn.equal tn target -> (
          match llc with
          | Set_dynamic { idcs; dyn_axis; dyn_value = v, _; llsc; _ } ->
              dyn_writes := (idcs, dyn_axis, v, llsc) :: !dyn_writes;
              Ok ()
          | _ ->
              refuse
                "Schedule.Split_reduce: unsupported dynamic write to the target inside the \
                 reduction loop")
      | Indexed_write _ | Dynamic_write _ | Benign | Structural | Local_write | Local_decl | Guard
      | Sync_effect ->
          Ok ()
    in
    fold_stmt_children_result ~stmt:scan ~scalar:scan_scalar llc
  and scan_scalar (llsc : scalar_t) =
    (match direct_read llsc with
    | Some (tn, idcs, Read_site.Static _) when Tn.equal tn target -> reads := idcs :: !reads
    | Some (tn, idcs, Read_site.Gather { dyn_axis; _ }) when Tn.equal tn target ->
        dyn_reads := (idcs, dyn_axis) :: !dyn_reads
    | Some _ | None -> ());
    fold_scalar_children_result ~stmt:scan ~scalar:scan_scalar llsc
  in
  let+ () = scan body in
  { sr_writes = !writes; sr_dyn_writes = !dyn_writes; sr_reads = !reads; sr_dyn_reads = !dyn_reads }

(* What {!split_reduce_plan} settles for {!split_reduce_rewrite} (gh-ocannl-2852): the form (static
   accumulation or gh-466 scatter), the operator and neutral identity, the target precision and
   dims, the combine nest's loops and indices, and the single statement and reduction body to
   rewrite. Refuses in the plan and mints nothing; rewrites and mints in {!split_reduce_rewrite}
   with no refusal. *)
type split_reduce_kind =
  | Split_reduce_static of {
      sr_op : Ops.binop;
      sr_identity : Low_level.scalar_t;
      sr_idcs : Indexing.Index_vec.t;
      sr_combine_loops : (Indexing.symbol * int * int) list;
      sr_combine_idcs : Indexing.Index_vec.t;
    }
  | Split_reduce_scatter of {
      sr_combine_loops : (Indexing.symbol * int * int) list;
      sr_combine_idcs : Indexing.Index_vec.t;
    }

type split_reduce_plan = {
  srp_stmts : Low_level.t list;
  srp_stmt_idx : int;
  srp_stmt : Low_level.t;
  srp_body : Low_level.t;
  srp_n : int;
  srp_prec : Ops.prec;
  srp_tgt_dims : int array;
  srp_kind : split_reduce_kind;
}

(* Plan the static form: [target[idcs] := target[idcs] ⊕ e]. Mints nothing. *)
let split_reduce_static_plan ~target ~prec ~axis ~combine_indices ~enclosing ~guarded_path ~accesses
    ~idcs ~llsc : (split_reduce_kind, split_reduce_error) Result.t =
  let open Low_level in
  let open Result_syntax in
  let fail msg = sr_refuse (refuse msg) in
  let* () =
    if not (List.is_empty accesses.sr_dyn_reads) then
      fail
        (Stdlib.Format.asprintf "Schedule.Split_reduce: mixed static write and dynamic reads of %a"
           Tn.Debug_name.pp (Tn.debug_name target))
    else if guarded_path then
      fail
        "Schedule.Split_reduce: the reduction loop sits under an If guard (v1 supports unguarded \
         static accumulations)"
    else Ok ()
  in
  let acc_is = function
    | Get (g, gi) -> Tn.equal g target && Indexing.Index_vec.equal gi idcs
    | _ -> false
  in
  let* op =
    match llsc with
    | Binop (op, (t, _), _) when acc_is t -> Ok op
    | Binop (op, _, (t, _)) when acc_is t -> Ok op
    | Ternop (Ops.FMA, _, _, (t, _)) when acc_is t -> Ok Ops.Add
    | _ ->
        fail
          (Stdlib.Format.asprintf
             "Schedule.Split_reduce: the write of %a is not a read-modify-write accumulation"
             Tn.Debug_name.pp (Tn.debug_name target))
  in
  let* identity =
    match op with
    | Ops.Add | Ops.Max | Ops.Min | Ops.Mul -> Ok (Low_level.neutral_scalar prec op)
    | _ ->
        fail
          ("Schedule.Split_reduce: unsupported accumulation operator "
          ^ Sexp.to_string (Ops.sexp_of_binop op))
  in
  let* () =
    match accesses.sr_reads with
    | [ ridcs ] when Indexing.Index_vec.equal ridcs idcs -> Ok ()
    | _ ->
        fail
          (Stdlib.Format.asprintf
             "Schedule.Split_reduce: v1 requires the only read of %a under the reduction loop to \
              be the accumulation's own running total"
             Tn.Debug_name.pp (Tn.debug_name target))
  in
  (* Injectivity discipline: every enclosing loop pins exactly one component of the accumulation
     cell, each component mentions at most one symbol, and only enclosing symbols occur — distinct
     enclosing iterations then hit distinct partial cells (the per-block init runs once per cell)
     and the combine nest re-iterates exactly the written cells. *)
  let enclosing_syms = List.map enclosing ~f:(fun fl -> fl.index) in
  (* A flattened ([Sub_axis]) component mentions no symbol, so no enclosing loop pins it: the
     component after it holds the flattened coordinate and is pinned like any other, and the combine
     nest's cell keeps the [Sub_axis] through {!Indexing.rename_symbols}, re-iterating that
     coordinate over its own loop's range. *)
  let* comp_terms =
    result_vec_map idcs ~f:(fun idx ->
        match Indexing.terms_of_index idx with
        | Indexing.Concatenated -> fail "Schedule.Split_reduce: Concat indices are unsupported"
        | Indexing.Flattened -> Ok ([], 0)
        | Indexing.Terms (terms, off) -> Ok (terms, off))
  in
  let all_syms = Array.to_list comp_terms |> List.concat_map ~f:(fun (t, _) -> List.map t ~f:snd) in
  let* () =
    if List.exists all_syms ~f:(Indexing.equal_symbol axis) then
      fail
        ("Schedule.Split_reduce: the accumulation cell mentions the reduction loop "
       ^ Indexing.symbol_ident axis ^ " — not a reduction over it")
    else Ok ()
  in
  (* The cause gh-ocannl-537 composes around: symbols bound INSIDE the reduction loop (OCANNL lowers
     conv gradients with the accumulated channel loop innermost). Returned structurally with the
     whole offending set, so seeding can ask for it by {!split_reduce_hoist} instead of parsing the
     message; [apply_opt_op_unchecked] converts it to the typed refusal every other caller
     expects. *)
  let* () =
    match
      List.dedup_and_sort ~compare:Indexing.compare_symbol
        (List.filter all_syms ~f:(fun s ->
             not (List.mem enclosing_syms s ~equal:Indexing.equal_symbol)))
    with
    | [] -> Ok ()
    | inner -> Error (Split_reduce_inner_cell inner)
  in
  let* () =
    result_list_iter enclosing_syms ~f:(fun s ->
        match List.count all_syms ~f:(Indexing.equal_symbol s) with
        | 1 -> Ok ()
        | 0 ->
            fail
              ("Schedule.Split_reduce: enclosing loop " ^ Indexing.symbol_ident s
             ^ " does not index the accumulation cell — Swap it inside "
             ^ Indexing.symbol_ident axis ^ " (or split-reduce it) first")
        | _ ->
            fail
              ("Schedule.Split_reduce: enclosing loop " ^ Indexing.symbol_ident s
             ^ " indexes the accumulation cell more than once"))
  in
  let+ () =
    result_array_iter comp_terms ~f:(fun (terms, _) ->
        if List.length terms > 1 then
          fail
            "Schedule.Split_reduce: v1 requires each component of the accumulation cell to mention \
             at most one symbol"
        else Ok ())
  in
  let range_of s = List.find_exn enclosing ~f:(fun fl -> Indexing.equal_symbol fl.index s) in
  (* Each cell symbol with the combine index of the one component it pins, in component order (the
     combine nest's loop order). *)
  let to_combine =
    Array.to_list comp_terms
    |> List.concat_mapi ~f:(fun a (terms, _) ->
        List.map terms ~f:(fun (_, s) -> (s, List.nth_exn combine_indices a)))
  in
  let c_idcs =
    Indexing.Index_vec.map idcs
      ~f:(Indexing.rename_symbols ~f:(List.Assoc.find_exn to_combine ~equal:Indexing.equal_symbol))
  in
  let loops =
    List.map to_combine ~f:(fun (s, ci) ->
        let fl = range_of s in
        (ci, fl.from_, fl.to_))
  in
  Split_reduce_static
    {
      sr_op = op;
      sr_identity = identity;
      sr_idcs = idcs;
      sr_combine_loops = loops;
      sr_combine_idcs = c_idcs;
    }

(* Plan the dynamic (scatter) form, gh-466: [target[.., e, ..] += g] with [e] data-dependent
   (possibly under guards — a guarded pad iteration merely leaves its partials at 0). Mints
   nothing. *)
let split_reduce_scatter_plan ~target ~tgt_dims ~combine_indices ~accesses ~idcs ~dyn_axis
    ~dv_scalar ~llsc : (split_reduce_kind, refusal) Result.t =
  let open Low_level in
  let open Result_syntax in
  let* () =
    if not (List.is_empty accesses.sr_reads) then
      refuse
        (Stdlib.Format.asprintf "Schedule.Split_reduce: mixed dynamic write and static reads of %a"
           Tn.Debug_name.pp (Tn.debug_name target))
    else Ok ()
  in
  let acc_is = function
    | Get_dynamic { tn = g; idcs = gi; dyn_axis = ga; dyn_value = gv, _ } ->
        Tn.equal g target && ga = dyn_axis && Indexing.Index_vec.equal gi idcs
        && equal_scalar_t gv dv_scalar
    | _ -> false
  in
  let* () =
    match llsc with
    | Binop (Ops.Add, (t, _), _) when acc_is t -> Ok ()
    | Binop (Ops.Add, _, (t, _)) when acc_is t -> Ok ()
    | _ ->
        refuse
          (Stdlib.Format.asprintf
             "Schedule.Split_reduce: the dynamic write of %a is not an add-accumulation of its own \
              row (the gh-466 scatter form)"
             Tn.Debug_name.pp (Tn.debug_name target))
  in
  let+ () =
    match accesses.sr_dyn_reads with
    | [ (ridcs, ra) ] when ra = dyn_axis && Indexing.Index_vec.equal ridcs idcs -> Ok ()
    | _ ->
        refuse
          (Stdlib.Format.asprintf
             "Schedule.Split_reduce: v1 requires the only read of %a under the reduction loop to \
              be the scatter's own row"
             Tn.Debug_name.pp (Tn.debug_name target))
  in
  let c_idcs = Indexing.Index_vec.of_list_map combine_indices ~f:(fun s -> Indexing.Iterator s) in
  let loops = List.mapi combine_indices ~f:(fun a s -> (s, 0, tgt_dims.(a) - 1)) in
  Split_reduce_scatter { sr_combine_loops = loops; sr_combine_idcs = c_idcs }

(* Every refusal of [Split_reduce], and nothing minted (gh-ocannl-2852). *)
let split_reduce_plan ~axis ~target ~num_blocks ~combine_indices (opt : Low_level.optimized) :
    (split_reduce_plan, split_reduce_error) Result.t =
  let open Low_level in
  let open Result_syntax in
  let fail msg = sr_refuse (refuse msg) in
  let* () =
    if num_blocks < 2 then fail "Schedule.Split_reduce: num_blocks must be at least 2" else Ok ()
  in
  let tgt_dims = Lazy.force target.Tn.dims in
  let rank = Array.length tgt_dims in
  let* () =
    if List.length combine_indices <> rank then
      fail
        (Printf.sprintf
           "Schedule.Split_reduce: %d combine indices for a rank-%d target (mint the op with \
            Schedule.split_reduce)"
           (List.length combine_indices) rank)
    else Ok ()
  in
  let prec = Lazy.force target.Tn.storage_prec in
  (* Locate the first top-level statement holding a statement-level axis loop; the combine statement
     goes right after it (and the scatter form's scratch zeroing right before it). *)
  let stmts = flat_lines [ opt.llc ] in
  let* stmt_idx, stmt =
    (* [~in_scopes:false]: the combine (and the scatter form's zeroing) are inserted at statement
       level around [stmt], which only sequences correctly if the reduction itself runs there — a
       reduction nested in a [Local_scope] is consumed within its own statement, before the combine
       would run. So this op genuinely wants the statement-level walk, and its enclosing path below
       assumes it. *)
    match List.findi stmts ~f:(fun _ s -> Option.is_some (find_loop ~in_scopes:false axis s)) with
    | Some pair -> Ok pair
    | None ->
        fail
          ("Schedule.Split_reduce: no statement-level For_loop with index "
         ^ Indexing.symbol_ident axis ^ " in this routine")
  in
  (* gh-ocannl-2851: [rewrite_loop] visits every reachable copy of [axis] in [stmt], including
     copies nested in [Local_scope] bodies ([find_loops]'s default [~in_scopes:true]). Refuse
     multiple copies before anything is minted: splitting more than one copy inside one statement
     would require cross-copy combine ordering and per-copy enclosing paths, whereas splitting
     before materializing [Unroll] or [Partition] handles the loop once. *)
  let* (fc : floop) =
    match find_loops axis stmt with
    | [ For_loop { index; from_; to_; body; axis = loop_axis } ] ->
        Ok { index; from_; to_; body; axis = loop_axis }
    | _ :: _ :: _ as copies ->
        fail
          (Printf.sprintf
             "Schedule.Split_reduce: statement holds %d copies of reduction loop %s — apply \
              Split_reduce before materializing Unroll or Partition"
             (List.length copies) (Indexing.symbol_ident axis))
    | [] | [ _ ] -> assert false
  in
  (* [target] accesses confined to the axis subtree: the rest of the statement (checked here on the
     statement with the subtree excised) must not touch it. *)
  let* excised =
    sr_refuse (rewrite_loop ~what:"Schedule.Split_reduce" ~sym:axis stmt ~f:(fun _ -> Ok Noop))
  in
  let* () =
    if code_mentions_tn ~merge_buffer:false target excised then
      fail
        (Stdlib.Format.asprintf
           "Schedule.Split_reduce: %a is accessed in the same statement outside the reduction loop \
            — its combined value only exists after the combine statement"
           Tn.Debug_name.pp (Tn.debug_name target))
    else Ok ()
  in
  (* Loops and If guards enclosing the axis loop within the statement. *)
  let rec enclosing_path path guarded llc =
    match llc with
    | For_loop { index; _ } when Indexing.equal_symbol index axis -> Some (List.rev path, guarded)
    | For_loop { index; from_; to_; body; axis = ty } ->
        enclosing_path ({ index; from_; to_; body = Noop; axis = ty } :: path) guarded body
    | Seq (a, b) -> (
        match enclosing_path path guarded a with
        | Some _ as r -> r
        | None -> enclosing_path path guarded b)
    (* The reach of [find_loop ~in_scopes:false], which found the axis loop on this statement's
       spine: a condition's scope is no part of it (that lookup's refusal is pinned in
       schedule_condition_walkers). *)
    | If { body; _ } -> enclosing_path path true body
    | _ -> None
  in
  let enclosing, guarded_path =
    match enclosing_path [] false stmt with Some r -> r | None -> assert false
  in
  let* () =
    if not (equal_axis_type fc.axis Serial) then
      fail "Schedule.Split_reduce: the reduction loop must be Serial"
    else if fc.from_ <> 0 then
      fail
        ("Schedule.Split_reduce: loop " ^ Indexing.symbol_ident axis
       ^ " must start at 0 (lowering guarantees this)")
    else Ok ()
  in
  let n = fc.to_ + 1 in
  (* Scan the subtree for the accumulation of [target]. *)
  let* accesses = sr_refuse (split_reduce_accesses ~target fc.body) in
  let+ kind =
    match (accesses.sr_writes, accesses.sr_dyn_writes) with
    | [], [] ->
        fail
          (Stdlib.Format.asprintf
             "Schedule.Split_reduce: %a is not written under the reduction loop" Tn.Debug_name.pp
             (Tn.debug_name target))
    | [ (idcs, llsc) ], [] ->
        split_reduce_static_plan ~target ~prec ~axis ~combine_indices ~enclosing ~guarded_path
          ~accesses ~idcs ~llsc
    | [], [ (idcs, dyn_axis, dv_scalar, llsc) ] ->
        sr_refuse
          (split_reduce_scatter_plan ~target ~tgt_dims ~combine_indices ~accesses ~idcs ~dyn_axis
             ~dv_scalar ~llsc)
    | _ ->
        fail
          (Stdlib.Format.asprintf
             "Schedule.Split_reduce: multiple writes of %a under the reduction loop (v1 supports a \
              single accumulation)"
             Tn.Debug_name.pp (Tn.debug_name target))
  in
  {
    srp_stmts = stmts;
    srp_stmt_idx = stmt_idx;
    srp_stmt = stmt;
    srp_body = fc.body;
    srp_n = n;
    srp_prec = prec;
    srp_tgt_dims = tgt_dims;
    srp_kind = kind;
  }

(* [Split_reduce]'s rewrite: mint the partials tile, remap the reduction body onto it and emit the
   combine nest (and scatter zeroing). Refuses nothing: {!split_reduce_plan} judged the op. *)
let split_reduce_rewrite ~axis ~target ~num_blocks ~block_index ~inner_index
    ~(partials_site : Tn.provenance) (opt : Low_level.optimized) (plan : split_reduce_plan) :
    (Low_level.optimized, refusal) Result.t =
  let open Low_level in
  let prec = plan.srp_prec in
  let iprec = Ops.index_prec () in
  let partials =
    new_tile (Tn.Specified prec) ~label:"partials" ~owner:target
      (Array.append [| num_blocks |] plan.srp_tgt_dims)
  in
  Tn.Placements.update opt.Low_level.optimize_ctx.placements partials Tn.On_device partials_site;
  let block_it = Indexing.Iterator block_index in
  let n = plan.srp_n in
  let chunk = (n + num_blocks - 1) / num_blocks in
  let subst body =
    map_code
      ~fidx:
        (subst_axis_index ~sym:axis
           ~by:{ terms = [ (chunk, block_index); (1, inner_index) ]; offset = 0 })
      body
  in
  (* Remainder guard, construct-then-fold exactly as for [Split]. *)
  let guard body =
    if chunk * num_blocks = n then body
    else
      let cond =
        range_guard ~iprec
          (Indexing.affine ~symbols:[ (chunk, block_index); (1, inner_index) ] ~offset:0)
          n
      in
      If { cond = (cond, iprec); body }
  in
  let pass1 ~init body =
    let inner = For_loop { index = inner_index; from_ = 0; to_ = chunk - 1; body; axis = Serial } in
    For_loop
      {
        index = block_index;
        from_ = 0;
        to_ = num_blocks - 1;
        body = (match init with Some i -> Seq (i, inner) | None -> inner);
        axis = Serial;
      }
  in
  (* The fixed-order balanced combine tree: a pure function of the schedule ([num_blocks]), so a
     given schedule always computes bitwise-identical results, however the passes are annotated. *)
  let build_combine ~op ~c_idcs ~loops =
    let rec tree lo hi =
      if hi - lo = 1 then
        Get
          ( partials,
            Indexing.Index_vec.append (Indexing.Index_vec.singleton (Indexing.Fixed_idx lo)) c_idcs
          )
      else
        let mid = lo + ((hi - lo) / 2) in
        Binop (op, (tree lo mid, prec), (tree mid hi, prec))
    in
    let set =
      Set
        {
          tn = target;
          idcs = c_idcs;
          llsc = Binop (op, (Get (target, c_idcs), prec), (tree 0 num_blocks, prec));
          debug = "";
        }
    in
    List.fold_right loops ~init:set ~f:(fun (s, lo, hi) body ->
        For_loop { index = s; from_ = lo; to_ = hi; body; axis = Serial })
  in
  let sr_init, sr_body, sr_combine, sr_zero, traced_store =
    match plan.srp_kind with
    | Split_reduce_static { sr_op; sr_identity; sr_idcs; sr_combine_loops; sr_combine_idcs } ->
        let traced_store =
          Map.add_exn opt.traced_store ~key:partials ~data:(default_traced_array partials)
        in
        let p_idcs = Indexing.Index_vec.append (Indexing.Index_vec.singleton block_it) sr_idcs in
        let body =
          remap_reads ~writes:true ~source:target ~from_idcs:sr_idcs ~tile:partials
            ~tile_idcs:p_idcs (subst plan.srp_body)
        in
        let init = Set { tn = partials; idcs = p_idcs; llsc = sr_identity; debug = "" } in
        ( Some init,
          body,
          build_combine ~op:sr_op ~c_idcs:sr_combine_idcs ~loops:sr_combine_loops,
          None,
          traced_store )
    | Split_reduce_scatter { sr_combine_loops; sr_combine_idcs } ->
        let traced_store =
          Map.add_exn opt.traced_store ~key:partials
            ~data:{ (default_traced_array partials) with zeroed_out = true }
        in
        (* A dynamic access of [target] moves to its block's row of [partials]. *)
        let to_partials idcs dyn_axis =
          ( partials,
            Indexing.Index_vec.append (Indexing.Index_vec.singleton block_it) idcs,
            dyn_axis + 1 )
        in
        let rec redirect llc =
          match llc with
          | Tile_mma _ -> llc
          | Set_dynamic ({ tn; idcs; dyn_axis; _ } as sd) when Tn.equal tn target ->
              let tn, idcs, dyn_axis = to_partials idcs dyn_axis in
              map_stmt_children ~stmt:redirect ~scalar:redirect_scalar
                (Set_dynamic { sd with tn; idcs; dyn_axis })
          | _ -> map_stmt_children ~stmt:redirect ~scalar:redirect_scalar llc
        and redirect_read (r : read) : read =
          match r with
          | Read_get_dynamic ({ tn; idcs; dyn_axis; _ } as gd) when Tn.equal tn target ->
              let tn, idcs, dyn_axis = to_partials idcs dyn_axis in
              map_read_children ~stmt:redirect ~scalar:redirect_scalar ~read:redirect_read
                (Read_get_dynamic { gd with tn; idcs; dyn_axis })
          | _ -> map_read_children ~stmt:redirect ~scalar:redirect_scalar ~read:redirect_read r
        and redirect_scalar (llsc : scalar_t) : scalar_t =
          match llsc with
          | Get_dynamic ({ tn; idcs; dyn_axis; _ } as gd) when Tn.equal tn target ->
              let tn, idcs, dyn_axis = to_partials idcs dyn_axis in
              map_scalar_children ~stmt:redirect ~scalar:redirect_scalar ~read:redirect_read
                (Get_dynamic { gd with tn; idcs; dyn_axis })
          | _ -> map_scalar_children ~stmt:redirect ~scalar:redirect_scalar ~read:redirect_read llsc
        in
        let body = redirect (subst plan.srp_body) in
        ( None,
          body,
          build_combine ~op:Ops.Add ~c_idcs:sr_combine_idcs ~loops:sr_combine_loops,
          Some (Zero_out partials),
          traced_store )
  in
  let open Result_syntax in
  let replacement = pass1 ~init:sr_init (guard sr_body) in
  let+ rewritten =
    rewrite_loop ~what:"Schedule.Split_reduce" ~sym:axis plan.srp_stmt ~f:(fun _ -> Ok replacement)
  in
  let new_stmts =
    List.concat_mapi plan.srp_stmts ~f:(fun idx s ->
        if idx = plan.srp_stmt_idx then Option.to_list sr_zero @ [ rewritten; sr_combine ]
        else [ s ])
  in
  { opt with llc = unflat_lines new_stmts; traced_store }

let apply_split_reduce ~axis ~target ~num_blocks ~block_index ~inner_index ~combine_indices
    (opt : Low_level.optimized) : (Low_level.optimized, split_reduce_error) Result.t =
  let open Result_syntax in
  let* plan = split_reduce_plan ~axis ~target ~num_blocks ~combine_indices opt in
  sr_refuse
    (split_reduce_rewrite ~axis ~target ~num_blocks ~block_index ~inner_index
       ~partials_site:(Site "184:split-reduce-partials") opt plan)

(** After [Tensorize] has replaced the inner micro-kernel, contract the enclosing chain of serial
    loops that carry the operands but not the accumulator — for a multi-window conv the whole
    kernel-window nest [kh; kw], not just the innermost loop (gh-ocannl-501). The search is
    outermost-first: the transfers land around the outermost qualifying loop, so the fragment stays
    resident across the entire chain and the store-back executes exactly once per output tile (which
    is what lets [Fuse_epilogue] relocate an elementwise tail there). The synthesized local tile has
    ordinary scalar semantics: lane 0 initializes it, each per-iteration [Tile_mma] accumulates into
    it, and lane 0 stores it back. Metal recognizes the marked three-part region and maps the tile
    to persistent simdgroup fragments; unsupported backend calls keep the local-array fallback. *)
let contract_tensorized_accumulator ~lane ~(masks : pad_mask list) (opt : Low_level.optimized) :
    (Low_level.optimized, refusal) Result.t =
  let open Low_level in
  let open Result_syntax in
  (* [Tensorize] currently identifies one micro-kernel site per scheduled routine. Keep contraction
     single-shot to avoid conflating independent accumulator lifetimes if multi-site tensorization
     is introduced; that extension should promote and mark each site explicitly. *)
  let promoted = ref None in
  let traced_store = ref opt.traced_store in
  (* Pad masks (gh-ocannl-485) force the contraction: with the accumulator retargeted to a padded
     tile, only the valid region round-trips through the target — the transfers below carry the
     masks. The guarded transfers are not a fragment's plain copies ([Low_level.fragment_transfer]),
     and the intrinsic loads and stores move whole tiles, so the masked tile itself is never a
     persistent fragment; it is marked in [masked_fragments], its identity for [Fuse_epilogue].

     On a GPU pipeline (recognized by staged workgroup-shared tiles) the masked tile is placed in
     workgroup-shared memory, where the intrinsics can load it (per-thread [Local] arrays they
     cannot), with barriers bracketing its transfers. At the loop site it is a padded SCRATCH tile
     staging a second, unmasked fragment (gh-ocannl-1736): lane 0 copies the whole scratch tile into
     the fragment before the reduction and back after it, the plain region a backend's fragment hook
     holds in registers across the whole reduction — one load and one store per output tile, where
     accumulating in the shared tile itself paid a load/store round-trip and a barrier pair per
     reduction step. Where the hook declines, the renderer's fallbacks address the scratch tile: the
     per-statement intrinsics against it (the former per-step round-trip), or the lane-0 scalar
     fallback through the fragment as a local array. The statement site keeps the single masked
     tile: its region would bracket one [Tile_mma], holding nothing across steps. Off a GPU pipeline
     the masked tile is a local array, as before. *)
  let masked = not (List.is_empty masks) in
  let shared_frag = masked && not (Set.is_empty opt.workgroup_shared) in
  let iprec = Ops.index_prec () in
  let mentions = Indexing.axis_index_mentions_symbol in
  let idcs_mention sym = Indexing.Index_vec.exists ~f:(mentions sym) in
  let same_lane s = Indexing.equal_symbol s lane in
  (* [matching_tiles], [lane_extent], [bound_symbols], [fallback_indices] and [full_block_split]'s
     [path_to_lane] walk statement bodies, not [If] conditions. Scope purity bans tensor writes and
     [Tile_mma] from scope bodies, the only statements a condition holds, so the tile, its lane loop
     (minted around the tile) and the target's fallback write are never in one; a symbol a
     condition's scope binds is in scope only inside it, so the tile's indices cannot mention it.
     Pinned in schedule_condition_walkers: a contraction around a guard whose condition scope binds
     a loop, and the entry refusal of a write inside a condition's scope. *)
  let rec matching_tiles acc = function
    | Tile_mma { lane = l; _ } as tm when same_lane l -> tm :: acc
    | Seq (a, b) -> matching_tiles (matching_tiles acc a) b
    | For_loop { body; _ } | If { body; _ } -> matching_tiles acc body
    | _ -> acc
  in
  (* Whether anything but the contracted tile itself (a same-lane [Tile_mma] into [target]) mentions
     [target]: [code_mentions_tn] over the body with that tile erased. Scope purity keeps [Tile_mma]
     out of scope bodies, so the erase leaves scalars alone. A merge-buffer read of [target] counts
     (gh-ocannl-2827): it reads a [Copy]-filled staging buffer the held fragment cannot change, so
     not counting it would be sound today, but refusing keeps contraction sound should the merge
     buffer ever alias the node's storage again, and agrees with [Fuse_epilogue]'s sole-consumer
     check. *)
  let touches_outside_tile target body =
    let rec erase = function
      | Tile_mma { d = tn, _; lane = l; _ } when Tn.equal tn target && same_lane l -> Noop
      | llc -> map_stmt_bodies ~stmt:erase llc
    in
    code_mentions_tn ~merge_buffer:true target (erase body)
  in
  let rec lane_extent = function
    | For_loop { index; from_; to_; axis = Workgroup; _ } when same_lane index ->
        Some (to_ - from_ + 1)
    | Seq (a, b) -> Option.first_some (lane_extent a) (lane_extent b)
    | For_loop { body; _ } | If { body; _ } -> lane_extent body
    | _ -> None
  in
  let rec bound_symbols acc = function
    | For_loop { index; body; _ } -> bound_symbols (index :: acc) body
    | Seq (a, b) -> bound_symbols (bound_symbols acc a) b
    | If { body; _ } -> bound_symbols acc body
    | _ -> acc
  in
  let fallback_indices target fallback =
    let rec find = function
      | Set { tn; idcs; _ } when Tn.equal tn target -> Some idcs
      | Seq (a, b) -> Option.first_some (find a) (find b)
      | For_loop { body; _ } | If { body; _ } -> find body
      | _ -> None
    in
    find fallback
  in
  let fallback_axes fallback =
    match fallback with
    | For_loop { index = i; body; _ } -> (
        match skim_mma_guards ~on_guard:ignore body with
        | [ For_loop { index = j; _ } ] -> Some (i, j)
        | _ -> None)
    | _ -> None
  in
  let add_symbol idx s =
    match add_symbol idx s with
    | Some idx -> Ok idx
    | None ->
        refuse
          "Schedule.Tensorize: Concat and flattened (Sub_axis) accumulator indices are unsupported"
  in
  let lane0 width body = lane0_loop ~iprec ~lane ~width body in
  (* The shared core of the two contraction sites: mint the fragment, retarget the [Tile_mma] (and
     its fallback's writes) inside [body] via [replace], and assemble [init-load; (barrier;) reloop
     body'; (barrier;) store-back] — the transfers guarded by the pad masks over the fresh fragment
     symbols: the init-load [Where]s out-of-range slots to 0 and the store-back [If]s them away, so
     only the valid region of the padded block round-trips through [target]. *)
  let contract_around ~site ~target ~d_base ~m ~n ~fallback ~simd_width
      ~(reloop : Low_level.t -> Low_level.t) ~(body : Low_level.t) =
    match (fallback_indices target fallback, fallback_axes fallback) with
    | Some original_d_idcs, Some (i, j) ->
        (* The accumulator's indices at the fresh fragment symbols, judged before the mints below so
           a refused contraction leaves no fragment behind (gh-ocannl-2663). *)
        let rank = Indexing.Index_vec.length d_base in
        let* () =
          if rank < 2 then refuse "Schedule.Tensorize: accumulator rank must be at least 2"
          else Ok ()
        in
        (* The row symbol's axis in the original accumulator indexing — the tnode's second-to-last
           axis in the plain case, further out when interior batch axes sit between the roles
           (gh-ocannl-528); the column is always the minor axis ([Tensorize]'s role discipline). *)
        let row_axis =
          let hits =
            Indexing.Index_vec.foldi original_d_idcs ~init:[] ~f:(fun p acc idx ->
                if mentions i idx then p :: acc else acc)
          in
          match hits with [ p ] -> p | _ -> rank - 2
        in
        let* () =
          if row_axis >= rank - 1 then
            refuse "Schedule.Tensorize: accumulator row axis must precede the minor column axis"
          else Ok ()
        in
        (* [row_axis < rank - 1] is enforced above (and guaranteed for every [Tile_mma]
           [tensorize_llc] builds by [resolve_mma_operands]'s [pr < pc = rank - 1]), so the row and
           minor column axes are disjoint. *)
        let fi = Indexing.get_symbol () in
        let fj = Indexing.get_symbol () in
        let* row_idx = add_symbol (Indexing.Index_vec.get d_base row_axis) fi in
        let* col_idx = add_symbol (Indexing.Index_vec.get d_base (rank - 1)) fj in
        let target_idcs =
          Indexing.Index_vec.with_axis
            (Indexing.Index_vec.with_axis d_base row_axis row_idx)
            (rank - 1) col_idx
        in
        let prec = Lazy.force target.Tn.storage_prec in
        let mint ~label ~site =
          let tn = new_tile (Tn.Specified prec) ~label ~owner:target [| m; n |] in
          traced_store := place_local_tile opt !traced_store tn site;
          tn
        in
        let fragment = mint ~label:"fragment" ~site:(Site "178:mma-fragment") in
        (* gh-ocannl-1736: a masked loop-site contraction on a GPU pipeline stages its transfers
           through a padded scratch tile, so that the fragment itself has the plain region of an
           unmasked one (see the scratch-tile arm of [reduction] below). *)
        let scratch =
          match site with
          | `Loop when shared_frag ->
              Some (mint ~label:"pad_scratch" ~site:(Site "1736:mma-pad-scratch"))
          | `Loop | `Statement -> None
        in
        let fragment_idcs =
          Indexing.Index_vec.of_list [ Indexing.Iterator i; Indexing.Iterator j ]
        in
        let fragment_base =
          Indexing.Index_vec.of_list [ Indexing.Fixed_idx 0; Indexing.Fixed_idx 0 ]
        in
        let fallback =
          remap_reads ~writes:true ~source:target ~from_idcs:original_d_idcs ~tile:fragment
            ~tile_idcs:fragment_idcs fallback
        in
        let replaced = ref false in
        let rec replace = function
          | Tile_mma ({ lane = l; _ } as tm') when same_lane l ->
              replaced := true;
              (* The fragment is a fresh contiguous [m x n] tile, so its leading dimension is its
                 minor extent regardless of the original accumulator's (possibly batched) layout. *)
              Tile_mma { tm' with d = (fragment, fragment_base); ldd = n; fallback }
          | Seq (a, b) -> Seq (replace a, replace b)
          | For_loop f -> For_loop { f with body = replace f.body }
          | If ({ body; _ } as x) -> If { x with body = replace body }
          | other -> other
        in
        let body = replace body in
        assert !replaced;
        let local_idcs =
          Indexing.Index_vec.of_list [ Indexing.Iterator fi; Indexing.Iterator fj ]
        in
        let mask_cond pm =
          let role = if pm.pm_row then fi else fj in
          let idx = normalize_affine ~terms:((1, role) :: pm.pm_terms) ~offset:pm.pm_offset in
          range_guard ~iprec idx pm.pm_bound
        in
        (* The masked transfers between [target] and [tile]: the padded block's valid region
           round-trips, its out-of-range slots load as 0 and are never stored. [tile] is the
           fragment itself, or the scratch tile staging it. *)
        let transfer ~tile ~into_fragment =
          let stmt =
            if into_fragment then
              let llsc =
                List.fold masks
                  ~init:(Get (target, target_idcs))
                  ~f:(fun rhs pm ->
                    Ternop (Ops.Where, (mask_cond pm, iprec), (rhs, prec), (Constant 0., prec)))
              in
              Set { tn = tile; idcs = local_idcs; llsc; debug = "" }
            else
              List.fold masks
                ~init:
                  (Set
                     { tn = target; idcs = target_idcs; llsc = Get (tile, local_idcs); debug = "" })
                ~f:(fun stmt pm -> If { cond = (mask_cond pm, iprec); body = stmt })
          in
          For_loop
            {
              index = fi;
              from_ = 0;
              to_ = m - 1;
              axis = Serial;
              body = For_loop { index = fj; from_ = 0; to_ = n - 1; axis = Serial; body = stmt };
            }
        in
        promoted := Some (fragment, scratch);
        (* A shared fragment's transfers can have different owners from the per-lane geometry the
           site's companions take ([companion_geometry]): a sibling zeroing or producer wrote
           [target]'s cells from every lane just before the init-load, and a companion reads them
           from every lane right after the store-back. The outer barriers order both, as the
           renderer's lane-0 fallback of a register-resident fragment scope does ([C_syntax]'s
           [render_mma_fragment_scope]). Without the trailing one, CUDA's unfused pad-masked conv
           seeds read the target before lane 0 stored it (gh-ocannl-1598: observed at 64
           out-channels over a 32-lane workgroup, cifar_resnet's stage-3 convs). *)
        let reduction =
          match scratch with
          | None -> [ reloop body ]
          | Some scratch ->
              (* gh-ocannl-1736: the fragment's own region, unmasked: lane 0 copies the whole padded
                 scratch tile into the fragment, the reduction accumulates into the fragment, and
                 lane 0 copies it back — the plain three-part form [Low_level.fragment_region]
                 recognizes, with the scratch tile as its target. A backend's fragment hook then
                 holds the accumulator in registers across the whole reduction, loading it from the
                 scratch tile once and storing it once; the intrinsic loads and stores move whole
                 tiles, which the scratch tile (unlike [target]) has. Every scratch slot is written
                 by the masked init (pad slots as 0), so the whole-tile load reads no uninitialized
                 cell. *)
              let gi = Indexing.get_symbol () in
              let gj = Indexing.get_symbol () in
              let g_idcs =
                Indexing.Index_vec.of_list [ Indexing.Iterator gi; Indexing.Iterator gj ]
              in
              let copy ~into ~from =
                lane0 simd_width
                  (For_loop
                     {
                       index = gi;
                       from_ = 0;
                       to_ = m - 1;
                       axis = Serial;
                       body =
                         For_loop
                           {
                             index = gj;
                             from_ = 0;
                             to_ = n - 1;
                             axis = Serial;
                             body =
                               Set
                                 { tn = into; idcs = g_idcs; llsc = Get (from, g_idcs); debug = "" };
                           };
                     })
              in
              [ copy ~into:fragment ~from:scratch; reloop body; copy ~into:scratch ~from:fragment ]
        in
        let tile = Option.value scratch ~default:fragment in
        let init = transfer ~tile ~into_fragment:true in
        let+ init =
          match scratch with
          | None -> Ok (lane0 simd_width init)
          | Some _ ->
              (* Split also guards the final partial chunk, including a tile narrower than the
                 workgroup. Its substitution covers the target, scratch and pad masks. *)
              let outer_index = Indexing.get_symbol () in
              let inner_index = Indexing.get_symbol () in
              apply_split ~axis:fj ~factor:simd_width ~outer:Serial ~inner:Workgroup ~outer_index
                ~inner_index init
        in
        Some
          (unflat_lines
             ((if shared_frag then [ Workgroup_barrier ] else [])
             @ [ init ]
             @ (if shared_frag then [ Workgroup_barrier ] else [])
             @ reduction
             @ (if shared_frag then [ Workgroup_barrier ] else [])
             @ [ lane0 simd_width (transfer ~tile ~into_fragment:false) ]
             @ if shared_frag then [ Workgroup_barrier ] else []))
    | _ -> Ok None
  in
  (* Outermost-first: attempt the contraction at each serial loop before descending, so the
     transfers land around the outermost loop of the qualifying chain (an inner qualifying loop is
     then part of the contracted region and is never visited). A loop that fails the conditions —
     typically because its index appears in the accumulator's base indices, i.e. it is an output
     loop — recurses into its body. *)
  let rec rewrite llc =
    match llc with
    | For_loop { index; from_; to_; body; axis }
      when Option.is_none !promoted && equal_axis_type axis Serial && to_ > from_ -> (
        let fc : floop = { index; from_; to_; body; axis } in
        let* contracted = try_contract fc in
        match contracted with
        | Some replaced -> Ok replaced
        | None ->
            let+ body = rewrite fc.body in
            for_loop { fc with body })
    | Seq (a, b) ->
        let* a = rewrite a in
        let+ b = rewrite b in
        Seq (a, b)
    | For_loop fc ->
        let+ body = rewrite fc.body in
        For_loop { fc with body }
    | If ({ body; _ } as i) ->
        let+ body = rewrite body in
        If { i with body }
    | other -> Ok other
  and try_contract (fc : floop) =
    match matching_tiles [] fc.body with
    | [ Tile_mma { d = target, d_base; a = a, _; b = b, _; m; n; fallback; _ } ]
      when (not (idcs_mention fc.index d_base))
           && (not (Tn.equal target a))
           && (not (Tn.equal target b))
           && List.for_all (bound_symbols [] fc.body) ~f:(fun s -> not (idcs_mention s d_base))
           && (not (touches_outside_tile target fc.body))
           && List.for_all masks ~f:(fun pm ->
               (* The mask guards must be expressible at the transfer site: every outer term of a
                  guard index must still be bound there. *)
               List.for_all pm.pm_terms ~f:(fun (_, s) ->
                   (not (Indexing.equal_symbol s fc.index))
                   && not (List.mem (bound_symbols [] fc.body) s ~equal:Indexing.equal_symbol)))
      -> (
        match lane_extent fc.body with
        | Some simd_width ->
            contract_around ~site:`Loop ~target ~d_base ~m ~n ~fallback ~simd_width
              ~reloop:(fun body -> for_loop { fc with body })
              ~body:fc.body
        | None -> Ok None)
    | _ -> Ok None
  in
  let* llc = rewrite opt.llc in
  (* Where the statement-site contraction below can be confined to the edge blocks (gh-ocannl-1563):
     [Some (block, last_full)] when every mask is a range of one block symbol [block] (a positive
     multiple of it plus the micro index), the [Serial] loop binding [block] encloses the lane loop
     and runs both full blocks (through [last_full], the last value at which every mask holds over
     the whole [m x n] block) and edge blocks, and some enclosing loop of more than one iteration
     leaves the accumulator unindexed — a reduction loop, so the store-back runs once per reduction
     block. Without one the site is whole-K: its single store-back per output tile is what
     [Fuse_epilogue] relocates a tail to, and its round-trip costs a [1/K] fraction, so it is left
     alone. A GPU pipeline's shared fragment ([shared_frag]) brackets its reduction with barriers
     and is left alone too. *)
  let full_block_split llc =
    let rec path_to_lane acc = function
      | For_loop { index; _ } when same_lane index -> Some acc
      | For_loop { index; from_; to_; body; axis } ->
          path_to_lane (({ index; from_; to_; body; axis } : floop) :: acc) body
      | Seq (a, b) -> Option.first_some (path_to_lane acc a) (path_to_lane acc b)
      (* Not the condition, which holds no lane loop: see [matching_tiles]. *)
      | If { body; _ } -> path_to_lane acc body
      | _ -> None
    in
    let block_terms =
      List.map masks ~f:(fun pm ->
          match pm.pm_terms with [ (c, s) ] when c > 0 -> Some (c, s) | _ -> None)
    in
    match (shared_frag, Option.all block_terms, matching_tiles [] llc, path_to_lane [] llc) with
    | false, Some ((_, block) :: _ as terms), [ Tile_mma { d = _, d_base; m; n; _ } ], Some path
      when List.for_all terms ~f:(fun (_, s) -> Indexing.equal_symbol s block) -> (
        let last_full =
          List.fold2_exn masks terms ~init:(Some Int.max_value) ~f:(fun acc pm (c, _) ->
              let room = pm.pm_bound - pm.pm_offset - if pm.pm_row then m else n in
              match acc with Some acc when room >= 0 -> Some (Int.min acc (room / c)) | _ -> None)
        in
        let reduction_above =
          List.exists path ~f:(fun (fc : floop) ->
              fc.to_ > fc.from_ && not (idcs_mention fc.index d_base))
        in
        match
          (last_full, List.find path ~f:(fun (fc : floop) -> Indexing.equal_symbol fc.index block))
        with
        | Some last_full, Some { from_; to_; axis = Serial; _ }
          when reduction_above && from_ <= last_full && last_full < to_ ->
            Some (block, last_full)
        | _ -> None)
    | _ -> None
  in
  (* Statement-site fallback for masked tensorization without a qualifying enclosing serial loop
     (e.g. a whole-extent block with no reduction blocking, or an extent-1 block loop): the
     transfers wrap the lane loop of the [Tile_mma] itself. *)
  let* llc =
    if masked && Option.is_none !promoted then
      let rec go llc =
        match llc with
        | For_loop ({ index; from_; to_; body; _ } as fc)
          when same_lane index && Option.is_none !promoted -> (
            match matching_tiles [] body with
            | [ Tile_mma { d = target, _; a = a, _; b = b, _; _ } ]
              when Tn.equal target a || Tn.equal target b ->
                refuse
                  (Stdlib.Format.asprintf
                     "Schedule.Tensorize: pad-masked accumulator %a coincides with an operand"
                     Tn.Debug_name.pp (Tn.debug_name target))
            | [ Tile_mma { d = target, d_base; m; n; fallback; _ } ] -> (
                let+ contracted =
                  contract_around ~site:`Statement ~target ~d_base ~m ~n ~fallback
                    ~simd_width:(to_ - from_ + 1)
                    ~reloop:Fn.id ~body:(For_loop fc)
                in
                match contracted with Some replaced -> replaced | None -> For_loop fc)
            | _ ->
                let+ body = go body in
                For_loop { fc with body })
        | Seq (a, b) ->
            let* a = go a in
            let+ b = go b in
            Seq (a, b)
        | For_loop fc ->
            let+ body = go fc.body in
            For_loop { fc with body }
        | If ({ body; _ } as x) ->
            let+ body = go body in
            If { x with body }
        | other -> Ok other
      in
      match full_block_split llc with
      | Some (block, last_full) ->
          (* Full-block specialization (gh-ocannl-1563). The statement-site transfers run once per
             execution of the [Tile_mma], so under a reduction loop the accumulator round-trips
             through the fragment once per reduction block — about 11-15% of a padded serial GEBP on
             AVX2, beyond its pad waste — although only the edge block's masks can fail. Split the
             block loop at its last fully valid block, as a [Partition] would: the full blocks keep
             the [Tile_mma] on the target itself, the unmasked code a dividing site runs, and only
             the edge blocks contract. [apply]'s trailing simplify then folds the pad guards the
             full segment decides (the staged tiles' edge guards, the fallback's). The values are
             bitwise those of the contraction, which copies exactly. *)
          let rec at_block llc =
            match llc with
            | For_loop ({ index; from_; to_; body; _ } as fc) when Indexing.equal_symbol index block
              ->
                let s_full = Indexing.get_symbol () in
                let full =
                  refresh_scopes
                  @@ map_code
                       ~fidx:
                         (subst_axis_index ~sym:block ~by:{ terms = [ (1, s_full) ]; offset = 0 })
                       body
                in
                let+ edge_body = go body in
                Seq
                  ( For_loop { index = s_full; from_; to_ = last_full; body = full; axis = Serial },
                    For_loop { fc with from_ = last_full + 1; to_; body = edge_body } )
            | For_loop fc ->
                let+ body = at_block fc.body in
                For_loop { fc with body }
            | Seq (a, b) ->
                let* b = at_block b in
                let+ a = at_block a in
                Seq (a, b)
            | If ({ body; _ } as x) ->
                let+ body = at_block body in
                If { x with body }
            | other -> Ok other
          in
          at_block llc
      | None -> go llc
    else Ok llc
  in
  let+ () =
    if masked && Option.is_none !promoted then
      refuse
        "Schedule.Tensorize: pad masks require the accumulator contraction, but no contraction \
         site qualified (an outer term of a pad guard may be bound inside the reduction loop)"
    else Ok ()
  in
  match !promoted with
  | None -> { opt with llc; traced_store = !traced_store }
  | Some (fragment, Some scratch) ->
      (* gh-ocannl-1736: the staged masked form. The scratch tile is the pad-masked accumulator tile
         (workgroup-shared, the store-back [Fuse_epilogue] fuses at), the fragment an ordinary
         persistent one around it. *)
      {
        opt with
        llc;
        traced_store = !traced_store;
        workgroup_shared = Set.add opt.workgroup_shared scratch;
        masked_fragments = Set.add opt.masked_fragments scratch;
        simdgroup_fragments = Set.add opt.simdgroup_fragments fragment;
      }
  | Some (fragment, None) ->
      if masked then
        {
          opt with
          llc;
          traced_store = !traced_store;
          workgroup_shared =
            (if shared_frag then Set.add opt.workgroup_shared fragment else opt.workgroup_shared);
          masked_fragments = Set.add opt.masked_fragments fragment;
        }
      else
        {
          opt with
          llc;
          traced_store = !traced_store;
          simdgroup_fragments = Set.add opt.simdgroup_fragments fragment;
        }

let apply_tensorize ~i ~j ~k ~lane ~simd_width ~tile (opt : Low_level.optimized) :
    (Low_level.optimized, refusal) Result.t =
  let open Result_syntax in
  let* llc, masks =
    tensorize_llc
      ~zero_fringe:(Set.mem opt.Low_level.zero_fringe)
      ~i ~j ~k ~lane ~simd_width ~tile opt.Low_level.llc
  in
  let opt = { opt with Low_level.llc } in
  contract_tensorized_accumulator ~lane ~masks opt

(* Whether [tn]'s placement is settled [On_device] in this lineage: the one placement the shared
   epilogue placement below leaves alone. The device-memory floor's [may_keep_off_device] asks the
   same question, so the two cannot drift apart. *)
let settled_on_device plc tn =
  match Tn.Placements.get plc tn with Some (Tn.On_device, _) -> true | _ -> false

let refuse_fuse_epilogue msg = refuse ("Schedule.Fuse_epilogue: " ^ msg)

(* A flattened site (a coalesced pair, gh-ocannl-1165) has no per-axis index for the tail's own
   symbol of each axis, and its exact-radix cover would be judged per axis, against dims the
   flattened component does not range over: the relocation declines it (v1), in these words,
   wherever the site is first looked at. *)
let refuse_fuse_epilogue_flattened () =
  refuse_fuse_epilogue
    "the store-back site's indices are flattened (Sub_axis): the relocated tail needs a per-axis \
     index (v1)"

(* --- Generic statement scanners for [Fuse_epilogue]. [writes_tn] does not descend into
   [Local_scope] bodies, and neither do the plain-write sites (sites 2 and 3's [find_write]) nor the
   statement-level layout that read it. They need not (gh-ocannl-2266): no tensor write sits in a
   scope body here. Scope purity ({!Low_level.scope_purity_violation}, gh-ocannl-584) bans [Set],
   [Zero_out], [Set_dynamic], [Set_from_vec] and [Tile_mma] in every scope body, and five gates keep
   it from lowering to this op.

   (1) [Low_level.optimize_proc] checks it on entry ([validate_scope_bodies]), after the rewrite
   tier, which [Assignments.lower] runs ahead of [optimize].

   (2) The optimizer's passes keep it. The inliner ([instantiate_computations]) builds a scope body
   from the inlined node's computation: it drops that computation's [Set], [Zero_out] and
   [Set_from_vec], and rewrites the node's own setters into [Set_local] of the scope's id. A
   computation holding a [Tile_mma], [Set_dynamic], guard or staged code never becomes virtual
   ([check_and_store_virtual]). CSE, rounding and [simplify_llc] rebuild or collapse bodies without
   adding statements to them. [hoist_cross_statement_cse] moves bodies OUT of scopes, and checks
   purity itself first.

   (3) Between [optimize] and the schedule, [Backends.maybe_sink_zeros] only reorders top-level
   [Zero_out]s.

   (4) A schedule's entry program is checked for purity before its first op
   ({!check_entry_scope_purity}, gh-ocannl-2314), and every earlier op of this schedule went through
   {!apply_opt_op}'s scope-grammar gate, which refuses an op that leaves an impure body its input
   did not hold (gh-ocannl-1467). That covers the scopes the ops mint themselves (a materializing
   [Unroll] or [Partition]).

   (5) [C_syntax.compile_proc] checks it again on exit.

   The one input that skips the entry gate is an as-written routine: hand-built IR, compiled as
   written. A schedule refuses its impure body at the schedule's own entry, before any op runs
   ({!check_entry_scope_purity}, gh-ocannl-2314), so through {!apply_classified} or
   {!schedule_legality} it no longer reaches this op. The op's probes do not enter either chain
   ([fuse_epilogue_witness], {!probe_opt_op}, whose grammar check exempts a violation the program
   already held), so the op still refuses an impure body itself, first (in [apply_fuse_epilogue]),
   rather than missing its writes. In a chain, the entry check and {!scope_grammar_added} guarantee
   purity at each op, even if the entry has a hardware loop in a scope ([schedule_op_scope_purity],
   gh-ocannl-2417). A probe handed an as-written routine sees no entry gate, so this check still
   protects the probe ([epilogue_fusion_scope_purity]). With it, [writes_tn] and [affine_relations]
   agree on every tensor write; [target_writes] also counts an opaque [Staged_compilation] as a
   possible write. Pinned by [test/operations/epilogue_fusion_scope_purity]. --- *)
let rec writes_tn tn llc =
  Option.exists (Low_level.direct_write llc) ~f:(Tn.equal tn)
  || Low_level.exists_stmt_children ~stmt:(writes_tn tn) ~scalar:(Fn.const false) llc

(* The accumulator's writes, from the one access inventory ([affine_relations]), with each write's
   index map and loop ranges, which [check_enclosing_dependence] needs and the statement-level
   [writes_tn] does not give. It would see writes inside scalar [Local_scope] bodies too, but the
   purity check in [apply_fuse_epilogue] leaves none (gh-ocannl-2266). An opaque
   [Staged_compilation] enumerates nothing, so it counts as a possible write. *)
let target_writes ~target llc =
  let accs, effects = Low_level.affine_relations llc in
  ( List.filter accs ~f:(fun (a : Tn.t Affine.access) -> a.a_write && Tn.equal a.a_tn target),
    List.exists effects ~f:(fun (e : Tn.t Affine.statement_effect) ->
        match e.e_kind with Affine.Staged -> true | _ -> false) )

let writes_target ~target llc =
  writes_tn target llc
  ||
  let writes, staged = target_writes ~target llc in
  staged || not (List.is_empty writes)

type epilogue_tail = {
  out : Tn.t;
  syms : Indexing.symbol array;
  idcs : Indexing.Index_vec.t;
  llsc : Low_level.scalar_t;
  debug : string;
}

(* Parse and vet the tail: a perfect Serial nest over [target]'s dims, leaf assigning [out] at the
   identity tuple, elementwise, all reads of [target] and any read of [out] at that same tuple, with
   no write hazard against [red_stmt]. *)
let parse_epilogue_tail ~target ~dims ~red_stmt (tail_stmt : Low_level.t) :
    (epilogue_tail, refusal) Result.t =
  let open Low_level in
  let open Result_syntax in
  let rank = Array.length dims in
  let rec parse_tail loops = function
    | For_loop { index; from_ = 0; to_; axis = Serial; body; _ } -> (
        match nonempty_stmts body with
        | [ single ] -> parse_tail ((index, to_ + 1) :: loops) single
        | _ ->
            refuse_fuse_epilogue
              "the epilogue tail must be a perfect nest with a single statement per level")
    | Set { tn; idcs; llsc; debug } -> Ok (List.rev loops, tn, idcs, llsc, debug)
    | _ ->
        refuse_fuse_epilogue
          "the statement after the reduction is not an elementwise tail (expected a perfect Serial \
           nest ending in a single assignment)"
  in
  let* tail_loops, out, tail_idcs, tail_llsc, tail_debug = parse_tail [] tail_stmt in
  let* () =
    if Tn.equal out target then refuse_fuse_epilogue "the tail assigns the reduction output itself"
    else Ok ()
  in
  let tail_syms = Array.of_list_map tail_loops ~f:fst in
  let tail_extents = Array.of_list_map tail_loops ~f:snd in
  let* () =
    if Array.length tail_syms <> rank then
      refuse_fuse_epilogue "the tail nest's depth does not match the reduction output's rank"
    else if not (Array.equal ( = ) tail_extents dims) then
      refuse_fuse_epilogue "the tail nest's extents do not match the reduction output's dims"
    else if not (Array.equal ( = ) (Lazy.force out.Tn.dims) dims) then
      refuse_fuse_epilogue "the tail output's dims do not match the reduction output's dims"
    else Ok ()
  in
  let* () =
    result_vec_iteri tail_idcs ~f:(fun i idx ->
        match idx with
        | Indexing.Iterator s when Indexing.equal_symbol s tail_syms.(i) -> Ok ()
        | _ -> refuse_fuse_epilogue "the tail must assign its output at the identity index tuple")
  in
  let rec vet_scalar (saw_target, operands) = function
    | Get (tn, g_idcs) ->
        if Tn.equal tn target then
          if not (Indexing.Index_vec.equal g_idcs tail_idcs) then
            refuse_fuse_epilogue
              "every tail read of the reduction output must use the tail's own index tuple"
          else Ok (true, operands)
        else if Tn.equal tn out then
          if not (Indexing.Index_vec.equal g_idcs tail_idcs) then
            refuse_fuse_epilogue
              "every tail read of the tail's own output must use the tail's own index tuple"
          else Ok (saw_target, operands)
        else Ok (saw_target, tn :: operands)
    | Constant _ | Constant_bits _ | Embed_index _ -> Ok (saw_target, operands)
    | Binop (_, (a, _), (b, _)) ->
        let* acc = vet_scalar (saw_target, operands) a in
        vet_scalar acc b
    | Unop (_, (a, _)) -> vet_scalar (saw_target, operands) a
    | Round_read (r, _) -> vet_scalar (saw_target, operands) (scalar_of_read r)
    | Ternop (_, (a, _), (b, _), (c, _)) ->
        let* acc = vet_scalar (saw_target, operands) a in
        let* acc = vet_scalar acc b in
        vet_scalar acc c
    | Local_scope _ | Get_local _ | Get_merge_buffer _ | Get_dynamic _ ->
        refuse_fuse_epilogue
          "the tail must be elementwise (no local scopes, dynamic or merge-buffer reads)"
  in
  let* saw_target, operands = vet_scalar (false, []) tail_llsc in
  let* () =
    if not saw_target then refuse_fuse_epilogue "the tail does not read the reduction output"
    else if code_mentions_tn ~merge_buffer:true out red_stmt then
      refuse_fuse_epilogue "the reduction statement already mentions the tail output"
    else Ok ()
  in
  let* () =
    result_list_iter operands ~f:(fun tn ->
        if writes_tn tn red_stmt then
          refuse_fuse_epilogue
            (Stdlib.Format.asprintf "tail operand %a is written by the reduction statement"
               Tn.Debug_name.pp (Tn.debug_name tn))
        else Ok ())
  in
  Ok { out; syms = tail_syms; idcs = tail_idcs; llsc = tail_llsc; debug = tail_debug }

(* The relocated tail: substitute each tail symbol by the store-back site's index for that axis.
   Site indices never mention the (fresh, distinct) tail symbols, so per-symbol substitution
   composes. *)
let subst_tail (tail : epilogue_tail) ~(site_idcs : Indexing.Index_vec.t) :
    (Low_level.t, refusal) Result.t =
  let stmt =
    Low_level.Set { tn = tail.out; idcs = tail.idcs; llsc = tail.llsc; debug = tail.debug }
  in
  result_vec_foldi site_idcs ~init:stmt ~f:(fun ax stmt idx ->
      match Indexing.terms_of_index idx with
      | Indexing.Flattened -> refuse_fuse_epilogue_flattened ()
      | Indexing.Terms (terms, offset) ->
          Ok (map_code ~fidx:(subst_axis_index ~sym:tail.syms.(ax) ~by:{ terms; offset }) stmt)
      | Indexing.Concatenated -> refuse_fuse_epilogue "the store-back site's indices must be affine")

(* Does [idcs], with symbols ranging over [env] extents (zero-based loops), cover [dims]'s index
   space bijectively over all enclosing iterations? Per axis: offset 0 and the (coefficient, extent)
   pairs form an exact mixed radix — so the relocated tail writes each output element exactly once.
   A [guarded] axis (a pad-mask range guard on the store-back, gh-ocannl-485) may over-cover: the
   exact radix then spans the padded extent and the guard trims it to the dimension, still visiting
   each valid element exactly once; an unguarded axis must cover the dimension exactly. Across axes:
   no loop symbol of extent > 1 may appear in more than one axis's decomposition (gh-ocannl-2834) —
   at unguarded sites any such sharing yields strictly fewer iterations than the output has cells,
   and the same rule is enforced conservatively at pad-masked sites. Extent-1 symbols are exempt
   because they contribute a single iteration (value 0) and degenerate tile loops may share one
   harmlessly. *)
let covers_bijectively ~dims ?guarded ~env (idcs : Indexing.Index_vec.t) :
    ([ `Ok | `Per_axis | `Shared_symbol of Indexing.symbol * int ], refusal) Result.t =
  let open Result_syntax in
  let rank = Array.length dims in
  let guarded = Option.value guarded ~default:(Array.create ~len:rank false) in
  (* Every component is decomposed before any is judged, so a flattened one is refused as such
     whichever axis the cover check would have failed on first. *)
  let* decomps =
    result_vec_map idcs ~f:(fun idx ->
        match Indexing.terms_of_index idx with
        | Indexing.Flattened -> refuse_fuse_epilogue_flattened ()
        | Indexing.Concatenated -> Ok None
        | Indexing.Terms (terms, offset) -> Ok (Some (terms, offset)))
  in
  if Indexing.Index_vec.length idcs <> rank then Ok `Per_axis
  else
    let resolved =
      Array.mapi decomps ~f:(fun ax decomp ->
          match decomp with
          | None -> None
          | Some (terms, offset) -> (
              if offset <> 0 then None
              else
                let cses =
                  Option.all
                    (List.map terms ~f:(fun (c, s) ->
                         if c <= 0 then None
                         else
                           Option.bind (List.Assoc.find env ~equal:Indexing.equal_symbol s)
                             ~f:(fun e -> if e <= 0 then None else Some (c, s, e))))
                in
                match cses with
                | None -> None
                | Some cses ->
                    let sorted =
                      List.sort cses ~compare:(fun (c1, _, _) (c2, _, _) -> Int.compare c1 c2)
                    in
                    let rec radix expected = function
                      | [] -> if guarded.(ax) then expected >= dims.(ax) else expected = dims.(ax)
                      | (c, _, e) :: tl -> c = expected && radix (c * e) tl
                    in
                    if radix 1 sorted then Some cses else None))
    in
    match Option.all (Array.to_list resolved) with
    | None -> Ok `Per_axis
    | Some axes ->
        let rec check_disjoint seen = function
          | [] -> Ok `Ok
          | cses :: rest -> (
              let rec check_terms seen = function
                | [] -> Ok seen
                | (_, s, e) :: tl ->
                    if e <= 1 then check_terms seen tl
                    else if Set.mem seen s then Error (s, e)
                    else check_terms (Set.add seen s) tl
              in
              match check_terms seen cses with
              | Error (s, e) -> Ok (`Shared_symbol (s, e))
              | Ok seen -> check_disjoint seen rest)
        in
        check_disjoint (Set.empty (module Indexing.Symbol)) axes

let require_bijective_cover ~dims ~what ?guarded ~env idcs =
  let open Result_syntax in
  let* res = covers_bijectively ~dims ?guarded ~env idcs in
  match res with
  | `Ok -> Ok ()
  | `Per_axis -> refuse_fuse_epilogue ("the " ^ what ^ " do not cover the output space bijectively")
  | `Shared_symbol (s, e) ->
      refuse_fuse_epilogue
        ("the " ^ what ^ " do not cover the output space bijectively: symbol "
       ^ Indexing.symbol_ident s ^ " (extent " ^ Int.to_string e ^ ") appears in more than one axis"
        )

(* gh-ocannl-1844, gh-ocannl-2951: the dependence check over the site's enclosing loops, shared by
   fragment, whole-K, and plain placement sites. [encl] is the stack of descended loops, innermost
   first, each with its inclusive bounds and its statement; [site_loops] bound the site's own index
   symbols below that stack (the store-back's tile loops and lane, the whole-K tile's fresh symbols,
   or the inner output loops rebuilt after a plain reduction loop). The relocated tail reads the
   site's cells right after the site; a write of the accumulator that runs after it would make the
   tail read a value the final [target] no longer holds. One that follows in the same iteration of
   every enclosing loop is textually later, which the written-again check refuses. Any other differs
   from the site in the iteration of some enclosing loop of extent > 1 -- take the outermost -- and
   lies in its body: so for each such loop [s], every write of [target] in its body (the site's own
   included) must be proven never to touch a site cell at a different value of [s].
   [Affine.pair_conflict] decides it with [s] paired, every loop inside [s] iterated independently
   on each side, and the loops outside [s] shared; only [Disjoint] or [Same_thread] passes. The
   proof is symmetric in iteration order, so it holds under a parallel enclosing loop too. Sound
   acceptance, not an exact test: an undecided write refuses. *)
let check_enclosing_dependence ~target ~dims ~what ~encl ~site_loops
    (site_idcs : Indexing.Index_vec.t) =
  let open Result_syntax in
  let find_range stack s =
    List.find_map stack ~f:(fun (s', lo, hi, _) ->
        if Indexing.equal_symbol s s' then Some (lo, hi) else None)
  in
  let site_range s =
    match
      List.find_map site_loops ~f:(fun (s', lo, hi) ->
          if Indexing.equal_symbol s s' then Some (lo, hi) else None)
    with
    | Some _ as r -> r
    | None -> find_range encl s
  in
  let right = Affine.view ~range:site_range ~dims site_idcs in
  let rec go inner = function
    | [] -> Ok ()
    | ((s, lo, hi, stmt) as here) :: outer ->
        let* () =
          if hi > lo then
            let refuse_at why =
              refuse_fuse_epilogue
                ("the accumulator is written inside enclosing loop " ^ Indexing.symbol_ident s
               ^ " ("
                ^ Int.to_string (hi - lo + 1)
                ^ " iterations) " ^ why
                ^ " -- a later iteration could overwrite cells the tail relocated to the " ^ what
                ^ " already read")
            in
            let site_dup =
              s
              :: (List.map inner ~f:(fun (s', _, _, _) -> s')
                 @ List.map site_loops ~f:(fun (s', _, _) -> s'))
            in
            let writes, staged = target_writes ~target stmt in
            if staged then refuse_at "by opaque staged code"
            else
              result_list_iter writes ~f:(fun (w : Tn.t Affine.access) ->
                  if w.a_whole then refuse_at "as a whole node (Zero_out)"
                  else
                    let left_range s' =
                      match Affine.Loop_chain.find w.a_loops s' with
                      | Some _ as r -> r
                      | None -> find_range outer s'
                    in
                    let left =
                      Affine.view ~range:left_range ?dyn_axis:w.a_dyn_axis
                        ?vec:(if w.a_vec_last then Some (Affine.Run w.a_vec_len) else None)
                        ~dims w.a_map
                    in
                    match
                      Affine.pair_conflict ~left_range ~right_range:site_range
                        ~dup_left:(Affine.Loop_chain.mem w.a_loops)
                        ~dup_right:(fun s' -> List.mem site_dup s' ~equal:Indexing.equal_symbol)
                        ~pairs:[ (s, s) ]
                        ~left ~right
                    with
                    | Affine.Disjoint | Affine.Same_thread -> Ok ()
                    | Affine.Cross_thread witness ->
                        refuse_at
                          ("at cells its index does not separate from the site's: " ^ witness))
          else Ok ()
        in
        go (here :: inner) outer
  in
  go [] encl

(* Which axis of a store-back a range guard trims: the pad masks compare the site's own index term
   for one axis against that axis's unpadded dimension ([mask_cond] in
   [contract_tensorized_accumulator] builds exactly this form). Guards in any other shape are not
   understood and keep the fusion rejected. *)
let guard_axis ~dims ~(st_idcs : Indexing.Index_vec.t) cond : int option =
  Option.bind (range_guard_view cond) ~f:(fun (idx, bound) ->
      Indexing.Index_vec.findi st_idcs ~f:(fun ax site_idx ->
          Indexing.equal_axis_index idx site_idx && Float.equal bound (Float.of_int dims.(ax)))
      |> Option.map ~f:fst)

(* [env] holds every loop descended into, with its trip count, for the surplus-loop checks.
   [shifted] lists the descended loops starting above 0 (a [Partition]'s later segments,
   gh-ocannl-1733): [covers_bijectively]'s mixed radix assumes zero-based loops, so these are left
   out of the env it judges the cover over. A site indexed by one covers only the segment's part of
   the output and is refused; a site that does not mention it (the k-block loop of a k-split) is
   judged as usual. *)
let cover_env ~shifted env =
  List.filter env ~f:(fun (s, _) -> not (List.mem shifted s ~equal:Indexing.equal_symbol))

(* Identity is membership in the sets the contraction fills (gh-ocannl-1721): a pad-masked fragment,
   shared or not, is in [masked_fragments], an unmasked one in [simdgroup_fragments]. Neither its
   label (a display name a user tensor can share) nor [workgroup_shared] (which also holds staged
   operand tiles) says that a node is a fragment. *)
let is_epilogue_fragment ~target (opt : Low_level.optimized) frag =
  (not (Tn.equal frag target))
  && (Set.mem opt.simdgroup_fragments frag || Set.mem opt.masked_fragments frag)

(* --- Site 1: the lane-0 fragment store-back marked by [contract_tensorized_accumulator]. The
   epilogue becomes a sibling lane-0 statement re-iterating the store-back's tile loops (the same
   symbols — sibling transfer nests already share them), so the marked three-part region keeps its
   shape and the fragment recognizer renders the extra statement after the intrinsics. A pad-masked
   store-back (gh-ocannl-485: the contraction's transfers [If] out-of-range slots of the padded
   block away) is recognized through its guards, which are collected and re-imposed on the relocated
   tail — the tail then writes exactly the valid cells the store-back writes. --- *)
type fragment_storeback_site = {
  lane : Indexing.symbol;
  width : int;
  loops : (Indexing.symbol * int) list;
  guards : Low_level.scalar_t list;
  st_idcs : Indexing.Index_vec.t;
}

let match_fragment_storeback ~target (opt : Low_level.optimized) :
    Low_level.t -> fragment_storeback_site option = function
  | Low_level.For_loop { index = lane; from_ = 0; to_; axis = Workgroup; body; _ } -> (
      (* The lane-0 guard survives on real lane widths; on the CPU pipelines' width-1 lane the
         simplifier folds the vacuous [if lane == 0], leaving the bare transfer nest. *)
      let guarded =
        match body with
        | If { cond = cond, _; body } when Low_level.is_lane0_guard lane cond -> Some body
        | body when to_ = 0 -> Some body
        | _ -> None
      in
      let rec descend loops guards = function
        | Low_level.For_loop { index; from_ = 0; to_; axis = Serial; body; _ } ->
            descend ((index, to_ + 1) :: loops) guards body
        | If { cond = cond, _; body } -> descend loops (cond :: guards) body
        | Set { tn; idcs; llsc = Get (frag, _); _ }
          when Tn.equal tn target && is_epilogue_fragment ~target opt frag ->
            Some (List.rev loops, List.rev guards, idcs)
        | _ -> None
      in
      match Option.bind guarded ~f:(descend [] []) with
      | Some (loops, guards, st_idcs) -> Some { lane; width = to_ + 1; loops; guards; st_idcs }
      | None -> None)
  | _ -> None

(* --- Site 1b: the whole-K [Tile_mma] writing [target] directly (the unstaged tensorized pipelines,
   gh-ocannl-521): there is no store-back statement — the intrinsic block itself completes
   [target]'s m x n tile — so the epilogue becomes a sibling lane-0 nest over the tile at the
   accumulator's base indices, exactly the shape site 1 appends after a fragment store-back. --- *)
type wholek_tile_mma_site = {
  lane : Indexing.symbol;
  width : int;
  d_base : Indexing.Index_vec.t;
  m : int;
  n : int;
}

let match_wholek_tile_mma ~target : Low_level.t -> wholek_tile_mma_site option = function
  | Low_level.For_loop { index = lane; from_ = 0; to_; axis = Workgroup; body; _ } -> (
      match body with
      | Tile_mma { d = d, d_base; m; n; lane = l; _ }
        when Tn.equal d target && Indexing.equal_symbol l lane ->
          Some { lane; width = to_ + 1; d_base; m; n }
      | _ -> None)
  | _ -> None

type epilogue_fragment_site =
  | Fragment_storeback of fragment_storeback_site
  | Wholek_tile_mma of wholek_tile_mma_site

let recognize_epilogue_fragment_site ~target opt llc =
  match match_fragment_storeback ~target opt llc with
  | Some site -> Some (Fragment_storeback site)
  | None -> Option.map (match_wholek_tile_mma ~target llc) ~f:(fun site -> Wholek_tile_mma site)

let fuse_fragment_storeback ~target ~dims ~iprec ~tail ~shifted ~encl ~env
    (site : fragment_storeback_site) site_stmt : (Low_level.t, refusal) Result.t =
  let open Low_level in
  let open Result_syntax in
  let rank = Array.length dims in
  let env' = site.loops @ env in
  (* Exactly-once discipline: an enclosing loop that does not index the store-back re-executes the
     site per iteration with partial accumulations — the relocated tail must not run there (Codex P1
     on the gh-ocannl-493 re-land). Since [contract_tensorized_accumulator] contracts across the
     whole qualifying chain (gh-ocannl-501), a surplus loop here means a hand-built schedule left
     the store-back genuinely partial; the check stays as the safety net. *)
  let* () =
    result_list_iter env' ~f:(fun (s, e) ->
        if
          e > 1
          && not (Indexing.Index_vec.exists site.st_idcs ~f:(Indexing.axis_index_mentions_symbol s))
        then
          refuse_fuse_epilogue
            ("the fragment store-back executes once per iteration of enclosing loop "
           ^ Indexing.symbol_ident s
           ^ " which does not index it — the tail would read partial accumulations")
        else Ok ())
  in
  let guarded = Array.create ~len:rank false in
  let* () =
    result_list_iter site.guards ~f:(fun cond ->
        match guard_axis ~dims ~st_idcs:site.st_idcs cond with
        | Some ax ->
            guarded.(ax) <- true;
            Ok ()
        | None ->
            refuse_fuse_epilogue
              "the fragment store-back carries a guard that is not a per-axis range mask of the \
               output")
  in
  let* () =
    require_bijective_cover ~dims ~what:"fragment store-back tiles" ~guarded
      ~env:(cover_env ~shifted env') site.st_idcs
  in
  let* () =
    check_enclosing_dependence ~target ~dims ~what:"fragment store-back" ~encl
      ~site_loops:
        ((site.lane, 0, site.width - 1) :: List.map site.loops ~f:(fun (s, e) -> (s, 0, e - 1)))
      site.st_idcs
  in
  let* tail_init = subst_tail tail ~site_idcs:site.st_idcs in
  let tail_leaf =
    (* Re-impose the store-back's own range guards: the relocated tail writes exactly the valid
       cells the (padded) store-back writes. *)
    List.fold site.guards ~init:tail_init ~f:(fun body cond -> If { cond = (cond, iprec); body })
  in
  let body =
    List.fold_right site.loops ~init:tail_leaf ~f:(fun (s, e) body ->
        For_loop { index = s; from_ = 0; to_ = e - 1; body; axis = Serial })
  in
  Ok (Seq (site_stmt, lane0_loop ~iprec ~lane:site.lane ~width:site.width body))

let fuse_wholek_tile_mma ~target ~dims ~iprec ~tail ~shifted ~encl ~env
    (site : wholek_tile_mma_site) site_stmt : (Low_level.t, refusal) Result.t =
  let open Low_level in
  let open Result_syntax in
  let rank = Array.length dims in
  let* () =
    if Indexing.Index_vec.length site.d_base <> rank || rank < 2 then
      refuse_fuse_epilogue "the whole-K Tile_mma accumulator's rank does not match the output"
    else Ok ()
  in
  (* Exactly-once discipline, as for the fragment store-back: a surplus enclosing loop would re-run
     the intrinsic block (and hence the tail) per iteration. *)
  let* () =
    result_list_iter env ~f:(fun (s, e) ->
        if
          e > 1
          && not (Indexing.Index_vec.exists site.d_base ~f:(Indexing.axis_index_mentions_symbol s))
        then
          refuse_fuse_epilogue
            ("the Tile_mma block executes once per iteration of enclosing loop "
           ^ Indexing.symbol_ident s
           ^ " which does not index it — the tail would read partial accumulations")
        else Ok ())
  in
  let add_tile_symbol idx s =
    match add_symbol idx s with
    | Some idx -> Ok idx
    | None ->
        refuse_fuse_epilogue
          "the accumulator's base indices must be affine (no Concat, no flattened Sub_axis)"
  in
  (* Validate before minting [fi]/[fj] into the outer symbol stream: a refusal on base affineness,
     cover or enclosing dependence leaves the counter untouched (gh-ocannl-2834). Share the index
     builder so the proved and emitted geometries cannot drift apart. *)
  let mint_tile_site () =
    let fi = Indexing.get_symbol () in
    let fj = Indexing.get_symbol () in
    let* idx_m = add_tile_symbol (Indexing.Index_vec.get site.d_base (rank - 2)) fi in
    let site_idcs = Indexing.Index_vec.with_axis site.d_base (rank - 2) idx_m in
    let* idx_n = add_tile_symbol (Indexing.Index_vec.get site_idcs (rank - 1)) fj in
    let site_idcs = Indexing.Index_vec.with_axis site_idcs (rank - 1) idx_n in
    Ok (fi, fj, site_idcs)
  in
  let* () =
    Indexing.discarding_symbols (fun () ->
        let* fi, fj, site_idcs = mint_tile_site () in
        let env' = ((fi, site.m) :: (fj, site.n) :: env : (Indexing.symbol * int) list) in
        let* () =
          require_bijective_cover ~dims ~what:"Tile_mma tiles" ~env:(cover_env ~shifted env')
            site_idcs
        in
        check_enclosing_dependence ~target ~dims ~what:"Tile_mma block" ~encl
          ~site_loops:[ (site.lane, 0, site.width - 1); (fi, 0, site.m - 1); (fj, 0, site.n - 1) ]
          site_idcs)
  in
  let* fi, fj, site_idcs = mint_tile_site () in
  let* tail_body = subst_tail tail ~site_idcs in
  let body =
    For_loop
      {
        index = fi;
        from_ = 0;
        to_ = site.m - 1;
        axis = Serial;
        body = For_loop { index = fj; from_ = 0; to_ = site.n - 1; axis = Serial; body = tail_body };
      }
  in
  Ok (Seq (site_stmt, lane0_loop ~iprec ~lane:site.lane ~width:site.width body))

let rec fuse_at_fragment ~target ~dims ~iprec ~opt ~tail ~shifted ~encl ~env ~fused llc :
    (Low_level.t * bool, refusal) Result.t =
  let open Low_level in
  let open Result_syntax in
  if fused then
    (* Exactly-once, past the site: the relocated tail reads every output cell right after the
       site's store-back, so nothing that follows may write the accumulator again. A [Partition]ed
       block loop puts that second write in a later segment where no enclosing loop of extent > 1
       betrays it: a padded packed seed's k-block split with one full block (gh-ocannl-1670) leaves
       both segments single-trip, and its first segment's store-back holds the first k block's
       partial sum alone. *)
    if writes_target ~target llc then
      refuse_fuse_epilogue
        "the accumulator is written again after the fragment store-back the tail would follow (a \
         later segment of a partitioned loop) — the tail would read partial accumulations"
    else Ok (llc, true)
  else
    match llc with
    | Low_level.Seq (a, b) when writes_target ~target b ->
        (* The last site: a site inside [a] would be written again by [b], which the check above
           refuses, so only [b] is searched (gh-ocannl-1844: a batched k-split's last segment
           follows its first under the batch loop). *)
        let* b', fused =
          fuse_at_fragment ~target ~dims ~iprec ~opt ~tail ~shifted ~encl ~env ~fused:false b
        in
        Ok (Seq (a, b'), fused)
    | Seq (a, b) ->
        let* a', fused =
          fuse_at_fragment ~target ~dims ~iprec ~opt ~tail ~shifted ~encl ~env ~fused:false a
        in
        let* b', fused =
          fuse_at_fragment ~target ~dims ~iprec ~opt ~tail ~shifted ~encl ~env ~fused b
        in
        Ok (Seq (a', b'), fused)
    | For_loop fc -> (
        match recognize_epilogue_fragment_site ~target opt llc with
        | Some (Fragment_storeback site) ->
            let* s =
              fuse_fragment_storeback ~target ~dims ~iprec ~tail ~shifted ~encl ~env site llc
            in
            Ok (s, true)
        | Some (Wholek_tile_mma site) ->
            let* s = fuse_wholek_tile_mma ~target ~dims ~iprec ~tail ~shifted ~encl ~env site llc in
            Ok (s, true)
        | None -> (
            match fc.axis with
            | Workgroup | Workgroup_reduce -> Ok (llc, false)
            | _ when fc.from_ = 0 ->
                let* body, fused =
                  fuse_at_fragment ~target ~dims ~iprec ~opt ~tail ~shifted
                    ~encl:((fc.index, fc.from_, fc.to_, llc) :: encl)
                    ~env:((fc.index, fc.to_ + 1) :: env)
                    ~fused:false fc.body
                in
                Ok (For_loop { fc with body }, fused)
            (* A Serial loop starting above 0 — a [Partition]'s later segment, the last writer of a
               k-split (gh-ocannl-1733), batched or not (gh-ocannl-1844) — is judged too. An earlier
               segment's write of a later iteration of an enclosing loop would follow the site
               unseen by the textual written-again check: the dependence check over the enclosing
               loops proves it never touches the site's cells. *)
            | Serial when fc.from_ > 0 && fc.to_ >= fc.from_ ->
                let* body, fused =
                  fuse_at_fragment ~target ~dims ~iprec ~opt ~tail ~shifted:(fc.index :: shifted)
                    ~encl:((fc.index, fc.from_, fc.to_, llc) :: encl)
                    ~env:((fc.index, fc.to_ - fc.from_ + 1) :: env)
                    ~fused:false fc.body
                in
                Ok (For_loop { fc with body }, fused)
            | _ -> Ok (llc, false)))
    | other -> Ok (other, false)

(* --- Sites 2 and 3: the unique plain [Set] writing [target] — the [Privatize] tile store-back (all
   path loops appear in the write indices: fuse per-element after the store) or the direct
   accumulation nest (the outermost path loop absent from the write indices is the serial reduction
   loop: fuse right after it, re-binding the inner output loops). Unrecognized statements return
   [None] as non-candidates, though they may still write [target] (e.g. [Zero_out], [Scan_loop],
   opaque [Staged_compilation]); [fuse_at_plain_write] enforces at placement time both that no such
   write follows the chosen site textually and that every multi-trip enclosing loop separates the
   site from all [target] writes in its body ([check_enclosing_dependence], gh-ocannl-2951). --- *)
let rec find_plain_write ~target path guards llc :
    ((floop list * Low_level.scalar_t list * Indexing.Index_vec.t) option, refusal) Result.t =
  let open Result_syntax in
  match llc with
  | Low_level.Set { tn; idcs; _ } when Tn.equal tn target ->
      Ok (Some (List.rev path, List.rev guards, idcs))
  | (Set_dynamic { tn; _ } | Set_from_vec { tn; _ }) when Tn.equal tn target ->
      refuse_fuse_epilogue "dynamic or vector writes of the reduction output are unsupported"
  | Tile_mma { d = d, _; _ } when Tn.equal d target ->
      refuse_fuse_epilogue
        "the accumulator is a whole-K Tile_mma target; stage the reduction (split K) so it is \
         contracted to a fragment first"
  | Seq (a, b) -> (
      (* Right-to-left matches OCaml's tuple evaluation order on the pre-Result form. *)
      let* b_res = find_plain_write ~target path guards b in
      let* a_res = find_plain_write ~target path guards a in
      match (a_res, b_res) with
      | Some _, Some _ -> refuse_fuse_epilogue "multiple write sites of the reduction output"
      | (Some _ as res), None | None, (Some _ as res) -> Ok res
      | None, None -> Ok None)
  | For_loop { index; from_; to_; body; axis } ->
      find_plain_write ~target ({ index; from_; to_; body = Noop; axis } :: path) guards body
  | If { cond = cond, _; body } -> (
      if not (writes_tn target body) then Ok None
      else
        match range_guard_view cond with
        (* A pad mask (gh-ocannl-485, gh-ocannl-730: the padded GPU block-tiling pipeline's
           [Privatize] store-back, gh-ocannl-1325) is a range guard judged per axis below, in
           [guard_axis]'s form. *)
        | Some _ -> find_plain_write ~target path (cond :: guards) body
        | None -> refuse_fuse_epilogue "guarded writes of the reduction output are unsupported")
  | _ -> Ok None

let fuse_at_plain_write ~target ~dims ~tail red_stmt : (Low_level.t, refusal) Result.t =
  let open Low_level in
  let open Result_syntax in
  let rank = Array.length dims in
  let* found = find_plain_write ~target [] [] red_stmt in
  match found with
  | None ->
      refuse_fuse_epilogue
        (Stdlib.Format.asprintf "no plain write site of %a found" Tn.Debug_name.pp
           (Tn.debug_name target))
  | Some (path, guards, w_idcs) -> (
      let needed s = Indexing.Index_vec.exists w_idcs ~f:(Indexing.axis_index_mentions_symbol s) in
      let rec split_path above = function
        | [] -> Ok (`Leaf (List.rev above))
        | (fc : floop) :: below when needed fc.index ->
            (* A [Workgroup] loop is a thread coordinate like [Grid] a block one: the tail relocates
               per element after the thread's own store of that element, reading only what that
               store wrote (gh-ocannl-1325: the GPU block-tiling pipeline's [Privatize] store-back
               sits under its register split's [Workgroup] loops). *)
            let* () =
              match fc.axis with
              | Serial | Grid | Workgroup -> Ok ()
              | _ ->
                  refuse_fuse_epilogue
                    ("output loop " ^ Indexing.symbol_ident fc.index
                   ^ " on the write path must be Serial, Grid or Workgroup")
            in
            let* () =
              if fc.from_ <> 0 then refuse_fuse_epilogue "write-path loops must start at 0"
              else Ok ()
            in
            split_path (fc :: above) below
        | (fc : floop) :: below ->
            if not (equal_axis_type fc.axis Serial) then
              refuse_fuse_epilogue
                ("reduction loop " ^ Indexing.symbol_ident fc.index ^ " must be Serial")
            else Ok (`After (List.rev above, fc, below))
      in
      let env_of loops =
        List.map loops ~f:(fun (fc : floop) -> (fc.index, fc.to_ - fc.from_ + 1))
      in
      let place_at_last_write ~what ~allow_if ~at_site ~site_loops ~epilogue above llc =
        (* Descend toward the rightmost [target]-writing subtree (mirroring [fuse_at_fragment])
           along the validated [above] loop spine, never falling back to an earlier sibling once a
           later one writes [target]. Collect each descended [For_loop] statement into [encl] so
           [check_enclosing_dependence] inspects the true enclosing statements at the chosen
           occurrence rather than discovery's stub [path] (gh-ocannl-2951). If the rightmost writing
           subtree holds no eligible site at the expected spine position, refuse rather than placing
           the tail ahead of a later write. *)
        let rec go encl above llc =
          match (above, llc) with
          | _, Seq (a, b) ->
              if writes_target ~target b then
                let* b' = go encl above b in
                Ok (Seq (a, b'))
              else
                let* a' = go encl above a in
                Ok (Seq (a', b))
          | _, If ({ body; _ } as i) when allow_if ->
              let* body = go encl above body in
              Ok (If { i with body })
          | (a : floop) :: rest, For_loop fc
            when Indexing.equal_symbol fc.index a.index
                 && fc.from_ = a.from_ && fc.to_ = a.to_ && equal_axis_type fc.axis a.axis ->
              let encl = (fc.index, fc.from_, fc.to_, llc) :: encl in
              let* body = go encl rest fc.body in
              Ok (For_loop { fc with body })
          | [], stmt when at_site stmt ->
              let* () = check_enclosing_dependence ~target ~dims ~what ~encl ~site_loops w_idcs in
              Ok (Seq (stmt, epilogue))
          | _ ->
              refuse_fuse_epilogue
                "the reduction output is written again after the site the tail would follow — the \
                 tail would read stale values"
        in
        go [] above llc
      in
      let* split = split_path [] path in
      match split with
      | `Leaf above ->
          let guarded = Array.create ~len:rank false in
          let* () =
            result_list_iter guards ~f:(fun cond ->
                match guard_axis ~dims ~st_idcs:w_idcs cond with
                | Some ax ->
                    guarded.(ax) <- true;
                    Ok ()
                | None ->
                    refuse_fuse_epilogue "guarded writes of the reduction output are unsupported")
          in
          (* The relocated tail lands inside the guards, beside the store it follows, so it writes
             exactly the cells the store-back writes. *)
          let* () =
            require_bijective_cover ~dims ~what:"store-back writes" ~guarded ~env:(env_of above)
              w_idcs
          in
          let* epilogue = subst_tail tail ~site_idcs:w_idcs in
          place_at_last_write ~what:"store-back write" ~allow_if:true
            ~at_site:(function Set { tn; _ } -> Tn.equal tn target | _ -> false)
            ~site_loops:[] ~epilogue above red_stmt
      | `After (above, red_loop, below) ->
          let* () =
            if not (List.is_empty guards) then
              refuse_fuse_epilogue "guarded writes of the reduction output are unsupported"
            else Ok ()
          in
          let rebuild = List.filter below ~f:(fun (fc : floop) -> needed fc.index) in
          let* () =
            result_list_iter rebuild ~f:(fun (fc : floop) ->
                if not (equal_axis_type fc.axis Serial) then
                  refuse_fuse_epilogue
                    ("inner output loop " ^ Indexing.symbol_ident fc.index
                   ^ " below the reduction loop must be Serial")
                else if fc.from_ <> 0 then refuse_fuse_epilogue "write-path loops must start at 0"
                else Ok ())
          in
          let env = env_of above @ env_of rebuild in
          let* () = require_bijective_cover ~dims ~what:"accumulation writes" ~env w_idcs in
          let* tail_init = subst_tail tail ~site_idcs:w_idcs in
          let epilogue =
            List.fold_right rebuild ~init:tail_init ~f:(fun (fc : floop) body ->
                For_loop { index = fc.index; from_ = 0; to_ = fc.to_; body; axis = Serial })
          in
          let site_loops = List.map rebuild ~f:(fun (fc : floop) -> (fc.index, 0, fc.to_)) in
          place_at_last_write ~what:"reduction loop" ~allow_if:false
            ~at_site:(function
              | For_loop fc ->
                  Indexing.equal_symbol fc.index red_loop.index
                  && equal_axis_type fc.axis Serial && writes_tn target fc.body
              | _ -> false)
            ~site_loops ~epilogue above red_stmt)

(** Epilogue fusion (gh-ocannl-486); contract in schedule.mli. Sites are tried in order: the lane-0
    fragment store-back synthesized by [contract_tensorized_accumulator] (site 1; the extended
    region stays structurally recognizable by [C_syntax.try_mma_fragment_scope], which renders the
    extra statements after the backend's intrinsic block), the whole-K [Tile_mma] (site 1b), then
    the unique plain write of [target]: the [Privatize] tile store-back, where the tail goes
    per-element right after the final write, inside its pad masks and under any [Grid]/[Workgroup]
    thread loops (the GPU block-tiling pipeline's register-tiled store, gh-ocannl-1325), or the
    plain accumulation nest.

    The checks themselves (what "elementwise" admits, the tail's operands, the exactly-once cover at
    every site, buffer aliasing left unanalyzed) are stated in schedule.mli's contract, their one
    owner. Implementation notes: a Serial loop starting above 0 (a [Partition]'s later segment) is
    descended, its trip count counted for the surplus check. The dependence check (gh-ocannl-1844)
    reads [target]'s writes from [affine_relations] (scalar-scope bodies and [Tile_mma] fallbacks
    included). The plain-write sites' scanners do not look inside scope bodies, hence the purity
    refusal first (gh-ocannl-2266). The store-back of [target] is kept (v1) because [target] may be
    observable; eliding it is a separate dead-store concern. *)
let apply_fuse_epilogue ~target ~shared (opt : Low_level.optimized) :
    (Low_level.optimized, refusal) Result.t =
  let open Low_level in
  let open Result_syntax in
  (* gh-ocannl-2266: the write inventory below is complete only over pure scope bodies (see the
     scanners' comment), so purity is checked first, before anything reads a write. *)
  let* () =
    result_option_iter (scope_purity_violation opt.llc) ~f:(fun msg ->
        refuse_fuse_epilogue
          ("the routine holds an impure scope body (gh-ocannl-584), which this op's \
            statement-level scanners do not look inside: " ^ msg))
  in
  (* Earlier ops in the same schedule leave constructed-then-folded guards ([Split] remainders,
     [Stage] edge guards) that [apply]'s trailing simplify has not erased yet; fold them now so the
     recognition below sees the guard-free structure it targets (transforms fold their own guards,
     schedule-ir-optops §2). Static-index extents are not needed: the relevant guards compare
     schedule-minted affine forms against loop extents. *)
  let opt = { opt with llc = simplify_llc [] opt.llc } in
  let dims = Lazy.force target.Tn.dims in
  (* --- Statement-level layout: the last top-level statement writing [target] (the reduction), the
     tail immediately after it. --- *)
  let stmts = flat_lines [ opt.llc ] in
  let is_real s = match classify_statement s with Benign -> false | _ -> true in
  let writer_idcs =
    List.filter_mapi stmts ~f:(fun i s -> if is_real s && writes_tn target s then Some i else None)
  in
  let* r =
    match List.last writer_idcs with
    | None ->
        refuse_fuse_epilogue
          (Stdlib.Format.asprintf "%a is never written in this routine" Tn.Debug_name.pp
             (Tn.debug_name target))
    | Some r -> Ok r
  in
  let red_stmt = List.nth_exn stmts r in
  let* () =
    match red_stmt with
    | Zero_out _ ->
        refuse_fuse_epilogue
          (Stdlib.Format.asprintf "the last write of %a is a whole-node Zero_out" Tn.Debug_name.pp
             (Tn.debug_name target))
    | _ -> Ok ()
  in
  let* t_idx =
    match List.findi stmts ~f:(fun i s -> i > r && is_real s) with
    | Some (i, _) -> Ok i
    | None ->
        refuse_fuse_epilogue
          (Stdlib.Format.asprintf "no statement follows the reduction over %a" Tn.Debug_name.pp
             (Tn.debug_name target))
  in
  let tail_stmt = List.nth_exn stmts t_idx in
  let* () =
    result_list_iteri stmts ~f:(fun i s ->
        (* Fusion also counts merge-buffer reads, which name the node but access a separate
           buffer. *)
        if i > t_idx && code_mentions_tn ~merge_buffer:true target s then
          refuse_fuse_epilogue
            (Stdlib.Format.asprintf
               "the tail is not the sole consumer: a later statement mentions %a" Tn.Debug_name.pp
               (Tn.debug_name target))
        else Ok ())
  in
  let* tail = parse_epilogue_tail ~target ~dims ~red_stmt tail_stmt in
  let iprec = Ops.index_prec () in
  let* red_stmt', fused_at_fragment =
    fuse_at_fragment ~target ~dims ~iprec ~opt ~tail ~shifted:[] ~encl:[] ~env:[] ~fused:false
      red_stmt
  in
  let* red_stmt' =
    if fused_at_fragment then Ok red_stmt' else fuse_at_plain_write ~target ~dims ~tail red_stmt
  in
  let llc =
    unflat_lines
      (List.filter_mapi stmts ~f:(fun i s ->
           if i = t_idx then None else if i = r then Some red_stmt' else Some s))
  in
  let opt = { opt with llc } in
  if not shared then Ok opt
  else if not fused_at_fragment then
    refuse_fuse_epilogue
      "shared accumulator placement requires the fragment store-back site (apply after Tensorize's \
       contraction)"
  else if
    (* GPU quality knob: the fused tail is often [target]'s last consumer, so placement makes
       [target] routine-local — a per-thread array the fragment hooks cannot [simdgroup_load] from.
       Place it in workgroup-shared memory instead (like [Stage]'s shared tiles), so the intrinsic
       fragment path fires against threadgroup memory. Nodes already settled on-device are left
       alone (device pointers are loadable as-is). CPU backends reject shared placement, so CPU
       schedules must not set [shared]. *)
    settled_on_device opt.optimize_ctx.placements target
  then Ok opt
  else (
    Tn.Placements.update opt.optimize_ctx.placements target Tn.Local
      (Site "486:epilogue-workgroup-shared");
    Ok { opt with workgroup_shared = Set.add opt.workgroup_shared target })

let fuse_epilogue_result ~target opt =
  Result.map_error
    (apply_fuse_epilogue ~target ~shared:false opt)
    ~f:Schedule_outcome.detail_of_cause

let fuse_epilogue_witness ~target opt =
  Indexing.discarding_symbols (fun () ->
      match fuse_epilogue_result ~target opt with Ok _ -> None | Error why -> Some why)

let can_fuse_epilogue ~target opt = Option.is_none (fuse_epilogue_witness ~target opt)

(** {2 The online-softmax block fold on matrix units (gh-ocannl-1003)}

    [Online_softmax]'s fold (under [online_softmax_block]) leaves one scan per query row over the
    key blocks, with a per-row score tile [S[B]] and output numerator [U[d_v]] the scan body updates
    in place. Its two contractions -- the block's scores [q . k] and the value update [P . V] -- are
    each a row's slice of a block matmul, which only the query rows TOGETHER form, and a scan body
    is out of [Tensorize]'s reach (the scan is opaque to [rewrite_loop]). {!apply_fold_mma}
    therefore rewrites the fold whole: the query row loop is split by the SIMD width, its inner part
    becomes the [Workgroup] lane loop -- one lane per query row, each running its row's scan in
    lockstep with the others, the carried [(m, l)] per-lane scalars -- the tiles gain the block's
    rows and move to workgroup-shared memory ([S[W, B]], [U[W, d_v]]), and in the body the score
    slice becomes a per-row zeroing, a barrier, one [Tile_mma] [S += q . k^T] over the block, a
    barrier and the per-row scale/mask chain; the value update becomes a barrier, one [Tile_mma]
    [U += P . V_blk] (the store/reload path: [U] is loaded, updated and stored per key block) and a
    barrier. Everything else stays per-row. The other row loops become [Grid] loops.

    GPU-only: a [Workgroup] loop enclosing barriers has no serial rendering (cc would run lane 0's
    whole scan before lane 1's while each [Tile_mma] reads every lane's row). The preset emits it
    only for a kernel holding the fold alone, with the query count a multiple of the width, no key
    tail (a guard around a barrier is divergent), f32 throughout (the probabilities are newly
    computed f32 data: never narrowed to tensorize) and block extents the backend's f32 intrinsic
    tile divides; a [Tile_mma] the renderer then declines takes its lane-0 scalar fallback, which
    stays correct under the bracketing barriers. *)

let ( let* ) x f = Option.bind x ~f

type fold_site = {
  fs_rows : floop list;  (** The perfectly nested row loops, outermost first. *)
  fs_query : Indexing.symbol;  (** The query row loop: the lanes. *)
  fs_s : Tn.t;  (** The per-row score tile. *)
  fs_u : Tn.t;  (** The per-row numerator tile. *)
  fs_body : Low_level.t list;  (** The row body: the tiles' inits, then the scan. *)
}

(* The two product operands of an accumulation into [tn] at [idcs], in either the FMA or the plain
   add form. *)
let accumulated_product ~tn ~idcs (llsc : Low_level.scalar_t) =
  let open Low_level in
  let is_acc = function
    | Get (tn', idcs') -> Tn.equal tn tn' && Indexing.Index_vec.equal idcs idcs'
    | _ -> false
  in
  let read = function Get (tn, idcs) -> Some (tn, idcs) | _ -> None in
  let* x, y =
    match llsc with
    | Ternop (Ops.FMA, (x, _), (y, _), (acc, _)) when is_acc acc -> Some (x, y)
    | Binop (Ops.Add, (acc, _), (Binop (Ops.Mul, (x, _), (y, _)), _)) when is_acc acc -> Some (x, y)
    | Binop (Ops.Add, (Binop (Ops.Mul, (x, _), (y, _)), _), (acc, _)) when is_acc acc -> Some (x, y)
    | _ -> None
  in
  Option.both (read x) (read y)

let mentions_sym sym idcs =
  Indexing.Index_vec.exists idcs ~f:(Indexing.axis_index_mentions_symbol sym)

(* The score nest of the fold's scan body: [for j { S[j] := 0; for d { S[j] += x * y }; S[j] :=
   chain }], with its pieces. *)
let fold_score_nest ~s_tile (stmt : Low_level.t) =
  let open Low_level in
  match stmt with
  | For_loop { index = j; from_ = 0; to_; body; axis = Serial } -> (
      let at = Indexing.Index_vec.singleton (Indexing.Iterator j) in
      let is_cell tn idcs = Tn.equal tn s_tile && Indexing.Index_vec.equal idcs at in
      match nonempty_stmts body with
      | [
       Set { tn = z; idcs = zi; llsc = Constant 0.; _ };
       For_loop { index = d; from_ = 0; to_ = d_to; body = acc; axis = Serial };
       Set { tn = c; idcs = ci; llsc = chain; _ };
      ]
        when is_cell z zi && is_cell c ci -> (
          match nonempty_stmts acc with
          | [ Set { tn; idcs; llsc; _ } ] when is_cell tn idcs ->
              let* x, y = accumulated_product ~tn ~idcs llsc in
              Some (j, to_, d, d_to, x, y, chain)
          | _ -> None)
      | _ -> None)
  | _ -> None

(* The value nest: [for e { for j { U[e] += S[j] * v } }]. *)
let fold_value_nest ~s_tile ~u_tile (stmt : Low_level.t) =
  let open Low_level in
  match stmt with
  | For_loop { index = e; from_ = 0; to_ = e_to; body; axis = Serial } -> (
      let u_at = Indexing.Index_vec.singleton (Indexing.Iterator e) in
      match nonempty_stmts body with
      | [ For_loop { index = j; from_ = 0; to_ = j_to; body; axis = Serial } ] -> (
          match nonempty_stmts body with
          | [ Set { tn; idcs; llsc; _ } ]
            when Tn.equal tn u_tile && Indexing.Index_vec.equal idcs u_at -> (
              let* x, y = accumulated_product ~tn ~idcs:u_at llsc in
              let s_at = Indexing.Index_vec.singleton (Indexing.Iterator j) in
              let is_p (tn, idcs) = Tn.equal tn s_tile && Indexing.Index_vec.equal idcs s_at in
              match (is_p x, is_p y) with
              | true, false -> Some (e, e_to, j, j_to, y)
              | false, true -> Some (e, e_to, j, j_to, x)
              | _ -> None)
          | _ -> None)
      | _ -> None)
  | _ -> None

(* The fold nest a top-level statement is, if it is one. *)
let find_fold_site (stmt : Low_level.t) : fold_site option =
  let open Low_level in
  let rec descend rows = function
    | For_loop ({ axis = Serial; from_ = 0; _ } as fc) -> (
        let fl =
          { index = fc.index; from_ = fc.from_; to_ = fc.to_; body = fc.body; axis = fc.axis }
        in
        match nonempty_stmts fc.body with
        | [ (For_loop _ as inner) ] -> descend (fl :: rows) inner
        | body -> Some (List.rev (fl :: rows), body))
    | _ -> None
  in
  let* rows, body = descend [] stmt in
  let init_of = function
    | For_loop { index; from_ = 0; body; axis = Serial; _ } -> (
        match nonempty_stmts body with
        | [ Set { tn; idcs; llsc = Constant 0.; _ } ]
          when Indexing.Index_vec.equal idcs
                 (Indexing.Index_vec.singleton (Indexing.Iterator index)) ->
            Option.map (Online_softmax.fold_tile_role tn) ~f:(fun role -> (role, tn))
        | _ -> None)
    | _ -> None
  in
  match body with
  | [ i1; i2; (Scan_loop sc as _scan) ] ->
      let* r1 = init_of i1 in
      let* r2 = init_of i2 in
      let* s_tile, u_tile =
        match (r1, r2) with
        | (`Numerator, u), (`Scores, s) | (`Scores, s), (`Numerator, u) -> Some (s, u)
        | _ -> None
      in
      let stmts = nonempty_stmts sc.body in
      let* _, _, _, _, x, y, _ = List.find_map stmts ~f:(fold_score_nest ~s_tile) in
      (* The query row: the loop exactly one score operand indexes -- the one not reading the key
         block. *)
      let q_op, k_op =
        if mentions_sym sc.index (snd y) && not (mentions_sym sc.index (snd x)) then (x, y)
        else (y, x)
      in
      let* () =
        Option.some_if
          (mentions_sym sc.index (snd k_op) && not (mentions_sym sc.index (snd q_op)))
          ()
      in
      let* query =
        match
          List.filter rows ~f:(fun r ->
              mentions_sym r.index (snd q_op) && not (mentions_sym r.index (snd k_op)))
        with
        | [ r ] -> Some r.index
        | _ -> None
      in
      let* () =
        Option.some_if
          (List.exists stmts ~f:(fun s -> Option.is_some (fold_value_nest ~s_tile ~u_tile s)))
          ()
      in
      Some { fs_rows = rows; fs_query = query; fs_s = s_tile; fs_u = u_tile; fs_body = body }
  | _ -> None

(* Read-only check matching {!retile}'s statement-form refusal: called in {!fold_mma_plan} before
   any tile is minted (gh-ocannl-2852). *)
let rec check_retileable (llc : Low_level.t) : (unit, refusal) Result.t =
  let open Low_level in
  match llc with
  | Zero_out _ | Set_dynamic _ | Set_from_vec _ | Tile_mma _ ->
      refuse "Schedule.Fold_mma: unexpected statement in the fold's row body"
  | _ -> fold_stmt_children_result ~stmt:check_retileable ~scalar:check_retileable_scalar llc

and check_retileable_scalar (s : Low_level.scalar_t) : (unit, refusal) Result.t =
  fold_scalar_children_result ~stmt:check_retileable ~scalar:check_retileable_scalar s

(* [llc] with every access to [tile] (rank 1) redirected to [tile'] (rank 2) at row [lane].
   {!fold_mma_plan} already rejected any statement form this rewrite cannot carry. *)
let rec retile ~pairs (llc : Low_level.t) : Low_level.t =
  let open Low_level in
  let target tn idcs =
    match List.Assoc.find pairs tn ~equal:Tn.equal with
    | Some (tile', lane) ->
        ( tile',
          Indexing.Index_vec.append (Indexing.Index_vec.singleton (Indexing.Iterator lane)) idcs )
    | None -> (tn, idcs)
  in
  let rec rd (r : read) : read =
    match r with
    | Read_get (tn, idcs) ->
        let tn, idcs = target tn idcs in
        Read_get (tn, idcs)
    | _ -> map_read_children ~stmt:(retile ~pairs) ~scalar:sc ~read:rd r
  and sc (s : scalar_t) : scalar_t =
    match s with
    | Get (tn, idcs) ->
        let tn, idcs = target tn idcs in
        Get (tn, idcs)
    | _ -> map_scalar_children ~stmt:(retile ~pairs) ~scalar:sc ~read:rd s
  in
  match llc with
  | Set s ->
      let tn, idcs = target s.tn s.idcs in
      map_stmt_children ~stmt:(retile ~pairs) ~scalar:sc (Set { s with tn; idcs })
  | Zero_out _ | Set_dynamic _ | Set_from_vec _ | Tile_mma _ ->
      (* invariant: [fold_mma_plan] rejects these statement forms via [check_retileable] before
         [fold_mma_rewrite] runs. *)
      invalid_arg "Schedule.fold_mma_rewrite: unexpected statement past fold_mma_plan"
  | _ -> map_stmt_children ~stmt:(retile ~pairs) ~scalar:sc llc

type fold_mma_tile_ref = Fold_score_tile | Fold_value_tile | Fold_existing of Tn.t

type fold_mma_contraction = {
  fmc_swapped : bool;
  fmc_ta : bool;
  fmc_tb : bool;
  fmc_ldd : int;
  fmc_lda : int;
  fmc_ldb : int;
}

type fold_mma_scan_stmt =
  | Fold_score of {
      fms_j : Indexing.symbol;
      fms_j_to : int;
      fms_d : Indexing.symbol;
      fms_d_to : int;
      fms_x : Tn.t * Indexing.Index_vec.t;
      fms_y : Tn.t * Indexing.Index_vec.t;
      fms_chain : Low_level.scalar_t;
      fms_mma : fold_mma_contraction;
    }
  | Fold_value of {
      fmv_e : Indexing.symbol;
      fmv_e_to : int;
      fmv_j : Indexing.symbol;
      fmv_j_to : int;
      fmv_v : Tn.t * Indexing.Index_vec.t;
      fmv_mma : fold_mma_contraction;
    }
  | Fold_plain of Low_level.t

type fold_mma_body_item =
  | Fold_scan of {
      fmsc_index : Indexing.symbol;
      fmsc_from : int;
      fmsc_to : int;
      fmsc_direction : Low_level.scan_direction;
      fmsc_carried : Low_level.carried list;
      fmsc_body : fold_mma_scan_stmt list;
    }
  | Fold_row_stmt of Low_level.t

type fold_mma_plan = {
  fmp_site : fold_site;
  fmp_sq : int;
  fmp_bk : int;
  fmp_dv : int;
  fmp_body : fold_mma_body_item list;
}

(* Shared operand-index substitution for [Fold_mma]'s score and value contractions so
   {!fold_mma_plan} and {!fold_mma_rewrite} index every operand by the exact same rules. *)
let fold_sub_syms subs idx =
  List.fold subs ~init:idx ~f:(fun idx (sym, by) -> subst_axis_index ~sym ~by idx)

let fold_iter s = { terms = [ (1, s) ]; offset = 0 }
let fold_row_of ~width ~block s = { terms = [ (width, block); (1, s) ]; offset = 0 }

let fold_score_operands ~query ~block ~width ~j ~d ~x ~y ~i' ~j' ~k' =
  let subs = [ (query, fold_row_of ~width ~block i'); (j, fold_iter j'); (d, fold_iter k') ] in
  let sub (node, idcs) = (node, Indexing.Index_vec.map idcs ~f:(fold_sub_syms subs)) in
  (sub x, sub y)

let fold_value_operands ~query ~block ~width ~e ~j ~score_tile ~v ~i' ~e' ~k' =
  let subs = [ (query, fold_row_of ~width ~block i'); (e, fold_iter e'); (j, fold_iter k') ] in
  let x = (score_tile, Indexing.Index_vec.of_list [ Indexing.Iterator i'; Indexing.Iterator k' ]) in
  let y = (fst v, Indexing.Index_vec.map (snd v) ~f:(fold_sub_syms subs)) in
  (x, y)

(* Every refusal of [Fold_mma], and nothing minted (gh-ocannl-2852): validates the site, query
   divisibility, every retiled statement and every contraction's [Tile_mma] operand discipline
   (through {!resolve_mma_operands}, without placing tiles or consuming tile/symbol ids). *)
let fold_mma_plan ~query ~block ~width (opt : Low_level.optimized) :
    (fold_mma_plan, refusal) Result.t =
  let open Low_level in
  let open Result_syntax in
  let fail msg = refuse ("Schedule.Fold_mma: " ^ msg) in
  let stmts = nonempty_stmts opt.llc in
  let* site =
    match
      List.filter_map stmts ~f:(fun stmt ->
          Option.filter (find_fold_site stmt) ~f:(fun s -> Indexing.equal_symbol s.fs_query query))
    with
    | [ site ] -> Ok site
    | [] -> fail ("no online-softmax block fold with query loop " ^ Indexing.symbol_ident query)
    | _ -> fail "more than one fold over one query loop"
  in
  let q_loop = List.find_exn site.fs_rows ~f:(fun r -> Indexing.equal_symbol r.index query) in
  let sq = q_loop.to_ + 1 in
  let* () =
    if width <= 0 || sq % width <> 0 then
      fail (Printf.sprintf "the query count %d is not a multiple of the width %d" sq width)
    else Ok ()
  in
  let dims tn = Lazy.force tn.Tn.dims in
  let bk = (dims site.fs_s).(0) and dv = (dims site.fs_u).(0) in
  let ref_dims = function
    | Fold_score_tile -> [| width; bk |]
    | Fold_value_tile -> [| width; dv |]
    | Fold_existing tn -> dims tn
  in
  let prospective_tile_name (like : Tn.t) =
    Stdlib.Format.asprintf "%a"
      (Tn.pp_label_name_of ~namespace:tile_namespace ~id:0)
      (Tn.Label.cons "shared" like.Tn.label)
  in
  let show_ref (node, idcs) =
    let d = ref_dims node in
    let label =
      match node with
      | Fold_score_tile -> prospective_tile_name site.fs_s
      | Fold_value_tile -> prospective_tile_name site.fs_u
      | Fold_existing tn -> Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name tn)
    in
    label ^ ":"
    ^ Sexp.to_string ([%sexp_of: int array] d)
    ^ "["
    ^ String.concat ~sep:", "
        (Indexing.Index_vec.to_list idcs
        |> List.map ~f:(fun idx -> Sexp.to_string (Indexing.sexp_of_axis_index idx)))
    ^ "]"
  in
  let plan_contraction ~i' ~j' ~k' ~d_ref ~x_op ~y_op =
    let at = Indexing.Index_vec.of_list [ Indexing.Iterator i'; Indexing.Iterator j' ] in
    let* r =
      match
        resolve_mma_operands ~dims:ref_dims ~i:i' ~j:j' ~k:k' ~d:(d_ref, at) ~x:x_op ~y:y_op
      with
      | Ok r -> Ok r
      | Error `Sub_axis ->
          refuse
            "Schedule.Tensorize: a flattened (Sub_axis) micro-kernel access is unsupported (v1)"
      | Error (`Bad_acc acc) ->
          let acc_label =
            match acc with
            | Fold_score_tile -> prospective_tile_name site.fs_s
            | Fold_value_tile -> prospective_tile_name site.fs_u
            | Fold_existing tn -> Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name tn)
          in
          refuse
            ("Schedule.Tensorize: accumulator " ^ acc_label
           ^ " must be indexed [..., i, ..., j] with [j] on its last axis (unit coefficients)")
      | Error `Bad_operands ->
          refuse
            ("Schedule.Tensorize: operands of the product must be indexed [..., i, ..., k] (or \
              transposed [..., k, ..., i]) and [..., k, ..., j] (or transposed [..., j, ..., k]) \
              with the second role symbol on the last axis (unit coefficients); with i="
           ^ Indexing.symbol_ident i' ^ " j=" ^ Indexing.symbol_ident j' ^ " k="
           ^ Indexing.symbol_ident k' ^ " the operands are " ^ show_ref x_op ^ ", " ^ show_ref y_op
            )
    in
    Ok
      {
        fmc_swapped = r.mma_swapped;
        fmc_ta = r.mma_ta;
        fmc_tb = r.mma_tb;
        fmc_ldd = r.mma_d_ld;
        fmc_lda = r.mma_a_ld;
        fmc_ldb = r.mma_b_ld;
      }
  in
  (* One discarded-symbol scope over the whole body walk reproduces {!fold_mma_rewrite}'s exact
     symbol allocation order (5 symbols per score nest, 3 per value nest) so refusal diagnostics
     keep their original symbol numbers while leaking zero symbol ids. *)
  let plan_scan_stmt (stmt : t) : (fold_mma_scan_stmt, refusal) Result.t =
    match
      ( fold_score_nest ~s_tile:site.fs_s stmt,
        fold_value_nest ~s_tile:site.fs_s ~u_tile:site.fs_u stmt )
    with
    | Some (j, j_to, d, d_to, (x_tn, x_idcs), (y_tn, y_idcs), chain), _ ->
        let i' = Indexing.get_symbol () in
        let j' = Indexing.get_symbol () in
        let k' = Indexing.get_symbol () in
        ignore (Indexing.get_symbol () : Indexing.symbol);
        ignore (Indexing.get_symbol () : Indexing.symbol);
        let* () = check_retileable_scalar chain in
        let x_op, y_op =
          fold_score_operands ~query ~block ~width ~j ~d ~x:(Fold_existing x_tn, x_idcs)
            ~y:(Fold_existing y_tn, y_idcs) ~i' ~j' ~k'
        in
        let* fms_mma = plan_contraction ~i' ~j' ~k' ~d_ref:Fold_score_tile ~x_op ~y_op in
        Ok
          (Fold_score
             {
               fms_j = j;
               fms_j_to = j_to;
               fms_d = d;
               fms_d_to = d_to;
               fms_x = (x_tn, x_idcs);
               fms_y = (y_tn, y_idcs);
               fms_chain = chain;
               fms_mma;
             })
    | None, Some (e, e_to, j, j_to, (v_tn, v_idcs)) ->
        let i' = Indexing.get_symbol () in
        let e' = Indexing.get_symbol () in
        let k' = Indexing.get_symbol () in
        let x_op, y_op =
          fold_value_operands ~query ~block ~width ~e ~j ~score_tile:Fold_score_tile
            ~v:(Fold_existing v_tn, v_idcs) ~i' ~e' ~k'
        in
        let* fmv_mma = plan_contraction ~i' ~j':e' ~k' ~d_ref:Fold_value_tile ~x_op ~y_op in
        Ok
          (Fold_value
             {
               fmv_e = e;
               fmv_e_to = e_to;
               fmv_j = j;
               fmv_j_to = j_to;
               fmv_v = (v_tn, v_idcs);
               fmv_mma;
             })
    | None, None ->
        let* () = check_retileable stmt in
        Ok (Fold_plain stmt)
  in
  let* fmp_body =
    Indexing.discarding_symbols (fun () ->
        result_list_map site.fs_body ~f:(function
          | Scan_loop sc ->
              let* fmsc_body = result_list_map (nonempty_stmts sc.body) ~f:plan_scan_stmt in
              Ok
                (Fold_scan
                   {
                     fmsc_index = sc.index;
                     fmsc_from = sc.from_;
                     fmsc_to = sc.to_;
                     fmsc_direction = sc.direction;
                     fmsc_carried = sc.carried;
                     fmsc_body;
                   })
          | stmt ->
              let* () = check_retileable stmt in
              Ok (Fold_row_stmt stmt)))
  in
  Ok { fmp_site = site; fmp_sq = sq; fmp_bk = bk; fmp_dv = dv; fmp_body }

(* [Fold_mma]'s rewrite: mint the two workgroup-shared tiles, emit each planned [Tile_mma] between
   barriers and retile the remaining row statements. Refuses nothing: {!fold_mma_plan} judged the
   op. *)
let fold_mma_rewrite ~query ~lane ~block ~width ~(tile_site : Tn.provenance)
    (opt : Low_level.optimized) (plan : fold_mma_plan) : (Low_level.optimized, refusal) Result.t =
  let open Low_level in
  let open Result_syntax in
  let site = plan.fmp_site in
  let traced_store = ref opt.traced_store in
  let mint ~label ~like d =
    let tile = new_tile (Tn.Specified (Lazy.force like.Tn.storage_prec)) ~label ~owner:like d in
    traced_store := place_local_tile opt !traced_store tile tile_site;
    tile
  in
  let s2 = mint ~label:"shared" ~like:site.fs_s [| width; plan.fmp_bk |] in
  let u2 = mint ~label:"shared" ~like:site.fs_u [| width; plan.fmp_dv |] in
  let q_sub idx =
    subst_axis_index ~sym:query ~by:{ terms = [ (width, block); (1, lane) ]; offset = 0 } idx
  in
  let pairs = [ (site.fs_s, (s2, lane)); (site.fs_u, (u2, lane)) ] in
  let per_row llc = retile ~pairs (map_code ~fidx:q_sub llc) in
  (* One [Tile_mma] over the block from the operands and strides {!fold_mma_plan} resolved: [acc[i,
     j] += x * y] over a serial nest of [i] below [width], [j] through [j_to] and [k] through
     [k_to]. *)
  let tile_mma ~i ~j ~j_to ~k ~k_to ~acc ~x ~y ~(mma : fold_mma_contraction) =
    let at = Indexing.Index_vec.of_list [ Indexing.Iterator i; Indexing.Iterator j ] in
    let loop index to_ body = for_loop { index; from_ = 0; to_; axis = Serial; body } in
    let fallback =
      loop i (width - 1)
        (loop j j_to
           (loop k k_to
              (Set
                 {
                   tn = acc;
                   idcs = at;
                   llsc =
                     apply_op (Ops.Ternop Ops.FMA)
                       [| Get (fst x, snd x); Get (fst y, snd y); Get (acc, at) |];
                   debug = "";
                 })))
    in
    let mma_a, mma_b = if mma.fmc_swapped then (y, x) else (x, y) in
    let resolved =
      {
        mma_d_ld = mma.fmc_ldd;
        mma_a;
        mma_ta = mma.fmc_ta;
        mma_a_ld = mma.fmc_lda;
        mma_b;
        mma_tb = mma.fmc_tb;
        mma_b_ld = mma.fmc_ldb;
        mma_swapped = mma.fmc_swapped;
      }
    in
    tile_mma_of_resolved ~i ~j ~k ~m:width ~n:(j_to + 1) ~k_ext:(k_to + 1) ~tile:None ~lane
      ~d:(acc, at) ~resolved ~fallback
  in
  let body_stmt = function
    | Fold_score
        {
          fms_j = j;
          fms_j_to = j_to;
          fms_d = d;
          fms_d_to = d_to;
          fms_x;
          fms_y;
          fms_chain = chain;
          fms_mma;
        } ->
        let i' = Indexing.get_symbol () in
        let j' = Indexing.get_symbol () in
        let k' = Indexing.get_symbol () in
        let jz = Indexing.get_symbol () in
        let jc = Indexing.get_symbol () in
        let x, y = fold_score_operands ~query ~block ~width ~j ~d ~x:fms_x ~y:fms_y ~i' ~j' ~k' in
        let zero =
          for_loop
            {
              index = jz;
              from_ = 0;
              to_ = j_to;
              axis = Serial;
              body =
                Set
                  {
                    tn = s2;
                    idcs =
                      Indexing.Index_vec.of_list [ Indexing.Iterator lane; Indexing.Iterator jz ];
                    llsc = Constant 0.;
                    debug = "";
                  };
            }
        in
        let chained =
          per_row
            (For_loop
               {
                 index = jc;
                 from_ = 0;
                 to_ = j_to;
                 axis = Serial;
                 body =
                   map_code
                     ~fidx:(subst_axis_index ~sym:j ~by:(fold_iter jc))
                     (Set
                        {
                          tn = site.fs_s;
                          idcs = Indexing.Index_vec.singleton (Indexing.Iterator j);
                          llsc = chain;
                          debug = "";
                        });
               })
        in
        [
          zero;
          Workgroup_barrier;
          tile_mma ~i:i' ~j:j' ~j_to ~k:k' ~k_to:d_to ~acc:s2 ~x ~y ~mma:fms_mma;
          Workgroup_barrier;
          chained;
        ]
    | Fold_value { fmv_e = e; fmv_e_to = e_to; fmv_j = j; fmv_j_to = j_to; fmv_v; fmv_mma } ->
        let i' = Indexing.get_symbol () in
        let e' = Indexing.get_symbol () in
        let k' = Indexing.get_symbol () in
        let x, y =
          fold_value_operands ~query ~block ~width ~e ~j ~score_tile:s2 ~v:fmv_v ~i' ~e' ~k'
        in
        [
          Workgroup_barrier;
          tile_mma ~i:i' ~j:e' ~j_to:e_to ~k:k' ~k_to:j_to ~acc:u2 ~x ~y ~mma:fmv_mma;
          Workgroup_barrier;
        ]
    | Fold_plain stmt -> [ per_row stmt ]
  in
  let row_body =
    List.concat_map plan.fmp_body ~f:(function
      | Fold_scan { fmsc_index; fmsc_from; fmsc_to; fmsc_direction; fmsc_carried; fmsc_body } ->
          [
            Scan_loop
              {
                index = fmsc_index;
                from_ = fmsc_from;
                to_ = fmsc_to;
                direction = fmsc_direction;
                carried =
                  List.map fmsc_carried ~f:(fun c ->
                      { c with init = map_scalar ~fidx:q_sub c.init });
                body = unflat_lines (List.concat_map fmsc_body ~f:body_stmt);
              };
          ]
      | Fold_row_stmt stmt -> [ per_row stmt ])
  in
  let lanes =
    for_loop
      { index = lane; from_ = 0; to_ = width - 1; axis = Workgroup; body = unflat_lines row_body }
  in
  let nest =
    List.fold_right site.fs_rows ~init:lanes ~f:(fun r body ->
        if Indexing.equal_symbol r.index query then
          for_loop { index = block; from_ = 0; to_ = (plan.fmp_sq / width) - 1; axis = Grid; body }
        else for_loop { r with axis = Grid; body })
  in
  let outer = (List.hd_exn site.fs_rows).index in
  let* llc = rewrite_loop ~what:"Schedule.Fold_mma" ~sym:outer opt.llc ~f:(fun _ -> Ok nest) in
  Ok
    {
      opt with
      llc;
      traced_store = !traced_store;
      workgroup_shared = Set.add (Set.add opt.workgroup_shared s2) u2;
    }

let apply_fold_mma ~query ~lane ~block ~width (opt : Low_level.optimized) :
    (Low_level.optimized, refusal) Result.t =
  let open Result_syntax in
  let* plan = fold_mma_plan ~query ~block ~width opt in
  fold_mma_rewrite ~query ~lane ~block ~width ~tile_site:(Site "1003:fold-mma-shared-tile") opt plan

(* The op's own transform, unchecked: {!apply_opt_op} below adds the checks of the program it left.
   [scope_verdict] probes through this form, to judge the program itself. *)
let apply_opt_op_unchecked ~app (opt : Low_level.optimized) (op : optop) :
    (Low_level.optimized, refusal) Result.t =
  let open Result_syntax in
  match op with
  | Stage
      {
        source;
        tile_loops;
        shared;
        cooperative;
        hoisted;
        swizzle;
        pad_stride;
        pipeline_depth;
        tile_prec;
      } ->
      apply_stage ~source ~tile_loops ~shared ~cooperative ~hoisted ~swizzle ~pad_stride
        ~pipeline_depth ~tile_prec opt
  | Privatize { target; over; acc_prec } -> apply_privatize ~app ~target ~over ~acc_prec opt
  | Tensorize { i; j; k; lane; simd_width; tile } ->
      apply_tensorize ~i ~j ~k ~lane ~simd_width ~tile opt
  | Fold_mma { query; lane; block; width } -> apply_fold_mma ~query ~lane ~block ~width opt
  | Fuse_epilogue { target; shared } -> apply_fuse_epilogue ~target ~shared opt
  | Split_reduce { axis; target; num_blocks; block_index; inner_index; combine_indices } -> (
      match
        apply_split_reduce ~axis ~target ~num_blocks ~block_index ~inner_index ~combine_indices opt
      with
      | Ok opt ->
          record_split app ~axis ~outer_index:block_index ~inner_index;
          Ok opt
      | Error (Split_reduce_refusal err) -> Error err
      | Error (Split_reduce_inner_cell syms) ->
          refuse
            ("Schedule.Split_reduce: the accumulation cell mentions "
            ^ String.concat ~sep:", " (List.map syms ~f:Indexing.symbol_ident)
            ^ ", which is not bound by a loop enclosing the reduction loop in this statement — \
               Swap it outside " ^ Indexing.symbol_ident axis ^ " first"))
  | Split { axis; factor; outer; inner; outer_index; inner_index } ->
      let* llc =
        apply_split ~axis ~factor ~outer ~inner ~outer_index ~inner_index opt.Low_level.llc
      in
      record_split app ~axis ~outer_index ~inner_index;
      Ok { opt with llc }
  | Coalesce { outer; inner; merged } ->
      let* llc = apply_coalesce ~outer ~inner ~merged opt.Low_level.llc in
      record_coalesce app ~outer ~merged;
      Ok { opt with llc }
  | Partition { axis; breakpoints; segment_indices } ->
      let* llc = apply_partition ~axis ~breakpoints ~segment_indices opt.Low_level.llc in
      record_partition app ~axis ~segment_indices;
      Ok { opt with llc }
  | Swap { outer; inner } ->
      let+ llc = apply_swap ~outer ~inner opt.Low_level.llc in
      { opt with llc }
  | Retype { axis; ty } ->
      let+ llc = apply_retype ~axis ~ty opt.Low_level.llc in
      { opt with llc }
  | Unroll { axis; materialize } ->
      let+ llc = apply_unroll ~axis ~materialize opt.Low_level.llc in
      { opt with llc }
  | Pad { axis; to_multiple_of } ->
      let+ llc = apply_pad ~axis ~to_multiple_of opt.Low_level.llc in
      { opt with llc }
  | Expand_zero { tn; indices } ->
      let+ llc = apply_expand_zero ~tn ~indices opt.Low_level.llc in
      { opt with llc }

(* gh-ocannl-1467: the scope grammar. A [Local_scope] body is hoisted out of the position it is
   written in, so it may hold neither a hardware-annotated loop (no kernel's hardware-axis table
   holds one: the renderer and {!Low_level.validate_parallel} refuse it) nor an effect beyond the
   locals it owns ({!Low_level.scope_purity_violation}, gh-ocannl-584). The scope mints decline both
   (a materializing [Unroll] or [Partition] wraps only a single-statement accumulation nest of
   annotation-free levels), but a LATER op can put either inside the scope: a hardware [Retype] or
   [Split] of a loop the scope holds, a [Privatize] over such a loop, a [Tensorize]'s lane loop and
   [Tile_mma]. Compilation refused those programs only at its exit gates, untyped, naming the IR;
   {!apply_opt_op} refuses the op. A [Stage] keeps its own loads and barriers out of scope bodies
   (gh-ocannl-1534: [apply_stage] refuses an anchor a scope binds, by name, and wraps the statement
   holding the scope where it would have wrapped a scope-nested tile loop), so for it this check is
   the backstop. *)
type scope_grammar_violation =
  | Hardware_loop_in_scope of {
      loop : Indexing.symbol;
      axis : Low_level.axis_type;
      scope : Low_level.scope_id;
    }
  | Impure_scope_body of string
[@@deriving sexp_of]

(* A violation the op ADDED. Only hand-built IR can enter a schedule already breaking the grammar
   ([Low_level.optimize] validates purity on the way in, and lowering emits no hardware loop), and
   such a violation is the program's, not the op's. Of the two halves, an impure body never gets
   this far on a chain: {!apply_classified} and {!schedule_legality} refuse it at their entry,
   before any op runs ({!check_entry_scope_purity}, gh-ocannl-2314), since the ops' statement-level
   scanners would misread its hidden writes. What the exemption still covers there is a hardware
   loop the entry already holds inside a scope, which an op can repair (a [Retype] of it to
   [Serial]) and the compile gates otherwise refuse; and, for the single-op probes
   ({!scope_verdict}, {!probe_opt_op}), either half, as they judge the op on whatever program they
   are handed and the application that follows refuses an impure entry itself. Compare each kind by
   presence (gh-ocannl-2417): an existing violation exempts further occurrences of its own kind. A
   pre-existing hardware loop must not hide a new hidden write, even if the hardware loop is the
   first diagnostic. Check the input for a kind only when the result has it. *)
let scope_grammar_added ~(before : Low_level.t) ~(after : Low_level.t) =
  let added check =
    match check after with
    | Some _ as violation when Option.is_none (check before) -> violation
    | _ -> None
  in
  match added Low_level.scope_hardware_loop with
  | Some (loop, axis, scope) -> Some (Hardware_loop_in_scope { loop; axis; scope })
  | None ->
      Option.map (added Low_level.scope_purity_violation) ~f:(fun msg -> Impure_scope_body msg)

let scope_grammar_message ~op = function
  | Hardware_loop_in_scope { loop; axis; scope } ->
      Stdlib.Format.asprintf
        "Schedule.%s: leaves the hardware-annotated loop %s (%s) inside the body of local scope \
         %s%a -- a scope body is hoisted out of its position and is in no kernel's hardware-axis \
         table (gh-ocannl-1467)"
        (optop_name op) (Indexing.symbol_ident loop)
        (Sexp.to_string (Low_level.sexp_of_axis_type axis))
        (Low_level.scope_local_prefix scope.Low_level.scope_id)
        Tn.Debug_name.pp
        (Tn.debug_name scope.Low_level.tn)
  | Impure_scope_body msg -> "Schedule." ^ optop_name op ^ ": leaves an impure scope body: " ^ msg

(* gh-ocannl-2314: a schedule's entry program must have pure scope bodies. Several ops read writes
   at statement level only and never look inside a scalar ([privatized_tile_split]'s [writes], the
   plain-write sites of [Fuse_epilogue]); that is complete only under scope purity
   ({!Low_level.scope_purity_violation}, gh-ocannl-584). The pipeline validates it on the way in
   ([Low_level.optimize_proc]) and every op is refused when it ADDS an impure body
   ({!apply_opt_op}); a hand-built as-written routine skips the first gate, and used to reach every
   op with its hidden writes intact, refused only by codegen's exit gate after the ops had misread
   it. So the chain entry points ({!apply_classified}, {!schedule_legality}) check it once, on a
   non-empty schedule, before the first op: one walk of the entry, the cost of one of the two
   grammar walks each op already pays on the program it leaves.

   Purity only, not the whole scope grammar: an entry's hardware loop inside a scope is no hidden
   write, and an op can repair it ([Retype] to [Serial]). The purity predicate finds hidden writes
   even if the entry also contains a scope-nested hardware loop.

   Untyped, as an invariant, not a {!refuse}: a typed [Illegal_schedule] says the candidate is
   inapplicable (gh-ocannl-1323), which would make a search decline every arm alike and crown
   nothing; an impure entry is the routine's fault, which a strict search reports once, as fatal
   (permissive, an [Unclassified] decline). The neighbouring gates refuse the same condition the
   same way: [optimize]'s and [C_syntax.compile_proc]'s [validate_scope_bodies]. Pinned by
   [test/operations/schedule_entry_scope_purity]. *)
let check_entry_scope_purity ~caller (llc : Low_level.t) =
  Option.iter (Low_level.scope_purity_violation llc) ~f:(fun msg ->
      (* invariant: the pipeline validates scope purity before any schedule (optimize_proc's
         validate_scope_bodies) and every op refuses one it adds; only hand-built as-written IR
         reaches here impure, and that is the caller's error, not a property of the candidate. *)
      invalid_arg
        (caller
       ^ ": the program entering the schedule holds an impure scope body (gh-ocannl-584, \
          gh-ocannl-2314), which only hand-built as-written IR can bring here; it is refused \
          before any op runs, since the ops' statement-level scanners do not look inside scope \
          bodies: " ^ msg))

(* gh-ocannl-1467: whether a hardware-typed loop lies inside a [Privatize] tile's per-thread
   lifetime — its body writes the tile but does not hold the store-back (the statement reading the
   tile into another node): the init-load, the privatized loop and the store-back are siblings, so
   such a loop sits between the transfers and the accumulation. Each thread then folds only its own
   iterations into its private tile and stores that partial back over the other threads'; where the
   cell mentions the loop, every thread stores back the cells it never updated too.
   [apply_privatize] refuses both shapes when it mints the tile (a hardware level the cell omits; an
   inner index loop that is not [Serial]); this is the same judgment for the ops after it. A
   [Tile_mma] is opaque: its lane loop distributes the tile under the intrinsic's own cooperative
   contract. *)
let privatized_tile_split ~tile (llc : Low_level.t) : (Indexing.symbol * Low_level.axis_type) option
    =
  let open Low_level in
  let rec writes (llc : t) =
    match llc with
    | Tile_mma _ -> false
    | _ ->
        Option.exists (direct_write llc) ~f:(Tn.equal tile)
        || exists_stmt_children ~stmt:writes ~scalar:(Fn.const false) llc
  in
  let rec stores_back (llc : t) =
    match llc with
    | Tile_mma _ -> false
    | Set { tn; llsc; _ } ->
        (not (Tn.equal tn tile)) && scalar_mentions_tn ~merge_buffer:false tile llsc
    | _ -> exists_stmt_children ~stmt:stores_back ~scalar:(Fn.const false) llc
  in
  let rec find acc (llc : t) =
    if Option.is_some acc then acc
    else
      match llc with
      | Tile_mma _ -> None
      | For_loop { index; axis = (Grid | Workgroup | Workgroup_reduce) as axis; body; _ }
        when writes body && not (stores_back body) ->
          Some (index, axis)
      | _ -> fold_stmt_children ~stmt:find ~scalar:(fun a _ -> a) ~init:None llc
  in
  find None llc

type privatize_tile_violation =
  | Privatize_tile_split of {
      target : Tn.t;
      tile : Tn.t;
      loop : Indexing.symbol;
      axis : Low_level.axis_type;
    }
[@@deriving sexp_of, variants, equal]

let privatize_tile_violation (opt : Low_level.optimized) : privatize_tile_violation option =
  List.find_map opt.Low_level.privatized_tiles ~f:(fun (target, tile) ->
      Option.map (privatized_tile_split ~tile opt.Low_level.llc) ~f:(fun (loop, axis) ->
          Privatize_tile_split { target; tile; loop; axis }))

let privatize_tile_violation_message ?op (Privatize_tile_split { target; tile = _; loop; axis }) =
  let prefix = match op with Some op -> "Schedule." ^ optop_name op ^ ": " | None -> "" in
  Stdlib.Format.asprintf
    "%sthe hardware-typed loop %s (%s) lies inside the per-thread lifetime of the Privatize tile \
     of %a (between its init-load and its store-back): each thread would accumulate only its own \
     iterations into its private tile and store that partial back over the others' \
     (gh-ocannl-1467)"
    prefix (Indexing.symbol_ident loop)
    (Sexp.to_string (Low_level.sexp_of_axis_type axis))
    Tn.Debug_name.pp (Tn.debug_name target)

let privatize_tile_violation_cause ~site v =
  Schedule_outcome.Illegal_schedule
    { check = "privatize_tile_lifetime"; detail = site ^ ": " ^ privatize_tile_violation_message v }

(* The op, then the checks of the program it left (gh-ocannl-1467, gh-ocannl-1463): the scope
   grammar, and the per-thread lifetime of every tile persisted in [privatized_tiles]. Both refuse
   typed, naming the op. Every path that applies an op comes through here — {!apply_classified},
   {!schedule_legality} and the hermetic probes — so an [Op_illegal] from a probing arm carries the
   refusal too. *)
let apply_opt_op ~app (opt : Low_level.optimized) (op : optop) :
    (Low_level.optimized, refusal) Result.t =
  let open Result_syntax in
  let* applied = apply_opt_op_unchecked ~app opt op in
  let llc = applied.Low_level.llc in
  let* () =
    result_option_iter (scope_grammar_added ~before:opt.Low_level.llc ~after:llc) ~f:(fun v ->
        refuse ~check:"scope_grammar" (scope_grammar_message ~op v))
  in
  let* () =
    result_option_iter (privatize_tile_violation applied) ~f:(fun v ->
        refuse ~check:"privatize_tile_lifetime" (privatize_tile_violation_message ~op v))
  in
  Ok applied

(* One op applied on its own, outside {!apply_classified}: the legality probes and the
   zero-expansion check. As in {!op_legality}, the chain entry owns the purity check: [apply_opt_op]
   here judges the result relative to the input. The zero-expansion caller supplies an isolated
   [Zero_out]. [Privatize] judges its tile width on the program the op is given, and there is no
   final re-check — a probe's result is discarded, or (zero expansion) mints no tile. *)
(* [probe_opt_op] only serves [Stage], [Coalesce] and [Split_reduce] (never [Privatize]), none of
   which reads [app.static_indices]. *)
let probe_opt_op (opt : Low_level.optimized) (op : optop) : (Low_level.optimized, refusal) Result.t
    =
  apply_opt_op ~app:(start_application ~static_indices:[] opt.Low_level.llc) opt op

(* gh-ocannl-537: the recognizer's answer to "which loops would have to enclose the reduction for
   this site to be splittable". Probed hermetically like [op_legality]'s [Split_reduce] arm — the
   recognition is a pure function of the code, and the discipline check precedes any minting, so the
   copy is only belt-and-braces. Empty for every other outcome (legal, or rejected for a cause an
   interchange cannot remove), so a caller can treat a non-empty answer as "this exact obstruction,
   and nothing else, stands in the way". *)
let split_reduce_hoist (opt : Low_level.optimized) (op : optop) : Indexing.symbol list =
  match op with
  | Split_reduce { axis; target; num_blocks; block_index; inner_index; combine_indices } -> (
      let hermetic = Low_level.hermetic_copy opt in
      match
        apply_split_reduce ~axis ~target ~num_blocks ~block_index ~inner_index ~combine_indices
          hermetic
      with
      | Ok (_ : Low_level.optimized) | Error (Split_reduce_refusal _) -> []
      | Error (Split_reduce_inner_cell syms) -> syms)
  | _ -> []

(* gh-ocannl-487 (Codex P2 on PR #303), widened to depth 1 by gh-ocannl-567: "[Tile_mma] is a
   barrier" — the intrinsic's emission contract ends its block with a workgroup barrier on every
   barrier-capable backend and in every rendering form ({!ends_with_barrier} above). So once
   Tensorize has replaced a staged anchor loop's compute with a Tile_mma, the staging composition's
   own trailing barriers render as consecutive barriers with no work between, and are dropped:

   - the barrier a staged anchor's body ends with, against the intrinsic's own trailing bracket
   (depth 1: the phase closer the load-phase grouping left behind); - a barrier immediately after
   such a loop, against its last iteration's bracket; - a PIPELINED rotor body's LEADING barrier,
   against the previous iteration's trailing bracket — loop-carried, hence still gated on the rotor:
   the first iteration is covered by the bracket that precedes the intrinsic block (per statement,
   or once on the fragment scope wrapping the loop), which is what separates the prologue copies
   from the first compute.

   The dual — eliding a barrier against a FOLLOWING Tile_mma's leading bracket — is NOT sound and is
   not done: the fragment-update form has no per-iteration leading bracket, so at depth 1 the phase
   barrier between a k-block's loads and its compute is load-bearing and stays. Conservative
   otherwise: a scalar (untensorized) staged compute keeps all its barriers. Runs at {!apply}'s
   finalization, after Tensorize (Stage precedes Tensorize by Stage's own precondition, so the
   schedule half cannot see the Tile_mma at splice time). *)
let elide_staged_barriers (opt : Low_level.optimized) : Low_level.optimized =
  let open Low_level in
  if Set.is_empty opt.workgroup_shared then opt
  else
    let rotors =
      Map.data opt.pipelined
      |> List.map ~f:(fun { pt_rotor; _ } -> pt_rotor)
      |> List.dedup_and_sort ~compare:Indexing.Symbol.compare
    in
    let is_rotor s = List.mem rotors s ~equal:Indexing.equal_symbol in
    (* A staged anchor: a loop whose subtree writes a staged tile — the load phase (depth 1) or the
       prefetch (pipelined). Over-inclusive (an enclosing loop qualifies too), which is harmless:
       every rule below is a local barrier-adjacency redundancy, sound wherever it fires. *)
    let staged_anchor body =
      not (Set.is_empty (Set.inter (written_nodes body) opt.workgroup_shared))
    in
    let rec stmt (llc : Low_level.t) : Low_level.t =
      match llc with
      | For_loop fc when is_rotor fc.index || staged_anchor fc.body ->
          let body_stmts = List.map (flat_lines [ fc.body ]) ~f:stmt in
          (* The loop is cyclic: what precedes the body's first statement is the previous
             iteration's last one — usable only for a rotor (see the header). *)
          let after_previous_iteration =
            is_rotor fc.index && fc.to_ >= fc.from_
            &&
            match body_stmts with
            | Workgroup_barrier :: rest -> ends_with_barrier (unflat_lines rest)
            | _ -> false
          in
          let rec drop prev_ends = function
            | [] -> []
            | Workgroup_barrier :: tl when prev_ends -> drop prev_ends tl
            | hd :: tl -> hd :: drop (ends_with_barrier hd) tl
          in
          For_loop { fc with body = unflat_lines (drop after_previous_iteration body_stmts) }
      | For_loop fc -> For_loop { fc with body = seq fc.body }
      | If { cond; body } -> If { cond; body = seq body }
      | other -> other
    and seq (llc : Low_level.t) : Low_level.t =
      let rec drop = function
        | (For_loop { index; from_; to_; body; _ } as lp) :: Workgroup_barrier :: tl
          when (is_rotor index || staged_anchor body) && to_ >= from_ && ends_with_barrier body ->
            lp :: drop tl
        | hd :: tl -> hd :: drop tl
        | [] -> []
      in
      unflat_lines (drop (List.map (flat_lines [ llc ]) ~f:stmt))
    in
    { opt with llc = seq opt.llc }

(* Fault-injection seam (gh-ocannl-1323): called with each op just before {!apply_classified} or
   {!schedule_legality} applies it. A genuine transform bug has no stable trigger, so the test that
   pins "an untyped exception inside [apply] is fatal" makes one here. One value per domain, as
   [Autotune.Seam]; the default is a no-op and no configuration selects it. *)
let transform_fault : (optop -> (unit, refusal) Result.t) Stdlib.Domain.DLS.key =
  Stdlib.Domain.DLS.new_key (fun () _op -> Ok ())

let with_transform_fault fault body =
  let previous = Stdlib.Domain.DLS.get transform_fault in
  Stdlib.Domain.DLS.set transform_fault fault;
  Exn.protect ~f:body ~finally:(fun () -> Stdlib.Domain.DLS.set transform_fault previous)

(* gh-ocannl-1151: whether a [Privatize] tile minted at the residency still holds an accumulation
   the shared decision widens, in the FINAL program of its [apply] — after every later op and the
   finalization passes. [apply_privatize] judged the program the schedule started from and the
   update as it stood when the op ran; a later op of the same schedule rewrites the update again. No
   known op sequence leaves a form this rejects: index rewrites map the write and its self-read
   alike, the scope mints emit the grammar the peel re-reads, and no op rewrites a contribution to
   read the tile. The two sequences that would — a hardware-typed loop or a tensor-node write put
   into the scope a materializing [Unroll] minted around the update — are refused at their op by the
   scope grammar (gh-ocannl-1467, {!apply_opt_op}). So this is a backstop, and a failing tile is
   refused rather than narrowed. Every write of the tile must be either a transfer (it does not read
   the tile: the init-load, or a zero) or a self-accumulating update whose base
   {!Low_level.accum_base_widens}; a [Tile_mma] accumulates at its own precision, and its scalar
   fallback is judged like any statement. *)
let privatized_tile_widens ~tile (llc : Low_level.t) =
  let open Low_level in
  let rec bad (llc : t) =
    match classify_statement llc with
    | Indexed_write (tn, _) when Tn.equal tn tile -> (
        match llc with
        | Set { llsc; _ } -> (
            scalar_mentions_tn ~merge_buffer:false tile llsc
            &&
            match peel_accum_nest ~loop_ranges:Affine.Loop_ranges.empty ~free_of:[] llc with
            | Some (_, idcs, base, _, _) -> not (accum_base_widens ~tn:tile ~idcs base)
            | None -> true)
        | _ -> true)
    | Zero_write tn | Dynamic_write tn -> Tn.equal tn tile
    | Indexed_write _ | Cooperative_write _ | Benign | Structural | Local_write | Local_decl | Guard
    | Scan | Sync_effect | Opaque_effect ->
        exists_stmt_children ~stmt:bad ~scalar:(Fn.const false) llc
  in
  not (bad llc)

(* The re-check {!apply_classified} runs over the tiles its [Privatize]s minted wide, on the
   finalized program: a failure is refused typed — loudly, never by narrowing the tile, as a silent
   fallback would change a candidate's numerics with nothing to show for it. *)
let confirm_privatized_tiles ~wide_tiles (llc : Low_level.t) : (unit, refusal) Result.t =
  result_list_iter wide_tiles ~f:(fun (target, tile) ->
      if not (privatized_tile_widens ~tile llc) then
        refuse
          (Stdlib.Format.asprintf
             "Schedule.Privatize: the later ops or the finalization passes left the accumulation \
              of %a's wide tile one the shared decision does not widen"
             Tn.Debug_name.pp (Tn.debug_name target))
      else Ok ())

(* The candidate-facing application: an op precondition refusal returns [Error] ({!refuse}), while
   any other exception propagates untyped. Every op sees the program the schedule started from as
   its [entry]: [Privatize] judges its tile's width there (gh-ocannl-1151). gh-ocannl-1323 and
   gh-ocannl-1463: only the refusals the ops return as [Error] are declines; anything else escaping
   a transform or the finalization passes ([elide_staged_barriers], [simplify_llc], CSE) is a
   transform bug and stays untyped. *)
let apply_classified ?(static_indices = []) (sched : schedule) (opt : Low_level.optimized) :
    (Low_level.optimized, refusal) Result.t =
  let open Result_syntax in
  if List.is_empty sched then Ok opt
  else (
    check_entry_scope_purity ~caller:"Schedule.apply" opt.Low_level.llc;
    let app = start_application ~static_indices opt.Low_level.llc in
    (* gh-ocannl-1739: transforms and the finalization below rewrite operands without keeping their
       precision annotations descriptive ([Privatize]'s widened tile evaluates at [acc_prec]; a
       re-run simplify collapses a scope of another precision into its reader). When the program the
       schedule starts from passes the check, none of its annotations is a request, so the result is
       re-described wholesale; otherwise (as-written code carrying one) it is left for codegen's
       exit gate to refuse. *)
    let describe = Option.is_none (Low_level.operand_precision_violation opt.Low_level.llc) in
    let* opt =
      List.fold_result sched ~init:opt ~f:(fun opt op ->
          let* () = Stdlib.Domain.DLS.get transform_fault op in
          apply_opt_op ~app opt op)
    in
    let opt = elide_staged_barriers opt in
    let llc = opt.Low_level.llc in
    (* Transforms fold their own guards (schedule-ir-optops §2): the pipeline's simplify already
       ran, so re-run it here; and when a transform duplicated code ([Unroll ~materialize:true]
       copies, [Partition] segments), re-run CSE + hoisting too. *)
    let llc = Low_level.simplify_llc static_indices llc in
    let llc =
      if
        List.exists sched ~f:(function
          | Unroll { materialize = true; _ } | Partition _ -> true
          | _ -> false)
      then Low_level.hoist_cross_statement_cse @@ Low_level.eliminate_common_subexpressions llc
      else llc
    in
    let llc = if describe then Low_level.describe_operand_precisions llc else llc in
    let* () = confirm_privatized_tiles ~wide_tiles:!(app.wide_tiles) llc in
    Ok { opt with llc })

let or_raise_transform = function
  | Ok value -> value
  | Error cause -> raise (Schedule_outcome.Cause_at (Schedule_outcome.Transform, cause))

let apply ?static_indices sched opt =
  match apply_classified ?static_indices sched opt with
  | Ok result -> result
  | Error cause -> Schedule_outcome.raise_cause cause

(** {2 The op-legality oracle}

    Contract in schedule.mli ([op_legality]). gh-494 waypoint 3: schedule ops consult the affine
    engine instead of every transform (and every candidate compile) embedding its own analysis. The
    autotuner prunes [Op_illegal] menu proposals before compiling them. *)

type op_verdict = Op_legal | Op_illegal of string | Op_unknown of string
[@@deriving sexp_of, equal]

(* Order node groups by their first access so a witness names the same node across builds. Preserve
   each group's reverse traversal order for the callers that already reverse it. *)
let accesses_by_node accesses ~node =
  let by_tn = Hashtbl.create (module Int) in
  let keys =
    List.filter_map accesses ~f:(fun access ->
        let uid = (node access).Tn.uid in
        let first = not (Hashtbl.mem by_tn uid) in
        Hashtbl.add_multi by_tn ~key:uid ~data:access;
        Option.some_if first uid)
  in
  List.map keys ~f:(Hashtbl.find_exn by_tn)

(* Worst-of combination: Illegal > Unknown > Legal. *)
let combine_verdicts v1 v2 =
  match (v1, v2) with
  | (Op_illegal _ as v), _ | _, (Op_illegal _ as v) -> v
  | (Op_unknown _ as v), _ | _, (Op_unknown _ as v) -> v
  | Op_legal, Op_legal -> Op_legal

let mentions_axis axis (idx : Indexing.axis_index) =
  match idx with
  | Indexing.Iterator s -> Indexing.equal_symbol s axis
  | Indexing.Affine { symbols; _ } ->
      List.exists (Indexing.coalesce_affine_terms symbols) ~f:(fun (_, s) ->
          Indexing.equal_symbol s axis)
  | Indexing.Concat syms -> List.exists syms ~f:(Indexing.equal_symbol axis)
  | Indexing.Fixed_idx _ | Indexing.Sub_axis -> false

(* gh-ocannl-508: derive the static affine breakpoints of the [axis] loop from the guards already
   present in its body — statement [If] conditions and scalar [Where] conditions (the virtualizer's
   per-component range guards of an inlined concatenation, [Split]'s remainder guard, symbolic
   extent guards with the extent already substituted, gh-504's clamped-window range guards). A
   comparison whose two sides differ by [k*axis + off] with everything else constant flips truth
   value at exactly one point of the axis range; partitioning at the collected points makes every
   such guard interval-decided within each segment, so [apply]'s trailing simplify erases them.
   Non-axis symbols bound by loops inside the [axis] loop (e.g. the window symbol of a clamped
   window guard, gh-504) are bounded by their loop ranges: the comparison then reads [k*axis + off]
   with [off] in an interval, giving an always-true / mixed / always-false trichotomy of the axis
   range — both transition points are recorded, so the mixed (boundary) segments are exactly
   delimited and the decided segments fold their guards. *)
let partition_breakpoints ~axis (llc : Low_level.t) : int list =
  let open Low_level in
  (* Every loop binding [axis] contributes, because [Partition] rewrites every one of them: the
     copies a materializing [Unroll] left behind carry the same guard with different constants
     substituted for the unrolled index, so their flip points differ and the union is what makes
     each copy's guard interval-decided. The ranges of the loops enclosing each occurrence come from
     the same walk that locates it: an inner axis's guards may mention enclosing-loop symbols. *)
  let breakpoints_of ~enclosing_ranges ~from_ ~to_ body =
    let points = ref [] in
    (* Affine view [Some (k, off_lo, off_hi)] of a comparison operand as [k*axis + off] with [off]
       ranging over [off_lo, off_hi]: non-axis symbols with a known enclosing-loop range (from
       [ranges]) contribute their extremes to the offset interval. [None] when the operand mentions
       a symbol of unknown range or is not integer-affine. *)
    let affine_view ~ranges (sc : scalar_t) : (int * int * int) option =
      let of_terms symbols offset =
        let symbols = Indexing.coalesce_affine_terms symbols in
        List.fold symbols
          ~init:(Some (0, offset, offset))
          ~f:(fun acc (c, s) ->
            match acc with
            | None -> None
            | Some (k, lo, hi) -> (
                if Indexing.equal_symbol s axis then Some (k + c, lo, hi)
                else
                  match Map.find ranges s with
                  | Some (s_lo, s_hi) ->
                      if c >= 0 then Some (k, lo + (c * s_lo), hi + (c * s_hi))
                      else Some (k, lo + (c * s_hi), hi + (c * s_lo))
                  | None -> None))
      in
      match sc with
      | Embed_index (Indexing.Iterator s) when Indexing.equal_symbol s axis -> Some (1, 0, 0)
      | Embed_index (Indexing.Iterator s) -> (
          match Map.find ranges s with Some (lo, hi) -> Some (0, lo, hi) | None -> None)
      | Embed_index (Indexing.Fixed_idx i) -> Some (0, i, i)
      | Embed_index (Indexing.Affine { symbols; offset }) -> of_terms symbols offset
      | Constant c when Float.is_integer c -> Some (0, Float.to_int c, Float.to_int c)
      | _ -> None
    in
    (* Division rounding towards -inf resp. +inf; [b > 0]. *)
    let fdiv a b = if a >= 0 then a / b else -((-a + b - 1) / b) in
    let cdiv a b = if a >= 0 then (a + b - 1) / b else -(-a / b) in
    (* Transition points of [k*axis + off < 0] with [off] in [off_lo, off_hi]. *)
    let strict_lt_points ~k ~off_lo ~off_hi =
      if k > 0 then points := cdiv (-off_hi) k :: cdiv (-off_lo) k :: !points
      else if k < 0 then points := (fdiv off_hi (-k) + 1) :: (fdiv off_lo (-k) + 1) :: !points
    in
    let rec cond ~ranges (sc : scalar_t) =
      match sc with
      | Binop ((Ops.And | Ops.Or), (a, _), (b, _)) ->
          cond ~ranges a;
          cond ~ranges b
      | Binop (Ops.Mul, (a, _), (b, _)) when is_pure_index_conjunction sc ->
          (* The simplifier's total range guards use eager 0/1 products (gh-ocannl-1094). Share its
             classifier: a general numeric product is not a conjunction. *)
          cond ~ranges a;
          cond ~ranges b
      (* [a < b] iff [k*axis + off < 0], [off] in [off_lo, off_hi]. Always-true while [k*axis +
         off_hi < 0], always-false once [k*axis + off_lo >= 0]: record both transition points (equal
         when the offset is a single value). *)
      | Binop (Ops.Cmplt, (a, _), (b, _)) -> (
          match Option.both (affine_view ~ranges a) (affine_view ~ranges b) with
          | Some ((ka, la, ha), (kb, lb, hb)) ->
              strict_lt_points ~k:(ka - kb) ~off_lo:(la - hb) ~off_hi:(ha - lb)
          | None -> ())
      (* Everything here is integer-affine, so [a <= b] iff [(a - b) - 1 < 0]: the same transition
         points as the strict case with the offset interval shifted down by one. *)
      | Binop (Ops.Cmple, (a, _), (b, _)) -> (
          match Option.both (affine_view ~ranges a) (affine_view ~ranges b) with
          | Some ((ka, la, ha), (kb, lb, hb)) ->
              strict_lt_points ~k:(ka - kb) ~off_lo:(la - hb - 1) ~off_hi:(ha - lb - 1)
          | None -> ())
      | Binop ((Ops.Cmpeq | Ops.Cmpne), (a, _), (b, _)) -> (
          match Option.both (affine_view ~ranges a) (affine_view ~ranges b) with
          | Some ((ka, la, ha), (kb, lb, hb)) ->
              let k = ka - kb and off_lo = la - hb and off_hi = ha - lb in
              (* Equality is possible while [k*axis] meets [-off_hi, -off_lo]: both edges of the
                 possibly-equal axis range (a single point [q, q+1] when the offset is a single
                 value that [k] divides — no points when it does not). *)
              if k <> 0 then
                let neg_lo, neg_hi = (-off_hi, -off_lo) in
                let q_lo = if k > 0 then cdiv neg_lo k else cdiv neg_hi k
                and q_hi = if k > 0 then fdiv neg_hi k else fdiv neg_lo k in
                if q_lo <= q_hi then points := q_lo :: (q_hi + 1) :: !points
          | None -> ())
      | _ -> ()
    in
    let rec go ~ranges () (llc : t) =
      match llc with
      | For_loop { index; from_; to_; body; _ } ->
          go ~ranges:(Map.set ranges ~key:index ~data:(from_, to_)) () body
      | Scan_loop { index; from_; to_; carried; body; _ } ->
          List.iter carried ~f:(fun c -> scan_scalar ~ranges () c.init);
          go ~ranges:(Map.set ranges ~key:index ~data:(from_, to_)) () body
      | If { cond = c, _; body } ->
          cond ~ranges c;
          go ~ranges () body
      | _ -> fold_stmt_children ~stmt:(go ~ranges) ~scalar:(scan_scalar ~ranges) ~init:() llc
    and scan_scalar ~ranges () (sc : scalar_t) =
      match sc with
      | Ternop (Ops.Where, (c, _), (t, _), (e, _)) ->
          cond ~ranges c;
          scan_scalar ~ranges () t;
          scan_scalar ~ranges () e
      | _ -> fold_scalar_children ~stmt:(go ~ranges) ~scalar:(scan_scalar ~ranges) ~init:() sc
    in
    go ~ranges:enclosing_ranges () body;
    List.filter !points ~f:(fun b -> from_ < b && b <= to_)
  in
  let occurrences =
    find_loops_env axis llc
      ~init:(Map.empty (module Indexing.Symbol))
      ~f:(fun env fc -> Map.set env ~key:fc.index ~data:(fc.from_, fc.to_))
  in
  if List.is_empty occurrences then
    invalid_arg
      ("Schedule.partition_breakpoints: no For_loop with index " ^ Indexing.symbol_ident axis);
  List.concat_map occurrences ~f:(function
    | For_loop { from_; to_; body; _ }, enclosing_ranges ->
        breakpoints_of ~enclosing_ranges ~from_ ~to_ body
    | _ -> assert false (* [find_loops_env] only returns [For_loop]s. *))
  |> List.dedup_and_sort ~compare:Int.compare

let acc_interpretable (a : _ Affine.access) =
  Option.is_none a.Affine.a_dyn_axis
  && (not a.a_whole) && (not a.a_vec_last)
  && not
       (Indexing.Index_vec.exists a.a_map ~f:(function
         | Indexing.Sub_axis | Indexing.Concat _ -> true
         | _ -> false))

(* Node accesses outside a given subtree: uid -> written-outside flag, and whether staged code runs
   outside it. Hardware annotations interleave sibling statements' threads with no grid-wide
   synchronization, so any node shared across the subtree boundary (with a write on either side)
   carries a cross-nest alignment obligation the single-op oracle does not model — and a
   [Staged_compilation] callback's accesses are not enumerated, so it may share any node. *)
let accesses_outside (llc : Low_level.t) ~(skip : Low_level.t) : (int, bool) Hashtbl.t * bool =
  let open Low_level in
  let outside = Hashtbl.create (module Int) in
  let staged = ref false in
  let note ~write (tn : Tn.t) =
    Hashtbl.update outside tn.Tn.uid ~f:(function None -> write | Some w -> w || write)
  in
  let rec stmt () (llc : Low_level.t) =
    if phys_equal llc skip then ()
    else (
      (match llc with
      | Tile_mma _ -> ()
      | Staged_compilation _ -> staged := true
      | _ -> Option.iter (direct_write llc) ~f:(note ~write:true));
      fold_stmt_children ~stmt ~scalar ~init:() llc)
  and scalar () (llsc : scalar_t) =
    Option.iter (direct_read llsc) ~f:(fun (tn, _, _) -> note ~write:false tn);
    fold_scalar_children ~stmt ~scalar ~init:() llsc
  in
  stmt () llc;
  (outside, !staged)

(* Iteration independence of one loop [loop] over [syms], proven over its access rows [accs] alone
   (each paired with itself: same-nest thread identity). [licensed w x] exempts a conflicting pair
   from the obligation (reduction reassociation under an explicit license). [outside] maps the uid
   of each node accessed outside [loop] to whether it is written there; a node it holds downgrades
   the proof to [Op_unknown] ({!loops_independent}'s [cross_nest]). Proven intra-nest violations
   stay [Op_illegal] regardless. *)
let access_rows_verdict ~plc ~(syms : Indexing.symbol list) ~(outside : (int, bool) Hashtbl.t)
    ~licensed ~(accs : Tn.t Affine.access list) (loop : Low_level.t) : op_verdict =
  let env = Low_level.loop_ranges loop in
  let range = Affine.Loop_ranges.find env in
  let dup = Affine.Loop_ranges.mem env in
  let pairs = List.map syms ~f:(fun s -> (s, s)) in
  let extent s = match range s with Some (lo, hi) -> hi - lo + 1 | None -> 1 in
  List.fold
    (accesses_by_node accs ~node:(fun a -> a.Affine.a_tn))
    ~init:Op_legal
    ~f:(fun v accs ->
      let tn = (List.hd_exn accs).Affine.a_tn in
      let uid = tn.Tn.uid in
      let writes = List.filter accs ~f:(fun a -> a.Affine.a_write) in
      let written_outside = Option.value (Hashtbl.find outside uid) ~default:false in
      if List.is_empty writes then
        if written_outside then
          combine_verdicts v
            (Op_unknown
               (Stdlib.Format.asprintf
                  "%a: written outside the parallelized statement (cross-nest alignment not \
                   modeled)"
                  Tn.Debug_name.pp (Tn.debug_name tn)))
        else v
      else
        let is_mat = Tn.Placements.is_materialized_peek plc tn in
        (* Proven violation: an unguarded, interpretable write of a materialized node whose map
           provably avoids some parallel symbol of extent > 1 — every iteration of that loop
           rewrites the same cells of genuinely shared memory. *)
        let illegal =
          is_mat
          && List.find writes ~f:(fun w ->
                 acc_interpretable w && (not w.a_guarded)
                 && (not (licensed w w))
                 && List.exists syms ~f:(fun s ->
                     extent s > 1 && not (Indexing.Index_vec.exists w.a_map ~f:(mentions_axis s))))
             |> Option.is_some
        in
        if illegal then
          combine_verdicts v
            (Op_illegal
               (Stdlib.Format.asprintf
                  "%a: a write provably independent of a parallelized loop rewrites the same cells \
                   on every iteration"
                  Tn.Debug_name.pp (Tn.debug_name tn)))
        else if not (List.for_all accs ~f:acc_interpretable) then
          combine_verdicts v
            (Op_unknown
               (Stdlib.Format.asprintf "%a: statically unknown access under the loop"
                  Tn.Debug_name.pp (Tn.debug_name tn)))
        else
          let node_v =
            List.fold writes ~init:Op_legal ~f:(fun nv w ->
                List.fold accs ~init:nv ~f:(fun nv x ->
                    if licensed w x then nv
                    else
                      let dims = Lazy.force tn.Tn.dims in
                      match
                        Affine.pair_conflict ~left_range:range ~right_range:range ~dup_left:dup
                          ~dup_right:dup ~pairs
                          ~left:(Affine.view ~dims w.Affine.a_map)
                          ~right:(Affine.view ~dims x.Affine.a_map)
                      with
                      | Affine.Disjoint | Affine.Same_thread -> nv
                      | Affine.Cross_thread wit ->
                          combine_verdicts nv
                            (Op_unknown
                               (Stdlib.Format.asprintf "%a: %s" Tn.Debug_name.pp (Tn.debug_name tn)
                                  wit))))
          in
          let node_v =
            if equal_op_verdict node_v Op_legal && Hashtbl.mem outside uid then
              Op_unknown
                (Stdlib.Format.asprintf
                   "%a: also accessed outside the parallelized statement (cross-nest alignment not \
                    modeled)"
                   Tn.Debug_name.pp (Tn.debug_name tn))
            else node_v
          in
          combine_verdicts v node_v)

(* {!access_rows_verdict} over the rows of the [For_loop] [loop] ([relations], its
   {!Low_level.affine_relations}), downgraded to [Op_unknown] where the access rows are not the
   whole proof: an effect of the loop carries a value or does memory work they do not enumerate
   (gh-ocannl-2822). Staged code's accesses are not enumerated at all. A local the loop body binds
   is fresh per iteration, so only its reads and writes within one iteration meet; a local bound
   outside the loop and written in it carries its value from one iteration into the next (and out of
   the loop), which is a dependency however the compiler treats scalars. A scope body's accesses are
   rows of their own, a merge-buffer read is an input the loop does not write, and a barrier or a
   [Tile_mma] hides no memory traffic (the latter's fallback accesses are its footprint): the
   renderer-facing refusals of those are {!loop_iterations_independent}'s. A proven violation stays
   [Op_illegal]. *)
let loop_verdict ~plc ~(syms : Indexing.symbol list) ~(outside : (int, bool) Hashtbl.t) ~licensed
    ~relations:((accs, effects) : Tn.t Affine.access list * Tn.t Affine.statement_effect list)
    (loop : Low_level.t) : op_verdict =
  match access_rows_verdict ~plc ~syms ~outside ~licensed ~accs loop with
  | (Op_illegal _ | Op_unknown _) as v -> v
  | Op_legal -> (
      let loop_index =
        match loop with
        | Low_level.For_loop { index; _ } -> index
        | _ -> invalid_arg "Schedule.loop_verdict: not a For_loop"
      in
      (* gh-ocannl-2872 / gh-ocannl-1463: query the loop's own [Local_declare] rows via the shared
         {!Low_level.local_binders_of_effects} helper (covering [Declare_local], [Local_scope] and
         [Scan_loop] carried pairs) rather than re-walking the IR. *)
      let binders = Low_level.local_binders_of_effects effects in
      let unenumerated (e : _ Affine.statement_effect) =
        match e.Affine.e_kind with
        | Affine.Staged -> Some "staged code, whose accesses are not enumerated"
        | Affine.Local_write { local_tn; local_id }
          when not
                 (Low_level.local_bound_in_loop binders ~loop_index
                    { Low_level.tn = local_tn; scope_id = local_id }) ->
            Some
              (Stdlib.Format.asprintf "a write of the scope local %a bound outside it"
                 Tn.Debug_name.pp (Tn.debug_name local_tn))
        | Affine.Local_write _ | Affine.Local_read _ | Affine.Local_declare _ | Affine.Scope_body
        | Affine.Merge_read _ | Affine.Barrier | Affine.Mma ->
            None
      in
      match List.find_map effects ~f:unenumerated with
      | Some what -> Op_unknown ("the loop holds " ^ what)
      | None -> Op_legal)

(* {!loop_verdict} over every loop binding [syms]' first symbol. With [cross_nest] (hardware
   annotations, which interleave sibling statements' threads), a node shared across the loop's
   statement boundary with a write on either side downgrades the proof to [Op_unknown]: such pairs
   need the aligned-mapping analysis of the default annotator, which the single-op oracle does not
   model. Staged code outside the loop does too, its accesses being unknown. *)
let loops_independent (opt : Low_level.optimized) ~(syms : Indexing.symbol list) ~cross_nest
    ~licensed : op_verdict =
  let verdict_of loop =
    let outside, staged_outside =
      if cross_nest then accesses_outside opt.Low_level.llc ~skip:loop
      else (Hashtbl.create (module Int), false)
    in
    let v =
      loop_verdict ~plc:opt.Low_level.optimize_ctx.placements ~syms ~outside ~licensed
        ~relations:(Low_level.affine_relations loop) loop
    in
    if staged_outside && equal_op_verdict v Op_legal then
      Op_unknown
        "staged code outside the parallelized statement, whose accesses are not enumerated \
         (cross-nest alignment not modeled)"
    else v
  in
  (* The op annotates or rewrites EVERY loop binding the symbol (a materializing [Unroll] leaves one
     copy per step), so the obligation is the worst of their verdicts, not the first one's. *)
  match find_loops (List.hd_exn syms) opt.Low_level.llc with
  | [] -> Op_unknown ("no loop binds " ^ Indexing.symbol_ident (List.hd_exn syms))
  | loops -> List.fold loops ~init:Op_legal ~f:(fun v loop -> combine_verdicts v (verdict_of loop))

let loop_iterations_independent ~plc (loop : Low_level.t) : op_verdict =
  match loop with
  | Low_level.For_loop { index; _ } -> (
      (* Beyond {!loop_verdict}'s proof: a SIMD pragma's independence assertion cannot hold a
         workgroup barrier or a tile MMA construct, whatever their accesses. *)
      let construct (e : _ Affine.statement_effect) =
        match e.Affine.e_kind with
        | Affine.Barrier -> Some "a workgroup barrier"
        | Affine.Mma -> Some "a tile MMA construct"
        | Affine.Staged | Affine.Local_write _ | Affine.Local_read _ | Affine.Local_declare _
        | Affine.Scope_body | Affine.Merge_read _ ->
            None
      in
      let relations = Low_level.affine_relations loop in
      match List.find_map (snd relations) ~f:construct with
      | Some what -> Op_unknown ("the loop holds " ^ what)
      | None ->
          loop_verdict ~plc ~syms:[ index ]
            ~outside:(Hashtbl.create (module Int))
            ~licensed:(fun _ _ -> false)
            ~relations loop)
  | _ -> invalid_arg "Schedule.loop_iterations_independent: not a For_loop"

(* [Stage] legality: apply the op on a hermetic copy — [apply_stage]'s precondition surface (source
   unwritten and its staged reads statically through one index vector, tile loops
   enclosing/occurring with positive coefficients, the shared-mode workgroup-slot coverage rule, the
   hoisted/cooperative/swizzle contracts) is deterministic on the code, so a raising probe proves
   the candidate compile's apply raises too: [Op_illegal] with no transcription drift. The minted
   tile and its (key-weak) [Host_inits] entry become unreachable with the discarded copy.

   On success, the op's implicit contract — the staged tile covers the reads it replaces within the
   staging scope — is the containment query: every remapped read of the fresh tile must be covered
   by the load nest's prior writes ([Affine.read_covered_before]; edge-guarded loads included,
   mirroring guards-taken analyses). The loads copy a source the routine never writes (checked by
   apply) through the same per-axis index decomposition the reads use, so a covering write holds
   exactly the source cell the original read fetched — cell coverage implies value correctness here.
   A covered non-shared (packing) stage only inserts a serial per-thread copy nest over a [Local]
   tile: [Op_legal]. Shared staging additionally relies on barrier placement and launch-geometry
   uniformity validated downstream by [Low_level.validate_parallel], and hoisted staging on the
   link-time host-side packing program — neither is modeled by the queries, so those report
   [Op_unknown] (never a rejection). *)
let stage_legality ~shared ~hoisted (opt : Low_level.optimized) (op : optop) : op_verdict =
  let hermetic = Low_level.hermetic_copy opt in
  match probe_opt_op hermetic op with
  | Error cause -> Op_illegal (Schedule_outcome.detail_of_cause cause)
  | Ok staged -> (
      if hoisted then
        Op_unknown "hoisted packing's link-time host-side program is not modeled by the queries"
      else
        (* Stage mints its tile during apply. Prefer the newest new node if a probe registers other
           nodes as well, so hash traversal cannot choose the proof target. *)
        let tile =
          Map.keys staged.Low_level.traced_store
          |> List.filter ~f:(fun tn -> not (Map.mem opt.Low_level.traced_store tn))
          |> List.max_elt ~compare:Tn.compare
        in
        match tile with
        | None -> Op_unknown "staged tile not found in the probe (oracle limitation)"
        | Some tile -> (
            let accs = Low_level.affine_accesses staged.Low_level.llc in
            let tile_accs = List.filter accs ~f:(fun a -> Tn.equal a.Affine.a_tn tile) in
            let writes = List.filter tile_accs ~f:(fun a -> a.Affine.a_write) in
            let reads = List.filter tile_accs ~f:(fun a -> not a.Affine.a_write) in
            let uncovered =
              List.find_map reads ~f:(fun read ->
                  match
                    Affine.read_covered_before ~dims:(Lazy.force tile.Tn.dims) ~read ~writes ()
                  with
                  | `Covered -> None
                  | `Unknown witness -> Some witness)
            in
            match uncovered with
            | Some witness ->
                Op_unknown
                  (Stdlib.Format.asprintf "%a: a staged read is not proven covered by the loads: %s"
                     Tn.Debug_name.pp (Tn.debug_name tile) witness)
            | None ->
                if shared then
                  Op_unknown
                    "shared staging's barrier placement and launch-geometry uniformity are \
                     validated downstream (validate_parallel)"
                else Op_legal))

(* gh-ocannl-1231: the staging scope's invariant. A pipelined tile ({!Low_level.pipelined_tile}) is
   rendered with a buffer-selection term rotated by its rotor loop's serial counter, so the IR is
   renderable only while (1) every loop binding the rotor symbol is [Serial] — the rotation renders
   off the serial counter, a retyped rotor would freeze the selection — and (2) every read of the
   tile sits inside a rotor loop, where there is a rotor value to select the copy with (writes
   outside it are the prologue load, which fills copy 0). These are exactly the two positional facts
   [C_syntax] checks while rendering; stating them here, over the applied IR, refuses a move that
   breaks them before it costs a candidate compile — whatever the move's shape: a [Split] or a
   materializing [Unroll] of the rotor removes the rotor binder, an [Unroll] in place or a retype
   changes its kind. The renderer's declines are built from this type too
   ({!pipeline_violation_cause}), so the two sides share one vocabulary and one wording. *)
type pipeline_violation =
  | Read_outside_rotor of { tile : Tn.t; rotor : Indexing.symbol }
  | Rotor_not_serial of { tile : Tn.t; rotor : Indexing.symbol; axis : Low_level.axis_type }
[@@deriving sexp_of, variants]

let pipeline_violation_feature = function
  | Read_outside_rotor _ -> "pipelined tile read outside its rotor loop"
  | Rotor_not_serial _ -> "pipelined tile whose rotor loop is not Serial"

let pipeline_violation_message = function
  | Read_outside_rotor { tile; rotor } ->
      Stdlib.Format.asprintf
        "pipelined tile %a is read outside its rotor loop %s (the buffer rotation only remaps \
         reads within the staging scope)"
        Tn.Debug_name.pp (Tn.debug_name tile) (Indexing.symbol_ident rotor)
  | Rotor_not_serial { tile; rotor; axis } ->
      Stdlib.Format.asprintf "the rotor loop %s of pipelined tile %a is no longer Serial (it is %s)"
        (Indexing.symbol_ident rotor) Tn.Debug_name.pp (Tn.debug_name tile)
        (Sexp.to_string (Low_level.sexp_of_axis_type axis))

let pipeline_violation_cause ~site v =
  Schedule_outcome.Unsupported
    { feature = pipeline_violation_feature v; detail = site ^ ": " ^ pipeline_violation_message v }

let pipeline_violation (opt : Low_level.optimized) : pipeline_violation option =
  if Map.is_empty opt.Low_level.pipelined then None
  else
    let tiles = Map.to_alist opt.Low_level.pipelined in
    (* Walk [For_loop] statements including inside [Scan_loop] bodies (matching [affine_accesses]
       and [pp_scan_loop]), while skipping [Tile_mma.fallback] and scalars. *)
    let find_rotor_loops rotor llc =
      let rec go acc = function
        | Low_level.For_loop { index; body; _ } as loop ->
            let acc = if Indexing.equal_symbol index rotor then loop :: acc else acc in
            go acc body
        | Scan_loop { body; _ } -> go acc body
        | Tile_mma _ -> acc
        | other -> Low_level.fold_stmt_children ~stmt:go ~scalar:(fun acc _ -> acc) ~init:acc other
      in
      List.rev (go [] llc)
    in
    let not_serial =
      List.find_map tiles ~f:(fun (tile, { Low_level.pt_rotor = rotor; _ }) ->
          List.find_map (find_rotor_loops rotor opt.Low_level.llc) ~f:(function
            | Low_level.For_loop { axis = Low_level.Serial; _ } -> None
            | Low_level.For_loop { axis; _ } -> Some (Rotor_not_serial { tile; rotor; axis })
            | _ -> None))
    in
    match not_serial with
    | Some _ -> not_serial
    | None ->
        let accesses = Low_level.affine_accesses opt.Low_level.llc in
        List.find_map tiles ~f:(fun (tile, { Low_level.pt_rotor = rotor; _ }) ->
            if
              List.exists accesses ~f:(fun (a : _ Affine.access) ->
                  Tn.equal a.a_tn tile && (not a.a_write)
                  && not (Affine.Loop_chain.mem a.a_loops rotor))
            then Some (Read_outside_rotor { tile; rotor })
            else None)

(* gh-ocannl-1342: the fragment scope. [contract_tensorized_accumulator] marks a simdgroup fragment
   ([Low_level.optimized.simdgroup_fragments]) and brackets the contracted loop chain with a lane-0
   load of the fragment and a lane-0 store-back. [C_syntax] maps such a region to persistent
   intrinsic fragments only when it recognizes it: {!Low_level.fragment_region} (shared with the
   renderer and the cost model) at the head of a statement sequence, over a marked fragment.
   Everything about the region the backend hooks then judge (precisions, operand layouts) is
   capability, not structure, and stays the renderer's. *)

(* The [Tile_mma] statements into a fragment satisfying [into] in [c], in program order; fallbacks
   are not entered (they render instead of, not beside, the statement). *)
let fragment_tiles ~(into : Tn.t -> bool) (c : Low_level.t) : Low_level.t list =
  let open Low_level in
  let rec go acc = function
    | Tile_mma { d = d, _; _ } as tm -> if into d then tm :: acc else acc
    | llc -> fold_stmt_children ~stmt:go ~scalar:(fun acc _ -> acc) ~init:acc llc
  in
  List.rev (go [] c)

let recognize_fragment_scope ~(fragments : Set.M(Tn).t) (c : Low_level.t) :
    Low_level.fragment_region option =
  Option.filter (Low_level.fragment_region c) ~f:(fun r ->
      Set.mem fragments r.Low_level.fr_fragment)

(* The invariant: every [Tile_mma] into a marked fragment is the one statement of a scope the
   renderer recognizes. The renderer declines a tile outside one to the lane-0 scalar fallback,
   which compiles and computes the same values, so a move that breaks the invariant costs a
   candidate timing 2-3x slower than its parent (#1229's CUDA probe: 17 of 1204 round-1 candidates,
   all a materializing [Unroll]). The reasons say where the tile is relative to the fragment's
   load/store-back bracket. *)
type fragment_scope_violation =
  | Tile_replicated of { fragment : Tn.t; tiles : int }
  | Scope_not_leading of { fragment : Tn.t }
  | Tile_unbracketed of { fragment : Tn.t }
[@@deriving sexp_of, variants, equal]

let fragment_scope_violation_message = function
  | Tile_replicated { fragment; tiles } ->
      Stdlib.Format.asprintf
        "the scope of simdgroup fragment %a holds %d Tile_mma statements (the renderer maps a \
         fragment scope to exactly one; a materializing Unroll or a Partition of a loop inside the \
         scope replicates it), so each renders as the lane-0 scalar fallback"
        Tn.Debug_name.pp (Tn.debug_name fragment) tiles
  | Scope_not_leading { fragment } ->
      Stdlib.Format.asprintf
        "the scope of simdgroup fragment %a is intact but does not lead its statement sequence \
         (the renderer recognizes a scope only at the head of a sequence and renders the \
         statements after a recognized scope one by one; a materializing Unroll of a loop around \
         the scope leaves its copies there), so its Tile_mma renders as the lane-0 scalar fallback"
        Tn.Debug_name.pp (Tn.debug_name fragment)
  | Tile_unbracketed { fragment } ->
      Stdlib.Format.asprintf
        "a Tile_mma into simdgroup fragment %a has no recognizable fragment load and store-back \
         around it (a retyped copy or lane loop of the transfers, or a statement moved out of the \
         bracket), so it renders as the lane-0 scalar fallback"
        Tn.Debug_name.pp (Tn.debug_name fragment)

(* One violation per [Tile_mma] into a marked fragment that no recognized scope covers, in program
   order. Coverage is decided the way [C_syntax.pp_ll] reaches the recognizer: on a [Seq], the whole
   flattened sequence is tried; a recognized scope covers its tile and its trailing statements are
   rendered one by one; an unrecognized [Seq] renders its two halves. *)
let fragment_scope_violations (opt : Low_level.optimized) : fragment_scope_violation list =
  let open Low_level in
  let fragments = opt.simdgroup_fragments in
  if Set.is_empty fragments then []
  else
    let marked tn = Set.mem fragments tn in
    let covered = ref [] in
    let rec walk () c =
      match c with
      | Tile_mma _ -> ()
      | Seq (c1, c2) -> (
          match recognize_fragment_scope ~fragments c with
          | Some r ->
              covered := r.fr_tile :: !covered;
              walk () r.fr_reduction;
              List.iter r.fr_rest ~f:(walk ())
          | None ->
              walk () c1;
              walk () c2)
      | _ -> fold_stmt_children ~stmt:walk ~scalar:(fun () _ -> ()) ~init:() c
    in
    walk () opt.llc;
    (* Each tile's bracket: the fragment's load and the next store-back of the same fragment among
       the siblings of one statement sequence, with how many tiles into it they enclose. *)
    let brackets = ref [] in
    let rec scan () c =
      match c with
      | Tile_mma _ -> ()
      | Seq _ ->
          let lines = Array.of_list (nonempty_stmts c) in
          let len = Array.length lines in
          Array.iteri lines ~f:(fun p s ->
              match Low_level.fragment_transfer ~into_fragment:true s with
              | Some (_, _, fragment, _, _, _) when marked fragment ->
                  let rec close q =
                    if q >= len then None
                    else
                      match Low_level.fragment_transfer ~into_fragment:false lines.(q) with
                      | Some (_, _, back, _, _, _) when Tn.equal back fragment -> Some q
                      | _ -> (
                          match Low_level.fragment_transfer ~into_fragment:true lines.(q) with
                          | Some (_, _, again, _, _, _) when Tn.equal again fragment -> None
                          | _ -> close (q + 1))
                  in
                  Option.iter
                    (close (p + 1))
                    ~f:(fun q ->
                      let tiles =
                        List.concat_map
                          (Array.to_list (Array.sub lines ~pos:(p + 1) ~len:(q - p - 1)))
                          ~f:(fragment_tiles ~into:(Tn.equal fragment))
                      in
                      let n = List.length tiles in
                      List.iter tiles ~f:(fun t -> brackets := (t, (fragment, n)) :: !brackets))
              | _ -> ());
          Array.iter lines ~f:(scan ())
      | _ -> fold_stmt_children ~stmt:scan ~scalar:(fun () _ -> ()) ~init:() c
    in
    scan () opt.llc;
    List.filter_map (fragment_tiles ~into:marked opt.llc) ~f:(fun tile ->
        if List.mem !covered tile ~equal:phys_equal then None
        else
          match List.Assoc.find !brackets tile ~equal:phys_equal with
          | Some (fragment, n) when n > 1 -> Some (Tile_replicated { fragment; tiles = n })
          | Some (fragment, _) -> Some (Scope_not_leading { fragment })
          | None ->
              let fragment = match tile with Tile_mma { d = d, _; _ } -> d | _ -> assert false in
              Some (Tile_unbracketed { fragment }))

(* Whether some [Local_scope] body holds a loop: the only programs in which an op can add a
   scope-grammar violation (gh-ocannl-1467). The mints wrap only annotation-free single-statement
   accumulation nests, and every op that could put a hardware loop or an effect into a scope body
   acts on a loop the body holds: a [Retype]/[Split]/[Privatize]/[Tensorize] of it, a [Stage] whose
   loads sit at its tile loops. *)
let scope_bodies_hold_loops (llc : Low_level.t) : bool =
  let open Low_level in
  let rec stmt ~in_scope (llc : t) =
    match llc with
    | (For_loop _ | Scan_loop _) when in_scope -> true
    | _ -> exists_stmt_children ~stmt:(stmt ~in_scope) ~scalar llc
  and scalar (llsc : scalar_t) = exists_scalar_children ~stmt:(stmt ~in_scope:true) ~scalar llsc in
  stmt ~in_scope:false llc

(* The scopes' invariants as one op verdict: [Some (Op_illegal _)] when [op], applied to [opt],
   leaves IR that violates one. Applicability itself stays the op's own arm's question ([None] on a
   raising apply). The op is applied once, unchecked, and all three invariants judge that one
   result. Only [opt]'s store-mutating ops need the hermetic copy; the loop rewrites only rebuild
   [llc].

   The scope grammar (gh-ocannl-1467) comes first, judged as {!apply_opt_op} judges it — a violation
   of a kind absent from the input. This probe assumes entry purity (see {!op_legality}); the
   non-empty chain checks it even when the menu has already probed the op. The race queries below
   would call such an op legal (a [Grid] retype of a scope-nested loop) or unknown. It is asked only
   where {!scope_bodies_hold_loops}. The staging scope (gh-ocannl-1231) is checked over the applied
   IR outright: the renderer cannot render a violation at all. The fragment scope (gh-ocannl-1342)
   refuses an op that leaves MORE uncovered fragment tiles than it found: the renderer's fallback
   still renders an uncovered tile, so an IR that already has one (e.g. a hand-written schedule)
   does not make every later move illegal, while a seeded chain — checked op by op from code with no
   fragment — is refused at the very move that first leaves one. The check is backend-agnostic: on
   the C backends a scope and a bare tile render alike (both register-tile), so the refusal costs
   them only the materializing unrolls inside a scope, whose in-place [Unroll] twins stay
   admitted. *)
let scope_verdict ?(static_indices = []) (opt : Low_level.optimized) (op : optop) :
    op_verdict option =
  let pipelined = not (Map.is_empty opt.Low_level.pipelined) in
  let fragmented = not (Set.is_empty opt.Low_level.simdgroup_fragments) in
  let privatized = not (List.is_empty opt.Low_level.privatized_tiles) in
  let scoped = scope_bodies_hold_loops opt.Low_level.llc in
  if not (pipelined || fragmented || privatized || scoped) then None
  else
    let before = if fragmented then fragment_scope_violations opt else [] in
    let probe =
      match op with
      | Split _ | Swap _ | Retype _ | Unroll _ | Partition _ | Pad _ | Coalesce _ | Expand_zero _ ->
          opt
      | Stage _ | Privatize _ | Tensorize _ | Fold_mma _ | Fuse_epilogue _ | Split_reduce _ ->
          Low_level.hermetic_copy opt
    in
    match
      apply_opt_op_unchecked ~app:(start_application ~static_indices opt.Low_level.llc) probe op
    with
    | Error _ -> None
    | Ok applied -> (
        let grammar =
          if scoped then scope_grammar_added ~before:opt.Low_level.llc ~after:applied.Low_level.llc
          else None
        in
        match grammar with
        | Some v -> Some (Op_illegal (scope_grammar_message ~op v))
        | None -> (
            match if privatized then privatize_tile_violation applied else None with
            | Some v -> Some (Op_illegal (privatize_tile_violation_message ~op v))
            | None -> (
                match if pipelined then pipeline_violation applied else None with
                | Some v -> Some (Op_illegal (pipeline_violation_message v))
                | None ->
                    if not fragmented then None
                    else
                      let after = fragment_scope_violations applied in
                      if List.length after <= List.length before then None
                      else
                        (* The first violation the op added: [after] minus [before], as
                           multisets. *)
                        let added =
                          List.fold before ~init:after ~f:(fun remaining v ->
                              let rec drop = function
                                | [] -> []
                                | x :: xs ->
                                    if equal_fragment_scope_violation x v then xs else x :: drop xs
                              in
                              drop remaining)
                        in
                        Option.map (List.hd added) ~f:(fun v ->
                            Op_illegal (fragment_scope_violation_message v)))))

let access_legality (opt : Low_level.optimized) (op : optop) : op_verdict =
  let open Low_level in
  let hardware = function Grid | Workgroup -> true | _ -> false in
  let vectorized = function Vectorized -> true | _ -> false in
  (* Under the reassociation license (Vectorized retypes; Swap's accumulation contract), a
     read-modify-write's conflicts with itself and with its own same-cell read are the reduction
     dependence the license permits. Same-cell means the statement's OWN rhs read at the write's
     position ([Affine.same_statement], gh-561): an [If] condition's read no longer shares the
     guarded body's write path, and a read nested in a [Local_scope] body (which used to share a
     non-[Seq] statement's bare path) is not the rmw carrier either. *)
  let rmw_license (w : _ Affine.access) (x : _ Affine.access) =
    w.Affine.a_rmw
    && (phys_equal w x
       || (not x.Affine.a_write)
          && Affine.same_statement w.a_path x.Affine.a_path
          && Indexing.Index_vec.equal w.a_map x.a_map)
  in
  let none _ _ = false in
  match op with
  | Retype { axis; ty } ->
      if hardware ty then loops_independent opt ~syms:[ axis ] ~cross_nest:true ~licensed:none
      else if vectorized ty then
        (* Vectorized (like Swap below) only reorders within the nest; sibling statements still
           execute in serial program order, so the intra-nest scope is the whole obligation. *)
        loops_independent opt ~syms:[ axis ] ~cross_nest:false ~licensed:rmw_license
      else if equal_axis_type ty Workgroup_reduce then
        Op_unknown "Workgroup_reduce is the tensorization pipeline's domain"
      else Op_legal
  | Split { axis; outer; inner; _ } ->
      if hardware outer || hardware inner then
        loops_independent opt ~syms:[ axis ] ~cross_nest:true ~licensed:none
      else if vectorized outer || vectorized inner then
        loops_independent opt ~syms:[ axis ] ~cross_nest:false ~licensed:rmw_license
      else Op_legal
  | Unroll _ -> Op_legal
  | Partition _ ->
      (* Pure index-set reindexing: the segments run in the original order over the same points,
         with no hardware annotation and no reordering. *)
      Op_legal
  | Pad _ ->
      (* The pad iterations are no-ops (every effectful leaf statement is guarded), so the padded
         loop runs the original iterations in the original order. *)
      Op_legal
  | Coalesce _ -> (
      (* Pure reindexing: the merged loop runs the pair's iterations in the original order at the
         original addresses, so only applicability is in question -- the recognition is a pure
         function of the code, probed like [Split_reduce] below. *)
      match probe_opt_op opt op with
      | Error cause -> Op_illegal (Schedule_outcome.detail_of_cause cause)
      | Ok (_ : Low_level.optimized) -> Op_legal)
  | Swap { outer; inner } -> (
      (* Interchange reorders iterations; the optop contract licenses it for the
         associative-commutative accumulation patterns lowering emits (the rmw self-pairs). Beyond
         that license, prove that no write-involving pair can touch a common cell across different
         (outer, inner) iterations at all — then any order computes the same values. *)
      (* Interchange rewrites every copy of the outer loop, so every one of them must be the
         perfect nest the swap assumes. *)
      match find_loops outer opt.llc with
      | [] -> Op_unknown ("no loop binds " ^ Indexing.symbol_ident outer)
      | loops ->
          if
            List.for_all loops ~f:(function
              | Low_level.For_loop { body = Low_level.For_loop { index; _ }; _ } ->
                  Indexing.equal_symbol index inner
              | _ -> false)
          then loops_independent opt ~syms:[ outer; inner ] ~cross_nest:false ~licensed:rmw_license
          else Op_unknown "loops are not perfectly nested")
  | Tensorize { i; j; k; lane; simd_width; tile } -> (
      (* Role-assignment validity first: the micro-kernel recognition in [tensorize_llc] is a pure
         function of the code (given the routine's zero-fringe tiles), so probing it decides exactly
         whether the candidate compile's apply would raise — a proven [Op_illegal] with no
         transcription drift. This is the valuable pruner: of the role permutations the autotuner
         proposes per serial triple, the ones assigning the reduction loop to [i]/[j] (or an output
         loop to [k]) fail the accumulator/operand index discipline here — the [a_rmw]-carrying
         write must be indexed [..., i, j] with the [k] role absent, i.e. [k] is the only loop
         carrying the reduction dependence. Pad-guarded micro-kernels additionally require
         zero-fringe staged operands (gh-ocannl-485); the masked contraction's own site precondition
         is checked at apply, not probed here. *)
      match
        tensorize_llc
          ~zero_fringe:(Set.mem opt.Low_level.zero_fringe)
          ~i ~j ~k ~lane ~simd_width ~tile opt.llc
      with
      | Error cause -> Op_illegal (Schedule_outcome.detail_of_cause cause)
      | Ok (_ : Low_level.t * pad_mask list) ->
          (* Structure proven; the legality dimension is the affine query: the [Tile_mma] block
             distributes the [i x j] tile across the fresh hardware lane loop (whatever fragment
             mapping the intrinsic picks) and reassociates the [k] reduction — the same license as
             [Vectorized] retypes, discharged by the accumulator's rmw self-pairs. Pairing [i]/[j]
             as thread identity must leave every write-involving pair Disjoint or Same_thread, and
             the lane is a hardware axis, so cross-statement node sharing downgrades to [Op_unknown]
             exactly as for hardware retypes. *)
          loops_independent opt ~syms:[ i; j ] ~cross_nest:true ~licensed:rmw_license)
  | Stage { shared; hoisted; _ } -> stage_legality ~shared ~hoisted opt op
  | Split_reduce _ -> (
      (* Probe hermetically like [Stage]: the recognition in [apply_split_reduce] is a pure function
         of the code, so a raising apply is a proven [Op_illegal]. On structural success the op is
         semantics-preserving under the reduction-reassociation license (the same license as [Swap]
         of accumulations): it mints no hardware annotation itself — the block loop's later
         annotation is race-free by construction (its index pins the partials row) and is checked as
         its own op — and the combine order is a fixed function of the schedule. *)
      let hermetic = Low_level.hermetic_copy opt in
      match probe_opt_op hermetic op with
      | Error cause -> Op_illegal (Schedule_outcome.detail_of_cause cause)
      | Ok (_ : Low_level.optimized) -> Op_legal)
  | Privatize _ | Expand_zero _ | Fuse_epilogue _ | Fold_mma _ ->
      Op_unknown "not modeled by the oracle (the op's own preconditions apply)"

let facts_bind_kind (facts : Backend_intf.legality_facts) = function
  | `Grid -> facts.binds_grid
  | `Workgroup -> facts.binds_workgroup

let facts_bind_axis (facts : Backend_intf.legality_facts) = function
  | Low_level.Grid -> facts.binds_grid
  | Low_level.Workgroup | Low_level.Workgroup_reduce -> facts.binds_workgroup
  | Low_level.Serial | Low_level.Vectorized | Low_level.Unrolled -> false

let thread_storage_peek ~(workgroup_shared : Set.M(Tn).t) (plc : Tn.Placements.t) (tn : Tn.t) :
    Low_level.thread_storage =
  if Set.mem workgroup_shared tn then `Shared
  else if Tn.Placements.is_materialized_peek plc tn then `Device
  else `Thread

let format_binding_race ~site ~tn ~idcs ~reason =
  let cell =
    Stdlib.Format.asprintf "%a[%s]" Tn.Debug_name.pp (Tn.debug_name tn)
      (String.concat ~sep:", "
         (List.map (Indexing.Index_vec.to_list idcs) ~f:Affine.axis_index_to_string))
  in
  site ^ " writes " ^ cell ^ " from more than one thread: " ^ reason
  ^ ". A store to storage the threads share must own its cell: every active hardware slot needs a \
     bound loop enclosing it, and the cell's index map has to separate those loops' symbols over \
     every loop symbol in scope. Mentioning an axis is not separating it (acc[i + j] under two \
     bound axes collides); a guard pinning an axis to a literal is one thread along that axis \
     alone, and a cell it pins may not be touched by other threads from other statements. Keep the \
     loop Serial, index the cell by the thread, or stage per-thread cells with a pinned final \
     store (gh-ocannl-959)"

(* Move-local hardware-binding checks enabled when [?facts] binds the axis kind introduced by a
   [Retype] or [Split] (gh-ocannl-1463): 1. Outer-local write in an active (own live extent > 1)
   bound loop, via the shared {!Low_level.outer_local_write_in_hardware_loop} helper. 2. Single-move
   store separation ({!Low_level.unseparated_thread_write} with [active = []], preserving enclosing
   guards and ranges while never checking sibling-nest coverage) for bound [Grid]/[Workgroup] moves.
   [Retype] needs no IR application; only [Split] uses pure {!apply_split}. *)
let hardware_move_verdict ~(facts : Backend_intf.legality_facts) (opt : Low_level.optimized)
    (op : optop) : op_verdict option =
  let storage =
    thread_storage_peek ~workgroup_shared:opt.Low_level.workgroup_shared
      opt.Low_level.optimize_ctx.placements
  in
  let bound_thread_of axes =
    let pairs =
      List.filter_map axes ~f:(fun (a : Low_level.hardware_axis_info) ->
          if facts_bind_kind facts a.ha_kind then Some (a.ha_index, (a.ha_kind, a.ha_slot))
          else None)
    in
    fun s -> List.Assoc.find pairs s ~equal:Indexing.equal_symbol
  in
  match op with
  | Retype { axis; ty } when facts_bind_axis facts ty -> (
      match
        Low_level.outer_local_write_in_hardware_loop ~reassociable:Online_softmax.reassociable_local
          ~active_loop:(fun ~index ~axis:_ ~from_ ~to_ ~body:_ ->
            if Indexing.equal_symbol index axis && to_ - from_ + 1 > 1 then Some ty else None)
          opt.Low_level.llc
      with
      | Some (loop, axis, local) ->
          Some
            (Op_illegal
               (Low_level.parallel_violation_message
                  (Low_level.Outer_local_write_in_hardware_loop { loop; axis; local })))
      | None -> (
          match ty with
          | Low_level.Grid | Low_level.Workgroup -> (
              let kind =
                match ty with
                | Low_level.Grid -> `Grid
                | Low_level.Workgroup -> `Workgroup
                | _ -> assert false
              in
              let existing = bound_thread_of (Low_level.hardware_axes opt.Low_level.llc) in
              let thread s = if Indexing.equal_symbol s axis then Some (kind, 0) else existing s in
              match
                Low_level.unseparated_thread_write ~active:[] ~thread
                  ~deferred:(fun s -> not (Indexing.equal_symbol s axis))
                  ~storage opt.Low_level.llc
              with
              | None -> None
              | Some (tn, idcs, reason) ->
                  Some
                    (Op_illegal
                       (format_binding_race
                          ~site:
                            ("Schedule.Retype: hardware binding of " ^ Indexing.symbol_ident axis)
                          ~tn ~idcs ~reason)))
          | Low_level.Workgroup_reduce | Low_level.Serial | Low_level.Vectorized
          | Low_level.Unrolled ->
              None))
  | Split { axis; factor; outer; inner; outer_index; inner_index }
    when facts_bind_axis facts outer || facts_bind_axis facts inner -> (
      if List.is_empty (find_loops axis opt.Low_level.llc) then None
      else
        match
          apply_split ~axis ~factor ~outer ~inner ~outer_index ~inner_index opt.Low_level.llc
        with
        | Error _ -> None
        | Ok split_llc -> (
            let outer_bound = facts_bind_axis facts outer in
            let inner_bound = facts_bind_axis facts inner in
            match
              Low_level.outer_local_write_in_hardware_loop
                ~reassociable:Online_softmax.reassociable_local
                ~active_loop:(fun ~index ~axis:_ ~from_ ~to_ ~body:_ ->
                  if to_ - from_ + 1 <= 1 then None
                  else if outer_bound && Indexing.equal_symbol index outer_index then Some outer
                  else if inner_bound && Indexing.equal_symbol index inner_index then Some inner
                  else None)
                split_llc
            with
            | Some (loop, axis, local) ->
                Some
                  (Op_illegal
                     (Low_level.parallel_violation_message
                        (Low_level.Outer_local_write_in_hardware_loop { loop; axis; local })))
            | None -> (
                let is_sep_axis = function
                  | Low_level.Grid | Low_level.Workgroup -> true
                  | Low_level.Workgroup_reduce | Low_level.Serial | Low_level.Vectorized
                  | Low_level.Unrolled ->
                      false
                in
                let newly_bound =
                  (if outer_bound && is_sep_axis outer then [ outer_index ] else [])
                  @ if inner_bound && is_sep_axis inner then [ inner_index ] else []
                in
                if List.is_empty newly_bound then None
                else
                  let thread = bound_thread_of (Low_level.hardware_axes split_llc) in
                  match
                    Low_level.unseparated_thread_write ~active:[] ~thread
                      ~deferred:(fun s -> not (List.mem newly_bound s ~equal:Indexing.equal_symbol))
                      ~storage split_llc
                  with
                  | None -> None
                  | Some (tn, idcs, reason) ->
                      Some
                        (Op_illegal
                           (format_binding_race
                              ~site:
                                ("Schedule.Split: hardware binding of " ^ Indexing.symbol_ident axis)
                              ~tn ~idcs ~reason)))))
  | _ -> None

(* The staging-scope invariant first: a move that breaks it is unrenderable whatever the access
   queries would say about its races. *)
let op_legality ?facts ?(static_indices = []) (opt : Low_level.optimized) (op : optop) : op_verdict
    =
  match scope_verdict ~static_indices opt op with
  | Some v -> v
  | None -> (
      let v = access_legality opt op in
      match facts with
      | None -> v
      | Some facts -> (
          match hardware_move_verdict ~facts opt op with
          | None -> v
          | Some hv -> combine_verdicts v hv))

let schedule_legality ?facts ?(static_indices = []) (opt : Low_level.optimized) (sched : schedule) :
    (optop * op_verdict) list =
  let opt = Low_level.hermetic_copy opt in
  (* Applied the way {!apply_classified} applies it: an impure entry is refused before any op is
     probed (gh-ocannl-2314; untyped, so it propagates as the routine's fault rather than charging
     the first op with an [Op_illegal]), and every op sees the program the schedule started from as
     its [entry] ([Privatize] judges its tile width there). *)
  if not (List.is_empty sched) then
    check_entry_scope_purity ~caller:"Schedule.schedule_legality" opt.Low_level.llc;
  let app = start_application ~static_indices opt.Low_level.llc in
  let rec go opt acc = function
    | [] -> List.rev acc
    | op :: tl -> (
        let v = op_legality ?facts ~static_indices opt op in
        match v with
        | Op_illegal _ -> List.rev ((op, v) :: acc)
        | _ -> (
            match
              (* The fault seam, fired just before [apply_opt_op] as {!apply_classified}'s fold
                 fires it (gh-ocannl-2314); a returned [Error] reads as the op's own [Op_illegal]
                 and an untyped exception propagates. *)
              Result.bind (Stdlib.Domain.DLS.get transform_fault op) ~f:(fun () ->
                  apply_opt_op ~app opt op)
            with
            | Ok opt' -> go opt' ((op, v) :: acc) tl
            | Error cause ->
                (* Rendered as the exception {!apply} raises for it, so the message reads as before
                   gh-ocannl-1323; an untyped failure is a transform bug and propagates. *)
                let exn = Schedule_outcome.exception_of_cause cause in
                List.rev ((op, Op_illegal ("apply failed: " ^ Exn.to_string exn)) :: acc)))
  in
  go opt [] sched

(** {2 The default GPU annotator}

    The race-freedom argument behind [default_gpu] (contract in schedule.mli). Thread identity after
    annotation is the tuple of annotated-loop index values; per kernel:

    - A written node's every write vector contains each of its nest's chosen parallel symbols as a
      plain [Iterator] component, so equal components imply the same thread (injectivity) — and
      [Split]'s [factor*i_o + i_i] substitution preserves injectivity because [i_i < factor].
    - All accesses to a written node agree on every component that mentions a parallel symbol, so
      reads only ever hit the reading thread's own elements.
    - Cross-nest pairs over a written node (producer/consumer, WAW, WAR) must be {e aligned} (as the
      interface defines it), judged per dependency component: the nests transitively linked by such
      pairs. Aligned, each thread touches only its own elements in both nests, and a thread's writes
      are visible to its own later reads by program order, so values match the serial execution; the
      identical geometry emitted for the component's trimmed chains maps a hardware thread to the
      same chain-index tuple in every member nest. Statically-unknown ([Get_dynamic]) accesses never
      align. If no common trim depth >= 1 aligns every pair of the component, the analysis bails.
      Bare statements (outside every nest, executed unconditionally by every thread) have no
      parallel symbols, so a bare access to a nest-written node bails by the same rule.
      Non-materialized (routine-local) scratch is per-thread, hence exempt when its writes mention
      no parallel symbols (each thread writes its whole private copy); otherwise it needs alignment
      like a materialized node (each thread reads back exactly the slice of its private copy that it
      wrote).
    - Whole-node [Zero_out] of a materialized node, barriers, opaque [Staged_compilation],
      pre-existing hardware annotations, and materialized writes outside every nest all bail. *)

type access = {
  a_tn : Tn.t;
  a_idcs : Indexing.Index_vec.t;
  a_write : bool;
  a_dyn_axis : int option;
      (** The data-dependent component of a dynamic access ([Set_dynamic]/[Get_dynamic]'s
          [dyn_axis]; [a_idcs] holds a placeholder there), [None] for a static access — affine
          queries must treat that component as opaque ({!query_view}). *)
  a_vec : int option;
      (** [Set_from_vec]'s run length: [a_idcs] is the base of a run of that many flat cells, not a
          single cell — affine queries must treat the run as opaque ({!query_view}). *)
  a_val_syms : Indexing.symbol list;
      (** Writes only: loop symbols the written value depends on syntactically (index symbols of rhs
          reads, embedded indices, dynamic-index sub-expressions). Direct dependence only — a chain
          through another scratch node is not tracked. *)
}

exception Bail

(* Collects accesses of tensor nodes (not scalar scope-locals) in [llc]. Raises [Bail] on opaque or
   clearly unschedulable constructs. [depth] counts enclosing [Local_scope] bodies: materialized
   writes there are invisible to [validate_parallel]'s coverage check, so bail. *)
let scan_accesses plc ~local_syms (llc : Low_level.t) : access list =
  let open Low_level in
  let acc = ref [] in
  let add ~write ?dyn_axis ?vec ?(val_syms = []) tn idcs =
    acc :=
      {
        a_tn = tn;
        a_idcs = idcs;
        a_write = write;
        a_dyn_axis = dyn_axis;
        a_vec = vec;
        a_val_syms = val_syms;
      }
      :: !acc
  in
  (* Symbols the value of a setter depends on, syntactically; scope-locals resolve through the
     whole-kernel [local_syms] (a local may be assigned in another top-level statement). *)
  let scalar_syms = Low_level.scalar_value_syms ~locals:local_syms in
  let rec code ~depth () llc =
    (match classify_statement llc with
    (* Already-scheduled cooperative code: the default annotator leaves it alone. *)
    | Opaque_effect | Sync_effect | Cooperative_write _ -> raise Bail
    | Zero_write tn ->
        (* Zeroing per-thread scratch is safe: each thread zeroes its own copy. *)
        if Tn.Placements.is_materialized_peek plc tn then raise Bail
    | Structural -> (
        match llc with
        | For_loop { axis; _ } when not (equal_axis_type axis Serial) -> raise Bail
        | _ -> ())
    | Indexed_write (tn, _) | Dynamic_write tn -> (
        if depth > 0 && Tn.Placements.is_materialized_peek plc tn then raise Bail;
        match llc with
        | Set { idcs; llsc; _ } -> add ~write:true ~val_syms:(scalar_syms llsc) tn idcs
        | Set_dynamic { idcs; dyn_axis; dyn_value = v, _; llsc; _ } ->
            (* gh-466: the scatter's effective write index is not statically known. Registering it
               with its [~dyn_axis] makes the cross-nest alignment reject it, and the per-nest
               hazard analysis mask the dynamic component from the affine queries ([query_view]) —
               the deterministic no-atomics invariant: loops driving the dynamic index are never
               forced equal across threads, so they stay serial, while statically-pinning components
               (gh-484 task 2: the per-block partials row of [Split_reduce], the embedding-dim
               column) may parallelize. *)
            add ~write:true ~dyn_axis ~val_syms:(scalar_syms v @ scalar_syms llsc) tn idcs
        | Set_from_vec { idcs; length; arg = a, _; _ } ->
            add ~write:true ~vec:length ~val_syms:(scalar_syms a) tn idcs
        | _ -> raise Bail)
    | Benign | Local_write | Local_decl | Guard | Scan -> ());
    (* gh-ocannl-696: a [Scan_loop]'s own index is never a retype target (it is not a [For_loop]),
       and its body's accesses are registered like any serial loop's, so an ENCLOSING loop whose
       iterations the accesses prove independent keeps its hardware mapping -- the carried state is
       per-iteration scratch of that loop. *)
    fold_stmt_children ~stmt:(code ~depth) ~scalar:(scalar ~depth) ~init:() llc
  and scalar ~depth () (llsc : scalar_t) =
    match llsc with
    | Local_scope { body; _ } -> code ~depth:(depth + 1) () body
    | _ ->
        (match direct_read llsc with
        | Some (tn, idcs, Read_site.Static _) -> add ~write:false tn idcs
        | Some (tn, idcs, Read_site.Gather { dyn_axis; _ }) -> add ~write:false ~dyn_axis tn idcs
        | None -> ());
        fold_scalar_children ~stmt:(code ~depth) ~scalar:(scalar ~depth) ~init:() llsc
  in
  code ~depth:0 () llc;
  !acc

type nest_info = {
  n_loops : Low_level.t;  (** The nest statement itself ([For_loop] possibly under [If]). *)
  n_accesses : access list;
}

(* A loop nest: a [For_loop], possibly under [If]s. The nest's loops are its statement spine, here
   and in {!path_loops}: a loop in a condition's scope is a scalar's per-thread computation, never
   retyped (pinned in schedule_condition_walkers). *)
let rec is_nest : Low_level.t -> bool = function
  | For_loop _ -> true
  | If { body; _ } -> is_nest body
  | _ -> false

(* Top-level statements of the kernel: [For_loop] (possibly [If]-wrapped) statements become nests;
   everything else contributes to the "bare" pseudo-nest (executed unconditionally by every thread
   of the launch). *)
let split_nests plc (llc : Low_level.t) : nest_info list * access list =
  let open Low_level in
  let stmts = flat_lines [ llc ] in
  let local_syms = Low_level.scope_value_syms llc in
  let nests, bare =
    List.partition_map stmts ~f:(fun stmt ->
        if is_nest stmt then
          First { n_loops = stmt; n_accesses = scan_accesses plc ~local_syms stmt }
        else Second (scan_accesses plc ~local_syms stmt))
  in
  (nests, List.concat bare)

(* The affine-query view of an access (gh-ocannl-1162): a vectorized write is the base of a run of
   flat cells, and a dynamic access's [dyn_axis] component is a data-dependent row (the vector holds
   a placeholder there) — both are stated to {!Affine.view} as unknown, never written into the map,
   so the engine draws no (possibly wrong) disjointness or confinement conclusion from them while a
   flattened [Sub_axis] run keeps its real meaning. [range] (loop bounds) lets a run be proved not
   to spill out of its minor coordinate. *)
let query_view ~range (a : access) : Affine.coord array =
  Affine.view ~range ?dyn_axis:a.a_dyn_axis
    ?vec:(Option.map a.a_vec ~f:(fun length -> Affine.Run length))
    ~dims:(Lazy.force a.a_tn.Tn.dims) a.a_idcs

(* Whether a statement or scalar holds a loop: a [Local_scope] whose body loops counts. *)
let rec loops_in (llc : Low_level.t) =
  match llc with
  | For_loop _ | Scan_loop _ | Tile_mma _ | Staged_compilation _ -> true
  | _ -> Low_level.exists_stmt_children ~stmt:loops_in ~scalar:scalar_loops llc

and scalar_loops (llsc : Low_level.scalar_t) =
  Low_level.exists_scalar_children ~stmt:loops_in ~scalar:scalar_loops llsc

(* A preamble REDUCTION (gh-ocannl-1124): one serial loop from 0 whose body is a single loop-free
   accumulation into a scope local, [for e { acc := acc op contrib(e) }] -- the fused attention
   backward's [dp = sum_e dO . v] ahead of the dQ and dK nests' channel loop. Its symbol and extent.
   A scope local is thread-private, so under a lane every thread holds the whole sum whichever way
   it is computed: serially by each lane (the loop's plain meaning), or by the lanes together as a
   butterfly all-reduce ([Workgroup_reduce] over a local, see [C_syntax.try_lane_all_reduce]). Only
   the fused backward's own [dp] qualifies ({!Online_softmax.reassociable_local}): the all-reduce
   reassociates the reduction, and the license for that is the approximate-tier gate that minted the
   local, not the shape -- a program whose lowering happened to leave the same shape keeps its
   serial order and its plain plan. An inlined reduction in an expression (a [Local_scope] whose
   body loops, the recomputed [q . k]) is not one either: it stays refused, as stage 1 measured
   it. *)
let preamble_reduction (llc : Low_level.t) : (Indexing.symbol * int) option =
  match llc with
  | For_loop { index; from_ = 0; to_; body; axis = Serial } when to_ >= 0 -> (
      match Low_level.nonempty_stmts body with
      | [ Set_local (id, llsc) ]
        when Online_softmax.reassociable_local id.Low_level.tn
             && (not (scalar_loops llsc))
             && Option.is_some (Low_level.accum_local_update_parts ~id llsc) ->
          Some (index, to_ + 1)
      | _ -> None)
  | _ -> None

(* The single-child chain of [For_loop]s from the top of a nest, descending through [If] wrappers
   and comments; stops at the first branching ([Seq] with more than one non-comment statement).

   [~lanes:true] also descends a loop body that is cheap lane-uniform scalar work -- declarations
   and assignments of scope locals -- ahead of exactly one loop: the shape the online-softmax hoist
   leaves, [for t { p := P[.., t]; for e { O[.., e] += p * V[.., t, e] } }] (gh-ocannl-1003). The
   preamble's value depends only on loops enclosing it, so when a loop past it carries hardware
   geometry, every thread recomputes the same value into its own register; the loops past it are
   ordinary chain candidates of the same race analysis, whose thread identity is the tuple of chain
   symbols wherever in the nest they sit. Cheap means loop-free: that recomputation multiplies the
   preamble's work by the lane width, and a preamble holding an inlined reduction (a [Local_scope]
   whose body loops -- the recomputed score [q . k] when the recompute cap inlines it) turned a 1.5x
   step-time regression at seq 1024 on Metal, so such a preamble ends the path as before.

   [~preamble_reductions:true] (gh-ocannl-1124) additionally admits {!preamble_reduction} statements
   into that preamble: the fused backward's [dp], which the lanes either each recompute or compute
   together (see {!lane_geometry}). *)
let path_loops ?(lanes = false) ?(preamble_reductions = false) (nest : Low_level.t) :
    Low_level.t list =
  let open Low_level in
  let uniform = function
    | Declare_local _ -> true
    | Set_local (_, llsc) -> not (scalar_loops llsc)
    | For_loop _ as stmt when preamble_reductions -> Option.is_some (preamble_reduction stmt)
    | _ -> false
  in
  let rec go llc acc =
    match llc with
    | For_loop fc -> (
        let acc = llc :: acc in
        match nonempty_stmts fc.body with
        | [ single ] -> go single acc
        | stmts when lanes -> (
            match List.rev stmts with
            | (For_loop _ as inner) :: preamble when List.for_all preamble ~f:uniform ->
                go inner acc
            | _ -> List.rev acc)
        | _ -> List.rev acc)
    (* The spine, not the condition: see [is_nest]. *)
    | If { body; _ } -> go body acc
    | _ -> List.rev acc
  in
  go nest []

(* The preamble reductions of the preamble directly ahead of the loop [lane] on [nest]'s lane path
   ({!path_loops} [~lanes:true ~preamble_reductions:true]), in program order: the lane's siblings. A
   preamble deeper on the path sits under the lane, where a retype would nest a workgroup slot
   inside it; one higher up sits outside the serial loop the lane runs in. *)
let lane_preamble_reductions ~lane (nest : Low_level.t) : (Indexing.symbol * int) list =
  let open Low_level in
  let path = path_loops ~lanes:true ~preamble_reductions:true nest in
  List.concat_map path ~f:(function
    | For_loop fc -> (
        match List.rev (nonempty_stmts fc.body) with
        | For_loop inner :: (_ :: _ as rev_preamble) when Indexing.equal_symbol inner.index lane ->
            List.filter_map (List.rev rev_preamble) ~f:preamble_reduction
        | _ -> [])
    | _ -> [])

(* A loop of a nest's parallel chain ({!nest_chain}): its symbol and extent, and the [For_loop]
   statement itself, which the CPU preset's work gate reads ({!cpu_fork_join_loops}). *)
type chain_loop = { cl_index : Indexing.symbol; cl_extent : int; cl_stmt : Low_level.t }

(* A chain as its loops' symbols and extents, outermost first: what the lane planner and
   {!aligned_chains}' callers consume. *)
let chain_loops chain = List.map chain ~f:(fun l -> (l.cl_index, l.cl_extent))

(* One nest's parallelizable chain, before any cross-nest alignment: the outermost (up to
   [max_chain]) Serial path loops whose index occurs as a plain [Iterator] component in every
   materialized write vector of the nest -- or, under [shared_locals], of every write vector of a
   nest that writes only scratch. Also returns whether the nest writes a materialized node (the GPU
   analysis bails on such a nest with an empty chain).

   [shared_locals] is the CPU reading (gh-ocannl-1343): under the GPU reading a nest writing only
   scratch runs whole in every thread over a per-thread copy, so an empty chain is the safe default;
   on the C backends a serial nest runs once and [Local] scratch is ONE function-scope array, so the
   empty chain left a whole matmul serial whenever its product was a non-materialized intermediate.
   The C renderer's shared/privatization rule for locals under a pool-parallel [Grid] loop
   ([C_syntax.parallel_grid_safe]) stays the final word on whether the loop renders in parallel. *)
let nest_chain ~plc ~lanes ~preamble_reductions ~shared_locals ~select_chain ~max_chain
    (n : nest_info) : chain_loop list * bool =
  let open Low_level in
  let mat_writes =
    List.filter n.n_accesses ~f:(fun a ->
        a.a_write && Tn.Placements.is_materialized_peek plc a.a_tn)
  in
  let owned_writes =
    if shared_locals && List.is_empty mat_writes then
      List.filter n.n_accesses ~f:(fun a -> a.a_write)
    else mat_writes
  in
  let qualifies s =
    (not (List.is_empty owned_writes))
    && List.for_all owned_writes ~f:(fun a ->
        Indexing.Index_vec.exists a.a_idcs ~f:(fun idx ->
            Indexing.equal_axis_index idx (Indexing.Iterator s)))
  in
  let chain =
    List.filter_map (path_loops ~lanes ~preamble_reductions n.n_loops) ~f:(function
      | For_loop fc as stmt when fc.from_ = 0 && qualifies fc.index ->
          (* A loop whose extent [to_ + 1] is not representable declines like a non-qualifying one:
             no [chain_loop] holds a wrapped extent. *)
          Option.map (Indexing.Checked.Int.add fc.to_ 1) ~f:(fun cl_extent ->
              { cl_index = fc.index; cl_extent; cl_stmt = stmt })
      | _ -> None)
    |> select_chain
    |> fun l -> List.take l max_chain
  in
  (chain, not (List.is_empty mat_writes))

(* The per-nest hazard analysis over parallel symbols [syms] (see the module comment for the safety
   argument): concurrent iterations of [syms] must not conflict on any written node. Raises [Bail]
   when the nest is not provably independent over them. *)
let nest_hazards ~plc (n : nest_info) (syms : Indexing.symbol list) : unit =
  (* gh-ocannl-1463: a loop whose live body writes a scope local declared outside it cannot be
     parallelized without breaking loop-carried / escaping scalar state; bail before proposing
     hardware annotations that [Low_level.validate_parallel] refuses. *)
  (if Low_level.has_set_local n.n_loops then
     let _, effects = Low_level.affine_relations n.n_loops in
     let binders = Low_level.local_binders_of_effects effects in
     if
       List.exists effects ~f:(fun (e : _ Affine.statement_effect) ->
           match e.Affine.e_kind with
           | Affine.Local_write { local_tn; local_id } when Affine.loops_live e.Affine.e_loops ->
               let id = { Low_level.tn = local_tn; scope_id = local_id } in
               List.exists syms ~f:(fun sym ->
                   Affine.Loop_chain.mem e.Affine.e_loops sym
                   && not (Low_level.local_bound_in_loop binders ~loop_index:sym id))
           | Affine.Local_write _ | Affine.Local_declare _ | Affine.Local_read _ | Affine.Scope_body
           | Affine.Merge_read _ | Affine.Barrier | Affine.Staged | Affine.Mma ->
               false)
     then raise Bail);
  let env = Low_level.loop_ranges n.n_loops in
  let range = Affine.Loop_ranges.find env in
  let dup = Affine.Loop_ranges.mem env in
  let pairs = List.map syms ~f:(fun s -> (s, s)) in
  (* The agreement rule: all accesses agree on every component that mentions a parallel symbol. For
     materialized nodes it is the legacy (procedural) special case of the affine conflict query,
     kept for [legality_crosscheck]; for non-materialized (per-thread copy) scratch it IS the rule
     (see [pair_aligned_procedural]'s note). *)
  let agreement_ok accs =
    let rank = List.fold accs ~init:0 ~f:(fun m a -> max m (Indexing.Index_vec.length a.a_idcs)) in
    let ok = ref true in
    for p = 0 to rank - 1 do
      let comps =
        List.map accs ~f:(fun a ->
            if p < Indexing.Index_vec.length a.a_idcs then Indexing.Index_vec.get a.a_idcs p
            else Indexing.Fixed_idx 0)
      in
      if List.exists comps ~f:(Indexing.axis_index_mentions_any syms) then
        match comps with
        | [] -> ()
        | c0 :: rest ->
            if not (List.for_all rest ~f:(Indexing.equal_axis_index c0)) then ok := false
    done;
    !ok
  in
  List.iter
    (accesses_by_node (List.rev n.n_accesses) ~node:(fun a -> a.a_tn))
    ~f:(fun reversed ->
      let accs = List.rev reversed in
      let written = List.exists accs ~f:(fun a -> a.a_write) in
      if written then
        let is_mat = Tn.Placements.is_materialized_peek plc (List.hd_exn accs).a_tn in
        let chain_relevant =
          List.exists accs ~f:(fun a ->
              Indexing.Index_vec.exists a.a_idcs ~f:(Indexing.axis_index_mentions_any syms))
        in
        if is_mat || chain_relevant then (
          let has_dynamic = List.exists accs ~f:(fun a -> Option.is_some a.a_dyn_axis) in
          (* gh-484 (task 2, unbailing the gh-466 scatter): dynamic accesses of a materialized node
             no longer bail wholesale. The dynamic component is an unknown coordinate of
             [query_view], so the conflict query decides from the statically-known ones: a chain
             symbol pinning a same-position plain component of every access confines conflicts to
             its own thread (the per-block partials row of [Split_reduce], the embedding-dim column
             of the scatter), while loops driving the dynamic index are never forced equal across
             threads and stay serial. Per-thread (non-materialized) scratch keeps bailing: its
             containment rule ("reads hit exactly the cells the same thread wrote") is
             order-sensitive and unknowable under data-dependent rows. *)
          if has_dynamic && not is_mat then raise Bail;
          if is_mat then (
            (* Materialized: genuine shared memory — the affine conflict query decides. Every pair
               involving a write must have its conflicts confined to one thread of the chain tuple,
               or be disjoint outright. *)
            let witness = ref "" in
            let query_safe =
              List.for_all accs ~f:(fun w ->
                  (not w.a_write)
                  || List.for_all accs ~f:(fun x ->
                      match
                        Affine.pair_conflict ~left_range:range ~right_range:range ~dup_left:dup
                          ~dup_right:dup ~pairs ~left:(query_view ~range w)
                          ~right:(query_view ~range x)
                      with
                      | Affine.Disjoint | Affine.Same_thread -> true
                      | Affine.Cross_thread wit ->
                          witness := wit;
                          false))
            in
            (* The procedural agreement rule does not model dynamic accesses (it never ran on them —
               they used to bail first), so the crosscheck compares only static nodes. *)
            if not has_dynamic then
              Affine.crosscheck ~site:"schedule per-nest hazard"
                ~context:(fun () ->
                  Stdlib.Format.asprintf "%a" Tn.Debug_name.pp
                    (Tn.debug_name (List.hd_exn accs).a_tn))
                ~procedural_safe:(fun () -> agreement_ok accs)
                ~query_safe ~witness:!witness;
            if not query_safe then raise Bail)
          else if not (agreement_ok accs) then raise Bail))

(* Shared analysis of the default annotator presets (schedule-ir-optops §6): per top-level nest, the
   parallelizable chain of outermost Serial path loops, validated by the conservative race analysis
   (see {!default_gpu}'s doc). Nests linked by cross-nest dependencies keep a common aligned prefix
   of their chains (see the module comment). Raises [Bail] when any check fails.

   [max_chain] caps the per-nest chain length. The default 2 is the two-loop presets' shape — each
   annotated nest carries exactly one Grid and one Workgroup loop; the lane plans of
   {!default_gpu_presets} (gh-ocannl-1133) analyze uncapped and map every returned loop. A sketch
   pipeline supplying its own geometry per chain position (gh-ocannl-521 companion coverage, via
   {!aligned_chains}) is not bound by that shape and passes its site's arity. [select_chain] chooses
   a suffix before the cap and every ownership check; the GPU preset uses it to look past small
   leading axes. A batched matmul's chain is batch loops plus row plus column (gh-ocannl-569 —
   capping at 2 made every rank-3+ site's companion coverage decline, serializing the axis whose
   spreading the hardware wanted most). The alignment rule is arity-independent; a longer chain only
   asks the same per-position question more times. [lanes] reads chains through {!path_loops}' lane
   extension (the GPU preset's lane geometry, see {!lane_geometry}). The CPU preset does not use
   this analysis ({!cpu_fork_join_loops}). *)
let analyze_parallel_chains ?(max_chain = 2) ?(select_chain = Fn.id) ?(lanes = false)
    ?(preamble_reductions = false) (opt : Low_level.optimized) : chain_loop list list =
  let open Low_level in
  let plc = opt.optimize_ctx.placements in
  let nests, bare = split_nests plc opt.llc in
  (* Bare materialized writes cannot be covered by annotated loops. *)
  if List.exists bare ~f:(fun a -> a.a_write && Tn.Placements.is_materialized_peek plc a.a_tn) then
    raise Bail;
  (* Chains: per nest, the outermost (up to [max_chain]) Serial path loops whose index occurs as a
     plain [Iterator] component in every materialized write vector of the nest. *)
  let chains =
    List.map nests ~f:(fun n ->
        let chain, has_mat_writes =
          nest_chain ~plc ~lanes ~preamble_reductions ~shared_locals:false ~select_chain ~max_chain
            n
        in
        if List.is_empty chain && has_mat_writes then raise Bail;
        chain)
  in
  let chain_syms chain = List.map chain ~f:(fun l -> l.cl_index) in
  (* Access groups: the nests plus the bare pseudo-group (executed unconditionally, no chain). *)
  let groups =
    Array.of_list (List.map2_exn nests chains ~f:(fun n c -> (n.n_accesses, c)) @ [ (bare, []) ])
  in
  let n_groups = Array.length groups in
  let group_tbls =
    Array.map groups ~f:(fun (accs, _) ->
        let tbl = Hashtbl.create (module Int) in
        List.iter accs ~f:(fun a -> Hashtbl.add_multi tbl ~key:a.a_tn.Tn.uid ~data:a);
        tbl)
  in
  let full_syms = Array.map groups ~f:(fun (_, c) -> chain_syms c) in
  let sym_arr = Array.map full_syms ~f:Array.of_list in
  let extent_arr =
    Array.map groups ~f:(fun (_, c) -> Array.of_list_map c ~f:(fun l -> l.cl_extent))
  in
  (* Per-group loop-bound environments (the bare pseudo-group binds no loops): the box domains for
     the affine conflict queries below. *)
  let env_arr =
    Array.of_list
      (List.map nests ~f:(fun n -> Low_level.loop_ranges n.n_loops) @ [ Affine.Loop_ranges.empty ])
  in
  (* Cross-group dependency edges (module comment, aligned cross-nest parallelism): a node written
     in one group and touched in another must have all its write/access pairs aligned — unless it is
     per-thread scratch whose writes never mention the writer's parallel symbols (every thread then
     writes its whole private copy, and cross-nest reads are per-thread coherent regardless of
     geometry). *)
  let edges = ref [] in
  for i = 0 to n_groups - 1 do
    for j = i + 1 to n_groups - 1 do
      Hashtbl.iteri group_tbls.(i) ~f:(fun ~key:uid ~data:accs_i ->
          match Hashtbl.find group_tbls.(j) uid with
          | None -> ()
          | Some accs_j ->
              let writes_mention accs syms =
                (* Cell mention, or unpinned value mention: a per-thread copy written with a value
                   depending on a chain symbol that does not also pin the cell diverges from the
                   serial last-writer (see [value_invariant_ok] below), so such scratch cannot be
                   exempt from the cross-nest edge either. *)
                List.exists accs ~f:(fun a ->
                    a.a_write
                    && (Indexing.Index_vec.exists a.a_idcs
                          ~f:(Indexing.axis_index_mentions_any syms)
                       || List.exists a.a_val_syms ~f:(fun s ->
                           List.mem syms s ~equal:Indexing.equal_symbol
                           && not
                                (Indexing.Index_vec.exists a.a_idcs
                                   ~f:(Indexing.axis_index_mentions_any [ s ])))))
              in
              if
                (List.exists accs_i ~f:(fun a -> a.a_write)
                || List.exists accs_j ~f:(fun a -> a.a_write))
                && (Tn.Placements.is_materialized_peek plc (List.hd_exn accs_i).a_tn
                   || writes_mention accs_i full_syms.(i)
                   || writes_mention accs_j full_syms.(j))
              then edges := (i, j, uid) :: !edges)
    done
  done;
  (* [trims.(g)]: how many chain loops group [g] keeps; alignment may lower it (uniformly per
     dependency component, so the annotator emits identical geometry for linked nests). *)
  let trims = Array.map groups ~f:(fun (_, c) -> List.length c) in
  if not (List.is_empty !edges) then (
    let parent = Array.init n_groups ~f:Fn.id in
    let rec find x =
      if parent.(x) = x then x
      else (
        parent.(x) <- find parent.(x);
        parent.(x))
    in
    List.iter !edges ~f:(fun (i, j, _) ->
        let ri = find i and rj = find j in
        if ri <> rj then parent.(ri) <- rj);
    (* One write/access pair at trim depth [l]: statically-known indices; per axis position,
       parallel symbols are mentioned on both sides or neither; where both, plain [Iterator]s at the
       same chain position (extents are equal by the [l_max] prefix rule below). For materialized
       nodes this is the legacy (procedural) special case of the affine conflict query and is kept
       for [legality_crosscheck]; for non-materialized (per-thread copy) scratch it IS the rule —
       "reads hit exactly the cells the same thread writes" is an order-sensitive per-thread-copy
       fact, not a shared-memory conflict, so it is not subsumed by [Affine.pair_conflict]. *)
    let pair_aligned_procedural ~l gi gj (a : access) (b : access) =
      Option.is_none a.a_dyn_axis && Option.is_none b.a_dyn_axis
      &&
      let syms_i = List.take full_syms.(gi) l and syms_j = List.take full_syms.(gj) l in
      let pos g s =
        Array.findi sym_arr.(g) ~f:(fun k s' -> k < l && Indexing.equal_symbol s s')
        |> Option.map ~f:fst
      in
      let comp idcs p =
        if p < Indexing.Index_vec.length idcs then Indexing.Index_vec.get idcs p
        else Indexing.Fixed_idx 0
      in
      let rank = max (Indexing.Index_vec.length a.a_idcs) (Indexing.Index_vec.length b.a_idcs) in
      let aligned_at p =
        let ci = comp a.a_idcs p and cj = comp b.a_idcs p in
        match
          (Indexing.axis_index_mentions_any syms_i ci, Indexing.axis_index_mentions_any syms_j cj)
        with
        | false, false -> true
        | true, true -> (
            match (ci, cj) with
            | Indexing.Iterator si, Indexing.Iterator sj -> (
                match (pos gi si, pos gj sj) with Some ki, Some kj -> ki = kj | _ -> false)
            (* An [Affine] over a parallel symbol is never a plain aligned slice. *)
            | _ -> false)
        | _ -> false
      in
      List.for_all (List.init rank ~f:Fn.id) ~f:aligned_at
    in
    (* Materialized edges: the affine conflict query decides — conflicts between the two nests'
       accesses must be confined to a single hardware thread (the paired trimmed-chain symbols) or
       be disjoint outright (which also admits pairs the procedural rule could only decline, e.g.
       constant-offset or strided-disjoint slices). *)
    let pair_aligned_query ~l gi gj (a : access) (b : access) =
      Option.is_none a.a_dyn_axis && Option.is_none b.a_dyn_axis
      &&
      (* Each nest ranges its own symbols: two nests may bind one symbol with different bounds, and
         one nest's bounds would drop the other's values (gh-ocannl-1282). *)
      let range g = Affine.Loop_ranges.find env_arr.(g) in
      let dup g = Affine.Loop_ranges.mem env_arr.(g) in
      let pairs = List.zip_exn (List.take full_syms.(gi) l) (List.take full_syms.(gj) l) in
      let verdict =
        Affine.pair_conflict ~left_range:(range gi) ~right_range:(range gj) ~dup_left:(dup gi)
          ~dup_right:(dup gj) ~pairs
          ~left:(query_view ~range:(range gi) a)
          ~right:(query_view ~range:(range gj) b)
      in
      let query_safe = match verdict with Affine.Cross_thread _ -> false | _ -> true in
      Affine.crosscheck ~site:"schedule cross-nest alignment"
        ~context:(fun () -> Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name a.a_tn))
        ~procedural_safe:(fun () -> pair_aligned_procedural ~l gi gj a b)
        ~query_safe
        ~witness:(match verdict with Affine.Cross_thread w -> w | _ -> "");
      query_safe
    in
    let edge_aligned ~l (i, j, uid) =
      let accs_i = Hashtbl.find_multi group_tbls.(i) uid
      and accs_j = Hashtbl.find_multi group_tbls.(j) uid in
      let is_mat = Tn.Placements.is_materialized_peek plc (List.hd_exn accs_i).a_tn in
      let pair_aligned = if is_mat then pair_aligned_query else pair_aligned_procedural in
      (* Per-thread copies of statement-crossing scratch: a consumer thread's copy holds its own
         chunk's last value, while the serial reference holds the last chunk's — they coincide only
         when the written value cannot vary across the chunks writing the same cell. At trim level
         [l], every write's value symbols must avoid the writer's parallel symbols unless they also
         pin the written cell (then only the reader's own thread wrote it). The search over [l]
         serializes the offending chain loop. Syntactic, direct dependence only. *)
      let value_invariant_ok =
        is_mat
        || List.for_all
             [ (accs_i, i); (accs_j, j) ]
             ~f:(fun (accs, g) ->
               let syms = List.take full_syms.(g) l in
               List.for_all accs ~f:(fun a ->
                   (not a.a_write)
                   || List.for_all a.a_val_syms ~f:(fun s ->
                       (not (List.mem syms s ~equal:Indexing.equal_symbol))
                       || Indexing.Index_vec.exists a.a_idcs
                            ~f:(Indexing.axis_index_mentions_any [ s ]))))
      in
      value_invariant_ok
      && List.for_all accs_i ~f:(fun a ->
          List.for_all accs_j ~f:(fun b ->
              (not (a.a_write || b.a_write)) || pair_aligned ~l i j a b))
    in
    let comps = Hashtbl.create (module Int) in
    Array.iteri parent ~f:(fun g _ -> Hashtbl.add_multi comps ~key:(find g) ~data:g);
    Hashtbl.iteri comps ~f:(fun ~key:root ~data:members ->
        if List.length members > 1 then
          let comp_edges = List.filter !edges ~f:(fun (i, _, _) -> find i = root) in
          (* Longest prefix of the members' chains with pointwise-equal extents: the geometry must
             be identical for the thread->iteration maps to coincide across the component (a 1-loop
             chain splits Grid x Workgroup while a 2-loop chain retypes in place, so even a shared
             axis maps differently across different chain shapes). *)
          let l_max =
            List.fold members ~init:max_chain ~f:(fun m g -> min m (Array.length extent_arr.(g)))
          in
          let ext_eq k =
            match members with
            | [] -> true
            | g0 :: rest -> List.for_all rest ~f:(fun g -> extent_arr.(g).(k) = extent_arr.(g0).(k))
          in
          let rec agree k = if k >= l_max || not (ext_eq k) then k else agree (k + 1) in
          let l_max = agree 0 in
          let rec search l =
            if l < 1 then raise Bail
            else if List.for_all comp_edges ~f:(edge_aligned ~l) then
              List.iter members ~f:(fun g -> trims.(g) <- l)
            else search (l - 1)
          in
          search l_max));
  let chains = List.mapi chains ~f:(fun i c -> List.take c trims.(i)) in
  (* Per-nest hazard analysis over the final (possibly trimmed) parallel symbols (see the module
     comment for the safety argument). *)
  List.iter2_exn nests chains ~f:(fun n chain -> nest_hazards ~plc n (chain_syms chain));
  chains

(* gh-494 waypoint 2: the per-thread-copy scratch rule, recomputed as same-thread containment
   queries over a whole kernel's code and compared under [legality_crosscheck]. Each nest's final
   (trimmed) chain symbols are renamed to canonical thread symbols — positional pairing, which is
   the annotator's thread identity across aligned nests — turning "each thread reads only cells it
   wrote itself, earlier in its own serial chunk" into exactly the engine's shared-parameter
   cancellation plus statement-order visibility (an unaligned nest's chain loops keep distinct
   bounds, fail the common-prefix test, and decline as residual thread parameters). Called from the
   default annotators after {!analyze_parallel_chains} accepted the kernel (not from its partial
   per-statement invocations, whose code excludes cross-step writes), so the procedural side is a
   constant accept: a raise means an accepted schedule contains a read of per-thread scratch not
   provably covered by the same thread's earlier writes. Nodes with dynamic accesses are skipped
   (scatter into scratch: statically unknown cells). *)
let crosscheck_scratch_containment (opt : Low_level.optimized) (chains : chain_loop list list) :
    unit =
  if Lazy.force Affine.crosscheck_enabled then (
    let open Low_level in
    let plc = opt.optimize_ctx.placements in
    let nests, _bare = split_nests plc opt.llc in
    let stmts = flat_lines [ opt.llc ] in
    let chain_syms chain = List.map chain ~f:(fun l -> l.cl_index) in
    (* Canonical thread symbols: per chain position, the first nest's symbol (no fresh symbols —
       allocating here would drift symbol numbering when the crosscheck is enabled). Symbols are
       unique per loop construct, so a canonical symbol cannot occur in another nest already. *)
    let max_len = List.fold chains ~init:0 ~f:(fun m c -> max m (List.length c)) in
    let canon = Array.create ~len:max_len None in
    List.iter chains ~f:(fun chain ->
        List.iteri (chain_syms chain) ~f:(fun k s ->
            if Option.is_none canon.(k) then canon.(k) <- Some s));
    let renames =
      List.map2_exn nests chains ~f:(fun n chain ->
          let idx, _ = Option.value_exn (List.findi stmts ~f:(fun _ s -> phys_equal s n.n_loops)) in
          (idx, List.mapi (chain_syms chain) ~f:(fun k s -> (s, Option.value_exn canon.(k)))))
    in
    let rename_sym m s =
      List.Assoc.find m s ~equal:Indexing.equal_symbol |> Option.value ~default:s
    in
    let rename_idx m (idx : Indexing.axis_index) =
      match idx with
      | Indexing.Iterator s -> Indexing.Iterator (rename_sym m s)
      | Indexing.Affine { symbols; offset } ->
          Indexing.affine ~symbols:(List.map symbols ~f:(fun (c, s) -> (c, rename_sym m s))) ~offset
      | Indexing.Fixed_idx _ | Indexing.Sub_axis -> idx
      | Indexing.Concat syms -> Indexing.Concat (List.map syms ~f:(rename_sym m))
    in
    let accs =
      List.map (Low_level.affine_accesses opt.llc) ~f:(fun a ->
          match a.Affine.a_path with
          | Affine.Stmt g :: _ -> (
              match List.Assoc.find renames g ~equal:Int.equal with
              | None -> a
              | Some m ->
                  {
                    a with
                    Affine.a_map = Indexing.Index_vec.map a.Affine.a_map ~f:(rename_idx m);
                    a_loops = Affine.Loop_chain.map_symbols_exn a.a_loops ~f:(rename_sym m);
                    a_val_syms = List.map a.a_val_syms ~f:(rename_sym m);
                  })
          | _ -> a)
    in
    let thread s =
      Array.exists canon ~f:(function Some c -> Indexing.equal_symbol c s | None -> false)
    in
    List.iter
      (accesses_by_node accs ~node:(fun a -> a.Affine.a_tn))
      ~f:(fun accs ->
        let accs = List.rev accs in
        let tn = (List.hd_exn accs).Affine.a_tn in
        if
          (not (Tn.Placements.is_materialized_peek plc tn))
          && List.exists accs ~f:(fun a -> a.Affine.a_write)
          && not (List.exists accs ~f:(fun a -> Option.is_some a.Affine.a_dyn_axis))
        then
          let writes = List.filter accs ~f:(fun a -> a.Affine.a_write) in
          let head = Affine.stmt_head in
          let witness = ref "" in
          (* The value side of the per-thread-copy semantics (see [read_covered_before]'s doc): a
             write covering reads in other top-level statements must have every thread symbol that
             feeds its value also pin the written cell. *)
          let value_ok =
            List.for_all writes ~f:(fun w ->
                let crossing =
                  List.exists accs ~f:(fun r ->
                      (not r.Affine.a_write)
                      && not ([%equal: int option] (head r.a_path) (head w.Affine.a_path)))
                in
                (not crossing)
                || List.for_all w.Affine.a_val_syms ~f:(fun s ->
                    (not (thread s))
                    || Indexing.Index_vec.exists w.a_map ~f:(fun idx ->
                        match idx with
                        | Indexing.Iterator s' -> Indexing.equal_symbol s s'
                        | Indexing.Affine { symbols; _ } ->
                            List.exists symbols ~f:(fun (_, s') -> Indexing.equal_symbol s s')
                        | _ -> false))
                ||
                (witness := "thread-variant value in statement-crossing scratch write";
                 false))
          in
          let query_safe =
            value_ok
            && List.for_all accs ~f:(fun r ->
                r.Affine.a_write
                ||
                match
                  Affine.read_covered_before ~thread ~dims:(Lazy.force tn.Tn.dims) ~read:r ~writes
                    ()
                with
                | `Covered -> true
                | `Unknown w ->
                    witness := w;
                    false)
          in
          Affine.crosscheck ~site:"schedule per-thread scratch containment"
            ~context:(fun () -> Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name tn))
            ~procedural_safe:(fun () -> true)
            ~query_safe ~witness:!witness))

(* Parallel iterations a chain covers; [None] when the product is not representable. *)
let chain_size chain = Indexing.Checked.Int.product (List.map chain ~f:(fun l -> l.cl_extent))

(* Threshold helper: skip kernels whose largest parallelizable nest is too small to pay for a launch
   (GPU; the CPU preset gates per dispatch on work instead, gh-ocannl-1458). A chain too large to
   count clears any threshold. *)
let max_parallel_size chains =
  List.fold chains ~init:0 ~f:(fun m chain ->
      max m (Option.value ~default:Int.max_value (chain_size chain)))

(* The default annotators' cross-nest analysis, exposed as data instead of as a preset schedule
   (gh-ocannl-521). A sketch pipeline that annotates one nest by construction needs the SAME facts
   to cover the routine's other nests — which nests exist, and which of their outermost loops may
   carry hardware geometry aligned with the site's — but not the presets' choice of geometry, which
   is Grid/Workgroup-per-nest and cannot express a tensorized nest's slot structure. Returning the
   trimmed chains lets the caller supply its own geometry per chain position while the alignment
   (positional thread identity across linked nests, equal extents within a dependency component)
   stays this module's rule. *)
let aligned_chains ?max_chain ?(expanded_zeros = []) (opt : Low_level.optimized) :
    (Low_level.t * (Indexing.symbol * int) list) list option =
  (* A whole-node [Zero_out] of a materialized node is a bare materialized write, which the analysis
     rejects outright — but a caller that pairs this query with {!Expand_zero} turns it into a
     per-element nest carrying the caller's own geometry before the code is validated, so it is not
     the bare write the rule is about. Drop only materialized [Zero_out] statements: a
     non-materialized [Zero_out] does not bail {!analyze_parallel_chains}, keeps the same empty
     chain/edge behavior as an expanded scratch zero nest, and is the prior write
     {!crosscheck_scratch_containment} needs for an RMW accumulation into that scratch
     (gh-ocannl-2917). *)
  let opt =
    if List.is_empty expanded_zeros then opt
    else
      let plc = opt.optimize_ctx.placements in
      let rec drop (llc : Low_level.t) =
        match llc with
        | Low_level.Zero_out tn
          when Tn.Placements.is_materialized_peek plc tn
               && List.exists expanded_zeros ~f:(Tn.equal tn) ->
            Low_level.Noop
        | Low_level.Seq (a, b) -> Low_level.Seq (drop a, drop b)
        | _ -> llc
      in
      { opt with Low_level.llc = drop opt.Low_level.llc }
  in
  match
    let chains = analyze_parallel_chains ?max_chain opt in
    crosscheck_scratch_containment opt chains;
    chains
  with
  (* Only [Bail] — the analysis declining. A [legality_crosscheck] divergence must stay loud. *)
  | exception Bail -> None
  | chains ->
      let nests, _bare = split_nests opt.optimize_ctx.placements opt.llc in
      Some (List.map2_exn nests chains ~f:(fun n chain -> (n.n_loops, chain_loops chain)))

(** {2 The launch-geometry predicate (gh-ocannl-709)}

    Contract in schedule.mli ([launch_geometry_excess]). Before it the pre-driver gate and
    autotune's seeding pre-filter ({!Autotune.Sketch_families}) encoded the caps independently: the
    gate covered five dimensions and the seeder pre-filtered exactly one of them, so a search could
    only learn the other four one wasted compile at a time. *)

type launch_geometry = {
  lg_grid_y : int option;
  lg_grid_z : int option;
  lg_block_x : int option;
  lg_block_y : int option;
  lg_block_z : int option;
}

let unknown_launch_geometry =
  { lg_grid_y = None; lg_grid_z = None; lg_block_x = None; lg_block_y = None; lg_block_z = None }

let launch_geometry_of_dims (dims : Low_level.launch_dims) =
  {
    lg_grid_y = Some dims.grid.(1);
    lg_grid_z = Some dims.grid.(2);
    lg_block_x = Some dims.block.(0);
    lg_block_y = Some dims.block.(1);
    lg_block_z = Some dims.block.(2);
  }

type launch_excess = {
  lx_resource : Schedule_outcome.resource;
  lx_requested : int;
  lx_limit : int;
  lx_phrase : string;
}

let launch_geometry_excess ~(limits : Backend_intf.hardware_limits) (geom : launch_geometry) :
    launch_excess option =
  let wg f = Option.map limits.max_workgroup_dims ~f in
  let requests what requested limit =
    [%string "requests a %{what} of %{requested#Int}, exceeding the device limit of %{limit#Int}"]
  in
  (* One row per hardware dimension, enumerated rather than hand-written per bound: an ungated
     dimension is a missing ROW, visible beside its neighbours, instead of an absence. That is how
     [gridDim.y] came to be ungated for a release (gh-ocannl-643 gated the fold,
     lukstafi/ocannl-staging#397 added the row blocks) and how the workgroup's per-dimension caps
     came to be missing entirely (gh-ocannl-679). *)
  let rows =
    [
      (* The workgroup's own dimensions: a separate hardware fact from the thread PRODUCT cap
         ([max_threads_per_workgroup], checked by the gate alone since it is not a geometry
         question), and CUDA's [.z] cap of 64 sits 16x below its product cap, so a legal-product
         workgroup with a deep [.z] passes every other check and dies at the driver. [Workgroup]
         slots are capped at 3, so these three rows are exhaustive. *)
      ( wg (fun (x, _, _) -> x),
        geom.lg_block_x,
        Schedule_outcome.Workgroup_x_extent,
        requests ".x workgroup extent" );
      ( wg (fun (_, y, _) -> y),
        geom.lg_block_y,
        Schedule_outcome.Workgroup_y_extent,
        requests ".y workgroup extent" );
      ( wg (fun (_, _, z) -> z),
        geom.lg_block_z,
        Schedule_outcome.Workgroup_z_extent,
        requests ".z workgroup extent" );
      (* [.y] is the grid slot-1 extent — the row-block count of a blocktiled matmul, which grows
         with the site's m-extent rather than with any fold: at [bm = 16] an m-extent past ~1M rows
         is already over the cap. *)
      (limits.max_grid_yz, geom.lg_grid_y, Schedule_outcome.Grid_y_extent, requests ".y grid extent");
      (* The [.z] grid fold (gh-ocannl-643) multiplies every Grid slot [>= 2] into [grid.(2)]. *)
      ( limits.max_grid_yz,
        geom.lg_grid_z,
        Schedule_outcome.Grid_z_extent,
        fun requested limit ->
          [%string
            "folds grid slots >= 2 to a .z extent of %{requested#Int}, exceeding the device limit \
             of %{limit#Int}"] );
    ]
  in
  List.find_map rows ~f:(fun (cap, requested, resource, phrase) ->
      match (cap, requested) with
      | Some limit, Some requested when requested > limit ->
          Some
            {
              lx_resource = resource;
              lx_requested = requested;
              lx_limit = limit;
              lx_phrase = phrase requested limit;
            }
      | _ -> None)

(* One launch slot's size across nests: the maximum of the [k]-th innermost entry of each extent
   list, 1 where none has one. *)
let slot_max (extents : int list list) k =
  List.fold extents ~init:1 ~f:(fun m l ->
      match List.nth (List.rev l) k with Some n -> max m n | None -> m)

(* The ONE encoding of the positional slot rule for a kernel whose nests' hardware loops have these
   extents (gh-ocannl-1133): per nest, its [Grid] and its [Workgroup] loop extents in NEST order,
   outermost first. Among a kernel's loops of one kind the innermost binds [.x], the next [.y], the
   next [.z], and [Grid] slots [>= 2] fold their PRODUCT onto [.z] — the seeding-side mirror of
   [Low_level.launch_dims], and like it, the maximum is taken PER SLOT across nests BEFORE the fold:
   the product of per-slot maxima, not the maximum of per-nest products, which differ as soon as two
   nests peak at different slots. [None] when that product overflows — no device launches it, and a
   wrapped product could read as a small one. The default annotators below and the sketch families'
   predictions ([Autotune.matmul_launch_geometry] and [Autotune.conv_launch_geometry]) both read
   it. *)
let launch_geometry_of_nests (nests : (int list * int list) list) : launch_geometry option =
  let slot_max sel k = slot_max (List.map nests ~f:sel) k in
  let grid_slots = List.fold nests ~init:0 ~f:(fun m (grid, _) -> max m (List.length grid)) in
  Option.map
    (Indexing.Checked.Int.product (List.map (List.range 2 grid_slots) ~f:(slot_max fst)))
    ~f:(fun fold ->
      {
        lg_grid_y = Some (slot_max fst 1);
        lg_grid_z = Some fold;
        lg_block_x = Some (slot_max snd 0);
        lg_block_y = Some (slot_max snd 1);
        lg_block_z = Some (slot_max snd 2);
      })

(* The configured block size is a target; the device's capacity is a hard cap. Two hardware facts,
   not one (gh-ocannl-679): the workgroup's thread PRODUCT ([max_threads_per_workgroup]) and its
   per-dimension bound ([max_workgroup_dims]) — on CUDA the latter's [.z] entry is 16x below the
   former. The lane loop the annotators below choose lands on [.x], so clamping here covers that
   entry; a workgroup widened past one loop ({!plan_nest}) checks the [.y]/[.z] entries it reaches
   itself. That is what keeps [check_hardware_limits_classified] a backstop rather than the first
   line of defence. *)
let clamp_block_size ~(limits : Backend_intf.hardware_limits) block_size =
  let clamp cap n = Option.value_map cap ~default:n ~f:(min n) in
  clamp limits.max_threads_per_workgroup block_size
  |> clamp (Option.map limits.max_workgroup_dims ~f:(fun (x, _, _) -> x))

(* A short leading batch axis can strand an otherwise large GPU kernel on a handful of threadgroups.
   Look farther down the parallel path when a suffix supplies at least as many groups and more
   active lanes. Keep the Grid/Workgroup shape: the skipped loops remain serial. This selection MUST
   precede the ownership analysis, which proves the selected symbols rather than a larger tuple
   containing them. The same choice applies to expanded whole-node zeros. *)
let gpu_parallel_suffix ~block_size ~min_parallel ~extent chain =
  let score = function a :: b :: _ -> extent a * min block_size (extent b) | _ -> 0 in
  match chain with
  | first :: _ :: _ when extent first < min_parallel ->
      let rec choose best = function
        | _ :: _ :: _ as rest ->
            let best =
              if extent (List.hd_exn rest) >= extent (List.hd_exn best) && score rest > score best
              then rest
              else best
            in
            choose best (List.tl_exn rest)
        | _ -> best
      in
      choose chain chain
  | _ -> chain

(* Config [gpu_schedule_workgroup_fill]: the thread count below which a lane plan widens its
   workgroup with the loops just above the lane ({!plan_nest}). Default 256, from the gh-ocannl-1133
   measurement (lukstafi/ocannl-staging#909, ahrefs/ocannl#1133): on HIP (gfx1151) a one-dimensional
   32-lane workgroup over a (b, s, h, d) projection runs at half the speed of a (h, d) = 8 x 32 one,
   while CUDA measures the two within 0.5% of each other. *)
let gpu_schedule_workgroup_fill () = Utils.registered_int ~arg_name:"gpu_schedule_workgroup_fill"

(** {2 The parallel-prefix launch plan (gh-ocannl-1133)}

    The presets above map exactly two loops of a nest, one [Grid] and one [Workgroup], whatever the
    proved chain offers: the q/k/v projections of a [(b, s, h, d)] output ran on 1024 threads, and a
    second loop longer than the block size kept its outer part [Serial]. A {e lane plan} maps every
    loop of a proved chain instead: the leading loops [Grid] (slots [>= 2] fold onto [.z]), the
    trailing one the [Workgroup] lane — split [Grid] outer x [Workgroup] inner past the block size,
    never [Serial] outer — and, while the workgroup holds fewer than [fill] threads, the loops just
    above the lane join it as further [Workgroup] slots (at most three, the product within the block
    size and each extent within its dimension's cap).

    A plan is chosen for ALREADY PROVED chains: the ownership analysis proves the exact tuple of
    chain symbols, which is the thread identity whichever hardware slot each symbol lands on, so
    mapping more of a proved chain asks nothing further of it. What the plan must add is the
    kernel-global COVERAGE rule of [Low_level.validate_parallel]: every chain-carrying nest of the
    kernel needs the same number of [Grid] and of [Workgroup] loops (one common topology), or some
    nest's writes miss a slot another nest activates. {!unify_candidates} finds that topology or
    declines. *)

type lane_plan = {
  lp_grid : (Indexing.symbol * int) list;  (** Retyped [Grid], outermost first. *)
  lp_block : (Indexing.symbol * int) list;
      (** Retyped [Workgroup], outermost first; with [lp_split], the one loop that is split. *)
  lp_split : int option;
      (** [Some factor]: the single [lp_block] loop is split [Grid] outer x [Workgroup] inner. *)
}

let plan_grid_extents p =
  List.map p.lp_grid ~f:snd
  @ match (p.lp_split, p.lp_block) with Some f, [ (_, n) ] -> [ (n + f - 1) / f ] | _ -> []

let plan_block_extents p =
  match (p.lp_split, p.lp_block) with Some f, [ _ ] -> [ f ] | _ -> List.map p.lp_block ~f:snd

let plan_topology p = (List.length (plan_grid_extents p), List.length (plan_block_extents p))

let plan_ops p =
  List.map p.lp_grid ~f:(fun (axis, _) -> Retype { axis; ty = Low_level.Grid })
  @
  match (p.lp_split, p.lp_block) with
  | Some factor, [ (axis, _) ] ->
      let op, _, _ = split ~axis ~factor ~outer:Low_level.Grid ~inner:Low_level.Workgroup in
      [ op ]
  | _ -> List.map p.lp_block ~f:(fun (axis, _) -> Retype { axis; ty = Low_level.Workgroup })

(* The allocated threads of a plan's launch for this nest alone: groups times workgroup size. *)
let plan_threads p =
  Option.value ~default:Int.max_value
    (Indexing.Checked.Int.product (plan_grid_extents p @ plan_block_extents p))

(* One nest's plan over its proved [chain] ((symbol, extent), outermost first, non-empty).
   [max_block] caps the workgroup's loop count; [force_split] splits a lane that fits the block size
   anyway (factor = its extent, a one-block [Grid] outer), the one extra [Grid] slot a nest can grow
   to meet a common topology. A one-loop chain is always split, as the presets do. *)
let plan_nest ~block_size ~fill ~(limits : Backend_intf.hardware_limits) ~max_block ~force_split
    chain =
  let wg_cap k =
    Option.value_map limits.max_workgroup_dims ~default:Int.max_value ~f:(fun (x, y, z) ->
        match k with 0 -> x | 1 -> y | _ -> z)
  in
  match List.rev chain with
  | [] -> invalid_arg "Schedule.plan_nest: empty chain"
  | ((_, n) as lane) :: rev_rest ->
      if List.is_empty rev_rest || n > block_size || force_split then
        { lp_grid = List.rev rev_rest; lp_block = [ lane ]; lp_split = Some (min block_size n) }
      else
        (* Widen from the lane outwards; keep at least one loop on the grid. *)
        let rec widen block threads = function
          | ((_, e) as l) :: (_ :: _ as rest)
            when List.length block < max_block
                 && threads < fill
                 && threads * e <= block_size
                 && e <= wg_cap (List.length block) ->
              widen (l :: block) (threads * e) rest
          | rest -> { lp_grid = List.rev rest; lp_block = block; lp_split = None }
        in
        widen [ lane ] n rev_rest

(* Plan sets for every chain-carrying nest under ONE common hardware topology, in order of
   preference: each nest's own plan; every workgroup capped at the narrowest one (a nest that cannot
   reach a width keeps a narrower, mismatching one); one-loop workgroups; and one-loop workgroups
   where a nest one [Grid] slot short splits its lane ([force_split]). Only sets with a common
   topology are returned; {!plan_chains} takes the first whose union launch passes its checks. Nests
   of one dependency component have pointwise-equal chains (the alignment rule) and so receive
   identical plans in every set, which is what keeps chain position [k] the same thread coordinate
   in all of them. *)
let unify_candidates ~block_size ~fill ~limits (chains : (Indexing.symbol * int) list list) :
    lane_plan list list =
  let plan ~max_block ~force_split = plan_nest ~block_size ~fill ~limits ~max_block ~force_split in
  let uniform plans =
    match plans with
    | [] -> true
    | p0 :: rest -> List.for_all rest ~f:(fun p -> Poly.equal (plan_topology p) (plan_topology p0))
  in
  let at max_block = List.map chains ~f:(plan ~max_block ~force_split:false) in
  let own = at 3 in
  let narrowest = List.fold own ~init:3 ~f:(fun m p -> min m (snd (plan_topology p))) in
  let one = at 1 in
  let grids = List.fold one ~init:0 ~f:(fun m p -> max m (fst (plan_topology p))) in
  let split_short =
    List.map2_exn chains one ~f:(fun chain p ->
        if fst (plan_topology p) < grids then plan ~max_block:1 ~force_split:true chain else p)
  in
  List.filter ~f:uniform [ own; at narrowest; one; split_short ]

(* The presets' block size (config [gpu_schedule_block_size] unless given, clamped to the device's
   caps) and parallelism threshold (config [gpu_schedule_min_parallel] unless given), shared by
   {!default_gpu} and {!zero_expansion}.

   The threshold's default is 64 (was 1024): a kernel launches either way, so on GPU any real
   parallelism beats the serial 1x1 fallback — a single GPU thread is 1-2 orders of magnitude slower
   than a CPU core, and the "too small to pay for a launch" reasoning of the CPU preset's fan-out
   threshold does not transfer (there is no cheaper non-launching alternative). The remaining small
   threshold keeps sub-simdgroup-scale programs (tutorials, scalar tails) fully serial: their
   segments then coalesce back to a single kernel and fission's placement promotions are undone, so
   tiny programs keep byte-identical artifacts and context contents. *)
let preset_sizes ~limits ?block_size ?min_parallel () =
  let block_size =
    Option.value_or_thunk block_size ~default:(fun () ->
        Utils.registered_int ~arg_name:"gpu_schedule_block_size")
  in
  let block_size = clamp_block_size ~limits block_size in
  let min_parallel =
    Option.value_or_thunk min_parallel ~default:(fun () ->
        Utils.registered_int ~arg_name:"gpu_schedule_min_parallel")
  in
  (block_size, min_parallel)

(* The presets' two-loop mapping of a (possibly suffix-selected) chain of loop extents, as [(groups,
   lanes)] per launch: a lone loop is split into [Grid] blocks of at most [block_size] [Workgroup]
   lanes; a pair maps its first loop to groups and at most [block_size] of its second to lanes, a
   longer second loop's outer part staying [Serial]. {!two_loop_ops} states the mapping as ops. *)
let two_loop_geometry ~block_size = function
  | [] -> (0, 0)
  | [ n ] -> ((n + block_size - 1) / block_size, min block_size n)
  | n0 :: n1 :: _ -> (n0, min block_size n1)

let two_loop_ops ~block_size : (Indexing.symbol * int) list -> optop list = function
  | [] -> []
  | [ (s0, n0) ] ->
      let op, _, _ = split ~axis:s0 ~factor:(min block_size n0) ~outer:Grid ~inner:Workgroup in
      [ op ]
  | (s0, _) :: (s1, n1) :: _ ->
      if n1 <= block_size then
        [ Retype { axis = s0; ty = Grid }; Retype { axis = s1; ty = Workgroup } ]
      else
        let op, _, _ = split ~axis:s1 ~factor:block_size ~outer:Serial ~inner:Workgroup in
        [ Retype { axis = s0; ty = Grid }; op ]

(* The useful work a nest's mapping exposes: [(groups, active)] — [Grid] groups launched, and
   iterations executed by distinct threads (padding threads of a split tail are not work). *)
let plan_work p =
  ( Option.value ~default:Int.max_value (Indexing.Checked.Int.product (plan_grid_extents p)),
    Option.value ~default:Int.max_value
      (Indexing.Checked.Int.product (List.map (p.lp_grid @ p.lp_block) ~f:snd)) )

(* The same pair for the presets' two-loop mapping ({!two_loop_geometry}) of a chain: a lone loop's
   split tail pads lanes that are not work, and a longer second loop's outer [Serial] part does not
   count. *)
let preset_work ~block_size extents =
  let groups, lanes = two_loop_geometry ~block_size extents in
  match extents with [ n ] -> (groups, n) | _ -> (groups, groups * lanes)

(* Whether the lane plans are worth taking over the presets' proved plan: per participating nest no
   fewer groups and no fewer active threads, and more active threads somewhere. A construction
   heuristic, not a performance theorem — what it rules out is a wider plan that the alignment trim
   or the topology left doing LESS than the presets for some nest (the presets may have chosen a
   better-populated suffix pair, gh-ocannl-995), and a wider plan that is only a relabelling. *)
let lane_plans_gain ~block_size ~(preset : int list list) (plans : lane_plan option list) =
  let pairs = List.zip_exn preset plans in
  List.for_all pairs ~f:(fun (chain, p) ->
      let pg, pa = preset_work ~block_size chain in
      match p with
      | None -> pa = 0
      | Some p ->
          let g, a = plan_work p in
          g >= pg && a >= pa)
  && List.exists pairs ~f:(fun (chain, p) ->
      Option.exists p ~f:(fun p -> snd (plan_work p) > snd (preset_work ~block_size chain)))

(* The per-slot maxima of the plans' [Grid] and [Workgroup] extents, innermost slot first: what the
   kernel's launch allocates, before the [.z] fold. *)
let slot_maxima plans =
  let slots sel =
    let extents = List.map plans ~f:sel in
    let n = List.fold extents ~init:0 ~f:(fun m l -> max m (List.length l)) in
    List.init n ~f:(slot_max extents)
  in
  (slots plan_grid_extents, slots plan_block_extents)

(* The lane plans for per-nest chains (empty = a nest carrying none), when a common topology exists
   and the launch it asks for is one the kernel can use: per-nest [Some plan] / [None], aligned with
   [chains]. The launch takes each slot's maximum across nests, so three things are checked on that
   union rather than per nest: the device's per-dimension caps; the workgroup's thread PRODUCT,
   which per-slot maxima of differently shaped workgroups can push past the block size though no
   nest's own workgroup exceeds it ([32 x 8] beside [256 x 1] launches [256 x 8]); and the waste of
   a union of differently shaped grids -- a launch over twice the largest nest's own allocation
   spends most of its threads failing the guards of [Low_level.guard_annotated_extents] (a [(v, d)]
   weight gradient beside a [(b, s, d)] one: [1024 x 128] groups where each nest uses one row or one
   column of them). *)
let plan_chains ~block_size ~fill ~limits (chains : (Indexing.symbol * int) list list) :
    lane_plan option list option =
  let carrying = List.filter chains ~f:(Fn.non List.is_empty) in
  let usable plans =
    let* geometry =
      launch_geometry_of_nests
        (List.map plans ~f:(fun p -> (plan_grid_extents p, plan_block_extents p)))
    in
    let* () = Option.some_if (Option.is_none (launch_geometry_excess ~limits geometry)) () in
    let grid_slots, block_slots = slot_maxima plans in
    let* block_threads = Indexing.Checked.Int.product block_slots in
    let* grid_groups = Indexing.Checked.Int.product grid_slots in
    let* launched = Indexing.Checked.Int.mul grid_groups block_threads in
    let largest = List.fold plans ~init:0 ~f:(fun m p -> max m (plan_threads p)) in
    Option.some_if (block_threads <= block_size && launched / 2 <= largest) plans
  in
  let* plans = List.find_map (unify_candidates ~block_size ~fill ~limits carrying) ~f:usable in
  let rec zip chains plans =
    match (chains, plans) with
    | [], _ -> []
    | [] :: chains, plans -> None :: zip chains plans
    | _ :: chains, p :: plans -> Some p :: zip chains plans
    | _ :: _, [] -> assert false
  in
  Some (zip chains plans)

(* How the lane geometry treats a preamble reduction ({!preamble_reduction}) -- config
   [gpu_lane_preamble_reduction] (gh-ocannl-1124): refused, the nest keeps its plain plan (the
   stage-1 rule); duplicated, every lane recomputes it serially (summation order unchanged);
   cooperative, the lanes compute it together where it spans their workgroup. *)
type lane_preamble_reduction = Preamble_refused | Preamble_duplicated | Preamble_cooperative
[@@deriving sexp_of, equal, enumerate]

(* A lane mode's config keyword, read by its parse, the cache key's resolution
   ({!resolve_search_shaping_value}) and {!default_schedule_fingerprint}. *)
let lane_preamble_reduction_name = function
  | Preamble_refused -> "refused"
  | Preamble_duplicated -> "duplicated"
  | Preamble_cooperative -> "cooperative"

(* A lane-mode keyword's parse over the modes [all] and their keywords [name]: [Some None] is
   [auto]; [None] is no mode. The value is canonical: stripped and lowercased. *)
let lane_mode_of_string all name = function
  | "auto" -> Some None
  | value ->
      Option.map (List.find all ~f:(fun mode -> String.equal (name mode) value)) ~f:Option.some

(* The keyword of a lane-mode setting, [auto] being [None]. *)
let lane_mode_keyword name = function None -> "auto" | Some mode -> name mode

let lane_preamble_reduction_of_string =
  lane_mode_of_string all_of_lane_preamble_reduction lane_preamble_reduction_name

let gpu_lane_preamble_reduction () =
  Utils.registered_keyword ~arg_name:"gpu_lane_preamble_reduction"
    ~expected:"auto, refused, duplicated or cooperative" ~parse:lane_preamble_reduction_of_string

(* [auto] resolves from the device's economics ({!Backend_intf.hardware_limits}'s
   [lane_scalar_recompute_cheap]): the lanes recompute each pair's scalar preamble ([p], [ds]) once
   per lane, which Metal and CUDA absorb and HIP does not (gh-ocannl-1124). *)
let resolve_lane_preamble_reduction (limits : Backend_intf.hardware_limits) = function
  | Some mode -> mode
  | None ->
      if limits.Backend_intf.lane_scalar_recompute_cheap then Preamble_cooperative
      else Preamble_refused

let lane_preamble_reduction_for limits =
  resolve_lane_preamble_reduction limits (gpu_lane_preamble_reduction ())

(* The most simdgroups a cooperative lane reduction may span -- config
   [gpu_lane_all_reduce_simdgroups] (gh-ocannl-1168): [auto] ([None]) or a positive count. At one
   simdgroup the all-reduce is a register butterfly; past it, each simdgroup's partial goes through
   workgroup-shared memory between two barriers per pair ([C_syntax.try_lane_all_reduce]). *)
let lane_all_reduce_simdgroups_of_string = function
  | "auto" -> Some None
  | other -> ( match Int.of_string_opt other with Some k when k >= 1 -> Some (Some k) | _ -> None)

let gpu_lane_all_reduce_simdgroups () =
  Utils.registered_keyword ~arg_name:"gpu_lane_all_reduce_simdgroups"
    ~expected:"auto or a positive integer" ~parse:lane_all_reduce_simdgroups_of_string

(* [auto] resolves from the device's measured economics ({!Backend_intf.hardware_limits}'s
   [lane_all_reduce_simdgroups]): one simdgroup wherever the barriers' cost was not measured to be
   repaid. *)
let resolve_lane_all_reduce_simdgroups (limits : Backend_intf.hardware_limits) = function
  | Some k -> k
  | None -> limits.Backend_intf.lane_all_reduce_simdgroups

let lane_all_reduce_simdgroups_for limits =
  resolve_lane_all_reduce_simdgroups limits (gpu_lane_all_reduce_simdgroups ())

(* How the default GPU schedule weighs its lane geometry -- config [gpu_serial_lanes]
   (gh-ocannl-1167): taken where a kernel admits it, and a reason for fission to cut a kernel
   ([cut]); taken where a kernel admits it, but no reason to cut ([admitted]); never taken
   ([off]). *)
type serial_lanes = Lanes_cut | Lanes_admitted | Lanes_off [@@deriving sexp_of, equal, enumerate]

let serial_lanes_name = function
  | Lanes_cut -> "cut"
  | Lanes_admitted -> "admitted"
  | Lanes_off -> "off"

let serial_lanes_of_string = lane_mode_of_string all_of_serial_lanes serial_lanes_name

let gpu_serial_lanes () =
  Utils.registered_keyword ~arg_name:"gpu_serial_lanes" ~expected:"auto, cut, admitted or off"
    ~parse:serial_lanes_of_string

(* [auto] resolves from the same economics as {!lane_preamble_reduction_for}. Every lane recomputes
   its nest's per-pair scalar preamble, which the plain plan pays once per thread over its channel
   loop. Where that is cheap (Metal, CUDA) lanes are worth a kernel boundary. Where it is not (HIP,
   gfx1151) the forward value pass still wins on lanes in its own kernel -- its plain plan walks the
   whole row in one thread -- but the fused backward's dV loses: cut from dK to keep its lanes, it
   took 2.30 ms beside dK's 1.03 ms, where the two merged on the plain plan take 1.72 ms
   (gh-ocannl-1167). *)
let resolve_serial_lanes (limits : Backend_intf.hardware_limits) = function
  | Some mode -> mode
  | None -> if limits.Backend_intf.lane_scalar_recompute_cheap then Lanes_cut else Lanes_admitted

let serial_lanes_for limits = resolve_serial_lanes limits (gpu_serial_lanes ())

(* gh-ocannl-1272: what a [Search_shaping] key's canonical value ([Utils.canonical_config_value])
   resolves to on the device [limits] describes, for [Utils.config_class_fingerprint ~resolve]. The
   [auto] lane modes resolve per device (above), so [cooperative] stated where [auto] resolves to it
   is the default; a block size is clamped to the device's caps before any schedule reads it. The
   keys are matched by name because the fingerprint walks the class's keys by name; any other key,
   and a value its parser rejects, passes through unchanged, which renders it (never under-keys). *)
let resolve_search_shaping_value (limits : Backend_intf.hardware_limits) ~key value =
  let resolved parse resolve render =
    Option.value_map (parse value) ~default:value ~f:(fun mode -> render (resolve limits mode))
  in
  match key with
  | "gpu_lane_preamble_reduction" ->
      resolved lane_preamble_reduction_of_string resolve_lane_preamble_reduction
        lane_preamble_reduction_name
  | "gpu_lane_all_reduce_simdgroups" ->
      resolved lane_all_reduce_simdgroups_of_string resolve_lane_all_reduce_simdgroups Int.to_string
  | "gpu_serial_lanes" -> resolved serial_lanes_of_string resolve_serial_lanes serial_lanes_name
  | "gpu_schedule_block_size" ->
      resolved Int.of_string_opt (fun limits n -> clamp_block_size ~limits n) Int.to_string
  | _ -> value

(* Lane geometry (gh-ocannl-1003 stage 1). A nest whose parallel loop sits under a serial loop past
   a lane-uniform preamble -- the online-softmax hoist's value pass, [for (b, s, h) { for t { p :=
   P[s, t]; for e { O[s, e] += p * V[t, e] } } }] -- has a plain path that stops at the preamble, so
   the presets' chain is two of the loops above [t] and the [e] loop runs serially inside every
   thread, a read-modify-write of [O] per key step. Here the chain extends through the preamble
   ({!path_loops}' [~lanes]) and uncapped: every chain loop above the serial loop becomes a [Grid]
   loop (slots [>= 2] fold onto [.z]) and the loop past the preamble a [Workgroup] lane, [Grid (b,
   s, h) -> Serial t -> Workgroup e]. A lane recomputes the uniform [p] into its own register and
   owns its [O] cells, which the same race analysis proves as for any chain: thread identity is the
   tuple of chain symbols, the serial loop runs whole and in program order inside every thread, and
   a cell two lanes could both touch is a cross-thread conflict that bails the analysis. So nothing
   new is asked of [Low_level.validate_parallel], which already takes a hardware loop under a serial
   one (its obligation is coverage: every materialized write sits under a loop of every active slot,
   which each lane nest's writes do by construction).

   The geometry is the shared lane planner's ({!plan_chains}) at a one-loop workgroup, so a lane
   past the block size is split [Grid] outer x [Workgroup] inner like any other plan's. Declines
   ([None], the other plans stand) unless every nest carrying a chain is such a lane nest and the
   planner finds them one common topology -- the slots must line up positionally for the coverage
   rule, and a kernel mixing a lane nest with a nest whose chain ends above its serial loop would
   leave that nest's writes uncovered on the lane's slot -- the launch fits the device's caps, the
   parallel size reaches [min_parallel], and the launch has strictly more threads than the plain
   plan's [standard_threads]. Cheap to ask of every kernel: without a nest whose lane path is longer
   than its plain path, it runs no analysis. GPU only: the CPU preset parallelizes one outermost
   loop across pool chunks, where a lane loop would only add structure that runs serially inside a
   chunk. Not taken at all unless [enabled] ({!serial_lanes_for}, gh-ocannl-1167). *)
let lane_geometry ~block_size ~min_parallel ~(limits : Backend_intf.hardware_limits)
    ~standard_threads ~(enabled : bool Lazy.t)
    ~(preamble_reduction : lane_preamble_reduction Lazy.t) ~(all_reduce_simdgroups : int Lazy.t)
    (opt : Low_level.optimized) : schedule option =
  let open Low_level in
  (* Here both treatments are asked for only where they can matter -- the gate where some statement
     has a lane path at all, the preamble treatment where that path holds a preamble reduction (only
     the fused backward mints one, gh-ocannl-1124). [gpu_serial_lanes] is also read by
     {!fission_keep_mapping} on the first merge probe of every fissioned GPU routine. *)
  let lane_path_beyond shorter =
    List.exists (flat_lines [ opt.llc ]) ~f:(fun stmt ->
        List.length (path_loops ~lanes:true ~preamble_reductions:true stmt)
        > List.length (shorter stmt))
  in
  let enabled = lane_path_beyond (fun stmt -> path_loops stmt) && Lazy.force enabled in
  let preamble_reduction =
    if enabled && lane_path_beyond (fun stmt -> path_loops ~lanes:true stmt) then
      Lazy.force preamble_reduction
    else Preamble_refused
  in
  let preamble_reductions =
    match preamble_reduction with
    | Preamble_refused -> false
    | Preamble_duplicated | Preamble_cooperative -> true
  in
  (* A path loop as its symbol and extent. *)
  let loop = function For_loop fc -> Some (fc.index, fc.to_ + 1) | _ -> None in
  if
    not
      (enabled
      && List.exists (flat_lines [ opt.llc ]) ~f:(fun stmt ->
          List.length (path_loops ~lanes:true ~preamble_reductions stmt)
          > List.length (path_loops stmt)))
  then None
  else
    match
      let chains =
        analyze_parallel_chains ~lanes:true ~preamble_reductions ~max_chain:Int.max_value opt
      in
      (fst (split_nests opt.optimize_ctx.placements opt.llc), chains)
    with
    | exception Bail -> None
    | nests, chains -> (
        (* A lane chain ends in a loop the plain path does not reach, with a grid loop above it. *)
        let lane_of nest chain =
          match List.rev (chain_loops chain) with
          | ((lane, _) as lane_loop) :: (_ :: _ as rev_grid)
            when not
                   (List.exists (path_loops nest) ~f:(fun l ->
                        Option.exists (loop l) ~f:(fun (s, _) -> Indexing.equal_symbol s lane))) ->
              Some (List.rev rev_grid, lane_loop)
          | _ -> None
        in
        let carrying =
          List.filter (List.zip_exn nests chains) ~f:(fun (_, c) -> not (List.is_empty c))
        in
        let lanes = List.map carrying ~f:(fun (n, chain) -> lane_of n.n_loops chain) in
        match Option.all lanes with
        | None | Some [] -> None
        | Some lanes -> (
            (* The shared lane planner at a one-loop workgroup: the loops above the serial loop on
               the grid, the lane on the workgroup (split, [Grid] outer, past the block size), one
               common topology across the lane nests and a launch within the device's caps. *)
            match
              plan_chains ~block_size ~fill:1 ~limits
                (List.map lanes ~f:(fun (grid, lane) -> grid @ [ lane ]))
            with
            | None -> None
            | Some plans ->
                let plans = List.filter_opt plans in
                let threads = List.fold plans ~init:0 ~f:(fun m p -> max m (plan_threads p)) in
                if max_parallel_size chains < min_parallel || threads <= standard_threads then None
                else (
                  crosscheck_scratch_containment opt chains;
                  (* The cooperative preamble reductions (gh-ocannl-1124): a reduction whose extent
                     is the lane's whole workgroup (the lane unsplit) is retyped [Workgroup_reduce],
                     so it shares the lane's workgroup slot -- the output lanes' physical layout, no
                     lane axis of its own -- and the renderer computes it as an all-reduce leaving the
                     sum in every lane ([C_syntax.try_lane_all_reduce]: a butterfly per simdgroup,
                     past one the partials through shared memory), or, where the
                     renderer still cannot shuffle, as the serial loop every lane runs whole. *)
                  (* Under [cooperative] every admitted reduction is retyped or the lanes are
                     declined: a reduction the renderer could not all-reduce -- not exactly the
                     lane's unsplit extent, or that extent not [k] whole simdgroups
                     ({!Backend_intf.hardware_limits}' [simdgroup_width]) for [k] up to
                     [all_reduce_simdgroups] (gh-ocannl-1168: past one simdgroup the all-reduce
                     pays two barriers per pair, so a device takes it only where measured) --
                     would run serially in every lane, the duplicated arm measured as a regression,
                     and the plain plan is today's behaviour. *)
                  let cooperative =
                    match preamble_reduction with
                    | Preamble_refused | Preamble_duplicated -> Some []
                    | Preamble_cooperative ->
                        let spans width =
                          match limits.simdgroup_width with
                          | Some simd when simd > 0 && width % simd = 0 ->
                              let k = width / simd in
                              k >= 1 && k <= Lazy.force all_reduce_simdgroups
                          | _ -> false
                        in
                        Option.all
                          (List.concat
                             (List.map2_exn (List.zip_exn carrying lanes) plans
                                ~f:(fun ((n, _), (_, (lane, _))) p ->
                                  let width =
                                    match (p.lp_split, p.lp_block) with
                                    | None, [ (_, width) ] when spans width -> Some width
                                    | _ -> None
                                  in
                                  List.map (lane_preamble_reductions ~lane n.n_loops)
                                    ~f:(fun (axis, extent) ->
                                      Option.some_if
                                        (Option.equal Int.equal width (Some extent))
                                        (Retype { axis; ty = Workgroup_reduce })))))
                  in
                  Option.map cooperative ~f:(fun cooperative ->
                      List.concat_map plans ~f:plan_ops @ cooperative))))

(* The default GPU preset's cooperative fold: [Some] schedule when [opt] is one fold nest the
   backend's MMA units can take (the conditions in the [Fold_mma] section comment above
   [apply_fold_mma]), and the transform itself, dry-run here, accepts it. *)
let fold_mma_schedule ~(limits : Backend_intf.hardware_limits) (opt : Low_level.optimized) :
    schedule option =
  let* mma = limits.Backend_intf.mma in
  let width = mma.Backend_intf.mma_simd_width in
  let* tm, tn, tk =
    List.Assoc.find mma.Backend_intf.mma_format_tiles
      (Backend_intf.Mma_f32, Backend_intf.Mma_f32, Backend_intf.Mma_f32)
      ~equal:Backend_intf.equal_mma_format_triple
  in
  let* site =
    match Low_level.nonempty_stmts opt.Low_level.llc with
    | [ stmt ] -> find_fold_site stmt
    | _ -> None
  in
  let q_loop =
    List.find_exn site.fs_rows ~f:(fun r -> Indexing.equal_symbol r.index site.fs_query)
  in
  let f32 (tn : Tn.t) = Ops.equal_prec (Lazy.force tn.Tn.storage_prec) Ops.single in
  let scan_stmts =
    List.concat_map site.fs_body ~f:(function
      | Low_level.Scan_loop sc -> Low_level.nonempty_stmts sc.body
      | _ -> [])
  in
  let* _, j_to, _, d_to, (x_tn, _), (y_tn, _), _ =
    List.find_map scan_stmts ~f:(fold_score_nest ~s_tile:site.fs_s)
  in
  let* _, e_to, _, _, (v_tn, _) =
    List.find_map scan_stmts ~f:(fold_value_nest ~s_tile:site.fs_s ~u_tile:site.fs_u)
  in
  let bk = j_to + 1 and dq = d_to + 1 and dv = e_to + 1 in
  let divides t n = n % t = 0 in
  let shared_bytes = 4 * width * (bk + dv) in
  let ok =
    List.for_all [ x_tn; y_tn; v_tn; site.fs_s; site.fs_u ] ~f:f32
    && (q_loop.to_ + 1) % width = 0
    && divides tm width && divides tn bk && divides tk dq && divides tn dv && divides tk bk
    && Option.for_all limits.Backend_intf.max_workgroup_memory_bytes ~f:(fun m -> shared_bytes <= m)
  in
  let* () = Option.some_if ok () in
  let op, lane, block = fold_mma ~query:site.fs_query ~width in
  (* The conditions above are predictions; the verdict is the transform's own. The op is applied on
     a hermetic copy (the mint writes the placements and the traced store) and a refusal --
     [tensorize_llc] declining a micro-kernel whose value operand the query substitution makes
     lane-dependent, say -- keeps the scalar presets rather than failing the compile. The launch the
     rewritten nest requests (every row loop a [Grid] axis) is read against the device's caps here,
     for the same reason: a fold the driver would refuse is not a schedule to select. *)
  let hermetic = Low_level.hermetic_copy opt in
  match apply_fold_mma ~query:site.fs_query ~lane ~block ~width hermetic with
  | Error _ -> None
  | Ok folded ->
      Option.some_if
        (Option.is_none
           (launch_geometry_excess ~limits
              (launch_geometry_of_dims (Low_level.launch_dims folded.Low_level.llc))))
        [ op ]

(* The presets' proved two-loop schedule, the thread count of its launch (1 when it stays serial)
   and its per-nest chains ([None] when it stays serial): the fallback of the lane plans below. *)
let two_loop_plan ~block_size ~min_parallel (opt : Low_level.optimized) =
  try
    let selection_changed = ref false in
    let select_chain chain =
      let selected =
        gpu_parallel_suffix ~block_size ~min_parallel ~extent:(fun l -> l.cl_extent) chain
      in
      (* The selector returns the original list or one of its tails. Preserve that fact so ordinary
         rank-two/large-leading nests do not pay for the same affine proof twice. *)
      if not (phys_equal selected chain) then selection_changed := true;
      selected
    in
    let original = lazy (analyze_parallel_chains opt) in
    let selected =
      try analyze_parallel_chains ~select_chain opt
      with Bail -> if !selection_changed then Lazy.force original else raise Bail
    in
    (* Alignment can remove the axis which made a suffix attractive. Compare the proved geometry,
       not the proposal: retaining a short singleton can otherwise turn a parallel original into a
       serial kernel, or reduce its group count even above the threshold. *)
    let geometry chain = two_loop_geometry ~block_size (List.map (chain_loops chain) ~f:snd) in
    let chains =
      if not !selection_changed then selected
      else
        try
          let original = Lazy.force original in
          if
            (max_parallel_size selected < min_parallel && max_parallel_size original >= min_parallel)
            || List.exists2_exn selected original ~f:(fun selected original ->
                let sg, sb = geometry selected and og, ob = geometry original in
                sg < og || sg * sb < og * ob)
          then original
          else selected
        with Bail -> selected
    in
    crosscheck_scratch_containment opt chains;
    if max_parallel_size chains < min_parallel then ([], 1, None)
    else
      (* Emit per-nest ops. Every annotated nest contributes exactly one Grid and one Workgroup
         loop, so hardware slots are uniform ([.x] of each kind) across nests and every materialized
         write covers all active dimensions ([validate_parallel]'s requirement). *)
      ( List.concat_map chains ~f:(fun chain -> two_loop_ops ~block_size (chain_loops chain)),
        List.fold chains ~init:1 ~f:(fun m chain ->
            let g, b = geometry chain in
            max m (g * b)),
        Some chains )
  with Bail -> ([], 1, None)

(* The lane plans over the uncapped proved chains (gh-ocannl-1133). The chains are proposed whole
   BEFORE the ownership and alignment analysis, which proves exactly the tuples it returns; the
   plans then map every loop of those, never a subset of a proved tuple. Declines to the two-loop
   plan on a failed proof, no common topology, a launch over the device's caps, or no gain in useful
   parallel work for some nest ({!lane_plans_gain}). *)
let lane_plans ~block_size ~min_parallel ~fill ~limits ~two_loop_chains (opt : Low_level.optimized)
    =
  match analyze_parallel_chains ~max_chain:Int.max_value opt with
  | exception Bail -> None
  | chains ->
      let* () = Option.some_if (max_parallel_size chains >= min_parallel) () in
      let* plans = plan_chains ~block_size ~fill ~limits (List.map chains ~f:chain_loops) in
      let gain =
        match two_loop_chains with
        | None -> true
        | Some preset ->
            lane_plans_gain ~block_size
              ~preset:(List.map preset ~f:(fun c -> List.map (chain_loops c) ~f:snd))
              plans
      in
      Option.some_if gain (chains, List.filter_opt plans)

let default_gpu_presets ?block_size ?min_parallel ?workgroup_fill ?preamble_reduction
    ?all_reduce_simdgroups ?lanes ?(limits = Backend_intf.no_hardware_limits)
    (opt : Low_level.optimized) : schedule =
  let block_size, min_parallel = preset_sizes ~limits ?block_size ?min_parallel () in
  let fill = Option.value workgroup_fill ~default:(gpu_schedule_workgroup_fill ()) in
  let two_loop, two_loop_threads, two_loop_chains = two_loop_plan ~block_size ~min_parallel opt in
  let standard, standard_threads =
    match lane_plans ~block_size ~min_parallel ~fill ~limits ~two_loop_chains opt with
    | None -> (two_loop, two_loop_threads)
    | Some (chains, plans) ->
        crosscheck_scratch_containment opt chains;
        ( List.concat_map plans ~f:plan_ops,
          List.fold plans ~init:1 ~f:(fun m p -> max m (plan_threads p)) )
  in
  Option.value ~default:standard
    (lane_geometry ~block_size ~min_parallel ~limits ~standard_threads
       ~enabled:
         (match lanes with
         | Some lanes -> Lazy.from_val lanes
         | None -> lazy (not (equal_serial_lanes (serial_lanes_for limits) Lanes_off)))
       ~preamble_reduction:
         (match preamble_reduction with
         | Some p -> Lazy.from_val p
         | None -> lazy (lane_preamble_reduction_for limits))
       ~all_reduce_simdgroups:
         (match all_reduce_simdgroups with
         | Some k -> Lazy.from_val k
         | None -> lazy (lane_all_reduce_simdgroups_for limits))
       opt)

let default_gpu ?block_size ?min_parallel ?workgroup_fill ?preamble_reduction ?all_reduce_simdgroups
    ?lanes ?(limits = Backend_intf.no_hardware_limits) (opt : Low_level.optimized) : schedule =
  (* The block fold on matrix units comes first: its kernel is one fold nest the presets would give
     scalar geometry. *)
  match fold_mma_schedule ~limits opt with
  | Some schedule -> schedule
  | None ->
      default_gpu_presets ?block_size ?min_parallel ?workgroup_fill ?preamble_reduction
        ?all_reduce_simdgroups ?lanes ~limits opt

(* The CPU fork-join chains (gh-ocannl-1458): per top-level nest, at most one loop -- the nest's
   first qualifying path loop ({!nest_chain} with [shared_locals], gh-ocannl-1343) -- proven free of
   hazards among its OWN concurrent iterations ({!nest_hazards} over that one symbol), with at least
   two iterations. No cross-nest rule: the C renderer runs each pool-parallel [Grid] loop as one
   synchronous dispatch that joins before the next statement, and everything outside those loops on
   the calling thread in program order, so accesses in different top-level statements are ordered by
   the join whatever their geometry (the soundness argument is in {!default_cpu}'s doc). A statement
   the access scan cannot model, or a nest with no candidate or a failed proof, stays serial without
   affecting the others. Returns the candidate loops in program order. *)
let cpu_fork_join_loops (opt : Low_level.optimized) : Low_level.t list =
  let open Low_level in
  let plc = opt.optimize_ctx.placements in
  (* Scope-local value symbols are a whole-kernel fact: a local may be assigned in another top-level
     statement. *)
  let local_syms = Low_level.scope_value_syms opt.llc in
  List.filter_map (flat_lines [ opt.llc ]) ~f:(fun stmt ->
      if not (is_nest stmt) then None
      else
        match scan_accesses plc ~local_syms stmt with
        | exception Bail -> None
        | n_accesses -> (
            let n = { n_loops = stmt; n_accesses } in
            match
              nest_chain ~plc ~lanes:false ~preamble_reductions:false ~shared_locals:true
                ~select_chain:Fn.id ~max_chain:1 n
            with
            | [ { cl_stmt = For_loop fc as loop; _ } ], _ when fc.to_ >= 1 -> (
                match nest_hazards ~plc n [ fc.index ] with
                | exception Bail -> None
                | () -> Some loop)
            | _ -> None))

let default_cpu ?min_work (opt : Low_level.optimized) : schedule =
  let min_work =
    Option.value_or_thunk min_work ~default:(fun () ->
        Utils.registered_int ~arg_name:"cpu_schedule_min_work")
  in
  (* Per dispatch: the work of ONE run of the candidate loop -- enclosing serial iterations and
     sibling nests do not count, since each run forks and joins on its own -- in the renderer's own
     launch-floor units ({!Cost_model.fork_join_updates}), so at equal thresholds no loop is retyped
     only to be declined at render time. A non-positive threshold disables the gate (the tuner's
     ungated presets). *)
  let pays loop = min_work <= 0 || Cost_model.fork_join_updates ~cap:min_work loop >= min_work in
  (* Retype the candidate loop to [Grid], nothing else: pool-backed Grid rendering (gh-ocannl-164)
     partitions that loop into contiguous chunks, and a [Workgroup] split would only add loop
     structure that executes serially inside a chunk. *)
  List.filter_map (cpu_fork_join_loops opt) ~f:(function
    | Low_level.For_loop fc as loop when pays loop ->
        Some (Retype { axis = fc.index; ty = Low_level.Grid })
    | _ -> None)

(* gh-ocannl-1630: per-channel vector accumulators for a direct conv nest. Lowering leaves a conv as
   the perfect materialized nest [for w.., oc, r..: d[w.., oc] := d[w.., oc] + contrib], which the
   serial rendering localizes into one scalar chain per output cell -- latency-bound, since without
   reassociation no C compiler vectorizes the reduction. Sinking [oc] below every reduction loop
   keeps each cell's terms in their order, and gives the innermost loop independent cells. The ops:
   the [Swap] chain; a packing [Stage] of the one operand that reads [oc] (the kernel, stored
   [oc]-major), at the segment root since every symbol it mentions is a tile loop, so the channel
   loads are unit-stride under every contraction mode; a [Privatize] of [d] over the outermost
   reduction loop at [d]'s storage precision (the site requires that to be its residency), the
   per-channel accumulators; and [Vectorized] on [oc], which the C backends render as explicit SIMD
   whose arithmetic keeps the scalar chain's expression shape. All of it is bitwise-preserving. The
   site, per top-level statement: a perfect [Serial] nest from 0 of write loops then reduction
   loops, ending in one accumulating [Set] whose destination is indexed by exactly the write loops
   as plain iterators, the innermost write loop its minor axis; that loop mentioned by exactly one
   operand, as a plain iterator on one axis, the operand mentioning nothing but it and reduction
   loops and written nowhere in the routine; some operand reading a sliding window (a write loop and
   a reduction loop in one affine index: a direct conv, not a matmul); single or double storage
   throughout. *)
let channel_vector_site ~written (stmt : Low_level.t) : schedule option =
  let open Low_level in
  let module S = Indexing in
  let rec descend loops = function
    | For_loop { index; from_ = 0; to_; body; axis = Serial } when to_ >= 0 ->
        descend ((index, to_ + 1) :: loops) body
    | Set { tn; idcs; llsc; _ } -> Some (List.rev loops, tn, idcs, llsc)
    | _ -> None
  in
  let syms_of = function
    | S.Iterator s -> Some [ s ]
    | Affine { symbols; _ } -> Some (List.map symbols ~f:snd)
    | Fixed_idx _ -> Some []
    | Sub_axis | Concat _ -> None
  in
  let float_prec p = Ops.equal_prec p Ops.single || Ops.equal_prec p Ops.double in
  let* loops, d, idcs, llsc = descend [] stmt in
  let is_self = function
    | Get (tn, i) -> Tn.equal tn d && Indexing.Index_vec.equal i idcs
    | _ -> false
  in
  let* contrib =
    match llsc with
    | Binop (Ops.Add, (a, _), (b, _)) when is_self a -> Some [ b ]
    | Binop (Ops.Add, (a, _), (b, _)) when is_self b -> Some [ a ]
    | Ternop (Ops.FMA, (a, _), (b, _), (c, _)) when is_self c -> Some [ a; b ]
    | _ -> None
  in
  (* The operand reads, refusing anything but plain loads and arithmetic. *)
  let rec gets acc = function
    | Get (tn, i) -> Some ((tn, i) :: acc)
    | Binop (_, (a, _), (b, _)) -> Option.bind (gets acc a) ~f:(fun acc -> gets acc b)
    | Ternop (_, (a, _), (b, _), (c, _)) ->
        let* acc = gets acc a in
        let* acc = gets acc b in
        gets acc c
    | Unop (_, (a, _)) -> gets acc a
    | Round_read (r, _) -> gets acc (scalar_of_read r)
    | Constant _ | Constant_bits _ -> Some acc
    | Local_scope _ | Get_local _ | Get_dynamic _ | Get_merge_buffer _ | Embed_index _ -> None
  in
  let* reads =
    List.fold contrib ~init:(Some []) ~f:(fun acc e -> Option.bind acc ~f:(fun a -> gets a e))
  in
  (* A singleton axis lowering removed the loop of (batch 1) reads a fixed index. *)
  let* write_syms =
    Indexing.Index_vec.to_list idcs
    |> List.filter_map ~f:(function
      | S.Iterator s -> Some (Some s)
      | Fixed_idx _ -> None
      | _ -> Some None)
    |> Option.all
  in
  let mem l s = List.mem l s ~equal:S.equal_symbol in
  let nw = List.length write_syms in
  let w_loops = List.take loops nw and r_loops = List.drop loops nw in
  let* () =
    Option.some_if
      (List.length loops > nw
      && List.length (List.dedup_and_sort write_syms ~compare:S.compare_symbol) = nw
      && List.for_all w_loops ~f:(fun (s, _) -> mem write_syms s)
      && List.for_all r_loops ~f:(fun (s, _) -> not (mem write_syms s)))
      ()
  in
  let* oc, n_oc = List.last w_loops in
  let r_syms = List.map r_loops ~f:fst in
  let red_extent = List.fold r_loops ~init:1 ~f:(fun a (_, n) -> a * n) in
  let* last =
    if Indexing.Index_vec.is_empty idcs then None else Some (Indexing.Index_vec.last idcs)
  in
  let* () =
    Option.some_if
      (S.equal_axis_index last (S.Iterator oc)
      && n_oc >= 4 && red_extent >= 16
      && float_prec (Lazy.force d.Tn.storage_prec)
      && List.for_all reads ~f:(fun (tn, _) ->
          (not (Tn.equal tn d))
          && Ops.equal_prec (Lazy.force tn.Tn.storage_prec) (Lazy.force d.Tn.storage_prec)))
      ()
  in
  let* read_syms =
    List.map reads ~f:(fun (tn, i) ->
        Option.map
          (Indexing.Index_vec.to_list i |> List.map ~f:syms_of |> Option.all)
          ~f:(fun l -> (tn, i, l)))
    |> Option.all
  in
  (* The channel operand. *)
  let* k, k_idcs =
    match List.filter read_syms ~f:(fun (_, _, l) -> List.exists l ~f:(fun ss -> mem ss oc)) with
    | [ (k, i, l) ] ->
        let all = List.concat l in
        let oc_axes =
          Indexing.Index_vec.count i ~f:(fun ix -> S.equal_axis_index ix (S.Iterator oc))
        in
        Option.some_if
          (oc_axes = 1
          && List.count all ~f:(S.equal_symbol oc) = 1
          && List.for_all all ~f:(fun s -> S.equal_symbol s oc || mem r_syms s)
          && not (Set.mem written k))
          (k, i)
    | _ -> None
  in
  let window =
    List.exists read_syms ~f:(fun (_, i, _) ->
        Indexing.Index_vec.exists i ~f:(function
          | S.Affine { symbols; _ } ->
              List.exists symbols ~f:(fun (_, s) -> mem write_syms s)
              && List.exists symbols ~f:(fun (_, s) -> mem r_syms s)
          | _ -> false))
  in
  let* () = Option.some_if window () in
  let* r1, _ = List.hd r_loops in
  let swaps = List.map r_syms ~f:(fun r -> Swap { outer = oc; inner = r }) in
  (* Already channel-minor (its last index is [oc], no other index mentions it): nothing to pack. *)
  let contiguous =
    match
      if Indexing.Index_vec.is_empty k_idcs then None else Some (Indexing.Index_vec.last k_idcs)
    with
    | Some (S.Iterator s) -> S.equal_symbol s oc
    | _ -> false
  in
  let stage =
    if contiguous then []
    else
      let k_r =
        List.filter r_syms ~f:(fun r ->
            Indexing.Index_vec.exists k_idcs ~f:(S.axis_index_mentions_symbol r))
      in
      [
        Stage
          {
            source = k;
            tile_loops = k_r @ [ oc ];
            shared = false;
            cooperative = None;
            hoisted = false;
            swizzle = None;
            pad_stride = None;
            pipeline_depth = 1;
            tile_prec = None;
          };
      ]
  in
  Some
    (swaps @ stage
    @ [
        privatize ~accum_prec:Fn.id ~target:d ~over:r1;
        Retype { axis = oc; ty = Low_level.Vectorized };
      ])

(* The ops {!channel_vector_site} proposes over every top-level statement of [opt], each site's kept
   only where applying it after [base] succeeds -- a site the ops cannot take keeps the plain
   preset's code -- and the whole kept only where the sites apply together. A site is declined only
   by an op's typed refusal. *)
let channel_vectors ~(base : schedule) (opt : Low_level.optimized) : schedule =
  let written = written_nodes opt.llc in
  (* On a scratch copy: [Stage] registers its tile in the traced store. *)
  let applies sched =
    let scratch = Low_level.hermetic_copy opt in
    (* Only an op's typed refusal is a decline; anything else a transform raises is a bug and
       propagates (gh-ocannl-1323). *)
    match apply_classified sched scratch with
    | Ok _ -> true
    | Error _ -> false
  in
  let sites =
    List.filter_map (Low_level.flat_lines [ opt.llc ]) ~f:(channel_vector_site ~written)
    |> List.filter ~f:(fun ops -> applies (base @ ops))
  in
  match sites with
  | [] -> []
  | _ ->
      let all = List.concat sites in
      if applies (base @ all) then all else []

let cpu_preset ?min_work (opt : Low_level.optimized) : schedule =
  let base = default_cpu ?min_work opt in
  if Utils.registered_flag ~arg_name:"cpu_schedule_channel_vectors" then
    base @ channel_vectors ~base opt
  else base

(** {2 Kernel fission at cross-workgroup edges}

    Contract, modes and exceptions at [fission_scheduled] and [maybe_default_schedules] in
    schedule.mli. Segments start from the cross-nest edges the default annotator's interference
    check ({!analyze_parallel_chains}) rejects, {!aligned_merge} re-admitting a merge that keeps
    each nest's standalone parallelism. With the GPU mapping probe enabled ({!keeps_mapping},
    gh-ocannl-1126), two conflict-free nests can stay split. Why the stream's FIFO alone does not
    order the segments on Metal: see [Raise_backend.link].

    Segmentation is conservative and total (no [Bail]): a statement opaque to the analysis
    ([Staged_compilation], barriers, pre-annotated loops) or one the annotator can never cover (bare
    materialized writes, materialized writes inside [Local_scope] bodies, non-injective nests) is
    isolated into its own serial segment rather than poisoning its neighbors' schedules.

    Two constructs cross segment boundaries and need repair, because a kernel's locals die at launch
    end:

    - Scalar scope-locals hoisted by [Low_level.hoist_cross_statement_cse] (top-level
      [Declare_local] + defining statements): the defining statements are {e replicated} at the head
      of every consuming segment. This is valid exactly when nothing written between the
      definition's original position and the segment start overlaps the definition's reads (the
      replica then computes the same value); otherwise the offending segments are merged back and
      run serially.
    - [Local]-placed scratch tensor nodes whose accesses end up split across segments are promoted
      to [On_device] ({!Tnode.Placements.promote_local_to_device}): [Local] is always a compiler
      decision premised on single-kernel lifetime, and fission runs before any consumer of the
      decision (codegen parameter lists, context allocation) has read it.

    A whole-node [Zero_out] of scratch (a non-materialized node) conflicts with nothing, so the
    grouping would take it into whatever segment precedes it; it joins that segment only when the
    unit accumulating into its node would join too (gh-ocannl-1343) -- otherwise the node crosses to
    its accumulation, its promotion makes the zero a bare materialized write, and both segments lose
    their annotation. *)

(* Per top-level statement: tensor-node access sets, scope-local references crossing statement
   boundaries, and the statement kind for segmentation. [None] = opaque to the analysis. *)
type stmt_summary = {
  s_reads : Set.M(Tn).t;
  s_writes : Set.M(Tn).t;  (** Includes [Zero_out] targets. *)
  s_top_zero : Tn.t option;
      (** The statement is exactly [Zero_out tn] of a materialized node (expandable). *)
  s_scope_reads : Low_level.scope_id list;
      (** [Get_local]s of scope ids bound outside this statement. *)
  s_scope_writes : Low_level.scope_id list;
      (** [Set_local]s of scope ids bound outside this statement. *)
  s_scope_declares : Low_level.scope_id list;  (** [Declare_local]s within this statement. *)
}

exception Opaque_stmt

let summarize_stmt plc (stmt : Low_level.t) : stmt_summary option =
  let open Low_level in
  let reads = ref (Set.empty (module Tn)) and writes = ref (Set.empty (module Tn)) in
  let top_zero = ref None in
  let scope_reads = ref [] and scope_writes = ref [] in
  let bound = ref [] and declares = ref [] in
  let rec code ~top () llc =
    match llc with
    | Seq (a, b) ->
        code ~top () a;
        code ~top () b
    | _ ->
        (match classify_statement llc with
        | Opaque_effect | Sync_effect | Cooperative_write _ -> raise Opaque_stmt
        | Benign | Guard -> ()
        | Structural -> (
            match llc with
            | For_loop { axis; _ } when not (equal_axis_type axis Serial) -> raise Opaque_stmt
            | _ -> ())
        | Local_decl -> (
            match llc with
            | Declare_local { id; _ } -> declares := id :: !declares
            | _ -> raise Opaque_stmt)
        | Local_write -> (
            match llc with
            | Set_local (id, _) -> scope_writes := id :: !scope_writes
            | _ -> raise Opaque_stmt)
        | Scan -> (
            (* The carried locals are bound by the statement itself, like a [Declare_local] within
               it. *)
            match llc with
            | Scan_loop { carried; _ } ->
                List.iter carried ~f:(fun c -> bound := c.prev :: c.next :: !bound)
            | _ -> raise Opaque_stmt)
        | Zero_write tn ->
            writes := Set.add !writes tn;
            if top && Tn.Placements.is_materialized_peek plc tn then top_zero := Some tn
        | Indexed_write (tn, _) | Dynamic_write tn -> writes := Set.add !writes tn);
        fold_stmt_children ~stmt:(code ~top:false) ~scalar ~init:() llc
  and scalar () (llsc : scalar_t) =
    Option.iter (direct_read llsc) ~f:(fun (tn, _, _) -> reads := Set.add !reads tn);
    (match llsc with
    | Local_scope { id; _ } -> bound := id :: !bound
    | Get_local id -> scope_reads := id :: !scope_reads
    | _ -> ());
    fold_scalar_children ~stmt:(code ~top:false) ~scalar ~init:() llsc
  in
  match code ~top:true () stmt with
  | exception Opaque_stmt -> None
  | () ->
      let internal = !bound @ !declares in
      let externals ids =
        List.filter ids ~f:(fun id -> not (List.mem internal id ~equal:Low_level.equal_scope_id))
        |> List.dedup_and_sort ~compare:Low_level.compare_scope_id
      in
      Some
        {
          s_reads = !reads;
          s_writes = !writes;
          s_top_zero = !top_zero;
          s_scope_reads = externals !scope_reads;
          s_scope_writes = externals !scope_writes;
          s_scope_declares = List.dedup_and_sort !declares ~compare:Low_level.compare_scope_id;
        }

(* A fissioned segment's kind; a recorded segmentation's [segment_kind] adds [`Unfolded]. *)
type segment_class = [ `Normal | `Zeros | `Solo ] [@@deriving sexp, equal]

(* Per-unit chain analysis needed only when deriving a segmentation: replay instantiates ['a funit]
   at [unit], so the type checker guarantees it reads neither [fa_kind] nor [fa_chains]. *)
type derived_unit_analysis = {
  fa_kind : segment_class;
  fa_chains : chain_loop list list;
      (** The statement's chains analyzed standalone ([[]] for non-[`Normal] units): the
          no-parallelism-loss baseline for aligned segment merging (see {!aligned_merge}). *)
}

type 'a funit = {
  f_stmts : Low_level.t list;  (** Leading comments/noops + the statement, original order. *)
  f_index : int;  (** Position among units, for scope-replication validity ranges. *)
  f_sum : stmt_summary option;
  f_analysis : 'a;
  f_fold : (unit -> ('a funit, refusal) Result.t) option;
      (** For a whole-node [`Zeros] unit initializing the reduction that follows it: builds the same
          position with the zero expanded ({!optop.Expand_zero}) into a per-cell nest, which
          {!group_units} may fold into the reduction's segment. A thunk because the expansion mints
          loop symbols: the fold probes it under {!Indexing.discarding_symbols} and builds it for
          real only when it commits. Present whenever the zero-seed proof holds, so a recorded fold
          replays whatever the current zero policy; [f_fold_proposed] says whether that policy
          distributes the zero, which only a newly derived fold consults. *)
  f_fold_proposed : bool;
  f_orig : 'a funit option;
      (** On an expanded zero: the whole-node unit it was expanded from. A [`Solo] (serial) merge
          restores it, so a serial kernel is the same code whether derived or replayed. *)
}

let is_zero_unit (u : _ funit) =
  match u.f_sum with Some { s_top_zero = Some _; _ } -> true | _ -> false

(* Units: each real statement with the comments preceding it. Trailing comments attach to the last
   unit. [analyze] supplies per-unit analysis data: {!fission_segmented} runs
   {!analyze_parallel_chains}, while {!fission_replay} passes [fun _ _ -> ()] and skips it. *)
let collect_units ~analyze ~fold plc (stmts : Low_level.t list) : 'a funit list =
  let open Low_level in
  let is_glue = function Noop | Comment _ -> true | _ -> false in
  let mk index glue stmt =
    let f_sum = summarize_stmt plc stmt in
    let f_analysis = analyze f_sum stmt in
    {
      f_stmts = List.rev (stmt :: glue);
      f_index = index;
      f_sum;
      f_analysis;
      f_fold = None;
      f_fold_proposed = false;
      f_orig = None;
    }
  in
  let rec go index glue acc = function
    | [] -> (
        (* Trailing glue: attach to the last unit. *)
        match (acc, glue) with
        | _, [] | [], _ -> List.rev acc
        | last :: rest, glue ->
            List.rev ({ last with f_stmts = last.f_stmts @ List.rev glue } :: rest))
    | stmt :: tl when is_glue stmt -> go index (stmt :: glue) acc tl
    | stmt :: tl -> go (index + 1) [] (mk index glue stmt :: acc) tl
  in
  (* Each maximal run of whole-node zeros is stably sorted by the zeroed node's shape
     (gh-ocannl-1169): they are unconditional whole-node constant-zero writes with no reads and no
     computation between them, so they commute -- even a repeated node or overlapping storage
     receives the same zeros in any order ([mat_conflict] still keeps a repeated node out of one
     segment) -- and on GPU a zero segment keeps one launch only while its nodes share a lane-plan
     topology ({!zeros_keep_mapping}) -- in statement order a backward pass's gradient zeros
     alternate shapes and would cut at almost every unit. The order is a function of the code alone,
     like the units, so a recorded segmentation replays onto the same units. *)
  let shape u =
    match u.f_sum with
    | Some { s_top_zero = Some tn; _ } -> Array.to_list (Lazy.force tn.Tn.dims)
    | _ -> []
  in
  let sorted =
    List.group (go 0 [] [] stmts) ~break:(fun a b -> not (is_zero_unit a && is_zero_unit b))
    |> List.concat_map ~f:(function
      | u :: _ :: _ as run when is_zero_unit u ->
          List.stable_sort run ~compare:(fun a b ->
              [%compare: int * int list]
                (List.length (shape a), shape a)
                (List.length (shape b), shape b))
      | run -> run)
  in
  (* A unit's statement, between its leading glue and (on the last unit) the trailing glue. *)
  let stmt_of u = List.find_exn u.f_stmts ~f:(fun st -> not (is_glue st)) in
  let rec with_folds = function
    | u :: (v :: _ as rest) when is_zero_unit u ->
        let zero = stmt_of u in
        let fold = fold zero (stmt_of v) in
        let f_fold_proposed = Option.exists fold ~f:snd in
        let f_fold =
          Option.map fold ~f:(fun (expand, _) () ->
              Result.map (expand ()) ~f:(fun expanded ->
                  {
                    (mk u.f_index [] expanded) with
                    f_stmts =
                      List.map u.f_stmts ~f:(fun st -> if phys_equal st zero then expanded else st);
                    f_orig = Some u;
                  }))
        in
        { u with f_fold; f_fold_proposed } :: with_folds rest
    | u :: rest -> u :: with_folds rest
    | [] -> []
  in
  (* Folds pair each zero with the unit that follows it AFTER the sort, so a zero moved away from
     its reduction is simply not foldable (the zero-seed proof needs the reduction next). *)
  with_folds (List.mapi sorted ~f:(fun f_index u -> { u with f_index }))

type derived_segment_state = {
  gs_reads : Set.M(Tn).t;
  gs_writes : Set.M(Tn).t;
  gs_chains : chain_loop list list;
      (** Concatenation of the units' standalone chains, in statement order (the merged code's nest
          order): the baseline for {!aligned_merge}'s no-parallelism-loss guard. *)
}

type ('u, 's) segment = { g_units : 'u funit list; g_kind : segment_class; g_state : 's }

let seg_of_unit (u : derived_unit_analysis funit) :
    (derived_unit_analysis, derived_segment_state) segment =
  let gs_reads, gs_writes =
    match u.f_sum with
    | Some s -> (s.s_reads, s.s_writes)
    | None -> (Set.empty (module Tn), Set.empty (module Tn))
  in
  {
    g_units = [ u ];
    g_kind = u.f_analysis.fa_kind;
    g_state = { gs_reads; gs_writes; gs_chains = u.f_analysis.fa_chains };
  }

let merge_segs ~kind (a : (derived_unit_analysis, derived_segment_state) segment)
    (b : (derived_unit_analysis, derived_segment_state) segment) :
    (derived_unit_analysis, derived_segment_state) segment =
  let units = a.g_units @ b.g_units in
  {
    g_units =
      (match kind with
      | `Solo -> List.map units ~f:(fun u -> Option.value u.f_orig ~default:u)
      | `Normal | `Zeros -> units);
    g_kind = kind;
    g_state =
      {
        gs_reads = Set.union a.g_state.gs_reads b.g_state.gs_reads;
        gs_writes = Set.union a.g_state.gs_writes b.g_state.gs_writes;
        gs_chains = a.g_state.gs_chains @ b.g_state.gs_chains;
      };
  }

(* The within-kernel interference rule of {!analyze_parallel_chains}, reformulated as a cut
   criterion: a materialized node written on one side and touched on the other must not share a
   kernel — unless the merged statements pass the aligned cross-nest analysis without losing
   parallelism ({!aligned_merge}). Local-scratch pairs deliberately do NOT cut — the per-segment
   annotator retains the finer per-thread-privacy analysis for those (and simply declines to
   annotate when it fails). *)
let mat_conflict plc seg (s : stmt_summary) =
  let mat tn = Tn.Placements.is_materialized_peek plc tn in
  let hits w touched = Set.exists w ~f:(fun tn -> mat tn && Set.mem touched tn) in
  hits seg.g_state.gs_writes (Set.union s.s_reads s.s_writes)
  || hits s.s_writes (Set.union seg.g_state.gs_reads seg.g_state.gs_writes)

(* Whether extending [seg] with [u] keeps one parallelizable kernel: the merged statements pass
   {!analyze_parallel_chains} (its aligned cross-nest rule proves the dependency race-free) AND no
   nest's parallel size shrinks versus its standalone analysis. Alignment may trim linked chains to
   a common prefix; when it would, cutting (a launch boundary, today's behavior) is the better
   default than trading parallelism for one launch — and keeps the fissioned candidates of the
   schedule search at full per-segment parallelism.

   [max_chain] must match the cap the standalone chains ([seg.g_state.gs_chains],
   [u.f_analysis.fa_chains]) were computed under, so the no-loss comparison is arity-for-arity.

   [uniform_shapes] (the [arity_cuts] mode of {!fission_scheduled}): additionally require every
   materialized-writing nest's merged chain to carry the {e same} extent list. The GPU matmul
   sketches emit one geometry at the site's full arity over every such nest of the kernel
   ([companion_geometry], gh-ocannl-521/569), so a nest whose chain cannot follow that arity — a
   reduction over the site's minor axis, an initialization nest of the reduction target — makes
   every sketch seed of the shared segment decline; cutting it apart frees the site (gh-ocannl-574).
   Nests with no materialized writes have empty chains and are exempt, mirroring the coverage
   demand. *)
let aligned_merge ?max_chain ?(uniform_shapes = false) (opt : Low_level.optimized)
    (seg : (derived_unit_analysis, derived_segment_state) segment) (u : derived_unit_analysis funit)
    : bool =
  let llc =
    Low_level.unflat_lines (List.concat_map (seg.g_units @ [ u ]) ~f:(fun u' -> u'.f_stmts))
  in
  match analyze_parallel_chains ?max_chain { opt with llc } with
  | exception Bail -> false
  | merged -> (
      let no_loss =
        match
          List.for_all2 merged (seg.g_state.gs_chains @ u.f_analysis.fa_chains) ~f:(fun m s ->
              (* An uncountable merged chain is at least any countable one; an uncountable separate
                 chain proves no bound. *)
              match (chain_size m, chain_size s) with
              | Some m, Some s -> m >= s
              | None, Some _ -> true
              | _, None -> false)
        with
        | List.Or_unequal_lengths.Ok ok -> ok
        | Unequal_lengths -> false
      in
      no_loss
      &&
      match uniform_shapes with
      | false -> true
      | true -> (
          let extents chain = List.map chain ~f:(fun l -> l.cl_extent) in
          let nonempty c = if List.is_empty c then None else Some (extents c) in
          match List.filter_map merged ~f:nonempty with
          | [] -> true
          | e0 :: rest -> List.for_all rest ~f:(List.equal ( = ) e0)))

(* All tensor nodes a segment's code references — including scope ids' backing tnodes, so the
   filtered traced store retains every entry codegen consults — and whether it reads the merge
   buffer. *)
let code_footprint (llc : Low_level.t) : Set.M(Tn).t * bool =
  let open Low_level in
  let tns = ref (Set.empty (module Tn)) and merge = ref false in
  let add tn = tns := Set.add !tns tn in
  let rec code () llc =
    match llc with
    (* [Tile_mma] names its operand buffers directly; its scalar fallback is not entered. *)
    | Tile_mma { d = d_tn, _; a = a_tn, _; b = b_tn, _; _ } ->
        add d_tn;
        add a_tn;
        add b_tn
    | _ ->
        (match llc with
        | Declare_local { id; _ } | Set_local (id, _) -> add id.tn
        | Scan_loop { carried; _ } -> List.iter carried ~f:(fun c -> add c.prev.tn)
        | _ -> Option.iter (direct_write llc) ~f:add);
        fold_stmt_children ~stmt:code ~scalar ~init:() llc
  and scalar () (llsc : scalar_t) =
    Option.iter (direct_read llsc) ~f:(fun (tn, _, _) -> add tn);
    (match llsc with
    | Local_scope { id; _ } | Get_local id -> add id.tn
    | Get_merge_buffer (tn, _) ->
        add tn;
        merge := true
    | _ -> ());
    fold_scalar_children ~stmt:code ~scalar ~init:() llsc
  in
  code () llc;
  (!tns, !merge)

let segment_optimized (full : Low_level.optimized) (llc : Low_level.t) : Low_level.optimized =
  let tns, reads_merge = code_footprint llc in
  {
    Low_level.traced_store =
      Set.fold tns
        ~init:(Map.empty (module Tn))
        ~f:(fun acc tn ->
          match Map.find full.Low_level.traced_store tn with
          | Some data -> Map.add_exn acc ~key:tn ~data
          | None -> acc);
    optimize_ctx = full.Low_level.optimize_ctx;
    llc;
    merge_node = (if reads_merge then full.Low_level.merge_node else None);
    workgroup_shared = Set.filter full.Low_level.workgroup_shared ~f:(Set.mem tns);
    simdgroup_fragments = Set.filter full.Low_level.simdgroup_fragments ~f:(Set.mem tns);
    masked_fragments = Set.filter full.Low_level.masked_fragments ~f:(Set.mem tns);
    swizzled = Map.filter_keys full.Low_level.swizzled ~f:(Set.mem tns);
    pipelined = Map.filter_keys full.Low_level.pipelined ~f:(Set.mem tns);
    privatized_tiles =
      List.filter full.Low_level.privatized_tiles ~f:(fun (_target, tile) -> Set.mem tns tile);
    zero_fringe = Set.filter full.Low_level.zero_fringe ~f:(Set.mem tns);
    flip_candidates = full.Low_level.flip_candidates;
    spliced_rbw = Set.filter full.Low_level.spliced_rbw ~f:(Set.mem tns);
    source = full.Low_level.source;
  }

(* The hardware mapping a schedule gives the loops whose extents [extents] holds (one statement's,
   or one expanded zero's), as [(groups, active)]: the [Grid] groups those loops launch, and their
   iterations executed by distinct threads -- a split lane's padding threads are not work, and the
   [Serial] outer part of a preset split is work one thread repeats. Read off the schedule's ops,
   not the applied code: a probe must not mint the placements or nodes [apply] would. Only a
   statement's OWN loops count, so hardware loops elsewhere in the kernel -- which set its launch
   dimensions -- say nothing about it. A cooperative fold ({!fold_mma_schedule}) counts as a mapping
   no other schedule matches: it is the matrix-unit form of its one nest (gh-ocannl-1126). A
   [Workgroup_reduce] retype shares the workgroup slot of the statement's widest [Workgroup] loop
   rather than adding a dimension -- the lane geometry's cooperative preamble reduction is a sibling
   of its lane on the same [.x] threads (gh-ocannl-1124) -- so it adds threads only past that loop's
   width. {!statement_mappings} reads it per top-level statement of a kernel. *)
let mapping_of_loops extents (sched : schedule) : int * int =
  let open Low_level in
  let hw = function Grid | Workgroup | Workgroup_reduce -> true | _ -> false in
  let times a n = Option.value ~default:Int.max_value (Indexing.Checked.Int.mul a n) in
  let own ty =
    List.filter_map sched ~f:(function
      | Retype { axis; ty = ty' } when equal_axis_type ty ty' -> Hashtbl.find extents axis
      | _ -> None)
  in
  let widest l = List.fold l ~init:1 ~f:max in
  let lane = widest (own Workgroup) and reduce = widest (own Workgroup_reduce) in
  let g, a =
    List.fold sched
      ~init:(1, (reduce + lane - 1) / lane)
      ~f:(fun (g, a) op ->
        match op with
        | Retype { ty = Workgroup_reduce; _ } -> (g, a)
        | Retype { axis; ty } -> (
            match Hashtbl.find extents axis with
            | Some n when equal_axis_type ty Grid -> (times g n, times a n)
            | Some n when hw ty -> (g, times a n)
            | _ -> (g, a))
        | Split { axis; factor; outer; inner; _ } -> (
            match Hashtbl.find extents axis with
            | None -> (g, a)
            | Some n ->
                let blocks = (n + factor - 1) / factor in
                let g = if equal_axis_type outer Grid then times g blocks else g in
                let a =
                  match (hw outer, hw inner) with
                  | true, true -> times a n
                  | false, true -> times a (min factor n)
                  | true, false -> times a blocks
                  | false, false -> a
                in
                (g, a))
        | Fold_mma { query; _ } when Hashtbl.mem extents query -> (Int.max_value, Int.max_value)
        | _ -> (g, a))
  in
  (g, a)

(* {!mapping_of_loops} for each top-level statement of [llc] (comments and noops skipped), over the
   statement's own loops. *)
let statement_mappings (llc : Low_level.t) (sched : schedule) : (int * int) list =
  let open Low_level in
  let stmts = nonempty_stmts llc in
  List.map stmts ~f:(fun stmt ->
      let extents = Hashtbl.create (module Indexing.Symbol) in
      let rec loops () (llc : t) =
        match llc with
        | Tile_mma _ -> ()
        | _ ->
            (match llc with
            | For_loop { index; from_; to_; _ } ->
                Hashtbl.set extents ~key:index ~data:(to_ - from_ + 1)
            | _ -> ());
            fold_stmt_children ~stmt:loops ~scalar:(fun () _ -> ()) ~init:() llc
      in
      loops () stmt;
      mapping_of_loops extents sched)

(* The same pair for each node of a [`Zeros] segment under its zero schedule [sched]
   ({!zero_expansion} or a caller's replacement): the loops are the ones [sched]'s [Expand_zero]
   mints for the node, with the node's extents. A node the schedule does not expand stays a
   whole-node write in a serial kernel, [(1, 1)]. *)
let zero_mappings (tns : Tn.t list) (sched : schedule) : (int * int) list =
  List.map tns ~f:(fun tn ->
      match
        List.find_map sched ~f:(function
          | Expand_zero { tn = tn'; indices } when Tn.equal tn tn' -> Some indices
          | _ -> None)
      with
      | None -> (1, 1)
      | Some indices ->
          let extents = Hashtbl.create (module Indexing.Symbol) in
          List.iter2_exn indices
            (Array.to_list (Lazy.force tn.Tn.dims))
            ~f:(fun key data -> Hashtbl.set extents ~key ~data);
          mapping_of_loops extents sched)

(* Config [gpu_fission_keep_mapping] (gh-ocannl-1126). *)
let gpu_fission_keep_mapping = lazy (Utils.registered_flag ~arg_name:"gpu_fission_keep_mapping")

(* The probes of the schedule-aware merge decision ({!keeps_mapping}): [mp_kernel] is the schedule
   the kernel will actually receive, lanes included unless they are [off]; [mp_lane_trade], under
   [gpu_serial_lanes = admitted] only, the same schedule without the lane geometry (gh-ocannl-1167,
   gh-ocannl-1239). Lazy, so the configuration is read on the first merge probe, not for every
   routine. *)
type mapping_probe = {
  mp_kernel : Low_level.optimized -> schedule;
  mp_lane_trade : (Low_level.optimized -> schedule) option Lazy.t;
}

let mapping_probe ?lane_trade kernel =
  { mp_kernel = kernel; mp_lane_trade = Lazy.from_val lane_trade }

(* Whether a top-level statement has a lane path: the lane extension of its path ({!path_loops}
   [~lanes:true ~preamble_reductions:true] -- the shape alone, whatever the device's economics)
   reaches further than its plain path. A [laneless_nest] is a loop nest without one, which the lane
   geometry can never reach: a kernel holding one beside a lane nest is declined by
   {!lane_geometry}. *)
let lane_path stmt =
  List.length (path_loops ~lanes:true ~preamble_reductions:true stmt)
  > List.length (path_loops stmt)

let laneless_nest stmt = (not (List.is_empty (path_loops stmt))) && not (lane_path stmt)

(* The schedule-aware half of the merge decision (gh-ocannl-1126): [mapping.mp_kernel] is the
   per-segment default GPU schedule ({!fission_keep_mapping}): the schedule the kernel will actually
   receive, lane plans and lane geometry included -- and a merge the legality rules admit is still
   refused when some statement of the merged kernel gets less of its own mapping than it gets alone:
   fewer groups, or fewer active threads. Both kinds of merge are judged: a dependent one whose
   alignment trims a statement's chain to the common prefix (the composed [v.grad] merged with
   [w_v.grad], which reduces over the positions [v.grad]'s blocks own), and an independent one whose
   kernel no longer admits a statement's geometry (under [cut], the fused dV lane nest merged with
   dK, which is no lane nest; the lm_head logits beside the row max that trims them). A segment's
   statements were each admitted under this test, so comparing every statement with its standalone
   mapping is the same as comparing with the segment before the extension. Per statement, never the
   kernel's largest thread count: one well-mapped nest does not pay for another's lost one.

   Under [gpu_serial_lanes = admitted] ([mp_lane_trade], gh-ocannl-1167) the merge is judged on the
   plain plans instead, so a merge costing a nest nothing but its lanes is taken: the fused dV joins
   dK, both nests with a lane path, and the two merged on the plain plan beat dV cut apart onto its
   lanes on HIP. That trade is between nests with a lane path. A kernel that would also hold a loop
   nest with no lane path at all ({!laneless_nest}: a row statistic sharing the forward value pass's
   plain chain) declines the lanes for a neighbour that could never take them, which no measurement
   backs and which would cost the forward value pass its ~13% (gh-ocannl-1239). So such a merge must
   ALSO pass on [mp_kernel], except that a statement of the segment may keep the mapping it already
   has there: a lane nest the trade already took off its lanes loses nothing more to the lane-less
   neighbour. The admitted merges are thus a subset of the plain-plan ones.

   A mapping cut needs no retest after scope-local resolution ({!resolve_scope_crossings}). A cut
   whose new segment cannot replicate its scope-local definitions -- a unit between the definition
   and the cut writes a tensor the definition reads -- is merged back into a serial [`Solo] kernel,
   but the merge the cut refused would have been serial too: the writer then sits inside the merged
   segment (else resolution merges the legality-only segmentation back as well), together with the
   definition or its replica, a bare statement reading the node a nest writes -- which
   {!analyze_parallel_chains} declines (the bare group has no chain, so the alignment trims the
   component to nothing). If that analysis ever admits such a pair, a merged-back mapping cut has to
   take the refused merge instead. *)
let keeps_mapping ~(mapping : mapping_probe) ~standalone (opt : Low_level.optimized) seg
    (u : _ funit) =
  let units = seg.g_units @ [ u ] in
  let probe sched units =
    let llc = Low_level.unflat_lines (List.concat_map units ~f:(fun u' -> u'.f_stmts)) in
    Indexing.discarding_symbols (fun () ->
        statement_mappings llc (sched (segment_optimized opt llc)))
  in
  let keeps (g, a) (g0, a0) = g >= g0 && a >= a0 in
  let kept sched =
    match List.zip (probe sched units) (List.map units ~f:(standalone sched)) with
    | Unequal_lengths -> true
    | Ok pairs -> List.for_all pairs ~f:(fun (m, alone) -> keeps m alone)
  in
  match Lazy.force mapping.mp_lane_trade with
  | None -> kept mapping.mp_kernel
  | Some plain -> (
      kept plain
      &&
      let stmts = List.concat_map units ~f:(fun u' -> u'.f_stmts) in
      (not (List.exists stmts ~f:lane_path && List.exists stmts ~f:laneless_nest))
      ||
      let before = lazy (probe mapping.mp_kernel seg.g_units) in
      let n_before = List.length seg.g_units in
      match
        List.zip (probe mapping.mp_kernel units) (List.map units ~f:(standalone mapping.mp_kernel))
      with
      | Unequal_lengths -> true
      | Ok pairs ->
          List.for_alli pairs ~f:(fun i (m, alone) ->
              keeps m alone
              || i < n_before
                 && Option.exists (List.nth (Lazy.force before) i) ~f:(fun b -> keeps m b)))

(* The [`Zeros] half (gh-ocannl-1169): a zero segment shares ONE launch too, and {!zero_expansion}'s
   lane plans need one common topology across its nodes and a union launch within twice the largest
   node's own, or every node falls back to the two-loop presets -- the training step's 147 gradient
   zeros, of a dozen shapes, all did. So a zero joins a zero segment only when no node of the merged
   segment gets less of its own mapping under [zero_sched] than it gets alone, the rule
   {!keeps_mapping} applies to nests. *)
let zeros_keep_mapping ~zero_sched seg (u : _ funit) standalone =
  let tns =
    List.filter_map (seg.g_units @ [ u ]) ~f:(fun u' ->
        Option.bind u'.f_sum ~f:(fun s -> s.s_top_zero))
  in
  let merged = Indexing.discarding_symbols (fun () -> zero_mappings tns (zero_sched tns)) in
  List.for_all2_exn merged (List.map tns ~f:standalone) ~f:(fun (g, a) (g0, a0) ->
      g >= g0 && a >= a0)

let group_units ?max_chain ~arity_cuts ~fold_zeros ?mapping ~zero_sched (opt : Low_level.optimized)
    (units : derived_unit_analysis funit list) :
    ((derived_unit_analysis, derived_segment_state) segment list, refusal) Result.t =
  let plc = opt.Low_level.optimize_ctx.placements in
  let close cur acc = match cur with None -> acc | Some seg -> seg :: acc in
  (* Zeros are judged only where nests are: the schedule-aware merge rule is on. *)
  let zero_sched = Option.map mapping ~f:(fun _ -> zero_sched) in
  let zero_alone =
    let memo = Hashtbl.create (module Tn) in
    fun zero_sched tn ->
      Hashtbl.find_or_add memo tn ~default:(fun () ->
          List.hd_exn
            (Indexing.discarding_symbols (fun () -> zero_mappings [ tn ] (zero_sched [ tn ]))))
  in
  (* One standalone probe per unit, taken only when a merge is judged. An expanded zero shares its
     [f_index] with its whole-node [`Zeros] original, so the key carries the kind. *)
  let standalone =
    (* Keyed by the probe too: an [admitted] merge asks both of its probes (gh-ocannl-1239). *)
    let memo = Hashtbl.create (module Int) in
    fun sched (u : derived_unit_analysis funit) ->
      let key =
        (2 * u.f_index) + match u.f_analysis.fa_kind with `Zeros -> 1 | `Normal | `Solo -> 0
      in
      let probes = Hashtbl.find_or_add memo key ~default:(fun () -> ref []) in
      match List.Assoc.find !probes sched ~equal:phys_equal with
      | Some m -> m
      | None ->
          let llc = Low_level.unflat_lines u.f_stmts in
          let m =
            match
              Indexing.discarding_symbols (fun () ->
                  statement_mappings llc (sched (segment_optimized opt llc)))
            with
            | [ m ] -> m
            | _ -> (1, 1)
          in
          probes := (sched, m) :: !probes;
          m
  in
  let mergeable seg s u =
    (* In [arity_cuts] mode even a conflict-free extension must pass the uniform-shape rule: an
       unrelated nest of a different arity (the reduction target's initialization) fails the
       sketches' companion coverage just like a trimmed one. *)
    if arity_cuts then aligned_merge ?max_chain ~uniform_shapes:true opt seg u
    else
      ((not (mat_conflict plc seg s)) || aligned_merge ?max_chain opt seg u)
      && Option.for_all mapping ~f:(fun mapping -> keeps_mapping ~mapping ~standalone opt seg u)
  in
  (* gh-ocannl-1343: a whole-node [Zero_out] of scratch (a non-materialized node, so a [`Normal]
     unit the conflict rule never cuts) belongs with the unit that accumulates into it. Joined to
     the preceding segment while that unit cuts, the zero leaves its node crossing the boundary: the
     crossing is promoted to [On_device], and the promoted zero, a bare materialized write, bails
     the annotation of BOTH segments -- which then coalesce into one serial kernel. So such a zero
     joins the current segment only when the next unit, touching the node, would join it too. A next
     unit that cannot join a [`Normal] segment at all -- a [`Solo] one, whose accesses are unknown
     when it is opaque to the analysis -- splits the zero off whenever it may touch the node (review
     round 2): the zero then shares the serial unit's fate instead of the preceding segment's. *)
  let scratch_zero (u : _ funit) =
    match List.concat_map u.f_stmts ~f:Low_level.nonempty_stmts with
    | [ Low_level.Zero_out tn ] when not (Tn.Placements.is_materialized_peek plc tn) -> Some tn
    | _ -> None
  in
  let touches tn ~reads ~writes = Set.mem reads tn || Set.mem writes tn in
  let splits_from_user seg u next =
    match (scratch_zero u, next) with
    | Some tn, v :: _
      when not (touches tn ~reads:seg.g_state.gs_reads ~writes:seg.g_state.gs_writes) -> (
        match (v.f_analysis.fa_kind, v.f_sum) with
        | `Normal, Some s' ->
            touches tn ~reads:s'.s_reads ~writes:s'.s_writes
            && not (mergeable (merge_segs ~kind:`Normal seg (seg_of_unit u)) s' v)
        | `Normal, None -> false
        | (`Solo | `Zeros), f_sum ->
            Option.for_all f_sum ~f:(fun s' -> touches tn ~reads:s'.s_reads ~writes:s'.s_writes))
    | _ -> false
  in
  let rec go cur acc = function
    | [] -> List.rev (close cur acc)
    | u :: tl -> (
        match (cur, u.f_analysis.fa_kind, u.f_sum) with
        | Some ({ g_kind = `Normal; _ } as seg), `Normal, Some s
          when mergeable seg s u && not (splits_from_user seg u tl) ->
            go (Some (merge_segs ~kind:`Normal seg (seg_of_unit u))) acc tl
        | Some ({ g_kind = `Zeros; _ } as seg), `Zeros, Some s
          when (not (mat_conflict plc seg s))
               && Option.for_all zero_sched ~f:(fun zero_sched ->
                   zeros_keep_mapping ~zero_sched seg u (zero_alone zero_sched)) ->
            go (Some (merge_segs ~kind:`Zeros seg (seg_of_unit u))) acc tl
        | _ -> go (Some (seg_of_unit u)) (close cur acc) tl)
  in
  (* The zero fold (gh-ocannl-1175), as a pass over the finished segmentation: a singleton
     whole-node zero segment folds, expanded, into the segment of the reduction it initializes only
     when that WHOLE segment re-admits every one of its units with the zero at its head. So the fold
     removes the zero's launch and changes nothing else -- no segment is cut, no other merge
     appears. Folding while grouping instead let the expanded zero join the preceding segment and
     bridge sibling reductions its whole-node form had kept apart: the q and k projections of a GPT2
     layer, merged into one kernel no matmul sketch reaches, doubled the tuned CUDA step
     (staging#934, reverted). The decision is a probe that leaves no symbol trace; only a committed
     fold builds the expansion for real (the decision does not depend on symbol names). *)
  let readmits z seg =
    match z.f_analysis.fa_kind with
    | `Normal ->
        Option.is_some
          (List.fold_until seg.g_units ~init:(seg_of_unit z)
             ~f:(fun acc u ->
               match u.f_sum with
               | Some s when mergeable acc s u ->
                   Continue (merge_segs ~kind:`Normal acc (seg_of_unit u))
               | _ -> Stop None)
             ~finish:Option.some)
    | `Zeros | `Solo -> false
  in
  let rec fold_pass = function
    | ({ g_kind = `Zeros; g_units = [ { f_fold = Some expand; f_fold_proposed = true; _ } ]; _ } as
       zeros)
      :: ({ g_kind = `Normal; _ } as seg)
      :: rest ->
        let open Result_syntax in
        let* admits =
          Indexing.discarding_symbols (fun () ->
              let+ expanded = expand () in
              readmits expanded seg)
        in
        if admits then
          (* Preserve the pre-Result right-to-left [::] minting order: evaluate the tail's accepted
             folds before committing this fold's [expand ()] so freshly minted [Expand_zero] symbol
             IDs stay identical to the base (gh-ocannl-1463). *)
          let* tail = fold_pass rest in
          let+ expanded = expand () in
          let merged =
            List.fold seg.g_units ~init:(seg_of_unit expanded) ~f:(fun acc u ->
                merge_segs ~kind:`Normal acc (seg_of_unit u))
          in
          merged :: tail
        else
          let+ tail = fold_pass (seg :: rest) in
          zeros :: tail
    | seg :: rest ->
        let open Result_syntax in
        let+ tail = fold_pass rest in
        seg :: tail
    | [] -> Ok []
  in
  let segs = go None [] units in
  if fold_zeros then fold_pass segs else Ok segs

(** {3 Scope-local replication across segments (option (b) v2)} *)

exception Unfissionable
(* Malformed scope-local shape (a scope id referenced with no defining statement before it, or a
   merge cascade reaching the first segment): the driver falls back to single-kernel compilation.
   Repairable crossings do not raise — they return [None] from [plan_replicas] and merge their
   segment range instead. *)

(* Def units of scope id [id] strictly before unit index [limit]: the declaring unit and every unit
   that [Set_local]s it from outside. *)
let def_units_of (units : 'u funit array) ~limit id =
  Array.to_list units
  |> List.filter ~f:(fun u ->
      u.f_index < limit
      &&
      match u.f_sum with
      | None -> false
      | Some s ->
          List.mem s.s_scope_declares id ~equal:Low_level.equal_scope_id
          || List.mem s.s_scope_writes id ~equal:Low_level.equal_scope_id)

(* The replica set for one segment: transitive closure of def units over the scope ids they read
   themselves. Returns [None] when replication is invalid — a def unit writes tensors or is opaque,
   or a unit between the (earliest) def and the segment start writes a tensor some def reads (the
   replica would compute a different value than the original definition did). *)
let plan_replicas (units : 'u funit array) ~seg_start (ext_ids : Low_level.scope_id list) :
    'u funit list option =
  let module SId = struct
    let equal = Low_level.equal_scope_id
  end in
  let rec closure needed_ids collected =
    match needed_ids with
    | [] -> collected
    | id :: rest ->
        let defs = def_units_of units ~limit:seg_start id in
        if List.is_empty defs then raise Unfissionable;
        let fresh = List.filter defs ~f:(fun d -> not (List.mem collected d ~equal:phys_equal)) in
        let more_ids =
          List.concat_map fresh ~f:(fun d ->
              match d.f_sum with None -> [] | Some s -> s.s_scope_reads)
          |> List.filter ~f:(fun id' ->
              (not (List.mem rest id' ~equal:SId.equal))
              && not
                   (List.exists collected ~f:(fun d ->
                        match d.f_sum with
                        | None -> false
                        | Some s -> List.mem s.s_scope_declares id' ~equal:SId.equal)))
        in
        closure (rest @ more_ids) (collected @ fresh)
  in
  match closure ext_ids [] with
  | [] -> Some []
  | defs ->
      let defs = List.sort defs ~compare:(fun a b -> Int.compare a.f_index b.f_index) in
      let valid =
        List.for_all defs ~f:(fun d ->
            match d.f_sum with None -> false | Some s -> Set.is_empty s.s_writes)
        &&
        let def_reads =
          List.fold defs
            ~init:(Set.empty (module Tn))
            ~f:(fun acc d -> match d.f_sum with None -> acc | Some s -> Set.union acc s.s_reads)
        in
        let earliest = (List.hd_exn defs).f_index in
        Array.for_all units ~f:(fun u ->
            u.f_index <= earliest || u.f_index >= seg_start
            ||
            match u.f_sum with
            | None -> false
            | Some s -> Set.is_empty (Set.inter s.s_writes def_reads))
      in
      if valid then Some defs else None

(* External scope ids a segment references: read or written by its units but not declared by an
   earlier unit of the same segment (statement order is preserved, so any in-segment declaration
   precedes in-segment uses of well-formed code). *)
let seg_external_ids seg =
  let declared =
    List.concat_map seg.g_units ~f:(fun u ->
        match u.f_sum with None -> [] | Some s -> s.s_scope_declares)
  in
  List.concat_map seg.g_units ~f:(fun u ->
      match u.f_sum with None -> [] | Some s -> s.s_scope_reads @ s.s_scope_writes)
  |> List.filter ~f:(fun id -> not (List.mem declared id ~equal:Low_level.equal_scope_id))
  |> List.dedup_and_sort ~compare:Low_level.compare_scope_id

(* Resolve scope-local crossings: per segment, either a replica plan or a forced merge of the
   def..use segment range (the merged segment runs serially — exactly today's behavior for that
   region). Restarts after each merge; terminates because the segment count strictly decreases. *)
let rec resolve_scope_crossings (units : derived_unit_analysis funit array)
    (segs : (derived_unit_analysis, derived_segment_state) segment list) :
    (derived_unit_analysis, derived_segment_state) segment list
    * derived_unit_analysis funit list list =
  let plans =
    List.map segs ~f:(fun seg ->
        let ext = seg_external_ids seg in
        if List.is_empty ext then `Replicas []
        else
          let seg_start = (List.hd_exn seg.g_units).f_index in
          match plan_replicas units ~seg_start ext with
          | Some defs -> `Replicas defs
          | None -> `Merge_back seg_start)
  in
  match List.findi plans ~f:(fun _ -> function `Merge_back _ -> true | `Replicas _ -> false) with
  | None ->
      (segs, List.map plans ~f:(function `Replicas defs -> defs | `Merge_back _ -> assert false))
  | Some (j, _) ->
      (* Merge from the segment holding the earliest def through segment [j]. We do not know the def
         segment without re-running the failed plan; merging [j] with its predecessor is the minimal
         step that makes progress and re-checks. *)
      if j = 0 then raise Unfissionable
      else
        let before = List.take segs (j - 1) in
        let merged =
          match List.drop segs (j - 1) with
          | a :: b :: rest -> merge_segs ~kind:`Solo a b :: rest
          | _ -> assert false
        in
        resolve_scope_crossings units (before @ merged)

(* Per segment (units + replicas): the (reads, writes) tensor-node footprint. *)
let seg_footprints (segs_with_replicas : (('u, 's) segment * 'u funit list) list) :
    (Set.M(Tn).t * Set.M(Tn).t) list =
  List.map segs_with_replicas ~f:(fun (seg, replicas) ->
      List.fold (replicas @ seg.g_units)
        ~init:(Set.empty (module Tn), Set.empty (module Tn))
        ~f:(fun (r, w) u ->
          match u.f_sum with
          | None -> (r, w)
          | Some s -> (Set.union r s.s_reads, Set.union w s.s_writes)))

let crosses_segments segs_with_replicas tn =
  List.count (seg_footprints segs_with_replicas) ~f:(fun (r, w) -> Set.mem r tn || Set.mem w tn)
  >= 2

(* Record [tn]'s prior placement entry BEFORE mutating [plc] so an asynchronous raise (e.g.
   [Sys.Break] at any allocation in the promotion loop) still restores [tn] in
   {!with_fission_state}'s handler. *)
let record_and_promote ~promoted plc tn provenance =
  let prior = Tn.Placements.raw_entry plc tn in
  promoted := (tn, prior) :: !promoted;
  Tn.Placements.promote_local_to_device plc tn provenance

(* Settle written nodes whose accesses (including replicas') span segments: kernel-local arrays do
   not survive a launch boundary. A [Never_virtual] node can look materialized to the size heuristic
   while remaining eligible for [Fuse_epilogue]'s shared placement (gh-ocannl-2347). Resolve the
   crossing before per-segment schedules are computed so geometry and fusion both see the persistent
   allocation. Records every prior entry in [promoted] before mutating [plc] so coalescing or any
   raise restores unneeded or failed promotions. *)
let promote_crossing ~promoted plc (segs_with_replicas : (('u, 's) segment * 'u funit list) list) :
    unit =
  let footprints = seg_footprints segs_with_replicas in
  let written =
    List.fold footprints ~init:(Set.empty (module Tn)) ~f:(fun acc (_, w) -> Set.union acc w)
  in
  let touched = List.map footprints ~f:(fun (r, w) -> Set.union r w) in
  Set.iter written ~f:(fun tn ->
      if (not (settled_on_device plc tn)) && List.count touched ~f:(fun t -> Set.mem t tn) >= 2 then
        record_and_promote ~promoted plc tn (Site "177:fission-multi-segment"))

(* Expand-and-annotate schedule for a segment of materialized whole-node [Zero_out]s (GPU): the
   expanded nests get the same geometry policy as {!default_gpu}'s chains. Below [min_parallel]
   (largest node) the zeros stay whole-node — a serial kernel renders them as [memset]. *)
let zero_expansion ?block_size ?min_parallel ?workgroup_fill
    ~(limits : Backend_intf.hardware_limits) (tns : Tn.t list) : schedule =
  let block_size, min_parallel = preset_sizes ~limits ?block_size ?min_parallel () in
  let dims tn = Lazy.force tn.Tn.dims in
  let numel tn = Array.fold (dims tn) ~init:1 ~f:( * ) in
  if
    List.exists tns ~f:(fun tn -> Array.is_empty (dims tn))
    (* A rank-0 expansion is a bare write: uncoverable in a multi-threaded kernel. *)
    || List.fold tns ~init:0 ~f:(fun m tn -> max m (numel tn)) < min_parallel
  then []
  else
    let fill = Option.value workgroup_fill ~default:(gpu_schedule_workgroup_fill ()) in
    let expanded =
      List.map tns ~f:(fun tn ->
          let op, syms = expand_zero ~tn in
          let loops = List.zip_exn syms (Array.to_list (dims tn)) in
          (op, loops, gpu_parallel_suffix ~block_size ~min_parallel ~extent:snd loops))
    in
    (* The lane plans, over each node's non-singleton loops (a singleton stays a serial loop outside
       them): an expanded zero writes every cell of its own node exactly once, so its whole loop set
       is a proved chain, and the nodes are independent. The same common-topology rule, device caps
       and no-loss test against the two-loop plan as {!default_gpu}'s. *)
    let lane_plans =
      let chains =
        List.map expanded ~f:(fun (_, loops, _) -> List.filter loops ~f:(fun (_, n) -> n > 1))
      in
      if List.exists chains ~f:List.is_empty then None
      else
        let* plans = plan_chains ~block_size ~fill ~limits chains in
        Option.some_if
          (lane_plans_gain ~block_size
             ~preset:(List.map expanded ~f:(fun (_, _, selected) -> List.map selected ~f:snd))
             plans)
          (List.filter_opt plans)
    in
    match lane_plans with
    | Some plans ->
        List.concat (List.map2_exn expanded plans ~f:(fun (op, _, _) p -> op :: plan_ops p))
    | None ->
        List.concat_map expanded ~f:(fun (op, _, selected) ->
            if List.is_empty selected then assert false;
            op :: two_loop_ops ~block_size selected)

let seg_llc replicas seg =
  Low_level.unflat_lines (List.concat_map (replicas @ seg.g_units) ~f:(fun u -> u.f_stmts))

(* Statement-crossing [Local] intermediates: a nest whose only writes land in [Local] scratch gets
   no parallel chain — the annotator's coverage property quantifies over {e materialized} writes —
   and Local producer/consumer edges deliberately do not cut, so such producers either drag their
   whole segment down to a serial 1x1 launch (when no materialized-writing nest shares it, e.g. a
   softmax max/denominator pair feeding a scalar loss) or are redundantly re-executed by every
   hardware thread of an annotated kernel (e.g. layer-norm statistics). Small reduction
   intermediates land exactly here: [most_local_materialized_mode] keeps any node under the stack
   threshold [Local]. Promoting the statement-crossing ones to [On_device] up front lets the
   ordinary materialized machinery apply — chains qualify, [mat_conflict] cuts, aligned merges keep
   single kernels — with the fission boundary supplying the synchronization. Within-statement
   scratch is untouched. Records every prior entry in [promoted] before mutating [plc]; the caller
   restores promotions that fission did not end up needing or on any raise (see the undo filter and
   the fallback paths — restoring is sound because schedules computed under the stricter
   materialized view remain valid for a [Local] node, cf. {!Tn.Placements.raw_entry}). *)
let promote_statement_crossing_locals ~promoted plc (stmts : Low_level.t list) : unit =
  let summaries = List.map stmts ~f:(summarize_stmt plc) in
  let footprints = List.map stmts ~f:(fun s -> fst (code_footprint s)) in
  let crossing tn i = List.existsi footprints ~f:(fun j fp -> j <> i && Set.mem fp tn) in
  List.iteri summaries ~f:(fun i -> function
    | None -> ()
    | Some s ->
        Set.iter s.s_writes ~f:(fun tn ->
            let eligible =
              match Tn.Placements.get plc tn with
              | Some ((Virtual | Effectively_constant | On_device), _) -> false
              | Some ((Local | Never_virtual), _) | None ->
                  not (Tn.Placements.is_materialized_peek plc tn)
            in
            if eligible && crossing tn i then
              record_and_promote ~promoted plc tn (Site "178:fission-live-range-crossing")))

(* Where lanes are only [Lanes_admitted] (gh-ocannl-1167), a merge between nests the lanes can reach
   is judged on the plain plans: a merge that costs a nest nothing but its lanes is taken, and the
   kernel it lands in keeps them wherever it still admits them. A merge bringing in a nest the lanes
   can never reach is judged on the lanes too (gh-ocannl-1239, {!keeps_mapping}). *)
let fission_keep_mapping ~is_gpu ~limits =
  if is_gpu && Lazy.force gpu_fission_keep_mapping then
    let mode = lazy (serial_lanes_for limits) in
    let lanes = lazy (not (equal_serial_lanes (Lazy.force mode) Lanes_off)) in
    Some
      {
        mp_kernel = (fun opt -> default_gpu ~lanes:(Lazy.force lanes) ~limits opt);
        mp_lane_trade =
          lazy
            (Option.some_if
               (equal_serial_lanes (Lazy.force mode) Lanes_admitted)
               (fun opt -> default_gpu ~lanes:false ~limits opt));
      }
  else None

(* The expanded form of a whole-node [zero] that {!group_units} may fold into the reduction [next]
   that it initializes: [next] owns every cell under the shared zero-seed proof, and the supplied
   policy distributes the zero (CPU and below-threshold zeroing keep their whole-node form). It
   reuses Expand_zero itself, withholding the hardware geometry: the folded segment's own schedule
   maps the per-cell nest together with the reduction, as the sketch families' zero companions. *)
let reduction_zero_fold ?zero_sched (opt : Low_level.optimized) (zero : Low_level.t)
    (next : Low_level.t) : ((unit -> (Low_level.t, refusal) Result.t) * bool) option =
  match zero with
  | Low_level.Zero_out tn when Option.is_some (Low_level.zero_seed_candidate tn next) ->
      (* The expansion is a function of the proven target alone, so derived and replayed folds mint
         the same code whatever the policy; the policy (asked without keeping the symbols its
         schedule mints) only decides whether a NEW fold is proposed. Replay omits [zero_sched]. *)
      let expand () =
        Result.map
          (probe_opt_op { opt with llc = zero } (fst (expand_zero ~tn)))
          ~f:(fun expanded -> expanded.Low_level.llc)
      in
      let proposed =
        Option.value_map zero_sched ~default:false ~f:(fun zero_sched ->
            Indexing.discarding_symbols (fun () ->
                List.exists (zero_sched [ tn ]) ~f:(function
                  | Expand_zero { tn = target; _ } -> Tn.equal tn target
                  | _ -> false)))
      in
      Some (expand, proposed)
  | _ -> None

(* gh-ocannl-1480: [`Unfolded] is the unfissioned routine (a one-segment segmentation) whose head is
   a whole-node zero left as it is although its fold is provable. Without it a replay could not tell
   that segment from a folded one -- a [`Normal] segment opening with a [`Zeros] unit, which it
   rebuilds expanded -- and replayed every such single-kernel winner as code it was not timed as. *)
type segment_kind = [ segment_class | `Unfolded ] [@@deriving sexp, equal]
type segmentation = (segment_kind * int) list [@@deriving sexp, equal]
type fission_segment = segment_class * Low_level.optimized * schedule * Low_level.optimized

let segment_class : segment_kind -> segment_class = function
  | `Unfolded -> `Normal
  | #segment_class as k -> k

let misfit_segmentation what =
  refuse ~check:"Schedule.fission_segmented" ("the recorded segmentation " ^ what)

(* The segments a recorded plan cuts [units] into ([units] it covers exactly, checked by the
   caller): consecutive runs of the plan's lengths, each of the plan's kind. *)
let segments_of_plan (units : 'u funit list) (plan : segmentation) :
    (('u, unit) segment list, refusal) Result.t =
  let rec go rest acc = function
    | [] -> Ok (List.rev acc)
    | (kind, n) :: plan_rest -> (
        match List.split_n rest n with
        | u :: us, rest when n > 0 ->
            (* A [`Normal] segment opening with a whole-node zero is a folded one ({!group_units}):
               only the fold puts a [`Zeros] unit at a [`Normal] segment's head -- the unfissioned
               routine's one segment included, which {!fission_segmented}'s fallback records as
               [`Unfolded] when its head zero stayed whole (gh-ocannl-1480). *)
            let open Result_syntax in
            let* u =
              match (kind, u) with
              | `Normal, { f_fold = Some expand; _ } when is_zero_unit u -> expand ()
              | _ -> Ok u
            in
            let kind = segment_class kind in
            go rest ({ g_units = u :: us; g_kind = kind; g_state = () } :: acc) plan_rest
        | _ -> misfit_segmentation "has an empty segment")
  in
  go units [] plan

(* A scatter statement {!packetize_scatter} rewrites, as its recognizer matched it: what the packet
   nests are built from. *)
type scatter_packet_site = {
  sp_tn : Tn.t;
  sp_idcs : Indexing.Index_vec.t;
  sp_dyn_axis : int;
  sp_selector : Low_level.scalar_t;
  sp_guard : Low_level.scalar_arg option;
  sp_debug : string;
  sp_channel : Indexing.symbol;
  sp_channels : int;
  sp_position : Indexing.symbol;
  sp_positions : int;
  sp_outer : (Indexing.symbol * int) list;
  sp_rows : int;
  sp_packets : int;
  sp_mask_dims : int array;
  sp_update : Low_level.scalar_t -> Low_level.scalar_t;
}

(* Positions per mask word: one bit each. *)
let scatter_packet_size = 16

(* The scatter statement {!packetize_scatter} rewrites, or [None]: a read-only match that mints
   nothing. *)
let scatter_packet_site ~plc ~min_parallel (stmt : Low_level.t) : scatter_packet_site option =
  let open Low_level in
  let exception Decline in
  let independent tn = Option.is_none (Tn.slice_of tn) && Option.is_none (Tn.alias_of tn) in
  try
    let rec peel loops = function
      | For_loop { index; from_ = 0; to_; axis = Serial; body } when to_ >= 0 && to_ < 4096 ->
          peel ((index, to_ + 1) :: loops) body
      | guarded -> (List.rev loops, guarded)
    in
    let loops, guarded = peel [] stmt in
    let guard, leaf =
      match guarded with If { cond; body } -> (Some cond, body) | leaf -> (None, leaf)
    in
    match (List.rev loops, leaf) with
    | ( (channel, channels) :: (position, positions) :: outer_rev,
        Set_dynamic { tn; idcs; dyn_axis; dyn_value = selector, prec; llsc; debug } )
      when List.length outer_rev <= 1
           && channels >= 32 && channels <= 1024 && positions >= scatter_packet_size
           && Indexing.Index_vec.length idcs = 2
           && (dyn_axis = 0 || dyn_axis = 1) ->
        let dims = Lazy.force tn.Tn.dims in
        let other_axis = 1 - dyn_axis in
        if
          Array.length dims <> 2
          || dims.(other_axis) <> channels
          || (not
                (Indexing.equal_axis_index
                   (Indexing.Index_vec.get idcs other_axis)
                   (Iterator channel)))
          || (not (Indexing.equal_axis_index (Indexing.Index_vec.get idcs dyn_axis) (Fixed_idx 0)))
          || (not (Ops.equal_prec (Lazy.force tn.Tn.storage_prec) Ops.single))
          || (not (independent tn))
          || not (Tn.Placements.is_materialized_peek plc tn)
        then raise Decline;
        let rows = dims.(dyn_axis) in
        let outer = List.rev outer_rev in
        let tokens = List.fold outer ~init:positions ~f:(fun n (_, extent) -> n * extent) in
        if rows < 32 || rows > 4096 || tokens < 128 || tokens > 4096 || rows * tokens > 4_194_304
        then raise Decline;
        (* A storage-typed integer read needs exactly the address cast used by Set_dynamic. The
           original guard, when present, still sees the selector at its own precision. *)
        (match (selector, Ops.prec_family prec) with
        | Get (ids, _), Ops.Scalar_integer when Ops.equal_prec (Lazy.force ids.Tn.storage_prec) prec
          ->
            ()
        | _ -> raise Decline);
        let plain_index = function
          | Indexing.Fixed_idx _ | Iterator _ | Affine _ -> true
          | Concat _ | Sub_axis -> false
        in
        let rec plain_scalar = function
          | Constant _ | Constant_bits _ -> true
          | Embed_index idx -> plain_index idx
          | Get (src, idx) ->
              (not (Tn.equal tn src))
              && independent src
              && Indexing.Index_vec.for_all idx ~f:plain_index
          | Unop (_, (x, _)) -> plain_scalar x
          | Round_read (r, _) -> plain_scalar (scalar_of_read r)
          | Binop (_, (x, _), (y, _)) -> plain_scalar x && plain_scalar y
          | Ternop (_, (x, _), (y, _), (z, _)) -> plain_scalar x && plain_scalar y && plain_scalar z
          | Get_local _ | Get_dynamic _ | Get_merge_buffer _ | Local_scope _ -> false
        in
        (* A guard on a loop coordinate can make a payload access legal. Keep the rewrite to the
           one-hot selector's range tests, which prove no such bound. *)
        let rec selector_guard = function
          | Binop (Ops.And, (a, _), (b, _)) -> selector_guard a && selector_guard b
          | Binop (Ops.Cmple, (Constant zero, _), (id, _)) ->
              Float.equal zero 0. && equal_scalar_t id selector
          | Binop (Ops.Cmplt, (id, _), (Constant bound, _)) ->
              Float.equal bound (Float.of_int rows) && equal_scalar_t id selector
          | _ -> false
        in
        if
          (not (plain_scalar selector))
          || List.mem
               (scalar_value_syms ~locals:(Hashtbl.create (module Int)) selector)
               channel ~equal:Indexing.equal_symbol
          || not (Option.for_all guard ~f:(fun (g, _) -> selector_guard g))
        then raise Decline;
        let self_read = function
          | Get_dynamic { tn = src; idcs = read; dyn_axis = axis; dyn_value = v, p } ->
              Tn.equal tn src && axis = dyn_axis
              && Indexing.Index_vec.equal read idcs
              && Ops.equal_prec p prec && equal_scalar_t v selector
          | _ -> false
        in
        let update =
          match llsc with
          | Binop (Ops.Add, (lhs, p), ((rhs, _) as arg))
            when self_read lhs && plain_scalar rhs && not (mentions_rng_conversion rhs) ->
              fun acc -> Binop (Ops.Add, (acc, p), arg)
          | Binop (Ops.Add, ((lhs, _) as arg), (rhs, p))
            when self_read rhs && plain_scalar lhs && not (mentions_rng_conversion lhs) ->
              fun acc -> Binop (Ops.Add, arg, (acc, p))
          | _ -> raise Decline
        in
        let packets = (positions + scatter_packet_size - 1) / scatter_packet_size in
        let dims = Array.of_list (List.map outer ~f:snd @ [ packets; rows ]) in
        if Int.min (Array.fold dims ~init:1 ~f:( * )) (rows * channels) < min_parallel then
          raise Decline;
        Some
          {
            sp_tn = tn;
            sp_idcs = idcs;
            sp_dyn_axis = dyn_axis;
            sp_selector = selector;
            sp_guard = guard;
            sp_debug = debug;
            sp_channel = channel;
            sp_channels = channels;
            sp_position = position;
            sp_positions = positions;
            sp_outer = outer;
            sp_rows = rows;
            sp_packets = packets;
            sp_mask_dims = dims;
            sp_update = update;
          }
    | _ -> raise Decline
  with Decline -> None

(* The mask-building nest and the per-row, per-channel apply nest replacing [sp]'s statement,
   together with the updated [traced_store] registering the minted On_device mask node. *)
let scatter_packet_nests ~(traced_store : Low_level.traced_store) (sp : scatter_packet_site) :
    Low_level.t list * Low_level.traced_store =
  let open Low_level in
  let {
    sp_tn = tn;
    sp_idcs = idcs;
    sp_dyn_axis = dyn_axis;
    sp_selector = selector;
    sp_guard = guard;
    sp_debug = debug;
    sp_channel = channel;
    sp_channels = channels;
    sp_position = position;
    sp_positions = positions;
    sp_outer = outer;
    sp_rows = rows;
    sp_packets = packets;
    sp_mask_dims = dims;
    sp_update = update;
  } =
    sp
  in
  let compare_prec = Ops.index_prec () in
  let masks = new_tile (Tn.Specified Ops.uint32) ~label:"scatter_mask" ~owner:tn dims in
  (* Scratch placement belongs to this fresh node. If fission or replay declines, nothing in the
     caller's placement table keeps the discarded node alive. *)
  Tn.update_memory_mode masks On_device (Site "2443:scatter-mask");
  let traced_store =
    Map.add_exn traced_store ~key:masks
      ~data:
        {
          (default_traced_array masks) with
          has_assignment = true;
          read_by_other = true;
          is_accessing = true;
        }
  in
  let it s = Indexing.Iterator s in
  let index s = Embed_index (it s) in
  let loop (index, extent) body =
    For_loop { index; from_ = 0; to_ = extent - 1; axis = Serial; body }
  in
  let nest loops body = List.fold_right loops ~init:body ~f:loop in
  let word = Ops.uint32 in
  let uint n = (Constant (Float.of_int n), word) in
  let bin op a b = Binop (op, (a, word), (b, word)) in
  let zero = fst (uint 0) and one = fst (uint 1) and two = fst (uint 2) in
  let when_ cond body = If { cond = (cond, word); body } in
  let read_word id = Get_local id in
  let declare id = Declare_local { id; needs_init = true } in
  let mask_idcs outer packet row =
    Indexing.Index_vec.of_list (List.map outer ~f:(fun (s, _) -> it s) @ [ it packet; it row ])
  in
  let build_outer = List.map outer ~f:(fun (s, extent) -> (s, (Indexing.get_symbol (), extent))) in
  let build_loops = List.map build_outer ~f:snd in
  let packet = Indexing.get_symbol () and row = Indexing.get_symbol () in
  let bit = Indexing.get_symbol () in
  let back_index =
    subst_axis_index ~sym:position
      ~by:{ terms = [ (scatter_packet_size, packet); (-1, bit) ]; offset = scatter_packet_size - 1 }
  in
  let fidx idx =
    Indexing.rename_symbols idx ~f:(fun s ->
        List.Assoc.find build_outer s ~equal:Indexing.equal_symbol
        |> Option.value_map ~default:s ~f:fst)
    |> back_index
  in
  let match_row =
    Binop (Ops.Cmpeq, (map_scalar ~fidx selector, compare_prec), (index row, compare_prec))
  in
  let hit = Ternop (Ops.Where, (match_row, compare_prec), uint 1, uint 0) in
  let hit =
    Option.value_map guard ~default:hit ~f:(fun (cond, p) ->
        Ternop (Ops.Where, (map_scalar ~fidx cond, p), (hit, word), uint 0))
  in
  let mask = get_scope masks in
  let set_bit = Set_local (mask, bin Ops.Add (bin Ops.Mul (read_word mask) two) hit) in
  let set_bit =
    if positions % scatter_packet_size = 0 then set_bit
    else when_ (range_guard ~iprec:word (back_index (it position)) positions) set_bit
  in
  let idcs_mask = mask_idcs build_loops packet row in
  let build =
    let llsc =
      Local_scope
        {
          id = mask;
          body = Seq (Set_local (mask, zero), loop (bit, scatter_packet_size) set_bit);
          orig_indices = idcs_mask;
          mint = Schedule_minted;
        }
    in
    nest
      (build_loops @ [ (packet, packets); (row, rows) ])
      (Set { tn = masks; idcs = idcs_mask; llsc; debug = "" })
  in
  let packet = Indexing.get_symbol () and row = Indexing.get_symbol () in
  let idcs = Indexing.Index_vec.with_axis idcs dyn_axis (it row) in
  let mask = get_scope masks and seen = get_scope masks and acc = get_scope tn in
  let forward_index =
    subst_axis_index ~sym:position
      ~by:{ terms = [ (scatter_packet_size, packet); (1, position) ]; offset = 0 }
  in
  let hit = Set_local (acc, map_scalar ~fidx:forward_index (update (Get_local acc))) in
  let hit =
    if positions % scatter_packet_size = 0 then hit
    else
      (* The mask excludes tail positions, but the access proof needs the affine bound at the read
         site. *)
      when_ (range_guard ~iprec:word (forward_index (it position)) positions) hit
  in
  let decode =
    loop (position, scatter_packet_size)
      (Seq
         ( when_ (bin Ops.Cmpne (bin Ops.Mod (read_word mask) two) zero) hit,
           Set_local (mask, bin Ops.Div (read_word mask) two) ))
  in
  let apply_packet =
    unflat_lines
      [
        declare mask;
        Set_local (mask, Get (masks, mask_idcs outer packet row));
        when_
          (bin Ops.Cmpne (read_word mask) zero)
          (Seq
             ( when_
                 (bin Ops.Cmpeq (read_word seen) zero)
                 (Seq (Set_local (acc, Get (tn, idcs)), Set_local (seen, one))),
               decode ));
      ]
  in
  let apply =
    nest
      [ (row, rows); (channel, channels) ]
      (unflat_lines
         [
           declare seen;
           declare acc;
           nest (outer @ [ (packet, packets) ]) apply_packet;
           when_
             (bin Ops.Cmpne (read_word seen) zero)
             (Set { tn; idcs; llsc = Get_local acc; debug });
         ])
  in
  ([ build; apply ], traced_store)

(* gh-ocannl-2443: the scatter's selector work is independent of the channel. A word of matches
   computed once per row and packet lets the row's channel workers skip empty packets, while a
   static row gives the usual affine proof of ownership. Packet order and bit order are the original
   position order for each cell. *)
let packetize_scatter (opt : Low_level.optimized) : Low_level.optimized =
  let plc = opt.Low_level.optimize_ctx.placements in
  let min_parallel = Utils.registered_int ~arg_name:"gpu_schedule_min_parallel" in
  let lines_rev, traced_store, matched =
    List.fold (Low_level.flat_lines [ opt.Low_level.llc ])
      ~init:([], opt.Low_level.traced_store, false) ~f:(fun (acc, traced_store, matched) stmt ->
        match scatter_packet_site ~plc ~min_parallel stmt with
        | None -> (stmt :: acc, traced_store, matched)
        | Some sp ->
            let nests, traced_store = scatter_packet_nests ~traced_store sp in
            (List.rev_append nests acc, traced_store, true))
  in
  if matched then { opt with llc = Low_level.unflat_lines (List.rev lines_rev); traced_store }
  else opt

let undo_promotions plc which =
  List.iter which ~f:(fun (tn, prior) -> Tn.Placements.unsafe_restore plc tn prior)

(* Preallocated, idempotent rollback helper for {!with_fission_state}: removes each restored entry
   only after [unsafe_restore] returns so an asynchronous interrupt mid-restore re-runs safely
   through {!Utils.finish_cleanup} without allocating a closure. *)
let rec drain_promotions plc promoted =
  match !promoted with
  | [] -> ()
  | (tn, prior) :: rest ->
      Tn.Placements.unsafe_restore plc tn prior;
      promoted := rest;
      drain_promotions plc promoted

(* Shared fission setup and failure cleanup: optional scatter packetization, statement-crossing
   local promotion inside the protected region, and restoration of every promotion registered so far
   on any [Error] refusal or raise (including asynchronous interrupts). *)
let with_fission_state ~scatter_packets ~promote_locals (opt : Low_level.optimized) f =
  let opt = if scatter_packets then packetize_scatter opt else opt in
  let plc = opt.Low_level.optimize_ctx.placements in
  let stmts = Low_level.flat_lines [ opt.Low_level.llc ] in
  (* Every promotion is registered before mutation inside the protected region so a refused
     segmentation, a failing schedule, an [Error] callback/transform refusal, or an async interrupt
     restores the caller's placements. [rollback] is preallocated and idempotent and runs through
     {!Utils.finish_cleanup} without allocating before the first restore so a [Sys.Break] during
     cleanup cannot leave partial promotions behind. *)
  let promoted = ref [] in
  let rollback () = drain_promotions plc promoted in
  match
    if promote_locals then promote_statement_crossing_locals ~promoted plc stmts;
    f ~opt ~plc ~stmts ~promoted
  with
  | Ok _ as ok -> ok
  | Error _ as err ->
      Utils.finish_cleanup rollback;
      err
  | exception exn ->
      Utils.finish_cleanup rollback;
      let backtrace = Stdlib.Printexc.get_raw_backtrace () in
      Stdlib.Printexc.raise_with_backtrace exn backtrace

let schedule_by_kind ~preset ~zero_sched (seg : ('u, 's) segment option) pre =
  match seg with
  | None | Some { g_kind = `Normal; _ } -> preset pre
  | Some { g_kind = `Solo; _ } -> Ok []
  | Some ({ g_kind = `Zeros; _ } as seg) ->
      Ok
        (zero_sched
           (List.filter_map seg.g_units ~f:(fun u -> Option.bind u.f_sum ~f:(fun s -> s.s_top_zero))))

(* Single-kernel compilation, as before fission: no boundary needs the promotions, and placement
   changes must not leak out of an unfissioned routine. [seg_units] are the single segment's units:
   a zero the fold put at its head (a lone projection folding into one kernel) stays expanded,
   exactly as {!segments_of_plan} rebuilds a replayed [`Normal] segment's head. *)
let fallback_single ~plc ~promoted ~schedule_of ~static_indices ~units ~units_arr
    (opt : Low_level.optimized) seg_units =
  let open Result_syntax in
  drain_promotions plc promoted;
  let opt =
    if List.for_all seg_units ~f:(fun u -> phys_equal u units_arr.(u.f_index)) then opt
    else
      { opt with llc = Low_level.unflat_lines (List.concat_map seg_units ~f:(fun u -> u.f_stmts)) }
  in
  let* sched = schedule_of 0 None opt in
  (* gh-ocannl-1480: the single segment's record says whether its head zero was folded. A head zero
     left whole although provably foldable is [`Unfolded]; [`Normal] would replay it expanded
     ({!segments_of_plan}), as code the recording compile never ran. *)
  let kind =
    match seg_units with
    | u :: _ when is_zero_unit u && Option.is_some u.f_fold -> `Unfolded
    | _ -> `Normal
  in
  (* Classified like every segment's application below: the single kernel's schedule can be a
     caller's sketch -- the autotuner's per-segment substitution reaches here when a folded zero
     collapses the routine to one segment (gh-ocannl-1175) -- and a transform precondition it
     violates is a declined candidate, never an uncaught [Invalid_argument]. *)
  let+ post = apply_classified ~static_indices sched opt in
  ([ (kind, List.length units) ], [ (`Normal, opt, sched, post) ])

let promote_and_schedule ~plc ~promoted ~schedule_of opt segs_with_replicas =
  promote_crossing ~promoted plc segs_with_replicas;
  result_list_mapi segs_with_replicas ~f:(fun i (seg, replicas) ->
      Result.map
        (schedule_of i (Some seg) (segment_optimized opt (seg_llc replicas seg)))
        ~f:(fun sched -> (seg, replicas, sched)))

(* Coalesce adjacent unannotated segments: consecutive serial kernels gain nothing from a launch
   boundary. Merged segments are rebuilt from original units and their replicas recomputed for the
   new boundary (the def..start gap only shrinks under merging, so feasibility is preserved). *)
let coalesce_unscheduled units_arr scheduled =
  List.fold scheduled ~init:[] ~f:(fun acc (seg, replicas, sched) ->
      match acc with
      | (pseg, _, []) :: rest when List.is_empty sched ->
          let merged = merge_segs ~kind:`Solo pseg seg in
          let replicas =
            match
              plan_replicas units_arr ~seg_start:(List.hd_exn merged.g_units).f_index
                (seg_external_ids merged)
            with
            | Some defs -> defs
            | None -> assert false (* Merging only shrinks the validity range. *)
          in
          (merged, replicas, []) :: rest
      | _ -> (seg, replicas, sched) :: acc)
  |> List.rev

let finalize_segments ~plc ~promoted ~static_indices opt scheduled =
  (* Restore promotions without a surviving crossing (pre-promoted locals staying inside one
     segment, or crossings absorbed by coalescing). Sound in this direction — the segments'
     schedules were computed under the stricter materialized view (see [promote_crossing]). *)
  let final_swr = List.map scheduled ~f:(fun (seg, replicas, _) -> (seg, replicas)) in
  let surviving, unneeded =
    List.partition_tf !promoted ~f:(fun (tn, _) -> crosses_segments final_swr tn)
  in
  undo_promotions plc unneeded;
  promoted := surviving;
  let open Result_syntax in
  let+ tuples =
    result_list_map scheduled ~f:(fun (seg, replicas, sched) ->
        let pre = segment_optimized opt (seg_llc replicas seg) in
        let+ post = apply_classified ~static_indices sched pre in
        (seg.g_kind, pre, sched, post))
  in
  ( List.map scheduled ~f:(fun (seg, _, _) ->
        ((seg.g_kind :> segment_kind), List.length seg.g_units)),
    tuples )

type ('u, 's) resolved_segments =
  | Single_segment of 'u funit list
  | Multi_segment of (('u, 's) segment * 'u funit list) list

let resolve_derived_segments ?max_chain ~arity_cuts ~fold_zeros ?keep_mapping ~zero_sched opt units
    units_arr =
  let open Result_syntax in
  (* The [arity_cuts] mode has its own, stricter merge rule for the sketches' full-arity
     geometry. *)
  let mapping = if arity_cuts then None else keep_mapping in
  let* segs = group_units ?max_chain ~arity_cuts ~fold_zeros ?mapping ~zero_sched opt units in
  let single segs = Ok (Single_segment (List.concat_map segs ~f:(fun g -> g.g_units))) in
  if List.length segs <= 1 then single segs
  else
    match resolve_scope_crossings units_arr segs with
    | exception Unfissionable -> single segs
    | segs', _ when List.length segs' <= 1 -> single segs'
    | segs', replicas -> Ok (Multi_segment (List.zip_exn segs' replicas))

let resolve_replayed_segments units units_arr plan =
  let open Result_syntax in
  (* A recorded plan is applied as it is, or refused: nothing about it is re-derived, so a plan that
     no longer fits the routine must fail loudly rather than degrade to another segmentation. *)
  let* () =
    if List.sum (module Int) plan ~f:snd <> List.length units then
      misfit_segmentation "does not cover the routine's statements"
    else Ok ()
  in
  let* segs = segments_of_plan units plan in
  if List.length plan <= 1 then Ok (Single_segment (List.concat_map segs ~f:(fun g -> g.g_units)))
  else
    let+ segs_with_replicas =
      result_list_map segs ~f:(fun seg ->
          match
            plan_replicas units_arr ~seg_start:(List.hd_exn seg.g_units).f_index
              (seg_external_ids seg)
          with
          | Some defs -> Ok (seg, defs)
          | None | (exception Unfissionable) ->
              misfit_segmentation "cuts a scope-local definition from its use")
    in
    Multi_segment segs_with_replicas

let analyze_derived_unit ?max_chain (opt : Low_level.optimized) f_sum stmt : derived_unit_analysis =
  match f_sum with
  | None -> { fa_kind = `Solo; fa_chains = [] }
  | Some { s_top_zero = Some _; _ } -> { fa_kind = `Zeros; fa_chains = [] }
  | Some _ -> (
      (* Isolate statements the annotator could never share a parallel kernel with: it raises [Bail]
         on them even in isolation (bare materialized writes, materialized writes inside
         [Local_scope] bodies, dynamic accesses or non-injective/uncovered writes). In its own
         segment such a statement runs as a serial 1×1 launch and its neighbors keep their
         parallelism. Read-only statements never bail; their chains are empty. *)
      match analyze_parallel_chains ?max_chain { opt with llc = stmt } with
      | fa_chains -> { fa_kind = `Normal; fa_chains }
      | exception Bail -> { fa_kind = `Solo; fa_chains = [] })

let fission_segmented ?(scatter_packets = false) ?(promote_locals = false) ?(arity_cuts = false)
    ?(fold_zeros = false) ?keep_mapping
    ~(preset : Low_level.optimized -> (schedule, refusal) Result.t)
    ~(zero_sched : Tn.t list -> schedule) ~static_indices (opt : Low_level.optimized) :
    (segmentation * fission_segment list, refusal) Result.t =
  with_fission_state ~scatter_packets ~promote_locals opt (fun ~opt ~plc ~stmts ~promoted ->
      let open Result_syntax in
      (* The [arity_cuts] mode analyzes chains uncapped: the no-loss guard (and the uniform-shape
         rule) must see each nest's full arity, not the default presets' Grid+Workgroup prefix —
         under the cap, a merge that trims a rank-3 site's minor axis reads as lossless
         (gh-ocannl-574). *)
      let max_chain = if arity_cuts then Some Int.max_value else None in
      let units =
        collect_units
          ~analyze:(analyze_derived_unit ?max_chain opt)
          ~fold:(reduction_zero_fold ~zero_sched opt)
          plc stmts
      in
      let units_arr = Array.of_list units in
      let schedule_of _ seg pre = schedule_by_kind ~preset ~zero_sched seg pre in
      let* resolved =
        resolve_derived_segments ?max_chain ~arity_cuts ~fold_zeros ?keep_mapping ~zero_sched opt
          units units_arr
      in
      match resolved with
      | Single_segment seg_units ->
          fallback_single ~plc ~promoted ~schedule_of ~static_indices ~units ~units_arr opt
            seg_units
      | Multi_segment segs_with_replicas ->
          let* scheduled =
            promote_and_schedule ~plc ~promoted ~schedule_of opt segs_with_replicas
          in
          let coalesced = coalesce_unscheduled units_arr scheduled in
          if List.length coalesced <= 1 then
            (* Everything merged back: single kernel, exactly as before fission — including
               placements, so undo every promotion (an all-serial small routine must not leak
               observable placement changes; zero2hero's virtual-neuron printouts pinned this). *)
            fallback_single ~plc ~promoted ~schedule_of ~static_indices ~units ~units_arr opt
              (List.concat_map coalesced ~f:(fun (seg, _, _) -> seg.g_units))
          else finalize_segments ~plc ~promoted ~static_indices opt coalesced)

let fission_replay ?(scatter_packets = false) ?(promote_locals = false) ~(plan : segmentation)
    ~(schedule : int -> Low_level.optimized -> (schedule option, refusal) Result.t)
    ~(preset : Low_level.optimized -> (schedule, refusal) Result.t)
    ~(zero_sched : Tn.t list -> schedule) ~static_indices (opt : Low_level.optimized) :
    (segmentation * fission_segment list, refusal) Result.t =
  with_fission_state ~scatter_packets ~promote_locals opt (fun ~opt ~plc ~stmts ~promoted ->
      let open Result_syntax in
      (* Replay reads only statement summaries, zero runs, and proven fold expansions; passing
         [unit] skips [analyze_parallel_chains] and makes the type system reject any replay read of
         the derived chain analysis. *)
      let units =
        collect_units ~analyze:(fun _ _ -> ()) ~fold:(reduction_zero_fold opt) plc stmts
      in
      let units_arr = Array.of_list units in
      (* The schedule of the [i]th segment: the replay's own, by position (segments sharing a
         structural digest can differ in placements, hence in kind and schedule), falling back to
         the caller's per-kind ones where the replay leaves the segment to them ([Ok None],
         gh-ocannl-1243). *)
      let schedule_of i seg pre =
        let* chosen = schedule i pre in
        match chosen with Some s -> Ok s | None -> schedule_by_kind ~preset ~zero_sched seg pre
      in
      let* resolved = resolve_replayed_segments units units_arr plan in
      match resolved with
      | Single_segment seg_units ->
          fallback_single ~plc ~promoted ~schedule_of ~static_indices ~units ~units_arr opt
            seg_units
      | Multi_segment segs_with_replicas ->
          (* A recorded plan was coalesced when it was derived, so replay applies its segments as
             recorded without coalescing. *)
          let* scheduled =
            promote_and_schedule ~plc ~promoted ~schedule_of opt segs_with_replicas
          in
          finalize_segments ~plc ~promoted ~static_indices opt scheduled)

let fission_scheduled ?promote_locals ?arity_cuts ?fold_zeros ?keep_mapping ~preset ~zero_sched
    ~static_indices opt =
  snd
    (or_raise_transform
       (fission_segmented ?promote_locals ?arity_cuts ?fold_zeros ?keep_mapping
          ~preset:(fun o -> Ok (preset o))
          ~zero_sched ~static_indices opt))

let fission_default_classified ~scatter_packets ?promote_locals ?keep_mapping ~preset ~zero_sched
    ~static_indices (opt : Low_level.optimized) : (Low_level.optimized list, refusal) Result.t =
  Result.map
    (fission_segmented ~scatter_packets ?promote_locals ?keep_mapping
       ~preset:(fun o -> Ok (preset o))
       ~zero_sched ~static_indices opt)
    ~f:(fun (_, tuples) -> List.map tuples ~f:(fun (_kind, _pre, _sched, post) -> post))

(** {2 Wiring: the implicit transform for GPU and CPU backends} *)

let automatic_gpu_schedule = lazy (Utils.registered_flag ~arg_name:"automatic_gpu_schedule")
let automatic_cpu_schedule = lazy (Utils.registered_flag ~arg_name:"automatic_cpu_schedule")

(* A tile lookup is common to both seeders. Matmul's additional logging veto does not apply to the
   convolution family. Include every operand pair to cover sites exposed by segmentation and narrow
   rounded reads into an f32 accumulator. *)
let seedable_shared_target ~limits lowered =
  let operands = lazy (Low_level.operand_read_precisions lowered) in
  let by_precision = Hashtbl.Poly.create () in
  fun tn ->
    let d_prec = Lazy.force tn.Tn.storage_prec in
    Hashtbl.find_or_add by_precision d_prec ~default:(fun () ->
        Option.exists limits.Backend_intf.mma ~f:(fun mma ->
            let ps = Lazy.force operands in
            List.exists ps ~f:(fun a_prec ->
                List.exists ps ~f:(fun b_prec ->
                    Option.is_some
                      (Backend_intf.mma_tile_for_precisions mma ~a_prec ~b_prec ~d_prec)))))

(* gh-ocannl-1554: whether some schedule can keep the existing node [tn] off the device -- the
   premise the device-memory floor ([Backends.link_floor]) leaves such a node out on. The only
   schedule op that turns an existing node's placement [Local] is the shared epilogue placement of
   [apply_fuse_epilogue] (every other [Local] update in this module is of a node the op minted), and
   it does so for a fusion target -- written by the reduction, read by the fused tail -- that is not
   [settled_on_device]. Shared placement exists only where the backend states
   [workgroup_shared_placement] (hardware shared memory; CPU backends keep it [false]), and the
   target is then charged its whole size by [workgroup_memory_bytes], which
   [check_hardware_limits_classified] holds to [max_workgroup_memory_bytes] for every kernel a
   compile emits: a larger node cannot leave the device in any kernel the hardware gate admits. An
   unknown limit bounds nothing. *)
let may_keep_off_device ?(shared_target = fun _ -> true) ~(facts : Backend_intf.backend_facts)
    ~(limits : Backend_intf.hardware_limits) plc tn (node : Low_level.traced_array) =
  facts.Backend_intf.workgroup_shared_placement
  && (not (settled_on_device plc tn))
  && node.Low_level.has_assignment && node.Low_level.read_by_other
  && Option.for_all limits.Backend_intf.max_workgroup_memory_bytes ~f:(fun limit ->
      (* The peek is the forced size's value without forcing it; see [thread_private_bytes]. *)
      Tn.size_in_bytes_peek tn <= limit)
  && shared_target tn

(* gh-ocannl-1331: the default pipeline's [Search_shaping] keys that only one kind of backend reads
   -- the GPU presets, lane geometry and fission mapping, and the CPU preset's threshold -- each
   through the predicate its read sites are gated on ([Backend_intf.binds_hardware_grid] /
   [renders_on_host_pool], or the [is_gpu] / [is_cpu] the tuner derives from them). Any other key is
   read wherever a search runs: an omission over-keys, which costs a warm cache its records but
   never replays one across regimes. *)
let search_shaping_key_read ~facts key =
  match key with
  | "automatic_gpu_schedule" | "gpu_fission_keep_mapping" | "gpu_schedule_block_size"
  | "gpu_schedule_min_parallel" | "gpu_schedule_workgroup_fill" | "gpu_lane_preamble_reduction"
  | "gpu_lane_all_reduce_simdgroups" | "gpu_serial_lanes" ->
      Backend_intf.binds_hardware_grid facts
  | "automatic_cpu_schedule" | "cpu_schedule_min_work" | "cpu_schedule_channel_vectors" ->
      Backend_intf.renders_on_host_pool facts
  | _ -> true

let schedule_fission = lazy (Utils.registered_flag ~arg_name:"schedule_fission")

(* Per-compile launch-geometry trace on stderr; consumed by backend [compile]. *)
let log_launches = lazy (Utils.get_global_flag ~default:false ~arg_name:"schedule_log_launches")

let automatic_schedule_active ~facts =
  (not (Utils.debug_log_from_routines ()))
  && ((Backend_intf.binds_hardware_grid facts && Lazy.force automatic_gpu_schedule)
     || (Backend_intf.renders_on_host_pool facts && Lazy.force automatic_cpu_schedule))

let default_pipeline_fissions () = Lazy.force schedule_fission

let scatter_packets_enabled ~(facts : Backend_intf.backend_facts) =
  facts.seeds_untuned_default && automatic_schedule_active ~facts && default_pipeline_fissions ()

let default_schedule_fingerprint ~facts =
  if not (automatic_schedule_active ~facts) then "inactive"
  else
    let fission = Lazy.force schedule_fission in
    if Backend_intf.binds_hardware_grid facts then
      let bs = Utils.registered_int ~arg_name:"gpu_schedule_block_size" in
      let mp = Utils.registered_int ~arg_name:"gpu_schedule_min_parallel" in
      let fill = gpu_schedule_workgroup_fill () in
      (* [lane-plans-v1] (gh-ocannl-1133): the default maps every loop of a proved chain, so a
         [default_ms] timed under the two-loop presets describes another algorithm. [keep_mapping]
         (gh-ocannl-1126): the segmentation itself depends on those mappings. *)
      let keep = Lazy.force gpu_fission_keep_mapping in
      (* [lane-reductions-v1] (gh-ocannl-1124): lanes over a preamble reduction, per [preamble];
         [auto] resolves per device from the limits, which the cache key hashes whole. *)
      let preamble =
        lane_mode_keyword lane_preamble_reduction_name (gpu_lane_preamble_reduction ())
      in
      (* [lane-economics-v1] (gh-ocannl-1167): whether the lane geometry is taken and whether
         fission cuts for it, per [lanes]; [auto] resolves per device from the limits, as [preamble]
         does. *)
      let lanes = lane_mode_keyword serial_lanes_name (gpu_serial_lanes ()) in
      (* [lane-all-reduce-v1] (gh-ocannl-1168): how many simdgroups a cooperative reduction may
         span, per [all_reduce]; [auto] resolves per device from the limits, as [preamble] does. *)
      let all_reduce = lane_mode_keyword Int.to_string (gpu_lane_all_reduce_simdgroups ()) in
      let scatter = if scatter_packets_enabled ~facts then "+scatter-packets-v1" else "" in
      (* [zero-topology-v1] (gh-ocannl-1169): under [keep_mapping], zero segments cut where a node
         would lose its lane plan, over shape-sorted zero runs. *)
      (* [lane-trade-v1] (gh-ocannl-1239): under [admitted], a merge bringing a nest with no lane
         path into a kernel is judged on the lanes too. *)
      [%string
        "gpu:policy=small-leading-v1+lanes-v1+fold-mma-v1+lane-plans-v1+lane-reductions-v1+lane-economics-v1+lane-all-reduce-v1+zero-topology-v1+lane-trade-v1%{scatter}:fission=%{fission#Bool}:keep_mapping=%{keep#Bool}:block_size=%{bs#Int}:min_parallel=%{mp#Int}:workgroup_fill=%{fill#Int}:preamble=%{preamble}:serial_lanes=%{lanes}:all_reduce_simdgroups=%{all_reduce}"]
    else
      let mw = Utils.registered_int ~arg_name:"cpu_schedule_min_work" in
      (* [channel-vectors-v1] (gh-ocannl-1630): direct conv nests take per-channel vector
         accumulators ({!cpu_preset}). *)
      let cv = Utils.registered_flag ~arg_name:"cpu_schedule_channel_vectors" in
      (* [scratch-chains-v1] (gh-ocannl-1343): scratch-writing nests take chains, and a scratch
         node's whole-node zero joins the segment of its accumulation. [fork-join-v1]
         (gh-ocannl-1458): per-nest one-loop proofs with no cross-nest alignment, gated per dispatch
         by [Cost_model.fork_join_updates] against [cpu_schedule_min_work]. *)
      [%string
        "cpu:policy=scratch-chains-v1+fork-join-v1+channel-vectors-v1:fission=%{fission#Bool}:min_work=%{mw#Int}:channel_vectors=%{cv#Bool}"]

(* The whole-routine default schedule: {!maybe_default_schedules_classified} without fission. *)
let maybe_default_schedule_classified ~facts ?(limits = Backend_intf.no_hardware_limits)
    ~static_indices (opt : Low_level.optimized) : (Low_level.optimized, refusal) Result.t =
  (* [automatic_schedule_active] keeps logged runs serial: runtime kernel logging is
     line-interleaved under parallel execution, and serial logs stay deterministic and readable. *)
  if not (automatic_schedule_active ~facts) then Ok opt
  else if Backend_intf.binds_hardware_grid facts then
    apply_classified ~static_indices (default_gpu ~limits opt) opt
  else apply_classified ~static_indices (cpu_preset opt) opt

let maybe_default_schedules_classified ~facts ?(limits = Backend_intf.no_hardware_limits)
    ~static_indices (opt : Low_level.optimized) : (Low_level.optimized list, refusal) Result.t =
  if not (automatic_schedule_active ~facts) then Ok [ opt ]
  else
    let gpu = Backend_intf.binds_hardware_grid facts in
    if not (Lazy.force schedule_fission) then
      Result.map (maybe_default_schedule_classified ~facts ~limits ~static_indices opt) ~f:(fun o ->
          [ o ])
    else
      let preset o = if gpu then default_gpu ~limits o else cpu_preset o in
      (* CPU zero segments stay whole-node: a serial kernel renders them as [memset], which is hard
         to beat below many-megabyte sizes; parallel zero expansion on CPU is a follow-up. *)
      let zero_sched tns = if gpu then zero_expansion ~limits tns else [] in
      (* Statement-crossing [Local]s are promoted on GPU only: a serial (or per-thread redundant)
         producer nest costs little next to CPU cores but is catastrophic next to GPU threads, and
         keeping CPU placements unchanged keeps small-routine codegen stable. *)
      fission_default_classified ~scatter_packets:(scatter_packets_enabled ~facts)
        ~promote_locals:gpu
        ?keep_mapping:(fission_keep_mapping ~is_gpu:gpu ~limits)
        ~preset ~zero_sched ~static_indices opt

let maybe_default_schedules ~facts ?limits ~static_indices opt =
  or_raise_transform (maybe_default_schedules_classified ~facts ?limits ~static_indices opt)

(* The emission scopes of [opt]'s [Tile_mma] statements, as [(d, a, b)] operand triples: one per
   statement, wherever it sits — duplicated by a materializing [Unroll] or [Partition], each copy is
   its own lexical scope (the kernel-scope scratch they share is the backend's per-kernel term over
   the whole list, gh-ocannl-1255). A recognized simdgroup-fragment scope is no exception:
   [C_syntax]'s fragment rendering accepts a reduction holding exactly ONE [Tile_mma] into the
   fragment, so its scope and that statement are one-to-one (and the fragment carries its target's
   storage precision, the [d] precision the hook is asked about). Fallbacks are not entered: they
   render instead of, not beside, the intrinsic. *)
let mma_emission_scopes (opt : Low_level.optimized) : (Tn.t * Tn.t * Tn.t) list =
  let open Low_level in
  let rec go acc = function
    | Tile_mma { d = d, _; a = a, _; b = b, _; _ } -> (d, a, b) :: acc
    | llc -> fold_stmt_children ~stmt:go ~scalar:(fun acc _ -> acc) ~init:acc llc
  in
  List.rev (go [] opt.llc)

(* Smallest multiple of [align] at least [bytes] in [[0, Int.max_value]], or [None] if [bytes < 0]
   or rounding up would overflow [int]. Computed via remainder rather than [(bytes + align - 1)] so
   an already-aligned value near [Int.max_value] never overflows spuriously. *)
let checked_align_up ~align bytes =
  Option.bind (Indexing.Checked.Int.in_range ~lo:0 bytes) ~f:(fun bytes ->
      if align <= 1 then Some bytes
      else
        let rem = bytes % align in
        if rem = 0 then Some bytes else Indexing.Checked.Int.add ~lo:0 bytes (align - rem))

(* Byte size of a staged tile multiplied by its software-pipeline depth (1 when unpipelined),
   leaving overflow handling to the caller. Per-node byte overflow still refuses through
   {!Tnode.size_in_bytes_peek}. *)
let checked_pipelined_tile_bytes ~pipelined (tn : Tn.t) : (int, int * int) Result.t =
  let single_bytes = Tn.size_in_bytes_peek tn in
  let copies =
    match Map.find pipelined tn with Some { Low_level.pt_depth; _ } -> pt_depth | None -> 1
  in
  match Indexing.Checked.Int.mul ~lo:0 copies single_bytes with
  | Some bytes -> Ok bytes
  | None -> Error (copies, single_bytes)

let checked_align_up_bytes ~what ~align bytes =
  match checked_align_up ~align bytes with
  | Some aligned -> aligned
  | None ->
      raise
      @@ Utils.User_error
           [%string
             "%{what}: byte size %{bytes#Int} aligned to %{align#Int} overflows int or is negative"]

let checked_add_bytes ~what a b =
  match Indexing.Checked.Int.add ~lo:0 a b with
  | Some sum -> sum
  | None ->
      raise
      @@ Utils.User_error
           [%string "%{what}: byte sum (%{a#Int} + %{b#Int}) overflows int or is negative"]

(* gh-ocannl-1330: one workgroup-shared array's charge, its declared bytes rounded up to the
   backend's allocation granule — Metal allocates each [threadgroup] array in 4-byte units, so exact
   sizes summed under-count odd-length [half] tiles. An empty allocation declares nothing. *)
let workgroup_allocation_bytes ~(capabilities : Backend_intf.codegen_capabilities) ~what bytes =
  let align = max 1 capabilities.Backend_intf.workgroup_allocation_alignment in
  checked_align_up_bytes ~what ~align bytes

(* The gate and the seeding predictions lay out the same allocations, including the backend's
   tile-MMA scratch once per kernel (gh-ocannl-1255, gh-ocannl-2372). Each array may carry a node
   label so refusals inside {!workgroup_memory_bytes} name the offending node even when overflow
   happens during allocation rounding or start-alignment padding. *)
let kernel_workgroup_bytes_labeled ~(capabilities : Backend_intf.codegen_capabilities)
    ~workgroup_threads ~arrays ~mma_triples =
  let alloc_what = function
    | None -> "Schedule.workgroup_allocation_bytes"
    | Some node_name -> Printf.sprintf "Schedule.workgroup_memory_bytes: tensor node %s" node_name
  in
  let sum_what = function
    | None -> "Schedule.kernel_workgroup_bytes"
    | Some node_name -> Printf.sprintf "Schedule.workgroup_memory_bytes: tensor node %s" node_name
  in
  let alloc ~label bytes =
    workgroup_allocation_bytes ~capabilities ~what:(alloc_what label) bytes
  in
  let scratch =
    capabilities.Backend_intf.mma_kernel_workgroup_bytes ~workgroup_threads ~triples:mma_triples
  in
  let align = capabilities.Backend_intf.workgroup_start_alignment in
  if align <= 1 then
    List.fold arrays ~init:(alloc ~label:None scratch) ~f:(fun acc (label, bytes) ->
        checked_add_bytes ~what:(sum_what label) acc (alloc ~label bytes))
  else
    (* The compiler chooses the order of the arrays. Charging each array through the aligned start
       of its successor and removing the least possible final padding gives the largest footprint
       over those orders (gh-ocannl-2465). Zero bytes contribute no array. *)
    let padded, trailing =
      List.fold ((None, scratch) :: arrays)
        ~init:(0, align - 1)
        ~f:(fun (total, trailing) (label, bytes) ->
          let bytes = alloc ~label bytes in
          if bytes = 0 then (total, trailing)
          else
            let what = sum_what label in
            let padded = checked_align_up_bytes ~what ~align bytes in
            let total = checked_add_bytes ~what total padded in
            (total, Int.min trailing (padded - bytes)))
    in
    Int.max 0 (padded - trailing)

let kernel_workgroup_bytes ~(capabilities : Backend_intf.codegen_capabilities) ~workgroup_threads
    ~arrays ~mma_triples =
  kernel_workgroup_bytes_labeled ~capabilities ~workgroup_threads
    ~arrays:(List.map arrays ~f:(fun bytes -> (None, bytes)))
    ~mma_triples

let workgroup_memory_bytes ~(capabilities : Backend_intf.codegen_capabilities)
    (opt : Low_level.optimized) : int =
  let node_name tn = Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name tn) in
  let staged =
    Set.fold opt.workgroup_shared ~init:[] ~f:(fun acc tn ->
        (* A pipelined tile is allocated as [pt_depth] rotating copies (gh-ocannl-487): the IR-level
           dims stay single-copy, so the accounting multiplies here, matching the codegen
           declaration — one array of [pt_depth] copies. *)
        let name = node_name tn in
        let tile_bytes =
          match checked_pipelined_tile_bytes ~pipelined:opt.Low_level.pipelined tn with
          | Ok bytes -> bytes
          | Error (copies, single_bytes) ->
              raise
              @@ Utils.User_error
                   [%string
                     "Schedule.workgroup_memory_bytes: tensor node %{name}: pipelined \
                      workgroup-shared byte size (%{copies#Int} copies * %{single_bytes#Int} \
                      bytes) overflows int"]
        in
        (Some name, tile_bytes) :: acc)
    |> List.rev
  in
  let prec (tn : Tn.t) = Lazy.force tn.Tn.storage_prec in
  (* gh-ocannl-1168: the per-simdgroup partials of each lane all-reduce site that may stage them,
     one declaration per site (a duplicated copy is its own site). The local resides at its compute
     or its accumulator precision, whichever the renderer's census decides; counting the larger
     keeps the estimate an upper bound (at f32 the two coincide on every GPU backend). *)
  let partials =
    List.filter_map
      (Low_level.lane_all_reduce_sites ~reassociable:Online_softmax.reassociable_local opt.llc)
      ~f:(fun site ->
        if not site.Low_level.lar_cross_simdgroup then None
        else
          let bytes p =
            capabilities.Backend_intf.lane_all_reduce_workgroup_bytes ~extent:site.lar_extent
              ~prec:p
          in
          let tn = site.lar_local.Low_level.tn in
          let p = prec tn in
          Some
            ( Some (node_name tn),
              max (bytes (capabilities.compute_prec p)) (bytes (capabilities.accum_prec p)) ))
  in
  (* gh-ocannl-1452: the per-warp partials of each warp-shuffle reduction into a cell, one
     declaration per site, at the accumulator residency of the cell's storage precision — the
     precision [C_syntax.try_warp_reduce] stages them at. *)
  let warp_partials =
    List.map
      (Low_level.warp_reduce_cell_sites ~reassociable:Online_softmax.reassociable_local opt.llc)
      ~f:(fun site ->
        let tn = site.Low_level.wrc_cell in
        ( Some (node_name tn),
          capabilities.Backend_intf.warp_reduce_workgroup_bytes ~extent:site.Low_level.wrc_extent
            ~prec:(capabilities.accum_prec (prec tn)) ))
  in
  let workgroup_threads = Low_level.launch_block_threads (Low_level.launch_dims opt.llc) in
  kernel_workgroup_bytes_labeled ~capabilities ~workgroup_threads
    ~arrays:(staged @ partials @ warp_partials)
    ~mma_triples:(List.map (mma_emission_scopes opt) ~f:(fun (d, a, b) -> (prec d, prec a, prec b)))

(* gh-ocannl-1313: the per-work-item scratch the kernel declares — the function-scope arrays
   [C_syntax]'s [local_decls] emits, one per [Local]-settling node of the kernel's traced store,
   sized [num_elems] at its storage precision — less the workgroup-shared tiles, which it declares
   once per workgroup instead. Read with the pure placement peek and {!Tn.size_in_bytes_peek}, so
   asking settles no placement; the size comes from the node's dims and storage precision, which
   every backend's codegen of the kernel reads too: HIP is the only backend running this check, and
   it leaves the node as every other backend's compile does. An upper estimate of the arrays: on the
   CPU backends a pool-parallel [Grid] loop declares its privatized locals per chunk instead, and on
   Metal a rendered simdgroup fragment suppresses its array, both rendering decisions taken after
   this point. A device compiler may still drop an array it can prove dead; the GPT-2 step that
   motivated this declared 360452 bytes against hiprtc's measured frame of 360544. *)
let thread_private_bytes (opt : Low_level.optimized) : int =
  let plc = opt.optimize_ctx.placements in
  Map.fold opt.traced_store ~init:0 ~f:(fun ~key:tn ~data:_ acc ->
      if Tn.Placements.is_local_peek plc tn && not (Set.mem opt.workgroup_shared tn) then
        let tn_bytes = Tn.size_in_bytes_peek tn in
        match Indexing.Checked.Int.add ~lo:0 acc tn_bytes with
        | Some total -> total
        | None ->
            let node_name = Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name tn) in
            raise
            @@ Utils.User_error
                 [%string
                   "Schedule.thread_private_bytes: total per-work-item scratch byte size overflows \
                    int when adding tensor node %{node_name} (%{acc#Int} + %{tn_bytes#Int})"]
      else acc)

(* gh-ocannl-1330: the test seam over the capabilities the gate judges by, one value per domain like
   [Autotune.Seam] (which this module cannot reuse: [Autotune] depends on it). The default is the
   identity and no configuration selects anything else. *)
let gate_capabilities_seam :
    (Backend_intf.codegen_capabilities -> Backend_intf.codegen_capabilities) Stdlib.Domain.DLS.key =
  Stdlib.Domain.DLS.new_key (fun () -> Fn.id)

let with_gate_capabilities adjust ~f =
  let prior = Stdlib.Domain.DLS.get gate_capabilities_seam in
  Stdlib.Domain.DLS.set gate_capabilities_seam adjust;
  Exn.protect ~f ~finally:(fun () -> Stdlib.Domain.DLS.set gate_capabilities_seam prior)

let check_hardware_limits_classified ~name ~(limits : Backend_intf.hardware_limits) ~capabilities
    (opt : Low_level.optimized) : unit =
  let capabilities = (Stdlib.Domain.DLS.get gate_capabilities_seam) capabilities in
  let exceeded resource ~requested ~limit detail =
    raise
      (Schedule_outcome.Cause_at
         ( Schedule_outcome.Hardware_limits,
           Schedule_outcome.Resource_exceeded { resource; requested; limit = Some limit; detail } ))
  in
  Option.iter limits.max_threads_per_workgroup ~f:(fun max_threads ->
      let block_product = Low_level.launch_block_threads (Low_level.launch_dims opt.llc) in
      if block_product > max_threads then
        let detail =
          [%string
            "Schedule: kernel %{name} requests a workgroup of %{block_product#Int} threads, \
             exceeding the device limit of %{max_threads#Int} threads per workgroup"]
        in
        exceeded Schedule_outcome.Workgroup_threads ~requested:block_product ~limit:max_threads
          detail);
  Option.iter limits.max_workgroup_memory_bytes ~f:(fun max_bytes ->
      let shared_bytes = workgroup_memory_bytes ~capabilities opt in
      if shared_bytes > max_bytes then
        let detail =
          [%string
            "Schedule: kernel %{name} stages %{shared_bytes#Int} bytes of workgroup-shared tiles, \
             tile-MMA scope scratch, lane all-reduce and warp-reduce partials, exceeding the \
             device limit of %{max_bytes#Int} bytes"]
        in
        exceeded Schedule_outcome.Workgroup_memory ~requested:shared_bytes ~limit:max_bytes detail);
  (* gh-ocannl-1313: past this the device compiler refuses the kernel, untyped and only after
     compiling all of it — 52 s for hiprtc on a GPT-2 training step's serial base form. *)
  Option.iter limits.max_thread_private_bytes ~f:(fun max_bytes ->
      let private_bytes = thread_private_bytes opt in
      if private_bytes > max_bytes then
        let detail =
          [%string
            "Schedule: kernel %{name} declares %{private_bytes#Int} bytes of per-work-item scratch \
             (its Local arrays), exceeding the %{max_bytes#Int} bytes the device compiler's frame \
             limit leaves for them"]
        in
        exceeded Schedule_outcome.Thread_scratch ~requested:private_bytes ~limit:max_bytes detail);
  (* {3 The launch geometry}

     Delegated to {!launch_geometry_excess} — the one static reading of the device's per-dimension
     caps, which autotune's seeding pre-filter consults on its predicted geometry (gh-ocannl-709) so
     the two cannot disagree about what a device permits. What is local to the gate is only where
     the geometry comes from: the lowered code.

     [validate_parallel] deliberately accepts any launch geometry (it is backend-independent), so
     this is where an over-cap launch is refused before it reaches the driver — covering hand-built
     schedules and future annotators, not only the autotune seeds (which pre-filter against the same
     predicate, and whose block extents the annotators clamp against the same
     [max_workgroup_dims]). *)
  Option.iter
    (launch_geometry_excess ~limits (launch_geometry_of_dims (Low_level.launch_dims opt.llc)))
    ~f:(fun { lx_resource; lx_requested; lx_limit; lx_phrase } ->
      exceeded lx_resource ~requested:lx_requested ~limit:lx_limit
        [%string "Schedule: kernel %{name} %{lx_phrase}"])

let check_hardware_limits ~name ~limits ~capabilities opt =
  match check_hardware_limits_classified ~name ~limits ~capabilities opt with
  | () -> ()
  | exception Schedule_outcome.Cause_at (_, cause) -> Schedule_outcome.raise_cause cause

(* --- Finished-kernel legality and shared binding/warp-reduce decisions (gh-ocannl-1463) --- *)

type resolved_bindings = {
  rb_hardware_axes : Low_level.hardware_axis_info list;
  rb_active_slots : Low_level.thread_slot list;
  rb_thread_axes : (Indexing.symbol * Low_level.thread_slot) list;
  rb_deferred_lanes : Indexing.symbol list;
}

let axis_is_bound ~(facts : Backend_intf.legality_facts) (a : Low_level.hardware_axis_info) : bool =
  match a.Low_level.ha_kind with
  | `Grid -> facts.binds_grid
  | `Workgroup -> facts.binds_workgroup && a.Low_level.ha_slot >= 0 && a.Low_level.ha_slot <= 2

let resolve_bindings ~(facts : Backend_intf.legality_facts)
    ?(parallel_grid = Set.empty (module Indexing.Symbol)) (llc : Low_level.t) : resolved_bindings =
  let rb_hardware_axes = Low_level.hardware_axes llc in
  let rb_active_slots =
    List.filter_map rb_hardware_axes ~f:(fun a ->
        if axis_is_bound ~facts a && a.ha_extent > 1 then Some (a.ha_kind, a.ha_slot) else None)
    |> List.dedup_and_sort ~compare:Poly.compare
  in
  let rb_thread_axes =
    List.filter_map rb_hardware_axes ~f:(fun a ->
        if axis_is_bound ~facts a || (Poly.equal a.ha_kind `Grid && Set.mem parallel_grid a.ha_index)
        then Some (a.ha_index, (a.ha_kind, a.ha_slot))
        else None)
  in
  let rb_deferred_lanes =
    List.filter_map rb_hardware_axes ~f:(fun a ->
        if Low_level.equal_axis_type a.ha_axis Low_level.Workgroup_reduce && facts.warp_size > 0
        then Some a.ha_index
        else None)
  in
  { rb_hardware_axes; rb_active_slots; rb_thread_axes; rb_deferred_lanes }

type warp_reduce_violation =
  | Warp_reduce_nested_accumulation of { index : Indexing.symbol }
  | Warp_reduce_narrow_residency of {
      index : Indexing.symbol;
      store_prec : Ops.prec;
      residency : Ops.prec;
    }
  | Warp_reduce_debug_logging of { index : Indexing.symbol }
  | Warp_reduce_dead_level of { index : Indexing.symbol }
  | Warp_reduce_rng_widened of {
      index : Indexing.symbol;
      store_prec : Ops.prec;
      residency : Ops.prec;
    }
  | Warp_reduce_extent_not_warp_multiple of { index : Indexing.symbol; extent : int; warp : int }
  | Warp_reduce_nonzero_slot of { index : Indexing.symbol; slot : int }
  | Warp_reduce_partial_workgroup_x of { index : Indexing.symbol; extent : int; workgroup_x : int }
  | Warp_reduce_no_workgroup_binding of { index : Indexing.symbol }
  | Warp_reduce_warps_not_pow2 of { index : Indexing.symbol; num_warps : int }
  | Warp_reduce_too_many_warps of { index : Indexing.symbol; num_warps : int; warp : int }
  | Warp_reduce_no_workgroup_staging of { index : Indexing.symbol }
  | Warp_reduce_extra_workgroup_axes of { index : Indexing.symbol }
  | Warp_reduce_non_uniform_control of { index : Indexing.symbol; multi_warp : bool }
[@@deriving sexp_of]

let warp_reduce_violation_message ?(site = "Schedule.Validated") (v : warp_reduce_violation) :
    string =
  let detail index msg =
    site ^ ": Workgroup_reduce loop " ^ Indexing.symbol_ident index
    ^ " is a recognized accumulation, but the warp-shuffle rendering requires " ^ msg
    ^ " (a plain hardware binding would race the accumulator update)"
  in
  match v with
  | Warp_reduce_nested_accumulation { index } ->
      detail index
        "a single accumulation statement as its body: the accumulation found under this level (a \
         nest of inner levels, or a schedule-minted scope) is one the shuffle cannot render, and \
         it is unguarded, so every lane would update the same cell"
  | Warp_reduce_narrow_residency { index; store_prec; residency } ->
      detail index
        (Printf.sprintf
           "a single- or double-precision accumulator residency (accum_prec resolves %s storage to \
            %s)"
           (Ops.prec_string store_prec) (Ops.prec_string residency))
  | Warp_reduce_debug_logging { index } -> detail index "debug_log_from_routines to be disabled"
  | Warp_reduce_dead_level { index } ->
      detail index "a live extent (the level is dead: to_ < from_)"
  | Warp_reduce_rng_widened { index; store_prec; residency } ->
      detail index
        (Printf.sprintf
           "a contribution free of RNG conversions when the accumulator residency (%s) is wider \
            than storage (%s): the serial rendering of an RNG-bearing accumulation declines \
            localization and narrows its accumulator every iteration, so shuffling this one at the \
            residency would change the accumulation width rather than only its association"
           (Ops.prec_string residency) (Ops.prec_string store_prec))
  | Warp_reduce_extent_not_warp_multiple { index; extent; warp } ->
      detail index
        (Printf.sprintf "the extent (%d) to be a multiple of the warp size (%d)" extent warp)
  | Warp_reduce_nonzero_slot { index; slot = _ } ->
      detail index "the reduce axis at workgroup slot 0 (warp lanes are consecutive .x threads)"
  | Warp_reduce_partial_workgroup_x { index; extent = _; workgroup_x = _ } ->
      detail index
        "the extent to cover the whole workgroup .x dimension (a smaller sibling extent would \
         diverge the shuffles)"
  | Warp_reduce_no_workgroup_binding { index } ->
      detail index "the backend to bind workgroup slot 0"
  | Warp_reduce_warps_not_pow2 { index; num_warps = _ } ->
      detail index "a power-of-two number of warps (for the identity-free second phase)"
  | Warp_reduce_too_many_warps { index; num_warps = _; warp = _ } ->
      detail index "at most warp-size warps (one second-phase slot per warp)"
  | Warp_reduce_no_workgroup_staging { index } ->
      detail index "barrier and workgroup-shared support"
  | Warp_reduce_extra_workgroup_axes { index } ->
      detail index
        "the reduce axis to be the only workgroup axis (the per-warp staging slots are not \
         replicated per sibling workgroup thread)"
  | Warp_reduce_non_uniform_control { index; multi_warp } ->
      detail index
        (if multi_warp then
           "workgroup-uniform enclosing control (no enclosing workgroup loop, and no enclosing \
            guard reading a scope local, memory, or a workgroup symbol): lanes on the other side \
            of the guard would skip the cross-warp barrier"
         else
           "warp-uniform enclosing control (no enclosing guard reading a scope local, memory, or a \
            slot-0 workgroup symbol): lanes on the other side of the guard would leave the rest \
            shuffling with inactive lanes")

type warp_reduce_plan = {
  wr_tn : Tnode.t;
  wr_idcs : Indexing.Index_vec.t;
  wr_op : Ops.binop;
  wr_contrib : Low_level.scalar_t;
  wr_store_prec : Ops.prec;
  wr_prec : Ops.prec;
  wr_num_warps : int;
  wr_pinned : Low_level.accum_skip option;
}

type warp_reduce_decision =
  | Wr_lane_all_reduce
  | Wr_shuffle of warp_reduce_plan
  | Wr_bound_lane
  | Wr_violation of warp_reduce_violation

let decide_warp_reduce ~(facts : Backend_intf.legality_facts)
    ~(hardware_axes : Low_level.hardware_axis_info list) ~(loop_ranges : Affine.Loop_ranges.t)
    ~(dominating_guards : Low_level.scalar_arg list)
    ~(inserted_collectives : Low_level.inserted_collective list Lazy.t) ~(index : Indexing.symbol)
    ~from_ ~to_ (body : Low_level.t) : warp_reduce_decision =
  let extent = to_ - from_ + 1 in
  if
    Option.is_some
      (Low_level.lane_all_reduce_local ~reassociable:Online_softmax.reassociable_local ~index
         ~extent body)
  then Wr_lane_all_reduce
  else if facts.warp_size <= 0 then Wr_bound_lane
  else
    let stmts = Low_level.strip_launch_guard ~index ~extent body in
    let serialized_hardware sym = function
      | Low_level.Workgroup_reduce -> (
          match
            List.find hardware_axes ~f:(fun a -> Indexing.equal_symbol a.Low_level.ha_index sym)
          with
          | Some a -> not (axis_is_bound ~facts a)
          | None -> false)
      | _ -> false
    in
    let decision =
      Low_level.decide_accum_width ~extra_level:serialized_hardware ~dominating_guards ~loop_ranges
        ~index ~from_ ~to_ (Low_level.unflat_lines stmts)
    in
    let single_stmt =
      match decision with
      | Low_level.Accum_base
          { tn; idcs; base = `Update llsc; report = { levels = 0; guards = []; _ }; pinned; _ } ->
          Option.map (Low_level.accum_update_parts ~tn ~idcs llsc) ~f:(fun (op, contrib) ->
              (tn, idcs, op, contrib, pinned))
      | Accum_base _ | Accum_not_a_nest _ -> None
    in
    match single_stmt with
    | None -> (
        match decision with
        | Low_level.Accum_base { report = { guards = []; _ }; _ } ->
            Wr_violation (Warp_reduce_nested_accumulation { index })
        | Accum_base _ | Accum_not_a_nest _ -> Wr_bound_lane)
    | Some (tn, idcs, op, contrib, pinned) -> (
        let warp = facts.warp_size in
        assert (warp > 1 && Int.is_pow2 warp);
        let store_prec = Lazy.force tn.Tn.storage_prec in
        let prec = facts.accum_prec store_prec in
        let check () =
          let ( let* ) r f = Result.bind r ~f in
          let* () =
            match prec with
            | Ops.Single_prec _ | Ops.Double_prec _ -> Ok ()
            | _ -> Error (Warp_reduce_narrow_residency { index; store_prec; residency = prec })
          in
          let* () =
            match pinned with
            | None -> Ok ()
            | Some Low_level.Skip_debug_logging -> Error (Warp_reduce_debug_logging { index })
            | Some Low_level.Skip_dead_level -> Error (Warp_reduce_dead_level { index })
            | Some Low_level.Skip_accum_pinned ->
                if Ops.equal_prec prec store_prec then Ok ()
                else Error (Warp_reduce_rng_widened { index; store_prec; residency = prec })
          in
          let* () =
            if extent % warp <> 0 then
              Error (Warp_reduce_extent_not_warp_multiple { index; extent; warp })
            else Ok ()
          in
          let num_warps = extent / warp in
          let axis_info =
            match
              List.find hardware_axes ~f:(fun a -> Indexing.equal_symbol a.Low_level.ha_index index)
            with
            | Some a -> a
            | None ->
                invalid_arg
                  ("Schedule.decide_warp_reduce: hardware axis " ^ Indexing.symbol_ident index
                 ^ " missing from hardware-axis table")
          in
          let* () =
            if axis_info.Low_level.ha_slot <> 0 then
              Error (Warp_reduce_nonzero_slot { index; slot = axis_info.ha_slot })
            else Ok ()
          in
          let wg_x = Low_level.slot_max_extent hardware_axes `Workgroup 0 in
          let* () =
            if extent <> wg_x then
              Error (Warp_reduce_partial_workgroup_x { index; extent; workgroup_x = wg_x })
            else Ok ()
          in
          let* () =
            if not facts.binds_workgroup then Error (Warp_reduce_no_workgroup_binding { index })
            else Ok ()
          in
          let* () =
            if num_warps > 1 then
              let* () =
                if not (Int.is_pow2 num_warps) then
                  Error (Warp_reduce_warps_not_pow2 { index; num_warps })
                else Ok ()
              in
              let* () =
                if num_warps > warp then
                  Error (Warp_reduce_too_many_warps { index; num_warps; warp })
                else Ok ()
              in
              let* () =
                if not facts.has_workgroup_staging then
                  Error (Warp_reduce_no_workgroup_staging { index })
                else Ok ()
              in
              if
                List.exists hardware_axes ~f:(fun a ->
                    match a.Low_level.ha_kind with
                    | `Workgroup -> not (Indexing.equal_symbol a.Low_level.ha_index index)
                    | `Grid -> false)
              then Error (Warp_reduce_extra_workgroup_axes { index })
              else Ok ()
            else Ok ()
          in
          (* Internal compiler drift invariant (gh-ocannl-1238 / gh-ocannl-1334): stays
             [invalid_arg], never declined as a schedule violation. *)
          let form, what =
            if num_warps > 1 then (Low_level.Warp_reduce_partials, "multi-warp")
            else (Low_level.Warp_reduce_shuffle, "single-warp")
          in
          let* () =
            match
              List.filter (Lazy.force inserted_collectives) ~f:(fun ic ->
                  Indexing.equal_symbol ic.Low_level.ic_index index
                  && Low_level.equal_inserted_collective_form ic.Low_level.ic_form form)
            with
            | [] ->
                invalid_arg
                  ("C_syntax.pp_ll: Workgroup_reduce loop " ^ Indexing.symbol_ident index
                 ^ " renders the " ^ what
                 ^ " warp-shuffle reduction, but Low_level.inserted_collectives does not list it: \
                    the validator's notion of which statements insert a lane collective has \
                    drifted from this renderer's")
            | sites ->
                if List.exists sites ~f:(fun ic -> not ic.Low_level.ic_uniform) then
                  Error (Warp_reduce_non_uniform_control { index; multi_warp = num_warps > 1 })
                else Ok ()
          in
          Ok
            {
              wr_tn = tn;
              wr_idcs = idcs;
              wr_op = op;
              wr_contrib = contrib;
              wr_store_prec = store_prec;
              wr_prec = prec;
              wr_num_warps = num_warps;
              wr_pinned = pinned;
            }
        in
        match check () with Ok plan -> Wr_shuffle plan | Error v -> Wr_violation v)

type legality_violation =
  | Parallel_violation of Low_level.parallel_violation
  | Pipeline_violation of pipeline_violation
  | Privatize_tile_lifetime of privatize_tile_violation
  | Dynamic_access_of_transformed_tile of { tn : Tnode.t; is_write : bool }
  | Hardware_binding_race of {
      site : string;
      tn : Tnode.t;
      idcs : Indexing.Index_vec.t;
      reason : string;
    }
  | Warp_reduce_violation of warp_reduce_violation
[@@deriving sexp_of]

let legality_violation_message = function
  | Parallel_violation pv ->
      "Low_level.validate_parallel: " ^ Low_level.parallel_violation_message pv
  | Pipeline_violation pv -> pipeline_violation_message pv
  | Privatize_tile_lifetime pv -> privatize_tile_violation_message pv
  | Dynamic_access_of_transformed_tile { tn; is_write } ->
      Stdlib.Format.asprintf
        "C_syntax: %s %s swizzled or pipelined node %a (dynamic offsets are not swizzle-remapped)"
        (if is_write then "Set_dynamic" else "Get_dynamic")
        (if is_write then "targets" else "reads")
        Tn.Debug_name.pp (Tn.debug_name tn)
  | Hardware_binding_race { site; tn; idcs; reason } -> format_binding_race ~site ~tn ~idcs ~reason
  | Warp_reduce_violation wv -> warp_reduce_violation_message wv

let dynamic_access_of_transformed_tile (opt : Low_level.optimized) : (Tn.t * bool) option =
  if Map.is_empty opt.Low_level.swizzled && Map.is_empty opt.Low_level.pipelined then None
  else
    let is_transformed tn =
      Map.mem opt.Low_level.swizzled tn || Map.mem opt.Low_level.pipelined tn
    in
    let policy =
      { Low_level.Access_fold.structural with discarded_operands = Low_level.Access_fold.Skip }
    in
    let hooks =
      {
        (Low_level.Access_fold.hooks ()) with
        statement =
          (fun _ acc stmt ->
            match acc with
            | Some _ -> Low_level.Access_fold.Prune acc
            | None -> (
                match stmt with
                | Low_level.Set_dynamic { tn; _ } when is_transformed tn ->
                    Low_level.Access_fold.Prune (Some (tn, true))
                | _ -> Low_level.Access_fold.Continue None));
        scalar =
          (fun _ acc sc ->
            match acc with
            | Some _ -> Low_level.Access_fold.Prune acc
            | None -> (
                match sc with
                | Low_level.Get_dynamic { tn; _ } when is_transformed tn ->
                    Low_level.Access_fold.Prune (Some (tn, false))
                | _ -> Low_level.Access_fold.Continue None));
      }
    in
    Low_level.Access_fold.fold ~policy ~hooks ~init:None opt.Low_level.llc

let check_entry ~(facts : Backend_intf.legality_facts) (opt : Low_level.optimized) :
    (bool, legality_violation) Result.t =
  let serial_workgroup_staging =
    (not facts.has_workgroup_staging)
    && ((not (Set.is_empty opt.Low_level.workgroup_shared))
       || Low_level.contains_explicit_barrier opt.Low_level.llc)
  in
  let fork_join = facts.fork_join_default && not serial_workgroup_staging in
  (* Copy the placements table before handing it to [parallel_violation], whose uncovered-write and
     zero-out checks call [Tn.Placements.is_materialized_force]: keeping [check_entry] side-effect
     free preserves caller-owned undecided placements even when validation declines. *)
  let placements_copy = Tn.Placements.copy opt.Low_level.optimize_ctx.placements in
  match
    Low_level.parallel_violation ~warp_size:facts.warp_size
      ~reassociable:Online_softmax.reassociable_local ~fork_join placements_copy opt.Low_level.llc
  with
  | Some pv -> Error (Parallel_violation pv)
  | None -> (
      match pipeline_violation opt with
      | Some pv -> Error (Pipeline_violation pv)
      | None -> (
          match privatize_tile_violation opt with
          | Some pv -> Error (Privatize_tile_lifetime pv)
          | None -> (
              match dynamic_access_of_transformed_tile opt with
              | Some (tn, is_write) -> Error (Dynamic_access_of_transformed_tile { tn; is_write })
              | None -> Ok serial_workgroup_staging)))

let check_resolved ~(facts : Backend_intf.legality_facts) ?bindings ?parallel_grid ?loop_ranges
    ?inserted_collectives (opt : Low_level.optimized) : (unit, legality_violation) Result.t =
  let llc = opt.Low_level.llc in
  let bindings =
    match bindings with Some b -> b | None -> resolve_bindings ~facts ?parallel_grid llc
  in
  let loop_ranges = match loop_ranges with Some r -> r | None -> Low_level.loop_ranges llc in
  let inserted_collectives =
    match inserted_collectives with
    | Some ic -> ic
    | None ->
        lazy
          (Low_level.inserted_collectives ~reassociable:Online_softmax.reassociable_local
             ~warp_size:facts.warp_size llc)
  in
  let storage =
    thread_storage_peek ~workgroup_shared:opt.Low_level.workgroup_shared
      opt.Low_level.optimize_ctx.placements
  in
  let thread s = List.Assoc.find bindings.rb_thread_axes s ~equal:Indexing.equal_symbol in
  let check_separation ~site ~deferred =
    let deferred_pred s = List.mem deferred s ~equal:Indexing.equal_symbol in
    match
      Low_level.unseparated_thread_write ~active:bindings.rb_active_slots ~thread
        ~deferred:deferred_pred ~storage llc
    with
    | None -> Ok ()
    | Some (tn, idcs, reason) -> Error (Hardware_binding_race { site; tn; idcs; reason })
  in
  let ( let* ) r f = Result.bind r ~f in
  let* () =
    match pipeline_violation opt with Some pv -> Error (Pipeline_violation pv) | None -> Ok ()
  in
  (* Pass 1: kernel-wide Grid/Workgroup binding separation with [Workgroup_reduce] lanes
     deferred. *)
  let* () =
    check_separation
      ~site:"C_syntax.compile_proc: the hardware binding of the kernel's Grid/Workgroup axes"
      ~deferred:bindings.rb_deferred_lanes
  in
  (* Pass 2: walk every [Workgroup_reduce] loop in [pp_ll]'s order with dominating [If] guards.
     Visits [Seq], [If] (pushing its condition), [For_loop] (recursing into body unless a collective
     owns the loop), and [Scan_loop.body]; does not enter [Tile_mma.fallback] or [Local_scope]
     bodies. *)
  let rec walk ~dominating_guards (stmt : Low_level.t) : (unit, legality_violation) Result.t =
    match stmt with
    | Low_level.Seq (c1, c2) ->
        let* () = walk ~dominating_guards c1 in
        walk ~dominating_guards c2
    | If { cond; body } -> walk ~dominating_guards:(cond :: dominating_guards) body
    | Scan_loop { body; _ } -> walk ~dominating_guards body
    | For_loop { index; from_; to_; body; axis = Low_level.Workgroup_reduce } -> (
        match
          decide_warp_reduce ~facts ~hardware_axes:bindings.rb_hardware_axes ~loop_ranges
            ~dominating_guards ~inserted_collectives ~index ~from_ ~to_ body
        with
        | Wr_lane_all_reduce | Wr_shuffle _ -> Ok ()
        | Wr_violation wv -> Error (Warp_reduce_violation wv)
        | Wr_bound_lane ->
            let* () =
              if
                List.mem bindings.rb_deferred_lanes index ~equal:Indexing.equal_symbol
                && Option.is_some (thread index)
              then
                check_separation
                  ~site:
                    ("C_syntax.pp_ll: Workgroup_reduce loop " ^ Indexing.symbol_ident index
                   ^ " binds the lane index (its body is not a single accumulation the warp \
                      shuffle can render: a sibling statement, a guard, or an inner nest), and \
                      under that binding the kernel")
                  ~deferred:
                    (List.filter bindings.rb_deferred_lanes
                       ~f:(Fn.non (Indexing.equal_symbol index)))
              else Ok ()
            in
            walk ~dominating_guards body)
    | For_loop { body; _ } -> walk ~dominating_guards body
    | Noop | Zero_out _ | Set _ | Set_dynamic _ | Comment _ | Staged_compilation _ | Set_from_vec _
    | Set_local _ | Declare_local _ | Workgroup_barrier | Tile_mma _ ->
        Ok ()
  in
  walk ~dominating_guards:[] llc

module Validated = struct
  type t = { facts : Backend_intf.legality_facts }

  let check ~(facts : Backend_intf.legality_facts) (opt : Low_level.optimized) :
      (t, legality_violation) Result.t =
    let ( let* ) r f = Result.bind r ~f in
    let* serial_workgroup_staging = check_entry ~facts opt in
    let opt_for_resolved =
      if serial_workgroup_staging then opt
      else
        let should_guard = function
          | `Grid -> facts.binds_grid
          | `Workgroup -> facts.binds_workgroup
        in
        { opt with llc = Low_level.guard_annotated_extents ~should_guard opt.llc }
    in
    let* () = check_resolved ~facts opt_for_resolved in
    Ok { facts }

  let facts t = t.facts
end
