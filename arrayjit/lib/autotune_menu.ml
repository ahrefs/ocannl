open Base
open Autotune_timing
module Sched = Ir.Schedule
module LL = Ir.Low_level
module Idx = Ir.Indexing
module SC = Ir.Schedule_cache

(** {2 The action menu} *)

type loop_desc = {
  ld_ref : SC.sym_ref;
  ld_sym : Idx.symbol;  (** The raw binder, for consulting {!Sched.op_legality}. *)
  ld_from_ : int;
      (** The loop's lower bound. [Partition] segments after the first start at their breakpoint
          (segment ranges stay absolute), and only [Split] among the proposed ops requires a
          zero-origin loop — [Swap], [Unroll] (either representation) and non-hardware [Retype]s are
          origin-agnostic, so nonzero-origin loops stay enumerated for them (Codex P2 on PR #403).
      *)
  ld_extent : int;
  ld_axis : LL.axis_type;
  ld_innermost : bool;
  ld_accumulating : bool;
  ld_inlined : bool;
      (** Reached by descending through a virtualization-inlined [Local_scope] (gh-ocannl-687).
          Decides which action CATEGORIES may propose for it, not whether it is enumerated. *)
  ld_perfect_child : (SC.sym_ref * Idx.symbol * LL.axis_type) option;
}

(* The [Local_scope] bodies in the scalar positions of one statement (empty for non-writes) — where
   the accumulation mints of [Unroll ~materialize:true] and [Partition] (gh-ocannl-639) and
   virtualization's inlined computations put loops. This is the scalar-position reach of
   [Schedule.rewrite_loop] and [Schedule.find_loops_env]; like them it enters neither [If]
   conditions nor [Tile_mma] fallbacks (transforming those is never profitable and often invalid).

   Each body comes with its scope's provenance (gh-ocannl-687), which every caller here descends
   into but which decides what the menu then proposes for the loops found there. *)
let stmt_scope_bodies (stmt : LL.t) : (LL.t * LL.scope_mint) list =
  let rec scalar (llsc : LL.scalar_t) =
    match llsc with
    | LL.Local_scope { body; mint; _ } -> [ (body, mint) ]
    | LL.Get_dynamic { dyn_value = v, _; _ } -> scalar v
    | LL.Ternop (_, (a, _), (b, _), (c, _)) -> scalar a @ scalar b @ scalar c
    | LL.Binop (_, (a, _), (b, _)) -> scalar a @ scalar b
    | LL.Unop (_, (a, _)) -> scalar a
    | LL.Round_read (r, _) -> scalar (LL.scalar_of_read r)
    | LL.Get_local _ | LL.Get _ | LL.Get_merge_buffer _ | LL.Constant _ | LL.Constant_bits _
    | LL.Embed_index _ ->
        []
  in
  match stmt with
  | LL.Set { llsc; _ } | LL.Set_local (_, llsc) -> scalar llsc
  | LL.Set_dynamic { dyn_value = v, _; llsc; _ } -> scalar v @ scalar llsc
  | LL.Set_from_vec { arg = a, _; _ } -> scalar a
  | _ -> []

(* Whether [llc] contains a nested loop, [Local_scope] bodies of BOTH provenances included
   (gh-ocannl-666), so a loop whose only inner loops sit inside a scope does not read as innermost.
   Provenance-blind on purpose (PR #424 review round 2): innermost-ness decides which loop a
   [Vectorized] retype is proposed for, and the renderer answers that question structurally. An
   outer loop whose body holds a [Local_scope] cannot be explicitly vectorized at all — [C_syntax]'s
   elementwise vectorizer bails on [Local_scope] / [Get_local], and an accumulating bailout falls
   back to a plain serial loop — so calling it innermost would propose a retype that renders exactly
   like the baseline. The inlined reduction one level down is the loop that has a renderer
   ([try_vectorize_reduce] recognizes its [Set_local] accumulation), which is why [collect_loops]
   keeps enumerating it. *)
let rec contains_loop = function
  | LL.Seq (a, b) -> contains_loop a || contains_loop b
  | LL.If { body; _ } -> contains_loop body
  | LL.For_loop _ -> true
  | stmt -> List.exists (stmt_scope_bodies stmt) ~f:(fun (b, _) -> contains_loop b)

(* Loops proposable for schedule ops: the statement-level nest structure plus the loops inside
   [Local_scope] bodies (gh-ocannl-666) — since gh-ocannl-639 the accumulation mints of [Unroll
   ~materialize:true] and [Partition] move segment/inner loops inside the accumulator's scope, and
   [Schedule.rewrite_loop] reaches them there, so the menu must enumerate them or the moment such an
   op joins an incumbent every inner loop vanishes from the rest of the search. Restricted to loops
   whose binder the registry can name (Stage-internal copy loops cannot be referenced by a persisted
   schedule), and deduplicated by binder: a materializing mint copies its body per step/segment
   WITHOUT refreshing loop symbols, so sibling copies share binders and [rewrite_loop] rewrites them
   all — one binder is one scheduling decision. Scope-nested descriptors are safe for every op the
   menu proposes from them (serial [Split]s, [Swap]s, [Unroll]s, [Vectorized] retypes — none
   introduces a hardware annotation, which [Low_level.validate_parallel] rejects inside a
   [Local_scope]); [Tensorize] is the exception, which is why [collect_serial_triples] below stays
   out of scopes.

   Both provenances are entered, and each descriptor records which (gh-ocannl-687's [ld_inlined]).
   The distinction is NOT about reachability — [Schedule.rewrite_loop] descends every [Local_scope],
   so a proposal naming an inlined loop applies — and it is not about which loops exist. It is about
   which CATEGORY is worth a candidate compile on a loop virtualization re-instantiates per use site
   (PR #424 review round 2, correcting a first attempt that dropped such loops wholesale):

   - [Vectorized] retypes stay proposable there, and must. That is one descriptor, and it is the
   only one with a renderer built for the shape: an inlined reduction's [Set_local] accumulation is
   exactly what [C_syntax.try_vectorize_reduce] recognizes, while the enclosing loop cannot be
   explicitly vectorized at all (its body holds a [Local_scope]). Excluding the inner loop does not
   move the candidate outward, it destroys it. - [Split]s, [Swap]s and [Unroll]s do not. Up to eight
   descriptors per loop, no evidence any of them pays on a per-use-site inline, and each one costs a
   candidate compile and — under the per-unit cap — displaces a proposal for the main nest. Nothing
   proposed them before gh-666, whose widening was aimed at the accumulation mints and swept these
   in for want of provenance. *)
let collect_loops registry llc =
  let acc = ref [] in
  let seen = Hash_set.create (module Idx.Symbol) in
  let rec walk ~inlined = function
    | LL.Seq (a, b) ->
        walk ~inlined a;
        walk ~inlined b
    | LL.If { body; _ } -> walk ~inlined body
    | LL.For_loop { index; from_; to_; body; axis; _ } ->
        (match SC.resolve registry index with
        | Some ld_ref when not (Hash_set.mem seen index) ->
            Hash_set.add seen index;
            let ld_perfect_child =
              match body with
              | LL.For_loop { index = ci; axis = cax; _ } ->
                  Option.map (SC.resolve registry ci) ~f:(fun r -> (r, ci, cax))
              | _ -> None
            in
            acc :=
              {
                ld_ref;
                ld_sym = index;
                ld_from_ = from_;
                (* A wide loop is never a small unroll candidate. *)
                ld_extent = Option.value (LL.loop_trip_count from_ to_) ~default:Int.max_value;
                ld_axis = axis;
                ld_innermost = not (contains_loop body);
                ld_accumulating = LL.has_accumulation body;
                ld_inlined = inlined;
                ld_perfect_child;
              }
              :: !acc
        | _ -> ());
        walk ~inlined body
    | stmt ->
        List.iter (stmt_scope_bodies stmt) ~f:(fun (body, mint) ->
            walk ~inlined:(inlined || LL.equal_scope_mint mint LL.Inlined_computation) body)
  in
  walk ~inlined:false llc;
  List.rev !acc

(* Perfectly nested serial triples (with extents), for Tensorize proposals. Statement-level only,
   deliberately (gh-ocannl-666): [Tensorize] wraps the micro-kernel in a hardware-annotated
   [Workgroup] lane loop, which the scope grammar forbids inside a [Local_scope] body — a
   scope-nested triple can never apply ([Schedule.op_legality] would prune it, gh-ocannl-1467, but
   only after probing the transform on it, which skipping it saves). No candidates are lost: the
   loops inside an accumulation mint all reduce into the scope's single loop-invariant cell, so none
   can play the micro-kernel's output-dim [i]/[j] roles and every role assignment over such a triple
   would be refuted anyway. Deduplicated by the outer binder, since a non-minting materializing
   [Unroll] leaves statement-level copies sharing loop symbols. *)
let collect_serial_triples registry llc =
  let acc = ref [] in
  let seen = Hash_set.create (module Idx.Symbol) in
  let rec walk = function
    | LL.Seq (a, b) ->
        walk a;
        walk b
    | LL.If { body; _ } -> walk body
    | LL.For_loop { index = i; from_ = 0; to_ = ti; axis = LL.Serial; body; _ }
      when not (Hash_set.mem seen i) ->
        (match body with
        | LL.For_loop
            {
              index = j;
              from_ = 0;
              to_ = tj;
              axis = LL.Serial;
              body = LL.For_loop { index = k; from_ = 0; to_ = tk; axis = LL.Serial; body = b3; _ };
              _;
            }
          when not (contains_loop b3) -> (
            match (SC.resolve registry i, SC.resolve registry j, SC.resolve registry k) with
            | Some ri, Some rj, Some rk ->
                Hash_set.add seen i;
                acc := ((ri, i, ti + 1), (rj, j, tj + 1), (rk, k, tk + 1)) :: !acc
            | _ -> ())
        | _ -> ());
        walk body
    | LL.For_loop { body; _ } -> walk body
    | _ -> ()
  in
  walk llc;
  List.rev !acc

let split_factors = [ 2; 4; 8; 16; 32 ]
let max_actions_per_unit = 48

(* gh-ocannl-685: share a cap across the menu's action categories instead of spending it in category
   order. The menu list is a concatenation ordered by category and NOT ranked (unlike the placement
   surface's [rank_flip_candidates] prefix, where top-N is the intended semantics), so a plain
   prefix is arbitrary: a unit whose tensorizes alone reach the cap offered the search no split,
   swap, unroll or vectorize action at all -- not fewer, none -- and those are exactly the
   categories a unit needs when its tensorizes turn out [Op_illegal] or unprofitable.

   Round-robin, one proposal per category per round, in category order: every non-empty category is
   represented before any category gets a second, and a category that runs out simply stops taking
   turns, so its unused share spills to the others without anyone naming a ranking the tuner is
   supposed to discover. Survivors are emitted in the original category order, so a menu that fits
   under the cap comes out exactly as before. Returns the kept proposals and the per-category drop
   counts, which the caller logs -- the cap must say what it dropped, not what it was offered. *)
let share_cap ~cap (categories : (string * 'a list) list) : 'a list * (string * int) list =
  let sizes = Array.of_list_map categories ~f:(fun (_, l) -> List.length l) in
  let keep = Array.map sizes ~f:(fun _ -> 0) in
  let budget = ref (max 0 cap) in
  let progressed = ref true in
  while !budget > 0 && !progressed do
    progressed := false;
    Array.iteri sizes ~f:(fun idx n ->
        if !budget > 0 && keep.(idx) < n then (
          keep.(idx) <- keep.(idx) + 1;
          Int.decr budget;
          progressed := true))
  done;
  let kept = List.concat_mapi categories ~f:(fun idx (_, l) -> List.take l keep.(idx)) in
  let dropped =
    List.filter_mapi categories ~f:(fun idx (name, l) ->
        let d = List.length l - keep.(idx) in
        if d > 0 then Some (name, d) else None)
  in
  (kept, dropped)

let menu ?(admits = fun (_ : SC.saved_optop) -> true) ~is_cpu ~is_gpu
    ~(limits : Ir.Backend_intf.hardware_limits) ~registry (opt : LL.optimized) : SC.saved_optop list
    =
  let loops = collect_loops registry opt.LL.llc in
  (* gh-ocannl-687: how many enumerated loops are offered the [Vectorized] retype alone because
     virtualization inlined them, so the narrowing is visible rather than silent. *)
  let inlined_loops = List.count loops ~f:(fun ld -> ld.ld_inlined) in
  (* Menu proposals carry their raw-symbol counterpart so the op-legality oracle (gh-494 waypoint 3)
     can veto proven-illegal ones before they cost a candidate compile; [Op_unknown] proposals
     proceed to compile-and-time exactly as before (the oracle's Unknown is never a rejection). *)
  let gate (saved, raw) =
    (* [?facts] omitted: [menu] proposes serial [Split], [Swap], [Unroll], [Vectorized], and
       [Tensorize] only (no [Grid]/[Workgroup]/[Workgroup_reduce] move). *)
    match Sched.op_legality opt raw with
    | Sched.Op_illegal witness ->
        logf "menu prune (illegal): %s" witness;
        None
    | Sched.Op_legal | Sched.Op_unknown _ -> Some saved
  in
  let splits =
    List.concat_map loops ~f:(fun ld ->
        (* [Sched.Split]'s index arithmetic requires a zero-origin loop (its apply raises
           otherwise); nonzero-origin loops — [Partition] segments after the first — are still in
           [loops] for the origin-agnostic families below. *)
        if (not (LL.equal_axis_type ld.ld_axis LL.Serial)) || ld.ld_from_ <> 0 || ld.ld_inlined then
          []
        else
          List.filter_map split_factors ~f:(fun factor ->
              if factor < ld.ld_extent && ld.ld_extent % factor = 0 then
                let raw, _, _ =
                  Sched.split ~axis:ld.ld_sym ~factor ~outer:LL.Serial ~inner:LL.Serial
                in
                gate
                  (SC.Split { axis = ld.ld_ref; factor; outer = LL.Serial; inner = LL.Serial }, raw)
              else None))
  in
  let swaps =
    List.filter_map loops ~f:(fun ld ->
        match (ld.ld_axis, ld.ld_perfect_child) with
        | LL.Serial, Some (child, child_sym, LL.Serial) when not ld.ld_inlined ->
            gate
              ( SC.Swap { outer = ld.ld_ref; inner = child },
                Sched.Swap { outer = ld.ld_sym; inner = child_sym } )
        | _ -> None)
  in
  let unrolls =
    List.concat_map loops ~f:(fun ld ->
        if LL.equal_axis_type ld.ld_axis LL.Serial && ld.ld_extent <= 8 && not ld.ld_inlined then
          List.filter_map [ true; false ] ~f:(fun materialize ->
              gate
                ( SC.Unroll { axis = ld.ld_ref; materialize },
                  Sched.Unroll { axis = ld.ld_sym; materialize } ))
        else [])
  in
  let vectorizes =
    (* CPU renders eligible retyped loops via vector extensions (or vectorization pragmas); GPU
       backends render them as 128-bit packed loads/stores (gh-ocannl-463). Ineligible candidates
       fall back to plain serial loops, so a proposal that fails codegen eligibility merely times
       like the baseline. Accumulating bodies are proposable on CPU (gh-ocannl-468): the renderer
       either emits the reduction-chains rendering or falls back to a plain serial loop — never to a
       vectorization pragma, which would assert iteration independence the loop-carried accumulation
       does not satisfy. On GPU the reduction rendering does not exist (reductions parallelize via
       [Workgroup_reduce] instead), so accumulations stay excluded. *)
    if not (is_cpu || is_gpu) then []
    else
      List.filter_map loops ~f:(fun ld ->
          if
            LL.equal_axis_type ld.ld_axis LL.Serial
            && ld.ld_innermost
            && ((not ld.ld_accumulating) || is_cpu)
          then
            gate
              ( SC.Retype { axis = ld.ld_ref; ty = LL.Vectorized },
                Sched.Retype { axis = ld.ld_sym; ty = LL.Vectorized } )
          else None)
  in
  let triples = collect_serial_triples registry opt.LL.llc in
  let tensorizes =
    match limits.Ir.Backend_intf.mma with
    | None -> []
    | Some { Ir.Backend_intf.mma_simd_width; mma_tile = tm, tn, tk; _ } ->
        (* The nesting order need not match the (i, j, k) roles — the roles are fixed by the
           accumulation pattern. The op-legality oracle decides role-assignment validity (gh-494
           waypoint 3 follow-up): invalid permutations — most of the 6 per triple — are proven
           [Op_illegal] by the probe of apply's micro-kernel recognition and pruned before they cost
           a candidate compile, instead of failing at compile time. Propose role assignments
           compatible with the intrinsic tile's divisibility per role. *)
        List.concat_map triples ~f:(fun (t1, t2, t3) ->
            List.filter_map
              [ (t1, t2, t3); (t1, t3, t2); (t2, t1, t3); (t2, t3, t1); (t3, t1, t2); (t3, t2, t1) ]
              ~f:(fun ((i, si, ei), (j, sj, ej), (k, sk, ek)) ->
                if ei % tm = 0 && ej % tn = 0 && ek % tk = 0 then
                  let raw, _lane =
                    Sched.tensorize ~i:si ~j:sj ~k:sk ~simd_width:mma_simd_width ()
                  in
                  gate (SC.Tensorize { i; j; k; simd_width = mma_simd_width; tile = None }, raw)
                else None))
  in
  logf
    "menu: %d serial triple(s) -> %d tensorize proposal(s); %d split, %d swap, %d unroll, %d \
     vectorize"
    (List.length triples) (List.length tensorizes) (List.length splits) (List.length swaps)
    (List.length unrolls) (List.length vectorizes);
  if inlined_loops > 0 then
    logf
      "menu: %d loop(s) inside virtualization-inlined scopes offered the Vectorized retype only \
       (gh-ocannl-687: no Split/Swap/Unroll proposals for a per-use-site inline)"
      inlined_loops;
  (* gh-ocannl-685 review: [admits] runs BEFORE the cap, so the budget is shared over the moves the
     caller can actually use rather than over moves it is about to discard. The beam's GPU rule is
     the case that matters: expanding an incumbent that binds no hardware dimension is worthwhile
     only through moves that can bind one, and sharing 48 slots across five categories first would
     leave a tensorize-rich unit ~10 tensorizes plus dozens of proposals the beam drops — where the
     old prefix, by accident of ordering, handed all 48 to the tensorizes. Filtering first makes
     that outcome the rule rather than the accident, and leaves the sharing to decide between
     categories the caller is actually choosing among. It may record its refusals; the drop log
     below is about the cap alone. *)
  let kept, dropped =
    share_cap ~cap:max_actions_per_unit
      (List.map
         [
           ("tensorize", tensorizes);
           ("split", splits);
           ("swap", swaps);
           ("unroll", unrolls);
           ("vectorize", vectorizes);
         ]
         ~f:(fun (name, l) -> (name, List.filter l ~f:admits)))
  in
  if not (List.is_empty dropped) then
    logf "menu: the per-unit cap of %d dropped %s" max_actions_per_unit
      (String.concat ~sep:", "
         (List.map dropped ~f:(fun (name, d) -> Printf.sprintf "%d %s" d name)));
  kept
