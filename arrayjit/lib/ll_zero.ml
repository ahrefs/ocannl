open Base
module Lazy = Utils.Lazy
module Tn = Tnode
open Ll_ir
open Ll_interval
open Ll_simplify
open Ll_queries
open Ll_queries.For_low_level
open Ll_accum

(* Uses [iter_buffer_accesses] so sinking and [buffer_access_spans] agree on buffer accesses. *)
let sink_zero_outs (llc : t) : t =
  let lines = Array.of_list (flat_lines [ llc ]) in
  let n = Array.length lines in
  let accesses =
    Array.map lines ~f:(fun line ->
        let s = ref (Set.empty (module Tn)) in
        let opaque = ref false in
        iter_buffer_accesses line
          ~touch:(fun tn -> s := Set.add !s tn)
          ~on_opaque:(fun () -> opaque := true);
        (!s, !opaque || contains_barrier line))
  in
  let barrier i = snd accesses.(i) in
  (* Resolve destinations backwards. If the next access is itself a sinking zero, both must travel
     together. Include even the adjacent zero in the same bucket so prepending keeps source order at
     a shared destination (gh-ocannl-3099). *)
  let dest = Array.init n ~f:Fn.id in
  let inserts = Array.create ~len:n [] in
  let changed = ref false in
  for i = n - 1 downto 0 do
    match lines.(i) with
    | Zero_out tn -> (
        let rec find j =
          if j >= n then None
          else if Set.mem (fst accesses.(j)) tn || barrier j then Some dest.(j)
          else find (j + 1)
        in
        match find (i + 1) with
        | Some j ->
            if j > i + 1 then changed := true;
            dest.(i) <- j;
            inserts.(j) <- lines.(i) :: inserts.(j)
        | None -> ())
    | _ -> ()
  done;
  if not !changed then llc
  else
    unflat_lines
      (List.concat
         (List.init n ~f:(fun j -> if dest.(j) = j then inserts.(j) @ [ lines.(j) ] else [])))

(* gh-343: peel a possible zero-initializer off a reduction body, returning the inner [For_loop]. *)
let strip_zero_init_for_local (id : scope_id) (body : t) : t option =
  match body with
  | Seq (Set_local (id', Constant 0.), (For_loop _ as fl)) when equal_scope_id id id' -> Some fl
  | For_loop _ -> Some body
  | _ -> None

(* Whether [body] contains an effect whose buffer accesses or ordering are deliberately opaque to
   the affine access list. A zero store may not move through either one. [Tile_mma] is rejected as a
   unit even though its fallback has an affine footprint: the selected intrinsic need not execute
   that fallback's scalar closing store. *)
let has_opaque_zero_forwarding_effect ~allow_workgroup_barriers (body : t) =
  let rec stmt c =
    match classify_statement c with
    | Opaque_effect | Cooperative_write _ -> true
    | Sync_effect -> not allow_workgroup_barriers
    | Guard -> exists_stmt_children ~stmt ~scalar:(Fn.const false) c
    | Benign | Structural | Zero_write _ | Indexed_write _ | Dynamic_write _ | Local_write
    | Local_decl | Scan ->
        exists_stmt_children ~stmt ~scalar c
  and scalar sc = exists_scalar_children ~stmt ~scalar sc in
  stmt body

let zero_seed_candidate ?(allow_workgroup_barriers = false) (tn : Tn.t) (next : t) :
    (Tn.t Affine.access * Indexing.symbol list) option =
  (* gh-ocannl-1975: a [Round_prec] holds a read, and forwarding the zero would put a [Where] there.
     What it rounds is no accumulator either, any more than the scope it replaces. *)
  if
    has_opaque_zero_forwarding_effect ~allow_workgroup_barriers next
    || Option.is_some (rounded_read_prec next tn)
  then None
  else
    let same_map = Indexing.Index_vec.equal in
    let accesses =
      affine_accesses next |> List.filter ~f:(fun access -> Tn.equal access.Affine.a_tn tn)
    in
    match accesses with
    | [ ({ Affine.a_write = false; _ } as read); ({ a_write = true; _ } as write) ]
      when write.a_rmw && (not read.a_guarded) && (not write.a_guarded)
           && Option.is_none read.a_dyn_axis && Option.is_none write.a_dyn_axis
           && (not read.a_whole) && (not write.a_whole) && (not read.a_vec_last)
           && (not write.a_vec_last)
           && Affine.same_statement read.a_path write.a_path
           && Option.exists read.a_stmt_write ~f:(same_map write.a_map)
           && same_map read.a_map write.a_map ->
        let range symbol = Affine.Loop_chain.find write.a_loops symbol in
        if not (Affine.loops_live write.a_loops) then None
        else if Affine.covers_box ~range (Affine.view ~dims:(Lazy.force tn.Tn.dims) write.a_map)
        then
          let repeated =
            List.filter_map (Affine.Loop_chain.to_alist write.a_loops) ~f:(fun (symbol, (lo, hi)) ->
                Option.some_if
                  (hi > lo
                  && not
                       (Indexing.Index_vec.exists write.a_map
                          ~f:(Indexing.axis_index_mentions_symbol symbol)))
                  symbol)
          in
          Some (write, repeated)
        else None
    | _ -> None

(* The whole-node zero or its Expand_zero form, with no effects beside the covering store. Hardware
   annotations do not change the iteration box; guards do, and are refused here. *)
let zero_initializer_target (stmt : t) : Tn.t option =
  let rec leaf = function
    | Zero_out tn -> Some tn
    | For_loop { from_; to_; body; _ } when to_ >= from_ -> leaf body
    | Seq _ as body -> ( match nonempty_stmts body with [ st ] -> leaf st | _ -> None)
    | Set { tn; llsc = Constant z; _ } when Int64.equal (Stdlib.Int64.bits_of_float z) 0L -> Some tn
    | _ -> None
  in
  Option.bind (leaf stmt) ~f:(fun tn ->
      match stmt with
      | Zero_out _ -> Some tn
      | _ -> (
          match affine_accesses stmt with
          | [ { Affine.a_write = true; a_guarded = false; a_loops; a_map; _ } ] ->
              let range sym = Affine.Loop_chain.find a_loops sym in
              Option.some_if
                (Affine.covers_box ~range (Affine.view ~dims:(Lazy.force tn.Tn.dims) a_map))
                tn
          | _ -> None))

(* gh-ocannl-1257: {!zero_initializer_target}, plus the launch-extent guards a lane-planned zero
   nest carries once a schedule has mapped it to hardware ([gid.x < 1] where the union launch is
   wider than the node). A guard [s < c] or [s <= c] over an enclosing loop's own symbol, or a
   conjunction of such, only trims that loop's range, so the covering query runs over the trimmed
   box. Any other guard is refused. *)
let zero_fill_target (stmt : t) : Tn.t option =
  match zero_initializer_target stmt with
  | Some _ as found -> found
  | None ->
      let const = function
        | Constant c when Float.is_integer c -> Some (Float.to_int c)
        | Embed_index (Indexing.Fixed_idx c) -> Some c
        | _ -> None
      in
      let rec trims (c : scalar_t) : (Indexing.symbol * int) list option =
        match c with
        | Binop (Ops.And, (a, _), (b, _)) -> (
            match (trims a, trims b) with Some x, Some y -> Some (x @ y) | _ -> None)
        | Binop (Ops.Cmplt, (Embed_index (Indexing.Iterator s), _), (k, _)) ->
            Option.map (const k) ~f:(fun k -> [ (s, k - 1) ])
        | Binop (Ops.Cmple, (Embed_index (Indexing.Iterator s), _), (k, _)) ->
            Option.map (const k) ~f:(fun k -> [ (s, k) ])
        | _ -> None
      in
      let trim ranges (s, hi') =
        Option.bind ranges ~f:(fun ranges ->
            match List.Assoc.find ranges s ~equal:Indexing.equal_symbol with
            | Some (lo, hi) when Int.min hi hi' >= lo ->
                Some (List.Assoc.add ranges s (lo, Int.min hi hi') ~equal:Indexing.equal_symbol)
            | _ -> None)
      in
      let rec leaf ranges = function
        | For_loop { index; from_; to_; body; _ } when to_ >= from_ ->
            leaf ((index, (from_, to_)) :: ranges) body
        | If { cond = c, _; body } ->
            Option.bind (trims c) ~f:(fun ts ->
                Option.bind (List.fold ts ~init:(Some ranges) ~f:trim) ~f:(fun ranges ->
                    leaf ranges body))
        | Seq _ as body -> ( match nonempty_stmts body with [ st ] -> leaf ranges st | _ -> None)
        | Set { tn; idcs; llsc = Constant z; _ } when Int64.equal (Stdlib.Int64.bits_of_float z) 0L
          ->
            let range s = List.Assoc.find ranges s ~equal:Indexing.equal_symbol in
            Option.some_if
              (Affine.covers_box ~range (Affine.view ~dims:(Lazy.force tn.Tn.dims) idcs))
              tn
        | _ -> None
      in
      leaf [] stmt

(* gh-ocannl-1257: [stmt], the first statement to touch [tn] after a covering positive zero of it,
   rewritten so that its accumulation into [tn] no longer needs that zero: on every cell, the read
   that the first execution of the accumulation makes is a read of the zero, and the rewrite
   supplies the zero itself. {!zero_seed_candidate} proves the shape: one unconditional same-cell
   read-modify-write pair, covering the node, with nothing else in [stmt] touching [tn]. The forms
   are value-identical to the zero-then-accumulate original (the zero a [Zero_out] stores is the
   positive zero, which is what [Constant 0.] reads as at any precision), the accumulator's
   residency included, since that decides narrow-format results. The sign of a zero result is kept
   where the backend compiler honours signed zeros; one compiling under a no-signed-zeros licence
   (HIP's [-ffast-math]) may fold the seeded [0 + x] to [x], changing only the sign of a zero
   result, as that licence already allows for every other addition of a zero.

   Where no loop repeats a cell, the read becomes [Constant 0.]. Where code generation would
   localize the accumulator ([try_localize_serial_reduce]: the outermost serial loop at which
   {!peel_accum_nest} reaches the update, under the widening decision {!accum_update_widens}), the
   nest becomes that localized scope form with its opening supplied: zero where every repeating loop
   is inside the scope, otherwise the cell's value guarded by the first iteration of the repeating
   loops outside it. The localization level is asked of the peel twice, vouching for no hardware
   level and for every one, since which hardware levels a backend serializes is code generation's
   knowledge; where the two answers differ, [None]. Where no level localizes, or the decision pins
   the per-step update, the read itself is guarded by the first iteration of the repeating loops,
   [where (sum r <= sum from) 0 tn[..]].

   Every repeating loop must be [Serial] or [Unrolled]: the first iteration is a program-order
   notion, which a hardware-mapped or vectorized repeating loop does not have. The guard is a
   short-circuiting ternary on every backend, so the opening read never executes, and it is placed
   only where it pays (the cost model at [pays]). [None] when the proof, a form's precondition or
   the cost model fails: the caller then keeps the zero. *)
let seed_first_write ~(tn : Tn.t) (stmt : t) : t option =
  match zero_seed_candidate tn stmt with
  | None -> None
  | Some (write, repeated) -> (
      (* The statement's binders at statement positions ({!write_demand}). A symbol is program
         ordered when it has a binder and every binder of it -- siblings may rebind one -- is a
         [Serial] or [Unrolled] loop (a scan binder's [axis] is [None]). *)
      let stmt_binders = (write_demand stmt).binders in
      let every_binder s ~f =
        match
          List.filter stmt_binders ~f:(fun (b : Access_fold.binder) ->
              Indexing.equal_symbol b.index s)
        with
        | [] -> false
        | bs -> List.for_all bs ~f:(fun (b : Access_fold.binder) -> f b.axis)
      in
      let program_ordered =
        every_binder ~f:(function Some (Serial | Unrolled) -> true | _ -> false)
      in
      (* Every rewrite replaces the one self-read {!zero_seed_candidate} found; [rewrite] refuses a
         statement where the walk reached a different number of reads (a construct it does not
         descend into would otherwise keep its read while the zero went). *)
      let substituted = ref 0 in
      let rec map_reads ~(seed : scalar_arg -> scalar_arg) (llc : t) : t =
        let rec scalar ((s, p) as arg : scalar_arg) : scalar_arg =
          match s with
          | Get (tn', _) when Tn.equal tn tn' ->
              Int.incr substituted;
              seed arg
          | Ternop (op, a, b, c) -> (Ternop (op, scalar a, scalar b, scalar c), p)
          | Binop (op, a, b) -> (Binop (op, scalar a, scalar b), p)
          | Unop (op, a) -> (Unop (op, scalar a), p)
          | _ -> arg
        in
        match llc with
        | Set ({ tn = tn'; llsc; _ } as r) when Tn.equal tn tn' ->
            Set { r with llsc = fst (scalar (llsc, Lazy.force tn.Tn.storage_prec)) }
        | Tile_mma _ -> llc
        (* Statement positions only: other stores, guard conditions and scan inits keep their
           reads. *)
        | _ -> map_stmt_bodies ~stmt:(map_reads ~seed) llc
      in
      let rewrite ~seed =
        substituted := 0;
        let stmt = map_reads ~seed stmt in
        Option.some_if (!substituted = 1) stmt
      in
      let iprec = Ops.index_prec () in
      (* The first iteration of the loops [syms] repeat a cell over: each at its lower bound, i.e.
         their sum at the sum of the bounds, since none can be below its own. *)
      let first_of syms =
        (* [pays] has found every binder. The unit coefficients make each emitted partial sum
           monotone, so its extrema are at the all-lower and all-upper corners. *)
        let bounds =
          List.map syms ~f:(fun s -> (s, Option.value_exn (Affine.Loop_chain.find write.a_loops s)))
        in
        let sum = Indexing.affine ~symbols:(List.map syms ~f:(fun s -> (1, s))) ~offset:0 in
        let fits corner =
          let env = List.map bounds ~f:(fun (s, bounds) -> (s, Int64.of_int (corner bounds))) in
          Option.is_some (eval_axis_index ~prec:iprec ~env sum)
        in
        if fits fst && fits snd then
          Option.map
            (Indexing.Checked.Int.sum (List.map bounds ~f:(fun (_, (lo, _)) -> lo)))
            ~f:(fun first ->
              Binop
                ( Ops.Cmple,
                  (Embed_index sum, iprec),
                  (Embed_index (Indexing.Fixed_idx first), iprec) ))
        else None
      in
      let guarded first ((_, p) as read : scalar_arg) : scalar_arg =
        (Ternop (Ops.Where, (first, iprec), (Constant 0., p), read), p)
      in
      (* The guard's cost model: a guard over the loops [syms] is evaluated on every one of their
         iterations for every cell, [cells * trips] evaluations, while what it saves is one pass
         over the cells (the zero's store and the first read). So a guard is placed only where
         [trips <= cells]; both products are overflow-checked and decline when indeterminate so a
         wrapped count cannot make an expensive guard look cheap. The attention gradients' short
         reductions (32 to 256 steps over large nodes) pass. A parameter gradient reduced over the
         whole batch does not: its node is a few hundred cells and its reduction tens of thousands
         of steps, and on CUDA (gpt2_mini_train b256, staging#1113) guarding those reductions cost
         27 ms of kernel time to save a negligible zero. *)
      let pays syms =
        let trips =
          Option.bind
            (Option.all
               (List.map syms ~f:(fun s ->
                    Option.bind (Affine.Loop_chain.find write.Affine.a_loops s) ~f:(fun (lo, hi) ->
                        checked_loop_width lo hi))))
            ~f:(Indexing.Checked.Int.product ~lo:0)
        in
        let cells =
          Indexing.Checked.Int.product ~lo:0 (Indexing.Dims.to_list (Lazy.force tn.Tn.dims))
        in
        match (trips, cells) with Some trips, Some cells -> trips <= cells | _ -> false
      in
      let first_guard syms = if pays syms then first_of syms else None in
      let guarded_rewrite syms =
        Option.bind (first_guard syms) ~f:(fun first -> rewrite ~seed:(guarded first))
      in
      let writes_tn llc =
        List.exists (affine_accesses llc) ~f:(fun a -> a.Affine.a_write && Tn.equal a.a_tn tn)
      in
      (* Where code generation would localize the accumulator: the outermost loop on the path to the
         write at which [peel_accum_nest] reaches it ([try_localize_serial_reduce]'s question), with
         [extra] deciding the hardware-annotated levels. Code generation vouches for the hardware
         levels its backend serializes, which this pass cannot know, so it asks twice: accepting no
         hardware level and accepting every one. Where the two answers agree, so does code
         generation's. *)
      let rec level ~extra ~bounds ~guards (llc : t) =
        match llc with
        | For_loop { index; from_; to_; body; _ } -> (
            let bounds = Affine.Loop_ranges.bind bounds index (from_, to_) in
            match
              peel_accum_nest ~extra_level:extra ~loop_ranges:bounds ~dominating_guards:guards
                ~free_of:[ index ] body
            with
            | Some (tn', _, _, _, _) when Tn.equal tn tn' -> Some index
            | _ -> level ~extra ~bounds ~guards body)
        | Scan_loop { index; from_; to_; body; _ } ->
            level ~extra ~bounds:(Affine.Loop_ranges.bind bounds index (from_, to_)) ~guards body
        | If { cond; body } -> level ~extra ~bounds ~guards:(cond :: guards) body
        | Seq (a, b) -> level ~extra ~bounds ~guards (if writes_tn a then a else b)
        | _ -> None
      in
      (* The localized form at the loop binding [l], as [try_localize_serial_reduce] renders it,
         with its opening supplied: zero where every repeating loop is inside the scope, otherwise
         the cell's value guarded by the first iteration of the repeating loops outside it.
         [`Pinned] where code generation would keep the per-step update instead (logging, an RNG
         conversion), [`Refused] for a base this pass does not rebuild. *)
      let rec scope_at ~l ~bounds ~guards (llc : t) =
        let under ?(bounds = bounds) ?(guards = guards) f body =
          match scope_at ~l ~bounds ~guards body with `Scoped b -> `Scoped (f b) | r -> r
        in
        match llc with
        | For_loop ({ index; from_; to_; body; _ } as r) -> (
            let bounds = Affine.Loop_ranges.bind bounds index (from_, to_) in
            if not (Indexing.equal_symbol index l) then
              under ~bounds (fun body -> For_loop { r with body }) body
            else
              match
                peel_accum_nest ~loop_ranges:bounds ~dominating_guards:guards ~free_of:[ index ]
                  body
              with
              | Some (tn', idcs, `Update llsc, debug, rebuild) when Tn.equal tn tn' -> (
                  if not (accum_update_widens ~tn ~idcs llsc) then `Pinned
                  else
                    let inside =
                      index
                      :: List.map (write_demand body).binders ~f:(fun (b : Access_fold.binder) ->
                          b.index)
                    in
                    let outer =
                      List.filter repeated ~f:(fun s ->
                          not (List.mem inside s ~equal:Indexing.equal_symbol))
                    in
                    let opening =
                      if not (pays outer) then None
                      else if List.is_empty outer then Some (Constant 0.)
                      else
                        Option.map (first_of outer) ~f:(fun first ->
                            fst (guarded first (Get (tn, idcs), Lazy.force tn.Tn.storage_prec)))
                    in
                    match opening with
                    | None -> `Unprofitable
                    | Some opening ->
                        let id = get_scope tn in
                        let update = Set_local (id, subst_accum_read ~tn ~idcs ~id llsc) in
                        let body =
                          Seq (Set_local (id, opening), For_loop { r with body = rebuild update })
                        in
                        `Scoped
                          (Set
                             {
                               tn;
                               idcs;
                               llsc =
                                 Local_scope
                                   { id; body; orig_indices = idcs; mint = Schedule_minted };
                               debug;
                             }))
              | _ -> `Refused)
        | Scan_loop ({ index; from_; to_; body; _ } as r) ->
            under
              ~bounds:(Affine.Loop_ranges.bind bounds index (from_, to_))
              (fun body -> Scan_loop { r with body })
              body
        | If r -> under ~guards:(r.cond :: guards) (fun body -> If { r with body }) r.body
        | Seq (a, b) ->
            if writes_tn a then under (fun a -> Seq (a, b)) a else under (fun b -> Seq (a, b)) b
        | _ -> `Refused
      in
      match repeated with
      | [] -> rewrite ~seed:(fun (_, p) -> (Constant 0., p))
      | _ when not (List.for_all repeated ~f:program_ordered) -> None
      | _ -> (
          match
            ( level ~extra:(fun _ _ -> false) ~bounds:Affine.Loop_ranges.empty ~guards:[] stmt,
              level ~extra:(fun _ _ -> true) ~bounds:Affine.Loop_ranges.empty ~guards:[] stmt )
          with
          | None, None -> guarded_rewrite repeated
          | Some l, Some l'
            when Indexing.equal_symbol l l'
                 && every_binder l ~f:(function Some Serial -> true | _ -> false) -> (
              match scope_at ~l ~bounds:Affine.Loop_ranges.empty ~guards:[] stmt with
              | `Scoped stmt -> Some stmt
              | `Pinned -> guarded_rewrite repeated
              | `Refused | `Unprofitable -> None)
          | _ -> None))

(* gh-ocannl-1257: drop every covering positive zero whose node's next access, in the order the
   kernels run, is an accumulation {!seed_first_write} can open from zero itself -- [segments] are a
   routine's kernel bodies in launch order. The [(b, h, s, s)] attention gradients of a composed
   backward were the motivating case: each is zeroed in a zero kernel and then accumulated, so the
   zero kernel's bandwidth and the accumulation's first read of every cell were both pure overhead.
   A zero is kept when anything opaque ([Staged_compilation], a top-level [Workgroup_barrier]) lies
   between it and that next access, or when the access is not such an accumulation. Each result is
   [None] for a segment left with no statement, which the caller drops. *)
let elide_covered_zeros (segments : t list) : t option list =
  let lines =
    Array.of_list
      (List.concat_mapi segments ~f:(fun si seg ->
           List.map (flat_lines [ seg ]) ~f:(fun line -> (si, line))))
  in
  let n = Array.length lines in
  let dropped = Array.create ~len:n false and rewritten = Array.create ~len:n false in
  let next_access tn i =
    let rec go j =
      if j >= n then None
      else
        let line = snd lines.(j) in
        match classify_statement line with
        | Sync_effect | Opaque_effect -> None
        | Zero_write _ | Indexed_write _ | Dynamic_write _ | Cooperative_write _ | Benign
        | Structural | Local_write | Local_decl | Guard | Scan ->
            let touched = ref false and opaque = ref false in
            iter_buffer_accesses line
              ~touch:(fun tn' -> if Tn.equal tn tn' then touched := true)
              ~on_opaque:(fun () -> opaque := true);
            if !opaque then None else if !touched then Some j else go (j + 1)
    in
    go (i + 1)
  in
  for i = 0 to n - 1 do
    Option.iter
      (zero_fill_target (snd lines.(i)))
      ~f:(fun tn ->
        Option.iter (next_access tn i) ~f:(fun j ->
            Option.iter
              (seed_first_write ~tn (snd lines.(j)))
              ~f:(fun line ->
                lines.(j) <- (fst lines.(j), line);
                rewritten.(j) <- true;
                dropped.(i) <- true)))
  done;
  let touched si =
    Array.existsi lines ~f:(fun k (s, _) -> s = si && (dropped.(k) || rewritten.(k)))
  in
  List.mapi segments ~f:(fun si seg ->
      if not (touched si) then Some seg
      else
        let kept =
          Array.to_list
            (Array.filter_mapi lines ~f:(fun k (s, l) ->
                 Option.some_if (s = si && not dropped.(k)) l))
        in
        if List.for_all kept ~f:(function Noop | Comment _ -> true | _ -> false) then None
        else Some (unflat_lines kept))

module For_low_level = struct
  let strip_zero_init_for_local = strip_zero_init_for_local
end
