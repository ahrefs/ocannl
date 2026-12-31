(* gh-ocannl-1165: the [Coalesce] op and the coalesced tuner branch.

   The q/k/v projections' site [d[b,s,h,e] += w[h,e,k] * x[b,s,k]] carries its heads as an interior
   batch loop right above the column role, so no column tile is wider than one head; #915's bgrid-in
   flavor recovered the heads-merged layout's launch order, and the residual is tile width. Every
   access reads [h; e] as adjacent plain iterators over unpadded axes, so the pair is ONE loop to
   the compiler: [Sched.Coalesce] re-indexes it as [Sub_axis; Iterator f], and the coalesced branch
   ([Autotune.coalesced_seed_params]) enumerates the GPU scalar blocktile family over that lowering,
   where a 64-wide column tile spans two heads of useful columns.

   Four parts:

   - The op on hand-built nests (every backend, executed): the positive control applies, is
   [Op_legal], and computes the uncoalesced nest's values bitwise; a per-head operand (one symbol of
   the pair read alone) and a padded inner axis (dim larger than the loop extent: its stride is not
   the inner extent, so the composed index is not the address) decline, each for its own reason; and
   the per-tile index extension ([Sched.add_symbol]) refuses the flattened component it produced.

   - The real projection site through [%op]: the structural prefix, the coalesced site it produces
   (one column role over every head's columns), the prefix alone executed against a serial
   reference, and the branch's seeds — offered with column tiles wider than a head, every schedule
   constructing and validating with the merged column blocks on [.x], every schedule surviving the
   schedule cache's structural round trip, and every seed executed against the serial reference on
   every backend (serially via barrier fission on cc).

   - The projection's elementwise tail (gh-ocannl-1306): it fuses into the coalesced store-back, by
   hand at both plain-write sites and through every fused seed the branch then offers, which are the
   only ones there: the tail as a nest of its own cannot share the merged chain's geometry. What the
   relocation cannot express stays refused. Of the untuned paths, only the model's walk over a
   seeded incumbent (CUDA and HIP) takes the new seeds (gh-ocannl-3209).

   - A fission segment's site, the form the real step searches: its [Zero_out] lands in a segment of
   its own, and the unzeroed site coalesces by its own [Coalesce] alone.

   Inputs vary with every index, and each leg comparing executed values derives its own bitwise
   premise from its inputs (an [Ll_test.exact_partials] claim over its cells, beside the leg), so
   bitwise equality is required whatever order a tiling accumulates in. *)

(* cc-fp-contract: exact-operands -- every executed leg derives Ll_test.exact_partials over its
   cycles *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
module LL = Ir.Low_level
module Sched = Ir.Schedule
module SC = Ir.Schedule_cache
module Asgns = Ir.Assignments
module L = Ll_test

(* The backend's accumulator residency, which a [Privatize] tile is minted at (gh-ocannl-1116). *)
let accum_prec = Ll_test.backend_accum_prec

open Verdict.Claims

let backend_name = String.lowercase (Utils.get_global_arg ~arg_name:"backend" ~default:"")
let on_gpu = Ir.Backend_intf.binds_hardware_grid (Context.backend_facts_of_name backend_name)

(* A hand-built leg's seeded value of [tn] at [idcs]. *)
let seeded seed tn ~dims idcs =
  let actual = Ir.Tnode.dims_array tn in
  if not (Array.equal Int.equal dims actual) then invalid_arg "seeded: operand layout mismatch";
  L.operand ~b:[] ~o:(Array.to_list actual) ~i:[]
    (fun ix -> (List.Assoc.find_exn seed ~equal:Ir.Tnode.equal tn).(L.flat ~dims ix))
    idcs

let check_products label products want =
  p_all2
    (label ^ ": the executed reference equals the premise's host sums")
    want
    (Array.of_list (List.map products ~f:(List.sum (module Float) ~f:Fn.id)))
    ~f:Float.equal

let raises_with ~substring f =
  match f () with
  | _ -> false
  | exception Invalid_argument msg -> String.is_substring msg ~substring

(* {1 The op on hand-built nests} *)

let () =
  let bb = 2 and ss = 3 and hh = 3 and ee = 4 and kk = 5 in
  let mk = L.node_factory ~first_id:116500 ~dims:[||] () in
  let w = mk ~dims:[| hh; ee; kk |] "co_w" and x = mk ~dims:[| bb; ss; kk |] "co_x" in
  let g = mk ~dims:[| hh |] "co_g" in
  (* [d[b,s,h,e] := 0; for k: d[b,s,h,e] += w[h,e,k] * x[b,s,k] * extra] over the nest b, s, h, e,
     with the pair (h, e) returned for the op to name. *)
  let nest ~dst ~extra =
    let b = L.sym () and s = L.sym () and h = L.sym () and e = L.sym () and k = L.sym () in
    let at = [| L.iter b; L.iter s; L.iter h; L.iter e |] in
    let prod =
      L.mul
        (L.get w [| L.iter h; L.iter e; L.iter k |])
        (L.get x [| L.iter b; L.iter s; L.iter k |])
    in
    let rhs = match extra with None -> prod | Some f -> L.mul prod (f ~h) in
    let llc =
      L.loop_n b bb
        (L.loop_n s ss
           (L.loop_n h hh
              (L.loop_n e ee
                 (L.seq
                    (L.set dst at (L.c 0.))
                    (L.loop_n k kk (L.set dst at (L.add (L.get dst at) rhs)))))))
    in
    (llc, h, e)
  in
  let seed =
    [
      ( w,
        Array.init
          (hh * ee * kk)
          ~f:(L.cycle_flat ~dims:[| hh; ee; kk |] ~modulus:11 ~offset:(-5.) ~stride:0.5) );
      ( x,
        Array.init
          (bb * ss * kk)
          ~f:(L.cycle_flat ~dims:[| bb; ss; kk |] ~modulus:13 ~offset:(-6.) ~stride:0.25) );
      (g, Array.init hh ~f:(fun i -> Float.of_int (i + 1)));
    ]
  in
  (* Positive control: applies, is [Op_legal], merges the pair into one loop of extent [hh * ee]
     whose accesses read [Sub_axis; Iterator f], and computes what the uncoalesced nest computes. *)
  let d = mk ~dims:[| bb; ss; hh; ee |] "co_d" in
  let llc, h, e = nest ~dst:d ~extra:None in
  let o =
    L.optimize
      ~requests:[ (w, Materialize); (x, Materialize); (d, Materialize); (d, Observe) ]
      ~name:"co_plain" llc
  in
  let op, merged = Sched.coalesce ~outer:h ~inner:e in
  p "control: Coalesce of the head pair is Op_legal"
    (Sched.equal_op_verdict (Sched.op_legality o op) Sched.Op_legal);
  let oc = Sched.apply [ op ] o in
  let merged_extent = ref None and flattened_writes = ref 0 and flattened_pair = ref None in
  L.walk oc.LL.llc ~on_stmt:(function
    | LL.For_loop { index; to_; _ } when Ir.Indexing.equal_symbol index merged ->
        merged_extent := Some (to_ + 1)
    | LL.Set { tn; idcs; _ }
      when Ir.Tnode.equal tn d
           && Ir.Indexing.Index_vec.equal
                (Ir.Indexing.Index_vec.sub idcs ~pos:2 ~len:2)
                (Ir.Indexing.Index_vec.of_list
                   [ Ir.Indexing.Sub_axis; Ir.Indexing.Iterator merged ]) ->
        Int.incr flattened_writes;
        flattened_pair := Some (Ir.Indexing.Index_vec.get idcs 2, Ir.Indexing.Index_vec.get idcs 3)
    | _ -> ());
  p "control: the merged loop spans every head's columns"
    (Poly.equal !merged_extent (Some (hh * ee)));
  p "control: the writes read the merged index flattened over the pair" (!flattened_writes > 0);
  (* The per-tile index extension [Tensorize] and [Fuse_epilogue] apply to an accumulator's base
     refuses the flattened component this op produced -- extended, it would read as an ordinary
     coordinate -- and extends the merged iterator beside it. *)
  let tile = L.sym () in
  p "control: add_symbol refuses the flattened (Sub_axis) component of a coalesced write"
    (match !flattened_pair with
    | Some (flat, _) -> Option.is_none (Sched.add_symbol flat tile)
    | None -> false);
  p "control: add_symbol extends the merged iterator of a coalesced write by the tile symbol"
    (match !flattened_pair with
    | Some (_, it) ->
        Option.equal Ir.Indexing.equal_axis_index (Sched.add_symbol it tile)
          (Some (Ir.Indexing.affine ~symbols:[ (1, tile); (1, merged) ] ~offset:0))
    | None -> false);
  (* The bitwise premise, from the seeds. At f32 no gfx11 WMMA runs a leg of this file's hand-built
     nests (HIP tensorizes half and bf16 alone), so mixed signs need no sign condition. *)
  let products =
    L.reduction_cells ~out:[| bb; ss; hh; ee |] ~over:[| kk |] (fun o r ->
        seeded seed w ~dims:[| hh; ee; kk |] [| o.(2); o.(3); r.(0) |]
        *. seeded seed x ~dims:[| bb; ss; kk |] [| o.(0); o.(1); r.(0) |])
  in
  p_all "control: every partial sum of every cell is exact in f32" products
    ~f:(Ll_test.exact_partials ~any_sign:true ~sig_bits:(Ir.Ops.significand_bits Ir.Ops.single));
  let run name o = List.hd_exn (L.execute ~name o ~seed:(List.take seed 2) ~read:[ d ]) in
  let want = run "co_plain_run" o in
  check_products "control" products want;
  let got = run "co_merged_run" oc in
  p "control: the coalesced nest computes the uncoalesced one's values bitwise"
    (Array.exists want ~f:(fun v -> Float.(v <> 0.)) && Array.equal Float.equal want got);
  (* A per-head operand reads [h] alone: the composed index cannot stand for it. *)
  let dg = mk ~dims:[| bb; ss; hh; ee |] "co_dg" in
  let llc, h, e = nest ~dst:dg ~extra:(Some (fun ~h -> L.get g [| L.iter h |])) in
  let o =
    L.optimize
      ~requests:[ (w, Materialize); (x, Materialize); (g, Materialize); (dg, Materialize) ]
      ~name:"co_per_head" llc
  in
  let op = fst (Sched.coalesce ~outer:h ~inner:e) in
  p "per-head operand: Coalesce declines because a read does not hold the pair"
    (raises_with ~substring:"does not read" (fun () -> Sched.apply [ op ] o));
  p "per-head operand: the oracle proves it illegal"
    (match Sched.op_legality o op with Sched.Op_illegal _ -> true | _ -> false);
  (* A padded inner axis: the node's dim exceeds the loop's extent, so the inner stride is not the
     inner extent and [ee*h + e] is not the address. *)
  let dp = mk ~dims:[| bb; ss; hh; ee + 2 |] "co_dp" in
  let llc, h, e = nest ~dst:dp ~extra:None in
  let o =
    L.optimize
      ~requests:[ (w, Materialize); (x, Materialize); (dp, Materialize) ]
      ~name:"co_padded" llc
  in
  let op = fst (Sched.coalesce ~outer:h ~inner:e) in
  p "padded inner axis: Coalesce declines on the dims"
    (raises_with ~substring:"padded axis" (fun () -> Sched.apply [ op ] o));
  p "padded inner axis: the oracle proves it illegal"
    (match Sched.op_legality o op with Sched.Op_illegal _ -> true | _ -> false)

(* A pair right after an existing flattened run: [ds[Sub_axis; h; e]] over [[2; hh; ee]] already
   reads [h] as a flattened index over the run, and the merged one would flatten over it too, so the
   view would bound [merged] by [2 * hh * ee] rather than the [hh * ee] it ranges over. *)
let () =
  let hh = 3 and ee = 4 in
  let mk = L.node_factory ~first_id:116700 ~dims:[||] () in
  let ds = mk ~dims:[| 2; hh; ee |] "cr_ds" in
  let h = L.sym () and e = L.sym () in
  let llc =
    L.loop_n h hh (L.loop_n e ee (L.set ds [| Ir.Indexing.Sub_axis; L.iter h; L.iter e |] (L.c 1.)))
  in
  let o = L.optimize ~requests:[ (ds, Materialize) ] ~name:"cr_after_run" llc in
  let op = fst (Sched.coalesce ~outer:h ~inner:e) in
  p "after a flattened run: Coalesce declines because the pair follows a Sub_axis run"
    (raises_with ~substring:"after a flattened (Sub_axis) run" (fun () -> Sched.apply [ op ] o));
  p "after a flattened run: the oracle proves it illegal"
    (match Sched.op_legality o op with Sched.Op_illegal _ -> true | _ -> false)

(* {1 Composition: a coalesced pair under [Split_reduce]}

   The coalesced output [d[Sub_axis; f]] of a reduction [d[h,e] += x[k,h,e]] is split over [k]:
   [Split_reduce] derives the cell of its combine nest from the original cell with the enclosing
   loops renamed to the combine indices. Rebuilt instead from the cell's decomposition, where a
   [Sub_axis] has none, the marker comes back as [Fixed_idx 0]: the combine's write renders the same
   address but reads to the address queries as an ordinary in-bounds coordinate, under which the
   flattened component [f] (extent [hh * ee]) is taken to stay below [ee]. The executed leg runs the
   composition through the default (fissioned, on GPU hardware-mapped) schedules. *)

let () =
  let hh = 3 and ee = 4 and kk = 16 in
  let mk = L.node_factory ~first_id:116600 ~dims:[||] () in
  let x = mk ~dims:[| kk; hh; ee |] "cs_x" and d = mk ~dims:[| hh; ee |] "cs_d" in
  let h = L.sym () and e = L.sym () and k = L.sym () in
  let at = [| L.iter h; L.iter e |] in
  let llc =
    L.seq (L.zero d)
      (L.loop_n h hh
         (L.loop_n e ee
            (L.loop_n k kk
               (L.set d at (L.add (L.get d at) (L.get x [| L.iter k; L.iter h; L.iter e |]))))))
  in
  let seed =
    [
      ( x,
        Array.init
          (kk * hh * ee)
          ~f:(L.cycle_flat ~dims:[| kk; hh; ee |] ~modulus:13 ~offset:(-6.) ~stride:0.5) );
    ]
  in
  let o =
    L.optimize ~requests:[ (x, Materialize); (d, Materialize); (d, Observe) ] ~name:"cs_plain" llc
  in
  let co, _ = Sched.coalesce ~outer:h ~inner:e in
  let sr, _, _, _ = Sched.split_reduce ~axis:k ~target:d ~num_blocks:4 in
  let os = Sched.apply [ co; sr ] o in
  let d_writes = ref [] in
  L.walk os.LL.llc ~on_stmt:(function
    | LL.Set { tn; idcs; _ } when Ir.Tnode.equal tn d -> d_writes := idcs :: !d_writes
    | _ -> ());
  p_all "split-reduce: every write of the coalesced cell, the combine's included, stays flattened"
    !d_writes ~f:(fun idcs ->
      (Ir.Affine.axis_extents ~dims:(Ir.Indexing.Dims.of_array [| hh; ee |]) idcs).(1) = hh * ee);
  (* Fresh buffers are zero, so a dropped zero is invisible from them (gh-ocannl-1625): [d] starts
     off every value the routine leaves in it, and each routine runs twice, so the partials the
     split mints (no host handle to prefill) hold the first run's sums when the second starts. *)
  let d_prefill = Array.init (hh * ee) ~f:(fun c -> Float.of_int (1000 + c)) in
  let run name o transform =
    let ctx, routine =
      Context.link
        (Context.compile_lowered ~kernels_transform:transform (Context.auto ())
           (Context.lowering_as_written ~name o))
    in
    let ctx =
      List.fold ((d, d_prefill) :: seed) ~init:ctx ~f:(fun ctx (tn, vs) ->
          Context.set_values ctx tn vs)
    in
    Exact_sums.get_stored_values (Context.run (Context.run ctx routine) routine) d
  in
  let products =
    L.reduction_cells ~out:[| hh; ee |] ~over:[| kk |] (fun o r ->
        seeded seed x ~dims:[| kk; hh; ee |] [| r.(0); o.(0); o.(1) |])
  in
  p_all "split-reduce: every partial sum of every cell is exact in f32" products
    ~f:(Ll_test.exact_partials ~any_sign:true ~sig_bits:(Ir.Ops.significand_bits Ir.Ops.single));
  let want = run "cs_plain_run" o LL.Scheduled.whole in
  check_products "split-reduce" products want;
  let got =
    run "cs_split_run" os
      (Sched.default_schedule
         ~facts:(Context.backend_facts_of_name backend_name)
         ~limits:(Context.hardware_limits (Context.auto ()))
         ~static_indices:[])
  in
  p
    "split-reduce: the coalesced, split, default-scheduled reduction computes the plain one's \
     values"
    (Array.exists want ~f:(fun v -> Float.(v <> 0.)) && Array.equal Float.equal want got);
  p_all2 "split-reduce: the prefill of the target differs from its result in every cell" d_prefill
    want ~f:(fun a b -> Float.(a <> b))

(* {1 Composition: a coalesced pair under [Stage] and [Privatize]}

   Both insert nests that access the coalesced node itself — [Stage] the source read of its load
   nest, [Privatize] the target's init-load and store-back transfers — and both derive that access
   from the original one, renaming the tile loops' symbols to the nest's fresh ones. A [Sub_axis]
   has no symbols, so the rename keeps it; derived instead by rebuilding each component from its
   affine decomposition, where a [Sub_axis] has none, it comes back as [Fixed_idx 0]: the same
   address, read by the address queries as an ordinary coordinate under which the flattened
   component after it stays below its own axis's dim. After both ops every remaining access of the
   two nodes is one of those derived accesses (the computation reads the tiles), so the structural
   claims below read exactly what the derivation wrote. Every backend runs this leg: non-shared
   [Stage] and [Privatize] are the CPU packing pair. *)

let () =
  let hh = 3 and ee = 4 and kk = 5 in
  let mk = L.node_factory ~first_id:116800 ~dims:[||] () in
  let x = mk ~dims:[| kk; hh; ee |] "cp_x" and d = mk ~dims:[| hh; ee |] "cp_d" in
  let h = L.sym () and e = L.sym () and k = L.sym () in
  let at = [| L.iter h; L.iter e |] in
  let llc =
    L.seq (L.zero d)
      (L.loop_n h hh
         (L.loop_n e ee
            (L.loop_n k kk
               (L.set d at (L.add (L.get d at) (L.get x [| L.iter k; L.iter h; L.iter e |]))))))
  in
  let seed =
    [
      ( x,
        Array.init
          (kk * hh * ee)
          ~f:(L.cycle_flat ~dims:[| kk; hh; ee |] ~modulus:13 ~offset:(-6.) ~stride:0.5) );
    ]
  in
  let o =
    L.optimize ~requests:[ (x, Materialize); (d, Materialize); (d, Observe) ] ~name:"cp_plain" llc
  in
  let co, f = Sched.coalesce ~outer:h ~inner:e in
  let sp, _f_o, f_i = Sched.split ~axis:f ~factor:4 ~outer:LL.Serial ~inner:LL.Serial in
  let stage =
    Sched.Stage
      {
        source = x;
        tile_loops = [ f_i; k ];
        shared = false;
        cooperative = None;
        hoisted = false;
        swizzle = None;
        pad_stride = None;
        pipeline_depth = 1;
        tile_prec = None;
      }
  in
  let os = Sched.apply [ co; sp; stage; Sched.privatize ~accum_prec ~target:d ~over:k ] o in
  let x_reads = ref [] and d_accesses = ref [] in
  L.walk os.LL.llc
    ~on_stmt:(function
      | LL.Set { tn; idcs; _ } when Ir.Tnode.equal tn d -> d_accesses := idcs :: !d_accesses
      | _ -> ())
    ~on_scalar:(function
      | LL.Get (tn, idcs) when Ir.Tnode.equal tn x -> x_reads := idcs :: !x_reads
      | LL.Get (tn, idcs) when Ir.Tnode.equal tn d -> d_accesses := idcs :: !d_accesses
      | _ -> ());
  p_all "stage: the load nest's read of the coalesced source stays flattened" !x_reads
    ~f:(fun idcs ->
      (Ir.Affine.axis_extents ~dims:(Ir.Indexing.Dims.of_array [| kk; hh; ee |]) idcs).(2) = hh * ee);
  p_all "privatize: the transfers' accesses of the coalesced target stay flattened" !d_accesses
    ~f:(fun idcs ->
      (Ir.Affine.axis_extents ~dims:(Ir.Indexing.Dims.of_array [| hh; ee |]) idcs).(1) = hh * ee);
  let products =
    L.reduction_cells ~out:[| hh; ee |] ~over:[| kk |] (fun o r ->
        seeded seed x ~dims:[| kk; hh; ee |] [| r.(0); o.(0); o.(1) |])
  in
  p_all "stage+privatize: every partial sum of every cell is exact in f32" products
    ~f:(Ll_test.exact_partials ~any_sign:true ~sig_bits:(Ir.Ops.significand_bits Ir.Ops.single));
  (* [Privatize] drops [d]'s zero and opens its tile at zero instead; fresh buffers are zero and
     would hide a tile opened from [d] (gh-ocannl-1625), so [d] starts off its every result. *)
  let d_prefill = Array.init (hh * ee) ~f:(fun c -> Float.of_int (1000 + c)) in
  let seed = (d, d_prefill) :: seed in
  let want = List.hd_exn (L.execute ~name:"cp_plain_run" o ~seed ~read:[ d ]) in
  check_products "stage+privatize" products want;
  let got = List.hd_exn (L.execute ~name:"cp_packed_run" os ~seed ~read:[ d ]) in
  p "stage+privatize: the coalesced, packed reduction computes the plain one's values bitwise"
    (Array.exists want ~f:(fun v -> Float.(v <> 0.)) && Array.equal Float.equal want got);
  p_all2 "stage+privatize: the prefill of the target differs from its result in every cell"
    d_prefill want ~f:(fun a b -> Float.(a <> b))

(* {1 The contraction pair: the out projection's [(h, e)] (gh-ocannl-1279)}

   The legs above coalesce an OUTPUT pair. Attention's out projection [d[s,j] += w[j,h,e] *
   x[s,h,e]] contracts over its pair instead: both operands read [(h, e)] as adjacent plain
   iterators and the accumulator reads neither, so [Coalesce] makes the contraction one k loop of
   extent [h*e]. What the tiling needs from the ops on that merged k, pinned on hand-built nests
   before any seed relies on it:

   - [Pad] + [Split] along the merged k with a block that does not divide the head ([e = 5], block
   4, odd [K = 15]): tiles cross head boundaries and the last one runs past [K]; - [Stage] of BOTH
   operands at the k-block loop: each load nest reads its source through the flattened address and
   guards the fringe against the merged extent [K], not against [e]; - [Privatize] over the k-block
   loop, with the pad's iteration mask on the leaf; - an unrelated second reader of the activation,
   in its own nest, keeps reading the source; - [Split_reduce] on the merged k of a small-output
   contraction; - a weight stored [w[h, j, e]] (the pair not adjacent), a per-head-only operand, and
   a padded inner axis each make [Coalesce] decline.

   Inputs are multiples of 1/4 and 1/2, the weight strictly negative and the activation strictly
   positive; the leg derives from them that every order of accumulation is exact in f32, so the
   claims are bitwise. *)

let () =
  let ss = 4 and jj = 6 and hh = 3 and ee = 5 and bk = 4 in
  let kk = hh * ee in
  let mk = L.node_factory ~first_id:127900 ~dims:[||] () in
  let w = mk ~dims:[| jj; hh; ee |] "ck_w" and x = mk ~dims:[| ss; hh; ee |] "ck_x" in
  let d = mk ~dims:[| ss; jj |] "ck_d" and r = mk ~dims:[| ss; hh; ee |] "ck_r" in
  let s = L.sym () and j = L.sym () and h = L.sym () and e = L.sym () in
  let s' = L.sym () and h' = L.sym () and e' = L.sym () in
  let at = [| L.iter s; L.iter j |] in
  let llc =
    L.seq
      (L.seq (L.zero d)
         (L.loop_n s ss
            (L.loop_n j jj
               (L.loop_n h hh
                  (L.loop_n e ee
                     (L.set d at
                        (L.add (L.get d at)
                           (L.mul
                              (L.get w [| L.iter j; L.iter h; L.iter e |])
                              (L.get x [| L.iter s; L.iter h; L.iter e |])))))))))
      (* The unrelated second reader: its own nest over [x], which nothing below schedules. *)
      (L.loop_n s' ss
         (L.loop_n h' hh
            (L.loop_n e' ee
               (L.set r
                  [| L.iter s'; L.iter h'; L.iter e' |]
                  (L.mul (L.c 2.) (L.get x [| L.iter s'; L.iter h'; L.iter e' |]))))))
  in
  let seed =
    [
      ( w,
        Array.init (jj * kk)
          ~f:(L.cycle_flat ~dims:[| jj; hh; ee |] ~modulus:11 ~offset:(-11.) ~stride:0.5) );
      ( x,
        Array.init (ss * kk)
          ~f:(L.cycle_flat ~dims:[| ss; hh; ee |] ~modulus:13 ~offset:1. ~stride:0.25) );
    ]
  in
  let o =
    L.optimize
      ~requests:
        [
          (w, Materialize);
          (x, Materialize);
          (d, Materialize);
          (d, Observe);
          (r, Materialize);
          (r, Observe);
        ]
      ~name:"ck_plain" llc
  in
  let co, f = Sched.coalesce ~outer:h ~inner:e in
  p "contraction: Coalesce of the contraction pair is Op_legal"
    (Sched.equal_op_verdict (Sched.op_legality o co) Sched.Op_legal);
  let oc = Sched.apply [ co ] o in
  p "contraction: the merged k loop spans the whole contraction"
    (Option.exists
       (L.find_loop ~f:(fun site -> Ir.Indexing.equal_symbol site.L.ls_index f) oc.LL.llc)
       ~f:(fun site -> site.L.ls_extent = kk));
  p "contraction: the accumulator's index is untouched by the coalescing"
    (L.count_stmt oc.LL.llc ~f:(function
       | LL.Set { tn; idcs; _ } ->
           Ir.Tnode.equal tn d
           && Ir.Indexing.Index_vec.equal idcs (Ir.Indexing.Index_vec.of_array at)
       | _ -> false)
    > 0);
  let sp, f_o, f_i = Sched.split ~axis:f ~factor:bk ~outer:LL.Serial ~inner:LL.Serial in
  let stage source =
    Sched.Stage
      {
        source;
        tile_loops = [ f_i ];
        shared = false;
        cooperative = None;
        hoisted = false;
        swizzle = None;
        pad_stride = None;
        pipeline_depth = 1;
        tile_prec = None;
      }
  in
  let sched =
    [
      co;
      Sched.Pad { axis = f; to_multiple_of = bk };
      sp;
      stage w;
      stage x;
      Sched.privatize ~accum_prec ~target:d ~over:f_o;
    ]
  in
  let os = Sched.apply sched o in
  (* Every read of the two operands, split by whether it reads the flattened pair: the load nests'
     reads do, the second reader's do not. *)
  let flat_reads = ref [] and plain_x_reads = ref [] in
  L.walk os.LL.llc ~on_scalar:(function
    | LL.Get (tn, idcs) when Ir.Tnode.equal tn w || Ir.Tnode.equal tn x ->
        if Ir.Indexing.Index_vec.exists idcs ~f:(Ir.Indexing.equal_axis_index Ir.Indexing.Sub_axis)
        then flat_reads := (tn, idcs) :: !flat_reads
        else if Ir.Tnode.equal tn x then plain_x_reads := idcs :: !plain_x_reads
    | _ -> ());
  p "contraction: both operands are staged through their flattened address"
    (List.exists !flat_reads ~f:(fun (tn, _) -> Ir.Tnode.equal tn w)
    && List.exists !flat_reads ~f:(fun (tn, _) -> Ir.Tnode.equal tn x));
  p_all "contraction: every staged read spans the merged extent on its flattened axis" !flat_reads
    ~f:(fun (tn, idcs) ->
      let dims = Ir.Tnode.dims_array tn in
      (Ir.Affine.axis_extents ~dims:(Ir.Indexing.Dims.of_array dims) idcs).(2) = kk);
  p "contraction: the unrelated second reader keeps reading the activation axis by axis"
    (List.exists !plain_x_reads ~f:(fun idcs ->
         Ir.Indexing.Index_vec.equal idcs
           (Ir.Indexing.Index_vec.of_list [ L.iter s'; L.iter h'; L.iter e' ])));
  (* [Privatize] drops [d]'s zero and opens its tile at zero instead; fresh buffers are zero and
     would hide a tile opened from [d] (gh-ocannl-1625), so [d] starts off its every result. *)
  let d_prefill = Array.init (ss * jj) ~f:(fun c -> Float.of_int (1000 + c)) in
  let seed = (d, d_prefill) :: seed in
  (* [bk = 4] divides neither [e = 5] nor [K = 15]: tiles cross heads and the last one runs past
     [K]. A fringe guarded against the head's [e] instead of [K] would zero most of every tile,
     which the bitwise claim below catches. *)
  let products =
    L.reduction_cells ~out:[| ss; jj |] ~over:[| hh; ee |] (fun o r ->
        seeded seed w ~dims:[| jj; hh; ee |] [| o.(1); r.(0); r.(1) |]
        *. seeded seed x ~dims:[| ss; hh; ee |] [| o.(0); r.(0); r.(1) |])
  in
  p_all "contraction: every partial sum of every cell is exact in f32" products
    ~f:(Ll_test.exact_partials ~sig_bits:(Ir.Ops.significand_bits Ir.Ops.single));
  let want_d, want_r, got_d, got_r =
    match
      ( L.execute ~name:"ck_plain_run" o ~seed ~read:[ d; r ],
        L.execute ~name:"ck_tiled_run" os ~seed ~read:[ d; r ] )
    with
    | [ wd; wr ], [ gd; gr ] -> (wd, wr, gd, gr)
    | _ -> assert false
  in
  check_products "contraction" products want_d;
  p
    "contraction: the coalesced, padded, staged and privatized contraction computes the plain \
     one's values bitwise"
    ((not (Array.is_empty want_d))
    && Array.for_all want_d ~f:(fun v -> Float.(v <> 0.))
    && Array.equal Float.equal want_d got_d);
  p_all2 "contraction: the prefill of the target differs from its result in every cell" d_prefill
    want_d ~f:(fun a b -> Float.(a <> b));
  p "contraction: the second reader's values are untouched"
    (Array.exists want_r ~f:(fun v -> Float.(v <> 0.)) && Array.equal Float.equal want_r got_r);
  (* Declines: the pair not adjacent in the weight, a per-head-only operand, a padded inner axis. *)
  let declines ~tag ~substring ~w_dims ~w_at ~extra =
    let w' = mk ~dims:w_dims ("ck_w_" ^ tag) and d' = mk ~dims:[| ss; jj |] ("ck_d_" ^ tag) in
    let x' =
      mk ~dims:[| ss; hh; (if String.equal tag "padded" then ee + 2 else ee) |] ("ck_x_" ^ tag)
    in
    let g = mk ~dims:[| hh |] ("ck_g_" ^ tag) in
    let s = L.sym () and j = L.sym () and h = L.sym () and e = L.sym () in
    let at = [| L.iter s; L.iter j |] in
    let prod = L.mul (L.get w' (w_at ~j ~h ~e)) (L.get x' [| L.iter s; L.iter h; L.iter e |]) in
    let prod = if extra then L.mul prod (L.get g [| L.iter h |]) else prod in
    let llc =
      L.loop_n s ss
        (L.loop_n j jj (L.loop_n h hh (L.loop_n e ee (L.set d' at (L.add (L.get d' at) prod)))))
    in
    let o =
      L.optimize
        ~requests:[ (w', Materialize); (d', Materialize); (x', Materialize); (g, Materialize) ]
        ~name:("ck_" ^ tag) llc
    in
    let op = fst (Sched.coalesce ~outer:h ~inner:e) in
    p
      (Printf.sprintf "contraction %s: Coalesce declines" tag)
      (raises_with ~substring (fun () -> Sched.apply [ op ] o));
    p
      (Printf.sprintf "contraction %s: the oracle proves it illegal" tag)
      (match Sched.op_legality o op with Sched.Op_illegal _ -> true | _ -> false)
  in
  let plain_w ~j ~h ~e = [| L.iter j; L.iter h; L.iter e |] in
  declines ~tag:"hje" ~substring:"does not read" ~w_dims:[| hh; jj; ee |]
    ~w_at:(fun ~j ~h ~e -> [| L.iter h; L.iter j; L.iter e |])
    ~extra:false;
  declines ~tag:"per_head" ~substring:"does not read" ~w_dims:[| jj; hh; ee |] ~w_at:plain_w
    ~extra:true;
  declines ~tag:"padded" ~substring:"padded axis" ~w_dims:[| jj; hh; ee |] ~w_at:plain_w
    ~extra:false

(* [Split_reduce] on the merged k of a small-output contraction [d[j] += w[j,h,e] * x[h,e]]: the
   split's legality probe accepts the merged loop, and the coalesced, split, default-scheduled
   reduction computes the plain one's values bitwise on these exact inputs ([Split_reduce]
   reassociates, so bitwise parity is promised on exact fixtures only). *)
let () =
  let jj = 4 and hh = 4 and ee = 32 in
  let mk = L.node_factory ~first_id:127950 ~dims:[||] () in
  let w = mk ~dims:[| jj; hh; ee |] "cks_w" and x = mk ~dims:[| hh; ee |] "cks_x" in
  let d = mk ~dims:[| jj |] "cks_d" in
  let j = L.sym () and h = L.sym () and e = L.sym () in
  let at = [| L.iter j |] in
  let llc =
    L.seq (L.zero d)
      (L.loop_n j jj
         (L.loop_n h hh
            (L.loop_n e ee
               (L.set d at
                  (L.add (L.get d at)
                     (L.mul
                        (L.get w [| L.iter j; L.iter h; L.iter e |])
                        (L.get x [| L.iter h; L.iter e |])))))))
  in
  let seed =
    [
      ( w,
        Array.init
          (jj * hh * ee)
          ~f:(L.cycle_flat ~dims:[| jj; hh; ee |] ~modulus:11 ~offset:(-11.) ~stride:0.5) );
      ( x,
        Array.init (hh * ee)
          ~f:(L.cycle_flat ~dims:[| hh; ee |] ~modulus:13 ~offset:1. ~stride:0.25) );
    ]
  in
  let o =
    L.optimize
      ~requests:[ (w, Materialize); (x, Materialize); (d, Materialize); (d, Observe) ]
      ~name:"cks_plain" llc
  in
  let co, f = Sched.coalesce ~outer:h ~inner:e in
  let oc = Sched.apply [ co ] o in
  let sr, _, _, _ = Sched.split_reduce ~axis:f ~target:d ~num_blocks:4 in
  p "contraction split-reduce: the split of the merged k is Op_legal"
    (Sched.equal_op_verdict (Sched.op_legality oc sr) Sched.Op_legal);
  let os = Sched.apply [ co; sr ] o in
  (* Fresh buffers are zero, so a dropped zero is invisible from them (gh-ocannl-1625): [d] starts
     off every value the routine leaves in it, and each routine runs twice, so the partials the
     split mints (no host handle to prefill) hold the first run's sums when the second starts. *)
  let d_prefill = Array.init jj ~f:(fun c -> Float.of_int (1000 + c)) in
  let run name o transform =
    let ctx, routine =
      Context.link
        (Context.compile_lowered ~kernels_transform:transform (Context.auto ())
           (Context.lowering_as_written ~name o))
    in
    let ctx =
      List.fold ((d, d_prefill) :: seed) ~init:ctx ~f:(fun ctx (tn, vs) ->
          Context.set_values ctx tn vs)
    in
    Exact_sums.get_stored_values (Context.run (Context.run ctx routine) routine) d
  in
  let products =
    L.reduction_cells ~out:[| jj |] ~over:[| hh; ee |] (fun o r ->
        seeded seed w ~dims:[| jj; hh; ee |] [| o.(0); r.(0); r.(1) |]
        *. seeded seed x ~dims:[| hh; ee |] [| r.(0); r.(1) |])
  in
  p_all "contraction split-reduce: every partial sum of every cell is exact in f32" products
    ~f:(Ll_test.exact_partials ~sig_bits:(Ir.Ops.significand_bits Ir.Ops.single));
  let want = run "cks_plain_run" o LL.Scheduled.whole in
  check_products "contraction split-reduce" products want;
  let got =
    run "cks_split_run" os
      (Sched.default_schedule
         ~facts:(Context.backend_facts_of_name backend_name)
         ~limits:(Context.hardware_limits (Context.auto ()))
         ~static_indices:[])
  in
  p
    "contraction split-reduce: the coalesced, split, default-scheduled contraction computes the \
     plain one's values bitwise"
    ((not (Array.is_empty want))
    && Array.for_all want ~f:(fun v -> Float.(v <> 0.))
    && Array.equal Float.equal want got);
  p_all2 "contraction split-reduce: the prefill of the target differs from its result in every cell"
    d_prefill want ~f:(fun a b -> Float.(a <> b))

(* {1 Composition: a coalesced pair under [Fuse_epilogue]}

   The elementwise tail [out[h', e'] = d[h', e'] + b[h', e']] of a coalesced reduction moves into
   the store-back of [d[Sub_axis; f]]: its own pair is coalesced to match and the merged iterator
   replaced by the site's flattened index (gh-ocannl-1306). Every output cell differs from every
   other, so a tail landing on a wrong cell shows. Both plain-write sites are executed -- the
   accumulation nest and the [Privatize] tile store-back -- against the unfused coalesced schedule
   and the uncoalesced program, then a padded tile, whose mask bounds the merged column by the
   pair's product, and a site with two pairs.

   What the relocation cannot express stays refused, by name, never taken for an ordinary per-axis
   site (gh-ocannl-1293). Each refused tail is fusable beside the uncoalesced reduction, so the
   refusal is the flattening's. *)

let fuse d = Sched.Fuse_epilogue { target = d; shared = false }

let fusion_refusal ~what ~target o =
  match Sched.fuse_epilogue_result ~target o with
  | Ok _ ->
      Stdio.eprintf "fuse-epilogue %s: fused (not part of the golden)\n" what;
      None
  | Error why ->
      Stdio.eprintf "fuse-epilogue %s: %s (not part of the golden)\n" what why;
      Some why

let refused_for ~what ~target ~substring o =
  Option.exists (fusion_refusal ~what ~target o) ~f:(String.is_substring ~substring)

let writes_of tn (o : LL.optimized) =
  let writes = ref [] in
  L.walk o.LL.llc ~on_stmt:(function
    | LL.Set { tn = tn'; idcs; _ } when Ir.Tnode.equal tn tn' -> writes := idcs :: !writes
    | _ -> ());
  !writes

let flattened_index idcs =
  Ir.Indexing.Index_vec.exists idcs ~f:(function Ir.Indexing.Sub_axis -> true | _ -> false)

(* Each write of [tn] with the conditions of the [If]s around it. *)
let guarded_writes_of tn (o : LL.optimized) =
  let guards = ref [] and writes = ref [] in
  L.walk o.LL.llc
    ~on_stmt:(function
      | LL.If { cond = cond, _; _ } -> guards := cond :: !guards
      | LL.Set { tn = tn'; idcs; _ } when Ir.Tnode.equal tn tn' ->
          writes := (idcs, !guards) :: !writes
      | _ -> ())
    ~on_exit:(function LL.If _ -> guards := List.tl_exn !guards | _ -> ());
  !writes

(* A reduction [d[at] += x[k, at]] over [dims] and its tail [out[at'] = d[at'] + b[at']]. [?tail]
   replaces the tail's second operand. *)
type reduction_site = {
  r_opt : LL.optimized;
  r_d : Ir.Tnode.t;
  r_out : Ir.Tnode.t;
  r_syms : Ir.Indexing.symbol list;
  r_k : Ir.Indexing.symbol;
  r_tail_syms : Ir.Indexing.symbol list;
  r_seed : (Ir.Tnode.t * float array) list;
  r_x : Ir.Tnode.t;
  r_b : Ir.Tnode.t;
  r_extent : int;  (** Of [r_k]. *)
}

let reduction_site ~first_id ~name ~dims ?tail () =
  let kk = 5 in
  let mk = L.node_factory ~first_id ~dims:[||] () in
  let x_dims = Array.append [| kk |] dims in
  let x = mk ~dims:x_dims (name ^ "_x") and d = mk ~dims (name ^ "_d") in
  let b = mk ~dims (name ^ "_b") and out = mk ~dims (name ^ "_out") in
  let n = Array.fold dims ~init:1 ~f:( * ) in
  let syms = List.init (Array.length dims) ~f:(fun _ -> L.sym ()) in
  let tail_syms = List.init (Array.length dims) ~f:(fun _ -> L.sym ()) in
  let k = L.sym () in
  let at = Array.of_list_map syms ~f:L.iter in
  let at' = Array.of_list_map tail_syms ~f:L.iter in
  let nest syms body =
    List.fold2_exn (List.rev syms)
      (List.rev (Array.to_list dims))
      ~init:body
      ~f:(fun body s n -> L.loop_n s n body)
  in
  let operand, extra =
    match tail with
    | None -> (L.get b at', [])
    | Some f -> f ~mk:(fun dims -> mk ~dims (name ^ "_c")) ~syms:tail_syms
  in
  let llc =
    L.seq
      (L.seq (L.zero d)
         (nest syms
            (L.loop_n k kk
               (L.set d at (L.add (L.get d at) (L.get x (Array.append [| L.iter k |] at)))))))
      (nest tail_syms (L.set out at' (L.add (L.get d at') operand)))
  in
  let r_opt =
    L.optimize
      ~requests:
        (List.concat_map
           (d :: out :: x :: (if Option.is_none tail then [ b ] else extra))
           ~f:Ll_test.stored)
      ~name llc
  in
  let x_f = L.cycle_flat ~dims:x_dims ~modulus:13 ~offset:(-6.) ~stride:0.5 in
  (* The reduction stays below 64 in magnitude, so the operand's steps of 128 separate every cell of
     the output. *)
  let b_f c = Float.of_int (128 * (c + 1)) in
  {
    r_opt;
    r_d = d;
    r_out = out;
    r_syms = syms;
    r_k = k;
    r_tail_syms = tail_syms;
    r_seed =
      [
        (x, Array.init (kk * n) ~f:x_f);
        (b, Array.init n ~f:b_f);
        (d, Array.create ~len:n (-7777.));
        (out, Array.create ~len:n (-9999.));
      ];
    r_x = x;
    r_b = b;
    r_extent = kk;
  }

let run_site ~name site o = List.hd_exn (L.execute ~name o ~seed:site.r_seed ~read:[ site.r_out ])

(* The premise and the reference of one site, then each fused schedule against its unfused one. *)
let check_site ~tag site schedules =
  let dims = Ir.Tnode.dims_array site.r_d and kk = site.r_extent in
  let products =
    L.reduction_cells ~out:dims
      ~over:[| kk + 1 |]
      (fun o r ->
        if r.(0) < kk then
          seeded site.r_seed site.r_x ~dims:(Array.append [| kk |] dims) (Array.append r o)
        else seeded site.r_seed site.r_b ~dims o)
  in
  p_all
    (tag ^ ": every partial sum of every output cell is exact in f32")
    products
    ~f:(Ll_test.exact_partials ~any_sign:true ~sig_bits:(Ir.Ops.significand_bits Ir.Ops.single));
  let want = run_site ~name:(tag ^ "_plain") site site.r_opt in
  check_products tag products want;
  p
    (tag ^ ": no two output cells are equal")
    (not (List.contains_dup (Array.to_list want) ~compare:Float.compare));
  List.iteri schedules ~f:(fun i (what, sched) ->
      let label s = Printf.sprintf "%s: the %s's %s" tag what s in
      let unfused = Sched.apply sched site.r_opt in
      match Sched.apply_classified (sched @ [ fuse site.r_d ]) site.r_opt with
      | Error why -> p (label ("tail fuses: " ^ Ir.Schedule_outcome.detail_of_cause why)) false
      | Ok fused ->
          p_none (label "fusion leaves no loop of the tail's own nest") site.r_tail_syms
            ~f:(fun s -> L.binds_loop s fused.LL.llc);
          p_all ~min:1
            (label "relocated write stays flattened")
            (writes_of site.r_out fused) ~f:flattened_index;
          let name s = Printf.sprintf "%s_%s_%d" tag s i in
          p_all2
            (label "unfused schedule computes the uncoalesced program's values")
            (run_site ~name:(name "unfused") site unfused)
            want ~f:Float.equal;
          p_all2
            (label "fused schedule computes the uncoalesced program's values")
            (run_site ~name:(name "fused") site fused)
            want ~f:Float.equal)

let () =
  let site = reduction_site ~first_id:129300 ~name:"cf" ~dims:[| 3; 4 |] () in
  let h, e = match site.r_syms with [ h; e ] -> (h, e) | _ -> assert false in
  let co, m = Sched.coalesce ~outer:h ~inner:e in
  let priv = Sched.privatize ~accum_prec ~target:site.r_d ~over:site.r_k in
  p "fuse-epilogue: the uncoalesced reduction's tail fuses"
    (Option.is_none (Sched.fuse_epilogue_witness ~target:site.r_d site.r_opt));
  (* The merged extent 12 under blocks of 8: the pad's mask is [column < 12], and the last block
     over-covers the pair. *)
  let split, _, tile = Sched.split ~axis:m ~factor:8 ~outer:LL.Serial ~inner:LL.Serial in
  let padded =
    [
      co;
      Sched.Pad { axis = m; to_multiple_of = 8 };
      split;
      Sched.Swap { outer = tile; inner = site.r_k };
      priv;
    ]
  in
  p_all ~min:1 "fuse-epilogue: the padded tile's store-back is masked, by the pair's product"
    (guarded_writes_of site.r_d (Sched.apply padded site.r_opt))
    ~f:(fun (idcs, guards) ->
      flattened_index idcs
      && List.exists guards ~f:(function
        | LL.Binop (Ir.Ops.Cmplt, (LL.Embed_index idx, _), (LL.Constant bound, _)) ->
            Ir.Indexing.equal_axis_index idx (Ir.Indexing.Index_vec.get idcs 1)
            && Float.equal bound 12.
        | _ -> false));
  check_site ~tag:"cf" site
    [
      ("coalesced accumulation nest", [ co ]);
      ("coalesced Privatize store-back", [ co; priv ]);
      ("padded coalesced tile", padded);
    ]

let () =
  let site = reduction_site ~first_id:130600 ~name:"cf2" ~dims:[| 2; 3; 2; 4 |] () in
  match site.r_syms with
  | [ a; b; c; d ] ->
      let co1, _ = Sched.coalesce ~outer:a ~inner:b in
      let co2, _ = Sched.coalesce ~outer:c ~inner:d in
      check_site ~tag:"cf2" site [ ("site with two coalesced pairs", [ co1; co2 ]) ]
  | _ -> assert false

(* The tails a flattened site refuses, each fusing beside the uncoalesced reduction. *)
let () =
  let hh = 3 and ee = 4 in
  let operand dims idcs ~mk ~syms =
    let h, e = match syms with [ h; e ] -> (h, e) | _ -> assert false in
    let tn = mk dims in
    (L.get tn (idcs h e), [ tn ])
  in
  let one_alone = "does not read" and wrong_dims = "not the loop extents" in
  let cases =
    [
      ("a per-head operand", one_alone, operand [| hh |] (fun h _ -> [| L.iter h |]));
      ("a per-column operand", one_alone, operand [| ee |] (fun _ e -> [| L.iter e |]));
      ( "an operand holding the pair swapped",
        one_alone,
        operand [| ee; hh |] (fun h e -> [| L.iter e; L.iter h |]) );
      ( "an operand holding the pair apart",
        one_alone,
        operand [| hh; 2; ee |] (fun h e -> [| L.iter h; L.fixed 1; L.iter e |]) );
      ( "an operand reading the pair strided",
        one_alone,
        operand [| hh; 2 * ee |] (fun h e -> [| L.iter h; L.aff [ (2, e) ] 0 |]) );
      ( "an operand reading the pair at an offset",
        one_alone,
        operand [| hh; ee + 1 |] (fun h e -> [| L.iter h; L.aff [ (1, e) ] 1 |]) );
      ( "an operand padded on the inner axis",
        wrong_dims,
        operand [| hh; ee + 1 |] (fun h e -> [| L.iter h; L.iter e |]) );
      ( "an operand reading the pair after a flattened run",
        "right after a flattened (Sub_axis) run",
        operand [| 2; hh; ee |] (fun h e -> [| Ir.Indexing.Sub_axis; L.iter h; L.iter e |]) );
      ( "the head used as a value",
        "an index expression",
        fun ~mk:_ ~syms -> (L.embed (List.hd_exn syms), []) );
    ]
  in
  List.iteri cases ~f:(fun i (what, substring, tail) ->
      let site =
        reduction_site
          ~first_id:(130700 + (10 * i))
          ~name:(Printf.sprintf "cfr%d" i) ~dims:[| hh; ee |] ~tail ()
      in
      let h, e = match site.r_syms with [ h; e ] -> (h, e) | _ -> assert false in
      let co, _ = Sched.coalesce ~outer:h ~inner:e in
      let target = site.r_d in
      p
        (Printf.sprintf "tail refusal: %s fuses beside the uncoalesced reduction" what)
        (Option.is_none (fusion_refusal ~what:(what ^ ", uncoalesced") ~target site.r_opt));
      let o = Sched.apply [ co ] site.r_opt in
      p
        (Printf.sprintf "tail refusal: %s is refused at the coalesced one, by its access" what)
        (refused_for ~what ~target ~substring o
        && refused_for ~what ~target ~substring:"flatten like the store-back" o));
  (* A tail whose own nest was coalesced no longer ranges over the output's axes. *)
  let site = reduction_site ~first_id:130900 ~name:"cfr_both" ~dims:[| hh; ee |] () in
  let coalesce syms =
    match syms with [ h; e ] -> fst (Sched.coalesce ~outer:h ~inner:e) | _ -> assert false
  in
  p "tail refusal: a tail already coalesced itself is refused, by its depth"
    (refused_for ~what:"coalesced tail" ~target:site.r_d ~substring:"nest's depth"
       (Sched.apply [ coalesce site.r_syms; coalesce site.r_tail_syms ] site.r_opt))

(* The sites a tail is refused at. Each program is written flattened: the record comes from a plain
   twin over the same nodes, and the site's own statement replaces the reduction. The pair at the
   head of the table is the control the others differ from. *)
let () =
  let site_case ~first_id ~name ~dims ?(tweak = fun ~frag:_ o -> o) store =
    let mk = L.node_factory ~first_id ~dims () in
    let d = mk (name ^ "_d") and out = mk (name ^ "_out") in
    let n = Array.fold dims ~init:1 ~f:( * ) in
    let x = mk ~dims:[| 2 * n |] (name ^ "_x") and frag = mk ~dims:[| n |] (name ^ "_frag") in
    let nest body =
      let syms = List.init (Array.length dims) ~f:(fun _ -> L.sym ()) in
      List.fold2_exn (List.rev syms)
        (List.rev (Array.to_list dims))
        ~init:(body (Array.of_list_map syms ~f:L.iter))
        ~f:(fun body s n -> L.loop_n s n body)
    in
    let tail () = nest (fun at -> L.set out at (L.add (L.get d at) (L.c 1.))) in
    let twin =
      L.seq
        (L.seq
           (nest (fun at ->
                L.set d at (L.add (L.get x [| L.fixed 0 |]) (L.get frag [| L.fixed 0 |]))))
           (L.set frag [| L.fixed 0 |] (L.c 0.)))
        (tail ())
    in
    let o =
      L.optimize
        ~requests:(List.concat_map [ d; out; x; frag ] ~f:Ll_test.stored)
        ~name:(name ^ "_twin") twin
    in
    (tweak ~frag { o with LL.llc = L.seq (store ~d ~x ~frag) (tail ()) }, d)
  in
  let sub = Ir.Indexing.Sub_axis in
  let plain ?bound ~extent idcs ~d ~x ~frag:_ =
    let m = L.sym () in
    let store = L.set d (idcs m) (L.get x [| L.iter m |]) in
    L.loop_n m extent
      (match bound with None -> store | Some n -> L.if_idx (L.lt (L.embed m) (L.ic n)) store)
  in
  let pair m = [| sub; L.iter m |] in
  let as_fragment ~frag o =
    { o with LL.simdgroup_fragments = Set.add o.LL.simdgroup_fragments frag }
  in
  let fragment idcs ~d ~x:_ ~frag =
    let m = L.sym () and lane = L.sym () in
    L.loop ~axis:LL.Workgroup ~upto:0 lane
      (L.loop_n m 12 (L.set d (idcs m) (L.get frag [| L.iter m |])))
  in
  let whole_k ~batch ~d ~x ~frag:_ =
    let lane = L.sym () in
    let i = L.sym () and j = L.sym () and k = L.sym () in
    let at = [| batch; L.fixed 0; L.fixed 0; L.fixed 0 |] in
    let cell = [| L.fixed 0; L.fixed 0; L.iter i; L.iter j |] in
    let fallback =
      L.loop_n i 2
        (L.loop_n j 2 (L.loop_n k 2 (L.set d cell (L.add (L.get d cell) (L.get x [| L.iter k |])))))
    in
    L.loop ~axis:LL.Workgroup ~upto:0 lane
      (L.tile_mma ~lane ~d:(d, at) ~a:(x, [| L.fixed 0 |]) ~b:(x, [| L.fixed 0 |]) fallback)
  in
  let accepted =
    [
      ("a flattened pair", [| 3; 4 |], None, plain ~extent:12 pair);
      ( "a pair over-covered under a mask at its product",
        [| 3; 4 |],
        None,
        plain ~extent:16 ~bound:12 pair );
      ("an unflattened fragment", [| 12 |], Some as_fragment, fragment (fun m -> [| L.iter m |]));
      ("an unflattened whole-K block", [| 1; 1; 2; 2 |], None, whole_k ~batch:(L.fixed 0));
    ]
  and refused =
    let uncovered = "do not cover the output space bijectively" in
    let not_a_pair = "not a pair of adjacent axes" and plain_only = "only a plain write site" in
    [
      ( "a run of three axes",
        [| 2; 3; 4 |],
        None,
        not_a_pair,
        plain ~extent:24 (fun m -> [| sub; sub; L.iter m |]) );
      ( "a trailing run",
        [| 12; 1 |],
        None,
        not_a_pair,
        plain ~extent:12 (fun m -> [| L.iter m; sub |]) );
      ( "a Concat after a run",
        [| 3; 4 |],
        None,
        uncovered,
        plain ~extent:12 (fun m -> [| sub; Ir.Indexing.Concat [ m ] |]) );
      ("a pair the loop covers in part", [| 3; 4 |], None, uncovered, plain ~extent:8 pair);
      ("a pair over-covered without a mask", [| 3; 4 |], None, uncovered, plain ~extent:16 pair);
      ( "a pair masked at the inner axis's dim",
        [| 3; 4 |],
        None,
        "guarded writes of the reduction output",
        plain ~extent:16 ~bound:4 pair );
      ( "a loop shared by the pair and another axis",
        [| 12; 3; 4 |],
        None,
        "more than one axis",
        plain ~extent:12 (fun m -> [| L.iter m; sub; L.iter m |]) );
      ("a flattened fragment", [| 3; 4 |], Some as_fragment, plain_only, fragment pair);
      ("a flattened whole-K block", [| 1; 1; 2; 2 |], None, plain_only, whole_k ~batch:sub);
    ]
  in
  List.iteri accepted ~f:(fun i (what, dims, tweak, store) ->
      let o, target =
        site_case ~first_id:(131000 + (10 * i)) ~name:(Printf.sprintf "cfa%d" i) ~dims ?tweak store
      in
      p
        (Printf.sprintf "site: %s takes the tail" what)
        (Option.is_none (fusion_refusal ~what ~target o)));
  List.iteri refused ~f:(fun i (what, dims, tweak, substring, store) ->
      let o, target =
        site_case ~first_id:(131100 + (10 * i)) ~name:(Printf.sprintf "cfs%d" i) ~dims ?tweak store
      in
      p
        (Printf.sprintf "site: %s is refused, by name" what)
        (refused_for ~what ~target ~substring o))

(* {1 The real projection site} *)

let named name (comp : Asgns.comp) : Asgns.comp =
  { comp with asgns = Asgns.Block_comment (name, comp.asgns) }

let capture fwd =
  let captured = ref None in
  let _ctx, _r =
    Context.compile
      ~lowered_transform:(fun opt ->
        captured := Some opt;
        [ opt ])
      (Context.auto ()) fwd Ir.Indexing.Empty
  in
  Option.value_exn ~here:[%here] !captured

let run_with fwd tensor transform =
  let ctx, routine =
    Context.compile
      ~requests:[ (tensor.Tensor.value, Materialize); (tensor.Tensor.value, Observe) ]
      ~lowered_transform:(fun o -> [ transform o ])
      (Context.auto ()) fwd Ir.Indexing.Empty
  in
  Context.get_values (Context.run ctx routine) tensor.Tensor.value

let bb = 2
and ss = 64
and hh = 4
and ee = 32
and kk = 16

let x_f =
  Ll_test.operand ~b:[] ~o:[ bb; ss; kk ] ~i:[]
    (Ll_test.cycle ~dims:[| bb; ss; kk |] ~modulus:13 ~offset:0. ~stride:0.25)

let w_f =
  Ll_test.operand ~b:[] ~o:[ hh; ee; kk ] ~i:[]
    (Ll_test.cycle ~dims:[| hh; ee; kk |] ~modulus:11 ~offset:(-5.) ~stride:0.5)

let x () = NTDSL.init ~l:"co_x" ~prec:Ir.Ops.single ~o:[ bb; ss; kk ] ~f:x_f ()
let w () = NTDSL.init ~l:"co_w" ~prec:Ir.Ops.single ~o:[ hh; ee; kk ] ~f:w_f ()

(* The bitwise premise of the projection legs below (the serial reference against every seed, here
   and over the folded zero), from [x] and [w]'s init functions. At f32 no gfx11 WMMA runs them --
   HIP tensorizes half and bf16 alone -- so the weight's mixed signs need no sign condition. *)
let projection_products =
  Ll_test.reduction_cells ~out:[| bb; ss; hh; ee |] ~over:[| kk |] (fun o r ->
      x_f [| o.(0); o.(1); r.(0) |] *. w_f [| o.(2); o.(3); r.(0) |])

let () =
  p_all "projection: every partial sum of every cell is exact in f32" projection_products
    ~f:(Ll_test.exact_partials ~any_sign:true ~sig_bits:(Ir.Ops.significand_bits Ir.Ops.single))

(* The gpt2 q/k/v projection's own layout: [d[b,s,h,e] += x[b,s,k] * w[h,e,k]]. *)
let projection () =
  let xv = x () and wv = w () in
  let%op out = xv +* "bsk;hjk=>bshj" wv in
  out

let blocktile p = p.Autotune.sk_gpu && not p.Autotune.sk_mma

let () =
  let reference = projection () in
  let ref_fwd = named "co_ref" (Train.forward reference) in
  let want = run_with ref_fwd reference Fn.id in
  check_products "projection" projection_products want;
  p "projection: the serial reference is not all zeros"
    (Array.exists want ~f:(fun v -> Float.(v <> 0.)));
  let cand = projection () in
  let fwd = named "co_sched" (Train.forward cand) in
  let opt = capture fwd in
  let prefix = Autotune.coalesce_prefix ~layout:Coalesce_columns opt in
  p "projection: the coalesced layout's prefix applies" (Option.is_some prefix);
  let prefix = Option.value ~default:[] prefix in
  p "projection: the prefix expands the zeroing, coalesces its pair, then the site's"
    (match prefix with
    | [ Sched.Expand_zero _; Sched.Coalesce _; Sched.Coalesce _ ] -> true
    | _ -> false);
  p_all "projection: every Coalesce of the prefix is Op_legal" (Sched.schedule_legality opt prefix)
    ~f:(fun (op, v) ->
      match op with Sched.Coalesce _ -> Sched.equal_op_verdict v Sched.Op_legal | _ -> true);
  let prepared = Sched.apply prefix opt in
  let site = Autotune.detect_matmul prepared.LL.llc in
  p "projection: the coalesced site's column role spans every head's columns"
    (Option.exists site ~f:(fun site -> site.Autotune.m_nj = hh * ee));
  Option.iter site ~f:(fun site ->
      p_empty "projection: no interior batch loop is left among the coalesced site's batch loops"
        ~over:(site.Autotune.m_bo @ site.Autotune.m_bi)
        site.Autotune.m_bi);
  p "projection: the prefix alone computes the serial reference bitwise"
    (Array.equal Float.equal want (run_with fwd cand (fun o -> Sched.apply prefix o)));
  (* The branch's seeds: synthetic no-limits keep the enumeration machine-independent. *)
  let limits = Ir.Backend_intf.no_hardware_limits in
  let seeds = Autotune.coalesced_seed_params ~is_gpu:true ~is_cpu:false ~limits opt in
  p "projection: the coalesced branch offers seeds" (not (List.is_empty seeds));
  p_all "projection: every coalesced seed is a scalar blocktile seed stamped coalesced" seeds
    ~f:(fun q ->
      Poly.equal q.Autotune.sk_coalesce (Some Autotune.Coalesce_columns)
      && blocktile q && not q.Autotune.sk_epilogue);
  p_exists "projection: some coalesced seed's column tile is wider than one head" seeds ~f:(fun q ->
      q.Autotune.sk_bn > ee);
  p_empty "projection: the coalesced branch offers nothing off GPU" ~over:seeds
    (Autotune.coalesced_seed_params ~is_gpu:false ~is_cpu:true ~limits opt);
  let canon = SC.canonicalize opt in
  let schedules =
    List.map seeds ~f:(fun q ->
        (q, Ir.Schedule.or_raise_transform (Autotune.sketch_schedule ~accum_prec ~p:q opt)))
  in
  p_all
    "projection: every coalesced schedule constructs, validates and launches the merged column \
     blocks on .x"
    schedules ~f:(fun (q, sched) ->
      match Sched.apply sched opt with
      | o -> (
          match LL.validate_parallel (Ll_test.sealed o).LL.optimize_ctx.placements o.LL.llc with
          | () -> (LL.launch_dims o.LL.llc).LL.grid.(0) = hh * ee / q.Autotune.sk_bn
          | exception exn ->
              Stdio.eprintf "validate_parallel FAILED: %s\n" (Exn.to_string exn);
              false)
      | exception exn ->
          Stdio.eprintf "schedule FAILED: %s\n" (Exn.to_string exn);
          false);
  (* The persisted form names the merged loop structurally: replaying the saved schedule against the
     canonical form rebuilds code with the same digest. *)
  p_all "projection: every coalesced schedule survives the cache's structural round trip" schedules
    ~f:(fun (_, sched) ->
      let saved, _ = Sched.or_raise_transform (SC.to_saved (SC.base_registry canon) sched) in
      let replayed, _ = Sched.or_raise_transform (SC.of_saved canon saved) in
      List.exists saved ~f:(function SC.Coalesce _ -> true | _ -> false)
      && String.equal
           (SC.digest (SC.canonicalize (Sched.apply sched opt)))
           (SC.digest (SC.canonicalize (Sched.apply replayed opt))));
  Stdio.eprintf "schedule_coalesce: backend %s, %d coalesced seed(s): %s (not part of the golden)\n"
    backend_name (List.length seeds)
    (String.concat ~sep:", "
       (List.map seeds ~f:(fun q ->
            Printf.sprintf "%dx%dx%d/%dx%d%s" q.Autotune.sk_bm q.Autotune.sk_bn q.Autotune.sk_bk
              q.Autotune.sk_tm q.Autotune.sk_tn
              (if q.Autotune.sk_batch_grid then " bgrid" else ""))));
  p_all "projection: every coalesced seed executes to the serial reference bitwise" schedules
    ~f:(fun (q, _) ->
      match
        run_with fwd cand (fun o ->
            Sched.apply
              (Ir.Schedule.or_raise_transform (Autotune.sketch_schedule ~accum_prec ~p:q o))
              o)
      with
      | got -> Array.equal Float.equal got want
      | exception exn ->
          Stdio.eprintf "coalesced seed FAILED: %s\n" (Exn.to_string exn);
          false)

(* {1 The projection's elementwise tail (gh-ocannl-1306)}

   [relu (z + b)] over the materialized projection [z], [b] a per-column bias of the pair's own
   layout. Left a nest of its own, the tail cannot follow the merged chain, so the branch offers its
   fused twins alone; each must construct, validate, absorb the tail, survive the cache's round trip
   and execute to the serial reference bitwise. The seeds are the ones a search enumerates
   ([Autotune.search_seeding]), executed under the device's own limits. *)

let is_columns q = Poly.equal q.Autotune.sk_coalesce (Some Autotune.Coalesce_columns)

let columns_seeds ?(capabilities = Ir.Backend_intf.no_codegen_capabilities)
    ?(limits = Ir.Backend_intf.no_hardware_limits) opt =
  (Autotune.search_seeding ~capabilities ~is_gpu:true ~is_cpu:false ~limits ~static_indices:[] opt)
    .Autotune.ss_whole |> List.filter ~f:is_columns

let family_seeds opt =
  Autotune.sketch_seed_params ~is_gpu:true ~is_cpu:false ~limits:Ir.Backend_intf.no_hardware_limits
    opt

type tailed = {
  t_y : Tensor.t;
  t_fwd : string -> Asgns.comp;  (** Under a routine name of its own per compile. *)
  t_x : Ir.Tnode.t;
  t_z : Ir.Tnode.t;
  t_want : float array Lazy.t;
      (** The serial run's [y], held to its premise; for a per-column bias only. *)
}

let tailed ~tag ~bb ~ss ~hh ~ee ~kk ?(per_head = false) ?(consumer = false) () =
  let cycle dims = Ll_test.cycle ~dims in
  let x_f =
    L.operand ~b:[] ~o:[ bb; ss; kk ] ~i:[]
      (cycle [| bb; ss; kk |] ~modulus:13 ~offset:0. ~stride:0.25)
  and w_f =
    L.operand ~b:[] ~o:[ hh; ee; kk ] ~i:[]
      (cycle [| hh; ee; kk |] ~modulus:11 ~offset:(-5.) ~stride:0.5)
  in
  let b_dims = if per_head then [ hh ] else [ hh; ee ] in
  (* The modulus exceeds the columns, so every column has a bias of its own. *)
  let b_f =
    L.operand ~b:[] ~o:b_dims ~i:[]
      (cycle (Array.of_list b_dims) ~modulus:131 ~offset:(-8.) ~stride:0.125)
  in
  let operands tag =
    ( NTDSL.init ~l:(tag ^ "_x") ~prec:Ir.Ops.single ~o:[ bb; ss; kk ] ~f:x_f (),
      NTDSL.init ~l:(tag ^ "_w") ~prec:Ir.Ops.single ~o:[ hh; ee; kk ] ~f:w_f (),
      NTDSL.init ~l:(tag ^ "_b") ~prec:Ir.Ops.single ~o:b_dims ~f:b_f () )
  in
  let xv, wv, bv = operands tag in
  let materialized t = Tensor.with_forward_requests [ (t.Tensor.value, Materialize) ] t in
  let%op z = xv +* "bsk;hjk=>bshj" wv in
  let z = materialized z in
  let y =
    if per_head then
      let%op y = relu (z +++ "bshj; h => bshj" bv) in
      y
    else
      let%op y = relu (z + bv) in
      y
  in
  let y = materialized y in
  let result =
    if consumer then
      let%op v = y *. 2 in
      materialized v
    else y
  in
  let forward = Train.forward result in
  let t_fwd run = named (tag ^ "_" ^ run) forward in
  let t_want =
    lazy
      (let products =
         L.reduction_cells ~out:[| bb; ss; hh; ee |]
           ~over:[| kk + 1 |]
           (fun o r ->
             if r.(0) < kk then x_f [| o.(0); o.(1); r.(0) |] *. w_f [| o.(2); o.(3); r.(0) |]
             else b_f [| o.(2); o.(3) |])
       in
       p_all
         (tag ^ ": every partial sum of every pre-activation cell is exact in f32")
         products
         ~f:
           (Ll_test.exact_partials ~any_sign:true ~sig_bits:(Ir.Ops.significand_bits Ir.Ops.single));
       let pre =
         let xv, wv, bv = operands (tag ^ "_pre") in
         let%op pre = xv +* "bsk;hjk=>bshj" wv + bv in
         pre
       in
       check_products tag products (run_with (named (tag ^ "_pre") (Train.forward pre)) pre Fn.id);
       let want = run_with (t_fwd "ref") y Fn.id in
       p_all2
         (tag ^ ": the reference is the relu of the premise's host sums")
         want
         (Array.of_list
            (List.map products ~f:(fun terms ->
                 Float.max 0. (List.sum (module Float) terms ~f:Fn.id))))
         ~f:Float.equal;
       p
         (tag ^ ": the relu discriminates: the reference has positive and zero cells")
         (Array.exists want ~f:(fun v -> Float.(v > 0.))
         && Array.exists want ~f:(fun v -> Float.(v = 0.)));
       want)
  in
  { t_y = y; t_fwd; t_x = xv.Tensor.value; t_z = z.Tensor.value; t_want }

let columns_schedule opt q =
  Sched.or_raise_transform (Autotune.sketch_schedule ~accum_prec ~p:q opt)

(* Every seed of [seeds], built on [opt]: valid, with the tail's writes inside the contraction's
   nest, at the flattened site. *)
let check_tail_structure ~tag ~t opt seeds =
  let y = t.t_y.Tensor.value in
  let writes_y stmt =
    let found = ref false in
    L.walk stmt ~on_stmt:(function
      | LL.Set { tn; _ } when Ir.Tnode.equal tn y -> found := true
      | _ -> ());
    !found
  and reads_operand stmt =
    let found = ref false in
    L.walk stmt ~on_scalar:(function
      | LL.Get (tn, _) when Ir.Tnode.equal tn t.t_x -> found := true
      | _ -> ());
    !found
  in
  let tops_writing (o : LL.optimized) = List.filter (LL.flat_lines [ o.LL.llc ]) ~f:writes_y in
  p_all ~min:1 (tag ^ ": before the fusion the tail is a nest without the contraction")
    (tops_writing opt) ~f:(fun stmt -> not (reads_operand stmt));
  p_all ~min:1 (tag ^ ": every columns seed is a fused scalar blocktile") seeds ~f:(fun q ->
      blocktile q && q.Autotune.sk_epilogue);
  p_all ~min:1 (tag ^ ": every columns seed validates and absorbs the tail at its flattened site")
    seeds ~f:(fun q ->
      match Sched.apply (columns_schedule opt q) opt with
      | o -> (
          let writes = writes_of t.t_y.Tensor.value o in
          match LL.validate_parallel (L.sealed o).LL.optimize_ctx.placements o.LL.llc with
          | () ->
              (not (List.is_empty writes))
              && List.for_all (tops_writing o) ~f:reads_operand
              && List.for_all writes ~f:flattened_index
          | exception exn ->
              Stdio.eprintf "%s: %s: validate_parallel FAILED: %s\n" tag
                (Autotune.sketch_params_label q) (Exn.to_string exn);
              false)
      | exception exn ->
          Stdio.eprintf "%s: %s: schedule FAILED: %s\n" tag (Autotune.sketch_params_label q)
            (Exn.to_string exn);
          false)

let device_columns_seeds opt =
  let ctx = Context.auto () in
  columns_seeds
    ~capabilities:(Context.codegen_capabilities ctx)
    ~limits:(Context.hardware_limits ctx) opt

let tail_leg ~tag ~bb ~ss ~hh ~ee ~kk =
  let t = tailed ~tag ~bb ~ss ~hh ~ee ~kk () in
  let want = Lazy.force t.t_want in
  let opt = capture (t.t_fwd "fwd") in
  let seeds = columns_seeds opt in
  check_tail_structure ~tag ~t opt seeds;
  p_exists (tag ^ ": some fused seed's column tile is wider than one head") seeds ~f:(fun q ->
      q.Autotune.sk_bn > ee);
  let canon = SC.canonicalize opt in
  p_all ~min:1 (tag ^ ": every fused seed survives the cache's structural round trip") seeds
    ~f:(fun q ->
      let sched = columns_schedule opt q in
      let saved, _ = Sched.or_raise_transform (SC.to_saved (SC.base_registry canon) sched) in
      let replayed, _ = Sched.or_raise_transform (SC.of_saved canon saved) in
      let digest s = SC.digest (SC.canonicalize (Sched.apply s opt)) in
      String.equal (digest sched) (digest replayed));
  let prefix = Option.value_exn (Autotune.coalesce_prefix ~layout:Coalesce_columns opt) in
  p
    (tag ^ ": the coalesced schedule with its tail unfused computes the serial reference bitwise")
    (Array.equal Float.equal want
       (run_with (t.t_fwd "unfused") t.t_y (fun o -> Sched.apply prefix o)));
  let device = device_columns_seeds opt in
  Stdio.eprintf "%s: backend %s, %d fused columns seed(s): %s (not part of the golden)\n" tag
    backend_name (List.length device)
    (String.concat ~sep:", " (List.map device ~f:Autotune.sketch_params_label));
  p_all ~min:1
    (tag ^ ": every fused seed executes to the serial reference bitwise")
    (List.mapi device ~f:(fun i q -> (Printf.sprintf "seed_%d" i, q)))
    ~f:(fun (run, q) ->
      match run_with (t.t_fwd run) t.t_y (fun o -> Sched.apply (columns_schedule o q) o) with
      | got -> Array.equal Float.equal got want
      | exception exn ->
          Stdio.eprintf "%s: fused seed %s FAILED: %s\n" tag (Autotune.sketch_params_label q)
            (Exn.to_string exn);
          false);
  (t, opt)

let () =
  let _, opt = tail_leg ~tag:"cot" ~bb:2 ~ss:64 ~hh:4 ~ee:32 ~kk:16 in
  (* The model admits the new leaves over a seeded incumbent alone, which only CUDA and HIP start
     from (gh-ocannl-3209); the seeded default itself never proposes them. *)
  let limits = Ir.Backend_intf.no_hardware_limits in
  let is_new q = is_columns q && q.Autotune.sk_epilogue in
  p_none ~min:1 "tail: the untuned candidates hold no fused columns seed"
    (match Autotune.seeded_candidates_judged ~limits ~min_reduction:1 ~rank_coalesced:true opt with
    | Ok seeds -> seeds
    | Error why ->
        Stdio.eprintf "tail: untuned candidates refused: %s\n" why;
        [])
    ~f:is_new;
  let walk ~rank_coalesced ~seeding =
    let judged = ref [] in
    let admit q =
      let admitted = Autotune.model_admits ~coalesced:rank_coalesced ~seeding q in
      judged := (q, admitted) :: !judged;
      admitted
    in
    ignore
      (Autotune.model_family_search ~admit ~coalesced:true
         ~capabilities:Ir.Backend_intf.no_codegen_capabilities ~is_gpu:true ~is_cpu:false ~limits
         ~static_indices:[] ~peak_flops:None ~peak_memory_bandwidth:None
         ~score:(fun _ -> None)
         ~incumbent:Float.infinity opt);
    List.partition_tf !judged ~f:(fun (q, _) -> is_new q)
  in
  (* Each backend's own incumbent, from the function [model_default] reads it with. *)
  List.iter
    Ir.Backend_intf.
      [ ("CUDA", cuda_facts, true); ("HIP", hip_facts, true); ("Metal", metal_facts, false) ]
    ~f:(fun (backend, facts, seeded) ->
      let seeding = Autotune.model_seeding ~facts ~limits in
      p
        (Printf.sprintf "tail: the model %s from a seeded incumbent on %s"
           (if seeded then "starts" else "does not start")
           backend)
        (Bool.equal seeded (Option.is_some seeding));
      let fresh, rest = walk ~rank_coalesced:true ~seeding in
      if seeded then
        p_all ~min:1
          (Printf.sprintf "tail: on %s, the model's walk admits every fused columns seed" backend)
          fresh ~f:snd
      else
        p_none ~min:1
          (Printf.sprintf "tail: on %s, the model's walk admits no fused columns seed" backend)
          fresh ~f:snd;
      p_exists
        (Printf.sprintf "tail: on %s, the model's walk admits the family's leaves" backend)
        rest ~f:snd);
  let fresh, _ = walk ~rank_coalesced:false ~seeding:(Some ()) in
  p_none ~min:1 "tail: where the model does not rank coalesced layouts, it admits no fused one"
    fresh ~f:snd

(* Rows, columns and reduction all pad: the store-back's mask bounds the merged column by 30. *)
let () = ignore (tail_leg ~tag:"cot_odd" ~bb:2 ~ss:20 ~hh:3 ~ee:10 ~kk:12)

(* What still leaves the branch empty beside a tail: an operand reading one symbol of the pair, for
   which the tail does not fuse, and a companion of the uncoalesced axes, which cannot follow the
   merged chain though the tail beside it fuses. *)
let () =
  let tags = [ ("cot_head", true, false); ("cot_consumer", false, true) ] in
  List.iter tags ~f:(fun (tag, per_head, consumer) ->
      let t = tailed ~tag ~bb:2 ~ss:64 ~hh:4 ~ee:32 ~kk:16 ~per_head ~consumer () in
      let opt = capture (t.t_fwd "fwd") in
      let prefix = Autotune.coalesce_prefix ~layout:Coalesce_columns opt in
      p (tag ^ ": the site's own pair still coalesces") (Option.is_some prefix);
      let prepared = Sched.apply (Option.value prefix ~default:[]) opt in
      let why = Sched.fuse_epilogue_witness ~target:t.t_z prepared in
      Stdio.eprintf "%s: %s (not part of the golden)\n" tag (Option.value why ~default:"fuses");
      p
        (Printf.sprintf "%s: the tail %s at the coalesced site" tag
           (if per_head then "does not fuse" else "fuses"))
        (Bool.equal per_head (Option.is_some why));
      let family = family_seeds opt in
      p_exists (tag ^ ": the ordinary family still covers the tail") family ~f:blocktile;
      p_empty (tag ^ ": the columns branch offers nothing") ~over:family (columns_seeds opt))

(* {1 A fission segment's site}

   In a routine that fissions, the projection's [Zero_out] lands in a [`Zeros] segment of its own
   and the site's segment is unzeroed: the per-segment seeds the real step searches see the site's
   own [Coalesce] alone. A row reduction of the materialized projection is the cross-nest edge that
   cuts the routine. *)

let () =
  let cand =
    let xv = x () and wv = w () in
    let%op z = xv +* "bsk;hjk=>bshj" wv in
    let z = Tensor.with_forward_requests [ (z.Tensor.value, Materialize) ] z in
    let%op y = z ++ "bshj=>bs" in
    y
  in
  let opt = capture (named "co_fission" (Train.forward cand)) in
  let limits = Ir.Backend_intf.no_hardware_limits in
  (* The search's own segment enumeration (GPU presets: unannotated neighbours coalesce back into
     one kernel, so an empty preset would never cut). *)
  let segments =
    Sched.fission_scheduled ~promote_locals:true
      ~preset:(Sched.default_gpu ~min_parallel:1 ~limits)
      ~zero_sched:(Sched.zero_expansion ~limits) ~static_indices:[] opt
  in
  p "fission: the routine fissions" (List.length segments > 1);
  p_exists
    "fission: the site's unzeroed segment coalesces by its own Coalesce alone, and seeds the branch"
    segments ~f:(fun (kind, pre, _, _) ->
      match (kind, Autotune.coalesce_prefix ~layout:Coalesce_columns pre) with
      | `Normal, Some [ Sched.Coalesce _ ] ->
          not
            (List.is_empty (Autotune.coalesced_seed_params ~is_gpu:true ~is_cpu:false ~limits pre))
      | _ -> false)

(* {1 The folded zero of a GPU fission segment}

   The search's segmentation folds a reduction's covering zero, expanded per cell, into the
   reduction's own segment (gh-ocannl-1175): the q/k/v segment the real step searches carries the
   zero nest beside the site. The prefix coalesces that nest's pair too, so it takes the merged
   chain's geometry as a companion; left uncoalesced it would refute the branch on companion
   coverage. *)

let () =
  let cand =
    let xv = x () and wv = w () in
    let%op z = xv +* "bsk;hjk=>bshj" wv in
    let z = Tensor.with_forward_requests [ (z.Tensor.value, Materialize) ] z in
    z
  in
  let opt = capture (named "co_folded" (Train.forward cand)) in
  let n = bb * ss * hh * ee in
  let seed = [ (cand.Tensor.value, Array.create ~len:n (-999.)) ] in
  let want =
    List.hd_exn (L.execute ~name:"co_folded_materialized" opt ~seed ~read:[ cand.Tensor.value ])
  in
  let limits = Ir.Backend_intf.no_hardware_limits in
  let segments =
    Sched.fission_scheduled ~fold_zeros:true
      ~keep_mapping:(Sched.mapping_probe (Sched.default_gpu ~limits))
      ~preset:(Sched.default_gpu ~limits) ~zero_sched:(Sched.zero_expansion ~limits)
      ~static_indices:[] opt
  in
  let folded =
    List.find_map segments ~f:(fun (kind, pre, _, _) ->
        match (kind, Autotune.coalesce_prefix ~layout:Coalesce_columns pre) with
        | `Normal, Some [ Sched.Coalesce _; Sched.Coalesce _ ] -> Some pre
        | _ -> None)
  in
  p "folded: the segment's zero nest and site both coalesce" (Option.is_some folded);
  Option.iter folded ~f:(fun pre ->
      let seeds = Autotune.coalesced_seed_params ~is_gpu:true ~is_cpu:false ~limits pre in
      let apply sched = Sched.apply sched pre in
      p_exists "folded: the branch seeds a column tile wider than one head" seeds ~f:(fun q ->
          q.Autotune.sk_bn > ee);
      p_all "folded: every coalesced schedule constructs and validates" seeds ~f:(fun q ->
          match
            apply (Ir.Schedule.or_raise_transform (Autotune.sketch_schedule ~accum_prec ~p:q pre))
          with
          | o -> (
              match LL.validate_parallel (Ll_test.sealed o).LL.optimize_ctx.placements o.LL.llc with
              | () -> true
              | exception exn ->
                  Stdio.eprintf "folded validate_parallel FAILED: %s\n" (Exn.to_string exn);
                  false)
          | exception exn ->
              Stdio.eprintf "folded schedule FAILED: %s\n" (Exn.to_string exn);
              false);
      p_alli "folded: every coalesced seed executes to the materialized run" seeds ~f:(fun i q ->
          let o =
            apply (Ir.Schedule.or_raise_transform (Autotune.sketch_schedule ~accum_prec ~p:q pre))
          in
          let got =
            List.hd_exn
              (L.execute
                 ~name:("co_folded_seed_" ^ Int.to_string i)
                 o ~seed ~read:[ cand.Tensor.value ])
          in
          Array.equal Float.equal got want))

(* The same segment with the projection's tail in it, the form a step's search meets
   (gh-ocannl-1306): the zero nest, the site and the tail are one kernel. *)
let () =
  let t = tailed ~tag:"cot_folded" ~bb:2 ~ss:20 ~hh:3 ~ee:10 ~kk:12 () in
  let want = Lazy.force t.t_want in
  let opt = capture (t.t_fwd "fwd") in
  let limits = Ir.Backend_intf.no_hardware_limits in
  let segments =
    Sched.fission_scheduled ~fold_zeros:true
      ~keep_mapping:(Sched.mapping_probe (Sched.default_gpu ~limits))
      ~preset:(Sched.default_gpu ~limits) ~zero_sched:(Sched.zero_expansion ~limits)
      ~static_indices:[] opt
  in
  let y = t.t_y.Tensor.value in
  let segment =
    List.find_map segments ~f:(fun (kind, pre, _, _) ->
        match (kind, Autotune.coalesce_prefix ~layout:Coalesce_columns pre) with
        | `Normal, Some [ Sched.Coalesce _; Sched.Coalesce _ ]
          when not (List.is_empty (writes_of y pre)) ->
            Some pre
        | _ -> None)
  in
  p "cot_folded: one segment holds the zero nest, the site and the tail" (Option.is_some segment);
  Option.iter segment ~f:(fun pre ->
      check_tail_structure ~tag:"cot_folded" ~t pre (columns_seeds pre);
      let seed = [ (y, Array.create ~len:(Array.length want) (-999.)) ] in
      p_alli ~min:1 "cot_folded: every fused seed executes to the serial reference bitwise"
        (device_columns_seeds pre) ~f:(fun i q ->
          let got =
            List.hd_exn
              (L.execute
                 ~name:("cot_folded_seed_" ^ Int.to_string i)
                 (Sched.apply (columns_schedule pre q) pre)
                 ~seed ~read:[ y ])
          in
          Array.equal Float.equal got want))

(* {1 The contraction layout on the real out projection (gh-ocannl-1279)}

   [{ w_o } * attn] with the weight's two input axes [(h, e)] lowers to [d[b,s,j] += w[j,h,e] *
   x[b,s,h,e]]: a contraction nest, [m_ko = [h]] and [m_k = e]. The contraction layout's prefix is
   [Coalesce (h, e)] alone (the output coordinates, and so the zeroing, are untouched); the prepared
   code re-detects as one k of extent [h * e] with every output role unchanged, and the branch
   enumerates the GPU scalar blocktile family over it. Each seed must construct, validate, keep both
   staged loads on the flattened source address bounded by the merged extent, survive the cache's
   structural round trip and, on GPU backends, execute to the serial reference bitwise. *)

let out_proj_w ~jj ~hh ~ee =
  Ll_test.operand ~b:[] ~o:[ jj ] ~i:[ hh; ee ]
    (Ll_test.cycle ~dims:[| jj; hh; ee |] ~modulus:11 ~offset:(-11.) ~stride:0.5)

let out_proj_att ~bb ~ss ~hh ~ee =
  Ll_test.operand ~b:[ bb; ss ] ~o:[ hh; ee ] ~i:[]
    (Ll_test.cycle ~dims:[| bb; ss; hh; ee |] ~modulus:13 ~offset:1. ~stride:0.25)

let out_proj ~tag ~bb ~ss ~jj ~hh ~ee () =
  let w =
    NTDSL.init ~l:(tag ^ "_w") ~prec:Ir.Ops.single ~o:[ jj ] ~i:[ hh; ee ]
      ~f:(out_proj_w ~jj ~hh ~ee) ()
  in
  let att =
    NTDSL.init ~l:(tag ^ "_att") ~prec:Ir.Ops.single ~b:[ bb; ss ] ~o:[ hh; ee ]
      ~f:(out_proj_att ~bb ~ss ~hh ~ee) ()
  in
  let%op out = w * att in
  (out, w, att)

let contraction_seeds ?capabilities ?(limits = Ir.Backend_intf.no_hardware_limits) opt =
  Autotune.coalesced_seed_params ?capabilities ~is_gpu:true ~is_cpu:false ~limits opt
  |> List.filter ~f:(fun q ->
      Poly.equal q.Autotune.sk_coalesce (Some Autotune.Coalesce_contraction))

(* One out-projection leg; returns the captured lowering, the contraction seeds under no limits, and
   those under the device's limits (the executed ones on GPU), for the caller's K-menu claims. *)
let contraction_leg ~tag ~bb ~ss ~jj ~hh ~ee =
  let kk = hh * ee in
  (* Inputs: the weight strictly negative and the activation strictly positive, every product a
     small multiple of 1/8, so no cell is zero, and every partial sum, in any association, is exact
     in f32 -- derived here from the init functions. *)
  let products =
    Ll_test.reduction_cells ~out:[| bb; ss; jj |] ~over:[| hh; ee |] (fun o r ->
        out_proj_w ~jj ~hh ~ee [| o.(2); r.(0); r.(1) |]
        *. out_proj_att ~bb ~ss ~hh ~ee [| o.(0); o.(1); r.(0); r.(1) |])
  in
  p_all
    (tag ^ ": every partial sum of every cell is exact in f32")
    products
    ~f:(Ll_test.exact_partials ~sig_bits:(Ir.Ops.significand_bits Ir.Ops.single));
  let reference, _, _ = out_proj ~tag:(tag ^ "_ref") ~bb ~ss ~jj ~hh ~ee () in
  let want = run_with (named (tag ^ "_ref") (Train.forward reference)) reference Fn.id in
  check_products tag products want;
  p
    (tag ^ ": no cell of the serial reference is zero")
    ((not (Array.is_empty want)) && Array.for_all want ~f:(fun v -> Float.(v <> 0.)));
  let cand, w, att = out_proj ~tag ~bb ~ss ~jj ~hh ~ee () in
  let fwd = named (tag ^ "_sched") (Train.forward cand) in
  let opt = capture fwd in
  p
    (tag ^ ": the columns layout has no interior batch loop to merge here")
    (Option.is_none (Autotune.coalesce_prefix ~layout:Coalesce_columns opt));
  let prefix = Autotune.coalesce_prefix ~layout:Coalesce_contraction opt in
  p
    (tag ^ ": the contraction prefix is the one Coalesce of the contraction pair")
    (match prefix with Some [ Sched.Coalesce _ ] -> true | _ -> false);
  let prefix = Option.value ~default:[] prefix in
  p_all (tag ^ ": the contraction prefix is Op_legal") (Sched.schedule_legality opt prefix)
    ~f:(fun (_, v) -> Sched.equal_op_verdict v Sched.Op_legal);
  let before = Autotune.detect_matmul opt.LL.llc in
  let prepared = Sched.apply prefix opt in
  let site = Autotune.detect_matmul prepared.LL.llc in
  p
    (tag ^ ": the coalesced site contracts over one k of the pair's product, every output role kept")
    (match (before, site) with
    | Some b, Some s ->
        s.Autotune.m_nk = kk
        (* The pair left [m_ko]: what remains is the original outer contraction loops minus the head
           loop the merge consumed. *)
        && (match List.rev b.Autotune.m_ko with
          | (_, nh) :: rest ->
              nh = hh
              && List.equal
                   (fun (x, n) (y, n') -> Ir.Indexing.equal_symbol x y && n = n')
                   (List.rev rest) s.Autotune.m_ko
          | [] -> false)
        && b.Autotune.m_ni = s.Autotune.m_ni && b.Autotune.m_nj = s.Autotune.m_nj
        && s.Autotune.m_nj = jj
        && List.length b.Autotune.m_bo = List.length s.Autotune.m_bo
    | _ -> false);
  p
    (tag ^ ": the prefix alone computes the serial reference bitwise")
    (Array.equal Float.equal want (run_with fwd cand (fun o -> Sched.apply prefix o)));
  let seeds = contraction_seeds opt in
  p (tag ^ ": the contraction branch offers seeds") (not (List.is_empty seeds));
  p_all (tag ^ ": every contraction seed is an unfused scalar blocktile seed") seeds ~f:(fun q ->
      blocktile q && not q.Autotune.sk_epilogue);
  let canon = SC.canonicalize opt in
  let schedules =
    List.map seeds ~f:(fun q ->
        (q, Ir.Schedule.or_raise_transform (Autotune.sketch_schedule ~accum_prec ~p:q opt)))
  in
  p_all (tag ^ ": every contraction schedule constructs and validates") schedules
    ~f:(fun (_, sched) ->
      match Sched.apply sched opt with
      | o -> (
          match LL.validate_parallel (Ll_test.sealed o).LL.optimize_ctx.placements o.LL.llc with
          | () -> true
          | exception exn ->
              Stdio.eprintf "%s validate_parallel FAILED: %s\n" tag (Exn.to_string exn);
              false)
      | exception exn ->
          Stdio.eprintf "%s schedule FAILED: %s\n" tag (Exn.to_string exn);
          false);
  (* After the pipeline every read of either operand is a staged load's: each reads the source
     through the flattened address, bounded by the merged extent (the edge guards' source). *)
  p_all
    (tag ^ ": every contraction schedule loads both operands through the flattened address over K")
    schedules ~f:(fun (_, sched) ->
      match Sched.apply sched opt with
      | o ->
          let reads = ref [] in
          L.walk o.LL.llc ~on_scalar:(function
            | LL.Get (tn, idcs)
              when Ir.Tnode.equal tn w.Tensor.value || Ir.Tnode.equal tn att.Tensor.value ->
                reads := (tn, idcs) :: !reads
            | _ -> ());
          let flat_ok tn =
            let mine = List.filter !reads ~f:(fun (t, _) -> Ir.Tnode.equal t tn) in
            (not (List.is_empty mine))
            && List.for_all mine ~f:(fun (t, idcs) ->
                let dims = Ir.Tnode.dims_array t in
                let n = Ir.Indexing.Index_vec.length idcs in
                n = Array.length dims
                && Ir.Indexing.equal_axis_index
                     (Ir.Indexing.Index_vec.get idcs (n - 2))
                     Ir.Indexing.Sub_axis
                && (Ir.Affine.axis_extents ~dims:(Ir.Indexing.Dims.of_array dims) idcs).(n - 1) = kk)
          in
          flat_ok w.Tensor.value && flat_ok att.Tensor.value
      | exception _ -> false);
  p_all (tag ^ ": every contraction schedule survives the cache's structural round trip") schedules
    ~f:(fun (_, sched) ->
      let saved, _ = Sched.or_raise_transform (SC.to_saved (SC.base_registry canon) sched) in
      let replayed, _ = Sched.or_raise_transform (SC.of_saved canon saved) in
      List.exists saved ~f:(function SC.Coalesce _ -> true | _ -> false)
      && String.equal
           (SC.digest (SC.canonicalize (Sched.apply sched opt)))
           (SC.digest (SC.canonicalize (Sched.apply replayed opt))));
  Stdio.eprintf "%s: backend %s, %d contraction seed(s): %s (not part of the golden)\n" tag
    backend_name (List.length seeds)
    (String.concat ~sep:", " (List.map seeds ~f:Autotune.sketch_params_label));
  (* Executed under the device's own limits: a seed the synthetic no-limits enumeration admits but
     this device's workgroup memory does not (32x32x256 in f32) is refuted there, not run. *)
  let device_seeds =
    if on_gpu then contraction_seeds ~limits:(Context.hardware_limits (Context.auto ())) opt
    else seeds
  in
  Stdio.eprintf
    "%s: %d contraction seed(s) under this device's limits: %s (not part of the golden)\n" tag
    (List.length device_seeds)
    (String.concat ~sep:", " (List.map device_seeds ~f:Autotune.sketch_params_label));
  p_all
    (tag ^ ": every contraction seed this device admits executes to the serial reference bitwise")
    device_seeds ~f:(fun q ->
      match
        run_with fwd cand (fun o ->
            Sched.apply
              (Ir.Schedule.or_raise_transform (Autotune.sketch_schedule ~accum_prec ~p:q o))
              o)
      with
      | got -> Array.equal Float.equal got want
      | exception exn ->
          Stdio.eprintf "%s contraction seed FAILED: %s\n" tag (Exn.to_string exn);
          false);
  (opt, seeds, device_seeds)

(* The K menu (gh-ocannl-1279). gpt2_mini's heads, h = 8 and e = 32: K = 256, so the deepest depth
   tiles the whole merged contraction in one k-block, and every menu depth divides K. Under Metal's
   32 KiB threadgroup limit the 16x16x256 tile (32 KiB of f32 operand tiles) is admitted exactly at
   the limit and the 32x32x256 one (64 KiB) is refuted by the workgroup-memory floor. *)
let () =
  let kk = 8 * 32 in
  let opt, seeds, device_seeds = contraction_leg ~tag:"ck_proj" ~bb:2 ~ss:64 ~jj:64 ~hh:8 ~ee:32 in
  let geom (bm, bn, bk) q =
    q.Autotune.sk_bm = bm && q.Autotune.sk_bn = bn && q.Autotune.sk_bk = bk
  in
  p_exists "ck_proj: a contraction seed tiles the whole merged k (bk = K = 256)" seeds ~f:(fun q ->
      q.Autotune.sk_bk = kk);
  p_all "ck_proj: no contraction seed's k-tile is shallower than one head" seeds ~f:(fun q ->
      q.Autotune.sk_bk >= 32);
  p_exists "ck_proj: the menu reaches below 256 too" seeds ~f:(fun q -> q.Autotune.sk_bk < kk);
  let metal_like =
    { Ir.Backend_intf.no_hardware_limits with max_workgroup_memory_bytes = Some 32768 }
  in
  let limited = contraction_seeds ~limits:metal_like opt in
  p_exists "ck_proj: 32 KiB of workgroup memory admits the 16x16x256 tile, exactly at the limit"
    limited
    ~f:(geom (16, 16, 256));
  p_none "ck_proj: 32 KiB of workgroup memory refutes the 32x32x256 tile" limited
    ~f:(geom (32, 32, 256));
  p_exists "ck_proj: no-limits enumeration offers the 32x32x256 tile the floor refutes" seeds
    ~f:(geom (32, 32, 256));
  (* Every GPU this runs on admits at least 32 KiB (Metal exactly that), and cc admits the full
     no-limits scalar menu, so the headline tile is among the seeds executed above. *)
  p_exists "ck_proj: this device admits, and so executed, the 16x16x256 tile" device_seeds
    ~f:(geom (16, 16, 256));
  (* gh-ocannl-1459: the 64x64 block of 4x4 register tiles (256 threads), the shape CUDA's
     uncoalesced winner uses. Its two f32 operand tiles need 512 bytes per unit of depth: 32 KiB at
     depth 64, so CUDA's 48 KiB admits depths 64 and 32 and refutes 128, and Metal's 32 KiB admits
     64 exactly at the limit. The row role is [s] (the batch [b] is a batch loop), so [s = 64] makes
     the 64-row block divide it: on a 32-row site it pads 2x and the pad-waste judgment excludes
     it. *)
  let is_64x64 q = q.Autotune.sk_bm = 64 && q.Autotune.sk_bn = 64 in
  p_exists "ck_proj: the menu offers a 64x64 block of 4x4 register tiles" seeds ~f:(fun q ->
      is_64x64 q && q.Autotune.sk_tm = 4 && q.Autotune.sk_tn = 4);
  let cuda_like =
    { Ir.Backend_intf.no_hardware_limits with max_workgroup_memory_bytes = Some 49152 }
  in
  let cuda_seeds = contraction_seeds ~limits:cuda_like opt in
  p_exists "ck_proj: 48 KiB of workgroup memory admits the 64x64x64 tile" cuda_seeds
    ~f:(geom (64, 64, 64));
  p_none "ck_proj: 48 KiB of workgroup memory refutes the 64x64x128 tile" cuda_seeds
    ~f:(geom (64, 64, 128));
  p_exists "ck_proj: no-limits enumeration offers the 64x64x128 tile the 48 KiB floor refutes" seeds
    ~f:(geom (64, 64, 128));
  p_exists "ck_proj: 32 KiB of workgroup memory admits the 64x64x64 tile, exactly at the limit"
    limited
    ~f:(geom (64, 64, 64));
  let thread_cap n =
    contraction_seeds
      ~limits:{ Ir.Backend_intf.no_hardware_limits with max_threads_per_workgroup = Some n }
      opt
  in
  p_exists "ck_proj: a 256-thread cap admits the 64x64 block" (thread_cap 256) ~f:is_64x64;
  p_none "ck_proj: a 255-thread cap refutes the 64x64 block" (thread_cap 255) ~f:is_64x64;
  p_exists "ck_proj: this device admits, and so executed, a 64x64 tile" device_seeds ~f:is_64x64

(* An odd K: h = 3 heads of e = 20, K = 60. A depth whose half already covers K would only pad, so
   the menu offers 64 and 32: a 32-deep tile crosses a head boundary in every block and pads the
   last one, a 64-deep one is a single block padding K by four. *)
let () =
  let _opt, seeds, _ = contraction_leg ~tag:"ck_odd" ~bb:2 ~ss:16 ~jj:32 ~hh:3 ~ee:20 in
  p_all "ck_odd: no contraction seed's k-tile is deeper than one padded block of K" seeds
    ~f:(fun q -> q.Autotune.sk_bk <= 64);
  p_exists "ck_odd: a contraction seed's k-tile crosses heads (32 does not divide e = 20)" seeds
    ~f:(fun q -> q.Autotune.sk_bk = 32);
  p_exists "ck_odd: a contraction seed pads the merged k (64 does not divide K = 60)" seeds
    ~f:(fun q -> q.Autotune.sk_bk = 64)

(* A weight storing the pair apart ([w[h, j, e]]): the contraction prefix declines, so the branch
   offers no contraction seed, while the ordinary family still seeds the site. *)
let () =
  let bb = 2 and ss = 16 and jj = 32 and hh = 4 and ee = 16 in
  let w =
    NTDSL.init ~l:"ck_hje_w" ~prec:Ir.Ops.single ~o:[ hh; jj; ee ]
      ~f:(Ll_test.cycle ~dims:[| hh; jj; ee |] ~modulus:11 ~offset:(-11.) ~stride:0.5)
      ()
  in
  let att =
    NTDSL.init ~l:"ck_hje_att" ~prec:Ir.Ops.single ~o:[ bb; ss; hh; ee ]
      ~f:(Ll_test.cycle ~dims:[| bb; ss; hh; ee |] ~modulus:13 ~offset:1. ~stride:0.25)
      ()
  in
  let%op out = att +* "bshe;hje=>bsj" w in
  let opt = capture (named "ck_hje" (Train.forward out)) in
  p "ck_hje: the site is a multi-axis contraction"
    (Option.exists (Autotune.detect_matmul opt.LL.llc) ~f:(fun s ->
         not (List.is_empty s.Autotune.m_ko)));
  p "ck_hje: the contraction prefix declines on the weight storing the pair apart"
    (Option.is_none (Autotune.coalesce_prefix ~layout:Coalesce_contraction opt));
  let family =
    Autotune.sketch_seed_params ~is_gpu:true ~is_cpu:false
      ~limits:Ir.Backend_intf.no_hardware_limits opt
  in
  p_exists "ck_hje: the ordinary family still seeds the site" family ~f:blocktile;
  p_empty "ck_hje: the branch offers no contraction seed" ~over:family (contraction_seeds opt)

(* {1 Tensorized contraction seeds (gh-ocannl-1459)}

   The contraction layout flattens only the operands, and the staged tensorized pipeline stages both
   of them before [Tensorize]: the micro-kernel reads dense cooperative tiles, and the accumulator
   is the site's own, so the [Sub_axis] decline never fires. The layout's mma menu is a staged K
   menu (no unstaged geometry), here on [h = 4] heads of [e = 16], K = 64: the merged k admits
   depths 64 and 32, both crossing a head boundary, where the uncoalesced site's tiles stop at one
   head.

   Inputs are small integers (the weight in {-3, -2, -1}, the activation in {1, 2, 3}), so every
   product has one sign; [tensorized_leg] derives its bitwise premise at f16, tf32 and f32 from
   these init functions, so the candidates must match the serial reference bitwise at either
   precision. *)

let int_out_proj_w ~jj ~hh ~ee =
  Ll_test.operand ~b:[] ~o:[ jj ] ~i:[ hh; ee ]
    (Ll_test.cycle ~dims:[| jj; hh; ee |] ~modulus:3 ~offset:(-3.) ~stride:1.)

let int_out_proj_att ~bb ~ss ~hh ~ee =
  Ll_test.operand ~b:[ bb; ss ] ~o:[ hh; ee ] ~i:[]
    (Ll_test.cycle ~dims:[| bb; ss; hh; ee |] ~modulus:3 ~offset:1. ~stride:1.)

let int_out_proj ~tag ~prec ~bb ~ss ~jj ~hh ~ee () =
  let w =
    NTDSL.init ~l:(tag ^ "_w") ~prec ~o:[ jj ] ~i:[ hh; ee ] ~f:(int_out_proj_w ~jj ~hh ~ee) ()
  in
  let att =
    NTDSL.init ~l:(tag ^ "_att") ~prec ~b:[ bb; ss ] ~o:[ hh; ee ]
      ~f:(int_out_proj_att ~bb ~ss ~hh ~ee)
      ()
  in
  let%op out = w * att in
  (out, w, att)

let tensorized_contraction_seeds ?capabilities ~limits opt =
  contraction_seeds ?capabilities ~limits opt |> List.filter ~f:(fun q -> q.Autotune.sk_mma)

(* A synthetic f32 8x8x8 tile on a 32-wide simdgroup: tensorized structure on every host. *)
let synthetic_f32_tile = Ll_test.f32_mma_limits

(* Structure, machine-independent: a synthetic f32 8x8x8 tile on a 32-wide simdgroup. *)
let () =
  let tag = "ckt" and bb = 2 and ss = 32 and jj = 64 and hh = 4 and ee = 16 in
  let cand, w, att = int_out_proj ~tag ~prec:Ir.Ops.single ~bb ~ss ~jj ~hh ~ee () in
  let opt = capture (named (tag ^ "_sched") (Train.forward cand)) in
  let synthetic = synthetic_f32_tile in
  let seeds = tensorized_contraction_seeds ~limits:synthetic opt in
  p_all ~min:1 "ckt: every tensorized contraction seed is staged" seeds ~f:(fun q ->
      q.Autotune.sk_bk > 0);
  p_exists "ckt: a tensorized contraction seed's k-tile crosses heads (bk > e = 16)" seeds
    ~f:(fun q -> q.Autotune.sk_bk > ee);
  p_none "ckt: no tensorized contraction seed is deeper than the merged K = 64" seeds ~f:(fun q ->
      q.Autotune.sk_bk > hh * ee);
  let uncoalesced =
    Autotune.sketch_seed_params ~is_gpu:true ~is_cpu:false ~limits:synthetic opt
    |> List.filter ~f:(fun q -> q.Autotune.sk_mma && q.Autotune.sk_bk > 0)
  in
  p_all ~min:1 "ckt: the uncoalesced family's staged tensorized tiles stay within one head"
    uncoalesced ~f:(fun q -> q.Autotune.sk_bk <= ee);
  let applied =
    List.map seeds ~f:(fun q ->
        match
          Sched.apply
            (Ir.Schedule.or_raise_transform (Autotune.sketch_schedule ~accum_prec ~p:q opt))
            opt
        with
        | o -> (
            match LL.validate_parallel (Ll_test.sealed o).LL.optimize_ctx.placements o.LL.llc with
            | () -> Some o
            | exception exn ->
                Stdio.eprintf "%s validate_parallel FAILED: %s\n" tag (Exn.to_string exn);
                None)
        | exception exn ->
            Stdio.eprintf "%s schedule FAILED: %s\n" tag (Exn.to_string exn);
            None)
  in
  p_all ~min:1 "ckt: every tensorized contraction schedule constructs and validates" applied
    ~f:Option.is_some;
  (* Staging is what makes the operands dense: the only reads of either source are the staged loads,
     through the flattened address over K. *)
  p_all ~min:1
    "ckt: every tensorized contraction schedule loads both operands through the flattened address"
    (List.filter_opt applied) ~f:(fun o ->
      let reads = ref [] in
      L.walk o.LL.llc ~on_scalar:(function
        | LL.Get (tn, idcs)
          when Ir.Tnode.equal tn w.Tensor.value || Ir.Tnode.equal tn att.Tensor.value ->
            reads := (tn, idcs) :: !reads
        | _ -> ());
      let flat_ok tn =
        let mine = List.filter !reads ~f:(fun (t, _) -> Ir.Tnode.equal t tn) in
        (not (List.is_empty mine))
        && List.for_all mine ~f:(fun (t, idcs) ->
            let n = Ir.Indexing.Index_vec.length idcs in
            Ir.Indexing.equal_axis_index
              (Ir.Indexing.Index_vec.get idcs (n - 2))
              Ir.Indexing.Sub_axis
            && (Ir.Affine.axis_extents ~dims:(Lazy.force t.Ir.Tnode.dims) idcs).(n - 1) = hh * ee)
      in
      flat_ok w.Tensor.value && flat_ok att.Tensor.value);
  (* The boundary the menu keeps: the unstaged full-K form would read the flattened operands in
     place, and [Tensorize] declines that. *)
  p "ckt: the unstaged form behind the contraction prefix is declined by Tensorize on Sub_axis"
    (match seeds with
    | [] -> false
    | q :: _ -> (
        let unstaged = { q with Autotune.sk_bk = 0; sk_bm = 16; sk_swizzle = None; sk_depth = 1 } in
        match
          Sched.apply
            (Ir.Schedule.or_raise_transform (Autotune.sketch_schedule ~accum_prec ~p:unstaged opt))
            opt
        with
        | _ -> false
        | exception exn -> String.is_substring (Exn.to_string exn) ~substring:"Sub_axis"))

(* Executed on the device, at f32 (CUDA under [tf32_matmuls], scoped to the leg; Metal natively) and
   at f16. The gate is the seeder's own capability judgment for the site's precisions under the
   device's limits, never the seed list under test: where the device advertises the tile, an absent
   tensorized contraction seed is a failed claim. Each seed must match the serial reference bitwise
   and render tensorized per its routine's mma census, so a scalar fallback cannot pass as one. *)
let tensorized_leg ~tag ~prec =
  let bb = 2 and ss = 32 and jj = 64 and hh = 4 and ee = 16 in
  (* The bitwise premise, from the init functions: one sign, and every partial sum, in any
     association, exact at f16's 11 significant bits -- so at tf32's and f32's too. *)
  let products =
    Ll_test.reduction_cells ~out:[| bb; ss; jj |] ~over:[| hh; ee |] (fun o r ->
        int_out_proj_w ~jj ~hh ~ee [| o.(2); r.(0); r.(1) |]
        *. int_out_proj_att ~bb ~ss ~hh ~ee [| o.(0); o.(1); r.(0); r.(1) |])
  in
  p_all
    (tag ^ ": every partial sum of every cell is exact in f16, so in tf32 and f32")
    products
    ~f:(Ll_test.exact_partials ~sig_bits:(Ir.Ops.significand_bits Ir.Ops.half));
  let saved = Ir.Numerics.get () in
  Ir.Numerics.set_policy { saved with tf32_matmuls = true };
  Exn.protect
    ~finally:(fun () -> Ir.Numerics.set_policy saved)
    ~f:(fun () ->
      let reference, _, _ = int_out_proj ~tag:(tag ^ "_ref") ~prec ~bb ~ss ~jj ~hh ~ee () in
      let want = run_with (named (tag ^ "_ref") (Train.forward reference)) reference Fn.id in
      check_products tag products want;
      p
        (tag ^ ": no cell of the serial reference is zero")
        ((not (Array.is_empty want)) && Array.for_all want ~f:(fun v -> Float.(v <> 0.)));
      let cand, w, att = int_out_proj ~tag ~prec ~bb ~ss ~jj ~hh ~ee () in
      let fwd = named (tag ^ "_mma") (Train.forward cand) in
      let opt = capture fwd in
      let ctx = Context.auto () in
      let limits = Context.hardware_limits ctx in
      let capabilities = Context.codegen_capabilities ctx in
      let gate =
        Ll_test.tensorized_matmul_capability ~is_gpu:on_gpu ~is_cpu:false ~limits ~a:w.Tensor.value
          ~b:att.Tensor.value ~d:cand.Tensor.value
      in
      let when_, aggregation =
        match gate with `Advertised -> (true, None) | `Withheld a -> (false, Some a)
      in
      let device_seeds =
        if when_ then tensorized_contraction_seeds ~capabilities ~limits opt else []
      in
      let synth_limits =
        if Ir.Ops.equal_prec prec Ir.Ops.half then Ll_test.mma_8x8x8_limits Ll_test.f16_mma_formats
        else synthetic_f32_tile
      in
      (* Synthetic seeds run on cc (via serial barrier fission); physical GPUs without the tile
         retain the capability skip rather than running no-limits seeds past device memory caps. On
         cc the parity gate is the seeder's own judgment under the stand-in tile, never the seed
         list: its capability refutation, then its per-scope format judgment. The stand-in's limits
         are fixed, so a withholding there is the run's configuration, never the backend's: routine
         logging, or a wide-f16 precision policy ([fp16_arithmetic=false]), whose f32 accumulators
         over f16 storage find no stand-in scope with a wide-accumulator lifetime. *)
      let synth_withheld =
        if on_gpu then None
        else
          let prec (tn : Ir.Tnode.t) = Lazy.force tn.Ir.Tnode.storage_prec in
          let a_prec = prec w.Tensor.value
          and b_prec = prec att.Tensor.value
          and d_prec = prec cand.Tensor.value in
          match
            Autotune.tensorized_capability_refutation ~is_gpu:true ~is_cpu:false
              ~limits:synth_limits ~a_prec ~b_prec ~d_prec
          with
          | Some why -> Some why
          | None ->
              let mma = Option.value_exn synth_limits.Ir.Backend_intf.mma in
              let in_scope scope =
                Option.is_some
                  (Autotune.mma_tile_for_precisions_in_scope mma ~scope ~a_prec ~b_prec ~d_prec)
              in
              if List.exists Ir.Backend_intf.all_of_mma_emission_scope ~f:in_scope then None
              else
                Some
                  (Printf.sprintf "fp16_arithmetic %s withholds the stand-in tile in every scope"
                     (Sexp.to_string
                        (Ir.Numerics.sexp_of_fp16_mode (Ir.Numerics.get ()).fp16_arithmetic)))
      in
      let run_parity = when_ || ((not on_gpu) && Option.is_none synth_withheld) in
      let parity_aggregation, parity_on =
        match synth_withheld with
        | Some why when not when_ ->
            ( Some `Environment,
              Printf.sprintf "%s under the run's configuration (%s)" backend_name why )
        | _ -> (aggregation, backend_name)
      in
      let exec_seeds =
        if when_ then device_seeds
        else if not on_gpu then tensorized_contraction_seeds ~limits:synth_limits opt
        else []
      in
      Stdio.eprintf
        "%s: backend %s, %d tensorized contraction seed(s): %s (not part of the golden)\n" tag
        backend_name (List.length exec_seeds)
        (String.concat ~sep:", " (List.map exec_seeds ~f:Autotune.sketch_params_label));
      gated_exists ?aggregation ~when_ ~on:backend_name
        (tag ^ ": the device seeds a tensorized contraction tile crossing heads") device_seeds
        ~f:(fun q -> q.Autotune.sk_bk > ee);
      let runs =
        List.map exec_seeds ~f:(fun q ->
            match
              let ctx, routine =
                Context.compile
                  ~lowered_transform:(fun o ->
                    [
                      Sched.apply
                        (Ir.Schedule.or_raise_transform
                           (Autotune.sketch_schedule ~accum_prec ~p:q o))
                        o;
                    ])
                  (Context.auto ()) fwd Ir.Indexing.Empty
              in
              let got = Context.get_values (Context.run ctx routine) cand.Tensor.value in
              (got, routine.Context.mma)
            with
            | got, mma ->
                if when_ && not (Ll_test.rendered_tensorized mma) then
                  Stdio.eprintf "%s: %s rendered %s\n" tag (Autotune.sketch_params_label q)
                    (Ir.C_syntax.mma_summary_string mma);
                Some (Array.equal Float.equal got want, Ll_test.rendered_tensorized mma)
            | exception exn ->
                Stdio.eprintf "%s seed %s FAILED: %s\n" tag (Autotune.sketch_params_label q)
                  (Exn.to_string exn);
                None)
      in
      gated_all ?aggregation:parity_aggregation ~min:1 ~when_:run_parity ~on:parity_on
        (tag ^ ": every tensorized contraction seed executes to the serial reference bitwise") runs
        ~f:(function
        | Some (ok, _) -> ok
        | None -> false);
      gated_all ?aggregation ~min:1 ~when_ ~on:backend_name
        (tag ^ ": every tensorized contraction seed renders tensorized per its mma census") runs
        ~f:(function
        | Some (_, t) -> t
        | None -> false))

let () = tensorized_leg ~tag:"ckt_f32" ~prec:Ir.Ops.single
let () = tensorized_leg ~tag:"ckt_f16" ~prec:Ir.Ops.half

(* {1 Fused contraction seeds (gh-ocannl-1459)}

   The contraction layout leaves the output's indices alone, so its seeds' fused twins relocate a
   bias-plus-relu tail like the uncoalesced family's. On a dividing site and on one whose rows,
   columns and merged K all pad, every fused contraction twin must apply and validate, drop the tail
   statement its unfused sibling keeps, and (on GPU) execute to the untuned reference bitwise; the
   tensorized twins, gated on the device's capability, must also render tensorized.

   Inputs are small integers: the weight in {-1, 0, 1}, so the pre-activations take both signs and
   the relu discriminates. Each leg derives from the init functions that every sum is exact in any
   order at f32, the bias included, and compares those host sums with a serial run. *)

let fused_leg ~tag ~bb ~ss ~jj ~hh ~ee =
  let saved = Ir.Numerics.get () in
  Ir.Numerics.set_policy { saved with tf32_matmuls = true };
  Exn.protect
    ~finally:(fun () -> Ir.Numerics.set_policy saved)
    ~f:(fun () ->
      let w_f =
        Ll_test.operand ~b:[] ~o:[ jj ] ~i:[ hh; ee ]
          (Ll_test.cycle ~dims:[| jj; hh; ee |] ~modulus:3 ~offset:(-1.) ~stride:1.)
      in
      let att_f =
        Ll_test.operand ~b:[ bb; ss ] ~o:[ hh; ee ] ~i:[]
          (Ll_test.cycle ~dims:[| bb; ss; hh; ee |] ~modulus:3 ~offset:1. ~stride:1.)
      in
      let bias_f =
        Ll_test.operand ~b:[] ~o:[ jj ] ~i:[]
          (Ll_test.cycle ~dims:[| jj |] ~modulus:5 ~offset:(-2.) ~stride:1.)
      in
      let operands tag =
        ( NTDSL.init ~l:(tag ^ "_w") ~prec:Ir.Ops.single ~o:[ jj ] ~i:[ hh; ee ] ~f:w_f (),
          NTDSL.init ~l:(tag ^ "_att") ~prec:Ir.Ops.single ~b:[ bb; ss ] ~o:[ hh; ee ] ~f:att_f (),
          NTDSL.init ~l:(tag ^ "_bias") ~prec:Ir.Ops.single ~o:[ jj ] ~f:bias_f () )
      in
      (* The bitwise premise, from the init functions: a pre-activation cell sums its [hh * ee]
         products and then its bias, so its terms are those products and the bias, and every partial
         sum of every association of them -- a fused epilogue's included -- is exact in f32. At f32
         no gfx11 WMMA runs the site (HIP tensorizes half and bf16 alone), so the mixed signs need
         no sign condition. *)
      let products =
        Ll_test.reduction_cells ~out:[| bb; ss; jj |]
          ~over:[| (hh * ee) + 1 |]
          (fun o r ->
            if r.(0) < hh * ee then
              w_f [| o.(2); r.(0) / ee; r.(0) % ee |]
              *. att_f [| o.(0); o.(1); r.(0) / ee; r.(0) % ee |]
            else bias_f [| o.(2) |])
      in
      p_all
        (tag ^ ": every partial sum of every pre-activation cell is exact in f32")
        products
        ~f:(Ll_test.exact_partials ~any_sign:true ~sig_bits:(Ir.Ops.significand_bits Ir.Ops.single));
      let pre_reference () =
        let w, att, bias = operands (tag ^ "_pre") in
        let%op pre = (w * att) + bias in
        pre
      in
      let pre = pre_reference () in
      check_products tag products (run_with (named (tag ^ "_pre") (Train.forward pre)) pre Fn.id);
      let w, att, bias = operands tag in
      let%op prod = w * att in
      let%op out = relu (prod + bias) in
      let fwd =
        named (tag ^ "_ep") (Train.forward out)
        |> Ir.Assignments.with_requests [ (prod.Tensor.value, Materialize) ]
      in
      let want = run_with fwd out Fn.id in
      (* The reference the candidates are held to, a graph materializing [prod], tied to the same
         host sums. *)
      p_all2
        (tag ^ ": the reference is the relu of the premise's host sums")
        want
        (Array.of_list
           (List.map products ~f:(fun terms ->
                Float.max 0. (List.sum (module Float) terms ~f:Fn.id))))
        ~f:Float.equal;
      p
        (tag ^ ": the relu discriminates: the reference has positive and zero cells")
        (Array.exists want ~f:(fun v -> Float.(v > 0.))
        && Array.exists want ~f:(fun v -> Float.(v = 0.)));
      let opt = capture fwd in
      let real_stmts (o : LL.optimized) =
        List.count (LL.flat_lines [ o.LL.llc ]) ~f:(function
          | LL.Noop | LL.Comment _ -> false
          | _ -> true)
      in
      let scheduled q =
        match
          Sched.apply
            (Ir.Schedule.or_raise_transform (Autotune.sketch_schedule ~accum_prec ~p:q opt))
            opt
        with
        | post -> (
            match
              LL.validate_parallel (Ll_test.sealed post).LL.optimize_ctx.placements post.LL.llc
            with
            | () -> Ok post
            | exception exn -> Error (Exn.to_string exn))
        | exception exn -> Error (Exn.to_string exn)
      in
      let structural what seeds =
        p_all ~min:1
          (Printf.sprintf "%s: every fused %s contraction twin applies and validates" tag what)
          seeds ~f:(fun q ->
            match scheduled q with
            | Ok _ -> true
            | Error msg ->
                Stdio.eprintf "%s: fused twin %s refused: %s\n" tag (Autotune.sketch_params_label q)
                  msg;
                false);
        p_all ~min:1
          (Printf.sprintf
             "%s: every fused %s contraction twin drops the tail statement its unfused sibling \
              keeps"
             tag what) seeds ~f:(fun q ->
            match (scheduled q, scheduled { q with Autotune.sk_epilogue = false }) with
            | Ok fused, Ok unfused -> real_stmts fused + 1 = real_stmts unfused
            | _ -> false)
      in
      let execute_runs seeds =
        List.map seeds ~f:(fun q ->
            match
              let ctx, routine =
                Context.compile
                  ~lowered_transform:(fun o ->
                    [
                      Sched.apply
                        (Ir.Schedule.or_raise_transform
                           (Autotune.sketch_schedule ~accum_prec ~p:q o))
                        o;
                    ])
                  (Context.auto ()) fwd Ir.Indexing.Empty
              in
              (Context.get_values (Context.run ctx routine) out.Tensor.value, routine.Context.mma)
            with
            | got, mma -> Some (q, Array.equal Float.equal got want, mma)
            | exception exn ->
                Stdio.eprintf "%s fused seed %s FAILED: %s\n" tag (Autotune.sketch_params_label q)
                  (Exn.to_string exn);
                None)
      in
      let check_run = function Some (_, ok, _) -> ok | None -> false in
      (* Scalar twins: structure under no limits (every backend), executed under the device's. *)
      let fused seeds = List.filter seeds ~f:(fun q -> q.Autotune.sk_epilogue) in
      let scalar_seeds = fused (contraction_seeds opt) |> List.filter ~f:blocktile in
      structural "scalar" scalar_seeds;
      (* Tensorized twins' structure (gh-ocannl-1626): built at [ckt]'s synthetic f32 8x8x8 tile
         whatever the host, and executed for bitwise parity on cc via serial barrier fission. *)
      let synth_mma_seeds = fused (tensorized_contraction_seeds ~limits:synthetic_f32_tile opt) in
      structural "tensorized (synthetic f32 tile)" synth_mma_seeds;
      let ctx = Context.auto () in
      let limits = Context.hardware_limits ctx in
      let capabilities = Context.codegen_capabilities ctx in
      let device = fused (contraction_seeds ~capabilities ~limits opt) in
      let scalar_runs = execute_runs (List.filter device ~f:blocktile) in
      p_all ~min:1
        (Printf.sprintf "%s: every fused scalar contraction twin executes to the reference bitwise"
           tag)
        scalar_runs ~f:check_run;
      (* Tensorized twins: parity runs on cc (via synthetic f32 seeds) and on GPUs advertising the
         tile (via their own device limits); physical GPUs without the tile retain the capability
         skip so no-limits synthetic seeds never exceed device workgroup memory. *)
      let gate =
        Ll_test.tensorized_matmul_capability ~is_gpu:on_gpu ~is_cpu:false ~limits ~a:w.Tensor.value
          ~b:att.Tensor.value ~d:prod.Tensor.value
      in
      let when_, aggregation =
        match gate with `Advertised -> (true, None) | `Withheld a -> (false, Some a)
      in
      let run_mma_parity = (not on_gpu) || when_ in
      let mma_seeds =
        if when_ then List.filter device ~f:(fun q -> q.Autotune.sk_mma)
        else if not on_gpu then synth_mma_seeds
        else []
      in
      Stdio.eprintf
        "%s: backend %s, %d fused tensorized contraction twin(s) (not part of the golden)\n" tag
        backend_name (List.length mma_seeds);
      let runs = execute_runs mma_seeds in
      gated_all ?aggregation ~min:1 ~when_:run_mma_parity ~on:backend_name
        (Printf.sprintf
           "%s: every fused tensorized contraction twin executes to the reference bitwise" tag)
        runs ~f:check_run;
      gated_all ?aggregation ~min:1 ~when_ ~on:backend_name
        (tag ^ ": every fused tensorized contraction twin renders tensorized per its mma census")
        runs ~f:(function
        | Some (_, _, mma) -> Ll_test.rendered_tensorized mma
        | None -> false))

let () = fused_leg ~tag:"ckf" ~bb:2 ~ss:32 ~jj:64 ~hh:4 ~ee:16
let () = fused_leg ~tag:"ckf_odd" ~bb:2 ~ss:20 ~jj:50 ~hh:7 ~ee:10

(* The masked-fragment charge (gh-ocannl-1459). A geometry padding the rows or columns pad-masks the
   accumulator, and the staged pipeline's [Tensorize] then keeps that [bm x bn] fragment in
   workgroup-shared memory beside the operand tiles; the seeding floor charges it, or a padded
   32x32x128 f32 seed (exactly 32 KiB of operand tiles) is proposed on a 32 KiB device and dies at
   compile on the extra 4 KiB. Rows 20 and columns 50 pad here, K = 70 admits depth 128. *)
let () =
  let cand, _, _ =
    int_out_proj ~tag:"ckm" ~prec:Ir.Ops.single ~bb:2 ~ss:20 ~jj:50 ~hh:7 ~ee:10 ()
  in
  let opt = capture (named "ckm_sched" (Train.forward cand)) in
  let limits bytes =
    {
      Ir.Backend_intf.no_hardware_limits with
      max_workgroup_memory_bytes = Some bytes;
      mma =
        Some
          {
            Ir.Backend_intf.minimal_mma_capability with
            mma_tile = (8, 8, 8);
            mma_format_tiles = [ (Ir.Backend_intf.(Mma_f32, Mma_f32, Mma_f32), (8, 8, 8)) ];
          };
    }
  in
  let deep q = q.Autotune.sk_bm = 32 && q.Autotune.sk_bk = 128 in
  p_none "ckm: 32 KiB refutes the padded 32x32x128 tensorized seed (operand tiles plus fragment)"
    (tensorized_contraction_seeds ~limits:(limits 32768) opt)
    ~f:deep;
  p_exists "ckm: 36 KiB admits the padded 32x32x128 tensorized seed"
    (tensorized_contraction_seeds ~limits:(limits 36864) opt)
    ~f:deep
