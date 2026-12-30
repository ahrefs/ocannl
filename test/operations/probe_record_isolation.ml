(* gh-ocannl-2625 (updated by ahrefs/ocannl#1000 Slices 2 and 5 / row Y5): a schedule probe runs its
   transform on the probed code itself, whose [traced_store] map, [traced_array] records and
   [optimize_ctx] are all immutable. A schedule transform returns an updated map adding only freshly
   minted nodes (enforced by [Map.add_exn] at creation sites and [Low_level.Scheduled]), leaving the
   probed code's store and records untouched.

   Four legs over the three record-writing transforms of schedule.ml, each over code lowered as a
   compile would hand it to its transform, each snapshotting every traced record before its probes
   and reading them again after. The first runs the split-reduce search's probes over a bias
   gradient [for b, s, o: g[o] += dy[b,s,o]]: [Autotune.split_reduce_sites] (which runs the split
   and its interchanges), then [Sched.schedule_legality] and [Sched.op_legality] over the site's
   prelude, and the prelude applied, which mints the partials' record in its result only. The second
   runs the probes of a [Split_reduce] of an embedding gradient's scatter (the gh-466 form), which
   WRITES the record of the partials it mints ([zeroed_out]): [Sched.split_reduce_hoist],
   [Sched.op_legality], [Sched.schedule_legality], and the op applied. The third (gh-ocannl-2692)
   runs a hoisted [Stage] of a host-initialized constant behind a [Split] of its loop, which WRITES
   the record of the packed tile it mints ([read_only]): [Sched.schedule_legality] of the pair,
   [Sched.op_legality] of the stage over the applied split (whose records are still the probed
   code's), and the pair applied. The fourth (gh-ocannl-2692) runs the tuner's packetized fission
   ([Sched.fission_segmented ~scatter_packets:true] under the GPU preset, as the autotuner's sketch
   derivation does) over an id-selected embedding scatter, whose row-owned rewrite WRITES the record
   of the scatter mask it mints ([has_assignment], [read_by_other], [is_accessing]).

   Discriminating: each leg's applied code holds its minted node's record, which the probed code
   does not, showing the fields its transform writes. Isolation: after the probes, the probed code's
   store holds the same nodes and every record reads as before them; a transform writing an existing
   node's record would move one. A sixth leg pins the same boundary for the [optimize_ctx] a compile
   starts from: a preference, a placement or a computation recorded from it is in the context
   returned, and the one it was recorded from is physically what it was. The verdicts the probes
   return are not this test's business. Structural only: nothing here runs; the fourth leg schedules
   for a GPU (the GPU preset under no hardware limits) whatever the backend. *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
module LL = Ir.Low_level
module Sched = Ir.Schedule
open Verdict.Claims

let named name (comp : Ir.Assignments.comp) : Ir.Assignments.comp =
  { comp with asgns = Ir.Assignments.Block_comment (name, comp.asgns) }

(* The lowered code of [comp] as a compile hands it to its transform, without linking anything. *)
let capture ?(ctx = Context.auto ()) comp =
  Context.lowered_transform_input (Context.lowered (Context.lower ctx comp Ir.Indexing.Empty))

(* A record as it reads, its node left out: every copy shares the node, record-level copies
   included, so the node is not what the invariant is about. *)
let placeholder =
  Ir.Tnode.Create.node (Ir.Tnode.Specified Ir.Ops.single) ~id:262_500_000
    ~label:(Ir.Tnode.Label.of_string "pri")
    ~unpadded_dims:(lazy [| 1 |])
    ~padding:(lazy None)
    ()

let reading (r : LL.traced_array) =
  Sexp.to_string (LL.sexp_of_traced_array { r with LL.tn = placeholder })

let records (store : LL.traced_store) =
  Map.to_alist store
  |> List.map ~f:(fun (tn, r) -> (tn.Ir.Tnode.uid, reading r))
  |> List.sort ~compare:(fun (a, _) (b, _) -> Int.compare a b)

let labelled label (tn : Ir.Tnode.t) = Test_utils.Node_lookup.has_component tn label

(* [probes opt] runs a leg's probes on [opt] and returns the code its transform(s) produced;
   [minted] is the label of the node the transform mints, how the claim names its record, and what
   that record must show there. *)
let leg ~name ~minted:(label, what, minted_ok) (opt : LL.optimized) ~probes =
  let before = records opt.LL.traced_store in
  let applied : LL.optimized list = probes opt in
  let minted =
    List.concat_map applied ~f:(fun (a : LL.optimized) -> Map.to_alist a.LL.traced_store)
    |> List.filter ~f:(fun (tn, _) -> not (Map.mem opt.LL.traced_store tn))
  in
  p_exists
    (name ^ ": the applied copy holds " ^ what ^ ", minted there")
    minted
    ~f:(fun (tn, r) -> labelled label tn && minted_ok r);
  let after = records opt.LL.traced_store in
  p
    (name ^ ": the probed code's store holds the same nodes after the probes")
    (List.equal Int.equal (List.map before ~f:fst) (List.map after ~f:fst));
  p_all (name ^ ": every record of the probed code reads as it did before the probes") before
    ~f:(fun (id, was) ->
      match List.Assoc.find after id ~equal:Int.equal with
      | Some now -> String.equal was now
      | None -> false)

(* [unmoved name input probe]: one probe call leaves the store it was handed exactly as it was --
   the same nodes, every record reading as before -- as its caller observes it right after the call.
   [leg]'s snapshot spans all of a leg's probes, so a write a later call undoes, or a node minted
   into an intermediate input the leg then drops, escapes it. *)
let unmoved name (input : LL.optimized) probe =
  let before = records input.LL.traced_store in
  probe input;
  p
    (name ^ ": leaves its input's nodes and records as they were")
    (List.equal
       (fun (id, was) (id', now) -> id = id' && String.equal was now)
       before (records input.LL.traced_store))

(* Leg 1: the shape of [split_reduce_block_hoist]'s fixture, a split-reduce site on every
   backend. *)
let nb = 128
and ns = 64
and no = 64

let values ~n ~stride =
  Array.init n ~f:(fun c -> (Float.of_int (c * stride % 1009) /. 1009.) -. 0.5)

let () =
  let b =
    Operation.init ~l:"pri_b" ~prec:Ir.Ops.single ~o:[ no ]
      ~f:(fun idx -> Float.of_int (idx.(0) * 13 % 101) /. 101.)
      ~grad_spec:Tensor.Require_grad ()
  in
  let x =
    NTDSL.ndarray
      (values ~n:(nb * ns * no) ~stride:389)
      ~label:[ "pri_x" ] ~batch_dims:[ nb; ns ] ~output_dims:[ no ] ()
  in
  let dy =
    NTDSL.ndarray
      (values ~n:(nb * ns * no) ~stride:577)
      ~label:[ "pri_dy" ] ~batch_dims:[ nb; ns ] ~output_dims:[ no ] ()
  in
  let%op y = x + b in
  let%op loss = (y *. dy) ++ "... => 0" in
  let g = (Option.value_exn ~here:[%here] b.Tensor.diff).Tensor.grad in
  let opt =
    capture
      (Ir.Assignments.with_requests
         [ (g, Materialize) ]
         (named "pri_bias" (Train.grad_update loss)))
  in
  leg ~name:"bias gradient"
    ~minted:("partials", "the partials' record", fun _ -> true)
    opt
    ~probes:(fun opt ->
      match
        List.find (Autotune.split_reduce_sites opt) ~f:(fun s ->
            Ir.Tnode.equal s.Autotune.sr_target g)
      with
      | None ->
          p "the bias gradient is a split-reduce site" false;
          []
      | Some site ->
          p "the bias gradient is a split-reduce site" true;
          let prelude = Autotune.split_reduce_prelude [ (site, 32) ] in
          ignore (Sched.schedule_legality opt prelude : (Sched.optop * Sched.op_verdict) list);
          List.iter prelude ~f:(fun op -> ignore (Sched.op_legality opt op : Sched.op_verdict));
          [ Sched.apply prelude opt ])

(* Leg 2: [schedule_split_reduce]'s embedding fixture; its gradient is a [Set_dynamic] scatter. *)
let vocab = 5
and embed = 4
and positions = 10

let has_scatter grad (llc : LL.t) =
  Ll_test.count_stmt llc ~f:(function
    | LL.Set_dynamic { tn; _ } -> Ir.Tnode.equal tn grad
    | _ -> false)
  > 0

let () =
  let classes = TDSL.range vocab in
  let ids =
    TDSL.ndarray
      [| 1.; 3.; 0.; 1.; 4.; 2.; 0.; 3.; 1.; 2. |]
      ~label:[ "pri_ids" ] ~batch_dims:[ positions ] ~output_dims:[] ()
  in
  let%op one_hot = classes = ids in
  let c =
    TDSL.param
      ~values:(Array.init (embed * vocab) ~f:Float.of_int)
      "pri_c" ~input_dims:[ vocab ] ~output_dims:[ embed ] ()
  in
  let%op embedded = c * one_hot in
  let coeff =
    TDSL.ndarray
      (Array.init (positions * embed)
         ~f:(Ll_test.cycle_flat ~dims:[| positions; embed |] ~modulus:7 ~offset:1. ~stride:1.))
      ~label:[ "pri_coeff" ] ~batch_dims:[ positions ] ~output_dims:[ embed ] ()
  in
  let%op loss = (embedded *. coeff) ++ "...|... => |->0" in
  let grad = (Option.value_exn ~here:[%here] c.Tensor.diff).Tensor.grad in
  let ctx = Train.init_params (Context.auto ()) Train.IDX.empty loss in
  let opt = capture ~ctx (named "pri_embedding" (Train.grad_update loss)) in
  Context.release ctx;
  leg ~name:"embedding scatter"
    ~minted:("partials", "the partials' record", fun r -> r.LL.zeroed_out)
    opt
    ~probes:(fun opt ->
      let stmt = List.find_exn (LL.flat_lines [ opt.LL.llc ]) ~f:(has_scatter grad) in
      let axis = Option.value_exn ~here:[%here] (Ll_test.find_loop_with_extent ~n:positions stmt) in
      let op, _, _, _ = Sched.split_reduce ~axis ~target:grad ~num_blocks:4 in
      ignore (Sched.split_reduce_hoist opt op : Ir.Indexing.symbol list);
      ignore (Sched.op_legality opt op : Sched.op_verdict);
      ignore (Sched.schedule_legality opt [ op ] : (Sched.optop * Sched.op_verdict) list);
      [ Sched.apply [ op ] opt ])

(* Leg 3: [frozen_master_pack]'s panel shape: a materialized host-initialized constant read by a
   pointwise op, its loop split by 16 and the inner loop the tile loop of a hoisted stage. *)
let stage_n = 64

let () =
  let m =
    NTDSL.ndarray ~prec:Ir.Ops.single (values ~n:stage_n ~stride:211) ~label:[ "pri_m" ]
      ~output_dims:[ stage_n ] ~top_down_prec:false ()
  in
  let%op pri_sq = m *. m in
  let opt =
    capture
      (Ir.Assignments.with_requests
         [ (m.Tensor.value, Materialize) ]
         (named "pri_stage" (Train.forward pri_sq)))
  in
  leg ~name:"hoisted stage"
    ~minted:("packed", "the packed tile's record", fun r -> r.LL.read_only)
    opt
    ~probes:(fun opt ->
      let axis =
        match List.find_exn (Ll_test.nest_paths opt.LL.llc) ~f:(fun p -> List.length p = 1) with
        | [ i ] -> i
        | _ -> assert false
      in
      let split, _, inner = Sched.split ~axis ~factor:16 ~outer:LL.Serial ~inner:LL.Serial in
      let stage =
        Sched.Stage
          {
            source = m.Tensor.value;
            tile_loops = [ inner ];
            shared = false;
            cooperative = None;
            hoisted = true;
            swizzle = None;
            pad_stride = None;
            pipeline_depth = 1;
            tile_prec = None;
          }
      in
      unmoved "hoisted stage: schedule_legality of the split and the stage" opt (fun o ->
          ignore
            (Sched.schedule_legality o [ split; stage ] : (Sched.optop * Sched.op_verdict) list));
      unmoved "hoisted stage: op_legality of the stage over the split" (Sched.apply [ split ] opt)
        (fun o -> ignore (Sched.op_legality o stage : Sched.op_verdict));
      [ Sched.apply [ split; stage ] opt ])

(* Leg 4: [autotune_seeded_singles]'s scatter fixture: an embedding gradient selected by uint32 ids,
   sized for the row-owned rewrite (32 to 1024 channels, at least 32 rows and 128 tokens). *)
let limits = Ir.Backend_intf.no_hardware_limits

let () =
  let batch = 2 and seq = 64 and vocab = 64 and d_model = 32 in
  let ids =
    let open Stdlib.Bigarray in
    let g = Genarray.create Int32 c_layout [| batch; seq |] in
    for b = 0 to batch - 1 do
      for s = 0 to seq - 1 do
        Genarray.set g [| b; s |] (Int32.of_int_trunc (((b * seq) + s) % vocab))
      done
    done;
    TDSL.wrap ~l:"pri_sp_ids" ~b:[ batch; seq ] ~o:[] (Ir.Ndarray.as_array Ir.Ops.Uint32 g) ()
  in
  let onehot = Nn_blocks.one_hot_of_ids ~num_classes:vocab ids in
  let wte =
    Operation.init ~l:"pri_sp_wte" ~prec:Ir.Ops.single ~i:[ vocab ] ~o:[ d_model ]
      ~f:(fun _ -> 0.)
      ~grad_spec:Tensor.Require_grad ()
  in
  let coeff =
    NTDSL.ndarray
      (values ~n:(batch * seq * d_model) ~stride:389)
      ~label:[ "pri_sp_coeff" ] ~batch_dims:[ batch; seq ] ~output_dims:[ d_model ] ()
  in
  let%op pri_sp_emb = wte * onehot in
  let%op pri_sp_loss = (pri_sp_emb *. coeff) ++ "...|... => |->0" in
  let opt =
    capture
      (Ir.Assignments.with_requests
         [ ((Option.value_exn ~here:[%here] wte.Tensor.diff).Tensor.grad, Materialize) ]
         (named "pri_scatter_packets" (Train.grad_update pri_sp_loss)))
  in
  (* The rewrite's parallelism floor is a config key; state its reference value so an ambient
     setting cannot make the leg decline. *)
  Utils.with_stated_config
    [ ("gpu_schedule_min_parallel", "64") ]
    (fun () ->
      leg ~name:"scatter packets"
        ~minted:
          ( "scatter_mask",
            "the scatter mask's record",
            fun r -> r.LL.has_assignment && r.LL.read_by_other && r.LL.is_accessing )
        opt
        ~probes:(fun opt ->
          let _, tuples =
            Sched.or_raise_transform
              (Sched.fission_segmented ~scatter_packets:true ~promote_locals:true
                 ?keep_mapping:(Sched.fission_keep_mapping ~is_gpu:true ~limits)
                 ~preset:(fun o -> Ok (Sched.default_gpu ~limits o))
                 ~zero_sched:(Sched.zero_expansion ~limits)
                 ~static_indices:(Ir.Indexing.bound_symbols Ir.Indexing.Empty)
                 opt)
          in
          List.concat_map tuples ~f:(fun (_, pre, _, post) -> [ pre; post ])))

(* Leg 5 (gh-ocannl-1463): fact-aware [op_legality] and finished-kernel [Validated.check] leave both
   [traced_store] and [optimize_ctx.placements] untouched, and never invoke a [Staged_compilation]
   callback embedded in the IR. *)
let placements_snapshot (plc : Ir.Tnode.Placements.open_) =
  Set.to_list (Ir.Tnode.Placements.nodes plc)
  |> List.map ~f:(fun tn ->
      let mode, prov = Option.value_exn (Ir.Tnode.Placements.get plc tn) in
      ( tn.Ir.Tnode.uid,
        Sexp.to_string
          (Sexp.List [ Ir.Tnode.sexp_of_memory_mode mode; Ir.Tnode.sexp_of_provenance prov ]) ))
  |> List.sort ~compare:(fun (a, _) (b, _) -> Int.compare a b)

let () =
  let a = NTDSL.ndarray (values ~n:32 ~stride:17) ~label:[ "pri_v_a" ] ~output_dims:[ 32 ] () in
  let%op s = a ++ "i=>0" in
  let opt = capture (named "pri_validated" (Train.forward s)) in
  (* Include a node whose placement is still undecided (no entry with [Never_virtual] intent)
     written under a [Zero_out], so a check that published the placements it seals would show it
     settled in the caller's. *)
  let unsettled =
    Ir.Tnode.Create.node
      ~kind:(Minted { role = Minted_scratch; by = Site "999:test-setup" })
      (Ir.Tnode.Specified Ir.Ops.single) ~id:262_500_001
      ~label:(Ir.Tnode.Label.of_string "pri_unsettled")
      ~unpadded_dims:(lazy [| 4 |])
      ~padding:(lazy None)
      ()
  in
  let loop_sym = List.hd_exn (List.hd_exn (Ll_test.nest_paths opt.LL.llc)) in
  let opt =
    {
      opt with
      LL.traced_store =
        Map.set opt.LL.traced_store ~key:unsettled ~data:(LL.default_traced_array unsettled);
    }
  in
  let grid_opt = Sched.apply [ Sched.Retype { axis = loop_sym; ty = LL.Grid } ] opt in
  let callback_ran = ref false in
  let with_staged =
    {
      opt with
      LL.llc =
        LL.Seq
          ( LL.Staged_compilation
              (fun () ->
                callback_ran := true;
                failwith "Staged_compilation callback invoked by legality probe"),
            LL.Seq (LL.Zero_out unsettled, opt.LL.llc) );
    }
  in
  let validated_input =
    {
      grid_opt with
      LL.llc =
        LL.Seq
          ( LL.Staged_compilation
              (fun () ->
                callback_ran := true;
                failwith "Staged_compilation callback invoked by legality probe"),
            LL.Seq (LL.Zero_out unsettled, grid_opt.LL.llc) );
    }
  in
  let facts = Ll_test.cuda_like_legality_facts () in
  let plc = with_staged.LL.optimize_ctx.LL.placements in
  let vplc = validated_input.LL.optimize_ctx.LL.placements in
  let raw_before = Ll_test.placement_entry plc unsettled in
  let vraw_before = Ll_test.placement_entry vplc unsettled in
  let before_records = records with_staged.LL.traced_store in
  let before_placements = placements_snapshot plc in
  let vbefore_records = records validated_input.LL.traced_store in
  let vbefore_placements = placements_snapshot vplc in
  ignore
    (Sched.op_legality ~facts with_staged (Sched.Retype { axis = loop_sym; ty = LL.Grid })
      : Sched.op_verdict);
  let sp, _, _ = Sched.split ~axis:loop_sym ~factor:8 ~outer:LL.Grid ~inner:LL.Serial in
  ignore (Sched.op_legality ~facts with_staged sp : Sched.op_verdict);
  let validated_hit_zero_out =
    match Sched.Validated.check ~facts validated_input with
    | Error (Sched.Parallel_violation (LL.Zero_out_in_parallel _)) -> true
    | _ -> false
  in
  let raw_after = Ll_test.placement_entry plc unsettled in
  let vraw_after = Ll_test.placement_entry vplc unsettled in
  let after_records = records with_staged.LL.traced_store in
  let after_placements = placements_snapshot plc in
  let vafter_records = records validated_input.LL.traced_store in
  let vafter_placements = placements_snapshot vplc in
  let equal_pairs =
    List.equal (fun (id1, s1) (id2, s2) -> Int.equal id1 id2 && String.equal s1 s2)
  in
  p
    "fact-aware op_legality and Validated.check leave traced records and placements untouched \
     (including undecided Never_virtual nodes) and never invoke Staged_compilation callbacks"
    (validated_hit_zero_out && Option.is_none raw_before && Option.is_none raw_after
   && Option.is_none vraw_before && Option.is_none vraw_after
    && equal_pairs before_records after_records
    && equal_pairs before_placements after_placements
    && equal_pairs vbefore_records vafter_records
    && equal_pairs vbefore_placements vafter_placements
    && not !callback_ran)

(* Leg 6 (ahrefs/ocannl#1000 Slice 5): what a probe records in an [optimize_ctx] is in the context
   it gets back. One record holding an entry of every kind; from it, a preference of each kind, a
   placement, and a lowering that stores a computation. The pattern names every field, so a field
   added to the record has to be accounted for here. *)
let () =
  let node = Ll_test.node_factory ~first_id:262_500_100 ~dims:[| 4 |] () in
  let x = node "pri_ox" and stored = node "pri_stored" and out = node "pri_oout" in
  let inlined = node "pri_inlined" and footprint = node "pri_footprint" in
  let fresh = node "pri_fresh" and later = node "pri_later" and later_out = node "pri_lout" in
  (* [v] is computed for [o]'s one read of it, so its lowering stores [v]'s computation. *)
  let store_and_read v o =
    let i = Ll_test.sym () and j = Ll_test.sym () in
    LL.Seq
      ( Ll_test.loop_n i 4
          (Ll_test.set v
             [| Ll_test.iter i |]
             (Ll_test.add (Ll_test.get x [| Ll_test.iter i |]) (Ll_test.c 1.))),
        Ll_test.loop_n j 4 (Ll_test.set o [| Ll_test.iter j |] (Ll_test.get v [| Ll_test.iter j |]))
      )
  in
  let lowered ctx ~name v o =
    (Ll_test.optimize_in ctx ~materialized:[ x; o ] ~name (store_and_read v o)).LL.optimize_ctx
  in
  let start =
    let ctx = lowered (LL.empty_optimize_ctx ()) ~name:"pri_octx_start" stored out in
    let ctx = { ctx with LL.alias_candidates = Set.add ctx.LL.alias_candidates out } in
    LL.decide_search ctx
      [ (inlined, Ir.Tnode.Search_request.Inline); (footprint, Ir.Tnode.Search_request.Footprint) ]
  in
  let { LL.computations; placements; alias_candidates } = start in
  p "optimize_ctx: the record started from holds an entry of every kind"
    (Map.mem computations stored
    && Ir.Tnode.Placements.known_virtual placements stored
    && Set.mem alias_candidates out
    && Ir.Tnode.Placements.is_inline_preferred placements inlined
    && Ir.Tnode.Placements.is_footprint_preferred placements footprint);
  let contents () = Sexp.to_string (LL.sexp_of_optimize_ctx start) in
  let before = contents () in
  let inline = LL.decide_search start [ (footprint, Ir.Tnode.Search_request.Inline) ]
  and footprinted = LL.decide_search start [ (inlined, Ir.Tnode.Search_request.Footprint) ]
  and placed = LL.place start fresh Ir.Tnode.Local (Site "999:test-setup")
  and compiled = lowered start ~name:"pri_octx_later" later later_out in
  p "optimize_ctx: an inline preference is in the context returned, the footprint one withdrawn"
    (Ir.Tnode.Placements.is_inline_preferred inline.LL.placements footprint
    && Ir.Tnode.Placements.is_inline_preferred inline.LL.placements inlined
    && not (Ir.Tnode.Placements.is_footprint_preferred inline.LL.placements footprint));
  p "optimize_ctx: a footprint preference is in the context returned, the inline one withdrawn"
    (Ir.Tnode.Placements.is_footprint_preferred footprinted.LL.placements inlined
    && Ir.Tnode.Placements.is_footprint_preferred footprinted.LL.placements footprint
    && not (Ir.Tnode.Placements.is_inline_preferred footprinted.LL.placements inlined));
  p "optimize_ctx: a placement is in the context returned"
    (Option.is_some (Ll_test.placement_entry placed.LL.placements fresh)
    && Option.is_none (Ll_test.placement_entry placements fresh));
  p "optimize_ctx: a stored computation is in the lowering's context"
    (Map.mem compiled.LL.computations later && not (Map.mem computations later));
  p "optimize_ctx: the record they all started from is physically and in content what it was"
    (phys_equal start.LL.computations computations
    && phys_equal start.LL.placements placements
    && phys_equal start.LL.alias_candidates alias_candidates
    && String.equal before (contents ()))
