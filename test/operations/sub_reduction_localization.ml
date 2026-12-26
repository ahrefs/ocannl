(* gh-ocannl-2542: Float subtractive reduction canonicalization and localization.

   In untuned bf16 [gpt2_mini_train] on Metal, 10 of the 11 remaining volatile RMW reads after
   gh-ocannl-2507 and gh-ocannl-2506 came from [Operation.sub]'s backward pass ([g2 =- g]): 9
   LayerNorm [mean.grad] reductions (bf16) and 1 [cross_entropy_loss] [log.grad] reduction (f32).
   Each was a single-statement serial reduction loop ([acc = acc - contrib]) that missed
   [Low_level.accum_update_parts] / [peel_accum_nest] because [Ops.Sub] is not an associative-
   commutative reduction operator; [elide_covered_zeros] fell back to a guarded per-step RMW ([Where
   (i <= 0, 0, acc) - contrib]), keeping device-memory volatile RMW reads on Metal and narrowing the
   9 bf16 [mean.grad] reductions on every iteration. The 11th site ([scatter_acc_grad_cast]) is a
   dynamic [Set_dynamic] scatter whose target index varies per iteration and genuinely retains
   Metal's volatile RMW workaround (gh-ocannl-2474).

   [Low_level.canonicalize_sub_accumulations] rewrites float left-hand self-subtractions [tn[idcs]
   := tn[idcs] - b] inside live reduction [For_loop]s to [tn[idcs] := tn[idcs] + (-b)] ahead of
   [cached_analyze_proc], bringing them onto the unified [Ops.Add] reduction path for localization,
   zero elision, accumulator residency, sinking and split-reduce while preserving all genuine
   hazards and boundaries. *)

open Base
open Ocannl
open Ocannl.Nn_blocks.DSL_modules
module LL = Ir.Low_level
module CS = Ir.C_syntax
module Tn = Ir.Tnode
module Idx = Ir.Indexing
open Verdict.Claims

(* Pin contraction off before the first compile so bitwise float comparisons hold across cc
   compilers and kernel shapes (gh-ocannl-1696). *)
let () = Utils.state_config ~key:"cc_backend_fp_contract" ~data:"off"
let backend_name = String.lowercase (Utils.get_global_arg ~arg_name:"backend" ~default:"")
let metal_here = String.equal backend_name "metal"
let bitwise a b = Int64.equal (Int64.bits_of_float a) (Int64.bits_of_float b)

let count_binop target_op llc =
  Ll_test.count_scalar ~in_scopes:true
    ~f:(function LL.Binop (op, _, _) -> Ir.Ops.equal_binop op target_op | _ -> false)
    llc

let count_peel_localized (peel : CS.peel_summary) = peel.CS.localized + peel.CS.ceded

let has_peel_refusal refusal (peel : CS.peel_summary) =
  List.exists peel.CS.sites ~f:(fun (_, outcome) ->
      match outcome with CS.Peel_refused r -> LL.equal_peel_refusal r refusal | _ -> false)

let prefill ctx tn sentinel =
  Context.set_values ctx tn (Array.init (Tn.num_elems tn) ~f:(fun k -> sentinel +. Float.of_int k))

(* {2 Leg 1: Closed allowlist and structural boundaries of [canonicalize_sub_accumulations]} *)

let () =
  let f_node = Ll_test.node_factory ~first_id:254200 ~dims:[| 1 |] () in
  let i_node = Ll_test.node_factory ~prec:Ir.Ops.int32 ~first_id:254250 ~dims:[| 1 |] () in
  let it = Ll_test.iter and fx = Ll_test.fixed in
  let sub_own a b = LL.Binop (Ir.Ops.Sub, (a, LL.scalar_precision a), (b, LL.scalar_precision b)) in

  (* Positive: float left-hand self-subtraction inside a live reduction loop. *)
  let acc = f_node ~dims:[| 4 |] "srl_pos_acc" and x = f_node ~dims:[| 4; 8 |] "srl_pos_x" in
  let i = Ll_test.sym () and r = Ll_test.sym () in
  let pos_llc =
    Ll_test.loop_n i 4
      (Ll_test.loop_n r 8
         (Ll_test.set acc
            [| it i |]
            (sub_own (Ll_test.get acc [| it i |]) (Ll_test.get x [| it i; it r |]))))
  in
  let pos_canon = LL.canonicalize_sub_accumulations pos_llc in
  p "float left-hand self-subtraction in a reduction loop canonicalizes from Sub to Add"
    (count_binop Ir.Ops.Sub pos_canon = 0 && count_binop Ir.Ops.Add pos_canon = 1);
  p "canonicalized float Sub reduction is accepted by Low_level.accum_update_parts"
    (match pos_canon with
    | LL.For_loop { body = For_loop { body = Set { tn; idcs; llsc; _ }; _ }; _ } ->
        Option.is_some (LL.accum_update_parts ~tn ~idcs llsc)
    | _ -> false);

  (* Negative 1: right-hand self-subtraction [acc = x - acc] is an alternating recurrence. *)
  let r_acc = f_node ~dims:[| 1 |] "srl_rhs_acc" and r_x = f_node ~dims:[| 6 |] "srl_rhs_x" in
  let rr = Ll_test.sym () in
  let rhs_llc =
    Ll_test.loop_n rr 6
      (Ll_test.set r_acc
         [| fx 0 |]
         (sub_own (Ll_test.get r_x [| it rr |]) (Ll_test.get r_acc [| fx 0 |])))
  in
  let rhs_canon = LL.canonicalize_sub_accumulations rhs_llc in
  p "right-hand self-subtraction (x - acc) is not canonicalized"
    (count_binop Ir.Ops.Sub rhs_canon = 1 && count_binop Ir.Ops.Add rhs_canon = 0);

  (* Negative 2: RHS reading another cell of [tn] ([acc[0] = acc[0] - acc[r]]). *)
  let sr_acc = f_node ~dims:[| 6 |] "srl_self_rhs_acc" in
  let sr = Ll_test.sym () in
  let self_rhs_llc =
    Ll_test.loop_n sr 6
      (Ll_test.set sr_acc
         [| fx 0 |]
         (sub_own (Ll_test.get sr_acc [| fx 0 |]) (Ll_test.get sr_acc [| it sr |])))
  in
  let self_rhs_canon = LL.canonicalize_sub_accumulations self_rhs_llc in
  p "self-referencing RHS (acc[0] - acc[r]) is not canonicalized"
    (count_binop Ir.Ops.Sub self_rhs_canon = 1 && count_binop Ir.Ops.Add self_rhs_canon = 0);

  (* Negative 3: pointwise non-reduction [Sub] (every enclosing loop indexes [tn]). *)
  let pw_acc = f_node ~dims:[| 8 |] "srl_pw_acc" and pw_x = f_node ~dims:[| 8 |] "srl_pw_x" in
  let pi = Ll_test.sym () in
  let pw_llc =
    Ll_test.loop_n pi 8
      (Ll_test.set pw_acc
         [| it pi |]
         (sub_own (Ll_test.get pw_acc [| it pi |]) (Ll_test.get pw_x [| it pi |])))
  in
  let pw_canon = LL.canonicalize_sub_accumulations pw_llc in
  p "pointwise non-reduction Sub (acc[i] -= x[i]) stays Sub"
    (count_binop Ir.Ops.Sub pw_canon = 1 && count_binop Ir.Ops.Add pw_canon = 0);

  (* Negative 4: integer [Sub] reduction (excluded to avoid signed -INT_MIN UB). *)
  let int_acc = i_node ~dims:[| 1 |] "srl_int_acc" and int_x = i_node ~dims:[| 4 |] "srl_int_x" in
  let ir = Ll_test.sym () in
  let int_llc =
    Ll_test.loop_n ir 4
      (Ll_test.set int_acc
         [| fx 0 |]
         (sub_own (Ll_test.get int_acc [| fx 0 |]) (Ll_test.get int_x [| it ir |])))
  in
  let int_canon = LL.canonicalize_sub_accumulations int_llc in
  p "integer (int32) Sub reduction is not canonicalized"
    (count_binop Ir.Ops.Sub int_canon = 1 && count_binop Ir.Ops.Add int_canon = 0);

  (* Negative 5: dead reduction loop ([to_ < from_]). *)
  let dead_acc = f_node ~dims:[| 1 |] "srl_dead_acc"
  and dead_x = f_node ~dims:[| 4 |] "srl_dead_x" in
  let dr = Ll_test.sym () in
  let dead_llc =
    Ll_test.loop ~from_:1 ~upto:0 dr
      (Ll_test.set dead_acc
         [| fx 0 |]
         (sub_own (Ll_test.get dead_acc [| fx 0 |]) (Ll_test.get dead_x [| it dr |])))
  in
  let dead_canon = LL.canonicalize_sub_accumulations dead_llc in
  p "dead reduction loop (to_ < from_) is not canonicalized"
    (count_binop Ir.Ops.Sub dead_canon = 1 && count_binop Ir.Ops.Add dead_canon = 0);

  (* Negative 6: pre-existing [Local_scope] [Set_local] stays [Sub]. *)
  let sc_acc = f_node ~dims:[| 1 |] "srl_sc_acc" in
  let sc_id = LL.get_scope sc_acc in
  let sc_r = Ll_test.sym () in
  let sc_body =
    LL.Seq
      ( LL.Set_local (sc_id, Ll_test.get sc_acc [| fx 0 |]),
        LL.Set_local
          ( sc_id,
            LL.Binop
              (Ir.Ops.Sub, (LL.Get_local sc_id, Ir.Ops.single), (LL.Constant 0.5, Ir.Ops.single)) )
      )
  in
  let sc_llc =
    Ll_test.loop_n sc_r 2
      (Ll_test.set sc_acc [| fx 0 |] (Ll_test.scope_of ~mint:LL.Schedule_minted sc_id sc_body))
  in
  let sc_canon = LL.canonicalize_sub_accumulations sc_llc in
  p "Set_local Sub inside a pre-existing Local_scope is not canonicalized"
    (count_binop Ir.Ops.Sub sc_canon = 1 && count_binop Ir.Ops.Add sc_canon = 0)

(* {2 Leg 2: Executed f32 subtractive reduction via [%cd] (=-) with discriminating producer} *)

let () =
  let rows = 5 and cols = 17 in
  let elem i j =
    Ll_test.weighted ~weights:[| 37; 13 |] ~modulus:97 ~offset:7.0 ~stride:(1. /. 97.) [| i; j |]
    +. 0.125
  in
  let x_vals = Array.init (rows * cols) ~f:(fun k -> elem (k / cols) (k % cols)) in
  let x =
    NTDSL.ndarray x_vals ~label:[ "srl_cd_x" ] ~batch_dims:[] ~input_dims:[]
      ~output_dims:[ rows; cols ] ()
  in
  let acc = NTDSL.term ~label:[ "srl_cd_acc" ] ~output_dims:[ rows ] () in
  let comp_zeroed =
    [%cd
      acc =: 0;
      acc =- id x ~logic:"ij => i"]
  in
  let ctx = Context.auto () in
  let ctx, r_zeroed =
    Context.compile
      ~requests:[ (acc.Tensor.value, Materialize); (acc.Tensor.value, Observe) ]
      ~name:"srl_cd_sub_f32_zeroed" ctx comp_zeroed Idx.Empty
  in
  let ctx = Context.run (prefill ctx acc.Tensor.value 777.0) r_zeroed in
  Context.sync ctx;
  let got_zeroed = Context.get_values ctx acc.Tensor.value in
  let f32 v = Int32.float_of_bits (Int32.bits_of_float v) in
  let expected_zeroed =
    Array.init rows ~f:(fun i ->
        let a = ref 0.0 in
        for j = 0 to cols - 1 do
          a := f32 (!a -. f32 (elem i j))
        done;
        !a)
  in
  (* Pre-seeded accumulation (no leading zero-out, so [elide_covered_zeros] does not rewrite it
     upstream and [C_syntax.try_localize_serial_reduce] peels it on every backend). *)
  let acc2 = NTDSL.term ~label:[ "srl_cd_acc2" ] ~output_dims:[ rows ] () in
  let comp_seeded = [%cd acc2 =- id x ~logic:"ij => i"] in
  let ctx2, r_seeded =
    Context.compile
      ~requests:[ (acc2.Tensor.value, Materialize); (acc2.Tensor.value, Observe) ]
      ~name:"srl_cd_sub_f32_seeded" (Context.auto ()) comp_seeded Idx.Empty
  in
  let init2 = Array.init rows ~f:(fun i -> 10.0 +. Float.of_int i) in
  let ctx2 = Context.set_values ctx2 acc2.Tensor.value init2 in
  let ctx2 = Context.run ctx2 r_seeded in
  Context.sync ctx2;
  let got_seeded = Context.get_values ctx2 acc2.Tensor.value in
  let expected_seeded =
    Array.init rows ~f:(fun i ->
        let a = ref (f32 init2.(i)) in
        for j = 0 to cols - 1 do
          a := f32 (!a -. f32 (elem i j))
        done;
        !a)
  in
  p "executed %cd f32 subtractive reduction (seeded) is localized by peel_accum_nest"
    (count_peel_localized r_seeded.Context.peel >= 1);
  p "executed %cd f32 subtractive reduction (zeroed and seeded) emits 0 volatile RMW reads"
    (r_zeroed.Context.volatility.volatile_rmw_reads = 0
    && r_seeded.Context.volatility.volatile_rmw_reads = 0);
  p_all2 "executed %cd f32 subtractive reduction (zeroed) matches host f32 Sub reference bitwise"
    got_zeroed expected_zeroed ~f:bitwise;
  p_all2 "executed %cd f32 subtractive reduction (seeded) matches host f32 Sub reference bitwise"
    got_seeded expected_seeded ~f:bitwise;
  (* Signed-zero preservation: IEEE-754 (-0.0) - (+0.0) = (-0.0) + (-0.0) = -0.0, so canonicalizing
     Sub to Add of Neg preserves a -0.0 seed under serial localization (matching sum_signed_zero's
     =+ control; skipped under HIP's fast-math umbrella). *)
  let signs_kept = not (String.equal backend_name "hip" && Ir.Cuda_like_config.hip_fast_math ()) in
  let sign_leg = Verdict.leg ~when_:signs_kept ~on:"hip under its fast-math umbrella" () in
  let is_neg_zero v = Float.equal v 0.0 && Float.ieee_negative v in
  let x_pos_zero =
    NTDSL.ndarray
      (Array.create ~len:(rows * cols) 0.0)
      ~label:[ "srl_cd_pos0_x" ] ~output_dims:[ rows; cols ] ()
  in
  let acc_neg_zero =
    NTDSL.init ~mutable_:true ~l:"srl_cd_neg0_acc" ~prec:Ir.Ops.single ~o:[ rows ]
      ~f:(fun _ -> -0.0)
      ()
  in
  let ctx_nz, r_nz =
    Context.compile ~name:"srl_cd_f32_neg_zero" (Context.auto ())
      [%cd acc_neg_zero =- id x_pos_zero ~logic:"ij => i"]
      Idx.Empty
  in
  let ctx_nz = Context.run ctx_nz r_nz in
  Context.sync ctx_nz;
  let got_nz = Context.get_values ctx_nz acc_neg_zero.Tensor.value in
  in_leg ~leg:sign_leg
    "executed %cd f32 subtractive reduction seeded with -0.0 over +0.0 terms preserves -0.0"
    (fun label -> p_all ~min:rows label (Array.to_list got_nz) ~f:is_neg_zero)

(* {2 Leg 3: Executed bf16 subtractive reduction — wide vs narrow residency discrimination} *)

let () =
  (* Starting at 512.0 (bf16 ULP below 512.0 is 2.0, midpoint 511.0) and subtracting eight distinct,
     exact bf16 sixteenths each strictly below 1.0: - per-step bf16 rounding: round_bf16 (512.0 -
     c_k) = 512.0 at every step -> 512.0; - wide f32 residency: 512.0 - sum(c_k) = 512.0 - 4.0 =
     508.0 (exact in f32 and bf16). Repeating any single element 8 times lands at >= 510.0 or <=
     506.0, never 508.0. *)
  let seed = 512.0 in
  let src_vals = [| 0.0625; 0.125; 0.1875; 0.25; 0.75; 0.8125; 0.875; 0.9375 |] in
  let steps = Array.length src_vals in
  let per_step_ref = seed in
  let whole_nest_ref = seed -. Array.fold src_vals ~init:0.0 ~f:( +. ) in
  let run_bf16_sub ~name ~virtualize_acc () =
    let bf16 = Ir.Ops.bfloat16 in
    let node = Ll_test.node_factory ~prec:bf16 ~first_id:254300 ~dims:[| 1 |] () in
    let src = node ~dims:[| steps |] (name ^ "_src") in
    let acc = node ~dims:[| 1 |] (name ^ "_acc") in
    let out = node ~dims:[| 1 |] (name ^ "_out") in
    let r = Ll_test.sym () and fx = Ll_test.fixed and it = Ll_test.iter in
    let llc =
      if virtualize_acc then
        Ll_test.seq
          (Ll_test.set acc [| fx 0 |] (LL.Constant seed))
          (Ll_test.seq
             (Ll_test.loop_n r steps
                (Ll_test.set acc
                   [| fx 0 |]
                   (LL.Binop
                      ( Ir.Ops.Sub,
                        (Ll_test.get acc [| fx 0 |], bf16),
                        (Ll_test.get src [| it r |], bf16) ))))
             (Ll_test.set out [| fx 0 |] (Ll_test.get acc [| fx 0 |])))
      else
        Ll_test.seq
          (Ll_test.loop_n r steps
             (Ll_test.set acc
                [| fx 0 |]
                (LL.Binop
                   ( Ir.Ops.Sub,
                     (Ll_test.get acc [| fx 0 |], bf16),
                     (Ll_test.get src [| it r |], bf16) ))))
          (Ll_test.set out [| fx 0 |] (Ll_test.get acc [| fx 0 |]))
    in
    let opt =
      Ll_test.optimize
        ~requests:
          (((src, Ir.Tnode.Materialize) :: Ll_test.stored out)
          @ if virtualize_acc then [] else [ (acc, Materialize) ])
        ~name llc
    in
    let ctx, routine =
      Context.link
        (Context.compile_lowered
           ~lowered_transform:(fun o -> [ o ])
           (Context.auto ())
           (Context.lowering_as_written ~name opt))
    in
    let ctx = Context.set_values ctx src src_vals in
    let ctx = if virtualize_acc then ctx else Context.set_values ctx acc [| seed |] in
    let ctx = Context.run ctx routine in
    Context.sync ctx;
    let v = (Context.get_values ctx out).(0) in
    (v, routine, opt, acc)
  in
  (* Wide bf16 policy: both materialized and virtualized Sub reductions accumulate in f32 (508.0)
     and emit 0 volatile RMW reads. *)
  Test_utils.with_policy
    (fun pol -> { pol with Ir.Numerics.bf16_arithmetic = Ir.Numerics.Bf16_wide })
    (fun () ->
      let v_mat, r_mat, opt_mat, acc_mat =
        run_bf16_sub ~name:"srl_bf16_wide_mat" ~virtualize_acc:false ()
      in
      let v_virt, r_virt, opt_virt, acc_virt =
        run_bf16_sub ~name:"srl_bf16_wide_virt" ~virtualize_acc:true ()
      in
      p "bf16 Sub reduction virtual leg resolves acc as Virtual and compiles an inlined accum scope"
        (Tn.Placements.known_virtual opt_virt.LL.optimize_ctx.placements acc_virt
        && (not (Set.mem r_virt.Context.outputs acc_virt))
        && List.exists r_virt.Context.segments ~f:(fun seg -> Ll_test.count_scopes seg.LL.llc >= 1)
        && r_virt.Context.volatility.volatile_accumulations
           + r_virt.Context.volatility.plain_accumulations
           >= 1
        && Tn.Placements.known_non_virtual opt_mat.LL.optimize_ctx.placements acc_mat
        && Set.mem r_mat.Context.outputs acc_mat);
      p "bf16 Sub reduction under Bf16_wide (materialized) accumulates in f32 (508.0, not 512.0)"
        (Float.equal v_mat whole_nest_ref);
      p
        "bf16 Sub reduction under Bf16_wide (virtualized) matches materialized f32 residency \
         (508.0)"
        (Float.equal v_virt whole_nest_ref);
      p
        "bf16 Sub reduction under Bf16_wide emits 0 volatile RMW reads (materialized and \
         virtualized)"
        (r_mat.Context.volatility.volatile_rmw_reads = 0
        && r_virt.Context.volatility.volatile_rmw_reads = 0));
  (* Narrow bf16 policy: matches backend's resolved accum_prec (512.0 where storage-resident, 508.0
     where backend still widens e.g. CUDA) across both materialized and virtualized placements, and
     STILL localizes with 0 volatile RMW reads. *)
  Test_utils.with_policy
    (fun pol ->
      { pol with Ir.Numerics.bf16_arithmetic = Ir.Numerics.Bf16_narrow; narrow_compute_f32 = false })
    (fun () ->
      let cap_prec = (Context.codegen_capabilities (Context.auto ())).accum_prec Ir.Ops.bfloat16 in
      let expected =
        if Ir.Ops.equal_prec cap_prec Ir.Ops.bfloat16 then per_step_ref else whole_nest_ref
      in
      let v_narrow_mat, r_narrow_mat, _, _ =
        run_bf16_sub ~name:"srl_bf16_narrow_mat" ~virtualize_acc:false ()
      in
      let v_narrow_virt, r_narrow_virt, opt_narrow_virt, acc_narrow_virt =
        run_bf16_sub ~name:"srl_bf16_narrow_virt" ~virtualize_acc:true ()
      in
      p
        "bf16 Sub reduction under Bf16_narrow (virtualized) resolves acc as Virtual with an \
         inlined accum scope"
        (Tn.Placements.known_virtual opt_narrow_virt.LL.optimize_ctx.placements acc_narrow_virt
        && (not (Set.mem r_narrow_virt.Context.outputs acc_narrow_virt))
        && List.exists r_narrow_virt.Context.segments ~f:(fun seg ->
            Ll_test.count_scopes seg.LL.llc >= 1)
        && r_narrow_virt.Context.volatility.volatile_accumulations
           + r_narrow_virt.Context.volatility.plain_accumulations
           >= 1);
      p
        "bf16 Sub reduction under Bf16_narrow matches backend accum_prec residency (materialized \
         and virtualized)"
        (Float.equal v_narrow_mat expected && Float.equal v_narrow_virt expected);
      p
        "bf16 Sub reduction under Bf16_narrow still localizes with 0 volatile RMW reads \
         (materialized and virtualized)"
        (count_peel_localized r_narrow_mat.Context.peel >= 1
        && r_narrow_mat.Context.volatility.volatile_rmw_reads = 0
        && r_narrow_virt.Context.volatility.volatile_rmw_reads = 0));
  (* Mixed-precision bf16 accumulator + f32 contributions: because Add and Neg are homogeneous,
     full-expression widening under Bf16_wide reads f32 257.0 without rounding to bf16 256.0 (256.0
     - 257.0 - 0.0 = -1.0), whereas storage-resident Bf16_narrow rounds 257.0 to 256.0 on load
     (256.0 - 256.0 - 0.0 = 0.0). Both materialized and virtualized placements agree. *)
  let run_mixed_bf16_f32_sub ~name ~virtualize_acc () =
    let bf16 = Ir.Ops.bfloat16 and f32 = Ir.Ops.single in
    let node_bf16 = Ll_test.node_factory ~prec:bf16 ~first_id:254350 ~dims:[| 1 |] () in
    let node_f32 = Ll_test.node_factory ~prec:f32 ~first_id:254360 ~dims:[| 2 |] () in
    let src = node_f32 (name ^ "_src") in
    let acc = node_bf16 (name ^ "_acc") in
    let out = node_bf16 (name ^ "_out") in
    let r = Ll_test.sym () and fx = Ll_test.fixed and it = Ll_test.iter in
    let body =
      Ll_test.loop_n r 2
        (Ll_test.set acc
           [| fx 0 |]
           (LL.Binop
              (Ir.Ops.Sub, (Ll_test.get acc [| fx 0 |], bf16), (Ll_test.get src [| it r |], f32))))
    in
    let llc =
      if virtualize_acc then
        Ll_test.seq
          (Ll_test.set acc [| fx 0 |] (LL.Constant 256.0))
          (Ll_test.seq body (Ll_test.set out [| fx 0 |] (Ll_test.get acc [| fx 0 |])))
      else Ll_test.seq body (Ll_test.set out [| fx 0 |] (Ll_test.get acc [| fx 0 |]))
    in
    let opt =
      Ll_test.optimize
        ~requests:
          (((src, Ir.Tnode.Materialize) :: Ll_test.stored out)
          @ if virtualize_acc then [] else [ (acc, Materialize) ])
        ~name llc
    in
    let ctx, routine =
      Context.link
        (Context.compile_lowered
           ~lowered_transform:(fun o -> [ o ])
           (Context.auto ())
           (Context.lowering_as_written ~name opt))
    in
    let ctx = Context.set_values ctx src [| 257.0; 0.0 |] in
    let ctx = if virtualize_acc then ctx else Context.set_values ctx acc [| 256.0 |] in
    let ctx = Context.run ctx routine in
    Context.sync ctx;
    ((Context.get_values ctx out).(0), routine, opt, acc)
  in
  Test_utils.with_policy
    (fun pol -> { pol with Ir.Numerics.bf16_arithmetic = Ir.Numerics.Bf16_wide })
    (fun () ->
      let v_mat, r_mat, _, _ =
        run_mixed_bf16_f32_sub ~name:"srl_mixed_wide_mat" ~virtualize_acc:false ()
      in
      let v_virt, r_virt, opt_virt, acc_virt =
        run_mixed_bf16_f32_sub ~name:"srl_mixed_wide_virt" ~virtualize_acc:true ()
      in
      p
        "mixed bf16-acc / f32-src Sub under Bf16_wide evaluates full expression in f32 (-1.0) \
         across materialized and virtualized placements"
        (Float.equal v_mat (-1.0) && Float.equal v_virt (-1.0)
        && Tn.Placements.known_virtual opt_virt.LL.optimize_ctx.placements acc_virt
        && r_mat.Context.volatility.volatile_rmw_reads = 0
        && r_virt.Context.volatility.volatile_rmw_reads = 0));
  Test_utils.with_policy
    (fun pol ->
      { pol with Ir.Numerics.bf16_arithmetic = Ir.Numerics.Bf16_narrow; narrow_compute_f32 = false })
    (fun () ->
      let cap_prec = (Context.codegen_capabilities (Context.auto ())).accum_prec Ir.Ops.bfloat16 in
      let expected = if Ir.Ops.equal_prec cap_prec Ir.Ops.bfloat16 then 0.0 else -1.0 in
      let v_mat, r_mat, _, _ =
        run_mixed_bf16_f32_sub ~name:"srl_mixed_narrow_mat" ~virtualize_acc:false ()
      in
      let v_virt, r_virt, opt_virt, acc_virt =
        run_mixed_bf16_f32_sub ~name:"srl_mixed_narrow_virt" ~virtualize_acc:true ()
      in
      p
        "mixed bf16-acc / f32-src Sub under Bf16_narrow matches backend accum_prec residency \
         across materialized and virtualized placements"
        (Float.equal v_mat expected && Float.equal v_virt expected
        && Tn.Placements.known_virtual opt_virt.LL.optimize_ctx.placements acc_virt
        && r_mat.Context.volatility.volatile_rmw_reads = 0
        && r_virt.Context.volatility.volatile_rmw_reads = 0));
  (* Zero-initialized bf16 Operation.sub backward (outer parallel batch axis [ze_rows], inner
     reduction output axis [ze_cols] — matching LayerNorm [mean.grad] loop order) through the
     shipped GPU elision path (gpu_elide_covered_zeros ON vs OFF), prefilled before the first run
     and run twice per routine so the second run starts from the nonzero first-run buffer. *)
  let ze_rows = 64 and ze_cols = 8 in
  let ze_dy_vals =
    Array.init (ze_rows * ze_cols) ~f:(fun c ->
        Ll_test.weighted ~weights:[| 3; 5 |] ~modulus:7 ~offset:1.0 ~stride:0.25
          (Ll_test.unflat ~dims:[| ze_rows; ze_cols |] c))
  in
  let ze_expected =
    Array.init ze_rows ~f:(fun r ->
        let sum = ref 0.0 in
        for k = 0 to ze_cols - 1 do
          sum := !sum +. ze_dy_vals.((r * ze_cols) + k)
        done;
        -. !sum)
  in
  let run_bf16_zero_elide ~elide_on ~tag =
    let prev = Sys.getenv "OCANNL_GPU_ELIDE_COVERED_ZEROS" in
    Unix.putenv "OCANNL_GPU_ELIDE_COVERED_ZEROS" (if elide_on then "true" else "false");
    Exn.protect
      ~finally:(fun () ->
        Unix.putenv "OCANNL_GPU_ELIDE_COVERED_ZEROS" (Option.value prev ~default:"true"))
      ~f:(fun () ->
        let x =
          NTDSL.init ~l:(tag ^ "_x") ~prec:Ir.Ops.bfloat16 ~b:[ ze_rows ] ~o:[ ze_cols ]
            ~f:(Ll_test.weighted ~weights:[| 2; 3 |] ~modulus:5 ~offset:0.0 ~stride:0.25)
            ()
        in
        let b =
          Operation.init ~l:(tag ^ "_b") ~prec:Ir.Ops.bfloat16 ~b:[ ze_rows ] ~o:[]
            ~f:(Ll_test.weighted ~weights:[| 1 |] ~modulus:4 ~offset:0.0 ~stride:0.25)
            ~grad_spec:Tensor.Require_grad ()
        in
        let dy =
          NTDSL.init ~l:(tag ^ "_dy") ~prec:Ir.Ops.bfloat16 ~b:[ ze_rows ] ~o:[ ze_cols ]
            ~f:(function [| r; k |] -> ze_dy_vals.((r * ze_cols) + k) | _ -> assert false)
            ()
        in
        let%op y = x - b in
        let%op loss = (y *. dy) ++ "... => 0" in
        let b_grad = (Option.value_exn ~here:[%here] b.Tensor.diff).Tensor.grad in
        let comp =
          Train.grad_update loss
          |> Ir.Assignments.with_requests [ (b_grad, Materialize); (b_grad, Observe) ]
        in
        let ctx, routine = Context.compile ~name:tag (Context.auto ()) comp Idx.Empty in
        let ctx = Context.run (prefill ctx b_grad 100.0) routine in
        Context.sync ctx;
        let first = Context.get_values ctx b_grad in
        let ctx = Context.run ctx routine in
        Context.sync ctx;
        let second = Context.get_values ctx b_grad in
        let zeros =
          List.count
            (LL.flat_lines (List.map routine.Context.segments ~f:(fun seg -> seg.LL.llc)))
            ~f:(fun stmt -> Option.exists (LL.zero_fill_target stmt) ~f:(Tn.equal b_grad))
        in
        (first, second, zeros, routine))
  in
  let ze_off_1, ze_off_2, ze_off_zeros, ze_off_r =
    run_bf16_zero_elide ~elide_on:false ~tag:"srl_bf16_ze_off"
  in
  let ze_on_1, ze_on_2, ze_on_zeros, ze_on_r =
    run_bf16_zero_elide ~elide_on:true ~tag:"srl_bf16_ze_on"
  in
  p "bf16 zero-initialized Sub keeps its covering zero when gpu_elide_covered_zeros=false"
    (ze_off_zeros >= 1);
  p_all2
    "bf16 zero-initialized Sub (elision OFF) matches exact host reference on both first and second \
     runs"
    ze_off_1 ze_expected ~f:bitwise;
  p_all2 "bf16 zero-initialized Sub (elision OFF) is bitwise identical across repeated runs"
    ze_off_1 ze_off_2 ~f:bitwise;
  p_all2
    "bf16 zero-initialized Sub (elision ON) matches elision OFF bitwise on first run from \
     prefilled buffer"
    ze_on_1 ze_off_1 ~f:bitwise;
  p_all2
    "bf16 zero-initialized Sub (elision ON) is bitwise identical on second run from live nonzero \
     buffer"
    ze_on_2 ze_off_1 ~f:bitwise;
  p "bf16 zero-initialized Sub emits 0 volatile RMW reads under both elision settings"
    (ze_off_r.Context.volatility.volatile_rmw_reads = 0
    && ze_on_r.Context.volatility.volatile_rmw_reads = 0);
  let on_gpu =
    not (Ir.Backend_intf.renders_on_host_pool (Context.backend_facts_of_name backend_name))
  in
  let gpu_leg = Verdict.leg ~when_:on_gpu ~on:backend_name () in
  in_leg ~leg:gpu_leg "bf16 zero-initialized Sub actually elides its covering zero segment on GPU"
    (fun label ->
      p label
        (ze_on_zeros = 0
        && List.length ze_on_r.Context.segments < List.length ze_off_r.Context.segments))

(* {2 Leg 4: End-to-end LayerNorm [mean.grad] (bf16) and [cross_entropy_loss] [log.grad] (f32)} *)

let () =
  let nb = 4 and ns = 32 and nd = 64 in
  let vals ~dims ~weights =
    let n = Array.fold dims ~init:1 ~f:( * ) in
    Array.init n ~f:(fun c ->
        Ll_test.weighted ~weights ~modulus:1009 ~offset:(-504.5) ~stride:(1. /. 1009.)
          (Ll_test.unflat ~dims c))
  in
  let x_vals = vals ~dims:[| nb; ns; nd |] ~weights:[| 389; 73; 19 |] in
  let dy_vals = vals ~dims:[| nb; ns; nd |] ~weights:[| 577; 41; 11 |] in
  (* The LayerNorm backward runs twice: once under the ambient numerics policy, for the volatility
     claim (localization does not depend on the policy, and the sweep's narrow-policy runs exercise
     it there), and once pinned to wide bf16 accumulation, for the value claim, whose tolerance is
     derived for that regime only (gh-ocannl-2607). Each run builds its own graph, labelled after
     [name] so its parameter-initialization routine is named apart from the other run's. *)
  let run_ln ~name =
    let x =
      Operation.init ~l:(name ^ "_x") ~prec:Ir.Ops.bfloat16 ~b:[ nb; ns ] ~o:[ nd ]
        ~f:(function [| b; s; d |] -> x_vals.((((b * ns) + s) * nd) + d) | _ -> assert false)
        ~grad_spec:Tensor.Require_grad ()
    in
    let dy =
      NTDSL.ndarray dy_vals ~label:[ name ^ "_dy" ] ~batch_dims:[ nb; ns ] ~output_dims:[ nd ] ()
    in
    let ln = Nn_blocks.layer_norm ~label:[ name ] () in
    let%op y = ln x in
    let%op y_dy = y *. dy in
    let loss = TDSL.O.einsum1 ~label:[ name ^ "_loss" ] "... => 0" y_dy in
    let ln_nodes =
      Set.fold loss.Tensor.params
        ~init:(Set.empty (module Tn))
        ~f:(fun acc p ->
          let acc = Set.add acc p.Tensor.value in
          Option.fold p.Tensor.diff ~init:acc ~f:(fun acc d -> Set.add acc d.Tensor.grad))
    in
    Precision_policy.apply ~except:(Set.mem ln_nodes)
      {
        Precision_policy.param_prec = None;
        activation_prec = Some Ir.Ops.bfloat16;
        grad_prec = Some Ir.Ops.bfloat16;
      }
      loss;
    let x_grad = (Option.value_exn ~here:[%here] x.Tensor.diff).Tensor.grad in
    let comp =
      Train.grad_update loss
      |> Ir.Assignments.with_requests [ (x_grad, Materialize); (x_grad, Observe) ]
    in
    let ctx = Train.init_params (Context.auto ()) Idx.Empty loss in
    let ctx, routine = Autotune.seeded_default ~name ctx comp Idx.Empty in
    let ctx = Context.run ctx routine in
    Context.sync ctx;
    (routine, Context.get_values ctx x_grad)
  in
  let routine, _ = run_ln ~name:"srl_ln_bwd" in
  let _, got_dx =
    Test_utils.with_policy
      (fun pol -> { pol with Ir.Numerics.bf16_arithmetic = Ir.Numerics.Bf16_wide })
      (fun () -> run_ln ~name:"srl_ln_bwd_wide")
  in
  (* Independent f64 LayerNorm backward reference (gamma=1, beta=0, eps=1e-5). *)
  let ref_dx =
    let out = Array.create ~len:(nb * ns * nd) 0.0 in
    let eps = 1e-5 and n = Float.of_int nd in
    for b = 0 to nb - 1 do
      for s = 0 to ns - 1 do
        let base = ((b * ns) + s) * nd in
        let mean = ref 0.0 in
        for d = 0 to nd - 1 do
          mean := !mean +. x_vals.(base + d)
        done;
        let mean = !mean /. n in
        let var = ref 0.0 in
        for d = 0 to nd - 1 do
          let c = x_vals.(base + d) -. mean in
          var := !var +. (c *. c)
        done;
        let inv_std = 1.0 /. Float.sqrt ((!var /. n) +. eps) in
        let sum_dy = ref 0.0 and sum_dy_xhat = ref 0.0 in
        for d = 0 to nd - 1 do
          let xhat = (x_vals.(base + d) -. mean) *. inv_std in
          let g = dy_vals.(base + d) in
          sum_dy := !sum_dy +. g;
          sum_dy_xhat := !sum_dy_xhat +. (g *. xhat)
        done;
        for d = 0 to nd - 1 do
          let xhat = (x_vals.(base + d) -. mean) *. inv_std in
          out.(base + d) <-
            inv_std *. (dy_vals.(base + d) -. (!sum_dy /. n) -. (xhat *. !sum_dy_xhat /. n))
        done
      done
    done;
    out
  in
  p "end-to-end bf16 LayerNorm backward (incl. mean.grad) emits 0 volatile RMW reads"
    (routine.Context.volatility.volatile_rmw_reads = 0);
  (* Tolerance, wide bf16 accumulation only. Every reduction accumulates in f32 and narrows once, so
     the error is the bf16 storage rounding (u = 2^-8 relative) of the intermediates on dx's path,
     scaled by their sensitivity: the dx store itself (half an ULP, 2^-7 at |dx| < 4) and the x -
     mean, normalized and gradient stores, each about u * inv_std (~3.46) * |x_hat| (<= 1.73) ~
     0.023 at the extreme cells, partly cancelling. Measured 0.036 on Metal. Under narrow (per-step
     bf16) accumulation the 64-term sums alone contribute gamma_63 * sum|dy * x_hat| / n * |x_hat| *
     inv_std ~ 0.3 worst case and ~0.05-0.1 in practice (0.0895 measured), which is why this claim
     pins the wide policy (gh-ocannl-2607). *)
  p_close
    "end-to-end bf16 LayerNorm x.grad (wide bf16 accumulation) matches f64 host reference within \
     bf16 tolerance (<= 0.05)"
    got_dx ref_dx ~tol:(fun _ -> 0.05);

  (* Cross-entropy loss backward (log.grad reduction over vocab). *)
  let vocab = 64 in
  let logits_vals = vals ~dims:[| nb; ns; vocab |] ~weights:[| 401; 53; 23 |] in
  let tgt_ids =
    Array.init (nb * ns) ~f:(fun k ->
        Int.of_float
          (Ll_test.weighted ~weights:[| 17; 7 |] ~modulus:vocab ~offset:0.0 ~stride:1.0
             [| k / ns; k % ns |]))
  in
  let logits =
    Operation.init ~l:"srl_ce_logits" ~prec:Ir.Ops.single ~b:[ nb; ns ] ~o:[ vocab ]
      ~f:(function
        | [| b; s; v |] -> logits_vals.((((b * ns) + s) * vocab) + v) | _ -> assert false)
      ~grad_spec:Tensor.Require_grad ()
  in
  let targets =
    NTDSL.init ~l:"srl_ce_tgt" ~prec:Ir.Ops.single ~b:[ nb; ns ] ~o:[ vocab ]
      ~f:(function
        | [| b; s; v |] -> if v = tgt_ids.((b * ns) + s) then 1.0 else 0.0 | _ -> assert false)
      ()
  in
  let ce =
    Nn_blocks.cross_entropy_loss ~spec:"... | -> v"
      ~normalize_by:(NTDSL.number (Float.of_int (nb * ns)))
      () ~logits ~targets
  in
  let logits_grad = (Option.value_exn ~here:[%here] logits.Tensor.diff).Tensor.grad in
  let ce_comp =
    Train.grad_update ce
    |> Ir.Assignments.with_requests [ (logits_grad, Materialize); (logits_grad, Observe) ]
  in
  let ce_ctx, ce_routine =
    Autotune.seeded_default ~name:"srl_ce_bwd" (Context.auto ()) ce_comp Idx.Empty
  in
  let ce_ctx = Context.run ce_ctx ce_routine in
  Context.sync ce_ctx;
  let got_dlogits = Context.get_values ce_ctx logits_grad in
  let ref_dlogits =
    let out = Array.create ~len:(nb * ns * vocab) 0.0 in
    let scale = 1.0 /. Float.of_int (nb * ns) in
    for row = 0 to (nb * ns) - 1 do
      let base = row * vocab in
      let mx = ref Float.neg_infinity in
      for v = 0 to vocab - 1 do
        mx := Float.max !mx logits_vals.(base + v)
      done;
      let exps = Array.init vocab ~f:(fun v -> Float.exp (logits_vals.(base + v) -. !mx)) in
      let sum = Array.fold exps ~init:0.0 ~f:( +. ) in
      let t = tgt_ids.(row) in
      for v = 0 to vocab - 1 do
        let p_v = exps.(v) /. sum in
        out.(base + v) <- (p_v -. if v = t then 1.0 else 0.0) *. scale
      done
    done;
    out
  in
  p "end-to-end f32 cross_entropy_loss backward (incl. log.grad) emits 0 volatile RMW reads"
    (ce_routine.Context.volatility.volatile_rmw_reads = 0);
  p_close "end-to-end f32 cross_entropy_loss logits.grad matches f64 reference within 1e-5"
    got_dlogits ref_dlogits ~tol:(fun _ -> 1e-5)

(* {2 Leg 5: Negative controls — genuine hazards and non-localizable shapes} *)

let () =
  let f_node = Ll_test.node_factory ~first_id:254400 ~dims:[| 1 |] () in
  let i_node = Ll_test.node_factory ~prec:Ir.Ops.int32 ~first_id:254450 ~dims:[| 1 |] () in
  let it = Ll_test.iter and fx = Ll_test.fixed in
  let sub_own a b = LL.Binop (Ir.Ops.Sub, (a, LL.scalar_precision a), (b, LL.scalar_precision b)) in

  (* Control 1: genuine sibling-observer hazard inside the loop body. [for r = 0..5 { obs[r] :=
     acc[0]; acc[0] := acc[0] - x[r]; }] [peel_accum_nest] must refuse ([Refused_not_a_nest]) and
     every prefix value in [obs] must match exact per-iteration execution. *)
  let n_obs = 6 in
  let sib_acc = f_node ~dims:[| 1 |] "srl_sib_acc" in
  let sib_x = f_node ~dims:[| n_obs |] "srl_sib_x" in
  let sib_obs = f_node ~dims:[| n_obs |] "srl_sib_obs" in
  let r1 = Ll_test.sym () in
  let sib_llc =
    Ll_test.loop_n r1 n_obs
      (Ll_test.seq
         (Ll_test.set sib_obs [| it r1 |] (Ll_test.get sib_acc [| fx 0 |]))
         (Ll_test.set sib_acc
            [| fx 0 |]
            (sub_own (Ll_test.get sib_acc [| fx 0 |]) (Ll_test.get sib_x [| it r1 |]))))
  in
  let sib_opt =
    Ll_test.optimize
      ~requests:
        [
          (sib_acc, Materialize);
          (sib_acc, Observe);
          (sib_x, Materialize);
          (sib_obs, Materialize);
          (sib_obs, Observe);
        ]
      ~name:"srl_sib_hazard" sib_llc
  in
  let sib_ctx, sib_routine =
    Context.link
      (Context.compile_lowered
         ~lowered_transform:(fun o -> [ o ])
         (Context.auto ())
         (Context.lowering_as_written ~name:"srl_sib_hazard" sib_opt))
  in
  let x1_vals = [| 1.25; 2.5; 0.75; 4.0; 3.5; 1.0 |] in
  let sib_ctx =
    Context.set_values sib_ctx sib_acc [| 20.0 |] |> fun c ->
    Context.set_values c sib_x x1_vals |> fun c ->
    Context.set_values c sib_obs (Array.create ~len:n_obs (-99.0))
  in
  let sib_ctx = Context.run sib_ctx sib_routine in
  Context.sync sib_ctx;
  let got_sib_obs = Context.get_values sib_ctx sib_obs in
  let got_sib_acc = (Context.get_values sib_ctx sib_acc).(0) in
  let exp_sib_obs = [| 20.0; 18.75; 16.25; 15.5; 11.5; 8.0 |] in
  let exp_sib_acc = 7.0 in
  p "sibling-observer hazard inside loop is refused by peel_accum_nest (never localized)"
    (count_peel_localized sib_routine.Context.peel = 0
    && has_peel_refusal LL.Refused_not_a_nest sib_routine.Context.peel);
  p_all2 "sibling-observer hazard preserves every per-iteration prefix value" got_sib_obs
    exp_sib_obs ~f:bitwise;
  p "sibling-observer hazard preserves final accumulator value" (bitwise got_sib_acc exp_sib_acc);

  (* Control 2: executed right-hand self-subtraction [acc[0] := x[r] - acc[0]]. *)
  let alt_acc = f_node ~dims:[| 1 |] "srl_alt_acc" in
  let alt_x = f_node ~dims:[| n_obs |] "srl_alt_x" in
  let r2 = Ll_test.sym () in
  let alt_llc =
    Ll_test.loop_n r2 n_obs
      (Ll_test.set alt_acc
         [| fx 0 |]
         (sub_own (Ll_test.get alt_x [| it r2 |]) (Ll_test.get alt_acc [| fx 0 |])))
  in
  let alt_opt =
    Ll_test.optimize
      ~requests:[ (alt_acc, Materialize); (alt_acc, Observe); (alt_x, Materialize) ]
      ~name:"srl_alt_sub" alt_llc
  in
  let alt_ctx, alt_routine =
    Context.link
      (Context.compile_lowered
         ~lowered_transform:(fun o -> [ o ])
         (Context.auto ())
         (Context.lowering_as_written ~name:"srl_alt_sub" alt_opt))
  in
  let alt_ctx =
    Context.set_values alt_ctx alt_acc [| 5.0 |] |> fun c -> Context.set_values c alt_x x1_vals
  in
  let alt_ctx = Context.run alt_ctx alt_routine in
  Context.sync alt_ctx;
  let got_alt = (Context.get_values alt_ctx alt_acc).(0) in
  let exp_alt = Array.fold x1_vals ~init:5.0 ~f:(fun a x -> x -. a) in
  p
    "right-hand self-subtraction (x - acc) is refused by peel_accum_nest and matches alternating \
     recurrence"
    (count_peel_localized alt_routine.Context.peel = 0 && bitwise got_alt exp_alt);

  (* Control 3: executed int32 Sub reduction with Int32.min_value (-1 - (-2^31) = 2^31 - 1, safe as
     Sub, whereas -Int32.min_value would be signed overflow UB). *)
  let i_acc = i_node ~dims:[| 1 |] "srl_i32_acc" in
  let i_x = i_node ~dims:[| 2 |] "srl_i32_x" in
  let r3 = Ll_test.sym () in
  let i_llc =
    Ll_test.loop_n r3 2
      (Ll_test.set i_acc
         [| fx 0 |]
         (sub_own (Ll_test.get i_acc [| fx 0 |]) (Ll_test.get i_x [| it r3 |])))
  in
  let i_opt =
    Ll_test.optimize
      ~requests:[ (i_acc, Materialize); (i_acc, Observe); (i_x, Materialize) ]
      ~name:"srl_i32_sub" i_llc
  in
  let i_ctx, i_routine =
    Context.link
      (Context.compile_lowered
         ~lowered_transform:(fun o -> [ o ])
         (Context.auto ())
         (Context.lowering_as_written ~name:"srl_i32_sub" i_opt))
  in
  let min_i32 = Int32.to_float Int32.min_value in
  let i_ctx =
    Context.set_values i_ctx i_acc [| -1.0 |] |> fun c ->
    Context.set_values c i_x [| min_i32; 7.0 |]
  in
  let i_ctx = Context.run i_ctx i_routine in
  Context.sync i_ctx;
  let got_i32 = (Context.get_values i_ctx i_acc).(0) in
  (* (-1) - (-2147483648) = 2147483647; 2147483647 - 7 = 2147483640. *)
  let exp_i32 = Int32.to_float Int32.(max_value - 7l) in
  p "int32 Sub reduction stays Sub and executes INT_MIN subtraction without overflow"
    (count_binop Ir.Ops.Sub i_opt.LL.llc = 1 && Float.equal got_i32 exp_i32);

  (* Control 4: embedding-gradient [Set_dynamic] scatter (the seg202 shape) cannot be localized and
     retains its volatile RMW read on Metal. *)
  let emb_v = 4 and emb_d = 4 and emb_s = 4 in
  let w_emb =
    Operation.init ~l:"srl_emb_w" ~prec:Ir.Ops.single ~i:[ emb_v ] ~o:[ emb_d ]
      ~f:(fun idx -> Ll_test.weighted ~weights:[| 5; 3 |] ~modulus:19 ~offset:1.0 ~stride:0.25 idx)
      ~grad_spec:Tensor.Require_grad ()
  in
  let id_ints = [| 1; 3; 1; 0 |] in
  let ids_ba =
    let g = Bigarray.Genarray.create Bigarray.Int32 Bigarray.c_layout [| emb_s |] in
    Array.iteri id_ints ~f:(fun k id -> Bigarray.Genarray.set g [| k |] (Int32.of_int_trunc id));
    Ir.Ndarray.as_array Ir.Ops.Uint32 g
  in
  let ids_t = NTDSL.wrap ~l:"srl_emb_ids" ~b:[ emb_s ] ~o:[] ids_ba () in
  let oh = Nn_blocks.one_hot_of_ids ~num_classes:emb_v ids_t in
  let dy_emb_vals =
    Array.init (emb_s * emb_d) ~f:(fun k ->
        Ll_test.weighted ~weights:[| 7; 11 |] ~modulus:23 ~offset:1.0 ~stride:0.5
          [| k / emb_d; k % emb_d |])
  in
  let dy_emb =
    NTDSL.ndarray dy_emb_vals ~label:[ "srl_emb_dy" ] ~batch_dims:[ emb_s ] ~output_dims:[ emb_d ]
      ()
  in
  let%op emb_y = w_emb * oh in
  let%op emb_loss = (emb_y *. dy_emb) ++ "... => 0" in
  let w_emb_grad = (Option.value_exn ~here:[%here] w_emb.Tensor.diff).Tensor.grad in
  let emb_comp =
    Train.grad_update emb_loss
    |> Ir.Assignments.with_requests [ (w_emb_grad, Materialize); (w_emb_grad, Observe) ]
  in
  let emb_ctx, emb_routine =
    Context.compile ~name:"srl_dyn_scatter" (Context.auto ()) emb_comp Idx.Empty
  in
  let emb_ctx = Context.run emb_ctx emb_routine in
  Context.sync emb_ctx;
  let got_emb_grad = Context.get_values emb_ctx w_emb_grad in
  let exp_emb_grad =
    let out = Array.create ~len:(emb_d * emb_v) 0.0 in
    for s = 0 to emb_s - 1 do
      let v = id_ints.(s) in
      for d = 0 to emb_d - 1 do
        out.((d * emb_v) + v) <- out.((d * emb_v) + v) +. dy_emb_vals.((s * emb_d) + d)
      done
    done;
    out
  in
  p_all2 "dynamic Set_dynamic embedding scatter matches host scatter oracle bitwise" got_emb_grad
    exp_emb_grad ~f:bitwise;
  let dyn_segments =
    List.filter emb_routine.Context.segments ~f:(fun seg ->
        Ll_test.count_stmt seg.LL.llc ~f:(function
          | LL.Set_dynamic { tn; _ } -> Tn.equal tn w_emb_grad
          | _ -> false)
        >= 1)
  in
  p "dynamic embedding backward compiles a Set_dynamic targeting the embedding gradient"
    (not (List.is_empty dyn_segments));
  let emb_idents =
    let prefix = (Context.backend_facts_of_name backend_name).Ir.Backend_intf.node_ident_prefix in
    List.map dyn_segments ~f:(fun seg ->
        prefix ^ LL.get_ident_within_code ~no_dots:true [| seg.LL.llc |] w_emb_grad)
  in
  let metal_leg = Verdict.leg ~when_:metal_here ~on:"metal" () in
  in_leg ~leg:metal_leg
    "dynamic Set_dynamic embedding scatter retains a Metal volatile RMW read on the embedding \
     gradient (seg202 class)" (fun label ->
      p_exists label emb_routine.Context.volatility.entries ~f:(fun (_kernel, site) ->
          match site with
          | CS.Volatile_rmw_reads ident -> List.mem emb_idents ident ~equal:String.equal
          | CS.Volatile_accumulation_reads _ | CS.Plain_accumulator _ -> false))
