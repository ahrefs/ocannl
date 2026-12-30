(* gh-ocannl-2543: pin the seeded leaf separately from the family search. The latter could already
   choose an MMA tile where the shipped seed was scalar. *)
open Base
open Ocannl
open Ocannl.Operation.DSL_modules
open Verdict.Claims
module BI = Ir.Backend_intf
module LL = Ir.Low_level
module Ops = Ir.Ops

(* The sm_120 pricing used by model_load_tiebreak's QKV case. *)
let rog =
  {
    BI.no_hardware_limits with
    max_threads_per_workgroup = Some 1024;
    max_workgroup_memory_bytes = Some 49152;
    max_workgroup_dims = Some (1024, 1024, 64);
    max_grid_yz = Some 65535;
    simdgroup_width = Some 32;
    mma = Ir.Cuda_mma.capability ~cc:120;
    peak_flops = Some 1.5e13;
    peak_memory_bandwidth = Some 8e12;
    untimed =
      BI.seal_untimed
        {
          BI.no_untimed_limits with
          cache_capacity_bytes = Some (12 * 1024 * 1024 * 1024);
          cache_bandwidth = Some 1.8e12;
          max_resident_threads = Some (46 * 1536);
          issue_rate = Some 8.2e12;
          dram_bandwidth = Some 6e11;
          multiprocessors = Some 46;
          fill_threads = Some 256;
          fill_lane_width = Some 32;
          transaction_rate = Some 1e12;
          staged_copy_rate = Some 1.6e12;
          shared_load_rate = Some 2.5e12;
          barrier_rate = Some 2.5e11;
          mma_rate = Some 1.38e13;
          device_gather_rate = Some 4.1e10;
        };
  }

(* Make the structural exclusions observable even where delivery alone favors scalar. *)
let favorable =
  Limits_fixtures.with_untimed { rog with peak_flops = Some 1e14 } (fun u ->
      { u with issue_rate = Some 1e12; mma_rate = Some 1e14 })

let target = Ll_test.cuda_model_target ~limits:rog ()

let capabilities =
  {
    target.mt_capabilities with
    accum_prec =
      (function
      | Ops.Bfloat16_prec _ -> Ops.single
      | Ops.Half_prec _ when Ir.Cuda_mma.fp16_accum_wide () -> Ops.single
      | p -> p);
    mma_arm = Ir.Cuda_mma.mma_arm ~cc:120;
    mma_operand_loads = Ir.Cuda_mma.operand_loads ~cc:120;
    mma_operand_fragments = Ir.Cuda_mma.operand_fragments ~cc:120;
    mma_accepts =
      (fun ~d_prec:_
        ~a_prec:_
        ~b_prec:_
        ~ta:_
        ~tb:_
        ~m:_
        ~n:_
        ~k:_
        ~fragment_target:_
        ~d:_
        ~a:_
        ~b:_
      -> true);
  }

let ids = ref 254300

let product ?(batch = 1) ?(m = 1024) ?(n = 256) ?(k = 256) ?(prec = Ops.half) ?(d_prec = Ops.single)
    ?(mixed = false) ?(rounded = false) ?(extra = `None) () =
  let open Ll_test in
  let node prec dims label =
    Int.incr ids;
    node_factory ~prec ~first_id:!ids ~dims () label
  in
  let dims x y = if batch = 1 then [| x; y |] else [| batch; x; y |] in
  let a = node (if rounded then single else prec) (dims m k) "a"
  and b = node (if mixed then single else prec) [| k; n |] "b"
  and d = node d_prec (dims m n) "d" in
  let z = sym () and i = sym () and j = sym () and r = sym () in
  let ix x y = if batch = 1 then [| iter x; iter y |] else [| iter z; iter x; iter y |] in
  let x =
    if rounded then LL.Round_read (LL.Read_get (a, Ir.Indexing.Index_vec.of_array (ix i r)), prec)
    else get a (ix i r)
  in
  let dot =
    loop_n i m
      (loop_n j n
         (loop_n r k
            (set d (ix i j)
               (LL.Ternop
                  ( Ops.FMA,
                    (x, d_prec),
                    (get b [| iter r; iter j |], d_prec),
                    (get d (ix i j), d_prec) )))))
  in
  let dot = if batch = 1 then dot else loop_n z batch dot in
  let c = node single [| m; n |] "c" in
  let other_zero () =
    let u = sym () and v = sym () in
    loop_n u m (loop_n v n (set c [| iter u; iter v |] (LL.Constant 0.)))
  in
  let code =
    match extra with
    | `None -> dot
    | `Own -> seq (zero d) dot
    | `Foreign -> seq (other_zero ()) dot
    | `Trailing -> seq dot (other_zero ())
    | `Pointwise ->
        let u = sym () and v = sym () in
        let uv = [| iter u; iter v |] in
        seq dot (loop_n u m (loop_n v n (set c uv (mul (get d uv) (get d uv)))))
  in
  optimize
    ~requests:[ (a, Materialize); (b, Materialize); (c, Materialize); (d, Materialize) ]
    ~name:"sma" ~accum_prec:capabilities.accum_prec code

let seed ?(caps = capabilities) limits o =
  Autotune.seeded_params ~capabilities:caps ~limits ~min_reduction:1 o

let plan ?seed_gate ?(accum_prec = capabilities.accum_prec) limits o =
  match
    Autotune.seeded_plan ?seed_gate ~capabilities ~facts:target.mt_facts ~limits ~accum_prec
      ~static_indices:[] o
  with
  | Some { sp_segments = Some (_, ds); _ } -> (
      match
        List.filter_map ds ~f:(function
          | Autotune.Seeded_sketch { params; _ } -> Some params
          | _ -> None)
      with
      | [ p ] -> Some p
      | _ -> None)
  | _ -> None

let check name f choice =
  Stdio.eprintf "%s -> %s (not part of the golden)\n%!" name
    (Option.value_map choice ~default:"no single seed" ~f:Autotune.sketch_params_label);
  p name (Option.exists choice ~f)

let scalar name = check name Autotune.scalar_blocktile
let staged (q : Autotune.sketch_params) = q.sk_mma && q.sk_bk > 0 && Option.is_none q.sk_swizzle
let matrix name = check name staged

let check_seeds () =
  let fp8 = product ~prec:Ops.fp8 ~m:8192 ~n:32 ~k:4096 () in
  check "fp8mm auto seeds the staged 32-row matrix tile"
    (fun q -> staged q && q.sk_bm = 32)
    (plan rog fp8);
  matrix "fp8mm threshold seeds a matrix tile" (seed rog fp8);
  let deep = product () in
  check "fitted f16 logits use a staged batch grid"
    (fun q -> staged q && q.sk_batch_grid)
    (plan rog (product ~batch:8 ~m:128 ~n:1024 ~d_prec:Ops.half ()));
  matrix "a pure f16 product can win" (seed favorable deep);
  matrix "a covering zero belongs to its product" (seed favorable (product ~extra:`Own ()));
  matrix "rounded f16 reads qualify" (seed favorable (product ~rounded:true ()));
  check "batched bf16 launches a matrix grid"
    (fun q -> staged q && q.sk_batch_grid)
    (seed favorable (product ~batch:8 ~m:128 ~prec:Ops.bfloat16 ()));
  matrix "the first winning attention depth qualifies" (seed favorable (product ~k:128 ()));
  scalar "short K keeps scalar" (seed favorable (product ~k:32 ()));
  scalar "pointwise companion keeps scalar" (seed favorable (product ~extra:`Pointwise ()));
  scalar "foreign zero keeps scalar" (seed favorable (product ~extra:`Foreign ()));
  scalar "trailing zero keeps scalar" (seed favorable (product ~extra:`Trailing ()));
  scalar "the fitted price keeps a deep f16 projection scalar" (seed rog deep);
  scalar "low-fill wgrad keeps scalar" (seed rog (product ~m:256 ~n:256 ~k:1024 ()));
  scalar "mixed f16 and f32 keeps scalar" (seed favorable (product ~mixed:true ()));
  Utils.with_stated_config
    [ ("tf32_matmuls", "true") ]
    (fun () ->
      scalar "f32 stays scalar even with TF32" (seed favorable (product ~prec:Ops.single ())));
  scalar "narrow accumulator keeps scalar"
    (seed ~caps:{ capabilities with accum_prec = Fn.id } favorable (product ~d_prec:Ops.half ()));
  scalar "a narrow scheduling accumulator keeps scalar"
    (plan ~accum_prec:Fn.id favorable (product ~d_prec:Ops.half ()));
  scalar "declined emission keeps scalar"
    (seed ~caps:{ capabilities with mma_accepts = BI.no_codegen_capabilities.mma_accepts } rog fp8);
  Utils.with_stated_config
    [ ("model_default_tensorize", "false") ]
    (fun () -> scalar "tensorization off keeps scalar" (plan rog fp8));
  List.iter
    [
      ("no compute ceiling", { rog with peak_flops = None });
      ("no matrix rate", Limits_fixtures.with_untimed rog (fun u -> { u with mma_rate = None }));
      ( "no copy rate",
        Limits_fixtures.with_untimed rog (fun u -> { u with staged_copy_rate = None }) );
      ("no launch fill", Limits_fixtures.with_untimed rog (fun u -> { u with fill_threads = None }));
      ( "no reuse tier",
        Limits_fixtures.with_untimed rog (fun u ->
            { u with cache_capacity_bytes = None; cache_bandwidth = None }) );
    ]
    ~f:(fun (name, limits) -> scalar (name ^ " keeps scalar") (seed limits fp8));
  match Autotune.seeded_default_gate ~limits:rog with
  | Min_reduction _ -> failwith "expected delivery-ranked gate"
  | Ranked g ->
      matrix "an explicit priced gate owns the matrix rate"
        (plan ~seed_gate:(Ranked g)
           (Limits_fixtures.with_untimed rog (fun u -> { u with mma_rate = None }))
           fp8);
      scalar "an unpriced gate over a rated device keeps scalar"
        (plan ~seed_gate:(Ranked { g with matrix_rate = None }) rog fp8);
      scalar "legacy auto keeps scalar"
        (plan ~seed_gate:(Ranked { g with copy_rate = None }) rog fp8)

let () =
  Utils.with_stated_config
    [ ("model_default_tensorize", "true"); ("fp16_arithmetic", "auto") ]
    check_seeds

(* Positive fp8 quarters make every product and partial sum representable in f32. Use the same price
   on every capable device, but its own hook to compile and run. *)
let () =
  let ctx = Context.auto () in
  let limits = Context.hardware_limits ctx in
  let supported =
    Option.exists limits.mma ~f:(fun mma ->
        List.Assoc.mem mma.mma_staged_layouts
          (BI.Mma_fp8_e5m2, BI.Mma_fp8_e5m2, BI.Mma_f32)
          ~equal:BI.equal_mma_format_triple)
  in
  let leg = Verdict.leg ~when_:supported ~on:(Context.backend_name ctx) () in
  let m = 128 and n = 64 and k = 128 in
  (* A period coprime to 32 makes a repeated K tile distinguishable from its successor. *)
  let init weights = Ll_test.weighted ~weights ~modulus:7 ~offset:1. ~stride:0.25 in
  let x = Ll_test.operand ~b:[] ~o:[ m ] ~i:[ k ] (init [| 1; 3 |])
  and y = Ll_test.operand ~b:[] ~o:[ k ] ~i:[ n ] (init [| 5; 2 |]) in
  let products = Ll_test.matmul_products ~m ~n ~k x y in
  p_all "all fp8 dot products sum exactly in f32" products
    ~f:(Ll_test.exact_partials ~sig_bits:(Ops.significand_bits Ops.single));
  let sums = Array.of_list (List.map products ~f:(List.sum (module Float) ~f:Fn.id)) in
  let run =
    lazy
      (let a = NTDSL.init ~l:"sma_a" ~prec:Ops.fp8 ~i:[ k ] ~o:[ m ] ~f:x ()
       and b = NTDSL.init ~l:"sma_b" ~prec:Ops.fp8 ~i:[ n ] ~o:[ k ] ~f:y () in
       let d = NTDSL.O.(a * b) in
       Ir.Tnode.update_prec d.Tensor.value Ops.single;
       let comp = Train.forward d in
       let seed_gate =
         Autotune.seeded_default_gate
           ~limits:
             (Limits_fixtures.with_untimed favorable (fun u -> { u with multiprocessors = Some 1 }))
       in
       let execute enabled name =
         let ctx, routine =
           Utils.with_stated_config
             [ ("model_default_tensorize", enabled) ]
             (fun () ->
               Autotune.seeded_default ~seed_gate ~name (Context.auto ()) comp Ir.Indexing.Empty)
         in
         let ctx = Context.run ctx routine in
         Context.sync ctx;
         let node = d.Tensor.value in
         let values =
           match Context.observability ctx node with
           | Context.Stored -> Context.get_values ctx node
           | _ -> failwith "expected a stored product"
         in
         Context.release ctx;
         (values, Ll_test.renderings routine.Context.mma)
       in
       let reference, scalar = execute "false" "sma_scalar" in
       let values, emitted = execute "true" "sma_matrix" in
       (reference, scalar, values, emitted))
  in
  in_leg ~leg "fp8 control executes scalar work" (fun label ->
      let _, scalar, _, emitted = Lazy.force run in
      p_empty label ~over:emitted scalar);
  in_leg ~leg "fp8 scalar control matches the host sums" (fun label ->
      let reference, _, _, _ = Lazy.force run in
      p_all2 label reference sums ~f:Float.equal);
  in_leg ~leg "fp8 seed emits matrix work" (fun label ->
      let _, _, _, emitted = Lazy.force run in
      p_all label emitted ~f:Ir.C_syntax.is_tensorized_rendering);
  in_leg ~leg "fp8 products match every scalar cell" (fun label ->
      let reference, _, values, _ = Lazy.force run in
      p_all2 label reference values ~f:(fun x y -> Float.is_finite y && Float.equal x y))
