(* Warp-shuffle rendering of [Workgroup_reduce] accumulation loops (gh-ocannl-462, llm.c's
   warpReduce/blockReduce idiom): executed parity of shuffle-rendered reductions against
   OCaml-computed references, plus structural checks on the generated source.

   Unlike test/operations/hardware_workgroup_reduce.ml, which stages the tree reduction explicitly
   (shared tile + barriers), here a hand-built lowering replaces the lowered serial reduction with a
   single [Workgroup_reduce]-typed loop whose body stays the plain accumulation statement [acc =
   op(acc, contrib(i))] — the renderer owns the communication. On GPU backends (Metal locally, CUDA
   in CI) that renders as the two-phase warp-shuffle pattern ([ocannl_shfl_xor] tree within each
   warp, one shared slot per warp, barrier, first-warp combine); on the C backends the same body
   legally renders as the ordinary serial loop, so every printed boolean holds on every backend.

   Covered: a 4-warp sum (two-phase, with the shared per-warp staging), a single-warp FMA
   dot-product (pure shuffles, no staging), a 2-warp max-reduce (non-Add combine), and the clean
   rejection of a recognized accumulation whose extent does not cover whole warps (GPU) vs. its
   serial execution (CPU).

   Narrow accumulators (gh-ocannl-682) are covered at the end: the shuffle stages the value at the
   backend's accumulator RESIDENCY ([C_syntax_config.accum_prec], gh-ocannl-663) rather than at the
   node's storage precision, so a bf16 reduction on a backend that widens bf16 shuffles f32 and
   narrows once into the cell — the same width its serial rendering accumulates at (bf16 on CUDA,
   and on HIP and Metal since their [Bf16_auto] resolves wide, gh-ocannl-1051 and gh-ocannl-2029).
   Where the residency stays narrow (bf16 on HIP and Metal under [Bf16_narrow]; f16 under
   [Fp16_narrow]) there is nothing wider to shuffle and the rendering keeps refusing loudly.

   f16's residency is a POLICY question (gh-ocannl-680), so it gets both legs: the refusal under
   [Fp16_narrow], and — at the very end of this file, under [Numerics.Fp16_wide] — the twin of the
   bf16 legs, where every backend resolves f16 accumulators to f32 and the shuffle carries float. *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
module Tn = Ir.Tnode
module LL = Ir.Low_level
module Asgns = Ir.Assignments
module Numerics = Ir.Numerics
module Outcome = Ir.Schedule_outcome
module L = Ll_test

let () = Utils.settings.output_debug_files_in_build_directory <- true

open Verdict.Claims

(* Scalar parity: an absolute 1e-3 around the reference. *)
let tol _ = 1e-3
let backend_name = String.lowercase (Utils.get_global_arg ~arg_name:"backend" ~default:"")
let () = Stdio.eprintf "hardware_warp_shuffle: backend=%s (not part of the golden)\n%!" backend_name
let on_gpu = Ir.Backend_intf.binds_hardware_grid (Context.backend_facts_of_name backend_name)
let on_cpu = Ir.Backend_intf.renders_on_host_pool (Context.backend_facts_of_name backend_name)
let codegen_capabilities = Context.codegen_capabilities (Context.auto ())
let single = Ir.Ops.single
let bf16 = Ir.Ops.bfloat16
let half = Ir.Ops.half
let skipped = Verdict.skipped ~backend:backend_name

type rival_values = { once_narrowed : float; storage_tree : float; per_step : float }
type rival_fixture = { n : int; term : int -> float; narrow : float -> float }

let values { once_narrowed; storage_tree; per_step } = [ once_narrowed; storage_tree; per_step ]
let warp_size = 32

(* The renderer owns the stage order. Snapshot every lane before a stage: a lower-half-only shortcut
   would silently assume descending masks even after the renderer changed association. [narrow]
   models the plausible-wrong storage-precision staging register. *)
let reduce_storage_tree ~narrow terms =
  let lanes =
    List.fold
      (Ir.C_syntax.warp_shuffle_stages ~width:(List.length terms))
      ~init:(Array.of_list terms)
      ~f:(fun previous mask ->
        Array.mapi previous ~f:(fun lane value -> narrow (value +. previous.(lane lxor mask))))
  in
  lanes.(0)

let () =
  p_empty "a singleton shuffle phase needs no stages" ~over:[ 1 ]
    (Ir.C_syntax.warp_shuffle_stages ~width:1);
  p_all "shuffle stages refuse nonpositive and non-power-of-two widths" [ -1; 0; 3; 6 ]
    ~f:(fun width ->
      match Ir.C_syntax.warp_shuffle_stages ~width with
      | _ -> false
      | exception Invalid_argument _ -> true)

(* Read calls in the emitted kernel, excluding overload declarations in the prelude. This checks
   both live phase consumers, including their ordering, against the stages the simulator uses. *)
let emitted_shuffle_stages source =
  String.split_lines source
  |> List.filter_map ~f:(fun line ->
      if not (String.is_substring line ~substring:"ocannl_shfl_xor(wred_v_") then None
      else
        let _, after_comma = String.rsplit2_exn line ~on:',' in
        let mask, _ = String.lsplit2_exn after_comma ~on:')' in
        Some (Int.of_string (String.strip mask)))

let has_shuffle_stages source ~warps =
  let expected =
    Ir.C_syntax.warp_shuffle_stages ~width:warp_size @ Ir.C_syntax.warp_shuffle_stages ~width:warps
  in
  List.equal Int.equal (emitted_shuffle_stages source) expected

let render_rivals { n; term; narrow } =
  if n % warp_size <> 0 || not (Int.is_pow2 (n / warp_size)) then
    invalid_arg "warp-shuffle rival fixture must contain a power-of-two number of whole warps";
  let terms = List.init n ~f:term in
  let once_narrowed = narrow (List.fold terms ~init:0.0 ~f:( +. )) in
  let per_step = List.fold terms ~init:0.0 ~f:(fun acc x -> narrow (acc +. x)) in
  let partials =
    List.chunks_of terms ~length:warp_size |> List.map ~f:(reduce_storage_tree ~narrow)
  in
  let storage_tree = reduce_storage_tree ~narrow partials in
  { once_narrowed; storage_tree; per_step }

(* Query the C-syntax accumulator policy itself (gh-ocannl-822). HIP and Metal keep bf16 residency
   under [Bf16_narrow] (not under the default since gh-ocannl-1051 and gh-ocannl-2029), which for
   the shuffle means a loud refusal because no bf16 shuffle overload is advertised. *)
let widens_bf16 =
  not
    (Ir.Ops.equal_prec
       (codegen_capabilities.Ir.Backend_intf.accum_prec Ir.Ops.bfloat16)
       Ir.Ops.bfloat16)

module Generated = Test_utils.Generated

let () = Generated.init ~backend_name

let renders_shuffle ~warps source =
  let logic = Generated.main_logic source in
  has_shuffle_stages logic ~warps
  && Bool.equal (warps > 1) (String.is_substring logic ~substring:"wred_partials_")

let named name (comp : Asgns.comp) : Asgns.comp =
  { comp with asgns = Asgns.Block_comment (name, comp.asgns) }

(* Render the same transformed body as the device leg, in CUDA's dialect on every host. *)
let cuda_render ~name ~transform comp =
  let lower =
    Context.lowered_for_decisions
      ~facts:(Context.backend_facts_of_name "cuda")
      (Context.auto ()) comp Ir.Indexing.Empty
  in
  let batch =
    L.Cuda_like_driver.render_batch ~names:[| name |] Ir.Indexing.Empty
      [| L.sealed (transform lower) |]
      ~includes:"" ~builtins:[] ()
  in
  batch.assemble [ 0 ]

let dropped_zeros = ref []

(* Replace the lowered serial reduction with a single [Workgroup_reduce] accumulation loop over a
   fresh index; the renderer owns the communication. The transform drops the lowered [Zero_out] of
   the accumulator, so un-mark [zero_initialized_by_code], which no longer holds. *)
let reduce_lowering ~n ~body_of (s : Tn.t) (opt : LL.optimized) : LL.optimized =
  let traced_store =
    Map.update opt.traced_store s ~f:(fun prev ->
        {
          (Option.value prev ~default:(LL.default_traced_array s)) with
          LL.zero_initialized_by_code = false;
        })
  in
  let i = L.sym () in
  { opt with llc = L.loop_n ~axis:LL.Workgroup_reduce i n (body_of i); traced_store }

let record_zero s transform opt =
  let opt = transform opt in
  dropped_zeros := s :: !dropped_zeros;
  opt

let reduce_transform ~n ~body_of s = record_zero s (reduce_lowering ~n ~body_of s)

let run_comp_values ~transform comp t =
  let ctx = Context.auto () in
  let lowered = Context.lowered_for_decisions ctx comp Ir.Indexing.Empty in
  let name = Asgns.get_name_exn comp.asgns in
  let ctx, routine = L.link ~ctx ~name ~program:comp (transform lowered) in
  let ctx = Context.run (L.state_dropped_zeros dropped_zeros ctx routine) routine in
  Context.get_values ctx t.Tensor.value

let run_comp ~transform comp t = (run_comp_values ~transform comp t).(0)
let run ~name ~transform t = run_comp ~transform (named name (Train.forward t)) t
let it = L.iter
let f0 = L.fixed 0

let () =
  (* --- Two-phase sum: 128 = 4 warps of 32. --- *)
  let n = 128 in
  let vv = Array.init n ~f:(fun k -> (Float.of_int (k % 21) *. 0.25) -. 2.) in
  let expected_sum = Array.fold vv ~init:0. ~f:( +. ) in
  let v = TDSL.ndarray vv ~label:[ "v" ] ~output_dims:[ n ] () in
  let%op s0 = v ++ "i=>0" in
  let got_serial = run ~name:"wshfl_sum_serial" ~transform:(fun opt -> opt) s0 in
  p_close "serial sum correct" [| got_serial |] [| expected_sum |] ~tol;
  let%op s1 = v ++ "i=>0" in
  let sum_comp = named "sum_wshfl" (Train.forward s1) in
  let sum_transform =
    reduce_lowering ~n s1.Tensor.value ~body_of:(fun i ->
        L.set_at s1.Tensor.value f0
          (L.add (L.get s1.Tensor.value [| f0 |]) (L.get v.Tensor.value [| it i |])))
  in
  p "host CUDA render emits both phases of the four-warp shuffle"
    (match cuda_render ~name:"sum_wshfl" ~transform:sum_transform sum_comp with
    | src -> renders_shuffle ~warps:4 src
    | exception Outcome.Cause_at _ -> false);
  let got = run_comp ~transform:(record_zero s1.Tensor.value sum_transform) sum_comp s1 in
  p_close "warp-shuffle sum parity" [| got |] [| expected_sum |] ~tol;
  (let src = Generated.read "sum_wshfl" in
   let has sub = String.is_substring src ~substring:sub in
   let ok =
     if on_gpu then renders_shuffle src ~warps:4
     else (not (has "ocannl_shfl_xor")) && not (has "wred_partials_")
   in
   p "two-phase shuffle rendering (GPU) or serial fallback (CPU)" ok);

  (* --- Single-warp FMA dot-product: 32 = 1 warp (no staging, no barrier). --- *)
  let m = 32 in
  let av = Array.init m ~f:(fun k -> (Float.of_int (k % 7) *. 0.5) -. 1.) in
  let bv = Array.init m ~f:(fun k -> Float.of_int (k % 5) -. 2.) in
  let expected_dot = Array.fold2_exn av bv ~init:0. ~f:(fun acc a b -> acc +. (a *. b)) in
  let va = TDSL.ndarray av ~label:[ "va" ] ~output_dims:[ m ] () in
  let vb = TDSL.ndarray bv ~label:[ "vb" ] ~output_dims:[ m ] () in
  let%op d1 = va +* "i;i=>0" vb in
  let dot_comp = named "dot_wshfl" (Train.forward d1) in
  let dot_transform =
    reduce_lowering ~n:m d1.Tensor.value ~body_of:(fun i ->
        L.set_at d1.Tensor.value f0
          (Ternop
             ( Ir.Ops.FMA,
               (L.get va.Tensor.value [| it i |], single),
               (L.get vb.Tensor.value [| it i |], single),
               (L.get d1.Tensor.value [| f0 |], single) )))
  in
  p "host CUDA render emits the single-warp shuffle without shared partials"
    (match cuda_render ~name:"dot_wshfl" ~transform:dot_transform dot_comp with
    | src -> renders_shuffle ~warps:1 src
    | exception Outcome.Cause_at _ -> false);
  let got_dot = run_comp ~transform:(record_zero d1.Tensor.value dot_transform) dot_comp d1 in
  p_close "warp-shuffle fma dot parity" [| got_dot |] [| expected_dot |] ~tol;
  (let src = Generated.read "dot_wshfl" in
   let has sub = String.is_substring src ~substring:sub in
   let ok = if on_gpu then renders_shuffle src ~warps:1 else not (has "ocannl_shfl_xor") in
   p "single-warp shuffle rendering (GPU) or serial fallback (CPU)" ok);

  (* --- 2-warp max-reduce: a non-Add combine. The max is positive, so the allocation-zeroed
     accumulator start does not affect the result. --- *)
  let q = 64 in
  let wv = Array.init q ~f:(fun k -> Float.of_int (k * 13 % 29) -. 5.) in
  let expected_max = Array.fold wv ~init:Float.neg_infinity ~f:Float.max in
  let w = TDSL.ndarray wv ~label:[ "w" ] ~output_dims:[ q ] () in
  let%op x1 = w @^^ "i=>0" in
  let got_max =
    run ~name:"max_wshfl"
      ~transform:
        (reduce_transform ~n:q x1.Tensor.value ~body_of:(fun i ->
             L.set_at x1.Tensor.value f0
               (L.binop Ir.Ops.Max (L.get x1.Tensor.value [| f0 |])
                  (L.get w.Tensor.value [| it i |]))))
      x1
  in
  p_close "warp-shuffle max parity" [| got_max |] [| expected_max |] ~tol;

  (* --- A recognized accumulation whose extent (48) does not cover whole warps: the GPU renderer
     must reject it cleanly (binding the index would race); the C backends run it serially. --- *)
  let r = 48 in
  let uv = Array.init r ~f:(fun k -> Float.of_int (k % 11) *. 0.125) in
  let expected_u = Array.fold uv ~init:0. ~f:( +. ) in
  let u = TDSL.ndarray uv ~label:[ "u" ] ~output_dims:[ r ] () in
  let%op y1 = u ++ "i=>0" in
  let transform =
    reduce_transform ~n:r y1.Tensor.value ~body_of:(fun i ->
        L.set_at y1.Tensor.value f0
          (L.add (L.get y1.Tensor.value [| f0 |]) (L.get u.Tensor.value [| it i |])))
  in
  if on_gpu then
    match
      try
        ignore (run ~name:"odd_extent_wshfl" ~transform y1 : float);
        None
      with Invalid_argument msg -> Some msg
    with
    | Some msg ->
        p "non-warp-multiple extent rejected (GPU) or runs serially (CPU)"
          (String.is_substring msg ~substring:"multiple of the warp size")
    | None -> p "non-warp-multiple extent rejected (GPU) or runs serially (CPU)" false
  else
    p_close "non-warp-multiple extent rejected (GPU) or runs serially (CPU)"
      [| run ~name:"odd_extent_wshfl" ~transform y1 |]
      [| expected_u |] ~tol;

  (* --- A recognized accumulation sharing workgroup slot 0 with a LARGER sibling extent: on GPU
     [guard_annotated_extents] wraps the reduce body in the synthetic [If (i < 64)] launch guard,
     and the renderer must still see through it and reject (a plain binding would race the
     accumulator; PR #119 review). The sibling nest is a benign self-copy of the input, so on the C
     backends the whole kernel runs serially with a partial (first-64) sum. --- *)
  let t = 128 in
  let tv = Array.init t ~f:(fun k -> (Float.of_int (k % 17) *. 0.5) -. 3.) in
  let expected_partial = Array.fold (Array.sub tv ~pos:0 ~len:64) ~init:0. ~f:( +. ) in
  let tt = TDSL.ndarray tv ~label:[ "tt" ] ~output_dims:[ t ] () in
  let%op z1 = tt ++ "i=>0" in
  let sibling_transform (opt : LL.optimized) : LL.optimized =
    let traced_store =
      Map.update opt.traced_store z1.Tensor.value ~f:(fun prev ->
          {
            (Option.value prev ~default:(LL.default_traced_array z1.Tensor.value)) with
            LL.zero_initialized_by_code = false;
          })
    in
    dropped_zeros := z1.Tensor.value :: !dropped_zeros;
    let j = L.sym () in
    let i = L.sym () in
    let copy_nest =
      L.loop ~axis:LL.Workgroup ~upto:(t - 1) j
        (L.set_at tt.Tensor.value (it j) (L.get tt.Tensor.value [| it j |]))
    in
    let reduce_nest =
      L.loop ~axis:LL.Workgroup_reduce ~upto:63 i
        (L.set_at z1.Tensor.value f0
           (L.add (L.get z1.Tensor.value [| f0 |]) (L.get tt.Tensor.value [| it i |])))
    in
    { opt with llc = LL.Seq (copy_nest, reduce_nest); traced_store }
  in
  if on_gpu then
    match
      try
        ignore (run ~name:"guarded_extent_wshfl" ~transform:sibling_transform z1 : float);
        None
      with Invalid_argument msg -> Some msg
    with
    | Some msg ->
        p "guarded smaller-extent accumulation rejected (GPU) or runs serially (CPU)"
          (String.is_substring msg ~substring:"cover the whole workgroup")
    | None -> p "guarded smaller-extent accumulation rejected (GPU) or runs serially (CPU)" false
  else
    p_close "guarded smaller-extent accumulation rejected (GPU) or runs serially (CPU)"
      [| run ~name:"guarded_extent_wshfl" ~transform:sibling_transform z1 |]
      [| expected_partial |] ~tol

(* --- gh-ocannl-754: an accumulation the shared width decision recognizes but the shuffle cannot
   render — a Serial level NESTED under the [Workgroup_reduce] one, accumulating into a cell every
   lane shares. Before the decision was shared, the shuffle's own recognizer saw no single statement
   and fell through to the plain hardware binding, under which every lane read-modify-wrote the one
   cell: a race, and a silent one. Now a backend that binds the lane index refuses the level loudly,
   while on the C backends it is a serial nest the localizing peel takes whole. --- *)
let () =
  let n = 32 and inner = 4 in
  let mv =
    Array.init (n * inner)
      ~f:(Ll_test.cycle_flat ~dims:[| n; inner |] ~modulus:13 ~offset:(-6.) ~stride:0.25)
  in
  let expected = Array.fold mv ~init:0. ~f:( +. ) in
  let mx = TDSL.ndarray mv ~label:[ "mx" ] ~output_dims:[ n; inner ] () in
  let%op ms = mx ++ "ij=>0" in
  let comp = named "nested_wshfl" (Train.forward ms) in
  let transform =
    reduce_lowering ~n ms.Tensor.value ~body_of:(fun i ->
        let k = L.sym () in
        L.loop ~upto:(inner - 1) ~axis:LL.Serial k
          (L.set_at ms.Tensor.value f0
             (L.add (L.get ms.Tensor.value [| f0 |]) (L.get mx.Tensor.value [| it i; it k |]))))
  in
  let is_nested_accumulation phase cause =
    match (phase, cause) with
    | ( Outcome.Backend_codegen,
        Outcome.Illegal_schedule { check = "warp_shuffle_nested_accumulation"; _ } ) ->
        true
    | _ -> false
  in
  p "host CUDA render refuses the unguarded nested accumulation"
    (match cuda_render ~name:"nested_wshfl" ~transform comp with
    | _ -> false
    | exception Outcome.Cause_at (phase, cause) -> is_nested_accumulation phase cause);
  p
    "Validated.check refuses the unguarded nested accumulation as Warp_reduce_nested_accumulation \
     under CUDA facts and admits it under CC facts"
    (let lower =
       transform
         (Context.lowered_for_decisions
            ~facts:(Context.backend_facts_of_name "cuda")
            (Context.auto ()) comp Ir.Indexing.Empty)
     in
     let cuda_refused =
       match Ir.Schedule.Validated.check ~facts:(L.cuda_like_legality_facts ()) lower with
       | Error (Ir.Schedule.Warp_reduce_violation (Ir.Schedule.Warp_reduce_nested_accumulation _))
         ->
           true
       | _ -> false
     in
     let cc_ok = Result.is_ok (Ir.Schedule.Validated.check ~facts:(L.cc_legality_facts ()) lower) in
     cuda_refused && cc_ok);
  let claim =
    "an unguarded accumulation nest under the Workgroup_reduce level (a Serial level inside it) is \
     refused loudly where a lane index is bound (GPU) or localized whole as a serial nest (CPU)"
  in
  if on_gpu then (
    let ctx = Context.auto () in
    let lowered = Context.lowered_for_decisions ctx comp Ir.Indexing.Empty in
    match
      L.link_outcome ~ctx ~name:"nested_wshfl" ~program:comp ~provenance:Outcome.User_schedule
        (transform lowered)
    with
    | Error (Outcome.Classified { phase; cause; _ }) -> p claim (is_nested_accumulation phase cause)
    | Error failure -> Outcome.raise_failure failure
    | Ok (ctx, _) ->
        Context.release ctx;
        p claim false)
  else
    p_close claim
      [| run_comp ~transform:(record_zero ms.Tensor.value transform) comp ms |]
      [| expected |] ~tol

(* --- gh-ocannl-1238: a multi-warp reduction's barriers under enclosing control. Past one warp the
   shuffle stages per-warp partials between two barriers -- barriers the IR does not contain, which
   the validator's rule for the IR's own barriers never saw. [Low_level.inserted_collectives] is the
   one notion of which statements insert one, and [validate_parallel] refuses an entry under control
   that is not workgroup-uniform before anything renders. Two hand-built kernels, built serial for
   the optimizer and replaced by their annotated twins ([Ll_test.optimize_scoped]):

   - a guard on a [Grid] symbol puts every lane of a workgroup on the same side of it: the tree is
   admitted, renders, and computes the guarded row sums exactly; - a guard reading a flag that a
   workgroup loop over the SAME symbol set lane-dependently ([flag := i < 32]; the shuffle's only
   workgroup axis is its own) would send lanes 32.. past both barriers the rest wait at: refused,
   typed, by the validator wherever the shuffles are 32 lanes wide, and no kernel source is written.
   The C backends render no barrier and admit it.

   The listing and the validator's verdict are asked at the GPU backends' 32-lane width on every
   backend, so the refusal is pinned on cc too; the compile legs follow the run's backend. --- *)
let wnode = L.node_factory ~first_id:1238000 ~dims:[| 1 |] ()
let reassociable = Ir.Online_softmax.reassociable_local

let refuses_at_32 placements llc =
  match LL.validate_parallel ~warp_size ~reassociable placements llc with
  | () -> None
  | exception Invalid_argument msg -> Some msg

let () =
  (* Uniform: rows j < 3 of a [4; 128] input, summed into a seeded [s]; row 3 keeps its seed. *)
  let rows = 4 and n = 128 in
  let v = wnode ~dims:[| rows; n |] "wg_v" and s = wnode ~dims:[| rows |] "wg_s" in
  List.iter [ v; s ] ~f:L.materialize;
  let v_of j i = Float.of_int (((j * 7) + (i * 3)) % 11) -. 5. in
  let s_seed = [| 0.5; 1.5; 2.5; -7. |] in
  let row_sum j = List.sum (module Float) (List.range 0 n) ~f:(v_of j) in
  let expected =
    Array.init rows ~f:(fun j -> s_seed.(j) +. if j < rows - 1 then row_sum j else 0.)
  in
  p "wshfl_grid_guard: the guarded-off row's terms are nonzero, so a dropped guard shows in it"
    (Float.( <> ) (row_sum (rows - 1)) 0.);
  let j = L.sym () and i = L.sym () in
  let nest ~grid ~reduce =
    L.loop_n ~axis:grid j rows
      (L.if_idx
         (L.lt (L.embed j) (L.ic (rows - 1)))
         (L.loop_n ~axis:reduce i n
            (L.set s [| it j |] (L.add (L.get s [| it j |]) (L.get v [| it j; it i |])))))
  in
  let name = "wshfl_grid_guard" in
  let o =
    L.optimize_scoped ~materialized:[ v; s ] ~name
      ~raw:(nest ~grid:LL.Serial ~reduce:LL.Serial)
      (nest ~grid:LL.Grid ~reduce:LL.Workgroup_reduce)
  in
  p
    "wshfl_grid_guard: the shared notion lists the tree as inserting a barrier, under uniform \
     control"
    (match LL.inserted_collectives ~reassociable ~warp_size o.LL.llc with
    | [ { ic_index; ic_form = LL.Warp_reduce_partials; ic_uniform = true; ic_extent } ] ->
        Ir.Indexing.equal_symbol ic_index i && ic_extent = n
    | _ -> false);
  p "wshfl_grid_guard: the validator admits the tree under a Grid-symbol guard at 32-lane warps"
    (Option.is_none (refuses_at_32 (Ll_test.sealed o).LL.optimize_ctx.placements o.LL.llc));
  let seed =
    [ (v, Array.init (rows * n) ~f:(fun k -> v_of (k / n) (k % n))); (s, Array.copy s_seed) ]
  in
  let got = List.hd_exn (L.execute ~name o ~seed ~read:[ s ]) in
  p_all2 "wshfl_grid_guard: every row holds its seed plus, below the guard, its exact sum" got
    expected ~f:Float.equal;
  let claim = "wshfl_grid_guard: the emitted kernel stages per-warp partials under the guard" in
  if on_gpu then
    p claim
      (let src = Generated.read name in
       has_shuffle_stages src ~warps:(n / warp_size)
       && String.is_substring src ~substring:"wred_partials_")
  else skipped claim

let () =
  (* Lane-dependent: [flag := i < 32] in a workgroup loop over [i], then [if flag] around the tree
     over the same [i].The flag is a [single] local, so its comparison computes at [single] and says
     so: {!Ll_test.lt}'s index-precision annotation would be refused there (gh-ocannl-1709). *)
  let n = 128 in
  let u = wnode ~dims:[| n |] "wf_u" and acc = wnode "wf_acc" and flag_node = wnode "wf_flag" in
  List.iter [ u; acc ] ~f:L.materialize;
  L.virtualize flag_node;
  let flag = LL.get_scope flag_node and i = L.sym () in
  let tree ~i reduce =
    L.loop_n ~axis:reduce i n (L.set_at acc f0 (L.add (L.get acc [| f0 |]) (L.get u [| it i |])))
  in
  (* [tree_i] is the trees' symbol: [i] itself in the annotated kernel, whose point is that the
     tree's lanes are the flag loop's; a fresh one in the serial twin handed to [optimize], whose
     loop-binder lint refuses a symbol two loops bind (gh-ocannl-1402). *)
  let kernel ?(also_unguarded = false) ?(tree_i = i) ~lanes ~reduce () =
    LL.unflat_lines
      ([
         L.declare_local flag;
         L.loop_n ~axis:lanes i n
           (LL.Set_local (flag, L.cmp_at Ir.Ops.single Ir.Ops.Cmplt (L.embed i) (L.ic 32)));
       ]
      @ (if also_unguarded then [ tree ~i:tree_i reduce ] else [])
      @ [ L.if_ (LL.Get_local flag) (tree ~i:tree_i reduce) ])
  in
  let name = "wshfl_flag_guard" in
  let o =
    L.optimize_scoped ~materialized:[ u; acc ] ~name
      ~raw:(kernel ~tree_i:(L.sym ()) ~lanes:LL.Serial ~reduce:LL.Serial ())
      (kernel ~lanes:LL.Workgroup ~reduce:LL.Workgroup_reduce ())
  in
  p
    "wshfl_flag_guard: the shared notion lists the tree as inserting a barrier, under divergent \
     control"
    (match LL.inserted_collectives ~reassociable ~warp_size o.LL.llc with
    | [ { ic_index; ic_form = LL.Warp_reduce_partials; ic_uniform = false; _ } ] ->
        Ir.Indexing.equal_symbol ic_index i
    | _ -> false);
  p_empty "wshfl_flag_guard: a backend rendering no warp shuffles inserts none of those barriers"
    ~over:(LL.inserted_collectives ~reassociable ~warp_size o.LL.llc)
    (LL.inserted_collectives ~reassociable ~warp_size:0 o.LL.llc);
  p "wshfl_flag_guard: the validator refuses the tree at 32-lane warps, naming the inserted barrier"
    (match refuses_at_32 (Ll_test.sealed o).LL.optimize_ctx.placements o.LL.llc with
    | Some msg -> String.is_substring msg ~substring:"inserted workgroup barrier"
    | None -> false);
  (* Copies sharing the symbol (a materializing unroll's shape): one tree unguarded beside one under
     the flag. The renderer meets both by [i], so neither counts as uniform. *)
  p_all
    "wshfl_flag_guard: an unguarded copy of the tree beside a divergent one is not uniform either"
    ~min:2
    (LL.inserted_collectives ~reassociable ~warp_size
       (kernel ~also_unguarded:true ~lanes:LL.Workgroup ~reduce:LL.Workgroup_reduce ()))
    ~f:(fun ic -> not ic.LL.ic_uniform);
  Generated.arm name;
  let outcome =
    Result.bind
      (Context.compile_lowered_outcome
         ~lowered_transform:(fun x -> Ok (Ir.Low_level.Scheduled.whole x))
         ~provenance:Ir.Schedule_outcome.Candidate (Lazy.force L.base_ctx)
         (Context.lowering_as_written ~name o))
      ~f:(Context.link_outcome ~provenance:Ir.Schedule_outcome.Candidate)
  in
  let refused =
    match outcome with
    | Error
        (Ir.Schedule_outcome.Classified
           {
             phase = Ir.Schedule_outcome.Backend_codegen;
             cause =
               Ir.Schedule_outcome.Illegal_schedule
                 { check = "Low_level.validate_parallel"; detail };
             _;
           }) ->
        String.is_substring detail ~substring:"inserted workgroup barrier"
    | Ok _ | Error (Ir.Schedule_outcome.Classified _) | Error (Ir.Schedule_outcome.Fatal _) -> false
  in
  p
    "wshfl_flag_guard: the compile is refused, typed, by the validator where the shuffle renders \
     (GPU), or compiles serially where no barrier is inserted (CPU)"
    (if on_gpu then refused else match outcome with Ok _ -> true | Error _ -> false);
  let claim = "wshfl_flag_guard: the refusal comes before rendering: no kernel source is written" in
  if on_gpu then p claim (not (Stdlib.Sys.file_exists (Generated.path name))) else skipped claim

(* --- gh-ocannl-1334: a single-warp reduction's shuffles under enclosing control. Within one warp
   the tree inserts no barrier, but its [ocannl_shfl_xor] calls still need every lane of the warp: a
   full-mask [__shfl_xor_sync] with a lane missing is undefined on CUDA, and an inactive lane's
   value is undefined on HIP and Metal. [Low_level.inserted_collectives] lists the single-warp tree
   too, judged by WARP uniformity: a workgroup symbol above slot 0 is the same in every lane of a
   warp (the tree spans the whole [.x] dimension in whole warps), a slot-0 symbol, a scope local or
   a memory read is not.

   - one warp per [Workgroup] row, under a guard on the row ([j < 3], [j] at slot 1): uniform within
   each warp though not across the workgroup -- admitted, and every row executes exactly; the same
   kernel at 16-lane warps stages partials between barriers that guard would part, so the listing
   reads the warp's span off the form, not one rule for both; - [flag := i < 16] over the tree's own
   lanes, then [if flag] around the tree: lanes 16.. would leave the rest shuffling with inactive
   lanes -- refused, typed, before rendering wherever the shuffles are 32 lanes wide. --- *)
let () =
  let rows = 4 and n = warp_size in
  let v = wnode ~dims:[| rows; n |] "wr_v" and s = wnode ~dims:[| rows |] "wr_s" in
  List.iter [ v; s ] ~f:L.materialize;
  let v_of j i = Float.of_int (((j * 5) + (i * 3)) % 7) -. 3. in
  let s_seed = [| 0.5; 1.5; 2.5; -7. |] in
  let row_sum j = List.sum (module Float) (List.range 0 n) ~f:(v_of j) in
  let expected =
    Array.init rows ~f:(fun j -> s_seed.(j) +. if j < rows - 1 then row_sum j else 0.)
  in
  p "wshfl_row_guard: the guarded-off row's terms are nonzero, so a dropped guard shows in it"
    (Float.( <> ) (row_sum (rows - 1)) 0.);
  let j = L.sym () and i = L.sym () in
  let nest ~row ~reduce =
    L.loop_n ~axis:row j rows
      (L.if_idx
         (L.lt (L.embed j) (L.ic (rows - 1)))
         (L.loop_n ~axis:reduce i n
            (L.set s [| it j |] (L.add (L.get s [| it j |]) (L.get v [| it j; it i |])))))
  in
  let name = "wshfl_row_guard" in
  let o =
    L.optimize_scoped ~materialized:[ v; s ] ~name
      ~raw:(nest ~row:LL.Serial ~reduce:LL.Serial)
      (nest ~row:LL.Workgroup ~reduce:LL.Workgroup_reduce)
  in
  p
    "wshfl_row_guard: the shared notion lists the single-warp tree as inserting shuffles, uniform \
     within each warp"
    (match LL.inserted_collectives ~reassociable ~warp_size o.LL.llc with
    | [ { ic_index; ic_form = LL.Warp_reduce_shuffle; ic_uniform = true; ic_extent } ] ->
        Ir.Indexing.equal_symbol ic_index i && ic_extent = n
    | _ -> false);
  p
    "wshfl_row_guard: the validator admits the tree under a guard on its warp's row at 32-lane \
     warps"
    (Option.is_none (refuses_at_32 (Ll_test.sealed o).LL.optimize_ctx.placements o.LL.llc));
  p
    "wshfl_row_guard: at 16-lane warps the same tree stages partials between barriers, which the \
     row guard parts: refused"
    ((match LL.inserted_collectives ~reassociable ~warp_size:16 o.LL.llc with
       | [ { ic_form = LL.Warp_reduce_partials; ic_uniform = false; _ } ] -> true
       | _ -> false)
    &&
    match
      LL.validate_parallel ~warp_size:16 ~reassociable (Ll_test.sealed o).LL.optimize_ctx.placements
        o.LL.llc
    with
    | () -> false
    | exception Invalid_argument msg ->
        String.is_substring msg ~substring:"inserted workgroup barrier");
  let seed =
    [ (v, Array.init (rows * n) ~f:(fun k -> v_of (k / n) (k % n))); (s, Array.copy s_seed) ]
  in
  let got = List.hd_exn (L.execute ~name o ~seed ~read:[ s ]) in
  p_all2 "wshfl_row_guard: every row holds its seed plus, below the guard, its exact sum" got
    expected ~f:Float.equal;
  let claim = "wshfl_row_guard: the emitted kernel shuffles within one warp, staging no partials" in
  if on_gpu then
    p claim
      (let src = Generated.read name in
       has_shuffle_stages src ~warps:1 && not (String.is_substring src ~substring:"wred_partials_"))
  else skipped claim

let () =
  (* Lane-dependent: [flag := i < 16] in a workgroup loop over [i], then [if flag] around the
     single-warp tree over the same [i]. *)
  let n = warp_size in
  let u = wnode ~dims:[| n |] "wf32_u"
  and acc = wnode "wf32_acc"
  and flag_node = wnode "wf32_flag" in
  List.iter [ u; acc ] ~f:L.materialize;
  L.virtualize flag_node;
  let flag = LL.get_scope flag_node and i = L.sym () in
  let kernel ~tree_i ~lanes ~reduce =
    LL.unflat_lines
      [
        L.declare_local flag;
        L.loop_n ~axis:lanes i n
          (LL.Set_local (flag, L.cmp_at Ir.Ops.single Ir.Ops.Cmplt (L.embed i) (L.ic (n / 2))));
        L.if_ (LL.Get_local flag)
          (L.loop_n ~axis:reduce tree_i n
             (L.set_at acc f0 (L.add (L.get acc [| f0 |]) (L.get u [| it tree_i |]))));
      ]
  in
  let name = "wshfl_flag_guard32" in
  let o =
    L.optimize_scoped ~materialized:[ u; acc ] ~name
      ~raw:(kernel ~tree_i:(L.sym ()) ~lanes:LL.Serial ~reduce:LL.Serial)
      (kernel ~tree_i:i ~lanes:LL.Workgroup ~reduce:LL.Workgroup_reduce)
  in
  p
    "wshfl_flag_guard32: the shared notion lists the single-warp tree as inserting shuffles, under \
     control divergent within the warp"
    (match LL.inserted_collectives ~reassociable ~warp_size o.LL.llc with
    | [ { ic_index; ic_form = LL.Warp_reduce_shuffle; ic_uniform = false; _ } ] ->
        Ir.Indexing.equal_symbol ic_index i
    | _ -> false);
  p_empty "wshfl_flag_guard32: a backend rendering no warp shuffles inserts none"
    ~over:(LL.inserted_collectives ~reassociable ~warp_size o.LL.llc)
    (LL.inserted_collectives ~reassociable ~warp_size:0 o.LL.llc);
  p
    "wshfl_flag_guard32: the validator refuses the tree at 32-lane warps, naming the inserted \
     shuffles"
    (match refuses_at_32 (Ll_test.sealed o).LL.optimize_ctx.placements o.LL.llc with
    | Some msg -> String.is_substring msg ~substring:"inserted warp shuffles"
    | None -> false);
  Generated.arm name;
  let outcome =
    Result.bind
      (Context.compile_lowered_outcome
         ~lowered_transform:(fun x -> Ok (Ir.Low_level.Scheduled.whole x))
         ~provenance:Ir.Schedule_outcome.Candidate (Lazy.force L.base_ctx)
         (Context.lowering_as_written ~name o))
      ~f:(Context.link_outcome ~provenance:Ir.Schedule_outcome.Candidate)
  in
  let refused =
    match outcome with
    | Error
        (Ir.Schedule_outcome.Classified
           {
             phase = Ir.Schedule_outcome.Backend_codegen;
             cause =
               Ir.Schedule_outcome.Illegal_schedule
                 { check = "Low_level.validate_parallel"; detail };
             _;
           }) ->
        String.is_substring detail ~substring:"inserted warp shuffles"
    | Ok _ | Error (Ir.Schedule_outcome.Classified _) | Error (Ir.Schedule_outcome.Fatal _) -> false
  in
  p
    "wshfl_flag_guard32: the compile is refused, typed, by the validator where the shuffle renders \
     (GPU), or compiles serially where no shuffle is inserted (CPU)"
    (if on_gpu then refused else match outcome with Ok _ -> true | Error _ -> false);
  let claim =
    "wshfl_flag_guard32: the refusal comes before rendering: no kernel source is written"
  in
  if on_gpu then p claim (not (Stdlib.Sys.file_exists (Generated.path name))) else skipped claim

(* --- gh-ocannl-682: narrow accumulators. The shuffle stages the value at the backend's accumulator
   RESIDENCY rather than at the node's storage precision, so a bf16 reduction on a widening backend
   computes the same number its serial rendering does, and a residency that stays narrow is refused
   rather than shuffled at a width no builtin overload covers.

   The terms [1 + (k mod 11)/128] are each exact in bf16 and discriminate all three renderings: over
   32 lanes the exact f32 total 33.2109375 narrows once to 33.25, while a tree staged at bf16 gives
   33 and a per-step read-modify-write of the bf16 cell gives 32.75. Every f32 partial sum here is a
   multiple of 1/128 below 2^15, so the tree's reassociation costs nothing and the claim is bitwise
   rather than approximate. The 128-lane version repeats the pattern — exact total 132.890625,
   narrowed once 133.0, against 132.0 for a bf16 tree and 129.0 for per-step narrowing — and it is
   the one that also stages per-warp partials, so it pins the shared slots' element type too. *)

let bf16_term k = 1.0 +. (Float.of_int (k % 11) /. 128.0)
let narrow_bf16 x = Ir.Ops.bfloat16_to_single (Ir.Ops.single_to_bfloat16 x)
let bf16_1w_fixture = { n = 32; term = bf16_term; narrow = narrow_bf16 }
let bf16_4w_fixture = { n = 128; term = bf16_term; narrow = narrow_bf16 }
let bf16_1w_values = render_rivals bf16_1w_fixture
let bf16_4w_values = render_rivals bf16_4w_fixture

let () =
  let collapsed =
    render_rivals
      { n = 128; term = (fun k -> 1.0 +. (Float.of_int (k % 7) /. 128.0)); narrow = narrow_bf16 }
  in
  p_all2 "the old bf16 128-lane mod7 fixture collapses to 131/131/128"
    (Array.of_list (values collapsed))
    [| 131.; 131.; 128. |] ~f:Float.equal

let bf16_sum ~name ({ n; term; _ } : rival_fixture) =
  let x = NTDSL.init ~l:(name ^ "_x") ~prec:bf16 ~o:[ n ] ~f:(fun idcs -> term idcs.(0)) () in
  let%op s = x ++ "i=>0" in
  Tn.update_prec s.Tensor.value bf16;
  run ~name
    ~transform:
      (reduce_transform ~n s.Tensor.value ~body_of:(fun i ->
           L.set_at s.Tensor.value f0
             (Binop
                ( Ir.Ops.Add,
                  (L.get s.Tensor.value [| f0 |], bf16),
                  (L.get x.Tensor.value [| it i |], bf16) ))))
    s

let claim_bf16_1w =
  "a bf16 single-warp Workgroup_reduce accumulates at the widened residency (32 terms narrow once \
   to 33.25, not the 33 a bf16-staged tree or the 32.75 a per-step narrowing gives)"

let claim_bf16_4w =
  "a bf16 four-warp Workgroup_reduce stages its per-warp partials at the widened residency (128 \
   terms narrow once to 133, not the 132 a bf16-staged tree or the 129 a per-step narrowing gives)"

let claim_bf16_types =
  "the emitted shuffle declares its staging register and its per-warp slots at the residency type, \
   never at bf16 storage"

let claim_narrow_refused =
  "an f16 accumulator whose residency stays narrow, as Fp16_narrow resolves it on every GPU \
   backend, is refused by the warp-shuffle rendering (GPU) or runs serially (CPU)"

let () =
  p_pairwise_distinct "the bf16 single-warp rival-rendering values are pairwise distinct"
    (values bf16_1w_values) ~equal:Float.equal ~to_string:Float.to_string;
  p_pairwise_distinct "the bf16 four-warp rival-rendering values are pairwise distinct"
    (values bf16_4w_values) ~equal:Float.equal ~to_string:Float.to_string;
  let leg = Verdict.leg ~when_:widens_bf16 ~on:backend_name () in
  in_leg ~leg claim_bf16_1w (fun label ->
      p label
        (Float.equal
           (bf16_sum ~name:"bf16_1warp_wshfl" bf16_1w_fixture)
           bf16_1w_values.once_narrowed));
  in_leg ~leg claim_bf16_4w (fun label ->
      p label
        (Float.equal
           (bf16_sum ~name:"bf16_4warp_wshfl" bf16_4w_fixture)
           bf16_4w_values.once_narrowed));
  if on_gpu && widens_bf16 then begin
    let src = Generated.read "bf16_4warp_wshfl" in
    let has sub = String.is_substring src ~substring:sub in
    p claim_bf16_types
      (has "float wred_v_" && has "float wred_partials_"
      && (not (has "__nv_bfloat16 wred_v_"))
      && not (has "__nv_bfloat16 wred_partials_"))
  end
  else skipped claim_bf16_types;
  (* The other half of the gate: under [Fp16_narrow] f16 resolves to itself on every GPU backend
     (CUDA's f16-accumulate wmma triple, RDNA's genuine f16 accumulator variants, MSL's native
     [half] scalar), so there is no wider value to shuffle and the rendering must keep refusing —
     loudly, since binding the index like a plain [Workgroup] axis would race the accumulator. On
     the C backends [warp_size = 0] and the loop is simply serial, which is its correct meaning. The
     leg names [Fp16_narrow] rather than the default: [Fp16_auto] resolves wide on CUDA and HIP
     since gh-ocannl-2195, and under an ambient policy the claim would test whichever mode the
     environment set (gh-ocannl-1078). The wide policy's twin legs are at the end of this file. *)
  let n = 32 in
  let hv = Array.init n ~f:(fun k -> Float.of_int (k % 5) *. 0.5) in
  let expected = Array.fold hv ~init:0. ~f:( +. ) in
  let hx = NTDSL.init ~l:"wshfl_hx" ~prec:half ~o:[ n ] ~f:(fun idcs -> hv.(idcs.(0))) () in
  let%op hs = hx ++ "i=>0" in
  Tn.update_prec hs.Tensor.value half;
  let transform =
    reduce_transform ~n hs.Tensor.value ~body_of:(fun i ->
        L.set_at hs.Tensor.value f0
          (Binop
             ( Ir.Ops.Add,
               (L.get hs.Tensor.value [| f0 |], half),
               (L.get hx.Tensor.value [| it i |], half) )))
  in
  Test_utils.with_policy
    (fun pol -> { pol with Numerics.fp16_arithmetic = Numerics.Fp16_narrow })
    (fun () ->
      if on_gpu then
        match
          try
            ignore (run ~name:"f16_wshfl" ~transform hs : float);
            None
          with Invalid_argument msg -> Some msg
        with
        | Some msg ->
            p claim_narrow_refused (String.is_substring msg ~substring:"accumulator residency")
        | None -> p claim_narrow_refused false
      else
        p_close claim_narrow_refused [| run ~name:"f16_wshfl" ~transform hs |] [| expected |] ~tol)

(* gh-ocannl-682 (Codex review, P1): the widening is sound only where the SERIAL rendering widens
   too, and one class of body it never widens is an RNG-bearing accumulation. An RNG conversion
   picks both its result type and which random bits it consumes from the precision it renders at
   (gh-ocannl-517), so [try_localize_serial_reduce] declines to localize such an update and its
   serial form accumulates in the narrow cell, narrowing on every iteration. Shuffling the same body
   at the residency would accumulate the whole tree wide and narrow once — a change in the
   accumulation WIDTH, not merely its association, which is the one property gh-ocannl-682 exists to
   preserve. So the rendering refuses it wherever the residency is wider than storage.

   At f32/f64 storage the two coincide and nothing is refused, which is why this leg is bf16 and
   runs only where bf16 actually widens. *)
let claim_rng_refused =
  "a bf16 Workgroup_reduce whose contribution mentions an RNG conversion is refused where the \
   residency is wider than storage (GPU) or runs serially (CPU)"

let () =
  let n = 32 in
  (* [Constant_bits] rather than a uint4x32 tensor node: the refusal fires from the contribution's
     SHAPE at codegen, so the leg needs a well-typed RNG conversion, not a live bit source. *)
  let rx = NTDSL.init ~l:"wshfl_rng_x" ~prec:bf16 ~o:[ n ] ~f:(fun idcs -> bf16_term idcs.(0)) () in
  let%op rs = rx ++ "i=>0" in
  Tn.update_prec rs.Tensor.value bf16;
  let transform =
    reduce_transform ~n rs.Tensor.value ~body_of:(fun i ->
        L.set_at rs.Tensor.value f0
          (Binop
             ( Ir.Ops.Add,
               (L.get rs.Tensor.value [| f0 |], bf16),
               ( Binop
                   ( Ir.Ops.Mul,
                     (L.get rx.Tensor.value [| it i |], bf16),
                     ( Unop
                         ( Ir.Ops.Uint4x32_to_prec_uniform1,
                           (Constant_bits (Int64.of_int 0x9E3779B9), Ir.Ops.uint4x32) ),
                       bf16 ) ),
                 bf16 ) )))
  in
  if widens_bf16 && on_gpu then
    match
      try
        ignore (run ~name:"bf16_rng_wshfl" ~transform rs : float);
        None
      with Invalid_argument msg -> Some msg
    with
    | Some msg -> p claim_rng_refused (String.is_substring msg ~substring:"free of RNG conversions")
    | None -> p claim_rng_refused false
  else if on_cpu then
    (* [warp_size = 0] on the C backends: the loop is serial, which is its correct meaning, and the
       refusal has nothing to fire on. Finiteness is all that is claimed — the draw itself is
       gh-ocannl-517's business, not this test's. *)
    p claim_rng_refused (Float.is_finite (run ~name:"bf16_rng_wshfl" ~transform rs))
  else skipped claim_rng_refused

(* --- gh-ocannl-680: the f16 twin of the bf16 legs, under [Numerics.Fp16_wide]. That policy gives
   f16 reduction accumulators f32 residency on EVERY backend, so an f16 [Workgroup_reduce] passes
   the residency gate the leg above pins the refusal of, and shuffles float exactly as bf16 does on
   CUDA. The policy is what changes; the rendering is unchanged, which is the point — the same
   residency staging, the same once-narrowed value, on backends where f16 is the storage precision a
   model actually trains in.

   The terms [1 + (k mod 11)/1024] are the f16 analogue of the bf16 legs' [1 + (k mod 11)/128]:
   1/1024 is ulp(1) at f16's 10 stored mantissa bits as 1/128 is at bf16's 7, so each term is exact
   in f16, while the partial sums are not. The 11-cycle is load-bearing at both widths: at f16's
   finer grid a 7-cycle leaves the four-warp staging indistinguishable from the once-narrowed value;
   at bf16, deriving the actual XOR-tree association exposes the same collision for its old 7-cycle.
   Over 32 lanes the exact f32 total 32.1513671875 narrows once to 32.15625, against 32.125 for a
   tree staged at f16 and 32.09375 for a per-step read-modify-write of the f16 cell; over 128 lanes
   the totals are 128.625 / 128.5 / 128.125, and that case also stages per-warp partials, pinning
   the shared slots' element type. Every f32 partial sum is a multiple of 1/1024 below 2^8, so the
   tree's reassociation is exact and the claims are bitwise rather than approximate. *)

let f16_term =
  let term k = 1.0 +. (Float.of_int (k % 11) /. 1024.0) in
  p_all "f16 shuffle terms have f32-exact partial sums at both warp counts"
    (List.map [ 32; 128 ] ~f:(fun n -> List.init n ~f:term))
    ~f:(Ll_test.exact_partials ~sig_bits:(Ir.Ops.significand_bits Ir.Ops.single));
  term

let narrow_f16 x = Ir.Ops.half_to_single (Ir.Ops.single_to_half x)
let f16_1w_fixture = { n = 32; term = f16_term; narrow = narrow_f16 }
let f16_4w_fixture = { n = 128; term = f16_term; narrow = narrow_f16 }
let f16_1w_values = render_rivals f16_1w_fixture
let f16_4w_values = render_rivals f16_4w_fixture

let () =
  let collapsed =
    render_rivals
      { n = 128; term = (fun k -> 1.0 +. (Float.of_int (k % 7) /. 1024.0)); narrow = narrow_f16 }
  in
  p "the old f16 four-warp mod7 fixture cannot distinguish wide from storage-staged trees"
    (Float.equal collapsed.once_narrowed collapsed.storage_tree
    && not (Float.equal collapsed.once_narrowed collapsed.per_step))

let f16_sum ~name ({ n; term; _ } : rival_fixture) =
  let x = NTDSL.init ~l:(name ^ "_x") ~prec:half ~o:[ n ] ~f:(fun idcs -> term idcs.(0)) () in
  let%op s = x ++ "i=>0" in
  Tn.update_prec s.Tensor.value half;
  run ~name
    ~transform:
      (reduce_transform ~n s.Tensor.value ~body_of:(fun i ->
           L.set_at s.Tensor.value f0
             (Binop
                ( Ir.Ops.Add,
                  (L.get s.Tensor.value [| f0 |], half),
                  (L.get x.Tensor.value [| it i |], half) ))))
    s

let claim_f16_wide_1w =
  "under Fp16_wide an f16 single-warp Workgroup_reduce accumulates at the widened residency (32 \
   terms narrow once to 32.15625, not the 32.125 an f16-staged tree or the 32.09375 a per-step \
   narrowing gives)"

let claim_f16_wide_4w =
  "under Fp16_wide an f16 four-warp Workgroup_reduce stages its per-warp partials at the widened \
   residency (128 terms narrow once to 128.625, not the 128.5 an f16-staged tree or the 128.125 a \
   per-step narrowing gives)"

let claim_f16_wide_types =
  "under Fp16_wide the emitted f16 shuffle declares its staging register and its per-warp slots at \
   the residency type, never at half storage"

let () =
  p_pairwise_distinct "the f16 single-warp rival-rendering values are pairwise distinct"
    (values f16_1w_values) ~equal:Float.equal ~to_string:Float.to_string;
  p_pairwise_distinct "the f16 four-warp rival-rendering values are pairwise distinct"
    (values f16_4w_values) ~equal:Float.equal ~to_string:Float.to_string;
  Test_utils.with_policy
    (fun pol -> { pol with Numerics.fp16_arithmetic = Numerics.Fp16_wide })
    (fun () ->
      p claim_f16_wide_1w
        (Float.equal
           (f16_sum ~name:"f16_wide_1warp_wshfl" f16_1w_fixture)
           f16_1w_values.once_narrowed);
      p claim_f16_wide_4w
        (Float.equal
           (f16_sum ~name:"f16_wide_4warp_wshfl" f16_4w_fixture)
           f16_4w_values.once_narrowed);
      if on_gpu then begin
        let src = Generated.read "f16_wide_4warp_wshfl" in
        let has sub = String.is_substring src ~substring:sub in
        (* "half wred_v_" also catches CUDA's "__half wred_v_" as a substring. *)
        p claim_f16_wide_types
          (has "float wred_v_" && has "float wred_partials_"
          && (not (has "half wred_v_"))
          && not (has "half wred_partials_"))
      end
      else skipped claim_f16_wide_types)

(* --- gh-ocannl-959 (and gh-ocannl-950 before it): the legality of the hardware BINDING, asked of
   the cells the bound threads write. gh-ocannl-754's arm refuses an unguarded nest the shuffle
   cannot render; every other body the peel declines — a sibling statement beside the update, a
   data-dependent guard over it, a lane-pinned update — falls through to the hardware binding, which
   is the correct rendering of an explicitly staged tree ([hardware_workgroup_reduce]) and a silent
   race for a store every lane performs to one cell. What tells the two apart is on the CELL, not on
   the nest and not on whether the store reads its cell: a store under the bound loop to storage the
   lanes share must SEPARATE the lane — two threads never own one cell
   ([Low_level.unseparated_thread_write], the [Affine.separates] query). Mentioning the lane is not
   separating it ([acc[i + j]] under two bound axes collides); a guard pinning the lane to a literal
   is one thread along the lane, and along the lane alone — a second bound axis is still a thread
   the cell must separate. The same question is asked of the kernel's Grid/Workgroup bindings before
   rendering, so a reduction axis retyped to a plain [Workgroup] is refused where it would bind, and
   a [Tile_mma] under a bound reduce lane is judged through the stores its fallback spells
   (gh-ocannl-960). On the C backends [warp_size = 0] and no register binds a Workgroup-kind loop,
   so every level is serial and each body has its serial value. *)

let claim_sibling_refused =
  "a Workgroup_reduce level holding a sibling statement beside a lane-invariant self-updating Set \
   is refused where a lane index is bound (GPU: the cell does not separate the lane) or runs \
   serially (CPU)"

let claim_data_guard_refused =
  "a Workgroup_reduce level holding a data-dependent guard over a lane-invariant self-updating Set \
   is refused where a lane index is bound (GPU: the guard leaves several lanes on the cell) or \
   runs serially (CPU)"

let claim_lane_pin_renders =
  "a lane-invariant self-update under a guard pinning the lane index to a literal is one thread \
   along the lane: it renders with the pinned lane's term where no other axis is bound (GPU) and \
   the serial loop admits the one iteration (CPU)"

let claim_pin_other_axis_refused =
  "the same pinned update under a bound Grid axis is refused wherever the grid binds — a hardware \
   register (GPU) or cc's pool of chunks — since lane 0 of every block writes the one device cell \
   (a pin separates its own axis alone), and sums serially over both loops where the grid iterates"

let claim_same_pin_renders =
  "two stores to one device cell pinned to the same lane are one thread along the lane: they \
   render, x[0] + x[1], on every backend"

let claim_outer_pin_narrows =
  "a pin on an enclosing bound axis reaches the reduce level's judgement: acc[i + j] under If (j \
   == 0) is acc[i], each lane its own cell, and the level renders on every backend"

let claim_range_guard_narrows =
  "a range guard narrows the lane's domain for the radix argument: If (i < 16) acc[i + 16 j] \
   separates both bound axes over i < 16 and renders on every backend"

let claim_local_scratch_renders =
  "a self-update of a per-thread local array beside a sibling statement is not a race under a \
   bound Workgroup_reduce (one array per lane): it renders, and lane 0's fold reads its own \
   scratch"

let claim_extent_one_renders =
  "a bound Workgroup_reduce of extent one is one thread along the lane: the sibling body renders \
   with the one term on every backend"

let claim_projection_store_refused =
  "a lane-invariant store whose value discards the cell's old value (Arg2) is still a store every \
   lane performs to one cell: refused where a lane index is bound (GPU: a write-write race, \
   whatever the bytes) or the serial store of 3 (CPU)"

let claim_staged_form_renders =
  "the sound single-lane form — per-lane cells combined under lane-selecting guards and a plain \
   pinned final store — is not a race: it renders and matches the sum on GPU and CPU"

let claim_dead_loop_renders =
  "a self-update inside a dead inner loop (to_ < from_) beside a sibling performs no accesses: the \
   level renders and the cell keeps its zero"

let claim_false_guard_renders =
  "a self-update under a statically false guard beside a sibling executes nothing: the level \
   renders and the cell keeps its zero"

let claim_mention_not_injective_refused =
  "acc[i + j] += x[j, i] under a bound Workgroup j and a bound Workgroup_reduce i mentions both \
   axes yet threads (0, 1) and (1, 0) share acc[1]: refused where the axes bind (GPU) or the \
   serial anti-diagonal sums (CPU)"

let claim_injective_map_renders =
  "acc[2 * i + j] += x[j, i] under the same two bound axes separates both (the mixed-radix \
   injectivity the engine proves): each thread owns its cell and the level renders on every \
   backend"

let claim_plain_workgroup_reduction_refused =
  "a reduction axis retyped to a plain Workgroup (out[r] += x[r, k] under a bound k) is refused \
   before rendering where the axis binds (GPU) or serializes to the row sums (CPU)"

let claim_dynamic_static_slot_renders =
  "a dynamic scatter whose static slot is the lane (a[i, dyn 0] = x[i, 0]) separates the lane by \
   its static slots alone: it renders on every backend"

let claim_dynamic_lane_invariant_refused =
  "a dynamic scatter whose static slots are lane-invariant (a[dyn 0, 0] = x[i, 0]) may land every \
   lane on one cell: refused where a lane index is bound (GPU) or the last serial store (CPU)"

let claim_vec_aligned_runs_render =
  "a vector store whose base is a multiple of its length (s[4 i .. 4 i + 3] = uniform(bits)) \
   writes aligned per-lane blocks: it renders, every lane's block holding the same draw, on every \
   backend"

let claim_vec_lane_invariant_refused =
  "a vector store at a lane-invariant base (s[0 .. 3] = uniform(bits)) is every lane's store of \
   the same four cells: refused where a lane index is bound (GPU) or the serial draw (CPU)"

let claim_tile_mma_refused =
  "a Tile_mma under a bound Workgroup_reduce whose accumulator tile omits the reduce lane is \
   judged through its fallback's stores and refused where the lane binds (GPU: every simdgroup \
   would accumulate into the one tile) or accumulates once per serial iteration (CPU)"

let () =
  let n = 32 in
  let gv = Array.init n ~f:(fun k -> (Float.of_int (k % 9) *. 0.5) -. 2.) in
  (* One forward computation per tensor: a tensor's forward code is consumed once, and both the
     device run and the host query below read it. *)
  let comps = Hashtbl.create (module Tn) in
  let comp_of ~name t =
    Hashtbl.find_or_add comps t.Tensor.value ~default:(fun () -> named name (Train.forward t))
  in
  let run_values ~name ~transform t = run_comp_values ~transform (comp_of ~name t) t in
  let refused ~name ~transform t =
    try
      ignore (run_values ~name ~transform t : float array);
      None
    with Invalid_argument msg -> Some msg
  in
  let update s x i = L.set_at s f0 (L.add (L.get s [| f0 |]) (L.get x [| it i |])) in
  (* A refusal is the typed [hardware_binding_race] cause, [Invalid_argument] at the compile
     boundary; the phrase is the rule's own statement of what went wrong. *)
  let refusal_phrase = "from more than one thread" in
  (* gh-ocannl-1780 / gh-ocannl-1463: the same bodies, validated under CUDA legality facts on this
     host ([Ll_test.cuda_like_binding_race], via [Schedule.Validated.check] with zero rendering),
     whatever the backend: the binding-race premise of the device legs, which per-PR CI (cc) can
     otherwise not check -- no register binds a Workgroup loop there. Each body is recorded with the
     device verdict its claim states, and judged at the end of this block in two directions: a query
     that always refused would fail the valid bodies, one that never did the racing ones. A
     validation failing for any other reason is recorded as neither. *)
  let host_refused = ref [] and host_valid = ref [] in
  let host_query ~into ~name ~transform t =
    let verdict =
      match
        Ll_test.cuda_like_binding_race ~name
          (transform
             (Context.lowered_for_decisions (Context.auto ()) (comp_of ~name t) Ir.Indexing.Empty))
      with
      | Some detail -> `Race detail
      | None -> `Valid
      | exception e -> `Failed (Exn.to_string e)
    in
    into := (name, verdict) :: !into
  in
  let refused_leg ?(index = 0) claim ~name ~transform t ~cpu_value =
    host_query ~into:host_refused ~name ~transform t;
    if on_gpu then
      match refused ~name ~transform t with
      | Some msg -> p claim (String.is_substring msg ~substring:refusal_phrase)
      | None -> p claim false
    else if on_cpu then
      p_close claim [| (run_values ~name ~transform t).(index) |] [| cpu_value |] ~tol
    else skipped claim
  in
  let renders_leg ?(index = 0) claim ~name ~transform t ~value =
    host_query ~into:host_valid ~name ~transform t;
    if on_gpu || on_cpu then
      p_close claim [| (run_values ~name ~transform t).(index) |] [| value |] ~tol
    else skipped claim
  in
  (* Replace the lowered code with a hand-built nest over the value node [s] (dropping the lowered
     [Zero_out], hence un-marking [zero_initialized_by_code] and recording the node as
     [reduce_transform] does). *)
  let replace ~s ~llc_of (opt : LL.optimized) : LL.optimized =
    let traced_store =
      Map.update opt.LL.traced_store s ~f:(fun prev ->
          {
            (Option.value prev ~default:(LL.default_traced_array s)) with
            LL.zero_initialized_by_code = false;
          })
    in
    dropped_zeros := s :: !dropped_zeros;
    { opt with llc = llc_of (); traced_store }
  in
  let pin i body : LL.t = L.if_idx (L.eq (L.embed i) (L.ic 0)) body in
  (* Sibling: a per-lane store into a fresh kernel-local array, registered in the traced store the
     way [hardware_workgroup_reduce] registers its tile. Per-lane, so the sibling itself is no race;
     it is what keeps the level from being a single accumulation statement. *)
  let side =
    Tn.create (Tn.Specified single) ~id:999005 ~label:(Tn.Label.of_string "race_side")
      ~unpadded_dims:(lazy [| n |])
      ~padding:(lazy None)
      ()
  in
  Tn.update_memory_mode side Tn.Local (Site "992:test-setup");
  let with_side opt =
    {
      opt with
      LL.traced_store = Map.set opt.LL.traced_store ~key:side ~data:(LL.default_traced_array side);
    }
  in
  let side_store x i = L.set_at side (it i) (L.get x [| it i |]) in
  let sx = TDSL.ndarray gv ~label:[ "race_sx" ] ~output_dims:[ n ] () in
  let%op ss = sx ++ "i=>0" in
  let sibling_transform opt =
    reduce_transform ~n ss.Tensor.value (with_side opt) ~body_of:(fun i ->
        LL.Seq (update ss.Tensor.value sx.Tensor.value i, side_store sx.Tensor.value i))
  in
  let expected_sum = Array.fold gv ~init:0. ~f:( +. ) in
  refused_leg claim_sibling_refused ~name:"race_sibling_wshfl" ~transform:sibling_transform ss
    ~cpu_value:expected_sum;
  (* Data guard: the update admitted only for positive terms. *)
  let dx = TDSL.ndarray gv ~label:[ "race_dx" ] ~output_dims:[ n ] () in
  let%op ds = dx ++ "i=>0" in
  let data_guard_transform =
    reduce_transform ~n ds.Tensor.value ~body_of:(fun i ->
        L.if_
          (L.binop Ir.Ops.Cmplt (L.c 0.) (L.get dx.Tensor.value [| it i |]))
          (update ds.Tensor.value dx.Tensor.value i))
  in
  let expected_positive =
    Array.fold gv ~init:0. ~f:(fun acc x -> if Float.(x > 0.) then acc +. x else acc)
  in
  refused_leg claim_data_guard_refused ~name:"race_data_guard_wshfl" ~transform:data_guard_transform
    ds ~cpu_value:expected_positive;
  (* A pin is one thread along its axis: [If (i == 0) s[0] += x[i]] under the one bound lane is lane
     0 of the one block, and renders. *)
  let px = TDSL.ndarray gv ~label:[ "race_px" ] ~output_dims:[ n ] () in
  let%op ps = px ++ "i=>0" in
  let pinned_transform =
    reduce_transform ~n ps.Tensor.value ~body_of:(fun i ->
        pin i (update ps.Tensor.value px.Tensor.value i))
  in
  renders_leg claim_lane_pin_renders ~name:"race_pinned_wshfl" ~transform:pinned_transform ps
    ~value:gv.(0);
  (* ... and along its axis alone: under a Grid of two blocks the pinned update is lane 0 of each
     block, both on the one device cell. The Grid binding is judged before rendering. *)
  let pgx = TDSL.ndarray gv ~label:[ "race_pgx" ] ~output_dims:[ n ] () in
  let%op pgs = pgx ++ "i=>0" in
  let pin_grid_transform =
    replace ~s:pgs.Tensor.value ~llc_of:(fun () ->
        let b = L.sym () and i = L.sym () in
        L.loop ~upto:1 ~axis:LL.Grid b
          (L.loop ~upto:(n - 1) ~axis:LL.Workgroup_reduce i
             (pin i (update pgs.Tensor.value pgx.Tensor.value i))))
  in
  (* On cc the same Grid loop renders as pool chunks wherever a pool was probed, and that binding is
     judged like a register's; without a pool it iterates. *)
  (* Which branch this run took is on stderr, not in the golden. *)
  if on_cpu then
    Stdio.eprintf "cc pool-parallel grid: %b (not part of the golden)\n%!"
      (Context.Cc_backend.pool_parallel_grid ());
  host_query ~into:host_refused ~name:"race_pin_grid_wshfl" ~transform:pin_grid_transform pgs;
  if on_gpu || (on_cpu && Context.Cc_backend.pool_parallel_grid ()) then
    (* The pool-launch work floor ([cc_grid_min_updates], gh-ocannl-1564) would keep this two-chunk
       launch serial, and then nothing binds the grid to judge: the leg pins the binding rule, so
       the floor is disabled for its compile. *)
    let outcome =
      Utils.with_stated_config
        [ ("cc_grid_min_updates", "0") ]
        (fun () -> refused ~name:"race_pin_grid_wshfl" ~transform:pin_grid_transform pgs)
    in
    match outcome with
    | Some msg -> p claim_pin_other_axis_refused (String.is_substring msg ~substring:refusal_phrase)
    | None -> p claim_pin_other_axis_refused false
  else if on_cpu then
    p_close claim_pin_other_axis_refused
      [| (run_values ~name:"race_pin_grid_wshfl" ~transform:pin_grid_transform pgs).(0) |]
      [| 2. *. gv.(0) |]
      ~tol
  else skipped claim_pin_other_axis_refused;
  (* A pin is one thread along its axis: two stores under the same pin are that thread in program
     order. (What OTHER statements' threads do to the pinned cell is dependence analysis over
     barrier regions, outside the binding rule — the tensorized pipeline zeroes on every lane and
     stores back from lane 0 across the intrinsic's barrier.) *)
  let store_at s v : LL.t = L.set_at s f0 v in
  let pin_at i c body : LL.t = L.if_idx (L.eq (L.embed i) (L.ic c)) body in
  let two_pins ~same (s : Tensor.t) (x : Tensor.t) =
    reduce_transform ~n s.Tensor.value ~body_of:(fun i ->
        LL.Seq
          ( pin_at i 0 (store_at s.Tensor.value (L.get x.Tensor.value [| f0 |])),
            pin_at i
              (if same then 0 else 1)
              (store_at s.Tensor.value
                 (L.add (L.get s.Tensor.value [| f0 |]) (L.get x.Tensor.value [| L.fixed 1 |]))) ))
  in
  let spx = TDSL.ndarray gv ~label:[ "race_spx" ] ~output_dims:[ n ] () in
  let%op sps = spx ++ "i=>0" in
  renders_leg claim_same_pin_renders ~name:"race_same_pin_wshfl"
    ~transform:(two_pins ~same:true sps spx) sps
    ~value:(gv.(0) +. gv.(1));
  (* Per-thread local scratch: a self-update of a kernel-local array beside a sibling is one array
     per lane, so it is not a race. The scratch is written, then self-updated, then folded into [s]
     by lane 0 alone with a plain store: [2 * x[0]] on every backend. *)
  let scratch =
    Tn.create (Tn.Specified single) ~id:999006
      ~label:(Tn.Label.of_string "race_scratch")
      ~unpadded_dims:(lazy [| 1 |])
      ~padding:(lazy None)
      ()
  in
  Tn.update_memory_mode scratch Tn.Local (Site "993:test-setup");
  let lx = TDSL.ndarray gv ~label:[ "race_lx" ] ~output_dims:[ n ] () in
  let%op ls = lx ++ "i=>0" in
  let local_transform opt =
    let opt =
      {
        opt with
        LL.traced_store =
          Map.set opt.LL.traced_store ~key:scratch ~data:(LL.default_traced_array scratch);
      }
    in
    reduce_transform ~n ls.Tensor.value opt ~body_of:(fun i ->
        LL.Seq
          ( L.set_at scratch f0 (L.get lx.Tensor.value [| it i |]),
            LL.Seq
              ( update scratch lx.Tensor.value i,
                pin i (L.set_at ls.Tensor.value f0 (L.get scratch [| f0 |])) ) ))
  in
  renders_leg claim_local_scratch_renders ~name:"race_local_wshfl" ~transform:local_transform ls
    ~value:(2. *. gv.(0));
  (* Extent one: a width-one axis is one thread by the engine's own rule. The full operand, not a
     one-element one: a one-element constant is inlined and would not be a kernel parameter for the
     transformed body to read. *)
  let ox = TDSL.ndarray gv ~label:[ "race_ox" ] ~output_dims:[ n ] () in
  let%op os = ox ++ "i=>0" in
  let one_transform opt =
    reduce_transform ~n:1 os.Tensor.value (with_side opt) ~body_of:(fun i ->
        LL.Seq (update os.Tensor.value ox.Tensor.value i, side_store ox.Tensor.value i))
  in
  renders_leg claim_extent_one_renders ~name:"race_extent1_wshfl" ~transform:one_transform os
    ~value:gv.(0);
  (* A projection's discarded operand is no read, and it makes no difference: [s[0] = Arg2 (s[0],
     3)] is a store every lane makes to the one cell. *)
  let px2 = TDSL.ndarray gv ~label:[ "race_px2" ] ~output_dims:[ n ] () in
  let%op ps2 = px2 ++ "i=>0" in
  let projection_transform opt =
    reduce_transform ~n ps2.Tensor.value (with_side opt) ~body_of:(fun i ->
        LL.Seq
          ( L.set_at ps2.Tensor.value f0
              (L.binop Ir.Ops.Arg2 (L.get ps2.Tensor.value [| f0 |]) (L.c 3.)),
            side_store px2.Tensor.value i ))
  in
  refused_leg claim_projection_store_refused ~name:"race_projection_wshfl"
    ~transform:projection_transform ps2 ~cpu_value:3.;
  (* The sound single-lane form, in miniature: a workgroup-shared tile of per-lane cells, each lane
     writing its own cell, a barrier, and lane 0 combining the first two cells with a PLAIN pinned
     store into the device cell. Every store separates the lane (the tile's by its index, the device
     cell's by the pin), so both the GPU hardware binding and cc's serial barrier-fission lowering
     (gh-ocannl-678) render and execute it. *)
  let tile =
    Tn.create (Tn.Specified single) ~id:999007 ~label:(Tn.Label.of_string "race_tile")
      ~unpadded_dims:(lazy [| n |])
      ~padding:(lazy None)
      ()
  in
  Tn.update_memory_mode tile Tn.Local (Site "994:test-setup");
  let hx = TDSL.ndarray gv ~label:[ "race_hx" ] ~output_dims:[ n ] () in
  let%op hs = hx ++ "i=>0" in
  let staged_transform (opt : LL.optimized) =
    let opt =
      {
        opt with
        LL.traced_store = Map.set opt.LL.traced_store ~key:tile ~data:(LL.default_traced_array tile);
      }
    in
    let opt =
      reduce_transform ~n hs.Tensor.value opt ~body_of:(fun i ->
          LL.Seq
            ( L.set_at tile (it i) (L.get hx.Tensor.value [| it i |]),
              LL.Seq
                ( LL.Workgroup_barrier,
                  pin i
                    (L.set_at hs.Tensor.value f0
                       (L.add (L.get tile [| f0 |]) (L.get tile [| L.fixed 1 |]))) ) ))
    in
    { opt with workgroup_shared = Set.add opt.workgroup_shared tile }
  in
  host_query ~into:host_valid ~name:"race_staged_wshfl" ~transform:staged_transform hs;
  if on_gpu || on_cpu then
    p_close claim_staged_form_renders
      [| (run_values ~name:"race_staged_wshfl" ~transform:staged_transform hs).(0) |]
      [| gv.(0) +. gv.(1) |]
      ~tol
  else skipped claim_staged_form_renders;
  (* A dead inner loop performs no accesses: the sibling body with its self-update inside a [to_ <
     from_] loop is not a race, and renders as the sibling store alone. *)
  let zx = TDSL.ndarray gv ~label:[ "race_zx" ] ~output_dims:[ n ] () in
  let%op zs = zx ++ "i=>0" in
  let dead_loop_transform opt =
    reduce_transform ~n zs.Tensor.value (with_side opt) ~body_of:(fun i ->
        let k = L.sym () in
        LL.Seq
          ( L.loop ~from_:1 ~upto:0 ~axis:LL.Serial k (update zs.Tensor.value zx.Tensor.value i),
            side_store zx.Tensor.value i ))
  in
  renders_leg claim_dead_loop_renders ~name:"race_deadloop_wshfl" ~transform:dead_loop_transform zs
    ~value:0.;
  (* A statically false guard executes nothing: the sibling body under [If 0] renders, the cell
     keeping its zero. *)
  let fx = TDSL.ndarray gv ~label:[ "race_fx" ] ~output_dims:[ n ] () in
  let%op fs = fx ++ "i=>0" in
  let false_guard_transform opt =
    reduce_transform ~n fs.Tensor.value (with_side opt) ~body_of:(fun i ->
        LL.Seq
          (L.if_ (L.c 0.) (update fs.Tensor.value fx.Tensor.value i), side_store fx.Tensor.value i))
  in
  renders_leg claim_false_guard_renders ~name:"race_falseguard_wshfl"
    ~transform:false_guard_transform fs ~value:0.;
  (* --- gh-ocannl-959's own shape: a cell mentioning every bound axis is not a per-thread cell. [x]
     is [j: 2; i: 33] so that [acc = x ++ "ji=>i"] has the 33 cells [i + j] reaches; the loops are
     the transform's own, [j] a Workgroup of two and [i] a Workgroup_reduce of a warp. --- *)
  let mv =
    Array.init (2 * 33)
      ~f:(Ll_test.cycle_flat ~dims:[| 2; 33 |] ~modulus:7 ~offset:(-4.) ~stride:0.25)
  in
  let mx = TDSL.ndarray mv ~label:[ "race_mx" ] ~output_dims:[ 2; 33 ] () in
  let%op macc = mx ++ "ji=>i" in
  let two_axes_transform ~cell =
    replace ~s:macc.Tensor.value ~llc_of:(fun () ->
        let j = L.sym () and i = L.sym () in
        L.loop ~upto:1 ~axis:LL.Workgroup j
          (L.loop ~upto:(n - 1) ~axis:LL.Workgroup_reduce i
             (L.set macc.Tensor.value
                [| cell ~i ~j |]
                (L.add
                   (L.get macc.Tensor.value [| cell ~i ~j |])
                   (L.get mx.Tensor.value [| it j; it i |])))))
  in
  let sum_cell ~i ~j = L.aff [ (1, i); (1, j) ] 0 in
  (* Serially, [acc[5] = x[0, 5] + x[1, 4]]. *)
  refused_leg claim_mention_not_injective_refused ~index:5 ~name:"race_two_axes_sum_wshfl"
    ~transform:(two_axes_transform ~cell:sum_cell)
    macc
    ~cpu_value:(mv.(5) +. mv.(33 + 4));
  (* The injective twin: [acc[2 i + j]] over [j < 2] is mixed-radix, and [acc = x ++ "ji=>i"] over
     [x: [2; 64]] has the 64 cells it reaches. [acc[5] = x[1, 2]] on every backend. *)
  let iv =
    Array.init (2 * 64)
      ~f:(Ll_test.cycle_flat ~dims:[| 2; 64 |] ~modulus:11 ~offset:(-4.) ~stride:0.125)
  in
  let ix = TDSL.ndarray iv ~label:[ "race_ix" ] ~output_dims:[ 2; 64 ] () in
  let%op iacc = ix ++ "ji=>i" in
  let injective_transform =
    replace ~s:iacc.Tensor.value ~llc_of:(fun () ->
        let j = L.sym () and i = L.sym () in
        let cell = L.aff [ (2, i); (1, j) ] 0 in
        L.loop ~upto:1 ~axis:LL.Workgroup j
          (L.loop ~upto:(n - 1) ~axis:LL.Workgroup_reduce i
             (L.set iacc.Tensor.value [| cell |]
                (L.add
                   (L.get iacc.Tensor.value [| cell |])
                   (L.get ix.Tensor.value [| it j; it i |])))))
  in
  renders_leg claim_injective_map_renders ~index:5 ~name:"race_two_axes_radix_wshfl"
    ~transform:injective_transform iacc
    ~value:iv.(64 + 2);
  (* The guards enclosing the reduce level reach its judgement: [j] pinned outside the level makes
     [acc[i + j]] a per-lane cell. [acc[5] = x[0, 5]] on every backend. *)
  let ov =
    Array.init (2 * 33)
      ~f:(Ll_test.cycle_flat ~dims:[| 2; 33 |] ~modulus:5 ~offset:(-2.) ~stride:0.5)
  in
  let ox2 = TDSL.ndarray ov ~label:[ "race_ox2" ] ~output_dims:[ 2; 33 ] () in
  let%op oacc = ox2 ++ "ji=>i" in
  let outer_pin_transform =
    replace ~s:oacc.Tensor.value ~llc_of:(fun () ->
        let j = L.sym () and i = L.sym () in
        let cell = L.aff [ (1, i); (1, j) ] 0 in
        L.loop ~upto:1 ~axis:LL.Workgroup j
          (pin j
             (L.loop ~upto:(n - 1) ~axis:LL.Workgroup_reduce i
                (LL.Seq
                   ( L.set oacc.Tensor.value [| cell |]
                       (L.add
                          (L.get oacc.Tensor.value [| cell |])
                          (L.get ox2.Tensor.value [| it j; it i |])),
                     L.set_at side (it i) (L.get ox2.Tensor.value [| it j; it i |]) )))))
  in
  renders_leg claim_outer_pin_narrows ~index:5 ~name:"race_outer_pin_wshfl"
    ~transform:(fun opt -> outer_pin_transform (with_side opt))
    oacc ~value:ov.(5);
  (* A range guard is a domain too: over [i < 16], [acc[i + 16 j]] with [j < 2] is mixed-radix.
     Without the narrowing [(i = 16, j = 0)] and [(i = 0, j = 1)] would meet on [acc[16]]. [acc[21]
     = x[1, 5]] on every backend. *)
  let rgv =
    Array.init (2 * n)
      ~f:(Ll_test.cycle_flat ~dims:[| 2; n |] ~modulus:6 ~offset:(-2.) ~stride:0.25)
  in
  let rgx = TDSL.ndarray rgv ~label:[ "race_rgx" ] ~output_dims:[ 2; n ] () in
  let%op racc = rgx ++ "ji=>i" in
  let range_guard_transform =
    replace ~s:racc.Tensor.value ~llc_of:(fun () ->
        let j = L.sym () and i = L.sym () in
        let cell = L.aff [ (1, i); (16, j) ] 0 in
        L.loop ~upto:1 ~axis:LL.Workgroup j
          (L.loop ~upto:(n - 1) ~axis:LL.Workgroup_reduce i
             (LL.Seq
                ( L.if_idx
                    (L.lt (L.embed i) (L.ic 16))
                    (L.set racc.Tensor.value [| cell |]
                       (L.add
                          (L.get racc.Tensor.value [| cell |])
                          (L.get rgx.Tensor.value [| it j; it i |]))),
                  L.set_at side (it i) (L.get rgx.Tensor.value [| it j; it i |]) ))))
  in
  renders_leg claim_range_guard_narrows ~index:21 ~name:"race_range_guard_wshfl"
    ~transform:(fun opt -> range_guard_transform (with_side opt))
    racc
    ~value:rgv.(n + 5);
  (* A reduction axis bound as a plain Workgroup — the form [reduction_forms]' retype-workgroup
     member runs only where it serializes: [out[r] += x[r, k]] under a bound [k] is every lane on
     [out[r]], and the Grid/Workgroup pass refuses it before anything renders. *)
  let rv =
    Array.init (2 * n) ~f:(Ll_test.cycle_flat ~dims:[| 2; n |] ~modulus:5 ~offset:(-2.) ~stride:0.5)
  in
  let rx = TDSL.ndarray rv ~label:[ "race_rx" ] ~output_dims:[ 2; n ] () in
  let%op rout = rx ++ "rk=>r" in
  let plain_workgroup_transform =
    replace ~s:rout.Tensor.value ~llc_of:(fun () ->
        let k = L.sym () and r = L.sym () in
        L.loop ~upto:(n - 1) ~axis:LL.Workgroup k
          (L.loop ~upto:1 ~axis:LL.Serial r
             (L.set_at rout.Tensor.value (it r)
                (L.add
                   (L.get rout.Tensor.value [| it r |])
                   (L.get rx.Tensor.value [| it r; it k |])))))
  in
  let row1 = Array.fold (Array.sub rv ~pos:n ~len:n) ~init:0. ~f:( +. ) in
  refused_leg claim_plain_workgroup_reduction_refused ~index:1 ~name:"race_plain_workgroup_wshfl"
    ~transform:plain_workgroup_transform rout ~cpu_value:row1;
  (* --- A dynamic scatter is judged by its static slots, over an [n; 1] node. --- *)
  let av = Array.copy gv in
  let ax = TDSL.ndarray av ~label:[ "race_ax" ] ~output_dims:[ n; 1 ] () in
  let%op aa = ax ++ "ij=>ij" in
  let ax2 = TDSL.ndarray av ~label:[ "race_ax2" ] ~output_dims:[ n; 1 ] () in
  let%op aa2 = ax2 ++ "ij=>ij" in
  let scatter ~(target : Tensor.t) ~(source : Tensor.t) ~idcs ~dyn_axis i : LL.t =
    L.scatter ~tn:target.Tensor.value ~idcs ~dyn_axis
      ~dyn_value:(L.ic 0, L.iprec ())
      (L.get source.Tensor.value [| it i; f0 |])
  in
  let scatter_lane_transform =
    reduce_transform ~n aa.Tensor.value ~body_of:(fun i ->
        scatter ~target:aa ~source:ax ~idcs:[| it i; f0 |] ~dyn_axis:1 i)
  in
  renders_leg claim_dynamic_static_slot_renders ~index:3 ~name:"race_scatter_lane_wshfl"
    ~transform:scatter_lane_transform aa ~value:gv.(3);
  let scatter_invariant_transform =
    reduce_transform ~n aa2.Tensor.value ~body_of:(fun i ->
        scatter ~target:aa2 ~source:ax2 ~idcs:[| f0; f0 |] ~dyn_axis:0 i)
  in
  refused_leg claim_dynamic_lane_invariant_refused ~name:"race_scatter_invariant_wshfl"
    ~transform:scatter_invariant_transform aa2
    ~cpu_value:gv.(n - 1);
  (* --- A vector store is judged by its aligned run blocks, over a [4 n] node. The bits are a
     literal, as in the RNG leg above: the store's SHAPE is what the rule judges. --- *)
  let zeros = Array.init (4 * n) ~f:(fun _ -> 0.) in
  let vx = TDSL.ndarray zeros ~label:[ "race_vx" ] ~output_dims:[ 4 * n ] () in
  let%op vs = vx ++ "i=>i" in
  let vx2 = TDSL.ndarray zeros ~label:[ "race_vx2" ] ~output_dims:[ 4 * n ] () in
  let%op vs2 = vx2 ++ "i=>i" in
  let vec_store ~(target : Tensor.t) ~base : LL.t =
    L.set_from_vec ~length:4 ~vec_unop:Ir.Ops.Uint4x32_to_prec_uniform target.Tensor.value
      [| base |]
      (Constant_bits (Int64.of_int 0x9E3779B9), Ir.Ops.uint4x32)
  in
  let in_unit v = Float.(v >= 0. && v < 1.) in
  let vec_aligned_transform =
    reduce_transform ~n vs.Tensor.value ~body_of:(fun i ->
        vec_store ~target:vs ~base:(L.aff [ (4, i) ] 0))
  in
  host_query ~into:host_valid ~name:"race_vec_aligned_wshfl" ~transform:vec_aligned_transform vs;
  if on_gpu || on_cpu then
    let v = run_values ~name:"race_vec_aligned_wshfl" ~transform:vec_aligned_transform vs in
    p claim_vec_aligned_runs_render (in_unit v.(1) && Float.equal v.(1) v.(5))
  else skipped claim_vec_aligned_runs_render;
  let vec_invariant_transform =
    reduce_transform ~n vs2.Tensor.value ~body_of:(fun _i -> vec_store ~target:vs2 ~base:f0)
  in
  host_query ~into:host_refused ~name:"race_vec_invariant_wshfl" ~transform:vec_invariant_transform
    vs2;
  if on_gpu then
    match refused ~name:"race_vec_invariant_wshfl" ~transform:vec_invariant_transform vs2 with
    | Some msg ->
        p claim_vec_lane_invariant_refused (String.is_substring msg ~substring:refusal_phrase)
    | None -> p claim_vec_lane_invariant_refused false
  else if on_cpu then
    let v = run_values ~name:"race_vec_invariant_wshfl" ~transform:vec_invariant_transform vs2 in
    p claim_vec_lane_invariant_refused (in_unit v.(0))
  else skipped claim_vec_lane_invariant_refused;
  (* --- gh-ocannl-960: a [Tile_mma] whose accumulator tile omits the reduce lane above it. The
     tile's cooperating lane [w] is excused (the tile is jointly owned along it); the reduce lane
     [i] is not, and the fallback's [d[r, c] += a[r, l] * b[l, c]] does not separate it. Serially
     the tile accumulates once per [i]: [d[0, 0] = n * (a b)[0, 0]]. --- *)
  let t = 8 in
  let mav =
    Array.init (t * t) ~f:(Ll_test.cycle_flat ~dims:[| t; t |] ~modulus:5 ~offset:(-2.) ~stride:1.)
  in
  let mbv =
    Array.init (t * t) ~f:(Ll_test.cycle_flat ~dims:[| t; t |] ~modulus:3 ~offset:(-1.) ~stride:1.)
  in
  let ma = TDSL.ndarray mav ~label:[ "race_ma" ] ~input_dims:[ t ] ~output_dims:[ t ] () in
  let mb = TDSL.ndarray mbv ~label:[ "race_mb" ] ~input_dims:[ t ] ~output_dims:[ t ] () in
  let%op md = ma * mb in
  let tile_mma_transform =
    replace ~s:md.Tensor.value ~llc_of:(fun () ->
        let i = L.sym () and w = L.sym () in
        let r = L.sym () and c = L.sym () and l = L.sym () in
        let d = md.Tensor.value and a = ma.Tensor.value and b = mb.Tensor.value in
        let fallback =
          L.loop ~upto:(t - 1) ~axis:LL.Serial r
            (L.loop ~upto:(t - 1) ~axis:LL.Serial c
               (L.loop ~upto:(t - 1) ~axis:LL.Serial l
                  (L.set d
                     [| it r; it c |]
                     (L.add
                        (L.get d [| it r; it c |])
                        (L.mul (L.get a [| it r; it l |]) (L.get b [| it l; it c |]))))))
        in
        let origin = [| f0; f0 |] in
        L.loop ~upto:(n - 1) ~axis:LL.Workgroup_reduce i
          (L.loop ~upto:(n - 1) ~axis:LL.Workgroup w
             (L.tile_mma ~m:t ~n:t ~k:t ~lane:w ~d:(d, origin) ~a:(a, origin) ~b:(b, origin)
                fallback)))
  in
  let ab00 =
    List.fold (List.init t ~f:Fn.id) ~init:0. ~f:(fun acc l -> acc +. (mav.(l) *. mbv.(l * t)))
  in
  refused_leg claim_tile_mma_refused ~name:"race_tile_mma_wshfl" ~transform:tile_mma_transform md
    ~cpu_value:(Float.of_int n *. ab00);
  let judged ~want (name, verdict) =
    let ok =
      match (verdict, want) with
      | `Race detail, `Race -> String.is_substring detail ~substring:refusal_phrase
      | `Valid, `Valid -> true
      | (`Race _ | `Valid | `Failed _), _ -> false
    in
    if not ok then
      Stdio.eprintf "%s: validated under CUDA facts on the host, %s (not part of the golden)\n%!"
        name
        (match verdict with
        | `Race _ -> "refused as a binding race"
        | `Valid -> "validated without binding race"
        | `Failed e -> "failed otherwise: " ^ e);
    ok
  in
  p_all ~min:9
    "structural: validated under CUDA facts on this host, every body a binding-register leg \
     refuses is refused as a binding race (gh-ocannl-1780)"
    (List.rev !host_refused) ~f:(judged ~want:`Race);
  p_all ~min:12
    "structural control: validated under CUDA facts on this host, every body a binding-register \
     leg renders validates with no binding race"
    (List.rev !host_valid) ~f:(judged ~want:`Valid);
  (* --- gh-ocannl-1463: direct Schedule.Validated.check coverage of §2.2 warp-shuffle
     preconditions, dynamic access of transformed tiles, and Classified (not Fatal) launch-geometry
     declines through compile_outcome. --- *)
  let cuda_facts = L.cuda_like_legality_facts () in
  let cc_facts = L.cc_legality_facts () in
  let vnode = L.node_factory ~first_id:1463100 ~dims:[| 1 |] () in
  let build_opt ~name ~materialized raw llc = L.optimize_scoped ~materialized ~name ~raw llc in
  (* 1. Partial workgroup .x extent (64 vs 128 sibling) -> Warp_reduce_partial_workgroup_x. *)
  (let v = vnode ~dims:[| 128 |] "v1463_px_v" and s = vnode "v1463_px_s" in
   List.iter [ v; s ] ~f:L.materialize;
   let j = L.sym () and i = L.sym () in
   let mk ~wg ~red =
     LL.Seq
       ( L.loop_n ~axis:wg j 128 (L.set_at v (it j) (L.get v [| it j |])),
         L.loop_n ~axis:red i 64 (L.set_at s f0 (L.add (L.get s [| f0 |]) (L.get v [| it i |]))) )
   in
   let o =
     build_opt ~name:"v1463_partial_x" ~materialized:[ v; s ] (mk ~wg:LL.Serial ~red:LL.Serial)
       (mk ~wg:LL.Workgroup ~red:LL.Workgroup_reduce)
   in
   let cuda_v =
     match Ir.Schedule.Validated.check ~facts:cuda_facts o with
     | Error
         (Ir.Schedule.Warp_reduce_violation
            (Ir.Schedule.Warp_reduce_partial_workgroup_x { extent = 64; workgroup_x = 128; _ })) ->
         true
     | _ -> false
   in
   let cc_ok = Result.is_ok (Ir.Schedule.Validated.check ~facts:cc_facts o) in
   (* Verify that the renderer transports this launch-geometry failure as a Classified
      [warp_shuffle_launch_geometry] decline (not untyped Fatal): checked on every host through
      [Cuda_like_driver.render_batch] and on GPU through [Context.compile_lowered_outcome]. *)
   let render_classified =
     match
       L.Cuda_like_driver.render_batch ~names:[| "v1463_partial_x" |] Ir.Indexing.Empty
         [| L.sealed o |]
         ~includes:"" ~builtins:[] ()
     with
     | _ -> false
     | exception
         Outcome.Cause_at
           ( Outcome.Backend_codegen,
             Outcome.Illegal_schedule { check = "warp_shuffle_launch_geometry"; _ } ) ->
         true
   in
   p
     "Validated.check refuses 64-vs-128 .x sibling as Warp_reduce_partial_workgroup_x (host render \
      classified warp_shuffle_launch_geometry) and admits it on CC"
     (cuda_v && cc_ok && render_classified);
   let gpu_claim =
     "GPU compile_lowered_outcome classifies 64-vs-128 .x sibling as warp_shuffle_launch_geometry \
      (not Fatal)"
   in
   if on_gpu then
     p gpu_claim
       (match
          Context.compile_lowered_outcome
            ~lowered_transform:(fun x -> Ok (Ir.Low_level.Scheduled.whole x))
            ~provenance:Outcome.User_schedule (Lazy.force L.base_ctx)
            (Context.lowering_as_written ~name:"v1463_partial_x_gpu" o)
        with
       | Error
           (Outcome.Classified
              {
                phase = Outcome.Backend_codegen;
                cause = Outcome.Illegal_schedule { check = "warp_shuffle_launch_geometry"; _ };
                _;
              }) ->
           true
       | _ -> false)
   else skipped gpu_claim);
  (* 2. Extra workgroup axes (64-lane multi-warp beside a sibling 64-lane Workgroup nest so the
     reduce has uniform enclosing control and full slot coverage and reaches Stage B's extra-axis
     check), missing staging capability, non-warp-multiple extent, debug_log_from_routines, and
     dynamic access of a swizzled tile. *)
  let v64 = vnode ~dims:[| 64 |] "v1463_ex_v" and s64 = vnode "v1463_ex_s" in
  List.iter [ v64; s64 ] ~f:L.materialize;
  let col = L.sym () and lane = L.sym () in
  let mk64 ~col_ax ~red_ax =
    LL.Seq
      ( L.loop_n ~axis:col_ax col 64 (L.set_at v64 (it col) (L.get v64 [| it col |])),
        L.loop_n ~axis:red_ax lane 64
          (L.set_at s64 f0 (L.add (L.get s64 [| f0 |]) (L.get v64 [| it lane |]))) )
  in
  let o_extra =
    build_opt ~name:"v1463_extra_wg" ~materialized:[ v64; s64 ]
      (mk64 ~col_ax:LL.Serial ~red_ax:LL.Serial)
      (mk64 ~col_ax:LL.Workgroup ~red_ax:LL.Workgroup_reduce)
  in
  let extra_refused =
    match Ir.Schedule.Validated.check ~facts:cuda_facts o_extra with
    | Error (Ir.Schedule.Warp_reduce_violation (Ir.Schedule.Warp_reduce_extra_workgroup_axes _)) ->
        true
    | _ -> false
  in
  (* Multi-warp without staging capability -> Warp_reduce_no_workgroup_staging. *)
  let v_mw = vnode ~dims:[| 64 |] "v1463_mw_v" and s_mw = vnode "v1463_mw_s" in
  List.iter [ v_mw; s_mw ] ~f:L.materialize;
  let lane2 = L.sym () in
  let mk_mw ~red_ax =
    L.loop_n ~axis:red_ax lane2 64
      (L.set_at s_mw f0 (L.add (L.get s_mw [| f0 |]) (L.get v_mw [| it lane2 |])))
  in
  let o_mw =
    build_opt ~name:"v1463_no_stage" ~materialized:[ v_mw; s_mw ] (mk_mw ~red_ax:LL.Serial)
      (mk_mw ~red_ax:LL.Workgroup_reduce)
  in
  let no_staging_refused =
    match
      Ir.Schedule.Validated.check ~facts:{ cuda_facts with has_workgroup_staging = false } o_mw
    with
    | Error (Ir.Schedule.Warp_reduce_violation (Ir.Schedule.Warp_reduce_no_workgroup_staging _)) ->
        true
    | _ -> false
  in
  (* Non-warp-multiple (48) -> Warp_reduce_extent_not_warp_multiple. *)
  let v48 = vnode ~dims:[| 48 |] "v1463_48_v" and s48 = vnode "v1463_48_s" in
  List.iter [ v48; s48 ] ~f:L.materialize;
  let lane48 = L.sym () in
  let mk48 ~red_ax =
    L.loop_n ~axis:red_ax lane48 48
      (L.set_at s48 f0 (L.add (L.get s48 [| f0 |]) (L.get v48 [| it lane48 |])))
  in
  let o48 =
    build_opt ~name:"v1463_48" ~materialized:[ v48; s48 ] (mk48 ~red_ax:LL.Serial)
      (mk48 ~red_ax:LL.Workgroup_reduce)
  in
  let mult_refused =
    match Ir.Schedule.Validated.check ~facts:cuda_facts o48 with
    | Error
        (Ir.Schedule.Warp_reduce_violation
           (Ir.Schedule.Warp_reduce_extent_not_warp_multiple { extent = 48; warp = 32; _ })) ->
        true
    | _ -> false
  in
  (* Debug logging enabled -> Warp_reduce_debug_logging. *)
  let v32 = vnode ~dims:[| 32 |] "v1463_32_v" and s32 = vnode "v1463_32_s" in
  List.iter [ v32; s32 ] ~f:L.materialize;
  let lane32 = L.sym () in
  let mk32 ~red_ax =
    L.loop_n ~axis:red_ax lane32 32
      (L.set_at s32 f0 (L.add (L.get s32 [| f0 |]) (L.get v32 [| it lane32 |])))
  in
  let o32 =
    build_opt ~name:"v1463_32" ~materialized:[ v32; s32 ] (mk32 ~red_ax:LL.Serial)
      (mk32 ~red_ax:LL.Workgroup_reduce)
  in
  let o32_ok = Result.is_ok (Ir.Schedule.Validated.check ~facts:cuda_facts o32) in
  let debug_refused =
    let saved_dbg = Utils.settings.debug_log_from_routines
    and saved_lvl = Utils.settings.log_level in
    Exn.protect
      ~f:(fun () ->
        Utils.settings.debug_log_from_routines <- true;
        Utils.settings.log_level <- 2;
        match Ir.Schedule.Validated.check ~facts:cuda_facts o32 with
        | Error (Ir.Schedule.Warp_reduce_violation (Ir.Schedule.Warp_reduce_debug_logging _)) ->
            true
        | _ -> false)
      ~finally:(fun () ->
        Utils.settings.debug_log_from_routines <- saved_dbg;
        Utils.settings.log_level <- saved_lvl)
  in
  (* Dynamic access of swizzled tile -> Dynamic_access_of_transformed_tile. *)
  let sw_tn = vnode ~dims:[| 32 |] "v1463_sw_tn" in
  L.materialize sw_tn;
  let dyn_i = L.sym () in
  let raw_dyn =
    L.loop_n ~axis:LL.Serial dyn_i 32
      (L.scatter ~tn:sw_tn ~idcs:[| f0 |] ~dyn_axis:0
         ~dyn_value:(L.embed dyn_i, L.iprec ())
         (L.c 1.0))
  in
  let o_dyn =
    let raw_plain = L.loop_n ~axis:LL.Serial dyn_i 32 (L.set_at sw_tn (it dyn_i) (L.c 1.0)) in
    let base =
      L.optimize_scoped ~materialized:[ sw_tn ] ~name:"v1463_dyn_sw" ~raw:raw_plain raw_dyn
    in
    { base with LL.swizzled = Map.singleton (module Tn) sw_tn LL.Swizzle_elem }
  in
  let dyn_refused =
    match Ir.Schedule.Validated.check ~facts:cuda_facts o_dyn with
    | Error (Ir.Schedule.Dynamic_access_of_transformed_tile { tn; is_write = true }) ->
        Tn.equal tn sw_tn
    | _ -> false
  in
  let dyn_discarded_ok =
    let out_tn = vnode ~dims:[| 32 |] "v1463_sw_out" in
    L.materialize out_tn;
    let raw_discard =
      L.loop_n ~axis:LL.Serial dyn_i 32
        (L.set_at out_tn (it dyn_i)
           (L.binop Ir.Ops.Arg1 (L.c 1.0)
              (L.gather ~tn:sw_tn ~idcs:[| f0 |] ~dyn_axis:0 ~dyn_value:(L.embed dyn_i, L.iprec ()))))
    in
    let raw_plain = L.loop_n ~axis:LL.Serial dyn_i 32 (L.set_at out_tn (it dyn_i) (L.c 1.0)) in
    let base =
      L.optimize_scoped ~materialized:[ sw_tn; out_tn ] ~name:"v1463_dyn_arg1" ~raw:raw_plain
        raw_discard
    in
    let o_discard = { base with LL.swizzled = Map.singleton (module Tn) sw_tn LL.Swizzle_elem } in
    Result.is_ok (Ir.Schedule.Validated.check ~facts:cuda_facts o_discard)
  in
  p
    "Validated.check types extra workgroup axes, missing staging, non-warp-multiple, debug \
     logging, and dynamic access of a swizzled tile (while admitting the valid 32-lane and \
     discarded-Arg1 controls)"
    (extra_refused && no_staging_refused && mult_refused && debug_refused && o32_ok && dyn_refused
   && dyn_discarded_ok)
