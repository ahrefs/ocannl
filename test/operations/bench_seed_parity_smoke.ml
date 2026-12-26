(* gh-ocannl-1490: bench_conv_diag's census-only and per-seed parity modes, run on a model
   fabricated in memory (the fixtures are not in a fresh checkout), through the library both modes
   call (Bench_seed_parity).

   A small convnet training step (padded 3x3 conv, relu, 2x2 pool, a dense layer, the logits, cross
   entropy, one SGD update), every non-literal materialized as on the materialize-all bench arm, so
   that fission cuts conv segments. The census must cover the whole routine and the fission
   segments; each seed of each keyed segment the search seeds is executed against the default
   pipeline and must match; and the negative control -- every seeded segment's code perturbed after
   scheduling -- must be reported a mismatch for every perturbed seed that executes. Every seed, not
   only the conv ones: the parity machinery is family-agnostic, and the dense layers' matmul seeds
   keep a backend whose conv seeds all decline from leaving the control vacuous.

   Gated on the seeder's own capability judgment for an f32 site, as conv_merged_gpu_seeds is: a GPU
   that withholds the f32 tensorized capability (CUDA at tf32 off) seeds nothing on GPU and skips
   with the aggregation that lifts it. Per-seed verdicts and the worst differences go to stderr; the
   golden holds the claims.

   gh-ocannl-1602: a tf32 arm (CUDA, the [-tf32] rule) rounds a tensorized conv's multiplicands, so
   the parity reference rounds the seed's accumulations the same way, and a seed whose max-pool
   selections still flip (an accumulation-order tie) is judged against a reference replaying its
   decisions. The step is built to make both load-bearing: the conv kernel is set to 1/8 and the
   images to multiples of 1/8, so every sum is exact whatever the order, except image 0's pool
   window that f32 decides and tf32 ties at zero ([image]). Every seed must match the rounded
   reference; against the plain reference a tf32-rounded conv seed must mismatch when nothing is
   replayed, and match with the window's flip replayed. On an arm that reads f32 as f32 the tf32
   claims skip.

   gh-ocannl-1677: the negative control must judge the path the seed takes. Every perturbed seed
   renders its tensor-core statements as it does unperturbed (the library compiles it both ways and
   reports [Rerendered] otherwise), and on a tf32 arm every seed with a rounded reference keeps it,
   at the same nodes, when perturbed -- a seed whose perturbed statements fell back to the scalar
   rendering has none.

   gh-ocannl-1707: that control judges the persistent-fragment region only where a seed has one. A
   pad-masked accumulator then never did (its tile was workgroup-shared or a local array, never
   marked; since gh-ocannl-1736 a staged loop-site one is a fragment over a padded scratch tile),
   and CUDA's 16-row wmma tile masked every seed of an 8-wide step, so its smoke passed with
   gh-ocannl-1677's defect restored. The images are 16 wide, which CUDA's and Metal's row tiles
   divide, and where the backend renders an f32 persistent-fragment scope some executed conv seed
   must hold its accumulator in one, by the census of the scopes the fragment hook rendered. The
   persistent-fragment scope count is also part of the rendering the control compares. *)

open Base
open Ocannl
open Nn_blocks.DSL_modules
open Verdict.Claims
module IDX = Train.IDX
module Asgns = Ir.Assignments
module P = Bench_seed_parity

let batch = 8
let n_batches = 2
let side = 16
let chans = 8
let classes = 4
let backend_name = String.lowercase (Utils.get_global_arg ~arg_name:"backend" ~default:"")
let on_cpu = Ir.Backend_intf.renders_on_host_pool (Context.backend_facts_of_name backend_name)

(* Deterministic, RNG-free, and varying with every axis of the images; multiples of 1/8, exact in
   tf32, so that with the 1/8 kernel every conv sum is exact. *)
let wave k = Float.of_int ((k * 37 % 19) - 9) /. 8.
let nd debug dims f = Ir.Ndarray.init_array ~debug Ir.Ops.single ~dims ~padding:None ~f

(* Image 0's pattern repeats down every row, so it flips two cells of each pool window on columns
   2-3 in every row band and out-channel: 1376 flipped decision cells on CUDA's tf32 arm, within the
   fraction stated here but far above the default bound (one in a hundred thousand), which is sized
   for real graphs. *)
let replay_fraction = 0.05

(* Image 0 is a tied-at-zero pool window, the shape a residual's pre-activation near 0 gives real
   graphs (gh-ocannl-1602: cifar_resnet's u31). Every row of image 0 holds, column by column, 0, a,
   -1, 0, -1, a, then zeros, where a = 1 + 2^-12 (tf32 rounds it to 1). A conv output cell (h, w)
   reads columns w+o..w+o+2 for the padded conv's offset o, 0 or -1, so at either offset exactly one
   of the window's (rows 2-3, columns 2-3) two columns sums to a - 1 = 2^-12 per row and channel --
   positive in f32, exactly 0 in tf32 -- and the other to -2: after the relu, f32 picks that
   column's cells as the window's max, while under tf32 all four cells tie at 0 and the pool's
   backward routes the gradient to every one. *)
let image ~img ~w k =
  if img = 0 then match w with 1 | 5 -> 1. +. (2. **. -12.) | 2 | 4 -> -1. | _ -> 0. else wave k

let tensorized_capability =
  lazy
    (let ctx = Context.auto () in
     Ll_test.tensorized_capability ~is_gpu:(not on_cpu) ~is_cpu:on_cpu
       ~limits:(Context.hardware_limits ctx) ~a_prec:Ir.Ops.single ~b_prec:Ir.Ops.single
       ~d_prec:Ir.Ops.single)

let () =
  let total = batch * n_batches in
  let x_nd =
    nd "sp_x" [| total; side; side; chans |] (fun i ->
        image ~img:i.(0) ~w:i.(2) ((((((i.(0) * side) + i.(1)) * side) + i.(2)) * chans) + i.(3)))
  in
  let y_nd = nd "sp_y" [| total; classes |] (fun i -> if i.(1) = i.(0) % classes then 1. else 0.) in
  let xs = TDSL.rebatch ~l:"xs" x_nd () in
  let ys = TDSL.rebatch ~l:"ys" y_nd () in
  let batch_n, bindings = IDX.get_static_symbol ~static_range:n_batches IDX.empty in
  let%op batch_x = xs @| batch_n in
  let%op batch_y = ys @| batch_n in
  let conv =
    Nn_blocks.conv2d ~label:[ "sp_conv" ] ~kernel_size:3 ~use_padding:true ~out_channels:16 ()
  in
  let pool = Nn_blocks.max_pool2d ~stride:2 ~window_size:2 () in
  let fc = Nn_blocks.mlp_layer ~label:[ "sp_fc" ] ~hid_dim:16 () in
  let%op logits = { w_logits } * fc (pool (relu (conv batch_x))) in
  let%op loss =
    Nn_blocks.cross_entropy_loss ~spec:"...|v" ~normalize_by:!..batch () ~logits ~targets:batch_y
  in
  let step =
    let update = Train.grad_update loss in
    let sgd = Train.sgd_update ~learning_rate:(TDSL.O.( !. ) 0.1) loss in
    Asgns.sequence [ update; sgd ]
  in
  let step = Asgns.with_requests (Train.materialize_non_literals ~comp:step loss) step in
  let ctx = Train.init_params (Context.auto ()) bindings loss in
  (* The conv's kernel at 1/8 and its bias at 0: exact in tf32, so only the images' low bits differ
     between a tf32 and an f32 conv. *)
  let ctx =
    Set.fold loss.Tensor.params ~init:ctx ~f:(fun ctx p ->
        let tn = p.Tensor.value in
        let dn = Test_utils.Node_lookup.stable_name tn in
        if String.is_substring dn ~substring:"sp_conv" then
          Context.set_values ctx tn
            (Array.create ~len:(Ir.Tnode.num_elems tn)
               (if String.is_substring dn ~substring:"bias" then 0. else 0.125))
        else ctx)
  in
  let static_indices = [ batch_n ] in
  let opt = Bench_harness.capture_lowering ctx step bindings in
  (* The census mode. *)
  let census = P.census_lines ctx ~static_indices opt in
  List.iter census ~f:(fun l -> Stdio.eprintf "%s (not part of the golden)\n" l);
  let censused what = List.exists census ~f:(String.is_substring ~substring:what) in
  p "census: the whole routine is censused" (censused "where=\"tune whole-routine\"");
  p "census: fission segments are censused" (censused "where=\"tune coarse segment ");
  (* The parity mode, and its negative control. *)
  let gpu_withheld =
    match Lazy.force tensorized_capability with
    | `Withheld aggregation when not on_cpu -> Some aggregation
    | `Withheld _ | `Advertised -> None
  in
  let limits = Context.hardware_limits ctx in
  let tf32_withheld =
    if P.f32_reads_tf32 limits then None
    else if P.f32_reads_tf32_under_tf32_policy limits then Some `Environment
    else Some `Backend
  in
  (* gh-ocannl-1707: whether the backend renders an f32 accumulator in a persistent-fragment scope:
     the capability the seeder judges a multi-window conv's emission scope by, derived from the
     backend's fragment hook. *)
  let fragment_scope_advertised =
    match limits.Ir.Backend_intf.mma with
    | None -> false
    | Some mma ->
        Option.is_some
          (Autotune.mma_tile_for_precisions_in_scope mma ~scope:Ir.Backend_intf.Mma_fragment_scope
             ~a_prec:Ir.Ops.single ~b_prec:Ir.Ops.single ~d_prec:Ir.Ops.single)
  in
  (* Off the seeder's f32 capability every parity claim is skipped by name, and off an arm that
     reads f32 as tf32 every tf32 claim, in the order this one sequence makes them
     (gh-ocannl-1703). *)
  let leg =
    Verdict.leg ?aggregation:gpu_withheld ~when_:(Option.is_none gpu_withheld) ~on:backend_name ()
  in
  let tf32_leg =
    Verdict.sub_leg ?aggregation:tf32_withheld leg
      ~when_:(lazy (Option.is_none tf32_withheld))
      ~on:backend_name
  in
  let parity ?(round = true) ?(replay = true) ?(select = P.any_seed) ~perturb () =
    snd
      (P.parity ~perturb ~round ~replay ~replay_fraction ~select
         ~on_result:(fun r ->
           Stdio.eprintf "%s%s%s (not part of the golden)\n"
             (if perturb then "perturbed " else "")
             (if round then ""
              else if replay then "plain reference, replay: "
              else "plain reference: ")
             (P.verdict_line r))
         ctx step bindings
         ~bind:(fun r -> IDX.find_exn r.Context.bindings batch_n := 0)
         ~static_indices opt)
  in
  let executed =
    List.filter ~f:(fun r -> match r.P.verdict with Match _ | Mismatch _ -> true | _ -> false)
  in
  let results = lazy (parity ~perturb:false ()) in
  let matched = function { P.verdict = Match _; _ } -> true | _ -> false in
  let mismatched = function { P.verdict = Mismatch _; _ } -> true | _ -> false in
  let broken = function
    | { P.verdict = Not_applied | Unjudged _ | Failed _ | Not_perturbed; _ } -> true
    | _ -> false
  in
  in_leg ~leg "parity: at least one seed of a keyed segment executes" (fun label ->
      p label (not (List.is_empty (executed (Lazy.force results)))));
  in_leg ~leg "parity: every executed seed matches the default pipeline's step" (fun label ->
      p_all label (executed (Lazy.force results)) ~f:matched);
  in_leg ~leg "parity: no seed fails to reach its segment, or raises" (fun label ->
      p_none label (Lazy.force results) ~f:broken);
  let perturbed = lazy (parity ~perturb:true ()) in
  in_leg ~leg "negative control: at least one perturbed seed executes" (fun label ->
      p label (not (List.is_empty (executed (Lazy.force perturbed)))));
  in_leg ~leg "negative control: every executed perturbed seed is reported a mismatch" (fun label ->
      p_all label (executed (Lazy.force perturbed)) ~f:mismatched);
  in_leg ~leg
    "negative control: no perturbed seed fails to reach its segment, raises, or has nothing to \
     perturb" (fun label -> p_none label (Lazy.force perturbed) ~f:broken);
  in_leg ~leg
    "negative control: every perturbed seed renders its tensor-core statements as it does \
     unperturbed" (fun label ->
      p_none label (Lazy.force perturbed) ~f:(function
        | { P.verdict = Rerendered _; _ } -> true
        | _ -> false));
  (* gh-ocannl-1707: the smoke must reach the region gh-ocannl-1677's control dissolved, or the
     negative control above judges no seed on it: on CUDA every seed of the 8-wide step was
     pad-masked (16-row wmma tiles), and a masked accumulator was then never a persistent fragment
     (gh-ocannl-1736 changed that for staged loop-site contractions; the geometry stays unmasked,
     the case the control was designed around). The census counts the scopes the fragment hook
     rendered, so the claim is the renderer's own. *)
  in_leg ~leg
    "persistent fragment: some executed conv seed holds its accumulator in a persistent-fragment \
     scope, the region the negative control keeps" (fun label ->
      Verdict.gated_exists ~when_:fragment_scope_advertised ~on:backend_name label
        (executed (Lazy.force results))
        ~f:(fun r -> r.P.conv && r.P.mma.Ir.C_syntax.fragment_scopes > 0));
  let rounded r = not (List.is_empty r.P.rounded) in
  in_leg ~leg:tf32_leg "tf32: some executed seed's reference is rounded to tf32" (fun label ->
      p_exists label (executed (Lazy.force results)) ~f:rounded);
  let rounded_labels =
    lazy
      (List.filter_map (Lazy.force results) ~f:(fun r -> if rounded r then Some r.P.label else None))
  in
  let ours r = List.mem (Lazy.force rounded_labels) r.P.label ~equal:String.equal in
  let plain = lazy (parity ~round:false ~replay:false ~select:P.conv_seed ~perturb:false ()) in
  in_leg ~leg:tf32_leg
    "tf32 control: against the plain reference, nothing replayed, some tf32-rounded conv seed \
     mismatches" (fun label ->
      p_exists label (Lazy.force plain) ~f:(fun r -> mismatched r && ours r));
  let replayed = lazy (parity ~round:false ~select:P.conv_seed ~perturb:false ()) in
  in_leg ~leg:tf32_leg
    "tf32 replay: against the plain reference, the tied-at-zero window's flip is replayed and that \
     seed matches" (fun label ->
      p_exists label (Lazy.force replayed) ~f:(fun r ->
          matched r && ours r && r.P.replayed && r.P.flipped > 0));
  (* gh-ocannl-1677: the control judges the tensor-core path the seed takes -- a perturbed seed
     whose statements fell back to the scalar rendering has no rounded reference. Not vacuous: the
     first tf32 claim has some seed rounded. *)
  in_leg ~leg:tf32_leg
    "tf32 negative control: every seed whose reference is rounded to tf32 is still rounded, at the \
     same nodes, when perturbed" (fun label ->
      p_all label
        (List.filter (Lazy.force results) ~f:rounded)
        ~f:(fun r ->
          List.exists (Lazy.force perturbed) ~f:(fun q ->
              String.equal q.P.label r.P.label && mismatched q
              && List.equal String.equal q.P.rounded r.P.rounded)))
