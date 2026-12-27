(* gh-ocannl-1405, gh-ocannl-2195, gh-ocannl-2362: the untuned CUDA/HIP default seeds the sites
   whose accumulator precision is wider than their storage precision in every profile.

   Such a site is a bf16 gradient on CUDA and HIP (where [accum_prec] widens bf16 to f32), an f16
   one on CUDA and HIP under the default [fp16_arithmetic] (auto resolves wide there since
   gh-ocannl-2195), and fp8 on both. Backprop lowers a weight or bias gradient with the batch rows
   outermost; since gh-ocannl-2362 the optimizer sinks a narrow-storage accumulation's batch loops
   below its cell's loops ([Low_level.sink_narrow_reduction_loops]), so the default holds the whole
   reduction at the accumulator precision and rounds to storage ONCE -- the residency the policy
   promises, where it used to round once per batch row. A seeded contraction (the weight gradient)
   keeps that result bitwise: the sketch's [Privatize] mints its tile wide exactly where the
   default's serial rendering widens (one accumulator-width decision, gh-ocannl-1151), now wide. The
   bias gradient reaches the seeded default already sunk. Check both gradients before scheduling on
   every host, then compare the executed gradients under default and reproducible arithmetic. *)

(* cc-fp-contract: same-shape -- on cc both seeded and model defaults compile the plain default
   pipeline *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
open Verdict.Claims
module Tn = Ir.Tnode
module LL = Ir.Low_level

let backend_name = String.lowercase (Utils.get_global_arg ~arg_name:"backend" ~default:"")

(* The two arithmetics the seeding's parity is executed under. [`Default]: the default user's -- the
   GPU compilers' fast math on, as it defaults -- with every product accumulation an explicit FMA
   ([fp_contract=true], as seeded_default pins it), so that the bitwise claims are about summation
   order and rounding count, not the GPU compiler's per-kernel contraction. [`Reproducible]: the
   [reproducible] profile's ([fp_contract=false], both fast-math keys off), no contraction anywhere
   -- gh-ocannl-2195's contract. *)
let set_arithmetic arith =
  let fp_contract, fast_math =
    match arith with `Default -> ("true", "true") | `Reproducible -> ("false", "false")
  in
  List.iter
    [
      ("OCANNL_FP_CONTRACT", fp_contract);
      ("OCANNL_CUDA_FAST_MATH", fast_math);
      ("OCANNL_HIP_FAST_MATH", fast_math);
    ]
    ~f:(fun (k, v) -> Unix.putenv k v)

let () = set_arithmetic `Default
let bf16 = Ir.Ops.bfloat16
let precs = [ bf16; Ir.Ops.half; Ir.Ops.fp8 ]
let name prec = Ir.Ops.prec_string prec

(* The seeding rule. *)

(* [accum_prec] widening [prec] to f32, as CUDA's resolution does. *)
let widen_of prec p = if Ir.Ops.equal_prec p prec then Ir.Ops.single else p

let () =
  let a =
    TDSL.ndarray
      (Array.create ~len:(128 * 64) 1.)
      ~label:[ "sns_a" ] ~input_dims:[ 64 ] ~output_dims:[ 128 ] ()
  in
  let b =
    TDSL.ndarray
      (Array.create ~len:(64 * 128) 1.)
      ~label:[ "sns_b" ] ~input_dims:[ 128 ] ~output_dims:[ 64 ] ()
  in
  let%op c = a * b in
  Tn.update_prec c.Tensor.value bf16;
  let lowered =
    Context.lowered_for_decisions ~name:"sns_matmul" (Context.auto ()) (Train.forward c)
      Ir.Indexing.Empty
  in
  p "the seeding rule seeds a bf16 matmul output, whatever its accumulator precision"
    (Option.is_some
       (Autotune.seeded_params ~limits:Ir.Backend_intf.no_hardware_limits ~min_reduction:1 lowered))

(* A dense layer with narrow gradients, per precision. *)

let nb = 4
and ns = 64
and no = 64
and ni = 96

(* Deterministic values with full mantissas: [k / 1009 - 1/2] over a stride coprime to 1009. *)
let values ~n ~stride =
  Array.init n ~f:(fun c -> (Float.of_int (c * stride % 1009) /. 1009.) -. 0.5)

let x_values = values ~n:(nb * ns * ni) ~stride:389
let dy_values = values ~n:(nb * ns * no) ~stride:577

type layer = { tag : string; comp : Ir.Assignments.comp; wgrad : Tn.t; bgrad : Tn.t }

(* One dense layer whose weight and bias gradients are stored at [prec]. *)
let layer prec =
  let tag = name prec in
  let w =
    Operation.init ~l:("sns_w_" ^ tag) ~prec:Ir.Ops.single ~i:[ ni ] ~o:[ no ]
      ~f:(fun idx ->
        Ll_test.weighted ~weights:[| 31; 17 |] ~modulus:1013 ~offset:(-506.5) ~stride:(1. /. 1013.)
          idx)
      ~grad_spec:Tensor.Require_grad ()
  in
  let b =
    Operation.init ~l:("sns_b_" ^ tag) ~prec:Ir.Ops.single ~o:[ no ]
      ~f:(fun idx -> Float.of_int (idx.(0) * 13 % 101) /. 101.)
      ~grad_spec:Tensor.Require_grad ()
  in
  let x =
    NTDSL.ndarray x_values ~label:[ "sns_x_" ^ tag ] ~batch_dims:[ nb; ns ] ~output_dims:[ ni ] ()
  in
  let dy =
    NTDSL.ndarray dy_values ~label:[ "sns_dy_" ^ tag ] ~batch_dims:[ nb; ns ] ~output_dims:[ no ] ()
  in
  let%op y = (w * x) + b in
  let%op loss = (y *. dy) ++ "... => 0" in
  let grad_of t = (Option.value_exn ~here:[%here] t.Tensor.diff).Tensor.grad in
  let wgrad = grad_of w and bgrad = grad_of b in
  Tn.update_prec wgrad prec;
  Tn.update_prec bgrad prec;
  {
    tag;
    comp =
      Train.grad_update loss
      |> Ir.Assignments.with_requests
           [ (wgrad, Materialize); (wgrad, Observe); (bgrad, Materialize); (bgrad, Observe) ];
    wgrad;
    bgrad;
  }

let layers = List.map precs ~f:(fun prec -> (prec, layer prec))

(* The f64 host references: [y.grad] is [dy], exactly, so [w.grad[o,i] = sum_r dy[r,o] * x[r,i]] and
   [b.grad[o] = sum_r dy[r,o]], over the f32 inputs. *)
let f32 v = Int32.float_of_bits (Int32.bits_of_float v)
let rows = nb * ns

let wgrad_ref =
  Array.init (no * ni) ~f:(fun c ->
      let o = c / ni and i = c % ni in
      let acc = ref 0. in
      for r = 0 to rows - 1 do
        acc := !acc +. (f32 dy_values.((r * no) + o) *. f32 x_values.((r * ni) + i))
      done;
      !acc)

let bgrad_ref =
  Array.init no ~f:(fun o ->
      let acc = ref 0. in
      for r = 0 to rows - 1 do
        acc := !acc +. f32 dy_values.((r * no) + o)
      done;
      !acc)

(* The weight gradient's reference the default's narrowing is judged against: it reads the
   materialized [n9.grad] (the product's gradient, [dy] stored at the gradients' precision [prec]),
   where the bias gradient reads [dy] itself through the inlined [y.grad]. *)
let at_prec prec vs =
  Ir.Ndarray.retrieve_flat_values
    (Ir.Ndarray.init_array ~debug:"sns_at_prec" prec
       ~dims:[| Array.length vs |]
       ~padding:None
       ~f:(fun idx -> vs.(idx.(0))))

let wgrad_at prec =
  let dy = at_prec prec dy_values in
  Array.init (no * ni) ~f:(fun c ->
      let o = c / ni and i = c % ni in
      let acc = ref 0. in
      for r = 0 to rows - 1 do
        acc := !acc +. (dy.((r * no) + o) *. f32 x_values.((r * ni) + i))
      done;
      !acc)

let bitwise a b = Int64.equal (Int64.bits_of_float a) (Int64.bits_of_float b)
let error got want = Array.fold2_exn got want ~init:0. ~f:(fun acc g r -> acc +. Float.abs (g -. r))

(* Within one [prec] rounding of the reference: half a unit in the last place is at most [2^-(p-1) /
   2 = 2^-p] of the magnitude for a format with [p] significant bits (bf16 8, f16 11, fp8 e5m2 3);
   the f32 accumulation's own error is about 2^-24 per row, so [2^-p * |ref| + 2^-16] bounds a
   single rounding of a near-exact sum and no more. *)
let one_rounding prec want =
  Float.((abs want /. (2. ** Float.of_int (Ir.Ops.significand_bits prec))) +. (1. /. 65536.))

let run l compile =
  let ctx, routine = compile (Context.auto ()) l.comp Ir.Indexing.Empty in
  let ctx = Context.run ctx routine in
  Context.sync ctx;
  (Context.get_values ctx l.wgrad, Context.get_values ctx l.bgrad)

let seeded l =
  let report = ref None in
  let values =
    run l (fun ctx comp bindings ->
        Autotune.seeded_default ~min_reduction:128
          ~report:(fun r -> report := Some r)
          ctx comp bindings)
  in
  (values, Option.value_exn ~here:[%here] !report)

(* Where the seeding of a widening site can show: the seeded default runs here, and the backend's
   own accumulator resolution widens [prec]. *)
let widens_here prec =
  let ctx = Context.auto () in
  Autotune.seeded_default_backend (Context.backend_facts_of_name backend_name)
  && not
       (Ir.Ops.equal_prec ((Context.codegen_capabilities ctx).Ir.Backend_intf.accum_prec prec) prec)

let census (r : Autotune.seeded_choice) =
  List.map r.sd_seeded ~f:(fun (at, p) ->
      Printf.sprintf "u%d %s" at (Autotune.sketch_params_label p))
  @ List.map r.sd_sunk ~f:(fun (at, n) -> Printf.sprintf "u%d sunk %d" at n)

(* Even on cc, check the serial rendering's accumulator residency before scheduling and the plan
   CUDA would derive under a widening accumulator. The raw batch-outer nests provide the control:
   neither accumulator can be localized there. *)
let () =
  List.iter layers ~f:(fun (prec, l) ->
      let opt = Context.lowered_for_decisions (Context.auto ()) l.comp Ir.Indexing.Empty in
      List.iter
        [ ("weight", l.wgrad); ("bias", l.bgrad) ]
        ~f:(fun (label, tn) ->
          let widths = LL.serial_accum_widths ~serialized:(fun _ _ -> false) ~tn in
          let localized (w : LL.serial_accum) = Option.is_some w.sa_level && w.sa_widens in
          p_all
            (Printf.sprintf "%s: lowering localizes the %s gradient before scheduling" l.tag label)
            (widths opt.llc) ~f:localized;
          p_none
            (Printf.sprintf "%s: the raw %s gradient has no wide accumulator" l.tag label)
            (widths opt.source) ~f:localized);
      let plan =
        Autotune.seeded_plan ~min_reduction:128 ~facts:Ir.Backend_intf.cuda_facts
          ~limits:Ir.Backend_intf.no_hardware_limits ~accum_prec:(widen_of prec) ~static_indices:[]
          opt
      in
      pf
        "structural, %s: under a widening accumulator the plan derived for cuda seeds the weight \
         gradient"
        l.tag
        (Option.exists (Ll_test.seeded_census plan) ~f:(fun c -> c.sketched > 0)))

(* The seeding's parity, per precision: where [accum_prec] widens the precision the weight gradient
   is seeded, and both gradients are bitwise the default pipeline's everywhere. Where it widens, the
   default rounds each weight-gradient cell once (gh-ocannl-2362): within one rounding of the f64
   reference, which a per-step narrowing is not (the host controls below, per precision), so a
   seeded schedule narrowing at more points (a storage-width tile) would differ. *)

(* Whether this backend's own resolution widens [prec]: then the default narrows once. *)
let accum_widens prec =
  not
    (Ir.Ops.equal_prec
       ((Context.codegen_capabilities (Context.auto ())).Ir.Backend_intf.accum_prec prec)
       prec)

let parity ~arith =
  set_arithmetic arith;
  (* The reproducible run's labels are the ones the golden has always carried. *)
  let tag l =
    match arith with `Reproducible -> l.tag | `Default -> l.tag ^ " (default arithmetic)"
  in
  List.map layers ~f:(fun (prec, l) ->
      let widens = widens_here prec in
      Stdio.eprintf "seeded_narrow_storage: %s widens=%b on %s (not part of the golden)\n%!" (tag l)
        widens backend_name;
      let w_default, b_default = run l Context.compile in
      let (w_seeded, b_seeded), report = seeded l in
      List.iter (census report) ~f:(fun line ->
          Stdio.eprintf "%s: %s (not part of the golden)\n" (tag l) line);
      p_exists
        (tag l ^ ": the weight gradient is not trivially zero")
        (Array.to_list w_default)
        ~f:(fun v -> Float.(abs v > 1e-3));
      Verdict.gated ~when_:widens ~on:backend_name
        (Printf.sprintf "where accum_prec widens %s, the weight gradient is seeded" (tag l))
        (not (List.is_empty report.sd_seeded));
      Verdict.gated ~when_:widens ~on:backend_name
        (Printf.sprintf
           "where accum_prec widens %s, the seeded routine compiles without falling back" (tag l))
        (not report.sd_fell_back);
      p_all2
        (tag l ^ ": the weight gradient is bitwise the default pipeline's")
        w_seeded w_default ~f:bitwise;
      p_all2
        (tag l ^ ": the bias gradient is bitwise the default pipeline's")
        b_seeded b_default ~f:bitwise;
      (let label =
         Printf.sprintf
           "where accum_prec widens %s, every default weight-gradient cell is within one %s \
            rounding of the f64 reference (narrowed once)"
           (tag l) l.tag
       in
       Verdict.gated_all ~when_:(accum_widens prec) ~on:backend_name label
         [ (w_default, wgrad_at prec) ]
         ~f:(fun (got, want) -> Verdict.within label got want ~tol:(one_rounding prec)));
      Stdio.eprintf "%s abs error vs f64: weight %g, bias %g (not part of the golden)\n%!" (tag l)
        (error w_default wgrad_ref) (error b_default bgrad_ref);
      (prec, (l, w_default, b_default)))

let (_ : (Ir.Ops.prec * (layer * float array * float array)) list) = parity ~arith:`Default
let defaults = parity ~arith:`Reproducible

(* Cells narrowed to [prec] after every batch row, as the default did before gh-ocannl-2362: f32
   additions of [term r cell], each sum rounded through the library's own codec ([at_prec]). *)
let per_step prec ~cells ~term =
  let acc = ref (Array.create ~len:cells 0.) in
  for r = 0 to rows - 1 do
    acc := at_prec prec (Array.mapi !acc ~f:(fun c a -> f32 (a +. f32 (term r c))))
  done;
  !acc

(* The power of the within-one-rounding claims, on the host, per precision: narrowed after every
   row, some weight-gradient cell lands further than one rounding from the reference. *)
let () =
  List.iter precs ~f:(fun prec ->
      let dy = at_prec prec dy_values in
      let steps =
        per_step prec ~cells:(no * ni) ~term:(fun r c ->
            dy.((r * no) + (c / ni)) *. f32 x_values.((r * ni) + (c % ni)))
      in
      p_exists
        (Printf.sprintf
           "host: narrowed after every row, some %s weight-gradient cell is further than one \
            rounding from the reference (the claim's power)"
           (name prec))
        (List.zip_exn (Array.to_list steps) (Array.to_list (wgrad_at prec)))
        ~f:(fun (g, r) -> Float.(abs (g -. r) > one_rounding prec r)))

(* The bias gradient also rounds once. *)
let () =
  let l, w_default, b_default = List.Assoc.find_exn defaults bf16 ~equal:Ir.Ops.equal_prec in
  (let label =
     "where accum_prec widens bf16, every default bias-gradient cell is within one bf16 rounding \
      of the reference (narrowed once)"
   in
   Verdict.gated_all ~when_:(accum_widens bf16) ~on:backend_name label
     [ (b_default, bgrad_ref) ]
     ~f:(fun (got, want) -> Verdict.within label got want ~tol:(one_rounding bf16)));
  (* The bias claim's power, on the host. *)
  let b_steps = per_step bf16 ~cells:no ~term:(fun r o -> dy_values.((r * no) + o)) in
  p_exists
    "host: narrowed after every row, some bf16 bias-gradient cell is further than one rounding \
     from the reference (the claims' power)"
    (List.zip_exn (Array.to_list b_steps) (Array.to_list bgrad_ref))
    ~f:(fun (g, r) -> Float.(abs (g -. r) > one_rounding bf16 r));
  (* Compare the model with the same threshold as the seeded runs: under [auto] whether the plan
     seeds the contraction depends on the device's launch fill. *)
  Unix.putenv "OCANNL_GPU_DEFAULT_SKETCH_MIN_REDUCTION" "128";
  let w_model, _ =
    run l (fun ctx comp bindings ->
        Autotune.model_default
          ~report:(fun (c : Autotune.model_choice) ->
            Stdio.eprintf "model pick: %s (not part of the golden)\n%!" c.mc_label)
          ctx comp bindings)
  in
  p_all2 "the model's weight gradient is bitwise the default pipeline's" w_model w_default
    ~f:bitwise
