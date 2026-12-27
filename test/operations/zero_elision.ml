(* gh-ocannl-1257: a covering zero whose node is next touched by an accumulation that covers every
   cell is dropped, and that accumulation opens from zero itself
   ([Ir.Low_level.elide_covered_zeros], applied by [Backends] to a GPU routine's final kernel list
   under [gpu_elide_covered_zeros]). The motivating case is the composed attention backward: its
   [(b, h, s, s)] gradients were each zeroed by the step's zero kernel and then read back by their
   first accumulation.

   One attention training step ([Train.grad_update]: forward, gradient zeroing and backprop in one
   routine), compiled three ways in one process, each in a fresh lineage with identical parameters:

   - reference: the gate off, the default schedules as they are -- every zero kept; - elided: the
   gate off, and the default schedules' kernel list passed through the pass by an explicit
   transform, so the rewritten accumulations execute on every backend, cc included; - shipped: the
   gate on and no transform -- what [Backends] does by itself, which elides on a GPU backend and
   leaves a CPU backend's zero segments alone.

   Executed parity: the loss and every parameter gradient are bitwise equal across the three, on the
   routine's first run AND its second -- an accumulation that opened from a stale cell instead of
   zero would double on the second run, which the zero-then-accumulate reference cannot. Bitwise
   means the float's bits, so a positive zero turned negative fails too. The values are
   non-saturated (the input ramp is scaled into [0, 1), as in [online_softmax.ml]), so the gradients
   are neither zero nor one-hot.

   Structure: the reference has covering zeros of the [(b, h, s, s)] gradients (the population the
   claims are about); the elided list has none of them, and keeps no covering zero whose next access
   the pass would accept (it is maximal); each of the pass's three accumulation forms occurs in it
   -- the constant opening, the localized scope, the first-iteration guard -- and none occurs in the
   reference.

   Which mutants fail a value claim (gh-ocannl-1625): a zero dropped while its accumulation keeps
   reading the cell fails the second run's parity and the narrow-format leg, whose routines start
   from a sentinel; a zero dropped where it, or the accumulation after it, does not cover the node
   would pass both (the attention step has no such zero), so the coverage leg executes the two
   refusals from a prefill. *)

open Base
open Stdio
module Train = Ocannl.Train
module Nn_blocks = Ocannl.Nn_blocks
open Ocannl.Nn_blocks.DSL_modules
open Verdict.Claims
module LL = Ir.Low_level
module Tn = Ir.Tnode
module Sched = Ir.Schedule

let backend_name = String.lowercase (Utils.get_global_arg ~arg_name:"backend" ~default:"")

(* Bitwise parity between two kernel shapes is a claim about the program's arithmetic, so the
   accumulations are explicit FMAs on every backend (the contraction licence, gh-ocannl-998) and the
   C compiler contracts nothing of its own: left to its discretion, gcc fused [d + a * b] and the
   elided [0 + a * b] differently, and the gradients differed in the last bit. *)
let () =
  Unix.putenv "OCANNL_FP_CONTRACT" "true";
  Unix.putenv "OCANNL_CC_BACKEND_FP_CONTRACT" "off"

let batch = 2

(* Distinct from every other extent of the model, so a node with two axes of this extent is one of
   the attention's [seq, seq] intermediates or their gradients. *)
let seq = 7
let d_model = 16
let heads = 2
let d_k = 8

(* Built per model: every run starts from [Tensor.unsafe_reinitialize], so the parameters' ids, and
   with them their initial values, repeat only if each run builds the same tensors in the same
   order. *)
let mask () =
  NTDSL.init ~batch_alignment:`Suffix ~l:"mask" ~prec:Ir.Ops.single ~b:[ seq ] ~i:[ seq ] ~o:[]
    ~f:(function [| s; t |] -> if s >= t then 1. else 0. | _ -> assert false)
    ()

let model () =
  let x =
    TDSL.range_of_shape ~label:[ "x" ] ~batch_dims:[ batch; seq ] ~input_dims:[]
      ~output_dims:[ d_model ] ()
  in
  let%op x = x /. 224. in
  let mask = mask () in
  let block = Nn_blocks.multi_head_attention ~label:[ "attn" ] ~num_heads:heads ~d_k ~d_v:d_k () in
  let%op y = x + block ~train_step:None ~mask x in
  y

type run = {
  loss : float;
  first : (string * float array) list;
  second : (string * float array) list;
  segments : LL.t list;
}

let gate on = Unix.putenv "OCANNL_GPU_ELIDE_COVERED_ZEROS" (if on then "true" else "false")

let elide segs =
  LL.Scheduled.filter_map2 segs
    (LL.elide_covered_zeros (List.map (LL.Scheduled.kernels segs) ~f:(fun s -> s.LL.llc)))
    ~f:(fun seg llc -> Option.map llc ~f:(fun llc -> { seg with LL.llc }))

let step ~gate_on ~transform () =
  Tensor.unsafe_reinitialize ();
  gate gate_on;
  let y = model () in
  let%op loss = (y *. y) ++ "... | ... => 0" in
  let params =
    Set.to_list y.Tensor.params
    |> List.sort ~compare:(fun a b -> Int.compare a.Tensor.value.Tn.id b.Tensor.value.Tn.id)
  in
  let update = Train.grad_update loss in
  let ctx = Train.init_params (Context.auto ()) Ir.Indexing.Empty loss in
  let limits = Context.hardware_limits ctx in
  let lowered_transform =
    Option.map transform ~f:(fun f o ->
        f
          (Sched.default_schedule
             ~facts:(Context.backend_facts_of_name backend_name)
             ~limits ~static_indices:[] o))
  in
  let ctx, routine =
    Context.compile
      ~requests:
        (List.concat_map params ~f:(fun p ->
             Ll_test.stored (Option.value_exn p.Tensor.diff).Tensor.grad))
      ?kernels_transform:lowered_transform ctx update Ir.Indexing.Empty
  in
  let read ctx =
    List.map params ~f:(fun p ->
        ( Test_utils.Node_lookup.stable_name p.Tensor.value,
          Context.get_values ctx (Option.value_exn p.Tensor.diff).Tensor.grad ))
  in
  let ctx = Context.run ctx routine in
  let first = read ctx
  and loss = Array.fold (Context.get_values ctx loss.Tensor.value) ~init:0. ~f:( +. ) in
  let second = read (Context.run ctx routine) in
  gate true;
  { loss; first; second; segments = List.map routine.Context.segments ~f:(fun s -> s.LL.llc) }

let lines segments = LL.flat_lines segments

(* Per statement of a kernel list: [Some (tn, next)] for a covering zero of [tn], with the statement
   that next touches [tn]; [None] for any other statement. *)
let zero_info segments =
  let lines = Array.of_list (lines segments) in
  Array.to_list lines
  |> List.mapi ~f:(fun i line ->
      Option.map (LL.zero_fill_target line) ~f:(fun tn ->
          let next =
            Array.findi lines ~f:(fun j l ->
                j > i
                && List.exists (LL.affine_accesses l) ~f:(fun a -> Tn.equal a.Ir.Affine.a_tn tn))
          in
          (tn, Option.map next ~f:snd)))

let zeros_with_next segments = List.filter_map (zero_info segments) ~f:Fn.id

let elidable = function
  | Some (tn, Some next) -> Option.is_some (LL.seed_first_write ~tn next)
  | _ -> false

let square tn = Array.count (Tn.dims_array tn) ~f:(fun d -> d = seq) >= 2
let is_grad tn = Test_utils.Node_lookup.has_component tn "grad"

(* The pass's three accumulation forms, as they appear in a kernel list. *)
(* A constant opening is the accumulation statement's own self-read replaced by zero, so it is read
   at the root of the statement's value: a [0 + x] nested inside an expression is a zero-initialized
   accumulator that virtualization collapsed into its single use, which the exact simplifier keeps
   ([+0 + x] is not [x] for [x = -0]; the signed-zero fold is the [fp_finite_math] licence's,
   gh-ocannl-998). *)
let constant_openings segments =
  Ll_test.count_stmt ~in_scopes:false
    ~f:(function
      | LL.Set
          {
            llsc =
              ( LL.Binop (Ir.Ops.Add, (LL.Constant 0., _), _)
              | LL.Ternop (Ir.Ops.FMA, _, _, (LL.Constant 0., _)) );
            _;
          } ->
          true
      | _ -> false)
    (LL.unflat_lines (lines segments))

let scope_openings segments =
  Ll_test.count_stmt
    ~f:(function
      | LL.Set
          {
            llsc =
              LL.Local_scope
                {
                  mint = LL.Schedule_minted;
                  body = LL.Seq (LL.Set_local (_, LL.Constant 0.), LL.For_loop _);
                  _;
                };
            _;
          } ->
          true
      | _ -> false)
    (LL.unflat_lines (lines segments))

let first_iteration_guards segments =
  Ll_test.count_scalar
    ~f:(function
      | LL.Ternop
          ( Ir.Ops.Where,
            ( LL.Binop
                (Ir.Ops.Cmple, (LL.Embed_index _, _), (LL.Embed_index (Ir.Indexing.Fixed_idx _), _)),
              _ ),
            (LL.Constant 0., _),
            (LL.Get _, _) ) ->
          true
      | _ -> false)
    (LL.unflat_lines (lines segments))

let bits a = Array.map a ~f:Int64.bits_of_float

let same_values ~what (a : run) (b : run) =
  p
    (what ^ ": the loss is bitwise equal")
    (Int64.equal (Int64.bits_of_float a.loss) (Int64.bits_of_float b.loss));
  List.iter2_exn a.first b.first ~f:(fun (name, x) (_, y) ->
      p_all2
        (what ^ ": " ^ name ^ ".grad is bitwise equal on the first run")
        (bits x) (bits y) ~f:Int64.equal);
  List.iter2_exn a.second b.second ~f:(fun (name, x) (_, y) ->
      p_all2
        (what ^ ": " ^ name ^ ".grad is bitwise equal on the second run")
        (bits x) (bits y) ~f:Int64.equal)

let () =
  eprintf "backend: %s (not part of the golden)\n%!" backend_name;
  let reference = step ~gate_on:false ~transform:None () in
  let elided = step ~gate_on:false ~transform:(Some elide) () in
  let shipped = step ~gate_on:true ~transform:None () in
  printf "--- executed parity ---\n";
  p_all "reference: every parameter gradient is nonzero somewhere" reference.first ~f:(fun (_, g) ->
      Array.exists g ~f:(fun v -> Float.(v <> 0.)));
  p "reference: the second run repeats the first"
    (List.equal
       (fun (_, x) (_, y) -> Array.equal Int64.equal (bits x) (bits y))
       reference.first reference.second);
  same_values ~what:"elided" elided reference;
  same_values ~what:"shipped" shipped reference;
  printf "--- structure ---\n";
  let ref_zeros = zeros_with_next reference.segments in
  let square_grad (tn, _) = square tn && is_grad tn in
  p_exists "reference: the attention's (b, h, s, s) gradients are zeroed" ref_zeros ~f:square_grad;
  p_exists "reference: some covering zero is next touched by an accumulation the pass accepts"
    (zero_info reference.segments) ~f:elidable;
  let el_zeros = zeros_with_next elided.segments in
  p_all "elided: none of the reference's zeroed (b, h, s, s) gradients is zeroed"
    (List.filter ref_zeros ~f:square_grad) ~f:(fun (tn, _) ->
      not (List.exists el_zeros ~f:(fun (tn', _) -> Tn.equal tn tn')));
  p_none "elided: no covering zero is left whose next access the pass accepts"
    (zero_info elided.segments) ~f:elidable;
  p "elided: fewer covering zeros than the reference" (List.length el_zeros < List.length ref_zeros);
  let forms =
    [
      ("constant openings", constant_openings);
      ("localized scopes opening at zero", scope_openings);
      ("first-iteration guards", first_iteration_guards);
    ]
  in
  List.iter forms ~f:(fun (what, count) ->
      p ("reference: no " ^ what) (count reference.segments = 0);
      p ("elided: " ^ what ^ " occur") (count elided.segments > 0));
  printf "--- the gate ---\n";
  (* One claim line on every backend, so the golden is backend-uniform: a GPU backend ships what the
     explicit pass produces, a CPU backend ships its reference zeros. *)
  let expected =
    if Ir.Backend_intf.binds_hardware_grid (Context.backend_facts_of_name backend_name) then elided
    else reference
  in
  p "shipped: elides exactly on a GPU backend, as the explicit pass does"
    (List.length (zeros_with_next shipped.segments)
     = List.length (zeros_with_next expected.segments)
    && List.length shipped.segments = List.length expected.segments)

(* The accumulator's residency is part of the value on a narrow format: code generation localizes
   the innermost reduction [s] of a [reduction r -> output i -> reduction s] nest, holding the bf16
   cell's accumulator wide across [s] and narrowing once per [(r, i)], so the elided form must keep
   that localization (a scope whose opening is the cell, guarded by [r]'s first iteration) rather
   than guard the per-step read, which would narrow on every [s] step. Hand-built, the pass applied
   explicitly; the reference is the same program with its zero (as-written compiles keep their
   zeros). [Ll_test.drift] inputs are bf16-exact while their 16-term partial sums are not, so where
   the backend widens bf16 accumulators (the CPU backends, CUDA, HIP) a per-step narrowing changes
   the result; on Metal, which keeps bf16 residency by design, the two agree either way. Both
   routines start from a sentinel in [out], so the elided one cannot lean on a zero left behind. The
   optimizer would sink this plain-cell narrow nest to [i -> r -> s] (gh-ocannl-2362,
   [LL.sink_narrow_reduction_loops]), so the program is compiled as built
   ([Ll_test.optimize_scoped]): the order a nest the sink declines still has. *)
let () =
  printf "--- narrow format: the inner reduction stays localized ---\n";
  let node = Ll_test.node_factory ~prec:Ir.Ops.bfloat16 ~first_id:12570 ~dims:[| 1 |] () in
  let r_n = 3 and i_n = 4 and s_n = 16 in
  let src = node ~dims:[| r_n; i_n; s_n |] "ze_narrow_src"
  and out = node ~dims:[| i_n |] "ze_narrow_out" in
  let r = Ll_test.sym () and i = Ll_test.sym () and s = Ll_test.sym () in
  let cell = [| Ll_test.iter i |] in
  let program =
    LL.Seq
      ( LL.Zero_out out,
        Ll_test.loop_n r r_n
          (Ll_test.loop_n i i_n
             (Ll_test.loop_n s s_n
                (Ll_test.set out cell
                   (Ll_test.add_own (Ll_test.get out cell)
                      (Ll_test.get src [| Ll_test.iter r; Ll_test.iter i; Ll_test.iter s |]))))) )
  in
  let src_values =
    let dims = [| r_n; i_n; s_n |] in
    Array.init (r_n * i_n * s_n) ~f:(fun k -> Ll_test.drift ~dims (Ll_test.unflat ~dims k))
  in
  let run ~name ~elide_it =
    let o =
      Ll_test.optimize_scoped
        ~requests:(Ll_test.stored src @ Ll_test.stored out)
        ~materialized:[ src; out ] ~name ~raw:program program
    in
    let o =
      if not elide_it then o
      else
        match LL.elide_covered_zeros [ o.LL.llc ] with [ Some llc ] -> { o with LL.llc } | _ -> o
    in
    let linked = Ll_test.link ~name o in
    let ctx =
      Ll_test.run_linked linked ~seed:[ (src, src_values); (out, Array.create ~len:i_n (-7.)) ]
    in
    (o, Context.get_values ctx out)
  in
  let reference_code, reference = run ~name:"ze_narrow_ref" ~elide_it:false in
  let elided_code, elided = run ~name:"ze_narrow_elided" ~elide_it:true in
  p "reference: the program keeps its zero"
    (Ll_test.count_stmt ~f:(function LL.Zero_out _ -> true | _ -> false) reference_code.LL.llc = 1);
  p "elided: the zero is gone"
    (Ll_test.count_stmt ~f:(function LL.Zero_out _ -> true | _ -> false) elided_code.LL.llc = 0);
  p
    "elided: the accumulator is a localized scope opening at the cell, guarded by r's first \
     iteration"
    (Ll_test.count_stmt
       ~f:(function
         | LL.Set_local (_, LL.Ternop (Ir.Ops.Where, _, (LL.Constant 0., _), (LL.Get _, _))) -> true
         | _ -> false)
       elided_code.LL.llc
    = 1);
  p_all2 "elided: out is bitwise equal to the reference's" (bits elided) (bits reference)
    ~f:Int64.equal

(* Coverage, executed (gh-ocannl-1625): two programs whose zero the pass must keep, each run from a
   prefill of [out] that differs from its result in every cell, so a zero dropped wrongly leaves the
   prefill (or the prefill plus the sum) where the routine should have cleared it -- fresh buffers
   are already zero, and would hide that. The reference is the same program with its zero
   (as-written compiles keep their zeros), pinned by a closed form. Hand-built and compiled as built
   ([Ll_test.optimize_scoped], so no simplification narrows the guarded loop), the pass applied
   explicitly, on every backend.

   - Guarded zero: [if i < 7 then out[i] = 0] over 8 cells, then [out[i] += src[i]] over all 8. The
   guard trims the zero to cells 0..6, so [Low_level.zero_fill_target] must not take it for a
   covering zero; a guard ignored, or its bound read one cell too wide, would. - Partial
   accumulation: [Zero_out out], then [out[i] += src[i]] over cells 0..3 only, so
   [Low_level.seed_first_write] must refuse: with its covering check skipped, cells 4..7 would keep
   the prefill. *)
let () =
  printf "--- coverage: a zero the next access does not let go is kept ---\n";
  let cells = 8 in
  let node = Ll_test.node_factory ~first_id:12600 ~dims:[| cells |] () in
  let src_values = Array.init cells ~f:(fun k -> Float.of_int (1 + k)) in
  let prefill = Array.init cells ~f:(fun k -> Float.of_int (100 + k)) in
  let zero_writes llc =
    Ll_test.count_stmt
      ~f:(function LL.Zero_out _ | LL.Set { llsc = LL.Constant 0.; _ } -> true | _ -> false)
      llc
  in
  let case ~what ~tag ~zero ~acc_cells ~expected =
    let src = node (tag ^ "_src") and out = node (tag ^ "_out") in
    let i = Ll_test.sym () in
    let cell = [| Ll_test.iter i |] in
    let program =
      LL.Seq
        ( zero out,
          Ll_test.loop_n i acc_cells
            (Ll_test.set out cell (Ll_test.add (Ll_test.get out cell) (Ll_test.get src cell))) )
    in
    let run ~name ~elide_it =
      let o =
        Ll_test.optimize_scoped
          ~requests:(Ll_test.stored src @ Ll_test.stored out)
          ~materialized:[ src; out ] ~name ~raw:program program
      in
      let o =
        if not elide_it then o
        else
          match LL.elide_covered_zeros [ o.LL.llc ] with
          | [ Some llc ] -> { o with LL.llc }
          | _ -> o
      in
      let ctx =
        Ll_test.run_linked (Ll_test.link ~name o) ~seed:[ (src, src_values); (out, prefill) ]
      in
      (o, Context.get_values ctx out)
    in
    let _, reference = run ~name:(tag ^ "_ref") ~elide_it:false in
    let elided_code, elided = run ~name:(tag ^ "_elided") ~elide_it:true in
    p_all2 (what ^ ": the prefill differs from the result in every cell") prefill expected
      ~f:(fun a b -> not (Float.equal a b));
    p_all2
      (what ^ ": the reference computes the closed form")
      (bits reference) (bits expected) ~f:Int64.equal;
    p (what ^ ": the zero is kept") (zero_writes elided_code.LL.llc = 1);
    p_all2
      (what ^ ": out is bitwise equal to the reference's")
      (bits elided) (bits reference) ~f:Int64.equal
  in
  let guarded out =
    let z = Ll_test.sym () in
    Ll_test.loop_n z cells
      (Ll_test.if_at (Ll_test.iprec ())
         (Ll_test.lt (Ll_test.embed z) (Ll_test.ic (cells - 1)))
         (Ll_test.set out [| Ll_test.iter z |] (Ll_test.c 0.)))
  in
  case ~what:"guarded zero" ~tag:"ze_cov_guarded" ~zero:guarded ~acc_cells:cells
    ~expected:
      (Array.init cells ~f:(fun k ->
           if k < cells - 1 then src_values.(k) else prefill.(k) +. src_values.(k)));
  case ~what:"partial accumulation" ~tag:"ze_cov_partial" ~zero:Ll_test.zero ~acc_cells:4
    ~expected:(Array.init cells ~f:(fun k -> if k < 4 then src_values.(k) else 0.))

(* A covering accumulation under a [Scan_loop] whose index is the cell's (no loop repeats a cell):
   the constant opening must reach the read inside the scan's body, or the zero would go while the
   read of the stale cell stayed. A direct call on the statement: nothing here is compiled. *)
let () =
  printf "--- a scan body's read is rewritten ---\n";
  let node = Ll_test.node_factory ~first_id:12580 ~dims:[| 4 |] () in
  let x = node "ze_scan_x" and acc = node "ze_scan_acc" in
  let i = Ll_test.sym () in
  let cell = [| Ll_test.iter i |] in
  let stmt =
    Ll_test.scan ~upto:3 i ~carried:[]
      (Ll_test.set acc cell (Ll_test.add (Ll_test.get acc cell) (Ll_test.get x cell)))
  in
  let reads_acc llc =
    Ll_test.count_scalar ~f:(function LL.Get (tn, _) -> Tn.equal tn acc | _ -> false) llc
  in
  p "the statement reads the accumulated cell" (reads_acc stmt = 1);
  match LL.seed_first_write ~tn:acc stmt with
  | None -> p "the scan's accumulation is rewritten" false
  | Some rewritten ->
      p "the scan's accumulation is rewritten" true;
      p "the rewritten scan no longer reads the cell" (reads_acc rewritten = 0)

(* The guard's cost model: a guarded first-iteration read costs an evaluation per iteration of the
   repeating loops per cell, to save one pass over the cells, so it is placed only where the
   repeating loops iterate no more times than the node has cells. The same reduction shape -- a
   repeating loop outside the cell loop, so nothing localizes and only the guard could seed it -- at
   both sides of the line: 4 trips into 16 cells is elided, 16 trips into 4 cells (the shape of a
   bias gradient reduced over the whole batch, which on CUDA got slower guarded, staging#1113) keeps
   its zero. A direct call on the kernel bodies: nothing here is compiled. *)
let () =
  printf "--- a guard is placed only where it pays ---\n";
  let node = Ll_test.node_factory ~first_id:12590 ~dims:[| 1 |] () in
  let zeros llc = Ll_test.count_stmt ~f:(function LL.Zero_out _ -> true | _ -> false) llc in
  let check_nest ~out nest =
    match LL.elide_covered_zeros [ LL.Zero_out out; nest ] with
    | [ zero_seg; Some nest' ] ->
        ( Option.value_map zero_seg ~default:0 ~f:zeros,
          first_iteration_guards [ nest' ],
          Option.is_some (LL.seed_first_write ~tn:out nest) )
    | _ -> (-1, -1, false)
  in
  let case ~trips ~cells =
    let src = node ~dims:[| trips; cells |] "ze_cost_src"
    and out = node ~dims:[| cells |] "ze_cost_out" in
    let r = Ll_test.sym () and i = Ll_test.sym () in
    let cell = [| Ll_test.iter i |] in
    let nest =
      Ll_test.loop_n r trips
        (Ll_test.loop_n i cells
           (Ll_test.set out cell
              (Ll_test.add (Ll_test.get out cell)
                 (Ll_test.get src [| Ll_test.iter r; Ll_test.iter i |]))))
    in
    check_nest ~out nest
  in
  let short_zeros, short_guards, short_seeded = case ~trips:4 ~cells:16 in
  let long_zeros, long_guards, long_seeded = case ~trips:16 ~cells:4 in
  p "4 trips into 16 cells: the guard pays, and seeds the accumulation" short_seeded;
  p "4 trips into 16 cells: the zero is dropped and the read guarded"
    (short_zeros = 0 && short_guards = 1);
  p "16 trips into 4 cells: the guard does not pay" (not long_seeded);
  p "16 trips into 4 cells: the zero stays and nothing is guarded"
    (long_zeros = 1 && long_guards = 0);
  (* Overflow in [pays]: either product overflowing must decline the guard, never wrap onto a value
     that satisfies [trips <= cells]. *)
  let ov_node = Ll_test.node_factory ~first_id:12620 ~dims:[| 1 |] () in
  (* 3 * factor wraps to 1 in OCaml int while both 3 and factor fit in [int]. *)
  let factor = (Int.max_value / 3 * 2) + 1 in
  let check_declined ~what ~out nest =
    let z, g, seeded = check_nest ~out nest in
    p (what ^ ": the guard is declined") (not seeded);
    p (what ^ ": the zero stays and nothing is guarded") (z = 1 && g = 0)
  in
  let one_d_body ~cells tag =
    let src = ov_node ~dims:[| cells |] (tag ^ "_src")
    and out = ov_node ~dims:[| cells |] (tag ^ "_out") in
    let i = Ll_test.sym () in
    let cell = [| Ll_test.iter i |] in
    ( out,
      Ll_test.loop_n i cells
        (Ll_test.set out cell (Ll_test.add (Ll_test.get out cell) (Ll_test.get src cell))) )
  in
  (* Trip product overflow: two fitting loop widths (3 and factor) whose unchecked product wraps to
     1 <= 4 cells. *)
  let out, body = one_d_body ~cells:4 "ze_ov_prod" in
  let r1 = Ll_test.sym () and r2 = Ll_test.sym () in
  check_declined ~what:"wrapped trip product into 4 cells" ~out
    (Ll_test.loop_n r1 3 (Ll_test.loop_n r2 factor body));
  (* Single loop width overflow in [+ 1]: [0 .. Int.max_value] wraps [hi - lo + 1] to
     [Int.min_value] <= 4 cells. *)
  let out, body = one_d_body ~cells:4 "ze_ov_width_add" in
  let r = Ll_test.sym () in
  check_declined ~what:"overflowing loop width (0..max_value) into 4 cells" ~out
    (Ll_test.loop ~from_:0 ~upto:Int.max_value r body);
  (* Single loop width overflow in [hi - lo]: [Int.min_value .. Int.max_value] wraps [hi - lo + 1]
     to 0 <= 4 cells. *)
  let out, body = one_d_body ~cells:4 "ze_ov_width_sub" in
  let r = Ll_test.sym () in
  check_declined ~what:"overflowing loop width (min_value..max_value) into 4 cells" ~out
    (Ll_test.loop ~from_:Int.min_value ~upto:Int.max_value r body);
  (* Localized-scope path ([scope_at]): narrow-format inner serial reduction with overflowing outer
     repeating loops ([3 * factor] wraps to 1 <= 4 cells). *)
  let bf_node = Ll_test.node_factory ~prec:Ir.Ops.bfloat16 ~first_id:12640 ~dims:[| 4 |] () in
  let src = bf_node "ze_ov_scope_src" and out = bf_node "ze_ov_scope_out" in
  let r1 = Ll_test.sym () and r2 = Ll_test.sym () and i = Ll_test.sym () and s = Ll_test.sym () in
  let cell = [| Ll_test.iter i |] in
  check_declined ~what:"localized narrow reduction with wrapped outer trip product" ~out
    (Ll_test.loop_n r1 3
       (Ll_test.loop_n r2 factor
          (Ll_test.loop_n i 4
             (Ll_test.loop_n s 4
                (Ll_test.set out cell
                   (Ll_test.add_own (Ll_test.get out cell) (Ll_test.get src cell)))))))

let () =
  let large_models = Utils.settings.large_models in
  Utils.settings.large_models <- false;
  Exn.protect
    ~finally:(fun () -> Utils.settings.large_models <- large_models)
    ~f:(fun () ->
      let open Ll_test in
      let node = node_factory ~first_id:12660 ~dims:[| 4 |] () in
      let out = node "ze_index_sum" in
      let try_seed ~from_ =
        let r = sym () and s = sym () and i = sym () in
        let at = [| iter i |] in
        let body = loop_n i 4 (set out at (add (get out at) (add (tag r s) (tick i)))) in
        let nest = loop ~from_ ~upto:(from_ + 1) r (loop ~from_ ~upto:(from_ + 1) s body) in
        LL.seed_first_write ~tn:out nest
      in
      let half_max = Int.of_int32_exn Int32.max_value / 2 in
      (* The initial sum fits int32; only the last iteration crosses its upper bound. *)
      claim "a later iteration can overflow the signed index sum, so the zero stays"
        (Option.is_none (try_seed ~from_:half_max));
      claim "a nearby reduction whose whole sum fits the signed index can seed its accumulator"
        (Option.is_some (try_seed ~from_:(half_max - 1))))
