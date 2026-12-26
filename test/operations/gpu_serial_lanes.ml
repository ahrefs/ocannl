(* gh-ocannl-1003 stage 1: the default GPU annotator's lane geometry. The online-softmax rewrite
   hoists the probability read out of the value width, leaving the value pass as

   for b, s, h { for t { p := P[b, s, h, t]; for e { O[b, s, h, e] += p * V[b, t, h, e] } } }

   whose plain path stops at the preamble: the presets took two of (b, s, h) and ran the [e] loop
   serially inside every thread. The lane geometry is Grid (b, s, h) -> Serial t -> Workgroup e: a
   lane recomputes the uniform [p] in its own register and owns its [O] cells.

   Legs: 1. the hoisted shape gets the lane geometry -- every Grid slot and the lane width, the lane
   bound inside the serial loop -- and executes every cell exactly (integer-valued data, so the
   comparison is exact on every backend); 2. a lane nest sharing its kernel with a plain nest
   declines (the slots would not line up) and keeps the plain plan -- since gh-ocannl-1133 every
   loop of each nest's plain chain, the lane nest's [(b, s, h)] splitting its last loop into a
   one-block [Grid] slot to meet the plain nest's three -- values exact; 3. a lane body reading
   another lane's cell declines (a cross-thread conflict) to the plain plan, values exact under the
   serial order; 4. a preamble holding an inlined reduction declines (every lane would recompute
   it); 5. the real pipeline: the rewritten attention's value pass is scheduled with lanes on a GPU
   backend and not on the CPU one, and the forward agrees with the composed model on the run's
   backend. The emitted kernel's lane binding sits inside the serial loop (a GPU backend's generated
   source; skipped on cc, which renders hardware loops serially); 6. the attention backward of a
   training step at a size above [gpu_schedule_min_parallel] (gh-ocannl-1124 point 1): on the GPU
   pipeline every nest of the fused backward (the per-row [D], dQ, dK, dV) and the composed
   backward's [dP] nest carries hardware geometry -- the all-serial kernel the issue reported is a
   toy-size artifact, the kernel's largest chain below the threshold -- and the fused gradients
   agree with the composed ones on the run's backend; 7. the device's economics (gh-ocannl-1167):
   where per-lane recompute is costly (HIP) a lane nest alone in its kernel still takes its lanes --
   the hoisted value pass, alone and in the pipeline -- but fission no longer cuts the fused dV from
   dK to keep them: the two share a kernel on the plain plan; [~lanes:false] keeps the plain plan,
   values exact; [auto] resolves per device, the run's own included; 8. a row statistic sharing the
   value pass's plain chain, before or after it, costs the value pass no lanes at either economics
   (gh-ocannl-1239): the plain-plan probe alone would merge the two into a kernel declining them,
   and the run's own pipeline, executed, keeps them, values exact. *)

open Base
open Stdio
open Ocannl.Nn_blocks.DSL_modules
open Verdict.Claims
module L = Ll_test
module LL = Ir.Low_level
module S = Ir.Schedule
module Train = Ocannl.Train
module Nn_blocks = Ocannl.Nn_blocks
module Generated = Test_utils.Generated
module Online_softmax = Ir.Online_softmax

let () = Utils.settings.output_debug_files_in_build_directory <- true
let backend_name = String.lowercase (Utils.get_global_arg ~arg_name:"backend" ~default:"")
let () = Generated.init ~backend_name

(* The register a lane binds on each GPU dialect; [None] on the C backends, which render hardware
   loops serially. *)
let lane_register =
  match backend_name with
  | "metal" -> Some "lid.x"
  | "cuda" | "hip" -> Some "threadIdx.x"
  | _ -> None

let b_n = 2
let s_n = 16
let h_n = 4
let t_n = 16
let e_n = 32
let node = L.node_factory ~first_id:1003000 ~dims:[| b_n; s_n; h_n; e_n |] ()

(* Integer-valued operands varying with every symbol of their iteration: every product and partial
   sum below stays an exact float, so the device's summation order is observable only through which
   cells it adds, never through rounding. *)
let p_value b s h t = Float.of_int (1 + ((b + (2 * s) + (3 * h) + (5 * t)) % 7))
let v_value b t h e = Float.of_int (1 + (((7 * b) + (3 * h) + (5 * t) + e) % 11))
let o_seed b s h e = Float.of_int ((((((b * s_n) + s) * h_n) + h) * e_n) + e)

let fill ~dims f =
  let n = Array.fold dims ~init:1 ~f:( * ) in
  Array.init n ~f:(fun i -> f (L.unflat ~dims i))

let p_dims = [| b_n; s_n; h_n; t_n |]
let v_dims = [| b_n; t_n; h_n; e_n |]
let o_dims = [| b_n; s_n; h_n; e_n |]

type lane_case = {
  name : string;
  opt : LL.optimized;
  seed : (Ir.Tnode.t * float array) list;
  read : Ir.Tnode.t list;
  expected : float array list;
}

let r_dims = [| b_n; s_n; h_n |]
let r_seed b s h = Float.of_int (1000 + (((((b * s_n) + s) * h_n) + h) * 3))

(* The hoisted value pass over [P], [V] into [O], with the lane body [body] (given the local [p] and
   the symbols), optionally followed by a plain elementwise nest writing [Q], and optionally beside
   ([`Before] or [`After] it) a row statistic [R[b, s, h] += P[b, s, h, t]] (leg 8). *)
let hoisted ~name ~lane_body ~reference ?(with_plain = false) ?row_statistic () =
  let p_tn = node ~dims:p_dims (name ^ "_p")
  and v_tn = node ~dims:v_dims (name ^ "_v")
  and o_tn = node ~dims:o_dims (name ^ "_o")
  and q_tn = node ~dims:o_dims (name ^ "_q")
  and r_tn = node ~dims:r_dims (name ^ "_r")
  and p_local = node ~dims:[| 1 |] (name ^ "_prob") in
  let p = LL.get_scope p_local in
  let b = L.sym () and s = L.sym () and h = L.sym () and t = L.sym () and e = L.sym () in
  let value_pass =
    L.loop_n b b_n @@ L.loop_n s s_n @@ L.loop_n h h_n @@ L.loop_n t t_n
    @@ LL.unflat_lines
         [
           L.declare_local p;
           LL.Set_local (p, L.get p_tn [| L.iter b; L.iter s; L.iter h; L.iter t |]);
           L.loop_n e e_n (lane_body ~o_tn ~v_tn ~p ~b ~s ~h ~t ~e);
         ]
  in
  let plain =
    let b = L.sym () and s = L.sym () and h = L.sym () and e = L.sym () in
    L.loop_n b b_n @@ L.loop_n s s_n @@ L.loop_n h h_n @@ L.loop_n e e_n
    @@ L.set q_tn
         [| L.iter b; L.iter s; L.iter h; L.iter e |]
         (L.add (L.mul (L.c 100.) (L.tag b s)) (L.tag h e))
  in
  let row =
    let b = L.sym () and s = L.sym () and h = L.sym () and t = L.sym () in
    let r_idx = [| L.iter b; L.iter s; L.iter h |] in
    L.loop_n b b_n @@ L.loop_n s s_n @@ L.loop_n h h_n @@ L.loop_n t t_n
    @@ L.set r_tn r_idx
         (L.add (L.get r_tn r_idx) (L.get p_tn [| L.iter b; L.iter s; L.iter h; L.iter t |]))
  in
  let llc = if with_plain then L.seq value_pass plain else value_pass in
  let llc =
    match row_statistic with
    | None -> llc
    | Some `Before -> L.seq row llc
    | Some `After -> L.seq llc row
  in
  let with_row = Option.is_some row_statistic in
  let materialized =
    [ p_tn; v_tn; o_tn ] @ (if with_plain then [ q_tn ] else []) @ if with_row then [ r_tn ] else []
  in
  let read = (o_tn :: (if with_plain then [ q_tn ] else [])) @ if with_row then [ r_tn ] else [] in
  let opt =
    L.optimize
      ~requests:(L.inlined p_local @ List.concat_map read ~f:L.stored)
      ~materialized ~name llc
  in
  let seed =
    [
      (p_tn, fill ~dims:p_dims (fun i -> p_value i.(0) i.(1) i.(2) i.(3)));
      (v_tn, fill ~dims:v_dims (fun i -> v_value i.(0) i.(1) i.(2) i.(3)));
      (o_tn, fill ~dims:o_dims (fun i -> o_seed i.(0) i.(1) i.(2) i.(3)));
    ]
    @ if with_row then [ (r_tn, fill ~dims:r_dims (fun i -> r_seed i.(0) i.(1) i.(2))) ] else []
  in
  let expected_r =
    fill ~dims:r_dims (fun i ->
        List.fold (List.range 0 t_n)
          ~init:(r_seed i.(0) i.(1) i.(2))
          ~f:(fun acc t -> acc +. p_value i.(0) i.(1) i.(2) t))
  in
  let expected_o = reference () in
  let expected_q =
    fill ~dims:o_dims (fun i ->
        let tag x y = Float.of_int (1 + (10 * x) + y) in
        (100. *. tag i.(0) i.(1)) +. tag i.(2) i.(3))
  in
  {
    name;
    opt;
    seed;
    read;
    expected =
      ((expected_o :: (if with_plain then [ expected_q ] else []))
      @ if with_row then [ expected_r ] else []);
  }

(* [O[b, s, h, e] += p * V[b, t, h, e]], in the serial order: t ascending per cell. *)
let accumulate ~o_tn ~v_tn ~p ~b ~s ~h ~t ~e =
  let o_idx = [| L.iter b; L.iter s; L.iter h; L.iter e |] in
  L.set o_tn o_idx
    (L.add (L.get o_tn o_idx)
       (L.mul (LL.Get_local p) (L.get v_tn [| L.iter b; L.iter t; L.iter h; L.iter e |])))

let accumulate_reference () =
  fill ~dims:o_dims (fun i ->
      let b, s, h, e = (i.(0), i.(1), i.(2), i.(3)) in
      List.fold (List.range 0 t_n) ~init:(o_seed b s h e) ~f:(fun acc t ->
          acc +. (p_value b s h t *. v_value b t h e)))

(* [O[b, s, h, e] := O[b, s, h, E-1-e] + p]: lane [e] reads the cell lane [E-1-e] writes. *)
let mirror ~o_tn ~v_tn:_ ~p ~b ~s ~h ~t:_ ~e =
  L.set o_tn
    [| L.iter b; L.iter s; L.iter h; L.iter e |]
    (L.add
       (L.get o_tn [| L.iter b; L.iter s; L.iter h; L.aff [ (-1, e) ] (e_n - 1) |])
       (LL.Get_local p))

let mirror_reference () =
  let o = fill ~dims:o_dims (fun i -> o_seed i.(0) i.(1) i.(2) i.(3)) in
  for b = 0 to b_n - 1 do
    for s = 0 to s_n - 1 do
      for h = 0 to h_n - 1 do
        for t = 0 to t_n - 1 do
          let p = p_value b s h t in
          for e = 0 to e_n - 1 do
            let at e = L.flat ~dims:o_dims [| b; s; h; e |] in
            o.(at e) <- o.(at (e_n - 1 - e)) +. p
          done
        done
      done
    done
  done;
  o

(* Whether [llc] holds the lane shape: a Serial loop whose body is scope-local work ahead of one
   loop of axis [inner] (default [Workgroup]: the lane geometry; [Serial]: the unannotated
   hoist). *)
let lane_under_serial ?(inner = LL.Workgroup) (llc : LL.t) =
  let strip stmts = List.filter stmts ~f:(function LL.Noop | LL.Comment _ -> false | _ -> true) in
  let rec go (llc : LL.t) =
    match llc with
    | LL.For_loop { axis = LL.Serial; body; _ } -> (
        match List.rev (strip (LL.flat_lines [ body ])) with
        | LL.For_loop { axis; _ } :: preamble
          when LL.equal_axis_type axis inner
               && (not (List.is_empty preamble))
               && List.for_all preamble ~f:(function
                 | LL.Declare_local _ | LL.Set_local _ -> true
                 | _ -> false) ->
            true
        | _ -> go body)
    | LL.For_loop { body; _ } | LL.If { body; _ } | LL.Scan_loop { body; _ } -> go body
    | LL.Seq (a, b) -> go a || go b
    | _ -> false
  in
  go llc

let dims_are (d : LL.launch_dims) ~grid ~block =
  Array.equal Int.equal d.LL.grid grid && Array.equal Int.equal d.LL.block block

let execute case =
  let scheduled =
    S.apply (S.default_gpu ~block_size:256 ~min_parallel:64 ~workgroup_fill:1 case.opt) case.opt
  in
  let got = L.execute ~name:case.name scheduled ~seed:case.seed ~read:case.read in
  (scheduled, got)

let check_values case got =
  List.iter2_exn (List.zip_exn case.read got) case.expected ~f:(fun (tn, got) want ->
      p_all2
        (Stdlib.Format.asprintf "%s: every cell of %a holds the serial order's exact value"
           case.name Ir.Tnode.Debug_name.pp (Ir.Tnode.debug_name tn))
        got want ~f:Float.equal)

(* The rewritten attention, for leg 5 (online_softmax.ml's model at a size the presets alone leave
   under-parallel). One head of width 32 is above the recompute cap
   ([virtualize_max_inline_reduction] = 16), so the scores are stored and the value pass's preamble
   reads them; four heads of width 8 are under it, so the preamble recomputes [q . k] inline. *)
let batch = 2
let seq = 16
let d_model = 32

let attention ~heads =
  let x =
    TDSL.range_of_shape ~label:[ "x" ] ~batch_dims:[ batch; seq ] ~input_dims:[]
      ~output_dims:[ d_model ] ()
  in
  (* Scaled into [0, 1), as leg 6's input is. Unscaled, the scores reach ~1.6e5, where one ulp is
     ~0.016: the softmax is saturated, so the parity reduces to agreeing on the argmax, and a
     fast-math compiler contracting the score's scaling with [- max] into one FMA in a kernel other
     than the one that rounded the score into the max leaves the max cell at [exp(residual)], not 1
     -- a 0.4% error, which HIP showed once fission split the composed softmax (gh-ocannl-1126). *)
  let scale = Float.of_int (batch * seq * d_model) in
  let%op x = x /. !.scale in
  let mask =
    NTDSL.init ~batch_alignment:`Suffix ~l:"mask" ~prec:Ir.Ops.single ~b:[ seq ] ~i:[ seq ] ~o:[]
      ~f:(function [| s; t |] -> if s >= t then 1. else 0. | _ -> assert false)
      ()
  in
  let block =
    Nn_blocks.multi_head_attention ~label:[ "lanes" ] ~num_heads:heads ~d_k:(d_model / heads)
      ~d_v:(d_model / heads) ()
  in
  let%op y = x + block ~train_step:None ~mask x in
  y

let forward ~heads ~on =
  Tensor.unsafe_reinitialize ();
  Ir.Online_softmax.set_enabled (Some on);
  let t = attention ~heads in
  let ctx = Train.forward_once (Context.auto ()) t in
  let values = Context.get_values ctx t.Tensor.value in
  let optimized =
    Ir.Assignments.lower_resolved ~unoptim_ll_source:None ~ll_source:None ~cd_source:None
      ~name:"lanes_probe" []
      (Ir.Assignments.resolve_comp (LL.empty_optimize_ctx ())
         (Ir.Assignments.with_requests (L.stored t.Tensor.value) t.Tensor.forward))
  in
  Ir.Online_softmax.set_enabled None;
  (values, optimized)

let () =
  eprintf "gpu_serial_lanes backend: %s (not part of the golden)\n%!" backend_name;
  printf "--- leg 1: the hoisted value pass takes the lane geometry ---\n";
  let case =
    hoisted ~name:"lanes_hoisted" ~lane_body:accumulate ~reference:accumulate_reference ()
  in
  p "lanes_hoisted: the optimized nest keeps the hoisted shape"
    (lane_under_serial ~inner:LL.Serial case.opt.llc);
  let scheduled, got = execute case in
  p "lanes_hoisted: Grid (h, s, b) on .x, .y, .z and a 32-wide lane"
    (dims_are (LL.launch_dims scheduled.llc) ~grid:[| h_n; s_n; b_n |] ~block:[| e_n; 1; 1 |]);
  p "lanes_hoisted: the Workgroup lane sits inside the serial key loop, past the preamble"
    (lane_under_serial scheduled.llc);
  check_values case got;
  let claim = "lanes_hoisted: the emitted kernel binds the lane inside the serial loop" in
  (match lane_register with
  | None -> skipped ~backend:backend_name claim
  | Some register ->
      let src = Generated.read case.name in
      let first_for = String.substr_index src ~pattern:"for (" in
      let lane = String.substr_index src ~pattern:register in
      p claim (match (first_for, lane) with Some f, Some l -> f < l | _ -> false));

  printf "--- leg 2: a lane nest sharing its kernel with a plain nest keeps the plain plan ---\n";
  let case =
    hoisted ~name:"lanes_mixed" ~lane_body:accumulate ~reference:accumulate_reference
      ~with_plain:true ()
  in
  let scheduled, got = execute case in
  p "lanes_mixed: no lane geometry" (not (lane_under_serial scheduled.llc));
  p "lanes_mixed: the plain plans, Grid (h, s, b) x Workgroup e with the lane nest's h split"
    (dims_are (LL.launch_dims scheduled.llc) ~grid:[| h_n; s_n; b_n |] ~block:[| e_n; 1; 1 |]);
  check_values case got;

  printf "--- leg 3: a lane reading another lane's cell declines ---\n";
  let case = hoisted ~name:"lanes_mirror" ~lane_body:mirror ~reference:mirror_reference () in
  let scheduled, got = execute case in
  p "lanes_mirror: no lane geometry" (not (lane_under_serial scheduled.llc));
  p "lanes_mirror: the plain plan, Grid (s, b) x Workgroup h"
    (dims_are (LL.launch_dims scheduled.llc) ~grid:[| s_n; b_n; 1 |] ~block:[| h_n; 1; 1 |]);
  check_values case got;

  printf "--- leg 4: a preamble holding an inlined reduction keeps the plain plan ---\n";
  (* Every lane recomputes the preamble, so a lane geometry multiplies its work by the lane width:
     the recomputed score [q . k] of the flash-attention form cost 1.5x at seq 1024 on Metal that
     way (benchmarks/report-gh1003-stage1.md). The scope is spliced into the optimized record by
     hand -- the annotator reads only the code and the placements -- so the leg is structural. *)
  let case =
    hoisted ~name:"lanes_scoped" ~lane_body:accumulate ~reference:accumulate_reference ()
  in
  let k_tn = node ~dims:v_dims "lanes_scoped_k" and acc = node ~dims:[| 1 |] "lanes_scoped_acc" in
  let optimize_ctx =
    L.admit ~requests:((k_tn, Ir.Tnode.Materialize) :: L.inlined acc) case.opt.optimize_ctx
  in
  let acc = LL.get_scope acc in
  let rec splice (llc : LL.t) : LL.t =
    match llc with
    | LL.For_loop fc -> LL.For_loop { fc with body = splice fc.body }
    | LL.Seq (a, b) -> LL.Seq (splice a, splice b)
    | LL.Set_local (p, (LL.Get (_, idcs) as read)) ->
        let d = L.sym () in
        let reduce =
          LL.Local_scope
            {
              id = acc;
              body =
                LL.Seq
                  ( LL.Set_local (acc, read),
                    L.loop_n d 4
                      (LL.Set_local
                         ( acc,
                           L.add (LL.Get_local acc)
                             (L.get k_tn
                                [|
                                  L.Idx.Index_vec.get idcs 0;
                                  L.Idx.Index_vec.get idcs 3;
                                  L.Idx.Index_vec.get idcs 2;
                                  L.iter d;
                                |]) )) );
              orig_indices = L.Idx.Index_vec.singleton (L.fixed 0);
              mint = LL.Schedule_minted;
            }
        in
        LL.Set_local (p, reduce)
    | other -> other
  in
  let scoped = { case.opt with optimize_ctx; llc = splice case.opt.llc } in
  p "lanes_scoped: the preamble holds the inlined loop" (not (LL.equal scoped.llc case.opt.llc));
  let scheduled =
    S.apply (S.default_gpu ~block_size:256 ~min_parallel:64 ~workgroup_fill:1 scoped) scoped
  in
  p "lanes_scoped: no lane geometry" (not (lane_under_serial scheduled.llc));
  p "lanes_scoped: the plain plan, Grid (s, b) x Workgroup h"
    (dims_are (LL.launch_dims scheduled.llc) ~grid:[| s_n; b_n; 1 |] ~block:[| h_n; 1; 1 |]);

  printf "--- leg 5: the rewritten attention's value pass, through the real pipeline ---\n";
  List.iter
    [ ("stored scores", 1); ("recomputed scores", 4) ]
    ~f:(fun (form, heads) ->
      let composed, _ = forward ~heads ~on:false in
      let rewritten, optimized = forward ~heads ~on:true in
      let segments backend_name =
        S.maybe_default_schedules
          ~facts:(Context.backend_facts_of_name backend_name)
          ~static_indices:[] optimized
        |> List.map ~f:(fun (o : LL.optimized) -> o.llc)
      in
      (* The CPU pipeline first: the GPU one promotes statement-crossing locals in this lineage. *)
      let cpu = segments "cc" in
      p_exists
        (Printf.sprintf "attention, %s: the lowering carries the hoisted value pass" form)
        [ optimized.llc ]
        ~f:(lane_under_serial ~inner:LL.Serial);
      p_none
        (Printf.sprintf "attention, %s: the CPU preset schedules no lanes" form)
        cpu ~f:lane_under_serial;
      let gpu = segments "metal" in
      if heads = 1 then
        p_exists
          (Printf.sprintf "attention, %s: a GPU segment schedules the value pass with lanes" form)
          gpu ~f:lane_under_serial
      else
        p_none
          (Printf.sprintf
             "attention, %s: no GPU segment takes lanes (every lane would recompute the dot \
              product)"
             form)
          gpu ~f:lane_under_serial;
      let close_tol w = Float.(1e-4 *. max 1. (abs w)) in
      p_close
        (Printf.sprintf "attention, %s: the rewritten forward agrees with the composed one" form)
        rewritten composed ~tol:close_tol)

(* Leg 6: the training step's attention backward, fused and composed, at [train_seq] -- large enough
   that every backward nest's chain ([b x s] rows or [b x t] keys, 128 threads) clears
   [gpu_schedule_min_parallel] (64). One head of width 32, above the recompute cap: the scores are
   stored, as in gpt2_mini (treatment D1 of benchmarks/report-gh1002-fused-backward.md). *)
let train_seq = 64

let train_step ~bwd =
  Tensor.unsafe_reinitialize ();
  Online_softmax.set_enabled (Some true);
  Online_softmax.set_backward_enabled (Some bwd);
  let x =
    TDSL.range_of_shape ~label:[ "x" ] ~batch_dims:[ batch; train_seq ] ~input_dims:[]
      ~output_dims:[ d_model ] ()
  in
  (* Scaled into [0, 1): a saturated softmax would make the gradient parity vacuous. *)
  let scale = Float.of_int (batch * train_seq * d_model) in
  let%op x = x /. !.scale in
  let mask =
    NTDSL.init ~batch_alignment:`Suffix ~l:"mask" ~prec:Ir.Ops.single ~b:[ train_seq ]
      ~i:[ train_seq ] ~o:[]
      ~f:(function [| s; t |] -> if s >= t then 1. else 0. | _ -> assert false)
      ()
  in
  let block =
    Nn_blocks.multi_head_attention ~label:[ "attn" ] ~num_heads:1 ~d_k:d_model ~d_v:d_model ()
  in
  let%op y = x + block ~train_step:None ~mask x in
  let%op loss = (y *. y) ++ "... | ... => 0" in
  let params =
    Set.to_list y.Tensor.params
    |> List.sort ~compare:(fun a b ->
        Int.compare a.Tensor.value.Ir.Tnode.id b.Tensor.value.Ir.Tnode.id)
  in
  let requests =
    List.map params ~f:(fun p ->
        ((Option.value_exn p.Tensor.diff).Tensor.grad, Ir.Tnode.Materialize))
  in
  let update = Train.grad_update loss |> Ir.Assignments.with_requests requests in
  let ctx = Train.init_params (Context.auto ()) Ir.Indexing.Empty loss in
  (* The routine runs the run's own default pipeline at the run's own device limits, so a Metal or
     CUDA run executes [cut]'s geometry and a HIP run [admitted]'s (gh-ocannl-1167); its segments
     are kept, and its lowering, as that pipeline received it, is what the GPU pipeline is asked
     about below. *)
  let limits = Context.hardware_limits ctx in
  let captured = ref None and executed = ref [] in
  let ctx, routine =
    Context.compile
      ~kernels_transform:(fun o ->
        captured := Some o;
        let segments =
          S.default_schedule
            ~facts:(Context.backend_facts_of_name backend_name)
            ~limits ~static_indices:[] o
        in
        executed :=
          List.map (LL.Scheduled.segments segments) ~f:(fun (seg : LL.optimized) ->
              LL.flat_lines [ seg.llc ]);
        segments)
      ctx update Ir.Indexing.Empty
  in
  (* Every gradient is prefilled clear of its result, differently in the fused and the composed
     step: fresh buffers are already zero, so a gradient zero that never runs would be invisible,
     and one both steps drop would leave the same prefill in both (gh-ocannl-1625). *)
  let prefill ctx p =
    let grad = (Option.value_exn p.Tensor.diff).Tensor.grad in
    let n = Array.fold (Ir.Tnode.dims_array grad) ~init:1 ~f:( * ) in
    Context.set_values ctx grad
      (Array.init n ~f:(fun k -> Float.of_int ((if bwd then 2000 else 1000) + k)))
  in
  let ctx = Context.run (List.fold params ~init:ctx ~f:prefill) routine in
  let grads =
    Array.concat
      (List.map params ~f:(fun p ->
           Context.get_values ctx (Option.value_exn p.Tensor.diff).Tensor.grad))
  in
  Online_softmax.set_enabled None;
  Online_softmax.set_backward_enabled None;
  (grads, Option.value_exn !captured, !executed)

(* At the economics measured on Metal and CUDA (gh-ocannl-1124): [auto] then gives dK and dQ their
   lanes, as on those devices. *)
let cheap =
  {
    Ir.Backend_intf.no_hardware_limits with
    Ir.Backend_intf.simdgroup_width = Some 32;
    lane_scalar_recompute_cheap = true;
  }

(* At the economics measured on HIP (gh-ocannl-1167). *)
let costly = { cheap with lane_scalar_recompute_cheap = false }

(* A computing statement writing a node named by [writes]: it writes it and reads something, which
   leaves out the gradients' zeroing kernels. *)
let computes stmt ~writes =
  let accesses = LL.affine_accesses stmt in
  List.exists accesses ~f:(fun (a : Ir.Tnode.t Ir.Affine.access) -> not a.a_write)
  && List.exists accesses ~f:(fun (a : Ir.Tnode.t Ir.Affine.access) -> a.a_write && writes a.a_tn)

(* The GPU pipeline's segments, as their top-level statements, each run on the captured lowering. *)
let gpu_segments ?(limits = cheap) (o : LL.optimized) =
  S.maybe_default_schedules ~facts:Ir.Backend_intf.metal_facts ~limits ~static_indices:[] o
  |> List.map ~f:(fun (seg : LL.optimized) -> LL.flat_lines [ seg.LL.llc ])

(* The top-level statements of the GPU pipeline's segments that compute a node named by [writes]. *)
let gpu_statements ?limits (o : LL.optimized) ~writes =
  List.concat (gpu_segments ?limits o) |> List.filter ~f:(computes ~writes)

(* A loop bound to GPU threads: Unrolled and Vectorized loops still run inside one thread. *)
let rec hardware (llc : LL.t) =
  match llc with
  | LL.For_loop { axis = LL.Grid | LL.Workgroup | LL.Workgroup_reduce; _ } -> true
  | LL.For_loop { body; _ } -> hardware body
  | LL.Seq (a, b) -> hardware a || hardware b
  | LL.If { body; _ } | LL.Scan_loop { body; _ } -> hardware body
  | _ -> false

(* A [Workgroup] lane bound inside a [Serial] loop: the lane geometry's shape, whatever the preamble
   holds. *)
let rec lane_inside_serial ?(under = false) (llc : LL.t) =
  match llc with
  | LL.For_loop { axis = LL.Workgroup; _ } when under -> true
  | LL.For_loop { axis = LL.Serial; body; _ } -> lane_inside_serial ~under:true body
  | LL.For_loop { body; _ } | LL.If { body; _ } | LL.Scan_loop { body; _ } ->
      lane_inside_serial ~under body
  | LL.Seq (a, b) -> lane_inside_serial ~under a || lane_inside_serial ~under b
  | _ -> false

(* A [Workgroup_reduce] loop: the cooperative preamble reduction (gh-ocannl-1124). *)
let rec reduce_lane (llc : LL.t) =
  match llc with
  | LL.For_loop { axis = LL.Workgroup_reduce; _ } -> true
  | LL.For_loop { body; _ } | LL.If { body; _ } | LL.Scan_loop { body; _ } -> reduce_lane body
  | LL.Seq (a, b) -> reduce_lane a || reduce_lane b
  | _ -> false

let () =
  printf "--- leg 6: the attention backward of a training step carries hardware geometry ---\n";
  let composed, composed_opt, _ = train_step ~bwd:false in
  let fused, fused_opt, fused_executed = train_step ~bwd:true in
  List.iter
    [
      ("fused D", fused_opt, Test_utils.Node_lookup.has_name_substring ~substring:"bwd_rowdot");
      ("fused dQ", fused_opt, Test_utils.Node_lookup.has_name_suffix ~suffix:"q.grad");
      ("fused dK", fused_opt, Test_utils.Node_lookup.has_name_suffix ~suffix:"k.grad");
      ("fused dV", fused_opt, Test_utils.Node_lookup.has_name_suffix ~suffix:"v.grad");
      ("composed dP", composed_opt, Test_utils.Node_lookup.has_name_suffix ~suffix:"softmax.grad");
    ]
    ~f:(fun (what, o, writes) ->
      let stmts = gpu_statements o ~writes in
      p (Printf.sprintf "%s: the GPU pipeline emits its nest" what) (not (List.is_empty stmts));
      p_all
        (Printf.sprintf "%s: every nest writing it runs under a Grid or Workgroup loop" what)
        stmts ~f:hardware);
  (* gh-ocannl-1124: dK's own nest takes the lanes -- its preamble's [dp] no longer keeps it on the
     plain plan -- with [dp] computed by the lanes together. *)
  let dk =
    gpu_statements fused_opt ~writes:(Test_utils.Node_lookup.has_name_suffix ~suffix:"k.grad")
  in
  p_all "fused dK: every nest writing it binds a Workgroup lane inside the serial query loop" dk
    ~f:lane_inside_serial;
  p_all "fused dK: every nest writing it computes dp as a Workgroup_reduce over the lanes" dk
    ~f:reduce_lane;
  let close_tol w = Float.(1e-4 *. max 1. (abs w)) in
  p "the fused step's parameter gradients are not identically zero"
    (Array.exists fused ~f:(fun v -> Float.(v <> 0.)));
  p_close "the fused step's parameter gradients agree with the composed ones within 1e-4 relative"
    fused composed ~tol:close_tol;
  (* dV's preamble is loop-free ([p] alone), so the stage-1 rule alone gives it lanes. *)
  let writes_dk = Test_utils.Node_lookup.has_name_suffix ~suffix:"k.grad"
  and writes_dv = Test_utils.Node_lookup.has_name_suffix ~suffix:"v.grad" in
  p_all "fused dV: every nest writing it binds a Workgroup lane inside the serial query loop"
    (gpu_statements fused_opt ~writes:writes_dv)
    ~f:lane_inside_serial;

  printf "--- leg 7: lanes where per-lane recompute is costly ---\n";
  let case =
    hoisted ~name:"lanes_costly" ~lane_body:accumulate ~reference:accumulate_reference ()
  in
  let costly_sched =
    S.default_gpu ~block_size:256 ~min_parallel:64 ~workgroup_fill:1 ~limits:costly case.opt
  in
  p "lanes_costly: alone in its kernel, the hoisted value pass still takes the lane geometry"
    (lane_under_serial (S.apply costly_sched case.opt).llc);
  let off =
    S.apply
      (S.default_gpu ~block_size:256 ~min_parallel:64 ~workgroup_fill:1 ~lanes:false ~limits:costly
         case.opt)
      case.opt
  in
  p "lanes_costly: with the lanes off, no lane geometry" (not (lane_under_serial off.llc));
  p "lanes_costly: with the lanes off, the plain plan, Grid (s, b) x Workgroup h"
    (dims_are (LL.launch_dims off.llc) ~grid:[| s_n; b_n; 1 |] ~block:[| h_n; 1; 1 |]);
  check_values case (L.execute ~name:case.name off ~seed:case.seed ~read:case.read);
  let _, optimized = forward ~heads:1 ~on:true in
  p_exists "attention, costly lanes: a GPU segment schedules the value pass with lanes"
    (List.map (gpu_segments ~limits:costly optimized) ~f:LL.unflat_lines)
    ~f:lane_under_serial;
  let segments = gpu_segments ~limits:costly fused_opt in
  (* The training step's own forward keeps its lanes too: no plain-plan merge took its value pass
     into a kernel that declines them. dQ, dK and dV take none at these economics (dK and dQ: the
     preamble reduction is refused), so a lane nest here is the forward's. *)
  let writes_grad tn =
    List.exists [ "q.grad"; "k.grad"; "v.grad" ] ~f:(fun suffix ->
        Test_utils.Node_lookup.has_name_suffix tn ~suffix)
  in
  p_exists "training forward, costly lanes: the value pass is scheduled with lanes"
    (List.concat segments) ~f:(fun stmt ->
      lane_under_serial stmt && not (computes stmt ~writes:writes_grad));
  let dv = List.filter (List.concat segments) ~f:(computes ~writes:writes_dv) in
  p "fused dV, costly lanes: the GPU pipeline emits its nest" (not (List.is_empty dv));
  p_all "fused dV, costly lanes: every nest writing it runs under a Grid or Workgroup loop" dv
    ~f:hardware;
  p_none "fused dV, costly lanes: no nest writing it binds a lane inside the serial query loop" dv
    ~f:lane_inside_serial;
  p_all "fused dV, costly lanes: every segment computing it computes dK too, merged off the lanes"
    (List.filter segments ~f:(List.exists ~f:(computes ~writes:writes_dv)))
    ~f:(List.exists ~f:(computes ~writes:writes_dk));
  (* The control: the same pipeline whose merge probe keeps the lanes -- [cut], what HIP ran before
     gh-ocannl-1167 -- leaves dV in a kernel without dK. *)
  let cut =
    S.fission_scheduled ~promote_locals:true
      ~keep_mapping:(S.mapping_probe (fun o -> S.default_gpu ~limits:costly o))
      ~preset:(fun o -> S.default_gpu ~limits:costly o)
      ~zero_sched:(S.zero_expansion ~limits:costly) ~static_indices:[] fused_opt
    |> List.map ~f:(fun (_, _, _, (post : LL.optimized)) -> LL.flat_lines [ post.LL.llc ])
  in
  let with_dv = List.filter cut ~f:(List.exists ~f:(computes ~writes:writes_dv)) in
  p "fused dV, cut for its lanes: a segment computes it" (not (List.is_empty with_dv));
  p_none "fused dV, cut for its lanes: no segment computing it computes dK" with_dv
    ~f:(List.exists ~f:(computes ~writes:writes_dk));
  let resolves limits mode = S.equal_serial_lanes (S.serial_lanes_for limits) mode in
  p "auto where per-lane recompute is cheap cuts for the lanes" (resolves cheap S.Lanes_cut);
  p "auto where it is not admits them without cutting" (resolves costly S.Lanes_admitted);
  p "auto on an unmeasured device admits them without cutting"
    (resolves Ir.Backend_intf.no_hardware_limits S.Lanes_admitted);
  let measured =
    match backend_name with "metal" | "cuda" -> S.Lanes_cut | _ -> S.Lanes_admitted
  in
  p "auto on the run's backend resolves to its measured mode"
    (resolves (Context.hardware_limits (Context.auto ())) measured);
  (* The segments leg 6's fused step EXECUTED, whose gradients matched the composed ones: the
     geometry the run's device ships, so the value check and these claims are about one pipeline.
     Under either mode dV shares its kernel with dK. Where per-lane recompute is cheap ([cut]), dK
     takes its lanes too (the cooperative preamble, gh-ocannl-1124) on dV's topology, so the merge
     costs no nest its lanes and fission keeps no boundary for them: dV is cut from dK only where dK
     runs the plain plan, which is the costly control above. *)
  let claim =
    "executed fused step: every segment computing dV computes dK beside it, on the device's mode \
     (cut: both on their lanes; admitted: dV off the lanes)"
  in
  let executed_dv = List.filter fused_executed ~f:(List.exists ~f:(computes ~writes:writes_dv)) in
  if not (Ir.Backend_intf.binds_hardware_grid (Context.backend_facts_of_name backend_name)) then
    skipped ~backend:backend_name claim
  else
    p_all claim executed_dv ~f:(fun seg ->
        let dv = List.filter seg ~f:(computes ~writes:writes_dv)
        and dk = List.filter seg ~f:(computes ~writes:writes_dk) in
        (not (List.is_empty dk))
        &&
        match measured with
        | S.Lanes_cut -> List.for_all (dv @ dk) ~f:lane_inside_serial
        | _ -> not (List.exists dv ~f:lane_inside_serial));
  (* The structural leg of the cut mode (gh-ocannl-1626): per-PR CI runs cc, where the claim above
     is skipped, and the costly claims above pin only the admitted mode's merge. The segments are
     the GPU pipeline's, computed on the host, so the cheap device's are computed here whatever the
     host; the costly segments above, whose dV runs off the lanes, are the control. *)
  let cheap_dv =
    List.filter
      (gpu_segments ~limits:cheap fused_opt)
      ~f:(List.exists ~f:(computes ~writes:writes_dv))
  in
  p_all
    "fused dV, cheap lanes: every segment computing it computes dK beside it, both on their lanes"
    cheap_dv ~f:(fun seg ->
      let dv = List.filter seg ~f:(computes ~writes:writes_dv)
      and dk = List.filter seg ~f:(computes ~writes:writes_dk) in
      (not (List.is_empty dk)) && List.for_all (dv @ dk) ~f:lane_inside_serial)

(* Leg 8 (gh-ocannl-1239): a row statistic -- [R[b, s, h] += P[b, s, h, t]], whose chain is the
   value pass's plain one, [(b, s, h)], and whose path has no lane extension -- beside the hoisted
   value pass, in either order. The two are conflict-free and their plain plans match, so the
   plain-plan probe alone merges them, and [lane_geometry] declines the merged kernel (a plain nest
   beside a lane nest): the value pass would lose its lanes to a neighbour lanes could never
   reach. *)

(* The run's own default pipeline on the run's device -- [admitted] on HIP, [cut] on Metal and CUDA
   -- compiled and executed: the executed segments' top-level statements and the values read. *)
let execute_pipeline case =
  let ctx = Context.auto () in
  let limits = Context.hardware_limits ctx in
  let executed = ref [] in
  let ctx, routine =
    Context.link
      (Context.compile_lowered
         ~kernels_transform:(fun o ->
           let segments =
             S.default_schedule
               ~facts:(Context.backend_facts_of_name backend_name)
               ~limits ~static_indices:[] o
           in
           executed :=
             List.map (LL.Scheduled.segments segments) ~f:(fun (seg : LL.optimized) ->
                 LL.flat_lines [ seg.llc ]);
           segments)
         ctx
         (Context.lowering_as_written ~name:case.name case.opt))
  in
  let ctx = L.run_linked (ctx, routine) ~seed:case.seed in
  (List.map case.read ~f:(Context.get_values ctx), !executed)

let () =
  printf "--- leg 8: a row statistic beside the value pass costs it no lanes ---\n";
  List.iter
    [ ("after", `After); ("before", `Before) ]
    ~f:(fun (order, row_statistic) ->
      let case =
        hoisted ~name:("lanes_row_" ^ order) ~lane_body:accumulate ~reference:accumulate_reference
          ~row_statistic ()
      in
      let writes_r = Test_utils.Node_lookup.has_name_suffix ~suffix:"_r"
      and writes_o = Test_utils.Node_lookup.has_name_suffix ~suffix:"_o" in
      let what = Printf.sprintf "row statistic %s the value pass" order in
      List.iter
        [ ("costly lanes", costly); ("cheap lanes", cheap) ]
        ~f:(fun (economics, limits) ->
          let segments = gpu_segments ~limits case.opt in
          p_exists
            (Printf.sprintf "%s, %s: the value pass is scheduled with lanes" what economics)
            (List.concat segments) ~f:lane_under_serial;
          p_none (Printf.sprintf "%s, %s: no kernel holds both" what economics) segments
            ~f:(fun seg ->
              List.exists seg ~f:(computes ~writes:writes_r)
              && List.exists seg ~f:(computes ~writes:writes_o));
          let row = List.filter (List.concat segments) ~f:(computes ~writes:writes_r) in
          p
            (Printf.sprintf "%s, %s: the GPU pipeline emits the row statistic" what economics)
            (not (List.is_empty row));
          p_all
            (Printf.sprintf "%s, %s: the row statistic runs under a Grid or Workgroup loop" what
               economics)
            row ~f:hardware);
      (* The control: the plain-plan probe alone -- [admitted]'s merge rule before gh-ocannl-1239 --
         merges the two, and the kernel declines the lanes. *)
      let plain_only =
        S.fission_scheduled ~promote_locals:true
          ~keep_mapping:(S.mapping_probe (fun o -> S.default_gpu ~lanes:false ~limits:costly o))
          ~preset:(fun o -> S.default_gpu ~limits:costly o)
          ~zero_sched:(S.zero_expansion ~limits:costly) ~static_indices:[] case.opt
        |> List.map ~f:(fun (_, _, _, (post : LL.optimized)) -> LL.flat_lines [ post.LL.llc ])
      in
      p_exists (Printf.sprintf "%s, judged on the plain plans alone: one kernel holds both" what)
        plain_only ~f:(fun seg ->
          List.exists seg ~f:(computes ~writes:writes_r)
          && List.exists seg ~f:(computes ~writes:writes_o));
      p_none
        (Printf.sprintf "%s, judged on the plain plans alone: the value pass loses its lanes" what)
        (List.concat plain_only) ~f:lane_under_serial;
      let got, executed = execute_pipeline case in
      check_values case got;
      let claim =
        Printf.sprintf "%s, executed on the run's device: the value pass keeps its lanes" what
      in
      if not (Ir.Backend_intf.binds_hardware_grid (Context.backend_facts_of_name backend_name)) then
        skipped ~backend:backend_name claim
      else p_exists claim (List.concat executed) ~f:lane_under_serial)
