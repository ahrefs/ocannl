(* Clamped-window lowering for padded max-family pooling (gh-ocannl-504): a padded ([=]-mode) window
   spec whose accumulation identity is non-finite (max / tropical) demands NO margins on its
   operand. Shape inference skips the margin registration ([Row_proj.solve_proj_equations]'s
   [clamp_padded]), and the assignments lowering clamps the window to the operand's valid range with
   range guards — a scalar [Where] falling back to the accumulation identity on gathered reads, a
   statement [If] on a scatter's write target — so an out-of-range window position contributes the
   identity, which is the same as not visiting it.

   Pinned here:

   - The operand and result of a padded max-pool stay unpadded; executed values match the
   -inf-margins semantics ("same" pooling), on an all-negative input that would expose 0-margin
   corruption.

   - The clamp guards are [Sched.partition_breakpoints] flip points (the guards mention the window
   symbol, exercising the interval-offset extension): partitioning the output loop at them gives
   guard-free interior segments with specialized boundary segments, matching the unpartitioned
   reference (executed parity).

   - Backward: the argmax scatter transposes the clamp — guarded writes ([If]) — and gradients are
   correct.

   - Inception-style sharing: one tensor feeding both a padded 0-neutral conv (which commits
   0-margins on the shared buffer) and a padded max-pool reading it clamped, never seeing the
   0-margins. Previously rejected ("Conflicting padding neutral elements") with a materialized-copy
   remedy.

   - The neutral-element gate: a padded add-family window spec ([+++], neutral 0) still demands
   margins. A padded product with a finite neutral of one reads the physical halo at both ends. *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
module LL = Ir.Low_level
module Sched = Ir.Schedule
module Idx = Ir.Indexing
module Asgns = Ir.Assignments
open Verdict.Claims

let pr fmt = Stdio.printf fmt

let named name (comp : Asgns.comp) : Asgns.comp =
  { comp with asgns = Asgns.Block_comment (name, comp.asgns) }

let padding_to_string (tn : Ir.Tnode.t) =
  if not (Lazy.is_val tn.Ir.Tnode.padding) then "UNFORCED"
  else
    match Ir.Tnode.get_padding tn with
    | None -> "None"
    | Some (arr, elem) ->
        Printf.sprintf "[%s] elem=%s"
          (String.concat ~sep:"; "
             (Array.to_list arr
             |> List.map ~f:(fun Ir.Ops.{ left; right } -> Printf.sprintf "%d/%d" left right)))
          (Float.to_string elem)

(* Structural census and loop location come from [Ll_test] (gh-ocannl-608), which decides the
   [Local_scope] descent once instead of once per hand-written walk. *)

(* Structural census: statement [If] guards, scalar [Where] guards, and [For_loop]s. *)
let census (llc : LL.t) : int * int * int = Ll_test.census llc

(* The pool's output loop: the first (preorder) statement-level [For_loop] of extent [n] whose
   subtree carries a clamp guard — distinguishing it from the result's initialization loop of the
   same extent, which is the disambiguation a match on extent alone gets wrong. *)
let find_pool_loop ~n (llc : LL.t) : Idx.symbol option =
  let guarded stmt =
    let ifs, wheres, _ = census stmt in
    ifs > 0 || wheres > 0
  in
  Option.map
    (Ll_test.find_loop ~in_scopes:false llc ~f:(fun site ->
         site.Ll_test.ls_extent = n && guarded site.Ll_test.ls_stmt))
    ~f:(fun site -> site.Ll_test.ls_index)

(* Parity to an absolute 1e-5, through {!Verdict.p_close}: it refuses an empty pair (gh-ocannl-746)
   and names the worst cell on a failure (gh-ocannl-1470). *)
let tol _ = 1e-5
let fa a = String.concat ~sep:" " (Array.to_list a |> List.map ~f:(fun v -> Printf.sprintf "%g" v))

let () =
  Tensor.unsafe_reinitialize ();

  (* === 1: Clamped padded max-pool, 1-D: N=8, stride 2, window 5 (left margin 2, right 3). Windows
     clip at both ends: y_o = max x[2o-2 .. 2o+2]. === *)
  let xv = Array.init 8 ~f:(fun i -> Float.of_int i -. 16.) in
  let make_pool () =
    let x = TDSL.ndarray xv ~label:[ "cw_x" ] ~output_dims:[ 8 ] () in
    let%op y = x @^+ "2*o=+w; w => o" [ "w" ] (stretch 0.0) in
    Shape.set_dim w 5;
    (x, y)
  in
  let observed = ref None in
  let run_pool name transform =
    Tensor.unsafe_reinitialize ();
    let x, y = make_pool () in
    let ctx = Context.auto () in
    let ctx, routine =
      Context.compile
        ~requests:[ (x.Tensor.value, Ir.Tnode.Materialize) ]
        ~lowered_transform:(fun o -> [ transform o ])
        ctx
        (named name (Train.forward y))
        Idx.Empty
    in
    let ctx = Context.run ctx routine in
    (x, y, Context.get_values ctx y.Tensor.value)
  in
  let x, y, want =
    run_pool "cw_ref" (fun opt ->
        observed := Some (census opt.LL.llc);
        opt)
  in
  pr "clamped pool = [%s]\n" (fa want);
  p_close "clamped values match the -inf-margins semantics" want [| -14.; -12.; -10.; -9. |] ~tol;
  p "operand stays unpadded"
    (match Ir.Tnode.get_padding x.Tensor.value with None -> true | Some _ -> false);
  p "result stays unpadded"
    (match Ir.Tnode.get_padding y.Tensor.value with None -> true | Some _ -> false);
  (match !observed with
  | Some (ifs, wheres, _) ->
      p "clamp is a single Where range guard, no statement If" (ifs = 0 && wheres = 1)
  | None -> p "reference lowering observed" false);

  (* === 2: Partition the output loop at the breakpoints derived from the clamp guard: guard-free
     interior segment, specialized boundary segments, executed parity. === *)
  let bps = ref [] in
  let eager_guards = ref 0 in
  let part_census = ref (-1, -1, -1) in
  let transform_part (opt : LL.optimized) =
    let axis = Option.value_exn ~here:[%here] (find_pool_loop ~n:4 opt.LL.llc) in
    eager_guards :=
      Ll_test.count_scalar opt.LL.llc ~f:(function
        | LL.Binop (Ir.Ops.Mul, _, _) as sc -> LL.is_pure_index_conjunction sc
        | _ -> false);
    bps := Sched.partition_breakpoints ~axis opt.LL.llc;
    let op, _segs = Sched.partition ~axis ~breakpoints:!bps in
    let opt = Sched.apply [ op ] opt in
    part_census := census opt.LL.llc;
    opt
  in
  let _, _, got_part = run_pool "cw_partitioned" transform_part in
  p "clamped pool partition consumes an eager index conjunction" (!eager_guards = 1);
  p "breakpoints delimit the left- and right-truncated boundary segments"
    (List.equal Int.equal !bps [ 1; 3 ]);
  (let ifs, wheres, _ = !part_census in
   p "interior segment is guard-free (one Where per boundary segment)" (ifs = 0 && wheres = 2));
  p_close "partitioned pool matches reference" got_part want ~tol;

  (* === 3: Backward — the argmax scatter transposes the clamp (guarded writes). Non-overlapping
     windows (stride 3 = window 3, left margin 1): y_0 = max(x_0, x_1) (left-clipped), y_1 =
     max(x_2, x_3, x_4); increasing values put the argmax at the window's last element. A 2/2 window
     would not do: its anchor tiles the operand, so nothing clips and no guard is emitted. === *)
  Tensor.unsafe_reinitialize ();
  let bx =
    Operation.init ~l:"cw_bx" ~prec:Ir.Ops.single ~b:[] ~o:[ 6 ]
      ~f:(fun idcs -> Float.of_int idcs.(0) -. 16.)
      ~grad_spec:Tensor.Require_grad ()
  in
  let%op by = bx @^+ "3*o=+w; w => o" [ "w" ] (stretch 0.0) in
  Shape.set_dim w 3;
  let%op loss = by ++ "o => 0" in
  let update = Train.grad_update loss in
  let bwd_census = ref (-1, -1, -1) in
  let ctx = Context.auto () in
  let grad = (Option.value_exn ~here:[%here] bx.Tensor.diff).grad in
  let ctx = Train.init_params ctx Train.IDX.empty loss in
  let ctx, routine =
    Context.compile
      ~requests:
        [
          (bx.Tensor.value, Ir.Tnode.Materialize);
          (by.Tensor.value, Ir.Tnode.Materialize);
          (grad, Ir.Tnode.Materialize);
          (grad, Ir.Tnode.Observe);
        ]
      ~lowered_transform:(fun opt ->
        bwd_census := census opt.LL.llc;
        [ opt ])
      ctx update Idx.Empty
  in
  let ctx = Context.run ctx routine in
  let bxg = Context.get_values ctx grad in
  pr "pool input gradient = [%s]\n" (fa bxg);
  p_close "gradient lands on each clipped window's argmax" bxg [| 0.; 1.; 0.; 0.; 1.; 0. |] ~tol;
  (let ifs, _, _ = !bwd_census in
   p "backward scatter writes are If-guarded" (ifs > 0));
  p "differentiable operand stays unpadded"
    (match Ir.Tnode.get_padding bx.Tensor.value with None -> true | Some _ -> false);

  (* === 4: Inception-style sharing — a padded 0-neutral conv commits margins on the shared operand;
     the padded max-pool reads the same buffer clamped and never sees the 0-margins (all-negative
     input: a 0-margin max would surface as 0s / wrong edge maxima). === *)
  Tensor.unsafe_reinitialize ();
  let%op sx = TDSL.range_of_shape ~output_dims:[ 8 ] () - 16. in
  (* Created (and compiled) first: [conv_out] embeds [sx]'s computation. *)
  let%op conv_out = sx +* "o=+k; k => o" [ "k" ] (1.0 + 0.0) in
  Shape.set_dim k 3;
  let%op pooled = sx @^+ "2*o=+w; w => o" [ "w" ] (stretch 0.0) in
  Shape.set_dim w 3;
  let ctx = Context.auto () in
  (* [conv_out] embeds [sx]'s computation and compiles first, committing the conv's margins on
     [sx]'s buffer; the pool then compiles against the committed (0-neutral, padded) layout. *)
  let ctx = Train.forward_once ~requests:[ (sx.Tensor.value, Ir.Tnode.Materialize) ] ctx conv_out in
  let ctx = Train.forward_once ctx pooled in
  p "shared operand carries the conv's committed margins"
    (String.equal (padding_to_string sx.Tensor.value) "[1/2] elem=0.");
  let pv = Context.get_values ctx pooled.Tensor.value in
  let cv = Context.get_values ctx conv_out.Tensor.value in
  pr "shared pooled = [%s]\n" (fa pv);
  pr "shared conv = [%s]\n" (fa cv);
  p_close "pool never reads the 0-margins" pv [| -15.; -13.; -11.; -9. |] ~tol;
  p_close "conv sums with 0-margins" cv [| -31.; -45.; -42.; -39.; -36.; -33.; -30.; -19. |] ~tol;

  (* === 5: The gate is the accumulation identity — a padded add-family window ([+++], neutral 0)
     still demands margins (the physical-halo mechanism). === *)
  Tensor.unsafe_reinitialize ();
  let%op ax = TDSL.range_of_shape ~output_dims:[ 8 ] () - 16. in
  let%op asum = ax +++ "2*o=+w; w => o" [ "w" ] (1.0 + 0.0) in
  Shape.set_dim w 3;
  let ctx = Context.auto () in
  let ctx = Train.init_params ctx Train.IDX.empty asum in
  let _ctx = Train.forward_once ~requests:[ (ax.Tensor.value, Ir.Tnode.Materialize) ] ctx asum in
  p "padded add-family window still commits margins"
    (String.equal (padding_to_string ax.Tensor.value) "[1/2] elem=0.");

  (* Products distinguish a finite one halo from a zero halo at both ends. *)
  Tensor.unsafe_reinitialize ();
  let%op px = TDSL.range_of_shape ~output_dims:[ 4 ] () + 2. in
  let%cd prod = { product } =:* id px ~logic:"o=+w => o" [ "w" ] in
  Shape.set_dim w 3;
  let ctx = Context.auto () in
  let ctx, routine =
    Context.compile
      ~requests:
        [
          (px.Tensor.value, Ir.Tnode.Materialize);
          (product.Tensor.value, Ir.Tnode.Materialize);
          (product.Tensor.value, Ir.Tnode.Observe);
        ]
      ~name:"cw_product" ctx prod Idx.Empty
  in
  let ctx = Context.run ctx routine in
  p "padded product commits margins with neutral one"
    (String.equal (padding_to_string px.Tensor.value) "[1/2] elem=1.");
  p_close "padded product uses one at the window edges"
    (Context.get_values ctx product.Tensor.value) [| 6.; 24.; 60.; 20. |] ~tol:(fun _ -> 0.);

  Stdio.printf "\nDone.\n%!"
