(* gh-ocannl-491 task 1: [Ir.Cost_model] — footprint/FLOPs extraction and the roofline bound over
   hand-built programs where every number is checkable by hand (single precision, 4 bytes/cell):

   - elementwise map: bytes = the three operand footprints, one op per cell; - matmul: FLOPs =
   2*M*N*K, bytes = (MK + KN + 2*MN) * 4 (the rmw accumulator charged once per direction); -
   strided/gapped access: the image cardinality counts the touched cells, not the node size; - rmw
   reduction: the accumulator's read/write/rmw split; - guarded write: guards-taken op count
   ([flops_approx]) and a never-definite write; - dynamic gathers: the known-image-times-rows bound,
   capped by the loop box (gh-ocannl-1174), each count checked against the worst case over all
   runtime rows; - overlapping writes: the union bound capped by the node's size; - multi-read
   exactness (gh-ocannl-578): pairwise provably-disjoint exact reads sum exactly, overlapping ones
   stay a flagged union bound, and conditionally-evaluated reads (Where arms) stay a flagged bound
   even when disjoint — with the op count flagged too when the arms' costs differ, unless an arm's
   cost lives entirely in a hoisted scope body, which executes unconditionally (gh-ocannl-637); -
   vectorized runs (gh-ocannl-578): bases spaced by at least the run length (or on distinct
   in-bounds rows) count exactly, and so do close-spaced, windowed or row-spilling bases where the
   run's value range meets the run-aware lower bound (gh-ocannl-1676; a dynamic gather's windowed
   known column is capped by its value range the same way), while two stores on distinct rows are
   provably disjoint, so they sum exactly, while two binding one loop symbol with different bounds
   stay a bound in either order; - a [Concat] coordinate: the whole node (segment extents add); a
   map of another rank: the box-over-fiber bound, flagged.

   The tail asserts the roofline bound is monotone in the envelope constants. *)

open Base
module LL = Ir.Low_level
module Idx = Ir.Indexing
module Tn = Ir.Tnode
module Ops = Ir.Ops
module CM = Ir.Cost_model
open Verdict.Claims

let fresh_tn =
  let make = Ll_test.node_factory ~first_id:970_000_000 ~dims:[||] () in
  fun label dims -> make ~dims label

let sp = Ops.single
let get = Ll_test.get
let it = Ll_test.iter

let show_summary name (s : CM.summary) =
  Stdio.printf "== %s ==\n" name;
  List.iter s.CM.per_node ~f:(fun (tn, fp) ->
      Stdio.printf "  %-3s rd=%-4d wr=%-4d rmw=%-4d %s\n"
        (Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name tn))
        fp.CM.fp_read_bytes fp.CM.fp_write_bytes fp.CM.fp_rmw_bytes
        (if fp.CM.fp_approx then "approx" else "exact"));
  Stdio.printf "  flops=%d%s read=%d write=%d intensity=%.3f%s\n" s.CM.flops
    (if s.CM.flops_approx then "~" else "")
    s.CM.read_bytes s.CM.write_bytes
    (Cost_model_fixtures.arithmetic_intensity s)
    (if s.CM.opaque then " OPAQUE" else "")

(* The most distinct cells a gather can read over all runtime data. The cost model may assume
   nothing of a data-dependent row, so each loop-box point picks any of the [rows] independently
   ([instances] maps a row to the point's flat cell), and the worst case over those choices is
   searched exhaustively. *)
let worst_case_cells ~instances ~rows =
  let best = ref 0 in
  let rec go seen remaining = function
    | [] -> best := max !best (Set.length seen)
    | cell :: rest ->
        if Set.length seen + remaining > !best then
          (* Rows reaching an unseen cell first: the greedy path comes first, and the bound prunes
             most of the rest once it has been met. *)
          let fresh, stale =
            List.partition_tf (List.init rows ~f:Fn.id) ~f:(fun row ->
                not (Set.mem seen (cell row)))
          in
          List.iter (fresh @ stale) ~f:(fun row ->
              go (Set.add seen (cell row)) (remaining - 1) rest)
  in
  go (Set.empty (module Int)) (List.length instances) instances;
  !best

(* The table's read count must bound the worst case: an upper bound that holds for every row the
   data could name. *)
let gather_bound_sound ~name (s : CM.summary) table ~instances ~rows =
  let fp = List.Assoc.find_exn s.CM.per_node table ~equal:Tn.equal in
  let counted = fp.CM.fp_read_bytes / 4 and worst = worst_case_cells ~instances ~rows in
  Stdio.printf "  table: %d cells counted, worst case over the data %d\n" counted worst;
  claimf "%s: the table count bounds every runtime choice of rows" name
    (fp.CM.fp_approx && counted >= worst)

let () =
  let i = Idx.get_symbol () and j = Idx.get_symbol () and k = Idx.get_symbol () in
  (* Elementwise map, 4x5: for i: for j: C[i][j] = A[i][j] + B[j]. A rd 20 cells = 80 B, B rd 5
     cells = 20 B, C wr 20 cells = 80 B; 1 add x 20 iters. *)
  let a = fresh_tn "A" [| 4; 5 |] in
  let b = fresh_tn "B" [| 5 |] in
  let c = fresh_tn "C" [| 4; 5 |] in
  let pointwise =
    Ll_test.loop_n i 4
      (Ll_test.loop_n j 5
         (Ll_test.set c
            [| it i; it j |]
            (LL.Binop (Ops.Add, (get a [| it i; it j |], sp), (get b [| it j |], sp)))))
  in
  show_summary "elementwise map 4x5" (CM.analyze pointwise);

  (* Matmul M=4, N=3, K=5: for i: for j: for k: D[i][j] = D[i][j] + A[i][k] * B2[k][j]. FLOPs =
     2*M*N*K = 120; A rd MK=20 cells, B2 rd KN=15, D rd MN=12 + wr 12 (rmw). *)
  let a_mk = fresh_tn "Am" [| 4; 5 |] in
  let b_kn = fresh_tn "Bm" [| 5; 3 |] in
  let d_mn = fresh_tn "Dm" [| 4; 3 |] in
  let matmul =
    Ll_test.loop_n i 4
      (Ll_test.loop_n j 3
         (Ll_test.loop_n k 5
            (Ll_test.set d_mn
               [| it i; it j |]
               (LL.Binop
                  ( Ops.Add,
                    (get d_mn [| it i; it j |], sp),
                    ( LL.Binop
                        (Ops.Mul, (get a_mk [| it i; it k |], sp), (get b_kn [| it k; it j |], sp)),
                      sp ) )))))
  in
  let mm = CM.analyze matmul in
  show_summary "matmul 4x3x5" mm;

  (* The same matmul in FMA form: D[i][j] = FMA(A[i][k], B2[k][j], D[i][j]) — an FMA counts as two
     operations, so the score is identical to the mul+add form. *)
  let matmul_fma =
    Ll_test.loop_n i 4
      (Ll_test.loop_n j 3
         (Ll_test.loop_n k 5
            (Ll_test.set d_mn
               [| it i; it j |]
               (LL.Ternop
                  ( Ops.FMA,
                    (get a_mk [| it i; it k |], sp),
                    (get b_kn [| it k; it j |], sp),
                    (get d_mn [| it i; it j |], sp) )))))
  in
  show_summary "matmul 4x3x5, FMA form" (CM.analyze matmul_fma);

  (* Strided/gapped, size-8 nodes: for i: R[2*i] = A8[2*i] * 2 — touches 4 of 8 cells each. *)
  let a8 = fresh_tn "A8" [| 8 |] in
  let r8 = fresh_tn "R8" [| 8 |] in
  let stride2 s = Idx.affine ~symbols:[ (2, s) ] ~offset:0 in
  let strided =
    Ll_test.loop_n i 4
      (Ll_test.set r8
         [| stride2 i |]
         (LL.Binop (Ops.Mul, (get a8 [| stride2 i |], sp), (LL.Constant 2., sp))))
  in
  show_summary "strided copy-scale over half the cells" (CM.analyze strided);

  (* Rmw reduction: for i: for k: S[i] = S[i] + A[i][k] — S rd 16 B, wr 16 B all rmw. *)
  let s = fresh_tn "S" [| 4 |] in
  let reduction =
    Ll_test.loop_n i 4
      (Ll_test.loop_n k 5
         (Ll_test.set s
            [| it i |]
            (LL.Binop (Ops.Add, (get s [| it i |], sp), (get a [| it i; it k |], sp)))))
  in
  show_summary "rmw reduction 4x5" (CM.analyze reduction);

  (* Guarded write: if G[0] then D1[0] = G[0] * 3 — guards-taken op count, approximate write. *)
  let g = fresh_tn "G" [| 1 |] in
  let d1 = fresh_tn "D1" [| 1 |] in
  let guarded =
    Ll_test.if_ (get g [| Idx.Fixed_idx 0 |])
      (Ll_test.set d1 [| Idx.Fixed_idx 0 |]
         (LL.Binop (Ops.Mul, (get g [| Idx.Fixed_idx 0 |], sp), (LL.Constant 3., sp))))
  in
  show_summary "guarded write" (CM.analyze guarded);

  (* Dynamic gathers (gh-ocannl-1174): one cell per loop-box point, at a row the data picks — at
     most the known coordinates' image times the dynamic axis's extent, and at most the box. For i:
     E[i] = A[I[i]][0] reads column 0 of A, so at most 4 rows x 1 column (16 B, not A's 80). *)
  let e = fresh_tn "E" [| 4 |] in
  let ids = fresh_tn "I" [| 4 |] in
  let gather =
    Ll_test.loop_n i 4
      (Ll_test.set e
         [| it i |]
         (Ll_test.gather ~tn:a
            ~idcs:[| Idx.Fixed_idx 0; Idx.Fixed_idx 0 |]
            ~dyn_axis:0
            ~dyn_value:(get ids [| it i |], sp)))
  in
  let s_gather = CM.analyze gather in
  show_summary "dynamic gather (known column, any row)" s_gather;
  gather_bound_sound ~name:"dynamic gather (known column, any row)" s_gather a
    ~instances:(List.init 4 ~f:(fun _ row -> row * 5))
    ~rows:4;
  (* Box-limited: for b < 2: for c < 3: O[b][c] = T[I[b]][c] — 2 rows x 3 columns at most (24 B),
     where the known image times the extent (3 x 5) is T's whole 60 B. *)
  let t = fresh_tn "T" [| 5; 3 |] in
  let o = fresh_tn "O" [| 2; 3 |] in
  let ids2 = fresh_tn "I2" [| 2 |] in
  let box_limited =
    Ll_test.loop_n i 2
      (Ll_test.loop_n j 3
         (Ll_test.set o
            [| it i; it j |]
            (Ll_test.gather ~tn:t
               ~idcs:[| Idx.Fixed_idx 0; it j |]
               ~dyn_axis:0
               ~dyn_value:(get ids2 [| it i |], sp))))
  in
  let s_box = CM.analyze box_limited in
  show_summary "dynamic gather (box-limited)" s_box;
  gather_bound_sound ~name:"dynamic gather (box-limited)" s_box t
    ~instances:
      (List.concat_map (List.init 2 ~f:Fn.id) ~f:(fun _ ->
           List.init 3 ~f:(fun c row -> (row * 3) + c)))
    ~rows:5;
  (* Image-limited: for r < 4: for c < 2: P[r][c] = U[I[r]][c] over a 3x4 table — the box (8) is
     larger than the 3 rows x 2 gathered columns (24 B) the known image allows. *)
  let u = fresh_tn "U" [| 3; 4 |] in
  let pr = fresh_tn "P" [| 4; 2 |] in
  let ids3 = fresh_tn "I3" [| 4 |] in
  let image_limited =
    Ll_test.loop_n i 4
      (Ll_test.loop_n j 2
         (Ll_test.set pr
            [| it i; it j |]
            (Ll_test.gather ~tn:u
               ~idcs:[| Idx.Fixed_idx 0; it j |]
               ~dyn_axis:0
               ~dyn_value:(get ids3 [| it i |], sp))))
  in
  let s_image = CM.analyze image_limited in
  show_summary "dynamic gather (image-limited)" s_image;
  gather_bound_sound ~name:"dynamic gather (image-limited)" s_image u
    ~instances:
      (List.concat_map (List.init 4 ~f:Fn.id) ~f:(fun _ ->
           List.init 2 ~f:(fun c row -> (row * 4) + c)))
    ~rows:3;
  (* Flattened: for i < 8: F[i] = V[Sub_axis; I[i]] over a 2x4 table — a component after a
     [Sub_axis] run indexes the whole run, so the data picks any of 8 cells, not of the dynamic
     axis's own 4 (32 B; counting by the axis alone under-counted at 16 B). *)
  let v = fresh_tn "V" [| 2; 4 |] in
  let f8 = fresh_tn "F" [| 8 |] in
  let ids4 = fresh_tn "I4" [| 8 |] in
  let flattened =
    Ll_test.loop_n i 8
      (Ll_test.set f8
         [| it i |]
         (Ll_test.gather ~tn:v
            ~idcs:[| Idx.Sub_axis; Idx.Fixed_idx 0 |]
            ~dyn_axis:1
            ~dyn_value:(get ids4 [| it i |], sp)))
  in
  let s_flat = CM.analyze flattened in
  show_summary "dynamic gather (flattened over a Sub_axis run)" s_flat;
  gather_bound_sound ~name:"dynamic gather (flattened over a Sub_axis run)" s_flat v
    ~instances:(List.init 8 ~f:(fun _ row -> row))
    ~rows:8;
  (* Range-limited (gh-ocannl-1676): for i < 4: for j < 4: G[i][j] = W[I[i][j]][i + j] over a 2x9
     table. The known column [i + j] is non-injective: the box (16 points) bounds its image by 16,
     and with 2 rows per column the box caps the count at 16 cells; the column's value range is the
     7 values 0..6, so the count is 7 x 2 = 14 (56 B). The worst case over the data is 12: the two
     corner columns are reached once each. *)
  let w = fresh_tn "W" [| 2; 9 |] in
  let g = fresh_tn "G" [| 4; 4 |] in
  let ids5 = fresh_tn "I5" [| 4; 4 |] in
  let range_limited =
    Ll_test.loop_n i 4
      (Ll_test.loop_n j 4
         (Ll_test.set g
            [| it i; it j |]
            (Ll_test.gather ~tn:w
               ~idcs:[| Idx.Fixed_idx 0; Idx.affine ~symbols:[ (1, i); (1, j) ] ~offset:0 |]
               ~dyn_axis:0
               ~dyn_value:(get ids5 [| it i; it j |], sp))))
  in
  let s_range = CM.analyze range_limited in
  show_summary "dynamic gather (range-limited windowed column)" s_range;
  gather_bound_sound ~name:"dynamic gather (range-limited windowed column)" s_range w
    ~instances:
      (List.concat_map (List.init 4 ~f:Fn.id) ~f:(fun a ->
           List.init 4 ~f:(fun b row -> (row * 9) + a + b)))
    ~rows:2;
  let w_fp = List.Assoc.find_exn s_range.CM.per_node w ~equal:Tn.equal in
  claim "the windowed gather is charged its column range times its rows (14 cells)"
    (w_fp.CM.fp_read_bytes = 14 * 4);

  (* Overlapping writes: Zero_out S2 then a covering pointwise write — the per-direction sum (16 +
     16 B) is a union bound, capped by the node's 16 bytes and flagged approximate. *)
  let s2 = fresh_tn "S2" [| 4 |] in
  let overlap =
    LL.unflat_lines
      [ LL.Zero_out s2; Ll_test.loop_n i 4 (Ll_test.set s2 [| it i |] (LL.Constant 0.5)) ]
  in
  show_summary "zero-out then overwrite (union bound capped)" (CM.analyze overlap);

  (* Disjoint multi-read exactness (gh-ocannl-578): C2[i] = A16[i] + A16[i+8] reads two disjoint
     4-cell slices — the union is their sum, 8 cells = 32 rd bytes, exact. *)
  let a16 = fresh_tn "A16" [| 16 |] in
  let c2 = fresh_tn "C2" [| 4 |] in
  let shift8 s = Idx.affine ~symbols:[ (1, s) ] ~offset:8 in
  let disjoint_slices =
    Ll_test.loop_n i 4
      (Ll_test.set c2
         [| it i |]
         (LL.Binop (Ops.Add, (get a16 [| it i |], sp), (get a16 [| shift8 i |], sp))))
  in
  show_summary "disjoint slice reads (exact union)" (CM.analyze disjoint_slices);

  (* Overlapping shifted reads: C2[i] = A16[i] + A16[i+1] — images {0..3} and {1..4} can share a
     cell, so the sum stays a flagged union bound. *)
  let shift1 s = Idx.affine ~symbols:[ (1, s) ] ~offset:1 in
  let overlapping_slices =
    Ll_test.loop_n i 4
      (Ll_test.set c2
         [| it i |]
         (LL.Binop (Ops.Add, (get a16 [| it i |], sp), (get a16 [| shift1 i |], sp))))
  in
  show_summary "overlapping slice reads (union bound)" (CM.analyze overlapping_slices);

  (* Parity-disjoint reads: C2[i] = A16[2i] * A16[2i+1] — evens and odds never collide (the gcd
     argument), 8 cells = 32 rd bytes, exact. *)
  let even s = Idx.affine ~symbols:[ (2, s) ] ~offset:0 in
  let odd s = Idx.affine ~symbols:[ (2, s) ] ~offset:1 in
  let parity =
    Ll_test.loop_n i 4
      (Ll_test.set c2
         [| it i |]
         (LL.Binop (Ops.Mul, (get a16 [| even i |], sp), (get a16 [| odd i |], sp))))
  in
  show_summary "parity-disjoint reads (exact union)" (CM.analyze parity);

  (* Conditionally-evaluated reads stay approximate even when disjoint (gh-ocannl-578 round 1):
     C2[i] = where(K4[i], A16[i] * 2, A16[i+8]) — only one arm executes per iteration, so A16's
     8-cell union is an upper bound, and charging both arms (unequal costs: 1 vs 0) makes the op
     count an upper bound too. *)
  let k4 = fresh_tn "K4" [| 4 |] in
  let where_arms =
    Ll_test.loop_n i 4
      (Ll_test.set c2
         [| it i |]
         (LL.Ternop
            ( Ops.Where,
              (get k4 [| it i |], sp),
              (LL.Binop (Ops.Mul, (get a16 [| it i |], sp), (LL.Constant 2., sp)), sp),
              (get a16 [| shift8 i |], sp) )))
  in
  show_summary "where-arm reads (conditional, stays a bound)" (CM.analyze where_arms);

  (* Equal-cost arms are charged in full but execute singly, so the op count is still a flagged
     bound (gh-ocannl-578 round 2): C2[i] = where(K4[i], A16[i] * 2, A16[i+8] * 3) charges both
     multiplications while one runs. *)
  let where_equal_arms =
    Ll_test.loop_n i 4
      (Ll_test.set c2
         [| it i |]
         (LL.Ternop
            ( Ops.Where,
              (get k4 [| it i |], sp),
              (LL.Binop (Ops.Mul, (get a16 [| it i |], sp), (LL.Constant 2., sp)), sp),
              (LL.Binop (Ops.Mul, (get a16 [| shift8 i |], sp), (LL.Constant 3., sp)), sp) )))
  in
  show_summary "where equal-cost arms (op count stays a bound)" (CM.analyze where_equal_arms);

  (* gh-ocannl-637: an arm whose whole cost is a hoisted [Local_scope] body executes unconditionally
     — every renderer emits the scope's definition before the statement — so charging it is exact:
     C2[i] = where(K4[i], { lv := A16[i] * 2 }, 0) counts 2 ops per cell with no flag, and A16's
     read inside the body is certain. *)
  let lv = fresh_tn "lv" [||] in
  Ll_test.virtualize lv;
  let hoisted body =
    LL.Local_scope
      {
        id = LL.get_scope lv;
        body;
        orig_indices = Idx.Index_vec.singleton (it i);
        mint = LL.Inlined_computation;
      }
  in
  let scoped_mul idx k =
    hoisted
      (LL.Set_local
         (LL.get_scope lv, LL.Binop (Ops.Mul, (get a16 [| idx |], sp), (LL.Constant k, sp))))
  in
  let where_hoisted =
    Ll_test.loop_n i 4
      (Ll_test.set c2
         [| it i |]
         (LL.Ternop
            (Ops.Where, (get k4 [| it i |], sp), (scoped_mul (it i) 2., sp), (LL.Constant 0., sp))))
  in
  show_summary "where arm cost hoisted into a scope body (exact)" (CM.analyze where_hoisted);
  (* The same arm with one inline op on top of the hoisted body: only that op is conditional, and it
     is what flags the count — the scope's read stays certain. *)
  let where_hoisted_inline =
    Ll_test.loop_n i 4
      (Ll_test.set c2
         [| it i |]
         (LL.Ternop
            ( Ops.Where,
              (get k4 [| it i |], sp),
              (LL.Binop (Ops.Add, (scoped_mul (it i) 2., sp), (LL.Constant 1., sp)), sp),
              (LL.Constant 0., sp) )))
  in
  show_summary "where arm: hoisted body plus one inline op (bound)"
    (CM.analyze where_hoisted_inline);
  (* A gate's right operand hoisted likewise: C2[i] = relu_gate(K4[i], { lv := A16[i+8] * 3 }). *)
  let gate_hoisted =
    Ll_test.loop_n i 4
      (Ll_test.set c2
         [| it i |]
         (LL.Binop (Ops.Relu_gate, (get k4 [| it i |], sp), (scoped_mul (shift8 i) 3., sp))))
  in
  show_summary "gated operand cost hoisted into a scope body (exact)" (CM.analyze gate_hoisted);

  (* gh-ocannl-1695: the upper walk charges BOTH arms of a value select -- the shape cc, CUDA and
     HIP render as a blend that evaluates both ([Low_level.speculable_select] admits each of these)
     -- and stays a flagged bound, since a backend that short-circuits it (Metal) runs one: the walk
     reads no backend. C2[i] = where(K4[i] + 1, A16[i] * 2 + 1, (A16[i+8] * 3 + 1) * 2): condition 1
     op, arms 2 and 3, the select 1 -- 7 per cell, 28 over the loop; both arms' reads charged (A16's
     8 cells). Nested: where(K4[i], where(K4[i], A16[i] * 2, 0), A16[i+8] * 3) -- 1 + 1 inside, 1 in
     the other arm, 1 outside: 16. Hoisted: where(K4[i], {lv := A16[i] * 2}, A16[i+8] * 3) -- the
     scope's 1, the inline arm's 1, the select's 1: 12. *)
  let at_i tn = (get tn [| it i |], sp) and at_8 tn = (get tn [| shift8 i |], sp) in
  let cst v = (LL.Constant v, sp) in
  let op o a b = (LL.Binop (o, a, b), sp) in
  let select_leg cond a b = LL.Ternop (Ops.Where, cond, a, b) in
  let unequal =
    select_leg
      (op Ops.Add (at_i k4) (cst 1.))
      (op Ops.Add (op Ops.Mul (at_i a16) (cst 2.)) (cst 1.))
      (op Ops.Mul (op Ops.Add (op Ops.Mul (at_8 a16) (cst 3.)) (cst 1.)) (cst 2.))
  in
  let nested =
    select_leg (at_i k4)
      (select_leg (at_i k4) (op Ops.Mul (at_i a16) (cst 2.)) (cst 0.), sp)
      (op Ops.Mul (at_8 a16) (cst 3.))
  in
  let hoisted_arm =
    select_leg (at_i k4) (scoped_mul (it i) 2., sp) (op Ops.Mul (at_8 a16) (cst 3.))
  in
  List.iter
    [
      ("unequal arms", unequal, 28);
      ("nested selects", nested, 16);
      ("a hoisted arm", hoisted_arm, 12);
    ]
    ~f:(fun (name, sel, flops) ->
      let code = Ll_test.loop_n i 4 (Ll_test.set c2 [| it i |] sel) in
      let s = CM.analyze code in
      show_summary ("value select, " ^ name ^ " (both arms charged)") s;
      let cond, arms =
        match sel with
        | LL.Ternop (Ops.Where, (cond, _), a, b) -> (cond, [ a; b ])
        | _ -> assert false
      in
      claimf "value select, %s: a select the blending backends evaluate both arms of" name
        (LL.speculable_select ~cond ~arms);
      claimf "value select, %s: the upper walk charges the condition, both arms and the select (%d)"
        name flops (s.CM.flops = flops);
      claimf "value select, %s: launch contexts charge what the walk does" name
        (List.sum (module Int) (CM.launch_contexts code) ~f:(fun lc -> lc.CM.lc_ops) = s.CM.flops);
      claimf "value select, %s: the charge stays a flagged bound (the walk reads no backend)" name
        s.CM.flops_approx;
      let a16_fp = List.Assoc.find_exn s.CM.per_node a16 ~equal:Tn.equal in
      claimf "value select, %s: both arms' reads are charged (8 cells of A16)" name
        (a16_fp.CM.fp_read_bytes = 8 * 4));

  (* Vectorized runs (gh-ocannl-578), strip-mined: setv4 V16[4*i] — bases 4 apart tile the node, 16
     cells written exactly. The random-bits source is read once per run. *)
  let v16 = fresh_tn "V16" [| 16 |] in
  let src = fresh_tn "U" [| 4 |] in
  let base4 s = Idx.affine ~symbols:[ (4, s) ] ~offset:0 in
  (* for i < n: setv4 tn[idcs] from the random bits U[i]. *)
  let vec_store ?(n = 4) tn idcs =
    Ll_test.loop_n i n
      (Ll_test.set_from_vec ~length:4 ~vec_unop:Ops.Uint4x32_to_prec_uniform tn idcs
         (get src [| it i |], sp))
  in
  let vec_of = vec_store v16 in
  show_summary "vectorized writes, disjoint runs (exact)" (CM.analyze (vec_of [| base4 i |]));

  (* Close-spaced vec bases: setv4 V16[i] — runs from bases 1 apart overlap into one interval: the
     base image times the run length claims 16 cells, the run's value range [i + t] caps it at the 7
     distinct cells, and the run-aware lower bound meets the cap, so the count is exact
     (gh-ocannl-1676; it was a flagged 16-cell bound). *)
  let s_overlap = CM.analyze (vec_of [| it i |]) in
  show_summary "vectorized writes, overlapping runs (exact)" s_overlap;
  let v16_fp = List.Assoc.find_exn s_overlap.CM.per_node v16 ~equal:Tn.equal in
  claim "overlapping vector runs count their union exactly (7 cells)"
    ((not v16_fp.CM.fp_approx) && v16_fp.CM.fp_write_bytes = 7 * 4);

  (* Row-spilling vec runs: setv4 W46[i][4] on a 4x6 node — each run crosses into the next row, so
     the run is a unit term of the merged flat index [6*i + 4 + t]: the bases are 6 apart, the runs
     4 long, and the flat lower bound meets the 16 cells (gh-ocannl-1676: exactness no longer needs
     the runs to stay inside their rows). *)
  let w46 = fresh_tn "W46" [| 4; 6 |] in
  let vec_spill = vec_store w46 [| it i; Idx.Fixed_idx 4 |] in
  show_summary "vectorized writes, row-spilling disjoint runs (exact)" (CM.analyze vec_spill);
  (* Row-spilling runs that DO meet the next row's base: setv4 W53[i][0] on a 5x3 node, runs of 4
     from bases 3 apart — the flat cells [3*i + t] are the one interval 0..12. *)
  let w53 = fresh_tn "W53" [| 5; 3 |] in
  let s_meet = CM.analyze (vec_store w53 [| it i; Idx.Fixed_idx 0 |]) in
  show_summary "vectorized writes, row-spilling overlapping runs (exact)" s_meet;
  let w53_fp = List.Assoc.find_exn s_meet.CM.per_node w53 ~equal:Tn.equal in
  claim "row-spilling overlapping runs count their flat union exactly (13 cells)"
    ((not w53_fp.CM.fp_approx) && w53_fp.CM.fp_write_bytes = 13 * 4);
  (* A window of runs (gh-ocannl-1676): for i < 4: for j < 4: setv4 Y16[i + j] — the bases [i + j]
     take 7 values, the runs extend them to the 10 cells 0..9, where the base image times the run
     length claims the whole 16-cell node. *)
  let y16 = fresh_tn "Y16" [| 16 |] in
  let vec_window =
    Ll_test.loop_n i 4
      (Ll_test.loop_n j 4
         (Ll_test.set_from_vec ~length:4 ~vec_unop:Ops.Uint4x32_to_prec_uniform y16
            [| Idx.affine ~symbols:[ (1, i); (1, j) ] ~offset:0 |]
            (get src [| it i |], sp)))
  in
  let s_window = CM.analyze vec_window in
  show_summary "vectorized writes, windowed bases (exact)" s_window;
  let y16_fp = List.Assoc.find_exn s_window.CM.per_node y16 ~equal:Tn.equal in
  claim "a window of vector runs counts its 10 cells exactly"
    ((not y16_fp.CM.fp_approx) && y16_fp.CM.fp_write_bytes = 10 * 4);

  (* Constant minor base on distinct rows: setv4 W44[i][0] on a 4x4 node — one in-bounds run per
     row, disjoint by rows, 16 cells exact. *)
  let w44 = fresh_tn "W44" [| 4; 4 |] in
  let vec_rows = vec_store w44 [| it i; Idx.Fixed_idx 0 |] in
  show_summary "vectorized writes, one run per row (exact)" (CM.analyze vec_rows);

  (* Two vectorized stores on distinct rows: setv4 W28[0][4*i] then setv4 W28[1][4*i] on a 2x8 node.
     Each touches 8 cells exactly, and the pair query views each store as a run that its own loop
     bounds keep inside its row, so the stores are provably disjoint and the direction sums exactly
     to all 16 cells (a vectorized pair used to count as overlapping: a flagged bound). *)
  let w28 = fresh_tn "W28" [| 2; 8 |] in
  let vec_row r = vec_store ~n:2 w28 [| Idx.Fixed_idx r; base4 i |] in
  let s_vec_pair = CM.analyze (LL.unflat_lines [ vec_row 0; vec_row 1 ]) in
  show_summary "vectorized writes on distinct rows, two stores (exact)" s_vec_pair;
  let w28_fp = List.Assoc.find_exn s_vec_pair.CM.per_node w28 ~equal:Tn.equal in
  claim "two vectorized stores on distinct rows sum exactly to the whole node"
    ((not w28_fp.CM.fp_approx) && w28_fp.CM.fp_write_bytes = 16 * 4);

  (* Two vectorized stores binding the same loop symbol with different bounds: setv4 N34[1][0] for i
     < 1, and setv4 N34[i][0] for i < 2, on a 3x4 node. Together they write rows 0-1 (8 cells, 32 B)
     and read U[0..1] (8 B), so the union is no exact sum, and no floor may exceed 40 B. In both
     statement orders: the pair query must not read one store's bounds for the other's symbol. *)
  let n34 = fresh_tn "N34" [| 3; 4 |] in
  let one_row = vec_store ~n:1 n34 [| Idx.Fixed_idx 1; Idx.Fixed_idx 0 |]
  and two_rows = vec_store ~n:2 n34 [| it i; Idx.Fixed_idx 0 |] in
  List.iter
    [ ("one row first", [ one_row; two_rows ]); ("two rows first", [ two_rows; one_row ]) ]
    ~f:(fun (order, stmts) ->
      let code = LL.unflat_lines stmts in
      let s = CM.analyze code and floor = CM.completion_floor code in
      let name = "vectorized stores with unequal bounds, " ^ order in
      show_summary (name ^ " (bound)") s;
      Stdio.printf "  floor bytes=%d\n" floor.CM.fr_bytes;
      let fp = List.Assoc.find_exn s.CM.per_node n34 ~equal:Tn.equal in
      claimf "%s: the overlapping stores stay a flagged bound covering the union" name
        (fp.CM.fp_approx && fp.CM.fp_write_bytes >= 8 * 4);
      claimf "%s: the floor stays within the 40 B the stores and their source touch" name
        (floor.CM.fr_bytes <= (8 + 2) * 4));

  (* A [Concat] coordinate is a choice of segment, each adding its cumulative offset: the segments'
     extents ADD along the axis, so no product of loop widths bounds the cells named, and the count
     falls back to the whole node. For a < wa: for b < wb: for k < 4: X16[a^b] names wa + wb cells,
     derived here from the segment widths alone; the unit-width segments are the cases where the box
     over the unmentioned width (wa * wb) falls short of that sum. *)
  let x16 = fresh_tn "X16" [| 16 |] in
  List.iter
    [ (2, 3); (1, 3); (1, 1) ]
    ~f:(fun (wa, wb) ->
      let concat =
        Ll_test.loop_n i wa
          (Ll_test.loop_n j wb
             (Ll_test.loop_n k 4 (Ll_test.set x16 [| Idx.Concat [ i; j ] |] (LL.Constant 1.))))
      in
      let name = Printf.sprintf "concatenated coordinate, segments %d and %d" wa wb in
      let s = CM.analyze concat in
      show_summary (name ^ " (whole node)") s;
      let fp = List.Assoc.find_exn s.CM.per_node x16 ~equal:Tn.equal in
      claimf "%s: the count covers every cell the segments can name, flagged" name
        (fp.CM.fp_approx && fp.CM.fp_write_bytes >= (wa + wb) * 4));

  (* A map of another rank than its node: R45[i] over a 4x5 node under for i < 4: for k < 3. The
     renderer's Horner sum over the map's own component names cell i, one per loop-box point and
     independent of k, so the count is the box over k's width — 4 cells (16 B), flagged — rather
     than the node's 80 B. *)
  let r45 = fresh_tn "R45" [| 4; 5 |] in
  let short_map =
    Ll_test.loop_n i 4 (Ll_test.loop_n k 3 (Ll_test.set r45 [| it i |] (LL.Constant 1.)))
  in
  let s_short = CM.analyze short_map in
  show_summary "map of another rank (box over fiber bound)" s_short;
  let r45_fp = List.Assoc.find_exn s_short.CM.per_node r45 ~equal:Tn.equal in
  claim "a map of another rank counts the 4 cells its component names, flagged"
    (r45_fp.CM.fp_approx && r45_fp.CM.fp_write_bytes >= 4 * 4);
  claim "a map of another rank's count is tighter than the whole node"
    (r45_fp.CM.fp_write_bytes < Tn.num_elems r45 * 4);

  (* Roofline: monotone in the envelope constants, bandwidth- vs. compute-bound flips. *)
  Stdio.printf "\n== roofline over the matmul (flops=%d, bytes=%d) ==\n" mm.CM.flops
    (CM.total_bytes mm);
  let bound ?peak_flops ?peak_memory_bandwidth () =
    CM.roofline_seconds ?peak_flops ?peak_memory_bandwidth ~flops:mm.CM.flops
      ~bytes:(CM.total_bytes mm) ()
  in
  let show_bound name t =
    Stdio.printf "  %-28s %s\n" name
      (match t with None -> "no bound" | Some t -> Printf.sprintf "%.1f ns" (t *. 1e9))
  in
  show_bound "no envelope" (bound ());
  show_bound "1 GFLOP/s only" (bound ~peak_flops:1e9 ());
  show_bound "1 GB/s only" (bound ~peak_memory_bandwidth:1e9 ());
  show_bound "1 GFLOP/s, 1 GB/s" (bound ~peak_flops:1e9 ~peak_memory_bandwidth:1e9 ());
  show_bound "2 GFLOP/s, 1 GB/s" (bound ~peak_flops:2e9 ~peak_memory_bandwidth:1e9 ());
  show_bound "1 GFLOP/s, 2 GB/s" (bound ~peak_flops:1e9 ~peak_memory_bandwidth:2e9 ());
  show_bound "2 GFLOP/s, 2 GB/s" (bound ~peak_flops:2e9 ~peak_memory_bandwidth:2e9 ());
  let peaks = [ 1e9; 2e9; 4e9 ] in
  Verdict.p_all "  monotone in the envelope constants" peaks ~f:(fun pf ->
      List.for_all peaks ~f:(fun bw ->
          let t0 = Option.value_exn (bound ~peak_flops:pf ~peak_memory_bandwidth:bw ()) in
          List.for_all
            [
              bound ~peak_flops:(2. *. pf) ~peak_memory_bandwidth:bw ();
              bound ~peak_flops:pf ~peak_memory_bandwidth:(2. *. bw) ();
            ]
            ~f:(fun t -> Float.(Option.value_exn t <= t0))))
