(* gh-573: the transitive inline-fanin guard. A running sum (a transformer's residual stream) has
   per-cell read multiplicity within the visit cap — its consumers' copy-position reads are
   read-modify-write-exempt — and no reduction loops, so neither per-node cap
   ([virtualize_max_visits], [virtualize_max_inline_reduction]) ever materializes it; yet inlining
   it replays the entire prefix of the chain at every consumer, quadratic in depth. The guard caps
   the fan-in of the fully-inlined computation (the number of distinct materialized nodes it loads,
   accumulated through chains of virtual producers): the first chain node whose fan-in exceeds
   [virtualize_max_inline_fanin] is materialized (provenance 41), which resets the fan-in of
   everything downstream.

   Phase 1 pins the decision structurally on a hand-built [Ir.Low_level.t] chain through the
   [Ll_test] harness: with the default cap 8, a 10-link add chain materializes exactly the link
   whose fan-in first reaches 9 (x8), the links before and after stay virtual, and the
   materialization is reported as an [`Inline] flip whose recompute cost is the cost model's account
   of re-inlining it (gh-ocannl-637: the 8 adds of the chain prefix its setter nest carries, per
   cell — so the memory-budget planner does not rank the node among the cheapest to re-inline;
   before the model, the traced proxy charged extent 1 × multiplicity 1 × fan-in 9). Disabling the
   cap reproduces the old behavior (whole chain virtual). Both readings execute and must agree cell
   for cell with the OCaml reference (gh-ocannl-589: placement decisions need an executed leg, not
   just structural pins).

   Phase 1b pins that reads inside a [Local_scope] body in a setter's right-hand side count toward
   that setter's fan-in (review round 1): a producer computed through a scope body loading 9
   materialized nodes materializes under the cap.

   Phase 2 exercises the real [Assignments] pipeline on a tensor-graph chain built with [TDSL.O.( +
   )], asserting the same placement pattern through [Context.placements] and value parity between
   the default and cap-disabled compiles.

   Phase 3 pins the cross-routine reading (review round 1): the same chain split across two
   [Ll_test.optimize_in] calls sharing one [optimize_ctx] — the second routine reads a node the
   first committed [Virtual], whose fan-in is derived from the stored computation rather than from
   (absent) local setters, so the chain cannot escape the cap by being compiled in pieces. The
   executed leg is gh-ocannl-610's acceptance test: routine B's kernel parameters must include the
   leaves (x0, w1..w5) that reach it only through the spliced cross-routine computation.

   Phase 4 pins gh-ocannl-611: a routine whose entire content virtualizes away is legal — it
   optimizes to an empty schedule ([Noop]) whose stored computations persist in the lineage,
   compiles and runs as a no-op, and a later routine consumes the deferred chain, executed against
   the same reference.

   Phase 7 pins the charge of a cycle through nodes still headed for inlining (gh-ocannl-1962): the
   members share the union of what all their charges load from outside the cycle, across setters and
   select arms, decided at the cap and one above it, with a consumer charged the shared set or reset
   by the landing. Each leg executes against the reference. The creation-order claims are
   [flip_order_minting]'s.

   Phase 8 commutes tied setters: the producer keeps its maximum per-read charge, while consumers
   see the conservative union of tied contributors, with executed materialized parity.

   Phase 9 crosses inherited and local setter ties in one lineage: each read costs the widest
   inherited/local pair (4), while a downstream fresh input sees their full union (6).

   Phase 10 commutes a select's tied arms (gh-ocannl-2098): a predicate-inverted, arm-swapped
   spelling must not move a consumer across the cap; the producer keeps its per-read charge.

   Phase 11 charges a consumer the maximum over a dependency's alternatives joined with its own
   loads (gh-ocannl-2128): a narrower select arm or setter is the wider one once the consumer's
   loads overlap the other, and the alternatives kept are bounded.

   Phases 12-14 carry their own headers: a read at several sites, a cell's sequenced setters, and an
   arm re-reading an enclosing site. *)

open Base
open Ll_test
open Verdict.Claims
module LL = Ir.Low_level
module Tn = Ir.Tnode

let n_links = 10
let dim = 4

(* === The chain, shared by phases 1 and 3 ===

   x0, w1..w10 materialized; x_k = x_{k-1} + w_k; out = x_10. Fan-in of x_k is k+1 ({x0, w1..wk});
   the default cap 8 trips first at x8 (fan-in 9). *)

type chain = {
  x0 : Tn.t;
  ws : Tn.t array;
  xs : Tn.t array;
  out : Tn.t;
  links : LL.t list;
  consumer : LL.t;
  mk : string -> Tn.t;
}

let build_chain ~first_id () =
  let mk = node_factory ~first_id ~dims:[| dim |] () in
  let x0 = mk "x0" in
  let ws = Array.init n_links ~f:(fun k -> mk (Printf.sprintf "w%d" (k + 1))) in
  let xs = Array.init n_links ~f:(fun k -> mk (Printf.sprintf "x%d" (k + 1))) in
  let out = mk "out" in
  let link k =
    let prev = if k = 0 then x0 else xs.(k - 1) in
    let s = sym () in
    loop_n s dim (set xs.(k) [| iter s |] (add (get prev [| iter s |]) (get ws.(k) [| iter s |])))
  in
  let links = List.init n_links ~f:link in
  let consumer =
    let s = sym () in
    loop_n s dim (set out [| iter s |] (get xs.(n_links - 1) [| iter s |]))
  in
  { x0; ws; xs; out; links; consumer; mk }

let chain_inputs ?(links = n_links) c =
  List.concat_map (c.x0 :: List.take (Array.to_list c.ws) links) ~f:stored

let chain_requests c = stored c.out @ chain_inputs c
let x0_vals = Array.init dim ~f:(fun i -> Float.of_int (i + 1))
let w_vals k = Array.init dim ~f:(fun i -> Float.of_int ((100 * (k + 1)) + (10 * (i + 1))))

let expected_out =
  Array.init dim ~f:(fun i ->
      Array.foldi (Array.init n_links ~f:w_vals) ~init:x0_vals.(i) ~f:(fun _ acc w -> acc +. w.(i)))

let chain_seed { x0; ws; out; _ } =
  ((x0, x0_vals) :: List.init n_links ~f:(fun k -> (ws.(k), w_vals k))) @ [ (out, blank dim) ]

(* The node's candidate when it offers exactly one alternative: that flip and its cost. *)
let find_flip (o : LL.optimized) tn =
  List.find_map o.LL.flip_candidates ~f:(fun fc ->
      match fc.LL.fc_alternatives with
      | [ fa ] when Tn.equal fc.LL.fc_tn tn -> Some (fa.LL.fa_flip, fa.LL.fa_recompute_cost)
      | _ -> None)

(* === Phase 1: hand-built chain, one routine === *)

let phase1 () =
  assert ((LL.virtualize_settings ()).max_inline_fanin = 8);
  let c = build_chain ~first_id:3000 () in
  let llc = List.reduce_exn ~f:seq (c.links @ [ c.consumer ]) in
  let o = optimize ~requests:(chain_requests c) ~name:"vcf_chain" llc in
  p "chain: x7 stays virtual (fan-in 8, at the cap)" (known_virtual o c.xs.(6));
  p "chain: x8 materialized by the fan-in cap" (known_non_virtual o c.xs.(7));
  p "chain: x9 and x10 virtual again past the reset"
    (known_virtual o c.xs.(8) && known_virtual o c.xs.(9));
  p "chain: x8 written once, read as a buffer downstream"
    (count_set o c.xs.(7) = 1 && count_get o c.xs.(7) >= 1);
  (match find_flip o c.xs.(7) with
  | Some (flip, cost) ->
      Stdio.printf "chain: x8's flip: %s, recompute cost %d\n"
        (Tn.Search_request.to_string flip)
        cost
  | None -> Stdio.printf "chain: x8 is not a flip candidate\n");
  p "chain: x8 is an Inline flip charged its modeled recompute (the chain prefix's 8 adds)"
    (match find_flip o c.xs.(7) with Some (Tn.Search_request.Inline, 8) -> true | _ -> false);
  (* Executed parity: the guard is a placement decision, so both readings of the same program must
     produce the same cells. Discriminating producer values: vary with the link and the cell, off
     the zero-init and the sentinel. *)
  let seed = chain_seed c and read = [ c.out ] in
  let got = execute ~name:"vcf_chain" o ~seed ~read in
  p "chain: executed values match the reference" (same got [ expected_out ]);
  let o_off =
    with_virtualize_settings
      { (virtualize_settings_snapshot ()) with max_inline_fanin = -1 }
      (fun () -> optimize ~requests:(chain_requests c) ~name:"vcf_chain_off" llc)
  in
  p_all "cap disabled: whole chain virtual (the pre-fix behavior)" (Array.to_list c.xs)
    ~f:(known_virtual o_off);
  let got_off = execute ~name:"vcf_chain_off" o_off ~seed ~read in
  p "cap disabled: executed values agree with the capped arm" (same got got_off)

(* === Phase 1b: scope-body reads count toward the enclosing setter's fan-in === *)

let phase1b () =
  let mk = node_factory ~first_id:3100 ~dims:[| dim |] () in
  let ws =
    Array.init 9 ~f:(fun k ->
        let w = mk (Printf.sprintf "sw%d" (k + 1)) in
        w)
  in
  let y = mk "y" and out = mk "sout" and lv = mk "lv" in
  let inputs = List.concat_map (Array.to_list ws) ~f:stored in
  let i = sym () and j = sym () in
  let id = LL.get_scope lv in
  (* y[i] = Local_scope{ lv := w1[i] + ... + w9[i] }: nine loads, all inside the scope body. *)
  let body =
    LL.Set_local (id, Array.fold ws ~init:(c 0.) ~f:(fun acc w -> add acc (get w [| iter i |])))
  in
  let producer =
    loop_n i dim
      (set y
         [| iter i |]
         (LL.Local_scope
            {
              id;
              body;
              orig_indices = Idx.Index_vec.singleton (iter i);
              mint = LL.Inlined_computation;
            }))
  in
  let consumer = loop_n j dim (set out [| iter j |] (get y [| iter j |])) in
  let o =
    optimize ~requests:(inlined lv @ stored out @ inputs) ~name:"vcf_scope" (seq producer consumer)
  in
  p "scope: producer materialized (scope-body loads count, fan-in 9)" (known_non_virtual o y);
  let seed = (out, blank dim) :: (Array.to_list ws |> List.mapi ~f:(fun k w -> (w, w_vals k))) in
  let expected =
    Array.init dim ~f:(fun i ->
        Array.foldi (Array.init 9 ~f:w_vals) ~init:0. ~f:(fun _ acc w -> acc +. w.(i)))
  in
  let got = execute ~name:"vcf_scope" o ~seed ~read:[ out ] in
  p "scope: executed values match the reference" (same got [ expected ]);
  (* Review round 2: a scope body ACCUMULATING INTO the setter's own node must not record the
     self-read as a contributor. y2 is zero-initialized and set from a scope reading y2 itself plus
     exactly 8 materialized nodes: fan-in 8, at the cap — a phantom self contributor would make it 9
     and flip the decision. *)
  let y2 = mk "y2" and out2 = mk "sout2" and lv2 = mk "lv2" in
  let i2 = sym () and j2 = sym () in
  let id2 = LL.get_scope lv2 in
  let body2 =
    LL.Set_local
      ( id2,
        Array.fold (Array.sub ws ~pos:0 ~len:8)
          ~init:(get y2 [| iter i2 |])
          ~f:(fun acc w -> add acc (get w [| iter i2 |])) )
  in
  let producer2 =
    seq (zero y2)
      (loop_n i2 dim
         (set y2
            [| iter i2 |]
            (LL.Local_scope
               {
                 id = id2;
                 body = body2;
                 orig_indices = Idx.Index_vec.singleton (iter i2);
                 mint = LL.Inlined_computation;
               })))
  in
  let consumer2 = loop_n j2 dim (set out2 [| iter j2 |] (get y2 [| iter j2 |])) in
  let o2 =
    optimize
      ~requests:(inlined lv2 @ stored out2 @ inputs)
      ~name:"vcf_scope_rmw" (seq producer2 consumer2)
  in
  p "scope rmw: self-read excluded, producer stays virtual (fan-in 8)" (known_virtual o2 y2);
  let expected2 =
    Array.init dim ~f:(fun i ->
        Array.foldi (Array.init 8 ~f:w_vals) ~init:0. ~f:(fun _ acc w -> acc +. w.(i)))
  in
  let seed2 =
    (out2, blank dim)
    :: (Array.to_list (Array.sub ws ~pos:0 ~len:8) |> List.mapi ~f:(fun k w -> (w, w_vals k)))
  in
  let got2 = execute ~name:"vcf_scope_rmw" o2 ~seed:seed2 ~read:[ out2 ] in
  p "scope rmw: executed values match the reference" (same got2 [ expected2 ]);
  (* Review round 5: where a select short-circuits, [Where]'s arms are mutually exclusive per
     evaluation ([Ops.ternop_conditionality] = [Cond_and_one_arm]), so a setter's fan-in charges the
     wider arm, not the union: mask + two 4-load arms is fan-in 5, within the cap — the union (9)
     would spuriously materialize. A backend that blends the select evaluates both arms, and there
     the union is the charge (gh-ocannl-1775; phase 1c). Both arms execute in the parity leg (mask
     alternates). *)
  let y4 = mk "y4" and out4 = mk "wout" and m = mk "m" in
  let requests = stored out4 @ stored m @ inputs in
  let i4 = sym () and j4 = sym () in
  let arm pos =
    Array.fold (Array.sub ws ~pos ~len:4) ~init:(Ll_test.c 0.) ~f:(fun acc w ->
        add acc (get w [| iter i4 |]))
  in
  let producer4 =
    loop_n i4 dim
      (set y4
         [| iter i4 |]
         (LL.Ternop (Ir.Ops.Where, (get m [| iter i4 |], single), (arm 0, single), (arm 4, single))))
  in
  let consumer4 = loop_n j4 dim (set out4 [| iter j4 |] (get y4 [| iter j4 |])) in
  let o4 = optimize ~requests ~name:"vcf_where" (seq producer4 consumer4) in
  p "where, short-circuiting: producer stays virtual (fan-in 5: mask + the wider arm)"
    (known_virtual o4 y4);
  let o4b =
    optimize ~requests ~blends_value_selects:true ~name:"vcf_where_blend" (seq producer4 consumer4)
  in
  p "where, blended: producer materialized (fan-in 9: mask + both arms)" (known_non_virtual o4b y4);
  let m_vals = Array.init dim ~f:(fun i -> Float.of_int (i % 2)) in
  let expected4 =
    Array.init dim ~f:(fun i ->
        let pos = if i % 2 <> 0 then 0 else 4 in
        Array.foldi
          (Array.init 4 ~f:(fun k -> w_vals (pos + k)))
          ~init:0.
          ~f:(fun _ acc w -> acc +. w.(i)))
  in
  let seed4 =
    (out4, blank dim) :: (m, m_vals) :: (Array.to_list ws |> List.mapi ~f:(fun k w -> (w, w_vals k)))
  in
  let got4 = execute ~name:"vcf_where" o4 ~seed:seed4 ~read:[ out4 ] in
  p "where: executed values match the reference (both arms exercised)" (same got4 [ expected4 ]);
  let got4b = execute ~name:"vcf_where_blend" o4b ~seed:seed4 ~read:[ out4 ] in
  p "where, blended: executed values match the reference" (same got4b [ expected4 ]);
  (* Review round 6: [Local_scope] bodies inside [Where] arms hoist to statement level and BOTH
     execute (see the operand-conditionality agent notes), so their reads union at the statement
     sink rather than joining the per-arm maximum: mask + two hoisted 4-load bodies is fan-in 9 —
     over the cap — where the arm-expression maximum alone would report 5. *)
  let y5 = mk "y5" and out5 = mk "hout" and lva = mk "lva" and lvb = mk "lvb" in
  let i5 = sym () and j5 = sym () in
  let ida = LL.get_scope lva and idb = LL.get_scope lvb in
  let scope_arm sid pos =
    LL.Local_scope
      {
        id = sid;
        body =
          LL.Set_local
            ( sid,
              Array.fold (Array.sub ws ~pos ~len:4) ~init:(Ll_test.c 0.) ~f:(fun acc w ->
                  add acc (get w [| iter i5 |])) );
        orig_indices = Idx.Index_vec.singleton (iter i5);
        mint = LL.Inlined_computation;
      }
  in
  let producer5 =
    loop_n i5 dim
      (set y5
         [| iter i5 |]
         (LL.Ternop
            ( Ir.Ops.Where,
              (get m [| iter i5 |], single),
              (scope_arm ida 0, single),
              (scope_arm idb 4, single) )))
  in
  let consumer5 = loop_n j5 dim (set out5 [| iter j5 |] (get y5 [| iter j5 |])) in
  let o5 =
    optimize
      ~requests:(inlined lva @ inlined lvb @ stored out5 @ stored m @ inputs)
      ~name:"vcf_where_scopes" (seq producer5 consumer5)
  in
  p "where scopes: producer materialized (hoisted bodies both charge, fan-in 9)"
    (known_non_virtual o5 y5);
  let seed5 =
    (out5, blank dim) :: (m, m_vals) :: (Array.to_list ws |> List.mapi ~f:(fun k w -> (w, w_vals k)))
  in
  let got5 = execute ~name:"vcf_where_scopes" o5 ~seed:seed5 ~read:[ out5 ] in
  p "where scopes: executed values match the reference" (same got5 [ expected4 ])

(* === Phase 1c: a value select's arms are charged as the backend renders the select ===

   gh-ocannl-1775: a backend with the eager blend policy renders a select [LL.speculable_select]
   admits as a blend that evaluates BOTH arms, so the guard charges the union of the arms' loads
   there; a short-circuiting backend (CUDA, Metal) evaluates one arm and is charged the wider. The
   flag is the backend's fact in production ([Backends.lower_assignments]); here both readings are
   optimized explicitly, and each executes on the running backend, whose values cannot depend on the
   decision. *)

let phase1c () =
  let mk = node_factory ~first_id:3150 ~dims:[| dim |] () in
  let ws =
    Array.init 9 ~f:(fun k ->
        let w = mk (Printf.sprintf "bw%d" (k + 1)) in
        w)
  in
  let m = mk "bm" in
  let inputs = List.concat_map (m :: Array.to_list ws) ~f:stored in
  let m_vals = Array.init dim ~f:(fun i -> Float.of_int (i % 2)) in
  let arm i ks =
    List.fold ks ~init:(Ll_test.c 0.) ~f:(fun acc k -> add acc (get ws.(k) [| iter i |]))
  in
  let arm_ref ks i = List.fold ks ~init:0. ~f:(fun acc k -> acc +. (w_vals k).(i)) in
  let seed out =
    (out, blank dim) :: (m, m_vals) :: (Array.to_list ws |> List.mapi ~f:(fun k w -> (w, w_vals k)))
  in
  (* [y[i] = where cond then else; out[i] = y[i]] with fresh nodes per fixture. *)
  let fixture label ~cond ~then_ks ~else_ks =
    let y = mk ("y_" ^ label) and out = mk ("o_" ^ label) in
    let i = sym () and j = sym () in
    let producer =
      loop_n i dim
        (set y
           [| iter i |]
           (LL.Ternop (Ir.Ops.Where, cond i, (arm i then_ks, single), (arm i else_ks, single))))
    in
    let consumer = loop_n j dim (set out [| iter j |] (get y [| iter j |])) in
    (y, out, seq producer consumer)
  in
  let mask_cond i = (get m [| iter i |], single) in
  let mask_ref ~then_ks ~else_ks =
    Array.init dim ~f:(fun i -> if i % 2 <> 0 then arm_ref then_ks i else arm_ref else_ks i)
  in
  let is_fanin_cap o tn =
    Option.equal Tn.equal_provenance (rejection_code o tn) (Some Tn.Inline_fanin_cap)
  in
  (* The unequal-arm witness: mask + a 3-load arm + a disjoint 5-load arm. Short-circuiting it is
     charged 1 + 5 = 6 (within the cap of 8); blended, 1 + 3 + 5 = 9. *)
  let then_ks = [ 0; 1; 2 ] and else_ks = [ 3; 4; 5; 6; 7 ] in
  let y, out, llc = fixture "unequal" ~cond:mask_cond ~then_ks ~else_ks in
  let expected = mask_ref ~then_ks ~else_ks in
  let o_branch = optimize ~requests:(stored out @ inputs) ~name:"vcf_sel_branch" llc in
  let o_blend =
    optimize ~requests:(stored out @ inputs) ~blends_value_selects:true ~name:"vcf_sel_blend" llc
  in
  let o_mat =
    optimize ~requests:(stored out @ inputs) ~materialized:[ y ] ~name:"vcf_sel_mat" llc
  in
  p "select, short-circuiting: the producer stays virtual (fan-in 6: mask + the wider arm)"
    (known_virtual o_branch y);
  p "select, blended: the producer is materialized by the fan-in cap (fan-in 9: mask + both arms)"
    (is_fanin_cap o_blend y);
  let run name o = execute ~name o ~seed:(seed out) ~read:[ out ] in
  let got_branch = run "vcf_sel_branch" o_branch in
  let got_blend = run "vcf_sel_blend" o_blend in
  let got_mat = run "vcf_sel_mat" o_mat in
  p "select: the short-circuiting reading executes the reference (both arms exercised)"
    (same got_branch [ expected ]);
  p "select: the blended reading executes the reference" (same got_blend [ expected ]);
  p "select: the forced-materialized control executes the reference" (same got_mat [ expected ]);
  (* One analysis serves both readings, in either order: it keeps both charges per setter, so the
     cached analysis cannot carry whichever backend specialized it first. *)
  let decisions first =
    let an = LL.analyze_proc [] llc in
    let spec b =
      LL.specialize_proc ~blends_value_selects:b
        (admit ~requests:(stored out @ inputs) (LL.empty_optimize_ctx ()))
        an
    in
    let o1 = spec first in
    let o2 = spec (not first) in
    let o3 = spec first in
    let capped b o = Bool.equal b (is_fanin_cap o y) && Bool.equal (not b) (known_virtual o y) in
    capped first o1 && capped (not first) o2 && capped first o3
  in
  p "select: one analysis specializes to both readings, blended first" (decisions true);
  p "select: one analysis specializes to both readings, short-circuiting first" (decisions false);
  (* Negative control: arms sharing sources are charged their union, not the sum of their sizes:
     mask + {w1..w5} and {w3..w7} is 1 + 7 = 8, at the cap, where the sizes' sum would be 11. *)
  let then_ks = [ 0; 1; 2; 3; 4 ] and else_ks = [ 2; 3; 4; 5; 6 ] in
  let y, out, llc = fixture "shared" ~cond:mask_cond ~then_ks ~else_ks in
  let o =
    optimize ~requests:(stored out @ inputs) ~blends_value_selects:true ~name:"vcf_sel_shared" llc
  in
  p "select, blended, shared sources: the producer stays virtual (union fan-in 8, at the cap)"
    (known_virtual o y);
  let got = execute ~name:"vcf_sel_shared" o ~seed:(seed out) ~read:[ out ] in
  p "select, shared sources: executed values match the reference"
    (same got [ mask_ref ~then_ks ~else_ks ]);
  (* Negative control: a select over an index condition -- the shape of the inliner's range and
     component guards -- is never blended ([speculable_select]), so even on a blending backend it is
     charged its wider arm: 5 of a 4- and a 5-load arm, where the union would be 9. *)
  let then_ks = [ 0; 1; 2; 3 ] and else_ks = [ 4; 5; 6; 7; 8 ] in
  let index_cond i = (lt (embed i) (ic 2), iprec ()) in
  let y, out, llc = fixture "index" ~cond:index_cond ~then_ks ~else_ks in
  let o =
    optimize ~requests:(stored out @ inputs) ~blends_value_selects:true ~name:"vcf_sel_index" llc
  in
  p "select, blended, index condition: the producer stays virtual (fan-in 5: the wider arm)"
    (known_virtual o y);
  let got = execute ~name:"vcf_sel_index" o ~seed:(seed out) ~read:[ out ] in
  p "select, index condition: executed values match the reference"
    (same got
       [ Array.init dim ~f:(fun i -> if i < 2 then arm_ref then_ks i else arm_ref else_ks i) ]);
  (* Across routines: routine A only defines the select's producer, which it commits [Virtual]
     (gh-ocannl-611); routine B copies it through [z] into [out]. [z]'s fan-in is the stored
     computation's, replayed through [Low_level.read_charge_of_proc] and resolved by the
     inline-fanin guard under the same reading: 9 blended, so [z] is materialized; 6
     short-circuiting, so it stays virtual. *)
  let then_ks = [ 0; 1; 2 ] and else_ks = [ 3; 4; 5; 6; 7 ] in
  let cross blends =
    let tag = if blends then "blend" else "branch" in
    let y = mk ("yx_" ^ tag) and z = mk ("zx_" ^ tag) and out = mk ("ox_" ^ tag) in
    let i = sym () and j = sym () and k = sym () in
    let llc_a =
      loop_n i dim
        (set y
           [| iter i |]
           (LL.Ternop (Ir.Ops.Where, mask_cond i, (arm i then_ks, single), (arm i else_ks, single))))
    in
    let llc_b =
      seq
        (loop_n j dim (set z [| iter j |] (get y [| iter j |])))
        (loop_n k dim (set out [| iter k |] (get z [| iter k |])))
    in
    let ctx = LL.empty_optimize_ctx () in
    let o_a, o_a_next =
      optimize_chain ~requests:inputs ~blends_value_selects:blends ctx ~name:("vcf_selx_a_" ^ tag)
        llc_a
    in
    let o_b =
      optimize_in
        ~requests:(stored out @ inputs)
        ~blends_value_selects:blends o_a_next ~name:("vcf_selx_b_" ^ tag) llc_b
    in
    let got = execute ~name:("vcf_selx_b_" ^ tag) o_b ~seed:(seed out) ~read:[ out ] in
    (known_virtual o_a y, o_b, z, got)
  in
  let y_virtual, o_b, z, got = cross true in
  p "cross-routine select, blended: routine A commits the producer virtual" y_virtual;
  p "cross-routine select, blended: the copy is materialized by the fan-in cap (fan-in 9)"
    (is_fanin_cap o_b z);
  p "cross-routine select, blended: executed values match the reference"
    (same got [ mask_ref ~then_ks ~else_ks ]);
  let y_virtual, o_b, z, got = cross false in
  p "cross-routine select, short-circuiting: routine A commits the producer virtual" y_virtual;
  p "cross-routine select, short-circuiting: the copy stays virtual (fan-in 6)"
    (known_virtual o_b z);
  p "cross-routine select, short-circuiting: executed values match the reference"
    (same got [ mask_ref ~then_ks ~else_ks ])

(* === Phase 1d: a short-circuiting select is charged by its arms' expansions ===

   gh-ocannl-1874: one arm loads three materialized nodes, the other a single virtual node [v] whose
   own setter loads eight. Inlined, [v]'s computation replays inside its arm, so that arm runs eight
   loads where the other runs three. A short-circuiting backend (CUDA, Metal) evaluates one arm, and
   the guard must charge the one that is wider AFTER transitive expansion: mask + 8 = 9, over the
   cap of 8, so the producer is materialized; choosing on direct loads (3 to 1) charged mask + 3 = 4
   and left it virtual. The eager blend reading is charged the union, mask + 3 + 8 = 12. The control
   keeps the expanded arm within the cap (5 loads): short-circuiting it is charged one arm (mask + 5
   = 6, virtual), blended the union (mask + 3 + 5 = 9, materialized) -- the arms are not joined
   where only one runs. Each reading executes on the running backend against the reference. *)

let phase1d () =
  let mk = node_factory ~first_id:4100 ~dims:[| dim |] () in
  let ws =
    Array.init 11 ~f:(fun k ->
        let w = mk (Printf.sprintf "ew%d" (k + 1)) in
        w)
  in
  let m = mk "em" in
  let inputs = List.concat_map (m :: Array.to_list ws) ~f:stored in
  let m_vals = Array.init dim ~f:(fun i -> Float.of_int (i % 2)) in
  let sum i ks =
    List.fold ks ~init:(Ll_test.c 0.) ~f:(fun acc k -> add acc (get ws.(k) [| iter i |]))
  in
  let sum_ref ks i = List.fold ks ~init:0. ~f:(fun acc k -> acc +. (w_vals k).(i)) in
  let seed out =
    (out, blank dim) :: (m, m_vals) :: (Array.to_list ws |> List.mapi ~f:(fun k w -> (w, w_vals k)))
  in
  let is_fanin_cap o tn =
    Option.equal Tn.equal_provenance (rejection_code o tn) (Some Tn.Inline_fanin_cap)
  in
  (* [v[i] = sum v_ks; y[i] = where m[i] (sum direct_ks) v[i]] (the arms swapped with [~v_first]),
     [out[i] = y[i]]; fresh nodes per fixture. *)
  let fixture label ~direct_ks ~v_ks ~v_first =
    let v = mk ("ev_" ^ label) and y = mk ("ey_" ^ label) and out = mk ("eo_" ^ label) in
    let i = sym () and j = sym () and k = sym () in
    let v_setter = loop_n k dim (set v [| iter k |] (sum k v_ks)) in
    let direct = (sum i direct_ks, single) and via_v = (get v [| iter i |], single) in
    let then_, else_ = if v_first then (via_v, direct) else (direct, via_v) in
    let producer =
      loop_n i dim
        (set y [| iter i |] (LL.Ternop (Ir.Ops.Where, (get m [| iter i |], single), then_, else_)))
    in
    let consumer = loop_n j dim (set out [| iter j |] (get y [| iter j |])) in
    let then_ks, else_ks = if v_first then (v_ks, direct_ks) else (direct_ks, v_ks) in
    let expected =
      Array.init dim ~f:(fun i -> if i % 2 <> 0 then sum_ref then_ks i else sum_ref else_ks i)
    in
    (v, y, out, seq (seq v_setter producer) consumer, expected)
  in
  let direct_ks = [ 0; 1; 2 ] in
  let wide_ks = [ 3; 4; 5; 6; 7; 8; 9; 10 ] and narrow_ks = [ 3; 4; 5; 6; 7 ] in
  let readings label ~v_ks ~v_first =
    let v, y, out, llc, expected = fixture label ~direct_ks ~v_ks ~v_first in
    let o_branch = optimize ~requests:(stored out @ inputs) ~name:("vcf_exp_branch_" ^ label) llc in
    let o_blend =
      optimize
        ~requests:(stored out @ inputs)
        ~blends_value_selects:true ~name:("vcf_exp_blend_" ^ label) llc
    in
    let run tag o =
      execute ~name:("vcf_exp_" ^ tag ^ "_" ^ label) o ~seed:(seed out) ~read:[ out ]
    in
    let executed =
      same (run "branch" o_branch) [ expected ] && same (run "blend" o_blend) [ expected ]
    in
    (v, y, o_branch, o_blend, executed)
  in
  List.iter
    [ (false, "then-arm direct"); (true, "else-arm direct") ]
    ~f:(fun (v_first, side) ->
      let tag = if v_first then "swapped" else "witness" in
      let v, y, o_branch, o_blend, executed = readings tag ~v_ks:wide_ks ~v_first in
      p
        (Printf.sprintf
           "expanded arms (%s): the virtual arm's producer stays virtual (fan-in 8, at the cap)"
           side)
        (known_virtual o_branch v && known_virtual o_blend v);
      p
        (Printf.sprintf
           "expanded arms (%s), short-circuiting: the producer is materialized by the fan-in cap \
            (mask + the 8-load expanded arm = 9)"
           side)
        (is_fanin_cap o_branch y);
      p
        (Printf.sprintf
           "expanded arms (%s), blended: the producer is materialized by the fan-in cap (mask + \
            both arms = 12)"
           side)
        (is_fanin_cap o_blend y);
      p (Printf.sprintf "expanded arms (%s): both readings execute the reference" side) executed);
  let _v, y, o_branch, o_blend, executed = readings "control" ~v_ks:narrow_ks ~v_first:false in
  p "expanded arms control, short-circuiting: the producer stays virtual (one arm: mask + 5 = 6)"
    (known_virtual o_branch y);
  p
    "expanded arms control, blended: the producer is materialized by the fan-in cap (the union: \
     mask + 3 + 5 = 9)"
    (is_fanin_cap o_blend y);
  p "expanded arms control: both readings execute the reference" executed;
  (* Across routines: routine A defines [v] and the select's producer [y], committing both [Virtual]
     (neither is read there); routine B copies [y] through [z] into [out]. [z]'s fan-in is replayed
     from the stored computations, under the same charge: the expanded arm is the wider, so [z] is
     materialized on either reading. *)
  let cross blends =
    let tag = if blends then "blend" else "branch" in
    let v = mk ("evx_" ^ tag) and y = mk ("eyx_" ^ tag) in
    let z = mk ("ezx_" ^ tag) and out = mk ("eox_" ^ tag) in
    let i = sym () and j = sym () and k = sym () and l = sym () in
    let llc_a =
      seq
        (loop_n k dim (set v [| iter k |] (sum k wide_ks)))
        (loop_n i dim
           (set y
              [| iter i |]
              (LL.Ternop
                 ( Ir.Ops.Where,
                   (get m [| iter i |], single),
                   (sum i direct_ks, single),
                   (get v [| iter i |], single) ))))
    in
    let llc_b =
      seq
        (loop_n j dim (set z [| iter j |] (get y [| iter j |])))
        (loop_n l dim (set out [| iter l |] (get z [| iter l |])))
    in
    let ctx = LL.empty_optimize_ctx () in
    let o_a, o_a_next =
      optimize_chain ~requests:inputs ~blends_value_selects:blends ctx ~name:("vcf_expx_a_" ^ tag)
        llc_a
    in
    let o_b =
      optimize_in
        ~requests:(stored out @ inputs)
        ~blends_value_selects:blends o_a_next ~name:("vcf_expx_b_" ^ tag) llc_b
    in
    let got = execute ~name:("vcf_expx_b_" ^ tag) o_b ~seed:(seed out) ~read:[ out ] in
    let expected =
      Array.init dim ~f:(fun i -> if i % 2 <> 0 then sum_ref direct_ks i else sum_ref wide_ks i)
    in
    (known_virtual o_a v && known_virtual o_a y, is_fanin_cap o_b z, same got [ expected ])
  in
  List.iter [ false; true ] ~f:(fun blends ->
      let reading = if blends then "blended" else "short-circuiting" in
      let committed, capped, executed = cross blends in
      p
        (Printf.sprintf "cross-routine expanded arms, %s: routine A commits both producers virtual"
           reading)
        committed;
      p
        (Printf.sprintf
           "cross-routine expanded arms, %s: the copy is materialized by the fan-in cap" reading)
        capped;
      p
        (Printf.sprintf "cross-routine expanded arms, %s: executed values match the reference"
           reading)
        executed)

(* === Phase 2: the Assignments pipeline === *)

open Ocannl
open Ocannl.Operation.DSL_modules

let phase2 () =
  let build () =
    Utils.settings.fixed_state_for_init <- Some 42;
    Tensor.unsafe_reinitialize ();
    let init l k =
      NTDSL.init ~l ~prec:Ir.Ops.single ~o:[ dim ]
        ~f:(fun idcs -> Float.of_int ((100 * k) + idcs.(0) + 1))
        ()
    in
    let x0 = init "vcf_x0" 0 in
    let xs =
      List.folding_map
        (List.init n_links ~f:(fun k -> k + 1))
        ~init:x0
        ~f:(fun x k ->
          let x' = TDSL.O.( + ) x (init (Printf.sprintf "vcf_w%d" k) k) in
          (x', x'))
    in
    let last = List.last_exn xs in
    let%op loss = last ++ "i=>0" in
    (xs, loss)
  in
  let run ~cap =
    let xs, loss, ctx =
      with_virtualize_settings
        { (virtualize_settings_snapshot ()) with max_inline_fanin = cap }
        (fun () ->
          let xs, loss = build () in
          let ctx = Context.auto () in
          let ctx, routine = Context.compile ctx (Train.forward loss) Ir.Indexing.Empty in
          (xs, loss, Context.run ctx routine))
    in
    (Context.get_values ctx loss.Tensor.value, Context.placements ctx, xs)
  in
  let lv_default, plc_default, xs_default = run ~cap:8 in
  let lv_off, plc_off, xs_off = run ~cap:(-1) in
  let value k xs = (List.nth_exn xs (k - 1)).Tensor.value in
  p "pipeline: x7 stays virtual" (Tn.Placements.known_virtual plc_default (value 7 xs_default));
  p "pipeline: x8 materialized by the fan-in cap"
    (Tn.Placements.known_non_virtual plc_default (value 8 xs_default));
  p "pipeline: x9 and x10 virtual again past the reset"
    (Tn.Placements.known_virtual plc_default (value 9 xs_default)
    && Tn.Placements.known_virtual plc_default (value 10 xs_default));
  p_all "pipeline, cap disabled: whole chain virtual" xs_off ~f:(fun x ->
      Tn.Placements.known_virtual plc_off x.Tensor.value);
  let expected =
    Array.init dim ~f:(fun i ->
        List.fold
          (List.init n_links ~f:(fun k -> k + 1))
          ~init:(Float.of_int (i + 1))
          ~f:(fun acc k -> acc +. Float.of_int ((100 * k) + i + 1)))
    |> Array.fold ~init:0. ~f:( +. )
  in
  p "pipeline: loss matches the reference"
    (Array.length lv_default = 1 && Float.(abs (lv_default.(0) -. expected) <= 1e-3));
  p "pipeline: default and cap-disabled arms agree"
    (Array.length lv_off = 1 && Float.(abs (lv_default.(0) -. lv_off.(0)) <= 1e-3))

(* === Phase 2b: the select charge follows the running backend's facts ===

   gh-ocannl-1775, end to end: [y = where mask (a1 + a2 + a3) (b1 + ... + b5)] through [Context],
   whose lowering reads the backend's select blend policy. Charged as the backend renders the select
   -- the union (9) where it blends, the wider arm (6) where it short-circuits -- [y] is
   materialized by the fan-in cap exactly where the fact holds. Two-sided on every backend. *)

let phase2b () =
  Utils.settings.fixed_state_for_init <- Some 42;
  Tensor.unsafe_reinitialize ();
  let init l k =
    NTDSL.init ~l ~prec:Ir.Ops.single ~o:[ dim ]
      ~f:(fun idcs -> Float.of_int ((100 * k) + (10 * idcs.(0)) + 1))
      ()
  in
  let mask =
    NTDSL.init ~l:"vcf_sel_mask" ~prec:Ir.Ops.single ~o:[ dim ]
      ~f:(fun idcs -> Float.of_int (idcs.(0) % 2))
      ()
  in
  let sum ks =
    List.map ks ~f:(fun k -> init (Printf.sprintf "vcf_sel_w%d" k) k)
    |> List.reduce_exn ~f:TDSL.O.( + )
  in
  let then_ks = [ 1; 2; 3 ] and else_ks = [ 4; 5; 6; 7; 8 ] in
  let y = TDSL.O.where mask (sum then_ks) (sum else_ks) in
  let%op loss = y ++ "i=>0" in
  let ctx = Context.auto () in
  let blends = Ir.Backend_intf.charges_select_arm_union (Context.backend_facts ctx) in
  Stdio.eprintf
    "phase 2b: on the %s backend, charges_select_arm_union=%b (not part of the golden)\n%!"
    (Context.backend_name ctx) blends;
  let ctx, routine = Context.compile ctx (Train.forward loss) Ir.Indexing.Empty in
  let ctx = Context.run ctx routine in
  let plc = Context.placements ctx in
  p
    "pipeline select: the producer is materialized by the fan-in cap exactly where the backend \
     blends"
    (Bool.equal blends (Tn.Placements.known_non_virtual plc y.Tensor.value)
    && Bool.equal (not blends) (Tn.Placements.known_virtual plc y.Tensor.value));
  let cell ks i =
    List.fold ks ~init:0. ~f:(fun acc k -> acc +. Float.of_int ((100 * k) + (10 * i) + 1))
  in
  let expected =
    List.init dim ~f:(fun i -> if i % 2 <> 0 then cell then_ks i else cell else_ks i)
    |> List.fold ~init:0. ~f:( +. )
  in
  let lv = Context.get_values ctx loss.Tensor.value in
  p "pipeline select: the loss matches the reference (exact: small integers)"
    (Array.length lv = 1 && Float.equal lv.(0) expected)

(* === Phase 2c: the arms' expansions decide the charge on every backend ===

   gh-ocannl-1874, end to end: [y = where mask (a1 + a2 + a3) (b1 + ... + b8)] through [Context].
   Each arm loads one virtual node directly -- the last link of its sum chain -- so a choice on
   direct loads ties and charges the first arm (mask + 3 = 4, virtual). Expanded, the else-arm
   replays eight loads: short-circuiting [y] is charged mask + 8 = 9, eagerly blended [y] is charged
   mask + 3 + 8 = 12, so the fan-in cap materializes it on every backend. The policy goes to stderr:
   a backend-uniform golden cannot say which reading ran. *)

let phase2c () =
  Utils.settings.fixed_state_for_init <- Some 42;
  Tensor.unsafe_reinitialize ();
  let init l k =
    NTDSL.init ~l ~prec:Ir.Ops.single ~o:[ dim ]
      ~f:(fun idcs -> Float.of_int ((100 * k) + (10 * idcs.(0)) + 1))
      ()
  in
  let mask =
    NTDSL.init ~l:"vcf_exp_mask" ~prec:Ir.Ops.single ~o:[ dim ]
      ~f:(fun idcs -> Float.of_int (idcs.(0) % 2))
      ()
  in
  let sum ks =
    List.map ks ~f:(fun k -> init (Printf.sprintf "vcf_exp_w%d" k) k)
    |> List.reduce_exn ~f:TDSL.O.( + )
  in
  let then_ks = [ 1; 2; 3 ] and else_ks = [ 4; 5; 6; 7; 8; 9; 10; 11 ] in
  let wide = sum else_ks in
  let y = TDSL.O.where mask (sum then_ks) wide in
  let%op loss = y ++ "i=>0" in
  let ctx = Context.auto () in
  let blends = Ir.Backend_intf.charges_select_arm_union (Context.backend_facts ctx) in
  Stdio.eprintf
    "phase 2c: on the %s backend, charges_select_arm_union=%b (not part of the golden)\n%!"
    (Context.backend_name ctx) blends;
  let ctx, routine = Context.compile ctx (Train.forward loss) Ir.Indexing.Empty in
  let ctx = Context.run ctx routine in
  let plc = Context.placements ctx in
  p "pipeline expanded arms: the 8-load arm's last link stays virtual (fan-in 8, at the cap)"
    (Tn.Placements.known_virtual plc wide.Tensor.value);
  p
    "pipeline expanded arms: the producer is materialized by the fan-in cap on every backend \
     (short-circuiting 9, blended 12)"
    (Option.equal Tn.equal_provenance
       (Option.map (Tn.Placements.get plc y.Tensor.value) ~f:(fun (_, prov) ->
            Tn.leading_provenance prov))
       (Some Tn.Inline_fanin_cap));
  let cell ks i =
    List.fold ks ~init:0. ~f:(fun acc k -> acc +. Float.of_int ((100 * k) + (10 * i) + 1))
  in
  let expected =
    List.init dim ~f:(fun i -> if i % 2 <> 0 then cell then_ks i else cell else_ks i)
    |> List.fold ~init:0. ~f:( +. )
  in
  let lv = Context.get_values ctx loss.Tensor.value in
  p "pipeline expanded arms: the loss matches the reference (exact: small integers)"
    (Array.length lv = 1 && Float.equal lv.(0) expected)

(* === Phase 3: the chain split across two routines in one lineage === *)

let phase3 () =
  let c = build_chain ~first_id:3200 () in
  let split = 5 in
  (* Routine A carries a materialized copy-out of x5, mirroring a real routine's observable root;
     its same-position read leaves x5 virtual. Phase 4 exercises the copy-out-free, fully-virtual
     variant (gh-ocannl-611). *)
  let out_a = c.mk "out_a" in
  let copy_out =
    let s = sym () in
    loop_n s dim (set out_a [| iter s |] (get c.xs.(split - 1) [| iter s |]))
  in
  let llc_a = List.reduce_exn ~f:seq (List.take c.links split @ [ copy_out ]) in
  let llc_b = List.reduce_exn ~f:seq (List.drop c.links split @ [ c.consumer ]) in
  let ctx = LL.empty_optimize_ctx () in
  let o_a, o_a_next =
    optimize_chain
      ~requests:(stored out_a @ chain_inputs ~links:split c)
      ctx ~name:"vcf_xchain_a" llc_a
  in
  p_alli "cross-routine: routine A leaves x1..x5 virtual" (Array.to_list c.xs) ~f:(fun k tn ->
      k >= split || known_virtual o_a tn);
  let o_b = optimize_in ~requests:(chain_requests c) o_a_next ~name:"vcf_xchain_b" llc_b in
  (* Routine B never sets x5, yet x5's stored computation is replayed when inlined: its fan-in (6:
     {x0, w1..w5}) is derived from the computation, so x6 sees 7, x7 sees 8, and x8 trips the cap
     exactly as in the single-routine reading. *)
  p "cross-routine: x7 stays virtual" (known_virtual o_b c.xs.(6));
  p "cross-routine: x8 materialized by the fan-in cap" (known_non_virtual o_b c.xs.(7));
  p "cross-routine: x9 and x10 virtual" (known_virtual o_b c.xs.(8) && known_virtual o_b c.xs.(9));
  (* gh-ocannl-610 acceptance: routine B executes correctly, its kernel declaring parameters for the
     leaves that reach it only through the spliced cross-routine computation. *)
  let got = execute ~name:"vcf_xchain_b" o_b ~seed:(chain_seed c) ~read:[ c.out ] in
  p "cross-routine: executed values match the reference" (same got [ expected_out ]);
  (* Review round 3: a routine that UPDATES an inherited virtual node must not lose the stored
     prefix behind the update's excluded self-read — the inherited component reads union with the
     local setter reads. Routine B': x5 += w6 (self-update of the inherited virtual), then three
     fresh links; x5's fan-in is {w6} ∪ {x0, w1..w5} = 7, so the second fresh link (fan-in 9) trips
     the cap while the first (fan-in 8) stays virtual. *)
  let c2 = build_chain ~first_id:3300 () in
  let out_a2 = c2.mk "out_a2" in
  let llc_a2 =
    let s = sym () in
    List.reduce_exn ~f:seq
      (List.take c2.links split
      @ [ loop_n s dim (set out_a2 [| iter s |] (get c2.xs.(split - 1) [| iter s |])) ])
  in
  let x5 = c2.xs.(split - 1) in
  let upd =
    let s = sym () in
    loop_n s dim (set x5 [| iter s |] (add (get x5 [| iter s |]) (get c2.ws.(5) [| iter s |])))
  in
  let link6 =
    let s = sym () in
    loop_n s dim
      (set c2.xs.(5) [| iter s |] (add (get x5 [| iter s |]) (get c2.ws.(6) [| iter s |])))
  in
  let link7 =
    let s = sym () in
    loop_n s dim
      (set c2.xs.(6) [| iter s |] (add (get c2.xs.(5) [| iter s |]) (get c2.ws.(7) [| iter s |])))
  in
  let link8 =
    let s = sym () in
    loop_n s dim
      (set c2.xs.(7) [| iter s |] (add (get c2.xs.(6) [| iter s |]) (get c2.ws.(8) [| iter s |])))
  in
  let consumer2 =
    let s = sym () in
    loop_n s dim (set c2.out [| iter s |] (get c2.xs.(7) [| iter s |]))
  in
  let ctx2 = LL.empty_optimize_ctx () in
  let _, o_a2_next =
    optimize_chain
      ~requests:(stored out_a2 @ chain_inputs ~links:split c2)
      ctx2 ~name:"vcf_xupd_a" llc_a2
  in
  let o_b2 =
    optimize_in
      ~requests:(stored c2.out @ chain_inputs ~links:9 c2)
      o_a2_next ~name:"vcf_xupd_b"
      (List.reduce_exn ~f:seq [ upd; link6; link7; link8; consumer2 ])
  in
  p "cross-routine update: x6 stays virtual (fan-in 8, prefix counted through the update)"
    (known_virtual o_b2 c2.xs.(5));
  p "cross-routine update: x7 materialized by the fan-in cap" (known_non_virtual o_b2 c2.xs.(6));
  p "cross-routine update: x8 virtual past the reset" (known_virtual o_b2 c2.xs.(7))
(* Review round 4 note: [reads_of_proc] skips dead loops ([to_ < from_]) for parity with
   [trace_node_facts] — a dead body replays zero times. No boundary pin: the posited scenario (an
   earlier routine committing a Virtual whose stored computation holds a dead-loop setter) is not
   reachable through the pipeline — a zero-initialized node whose only setter is dead never
   virtualizes (it reaches later routines as an undecided read-only node and materializes by the
   read-only rule), so no stored computation with a dead loop exists to over-charge. *)

(* === Phase 4: a routine that optimizes to nothing (gh-ocannl-611) === *)

let phase4 () =
  let c = build_chain ~first_id:3400 () in
  let split = 5 in
  (* No copy-out: routine A is deferral-only — every target virtualizes and nothing remains. *)
  let llc_a = List.reduce_exn ~f:seq (List.take c.links split) in
  let llc_b = List.reduce_exn ~f:seq (List.drop c.links split @ [ c.consumer ]) in
  let ctx = LL.empty_optimize_ctx () in
  let o_a, ctx =
    optimize_chain ~requests:(chain_inputs ~links:split c) ctx ~name:"vcf_allvirt_a" llc_a
  in
  p "all-virtual: routine A optimizes to an empty schedule"
    (match o_a.LL.llc with LL.Noop -> true | _ -> false);
  (* Review round 1 (P2): the interface must match the empty schedule — the deferred computations'
     leaves are not phantom inputs of a routine that reads nothing. *)
  p "all-virtual: the empty schedule has an empty interface"
    (let (ins, outs), merge = LL.input_and_output_nodes (Ll_test.sealed o_a) in
     Set.is_empty ins && Set.is_empty outs && Option.is_none merge);
  p_alli "all-virtual: x1..x5 committed virtual" (Array.to_list c.xs) ~f:(fun k tn ->
      k >= split || known_virtual o_a tn);
  p "all-virtual: the deferred computations persist in the lineage"
    (Map.mem ctx.LL.computations c.xs.(split - 1));
  (* The empty routine must remain compilable and runnable end to end. *)
  let ctx_a = run ~name:"vcf_allvirt_a" o_a ~seed:[] in
  p "all-virtual: routine A compiles and runs as a no-op" true;
  let o_b =
    optimize_in ~requests:(chain_requests c) (linked_state ctx_a o_a) ~name:"vcf_allvirt_b" llc_b
  in
  p "all-virtual: fan-in decisions unchanged in routine B (x8 trips the cap)"
    (known_virtual o_b c.xs.(6) && known_non_virtual o_b c.xs.(7) && known_virtual o_b c.xs.(8));
  (let (ins, _), _ = LL.input_and_output_nodes (Ll_test.sealed o_b) in
   p_all "all-virtual: routine B declares the spliced leaves as inputs" (c.x0 :: Array.to_list c.ws)
     ~f:(Set.mem ins));
  let got = execute ~name:"vcf_allvirt_b" o_b ~seed:(chain_seed c) ~read:[ c.out ] in
  p "all-virtual: executed values match the reference" (same got [ expected_out ])

(* === Phase 5: spliced reads vs the consumer's own writes (review round 1) === *)

let phase5 () =
  (* P1: a spliced read PRECEDING the routine's own write of an already-traced node must flip it to
     read_before_write — the raw analysis alone sees only the write, concludes the node is
     output-only, and the incoming value would read as ignorable. Routine A defers v := ell + 100;
     routine B consumes v (splicing the ell read) and THEN overwrites ell. *)
  let mk = node_factory ~first_id:3500 ~dims:[| dim |] () in
  let ell = mk "ell" in
  let v = mk "v" and out = mk "vout" in
  let ctx = LL.empty_optimize_ctx () in
  let llc_a =
    let s = sym () in
    loop_n s dim (set v [| iter s |] (add (get ell [| iter s |]) (c 100.)))
  in
  let o_a, o_a_next = optimize_chain ~requests:(stored ell) ctx ~name:"vcf_prewrite_a" llc_a in
  p "pre-write splice: routine A defers v" (known_virtual o_a v);
  let llc_b =
    let s = sym () and s2 = sym () in
    seq
      (loop_n s dim (set out [| iter s |] (get v [| iter s |])))
      (loop_n s2 dim (set ell [| iter s2 |] (ramp 1000. s2)))
  in
  let o_b = optimize_in ~requests:(stored ell @ stored out) o_a_next ~name:"vcf_prewrite_b" llc_b in
  p "pre-write splice: ell flips to read_before_write" (read_before_write o_b ell);
  p "pre-write splice: ell is an input of routine B"
    (let (ins, _), _ = LL.input_and_output_nodes (Ll_test.sealed o_b) in
     Set.mem ins ell);
  let ell_old = Array.init dim ~f:(fun i -> 1. +. Float.of_int i) in
  let got =
    execute ~name:"vcf_prewrite_b" o_b ~seed:[ (ell, ell_old); (out, blank dim) ] ~read:[ out; ell ]
  in
  p "pre-write splice: out sees the incoming ell, ell holds the overwrite"
    (same got
       [
         Array.map ell_old ~f:(fun x -> x +. 100.);
         Array.init dim ~f:(fun i -> 1000. +. Float.of_int i);
       ]);
  (* P1: a stored computation reading the merge buffer must not be consumed by a LATER routine —
     merge-buffer contents are transient to the transfer-receiving routine, so the deferral would
     change which transfer the read observes. The splice raises instead of emitting an undeclared
     merge parameter. *)
  let msrc = mk "msrc" in
  let mv = mk "mv" and mout = mk "mout" in
  let ctx2 = LL.empty_optimize_ctx () in
  let llc_ma =
    let s = sym () in
    loop_n s dim
      (set mv [| iter s |] (LL.Get_merge_buffer (msrc, Idx.Index_vec.singleton (iter s))))
  in
  let o_ma, ctx2 = optimize_chain ~requests:(stored msrc) ctx2 ~name:"vcf_merge_a" llc_ma in
  p "merge splice: routine A defers the merge-reading node" (known_virtual o_ma mv);
  p "merge splice: the deferred-away merge declaration is dropped from routine A"
    (Option.is_none o_ma.LL.merge_node);
  let llc_mb =
    let s = sym () in
    loop_n s dim (set mout [| iter s |] (get mv [| iter s |]))
  in
  let rejected =
    try
      ignore (optimize_in ~requests:(stored mout) ctx2 ~name:"vcf_merge_b" llc_mb : LL.optimized);
      false
    with Utils.User_error msg -> String.is_substring msg ~substring:"merge buffer"
  in
  p "merge splice: consuming it in a later routine is rejected" rejected;
  (* Review round 2, P1: the consumer declaring the SAME merge source does not rescue the splice —
     the deferred read would observe the consumer's transfer, not the one it was written against.
     Detection is at consumption time (an entry-time snapshot in [virtual_llc]), because in the
     final code this case is indistinguishable from legitimate same-routine inlining of a declared
     merge read. *)
  let mout2 = mk "mout2" in
  let llc_mb2 =
    let s = sym () in
    loop_n s dim
      (set mout2
         [| iter s |]
         (add (get mv [| iter s |]) (LL.Get_merge_buffer (msrc, Idx.Index_vec.singleton (iter s)))))
  in
  let rejected2 =
    try
      ignore (optimize_in ~requests:(stored mout2) ctx2 ~name:"vcf_merge_b2" llc_mb2 : LL.optimized);
      false
    with Utils.User_error msg -> String.is_substring msg ~substring:"merge buffer"
  in
  p "merge splice: same-source consumer is rejected too" rejected2;
  (* Review round 5, P2: a legitimate same-routine merge read that survives optimization must not
     mint an ordinary traced entry for its SOURCE — the merge buffer is the parameter, and a phantom
     source entry would double the transfer buffer's allocation. *)
  let msrc3 = mk "msrc3" in
  let mtar = mk "mtar" in
  let ctx7 = LL.empty_optimize_ctx () in
  let llc_m3 =
    let s = sym () in
    loop_n s dim
      (set mtar [| iter s |] (LL.Get_merge_buffer (msrc3, Idx.Index_vec.singleton (iter s))))
  in
  let o_m3 =
    optimize_in ~requests:(stored msrc3 @ stored mtar) ctx7 ~name:"vcf_merge_self" llc_m3
  in
  p "same-routine merge read: source is the merge param, not an ordinary entry"
    ((match o_m3.LL.merge_node with Some m -> Tn.equal m msrc3 | None -> false)
    && not (Map.mem o_m3.LL.traced_store msrc3));
  (* Review round 2, P1: a write covering only SOME cells does not cover a later spliced read —
     coverage is per-cell and guard-aware, decided by [reads_covered_query] over the final code, not
     by syntactic write-before-read order. Routine B writes ell2[0] only, then consumes v2 = ell2 +
     100 at an OFFSET position (out2[i] = v2[i+1]): the spliced reads touch cells the write never
     covers, so ell2 must stay a routine input. The offset also keeps the read off the enclosing
     write's index position, so this case does not depend on how the [rmw_exempt] copy-position
     reads are judged — that split is gh-ocannl-618's, pinned in splice_semantics.ml (raw side) and
     by the same-position splice below (round 6). *)
  let ell2 = mk "ell2" in
  let v2 = mk "v2" and out2 = mk "pout" in
  let ctx3 = LL.empty_optimize_ctx () in
  let llc_a3 =
    let s = sym () in
    loop_n s dim (set v2 [| iter s |] (add (get ell2 [| iter s |]) (c 100.)))
  in
  let o_a3, o_a3_next = optimize_chain ~requests:(stored ell2) ctx3 ~name:"vcf_partial_a" llc_a3 in
  p "partial-write splice: routine A defers v2" (known_virtual o_a3 v2);
  let llc_b3 =
    let s = sym () in
    seq
      (set ell2 [| fixed 0 |] (c 5000.))
      (loop_n s (dim - 1) (set out2 [| iter s |] (get v2 [| aff [ (1, s) ] 1 |])))
  in
  let o_b3 =
    optimize_in ~requests:(stored ell2 @ stored out2) o_a3_next ~name:"vcf_partial_b" llc_b3
  in
  p "partial-write splice: ell2 stays read_before_write (per-cell coverage)"
    (read_before_write o_b3 ell2);
  p "partial-write splice: ell2 is an input of routine B"
    (let (ins, _), _ = LL.input_and_output_nodes (Ll_test.sealed o_b3) in
     Set.mem ins ell2);
  let ell2_old = Array.init dim ~f:(fun i -> 1. +. Float.of_int i) in
  let got3 =
    execute ~name:"vcf_partial_b" o_b3 ~seed:[ (ell2, ell2_old); (out2, blank dim) ] ~read:[ out2 ]
  in
  (* out2[i] = ell2[i+1] + 100 for i in 0..2 (incoming cells — the write touched only cell 0);
     out2[3] keeps the sentinel, no writer covers it. *)
  let expected3 =
    Array.init dim ~f:(fun i -> if i < dim - 1 then ell2_old.(i + 1) +. 100. else sentinel)
  in
  p "partial-write splice: uncovered cells read the incoming values" (same got3 [ expected3 ]);
  (* Review round 3, P1: a DEAD loop's write must not supply coverage — the raw side drops dead
     accesses ([drop_dead_loop_accesses]) and the reconcile walk now mirrors it: a dead write does
     not enter the first-write tracking and dead accesses are filtered from the coverage query.
     Routine B: a dead full write of ell3, then the spliced read, then a live write. *)
  let ell3 = mk "ell3" in
  let v3 = mk "v3" and out3 = mk "dout" in
  let ctx4 = LL.empty_optimize_ctx () in
  let llc_a4 =
    let s = sym () in
    loop_n s dim (set v3 [| iter s |] (add (get ell3 [| iter s |]) (c 100.)))
  in
  let o_a4, o_a4_next = optimize_chain ~requests:(stored ell3) ctx4 ~name:"vcf_dead_a" llc_a4 in
  p "dead-write splice: routine A defers v3" (known_virtual o_a4 v3);
  (* ghost/ghost2 are mentioned ONLY inside a dead loop: since round 13 drops dead loops at
     virtualization, nothing about them survives — no registry entry, no parameter, no interface
     presence (rounds 4 and 13). *)
  let ghost = mk "ghost" in
  let ghost2 = mk "ghost2" in
  let llc_b4 =
    let s0 = sym () and s = sym () and s2 = sym () and s4 = sym () in
    List.reduce_exn ~f:seq
      [
        loop ~upto:(-1) s0 (set ell3 [| iter s0 |] (c 9.));
        loop ~upto:(-1) s4 (set ghost [| iter s4 |] (get ghost2 [| iter s4 |]));
        loop_n s dim (set out3 [| iter s |] (get v3 [| iter s |]));
        loop_n s2 dim (set ell3 [| iter s2 |] (ramp 2000. s2));
      ]
  in
  let o_b4 =
    optimize_in
      ~requests:(List.concat_map [ ell3; ghost; ghost2; out3 ] ~f:stored)
      o_a4_next ~name:"vcf_dead_b" llc_b4
  in
  p "dead-write splice: ell3 is read-before-write (a dead write supplies no coverage)"
    (read_before_write o_b4 ell3);
  p "dead-only mention: dead code is dropped wholesale, nothing registered"
    ((not (Map.mem o_b4.LL.traced_store ghost))
    && (not (Map.mem o_b4.LL.traced_store ghost2))
    &&
    let (ins, outs), _ = LL.input_and_output_nodes (Ll_test.sealed o_b4) in
    (not (Set.mem outs ghost)) && not (Set.mem ins ghost2));
  let ell3_old = Array.init dim ~f:(fun i -> 7. +. Float.of_int i) in
  let got4 =
    execute ~name:"vcf_dead_b" o_b4
      ~seed:[ (ell3, ell3_old); (out3, blank dim) ]
      ~read:[ out3; ell3 ]
  in
  p "dead-write splice: out sees incoming ell3, ell3 holds the live overwrite"
    (same got4
       [
         Array.map ell3_old ~f:(fun x -> x +. 100.);
         Array.init dim ~f:(fun i -> 2000. +. Float.of_int i);
       ]);
  (* Review round 3, P2: a projection's discarded operand is never rendered — a merge read inside it
     must not taint the deferred computation, and its ordinary reads must not become phantom
     parameters. v5 := Arg2(msrc.merge + extra, ell5): the whole first operand is discarded, so
     consuming v5 in a later routine is legal and computes the second operand. *)
  let ell5 = mk "ell5" in
  let extra = mk "extra" in
  let v5 = mk "v5" and out5 = mk "aout" in
  let ctx5 = LL.empty_optimize_ctx () in
  let llc_a5 =
    let s = sym () in
    loop_n s dim
      (set v5
         [| iter s |]
         (binop Ir.Ops.Arg2
            (add
               (LL.Get_merge_buffer (msrc, Idx.Index_vec.singleton (iter s)))
               (get extra [| iter s |]))
            (get ell5 [| iter s |])))
  in
  let o_a5, o_a5_next =
    optimize_chain
      ~requests:(List.concat_map [ msrc; extra; ell5 ] ~f:stored)
      ctx5 ~name:"vcf_proj_a" llc_a5
  in
  p "discarded operand: routine A defers v5" (known_virtual o_a5 v5);
  let llc_b5 =
    let s = sym () in
    loop_n s dim (set out5 [| iter s |] (get v5 [| iter s |]))
  in
  let o_b5 = optimize_in ~requests:(stored out5) o_a5_next ~name:"vcf_proj_b" llc_b5 in
  p "discarded operand: no phantom input from the discarded read"
    (let (ins, _), _ = LL.input_and_output_nodes (Ll_test.sealed o_b5) in
     (not (Set.mem ins extra)) && Set.mem ins ell5);
  let ell5_vals = Array.init dim ~f:(fun i -> 40. +. Float.of_int i) in
  let got5 =
    execute ~name:"vcf_proj_b" o_b5 ~seed:[ (ell5, ell5_vals); (out5, blank dim) ] ~read:[ out5 ]
  in
  p "discarded operand: executed values are the projected operand's" (same got5 [ ell5_vals ]);
  (* Review round 4, P1: a write under an [If] guard is never a DEFINITE write — when the guard is
     false at runtime the entry value is still required, so a guarded full write must not suppress
     the input flag of a later spliced read (the coverage query's guards-taken contract is for
     placement decisions, not the interface: guarded writes are pre-filtered). Both branches execute
     below; the offset read keeps the splice off the rmw_exempt position. *)
  let flag = mk ~dims:[| 1 |] "flag" in
  let ell7 = mk "ell7" in
  let v7 = mk "v7" and out7 = mk "gout" in
  let ctx6 = LL.empty_optimize_ctx () in
  let llc_a6 =
    let s = sym () in
    loop_n s dim (set v7 [| iter s |] (add (get ell7 [| iter s |]) (c 100.)))
  in
  let o_a6, o_a6_next = optimize_chain ~requests:(stored ell7) ctx6 ~name:"vcf_guard_a" llc_a6 in
  p "guarded-write splice: routine A defers v7" (known_virtual o_a6 v7);
  let llc_b6 =
    let sg = sym () and s = sym () in
    seq
      (LL.If
         {
           cond = (get flag [| fixed 0 |], single);
           body = loop_n sg dim (set ell7 [| iter sg |] (c 999.));
         })
      (loop_n s (dim - 1) (set out7 [| iter s |] (get v7 [| aff [ (1, s) ] 1 |])))
  in
  let o_b6 =
    optimize_in
      ~requests:(List.concat_map [ flag; ell7; out7 ] ~f:stored)
      o_a6_next ~name:"vcf_guard_b" llc_b6
  in
  p "guarded-write splice: ell7 stays read_before_write (guarded write is not definite)"
    (read_before_write o_b6 ell7);
  p "guarded-write splice: ell7 is an input of routine B"
    (let (ins, _), _ = LL.input_and_output_nodes (Ll_test.sealed o_b6) in
     Set.mem ins ell7);
  let ell7_old = Array.init dim ~f:(fun i -> 3. +. Float.of_int i) in
  let got_false =
    execute ~name:"vcf_guard_b" o_b6
      ~seed:[ (flag, [| 0. |]); (ell7, ell7_old); (out7, blank dim) ]
      ~read:[ out7; ell7 ]
  in
  p "guarded-write splice, false branch: the entry values are observed"
    (same got_false
       [
         Array.init dim ~f:(fun i -> if i < dim - 1 then ell7_old.(i + 1) +. 100. else sentinel);
         ell7_old;
       ]);
  let got_true =
    execute ~name:"vcf_guard_b_taken" o_b6
      ~seed:[ (flag, [| 1. |]); (ell7, ell7_old); (out7, blank dim) ]
      ~read:[ out7; ell7 ]
  in
  p "guarded-write splice, true branch: the overwrite is observed"
    (same got_true
       [
         Array.init dim ~f:(fun i -> if i < dim - 1 then 1099. else sentinel);
         Array.create ~len:dim 999.;
       ]);
  (* Review round 6, P1: a same-position spliced read is a genuine read-modify-write — the
     multiplicity analyses exempt it ([rmw_exempt]) but the INTERFACE must not: after a partial
     write, ell9[i] = v9[i] splices to ell9[i] = ell9[i] + 100, and the cells the partial write
     missed require their incoming values. *)
  let ell9 = mk "ell9" in
  let v9 = mk "v9" in
  let ctx8 = LL.empty_optimize_ctx () in
  let llc_a8 =
    let s = sym () in
    loop_n s dim (set v9 [| iter s |] (add (get ell9 [| iter s |]) (c 100.)))
  in
  let o_a8, o_a8_next = optimize_chain ~requests:(stored ell9) ctx8 ~name:"vcf_rmw_a" llc_a8 in
  p "same-position splice: routine A defers v9" (known_virtual o_a8 v9);
  let llc_b8 =
    let s = sym () in
    seq
      (set ell9 [| fixed 0 |] (c 5000.))
      (loop_n s dim (set ell9 [| iter s |] (get v9 [| iter s |])))
  in
  let o_b8 = optimize_in ~requests:(stored ell9) o_a8_next ~name:"vcf_rmw_b" llc_b8 in
  p "same-position splice: ell9 is read-before-write (rmw is not exempt from the interface)"
    (read_before_write o_b8 ell9);
  let ell9_old = Array.init dim ~f:(fun i -> 5. +. Float.of_int i) in
  let got8 = execute ~name:"vcf_rmw_b" o_b8 ~seed:[ (ell9, ell9_old) ] ~read:[ ell9 ] in
  p "same-position splice: updated in place over the incoming values"
    (same got8 [ Array.init dim ~f:(fun i -> if i = 0 then 5100. else ell9_old.(i) +. 100.) ]);
  (* Review round 6, P2: a shared-loop stored body carries SIBLING setters that inlining filters out
     — a sibling's merge read must not taint the candidate. Routine A's one loop computes both sib
     (materialized, from the merge buffer) and v10 (virtual, from ell10). *)
  let msrc4 = mk "msrc4" in
  let sib = mk "sib" in
  let ell10 = mk "ell10" in
  let v10 = mk "v10" and out10 = mk "shout" in
  let ctx9 = LL.empty_optimize_ctx () in
  let llc_a9 =
    let s = sym () in
    loop_n s dim
      (seq
         (set sib [| iter s |] (LL.Get_merge_buffer (msrc4, Idx.Index_vec.singleton (iter s))))
         (set v10 [| iter s |] (add (get ell10 [| iter s |]) (c 100.))))
  in
  let o_a9, o_a9_next =
    optimize_chain
      ~requests:(List.concat_map [ msrc4; sib; ell10 ] ~f:stored)
      ctx9 ~name:"vcf_shared_a" llc_a9
  in
  p "sibling merge: v10 stays virtual in the shared loop" (known_virtual o_a9 v10);
  let llc_b9 =
    let s = sym () in
    loop_n s dim (set out10 [| iter s |] (get v10 [| iter s |]))
  in
  let o_b9 = optimize_in ~requests:(stored out10) o_a9_next ~name:"vcf_shared_b" llc_b9 in
  let ell10_vals = Array.init dim ~f:(fun i -> 60. +. Float.of_int i) in
  let got9 =
    execute ~name:"vcf_shared_b" o_b9
      ~seed:[ (ell10, ell10_vals); (out10, blank dim) ]
      ~read:[ out10 ]
  in
  p "sibling merge: consuming v10 is legal, only its own setter's reads splice"
    (same got9 [ Array.map ell10_vals ~f:(fun x -> x +. 100.) ]);
  (* Review round 7, P1: consumption through an UPDATE of the inherited virtual (the consumer has a
     local assignment to it) still records the spliced leaf reads — the strictness key is what the
     inlined bodies read, not whether the consumed node lacks local setters. *)
  let ell12 = mk "ell12" in
  let d12 = mk "d12" in
  let v12 = mk "v12" and out12 = mk "uout" in
  let ctx10 = LL.empty_optimize_ctx () in
  let llc_a10 =
    let s = sym () in
    loop_n s dim (set v12 [| iter s |] (add (get ell12 [| iter s |]) (c 100.)))
  in
  let o_a10, o_a10_next = optimize_chain ~requests:(stored ell12) ctx10 ~name:"vcf_upd_a" llc_a10 in
  p "update splice: routine A defers v12" (known_virtual o_a10 v12);
  let llc_b10 =
    let s = sym () and s2 = sym () and s3 = sym () in
    List.reduce_exn ~f:seq
      [
        loop_n s dim (set v12 [| iter s |] (add (get v12 [| iter s |]) (get d12 [| iter s |])));
        loop_n s2 dim (set out12 [| iter s2 |] (get v12 [| iter s2 |]));
        loop_n s3 dim (set ell12 [| iter s3 |] (ramp 3000. s3));
      ]
  in
  let o_b10 =
    optimize_in
      ~requests:(List.concat_map [ ell12; d12; out12 ] ~f:stored)
      o_a10_next ~name:"vcf_upd_b" llc_b10
  in
  p "update splice: ell12 is read-before-write despite the local v12 assignment"
    (read_before_write o_b10 ell12);
  let ell12_old = Array.init dim ~f:(fun i -> 9. +. Float.of_int i) in
  let d12_vals = Array.init dim ~f:(fun i -> 0.5 +. Float.of_int i) in
  let got10 =
    execute ~name:"vcf_upd_b" o_b10
      ~seed:[ (ell12, ell12_old); (d12, d12_vals); (out12, blank dim) ]
      ~read:[ out12; ell12 ]
  in
  p "update splice: out sees the pre-overwrite leaf through the updated computation"
    (same got10
       [
         Array.init dim ~f:(fun i -> ell12_old.(i) +. 100. +. d12_vals.(i));
         Array.init dim ~f:(fun i -> 3000. +. Float.of_int i);
       ]);
  (* Review round 7, P1: strictness is PER SPLICED NODE — a routine that consumes an inherited
     computation must not re-judge its unrelated raw reads. ew is written then read inside ONE [If]
     body (guards-taken coverage: the false branch performs neither access), so it must stay off the
     interface even though the routine splices v13 elsewhere. *)
  let gflag = mk ~dims:[| 1 |] "gflag" in
  let ew = mk "ew" in
  let ell13 = mk "ell13" in
  let v13 = mk "v13" and out13 = mk "ewout" and out14 = mk "vout14" in
  let ctx11 = LL.empty_optimize_ctx () in
  let llc_a11 =
    let s = sym () in
    loop_n s dim (set v13 [| iter s |] (add (get ell13 [| iter s |]) (c 100.)))
  in
  let o_a11, o_a11_next = optimize_chain ~requests:(stored ell13) ctx11 ~name:"vcf_raw_a" llc_a11 in
  p "raw-read isolation: routine A defers v13" (known_virtual o_a11 v13);
  let llc_b11 =
    let sg = sym () and sh = sym () and s = sym () in
    seq
      (LL.If
         {
           cond = (get gflag [| fixed 0 |], single);
           body =
             seq
               (loop_n sg dim (set ew [| iter sg |] (c 7.)))
               (loop_n sh dim (set out13 [| iter sh |] (get ew [| iter sh |])));
         })
      (loop_n s dim (set out14 [| iter s |] (get v13 [| iter s |])))
  in
  let o_b11 =
    optimize_in
      ~requests:(List.concat_map [ gflag; ew; ell13; out13; out14 ] ~f:stored)
      o_a11_next ~name:"vcf_raw_b" llc_b11
  in
  p "raw-read isolation: ew keeps its raw guards-taken verdict (not an input)"
    ((not (read_before_write o_b11 ew))
    && (not (Set.mem o_b11.LL.spliced_rbw ew))
    &&
    let (ins, _), _ = LL.input_and_output_nodes (Ll_test.sealed o_b11) in
    not (Set.mem ins ew));
  let ell13_vals = Array.init dim ~f:(fun i -> 21. +. Float.of_int i) in
  let got11 =
    execute ~name:"vcf_raw_b" o_b11
      ~seed:
        [
          (gflag, [| 1. |]);
          (ell13, ell13_vals);
          (ew, blank dim);
          (out13, blank dim);
          (out14, blank dim);
        ]
      ~read:[ out13; out14 ]
  in
  p "raw-read isolation: executed values match on the taken branch"
    (same got11 [ Array.create ~len:dim 7.; Array.map ell13_vals ~f:(fun x -> x +. 100.) ]);
  (* Review round 8, P2: a discarded projection operand inside an INHERITED computation must not
     mark its node as spliced — extra3 reaches routine B only through Arg2's dead first operand, so
     B's own raw guarded-write-then-read of extra3 keeps its raw guards-taken verdict. *)
  let extra3 = mk "extra3" in
  let ell14 = mk "ell14" in
  let v14 = mk "v14" and out16 = mk "pjout" and out17 = mk "pjout2" in
  let ctx12 = LL.empty_optimize_ctx () in
  let llc_a12 =
    let s = sym () in
    loop_n s dim
      (set v14 [| iter s |] (binop Ir.Ops.Arg2 (get extra3 [| iter s |]) (get ell14 [| iter s |])))
  in
  let o_a12, o_a12_next =
    optimize_chain ~requests:(stored extra3 @ stored ell14) ctx12 ~name:"vcf_proj2_a" llc_a12
  in
  p "discarded-splice: routine A defers v14" (known_virtual o_a12 v14);
  let llc_b12 =
    let sg = sym () and sh = sym () and s = sym () in
    seq
      (LL.If
         {
           cond = (get gflag [| fixed 0 |], single);
           body =
             seq
               (loop_n sg dim (set extra3 [| iter sg |] (c 3.)))
               (loop_n sh dim (set out16 [| iter sh |] (get extra3 [| iter sh |])));
         })
      (loop_n s dim (set out17 [| iter s |] (get v14 [| iter s |])))
  in
  let o_b12 =
    optimize_in
      ~requests:(List.concat_map [ gflag; ell14; out16; out17 ] ~f:stored)
      o_a12_next ~name:"vcf_proj2_b" llc_b12
  in
  p "discarded-splice: extra3 keeps its raw verdict (discarded operand did not splice it)"
    ((not (read_before_write o_b12 extra3)) && not (Set.mem o_b12.LL.spliced_rbw extra3));
  let ell14_vals = Array.init dim ~f:(fun i -> 33. +. Float.of_int i) in
  let got12 =
    execute ~name:"vcf_proj2_b" o_b12
      ~seed:
        [
          (gflag, [| 1. |]);
          (ell14, ell14_vals);
          (extra3, blank dim);
          (out16, blank dim);
          (out17, blank dim);
        ]
      ~read:[ out16; out17 ]
  in
  p "discarded-splice: executed values are the projected operand's"
    (same got12 [ Array.create ~len:dim 3.; ell14_vals ]);
  (* Review round 8, P2: a guarded write DOMINATING the spliced read supplies coverage — inside one
     [If] body the write precedes the consume, so the false path performs neither access and no
     entry value is required. Contrast vcf_guard above, where the read sits OUTSIDE the guard. *)
  let leaf15 = mk "leaf15" in
  let v15 = mk "v15" and out18 = mk "dgout" in
  let ctx13 = LL.empty_optimize_ctx () in
  let llc_a13 =
    let s = sym () in
    loop_n s dim (set v15 [| iter s |] (add (get leaf15 [| iter s |]) (c 100.)))
  in
  let o_a13, o_a13_next =
    optimize_chain ~requests:(stored leaf15) ctx13 ~name:"vcf_domg_a" llc_a13
  in
  p "dominated-guard splice: routine A defers v15" (known_virtual o_a13 v15);
  let llc_b13 =
    let sg = sym () and sh = sym () in
    LL.If
      {
        cond = (get gflag [| fixed 0 |], single);
        body =
          seq
            (loop_n sg dim (set leaf15 [| iter sg |] (ramp 500. sg)))
            (loop_n sh dim (set out18 [| iter sh |] (get v15 [| iter sh |])));
      }
  in
  let o_b13 =
    optimize_in
      ~requests:(List.concat_map [ gflag; leaf15; out18 ] ~f:stored)
      o_a13_next ~name:"vcf_domg_b" llc_b13
  in
  p "dominated-guard splice: the same-guard write covers, leaf15 is not an input"
    ((not (read_before_write o_b13 leaf15))
    && (not (Set.mem o_b13.LL.spliced_rbw leaf15))
    &&
    let (ins, _), _ = LL.input_and_output_nodes (Ll_test.sealed o_b13) in
    not (Set.mem ins leaf15));
  let got13 =
    execute ~name:"vcf_domg_b" o_b13
      ~seed:[ (gflag, [| 1. |]); (leaf15, blank dim); (out18, blank dim) ]
      ~read:[ out18; leaf15 ]
  in
  p "dominated-guard splice: taken branch writes then consumes"
    (same got13
       [
         Array.init dim ~f:(fun i -> 600. +. Float.of_int i);
         Array.init dim ~f:(fun i -> 500. +. Float.of_int i);
       ]);
  (* Review round 9, P2: the CONSUMER's own projection around an inherited virtual — the discarded
     operand is never evaluated, so a merge-tainted deferred node there must not reject the routine.
     virtual_llc collapses Arg1/Arg2 to the selected operand (mirroring simplify), so the discarded
     inline is never attempted; mv is the merge-tainted deferred node from the merge-splice pins
     above, on the same lineage. *)
  let ell16 = mk "ell16" in
  let out19 = mk "prjout3" in
  let llc_b14 =
    let s = sym () in
    loop_n s dim
      (set out19 [| iter s |] (binop Ir.Ops.Arg2 (get mv [| iter s |]) (get ell16 [| iter s |])))
  in
  let o_b14 =
    optimize_in ~requests:(stored ell16 @ stored out19) ctx2 ~name:"vcf_proj3_b" llc_b14
  in
  let ell16_vals = Array.init dim ~f:(fun i -> 71. +. Float.of_int i) in
  let got14 =
    execute ~name:"vcf_proj3_b" o_b14
      ~seed:[ (ell16, ell16_vals); (out19, blank dim) ]
      ~read:[ out19 ]
  in
  p "consumer projection: tainted node in the discarded operand is legal, values project"
    (same got14 [ ell16_vals ]);
  (* Review round 9, P2: a merge read inside a DEAD loop mirrors the raw tracer's dead-body skip —
     it neither validates against the declared merge node nor keeps a declaration alive. The
     routine's live merge read of msrc5 stays the declared node while the dead read of msrc6 is
     ignored. *)
  let msrc5 = mk "msrc5" in
  let msrc6 = mk "msrc6" in
  let mtar2 = mk "mtar2" and mtar3 = mk "mtar3" in
  let ctx14 = LL.empty_optimize_ctx () in
  let llc_m5 =
    let s = sym () and sd = sym () in
    seq
      (loop_n s dim
         (set mtar2 [| iter s |] (LL.Get_merge_buffer (msrc5, Idx.Index_vec.singleton (iter s)))))
      (loop ~upto:(-1) sd
         (set mtar3 [| iter sd |] (LL.Get_merge_buffer (msrc6, Idx.Index_vec.singleton (iter sd)))))
  in
  let o_m5 =
    optimize_in
      ~requests:(List.concat_map [ msrc5; msrc6; mtar2; mtar3 ] ~f:stored)
      ctx14 ~name:"vcf_merge_dead" llc_m5
  in
  p "dead merge read: ignored, the live declaration stands"
    (match o_m5.LL.merge_node with Some m -> Tn.equal m msrc5 | None -> false);
  (* Review round 10, P2: a merge read only inside a DEAD loop of a stored computation must not
     taint it — the dead component replays zero times when inlined, mirroring the raw tracer. *)
  let msrc7 = mk "msrc7" in
  let ell17 = mk "ell17" in
  let v16 = mk "v16" and out20 = mk "dtout" in
  let ctx15 = LL.empty_optimize_ctx () in
  let lv16 = mk "lv16" in
  let id16 = LL.get_scope lv16 in
  let llc_a15 =
    let s = sym () and sd = sym () in
    (* The dead merge read lives inside the setter's scope body — a dead sub-loop around a
       [Set_local] — so v16 keeps one consistent setter and stays a virtualization candidate. *)
    loop_n s dim
      (set v16
         [| iter s |]
         (LL.Local_scope
            {
              id = id16;
              body =
                seq
                  (loop ~upto:(-1) sd
                     (LL.Set_local
                        (id16, LL.Get_merge_buffer (msrc7, Idx.Index_vec.singleton (iter sd)))))
                  (LL.Set_local (id16, add (get ell17 [| iter s |]) (c 100.)));
              orig_indices = Idx.Index_vec.singleton (iter s);
              mint = LL.Inlined_computation;
            }))
  in
  let o_a15, o_a15_next =
    optimize_chain
      ~requests:(inlined lv16 @ stored msrc7 @ stored ell17)
      ctx15 ~name:"vcf_dtaint_a" llc_a15
  in
  p "dead-taint: routine A defers v16" (known_virtual o_a15 v16);
  let llc_b15 =
    let s = sym () in
    loop_n s dim (set out20 [| iter s |] (get v16 [| iter s |]))
  in
  let o_b15 = optimize_in ~requests:(stored out20) o_a15_next ~name:"vcf_dtaint_b" llc_b15 in
  let ell17_vals = Array.init dim ~f:(fun i -> 84. +. Float.of_int i) in
  let got15 =
    execute ~name:"vcf_dtaint_b" o_b15
      ~seed:[ (ell17, ell17_vals); (out20, blank dim) ]
      ~read:[ out20 ]
  in
  p "dead-taint: consuming is legal, the live component's values splice"
    (same got15 [ Array.map ell17_vals ~f:(fun x -> x +. 100.) ]);
  (* Review round 11, P2: when an INHERITED computation cannot be inlined at the consumer's read
     site (a lone fixed-cell producer read across a loop trips Non_virtual 13: nothing writes the
     node's other cells, so its fixed position's guard has no proved fallback), the local-producer
     fallback — a materialized Get — is unavailable: the deferring routine already dropped the
     setters, so no routine writes the buffer. The consumer fails actionably instead. *)
  let ell18 = mk "ell18" in
  let v17 = mk "v17" and out21 = mk "flout" in
  let ctx16 = LL.empty_optimize_ctx () in
  let llc_a16 = set v17 [| fixed 0 |] (add (get ell18 [| fixed 0 |]) (c 100.)) in
  let o_a16, o_a16_next =
    optimize_chain ~requests:(stored ell18) ctx16 ~name:"vcf_fail_a" llc_a16
  in
  p "failed-inline: routine A defers v17" (known_virtual o_a16 v17);
  let llc_b16 =
    let s = sym () in
    loop_n s dim (set out21 [| iter s |] (get v17 [| iter s |]))
  in
  let rejected_fail =
    try
      ignore
        (optimize_in ~requests:(stored out21) o_a16_next ~name:"vcf_fail_b" llc_b16 : LL.optimized);
      false
    with Utils.User_error msg -> String.is_substring msg ~substring:"could not be inlined"
  in
  p "failed-inline: consuming at an un-inlinable site fails actionably" rejected_fail;
  (* gh-ocannl-1795: an inherited node written cell by cell is servable at a loop-varying read once
     its components' union covers it -- the consumer splices the guarded replay. Each cell's value
     is distinct ([ell] + 100 + 10k). *)
  let ell_cu = mk "ell_cu" in
  let v_cu = mk "v_cu" and out_cu = mk "cuout" in
  let ctx_cu = LL.empty_optimize_ctx () in
  let llc_a_cu =
    List.reduce_exn ~f:seq
      (List.init dim ~f:(fun k ->
           set v_cu
             [| fixed k |]
             (add (get ell_cu [| fixed k |]) (c (100. +. (10. *. Float.of_int k))))))
  in
  let o_a_cu, o_a_cu_next =
    optimize_chain ~requests:(stored ell_cu) ctx_cu ~name:"vcf_cunion_a" llc_a_cu
  in
  p "inherited cell union: routine A defers v_cu" (known_virtual o_a_cu v_cu);
  let o_b_cu =
    let s = sym () in
    optimize_in ~requests:(stored out_cu) o_a_cu_next ~name:"vcf_cunion_b"
      (loop_n s dim (set out_cu [| iter s |] (get v_cu [| iter s |])))
  in
  let ell_cu_vals = Array.init dim ~f:(fun i -> 70. +. Float.of_int i) in
  let got_cu =
    execute ~name:"vcf_cunion_b" o_b_cu
      ~seed:[ (ell_cu, ell_cu_vals); (out_cu, blank dim) ]
      ~read:[ out_cu ]
  in
  p "inherited cell union: the consumer splices the replay, cell by cell"
    (same got_cu [ Array.mapi ell_cu_vals ~f:(fun k x -> x +. 100. +. (10. *. Float.of_int k)) ]);
  (* ... and an inherited node none of whose components writes the cell read has nothing to replay
     there ([13:call-site-index-mismatch]): with no materialization fallback, the consumer fails
     actionably rather than reading a zero. *)
  let ell_cd = mk "ell_cd" in
  let v_cd = mk "v_cd" and out_cd = mk ~dims:[| 1 |] "cdout" in
  let ctx_cd = LL.empty_optimize_ctx () in
  let o_a_cd, o_a_cd_next =
    optimize_chain ~requests:(stored ell_cd) ctx_cd ~name:"vcf_cdisj_a"
      (seq
         (set v_cd [| fixed 0 |] (add (get ell_cd [| fixed 0 |]) (c 100.)))
         (set v_cd [| fixed 1 |] (add (get ell_cd [| fixed 1 |]) (c 110.))))
  in
  p "inherited all-disjoint: routine A defers v_cd" (known_virtual o_a_cd v_cd);
  p "inherited all-disjoint: consuming a cell no component writes fails actionably"
    (try
       ignore
         (optimize_in ~requests:(stored out_cd) o_a_cd_next ~name:"vcf_cdisj_b"
            (set out_cd [| fixed 0 |] (get v_cd [| fixed 3 |]))
           : LL.optimized);
       false
     with Utils.User_error msg ->
       String.is_substring msg ~substring:"could not be inlined"
       && String.is_substring msg ~substring:"13:call-site-index-mismatch");
  (* Review round 12, P2: an INHERITED node read as a dynamic-gather table — the Get_dynamic path
     never routes through inline_computation, and a dynamic read cannot be served by recomputation;
     pre-fix this died in cleanup's cryptic already-virtual collision. *)
  let ell21 = mk "ell21" in
  let sel = mk ~dims:[| 1 |] "sel" in
  let v18 = mk "v18" and out22 = mk "gdout" in
  let ctx17 = LL.empty_optimize_ctx () in
  let llc_a17 =
    let s = sym () in
    loop_n s dim (set v18 [| iter s |] (add (get ell21 [| iter s |]) (c 100.)))
  in
  let o_a17, o_a17_next = optimize_chain ~requests:(stored ell21) ctx17 ~name:"vcf_gd_a" llc_a17 in
  p "dynamic-table: routine A defers v18" (known_virtual o_a17 v18);
  let llc_b17 =
    let s = sym () in
    loop_n s dim
      (set out22
         [| iter s |]
         (LL.Get_dynamic
            {
              tn = v18;
              idcs = Idx.Index_vec.singleton (fixed 0);
              dyn_axis = 0;
              dyn_value = (get sel [| fixed 0 |], single);
            }))
  in
  let rejected_gd =
    try
      ignore
        (optimize_in ~requests:(stored sel @ stored out22) o_a17_next ~name:"vcf_gd_b" llc_b17
          : LL.optimized);
      false
    with Utils.User_error msg -> String.is_substring msg ~substring:"dynamic-gather"
  in
  p "dynamic-table: inherited table is rejected actionably" rejected_gd;
  (* Review round 13, P2: a consumer's reference to a merge-tainted inherited node ONLY inside a
     dead loop must not reject the routine — dead loops are dropped at virtualization before any
     splice is attempted. mv is the tainted node from the merge-splice pins, same lineage. *)
  let ell22 = mk "ell22" in
  let out23 = mk "dcout" in
  let llc_b18 =
    let sd = sym () and s = sym () in
    seq
      (loop ~upto:(-1) sd (set out23 [| iter sd |] (get mv [| iter sd |])))
      (loop_n s dim (set out23 [| iter s |] (get ell22 [| iter s |])))
  in
  let o_b18 =
    optimize_in ~requests:(stored ell22 @ stored out23) ctx2 ~name:"vcf_deadcons_b" llc_b18
  in
  let ell22_vals = Array.init dim ~f:(fun i -> 91. +. Float.of_int i) in
  let got18 =
    execute ~name:"vcf_deadcons_b" o_b18
      ~seed:[ (ell22, ell22_vals); (out23, blank dim) ]
      ~read:[ out23 ]
  in
  p "dead-consumer splice: tainted reference in dead code is legal, live values flow"
    (same got18 [ ell22_vals ])

(* === Phase 6: deferral-only comp through the ordinary pipeline (review round 3) === *)

let phase6 () =
  (* P1: [from_prior_context] is derived from the raw assignments, which over-approximate what the
     residual schedule needs — pre-fix, a deferral-only comp failed [verify_prior_context] on a
     fresh context, demanding leaves only its DEFERRED computations read. It is now filtered by the
     reconciled traced store: the routine links and runs as a no-op. *)
  Utils.settings.fixed_state_for_init <- Some 42;
  Tensor.unsafe_reinitialize ();
  let base =
    NTDSL.init ~l:"vcf_p6base" ~prec:Ir.Ops.single ~o:[ dim ]
      ~f:(fun idcs -> Float.of_int (10 * (idcs.(0) + 1)))
      ()
  in
  let w2 = TDSL.O.( + ) base base in
  (* Routine 1 computes w2 (materialized by [Train.forward]) on its own context chain, consuming
     w2's forward — the deferral comp below then references w2 as a context-sourced node rather than
     embedding it. *)
  let ctx_w = Context.auto () in
  let ctx_w, routine_w = Context.compile ctx_w (Train.forward w2) Ir.Indexing.Empty in
  let _ctx_w = Context.run ctx_w routine_w in
  let v6 = TDSL.O.( + ) w2 w2 in
  let comp_defer = Tensor.consume_forward_code v6 in
  let ctx_fresh = Context.auto () in
  let ctx_fresh, routine_defer =
    Context.compile ~name:"vcf_p6_defer" ctx_fresh comp_defer Ir.Indexing.Empty
  in
  let _ctx_ran = Context.run ctx_fresh routine_defer in
  p "pipeline deferral-only: links and runs as a no-op on a fresh context" true;
  p "pipeline deferral-only: the target stayed virtual"
    (Tn.Placements.known_virtual (Context.placements ctx_fresh) v6.Tensor.value);
  (* Review round 5, P1: the CONSUMER on this w2-less chain must be rejected at link time — its
     spliced input w2 now enters from_prior_context, where pre-fix it silently computed with a
     zero-filled fresh allocation. *)
  let out6 = TDSL.O.( + ) v6 v6 in
  let rejected =
    try
      let _ctx, _routine = Context.compile ctx_fresh (Train.forward out6) Ir.Indexing.Empty in
      false
    with Utils.User_error msg -> String.is_substring msg ~substring:"lacks node"
  in
  p "pipeline consumer on a w2-less chain: rejected at link (spliced input demanded)" rejected;
  (* The positive arc on ONE chain — compute the leaf, defer, consume — matches the reference: the
     ordinary-pipeline twin of phase 4's prelowered flow. *)
  Tensor.unsafe_reinitialize ();
  let base2 =
    NTDSL.init ~l:"vcf_p6base2" ~prec:Ir.Ops.single ~o:[ dim ]
      ~f:(fun idcs -> Float.of_int (10 * (idcs.(0) + 1)))
      ()
  in
  let w3 = TDSL.O.( + ) base2 base2 in
  let ctx1 = Context.auto () in
  let ctx1, r_w = Context.compile ctx1 (Train.forward w3) Ir.Indexing.Empty in
  let ctx1 = Context.run ctx1 r_w in
  let v8 = TDSL.O.( + ) w3 w3 in
  let ctx1, r_defer =
    Context.compile ~name:"vcf_p6_defer2" ctx1 (Tensor.consume_forward_code v8) Ir.Indexing.Empty
  in
  let ctx1 = Context.run ctx1 r_defer in
  let out8 = TDSL.O.( + ) v8 v8 in
  let ctx1, r_out = Context.compile ctx1 (Train.forward out8) Ir.Indexing.Empty in
  let ctx1 = Context.run ctx1 r_out in
  let got = Context.get_values ctx1 out8.Tensor.value in
  let expected = Array.init dim ~f:(fun i -> 80. *. Float.of_int (i + 1)) in
  p "pipeline incremental arc: compute leaf, defer, consume — matches the reference"
    (close got expected);
  (* Review round 6, P1: a consumer that WRITES a spliced leaf after consuming mentions the leaf
     only as an (embedded) write — the mention filter must not shield it from the prior-context
     demand, because the splice reads the leaf's ENTRY value before the overwrite. Hand-composed out
     of order (topo-sorted tensor forwards always init before consumers), with the fetch marked
     embedded so the raw set excludes the leaf. *)
  Tensor.unsafe_reinitialize ();
  let base3 =
    NTDSL.init ~l:"vcf_p6base3" ~prec:Ir.Ops.single ~o:[ dim ]
      ~f:(fun idcs -> Float.of_int (10 * (idcs.(0) + 1)))
      ()
  in
  let w4 = TDSL.O.( + ) base3 base3 in
  let ctx_w4 = Context.auto () in
  let ctx_w4, r_w4 = Context.compile ctx_w4 (Train.forward w4) Ir.Indexing.Empty in
  let _ctx_w4 = Context.run ctx_w4 r_w4 in
  let v11 = TDSL.O.( + ) w4 w4 in
  let ctx_f2 = Context.auto () in
  let ctx_f2, r_d2 =
    Context.compile ~name:"vcf_p6_defer3" ctx_f2 (Tensor.consume_forward_code v11) Ir.Indexing.Empty
  in
  let _ctx_d2 = Context.run ctx_f2 r_d2 in
  let out11 = TDSL.O.( + ) v11 v11 in
  let overwrite_w4 : Ir.Assignments.comp =
    Ir.Assignments.comp
      ~embedded:(Set.singleton (module Tn) w4.Tensor.value)
      (Ir.Assignments.Leaf
         (Ir.Assignments.Fetch
            {
              array = w4.Tensor.value;
              fetch_op = Ir.Assignments.Constant 0.;
              dims = lazy [| dim |];
            }))
  in
  let comp_consume_then_write =
    Ir.Assignments.sequence [ Tensor.consume_forward_code out11; overwrite_w4 ]
  in
  let rejected_w =
    try
      let _c, _r =
        Context.compile
          ~requests:[ (out11.Tensor.value, Tn.Materialize) ]
          ~name:"vcf_p6_overwrite" ctx_f2 comp_consume_then_write Ir.Indexing.Empty
      in
      false
    with Utils.User_error msg -> String.is_substring msg ~substring:"lacks node"
  in
  p "pipeline write-mentioned spliced leaf: demanded despite the embedded-write mention" rejected_w

(* === Phase 7: a cycle is charged as one (gh-ocannl-1962) === *)

let phase7 () =
  let cells = 2 * dim in
  let mk = node_factory ~first_id:8100 ~dims:[| dim |] () in
  let ws =
    Array.init 10 ~f:(fun k ->
        let w = mk (Printf.sprintf "cw%d" (k + 1)) in
        w)
  in
  let m = mk "cm" in
  let m_vals = Array.init dim ~f:(fun i -> Float.of_int (i % 2)) in
  let dw_vals = Array.init cells ~f:(fun j -> Float.of_int (5000 + j)) in
  let sum i ks =
    List.fold ks ~init:(Ll_test.c 0.) ~f:(fun acc k -> add acc (get ws.(k) [| iter i |]))
  in
  let sum_ref ks i = List.fold ks ~init:0. ~f:(fun acc k -> acc +. (w_vals k).(i)) in
  (* [a[i] = sum first; b[i] = a[i] + sum second; a[i+dim] = tail; d[j] = a[j] + dw[j]; out[j] =
     d[j]; out2[i] = b[i]], where [tail] reads [b]: every read covered, and within the visit cap as
     a copy position, so the cycle a -> b -> a reaches the fan-in guard. *)
  let fixture label ~first ~second ~tail =
    let a = mk ~dims:[| cells |] ("ca_" ^ label) and b = mk ("cb_" ^ label) in
    let d = mk ~dims:[| cells |] ("cd_" ^ label) in
    let dw = mk ~dims:[| cells |] ("cdw_" ^ label) in
    let out = mk ~dims:[| cells |] ("co_" ^ label) and out2 = mk ("co2_" ^ label) in
    let requests = List.concat_map (dw :: out :: out2 :: m :: Array.to_list ws) ~f:stored in
    let i1 = sym () and i2 = sym () and i3 = sym () in
    let j1 = sym () and j2 = sym () and i4 = sym () in
    let tail_value, tail_ref =
      match tail with
      | `Plain ks ->
          ( add (add (get b [| iter i3 |]) (sum i3 ks)) (Ll_test.c 1.),
            fun bv i -> bv +. sum_ref ks i +. 1. )
      | `Select (then_ks, else_ks) ->
          ( LL.Ternop
              ( Ir.Ops.Where,
                (get m [| iter i3 |], single),
                (sum i3 then_ks, single),
                (add (get b [| iter i3 |]) (sum i3 else_ks), single) ),
            fun bv i -> if i % 2 <> 0 then sum_ref then_ks i else bv +. sum_ref else_ks i )
    in
    let llc =
      List.reduce_exn ~f:seq
        [
          loop_n i1 dim (set a [| iter i1 |] (sum i1 first));
          loop_n i2 dim (set b [| iter i2 |] (add (get a [| iter i2 |]) (sum i2 second)));
          loop_n i3 dim (set a [| aff [ (1, i3) ] dim |] tail_value);
          loop_n j1 cells (set d [| iter j1 |] (add (get a [| iter j1 |]) (get dw [| iter j1 |])));
          loop_n j2 cells (set out [| iter j2 |] (get d [| iter j2 |]));
          loop_n i4 dim (set out2 [| iter i4 |] (get b [| iter i4 |]));
        ]
    in
    let b_ref = Array.init dim ~f:(fun i -> sum_ref first i +. sum_ref second i) in
    let a_ref =
      Array.init cells ~f:(fun j ->
          if j < dim then sum_ref first j else tail_ref b_ref.(j - dim) (j - dim))
    in
    let expected = [ Array.mapi a_ref ~f:(fun j v -> v +. dw_vals.(j)); b_ref ] in
    let seed =
      (dw, dw_vals) :: (m, m_vals) :: (Array.to_list ws |> List.mapi ~f:(fun k w -> (w, w_vals k)))
    in
    (a, b, d, llc, requests, seed, [ out; out2 ], expected)
  in
  let fanin (o : LL.optimized) tn = (Map.find_exn o.traced_store tn).LL.inline_fanin in
  let on_cap o tn =
    Option.equal Tn.equal_provenance (rejection_code o tn) (Some Tn.Inline_fanin_cap)
  in
  let runs ~name o (seed, read, expected) = same (execute ~name o ~seed ~read) expected in
  (* The cap itself: eight inputs stay, and the consumer's one more trips it. *)
  let a, b, d, llc, requests, seed, read, expected =
    fixture "at" ~first:[ 0; 1; 2; 3; 4 ] ~second:[ 5; 6; 7 ] ~tail:(`Plain [])
  in
  let o = optimize ~requests ~name:"vcf_cycle_at" llc in
  p "cycle at the cap: both members charged the 8 inputs" (fanin o a = 8 && fanin o b = 8);
  p "cycle at the cap: both stay virtual" (known_virtual o a && known_virtual o b);
  p "cycle at the cap: the consumer is charged the shared set, and lands" (on_cap o d);
  p "cycle at the cap: executes the reference" (runs ~name:"vcf_cycle_at" o (seed, read, expected));
  (* One above: both land, and the consumer is reset to the member and its own input. *)
  let a, b, d, llc, requests, seed, read, expected =
    fixture "over" ~first:[ 0; 1; 2; 3; 4 ] ~second:[ 5; 6; 7; 8 ] ~tail:(`Plain [])
  in
  let o = optimize ~requests ~name:"vcf_cycle_over" llc in
  p "cycle one above the cap: both members charged the 9 inputs" (fanin o a = 9 && fanin o b = 9);
  p "cycle one above the cap: both land on it" (on_cap o a && on_cap o b);
  p "cycle one above the cap: the landing resets the consumer" (fanin o d = 2 && known_virtual o d);
  p "cycle one above the cap: executes the reference"
    (runs ~name:"vcf_cycle_over" o (seed, read, expected));
  (* Inputs both setters load count once. *)
  let a, b, _, llc, requests, seed, read, expected =
    fixture "dedup" ~first:[ 0; 1; 2; 3; 4 ] ~second:[ 2; 3; 4; 5; 6 ] ~tail:(`Plain [])
  in
  let o = optimize ~requests ~name:"vcf_cycle_dedup" llc in
  p "cycle, overlapping inputs: charged 7, not 10" (fanin o a = 7 && fanin o b = 7);
  p "cycle, overlapping inputs: executes the reference"
    (runs ~name:"vcf_cycle_dedup" o (seed, read, expected));
  (* A read through the cycle replays [a]'s two setters: each node's own widest setter, 4 and 1,
     would leave this under the cap. *)
  let a, b, _, llc, requests, seed, read, expected =
    fixture "setters" ~first:[ 0; 1; 2; 3 ] ~second:[ 8 ] ~tail:(`Plain [ 4; 5; 6; 7 ])
  in
  let o = optimize ~requests ~name:"vcf_cycle_setters" llc in
  p "cycle: the union crosses a member's setters" (fanin o a = 9 && fanin o b = 9);
  p "cycle: the crossing union lands both" (on_cap o a && on_cap o b);
  p "cycle, across setters: executes the reference"
    (runs ~name:"vcf_cycle_setters" o (seed, read, expected));
  (* A select's arms: [m] + the 4 inputs of the cycle's other setters + one arm's 3 would stay at
     the cap; each cell of a chain through the cycle takes its own arm, so the other arm's input
     counts too, whether or not the backend blends. *)
  let selects ~blends =
    let label = if blends then "blend" else "branch" in
    let a, b, _, llc, requests, seed, read, expected =
      fixture label ~first:[ 0; 1 ] ~second:[ 2; 3 ] ~tail:(`Select ([ 4; 5; 6 ], [ 7 ]))
    in
    let name = "vcf_cycle_" ^ label in
    let o = optimize ~requests ~blends_value_selects:blends ~name llc in
    p
      (Printf.sprintf "cycle, %s select: all arms' inputs are charged" label)
      (fanin o a = 9 && fanin o b = 9 && on_cap o a && on_cap o b);
    p
      (Printf.sprintf "cycle, %s select: executes the reference" label)
      (runs ~name o (seed, read, expected))
  in
  selects ~blends:false;
  selects ~blends:true;
  (* A member materialized ahead of the pass is a boundary: there is no cycle left to charge. *)
  let a, b, _, llc, requests, seed, read, expected =
    fixture "preset" ~first:[ 0; 1; 2; 3; 4 ] ~second:[ 5; 6; 7; 8 ] ~tail:(`Plain [])
  in
  let o = optimize ~requests ~materialized:[ b ] ~name:"vcf_cycle_preset" llc in
  p "cycle with a materialized member: the traversal stops there"
    (fanin o a = 5 && known_virtual o a);
  p "cycle with a materialized member: executes the reference"
    (runs ~name:"vcf_cycle_preset" o (seed, read, expected));
  (* Sharing a charge is not sharing a decision: an exempt member stays. *)
  let a, b, _, llc, requests, seed, read, expected =
    fixture "exempt" ~first:[ 0; 1; 2; 3; 4 ] ~second:[ 5; 6; 7; 8 ] ~tail:(`Plain [])
  in
  let ctx = LL.empty_optimize_ctx () in
  let ctx = LL.decide_search ctx [ (a, Tn.Search_request.Inline) ] in
  let o = optimize_in ~requests ctx ~name:"vcf_cycle_exempt" llc in
  p "cycle with an exempt member: it is charged the set and does not land"
    (fanin o a = 9 && not (on_cap o a));
  p "cycle with an exempt member: the other member lands" (on_cap o b);
  p "cycle with an exempt member: executes the reference"
    (runs ~name:"vcf_cycle_exempt" o (seed, read, expected))

(* === Phase 8: tied setter maxima commute (gh-ocannl-2047) === *)

let phase8 () =
  with_virtualize_settings (virtualize_settings_snapshot ()) @@ fun () ->
  let check label groups ~first_id ~cap =
    (LL.virtualize_settings ()).max_inline_fanin <- cap;
    let cells = dim * List.length groups in
    let mk = node_factory ~first_id ~dims:[| cells |] () in
    let ws = Array.init 5 ~f:(fun k -> mk (Printf.sprintf "tw%d" k)) in
    let a = mk "ta" and d = mk "td" and out = mk "tout" in
    let inputs = List.concat_map (Array.to_list ws) ~f:stored in
    let requests = stored out @ inputs in
    let sum idx ks =
      List.fold ks ~init:(Ll_test.c 0.) ~f:(fun acc k -> add acc (get ws.(k) [| idx |]))
    in
    (* Disjoint slices: commuting the setters changes neither cell values nor the dependency graph.
       The consumer overlaps the first maximum and adds a fresh input. *)
    let setters =
      List.mapi groups ~f:(fun part ks ->
          let i = sym () in
          let idx = aff [ (1, i) ] (part * dim) in
          loop_n i dim (set a [| idx |] (sum idx ks)))
    in
    let j = sym () and k = sym () in
    let consumer =
      loop_n j cells (set d [| iter j |] (add (get a [| iter j |]) (sum (iter j) [ 0; 4 ])))
    in
    let output = loop_n k cells (set out [| iter k |] (get d [| iter k |])) in
    let vals w = Array.init cells ~f:(fun i -> Float.of_int ((100 * (w + 1)) + i + 1)) in
    let seed = Array.to_list (Array.mapi ws ~f:(fun w tn -> (tn, vals w))) in
    let expected =
      [
        Array.init cells ~f:(fun i ->
            List.fold
              (List.nth_exn groups (i / dim) @ [ 0; 4 ])
              ~init:0.
              ~f:(fun acc w -> acc +. (vals w).(i)));
      ]
    in
    List.iter
      [ ("forward", setters); ("reverse", List.rev setters) ]
      ~f:(fun (order, setters) ->
        let name = "vcf_ties_" ^ label ^ "_" ^ order in
        let llc = List.reduce_exn ~f:seq (setters @ [ consumer; output ]) in
        let o = optimize ~requests ~name llc in
        let fanin tn = (Map.find_exn o.traced_store tn).LL.inline_fanin in
        let prefix = "setter maxima, " ^ label ^ " " ^ order ^ ": " in
        p (prefix ^ "producer keeps the maximum per-read charge") (fanin a = 2 && known_virtual o a);
        p
          (prefix ^ "consumer crosses the fan-in cap")
          (fanin d = cap + 1
          && Option.equal Tn.equal_provenance (rejection_code o d) (Some Tn.Inline_fanin_cap));
        let got = execute ~name o ~seed ~read:[ out ] in
        let mat_name = name ^ "_mat" in
        let mat = optimize ~requests ~materialized:[ a; d ] ~name:mat_name llc in
        let got_mat = execute ~name:mat_name mat ~seed ~read:[ out ] in
        p
          (prefix ^ "execution matches the reference and materialized reading")
          (same got expected && same got got_mat);
        (LL.virtualize_settings ()).max_inline_fanin <- 2;
        let own_cap = optimize ~requests ~name:(name ^ "_own_cap") llc in
        (LL.virtualize_settings ()).max_inline_fanin <- cap;
        p
          (prefix ^ "producer stays virtual at its own per-read cap")
          (known_virtual own_cap a && (Map.find_exn own_cap.traced_store a).LL.inline_fanin = 2))
  in
  check "two" [ [ 0; 1 ]; [ 1; 2 ] ] ~first_id:8500 ~cap:3;
  (* After two ties the union is larger than either charge: compare the next charge with the maximum
     SIZE, not that union's size. A later wider charge must replace all narrower ties. *)
  check "three" [ [ 0; 1 ]; [ 1; 2 ]; [ 2; 3 ] ] ~first_id:8520 ~cap:4;
  check "unequal" [ [ 0 ]; [ 1 ]; [ 2; 3 ] ] ~first_id:8540 ~cap:3

(* === Phase 9: local x inherited tied maxima commute === *)

let phase9 () =
  with_virtualize_settings (virtualize_settings_snapshot ()) @@ fun () ->
  (LL.virtualize_settings ()).max_inline_fanin <- 4;
  List.iteri [ false; true ] ~f:(fun inherited_order reverse_inherited ->
      List.iteri [ false; true ] ~f:(fun local_order reverse_local ->
          let cells = 2 * dim in
          let first_id = 8600 + (20 * ((2 * inherited_order) + local_order)) in
          let mk = node_factory ~first_id ~dims:[| cells |] () in
          let ws = Array.init 6 ~f:(fun k -> mk (Printf.sprintf "iw%d" k)) in
          let x = mk "ix" and downstream = mk "idown" and out = mk "iout" in
          let inputs = List.concat_map (Array.to_list ws) ~f:stored in
          let requests = stored out @ inputs in
          let sum idx ks =
            List.fold ks ~init:(Ll_test.c 0.) ~f:(fun acc k -> add acc (get ws.(k) [| idx |]))
          in
          (* a,b,c,d,e,f are ws[0..5]. Each group writes disjoint slices, so either order executes
             the same program. Updates retain the inherited component through x. *)
          let setters ~update groups ~reverse =
            let stmts =
              List.mapi groups ~f:(fun part ks ->
                  let i = sym () in
                  let idx = aff [ (1, i) ] (part * dim) in
                  let rhs = sum idx ks in
                  let rhs = if update then add (get x [| idx |]) rhs else rhs in
                  loop_n i dim (set x [| idx |] rhs))
            in
            List.reduce_exn ~f:seq (if reverse then List.rev stmts else stmts)
          in
          let inherited_groups = [ [ 0; 1 ]; [ 3; 4 ] ] in
          let local_groups = [ [ 0; 1 ]; [ 0; 2 ] ] in
          let llc_a = setters ~update:false inherited_groups ~reverse:reverse_inherited in
          let i = sym () and j = sym () in
          let llc_b =
            List.reduce_exn ~f:seq
              [
                setters ~update:true local_groups ~reverse:reverse_local;
                loop_n i cells
                  (set downstream [| iter i |] (add (get x [| iter i |]) (sum (iter i) [ 5 ])));
                loop_n j cells (set out [| iter j |] (get downstream [| iter j |]));
              ]
          in
          let order reversed = if reversed then "reverse" else "forward" in
          let label = order reverse_inherited ^ "_" ^ order reverse_local in
          let name = "vcf_inherited_ties_" ^ label in
          let ctx = LL.empty_optimize_ctx () in
          let o_a, o_a_next = optimize_chain ~requests:inputs ctx ~name:(name ^ "_a") llc_a in
          let o_b = optimize_in ~requests o_a_next ~name:(name ^ "_b") llc_b in
          let prefix = "inherited/local ties, " ^ label ^ ": " in
          p (prefix ^ "routine A commits the inherited setters virtual") (known_virtual o_a x);
          let fanin tn = (Map.find_exn o_b.traced_store tn).LL.inline_fanin in
          p (prefix ^ "own charge is 4, virtual at the cap") (fanin x = 4 && known_virtual o_b x);
          p
            (prefix ^ "downstream charge is 6, materialized by the cap")
            (fanin downstream = 6
            && Option.equal Tn.equal_provenance (rejection_code o_b downstream)
                 (Some Tn.Inline_fanin_cap));
          (* Each leaf varies with its identity and every iteration index, away from zero. *)
          let vals w = Array.init cells ~f:(fun i -> Float.of_int ((100 * (w + 1)) + i + 1)) in
          let seed = Array.to_list (Array.mapi ws ~f:(fun w tn -> (tn, vals w))) in
          let expected =
            [
              Array.init cells ~f:(fun i ->
                  let part = i / dim in
                  List.fold
                    (List.nth_exn inherited_groups part @ List.nth_exn local_groups part @ [ 5 ])
                    ~init:0.
                    ~f:(fun acc w -> acc +. (vals w).(i)));
            ]
          in
          let got = execute ~name:(name ^ "_b") o_b ~seed ~read:[ out ] in
          let mat_name = name ^ "_mat" in
          let mat =
            optimize ~requests ~materialized:[ x; downstream ] ~name:mat_name (seq llc_a llc_b)
          in
          let got_mat = execute ~name:mat_name mat ~seed ~read:[ out ] in
          p
            (prefix ^ "execution matches the reference and materialized reading")
            (same got expected && same got got_mat)))

(* === Phase 10: a select's tied arms commute (gh-ocannl-2098) ===

   [p := where m (x+y) (y+z)] and its predicate-inverted, arm-swapped spelling [p := where (not m)
   (y+z) (x+y)] compute the same cells; [c := p + x + w] reads [p], and [out] copies [c].
   Short-circuiting (CUDA, Metal), [p]'s arms tie at 3 ([{m,x,y}] and [{m,y,z}]): its own charge is
   one arm, 3, but keeping the FIRST tied arm for downstream made [c] cost [{m,x,y,w}] = 4 under one
   spelling and [{m,y,z,x,w}] = 5 under the other -- across cap 4. The tied arms are unioned
   downstream, so [c] costs 5 under either spelling (a cell with [m = 0] replays [y+z] beside [x]
   and [w]: 5 is a read some cell runs). With eager blending [p] is charged the union, 4, and [c] 5.
   At cap 3 the short-circuiting [p] stays virtual: its own charge is still per-read. The
   cross-routine leg replays [p] from routine A's stored computation. The successive-selects leg
   pins the node's OWN charge: [q := where m x y + where n (x+w) v] keeps every tied alternative of
   the first select, so the second is charged from both: 5 either way, where the first-tie choice
   charged 4 or 5 by spelling. Every leg executes against the reference and a materialized reading,
   and the spellings against each other. *)

let phase10 () =
  with_virtualize_settings (virtualize_settings_snapshot ()) @@ fun () ->
  let mk = node_factory ~first_id:8700 ~dims:[| dim |] () in
  let m = mk "sm" and n = mk "sn" in
  let x = mk "sx" and y = mk "sy" and z = mk "sz" and w = mk "sw" and v = mk "sv" in
  let leaves = [ x; y; z; w; v ] in
  let inputs = List.concat_map (m :: n :: leaves) ~f:stored in
  (* [m] alternates per cell and [n] per pair of cells, so [dim = 4] covers all four mask
     combinations; every leaf varies with its identity and the cell, away from zero. *)
  let m_vals = Array.init dim ~f:(fun i -> Float.of_int (i % 2)) in
  let n_vals = Array.init dim ~f:(fun i -> Float.of_int (i / 2 % 2)) in
  let vals k = Array.init dim ~f:(fun i -> Float.of_int ((100 * (k + 1)) + (10 * (i + 1)))) in
  let seed out =
    (out, blank dim) :: (m, m_vals) :: (n, n_vals) :: List.mapi leaves ~f:(fun k tn -> (tn, vals k))
  in
  let xv = vals 0 and yv = vals 1 and zv = vals 2 and wv = vals 3 and vv = vals 4 in
  let is_fanin_cap o tn =
    Option.equal Tn.equal_provenance (rejection_code o tn) (Some Tn.Inline_fanin_cap)
  in
  let fanin (o : LL.optimized) tn = (Map.find_exn o.traced_store tn).LL.inline_fanin in
  let where_at cond then_ else_ =
    LL.Ternop (Ir.Ops.Where, (cond, single), (then_, single), (else_, single))
  in
  let inverted_mask tn idx = LL.Unop (Ir.Ops.Not, (get tn idx, single)) in
  let spelling inverted = if inverted then "inverted" else "plain" in
  (* [where m (x+y) (y+z)], or [where (not m) (y+z) (x+y)]. *)
  let select ~inverted idx =
    let xy = add (get x idx) (get y idx) and yz = add (get y idx) (get z idx) in
    if inverted then where_at (inverted_mask m idx) yz xy else where_at (get m idx) xy yz
  in
  let select_ref i = if i % 2 <> 0 then xv.(i) +. yv.(i) else yv.(i) +. zv.(i) in
  let producer p_ ~inverted =
    let i = sym () in
    loop_n i dim (set p_ [| iter i |] (select ~inverted [| iter i |]))
  in
  let consumer c_ p_ =
    let j = sym () in
    loop_n j dim
      (set c_
         [| iter j |]
         (add (get p_ [| iter j |]) (add (get x [| iter j |]) (get w [| iter j |]))))
  in
  let output out c_ =
    let k = sym () in
    loop_n k dim (set out [| iter k |] (get c_ [| iter k |]))
  in
  let expected = [ Array.init dim ~f:(fun i -> select_ref i +. xv.(i) +. wv.(i)) ] in
  (LL.virtualize_settings ()).max_inline_fanin <- 4;
  (* One routine, both readings. *)
  List.iter [ false; true ] ~f:(fun blends ->
      let reading = if blends then "blended" else "short-circuiting" in
      let gots =
        List.map [ false; true ] ~f:(fun inverted ->
            let label = (if blends then "blend_" else "branch_") ^ spelling inverted in
            let p_ = mk ("sp_" ^ label) and c_ = mk ("sc_" ^ label) and out = mk ("so_" ^ label) in
            let llc = seq (seq (producer p_ ~inverted) (consumer c_ p_)) (output out c_) in
            let name = "vcf_arm_ties_" ^ label in
            let o =
              optimize ~requests:(stored out @ inputs) ~blends_value_selects:blends ~name llc
            in
            let prefix = Printf.sprintf "select arm ties, %s, %s: " reading (spelling inverted) in
            p
              (prefix
              ^
              if blends then "the producer is charged the union of its arms (4), virtual at cap 4"
              else "the producer is charged one arm (3), virtual at cap 4")
              ((fanin o p_ = if blends then 4 else 3) && known_virtual o p_);
            p
              (prefix
             ^ "the consumer is charged the tied arms' union with x and w (5), materialized by the \
                fan-in cap")
              (fanin o c_ = 5 && is_fanin_cap o c_);
            let got = execute ~name o ~seed:(seed out) ~read:[ out ] in
            let mat_name = name ^ "_mat" in
            let mat =
              optimize
                ~requests:(stored out @ inputs)
                ~blends_value_selects:blends ~materialized:[ p_; c_ ] ~name:mat_name llc
            in
            let got_mat = execute ~name:mat_name mat ~seed:(seed out) ~read:[ out ] in
            p
              (prefix ^ "execution matches the reference and the materialized reading")
              (same got expected && same got got_mat);
            if not blends then (
              (LL.virtualize_settings ()).max_inline_fanin <- 3;
              let own = optimize ~requests:(stored out @ inputs) ~name:(name ^ "_own_cap") llc in
              (LL.virtualize_settings ()).max_inline_fanin <- 4;
              p
                (prefix ^ "the producer stays virtual at its own per-read cap (3)")
                (known_virtual own p_ && fanin own p_ = 3));
            got)
      in
      p
        (Printf.sprintf "select arm ties, %s: the two spellings execute the same values" reading)
        (match gots with [ a; b ] -> same a b | _ -> false));
  (* Across routines: routine A commits the select's producer [Virtual] (nothing reads it there);
     routine B's consumer replays its stored computation and is charged the same union. *)
  List.iter [ false; true ] ~f:(fun inverted ->
      let label = "x_" ^ spelling inverted in
      let p_ = mk ("sp_" ^ label) and c_ = mk ("sc_" ^ label) and out = mk ("so_" ^ label) in
      let ctx = LL.empty_optimize_ctx () in
      let name = "vcf_arm_ties_" ^ label in
      let o_a, o_a_next =
        optimize_chain ~requests:inputs ctx ~name:(name ^ "_a") (producer p_ ~inverted)
      in
      let o_b =
        optimize_in
          ~requests:(stored out @ inputs)
          o_a_next ~name:(name ^ "_b")
          (seq (consumer c_ p_) (output out c_))
      in
      let prefix = Printf.sprintf "cross-routine select arm ties, %s: " (spelling inverted) in
      p (prefix ^ "routine A commits the producer virtual") (known_virtual o_a p_);
      p
        (prefix
       ^ "the consumer is charged the tied arms' union with x and w (5), materialized by the \
          fan-in cap")
        (fanin o_b c_ = 5 && is_fanin_cap o_b c_);
      let got = execute ~name:(name ^ "_b") o_b ~seed:(seed out) ~read:[ out ] in
      p (prefix ^ "execution matches the reference") (same got expected));
  (* Successive selects: [q := where m x y + where n (x+w) v], the first select spelled either way.
     Charged from [{m,n}]: the first select's tied alternatives are [{m,n,x}] and [{m,n,y}]; from
     [{m,n,y}] the second select's [x+w] arm reaches 5 ([{m,n,x,y,w}], the cells with [m = 0] and [n
     = 1]). *)
  let q_expected =
    [
      Array.init dim ~f:(fun i ->
          (if i % 2 <> 0 then xv.(i) else yv.(i))
          +. if i / 2 % 2 <> 0 then xv.(i) +. wv.(i) else vv.(i));
    ]
  in
  let q_gots =
    List.map [ false; true ] ~f:(fun inverted ->
        let label = "succ_" ^ spelling inverted in
        let q = mk ("sq_" ^ label) and out = mk ("so_" ^ label) in
        let i = sym () in
        let idx = [| iter i |] in
        let first =
          if inverted then where_at (inverted_mask m idx) (get y idx) (get x idx)
          else where_at (get m idx) (get x idx) (get y idx)
        in
        let second = where_at (get n idx) (add (get x idx) (get w idx)) (get v idx) in
        let llc = seq (loop_n i dim (set q idx (add first second))) (output out q) in
        let name = "vcf_arm_ties_" ^ label in
        let o = optimize ~requests:(stored out @ inputs) ~name llc in
        let prefix = Printf.sprintf "successive select ties, %s: " (spelling inverted) in
        p
          (prefix ^ "the node's own charge is the widest path (5), materialized by the fan-in cap")
          (fanin o q = 5 && is_fanin_cap o q);
        let got = execute ~name o ~seed:(seed out) ~read:[ out ] in
        let mat_name = name ^ "_mat" in
        let mat = optimize ~requests:(stored out @ inputs) ~materialized:[ q ] ~name:mat_name llc in
        let got_mat = execute ~name:mat_name mat ~seed:(seed out) ~read:[ out ] in
        p
          (prefix ^ "execution matches the reference and the materialized reading")
          (same got q_expected && same got got_mat);
        got)
  in
  p "successive select ties: the two spellings execute the same values"
    (match q_gots with [ a; b ] -> same a b | _ -> false)

(* === Phase 11: narrower alternatives reach the consumer (gh-ocannl-2128) ===

   [p := where m (x+y) z] and its spelling [where (not m) z (x+y)]; [c := p + x + y + w]. Short-
   circuiting, [p]'s arms are [{m,x,y}] (3) and [{m,z}] (2): its own charge is 3. Keeping only the
   wider arm downstream charged [c] [{m,x,y,w}] = 4, but a cell with [m = 0] replays [z] beside [x],
   [y] and [w]: [{m,z,x,y,w}] = 5, the charge now, across cap 4. Blended, [p] is charged the union
   (4) and [c] 5 as before. A consumer adding only a fresh [w] is charged 4, not the union's 5 --
   the max over alternatives, not their union. The charge survives a virtual copy between [p] and
   [c], and a routine boundary; a materialized [p] counts once. The setter analog writes [a]'s first
   slice from [x+y] and its second from [z]; [d := a + x + y + w] is charged 4 (the second slice's
   cells), not 3, in either setter order. The bound: one setter of width 2 beside
   [max_fanin_alternatives + 1] single-source ones keeps the producer's own charge at 2, while past
   the cap the narrowest tail -- three singletons -- is unioned into one alternative, so a consumer
   adding one fresh input is charged 4 where the exact maximum is 3: the cap over-charges, in a
   function of the sets, the same in either setter order. Every leg executes against a reference and
   a materialized reading. *)

let phase11 () =
  with_virtualize_settings (virtualize_settings_snapshot ()) @@ fun () ->
  let mk = node_factory ~first_id:8800 ~dims:[| dim |] () in
  let m = mk "nm" and x = mk "nx" and y = mk "ny" and z = mk "nz" and w = mk "nw" in
  let leaves = [ x; y; z; w ] in
  let inputs = List.concat_map (m :: leaves) ~f:stored in
  let m_vals = Array.init dim ~f:(fun i -> Float.of_int (i % 2)) in
  let vals k = Array.init dim ~f:(fun i -> Float.of_int ((100 * (k + 1)) + (10 * (i + 1)))) in
  let seed out =
    (out, blank dim) :: (m, m_vals) :: List.mapi leaves ~f:(fun k tn -> (tn, vals k))
  in
  let xv = vals 0 and yv = vals 1 and zv = vals 2 and wv = vals 3 in
  let is_fanin_cap o tn =
    Option.equal Tn.equal_provenance (rejection_code o tn) (Some Tn.Inline_fanin_cap)
  in
  let fanin (o : LL.optimized) tn = (Map.find_exn o.traced_store tn).LL.inline_fanin in
  let where_at cond then_ else_ =
    LL.Ternop (Ir.Ops.Where, (cond, single), (then_, single), (else_, single))
  in
  let spelling inverted = if inverted then "inverted" else "plain" in
  let select ~inverted idx =
    let xy = add (get x idx) (get y idx) in
    if inverted then where_at (LL.Unop (Ir.Ops.Not, (get m idx, single))) (get z idx) xy
    else where_at (get m idx) xy (get z idx)
  in
  let select_ref i = if i % 2 <> 0 then xv.(i) +. yv.(i) else zv.(i) in
  let producer p_ ~inverted =
    let i = sym () in
    loop_n i dim (set p_ [| iter i |] (select ~inverted [| iter i |]))
  in
  let copy dst src =
    let i = sym () in
    loop_n i dim (set dst [| iter i |] (get src [| iter i |]))
  in
  let consumer ?(extra = [ x; y; w ]) c_ p_ =
    let j = sym () in
    let idx = [| iter j |] in
    loop_n j dim
      (set c_ idx (List.fold extra ~init:(get p_ idx) ~f:(fun acc tn -> add acc (get tn idx))))
  in
  let full_ref i = select_ref i +. xv.(i) +. yv.(i) +. wv.(i) in
  let check_exec ?blends ~requests ~name ~materialized ~seed ~out ~expected llc o =
    let got = execute ~name o ~seed ~read:[ out ] in
    let mat_name = name ^ "_mat" in
    let mat = optimize ~requests ?blends_value_selects:blends ~materialized ~name:mat_name llc in
    let got_mat = execute ~name:mat_name mat ~seed ~read:[ out ] in
    same got expected && same got got_mat
  in
  (LL.virtualize_settings ()).max_inline_fanin <- 4;
  List.iter [ false; true ] ~f:(fun blends ->
      let reading = if blends then "blended" else "short-circuiting" in
      List.iter [ false; true ] ~f:(fun inverted ->
          let label = (if blends then "blend_" else "branch_") ^ spelling inverted in
          let p_ = mk ("np_" ^ label) and c_ = mk ("nc_" ^ label) and out = mk ("no_" ^ label) in
          let llc = seq (seq (producer p_ ~inverted) (consumer c_ p_)) (copy out c_) in
          let name = "vcf_narrow_" ^ label in
          let o = optimize ~requests:(stored out @ inputs) ~blends_value_selects:blends ~name llc in
          let prefix = Printf.sprintf "narrower arm, %s, %s: " reading (spelling inverted) in
          p
            (prefix
            ^
            if blends then "the producer is charged the union of its arms (4), virtual at cap 4"
            else "the producer is charged its wider arm (3), virtual at cap 4")
            ((fanin o p_ = if blends then 4 else 3) && known_virtual o p_);
          p
            (prefix
           ^ "the consumer is charged the narrower arm joined with x, y and w (5), materialized by \
              the fan-in cap")
            (fanin o c_ = 5 && is_fanin_cap o c_);
          p
            (prefix ^ "execution matches the reference and the materialized reading")
            (check_exec
               ~requests:(stored out @ inputs)
               ~blends ~name ~materialized:[ p_; c_ ] ~seed:(seed out) ~out
               ~expected:[ Array.init dim ~f:full_ref ]
               llc o)));
  (* The control: the max over alternatives, not their union. *)
  (let p_ = mk "np_ctl" and c_ = mk "nc_ctl" and out = mk "no_ctl" in
   let llc = seq (seq (producer p_ ~inverted:false) (consumer ~extra:[ w ] c_ p_)) (copy out c_) in
   let o = optimize ~requests:(stored out @ inputs) ~name:"vcf_narrow_ctl" llc in
   p
     "narrower arm, a consumer adding only w: charged the wider arm with w (4), not the union (5), \
      virtual at cap 4"
     (fanin o c_ = 4 && known_virtual o c_);
   p "narrower arm, a consumer adding only w: execution matches the reference"
     (check_exec
        ~requests:(stored out @ inputs)
        ~name:"vcf_narrow_ctl" ~materialized:[ p_; c_ ] ~seed:(seed out) ~out
        ~expected:[ Array.init dim ~f:(fun i -> select_ref i +. wv.(i)) ]
        llc o));
  (* Through a virtual copy. *)
  (let p_ = mk "np_cp" and q_ = mk "nq_cp" and c_ = mk "nc_cp" and out = mk "no_cp" in
   let llc =
     List.reduce_exn ~f:seq [ producer p_ ~inverted:false; copy q_ p_; consumer c_ q_; copy out c_ ]
   in
   let o = optimize ~requests:(stored out @ inputs) ~name:"vcf_narrow_copy" llc in
   p "narrower arm through a virtual copy: the copy stays virtual (3)"
     (fanin o q_ = 3 && known_virtual o q_);
   p
     "narrower arm through a virtual copy: the consumer is charged 5, materialized by the fan-in \
      cap"
     (fanin o c_ = 5 && is_fanin_cap o c_);
   p "narrower arm through a virtual copy: execution matches the reference"
     (check_exec
        ~requests:(stored out @ inputs)
        ~name:"vcf_narrow_copy" ~materialized:[ p_; q_; c_ ] ~seed:(seed out) ~out
        ~expected:[ Array.init dim ~f:full_ref ]
        llc o));
  (* A materialized producer counts once. *)
  (let p_ = mk "np_mat" and c_ = mk "nc_mat" and out = mk "no_mat" in
   let llc = seq (seq (producer p_ ~inverted:false) (consumer c_ p_)) (copy out c_) in
   let o =
     optimize ~requests:(stored out @ inputs) ~materialized:[ p_ ] ~name:"vcf_narrow_reset" llc
   in
   p "narrower arm, a materialized producer: the consumer is charged {p,x,y,w} (4), virtual"
     (fanin o c_ = 4 && known_virtual o c_));
  (* Across routines: routine A commits the producer [Virtual]; B's consumer replays it. *)
  List.iter [ false; true ] ~f:(fun inverted ->
      let label = "x_" ^ spelling inverted in
      let p_ = mk ("np_" ^ label) and c_ = mk ("nc_" ^ label) and out = mk ("no_" ^ label) in
      let ctx = LL.empty_optimize_ctx () in
      let name = "vcf_narrow_" ^ label in
      let o_a, o_a_next =
        optimize_chain ~requests:inputs ctx ~name:(name ^ "_a") (producer p_ ~inverted)
      in
      let o_b =
        optimize_in
          ~requests:(stored out @ inputs)
          o_a_next ~name:(name ^ "_b")
          (seq (consumer c_ p_) (copy out c_))
      in
      let prefix = Printf.sprintf "cross-routine narrower arm, %s: " (spelling inverted) in
      p (prefix ^ "routine A commits the producer virtual") (known_virtual o_a p_);
      p
        (prefix ^ "the consumer is charged 5, materialized by the fan-in cap")
        (fanin o_b c_ = 5 && is_fanin_cap o_b c_);
      let got = execute ~name:(name ^ "_b") o_b ~seed:(seed out) ~read:[ out ] in
      p (prefix ^ "execution matches the reference") (same got [ Array.init dim ~f:full_ref ]));
  (* Setters: the first slice from [x+y], the second from [z]. *)
  let cells = 2 * dim in
  let smk = node_factory ~first_id:8860 ~dims:[| cells |] () in
  let sx = smk "nsx" and sy = smk "nsy" and sz = smk "nsz" and sw = smk "nsw" in
  let sleaves = [ sx; sy; sz; sw ] in
  let svals k = Array.init cells ~f:(fun i -> Float.of_int ((100 * (k + 1)) + i + 1)) in
  let sseed = List.mapi sleaves ~f:(fun k tn -> (tn, svals k)) in
  let slice_setter a part ks =
    let i = sym () in
    let idx = aff [ (1, i) ] (part * dim) in
    loop_n i dim
      (set a [| idx |] (List.reduce_exn ~f:add (List.map ks ~f:(fun tn -> get tn [| idx |]))))
  in
  let scopy dst src =
    let i = sym () in
    loop_n i cells (set dst [| iter i |] (get src [| iter i |]))
  in
  let sconsumer d a extra =
    let j = sym () in
    let idx = [| iter j |] in
    loop_n j cells
      (set d idx (List.fold extra ~init:(get a idx) ~f:(fun acc tn -> add acc (get tn idx))))
  in
  (LL.virtualize_settings ()).max_inline_fanin <- 3;
  List.iter [ false; true ] ~f:(fun reverse ->
      let order = if reverse then "reverse" else "forward" in
      let a = smk ("nsa_" ^ order) and d = smk ("nsd_" ^ order) and out = smk ("nso_" ^ order) in
      let requests = List.concat_map (out :: sleaves) ~f:stored in
      let setters = [ slice_setter a 0 [ sx; sy ]; slice_setter a 1 [ sz ] ] in
      let setters = if reverse then List.rev setters else setters in
      let llc = List.reduce_exn ~f:seq (setters @ [ sconsumer d a [ sx; sy; sw ]; scopy out d ]) in
      let name = "vcf_narrow_setter_" ^ order in
      let o = optimize ~requests ~name llc in
      let prefix = "narrower setter, " ^ order ^ ": " in
      p
        (prefix ^ "the producer is charged its wider setter (2), virtual at cap 3")
        (fanin o a = 2 && known_virtual o a);
      p
        (prefix
       ^ "the consumer is charged the narrower setter joined with x, y and w (4), materialized by \
          the fan-in cap")
        (fanin o d = 4 && is_fanin_cap o d);
      let v k i = (svals k).(i) in
      let expected =
        [
          Array.init cells ~f:(fun i ->
              (if i < dim then v 0 i +. v 1 i else v 2 i) +. v 0 i +. v 1 i +. v 3 i);
        ]
      in
      p
        (prefix ^ "execution matches the reference and the materialized reading")
        (check_exec ~requests ~name ~materialized:[ a; d ]
           ~seed:((out, blank cells) :: sseed)
           ~out ~expected llc o));
  (* The bound: one setter of width 2 and [cap_n + 1] single-source setters, one slice each. *)
  let cap_n = LL.max_fanin_alternatives in
  let n_single = cap_n + 1 in
  let parts = n_single + 1 in
  let bcells = parts * dim in
  let bmk = node_factory ~first_id:8900 ~dims:[| bcells |] () in
  let wa = bmk "nba" and wb = bmk "nbb" in
  let singles = List.init n_single ~f:(fun k -> bmk (Printf.sprintf "nbs%d" k)) in
  let fresh = bmk "nbf" in
  let bleaves = (wa :: wb :: singles) @ [ fresh ] in
  let bvals k = Array.init bcells ~f:(fun i -> Float.of_int ((1000 * (k + 1)) + i + 1)) in
  let bseed = List.mapi bleaves ~f:(fun k tn -> (tn, bvals k)) in
  let bsetter a part ks =
    let i = sym () in
    let idx = aff [ (1, i) ] (part * dim) in
    loop_n i dim
      (set a [| idx |] (List.reduce_exn ~f:add (List.map ks ~f:(fun tn -> get tn [| idx |]))))
  in
  (* Ordered by cardinality, then by the sets: [{a,b}], then the singletons in node order. The cap
     keeps [cap_n - 1] -- the pair and [cap_n - 2] singletons -- and unions the other three. *)
  let merged = n_single - (cap_n - 2) in
  (LL.virtualize_settings ()).max_inline_fanin <- merged;
  List.iter [ false; true ] ~f:(fun reverse ->
      let order = if reverse then "reverse" else "forward" in
      let a = bmk ("nbx_" ^ order) and d = bmk ("nbd_" ^ order) and out = bmk ("nbo_" ^ order) in
      let requests = List.concat_map (out :: bleaves) ~f:stored in
      let setters =
        bsetter a 0 [ wa; wb ] :: List.mapi singles ~f:(fun k s -> bsetter a (k + 1) [ s ])
      in
      let setters = if reverse then List.rev setters else setters in
      let consumer =
        let j = sym () in
        loop_n j bcells (set d [| iter j |] (add (get a [| iter j |]) (get fresh [| iter j |])))
      in
      let output =
        let k = sym () in
        loop_n k bcells (set out [| iter k |] (get d [| iter k |]))
      in
      let llc = List.reduce_exn ~f:seq (setters @ [ consumer; output ]) in
      let name = "vcf_narrow_bound_" ^ order in
      let o = optimize ~requests ~name llc in
      let prefix = "alternatives bound, " ^ order ^ ": " in
      p
        (prefix ^ "the producer's own charge is its widest setter (2), taken before the cap merges")
        (fanin o a = 2 && known_virtual o a);
      p
        (prefix
       ^ "the consumer is charged the merged tail with its fresh input (exact maximum 3 plus one \
          for the merge), materialized by the fan-in cap")
        (fanin o d = merged + 1 && is_fanin_cap o d);
      let expected =
        [
          Array.init bcells ~f:(fun i ->
              let part = i / dim in
              let src =
                if part = 0 then (bvals 0).(i) +. (bvals 1).(i) else (bvals (part + 1)).(i)
              in
              src +. (bvals (List.length bleaves - 1)).(i));
        ]
      in
      p
        (prefix ^ "execution matches the reference and the materialized reading")
        (check_exec ~requests ~name ~materialized:[ a; d ]
           ~seed:((out, blank bcells) :: bseed)
           ~out ~expected llc o))

(* === Phase 12: a read at two sites runs two alternatives (gh-ocannl-2196) ===

   One evaluation of [c[j] := a[j] + a[j+dim] + w[j]] reads two cells of [a], so it runs two of
   [a]'s alternatives. The concat writes [a]'s first slice from [x+y] and its second from [z]: [a]'s
   own charge is 2, and [c]'s is [{x,y,z,w}] = 4, across cap 3 -- one alternative joined with [w],
   the charge before, was 3. The select analog [p := where m (x+y) z] over two slices, read at
   [p[j]] and [p[j+dim]] beside [w], with [m] differing between the two cells so both arms run in
   one evaluation: [{m,x,y,z,w}] = 5 across cap 4, where one arm with [w] cost 4. Controls: the same
   index read twice is one cell (charged one alternative); at a cap equal to the corrected charge
   the consumer stays virtual; and the charge is the max over pairs of alternatives, not their union
   -- a three-slice concat [{x,y}], [{z}], [{u}] read at two sites costs 3, where the union is 4. A
   consumer an earlier routine committed [Virtual] replays its two-site read from the stored
   computation (the other producer of the charge, [read_charge_of_proc]), with [a] already inlined
   into it. A reduction over both slices reads each cell of [a] [dim] times, past the default visit
   cap: its leg lifts that cap to reach the fan-in guard, and two landing legs pin what the cap does
   at its default -- a concat sized exactly to the read materialized whole ([Visit_cap]), the same
   concat with spare cells footprint-scoped onto scratch (gh-ocannl-616). Every concat is sized to
   the cells it writes, except in the footprint legs. With the fan-in cap on, the spare-cell concat
   costs its reader one load even if the reader stays virtual and the footprint retracts to a whole
   buffer. An observable reader of a cap-backed footprint is materialized for host readback
   (gh-ocannl-2364) at, over and without the cap, under [Inline], and when it is a one-hot selector
   the heuristic caps exempt. Every leg executes against a reference and a materialized reading,
   with every producer varying in its cell. *)

(* The routine's footprint scratch nodes (gh-ocannl-616): a cap landing on footprint-scoped scratch
   leaves its producer virtual with no read surviving, exactly as inlining does, so a claim that a
   node was inlined also asks that no scratch was minted. *)
let footprint_scratches (o : LL.optimized) =
  Map.keys o.LL.traced_store
  |> List.filter ~f:(fun tn -> String.equal tn.Tn.namespace LL.footprint_namespace)

let no_footprint_scratch name (o : LL.optimized) =
  p_empty name ~over:(Map.keys o.LL.traced_store) (footprint_scratches o)

let phase12 () =
  with_virtualize_settings (virtualize_settings_snapshot ()) @@ fun () ->
  let saved_cap = (LL.virtualize_settings ()).max_inline_fanin in
  let cells = 2 * dim in
  let lmk = node_factory ~first_id:9200 ~dims:[| 3 * dim |] () in
  let cmk = node_factory ~first_id:9300 ~dims:[| dim |] () in
  let x = lmk "mx" and y = lmk "my" and z = lmk "mz" and u = lmk "mu" and w = lmk "mw" in
  let m = lmk "mm" in
  let leaves = [ x; y; z; u; w ] in
  let inputs = List.concat_map (m :: leaves) ~f:stored in
  let vals k = Array.init (3 * dim) ~f:(fun i -> Float.of_int ((100 * (k + 1)) + i + 1)) in
  (* [m] differs between a cell and the one [dim] after it: parity of slice plus offset. *)
  let m_vals =
    Array.init (3 * dim) ~f:(fun i ->
        weighted ~weights:[| 1; 1 |] ~modulus:2 ~offset:0. ~stride:1. [| i / dim; i % dim |])
  in
  let seed out =
    (out, blank dim) :: (m, m_vals) :: List.mapi leaves ~f:(fun k tn -> (tn, vals k))
  in
  let v tn i =
    match List.findi leaves ~f:(fun _ l -> Tn.equal l tn) with
    | Some (k, _) -> (vals k).(i)
    | None -> assert false
  in
  let is_fanin_cap o tn =
    Option.equal Tn.equal_provenance (rejection_code o tn) (Some Tn.Inline_fanin_cap)
  in
  let fanin (o : LL.optimized) tn = (Map.find_exn o.traced_store tn).LL.inline_fanin in
  let check_exec ?blends ~name ~materialized ~out ~expected llc o =
    let got = execute ~name o ~seed:(seed out) ~read:[ out ] in
    let mat_name = name ^ "_mat" in
    let mat =
      optimize
        ~requests:(stored out @ inputs)
        ?blends_value_selects:blends ~materialized ~name:mat_name llc
    in
    let got_mat = execute ~name:mat_name mat ~seed:(seed out) ~read:[ out ] in
    same got [ expected ] && same got got_mat
  in
  let slice_setter a part ks =
    let i = sym () in
    let idx = aff [ (1, i) ] (part * dim) in
    loop_n i dim
      (set a [| idx |] (List.reduce_exn ~f:add (List.map ks ~f:(fun tn -> get tn [| idx |]))))
  in
  let slice_ref parts i_cell =
    let part = i_cell / dim in
    List.fold (List.nth_exn parts part) ~init:0. ~f:(fun acc tn -> acc +. v tn i_cell)
  in
  (* [c[j] := a[j + o1] + a[j + o2] + extra[j]] for each offset pair. *)
  let consumer ?(extra = [ w ]) ~offsets c_ a =
    let j = sym () in
    let reads = List.map offsets ~f:(fun o -> get a [| aff [ (1, j) ] o |]) in
    loop_n j dim
      (set c_
         [| iter j |]
         (List.reduce_exn ~f:add (reads @ List.map extra ~f:(fun tn -> get tn [| iter j |]))))
  in
  let copy dst src =
    let i = sym () in
    loop_n i dim (set dst [| iter i |] (get src [| iter i |]))
  in
  let consumer_ref ~src ~offsets ?(extra = [ w ]) j =
    List.fold offsets ~init:0. ~f:(fun acc o -> acc +. src (j + o))
    +. List.fold extra ~init:0. ~f:(fun acc tn -> acc +. v tn j)
  in
  (* The concat: two sites, then the same index twice, then the cap-equality leg. *)
  let concat_parts = [ [ x; y ]; [ z ] ] in
  let concat_leg ~label ~reverse ~cap ~offsets =
    (LL.virtualize_settings ()).max_inline_fanin <- cap;
    let a = lmk ~dims:[| cells |] ("ma_" ^ label)
    and c_ = cmk ("mc_" ^ label)
    and out = cmk ("mo_" ^ label) in
    let setters = List.mapi concat_parts ~f:(fun part ks -> slice_setter a part ks) in
    let setters = if reverse then List.rev setters else setters in
    let llc = List.reduce_exn ~f:seq (setters @ [ consumer ~offsets c_ a; copy out c_ ]) in
    let name = "vcf_sites_" ^ label in
    let o = optimize ~requests:(stored out @ inputs) ~name llc in
    let expected = Array.init dim ~f:(consumer_ref ~src:(slice_ref concat_parts) ~offsets) in
    (a, c_, o, check_exec ~name ~materialized:[ a; c_ ] ~out ~expected llc o)
  in
  List.iter [ false; true ] ~f:(fun reverse ->
      let order = if reverse then "reverse" else "forward" in
      let prefix = "two-site concat, " ^ order ^ ": " in
      let a, c_, o, exec_ok =
        concat_leg ~label:("cat_" ^ order) ~reverse ~cap:3 ~offsets:[ 0; dim ]
      in
      p
        (prefix ^ "the producer is charged its wider setter (2), virtual at cap 3")
        (fanin o a = 2 && known_virtual o a);
      p
        (prefix
       ^ "the consumer is charged both slices joined with w (4), materialized by the fan-in cap")
        (fanin o c_ = 4 && is_fanin_cap o c_);
      p (prefix ^ "execution matches the reference and the materialized reading") exec_ok);
  (let _, c_, o, exec_ok = concat_leg ~label:"cat_same" ~reverse:false ~cap:3 ~offsets:[ 0; 0 ] in
   p "same-index concat: one cell, charged one slice joined with w (3), virtual at cap 3"
     (fanin o c_ = 3 && known_virtual o c_);
   p "same-index concat: execution matches the reference and the materialized reading" exec_ok);
  (let _, c_, o, exec_ok = concat_leg ~label:"cat_eq" ~reverse:false ~cap:4 ~offsets:[ 0; dim ] in
   p "two-site concat at cap 4: charged 4, virtual" (fanin o c_ = 4 && known_virtual o c_);
   p "two-site concat at cap 4: execution matches the reference and the materialized reading"
     exec_ok);
  (* Tightness: three slices read at two sites cost the widest pair (3), not the union (4). *)
  (let parts = [ [ x; y ]; [ z ]; [ u ] ] in
   (LL.virtualize_settings ()).max_inline_fanin <- 3;
   let a = lmk "ma_three" and c_ = cmk "mc_three" and out = cmk "mo_three" in
   let setters = List.mapi parts ~f:(fun part ks -> slice_setter a part ks) in
   let offsets = [ 0; dim ] in
   let llc = List.reduce_exn ~f:seq (setters @ [ consumer ~extra:[] ~offsets c_ a; copy out c_ ]) in
   let o = optimize ~requests:(stored out @ inputs) ~name:"vcf_sites_three" llc in
   p
     "two sites of a three-slice concat: charged the widest pair of slices (3), not their union \
      (4), virtual at cap 3"
     (fanin o c_ = 3 && known_virtual o c_);
   p
     "two sites of a three-slice concat: execution matches the reference and the materialized \
      reading"
     (check_exec ~name:"vcf_sites_three" ~materialized:[ a; c_ ] ~out
        ~expected:(Array.init dim ~f:(consumer_ref ~src:(slice_ref parts) ~offsets ~extra:[]))
        llc o));
  (* The select over two slices, read at [j] and [j+dim]. *)
  let where_at cond then_ else_ =
    LL.Ternop (Ir.Ops.Where, (cond, single), (then_, single), (else_, single))
  in
  let select ~inverted idx =
    let xy = add (get x idx) (get y idx) in
    if inverted then where_at (LL.Unop (Ir.Ops.Not, (get m idx, single))) (get z idx) xy
    else where_at (get m idx) xy (get z idx)
  in
  let select_ref i = if Float.(m_vals.(i) <> 0.) then v x i +. v y i else v z i in
  List.iter [ false; true ] ~f:(fun blends ->
      List.iter [ false; true ] ~f:(fun inverted ->
          let spelling = if inverted then "inverted" else "plain" in
          let reading = if blends then "blended" else "short-circuiting" in
          let label = (if blends then "blend_" else "branch_") ^ spelling in
          (LL.virtualize_settings ()).max_inline_fanin <- 4;
          let p_ = lmk ~dims:[| cells |] ("mp_" ^ label)
          and c_ = cmk ("mq_" ^ label)
          and out = cmk ("mr_" ^ label) in
          let producer =
            let i = sym () in
            loop_n i cells (set p_ [| iter i |] (select ~inverted [| iter i |]))
          in
          let offsets = [ 0; dim ] in
          let llc = List.reduce_exn ~f:seq [ producer; consumer ~offsets c_ p_; copy out c_ ] in
          let name = "vcf_sites_sel_" ^ label in
          let o = optimize ~requests:(stored out @ inputs) ~blends_value_selects:blends ~name llc in
          let prefix = Printf.sprintf "two-site select, %s, %s: " reading spelling in
          p
            (prefix
            ^
            if blends then "the producer is charged the union of its arms (4), virtual at cap 4"
            else "the producer is charged its wider arm (3), virtual at cap 4")
            ((fanin o p_ = if blends then 4 else 3) && known_virtual o p_);
          p
            (prefix
           ^ "the consumer is charged both arms joined with w (5), materialized by the fan-in cap")
            (fanin o c_ = 5 && is_fanin_cap o c_);
          p
            (prefix ^ "execution matches the reference and the materialized reading")
            (check_exec ~blends ~name ~materialized:[ p_; c_ ] ~out
               ~expected:(Array.init dim ~f:(consumer_ref ~src:select_ref ~offsets))
               llc o)));
  (* An iterated site: [c[j] := 0], then [c[j] += a[k] + w[j]] over [k < 2*dim] -- one read of a
     cell of [c] replays the reduction, so both slices: [{x,y,z,w}] = 4 across cap 3. Each cell of
     [a] is read [dim] times, past the visit cap's default of 1, which would land on [a] first (see
     the landing legs below) and reset [c]'s fan-in: the leg lifts the visit cap to [dim], so [a] is
     inlined and the fan-in guard is what decides [c]. *)
  let reducer c_ a =
    let j = sym () and k = sym () in
    seq
      (loop_n j dim (set c_ [| iter j |] (LL.Constant 0.)))
      (let j = sym () in
       loop_n j dim
         (loop_n k cells
            (set c_
               [| iter j |]
               (add (get c_ [| iter j |]) (add (get a [| iter k |]) (get w [| iter j |]))))))
  in
  let reduction_ref ~src =
    let total = List.sum (module Float) (List.init cells ~f:Fn.id) ~f:src in
    Array.init dim ~f:(fun j -> total +. (Float.of_int cells *. v w j))
  in
  let reduced = reduction_ref ~src:(slice_ref concat_parts) in
  let saved_visits = (LL.virtualize_settings ()).max_visits in
  ((LL.virtualize_settings ()).max_inline_fanin <- 3;
   (LL.virtualize_settings ()).max_visits <- dim;
   let a = lmk ~dims:[| cells |] "ma_red" and c_ = cmk "mc_red" and out = cmk "mo_red" in
   let setters = List.mapi concat_parts ~f:(fun part ks -> slice_setter a part ks) in
   let llc = List.reduce_exn ~f:seq (setters @ [ reducer c_ a; copy out c_ ]) in
   let o = optimize ~requests:(stored out @ inputs) ~name:"vcf_sites_red" llc in
   p "a reduction over a concat's two slices, visit cap at dim: the concat is inlined"
     (known_virtual o a && count_get o a = 0);
   no_footprint_scratch
     "a reduction over a concat's two slices, visit cap at dim: no cap landed on footprint scratch"
     o;
   p
     "a reduction over a concat's two slices: charged both slices joined with w (4), materialized \
      by the fan-in cap"
     (fanin o c_ = 4 && is_fanin_cap o c_);
   p
     "a reduction over a concat's two slices: execution matches the reference and the materialized \
      reading"
     (check_exec ~name:"vcf_sites_red" ~materialized:[ a; c_ ] ~out ~expected:reduced llc o);
   (LL.virtualize_settings ()).max_visits <- saved_visits);
  (* The landing rule the leg above steps around (gh-ocannl-616, [Low_level.decide_placements]'s
     [land_on_cap]): at the default visit cap, the reduction's [dim] reads of each cell of [a] trip
     it, and WHERE it lands depends on [a]'s size. Sized exactly [2*dim], the reader's box holds as
     many cells as [a] has, so the footprint form is no cheaper and [a] is materialized whole, with
     the visit cap's provenance. Allocated [3*dim] and written over [2*dim], the box holds fewer
     cells than [a]: [a] is footprint-scoped, every read served from one scratch node (the
     [footprint] namespace) of the box's [2*dim] cells. [c] is explicitly materialized to observe
     the scratch reading and its charge. *)
  let saved_footprint = (LL.virtualize_settings ()).footprint_materialization in
  List.iter
    [ cells; 3 * dim ]
    ~f:(fun size ->
      (LL.virtualize_settings ()).max_inline_fanin <- 3;
      (LL.virtualize_settings ()).max_visits <- 1;
      (LL.virtualize_settings ()).footprint_materialization <- true;
      let label = Printf.sprintf "land%d" size in
      let a = lmk ~dims:[| size |] ("ma_" ^ label) and c_ = cmk ("mc_" ^ label) in
      let setters = List.mapi concat_parts ~f:(fun part ks -> slice_setter a part ks) in
      let llc = List.reduce_exn ~f:seq (setters @ [ reducer c_ a ]) in
      let name = "vcf_sites_" ^ label in
      let o = optimize ~requests:(stored c_ @ inputs) ~name llc in
      let scratches = footprint_scratches o in
      let prefix = Printf.sprintf "the visit cap on a %d-cell concat read over %d: " size cells in
      if size = cells then (
        p
          (prefix ^ "materialized whole, with the visit cap's provenance")
          (known_non_virtual o a
          && Option.equal Tn.equal_provenance (rejection_code o a) (Some Tn.Visit_cap));
        no_footprint_scratch (prefix ^ "no node of the routine is footprint scratch") o)
      else
        p
          (prefix
         ^ "footprint-scoped: virtual, read only through one scratch shaped like the read box")
          (known_virtual o a
          && count_get o a = 0
          &&
          match scratches with
          | [ s ] ->
              Array.equal Int.equal (Tn.dims_array s) [| cells |]
              && count_set o s = 1
              && count_get o s = 1
          | _ -> false);
      p (prefix ^ "the reduction charges two loads (concat and w)") (fanin o c_ = 2);
      p
        (prefix ^ "execution matches the reference and the materialized reading")
        (check_exec ~name ~materialized:[ a ] ~out:c_ ~expected:reduced llc o));
  let exact_observed ~label ~cap ~inline ~persistent ~transitive =
    (LL.virtualize_settings ()).max_inline_fanin <- cap;
    let a = lmk ~dims:[| cells |] ("ma_exact_" ^ label)
    and b = cmk ("mb_exact_" ^ label)
    and c_ = cmk ("mc_exact_" ^ label)
    and out = cmk ("mo_exact_" ^ label) in
    let requests =
      stored out @ inputs @ [ (c_, Tn.Observe) ] @ if persistent then [ (a, Tn.Observe) ] else []
    in
    let setters = List.mapi concat_parts ~f:(fun part ks -> slice_setter a part ks) in
    let readers = if transitive then [ reducer b a; copy c_ b ] else [ reducer c_ a ] in
    let llc = List.reduce_exn ~f:seq (setters @ readers @ [ copy out c_ ]) in
    let name = "vcf_sites_exact_observed_" ^ label in
    let mat_name = name ^ "_mat" in
    let mat = optimize ~requests ~materialized:[ a; b; c_ ] ~name:mat_name llc in
    let got_mat = execute ~name:mat_name mat ~seed:(seed out) ~read:[ c_; out ] in
    let opt_ctx = LL.empty_optimize_ctx () in
    let opt_ctx =
      if inline then LL.decide_search opt_ctx [ (c_, Tn.Search_request.Inline) ] else opt_ctx
    in
    let o = optimize_in ~requests opt_ctx ~name llc in
    let ctx = run ~name o ~seed:(seed out) in
    let what = "observed reduction over the exact-size concat (" ^ label ^ ")" in
    p
      (what ^ ": the visit cap materializes the concat whole")
      (Option.equal Tn.equal_provenance (rejection_code o a) (Some Tn.Visit_cap));
    no_footprint_scratch (what ^ ": the routine uses no footprint scratch") o;
    if persistent then
      p
        (what ^ ": the reader can replay the persistent concat")
        (match Context.observability ctx c_ with Recomputable -> true | _ -> false)
    else (
      p (what ^ ": the concat is routine-local scratch") (linked_local ctx a);
      p
        (what ^ ": the reader materializes for host observation")
        (Option.equal Tn.equal_provenance (rejection_code o c_)
           (Some Tn.Observed_reader_reads_local)));
    if transitive then
      p (what ^ ": the unobserved intermediate reader stays virtual") (known_virtual o b);
    p
      (what ^ ": the materialized reference matches the expected values")
      (same got_mat [ reduced; reduced ]);
    p
      (what ^ ": the observed reader and its copy read back like the materialized reference")
      (match Context.observability ctx c_ with
      | Stored | Recomputable -> same (List.map [ c_; out ] ~f:(Context.get_values ctx)) got_mat
      | verdict ->
          Option.iter (Context.observability_tag verdict) ~f:(Stdio.eprintf "%s\n");
          false)
  in
  exact_observed ~label:"default" ~cap:saved_cap ~inline:false ~persistent:false ~transitive:false;
  exact_observed ~label:"cap_off" ~cap:(-1) ~inline:false ~persistent:false ~transitive:false;
  exact_observed ~label:"inline" ~cap:saved_cap ~inline:true ~persistent:false ~transitive:false;
  exact_observed ~label:"transitive" ~cap:saved_cap ~inline:false ~persistent:false ~transitive:true;
  exact_observed ~label:"persistent" ~cap:saved_cap ~inline:false ~persistent:true ~transitive:false;
  let gather a dst =
    let j = sym () in
    loop_n j dim
      (set dst
         [| iter j |]
         (LL.Get_dynamic
            {
              tn = a;
              idcs = Idx.Index_vec.singleton (fixed 0);
              dyn_axis = 0;
              dyn_value = (get m [| iter j |], single);
            }))
  in
  (* The gather forces [a] to a buffer after [c_] has captured its computation. Retaining the last
     value of [c_] for observation must also preserve the earlier value [early] captured. *)
  (let a = cmk "ma_late" and c_ = cmk "mc_late" and out = cmk "mo_late" in
   let early = cmk "me_late" and sink = cmk "msink_late" in
   let requests = stored out @ stored sink @ inputs @ [ (c_, Tn.Observe); (early, Tn.Observe) ] in
   let i = sym () in
   let producer =
     loop_n i dim (set a [| iter i |] (add (get x [| iter i |]) (get y [| iter i |])))
   in
   let llc =
     List.reduce_exn ~f:seq
       [ producer; copy c_ x; copy early c_; copy c_ a; copy out early; gather a sink ]
   in
   let name = "vcf_sites_observed_late" in
   let opt_ctx = LL.empty_optimize_ctx () in
   let opt_ctx = LL.decide_search opt_ctx [ (a, Tn.Search_request.Inline) ] in
   let o = optimize_in ~requests opt_ctx ~name llc in
   (* Segment fission sees the reader as a crossing value. Its device placement must preserve the
      provenance that lets a later host replay keep the earlier capture. *)
   let o =
     match
       Tn.Placements.propose o.LL.optimize_ctx.placements c_ On_device
         (Tn.Site "177:fission-multi-segment")
     with
     | Ok placements -> { o with LL.optimize_ctx = { o.LL.optimize_ctx with placements } }
     | Error refusal -> failwith (Sexp.to_string (Tn.Placements.sexp_of_refusal refusal))
   in
   let seed = (sink, blank dim) :: seed out in
   let ctx = run ~name o ~seed in
   let mat_name = name ^ "_mat" in
   let mat = optimize ~requests ~materialized:[ a; c_; early ] ~name:mat_name llc in
   let got_mat = execute ~name:mat_name mat ~seed ~read:[ c_; out; sink ] in
   let expected = Array.init dim ~f:(fun i -> v x i +. v y i) in
   let gathered = Array.init dim ~f:(fun i -> expected.(Float.to_int m_vals.(i))) in
   p "late gather: the gather forces the producer to routine-local scratch"
     (linked_local ctx a
     && Option.equal Tn.equal_provenance (rejection_code o a) (Some Tn.Surviving_read));
   p "late gather: the reader that captured the earlier value stays virtual" (known_virtual o early);
   p "late gather: the materialized reference matches the expected values"
     (same got_mat [ expected; Array.init dim ~f:(v x); gathered ]);
   p "late gather: the stored reader and downstream outputs match the materialized reference"
     (match Context.observability ctx c_ with
     | Stored -> same (List.map [ c_; out; sink ] ~f:(Context.get_values ctx)) got_mat
     | _ -> false);
   p "late gather: the earlier capture still replays its original value after fission"
     (match Context.observability ctx early with
     | Recomputable -> same [ Context.get_values ctx early ] [ Array.init dim ~f:(v x) ]
     | _ -> false));
  (* The outer gather leaves a persistent buffer. Its discarded scope body used to load [a]. *)
  (let a = cmk "ma_late_shield" and bridge = cmk "mb_late_shield" and c_ = cmk "mc_late_shield" in
   let out = cmk "mo_late_shield" and s1 = cmk "ms1_late_shield" and s2 = cmk "ms2_late_shield" in
   let requests =
     stored out @ stored s1 @ stored s2 @ inputs @ [ (bridge, Tn.Observe); (c_, Tn.Observe) ]
   in
   let llc =
     List.reduce_exn ~f:seq
       [ copy a x; copy bridge a; copy c_ bridge; copy out c_; gather a s1; gather bridge s2 ]
   in
   let name = "vcf_sites_observed_late_shield" in
   let opt_ctx = LL.empty_optimize_ctx () in
   let opt_ctx =
     LL.decide_search opt_ctx [ (a, Tn.Search_request.Inline); (bridge, Tn.Search_request.Inline) ]
   in
   let o = optimize_in ~requests opt_ctx ~name llc in
   let seeds = (s1, blank dim) :: (s2, blank dim) :: seed out in
   let ctx = run ~name o ~seed:seeds in
   let mat_name = name ^ "_mat" in
   let mat = optimize ~requests ~materialized:[ a; bridge; c_ ] ~name:mat_name llc in
   let read = [ c_; out; s1; s2 ] in
   let got_mat = execute ~name:mat_name mat ~seed:seeds ~read in
   let expected = Array.init dim ~f:(v x) in
   let gathered = Array.init dim ~f:(fun i -> expected.(Float.to_int m_vals.(i))) in
   p "late gathers: the outer buffer shields the routine-local scratch"
     (linked_local ctx a
     && match Context.observability ctx bridge with Stored -> true | _ -> false);
   p "late gathers: the reader replays the persistent buffer and matches the materialized reading"
     (match Context.observability ctx c_ with
     | Recomputable ->
         same got_mat [ expected; expected; gathered; gathered ]
         && same (List.map read ~f:(Context.get_values ctx)) got_mat
     | _ -> false));
  (* The visit-cap landing still costs one load if [c] is inlined: a stored reader cannot refer to
     routine-private scratch, so [a] retracts to the visit cap's whole buffer. *)
  ((LL.virtualize_settings ()).max_inline_fanin <- 3;
   let a = lmk ~dims:[| 3 * dim |] "ma_footprint"
   and c_ = cmk "mc_footprint"
   and out = cmk "mo_footprint" in
   let concat =
     List.mapi concat_parts ~f:(fun part ks -> slice_setter a part ks) |> List.reduce_exn ~f:seq
   in
   let reader = seq (reducer c_ a) (copy out c_) in
   let llc = seq concat reader in
   let name = "vcf_sites_footprint" in
   let o = optimize ~requests:(stored out @ inputs) ~name llc in
   p "a visit-capped footprint concat and w cost two loads, so the reduction stays virtual"
     (fanin o c_ = 2 && known_virtual o c_);
   p "the virtual reduction reads the concat's visit-cap buffer"
     (count_get o a = 1 && Option.equal Tn.equal_provenance (rejection_code o a) (Some Tn.Visit_cap));
   no_footprint_scratch "the virtual reduction leaves no footprint scratch" o;
   p "the virtual reduction matches the reference and the materialized reading"
     (check_exec ~name ~materialized:[ a; c_ ] ~out ~expected:reduced llc o);
   (* An inherited footprint has no whole buffer to fall back to, so routine B must budget the loads
      of the inline reading. Use one contiguous setter: an inherited concat's separate guards cannot
      prove coverage at the iterated read. *)
   let i = sym () in
   let producer =
     loop_n i cells
       (let at = [| iter i |] in
        set a at (add (add (get x at) (get y at)) (get z at)))
   in
   let expected = reduction_ref ~src:(fun i -> v x i +. v y i +. v z i) in
   let ctx = LL.empty_optimize_ctx () in
   let o_a, o_a_next = optimize_chain ~requests:inputs ctx ~name:"vcf_sites_footprint_a" producer in
   let name = "vcf_sites_footprint_b" in
   let o_b = optimize_in ~requests:(stored out @ inputs) o_a_next ~name reader in
   p "an inherited footprint can inline, so its reduction is charged four loads and capped"
     (known_virtual o_a a && fanin o_b c_ = 4 && is_fanin_cap o_b c_);
   p "the capped reduction reads the inherited producer through one footprint scratch"
     (count_get o_b a = 0
     && match footprint_scratches o_b with [ s ] -> count_get o_b s = 1 | _ -> false);
   p "the inherited-footprint reduction matches the reference and the materialized reading"
     (check_exec ~name ~materialized:[ a; c_ ] ~out ~expected (seq producer reader) o_b);
   (* A host read has to work after the concat's routine-local fallback buffer is gone, in every
      configuration that could leave the reader virtual (gh-ocannl-2364): at the default fan-in cap,
      with the cap disabled, and under an explicit [Inline] preference on the reader. The guard is a
      readback verdict, not a cap, so it lands the reader [159:footprint-observed-reader] in each (a
      site, which offers placement search no flip, where a cap provenance would); without it the
      reader stays virtual over the visit cap's [Local] buffer and the read is refused as
      [Unobservable_local]. *)
   let requests = stored out @ inputs @ [ (c_, Tn.Observe) ] in
   let mat_name = "vcf_sites_footprint_observed_mat" in
   let mat = optimize ~requests ~materialized:[ a; c_ ] ~name:mat_name llc in
   let got_mat = execute ~name:mat_name mat ~seed:(seed out) ~read:[ c_; out ] in
   let observed_reader = Some (Tn.Site "159:footprint-observed-reader") in
   let observed_leg ~label ~what opt_ctx =
     let name = "vcf_sites_footprint_observed" ^ label in
     let o = optimize_in ~requests opt_ctx ~name llc in
     let ctx = run ~name o ~seed:(seed out) in
     p
       (what ^ ": the observed reduction is materialized as a footprint-observed reader")
       (known_non_virtual o c_
       && Option.equal Tn.equal_provenance (rejection_code o c_) observed_reader);
     p
       (what ^ ": the observed reduction and its output read back like the materialized reading")
       (match Context.observability ctx c_ with
       | Stored | Recomputable -> same (List.map [ c_; out ] ~f:(Context.get_values ctx)) got_mat
       | _ -> false)
   in
   observed_leg ~label:"" ~what:"at the default fan-in cap" (LL.empty_optimize_ctx ());
   (* Over the cap (its charge, [a] and [w], is 2), the verdict still takes precedence: a cap
      landing would offer an [`Inline] flip the verdict then refuses. *)
   (LL.virtualize_settings ()).max_inline_fanin <- 1;
   observed_leg ~label:"_over_cap" ~what:"over the fan-in cap" (LL.empty_optimize_ctx ());
   (LL.virtualize_settings ()).max_inline_fanin <- -1;
   observed_leg ~label:"_cap_off" ~what:"with the fan-in cap disabled" (LL.empty_optimize_ctx ());
   (LL.virtualize_settings ()).max_inline_fanin <- 3;
   let inline_ctx = LL.empty_optimize_ctx () in
   let inline_ctx = LL.decide_search inline_ctx [ (c_, Tn.Search_request.Inline) ] in
   observed_leg ~label:"_inline" ~what:"under an explicit Inline preference on the reader"
     inline_ctx;
   (* The guard overrides the one-hot selector exemption by the same argument as [Inline]: an
      observable selector [s[j,k] := (k = a[j])] is exempt from the heuristic caps (so
      [rewrite_one_hot_reductions] could fire on it), yet a virtual reading of it would retract the
      footprint to the visit cap's [Local] buffer just the same. Each cell of [a] is read [cells]
      times, past the default visit cap, and [a] is allocated [3*dim] over a [2*dim] read box, so
      the cap lands on footprint scratch. [a]'s cells are a permutation of [0, cells), so the
      selector is a permutation matrix: each row's one sits in a different column. *)
   let omk = node_factory ~first_id:9360 ~dims:[| cells; cells |] () in
   (* [(3i + 1) mod cells]: 3 is coprime to [cells], so a permutation of [0, cells), and not an
      involution (0 -> 1 -> 4), so the matrix is not symmetric and a transposed read of the selector
      shows. The second, constant index puts the 1 inside the modulus. *)
   let perm i = weighted ~weights:[| 3; 1 |] ~modulus:cells ~offset:0. ~stride:1. [| i; 1 |] in
   let h = lmk "mh_onehot" and g = lmk "mg_onehot" in
   let a = lmk "ma_onehot" and s = omk "ms_onehot" and out = omk "mo_onehot" in
   let requests = stored h @ stored g @ stored out @ [ (s, Tn.Observe) ] in
   let g_vals =
     Array.init (3 * dim) ~f:(fun i ->
         weighted ~weights:[| 1 |] ~modulus:2 ~offset:1. ~stride:1. [| i |])
   in
   let h_vals = Array.init (3 * dim) ~f:(fun i -> perm i -. g_vals.(i)) in
   let onehot_seed =
     [ (s, blank (cells * cells)); (out, blank (cells * cells)); (h, h_vals); (g, g_vals) ]
   in
   let producer =
     let i = sym () in
     loop_n i cells (set a [| iter i |] (add (get h [| iter i |]) (get g [| iter i |])))
   in
   let selector =
     let j = sym () and k = sym () in
     loop_n j cells
       (loop_n k cells
          (set s
             [| iter j; iter k |]
             (LL.Binop (Ir.Ops.Cmpeq, (embed k, single), (get a [| iter j |], single)))))
   in
   let copy2 =
     let j = sym () and k = sym () in
     loop_n j cells (loop_n k cells (set out [| iter j; iter k |] (get s [| iter j; iter k |])))
   in
   let llc = List.reduce_exn ~f:seq [ producer; selector; copy2 ] in
   let expected =
     Array.init (cells * cells) ~f:(fun c ->
         if Float.equal (Float.of_int (c % cells)) (perm (c / cells)) then 1. else 0.)
   in
   let name = "vcf_sites_footprint_onehot" in
   (LL.virtualize_settings ()).max_visits <- 1;
   let o = optimize ~requests ~name llc in
   let what = "an observable one-hot selector over a cap-backed footprint" in
   p
     (what ^ ": the selector is a one-hot producer, exempt from the heuristic caps")
     (let traced = Map.find_exn o.LL.traced_store s in
      traced.LL.prefers_virtual_one_hot && not traced.LL.has_non_one_hot_setter);
   p
     (what ^ ": the producer is read only through one footprint scratch")
     (known_virtual o a
     && count_get o a = 0
     && match footprint_scratches o with [ sc ] -> count_get o sc = 1 | _ -> false);
   p
     (what ^ ": the selector is materialized as a footprint-observed reader")
     (known_non_virtual o s && Option.equal Tn.equal_provenance (rejection_code o s) observed_reader);
   let ctx = run ~name o ~seed:onehot_seed in
   let mat_name = name ^ "_mat" in
   let mat = optimize ~requests ~materialized:[ a; s ] ~name:mat_name llc in
   let got_mat = execute ~name:mat_name mat ~seed:onehot_seed ~read:[ s; out ] in
   p
     (what ^ ": the selector and its copy read back like the reference and the materialized reading")
     (match Context.observability ctx s with
     | Stored | Recomputable ->
         let got = List.map [ s; out ] ~f:(Context.get_values ctx) in
         same got [ expected; expected ] && same got got_mat
     | _ -> false));
  (LL.virtualize_settings ()).max_visits <- saved_visits;
  (LL.virtualize_settings ()).footprint_materialization <- saved_footprint;
  (* Across routines: A commits the concat and its two-site reader [c] [Virtual] with the cap off;
     B's [d := c + w] replays [c]'s stored computation, read through [read_charge_of_proc]. The
     stored computation already carries [a] inlined at both sites, so its loads name both slices and
     the base charged it right too: this leg pins the replay, not the multiplicity (the collector's
     own stored-computation claim is in [access_fold]). *)
  let a = lmk ~dims:[| cells |] "ma_x"
  and c_ = cmk "mc_x"
  and d = cmk "md_x"
  and out = cmk "mo_x" in
  let ctx = LL.empty_optimize_ctx () in
  (LL.virtualize_settings ()).max_inline_fanin <- -1;
  let offsets = [ 0; dim ] in
  let setters = List.mapi concat_parts ~f:(fun part ks -> slice_setter a part ks) in
  let o_a, o_a_next =
    optimize_chain ~requests:inputs ctx ~name:"vcf_sites_x_a"
      (List.reduce_exn ~f:seq (setters @ [ consumer ~extra:[] ~offsets c_ a ]))
  in
  (LL.virtualize_settings ()).max_inline_fanin <- 3;
  let o_b =
    optimize_in
      ~requests:(stored out @ inputs)
      o_a_next ~name:"vcf_sites_x_b"
      (seq (consumer ~offsets:[ 0 ] d c_) (copy out d))
  in
  p "cross-routine two-site read: routine A commits the concat and its reader virtual"
    (known_virtual o_a a && known_virtual o_a c_);
  p
    "cross-routine two-site read: the stored reader is charged both slices (3), so B's consumer \
     with w (4) is materialized by the fan-in cap"
    (fanin o_b c_ = 3 && fanin o_b d = 4 && is_fanin_cap o_b d);
  let got = execute ~name:"vcf_sites_x_b" o_b ~seed:(seed out) ~read:[ out ] in
  let src = slice_ref concat_parts in
  p "cross-routine two-site read: execution matches the reference"
    (same got [ Array.init dim ~f:(fun j -> src j +. src (j + dim) +. v w j) ])

(* === Shared by phases 13 and 14: a concat [a] = [{x,y}] | [{z}] over [2*dim] cells and a few more
   leaves, every leaf varying with its identity and its cell, away from zero. Every node is sized
   exactly to the cells the phases write or read: spare cells move where a cap lands (phase 12's
   landing legs), so a leg that reaches the fan-in guard past the visit cap lifts the cap explicitly
   instead. === *)

type seq_fixture = {
  sx : Tn.t;
  sy : Tn.t;
  sz : Tn.t;
  su : Tn.t;
  sv : Tn.t;
  sw : Tn.t;
  sm : Tn.t;
  sn : Tn.t;
  sval : Tn.t -> int -> float;
  inputs : (Tn.t * Tn.request) list;
  sseed : ?n:int -> Tn.t -> (Tn.t * float array) list;
}

let seq_fixture ~first_id =
  let mk = node_factory ~first_id ~dims:[| 2 * dim |] () in
  let sx = mk "sx" and sy = mk "sy" and sz = mk "sz" and su = mk "su" and sv = mk "sv" in
  let sw = mk "sw" and sm = mk "sm" and sn = mk "sn" in
  let leaves = [ sx; sy; sz; su; sv; sw ] in
  let inputs = List.concat_map (sm :: sn :: leaves) ~f:stored in
  let vals k = Array.init (2 * dim) ~f:(fun i -> Float.of_int ((100 * (k + 1)) + i + 1)) in
  (* Masks taking both values within each slice: [m] the cell's parity, [n] that of slice plus
     offset -- equal to [m] in the first slice, its negation in the second. *)
  let m_vals =
    Array.init (2 * dim) ~f:(fun i ->
        weighted ~weights:[| 1 |] ~modulus:2 ~offset:0. ~stride:1. [| i |])
  in
  let n_vals =
    Array.init (2 * dim) ~f:(fun i ->
        weighted ~weights:[| 1; 1 |] ~modulus:2 ~offset:0. ~stride:1. [| i / dim; i % dim |])
  in
  let sval tn i =
    if Tn.equal tn sm then m_vals.(i)
    else if Tn.equal tn sn then n_vals.(i)
    else
      match List.findi leaves ~f:(fun _ l -> Tn.equal l tn) with
      | Some (k, _) -> (vals k).(i)
      | None -> assert false
  in
  let sseed ?(n = 2 * dim) out =
    (out, blank n) :: (sm, m_vals) :: (sn, n_vals) :: List.mapi leaves ~f:(fun k tn -> (tn, vals k))
  in
  { inputs; sx; sy; sz; su; sv; sw; sm; sn; sval; sseed }

(* [a]'s slice [part] := the sum of [ks] there. *)
let slice_sum a part ks =
  let i = sym () in
  let idx = aff [ (1, i) ] (part * dim) in
  loop_n i dim
    (set a [| idx |] (List.reduce_exn ~f:add (List.map ks ~f:(fun tn -> get tn [| idx |]))))

let copy_cells ~cells dst src =
  let i = sym () in
  loop_n i cells (set dst [| iter i |] (get src [| iter i |]))

let fanin_of (o : LL.optimized) tn = (Map.find_exn o.traced_store tn).LL.inline_fanin

let fanin_capped o tn =
  Option.equal Tn.equal_provenance (rejection_code o tn) (Some Tn.Inline_fanin_cap)

(* [out] after [o], against [expected] and against the reading materializing [materialized]. *)
let parity ?blends ~requests ~name ~seed ~materialized ~out ~expected llc o =
  let got = execute ~name o ~seed ~read:[ out ] in
  let mat_name = name ^ "_mat" in
  let mat = optimize ~requests ?blends_value_selects:blends ~materialized ~name:mat_name llc in
  let got_mat = execute ~name:mat_name mat ~seed ~read:[ out ] in
  same got [ expected ] && same got got_mat

(* === Phase 13: a cell's setters replay in sequence (gh-ocannl-2228) ===

   The inliner replays every setter whose write covers the read cell: [c := w] then [c += a[k]] runs
   both. So setters are charged per write-overlap group, the union along a group and the maximum
   across groups. The issue's reduction: [c[j] := w[j]], then [c[j] += a[k]] over both slices of the
   concat -- [{w,x,y,z}] = 4, where the per-setter maximum charged 3 and kept [c] virtual at cap 3.
   A plain chain [c := x+y; c += y+z; c += z+w] costs [{x,y,z,w}] = 4 (shared inputs once), where
   the maximum was 2. Controls: at a cap equal to the charge the node stays virtual; two slice
   groups, each its own init/update chain, cost the wider group (3), never the blanket union (5); a
   broad init bridging two disjoint updates is charged their whole union (4, the stated conservative
   boundary, where a cell runs at most 3). Across routines, a stored init and stored update replay
   together: the later routine's reader is charged 4, while a stored concat's disjoint components
   stay apart: a one-site reader is charged one slice. Every leg executes against a reference and a
   materialized reading. *)

let phase13 () =
  with_virtualize_settings (virtualize_settings_snapshot ()) @@ fun () ->
  let f = seq_fixture ~first_id:9400 in
  let cmk = node_factory ~first_id:9450 ~dims:[| 2 * dim |] () in
  (* The reduction's nodes: one cell per [j < dim]. Its concat is [cmk]'s, sized exactly to the
     [2*dim] cells it writes. *)
  let rmk = node_factory ~first_id:9480 ~dims:[| dim |] () in
  let v = f.sval and cells = 2 * dim in
  let concat a = [ slice_sum a 0 [ f.sx; f.sy ]; slice_sum a 1 [ f.sz ] ] in
  let concat_ref i = if i < dim then v f.sx i +. v f.sy i else v f.sz i in
  (* [c[j] := w[j]], then [c[j] += a[k]] over [k < cells]. *)
  let init_reduce c a =
    let j = sym () and j' = sym () and k = sym () in
    [
      loop_n j dim (set c [| iter j |] (get f.sw [| iter j |]));
      loop_n j' dim
        (loop_n k cells (set c [| iter j' |] (add (get c [| iter j' |]) (get a [| iter k |]))));
    ]
  in
  let reduce_ref j = v f.sw j +. List.sum (module Float) (List.init cells ~f:Fn.id) ~f:concat_ref in
  (* The reduction reads each cell of [a] [dim] times, past the visit cap's default of 1: as in
     phase 12's reduction leg, the cap is lifted to [dim] so [a] is inlined and the fan-in guard
     decides [c]. At the default, the cap would land on [a] first (materializing it whole: phase
     12's landing legs) and reset [c]'s fan-in. *)
  let saved_visits = (LL.virtualize_settings ()).max_visits in
  List.iter [ 3; 4 ] ~f:(fun cap ->
      (LL.virtualize_settings ()).max_inline_fanin <- cap;
      (LL.virtualize_settings ()).max_visits <- dim;
      let label = Printf.sprintf "red_cap%d" cap in
      let a = cmk ("sa_" ^ label) and c = rmk ("sc_" ^ label) and out = rmk ("so_" ^ label) in
      let requests = stored out @ f.inputs in
      let llc =
        List.reduce_exn ~f:seq (concat a @ init_reduce c a @ [ copy_cells ~cells:dim out c ])
      in
      let name = "vcf_seq_" ^ label in
      let o = optimize ~requests ~name llc in
      let prefix = Printf.sprintf "init then reduction over a concat, cap %d: " cap in
      p
        (prefix ^ "the concat is inlined (visit cap at dim)")
        (known_virtual o a && count_get o a = 0);
      no_footprint_scratch (prefix ^ "no cap landed on footprint scratch") o;
      if cap = 3 then
        p
          (prefix ^ "charged the init and both slices (4), materialized by the fan-in cap")
          (fanin_of o c = 4 && fanin_capped o c)
      else p (prefix ^ "charged 4, virtual at the cap") (fanin_of o c = 4 && known_virtual o c);
      p
        (prefix ^ "execution matches the reference and the materialized reading")
        (parity ~requests ~name ~seed:(f.sseed ~n:dim out) ~materialized:[ a; c ] ~out
           ~expected:(Array.init dim ~f:reduce_ref) llc o);
      (LL.virtualize_settings ()).max_visits <- saved_visits);
  (* The plain chain: three overlapping setters sharing inputs. *)
  let chain c ks_list =
    List.mapi ks_list ~f:(fun n ks ->
        let i = sym () in
        let rhs = List.reduce_exn ~f:add (List.map ks ~f:(fun tn -> get tn [| iter i |])) in
        loop_n i cells (set c [| iter i |] (if n = 0 then rhs else add (get c [| iter i |]) rhs)))
  in
  let chain_ks = [ [ f.sx; f.sy ]; [ f.sy; f.sz ]; [ f.sz; f.sw ] ] in
  let sum_ref ks i = List.fold ks ~init:0. ~f:(fun acc tn -> acc +. v tn i) in
  List.iter [ 3; 4 ] ~f:(fun cap ->
      (LL.virtualize_settings ()).max_inline_fanin <- cap;
      let label = Printf.sprintf "chain_cap%d" cap in
      let c = cmk ("sc_" ^ label) and out = cmk ("so_" ^ label) in
      let requests = stored out @ f.inputs in
      let llc = List.reduce_exn ~f:seq (chain c chain_ks @ [ copy_cells ~cells out c ]) in
      let name = "vcf_seq_" ^ label in
      let o = optimize ~requests ~name llc in
      let prefix = Printf.sprintf "a three-setter update chain, cap %d: " cap in
      if cap = 3 then
        p
          (prefix ^ "charged its four distinct inputs, materialized by the fan-in cap")
          (fanin_of o c = 4 && fanin_capped o c)
      else p (prefix ^ "charged 4, virtual at the cap") (fanin_of o c = 4 && known_virtual o c);
      p
        (prefix ^ "execution matches the reference and the materialized reading")
        (parity ~requests ~name ~seed:(f.sseed out) ~materialized:[ c ] ~out
           ~expected:(Array.init cells ~f:(sum_ref (List.concat chain_ks)))
           llc o));
  (LL.virtualize_settings ()).max_inline_fanin <- 3;
  (* Two slice groups, each an init and an update: [{x,y}] and [{z,u,v}]. *)
  let slice_chain c part ks_list =
    List.mapi ks_list ~f:(fun n ks ->
        let i = sym () in
        let idx = aff [ (1, i) ] (part * dim) in
        let rhs = List.reduce_exn ~f:add (List.map ks ~f:(fun tn -> get tn [| idx |])) in
        loop_n i dim (set c [| idx |] (if n = 0 then rhs else add (get c [| idx |]) rhs)))
  in
  (let c = cmk "sc_groups" and out = cmk "so_groups" in
   let requests = stored out @ f.inputs in
   let g0 = [ [ f.sx ]; [ f.sy ] ] and g1 = [ [ f.sz ]; [ f.su; f.sv ] ] in
   let llc =
     List.reduce_exn ~f:seq (slice_chain c 0 g0 @ slice_chain c 1 g1 @ [ copy_cells ~cells out c ])
   in
   let o = optimize ~requests ~name:"vcf_seq_groups" llc in
   p
     "two slice groups, each an init and an update: charged the wider group (3), not their union \
      (5), virtual at cap 3"
     (fanin_of o c = 3 && known_virtual o c);
   p "two slice groups: execution matches the reference and the materialized reading"
     (parity ~requests ~name:"vcf_seq_groups" ~seed:(f.sseed out) ~materialized:[ c ] ~out
        ~expected:
          (Array.init cells ~f:(fun i -> sum_ref (List.concat (if i < dim then g0 else g1)) i))
        llc o));
  (let c = cmk "sc_bridge" and out = cmk "so_bridge" in
   let requests = stored out @ f.inputs in
   let init =
     let i = sym () in
     loop_n i cells (set c [| iter i |] (get f.sw [| iter i |]))
   in
   let updates = [ [ [ f.sx ] ]; [ [ f.sy; f.sz ] ] ] in
   let update part ks =
     let i = sym () in
     let idx = aff [ (1, i) ] (part * dim) in
     loop_n i dim
       (set c [| idx |]
          (add (get c [| idx |])
             (List.reduce_exn ~f:add (List.map ks ~f:(fun tn -> get tn [| idx |])))))
   in
   let llc =
     List.reduce_exn ~f:seq
       ((init :: List.mapi updates ~f:(fun part ks -> update part (List.concat ks)))
       @ [ copy_cells ~cells out c ])
   in
   let o = optimize ~requests ~name:"vcf_seq_bridge" llc in
   p
     "a broad init bridging two disjoint updates: one group, charged its union (4, a cell runs at \
      most 3), materialized by the fan-in cap"
     (fanin_of o c = 4 && fanin_capped o c);
   p "bridged updates: execution matches the reference and the materialized reading"
     (parity ~requests ~name:"vcf_seq_bridge" ~seed:(f.sseed out) ~materialized:[ c ] ~out
        ~expected:
          (Array.init cells ~f:(fun i ->
               v f.sw i +. sum_ref (List.concat (List.nth_exn updates (i / dim))) i))
        llc o));
  (* Across routines: A commits the concat and [c]'s init and update [Virtual] with the cap off; B's
     copy replays both stored components. *)
  (let a = cmk "sa_x" and c = rmk "sc_x" and d = rmk "sd_x" and out = rmk "so_x" in
   let requests = stored out @ f.inputs in
   let ctx = LL.empty_optimize_ctx () in
   (LL.virtualize_settings ()).max_inline_fanin <- -1;
   (* Nothing reads [c] in A, so the reduction's [dim] reads of each cell of [a] are what the visit
      cap sees: lift it there, so A defers the concat too. *)
   (LL.virtualize_settings ()).max_visits <- dim;
   let o_a, o_a_next =
     optimize_chain ~requests:f.inputs ctx ~name:"vcf_seq_x_a"
       (List.reduce_exn ~f:seq (concat a @ init_reduce c a))
   in
   (LL.virtualize_settings ()).max_visits <- saved_visits;
   (LL.virtualize_settings ()).max_inline_fanin <- 3;
   let o_b =
     optimize_in ~requests o_a_next ~name:"vcf_seq_x_b"
       (seq (copy_cells ~cells:dim d c) (copy_cells ~cells:dim out d))
   in
   p "cross-routine init and update: routine A commits the concat and the reduction virtual"
     (known_virtual o_a a && known_virtual o_a c);
   p
     "cross-routine init and update: the stored components replay together, so B's reader is \
      charged 4, materialized by the fan-in cap"
     (fanin_of o_b d = 4 && fanin_capped o_b d);
   let got = execute ~name:"vcf_seq_x_b" o_b ~seed:(f.sseed ~n:dim out) ~read:[ out ] in
   p "cross-routine init and update: execution matches the reference"
     (same got [ Array.init dim ~f:reduce_ref ]));
  (* Control across routines: A commits the concat alone; B's [d[j] := a[j] + w[j]] reads it at one
     site. The stored components write disjoint slices, so they stay apart: [{x,y,w}] = 3, virtual
     at cap 3 -- grouping them would charge [{x,y,z,w}] = 4. *)
  let a = cmk "sa_xd" and d = cmk "sd_xd" and out = cmk "so_xd" in
  let requests = stored out @ f.inputs in
  let ctx = LL.empty_optimize_ctx () in
  (LL.virtualize_settings ()).max_inline_fanin <- -1;
  let o_a, o_a_next =
    optimize_chain ~requests:f.inputs ctx ~name:"vcf_seq_xd_a" (List.reduce_exn ~f:seq (concat a))
  in
  (LL.virtualize_settings ()).max_inline_fanin <- 3;
  let reader =
    let j = sym () in
    loop_n j cells (set d [| iter j |] (add (get a [| iter j |]) (get f.sw [| iter j |])))
  in
  let o_b =
    optimize_in ~requests o_a_next ~name:"vcf_seq_xd_b" (seq reader (copy_cells ~cells out d))
  in
  p "cross-routine disjoint components: routine A commits the concat virtual" (known_virtual o_a a);
  p
    "cross-routine disjoint components: kept apart, so B's one-site reader is charged one slice \
     with w (3), virtual at cap 3"
    (fanin_of o_b d = 3 && known_virtual o_b d);
  let got = execute ~name:"vcf_seq_xd_b" o_b ~seed:(f.sseed out) ~read:[ out ] in
  p "cross-routine disjoint components: execution matches the reference"
    (same got [ Array.init cells ~f:(fun j -> concat_ref j +. v f.sw j) ])

(* === Phase 14: an arm re-reading an enclosing site runs nothing new (gh-ocannl-2228) ===

   [c[j] := a[j] + where m[j] a[j] 1] over the concat: the arm re-reads the cell the statement
   already read, so the cell's one slice runs once -- [{m,x,y}] = 3, where expanding the arm again
   charged [{m,x,y,z}] = 4 and materialized [c] at cap 3. In both select readings and both
   spellings. A nested arm re-reading the statement's site, under a second mask [n]: [{m,n,x,y}] = 4
   at cap 4, where it was 5. Control: an arm reading ANOTHER cell, [a[j+dim]], still runs the other
   slice -- 4, materialized at cap 3. With [c] now inlined, each leg executes against a reference
   and a materialized reading of [a] and [c]. *)

let phase14 () =
  with_virtualize_settings (virtualize_settings_snapshot ()) @@ fun () ->
  let f = seq_fixture ~first_id:9500 in
  let cmk = node_factory ~first_id:9550 ~dims:[| 2 * dim |] () in
  (* A consumer over [j < dim] owns [dim] cells: a node written over part of its cells lands the cap
     on footprint-scoped scratch instead (phase 12's landing legs), with no [Inline_fanin_cap]
     provenance to pin. *)
  let dmk = node_factory ~first_id:9580 ~dims:[| dim |] () in
  let v = f.sval and cells = 2 * dim in
  let concat a = [ slice_sum a 0 [ f.sx; f.sy ]; slice_sum a 1 [ f.sz ] ] in
  let a_ref i = if i < dim then v f.sx i +. v f.sy i else v f.sz i in
  let where_at cond then_ else_ =
    LL.Ternop (Ir.Ops.Where, (cond, single), (then_, single), (else_, single))
  in
  let not_ sc = LL.Unop (Ir.Ops.Not, (sc, single)) in
  let one = LL.Constant 1. in
  (* [select ~inverted cond arm] is [where cond arm 1], or its predicate-inverted, arm-swapped
     spelling. *)
  let select ~inverted cond arm =
    if inverted then where_at (not_ cond) one arm else where_at cond arm one
  in
  let pick cond arm = if Float.(cond <> 0.) then arm else 1. in
  let leg ~label ~blends ~cap ~extent ~rhs ~expected =
    (LL.virtualize_settings ()).max_inline_fanin <- cap;
    let omk = if extent = cells then cmk else dmk in
    let a = cmk ("ra_" ^ label) and c = omk ("rc_" ^ label) and out = omk ("ro_" ^ label) in
    let requests = stored out @ f.inputs in
    let consumer =
      let j = sym () in
      loop_n j extent (set c [| iter j |] (rhs a j))
    in
    let llc = List.reduce_exn ~f:seq (concat a @ [ consumer; copy_cells ~cells:extent out c ]) in
    let name = "vcf_reread_" ^ label in
    let o = optimize ~requests ~blends_value_selects:blends ~name llc in
    let exec_ok =
      parity ~requests ~blends ~name ~seed:(f.sseed ~n:extent out) ~materialized:[ a; c ] ~out
        ~expected:(Array.init extent ~f:expected) llc o
    in
    (c, o, exec_ok)
  in
  List.iter [ false; true ] ~f:(fun blends ->
      List.iter [ false; true ] ~f:(fun inverted ->
          let reading = if blends then "blended" else "short-circuiting" in
          let spelling = if inverted then "inverted" else "plain" in
          let label = (if blends then "blend_" else "branch_") ^ spelling in
          let prefix =
            Printf.sprintf "arm re-reading the statement's cell, %s, %s: " reading spelling
          in
          let c, o, exec_ok =
            leg ~label ~blends ~cap:3 ~extent:cells
              ~rhs:(fun a j ->
                add
                  (get a [| iter j |])
                  (select ~inverted (get f.sm [| iter j |]) (get a [| iter j |])))
              ~expected:(fun j -> a_ref j +. pick (v f.sm j) (a_ref j))
          in
          p
            (prefix ^ "charged one slice with the mask (3), inlined at cap 3")
            (fanin_of o c = 3 && known_virtual o c);
          p (prefix ^ "execution matches the reference and the materialized reading") exec_ok));
  (let c, o, exec_ok =
     leg ~label:"nested" ~blends:false ~cap:4 ~extent:cells
       ~rhs:(fun a j ->
         add
           (get a [| iter j |])
           (where_at
              (get f.sm [| iter j |])
              (where_at (get f.sn [| iter j |]) (get a [| iter j |]) one)
              one))
       ~expected:(fun j -> a_ref j +. pick (v f.sm j) (pick (v f.sn j) (a_ref j)))
   in
   p
     "a nested arm re-reading the statement's cell: charged one slice with both masks (4), inlined \
      at cap 4"
     (fanin_of o c = 4 && known_virtual o c);
   p "nested re-read: execution matches the reference and the materialized reading" exec_ok);
  let c, o, exec_ok =
    leg ~label:"other_cell" ~blends:false ~cap:3 ~extent:dim
      ~rhs:(fun a j ->
        add
          (get a [| iter j |])
          (where_at (get f.sm [| iter j |]) (get a [| aff [ (1, j) ] dim |]) one))
      ~expected:(fun j -> a_ref j +. pick (v f.sm j) (a_ref (j + dim)))
  in
  p "an arm reading another cell runs the other slice too (4), materialized by the fan-in cap"
    (fanin_of o c = 4 && fanin_capped o c);
  p "another cell: execution matches the reference and the materialized reading" exec_ok

let () =
  phase1 ();
  phase1b ();
  phase1c ();
  phase1d ();
  phase2 ();
  phase2b ();
  phase2c ();
  phase3 ();
  phase4 ();
  phase5 ();
  phase6 ();
  phase7 ();
  phase8 ();
  phase9 ();
  phase10 ();
  phase11 ();
  phase12 ();
  phase13 ();
  phase14 ()
