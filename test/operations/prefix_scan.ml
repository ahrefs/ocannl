(* The prefix-scan rewrite (gh-ocannl-1758): a reduction whose operand is masked by a triangle along
   one axis -- the cumulative sum written as a lower-triangular selector contraction, tensor puzzle
   7 -- becomes one [Scan_loop] per row. It changes how a value is computed, so every leg compares
   the program with the member ON against the same program with it OFF (the materialized-mask
   reduction), executed, and against a host oracle where the values are exact:

   1. puzzle 7's form under a training step: the forward is a [Forward] scan, the cumsum's backward
   (a suffix sum, with a second contribution into the same gradient) a [Backward] scan; the [n, n]
   selector is no longer written; sibling lowerings share the analysis cache; 2. frontend variants:
   rows, a strict and a reversed triangle, the [where]-selected sum, cummax through [@^^]
   (negative-only, repeated maxima, an empty selected prefix) and the tropical [@^+]; 3. hand-built
   raw lowerings: [Min], the complemented [where], an extent of two, both loop orders, rows, an
   operand stored at f16 or bf16 over an f32 payload, which the scan reads rounded as the store
   rounds it (gh-ocannl-2730); 4. what the recognizer leaves alone, each pinned by structural
   equality of the raw lowering; 5. the tier contract: idempotence, and the documented outcome of an
   infinite payload; 6. the cummax backward (gh-ocannl-1858) under a training step -- the gradient
   gate as a reverse scan, against the composed form and the tie rule written out on the host, over
   repeated, separated, equal, monotone, strict-prefix and suffix inputs; the tropical gate left
   composed; 7. hand-built gates over rows: cummin, a strict and a suffix gate, and the near misses,
   executed; 8. masks in host constants: [ndarray] literals in four orientations and a default
   [NTDSL.init] triangle proven from their data, a near-triangle left alone, and an opted-out
   [NTDSL.init] mask whose data a host write changes after compiling. *)

open Base
open Stdio
module Train = Ocannl.Train
open Ocannl.Nn_blocks.DSL_modules
open Verdict.Claims
module LL = Ir.Low_level
module Tn = Ir.Tnode
module Idx = Ir.Indexing
module Prefix_scan = Ir.Prefix_scan

let backend_name = Context.backend_name (Context.auto ())
let fp_licences = Ir.Low_level.Fp_licence.(fields (of_config ()))

let native_f16 =
  Ir.Ops.equal_prec
    ((Context.codegen_capabilities (Context.auto ())).Ir.Backend_intf.compute_prec Ir.Ops.half)
    Ir.Ops.half

let native_f16_leg = Verdict.leg ~when_:native_f16 ~on:backend_name ()

(* Above the constant-fill limit (16), so inputs are host-initialized data, and distinct from every
   other extent here: a node with two axes of this extent is the selector or a masked operand. *)
let n = 21
let rows = 3

(* {1 Probes} *)

let scans_where ~f (llc : LL.t) =
  Ll_test.count_stmt llc ~f:(function LL.Scan_loop { direction; _ } -> f direction | _ -> false)

let scans llc = scans_where llc ~f:(fun _ -> true)
let forward_scans llc = scans_where llc ~f:(function LL.Forward -> true | LL.Backward -> false)
let backward_scans llc = scans_where llc ~f:(function LL.Backward -> true | LL.Forward -> false)
let scan_steps llc = Ll_test.count_stmt llc ~f:(function LL.Set_local _ -> true | _ -> false)

(* Scan steps folding in their payload through one rounding to [prec], directly over a read of an
   f32 node (or inside an exclusive step's [Where] guard), and nothing else around it
   (gh-ocannl-2730, gh-ocannl-2959): a doubled rounding does not count. *)
let is_rounded_read ~prec = function
  | LL.Round_read (LL.Read_get (src, _), t) ->
      Ir.Ops.equal_prec t prec && Ir.Ops.equal_prec (Lazy.force src.Tn.storage_prec) Ir.Ops.single
  | _ -> false

let rounded_steps ~prec llc =
  Ll_test.count_stmt llc ~f:(function
    | LL.Set_local (_, LL.Binop (_, (LL.Get_local _, _), (rhs, _))) -> (
        is_rounded_read ~prec rhs
        ||
        match rhs with
        | LL.Ternop (Ir.Ops.Where, _, (arm, _), _) -> is_rounded_read ~prec arm
        | _ -> false)
    | _ -> false)

(* Scan steps folding in a computed narrow payload wrapped in a minted [Read_local_scope] at [prec]
   under [Round_read (_, prec)], directly or inside an exclusive step's [Where] guard
   (gh-ocannl-2810). *)
let is_narrow_scope ~prec = function
  | LL.Round_read (LL.Read_local_scope { id; _ }, t) ->
      Ir.Ops.equal_prec t prec && Ir.Ops.equal_prec (Lazy.force id.tn.Tn.storage_prec) prec
  | _ -> false

let rounded_scope_steps ~prec llc =
  Ll_test.count_stmt llc ~f:(function
    | LL.Set_local (_, LL.Binop (_, (LL.Get_local _, _), (rhs, _))) -> (
        is_narrow_scope ~prec rhs
        ||
        match rhs with
        | LL.Ternop (Ir.Ops.Where, _, (arm, _), _) -> is_narrow_scope ~prec arm
        | _ -> false)
    | _ -> false)

let gate_rounded_cmp ~prec ~kind llc =
  let matches = function
    | LL.Round_read (LL.Read_get (src, _), t) ->
        Poly.equal kind `Read && Ir.Ops.equal_prec t prec
        && Ir.Ops.equal_prec (Lazy.force src.Tn.storage_prec) Ir.Ops.single
    | sc -> Poly.equal kind `Scope && is_narrow_scope ~prec sc
  in
  Ll_test.count_scalar llc ~f:(function
    | LL.Binop (Ir.Ops.Cmpeq, (a, _), (b, _)) -> matches a || matches b
    | _ -> false)

(* The nodes the code writes that have two axes of extent [n]. *)
let square_writes (llc : LL.t) =
  LL.affine_accesses llc
  |> List.filter_map ~f:(fun (a : Tn.t Ir.Affine.access) -> Option.some_if a.a_write a.a_tn)
  |> Set.of_list (module Tn)
  |> Set.filter ~f:(fun tn -> Array.count (Tn.dims_array tn) ~f:(fun d -> d = n) >= 2)

let report label (got : float array) =
  eprintf "%s: %s (not part of the golden)\n%!" label
    (String.concat ~sep:" " (Array.to_list (Array.map got ~f:(Printf.sprintf "%.9g"))))

(* Equality of two results, for the pairwise-distinctness claim of leg 0 (never a claim itself). *)
let same_floats a b = Array.length a = Array.length b && Array.for_all2_exn a b ~f:Float.equal
let close_tol ~tol w = Float.(tol *. max 1. (abs w))

(* {1 Host oracles} *)

let prefix ?(inclusive = true) op fill xs =
  let s = ref fill in
  Array.map xs ~f:(fun x ->
      if inclusive then (
        s := op !s x;
        !s)
      else
        let before = !s in
        s := op !s x;
        before)

let suffix ?inclusive op fill xs = Array.rev (prefix ?inclusive op fill (Array.rev xs))
let cumsum ?inclusive xs = prefix ?inclusive ( +. ) 0. xs
let cummax ?inclusive xs = prefix ?inclusive Float.max Float.neg_infinity xs

(* Small integers that vary with the position, change sign and repeat values; leg 0 derives what the
   bitwise claims rest on. *)
let ints = Array.init n ~f:(fun k -> Float.of_int ((k * 7 % 11) - 4))

(* Non-dyadic values, for the tolerance legs. *)
let reals = Array.init n ~f:(fun k -> Float.(sin (of_int k *. 1.3) *. 3.7))
let weights = Array.init n ~f:(fun o -> Float.of_int (1 + (o * 3 % 7)))
let weights2 = Array.init n ~f:(fun i -> Float.of_int (100 + i))

(* {1 Frontend tensors} *)

let input ?(grad_spec = Tensor.Prohibit_grad) label xs =
  Tensor.term_init xs ~label:[ label ] ~grad_spec ~output_dims:[ Array.length xs ] ()

(* The selector of puzzle 7, [L[i, o] = (i <= o)], from index grids. *)
let lower_triangle () =
  let ri = TDSL.range n and co = TDSL.range n in
  let%op tri = not (co ++ "j=>0j" < ri ++ "i=>i0") in
  tri

(* [L[i, o] = (i < o)]: a strict prefix. *)
let strict_triangle () =
  let ri = TDSL.range n and co = TDSL.range n in
  let%op tri = ri ++ "i=>i0" < co ++ "j=>0j" in
  tri

(* [L[i, o] = (i >= o)]: a suffix. *)
let upper_triangle () =
  let ri = TDSL.range n and co = TDSL.range n in
  let%op tri = not (ri ++ "i=>i0" < co ++ "j=>0j") in
  tri

let resolve comp = Ir.Assignments.resolve_comp (LL.empty_optimize_ctx ()) comp

let raw resolved =
  let open Ir.Assignments in
  to_low_level ~placements:(resolved_placements resolved) (resolved_code resolved)

let inspect (t : Tensor.t) : LL.optimized =
  let comp = Ir.Assignments.with_requests (Ll_test.stored t.value) t.forward in
  Ir.Assignments.lower_resolved ~unoptim_ll_source:None ~ll_source:None ~cd_source:None
    ~name:"probe" [] (resolve comp)

type fwd = { values : float array; optimized : LL.optimized }

(* Run the forward of [build ()] with the rewrite [on] or off. *)
let forward ~on build =
  Tensor.unsafe_reinitialize ();
  Prefix_scan.set_enabled (Some on);
  let t = build () in
  let ctx = Train.forward_once (Context.auto ()) t in
  let values = Context.get_values ctx t.Tensor.value in
  let optimized = inspect t in
  Prefix_scan.set_enabled None;
  { values; optimized }

(* {1 Leg 1: puzzle 7 under a training step} *)

type step = {
  y : float array;
  x_grad : float array;
  optimized : LL.optimized;
  raw : LL.t;  (** The raw lowering, ahead of the rewrite tier. *)
  cache : int * int;  (** Analysis-cache hits and misses of two sibling lowerings of the step. *)
}

(* Puzzle 7's cumulative sum, the default forward of a training step. *)
let puzzle7 x =
  let tri = lower_triangle () in
  let%op y = x +* "i; i o => o" tri in
  y

let training ?(fwd = puzzle7) ?(w = weights) ~on xs =
  Tensor.unsafe_reinitialize ();
  Prefix_scan.set_enabled (Some on);
  let x = input ~grad_spec:Tensor.Require_grad "x" xs in
  let w = input "w" w and w2 = input "w2" weights2 in
  let y = fwd x in
  (* A second contribution into [x.grad]: a scan that overwrote the gradient would lose it. *)
  let%op loss = (y *. w) ++ "... | ... => 0" + ((x *. w2) ++ "... | ... => 0") in
  let x_grad = (Option.value_exn x.Tensor.diff).Tensor.grad in
  let update =
    Ir.Assignments.with_requests
      (Ll_test.stored y.Tensor.value @ Ll_test.stored x_grad)
      (Train.grad_update loss)
  in
  let ctx = Train.init_params (Context.auto ()) Idx.Empty loss in
  let captured = ref None in
  let ctx, routine =
    Context.compile
      ~lowered_transform:(fun o ->
        captured := Some o;
        [ o ])
      ctx update Idx.Empty
  in
  let ctx = Context.run ctx routine in
  let y = Context.get_values ctx y.Tensor.value and x_grad = Context.get_values ctx x_grad in
  let lower () =
    ignore
      (Ir.Assignments.lower_resolved ~unoptim_ll_source:None ~ll_source:None ~cd_source:None
         ~name:"probe_step" [] (resolve update)
        : LL.optimized)
  in
  lower ();
  let h1, m1 = LL.analysis_cache_stats () in
  lower ();
  let h2, m2 = LL.analysis_cache_stats () in
  let raw = raw (resolve update) in
  Prefix_scan.set_enabled None;
  { y; x_grad; optimized = Option.value_exn !captured; raw; cache = (h2 - h1, m2 - m1) }

let () =
  eprintf "backend: %s (not part of the golden)\n%!" backend_name;
  printf "--- with the floating-point licences: %s ---\n"
    (String.concat ~sep:", "
       (List.map fp_licences ~f:(fun (key, on) -> key ^ if on then " on" else " off")));
  printf "--- leg 0: the oracles discriminate ---\n";
  let variants =
    [
      ("inclusive prefix", cumsum ints);
      ("exclusive prefix", cumsum ~inclusive:false ints);
      ("inclusive suffix", suffix ( +. ) 0. ints);
      ("exclusive suffix", suffix ~inclusive:false ( +. ) 0. ints);
    ]
  in
  p_pairwise_distinct "the four cumulative sums of the integer input differ pairwise"
    (List.map variants ~f:snd) ~equal:same_floats ~to_string:(fun _ -> "a cumulative sum");
  (* What the bitwise claims below rest on: every partial sum of every reduction the legs run on
     integer data -- in either form, in any association -- is exact in f32. *)
  (* cc-fp-contract: exact-operands -- every product multiplies by an exact 0/1 selector, and the
     integer data's sums are derived exact below *)
  let exact xs =
    Ll_test.exact_partials ~any_sign:true
      ~sig_bits:(Ir.Ops.significand_bits Ir.Ops.single)
      (Array.to_list xs)
  in
  p "the integer input's partial sums are exact in f32" (exact ints);
  p "the gradient's partial sums are exact in f32" (exact (Array.append weights weights2));
  p_pairwise_distinct "the suffix sums of the weights differ from their prefix sums"
    [ cumsum weights; suffix ( +. ) 0. weights ]
    ~equal:same_floats
    ~to_string:(fun _ -> "a cumulative sum")

let () =
  printf "--- leg 1: puzzle 7 under a training step ---\n";
  let composed = training ~on:false ints in
  let scanned = training ~on:true ints in
  let want_y = cumsum ints in
  let want_grad = Array.map2_exn (suffix ( +. ) 0. weights) weights2 ~f:( +. ) in
  report "rewritten y" scanned.y;
  report "rewritten x.grad" scanned.x_grad;
  p "composed: no scan in the step" (scans composed.optimized.LL.llc = 0);
  p "composed: the step writes the n x n selector"
    (not (Set.is_empty (square_writes composed.optimized.LL.llc)));
  p "rewritten: one forward scan (the cumsum) in the step"
    (forward_scans scanned.optimized.LL.llc = 1);
  p "rewritten: one backward scan (its adjoint, a suffix sum) in the step"
    (backward_scans scanned.optimized.LL.llc = 1);
  p "rewritten: the step writes no n x n node"
    (Set.is_empty (square_writes scanned.optimized.LL.llc));
  p "the raw step, ahead of the tier, holds no scan" (scans scanned.raw = 0);
  p_all2 "rewritten y equals the composed y bitwise" scanned.y composed.y ~f:Float.equal;
  p_all2 "rewritten y equals the host prefix sums" scanned.y want_y ~f:Float.equal;
  p_all2 "rewritten x.grad equals the composed x.grad bitwise" scanned.x_grad composed.x_grad
    ~f:Float.equal;
  p_all2 "rewritten x.grad equals the host suffix sums plus the second contribution" scanned.x_grad
    want_grad ~f:Float.equal;
  let hits, misses = scanned.cache in
  eprintf "sibling lowerings: %d hits, %d misses (not part of the golden)\n%!" hits misses;
  p "a sibling lowering of the rewritten step hits the analysis cache" (hits >= 1 && misses = 0);
  let composed_r = training ~on:false reals and scanned_r = training ~on:true reals in
  p_close "non-dyadic: rewritten y matches the composed y within 1e-6 relative" scanned_r.y
    composed_r.y ~tol:(close_tol ~tol:1e-6);
  p_close "non-dyadic: rewritten x.grad matches the composed x.grad within 1e-5 relative"
    scanned_r.x_grad composed_r.x_grad ~tol:(close_tol ~tol:1e-5)

(* {1 Leg 2: frontend variants} *)

let check_variant label ~scans_want ~exact build =
  let composed = forward ~on:false build and scanned = forward ~on:true build in
  report (label ^ ", rewritten") scanned.values;
  pf "%s: composed has no scan" label (scans composed.optimized.LL.llc = 0);
  pf "%s: rewritten has the expected scan" label (scans_want scanned.optimized.LL.llc);
  pf "%s: rewritten writes no n x n node" label
    (Set.is_empty (square_writes scanned.optimized.LL.llc));
  pf_all2 "%s: rewritten equals the composed result bitwise" label scanned.values composed.values
    ~f:Float.equal;
  pf_all2 "%s: rewritten equals the host oracle" label scanned.values exact ~f:Float.equal

let one_forward llc = forward_scans llc = 1 && backward_scans llc = 0
let one_backward llc = backward_scans llc = 1 && forward_scans llc = 0
let neg_inf = Float.neg_infinity

(* Negative only, with repeated maxima. *)
let negatives = Array.init n ~f:(fun k -> -.Float.of_int (10 + (k * 5 % 7) - (k / 3)))

let () =
  printf "--- leg 2: frontend variants ---\n";
  let batched =
    Array.init (rows * n)
      ~f:(Ll_test.cycle_flat ~dims:[| rows; n |] ~modulus:17 ~offset:(-8.) ~stride:1.)
  in
  check_variant "rows: cumsum along the last axis of a [3, n] input" ~scans_want:one_forward
    ~exact:
      (Array.concat (List.init rows ~f:(fun b -> cumsum (Array.sub batched ~pos:(b * n) ~len:n))))
    (fun () ->
      let x =
        NTDSL.init ~l:"xb" ~prec:Ir.Ops.single ~b:[] ~i:[] ~o:[ rows; n ]
          ~f:(function [| b; k |] -> batched.((b * n) + k) | _ -> assert false)
          ()
      in
      let tri = lower_triangle () in
      let%op y = x +* "b i; i o => b o" tri in
      y);
  check_variant "strict: an exclusive prefix sum (i < o)" ~scans_want:one_forward
    ~exact:(cumsum ~inclusive:false ints) (fun () ->
      let x = input "x" ints and tri = strict_triangle () in
      let%op y = x +* "i; i o => o" tri in
      y);
  check_variant "reversed: a suffix sum (i >= o)" ~scans_want:one_backward
    ~exact:(suffix ( +. ) 0. ints) (fun () ->
      let x = input "x" ints and tri = upper_triangle () in
      let%op y = x +* "i; i o => o" tri in
      y);
  check_variant "where: the selected sum" ~scans_want:one_forward ~exact:(cumsum ints) (fun () ->
      let x = input "x" ints and tri = lower_triangle () in
      let%op y = where tri (x ++ "i=>i0") 0. ++ "i o => o" in
      y);
  check_variant "cummax: where and @^^ over negative values with repeated maxima"
    ~scans_want:one_forward ~exact:(cummax negatives) (fun () ->
      let x = input "x" negatives and tri = lower_triangle () in
      let%op y = where tri (x ++ "i=>i0") !.neg_inf @^^ "i o => o" in
      y);
  check_variant "cummax, strict: the first prefix is empty" ~scans_want:one_forward
    ~exact:(cummax ~inclusive:false negatives) (fun () ->
      let x = input "x" negatives and tri = strict_triangle () in
      let%op y = where tri (x ++ "i=>i0") !.neg_inf @^^ "i o => o" in
      y);
  check_variant "tropical: @^+ against a 0 / -inf log-mask" ~scans_want:one_forward
    ~exact:(cummax negatives) (fun () ->
      let x = input "x" negatives and tri = lower_triangle () in
      let%op logm = where tri 0. !.neg_inf in
      let%op y = x @^+ "i; i o => o" logm in
      y)

(* {1 Hand-built raw lowerings} *)

module B = Ll_test

let next_base = ref 175800

(* A raw lowering of a triangular reduction: range grids [ri] (over [r]) and [rq] (over [q]), a
   materialized mask [m[a, b] = mask (ri[a]) (rq[b])], the target's fill, and the reduction nest
   [y[row, q] := y[row, q] op operand (m[r, q]) (v[row, r])] in loop order [order]. Every optional
   is a way to build a near miss. [stored_at] stores the operand first, in a materialized node of
   that precision (behind [copies] same-precision copies), and the reduction reads it
   (gh-ocannl-2730). Materialized, so the composed run reads the stored, rounded values: a virtual
   narrow node inlines as arithmetic, which cc computes at f32 (gh-ocannl-517). *)
let build ?(nr = n) ?(nq = n) ?(rws = 2) ?(range_prec = Ir.Ops.single) ?(order = `Row_q_r)
    ?mask_dims ?read_mask ?(padded_mask = false) ?(mask_reads_row = false)
    ?(payload_reads_q = false) ?(two_reduced = false) ?(second_mask_writer = false)
    ?(y_prec = Ir.Ops.single) ?(payload_shift = 0) ?(prelude = []) ?(v_prec = Ir.Ops.single)
    ?stored_at ?(copies = 0) ?doubled_source ?(source_prec = Ir.Ops.single)
    ?(materialize_stored = true) ~mask ~op ~fill ~operand () =
  let base = !next_base in
  next_base := base + 20;
  let mk = B.node_factory ~first_id:base ~dims:[| 1 |] () in
  (* A shifted read may need a larger grid than the reduction it selects. *)
  let mr, mq = Option.value mask_dims ~default:(nr, nq) in
  let mkr = B.node_factory ~prec:range_prec ~first_id:(base + 10) ~dims:[| mr |] () in
  let ri = mkr "ri" in
  let rq = mkr ~dims:[| mq |] "rq" in
  let m =
    if padded_mask then
      (* Keep the writer covering the physical grid so only the padding disqualifies it. *)
      Tn.Create.node (Tn.Specified Ir.Ops.single) ~id:(base + 1) ~label:(Tn.Label.of_string "m")
        ~unpadded_dims:(lazy [| mr - 1; mq |])
        ~padding:
          (lazy (Some ([| Ir.Ops.{ left = 0; right = 1 }; Ir.Ops.{ left = 0; right = 0 } |], 0.)))
        ()
    else mk ~dims:(if mask_reads_row then [| rws; mr; mq |] else [| mr; mq |]) "m"
  in
  (* Room for a shifted payload's reads: the composed form's mask is a value, which guards no range
     (gh-ocannl-2258), so its reads stay in the buffer as lowering would size it. *)
  let v =
    B.node_factory ~prec:v_prec ~first_id:(base + 1)
      ~dims:[| rws; Int.max nr nq + payload_shift |]
      () "v"
  in
  let y = B.node_factory ~prec:y_prec ~first_id:(base + 15) ~dims:[| rws; nq |] () "y" in
  let requests = ref ((v, Tn.Materialize) :: B.stored y) in
  let k = B.sym () and k' = B.sym () in
  let a = B.sym () and b = B.sym () and w = B.sym () in
  let mask_idcs =
    if mask_reads_row then [| B.iter w; B.iter a; B.iter b |] else [| B.iter a; B.iter b |]
  in
  let mask_def =
    let body =
      B.set m mask_idcs
        (mask
           ~row:(if mask_reads_row then Some (B.embed w) else None)
           (B.get ri [| B.iter a |])
           (B.get rq [| B.iter b |]))
    in
    let inner = B.loop_n a mr (B.loop_n b mq body) in
    if mask_reads_row then B.loop_n w rws inner else inner
  in
  let fy = B.sym () and fq = B.sym () in
  let fill_y = B.loop_n fy rws (B.loop_n fq nq (B.set y [| B.iter fy; B.iter fq |] (B.c fill))) in
  let row = B.sym () and q = B.sym () and r = B.sym () and e = B.sym () in
  let y_cell = [| B.iter row; B.iter q |] in
  let m_read row r q =
    match read_mask with
    | Some read -> read m r q
    | None ->
        B.get m
          (if mask_reads_row then [| B.iter row; B.iter r; B.iter q |] else [| B.iter r; B.iter q |])
  in
  let v_read row r q =
    let at = if payload_reads_q then q else r in
    B.get v
      [| B.iter row; (if payload_shift = 0 then B.iter at else B.aff [ (1, at) ] payload_shift) |]
  in
  let stored, operand_read =
    match stored_at with
    | None -> ([], operand (m_read row r q) (v_read row r q))
    | Some prec ->
        let factory = B.node_factory ~prec ~first_id:(base + 16) ~dims:[| rws; nr; nq |] () in
        let mkp name =
          let tn = factory name in
          if materialize_stored then requests := (tn, Tn.Materialize) :: !requests;
          tn
        in
        let nest3 tn f =
          let sw = B.sym () and sr = B.sym () and sq = B.sym () in
          B.loop_n sw rws
            (B.loop_n sr nr
               (B.loop_n sq nq (B.set tn [| B.iter sw; B.iter sr; B.iter sq |] (f sw sr sq))))
        in
        let p = mkp "p" in
        (* [doubled_source]: the stored operand reads [u = v + v], a computed source declared
           [`Virtual] or [`Materialized], or left [`Undecided]. *)
        let source, source_read =
          match doubled_source with
          | None -> ([], v_read)
          | Some mode ->
              let u =
                B.node_factory ~prec:source_prec ~first_id:(base + 18) ~dims:(Tn.dims_array v) ()
                  "u_doubled"
              in
              (match mode with
              | `Virtual -> requests := (u, Tn.Require_virtual) :: !requests
              | `Materialized -> requests := (u, Tn.Materialize) :: !requests
              | `Undecided -> ());
              let sw = B.sym () and sk = B.sym () in
              let at = [| B.iter sw; B.iter sk |] in
              ( [
                  B.loop_n sw rws
                    (B.loop_n sk
                       (Tn.dims_array v).(1)
                       (B.set u at (B.add_own (B.get v at) (B.get v at))));
                ],
                fun row r _ -> B.get u [| B.iter row; B.iter r |] )
        in
        let defs, last =
          List.fold (List.init copies ~f:Fn.id)
            ~init:(source @ [ nest3 p (fun w r q -> operand (m_read w r q) (source_read w r q)) ], p)
            ~f:(fun (defs, src) k ->
              let dst = mkp (Printf.sprintf "p_copy%d" k) in
              (defs @ [ nest3 dst (fun w r q -> B.get src [| B.iter w; B.iter r; B.iter q |]) ], dst))
        in
        (defs, B.get last [| B.iter row; B.iter r; B.iter q |])
  in
  let red = B.set y y_cell (B.binop_own op (B.get y y_cell) operand_read) in
  let red = if two_reduced then B.loop_n e 2 red else red in
  let nest =
    match order with
    | `Row_q_r -> B.loop_n row rws (B.loop_n q nq (B.loop_n r nr red))
    | `R_row_q -> B.loop_n r nr (B.loop_n row rws (B.loop_n q nq red))
  in
  let extra = if second_mask_writer then [ B.set m [| B.fixed 0; B.fixed 0 |] (B.c 0.) ] else [] in
  let llc =
    LL.unflat_lines
      ([
         B.loop_n k mr (B.set_at ri (B.iter k) (B.embed k));
         B.loop_n k' mq (B.set_at rq (B.iter k') (B.embed k'));
         mask_def;
       ]
      @ extra @ prelude @ stored @ [ fill_y; nest ])
  in
  (llc, v, y, !requests)

let le ~row:_ a b = B.binop_own Ir.Ops.Cmple a b
let gt ~row:_ a b = B.binop_own Ir.Ops.Cmplt b a
let where_v mask v = B.where_own mask v (B.c Float.infinity)
let product mask v = B.mul_own v mask
let shift s k = B.aff [ (1, s) ] k
let shifted_r k m r q = B.get m [| shift r k; B.iter q |]
let shifted_q m r q = B.get m [| B.iter r; shift q 1 |]

let sliced_mask index =
  let step = Idx.make_static_symbol ~static_range:2 ~used_as:`Slice (B.sym ()) in
  build ~rws:2 ~mask_reads_row:true ~mask:le
    ~read_mask:(fun m r q -> B.get m [| index step.static_symbol; B.iter r; B.iter q |])
    ~op:Ir.Ops.Add ~fill:0. ~operand:product ()

(* Discriminating payload: varies with the row and the position, changes direction, repeats. *)
let payload ~rws ~len =
  Array.init (rws * len) ~f:(fun cell ->
      Ll_test.weighted ~weights:[| 5; 7 |] ~modulus:13 ~offset:(-6.) ~stride:1.
        [| cell / len; cell % len |])

let guarded_steps llc =
  Ll_test.count_scalar llc ~f:(function
    | LL.Ternop (Ir.Ops.Where, (LL.Binop (Ir.Ops.Cmplt, _, _), _), _, _) -> true
    | _ -> false)

let hand_built ~name ~op_fn ~fill ?(inclusive = true) ?(direction = `Prefix) ?nr ?rws ?order
    ?(payload_shift = 0) ~mask ~op ~operand () =
  let rws = Option.value rws ~default:2 and len = Option.value nr ~default:n in
  let llc, v, y, requests =
    build ?nr ?nq:nr ~rws ?order ~payload_shift ~mask ~op ~fill ~operand ()
  in
  let rewritten = Prefix_scan.rewrite llc in
  let width = len + payload_shift in
  let seed = [ (v, payload ~rws ~len:width); (y, B.blank (rws * len)) ] in
  let _, composed = B.optimize_and_execute ~requests ~name:(name ^ "_comp") llc ~seed ~read:[ y ] in
  let o, scanned =
    B.optimize_and_execute ~requests ~name:(name ^ "_scan") rewritten ~seed ~read:[ y ]
  in
  let composed = List.hd_exn composed and scanned = List.hd_exn scanned in
  let pay = payload ~rws ~len:width in
  let want =
    Array.concat
      (List.init rws ~f:(fun row ->
           let xs = Array.sub pay ~pos:(row * width) ~len:width in
           let xs =
             Array.init len ~f:(fun r ->
                 if r + payload_shift < len then xs.(r + payload_shift) else 0.)
           in
           match direction with
           | `Prefix -> prefix ~inclusive op_fn fill xs
           | `Suffix -> suffix ~inclusive op_fn fill xs))
  in
  report (name ^ ", rewritten") scanned;
  pf "%s: the rewrite emits one scan" name (scans rewritten = 1);
  (* An exclusive scan's last step must not read the payload the composed form never selected. *)
  pf "%s: %s" name
    (if inclusive then "no step is guarded" else "the step is guarded at the scan's end")
    (guarded_steps rewritten = if inclusive then 0 else 1);
  pf "%s: the scan survives optimization" name (scans o.LL.llc = 1);
  pf_all2 "%s: rewritten equals the composed execution bitwise" name scanned composed ~f:Float.equal;
  pf_all2 "%s: rewritten equals the host oracle" name scanned want ~f:Float.equal;
  pf "%s: the rewrite is idempotent" name (LL.equal (Prefix_scan.rewrite rewritten) rewritten)

let () =
  printf "--- leg 3: hand-built raw lowerings, executed ---\n";
  let broadcast, _, _, _ =
    build ~mask_reads_row:true ~mask:le ~op:Ir.Ops.Add ~fill:0. ~operand:product ()
  in
  p "a stored mask broadcast over rows still scans" (scans (Prefix_scan.rewrite broadcast) = 1);
  let sliced, _, _, _ = sliced_mask B.iter in
  p "a static slice of a broadcast mask still scans" (scans (Prefix_scan.rewrite sliced) = 1);
  (* gh-ocannl-3058: shifting the smaller side of [<=] makes the triangle strict. Distinct small
     positive integers make every boundary change observable and all sums exact. *)
  let shifted name ~mask ~mask_dims ~read_mask ~inline ~direction =
    let make read_mask =
      build ~mask_dims ~read_mask ~mask ~op:Ir.Ops.Add ~fill:0. ~operand:product ()
    in
    let llc, v, y, requests = make read_mask in
    let direct, _, _, _ = make (fun _ r q -> inline r q) in
    let rewritten = Prefix_scan.rewrite llc in
    pf "%s: stored and inline masks agree on recognition" name
      (scans rewritten = scans (Prefix_scan.rewrite direct));
    let pay = Array.init (2 * n) ~f:(fun i -> Float.of_int (i + 1)) in
    let seed = [ (v, pay); (y, B.blank (2 * n)) ] in
    let run suffix llc =
      B.optimize_and_execute ~requests ~name:(name ^ suffix) llc ~seed ~read:[ y ]
    in
    let comp, composed = run "_comp" llc in
    let opt, scanned = run "_scan" rewritten in
    pf "%s: only the rewritten execution scans in the expected direction" name
      (scans comp.LL.llc = 0 && direction opt.LL.llc = 1);
    pf_all2 "%s: rewritten equals the composed execution bitwise" name (List.hd_exn scanned)
      (List.hd_exn composed) ~f:(fun a b ->
        Int64.equal (Int64.bits_of_float a) (Int64.bits_of_float b))
  in
  shifted "ps_mask_r" ~mask:le
    ~mask_dims:(n + 1, n)
    ~read_mask:(shifted_r 1)
    ~inline:(fun r q -> le ~row:None (LL.Embed_index (shift r 1)) (B.embed q))
    ~direction:forward_scans;
  shifted "ps_mask_q"
    ~mask:(fun ~row a b -> le ~row b a)
    ~mask_dims:(n, n + 1)
    ~read_mask:shifted_q
    ~inline:(fun r q -> le ~row:None (LL.Embed_index (shift q 1)) (B.embed r))
    ~direction:backward_scans;
  p "the hand-built payloads' partial sums are exact in f32"
    (Ll_test.exact_partials ~any_sign:true
       ~sig_bits:(Ir.Ops.significand_bits Ir.Ops.single)
       (Array.to_list (payload ~rws:2 ~len:n)));
  hand_built ~name:"ps_min" ~op_fn:Float.min ~fill:Float.infinity ~mask:le ~op:Ir.Ops.Min
    ~operand:where_v ();
  hand_built ~name:"ps_min_order" ~op_fn:Float.min ~fill:Float.infinity ~order:`R_row_q ~mask:le
    ~op:Ir.Ops.Min ~operand:where_v ();
  (* [where (r > q) 0 v]: the complement selects [r <= q]. *)
  hand_built ~name:"ps_complement" ~op_fn:( +. ) ~fill:0. ~mask:gt ~op:Ir.Ops.Add
    ~operand:(fun mask v -> B.where_own mask (B.c 0.) v)
    ();
  (* [r >= q]: a suffix. *)
  hand_built ~name:"ps_suffix" ~op_fn:( +. ) ~fill:0. ~direction:`Suffix
    ~mask:(fun ~row:_ a b -> B.binop_own Ir.Ops.Cmple b a)
    ~op:Ir.Ops.Add ~operand:product ();
  (* [where (r < q) v[r + 1] 0]: the composed form never reads [v[n]]; the scan's last step
     would. *)
  hand_built ~name:"ps_exclusive_shifted" ~op_fn:( +. ) ~fill:0. ~inclusive:false ~payload_shift:1
    ~mask:(fun ~row:_ a b -> B.binop_own Ir.Ops.Cmplt a b)
    ~op:Ir.Ops.Add
    ~operand:(fun mask v -> B.where_own mask v (B.c 0.))
    ();
  (* A stored payload factor [range * 1e20] is affine with a coefficient no [int] holds: the
     recognizer must decline it as a mask factor, not raise, and scan with it as payload. *)
  (let big = B.node_factory ~first_id:179100 ~dims:[| n |] () "big" in
   let k = B.sym () in
   let llc, v, y, _ =
     build
       ~prelude:[ B.loop_n k n (B.set_at big (B.iter k) (B.mul_own (B.embed k) (B.c 1e20))) ]
       ~mask:le ~op:Ir.Ops.Add ~fill:0.
       ~operand:(fun mask v ->
         match mask with
         | LL.Get (_, idcs) -> B.mul_own (product mask v) (B.get big [| Idx.Index_vec.get idcs 0 |])
         | _ -> assert false)
       ()
   in
   ignore (v, y);
   p "a payload factor with a huge affine coefficient is scanned, not refused"
     (scans (Prefix_scan.rewrite llc) = 1));
  (* A selector computed through a comparison of infinities: [inf <= inf] holds, so the mask is [r
     <= q]; read as [inf - inf <= 0] it would be the opposite triangle. *)
  hand_built ~name:"ps_infinite_cond" ~op_fn:( +. ) ~fill:0.
    ~mask:(fun ~row:_ a b ->
      B.where_own
        (B.binop_own Ir.Ops.Cmple (B.c Float.infinity) (B.c Float.infinity))
        (B.binop_own Ir.Ops.Cmple a b) (B.binop_own Ir.Ops.Cmplt b a))
    ~op:Ir.Ops.Add ~operand:product ();
  hand_built ~name:"ps_pair" ~op_fn:( +. ) ~fill:0. ~nr:2 ~rws:1 ~mask:le ~op:Ir.Ops.Add
    ~operand:product ();
  (* Shared narrow-storage parity harness for gh-ocannl-2730, gh-ocannl-2809, gh-ocannl-2810, and
     gh-ocannl-2811: builds alternating whole payloads perturbed by a sub-ulp [delta], runs
     materialized composed vs rewritten execution, and asserts structural, bitwise, oracle,
     discrimination, and idempotence claims. *)
  let stored_at_prec ~prec ~exclude llc =
    LL.affine_accesses llc
    |> List.filter_map ~f:(fun (a : Tn.t Ir.Affine.access) ->
        Option.some_if
          (a.a_write
          && Ir.Ops.equal_prec (Lazy.force a.a_tn.Tn.storage_prec) prec
          && not (Tn.equal a.a_tn exclude))
          a.a_tn)
    |> List.dedup_and_sort ~compare:Tn.compare
  in
  let alternating_wholes ~rws ~payload_shift =
    let width = n + payload_shift in
    Array.init (rws * width) ~f:(fun cell ->
        let row = cell / width and col = cell % width in
        if col < payload_shift then Float.of_int (5 * (1 + row))
        else
          let k = col - payload_shift in
          let odd = Ll_test.cycle_flat ~dims:[| n |] ~modulus:2 ~offset:0. ~stride:1. k in
          Float.of_int (1 + row) *. if k = 0 then 1. else (4. *. odd) -. 2.)
  in
  let run_narrow_parity ~name ~prec ~rws ~delta_shift ~scale ~inclusive ?(payload_shift = 0) ?copies
      ?doubled_source ?(materialize_stored = true) ?(prelude = []) ~operand ~check_rewritten
      ?(check_optimized = fun _ _ -> ()) () =
    let sig_bits = Ir.Ops.significand_bits prec in
    let delta = Float.ldexp 1. (-(sig_bits + delta_shift)) in
    let width = n + payload_shift in
    let wholes = alternating_wholes ~rws ~payload_shift in
    let pay = Array.map wholes ~f:(fun x -> x +. delta) in
    (* A doubled source reads [v + v]: exact in f32, so it computes [pay] itself. *)
    let v_seed =
      if Option.is_some doubled_source then Array.map pay ~f:(fun x -> x /. 2.) else pay
    in
    let mask = if inclusive then le else fun ~row:_ a b -> B.binop_own Ir.Ops.Cmplt a b in
    let llc, v, y, requests =
      build ~rws ~y_prec:prec ~payload_shift ~stored_at:prec ?copies ?doubled_source
        ~materialize_stored ~prelude ~mask ~op:Ir.Ops.Add ~fill:0. ~operand ()
    in
    let rewritten = Prefix_scan.rewrite llc in
    let seed = [ (v, v_seed); (y, B.blank (rws * n)) ] in
    let stored = stored_at_prec ~prec ~exclude:y llc in
    let doubled_tn =
      match doubled_source with
      | None -> None
      | Some _ ->
          LL.affine_accesses llc
          |> List.find_map ~f:(fun (a : Tn.t Ir.Affine.access) ->
              Option.some_if
                (a.a_write
                && Ir.Ops.equal_prec (Lazy.force a.a_tn.Tn.storage_prec) Ir.Ops.single
                && Array.equal Int.equal (Tn.dims_array a.a_tn) (Tn.dims_array v))
                a.a_tn)
    in
    let _, composed =
      B.optimize_and_execute ~requests ~materialized:stored ~name:(name ^ "_comp") llc ~seed
        ~read:[ y ]
    in
    let o, scanned =
      B.optimize_and_execute ~requests ~name:(name ^ "_scan") rewritten ~seed ~read:[ y ]
    in
    let composed = List.hd_exn composed and scanned = List.hd_exn scanned in
    let by_rows xs =
      Array.concat
        (List.init rws ~f:(fun row ->
             let shifted = Array.init n ~f:(fun r -> xs.((row * width) + r + payload_shift)) in
             cumsum ~inclusive shifted))
    in
    let want = by_rows (Array.map wholes ~f:(fun x -> x *. scale)) in
    let unrounded = by_rows (Array.map pay ~f:(fun x -> x *. scale)) in
    (* [x] in [2^(e-1), 2^e) has the narrow ulp [2^(e - sig_bits)]. *)
    let half_ulp x = Float.ldexp 1. (snd (Float.frexp x) - sig_bits - 1) in
    report (name ^ ", composed") composed;
    report (name ^ ", rewritten") scanned;
    pf "%s: the rewrite emits one scan" name (scans rewritten = 1);
    check_rewritten rewritten;
    pf "%s: the scan survives optimization" name (scans o.LL.llc = 1);
    check_optimized o doubled_tn;
    pf_all2 "%s: rewritten equals the composed execution bitwise" name scanned composed
      ~f:Float.equal;
    pf_all2 "%s: rewritten equals the host oracle" name scanned want ~f:Float.equal;
    p_exists
      (name ^ ": the unrounded payloads' sum is more than half an ulp off somewhere")
      (List.zip_exn (Array.to_list unrounded) (Array.to_list want))
      ~f:(fun (u, w) -> Float.(abs (u - w) > half_ulp w));
    pf "%s: the rewrite is idempotent" name (LL.equal (Prefix_scan.rewrite rewritten) rewritten)
  in
  (* gh-ocannl-2730: the masked operand stored at a narrow precision over an f32 payload, then
     reduced into a target of that precision. The store rounds each payload [c (1 + row) + delta],
     [delta] a quarter of the narrow ulp at 1, to the integer [c (1 + row)], so the composed sums
     are exact; the unrounded payloads' sums would round elsewhere. *)
  let narrow_unfolded ~name ~prec ?(rws = 2) ?(inclusive = true) ?(payload_shift = 0) ?copies
      ?doubled_source ?(materialize_stored = true) () =
    run_narrow_parity ~name ~prec ~rws ~delta_shift:1 ~scale:1. ~inclusive ~payload_shift ?copies
      ?doubled_source ~materialize_stored
      ~operand:(fun mask v -> B.where_own mask v (B.c 0.))
      ~check_rewritten:(fun rewritten ->
        pf "%s: the scan reads the payload rounded to %s, once" name (Ir.Ops.prec_string prec)
          (scan_steps rewritten = 1 && rounded_steps ~prec rewritten = 1);
        if not inclusive then
          pf "%s: the exclusive step is guarded at the scan's end" name (guarded_steps rewritten = 1))
      ~check_optimized:(fun o _ ->
        if not materialize_stored then
          pf "%s: the rewritten routine writes no n x n node" name
            (Set.is_empty (square_writes o.LL.llc)))
      ()
  in
  narrow_unfolded ~name:"ps_narrow_f16" ~prec:Ir.Ops.half ();
  narrow_unfolded ~name:"ps_narrow_bf16" ~prec:Ir.Ops.bfloat16 ();
  narrow_unfolded ~name:"ps_narrow_f16_copy (through a same-precision copy)" ~prec:Ir.Ops.half
    ~copies:1 ();
  (* gh-ocannl-2959: [where(r < q, v[r + 1], 0)] stored into a narrow intermediate rewrites through
     affine substitution in [operand], matching the direct [ps_exclusive_shifted] form. *)
  narrow_unfolded ~name:"ps_narrow_f16_exclusive_shifted (stored narrow where(r < q, v[r + 1], 0))"
    ~prec:Ir.Ops.half ~rws:1 ~inclusive:false ~payload_shift:1 ~materialize_stored:false ();
  (* The stored operand left to the optimizer, which drops it once the scan replaces its reader: the
     scan's rounded read of the computed source is that source's only reader. *)
  narrow_unfolded ~name:"ps_narrow_f16_computed (a computed, materialized f32 source)"
    ~prec:Ir.Ops.half ~doubled_source:`Materialized ~materialize_stored:false ();
  (* gh-ocannl-2809: the same over a source declared virtual, and over one left undecided. The
     scan's rounded read is the source's only reader, and the optimizer inlines its computation
     under the rounding as a scope. *)
  narrow_unfolded ~name:"ps_narrow_f16_virtual (a computed, virtual f32 source)" ~prec:Ir.Ops.half
    ~doubled_source:`Virtual ~materialize_stored:false ();
  narrow_unfolded ~name:"ps_narrow_f16_undecided (a computed f32 source nobody placed)"
    ~prec:Ir.Ops.half ~doubled_source:`Undecided ~materialize_stored:false ();
  (* A virtual source NARROWER than its scope's rendering: a bf16 [u = v + v] holding [c + 2^-9],
     [c] the alternating wholes above. Materialized, bf16 storage would round it to [c]; virtual, it
     is computed where it is read, under the backend's narrow-compute policy (gh-ocannl-517: cc
     computes narrow arithmetic at f32, so [c + 2^-9] survives), in the composed program as in the
     scan. The rewrite owes the composed program, and every partial sum is exact in f16 and f32. *)
  let rws = 1 in
  let llc, v, y, requests =
    build ~rws ~y_prec:Ir.Ops.half ~stored_at:Ir.Ops.half ~doubled_source:`Virtual
      ~source_prec:Ir.Ops.bfloat16 ~materialize_stored:false ~mask:le ~op:Ir.Ops.Add ~fill:0.
      ~operand:(fun mask v -> B.where_own mask v (B.c 0.))
      ()
  in
  let wholes =
    Array.init n ~f:(fun k ->
        if k = 0 then 1.
        else (4. *. Ll_test.cycle_flat ~dims:[| n |] ~modulus:2 ~offset:0. ~stride:1. k) -. 2.)
  in
  let v_seed = Array.map wholes ~f:(fun c -> (c +. Float.ldexp 1. (-9)) /. 2.) in
  let seed = [ (v, v_seed); (y, B.blank (rws * n)) ] in
  let stored = stored_at_prec ~prec:Ir.Ops.half ~exclude:y llc in
  let rewritten = Prefix_scan.rewrite llc in
  let _, composed =
    B.optimize_and_execute ~requests ~materialized:stored ~name:"ps_bf16_src_comp" llc ~seed
      ~read:[ y ]
  in
  let _, scanned =
    B.optimize_and_execute ~requests ~name:"ps_bf16_src_scan" rewritten ~seed ~read:[ y ]
  in
  let label = "ps_narrow_f16_bf16_virtual (a computed, virtual bf16 source)" in
  report (label ^ ", rewritten") (List.hd_exn scanned);
  pf "%s: the rewrite emits one scan" label (scans rewritten = 1);
  pf_all2 "%s: rewritten equals the composed execution bitwise" label (List.hd_exn scanned)
    (List.hd_exn composed) ~f:Float.equal;
  (* gh-ocannl-2810, part 2: computed narrow payloads wrapped in a minted narrow [Read_local_scope]
     under [Round_read (_, prec)]. An eighth of the narrow ulp at 1 puts [v * 3.] within [3/8] of an
     ulp of [3 * whole], so both native-narrow and f32-then-narrow round to [3 * whole], while the
     unrounded f32 sum accumulates [n * 3 * delta], several ulps off. *)
  let narrow_computed ~name ~prec ?(rws = 2) ?doubled_source ?(inclusive = true)
      ?(payload_shift = 0) ?(materialize_stored = true) () =
    run_narrow_parity ~name ~prec ~rws ~delta_shift:2 ~scale:3. ~inclusive ~payload_shift
      ?doubled_source ~materialize_stored
      ~operand:(fun mask v -> B.where_own mask (B.mul_own v (B.c 3.)) (B.c 0.))
      ~check_rewritten:(fun rewritten ->
        pf "%s: the scan wraps its computed payload in a narrow %s scope" name
          (Ir.Ops.prec_string prec)
          (rounded_scope_steps ~prec rewritten = 1);
        if not inclusive then
          pf "%s: the exclusive step is guarded at the scan's end" name (guarded_steps rewritten = 1))
      ~check_optimized:(fun o doubled_tn ->
        if not materialize_stored then
          pf "%s: the rewritten routine writes no n x n node" name
            (Set.is_empty (square_writes o.LL.llc));
        Option.iter doubled_tn ~f:(fun u ->
            pf "%s: the f32 source stays virtual" name (Ll_test.known_virtual o u)))
      ()
  in
  narrow_computed ~name:"ps_narrow_f16_computed_expr" ~prec:Ir.Ops.half ~rws:1
    ~materialize_stored:false ();
  narrow_computed ~name:"ps_narrow_f16_computed_rows" ~prec:Ir.Ops.half ~rws:2
    ~materialize_stored:false ();
  narrow_computed ~name:"ps_narrow_bf16_computed_expr" ~prec:Ir.Ops.bfloat16 ~rws:1
    ~materialize_stored:false ();
  narrow_computed ~name:"ps_narrow_f16_computed_virtual (computed payload over virtual f32 source)"
    ~prec:Ir.Ops.half ~rws:1 ~doubled_source:`Virtual ~materialize_stored:false ();
  narrow_computed
    ~name:"ps_narrow_f16_computed_undecided (computed payload over undecided f32 source)"
    ~prec:Ir.Ops.half ~rws:1 ~doubled_source:`Undecided ~materialize_stored:false ();
  narrow_computed ~name:"ps_narrow_f16_computed_exclusive (exclusive computed f16 payload)"
    ~prec:Ir.Ops.half ~rws:1 ~inclusive:false ~materialize_stored:false ();
  narrow_computed
    ~name:"ps_narrow_f16_computed_exclusive_shifted (stored narrow where(r < q, v[r + 1] * 3, 0))"
    ~prec:Ir.Ops.half ~rws:1 ~inclusive:false ~payload_shift:1 ~materialize_stored:false ();
  (* gh-ocannl-2959: affine subscript in the reduction's read of [P] itself ([P[row + 1, r, q]]). *)
  (let rws = 2 and p_rows = 3 in
   let mk = B.node_factory ~first_id:179700 ~dims:[| 1 |] () in
   let mk_h = B.node_factory ~prec:Ir.Ops.half ~first_id:179710 ~dims:[| 1 |] () in
   let ri = mk ~dims:[| n |] "sri" and rq = mk ~dims:[| n |] "srq" in
   let m = mk ~dims:[| n; n |] "sm" in
   let v = mk ~dims:[| p_rows; n |] "sv" in
   let p_tn = mk_h ~dims:[| p_rows; n; n |] "sp" in
   let y = mk_h ~dims:[| rws; n |] "sy" in
   let k = B.sym () and k' = B.sym () and a = B.sym () and b = B.sym () in
   let sw = B.sym () and sr = B.sym () and sq = B.sym () in
   let fy = B.sym () and fq = B.sym () in
   let row = B.sym () and q = B.sym () and r = B.sym () in
   let llc =
     LL.unflat_lines
       [
         B.loop_n k n (B.set_at ri (B.iter k) (B.embed k));
         B.loop_n k' n (B.set_at rq (B.iter k') (B.embed k'));
         B.loop_n a n
           (B.loop_n b n
              (B.set m
                 [| B.iter a; B.iter b |]
                 (B.binop_own Ir.Ops.Cmple (B.get ri [| B.iter a |]) (B.get rq [| B.iter b |]))));
         B.loop_n sw p_rows
           (B.loop_n sr n
              (B.loop_n sq n
                 (B.set p_tn
                    [| B.iter sw; B.iter sr; B.iter sq |]
                    (B.where_own
                       (B.get m [| B.iter sr; B.iter sq |])
                       (B.get v [| B.iter sw; B.iter sr |])
                       (B.c 0.)))));
         B.loop_n fy rws (B.loop_n fq n (B.set y [| B.iter fy; B.iter fq |] (B.c 0.)));
         B.loop_n row rws
           (B.loop_n q n
              (B.loop_n r n
                 (B.set y
                    [| B.iter row; B.iter q |]
                    (B.add_own
                       (B.get y [| B.iter row; B.iter q |])
                       (B.get p_tn [| B.aff [ (1, row) ] 1; B.iter r; B.iter q |])))));
       ]
   in
   let delta = Float.ldexp 1. (-(Ir.Ops.significand_bits Ir.Ops.half + 1)) in
   let wholes = alternating_wholes ~rws:p_rows ~payload_shift:0 in
   let pay = Array.map wholes ~f:(fun x -> x +. delta) in
   let seed = [ (v, pay); (y, B.blank (rws * n)) ] in
   let rewritten = Prefix_scan.rewrite llc in
   let _, composed =
     B.optimize_and_execute
       ~requests:[ (v, Materialize); (y, Materialize); (y, Observe) ]
       ~materialized:[ p_tn ] ~name:"ps_affine_read_p_comp" llc ~seed ~read:[ y ]
   in
   let o, scanned =
     B.optimize_and_execute
       ~requests:[ (v, Materialize); (y, Materialize); (y, Observe) ]
       ~name:"ps_affine_read_p_scan" rewritten ~seed ~read:[ y ]
   in
   let composed = List.hd_exn composed and scanned = List.hd_exn scanned in
   let want =
     Array.concat
       (List.init rws ~f:(fun row -> cumsum (Array.sub wholes ~pos:((row + 1) * n) ~len:n)))
   in
   report "ps_affine_read_p, rewritten" scanned;
   p "ps_affine_read_p: the rewrite emits one scan" (scans rewritten = 1);
   p "ps_affine_read_p: the scan survives optimization" (scans o.LL.llc = 1);
   p_all2 "ps_affine_read_p: rewritten equals composed bitwise" scanned composed ~f:Float.equal;
   p_all2 "ps_affine_read_p: rewritten equals host oracle" scanned want ~f:Float.equal);
  (* gh-ocannl-2810, native-f16 negative control: [x = 1 + 2^-11] is an f16 midpoint that rounds to
     even (1.0), so native f16 [x * 3.] gives 3.0 while f32-first-then-f16 gives [3 + 3*2^-11 -> 3 +
     2^-9 = 3.001953125]. On native-f16 backends (CUDA/HIP/Metal), a deliberately f32-first-then-f16
     variant must differ bitwise from the materialized f16 composed run and our rewritten scan. *)
  (let len = 4 and rws = 1 in
   let x = 1. +. Float.ldexp 1. (-11) in
   let seed_v = Array.create ~len x in
   let llc, v, y, requests =
     build ~nr:len ~nq:len ~rws ~y_prec:Ir.Ops.half ~stored_at:Ir.Ops.half ~mask:le ~op:Ir.Ops.Add
       ~fill:0.
       ~operand:(fun mask v -> B.where_own mask (B.mul_own v (B.c 3.)) (B.c 0.))
       ()
   in
   let rewritten = Prefix_scan.rewrite llc in
   let seed = [ (v, seed_v); (y, B.blank len) ] in
   let _, composed =
     B.optimize_and_execute ~requests ~name:"ps_f16_native_comp" llc ~seed ~read:[ y ]
   in
   let _, scanned =
     B.optimize_and_execute ~requests ~name:"ps_f16_native_scan" rewritten ~seed ~read:[ y ]
   in
   let composed = List.hd_exn composed and scanned = List.hd_exn scanned in
   (* Deliberately f32-first-then-f16 twin: materialize [u_f32 = v * 3.] in f32, then store into f16
      [P2] and reduce. *)
   let u32 =
     B.node_factory ~prec:Ir.Ops.single ~first_id:179400 ~dims:[| rws; len |] () "u32_mul"
   in
   let k_w = B.sym () and k_i = B.sym () in
   let llc_f32_first, v2, y2, requests =
     let llc2, v2, y2, requests =
       build ~nr:len ~nq:len ~rws ~y_prec:Ir.Ops.half ~stored_at:Ir.Ops.half ~mask:le ~op:Ir.Ops.Add
         ~fill:0.
         ~operand:(fun mask _ ->
           match mask with
           | LL.Get (_, idcs) ->
               B.where_own mask (B.get u32 [| B.fixed 0; Idx.Index_vec.get idcs 0 |]) (B.c 0.)
           | _ -> assert false)
         ()
     in
     let stmts = LL.flat_lines [ llc2 ] in
     let mul_def =
       B.loop_n k_w rws
         (B.loop_n k_i len
            (B.set u32
               [| B.iter k_w; B.iter k_i |]
               (B.mul_own (B.get v2 [| B.iter k_w; B.iter k_i |]) (B.c 3.))))
     in
     (LL.unflat_lines (mul_def :: stmts), v2, y2, (u32, Tn.Materialize) :: requests)
   in
   let _, f32_first =
     B.optimize_and_execute ~requests ~name:"ps_f16_f32first" llc_f32_first
       ~seed:[ (v2, seed_v); (y2, B.blank len) ]
       ~read:[ y2 ]
   in
   let f32_first = List.hd_exn f32_first in
   let native_want = [| 3.; 6.; 9.; 12. |] in
   report "ps_f16_native, composed" composed;
   report "ps_f16_native, rewritten" scanned;
   report "ps_f16_native, f32_first" f32_first;
   p "ps_f16_native_vs_f32_first: rewritten emits one narrow-scoped scan"
     (scans rewritten = 1 && rounded_scope_steps ~prec:Ir.Ops.half rewritten = 1);
   p_all2 "ps_f16_native_vs_f32_first: rewritten equals composed bitwise" scanned composed
     ~f:Float.equal;
   in_leg ~leg:native_f16_leg
     "ps_f16_native_vs_f32_first: rewritten equals the native-f16 oracle bitwise" (fun l ->
       p_all2 l scanned native_want ~f:Float.equal);
   in_leg ~leg:native_f16_leg
     "ps_f16_native_vs_f32_first: an f32-first-then-f16 variant differs bitwise from composed"
     (fun l ->
       p_exists l
         (List.zip_exn (Array.to_list f32_first) (Array.to_list composed))
         ~f:(fun (a, b) -> not (Float.equal a b))));
  (* Neutral-arm evaluation precision regression: [(a - b) - 1] over materialized f32 scalars [a =
     2049, b = 2048] is [0] in f32, but inside an f16 store native f16 evaluates [(__half)2049 =
     2048] so the rejected arm is [-1] (cell 0 sums [3 + (-1) = 2], not [3]). Both [Where] arm
     orders must decline. *)
  let f16_neutral_arm_regression ~name ~first_id ~flipped () =
    let len = 2 and rws = 1 in
    let mk = B.node_factory ~prec:Ir.Ops.single ~first_id ~dims:[| 1 |] () in
    let ca = mk "ca_f32" and cb = mk "cb_f32" in
    let at = [| B.fixed 0 |] in
    let prelude = [ B.set ca at (B.c 2049.); B.set cb at (B.c 2048.) ] in
    let neutral_expr =
      B.binop_own Ir.Ops.Sub (B.binop_own Ir.Ops.Sub (B.get ca at) (B.get cb at)) (B.c 1.)
    in
    let mask = if flipped then fun ~row:_ a b -> B.binop_own Ir.Ops.Cmplt b a else le in
    let operand mask v =
      let pay = B.mul_own v (B.c 3.) in
      if flipped then B.where_own mask neutral_expr pay else B.where_own mask pay neutral_expr
    in
    let llc, v, y, requests =
      build ~nr:len ~nq:len ~rws ~y_prec:Ir.Ops.half ~stored_at:Ir.Ops.half ~prelude ~mask
        ~op:Ir.Ops.Add ~fill:0. ~operand ()
    in
    let rewritten = Prefix_scan.rewrite llc in
    let requests = (ca, Tn.Materialize) :: (cb, Tn.Materialize) :: requests in
    let seed = [ (v, Array.create ~len 1.); (y, B.blank len) ] in
    let stored = stored_at_prec ~prec:Ir.Ops.half ~exclude:y llc in
    let _, composed =
      B.optimize_and_execute ~requests ~materialized:stored ~name:(name ^ "_comp") llc ~seed
        ~read:[ y ]
    in
    let _, scanned =
      B.optimize_and_execute ~requests ~name:(name ^ "_scan") rewritten ~seed ~read:[ y ]
    in
    let composed = List.hd_exn composed and scanned = List.hd_exn scanned in
    report (name ^ ", composed") composed;
    report (name ^ ", rewritten") scanned;
    pf "%s: left alone (2049 is not exact in the enclosing f16 store)" name (LL.equal rewritten llc);
    pf_all2 "%s: rewritten equals composed bitwise" name scanned composed ~f:Float.equal;
    in_leg ~leg:native_f16_leg
      (Printf.sprintf "%s: rejected arm evaluates to -1 on native f16 (cell 0 is 2)" name) (fun l ->
        p l (Float.equal composed.(0) 2.))
  in
  f16_neutral_arm_regression ~name:"ps_f16_neutral_arm_direct" ~first_id:179450 ~flipped:false ();
  f16_neutral_arm_regression ~name:"ps_f16_neutral_arm_flipped" ~first_id:179460 ~flipped:true ();
  (* gh-ocannl-2810, part 3 (gh-ocannl-2811): a narrow [Where] store already carrying [Round_read]
     on its read leaves -- both over a literal [0.] neutral arm and over a [Round_read]-wrapped
     [Zero_out] neutral arm. *)
  let narrow_masked_rounded ~name ~rounded_zero () =
    let prec = Ir.Ops.half in
    let z =
      B.node_factory ~prec:Ir.Ops.single
        ~first_id:(if rounded_zero then 179500 else 179510)
        ~dims:[| 1 |] () "z_zero"
    in
    let prelude = if rounded_zero then [ B.zero z ] else [] in
    let neutral_arm =
      if rounded_zero then LL.Round_read (LL.Read_get (z, Idx.Index_vec.singleton (B.fixed 0)), prec)
      else B.c 0.
    in
    run_narrow_parity ~name ~prec ~rws:2 ~delta_shift:1 ~scale:1. ~inclusive:true ~prelude
      ~operand:(fun mask v ->
        let rounded_v =
          match v with
          | LL.Get (src, idcs) -> LL.Round_read (LL.Read_get (src, idcs), prec)
          | _ -> assert false
        in
        B.where_own mask rounded_v neutral_arm)
      ~check_rewritten:(fun rewritten ->
        pf "%s: the scan keeps exactly one rounding to f16" name
          (scan_steps rewritten = 1 && rounded_steps ~prec rewritten = 1))
      ()
  in
  narrow_masked_rounded ~name:"ps_narrow_f16_masked_rounded" ~rounded_zero:false ();
  narrow_masked_rounded ~name:"ps_narrow_f16_masked_rounded_zero" ~rounded_zero:true ()

(* {1 Leg 4: what the recognizer leaves alone} *)

let declined label (llc, _, _, _) =
  pf "%s: left alone" label (LL.equal (Prefix_scan.rewrite llc) llc)

let () =
  printf "--- leg 4: near misses are left alone ---\n";
  let add = Ir.Ops.Add and fill = 0. in
  let stored ?mask_dims ?padded_mask read_mask =
    build ?mask_dims ?padded_mask ~read_mask ~mask:le ~op:add ~fill ~operand:product ()
  in
  declined "a stored shifted triangle (r <= q + 1)" (stored ~mask_dims:(n, n + 1) shifted_q);
  declined "a shifted mask past the last row" (stored (shifted_r 1));
  (* [r - 1 < q] is an inclusive triangle, so only the negative address rules it out. *)
  declined "a shifted mask before the first row"
    (build ~read_mask:(shifted_r (-1))
       ~mask:(fun ~row:_ a b -> B.binop_own Ir.Ops.Cmplt a b)
       ~op:add ~fill ~operand:product ());
  declined "a shifted static slice with unknown bounds" (sliced_mask (fun s -> shift s 1));
  declined "a shifted mask with padding"
    (stored ~mask_dims:(n + 1, n) ~padded_mask:true (shifted_r 1));
  (* The intersection is [r + 2 <= q]. Reusing the first read for the second would turn it into the
     exclusive prefix [r + 1 <= q]. *)
  declined "two offsets of one stored mask (r + 2 <= q)"
    (stored
       ~mask_dims:(n + 2, n)
       (fun m r q -> B.binop_own Ir.Ops.Min (shifted_r 1 m r q) (shifted_r 2 m r q)));
  (* Both offsets are one. The last row read is [2 * (n - 1) + 1], so bounds cannot account for the
     refusal. *)
  declined "two coefficients of one stored mask (2*r + 1 <= q)"
    (stored
       ~mask_dims:(2 * n, n)
       (fun m r q ->
         B.binop_own Ir.Ops.Min (shifted_r 1 m r q) (B.get m [| B.aff [ (2, r) ] 1; B.iter q |])));
  declined "a shifted triangle (r <= q + 1)"
    (build
       ~mask:(fun ~row:_ a b -> B.binop_own Ir.Ops.Cmple a (B.add_own b (B.c 1.)))
       ~op:add ~fill ~operand:product ());
  declined "a band (r <= q and q - r < 3)"
    (build
       ~mask:(fun ~row:_ a b ->
         B.mul_own (B.binop_own Ir.Ops.Cmple a b)
           (B.binop_own Ir.Ops.Cmplt (B.binop_own Ir.Ops.Sub b a) (B.c 3.)))
       ~op:add ~fill ~operand:product ());
  declined "an anti-triangle (r + q <= n - 1)"
    (build
       ~mask:(fun ~row:_ a b ->
         B.binop_own Ir.Ops.Cmple (B.add_own a b) (B.c (Float.of_int (n - 1))))
       ~op:add ~fill ~operand:product ());
  declined "a mask varying with the row"
    (build ~mask_reads_row:true
       ~mask:(fun ~row a b -> B.binop_own Ir.Ops.Cmple a (B.add_own b (Option.value_exn row)))
       ~op:add ~fill ~operand:product ());
  (* Over one cell the triangle is the constant 1, indistinguishable from a constant factor. *)
  declined "a singleton extent"
    (build ~nr:1 ~nq:1 ~rws:1 ~mask:le ~op:add ~fill ~operand:product ());
  declined "mismatched extents" (build ~nq:(n - 1) ~mask:le ~op:add ~fill ~operand:product ());
  declined "a payload that reads the output position"
    (build ~payload_reads_q:true ~mask:le ~op:add ~fill ~operand:product ());
  declined "two reduced loops" (build ~two_reduced:true ~mask:le ~op:add ~fill ~operand:product ());
  declined "a selector with a second writer"
    (build ~second_mask_writer:true ~mask:le ~op:add ~fill ~operand:product ());
  declined "an f16 index grid past 2048"
    (build ~nr:2050 ~nq:2050 ~rws:1 ~range_prec:Ir.Ops.half ~mask:le ~op:add ~fill ~operand:product
       ());
  declined "a max over a multiplicative 0/1 mask (its zeros are not neutral)"
    (build ~mask:le ~op:Ir.Ops.Max ~fill:Float.neg_infinity ~operand:product ());
  declined "an integer target (an f32 state would round its sums)"
    (build ~y_prec:Ir.Ops.int32 ~mask:le ~op:add ~fill ~operand:product ());
  (* [z = (16777217 - 16777216) - 1] is 0 over the integers, -1 through f32 storage, which rounds
     16777217 to 16777216: not the neutral element the rejected arm must be. *)
  (let mk = B.node_factory ~first_id:179000 ~dims:[| 1 |] () in
   let ca = mk "ca" and cb = mk "cb" and cz = mk "cz" in
   let at = [| B.fixed 0 |] in
   let prelude =
     [
       B.set ca at (B.c 16777217.);
       B.set cb at (B.binop_own Ir.Ops.Sub (B.get ca at) (B.c 16777216.));
       B.set cz at (B.binop_own Ir.Ops.Sub (B.get cb at) (B.c 1.));
     ]
   in
   declined "a rejected arm that is zero only before f32 rounding"
     (build ~prelude ~mask:le ~op:add ~fill
        ~operand:(fun mask v -> B.where_own mask v (B.get cz at))
        ()));
  declined "staged code ahead of the reduction (it may write what the proof read)"
    (build
       ~prelude:[ LL.Staged_compilation (fun () -> PPrint.string "/* staged */") ]
       ~mask:le ~op:add ~fill ~operand:product ());
  (* [saved] copies [old] BEFORE [old] is written: unfolding [saved] through [old]'s later
     definition would scan values [saved] never held. *)
  (let mk = B.node_factory ~first_id:179200 ~dims:[| n; n |] () in
   let saved = mk "saved" and old = mk "old" in
   let a = B.sym () and b = B.sym () and a' = B.sym () and b' = B.sym () in
   let cell a b = [| B.iter a; B.iter b |] in
   let prelude_of ~m ~v =
     [
       B.loop_n a n (B.loop_n b n (B.set saved (cell a b) (B.get old (cell a b))));
       B.loop_n a' n
         (B.loop_n b' n
            (B.set old (cell a' b')
               (B.where_own (B.get m (cell a' b')) (B.get v [| B.fixed 0; B.iter a' |]) (B.c 0.))));
     ]
   in
   (* [build] makes [m] and [v] itself: take them back out of its operand's reads. *)
   let m_and_v = ref None in
   let llc, _, _, _ =
     build ~rws:1 ~mask:le ~op:add ~fill
       ~operand:(fun mask v ->
         (match (mask, v) with
         | LL.Get (m, _), LL.Get (v, _) -> m_and_v := Some (m, v)
         | _ -> assert false);
         match mask with LL.Get (_, idcs) -> LL.Get (saved, idcs) | _ -> assert false)
       ()
   in
   let m, v = Option.value_exn !m_and_v in
   let stmts = LL.flat_lines [ llc ] in
   (* The prelude goes right after the mask's definition (the third statement). *)
   let llc = LL.unflat_lines (List.take stmts 3 @ prelude_of ~m ~v @ List.drop stmts 3) in
   declined "a copy unfolded through a definition written after the copy" (llc, (), (), []));
  (* gh-ocannl-2730, gh-ocannl-2810: narrow stored operands outside the admitted boundary. *)
  declined "an f16 stored operand over an f64 payload (an f32 value arm rounds it twice)"
    (build ~v_prec:Ir.Ops.double ~y_prec:Ir.Ops.half ~stored_at:Ir.Ops.half ~mask:le ~op:add ~fill
       ~operand:(fun mask v -> B.where_own mask v (B.c 0.))
       ());
  declined "an f16 stored operand computing over an f64 source"
    (build ~v_prec:Ir.Ops.double ~y_prec:Ir.Ops.half ~stored_at:Ir.Ops.half ~mask:le ~op:add ~fill
       ~operand:(fun mask v -> B.where_own mask (B.mul_own v (B.c 3.)) (B.c 0.))
       ());
  declined "an fp8 stored operand computing its payload"
    (build ~y_prec:Ir.Ops.fp8 ~stored_at:Ir.Ops.fp8 ~mask:le ~op:add ~fill
       ~operand:(fun mask v -> B.where_own mask (B.mul_own v (B.c 3.)) (B.c 0.))
       ());
  declined "an f16 stored operand with a mismatched Round_read target (bf16)"
    (build ~y_prec:Ir.Ops.half ~stored_at:Ir.Ops.half ~mask:le ~op:add ~fill
       ~operand:(fun mask v ->
         match v with
         | LL.Get (src, idcs) ->
             B.where_own mask (LL.Round_read (LL.Read_get (src, idcs), Ir.Ops.bfloat16)) (B.c 0.)
         | _ -> assert false)
       ());
  declined "an f16 stored operand computing over a mismatched Round_read (bf16)"
    (build ~y_prec:Ir.Ops.half ~stored_at:Ir.Ops.half ~mask:le ~op:add ~fill
       ~operand:(fun mask v ->
         match v with
         | LL.Get (src, idcs) ->
             B.where_own mask
               (B.mul_own (LL.Round_read (LL.Read_get (src, idcs), Ir.Ops.bfloat16)) (B.c 3.))
               (B.c 0.)
         | _ -> assert false)
       ());
  (let mk = B.node_factory ~first_id:179600 ~dims:[| 1 |] () in
   let ca = mk "ca_half" and cb = mk "cb_half" in
   let at = [| B.fixed 0 |] in
   let prelude =
     [ B.set ca at (B.c 2049.); B.set cb at (B.binop_own Ir.Ops.Sub (B.get ca at) (B.c 2049.)) ]
   in
   declined "a Round_read neutral arm whose intermediate (2049) is not exact in f16"
     (build ~prelude ~y_prec:Ir.Ops.half ~stored_at:Ir.Ops.half ~mask:le ~op:add ~fill
        ~operand:(fun mask v ->
          B.where_own mask v
            (LL.Round_read (LL.Read_get (cb, Idx.Index_vec.of_array at), Ir.Ops.half)))
        ()));
  declined "an f16 stored operand with a flattened multi-factor product"
    (build ~y_prec:Ir.Ops.half ~stored_at:Ir.Ops.half ~mask:le ~op:add ~fill
       ~operand:(fun mask v -> B.mul_own (B.mul_own v (B.c 3.)) mask)
       ());
  declined "a min whose rejected cells are 0, not +inf"
    (build ~mask:le ~op:Ir.Ops.Min ~fill:Float.infinity
       ~operand:(fun mask v -> B.where_own mask v (B.c 0.))
       ())

(* {1 Leg 5: an infinite payload} *)

let () =
  printf "--- leg 5: an infinite payload ---\n";
  let at = 5 in
  let xs = Array.mapi ints ~f:(fun k x -> if k = at then Float.infinity else x) in
  let build () =
    let x = input "x" xs and tri = lower_triangle () in
    let%op y = x +* "i; i o => o" tri in
    y
  in
  let composed = forward ~on:false build and scanned = forward ~on:true build in
  report "infinite payload, composed" composed.values;
  report "infinite payload, rewritten" scanned.values;
  let want = cumsum xs in
  p_all2 "rewritten: the prefix before the infinity is the finite cumulative sum"
    (Array.sub scanned.values ~pos:0 ~len:at)
    (Array.sub want ~pos:0 ~len:at) ~f:Float.equal;
  p_all "rewritten: every sum from the infinity on is +inf"
    (Array.to_list (Array.sub scanned.values ~pos:at ~len:(n - at)))
    ~f:(fun v -> Float.(is_inf v && v > 0.))

(* {1 Leg 6: the cummax backward (gh-ocannl-1858)} *)

(* The scans carrying the extremum's gradient gate: two carried values, the run's sum and the
   previous extremum (every other scan here carries one). *)
let gate_scans llc =
  Ll_test.count_stmt llc ~f:(function
    | LL.Scan_loop { carried; _ } -> List.length carried = 2
    | _ -> false)

(* The extremum over each output's selection: [sel i o] says output [o] selects input [i]. *)
let selected_extremum ~op ~fill ~sel xs =
  Array.init (Array.length xs) ~f:(fun o ->
      Array.foldi xs ~init:fill ~f:(fun i acc x -> if sel i o then op acc x else acc))

(* The composed form's tie rule, written out: input [i] takes the upstream gradient of every output
   selecting it whose extremum it attains -- all of it, so tied positions each take it. *)
let gate_oracle ~ys ~sel ~g xs =
  Array.mapi xs ~f:(fun i x ->
      Array.foldi ys ~init:0. ~f:(fun o acc y ->
          if sel i o && Float.equal y x then acc +. g.(o) else acc))

let cummax_of tri x =
  let tri = tri () in
  let%op y = where tri (x ++ "i=>i0") !.neg_inf @^^ "i o => o" in
  y

(* A repeated maximum separated by losing values, then a higher one, repeated too. *)
let separated =
  Array.init n ~f:(fun k ->
      if k % 4 = 0 then if k < 10 then 5. else 7. else Float.of_int ((k % 3) - 2))

let increasing = Array.init n ~f:(fun k -> Float.of_int (k - 30))
let decreasing = Array.init n ~f:(fun k -> Float.of_int (-k))
let all_equal = Array.create ~len:n (-3.)

let () =
  printf "--- leg 6: the cummax backward ---\n";
  let prefix_sel i o = i <= o and strict_sel i o = i < o and suffix_sel i o = i >= o in
  let case label ~tri ~sel ~gate_dir xs =
    let composed = training ~fwd:(cummax_of tri) ~on:false xs in
    let scanned = training ~fwd:(cummax_of tri) ~on:true xs in
    let ys = selected_extremum ~op:Float.max ~fill:neg_inf ~sel xs in
    let want = Array.map2_exn (gate_oracle ~ys ~sel ~g:weights xs) weights2 ~f:( +. ) in
    report (label ^ ", rewritten x.grad") scanned.x_grad;
    let llc = scanned.optimized.LL.llc in
    pf "%s: composed has no scan" label (scans composed.optimized.LL.llc = 0);
    pf "%s: rewritten scans the cummax and its gradient gate (%s), and writes no n x n node" label
      (match gate_dir with LL.Backward -> "backward" | LL.Forward -> "forward")
      (gate_scans llc = 1
      && scans_where llc ~f:(fun d -> LL.equal_scan_direction d gate_dir) = 1
      && scans llc = 2
      && Set.is_empty (square_writes llc));
    pf_all2 "%s: rewritten y and x.grad equal the composed bitwise" label
      (Array.append scanned.y scanned.x_grad)
      (Array.append composed.y composed.x_grad)
      ~f:Float.equal;
    pf_all2 "%s: rewritten x.grad equals the tie-rule oracle" label scanned.x_grad want
      ~f:Float.equal;
    scanned
  in
  let first =
    case "negatives with repeated maxima" ~tri:lower_triangle ~sel:prefix_sel ~gate_dir:LL.Backward
      negatives
  in
  ignore
    (case "a repeated maximum separated by losing values" ~tri:lower_triangle ~sel:prefix_sel
       ~gate_dir:LL.Backward separated
      : step);
  ignore
    (case "all equal" ~tri:lower_triangle ~sel:prefix_sel ~gate_dir:LL.Backward all_equal : step);
  ignore
    (case "strictly increasing" ~tri:lower_triangle ~sel:prefix_sel ~gate_dir:LL.Backward increasing
      : step);
  ignore
    (case "strictly decreasing" ~tri:lower_triangle ~sel:prefix_sel ~gate_dir:LL.Backward decreasing
      : step);
  ignore
    (case "strict, the first prefix empty" ~tri:strict_triangle ~sel:strict_sel
       ~gate_dir:LL.Backward negatives
      : step);
  ignore
    (case "strict, separated ties" ~tri:strict_triangle ~sel:strict_sel ~gate_dir:LL.Backward
       separated
      : step);
  ignore
    (case "suffix (a reversed cummax)" ~tri:upper_triangle ~sel:suffix_sel ~gate_dir:LL.Forward
       negatives
      : step);
  ignore
    (case "suffix, separated ties" ~tri:upper_triangle ~sel:suffix_sel ~gate_dir:LL.Forward
       separated
      : step);
  let hits, misses = first.cache in
  eprintf "cummax step, sibling lowerings: %d hits, %d misses (not part of the golden)\n%!" hits
    misses;
  p "a sibling lowering of the rewritten cummax step hits the analysis cache"
    (hits >= 1 && misses = 0);
  (* Non-dyadic upstream gradients: the scan sums a run from its end, the composed form from its
     start. *)
  let w = Array.init n ~f:(fun o -> 1.1 +. Float.sin (Float.of_int o)) in
  let ties = Array.map separated ~f:(fun v -> v *. 0.37) in
  let composed = training ~fwd:(cummax_of lower_triangle) ~w ~on:false ties in
  let scanned = training ~fwd:(cummax_of lower_triangle) ~w ~on:true ties in
  p "non-dyadic: the gate is rewritten" (gate_scans scanned.optimized.LL.llc = 1);
  p_close "non-dyadic: rewritten x.grad matches the composed within 1e-5 relative" scanned.x_grad
    composed.x_grad ~tol:(close_tol ~tol:1e-5);
  (* The tropical form gates differently -- with no [where] filter, an output whose extremum is -inf
     gates its rejected positions too -- so it is left composed. *)
  let tropical x =
    let tri = lower_triangle () in
    let%op logm = where tri 0. !.neg_inf in
    let%op y = x @^+ "i; i o => o" logm in
    y
  in
  let composed = training ~fwd:tropical ~on:false negatives in
  let scanned = training ~fwd:tropical ~on:true negatives in
  p "tropical @^+: its gradient gate is left composed" (gate_scans scanned.optimized.LL.llc = 0);
  p_all2 "tropical @^+: rewritten x.grad equals the composed bitwise" scanned.x_grad composed.x_grad
    ~f:Float.equal

(* {1 Leg 7: hand-built gradient gates}

   The raw lowering of the cummax backward, built by hand over rows: [P[w, i, o] = where(M(i, o),
   v[w, i], fill)], [Y[w, o]] its neutral-filled reduction, [C[w, o, i] = (Y[w, o] = P[w, i, o])],
   [A[w, i, o] = 0 + where(C[w, o, i], g[w, o], 0)], and the target [T[w, i] += where(M'(i, o), A[w,
   i, o], 0)] over [o]. Every optional builds a near miss. *)

let gate_base = ref 185800

let build_gate ?(rws = 2) ?(op = Ir.Ops.Max) ?(fwd_mask = le) ?(t_mask = le)
    ?(chain_prec = Ir.Ops.single) ?(v_prec = Ir.Ops.single) ?a_prec ?c_prec ?g_prec ?g_operand_prec
    ?(p_operand = Fn.id) ?(g_operand = Fn.id) ?(overwrite_v_after_fwd = false)
    ?(second_a_writer = false) ?(compare_copy = false) ?(row_from_i = false)
    ?(materialize_product = false) ?(materialize_forward = false) ?y_fill () =
  let base = !gate_base in
  gate_base := base + 20;
  let fill = if Ir.Ops.equal_binop op Ir.Ops.Max then neg_inf else Float.infinity in
  let y_fill = Option.value y_fill ~default:fill in
  let a_prec = Option.value a_prec ~default:chain_prec in
  let c_prec = Option.value c_prec ~default:chain_prec in
  let g_prec = Option.value g_prec ~default:chain_prec in
  let g_operand_prec = Option.value g_operand_prec ~default:g_prec in
  let mk = B.node_factory ~first_id:base ~dims:[| 1 |] () in
  (* [chain_prec]: the forward's intermediates, the gate's and the target's precision. *)
  let mkc = B.node_factory ~prec:chain_prec ~first_id:(base + 11) ~dims:[| 1 |] () in
  let ri = mk ~dims:[| n |] "gri" and rq = mk ~dims:[| n |] "grq" in
  let m = mk ~dims:[| n; n |] "gm" and mt = mk ~dims:[| n; n |] "gmt" in
  let v = B.node_factory ~prec:v_prec ~first_id:(base + 18) ~dims:[| rws; n |] () "gv" in
  let g = B.node_factory ~prec:g_prec ~first_id:(base + 10) ~dims:[| rws; n |] () "gg" in
  let t = mkc ~dims:[| rws; n |] "gt" in
  let requests = (v, Tn.Materialize) :: (g, Tn.Materialize) :: B.stored t in
  let pn = mkc ~dims:[| rws; n; n |] "gp" and y = mkc ~dims:[| rws; n |] "gy" in
  let y_copy = mkc ~dims:[| rws; n |] "gy_copy" in
  let cn = B.node_factory ~prec:c_prec ~first_id:(base + 17) ~dims:[| rws; n; n |] () "gc" in
  let an = B.node_factory ~prec:a_prec ~first_id:(base + 15) ~dims:[| rws; n; n |] () "ga" in
  let requests = if materialize_product then (an, Tn.Materialize) :: requests else requests in
  let requests = if materialize_forward then (pn, Tn.Materialize) :: requests else requests in
  let s () = B.sym () in
  let nest3 f =
    let w = s () and a = s () and b = s () in
    B.loop_n w rws (B.loop_n a n (B.loop_n b n (f (B.iter w) (B.iter a) (B.iter b))))
  in
  let k = s () and k' = s () and a = s () and b = s () and a' = s () and b' = s () in
  let mask_def tn mask a b =
    B.loop_n a n
      (B.loop_n b n
         (B.set tn
            [| B.iter a; B.iter b |]
            (mask ~row:None (B.get ri [| B.iter a |]) (B.get rq [| B.iter b |]))))
  in
  let w1 = s () and o1 = s () in
  let w2 = s () and o2 = s () and i2 = s () in
  let w3 = s () and o3 = s () in
  let reduce_y =
    B.loop_n w2 rws
      (B.loop_n o2 n
         (B.loop_n i2 n
            (B.set y
               [| B.iter w2; B.iter o2 |]
               (B.binop_own op
                  (B.get y [| B.iter w2; B.iter o2 |])
                  (B.get pn [| B.iter w2; B.iter i2; B.iter o2 |])))))
  in
  let cmp_y = if compare_copy then y_copy else y in
  let accumulate_a () =
    nest3 (fun w i o ->
        B.set an [| w; i; o |]
          (B.add_own
             (B.get an [| w; i; o |])
             (LL.Ternop
                ( Ir.Ops.Where,
                  (B.get cn [| w; o; i |], c_prec),
                  (g_operand (B.get g [| w; o |]), g_operand_prec),
                  (B.c 0., Ir.Ops.single) ))))
  in
  let llc =
    LL.unflat_lines
      ([
         B.loop_n k n (B.set_at ri (B.iter k) (B.embed k));
         B.loop_n k' n (B.set_at rq (B.iter k') (B.embed k'));
         mask_def m fwd_mask a b;
         mask_def mt t_mask a' b';
         nest3 (fun w i o ->
             B.set pn [| w; i; o |]
               (B.where_own (B.get m [| i; o |]) (p_operand (B.get v [| w; i |])) (B.c fill)));
         B.loop_n w1 rws (B.loop_n o1 n (B.set y [| B.iter w1; B.iter o1 |] (B.c y_fill)));
         reduce_y;
       ]
      @ (if overwrite_v_after_fwd then [ B.set v [| B.fixed 0; B.fixed 0 |] (B.c 0.) ] else [])
      @ (if compare_copy then
           [
             B.loop_n w3 rws
               (B.loop_n o3 n
                  (B.set y_copy [| B.iter w3; B.iter o3 |] (B.get y [| B.iter w3; B.iter o3 |])));
           ]
         else [])
      @ [
          nest3 (fun w o i ->
              (* [row_from_i]: the comparison reads the forward's row at the input position. *)
              let row = if row_from_i then i else w in
              B.set cn [| w; o; i |]
                (B.binop_own Ir.Ops.Cmpeq (B.get cmp_y [| row; o |]) (B.get pn [| row; i; o |])));
          B.zero an;
          accumulate_a ();
        ]
      @ (if second_a_writer then [ accumulate_a () ] else [])
      @ [
          nest3 (fun w i o ->
              B.set t [| w; i |]
                (B.add_own
                   (B.get t [| w; i |])
                   (B.where_own (B.get mt [| i; o |]) (B.get an [| w; i; o |]) (B.c 0.))));
        ])
  in
  (llc, v, g, t, requests)

let gate_seed ?(gradient_offset = 1.) ~rws () =
  let v = payload ~rws ~len:n in
  let dims = [| rws; n |] in
  (* Upstream gradients clear of zero, and a target holding earlier contributions. *)
  let g =
    Array.init (rws * n)
      ~f:(Ll_test.cycle_flat ~dims ~modulus:11 ~offset:gradient_offset ~stride:1.)
  in
  let t = Array.init (rws * n) ~f:(Ll_test.cycle_flat ~dims ~modulus:9 ~offset:(-4.) ~stride:1.) in
  (v, g, t)

let run_gate ~requests ~name ?ctx ?(rws = 2) ?gradient_offset ?(prepare_rewritten = Fn.id)
    ?(v_adjust = Fn.id) llc (v, g, t) =
  let vs, gs, ts = gate_seed ?gradient_offset ~rws () in
  let vs = v_adjust vs in
  let rewritten = Prefix_scan.rewrite llc in
  let seed = [ (v, vs); (g, gs); (t, ts) ] in
  let _, composed =
    B.optimize_and_execute ~requests ?ctx ~name:(name ^ "_comp") llc ~seed ~read:[ t ]
  in
  let o, scanned =
    B.optimize_and_execute ~requests ?ctx ~name:(name ^ "_scan") (prepare_rewritten rewritten) ~seed
      ~read:[ t ]
  in
  (rewritten, o, List.hd_exn composed, List.hd_exn scanned)

let () =
  printf "--- leg 7: hand-built gradient gates, executed ---\n";
  let rws = 2 in
  let recognized name ~op_fn ~fill ~sel ?op ?fwd_mask ?t_mask () =
    let llc, v, g, t, requests = build_gate ~rws ?op ?fwd_mask ?t_mask () in
    let rewritten, o, composed, scanned = run_gate ~requests ~name llc (v, g, t) in
    let vs, gs, ts = gate_seed ~rws () in
    let want =
      Array.concat
        (List.init rws ~f:(fun row ->
             let xs = Array.sub vs ~pos:(row * n) ~len:n
             and gr = Array.sub gs ~pos:(row * n) ~len:n in
             let ys = selected_extremum ~op:op_fn ~fill ~sel xs in
             Array.map2_exn
               (Array.sub ts ~pos:(row * n) ~len:n)
               (gate_oracle ~ys ~sel ~g:gr xs) ~f:( +. )))
    in
    report (name ^ ", rewritten") scanned;
    pf "%s: the rewrite emits the forward scan and its gate scan" name
      (gate_scans rewritten = 1 && scans rewritten = 2);
    pf "%s: the gate scan survives optimization" name (gate_scans o.LL.llc = 1);
    pf_all2 "%s: rewritten equals the composed execution bitwise" name scanned composed
      ~f:Float.equal;
    pf_all2 "%s: rewritten equals the tie-rule oracle" name scanned want ~f:Float.equal;
    pf "%s: the rewrite is idempotent" name (LL.equal (Prefix_scan.rewrite rewritten) rewritten)
  in
  recognized "gg_max" ~op_fn:Float.max ~fill:neg_inf ~sel:(fun i o -> i <= o) ();
  recognized "gg_min (a cummin)" ~op:Ir.Ops.Min ~op_fn:Float.min ~fill:Float.infinity
    ~sel:(fun i o -> i <= o)
    ();
  recognized "gg_min_strict" ~op:Ir.Ops.Min ~op_fn:Float.min ~fill:Float.infinity
    ~fwd_mask:(fun ~row:_ a b -> B.binop_own Ir.Ops.Cmplt a b)
    ~t_mask:(fun ~row:_ a b -> B.binop_own Ir.Ops.Cmplt a b)
    ~sel:(fun i o -> i < o)
    ();
  recognized "gg_max_suffix" ~op_fn:Float.max ~fill:neg_inf
    ~fwd_mask:(fun ~row:_ a b -> B.binop_own Ir.Ops.Cmple b a)
    ~t_mask:(fun ~row:_ a b -> B.binop_own Ir.Ops.Cmple b a)
    ~sel:(fun i o -> i >= o)
    ();
  let left_composed ?ctx ?(rws = rws) ?gradient_offset ?prepare_rewritten ?v_adjust label
      (llc, v, g, t, requests) =
    let rewritten, _, composed, scanned =
      run_gate ~requests ~name:label ?ctx ~rws ?gradient_offset ?prepare_rewritten ?v_adjust llc
        (v, g, t)
    in
    report (label ^ ", composed") composed;
    report (label ^ ", rewritten") scanned;
    pf "%s: the gate is left composed" label (gate_scans rewritten = 0);
    pf_all2 "%s: rewritten equals the composed execution bitwise" label scanned composed
      ~f:Float.equal
  in
  left_composed "gg_mismatched (the gate's triangle is strict, the forward's is not)"
    (build_gate ~rws ~t_mask:(fun ~row:_ a b -> B.binop_own Ir.Ops.Cmplt a b) ());
  left_composed "gg_second_writer (a second contribution into the gate's product)"
    (build_gate ~rws ~second_a_writer:true ());
  left_composed "gg_copy (the gate compares a copy of the extremum)"
    (build_gate ~rws ~compare_copy:true ());
  left_composed "gg_fill (the extremum's fill is 0, not -inf)" (build_gate ~rws ~y_fill:0. ());
  left_composed "gg_prec (the gate's product is f16, the target f32)"
    (build_gate ~rws ~a_prec:Ir.Ops.half ());
  (* The gate's equality stored at f16 beside an f32 extremum: it computes at f16, where 2049 and
     2048 compare equal. *)
  left_composed "gg_narrow (the gate's equality is f16, the extremum f32)"
    (build_gate ~rws ~c_prec:Ir.Ops.half ());
  (* An f16 chain over an f32 payload: [C] compares the stored, rounded [P]. Both the forward scan
     and its gradient gate read the payload rounded to f16 (gh-ocannl-2730, gh-ocannl-2810). *)
  (let nudge = Float.ldexp 1. (-13) in
   let v_adjust =
     Array.mapi ~f:(fun cell x ->
         x +. (nudge *. Ll_test.cycle_flat ~dims:[| n |] ~modulus:2 ~offset:0. ~stride:1. (cell % n)))
   in
   let seeded, gs_seed, ts_seed = gate_seed ~rws () in
   let adjusted = v_adjust seeded in
   let f16 = Ir.Ops.round_to_prec Ir.Ops.half in
   let sel i o = i <= o in
   let ties =
     List.concat_map (List.range 0 rws) ~f:(fun row ->
         let xs = Array.sub adjusted ~pos:(row * n) ~len:n in
         let ys = cummax (Array.map xs ~f:f16) in
         List.concat_map (List.range 0 n) ~f:(fun j ->
             List.map (List.range 0 j) ~f:(fun i -> (xs.(i), xs.(j), ys.(j)))))
   in
   let gate_oracle_rows ~transform =
     Array.concat
       (List.init rws ~f:(fun row ->
            let xs = Array.map (Array.sub adjusted ~pos:(row * n) ~len:n) ~f:transform in
            let gr = Array.sub gs_seed ~pos:(row * n) ~len:n in
            let ys = selected_extremum ~op:Float.max ~fill:neg_inf ~sel xs in
            Array.map2_exn
              (Array.sub ts_seed ~pos:(row * n) ~len:n)
              (gate_oracle ~ys ~sel ~g:gr xs) ~f:( +. )))
   in
   let want_f16 = gate_oracle_rows ~transform:f16 in
   let wrong_unrounded =
     Array.concat
       (List.init rws ~f:(fun row ->
            let raw_xs = Array.sub adjusted ~pos:(row * n) ~len:n in
            let ys = selected_extremum ~op:Float.max ~fill:neg_inf ~sel (Array.map raw_xs ~f:f16) in
            let gr = Array.sub gs_seed ~pos:(row * n) ~len:n in
            Array.map2_exn
              (Array.sub ts_seed ~pos:(row * n) ~len:n)
              (gate_oracle ~ys ~sel ~g:gr raw_xs)
              ~f:( +. )))
   in
   p_exists "gg_wide_payload: distinct f32 payloads store as one f16 extremum of the forward" ties
     ~f:(fun (a, b, y) ->
       (not (Float.equal a b)) && Float.equal (f16 a) (f16 b) && Float.equal (f16 b) y);
   p_exists "gg_wide_payload: comparing unrounded f32 payloads would miss ties"
     (List.zip_exn (Array.to_list wrong_unrounded) (Array.to_list want_f16))
     ~f:(fun (a, b) -> not (Float.equal a b));
   let check_narrow_gate ~name ~kind ~want built =
     let llc, v, g, t, requests = built in
     let rewritten, o, composed, scanned = run_gate ~requests ~name ~rws ~v_adjust llc (v, g, t) in
     report (name ^ ", composed") composed;
     report (name ^ ", rewritten") scanned;
     pf "%s: the rewrite emits the forward scan and its gate scan" name
       (gate_scans rewritten = 1
       && scans rewritten = 2
       && forward_scans rewritten = 1
       && backward_scans rewritten = 1);
     (match kind with
     | `Read ->
         pf "%s: the forward scan reads the payload rounded to f16" name
           (rounded_steps ~prec:Ir.Ops.half rewritten = 1);
         pf "%s: the gate comparison reads the payload rounded to f16" name
           (gate_rounded_cmp ~prec:Ir.Ops.half ~kind:`Read rewritten = 1)
     | `Scope ->
         pf "%s: the forward scan wraps its computed payload in an f16 scope" name
           (rounded_scope_steps ~prec:Ir.Ops.half rewritten = 1);
         pf "%s: the gate comparison wraps its computed payload in an f16 scope" name
           (gate_rounded_cmp ~prec:Ir.Ops.half ~kind:`Scope rewritten = 1));
     pf "%s: the gate scan survives optimization" name (gate_scans o.LL.llc = 1);
     pf_all2 "%s: rewritten equals the composed execution bitwise" name scanned composed
       ~f:Float.equal;
     pf_all2 "%s: rewritten equals the tie-rule oracle" name scanned want ~f:Float.equal;
     pf "%s: the rewrite is idempotent" name (LL.equal (Prefix_scan.rewrite rewritten) rewritten)
   in
   check_narrow_gate ~name:"gg_wide_payload (the payload is f32, the forward and its gate f16)"
     ~kind:`Read ~want:want_f16
     (build_gate ~rws ~chain_prec:Ir.Ops.half ~v_prec:Ir.Ops.single ~materialize_forward:true ());
   (* Part 3 in a gradient gate: the forward [P] already carries [Round_read] on its read leaf. *)
   check_narrow_gate ~name:"gg_masked_rounded_payload (the forward already carries Round_read)"
     ~kind:`Read ~want:want_f16
     (build_gate ~rws ~chain_prec:Ir.Ops.half ~v_prec:Ir.Ops.single ~materialize_forward:true
        ~p_operand:(function
          | LL.Get (src, idcs) -> LL.Round_read (LL.Read_get (src, idcs), Ir.Ops.half)
          | _ -> assert false)
        ());
   (* Part 2 in a gradient gate: computed narrow f16 payload [v * 3.] in [P]. *)
   let want_computed = gate_oracle_rows ~transform:(fun x -> f16 (x *. 3.)) in
   check_narrow_gate ~name:"gg_computed_payload (computed f16 payload in forward and gate)"
     ~kind:`Scope ~want:want_computed
     (build_gate ~rws ~chain_prec:Ir.Ops.half ~v_prec:Ir.Ops.single ~materialize_forward:true
        ~p_operand:(fun v -> B.mul_own v (B.c 3.))
        ());
   (* The dead gate chain must not charge the shared mask once per row. *)
   let llc_unforced, v_u, g_u, t_u, requests =
     build_gate ~rws ~chain_prec:Ir.Ops.half ~v_prec:Ir.Ops.single ~materialize_forward:false
       ~p_operand:(fun v -> B.mul_own v (B.c 3.))
       ()
   in
   let _, o_u, composed, scanned =
     run_gate ~requests ~name:"gg_computed_unforced" ~rws ~v_adjust llc_unforced (v_u, g_u, t_u)
   in
   p "gg_computed_payload (unforced P): rewritten writes no n x n node"
     (Set.is_empty (square_writes o_u.LL.llc));
   p_all2 "gg_computed_payload (unforced P): rewritten equals composed bitwise" scanned composed
     ~f:Float.equal;
   (* Intervening write to [v] between the forward and the gate: [quiet] catches [v] inside
      [Round_read] and declines the gate. *)
   left_composed ~v_adjust
     "gg_wide_payload_overwritten (intervening write to v between forward and gate)"
     (build_gate ~rws ~chain_prec:Ir.Ops.half ~v_prec:Ir.Ops.single ~materialize_forward:true
        ~overwrite_v_after_fwd:true ()));
  (* The forward's row read at the input position: [Y[i, o]] and [P[i, i, o]], a diagonal walk the
     scan would not follow. *)
  left_composed ~rws:n "gg_row_from_i (the gate reads the forward's row at the input position)"
    (build_gate ~rws:n ~row_from_i:true ());
  (* The f16 read annotation passes the read-precision check, leaving the f32 storage check to
     reject the gate. Keep the product stored so the composed execution rounds odd gradients above
     2048 before summing them. If the rewrite moves the read into an f32 sum, re-describe its
     operand annotation for execution so the parity claim can see the arithmetic. *)
  left_composed ~gradient_offset:2049. ~prepare_rewritten:LL.describe_operand_precisions
    "gg_wide_grad (the upstream gradient is f32, the gate's product f16)"
    (build_gate ~rws ~chain_prec:Ir.Ops.half ~v_prec:Ir.Ops.half ~g_prec:Ir.Ops.single
       ~g_operand_prec:Ir.Ops.half ~materialize_product:true ());
  (* cc computes the multiply in f32 even with an f16 input. At row 0, index 3, rounding each
     contribution through the f16 product gives 5152 after the final store, while summing the
     unrounded products gives 5148. *)
  left_composed ~ctx:(Context.cpu ()) ~gradient_offset:2056.
    "gg_computed_grad (the upstream gradient is computed)"
    (build_gate ~rws ~chain_prec:Ir.Ops.half ~v_prec:Ir.Ops.half
       ~g_operand:(fun g -> B.mul_own g (B.c 1.25))
       ~materialize_product:true ())

(* {1 Leg 8: constant masks (gh-ocannl-1858)}

   A host constant's registered data can prove that the mask is a triangle. An opted-out [init] mask
   stays composed so the routine can read changes made after compilation. *)

let mask_values sel = Array.init (n * n) ~f:(fun c -> if sel (c / n) (c % n) then 1. else 0.)
let literal values = NTDSL.ndarray values ~label:[ "tri_lit" ] ~output_dims:[ n; n ] ()

let init_triangle ?mutable_ () =
  NTDSL.init ?mutable_ ~l:"tri_init" ~prec:Ir.Ops.single ~o:[ n; n ]
    ~f:(function [| i; o |] -> if i <= o then 1. else 0. | _ -> assert false)
    ()

let matvec values xs =
  Array.init n ~f:(fun o ->
      Array.foldi xs ~init:0. ~f:(fun i acc x -> acc +. (x *. values.((i * n) + o))))

let () =
  printf "--- leg 8: constant masks ---\n";
  let lit label ~scans_want ~exact sel =
    check_variant label ~scans_want ~exact (fun () ->
        let x = input "x" ints and tri = literal (mask_values sel) in
        let%op y = x +* "i; i o => o" tri in
        y)
  in
  lit "literal (i <= o): an inclusive prefix" ~scans_want:one_forward ~exact:(cumsum ints)
    (fun i o -> i <= o);
  lit "literal (i < o): an exclusive prefix" ~scans_want:one_forward
    ~exact:(cumsum ~inclusive:false ints) (fun i o -> i < o);
  lit "literal (i >= o): an inclusive suffix" ~scans_want:one_backward
    ~exact:(suffix ( +. ) 0. ints) (fun i o -> i >= o);
  lit "literal (i > o): an exclusive suffix" ~scans_want:one_backward
    ~exact:(suffix ~inclusive:false ( +. ) 0. ints) (fun i o -> i > o);
  check_variant "init (i <= o): an inclusive prefix" ~scans_want:one_forward ~exact:(cumsum ints)
    (fun () ->
      let x = input "x" ints and tri = init_triangle () in
      [%op x +* "i; i o => o" tri]);
  (* One interior cell off the triangle. *)
  let near = mask_values (fun i o -> i <= o) in
  near.((3 * n) + 10) <- 0.;
  let build_near () =
    let x = input "x" ints and tri = literal near in
    let%op y = x +* "i; i o => o" tri in
    y
  in
  let composed = forward ~on:false build_near and scanned = forward ~on:true build_near in
  p "a literal one cell off the triangle is left alone" (scans scanned.optimized.LL.llc = 0);
  p_all2 "the near-triangle literal: rewritten equals the composed bitwise" scanned.values
    composed.values ~f:Float.equal;
  p_all2 "the near-triangle literal: rewritten equals the host product" scanned.values
    (matvec near ints) ~f:Float.equal;
  Tensor.unsafe_reinitialize ();
  Prefix_scan.set_enabled (Some true);
  let x = input "x" ints in
  let tri = init_triangle ~mutable_:true () in
  let%op y = x +* "i; i o => o" tri in
  let captured = ref None in
  let ctx = Train.init_params (Context.auto ()) Idx.Empty y in
  let ctx, routine =
    Context.compile
      ~requests:[ (y.Tensor.value, Materialize); (y.Tensor.value, Observe) ]
      ~name:"init_mask"
      ~lowered_transform:(fun o ->
        captured := Some o;
        [ o ])
      ctx y.Tensor.forward Idx.Empty
  in
  let ctx = Context.run ctx routine in
  let before = Context.get_values ctx y.Tensor.value in
  let ctx = Context.set_values ctx tri.Tensor.value (mask_values (fun i o -> i >= o)) in
  let ctx = Context.run ctx routine in
  let after = Context.get_values ctx y.Tensor.value in
  Prefix_scan.set_enabled None;
  p "an NTDSL.init triangle (mutable host data) is left alone"
    (scans (Option.value_exn !captured).LL.llc = 0);
  p_all2 "the init triangle: the routine computes the prefix sums" before (cumsum ints)
    ~f:Float.equal;
  p_all2 "the init triangle, rewritten by the host: the same routine computes the suffix sums" after
    (suffix ( +. ) 0. ints) ~f:Float.equal

(* {1 Leg 9: split-routine replay and inherited computations (gh-ocannl-2959)}

   Deleting unfolded [P] inside [Prefix_scan.rewrite] is unsound across routine boundaries because
   [Prefix_scan] has no [optimize_ctx]: (a) a split [Train.forward_once] followed by
   [Train.update_once] on [cummax_of] needs [P]'s deferred virtual definition for [einmax1]'s
   backward equality gate; (b) an inherited computation reading [P] (placed [On_device] or [Local]
   by an earlier routine while [Tn.declared_mode P = None]) needs [P]'s write to survive in the
   rewritten routine. *)

let () =
  printf "--- leg 9: split-routine replay and inherited computations ---\n";
  (* 9a: split forward_once + update_once on cummax_of. *)
  let run_split_cummax ~on xs =
    Tensor.unsafe_reinitialize ();
    Prefix_scan.set_enabled (Some on);
    let x = input ~grad_spec:Tensor.Require_grad "x" xs in
    let w = input "w" weights and w2 = input "w2" weights2 in
    let y = cummax_of lower_triangle x in
    let fwd_opt = inspect y in
    let ctx = Train.forward_once (Context.auto ()) y in
    let%op loss = (y *. w) ++ "... | ... => 0" + ((x *. w2) ++ "... | ... => 0") in
    let x_grad = (Option.value_exn x.Tensor.diff).Tensor.grad in
    let ctx = Train.update_once ~requests:[ (x_grad, Materialize); (x_grad, Observe) ] ctx loss in
    let y_vals = Context.get_values ctx y.Tensor.value
    and x_grad_vals = Context.get_values ctx x_grad in
    Prefix_scan.set_enabled None;
    (fwd_opt, y_vals, x_grad_vals)
  in
  let _, comp_y, comp_g = run_split_cummax ~on:false separated in
  let scan_fwd, scan_y, scan_g = run_split_cummax ~on:true separated in
  let sel i o = i <= o in
  let ys_oracle = selected_extremum ~op:Float.max ~fill:neg_inf ~sel separated in
  let want_g =
    Array.map2_exn (gate_oracle ~ys:ys_oracle ~sel ~g:weights separated) weights2 ~f:( +. )
  in
  report "split_cummax_fwd_bwd, rewritten x.grad" scan_g;
  p "split_cummax_fwd_bwd: forward emits one scan and writes no n x n node"
    (forward_scans scan_fwd.LL.llc = 1 && Set.is_empty (square_writes scan_fwd.LL.llc));
  p_all2 "split_cummax_fwd_bwd: rewritten y and x.grad equal composed split run bitwise"
    (Array.append scan_y scan_g) (Array.append comp_y comp_g) ~f:Float.equal;
  p_all2 "split_cummax_fwd_bwd: rewritten x.grad equals tie-rule oracle" scan_g want_g
    ~f:Float.equal;
  (* Shared builder for 9b / 9c: routine writing masked [p], reducing [p] into [y], and copying an
     inherited virtual [v_def] into [out]. *)
  let len = 6 in
  let pay = payload ~rws:1 ~len in
  let want_y = cumsum pay in
  let want_out =
    Array.init (len * len) ~f:(fun c ->
        let a = c / len and b = c % len in
        (if a <= b then pay.(a) else 0.) +. 100.)
  in
  let p_old = Array.init (len * len) ~f:(fun k -> 41. +. Float.of_int k) in
  let stale_out = Array.map p_old ~f:(fun x -> x +. 100.) in
  let build_consumer_routine ~first_id ~p_tn ~v_def ~v_in ~y ~out =
    let mk = B.node_factory ~first_id ~dims:[| 1 |] () in
    let ri = mk ~dims:[| len |] "sri" and rq = mk ~dims:[| len |] "srq" in
    let m = mk ~dims:[| len; len |] "sm" in
    let k = B.sym () and k' = B.sym () and a = B.sym () and b = B.sym () in
    let sw = B.sym () and sr = B.sym () and sq = B.sym () in
    let fy = B.sym () and fq = B.sym () in
    let row = B.sym () and q = B.sym () and r = B.sym () in
    let ow = B.sym () and oa = B.sym () and ob = B.sym () in
    LL.unflat_lines
      [
        B.loop_n k len (B.set_at ri (B.iter k) (B.embed k));
        B.loop_n k' len (B.set_at rq (B.iter k') (B.embed k'));
        B.loop_n a len
          (B.loop_n b len
             (B.set m
                [| B.iter a; B.iter b |]
                (B.binop_own Ir.Ops.Cmple (B.get ri [| B.iter a |]) (B.get rq [| B.iter b |]))));
        B.loop_n sw 1
          (B.loop_n sr len
             (B.loop_n sq len
                (B.set p_tn
                   [| B.iter sw; B.iter sr; B.iter sq |]
                   (B.where_own
                      (B.get m [| B.iter sr; B.iter sq |])
                      (B.get v_in [| B.iter sw; B.iter sr |])
                      (B.c 0.)))));
        B.loop_n fy 1 (B.loop_n fq len (B.set y [| B.iter fy; B.iter fq |] (B.c 0.)));
        B.loop_n row 1
          (B.loop_n q len
             (B.loop_n r len
                (B.set y
                   [| B.iter row; B.iter q |]
                   (B.add_own
                      (B.get y [| B.iter row; B.iter q |])
                      (B.get p_tn [| B.iter row; B.iter r; B.iter q |])))));
        B.loop_n ow 1
          (B.loop_n oa len
             (B.loop_n ob len
                (B.set out
                   [| B.iter ow; B.iter oa; B.iter ob |]
                   (B.get v_def [| B.iter ow; B.iter oa; B.iter ob |]))));
      ]
  in
  (* 9b: inherited computation reading undeclared [P] placed [On_device] by routine A. *)
  (let mk = B.node_factory ~first_id:179800 ~dims:[| 1 |] () in
   let p_tn = mk ~dims:[| 1; len; len |] "sp_od" in
   let v_def = mk ~dims:[| 1; len; len |] "sv_od" in
   let v_in = mk ~dims:[| 1; len |] "svin_od" in
   let y = mk ~dims:[| 1; len |] "sy_od" in
   let out = mk ~dims:[| 1; len; len |] "sout_od" in
   let ctx =
     B.admit
       ~requests:
         [ (v_in, Materialize); (y, Materialize); (y, Observe); (out, Materialize); (out, Observe) ]
       (LL.empty_optimize_ctx ())
   in
   let llc_a =
     let sw = B.sym () and sa = B.sym () and sb = B.sym () in
     B.loop_n sw 1
       (B.loop_n sa len
          (B.loop_n sb len
             (B.set v_def
                [| B.iter sw; B.iter sa; B.iter sb |]
                (B.add_own (B.get p_tn [| B.iter sw; B.iter sa; B.iter sb |]) (B.c 100.)))))
   in
   let o_a, o_a_next = B.optimize_chain ctx ~name:"ps_split_od_a" llc_a in
   p "split_inherited_on_device_p: routine A defers v_def and places undeclared P On_device"
     (B.known_virtual o_a v_def && B.known_non_virtual o_a p_tn
     && Option.is_none (Tn.declared_mode p_tn));
   let llc_b = build_consumer_routine ~first_id:179810 ~p_tn ~v_def ~v_in ~y ~out in
   let rewritten_b = Prefix_scan.rewrite llc_b in
   let o_comp = B.optimize_in o_a_next ~name:"ps_split_od_comp" llc_b in
   let o_scan = B.optimize_in o_a_next ~name:"ps_split_od_scan" rewritten_b in
   let seed = [ (p_tn, p_old); (v_in, pay); (y, B.blank len); (out, B.blank (len * len)) ] in
   let comp_res = B.execute ~name:"ps_split_od_comp" o_comp ~seed ~read:[ y; out ] in
   let scan_res = B.execute ~name:"ps_split_od_scan" o_scan ~seed ~read:[ y; out ] in
   let comp_y, comp_out = (List.nth_exn comp_res 0, List.nth_exn comp_res 1) in
   let scan_y, scan_out = (List.nth_exn scan_res 0, List.nth_exn scan_res 1) in
   p "split_inherited_on_device_p: rewrite emits one scan and scan survives optimization"
     (scans rewritten_b = 1 && scans o_scan.LL.llc = 1);
   p_all2 "split_inherited_on_device_p: rewritten y equals composed bitwise" scan_y comp_y
     ~f:Float.equal;
   p_all2 "split_inherited_on_device_p: rewritten out equals composed bitwise" scan_out comp_out
     ~f:Float.equal;
   p_all2 "split_inherited_on_device_p: rewritten y equals host cumsum" scan_y want_y ~f:Float.equal;
   p_all2 "split_inherited_on_device_p: rewritten out observes B's new P" scan_out want_out
     ~f:Float.equal;
   p_exists "split_inherited_on_device_p: out differs from stale pre-write P"
     (List.zip_exn (Array.to_list scan_out) (Array.to_list stale_out))
     ~f:(fun (a, b) -> not (Float.equal a b)));
  (* 9c: inherited computation reading undeclared [P] finalized [Local] by routine A. *)
  let mk = B.node_factory ~first_id:179850 ~dims:[| 1 |] () in
  let seed_a = mk ~dims:[| 1; len; len |] "ssa_loc" in
  let out_a = mk ~dims:[| 1; len; len |] "souta_loc" in
  let out_b = mk ~dims:[| 1; len; len |] "soutb_loc" in
  let p_tn = mk ~dims:[| 1; len; len |] "sp_loc" in
  let v_def = mk ~dims:[| 1; len; len |] "sv_loc" in
  let v_in = mk ~dims:[| 1; len |] "svin_loc" in
  let y = mk ~dims:[| 1; len |] "sy_loc" in
  let out_c = mk ~dims:[| 1; len; len |] "soutc_loc" in
  let ctx =
    B.admit
      ~requests:
        [
          (seed_a, Materialize);
          (out_a, Materialize);
          (out_b, Materialize);
          (v_in, Materialize);
          (y, Materialize);
          (out_c, Materialize);
          (v_def, Require_virtual);
        ]
      (LL.empty_optimize_ctx ())
  in
  let iprec = Ir.Ops.index_prec () in
  let llc_a =
    let sw = B.sym () and sa = B.sym () and sb = B.sym () in
    let ow = B.sym () and oa = B.sym () and ob = B.sym () in
    LL.unflat_lines
      [
        B.loop_n sw 1
          (B.loop_n sa len
             (B.loop_n sb len
                (B.if_at iprec
                   (LL.Binop (Ir.Ops.Cmplt, (B.embed sa, iprec), (B.c (Float.of_int len), iprec)))
                   (B.set p_tn
                      [| B.iter sw; B.iter sa; B.iter sb |]
                      (B.add_own (B.get seed_a [| B.iter sw; B.iter sa; B.iter sb |]) (B.c 10.))))));
        B.loop_n ow 1
          (B.loop_n oa len
             (B.loop_n ob len
                (B.set out_a
                   [| B.iter ow; B.iter oa; B.iter ob |]
                   (B.get p_tn [| B.iter ow; B.iter oa; B.iter ob |]))));
      ]
  in
  let o_a = B.optimize_in ctx ~name:"ps_split_loc_a" llc_a in
  let linked_a, o_a =
    B.link_finalized ~ctx:(Context.auto ()) ~placements:[ p_tn ] ~name:"ps_split_loc_a" o_a
  in
  ignore (B.run_linked linked_a ~seed:[ (seed_a, p_old) ] : Context.t);
  p "split_inherited_local_p: routine A finalizes undeclared P as Local"
    (B.known_local o_a p_tn && Option.is_none (Tn.declared_mode p_tn));
  let llc_b =
    let sw = B.sym () and sa = B.sym () and sb = B.sym () in
    let vw = B.sym () and va = B.sym () and vb = B.sym () in
    let ow = B.sym () and oa = B.sym () and ob = B.sym () in
    LL.unflat_lines
      [
        B.loop_n sw 1
          (B.loop_n sa len
             (B.loop_n sb len
                (B.set p_tn
                   [| B.iter sw; B.iter sa; B.iter sb |]
                   (B.add_own (B.get seed_a [| B.iter sw; B.iter sa; B.iter sb |]) (B.c 10.)))));
        B.loop_n vw 1
          (B.loop_n va len
             (B.loop_n vb len
                (B.set v_def
                   [| B.iter vw; B.iter va; B.iter vb |]
                   (B.add_own (B.get p_tn [| B.iter vw; B.iter va; B.iter vb |]) (B.c 100.)))));
        B.loop_n ow 1
          (B.loop_n oa len
             (B.loop_n ob len
                (B.set out_b
                   [| B.iter ow; B.iter oa; B.iter ob |]
                   (B.get v_def [| B.iter ow; B.iter oa; B.iter ob |]))));
      ]
  in
  let o_b, o_b_next = B.optimize_chain o_a.LL.optimize_ctx ~name:"ps_split_loc_b" llc_b in
  p "split_inherited_local_p: routine B stores v_def template reading Local P"
    (B.known_virtual o_b v_def);
  let llc_c = build_consumer_routine ~first_id:179870 ~p_tn ~v_def ~v_in ~y ~out:out_c in
  let rewritten_c = Prefix_scan.rewrite llc_c in
  let requests = [ (y, Tn.Observe); (out_c, Tn.Observe) ] in
  let o_comp = B.optimize_in ~requests o_b_next ~name:"ps_split_loc_comp" llc_c in
  let o_scan = B.optimize_in ~requests o_b_next ~name:"ps_split_loc_scan" rewritten_c in
  let seed = [ (v_in, pay); (y, B.blank len); (out_c, B.blank (len * len)) ] in
  let comp_res = B.execute ~name:"ps_split_loc_comp" o_comp ~seed ~read:[ y; out_c ] in
  let scan_res = B.execute ~name:"ps_split_loc_scan" o_scan ~seed ~read:[ y; out_c ] in
  let comp_y, comp_out = (List.nth_exn comp_res 0, List.nth_exn comp_res 1) in
  let scan_y, scan_out = (List.nth_exn scan_res 0, List.nth_exn scan_res 1) in
  p "split_inherited_local_p: rewrite emits one scan and C compiles with P Local"
    (scans rewritten_c = 1 && scans o_scan.LL.llc = 1 && B.known_local o_scan p_tn);
  p_all2 "split_inherited_local_p: rewritten y equals composed bitwise" scan_y comp_y ~f:Float.equal;
  p_all2 "split_inherited_local_p: rewritten out equals composed bitwise" scan_out comp_out
    ~f:Float.equal;
  p_all2 "split_inherited_local_p: rewritten y equals host cumsum" scan_y want_y ~f:Float.equal;
  p_all2 "split_inherited_local_p: rewritten out observes C's covered Local P" scan_out want_out
    ~f:Float.equal

(* {1 Leg 10: the visit cost of a bypassed store (gh-ocannl-2959)}

   Leg 9's inherited readers also have a placement for P. Isolate the two roots here by specializing
   one analysis with each fact separately. The rank change makes the single surviving read a visit
   even with the same-position exemption. *)
let flip_cost u (o : LL.optimized) =
  List.find_map o.flip_candidates ~f:(fun fc ->
      match fc.LL.fc_alternatives with
      | [ fa ] when Tn.equal fc.fc_tn u -> Some fa.fa_recompute_cost
      | _ -> None)

let () =
  printf "--- leg 10: visits after bypassing a store ---\n";
  let width = 3 in
  let mk = B.node_factory ~first_id:179950 ~dims:[| n |] () in
  let x = mk "x" and u = mk "u" and y = mk ~dims:[| n; 1 |] "y" in
  let matrix = [| n; width |] in
  let stored = mk ~dims:matrix "stored" and reader = mk ~dims:matrix "reader" in
  let row f =
    let i = B.sym () in
    B.loop_n i n (f (B.iter i))
  in
  let cells f =
    row (fun i ->
        let j = B.sym () in
        B.loop_n j width (f i j [| i; B.iter j |]))
  in
  let def =
    row (fun i ->
        let v = B.get x [| i |] in
        B.set_at u i (B.add_own v v))
  in
  let use = row (fun i -> B.set y [| i; B.fixed 0 |] (B.get u [| i |])) in
  let store ~accumulate =
    cells (fun i j at ->
        let value = B.add_own (B.get u [| i |]) (B.embed j) in
        B.set stored at (if accumulate then B.add_own (B.get stored at) value else value))
  in
  let raw = LL.unflat_lines [ def; store ~accumulate:false; use ] in
  let analysis = LL.analyze_proc [] raw in
  let ctx =
    B.admit
      ~requests:[ (x, Materialize); (y, Materialize); (y, Observe) ]
      (LL.empty_optimize_ctx ())
  in
  let cost = flip_cost u in
  let single = LL.specialize_proc ctx (LL.analyze_proc [] (B.seq def use)) in
  let dead = LL.specialize_proc ctx analysis in
  p "bypassed P: placement and flip cost match one live read"
    (B.known_virtual dead u
    && Option.is_some (cost single)
    && Option.equal Int.equal (cost dead) (cost single));
  let full label o =
    p
      (label ^ ": placement and flip cost match all visits")
      (B.known_non_virtual o u
      &&
      match (cost single, cost o) with
      | Some one, Some all -> one > 0 && all = (width + 1) * one
      | _ -> false)
  in
  let placed = LL.specialize_proc (LL.decide_materialized ctx [ stored ]) analysis in
  full "on-device P" placed;
  (* Import only the stored reader, so P's placement in its original lineage cannot independently
     pin its producer. *)
  let _, prior =
    B.optimize_chain ctx ~name:"ps_visits_prior"
      (cells (fun _ _ at -> B.set reader at (B.get stored at)))
  in
  let inherited = LL.specialize_proc { ctx with computations = prior.computations } analysis in
  full "inherited reader of P" inherited;
  full "opaque statement"
    (LL.specialize_proc ctx
       (LL.analyze_proc [] (B.seq raw (LL.Staged_compilation (fun () -> PPrint.empty)))));
  let with_store label stmt =
    full label (LL.specialize_proc ctx (LL.analyze_proc [] (LL.unflat_lines [ def; stmt; use ])))
  in
  with_store "uninitialized accumulator" (store ~accumulate:true);
  with_store "guarded store" (B.if_ (B.get x [| B.fixed 0 |]) (store ~accumulate:false));
  with_store "scan store"
    (row (fun i ->
         let j = B.sym () in
         B.scan ~upto:(width - 1) j ~carried:[]
           (B.set stored [| i; B.iter j |] (B.add_own (B.get u [| i |]) (B.embed j)))));
  let seed = [ (x, Array.init n ~f:(fun i -> Float.of_int ((10 * i) + 1))); (y, B.blank n) ] in
  let result name o = List.hd_exn (B.execute ~name o ~seed ~read:[ y ]) in
  let reference =
    result "ps_visits_materialized"
      (LL.specialize_proc (LL.decide_materialized ctx [ u; stored ]) analysis)
  in
  List.iter
    [ ("dead", dead); ("placed", placed); ("inherited", inherited) ]
    ~f:(fun (label, o) ->
      p_all2
        (label ^ " P: output equals materialized execution")
        (result ("ps_visits_" ^ label) o)
        reference ~f:Float.equal);
  (* gh-ocannl-3037: as with a query gradient feeding a weight gradient, [u] has a second reader
     whose result is observable but has no placement yet. Reuse the bypassed analysis so the only
     new fact at specialization is observability. *)
  let ctx = B.admit ~requests:[ (stored, Observe) ] ctx in
  let observable = LL.specialize_proc ctx analysis in
  full "observable gradient" observable;
  let gradient name o = List.hd_exn (B.execute ~name o ~seed ~read:[ stored ]) in
  p_all2 "observable gradient: output equals materialized execution"
    (gradient "ps_visits_observable" observable)
    (gradient "ps_visits_gradient_reference"
       (LL.specialize_proc (LL.decide_materialized ctx [ u; stored ]) analysis))
    ~f:Float.equal

(* gh-ocannl-3059: only the next routine consumes the clearing reduction. Each R cell reads itself
   [terms] times, but each U cell is needed once per row. *)
let () =
  Tensor.unsafe_reinitialize ();
  let rows = 5 and terms = 3 in
  let node label output_dims =
    Tensor.term ~grad_spec:Prohibit_grad ~label:[ label ] ~batch_dims:[] ~input_dims:[] ~output_dims
      ()
  in
  let x = node "x" [ terms ] and w = node "w" [ rows; terms ] in
  let u = node "u" [ terms ] and r = node "r" [ rows ] and out = node "out" [ rows ] in
  let%cd producer =
    u =: x + x;
    r =:+ w * u ~logic:"ij; j => i"
  in
  let%cd consumer = out =: r in
  Shape.finish_inference ();
  let x, w, u, r, out = (x.value, w.value, u.value, r.value, out.value) in
  let producer =
    resolve (Ir.Assignments.with_requests [ (x, Materialize); (w, Materialize) ] producer)
  in
  let ctx =
    { (LL.empty_optimize_ctx ()) with placements = Ir.Assignments.resolved_placements producer }
  in
  let copy =
    raw (Ir.Assignments.resolve_comp ctx (Ir.Assignments.with_requests (B.stored out) consumer))
  in
  let raw = raw producer in
  let cost = flip_cost u in
  let capped o tn = Option.equal Tn.equal_provenance (B.rejection_code o tn) (Some Tn.Visit_cap) in
  let settings = { (B.virtualize_settings_snapshot ()) with max_visits = 1 } in
  let check_visits label analysis normal =
    let placed = LL.specialize_proc (LL.decide_materialized ctx [ r ]) analysis in
    p (label ^ ": R trips its own visit cap") (capped normal r);
    p (label ^ ": U hits the same visit cap as with forced R") (capped normal u && capped placed u);
    p
      (label ^ ": U flip counts every row as with forced R")
      (Option.equal Int.equal (cost placed) (Some rows)
      && Option.equal Int.equal (cost normal) (cost placed))
  in
  let discounted label o =
    p
      (label ^ ": U stays virtual at one visit")
      (B.known_virtual o u && Option.equal Int.equal (cost o) (Some 1))
  in
  B.with_virtualize_settings { settings with inline_complex_computations = true } (fun () ->
      discounted "same-position exemption" (LL.specialize_proc ctx (LL.analyze_proc [] raw));
      (* Zeroing covers R[0], but a read of R[0] while writing R[i] is not a same-position update.
         It must count even with the exemption enabled. *)
      let k = B.sym () and i = B.sym () and j = B.sym () in
      let v = B.get x [| B.iter k |] in
      let def = B.loop_n k terms (B.set_at u (B.iter k) (B.add_own v v)) in
      let cross =
        B.loop_n i rows
          (B.loop_n j terms
             (B.set_at r (B.iter i)
                (B.add_own
                   (B.get r [| B.fixed 0 |])
                   (B.add_own (B.get u [| B.iter j |]) (B.embed i)))))
      in
      let analysis = LL.analyze_proc [] (LL.unflat_lines [ def; LL.Zero_out r; cross ]) in
      check_visits "cross-cell self-read" analysis (LL.specialize_proc ctx analysis));
  B.with_virtualize_settings { settings with inline_complex_computations = false } (fun () ->
      let analysis = LL.analyze_proc [] raw in
      let normal = LL.specialize_proc ctx analysis in
      check_visits "split reduction" analysis normal;
      discounted "footprint preference"
        (LL.specialize_proc (LL.decide_search ctx [ (r, Tn.Search_request.Footprint) ]) analysis);
      discounted "inline preference"
        (LL.specialize_proc (LL.decide_search ctx [ (r, Tn.Search_request.Inline) ]) analysis);
      B.with_virtualize_settings
        { (B.virtualize_settings_snapshot ()) with max_visits = terms }
        (fun () -> discounted "exactly at the cap" (LL.specialize_proc ctx analysis));
      let xs = Array.init terms ~f:(fun j -> Float.of_int (j + 1)) in
      let ws = Array.init (rows * terms) ~f:(fun k -> Float.of_int (k + 1)) in
      let run name o =
        let linked, first = B.link_finalized ~placements:[ r ] ~name o in
        Exn.protect
          ~finally:(fun () -> Context.release (fst linked))
          ~f:(fun () ->
            let ctx = B.run_linked linked ~seed:[ (x, xs); (w, ws) ] in
            p
              (name ^ ": R survives the link on device")
              (match Tn.Placements.get first.optimize_ctx.placements r with
              | Some (On_device, _) -> true
              | _ -> false);
            let name = name ^ "_read" in
            let next = B.optimize_in ~requests:(B.stored out) first.optimize_ctx ~name copy in
            List.hd_exn (B.execute ~ctx ~name next ~seed:[] ~read:[ out ]))
      in
      (* Keep the cap's buffer across routines without declaring R observable or forcing a placement
         before the visit query. *)
      Utils.with_stated_config
        [ ("stack_threshold_in_bytes", "8") ]
        (fun () ->
          let actual = run "ps_self" normal in
          let reference =
            run "ps_self_forced" (LL.specialize_proc (LL.decide_materialized ctx [ u; r ]) analysis)
          in
          p_all2 "split reduction: later routine matches materialized" actual reference
            ~f:Float.equal;
          p_all2 "split reduction: later routine matches host" actual
            (Array.init rows ~f:(fun i ->
                 Array.foldi xs ~init:0. ~f:(fun j sum v ->
                     sum +. (2. *. v *. ws.((i * terms) + j)))))
            ~f:Float.equal))
