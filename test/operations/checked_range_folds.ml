(* gh-ocannl-2800: index, range and launch arithmetic share one overflow-checked kit
   ([Indexing.Checked]), and the range of an affine form ([Indexing.affine_range]) is checked by
   default, answering [Overflow] rather than a wrapped interval. A wrapped fold returns an inverted
   or wrongly ordered range that reads as proof, so each fixture below is one the unchecked fold
   answered with a range, paired with an in-range control the checked fold still bounds.

   The last section pins the scheduler's chain extents: a loop whose extent [to_ + 1] is not
   representable is no chain loop, where the unchecked [to_ + 1] made it one of extent [min_int]. *)

open Base
module LL = Ir.Low_level
module Idx = Ir.Indexing
module Sched = Ir.Schedule
module CI = Idx.Checked.Int
module C64 = Idx.Checked.Int64
open Ll_test
open Verdict.Claims

let eq_opt = Option.equal Int.equal
let eq_opt64 = Option.equal Int64.equal

let () =
  Stdio.printf "=== Checked.Int ===\n";
  let max = Int.max_value and min = Int.min_value in
  p "add: max + 1 overflows" (Option.is_none (CI.add max 1));
  p "add: max + 0 is max" (eq_opt (CI.add max 0) (Some max));
  p "add: min + -1 overflows" (Option.is_none (CI.add min (-1)));
  p "add: max + min is -1" (eq_opt (CI.add max min) (Some (-1)));
  p "sub: min - 1 overflows" (Option.is_none (CI.sub min 1));
  p "sub: 0 - min overflows" (Option.is_none (CI.sub 0 min));
  p "sub: -1 - min is max" (eq_opt (CI.sub (-1) min) (Some max));
  p "neg: -min overflows" (Option.is_none (CI.neg min));
  p "neg: -max is min + 1" (eq_opt (CI.neg max) (Some (min + 1)));
  p "mul: min * -1 overflows" (Option.is_none (CI.mul min (-1)));
  p "mul: -1 * min overflows" (Option.is_none (CI.mul (-1) min));
  p "mul: 2^31 * 2^31 overflows (max is 2^62 - 1)" (Option.is_none (CI.mul (1 lsl 31) (1 lsl 31)));
  p "mul: 2^31 * 2^30 is 2^61" (eq_opt (CI.mul (1 lsl 31) (1 lsl 30)) (Some (1 lsl 61)));
  p "mul: 0 * min is 0" (eq_opt (CI.mul 0 min) (Some 0));
  p "mul: -2^31 * 2^31 is -2^62 = min" (eq_opt (CI.mul (-(1 lsl 31)) (1 lsl 31)) (Some min));
  p "product: empty is 1" (eq_opt (CI.product []) (Some 1));
  p "product: [2^31; 2; 2^30] overflows" (Option.is_none (CI.product [ 1 lsl 31; 2; 1 lsl 30 ]));
  p "product: [2^31; 2^30] is 2^61" (eq_opt (CI.product [ 1 lsl 31; 1 lsl 30 ]) (Some (1 lsl 61)));
  p "sum: [max; 1; -1] overflows on its partial sum" (Option.is_none (CI.sum [ max; 1; -1 ]));
  (* A tightened bound is a magnitude policy over operands as well as results. *)
  let lo = -10 and hi = 10 in
  p "bounds [-10, 10]: 6 + 5 leaves them" (Option.is_none (CI.add ~lo ~hi 6 5));
  p "bounds [-10, 10]: 11 + -5 refuses its operand" (Option.is_none (CI.add ~lo ~hi 11 (-5)));
  p "bounds [-10, 10]: 0 * 11 refuses its operand" (Option.is_none (CI.mul ~lo ~hi 0 11));
  p "bounds [-10, 10]: -2 * 5 is -10" (eq_opt (CI.mul ~lo ~hi (-2) 5) (Some (-10)));
  p "bounds [-10, 10]: -(-10) is 10" (eq_opt (CI.neg ~lo ~hi (-10)) (Some 10));
  p "bounds [-10, 0]: -(-10) leaves them" (Option.is_none (CI.neg ~lo ~hi:0 (-10)));
  p "bounds [-10, 10]: in_range 11 refuses" (Option.is_none (CI.in_range ~lo ~hi 11))

let () =
  Stdio.printf "\n=== Checked.Int64 ===\n";
  let max = Int64.max_value and min = Int64.min_value in
  p "add: max + 1 overflows" (Option.is_none (C64.add max 1L));
  p "sub: -1 - min is max" (eq_opt64 (C64.sub (-1L) min) (Some max));
  p "mul: min * -1 overflows" (Option.is_none (C64.mul min (-1L)));
  p "mul: 2^32 * 2^31 is 2^63 - overflows" (Option.is_none (C64.mul 0x1_0000_0000L 0x8000_0000L));
  p "mul: 2^32 * 2^30 is 2^62"
    (eq_opt64 (C64.mul 0x1_0000_0000L 0x4000_0000L) (Some 0x4000_0000_0000_0000L));
  let lo = Int64.of_int32 Int32.min_value and hi = Int64.of_int32 Int32.max_value in
  p "int32 bounds: 2^16 * 2^15 = 2^31 leaves them" (Option.is_none (C64.mul ~lo ~hi 65536L 32768L));
  p "int32 bounds: -2^16 * 2^15 = -2^31 is their minimum"
    (eq_opt64 (C64.mul ~lo ~hi (-65536L) 32768L) (Some lo))

let show_range = function
  | Idx.Bounded (lo, hi) -> Printf.sprintf "Bounded (%d, %d)" lo hi
  | Idx.Unbounded -> "Unbounded"
  | Idx.Overflow -> "Overflow"

let range_is name ?lo ?hi ~ranges form expected =
  let got =
    Idx.affine_range ?lo ?hi ~range:(fun s -> List.Assoc.find ranges s ~equal:String.equal) form
  in
  Stdio.printf "%-60s %s\n" name (show_range got);
  p (name ^ ": " ^ show_range expected) (Poly.equal got expected)

let () =
  Stdio.printf "\n=== affine_range ===\n";
  let max = Int.max_value in
  (* The unchecked fold answered [(1, min_int)]: inverted, and both of a containment check's
     comparisons pass on it. *)
  range_is "s + 1, s in [0, max]" ~ranges:[ ("s", (0, max)) ] ([ (1, "s") ], 1) Idx.Overflow;
  (* The unchecked fold answered the ORDERED [(-2, 0)]: a check of [lo <= hi] alone misses it. *)
  range_is "max * s, s in [0, 2]" ~ranges:[ ("s", (0, 2)) ] ([ (max, "s") ], 0) Idx.Overflow;
  range_is "control: 2s - 3t + 5, s in [0, 4], t in [1, 2]"
    ~ranges:[ ("s", (0, 4)); ("t", (1, 2)) ]
    ([ (2, "s"); (-3, "t") ], 5)
    (Idx.Bounded (-1, 10));
  range_is "control: max * s, s in [0, 1]"
    ~ranges:[ ("s", (0, 1)) ]
    ([ (max, "s") ], 0)
    (Idx.Bounded (0, max));
  range_is "unknown u: u + 1" ~ranges:[] ([ (1, "u") ], 1) Idx.Unbounded;
  (* Overflow outranks an unknown range wherever the unknown term sits: [Unbounded] leaves an access
     unguarded where [Overflow] keeps both guards. *)
  range_is "u + max * s, u unknown first"
    ~ranges:[ ("s", (0, 2)) ]
    ([ (1, "u"); (max, "s") ], 0)
    Idx.Overflow;
  range_is "max * s + u, u unknown last"
    ~ranges:[ ("s", (0, 2)) ]
    ([ (max, "s"); (1, "u") ], 0)
    Idx.Overflow;
  (* A partial SUM overflowing past an unknown term: the offset [max] plus [s = 1]. *)
  range_is "max + u + s, s in [1, 1], u unknown first"
    ~ranges:[ ("s", (1, 1)) ]
    ([ (1, "u"); (1, "s") ], max)
    Idx.Overflow;
  range_is "max + s + u, s in [1, 1], u unknown last"
    ~ranges:[ ("s", (1, 1)) ]
    ([ (1, "s"); (1, "u") ], max)
    Idx.Overflow;
  range_is "offset only: max" ~ranges:[] ([], max) (Idx.Bounded (max, max));
  range_is "bounds [-10, 10]: 3s, s in [0, 3]" ~lo:(-10) ~hi:10
    ~ranges:[ ("s", (0, 3)) ]
    ([ (3, "s") ], 0)
    (Idx.Bounded (0, 9));
  range_is "bounds [-10, 10]: 3s, s in [0, 4]" ~lo:(-10) ~hi:10
    ~ranges:[ ("s", (0, 4)) ]
    ([ (3, "s") ], 0)
    Idx.Overflow;
  range_is "bounds [-10, 10]: offset 11" ~lo:(-10) ~hi:10 ~ranges:[] ([], 11) Idx.Overflow

(* One nest [for i <= upto: a[i] := 1 + i], optimized at a small bound and then given [upto]: the
   optimizer never sees the extreme bound, the chain analysis does. *)
let node = node_factory ~first_id:280_000_000 ~dims:[| 4 |] ()

let chain_extents ~name ~upto =
  let a = node "a" and i = sym () in
  let o = optimize ~materialized:[ a ] ~name (loop_n i 4 (set a [| iter i |] (tick i))) in
  let rec widen (c : LL.t) : LL.t =
    match c with
    | For_loop r when Idx.equal_symbol r.index i -> For_loop { r with to_ = upto }
    | For_loop r -> For_loop { r with body = widen r.body }
    | Seq (x, y) -> Seq (widen x, widen y)
    | c -> c
  in
  let o = { o with LL.llc = widen o.LL.llc } in
  p
    (name ^ ": the queried routine binds i at the widened bound")
    (count_stmt
       ~f:(function
         | LL.For_loop { index; to_; _ } -> Idx.equal_symbol index i && to_ = upto | _ -> false)
       o.LL.llc
    = 1);
  Option.map (Sched.aligned_chains o) ~f:(List.map ~f:(fun (_, chain) -> List.map chain ~f:snd))

let () =
  Stdio.printf "\n=== chain extents ===\n";
  let show = function
    | None -> "declined"
    | Some chains ->
        String.concat ~sep:"; "
          (List.map chains ~f:(fun c ->
               "[" ^ String.concat ~sep:"," (List.map c ~f:Int.to_string) ^ "]"))
  in
  let at_max = chain_extents ~name:"crf_at_max" ~upto:Int.max_value in
  let below_max = chain_extents ~name:"crf_below_max" ~upto:(Int.max_value - 1) in
  Stdio.printf "%-60s %s\n" "to_ = max_int" (show at_max);
  Stdio.printf "%-60s %s\n" "to_ = max_int - 1" (show below_max);
  (* Without a chain loop the nest carries no geometry, and the analysis declines the kernel. *)
  p "to_ = max_int: no chain reports the loop (its extent is not representable)"
    (match at_max with None | Some [ [] ] -> true | Some _ -> false);
  p "control: to_ = max_int - 1: the loop chains at extent max_int"
    (Option.equal (List.equal (List.equal Int.equal)) below_max (Some [ [ Int.max_value ] ]))

(* The executed legs below run on the selected backend with 64-bit indices (the stanza's command
   line): their index values reach [2^62], which int32 indices cannot hold. Every value a leg reads
   back is a small integer, exact in single precision. *)
let read1 ~name o ~seed tn = List.hd_exn (execute ~name o ~seed ~read:[ tn ])
let nodes = node_factory ~first_id:280_100_000 ~dims:[| 1 |] ()

(* Guard narrowing reads a comparison side's integer range to decide whether its conversion to the
   comparison's precision is faithful. [c*s + t <= c*s] at single precision, [c = 2^61 - 1], [s] in
   [0, 4], [t] in [0, 1]: the side [c*s] reaches [4c], past [max_int], and the unchecked fold
   wrapped it to [-4], read both sides as faithful, and narrowed [t] to [0] — which folded the inner
   guard [t < 1] away, though at [s = 1, t = 1] both sides round to one float and the body runs.
   Executed: the output is prefilled with [-1], and the reference evaluates both guards in int64 and
   single precision. *)
let () =
  Stdio.printf "\n=== guard narrowing ===\n";
  let out = nodes ~dims:[| 5; 2 |] "crf_narrow_out" and s = sym () and t = sym () in
  let c = (1 lsl 61) - 1 in
  let side terms = embed_idx (aff terms 0) in
  let outer = cmp_at Ir.Ops.single Ir.Ops.Cmple (side [ (c, s); (1, t) ]) (side [ (c, s) ]) in
  let inner = lt (embed t) (ic 1) in
  let o =
    optimize ~requests:(stored out) ~name:"crf_narrow"
      (loop_n s 5
         (loop_n t 2
            (if_at Ir.Ops.single outer (if_idx inner (set out [| iter s; iter t |] (tick s))))))
  in
  Stdio.printf "%-60s %d\n" "If statements after optimization" (count_if o);
  p "guard narrowing keeps the inner guard [t < 1] under [c*s + t <= c*s]" (count_if o = 2);
  let to_single x = Int32.float_of_bits (Int32.bits_of_float x) in
  let single_of i = to_single (Int64.to_float i) in
  let reference =
    Array.init 10 ~f:(fun k ->
        let s = k / 2 and t = k % 2 in
        let cs = Int64.(of_int c * of_int s) in
        let outer = Float.(single_of Int64.(cs + of_int t) <= single_of cs) in
        if outer && t < 1 then Float.of_int (1 + s) else -1.)
  in
  let got = read1 ~name:"crf_narrow" o ~seed:[ (out, Array.create ~len:10 (-1.)) ] out in
  p "guard narrowing: the executed output equals the int64/single reference"
    (Array.equal Float.equal got reference);
  p_alli "control: the reference writes the t = 0 cells and leaves every t = 1 cell"
    (Array.to_list reference) ~f:(fun k v ->
      Float.equal v (if k % 2 = 0 then Float.of_int (1 + (k / 2)) else -1.))

(* The inliner's range guard on a unit-solved producer symbol compares against the producer loop's
   end [lo + width], shifted by the read index. A node written at [M - s] for [s] in [M-1, M] ([M =
   max_int]) and read at cell 0 solves [s = M]: its end [M + 1] is not an integer, so the node is
   not inlined rather than guarded by a wrapped bound that rejects the write. Read at cell 1 with
   [s] in [M-2, M-1] (a three-cell node: the first iteration writes cell 2), the end [M] fits but
   the read index shifts it past [max_int]. The producer writes [1 + (M - s)], the difference taken
   in index arithmetic, so cell [k] holds [1 + k]; the ordinary path's readback must equal both the
   materialized run's and that closed form. *)
let guard_overflow ~name ~cells ~from_ ~read_at =
  let m = Int.max_value in
  let program ~suffix =
    let a = nodes ~dims:[| cells |] (name ^ suffix ^ "_a")
    and out = nodes (name ^ suffix ^ "_out") in
    let s = sym () and k = sym () in
    let producer =
      seq (zero a)
        (loop ~from_ ~upto:(from_ + 1) s
           (set a [| aff [ (-1, s) ] m |] (add (c 1.) (embed_idx (aff [ (-1, s) ] m)))))
    in
    let consumer = loop_n k 1 (set out [| iter k |] (get a [| fixed read_at |])) in
    (a, out, seq producer consumer)
  in
  let a, out, llc = program ~suffix:"" in
  let o = optimize ~requests:(stored out) ~name llc in
  let code = Option.map (rejection_code o a) ~f:Ir.Tnode.provenance_to_string in
  Stdio.printf "%-60s %s\n" name (Option.value code ~default:"(no decision recorded)");
  p
    (name ^ ": the node is not inlined under a wrapped guard bound")
    (Option.exists code ~f:(String.is_substring ~substring:"166:guard-bound-overflow"));
  let ordinary = read1 ~name o ~seed:[ (out, [| 0. |]) ] out in
  let am, outm, llcm = program ~suffix:"_mat" in
  let materialized =
    read1 ~name:(name ^ "_mat")
      (optimize ~requests:(stored outm) ~materialized:[ am ] ~name:(name ^ "_mat") llcm)
      ~seed:[ (outm, [| 0. |]) ]
      outm
  in
  let expected = [| Float.of_int (1 + read_at) |] in
  p
    (name ^ ": the materialized run reads the closed form")
    (Array.equal Float.equal materialized expected);
  p
    (name ^ ": the ordinary run reads what the materialized run reads")
    (Array.equal Float.equal ordinary materialized)

let () =
  Stdio.printf "\n=== inliner guard bounds ===\n";
  guard_overflow ~name:"crf_guard_end" ~cells:2 ~from_:(Int.max_value - 1) ~read_at:0;
  guard_overflow ~name:"crf_guard_shift" ~cells:3 ~from_:(Int.max_value - 2) ~read_at:1

(* A scatter whose two colliding contributions both land in a one-cell destination: [x], [y] over [0
   .. n-1], [dst[Σ c*sym + offset] += src[x; y]] with [src[x; y] = 1 + 10x + y]. The clamp guards
   drop every write outside the cell; the two that land must ADD. A map wrongly proved injective
   lowers to a plain store, which keeps one of them. *)
let scatter_sum ~name ~n1 ~n2 ~c1 ~c2 ~offset ~expected =
  let x = sym () and y = sym () in
  let dst = nodes (name ^ "_dst") and src = nodes ~dims:[| n1; n2 |] (name ^ "_src") in
  let proj : Idx.projections =
    {
      components = [| [ (n1, x) ]; [ (n2, y) ] |];
      lhs_dims = [| 1 |];
      rhs_dims = [| [| n1; n2 |] |];
      project_lhs = [| aff [ (c1, x); (c2, y) ] offset |];
      project_rhs = [| [| iter x; iter y |] |];
      extent_syms = [];
      debug_info = { spec = ""; derived_for = Sexp.Atom ""; trace = [] };
    }
  in
  let asgn =
    Assignments.Leaf
      (Assignments.Accum_op
         {
           initialize_neutral = true;
           accum = Ir.Ops.Add;
           lhs = dst;
           rhs = Assignments.Unop { op = Ir.Ops.Identity; rhs = Assignments.Node src };
           projections = lazy proj;
           projections_debug = name;
         })
  in
  let o =
    optimize ~requests:(stored dst) ~materialized:[ src ] ~name (Assignments.to_low_level asgn)
  in
  let values = Array.init (n1 * n2) ~f:(fun k -> Float.of_int (1 + (10 * (k / n2)) + (k % n2))) in
  let got = read1 ~name o ~seed:[ (src, values); (dst, [| 0. |]) ] dst in
  Stdio.printf "%-60s %s\n" name (Float.to_string got.(0));
  p (name ^ ": the destination holds the sum of both contributions") (Float.equal got.(0) expected)

let () =
  Stdio.printf "\n=== colliding scatter contributions ===\n";
  (* [c*x + 2c*y - 2c], [c = 2^60]: [(2, 0)] and [(0, 1)] land at 0; the mixed-radix span [4c]
     leaves the integer. *)
  let c = 1 lsl 60 in
  scatter_sum ~name:"crf_span" ~n1:5 ~n2:2 ~c1:c ~c2:(2 * c) ~offset:(-2 * c) ~expected:(21. +. 2.);
  (* [M*x + M*y - M], [M = max_int]: [(1, 0)] and [(0, 1)] land at 0; the second digit's threshold
     [1 + M] leaves the integer. *)
  let m = Int.max_value in
  scatter_sum ~name:"crf_threshold" ~n1:2 ~n2:2 ~c1:m ~c2:m ~offset:(-m) ~expected:(11. +. 2.)

(* gh-ocannl-2867: index-form construction arithmetic declines where the caller has a decline path
   and refuses loudly in [Indexing.affine] / [Indexing.coalesce_affine_terms] /
   [Affine.axis_extents]. All fixtures below sit after the executed legs above and avoid writing
   build-directory artifacts so existing symbol numbering and the cc codegen corpus stay
   untouched. *)
let optimize_quiet ?(materialized = []) ?(static_indices = []) ~name llc =
  let ctx = LL.empty_optimize_ctx () in
  let ctx =
    LL.decide_materialized ~provenance:(Ir.Tnode.Site "589:test-ll-materialize") ctx materialized
  in
  LL.optimize ctx ~unoptim_ll_source:None ~ll_source:None ~name static_indices llc

let interpret_read ?(launch = []) ~seed tn (o : LL.optimized) =
  let mem = Ll_test.interp_memory seed in
  Ll_test.interpret ~launch mem o.LL.llc;
  Hashtbl.find_exn mem tn

let raises_invalid_arg_naming ~substr f =
  match f () with
  | _ -> false
  | exception Invalid_argument msg -> String.is_substring msg ~substring:substr

let () =
  Stdio.printf "\n=== coalesce_affine_terms and affine ===\n";
  let m = Int.max_value and min_i = Int.min_value in
  let s = sym () and s1 = sym () and s2 = sym () and u = sym () in
  let s_ident = Idx.symbol_ident s and u_ident = Idx.symbol_ident u in
  let eq_term (c1, s1) (c2, s2) = Int.equal c1 c2 && Idx.equal_symbol s1 s2 in
  let eq_terms = Option.equal (List.equal eq_term) in
  p "coalesce_opt: max + 1 declines"
    (Option.is_none (Idx.coalesce_affine_terms_opt [ (m, s); (1, s) ]));
  (* At base, [max + max + 2] wrapped to 0 and normalized to [Fixed_idx 0]. *)
  p "coalesce_opt: max + max + 2 declines rather than wrapping to zero"
    (Option.is_none (Idx.coalesce_affine_terms_opt [ (m, s); (m, s); (2, s) ]));
  p "coalesce_opt: partial sum max + 1 - 1 declines"
    (Option.is_none (Idx.coalesce_affine_terms_opt [ (m, s); (1, s); (-1, s) ]));
  p "coalesce_opt: min + (-1) declines"
    (Option.is_none (Idx.coalesce_affine_terms_opt [ (min_i, s); (-1, s) ]));
  p "affine_opt: max + 1 declines"
    (Option.is_none (Idx.affine_opt ~symbols:[ (m, s); (1, s) ] ~offset:0));
  p "affine: max + max + 2 refuses naming symbol"
    (raises_invalid_arg_naming ~substr:s_ident (fun () ->
         Idx.affine ~symbols:[ (m, s); (m, s); (2, s) ] ~offset:0));
  p "affine: max + 1 refuses naming symbol"
    (raises_invalid_arg_naming ~substr:s_ident (fun () ->
         Idx.affine ~symbols:[ (m, s); (1, s) ] ~offset:0));
  p "coalesce: max + 1 refuses naming symbol"
    (raises_invalid_arg_naming ~substr:s_ident (fun () ->
         Idx.coalesce_affine_terms [ (m, s); (1, s) ]));
  let bad_sexp =
    let s_sexp = Idx.sexp_of_symbol s in
    Sexp.List
      [
        Sexp.Atom "Affine";
        Sexp.List
          [
            Sexp.Atom "symbols";
            Sexp.List
              [
                Sexp.List [ Sexp.Atom (Int.to_string m); s_sexp ];
                Sexp.List [ Sexp.Atom "1"; s_sexp ];
              ];
          ];
        Sexp.List [ Sexp.Atom "offset"; Sexp.Atom "0" ];
      ]
  in
  p "axis_index_of_sexp: overflowing Affine refuses naming symbol"
    (raises_invalid_arg_naming ~substr:s_ident (fun () -> Idx.axis_index_of_sexp bad_sexp));
  let pair_idx = Idx.affine ~symbols:[ (m, s1); (1, s2) ] ~offset:0 in
  p "rename_symbols: colliding max + 1 refuses naming target symbol"
    (raises_invalid_arg_naming ~substr:u_ident (fun () ->
         Idx.rename_symbols ~f:(fun _ -> u) pair_idx));
  p "control: coalesce_opt (max - 1) + 1 = max"
    (eq_terms (Idx.coalesce_affine_terms_opt [ (m - 1, s); (1, s) ]) (Some [ (m, s) ]));
  p "control: affine (max - 1) + 1 normalizes with coeff max"
    (Idx.equal_axis_index
       (Idx.affine ~symbols:[ (m - 1, s); (1, s) ] ~offset:0)
       (Idx.affine ~symbols:[ (m, s) ] ~offset:0));
  p "control: affine max + (-max) + 3 = Fixed_idx 3"
    (Idx.equal_axis_index (Idx.affine ~symbols:[ (m, s); (-m, s) ] ~offset:3) (Idx.Fixed_idx 3));
  p "control: affine max + (1 - max) = Iterator s"
    (Idx.equal_axis_index (Idx.affine ~symbols:[ (m, s); (1 - m, s) ] ~offset:0) (Idx.Iterator s));
  p "control: affine_opt (max - 1) + 1 succeeds"
    (Option.equal Idx.equal_axis_index
       (Idx.affine_opt ~symbols:[ (m - 1, s); (1, s) ] ~offset:0)
       (Some (Idx.affine ~symbols:[ (m, s) ] ~offset:0)))

let () =
  Stdio.printf "\n=== subst_affine and inliner substitution ===\n";
  let m = Int.max_value and min_i = Int.min_value in
  let s = sym () and s1 = sym () and s2 = sym () and t = sym () and u = sym () in
  let eq_idx = Option.equal Idx.equal_axis_index in
  let sub1 target img x = Option.some_if (Idx.equal_symbol x target) img in
  p "subst_affine: c * c' overflow (max * 2t) declines"
    (Option.is_none (Idx.subst_affine (sub1 s (aff [ (2, t) ] 0)) (aff [ (m, s) ] 0)));
  p "control: subst_affine (max/2) * 2t = (max - 1) * t"
    (eq_idx
       (Idx.subst_affine (sub1 s (aff [ (2, t) ] 0)) (aff [ (m / 2, s) ] 0))
       (Some (aff [ (m - 1, t) ] 0)));
  p "subst_affine: c * o overflow (max * 2) declines"
    (Option.is_none (Idx.subst_affine (sub1 s (fixed 2)) (aff [ (m, s) ] 0)));
  p "control: subst_affine (max/2) * 2 = Fixed_idx (max - 1)"
    (eq_idx (Idx.subst_affine (sub1 s (fixed 2)) (aff [ (m / 2, s) ] 0)) (Some (fixed (m - 1))));
  p "subst_affine: offset sum overflow (s + max at s = 1) declines"
    (Option.is_none (Idx.subst_affine (sub1 s (fixed 1)) (aff [ (1, s) ] m)));
  p "control: subst_affine s + (max - 1) at s = 1 = Fixed_idx max"
    (eq_idx (Idx.subst_affine (sub1 s (fixed 1)) (aff [ (1, s) ] (m - 1))) (Some (fixed m)));
  let sub_both x = if Idx.equal_symbol x s1 || Idx.equal_symbol x s2 then Some (iter u) else None in
  p "subst_affine: coalescing overflow (max*s1 + s2 with s1,s2 -> u) declines"
    (Option.is_none (Idx.subst_affine sub_both (aff [ (m, s1); (1, s2) ] 0)));
  p "control: subst_affine (max - 1)*s1 + s2 with s1,s2 -> u = max*u"
    (eq_idx (Idx.subst_affine sub_both (aff [ (m - 1, s1); (1, s2) ] 0)) (Some (aff [ (m, u) ] 0)));
  p "subst_affine: (-1) * min_int overflow declines"
    (Option.is_none (Idx.subst_affine (sub1 s (aff [ (-1, t) ] 0)) (aff [ (min_i, s) ] 0)));
  let untouched = aff [ (m, s) ] 1 in
  p "control: untouched index stays physically shared"
    (match Idx.subst_affine (sub1 t (fixed 0)) untouched with
    | Some res -> phys_equal res untouched
    | None -> false);
  p "subst_symbol: overflowing substitution raises Invalid_argument"
    (raises_invalid_arg_naming ~substr:"overflow" (fun () ->
         Idx.subst_symbol s ~by:(aff [ (2, t) ] 0) (aff [ (m, s) ] 0)));
  p "control: subst_symbol in-range succeeds"
    (Idx.equal_axis_index
       (Idx.subst_symbol s ~by:(aff [ (2, t) ] 0) (aff [ (m / 2, s) ] 0))
       (aff [ (m - 1, t) ] 0));
  (* Program-level inliner substitution: producer computes [1 + (c*s - c)] for [s] in [0, 1] (so
     [a[1] = 1]); consumer reads [a[2*t - 3]] at [t = 2] (reading [a[1]]). At [c = 2^61],
     substituting [s := 2*t - 3] overflows [c * 2]; the inliner declines cleanly rather than
     splicing the wrapped index [-2^62 * t]. *)
  let subst_program ~name ~coeff =
    let a = nodes ~dims:[| 2 |] (name ^ "_a") and out = nodes (name ^ "_out") in
    let ps = sym () and ct = sym () in
    let prod =
      loop_n ps 2 (set a [| iter ps |] (add (c 1.) (embed_idx (aff [ (coeff, ps) ] (-coeff)))))
    in
    let cons =
      loop ~from_:2 ~upto:2 ct (set out [| fixed 0 |] (get a [| aff [ (2, ct) ] (-3) |]))
    in
    (a, out, seq prod cons)
  in
  let a_ovf, out_ovf, llc_ovf = subst_program ~name:"crf_subst_ovf" ~coeff:(1 lsl 61) in
  let o_ovf = optimize_quiet ~materialized:[ out_ovf ] ~name:"crf_subst_ovf" llc_ovf in
  let code_ovf = Option.map (rejection_code o_ovf a_ovf) ~f:Ir.Tnode.provenance_to_string in
  p "inliner subst_step: overflowing substitution declines with 13:call-site-index-mismatch"
    (Option.exists code_ovf ~f:(String.is_substring ~substring:"13:call-site-index-mismatch"));
  let got_ovf = interpret_read ~seed:[ (out_ovf, [| -1. |]) ] out_ovf o_ovf in
  p "inliner subst_step: declined program evaluates to exact 1."
    (Array.equal Float.equal got_ovf [| 1. |]);
  let a_ok, out_ok, llc_ok = subst_program ~name:"crf_subst_ok" ~coeff:100 in
  let o_ok = optimize_quiet ~materialized:[ out_ok ] ~name:"crf_subst_ok" llc_ok in
  p "control: inliner subst_step in-range inlines cleanly" (known_virtual o_ok a_ok);
  let got_ok = interpret_read ~seed:[ (out_ok, [| -1. |]) ] out_ok o_ok in
  p "control: inliner subst_step in-range evaluates to exact 1."
    (Array.equal Float.equal got_ok [| 1. |]);
  (* Synthetic-read instantiation of a unit-solved template whose body embeds [c * s] at [s = 2]:
     unit-solving binds [s := reader + 2], overflowing [c * 2] when [c = max_int]. *)
  let synth_subst ~name ~coeff =
    let a = nodes ~dims:[| 1 |] name in
    let ps = sym () in
    let def =
      loop ~from_:2 ~upto:2 ps
        (set a [| aff [ (1, ps) ] (-2) |] (add (c 1.) (embed_idx (aff [ (coeff, ps) ] 0))))
    in
    LL.instantiate_at_synthetic_read ~placements:Ir.Tnode.Placements.empty ~static_indices:[] a
      [ (Some (Idx.Index_vec.singleton (aff [ (1, ps) ] (-2))), def) ]
  in
  p "instantiate_at_synthetic_read: body subst overflow refuses with 13:call-site-index-mismatch"
    (match synth_subst ~name:"crf_synth_subst_ovf" ~coeff:m with
    | Error tag -> String.equal tag "13:call-site-index-mismatch"
    | Ok _ -> false);
  p "control: instantiate_at_synthetic_read body subst in-range succeeds"
    (Result.is_ok (synth_subst ~name:"crf_synth_subst_ok" ~coeff:(m / 2)))

let () =
  Stdio.printf "\n=== Affine.merge, view and axis_extents ===\n";
  let module Af = Ir.Affine in
  let m = Int.max_value in
  let s = sym () and t = sym () and f = sym () and i = sym () and j = sym () in
  let dims22 = Idx.Dims.of_array [| 2; 2 |] in
  let flat = Idx.Index_vec.of_list [ Idx.Sub_axis; iter t ] in
  let iv = Idx.Index_vec.of_array in
  let af_view ?range ?vec ~dims a =
    Af.view ?range ?vec ~dims:(Ir.Indexing.Dims.of_array dims) (iv a)
  in
  p "merge: co * k.size overflow declines common_layout"
    (Option.is_none (Af.common_layout ~dims:dims22 (iv [| aff [ (m, s) ] 0; fixed 0 |]) flat));
  p "merge: offset * k.size overflow declines common_layout"
    (Option.is_none (Af.common_layout ~dims:dims22 (iv [| fixed m; fixed 0 |]) flat));
  p "merge: (offset * k.size) + k.offset overflow declines common_layout"
    (Option.is_none (Af.common_layout ~dims:dims22 (iv [| fixed (m / 2); fixed 2 |]) flat));
  p "control: merge (max/2) * 2 + 1 = max succeeds"
    (match Af.common_layout ~dims:dims22 (iv [| fixed (m / 2); fixed 1 |]) flat with
    | Some (l, r) -> (
        match (Idx.Index_vec.to_list l, Idx.Index_vec.to_list r) with
        | [ Idx.Sub_axis; got ], [ Idx.Sub_axis; _ ] -> Idx.equal_axis_index got (fixed m)
        | _ -> false)
    | _ -> false);
  p "merge: coalescing overflow ((max/2)*2 + 2) declines common_layout"
    (Option.is_none
       (Af.common_layout ~dims:dims22 (iv [| aff [ (m / 2, s) ] 0; aff [ (2, s) ] 0 |]) flat));
  p "control: merge coalescing ((max/2)*2 + 1 = max) succeeds"
    (match Af.common_layout ~dims:dims22 (iv [| aff [ (m / 2, s) ] 0; iter s |]) flat with
    | Some (l, r) -> (
        match (Idx.Index_vec.to_list l, Idx.Index_vec.to_list r) with
        | [ Idx.Sub_axis; got ], [ Idx.Sub_axis; _ ] -> Idx.equal_axis_index got (aff [ (m, s) ] 0)
        | _ -> false)
    | _ -> false);
  (* Program-level reach of [Affine.common_layout] in the inliner: flat producer over [[2; 4]] read
     per-axis at [(2^60 * s - 2^61, 0)] for [s = 2] (row 0, col 0 -> cell 0, value 1). At base,
     [merge] wrapped [2^60 * 4] to [-2^62] and inlined the wrapped index. *)
  let layout_program ~name ~row_idx =
    let a = nodes ~dims:[| 2; 4 |] (name ^ "_a") and out = nodes (name ^ "_out") in
    let pf = sym () and cs = sym () in
    let prod = loop_n pf 8 (set a [| Idx.Sub_axis; iter pf |] (add (c 1.) (embed pf))) in
    let cons = loop ~from_:2 ~upto:2 cs (set out [| fixed 0 |] (get a [| row_idx cs; fixed 0 |])) in
    (a, out, seq prod cons)
  in
  let a_lo, out_lo, llc_lo =
    layout_program ~name:"crf_layout_ovf" ~row_idx:(fun cs -> aff [ (1 lsl 60, cs) ] (-(1 lsl 61)))
  in
  let o_lo = optimize_quiet ~materialized:[ out_lo ] ~name:"crf_layout_ovf" llc_lo in
  let code_lo = Option.map (rejection_code o_lo a_lo) ~f:Ir.Tnode.provenance_to_string in
  p "inliner common_layout: merge overflow declines with 13:call-site-index-mismatch"
    (Option.exists code_lo ~f:(String.is_substring ~substring:"13:call-site-index-mismatch"));
  let got_lo = interpret_read ~seed:[ (out_lo, [| -1. |]) ] out_lo o_lo in
  p "inliner common_layout: declined program evaluates to exact 1."
    (Array.equal Float.equal got_lo [| 1. |]);
  let a_lok, out_lok, llc_lok =
    layout_program ~name:"crf_layout_ok" ~row_idx:(fun cs -> aff [ (1, cs) ] (-2))
  in
  let o_lok = optimize_quiet ~materialized:[ out_lok ] ~name:"crf_layout_ok" llc_lok in
  p "control: inliner common_layout in-range inlines cleanly" (known_virtual o_lok a_lok);
  let got_lok = interpret_read ~seed:[ (out_lok, [| -1. |]) ] out_lok o_lok in
  p "control: inliner common_layout in-range evaluates to exact 1."
    (Array.equal Float.equal got_lok [| 1. |]);
  (* Size product overflow: [M * M = (2^62 - 1)^2 = 1 (mod 2^63)] wrapped to size 1 at base, letting
     [covers_box] claim [Fixed_idx 0] covers the entire [M x M] box; [(2^32) * (2^31)] wrapped to 0,
     letting [union_covers_box] see an empty target and return true. *)
  p "view size overflow: [|M; M|] flattened Fixed_idx 0 does not cover box"
    (not
       (Af.covers_box ~range:(fun _ -> None) (af_view ~dims:[| m; m |] [| Idx.Sub_axis; fixed 0 |])));
  p "control: [|1; 1|] flattened Fixed_idx 0 covers box"
    (Af.covers_box ~range:(fun _ -> None) (af_view ~dims:[| 1; 1 |] [| Idx.Sub_axis; fixed 0 |]));
  (* Size product overflow in [merge] alone (both views' own flattened extents fit: [2^42] and
     [2^21], so [view] succeeds with boundaries [{2, 3}] and [{1, 3}], leaving [{3}] as the only
     common boundary; [merge] multiplies [2^42 * 2^21 = 2^63], which wrapped to 0 and made
     [union_covers_box] accept an empty target). *)
  let d21 = 1 lsl 21 in
  let dims_merge_wrap0 = [| d21; d21; d21 |] in
  let no_range _ = None in
  p "merge size overflow: [|2^21; 2^21; 2^21|] common_frame union_covers_box declines"
    (not
       (Af.union_covers_box
          [
            (no_range, af_view ~dims:dims_merge_wrap0 [| Idx.Sub_axis; fixed 0; fixed 0 |]);
            (no_range, af_view ~dims:dims_merge_wrap0 [| fixed 0; Idx.Sub_axis; fixed 0 |]);
          ]));
  let k3 = sym () in
  let rg_ijk x =
    if Idx.equal_symbol x i then Some (0, 3)
    else if Idx.equal_symbol x j then Some (0, 1)
    else if Idx.equal_symbol x k3 then Some (0, 7)
    else None
  in
  p "control: [|2; 2; 2|] 3-axis regrouped union_covers_box succeeds"
    (Af.union_covers_box
       [
         (rg_ijk, af_view ~dims:[| 2; 2; 2 |] [| Idx.Sub_axis; iter i; iter j |]);
         (rg_ijk, af_view ~dims:[| 2; 2; 2 |] [| fixed 0; Idx.Sub_axis; fixed 0 |]);
       ]);
  let dims_wrap0 = [| 1 lsl 32; 1 lsl 31 |] in
  let rg_ij x =
    if Idx.equal_symbol x i then Some (0, 1) else if Idx.equal_symbol x j then Some (0, 3) else None
  in
  p "view size overflow: [|2^32; 2^31|] union_covers_box declines"
    (not
       (Af.union_covers_box
          [
            (rg_ij, af_view ~dims:dims_wrap0 [| iter i; iter j |]);
            (rg_ij, af_view ~dims:dims_wrap0 [| Idx.Sub_axis; iter f |]);
          ]));
  p "control: [|2; 4|] union_covers_box succeeds"
    (Af.union_covers_box [ (rg_ij, af_view ~dims:[| 2; 4 |] [| iter i; iter j |]) ]);
  p "axis_extents: flattened [|M; M|] extent overflow refuses loudly"
    (raises_invalid_arg_naming ~substr:"overflow" (fun () ->
         Af.axis_extents
           ~dims:(Ir.Indexing.Dims.of_array [| m; m |])
           (iv [| Idx.Sub_axis; iter f |])));
  p "control: axis_extents [|M; 1|] retains exact size M"
    (Array.equal Int.equal
       (Af.axis_extents
          ~dims:(Ir.Indexing.Dims.of_array [| m; 1 |])
          (iv [| Idx.Sub_axis; iter f |]))
       [| m; m |]);
  (* [apply_vec] with [Blocks 4] on size [M]: [(M + 3) / 4] wrapped negative at base. *)
  let rg_s0 x = Option.some_if (Idx.equal_symbol x s) (0, 0) in
  p "apply_vec Blocks: size M does not wrap ceil_div"
    (Af.within_box ~range:rg_s0
       (af_view ~range:rg_s0 ~vec:(Af.Blocks 4) ~dims:[| m |] [| aff [ (4, s) ] 0 |]))

let () =
  Stdio.printf "\n=== Affine.equation_of and terms_of ===\n";
  let module Af = Ir.Affine in
  let af_view ~dims a = Af.view ~dims:(Ir.Indexing.Dims.of_array dims) (Idx.Index_vec.of_array a) in
  let is_cross = function Af.Cross_thread _ -> true | _ -> false in
  let is_disjoint = function Af.Disjoint -> true | _ -> false in
  let is_same = function Af.Same_thread -> true | _ -> false in
  let s = sym () and x = sym () and y = sym () and u = sym () and v = sym () and w = sym () in
  let a = (1 lsl 61) + 1 in
  (* [a] is divisible by 3; [a + a] overflows to [-2^62 + 2] (not divisible by 3). *)
  let dims = [| 4 |] in
  let rg_01 sym_list q =
    if List.mem sym_list q ~equal:Idx.equal_symbol then Some (0, 1) else None
  in
  let dup_in sym_list q = List.mem sym_list q ~equal:Idx.equal_symbol in
  (* [rc - lc] overflow: [a*x - a] vs [-a*y + a] collide at [x = 1, y = 1] (cell 0); base wrapped [a
     - (-a)] and falsely proved Disjoint via gcd. *)
  p "equation_of: rc - lc overflow declines colliding accesses (Cross_thread)"
    (is_cross
       (Af.pair_conflict ~left_range:(rg_01 [ x ]) ~right_range:(rg_01 [ y ])
          ~dup_left:(dup_in [ x ]) ~dup_right:(dup_in [ y ]) ~pairs:[]
          ~left:(af_view ~dims [| aff [ (a, x) ] (-a) |])
          ~right:(af_view ~dims [| aff [ (-a, y) ] a |])));
  p "control: equation_of in-range gcd obstruction proves Disjoint"
    (is_disjoint
       (Af.pair_conflict ~left_range:(rg_01 [ x ]) ~right_range:(rg_01 [ y ])
          ~dup_left:(dup_in [ x ]) ~dup_right:(dup_in [ y ]) ~pairs:[]
          ~left:(af_view ~dims [| aff [ (3, x) ] (-3) |])
          ~right:(af_view ~dims [| aff [ (-3, y) ] 4 |])));
  (* [c0 + c] overflow on shared [s]: [c = 2^61 + 2], [c_u = 2^61 + 1] (multiple of 3). Both hit
     cell 1 at [s = 1, u = 1, v = 1]; base wrapped [c + c] to a multiple of 3 and falsely proved
     Disjoint against rhs = 2. *)
  let c = (1 lsl 61) + 2 and c_u = a in
  p "equation_of: shared coefficient sum overflow declines colliding accesses (Cross_thread)"
    (is_cross
       (Af.pair_conflict
          ~left_range:(rg_01 [ s; u ])
          ~right_range:(rg_01 [ s; v ])
          ~dup_left:(dup_in [ u ]) ~dup_right:(dup_in [ v ]) ~pairs:[]
          ~left:(af_view ~dims [| aff [ (c, s); (-c_u, u) ] 0 |])
          ~right:(af_view ~dims [| aff [ (-c, s); (c_u, v) ] 2 |])));
  p "control: equation_of in-range shared coeff gcd obstruction proves Disjoint"
    (is_disjoint
       (Af.pair_conflict
          ~left_range:(rg_01 [ s; u ])
          ~right_range:(rg_01 [ s; v ])
          ~dup_left:(dup_in [ u ]) ~dup_right:(dup_in [ v ]) ~pairs:[]
          ~left:(af_view ~dims [| aff [ (3, s); (-3, u) ] 0 |])
          ~right:(af_view ~dims [| aff [ (-3, s); (3, v) ] 2 |])));
  (* [terms_of] width-1 constant folding overflow: [w = 2], [a * w - a * u] vs [a * v] collide at [u
     = 2, v = 0] (cell 0); base wrapped [a * 2] and falsely proved Disjoint. *)
  let rg_w2 q =
    if Idx.equal_symbol q w then Some (2, 2)
    else if Idx.equal_symbol q u then Some (0, 2)
    else if Idx.equal_symbol q v then Some (0, 1)
    else None
  in
  p "terms_of: width-1 product overflow declines colliding accesses (Cross_thread)"
    (is_cross
       (Af.pair_conflict ~left_range:rg_w2 ~right_range:rg_w2 ~dup_left:(dup_in [ u ])
          ~dup_right:(dup_in [ v ]) ~pairs:[]
          ~left:(af_view ~dims [| aff [ (a, w); (-a, u) ] 0 |])
          ~right:(af_view ~dims [| aff [ (a, v) ] 0 |])));
  let rg_w1 q =
    if Idx.equal_symbol q w then Some (1, 1)
    else if Idx.equal_symbol q u then Some (0, 2)
    else if Idx.equal_symbol q v then Some (0, 1)
    else None
  in
  p "terms_of: width-1 offset sum overflow declines colliding accesses (Cross_thread)"
    (is_cross
       (Af.pair_conflict ~left_range:rg_w1 ~right_range:rg_w1 ~dup_left:(dup_in [ u ])
          ~dup_right:(dup_in [ v ]) ~pairs:[]
          ~left:(af_view ~dims [| aff [ (a, w); (-a, u) ] a |])
          ~right:(af_view ~dims [| aff [ (a, v) ] 0 |])));
  p "control: terms_of width-1 in-range gcd obstruction proves Disjoint"
    (is_disjoint
       (Af.pair_conflict ~left_range:rg_w1 ~right_range:rg_w1 ~dup_left:(dup_in [ u ])
          ~dup_right:(dup_in [ v ]) ~pairs:[]
          ~left:(af_view ~dims [| aff [ (3, w); (-3, u) ] 0 |])
          ~right:(af_view ~dims [| aff [ (3, v) ] 1 |])));
  (* [Int.min_value] handling: direct subtraction cancels equal shared [min_int] coefficients while
     a lone right-side [min_int] still declines. *)
  let min_i = Int.min_value in
  p "equation_of: equal shared min_int terms cancel to prove Same_thread"
    (is_same
       (Af.pair_conflict
          ~left_range:(rg_01 [ s; x ])
          ~right_range:(rg_01 [ s; y ])
          ~dup_left:(dup_in [ x ]) ~dup_right:(dup_in [ y ])
          ~pairs:[ (x, y) ]
          ~left:(af_view ~dims [| aff [ (min_i, s); (1, x) ] 0 |])
          ~right:(af_view ~dims [| aff [ (min_i, s); (1, y) ] 0 |])));
  p "equation_of: lone right-side min_int declines (Cross_thread)"
    (is_cross
       (Af.pair_conflict
          ~left_range:(rg_01 [ s; x ])
          ~right_range:(rg_01 [ s; y ])
          ~dup_left:(dup_in [ x ]) ~dup_right:(dup_in [ y ])
          ~pairs:[ (x, y) ]
          ~left:(af_view ~dims [| iter x |])
          ~right:(af_view ~dims [| aff [ (min_i, s); (1, y) ] 0 |])))

let () =
  Stdio.printf "\n=== def_loop_ranges inclusive bounds ===\n";
  let m = Int.max_value in
  (* Unit-solved range guard on [0, M]: at base, [def_loop_ranges] wrapped width [M - 0 + 1] to
     [min_int], then [Checked.Int.add 0 min_int] succeeded and emitted a wrapped guard [1 < 1 +
     min_int] that simplified to false and silently produced 0 instead of refusing. *)
  let unit_range_program ~name ~upto =
    let a = nodes ~dims:[| 2 |] (name ^ "_a") and out = nodes (name ^ "_out") in
    let s = sym () and k = sym () in
    let prod =
      seq (zero a) (loop ~from_:0 ~upto s (set a [| aff [ (1, s) ] 1 |] (add (c 1.) (embed s))))
    in
    let cons = loop_n k 1 (set out [| iter k |] (get a [| fixed 1 |])) in
    (a, out, seq prod cons)
  in
  let a_u, out_u, llc_u = unit_range_program ~name:"crf_def_range_unit_max" ~upto:m in
  let o_u = optimize_quiet ~materialized:[ out_u ] ~name:"crf_def_range_unit_max" llc_u in
  let code_u = Option.map (rejection_code o_u a_u) ~f:Ir.Tnode.provenance_to_string in
  p "def_loop_ranges [0, M] unit-solve: refuses with 166:guard-bound-overflow"
    (Option.exists code_u ~f:(String.is_substring ~substring:"166:guard-bound-overflow"));
  (* Control: [0, M - 2] has [end_ = M - 1] and shifted end [1 + (M - 1) = M], so it inlines and
     evaluates to 1. *)
  let a_uok, out_uok, llc_uok = unit_range_program ~name:"crf_def_range_unit_ok" ~upto:(m - 2) in
  let o_uok = optimize_quiet ~materialized:[ out_uok ] ~name:"crf_def_range_unit_ok" llc_uok in
  p "control: def_loop_ranges [0, M - 2] unit-solve inlines cleanly" (known_virtual o_uok a_uok);
  let got_uok = interpret_read ~seed:[ (out_uok, [| -1. |]) ] out_uok o_uok in
  p "control: def_loop_ranges [0, M - 2] unit-solve evaluates to 1."
    (Array.equal Float.equal got_uok [| 1. |]);
  (* Synthetic read on [0, M] with zero-init forces a range guard on bare iterator [s]. At base,
     width wrapped to [min_int] and [0 + min_int] succeeded instead of refusing. *)
  let synth_range ~name ~upto =
    let a = nodes ~dims:[| 2 |] name in
    let s = sym () in
    let def = loop ~from_:0 ~upto s (set a [| iter s |] (add (c 1.) (embed s))) in
    LL.instantiate_at_synthetic_read ~placements:Ir.Tnode.Placements.empty ~static_indices:[] a
      [ (Some (Idx.Index_vec.singleton (iter s)), def); (None, zero a) ]
  in
  p "instantiate_at_synthetic_read [0, M]: refuses with 166:guard-bound-overflow"
    (match synth_range ~name:"crf_synth_range_max" ~upto:m with
    | Error tag -> String.equal tag "166:guard-bound-overflow"
    | Ok _ -> false);
  p "control: instantiate_at_synthetic_read [0, M - 1] succeeds (end = M)"
    (Result.is_ok (synth_range ~name:"crf_synth_range_ok" ~upto:(m - 1)));
  (* Pass-1 in-range read at cell 0 of [for s = 0 to M]: with inclusive bounds, [within_loop] proves
     [0 in [0, M]] without computing width, so no guard is needed and execution gives 1. At base,
     wrapped width [min_int] forced a wrapped guard [0 < min_int] that simplified to 0. *)
  let a_p1 = nodes ~dims:[| 2 |] "crf_def_range_p1_a" and out_p1 = nodes "crf_def_range_p1_out" in
  let s_p1 = sym () and k_p1 = sym () in
  let llc_p1 =
    seq
      (seq (zero a_p1)
         (loop ~from_:0 ~upto:m s_p1 (set a_p1 [| iter s_p1 |] (add (c 1.) (embed s_p1)))))
      (loop_n k_p1 1 (set out_p1 [| iter k_p1 |] (get a_p1 [| fixed 0 |])))
  in
  let o_p1 = optimize_quiet ~materialized:[ out_p1 ] ~name:"crf_def_range_p1" llc_p1 in
  p "def_loop_ranges [0, M] pass-1 in-range read: inlines without wrapped guard"
    (known_virtual o_p1 a_p1);
  let got_p1 = interpret_read ~seed:[ (out_p1, [| -1. |]) ] out_p1 o_p1 in
  p "def_loop_ranges [0, M] pass-1 in-range read: evaluates to exact 1."
    (Array.equal Float.equal got_p1 [| 1. |]);
  (* [try_unit_solve] coalescing overflow: producer writes [a[s - M * t] := 5 + s] over [s in 0..1]
     with static symbol [t], consumer reads [a[M * t]] at [t = 0] (in bounds, cell 0 = 5., cell 1 =
     6.). Solving [s = M*t + M*t] overflows coalescing; [try_unit_solve] declines cleanly (keeping
     [s]'s loop under an equality guard) rather than wrapping to [-2*t] or crashing in
     [Indexing.affine]. Value varies with [s] and is checked against a materialized twin. *)
  let make_unit_coalesce ~suffix =
    let a = nodes ~dims:[| 2 |] ("crf_unit_coalesce" ^ suffix ^ "_a")
    and out = nodes ("crf_unit_coalesce" ^ suffix ^ "_out") in
    let s = sym () and t = sym () and k = sym () in
    let st = Idx.make_static_symbol ~static_range:1 t in
    let llc =
      seq
        (seq (zero a) (loop_n s 2 (set a [| aff [ (1, s); (-m, t) ] 0 |] (add (c 5.) (embed s)))))
        (loop_n k 1 (set out [| fixed 0 |] (get a [| aff [ (m, t) ] 0 |])))
    in
    (a, out, st, llc)
  in
  let a_us, out_us, st_us, llc_us = make_unit_coalesce ~suffix:"" in
  let o_us =
    optimize_quiet ~materialized:[ out_us ] ~static_indices:[ st_us ] ~name:"crf_unit_coalesce"
      llc_us
  in
  let loop_count (o : LL.optimized) =
    count_stmt ~f:(function LL.For_loop _ -> true | _ -> false) o.LL.llc
  in
  p "try_unit_solve: coalescing overflow declines without crashing (keeps producer loop)"
    (known_virtual o_us a_us && loop_count o_us = 2);
  let got_us = interpret_read ~launch:[ (st_us, 0) ] ~seed:[ (out_us, [| -1. |]) ] out_us o_us in
  let a_usm, out_usm, st_usm, llc_usm = make_unit_coalesce ~suffix:"_mat" in
  let o_usm =
    optimize_quiet ~materialized:[ out_usm; a_usm ] ~static_indices:[ st_usm ]
      ~name:"crf_unit_coalesce_mat" llc_usm
  in
  let mat_us =
    interpret_read ~launch:[ (st_usm, 0) ] ~seed:[ (out_usm, [| -1. |]) ] out_usm o_usm
  in
  p "try_unit_solve: coalescing overflow fallback evaluates to exact 5. and matches materialized"
    (Array.equal Float.equal got_us [| 5. |] && Array.equal Float.equal got_us mat_us);
  (* [try_unit_solve] checked coefficient product ([uc = -1] on [min_int * t]): producer writes [a[1
     - s] := 10 + s] over [s in 0..1], consumer reads [a[min_int * t]] with static [t = 0] (cell 0,
     value 11.). Unchecked [(-1) * min_int] wrapped to [min_int] and eliminated [s]'s loop; checked
     [try_unit_solve] declines, retaining [s]'s loop and matching materialized. *)
  let make_unit_neg_min ~suffix ~read_coeff =
    let a = nodes ~dims:[| 2 |] ("crf_unit_negmin" ^ suffix ^ "_a")
    and out = nodes ("crf_unit_negmin" ^ suffix ^ "_out") in
    let s = sym () and t = sym () and k = sym () in
    let st = Idx.make_static_symbol ~static_range:1 t in
    let llc =
      seq
        (seq (zero a) (loop_n s 2 (set a [| aff [ (-1, s) ] 1 |] (add (c 10.) (embed s)))))
        (loop_n k 1 (set out [| fixed 0 |] (get a [| aff [ (read_coeff, t) ] 0 |])))
    in
    (a, out, st, llc)
  in
  let a_nm, out_nm, st_nm, llc_nm = make_unit_neg_min ~suffix:"" ~read_coeff:Int.min_value in
  let o_nm =
    optimize_quiet ~materialized:[ out_nm ] ~static_indices:[ st_nm ] ~name:"crf_unit_negmin" llc_nm
  in
  p "try_unit_solve: (-1) * min_int product overflow declines (keeps producer loop)"
    (known_virtual o_nm a_nm && loop_count o_nm = 2);
  let got_nm = interpret_read ~launch:[ (st_nm, 0) ] ~seed:[ (out_nm, [| -1. |]) ] out_nm o_nm in
  let a_nmm, out_nmm, st_nmm, llc_nmm =
    make_unit_neg_min ~suffix:"_mat" ~read_coeff:Int.min_value
  in
  let o_nmm =
    optimize_quiet ~materialized:[ out_nmm; a_nmm ] ~static_indices:[ st_nmm ]
      ~name:"crf_unit_negmin_mat" llc_nmm
  in
  let mat_nm =
    interpret_read ~launch:[ (st_nmm, 0) ] ~seed:[ (out_nmm, [| -1. |]) ] out_nmm o_nmm
  in
  p "try_unit_solve: (-1) * min_int fallback evaluates to exact 11. and matches materialized"
    (Array.equal Float.equal got_nm [| 11. |] && Array.equal Float.equal got_nm mat_nm);
  let a_nmok, out_nmok, st_nmok, llc_nmok = make_unit_neg_min ~suffix:"_ok" ~read_coeff:2 in
  let o_nmok =
    optimize_quiet ~materialized:[ out_nmok ] ~static_indices:[ st_nmok ] ~name:"crf_unit_negmin_ok"
      llc_nmok
  in
  p "control: try_unit_solve (-1) * 2 in-range eliminates producer loop"
    (known_virtual o_nmok a_nmok && loop_count o_nmok = 1);
  let got_nmok =
    interpret_read ~launch:[ (st_nmok, 0) ] ~seed:[ (out_nmok, [| -1. |]) ] out_nmok o_nmok
  in
  p "control: try_unit_solve (-1) * 2 evaluates to exact 11."
    (Array.equal Float.equal got_nmok [| 11. |]);
  (* [lane_extract_body.flat_of] stride-product overflow: single-precision [Set_from_vec] over [[1;
     4]] with static [t] in [0..0] and store indices [[2^61 * t; 0]]. Axis 0 has stride 4; unchecked
     [2^61 * 4 = 2^63] wrapped to 0 and passed the single-block layout check. *)
  let ctr_nodes = node_factory ~prec:Ir.Ops.uint4x32 ~first_id:280_200_000 ~dims:[| 1 |] () in
  let synth_lane_extract ~name ~idcs ~static_indices =
    let a = nodes ~dims:[| 1; 4 |] name in
    let ctr = ctr_nodes (name ^ "_ctr") in
    let def =
      set_from_vec ~length:4 ~vec_unop:Ir.Ops.Uint4x32_to_prec_uniform a idcs
        (get ctr [| fixed 0 |], Ir.Ops.uint4x32)
    in
    LL.instantiate_at_synthetic_read ~placements:Ir.Tnode.Placements.empty ~static_indices a
      [ (Some (Idx.Index_vec.of_array idcs), def) ]
  in
  let t_le = sym () in
  let st_le = Idx.make_static_symbol ~static_range:1 t_le in
  p "lane_extract flat_of: stride product overflow refuses with 145:lane-extract-layout"
    (match
       synth_lane_extract ~name:"crf_lane_flat_ovf"
         ~idcs:[| aff [ (1 lsl 61, t_le) ] 0; fixed 0 |]
         ~static_indices:[ st_le ]
     with
    | Error tag -> String.equal tag "145:lane-extract-layout"
    | Ok _ -> false);
  p "control: lane_extract flat_of valid single-block layout succeeds"
    (Result.is_ok
       (synth_lane_extract ~name:"crf_lane_flat_ok" ~idcs:[| fixed 0; fixed 0 |] ~static_indices:[]));
  (* [ienv_narrow_from_cond] coalescing overflow: static [s] in [0..0], loops [t, u] in [0..1],
     outer guard [M * s + t <= -M * s + u]. Both sides span [0, 1] (non-singleton so [loop_scalar]
     keeps both [Embed_index] terms, and faithful at index precision), so [le] reaches
     [Indexing.coalesce_affine_terms_opt (ta @ negated)] where [M + M] overflows [int]; it must
     decline cleanly rather than raise, preserving the inner guard [t < 1]. The in-range control [s
     <= -s + 1] over [s] in [0..1] coalesces to [2 * s - 1 <= 0], narrows [s] to [0, 0], and folds
     the inner guard [s < 1] away. *)
  let s_nc = sym () and t_nc = sym () and u_nc = sym () in
  let st_nc = Idx.make_static_symbol ~static_range:1 s_nc in
  let out_nc = nodes ~dims:[| 2; 2 |] "crf_narrow_coal_ovf" in
  let outer_nc =
    le (embed_idx (aff [ (m, s_nc); (1, t_nc) ] 0)) (embed_idx (aff [ (-m, s_nc); (1, u_nc) ] 0))
  in
  let inner_nc = lt (embed t_nc) (ic 1) in
  let llc_nc =
    loop_n t_nc 2
      (loop_n u_nc 2
         (if_idx outer_nc (if_idx inner_nc (set out_nc [| iter t_nc; iter u_nc |] (tag t_nc u_nc)))))
  in
  let o_nc =
    optimize_quiet ~materialized:[ out_nc ] ~static_indices:[ st_nc ] ~name:"crf_narrow_coal_ovf"
      llc_nc
  in
  p "ienv_narrow_from_cond: coalescing overflow declines cleanly and keeps inner guard"
    (count_if o_nc = 2);
  let got_nc =
    interpret_read ~launch:[ (st_nc, 0) ] ~seed:[ (out_nc, [| -1.; -1.; -1.; -1. |]) ] out_nc o_nc
  in
  p "ienv_narrow_from_cond: coalescing overflow declined program writes t = 0 cells only"
    (Array.equal Float.equal got_nc [| 1.; 2.; -1.; -1. |]);
  let s_nok = sym () in
  let out_nok = nodes ~dims:[| 2 |] "crf_narrow_coal_ok" in
  let outer_nok = le (embed s_nok) (embed_idx (aff [ (-1, s_nok) ] 1)) in
  let inner_nok = lt (embed s_nok) (ic 1) in
  let llc_nok =
    loop_n s_nok 2 (if_idx outer_nok (if_idx inner_nok (set out_nok [| iter s_nok |] (tick s_nok))))
  in
  let o_nok = optimize_quiet ~materialized:[ out_nok ] ~name:"crf_narrow_coal_ok" llc_nok in
  p "control: ienv_narrow_from_cond in-range coalescing (s <= -s + 1) folds inner guard"
    (count_if o_nok = 1);
  let got_nok = interpret_read ~seed:[ (out_nok, [| -1.; -1. |]) ] out_nok o_nok in
  p "control: ienv_narrow_from_cond in-range narrowed program writes cell 0 only"
    (Array.equal Float.equal got_nok [| 1.; -1. |])

(* These loops exercise the compiler's decisions only. The overflowing nests are never run. *)
let () =
  let m = Int.max_value in
  let scatter ~name ~upto =
    let a = nodes ~dims:[| 8 |] (name ^ "_a") and out = nodes ~dims:[| 8 |] (name ^ "_out") in
    let i = sym () and j = sym () and k = sym () in
    (* Solving for the unit-coefficient symbol leaves the outer producer loop to replay. *)
    let producer = loop ~upto i (loop_n j 2 (set a [| aff [ (2, i); (1, j) ] 0 |] (tag i j))) in
    let consumer = loop_n k 8 (set out [| iter k |] (get a [| iter k |])) in
    with_virtualize_settings
      {
        (virtualize_settings_snapshot ()) with
        max_inline_reduction = 2;
        max_visits = Int.max_value;
        footprint_materialization = false;
      }
      (fun () -> (optimize ~requests:(stored out) ~name (seq (seq (zero a) producer) consumer), a))
  in
  let has_replay_cap (opt, a) =
    Option.equal Ir.Tnode.equal_provenance (rejection_code opt a)
      (Some Ir.Tnode.Inline_reduction_cap)
  in
  claim "an in-range injective scatter is priced above the replay cap"
    (has_replay_cap (scatter ~name:"crf_scatter_in_range" ~upto:3));
  claim "an overflowing scatter width falls through the replay cap"
    (not (has_replay_cap (scatter ~name:"crf_scatter_overflow" ~upto:m)));

  let i = sym () and j = sym () in
  let coverage ~upto =
    let range s = if Idx.equal_symbol s i then Some (0, 3) else Some (0, upto) in
    Ir.Affine.covers_box ~range
      (Ir.Affine.view ~dims:(Idx.Dims.of_array [| 4 |])
         (Idx.Index_vec.singleton (aff [ (1, i); (4, j) ] 0)))
  in
  claim "a radix product that wraps to four does not cover an axis of four"
    (not (coverage ~upto:(1 lsl 61)));
  claim "the four-cell radix in range covers the axis" (coverage ~upto:0);
  let single_radix ~size ~upto =
    Ir.Affine.covers_box
      ~range:(fun _ -> Some (0, upto))
      (Ir.Affine.view ~dims:(Idx.Dims.of_array [| size |]) (Idx.Index_vec.singleton (iter i)))
  in
  (* This raw affine view gives the axis the wrapped size to expose the addition on its own. The
     checked multiplication by one can still represent that value. *)
  claim "a wrapped exclusive end cannot prove coverage of a synthetic axis of its wrapped size"
    (not (single_radix ~size:Int.min_value ~upto:m));
  claim "the largest representable single radix covers its axis"
    (single_radix ~size:m ~upto:(m - 1))

let () =
  let m = Int.max_value in
  let out = nodes "crf_launch" in
  let opt = optimize ~requests:(stored out) ~name:"crf_launch" (set out [| fixed 0 |] (c 1.)) in
  let check ~upto =
    let i = sym () in
    let llc = loop ~axis:LL.Workgroup ~upto i (set out [| fixed 0 |] (tick i)) in
    let limits =
      { Ir.Backend_intf.no_hardware_limits with max_threads_per_workgroup = Some 1024 }
    in
    match
      Sched.check_hardware_limits_classified ~name:"crf_launch" ~limits
        ~capabilities:Ir.Backend_intf.no_codegen_capabilities { opt with LL.llc }
    with
    | () -> None
    | exception
        Ir.Schedule_outcome.Cause_at
          ( Hardware_limits,
            Resource_exceeded { resource = Workgroup_threads; requested; limit = Some 1024; _ } ) ->
        Some requested
  in
  claim "an exact max_int Workgroup width is refused at the thread limit"
    (eq_opt (check ~upto:(m - 1)) (Some m));
  claim "a Workgroup width of 1024 is accepted at the thread limit"
    (Option.is_none (check ~upto:1023));

  let nest ~axis uppers =
    List.fold_right uppers ~init:LL.Noop ~f:(fun upto body -> loop ~axis ~upto (sym ()) body)
  in
  let grid_product u v =
    let llc = nest ~axis:LL.Grid [ u; v; 0; 0 ] in
    (LL.launch_dims llc).grid.(2)
  in
  claim "the folded Grid extent saturates on overflow" (grid_product ((1 lsl 61) - 1) 3 = m);
  claim "the folded Grid extent multiplies in-range widths" (grid_product 7 3 = 32);
  let grid_stride u v =
    let llc = nest ~axis:LL.Grid [ 1; u; v; 0; 0 ] in
    fst (LL.grid_fold (LL.hardware_axes llc) ~slot:4)
  in
  claim "the Grid fold stride saturates on overflow" (grid_stride ((1 lsl 61) - 1) 3 = m);
  claim "the Grid fold stride multiplies in-range widths" (grid_stride 7 3 = 32);
  let block_product u v =
    LL.launch_block_threads (LL.launch_dims (nest ~axis:LL.Workgroup [ u; v ]))
  in
  claim "the Workgroup thread product saturates on overflow" (block_product ((1 lsl 61) - 1) 3 = m);
  claim "the Workgroup thread product multiplies in-range widths" (block_product 7 3 = 32);

  let guards ~upto =
    let i = sym () in
    let make upto index = loop ~axis:LL.Workgroup ~upto index LL.Noop in
    let llc =
      LL.guard_annotated_extents ~should_guard:(fun _ -> true) (seq (make 7 i) (make upto (sym ())))
    in
    match llc with
    | LL.Seq (LL.For_loop { body = LL.If _; _ }, LL.For_loop { body = LL.Noop; _ }) -> true
    | _ -> false
  in
  claim "the largest upper bound never becomes a negative launch guard" (guards ~upto:m);
  claim "only the narrower in-range Workgroup gets a launch guard" (guards ~upto:15)

let () =
  let acc = nodes ~dims:[| 4 |] "crf_first_guard" in
  let nest ~from_ =
    let r = sym () and s = sym () and i = sym () in
    let at = [| iter i |] in
    loop ~from_ ~upto:(from_ + 1) r
      (loop ~from_ ~upto:(from_ + 1) s
         (loop_n i 4 (set acc at (add (get acc at) (add (tag r s) (tick i))))))
  in
  claim "overflow of the first-iteration sum keeps the original zero"
    (Option.is_none (LL.seed_first_write ~tn:acc (nest ~from_:(Int.max_value - 1))));
  let small = nest ~from_:1 in
  let seeded = LL.seed_first_write ~tn:acc small in
  claim "an equal-sized reduction with in-range lower bounds admits the first-iteration guard"
    (Option.is_some seeded);
  let run stmt =
    let memory = interp_memory [ (acc, [| -1.; -2.; -3.; -4. |]) ] in
    interpret memory stmt;
    Hashtbl.find_exn memory acc
  in
  let reference = run (seq (zero acc) small) in
  claim "the in-range first-write guard matches the explicitly zeroed accumulator"
    (Array.equal Float.equal reference [| 74.; 78.; 82.; 86. |]
    && Option.exists seeded ~f:(fun stmt -> Array.equal Float.equal (run stmt) reference));

  let local = LL.get_scope acc in
  let reduce ~upto =
    let i = sym () in
    loop ~axis:LL.Workgroup_reduce ~upto i (LL.Set_local (local, add (LL.Get_local local) (tick i)))
  in
  let sites ~upto = LL.lane_all_reduce_sites ~reassociable:(fun _ -> true) (reduce ~upto) in
  (* The one candidate must yield an empty result when its width is unrepresentable. *)
  claim "a Workgroup reduction with an overflowing width has no lane-all-reduce site"
    (match sites ~upto:Int.max_value with [] -> true | _ -> false);
  claim "an in-range Workgroup reduction has its lane-all-reduce site"
    (match sites ~upto:31 with [ { LL.lar_extent = 32; _ } ] -> true | _ -> false);
  let unlicensed ~upto =
    LL.outer_local_write_in_hardware_loop
      ~reassociable:(fun _ -> true)
      ~active_loop:(fun ~index:_ ~axis ~from_:_ ~to_:_ ~body:_ -> Some axis)
      (seq (LL.Set_local (local, c 0.)) (reduce ~upto))
  in
  claim "a Workgroup reduction with an overflowing width cannot license an outer local write"
    (Option.is_some (unlicensed ~upto:Int.max_value));
  claim "an in-range Workgroup reduction licenses its outer local write"
    (Option.is_none (unlicensed ~upto:31))

(* gh-ocannl-3136. Only tiny controls are expanded. The wide unroll has exactly max_int + 1
   iterations, which the old renderer clamped to zero. *)
module Width_syntax = Ir.C_syntax.C_syntax (Ir.C_syntax.Pure_C_config (struct
  let procs = [||]
  let full_printf_support = true
end))

let () =
  let m = Int.max_value in
  let out = nodes "crf_width" in
  let opt = optimize ~requests:(stored out) ~name:"crf_width" (set out [| fixed 0 |] (c 1.)) in
  let i = sym () in
  let proc llc = { opt with LL.llc } in
  let write = set out [| fixed 0 |] (tick i) in
  let refused f =
    match f () with
    | _ -> false
    | exception Invalid_argument msg -> String.is_substring msg ~substring:"trip count exceeds"
  in
  let render upto () =
    Width_syntax.compile_proc
      (Ir.Schedule.or_decline_kernel
         (Width_syntax.check_kernel ~name:"crf_unrolled" []
            (sealed (proc (loop ~axis:LL.Unrolled ~upto i write)))))
  in
  claim "an overflowing Unrolled loop cannot disappear at emission"
    (match render m () with
    | _ -> false
    | exception Ir.Schedule_outcome.Cause_at (_, Unsupported { feature; _ }) ->
        String.equal feature "loop_index_extent");
  claim "a short Unrolled loop still renders" (not (refused (render 1)));
  let serialize axis body upto () =
    Ir.Serial_workgroup.serialize_workgroup_barriers
      ~scope_prec:(fun _ -> Ir.Ops.single)
      ~set_local_value_prec:(fun _ _ -> Ir.Ops.single)
      ~reassociable:(fun _ -> true)
      (sealed (proc (loop_n ~axis:LL.Workgroup (sym ()) 2 (loop ~axis ~upto i body))))
  in
  let conditional = serialize LL.Serial (if_idx (lt (embed i) (ic 1)) LL.Workgroup_barrier) in
  claim "overflow refuses conditional barrier expansion" (refused (conditional m));
  claim "short conditional barrier expansion succeeds" (not (refused (conditional 1)));
  let unshiftable = set out [| Idx.Concat [ i ] |] (tick i) in
  let fission = serialize LL.Serial (seq unshiftable (seq LL.Workgroup_barrier write)) in
  claim "overflow refuses unshiftable barrier fission" (refused (fission m));
  claim "short unshiftable barrier fission succeeds" (not (refused (fission 1)));
  let local = LL.get_scope out in
  let update = LL.Set_local (local, add (LL.Get_local local) (tick i)) in
  let reduce = serialize LL.Workgroup_reduce update in
  claim "overflow refuses serial collective classification" (refused (reduce m));
  claim "short serial collective classification succeeds" (not (refused (reduce 1)));
  (* The same loops through the kernel's judgment, which prepares the launch by that serialization:
     a refusal, ahead of the code that would fail on the count, or lose the loop where the count
     wraps. *)
  let two = node_factory ~first_id:266_500_000 ~dims:[| 2 |] () "crf_width_lanes" in
  let staged_opt =
    optimize
      ~requests:(stored out @ stored two)
      ~name:"crf_judged"
      (seq (set out [| fixed 0 |] (c 1.)) (set two [| fixed 0 |] (c 1.)))
  in
  let judge body upto =
    let lane = sym () in
    let llc = loop_n ~axis:LL.Workgroup lane 2 (body (set two [| iter lane |] (c 1.)) upto) in
    let opt = { staged_opt with LL.llc } in
    ( Width_syntax.check_kernel ~name:"crf_judged" [] (sealed opt),
      Sched.Validated.check ~facts:(cc_legality_facts ()) opt )
  in
  let overflows = function
    | Error (Sched.Loop_index_extent { index; limit = Trip_count_overflow; _ }) ->
        Idx.equal_symbol index i
    | Ok _ | Error _ -> false
  in
  let staged =
    [
      ( "a backward scan from -1",
        fun store upto ->
          scan ~direction:LL.Backward ~from_:(-1) ~upto i ~carried:[]
            (seq store LL.Workgroup_barrier) );
      ("a serial loop", fun store upto -> loop ~upto i (seq store LL.Workgroup_barrier));
      ( "a Workgroup_reduce loop",
        fun store upto -> loop ~axis:LL.Workgroup_reduce ~upto i (seq store LL.Workgroup_barrier) );
    ]
  in
  p_all "an overflowing loop beside a serialized barrier is refused, not failed on or dropped"
    ~f:(fun (_, body) ->
      match judge body m with
      | kernel, query -> overflows kernel && overflows query
      | exception Invalid_argument _ -> false)
    staged;
  p_all "the same loops are legal when short"
    ~f:(fun (what, body) ->
      let kernel, query = judge body 1 in
      List.iter
        [ Result.error kernel; Result.error query ]
        ~f:
          (Option.iter ~f:(fun v ->
               Stdio.eprintf "%s: %s (not part of the golden)\n" what
                 (Sched.legality_violation_message v)));
      Result.is_ok kernel && Result.is_ok query)
    staged;
  let grid upto =
    let llc =
      loop ~axis:LL.Grid ~upto i (seq (set two [| iter i |] (tick i)) LL.Workgroup_barrier)
    in
    Width_syntax.check_kernel ~name:"crf_grid" [] (sealed { staged_opt with LL.llc })
  in
  claim "an overflowing Grid loop over a serialized barrier is refused"
    (match grid m with verdict -> overflows verdict | exception Invalid_argument _ -> false);
  claim "the short Grid loop is legal" (Result.is_ok (grid 1));
  let facts = cuda_like_legality_facts () in
  let warp upto =
    let llc = loop ~axis:LL.Workgroup_reduce ~upto i write in
    match
      Sched.decide_warp_reduce ~facts ~hardware_axes:(LL.hardware_axes llc)
        ~loop_ranges:(LL.loop_ranges llc) ~dominating_guards:[]
        ~inserted_collectives:(lazy [])
        ~index:i ~from_:0 ~to_:upto write
    with
    | Wr_violation (Warp_reduce_width_overflow _) -> true
    | _ -> false
  in
  claim "overflow refuses warp reduction planning" (warp m);
  claim "a warp fits the reduction width" (not (warp 31));
  let retype = Sched.Retype { axis = i; ty = LL.Workgroup } in
  let illegal = function Sched.Op_illegal _ -> true | _ -> false in
  let shared upto = illegal (Sched.op_legality (proc (loop ~upto i write)) retype) in
  claim "an overflowing parallel loop repeats a shared write" (shared m);
  claim "a singleton parallel loop does not repeat a shared write" (not (shared 0));
  let local_loop upto =
    proc (seq (declare_local local) (loop ~upto i (LL.Set_local (local, tick i))))
  in
  let outer upto = illegal (Sched.op_legality ~facts (local_loop upto) retype) in
  claim "an overflowing hardware move repeats an outer local write" (outer m);
  claim "a singleton hardware move does not repeat an outer local write" (not (outer 0));
  let split, _, _ = Sched.split ~axis:i ~factor:2 ~outer:LL.Workgroup ~inner:LL.Serial in
  let width_refused op opt =
    match Sched.apply_classified [ op ] opt with
    | Error (Illegal_schedule { detail; _ }) ->
        String.is_substring detail ~substring:"trip count exceeds"
    | _ -> false
  in
  claim "Split refuses an overflowing input" (width_refused split (local_loop m));
  let exact, _, _ = Sched.split ~axis:i ~factor:3 ~outer:LL.Workgroup ~inner:LL.Serial in
  claim "Split preserves repetition at the largest exact width"
    (illegal (Sched.op_legality ~facts (local_loop (m - 1)) exact));
  let guard_refused upto =
    match Sched.apply_classified [ split ] (proc (loop ~upto i write)) with
    | Error (Illegal_schedule { check = "split_remainder_bound"; _ }) -> true
    | _ -> false
  in
  claim "Split refuses a remainder bound rounded up to the first padded index plus one"
    (guard_refused (m - 1));
  claim "Split accepts an exact remainder bound"
    (Result.is_ok (Sched.apply_classified [ split ] (proc (loop ~upto:4 i write))));
  let source = nodes ~dims:[| 2 |] "crf_stage_source" in
  let stage = Sched.stage ~source ~tile_loops:[ i ] () in
  let staged upto = proc (loop ~upto i (set out [| fixed 0 |] (get source [| iter i |]))) in
  claim "Stage refuses an overflowing tile width" (width_refused stage (staged m));
  claim "Stage accepts a small tile" (Result.is_ok (Sched.apply_classified [ stage ] (staged 1)));
  let target = nodes ~dims:[| 2 |] "crf_target" and j = sym () in
  let privatize = Sched.privatize ~accum_prec:Fn.id ~target ~over:j in
  let accum upto =
    let at = [| iter i |] in
    proc (loop_n j 2 (loop ~upto i (set target at (add (get target at) (tick j)))))
  in
  claim "Privatize refuses an overflowing inner width" (width_refused privatize (accum m));
  claim "Privatize accepts a small inner tile"
    (Result.is_ok (Sched.apply_classified [ privatize ] (accum 1)));
  let fuse = Sched.Fuse_epilogue { target; shared = false } in
  let tail = nodes ~dims:[| 2 |] "crf_tail" in
  let fusion producer =
    proc (seq producer (loop_n j 2 (set tail [| iter j |] (add (get target [| iter j |]) (c 1.)))))
  in
  (* Only the fragment search counts the reduction axis. The plain-write cover counts only output
     axes and is the first search to descend a Workgroup loop. *)
  let reduction upto =
    let k = sym () in
    let at = [| iter k |] in
    fusion (loop ~upto i (loop_n k 2 (set target at (add (get target at) (tick i)))))
  in
  let store upto = fusion (loop ~axis:LL.Workgroup ~upto i (set target [| iter i |] (tick i))) in
  claim "Fuse_epilogue refuses overflow during fragment search" (width_refused fuse (reduction m));
  claim "Fuse_epilogue accepts a short reduction"
    (Result.is_ok (Sched.apply_classified [ fuse ] (reduction 1)));
  claim "Fuse_epilogue refuses an overflowing Workgroup cover" (width_refused fuse (store m));
  claim "Fuse_epilogue accepts an exact Workgroup cover"
    (Result.is_ok (Sched.apply_classified [ fuse ] (store 1)))

(* gh-ocannl-3150. Widen only loop bounds, never a node. None of these schedules runs. *)
let width_error op = function
  | Error (Ir.Schedule_outcome.Illegal_schedule { detail; _ }) ->
      String.equal detail ("Schedule." ^ op ^ ": trip count exceeds the integer range")
  | _ -> false

let bound_error expected = function
  | Error (Ir.Schedule_outcome.Illegal_schedule { check; _ }) -> String.equal check expected
  | _ -> false

let has_width index n = function
  | Error _ -> false
  | Ok (opt : LL.optimized) ->
      List.exists (loop_sites opt.llc) ~f:(fun site ->
          Idx.equal_symbol site.ls_index index
          &&
          match site.ls_stmt with
          | LL.For_loop { from_; to_; _ } -> eq_opt (LL.loop_trip_count from_ to_) (Some n)
          | _ -> false)

let () =
  let out = nodes "crf_schedule" and i = sym () and j = sym () in
  let store = set_at out (fixed 0) (c 1.) in
  let opt = optimize ~requests:(stored out) ~name:"crf_schedule" store in
  let apply op llc = Sched.apply_classified [ op ] { opt with LL.llc } in
  let m = Int.max_value and rounded = (1 lsl 54) + 2 in
  let pad factor upto =
    apply (Sched.Pad { axis = i; to_multiple_of = factor }) (loop ~upto i store)
  in
  claim "Pad refuses an overflowing input" (width_error "Pad" (pad 2 m));
  claim "Pad refuses an overflowing round-up" (width_error "Pad" (pad 2 (m - 1)));
  claim "Pad leaves the largest exact multiple intact" (has_width i m (pad 3 (m - 1)));
  claim "Pad refuses a rounded bound" (bound_error "pad_remainder_bound" (pad 2 rounded));
  claim "Pad rounds five up to six" (has_width i 6 (pad 2 4));
  claim "Pad keeps a dead loop dead" (has_width i 0 (pad 2 (-4)));
  let coalesce, merged = Sched.coalesce ~outer:i ~inner:j in
  let pair a b = apply coalesce (loop ~upto:a i (loop ~upto:b j store)) in
  let wide = (1 lsl 32) - 1 in
  claim "Coalesce refuses an overflowing outer width" (width_error "Coalesce" (pair m 0));
  claim "Coalesce refuses an overflowing inner width" (width_error "Coalesce" (pair 0 m));
  claim "Coalesce refuses a product wrapping to zero" (width_error "Coalesce" (pair wide wide));
  claim "Coalesce multiplies short widths" (has_width merged 6 (pair 1 2));
  claim "Coalesce keeps two dead loops dead" (has_width merged 0 (pair (-4) (-4)));
  let reduce blocks upto =
    let op, _, inner, _ = Sched.split_reduce ~axis:i ~target:out ~num_blocks:blocks in
    (inner, apply op (loop ~upto i (set_at out (fixed 0) (add (get out [| fixed 0 |]) (tick i)))))
  in
  let chunk n (inner, result) = has_width inner n result in
  claim "Split_reduce refuses an overflowing input" (width_error "Split_reduce" (snd (reduce 2 m)));
  claim "Split_reduce refuses an overflowing block product"
    (width_error "Split_reduce" (snd (reduce 2 (m - 1))));
  claim "Split_reduce divides the largest exact width" (chunk (m / 3) (reduce 3 (m - 1)));
  claim "Split_reduce refuses a rounded bound"
    (bound_error "split_reduce_remainder_bound" (snd (reduce 2 rounded)));
  claim "Split_reduce gives two blocks of three for five" (chunk 3 (reduce 2 4));
  claim "Split_reduce keeps the reduction dead" (chunk 0 (reduce 2 (-4)));
  (* This bound survives float conversion but exceeds the narrow index range. *)
  let large = Utils.settings.large_models in
  Exn.protect
    ~finally:(fun () -> Utils.settings.large_models <- large)
    ~f:(fun () ->
      Utils.settings.large_models <- false;
      let upto = 1 lsl 31 in
      claim "Pad refuses a bound outside int32" (bound_error "pad_remainder_bound" (pad 2 upto));
      claim "Split_reduce refuses a bound outside int32"
        (bound_error "split_reduce_remainder_bound" (snd (reduce 2 upto))))

let () =
  let out = nodes ~dims:[| 5 |] "crf_grid" and i = sym () in
  let grid upto = loop ~axis:LL.Grid ~upto i (set_at out (iter i) (tick i)) in
  let opt = optimize ~requests:(stored out) ~name:"crf_grid" (grid 4) in
  let module Grid = Ir.C_syntax.C_syntax (struct
    include Ir.C_syntax.Pure_C_config (struct
      let procs = [| opt.LL.llc |]
      let full_printf_support = true
    end)

    let parallel_grid_syntax = `Openmp
    let parallel_grid_chunks = 2
  end) in
  (* Logging serializes Grid loops. Keep the pool path active under a logged corpus run. *)
  let settings = Utils.settings in
  let logging = settings.debug_log_from_routines in
  let renders name upto grain =
    let _, text, _ =
      Exn.protect
        ~finally:(fun () -> settings.debug_log_from_routines <- logging)
        ~f:(fun () ->
          settings.debug_log_from_routines <- false;
          Grid.compile_proc
            (Ir.Schedule.or_decline_kernel
               (Grid.check_kernel ~name [] (sealed { opt with LL.llc = grid upto }))))
    in
    String.is_substring (Grid.doc_to_string text)
      ~substring:(Printf.sprintf "Grid rendering: 2 chunks of up to %d." grain)
  in
  claim "cc pool chunks cover the largest exact Grid"
    (renders "crf_grid_max" (Int.max_value - 1) (1 lsl 61));
  claim "cc pool chunks cover five iterations" (renders "crf_grid_small" 4 3)

(* Only the rewriter can mint the two tile roles Fold_mma recognizes. Build a small softmax(Q K^T)
   V, then change just the query bound on the resulting scan nest. *)
let () =
  let matrix = nodes ~dims:[| 8; 4 |] and square = nodes ~dims:[| 8; 8 |] in
  let q = matrix "q" and k = matrix "k" and v = matrix "v" and out = matrix "o" in
  let scores = square "scores"
  and shifted = square "shifted"
  and e = square "exp"
  and p = square "prob" in
  let max = nodes ~dims:[| 8 |] "max" and sum = nodes ~dims:[| 8 |] "sum" in
  let rows f =
    let i = sym () in
    loop_n i 8 (f (iter i))
  in
  let cols f =
    let j = sym () in
    loop_n j 4 (f (iter j))
  in
  let cells f = rows (fun i -> rows (fun j -> f [| i |] [| i; j |])) in
  let raw =
    LL.unflat_lines
      [
        zero scores;
        rows (fun i ->
            rows (fun j ->
                cols (fun d ->
                    let ij = [| i; j |] in
                    set scores ij (add (get scores ij) (mul (get q [| i; d |]) (get k [| j; d |]))))));
        rows (fun i -> set_at max i (c Float.neg_infinity));
        cells (fun i ij -> set max i (binop Ops.Max (get max i) (get scores ij)));
        cells (fun i ij -> set shifted ij (binop Ops.Sub (get scores ij) (get max i)));
        cells (fun _ ij -> set e ij (LL.apply_op (Ops.Unop Ops.Exp) [| get shifted ij |]));
        zero sum;
        cells (fun i ij -> set sum i (add (get sum i) (get e ij)));
        cells (fun i ij -> set p ij (binop Ops.Div (get e ij) (get sum i)));
        zero out;
        rows (fun i ->
            cols (fun d ->
                rows (fun j ->
                    let id = [| i; d |] in
                    set out id (add (get out id) (mul (get p [| i; j |]) (get v [| j; d |]))))));
      ]
  in
  let folded =
    Exn.protect
      ~finally:(fun () -> Ir.Online_softmax.set_block None)
      ~f:(fun () ->
        Ir.Online_softmax.set_block (Some 4);
        Ir.Online_softmax.rewrite raw)
  in
  let opt = optimize ~requests:(stored out) ~name:"crf_fold" folded in
  let query = Option.value_exn (find_loop_with_extent ~n:8 opt.llc) in
  let op, _, block = Sched.fold_mma ~query ~width:4 in
  let fold to_ =
    let llc =
      LL.unflat_lines
        (List.map (LL.flat_lines [ opt.llc ]) ~f:(function
          | LL.For_loop fc when Idx.equal_symbol fc.index query ->
              loop ~axis:fc.axis ~from_:fc.from_ ~upto:to_ query fc.body
          | stmt -> stmt))
    in
    Sched.apply_classified [ op ] { opt with llc }
  in
  claim "Fold_mma groups eight queries into two blocks" (has_width block 2 (fold 7));
  claim "Fold_mma refuses an overflowing query count" (width_error "Fold_mma" (fold Int.max_value));
  claim "Fold_mma keeps a dead query loop dead" (has_width block 0 (fold (-5)))
