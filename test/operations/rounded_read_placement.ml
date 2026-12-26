(* gh-ocannl-2809: a virtual node read under a [Round_prec] that reaches [Low_level.optimize] -- the
   form [Prefix_scan] emits for a narrow stored operand it unfolds (gh-ocannl-2730).

   A [Round_prec] holds a stored value: over arithmetic its annotation would also set the precision
   the arithmetic computes at. Inlining a virtual node under one used to die in the optimizer's last
   pass with

   Operand_precision_malformed("Round_prec rounds a read: over arithmetic ...")

   The inliner leaves the node's computation as a scope, whose local holds the value at the node's
   own precision, and the rounding converts that value -- what the materialized node's store and
   rounded load do. So the contract pinned below is executed parity: the node read rounded, left
   undecided or declared virtual, stays virtual (it is inlined, not materialized) and executes
   bitwise to a twin program with the node materialized, and to the host's arithmetic.

   Each producer tells one misplaced rounding from the right one ([~wrong], which differs from the
   right value in every cell): - leg 1, [u = v + v] with [v] a quarter of an f16 ulp off integers,
   so [u] lies off the f16 grid: an OMITTED rounding. - leg 2, [u = v - c] with [v = c + m 2^-12]
   exact in f32 and [c] integer: the difference is exact in f16, while operands narrowed to f16
   FIRST lose [m 2^-12] and give 0. - leg 3, a producer reading ITSELF rounded in a loop ([u =
   round16(u) + w]): inlined, its self-read is a read of the scope's local, under the rounding. -
   leg 4, the same self-read in straight-line code after a computed first write: [simplify] must not
   substitute the first value for the local under the rounding (it would put arithmetic there). -
   leg 5, a first write from an f64 load: substituted, the rounding would convert the f64 value
   directly, not the f32 one the node stores -- a value 2^-11 + 2^-30 above an f16 midpoint, which
   the f32 store puts ON the midpoint (rounding to even, down) and the f64 value is above (up). Its
   claims are a leg of the backends computing f64 (Metal does not). - leg 6, [3 * round32(u)] with
   [u = v + c] f32: the rounding's target is the scope's own precision, which lets [simplify]
   collapse the scope -- and it must not, under the rounding (there is no misplaced rounding to
   tell: rounding to f32 is the identity here).

   - leg 7, a node copied from a merge buffer: its scope collapses to the merge-buffer load, which
   the rounding then holds (executed in a context whose merge buffer a copy filled, and pinned
   structurally too).

   - leg 8 (gh-ocannl-2811), a node with no rounded read that SELECTS among f32 reads, [u = where(m,
   v, y)]: the producer's store rounds each read and integer leaf of a selection that narrows, so
   the inlined node holds what the store does. Executed against materialized twins: a producer
   scattered at [2 oh + wh] and read linearly (its replay writes a zero first, then the selection
   under a range guard); two readers of one cell, the full range and a fixed index whose replay
   elides an arm; a second write whose condition reads the first; an f64 leaf a fixed-index reader
   folds to (on a backend computing f64); integer leaves converted once (an int64 literal above a
   bf16 midpoint that f64 cannot see, one f16 holds as its cutoff 16384, an int32 load above a bf16
   midpoint that f32 lands on); and a virtual sum selected beside an int64 literal bf16 cannot hold.
   Executed against the backend's compute precision, gh-ocannl-1965's arithmetic: a selection with
   an arithmetic arm, reachable or under a float or integer literal condition that never takes it
   (the tree is read as written), and a virtual sum selected beside an int64 literal bf16 holds
   exactly. Pinned structurally: both f32 reads are rounded, nothing in a selection with an
   arithmetic arm, nor reads that do not narrow. *)

(* cc-fp-contract: no-contraction -- each value is a sum or difference of reads, or a read times a
   constant that feeds no sum *)

open Base
module LL = Ir.Low_level
module Ops = Ir.Ops
open Verdict.Claims

let n = 8
let half = Ops.half

(* A quarter of the f16 ulp at 1: below half an ulp at every magnitude >= 1. *)
let delta = Float.ldexp 1. (-(Ops.significand_bits half + 1))

let round_to prec tn idcs =
  LL.Round_read (LL.Read_get (tn, Ir.Indexing.Index_vec.of_array idcs), prec)

let round_read = round_to half

(* Fresh nodes, each from its own factory so that a test can mix precisions; ids from [first_id]. *)
type node = ?prec:Ops.prec -> ?dims:int array -> string -> Ir.Tnode.t

let node_maker ~first_id : node =
  let next = ref first_id in
  fun ?(prec = Ops.single) ?(dims = [| n |]) label ->
    let id = !next in
    next := id + 1;
    Ll_test.node_factory ~prec ~first_id:id ~dims () label

(* The placement caps pinned, as in [virtual_shared_loop_replay], so that the node is inlined by the
   walk this test is about rather than materialized by a heuristic cap. *)
let with_pinned_virtualize_settings f =
  Ll_test.with_virtualize_settings
    {
      (Ll_test.virtualize_settings_snapshot ()) with
      max_visits = 2;
      max_inline_reduction = 16;
      max_inline_fanin = 8;
    }
    f

(* [build ~node] makes a program over fresh nodes and returns [(u, inputs, out, llc)]: [u] is the
   node read rounded, [inputs] the seeded inputs, [out] what is read back. The materialized twin
   runs over its own nodes, so the declared-virtual leg's [u] is never materialized. *)
let backend = Context.backend_name (Lazy.force Ll_test.base_ctx)
let every_backend = Verdict.leg ~when_:true ~on:backend ()

(* Leg 5 seeds an f64 input, which only a backend computing f64 can hold. *)
let f64_leg =
  Verdict.leg ~when_:(Context.codegen_capabilities (Lazy.force Ll_test.base_ctx)).supports_f64
    ~on:backend ()

(* HIP's default [-ffast-math] implies [-fno-signed-zeros] (sum_signed_zero.ml): the sign of an
   exact zero is only pinned where signed zeros are kept (cc, Metal, CUDA, and HIP with
   [hip_fast_math=false]). *)
let signs_kept =
  not (String.equal (String.lowercase backend) "hip" && Ir.Cuda_like_config.hip_fast_math ())

let sign_leg = Verdict.leg ~when_:signs_kept ~on:"hip under its fast-math umbrella" ()

(* [?with_ctx] brackets each run with a context (leg 7's carries a merge buffer, released after the
   run). *)
let check_with_requests ?wrong ?(leg = every_backend) ?with_ctx ~label ~first_id
    ~(build : node:node -> _) ~want () =
  let run ~name ~first_id ~placement =
    let extra, u, inputs, out, llc = build ~node:(node_maker ~first_id) in
    let requests =
      extra @ Ll_test.stored out
      @ List.map inputs ~f:(fun (tn, _) -> (tn, Ir.Tnode.Materialize))
      @
      match placement with
      | `Materialized -> [ (u, Ir.Tnode.Materialize) ]
      | `Undecided -> []
      | `Declared_virtual -> Ll_test.inlined u
    in
    let run_with ?ctx () =
      with_pinned_virtualize_settings (fun () ->
          Ll_test.optimize_and_execute ?ctx ~requests ~name llc
            ~seed:(inputs @ [ (out, Ll_test.blank n) ])
            ~read:[ out ])
    in
    let o, got =
      match with_ctx with
      | None -> run_with ()
      | Some bracket -> bracket (fun ctx -> run_with ~ctx ())
    in
    (Ll_test.known_virtual o u, List.hd_exn got)
  in
  (* Runs are forced only inside an open leg's claims. *)
  let oracle = lazy (snd (run ~name:(label ^ "_mat") ~first_id ~placement:`Materialized)) in
  in_leg ~leg (label ^ ": the materialized twin equals the host's arithmetic bitwise") (fun l ->
      p_all2 l (Lazy.force oracle) want ~f:Float.equal);
  Option.iter wrong ~f:(fun wrong ->
      p_all2 (label ^ ": a misplaced rounding would differ in every cell") wrong want ~f:(fun a b ->
          Float.(a <> b)));
  List.iteri
    [ (`Undecided, "undecided"); (`Declared_virtual, "declared virtual") ]
    ~f:(fun k (placement, what) ->
      let result =
        lazy
          (run
             ~name:(label ^ "_" ^ Int.to_string k)
             ~first_id:(first_id + (10 * (k + 1)))
             ~placement)
      in
      in_leg ~leg
        (label ^ " (" ^ what ^ "): the node is inlined, not materialized")
        (fun l -> p l (fst (Lazy.force result)));
      in_leg ~leg
        (label ^ " (" ^ what ^ "): the result equals the materialized twin bitwise")
        (fun l -> p_all2 l (snd (Lazy.force result)) (Lazy.force oracle) ~f:Float.equal))

let check ?wrong ?(leg = every_backend) ?with_ctx ~label ~first_id ~build ~want () =
  check_with_requests ?wrong ~leg ?with_ctx ~label ~first_id ~want
    ~build:(fun ~node ->
      let u, inputs, out, llc = build ~node in
      ([], u, inputs, out, llc))
    ()

(* [u = f v c], then [out[i] = reader u i]. *)
let producer ~f ~reader ~v_seed ~c_seed ~(node : node) =
  let v = node "v" and c = node "c" and u = node "u" and out = node "out" in
  let k = Ll_test.sym () and i = Ll_test.sym () in
  let at tn s = Ll_test.get tn [| Ll_test.iter s |] in
  let llc =
    Ll_test.seq
      (Ll_test.loop_n k n (Ll_test.set_at u (Ll_test.iter k) (f (at v k) (at c k))))
      (Ll_test.loop_n i n (Ll_test.set_at out (Ll_test.iter i) (reader u i)))
  in
  (u, [ (v, v_seed); (c, c_seed) ], out, llc)

let whole i = Float.of_int (i + 1) *. if i % 2 = 0 then 1. else -1.
let rounded u i = round_read u [| Ll_test.iter i |]

let () =
  (* === leg 1: [u = v + v], read rounded, times 3 === *)
  let v_seed = Array.init n ~f:(fun i -> whole i +. Float.copysign delta (whole i)) in
  let zeros = Array.create ~len:n 0. in
  check ~label:"rrp_doubled" ~first_id:9900
    ~build:
      (producer
         ~f:(fun v _ -> Ll_test.add_own v v)
         ~reader:(fun u i -> Ll_test.mul_own (rounded u i) (Ll_test.c 3.))
         ~v_seed ~c_seed:zeros)
    ~want:(Array.init n ~f:(fun i -> 3. *. 2. *. whole i))
    ~wrong:(Array.init n ~f:(fun i -> 3. *. 2. *. v_seed.(i)))
    ();
  (* === leg 2: [u = v - c], read rounded beside a plain read ===

     [v - c = m 2^-12], exact in f32 and in f16; narrowed to f16 first, [v] rounds to [c] and the
     difference to 0, so the sum would be 0 plus the plain read. The plain read is walked first. *)
  let m i = Float.of_int (1 + (i % 3)) in
  let c_seed = Array.init n ~f:whole in
  let v_seed = Array.init n ~f:(fun i -> whole i +. (m i *. Float.ldexp 1. (-12))) in
  check ~label:"rrp_difference" ~first_id:9940
    ~build:
      (producer
         ~f:(fun v c -> Ll_test.binop_own Ops.Sub v c)
         ~reader:(fun u i -> Ll_test.add_own (Ll_test.get u [| Ll_test.iter i |]) (rounded u i))
         ~v_seed ~c_seed)
    ~want:(Array.init n ~f:(fun i -> 2. *. m i *. Float.ldexp 1. (-12)))
    ~wrong:(Array.init n ~f:(fun i -> m i *. Float.ldexp 1. (-12)))
    ();
  (* === leg 6: [3 * round32(u)], [u = v + c] f32: rounding to the scope's own precision === *)
  let v_seed = Array.init n ~f:(fun i -> whole i +. delta) in
  check ~label:"rrp_round_to_own" ~first_id:10100
    ~build:
      (producer
         ~f:(fun v c -> Ll_test.add_own v c)
         ~reader:(fun u i ->
           Ll_test.mul_own (round_to Ops.single u [| Ll_test.iter i |]) (Ll_test.c 3.))
         ~v_seed ~c_seed)
    ~want:(Array.init n ~f:(fun i -> 3. *. (v_seed.(i) +. c_seed.(i))))
    ()

(* === legs 3-5: a producer reading itself rounded ===

   [u[i] = first(i); then, [steps] times, u[i] = round16(u[i]) + w[i, k]], copied out. [~loop]
   repeats the update in a loop over [k] (leg 3: the self-read stays a local's read, which the loop
   retains); without it the updates are straight-line, one per [k] (legs 4-5: [simplify] meets two
   assignments to the local). *)
let self_update ~loop ~steps ~first ~x_prec ~x_seed ~w_seed ~(node : node) =
  let x = node ~prec:x_prec "x" and u = node "u" and out = node "out" in
  let w = node ~dims:[| n; steps |] "w" in
  let i = Ll_test.sym () and j = Ll_test.sym () in
  let ui = [| Ll_test.iter i |] in
  let update k =
    Ll_test.set u ui (Ll_test.add_own (round_read u ui) (Ll_test.get w [| Ll_test.iter i; k |]))
  in
  let updates =
    if loop then
      let k = Ll_test.sym () in
      Ll_test.loop_n k steps (update (Ll_test.iter k))
    else LL.unflat_lines (List.init steps ~f:(fun k -> update (Ll_test.fixed k)))
  in
  let llc =
    LL.unflat_lines
      [
        Ll_test.loop_n i n (Ll_test.seq (Ll_test.set u ui (first ~x ~ui)) updates);
        Ll_test.loop_n j n
          (Ll_test.set_at out (Ll_test.iter j) (Ll_test.get u [| Ll_test.iter j |]));
      ]
  in
  (u, [ (x, x_seed); (w, w_seed) ], out, llc)

let () =
  (* [x] and [w] lie a quarter of an f16 ulp above positive integers, so each step's rounding drops
     the previous step's [delta] and the result is [sum + delta]; unrounded, it keeps them all. *)
  let x_seed = Array.init n ~f:(fun i -> Float.of_int (i + 1) +. delta) in
  let d i k = Float.of_int (1 + ((i + k) % 3)) in
  let w_seed ~steps =
    Array.init (n * steps) ~f:(fun cell -> d (cell / steps) (cell % steps) +. delta)
  in
  let total ~steps i =
    Float.of_int (i + 1) +. List.sum (module Float) (List.init steps ~f:(d i)) ~f:Fn.id
  in
  (* === leg 3: in a loop, the first write a load === *)
  let steps = 3 in
  check ~label:"rrp_self_loop" ~first_id:9980
    ~build:
      (self_update ~loop:true ~steps
         ~first:(fun ~x ~ui -> Ll_test.get x ui)
         ~x_prec:Ops.single ~x_seed ~w_seed:(w_seed ~steps))
    ~want:(Array.init n ~f:(fun i -> total ~steps i +. delta))
    ~wrong:(Array.init n ~f:(fun i -> total ~steps i +. (Float.of_int (steps + 1) *. delta)))
    ();
  (* === leg 4: straight-line, the first write computed: [u = x + x] === *)
  let steps = 1 in
  check ~label:"rrp_self_computed" ~first_id:10020
    ~build:
      (self_update ~loop:false ~steps
         ~first:(fun ~x ~ui -> Ll_test.add_own (Ll_test.get x ui) (Ll_test.get x ui))
         ~x_prec:Ops.single ~x_seed ~w_seed:(w_seed ~steps))
    ~want:(Array.init n ~f:(fun i -> (2. *. Float.of_int (i + 1)) +. d i 0 +. delta))
    ~wrong:(Array.init n ~f:(fun i -> (2. *. Float.of_int (i + 1)) +. d i 0 +. (3. *. delta)))
    ();
  (* === leg 5: straight-line, the first write an f64 load ===

     [x = s (1 + 2^-11 + 2^-30)], [s] a signed power of two, so the f32 store holds [s (1 + 2^-11)]:
     an f16 midpoint, which rounds to even, [s]. Rounded from f64, [x] is above it: [s (1 + 2^-10)].
     [w = s], so the result is [2 s], or [s (2 + 2^-10)] if the rounding read the f64 load. *)
  let s i = Float.ldexp (if i % 2 = 0 then 1. else -1.) (i / 2) in
  let x_seed =
    Array.init n ~f:(fun i -> s i *. (1. +. Float.ldexp 1. (-11) +. Float.ldexp 1. (-30)))
  in
  check ~leg:f64_leg ~label:"rrp_self_f64" ~first_id:10060
    ~build:
      (self_update ~loop:false ~steps:1
         ~first:(fun ~x ~ui -> Ll_test.get x ui)
         ~x_prec:Ops.double ~x_seed ~w_seed:(Array.init n ~f:s))
    ~want:(Array.init n ~f:(fun i -> 2. *. s i))
    ~wrong:(Array.init n ~f:(fun i -> s i *. (2. +. Float.ldexp 1. (-10))))
    ()

(* === leg 7: a node copied from a merge buffer, read rounded in the same routine ===

   [u = merge(src)], [out = round16(u)]: [u]'s scope collapses to the merge-buffer load (an exact
   load), which the rounding then holds. Each run executes in a context whose merge buffer holds
   [src]'s values, copied there from a seeding context. [src] lies a quarter of an f16 ulp off
   integers, so an omitted rounding differs in every cell. *)
let () =
  let src =
    Ll_test.node_factory ~first_id:10140 ~dims:[| n |] ()
      ~kind:(Minted { role = Minted_device; by = Site "99:test-setup" })
      "rrp_msrc"
  in
  let src_vals = Array.init n ~f:(fun i -> whole i +. Float.copysign delta (whole i)) in
  let with_ctx f = Ll_test.with_merge_buffer_ctx ~src src_vals f in
  let build ~(node : node) =
    let u = node "mu" and out = node "mout" in
    let k = Ll_test.sym () and i = Ll_test.sym () in
    let llc =
      Ll_test.seq
        (Ll_test.loop_n k n
           (Ll_test.set_at u (Ll_test.iter k)
              (LL.Get_merge_buffer (src, Ir.Indexing.Index_vec.singleton (Ll_test.iter k)))))
        (Ll_test.loop_n i n (Ll_test.set_at out (Ll_test.iter i) (rounded u i)))
    in
    (u, [], out, llc)
  in
  check ~with_ctx ~label:"rrp_merge" ~first_id:10150 ~build ~want:(Array.init n ~f:whole)
    ~wrong:src_vals ();
  (* Before, optimizing raised [Operand_precision_malformed]: the validator admitted no merge-buffer
     load under a rounding. *)
  let _, _, out, llc = build ~node:(node_maker ~first_id:10190) in
  let o =
    with_pinned_virtualize_settings (fun () ->
        Ll_test.optimize ~materialized:[ out ] ~name:"rrp_merge_form" llc)
  in
  p "rrp_merge: the rounding holds the merge-buffer load"
    (Ll_test.count_scalar o.LL.llc ~f:(function
       | LL.Round_read (LL.Read_merge_buffer _, _) -> true
       | _ -> false)
    = 1)

(* === leg 8: [u = where(m, v, y)], [u] f16 over f32 reads, read plainly, times 3 === *)
let () =
  let mask = Array.init n ~f:(fun i -> Float.of_int (i % 2))
  and v_seed = Array.init n ~f:(fun i -> whole i +. Float.copysign delta (whole i))
  and y_seed = Array.init n ~f:(fun i -> -.whole i -. Float.copysign delta (whole i))
  and w_seed = Array.init n ~f:whole in
  let selection ~arm ~(node : node) =
    let m = node "sm" and v = node "sv" and y = node "sy" and w = node ~prec:half "sw" in
    let u = node ~prec:half "su" and out = node "sout" in
    let k = Ll_test.sym () and i = Ll_test.sym () in
    let at tn s = Ll_test.get tn [| Ll_test.iter s |] in
    let then_, else_ = arm ~v:(at v k) ~y:(at y k) ~w:(at w k) in
    let llc =
      Ll_test.seq
        (Ll_test.loop_n k n
           (Ll_test.set_at u (Ll_test.iter k) (Ll_test.where_own (at m k) then_ else_)))
        (Ll_test.loop_n i n
           (Ll_test.set_at out (Ll_test.iter i) (Ll_test.mul_own (at u i) (Ll_test.c 3.))))
    in
    (u, [ (m, mask); (v, v_seed); (y, y_seed); (w, w_seed) ], out, llc)
  in
  let f32_reads ~v ~y ~w:_ = (v, y) in
  let pick f = Array.init n ~f:(fun i -> 3. *. if i % 2 = 1 then f v_seed i else f y_seed i) in
  check ~label:"rrp_selection" ~first_id:10200 ~build:(selection ~arm:f32_reads)
    ~want:(pick (fun seed i -> Float.round_nearest seed.(i)))
    ~wrong:(pick (fun seed i -> seed.(i)))
    ();
  (* The rounded loads the inlined [u] holds. *)
  let roundings ~first_id ~arm =
    let u, _, out, llc = selection ~arm ~node:(node_maker ~first_id) in
    let o =
      with_pinned_virtualize_settings (fun () ->
          Ll_test.optimize ~requests:(Ll_test.inlined u) ~materialized:[ out ]
            ~name:"rrp_selection_form" llc)
    in
    Ll_test.count_scalar o.LL.llc ~f:(function
      | LL.Round_read (LL.Read_get _, t) -> Ops.equal_prec t half
      | _ -> false)
  in
  p "rrp_selection: both f32 arms are read rounded" (roundings ~first_id:10240 ~arm:f32_reads = 2);
  p "rrp_selection: a selection with an arithmetic arm is arithmetic (gh-ocannl-1965), not rounded"
    (roundings ~first_id:10250 ~arm:(fun ~v ~y ~w:_ -> (Ll_test.add_own v v, y)) = 0);
  p "rrp_selection: a selection of reads that do not narrow is not rounded"
    (roundings ~first_id:10260 ~arm:(fun ~v:_ ~y:_ ~w -> (w, Ll_test.c 0.)) = 0)

(* === leg 8, the arms that can be selected === *)
let () =
  let at tn s = Ll_test.get tn [| Ll_test.iter s |] in
  let times_three ~u ~out i =
    Ll_test.set_at out (Ll_test.iter i) (Ll_test.mul_own (at u i) (Ll_test.c 3.))
  in
  let v_seed = Array.init n ~f:(fun i -> whole i +. Float.copysign delta (whole i)) in
  (* [p[2 oh + wh] = where(m, v, 0)], read at [t]: the replay solves [wh] and guards the range. *)
  check ~label:"rrp_selection_scattered" ~first_id:10320
    ~build:(fun ~node ->
      let m = node "sm" and v = node "sv" and u = node ~prec:half "su" and out = node "sout" in
      let oh = Ll_test.sym () and wh = Ll_test.sym () and i = Ll_test.sym () in
      let scattered tn = Ll_test.get tn [| Ll_test.aff [ (2, oh); (1, wh) ] 0 |] in
      let llc =
        Ll_test.seq
          (Ll_test.loop_n oh (n / 2)
             (Ll_test.loop_n wh 2
                (Ll_test.set u
                   [| Ll_test.aff [ (2, oh); (1, wh) ] 0 |]
                   (Ll_test.where_own (scattered m) (scattered v) (Ll_test.c 0.)))))
          (Ll_test.loop_n i n (times_three ~u ~out i))
      in
      (u, [ (m, Array.create ~len:n 1.); (v, v_seed) ], out, llc))
    ~want:(Array.init n ~f:(fun i -> 3. *. whole i))
    ~wrong:(Array.init n ~f:(fun i -> 3. *. v_seed.(i)))
    ();
  (* [u = where(m, 2049, z)]: an integer literal, which f16 holds as 2048. *)
  check ~label:"rrp_selection_integer_literal" ~first_id:10340
    ~build:(fun ~node ->
      let m = node "im" and z = node ~prec:half "iz" in
      let u = node ~prec:half "iu" and out = node "iout" in
      let k = Ll_test.sym () and i = Ll_test.sym () in
      let llc =
        Ll_test.seq
          (Ll_test.loop_n k n
             (Ll_test.set_at u (Ll_test.iter k)
                (Ll_test.where_own (at m k) (LL.Constant_bits 2049L) (at z k))))
          (Ll_test.loop_n i n (times_three ~u ~out i))
      in
      (u, [ (m, Array.create ~len:n 1.); (z, Array.create ~len:n 0.) ], out, llc))
    ~want:(Array.create ~len:n (3. *. 2048.))
    ~wrong:(Array.create ~len:n (3. *. 2049.))
    ();
  (* [p = where(k < 4, w, v)], read over the full range and at the fixed [p[5]], whose replay elides
     the f16 arm: both readers of a cell the f32 read fills read it rounded. *)
  let w_seed = Array.init n ~f:(fun i -> Float.of_int (i + 10)) in
  check ~label:"rrp_selection_readers" ~first_id:10360
    ~build:(fun ~node ->
      let w = node ~prec:half "rw" and v = node "rv" in
      let u = node ~prec:half "ru" and out = node "rout" in
      let k = Ll_test.sym () and i = Ll_test.sym () in
      let llc =
        Ll_test.seq
          (Ll_test.loop_n k n
             (Ll_test.set_at u (Ll_test.iter k)
                (Ll_test.where_own (Ll_test.lt (Ll_test.embed k) (Ll_test.c 4.)) (at w k) (at v k))))
          (Ll_test.seq
             (Ll_test.loop_n i (n - 1) (times_three ~u ~out i))
             (Ll_test.set_at out
                (Ll_test.fixed (n - 1))
                (Ll_test.mul_own (Ll_test.get u [| Ll_test.fixed 5 |]) (Ll_test.c 3.))))
      in
      (u, [ (w, w_seed); (v, v_seed) ], out, llc))
    ~want:
      (Array.init n ~f:(fun i ->
           if i = n - 1 then 3. *. whole 5 else if i < 4 then 3. *. w_seed.(i) else 3. *. whole i))
    ();
  (* [u = where(m, v, 0)], then [u = where(t < u, 2, 3)]: the second write reads the first as the
     materialized node stores it, [1], so [1 < 1] fails and it writes 3. *)
  check ~label:"rrp_selection_recurrence" ~first_id:10380
    ~build:(fun ~node ->
      let m = node "cm" and v = node "cv" and t = node "ct" in
      let u = node ~prec:half "cu" and out = node "cout" in
      let k = Ll_test.sym () and i = Ll_test.sym () in
      let uk = [| Ll_test.iter k |] in
      let llc =
        Ll_test.seq
          (Ll_test.loop_n k n
             (Ll_test.seq
                (Ll_test.set u uk (Ll_test.where_own (at m k) (at v k) (Ll_test.c 0.)))
                (Ll_test.set u uk
                   (Ll_test.where_own
                      (Ll_test.binop_own Ops.Cmplt (at t k) (Ll_test.get u uk))
                      (Ll_test.c 2.) (Ll_test.c 3.)))))
          (Ll_test.loop_n i n (times_three ~u ~out i))
      in
      ( u,
        [
          (m, Array.create ~len:n 1.);
          (v, Array.create ~len:n (1. +. delta));
          (t, Array.create ~len:n 1.);
        ],
        out,
        llc ))
    ~want:(Array.create ~len:n 9.) ~wrong:(Array.create ~len:n 6.) ();
  (* [p = where(k < 4, v, 0)], [v] f64 above an f16 tie that f32 lands on: read over the full range
     and at the fixed [p[0]], whose replay folds the selection to the load. Rounded once, directly,
     in every placement and by both readers. *)
  let x = 1. +. Float.ldexp 1. (-11) +. Float.ldexp 1. (-40) in
  check ~leg:f64_leg ~label:"rrp_selection_f64" ~first_id:10400
    ~build:(fun ~node ->
      let v = node ~prec:Ops.double "fv" and u = node ~prec:half "fu" and out = node "fout" in
      let k = Ll_test.sym () and i = Ll_test.sym () in
      let llc =
        Ll_test.seq
          (Ll_test.loop_n k n
             (Ll_test.set_at u (Ll_test.iter k)
                (Ll_test.where_own
                   (Ll_test.lt (Ll_test.embed k) (Ll_test.c 4.))
                   (at v k) (Ll_test.c 0.))))
          (Ll_test.seq
             (Ll_test.loop_n i (n - 1) (times_three ~u ~out i))
             (Ll_test.set_at out
                (Ll_test.fixed (n - 1))
                (Ll_test.mul_own (Ll_test.get u [| Ll_test.fixed 0 |]) (Ll_test.c 3.))))
      in
      (u, [ (v, Array.create ~len:n x) ], out, llc))
    ~want:
      (Array.init n ~f:(fun i ->
           if i < 4 || i = n - 1 then 3. *. (1. +. Float.ldexp 1. (-10)) else 0.))
    ();
  (* [u_bf16 = where(m, 2^62 + 2^54 + 1, z)]: one above a bf16 midpoint, which f64 cannot hold, so
     only the int64 conversion rounds it up. *)
  let big = Int64.(shift_left 1L 62 + shift_left 1L 54 + 1L) in
  let big_rounded = Float.(ldexp 1. 62 + ldexp 1. 55) in
  check ~label:"rrp_selection_int64_midpoint" ~first_id:10420
    ~build:(fun ~node ->
      let m = node "bm" and z = node ~prec:Ops.bfloat16 "bz" in
      let u = node ~prec:Ops.bfloat16 "bu" and out = node "bout" in
      let k = Ll_test.sym () and i = Ll_test.sym () in
      let llc =
        Ll_test.seq
          (Ll_test.loop_n k n
             (Ll_test.set_at u (Ll_test.iter k)
                (Ll_test.where_own (at m k) (LL.Constant_bits big) (at z k))))
          (Ll_test.loop_n i n (times_three ~u ~out i))
      in
      (u, [ (m, Array.create ~len:n 1.); (z, Array.create ~len:n 0.) ], out, llc))
    ~want:(Array.create ~len:n (3. *. big_rounded))
    ~wrong:(Array.create ~len:n (3. *. Float.ldexp 1. 62))
    ();
  (* [u = where(m, 16385, z)]: f16 holds it as 16384, the default constant cutoff, which a rounded
     [Constant] would be refused at. *)
  check ~label:"rrp_selection_integer_cutoff" ~first_id:10440
    ~build:(fun ~node ->
      let m = node "cm2" and z = node ~prec:half "cz2" in
      let u = node ~prec:half "cu2" and out = node "cout2" in
      let k = Ll_test.sym () and i = Ll_test.sym () in
      let llc =
        Ll_test.seq
          (Ll_test.loop_n k n
             (Ll_test.set_at u (Ll_test.iter k)
                (Ll_test.where_own (at m k) (LL.Constant_bits 16385L) (at z k))))
          (Ll_test.loop_n i n (times_three ~u ~out i))
      in
      (u, [ (m, Array.create ~len:n 1.); (z, Array.create ~len:n 0.) ], out, llc))
    ~want:(Array.create ~len:n (3. *. 16384.))
    ~wrong:(Array.create ~len:n (3. *. 16385.))
    ();
  (* [u_bf16 = where(m, i, 0)], [i] int32 holding [2^24 + 2^16 + 1]: one above a bf16 midpoint.
     Through f32 it lands on that midpoint and rounds to even, [2^24]; converted once it rounds
     up. *)
  let i32 = Float.(ldexp 1. 24 + ldexp 1. 16 + 1.) in
  check ~label:"rrp_selection_int32_midpoint" ~first_id:10460
    ~build:(fun ~node ->
      let m = node "jm" and j = node ~prec:Ops.int32 "ji" in
      let u = node ~prec:Ops.bfloat16 "ju" and out = node "jout" in
      let k = Ll_test.sym () and i = Ll_test.sym () in
      let llc =
        Ll_test.seq
          (Ll_test.loop_n k n
             (Ll_test.set_at u (Ll_test.iter k)
                (Ll_test.where_own (at m k) (at j k) (Ll_test.c 0.))))
          (Ll_test.loop_n i n (times_three ~u ~out i))
      in
      (u, [ (m, Array.create ~len:n 1.); (j, Array.create ~len:n i32) ], out, llc))
    ~want:(Array.create ~len:n (3. *. Float.(ldexp 1. 24 + ldexp 1. 17)))
    ~wrong:(Array.create ~len:n (3. *. Float.ldexp 1. 24))
    ();
  (* A selection with an arm computing anything is arithmetic (gh-ocannl-1965), whatever condition
     reaches the arm: the tree is read as written. Executed virtual, [u] holds the value it selects
     as the backend computes [prec] -- [selected] where that is wider, [rounded] where it is not. *)
  let arithmetic_control ~label ~first_id ~prec ~build ~selected ~rounded =
    let wider =
      not
        (Ops.equal_prec
           ((Context.codegen_capabilities (Lazy.force Ll_test.base_ctx)).compute_prec prec)
           prec)
    in
    let extra, u, inputs, out, llc = build ~node:(node_maker ~first_id) in
    let _, got =
      with_pinned_virtualize_settings (fun () ->
          Ll_test.optimize_and_execute
            ~requests:(extra @ Ll_test.inlined u @ Ll_test.stored out)
            ~materialized:(List.map inputs ~f:fst) ~name:label llc
            ~seed:(inputs @ [ (out, Ll_test.blank n) ])
            ~read:[ out ])
    in
    p_all2
      (label ^ ": the virtual node holds the selected value as the backend computes it")
      (List.hd_exn got)
      (Array.init n ~f:(fun i -> 3. *. if wider then selected i else rounded i))
      ~f:Float.equal
  in
  (* [u = where(m, v + v, y)], the mask selecting [y]. *)
  arithmetic_control ~label:"rrp_selection_arithmetic" ~first_id:10480 ~prec:half
    ~build:(fun ~node ->
      let m = node "am" and v = node "av" and y = node "ay" in
      let u = node ~prec:half "au" and out = node "aout" in
      let k = Ll_test.sym () and i = Ll_test.sym () in
      let llc =
        Ll_test.seq
          (Ll_test.loop_n k n
             (Ll_test.set_at u (Ll_test.iter k)
                (Ll_test.where_own (at m k) (Ll_test.add_own (at v k) (at v k)) (at y k))))
          (Ll_test.loop_n i n (times_three ~u ~out i))
      in
      ([], u, [ (m, Array.create ~len:n 0.); (v, v_seed); (y, v_seed) ], out, llc))
    ~selected:(fun i -> v_seed.(i))
    ~rounded:whole;
  (* [u = where(m, v, where(c, z, a + b))], the mask selecting [v], under a float and an integer
     literal [c] that never takes the sum. *)
  List.iteri
    [
      ("rrp_selection_literal_condition", LL.Constant 1.);
      ("rrp_selection_integer_condition", LL.Constant_bits 1L);
    ]
    ~f:(fun j (label, c) ->
      arithmetic_control ~label
        ~first_id:(10500 + (20 * j))
        ~prec:half
        ~build:(fun ~node ->
          let m = node "lm" and v = node "lv" and z = node ~prec:half "lz" in
          let a = node ~prec:half "la" and b = node ~prec:half "lb" in
          let u = node ~prec:half "lu" and out = node "lout" in
          let k = Ll_test.sym () and i = Ll_test.sym () in
          let inner = Ll_test.where_own c (at z k) (Ll_test.add_own (at a k) (at b k)) in
          let llc =
            Ll_test.seq
              (Ll_test.loop_n k n
                 (Ll_test.set_at u (Ll_test.iter k) (Ll_test.where_own (at m k) (at v k) inner)))
              (Ll_test.loop_n i n (times_three ~u ~out i))
          in
          ( [],
            u,
            [
              (m, Array.create ~len:n 1.);
              (v, v_seed);
              (z, Array.create ~len:n 0.);
              (a, Array.create ~len:n 1.);
              (b, Array.create ~len:n 0.5);
            ],
            out,
            llc ))
        ~selected:(fun i -> v_seed.(i))
        ~rounded:whole);
  (* [u_bf16 = where(m, b, s)], the mask selecting [s], a virtual bf16 sum holding [1 + 2^-9] where
     the backend computes wider. Whether the selection rounds turns on whether bf16 holds the int64
     literal [b]: [2^53 + 1] it does not (f64 does not either), so [s] rounds, as the store rounds
     it; [2^54] it does, so nothing narrows and [s] stays virtual arithmetic. *)
  let e9 = Float.ldexp 1. (-9) in
  let sibling ~b ~(node : node) =
    let m = node "gm" and a = node ~prec:Ops.bfloat16 "ga" and e = node ~prec:Ops.bfloat16 "ge" in
    let s = node ~prec:Ops.bfloat16 "gs" and u = node ~prec:Ops.bfloat16 "gu" in
    let out = node "gout" in
    let k = Ll_test.sym () and j = Ll_test.sym () and i = Ll_test.sym () in
    let llc =
      Ll_test.seq
        (Ll_test.loop_n j n (Ll_test.set_at s (Ll_test.iter j) (Ll_test.add_own (at a j) (at e j))))
        (Ll_test.seq
           (Ll_test.loop_n k n
              (Ll_test.set_at u (Ll_test.iter k)
                 (Ll_test.where_own (at m k) (LL.Constant_bits b) (at s k))))
           (Ll_test.loop_n i n (times_three ~u ~out i)))
    in
    ( Ll_test.inlined s,
      u,
      [ (m, Array.create ~len:n 0.); (a, Array.create ~len:n 1.); (e, Array.create ~len:n e9) ],
      out,
      llc )
  in
  check_with_requests ~label:"rrp_selection_inexact_integer_sibling" ~first_id:10560
    ~build:(sibling ~b:Int64.(shift_left 1L 53 + 1L))
    ~want:(Array.create ~len:n 3.)
    ~wrong:(Array.create ~len:n (3. *. (1. +. e9)))
    ();
  arithmetic_control ~label:"rrp_selection_exact_integer_sibling" ~first_id:10580 ~prec:Ops.bfloat16
    ~build:(sibling ~b:(Int64.shift_left 1L 54))
    ~selected:(fun _ -> 1. +. e9)
    ~rounded:(fun _ -> 1.)

(* === leg 9 (gh-ocannl-2871): nested rounding preserves each intermediate precision ===

   [v = s * (1 + 2^-8 + 2^-13)] in f32, with [s] a signed power of two. Narrowing to f16 first
   rounds down to [s * (1 + 2^-8)], an exact bf16 midpoint that rounds to even ([s]). Narrowing
   directly from f32 to bf16 sees the bit past the midpoint and rounds up to [s * (1 + 2^-7)]. *)
let () =
  let s i = Float.ldexp (if i % 2 = 0 then 1. else -1.) (i / 2) in
  let v_seed =
    Array.init n ~f:(fun i -> s i *. (1. +. Float.ldexp 1. (-8) +. Float.ldexp 1. (-13)))
  in
  let want = Array.init n ~f:s in
  let wrong = Array.init n ~f:(fun i -> s i *. (1. +. Float.ldexp 1. (-7))) in
  p_all2 "rrp_nested_round: direct f32->bf16 would differ in every cell" wrong want ~f:(fun a b ->
      Float.(a <> b));
  (* Nested [Round_read (Read_round (Read_get v, half), bfloat16)] in one expression. *)
  let nested_node = node_maker ~first_id:10600 in
  let v1 = nested_node "nv" and out1 = nested_node "nout" in
  let i1 = Ll_test.sym () in
  let llc_nested =
    Ll_test.loop_n i1 n
      (Ll_test.set_at out1 (Ll_test.iter i1)
         (LL.Round_read
            ( LL.Read_round
                (LL.Read_get (v1, Ir.Indexing.Index_vec.singleton (Ll_test.iter i1)), half),
              Ops.bfloat16 )))
  in
  let opt_nested, got_nested =
    with_pinned_virtualize_settings (fun () ->
        Ll_test.optimize_and_execute ~requests:(Ll_test.stored out1) ~materialized:[ v1 ]
          ~name:"rrp_nested_round" llc_nested
          ~seed:[ (v1, v_seed); (out1, Ll_test.blank n) ]
          ~read:[ out1 ])
  in
  (* Explicitly materialized two-step twin: [mid_f16 = v; mid_bf16 = mid_f16; out = mid_bf16]. *)
  let twin_node = node_maker ~first_id:10620 in
  let v2 = twin_node "tv"
  and mid_f16 = twin_node ~prec:half "tmid_f16"
  and mid_bf16 = twin_node ~prec:Ops.bfloat16 "tmid_bf16"
  and out2 = twin_node "tout" in
  let k1 = Ll_test.sym () and k2 = Ll_test.sym () and k3 = Ll_test.sym () in
  let llc_twin =
    LL.unflat_lines
      [
        Ll_test.loop_n k1 n
          (Ll_test.set_at mid_f16 (Ll_test.iter k1) (Ll_test.get v2 [| Ll_test.iter k1 |]));
        Ll_test.loop_n k2 n
          (Ll_test.set_at mid_bf16 (Ll_test.iter k2) (Ll_test.get mid_f16 [| Ll_test.iter k2 |]));
        Ll_test.loop_n k3 n
          (Ll_test.set_at out2 (Ll_test.iter k3) (Ll_test.get mid_bf16 [| Ll_test.iter k3 |]));
      ]
  in
  let _, got_twin =
    with_pinned_virtualize_settings (fun () ->
        Ll_test.optimize_and_execute ~requests:(Ll_test.stored out2)
          ~materialized:[ v2; mid_f16; mid_bf16 ] ~name:"rrp_nested_round_twin" llc_twin
          ~seed:[ (v2, v_seed); (out2, Ll_test.blank n) ]
          ~read:[ out2 ])
  in
  p "rrp_nested_round: nested Round_read survives optimization"
    (Ll_test.count_scalar opt_nested.LL.llc ~f:(function
       | LL.Round_read (LL.Read_round (LL.Read_get _, p1), p2) ->
           Ops.equal_prec p1 half && Ops.equal_prec p2 Ops.bfloat16
       | _ -> false)
    = 1);
  p_all2 "rrp_nested_round: materialized two-step twin matches host arithmetic bitwise"
    (List.hd_exn got_twin) want ~f:Float.equal;
  p_all2 "rrp_nested_round: nested Round_read matches materialized two-step twin bitwise"
    (List.hd_exn got_nested) (List.hd_exn got_twin) ~f:Float.equal

(* === leg 10 (gh-ocannl-2871): virtual one-hot lookup selected into a narrower node ===

   [lookup[i] = sum_k where(k == ids[i], tbl[k], 0)] is virtual f32, selected into an f16 node [u[i]
   = where(m[i], lookup[i], 0)]. [round_selected_reads] puts [Round_read (..., half)] over [lookup],
   [virtual_llc] inlines [lookup] as a [Read_local_scope], and [rewrite_one_hot_reductions] replaces
   the vocabulary loop with a guarded [Get_dynamic] inside that scope's body (because the guarded
   [Where] is not a [read]). *)
let () =
  let vocab = 4 in
  let tbl_seed = Array.init vocab ~f:(fun v -> whole v +. Float.copysign delta (whole v)) in
  (* Include both in-bounds IDs (0..3) and OOB IDs (-1, vocab) so the index guard is live. *)
  let ids_seed = [| 0.; 1.; 2.; 3.; Float.of_int vocab; -1.; 2.; 1. |] in
  let mask_seed = [| 1.; 1.; 1.; 1.; 1.; 1.; 0.; 1. |] in
  let build ~(node : node) =
    let tbl = node ~dims:[| vocab |] "oh_tbl"
    and ids = node ~prec:Ops.int32 "oh_ids"
    and m = node "oh_m"
    and lookup = node "oh_lookup"
    and u = node ~prec:half "oh_u"
    and out = node "oh_out" in
    let i1 = Ll_test.sym ()
    and k = Ll_test.sym ()
    and i2 = Ll_test.sym ()
    and i3 = Ll_test.sym () in
    let contribution =
      LL.Ternop
        ( Ops.Where,
          ( LL.Binop
              ( Ops.Cmpeq,
                (LL.Embed_index (Ll_test.iter k), Ops.int32),
                (Ll_test.get ids [| Ll_test.iter i1 |], Ops.int32) ),
            Ops.int32 ),
          (Ll_test.get tbl [| Ll_test.iter k |], Ops.single),
          (LL.Constant 0., Ops.single) )
    in
    let llc =
      LL.unflat_lines
        [
          LL.Zero_out lookup;
          Ll_test.loop_n i1 n
            (Ll_test.loop_n k vocab
               (Ll_test.set_at lookup (Ll_test.iter i1)
                  (Ll_test.add_own (Ll_test.get lookup [| Ll_test.iter i1 |]) contribution)));
          Ll_test.loop_n i2 n
            (Ll_test.set_at u (Ll_test.iter i2)
               (Ll_test.where_own
                  (Ll_test.get m [| Ll_test.iter i2 |])
                  (Ll_test.get lookup [| Ll_test.iter i2 |])
                  (Ll_test.c 0.)));
          Ll_test.loop_n i3 n
            (Ll_test.set_at out (Ll_test.iter i3)
               (Ll_test.mul_own (Ll_test.get u [| Ll_test.iter i3 |]) (Ll_test.c 3.)));
        ]
    in
    (u, lookup, [ (tbl, tbl_seed); (ids, ids_seed); (m, mask_seed) ], out, llc)
  in
  let want =
    Array.init n ~f:(fun i ->
        let id = Int.of_float ids_seed.(i) in
        if Float.(mask_seed.(i) = 0.) || id < 0 || id >= vocab then 0. else 3. *. whole id)
  in
  (* Materialized-lookup reference: neither [lookup] nor [u] is virtual. *)
  let mat_u, mat_lookup, mat_inputs, mat_out, mat_llc = build ~node:(node_maker ~first_id:10640) in
  let _, got_mat_lookup =
    with_pinned_virtualize_settings (fun () ->
        Ll_test.optimize_and_execute ~requests:(Ll_test.stored mat_out)
          ~materialized:(mat_u :: mat_lookup :: List.map mat_inputs ~f:fst)
          ~name:"rrp_one_hot_selected_mat_lookup" mat_llc
          ~seed:(mat_inputs @ [ (mat_out, Ll_test.blank n) ])
          ~read:[ mat_out ])
  in
  p_all2 "rrp_one_hot_selected: materialized lookup+u twin matches host arithmetic bitwise"
    (List.hd_exn got_mat_lookup) want ~f:Float.equal;
  check_with_requests ~label:"rrp_one_hot_selected" ~first_id:10660
    ~build:(fun ~node ->
      let u, lookup, inputs, out, llc = build ~node in
      (Ll_test.inlined lookup, u, inputs, out, llc))
    ~want ();
  let u, lookup, inputs, out, llc = build ~node:(node_maker ~first_id:10700) in
  let opt =
    with_pinned_virtualize_settings (fun () ->
        Ll_test.optimize
          ~requests:(Ll_test.inlined lookup @ Ll_test.inlined u)
          ~materialized:(out :: List.map inputs ~f:fst) ~name:"rrp_one_hot_selected_form" llc)
  in
  let vocab_loops = ref 0 and gathers = ref 0 in
  Ll_test.walk opt.LL.llc
    ~on_stmt:(function
      | LL.For_loop { from_ = 0; to_; body; _ } when to_ = vocab - 1 ->
          let has_cmpeq = ref false in
          Ll_test.walk body ~on_scalar:(function
            | LL.Binop (Ops.Cmpeq, _, _) -> has_cmpeq := true
            | _ -> ());
          if !has_cmpeq then Int.incr vocab_loops
      | _ -> ())
    ~on_scalar:(function LL.Get_dynamic _ -> Int.incr gathers | _ -> ());
  p "rrp_one_hot_selected: vocabulary loop is rewritten to a guarded Get_dynamic"
    (!vocab_loops = 0 && !gathers >= 1)

(* === leg 11 (gh-ocannl-2871): rounded one-hot gather preserves accumulator residency regardless of
   proven bounds ===

   A virtual f16 one-hot reduction over an f32 table holding [s * (1 + 2^-8 + 2^-13)] read under
   [Round_read (..., bf16)]: proving index bounds discharges the [Where] guard into a bare
   [Get_dynamic], which must NOT switch the scope from [accum_prec] to f16 storage precision. *)
let () =
  let s i = Float.ldexp (if i % 2 = 0 then 1. else -1.) (i / 2) in
  let tbl_seed =
    Array.init n ~f:(fun i -> s i *. (1. +. Float.ldexp 1. (-8) +. Float.ldexp 1. (-13)))
  in
  let ids_seed = Array.init n ~f:Float.of_int in
  let caps = Context.codegen_capabilities (Lazy.force Ll_test.base_ctx) in
  let accum_wider = not (Ops.equal_prec (caps.accum_prec half) half) in
  let want =
    Array.init n ~f:(fun i -> if accum_wider then s i *. (1. +. Float.ldexp 1. (-7)) else s i)
  in
  let run_one_hot ~label ~first_id ~bounded =
    let node = node_maker ~first_id in
    let tbl = node "ohb_tbl"
    and ids = node ~prec:Ops.int32 "ohb_ids"
    and lookup = node ~prec:half "ohb_lookup"
    and out = node "ohb_out" in
    let i1 = Ll_test.sym () and k = Ll_test.sym () and i2 = Ll_test.sym () in
    let idx_expr =
      if bounded then (LL.Embed_index (Ll_test.iter i1), Ops.int32)
      else (Ll_test.get ids [| Ll_test.iter i1 |], Ops.int32)
    in
    let contribution =
      LL.Ternop
        ( Ops.Where,
          (LL.Binop (Ops.Cmpeq, (LL.Embed_index (Ll_test.iter k), Ops.int32), idx_expr), Ops.int32),
          (Ll_test.get tbl [| Ll_test.iter k |], Ops.single),
          (LL.Constant 0., Ops.single) )
    in
    let llc =
      LL.unflat_lines
        [
          LL.Zero_out lookup;
          Ll_test.loop_n i1 n
            (Ll_test.loop_n k n
               (Ll_test.set_at lookup (Ll_test.iter i1)
                  (Ll_test.add_own (Ll_test.get lookup [| Ll_test.iter i1 |]) contribution)));
          Ll_test.loop_n i2 n
            (Ll_test.set_at out (Ll_test.iter i2)
               (round_to Ops.bfloat16 lookup [| Ll_test.iter i2 |]));
        ]
    in
    let materialized = if bounded then [ tbl ] else [ tbl; ids ] in
    let seed =
      if bounded then [ (tbl, tbl_seed); (out, Ll_test.blank n) ]
      else [ (tbl, tbl_seed); (ids, ids_seed); (out, Ll_test.blank n) ]
    in
    let opt, got =
      with_pinned_virtualize_settings (fun () ->
          Ll_test.optimize_and_execute
            ~requests:(Ll_test.inlined lookup @ Ll_test.stored out)
            ~materialized ~name:label llc ~seed ~read:[ out ])
    in
    let vocab_loops = ref 0 and gathers = ref 0 and wheres = ref 0 in
    Ll_test.walk opt.LL.llc
      ~on_stmt:(function
        | LL.For_loop { from_ = 0; to_; body; _ } when to_ = n - 1 ->
            let has_cmpeq = ref false in
            Ll_test.walk body ~on_scalar:(function
              | LL.Binop (Ops.Cmpeq, _, _) -> has_cmpeq := true
              | _ -> ());
            if !has_cmpeq then Int.incr vocab_loops
        | _ -> ())
      ~on_scalar:(function
        | LL.Get_dynamic _ -> Int.incr gathers
        | LL.Ternop (Ops.Where, _, _, _) -> Int.incr wheres
        | _ -> ());
    (List.hd_exn got, !vocab_loops, !gathers, !wheres)
  in
  let got_bounded, loops_b, gathers_b, wheres_b =
    run_one_hot ~label:"rrp_one_hot_bounds_proved" ~first_id:10740 ~bounded:true
  in
  let got_unbounded, loops_u, gathers_u, wheres_u =
    run_one_hot ~label:"rrp_one_hot_bounds_unproved" ~first_id:10760 ~bounded:false
  in
  p "rrp_one_hot_bounds: proved bounds discharge the guard into a bare Get_dynamic"
    (loops_b = 0 && gathers_b = 1 && wheres_b = 0);
  p "rrp_one_hot_bounds: unproved bounds keep the Where guard around Get_dynamic"
    (loops_u = 0 && gathers_u = 1 && wheres_u = 1);
  p_all2 "rrp_one_hot_bounds: proved and unproved bounds agree bitwise" got_bounded got_unbounded
    ~f:Float.equal;
  p_all2 "rrp_one_hot_bounds: both match the backend's accumulator precision bitwise" got_bounded
    want ~f:Float.equal;
  (* Signed-zero parity by bits: f32 one-hot lookup over an f32 table containing [-0.0] under
     [Round_read (..., bf16)]. Materialized, bounded virtual, and unbounded virtual reductions must
     all compute [+0.0 + (-0.0) = +0.0] (sign bit 0), never preserving [-0.0]. *)
  let same_bits a b = Int64.equal (Int64.bits_of_float a) (Int64.bits_of_float b) in
  let neg_zero_tbl = Array.init n ~f:(fun i -> if i % 2 = 0 then -0.0 else Float.of_int (i + 1)) in
  let pos_zero_want = Array.init n ~f:(fun i -> if i % 2 = 0 then 0.0 else Float.of_int (i + 1)) in
  let run_signed_zero ~label ~first_id ~virtual_lookup ~bounded =
    let node = node_maker ~first_id in
    let tbl = node "ohz_tbl"
    and ids = node ~prec:Ops.int32 "ohz_ids"
    and lookup = node "ohz_lookup"
    and out = node "ohz_out" in
    let i1 = Ll_test.sym () and k = Ll_test.sym () and i2 = Ll_test.sym () in
    let idx_expr =
      if bounded then (LL.Embed_index (Ll_test.iter i1), Ops.int32)
      else (Ll_test.get ids [| Ll_test.iter i1 |], Ops.int32)
    in
    let contribution =
      LL.Ternop
        ( Ops.Where,
          (LL.Binop (Ops.Cmpeq, (LL.Embed_index (Ll_test.iter k), Ops.int32), idx_expr), Ops.int32),
          (Ll_test.get tbl [| Ll_test.iter k |], Ops.single),
          (LL.Constant 0., Ops.single) )
    in
    let llc =
      LL.unflat_lines
        [
          LL.Zero_out lookup;
          Ll_test.loop_n i1 n
            (Ll_test.loop_n k n
               (Ll_test.set_at lookup (Ll_test.iter i1)
                  (Ll_test.add_own (Ll_test.get lookup [| Ll_test.iter i1 |]) contribution)));
          Ll_test.loop_n i2 n
            (Ll_test.set_at out (Ll_test.iter i2)
               (round_to Ops.bfloat16 lookup [| Ll_test.iter i2 |]));
        ]
    in
    let materialized =
      (if virtual_lookup then [] else [ lookup ]) @ if bounded then [ tbl ] else [ tbl; ids ]
    in
    let seed =
      if bounded then [ (tbl, neg_zero_tbl); (out, Ll_test.blank n) ]
      else [ (tbl, neg_zero_tbl); (ids, ids_seed); (out, Ll_test.blank n) ]
    in
    let _, got =
      with_pinned_virtualize_settings (fun () ->
          Ll_test.optimize_and_execute
            ~requests:(Ll_test.stored out @ if virtual_lookup then Ll_test.inlined lookup else [])
            ~materialized ~name:label llc ~seed ~read:[ out ])
    in
    List.hd_exn got
  in
  let got_sz_mat =
    run_signed_zero ~label:"rrp_one_hot_sz_mat" ~first_id:10780 ~virtual_lookup:false ~bounded:true
  in
  let got_sz_bounded =
    run_signed_zero ~label:"rrp_one_hot_sz_bounded" ~first_id:10800 ~virtual_lookup:true
      ~bounded:true
  in
  let got_sz_unbounded =
    run_signed_zero ~label:"rrp_one_hot_sz_unbounded" ~first_id:10820 ~virtual_lookup:true
      ~bounded:false
  in
  in_leg ~leg:sign_leg
    "rrp_one_hot_signed_zero: materialized reduction turns -0.0 into +0.0 (by bits)" (fun l ->
      p_all2 l got_sz_mat pos_zero_want ~f:same_bits);
  p_all2 "rrp_one_hot_signed_zero: bounded virtual matches materialized reduction by bits"
    got_sz_bounded got_sz_mat ~f:same_bits;
  p_all2 "rrp_one_hot_signed_zero: unbounded virtual matches materialized reduction by bits"
    got_sz_unbounded got_sz_mat ~f:same_bits;
  (* Sibling-reader control: a [Read_local_scope] holding a bounded one-hot reduction paired with a
     sibling [Get_local id] in the same expression must retain its binder after
     [rewrite_one_hot_reductions] so [validate_local_binders] passes. *)
  let sib_node = node_maker ~first_id:10840 in
  let sib_tbl = sib_node "ohs_tbl"
  and sib_acc = sib_node "ohs_acc"
  and sib_out = sib_node "ohs_out" in
  let sib_id = LL.get_scope sib_acc in
  let si = Ll_test.sym () and sk = Ll_test.sym () in
  let sib_contrib =
    LL.Ternop
      ( Ops.Where,
        ( LL.Binop
            ( Ops.Cmpeq,
              (LL.Embed_index (Ll_test.iter sk), Ops.int32),
              (LL.Embed_index (Ll_test.iter si), Ops.int32) ),
          Ops.int32 ),
        (Ll_test.get sib_tbl [| Ll_test.iter sk |], Ops.single),
        (LL.Constant 0., Ops.single) )
  in
  let sib_scope_body =
    LL.Seq
      ( LL.Set_local (sib_id, LL.Constant 0.),
        Ll_test.loop_n sk n
          (LL.Set_local (sib_id, Ll_test.add_own (LL.Get_local sib_id) sib_contrib)) )
  in
  let sib_llc =
    Ll_test.loop_n si n
      (Ll_test.set_at sib_out (Ll_test.iter si)
         (Ll_test.add_own
            (LL.Round_read
               ( LL.Read_local_scope
                   {
                     id = sib_id;
                     body = sib_scope_body;
                     orig_indices = Ir.Indexing.Index_vec.singleton (Ll_test.iter si);
                     mint = LL.Inlined_computation;
                   },
                 Ops.bfloat16 ))
            (LL.Get_local sib_id)))
  in
  let sib_rewritten = LL.rewrite_one_hot_reductions sib_llc in
  let sib_gathers =
    Ll_test.count_scalar sib_rewritten ~f:(function LL.Get_dynamic _ -> true | _ -> false)
  in
  p "rrp_one_hot_sibling_reader: bounded one-hot under Read_local_scope rewrites to Get_dynamic"
    (sib_gathers = 1);
  p "rrp_one_hot_sibling_reader: Read_local_scope keeps its binder for sibling Get_local"
    (Option.is_none (LL.unbound_local_violation sib_rewritten))
