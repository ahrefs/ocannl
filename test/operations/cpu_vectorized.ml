(* cc-fp-contract: no-contraction -- each cast leg holds a sum or a product and never both, so no
   multiply-add forms, and the mul-add legs compare within a tolerance *)

(* Explicit SIMD rendering of [Vectorized] loops (gh-ocannl-164 follow-up,
   archive/docs/proposals/watch-ocannl-README-md-347818d3.md): executed parity of vector-rendered
   kernels against their serial twins, plus structural checks on the generated source.

   Covered here: - A plain [Retype ~ty:Vectorized] of the innermost loop of an elementwise mul-add
   kernel, with an extent that is not a lane multiple (517), so the serial remainder loop executes.
   - [Split] then [Retype] of the inner loop: the store/load index vectors carry an [Affine] last
   component (factor * outer + inner), exercising the coefficient-1 contiguity rule.

   On GPU backends (gh-ocannl-463) eligible loops render as 128-bit packed loads/stores
   ([reinterpret_cast] of the aligned pack structs, llm.c's Packed128) instead of vector extensions.
   The 517-column case is ineligible there — a 517-wide last dimension breaks the lane-alignment
   guarantee — and renders serially, while the split 512-column case is eligible (the [Affine]
   coefficient and last dimension 512 are both lane multiples). Every printed boolean holds on every
   backend and at every vector width. *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
module LL = Ir.Low_level
module Sched = Ir.Schedule
module Asgns = Ir.Assignments

let () = Utils.settings.output_debug_files_in_build_directory <- true

open Verdict.Claims

let approx_tol _ = 1e-4
let backend_name = String.lowercase (Utils.get_global_arg ~arg_name:"backend" ~default:"")
let on_cpu = Ir.Backend_intf.renders_on_host_pool (Context.backend_facts_of_name backend_name)

module Generated = Test_utils.Generated

let () = Generated.init ~backend_name

(* The vector width is a per-machine fact (16 NEON, 32 AVX2, 64 AVX-512), so the split factor of the
   second leg is derived from it rather than spelled: a factor below one vector leaves the retyped
   inner loop unable to fill a single vector, and the leg would then assert the absence of the
   rendering it exists to exercise. GPU backends report 0 here and keep the factor at 8 — one packed
   128-bit load is 4 f32 lanes, and 8 is what their eligibility rule was written against. *)
let simd_vector_bytes =
  (Context.hardware_limits (Context.auto ())).Ir.Backend_intf.simd_vector.bytes

let split_factor = max 8 (simd_vector_bytes / Ir.Ops.prec_in_bytes Ir.Ops.single)

let named name (comp : Asgns.comp) : Asgns.comp =
  { comp with asgns = Asgns.Block_comment (name, comp.asgns) }

(* The innermost loop of the first top-level nest. *)
let rec innermost_loop (llc : LL.t) : Ir.Indexing.symbol option =
  let strip stmts = List.filter stmts ~f:(function LL.Noop | LL.Comment _ -> false | _ -> true) in
  match llc with
  | LL.Seq (a, b) -> ( match innermost_loop a with Some r -> Some r | None -> innermost_loop b)
  | LL.For_loop { index; body; _ } -> (
      match strip (LL.flat_lines [ body ]) with
      | [ single ] -> ( match innermost_loop single with Some r -> Some r | None -> Some index)
      | _ -> Some index)
  | LL.If { body; _ } -> innermost_loop body
  | _ -> None

let () =
  let rows = 6 and cols = 517 in
  let n = rows * cols in
  let av =
    Array.init n ~f:(Ll_test.cycle_flat ~dims:[| rows; cols |] ~modulus:19 ~offset:0. ~stride:0.5)
  in
  let bv =
    Array.init n
      ~f:(Ll_test.cycle_flat ~dims:[| rows; cols |] ~modulus:23 ~offset:(-11.) ~stride:1.)
  in
  let a = TDSL.ndarray av ~label:[ "a" ] ~output_dims:[ rows; cols ] () in
  let b = TDSL.ndarray bv ~label:[ "b" ] ~output_dims:[ rows; cols ] () in
  let run ~name ~transform t =
    let comp = named name (Train.forward t) in
    let ctx = Context.auto () in
    let ctx, routine =
      Context.compile ~lowered_transform:(fun o -> [ transform o ]) ctx comp Ir.Indexing.Empty
    in
    let ctx = Context.run ctx routine in
    Context.get_values ctx t.Tensor.value
  in

  (* --- Retype the innermost loop (extent 517: 517 = lanes * k + remainder). --- *)
  let%op c0 = (a *. b) + a in
  let twin = run ~name:"simd_twin" ~transform:(fun opt -> opt) c0 in
  let%op c1 = (a *. b) + a in
  let got =
    run ~name:"simd_retype"
      ~transform:(fun opt ->
        let j = Option.value_exn ~here:[%here] (innermost_loop opt.LL.llc) in
        Sched.apply [ Sched.Retype { axis = j; ty = LL.Vectorized } ] opt)
      c1
  in
  p_close "vectorized mul-add values match the serial twin" got twin ~tol:approx_tol;
  (let src = Generated.read "simd_retype" in
   let has s = String.is_substring src ~substring:s in
   let ok =
     if on_cpu then has "vector_size" && has "__builtin_memcpy" && not (has "#pragma")
     else
       (* 517 is not a lane multiple: rows other than the first start at unaligned offsets, so the
          packed rendering must decline and fall back to a plain serial loop. *)
       (not (has "vector_size")) && not (has "reinterpret_cast")
   in
   p "vectorized rendering with serial remainder" ok);

  (* --- A virtual cast twin in lanes (gh-ocannl-1975): the rounding is an expression, so the loop
     vectorizes, and every lane rounds as the serial remainder and a materialized twin do. Values at
     f16's rounding boundaries, ties and signed zeros among them, across the whole 517-lane row and
     its tail. --- *)
  let boundary =
    [|
      1. +. (2. **. -11.);
      1. +. (3. *. (2. **. -11.));
      -1. -. (2. **. -11.);
      -1. -. (3. *. (2. **. -11.));
      1. +. (2. **. -12.);
      -0.;
      2. **. -26.;
      -.(2. **. -26.);
      70000.;
      -70000.;
      0.1;
      -0.3;
      Ll_test.cycle_flat ~dims:[| 1; 17 |] ~modulus:13 ~offset:0. ~stride:0.25 5;
    |]
  in
  let cycled len = Array.init len ~f:(fun cell -> boundary.(cell % Array.length boundary)) in
  let twin_of_master ~materialize ~dims label =
    let values = cycled (Array.fold dims ~init:1 ~f:( * )) in
    let m = TDSL.ndarray values ~label:[ label ] ~output_dims:(Array.to_list dims) () in
    let t = Operation.cast ~grad_spec:Tensor.Prohibit_grad m () in
    Ir.Tnode.update_prec t.Tensor.value Ir.Ops.half;
    Tensor.with_forward_requests
      [ (t.Tensor.value, if materialize then Ir.Tnode.Materialize else Ir.Tnode.Require_virtual) ]
      t
  in
  let same_bits got want =
    Array.equal (fun x y -> Int64.equal (Int64.bits_of_float x) (Int64.bits_of_float y)) got want
  in
  let retyped opt =
    let j = Option.value_exn ~here:[%here] (innermost_loop opt.LL.llc) in
    Sched.apply [ Sched.Retype { axis = j; ty = LL.Vectorized } ] opt
  in
  let in_lanes label ~name ?(dims = [| rows; cols |]) build =
    let result t =
      let c : Tensor.t = build t in
      Ir.Tnode.update_prec c.Tensor.value Ir.Ops.single;
      c
    in
    let want =
      run ~name:(name ^ "_twin") ~transform:Fn.id
        (result (twin_of_master ~materialize:true ~dims "tm"))
    in
    let got =
      run ~name ~transform:retyped (result (twin_of_master ~materialize:false ~dims "tv"))
    in
    p (label ^ ": every lane matches a materialized twin bitwise") (same_bits got want);
    gated ~when_:on_cpu ~on:backend_name
      (label ^ ": the rounding runs in lanes")
      (String.is_substring (Generated.read name) ~substring:"vector_size")
  in
  in_lanes "cast read in an f32 sum" ~name:"simd_cast" (fun t ->
      let%op c = t + a in
      c);
  in_lanes "cast read in an f32 reduction" ~name:"simd_cast_reduce" (fun t ->
      let%op c = t ++ "ab => a" in
      c);
  (* A read the lanes do not vary: it rounds in the scalar render, before the splat. *)
  in_lanes "cast read uniform across the lanes" ~name:"simd_cast_uniform" ~dims:[| rows |] (fun t ->
      let%op c = t +* "a; ab => ab" a in
      c);

  (* --- Split by 8 then retype the inner loop: Affine last components (8*j_o + j_i). --- *)
  let cols2 = 512 in
  let n2 = rows * cols2 in
  let ev =
    Array.init n2
      ~f:(Ll_test.cycle_flat ~dims:[| rows; cols2 |] ~modulus:13 ~offset:0. ~stride:0.25)
  in
  let fv =
    Array.init n2 ~f:(Ll_test.cycle_flat ~dims:[| rows; cols2 |] ~modulus:11 ~offset:1. ~stride:1.)
  in
  let e = TDSL.ndarray ev ~label:[ "e" ] ~output_dims:[ rows; cols2 ] () in
  let f = TDSL.ndarray fv ~label:[ "f" ] ~output_dims:[ rows; cols2 ] () in
  let%op d0 = e /. f in
  let twin2 = run ~name:"simd_split_twin" ~transform:(fun opt -> opt) d0 in
  let%op d1 = e /. f in
  let got2 =
    run ~name:"simd_split"
      ~transform:(fun opt ->
        let j = Option.value_exn ~here:[%here] (innermost_loop opt.LL.llc) in
        let op, _, inner =
          Sched.split ~axis:j ~factor:split_factor ~outer:LL.Serial ~inner:LL.Serial
        in
        Sched.apply [ op; Sched.Retype { axis = inner; ty = LL.Vectorized } ] opt)
      d1
  in
  p_close "split+vectorized values match the serial twin" got2 twin2 ~tol:approx_tol;
  let src = Generated.read "simd_split" in
  let has s = String.is_substring src ~substring:s in
  p "affine-indexed vector accesses rendered"
    (if on_cpu then has "vector_size" && not (has "#pragma")
     else
       (* Eligible on GPU: dims and the Affine coefficient are lane multiples, so the packed
          rendering emits reinterpret_cast float4_t loads/stores (gh-ocannl-463). *)
       has "reinterpret_cast" && has "float4_t" && not (has "vector_size"))

(* Updating [out[0]] in the first iteration changes the gather index from 1 to 2. A splat would read
   row 1 for every lane in its first chunk. The per-lane addend distinguishes every store, and the
   untouched cells start at the sentinel. *)
let () =
  let open Ll_test in
  let n = split_factor in
  let node = node_factory ~first_id:27200 ~dims:[| n |] () in
  let out = node "gather_out" in
  let offsets = node "gather_offsets" in
  let table_values = [| 9.; 1.; 4. |] in
  let table = node ~dims:[| Array.length table_values |] "gather_table" in
  let initial = blank n in
  initial.(0) <- 1.;
  let offset_values = Array.init n ~f:(fun i -> Float.of_int (i + 1)) in
  let seed = [ (out, initial); (offsets, offset_values); (table, table_values) ] in
  let run ~name axis =
    let i = sym () in
    let at_i = iter i in
    let gathered =
      gather ~tn:table
        ~idcs:[| fixed 0 |]
        ~dyn_axis:0
        ~dyn_value:(get out [| fixed 0 |], Ir.Ops.single)
    in
    let body = set_at out at_i (add gathered (get offsets [| at_i |])) in
    let optimized =
      optimize
        ~requests:(List.concat_map [ out; offsets; table ] ~f:Ll_test.stored)
        ~name (loop_n ~axis i n body)
    in
    List.hd_exn (execute ~name optimized ~seed ~read:[ out ])
  in
  let serial = run ~name:"simd_gather_serial" LL.Serial in
  let vectorized = run ~name:"simd_gather" LL.Vectorized in
  let expected =
    Array.mapi offset_values ~f:(fun i offset -> (if i = 0 then 1. else 4.) +. offset)
  in
  p_close "serial gather sees the index written by the first iteration" serial expected
    ~tol:(fun _ -> 0.);
  p_close "gather with a loop-carried index matches the materialized serial loop" vectorized serial
    ~tol:(fun _ -> 0.);
  let src = Generated.main_logic (Generated.read "simd_gather") in
  let has s = String.is_substring src ~substring:s in
  p "gather with a loop-carried index renders serially"
    (not (has "__builtin_memcpy" || has "reinterpret_cast"))

(* gh-ocannl-2762: a dependency between statements. The first statement reads [x[0]] and the second
   writes [x[i]], so iteration 0 overwrites the cell every later iteration reads. Neither statement
   reads its own target, and the explicit SIMD rendering declines the mismatched index vectors, so
   the loop reaches the pragma fallback, whose independence pragma would let the compiler hoist the
   [x[0]] load across the stores. The twin reads [w[2i]] instead, a node the loop does not write:
   independence is provable there, so the fallback still annotates on backends that have pragmas.
   [x[0]] starts at 100, apart from every value the loop writes; [y]'s per-lane addend distinguishes
   every store. *)
let () =
  let open Ll_test in
  let n = split_factor in
  let node = node_factory ~first_id:27620 ~dims:[| n |] () in
  let x = node "carried_x" in
  let y = node "carried_y" in
  let w = node ~dims:[| 2 * n |] "carried_w" in
  let initial_x = blank n in
  initial_x.(0) <- 100.;
  let w_values = Array.init (2 * n) ~f:(fun j -> Float.of_int (1000 + j)) in
  let run ~name ~carried axis =
    let i = sym () in
    let at_i = iter i in
    let read = if carried then get x [| fixed 0 |] else get w [| aff [ (2, i) ] 0 |] in
    let body = seq (set_at y at_i (add read (tick i))) (set_at x at_i (mul (c 10.) (tick i))) in
    let optimized =
      optimize
        ~requests:(List.concat_map [ x; y; w ] ~f:Ll_test.stored)
        ~name (loop_n ~axis i n body)
    in
    execute ~name optimized
      ~seed:[ (x, Array.copy initial_x); (y, blank n); (w, w_values) ]
      ~read:[ x; y ]
  in
  let pragma_free name =
    not (String.is_substring (Generated.main_logic (Generated.read name)) ~substring:"#pragma")
  in
  let serial = run ~name:"carried_serial" ~carried:true LL.Serial in
  let vectorized = run ~name:"carried_vec" ~carried:true LL.Vectorized in
  let expected_y =
    Array.init n ~f:(fun j -> (if j = 0 then 100. else 10.) +. Float.of_int (j + 1))
  in
  let expected_x = Array.init n ~f:(fun j -> 10. *. Float.of_int (j + 1)) in
  p_close "serial loop reads x[0] as the first iteration wrote it" (List.nth_exn serial 1)
    expected_y ~tol:(fun _ -> 0.);
  p_close "serial loop writes every x[i]" (List.hd_exn serial) expected_x ~tol:(fun _ -> 0.);
  p_close "cross-statement x[0] dependency: y matches the materialized serial loop"
    (List.nth_exn vectorized 1) (List.nth_exn serial 1) ~tol:(fun _ -> 0.);
  p_close "cross-statement x[0] dependency: x matches the materialized serial loop"
    (List.hd_exn vectorized) (List.hd_exn serial) ~tol:(fun _ -> 0.);
  p "cross-statement x[0] dependency renders with no independence pragma"
    (pragma_free "carried_vec");
  let twin_serial = run ~name:"independent_serial" ~carried:false LL.Serial in
  let twin = run ~name:"independent_vec" ~carried:false LL.Vectorized in
  p_close "independent twin matches the materialized serial loop" (List.nth_exn twin 1)
    (List.nth_exn twin_serial 1) ~tol:(fun _ -> 0.);
  p "independent twin keeps the pragma fallback where the backend has one"
    (Bool.equal on_cpu (not (pragma_free "independent_vec")));
  (* The proof is only as wide as the access rows: an opaque callback's loads and stores are not
     among them, so staged code beside the twin's statements must leave independence unproven. *)
  let twin_stmts i =
    let at_i = iter i in
    seq
      (set_at y at_i (add (get w [| aff [ (2, i) ] 0 |]) (tick i)))
      (set_at x at_i (mul (c 10.) (tick i)))
  in
  let staged = LL.Staged_compilation (fun () -> PPrint.empty) in
  let verdict ~staged:with_staged =
    let i = sym () in
    let stmts = twin_stmts i in
    let body = if with_staged then seq stmts staged else stmts in
    Sched.loop_iterations_independent
      ~decision:Ir.Tnode.Placements.(seal_node empty)
      (loop_n ~axis:LL.Vectorized i n body)
  in
  p "independent twin is proven independent"
    (Sched.equal_op_verdict Sched.Op_legal (verdict ~staged:false));
  p "staged code leaves the twin's independence unproven"
    (match verdict ~staged:true with Sched.Op_unknown _ -> true | _ -> false);
  (* gh-ocannl-2822: the schedule oracle's retypes ask the same proof. A hardware retype also runs
     the loop beside its sibling statements, so staged code outside the loop leaves a [Grid] retype
     unproven while a [Vectorized] one, which keeps program order between statements, stays proven;
     and staged code never weakens a proven collision (a fixed-cell write) to unknown. *)
  let fixture ~name scoped =
    let i = sym () in
    ( optimize_scoped
        ~requests:(List.concat_map [ x; y; w ] ~f:Ll_test.stored)
        ~materialized:[ x; y; w ] ~name
        ~raw:(loop_n i n (twin_stmts i))
        (scoped i),
      i )
  in
  let oracle ~name ~ty scoped =
    let optimized, i = fixture ~name scoped in
    Sched.op_legality optimized (Sched.Retype { axis = i; ty })
  in
  let is_unknown = function Sched.Op_unknown _ -> true | _ -> false in
  p "Workgroup retype of the independent twin is proven legal"
    (Sched.equal_op_verdict Sched.Op_legal
       (oracle ~name:"oracle_plain" ~ty:LL.Workgroup (fun i -> loop_n i n (twin_stmts i))));
  p "staged code in the loop leaves its Workgroup retype unproven"
    (is_unknown
       (oracle ~name:"oracle_staged_in" ~ty:LL.Workgroup (fun i ->
            loop_n i n (seq (twin_stmts i) staged))));
  p "staged code beside the loop leaves its Grid retype unproven"
    (is_unknown
       (oracle ~name:"oracle_staged_beside" ~ty:LL.Grid (fun i ->
            seq (loop_n i n (twin_stmts i)) staged)));
  p "staged code beside the loop keeps its Vectorized retype proven"
    (Sched.equal_op_verdict Sched.Op_legal
       (oracle ~name:"oracle_staged_beside_vec" ~ty:LL.Vectorized (fun i ->
            seq (loop_n i n (twin_stmts i)) staged)));
  (* The pragma query reads the same fixture: its own refusals (a barrier, a tile MMA) come first,
     staged code does not mask the collision there either. *)
  let collision, ci =
    fixture ~name:"oracle_staged_collision" (fun i ->
        loop_n i n (seq (set_at y (fixed 0) (tick i)) staged))
  in
  let is_illegal = function
    | Sched.Op_illegal _ -> true
    | Sched.Op_legal | Sched.Op_unknown _ -> false
  in
  p "staged code keeps a proven same-cell collision illegal"
    (is_illegal (Sched.op_legality collision (Sched.Retype { axis = ci; ty = LL.Workgroup })));
  p "staged code keeps the pragma query's same-cell collision illegal"
    (is_illegal
       (Sched.loop_iterations_independent
          ~decision:(Ir.Tnode.Placements.seal_node collision.LL.optimize_ctx.placements)
          collision.LL.llc))

(* A scope local bound outside the loop carries a value from each iteration into the next: [y[i] =
   s; s = i + 1] stores 100 (the value before the loop) and then [i] at every later [i], and [s]
   leaves the loop as [n]. No statement reads its own target and the tensor accesses are disjoint,
   so only the local's binding site separates it from the twin below, which binds [t] inside the
   body and keeps the pragma where the backend has one. The program is executed as written
   ([optimize_scoped]): the optimizer would rewrite the local away. *)
let () =
  let open Ll_test in
  let n = split_factor in
  let node = node_factory ~first_id:27640 ~dims:[| n |] () in
  let y = node "outer_local_y" in
  let out = node ~dims:[| 1 |] "outer_local_out" in
  let local_tn = node ~dims:[| 1 |] "outer_local_s" in
  let build ?(tail = true) ~name ~outer axis =
    let i = sym () in
    let at_i = iter i in
    let raw = seq (loop_n i n (set_at y at_i (tick i))) (set_at out (fixed 0) (c 0.)) in
    let s = LL.get_scope local_tn in
    let scoped =
      if outer then
        let loop =
          loop_n ~axis i n (seq (set_at y at_i (LL.Get_local s)) (LL.Set_local (s, tick i)))
        in
        let body = if tail then seq loop (set_at out (fixed 0) (LL.Get_local s)) else loop in
        seq (declare_local s) (seq (LL.Set_local (s, c 100.)) body)
      else
        let loop =
          loop_n ~axis i n
            (seq (declare_local s)
               (seq (LL.Set_local (s, tick i)) (set_at y at_i (LL.Get_local s))))
        in
        if tail then seq loop (set_at out (fixed 0) (c 0.)) else loop
    in
    ( optimize_scoped
        ~requests:(Ll_test.stored y @ Ll_test.stored out @ Ll_test.inlined local_tn)
        ~materialized:[ y; out ] ~name ~raw scoped,
      i )
  in
  let run ~name ~outer axis =
    let optimized, _ = build ~name ~outer axis in
    execute ~name optimized ~seed:[ (y, blank n); (out, blank 1) ] ~read:[ y; out ]
  in
  (* gh-ocannl-2822: what the oracle says of a [Workgroup] retype of the serial loop. *)
  let workgroup_retype ~name ~outer =
    let optimized, i = build ~name ~outer LL.Serial in
    Sched.op_legality optimized (Sched.Retype { axis = i; ty = LL.Workgroup })
  in
  let pragma_free name =
    not (String.is_substring (Generated.main_logic (Generated.read name)) ~substring:"#pragma")
  in
  let serial = run ~name:"outer_local_serial" ~outer:true LL.Serial in
  let vectorized = run ~name:"outer_local_vec" ~outer:true LL.Vectorized in
  let expected_y = Array.init n ~f:(fun j -> if j = 0 then 100. else Float.of_int j) in
  p_close "serial loop carries the outer local into the next iteration" (List.hd_exn serial)
    expected_y ~tol:(fun _ -> 0.);
  p_close "serial loop leaves the outer local at its last write" (List.nth_exn serial 1)
    [| Float.of_int n |]
    ~tol:(fun _ -> 0.);
  p_close "outer scope local: y matches the materialized serial loop" (List.hd_exn vectorized)
    (List.hd_exn serial) ~tol:(fun _ -> 0.);
  p_close "outer scope local: its final value matches the materialized serial loop"
    (List.nth_exn vectorized 1) (List.nth_exn serial 1) ~tol:(fun _ -> 0.);
  p "outer scope local renders with no independence pragma" (pragma_free "outer_local_vec");
  let twin_serial = run ~name:"inner_local_serial" ~outer:false LL.Serial in
  let twin = run ~name:"inner_local_vec" ~outer:false LL.Vectorized in
  p_close "inner scope local: y matches the materialized serial loop" (List.hd_exn twin)
    (List.hd_exn twin_serial) ~tol:(fun _ -> 0.);
  p "inner scope local keeps the pragma fallback where the backend has one"
    (Bool.equal on_cpu (not (pragma_free "inner_local_vec")));
  p "outer scope local leaves a Workgroup retype unproven"
    (match workgroup_retype ~name:"outer_local_oracle" ~outer:true with
    | Sched.Op_unknown _ -> true
    | Sched.Op_legal | Sched.Op_illegal _ -> false);
  (* The retype the oracle proves is the one applied and executed: one iteration per hardware lane
     where the backend has lanes. Without the trailing [out] store, which no hardware dimension
     would cover. *)
  let inner_serial, inner_i = build ~tail:false ~name:"inner_local_wg" ~outer:false LL.Serial in
  let retype = Sched.Retype { axis = inner_i; ty = LL.Workgroup } in
  p "inner scope local keeps a Workgroup retype proven"
    (Sched.equal_op_verdict Sched.Op_legal (Sched.op_legality inner_serial retype));
  let workgroup =
    execute ~name:"inner_local_wg"
      (Sched.apply [ retype ] inner_serial)
      ~seed:[ (y, blank n); (out, blank 1) ]
      ~read:[ y ]
  in
  p_close "inner scope local: the Workgroup retype matches the materialized serial loop"
    (List.hd_exn workgroup) (List.hd_exn twin_serial) ~tol:(fun _ -> 0.);
  let gpu_leg = Verdict.leg ~when_:(not on_cpu) ~on:backend_name () in
  in_leg ~leg:gpu_leg "inner scope local: Workgroup retype binds the loop to a hardware register"
    (fun label ->
      let register = match backend_name with "metal" -> "lid.x" | _ -> "threadIdx.x" in
      let ident = Ir.Indexing.symbol_ident inner_i in
      let src = Generated.read "inner_local_wg" in
      p label
        (List.exists (String.split_lines src) ~f:(fun line ->
             String.is_substring line ~substring:(" " ^ ident ^ " = (")
             && String.is_substring line ~substring:register)
        && not (String.is_substring src ~substring:(" " ^ ident ^ " = 0;"))));
  (* gh-ocannl-1463: [Retype { axis = i; ty = Workgroup }] (and [Grid]) over [Declare_local s; s =
     100; for i { y[i] = s; s = i + 1 }] breaks loop-carried scalar state when bound to hardware
     threads. On GPU backends compilation refuses it as [Illegal_schedule]; on cc ([fork_join:true])
     [Workgroup] iterates serially and [Grid] falls back via [Grid_scope_local_escapes], so both
     preserve the serial values. *)
  let check_outer_hw ~name ty =
    let outer_serial, outer_i = build ~tail:false ~name ~outer:true LL.Serial in
    let scheduled = Sched.apply [ Sched.Retype { axis = outer_i; ty } ] outer_serial in
    let label_prefix =
      "outer scope local (" ^ Sexp.to_string (LL.sexp_of_axis_type ty) ^ " retype)"
    in
    let retype_op = Sched.Retype { axis = outer_i; ty } in
    p
      (label_prefix ^ ": op_legality without facts stays Op_unknown")
      (match Sched.op_legality outer_serial retype_op with
      | Sched.Op_unknown _ -> true
      | Sched.Op_legal | Sched.Op_illegal _ -> false);
    p
      (label_prefix ^ ": op_legality with CC facts stays Op_unknown")
      (match Sched.op_legality ~facts:(cc_legality_facts ()) outer_serial retype_op with
      | Sched.Op_unknown _ -> true
      | Sched.Op_legal | Sched.Op_illegal _ -> false);
    p
      (label_prefix ^ ": op_legality with CUDA-like facts returns Op_illegal")
      (match Sched.op_legality ~facts:(cuda_like_legality_facts ()) outer_serial retype_op with
      | Sched.Op_illegal detail -> String.is_substring detail ~substring:"bound outside it"
      | Sched.Op_legal | Sched.Op_unknown _ -> false);
    p
      (label_prefix
     ^ ": parallel_violation ~fork_join:false returns Outer_local_write_in_hardware_loop")
      (match
         LL.parallel_violation ~fork_join:false
           (Ll_test.sealed scheduled).LL.optimize_ctx.placements scheduled.LL.llc
       with
      | Some (LL.Outer_local_write_in_hardware_loop { loop; axis; local }) ->
          Ir.Indexing.equal_symbol loop outer_i
          && LL.equal_axis_type axis ty && Tn.equal local.tn local_tn
      | _ -> false);
    if not on_cpu then (
      Generated.arm name;
      let outcome = link_outcome ~name ~provenance:Ir.Schedule_outcome.User_schedule scheduled in
      let refused =
        match outcome with
        | Error
            (Ir.Schedule_outcome.Classified
               {
                 phase = Ir.Schedule_outcome.Backend_codegen;
                 cause =
                   Ir.Schedule_outcome.Illegal_schedule
                     { check = "Low_level.validate_parallel"; detail };
                 _;
               }) ->
            String.is_substring detail ~substring:"bound outside it"
        | Ok _ | Error (Ir.Schedule_outcome.Classified _) | Error (Ir.Schedule_outcome.Fatal _) ->
            false
      in
      p (label_prefix ^ ": refused on GPU or falls back to exact serial values on CPU") refused)
    else
      let got = execute ~name scheduled ~seed:[ (y, blank n); (out, blank 1) ] ~read:[ y ] in
      p_close (label_prefix ^ ": refused on GPU or falls back to exact serial values on CPU")
        (List.hd_exn got) expected_y ~tol:(fun _ -> 0.)
  in
  check_outer_hw ~name:"outer_local_wg" LL.Workgroup;
  check_outer_hw ~name:"outer_local_grid" LL.Grid;
  (* gh-ocannl-1463: the default GPU annotator must not emit hardware axes for a loop that writes an
     outer scope local (otherwise automatic scheduling would produce a schedule [validate_parallel]
     refuses), while still annotating its inner-local twin. *)
  let big_n = 1024 in
  let big_node = node_factory ~first_id:27690 ~dims:[| big_n |] () in
  let big_y = big_node "outer_local_big_y" in
  let big_loc_tn = big_node ~dims:[| 1 |] "outer_local_big_s" in
  let build_big ~name ~outer =
    let i = sym () in
    let s = LL.get_scope big_loc_tn in
    let raw = loop_n i big_n (set_at big_y (iter i) (tick i)) in
    let scoped =
      if outer then
        seq (declare_local s)
          (seq
             (LL.Set_local (s, c 100.))
             (loop_n i big_n
                (seq (set_at big_y (iter i) (LL.Get_local s)) (LL.Set_local (s, tick i)))))
      else
        loop_n i big_n
          (seq (declare_local s)
             (seq (LL.Set_local (s, tick i)) (set_at big_y (iter i) (LL.Get_local s))))
    in
    optimize_scoped
      ~requests:(Ll_test.stored big_y @ Ll_test.inlined big_loc_tn)
      ~materialized:[ big_y ] ~name ~raw scoped
  in
  let big_outer = build_big ~name:"outer_local_big_outer" ~outer:true in
  let big_inner = build_big ~name:"outer_local_big_inner" ~outer:false in
  let big_inner_sched = Sched.default_gpu ~min_parallel:64 big_inner in
  p_empty ~over:big_inner_sched "default_gpu leaves a loop writing an outer scope local unannotated"
    (Sched.default_gpu ~min_parallel:64 big_outer);
  p "default_gpu still annotates the inner-local twin" (not (List.is_empty big_inner_sched));
  (* gh-ocannl-2872: binder rows for [Scan_loop] carried pairs and [Local_scope]s let
     [Schedule.loop_verdict] decide local ownership from [affine_relations] alone, without
     re-walking the IR. Reuse [inner_serial] and [y] so these structural probes emit no extra [.ll]
     dumps into [build_files/]. *)
  let cr_tn = node ~dims:[| 1 |] "scan_binder_cr" in
  let sc_tn = node ~dims:[| 1 |] "scope_binder_s" in
  let acc_tn = node ~dims:[| 1 |] "scan_binder_acc" in
  let optimize_ctx =
    admit
      ~requests:(List.concat_map [ cr_tn; sc_tn; acc_tn ] ~f:inlined)
      inner_serial.LL.optimize_ctx
  in
  let plc = optimize_ctx.placements in
  let with_llc llc = { inner_serial with LL.llc; optimize_ctx } in
  let i1 = sym () and k1 = sym () in
  let cr1 = carry ~init:(c 0.) cr_tn in
  let scan_in_loop =
    loop_n i1 n
      (scan ~upto:2 k1 ~carried:[ cr1 ]
         (seq
            (set_next cr1 (add (prev cr1) (add (tick i1) (tick k1))))
            (set_at y (iter i1) (LL.Get_local cr1.next))))
  in
  LL.validate_scan_loops ~is_virtual:(Tn.Placements.known_virtual plc) scan_in_loop;
  p "a loop over a scan is proven independent"
    (Sched.equal_op_verdict Sched.Op_legal
       (Sched.loop_iterations_independent ~decision:(Tn.Placements.seal_node plc) scan_in_loop));
  p "a loop over a scan keeps a Workgroup retype proven"
    (Sched.equal_op_verdict Sched.Op_legal
       (Sched.op_legality (with_llc scan_in_loop) (Sched.Retype { axis = i1; ty = LL.Workgroup })));
  let i2 = sym () in
  let ls = LL.get_scope sc_tn in
  let scope_in_loop =
    loop_n i2 n
      (set_at y (iter i2) (scope_of ~orig_indices:[| iter i2 |] ls (LL.Set_local (ls, tick i2))))
  in
  p "a loop over a Local_scope is proven independent"
    (Sched.equal_op_verdict Sched.Op_legal
       (Sched.loop_iterations_independent ~decision:(Tn.Placements.seal_node plc) scope_in_loop));
  p "a loop over a Local_scope keeps a Workgroup retype proven"
    (Sched.equal_op_verdict Sched.Op_legal
       (Sched.op_legality (with_llc scope_in_loop) (Sched.Retype { axis = i2; ty = LL.Workgroup })));
  let i3 = sym () and k3 = sym () in
  let cr3 = carry ~init:(c 0.) cr_tn in
  let acc = LL.get_scope acc_tn in
  let inner_loop =
    loop_n i3 n
      (seq
         (LL.Set_local (acc, add (LL.Get_local acc) (tick i3)))
         (set_at y (iter i3) (LL.Get_local acc)))
  in
  let loop_in_scan =
    scan ~upto:2 k3 ~carried:[ cr3 ]
      (seq (declare_local acc)
         (seq (LL.Set_local (acc, prev cr3)) (seq inner_loop (set_next cr3 (LL.Get_local acc)))))
  in
  LL.validate_scan_loops ~is_virtual:(Tn.Placements.known_virtual plc) loop_in_scan;
  let _, scan_effs = LL.affine_relations loop_in_scan in
  let declare_loops_of (id : LL.scope_id) =
    List.filter_map scan_effs ~f:(fun (e : _ Ir.Affine.statement_effect) ->
        match e.Ir.Affine.e_kind with
        | Ir.Affine.Local_declare { local_tn; local_id }
          when Ir.Tnode.equal local_tn id.tn && local_id = id.scope_id ->
            Some e.Ir.Affine.e_loops
        | _ -> None)
  in
  let has_loops loops ~k ~i =
    Bool.equal (Ir.Affine.Loop_chain.mem loops k3) k
    && Bool.equal (Ir.Affine.Loop_chain.mem loops i3) i
  in
  p "a valid scan's carried declarations sit outside both the scan and inner loop"
    (match (declare_loops_of cr3.prev, declare_loops_of cr3.next, declare_loops_of acc) with
    | [ l_prev ], [ l_next ], [ l_acc ] ->
        has_loops l_prev ~k:false ~i:false
        && has_loops l_next ~k:false ~i:false
        && has_loops l_acc ~k:true ~i:false
    | _ -> false);
  p "a loop inside a scan writing a scan-body local is unproven as an outer-local write"
    (match Sched.loop_iterations_independent ~decision:(Tn.Placements.seal_node plc) inner_loop with
    | Sched.Op_unknown msg -> String.is_substring msg ~substring:"bound outside it"
    | Sched.Op_legal | Sched.Op_illegal _ -> false)
