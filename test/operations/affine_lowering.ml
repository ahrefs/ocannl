(* gh-ocannl-133 Stage B: lowering payoff (AC4) and executable virtual-vs-materialized parity (AC6).

   AC4 -- an injective + surjective affine scatter (pool-backward [2*oh+wh] with stride = window)
   lowers to a plain setter with no neutral-init [Zero_out] and no read-modify-write accumulation.
   We build the [Accum_op] directly (the einsum grammar has no result-side affine scatter) and
   inspect [Ir.Assignments.to_low_level]. A non-injective [i+j] scatter is the contrast: it DOES
   emit a [Zero_out] and a read-modify-write, proving the AC4 assertion is non-vacuous.

   AC6 -- the same [2*oh+wh] scatter, consumed at a plain iterator, virtualizes (Stage B
   unit-coefficient solving) and, executed on the configured backend, matches both the materialized
   execution and the hand-computed expected values. *)

open Base
module Idx = Ir.Indexing
module LL = Ir.Low_level
module Asgns = Ir.Assignments
module Tn = Ir.Tnode
module Ops = Ir.Ops

let single = Ops.single
let next_id = ref 3000

let mk ~dims label =
  Int.incr next_id;
  Tn.create (Tn.Specified single) ~id:!next_id ~label:(Tn.Label.of_string label)
    ~unpadded_dims:(lazy dims)
    ~padding:(lazy None)
    ()

let dbg : Idx.projections_debug = { spec = ""; derived_for = Sexp.Atom ""; trace = [] }

(* Scatter projection: lhs[c1*s1 + c2*s2] = rhs[s1, s2], product axes s1 (dim n1), s2 (dim n2). *)
let scatter_proj s1 s2 ~n1 ~n2 ~c1 ~c2 ~lhs_dim : Idx.projections =
  {
    components = [| [ (n1, s1) ]; [ (n2, s2) ] |];
    lhs_dims = [| lhs_dim |];
    rhs_dims = [| [| n1; n2 |] |];
    project_lhs = [| Idx.affine ~symbols:[ (c1, s1); (c2, s2) ] ~offset:0 |];
    project_rhs = [| [| Idx.Iterator s1; Idx.Iterator s2 |] |];
    extent_syms = [];
    debug_info = dbg;
  }

let scatter_asgn ~dst ~src proj =
  Asgns.Leaf
    (Asgns.Accum_op
       {
         initialize_neutral = true;
         accum = Ops.Add;
         lhs = dst;
         rhs = Asgns.Unop { op = Ops.Identity; rhs = Asgns.Node src };
         projections = lazy proj;
         projections_debug = "scatter";
       })

(* --- AC4: inspect the lowered Low_level.t --- *)
let count_zero_out (llc : LL.t) tn =
  let n = ref 0 in
  let rec t = function
    | LL.Seq (a, b) ->
        t a;
        t b
    | LL.For_loop { body; _ } -> t body
    | LL.Zero_out z -> if z.Tn.id = tn.Tn.id then Int.incr n
    | LL.Comment _ | LL.Noop -> ()
    | LL.Set { llsc; _ } -> ignore llsc
    | _ -> ()
  in
  t llc;
  !n

(* Does the setter of [tn] read [tn] (read-modify-write accumulation)? *)
let setter_reads_self (llc : LL.t) tn =
  let found = ref false in
  let rec scal (s : LL.scalar_t) =
    match s with
    | LL.Get (g, _) -> if g.Tn.id = tn.Tn.id then found := true
    | LL.Get_dynamic { tn = g; dyn_value = v, _; _ } ->
        if g.Tn.id = tn.Tn.id then found := true;
        scal v
    | LL.Local_scope { body; _ } -> t body
    | LL.Ternop (_, (a, _), (b, _), (c, _)) ->
        scal a;
        scal b;
        scal c
    | LL.Binop (_, (a, _), (b, _)) ->
        scal a;
        scal b
    | LL.Unop (_, (a, _)) -> scal a
    | LL.Round_read (r, _) -> scal (LL.scalar_of_read r)
    | _ -> ()
  and t = function
    | LL.Seq (a, b) ->
        t a;
        t b
    | LL.For_loop { body; _ } -> t body
    | LL.Set { tn = stn; llsc; _ } -> if stn.Tn.id = tn.Tn.id then scal llsc
    | LL.Set_local (_, s) -> scal s
    | _ -> ()
  in
  t llc;
  !found

open Verdict.Claims

let ac4 () =
  (* Injective + surjective: 2*oh + wh, oh in [0,3), wh in [0,2), covers [0,6). *)
  let oh = Idx.get_symbol () and wh = Idx.get_symbol () in
  let dst_i = mk ~dims:[| 6 |] "dst_inj" and src_i = mk ~dims:[| 3; 2 |] "src_inj" in
  let llc_inj =
    Asgns.to_low_level
      (scatter_asgn ~dst:dst_i ~src:src_i (scatter_proj oh wh ~n1:3 ~n2:2 ~c1:2 ~c2:1 ~lhs_dim:6))
  in
  p "injective scatter: no neutral-init Zero_out" (count_zero_out llc_inj dst_i = 0);
  p "injective scatter: plain setter (no read-modify-write)" (not (setter_reads_self llc_inj dst_i));

  (* Non-injective contrast: i + j, both in [0,3) -- the assertion above is non-vacuous. *)
  let i = Idx.get_symbol () and j = Idx.get_symbol () in
  let dst_n = mk ~dims:[| 5 |] "dst_ni" and src_n = mk ~dims:[| 3; 3 |] "src_ni" in
  let llc_ni =
    Asgns.to_low_level
      (scatter_asgn ~dst:dst_n ~src:src_n (scatter_proj i j ~n1:3 ~n2:3 ~c1:1 ~c2:1 ~lhs_dim:5))
  in
  p "non-injective scatter: emits neutral-init Zero_out" (count_zero_out llc_ni dst_n >= 1);
  p "non-injective scatter: read-modify-write accumulation" (setter_reads_self llc_ni dst_n)

(* --- AC6: execute [out[t] = dst[t]] where [dst[2*oh+wh] = src[oh,wh]], comparing the scatter
   virtual (inlined via Stage B unit-coefficient solving) vs materialized. --- *)
let copy_proj t ~n : Idx.projections =
  {
    components = [| [ (n, t) ] |];
    lhs_dims = [| n |];
    rhs_dims = [| [| n |] |];
    project_lhs = [| Idx.Iterator t |];
    project_rhs = [| [| Idx.Iterator t |] |];
    extent_syms = [];
    debug_info = dbg;
  }

let copy_asgn ~dst ~src proj =
  Asgns.Leaf
    (Asgns.Accum_op
       {
         initialize_neutral = true;
         accum = Ops.Add;
         lhs = dst;
         rhs = Asgns.Unop { op = Ops.Identity; rhs = Asgns.Node src };
         projections = lazy proj;
         projections_debug = "copy";
       })

(* Returns (out values, dst known_virtual). [materialize_dst] forces the intermediate to a
   buffer. *)
let run_scatter_then_copy ~materialize_dst =
  let oh = Idx.get_symbol () and wh = Idx.get_symbol () and t = Idx.get_symbol () in
  let src = mk ~dims:[| 3; 2 |] "src" in
  let dst = mk ~dims:[| 6 |] "dst" in
  let out = mk ~dims:[| 6 |] "out" in
  Tn.update_memory_mode out Tn.On_device (Site "99:test-setup");
  if materialize_dst then Tn.update_memory_mode dst Tn.On_device (Site "99:test-setup");
  let scatter = scatter_asgn ~dst ~src (scatter_proj oh wh ~n1:3 ~n2:2 ~c1:2 ~c2:1 ~lhs_dim:6) in
  let copy = copy_asgn ~dst:out ~src:dst (copy_proj t ~n:6) in
  let asgns = Asgns.Seq (scatter, copy) in
  (* [dst] and [out] are produced by the comp (embedded); [src] is the only external input. *)
  let comp = Asgns.comp ~embedded:(Set.of_list (module Tn) [ dst; out ]) asgns in
  let ctx = Context.auto () in
  let ctx = Context.set_values ctx src [| 10.; 11.; 12.; 13.; 14.; 15. |] in
  let ctx, routine = Context.compile ~name:"affine_scatter_copy" ctx comp Idx.Empty in
  let ctx = Context.run ctx routine in
  (* The virtualization decision is recorded in the compilation lineage's placements, not on the
     tnode (context-scoped memory modes). *)
  (Context.get_values ctx out, Tn.Placements.known_virtual (Context.placements ctx) dst)

(* Triangular scatter dst[s1, s1+s2] = src[s1,s2], s1 in [0,3), s2 in [0,2), consumed at plain
   [out[a,b] = dst[a,b]]. Unit-coefficient solving binds s1<-a then solves s2 = b - a with range
   guard [0 <= b-a < 2]; off-region cells fall back to the prepended init (0). Exercises a
   non-trivial [rest] (= s1) and the init fallback. *)
let tri_scatter_proj s1 s2 : Idx.projections =
  {
    components = [| [ (3, s1) ]; [ (2, s2) ] |];
    lhs_dims = [| 3; 4 |];
    rhs_dims = [| [| 3; 2 |] |];
    project_lhs = [| Idx.Iterator s1; Idx.affine ~symbols:[ (1, s1); (1, s2) ] ~offset:0 |];
    project_rhs = [| [| Idx.Iterator s1; Idx.Iterator s2 |] |];
    extent_syms = [];
    debug_info = dbg;
  }

let tri_copy_proj a b : Idx.projections =
  {
    components = [| [ (3, a) ]; [ (4, b) ] |];
    lhs_dims = [| 3; 4 |];
    rhs_dims = [| [| 3; 4 |] |];
    project_lhs = [| Idx.Iterator a; Idx.Iterator b |];
    project_rhs = [| [| Idx.Iterator a; Idx.Iterator b |] |];
    extent_syms = [];
    debug_info = dbg;
  }

let run_triangular ~materialize_dst =
  let s1 = Idx.get_symbol () and s2 = Idx.get_symbol () in
  let a = Idx.get_symbol () and b = Idx.get_symbol () in
  let src = mk ~dims:[| 3; 2 |] "tsrc" in
  let dst = mk ~dims:[| 3; 4 |] "tdst" in
  let out = mk ~dims:[| 3; 4 |] "tout" in
  Tn.update_memory_mode out Tn.On_device (Site "99:test-setup");
  if materialize_dst then Tn.update_memory_mode dst Tn.On_device (Site "99:test-setup");
  let scatter = scatter_asgn ~dst ~src (tri_scatter_proj s1 s2) in
  let copy = copy_asgn ~dst:out ~src:dst (tri_copy_proj a b) in
  let asgns = Asgns.Seq (scatter, copy) in
  let comp = Asgns.comp ~embedded:(Set.of_list (module Tn) [ dst; out ]) asgns in
  let ctx = Context.auto () in
  let ctx = Context.set_values ctx src [| 0.; 1.; 2.; 3.; 4.; 5. |] in
  let ctx, routine = Context.compile ~name:"tri_scatter_copy" ctx comp Idx.Empty in
  (* Prefill the materialized [dst] off its zero init and the scattered values: a fresh device
     buffer is already zero, so a dropped zero-init would match anyway (gh-ocannl-1625). *)
  let ctx =
    if materialize_dst then
      Context.set_values ctx dst (Array.init 12 ~f:(fun k -> -.(100. +. Float.of_int k)))
    else ctx
  in
  let ctx = Context.run ctx routine in
  (Context.get_values ctx out, Tn.Placements.known_virtual (Context.placements ctx) dst)

let show a = String.concat ~sep:" " (Array.to_list (Array.map a ~f:Float.to_string))

let ac6 () =
  (* Fresh tnodes (unique ids) per run isolate memory-mode decisions between the two runs. *)
  let out_virtual, dst_virtual = run_scatter_then_copy ~materialize_dst:false in
  let out_mat, _ = run_scatter_then_copy ~materialize_dst:true in
  (* dst index 2*oh+wh and src row-major index oh*2+wh coincide, so out = src flat. *)
  let expected = [| 10.; 11.; 12.; 13.; 14.; 15. |] in
  Stdio.printf "AC6 unit-solve(plain): virtual=[%s] expected=[%s]\n" (show out_virtual)
    (show expected);
  p "AC6 unit-solve(plain) dst virtualized (Stage B path exercised)" dst_virtual;
  p "AC6 unit-solve(plain) virtual matches expected" (Array.equal Float.equal out_virtual expected);
  p "AC6 unit-solve(plain) virtual matches materialized"
    (Array.equal Float.equal out_virtual out_mat);

  (* Triangular: out[a,b] = src[a, b-a] when 0 <= b-a < 2, else 0 (init). *)
  let tri_virtual, tri_dst_virtual = run_triangular ~materialize_dst:false in
  let tri_mat, _ = run_triangular ~materialize_dst:true in
  let tri_expected = [| 0.; 1.; 0.; 0.; 0.; 2.; 3.; 0.; 0.; 0.; 4.; 5. |] in
  Stdio.printf "AC6 triangular: virtual=[%s] expected=[%s]\n" (show tri_virtual) (show tri_expected);
  p "AC6 triangular dst virtualized (Stage B path exercised)" tri_dst_virtual;
  p "AC6 triangular virtual matches expected" (Array.equal Float.equal tri_virtual tri_expected);
  p "AC6 triangular virtual matches materialized" (Array.equal Float.equal tri_virtual tri_mat)

(* --- task-9658aac9: reuse the Stage B unit-solve scatter->copy under debug value-logging. The
   unit-solve [Where (range_cond, Get (src, solved_idx), Get_local id)] is emitted inside the
   virtualized producer's [Local_scope] body, which logged runs trace through [debug_float] like any
   kept scope (gh-ocannl-2065, gh-ocannl-2111). We assert the kernel still virtualizes (Stage B
   path) and computes correct results with debug value-logging enabled (the config that would
   surface the OOB read), confirming no fault. This is a no-fault/parity sanity, NOT a check of the
   branch-read invariant (nothing here inspects the emitted reads). The non-vacuous coverage of the [debug_float] [Where] guard at the exact Stage B
   shape is [arrayjit/test/test_stage_b_where_debug.ml] (the same
   [Where (range_cond, Get producer, Get_local id)] in a logged position, plus symmetric-else and
   nested-condition cases). --- *)
(* Route stdout to /dev/null around [f] so the (backend-specific) config-retrieval noise that
   [log_level > 1] turns on stays out of the deterministic test output. *)
let with_stdout_to_devnull f =
  Stdlib.flush Stdlib.stdout;
  let saved = Unix.dup Unix.stdout in
  let dn = Unix.openfile Stdlib.Filename.null [ Unix.O_WRONLY ] 0o600 in
  Unix.dup2 dn Unix.stdout;
  Unix.close dn;
  Exn.protect ~f ~finally:(fun () ->
      Stdlib.flush Stdlib.stdout;
      Unix.dup2 saved Unix.stdout;
      Unix.close saved)

let ac_debug_guard () =
  Utils.set_log_level 2;
  (* ROCm services device-side printf from a host worker thread that caches the process stdout
     handle when the runtime initializes (at the first kernel launch, before this section), so the
     fd-level redirection of [with_stdout_to_devnull] cannot divert the routine-log spew — it would
     land verbatim in the middle of the deterministic test output. Keep the parity run, skip the
     value-logging under hip (cf. the analogous per-backend skips in micrograd_demo_logging.ml). *)
  if
    not
      (String.is_substring ~substring:"hip"
         (String.lowercase (Utils.get_global_arg ~arg_name:"backend" ~default:"")))
  then Utils.settings.debug_log_from_routines <- true;
  Utils.settings.output_debug_files_in_build_directory <- true;
  let out, dst_virtual =
    with_stdout_to_devnull (fun () -> run_scatter_then_copy ~materialize_dst:false)
  in
  let expected = [| 10.; 11.; 12.; 13.; 14.; 15. |] in
  p "AC4 debug-logging: Stage B unit-solve virtualized" dst_virtual;
  p "AC4 debug-logging: parity holds under debug value-logging"
    (Array.equal Float.equal out expected)

(* The clamp guards of a scatter whose index range the host integer cannot represent: [c * s + o]
   over [s] in [0, 3) with [c * 2] past [Int.max_value]. A wrapped range fold can come back inverted
   and look in bounds, dropping both guards around a write that lands outside the one-cell target on
   its first iteration; an unrepresentable bound keeps both. *)
let overflowing_scatter_guards () =
  let guard_comparisons ~c ~o =
    let s = Idx.get_symbol () in
    let dst = mk ~dims:[| 1 |] "dst_wrap" and src = mk ~dims:[| 3 |] "src_wrap" in
    let proj : Idx.projections =
      {
        components = [| [ (3, s) ] |];
        lhs_dims = [| 1 |];
        rhs_dims = [| [| 3 |] |];
        project_lhs = [| Idx.affine ~symbols:[ (c, s) ] ~offset:o |];
        project_rhs = [| [| Idx.Iterator s |] |];
        extent_syms = [];
        debug_info = dbg;
      }
    in
    let ops = ref [] in
    Ll_test.walk
      (Asgns.to_low_level (scatter_asgn ~dst ~src proj))
      ~on_stmt:(function
        | LL.If { cond = c, _; body } ->
            let writes_dst = ref false in
            Ll_test.walk body ~on_set:(fun tn -> if tn.Tn.id = dst.Tn.id then writes_dst := true);
            if !writes_dst then Ll_test.walk_scalar c ~on_binop:(fun op -> ops := op :: !ops)
        | _ -> ());
    (List.mem !ops Ops.Cmple ~equal:Ops.equal_binop, List.mem !ops Ops.Cmplt ~equal:Ops.equal_binop)
  in
  let c = 1 lsl 61 in
  let lower, upper = guard_comparisons ~c ~o:(-1) in
  p "overflowing scatter 2^61*s - 1: lower guard kept" lower;
  p "overflowing scatter 2^61*s - 1: upper guard kept" upper;
  let lower, upper = guard_comparisons ~c:(-(c + 1)) ~o:2 in
  p "overflowing scatter -(2^61+1)*s + 2: lower guard kept" lower;
  p "overflowing scatter -(2^61+1)*s + 2: upper guard kept" upper

let () =
  ac4 ();
  overflowing_scatter_guards ();
  ac6 ();
  ac_debug_guard ();
  Stdio.printf "%!"
