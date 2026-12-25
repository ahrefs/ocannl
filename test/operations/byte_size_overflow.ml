(* Synthetic sizes only, no device allocations (gh-ocannl-3005). Upload slots and link floors use
   the pure planners. Grid decisions use the renderer's own analysis. Overflow-checked byte
   arithmetic outside [Tnode] (ahrefs/ocannl#2952): - [Backends.size_in_bytes_of] (exercised through
   [Backends.score_footprint]), [Backends.plan_arena_offsets], and [Backends.plan_pool_segments]; -
   [C_syntax.C_syntax.heap_locals] (default [?bytes] and [used + b] stack-budget fold) and
   [C_syntax.C_syntax.local_decl_bytes] (non-shared and pipelined shared-tile byte sizing); -
   [Cost_model.analyze], [Cost_model.total_bytes], [Cost_model.completion_floor],
   [Cost_model.reuse_traffic], [Cost_model.spills], and [serial_reread_factors]; -
   [Schedule.workgroup_memory_bytes], [Schedule.kernel_workgroup_bytes], and
   [Schedule.thread_private_bytes]; - [Ndarray.create_array] and [Ndarray.init_array] refusing
   before [Bigarray.Genarray.create] and before [Ndarray.get_used_memory] moves. *)

open Base
open Ll_builders
open Verdict.Claims
module Backends = Context.Backends
module BI = Ir.Backend_intf
module CM = Ir.Cost_model
module Nd = Ir.Ndarray
module Sched = Ir.Schedule

let next_id = ref 295_200

let with_large_models value f =
  let prev = Utils.settings.large_models in
  Utils.settings.large_models <- value;
  Exn.protect ~f ~finally:(fun () -> Utils.settings.large_models <- prev)

let make_node ?(prec = Ops.single) ~name dims =
  let id = !next_id in
  Int.incr next_id;
  let tn =
    Tn.create (Tn.Default prec) ~id ~label:(Tn.Label.of_string name)
      ~unpadded_dims:(lazy dims)
      ~padding:(lazy None)
      ()
  in
  ignore (Lazy.force tn.Tn.dims);
  tn

let optimize_pure ?(materialized = []) ~name llc =
  let ctx = LL.empty_optimize_ctx () in
  let ctx = LL.decide_materialized ~provenance:(Tn.Site "99:test-setup") ctx materialized in
  LL.optimize ctx ~unoptim_ll_source:None ~ll_source:None ~name [] llc

let expect_user_error ~what ~substrings f =
  match f () with
  | _ ->
      Stdio.eprintf "UNEXPECTED ACCEPT (%s)\n" what;
      p (what ^ ": refused with User_error") false
  | exception Utils.User_error msg ->
      let reported = ref false in
      p_all (what ^ ": refused with User_error") substrings ~f:(fun sub ->
          let ok = String.is_substring msg ~substring:sub in
          if (not ok) && not !reported then (
            reported := true;
            Stdio.eprintf "UNEXPECTED MESSAGE (%s): %s\n" what msg);
          ok)
  | exception exn ->
      Stdio.eprintf "UNEXPECTED EXN (%s): %s\n" what (Exn.to_string exn);
      p (what ^ ": refused with User_error") false

let m = Int.max_value
let half_m = m / 2
let quarter_m = m / 4

let () =
  Stdio.printf "=== Backends: size_in_bytes_of, plan_arena_offsets, plan_pool_segments ===\n";
  with_large_models true (fun () ->
      let huge = make_node ~prec:Ops.single ~name:"bk_huge_node" [| half_m |] in
      materialize huge;
      let opt_huge = optimize_pure ~materialized:[ huge ] ~name:"bk_huge" (zero huge) in
      expect_user_error ~what:"Backends.score_footprint refuses byte-overflow node"
        ~substrings:[ "bk_huge_node"; "byte size"; "overflows int" ] (fun () ->
          Backends.score_footprint ~facts:BI.cc_facts ~limits:BI.no_hardware_limits
            ~static_indices:[] opt_huge);

      let znode = make_node ~prec:Ops.double ~name:"bk_zero_peer" [| m; 0 |] in
      materialize znode;
      let opt_zero = optimize_pure ~materialized:[ znode ] ~name:"bk_zero" (zero znode) in
      let fp =
        Backends.score_footprint ~facts:BI.cc_facts ~limits:BI.no_hardware_limits ~static_indices:[]
          opt_zero
      in
      p "Backends.score_footprint: zero-extent with max_int peer has 0 working bytes"
        (fp.fp_working = 0 && fp.fp_total = 0);

      let bk_seg1 = make_node ~prec:Ops.byte ~name:"bk_seg1" [| half_m + 16 |] in
      let bk_seg2 = make_node ~prec:Ops.byte ~name:"bk_seg2" [| half_m + 16 |] in
      materialize bk_seg1;
      materialize bk_seg2;
      let opt_segs =
        optimize_pure ~materialized:[ bk_seg1; bk_seg2 ] ~name:"bk_segs"
          (seq (zero bk_seg1) (zero bk_seg2))
      in
      expect_user_error ~what:"Backends.score_footprint refuses segmented sum overflow"
        ~substrings:[ "Backends.score_footprint"; "overflows int" ] (fun () ->
          Backends.score_footprint ~facts:BI.cc_facts ~limits:BI.no_hardware_limits
            ~static_indices:[] opt_segs);
      let floor ?(dedicated = []) ?(eligible = []) ?(cliques = []) ?(kept = []) () =
        Backends.plan_floor_bytes ~dedicated ~eligible ~cliques ~kept
      in
      let both = [ bk_seg1; bk_seg2 ] in
      let refuse what f =
        expect_user_error ~what ~substrings:[ "Backends.floor_layout"; "overflows int" ] f
      in
      refuse "floor refuses an overflowing clique" (floor ~eligible:both ~cliques:[ both ]);
      refuse "floor refuses overflowing dedicated plus shared"
        (floor ~dedicated:[ bk_seg1 ] ~eligible:[ bk_seg2 ]);
      refuse "floor refuses overflowing constants" (floor ~kept:both);
      let tail = make_node ~name:"tail" ~prec:Ops.byte [| m - half_m - 16 |] in
      let working, _, overlap = floor ~eligible:[ bk_seg1; tail ] () in
      p "floor preserves exact overlap at the aggregate limit"
        (working = half_m + 16 && overlap = m - working);

      let fits =
        match floor ~eligible:both () with
        | working, _, overlap -> working = half_m + 16 && overlap = working
        | exception Utils.User_error _ -> false
      in
      p "floor preserves representable overlap past the aggregate limit" fits;
      let third = make_node ~name:"third" ~prec:Ops.byte [| half_m + 16 |] in
      refuse "floor refuses overflowing overlap" (floor ~eligible:(third :: both));

      let arena arena_pool_id tenant bump capacity : BI.upload_arena =
        { arena_pool_id; capacity; tenants = [ { tenant; tenant_offset = 0; bump } ] }
      in
      let ctx_buffers =
        Map.of_alist_exn
          (module Tn)
          [
            (bk_seg1, { BI.pool_id = 1; offset = 0 });
            (bk_seg2, { BI.pool_id = 2; offset = 0 });
            (third, { BI.pool_id = 3; offset = 0 });
          ]
      in
      let upload arenas size = Backends.plan_upload ~cap:m ~ctx_buffers arenas (size, 32) in
      let full = arena 1 bk_seg1 m m and aligned = arena 1 bk_seg1 (m - 31) m in
      let allocates_cap arenas size =
        match upload arenas size with `Allocate n -> n = m | `Extend _ -> false
      in
      p "upload refuses an overflowing alignment and caps growth" (allocates_cap [ full ] 1);
      p "upload refuses an overflowing bump" (allocates_cap [ aligned ] 32);
      p "upload accepts a bump ending at max_int"
        (match upload [ aligned ] 31 with
        | `Extend (_, offset, bump) -> offset = m - 31 && bump = m
        | _ -> false);
      (* Three full arenas wrap to a positive aligned total. A negative wrap would be caught by
         alignment even if the capacity fold were unchecked. *)
      let held = m - 31 in
      let full id tn = arena id tn held held in
      p "upload caps overflowing held capacities"
        (allocates_cap [ full 1 bk_seg1; full 2 bk_seg2; full 3 third ] 1));

  let over_half = half_m + 16 in
  p "precondition: (half_m + 16) + (half_m + 32) wraps negative in plain int"
    (over_half + (half_m + 32) < 0);
  p "plan_arena_offsets: conflicting items whose sum overflows int return None"
    (Option.is_none
       (Backends.plan_arena_offsets ~cap:m
          [ (over_half, 32, "byte", None); (over_half, 32, "byte", None) ]));
  p "plan_arena_offsets: align_up overflow near max_int returns None"
    (Option.is_none
       (Backends.plan_arena_offsets ~cap:m [ (m - 4, 32, "byte", None); (16, 32, "byte", None) ]));
  p "plan_arena_offsets: negative item size returns None"
    (Option.is_none (Backends.plan_arena_offsets ~cap:m [ (-16, 32, "byte", None) ]));
  p "plan_arena_offsets: disjoint large peers share offset 0"
    (match
       Backends.plan_arena_offsets ~cap:m
         [ (over_half, 32, "byte", Some (0, 0)); (over_half, 32, "byte", Some (1, 1)) ]
     with
    | Some ([ 0; 0 ], total) -> total = over_half
    | _ -> false);

  let eq_pair (a1, b1) (a2, b2) = a1 = a2 && b1 = b2 in
  let seg_assign, seg_sizes =
    Backends.plan_pool_segments ~cap:m ~what:"test_pool"
      ~debug_name:(fun i -> Printf.sprintf "n%d" i)
      [ (over_half, 32); (over_half, 32) ]
  in
  p "plan_pool_segments: sum overflow splits into two segments"
    (List.equal eq_pair seg_assign [ (0, 0); (1, 0) ]
    && List.equal Int.equal seg_sizes [ over_half; over_half ]);
  let delta = Backends.plan_delta_bytes in
  expect_user_error ~what:"link delta refuses overflowing working segments"
    ~substrings:[ "overflows int" ] (fun () -> delta ~working:seg_sizes ~shared:[] ~rooted:[]);
  expect_user_error ~what:"link delta refuses overflowing constant groups"
    ~substrings:[ "overflows int" ] (fun () ->
      delta ~working:[] ~shared:[ over_half ] ~rooted:[ over_half ]);
  p "link delta preserves exact maximum totals"
    (eq_pair (delta ~working:[ m - 1; 1 ] ~shared:[ m - 1 ] ~rooted:[ 1 ]) (m, m));
  let align_assign, align_sizes =
    Backends.plan_pool_segments ~cap:m ~what:"test_pool_align"
      ~debug_name:(fun i -> Printf.sprintf "a%d" i)
      [ (m - 4, 32); (16, 32) ]
  in
  p "plan_pool_segments: align_up overflow near max_int splits into two segments"
    (List.equal eq_pair align_assign [ (0, 0); (1, 0) ]
    && List.equal Int.equal align_sizes [ m - 4; 16 ]);
  let exact_assign, exact_sizes =
    Backends.plan_pool_segments ~cap:m ~what:"test_pool_exact"
      ~debug_name:(fun i -> Printf.sprintf "e%d" i)
      [ (m, 3); (0, 3) ]
  in
  p "plan_pool_segments: already-aligned max_int with 0-byte peer fits without spurious overflow"
    (List.equal eq_pair exact_assign [ (0, 0); (0, m) ] && List.equal Int.equal exact_sizes [ m ]);
  expect_user_error ~what:"plan_pool_segments refuses negative byte size"
    ~substrings:[ "test_pool_neg"; "neg0"; "negative byte size" ] (fun () ->
      Backends.plan_pool_segments ~cap:m ~what:"test_pool_neg"
        ~debug_name:(fun i -> Printf.sprintf "neg%d" i)
        [ (-8, 32) ]);

  (* The write to cell 1 keeps the constant read of cell 0 out of the copy exemption. The entire
     producer is one cell, so scratch cannot be cheaper. *)
  let visits ~cap consumer =
    let x = make_node ~name:"visit_input" [| 1 |] in
    let a = make_node ~name:"visit_producer" [| 1 |] in
    let out = make_node ~name:"visit_output" [| 2 |] in
    let producer = set_at a (fixed 0) (add (mul (get x [| fixed 0 |]) (c 2.)) (c 1.)) in
    let read = set_at out (fixed 1) (get a [| fixed 0 |]) in
    let settings = LL.virtualize_settings () in
    let saved = settings.max_visits in
    settings.max_visits <- cap;
    Exn.protect
      ~finally:(fun () -> settings.max_visits <- saved)
      ~f:(fun () ->
        let opt =
          optimize_pure ~materialized:[ x; out ] ~name:"visit_limit" (seq producer (consumer read))
        in
        (opt, a))
  in
  let materializes (opt, a) = Tn.Placements.known_non_virtual opt.LL.optimize_ctx.LL.placements a in
  p "one visit still inlines" (not (materializes (visits ~cap:1 Fn.id)));
  let wrapped =
    visits ~cap:1 (fun read ->
        loop_n (sym ()) 3 (loop_n (sym ()) 3 (loop_n (sym ()) ((m / 9 * 2) + 1) read)))
  in
  p "visit product wrapping to one materializes" (materializes wrapped);
  let opt, a = wrapped in
  p_exists "inline cost saturates for two operations per visit" opt.flip_candidates ~f:(fun fc ->
      Tn.equal fc.LL.fc_tn a
      && List.exists fc.fc_alternatives ~f:(fun fa ->
          LL.equal_reading fa.LL.fa_flip `Inline && fa.fa_modeled && fa.fa_recompute_cost = m));
  p "visit width overflow materializes even at max_int cap"
    (materializes (visits ~cap:m (loop ~upto:m (sym ()))));
  p "overlapping visits past max_int materialize"
    (materializes (visits ~cap:m (fun read -> seq (loop_n (sym ()) m read) read)));

  Stdio.printf "\n=== C_syntax: heap_locals and local_decl_bytes ===\n";
  let module Heap_syntax = Ir.C_syntax.C_syntax (struct
    include Ir.C_syntax.Pure_C_config (struct
      let procs = [||]
      let full_printf_support = true
    end)

    let heap_local_arrays = true
  end) in
  let module Stack_only_syntax = Ir.C_syntax.C_syntax (struct
    include Ir.C_syntax.Pure_C_config (struct
      let procs = [||]
      let full_printf_support = true
    end)

    let heap_local_arrays = false
  end) in
  with_large_models true (fun () ->
      let budget = Ir.C_syntax.routine_stack_locals_bytes in
      let small = make_node ~prec:Ops.byte ~name:"cs_small" [| 16 |] in
      let huge_valid = make_node ~prec:Ops.byte ~name:"cs_huge_valid" [| m |] in
      let huge_overflow = make_node ~prec:Ops.single ~name:"cs_huge_overflow" [| half_m |] in
      let znode = make_node ~prec:Ops.double ~name:"cs_zero_peer" [| m; 0 |] in
      p "precondition: 16 + Int.max_value wraps below routine_stack_locals_bytes" (16 + m <= budget);
      let grid body =
        let sites = ref [] in
        let _ =
          Ir.Parallel_grid.collect
            ~is_local:(fun _ -> true)
            ~syntax:`Openmp ~min_updates:0
            ~private_bytes_cap:(lazy m)
            ~record:(fun ~repeated:_ _ site -> sites := site :: !sites)
            (loop_n ~axis:LL.Grid (sym ()) 2 body)
        in
        List.hd_exn !sites
      in
      let over_cap body =
        match grid body with
        | Ir.C_syntax.Grid_serial (Grid_private_over_cap { private_bytes; cap }) ->
            private_bytes = m && cap = m
        | _ -> false
      in
      p "Grid admits an exact max_int footprint"
        (match grid (zero huge_valid) with
        | Ir.C_syntax.Grid_pool { private_bytes } -> private_bytes = m
        | _ -> false);
      p "Grid declines per-node byte overflow" (over_cap (zero huge_overflow));
      p "Grid declines aggregate overflow at max_int cap"
        (over_cap (seq (zero huge_valid) (zero small)));
      let site = grid (seq (zero huge_valid) (zero small)) in
      let diagnostic =
        Ir.C_syntax.grid_summary_string
          {
            pool = true;
            pool_rendered = 0;
            serial = 1;
            loops = [ { kernel = "k"; loop = "i"; site } ];
          }
      in
      p "Grid names the overflow at max_int cap"
        (String.is_substring diagnostic ~substring:"overflows int");
      let heap = Heap_syntax.heap_locals ~budget [ small; huge_valid ] in
      p "heap_locals: sum overflow spills huge_valid to heap and keeps small on stack"
        (Set.mem heap huge_valid && not (Set.mem heap small));
      expect_user_error ~what:"heap_locals default bytes refuses byte-overflow node"
        ~substrings:[ "cs_huge_overflow"; "byte size"; "overflows int" ] (fun () ->
          Heap_syntax.heap_locals ~budget [ huge_overflow ]);
      let heap_zero = Heap_syntax.heap_locals ~budget [ znode ] in
      p "heap_locals: zero-extent with max_int peer fits on stack (0 bytes)"
        (Set.is_empty heap_zero);
      p "heap_locals: disabled on backend without heap_local_arrays"
        (Set.is_empty (Stack_only_syntax.heap_locals ~budget [ small; huge_valid ]));

      let pipe_tile = make_node ~prec:Ops.byte ~name:"cs_pipe_tile" [| half_m + 1 |] in
      let wg_shared = Set.singleton (module Tn) pipe_tile in
      let pipelined = Map.singleton (module Tn) pipe_tile { LL.pt_depth = 2; pt_rotor = sym () } in
      expect_user_error ~what:"shared declaration refuses pipeline element overflow"
        ~substrings:[ "cs_pipe_tile"; "element count"; "overflows int" ] (fun () ->
          Heap_syntax.shared_total_elems ~pipelined pipe_tile);
      (* The stack-only renderer skips heap planning. Only the poison calculation checks the shared
         bytes, since the element count fits. *)
      let poison = make_node ~prec:Ops.single ~name:"cs_poison" [| half_m + 16 |] in
      Tn.update_memory_mode poison Tn.Local (Site "99:test-setup");
      let proc = optimize_pure ~name:"poison_overflow" (zero poison) in
      let proc = { proc with LL.workgroup_shared = Set.singleton (module Tn) poison } in
      expect_user_error ~what:"wrap_main refuses shared poison byte overflow"
        ~substrings:[ "cs_poison"; "byte size"; "overflows int" ] (fun () ->
          Stack_only_syntax.compile_proc ~name:"poison_overflow" [] (sealed proc));
      expect_user_error ~what:"local_decl_bytes refuses pipelined shared tile byte overflow"
        ~substrings:[ "cs_pipe_tile"; "pipelined workgroup-shared byte size"; "overflows int" ]
        (fun () ->
          Heap_syntax.heap_locals
            ~bytes:(Heap_syntax.local_decl_bytes ~workgroup_shared:wg_shared ~pipelined)
            ~budget [ pipe_tile ]);
      let no_shared = Set.empty (module Tn) and no_pipe = Map.empty (module Tn) in
      expect_user_error ~what:"local_decl_bytes refuses non-shared byte-overflow node"
        ~substrings:[ "cs_huge_overflow"; "byte size"; "overflows int" ] (fun () ->
          Heap_syntax.local_decl_bytes ~workgroup_shared:no_shared ~pipelined:no_pipe huge_overflow);
      p "local_decl_bytes: zero-extent with max_int peer returns 0"
        (Heap_syntax.local_decl_bytes ~workgroup_shared:no_shared ~pipelined:no_pipe znode = 0));

  Stdio.printf "\n=== Cost_model: analyze, completion_floor, reuse_traffic ===\n";
  with_large_models true (fun () ->
      (* The loop box wraps to 60, but the four visits to each byte are a fiber, not four distinct
         cells. A saturated box divided by four also undercounts. *)
      let width = half_m + 16 in
      let src = make_node ~prec:Ops.byte ~name:"cm_box" [| width |] in
      let dst = make_node ~prec:Ops.byte ~name:"cm_box_out" [| 1 |] in
      let outer = sym () and inner = sym () in
      let nest =
        loop_n outer 4 (loop_n inner width (set dst [| fixed 0 |] (get src [| iter inner |])))
      in
      let bytes = (CM.analyze nest).read_bytes in
      let reuse = CM.reuse_traffic ~is_global:(fun _ -> true) nest in
      let requested = List.Assoc.find_exn reuse.ru_requested src ~equal:Tn.equal in
      if bytes <> width || requested <> width then
        Stdio.eprintf "loop box: analyzed %d requested %d expected %d\n" bytes requested width;
      p "analyze covers the inner width of an overflowing loop box" (bytes = width);
      p "reuse covers the inner width of an overflowing loop box" (requested = width);

      let read = List.Assoc.find_exn (CM.analyze nest).per_node src ~equal:Tn.equal in
      p "loop box fallback is approximate" read.fp_approx;
      (* Overlapping runs and windows keep addresses in bounds, but their loose image bounds
         overflow even though the loop boxes themselves fit. *)
      let vec = make_node ~prec:Ops.byte ~name:"cm_vec" [| width + 3 |] in
      let runs =
        loop_n inner width
          (set_from_vec ~length:4 ~vec_unop:Ops.Uint4x32_to_prec_uniform vec
             [| iter inner |]
             (LL.Constant 0., Ops.uint4x32))
      in
      p "vector image times run length cannot wrap" ((CM.analyze runs).write_bytes = width + 3);
      let cols = quarter_m + 2 in
      let table = make_node ~prec:Ops.byte ~name:"cm_gather" [| 3; cols |] in
      let window =
        gather ~tn:table
          ~idcs:[| fixed 0; aff [ (1, outer); (1, inner) ] 0 |]
          ~dyn_axis:0
          ~dyn_value:(LL.Constant 0., iprec ())
      in
      let windows = loop_n outer 2 (loop_n inner (cols - 1) (set_at dst (fixed 0) window)) in
      p "dynamic image times rows cannot wrap" ((CM.analyze windows).read_bytes = 3 * cols);

      (* Even when all products fit, the coordinate bounds must cover a byte image above max_int /
         4. The window and the vector runs each touch one continuous interval, so the meeting bounds
         must give its exact length. *)
      let w = m / 3 in
      let line = make_node ~prec:Ops.byte ~name:"cm_line" [| w + 1 |] in
      let slide = aff [ (1, outer); (1, inner) ] 0 in
      let read = loop_n outer 2 (loop_n inner w (set_at dst (fixed 0) (get line [| slide |]))) in
      let footprint node code =
        List.Assoc.find_exn (CM.analyze code).per_node node ~equal:Tn.equal
      in
      let fp = footprint line read in
      p "large overlapping window has the exact read count"
        (fp.fp_read_bytes = w + 1 && not fp.fp_approx);
      let write =
        loop_n inner w
          (set_from_vec ~length:2 ~vec_unop:Ops.Uint4x32_to_prec_uniform line
             [| iter inner |]
             (LL.Constant 0., Ops.uint4x32))
      in
      let fp = footprint line write in
      p "large overlapping vector runs have the exact write count"
        (fp.fp_write_bytes = w + 1 && not fp.fp_approx);
      let one_row = make_node ~prec:Ops.byte ~name:"cm_one_row" [| 1; cols |] in
      let get_row =
        gather ~tn:one_row
          ~idcs:[| fixed 0; slide |]
          ~dyn_axis:0
          ~dyn_value:(LL.Constant 0., iprec ())
      in
      let read = loop_n outer 2 (loop_n inner (cols - 1) (set_at dst (fixed 0) get_row)) in
      let reuse = CM.reuse_traffic ~is_global:(fun _ -> true) read in
      p "large dynamic gather charges every column"
        ((CM.analyze read).read_bytes = cols
        && List.Assoc.find_exn reuse.ru_requested one_row ~equal:Tn.equal = cols);

      (* 1. Single node with byte-size overflow refused across analyze, completion_floor,
         reuse_traffic. *)
      let cm_overflow = make_node ~prec:Ops.single ~name:"cm_overflow_node" [| half_m |] in
      let out1 = make_node ~prec:Ops.single ~name:"cm_out1" [| 1 |] in
      let i1 = sym () in
      let llc_overflow =
        loop_n i1 half_m (set out1 [| fixed 0 |] (get cm_overflow [| iter i1 |]))
      in
      expect_user_error ~what:"Cost_model.analyze refuses byte-overflow node"
        ~substrings:[ "cm_overflow_node"; "byte size"; "overflows int" ] (fun () ->
          CM.analyze llc_overflow);
      expect_user_error ~what:"Cost_model.completion_floor refuses byte-overflow node"
        ~substrings:[ "cm_overflow_node"; "byte size"; "overflows int" ] (fun () ->
          CM.completion_floor llc_overflow);
      expect_user_error ~what:"Cost_model.reuse_traffic refuses byte-overflow node"
        ~substrings:[ "cm_overflow_node"; "byte size"; "overflows int" ] (fun () ->
          CM.reuse_traffic ~cache_capacity_bytes:1024 ~is_global:(fun _ -> true) llc_overflow);

      (* 2. Valid node at single byte boundary read twice: union cell sum * 4 wraps in plain int,
         but capped footprint equals exact node_bytes. *)
      let cm_quarter = make_node ~prec:Ops.single ~name:"cm_quarter" [| quarter_m |] in
      let out_q = make_node ~prec:Ops.single ~name:"cm_out_q" [| 1 |] in
      let iq1 = sym () and iq2 = sym () in
      let llc_quarter =
        seq
          (loop_n iq1 quarter_m (set out_q [| fixed 0 |] (get cm_quarter [| iter iq1 |])))
          (loop_n iq2 quarter_m (set out_q [| fixed 0 |] (get cm_quarter [| iter iq2 |])))
      in
      p "precondition: (quarter_m + quarter_m) * 4 wraps negative in plain int"
        ((quarter_m + quarter_m) * 4 < 0);
      let s_q = CM.analyze llc_quarter in
      let q_fp = List.Assoc.find_exn s_q.per_node cm_quarter ~equal:Tn.equal in
      p "Cost_model.analyze: union cell sum overflow saturates to exact node_bytes"
        (q_fp.fp_read_bytes = quarter_m * 4);

      (* 3. Two valid large byte nodes whose combined traffic overflows int: analyze and
         completion_floor saturate at Int.max_value and mark the aggregate inexact/approximate. Use
         distinct output nodes so non-overflowing control is exact, isolating overflow as the sole
         cause of inexactness. *)
      let b1 = make_node ~prec:Ops.byte ~name:"cm_b1" [| over_half |] in
      let b2 = make_node ~prec:Ops.byte ~name:"cm_b2" [| over_half |] in
      let small_reread = make_node ~prec:Ops.byte ~name:"cm_small_reread" [| 2048 |] in
      let out_b = make_node ~prec:Ops.byte ~name:"cm_out_b" [| 1 |] in
      let out_b1 = make_node ~prec:Ops.byte ~name:"cm_out_b1" [| 1 |] in
      let out_b2 = make_node ~prec:Ops.byte ~name:"cm_out_b2" [| 1 |] in
      let ib1 = sym () and ib2 = sym () in
      let llc_two =
        seq
          (loop_n ib1 over_half (set out_b1 [| fixed 0 |] (get b1 [| iter ib1 |])))
          (loop_n ib2 over_half (set out_b2 [| fixed 0 |] (get b2 [| iter ib2 |])))
      in
      let sb1 = make_node ~prec:Ops.byte ~name:"cm_sb1" [| 16 |] in
      let sb2 = make_node ~prec:Ops.byte ~name:"cm_sb2" [| 16 |] in
      let out_sb1 = make_node ~prec:Ops.byte ~name:"cm_out_sb1" [| 1 |] in
      let out_sb2 = make_node ~prec:Ops.byte ~name:"cm_out_sb2" [| 1 |] in
      let isb1 = sym () and isb2 = sym () in
      let llc_two_small =
        seq
          (loop_n isb1 16 (set out_sb1 [| fixed 0 |] (get sb1 [| iter isb1 |])))
          (loop_n isb2 16 (set out_sb2 [| fixed 0 |] (get sb2 [| iter isb2 |])))
      in
      let s_two_small = CM.analyze llc_two_small in
      let fl_two_small = CM.completion_floor llc_two_small in
      p "control: non-overflowing disjoint two-node fixture is exact in analyze and floor"
        ((not (CM.footprint_approximate s_two_small)) && fl_two_small.fr_exact);
      let s_two = CM.analyze llc_two in
      p "Cost_model.analyze: overflowing multi-node read_bytes saturates and flags approximate"
        (s_two.read_bytes = m && CM.total_bytes s_two = m && CM.footprint_approximate s_two);
      let fl_two = CM.completion_floor llc_two in
      p "Cost_model.completion_floor: overflowing fr_bytes saturates to max_int and clears fr_exact"
        (fl_two.fr_bytes = m && not fl_two.fr_exact);

      (* Dead loop with inverted bounds (from_ = 2, to_ = 0 -> width = -1): must yield 0 bytes,
         never saturate negative counts to Int.max_value. *)
      let dead_src = make_node ~prec:Ops.single ~name:"cm_dead_src" [| 64 |] in
      let dead_out = make_node ~prec:Ops.single ~name:"cm_dead_out" [| 1 |] in
      let id_dead = sym () in
      let llc_dead =
        loop ~from_:2 ~upto:0 id_dead (set dead_out [| fixed 0 |] (get dead_src [| fixed 0 |]))
      in
      let s_dead = CM.analyze llc_dead in
      let r_dead = CM.reuse_traffic ~cache_capacity_bytes:16 ~is_global:(fun _ -> true) llc_dead in
      p "Cost_model: dead loop (from_=2, to_=0) reports 0 bytes and does not spill"
        (s_dead.read_bytes = 0 && s_dead.write_bytes = 0 && r_dead.ru_working_set_bytes = 0
        && not (CM.spills ~cache_capacity_bytes:16 r_dead));

      (* One-block serial nest with outer serial loop s (width 4): small_reread does not mention s,
         while d1 and d2 (double, 8 bytes/elem, each dim = half_m/8 + 16 so 4 * dim fits in int
         element count while their combined byte size exceeds Int.max_value) make both nest_bytes
         and footprint(s) overflow int bytes. With saturation > capacity (1024), spills=true and
         small_reread gets re-read factor 4 (4 * 2048 = 8192 bytes). *)
      let double_over_half_elems = (half_m / 8) + 16 in
      let d1 = make_node ~prec:Ops.double ~name:"cm_d1" [| double_over_half_elems |] in
      let d2 = make_node ~prec:Ops.double ~name:"cm_d2" [| double_over_half_elems |] in
      let out_d = make_node ~prec:Ops.double ~name:"cm_out_d" [| 1 |] in
      let s_outer = sym () and j1 = sym () and j2 = sym () and js = sym () in
      let llc_serial =
        loop_n s_outer 4
          (seq
             (loop_n js 2048 (set out_b [| fixed 0 |] (get small_reread [| iter js |])))
             (seq
                (loop_n j1 double_over_half_elems (set out_d [| fixed 0 |] (get d1 [| iter j1 |])))
                (loop_n j2 double_over_half_elems (set out_d [| fixed 0 |] (get d2 [| iter j2 |])))))
      in
      let r_serial =
        CM.reuse_traffic ~cache_capacity_bytes:1024 ~is_global:(fun _ -> true) llc_serial
      in
      let small_req = List.Assoc.find_exn r_serial.ru_requested small_reread ~equal:Tn.equal in
      p "Cost_model.reuse_traffic: overflowing one-block nest saturates working set and spills"
        (r_serial.ru_working_set_bytes = m && r_serial.ru_working_set_overflow
        && CM.spills ~cache_capacity_bytes:1024 r_serial);
      p "Cost_model.serial_reread_factors: overflowing loop footprint still triggers re-read factor"
        (small_req = 4 * 2048);

      (* At capacity = Int.max_value (reachable via public ranking presets), overflow still spills
         and triggers serial re-reads, while an exact Int.max_value working set fits without
         spilling. *)
      let r_serial_max =
        CM.reuse_traffic ~cache_capacity_bytes:m ~is_global:(fun _ -> true) llc_serial
      in
      let small_req_max =
        List.Assoc.find_exn r_serial_max.ru_requested small_reread ~equal:Tn.equal
      in
      p "Cost_model.reuse_traffic: overflowing one-block nest still spills at capacity=max_int"
        (r_serial_max.ru_working_set_overflow && CM.spills ~cache_capacity_bytes:m r_serial_max);
      p "Cost_model.serial_reread_factors: overflowing footprint still rereads at capacity=max_int"
        (small_req_max = 4 * 2048);

      let exact_tail = 2047 in
      let exact_double_elems = (m - exact_tail) / 8 in
      let d_exact = make_node ~prec:Ops.double ~name:"cm_d_exact" [| exact_double_elems |] in
      let b_exact = make_node ~prec:Ops.byte ~name:"cm_b_exact" [| exact_tail |] in
      let s_ex = sym () and j_ex_d = sym () and j_ex_b = sym () in
      let llc_exact_max =
        loop_n s_ex 4
          (seq
             (loop_n j_ex_b exact_tail (set out_b [| fixed 0 |] (get b_exact [| iter j_ex_b |])))
             (loop_n j_ex_d exact_double_elems
                (set out_d [| fixed 0 |] (get d_exact [| iter j_ex_d |]))))
      in
      let r_exact_max =
        CM.reuse_traffic ~cache_capacity_bytes:m ~is_global:(fun _ -> true) llc_exact_max
      in
      let exact_tail_req = List.Assoc.find_exn r_exact_max.ru_requested b_exact ~equal:Tn.equal in
      p "Cost_model.reuse_traffic: exact max_int working set fits at capacity=max_int"
        (r_exact_max.ru_working_set_bytes = m
        && (not r_exact_max.ru_working_set_overflow)
        && (not (CM.spills ~cache_capacity_bytes:m r_exact_max))
        && exact_tail_req = exact_tail);

      (* Per-node multi-read wrap inside serial_reread_factors: two reads of valid single
         [quarter_m] inside s_outer sum to 2 * quarter_m * 4 (wraps negative in plain int), while
         each read fits in int. With sat_add capped by node_bytes, footprint(s_outer) > 4096 so
         small_reread gets re-read factor 4. *)
      let s_q_outer = sym () and jq1 = sym () and jq2 = sym () and jqs = sym () in
      let llc_serial_multi =
        loop_n s_q_outer 4
          (seq
             (loop_n jqs 2048 (set out_b [| fixed 0 |] (get small_reread [| iter jqs |])))
             (seq
                (loop_n jq1 quarter_m (set out_q [| fixed 0 |] (get cm_quarter [| iter jq1 |])))
                (loop_n jq2 quarter_m (set out_q [| fixed 0 |] (get cm_quarter [| iter jq2 |])))))
      in
      let r_serial_multi =
        CM.reuse_traffic ~cache_capacity_bytes:4096 ~is_global:(fun _ -> true) llc_serial_multi
      in
      let small_req_multi =
        List.Assoc.find_exn r_serial_multi.ru_requested small_reread ~equal:Tn.equal
      in
      p "Cost_model.serial_reread_factors: per-node multi-read sum overflow caps at node_bytes"
        (small_req_multi = 4 * 2048);

      (* Cross-block grid re-read overflow: 4 blocks * (double_over_half_elems * 8) saturates to
         max_int (4 * double_over_half_elems still fits in element count). *)
      let g = sym () and jg = sym () in
      let llc_grid =
        loop_n ~axis:LL.Grid g 4
          (loop_n jg double_over_half_elems (set out_d [| fixed 0 |] (get d1 [| iter jg |])))
      in
      let r_grid = CM.reuse_traffic ~is_global:(fun _ -> true) llc_grid in
      let d1_req = List.Assoc.find_exn r_grid.ru_requested d1 ~equal:Tn.equal in
      p "Cost_model.reuse_traffic: cross-block traffic overflow saturates to max_int"
        (d1_req = m && r_grid.ru_working_set_bytes = m && r_grid.ru_working_set_overflow
        && CM.spills ~cache_capacity_bytes:m r_grid);

      (* ranking_legs_of: global DRAM bytes accumulate directly from non-scratch nodes, never by
         subtracting scratch from a saturated all-node total. *)
      let q = 1 lsl 60 in
      let three_q = 3 * q in
      let gl_big = make_node ~prec:Ops.byte ~name:"cm_gl_big" [| three_q |] in
      let sc_big1 = make_node ~prec:Ops.byte ~name:"cm_sc_big1" [| three_q |] in
      let sc_big2 = make_node ~prec:Ops.byte ~name:"cm_sc_big2" [| three_q |] in
      let rates_dram1 =
        { CM.no_rates with preset = { CM.no_rates.preset with dram_rate = Some 1. } }
      in
      let llc_gl_sc = seq (zero gl_big) (zero sc_big1) in
      let s_gl_sc = CM.analyze llc_gl_sc in
      let r_gl_sc = CM.reuse_traffic ~is_global:(fun tn -> Tn.equal tn gl_big) llc_gl_sc in
      let legs_gl_sc =
        CM.ranking_legs_of ~peak_memory_bandwidth:4. rates_dram1
          { (CM.counts_of s_gl_sc) with reuse = Some r_gl_sc }
      in
      p
        "Cost_model.ranking_legs_of: saturated total does not under-charge global bytes beside \
         scratch"
        (CM.total_bytes s_gl_sc = m
        && Option.equal Float.equal legs_gl_sc.memory (Some (Float.of_int three_q)));
      let llc_sc_sc = seq (zero sc_big1) (zero sc_big2) in
      let s_sc_sc = CM.analyze llc_sc_sc in
      let r_sc_sc = CM.reuse_traffic ~is_global:(fun _ -> false) llc_sc_sc in
      let legs_sc_sc =
        CM.ranking_legs_of ~peak_memory_bandwidth:4. rates_dram1
          { (CM.counts_of s_sc_sc) with reuse = Some r_sc_sc }
      in
      p "Cost_model.ranking_legs_of: overflowing scratch does not invent global DRAM traffic"
        (CM.total_bytes s_sc_sc = m
        && Option.equal Float.equal legs_sc_sc.memory (Some (Float.of_int m /. 4.)));

      (* Zero-extent control. *)
      let cm_zero = make_node ~prec:Ops.double ~name:"cm_zero_peer" [| m; 0 |] in
      let out_z = make_node ~prec:Ops.double ~name:"cm_out_z" [| 1 |] in
      let iz = sym () in
      let llc_zero = loop_n iz 0 (set out_z [| fixed 0 |] (get cm_zero [| fixed 0; iter iz |])) in
      let s_z = CM.analyze llc_zero in
      p "Cost_model.analyze: zero-extent with max_int peer has 0 bytes"
        (s_z.read_bytes = 0 && s_z.write_bytes = 0));

  Stdio.printf
    "\n=== Schedule: workgroup_memory_bytes, kernel_workgroup_bytes, thread_private_bytes ===\n";
  with_large_models true (fun () ->
      let caps_plain = BI.no_codegen_capabilities in
      let caps_alloc4 = { caps_plain with BI.workgroup_allocation_alignment = 4 } in
      let caps_start16 = { caps_plain with BI.workgroup_start_alignment = 16 } in

      (* kernel_workgroup_bytes direct overflow controls. *)
      expect_user_error ~what:"kernel_workgroup_bytes refuses sum overflow (align=1)"
        ~substrings:[ "Schedule.kernel_workgroup_bytes"; "overflows int" ] (fun () ->
          Sched.kernel_workgroup_bytes ~capabilities:caps_plain ~workgroup_threads:1
            ~arrays:[ over_half; over_half ] ~mma_triples:[]);
      expect_user_error ~what:"kernel_workgroup_bytes refuses allocation alignment overflow"
        ~substrings:[ "Schedule.workgroup_allocation_bytes"; "overflows int" ] (fun () ->
          Sched.kernel_workgroup_bytes ~capabilities:caps_alloc4 ~workgroup_threads:1
            ~arrays:[ m - 1 ]
            ~mma_triples:[]);
      expect_user_error ~what:"kernel_workgroup_bytes refuses start alignment sum overflow"
        ~substrings:[ "Schedule.kernel_workgroup_bytes"; "overflows int" ] (fun () ->
          Sched.kernel_workgroup_bytes ~capabilities:caps_start16 ~workgroup_threads:1
            ~arrays:[ over_half; over_half ] ~mma_triples:[]);
      expect_user_error ~what:"kernel_workgroup_bytes refuses start alignment rounding overflow"
        ~substrings:[ "Schedule.kernel_workgroup_bytes"; "overflows int" ] (fun () ->
          Sched.kernel_workgroup_bytes ~capabilities:caps_start16 ~workgroup_threads:1
            ~arrays:[ m - 4 ]
            ~mma_triples:[]);
      expect_user_error ~what:"kernel_workgroup_bytes refuses negative array bytes"
        ~substrings:[ "Schedule.workgroup_allocation_bytes"; "negative" ] (fun () ->
          Sched.kernel_workgroup_bytes ~capabilities:caps_plain ~workgroup_threads:1 ~arrays:[ -16 ]
            ~mma_triples:[]);

      let base_opt = optimize_pure ~name:"sched_base" LL.Noop in

      (* Pipelined workgroup_shared tile: 2 * (half_m + 1) wraps to min_int in plain int. *)
      let wg_pipe = make_node ~prec:Ops.byte ~name:"sched_wg_pipe" [| half_m + 1 |] in
      let opt_wg_pipe =
        {
          base_opt with
          LL.workgroup_shared = Set.singleton (module Tn) wg_pipe;
          pipelined = Map.singleton (module Tn) wg_pipe { LL.pt_depth = 2; pt_rotor = sym () };
        }
      in
      p "precondition: 2 * (half_m + 1) wraps to min_int" (2 * (half_m + 1) = Int.min_value);
      expect_user_error ~what:"workgroup_memory_bytes refuses pipelined copies * bytes overflow"
        ~substrings:[ "sched_wg_pipe"; "pipelined workgroup-shared byte size"; "overflows int" ]
        (fun () -> Sched.workgroup_memory_bytes ~capabilities:caps_plain opt_wg_pipe);

      (* Two workgroup_shared tiles whose sum overflows int. *)
      let wg1 = make_node ~prec:Ops.byte ~name:"sched_wg1" [| over_half |] in
      let wg2 = make_node ~prec:Ops.byte ~name:"sched_wg2" [| over_half |] in
      let opt_wg_sum =
        { base_opt with LL.workgroup_shared = Set.of_list (module Tn) [ wg1; wg2 ] }
      in
      expect_user_error ~what:"workgroup_memory_bytes refuses running sum overflow"
        ~substrings:[ "Schedule.workgroup_memory_bytes"; "sched_wg2"; "overflows int" ] (fun () ->
          Sched.workgroup_memory_bytes ~capabilities:caps_plain opt_wg_sum);
      let wg_limits = { BI.no_hardware_limits with max_workgroup_memory_bytes = Some 49152 } in
      expect_user_error ~what:"check_hardware_limits refuses workgroup sum overflow (never fits)"
        ~substrings:[ "Schedule.workgroup_memory_bytes"; "sched_wg2"; "overflows int" ] (fun () ->
          Sched.check_hardware_limits ~name:"wg_gate" ~limits:wg_limits ~capabilities:caps_plain
            opt_wg_sum);

      (* Aligned workgroup refusals through workgroup_memory_bytes still name the offending node. *)
      let wg_m1 = make_node ~prec:Ops.byte ~name:"sched_wg_m1" [| m - 3 |] in
      let wg_m2 = make_node ~prec:Ops.byte ~name:"sched_wg_m2" [| 1 |] in
      let opt_wg_alloc4_sum =
        { base_opt with LL.workgroup_shared = Set.of_list (module Tn) [ wg_m1; wg_m2 ] }
      in
      expect_user_error ~what:"workgroup_memory_bytes names node on alloc-aligned sum overflow"
        ~substrings:[ "Schedule.workgroup_memory_bytes"; "sched_wg_m2"; "overflows int" ] (fun () ->
          Sched.workgroup_memory_bytes ~capabilities:caps_alloc4 opt_wg_alloc4_sum);
      let wg_m_single = make_node ~prec:Ops.byte ~name:"sched_wg_m_single" [| m - 1 |] in
      let opt_wg_alloc4_single =
        { base_opt with LL.workgroup_shared = Set.singleton (module Tn) wg_m_single }
      in
      expect_user_error
        ~what:"workgroup_memory_bytes names node on alloc-alignment rounding overflow"
        ~substrings:[ "Schedule.workgroup_memory_bytes"; "sched_wg_m_single"; "overflows int" ]
        (fun () -> Sched.workgroup_memory_bytes ~capabilities:caps_alloc4 opt_wg_alloc4_single);
      let wg_h1 = make_node ~prec:Ops.byte ~name:"sched_wg_h1" [| m - 15 |] in
      let wg_h2 = make_node ~prec:Ops.byte ~name:"sched_wg_h2" [| 1 |] in
      let opt_wg_start16_sum =
        { base_opt with LL.workgroup_shared = Set.of_list (module Tn) [ wg_h1; wg_h2 ] }
      in
      expect_user_error ~what:"workgroup_memory_bytes names node on start-aligned sum overflow"
        ~substrings:[ "Schedule.workgroup_memory_bytes"; "sched_wg_h2"; "overflows int" ] (fun () ->
          Sched.workgroup_memory_bytes ~capabilities:caps_start16 opt_wg_start16_sum);
      let wg_h_single = make_node ~prec:Ops.byte ~name:"sched_wg_h_single" [| m - 4 |] in
      let opt_wg_start16_single =
        { base_opt with LL.workgroup_shared = Set.singleton (module Tn) wg_h_single }
      in
      expect_user_error
        ~what:"workgroup_memory_bytes names node on start-alignment rounding overflow"
        ~substrings:[ "Schedule.workgroup_memory_bytes"; "sched_wg_h_single"; "overflows int" ]
        (fun () -> Sched.workgroup_memory_bytes ~capabilities:caps_start16 opt_wg_start16_single);

      (* Zero-extent workgroup_shared control. *)
      let wg_zero = make_node ~prec:Ops.double ~name:"sched_wg_zero" [| m; 0 |] in
      let opt_wg_zero = { base_opt with LL.workgroup_shared = Set.singleton (module Tn) wg_zero } in
      p "workgroup_memory_bytes: zero-extent with max_int peer returns 0"
        (Sched.workgroup_memory_bytes ~capabilities:caps_plain opt_wg_zero = 0);

      (* thread_private_bytes: two Local nodes whose sum overflows int. *)
      let loc1 = make_node ~prec:Ops.byte ~name:"sched_loc1" [| over_half |] in
      let loc2 = make_node ~prec:Ops.byte ~name:"sched_loc2" [| over_half |] in
      let priv_out = make_node ~prec:Ops.byte ~name:"sched_priv_out" [| 1 |] in
      Tn.update_memory_mode loc1 Tn.Local (Site "99:test-setup");
      Tn.update_memory_mode loc2 Tn.Local (Site "99:test-setup");
      materialize priv_out;
      let opt_priv_sum =
        optimize_pure ~materialized:[ priv_out ] ~name:"sched_priv_sum"
          (seq (zero loc1)
             (seq (zero loc2)
                (set priv_out
                   [| fixed 0 |]
                   (add_own (get loc1 [| fixed 0 |]) (get loc2 [| fixed 0 |])))))
      in
      let check_priv_sum_refused ~what f =
        match f () with
        | _ ->
            Stdio.eprintf "UNEXPECTED ACCEPT (%s)\n" what;
            p (what ^ ": refused with User_error naming node") false
        | exception Utils.User_error msg ->
            let ok =
              String.is_substring msg ~substring:"Schedule.thread_private_bytes"
              && String.is_substring msg ~substring:"overflows int"
              && (String.is_substring msg ~substring:"sched_loc1"
                 || String.is_substring msg ~substring:"sched_loc2")
            in
            if not ok then Stdio.eprintf "UNEXPECTED MESSAGE (%s): %s\n" what msg;
            p (what ^ ": refused with User_error naming node") ok
        | exception exn ->
            Stdio.eprintf "UNEXPECTED EXN (%s): %s\n" what (Exn.to_string exn);
            p (what ^ ": refused with User_error naming node") false
      in
      check_priv_sum_refused ~what:"thread_private_bytes refuses running sum overflow" (fun () ->
          Sched.thread_private_bytes opt_priv_sum);
      let priv_limits = { BI.no_hardware_limits with max_thread_private_bytes = Some 4096 } in
      check_priv_sum_refused ~what:"check_hardware_limits refuses thread_private sum overflow"
        (fun () ->
          Sched.check_hardware_limits ~name:"priv_gate" ~limits:priv_limits ~capabilities:caps_plain
            opt_priv_sum);

      (* thread_private_bytes: zero-extent Local node returns 0. *)
      let loc_zero = make_node ~prec:Ops.double ~name:"sched_loc_zero" [| m; 0 |] in
      Tn.update_memory_mode loc_zero Tn.Local (Site "99:test-setup");
      let opt_priv_zero = optimize_pure ~name:"sched_priv_zero" (zero loc_zero) in
      p "thread_private_bytes: zero-extent with max_int peer returns 0"
        (Sched.thread_private_bytes opt_priv_zero = 0));

  Stdio.printf "\n=== Ndarray: create_array and init_array ===\n";
  let wrap_zero_dims = [| 1 lsl 21; 1 lsl 21; 1 lsl 21 |] in
  let check_nd_refused ~what ~debug ~substrings f =
    let before = Nd.get_used_memory () in
    expect_user_error ~what ~substrings:(debug :: substrings) f;
    let after = Nd.get_used_memory () in
    p (what ^ ": used_memory unchanged") (after = before)
  in
  (* Both products would match a positive payload of 60 bytes. A closed descriptor ensures even the
     unchecked path cannot actually map it. *)
  let ic = Stdlib.open_in_bin "ocannl_config" in
  Stdlib.close_in ic;
  let counts = Nd.ingestion_counts () in
  let ingest prec dims =
    Nd.ingest_payload ~debug:"overflow" prec ~dims ~byte_offset:0 ~nbytes:60 ic
  in
  expect_user_error ~what:"ingest rejects a wrapped element count"
    ~substrings:[ "Ndarray.ingest_payload"; "element count"; "overflows int" ] (fun () ->
      ingest Ops.byte [| 4; half_m + 16 |]);
  expect_user_error ~what:"ingest rejects a wrapped byte count"
    ~substrings:[ "Ndarray.ingest_payload"; "byte size"; "overflows int" ] (fun () ->
      ingest Ops.single [| half_m + 16 |]);
  p "ingest refuses before counting a mapping or decoding"
    (Stdlib.( = ) counts (Nd.ingestion_counts ()));
  check_nd_refused ~what:"Ndarray.create_array refuses element-count overflow" ~debug:"nd_wrap_elem"
    ~substrings:[ "element count"; "overflows int" ] (fun () ->
      Nd.create_array ~debug:"nd_wrap_elem" Ops.single ~dims:wrap_zero_dims ~padding:None);
  check_nd_refused ~what:"Ndarray.init_array refuses element-count overflow" ~debug:"nd_init_elem"
    ~substrings:[ "element count"; "overflows int" ] (fun () ->
      Nd.init_array ~debug:"nd_init_elem" Ops.single ~dims:wrap_zero_dims ~padding:None ~f:(fun _ ->
          0.0));
  check_nd_refused ~what:"Ndarray.create_array refuses byte-size overflow" ~debug:"nd_wrap_bytes"
    ~substrings:[ "byte size"; "overflows int" ] (fun () ->
      Nd.create_array ~debug:"nd_wrap_bytes" Ops.single ~dims:[| half_m |] ~padding:None);
  check_nd_refused ~what:"Ndarray.init_array refuses byte-size overflow" ~debug:"nd_init_bytes"
    ~substrings:[ "byte size"; "overflows int" ] (fun () ->
      Nd.init_array ~debug:"nd_init_bytes" Ops.single ~dims:[| half_m |] ~padding:None ~f:(fun _ ->
          0.0));
  check_nd_refused ~what:"Ndarray.create_array refuses negative extent with zero peer"
    ~debug:"nd_neg_dim" ~substrings:[ "negative extent" ] (fun () ->
      Nd.create_array ~debug:"nd_neg_dim" Ops.single ~dims:[| -1; 0 |] ~padding:None);
  check_nd_refused ~what:"Ndarray.init_array refuses negative extent with zero peer"
    ~debug:"nd_init_neg" ~substrings:[ "negative extent" ] (fun () ->
      Nd.init_array ~debug:"nd_init_neg" Ops.single ~dims:[| -1; 0 |] ~padding:None ~f:(fun _ ->
          0.0));

  (* Zero-extent with large peer dims: order-independent acceptance, 0 bytes accounted, callback
     never called. *)
  List.iter
    [ ("trailing zero", [| m; 2; 0 |]); ("leading zero", [| 0; m; 2 |]) ]
    ~f:(fun (label, dims) ->
      let before = Nd.get_used_memory () in
      let arr = Nd.create_array ~debug:"nd_zero_peer" Ops.double ~dims ~padding:None in
      let after_create = Nd.get_used_memory () in
      let calls = ref 0 in
      let init_arr =
        Nd.init_array ~debug:"nd_init_zero_peer" Ops.double ~dims ~padding:None ~f:(fun _ ->
            Int.incr calls;
            1.0)
      in
      let after_init = Nd.get_used_memory () in
      ignore (Sys.opaque_identity (arr, init_arr));
      pf "Ndarray.create_array (%s with max_int peer): accepted with 0 bytes accounted" label
        (Array.equal Int.equal (Nd.dims arr) dims && after_create = before);
      pf "Ndarray.init_array (%s with max_int peer): accepted with 0 bytes and 0 callback calls"
        label
        (Array.equal Int.equal (Nd.dims init_arr) dims && after_init = before && !calls = 0));

  (* Small positive control: gauge increases by exact byte size while array stays live. *)
  let before_small = Nd.get_used_memory () in
  let small_arr =
    Nd.init_array ~debug:"nd_small_ok" Ops.single ~dims:[| 4 |] ~padding:None ~f:(fun idx ->
        Float.of_int (idx.(0) + 1))
  in
  let after_small = Nd.get_used_memory () in
  let v3 = Nd.get_as_float small_arr [| 3 |] in
  ignore (Sys.opaque_identity small_arr);
  p "Ndarray.init_array positive control: accounts exact 16 bytes and writes values"
    (after_small - before_small = 16 && Float.equal v3 4.0)
