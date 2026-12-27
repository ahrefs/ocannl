(* ahrefs/ocannl#2687: pin the five Low_level child-map boundaries whose sabotage controls in
   staging#2554 survived the pre-existing suite: (a) CSE does not enter [Tile_mma] (outer and inner
   statement walks); (b) CSE gives a [Set_dynamic]'s index and value separate scopes
   (ahrefs/ocannl#2744); (d) [Ll_test.single_trip_loops] stays at statement positions (keeps
   [Local_scope] bodies and [Tile_mma] fallbacks untouched); (e) [Low_level.seed_first_write]'s
   statement walk stays at statement positions (does not enter scalar positions of other
   statements); (f) [hosted_constant_inits_to_link_time] keeps an emptied [Scan_loop] rather than
   collapsing it to [Noop]. *)

open Base
module LL = Ir.Low_level
module Tn = Ir.Tnode
module Ops = Ir.Ops
module Idx = Ir.Indexing
module Ll = Ll_test
module Generated = Test_utils.Generated
open Verdict.Claims

let () = Utils.settings.output_debug_files_in_build_directory <- true
let backend_name = String.lowercase (Utils.get_global_arg ~arg_name:"backend" ~default:"")
let () = Generated.init ~backend_name
let n = 4
let mk = Ll.node_factory ~first_id:26870 ~dims:[| n |] ()

let count_scopes_and_reads llc =
  (Ll.count_scopes llc, Ll.count_scalar llc ~f:(function LL.Get_local _ -> true | _ -> false))

let loop_extents_of sym llc =
  List.filter_map (Ll.loop_sites llc) ~f:(fun (site : Ll.loop_site) ->
      Option.some_if (Idx.equal_symbol site.ls_index sym) site.ls_extent)

let count_reads_of_scalar tn llsc =
  let count = ref 0 in
  Ll.walk_scalar llsc ~on_scalar:(function
    | LL.Get (tn', _) when Tn.equal tn tn' -> Int.incr count
    | _ -> ());
  !count

(* --- (a) CSE does not enter Tile_mma (outer and inner walks) --- *)
let () =
  let a = mk "cse_mma_a"
  and b = mk "cse_mma_b"
  and d = mk "cse_mma_d"
  and out = mk "cse_mma_out"
  and tmp = mk ~dims:[| 1 |] "cse_mma_tmp"
  and outer_tmp = mk ~dims:[| 1 |] "cse_mma_outer" in
  let i = Ll.sym () and lane = Ll.sym () in
  let dup id = Ll.scope ~id tmp (Ll.add (Ll.get a [| Ll.iter i |]) (Ll.c 1.)) in
  let sc1 = dup (LL.get_scope tmp) and sc2 = dup (LL.get_scope tmp) in
  let fallback = Ll.loop_n i n (Ll.set_at d (Ll.iter i) (Ll.add sc1 sc2)) in
  let tile =
    Ll.tile_mma ~lane
      ~d:(d, [| Ll.fixed 0 |])
      ~a:(a, [| Ll.fixed 0 |])
      ~b:(b, [| Ll.fixed 0 |])
      fallback
  in
  (* Positive control: the bare fallback holds a real CSE-eligible duplicate. *)
  let fb_cse = LL.eliminate_common_subexpressions fallback in
  let fb_scopes, fb_reads = count_scopes_and_reads fb_cse in
  p "(a) bare fallback deduplicates the second Local_scope into Get_local"
    (fb_scopes = 1 && fb_reads = 1);
  (* Outer walk boundary: top-level Tile_mma is opaque. *)
  let tile_cse = LL.eliminate_common_subexpressions tile in
  let outer_scopes, outer_reads = count_scopes_and_reads tile_cse in
  p "(a) CSE outer walk returns Tile_mma physically unchanged" (phys_equal tile_cse tile);
  p "(a) CSE outer walk leaves both duplicate Local_scopes inside Tile_mma's fallback"
    (outer_scopes = 2 && outer_reads = 0);
  (* Inner walk boundary: Tile_mma inside a Local_scope body is also opaque. *)
  let outer_id = LL.get_scope outer_tmp in
  let wrapped =
    Ll.set_at out (Ll.fixed 0)
      (Ll.scope_of outer_id (Ll.seq tile (LL.Set_local (outer_id, Ll.c 1.))))
  in
  let wrapped_cse = LL.eliminate_common_subexpressions wrapped in
  let nested_tile = ref None in
  Ll.walk wrapped_cse ~on_stmt:(function LL.Tile_mma _ as t -> nested_tile := Some t | _ -> ());
  let inner_same, inner_scopes, inner_reads =
    match !nested_tile with
    | Some t ->
        let s, r = count_scopes_and_reads t in
        (phys_equal t tile, s, r)
    | None -> (false, -1, -1)
  in
  p "(a) CSE inner walk returns a nested Tile_mma physically unchanged" inner_same;
  p "(a) CSE inner walk leaves both duplicate Local_scopes inside the nested Tile_mma"
    (inner_scopes = 2 && inner_reads = 0)

(* --- (b) CSE gives each scalar of a Set_dynamic its own scope (ahrefs/ocannl#2744) --- *)

(* (b1) The one shape that used to reach CSE's inner [Set_dynamic] case, a scatter inside a
   [Local_scope] body, is impure: the pipeline's entry gate refuses it before CSE runs. *)
let () =
  let a = mk "cse_dyn_a"
  and tbl = mk "cse_dyn_tbl"
  and out = mk "cse_dyn_out"
  and outer_tmp = mk ~dims:[| 1 |] "cse_dyn_outer" in
  let i = Ll.sym () in
  let outer_id = LL.get_scope outer_tmp in
  let scatter_stmt =
    Ll.scatter ~tn:tbl
      ~idcs:[| Ll.fixed 0 |]
      ~dyn_axis:0
      ~dyn_value:(Ll.get a [| Ll.iter i |], Ll.single)
      (Ll.c 2.)
  in
  let prog =
    Ll.loop_n i n
      (Ll.set_at out (Ll.iter i)
         (Ll.scope_of outer_id (Ll.seq scatter_stmt (LL.Set_local (outer_id, Ll.c 1.)))))
  in
  let refused =
    match LL.validate_scope_bodies prog with
    | () -> false
    | exception Invalid_argument msg -> String.is_substring msg ~substring:"Set_dynamic writes"
  in
  p "(b1) validate_scope_bodies refuses a Set_dynamic inside a Local_scope body" refused

(* (b2) The guarded scatter [rewrite_one_hot_reductions] mints binds pure unconditional
   [Local_scope]s in its index expression once ahead of the [If] via a fresh [Declare_local] +
   [Set_local] holding the original [Local_scope] (ahrefs/ocannl#2816), computing the index once per
   position rather than once for the guard and once for the scatter, while keeping the [Local_scope]
   out of the [If] condition so narrow-float index reductions keep their widened accumulator
   residency ([C_syntax.scope_census]). Both the scatter's and its read-back gather's dynamic
   indices become [Get_local] of that hoisted local, keeping them structurally equal so
   [stmt_write_for_read] still records the gather as the scatter's own read-modify-write
   ([a_stmt_write], gh-ocannl-1244). *)
let () =
  let count_var_decls ~src (id : LL.scope_id) =
    let prefix = Scope_emission.local_prefix id.LL.scope_id in
    match Generated.extension () with
    | (".c" | ".metal") as ext ->
        let { Generated.declared; unrecognized } =
          Generated.declarations ~metal:(String.equal ext ".metal") src
        in
        List.iter unrecognized ~f:(fun (line, text) ->
            Stdlib.Printf.eprintf "unrecognized declaration on line %d: %s\n" line text);
        if List.is_empty unrecognized then
          List.count declared ~f:(fun d ->
              match d.site with
              | Variable -> String.is_prefix d.ident ~prefix
              | Typedef | Parameter -> false)
        else -1
    | _ ->
        String.split_lines (Generated.main_logic src)
        |> List.count ~f:(fun line -> Scope_emission.declares ~prefix (String.lstrip line))
  in
  let scopes_of tn llc =
    let ids = ref [] in
    Ll.walk llc ~on_scope:(fun id -> if Tn.equal id.tn tn then ids := id :: !ids);
    List.dedup_and_sort !ids ~compare:LL.Scope_id.compare
  in
  let if_cond_reads_local target llc =
    let found = ref false in
    Ll.walk llc ~on_stmt:(function
      | LL.If { cond = c, _; _ } ->
          Ll.walk_scalar c ~on_scalar:(function
            | LL.Get_local id when LL.equal_scope_id id target -> found := true
            | _ -> ())
      | _ -> ());
    !found
  in
  let positions = 4 and classes = 4 and parts = 2 in
  let labels = mk ~dims:[| positions; parts |] "cse_oh_labels"
  and g = mk ~dims:[| positions |] "cse_oh_g"
  and idx = mk ~dims:[| positions |] "cse_oh_idx"
  and tbl = mk ~dims:[| classes |] "cse_oh_tbl" in
  let i = Ll.sym () and j = Ll.sym () and i' = Ll.sym () and k = Ll.sym () in
  (* The index is a reduction, so its inlined computation is a loop: a scope that cannot collapse
     into an expression. *)
  let raw =
    Ll.seq
      (Ll.loop_n i positions
         (Ll.seq
            (Ll.set_at idx (Ll.iter i) (Ll.c 0.))
            (Ll.loop_n j parts
               (Ll.set_at idx (Ll.iter i)
                  (Ll.add (Ll.get idx [| Ll.iter i |]) (Ll.get labels [| Ll.iter i; Ll.iter j |]))))))
      (Ll.loop_n i' positions
         (Ll.loop_n k classes
            (Ll.set_at tbl (Ll.iter k)
               (Ll.add
                  (Ll.get tbl [| Ll.iter k |])
                  (Ll.mul
                     (Ll.cmp_at Ll.single Ops.Cmpeq (Ll.embed k) (Ll.get idx [| Ll.iter i' |]))
                     (Ll.get g [| Ll.iter i' |]))))))
  in
  let o =
    Ll.optimize
      ~requests:(List.concat_map [ labels; g; tbl ] ~f:Ll_test.stored @ Ll_test.inlined idx)
      ~name:"cmb_cse_one_hot" raw
  in
  let scatters = ref [] in
  Ll.walk o.LL.llc ~on_stmt:(function
    | LL.Set_dynamic { dyn_value; llsc; _ } -> scatters := (dyn_value, llsc) :: !scatters
    | _ -> ());
  let gather_values llsc =
    let vs = ref [] in
    Ll.walk_scalar llsc ~on_scalar:(function
      | LL.Get_dynamic { tn; dyn_value; _ } when Tn.equal tn tbl -> vs := dyn_value :: !vs
      | _ -> ());
    !vs
  in
  let declared_idx_ids = ref [] in
  Ll.walk o.LL.llc ~on_stmt:(function
    | LL.Declare_local { id; _ } when Tn.equal id.tn idx ->
        declared_idx_ids := id :: !declared_idx_ids
    | _ -> ());
  let idx_scopes = scopes_of idx o.LL.llc in
  let bound_idx_id = ref None in
  (match !scatters with
  | [ (((dv, _) as dyn_value), llsc) ] ->
      (match dv with LL.Get_local id when Tn.equal id.tn idx -> bound_idx_id := Some id | _ -> ());
      p "(b2) the guarded scatter binds its inlined index via Declare_local ahead of the If"
        (match (dv, idx_scopes) with
        | LL.Get_local id, [ scope_id ] ->
            Tn.equal id.tn idx
            && List.exists !declared_idx_ids ~f:(LL.equal_scope_id id)
            && (not (LL.equal_scope_id id scope_id))
            && not (if_cond_reads_local scope_id o.LL.llc)
        | _ -> false);
      p_exists "(b2) its read-back gather keeps an index structurally equal to the scatter's"
        (gather_values llsc) ~f:(LL.equal_scalar_arg dyn_value)
  | _ -> p "(b2) the one-hot reduction is rewritten to a single scatter" false);
  let accs, _ = LL.affine_relations o.LL.llc in
  p_exists "(b2) the gather is recorded as the scatter's own read-modify-write" accs
    ~f:(fun (a : _ Ir.Affine.access) ->
      Tn.equal a.a_tn tbl && (not a.a_write) && Option.is_some a.a_dyn_axis
      && Option.is_some a.a_stmt_write);
  (* Executed against the materialized run of the dense loop: class 3 is selected twice and
     accumulates both, class 0 once, and index 4 lies past the table, contributing nothing. *)
  let labels_v = [| 1.; 2.; 0.; 0.; 2.; 2.; 3.; 0. |]
  and g_v = [| 10.; 200.; 3000.; 40000. |]
  and tbl_v = [| 1.; 2.; 3.; 4. |] in
  let mem = Ll.interp_memory [ (labels, labels_v); (g, g_v); (tbl, tbl_v) ] in
  Ll.interpret mem raw;
  let expected = Hashtbl.find_exn mem tbl in
  let got =
    List.hd_exn
      (Ll.execute ~name:"cmb_cse_one_hot" o
         ~seed:[ (labels, labels_v); (g, g_v); (tbl, tbl_v) ]
         ~read:[ tbl ])
  in
  p_all2 "(b2) the compiled scatter matches the dense one-hot loop" got expected ~f:Float.equal;
  (* Census of index-scope definitions in the emitted kernel: once per position, not twice. *)
  let src = Generated.read "cmb_cse_one_hot" in
  let def_count = match idx_scopes with [ scope_id ] -> count_var_decls ~src scope_id | _ -> -1 in
  p "(b2) emitted code defines the guarded scatter's index scope once" (def_count = 1);
  let bound_def_count =
    match !bound_idx_id with Some id -> count_var_decls ~src id | None -> -1
  in
  p "(b2) emitted code defines the hoisted scatter index binding once" (bound_def_count = 1);
  (* Compound index expression ([idx + 1]): the inner [Local_scope] is still bound once ahead of the
     [If], keeping scatter and gather structurally equal and matching the dense loop. *)
  let labels2 = mk ~dims:[| positions; parts |] "cse_oh2_labels"
  and g2 = mk ~dims:[| positions |] "cse_oh2_g"
  and idx2 = mk ~dims:[| positions |] "cse_oh2_idx"
  and tbl2 = mk ~dims:[| classes |] "cse_oh2_tbl" in
  let i2 = Ll.sym () and j2 = Ll.sym () and i2' = Ll.sym () and k2 = Ll.sym () in
  let raw2 =
    Ll.seq
      (Ll.loop_n i2 positions
         (Ll.seq
            (Ll.set_at idx2 (Ll.iter i2) (Ll.c 0.))
            (Ll.loop_n j2 parts
               (Ll.set_at idx2 (Ll.iter i2)
                  (Ll.add
                     (Ll.get idx2 [| Ll.iter i2 |])
                     (Ll.get labels2 [| Ll.iter i2; Ll.iter j2 |]))))))
      (Ll.loop_n i2' positions
         (Ll.loop_n k2 classes
            (Ll.set_at tbl2 (Ll.iter k2)
               (Ll.add
                  (Ll.get tbl2 [| Ll.iter k2 |])
                  (Ll.mul
                     (Ll.cmp_at Ll.single Ops.Cmpeq (Ll.embed k2)
                        (Ll.add (Ll.get idx2 [| Ll.iter i2' |]) (Ll.c 1.)))
                     (Ll.get g2 [| Ll.iter i2' |]))))))
  in
  let o2 =
    Ll.optimize
      ~requests:(List.concat_map [ labels2; g2; tbl2 ] ~f:Ll_test.stored @ Ll_test.inlined idx2)
      ~name:"cmb_cse_one_hot_compound" raw2
  in
  let idx2_scopes = scopes_of idx2 o2.LL.llc in
  let compound_eq = ref false in
  Ll.walk o2.LL.llc ~on_stmt:(function
    | LL.Set_dynamic { dyn_value; llsc; _ } ->
        Ll.walk_scalar llsc ~on_scalar:(function
          | LL.Get_dynamic { tn; dyn_value = gdv; _ } when Tn.equal tn tbl2 ->
              if LL.equal_scalar_arg dyn_value gdv then compound_eq := true
          | _ -> ())
    | _ -> ());
  p "(b2) compound scatter index keeps scatter and gather indices structurally equal" !compound_eq;
  let labels2_v = [| 0.; 1.; -1.; 0.; 1.; 2.; 2.; 0. |] in
  let mem2 = Ll.interp_memory [ (labels2, labels2_v); (g2, g_v); (tbl2, tbl_v) ] in
  Ll.interpret mem2 raw2;
  let expected2 = Hashtbl.find_exn mem2 tbl2 in
  let got2 =
    List.hd_exn
      (Ll.execute ~name:"cmb_cse_one_hot_compound" o2
         ~seed:[ (labels2, labels2_v); (g2, g_v); (tbl2, tbl_v) ]
         ~read:[ tbl2 ])
  in
  p_all2 "(b2) compiled compound-index scatter matches the dense one-hot loop" got2 expected2
    ~f:Float.equal;
  let src2 = Generated.read "cmb_cse_one_hot_compound" in
  let def_count2 =
    match idx2_scopes with [ scope_id ] -> count_var_decls ~src:src2 scope_id | _ -> -1
  in
  p "(b2) emitted code defines the compound scatter's index scope once" (def_count2 = 1);
  (* Narrow-precision (bfloat16) index reductions under the active backend's accumulator residency
     ([Ll.backend_accum_prec Ops.bfloat16]). The first routine exercises: - [256, 1, -256] and [512,
     2, -512]: cancel to 0 under per-step bf16 rounding, and sum to 1 and 2 under widened f32
     accumulation; - [1, 3/1024, -4/1024]: sums to 1023/1024 in f32 (non-integral, rejected by the
     guard), whereas narrowing the hoisted carrier to bf16 rounds it to 1 and wrongly scatters to
     row 1. The second routine (260 classes) distinguishes a single-precision carrier from a bf16
     carrier above 256: [256, 2, -1] sums to 257 (bf16 rounds to 256) and [256, 1, 2] sums to 259
     (bf16 rounds to 260, out of range). *)
  let bf_accum_prec = Ll.backend_accum_prec Ops.bfloat16 in
  let expected_bf_scatter ~num_classes ~init_tbl ~labels_rows ~g_vals =
    let tbl = Array.copy init_tbl in
    let step acc x = Ops.round_to_prec bf_accum_prec (acc +. Ops.round_to_prec Ops.bfloat16 x) in
    Array.iteri g_vals ~f:(fun pos gv ->
        let sum = List.fold labels_rows.(pos) ~init:0. ~f:step in
        let trunc = Float.round_towards_zero sum in
        if Float.(sum >= 0. && sum < Float.of_int num_classes && Float.equal sum trunc) then
          let r = Int.of_float trunc in
          tbl.(r) <- tbl.(r) +. gv);
    tbl
  in
  let mk_bf = Ll.node_factory ~prec:Ops.bfloat16 ~first_id:26890 ~dims:[| 1 |] () in
  let bf_pos = 3 and bf_parts = 3 in
  let labels_bf = mk_bf ~dims:[| bf_pos; bf_parts |] "cse_oh_bf_labels"
  and idx_bf = mk_bf ~dims:[| bf_pos |] "cse_oh_bf_idx"
  and g_bf = mk ~dims:[| bf_pos |] "cse_oh_bf_g"
  and tbl_bf = mk ~dims:[| classes |] "cse_oh_bf_tbl" in
  let ib = Ll.sym () and jb = Ll.sym () and ib' = Ll.sym () and kb = Ll.sym () in
  let raw_bf =
    Ll.seq
      (Ll.loop_n ib bf_pos
         (Ll.seq
            (Ll.set_at idx_bf (Ll.iter ib) (Ll.c 0.))
            (Ll.loop_n jb bf_parts
               (Ll.set_at idx_bf (Ll.iter ib)
                  (Ll.add_own
                     (Ll.get idx_bf [| Ll.iter ib |])
                     (Ll.get labels_bf [| Ll.iter ib; Ll.iter jb |]))))))
      (Ll.loop_n ib' bf_pos
         (Ll.loop_n kb classes
            (Ll.set_at tbl_bf (Ll.iter kb)
               (Ll.add
                  (Ll.get tbl_bf [| Ll.iter kb |])
                  (Ll.mul
                     (Ll.cmp_at Ll.single Ops.Cmpeq (Ll.embed kb) (Ll.get idx_bf [| Ll.iter ib' |]))
                     (Ll.get g_bf [| Ll.iter ib' |]))))))
  in
  let o_bf =
    Ll.optimize
      ~requests:
        (List.concat_map [ labels_bf; g_bf; tbl_bf ] ~f:Ll_test.stored @ Ll_test.inlined idx_bf)
      ~name:"cmb_cse_one_hot_bf16" raw_bf
  in
  let bf_scopes = scopes_of idx_bf o_bf.LL.llc in
  p "(b2) bf16 index reduction scope is not read directly by any If condition"
    (match bf_scopes with
    | [ scope_id ] -> not (if_cond_reads_local scope_id o_bf.LL.llc)
    | _ -> false);
  let labels_bf_rows =
    [| [ 256.; 1.; -256. ]; [ 512.; 2.; -512. ]; [ 1.; 3. /. 1024.; -4. /. 1024. ] |]
  in
  let labels_bf_v = Array.concat_map labels_bf_rows ~f:Array.of_list
  and g_bf_v = [| 10.; 200.; 3000. |] in
  let expected_bf =
    expected_bf_scatter ~num_classes:classes ~init_tbl:tbl_v ~labels_rows:labels_bf_rows
      ~g_vals:g_bf_v
  in
  let got_bf =
    List.hd_exn
      (Ll.execute ~name:"cmb_cse_one_hot_bf16" o_bf
         ~seed:[ (labels_bf, labels_bf_v); (g_bf, g_bf_v); (tbl_bf, tbl_v) ]
         ~read:[ tbl_bf ])
  in
  p_all2 "(b2) bf16 index reduction matches active accumulator residency without premature rounding"
    got_bf expected_bf ~f:Float.equal;
  let src_bf = Generated.read "cmb_cse_one_hot_bf16" in
  let def_count_bf =
    match bf_scopes with [ scope_id ] -> count_var_decls ~src:src_bf scope_id | _ -> -1
  in
  p "(b2) emitted code defines the bf16 scatter's index scope once" (def_count_bf = 1);
  let wide_classes = 260 and bf2_pos = 2 in
  let labels_bf2 = mk_bf ~dims:[| bf2_pos; bf_parts |] "cse_oh_bf2_labels"
  and idx_bf2 = mk_bf ~dims:[| bf2_pos |] "cse_oh_bf2_idx"
  and g_bf2 = mk ~dims:[| bf2_pos |] "cse_oh_bf2_g"
  and tbl_bf2 = mk ~dims:[| wide_classes |] "cse_oh_bf2_tbl" in
  let ib2 = Ll.sym () and jb2 = Ll.sym () and ib2' = Ll.sym () and kb2 = Ll.sym () in
  let raw_bf2 =
    Ll.seq
      (Ll.loop_n ib2 bf2_pos
         (Ll.seq
            (Ll.set_at idx_bf2 (Ll.iter ib2) (Ll.c 0.))
            (Ll.loop_n jb2 bf_parts
               (Ll.set_at idx_bf2 (Ll.iter ib2)
                  (Ll.add_own
                     (Ll.get idx_bf2 [| Ll.iter ib2 |])
                     (Ll.get labels_bf2 [| Ll.iter ib2; Ll.iter jb2 |]))))))
      (Ll.loop_n ib2' bf2_pos
         (Ll.loop_n kb2 wide_classes
            (Ll.set_at tbl_bf2 (Ll.iter kb2)
               (Ll.add
                  (Ll.get tbl_bf2 [| Ll.iter kb2 |])
                  (Ll.mul
                     (Ll.cmp_at Ll.single Ops.Cmpeq (Ll.embed kb2)
                        (Ll.get idx_bf2 [| Ll.iter ib2' |]))
                     (Ll.get g_bf2 [| Ll.iter ib2' |]))))))
  in
  let o_bf2 =
    Ll.optimize
      ~requests:
        (List.concat_map [ labels_bf2; g_bf2; tbl_bf2 ] ~f:Ll_test.stored @ Ll_test.inlined idx_bf2)
      ~name:"cmb_cse_one_hot_bf16_hi" raw_bf2
  in
  let bf2_scopes = scopes_of idx_bf2 o_bf2.LL.llc in
  let labels_bf2_rows = [| [ 256.; 2.; -1. ]; [ 256.; 1.; 2. ] |] in
  let labels_bf2_v = Array.concat_map labels_bf2_rows ~f:Array.of_list
  and g_bf2_v = [| 10.; 200. |]
  and tbl_bf2_v = Array.create ~len:wide_classes 0. in
  let expected_bf2 =
    expected_bf_scatter ~num_classes:wide_classes ~init_tbl:tbl_bf2_v ~labels_rows:labels_bf2_rows
      ~g_vals:g_bf2_v
  in
  let got_bf2 =
    List.hd_exn
      (Ll.execute ~name:"cmb_cse_one_hot_bf16_hi" o_bf2
         ~seed:[ (labels_bf2, labels_bf2_v); (g_bf2, g_bf2_v); (tbl_bf2, tbl_bf2_v) ]
         ~read:[ tbl_bf2 ])
  in
  p_all2 "(b2) bf16 index reduction above 256 preserves f32 carrier without rounding to 256 or 260"
    got_bf2 expected_bf2 ~f:Float.equal;
  let src_bf2 = Generated.read "cmb_cse_one_hot_bf16_hi" in
  let def_count_bf2 =
    match bf2_scopes with [ scope_id ] -> count_var_decls ~src:src_bf2 scope_id | _ -> -1
  in
  p "(b2) emitted code defines the above-256 bf16 scatter's index scope once" (def_count_bf2 = 1);
  (* Boundary checks: plain materialized [Get] index emits no [Declare_local] ahead of the [If], and
     an impure [Local_scope] index passed directly to [rewrite_one_hot_reductions] is never
     laundered to statement level. *)
  let plain_ids = mk ~dims:[| positions |] "cse_oh_plain_ids"
  and plain_tbl = mk ~dims:[| classes |] "cse_oh_plain_tbl"
  and impure_side = mk ~dims:[| positions |] "cse_oh_impure_side"
  and impure_idx = mk ~dims:[| positions |] "cse_oh_impure_idx"
  and impure_tbl = mk ~dims:[| classes |] "cse_oh_impure_tbl" in
  let pi = Ll.sym () and pk = Ll.sym () in
  let plain_raw =
    Ll.loop_n pi positions
      (Ll.loop_n pk classes
         (Ll.set_at plain_tbl (Ll.iter pk)
            (Ll.add
               (Ll.get plain_tbl [| Ll.iter pk |])
               (Ll.mul
                  (Ll.cmp_at Ll.single Ops.Cmpeq (Ll.embed pk) (Ll.get plain_ids [| Ll.iter pi |]))
                  (Ll.get g [| Ll.iter pi |])))))
  in
  let plain_rw = LL.rewrite_one_hot_reductions plain_raw in
  let plain_decls = ref 0 in
  Ll.walk plain_rw ~on_stmt:(function LL.Declare_local _ -> Int.incr plain_decls | _ -> ());
  p "(b2) plain Get scatter index emits no Declare_local" (!plain_decls = 0);
  let imp_i = Ll.sym () and imp_k = Ll.sym () in
  let imp_id = LL.get_scope impure_idx in
  let imp_scope =
    Ll.scope_of imp_id
      (Ll.seq (Ll.set_at impure_side (Ll.iter imp_i) (Ll.c 1.)) (LL.Set_local (imp_id, Ll.c 0.)))
  in
  let imp_raw =
    Ll.loop_n imp_i positions
      (Ll.loop_n imp_k classes
         (Ll.set_at impure_tbl (Ll.iter imp_k)
            (Ll.add
               (Ll.get impure_tbl [| Ll.iter imp_k |])
               (Ll.mul
                  (Ll.cmp_at Ll.single Ops.Cmpeq (Ll.embed imp_k) imp_scope)
                  (Ll.get g [| Ll.iter imp_i |])))))
  in
  let imp_rw = LL.rewrite_one_hot_reductions imp_raw in
  let imp_decls = ref 0 in
  Ll.walk imp_rw ~on_stmt:(function LL.Declare_local _ -> Int.incr imp_decls | _ -> ());
  p "(b2) impure Local_scope scatter index is not hoisted to Declare_local" (!imp_decls = 0);
  (* (b3) Pin ahrefs/ocannl#2744 directly: on a [Set_dynamic] whose index and read-back gather still
     hold a [Local_scope] (e.g. an unguarded scatter), CSE gives [dyn_value] and [llsc] separate
     scopes so the two indices stay structurally equal ([a_stmt_write], gh-ocannl-1244). *)
  let ung_idx = mk ~dims:[| positions |] "cse_oh_ung_idx"
  and ung_tbl = mk ~dims:[| classes |] "cse_oh_ung_tbl" in
  let ui = Ll.sym () in
  let ung_id = LL.get_scope ung_idx in
  let ung_scope =
    Ll.scope_of ung_id
      (Ll.seq
         (LL.Set_local (ung_id, Ll.c 0.))
         (LL.Set_local
            (ung_id, Ll.add (LL.Get_local ung_id) (Ll.get labels [| Ll.iter ui; Ll.fixed 0 |]))))
  in
  let ung_dyn = (ung_scope, Ll.single) in
  let ung_scatter =
    Ll.loop_n ui positions
      (Ll.scatter_add ~tn:ung_tbl
         ~idcs:[| Ll.fixed 0 |]
         ~dyn_axis:0 ~dyn_value:ung_dyn
         (Ll.get g [| Ll.iter ui |], Ll.single))
  in
  let ung_cse = LL.eliminate_common_subexpressions ung_scatter in
  let ung_sd_is_scope = ref false and ung_gd_eq = ref false in
  Ll.walk ung_cse ~on_stmt:(function
    | LL.Set_dynamic { dyn_value = (dv, _) as dyn_value; llsc; _ } ->
        (match dv with LL.Local_scope _ -> ung_sd_is_scope := true | _ -> ());
        Ll.walk_scalar llsc ~on_scalar:(function
          | LL.Get_dynamic { tn; dyn_value = gdv; _ } when Tn.equal tn ung_tbl ->
              if LL.equal_scalar_arg dyn_value gdv then ung_gd_eq := true
          | _ -> ())
    | _ -> ());
  p "(b3) CSE keeps Set_dynamic's index and read-back gather as structurally equal Local_scopes"
    (!ung_sd_is_scope && !ung_gd_eq);
  let ung_accs, _ = LL.affine_relations ung_cse in
  p_exists "(b3) unguarded scatter's gather stays recorded as the scatter's own read-modify-write"
    ung_accs ~f:(fun (a : _ Ir.Affine.access) ->
      Tn.equal a.a_tn ung_tbl && (not a.a_write) && Option.is_some a.a_dyn_axis
      && Option.is_some a.a_stmt_write)

(* --- (d) Ll_test.single_trip_loops stays at statement positions --- *)
let () =
  let out = mk "stl_out"
  and d = mk "stl_d"
  and a = mk "stl_a"
  and b = mk "stl_b"
  and acc_tn = mk ~dims:[| 1 |] "stl_acc" in
  let outer_s = Ll.sym () and inner_s = Ll.sym () and tile_s = Ll.sym () and lane = Ll.sym () in
  let scope_id = LL.get_scope acc_tn in
  let scope_body =
    Ll.seq
      (LL.Set_local (scope_id, Ll.c 0.))
      (Ll.loop_n inner_s n
         (LL.Set_local (scope_id, Ll.add (LL.Get_local scope_id) (Ll.tick inner_s))))
  in
  let scoped_set =
    Ll.set_at out (Ll.iter outer_s)
      (Ll.add (Ll.scope_of scope_id scope_body) (Ll.mul (Ll.c 100.) (Ll.embed outer_s)))
  in
  let scoped_prog = Ll.loop_n outer_s n scoped_set in
  let tile_fallback = Ll.loop_n tile_s n (Ll.set_at d (Ll.iter tile_s) (Ll.tick tile_s)) in
  let tile =
    Ll.tile_mma ~lane
      ~d:(d, [| Ll.fixed 0 |])
      ~a:(a, [| Ll.fixed 0 |])
      ~b:(b, [| Ll.fixed 0 |])
      tile_fallback
  in
  let full_prog = Ll.loop_n outer_s n (Ll.seq scoped_set tile) in
  let cut_full = Ll.single_trip_loops ~loops:(fun _ -> true) full_prog in
  let cut_scoped = Ll.single_trip_loops ~loops:(fun _ -> true) scoped_prog in
  let outer_extents = loop_extents_of outer_s cut_full
  and inner_extents = loop_extents_of inner_s cut_full
  and tile_extents = loop_extents_of tile_s cut_full in
  let kept_set = ref false and kept_tile = ref false in
  Ll.walk cut_full ~on_stmt:(function
    | s when phys_equal s scoped_set -> kept_set := true
    | s when phys_equal s tile -> kept_tile := true
    | _ -> ());
  p "(d) single_trip_loops cuts the selected statement-level loop to one trip"
    (List.equal Int.equal outer_extents [ 1 ]);
  p "(d) single_trip_loops keeps the loop inside a Local_scope body at its full trip count"
    (List.equal Int.equal inner_extents [ n ]);
  p "(d) single_trip_loops keeps the Set carrying the Local_scope physically" !kept_set;
  p "(d) single_trip_loops keeps the loop inside Tile_mma's fallback at its full trip count"
    (List.equal Int.equal tile_extents [ n ]);
  p "(d) single_trip_loops keeps the Tile_mma statement physically" !kept_tile;
  (* Executed check: outer_s runs 1 trip (cell 0), inner_s runs all 4 trips (1+2+3+4 = 10). *)
  let mem = Hashtbl.of_alist_exn (module Tn) [ (out, Array.create ~len:n (-7.)) ] in
  Ll.interpret mem cut_scoped;
  let got = Hashtbl.find_exn mem out in
  p_all2 "(d) executing the cut program runs all inner scope iterations on cell 0 only" got
    [| 10.; -7.; -7.; -7. |] ~f:Float.equal

(* --- (e) Low_level.seed_first_write does not enter scalar positions of other statements --- *)
let () =
  let tn = mk "sfw_tn" and other = mk "sfw_other" in
  let i = Ll.sym () in
  let ip = Ll.iprec () in
  (* Ops.Arg1 discards its second operand, so [affine_accesses] ignores these reads of [tn] and
     [zero_seed_candidate] still accepts the RMW on [tn]. A walker that enters scalar positions of
     other statements reaches these reads, bumping [substituted] past 1 and refusing the rewrite. *)
  let other_set =
    Ll.set_at other (Ll.iter i)
      (LL.Binop (Ops.Arg1, (Ll.tick i, Ll.single), (Ll.get tn [| Ll.iter i |], Ll.single)))
  in
  let guard_stmt =
    Ll.if_at ip (LL.Binop (Ops.Arg1, (Ll.ic 1, ip), (Ll.get tn [| Ll.iter i |], Ll.single))) LL.Noop
  in
  let stmt =
    Ll.loop_n i n
      (Ll.seq
         (Ll.set_at tn (Ll.iter i) (Ll.add (Ll.get tn [| Ll.iter i |]) (Ll.tick i)))
         (Ll.seq other_set guard_stmt))
  in
  match LL.seed_first_write ~tn stmt with
  | None -> p "(e) seed_first_write succeeds when only other statements' scalars mention tn" false
  | Some rewritten ->
      p "(e) seed_first_write succeeds when only other statements' scalars mention tn" true;
      let tn_store_reads = ref (-1)
      and other_kept_phys = ref false
      and other_reads = ref (-1)
      and guard_reads = ref (-1) in
      Ll.walk rewritten ~on_stmt:(function
        | LL.Set { tn = tn'; llsc; _ } when Tn.equal tn' tn ->
            tn_store_reads := count_reads_of_scalar tn llsc
        | LL.Set { tn = tn'; llsc; _ } as s when Tn.equal tn' other ->
            other_kept_phys := phys_equal s other_set;
            other_reads := count_reads_of_scalar tn llsc
        | LL.If { cond = c, _; _ } -> guard_reads := count_reads_of_scalar tn c
        | _ -> ());
      p "(e) seed_first_write removes the self-read from tn's store" (!tn_store_reads = 0);
      p "(e) seed_first_write keeps the sibling Set physically unchanged" !other_kept_phys;
      p "(e) seed_first_write leaves the sibling Set's scalar read of tn untouched"
        (!other_reads = 1);
      p "(e) seed_first_write leaves the guard condition's scalar read of tn untouched"
        (!guard_reads = 1);
      let mem =
        Hashtbl.of_alist_exn
          (module Tn)
          [ (tn, [| 100.; 101.; 102.; 103. |]); (other, Array.create ~len:n (-1.)) ]
      in
      Ll.interpret mem rewritten;
      p_all2 "(e) executing the seeded routine opens tn from zero regardless of prefill"
        (Hashtbl.find_exn mem tn) [| 1.; 2.; 3.; 4. |] ~f:Float.equal;
      p_all2 "(e) executing the seeded routine preserves other's output"
        (Hashtbl.find_exn mem other) [| 1.; 2.; 3.; 4. |] ~f:Float.equal

(* --- (f) hosted_constant_inits_to_link_time does not collapse an emptied Scan_loop --- *)
let () =
  let make_hosted label value =
    let tn = mk ~kind:(Host_data { mutable_ = false }) label in
    let nd = Ir.Ndarray.create_array ~debug:label Ops.single ~dims:[| n |] ~padding:None in
    Ir.Ndarray.set_flat_values nd (Array.create ~len:n value);
    Ir.Host_inits.register tn (lazy nd);
    tn
  in
  let hc_scan = make_hosted "cmb_hc_scan" 5. and hc_for = make_hosted "cmb_hc_for" 3. in
  let out = mk "cmb_hc_out" in
  let t_scan = Ll.sym () and t_for = Ll.sym () and i = Ll.sym () in
  let prog =
    LL.unflat_lines
      [
        Ll.scan ~upto:(n - 1) t_scan ~carried:[] (Ll.set_at hc_scan (Ll.iter t_scan) (Ll.c 5.));
        Ll.loop_n t_for n (Ll.set_at hc_for (Ll.iter t_for) (Ll.c 3.));
        Ll.loop_n i n
          (Ll.set_at out (Ll.iter i)
             (Ll.add
                (Ll.add (Ll.get hc_scan [| Ll.iter i |]) (Ll.get hc_for [| Ll.iter i |]))
                (Ll.tick i)));
      ]
  in
  let opt =
    Ll.optimize
      ~requests:(List.concat_map [ hc_scan; hc_for; out ] ~f:Ll_test.stored)
      ~name:"cmb_hosted_scan" prog
  in
  let scans = ref [] in
  Ll.walk opt.LL.llc ~on_stmt:(function
    | LL.Scan_loop { index; body; _ } -> scans := (index, body) :: !scans
    | _ -> ());
  let surviving_for_loops =
    List.map (Ll.loop_sites opt.LL.llc) ~f:(fun (site : Ll.loop_site) -> site.ls_index)
  in
  p "(f) hosted_constant_inits_to_link_time strips in-kernel writes to both hosted constants"
    (Ll.count_set opt hc_scan = 0 && Ll.count_set opt hc_for = 0);
  p "(f) hosted_constant_inits_to_link_time collapses the emptied For_loop while keeping out's loop"
    (List.equal Idx.equal_symbol surviving_for_loops [ i ]);
  let scan_kept_empty =
    match !scans with [ (idx, LL.Noop) ] -> Idx.equal_symbol idx t_scan | _ -> false
  in
  p "(f) hosted_constant_inits_to_link_time keeps the emptied Scan_loop with Noop body"
    scan_kept_empty;
  let is_hosted_read_only tn =
    match Map.find opt.LL.traced_store tn with
    | Some tr -> tr.LL.read_only && not tr.LL.has_assignment
    | None -> false
  in
  p "(f) hosted_constant_inits_to_link_time marks both hosted constants read-only in traced_store"
    (is_hosted_read_only hc_scan && is_hosted_read_only hc_for)
