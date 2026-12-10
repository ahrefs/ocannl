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
open Verdict.Claims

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
  Ll.virtualize tmp;
  Ll.virtualize outer_tmp;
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
  Ll.virtualize outer_tmp;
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

(* (b2) The scatter [rewrite_one_hot_reductions] mints repeats its index inside the read-back
   gather. When the index is an inlined computation, the scatter's index and the gather's are the
   same [Local_scope], which the backend defines once per statement, and CSE keeps them structurally
   equal rather than sharing them: that equality is what makes the gather the scatter's own
   read-modify-write ([a_stmt_write], gh-ocannl-1244). *)
let () =
  let positions = 4 and classes = 4 and parts = 2 in
  let labels = mk ~dims:[| positions; parts |] "cse_oh_labels"
  and g = mk ~dims:[| positions |] "cse_oh_g"
  and idx = mk ~dims:[| positions |] "cse_oh_idx"
  and tbl = mk ~dims:[| classes |] "cse_oh_tbl" in
  Ll.materialize labels;
  Ll.materialize g;
  Ll.materialize tbl;
  Ll.virtualize idx;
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
  let o = Ll.optimize ~name:"cmb_cse_one_hot" raw in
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
  (match !scatters with
  | [ (((dv, _) as dyn_value), llsc) ] ->
      p "(b2) the one-hot scatter's index is an inlined computation"
        (match dv with LL.Local_scope _ -> true | _ -> false);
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
  p_all2 "(b2) the compiled scatter matches the dense one-hot loop" got expected ~f:Float.equal

(* --- (d) Ll_test.single_trip_loops stays at statement positions --- *)
let () =
  let out = mk "stl_out"
  and d = mk "stl_d"
  and a = mk "stl_a"
  and b = mk "stl_b"
  and acc_tn = mk ~dims:[| 1 |] "stl_acc" in
  Ll.virtualize acc_tn;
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
    let tn = mk label in
    Ll.materialize tn;
    Tn.set_host_constant tn;
    let nd = Ir.Ndarray.create_array ~debug:label Ops.single ~dims:[| n |] ~padding:None in
    Ir.Ndarray.set_flat_values nd (Array.create ~len:n value);
    Ir.Host_inits.register tn (lazy nd);
    tn
  in
  let hc_scan = make_hosted "cmb_hc_scan" 5. and hc_for = make_hosted "cmb_hc_for" 3. in
  let out = mk "cmb_hc_out" in
  Ll.materialize out;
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
  let opt = Ll.optimize ~name:"cmb_hosted_scan" prog in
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
    match Hashtbl.find opt.LL.traced_store tn with
    | Some tr -> tr.LL.read_only && not tr.LL.has_assignment
    | None -> false
  in
  p "(f) hosted_constant_inits_to_link_time marks both hosted constants read-only in traced_store"
    (is_hosted_read_only hc_scan && is_hosted_read_only hc_for)
