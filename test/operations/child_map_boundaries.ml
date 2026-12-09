(* ahrefs/ocannl#2687: pin the five Low_level child-map boundaries whose sabotage controls in
   staging#2554 survived the pre-existing suite: (a) CSE does not enter [Tile_mma] (outer and inner
   statement walks); (b) CSE's inner [Set_dynamic] shares one scope across [dyn_value] and [llsc]
   without leaking to sibling statements; (d) [Ll_test.single_trip_loops] stays at statement
   positions (keeps [Local_scope] bodies and [Tile_mma] fallbacks untouched); (e)
   [Low_level.seed_first_write]'s statement walk stays at statement positions (does not enter scalar
   positions of other statements); (f) [hosted_constant_inits_to_link_time] keeps an emptied
   [Scan_loop] rather than collapsing it to [Noop]. *)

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
  let scopes = ref 0 and reads = ref 0 in
  Ll.walk llc ~on_scalar:(function
    | LL.Local_scope _ -> Int.incr scopes
    | LL.Get_local _ -> Int.incr reads
    | _ -> ());
  (!scopes, !reads)

let count_scopes_and_reads_scalar llsc =
  let scopes = ref 0 and reads = ref 0 in
  Ll.walk_scalar llsc ~on_scalar:(function
    | LL.Local_scope _ -> Int.incr scopes
    | LL.Get_local _ -> Int.incr reads
    | _ -> ());
  (!scopes, !reads)

let scope_ids_scalar llsc =
  let ids = ref [] in
  Ll.walk_scalar llsc ~on_scalar:(function
    | LL.Local_scope { id; _ } -> ids := id :: !ids
    | _ -> ());
  List.rev !ids

let read_ids_scalar llsc =
  let ids = ref [] in
  Ll.walk_scalar llsc ~on_scalar:(function LL.Get_local id -> ids := id :: !ids | _ -> ());
  List.rev !ids

let loop_bounds_of sym llc =
  let found = ref [] in
  Ll.walk llc ~on_stmt:(function
    | LL.For_loop { index; from_; to_; _ } when Idx.equal_symbol index sym ->
        found := (from_, to_) :: !found
    | _ -> ());
  List.rev !found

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

(* --- (b) CSE's inner Set_dynamic shares one scope across dyn_value and llsc --- *)
let () =
  let a = mk "cse_dyn_a"
  and tbl = mk "cse_dyn_tbl"
  and out = mk "cse_dyn_out"
  and tmp = mk ~dims:[| 1 |] "cse_dyn_tmp"
  and outer_tmp = mk ~dims:[| 1 |] "cse_dyn_outer" in
  Ll.virtualize tmp;
  Ll.virtualize outer_tmp;
  let i = Ll.sym () in
  let id1 = LL.get_scope tmp and id2 = LL.get_scope tmp and id3 = LL.get_scope tmp in
  let dup id = Ll.scope ~id tmp (Ll.add (Ll.get a [| Ll.iter i |]) (Ll.c 1.)) in
  let outer_id = LL.get_scope outer_tmp in
  let scatter_stmt =
    Ll.scatter ~tn:tbl
      ~idcs:[| Ll.fixed 0 |]
      ~dyn_axis:0
      ~dyn_value:(dup id1, Ll.single)
      (Ll.add (dup id2) (Ll.c 2.))
  in
  let sibling_stmt = LL.Set_local (outer_id, dup id3) in
  let prog =
    Ll.loop_n i n
      (Ll.set_at out (Ll.iter i) (Ll.scope_of outer_id (Ll.seq scatter_stmt sibling_stmt)))
  in
  let post = LL.eliminate_common_subexpressions prog in
  let found_dyn = ref None and found_sib = ref None in
  Ll.walk post ~on_stmt:(function
    | LL.Set_dynamic { dyn_value = dv, _; llsc; _ } -> found_dyn := Some (dv, llsc)
    | LL.Set_local (id, rhs) when LL.equal_scope_id id outer_id -> found_sib := Some rhs
    | _ -> ());
  let dyn_ok, llsc_reuses_id1 =
    match !found_dyn with
    | Some (dv, llsc) -> (
        match
          (scope_ids_scalar dv, read_ids_scalar dv, scope_ids_scalar llsc, read_ids_scalar llsc)
        with
        | [ dv_id ], [], [], [ read_id ] ->
            (LL.equal_scope_id dv_id id1, LL.equal_scope_id read_id dv_id)
        | [ dv_id ], [], _, _ -> (LL.equal_scope_id dv_id id1, false)
        | _ -> (false, false))
    | None -> (false, false)
  in
  let sib_isolated =
    match !found_sib with
    | Some rhs ->
        let s, r = count_scopes_and_reads_scalar rhs in
        s = 1 && r = 0
    | None -> false
  in
  p "(b) Set_dynamic dyn_value keeps its representative Local_scope" dyn_ok;
  p "(b) Set_dynamic llsc replaces its alpha-equal Local_scope with Get_local of dyn_value's id"
    llsc_reuses_id1;
  p "(b) Set_dynamic does not leak its scope into the following sibling statement" sib_isolated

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
  let outer_bounds = loop_bounds_of outer_s cut_full
  and inner_bounds = loop_bounds_of inner_s cut_full
  and tile_bounds = loop_bounds_of tile_s cut_full in
  let kept_set = ref false and kept_tile = ref false in
  Ll.walk cut_full ~on_stmt:(function
    | s when phys_equal s scoped_set -> kept_set := true
    | s when phys_equal s tile -> kept_tile := true
    | _ -> ());
  p "(d) single_trip_loops cuts the selected statement-level loop to one trip"
    (match outer_bounds with [ (0, 0) ] -> true | _ -> false);
  p "(d) single_trip_loops keeps the loop inside a Local_scope body at its full trip count"
    (match inner_bounds with [ (0, hi) ] -> hi = n - 1 | _ -> false);
  p "(d) single_trip_loops keeps the Set carrying the Local_scope physically" !kept_set;
  p "(d) single_trip_loops keeps the loop inside Tile_mma's fallback at its full trip count"
    (match tile_bounds with [ (0, hi) ] -> hi = n - 1 | _ -> false);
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
  let scans = ref [] and surviving_for_loops = ref [] in
  Ll.walk opt.LL.llc ~on_stmt:(function
    | LL.Scan_loop { index; body; _ } -> scans := (index, body) :: !scans
    | LL.For_loop { index; _ } -> surviving_for_loops := index :: !surviving_for_loops
    | _ -> ());
  p "(f) hosted_constant_inits_to_link_time strips in-kernel writes to both hosted constants"
    (Ll.count_set opt hc_scan = 0 && Ll.count_set opt hc_for = 0);
  p "(f) hosted_constant_inits_to_link_time collapses the emptied For_loop while keeping out's loop"
    (List.equal Idx.equal_symbol (List.rev !surviving_for_loops) [ i ]);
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
