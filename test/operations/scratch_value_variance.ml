(* gh-494: per-thread scratch value variance vs. the default annotator.

   A statement-crossing [Local] scratch node whose written cells mention no chain symbols used to be
   exempt from the cross-nest dependency edge ("every thread writes its whole private copy") — but
   that exemption implicitly assumed the written VALUE is thread-invariant. When the value depends
   on a chain symbol that does not also pin the written cell (here [tmp[u] := x[s1, u]] under chain
   [s0; s1]), a consumer thread's private copy holds its own chunk's last value while the serial
   reference holds the last chunk's: annotating both loops as hardware axes miscompiles on
   per-thread-copy backends (GPU registers).

   The fix makes such writes count as chain-mentioning (the edge forms) and adds a per-edge
   value-invariance condition at each trim level, so the alignment search serializes the offending
   chain loop instead: the outer loop stays parallel, the value-feeding loop becomes serial, and
   per-thread copies then match the serial semantics. A scratch node whose value is thread-invariant
   keeps the full two-loop chain (regression guard). *)

open Base
module Tn = Ir.Tnode
module LL = Ir.Low_level
module Idx = Ir.Indexing
module Sched = Ir.Schedule
module B = Ll_builders
open Verdict.Claims

let fresh_tn = B.node_factory ~first_id:960_000_000 ~dims:[| 1 |] ()
let for_over ?(extent = 64) sym body = B.loop_n sym extent body

let hand_built ~stmts ~tns_on_device ~tns_local =
  let optimize_ctx = LL.empty_optimize_ctx () in
  let plc = optimize_ctx.LL.placements in
  List.iter tns_on_device ~f:(fun tn ->
      Tn.Placements.update plc tn Tn.On_device (Site "49:test-setup"));
  List.iter tns_local ~f:(fun tn -> Tn.Placements.update plc tn Tn.Local (Site "49:test-setup"));
  let traced_store =
    List.fold (tns_on_device @ tns_local)
      ~init:(Map.empty (module Tn))
      ~f:(fun acc tn -> Map.set acc ~key:tn ~data:(LL.default_traced_array tn))
  in
  let llc = LL.unflat_lines stmts in
  {
    LL.traced_store;
    optimize_ctx;
    llc;
    merge_node = None;
    workgroup_shared = Set.empty (module Tn);
    simdgroup_fragments = Set.empty (module Tn);
    masked_fragments = Set.empty (module Tn);
    swizzled = Map.empty (module Tn);
    pipelined = Map.empty (module Tn);
    privatized_tiles = [];
    zero_fringe = Set.empty (module Tn);
    flip_candidates = [];
    spliced_rbw = Base.Set.empty (module Tn);
    source = llc;
  }

let hardware_syms (sched : Sched.schedule) : Idx.symbol list =
  List.filter_map sched ~f:(function
    | Sched.Retype { axis; ty = LL.Grid | LL.Workgroup } -> Some axis
    | Sched.Split { axis; outer = LL.Grid | LL.Workgroup; _ }
    | Sched.Split { axis; inner = LL.Grid | LL.Workgroup; _ } ->
        Some axis
    | _ -> None)

(* Two nests sharing a [Local] scratch [tmp]: nest 1 rewrites [tmp] under its chain and also makes a
   materialized write qualifying the chain; nest 2 reads [tmp]. [~variant] selects whether the
   scratch value depends on nest 1's inner chain symbol [s1]; [`Via_local] routes that dependence
   through a scalar scope-local ([Set_local] then [Get_local]) — the value scan must resolve it
   (Codex P1 on the direct-only scan). *)
let build ~variant =
  let x = fresh_tn ~dims:[| 64; 4 |] "x" in
  let out1 = fresh_tn ~dims:[| 64; 64 |] "out1" in
  let out2 = fresh_tn ~dims:[| 64; 64 |] "out2" in
  let tmp = fresh_tn ~dims:[| 4 |] "tmp" in
  let s0 = B.sym () and s1 = B.sym () and u = B.sym () in
  let t0 = B.sym () and t1 = B.sym () in
  let vtn = fresh_tn "v" in
  let v = LL.get_scope vtn in
  let pre_stmts, tmp_value =
    match variant with
    | `No -> ([], B.get x [| B.fixed 0; B.iter u |])
    | `Direct -> ([], B.get x [| B.iter s1; B.iter u |])
    | `Via_local -> (B.define_local v (B.get x [| B.iter s1; B.iter u |]), LL.Get_local v)
  in
  let nest1 =
    for_over s0
      (for_over s1
         (LL.unflat_lines
            [
              for_over ~extent:4 u
                (LL.unflat_lines (pre_stmts @ [ B.set_at tmp (B.iter u) tmp_value ]));
              B.set out1 [| B.iter s0; B.iter s1 |] (B.get tmp [| B.fixed 0 |]);
            ]))
  in
  let nest2 =
    for_over t0 (for_over t1 (B.set out2 [| B.iter t0; B.iter t1 |] (B.get tmp [| B.fixed 1 |])))
  in
  let opt =
    hand_built ~stmts:[ nest1; nest2 ] ~tns_on_device:[ x; out1; out2 ] ~tns_local:[ tmp ]
  in
  (opt, [ s0; t0 ], [ s1; t1 ])

let () =
  let check name variant ~expect_serial =
    let opt, outer, inner = build ~variant in
    let sched = Sched.default_gpu ~min_parallel:4 opt in
    let hw = hardware_syms sched in
    let mem s = List.mem hw s ~equal:Idx.equal_symbol in
    p (name ^ ": schedule is nonempty") (not (List.is_empty sched));
    p_all (name ^ ": outer chain loops stay parallel") outer ~f:mem;
    if expect_serial then
      p_all (name ^ ": value-feeding chain loops are serialized") inner ~f:(fun s -> not (mem s))
    else p_all (name ^ ": full two-loop chains kept") inner ~f:mem
  in
  check "variant scratch" `Direct ~expect_serial:true;
  check "variant via scalar local" `Via_local ~expect_serial:true;
  check "invariant scratch" `No ~expect_serial:false
