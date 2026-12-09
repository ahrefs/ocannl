(* gh-ocannl-2686: [Schedule.Privatize]'s scope-rekeying walk ([Schedule.rekey_scope_ids]) delegates
   to the full child maps ([Low_level.map_stmt_children] / [Low_level.map_scalar_children]).

   The issue asked for a reproducer in which [Privatize] re-keys an accepted widened base scope to
   its tile while leaving a [Get_local] of that base scope un-rekeyed in an [If] condition,
   [Get_dynamic] value, [Set_dynamic], [Set_from_vec], or [Scan_loop], yielding an undeclared-local
   compile error. At base, none of those shapes can reach the rekey walk with a non-empty
   [widened_scopes]:

   - [Scan_loop] and [Tile_mma] anywhere inside the privatized loop are refused by [apply_privatize]
   before tile creation. - Inside an accepted [Local_scope] base, [scope_updates_reduce_op] rejects
   non-pure-index [If] guards and rejects [Set_dynamic]/[Set_from_vec] statements, while
   [accum_local_update_parts] calls [scalar_reads_scope] (which traverses [If] conditions,
   [Get_dynamic.dyn_value], nested scopes, etc.) so any [Get_local base_id] inside a contribution
   disqualifies the scope from [peel_accum_nest] ([wide = false]). - Outside the [Local_scope], an
   enclosing [If] reading a local is refused by [apply_privatize]'s guard classifier, and any
   sibling statement inside [over] breaks [peel_accum_nest]'s single-statement chain so
   [serial_accum_widths] records [sa_level = None] instead of [Some over]; [loop_origin] then keeps
   [wide = false] and leaves [base_id] un-rekeyed.

   This test pins: (1) direct unit coverage of [Schedule.rekey_scope_ids] across every formerly
   skipped child position ([If] condition, [Get_dynamic.dyn_value], [Set_dynamic], [Set_from_vec],
   [Scan_loop], [Tile_mma.fallback]) so reverting any exclusion fails immediately; (2) a widened
   scope-form end-to-end control with discriminating gather contributions across both axes; and
   (3)-(5) the end-to-end reproducer shapes and refusal classifications. *)

open Base
module Tn = Ir.Tnode
module LL = Ir.Low_level
module Sched = Ir.Schedule
module Numerics = Ir.Numerics
module Outcome = Ir.Schedule_outcome
open Verdict.Claims

let bf16 = Ir.Ops.bfloat16
let single = Ir.Ops.single
let iprec = Ir.Ops.index_prec ()
let it = Ll_test.iter
let fx = Ll_test.fixed
let pz ~target ~over = Sched.privatize ~accum_prec:Ll_test.backend_accum_prec ~target ~over
let floats l = String.concat ~sep:"," (List.map l ~f:Float.to_string)
let add_bf16 a b = LL.Binop (Ir.Ops.Add, (a, bf16), (b, bf16))
let pos_cond id = LL.Binop (Ir.Ops.Cmplt, (LL.Constant 0.0, single), (LL.Get_local id, single))

let tiles (llc : LL.t) =
  let acc = ref [] in
  Ll_test.walk llc ~on_stmt:(function
    | LL.Set { tn; llsc; _ }
      when String.equal tn.Tn.namespace "tile"
           && (not (List.mem tn.Tn.label "partials" ~equal:String.equal))
           && LL.scalar_touches_tn tn llsc
           && not (List.mem !acc tn ~equal:Tn.equal) ->
        acc := tn :: !acc
    | _ -> ());
  !acc

let only_prec prec llc =
  let precs = List.map (tiles llc) ~f:(fun tn -> Lazy.force tn.Tn.storage_prec) in
  List.equal Ir.Ops.equal_prec (List.dedup_and_sort precs ~compare:Ir.Ops.compare_prec) [ prec ]

let mentions_scope_id ~(id : LL.scope_id) (llc : LL.t) =
  let found = ref false in
  let check id' = if LL.equal_scope_id id id' then found := true in
  Ll_test.walk llc
    ~on_stmt:(function
      | LL.Declare_local d -> check d.id | LL.Set_local (id', _) -> check id' | _ -> ())
    ~on_scalar:(function
      | LL.Local_scope sc -> check sc.id | LL.Get_local id' -> check id' | _ -> ());
  !found

let scope_ids_of_tn ~(tn : Tn.t) (llc : LL.t) =
  let ids = ref [] in
  let add (id : LL.scope_id) =
    if Tn.equal id.tn tn && not (List.mem !ids id ~equal:LL.equal_scope_id) then ids := id :: !ids
  in
  Ll_test.walk llc
    ~on_stmt:(function LL.Declare_local d -> add d.id | LL.Set_local (id, _) -> add id | _ -> ())
    ~on_scalar:(function LL.Local_scope sc -> add sc.id | LL.Get_local id -> add id | _ -> ());
  List.rev !ids

let next_id = ref 26860

let mk_raw_node ~prec ~dims name =
  Int.incr next_id;
  Tn.create (Tn.Specified prec) ~id:!next_id ~label:[ name ]
    ~unpadded_dims:(lazy dims)
    ~padding:(lazy None)
    ()

let mk_node ~prec ~dims name =
  let tn = mk_raw_node ~prec ~dims name in
  Ll_test.materialize tn;
  tn

let declines_illegal_schedule ~sub f =
  try
    ignore (f () : LL.optimized);
    false
  with
  | Outcome.Cause_at (Outcome.Transform, Outcome.Illegal_schedule { detail; _ }) ->
      String.is_substring detail ~substring:sub
  | _ -> false

let raises_untyped_invalid_arg ~sub f =
  try
    ignore (f () : LL.optimized);
    false
  with
  | Invalid_argument msg -> String.is_substring msg ~substring:sub
  | _ -> false

(* 1. Direct coverage of [Schedule.rekey_scope_ids] across every child position the old narrow walk
   skipped: [If] condition, [Get_dynamic.dyn_value], [Set_dynamic] ([dyn_value] and [llsc]),
   [Set_from_vec.arg], [Scan_loop] ([carried.init] and [body]), and [Tile_mma.fallback]. Reverting
   any one of the five removed exclusions turns its case red. *)
let direct_rekey_helper_leg () =
  let target = mk_node ~prec:bf16 ~dims:[| 2; 2 |] "prs_dir_tgt" in
  let tile = mk_node ~prec:single ~dims:[| 2; 2 |] "prs_dir_tile" in
  let other = mk_node ~prec:single ~dims:[| 2; 2 |] "prs_dir_other" in
  let state = mk_raw_node ~prec:single ~dims:[| 1 |] "prs_dir_state" in
  Ll_test.virtualize state;
  let base_id = LL.get_scope target in
  let keep_id = LL.get_scope target in
  let rekeyed_id = { base_id with tn = tile } in
  let s = Ll_test.sym () in
  let carried = Ll_test.carry ~init:(LL.Get_local base_id) state in
  let check_rekey llc =
    let out = Sched.rekey_scope_ids ~base_ids:[ base_id ] ~tile llc in
    (not (mentions_scope_id ~id:base_id out))
    && mentions_scope_id ~id:rekeyed_id out
    && mentions_scope_id ~id:keep_id out
  in
  let if_cond_case =
    Ll_test.if_at single
      (LL.Binop (Ir.Ops.Cmplt, (LL.Get_local keep_id, single), (LL.Get_local base_id, single)))
      LL.Noop
  in
  let get_dynamic_case =
    Ll_test.set other
      [| fx 0; fx 0 |]
      (LL.Binop
         ( Ir.Ops.Add,
           ( Ll_test.gather ~tn:other
               ~idcs:[| fx 0; fx 0 |]
               ~dyn_axis:0 ~dyn_value:(LL.Get_local base_id, single),
             single ),
           (LL.Get_local keep_id, single) ))
  in
  let set_dynamic_case =
    Ll_test.scatter ~tn:other
      ~idcs:[| fx 0; fx 0 |]
      ~dyn_axis:0 ~dyn_value:(LL.Get_local base_id, single)
      (LL.Binop (Ir.Ops.Add, (LL.Get_local base_id, single), (LL.Get_local keep_id, single)))
  in
  let set_from_vec_case =
    Ll_test.set_from_vec ~length:4 ~vec_unop:Ir.Ops.Uint4x32_to_prec_uniform other
      [| fx 0; fx 0 |]
      ( LL.Binop (Ir.Ops.Add, (LL.Get_local base_id, single), (LL.Get_local keep_id, single)),
        Ir.Ops.uint4x32 )
  in
  let scan_loop_case =
    Ll_test.scan ~upto:1 s ~carried:[ carried ]
      (Ll_test.set_next carried
         (LL.Binop
            ( Ir.Ops.Add,
              (LL.Get_local base_id, single),
              ( LL.Binop (Ir.Ops.Add, (Ll_test.prev carried, single), (LL.Get_local keep_id, single)),
                single ) )))
  in
  let tile_mma_case =
    Ll_test.tile_mma
      ~d:(other, [| fx 0; fx 0 |])
      ~a:(other, [| fx 0; fx 0 |])
      ~b:(other, [| fx 0; fx 0 |])
      (Ll_test.set other
         [| fx 0; fx 0 |]
         (LL.Binop (Ir.Ops.Add, (LL.Get_local base_id, single), (LL.Get_local keep_id, single))))
  in
  p "rekey_scope_ids re-keys base_id inside If condition while leaving unrelated scope ids"
    (check_rekey if_cond_case);
  p "rekey_scope_ids re-keys base_id inside Get_dynamic dyn_value while leaving unrelated scope ids"
    (check_rekey get_dynamic_case);
  p "rekey_scope_ids re-keys base_id inside Set_dynamic dyn_value and llsc"
    (check_rekey set_dynamic_case);
  p "rekey_scope_ids re-keys base_id inside Set_from_vec arg" (check_rekey set_from_vec_case);
  p "rekey_scope_ids re-keys base_id inside Scan_loop carried.init and body"
    (check_rekey scan_loop_case);
  p "rekey_scope_ids re-keys base_id inside Tile_mma fallback" (check_rekey tile_mma_case)

(* 2. Control: accepted widened scope-form base with [Get_dynamic] in its contribution. All eight
   [(k, j)] entries are distinct bf16-exact dyadic values (< 1.0) with distinct row sums (row 0 =
   1.25, row 1 = 3.1875, total = 4.4375) over distinct initial cells [256; 264] (bf16 spacing 2): -
   per-step narrowing: [256; 264] - row 0 repeated (losing [k]): [258; 266] - once-narrowed f32
   (true [k = 0, 1]): [260; 268] - per-outer narrowing (un-rekeyed scope or bf16 tile) or row 1
   repeated: [262; 270]. *)
let control_widened_scope_leg () =
  let acc = mk_node ~prec:bf16 ~dims:[| 2 |] "prs_ctrl_acc" in
  let table = mk_node ~prec:bf16 ~dims:[| 8 |] "prs_ctrl_tbl" in
  let idx = mk_node ~prec:iprec ~dims:[| 2; 4 |] "prs_ctrl_idx" in
  let i = Ll_test.sym () and k = Ll_test.sym () and j = Ll_test.sym () in
  let base_id = LL.get_scope acc in
  let dyn_read =
    Ll_test.gather ~tn:table
      ~idcs:[| fx 0 |]
      ~dyn_axis:0
      ~dyn_value:(Ll_test.get idx [| it k; it j |], iprec)
  in
  let sbody =
    Ll_test.seq
      (LL.Set_local (base_id, Ll_test.get acc [| it i |]))
      (Ll_test.loop_n j 4 (LL.Set_local (base_id, add_bf16 (LL.Get_local base_id) dyn_read)))
  in
  let scoped =
    Ll_test.loop_n i 2
      (Ll_test.loop_n k 2
         (Ll_test.set acc
            [| it i |]
            (Ll_test.scope_of ~orig_indices:[| it i |] ~mint:LL.Schedule_minted base_id sbody)))
  in
  let raw =
    Ll_test.loop_n i 2
      (Ll_test.loop_n k 2
         (Ll_test.loop_n j 4
            (Ll_test.set acc [| it i |] (add_bf16 (Ll_test.get acc [| it i |]) dyn_read))))
  in
  let opt =
    Ll_test.optimize_scoped ~materialized:[ acc; table; idx ] ~name:"prs_ctrl" ~raw scoped
  in
  let seed =
    [
      (acc, [| 256.0; 264.0 |]);
      (table, [| 0.125; 0.25; 0.375; 0.5; 0.625; 0.75; 0.875; 0.9375 |]);
      (idx, [| 0.0; 1.0; 2.0; 3.0; 4.0; 5.0; 6.0; 7.0 |]);
    ]
  in
  let serial =
    Ll_test.execute ~name:"prs_ctrl_ser" opt ~seed ~read:[ acc ] |> List.hd_exn |> Array.to_list
  in
  let scheduled = Sched.apply [ Sched.Swap { outer = i; inner = k }; pz ~target:acc ~over:k ] opt in
  let priv =
    Ll_test.execute ~name:"prs_ctrl_priv" scheduled ~seed ~read:[ acc ]
    |> List.hd_exn |> Array.to_list
  in
  let tile_list = tiles scheduled.LL.llc in
  let rekeyed_to_tile =
    match tile_list with
    | [ tile ] ->
        (not (mentions_scope_id ~id:base_id scheduled.LL.llc))
        && List.equal LL.equal_scope_id
             (scope_ids_of_tn ~tn:tile scheduled.LL.llc)
             [ { base_id with tn = tile } ]
    | _ -> false
  in
  Stdio.eprintf "privatize_rekey_scope control: serial=[%s] priv=[%s] (not part of the golden)\n%!"
    (floats serial) (floats priv);
  p
    "widened scope-form Privatize with Get_dynamic contribution re-keys base_id to the f32 tile \
     and executes to [260; 268]"
    (only_prec single scheduled.LL.llc && rekeyed_to_tile
    && Option.is_none (LL.unbound_local_violation scheduled.LL.llc)
    && List.equal Float.equal serial [ 260.0; 268.0 ]
    && List.equal Float.equal priv [ 260.0; 268.0 ])

(* 3. Reproducer attempt A (the issue's sketch): [Get_local base_id] inside an [If] condition in
   [Local_scope.body]. [scope_updates_reduce_op] declines non-pure-index guards, so [Privatize]
   keeps a storage-width tile, leaves [base_id] un-rekeyed, and compiles/executes cleanly. *)
let repro_if_cond_in_scope_leg () =
  let acc = mk_node ~prec:bf16 ~dims:[| 1 |] "prs_if_acc" in
  let x = mk_node ~prec:bf16 ~dims:[| 2 |] "prs_if_x" in
  let k = Ll_test.sym () in
  let base_id = LL.get_scope acc in
  let sbody =
    Ll_test.seq
      (LL.Set_local (base_id, Ll_test.get acc [| fx 0 |]))
      (Ll_test.if_at single (pos_cond base_id)
         (LL.Set_local (base_id, add_bf16 (LL.Get_local base_id) (Ll_test.get x [| it k |]))))
  in
  let scoped =
    Ll_test.loop_n k 2
      (Ll_test.set acc
         [| fx 0 |]
         (Ll_test.scope_of ~orig_indices:[| fx 0 |] ~mint:LL.Schedule_minted base_id sbody))
  in
  let raw =
    Ll_test.loop_n k 2
      (Ll_test.set acc
         [| fx 0 |]
         (add_bf16 (Ll_test.get acc [| fx 0 |]) (Ll_test.get x [| it k |])))
  in
  let opt = Ll_test.optimize_scoped ~materialized:[ acc; x ] ~name:"prs_if" ~raw scoped in
  let seed = [ (acc, [| 1.0 |]); (x, [| 2.0; 4.0 |]) ] in
  let serial =
    Ll_test.execute ~name:"prs_if_ser" opt ~seed ~read:[ acc ] |> List.hd_exn |> Array.to_list
  in
  let scheduled = Sched.apply [ pz ~target:acc ~over:k ] opt in
  let priv =
    Ll_test.execute ~name:"prs_if_priv" scheduled ~seed ~read:[ acc ]
    |> List.hd_exn |> Array.to_list
  in
  Stdio.eprintf
    "privatize_rekey_scope if_in_scope: serial=[%s] priv=[%s] (not part of the golden)\n%!"
    (floats serial) (floats priv);
  p
    "If condition reading base_id inside Local_scope disqualifies widening (bf16 tile, base_id \
     kept) and executes cleanly to 7"
    (only_prec bf16 scheduled.LL.llc
    && mentions_scope_id ~id:base_id scheduled.LL.llc
    && Option.is_none (LL.unbound_local_violation scheduled.LL.llc)
    && List.equal Float.equal serial [ 7.0 ]
    && List.equal Float.equal priv [ 7.0 ])

(* 4. Reproducer attempt B: [Get_local base_id] inside [Get_dynamic.dyn_value] in the scope's
   contribution (with an inner loop so [simplify_llc] does not collapse the scope).
   [accum_local_update_parts] calls [scalar_reads_scope], which enters [Get_dynamic.dyn_value], so
   [peel_accum_nest] declines and [Privatize] keeps a storage tile. *)
let repro_get_dynamic_in_scope_leg () =
  let acc = mk_node ~prec:bf16 ~dims:[| 1 |] "prs_gd_acc" in
  let table = mk_node ~prec:bf16 ~dims:[| 8 |] "prs_gd_tbl" in
  let k = Ll_test.sym () and j = Ll_test.sym () in
  let base_id = LL.get_scope acc in
  let dyn_read =
    Ll_test.gather ~tn:table ~idcs:[| fx 0 |] ~dyn_axis:0 ~dyn_value:(LL.Get_local base_id, single)
  in
  let sbody =
    Ll_test.seq
      (LL.Set_local (base_id, Ll_test.get acc [| fx 0 |]))
      (Ll_test.loop_n j 2 (LL.Set_local (base_id, add_bf16 (LL.Get_local base_id) dyn_read)))
  in
  let scoped =
    Ll_test.loop_n k 2
      (Ll_test.set acc
         [| fx 0 |]
         (Ll_test.scope_of ~orig_indices:[| fx 0 |] ~mint:LL.Schedule_minted base_id sbody))
  in
  let raw =
    Ll_test.loop_n k 2
      (Ll_test.loop_n j 2
         (Ll_test.set acc
            [| fx 0 |]
            (add_bf16 (Ll_test.get acc [| fx 0 |]) (Ll_test.get table [| it k |]))))
  in
  let opt = Ll_test.optimize_scoped ~materialized:[ acc; table ] ~name:"prs_gd" ~raw scoped in
  (* 4 steps: acc=0 -> +table[0]=1 -> +table[1]=2 -> +table[3]=2 -> +table[5]=2 => 7. *)
  let seed = [ (acc, [| 0.0 |]); (table, [| 1.0; 2.0; 0.0; 2.0; 0.0; 2.0; 0.0; 0.0 |]) ] in
  let serial =
    Ll_test.execute ~name:"prs_gd_ser" opt ~seed ~read:[ acc ] |> List.hd_exn |> Array.to_list
  in
  let scheduled = Sched.apply [ pz ~target:acc ~over:k ] opt in
  let priv =
    Ll_test.execute ~name:"prs_gd_priv" scheduled ~seed ~read:[ acc ]
    |> List.hd_exn |> Array.to_list
  in
  Stdio.eprintf
    "privatize_rekey_scope get_dynamic: serial=[%s] priv=[%s] (not part of the golden)\n%!"
    (floats serial) (floats priv);
  p
    "Get_dynamic reading base_id inside scope contribution disqualifies widening (bf16 tile, \
     base_id kept) and executes cleanly to 7"
    (only_prec bf16 scheduled.LL.llc
    && mentions_scope_id ~id:base_id scheduled.LL.llc
    && Option.is_none (LL.unbound_local_violation scheduled.LL.llc)
    && List.equal Float.equal serial [ 7.0 ]
    && List.equal Float.equal priv [ 7.0 ])

(* 5. Reproducer attempts C, D & E: sibling [If], [Set_dynamic], and [Set_from_vec] reading
   [Get_local base_id] beside an otherwise-peelable [Set acc[0] = Local_scope base_id] inside
   [For_loop k]. The sibling breaks [peel_accum_nest] at [k] so [serial_accum_widths] gives
   [sa_level = None], and [loop_origin] keeps [wide = false] and leaves [base_id] un-rekeyed. *)
let repro_sibling_reads_leg () =
  let run_sibling ~tag ~make_sibling =
    let acc = mk_node ~prec:bf16 ~dims:[| 1 |] ("prs_sib_acc_" ^ tag) in
    let x = mk_node ~prec:bf16 ~dims:[| 2; 2 |] ("prs_sib_x_" ^ tag) in
    let side = mk_node ~prec:bf16 ~dims:[| 2 |] ("prs_sib_out_" ^ tag) in
    let k = Ll_test.sym () and j = Ll_test.sym () in
    let base_id = LL.get_scope acc in
    let sbody =
      Ll_test.seq
        (LL.Set_local (base_id, Ll_test.get acc [| fx 0 |]))
        (Ll_test.loop_n j 2
           (LL.Set_local (base_id, add_bf16 (LL.Get_local base_id) (Ll_test.get x [| it k; it j |]))))
    in
    let update =
      Ll_test.set acc
        [| fx 0 |]
        (Ll_test.scope_of ~orig_indices:[| fx 0 |] ~mint:LL.Schedule_minted base_id sbody)
    in
    let scoped = Ll_test.loop_n k 2 (Ll_test.seq update (make_sibling ~k ~base_id ~x ~side)) in
    let raw =
      Ll_test.loop_n k 2
        (Ll_test.seq
           (Ll_test.loop_n j 2
              (Ll_test.set acc
                 [| fx 0 |]
                 (add_bf16 (Ll_test.get acc [| fx 0 |]) (Ll_test.get x [| it k; it j |]))))
           (Ll_test.set side [| it k |] (Ll_test.get x [| it k; fx 0 |])))
    in
    let opt =
      Ll_test.optimize_scoped ~materialized:[ acc; x; side ] ~name:("prs_sib_" ^ tag) ~raw scoped
    in
    let widths = LL.serial_accum_widths ~serialized:(fun _ _ -> false) ~tn:acc opt.LL.llc in
    let unlocalized =
      match widths with [ { LL.sa_level = None; sa_widens = true } ] -> true | _ -> false
    in
    let scheduled = Sched.apply [ pz ~target:acc ~over:k ] opt in
    (unlocalized, scheduled.LL.llc, base_id)
  in
  let unloc_if, llc_if, id_if =
    run_sibling ~tag:"if" ~make_sibling:(fun ~k ~base_id ~x ~side ->
        Ll_test.if_at single (pos_cond base_id)
          (Ll_test.set side [| it k |] (Ll_test.get x [| it k; fx 0 |])))
  in
  let unloc_sd, llc_sd, id_sd =
    run_sibling ~tag:"sd" ~make_sibling:(fun ~k ~base_id ~x:_ ~side ->
        Ll_test.scatter ~tn:side
          ~idcs:[| fx 0 |]
          ~dyn_axis:0
          ~dyn_value:(Ll_test.embed k, iprec)
          (LL.Get_local base_id))
  in
  let unloc_sv, llc_sv, id_sv =
    run_sibling ~tag:"sv" ~make_sibling:(fun ~k ~base_id ~x:_ ~side ->
        Ll_test.set_from_vec ~length:4 ~vec_unop:Ir.Ops.Uint4x32_to_prec_uniform side
          [| it k |]
          (LL.Get_local base_id, Ir.Ops.uint4x32))
  in
  let acc = mk_node ~prec:bf16 ~dims:[| 1 |] "prs_sib_acc_exec" in
  let x = mk_node ~prec:bf16 ~dims:[| 2; 2 |] "prs_sib_x_exec" in
  let side = mk_node ~prec:bf16 ~dims:[| 2 |] "prs_sib_out_exec" in
  let k = Ll_test.sym () and j = Ll_test.sym () in
  let base_id = LL.get_scope acc in
  let sbody =
    Ll_test.seq
      (LL.Set_local (base_id, Ll_test.get acc [| fx 0 |]))
      (Ll_test.loop_n j 2
         (LL.Set_local (base_id, add_bf16 (LL.Get_local base_id) (Ll_test.get x [| it k; it j |]))))
  in
  let update =
    Ll_test.set acc
      [| fx 0 |]
      (Ll_test.scope_of ~orig_indices:[| fx 0 |] ~mint:LL.Schedule_minted base_id sbody)
  in
  let scoped_exec =
    Ll_test.loop_n k 2
      (Ll_test.seq
         (Ll_test.declare_local ~needs_init:true base_id)
         (Ll_test.seq
            (LL.Set_local (base_id, LL.Constant 1.0))
            (Ll_test.seq update
               (Ll_test.if_at single (pos_cond base_id)
                  (Ll_test.scatter ~tn:side
                     ~idcs:[| fx 0 |]
                     ~dyn_axis:0
                     ~dyn_value:(Ll_test.embed k, iprec)
                     (Ll_test.get x [| it k; fx 0 |]))))))
  in
  let raw_exec =
    Ll_test.loop_n k 2
      (Ll_test.seq
         (Ll_test.loop_n j 2
            (Ll_test.set acc
               [| fx 0 |]
               (add_bf16 (Ll_test.get acc [| fx 0 |]) (Ll_test.get x [| it k; it j |]))))
         (Ll_test.set side [| it k |] (Ll_test.get x [| it k; fx 0 |])))
  in
  let opt_exec =
    Ll_test.optimize_scoped ~materialized:[ acc; x; side ] ~name:"prs_sib_exec" ~raw:raw_exec
      scoped_exec
  in
  let seed = [ (acc, [| 1.0 |]); (x, [| 1.0; 2.0; 3.0; 4.0 |]); (side, [| 0.0; 0.0 |]) ] in
  let ser_exec =
    Ll_test.execute ~name:"prs_sib_ser_exec" opt_exec ~seed ~read:[ acc; side ]
    |> List.map ~f:Array.to_list
  in
  let sched_exec = Sched.apply [ pz ~target:acc ~over:k ] opt_exec in
  let priv_exec =
    Ll_test.execute ~name:"prs_sib_priv_exec" sched_exec ~seed ~read:[ acc; side ]
    |> List.map ~f:Array.to_list
  in
  Stdio.eprintf
    "privatize_rekey_scope sibling_exec: serial=[%s; %s] priv=[%s; %s] (not part of the golden)\n%!"
    (floats (List.nth_exn ser_exec 0))
    (floats (List.nth_exn ser_exec 1))
    (floats (List.nth_exn priv_exec 0))
    (floats (List.nth_exn priv_exec 1));
  p "sibling If reading base_id leaves sa_level = None so Privatize keeps bf16 tile and base_id"
    (unloc_if && only_prec bf16 llc_if && mentions_scope_id ~id:id_if llc_if);
  p
    "sibling Set_dynamic reading base_id leaves sa_level = None so Privatize keeps bf16 tile and \
     base_id"
    (unloc_sd && only_prec bf16 llc_sd && mentions_scope_id ~id:id_sd llc_sd);
  p
    "sibling Set_from_vec reading base_id leaves sa_level = None so Privatize keeps bf16 tile and \
     base_id"
    (unloc_sv && only_prec bf16 llc_sv && mentions_scope_id ~id:id_sv llc_sv);
  p
    "executed sibling Declare_local + If + Set_dynamic beside scope update keeps bf16 tile and \
     matches serial values"
    (only_prec bf16 sched_exec.LL.llc
    && mentions_scope_id ~id:base_id sched_exec.LL.llc
    && Option.is_none (LL.unbound_local_violation sched_exec.LL.llc)
    && List.equal (List.equal Float.equal) ser_exec [ [ 11.0 ]; [ 1.0; 3.0 ] ]
    && List.equal (List.equal Float.equal) priv_exec ser_exec)

(* 6. Refused positions: [Scan_loop] inside [over] and enclosing [If] reading a local decline typed
   ([Illegal_schedule]) through [apply_classified], whereas [Set_dynamic]/[Set_from_vec] inside a
   [Local_scope] body fail the entry-gate purity check as untyped [Invalid_argument]. *)
let refused_positions_leg () =
  let acc = mk_node ~prec:bf16 ~dims:[| 1 |] "prs_ref_acc" in
  let x = mk_node ~prec:bf16 ~dims:[| 2 |] "prs_ref_x" in
  let k = Ll_test.sym () and s = Ll_test.sym () in
  let base_id = LL.get_scope acc in
  let state = mk_raw_node ~prec:single ~dims:[| 1 |] "prs_ref_state" in
  Ll_test.virtualize state;
  let carried = Ll_test.carry ~init:(LL.Constant 0.0) state in
  let scan_llc =
    Ll_test.loop_n k 2
      (Ll_test.seq
         (Ll_test.scan ~upto:1 s ~carried:[ carried ]
            (Ll_test.set_next carried (Ll_test.prev carried)))
         (Ll_test.set acc
            [| fx 0 |]
            (add_bf16 (Ll_test.get acc [| fx 0 |]) (Ll_test.get x [| it k |]))))
  in
  let raw_ok =
    Ll_test.loop_n k 2
      (Ll_test.set acc
         [| fx 0 |]
         (add_bf16 (Ll_test.get acc [| fx 0 |]) (Ll_test.get x [| it k |])))
  in
  let opt_scan =
    Ll_test.optimize_scoped ~materialized:[ acc; x ] ~name:"prs_ref_scan" ~raw:raw_ok scan_llc
  in
  let guard_llc =
    Ll_test.loop_n k 2
      (Ll_test.seq
         (Ll_test.declare_local ~needs_init:true base_id)
         (Ll_test.seq
            (LL.Set_local (base_id, LL.Constant 1.0))
            (Ll_test.if_at single (pos_cond base_id)
               (Ll_test.set acc
                  [| fx 0 |]
                  (add_bf16 (Ll_test.get acc [| fx 0 |]) (Ll_test.get x [| it k |]))))))
  in
  let opt_guard =
    Ll_test.optimize_scoped ~materialized:[ acc; x ] ~name:"prs_ref_guard" ~raw:raw_ok guard_llc
  in
  let side = mk_node ~prec:bf16 ~dims:[| 2 |] "prs_ref_side" in
  let impure_llc =
    Ll_test.loop_n k 2
      (Ll_test.set acc
         [| fx 0 |]
         (Ll_test.scope_of
            ~orig_indices:[| fx 0 |]
            ~mint:LL.Schedule_minted base_id
            (Ll_test.seq
               (LL.Set_local (base_id, Ll_test.get acc [| fx 0 |]))
               (Ll_test.scatter ~tn:side
                  ~idcs:[| fx 0 |]
                  ~dyn_axis:0
                  ~dyn_value:(Ll_test.embed k, iprec)
                  (LL.Get_local base_id)))))
  in
  let opt_impure =
    Ll_test.optimize_scoped ~materialized:[ acc; x; side ] ~name:"prs_ref_impure" ~raw:raw_ok
      impure_llc
  in
  let impure_vec_llc =
    Ll_test.loop_n k 2
      (Ll_test.set acc
         [| fx 0 |]
         (Ll_test.scope_of
            ~orig_indices:[| fx 0 |]
            ~mint:LL.Schedule_minted base_id
            (Ll_test.seq
               (LL.Set_local (base_id, Ll_test.get acc [| fx 0 |]))
               (Ll_test.set_from_vec ~length:4 ~vec_unop:Ir.Ops.Uint4x32_to_prec_uniform side
                  [| it k |]
                  (LL.Get_local base_id, Ir.Ops.uint4x32)))))
  in
  let opt_impure_vec =
    Ll_test.optimize_scoped ~materialized:[ acc; x; side ] ~name:"prs_ref_impure_vec" ~raw:raw_ok
      impure_vec_llc
  in
  p "Scan_loop inside privatized loop declines typed as Illegal_schedule"
    (declines_illegal_schedule ~sub:"Scan_loop" (fun () ->
         Sched.apply_classified [ pz ~target:acc ~over:k ] opt_scan));
  p "enclosing If guard reading a scope local declines typed as Illegal_schedule"
    (declines_illegal_schedule ~sub:"reads memory" (fun () ->
         Sched.apply_classified [ pz ~target:acc ~over:k ] opt_guard));
  p "Set_dynamic inside a Local_scope body fails entry scope purity as untyped Invalid_argument"
    (raises_untyped_invalid_arg ~sub:"impure scope body" (fun () ->
         Sched.apply_classified [ pz ~target:acc ~over:k ] opt_impure));
  p "Set_from_vec inside a Local_scope body fails entry scope purity as untyped Invalid_argument"
    (raises_untyped_invalid_arg ~sub:"impure scope body" (fun () ->
         Sched.apply_classified [ pz ~target:acc ~over:k ] opt_impure_vec))

let () =
  Test_utils.with_policy
    (fun pol -> { pol with Numerics.bf16_arithmetic = Numerics.Bf16_wide })
    (fun () ->
      direct_rekey_helper_leg ();
      control_widened_scope_leg ();
      repro_if_cond_in_scope_leg ();
      repro_get_dynamic_in_scope_leg ();
      repro_sibling_reads_leg ();
      refused_positions_leg ())
