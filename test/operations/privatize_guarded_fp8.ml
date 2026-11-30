(* gh-ocannl-2546: [Schedule.Privatize] must not unconditionally store back untouched narrow/FP8
   cells under non-invariant inner guards or strict sub-bound output masks. When updates are not
   statically guaranteed for every in-bounds transferred cell, [Privatize] tracks per-cell writes in
   a companion [Ops.byte] [Local] tile ([acc_touched]), reset on every [transfer ~into_tile:true]
   and tested before storing back to [target]. Pre-existing guarded [Schedule_minted] [Local_scope]
   writes (from materializing [Unroll]/[Partition] before [Privatize]) are refused typed. *)

open Base
module LL = Ir.Low_level
module Tn = Ir.Tnode
module Sched = Ir.Schedule
module Outcome = Ir.Schedule_outcome
module Nd = Ir.Ndarray
open Verdict.Claims

let fp8 = Ir.Ops.fp8
let single = Ir.Ops.single

let fmt_bytes bs =
  Array.to_list bs |> List.map ~f:(Printf.sprintf "0x%02x") |> String.concat ~sep:" "

let tile_nodes_with_prefix ~prefix ~target (llc : LL.t) =
  let acc = ref [] in
  Ll_test.walk llc ~on_stmt:(function
    | LL.Set { tn; _ }
      when List.equal String.equal tn.Tn.label (prefix :: target.Tn.label)
           && not (List.mem !acc tn ~equal:Tn.equal) ->
        acc := tn :: !acc
    | _ -> ());
  List.rev !acc

let assert_wide_and_touched ~label ~target llc =
  let acc_tiles = tile_nodes_with_prefix ~prefix:"acc" ~target llc in
  let touched_tiles = tile_nodes_with_prefix ~prefix:"acc_touched" ~target llc in
  p_all (label ^ " mints a wide f32 accumulator tile") acc_tiles ~f:(fun tn ->
      Ir.Ops.equal_prec (Lazy.force tn.Tn.storage_prec) single);
  p_all (label ^ " mints a byte acc_touched flag tile") touched_tiles ~f:(fun tn ->
      Ir.Ops.equal_prec (Lazy.force tn.Tn.storage_prec) Ir.Ops.byte)

let assert_wide_without_touched ~label ~target llc =
  let acc_tiles = tile_nodes_with_prefix ~prefix:"acc" ~target llc in
  let touched_tiles = tile_nodes_with_prefix ~prefix:"acc_touched" ~target llc in
  p_all (label ^ " mints a wide f32 accumulator tile") acc_tiles ~f:(fun tn ->
      Ir.Ops.equal_prec (Lazy.force tn.Tn.storage_prec) single);
  p_empty (label ^ " emits no acc_touched flag tile") ~over:acc_tiles touched_tiles

let run_fp8 ~name ~raw ~out ~initial ?(sched = []) code =
  let seed =
    Bigarray.Array1.of_array Bigarray.Char Bigarray.C_layout (Array.map initial ~f:Char.of_int_exn)
    |> Bigarray.genarray_of_array1
  in
  let opt = Ll_test.optimize_scoped ~name ~raw code in
  let opt = if List.is_empty sched then opt else Sched.apply sched opt in
  let ctx, routine = Ll_test.link ~name opt in
  let ctx = Context.from_host ctx out (Nd.Fp8_nd seed) in
  let ctx = Context.run ctx routine in
  let result = Context.to_host ctx out in
  Context.release ctx;
  let bytes =
    match result with
    | Nd.Fp8_nd arr ->
        let arr = Bigarray.array1_of_genarray arr in
        Array.init (Array.length initial) ~f:(fun j -> Char.to_int arr.{j})
    | _ -> failwith "expected FP8 storage"
  in
  (opt, bytes)

(* --- 1. Four-cell discriminating E5M2 fixture: untouched +inf (0x7c), NaN payload (0x7d), partial
   update (1.0 + 0.5 -> 1.5 = 0x3e), and wide single-rounding (8.0 + 0.625 + 0.75 = 9.375 -> 10.0 =
   0x49, vs per-step FP8 rounding staying at 8.0 = 0x48). --- *)
let () =
  let open Ll_test in
  Test_utils.with_policy
    (fun policy -> { policy with Ir.Numerics.narrow_compute_f32 = true })
    (fun () ->
      let build_entry ~first_id ~label =
        let i = sym () and d = sym () in
        let out = node_factory ~prec:fp8 ~first_id ~dims:[| 4 |] () ("pgf8_" ^ label) in
        materialize out;
        let cell = iter i in
        let guard =
          cmp Ir.Ops.Cmplt (embed_idx (aff [ (1, d) ] 5)) (embed_idx (aff [ (3, i) ] 0))
        in
        let contribution = mul_own (c 0.125) (embed_idx (aff [ (1, i); (1, d) ] 2)) in
        let update = set_at out cell (add_own (get out [| cell |]) contribution) in
        let entry = loop_n i 4 (loop_n d 2 (if_ guard update)) in
        (out, i, d, entry)
      in
      let initial = [| 0x7c; 0x7d; 0x3c; 0x48 |] in
      let expected_wide = [| 0x7c; 0x7d; 0x3e; 0x49 |] in
      let expected_per_step = [| 0x7c; 0x7d; 0x3e; 0x48 |] in
      let out_ref, _, _, entry_ref = build_entry ~first_id:25461 ~label:"ref" in
      let _, reference = run_fp8 ~name:"pgf8_ref" ~raw:entry_ref ~out:out_ref ~initial entry_ref in
      let widths = LL.serial_accum_widths ~serialized:(fun _ _ -> false) ~tn:out_ref entry_ref in
      Stdio.eprintf "privatize_guarded_fp8 ref: [%s] (not part of the golden)\n%!"
        (fmt_bytes reference);
      p_all "entry reduction widens at the inner reduction loop" widths ~f:(fun s -> s.LL.sa_widens);
      p_all2 "materialized reference preserves untouched bytes and rounds updated cell once"
        reference expected_wide ~f:Int.equal;
      (* Scalar wide Privatize tile ([tile_dims = [|1|]]). *)
      let out_s, _i_s, d_s, entry_s = build_entry ~first_id:25462 ~label:"scalar" in
      let opt_s, got_s =
        run_fp8 ~name:"pgf8_scalar" ~raw:entry_s ~out:out_s ~initial
          ~sched:[ Sched.privatize ~accum_prec:backend_accum_prec ~target:out_s ~over:d_s ]
          entry_s
      in
      Stdio.eprintf "privatize_guarded_fp8 scalar: [%s] (not part of the golden)\n%!"
        (fmt_bytes got_s);
      assert_wide_and_touched ~label:"scalar guarded Privatize" ~target:out_s opt_s.LL.llc;
      p_all2 "scalar guarded FP8 Privatize matches materialized reference byte for byte" got_s
        reference ~f:Int.equal;
      (* Multi-cell wide Privatize tile via [Swap; Privatize]. *)
      let out_m, i_m, d_m, entry_m = build_entry ~first_id:25463 ~label:"multicell" in
      let opt_m, got_m =
        run_fp8 ~name:"pgf8_multicell" ~raw:entry_m ~out:out_m ~initial
          ~sched:
            [
              Sched.Swap { outer = i_m; inner = d_m };
              Sched.privatize ~accum_prec:backend_accum_prec ~target:out_m ~over:d_m;
            ]
          entry_m
      in
      Stdio.eprintf "privatize_guarded_fp8 multicell: [%s] (not part of the golden)\n%!"
        (fmt_bytes got_m);
      assert_wide_and_touched ~label:"multi-cell guarded Privatize" ~target:out_m opt_m.LL.llc;
      p_all2 "multi-cell guarded FP8 Privatize matches materialized reference byte for byte" got_m
        reference ~f:Int.equal;
      (* Mixed Pad + user guard: [Swap; Pad d to 4; Privatize over d]. At [i = 3], [d + 5 < 9]
         admits padded [d = 2, 3], so [Pad]'s [d < 2] mask is load-bearing too. *)
      let out_p, i_p, d_p, entry_p = build_entry ~first_id:25464 ~label:"pad_mixed" in
      let opt_p, got_p =
        run_fp8 ~name:"pgf8_pad_mixed" ~raw:entry_p ~out:out_p ~initial
          ~sched:
            [
              Sched.Swap { outer = i_p; inner = d_p };
              Sched.Pad { axis = d_p; to_multiple_of = 4 };
              Sched.privatize ~accum_prec:backend_accum_prec ~target:out_p ~over:d_p;
            ]
          entry_p
      in
      Stdio.eprintf "privatize_guarded_fp8 pad_mixed: [%s] (not part of the golden)\n%!"
        (fmt_bytes got_p);
      assert_wide_and_touched ~label:"mixed Pad + user-guard Privatize" ~target:out_p opt_p.LL.llc;
      p_all2 "mixed Pad + user-guard FP8 Privatize matches materialized reference byte for byte"
        got_p reference ~f:Int.equal;
      (* Storage-width control: explicit [acc_prec = fp8] preserves untouched bytes and narrows per
         step ([0x48] on cell 3). *)
      let out_st, i_st, d_st, entry_st = build_entry ~first_id:25465 ~label:"storage" in
      let _opt_st, got_st =
        run_fp8 ~name:"pgf8_storage" ~raw:entry_st ~out:out_st ~initial
          ~sched:
            [
              Sched.Swap { outer = i_st; inner = d_st };
              Sched.Privatize { target = out_st; over = d_st; acc_prec = fp8 };
            ]
          entry_st
      in
      p_all2 "storage-width guarded FP8 Privatize preserves untouched bytes and rounds per step"
        got_st expected_per_step ~f:Int.equal;
      (* Scalar storage-width control (local Codex P1): when a guarded scalar [Privatize] keeps its
         tile at storage precision ([wide = false]), adding a touched flag would turn the loop body
         into a [Seq] and defeat codegen's [peel_accum_nest]. Skipping [d = 0] via [0 < d] then
         adding [0.5] three times to [8.0 (0x48)] must still localize at f32 and round once to [10.0
         (0x49)] (vs per-step [8.0 = 0x48]); when a guard never fires ([3 < d]), untouched
         [0x7c]/[0x7d] stay intact via codegen's [C_syntax.guarded_accum_scope] and raw byte
         copies. *)
      let si = sym () and sd = sym () in
      let out_ss = node_factory ~prec:fp8 ~first_id:25475 ~dims:[| 1 |] () "pgf8_scalar_storage" in
      materialize out_ss;
      let ss_cell = iter si in
      let ss_guard = cmp Ir.Ops.Cmplt (embed_idx (fixed 0)) (embed sd) in
      let ss_entry =
        loop_n si 1
          (loop_n sd 4
             (if_ ss_guard (set_at out_ss ss_cell (add_own (get out_ss [| ss_cell |]) (c 0.5)))))
      in
      let opt_ss, got_ss =
        run_fp8 ~name:"pgf8_scalar_storage" ~raw:ss_entry ~out:out_ss ~initial:[| 0x48 |]
          ~sched:[ Sched.Privatize { target = out_ss; over = sd; acc_prec = fp8 } ]
          ss_entry
      in
      let ss_acc_tiles = tile_nodes_with_prefix ~prefix:"acc" ~target:out_ss opt_ss.LL.llc in
      let ss_touched_tiles =
        tile_nodes_with_prefix ~prefix:"acc_touched" ~target:out_ss opt_ss.LL.llc
      in
      p_all "scalar storage-width guarded Privatize keeps a storage-precision fp8 tile" ss_acc_tiles
        ~f:(fun tn -> Ir.Ops.equal_prec (Lazy.force tn.Tn.storage_prec) fp8);
      p_empty "scalar storage-width guarded Privatize emits no acc_touched tile" ~over:ss_acc_tiles
        ss_touched_tiles;
      p_all2 "scalar storage-width guarded Privatize preserves single-rounding localization (0x49)"
        got_ss [| 0x49 |] ~f:Int.equal;
      let su_i = sym () and su_d = sym () in
      let out_su =
        node_factory ~prec:fp8 ~first_id:25477 ~dims:[| 2 |] () "pgf8_scalar_untouched"
      in
      materialize out_su;
      let su_guard = cmp Ir.Ops.Cmplt (embed_idx (fixed 3)) (embed su_d) in
      let su_entry =
        loop_n su_i 2
          (loop_n su_d 2
             (if_ su_guard
                (set_at out_su (iter su_i) (add_own (get out_su [| iter su_i |]) (c 0.5)))))
      in
      let _, got_su =
        run_fp8 ~name:"pgf8_scalar_untouched" ~raw:su_entry ~out:out_su ~initial:[| 0x7c; 0x7d |]
          ~sched:[ Sched.Privatize { target = out_su; over = su_d; acc_prec = fp8 } ]
          su_entry
      in
      p_all2
        "scalar storage-width guarded Privatize preserves untouched bytes when guard never fires"
        got_su [| 0x7c; 0x7d |] ~f:Int.equal;
      (* Precision-aware guard elision control (local Codex P2): an f32 guard [k + 16777216 <
         16777217] is true in exact integers at [k = 0], but both sides round to [16777216.0f] in
         f32 so no iteration fires. The proof must fail closed on non-integer guard precisions and
         still mint [acc_touched] so untouched [0x7d] is preserved. *)
      let fi = sym () and fk = sym () in
      let out_f32g = node_factory ~prec:fp8 ~first_id:25476 ~dims:[| 2 |] () "pgf8_f32_guard" in
      materialize out_f32g;
      let f32_guard =
        cmp_at single Ir.Ops.Cmplt (embed_idx (aff [ (1, fk) ] 16777216)) (c 16777217.)
      in
      let f32_entry =
        loop_n fi 2
          (loop_n fk 2
             (if_at single f32_guard
                (set_at out_f32g (iter fi) (add_own (get out_f32g [| iter fi |]) (c 1.0)))))
      in
      let f32_initial = [| 0x7c; 0x7d |] in
      let opt_f32g, got_f32g =
        run_fp8 ~name:"pgf8_f32_guard" ~raw:f32_entry ~out:out_f32g ~initial:f32_initial
          ~sched:[ Sched.privatize ~accum_prec:backend_accum_prec ~target:out_f32g ~over:fk ]
          f32_entry
      in
      assert_wide_and_touched ~label:"f32-precision reduction guard Privatize" ~target:out_f32g
        opt_f32g.LL.llc;
      p_all2
        "f32-precision reduction guard Privatize preserves untouched bytes when guard rounds false"
        got_f32g f32_initial ~f:Int.equal)

(* --- 2. Outer-loop reset + mixed Split-remainder & user guard: slot [i_i = 0] is updated in [i_o =
   0] (cell 0) and untouched in [i_o = 1] (cell 3 = 0x7d). --- *)
let () =
  let open Ll_test in
  Test_utils.with_policy
    (fun policy -> { policy with Ir.Numerics.narrow_compute_f32 = true })
    (fun () ->
      let i = sym () and d = sym () in
      let out = node_factory ~prec:fp8 ~first_id:25466 ~dims:[| 5 |] () "pgf8_split_reset" in
      materialize out;
      let cell = iter i in
      let guard = cmp Ir.Ops.Cmplt (embed_idx (aff [ (1, d); (1, i) ] 0)) (embed_idx (fixed 3)) in
      let update = set_at out cell (add_own (get out [| cell |]) (c 0.5)) in
      let entry = loop_n i 5 (loop_n d 2 (if_ guard update)) in
      let initial = [| 0x3c; 0x3c; 0x3c; 0x7d; 0x7c |] in
      let _, reference = run_fp8 ~name:"pgf8_split_ref" ~raw:entry ~out ~initial entry in
      let sp, _i_o, i_i = Sched.split ~axis:i ~factor:3 ~outer:LL.Serial ~inner:LL.Serial in
      let opt, got =
        run_fp8 ~name:"pgf8_split_priv" ~raw:entry ~out ~initial
          ~sched:
            [
              Sched.Pad { axis = i; to_multiple_of = 3 };
              sp;
              Sched.Swap { outer = i_i; inner = d };
              Sched.privatize ~accum_prec:backend_accum_prec ~target:out ~over:d;
            ]
          entry
      in
      Stdio.eprintf
        "privatize_guarded_fp8 split_reset: ref=[%s] got=[%s] (not part of the golden)\n%!"
        (fmt_bytes reference) (fmt_bytes got);
      assert_wide_and_touched ~label:"Split + Swap + Privatize" ~target:out opt.LL.llc;
      p "Split + Swap + Privatize reference keeps untouched cells and updates cell 0"
        (reference.(3) = 0x7d && reference.(4) = 0x7c && reference.(0) <> initial.(0));
      p_all2 "Split + Swap + Privatize matches materialized reference byte for byte" got reference
        ~f:Int.equal)

(* --- 3. Strict sub-bound output mask ([Pad] of a slice loop [i in 0..1] to 4 on [dims = [|4|]]
   emits [i < 2], which [output_mask] accepts because [2 <= 4]): transfer's [< 4] edge guard covers
   cells [2, 3], which must still keep [0x7c] and [0x7d]. --- *)
let () =
  let open Ll_test in
  Test_utils.with_policy
    (fun policy -> { policy with Ir.Numerics.narrow_compute_f32 = true })
    (fun () ->
      let i = sym () and d = sym () in
      let out = node_factory ~prec:fp8 ~first_id:25467 ~dims:[| 4 |] () "pgf8_subbound" in
      materialize out;
      let cell = iter i in
      let update = set_at out cell (add_own (get out [| cell |]) (c 0.5)) in
      let entry = loop_n i 2 (loop_n d 2 update) in
      let initial = [| 0x3c; 0x3c; 0x7c; 0x7d |] in
      let _, reference = run_fp8 ~name:"pgf8_subbound_ref" ~raw:entry ~out ~initial entry in
      let opt, got =
        run_fp8 ~name:"pgf8_subbound_priv" ~raw:entry ~out ~initial
          ~sched:
            [
              Sched.Pad { axis = i; to_multiple_of = 4 };
              Sched.Swap { outer = i; inner = d };
              Sched.privatize ~accum_prec:backend_accum_prec ~target:out ~over:d;
            ]
          entry
      in
      Stdio.eprintf "privatize_guarded_fp8 subbound: ref=[%s] got=[%s] (not part of the golden)\n%!"
        (fmt_bytes reference) (fmt_bytes got);
      assert_wide_and_touched ~label:"strict sub-bound output mask" ~target:out opt.LL.llc;
      p_all2 "strict sub-bound output mask preserves untouched bytes [2, 3]" got reference
        ~f:Int.equal)

(* --- 4. Composition with Unroll/Partition: Privatize BEFORE Unroll/Partition succeeds with wide
   single-rounding and untouched-byte preservation; guarded Local_scope BEFORE Privatize is refused
   as typed Illegal_schedule. --- *)
let () =
  let open Ll_test in
  Test_utils.with_policy
    (fun policy -> { policy with Ir.Numerics.narrow_compute_f32 = true })
    (fun () ->
      let i = sym () and d = sym () in
      let out = node_factory ~prec:fp8 ~first_id:25468 ~dims:[| 3 |] () "pgf8_compose" in
      materialize out;
      let cell = iter i in
      let guard = cmp Ir.Ops.Cmplt (embed d) (embed_idx (aff [ (4, i) ] (-4))) in
      let update = set_at out cell (add_own (get out [| cell |]) (c 0.5)) in
      let entry = loop_n i 3 (loop_n d 4 (if_ guard update)) in
      let initial = [| 0x7c; 0x7d; 0x48 |] in
      let want_wide = [| 0x7c; 0x7d; 0x49 |] in
      let _, got_unroll =
        run_fp8 ~name:"pgf8_priv_unroll" ~raw:entry ~out ~initial
          ~sched:
            [
              Sched.privatize ~accum_prec:backend_accum_prec ~target:out ~over:d;
              Sched.Unroll { axis = d; materialize = true };
            ]
          entry
      in
      let s0 = sym () and s1 = sym () in
      let _, got_part =
        run_fp8 ~name:"pgf8_priv_part" ~raw:entry ~out ~initial
          ~sched:
            [
              Sched.privatize ~accum_prec:backend_accum_prec ~target:out ~over:d;
              Sched.Partition { axis = d; breakpoints = [ 2 ]; segment_indices = [ s0; s1 ] };
            ]
          entry
      in
      p_all2
        "guarded Privatize -> Unroll ~materialize:true keeps single rounding and untouched bytes"
        got_unroll want_wide ~f:Int.equal;
      p_all2 "guarded Privatize -> Partition keeps single rounding and untouched bytes" got_part
        want_wide ~f:Int.equal;
      (* A guarded [Schedule_minted] [Local_scope] minted BEFORE [Privatize] (here [d_i + 1 < i]
         mentions only [d_i] and [i], which [out[i]] separates, so [Unroll ~materialize:true] mints
         a guarded scope inside [d_o]) is refused typed by [Privatize]. *)
      let gi = sym () and d_o = sym () and d_i = sym () in
      let out_sc = node_factory ~prec:fp8 ~first_id:25474 ~dims:[| 4 |] () "pgf8_scope_priv" in
      materialize out_sc;
      let sc_guard = cmp Ir.Ops.Cmplt (embed_idx (aff [ (1, d_i) ] 1)) (embed gi) in
      let sc_entry =
        loop_n gi 4
          (loop_n d_o 2
             (loop_n d_i 2
                (if_ sc_guard
                   (set_at out_sc (iter gi) (add_own (get out_sc [| iter gi |]) (c 0.5))))))
      in
      let opt_sc0 = optimize_scoped ~name:"pgf8_scope_before_priv" ~raw:sc_entry sc_entry in
      let opt_sc_unrolled =
        Sched.apply [ Sched.Unroll { axis = d_i; materialize = true } ] opt_sc0
      in
      let has_minted_scope =
        let found = ref false in
        Ll_test.walk opt_sc_unrolled.LL.llc ~on_stmt:(function
          | LL.Set { tn; llsc = LL.Local_scope { mint = LL.Schedule_minted; _ }; _ }
            when Tn.equal tn out_sc ->
              found := true
          | _ -> ());
        !found
      in
      let refused =
        match
          Sched.apply_classified
            [
              Sched.Unroll { axis = d_i; materialize = true };
              Sched.privatize ~accum_prec:backend_accum_prec ~target:out_sc ~over:d_o;
            ]
            opt_sc0
        with
        | (_ : LL.optimized) -> None
        | exception Outcome.Cause_at (_, cause) -> Some (Outcome.detail_of_cause cause)
      in
      p "pre-existing guarded Schedule_minted Local_scope before Privatize is refused typed"
        (has_minted_scope
        &&
        match refused with
        | Some msg -> String.is_substring msg ~substring:"Local_scope"
        | None -> false))

(* --- 5. Guaranteed-updated controls: unguarded Privatize and padded matmul-style Privatize (exact
   output masks + pure k < K mask satisfied at k = 0) emit no acc_touched tile, and Fuse_epilogue
   keeps fusing padded matmul-style Privatize while refusing conditionally-stored-back Privatize.
   --- *)
let () =
  let open Ll_test in
  Test_utils.with_policy
    (fun policy -> { policy with Ir.Numerics.narrow_compute_f32 = true })
    (fun () ->
      let i = sym () and d = sym () in
      let out = node_factory ~prec:fp8 ~first_id:25469 ~dims:[| 4 |] () "pgf8_unguarded" in
      materialize out;
      let cell = iter i in
      let entry =
        loop_n i 4 (loop_n d 2 (set_at out cell (add_own (get out [| cell |]) (c 0.5))))
      in
      let initial = [| 0x3c; 0x3c; 0x48; 0x48 |] in
      let _, reference = run_fp8 ~name:"pgf8_unguarded_ref" ~raw:entry ~out ~initial entry in
      let opt, got =
        run_fp8 ~name:"pgf8_unguarded_priv" ~raw:entry ~out ~initial
          ~sched:
            [
              Sched.Swap { outer = i; inner = d };
              Sched.privatize ~accum_prec:backend_accum_prec ~target:out ~over:d;
            ]
          entry
      in
      assert_wide_without_touched ~label:"unguarded wide FP8 Privatize" ~target:out opt.LL.llc;
      p_all2 "unguarded wide FP8 Privatize matches materialized reference byte for byte" got
        reference ~f:Int.equal;
      (* Padded matmul-style [i < 5], [j < 5], [k < 3] with an epilogue tail: exact output masks and
         pure reduction-loop mask [0 < 3] prove every valid cell is updated. *)
      let mi = sym () and mj = sym () and mk = sym () in
      let ti = sym () and tj = sym () in
      let d_mm = node_factory ~prec:fp8 ~first_id:25470 ~dims:[| 5; 5 |] () "pgf8_pad_mm" in
      let ep_out = node_factory ~prec:fp8 ~first_id:25471 ~dims:[| 5; 5 |] () "pgf8_pad_ep" in
      materialize d_mm;
      materialize ep_out;
      let mm_body =
        set d_mm [| iter mi; iter mj |] (add_own (get d_mm [| iter mi; iter mj |]) (c 0.25))
      in
      let mm_nest = loop_n mi 5 (loop_n mj 5 (loop_n mk 3 mm_body)) in
      let ep_nest =
        loop_n ti 5
          (loop_n tj 5
             (set ep_out [| iter ti; iter tj |] (add_own (get d_mm [| iter ti; iter tj |]) (c 1.0))))
      in
      let prog = LL.Seq (mm_nest, ep_nest) in
      let opt_mm = optimize_scoped ~name:"pgf8_pad_mm" ~raw:prog prog in
      let sp_i, _io, ii = Sched.split ~axis:mi ~factor:4 ~outer:LL.Serial ~inner:LL.Serial in
      let sp_j, _jo, ji = Sched.split ~axis:mj ~factor:4 ~outer:LL.Serial ~inner:LL.Serial in
      let sp_k, ko, ki = Sched.split ~axis:mk ~factor:2 ~outer:LL.Serial ~inner:LL.Serial in
      let opt_pad =
        Sched.apply
          [
            Sched.Pad { axis = mi; to_multiple_of = 4 };
            Sched.Pad { axis = mj; to_multiple_of = 4 };
            Sched.Pad { axis = mk; to_multiple_of = 2 };
            sp_i;
            sp_j;
            sp_k;
            Sched.Swap { outer = ii; inner = _jo };
            Sched.Swap { outer = ii; inner = ji };
            Sched.Swap { outer = ii; inner = ko };
            Sched.Swap { outer = ii; inner = ki };
            Sched.Swap { outer = ji; inner = ko };
            Sched.Swap { outer = ji; inner = ki };
            Sched.privatize ~accum_prec:backend_accum_prec ~target:d_mm ~over:ko;
          ]
          opt_mm
      in
      assert_wide_without_touched ~label:"padded matmul-style Privatize" ~target:d_mm opt_pad.LL.llc;
      p "padded matmul-style Privatize still admits Fuse_epilogue"
        (Sched.can_fuse_epilogue ~target:d_mm opt_pad);
      (* Conditionally-stored-back Privatize refuses Fuse_epilogue cleanly. *)
      let gi = sym () and gd = sym () and gti = sym () in
      let gd_out = node_factory ~prec:fp8 ~first_id:25472 ~dims:[| 4 |] () "pgf8_fuse_refuse" in
      let gep_out = node_factory ~prec:fp8 ~first_id:25473 ~dims:[| 4 |] () "pgf8_fuse_ep" in
      materialize gd_out;
      materialize gep_out;
      let gguard = cmp Ir.Ops.Cmplt (embed_idx (aff [ (1, gd) ] 1)) (embed gi) in
      let gprog =
        LL.Seq
          ( loop_n gi 4
              (loop_n gd 2
                 (if_ gguard (set_at gd_out (iter gi) (add_own (get gd_out [| iter gi |]) (c 0.5))))),
            loop_n gti 4 (set_at gep_out (iter gti) (add_own (get gd_out [| iter gti |]) (c 1.0)))
          )
      in
      let opt_g =
        optimize_scoped ~name:"pgf8_fuse_refuse" ~raw:gprog gprog
        |> Sched.apply [ Sched.privatize ~accum_prec:backend_accum_prec ~target:gd_out ~over:gd ]
      in
      p "conditionally-stored-back Privatize refuses Fuse_epilogue"
        (not (Sched.can_fuse_epilogue ~target:gd_out opt_g)))
