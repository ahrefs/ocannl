(* gh-ocannl-2538: live compiled and executed fixture where a companion tensor moves between
   launches across two arms while launch ordinals swap (mirroring PR #2415's LeNet pool gradient
   moving from the bias launch to the weight launch).

   - Arm A ships two launches: seg 0: writes [iki_bias_grad; iki_pool_grad] (GPU: grid=[16;1;1],
   block=[1;1;1]) seg 1: writes [iki_weight_grad] (GPU: grid=[16;1;1], block=[4;1;1]) - Arm B moves
   [iki_pool_grad] to the weight launch, serializes the bias launch to one thread on GPU, and swaps
   the two launch ordinals: seg 0: writes [iki_pool_grad; iki_weight_grad] (GPU: grid=[16;1;1],
   block=[1;1;1]) seg 1: writes [iki_bias_grad] (GPU: grid=[1;1;1], block=[1;1;1])

   Both arms run through [Bench_harness.dominant_kernel] on the live backend (Metal on mac-studio,
   cc on CPU). The test pins that each emitted JSON object carries every isolated kernel's
   untruncated [written_tensors] and real [launch_geometry], and that joining rows by written tensor
   (not launch ordinal) pairs [iki_bias_grad] across ordinals 0 <-> 1, [iki_weight_grad] across
   ordinals 1 <-> 0, and tracks [iki_pool_grad] moving from the bias launch to the weight launch. *)

open Base
open Ocannl
module LL = Ir.Low_level
module H = Bench_harness
module U = Yojson.Safe.Util
open Verdict.Claims

let n_out = 16
let n_ch = 4
let node = Ll_test.node_factory ~first_id:253800 ~dims:[| 1 |] ()
let src = node ~dims:[| n_out; n_ch |] "iki_src"
let bias_grad = node ~dims:[| n_out |] "iki_bias_grad"
let weight_grad = node ~dims:[| n_out; n_ch |] "iki_weight_grad"
let pool_grad = node ~dims:[| n_out |] "iki_pool_grad"
let dup_a = node ~dims:[| n_out |] "iki_dup"
let dup_b = node ~dims:[| n_out |] "iki_dup"
let it = Ll_test.iter
let fixed = Ll_test.fixed

let src_values =
  Array.init (n_out * n_ch) ~f:(fun idx ->
      let o = idx / n_ch and c = idx % n_ch in
      Float.of_int (1 + (10 * o) + c))

let expected_bias = Array.init n_out ~f:(fun o -> src_values.(o * n_ch) +. 1.)
let expected_pool = Array.init n_out ~f:(fun o -> src_values.(o * n_ch) *. 2.)
let expected_weight = Array.init (n_out * n_ch) ~f:(fun idx -> src_values.(idx) +. 3.)

let build_seg ~outputs ~name llc =
  Ll_test.optimize ~materialized:[ src ]
    ~requests:(List.concat_map outputs ~f:Ll_test.stored)
    ~name llc

let arm_a_segments ~is_gpu =
  let wg = if is_gpu then LL.Workgroup else LL.Serial in
  let o0 = Ll_test.sym () in
  let seg0 =
    build_seg ~outputs:[ bias_grad; pool_grad ] ~name:"iki_a_bias_pool"
      (Ll_test.loop_n ~axis:LL.Grid o0 n_out
         (Ll_test.seq
            (Ll_test.set bias_grad
               [| it o0 |]
               (Ll_test.add (Ll_test.get src [| it o0; fixed 0 |]) (Ll_test.c 1.)))
            (Ll_test.set pool_grad
               [| it o0 |]
               (Ll_test.mul (Ll_test.get src [| it o0; fixed 0 |]) (Ll_test.c 2.)))))
  in
  let o1 = Ll_test.sym () and c1 = Ll_test.sym () in
  let seg1 ctx =
    Ll_test.optimize_in ~requests:(Ll_test.stored weight_grad) ctx ~name:"iki_a_weight"
      (Ll_test.loop_n ~axis:LL.Grid o1 n_out
         (Ll_test.loop_n ~axis:wg c1 n_ch
            (Ll_test.set weight_grad
               [| it o1; it c1 |]
               (Ll_test.add (Ll_test.get src [| it o1; it c1 |]) (Ll_test.c 3.)))))
  in
  Ll_test.stitch_segments seg0 [ seg1 ]

let arm_b_segments () =
  let o0 = Ll_test.sym () and c0 = Ll_test.sym () in
  let seg0 =
    build_seg ~outputs:[ weight_grad; pool_grad ] ~name:"iki_b_weight_pool"
      (Ll_test.loop_n ~axis:LL.Grid o0 n_out
         (Ll_test.seq
            (Ll_test.loop_n ~axis:LL.Serial c0 n_ch
               (Ll_test.set weight_grad
                  [| it o0; it c0 |]
                  (Ll_test.add (Ll_test.get src [| it o0; it c0 |]) (Ll_test.c 3.))))
            (Ll_test.set pool_grad
               [| it o0 |]
               (Ll_test.mul (Ll_test.get src [| it o0; fixed 0 |]) (Ll_test.c 2.)))))
  in
  let o1 = Ll_test.sym () in
  let seg1 ctx =
    Ll_test.optimize_in ~requests:(Ll_test.stored bias_grad) ctx ~name:"iki_b_bias_serial"
      (Ll_test.loop_n ~axis:LL.Serial o1 n_out
         (Ll_test.set bias_grad
            [| it o1 |]
            (Ll_test.add (Ll_test.get src [| it o1; fixed 0 |]) (Ll_test.c 1.))))
  in
  Ll_test.stitch_segments seg0 [ seg1 ]

let ambiguous_segments () =
  let o0 = Ll_test.sym () and o1 = Ll_test.sym () in
  (* Seg 0 writes BOTH same-labelled nodes [dup_a] and [dup_b] in one kernel; seg 1 writes [dup_b]
     alone. Both writers must survive in seg 0's census with distinct [written_tensor_ids], while
     ["iki_dup"] is flagged in [ambiguous_tensors]. *)
  let seg0 =
    Ll_test.optimize ~materialized:[ src; dup_a; dup_b ] ~name:"iki_dup_both"
      (Ll_test.loop_n ~axis:LL.Grid o0 n_out
         (Ll_test.seq
            (Ll_test.set dup_a
               [| it o0 |]
               (Ll_test.add (Ll_test.get src [| it o0; fixed 0 |]) (Ll_test.c 5.)))
            (Ll_test.set dup_b
               [| it o0 |]
               (Ll_test.add (Ll_test.get src [| it o0; fixed 0 |]) (Ll_test.c 6.)))))
  in
  let seg1 ctx =
    Ll_test.optimize_in ~materialized:[ dup_b ] ctx ~name:"iki_dup_1"
      (Ll_test.loop_n ~axis:LL.Serial o1 n_out
         (Ll_test.set dup_b
            [| it o1 |]
            (Ll_test.add (Ll_test.get src [| it o1; fixed 0 |]) (Ll_test.c 7.))))
  in
  Ll_test.stitch_segments seg0 [ seg1 ]

let compile_and_measure ~name segments =
  let ctx = Context.auto () in
  let first = List.hd_exn (LL.Scheduled.segments segments) in
  let ctx, routine =
    Context.link
      (Context.compile_lowered
         ~kernels_transform:(fun _ -> segments)
         ctx
         (Context.lowering_as_written ~name first))
  in
  let ctx = Context.set_values ctx src src_values in
  let ctx = Context.set_values ctx bias_grad (Array.create ~len:n_out (-99.)) in
  let ctx = Context.set_values ctx pool_grad (Array.create ~len:n_out (-99.)) in
  let ctx = Context.set_values ctx weight_grad (Array.create ~len:(n_out * n_ch) (-99.)) in
  Train.run ctx routine;
  Context.sync ctx;
  let bias_got = Context.get_values ctx bias_grad in
  let pool_got = Context.get_values ctx pool_grad in
  let weight_got = Context.get_values ctx weight_grad in
  let values_ok =
    Ll_test.close bias_got expected_bias
    && Ll_test.close pool_got expected_pool
    && Ll_test.close weight_got expected_weight
  in
  let dk_str = H.dominant_kernel ~calls:2 ~ctx ~bindings:Ir.Indexing.Empty [ routine ] in
  Context.release ctx;
  (values_ok, Yojson.Safe.from_string dk_str)

let written_of entry = U.member "written_tensors" entry |> U.to_list |> List.map ~f:U.to_string
let ids_of entry = U.member "written_tensor_ids" entry |> U.to_list |> List.map ~f:U.to_int
let ambiguous_of entry = U.member "ambiguous_tensors" entry |> U.to_list |> List.map ~f:U.to_string

let geometry_of entry =
  let geo = U.member "launch_geometry" entry in
  let dims k = U.member k geo |> U.to_list |> List.map ~f:U.to_int in
  (dims "grid", dims "block")

let segment_of entry = U.member "segment" entry |> U.to_int

let find_by_tensor kernels tensor =
  List.filter kernels ~f:(fun k -> List.mem (written_of k) tensor ~equal:String.equal)

let companions_of entry tensor =
  List.filter (written_of entry) ~f:(fun w -> not (String.equal w tensor))

let measure_ambiguous segments =
  let ctx = Context.auto () in
  let first = List.hd_exn (LL.Scheduled.segments segments) in
  let ctx, routine =
    Context.link
      (Context.compile_lowered
         ~kernels_transform:(fun _ -> segments)
         ctx
         (Context.lowering_as_written ~name:"iki_ambiguous" first))
  in
  let ctx = Context.set_values ctx src src_values in
  let ctx = Context.set_values ctx dup_a (Array.create ~len:n_out (-99.)) in
  let ctx = Context.set_values ctx dup_b (Array.create ~len:n_out (-99.)) in
  Train.run ctx routine;
  Context.sync ctx;
  let dk_str = H.dominant_kernel ~calls:2 ~ctx ~bindings:Ir.Indexing.Empty [ routine ] in
  Context.release ctx;
  Yojson.Safe.from_string dk_str

let () =
  let probe = Context.auto () in
  let backend = Context.backend_name probe in
  let is_gpu = Ir.Backend_intf.binds_hardware_grid (Context.backend_facts probe) in
  Context.release probe;
  Stdio.eprintf "isolated_kernel_identity: backend=%s is_gpu=%b (not part of the golden)\n%!"
    backend is_gpu;
  let segs_a = arm_a_segments ~is_gpu in
  let segs_b = arm_b_segments () in
  let ok_a, dk_a = compile_and_measure ~name:"iki_arm_a" segs_a in
  let ok_b, dk_b = compile_and_measure ~name:"iki_arm_b" segs_b in
  let dk_amb = measure_ambiguous (ambiguous_segments ()) in
  Stdio.eprintf "isolated_kernel_identity arm A (not part of the golden): %s\n%!"
    (Yojson.Safe.to_string dk_a);
  Stdio.eprintf "isolated_kernel_identity arm B (not part of the golden): %s\n%!"
    (Yojson.Safe.to_string dk_b);
  Stdio.eprintf "isolated_kernel_identity ambiguous (not part of the golden): %s\n%!"
    (Yojson.Safe.to_string dk_amb);
  p "both arms compute the exact discriminating host outputs" (ok_a && ok_b);
  let ks_a = U.member "kernels" dk_a |> U.to_list in
  let ks_b = U.member "kernels" dk_b |> U.to_list in
  let ks_amb = U.member "kernels" dk_amb |> U.to_list in
  p "both arms record both isolated kernels in launch order"
    (List.equal Int.equal (List.map ks_a ~f:segment_of) [ 0; 1 ]
    && List.equal Int.equal (List.map ks_b ~f:segment_of) [ 0; 1 ]);
  let single_name = function [ x ] -> x | _ -> "" in
  let segs_a = LL.Scheduled.segments segs_a and segs_b = LL.Scheduled.segments segs_b in
  let bias_name = single_name (H.written_tensor_names (List.nth_exn segs_b 1)) in
  let weight_name = single_name (H.written_tensor_names (List.nth_exn segs_a 1)) in
  let pool_name =
    single_name
      (List.filter
         (H.written_tensor_names (List.nth_exn segs_a 0))
         ~f:(fun w -> not (String.equal w bias_name)))
  in
  let same_set a b =
    List.equal String.equal
      (List.sort a ~compare:String.compare)
      (List.sort b ~compare:String.compare)
  in
  p "the three written tensor identifiers are distinct and name bias, weight and pool"
    (String.is_substring bias_name ~substring:"iki_bias"
    && String.is_substring weight_name ~substring:"iki_weight"
    && String.is_substring pool_name ~substring:"iki_pool"
    && (not (String.equal bias_name weight_name))
    && (not (String.equal bias_name pool_name))
    && not (String.equal weight_name pool_name));
  p_all "unique-label arms report no ambiguous_tensors and carry distinct per-run node ids"
    (ks_a @ ks_b) ~f:(fun k ->
      let ids = ids_of k in
      List.is_empty (ambiguous_of k)
      && List.length ids = List.length (written_of k)
      && List.length (List.dedup_and_sort ~compare:Int.compare ids) = List.length ids);
  p
    "one kernel writing two same-labelled nodes preserves both writers with distinct ids and flags \
     the label ambiguous"
    (match ks_amb with
    | [ k0; k1 ] ->
        let ids0 = ids_of k0 and ids1 = ids_of k1 in
        List.equal String.equal (written_of k0) [ "iki_dup"; "iki_dup" ]
        && (match ids0 with [ a; b ] -> a <> b | _ -> false)
        && same_set (ambiguous_of k0) [ "iki_dup" ]
        && List.equal String.equal (written_of k1) [ "iki_dup" ]
        && List.length ids1 = 1
        && same_set (ambiguous_of k1) [ "iki_dup" ]
    | _ -> false);
  p "arm A records bias+pool in seg 0 and weight in seg 1"
    (same_set (written_of (List.nth_exn ks_a 0)) [ bias_name; pool_name ]
    && same_set (written_of (List.nth_exn ks_a 1)) [ weight_name ]);
  p "arm B records pool+weight in seg 0 and bias alone in seg 1"
    (same_set (written_of (List.nth_exn ks_b 0)) [ pool_name; weight_name ]
    && same_set (written_of (List.nth_exn ks_b 1)) [ bias_name ]);
  (* Ordinal 1 holds weight in arm A and bias in arm B, so ordinal matching joins unrelated
     kernels. *)
  p_none "ordinal matching pairs unrelated kernels across arms A and B"
    (written_of (List.nth_exn ks_a 1))
    ~f:(fun w -> List.mem (written_of (List.nth_exn ks_b 1)) w ~equal:String.equal);
  (* Joining by written tensor pairs each gradient with its own launch in the other arm and exposes
     the companion moving from the bias launch to the weight launch. *)
  let join_one tensor =
    match (find_by_tensor ks_a tensor, find_by_tensor ks_b tensor) with
    | [ a ], [ b ] -> Some (a, b)
    | _ -> None
  in
  p "joining by bias_grad pairs arm A seg 0 with arm B seg 1 and shows pool_grad left"
    (match join_one bias_name with
    | Some (a, b) ->
        segment_of a = 0
        && segment_of b = 1
        && same_set (companions_of a bias_name) [ pool_name ]
        && same_set (written_of b) [ bias_name ]
    | None -> false);
  p "joining by weight_grad pairs arm A seg 1 with arm B seg 0 and shows pool_grad arrived"
    (match join_one weight_name with
    | Some (a, b) ->
        segment_of a = 1
        && segment_of b = 0
        && same_set (written_of a) [ weight_name ]
        && same_set (companions_of b weight_name) [ pool_name ]
    | None -> false);
  p "joining by pool_grad tracks the companion moving from bias_grad to weight_grad"
    (match join_one pool_name with
    | Some (a, b) ->
        same_set (companions_of a pool_name) [ bias_name ]
        && same_set (companions_of b pool_name) [ weight_name ]
    | None -> false);
  let gpu_leg = Verdict.leg ~when_:is_gpu ~on:backend () in
  let cpu_leg = Verdict.leg ~when_:(not is_gpu) ~on:backend () in
  let eq_geo (g1, b1) (g2, b2) = List.equal Int.equal g1 g2 && List.equal Int.equal b1 b2 in
  Verdict.in_leg ~leg:gpu_leg
    "on GPU, each isolated kernel records its real launch grid/block, including bias serialization"
    (fun label ->
      p label
        (eq_geo (geometry_of (List.nth_exn ks_a 0)) ([ n_out; 1; 1 ], [ 1; 1; 1 ])
        && eq_geo (geometry_of (List.nth_exn ks_a 1)) ([ n_out; 1; 1 ], [ n_ch; 1; 1 ])
        && eq_geo (geometry_of (List.nth_exn ks_b 0)) ([ n_out; 1; 1 ], [ 1; 1; 1 ])
        && eq_geo (geometry_of (List.nth_exn ks_b 1)) ([ 1; 1; 1 ], [ 1; 1; 1 ])));
  Verdict.in_leg ~leg:cpu_leg
    "on CPU, each isolated kernel records its IR Grid loop extents and [1;1;1] for serialized loops"
    (fun label ->
      p label
        (eq_geo (geometry_of (List.nth_exn ks_a 0)) ([ n_out; 1; 1 ], [ 1; 1; 1 ])
        && eq_geo (geometry_of (List.nth_exn ks_a 1)) ([ n_out; 1; 1 ], [ 1; 1; 1 ])
        && eq_geo (geometry_of (List.nth_exn ks_b 0)) ([ n_out; 1; 1 ], [ 1; 1; 1 ])
        && eq_geo (geometry_of (List.nth_exn ks_b 1)) ([ 1; 1; 1 ], [ 1; 1; 1 ])))
