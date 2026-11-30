(* gh-ocannl-2533: pure HIP timing-queue SIMD-pair phase decoder pin in the cc suite.

   Exercises [Ir.Hip_timing_phase.padding] across all 32 cyclic rotations (both pure simd0/simd1 and
   mixed simd0/simd2 vs simd1/simd3 pairs with realistic gfx1102 HW_ID1 upper bits), wrapped
   transitions, smaller even periods, invalid lengths, unread-sentinel rejection at every index
   (even and odd halves), uniform parity, uneven splits, multi-transition and observed discrete
   gfx1102 cross-SE-skewed patterns, plus formatting helpers and domain-scoped observer nesting. *)

open Base
open Verdict.Claims
module HTP = Ir.Hip_timing_phase

(* Build a realistic gfx1102 HW_ID1 word: - bits 20:18 = se_id (0..1) - bits 17:16 = sa_id (0..1) -
   bits 13:10 = wgp_id (0..3) - bits 9:8 = simd_id (even pair: 0 or 2; odd pair: 1 or 3) - bits 29 =
   1 (matching observed 0x2000_0000 upper bits on gfx1102) *)
let hw_id1 ~se ~sa ~wgp ~simd =
  Unsigned.UInt32.of_int
    (0x2000_0000
    lor ((se land 0x7) lsl 18)
    lor ((sa land 0x3) lsl 16)
    lor ((wgp land 0xf) lsl 10)
    lor ((simd land 0x3) lsl 8))

(* Synthesize one full [workgroups]-entry cycle with odd-to-even transition at [start]. When
   [mix_pair_members] is true, even-pair entries alternate simd0/simd2 (bit 9 varies while bit 8
   stays 0) and odd-pair entries alternate simd1/simd3 (bit 9 varies while bit 8 stays 1), making
   any wrong SIMD mask bit (e.g. 0x200, 0x300, 0x080) fail immediately. *)
let make_rotation ~workgroups ~mix_pair_members start =
  let half = workgroups / 2 in
  Array.init workgroups ~f:(fun i ->
      let pos = (i + workgroups - start) % workgroups in
      let odd = pos >= half in
      let simd =
        match (odd, mix_pair_members && i % 2 = 1) with
        | false, false -> 0
        | false, true -> 2
        | true, false -> 1
        | true, true -> 3
      in
      let se = i % 2 in
      let sa = i / 8 % 2 in
      let wgp = i / 2 % 4 in
      hw_id1 ~se ~sa ~wgp ~simd)

let () =
  let rotations = List.init 32 ~f:Fn.id in

  p_all ~min:32 "all 32 cyclic rotations (simd0/simd1) decode to their exact start pad" rotations
    ~f:(fun start ->
      let ids = make_rotation ~workgroups:32 ~mix_pair_members:false start in
      Option.equal Int.equal (HTP.padding ids) (Some start));

  p_all ~min:32 "all 32 cyclic rotations mixing simd0/simd2 and simd1/simd3 decode to start"
    rotations ~f:(fun start ->
      let ids = make_rotation ~workgroups:32 ~mix_pair_members:true start in
      Option.equal Int.equal (HTP.padding ids) (Some start));

  p_all ~min:6 "boundary rotations (0, 1, 15, 16, 17, 31) handle aligned and wrapped edges"
    [ 0; 1; 15; 16; 17; 31 ] ~f:(fun start ->
      let ids = make_rotation ~workgroups:32 ~mix_pair_members:true start in
      Option.equal Int.equal (HTP.padding ids) (Some start));

  p_all ~min:3 "smaller even workgroup periods (2, 4, 8) decode every rotation" [ 2; 4; 8 ]
    ~f:(fun workgroups ->
      List.for_all (List.init workgroups ~f:Fn.id) ~f:(fun start ->
          let ids = make_rotation ~workgroups ~mix_pair_members:true start in
          Option.equal Int.equal (HTP.padding ids) (Some start)));

  p_all ~min:5 "empty and odd-length arrays are declined" [ 0; 1; 3; 31; 33 ] ~f:(fun len ->
      let ids =
        Array.init len ~f:(fun i ->
            hw_id1 ~se:(i % 2) ~sa:0 ~wgp:0 ~simd:(if i < len / 2 then 0 else 1))
      in
      Option.is_none (HTP.padding ids));

  (* Unread sentinel (0xFFFFFFFF) has bit 8 set, so an odd-half sentinel tests the explicit sentinel
     rejection rather than parity mismatch. Test every index across aligned and rotated cycles. *)
  let sentinel_cases =
    List.concat_map [ 0; 7; 16; 31 ] ~f:(fun start -> List.init 32 ~f:(fun idx -> (start, idx)))
  in
  p_all ~min:128 "unread sentinel at any index (even or odd half) is rejected" sentinel_cases
    ~f:(fun (start, idx) ->
      let ids = make_rotation ~workgroups:32 ~mix_pair_members:true start in
      ids.(idx) <- HTP.unread_sentinel;
      Option.is_none (HTP.padding ids));

  let all_even = Array.init 32 ~f:(fun i -> hw_id1 ~se:(i % 2) ~sa:0 ~wgp:0 ~simd:(i % 2 * 2)) in
  let all_odd =
    Array.init 32 ~f:(fun i -> hw_id1 ~se:(i % 2) ~sa:0 ~wgp:0 ~simd:(1 + (i % 2 * 2)))
  in
  p "uniform all-even and all-odd parity cycles are declined"
    (Option.is_none (HTP.padding all_even) && Option.is_none (HTP.padding all_odd));

  (* Uneven contiguous splits (k even, 32 - k odd) for all k in 1..31 with k <> 16, across multiple
     rotations. *)
  let uneven_cases =
    List.concat_map [ 0; 5; 17; 31 ] ~f:(fun start ->
        List.filter_map
          (List.init 31 ~f:(fun i -> i + 1))
          ~f:(fun evens -> Option.some_if (evens <> 16) (start, evens)))
  in
  p_all ~min:120 "every uneven even/odd split across rotations is declined" uneven_cases
    ~f:(fun (start, evens) ->
      let ids =
        Array.init 32 ~f:(fun i ->
            let pos = (i + 32 - start) % 32 in
            let simd = if pos < evens then 0 else 1 in
            hw_id1 ~se:(i % 2) ~sa:0 ~wgp:0 ~simd)
      in
      Option.is_none (HTP.padding ids));

  (* Multi-transition / cross-SE-skewed patterns observed on discrete gfx1102 during mixed-shape
     searches: each SE individually forms a clean 8/8 rotation, but SE0 and SE1 are skewed past what
     a single idle-GPU padding launch can realign. *)
  let ids_of_hex xs = Array.of_list_map xs ~f:Unsigned.UInt32.of_int in
  (* wgrad:8,128,256,1024 probe 19: SE1 at slot 5 vs SE0 at slot 4 (1-WGP skew, SE1 first) *)
  let skew_1wgp =
    ids_of_hex
      [
        0x20050400;
        0x20010000;
        0x20050800;
        0x20010400;
        0x20050c00;
        0x20010800;
        0x20040100;
        0x20010c00;
        0x20040500;
        0x20000100;
        0x20040900;
        0x20000500;
        0x20040d00;
        0x20000900;
        0x20050100;
        0x20000d00;
        0x20050500;
        0x20010100;
        0x20050900;
        0x20010500;
        0x20050d00;
        0x20010900;
        0x20040000;
        0x20010d00;
        0x20040400;
        0x20000000;
        0x20040800;
        0x20000400;
        0x20040c00;
        0x20000800;
        0x20050000;
        0x20000c00;
      ]
  in
  (* wgrad:256,128,256,1024 probe 17: SE0 at slot 2 vs SE1 at slot 10 (8-WGP opposite-phase skew) *)
  let skew_opposite =
    ids_of_hex
      [
        0x20000800;
        0x20040900;
        0x20000c00;
        0x20040d00;
        0x20010000;
        0x20050100;
        0x20010400;
        0x20050500;
        0x20010800;
        0x20050900;
        0x20010c00;
        0x20050d00;
        0x20000100;
        0x20040000;
        0x20000500;
        0x20040400;
        0x20000900;
        0x20040800;
        0x20000d00;
        0x20040c00;
        0x20010100;
        0x20050000;
        0x20010500;
        0x20050400;
        0x20010900;
        0x20050800;
        0x20010d00;
        0x20050c00;
        0x20000000;
        0x20040100;
        0x20000400;
        0x20040500;
      ]
  in
  let alternating = Array.init 32 ~f:(fun i -> hw_id1 ~se:(i % 2) ~sa:0 ~wgp:0 ~simd:(i % 2)) in
  p_all ~min:3 "cross-SE skewed and alternating multi-transition patterns are declined"
    [ skew_1wgp; skew_opposite; alternating ] ~f:(fun ids -> Option.is_none (HTP.padding ids));

  (* Diagnostic formatters and domain-scoped observer restoration. *)
  let sample =
    [|
      hw_id1 ~se:0 ~sa:0 ~wgp:0 ~simd:0;
      hw_id1 ~se:1 ~sa:0 ~wgp:0 ~simd:1;
      hw_id1 ~se:0 ~sa:0 ~wgp:1 ~simd:2;
      HTP.unread_sentinel;
    |]
  in
  p "parity_string distinguishes even, odd, and unread sentinel entries"
    (String.equal (HTP.parity_string sample) "010?");
  p "ids_hex formats raw uint32 readings as comma-separated 8-digit hex"
    (String.equal (HTP.ids_hex sample) "0x20000000,0x20040100,0x20000600,0xffffffff");

  let outer_seen = ref [] and inner_seen = ref [] in
  let mut_ids = make_rotation ~workgroups:4 ~mix_pair_members:false 2 in
  HTP.with_observer
    (fun ev -> outer_seen := ev :: !outer_seen)
    (fun () ->
      HTP.notify ~ids:mut_ids ~padding:(HTP.padding mut_ids);
      mut_ids.(0) <- HTP.unread_sentinel;
      (try
         HTP.with_observer
           (fun ev -> inner_seen := ev :: !inner_seen)
           (fun () ->
             HTP.notify ~ids:sample ~padding:None;
             failwith "restore")
       with Failure _ -> ());
      HTP.notify ~ids:sample ~padding:(Some 0));
  let observer_ok =
    match (List.rev !outer_seen, !inner_seen) with
    | [ first; third ], [ second ] ->
        Option.equal Int.equal first.padding (Some 2)
        && (not (Unsigned.UInt32.equal first.ids.(0) HTP.unread_sentinel))
        && Option.is_none second.padding
        && Option.equal Int.equal third.padding (Some 0)
    | _ -> false
  in
  p "with_observer delivers copied probe events and restores prior observer on exception"
    observer_ok;

  let raising_calls = ref 0 and outer_after_raise = ref 0 in
  HTP.with_observer
    (fun _ -> Int.incr outer_after_raise)
    (fun () ->
      HTP.with_observer
        (fun _ ->
          Int.incr raising_calls;
          failwith "observer boom")
        (fun () ->
          HTP.notify ~ids:sample ~padding:(Some 0);
          HTP.notify ~ids:sample ~padding:(Some 0));
      HTP.notify ~ids:sample ~padding:(Some 0));
  p "notify contains a raising observer, drops it, and still restores the outer observer"
    (!raising_calls = 1 && !outer_after_raise = 1)
