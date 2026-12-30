(* Row F3 of gh-ocannl-2666 (audit LL-27): [Low_level.parallel_violation] returns the violation of
   the hardware-annotation rules it finds, and its two raising readers --
   [Low_level.validate_parallel], and [Schedule.check_parallel] under [Schedule.or_decline_kernel]
   -- differ only in how they raise THAT violation. Anything else raised beneath the check is a bug
   and propagates: turned into a typed [Illegal_schedule], a Base [_exn] in an analysis the check
   calls would make the tuner decline the schedule and a code generator report a schedule fault.

   One hand-built kernel, a [Workgroup_reduce] lane all-reduce into a declared local, judged at a
   32-lane shuffle width so the check asks the caller's [reassociable] about the local
   ([Low_level.inserted_collectives]). That callback is the seam: an honest one leaves the kernel
   legal, and one raising a Base [_exn] stands in for a failure inside the check. A twin whose
   annotated loop starts at 1 carries a real violation. Fork-join mode, the C backends', keeps the
   write of the result outside the loop legal. *)

open Base
open Ll_builders
open Verdict.Claims
module Outcome = Ir.Schedule_outcome

let node = node_factory ~first_id:2666300 ~dims:[| 64 |] ()
let v = node "pv_v"
let s = node ~dims:[| 1 |] "pv_s"
let acc = LL.get_scope s

let kernel ~from_ =
  let i = sym () in
  ( i,
    LL.Seq
      ( declare_local acc,
        seq
          (loop ~from_ ~axis:LL.Workgroup_reduce ~upto:63 i
             (LL.Set_local (acc, add (LL.Get_local acc) (get v [| iter i |]))))
          (set s [| fixed 0 |] (LL.Get_local acc)) ) )

let _, legal = kernel ~from_:0
let mis_i, misannotated = kernel ~from_:1

let placements =
  let dom = Set.of_list (module Tn) [ s; v ] in
  Tn.Placements.(
    seal
      (admit ~requests:[ (v, Materialize); (s, Materialize) ] (LL.empty_optimize_ctx ())).placements
      ~nodes:dom ~writers:dom ~provenance:(Tn.Site "99:test-setup"))

let honest_calls = ref 0

let honest tn =
  Int.incr honest_calls;
  Tn.equal tn s

(* A failure inside the check, as LL-27 found one: Base's [List.zip_exn] on unequal lists raises
   [Invalid_argument]. *)
let broken _ = List.is_empty (List.zip_exn [ 1 ] [])

let violation ?(fork_join = true) ~reassociable llc =
  LL.parallel_violation ~warp_size:32 ~reassociable ~fork_join placements llc

let raised f = match f () with () -> None | exception e -> Some e

let validate ?(fork_join = true) ~reassociable llc () =
  LL.validate_parallel ~warp_size:32 ~reassociable ~fork_join placements llc

let classified ?(fork_join = true) ~reassociable llc () =
  Ir.Schedule.(
    or_decline_kernel (check_parallel ~warp_size:32 ~reassociable ~fork_join placements llc))

(* What the callback raises on its own: a propagated failure is that exception, message and all, not
   some [Invalid_argument] a wrapper minted in its place. *)
let callback_failure = match broken s with _ -> None | exception Invalid_argument msg -> Some msg

let is_bug = function
  | Some (Invalid_argument msg) -> Option.equal String.equal (Some msg) callback_failure
  | _ -> false

let () =
  p "legal: no violation" (Option.is_none (violation ~reassociable:honest legal));
  p "legal: the check asked the callback about the local" (!honest_calls > 0);
  p "legal: validate_parallel accepts it"
    (Option.is_none (raised (validate ~reassociable:honest legal)));
  p "legal: the classified wrapper accepts it"
    (Option.is_none (raised (classified ~reassociable:honest legal)));
  let found = violation ~reassociable:honest misannotated in
  p "misannotated: parallel_violation returns typed Nonzero_start"
    (Option.equal LL.equal_parallel_violation found
       (Some (LL.Nonzero_start { index = mis_i; from_ = 1 })));
  let msg = Option.value_map found ~default:"" ~f:LL.parallel_violation_message in
  p "misannotated: parallel_violation_message names the loop's start"
    (String.is_suffix msg ~suffix:"must start at 0, starts at 1");
  p "misannotated: validate_parallel raises it, prefixed"
    (match raised (validate ~reassociable:honest misannotated) with
    | Some (Invalid_argument m) -> String.equal m ("Low_level.validate_parallel: " ^ msg)
    | _ -> false);
  p "misannotated: the classified wrapper raises it as an illegal schedule"
    (match raised (classified ~reassociable:honest misannotated) with
    | Some
        (Outcome.Cause_at
           ( Outcome.Backend_codegen,
             Outcome.Illegal_schedule { check = "Low_level.validate_parallel"; detail } )) ->
        String.equal detail ("Low_level.validate_parallel: " ^ msg)
    | _ -> false);
  p "broken callback: parallel_violation lets the Invalid_argument through"
    (is_bug
       (raised (fun () ->
            ignore (violation ~reassociable:broken legal : LL.parallel_violation option))));
  p "broken callback: validate_parallel lets it through"
    (is_bug (raised (validate ~reassociable:broken legal)));
  p "broken callback: the classified wrapper lets it through, unclassified"
    (is_bug (raised (classified ~reassociable:broken legal)));

  (* gh-ocannl-1463: outer-local writes in active hardware loops under [not fork_join]. *)
  let tick s = add (embed s) (c 1.) in
  let sub a b = binop Ir.Ops.Sub a b in
  let y = node ~kind:(Minted { role = Minted_device; by = Site "99:test-setup" }) "pv_y" in
  let local_tn =
    node ~kind:(Minted { role = Minted_virtual; by = Site "99:test-setup" }) ~dims:[| 1 |] "pv_loc"
  in
  let outer_loc = LL.get_scope local_tn in
  let gpu_violation ?(reassociable = fun _ -> false) llc =
    LL.parallel_violation ~warp_size:32 ~reassociable ~fork_join:false placements llc
  in
  (* Discriminating [reassociable] control under [~fork_join:false]: one [Workgroup_reduce]
     accumulation into an outer local, with covered materialized store. Admitted when [reassociable]
     licenses the local, refused as [Outer_local_write_in_hardware_loop] when it does not. *)
  let dp_i = sym () and dp_d = sym () in
  let dp_kernel =
    LL.unflat_lines
      [
        declare_local acc;
        LL.Set_local (acc, c 0.);
        loop ~axis:LL.Workgroup_reduce ~upto:63 dp_i
          (LL.Set_local (acc, add (LL.Get_local acc) (get v [| iter dp_i |])));
        loop ~axis:LL.Workgroup ~upto:63 dp_d (set_at y (iter dp_d) (LL.Get_local acc));
      ]
  in
  p "outer local (Workgroup_reduce): admitted under not fork_join when reassociable licenses it"
    (Option.is_none (gpu_violation ~reassociable:honest dp_kernel));
  p "outer local (Workgroup_reduce): refused when reassociable does not license it"
    (Option.equal LL.equal_parallel_violation
       (gpu_violation ~reassociable:(fun _ -> false) dp_kernel)
       (Some
          (LL.Outer_local_write_in_hardware_loop
             { loop = dp_i; axis = LL.Workgroup_reduce; local = acc })));
  (* Ordinary recurrence disguised as [Workgroup_reduce]: refused even when [reassociable] is
     true. *)
  let rec_i = sym () in
  let disguised_recurrence =
    LL.unflat_lines
      [
        declare_local acc;
        LL.Set_local (acc, c 100.);
        loop ~axis:LL.Workgroup_reduce ~upto:63 rec_i
          (seq (set_at y (iter rec_i) (LL.Get_local acc)) (LL.Set_local (acc, tick rec_i)));
      ]
  in
  p "outer local (Workgroup_reduce): multi-statement recurrence refused even if reassociable"
    (Option.equal LL.equal_parallel_violation
       (gpu_violation ~reassociable:honest disguised_recurrence)
       (Some
          (LL.Outer_local_write_in_hardware_loop
             { loop = rec_i; axis = LL.Workgroup_reduce; local = acc })));
  (* Non-associative single-statement recurrence in [Workgroup_reduce]: refused even if
     reassociable. *)
  let sub_i = sym () in
  let sub_recurrence =
    LL.unflat_lines
      [
        declare_local acc;
        LL.Set_local (acc, c 0.);
        loop ~axis:LL.Workgroup_reduce ~upto:63 sub_i
          (LL.Set_local (acc, sub (LL.Get_local acc) (get v [| iter sub_i |])));
      ]
  in
  p "outer local (Workgroup_reduce): non-associative update refused even if reassociable"
    (Option.equal LL.equal_parallel_violation
       (gpu_violation ~reassociable:honest sub_recurrence)
       (Some
          (LL.Outer_local_write_in_hardware_loop
             { loop = sub_i; axis = LL.Workgroup_reduce; local = acc })));
  (* [Workgroup] and [Grid] outer-local writes under [not fork_join], vs [fork_join:true]. *)
  let wg_i = sym () in
  let outer_in_axis axis =
    LL.unflat_lines
      [
        declare_local outer_loc;
        LL.Set_local (outer_loc, c 100.);
        loop ~axis ~upto:63 wg_i
          (seq
             (set_at y (iter wg_i) (LL.Get_local outer_loc))
             (LL.Set_local (outer_loc, tick wg_i)));
      ]
  in
  p "outer local (Workgroup): refused under not fork_join"
    (Option.equal LL.equal_parallel_violation
       (gpu_violation (outer_in_axis LL.Workgroup))
       (Some
          (LL.Outer_local_write_in_hardware_loop
             { loop = wg_i; axis = LL.Workgroup; local = outer_loc })));
  p "outer local (Grid): refused under not fork_join"
    (Option.equal LL.equal_parallel_violation
       (gpu_violation (outer_in_axis LL.Grid))
       (Some
          (LL.Outer_local_write_in_hardware_loop { loop = wg_i; axis = LL.Grid; local = outer_loc })));
  p "outer local (Grid): admitted under fork_join:true (cc keeps serial fallback)"
    (Option.is_none
       (LL.parallel_violation ~warp_size:0 ~fork_join:true placements (outer_in_axis LL.Grid)));
  (* Nested hardware loops: local declared inside [Grid] but written inside nested [Workgroup]. *)
  let nest_g = sym () and nest_w = sym () in
  let nested_hw =
    loop ~axis:LL.Grid ~upto:3 nest_g
      (LL.unflat_lines
         [
           declare_local outer_loc;
           LL.Set_local (outer_loc, c 0.);
           loop ~axis:LL.Workgroup ~upto:63 nest_w (LL.Set_local (outer_loc, tick nest_w));
         ])
  in
  p "nested Grid/Workgroup: local bound in Grid but written in Workgroup is refused for Workgroup"
    (Option.equal LL.equal_parallel_violation (gpu_violation nested_hw)
       (Some
          (LL.Outer_local_write_in_hardware_loop
             { loop = nest_w; axis = LL.Workgroup; local = outer_loc })));
  (* Duplicate loop symbols (materializing-unroll shape): first copy declares its own local, second
     copy writes an outer local -> refused for the outer local. *)
  let dup_i = sym () in
  let inner_loc = LL.get_scope local_tn in
  let dup_bad =
    LL.unflat_lines
      [
        declare_local outer_loc;
        loop ~axis:LL.Workgroup ~upto:63 dup_i
          (LL.unflat_lines
             [
               declare_local inner_loc;
               LL.Set_local (inner_loc, tick dup_i);
               set_at y (iter dup_i) (LL.Get_local inner_loc);
             ]);
        loop ~axis:LL.Workgroup ~upto:63 dup_i (LL.Set_local (outer_loc, tick dup_i));
      ]
  in
  p "duplicate Workgroup symbol: inner declaration in copy 1 does not mask outer write in copy 2"
    (Option.equal LL.equal_parallel_violation (gpu_violation dup_bad)
       (Some
          (LL.Outer_local_write_in_hardware_loop
             { loop = dup_i; axis = LL.Workgroup; local = outer_loc })));
  (* Duplicate [Workgroup_reduce] symbol with two distinct licensed reassociable locals (unrolled
     query loop shape): admitted. *)
  let dup_e = sym () in
  let acc1 = LL.get_scope s and acc2 = LL.get_scope s in
  let dup_good =
    LL.unflat_lines
      [
        declare_local acc1;
        LL.Set_local (acc1, c 0.);
        loop ~axis:LL.Workgroup_reduce ~upto:63 dup_e
          (LL.Set_local (acc1, add (LL.Get_local acc1) (get v [| iter dup_e |])));
        declare_local acc2;
        LL.Set_local (acc2, c 0.);
        loop ~axis:LL.Workgroup_reduce ~upto:63 dup_e
          (LL.Set_local (acc2, add (LL.Get_local acc2) (get v [| iter dup_e |])));
      ]
  in
  p "duplicate Workgroup_reduce symbol: distinct licensed reassociable locals are admitted"
    (Option.is_none (gpu_violation ~reassociable:honest dup_good));
  (* Read-only outer local: admitted. *)
  let ro_i = sym () in
  let read_only =
    LL.unflat_lines
      [
        declare_local outer_loc;
        LL.Set_local (outer_loc, c 7.);
        loop ~axis:LL.Workgroup ~upto:63 ro_i (set_at y (iter ro_i) (LL.Get_local outer_loc));
      ]
  in
  p "read-only outer local in Workgroup loop is admitted" (Option.is_none (gpu_violation read_only));
  (* Inner-declared local ([Declare_local], [Local_scope], [Scan_loop] carried): admitted. *)
  let in_i = sym () and sc_k = sym () in
  let cr = carry ~init:(c 0.) local_tn in
  let sc_id = LL.get_scope local_tn in
  let inner_all =
    loop ~axis:LL.Workgroup ~upto:63 in_i
      (LL.unflat_lines
         [
           declare_local inner_loc;
           LL.Set_local (inner_loc, tick in_i);
           scan ~upto:2 sc_k ~carried:[ cr ] (set_next cr (add (prev cr) (LL.Get_local inner_loc)));
           set_at y (iter in_i)
             (scope_of ~orig_indices:[| iter in_i |] sc_id (LL.Set_local (sc_id, prev cr)));
         ])
  in
  p "inner Declare_local, Scan_loop carried and Local_scope in Workgroup loop are admitted"
    (Option.is_none (gpu_violation inner_all));
  (* Unit-extent hardware loop ([slot_max_extent = 1]): runs on one thread, admitted. *)
  let unit_i = sym () in
  let unit_extent =
    LL.unflat_lines
      [
        declare_local outer_loc;
        LL.Set_local (outer_loc, c 100.);
        loop ~axis:LL.Workgroup ~upto:0 unit_i
          (seq
             (set_at y (iter unit_i) (LL.Get_local outer_loc))
             (LL.Set_local (outer_loc, tick unit_i)));
      ]
  in
  p "unit-extent Workgroup loop writing an outer local is admitted"
    (Option.is_none (gpu_violation unit_extent));
  (* Dead enclosing or nested loops: unreachable [Set_local] writes do not trigger a violation. *)
  let live_w = sym () and dead_inner = sym () in
  let dead_inner_write =
    LL.unflat_lines
      [
        declare_local outer_loc;
        LL.Set_local (outer_loc, c 100.);
        loop ~axis:LL.Workgroup ~upto:63 live_w
          (seq
             (loop ~axis:LL.Serial ~upto:(-1) dead_inner
                (LL.Set_local (outer_loc, tick dead_inner)))
             (set_at y (iter live_w) (LL.Get_local outer_loc)));
      ]
  in
  p "outer local written only inside a dead nested loop is admitted"
    (Option.is_none (gpu_violation dead_inner_write));
  let dead_outer = sym () and live_in_dead = sym () in
  let live_under_dead =
    LL.unflat_lines
      [
        declare_local outer_loc;
        LL.Set_local (outer_loc, c 100.);
        loop ~axis:LL.Serial ~upto:(-1) dead_outer
          (loop ~axis:LL.Workgroup ~upto:63 live_in_dead
             (LL.Set_local (outer_loc, tick live_in_dead)));
      ]
  in
  p "live Workgroup loop writing an outer local inside a dead outer loop is admitted"
    (Option.is_none (gpu_violation live_under_dead));
  (* Pre-guarded licensed [Workgroup_reduce] of narrower extent than a sibling [Workgroup] loop:
     [guard_annotated_extents] wraps a second identical [If (i < 16)] guard, and
     [strip_launch_guard] peels both so validation and [try_lane_all_reduce] stay consistent. *)
  let pg_e = sym () and pg_d = sym () in
  let pre_guarded =
    LL.unflat_lines
      [
        declare_local acc;
        LL.Set_local (acc, c 0.);
        loop ~axis:LL.Workgroup_reduce ~upto:15 pg_e
          (if_idx
             (lt (embed pg_e) (ic 16))
             (LL.Set_local (acc, add (LL.Get_local acc) (get v [| iter pg_e |]))));
        loop ~axis:LL.Workgroup ~upto:31 pg_d (set_at y (iter pg_d) (LL.Get_local acc));
      ]
  in
  let double_guarded = LL.guard_annotated_extents ~should_guard:(fun _ -> true) pre_guarded in
  p
    "pre-guarded licensed Workgroup_reduce stays recognized before and after \
     guard_annotated_extents"
    (Option.is_none (gpu_violation ~reassociable:honest pre_guarded)
    && Option.is_none (gpu_violation ~reassociable:honest double_guarded)
    && List.length (LL.lane_all_reduce_sites ~reassociable:honest double_guarded) = 1)
