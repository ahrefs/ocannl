(* The non-emptiness guarantee of Verdict's quantified claims (gh-ocannl-729, gh-ocannl-746).

   "every X holds" is TRUE of an empty X. Written as `p "every seed spreads j" (List.for_all seeds
   ~f:...)` it prints the same passing line whether the property was checked on a hundred seeds or
   on none, and the golden records it as verified either way -- the gh-ocannl-601 hazard one level
   up, arriving through `Verdict.p` itself. `p_all`, `p_none`, `p_empty` and `p_exists` carry the
   guard, so the claim is the shortest thing to write AND cannot pass on nothing.

   `p_all2` (gh-ocannl-746) is the same guarantee one type over, on the executed-parity genre: `p L
   (Array.for_all2_exn got want ~f)`, "every cell matches the reference". `Array.for_all2_exn [||]
   [||]` is `true` too, and the emptiness is REACHABLE -- both sides usually come out of
   `Context.get_values`, and a node that stopped being materialized empties them at once, so the
   reference does not discriminate, because it went through the same path. It carries one refusal
   its siblings have no analogue of: a length mismatch is a failed CLAIM naming both lengths, not
   the `Invalid_argument` `Array.for_all2_exn` raises without saying which claim raised it.

   Every guarantee here fires only when a collection is empty, which in a green suite is never --
   the same shape as `generated_provenance`, and the same construction: the passing forms run
   directly, so a module that refused everything could not pass them, and the refusals run as CHILD
   processes whose streams this one captures. Capturing matters for the same reason it does there: a
   refusal prints this repository's failure marker (`FAIL:`, `FAILED:`), and a green run's log must
   not carry those words.

   Two properties, not one. The claim must FAIL on an empty collection -- exit status and a line
   naming emptiness -- and it must print BYTE-IDENTICALLY to `Verdict.p` when the collection is not
   empty, which is what lets ~90 test files convert without their goldens moving. The second is
   checked by running `p` beside each combinator in two children and comparing what each wrote.

   `Verdict.gated` (gh-ocannl-997) rides the same harness for the same second property, one gate
   over: skipped or evaluated, a passing gated claim prints `p`'s line, which is the whole reason it
   exists.

   `p_close` (gh-ocannl-1224) is `p_all2` specialized to float readbacks under a tolerance, and
   rides it for all three properties, plus a fourth: what a VALUE failure adds on stderr -- the
   differing-cell count, the first and the worst cell with both values, and the reference's
   magnitude -- while its stdout stays `p`'s bare `false` line. `p_all2`'s own value failure adds a
   count and a first index there, which is all a predicate over an unknown type can name. *)

open Base
open Verdict.Claims

let run_child mode = Fresh_process.run [ mode ]

let env_with_population selection =
  let var = "OCANNL_TOOL_VERDICT_POPULATION" in
  let same_name = if Stdlib.Sys.win32 then fun a b -> String.Caseless.equal a b else String.equal in
  let kept =
    Unix.environment () |> Array.to_list
    |> List.filter ~f:(fun entry ->
        match String.lsplit2 entry ~on:'=' with
        | Some (name, _) -> not (same_name name var)
        | None -> true)
  in
  Array.of_list (match selection with None -> kept | Some v -> (var ^ "=" ^ v) :: kept)

let run_child_with_population selection mode =
  Fresh_process.run ~env:(env_with_population selection) [ mode ]

(* Refusal needs both the status and the causal stdout line. *)
let refused claim ~line child =
  let ok = Fresh_process.matches ~stream:`Stdout ~exit:1 ~contains:[ line ] child in
  if not ok then Fresh_process.report ~label:claim child;
  Verdict.p claim ok

let seeds = [ 2; 4; 6 ]
let even n = n % 2 = 0
let odd n = n % 2 = 1

(* The executed-parity shape `p_all2` serves: a readback and the reference it is checked against. *)
let got = [| 1.0; 2.0; 3.0 |]
let want = [| 1.0; 2.0; 3.0 |]
let distinct = [ 2; 4; 6 ]

(* gh-ocannl-1703: one claim sequence, written once, run on both sides of a leg. Its evidence is a
   [lazy] that announces itself on stderr when forced, so a closed side that computed it would show;
   its labels exist nowhere else, which is what a renamed claim cannot drift from. *)
let leg_body leg =
  let evidence =
    lazy
      (Stdio.eprintf "leg evidence computed\n%!";
       seeds)
  in
  in_leg ~leg "every leg seed is even" (fun label -> p_all label (Lazy.force evidence) ~f:even);
  in_legf ~leg "%d leg seeds were drawn" 3 (fun label ->
      p label (List.length (Lazy.force evidence) = 3));
  in_leg ~leg "a gate inside a leg claim skips in the claim's own row" (fun label ->
      gated ~when_:false ~on:"an inner capability" label false)

let fixture_leg when_ = Verdict.leg ~when_ ~on:"a fixture backend" ()

(* Every claim below is checked BYTE for byte, including its newline, so stdout has to be the bytes
   `Verdict` wrote rather than the bytes a platform decided they should become. OCaml's stdout is in
   TEXT mode on Windows, which rewrites each "\n" to "\r\n" on the way out; the three shape checks
   that compare a capture against a literal ("the claim: true\n") then failed there and only there,
   while the four that compare two captures against each other passed -- both children being
   rewritten identically. Normalising the comparison instead would have made those three checks pass
   without checking what the module actually prints, which is the whole question. Dune's `(diff)` is
   a TEXT diff, so putting this process's own golden output in binary changes nothing for the
   `.expected` on any platform. The same holds for stderr: the value-failure details
   (gh-ocannl-1224) are checked there byte for byte too, so a child's "\n" must reach the parent as
   "\n" on that stream as well. *)
let () =
  Stdlib.set_binary_mode_out Stdlib.stdout true;
  Stdlib.set_binary_mode_out Stdlib.stderr true

let () =
  let mode =
    match Array.to_list Stdlib.Sys.argv with
    | _ :: m :: _ when not (String.is_prefix m ~prefix:"--") -> m
    | _ -> "holds"
  in
  match mode with
  (* === Must succeed: run directly by the dune rule. === *)
  | "holds" ->
      Verdict.p_all "every seed is even" seeds ~f:even;
      Verdict.p_alli "every seed exceeds its index" seeds ~f:(fun i n -> n > i);
      Verdict.p_all ~min:3 "every one of the three seeds is even" seeds ~f:even;
      Verdict.p_none "no seed is odd" seeds ~f:odd;
      Verdict.p_exists "some seed exceeds four" seeds ~f:(fun n -> n > 4);
      Verdict.p_exists ~min:2 "at least two seeds exceed two" seeds ~f:(fun n -> n > 2);
      Verdict.p_empty "every seed validates" ~over:seeds (List.filter seeds ~f:odd);
      (* An array reaches the SINGLE-collection combinators through [Array.to_list]; the eight array
         sites in the gh-ocannl-729 sweep spell it that way rather than growing a second family of
         entry points. The pairwise one takes arrays, because it compares their lengths. *)
      Verdict.p_all "every sampled value is finite"
        (Array.to_list [| 1.0; 2.0 |])
        ~f:Float.is_finite;
      Verdict.p_all2 "the readback matches the reference cell for cell" got want ~f:Float.equal;
      Verdict.p_all2 ~min:3 "all three cells match the reference" got want ~f:Float.equal;
      pf_all2 "computed %s matches the reference cell for cell" "readback" got want ~f:Float.equal;
      pass_fail_all2 "the PASS/FAIL readback matches the reference" got want ~f:Float.equal;
      p_close "the readback is within an absolute tolerance of the reference" got
        [| 1.25; 2.0; 2.75 |] ~tol:(fun _ -> 0.25);
      p_close "the readback is within a relative tolerance of the reference" [| 100.; 2.0 |]
        [| 101.; 2.0 |] ~tol:(fun w -> 0.01 *. Float.abs w);
      p_close "a zero tolerance admits exactly the equal cells, infinities included"
        [| 1.0; Float.infinity; Float.neg_infinity |] [| 1.0; Float.infinity; Float.neg_infinity |]
        ~tol:(fun _ -> 0.);
      pf_close "computed %s is within tolerance of the reference" "readback" got want ~tol:(fun _ ->
          0.);
      pass_fail_close "the PASS/FAIL readback is within tolerance of the reference" got want
        ~tol:(fun _ -> 0.);
      p_pairwise_distinct "the three source values are pairwise distinct" distinct ~equal:Int.equal
        ~to_string:Int.to_string
  (* === Shape: what a non-empty collection prints, compared against [p]'s own line. === *)
  | "shape_p" -> Verdict.p "the claim" true
  | "shape_p_detail_true" ->
      Verdict.p ~detail:(fun () -> failwith "detail evaluated") "the claim" true
  | "shape_p_detail_false" ->
      Verdict.p ~detail:(fun () -> "measured 3 vs bound 2") "the claim" false
  | "shape_p_detail_multiline" -> Verdict.p ~detail:(fun () -> "line1\nline2\r") "the claim" false
  | "shape_p_detail_in_leg" ->
      in_leg ~leg:(fixture_leg true) "the leg claim" (fun label ->
          p ~detail:(fun () -> "why") label false)
  | "shape_pf_detail_true" ->
      Verdict.pf ~detail:(fun () -> failwith "detail evaluated") "%s claim" "the" true
  | "shape_pf_detail_false" ->
      Verdict.pf ~detail:(fun () -> "missing finish") "%s uses the contract" "tools/x.sh" false
  | "shape_p_all" -> Verdict.p_all "the claim" seeds ~f:even
  | "shape_p_all2" -> Verdict.p_all2 "the claim" got want ~f:Float.equal
  | "shape_pf_all2" -> Verdict.pf_all2 "%s" "the claim" got want ~f:Float.equal
  | "shape_pass_fail" -> Verdict.pass_fail "the claim" true
  | "shape_pass_fail_all2" -> Verdict.pass_fail_all2 "the claim" got want ~f:Float.equal
  | "shape_p_close" -> p_close "the claim" got want ~tol:(fun _ -> 0.)
  | "shape_p_close_what_ran" ->
      p_close ~min:2 ~what_ran:"seed 3" "the claim" got want ~tol:(fun _ -> 0.)
  | "shape_within_only" -> p "the claim" (Verdict.within "the block" got want ~tol:(fun _ -> 0.))
  | "population_fd2_redirected" ->
      (* Mirrors [ppx_expect] and [Stderr_capture]: redirect fd 2 onto a temp file after module
         init, evaluate a passing quantified claim, then verify the redirected capture saw only the
         ordinary [Stdio.eprintf] while the real stderr descriptor received the population row. *)
      let path = Stdlib.Filename.temp_file "verdict_pop_cap" ".stderr" in
      let saved_fd2 = Unix.dup Unix.stderr in
      let capture_fd = Unix.openfile path [ Unix.O_WRONLY; Unix.O_CREAT; Unix.O_TRUNC ] 0o600 in
      Exn.protect
        ~f:(fun () ->
          Stdio.Out_channel.flush Stdio.stderr;
          Unix.dup2 capture_fd Unix.stderr;
          Stdio.eprintf "inside capture\n%!";
          Verdict.p_all "the claim" seeds ~f:even;
          Stdio.Out_channel.flush Stdio.stderr)
        ~finally:(fun () ->
          Unix.dup2 saved_fd2 Unix.stderr;
          Unix.close saved_fd2;
          Unix.close capture_fd);
      let captured =
        Exn.protect
          ~f:(fun () -> Stdio.In_channel.read_all path)
          ~finally:(fun () -> try Stdlib.Sys.remove path with Sys_error _ -> ())
      in
      Verdict.p "in-process fd-2 capture sees no population line"
        (String.equal captured "inside capture\n")
  | "gated_all_bypassed" ->
      gated_all ~when_:true ~on:"a fixture backend"
        ~unless:[ ("contended", true) ]
        "the gated claim" seeds ~f:even
  | "gated_all2_bypassed" ->
      gated_all2 ~when_:true ~on:"a fixture backend"
        ~unless:[ ("contended", true) ]
        "the gated claim" got want ~f:Float.equal
  | "shape_pf_close" -> pf_close "%s" "the claim" got want ~tol:(fun _ -> 0.)
  | "shape_pass_fail_close" -> pass_fail_close "the claim" got want ~tol:(fun _ -> 0.)
  (* gh-ocannl-1224: two of four cells differ beyond 0.25; the second-differing one, at index 3, is
     the furthest from its reference. *)
  | "shape_p_close_false" ->
      p_close ~what_ran:"seed 3" "the claim" [| 1.0; 2.5; 3.0; 4.0 |] [| 1.0; 2.0; 3.0; 8.0 |]
        ~tol:(fun _ -> 0.25)
  | "shape_pass_fail_close_false" ->
      pass_fail_close "the claim" [| 1.0; 2.5; 3.0; 4.0 |] [| 1.0; 2.0; 3.0; 8.0 |] ~tol:(fun _ ->
          0.25)
  (* A NaN outranks a finite distance however large, and the relative tolerance is evaluated at the
     worst cell's reference. *)
  | "close_nan_worst" ->
      p_close "the claim" [| 1.0; Float.nan; 10.0 |] [| 1.0; 2.0; 3.0 |] ~tol:(fun w -> 0.5 *. w)
  (* An infinite distance before a NaN: the NaN is still the worst. *)
  | "close_nan_after_infinity" ->
      p_close "the claim" [| Float.infinity; Float.nan |] [| 1.0; 2.0 |] ~tol:(fun _ -> 0.5)
  (* An infinite reference under a relative tolerance: the tolerance is infinite there, and still
     admits neither a finite value nor the opposite infinity. *)
  | "close_infinite_reference" ->
      p_close "the claim" [| 1.0; Float.neg_infinity |] [| Float.infinity; Float.infinity |]
        ~tol:(fun w -> 1e-5 *. Float.abs w)
  | "shape_p_pairwise_distinct" ->
      p_pairwise_distinct "the claim" distinct ~equal:Int.equal ~to_string:Int.to_string
  | "shape_p_false" -> Verdict.p "the claim" false
  (* gh-ocannl-1160: opposing predicates have the same visits, including after the first refutation.
     The indexed leg records both the supplied index and element. Keep diagnostics on stderr so each
     child's stdout can still be compared byte-for-byte with [p]. *)
  | ( "visits_all_true" | "visits_all_false" | "visits_none_true" | "visits_none_false"
    | "visits_alli_true" | "visits_alli_false" ) as mode ->
      let holds = String.is_suffix mode ~suffix:"_true" in
      let visit i n =
        Stdio.eprintf "visit %d=%d\n%!" i n;
        holds || n <> 2
      in
      if String.is_prefix mode ~prefix:"visits_alli" then Verdict.p_alli "the claim" seeds ~f:visit
      else if String.is_prefix mode ~prefix:"visits_none" then
        Verdict.p_none "the claim" seeds ~f:(fun n -> not (visit 0 n))
      else Verdict.p_all "the claim" seeds ~f:(visit 0)
  (* gh-ocannl-997: a gated claim is [p] where its gate is open and a skip where it is closed, and
     both must print [p]'s passing line. The closed gate is handed a FALSE value and a detail that
     raises, so a skip that evaluated either would show. Children only: a skip announces itself on
     stderr with a sweep record, which this suite's own log must not carry. *)
  | "gated_open" -> gated ~when_:true ~on:"a fixture backend" "the gated claim" true
  | "gated_closed" ->
      gated ~when_:false ~on:"a fixture backend"
        ~detail:(fun () -> failwith "detail evaluated")
        "the gated claim" false
  (* gh-ocannl-926: an outside-sweep owner the record grammar cannot carry is a failed check, and no
     SKIP record is written for it. Children only, for the same reason. *)
  | "owner_empty_alias" ->
      Verdict.skipped
        ~aggregation:(`Outside_sweep (Verdict.Plain_run { alias = ""; forcing = "--forced" }))
        ~backend:"a fixture backend" "the owned claim"
  | "owner_colon_workflow" ->
      Verdict.skipped
        ~aggregation:
          (`Outside_sweep
             (Verdict.Ci_step { workflow = "c:i.yml"; step = "Trace leg"; alias = "t/runtest-x" }))
        ~backend:"a fixture backend" "the owned claim"
  | "owner_colon_os" ->
      Verdict.skipped
        ~aggregation:
          (`Outside_sweep
             (Verdict.Ci_job
                {
                  workflow = "ci.yml";
                  job = "run";
                  os = "win:latest";
                  target = "runtest";
                  alias = "t/runtest-x";
                }))
        ~backend:"a fixture backend" "the owned claim"
  | "gated_false" ->
      gated ~when_:true ~on:"a fixture backend"
        ~detail:(fun () -> "measured 3 vs bound 2")
        "the gated claim" false
  (* The quantified gated forms: open, each prints its combinator's line; closed, each is handed an
     EMPTY population and a predicate that raises, so a skip that read either would show. *)
  | "gated_all_open" ->
      gated_all ~when_:true ~on:"a fixture backend" "the gated claim" seeds ~f:even
  | "gated_alli_open" ->
      gated_alli ~when_:true ~on:"a fixture backend" "the gated claim" seeds ~f:(fun i n -> n > i)
  | "gated_exists_open" ->
      gated_exists ~when_:true ~on:"a fixture backend" "the gated claim" seeds ~f:(fun n -> n > 4)
  | "gated_all2_open" ->
      gated_all2 ~when_:true ~on:"a fixture backend" "the gated claim" got want ~f:Float.equal
  | "gated_all_closed" ->
      gated_all ~when_:false ~on:"a fixture backend" "the gated claim" [] ~f:(fun _ ->
          failwith "predicate evaluated")
  | "gated_alli_closed" ->
      gated_alli ~when_:false ~on:"a fixture backend" "the gated claim" [] ~f:(fun _ _ ->
          failwith "predicate evaluated")
  | "gated_exists_closed" ->
      gated_exists ~when_:false ~on:"a fixture backend" "the gated claim" [] ~f:(fun _ ->
          failwith "predicate evaluated")
  | "gated_all2_closed" ->
      gated_all2 ~when_:false ~on:"a fixture backend" "the gated claim" [||] [| 1.0 |]
        ~f:(fun _ _ -> failwith "predicate evaluated")
  | "gated_all_empty" -> gated_all ~when_:true ~on:"a fixture backend" "the gated claim" [] ~f:even
  | "gated_alli_empty" ->
      gated_alli ~when_:true ~on:"a fixture backend" "the gated claim" [] ~f:(fun i n -> n > i)
  | "gated_exists_empty" ->
      gated_exists ~when_:true ~on:"a fixture backend" "the gated claim" [] ~f:(fun n -> n > 4)
  | "gated_all2_empty" ->
      gated_all2 ~when_:true ~on:"a fixture backend" "the gated claim" [||] [||] ~f:Float.equal
  | "gated_all2_length" ->
      gated_all2 ~when_:true ~on:"a fixture backend" "the gated claim" got [| 1.0; 2.0 |]
        ~f:Float.equal
  | "gated_all2_length_left_empty" ->
      gated_all2 ~when_:true ~on:"a fixture backend" "the gated claim" [||] want ~f:Float.equal
  | "gated_all2_short" ->
      gated_all2 ~min:3 ~when_:true ~on:"a fixture backend" "the gated claim" [| 1.0 |] [| 1.0 |]
        ~f:Float.equal
  | "gated_all2_false" ->
      gated_all2 ~when_:true ~on:"a fixture backend" "the gated claim" got [| 1.0; 9.0; 8.0 |]
        ~f:Float.equal
  | "leg_open" -> leg_body (fixture_leg true)
  | "leg_closed" -> leg_body (fixture_leg false)
  | "leg_sub_closed" ->
      leg_body
        (* The inner gate is a constant: one read off [seeds], the population the leg's claims range
           over, is the self-gate the ratchet refuses (gh-ocannl-1893). *)
        (Verdict.sub_leg (fixture_leg true) ~when_:(lazy false) ~on:"a fixture capability")
  | "leg_sub_outer_closed" ->
      leg_body
        (Verdict.sub_leg (fixture_leg false)
           ~when_:(lazy (failwith "inner gate evaluated"))
           ~on:"a fixture capability")
  (* A leg claim whose evaluation is anything but the one [<label>: <bool>] claim under its own
     label: each would print, open, a row the closed side does not. *)
  | "leg_misnamed" ->
      in_leg ~leg:(fixture_leg true) "the leg claim" (fun _ -> p "a restated leg claim" true)
  | "leg_pass_fail" ->
      in_leg ~leg:(fixture_leg true) "the leg claim" (fun label -> pass_fail label true)
  | "leg_silent" -> in_leg ~leg:(fixture_leg true) "the leg claim" (fun label -> claim label true)
  | "leg_twice" ->
      in_leg ~leg:(fixture_leg true) "the leg claim" (fun label ->
          p label true;
          p label true)
  | "shape_p_all_false" -> Verdict.p_all "the claim" seeds ~f:odd
  | "shape_p_all2_false" -> Verdict.p_all2 "the claim" got [| 1.0; 9.0; 3.0 |] ~f:Float.equal
  (* === Must be refused: run as children by [refusals]. === *)
  | "all_empty" -> Verdict.p_all "every seed is even" [] ~f:even
  | "all_short" -> Verdict.p_all ~min:3 "every one of the three seeds is even" [ 2 ] ~f:even
  | "none_empty" -> Verdict.p_none "no seed is odd" [] ~f:odd
  | "alli_empty" -> Verdict.p_alli "every seed exceeds its index" [] ~f:(fun i n -> n > i)
  | "exists_empty" -> Verdict.p_exists "some seed exceeds four" [] ~f:(fun n -> n > 4)
  | "exists_short" ->
      Verdict.p_exists ~min:2 "at least two seeds exceed four" seeds ~f:(fun n -> n > 4)
  | "exists_none" -> Verdict.p "the claim" (List.exists seeds ~f:odd)
  | "exists_none_combinator" -> Verdict.p_exists "the claim" seeds ~f:odd
  | "empty_over_empty" -> Verdict.p_empty "every seed validates" ~over:[] []
  (* gh-ocannl-746: the pairwise refusals. A de-materialized node empties BOTH sides at once, so
     "both empty" is the shape the executed-parity claims actually go vacuous in. *)
  | "all2_empty" ->
      Verdict.p_all2 "the readback matches the reference cell for cell" [||] [||] ~f:Float.equal
  | "all2_length" ->
      Verdict.p_all2 "the readback matches the reference cell for cell" got [| 1.0; 2.0 |]
        ~f:Float.equal
  | "all2_length_left_empty" ->
      Verdict.p_all2 "the readback matches the reference cell for cell" [||] want ~f:Float.equal
  | "all2_short" ->
      Verdict.p_all2 ~min:3 "all three cells match the reference" [| 1.0 |] [| 1.0 |] ~f:Float.equal
  | "pf_all2_empty" ->
      Verdict.pf_all2 "computed %s matches the reference" "readback" [||] [||] ~f:Float.equal
  | "pass_fail_all2_empty_detail" ->
      Verdict.pass_fail_all2 "the readback matches the reference" [||] [||] ~f:Float.equal
        ~detail:(fun () -> "got []")
  | "pass_fail_all2_length" ->
      Verdict.pass_fail_all2 "the readback matches the reference" got [| 1.0; 2.0 |] ~f:Float.equal
  | "close_empty" ->
      p_close "the readback is within tolerance of the reference" [||] [||] ~tol:(fun _ -> 1.)
  | "close_length" ->
      p_close "the readback is within tolerance of the reference" got [| 1.0; 2.0 |] ~tol:(fun _ ->
          1.)
  | "close_short" ->
      p_close ~min:3 "all three cells are within tolerance" [| 1.0 |] [| 1.0 |] ~tol:(fun _ -> 1.)
  | "pf_close_empty" ->
      pf_close "computed %s is within tolerance" "readback" [||] [||] ~tol:(fun _ -> 1.)
  | "pass_fail_close_length" ->
      pass_fail_close "the readback is within tolerance" got [| 1.0; 2.0 |] ~tol:(fun _ -> 1.)
  | "pairwise_empty" ->
      p_pairwise_distinct "the source values are pairwise distinct" [] ~equal:Int.equal
        ~to_string:Int.to_string
  | "pairwise_singleton" ->
      p_pairwise_distinct "the source values are pairwise distinct" [ 7 ] ~equal:Int.equal
        ~to_string:Int.to_string
  | "pairwise_collision" ->
      p_pairwise_distinct "the source values are pairwise distinct" [ 7; 11; 7 ] ~equal:Int.equal
        ~to_string:Int.to_string
  (* post-1-task-4: a floor below one is a programming error, refused at the call whatever the
     collection holds -- non-empty ones included, where [~min:0] used to pass as [~min:1] does. *)
  | "min0_all" -> Verdict.p_all ~min:0 "every seed is even" seeds ~f:even
  | "min0_none" -> Verdict.p_none ~min:0 "no seed is odd" seeds ~f:odd
  | "min0_alli" ->
      Verdict.p_alli ~min:(-1) "every seed exceeds its index" seeds ~f:(fun i n -> n > i)
  | "min0_empty" -> Verdict.p_empty ~min:0 "no seed is odd" ~over:seeds []
  | "min0_exists" -> Verdict.p_exists ~min:0 "some seed is even" seeds ~f:even
  | "min0_all2" -> Verdict.p_all2 ~min:0 "the readback matches" got want ~f:Float.equal
  | "min0_pass_fail_all2" ->
      Verdict.pass_fail_all2 ~min:0 "the readback matches" got want ~f:Float.equal
  | "min0_close" -> p_close ~min:0 "the readback is close" got want ~tol:(fun _ -> 1.)
  | "min0_within" ->
      Verdict.p "the readback is close"
        (Verdict.within ~min:0 "the readback" got want ~tol:(fun _ -> 1.))
  | "min0_pass_fail_close" ->
      pass_fail_close ~min:0 "the readback is close" got want ~tol:(fun _ -> 1.)
  | "min0_gated_all_open" ->
      gated_all ~min:0 ~when_:true ~on:"a fixture backend" "every seed is even" seeds ~f:even
  | "min0_gated_alli_open" ->
      gated_alli ~min:0 ~when_:true ~on:"a fixture backend" "every seed exceeds its index" seeds
        ~f:(fun i n -> n > i)
  | "min0_gated_exists_open" ->
      gated_exists ~min:0 ~when_:true ~on:"a fixture backend" "some seed is even" seeds ~f:even
  | "min0_gated_all2_open" ->
      gated_all2 ~min:0 ~when_:true ~on:"a fixture backend" "the readback matches" got want
        ~f:Float.equal
  (* Where the gate is closed the claim is not evaluated, its floor included: a floor computed from
     the gated population, [~min:(List.length xs)], is zero exactly there. *)
  | "min0_gated_all_closed" ->
      gated_all ~min:0 ~when_:false ~on:"a fixture backend" "the gated claim" [] ~f:even
  | "min0_gated_all2_closed" ->
      gated_all2 ~min:0 ~when_:false ~on:"a fixture backend" "the gated claim" [||] [||]
        ~f:Float.equal
  | "refusals" ->
      List.iter [ "all"; "none"; "alli" ] ~f:(fun quantifier ->
          List.iter [ true; false ] ~f:(fun holds ->
              let mode = Printf.sprintf "visits_%s_%b" quantifier holds in
              let status, stdout, stderr = run_child mode in
              let visits =
                String.split_lines stderr
                |> List.filter ~f:(fun line -> String.is_prefix line ~prefix:"visit ")
              in
              let expected_visits =
                if String.equal quantifier "alli" then [ "visit 0=2"; "visit 1=4"; "visit 2=6" ]
                else [ "visit 0=2"; "visit 0=4"; "visit 0=6" ]
              in
              Verdict.claimf "%s evaluates every element in order and preserves its verdict" mode
                (Poly.equal status (Unix.WEXITED (if holds then 0 else 1))
                && String.equal stdout (if holds then "the claim: true\n" else "the claim: false\n")
                && List.equal String.equal visits expected_visits)));
      refused "an `every` claim over an empty collection fails rather than passing vacuously"
        ~line:"every seed is even (empty): false" (run_child "all_empty");
      refused "a collection below its stated floor fails, naming the shortfall"
        ~line:"every one of the three seeds is even (only 1 of 3): false" (run_child "all_short");
      refused "a `no X is` claim over an empty collection fails rather than passing vacuously"
        ~line:"no seed is odd (empty): false" (run_child "none_empty");
      refused
        "an indexed `every` claim over an empty collection fails rather than passing vacuously"
        ~line:"every seed exceeds its index (empty): false" (run_child "alli_empty");
      refused "a `some X` claim over an empty collection names emptiness rather than the property"
        ~line:"some seed exceeds four (empty): false" (run_child "exists_empty");
      (* Codex P2, round 1: `~min` on an existential counts WITNESSES. Read as a population floor it
         would pass "at least two seeds exceed four" on a three-seed list with one such seed, which
         is the false green this module exists to prevent. *)
      refused "a `~min:n` existential counts witnesses, not the population it searched"
        ~line:"at least two seeds exceed four (only 1 of 2 match): false" (run_child "exists_short");
      refused "an emptiness claim about a derived subset fails when the population is empty too"
        ~line:"every seed validates (empty): false" (run_child "empty_over_empty");
      refused
        "an executed-parity claim over two empty readbacks fails rather than passing vacuously"
        ~line:"the readback matches the reference cell for cell (empty): false"
        (run_child "all2_empty");
      (* A mismatch is a CLAIM line, not the `Invalid_argument` `Array.for_all2_exn` raises: an
         exception fails the run without naming which claim, and the two lengths are the finding. *)
      refused "a length mismatch is reported as a failed claim naming both lengths"
        ~line:"the readback matches the reference cell for cell (length 3 vs 2): false"
        (run_child "all2_length");
      refused "a one-sided empty readback reports the mismatch rather than plain emptiness"
        ~line:"the readback matches the reference cell for cell (length 0 vs 3): false"
        (run_child "all2_length_left_empty");
      refused "a pair below its stated floor fails, naming the shortfall"
        ~line:"all three cells match the reference (only 1 of 3): false" (run_child "all2_short");
      refused "a computed-label executed-parity claim refuses two empty readbacks"
        ~line:"computed readback matches the reference (empty): false" (run_child "pf_all2_empty");
      refused "a PASS/FAIL parity claim keeps its empty reason and caller detail"
        ~line:"the readback matches the reference: FAIL (empty; got [])"
        (run_child "pass_fail_all2_empty_detail");
      refused "a PASS/FAIL parity claim reports a length mismatch without raising"
        ~line:"the readback matches the reference: FAIL (length 3 vs 2)"
        (run_child "pass_fail_all2_length");
      refused "a float-parity claim over two empty readbacks fails rather than passing vacuously"
        ~line:"the readback is within tolerance of the reference (empty): false"
        (run_child "close_empty");
      refused "a float-parity claim reports a length mismatch as a failed claim naming both lengths"
        ~line:"the readback is within tolerance of the reference (length 3 vs 2): false"
        (run_child "close_length");
      refused "a float-parity pair below its stated floor fails, naming the shortfall"
        ~line:"all three cells are within tolerance (only 1 of 3): false" (run_child "close_short");
      refused "a computed-label float-parity claim refuses two empty readbacks"
        ~line:"computed readback is within tolerance (empty): false" (run_child "pf_close_empty");
      refused "a PASS/FAIL float-parity claim reports a length mismatch without raising"
        ~line:"the readback is within tolerance: FAIL (length 3 vs 2)"
        (run_child "pass_fail_close_length");
      refused "pairwise distinctness refuses an empty source population"
        ~line:"the source values are pairwise distinct (empty): false" (run_child "pairwise_empty");
      refused "pairwise distinctness requires at least two source values"
        ~line:"the source values are pairwise distinct (only 1 of 2): false"
        (run_child "pairwise_singleton");
      refused "pairwise distinctness reports the first colliding pair directly"
        ~line:"the source values are pairwise distinct (collision: 7 = 7): false"
        (run_child "pairwise_collision");
      (* post-1-task-4: `~min:0` reads as "emptiness passes" and used to mean `~min:1`. It is an
         [Invalid_argument] now -- an uncaught exception, exit 2, before any claim line -- whose
         message names the form that does mean emptiness passes and why the quantifier refuses. *)
      List.iter
        [
          "min0_all";
          "min0_none";
          "min0_alli";
          "min0_empty";
          "min0_exists";
          "min0_all2";
          "min0_pass_fail_all2";
          "min0_close";
          "min0_within";
          "min0_pass_fail_close";
          "min0_gated_all_open";
          "min0_gated_alli_open";
          "min0_gated_exists_open";
          "min0_gated_all2_open";
        ] ~f:(fun mode ->
          let ((_, stdout, _) as child) = run_child mode in
          let ok =
            Fresh_process.matches ~stream:`Stderr ~exit:2
              ~contains:
                [
                  "Invalid_argument";
                  "but a quantified claim's floor is at least 1";
                  "a vacuous quantifier is refused by design (gh-ocannl-729)";
                  "A claim whose passing case is emptiness is Verdict.p_empty ~over:";
                ]
              child
            && String.is_empty stdout
          in
          if not ok then Fresh_process.report ~label:mode child;
          Verdict.claimf "%s refuses a floor below 1 at the call, naming the emptiness form" mode ok);
      let closed_status, closed_stdout, closed_stderr = run_child "min0_gated_all_closed" in
      let closed2_status, closed2_stdout, closed2_stderr = run_child "min0_gated_all2_closed" in
      Verdict.p "a closed gate skips a zero floor with the claim, printing gated's passing line"
        (Poly.equal closed_status (Unix.WEXITED 0)
        && String.equal closed_stdout "the gated claim: true\n"
        && (not (String.is_substring closed_stderr ~substring:"Invalid_argument"))
        && Poly.equal closed2_status (Unix.WEXITED 0)
        && String.equal closed2_stdout "the gated claim: true\n"
        && not (String.is_substring closed2_stderr ~substring:"Invalid_argument"));
      (* gh-ocannl-2973: [p ?detail] and [pf ?detail] evaluate their detail only on failure,
         rendering through [short_fail] while keeping passing rows byte-identical to [p]. *)
      let p_dt_status, p_dt_out, p_dt_err = run_child "shape_p_detail_true" in
      let pf_dt_status, pf_dt_out, pf_dt_err = run_child "shape_pf_detail_true" in
      Verdict.p
        "passing `p ~detail` and `pf ~detail` print `p`'s row without evaluating their detail"
        (Poly.equal p_dt_status (Unix.WEXITED 0)
        && Poly.equal pf_dt_status (Unix.WEXITED 0)
        && String.equal p_dt_out "the claim: true\n"
        && String.equal pf_dt_out "the claim: true\n"
        && (not (String.is_substring p_dt_err ~substring:"detail evaluated"))
        && not (String.is_substring pf_dt_err ~substring:"detail evaluated"));
      let p_df_status, p_df_out, p_df_err = run_child "shape_p_detail_false" in
      Verdict.p "failing `p ~detail` renders `<label> (<detail>): false` on stdout and stderr"
        (Poly.equal p_df_status (Unix.WEXITED 1)
        && String.equal p_df_out "the claim (measured 3 vs bound 2): false\n"
        && String.is_substring p_df_err
             ~substring:"FAIL: the claim (measured 3 vs bound 2): false\n");
      let pf_df_status, pf_df_out, pf_df_err = run_child "shape_pf_detail_false" in
      Verdict.p "failing `pf ~detail` renders `<label> (<detail>): false` on stdout and stderr"
        (Poly.equal pf_df_status (Unix.WEXITED 1)
        && String.equal pf_df_out "tools/x.sh uses the contract (missing finish): false\n"
        && String.is_substring pf_df_err
             ~substring:"FAIL: tools/x.sh uses the contract (missing finish): false\n");
      let p_ml_status, p_ml_out, _ = run_child "shape_p_detail_multiline" in
      Verdict.p "failing `p ~detail` sanitizes control characters in its detail onto one line"
        (Poly.equal p_ml_status (Unix.WEXITED 1)
        && String.equal p_ml_out "the claim (line1 line2 ): false\n");
      let leg_df_status, leg_df_out, leg_df_err = run_child "shape_p_detail_in_leg" in
      Verdict.p "failing `p ~detail` inside `in_leg` satisfies the single boolean-row invariant"
        (Poly.equal leg_df_status (Unix.WEXITED 1)
        && String.equal leg_df_out "the leg claim (why): false\n"
        && not (String.is_substring leg_df_err ~substring:"must make exactly one claim"));
      refused "an evaluated gated claim that fails names its detail in p's dialect"
        ~line:"the gated claim (measured 3 vs bound 2): false" (run_child "gated_false");
      (* The trap gh-ocannl-997 removes: a skip must print what an evaluated pass prints, so the
         golden is one file whichever side of the gate a host lands on. *)
      let open_status, gated_open, _ = run_child "gated_open" in
      let closed_status, gated_closed, closed_stderr = run_child "gated_closed" in
      Verdict.p "a gated claim prints the same passing line whether evaluated or skipped"
        (String.equal gated_open "the gated claim: true\n" && String.equal gated_open gated_closed);
      Verdict.p "a closed gate exits 0 without evaluating the value or the detail"
        (Poly.equal open_status (Unix.WEXITED 0)
        && Poly.equal closed_status (Unix.WEXITED 0)
        && not (String.is_substring closed_stderr ~substring:"detail evaluated"));
      Verdict.p "a closed gate announces the skip on stderr, naming what it ran on"
        (String.is_substring closed_stderr
           ~substring:"SKIPPED on a fixture backend (vacuous): the gated claim");
      List.iter
        [
          ("owner_empty_alias", "its alias is empty");
          ("owner_colon_workflow", "its workflow \"c:i.yml\" holds a colon");
          ("owner_colon_os", "its os \"win:latest\" holds a colon");
        ]
        ~f:(fun (mode, why) ->
          let ((_, _, stderr) as child) = run_child mode in
          let ok =
            Fresh_process.matches ~stream:`Stderr ~exit:1
              ~contains:[ "cannot be recorded: " ^ why ]
              child
            && not (String.is_substring stderr ~substring:"OCANNL_TOOL_VERDICT_SKIP")
          in
          if not ok then Fresh_process.report ~label:mode child;
          Verdict.pf
            "an outside-sweep owner the record cannot carry (%s) fails the run and writes no skip \
             record (%s)"
            why mode ok);
      let ci_job_owner =
        Verdict.Ci_job
          {
            workflow = "ci.yml";
            job = "run";
            os = "windows-latest";
            target = "runtest";
            alias = "test/operations/runtest-cc_temp_library_sweep";
          }
      in
      Verdict.p "Verdict.sweep_owner_field and sweep_owner_of_field round-trip a Ci_job owner"
        (Poly.equal
           (Verdict.sweep_owner_of_field (Verdict.sweep_owner_field ci_job_owner))
           (Some ci_job_owner));
      (* The quantified gated forms keep both properties, and an open gate keeps the floor. *)
      List.iter [ "gated_all"; "gated_alli"; "gated_exists"; "gated_all2" ] ~f:(fun form ->
          let open_status, opened, _ = run_child (form ^ "_open") in
          let closed_status, closed, closed_stderr = run_child (form ^ "_closed") in
          Verdict.claimf "%s prints gated's passing line whether evaluated or skipped" form
            (String.equal opened gated_open && String.equal closed gated_open);
          Verdict.claimf
            "%s's closed gate exits 0, announcing the skip, without reading its population" form
            (Poly.equal open_status (Unix.WEXITED 0)
            && Poly.equal closed_status (Unix.WEXITED 0)
            && String.is_substring closed_stderr
                 ~substring:"SKIPPED on a fixture backend (vacuous): the gated claim"
            && not (String.is_substring closed_stderr ~substring:"predicate evaluated"));
          refused
            (Printf.sprintf "%s refuses an empty population where its gate is open" form)
            ~line:"the gated claim (empty): false"
            (run_child (form ^ "_empty")));
      refused "gated_all2 reports a length mismatch as a failed claim naming both lengths"
        ~line:"the gated claim (length 3 vs 2): false" (run_child "gated_all2_length");
      refused "gated_all2 reports a one-sided empty readback as a length mismatch"
        ~line:"the gated claim (length 0 vs 3): false"
        (run_child "gated_all2_length_left_empty");
      refused "gated_all2 reports a pair below its stated floor, naming the shortfall"
        ~line:"the gated claim (only 1 of 3): false" (run_child "gated_all2_short");
      let g2_status, g2_out, g2_err = run_child "gated_all2_false" in
      Verdict.p
        "an open gated_all2 value failure prints `p`'s bare false row and names the failing-cell \
         count and first cell on stderr"
        (Poly.equal g2_status (Unix.WEXITED 1)
        && String.equal g2_out "the gated claim: false\n"
        && String.is_substring g2_err
             ~substring:
               "the gated claim: 2 of 3 cells fail the predicate; first at 1 (not part of the \
                golden)\n");
      (* gh-ocannl-1703: a leg's two sides print one sequence, because there is one sequence. *)
      let leg_rows =
        "every leg seed is even: true\n\
         3 leg seeds were drawn: true\n\
         a gate inside a leg claim skips in the claim's own row: true\n"
      in
      let leg_runs =
        List.map [ "leg_open"; "leg_closed"; "leg_sub_closed"; "leg_sub_outer_closed" ]
          ~f:(fun mode -> (mode, run_child mode))
      in
      p_all "every side of a leg prints the one claim sequence, in its order, and exits 0" leg_runs
        ~f:(fun (_, (status, stdout, _)) ->
          Poly.equal status (Unix.WEXITED 0) && String.equal stdout leg_rows);
      let leg_stderr mode =
        match List.Assoc.find leg_runs mode ~equal:String.equal with
        | Some (_, _, stderr) -> stderr
        | None -> ""
      in
      let skips_on on stderr =
        List.count (String.split_lines stderr) ~f:(String.is_prefix ~prefix:("SKIPPED on " ^ on))
      in
      let open_stderr = leg_stderr "leg_open" in
      p "an open leg computes its evidence once, and skips only the nested gate"
        (List.count (String.split_lines open_stderr) ~f:(String.equal "leg evidence computed") = 1
        && skips_on "an inner capability" open_stderr = 1
        && skips_on "a fixture backend" open_stderr = 0);
      p_all "a closed leg skips every claim on its gate without computing the evidence"
        [
          ("leg_closed", "a fixture backend");
          ("leg_sub_closed", "a fixture capability");
          ("leg_sub_outer_closed", "a fixture backend");
        ]
        ~f:(fun (mode, on) ->
          let stderr = leg_stderr mode in
          skips_on on stderr = 3
          && (not (String.is_substring stderr ~substring:"leg evidence computed"))
          && not (String.is_substring stderr ~substring:"inner gate evaluated"));
      List.iter [ "leg_misnamed"; "leg_pass_fail"; "leg_silent"; "leg_twice" ] ~f:(fun mode ->
          refused
            (Printf.sprintf "%s: a leg claim must make exactly its own one-row claim" mode)
            ~line:
              "FAIL: leg claim \"the leg claim\": its evaluation must make exactly one claim under \
               its own label"
            (run_child mode));
      (* The conversion is golden-neutral exactly to the extent that this holds. *)
      let _, plain_true, _ = run_child "shape_p" in
      let _, all_true, _ = run_child "shape_p_all" in
      Verdict.p "a satisfied quantified claim prints what `Verdict.p` prints"
        (String.equal plain_true all_true && String.equal plain_true "the claim: true\n");
      let _, all2_true, _ = run_child "shape_p_all2" in
      Verdict.p "a satisfied executed-parity claim prints what `Verdict.p` prints"
        (String.equal plain_true all2_true);
      let _, pf_all2_true, _ = run_child "shape_pf_all2" in
      Verdict.p "a satisfied computed-label parity claim prints what `Verdict.p` prints"
        (String.equal plain_true pf_all2_true);
      let _, pass_fail_true, _ = run_child "shape_pass_fail" in
      let _, pass_fail_all2_true, _ = run_child "shape_pass_fail_all2" in
      Verdict.p "a satisfied PASS/FAIL parity claim prints what `Verdict.pass_fail` prints"
        (String.equal pass_fail_true pass_fail_all2_true);
      let _, close_true, _ = run_child "shape_p_close" in
      let _, pf_close_true, _ = run_child "shape_pf_close" in
      let _, pass_fail_close_true, _ = run_child "shape_pass_fail_close" in
      Verdict.p
        "a satisfied float-parity claim prints what `Verdict.p` prints, in either label form"
        (String.equal plain_true close_true && String.equal plain_true pf_close_true);
      Verdict.p "a satisfied PASS/FAIL float-parity claim prints what `Verdict.pass_fail` prints"
        (String.equal pass_fail_true pass_fail_close_true);
      let _, pairwise_true, _ = run_child "shape_p_pairwise_distinct" in
      Verdict.p "a satisfied pairwise-distinct claim prints what `Verdict.p` prints"
        (String.equal plain_true pairwise_true);
      let _, plain_false, _ = run_child "shape_p_false" in
      let _, all_false, _ = run_child "shape_p_all_false" in
      Verdict.p "a non-empty collection that refutes the claim prints what `Verdict.p` prints"
        (String.equal plain_false all_false && String.equal plain_false "the claim: false\n");
      (* The elementwise refutation — the failure the sweep must keep catching — still prints the
         bare line: the `(…)` detail is reserved for what the claim could not express. *)
      let all2_status, all2_false, all2_stderr = run_child "shape_p_all2_false" in
      Verdict.p "a genuinely differing cell refutes the claim and prints what `Verdict.p` prints"
        (String.equal plain_false all2_false);
      (* gh-ocannl-1224: the count and position go to stderr, outside the golden, and the run still
         exits 1 on the claim. *)
      Verdict.p
        "a parity claim's value failure names its failing-cell count and first cell on stderr"
        (Poly.equal all2_status (Unix.WEXITED 1)
        && String.is_substring all2_stderr
             ~substring:
               "the claim: 1 of 3 cells fail the predicate; first at 1 (not part of the golden)\n");
      let close_status, close_false, close_stderr = run_child "shape_p_close_false" in
      Verdict.p "a float-parity value failure prints what `Verdict.p` prints on stdout"
        (Poly.equal close_status (Unix.WEXITED 1) && String.equal plain_false close_false);
      Verdict.p
        "a float-parity value failure names on stderr the differing count, the first and the worst \
         cell with both values and the tolerance there, the reference's magnitude and what ran"
        (String.is_substring close_stderr
           ~substring:
             "the claim (seed 3): 2 of 4 cells differ beyond tolerance; first at 1, worst at 3: \
              got 4 vs want 8 (|diff| 4, tolerance 0.25 there); max |want| 8 (not part of the \
              golden)\n");
      Verdict.p_none
        "the detail line is not a `FAIL: ` row, so a mutation run counts only the claim"
        (String.split_lines close_stderr) ~f:(fun line ->
          String.is_prefix line ~prefix:"FAIL: "
          && String.is_substring line ~substring:"differ beyond tolerance");
      let _, pass_fail_close_false, pass_fail_close_stderr =
        run_child "shape_pass_fail_close_false"
      in
      Verdict.p
        "a PASS/FAIL float-parity value failure keeps the bare FAIL row and the stderr detail"
        (String.equal pass_fail_close_false "the claim: FAIL\n"
        && String.is_substring pass_fail_close_stderr
             ~substring:"the claim: 2 of 4 cells differ beyond tolerance; first at 1, worst at 3:");
      let _, _, nan_stderr = run_child "close_nan_worst" in
      Verdict.p "a NaN cell ranks as the worst, ahead of any finite distance"
        (String.is_substring nan_stderr
           ~substring:"the claim: 2 of 3 cells differ beyond tolerance; first at 1, worst at 1:");
      let _, _, nan_after_inf_stderr = run_child "close_nan_after_infinity" in
      Verdict.p "a NaN cell ranks as the worst, ahead of an infinite distance before it"
        (String.is_substring nan_after_inf_stderr
           ~substring:"the claim: 2 of 2 cells differ beyond tolerance; first at 0, worst at 1:");
      let infinite_status, _, infinite_stderr = run_child "close_infinite_reference" in
      Verdict.p
        "an infinite reference admits neither a finite value nor the opposite infinity under an \
         infinite relative tolerance"
        (Poly.equal infinite_status (Unix.WEXITED 1)
        && String.is_substring infinite_stderr ~substring:"the claim: 2 of 2 cells differ");
      (* At the default floor there is no shortfall to name, so an unwitnessed existential prints
         the bare line too -- the `(…)` detail is reserved for what the claim could not express. *)
      let _, plain_none, _ = run_child "exists_none" in
      let _, exists_none, _ = run_child "exists_none_combinator" in
      Verdict.p "an unwitnessed existential at the default floor prints what `Verdict.p` prints"
        (String.equal plain_none exists_none && String.equal plain_none "the claim: false\n");
      (* gh-ocannl-2390: opt-in stderr population counts for passing quantified claims, selected by
         [OCANNL_TOOL_VERDICT_POPULATION], with stdout goldens and exit status unchanged. *)
      let holds_unset_status, holds_unset_out, holds_unset_err =
        run_child_with_population None "holds"
      in
      p_all
        "unset, empty, and whitespace-only population selectors print nothing on stderr and \
         preserve stdout" [ None; Some ""; Some " "; Some "\t "; Some "\n"; Some " \t\r\n " ]
        ~f:(fun sel ->
          let status, out, err = run_child_with_population sel "holds" in
          Poly.equal status (Unix.WEXITED 0)
          && String.equal out holds_unset_out && String.is_empty err);
      let single_status, single_out, single_err =
        run_child_with_population (Some "every seed is even") "holds"
      in
      Verdict.p
        "selecting one passing quantified claim by exact label prints only its population and \
         floor on stderr without changing stdout"
        (Poly.equal holds_unset_status (Unix.WEXITED 0)
        && String.is_empty holds_unset_err
        && Poly.equal single_status (Unix.WEXITED 0)
        && String.equal single_out holds_unset_out
        && String.equal single_err
             "every seed is even: population 3, floor 1 (not part of the golden)\n");
      let comma_label = "a zero tolerance admits exactly the equal cells, infinities included" in
      let comma_status, comma_out, comma_err =
        run_child_with_population (Some comma_label) "holds"
      in
      Verdict.p "a label containing a comma is matched verbatim rather than split"
        (Poly.equal comma_status (Unix.WEXITED 0)
        && String.equal comma_out holds_unset_out
        && String.equal comma_err
             (comma_label ^ ": population 3, floor 1 (not part of the golden)\n"));
      let multi_sel =
        "every one of the three seeds is even\r\nno seed is odd\r\nat least two seeds exceed two\n"
      in
      let multi_status, multi_out, multi_err = run_child_with_population (Some multi_sel) "holds" in
      let expected_multi_err =
        "every one of the three seeds is even: population 3, floor 3 (not part of the golden)\n\
         no seed is odd: population 3, floor 1 (not part of the golden)\n\
         at least two seeds exceed two: population 3, witnesses 2, witness floor 2 (not part of \
         the golden)\n"
      in
      Verdict.p
        "newline-separated exact labels (CRLF and trailing newline tolerated) select each matching \
         claim, reporting witnesses and witness floor for existentials"
        (Poly.equal multi_status (Unix.WEXITED 0)
        && String.equal multi_out holds_unset_out
        && String.equal multi_err expected_multi_err);
      let all_status, all_out, all_err = run_child_with_population (Some "*") "holds" in
      let expected_all_err =
        String.concat ~sep:"\n"
          [
            "every seed is even: population 3, floor 1 (not part of the golden)";
            "every seed exceeds its index: population 3, floor 1 (not part of the golden)";
            "every one of the three seeds is even: population 3, floor 3 (not part of the golden)";
            "no seed is odd: population 3, floor 1 (not part of the golden)";
            "some seed exceeds four: population 3, witnesses 1, witness floor 1 (not part of the \
             golden)";
            "at least two seeds exceed two: population 3, witnesses 2, witness floor 2 (not part \
             of the golden)";
            "every seed validates: population 3, floor 1 (not part of the golden)";
            "every sampled value is finite: population 2, floor 1 (not part of the golden)";
            "the readback matches the reference cell for cell: population 3, floor 1 (not part of \
             the golden)";
            "all three cells match the reference: population 3, floor 3 (not part of the golden)";
            "computed readback matches the reference cell for cell: population 3, floor 1 (not \
             part of the golden)";
            "the PASS/FAIL readback matches the reference: population 3, floor 1 (not part of the \
             golden)";
            "the readback is within an absolute tolerance of the reference: population 3, floor 1 \
             (not part of the golden)";
            "the readback is within a relative tolerance of the reference: population 2, floor 1 \
             (not part of the golden)";
            "a zero tolerance admits exactly the equal cells, infinities included: population 3, \
             floor 1 (not part of the golden)";
            "computed readback is within tolerance of the reference: population 3, floor 1 (not \
             part of the golden)";
            "the PASS/FAIL readback is within tolerance of the reference: population 3, floor 1 \
             (not part of the golden)";
            "the three source values are pairwise distinct: population 3, floor 2 (not part of the \
             golden)";
          ]
        ^ "\n"
      in
      Verdict.p
        "the `*` selector reports every passing quantified combinator on stderr with stdout \
         unchanged"
        (Poly.equal all_status (Unix.WEXITED 0)
        && String.equal all_out holds_unset_out
        && String.equal all_err expected_all_err);
      p_all "a substring or absent label selects nothing and does not change exit status or stdout"
        [ "every seed"; "no such claim"; "every seed is even " ] ~f:(fun sel ->
          let status, out, err = run_child_with_population (Some sel) "holds" in
          Poly.equal status (Unix.WEXITED 0)
          && String.equal out holds_unset_out && String.is_empty err);
      let what_ran_status, what_ran_out, what_ran_err =
        run_child_with_population (Some "the claim") "shape_p_close_what_ran"
      in
      Verdict.p
        "a passing `p_close ~what_ran` selected by its bare label includes `what_ran` in its \
         stderr count"
        (Poly.equal what_ran_status (Unix.WEXITED 0)
        && String.equal what_ran_out "the claim: true\n"
        && String.equal what_ran_err
             "the claim (seed 3): population 3, floor 2 (not part of the golden)\n");
      p_all "non-quantified claims and `Verdict.within` emit no population line under `*`"
        [ "shape_p"; "shape_within_only" ] ~f:(fun mode ->
          let status, _, err = run_child_with_population (Some "*") mode in
          Poly.equal status (Unix.WEXITED 0) && String.is_empty err);
      p_all
        "open gated quantified claims report population and floor under `*`, while closed or \
         bypassed ones emit none"
        [
          ("gated_all_open", Some "the gated claim: population 3, floor 1 (not part of the golden)");
          ("gated_alli_open", Some "the gated claim: population 3, floor 1 (not part of the golden)");
          ( "gated_exists_open",
            Some
              "the gated claim: population 3, witnesses 1, witness floor 1 (not part of the golden)"
          );
          ("gated_all2_open", Some "the gated claim: population 3, floor 1 (not part of the golden)");
          ("gated_all_closed", None);
          ("gated_alli_closed", None);
          ("gated_exists_closed", None);
          ("gated_all2_closed", None);
          ("gated_all_bypassed", None);
          ("gated_all2_bypassed", None);
        ]
        ~f:(fun (mode, expected_line) ->
          let status, _, err = run_child_with_population (Some "*") mode in
          let pop_lines =
            String.split_lines err
            |> List.filter ~f:(fun line -> String.is_substring line ~substring:": population ")
          in
          Poly.equal status (Unix.WEXITED 0)
          &&
          match expected_line with
          | None -> List.is_empty pop_lines
          | Some line -> List.equal String.equal pop_lines [ line ]);
      let leg_open_status, leg_open_out, leg_open_err =
        run_child_with_population (Some "*") "leg_open"
      in
      let leg_closed_status, leg_closed_out, leg_closed_err =
        run_child_with_population (Some "*") "leg_closed"
      in
      Verdict.p
        "an open leg reports population only for its passing quantified claims, and a closed leg \
         reports none, both preserving stdout"
        (Poly.equal leg_open_status (Unix.WEXITED 0)
        && Poly.equal leg_closed_status (Unix.WEXITED 0)
        && String.equal leg_open_out leg_rows
        && String.equal leg_closed_out leg_rows
        && List.equal String.equal
             (String.split_lines leg_open_err
             |> List.filter ~f:(fun line -> String.is_substring line ~substring:": population "))
             [ "every leg seed is even: population 3, floor 1 (not part of the golden)" ]
        && not (String.is_substring leg_closed_err ~substring:": population "));
      p_all "failing quantified claims emit no passing population line under `*`"
        [
          "shape_p_all_false";
          "shape_p_all2_false";
          "gated_all2_false";
          "shape_p_close_false";
          "all_empty";
          "all_short";
          "exists_none_combinator";
          "exists_short";
        ] ~f:(fun mode ->
          let status, _, err = run_child_with_population (Some "*") mode in
          Poly.equal status (Unix.WEXITED 1)
          && not (String.is_substring err ~substring:": population "));
      let redir_status, redir_out, redir_err =
        run_child_with_population (Some "*") "population_fd2_redirected"
      in
      Verdict.p
        "in-process fd-2 redirection (as ppx_expect performs) does not capture population lines, \
         which still reach real stderr"
        (Poly.equal redir_status (Unix.WEXITED 0)
        && String.equal redir_out
             "the claim: true\nin-process fd-2 capture sees no population line: true\n"
        && String.equal redir_err "the claim: population 3, floor 1 (not part of the golden)\n")
  | other -> failwith ("verdict_quantified: unknown mode " ^ other)
