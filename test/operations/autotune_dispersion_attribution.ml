(* gh-ocannl-1558: a dispersed timing window on a CPU backend is refused as host contention only
   when an independent host-load signal shows a co-tenant.

   The 2x-majority rule ([Autotune.window_result]) refused a window when at least half its samples
   exceeded twice its fastest. A 32-thread cc routine's own run-to-run spread meets that on a quiet
   host (step p90 1.7-4.9x p10 on minix, gh-ocannl-1482), and any refused window makes a search
   uncacheable -- so no search there stored an entry. Now the rule only says the window is
   [dispersed]; on a CPU backend the timing call reads [Utils.Host_load] around the window, admits a
   dispersed window when the foreign CPU load over it is below a core ([Quiet]), and keeps refusing
   it under a co-tenant or with no signal. GPU backends keep the dispersion-only rule.

   Every leg drives the load evidence through [Autotune.host_load_reading] and the clock through an
   injected [batch] or [Autotune.on_batch_wall], never the machine: a scripted high-variance clock
   under a scripted quiet host is admitted and the executed search caches; the same clock under a
   scripted co-tenant is refused and the search does not. The real-counter legs claim that the
   counters resolve and keep up with a window, and, on a host quiet enough, that a search caches. *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
module Host_load = Utils.Host_load
module SC = Ir.Schedule_cache
module Cache_plant = Test_utils.Cache_plant
open Verdict.Claims

let sample ms : Autotune.timing_sample = { per_launch_ms = ms; contention_ms = ms }

(* --- The window and its attribution, pure. --- *)

let () =
  Stdio.printf "== the attribution, pure ==\n";
  (* One clean 16 ms sample and fifteen at 64 ms: the window's median is four times its floor. *)
  let noisy = Autotune.window_result (sample 16. :: List.init 15 ~f:(fun _ -> sample 64.)) in
  p "a mostly slow window is dispersed, and the dispersion-only rule refuses it"
    (noisy.dispersed && noisy.contended
    && Poly.equal (Autotune.timing_admission noisy) Autotune.Refused_contended);
  p "its spread is its median over its floor" (Float.equal noisy.spread 4.);
  let quiet = Autotune.attribute_dispersion (Host_load.Quiet 0.125) noisy in
  p "a quiet host admits it at its minimum"
    (Option.equal Float.equal (Autotune.admitted_timing_ms quiet) (Some 16.));
  p "the admitted window keeps its dispersion and spread"
    (quiet.dispersed && Float.equal quiet.spread noisy.spread);
  p "a co-tenant keeps the refusal"
    (Poly.equal
       (Autotune.timing_admission (Autotune.attribute_dispersion (Host_load.Cotenant 3.) noisy))
       Autotune.Refused_contended);
  p "no signal keeps the refusal"
    (Poly.equal
       (Autotune.timing_admission (Autotune.attribute_dispersion Host_load.Unavailable noisy))
       Autotune.Refused_contended);
  let tight = Autotune.window_result (List.init 16 ~f:(fun _ -> sample 20.)) in
  p "a uniformly delayed window under a co-tenant is admitted as before"
    ((not tight.dispersed)
    && Option.is_some
         (Autotune.admitted_timing_ms (Autotune.attribute_dispersion (Host_load.Cotenant 3.) tight))
    );
  let unreadable = Autotune.window_result (List.init 16 ~f:(fun _ -> sample 0.)) in
  p "a quiet host does not make an unresolved clock usable"
    (Poly.equal
       (Autotune.timing_admission (Autotune.attribute_dispersion (Host_load.Quiet 0.) unreadable))
       Autotune.Refused_unreadable);
  (* The policy follows the tuner's own CPU predicate rather than a restated backend list. *)
  p_all "the attribution policy is the CPU backends' and only theirs"
    [ "cc"; "multidev_cc"; "cuda"; "hip"; "metal" ] ~f:(fun b ->
      Bool.equal
        (Poly.equal
           (Autotune.dispersion_policy_for_backend (Context.backend_facts_of_name b))
           Autotune.Attribute_dispersion)
        (Ir.Backend_intf.renders_on_host_pool (Context.backend_facts_of_name b)))

(* --- The host-load classification, pure. --- *)

let reading ~wall_s ~busy_s ~own_s : Host_load.reading = { wall_s; busy_s; own_s }
let start = reading ~wall_s:10. ~busy_s:1000. ~own_s:500.

(* A span of [span] seconds in which this process used [own] CPU-seconds and the machine [own +
   foreign * span]. *)
let after ~span ~own ~foreign =
  reading ~wall_s:(10. +. span) ~busy_s:(1000. +. own +. (foreign *. span)) ~own_s:(500. +. own)

let is_quiet = function Host_load.Quiet _ -> true | _ -> false
let is_cotenant = function Host_load.Cotenant _ -> true | _ -> false

let () =
  Stdio.printf "== the host-load classification ==\n";
  let classify after = Host_load.classify ~before:start ~after () in
  (* A 32-thread routine using nearly all of the machine's busy time is this process, not a
     co-tenant. *)
  p "a many-thread routine consuming the machine's busy time is quiet"
    (is_quiet (classify (after ~span:1. ~own:31.5 ~foreign:0.125)));
  p "residual load of several cores is a co-tenant"
    (is_cotenant (classify (after ~span:1. ~own:16. ~foreign:3.)));
  (* The bar, from the module's own constants: [cotenant_cores] plus the counter allowance over the
     span. *)
  let bar span = Host_load.cotenant_cores +. (Host_load.counter_allowance_s /. span) in
  p_all "just under the bar is quiet and just over it a co-tenant" [ 0.25; 1.; 4. ] ~f:(fun span ->
      is_quiet (classify (after ~span ~own:8. ~foreign:(bar span -. 0.01)))
      && is_cotenant (classify (after ~span ~own:8. ~foreign:(bar span +. 0.01))));
  p "the allowance asks a short span for more evidence than a long one"
    (let foreign = (bar 0.25 +. bar 4.) /. 2. in
     is_quiet (classify (after ~span:0.25 ~own:2. ~foreign))
     && is_cotenant (classify (after ~span:4. ~own:2. ~foreign)));
  (* A tick-sampled busy count may trail the own time by its resolution, and that deficit is no
     evidence of foreign load. A deficit of the window's whole own time would be a counter that did
     not advance over the window; the real-counter leg below holds that it does (gh-ocannl-2676). *)
  p "own time ahead of the busy count by the counter's resolution is quiet"
    (is_quiet (classify (after ~span:1. ~own:8. ~foreign:(-.Host_load.counter_allowance_s))));
  p_all "a counter that went backwards, a non-finite reading or an empty span is no signal"
    [
      reading ~wall_s:11. ~busy_s:999. ~own_s:501.;
      reading ~wall_s:11. ~busy_s:1001. ~own_s:499.;
      reading ~wall_s:11. ~busy_s:Float.nan ~own_s:501.;
      reading ~wall_s:10. ~busy_s:1001. ~own_s:501.;
    ]
    ~f:(fun after -> Host_load.equal_verdict (classify after) Host_load.Unavailable);
  (* A short window padded to [min_span_s]: two cores for the window's 50 ms and nothing after. Over
     the padded span that averages under a core; charged to the window, as the timing call charges
     it, it is the co-tenant it was (local Codex review). *)
  let padded =
    after ~span:Host_load.min_span_s ~own:0.4 ~foreign:(2. *. 0.05 /. Host_load.min_span_s)
  in
  p "padding a short window does not dilute a co-tenant that ran only during it"
    (is_quiet (classify padded)
    && is_cotenant (Host_load.classify ~window_s:0.05 ~before:start ~after:padded ()));
  p_all "a window longer than its span, or not positive, is no signal"
    [ 0.; -1.; 2. *. Host_load.min_span_s ]
    ~f:(fun window_s ->
      Host_load.equal_verdict
        (Host_load.classify ~window_s ~before:start ~after:padded ())
        Host_load.Unavailable);
  (* Pure classification detail and diagnostic line formatting (gh-ocannl-1640). Allowance and bar
     are derived from [Host_load.counter_allowance_s] so the assertions hold on both 100 Hz POSIX
     (0.02 s) and 64 Hz Windows (0.03125 s). *)
  let fmt_bar_allowance window_s =
    let allowance = Host_load.counter_allowance_s /. window_s in
    Printf.sprintf "bar=%.4f allowance=%.4f" (Host_load.cotenant_cores +. allowance) allowance
  in
  let detail_quiet =
    Host_load.classify_detail ~before:start ~after:(after ~span:0.5 ~own:4. ~foreign:0.25) ()
  in
  p "classify_detail reports quiet verdict, allowance and bar"
    (Host_load.equal_verdict detail_quiet.verdict
       (Host_load.classify ~before:start ~after:(after ~span:0.5 ~own:4. ~foreign:0.25) ())
    && String.equal
         (Host_load.format_detail detail_quiet)
         (Printf.sprintf
            "verdict=quiet foreign=0.2500 %s span_s=0.5000 window_s=0.5000 busy_s=4.1250 \
             own_s=4.0000"
            (fmt_bar_allowance 0.5)));
  let detail_padded = Host_load.classify_detail ~window_s:0.05 ~before:start ~after:padded () in
  p "classify_detail reports padded window_s, span_s and inflated tick allowance"
    (Host_load.equal_verdict detail_padded.verdict
       (Host_load.classify ~window_s:0.05 ~before:start ~after:padded ())
    && String.equal
         (Host_load.format_detail detail_padded)
         (Printf.sprintf
            "verdict=cotenant foreign=2.0000 %s span_s=0.2500 window_s=0.0500 busy_s=0.5000 \
             own_s=0.4000"
            (fmt_bar_allowance 0.05)));
  let detail_backwards =
    Host_load.classify_detail ~before:start ~after:(reading ~wall_s:11. ~busy_s:999. ~own_s:501.) ()
  in
  p "classify_detail formats unavailable readings with none for missing fields"
    (String.equal
       (Host_load.format_detail Host_load.unavailable_detail)
       "verdict=unavailable foreign=none bar=none allowance=none span_s=none window_s=none \
        busy_s=none own_s=none"
    && String.equal (Host_load.verdict_name detail_backwards.verdict) "unavailable"
    && Option.is_none detail_backwards.foreign_cores
    && Option.is_some detail_backwards.allowance_cores);
  (* The real counters (gh-ocannl-1640): on platforms with a scope-matched busy counter (Linux,
     macOS, single-group Windows), spin on one CPU until an independent CPU clock
     ([Stdlib.Sys.time]) and wall time both reach 0.35 s and both counters advance (bounded by a 2.5
     s wall cap for a starved spin). Verify that [own_s] credits at least half of the independent
     CPU delta, [busy_s] advances, and the span resolves to Quiet or Cotenant. If a throttled runner
     starves the spin ([cpu_delta < 0.25]), the independent clock records a run-time bypass instead
     of rejecting a valid counter; a broken zero-[own_s] stub still fails loudly because
     [Stdlib.Sys.time] is not starved. *)
  let spin_real_counters ~cpu0 (before : Host_load.reading) =
    let sink = ref 0 in
    let rec loop () =
      for i = 1 to 2_000_000 do
        sink := !sink lxor (i * 2654435761)
      done;
      let cpu_delta = Stdlib.Sys.time () -. cpu0 in
      match Host_load.read () with
      | Some cur
        when (Float.(cpu_delta >= 0.35)
             && Float.(cur.wall_s -. before.wall_s >= 0.35)
             && Float.(cur.busy_s > before.busy_s && cur.own_s > before.own_s))
             || Float.(cur.wall_s -. before.wall_s >= 2.5) ->
          ignore (Sys.opaque_identity !sink)
      | Some _ -> loop ()
      | None -> ignore (Sys.opaque_identity !sink)
    in
    loop ()
  in
  let cpu0 = Stdlib.Sys.time () in
  let r0 = Host_load.read () in
  Option.iter r0 ~f:(spin_real_counters ~cpu0);
  let r1 = Host_load.read () in
  let cpu_delta = Stdlib.Sys.time () -. cpu0 in
  (match (r0, r1) with
  | Some before, Some after ->
      let detail = Host_load.classify_detail ~before ~after () in
      Stdio.eprintf
        "real host-load own-spin (not part of the golden): counter_allowance_s=%.5f sys_cpu_s=%.4f \
         %s\n\
         %!"
        Host_load.counter_allowance_s cpu_delta (Host_load.format_detail detail)
  | _ -> ());
  gated ~aggregation:`Environment ~when_:Host_load.supported ~on:"a platform without a busy counter"
    ~unless:[ ("cpu_starved", Float.(cpu_delta < 0.25)) ]
    "the real counters credit own-process CPU spin and resolve to a verdict"
    (match (r0, r1) with
    | Some before, Some after ->
        let span = after.wall_s -. before.wall_s in
        let own_delta = after.own_s -. before.own_s in
        Float.(span >= Host_load.min_span_s)
        && Float.(after.busy_s > before.busy_s)
        && Float.(own_delta >= 0.5 *. cpu_delta)
        && not
             (Host_load.equal_verdict (Host_load.classify ~before ~after ()) Host_load.Unavailable)
    | _ -> false);
  (* The busy counter is fresher than a window (gh-ocannl-2676): four consecutive windows of
     [min_span_s], each spun by this process, and in each the machine was busy for at least half of
     what the process used. The spin reads the counter throughout, as the tuner's own polling and
     any other process's may: on macOS that is what turns [host_statistics] into a copy refreshed
     once a second, under which two of any four such windows read no busy time at all. The process's
     use is an independent clock's ([Stdlib.Sys.time]), so an undercounting [own_s] cannot excuse a
     stale [busy_s]. A window whose spin the host starved is no evidence and is left out; with fewer
     than two others the claim is bypassed. *)
  let fresh_windows =
    if not Host_load.supported then []
    else
      List.init 4 ~f:(fun _ ->
          let sink = ref 0 in
          let rec spin (before : Host_load.reading) =
            for i = 1 to 200_000 do
              sink := !sink lxor (i * 2654435761)
            done;
            match Host_load.read () with
            | Some cur when Float.(cur.wall_s -. before.wall_s < Host_load.min_span_s) ->
                spin before
            | after ->
                ignore (Sys.opaque_identity !sink);
                after
          in
          let cpu0 = Stdlib.Sys.time () in
          let before = Host_load.read () in
          let after = Option.bind before ~f:spin in
          ( Option.map2 before after ~f:(fun before after -> after.busy_s -. before.busy_s),
            Stdlib.Sys.time () -. cpu0 ))
  in
  List.iter fresh_windows ~f:(fun (busy, cpu) ->
      Stdio.eprintf
        "real host-load own-spin window (not part of the golden): busy_s=%s sys_cpu_s=%.4f\n%!"
        (Option.value_map busy ~default:"none" ~f:(Printf.sprintf "%.4f"))
        cpu);
  (* A failed read stays in: it says nothing about starvation. *)
  let usable_windows =
    List.filter fresh_windows ~f:(fun (busy, cpu) ->
        Option.is_none busy || Float.(cpu >= 0.5 *. Host_load.min_span_s))
  in
  gated_all ~aggregation:`Environment ~when_:Host_load.supported
    ~on:"a platform without a busy counter"
    ~unless:[ ("cpu_starved", List.length usable_windows < 2) ]
    "the real busy counter advances within every window of own-process spin" usable_windows
    ~f:(fun (busy, cpu) -> Option.exists busy ~f:(fun busy -> Float.(busy >= 0.5 *. cpu)))

(* --- One timing call on a scripted clock and a scripted host. --- *)

(* Readings one second apart, each span carrying [foreign] cores beside 8 cores of this process: a
   span long enough that no reading waits. Each reading is logged, so a claim can place them around
   the batches. *)
let scripted_host ~foreign events =
  let k = ref 0 in
  fun () ->
    let t = Float.of_int !k in
    Int.incr k;
    events := `Load :: !events;
    Some (reading ~wall_s:t ~busy_s:((8. +. foreign) *. t) ~own_s:(8. *. t))

(* Every fourth batch at [floor_ms] per launch, the rest at three times it: a majority beyond twice
   the floor. *)
let scripted_clock ~floor_ms events =
  let ordinal = ref 0 in
  fun depth ->
    let per_launch = if !ordinal % 4 = 0 then floor_ms else 3. *. floor_ms in
    Int.incr ordinal;
    events := `Batch :: !events;
    per_launch *. Float.of_int depth

type call = {
  result : Autotune.timing_result;
  c : Autotune.timing_call;
  events : [ `Load | `Batch ] list;
}

let call ?host ~dispersion ~foreign ~timing ~floor_ms () =
  let events = ref [] and record = ref None in
  let host = match host with Some h -> h events | None -> scripted_host ~foreign events in
  let result =
    Autotune.Seam.with_value Autotune.host_load_reading host (fun () ->
        Autotune.calibrate_and_time_with_retry_observer ~hopeless_against:None ~prior_depth:None
          ~on_retry:(fun () -> ())
          ~on_call:(fun c -> record := Some c)
          ~phase:None ~retry_contended:false ~dispersion ~timing ~repeats:3
          ~queue_depth_cap:(Autotune.queue_depth_cap_for_backend Ir.Backend_intf.cc_facts)
          ~batch:(scripted_clock ~floor_ms events))
  in
  { result; c = Option.value_exn ~here:[%here] !record; events = List.rev !events }

let () =
  Stdio.printf "== one timing call ==\n";
  (* Isolated; queued at a fast floor (a batch deeper than one); queued at a floor above the batch
     target, which settles at depth 1 and resumes the calibration's singles as its window. *)
  let shapes =
    [
      ("isolated", Autotune.Isolated, 1.);
      ("queued", Autotune.Queued, 0.25);
      ("queued depth-1 reuse", Autotune.Queued, 20.);
    ]
  in
  List.iter shapes ~f:(fun (name, timing, floor_ms) ->
      let quiet =
        call ~dispersion:Autotune.Attribute_dispersion ~foreign:0.125 ~timing ~floor_ms ()
      in
      let cotenant =
        call ~dispersion:Autotune.Attribute_dispersion ~foreign:4. ~timing ~floor_ms ()
      in
      let refuse = call ~dispersion:Autotune.Refuse_dispersed ~foreign:0.125 ~timing ~floor_ms () in
      Stdio.eprintf "%s (not part of the golden): depth %d, %d samples (%d reused), spread %.3f\n%!"
        name quiet.c.decision.depth quiet.c.window.samples quiet.c.window.reused quiet.result.spread;
      p
        (name ^ ": the scripted window is dispersed with spread 3")
        (quiet.result.dispersed
        && Float.equal quiet.result.spread 3.
        && Float.equal quiet.c.window.spread 3.);
      p
        (name ^ ": a quiet host admits it at the floor")
        (Option.equal Float.equal (Autotune.admitted_timing_ms quiet.result) (Some floor_ms)
        && Poly.equal quiet.c.window_verdict.admission Autotune.Admitted
        && Option.exists quiet.c.window_verdict.host_load ~f:is_quiet);
      p
        (name ^ ": a co-tenant refuses it as contention")
        (Poly.equal (Autotune.timing_admission cotenant.result) Autotune.Refused_contended
        && Poly.equal cotenant.c.window_verdict.admission Autotune.Refused_contended
        && Option.exists cotenant.c.window_verdict.host_load ~f:is_cotenant);
      p
        (name ^ ": the dispersion-only policy refuses it and reads no load")
        (Poly.equal (Autotune.timing_admission refuse.result) Autotune.Refused_contended
        && Option.is_none refuse.c.window_verdict.host_load
        && not (List.mem refuse.events `Load ~equal:Poly.equal));
      (* The span covers exactly the window's samples: after the reading that opens it come the
         window's batches and nothing else -- reused calibration singles counted, unused calibration
         batches not (GitHub Codex review, round 1) -- and the closing reading is the call's last
         event. *)
      p
        (name ^ ": the load span covers exactly the window's batches")
        (let rev = List.rev quiet.events in
         match rev with
         | `Load :: rest -> (
             match List.findi rest ~f:(fun _ e -> Poly.equal e `Load) with
             (* Everything between the two last readings is a batch: events are only those. *)
             | Some (i, _) -> i = quiet.c.window.samples
             | None -> false)
         | _ -> false));
  p "the depth-1 shape reuses the calibration singles"
    (let reuse =
       call ~dispersion:Autotune.Attribute_dispersion ~foreign:0.125 ~timing:Autotune.Queued
         ~floor_ms:20. ()
     in
     reuse.c.decision.depth = 1 && reuse.c.window.reused > 0);
  p "the fast queued shape batches deeper than one"
    ((call ~dispersion:Autotune.Attribute_dispersion ~foreign:0.125 ~timing:Autotune.Queued
        ~floor_ms:0.25 ())
       .c
       .decision
       .depth > 1)

(* A window too short for the counters, padded: the co-tenant's 0.1 CPU-s all fall in the window's
   0.05 s, and nothing after it. The first reading is the call's opening one, which an isolated
   window retakes before its first batch; the last is the one the call takes after its wait. *)
let short_window_host events =
  let readings =
    ref
      [
        reading ~wall_s:(-1.) ~busy_s:0. ~own_s:0.;
        reading ~wall_s:0. ~busy_s:0. ~own_s:0.;
        reading ~wall_s:0.05 ~busy_s:0.5 ~own_s:0.4;
        reading ~wall_s:Host_load.min_span_s ~busy_s:0.5 ~own_s:0.4;
      ]
  in
  fun () ->
    events := `Load :: !events;
    match !readings with
    | r :: rest ->
        readings := rest;
        Some r
    | [] -> None

let () =
  let short =
    call ~host:short_window_host ~dispersion:Autotune.Attribute_dispersion ~foreign:0.
      ~timing:Autotune.Isolated ~floor_ms:1. ()
  in
  p
    "a short dispersed window reads once more after its wait and charges the span's foreign load \
     to it"
    ((match List.rev short.events with `Load :: `Load :: `Batch :: _ -> true | _ -> false)
    && Option.exists short.c.window_verdict.host_load ~f:is_cotenant
    && Poly.equal (Autotune.timing_admission short.result) Autotune.Refused_contended)

(* --- Per-window verdict stream (config autotune_log_host_load, gh-ocannl-1640). --- *)

let host_load_lines lines = List.filter lines ~f:(String.is_prefix ~prefix:"autotune-host-load: ")

let call_host_load_lines ?host ?clock ~enabled ~dispersion ~foreign () =
  let events = ref [] and calls = ref [] in
  let host = match host with Some h -> h events | None -> scripted_host ~foreign events in
  let batch = match clock with Some c -> c | None -> scripted_clock ~floor_ms:1. events in
  let (), lines =
    Stderr_capture.lines (fun () ->
        Utils.with_stated_config
          [ ("autotune_log_host_load", Bool.to_string enabled) ]
          (fun () ->
            ignore
              (Autotune.Seam.with_value Autotune.host_load_reading host (fun () ->
                   Autotune.calibrate_and_time_with_retry_observer ~hopeless_against:None
                     ~prior_depth:None
                     ~on_retry:(fun () -> ())
                     ~on_call:(fun c -> calls := c :: !calls)
                     ~phase:None ~retry_contended:false ~dispersion ~timing:Autotune.Isolated
                     ~repeats:3
                     ~queue_depth_cap:
                       (Autotune.queue_depth_cap_for_backend Ir.Backend_intf.cc_facts)
                     ~batch))))
  in
  (!calls, host_load_lines lines)

let () =
  Stdio.printf "== per-window verdict stream ==\n";
  let fmt_bar_allowance window_s =
    let allowance = Host_load.counter_allowance_s /. window_s in
    Printf.sprintf "bar=%.4f allowance=%.4f" (Host_load.cotenant_cores +. allowance) allowance
  in
  let off_calls, off_lines =
    call_host_load_lines ~enabled:false ~dispersion:Autotune.Attribute_dispersion ~foreign:0.125 ()
  in
  p_empty "autotune_log_host_load=false emits no verdict lines" ~over:off_calls off_lines;
  p "autotune_log_host_load=true emits the quiet dispersed window line"
    (List.equal String.equal
       (snd
          (call_host_load_lines ~enabled:true ~dispersion:Autotune.Attribute_dispersion
             ~foreign:0.125 ()))
       [
         Printf.sprintf
           "autotune-host-load: verdict=quiet foreign=0.1250 %s span_s=1.0000 window_s=1.0000 \
            busy_s=8.1250 own_s=8.0000 padded=false dispersed=true spread=3.00 depth=1 samples=16 \
            admission=admitted"
           (fmt_bar_allowance 1.0);
       ]);
  p "autotune_log_host_load=true emits the co-tenant dispersed window line"
    (List.equal String.equal
       (snd
          (call_host_load_lines ~enabled:true ~dispersion:Autotune.Attribute_dispersion ~foreign:4.
             ()))
       [
         Printf.sprintf
           "autotune-host-load: verdict=cotenant foreign=4.0000 %s span_s=1.0000 window_s=1.0000 \
            busy_s=12.0000 own_s=8.0000 padded=false dispersed=true spread=3.00 depth=1 samples=16 \
            admission=refused_contended"
           (fmt_bar_allowance 1.0);
       ]);
  p "autotune_log_host_load=true also logs tight (non-dispersed) windows"
    (List.equal String.equal
       (snd
          (call_host_load_lines
             ~clock:(fun _ -> 1.)
             ~enabled:true ~dispersion:Autotune.Attribute_dispersion ~foreign:0.125 ()))
       [
         Printf.sprintf
           "autotune-host-load: verdict=quiet foreign=0.1250 %s span_s=1.0000 window_s=1.0000 \
            busy_s=8.1250 own_s=8.0000 padded=false dispersed=false spread=1.00 depth=1 samples=25 \
            admission=admitted"
           (fmt_bar_allowance 1.0);
       ]);
  p "autotune_log_host_load=true marks a padded short window and its inflated allowance"
    (List.equal String.equal
       (snd
          (call_host_load_lines ~host:short_window_host ~enabled:true
             ~dispersion:Autotune.Attribute_dispersion ~foreign:0. ()))
       [
         Printf.sprintf
           "autotune-host-load: verdict=cotenant foreign=2.0000 %s span_s=0.2500 window_s=0.0500 \
            busy_s=0.5000 own_s=0.4000 padded=true dispersed=true spread=3.00 depth=1 samples=16 \
            admission=refused_contended"
           (fmt_bar_allowance 0.05);
       ]);
  p "autotune_log_host_load=true logs unavailable when no reading exists"
    (List.equal String.equal
       (snd
          (call_host_load_lines
             ~host:(fun _ () -> None)
             ~enabled:true ~dispersion:Autotune.Attribute_dispersion ~foreign:0. ()))
       [
         "autotune-host-load: verdict=unavailable foreign=none bar=none allowance=none span_s=none \
          window_s=none busy_s=none own_s=none padded=false dispersed=true spread=3.00 depth=1 \
          samples=16 admission=refused_contended";
       ]);
  let gpu_calls, gpu_lines =
    call_host_load_lines ~enabled:true ~dispersion:Autotune.Refuse_dispersed ~foreign:0.125 ()
  in
  p_empty "autotune_log_host_load=true emits nothing under the GPU dispersion-only policy"
    ~over:gpu_calls gpu_lines

(* --- An executed cc search on the scripted clock. --- *)

let rows = 8
let cols = 16

let av =
  Array.init (rows * cols)
    ~f:(Ll_test.cycle_flat ~dims:[| rows; cols |] ~modulus:11 ~offset:(-2.5) ~stride:0.5)

let fresh_dir name =
  if Stdlib.Sys.file_exists name && Stdlib.Sys.is_directory name then
    Array.iter (Stdlib.Sys.readdir name) ~f:(fun f ->
        Stdlib.Sys.remove (Stdlib.Filename.concat name f))

(* The executed clock: every fourth batch reads 1 ms and the rest 4 ms, whatever the routine took,
   so every window of the search is dispersed with spread 4. *)
let executed_clock ~depth ~ordinal _wall =
  (if ordinal % 4 = 0 then 1. else 4.) *. Float.of_int depth

(* Its tight counterpart: no window is dispersed. *)
let tight_clock ~depth ~ordinal:_ _wall = Float.of_int depth

(* One directory for every leg, cleared before each leg that must start cold. *)
let cache_dir = "autotune_cache_dispersion_attribution"

module Observing = Autotune.Make (Scripted_search.Driver)

let search ?(clock = executed_clock) ~tag ~host comp =
  let report = ref None in
  let events = ref [] in
  let ctx = Context.cpu () in
  let ((ctx, observed), ios), lines =
    Stderr_capture.lines (fun () ->
        SC.recording_cache_io (fun () ->
            Scripted_search.with_observed_identity (fun () ->
                Autotune.Seam.with_value Autotune.host_load_reading (host events) (fun () ->
                    Autotune.Seam.with_value Autotune.on_batch_wall clock (fun () ->
                        fst
                          (Observing.tune ~search:true ~rounds:0 ~repeats:1
                             ~timing:Autotune.Isolated ~cache_dir ~log:true
                             ~report:(fun r -> report := Some r)
                             ctx comp Ir.Indexing.Empty))))))
  in
  let identity = Option.value_exn ~here:[%here] observed in
  Context.release ctx;
  let r = Option.value_exn ~here:[%here] !report in
  let admitted_lines =
    List.count lines ~f:(fun l -> String.is_substring l ~substring:"admitted a dispersed window")
  in
  Stdio.eprintf
    "%s (not part of the golden): %s, timed %d, refused %d (contention %d), dispersed %d, best \
     spread %s, %d cache operations, %d admitted-dispersed log lines\n\
     %!"
    tag (Autotune.outcome_name r.outcome) r.candidates_timed r.timings_contended
    (Autotune.contention_refusals r) r.timings_dispersed
    (Option.value_map r.best_spread ~default:"none" ~f:Float.to_string)
    (List.length ios) admitted_lines;
  (r, ios, identity, admitted_lines)

let schedule_stores ios =
  List.filter ios ~f:(fun (io : SC.cache_io) ->
      (match io.op with SC.Store -> true | SC.Lookup -> false)
      && String.equal (Cache_plant.store_kind io) "schedule")

let () =
  Stdio.printf "== an executed cc search ==\n";
  let a = TDSL.ndarray av ~label:[ "da_a" ] ~output_dims:[ rows; cols ] () in
  let%op s = a ++ "ij => i" in
  let comp = Train.forward s in
  (* A quiet host: every window is admitted as the routine's own variance, and the search caches. *)
  fresh_dir cache_dir;
  let r1, ios1, identity, admitted_lines =
    search ~tag:"quiet, cold" ~host:(scripted_host ~foreign:0.125) comp
  in
  p "quiet: the search timed candidates and refused no window"
    (Poly.equal r1.outcome Autotune.Searched && r1.candidates_timed > 0 && r1.timings_contended = 0);
  p "quiet: every admitted window was dispersed" (r1.timings_dispersed = r1.candidates_timed);
  (* At least: under [~log:true] the search also times the untuned-default control, whose window is
     attributed and logged like any other but is not one of the report's timings. *)
  p "quiet: each one has a log line naming it" (admitted_lines >= r1.timings_dispersed);
  p "quiet: the winner's spread is recorded" (Option.equal Float.equal r1.best_spread (Some 4.));
  Cache_plant.unless_unkeyed_or_refused ~identity ios1
    "quiet: the search committed a schedule entry"
    (List.exists (schedule_stores ios1) ~f:(Fn.non Cache_plant.refused));
  let r2, ios2, id2, _ = search ~tag:"quiet, warm" ~host:(scripted_host ~foreign:0.125) comp in
  Cache_plant.unless_unkeyed_or_refused ~identity:(identity && id2) (ios1 @ ios2)
    "quiet: the second call replays it, with the stored spread"
    (Poly.equal r2.outcome Autotune.Cache_replay
    && Option.equal Float.equal r2.best_spread (Some 4.));
  (* A second cold quiet search into the same, emptied directory: with the first, the two schedule
     stores the store-refusal claim below judges, on any host -- the real-counter search stores only
     where every window is quiet, which a loaded suite box never sees. *)
  fresh_dir cache_dir;
  let _, ios1b, id1b, _ =
    search ~tag:"quiet, cold again" ~host:(scripted_host ~foreign:0.125) comp
  in
  (* A co-tenant: the same windows are refused, and nothing is stored. *)
  fresh_dir cache_dir;
  let r3, ios3, id3, _ = search ~tag:"co-tenant" ~host:(scripted_host ~foreign:4.) comp in
  p "co-tenant: the windows are refused as contention"
    (r3.timings_contended > 0
    && Autotune.contention_refusals r3 = r3.timings_contended
    && r3.candidates_timed = 0 && r3.timings_dispersed = 0);
  (* Over the search's cache operations, its lookup at least: none of them stored a schedule. A
     context without a timing identity uses no cache, so it has no operation to judge. *)
  let stores_no_schedule ~identity label ios =
    gated_all ~aggregation:`Environment ~when_:identity ~on:Cache_plant.unkeyed_on label ios
      ~f:(fun io -> List.is_empty (schedule_stores [ io ]))
  in
  stores_no_schedule ~identity:id3
    "co-tenant: none of the search's cache operations stores a schedule" ios3;
  (* No signal, whatever the platform's reason: the absence of evidence is not evidence of quiet, so
     the same dispersed windows are refused and the search ships its fallback without storing it --
     while tight windows never needed the signal, and their search caches (gh-ocannl-2676). *)
  let no_signal _events () = None in
  fresh_dir cache_dir;
  let r4, ios4, id4, _ = search ~tag:"no signal, dispersed" ~host:no_signal comp in
  p "no signal: a search of dispersed windows refuses each as contention and times nothing"
    (Poly.equal r4.outcome Autotune.Searched_untimed
    && r4.timings_contended > 0
    && Autotune.contention_refusals r4 = r4.timings_contended
    && r4.candidates_timed = 0);
  stores_no_schedule ~identity:id4
    "no signal: none of that search's cache operations stores a schedule" ios4;
  (* The signal goes away mid-search: the first windows are admitted, so the search has a timed
     winner to ship, and the refused ones alone keep it out of the cache. *)
  let signal_lost ~after events =
    let host = scripted_host ~foreign:0.125 events and readings = ref 0 in
    fun () ->
      Int.incr readings;
      if !readings > after then None else host ()
  in
  fresh_dir cache_dir;
  let r6, ios6, id6, _ = search ~tag:"signal lost mid-search" ~host:(signal_lost ~after:7) comp in
  p "signal lost mid-search: some windows are admitted, the rest refused, and a winner ships"
    (Poly.equal r6.outcome Autotune.Searched && r6.candidates_timed > 0 && r6.timings_contended > 0);
  stores_no_schedule ~identity:id6
    "signal lost mid-search: none of its cache operations stores a schedule" ios6;
  fresh_dir cache_dir;
  let r5, ios5, id5, _ = search ~clock:tight_clock ~tag:"no signal, tight" ~host:no_signal comp in
  p "no signal: a search of tight windows admits every one"
    (Poly.equal r5.outcome Autotune.Searched && r5.candidates_timed > 0 && r5.timings_contended = 0);
  Cache_plant.unless_unkeyed_or_refused ~identity:id5 ios5
    "no signal: the search of tight windows commits a schedule entry"
    (List.exists (schedule_stores ios5) ~f:(Fn.non Cache_plant.refused));
  (* Real host-load counters on a dispersed executed cc search with the verdict stream on
     (gh-ocannl-1640): every window resolves on supported platforms (Linux, macOS, single-group
     Windows), and on a quiet host the search caches and replays without mocking Host_load.read.
     Each batch burns 16 ms of own-process CPU so a 16-sample window spans > Host_load.min_span_s
     (250 ms) directly AND exercises subtracting our process's own CPU time from machine busy time
     on every window. *)
  let spin_s seconds =
    match Host_load.read () with
    | None -> Unix.sleepf seconds
    | Some start ->
        let sink = ref 0 in
        let rec loop () =
          for i = 1 to 2_000_000 do
            sink := !sink lxor (i * 2654435761)
          done;
          match Host_load.read () with
          | Some cur when Float.(cur.wall_s -. start.wall_s >= seconds) ->
              ignore (Sys.opaque_identity !sink)
          | Some _ -> loop ()
          | None -> ignore (Sys.opaque_identity !sink)
        in
        loop ()
  in
  let real_executed_clock ~depth ~ordinal wall =
    spin_s 0.016;
    executed_clock ~depth ~ordinal wall
  in
  let real_search ~tag =
    let report = ref None in
    let ctx = Context.cpu () in
    let ((ctx, observed), ios), lines =
      Stderr_capture.lines (fun () ->
          Utils.with_stated_config
            [ ("autotune_log_host_load", "true") ]
            (fun () ->
              SC.recording_cache_io (fun () ->
                  Scripted_search.with_observed_identity (fun () ->
                      Autotune.Seam.with_value Autotune.on_batch_wall real_executed_clock (fun () ->
                          fst
                            (Observing.tune ~search:true ~beam_width:1 ~rounds:0 ~repeats:1
                               ~timing:Autotune.Isolated ~cache_dir ~log:false
                               ~report:(fun r -> report := Some r)
                               ctx comp Ir.Indexing.Empty))))))
    in
    let identity = Option.value_exn ~here:[%here] observed in
    Context.release ctx;
    let r = Option.value_exn ~here:[%here] !report in
    let verdict_lines = host_load_lines lines in
    List.iter verdict_lines ~f:(fun l -> Stdio.eprintf "%s (not part of the golden): %s\n%!" tag l);
    Stdio.eprintf
      "%s (not part of the golden): %s, timed %d, refused %d, dispersed %d, %d verdict lines, %d \
       cache ops\n\
       %!"
      tag (Autotune.outcome_name r.outcome) r.candidates_timed r.timings_contended
      r.timings_dispersed (List.length verdict_lines) (List.length ios);
    (r, ios, identity, verdict_lines)
  in
  (* No box of the fleet sweep is quiet while it runs the suite, so the claim is owned by a CI step
     that builds this test alone and sets the gate (gh-ocannl-2676). Under the gate every reason not
     to judge it fails the run: an owner that could skip too would leave the claim run nowhere.

     A quiet host is the claim's premise, not the claim, so the gated run waits for one: on a hosted
     runner something fills one core for half a second now and then, which reads as 1.0 foreign
     cores, within the counter's noise of the bar. It repeats a cold search that met a co-tenant, at
     most [quiet_attempts] in all, and judges the last, whatever it shows. *)
  let quiet_host_required =
    match Stdlib.Sys.getenv_opt "OCANNL_TOOL_QUIET_HOST" with
    | None | Some "" -> false
    | Some _ -> true
  in
  let quiet_attempts = 5 in
  let is_quiet_line l = String.is_substring l ~substring:"verdict=quiet " in
  let is_cotenant_line l = String.is_substring l ~substring:"verdict=cotenant " in
  let rec cold_search attempt =
    fresh_dir cache_dir;
    let ((_, _, _, lines) as run) =
      real_search ~tag:(Printf.sprintf "real host-load, cold %d" attempt)
    in
    if quiet_host_required && attempt < quiet_attempts && List.exists lines ~f:is_cotenant_line then
      cold_search (attempt + 1)
    else run
  in
  let r_real1, ios_real1, real_identity, real_lines = cold_search 1 in
  let is_resolved_line l = is_quiet_line l || is_cotenant_line l in
  gated_all ~aggregation:`Environment ~when_:Host_load.supported
    ~on:"a platform without a busy counter"
    "real host-load: every window of the dispersed cc search resolves to quiet or cotenant"
    real_lines ~f:is_resolved_line;
  let all_quiet =
    Host_load.supported
    && (not (List.is_empty real_lines))
    && List.for_all real_lines ~f:is_quiet_line
  in
  let r_real2, ios_real2, real_id2, _ =
    if quiet_host_required && all_quiet then real_search ~tag:"real host-load, warm"
    else (r_real1, [], real_identity, [])
  in
  let real_cache_label = "real host-load: a quiet dispersed cc search caches and replays" in
  let not_judged =
    if not Host_load.supported then Some "a platform without a busy counter"
    else if not all_quiet then Some "host co-tenant load during the real-counter search"
    else if not (real_identity && real_id2) then Some Cache_plant.unkeyed_on
    else if Cache_plant.refused_in (ios_real1 @ ios_real2) real_cache_label then
      Some Cache_plant.refused_on
    else None
  in
  gated
    ~aggregation:
      (`Outside_sweep
         (Verdict.Ci_step
            {
              workflow = "ci.yml";
              step = "Judge the quiet-host claim on an otherwise idle runner";
              alias = "test/operations/runtest-autotune_dispersion_attribution";
            }))
    ~detail:(fun () ->
      Option.value not_judged ~default:"every window was quiet, yet it did not cache and replay")
    ~when_:quiet_host_required ~on:"a host the suite around it loads" real_cache_label
    (Option.is_none not_judged
    && Poly.equal r_real1.outcome Autotune.Searched
    && r_real1.candidates_timed > 0 && r_real1.timings_contended = 0
    && r_real1.timings_dispersed = r_real1.candidates_timed
    && List.exists (schedule_stores ios_real1) ~f:(Fn.non Cache_plant.refused)
    && Poly.equal r_real2.outcome Autotune.Cache_replay);
  let ledger = Cache_plant.store_ledger () in
  Cache_plant.charge ledger ~dir:cache_dir ~bound:1 { Cache_plant.keyed = identity; ios = ios1 };
  Cache_plant.charge ledger ~dir:cache_dir ~bound:1 { Cache_plant.keyed = id1b; ios = ios1b };
  Cache_plant.charge ledger ~dir:cache_dir ~bound:1 { Cache_plant.keyed = id5; ios = ios5 };
  let real_cacheable =
    Poly.equal r_real1.outcome Autotune.Searched
    && r_real1.candidates_timed > 0 && r_real1.timings_contended = 0
  in
  Cache_plant.charge ledger ~dir:cache_dir
    ~bound:(if real_cacheable then 1 else 0)
    { Cache_plant.keyed = real_identity; ios = ios_real1 };
  Cache_plant.judge_stores ledger ~dir:cache_dir "not every attempted schedule store was refused"
