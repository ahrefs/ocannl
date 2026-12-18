(* The scripted-search harness of the autotune tests: a search whose ranking is the test's.

   A test that claims what a search attempts, times, crowns or stores cannot let the machine rank
   the candidates, so it scripts every admitted window through [Autotune.on_candidate_measured]
   (gh-ocannl-1027) and opts the windows out of the host's load, contention and an unbatched
   calibration both ([Autotune.with_uncontended_test_windows], gh-ocannl-1156, gh-ocannl-1995).
   Around that it records what the search did: each candidate attempt
   ([Autotune.on_candidate_attempt]), each admitted window with the time the script gave it, and,
   for a full search, the schedule-cache operations ([Ir.Schedule_cache.recording_cache_io]); a
   budget test reads a virtual clock off the attempts ([Autotune.budget_elapsed], gh-ocannl-1409).
   Configuration a test states for one search is stated in process ([Utils.with_stated_config],
   above any ambient [OCANNL_<KEY>]) for that search alone.

   [scripted] is that scope around any body -- an [Autotune.tune] call with arguments of its own, or
   [Train.tune_placements]; [search] is the common body: one [Autotune.tune] on a computation,
   optionally running the shipped routine to read an output. The other seams a test injects through
   ([on_candidate_preflight], [on_staffed_start], [on_candidate_timed], the timing-call observer) it
   sets around the call itself: the harness sets only the three above, and calls the attempt hook it
   finds in force, so an enclosing fault injection still fires. *)
open Base
open Ocannl.Operation.DSL_modules
module SC = Ir.Schedule_cache

(* One admitted window, as the script sees it: its ordinal among the scope's admitted windows
   (1-based), the candidate's label and schedule digest, and the window's real reading in ms. *)
type window = { ordinal : int; label : string; digest : string; reading : float }

type record = {
  attempts : string list;  (** Every candidate attempt's label, in order, the baseline's first. *)
  windows : (window * float) list;
      (** Every admitted window, in order, with the time the script gave it. *)
}

(* The admitted windows' labels, in order. *)
let measured windows = List.map windows ~f:(fun (w, _) -> w.label)

(* [window_index ()] is a fresh per-label window count for a script: applied to each admitted window
   in turn, it returns how many windows of that label came before it, so [0] marks the label's first
   window -- the one a script reads contended, or lucky, before the label's re-timings. Apply it to
   every window the script reads, so a label's count is its windows'. *)
let window_index () =
  let counts = Hashtbl.create (module String) in
  fun (w : window) ->
    let k = Option.value (Hashtbl.find counts w.label) ~default:0 in
    Hashtbl.set counts ~key:w.label ~data:(k + 1);
    k

(* [with_settings settings f] runs [f] with each [(key, value)] of [settings] stated in process
   ([Utils.with_stated_config], above the environment and the commandline's profile,
   gh-ocannl-2354), restoring the prior statements on return or exception. *)
let with_settings settings f = Utils.with_stated_config settings f

(* [scripted ~measure body] runs [body] with every admitted window measuring [measure window] and
   returns its result beside the scope's [record]. [?settings] are stated for the scope alone;
   [~attempt_clock:true] makes a budget check read the attempts so far, the baseline's included, as
   the elapsed seconds, so a budget of [n] lets the first [n] attempts start. A raise from [body]
   propagates and the record is dropped: a test that stops a search by an exception catches it
   inside [body]. *)
let scripted ?(settings = []) ?(attempt_clock = false) ~measure body =
  let attempts = ref [] and windows = ref [] in
  let enclosing = Autotune.Seam.get Autotune.on_candidate_attempt in
  let result =
    with_settings settings @@ fun () ->
    Autotune.Seam.with_value Autotune.on_candidate_attempt (fun label ->
        attempts := label :: !attempts;
        enclosing label)
    @@ fun () ->
    Autotune.Seam.with_value Autotune.on_candidate_measured (fun ~label ~digest reading ->
        let window = { ordinal = List.length !windows + 1; label; digest; reading } in
        let ms = measure window in
        windows := (window, ms) :: !windows;
        ms)
    @@ fun () ->
    let clocked f =
      if attempt_clock then
        Autotune.Seam.with_value Autotune.budget_elapsed
          (fun _real -> Float.of_int (List.length !attempts))
          f
      else f ()
    in
    clocked @@ fun () -> Autotune.with_uncontended_test_windows body
  in
  (result, { attempts = List.rev !attempts; windows = List.rev !windows })

(* Releases [ctx] on a raising path: a release failure that need not propagate goes to stderr and
   never replaces the failure being unwound ([Train.release_on_raise]'s rule). *)
let release_quietly ctx =
  try Context.release ctx
  with exn when not (Ir.Schedule_outcome.must_propagate exn) ->
    Stdlib.Printf.eprintf "Scripted_search: releasing a context failed: %s\n%!" (Exn.to_string exn)

(* [owning held f]: [f ()], then the release of the context [held ()] reads, whether [f] returned or
   raised. The first failure wins: [f]'s, which a release failure on its way out does not replace,
   else the release's own. *)
let owning held f =
  match f () with
  | result ->
      Context.release (held ());
      result
  | exception exn ->
      let backtrace = Stdlib.Printexc.get_raw_backtrace () in
      release_quietly (held ());
      Stdlib.Printexc.raise_with_backtrace exn backtrace

(* [with_root ?ctx f]: [f] on [ctx], or on a fresh [Context.cpu ()] it releases after [f], on a
   return or a raise alike; a supplied [ctx] stays the caller's. *)
let with_root ?ctx f =
  match ctx with
  | Some ctx -> f ctx
  | None ->
      let root = Context.cpu () in
      owning (fun () -> root) (fun () -> f root)

type observed = {
  report : Autotune.report;
  attempts : string list;  (** Every candidate attempt's label, in order, the baseline's first. *)
  windows : (window * float) list;
      (** Every admitted window, in order, with the time the script gave it. *)
  measured : string list;  (** Every admitted window's label, in order. *)
  output : float array;  (** What the shipped routine computed into [?output]; empty without. *)
  ios : SC.cache_io list;  (** The search's schedule-cache operations. *)
  identity : bool;  (** Whether the search's context had a timing identity to key the cache on. *)
}

let observed_identity : bool option ref = ref None

(* Records the single timing identity read a search actually keyed under so [search] derives
   [observed.identity] from that read rather than querying [Context.timing_identity] a second time
   (gh-ocannl-2927). *)
let observe_timing_identity tid =
  observed_identity := Some (Option.is_some tid);
  tid

module Driver : module type of Autotune.Context_driver = struct
  include Autotune.Context_driver

  let timing_identity ctx = observe_timing_identity (Autotune.Context_driver.timing_identity ctx)
end

module Observing_autotune = Autotune.Make (Driver)

let with_observed_identity f =
  let prev = !observed_identity in
  observed_identity := None;
  Exn.protect
    ~finally:(fun () -> observed_identity := prev)
    ~f:(fun () ->
      let result = f () in
      (result, !observed_identity))

(* One [Autotune.tune] of [comp] in [?ctx] (a fresh [Context.cpu ()] by default) under [scripted],
   at one repeat, with [?beam_width] (2), [?rounds] (0) and [?cache_dir] (none); [?log] and
   [?progress] are passed through. [?tune] defaults syntactically to [Autotune.tune] so
   [env_var_deps]'s documented wrapper pass (which does not follow [Autotune.Make] in
   [test/support/]) still discovers [Scripted_search.search], and dispatches the default to
   [Observing_autotune.tune] so the timing identity is read once; a test passing a custom
   [Autotune.Make (Wrapped_driver).tune] wraps {!Driver} or calls {!observe_timing_identity}. With
   [?output] the shipped routine is run and that tensor's values read; without, the routine is
   released unrun. The harness releases what it owns, on a return or a raise alike, every release
   attempted and the first failure kept: the latest context the search shipped, then the root it
   created when no [?ctx] was given -- a supplied [ctx] stays the caller's, usable after a raise.
   [tag] names the search in a failure. *)
let search ?settings ?attempt_clock ?ctx ?output ?(cache_dir = "") ?(beam_width = 2) ?(rounds = 0)
    ?log ?progress ?(tune = Autotune.tune) ~tag ~measure comp =
  let tune = if phys_equal tune Autotune.tune then Observing_autotune.tune else tune in
  with_root ?ctx @@ fun root ->
  let report = ref None in
  let (output, ios, observed), record =
    scripted ?settings ?attempt_clock ~measure (fun () ->
        let ((child, routine), observed), ios =
          SC.recording_cache_io (fun () ->
              with_observed_identity (fun () ->
                  tune ~beam_width ~rounds ~repeats:1 ~cache_dir ?log ?progress
                    ~report:(fun r -> report := Some r)
                    root comp Ir.Indexing.Empty))
        in
        (* The latest context the search shipped: released before the root it derives from. *)
        let shipped = ref child in
        owning
          (fun () -> !shipped)
          (fun () ->
            match output with
            | None -> ([||], ios, observed)
            | Some (t : Tensor.t) ->
                shipped := Context.run child routine;
                (Context.get_values !shipped t.value, ios, observed)))
  in
  let identity =
    match observed with
    | Some b -> b
    | None ->
        failwith
          (tag
         ^ ": Scripted_search.search did not observe timing_identity (wrap Scripted_search.Driver \
            or call Scripted_search.observe_timing_identity)")
  in
  match !report with
  | Some report ->
      {
        report;
        attempts = record.attempts;
        windows = record.windows;
        measured = measured record.windows;
        output;
        ios;
        identity;
      }
  | None -> failwith (tag ^ ": the search delivered no report")

(* The untuned compile of [comp] in [?ctx] (a fresh [Context.cpu ()] by default), run: [output]'s
   values, the reference a crowned routine is compared with. The compiled context is released, and
   the root when it created one; a supplied [ctx] stays the caller's. *)
let untuned ?ctx (output : Tensor.t) comp =
  with_root ?ctx @@ fun root ->
  let ctx, routine = Context.compile root comp Ir.Indexing.Empty in
  let shipped = ref ctx in
  owning
    (fun () -> !shipped)
    (fun () ->
      shipped := Context.run ctx routine;
      Context.get_values !shipped output.value)

(* Empties a schedule-cache directory: an earlier run's entries would turn a cold search into a
   replay. *)
let clear_cache_dir dir =
  if Stdlib.Sys.file_exists dir && Stdlib.Sys.is_directory dir then
    Array.iter (Stdlib.Sys.readdir dir) ~f:(fun f ->
        Stdlib.Sys.remove (Stdlib.Filename.concat dir f))
