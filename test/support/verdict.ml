open Base

(* The names of the checks that failed, most recent first: the label of a claim, or the first line
   of a {!fail} message. Their number is the run's failure count, so the teardown line can name them
   without a second counter to drift from it. *)
let failed_names = ref []
let record_failure name = failed_names := name :: !failed_names

(* What the teardown at the end of this file raises out of [at_exit] once a check has failed; see
   there. Declared up here because {!case} must let it through. *)
exception Checks_failed

(* The case an explicit [exit] ended the run in, once a check had failed; see {!case}. *)
let exited_in_case = ref None
let passed_label_history = ref []
let passed_labels () = List.rev !passed_label_history

(* Set once the per-action records exist (below): writes this action's record that [label] was
   evaluated. A forward reference because every claim combinator, defined before the records,
   records its pass through {!record_pass}. *)
let record_evaluated = ref (fun (_ : string) -> ())

(* True while {!skipped} prints its claim's passing row: that row goes through {!record_pass} too,
   and a skip is exactly what must not be recorded as evaluated. *)
let announcing_skip = ref false

let record_pass label =
  passed_label_history := label :: !passed_label_history;
  if not !announcing_skip then !record_evaluated label

(* The labels of the [<label>: <bool>] rows printed so far, most recent first -- {!p}'s rows and
   {!short_fail}'s. What a leg claim's evaluation must have printed, so that its skip, which prints
   that row's passing form, cannot print anything else (see {!in_leg}). *)
let boolean_rows = ref []
let failed_checks () = List.rev !failed_names

(* [text] on one physical line: every control character a space. A claim is one row on each channel
   it prints to: [tools/mutation-run.sh] reads a run's [FAIL: …: false] lines off its log and counts
   its stdout rows against the golden's, and a label carrying a line break split its claim into a
   [FAIL: ] head that is not a false claim and an unprefixed tail that is a row the golden lacks. So
   every claim line renders its label (and a failure's detail) through this, and a computed label
   with a newline in it still reports as one row; [verdict_ratchet] refuses a LITERAL label with a
   line break, where the newline can only be a mistake. What is recorded -- {!passed_labels}, the
   names the teardown line quotes -- is the label as given. *)
let one_line text =
  let is_control c = Char.to_int c < 0x20 || Char.equal c '\x7f' in
  if String.exists text ~f:is_control then
    String.map text ~f:(fun c -> if is_control c then ' ' else c)
  else text

(* [msg] with every line of it prefixed by ["FAIL: "]. A [FAIL: ] row is a run's own (a golden has
   one only where it captures a refusing child), and [tools/mutation-run.sh] counts none toward the
   golden's rows and matches a mutated run's other rows against the golden row by row: an unprefixed
   continuation line -- an "expected/got" pair, a child's captured output -- would be a row the
   golden lacks, and turn a caught mutant into one that "stopped early". A trailing newline adds no
   empty row. *)
let fail_lines msg =
  let lines =
    match String.split msg ~on:'\n' with
    | lines when String.is_suffix msg ~suffix:"\n" -> List.drop_last_exn lines
    | lines -> lines
  in
  String.concat (List.map lines ~f:(fun line -> "FAIL: " ^ line ^ "\n"))

let fail msg =
  record_failure (match String.lsplit2 msg ~on:'\n' with Some (first, _) -> first | None -> msg);
  let text = fail_lines msg in
  Stdio.print_string text;
  Stdio.eprintf "%s" text

let claim name b =
  if b then record_pass name
  else (
    record_failure name;
    Stdio.eprintf "FAIL: %s: false\n" (one_line name))

(* A failure the claim itself could not express (a short population, or a caller's [?detail]): the
   line says so where a reader will find it rather than printing the bare [false]. *)
let short_fail name detail =
  record_failure name;
  boolean_rows := name :: !boolean_rows;
  let line = Printf.sprintf "%s (%s): false" (one_line name) (one_line detail) in
  Stdio.printf "%s\n%!" line;
  Stdio.eprintf "FAIL: %s\n" line

let p ?detail name b =
  match detail with
  | Some detail when not b -> short_fail name (detail ())
  | Some _ | None ->
      (* Flushed, so that a run cut short by a crash still shows every check that had passed -- the
         tests that spelled this helper themselves were split on whether to add [%!], and the flush
         is free at test scale. It cannot reorder anything: flushing empties a buffer, it does not
         move writes past one another. *)
      Stdio.printf "%s: %b\n%!" (one_line name) b;
      boolean_rows := name :: !boolean_rows;
      claim name b

let pf ?detail fmt = Printf.ksprintf (fun label b -> p ?detail label b) fmt
let claimf fmt = Printf.ksprintf (fun label b -> claim label b) fmt

(* Every [?min] goes through here before it is compared with anything. A floor below one used to be
   read as the default (and still refuse the empty collection) -- the opposite of what a caller
   writing [~min:0] means -- so the claim's meaning silently differed from its spelling; refusing it
   at the call names the forms that do mean "emptiness passes". *)
let check_floor name min =
  if min < 1 then
    invalid_arg
      (Printf.sprintf
         "Verdict: claim %S passes ~min:%d, but a quantified claim's floor is at least 1: a \
          vacuous quantifier is refused by design (gh-ocannl-729). A claim whose passing case is \
          emptiness is Verdict.p_empty ~over:<the population that must exist> <the derived \
          subset>, or, where nothing in scope must be non-empty, Verdict.p over the unguarded \
          quantifier with the reason said at the site (and a verdict_ratchet exemption)"
         (one_line name) min)

(* Opt-in stderr population counts for passing quantified claims (gh-ocannl-2390). Read once from
   [OCANNL_TOOL_VERDICT_POPULATION]. Grammar (closed): unset, empty, or whitespace-only disables it
   ([Population_off]); otherwise lines split on ['\n'] with any trailing ['\r'] stripped and empty
   lines ignored select every passing quantified claim when any line is ["*"] ([Population_all]), or
   else form an exact-match set against [one_line name] ([Population_labels set]) without trimming
   non-blank lines. No substring matching, globbing, regex, or delimiter other than newline: claim
   labels commonly contain commas, colons, and spaces, whereas {!one_line} guarantees every rendered
   label is one line. Unmatched labels do not fail the run, so enabling diagnostics never alters a
   test's exit status or stdout golden. *)
type population_selection = Population_off | Population_all | Population_labels of Set.M(String).t

let population_selection =
  match Stdlib.Sys.getenv_opt "OCANNL_TOOL_VERDICT_POPULATION" with
  | None -> Population_off
  | Some raw when String.for_all raw ~f:Char.is_whitespace -> Population_off
  | Some raw ->
      let strip_cr line =
        match String.chop_suffix line ~suffix:"\r" with Some stripped -> stripped | None -> line
      in
      let lines =
        String.split raw ~on:'\n' |> List.map ~f:strip_cr |> List.filter ~f:(Fn.non String.is_empty)
      in
      if List.is_empty lines then Population_off
      else if List.mem lines "*" ~equal:String.equal then Population_all
      else Population_labels (Set.of_list (module String) lines)

(* Preserved before any in-process fd-2 redirection (such as [ppx_expect]'s per-test capture or
   [Stderr_capture]), so enabling [OCANNL_TOOL_VERDICT_POPULATION] cannot leak diagnostic rows into
   inline expectations while still reaching the process's real stderr (and any parent capturing
   stderr at spawn, such as [Fresh_process]). Opened only when enabled so normal runs allocate no
   extra descriptor; binary mode keeps line endings uniform on Windows. *)
let population_channel =
  match population_selection with
  | Population_off -> None
  | Population_all | Population_labels _ -> (
      try
        let ch = Unix.out_channel_of_descr (Unix.dup ~cloexec:true Unix.stderr) in
        Stdlib.set_binary_mode_out ch true;
        Some ch
      with Unix.Unix_error _ -> Some Stdlib.stderr)

let population_selected name =
  match population_selection with
  | Population_off -> false
  | Population_all -> true
  | Population_labels labels -> Set.mem labels (one_line name)

(* The stderr line a selected passing quantified claim adds: population and floor, tagged outside
   the golden. Not prefixed [FAIL: ] or [OCANNL_TOOL_VERDICT_], so mutation runners and sweep
   aggregators ignore it. *)
let report_population ?what_ran name ~population ~floor =
  let ch = Option.value population_channel ~default:Stdlib.stderr in
  Stdlib.Printf.fprintf ch "%s%s: population %d, floor %d (not part of the golden)\n%!"
    (one_line name)
    (match what_ran with None -> "" | Some what -> " (" ^ one_line what ^ ")")
    population floor

(* Existentials check witnesses against [?min] rather than the full population, so the diagnostic
   names both explicitly rather than conflating them. *)
let report_exists_population name ~population ~witnesses ~floor =
  let ch = Option.value population_channel ~default:Stdlib.stderr in
  Stdlib.Printf.fprintf ch
    "%s: population %d, witnesses %d, witness floor %d (not part of the golden)\n%!" (one_line name)
    population witnesses floor

(* The one place the POPULATION floor is checked, so that every combinator resting on it reports a
   short collection the same way. [holds] is not evaluated when the floor fails: on an empty
   collection a quantifier answers without looking, and answering is what we are refusing to accept.
   The default floor asks [is_empty] rather than [length], so the common path stays O(1) over a
   collection that can be a whole tensor readback; the length is computed only to report a failure
   or an opted-in population count. *)
let with_population ?(min = 1) name ~is_empty ~length holds =
  check_floor name min;
  let meets_floor, measured_length =
    if min = 1 then (not (is_empty ()), None)
    else
      let n = length () in
      (n >= min, Some n)
  in
  if meets_floor then (
    let ok = holds () in
    p name ok;
    if ok && population_selected name then
      let population = match measured_length with Some n -> n | None -> length () in
      report_population name ~population ~floor:min)
  else
    let n = match measured_length with Some n -> n | None -> length () in
    short_fail name (if n = 0 then "empty" else Printf.sprintf "only %d of %d" n min)

let quantified ?min name xs holds =
  with_population ?min name
    ~is_empty:(fun () -> List.is_empty xs)
    ~length:(fun () -> List.length xs)
    holds

let p_all ?min name xs ~f =
  quantified ?min name xs (fun () ->
      List.fold xs ~init:true ~f:(fun holds x ->
          let element_holds = f x in
          holds && element_holds))

type all2_outcome = All2_short of string | All2_holds of { failed : int; first : int }

(* Shared by the two output dialects below: [p_all2] renders booleans and [pass_fail_all2] renders
   PASS/FAIL, but a missing population and a length mismatch are the same refusal in either dialect.
   Keeping the classification here also keeps [f] unevaluated when the pair is structurally too
   short to support its claim. Past the floor [f] visits every cell, so a failure can be counted;
   [first] is meaningful only where [failed > 0]. *)
let all2_outcome ?(min = 1) name got want ~f =
  check_floor name min;
  let n_got = Array.length got and n_want = Array.length want in
  if n_got <> n_want then All2_short (Printf.sprintf "length %d vs %d" n_got n_want)
  else if if min = 1 then n_got > 0 else n_got >= min then (
    let failed = ref 0 and first = ref (-1) in
    Array.iteri got ~f:(fun i a ->
        if not (f a want.(i)) then (
          if !failed = 0 then first := i;
          Int.incr failed));
    All2_holds { failed = !failed; first = !first })
  else All2_short (if n_got = 0 then "empty" else Printf.sprintf "only %d of %d" n_got min)

(* The stderr line a value failure of [p_all2] or [pass_fail_all2] adds: a count and a position,
   which is all a predicate over an unknown type can name. Not prefixed [FAIL: ]: the claim's own
   line is the one [tools/mutation-run.sh] reads, and this is diagnosis beside it. *)
let report_all2_failure name ~cells ~failed ~first =
  Stdio.eprintf "%s: %d of %d cell%s fail the predicate; first at %d (not part of the golden)\n%!"
    (one_line name) failed cells
    (if cells = 1 then "" else "s")
    first

let p_all2 ?(min = 1) name got want ~f =
  match all2_outcome ~min name got want ~f with
  | All2_short detail -> short_fail name detail
  | All2_holds { failed = 0; _ } ->
      p name true;
      if population_selected name then
        report_population name ~population:(Array.length got) ~floor:min
  | All2_holds { failed; first } ->
      p name false;
      report_all2_failure name ~cells:(Array.length got) ~failed ~first

let pf_all2 ?min fmt = Printf.ksprintf (fun label got want ~f -> p_all2 ?min label got want ~f) fmt

type close_outcome =
  | Close_short of string
  | Close_holds of {
      differing : int;
      first : int;
      worst : int;
      magnitude : float;
      worst_tol : float;
    }

let close_outcome ?(min = 1) ?(difference_only = false) name ~tol got want =
  check_floor name min;
  let n_got = Array.length got and n_want = Array.length want in
  if n_got <> n_want then Close_short (Printf.sprintf "length %d vs %d" n_got n_want)
  else if if min = 1 then n_got > 0 else n_got >= min then (
    let differing = ref 0 and first = ref (-1) and worst = ref (-1) and magnitude = ref 0. in
    (* How far a failing cell is from its reference, for ranking: a NaN is a tier of its own above
       every distance, the infinite ones included, so a NaN cell is the worst whatever precedes
       it. *)
    let rank i =
      let d = Float.abs (got.(i) -. want.(i)) in
      if Float.is_nan d then (1, 0.) else (0, d)
    in
    let further a b =
      let (tier_a, d_a), (tier_b, d_b) = (rank a, rank b) in
      tier_a > tier_b || (tier_a = tier_b && Float.(d_a > d_b))
    in
    Array.iteri got ~f:(fun i g ->
        let w = want.(i) in
        if not (Float.is_nan w) then magnitude := Float.max !magnitude (Float.abs w);
        (* Only equal values pass without a finite difference: a finite value against an infinite
           reference, or opposite infinities, differ by an infinite amount, which no tolerance -- an
           infinite relative one included -- admits. *)
        let d = Float.abs (g -. w) in
        if
          not
            (((not difference_only) && Float.equal g w)
            || ((difference_only || Float.is_finite d) && Float.(d <= tol w)))
        then (
          if !differing = 0 then first := i;
          Int.incr differing;
          (* Strictly further: among equals the earliest stands, and an earlier NaN is not displaced
             by a later one. *)
          if !worst < 0 || further i !worst then worst := i));
    Close_holds
      {
        differing = !differing;
        first = !first;
        worst = !worst;
        magnitude = !magnitude;
        worst_tol = (if !worst < 0 then 0. else tol want.(!worst));
      })
  else Close_short (if n_got = 0 then "empty" else Printf.sprintf "only %d of %d" n_got min)

let report_close_failure ?what_ran name got want ~differing ~first ~worst ~magnitude ~worst_tol =
  Stdio.eprintf
    "%s%s: %d of %d cell%s differ%s beyond tolerance; first at %d, worst at %d: got %.9g vs want \
     %.9g (|diff| %.3g, tolerance %.3g there); max |want| %.6g (not part of the golden)\n\
     %!"
    (one_line name)
    (match what_ran with None -> "" | Some what -> " (" ^ one_line what ^ ")")
    differing (Array.length got)
    (if Array.length got = 1 then "" else "s")
    (if differing = 1 then "s" else "")
    first worst got.(worst) want.(worst)
    (Float.abs (got.(worst) -. want.(worst)))
    worst_tol magnitude

let p_close ?(min = 1) ?what_ran ?difference_only name got want ~tol =
  match close_outcome ~min ?difference_only name ~tol got want with
  | Close_short detail -> short_fail name detail
  | Close_holds { differing = 0; _ } ->
      p name true;
      if population_selected name then
        report_population ?what_ran name ~population:(Array.length got) ~floor:min
  | Close_holds { differing; first; worst; magnitude; worst_tol } ->
      p name false;
      report_close_failure ?what_ran name got want ~differing ~first ~worst ~magnitude ~worst_tol

let pf_close ?min ?what_ran ?difference_only fmt =
  Printf.ksprintf
    (fun label got want ~tol -> p_close ?min ?what_ran ?difference_only label got want ~tol)
    fmt

let within ?min ?what_ran ?difference_only name got want ~tol =
  match close_outcome ?min ?difference_only name ~tol got want with
  | Close_holds { differing = 0; _ } -> true
  | Close_holds { differing; first; worst; magnitude; worst_tol } ->
      report_close_failure ?what_ran name got want ~differing ~first ~worst ~magnitude ~worst_tol;
      false
  | Close_short reason ->
      Stdio.eprintf "%s%s: %s (not part of the golden)\n%!" (one_line name)
        (match what_ran with None -> "" | Some what -> " (" ^ one_line what ^ ")")
        (one_line reason);
      false

let p_none ?min name xs ~f = p_all ?min name xs ~f:(fun x -> not (f x))

let p_alli ?min name xs ~f =
  quantified ?min name xs (fun () ->
      List.foldi xs ~init:true ~f:(fun i holds x ->
          let element_holds = f i x in
          holds && element_holds))

let p_empty ?min name ~over xs = quantified ?min name over (fun () -> List.is_empty xs)

let p_exists ?(min = 1) name xs ~f =
  check_floor name min;
  if List.is_empty xs then short_fail name "empty"
  else
    let witnesses = List.count xs ~f in
    if witnesses >= min then (
      p name true;
      if population_selected name then
        report_exists_population name ~population:(List.length xs) ~witnesses ~floor:min)
    else if min = 1 then p name false
    else short_fail name (Printf.sprintf "only %d of %d match" witnesses min)

let p_pairwise_distinct name xs ~equal ~to_string =
  let rec first_collision = function
    | [] -> None
    | x :: rest -> (
        match List.find rest ~f:(equal x) with
        | Some y -> Some (x, y)
        | None -> first_collision rest)
  in
  match first_collision xs with
  | Some (x, y) -> short_fail name (Printf.sprintf "collision: %s = %s" (to_string x) (to_string y))
  | None -> quantified ~min:2 name xs (fun () -> true)

(* Per-action machine records (gh-ocannl-1114). Every machine-readable record this module emits --
   the skip record of {!skipped}, and the evaluated record of every claim that held -- is a line
   [OCANNL_TOOL_VERDICT_<KIND><TAB><fields>]. A skip record is echoed on stderr where a human
   reading the log sees it, and, when [OCANNL_TOOL_VERDICT_RECORDS] names a directory, also appended
   to ONE FILE PER ACTION in it; an evaluated record goes to that file alone. The file is keyed by
   what identifies the action that ran this process -- its working directory, executable and
   arguments, which is how `test_cse.exe` under `runtest-test_cse` and under
   `runtest-test_cse-cse_d_fwd` stay two actions -- and is TRUNCATED when the process starts, before
   any record. So the file always holds its action's latest run: a retry of the action rewrites it,
   one that now records nothing empties it, and an action never re-run keeps its own.
   `tools/sweep.sh` names the directory for a unit's first attempt, serial rerun and completion pass
   alike, and reads it back afterwards: each action's final attempt by construction, where the
   merged stderr of the three phases could only be attributed by inference, and where dune
   truncating a noisy action's output could drop records outright.

   The file opens with an [OCANNL_TOOL_VERDICT_ACTION] header naming the action, which is also what
   says the action ran at all; a record kind the skip aggregator does not judge -- the [BYPASS] and
   [CHECKED] records of a hatched claim and the [MEASURE] record of an instrument (gh-ocannl-996),
   which [tools/aggregate-bypasses.sh] reads instead -- is one more [<KIND>] in the same stream, not
   another file. Two actions identical in directory, executable and arguments but run under
   different environments would share a file, the later one's records standing -- which matters only
   if the two skip different claims, so arguments, not a `setenv` alone, are what should tell such
   twins apart.

   Only the action's own process writes. Having read the variable, Verdict EMPTIES it in its own
   environment, so no descendant -- however it is spawned, whatever helper builds its environment
   from this one -- sees a directory: a child is the parent's fixture, its records belong to the
   parent's judgment, and a child relaunching the same executable with the same arguments in the
   same directory (`cc_march_census` does) would otherwise truncate the parent's own file and erase
   its skips. A process that is not Verdict-linked, a shell harness running fixtures, must unset it
   itself (`sweep_harness.sh` does). Opening or writing the file failing is a failed check, never a
   silently missing record, since a missing record reads as an executed claim. *)

let record_prefix = "OCANNL_TOOL_VERDICT_"
let record_line kind fields = String.concat ~sep:"\t" ((record_prefix ^ kind) :: fields)

let action_records =
  match Stdlib.Sys.getenv_opt "OCANNL_TOOL_VERDICT_RECORDS" with
  | None | Some "" -> None
  | Some dir -> (
      (* Before anything else can spawn: every descendant inherits the emptied value, which reads as
         unset above. *)
      Unix.putenv "OCANNL_TOOL_VERDICT_RECORDS" "";
      let exe = Stdlib.Sys.executable_name and cwd = Stdlib.Sys.getcwd () in
      let args = List.tl (Array.to_list Stdlib.Sys.argv) |> Option.value ~default:[] in
      let key =
        Stdlib.Digest.to_hex (Stdlib.Digest.string (String.concat ~sep:"\000" (cwd :: exe :: args)))
      in
      let name = Stdlib.Filename.basename exe in
      let path = Stdlib.Filename.concat dir (Printf.sprintf "%s-%s.tsv" name key) in
      (* [Open_append] beside [Open_trunc]: the open empties the file, and every later write lands
         at its end, so two same-keyed processes overlapping can duplicate a line but never
         overwrite one or leave a hole. *)
      match
        Stdlib.open_out_gen
          [ Open_wronly; Open_creat; Open_trunc; Open_append; Open_binary ]
          0o644 path
      with
      | channel -> (
          let escaped = Stdlib.String.escaped in
          let header =
            record_line "ACTION"
              [ escaped name; escaped cwd; String.concat ~sep:" " (List.map args ~f:escaped) ]
          in
          match
            Stdlib.output_string channel (header ^ "\n");
            Stdlib.flush channel
          with
          | () -> Some (path, channel)
          | exception Sys_error e ->
              fail (Printf.sprintf "cannot write the per-action verdict records %s: %s" path e);
              None)
      | exception Sys_error e ->
          fail ("cannot open the per-action verdict records: " ^ e);
          None)

(* One machine record in this action's record file, when there is one. *)
let write_record line =
  Option.iter action_records ~f:(fun (path, channel) ->
      match
        Stdlib.output_string channel (line ^ "\n");
        Stdlib.flush channel
      with
      | () -> ()
      | exception Sys_error e ->
          fail (Printf.sprintf "cannot write the per-action verdict records %s: %s" path e))

(* One machine record: on stderr, and in this action's record file when there is one. *)
let emit_record kind fields =
  let line = record_line kind fields in
  Stdio.eprintf "%s\n%!" line;
  write_record line

(* The executable identity every record keys its claim by: stable across worktrees and machines. *)
let record_executable () =
  Stdlib.String.escaped (Stdlib.Filename.basename Stdlib.Sys.executable_name)

(* [OCANNL_TOOL_VERDICT_EVALUATED<TAB>executable<TAB>claim]: this action evaluated the claim and it
   held. The skip record says which claims an action did NOT evaluate, so within one action the
   claim's absence already says it ran; the evaluated record is for the claim another action of the
   same executable skipped. A test run under two stanzas (the default run and a [-tf32] rule
   flipping a configuration gate) skips its gated leg in one action and evaluates it in the other,
   both on the same box: the sweep concatenates a unit's action files, and without this record the
   skip read as the box never evaluating the claim (the 2026-11-01 sweep's [tf32_reference_rounding]
   and [bench_seed_parity_smoke] findings). File-only: one stderr line per claim would double every
   test's chatter, and only the sweep reads these. Once per label per action, since a claim
   evaluated in a loop says nothing more the second time. *)
let () =
  let written = Stdlib.Hashtbl.create 64 in
  if Option.is_some action_records then
    record_evaluated :=
      fun label ->
        if not (Stdlib.Hashtbl.mem written label) then (
          Stdlib.Hashtbl.add written label ();
          write_record
            (record_line "EVALUATED" [ record_executable (); Stdlib.String.escaped label ]))

type sweep_owner =
  | Ci_step of { workflow : string; step : string; alias : string }
  | Ci_job of { workflow : string; job : string; os : string; target : string; alias : string }
  | Plain_run of { alias : string; forcing : string }

let sweep_owner_field = function
  | Ci_step { workflow; step; alias } -> String.concat ~sep:":" [ "ci-step"; workflow; alias; step ]
  | Ci_job { workflow; job; os; target; alias } ->
      String.concat ~sep:":" [ "ci-job"; workflow; job; os; target; alias ]
  | Plain_run { alias; forcing } -> String.concat ~sep:":" [ "plain-run"; alias; forcing ]

(* Why [owner] cannot be written as a record field that reads back as itself, if it cannot. *)
let sweep_owner_problem owner =
  let has_control = String.exists ~f:(fun c -> Char.to_int c < 0x20 || Char.equal c '\x7f') in
  let components =
    match owner with
    | Ci_step { workflow; step; alias } ->
        [ ("workflow", workflow, false); ("alias", alias, false); ("step", step, true) ]
    | Ci_job { workflow; job; os; target; alias } ->
        [
          ("workflow", workflow, false);
          ("job", job, false);
          ("os", os, false);
          ("target", target, false);
          ("alias", alias, true);
        ]
    | Plain_run { alias; forcing } -> [ ("alias", alias, false); ("forcing", forcing, true) ]
  in
  List.find_map components ~f:(fun (what, value, last) ->
      if String.is_empty value then Some (Printf.sprintf "its %s is empty" what)
      else if has_control value then Some (Printf.sprintf "its %s holds a control character" what)
      else if String.mem value ':' && not last then
        Some
          (Printf.sprintf "its %s %S holds a colon, which the record's grammar splits on" what value)
      else None)

let sweep_owner_of_field field =
  let owner =
    match String.lsplit2 field ~on:':' with
    | Some ("ci-step", rest) -> (
        match String.lsplit2 rest ~on:':' with
        | Some (workflow, rest) -> (
            match String.lsplit2 rest ~on:':' with
            | Some (alias, step) -> Some (Ci_step { workflow; step; alias })
            | None -> None)
        | None -> None)
    | Some ("ci-job", rest) -> (
        match String.lsplit2 rest ~on:':' with
        | Some (workflow, rest) -> (
            match String.lsplit2 rest ~on:':' with
            | Some (job, rest) -> (
                match String.lsplit2 rest ~on:':' with
                | Some (os, rest) -> (
                    match String.lsplit2 rest ~on:':' with
                    | Some (target, alias) -> Some (Ci_job { workflow; job; os; target; alias })
                    | None -> None)
                | None -> None)
            | None -> None)
        | None -> None)
    | Some ("plain-run", rest) -> (
        match String.lsplit2 rest ~on:':' with
        | Some (alias, forcing) -> Some (Plain_run { alias; forcing })
        | None -> None)
    | _ -> None
  in
  Option.bind owner ~f:(fun owner ->
      Option.some_if (Option.is_none (sweep_owner_problem owner)) owner)

type skip_aggregation = [ `Backend | `Environment | `Outside_sweep of sweep_owner ]

let announce_skip ?(aggregation = (`Backend : skip_aggregation)) ~backend name =
  Stdio.eprintf "SKIPPED on %s (vacuous): %s\n%!" (one_line backend) (one_line name);
  (* A second, machine-oriented record gives cross-run consumers a stable test-leg identity without
     changing the human line above (the documented [grep SKIPPED] convention). The executable
     basename is stable across worktrees and machines; pairing it with the claim prevents equal
     labels in different tests from being conflated. [String.escaped] keeps each field on one TSV
     line even if a computed label contains a control character. *)
  let claim = [ record_executable (); Stdlib.String.escaped name ] in
  match aggregation with
  | `Backend -> emit_record "SKIP" ("backend" :: claim)
  | `Environment -> emit_record "SKIP" ("environment" :: claim)
  | `Outside_sweep owner -> (
      match sweep_owner_problem owner with
      | None -> emit_record "SKIP" (("outside-sweep" :: claim) @ [ sweep_owner_field owner ])
      | Some why ->
          fail
            (Printf.sprintf "the outside-sweep owner of skipped claim %S cannot be recorded: %s"
               (one_line name) why))

let skipped ?aggregation ~backend name =
  announce_skip ?aggregation ~backend name;
  announcing_skip := true;
  Exn.protect ~f:(fun () -> p name true) ~finally:(fun () -> announcing_skip := false)

(* The one place a hatched claim chooses between its check and its bypass, so every hatched form
   records and renders the same way: [evaluate] makes the claim where no hatch is taken. *)
let hatched ~unless label evaluate =
  let names hatches = String.concat ~sep:", " (List.map hatches ~f:(fun (name, _) -> name)) in
  let fields hatches =
    [ Stdlib.String.escaped (names hatches); record_executable (); Stdlib.String.escaped label ]
  in
  match List.filter unless ~f:snd with
  | _ when List.is_empty unless ->
      fail
        (Printf.sprintf
           "hatched claim %S declares no hatch: a claim with nothing to bypass is a plain `p`"
           (one_line label))
  | [] ->
      write_record (record_line "CHECKED" (fields unless));
      evaluate ()
  | taken ->
      Stdio.eprintf "BYPASSED (%s): %s\n%!" (one_line (names taken)) (one_line label);
      emit_record "BYPASS" (fields taken);
      announcing_skip := true;
      Exn.protect ~f:(fun () -> p label true) ~finally:(fun () -> announcing_skip := false)

let p_unless ?detail ~unless label b = hatched ~unless label (fun () -> p ?detail label b)

(* [evaluate], hatched where [unless] is given. *)
let maybe_hatched ?unless label evaluate =
  match unless with None -> evaluate () | Some unless -> hatched ~unless label evaluate

let measure name fields =
  emit_record "MEASURE"
    (record_executable () :: Stdlib.String.escaped name
    :: List.map fields ~f:(fun (key, value) ->
        Stdlib.String.escaped key ^ "=" ^ Stdlib.String.escaped value))

(* The one place a gate chooses between evaluating a claim and announcing its skip, so every gated
   form below skips the same way and nothing is evaluated on the closed side. *)
let gate ?aggregation ~when_ ~on label evaluate =
  if when_ then evaluate () else skipped ?aggregation ~backend:on label

let gated ?aggregation ?detail ?unless ~when_ ~on label b =
  gate ?aggregation ~when_ ~on label (fun () ->
      maybe_hatched ?unless label (fun () -> p ?detail label b))

let gated_all ?aggregation ?min ?unless ~when_ ~on label xs ~f =
  gate ?aggregation ~when_ ~on label (fun () ->
      maybe_hatched ?unless label (fun () -> p_all ?min label xs ~f))

let gated_alli ?aggregation ?min ?unless ~when_ ~on label xs ~f =
  gate ?aggregation ~when_ ~on label (fun () ->
      maybe_hatched ?unless label (fun () -> p_alli ?min label xs ~f))

let gated_exists ?aggregation ?min ?unless ~when_ ~on label xs ~f =
  gate ?aggregation ~when_ ~on label (fun () ->
      maybe_hatched ?unless label (fun () -> p_exists ?min label xs ~f))

let gated_all2 ?aggregation ?min ?unless ~when_ ~on label got want ~f =
  gate ?aggregation ~when_ ~on label (fun () ->
      maybe_hatched ?unless label (fun () -> p_all2 ?min label got want ~f))

let pass_fail ?detail label b =
  if b then (
    record_pass label;
    Stdio.printf "%s: PASS\n" (one_line label))
  else
    let detail = match detail with None -> "" | Some f -> " (" ^ one_line (f ()) ^ ")" in
    let row = Printf.sprintf "%s: FAIL%s" (one_line label) detail in
    record_failure label;
    (* Its stderr line is the row behind [FAIL: ], as every claim's is ([FAIL: <label>: false]):
       [tools/mutation-run.sh] lists a run's failed claims by that line's ending alone. *)
    Stdio.printf "%s\n" row;
    Stdio.eprintf "FAIL: %s\n" row

let pass_fail_all2 ?(min = 1) ?detail label got want ~f =
  match all2_outcome ~min label got want ~f with
  | All2_holds { failed = 0; _ } ->
      pass_fail ?detail label true;
      if population_selected label then
        report_population label ~population:(Array.length got) ~floor:min
  | All2_holds { failed; first } ->
      pass_fail ?detail label false;
      report_all2_failure label ~cells:(Array.length got) ~failed ~first
  | All2_short reason ->
      let detail =
        match detail with
        | None -> fun () -> reason
        | Some caller_detail -> fun () -> reason ^ "; " ^ caller_detail ()
      in
      pass_fail ~detail label false

let pass_fail_close ?(min = 1) ?what_ran ?difference_only label got want ~tol =
  match close_outcome ~min ?difference_only label ~tol got want with
  | Close_short reason -> pass_fail ~detail:(fun () -> reason) label false
  | Close_holds { differing = 0; _ } ->
      pass_fail label true;
      if population_selected label then
        report_population ?what_ran label ~population:(Array.length got) ~floor:min
  | Close_holds { differing; first; worst; magnitude; worst_tol } ->
      pass_fail label false;
      report_close_failure ?what_ran label got want ~differing ~first ~worst ~magnitude ~worst_tol

type leg_state = Leg_open | Leg_closed of { on : string; aggregation : skip_aggregation option }
type leg = leg_state Lazy.t

let leg ?aggregation ~when_ ~on () : leg =
  Lazy.from_val (if when_ then Leg_open else Leg_closed { on; aggregation })

let sub_leg ?aggregation (outer : leg) ~when_ ~on : leg =
  lazy
    (match Lazy.force outer with
    | Leg_closed _ as closed -> closed
    | Leg_open -> if Lazy.force when_ then Leg_open else Leg_closed { on; aggregation })

(* The entries of [now] that are not in [before], a suffix of it: the records a [make] added. *)
let fresh now ~before = List.take now (List.length now - List.length before)

let in_leg ~leg label make =
  match Lazy.force leg with
  | Leg_closed { on; aggregation } -> skipped ?aggregation ~backend:on label
  | Leg_open ->
      let passes = !passed_label_history and failures = !failed_names and rows = !boolean_rows in
      make label;
      let recorded =
        fresh !passed_label_history ~before:passes @ fresh !failed_names ~before:failures
      in
      let printed = fresh !boolean_rows ~before:rows in
      let only_label = function [ name ] -> String.equal name label | _ -> false in
      if not (only_label recorded && only_label printed) then
        let names names = String.concat ~sep:", " (List.rev_map names ~f:(Printf.sprintf "%S")) in
        fail
          (Printf.sprintf
             "leg claim %S: its evaluation must make exactly one claim under its own label, \
              printed as a `<label>: <bool>` row (claims recorded: [%s]; rows printed: [%s])"
             (one_line label) (names recorded) (names printed))

let in_legf ~leg fmt = Printf.ksprintf (fun label make -> in_leg ~leg label make) fmt

let case label f =
  match f () with
  | () -> ()
  | exception (Checks_failed as e) ->
      (* The teardown raises this out of an [exit] only, so the case it passes through is the one
         that called [exit]; the innermost case records it first. *)
      if Option.is_none !exited_in_case then exited_in_case := Some label;
      raise e
  | exception e ->
      let backtrace = Stdlib.Printexc.get_raw_backtrace () in
      (* [short_fail] puts the exception's text on the claim's one line, the line
         tools/mutation-run.sh reads; [verdict_teardown]'s golden pins it, and
         tools/test-mutation-run.sh replays it through the runner. *)
      let text = Stdlib.Printexc.to_string e in
      short_fail (label ^ ": the case ran to completion") ("raised " ^ text);
      if Stdlib.Printexc.raw_backtrace_length backtrace > 0 then (
        Stdlib.Printexc.print_raw_backtrace Stdlib.stderr backtrace;
        Stdlib.flush Stdlib.stderr)

let any_failed () = not (List.is_empty !failed_names)
let success_trailer_prefix = "OK: "

let success_trailer ?(blank_line = false) rows =
  if not (any_failed ()) then (
    if blank_line then Stdio.print_string "\n";
    List.iter rows ~f:(fun row -> Stdio.printf "%s%s\n" success_trailer_prefix (one_line row)))

let exit_negative_control () =
  let failed = any_failed () in
  failed_names := [];
  Stdio.Out_channel.flush Stdio.stdout;
  Stdio.Out_channel.flush Stdio.stderr;
  Stdlib.exit (if failed then 1 else 0)

module Claims = struct
  let fail = fail
  let claim = claim
  let p = p
  let pf = pf
  let claimf = claimf
  let p_all = p_all
  let p_all2 = p_all2
  let pf_all2 = pf_all2
  let p_close = p_close
  let pf_close = pf_close
  let p_none = p_none
  let p_alli = p_alli
  let p_empty = p_empty
  let p_exists = p_exists
  let p_pairwise_distinct = p_pairwise_distinct
  let skipped = skipped
  let p_unless = p_unless
  let gated = gated
  let gated_all = gated_all
  let gated_alli = gated_alli
  let gated_exists = gated_exists
  let gated_all2 = gated_all2
  let pass_fail = pass_fail
  let pass_fail_all2 = pass_fail_all2
  let pass_fail_close = pass_fail_close
  let in_leg = in_leg
  let in_legf = in_legf
  let case = case
end

(* The teardown (gh-ocannl-1067). Every path out of the process runs [at_exit], so this is where a
   failed check turns into a nonzero status whatever the test's last line was. It must not do that
   by calling [exit] itself, which is what it used to do: the runtime runs [at_exit] BEFORE it
   prints an uncaught exception, so an [exit 1] from here ended the process before the exception was
   ever reported. A test whose later case raised showed its earlier [FAIL:] lines and nothing else,
   and every row after the raise silently never ran -- gh-ocannl-1016's negative control read such a
   run as "six rows failed, the rest passed". Nothing at this point can tell a normal end from an
   escaping exception, so the handler does not decide: it RAISES [Checks_failed], and the
   uncaught-exception handler below, which does see the exception, says what happened.

   At a normal end, or an explicit [exit], [Checks_failed] is the one uncaught exception, and the
   handler reports the failures and exits 1, as before. When an exception escapes the test, the
   runtime swallows the one raised from [at_exit] and hands the handler the ORIGINAL exception,
   which it reports as a run that stopped early and prints as the runtime would have, exiting with
   the runtime's status, 2.

   Raising out of [at_exit] skips the handlers registered before this module's, so the handler ends
   through [Stdlib.exit], which runs them, and [settling] keeps this teardown from raising again on
   that pass. Until then the teardown re-registers itself before it raises: an explicit [exit] now
   raises out of the call, and a test whose catch-all swallowed that would otherwise end on a
   consumed teardown and exit 0. *)
let settling = ref false

let rec teardown () =
  if any_failed () && not !settling then (
    Stdio.Out_channel.flush Stdio.stdout;
    Stdlib.at_exit teardown;
    raise Checks_failed)

(* How many failed checks the teardown line names, and the most of each name it keeps, in bytes.
   [teardown_line]'s doc comment in [verdict.mli] quotes these two numbers; update it if they
   move. *)
let teardown_names_shown = 3
let teardown_name_bytes = 60

(* [name] on one physical line ({!one_line}: a computed label can carry a newline, and the teardown
   must stay the LAST line, the one [tools/mutation-run.sh] and a truncated log read), cut to
   {!teardown_name_bytes}, at a character boundary of its UTF-8 so a cut never splits one, and
   marked as cut. *)
let shorten name =
  let name = one_line name in
  if String.length name <= teardown_name_bytes then name
  else
    let rec boundary i =
      if i > 0 && Char.to_int name.[i] land 0xC0 = 0x80 then boundary (i - 1) else i
    in
    String.prefix name (boundary teardown_name_bytes) ^ "..."

let teardown_line names =
  let n = List.length names in
  let shown, rest = List.split_n names teardown_names_shown in
  let quoted =
    String.concat ~sep:", " (List.map shown ~f:(fun name -> "\"" ^ shorten name ^ "\""))
  in
  let more = match List.length rest with 0 -> "" | k -> Printf.sprintf " and %d more" k in
  Printf.sprintf "FAILED: %d check%s did not hold: %s%s." n (if n = 1 then "" else "s") quoted more

let report_failures () =
  Stdio.Out_channel.flush Stdio.stdout;
  Stdio.eprintf "%s\n" (teardown_line (List.rev !failed_names));
  Stdio.Out_channel.flush Stdio.stderr

let () =
  Stdlib.Printexc.set_uncaught_exception_handler (fun exn backtrace ->
      match exn with
      | Checks_failed ->
          settling := true;
          report_failures ();
          Option.iter !exited_in_case ~f:(fun label ->
              Stdio.eprintf
                "STOPPED EARLY: an exit inside case %S ended the run, so no case after it ran\n%!"
                label);
          Stdlib.exit 1
      | _ when any_failed () ->
          settling := true;
          report_failures ();
          Stdio.eprintf
            "STOPPED EARLY: an uncaught exception ended the run, so no check after it ran:\n%!";
          Stdlib.Printexc.default_uncaught_exception_handler exn backtrace;
          Stdlib.exit 2
      | _ -> Stdlib.Printexc.default_uncaught_exception_handler exn backtrace);
  Stdlib.at_exit teardown
