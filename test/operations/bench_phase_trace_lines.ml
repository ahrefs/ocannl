(* gh-ocannl-3144: the [hip-phase:] lines [BENCH_PHASE_TRACE=1] prints ([Bench_phase_trace]), with
   no GPU.

   [format] prints every form of the line -- aligned, padded, declined and unavailable, each
   returned and raised -- from synthetic readings: the golden holds the fields and their order.

   [finals] is a scripted search (cc, [Fissioned_chain]'s small menu, staffed singles, every sketch
   entry costing the same, as [autotune_staffed_singles]' [ties finals]) whose driver reports a
   synthetic aligned reading for every timing call. The running composite was timed by a staffed
   single's window, under that single's label, and the playoff's first finals re-times it as an
   explicit composite: its line reads [visit=1] though it is the composite's second timing, and only
   the finals mark says so. The search's budget passes as that finals' last window starts, so the
   mark is also read off a call that raised.

   Labels carry schedule digests, so the search's lines go to stderr and claims alone to stdout. *)

open Base
open Verdict.Claims

let ids odds =
  Array.of_list_map odds ~f:(fun odd -> Unsigned.UInt32.of_int (if odd then 0x100 else 0))

let reading ids : Ir.Hip_timing_phase.probe_event =
  Ok { ids; padding = Ir.Hip_timing_phase.padding ids }

let aligned = reading (ids [ false; false; true; true ])

let () =
  Test_utils.set_binary_stdout ();
  let events =
    [
      aligned;
      reading (ids [ true; false; false; true ]);
      reading (ids [ false; true; false; true ]);
      Error "no \"probe\" kernel";
    ]
  in
  List.iteri events ~f:(fun i event ->
      List.iter
        [ (false, None, false); (true, Some "playoff", true) ]
        ~f:(fun (raised, stage, finals) ->
          Stdio.print_endline
            (Bench_phase_trace.line ~site:"wgrad" ~probe:(i + 1)
               { raised; label = "F_sketch[a, b]"; stage; visit = i + 2; finals }
               event)))

let () = Fissioned_chain.small_menu ()

let () =
  let lines = ref [] and spent = ref false in
  let is_finals = String.is_suffix ~suffix:" finals=true" in
  let module Probing_driver : module type of Autotune.Context_driver = struct
    include Scripted_search.Driver

    let align_timing_queue _ctx ~await:_ =
      if List.count !lines ~f:is_finals = 3 then spent := true;
      Some aligned
  end
  in
  let module Probing = Autotune.Make (Probing_driver) in
  let entry_ms = 3. and preset_ms = 50. in
  let measure (w : Scripted_search.window) =
    match String.chop_prefix w.label ~prefix:"F_sketch[" with
    | None -> 1000.
    | Some _ ->
        let entries = String.count w.label ~f:(Char.equal '@') in
        (entry_ms *. Float.of_int entries) +. (preset_ms *. Float.of_int (2 - entries))
  in
  let o =
    Bench_phase_trace.observe ~site:"chain"
      ~emit:(fun line -> lines := line :: !lines)
      (fun () ->
        Autotune.Seam.with_value Autotune.budget_elapsed
          (fun _real -> if !spent then 1e9 else 0.)
          (fun () ->
            Scripted_search.search
              ~settings:[ ("autotune_staffed_singles", "true"); ("autotune_budget_seconds", "1e6") ]
              ~tune:Probing.tune ~log:false ~tag:"finals" ~measure (Fissioned_chain.chain ())))
  in
  let summary, calls =
    match !lines with summary :: calls -> (summary, List.rev calls) | [] -> ("", [])
  in
  Stdio.eprintf "finals (not part of the golden):\n%s\n%!"
    (String.concat_lines (calls @ [ summary ]));
  let finals, search = List.partition_tf calls ~f:is_finals in
  let labeled l line = String.is_substring line ~substring:(Printf.sprintf " label=%S " l) in
  let visits n = String.is_substring ~substring:(Printf.sprintf " visit=%d " n) in
  p "finals: one line for each window the search's finals timed, four of the playoff's first"
    (o.report.Autotune.fiss_sketch_playoff_finals_timed = 4
    && o.report.staffed_finals_timed = 0 && o.report.finals_timed = 0
    && List.length finals = 4);
  p_all "finals: every other line belongs to a candidate the search attempted" search
    ~f:(fun line -> List.exists o.attempts ~f:(fun l -> labeled l line));
  (* The label from the search's own record of its windows: a line that lost it does not match. *)
  let relabelled =
    List.filter o.measured ~f:(fun l ->
        Fissioned_chain.is_composite l && not (List.mem o.attempts l ~equal:String.equal))
  in
  p_all "finals: a contender under a label no candidate had is marked, at visit=1" relabelled
    ~f:(fun l -> List.exists finals ~f:(fun line -> labeled l line && visits 1 line));
  p_exists "finals: a contender that kept its label is marked too, at visit=2" finals
    ~f:(fun line -> visits 2 line && List.exists o.attempts ~f:(fun l -> labeled l line));
  p "finals: the window the budget stopped is marked on its raised call"
    (match List.last calls with
    | Some line -> is_finals line && String.is_substring line ~substring:" raised_label="
    | None -> false);
  p_all "finals: the stage is still the playoff's" finals
    ~f:(String.is_substring ~substring:" stage=playoff ");
  p "finals: the summary counts every line"
    (String.is_prefix summary
       ~prefix:(Printf.sprintf "hip-phase: summary site=chain probes=%d " (List.length calls)))
