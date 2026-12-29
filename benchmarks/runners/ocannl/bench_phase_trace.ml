(** The [hip-phase:] lines of [BENCH_PHASE_TRACE=1]: one per timing call that read, or could not
    read, the HIP timing queue's phase, and a summary.

    Boundary: a call the device needed no probe for prints no line, though it still counts as a
    visit of its label. Existing fields keep their names and order; a new one goes last. *)

open Base

type call = {
  raised : bool;  (** Whether the call raised rather than returned a reading. *)
  label : string;
  stage : string option;  (** The search stage, [None] outside a search. *)
  visit : int;  (** How many calls ran under [label] so far, this one included. *)
  finals : bool;  (** Whether the call re-timed a finals contender. *)
}

(** [line ~site ~probe call event]: [probe] numbers the readings, so an unavailable probe, which
    read nothing, does not print it. *)
let line ~site ~probe { raised; label; stage; visit; finals }
    (event : Ir.Hip_timing_phase.probe_event) =
  let raised_field = if raised then Printf.sprintf " raised_label=%S" label else "" in
  let identity =
    Printf.sprintf " label=%S stage=%s visit=%d finals=%b" label
      (Option.value stage ~default:"none")
      visit finals
  in
  match event with
  | Error reason ->
      Printf.sprintf "hip-phase: site=%s status=unavailable reason=%S%s%s" site reason raised_field
        identity
  | Ok { padding = Some 0; _ } ->
      Printf.sprintf "hip-phase: probe=%d site=%s status=aligned pad=0%s%s" probe site raised_field
        identity
  | Ok { padding = Some pad; _ } ->
      Printf.sprintf "hip-phase: probe=%d site=%s status=padded pad=%d%s%s" probe site pad
        raised_field identity
  | Ok { ids; padding = None } ->
      Printf.sprintf "hip-phase: probe=%d site=%s status=declined%s parity=%s ids=%s%s" probe site
        raised_field
        (Ir.Hip_timing_phase.parity_string ids)
        (Ir.Hip_timing_phase.ids_hex ids) identity

(** [observe ~site ~emit body] runs [body], passing [emit] the line of each of the domain's timing
    calls as it returns or raises, then, if [body] returned, the summary line. *)
let observe ~site ~emit body =
  let probes = ref 0 in
  let aligned = ref 0 in
  let padded = ref 0 in
  let declined = ref 0 in
  let unavailable = ref 0 in
  let pad_hist : (int, int) Hashtbl.t = Hashtbl.create (module Int) in
  (* Staffed and playoff pair finals can revisit a label within the same search stage. A finals can
     also re-time a contender under another label (one whose digest was not kept, or was admitted
     under an identical candidate's), and a changed label starts the count again: [finals], not
     [visit], tells a finals window from a search's. *)
  let visits = Hashtbl.create (module String) in
  let on_call ~raised ~label ~stage ~finals event =
    Hashtbl.incr visits label;
    Option.iter event ~f:(fun (event : Ir.Hip_timing_phase.probe_event) ->
        (match event with
        | Error _ -> Int.incr unavailable
        | Ok { padding; _ } -> (
            Int.incr probes;
            match padding with
            | Some 0 -> Int.incr aligned
            | Some pad ->
                Int.incr padded;
                Hashtbl.incr pad_hist pad
            | None -> Int.incr declined));
        let visit = Hashtbl.find_exn visits label in
        emit (line ~site ~probe:!probes { raised; label; stage; visit; finals } event))
  in
  let result =
    Autotune.with_timing_call_observer
      (fun (c : Autotune.timing_call) ->
        on_call ~raised:false
          ~label:(Option.value c.call_label ~default:"none")
          ~stage:c.decision.phase ~finals:c.finals c.timing_phase)
      (fun () ->
        Autotune.with_timing_call_raised_observer
          (fun (r : Autotune.timing_call_raised) ->
            on_call ~raised:true ~label:r.raised_label ~stage:r.raised_search_phase
              ~finals:r.raised_finals r.raised_timing_phase)
          body)
  in
  let pad_hist_str =
    Hashtbl.to_alist pad_hist
    |> List.sort ~compare:(fun (a, _) (b, _) -> Int.compare a b)
    |> List.map ~f:(fun (pad, cnt) -> Printf.sprintf "%d:%d" pad cnt)
    |> String.concat ~sep:","
  in
  emit
    (Printf.sprintf
       "hip-phase: summary site=%s probes=%d recognized=%d aligned=%d padded=%d declined=%d \
        unavailable=%d pad_hist=%s label=\"all\" stage=all"
       site !probes (!aligned + !padded) !aligned !padded !declined !unavailable
       (if String.is_empty pad_hist_str then "none" else pad_hist_str));
  result
