(* The calibration-TSV schema round-trip and the envelope fitter (gh-ocannl-514 phase 0):
   [Ir.Cost_model.Calibration]. Pure string/arithmetic work — no backend, no config sensitivity.
   Floats destined for the output go through [to_line]'s %f formats and [report]'s
   [Ndarray.concise_float], both exponent-portable across platforms. *)

open Base
open Ocannl.Operation.DSL_modules
module Cal = Ir.Cost_model.Calibration

let row ~backend ~digest ?(routine = "") ~label ~measured_ms ~model_ms ~kernels ~flops ~bytes
    ?(flops_approx = false) ?(bytes_approx = false) ?(opaque = false) ?(admission = Cal.Admitted)
    ?(settle = Some Cal.Measured_batch) () =
  {
    Cal.backend;
    digest;
    routine;
    label;
    measured_ms;
    model_ms;
    kernels;
    flops;
    bytes;
    flops_approx;
    bytes_approx;
    opaque;
    admission;
    settle;
  }

let () =
  let rows =
    [
      (* Bandwidth-bound copy: zero flops, so it must not constrain the compute leg. Recorded before
         any envelope constants were set: empty model column. Measured time is floored at the 6th
         decimal on serialization (never rounded up), so the sub-ns tail vanishes. *)
      row ~backend:"cc" ~digest:"aaaaaaaa/11111111" ~routine:"stream_copy" ~label:"copy_preset"
        ~measured_ms:(Some 2.0000004999) ~model_ms:None ~kernels:1 ~flops:0 ~bytes:16_000_000 ();
      (* Compute-bound matmul whose recorded bound exceeds its measured time: a violation row — the
         envelope in force at recording time understated the machine. *)
      row ~backend:"cc" ~digest:"bbbbbbbb/22222222" ~routine:"matmul_fwd" ~label:"matmul bs=64"
        ~measured_ms:(Some 4.0) ~model_ms:(Some 5.0) ~kernels:1 ~flops:2_000_000_000
        ~bytes:3_000_000 ();
      (* Approx-flops row (guards-taken over-counting): its fake 100x compute throughput must not
         drive the compute leg, and its recorded model > measured exceedance must not count as a
         bound violation (possible over-count, not an understated envelope). Exactness is per leg:
         the exact bytes count still feeds the memory leg — with the highest achieved bandwidth
         here, this row must become the memory-leg binding row. *)
      row ~backend:"cc" ~digest:"eeeeeeee/55555555" ~routine:"conv_fwd" ~label:"masked fringe"
        ~measured_ms:(Some 1.0) ~model_ms:(Some 2.5) ~kernels:1 ~flops:50_000_000_000
        ~bytes:9_000_000 ~flops_approx:true ();
      (* Opaque row: excluded from the fit (its counts may under-estimate), still counted. *)
      row ~backend:"cc" ~digest:"cccccccc/33333333" ~routine:"staged_gemm" ~label:"staged"
        ~measured_ms:(Some 1.0) ~model_ms:None ~kernels:1 ~flops:1_000_000 ~bytes:1_000_000
        ~opaque:true ();
      (* Refused rows (gh-ocannl-2523): carry empty measured_ms and admission/settle status; must
         round-trip through the schema and stay completely excluded from [Cal.fit] — including
         [fit_rows], [fit_opaque], [fit_violations], and the per-backend list. *)
      row ~backend:"cc" ~digest:"12345678/87654321" ~routine:"matmul_fwd" ~label:"F_seeded[refused]"
        ~measured_ms:None ~model_ms:(Some 100.0) ~kernels:1 ~flops:99_000_000_000 ~bytes:99_000_000
        ~admission:Cal.Refused_unbatched ~settle:(Some Cal.Cap_unresolved) ();
      row ~backend:"refused_only" ~digest:"abababab/cdcdcdcd" ~routine:"only_refused"
        ~label:"baseline" ~measured_ms:None ~model_ms:None ~kernels:1 ~flops:1_000_000
        ~bytes:1_000_000 ~opaque:true ~admission:Cal.Refused_contended
        ~settle:(Some Cal.Measured_batch) ();
      (* Second backend, multi-kernel aggregate row: fits are grouped per backend. With both legs
         binding on this single row, each leg's necessary maximum alone equals the measured time, so
         the aggregate sufficient condition (flops/pf + bytes/pb <= t) forces fission slack 2 — the
         recomputed per-kernel-summed bound then respects the row. *)
      row ~backend:"toy" ~digest:"dddddddd/44444444" ~routine:"mlp_step" ~label:"fissioned fused"
        ~measured_ms:(Some 10.0) ~model_ms:(Some 9.0) ~kernels:3 ~flops:5_000_000 ~bytes:400_000_000
        ();
    ]
  in
  let lines = List.map rows ~f:Cal.to_line in
  Stdio.printf "emitted TSV (tabs shown as ' | '):\n";
  List.iter lines ~f:(fun l ->
      Stdio.printf "  %s\n" (String.substr_replace_all l ~pattern:"\t" ~with_:" | "));
  let parsed = List.filter_map lines ~f:Cal.of_line in
  Stdio.printf "\n";
  Verdict.pf "round-trip: %d/%d rows parsed back, re-emission identical" (List.length parsed)
    (List.length lines)
    (List.equal String.equal lines (List.map parsed ~f:Cal.to_line));
  Verdict.p "admitted vs refused classification matches row admission"
    (List.count parsed ~f:Cal.is_admitted = 5 && List.count parsed ~f:(Fn.non Cal.is_admitted) = 2);
  (* Unparseable numbers, unknown admissions, and inconsistent measured_ms/settle cells are rejected
     across all accepted column counts. *)
  let bad =
    [
      "cc\tonly\tthree";
      "cc\td\tl\tnot_a_number\t\t1\t0\t0\tfalse\tfalse\tfalse";
      "cc\td\tl\t1.0\t\t1\t0\t0\tfalse\tfalse\tmaybe";
      "cc\td\tr\tl\t\t\t1\t0\t0\tfalse\tfalse\tfalse\tadmitted\tmeasured_batch";
      "cc\td\tr\tl\t1.0\t\t1\t0\t0\tfalse\tfalse\tfalse\trefused_unbatched\tcap_unresolved";
      "cc\td\tr\tl\t\t\t1\t0\t0\tfalse\tfalse\tfalse\trefused_unbatched\t";
      "cc\td\tr\tl\t\t\t1\t0\t0\tfalse\tfalse\tfalse\tbogus_admission\tmeasured_batch";
      "cc\td\tr\tl\tnan\t\t1\t0\t0\tfalse\tfalse\tfalse\tadmitted\tmeasured_batch";
    ]
  in
  List.iter bad ~f:(fun l ->
      Verdict.p (Printf.sprintf "malformed %S rejected" l) (Option.is_none (Cal.of_line l)));
  (* Rows from before the admission/settle columns (legacy 12-column, pre-gh-ocannl-2523) and from
     before the routine column (legacy 11-column, pre-gh-ocannl-635) keep fitting: they parse as
     admitted with an empty settle, and re-emit cleanly into the 14-column schema. *)
  let legacy12 =
    Cal.of_line
      "cc\t77777777/88888888\tlegacy_rt\tlegacy12_preset\t5.000000\t\t1\t0\t10000000\tfalse\tfalse\tfalse"
  in
  Verdict.p "legacy 12-column row parses as admitted with empty settle"
    (Option.exists legacy12 ~f:(fun r ->
         Cal.is_admitted r
         && String.equal r.Cal.routine "legacy_rt"
         && Option.is_none r.Cal.settle
         && Option.is_some (Cal.of_line (Cal.to_line r))));
  let legacy =
    Cal.of_line
      "cc\tffffffff/66666666\tlegacy_preset\t3.000000\t\t1\t0\t12000000\tfalse\tfalse\tfalse"
  in
  Verdict.p "legacy 11-column row parses" (Option.is_some legacy);
  Option.iter legacy ~f:(fun r ->
      Stdio.printf "\nlegacy row re-emitted in the current schema:\n  %s\n"
        (String.substr_replace_all (Cal.to_line r) ~pattern:"\t" ~with_:" | ");
      Verdict.p "legacy row carries no routine" (String.is_empty r.Cal.routine);
      Verdict.p "legacy 11-column row parses as admitted with empty settle"
        (Cal.is_admitted r && Option.is_none r.Cal.settle
        && Option.is_some (Cal.of_line (Cal.to_line r)));
      Verdict.p "an unnamed row names itself by its label alone"
        (String.equal (Cal.row_name r) "legacy_preset"));
  (* A tab in a name would otherwise split its row into fragments no reader can parse: the cell
     loses the tab, the row survives. *)
  let tabbed =
    row ~backend:"cc" ~digest:"99999999/99999999" ~routine:"odd\tname" ~label:"pre\nset"
      ~measured_ms:(Some 1.0) ~model_ms:None ~kernels:1 ~flops:0 ~bytes:1_000 ()
  in
  Verdict.p "tabs and newlines in names do not split the row"
    (match Cal.of_line (Cal.to_line tabbed) with
    | Some r -> String.equal (Cal.row_name r) "odd name/pre set"
    | None -> false);
  (* An overflowed diagnostic model_ms (e.g. from a tiny peak override) must not discard an
     otherwise valid admitted measurement needed to refit the envelope. *)
  let inf_model =
    Cal.of_line
      "cc\t88888888/77777777\toverflow_rt\toverflow_cand\t2.000000\tinf\t1\t0\t1000000\tfalse\tfalse\tfalse\tadmitted\tmeasured_batch"
  in
  Verdict.p "admitted row with inf diagnostic model_ms still parses"
    (Option.exists inf_model ~f:(fun r ->
         Cal.is_admitted r && Option.exists r.Cal.model_ms ~f:Float.is_inf));
  let for_fit = parsed @ Option.to_list legacy in
  Stdio.printf "\nfits:\n";
  List.iter (Cal.fit for_fit) ~f:(fun f ->
      Stdio.printf "%s" (Cal.report f);
      Stdio.printf
        "(timed %d, opaque %d, approx-flops %d, approx-bytes %d, multi-kernel %d, violations %d)\n\n"
        f.Cal.fit_rows f.Cal.fit_opaque f.Cal.fit_flops_approx f.Cal.fit_bytes_approx
        f.Cal.fit_multi_kernel f.Cal.fit_violations);
  (* CLI handling of '#' comment lines vs genuinely malformed rows in tools/fit_envelope.exe. *)
  let fit_exe =
    match Sys.get_argv () with
    | [| _; exe |] -> exe
    | _ -> failwith "envelope_fitting: expected path to tools/fit_envelope.exe"
  in
  let with_tsv lines f =
    let path = Stdlib.Filename.temp_file "ocannl-fit-envelope-" ".tsv" in
    Exn.protect
      ~finally:(fun () -> try Unix.unlink path with Unix.Unix_error _ -> ())
      ~f:(fun () ->
        Stdio.Out_channel.write_lines path lines;
        f path)
  in
  let has_skipped_warning stderr =
    String.is_substring ("\n" ^ stderr) ~substring:"\nfit_envelope: skipped"
  in
  let skipped_lines stderr =
    String.split_lines stderr |> List.filter ~f:(String.is_prefix ~prefix:"fit_envelope: skipped")
  in
  let valid_rows = List.take lines 2 in
  with_tsv
    ([
       "# calibration header comment";
       "  \t # indented comment";
       "#col1\tcol2\tcol3\tcol4\tcol5\tcol6\tcol7\tcol8\tcol9";
       "";
     ]
    @ valid_rows)
    (fun path ->
      let ((status, stdout, stderr) as res) = Fresh_process.run ~exe:fit_exe [ path ] in
      let ok =
        Poly.equal status (Unix.WEXITED 0)
        && String.is_substring stdout ~substring:"model_peak_flops="
        && String.is_substring stdout ~substring:"model_peak_memory_bandwidth="
        && not (has_skipped_warning stderr)
      in
      if not ok then Fresh_process.report ~label:"fit_envelope comments" res;
      Verdict.p
        "fit_envelope ignores # comment lines (leading, indented, and 9-tab header) with zero \
         malformed or legacy warnings"
        ok);
  with_tsv
    ([ "# ignored comment"; "not\ta\tvalid\trow" ] @ valid_rows)
    (fun path ->
      let ((status, _stdout, stderr) as res) = Fresh_process.run ~exe:fit_exe [ path ] in
      let ok =
        Poly.equal status (Unix.WEXITED 0)
        && List.equal String.equal (skipped_lines stderr)
             [ "fit_envelope: skipped 1 malformed line(s)" ]
      in
      if not ok then Fresh_process.report ~label:"fit_envelope malformed" res;
      Verdict.p "fit_envelope still counts genuinely malformed lines alongside # comments" ok;
      (* Argument refusals exit 64 (EX_USAGE, tools/usage_refusal.ml) so a driver can tell them from
         OCaml's 2 for an uncaught exception; an unreadable calibration file refuses cleanly with
         exit 1 and no backtrace. *)
      let refuses ~label ~exit ~contains args =
        let res = Fresh_process.run ~exe:fit_exe args in
        let ok = Fresh_process.matches ~stream:`Stderr ~exit ~contains res in
        if not ok then Fresh_process.report ~label res;
        ok
      in
      Verdict.p "fit_envelope refuses a missing file list with the usage line and exit 64"
        (refuses ~label:"fit_envelope no files" ~exit:64 ~contains:[ "usage: fit_envelope" ] []);
      Verdict.p "fit_envelope refuses --margin below 1.0 with exit 64"
        (refuses ~label:"fit_envelope margin" ~exit:64
           ~contains:[ "fit_envelope: --margin needs a float >= 1.0, got 0.5" ]
           [ "--margin=0.5"; path ]);
      let unreadable_path = path ^ ".absent" in
      let unreadable_res = Fresh_process.run ~exe:fit_exe [ unreadable_path ] in
      let _, _, unreadable_err = unreadable_res in
      let unreadable_ok =
        Fresh_process.matches ~stream:`Stderr ~exit:1
          ~contains:[ "fit_envelope: cannot read "; unreadable_path ]
          unreadable_res
        && (not (String.is_substring unreadable_err ~substring:"Fatal error"))
        && not (String.is_substring unreadable_err ~substring:"Raised at")
      in
      if not unreadable_ok then Fresh_process.report ~label:"fit_envelope unreadable" unreadable_res;
      Verdict.p "fit_envelope refuses an unreadable calibration file with exit 1 and no backtrace"
        unreadable_ok)
