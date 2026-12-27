(* gh-ocannl-669: [Autotune.tune]'s [?name] — naming parity with [Context.compile], and the
   calibration column that reads it.

   Two facts, each invisible before this parameter existed:

   - A comp carrying no [Assignments.Block_comment] — what [Context.compile ?name] exists for, and
   how [lib/parallel.ml] builds its broadcast and all-reduce routines — can be TUNED, not merely
   compiled. Without a name the search died at its first candidate's lowering with the
   [Invalid_argument] of [Assignments.get_name_exn], deep inside the search and saying nothing about
   names. [Autotune.model_default] and [Autotune.placement_surface], the other two drop-ins for
   [Context.compile] here, are pinned on the same nameless comp. - The [routine] column of the
   calibration rows (gh-ocannl-635) READS the name the compiles were given instead of deriving it a
   second time from the block comment. Pinned with a comp that has BOTH — a block comment saying one
   thing, a [~name] saying another — so a reading and a re-derivation disagree. That divergence was
   unreachable while nothing could pass a name, and would have been silent the day something could:
   every row naming the block comment while the kernels it measured, and their generated sources,
   carried the other name.

   The calibration file is pinned by the companion dune rule
   (--ocannl_autotune_calibration_file=autotune_routine_name.tsv) and truncated here at start, so
   reruns in the same _build directory stay self-contained. Timings never appear: only names. *)

open Base
open Ocannl.Operation.DSL_modules
module Asgns = Ir.Assignments
module Cal = Ir.Cost_model.Calibration
open Verdict.Claims

let approx_tol _ = 1e-4

(* Small, but wide enough that the preset candidates bind a hardware dimension and are therefore
   dispatched (and hence timed, and hence emit rows) on GPU backends too. *)
let dim = 64
let n = dim * dim

let () =
  let file = Utils.registered_text ~arg_name:"autotune_calibration_file" in
  assert (not (String.is_empty file));
  if Stdlib.Sys.file_exists file then Stdlib.Sys.remove file;
  let av = Array.init n ~f:(fun i -> Float.of_int (i % 13) *. 0.5) in
  let bv = Array.init n ~f:(fun i -> Float.of_int (i % 7) -. 3.) in
  let expected = Array.init n ~f:(fun i -> av.(i) +. bv.(i)) in

  (* --- The nameless comp: [Tensor.consume_forward_code] is what [Train.forward] wraps in a block
     comment, so taking it directly is exactly the shape a caller who names the routine at the
     compile site works with. --- *)
  let a = TDSL.ndarray av ~label:[ "gh669_a" ] ~output_dims:[ dim; dim ] () in
  let b = TDSL.ndarray bv ~label:[ "gh669_b" ] ~output_dims:[ dim; dim ] () in
  let%op c = a + b in
  let nameless =
    Tensor.consume_forward_code c
    |> Ir.Assignments.with_requests
         [ (c.Tensor.value, Ir.Tnode.Materialize); (c.Tensor.value, Ir.Tnode.Observe) ]
  in
  (* The precondition the whole test rests on: this comp has no name of its own. *)
  p "the comp carries no derivable name"
    (match Asgns.get_name_exn nameless.Asgns.asgns with
    | _ -> false
    | exception Invalid_argument _ -> true);

  let tuned_name = "gh669_nameless_tuned" in
  let ctx = Context.auto () in
  let treport = ref None in
  let ctx, routine =
    Autotune.tune ~name:tuned_name ~beam_width:1 ~rounds:0 ~repeats:1 ~cache_dir:""
      ~report:(fun r -> treport := Some r)
      ctx nameless Ir.Indexing.Empty
  in
  let ctx = Context.run ctx routine in
  p_close "tune ~name searches and runs a comp with no block comment"
    (Context.get_values ctx c.Tensor.value)
    expected ~tol:approx_tol;
  p "the tuned routine carries the name the search was given"
    (String.equal routine.Context.name tuned_name);

  let md_name = "gh669_nameless_model_default" in
  let mctx = Context.auto () in
  let mctx, mroutine = Autotune.model_default ~name:md_name mctx nameless Ir.Indexing.Empty in
  let mctx = Context.run mctx mroutine in
  p_close "model_default ~name compiles and runs the same comp"
    (Context.get_values mctx c.Tensor.value)
    expected ~tol:approx_tol;
  p "model_default's routine carries the name it was given"
    (String.equal mroutine.Context.name md_name);

  (* Analyze-only, so this pins the naming of the hermetic lowerings alone — the half of
     [Train.tune_placements] that is not a compile. *)
  let sctx = Context.auto () in
  p "placement_surface ~name reads a nameless comp's decision surface"
    (match
       Autotune.placement_surface ~name:"gh669_nameless_surface" sctx nameless Ir.Indexing.Empty
     with
    | _ -> true
    | exception Invalid_argument _ -> false);

  (* --- The bookkeeping half: a comp that DOES carry a name, tuned under a different one. --- *)
  let a2 = TDSL.ndarray av ~label:[ "gh669_a2" ] ~output_dims:[ dim; dim ] () in
  let b2 = TDSL.ndarray bv ~label:[ "gh669_b2" ] ~output_dims:[ dim; dim ] () in
  let%op e = a2 + b2 in
  let block_name = "gh669_block_comment_name" in
  let passed_name = "gh669_passed_name" in
  let block_named =
    let comp =
      Tensor.consume_forward_code e
      |> Ir.Assignments.with_requests
           [ (e.Tensor.value, Ir.Tnode.Materialize); (e.Tensor.value, Ir.Tnode.Observe) ]
    in
    { comp with Asgns.asgns = Asgns.Block_comment (block_name, comp.Asgns.asgns) }
  in
  p "the second comp does carry a derivable name"
    (String.equal (Asgns.get_name_exn block_named.Asgns.asgns) block_name);
  let ereport = ref None in
  let ectx = Context.auto () in
  let ectx, eroutine =
    Autotune.tune ~name:passed_name ~beam_width:1 ~rounds:0 ~repeats:1 ~cache_dir:""
      ~report:(fun r -> ereport := Some r)
      ectx block_named Ir.Indexing.Empty
  in
  let ectx = Context.run ectx eroutine in
  p "the overriding name wins over the block comment for the routine"
    (String.equal eroutine.Context.name passed_name);
  p_close "the overridingly named search still computes correct values"
    (Context.get_values ectx e.Tensor.value)
    expected ~tol:approx_tol;
  (* --- The derived half (gh-ocannl-1754): a search given no [~name] labels its rows with the name
     its compiles derive -- the autotuner's driver [program_name], the one place it reads the
     program's block comment. --- *)
  let a3 = TDSL.ndarray av ~label:[ "gh669_a3" ] ~output_dims:[ dim; dim ] () in
  let b3 = TDSL.ndarray bv ~label:[ "gh669_b3" ] ~output_dims:[ dim; dim ] () in
  let%op f = a3 + b3 in
  let derived_name = "gh1754_derived_name" in
  let derived =
    let comp =
      Tensor.consume_forward_code f
      |> Ir.Assignments.with_requests [ (f.Tensor.value, Ir.Tnode.Materialize) ]
    in
    { comp with Asgns.asgns = Asgns.Block_comment (derived_name, comp.Asgns.asgns) }
  in
  let dreport = ref None in
  let dctx = Context.auto () in
  let _dctx, droutine =
    Autotune.tune ~beam_width:1 ~rounds:0 ~repeats:1 ~cache_dir:""
      ~report:(fun r -> dreport := Some r)
      dctx derived Ir.Indexing.Empty
  in
  p "a search given no name ships a routine named by its block comment"
    (String.equal droutine.Context.name derived_name);
  let r = Option.value_exn ~here:[%here] !ereport in
  let tr = Option.value_exn ~here:[%here] !treport in
  let dr = Option.value_exn ~here:[%here] !dreport in

  (* --- The rows both searches appended. --- *)
  let rows =
    if Stdlib.Sys.file_exists file then
      List.filter_map (Stdio.In_channel.read_lines file) ~f:Cal.of_line
    else []
  in
  let admitted_rows = List.filter rows ~f:Cal.is_admitted in
  let refused_rows = List.filter rows ~f:(Fn.non Cal.is_admitted) in
  let named subset name = List.filter subset ~f:(fun row -> String.equal row.Cal.routine name) in
  let contributed subset name = not (List.is_empty (named subset name)) in
  let searches = [ (tuned_name, tr); (passed_name, r); (derived_name, dr) ] in
  List.iter searches ~f:(fun (name, rep) ->
      Stdio.eprintf
        "%s (not part of the golden): %d candidate(s) timed, %d timing(s) refused, %d candidate(s) \
         failed, %d admitted row(s), %d refused row(s)\n"
        name rep.Autotune.candidates_timed rep.Autotune.timings_contended
        rep.Autotune.candidates_failed
        (List.length (named admitted_rows name))
        (List.length (named refused_rows name)));
  (* WHICH candidates a search timed is host-dependent (gh-ocannl-892): a timing window that is
     mostly host stalls is refused ([Autotune.admitted_timing_ms]), emitting a refused calibration
     row (gh-ocannl-2523) rather than an admitted one, and processes sharing one GPU can refuse
     whole searches this small. So the claims below pin the RELATIONSHIP between the report and the
     rows, which load moves on both sides at once: a search contributed admitted rows exactly when
     it timed a candidate, refused rows exactly when it had refusals, and a search with no admitted
     rows must show the refusals that emptied it. *)
  p_all "a search contributed rows exactly when it timed a candidate" searches
    ~f:(fun (name, rep) ->
      Bool.equal (contributed admitted_rows name) (rep.Autotune.candidates_timed > 0));
  p_all "a search contributed refused rows matching its refused timings" searches
    ~f:(fun (name, rep) -> List.length (named refused_rows name) = rep.Autotune.timings_contended);
  p_all "a search with no rows was refused its timings, not silently lost" searches
    ~f:(fun (name, rep) -> contributed admitted_rows name || rep.Autotune.timings_contended > 0);
  (* The discriminating claim: re-deriving the column would have named the block comment here. Every
     row that exists (admitted or refused) names one of the searches by the name it was given. *)
  p "no calibration row names the block comment the search overrode"
    (not (contributed rows block_name));
  p "every calibration row names one of the searches by the name it was given"
    (List.length rows
    = List.sum (module Int) searches ~f:(fun (name, _) -> List.length (named rows name)))
