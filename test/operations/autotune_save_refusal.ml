(* gh-ocannl-2646: lowering checks binder uniqueness on entry to optimization. Duplicate an
   idempotent store after that check, where a driver hands the search its base. Both sibling loops
   are parallelizable, so the CPU preset names their shared binder. *)
open Base
open Ocannl
open Ocannl.Operation.DSL_modules
open Verdict.Claims

module Driver = struct
  include Autotune.Context_driver

  let base = ref None

  let lowered lowering =
    let opt = Context.lowered lowering in
    base := Some opt;
    { opt with llc = Seq (opt.llc, opt.llc) }
end

module Search = Autotune.Make (Driver)

let () =
  p "strict failure classification is on"
    (Utils.registered_flag ~arg_name:"strict_failure_classification");
  let values = Array.init 32 ~f:(fun i -> Float.of_int (i + 1)) in
  let x = TDSL.ndarray values ~label:[ "x" ] ~output_dims:[ 32 ] () in
  let%op y = x + x in
  let report = ref None in
  (* The untimed fallback computes the same sums, so require a timed winner even on a busy host. *)
  let measure (w : Scripted_search.window) = if String.equal w.label "baseline" then 1. else 2. in
  let (ctx, routine), _ =
    Scripted_search.scripted ~measure (fun () ->
        Search.tune ~name:"save_refusal" ~search:true ~rounds:0 ~repeats:1
          ~report:(fun r -> report := Some r)
          (Context.cpu ()) (Train.forward y) Ir.Indexing.Empty)
  in
  let r = Option.value_exn ~here:[%here] !report in
  let opt = Option.value_exn ~here:[%here] !Driver.base in
  let site = List.hd_exn (Ll_test.loop_sites opt.llc) in
  let binder = Ir.Indexing.symbol_ident site.ls_index in
  p_exists "the search counts a save refusal naming the shared loop symbol" r.declines
    ~f:(fun (d : Autotune.decline_summary) ->
      match d.key with
      | Ir.Schedule_outcome.Illegal_schedule_key "Schedule_cache.to_saved" ->
          d.count > 0 && List.exists d.sample_details ~f:(String.is_substring ~substring:binder)
      | _ -> false);
  p "the search timed and crowned the surviving baseline"
    (match r.outcome with
    | Autotune.Searched -> r.candidates_timed > 0 && String.equal r.best_label "baseline"
    | _ -> false);
  let ctx = Context.run ctx routine in
  p_close "the surviving routine computes the sum"
    (Context.get_values ctx y.Tensor.value)
    (Array.map values ~f:(fun v -> v +. v))
    ~tol:(fun _ -> 0.);
  let absent = (Ll_test.node_factory ~first_id:9503 ~dims:[||] ()) "absent" in
  let op, _ = Ir.Schedule.expand_zero ~tn:absent in
  p "segment saving refuses a missing node by name"
    (match Ir.Schedule_cache.save_segments [ (`Normal, 1) ] [ (`Normal, opt, [ op ], opt) ] with
    | Error (Ir.Schedule_outcome.Illegal_schedule { check = "Schedule_cache.to_saved"; detail }) ->
        String.is_substring detail
          ~substring:
            (Stdlib.Format.asprintf "%a" Ir.Tnode.Debug_name.pp (Ir.Tnode.debug_name absent))
    | _ -> false)
