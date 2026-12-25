(* Exercise bench_rank_site's listing and tune-only paths for the same wgrad. Read only the seed and
   search records on stdout and gate and plan census on stderr. The winner and the timings need not
   agree across runs. *)
open Base
open Verdict.Claims

let backend = Utils.get_global_arg ~arg_name:"backend" ~default:"cc"

type output = {
  ok : bool;
  seed : string option;
  searched : bool;
  gates : string list;
  plans : string list;
}

let run ~tune =
  let env =
    Fresh_process.strip_env_vars
      ~names:[ "BENCH_SITE"; "BENCH_SITE_DIMS"; "BENCH_TUNE"; "BENCH_PICK" ]
      (Unix.environment ())
    |> Array.append
         [|
           "BENCH_SITE=wgrad";
           "BENCH_SITE_DIMS=1,64,64,64";
           "BENCH_PICK=0";
           ("BENCH_TUNE=" ^ if tune then "1" else "0");
         |]
  in
  let status, out, err =
    Fresh_process.run ~env
      ~exe:(Sys.get_argv ()).(1)
      [
        "--ocannl_backend=" ^ backend;
        "--ocannl_gpu_default_sketch_min_reduction=1";
        "--ocannl_automatic_gpu_schedule=true";
        "--ocannl_schedule_fission=true";
        "--ocannl_autotune_log_seeding=true";
        "--ocannl_autotune_pin_dir=";
        "--ocannl_autotune_budget_seconds=0.1";
        "--ocannl_autotune_repeats=1";
      ]
  in
  Fresh_process.report
    ~label:(if tune then "tune (not part of the golden)" else "listing (not part of the golden)")
    (status, out, err);
  let records text prefix =
    String.split_lines text |> List.filter_map ~f:(String.chop_prefix ~prefix)
  in
  let seed =
    match records out "rank-site: seed " with
    | [ line ] -> Stdlib.Scanf.sscanf_opt line "site=wgrad seeded_label=%S%!" Fn.id
    | _ -> None
  in
  let census kind = records err (Autotune.seeding_census_prefix ^ " " ^ kind ^ " ") in
  let searched =
    List.exists (records out "rank-site: tune site=wgrad outcome=") ~f:(fun line ->
        String.is_prefix line ~prefix:"searched")
  in
  {
    ok = Poly.equal status (Unix.WEXITED 0);
    seed;
    searched;
    gates = census "gate";
    plans = census "plan";
  }

let seeded label =
  Stdlib.Scanf.sscanf_opt label "F_seeded[%d segs, %d seeded, %d sunk, %d split, plan %8[0-9a-f]]%!"
    (fun _ count _ _ digest -> count > 0 && String.length digest = 8)
  |> Option.value ~default:false

let () =
  let facts = Context.backend_facts_of_name backend in
  let leg = Verdict.leg ~when_:facts.seeds_untuned_default ~on:backend () in
  let listing = lazy (run ~tune:false) and tuned = lazy (run ~tune:true) in
  in_leg ~leg "the listing names a seeded wgrad plan with its digest" (fun label ->
      let listing = Lazy.force listing in
      p label
        (listing.ok && (not listing.searched)
        && List.equal String.equal listing.gates [ "min_reduction=1" ]
        && Option.exists listing.seed ~f:(fun plan ->
            seeded plan && List.equal String.equal listing.plans [ plan ])));
  in_leg ~leg
    "the tune-only search reports the listing's seed and exactly one matching gate and plan"
    (fun label ->
      let listing = Lazy.force listing and tuned = Lazy.force tuned in
      p label
        (tuned.ok && tuned.searched
        && Option.equal String.equal tuned.seed listing.seed
        && List.equal String.equal tuned.gates listing.gates
        && List.equal String.equal tuned.plans listing.plans))
