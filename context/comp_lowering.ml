open Base
open Ir
module Tn = Tnode
open Backend_intf

let _get_local_debug_runtime = Utils.get_local_debug_runtime

[%%global_debug_log_level 0]
[%%global_debug_log_level_from_env_var "OCANNL_LOG_LEVEL_COMP_LOWERING"]

let rewrite_target ~facts ~limits : Rewrites.target =
  {
    online_softmax_auto_block = limits.online_softmax_auto_block;
    winograd_order = (if binds_hardware_grid facts then Registers else Tile_scratch);
  }

let%track6_sexp lower_resolved_assignments ~(facts : backend_facts) ~limits ~accum_prec ?name
    bindings resolved =
  let asgns = Assignments.resolved_code resolved in
  (* The lineage state is a value: this compile's decisions extend it in the code returned, which
     carries them to the child context at link time, and reach neither the incoming context nor its
     sibling compiles (docs/design/context-scoped-memory-modes.md). *)
  let name : string =
    Option.value_or_thunk name ~default:(fun () -> Assignments.get_name_exn asgns)
  in
  let unoptim_ll_source = Utils.output_to_build_file ~suffix:"-unoptimized" ~extension:".ll" name in
  let ll_source = Utils.output_to_build_file ~extension:".ll" name in
  let cd_source = Utils.output_to_build_file ~extension:".cd" name in
  ( name,
    Assignments.lower_resolved ~rewrite_target:(rewrite_target ~facts ~limits)
      ~blends_value_selects:(Backend_intf.charges_select_arm_union facts)
      ~accum_prec ~unoptim_ll_source ~ll_source ~cd_source ~name (Indexing.bound_symbols bindings)
      resolved )

let lower_assignments ~facts ~limits ~accum_prec ctx ?name bindings code =
  lower_resolved_assignments ~facts ~limits ~accum_prec ?name bindings
    (Assignments.resolve_slices ctx code)

(* What [comp] asks of the context its routine is linked on, read off the program alone
   ([Raise_backend.compile_lowered] narrows it once placements are settled). [from_prior_context] is
   an assignments-layer promise, so an empty program promises nothing. *)
let prior_demand (comp : Assignments.comp) : prior_demand option =
  match comp.asgns with
  | Assignments.Noop -> None
  | asgns ->
      Some
        {
          pd_named = Assignments.context_candidates asgns;
          pd_embedded = comp.embedded_nodes;
          pd_mentioned = Assignments.collect_mentioned asgns;
        }

(* The first compile stage, on the frontend's side of the backend interface: a program in, a
   lowering out, for [Backend.compile_lowered]. *)
let lower_resolved (module B : Backend) resolved ?name bindings (comp : Assignments.comp) : lowering
    =
  let lw_name, lw_lowered =
    Compile_cost.time_lower (fun () ->
        lower_resolved_assignments
          ~facts:(Backend_intf.effective_facts B.backend_facts)
          ~limits:(B.hardware_limits ()) ~accum_prec:(B.codegen_capabilities ()).accum_prec ?name
          bindings resolved)
  in
  {
    lw_name;
    lw_bindings = bindings;
    lw_lowered;
    lw_demand = prior_demand comp;
    lw_as_written = false;
  }

let lower backend optim_ctx ?name bindings (comp : Assignments.comp) =
  lower_resolved backend (Assignments.resolve_comp optim_ctx comp) ?name bindings comp
