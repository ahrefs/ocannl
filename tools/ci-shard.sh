#!/usr/bin/env bash
# Which dune targets does one shard of one of CI's sharded ubuntu suites build?
# Two suites are sharded: `main` (the default) and `train`.
#
# `main` is `dune build @default @runtest @bin-smoke` (SUITE_ALIASES below,
# the same three ci.yml's unsharded legs name). On the 4-vCPU ubuntu runner it
# ran 13-26min in that one step, three quarters of it executing
# test/operations: that one directory holds ~320 of the repository's ~420
# per-test aliases, so a split by directory cannot balance. The shards are cut
# INSIDE it instead, from units dune itself lists:
#
#   - every `runtest-<name>` alias of test/operations, one unit each, built
#     non-recursively (`@@`), so a same-named alias in a subdirectory is not
#     dragged along. Dune generates one per `(test)` stanza and per inline-test
#     library; a rule-based test carries a hand-written one that the
#     directory's `runtest` aggregates (env_var_deps enforces both halves), so
#     together they are that directory's `runtest`. Its share of `default`
#     (its `all`, below) is left out -- it would run every test there -- and
#     needs no unit of its own: every test output and the executable behind
#     it is already a dependency of some test's alias. What is not is an
#     executable no `runtest-<name>` is named after (the `@slow` tests' and
#     a few helpers): `@rest` links those by name, from `dune show targets`.
#   - one `@rest` unit: each suite alias, non-recursively, in every OTHER
#     directory holding a tracked dune file -- whatever `dune show aliases`
#     says that directory defines. A new directory joins it the day it lands.
#     `default` is the exception: no dune file here defines it, and dune's
#     implicit one is `(alias_rec all)` -- RECURSIVE even as `@@dir/default`,
#     so `@@./default` alone would build the whole tree's `all`, which runs
#     every `(test)` (its stdout capture is a file target). Its per-directory
#     share is `@@dir/all`. A dune file that defines `default` itself breaks
#     that equation, so the script refuses one.
#
# `train` is `dune build @train`, the training-integration tier
# (test/training/dune says what it is). Its units are the members of every
# directory's `(alias (name train) (deps ...))` aggregate, one `@@dir/train-<name>`
# each -- read from the tracked dune files themselves, as S-expressions, since
# the aggregate is exactly what `@train` builds there and needs no dune to
# read: ci.yml and test/operations/ci_matrix.sh both run it where no toolchain
# is installed. The members serialize on the `ocannl_training_test` lock, so a
# shard's run time is the SUM of its members' and the deal below is what
# balances it. The reader refuses (exit 2) whatever would make its member list
# differ from what `@train` builds: an aggregate dep that is not `(alias
# train-<name>)` of an alias the same file defines, an aggregate with a field
# beyond name/deps/package, a rule attached to `train` directly, a
# comment form or an include it does not read.
#
# The units are dealt to N shards longest-first onto the least-loaded shard
# (LPT), by the suite's weight table below. Weights are needed, not a nicety: the
# costs are heavy-tailed (three tests carried a third of test/operations'
# CPU), and an unweighted round-robin by name measured 63/37 between two
# shards where LPT measures 50/50. A unit the table does not list weighs
# DEFAULT_WEIGHT. Stale entries degrade only the balance, never the
# coverage, so they warn rather than fail; refresh WEIGHTS from a CI run with
# `merge-weights` (below), and TRAIN_WEIGHTS as its comment says.
#
# Usage:
#   tools/ci-shard.sh targets K/N [SUITE]  # shard K's dune targets, one per line
#   tools/ci-shard.sh plan N [SUITE]       # each shard's units and estimated load
#   tools/ci-shard.sh aliases              # the aliases the `main` suite shards
#   tools/ci-shard.sh weigh [--wall] TRACE # per-unit CPU (wall-clock) seconds from a dune trace
#   tools/ci-shard.sh merge-weights [--wall] [LOG...]
#                                          # a WEIGHTS (WALL_WEIGHTS) block from CI runs' logs, one per run
#   tools/ci-shard.sh cost LIST            # recorded CPU seconds of LIST's per-test aliases, summed
#   tools/ci-shard.sh check-gap JOBS_JSON # report a scheduled main build gap over 3 minutes
# SUITE is `main` (the default) or `train`.
#
# `cost LIST` reads a file of dune alias operands, one per line, and prints the sum of their
# WEIGHTS rounded up: what the merge build and `prepush` hold a list of tests to (gh-ocannl-3194).
# An alias weighs its table entry only as `@SPLIT_DIR/runtest-UNIT`; any other line, `@rest`'s
# members included, weighs DEFAULT_WEIGHT. It runs no dune and does not check that a line names
# an alias.
#
# `check-gap JOBS_JSON` reads a slurped GitHub Actions jobs response for one
# run attempt. Its allowlist is the ubuntu 5.5.x main jobs named K/N and their
# "Build the shard" step. It compares successful step durations in UTC seconds;
# queue time, runner start skew, other steps, partial reruns and other suites
# do not enter the comparison. A failed or cancelled build has no balance
# verdict. Missing, duplicate or unusable records refuse the comparison.
#
# For `main`, `targets` and `plan` run `dune show aliases` and `dune show targets` (as
# $OCANNL_TOOL_CI_SHARD_DUNE when set, a hook for tools/test-ci-shard.sh), from
# the repository root. Both print on STDERR and exit 0 even for a directory
# they do not know,
# so the listing is validated instead of trusted: an `Error` line, a missing
# directory block or a test/operations without its per-test aliases refuses
# (exit 2) rather than printing a shard that silently covers less -- or more:
# a shard that reaches a recursive alias runs the other shards' tests too.
# `train` runs no dune at all.
#
# `weigh` reads the trace of a full suite run --
#   dune build @default @runtest @bin-smoke --trace-file=TRACE
# -- (dune >= 3.24's canonical-S-expression trace; a fresh build directory, or
# cached rules record no process) and prints a replacement WEIGHTS block:
# CPU seconds per unit, plus `@rest` for every non-compiler process
# elsewhere. A process is credited by what dune ran it FOR -- its target, not
# its executable (gh-ocannl-1503): an alias action's target names its alias
# (`runtest-<name>` -> unit `<name>`), a rule's target file names its test
# (`<name>.exe.output`, `<name>.actual`, ... -> `<name>`). Keyed by executable,
# one program several aliases run was credited to one of them or to none
# (online_softmax.exe ran online_softmax_fp_licences for 143 s that its
# namesake was dealt; inline-test-runner and the cc_temp_ownership-<variant>
# family were dropped; sweep_harness_driver needed a hand mapping), so the
# deal balanced weights that were not the shards' work. A process the trace
# records no target for is placed by its directory and keeps its program's
# name. A rule output named after no unit (`backend-0-0.log.actual`, which
# runtest-micrograd_demo_logging diffs) keeps its stem here; `merge-weights`
# and `plan` credit it to the unit whose stanza in the split directory's dune
# file names it, and report loudly a key they cannot place. Keep the units
# above a few seconds; the rest weigh DEFAULT_WEIGHT anyway.
# It decodes only the fields it needs (SECURITY, above `weigh` below).
# CPU seconds -- the user and system time dune's rusage records for each
# process, its waited-for children (the C compiler a test runs) included --
# because they ADD UP: a shard runs at `-j 4` on a 4-vCPU runner whose cores
# its tests keep busy, so its dune step lasts about its units' CPU over 4.
# Wall-clock does not add up. A test's wall-clock is its CPU stretched by
# whatever shares the runner with it -- most between tests running OpenMP
# kernels, whose libgomp barrier spin is sized for their own threads, not the
# runner's (which is why ci.yml's build jobs now run with
# OMP_WAIT_POLICY=passive: gh-ocannl-1544 measured the spin at a third of
# the suite's CPU and up to 40% of a main shard's dune step). Dealt by
# wall-clock weights
# measured under one deal (gh-ocannl-1464's choice), the next deal predicted
# 60.5/60.5 min of slot time and ran 80.6 min on one shard while the other
# outlived the job's 45-minute timeout -- padded_conv_cache read 160 s by its
# weight and 394 s beside its new neighbours (gh-ocannl-1503). CPU moves too
# (spinning OpenMP threads burned it), but less, and within a run it adds up:
# master's deal measured 89.0 and 44.4 CPU-minutes over dune steps of 27.5 and
# 14.8 min. Check each new deal's run against `plan` all the same, and refresh
# from it: averaging runs of different deals averages out the neighbours.
# The one thing CPU hides is a single unit whose own wall-clock outlasts the
# rest of its shard, so `weigh --wall` measures wall-clock too, CI prints it
# as `ci-shard-wall` lines, and `plan` names each shard's longest unit by the
# WALL_WEIGHTS table they refresh. Neither table shows WHEN a unit starts,
# which its dependencies decide (dune hands out job slots first come, first
# served): sweep_harness ran as main 1/2's tail because a step before the
# build made the ambient gate's inputs late (gh-ocannl-1575, ci.yml's comment
# on that step). CPU is only meaningful measured on the runner's own
# processor, so measure it in CI.
#
# CI does it: each `main` shard
# job weighs its own build's trace (ci.yml's "Weigh the shard's units" step)
# and prints the table as `ci-shard-weight K/N UNIT SECONDS` lines, and
#   gh run view RUN --repo lukstafi/ocannl-staging --log >RUN.log
#   tools/ci-shard.sh merge-weights RUN1.log RUN2.log ...
# merges each run's shards, then averages the runs, into the replacement block
# (`merge_weights` says how). Average two runs or more when you have them:
# even CPU moves somewhat with the runner's load. `gh run view --log` answers only once
# the whole run has completed, and before that each shard job's log is
#   gh api --allow-escape-sequences repos/lukstafi/ocannl-staging/actions/jobs/JOB/logs
# (its compiler warnings carry terminal escapes, which gh otherwise withholds);
# concatenate one run's shard jobs into one LOG. Check the deal with `plan 3`
# (it warns about a weight that names no unit), and the next run's shard
# dune-step times with `tools/ci-times.sh`. Weigh only runs of the CURRENT
# code, and only runs whose `weigh` printed CPU seconds (before gh-ocannl-1503
# it printed wall-clock): a test's speed-up leaves its old weight dealing a
# phantom load (the autotune tests ran 2-3x faster after gh-ocannl-1340, and
# the table measured before it dealt one shard 2.3x the other's work while
# predicting them equal).

set -euo pipefail

SUITE_ALIASES="default runtest bin-smoke"
SPLIT_DIR=test/operations
DEFAULT_WEIGHT=1

# CPU seconds per unit from scheduled runs 51714901797 (two EPYC 7763) and
# 51888511609 (EPYC 7763 and Xeon 6975P-C), with OMP_WAIT_POLICY=passive.
# Dune 3.25 groups unnamed alias actions by executable. Both runs assigned
# sweep_remote and sweep_harness to the shard with the dominant driver cost.
# Apportion that 494s across those two aliases in their previous 104:78
# CPU ratio. Leave the other unresolved program names at the default.
# autotune_final_identity read 374 there. Its largest kernel has since shrunk (gh-ocannl-3194):
# 75 is that reading scaled by the test's CPU on rog-nv-linux, 104 s before and 20 s after.
WEIGHTS='
virtual_inliner_oracle 660
cc_compile_interrupt 529
@rest 486
slot_kind_live 350
autotune_composite_playoff 300
autotune_pin_dir 294
autotune_staffed_singles 284
sweep_remote 282
op_table_compile 224
sweep_harness 212
padded_conv_cache 188
env_var_deps 178
schedule_coalesce 170
autotune_round_expansion 156
codegen_text_inventory 152
scope_collapse_rounding 152
verdict_ratchet 133
schedule_conv_gemm-tf32 130
bridge_arm_coverage 128
schedule_conv_gemm 127
autotune_measured_refusal 126
online_softmax_block 126
where_scope_generator 124
autotune_grid_record 122
virtual_chain_fanin 117
virtual_rejection_boundary 111
narrow_placement_contract 105
integer_promotion_folds 104
autotune_candidate_release 101
online_softmax_block_fast_math 98
stored_template_elision 94
integer_scope_collapse 92
prefix_scan_fp_licences 92
autotune_fission_sketch_scripted 86
gebp_padded_parity 82
capture_pass_side_effects 80
coalesce_numerics 80
autotune_beam_finals 77
online_softmax_fast_math 76
autotune_final_identity 75
fold_llc_types 74
scheme_payoff 74
autotune_device_memory 73
reduction_forms 73
int_config_refusal 72
schedule_strided_1x1 72
prefix_scan 70
schedule_cache_settings_generation 66
test_uniform_virtual_lane-outlined 66
schedule_contraction_nest 65
privatize_census 64
coalesce_numerics-no_hip_fast_math 63
flip_abandonment 62
online_softmax_fp_licences 59
online_softmax 58
tile_mma_narrow 55
flip_twins 54
accum_width 52
autotune_budget_overrun 52
build_order_programs 52
schedule_batch_grid 52
autotune_sketch_placements 51
limits_field_classes 51
cpu_mma_companion_coverage 50
session_growth 46
cc_march_census-emission 45
narrow_conv_grad_residency 44
test_config_consistency 44
winograd_conv 44
dead_export_scan 40
placement_store 40
cc_march_census-emission-outlined 39
autotune_smoke 38
integer_minmax_neutral 38
mixed_prec_twin_rounding 38
where_elision_types 37
autotune_split_reduce 36
virtual_affine 36
tuner_config_refusal 35
agent_notes_structure 34
row_glb_reach_executed 34
cpu_channel_vectors 33
demo_models_smoke 32
forced_decline_sort 32
gpu_fission_mapping 32
wait_bound_delta_unwind 32
wait_bound_device_wedged 32
wait_bound_placements 32
cuda_like_builtins_emulation 30
narrow_accum_init 30
rounded_read_placement 30
masked_persistent_fragment 29
schedule_mma_matmul 29
wait_bound_free_delta 29
batch_norm_running 28
fission_replay_segmentation 28
bench_seed_parity_smoke-tf32 27
autotune_budget 26
bool_truth_consumers 26
epilogue_fusion_single_trip_sweep 26
footprint_materialization 26
cc_march_census-w64_native_host 24
context_handle_refusals 24
cost_model_selection 24
gpu_kernel_cache 24
heap_local_arrays-outlined 24
scheme_strided_residual 24
tune_count_gate 24
autotune_serial_baseline 22
gpu_packed_prec 22
hardware_warp_shuffle 22
schedule_epilogue_fusion 22
tensorized_census_ratchet 22
cc_march_census-w64_native_foreign 21
integer_constant_range 21
virtual_shared_loop_replay 21
autotune_lowering_reuse_drift 20
bench_seed_parity_smoke 20
epilogue_fusion_mma_seeds 20
fp_contract_pin_scan 20
where_arm_scopes 20
cc_march_census-w16_native_foreign 19
sgd_computed_node 19
tune_strict_replay 19
wrapper_release_paths 19
autotune_scope_menu 18
backend_golden_family_scan 18
broadcast_constant_init 18
cc_march_census-w16_native_host 18
fresh_output_fill 18
generated_lock_scan 18
gpu_lane_reduction 18
lineage_template_supersession 18
markdown_links 18
rewrite_unfold_depth 18
schedule_bench_padded 18
branchless_select-no_hip_fast_math 17
shipped_kernels_alone 17
wait_bound_event_sync 17
wait_bound_from_host 17
zero2hero_1of7_exec 17
branchless_select-outlined 16
flip_order_minting 16
narrow_scatter_residency 16
narrow_storage_compute 16
online_softmax_block_mma 16
provenance_tag_inventory 16
row_closure_guess 16
test_uniform_virtual_lane-lane_checked 16
wait_bound_cross_device 16
wait_bound_transfer_cleanup 16
cc_march_census-w32_native_foreign 15
cc_march_census-w64_wide_host 15
epilogue_fusion_diagonal 15
ll_test_ratchet 15
placement_search_parity 15
schedule_cache_numerics 15
schedule_pad-contract_off 15
wait_bound_init_from_device 15
bench_model_schemes 14
cache_key_agreement 14
cache_key_agreement-outranked 14
cpu_vectorized 14
epilogue_fusion_mma_seeds-tf32 14
host_write_fetch_defined 14
lineage_fragments 14
mobile_cnn_width 14
reclaimed_consumer_zeroing 14
test_block_tensor 14
test_uniform_odd_sizes 14
test_uniform_virtual_lane 14
tile_mma_geometry 14
tune_call_budget 14
tune_warm_cache_key 14
sketch_family_tree 13
unary_math_special_values 13
affine_surjectivity 12
autotune_callback_release 12
autotune_hopeless_window 12
autotune_labels 12
batch_norm_closure 12
branchless_select 12
buffer_aliasing 12
cc_workgroup_shared_staging 12
conv_family_tree 12
cpu_fork_join_chains 12
final_identity_kernels 12
one_hot_cast_twin 12
privatize_guarded_fp8 12
routine_log_narrow_floats 12
shape_private_compile_control 12
shared_grad_refusal 12
sub_reduction_localization 12
bench_checksum_discrimination 11
cc_march_census-w16_wide_host 11
cc_march_census-w32_native_host 11
config_usage_scan 11
gpu_parallel_prefix 11
gpu_serial_lanes 11
named_form_spec_identifiers 11
qkv_zero_init 11
schedule_pad 11
tile_mma_declines 11
bf16_builtins 10
cache_dir_ignores 10
cc_march_census-w64_wide_foreign 10
compile_stages 10
env_var_deps_control 10
forward_seed_fetch 10
lane_bounds_static 10
link_delta_parity 10
matmul_interchange-tf32 10
premise_ratchet 10
reduction_accumulator_residency 10
rewind_registries_bounded 10
rewind_to_last_closure 10
tune_footprint_default 10
unary_math_special_values-reproducible 10
autotune_concurrent_refusal 9
autotune_seam_domains 9
dropout_mask_varies 9
embedded_read_only 9
helper_context_census 9
integer_bf16_narrowing 9
memory_budget_planner 9
privatize_recheck 9
resnet_block 9
rope_test 9
routine_log_source_lines 9
schedule_ldmatrix_matmul 9
sgd_variants 9
virtual_shared_loop 9
atomic_file_rename_scan 8
capture_per_call 8
cc_march_census-w16_wide_foreign 8
conv_twin_packing 8
cost_model_template 8
digest_completeness 8
dropped_graph_buffers 8
dropped_graph_reclaimed 8
epilogue_fusion_guard_read 8
heap_local_arrays 8
ll_test_execute_stored 8
local_binder_gate 8
local_scope_sibling_reads 8
matmul_interchange 8
metal_builtins_emulation 8
narrow_constant_rounding 8
narrow_grad_census 8
nonoverlap_pool_grads 8
qkv_zero_init-approximate 8
resnet_block-origins_cap_0 8
root_ledger 8
scan_loop 8
schedule_batched_mma 8
schedule_split_reduce 8
stage_copy_partition 8
test_execution_deps 8
unused_compiler_deps 8
autotune_baseline_release 7
bench_self_test 7
cc_march_census-w32_wide_host 7
cost_model_register_tile 7
data_parallel_default_backend 7
deferred_hit_compiles 7
digest_identity_flips 7
frozen_master_pack 7
integer_power_domain 7
lacks_grad_reset_hint 7
lineage_recompile_step 7
narrow_uniform_bound 7
observability_query 7
operand_key_ratchet 7
print_tree_one_recompute 7
self_operand_sites 7
test_default_init_std 7
tune_arm_a_replay 7
tune_placements_single_read 7
tune_ship_substituted 7
uint4x32_counter_conversion 7
workgroup_memory_accounting 7
zero_elision 7
autotune_calibration_refusals 6
autotune_lowering_reuse 6
autotune_replay_refusal 6
bandwidth_calibration 6
cc_march_census-w32_wide_foreign 6
command_line_length_scan 6
cpu_parallel 6
cpu_scratch_matmul_grid 6
dynamic_axis_coverage 6
exact_partials_ratchet 6
isolated_kernel_identity 6
literal_write_kinds 6
lowered_nest_order 6
minted_name_labels-logged 6
model_coalesced_admission 6
narrow_gebp_bench_padded 6
overlapping_window_grads 6
precision_policy_parity 6
require_grad_leaves 6
rev_sides_width1_store 6
schedule_pack_mma_matmul 6
schedule_partition 6
seeded_default 6
seeding_census 6
slice_virtual_parent 6
split_reduce_pair 6
symbolic_extent_backward 6
test_einsum3 6
tile_mma_forced_decline-tf32 6
virtual_diagonal 6
virtual_uncaptured_loop 6
attention_inference 5
autotune_replay_fallback 5
cmple_ops 5
fission_schedule 5
gate_layouts 5
gc_witness_scan 5
global_arg_domains 5
mma_format_arm_tables 5
one_hot_local_scope 5
op_binary_names 5
reserved_routine_names 5
rng_operand_precision 5
routine_write_literal 5
scheme_codegen 5
scope_over_materialized 5
simplify_if_narrowing 5
splice_semantics 5
symbolic_extent_launch 5
test_one_hot_embedding_lookup 5
winner_fixture_replay 5
autotune_baseline_window 4
autotune_bound_pruning 4
autotune_crown_log 4
autotune_dispersion_attribution 4
autotune_progress 4
checked_range_folds 4
clamped_window_pool 4
closed_shape_write_guard 4
cmp_into_max_min 4
compiled_workgroup_bytes 4
concat_mixed_grad 4
cpu_simd_reduction 4
cuda_host_registration 4
declared_temporaries-plain 4
decoder_only_test 4
gpu_conv_twin_tiles 4
gpu_small_leading_axis 4
lane_bounds_notice 4
launch_predicate_parity 4
minted_name_labels-plain 4
nn_blocks_definitions 4
observable_grads 4
one_element_reshape 4
op_schemes 4
operand_walk_order 4
privatize_rekey_scope 4
recompute_on_read 4
resource_fault_injection 4
routine_artifact_paths 4
schedule_cache_regime_agreement 4
schedule_ops 4
schedule_swizzle_matmul 4
seeded_narrow_storage 4
split_reduce_copy_values 4
stage_scope_anchor 4
sum_signed_zero 4
symbolic_extent_contract 4
test_concat_graph 4
test_fp8_codec_parity 4
tile_mma_forced_decline 4
transformer_test 4
transformer_test-origins_cap_0 4
uint4x32_fixed_index_parity 4
uniform_rank_zero 4
vector_write_coverage 4
vendor_stub_arms_scan 4
zero_run_reorder 4
analysis_cache 3
api_drift_history 3
autotune_timing_state_restore 3
bench_precision_refusal 3
cc_kept_library-debug 3
conv_merged_gpu_seeds 3
division_special_values-reproducible 3
f64_narrowing_parity 3
fp_licence_values 3
grid_launch_floor 3
half_float_power 3
hip_barrier_loop_nounroll 3
host_write_literal 3
init_prec_follows_param 3
launch_predicate_parity-tf32 3
layer_norm_numeric 3
layer_norm_test 3
model_load_tiebreak 3
narrow_grad_residency 3
once_launch_values 3
padding_lifecycle 3
read_before_write_flip 3
routine_log_nested_scopes 3
runtime_integer_power 3
schedule_packed_constants 3
schedule_pipelined_matmul 3
select_blend_override 3
set_values_pool_coalescing 3
test_one_hot_embedding_backward 3
test_random_histograms 3
tile_fallback_unfused 3
uniform_rank_zero-logged 3
vec_signed_zero 3
virtual_guarded_setter 3
wrap_prec_convert 3
affine_lowering 2
affine_view_executed 2
attention_test 2
autotune_handler_narrowing 2
autotune_privatize 2
autotune_report_drops 2
autotune_routine_name 2
autotune_seeded_seed 2
autotune_seeded_singles 2
backprop_gc_stress 2
bf16_ops 2
cc_dlopen_cause_debug 2
cc_grid_config_refusal 2
cc_kept_library 2
cc_temp_library_sweep 2
cc_toolchain_attribution-codegen 2
cc_trig_reduction 2
checkpoint_rewind 2
child_map_boundaries 2
consume_code_replay 2
context_copy 2
conv_bias_shapes 2
conv_merged_gpu_seeds-tf32 2
cuda_mma_arms 2
cuda_mma_cutoffs 2
declared_temporaries-logged 2
default_prefill 2
division_special_values 2
exit_stream_teardown 2
fission_callback_rollback 2
fission_equivalence 2
fixed_name_temporaries-logged 2
fixed_name_temporaries-plain 2
flip_bound_pruning 2
fragment_scope_move_legality 2
free_op_prec_follows_consumer 2
gate_rounded 2
half_unary_math 2
hardware_axes_parity 2
hosted_constant_fill 2
inline_flip_tune 2
layer_norm_divided_mean 2
ll_test_scan_cases 2
local_host_access 2
micrograd_demo_logging 2
mma_tensorization_label 2
model_default_fallback 2
model_default_placements 2
narrow_reduction_split 2
never_zeroed_grad 2
op_initializer_heads 2
padded_conv_init_leaf 2
peel_census 2
pipelined_move_legality 2
reduction_sink 2
refusal_control_scan_cases 2
release_hooks_concurrent_retry 2
render_decline_inventory 2
rev_sides_padded_target 2
scalar_slice_refusal 2
schedule_register_matmul 2
schedule_smem_matmul 2
seeded_matrix_admission 2
simplify_const_left_sub 2
simplify_rng_operands 2
split_reduce_block_hoist 2
stretch_resolution 2
test_fp8_roundtrip 2
test_ident_blacklist 2
test_slice_alias 2
test_uniform1 2
test_uniform_vec_prec 2
test_where_simple 2
tile_bf16_row_groups 2
tools_scripts_compile 2
top_down_prec 2
unnamed_routine_refusal 2
'

# Wall-clock seconds of the units whose own run is long, on the ubuntu
# runner: not dealt by, only `plan`'s critical-path check (the longest unit
# per shard, which a CPU load hides). From `merge-weights --wall` over the CI
# shards' `ci-shard-wall` lines in the same runs as WEIGHTS, with units under
# 30s left out. Apportion the driver's 582s by the previous 150:175 wall
# ratio. Wall-clock moves with a unit's neighbours
# (gh-ocannl-1503), so read the check as a rough one.
WALL_WEIGHTS='
virtual_inliner_oracle 687
@rest 588
cc_compile_interrupt 548
slot_kind_live 372
autotune_composite_playoff 329
sweep_harness 313
autotune_staffed_singles 312
autotune_pin_dir 300
sweep_remote 269
op_table_compile 242
env_var_deps 192
padded_conv_cache 192
schedule_coalesce 181
autotune_round_expansion 163
scope_collapse_rounding 156
codegen_text_inventory 155
verdict_ratchet 138
schedule_conv_gemm 133
schedule_conv_gemm-tf32 133
autotune_measured_refusal 129
online_softmax_block 128
where_scope_generator 128
autotune_grid_record 126
virtual_chain_fanin 124
virtual_rejection_boundary 118
autotune_candidate_release 114
narrow_placement_contract 110
integer_promotion_folds 106
online_softmax_block_fast_math 101
prefix_scan_fp_licences 96
stored_template_elision 96
integer_scope_collapse 94
autotune_device_memory 90
autotune_fission_sketch_scripted 90
autotune_final_identity 90
gebp_padded_parity 84
capture_pass_side_effects 82
coalesce_numerics 81
scheme_payoff 81
autotune_beam_finals 80
online_softmax_fast_math 78
flip_abandonment 76
fold_llc_types 76
bridge_arm_coverage 74
reduction_forms 74
schedule_strided_1x1 73
int_config_refusal 72
prefix_scan 71
schedule_cache_settings_generation 68
schedule_contraction_nest 66
privatize_census 65
coalesce_numerics-no_hip_fast_math 64
online_softmax 60
online_softmax_fp_licences 60
tile_mma_narrow 56
autotune_budget_overrun 55
accum_width 54
autotune_sketch_placements 54
build_order_programs 54
flip_twins 54
limits_field_classes 54
schedule_batch_grid 52
cpu_mma_companion_coverage 50
autotune_split_reduce 47
test_config_consistency 47
cc_march_census-emission 46
cc_march_census-emission-outlined 46
session_growth 46
narrow_conv_grad_residency 45
winograd_conv 45
where_elision_types 44
autotune_smoke 42
dead_export_scan 42
placement_store 41
mixed_prec_twin_rounding 40
cc_march_census-w64_native_foreign 38
integer_minmax_neutral 38
virtual_affine 37
agent_notes_structure 36
demo_models_smoke 36
forced_decline_sort 36
tuner_config_refusal 36
fission_replay_segmentation 35
row_glb_reach_executed 35
cpu_channel_vectors 34
test_uniform_virtual_lane-outlined 34
batch_norm_running 32
cc_march_census-w64_native_host 32
cuda_like_builtins_emulation 32
gpu_fission_mapping 32
narrow_accum_init 31
masked_persistent_fragment 30
rounded_read_placement 30
schedule_mma_matmul 30
virtual_shared_loop_replay 30
'

# Wall-clock seconds of each `train` member, keyed by its unit (the target
# without `@@`). Wall-clock, not CPU as above: the members serialize on the
# ocannl_training_test lock and each saturates every core through the cc
# backend's OpenMP pool, so a shard's run time is the sum of its members' wall
# times. Measured 2026-10-19 on minix-amd-linux (32 threads, cc) with
# `tools/test-run.sh fresh @test/training/train-<name>... -j 4`, which prints
# each member's wall time from the run's dune trace; rerun it on a Linux box
# to refresh, and check the deal against the two CI shards' dune-step times
# (`tools/ci-times.sh`). Sub-second members weigh DEFAULT_WEIGHT.
TRAIN_WEIGHTS='
test/training/train-fsm_transformer 218
test/training/train-transformer_names 120
test/training/train-circles_conv 88
test/training/train-mlp_bn_names 33
test/training/train-bigram 20
test/training/train-mlp_names 6
'

die() {
  echo "ci-shard.sh: $*" >&2
  exit 2
}

usage() {
  sed -n '2,/^$/p' "$0" | sed 's/^# \{0,1\}//'
}

root=$(cd "$(dirname "$0")/.." && pwd)
# The credential deny-list tools/test-run.sh applies (gh-ocannl-1280): dune records every spawned
# process's environment in `_build/trace.csexp`, so the `dune show` calls below run in a subshell
# that scrubs first, and fail rather than run when the scrub cannot complete.
credential_env=$(dirname "$0")/credential-env.sh
[ -r "$credential_env" ] || die "cannot read $credential_env"
# shellcheck source=credential-env.sh
. "$credential_env"
scrub_credentials() {
  eval "$(credential_env_scrub_text)" || {
    echo "ci-shard: cannot remove credential variables:$credential_env_left" >&2
    return 1
  }
}

# Every directory holding a tracked dune file, `.` for the root. Tracked, not
# found: an untracked checkout under .claude/worktrees/ is not this tree.
dune_dirs() {
  git -C "$root" ls-files -- dune '*/dune' | while IFS= read -r f; do
    d=$(dirname "$f")
    printf '%s\n' "$d"
  done | sort -u
}

# `dune show aliases DIR...` for every dune directory and `dune show targets`
# for the split one, stderr included (where dune prints both listings).
alias_listing() {
  local dune=${OCANNL_TOOL_CI_SHARD_DUNE:-dune}
  local dirs
  dirs=$(dune_dirs)
  [ -n "$dirs" ] || die "no tracked dune files under $root"
  # shellcheck disable=SC2086 # one argument per directory; none holds a space
  (cd "$root" && scrub_credentials && $dune show aliases $dirs 2>&1) || die "dune show aliases failed"
  printf '\n--targets--\n'
  (cd "$root" && scrub_credentials && $dune show targets "$SPLIT_DIR" 2>&1) || die "dune show targets failed"
  printf '\n--dirs--\n%s\n' "$dirs"
}

# The sharding itself (tools/ci-shard-shard.py): MODE (targets|plan|resolve),
# K, N, SUITE (main|train), then alias_listing's output for `main`, the
# directory list for `train`, or the table for `resolve`. That text travels on
# descriptor 3 -- never an argument (gh-ocannl-2014): Linux caps ONE argument
# at 131072 bytes (MAX_ARG_STRLEN, whatever `getconf ARG_MAX` says), the
# listing grows with every test, and past the cap python3 does not start at
# all ("Argument list too long", exit 126). The tables after it are this
# script's own, some 25 bytes a unit.
shard() {
  python3 -B "$(dirname -- "$0")/ci-shard-shard.py" "$1" "$2" "$3" "$4" "$SUITE_ALIASES" "$SPLIT_DIR" "$DEFAULT_WEIGHT" "$WEIGHTS" "$TRAIN_WEIGHTS" "$root" \
    "$WALL_WEIGHTS" "$MIN_WEIGHT" 3<<<"$5"
}

# SECURITY (gh-ocannl-1287): a trace also records dune's environment and argv
# and each process's arguments and captured stdout/stderr, any of which can
# hold a credential. tools/ci-shard-weigh.py opens only `process finish`
# events, and of those decodes `prog`, `dir` and `target_files` (TEXT in
# tools/ci-shard-weigh.py) -- paths dune
# derives from the dune files -- the duration in the time slot `(start
# duration)`, only when both are all decimal digits, and of `rusage` only its
# `user_cpu_time` and `system_cpu_time`, each only when all decimal digits.
# Everything else -- every other event kind, every other field, rusage included
# -- is skipped by its length prefixes, and a refusal quotes byte offsets, never
# bytes. The boundary
# is tools/action-durations.sh's, and so is its limit: it assumes
# producer-framed csexp, so a tampered length prefix can swallow a neighbouring
# record into a decoded field; protection against that is producer-side
# scrubbing (gh-ocannl-1280). tools/test-ci-shard.sh plants a canary in every
# other field and kind of its inventory, and a twin per entry that decodes and
# prints it, which the canary check alone must reject.
weigh() { # TRACE [cpu|wall]
  python3 -B "$(dirname -- "$0")/ci-shard-weigh.py" "$1" "$SPLIT_DIR" "${2:-cpu}"
}

# CI runs' per-shard `weigh` tables -> a WEIGHTS block. Each `main` shard job
# prints its own trace's table as `ci-shard-weight K/N UNIT SECONDS` lines
# (ci.yml's "Weigh the shard's units" step), read here from each LOG -- one
# run's shard jobs, `-` for stdin, stdin when none is named -- wherever on a
# line they sit: `gh run view RUN --log` prefixes each with its job and a
# timestamp. Unmarked text is ignored. Within a run, a unit weighs what its
# shard spent on it. If its biggest copy costs more than twice the sum of
# the others, the extra work moves with that unit. Charge the biggest copy
# minus the mean of the other shards (zero when absent). Comparable copies
# indicate shared dependencies: moving the alias cannot move its consumers,
# so omit the weight if any measured run saw comparable copies and report
# their overhead on stderr. `@rest` always uses the excess over the other
# shards' mean because it collects both shared processes and its own work: every
# shard runs some processes outside test/operations (whatever its tests depend
# on there), so the shards without the `@rest` unit measure that overhead, and
# `@rest` weighs what the shard holding it -- the largest -- spent beyond their
# mean. Across runs, a unit weighs its mean over the runs that measured it.
# Units under MIN_WEIGHT seconds are left to DEFAULT_WEIGHT; their count and
# mean go to stderr, to check that default against. Refuses (exit 2) a run
# missing a shard of its N, mixing Ns, or naming one unit twice for one shard
# (two runs in one LOG, or a rerun's attempts).
MIN_WEIGHT=2
merge_weights() { # cpu|wall LOG...|-
  local runs=() log stdin=0 one marker=ci-shard-weight table
  [ "$1" = wall ] && marker=ci-shard-wall
  shift
  [ $# -gt 0 ] || set -- -
  # Only the marked lines reach tools/ci-shard-merge-weights.py, on descriptor
  # 3, each run's closed by a `--run--` line, which no marked line is: one
  # argument holds 131072 bytes on Linux and no more (see `shard`).
  for log in "$@"; do
    if [ "$log" = - ]; then
      [ "$stdin" = 0 ] || die "merge-weights: stdin named twice"
      stdin=1
    fi
    one=$(grep -aoE "$marker [0-9]+/[0-9]+ [^ ]+ [0-9]+(\\.[0-9]+)?" -- "$log") ||
      die "no $marker lines in ${log/#-/stdin}"
    runs+=("$one")
  done
  table=$(python3 -B "$(dirname -- "$0")/ci-shard-merge-weights.py" "$MIN_WEIGHT" 3<<<"$(printf '%s\n--run--\n' "${runs[@]}")") || exit $?
  # Each key credited to the unit that owns it, read from the dune file (see
  # `fold` in the sharding): a key naming no unit is loud, never dropped.
  shard resolve 1 1 main "$table"
}

# The suite argument: `main` when absent, and nothing but the two suites.
suite_of() {
  case ${1:-main} in
    main | train) printf '%s' "${1:-main}" ;;
    *) die "unknown suite '$1' (main or train)" ;;
  esac
}

# What the sharding reads: dune's listing for `main`, the dune directories
# for `train` (whose files it reads itself).
units_input() {
  if [ "$1" = train ]; then
    dune_dirs
  else
    alias_listing
  fi
}

check_gap() {
  python3 -B "$(dirname -- "$0")/ci-shard-check-gap.py" "$1"
}

case ${1-} in
  targets)
    [ $# -eq 2 ] || [ $# -eq 3 ] || die "usage: tools/ci-shard.sh targets K/N [SUITE]"
    [[ $2 =~ ^([1-9][0-9]*)/([1-9][0-9]*)$ ]] || die "shard must be K/N, got '$2'"
    k=${BASH_REMATCH[1]} n=${BASH_REMATCH[2]}
    [ "$k" -le "$n" ] || die "shard $k of only $n"
    suite=$(suite_of "${3-}")
    input=$(units_input "$suite")
    shard targets "$k" "$n" "$suite" "$input"
    ;;
  plan)
    { [ $# -eq 2 ] || [ $# -eq 3 ]; } && [[ $2 =~ ^[1-9][0-9]*$ ]] || die "usage: tools/ci-shard.sh plan N [SUITE]"
    suite=$(suite_of "${3-}")
    input=$(units_input "$suite")
    shard plan 1 "$2" "$suite" "$input"
    ;;
  aliases)
    printf '%s\n' $SUITE_ALIASES
    ;;
  weigh)
    if [ "${2-}" = --wall ]; then
      [ $# -eq 3 ] && [ -f "$3" ] || die "usage: tools/ci-shard.sh weigh [--wall] TRACE"
      weigh "$3" wall
    else
      [ $# -eq 2 ] && [ -f "$2" ] || die "usage: tools/ci-shard.sh weigh [--wall] TRACE"
      weigh "$2"
    fi
    ;;
  cost)
    [ $# -eq 2 ] && [ -f "$2" ] || die "usage: tools/ci-shard.sh cost LIST"
    # ENVIRON, not -v: BWK awk refuses a newline in a -v value.
    table=$WEIGHTS awk -v prefix="@$SPLIT_DIR/runtest-" -v light="$DEFAULT_WEIGHT" '
      BEGIN {
        n = split(ENVIRON["table"], rows, "\n")
        for (i = 1; i <= n; i++) if (split(rows[i], f, " ") == 2) weight[f[1]] = f[2]
      }
      NF == 0 { next }
      {
        unit = index($0, prefix) == 1 ? substr($0, length(prefix) + 1) : ""
        sum += (unit in weight) ? weight[unit] : light
      }
      END { printf "%d\n", sum == int(sum) ? sum : int(sum) + 1 }
    ' <"$2"
    ;;
  check-gap)
    [ $# -eq 2 ] && [ -f "$2" ] || die "usage: tools/ci-shard.sh check-gap JOBS_JSON"
    check_gap "$2"
    ;;
  merge-weights)
    shift
    measure=cpu
    if [ "${1-}" = --wall ]; then
      measure=wall
      shift
    fi
    for log in "$@"; do
      [ "$log" = - ] || [ -f "$log" ] || die "usage: tools/ci-shard.sh merge-weights [--wall] [LOG...]"
    done
    merge_weights "$measure" "$@"
    ;;
  -h | --help)
    usage
    ;;
  *)
    usage >&2
    exit 2
    ;;
esac
