open Ll_ir

val canonicalize_sub_accumulations : t -> t
(** gh-ocannl-2542: rewrites a float subtractive self-accumulation [tn[idcs] := tn[idcs] - b] inside
    a reduction loop to [tn[idcs] := tn[idcs] + (-b)], so reduction analysis, localization, zero
    elision, sinking, split-reduce and accumulator residency treat it uniformly with [Ops.Add]. Run
    by [optimize_proc] immediately after the entry validation gates and before
    [cached_analyze_proc]; exposed for direct testing. Which accumulations qualify is the comment at
    the implementation. *)

val sink_narrow_reduction_loops : t -> t
(** In a serial nest updating a narrow-float node, puts the written cell's loops outside its
    reduction loops, preserving each cell's contribution order, so code generation can hold the
    whole reduction at [accum_prec] (gh-ocannl-2362). Part of
    {!Low_level.post_virtualization_pipeline}, after {!Ll_one_hot.rewrite_one_hot_reductions}. Which
    nests qualify (the fail-closed allowlist) is the comment at the implementation. *)

module For_low_level : sig
  val round_selected_reads : t -> t
end
