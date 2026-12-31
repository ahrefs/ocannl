(** Private site-detection and capability-gate helpers behind {!Sketch_families}. *)

open Base
module Sched = Ir.Schedule
module Sspace = Ir.Schedule_space
module LL = Ir.Low_level
module Idx = Ir.Indexing
module Outcome = Ir.Schedule_outcome

module Result_syntax = struct
  let ( let* ) x f = Result.bind x ~f
  let ( let+ ) x f = Result.map x ~f
end

(* gh-ocannl-1390, gh-ocannl-1463: a deliberate sketch-builder precondition refusal -- no site of
   the family's kind, a companion nest the family's geometry cannot cover -- is a statement about
   the candidate, so it returns [Error] at its own site, as [Schedule.refuse] does one level down: a
   search reads it as a declined candidate. Any OTHER exception escaping the builder (an array
   bound, a [List.zip_exn], a bare [invalid_arg]) is a builder bug and stays untyped, fatal under
   [strict_failure_classification]. The cause and census key are the ones the builder's former
   blanket [Invalid_argument] conversion produced. Every [invalid_arg]/[failwith] in the
   sketch-site, geometry and builder modules carries an [(* invariant: ... *)] marker, which
   [test/operations/schedule_refusal_scan] enforces. *)
let refuse detail = Error (Outcome.Illegal_schedule { check = "Autotune.sketch"; detail })

(** {2 Matmul detection and sketch schedules}

    Sketch candidates instantiate the composed matmul pipelines pinned by
    test/operations/schedule_register_matmul.ml (GPU register blocktiling: Split + Swap + shared
    Stage + Privatize + materializing Unroll) and schedule_cpu_pack_matmul.ml (CPU operand packing:
    Split + Swap + non-shared Stage + Privatize), parameterized by tile sizes. Detection is
    permissive — a mis-detected site fails its candidate compile (op preconditions,
    [validate_parallel], hardware limits) and is skipped like any other invalid candidate. *)

(* Which pair of a matmul site the coalesced tuner branch merges into one loop (gh-ocannl-1165,
   gh-ocannl-1279): the interior batch loop into the column role, or the innermost two contraction
   loops into one k. See the interface for the full account. *)
type coalesce_layout = Coalesce_columns | Coalesce_contraction [@@deriving sexp]

type sketch_params = {
  sk_gpu : bool;
  sk_mma : bool;
  sk_simd : int;
  sk_warps : int; [@sexp_drop_default Int.equal] [@default 1]
  sk_bm : int;
  sk_bn : int;
  sk_bk : int;
  sk_tm : int;
  sk_tn : int;
  sk_hoist : bool;
  sk_grid : bool;
  sk_pack_rest : bool;
  sk_conv : bool;
  sk_epilogue : bool;
  sk_batch_grid : bool;
  sk_batch_inner : bool;
  sk_coalesce : coalesce_layout option;
  sk_swizzle : LL.swizzle_kind option;
  sk_depth : int;
  sk_pack_prec : Ir.Ops.prec option;
  sk_tile : Ir.Register_tile.t option;
  sk_no_bank_pad : bool;
}
[@@deriving sexp]

let mma_format_triples = Ir.Device_description.mma_format_triples
let mma_tile_for_precisions = Ir.Device_description.mma_tile_for_precisions

(* gh-ocannl-680/836: under [Numerics.Fp16_wide] an f16-storage destination may tensorize only in an
   emission scope where the backend's uniform-f16 arm accumulates f32. CUDA sm_80+ supports the
   per-statement inline-PTX m16n8k16 scope and, since gh-ocannl-925, the persistent-fragment scope
   through wmma f32 fragments and a table-addressed converted d boundary; HIP's converted rocWMMA d
   boundary supports both since gh-ocannl-789, and Metal's converted destination boundary (staged
   through per-simdgroup threadgroup scratch since gh-ocannl-2372) supports both since
   gh-ocannl-837. Consulting the scope list here keeps a staged outer-k split from acquiring an
   extra f16 boundary merely because the same intrinsic is wide over its inner tile.

   gh-ocannl-838: [Numerics.Bf16_wide] asks the same question of a bf16-storage destination, against
   [mma_bf16_wide_acc_scopes] — HIP's converted rocWMMA boundary serves both scopes, CUDA's
   inline-PTX arm (f32 accumulate in hardware) both since gh-ocannl-1063, and Metal's converted
   destination boundary both since gh-ocannl-923. The witness names whichever policy withheld the
   seed.

   gh-ocannl-2195: [Fp16_auto] resolves wide on CUDA and HIP, so the f16 question is the backend's
   resolution ([mma_f16_auto_wide], read through the same [Numerics.fp16_accum_wide] as its
   [accum_prec] and arm table), not the configured mode alone: CUDA sm_70-74 has only the wide
   uniform-f16 fragment scope, so its per-statement seeds are withheld here (sm_75-79 renders them
   through m16n8k8 since gh-ocannl-2284). *)
let wide_acc_withholding (mma : Ir.Device_description.mma_capability) ~scope ~d_prec =
  let withheld ~policy scopes =
    if List.mem scopes scope ~equal:Ir.Device_description.equal_mma_emission_scope then None
    else Some policy
  in
  match d_prec with
  | Ir.Ops.Half_prec _
    when Ir.Numerics.fp16_accum_wide ~auto_wide:mma.Ir.Device_description.mma_f16_auto_wide
           ~narrow_floored:mma.Ir.Device_description.mma_f16_narrow_floored () ->
      withheld ~policy:"Fp16_wide (or a wide-resolving Fp16_auto) requires a wide uniform-f16"
        mma.Ir.Device_description.mma_f16_wide_acc_scopes
  | Ir.Ops.Bfloat16_prec _ when Ir.Numerics.bf16_accum_wide () ->
      withheld ~policy:"Bf16_wide requires a wide uniform-bf16"
        mma.Ir.Device_description.mma_bf16_wide_acc_scopes
  | _ -> None

let wide_acc_withholds mma ~scope ~d_prec = Option.is_some (wide_acc_withholding mma ~scope ~d_prec)

let mma_tile_for_precisions_in_scope (mma : Ir.Device_description.mma_capability) ~scope ~a_prec
    ~b_prec ~d_prec =
  if wide_acc_withholds mma ~scope ~d_prec then None
  else mma_tile_for_precisions mma ~a_prec ~b_prec ~d_prec

(* The compute precision the CPU register tiling runs a destination of this storage precision at,
   through the same [Numerics.cpu_compute_prec] the emission asks (gh-ocannl-575). *)
let cpu_register_tile_prec ~(limits : Ir.Device_description.hardware_limits) prec =
  Ir.Numerics.cpu_compute_prec
    ~native_fp16_arithmetic:limits.Ir.Device_description.native_fp16_arithmetic prec

(* Whether operands and accumulator resolve to one vector-capable CPU register-tile compute
   precision with matching accumulator residency (gh-ocannl-575, gh-ocannl-680): shared by the
   matmul capability gate and the conv CPU leg. *)
let cpu_uniform_vec_capable ~(limits : Ir.Device_description.hardware_limits) ~a_prec ~b_prec
    ~d_prec =
  let native_fp16 = limits.Ir.Device_description.native_fp16_arithmetic in
  let comp_prec = cpu_register_tile_prec ~limits in
  let prec = comp_prec d_prec in
  (match prec with
    | Ir.Ops.Single_prec _ | Ir.Ops.Double_prec _ -> true
    | Ir.Ops.Half_prec _ -> native_fp16
    | _ -> false)
  && Ir.Ops.equal_prec (comp_prec a_prec) prec
  && Ir.Ops.equal_prec (comp_prec b_prec) prec
  (* The C-tile accumulates at the compute precision, so a divergent accumulator residency
     ([Fp16_wide] + [narrow_compute_f32 = false] on an f16 destination) is an emission decline —
     mirror it here or the candidate is timed under a tensorized label (gh-ocannl-680; Codex P1
     round 1 on staging PR #477). *)
  && Ir.Ops.equal_prec (Ir.Numerics.cpu_accum_prec ~native_fp16_arithmetic:native_fp16 d_prec) prec

(* gh-ocannl-1115: why the backend and the configuration withhold the tensorized family from a
   matmul site with these storage precisions, before any geometry or site structure is consulted --
   [None] when they do not. The family tree refutes its tensorized branch through this, and the
   tests that claim a tensorized seed's PRESENCE gate on it, so the gate is the seeder's own
   judgment and never a restatement of it (nor the seed list under test). On GPU: routine logging, a
   lane wider than the workgroup, no advertised format tile; on CPU, the register tiling's
   statically decidable rules (gh-ocannl-479) that do not depend on the site's shape: a usable
   vector file, two lanes at the compute precision, uniform vector-capable compute precisions, and
   routine logging. *)
let tensorized_capability_refutation ~is_gpu ~is_cpu
    ~(limits : Ir.Device_description.hardware_limits) ~a_prec ~b_prec ~d_prec =
  match (is_gpu, limits.Ir.Device_description.mma) with
  | true, Some _ when Utils.debug_log_from_routines () ->
      (* Same predicate the GPU [mma_syntax] paths consult: under routine logging the emission skips
         the intrinsic and renders the scalar fallback, so every leaf would be timed (and cached)
         under a tensorized label. *)
      Some
        "routine logging is active (debug_log_from_routines): the mma emission renders the scalar \
         fallback, so every leaf would time under a tensorized label"
  | true, Some { Ir.Device_description.mma_simd_width = w; _ }
    when Option.value_map limits.Ir.Device_description.max_threads_per_workgroup ~default:false
           ~f:(fun cap -> w > cap) ->
      (* The tensorization lane is a Workgroup axis of extent [w] in every geometry. *)
      Some
        (Printf.sprintf "mma lane width %d exceeds the %d-thread workgroup limit" w
           (Option.value_exn limits.Ir.Device_description.max_threads_per_workgroup))
  | true, Some mma -> (
      match mma_tile_for_precisions mma ~a_prec ~b_prec ~d_prec with
      | Some _ -> None
      | None ->
          Some
            (Printf.sprintf
               "backend advertises no mma format tile for operands (%s, %s) with accumulator %s"
               (Ir.Ops.prec_string a_prec) (Ir.Ops.prec_string b_prec) (Ir.Ops.prec_string d_prec)))
  | true, None -> Some "backend advertises no mma capability"
  | _ when is_cpu ->
      let prec = cpu_register_tile_prec ~limits d_prec in
      let uniform_vec_capable = cpu_uniform_vec_capable ~limits ~a_prec ~b_prec ~d_prec in
      let lanes =
        limits.Ir.Device_description.simd_vector.bytes / max 1 (Ir.Ops.prec_in_bytes prec)
      in
      List.find_map
        [
          ( limits.Ir.Device_description.simd_vector.bytes >= 8,
            lazy
              (Printf.sprintf "no usable SIMD vector file (simd_vector.bytes=%d < 8)"
                 limits.Ir.Device_description.simd_vector.bytes) );
          ( lanes >= 2,
            lazy
              (Printf.sprintf "fewer than two vector lanes at %s (simd_vector.bytes=%d)"
                 (Ir.Ops.prec_string prec) limits.Ir.Device_description.simd_vector.bytes) );
          ( uniform_vec_capable,
            lazy
              "register tiling requires uniform vector-capable compute precisions (f32/f64, or \
               fp16 where arithmetic is native)" );
          (* [Register_tile.check]'s register-file rule, at the seeding (gh-ocannl-1285): a file
             holding no four-row tile declines every geometry, the default included. *)
          ( Ir.Register_tile.rn_cap
              ~vector_registers:limits.Ir.Device_description.simd_vector.registers
            >= 1,
            lazy
              (Printf.sprintf
                 "the vector register file holds no %d-row register tile (simd_vector.registers=%d)"
                 Ir.Register_tile.rm_cap limits.Ir.Device_description.simd_vector.registers) );
          ( not (Utils.debug_log_from_routines ()),
            lazy
              "routine logging is active (debug_log_from_routines): [C_syntax.try_register_tile] \
               deterministically declines, so every leaf would time the scalar fallback under a \
               tensorized label" );
        ]
        ~f:(fun (ok, witness) -> if ok then None else Some (Lazy.force witness))
  | _ -> Some "backend kind seeds no tensorized pipeline"

(* The swizzled staged layout, if any, that the backend can read for this site's formats
   (gh-ocannl-481 item 3, D3). [None] leaves the staged seeds untwinned. Operand layout is
   independent of the accumulator lifetime; the geometry that consumes this result applies the
   wide-f16 scope gate separately. *)
let mma_staged_layout_for_precisions (mma : Ir.Device_description.mma_capability) ~a_prec ~b_prec
    ~d_prec : LL.swizzle_kind option =
  List.find_map (mma_format_triples ~a_prec ~b_prec ~d_prec) ~f:(fun key ->
      List.Assoc.find mma.Ir.Device_description.mma_staged_layouts key
        ~equal:Ir.Device_description.equal_mma_format_triple)
  |> Option.map ~f:(function Ir.Device_description.Mma_swizzled_b128 -> LL.Swizzle_b128)

type matmul_site = {
  m_i : Idx.symbol;
  m_j : Idx.symbol;
  m_k : Idx.symbol;
      (** The innermost contraction loop — the one a pipeline's k-split divides, whose extent [m_nk]
          the tile's k-extent is judged against. *)
  m_ni : int;
  m_nj : int;
  m_nk : int;
  m_ko : (Idx.symbol * int) list;
      (** Contraction loops enclosing [m_k], in nest order (gh-ocannl-683): a site contracting over
          several axes — attention's out projection [d[b,s,j] += w[j,h,e] * x[b,s,h,e]], whose
          weight carries two input axes — lowers to a reduction nest, of which only the innermost
          loop is [m_k]. They are k-loops lowering has already split: every pipeline treats them as
          k-block loops above the one its own k-split mints ([k_blocks]) — sunk below the output
          roles, staged at, privatized over — so the tiling machinery is shared unchanged with the
          single-axis case, where this is empty and the schedules are byte-identical to before. *)
  m_bo : (Idx.symbol * int) list;
      (** Batch loops enclosing the [m_i] loop, in nest order (gh-ocannl-528): loops beyond the
          [i x j x k] triple that carry their own output axis. They stay [Serial] in the sketch
          pipelines (grid slots are budgeted for the row/column blocks) and join the cross-nest
          alignment chain ([matmul_site_chain]). Empty on plain rank-2 sites. *)
  m_bi : (Idx.symbol * int) list;
      (** Batch loops nested {e between} [m_i] and [m_j] (nest order) — attention's interior head
          axis. The sketch pipelines hoist them above [m_i] with [Swap]s ([batch_hoist_swaps]) so
          the micro-kernel is perfectly nested for [Tensorize] — or, in the GPU pipelines' bgrid-in
          flavor ([sk_batch_inner]), only above the row's in-block remainder ([row_hoists]). Empty
          on plain rank-2 sites. *)
  m_row_axis : int;
      (** The axis of [m_d]'s index map carrying [m_i] (the 2-D tile row). [rank - 2] on plain
          sites; smaller when interior batch axes sit between the roles. [m_j] is always on the
          minor axis. *)
  m_row_stride : int;
      (** [m_a]'s coefficient on [m_i] (gh-ocannl-1148). Greater than [1] only where a strided
          window owns the row: where no row [m_a] reads at unit stride exists (a stride-2 1x1 conv
          at batch 1 reads its input at [(2*oh, 2*ow)] and has no other output axis), or where the
          strided candidate is strictly taller than the unit-stride one (the same conv at batch 2-8,
          gh-ocannl-1397). Such a row can only be tiled through a compacting [Stage] of [m_a]
          ({!Ir.Schedule.stage_compaction_factor}), so the family tree refutes every geometry that
          reads [m_a] in place or packs it at link time. *)
  m_d : Ir.Tnode.t;
  m_a : Ir.Tnode.t;
  m_b : Ir.Tnode.t;
  m_a_round : Ir.Ops.prec option;
      (** The precision [m_a] is read rounded to ({!Ir.Low_level.Round_read}, gh-ocannl-1975), a
          virtual cast of a wider source. Such an operand only tiles through an in-kernel [Stage],
          whose load nest does the rounding. *)
  m_b_round : Ir.Ops.prec option;  (** {!field-m_a_round}, for [m_b]. *)
  m_zeroed : bool;  (** A whole-node [Zero_out] of [m_d] is present (needed by [expand_zero]). *)
  m_tb : bool option;
      (** [m_b]'s stored layout: [Some false] = [m_j] on its minor axis ([..., k, ..., j]),
          [Some true] = transposed ([m_k] on the minor axis), [None] = neither cleanly (the
          candidate then fails [Tensorize]'s own role check at compile). Feeds the seeding
          pre-filter (gh-ocannl-479): a rendering that reads B {e in place} inherits this
          orientation — which the register tiling declines when transposed — while a packing [Stage]
          normalizes it. A transposed A never declines (its feeds are scalar splats either way), so
          it is not tracked. *)
  m_fma : bool;
      (** The accumulation can be rendered by the register tile ({!Ir.Low_level.fused_accumulation}:
          an [Ops.FMA], or a floating plain add of the product, gh-ocannl-998): fused where the
          backend's compile leaves contraction to the compiler, unfused where it pins it off
          (gh-ocannl-1457) -- either way the form its vector twin promises bitwise equality for.
          Candidate schedules rewrite operand reads but never the accumulation form, so this is
          decidable at seeding time. *)
  m_guarded : bool;
      (** An [If] guard sits inside the row loop [m_i] of the detected serial nest (where
          {!Ir.Schedule.Tensorize} can skim it into an accumulator mask, and where a
          reduction-dependent guard can block loop-site contraction in
          {!Ir.Schedule.contract_tensorized_accumulator} and fall back to statement-site transfers
          inside the reduction loop). Enclosing guards outside [m_i] (e.g. around a batch loop's
          body) stay outside the Grid launch and never reach [Tensorize]. *)
}

let strip_stmts stmts =
  List.filter stmts ~f:(function LL.Noop | LL.Comment _ -> false | _ -> true)

(* The perfectly nested serial prefix of a statement: (symbol, extent) per loop, the leaf, and the
   deepest loop depth at which an [If] guard sits along the path ([-1] when unguarded; depth [d]
   means [d] enclosing loops sit above the [If], so a guard inside [m_i] has [d > List.length
   m_bo]). *)
let rec serial_nest_with_guards ~depth (llc : LL.t) : (Idx.symbol * int) list * LL.t * int =
  match llc with
  | LL.For_loop { index; body; from_ = 0; to_; axis = LL.Serial; _ } -> (
      match strip_stmts (LL.flat_lines [ body ]) with
      | [ single ] ->
          let rest, leaf, max_gd = serial_nest_with_guards ~depth:(depth + 1) single in
          ((index, to_ + 1) :: rest, leaf, max_gd)
      | _ -> ([ (index, to_ + 1) ], body, -1))
  | LL.If { body; _ } ->
      let rest, leaf, max_gd = serial_nest_with_guards ~depth body in
      (rest, leaf, Int.max depth max_gd)
  | _ -> ([], llc, -1)

let serial_nest_of llc =
  let loops, leaf, _ = serial_nest_with_guards ~depth:0 llc in
  (loops, leaf)

let rec collect_gets (sc : LL.scalar_t) : (Ir.Tnode.t * Idx.Index_vec.t) list =
  let arg (s, _prec) = collect_gets s in
  match sc with
  | LL.Get (tn, idcs) -> [ (tn, idcs) ]
  | LL.Ternop (_, a, b, c) -> arg a @ arg b @ arg c
  | LL.Binop (_, a, b) -> arg a @ arg b
  | LL.Unop (_, a) -> arg a
  | LL.Round_read (r, _) -> collect_gets (LL.scalar_of_read r)
  | LL.Get_dynamic { dyn_value; _ } -> arg dyn_value
  | LL.Local_scope _ | LL.Get_local _ | LL.Get_merge_buffer _ | LL.Constant _ | LL.Constant_bits _
  | LL.Embed_index _ ->
      []

(* Whether an expression reads a tensor inside a [Local_scope] body. {!collect_gets} does not look
   there, so for the procedural matchers such a statement has an operand they cannot name: it is not
   the two-operand product the rest of it looks like. A walk of its own rather than a query of
   [LL.affine_accesses], which is what the matchers are compared against. *)
let reads_in_scope (llsc : LL.scalar_t) : bool =
  let open LL.Access_fold in
  let scalar (ctx : context) found sc =
    if found || (ctx.scope_depth > 0 && Option.is_some (LL.direct_read sc)) then Prune true
    else Continue false
  in
  fold_scalar
    ~policy:{ structural with discarded_operands = Skip }
    ~hooks:{ (hooks ()) with scalar }
    ~init:false llsc

let idx_coeff (idx : Idx.axis_index) sym =
  match idx with
  | Idx.Iterator s when Idx.equal_symbol s sym -> 1
  | Idx.Affine { symbols; _ } ->
      List.sum (module Int) symbols ~f:(fun (c, s) -> if Idx.equal_symbol s sym then c else 0)
  | _ -> 0

(* The unique axis of [idcs] owning [s]: [s] appears in exactly one component, with coefficient 1
   there. Mirrors [Schedule.Tensorize]'s ownership discipline. *)
let unit_axis (idcs : Idx.Index_vec.t) s : int option =
  let ps =
    Idx.Index_vec.foldi idcs ~init:[] ~f:(fun p acc idx ->
        if Idx.axis_index_mentions_symbol s idx then p :: acc else acc)
  in
  match ps with [ p ] when idx_coeff (Idx.Index_vec.get idcs p) s = 1 -> Some p | _ -> None

(* Batched-site classification shared by the relation-based and procedural matchers (gh-ocannl-528).
   Inputs: the perfectly nested serial accumulation statement's loops in nest order (with extents),
   the accumulator's index map [di], and the two operand reads. Roles:

   - The contraction nest is the maximal innermost suffix of loops absent from [di] (a forward
   product lowers its reduction loops after the output loops, so a multi-axis contraction is exactly
   such a suffix; backprop's contractions do not, and reach this matcher through the enabling
   interchange of [detect_matmul_canonical], gh-ocannl-1183): [k] is its innermost loop, the rest
   are [m_ko] (gh-ocannl-683). - Every other loop must own a distinct axis of [di] (unit
   coefficient, sole occurrence). - [j] owns [di]'s minor axis and must be the innermost of the
   write loops (how a forward product lowers them — the sketch pipelines' hoisting normalization
   only handles batch loops above [j]; backprop's other orders arrive through the same interchange,
   gh-ocannl-1325). - Per operand order, [a] must own [k], must not read [j]; [b] must own [j] and
   [k]; [i] is the {e deepest} write loop owned by [a] and absent from [b] — the 2-D tile row; a
   role symbol owns its component alone (a convolution window [ox + kx] is not a tile axis). The
   deepest write loop [a] reads as a single strided term [c*i] is the row's other candidate
   ([m_row_stride = c], gh-ocannl-1148), and the two are chosen between by extent (gh-ocannl-1397):
   the strided one owns the row where no unit-stride candidate exists (a stride-2 1x1 conv at batch
   1 has no other output axis) or where it is strictly taller (the same conv at batch 2-8, whose
   [ow] is taller than its [b]); a tie keeps the unit-stride row, which needs no compacting [Stage].
   Sites with no strided candidate keep their roles and seeds. The exclusions are what keep
   variance-style self-products [d[b,s] += x[b,s,k] * x[b,s,k]] — whose reads mention every loop —
   from masquerading as matmuls: they seeded (and always failed candidate compile) before. -
   Everything else is batch: [m_bo] outside [i], [m_bi] between [i] and [j]; batch symbols and outer
   contraction symbols may appear in the operands freely (their occurrences form the tile block
   base).

   Detection remains permissive about everything else — a mis-detected site fails its candidate
   compile (op preconditions, [validate_parallel], hardware limits) and is skipped. *)
let classify_matmul ~(loops : (Idx.symbol * int) list) ~(d : Ir.Tnode.t) ~(di : Idx.Index_vec.t)
    ~(o1 : Ir.Tnode.t * Idx.Index_vec.t) ~(o2 : Ir.Tnode.t * Idx.Index_vec.t) ~(zeroed : bool)
    ~(fma : bool) ~(max_guard_depth : int) : matmul_site option =
  let rank = Idx.Index_vec.length di in
  let rev_ks, rev_ws =
    List.split_while (List.rev loops) ~f:(fun (s, _) ->
        not (Idx.Index_vec.exists di ~f:(Idx.axis_index_mentions_symbol s)))
  in
  match (rev_ks, rev_ws) with
  | (k, nk) :: rev_ko, (_ :: _ :: _ as rev_ws : (Idx.symbol * int) list) when rank >= 2 -> (
      let ko = List.rev rev_ko in
      let ws = List.rev rev_ws in
      let d_axes = List.map ws ~f:(fun (s, _) -> unit_axis di s) in
      if List.exists d_axes ~f:Option.is_none then None
      else
        let axes = List.zip_exn ws (List.filter_opt d_axes) in
        let distinct =
          let ps = List.map axes ~f:snd in
          List.length (List.dedup_and_sort ps ~compare:Int.compare) = List.length ps
        in
        if not distinct then None
        else
          let (j, nj), pj = List.last_exn axes in
          if pj <> rank - 1 then None
          else
            let front = List.drop_last_exn axes in
            let try_order ((a, ai) : Ir.Tnode.t * Idx.Index_vec.t)
                ((b, bi) : Ir.Tnode.t * Idx.Index_vec.t) : matmul_site option =
              (* A tile axis is a plain iterator: a role symbol must be the SOLE symbol of the
                 component it owns. A convolution window [x[..., oy + ky, ox + kx, ic]] mixes an
                 output symbol with a kernel one in a single component; once contraction nests are
                 admitted (gh-ocannl-683) a conv's [(ky, kx, ic)] suffix would otherwise classify as
                 a matmul here — [ic] as [k], the window axes as [i] and a batch loop — and since
                 the matmul family is tried first, the conv family would silently never be seeded
                 for it (schedule_conv_gemm pins the conv seeds). *)
              let plain idx =
                match idx with
                | Idx.Iterator _ | Idx.Affine { symbols = [ _ ]; _ } -> true
                | _ -> false
              in
              let sole_axis idcs s =
                match unit_axis idcs s with
                | Some p when plain (Idx.Index_vec.get idcs p) -> Some p
                | _ -> None
              in
              (* The row's strided fallback (gh-ocannl-1148): [s] is the sole symbol of exactly one
                 component, read there at a coefficient above 1. *)
              let strided_axis idcs s =
                let ps =
                  Idx.Index_vec.foldi idcs ~init:[] ~f:(fun p acc idx ->
                      if Idx.axis_index_mentions_symbol s idx then p :: acc else acc)
                in
                match ps with
                | [ p ]
                  when plain (Idx.Index_vec.get idcs p)
                       && idx_coeff (Idx.Index_vec.get idcs p) s > 1 ->
                    Some (p, idx_coeff (Idx.Index_vec.get idcs p) s)
                | _ -> None
              in
              (* The same for the outer contraction loops, wherever an operand mentions one: a
                 conv's kernel-window symbols are exactly the suffix loops that appear mixed into an
                 output axis ([oy + ky]), and with the channel loop innermost the row rule alone
                 would still pick the batch loop as [i]. Strides and offsets stay admissible — these
                 loops are only ever iterated, never tiled. *)
              let ko_plain idcs =
                List.for_all ko ~f:(fun (s, _) ->
                    Idx.Index_vec.for_all idcs ~f:(fun idx ->
                        (not (Idx.axis_index_mentions_symbol s idx)) || plain idx))
              in
              if
                Idx.Index_vec.exists ai ~f:(Idx.axis_index_mentions_symbol j)
                || Option.is_none (sole_axis ai k)
                || Option.is_none (sole_axis bi j)
                || Option.is_none (sole_axis bi k)
                || (not (ko_plain ai))
                || not (ko_plain bi)
              then None
              else
                let eligible ~stride =
                  List.filter_map front ~f:(fun (((s, _), _) as role) ->
                      if Idx.Index_vec.exists bi ~f:(Idx.axis_index_mentions_symbol s) then None
                      else match stride ai s with Some c -> Some (role, c) | None -> None)
                in
                let unit_row =
                  List.last
                    (eligible ~stride:(fun idcs s -> Option.map (sole_axis idcs s) ~f:(fun _ -> 1)))
                and strided_row =
                  List.last
                    (eligible ~stride:(fun idcs s -> Option.map (strided_axis idcs s) ~f:snd))
                in
                (* By extent (gh-ocannl-1397): the strided row wins only where it is strictly
                   taller, so a tie keeps the unit-stride row and its in-place reads. *)
                let row =
                  match (unit_row, strided_row) with
                  | Some (((_, n_unit), _), _), Some (((_, n_strided), _), _)
                    when n_strided > n_unit ->
                      strided_row
                  | Some _, _ -> unit_row
                  | None, _ -> strided_row
                in
                Option.map row ~f:(fun (((i, ni), p_row), row_stride) ->
                    let before_i = ref true in
                    let m_bo = ref [] and m_bi = ref [] in
                    List.iter front ~f:(fun ((s, n), _) ->
                        if Idx.equal_symbol s i then before_i := false
                        else if !before_i then m_bo := (s, n) :: !m_bo
                        else m_bi := (s, n) :: !m_bi);
                    let rank_b = Idx.Index_vec.length bi in
                    let m_tb =
                      match (unit_axis bi j, unit_axis bi k) with
                      | Some p, _ when p = rank_b - 1 -> Some false
                      | _, Some p when p = rank_b - 1 -> Some true
                      | _ -> None
                    in
                    {
                      m_i = i;
                      m_j = j;
                      m_k = k;
                      m_ni = ni;
                      m_nj = nj;
                      m_nk = nk;
                      m_ko = ko;
                      m_bo = List.rev !m_bo;
                      m_bi = List.rev !m_bi;
                      m_row_axis = p_row;
                      m_row_stride = row_stride;
                      m_d = d;
                      m_a = a;
                      m_b = b;
                      m_a_round = None;
                      m_b_round = None;
                      m_zeroed = zeroed;
                      m_tb;
                      m_fma = fma;
                      m_guarded = max_guard_depth > List.length !m_bo;
                    })
            in
            match try_order o1 o2 with Some _ as r -> r | None -> try_order o2 o1)
  | _ -> None

let detect_matmul_procedural (llc : LL.t) : matmul_site option =
  let stmts = strip_stmts (LL.flat_lines [ llc ]) in
  let zeroed = List.filter_map stmts ~f:(function LL.Zero_out tn -> Some tn | _ -> None) in
  List.find_map stmts ~f:(fun stmt ->
      match serial_nest_with_guards ~depth:0 stmt with
      | (_ :: _ :: _ :: _ as loops), LL.Set { tn = d; idcs = di; llsc; _ }, max_guard_depth
        when not (reads_in_scope llsc) -> (
          let gets = collect_gets llsc in
          let is_d_read (tn, idcs) = phys_equal tn d && Idx.Index_vec.equal idcs di in
          let d_reads, others = List.partition_tf gets ~f:is_d_read in
          match (d_reads, others) with
          | _ :: _, [ o1; o2 ] ->
              let fma = Option.is_some (Ir.Low_level.fused_accumulation ~d ~di llsc) in
              classify_matmul ~loops ~d ~di ~o1 ~o2
                ~zeroed:(List.exists zeroed ~f:(phys_equal d))
                ~fma ~max_guard_depth
          | _ -> None)
      | _ -> None)

(** {2 Relation-based micro-kernel recognition (gh-494 waypoint-2 remainder)}

    Detection reads off the same extracted artifact the op-legality oracle consumes —
    [LL.affine_accesses]: the rmw markers, index maps, loop boxes and program paths — instead of
    re-walking the code with a procedural structural matcher, so detection and legality share one
    source of access truth. The procedural matchers above are kept for the [legality_crosscheck]
    soak, which raises on any divergence (detection feeds sketch seeding, so changes must be
    behavior-preserving). Known corners where the relations see more than the old walkers (an [If]
    guard whose condition reads a tensor node; an interior statement with no tensor accesses):
    optimized code does not produce them, and the crosscheck guards the claim. *)

module A = Ir.Affine

(* Axis types by loop binder — the one nest discipline the access records do not carry (their
   [a_loops] carry the bounds). Statement-level loops only: an access whose enclosing loops are not
   all found here is inside a [Local_scope] body or [Tile_mma] fallback, which the recognizers
   reject anyway. *)
let rec loop_axis_types acc (llc : LL.t) =
  match llc with
  | LL.Seq (a, b) -> loop_axis_types (loop_axis_types acc a) b
  | LL.For_loop { index; axis; body; _ } -> loop_axis_types ((index, axis) :: acc) body
  | LL.If { body; _ } -> loop_axis_types acc body
  | _ -> acc

let path_head = A.stmt_head

(* Access records per top-level statement, in program order (the extraction fires in program order
   and top-level statement indices are nondecreasing). *)
let accesses_by_statement (accs : Ir.Tnode.t A.access list) =
  List.group accs ~break:(fun a b ->
      not (Option.equal Int.equal (path_head a.A.a_path) (path_head b.A.a_path)))

(* The statement an access path leads to, followed the way [LL.affine_accesses] builds it: a loop
   adds no component, a [Seq] level one [Stmt] per flattened statement, an [If] its [Body]. The head
   [Stmt] is NOT an index into [llc]'s top-level statements when [llc] is a loop whose body is a
   sequence -- the first pass of a split reduction, [for blk { init; for inner { ... } }], is one
   (gh-ocannl-1414). *)
let rec stmt_at (llc : LL.t) (path : A.path_comp list) : LL.t option =
  match (llc, path) with
  | LL.For_loop { body; _ }, _ -> stmt_at body path
  | LL.Seq _, A.Stmt k :: rest ->
      Option.bind (List.nth (LL.flat_lines [ llc ]) k) ~f:(fun s -> stmt_at s rest)
  | LL.If { body; _ }, A.Body :: rest -> stmt_at body rest
  | _, [ (A.Rhs | A.Write) ] -> Some llc
  | _ -> None

let rec max_guard_depth_along ~depth (llc : LL.t) (path : A.path_comp list) : int =
  match (llc, path) with
  | LL.For_loop { body; _ }, _ -> max_guard_depth_along ~depth:(depth + 1) body path
  | LL.Seq _, A.Stmt k :: rest -> (
      match List.nth (LL.flat_lines [ llc ]) k with
      | Some s -> max_guard_depth_along ~depth s rest
      | None -> -1)
  | LL.If { body; _ }, A.Body :: rest -> Int.max depth (max_guard_depth_along ~depth body rest)
  | _, [ (A.Rhs | A.Write) ] -> -1
  | _ -> -1

(* The accumulation form (fused, or fusable at render: {!Ir.Low_level.fused_accumulation}) is scalar
   structure the access records do not carry; probe the recognized write's own statement
   directly. *)
let fma_form (llc : LL.t) ~stmt_path ~d ~(di : Idx.Index_vec.t) : bool =
  let is_d_read tn idcs = phys_equal tn d && Idx.Index_vec.equal idcs di in
  match stmt_at llc stmt_path with
  | Some (LL.Set { tn; idcs; llsc; _ }) ->
      is_d_read tn idcs && Option.is_some (Ir.Low_level.fused_accumulation ~d ~di llsc)
  | _ -> false

(* The perfect all-serial from-0 accumulation statement, as the relations express it: a single
   interpretable write whose enclosing statement's accesses are all the statement's own direct reads
   ([Affine.same_statement]: paths agreeing above the final [Rhs]/[Write] component — a sibling
   statement inside the nest, or a read nested in a [Local_scope] body, breaks the agreement) and
   share its loop box. Returns the write and the non-write accesses split into the write's own
   same-cell reads (the rmw carrier) and the operand reads, in program order. *)
let serial_kernel_of axes (g : Ir.Tnode.t A.access list) =
  let writes = List.filter g ~f:(fun a -> a.A.a_write) in
  match writes with
  | [ w ] when (not w.A.a_whole) && Option.is_none w.A.a_dyn_axis && not w.A.a_vec_last ->
      let serial0 (s, (lo, _)) =
        lo = 0
        &&
        match List.Assoc.find axes s ~equal:Idx.equal_symbol with
        | Some LL.Serial -> true
        | Some _ | None -> false
      in
      if
        List.for_all (A.Loop_chain.to_alist w.A.a_loops) ~f:serial0
        && List.for_all g ~f:(fun a ->
            A.same_statement a.A.a_path w.A.a_path && A.Loop_chain.equal a.A.a_loops w.A.a_loops)
      then
        let same_d a = phys_equal a.A.a_tn w.A.a_tn && Idx.Index_vec.equal a.A.a_map w.A.a_map in
        let reads = List.filter g ~f:(fun a -> not a.A.a_write) in
        let d_reads, others = List.partition_tf reads ~f:same_d in
        Some (w, d_reads, others)
      else None
  | _ -> None

let detect_matmul_affine (llc : LL.t) : matmul_site option =
  let accs = LL.affine_accesses llc in
  let axes = loop_axis_types [] llc in
  let zeroed = List.filter accs ~f:(fun a -> a.A.a_write && a.A.a_whole) in
  List.find_map (accesses_by_statement accs) ~f:(fun g ->
      match serial_kernel_of axes g with
      | Some (w, (_ :: _ as _d_reads), [ o1; o2 ]) ->
          let loops =
            List.map (A.Loop_chain.to_alist w.A.a_loops) ~f:(fun (s, (_, hi)) -> (s, hi + 1))
          in
          classify_matmul ~loops ~d:w.A.a_tn ~di:w.A.a_map ~o1:(o1.A.a_tn, o1.A.a_map)
            ~o2:(o2.A.a_tn, o2.A.a_map)
            ~zeroed:(List.exists zeroed ~f:(fun z -> phys_equal z.A.a_tn w.A.a_tn))
            ~fma:(fma_form llc ~stmt_path:w.A.a_path ~d:w.A.a_tn ~di:w.A.a_map)
            ~max_guard_depth:(max_guard_depth_along ~depth:0 llc w.A.a_path)
      | _ -> None)

let matmul_site_equal (x : matmul_site) (y : matmul_site) =
  let batch_equal = List.equal (fun (s1, n1) (s2, n2) -> Idx.equal_symbol s1 s2 && n1 = n2) in
  Idx.equal_symbol x.m_i y.m_i && Idx.equal_symbol x.m_j y.m_j && Idx.equal_symbol x.m_k y.m_k
  && x.m_ni = y.m_ni && x.m_nj = y.m_nj && x.m_nk = y.m_nk && batch_equal x.m_ko y.m_ko
  && batch_equal x.m_bo y.m_bo && batch_equal x.m_bi y.m_bi && x.m_row_axis = y.m_row_axis
  && x.m_row_stride = y.m_row_stride && phys_equal x.m_d y.m_d && phys_equal x.m_a y.m_a
  && phys_equal x.m_b y.m_b && Bool.equal x.m_zeroed y.m_zeroed
  && Option.equal Bool.equal x.m_tb y.m_tb
  && Bool.equal x.m_fma y.m_fma
  && Bool.equal x.m_guarded y.m_guarded

let matmul_detection_count = Stdlib.Domain.DLS.new_key (fun () -> None)

let count_matmul_detections f =
  let previous = Stdlib.Domain.DLS.get matmul_detection_count in
  let count = ref 0 in
  Stdlib.Domain.DLS.set matmul_detection_count (Some count);
  Exn.protect
    ~finally:(fun () -> Stdlib.Domain.DLS.set matmul_detection_count previous)
    ~f:(fun () ->
      let result = f () in
      (result, !count))

let detect_matmul (llc : LL.t) : matmul_site option =
  Option.iter (Stdlib.Domain.DLS.get matmul_detection_count) ~f:Int.incr;
  let site = detect_matmul_affine llc in
  (if Lazy.force A.crosscheck_enabled then
     let procedural = detect_matmul_procedural llc in
     match (procedural, site) with
     | None, None -> ()
     | Some p, Some n when matmul_site_equal p n -> ()
     | _ ->
         (* invariant: the two matchers are one relation spelled twice; a divergence is a detection
            bug, never a property of the code being detected. *)
         raise
           (A.Crosscheck_divergence
              "Autotune.detect_matmul crosscheck: the relation-based and procedural matchers \
               diverge — detection must be behavior-preserving"));
  Option.map site ~f:(fun site ->
      {
        site with
        m_a_round = LL.rounded_read_prec llc site.m_a;
        m_b_round = LL.rounded_read_prec llc site.m_b;
      })

(* The precision an operand's values reach a contraction site at. *)
let read_prec ~a ~a_round ~b_round tn =
  let round = if phys_equal tn a then a_round else b_round in
  Option.value round ~default:(Lazy.force tn.Ir.Tnode.storage_prec)

let operand_prec (site : matmul_site) tn =
  read_prec ~a:site.m_a ~a_round:site.m_a_round ~b_round:site.m_b_round tn

let reads_rounded (site : matmul_site) =
  Option.is_some site.m_a_round || Option.is_some site.m_b_round

let sink sym below = List.map below ~f:(fun inner -> Sched.Swap { outer = sym; inner })

(* gh-ocannl-485 (PADTO): pad [axis] to the next multiple of [f] when [f] does not divide its
   [extent]. Identity pads are omitted, so divisible sites keep byte-identical schedules (and
   schedule-cache keys). Only sound in pipelines that stage every operand the padded axis reaches
   ([Tensorize] enforces the zero-fringe requirement at apply). *)
(* Whether a block of [f] pads an [extent]: the condition [pad_to] pads on, which the traffic floor
   reads for the accumulator masks a padded row block forces (gh-ocannl-1856). *)
let pads_extent ~extent f = f > 0 && extent % f <> 0

let pad_to ~axis ~extent f =
  if pads_extent ~extent f then [ Sched.Pad { axis; to_multiple_of = f } ] else []

(* gh-ocannl-485 (PADTO) / gh-ocannl-730: may a pipeline PAD a non-multiple extent to its block
   size, rather than refute the geometry on divisibility?

   Yes exactly when every operand the padded axes reach is read through a zero-fringe staged tile.
   [Sched.Stage]'s per-axis edge guards store 0 into the out-of-range slots of an edge tile, so a
   padded iteration reads exact zeros: a scalar add-reduction gains nothing from it, and the
   tensorized pipelines discharge the reduction mask against the very same tiles while [Tensorize]
   moves the row/column masks onto the fragment transfers. An operand read in place cannot absorb a
   pad — its fringe is whatever the buffer holds — so those geometries keep the full divisibility
   gates.

   What the pad leaves behind in a SCALAR pipeline is an [If] on the accumulation leaf, which
   [Sched.Privatize] classifies rather than rejects: a reduction-axis mask fires within one thread's
   own accumulation, and a row/column mask is literally the target's own index compared against its
   dimension — the same predicate the private tile's transfers already carry.

   [n_staged] of the site's [n_operands] are staged at this geometry. Both GPU matmul pipelines
   stage both operands exactly when their k-block is staged ([sk_bk > 0]): the tensorized family's
   unstaged whole-K form reads the operands in place, and so would a blocktile geometry with no
   k-split. The CPU packed-tensorized pipeline stages per operand, so its grid-outermost shape
   qualifies only when every operand packs. Both the seeding gates and the pipelines' [pad_to]
   triples consult this, so a gate and its pads cannot drift apart; the conv pipelines
   (gh-ocannl-697) stage through the same [Stage] decomposition and judge composition here too. *)
let pad_composition_ok ~n_staged ~n_operands = n_operands > 0 && n_staged = n_operands

(* Blocks of size [b] covering a possibly padded extent [n]. *)
let blocks_of n b = (n + b - 1) / b

(* gh-ocannl-740: [pad_composition_ok] answers whether a geometry MAY pad; this answers whether it
   SHOULD. A padded geometry does [blocks_of n b * b] iterations of an axis whose real extent is
   [n], so its work exceeds the site's by the product of those ratios over the axes it pads — the
   pad-waste ratio. [axes] lists [(name, extent, block)] for each axis the geometry blocks; a block
   of 0 is an unsplit axis (no pad), and a dividing block contributes exactly 1, so a geometry that
   pads nothing has ratio 1. *)
let pad_waste_ratio axes =
  List.fold axes ~init:1. ~f:(fun acc (_, extent, block) ->
      if block <= 0 || extent <= 0 then acc
      else acc *. Float.of_int (blocks_of extent block * block) /. Float.of_int extent)

(* Read per call, like the family's other seeding gates, and through the registered value kind
   ([Utils.Float_at_least]), which owns the clamp: a value below 1 means 1, and a malformed or NaN
   one is refused (gh-ocannl-1332). So the search trajectory identity, which renders the key through
   the same canonicalization, gives every spelling of one behaviour one fingerprint. *)
let pad_waste_max () = Utils.registered_float_at_least ~arg_name:"autotune_pad_waste_max"

type exclusion_policy =
  | Pad_waste
  | Cpu_companions
  | Geometry_lattice
  | No_prefetch_iteration
  | Async_element_width
  | Packed_footprint
  | Nothing_to_pack
  | Hoisted_alternative
[@@deriving sexp]

(* Nullary constructors only; [autotune] derives no equality, so typed [Poly.equal] matches
   [Family_decision.equal] without a wildcard branch that could silently fail on new
   constructors. *)
let equal_exclusion_policy (a : exclusion_policy) (b : exclusion_policy) = Poly.equal a b

(* The exclusion witness of a geometry blocking [axes] in a menu whose least-padded proposed
   geometry has ratio [menu_min], or [None] when it is within the threshold of that. Only the padded
   axes are named: the witness says where the waste is. *)
let pad_waste_witness ~menu_min axes =
  let ratio = pad_waste_ratio axes in
  let threshold = pad_waste_max () in
  if Float.(ratio <= menu_min) || Float.(ratio < threshold * menu_min) then None
  else
    let padded =
      List.filter_map axes ~f:(fun (name, extent, block) ->
          if block <= 0 || extent <= 0 || extent % block = 0 then None
          else Some (Printf.sprintf "%s=%d to %d" name extent (blocks_of extent block * block)))
    in
    Some
      (Printf.sprintf
         "pad waste: padding %s does %.2fx the site's work, %.2fx the %.2fx of this menu's \
          least-padded geometry, at or above the %gx search-economy threshold (config \
          autotune_pad_waste_max)"
         (String.concat ~sep:", " padded) ratio (ratio /. menu_min) menu_min threshold)

(* The pad-waste judgment over one geometry menu (gh-ocannl-740): [menu] pairs each geometry's
   decision with the axes it blocks and its child as the menu's legality gates and policies already
   judged it.

   WHY RELATIVE. Whether a pad is worth a compile depends on what else the menu offers the site, not
   on the waste alone. On a 6-row site every row block pads at least 16/6, and the 16-row tensorized
   geometry at 2.67x was the best sketch the search timed (Metal, M4 Max), so an absolute threshold
   low enough to catch a 64-row block on a 32-row site (2x, one block per batch where a dividing
   32-row sibling gives the same block count at half the work; timed 4.9x and 34x slower than the
   best) would delete it. So the waste is judged against the menu's least-padded PROPOSED geometry —
   the sibling that replaces an excluded one: a geometry doing at least [pad_waste_max ()] times
   that sibling's work is [Excluded] with its ratio as witness. It is search ECONOMY, not legality
   (a padded candidate is exact, gh-ocannl-730): a driver may lift it, the threshold is config
   [autotune_pad_waste_max] ([inf] proposes every pad), and the least-padded geometry is never
   excluded, so no pipeline loses its menu to this judgment.

   Legality beats policy: a [Refuted] child stays refuted and never sets the minimum, nor does an
   [Excluded] one (it is not proposed, so it replaces nothing); the exclusion's payload is the child
   as judged, so lifting the policy re-proposes exactly what the threshold suppressed. *)
let judge_pad_waste
    (menu : ('d * (string * int * int) list * ('l, exclusion_policy, 'a) Sspace.child) list) :
    ('d * ('l, exclusion_policy, 'a) Sspace.child) list =
  let proposed =
    List.filter_map menu ~f:(fun (_, axes, child) ->
        match child with
        | Sspace.Child _ | Sspace.Unknown _ -> Some (pad_waste_ratio axes)
        | Sspace.Excluded _ | Sspace.Refuted _ -> None)
  in
  match List.min_elt proposed ~compare:Float.compare with
  | None -> List.map menu ~f:(fun (d, _, child) -> (d, child))
  | Some menu_min ->
      List.map menu ~f:(fun (d, axes, child) ->
          ( d,
            match child with
            | Sspace.Child _ | Sspace.Unknown _ -> (
                match pad_waste_witness ~menu_min axes with
                | Some witness ->
                    Sspace.Excluded { policy = Pad_waste; witness; payload = lazy child }
                | None -> child)
            | Sspace.Excluded _ | Sspace.Refuted _ -> child ))

let mma_scope_of_reduction_extents extents =
  if List.exists extents ~f:(fun extent -> extent > 1) then Ir.Device_description.Mma_fragment_scope
  else Ir.Device_description.Mma_per_statement

let matmul_mma_scope (site : matmul_site) ~bk =
  mma_scope_of_reduction_extents
    (List.map site.m_ko ~f:snd @ if bk > 0 then [ blocks_of site.m_nk bk ] else [])

(** {2 Convolution detection and the implicit-GEMM sketch (gh-ocannl-493)}

    A convolution is a matmul over a virtual im2col operand. Conv einsums lower to affine-indexed
    accumulation nests —
    [d[b.., oh.., oc] += a[b.., s*oh + t*kh + off.., ic] * w[perm(oc, kh.., ic)]] — so the
    implicit-GEMM mapping is a re-association of loops that already exist: reorder to
    [outer..; kernel..; row; oc; ic], pack the strided-window [row × ic] slice of [a] (the packing
    [Stage] {e is} im2col — same copy nest, conv index arithmetic) and the [ic × oc] slice of [w]
    (normalizing any stored layout) at the kernel-window anchor, then [Tensorize (row, oc, ic)]
    exactly as for matmuls: the register tiling / tensor cores and the accumulator contraction
    (gh-ocannl-480; resident across the whole kernel-window chain since gh-ocannl-501) apply
    unchanged.

    Unlike the matmul pipelines, the reorder moves the [ic] reduction inside the kernel loops, so
    the per-element reduction order changes: conv sketch candidates match the unscheduled form
    within float-reassociation tolerance (like the GPU fragment paths), while the tensorized
    pipeline stays bitwise against the reorder-only form on the C backends.

    Recognition boundary (gh-ocannl-912): the matcher is rank-generic — every output axis other than
    the row and the out-channel is an outer loop, however many batch and spatial axes there are —
    but it requires plain iterators on the output and the kernel, and lowering indexes an extent-1
    axis at [Fixed_idx 0] with its loop gone. So singleton output axes (batch 1, output extent 1)
    and singleton kernel axes (one input channel, a k-by-1 window) are refused, as is a multi-axis
    channel row (one reduction channel); a 1x1 window lowers to a plain GEMM that [detect_matmul]
    owns. Pinned, with the reasons, by [test/operations/conv_detection_boundary]. *)

type conv_axis = {
  cx_o : Idx.symbol;  (** Output spatial symbol (appears in [d] as a plain iterator). *)
  cx_no : int;
  cx_k : Idx.symbol;  (** Kernel-window symbol (appears in [w], not in [d]). *)
  cx_nk : int;
  cx_stride : int;
  cx_dilation : int;
  cx_offset : int;
      (** Padding offset on the input access. Healthy graphs lower padded convs offset-free: the
          source is physically padded and buffer indices absorb the halo shift, while halo-lost
          operands (layout committed before the padded consumer) are rejected at shape-inference
          time. A nonzero offset can still reach detection from hand-built [Low_level] code. *)
}

(* gh-ocannl-2774: a detected conv's kernel window repeats -- some window loop runs two or more
   iterations. Lowering drops extent-1 loops and indexes the axis at a fixed index the matchers
   refuse, so no lowered conv reaches detection with a single-trip window (a 1x1 window is the
   matmul family's, test/operations/conv_detection_boundary); [of_axes] refuses the hand-built
   remainder. [Tensorize]'s contraction on the conv pipelines therefore always finds its loop site,
   the outermost repeating window loop, and never falls back to the statement site: the readers that
   rely on it match on [Repeats], so a single-trip conv site would need a constructor of its own. *)
module Conv_window : sig
  type t = private Repeats

  val of_axes : conv_axis list -> t option
end = struct
  type t = Repeats

  let of_axes axes = Option.some_if (List.exists axes ~f:(fun cx -> cx.cx_nk > 1)) Repeats
end

type conv_site = {
  c_loops : Idx.symbol list;  (** The accumulation nest's loops, outermost first. *)
  c_outer : (Idx.symbol * int) list;
      (** Loops kept outer, in nest order: batch axes and the non-row output spatial axes. *)
  c_kernel : Idx.symbol list;  (** Kernel-window symbols in nest order (the [k_o] tier). *)
  c_axes : conv_axis list;
  c_window : Conv_window.t;  (** Some window loop of [c_axes] repeats. *)
  c_row : Idx.symbol;  (** The GEMM row: the conv axis at [d]'s rank-2 position. *)
  c_nrow : int;
  c_oc : Idx.symbol;  (** The GEMM column: [d]'s rank-1 symbol, read by [w] only. *)
  c_noc : int;
  c_red : Idx.symbol;  (** The GEMM reduction: the channel symbol read by both operands. *)
  c_nred : int;
  c_d : Ir.Tnode.t;
  c_d_syms : Idx.symbol list;
      (** [d]'s write index in axis order: plain distinct iterators, a permutation of [c_outer]'s
          symbols, [c_row] (at rank-2) and [c_oc] (last). The axis order of [d]'s expanded zero nest
          ({!Sched.expand_zero}) maps onto the site's chain through it (gh-ocannl-503). *)
  c_a : Ir.Tnode.t;
  c_b : Ir.Tnode.t;
  c_a_round : Ir.Ops.prec option;  (** {!field-m_a_round}, for the conv input. *)
  c_b_round : Ir.Ops.prec option;  (** {!field-m_a_round}, for the conv kernel. *)
  c_zeroed : bool;
  c_fma : bool;
}

let conv_mma_scope (site : conv_site) =
  match site.c_window with Conv_window.Repeats -> Ir.Device_description.Mma_fragment_scope

(* gh-ocannl-1736: the GEMM roles a GPU tensorized seed pads, and which of them pad-mask its
   accumulator. [Tensorize] masks the accumulator's fragment transfers along a padded row or column
   role; a reduction pad masks nothing ([Tensorize] discharges its guard against the zero-fringe
   staged tiles). The SAME predicates charge the masked accumulator tile's workgroup memory at
   seeding ([matmul_acc_masked], [conv_seed_pads] in the two families' memory judgments) and name
   the axis in the seeding census, so the census says what the seeding decided. *)
type pad_role = Sched.pad_role = Pad_row | Pad_column | Pad_reduction
type seed_pad = { pad_role : pad_role; pad_extent : int; pad_block : int }

let pad_masks_accumulator = Sched.acc_masked
let seed_pads_mask_accumulator pads = List.exists pads ~f:(fun sp -> Sched.acc_masked sp.pad_role)
let block_divides c n = c <= n && n % c = 0

(* A staged matmul geometry's accumulator mask: a row block or column block not dividing its extent.
   An unstaged one reads its operands in place, which no pad can absorb, so its seeding requires
   divisibility outright. *)
let matmul_acc_masked (site : matmul_site) ~bm ~bn =
  (Sched.acc_masked Pad_row && not (block_divides bm site.m_ni))
  || (Sched.acc_masked Pad_column && not (block_divides bn site.m_nj))

let matmul_seed_pads (site : matmul_site) (p : sketch_params) : seed_pad list option =
  if (not (p.sk_gpu && p.sk_mma)) || p.sk_conv || Option.is_some p.sk_coalesce then None
  else if p.sk_bk = 0 then Some []
  else
    let pad pad_role pad_extent pad_block =
      if block_divides pad_block pad_extent then [] else [ { pad_role; pad_extent; pad_block } ]
    in
    Some
      (pad Pad_row site.m_ni p.sk_bm @ pad Pad_column site.m_nj p.sk_bn
      @ pad Pad_reduction site.m_nk p.sk_bk)

(* A conv tensorized GPU geometry's pads, as the conv family seeds them: [sk_bn] / [sk_bk] carry the
   column and reduction pad multiples (0 = already a multiple), the row pads to [sk_tm] in a
   whole-extent flavor and to a non-dividing row block [sk_bm] in a blocked one. *)
let conv_pads_of (site : conv_site) ~bm ~tm ~bn ~bk : seed_pad list =
  (if bm = 0 then
     if tm > 0 then [ { pad_role = Pad_row; pad_extent = site.c_nrow; pad_block = tm } ] else []
   else if site.c_nrow % bm <> 0 then
     [ { pad_role = Pad_row; pad_extent = site.c_nrow; pad_block = bm } ]
   else [])
  @ (if bn > 0 then [ { pad_role = Pad_column; pad_extent = site.c_noc; pad_block = bn } ] else [])
  @
  if bk > 0 then [ { pad_role = Pad_reduction; pad_extent = site.c_nred; pad_block = bk } ] else []

let conv_pads (site : conv_site) (p : sketch_params) : seed_pad list =
  conv_pads_of site ~bm:p.sk_bm ~tm:p.sk_tm ~bn:p.sk_bn ~bk:p.sk_bk

(* The pad multiples a GPU conv geometry carries for the selected format tile [(tm, tn, tk)]:
   [(sk_tm, sk_bn, sk_bk)] of the whole-extent row, the out-channel and the reduction, each the
   intrinsic tile where it does not divide its extent, else 0. One spelling for the tree, which
   seeds them, and the traffic floor, which reads the masks they force (gh-ocannl-1856). *)
let conv_gpu_pad_multiples (site : conv_site) (tm_t, tn_t, tk_t) =
  let pad n t = if n % t = 0 then 0 else t in
  (pad site.c_nrow tm_t, pad site.c_noc tn_t, pad site.c_nred tk_t)

(* Whether a conv geometry masks its accumulator: on the GPU leg a row or column pad ([conv_pads],
   [Pad_reduction] masking nothing), on the CPU leg a row panel [bm] that does not divide the row
   ([cpu_conv_sketch_schedule]'s [pad_to]; its columns are unpadded). *)
let cpu_conv_acc_masked (site : conv_site) ~bm = pads_extent ~extent:site.c_nrow bm

let gpu_conv_acc_masked (site : conv_site) ~bm ~tm ~bn ~bk =
  seed_pads_mask_accumulator (conv_pads_of site ~bm ~tm ~bn ~bk)

let conv_acc_masked (site : conv_site) (p : sketch_params) =
  if p.sk_gpu then gpu_conv_acc_masked site ~bm:p.sk_bm ~tm:p.sk_tm ~bn:p.sk_bn ~bk:p.sk_bk
  else cpu_conv_acc_masked site ~bm:p.sk_bm

(* gh-ocannl-1601 / gh-ocannl-1856: whether every completion of a conv geometry mints the
   accumulator fragment -- [Tensorize]'s contraction at the repeating window loop, on both legs --
   and whether it also mints the padded scratch tile: a masked loop site of the staged GPU pipeline
   ([shared_frag], gh-ocannl-1736). *)
let conv_fragment_certain (site : conv_site) =
  match site.c_window with Conv_window.Repeats -> true

let conv_pad_scratch_certain (site : conv_site) ~gpu ~masked =
  match site.c_window with Conv_window.Repeats -> gpu && masked

let conv_seed_pads (site : conv_site) (p : sketch_params) : seed_pad list option =
  if p.sk_gpu && p.sk_mma && p.sk_conv then Some (conv_pads site p) else None

let classify_conv ~(loops : (Idx.symbol * int) list) ~(d : Ir.Tnode.t) ~(di : Idx.Index_vec.t)
    ~(o1 : Ir.Tnode.t * Idx.Index_vec.t) ~(o2 : Ir.Tnode.t * Idx.Index_vec.t)
    ~(zeroed : unit -> bool) ~(fma : unit -> bool) : conv_site option =
  let extent s = List.Assoc.find loops s ~equal:Idx.equal_symbol in
  (* [d] written at plain, distinct iterators — its symbols are the GEMM output space. *)
  let d_syms =
    Idx.Index_vec.to_list di
    |> List.map ~f:(function Idx.Iterator s -> Some s | _ -> None)
    |> Option.all
  in
  match d_syms with
  | Some d_syms
    when List.length d_syms = Idx.Index_vec.length di
         && (not (List.contains_dup d_syms ~compare:Idx.compare_symbol))
         && List.length d_syms >= 2 -> (
      let is_out s = List.mem d_syms s ~equal:Idx.equal_symbol in
      (* The input operand carries the conv fingerprint: an affine component mixing an output symbol
         with a kernel symbol. *)
      let conv_component (idx : Idx.axis_index) =
        match idx with
        | Idx.Affine { symbols = [ (c1, s1); (c2, s2) ]; offset } -> (
            match (is_out s1, is_out s2) with
            | true, false ->
                Some
                  {
                    cx_o = s1;
                    cx_no = 0;
                    cx_k = s2;
                    cx_nk = 0;
                    cx_stride = c1;
                    cx_dilation = c2;
                    cx_offset = offset;
                  }
            | false, true ->
                Some
                  {
                    cx_o = s2;
                    cx_no = 0;
                    cx_k = s1;
                    cx_stride = c2;
                    cx_dilation = c1;
                    cx_offset = offset;
                    cx_nk = 0;
                  }
            | _ -> None)
        | _ -> None
      in
      let classify (tn, idcs) =
        let axes = Idx.Index_vec.to_list idcs |> List.filter_map ~f:conv_component in
        (tn, idcs, axes)
      in
      let (a, a_idcs, a_axes), (b, b_idcs, b_axes) =
        let c1 = classify o1 and c2 = classify o2 in
        match (c1, c2) with
        | (_, _, _ :: _), (_, _, []) -> (c1, c2)
        | (_, _, []), (_, _, _ :: _) -> (c2, c1)
        | _ -> (c1, c1)
        (* Both-or-neither convolutional: rejected below (b_axes <> []). *)
      in
      let b_plain =
        Idx.Index_vec.to_list b_idcs
        |> List.map ~f:(function Idx.Iterator s -> Some s | _ -> None)
        |> Option.all
      in
      match b_plain with
      | Some b_syms when List.is_empty b_axes && not (phys_equal a b) -> (
          let kernel_syms = List.map a_axes ~f:(fun cx -> cx.cx_k) in
          let in_b s = List.mem b_syms s ~equal:Idx.equal_symbol in
          let oc_candidates = List.filter d_syms ~f:in_b in
          (* Reduction symbols: read by both operands, not output, not kernel. *)
          let a_plain_syms =
            Idx.Index_vec.to_list a_idcs
            |> List.filter_map ~f:(function Idx.Iterator s -> Some s | _ -> None)
          in
          let red_candidates = List.filter a_plain_syms ~f:(fun s -> in_b s && not (is_out s)) in
          let rank = Idx.Index_vec.length di in
          match (oc_candidates, red_candidates, extent (List.last_exn d_syms)) with
          | [ oc ], [ red ], Some noc
            when Idx.equal_symbol oc (List.last_exn d_syms)
                 && (not (List.exists a_plain_syms ~f:(Idx.equal_symbol oc)))
                 && List.for_all kernel_syms ~f:(fun k -> in_b k && not (is_out k))
                 && List.for_all b_syms ~f:(fun s ->
                     Idx.equal_symbol s oc || Idx.equal_symbol s red
                     || List.mem kernel_syms s ~equal:Idx.equal_symbol) -> (
              (* The GEMM row: the conv axis sitting at [d]'s rank-2 position. *)
              let row_sym =
                match Idx.Index_vec.get di (rank - 2) with Idx.Iterator s -> s | _ -> assert false
              in
              match
                ( List.find a_axes ~f:(fun cx -> Idx.equal_symbol cx.cx_o row_sym),
                  extent row_sym,
                  extent red )
              with
              | Some _, Some nrow, Some nred ->
                  let with_extents cx =
                    match (extent cx.cx_o, extent cx.cx_k) with
                    | Some no, Some nk -> Some { cx with cx_no = no; cx_nk = nk }
                    | _ -> None
                  in
                  let axes = Option.all (List.map a_axes ~f:with_extents) in
                  let loop_syms = List.map loops ~f:fst in
                  let is_kernel s = List.mem kernel_syms s ~equal:Idx.equal_symbol in
                  let outer =
                    List.filter loops ~f:(fun (s, _) ->
                        is_out s
                        && (not (Idx.equal_symbol s row_sym))
                        && not (Idx.equal_symbol s oc))
                  in
                  let kernel_order = List.filter loop_syms ~f:is_kernel in
                  Option.bind axes ~f:(fun axes ->
                      Option.map (Conv_window.of_axes axes) ~f:(fun c_window ->
                          {
                            c_loops = loop_syms;
                            c_outer = outer;
                            c_kernel = kernel_order;
                            c_axes = axes;
                            c_window;
                            c_row = row_sym;
                            c_nrow = nrow;
                            c_oc = oc;
                            c_noc = noc;
                            c_red = red;
                            c_nred = nred;
                            c_d = d;
                            c_d_syms = d_syms;
                            c_a = a;
                            c_b = b;
                            c_a_round = None;
                            c_b_round = None;
                            c_zeroed = zeroed ();
                            c_fma = fma ();
                          }))
              | _ -> None)
          | _ -> None)
      | _ -> None)
  | _ -> None

let detect_conv_procedural (llc : LL.t) : conv_site option =
  let stmts = strip_stmts (LL.flat_lines [ llc ]) in
  let zeroed = List.filter_map stmts ~f:(function LL.Zero_out tn -> Some tn | _ -> None) in
  List.find_map stmts ~f:(fun stmt ->
      let loops, leaf = serial_nest_of stmt in
      match leaf with
      | LL.Set { tn = d; idcs = di; llsc; _ }
        when List.length loops >= 4 && not (reads_in_scope llsc) -> (
          let gets = collect_gets llsc in
          let is_d_read (tn, idcs) = phys_equal tn d && Idx.Index_vec.equal idcs di in
          let d_reads, others = List.partition_tf gets ~f:is_d_read in
          match (d_reads, others) with
          | _ :: _, [ o1; o2 ] ->
              classify_conv ~loops ~d ~di ~o1 ~o2
                ~zeroed:(fun () -> List.exists zeroed ~f:(phys_equal d))
                ~fma:(fun () -> Option.is_some (Ir.Low_level.fused_accumulation ~d ~di llsc))
          | _ -> None)
      | _ -> None)

let detect_conv_affine (llc : LL.t) : conv_site option =
  let accs = LL.affine_accesses llc in
  let axes = loop_axis_types [] llc in
  let zeroed = List.filter accs ~f:(fun a -> a.A.a_write && a.A.a_whole) in
  List.find_map (accesses_by_statement accs) ~f:(fun g ->
      match serial_kernel_of axes g with
      | Some (w, _ :: _, [ ro1; ro2 ]) when A.Loop_chain.length w.A.a_loops >= 4 ->
          let loops =
            List.map (A.Loop_chain.to_alist w.A.a_loops) ~f:(fun (s, (_, hi)) -> (s, hi + 1))
          in
          let d = w.A.a_tn and di = w.A.a_map in
          classify_conv ~loops ~d ~di ~o1:(ro1.A.a_tn, ro1.A.a_map) ~o2:(ro2.A.a_tn, ro2.A.a_map)
            ~zeroed:(fun () -> List.exists zeroed ~f:(fun z -> phys_equal z.A.a_tn d))
            ~fma:(fun () -> fma_form llc ~stmt_path:w.A.a_path ~d ~di)
      | _ -> None)

let conv_axis_equal (x : conv_axis) (y : conv_axis) =
  Idx.equal_symbol x.cx_o y.cx_o && x.cx_no = y.cx_no && Idx.equal_symbol x.cx_k y.cx_k
  && x.cx_nk = y.cx_nk && x.cx_stride = y.cx_stride && x.cx_dilation = y.cx_dilation
  && x.cx_offset = y.cx_offset

let conv_site_equal (x : conv_site) (y : conv_site) =
  List.equal Idx.equal_symbol x.c_loops y.c_loops
  && List.equal (fun (s1, n1) (s2, n2) -> Idx.equal_symbol s1 s2 && n1 = n2) x.c_outer y.c_outer
  && List.equal Idx.equal_symbol x.c_kernel y.c_kernel
  && List.equal conv_axis_equal x.c_axes y.c_axes
  && Idx.equal_symbol x.c_row y.c_row && x.c_nrow = y.c_nrow && Idx.equal_symbol x.c_oc y.c_oc
  && x.c_noc = y.c_noc && Idx.equal_symbol x.c_red y.c_red && x.c_nred = y.c_nred
  && phys_equal x.c_d y.c_d
  && List.equal Idx.equal_symbol x.c_d_syms y.c_d_syms
  && phys_equal x.c_a y.c_a && phys_equal x.c_b y.c_b && Bool.equal x.c_zeroed y.c_zeroed
  && Bool.equal x.c_fma y.c_fma

let detect_conv (llc : LL.t) : conv_site option =
  let site = detect_conv_affine llc in
  (if Lazy.force A.crosscheck_enabled then
     let procedural = detect_conv_procedural llc in
     match (procedural, site) with
     | None, None -> ()
     | Some p, Some n when conv_site_equal p n -> ()
     | _ ->
         (* invariant: the two matchers are one relation spelled twice; a divergence is a detection
            bug, never a property of the code being detected. *)
         raise
           (A.Crosscheck_divergence
              "Autotune.detect_conv crosscheck: the relation-based and procedural matchers diverge \
               — detection must be behavior-preserving"));
  Option.map site ~f:(fun site ->
      {
        site with
        c_a_round = LL.rounded_read_prec llc site.c_a;
        c_b_round = LL.rounded_read_prec llc site.c_b;
      })

let conv_operand_prec (site : conv_site) tn =
  read_prec ~a:site.c_a ~a_round:site.c_a_round ~b_round:site.c_b_round tn

(** {2 The enabling interchange (gh-ocannl-1183)}

    [classify_matmul] reads the contraction nest off the innermost end of the loop nest, which is
    how the forward pass lowers a product. Backprop does not: a weight gradient lowers as
    [for b, s, o, i: dW[o,i] += dy[b,s,o] * x[b,s,i]] (the contraction loops outermost) and a data
    gradient as [for b, s, o, i: dx[b,s,i] += dy[b,s,o] * w[o,i]] (the contraction loop between
    write loops), so not one backward contraction of a training step was ever a matmul site, and no
    tiled, register-tiled or tensorized sketch was ever seeded for the kernels a large batch is
    dominated by. The answer is the split-reduce precedent's (gh-ocannl-537): an adjacent-[Swap]
    chain that sinks the contraction loops below the write loops, each [Swap] confirmed [Op_legal]
    on the code it is applied to, after which the statement is re-detected on the interchanged code.
    Where the write loop owning the accumulator's minor axis is not the innermost write loop either
    (the tied lm_head's [wte.grad], attention's [v.grad], gh-ocannl-1325), the chain goes on to sink
    that loop below the other write loops. The chain is the prefix of every schedule built from such
    a site, so replaying it from the original code reproduces the code the site was detected on —
    and since [Swap] mints no symbol, the site's symbols name the same loops in both.

    Interchanging only reorders whole cells' sequences: for any one accumulator cell the contraction
    loops still run in their original relative order, so the interchanged code computes the same
    values bitwise. Sites the plain matcher finds, and segments the conv family claims, are left
    exactly as before (no prefix, the same seeds); the interchange only adds sites where neither
    family had one. *)

(* The adjacent-interchange chain taking a statement's loop nest [loops] (outermost first) to its
   write loops followed by its contraction loops, each group in its original relative order: the
   first contraction loop directly enclosing a write loop is swapped below it until none is. *)
let contraction_sink_swaps ~(is_write : Idx.symbol -> bool) (loops : Idx.symbol list) :
    (Idx.symbol * Idx.symbol) list =
  let rec step order swaps =
    let rec find = function
      | x :: (y :: _ as rest) -> if (not (is_write x)) && is_write y then Some (x, y) else find rest
      | _ -> None
    in
    match find order with
    | None -> List.rev swaps
    | Some (x, y) ->
        let order =
          List.concat_map order ~f:(fun s ->
              if Idx.equal_symbol s x then [ y ] else if Idx.equal_symbol s y then [ x ] else [ s ])
        in
        step order ((x, y) :: swaps)
  in
  step loops []

(* The second half of the chain (gh-ocannl-1325): [classify_matmul] also wants the write loop owning
   the accumulator's minor axis innermost among the write loops, and backprop does not always lower
   it there. The tied lm_head's [wte.grad[e,v] += logits.grad[b,s,v] * x[b,s,e]] runs its write
   loops [v, e] (the forward product's order) and attention's [v.grad[b,t,h,d] += softmax[b,s,h,t] *
   y.grad[b,s,h,d]] runs [b, h, d, t], so after the contraction sink neither is a site. Given the
   order the sink leaves ([write loops @ contraction loops]), the adjacent swaps moving that owner
   [minor] below the write loops after it, which keep their relative order. Nothing when [minor] is
   already the innermost write loop, so every chain that was a site before is unchanged. Like the
   sink, it reorders whole cells' sequences only. *)
let minor_owner_sink_swaps ~(is_write : Idx.symbol -> bool) ~(minor : Idx.symbol)
    (sunk : Idx.symbol list) : (Idx.symbol * Idx.symbol) list =
  match
    List.drop_while (List.filter sunk ~f:is_write) ~f:(fun s -> not (Idx.equal_symbol s minor))
  with
  | _ :: below -> List.map below ~f:(fun inner -> (minor, inner))
  | [] -> []

(* The interchange enabling the first statement of [opt] that is an accumulation of a product of two
   reads but whose contraction loops are not its innermost suffix, or whose minor-axis write loop is
   not its innermost write loop: the chain, and the code it produces, once every [Swap] is
   [Op_legal] and the interchanged code is a matmul site. *)
let matmul_interchange (opt : LL.optimized) : (Sched.schedule * LL.optimized * matmul_site) option =
  let candidate stmt =
    match serial_nest_of stmt with
    | (_ :: _ :: _ :: _ as loops), LL.Set { tn = d; idcs = di; llsc; _ } -> (
        let gets = collect_gets llsc in
        let is_d_read (tn, idcs) = phys_equal tn d && Idx.Index_vec.equal idcs di in
        match List.partition_tf gets ~f:is_d_read with
        | _ :: _, [ _; _ ] ->
            let is_write s = Idx.Index_vec.exists di ~f:(Idx.axis_index_mentions_symbol s) in
            let order = List.map loops ~f:fst in
            let sink = contraction_sink_swaps ~is_write order in
            let sunk = List.filter order ~f:is_write @ List.filter order ~f:(Fn.non is_write) in
            let minor =
              match Idx.Index_vec.to_list di |> List.last with
              | Some (Idx.Iterator s) when Option.is_some (unit_axis di s) -> Some s
              | _ -> None
            in
            let swaps =
              sink
              @ Option.value_map minor ~default:[] ~f:(fun minor ->
                  minor_owner_sink_swaps ~is_write ~minor sunk)
            in
            if List.is_empty swaps then None
            else Some (List.map swaps ~f:(fun (outer, inner) -> Sched.Swap { outer; inner }))
        | _ -> None)
    | _ -> None
  in
  let legal ops =
    (* [?facts] omitted: [matmul_interchange] checks [Swap]-only chains. *)
    let verdicts = Sched.schedule_legality opt ops in
    List.length verdicts = List.length ops
    && List.for_all verdicts ~f:(fun (_, v) -> Sched.equal_op_verdict v Sched.Op_legal)
  in
  List.find_map
    (strip_stmts (LL.flat_lines [ opt.LL.llc ]))
    ~f:(fun stmt ->
      match candidate stmt with
      | Some ops when legal ops -> (
          match Sched.apply_classified ops opt with
          | Ok swapped ->
              Option.map (detect_matmul swapped.LL.llc) ~f:(fun site -> (ops, swapped, site))
          | Error _ -> None)
      | _ -> None)

(* The matmul site of [opt] as every seeding and schedule-construction entry point sees it: the
   site, the enabling-interchange prefix its schedules carry, and the code it was detected on (the
   interchanged code when the prefix is nonempty). A conv site takes precedence over an interchanged
   one, so the conv family keeps every segment it claimed before. *)
let detect_matmul_canonical (opt : LL.optimized) :
    (matmul_site * Sched.schedule * LL.optimized) option =
  match detect_matmul opt.LL.llc with
  | Some site -> Some (site, [], opt)
  | None ->
      if Option.is_some (detect_conv opt.LL.llc) then None
      else
        Option.map (matmul_interchange opt) ~f:(fun (prefix, swapped, site) ->
            (site, prefix, swapped))

(** {2 The reduction sink (gh-ocannl-1348)}

    Backprop lowers a reduction over the batch into a small output — a bias or layer-norm parameter
    gradient — as [for b, s, o: db[o] += dy[b,s,o]], its reduction loops outermost. The default GPU
    preset maps [o] to hardware below the serial [b] and [s] loops, so every thread reads and writes
    its device-memory cell once per reduction step: code generation localizes an accumulator only
    over a nest of reduction loops BELOW the cell's own loops. The same adjacent-[Swap] chain as the
    enabling interchange above ({!contraction_sink_swaps}) sinks the reduction loops below the write
    loops; the preset then maps the write loops and the localizer keeps the accumulator in a
    register for the whole reduction.

    Values are unchanged bitwise where the accumulator's index map is injective in the write loops
    (each a plain [Iterator] owning its own axis): one cell is then one tuple of write-loop values,
    and its contributions arrive in the reduction loops' original relative order, which the chain
    keeps. A statement whose cell a reduction loop's [Affine] or [Concat] index also moves (a
    convolution's input gradient, an embedding's scattered rows) is left alone, as is one whose
    storage precision is narrower than its accumulator's: localized, it would round once where the
    default rounds after every step. *)

let reduction_sink ~(accum_prec : Ir.Ops.prec -> Ir.Ops.prec) (opt : LL.optimized) : Sched.schedule
    =
  let candidate stmt =
    match serial_nest_of stmt with
    | (_ :: _ :: _ as loops), LL.Set { tn = d; idcs = di; llsc; _ } ->
        let order = List.map loops ~f:fst in
        let is_write s = Idx.Index_vec.exists di ~f:(Idx.axis_index_mentions_symbol s) in
        let plain s = Idx.Index_vec.count di ~f:(Idx.equal_axis_index (Idx.Iterator s)) = 1 in
        let self_read (tn, idcs) = phys_equal tn d && Idx.Index_vec.equal idcs di in
        let d_prec = Lazy.force d.Ir.Tnode.storage_prec in
        if
          List.exists (collect_gets llsc) ~f:self_read
          && List.for_all order ~f:(fun s -> (not (is_write s)) || plain s)
          && Ir.Ops.equal_prec (accum_prec d_prec) d_prec
        then contraction_sink_swaps ~is_write order
        else []
    | _ -> []
  in
  (* Statement by statement, each chain confirmed [Op_legal] after the chains kept before it, so a
     statement the oracle cannot clear costs only its own interchange. *)
  let legal ops =
    (* [?facts] omitted: [reduction_sink] checks [Swap]-only chains. *)
    let verdicts = Sched.schedule_legality opt ops in
    List.length verdicts = List.length ops
    && List.for_all verdicts ~f:(fun (_, v) -> Sched.equal_op_verdict v Sched.Op_legal)
  in
  List.fold
    (strip_stmts (LL.flat_lines [ opt.LL.llc ]))
    ~init:[]
    ~f:(fun kept stmt ->
      match candidate stmt with
      | [] -> kept
      | chain ->
          let ops = kept @ List.map chain ~f:(fun (outer, inner) -> Sched.Swap { outer; inner }) in
          if legal ops then ops else kept)
