(* gh-ocannl-343 / task-73617488: end-to-end test for the one-hot embedding optimization.

   The embedding lookup [emb[b,o] = C[o, ids[b]]] is written logically as a one-hot reduction [emb =
   C * (range vocab == ids)]. [rewrite_one_hot_reductions] collapses the vocabulary loop into a
   guarded [Get_dynamic]. task-73617488 makes this fire under the default [virtualize_max_visits =
   1] via a narrow virtualizer exemption for one-hot selector producers.

   Pinned invariants: - Forward equivalence: the logical one-hot embedding equals a direct gather of
   table rows. - Optimization observability: the optimized low-level IR contains [Get_dynamic] and
   no reduction loop over the vocabulary axis. - Out-of-bounds: an index outside [0, vocab) yields a
   zero embedding row (one-hot semantics). - Read tracking: the index tensor is a routine input of
   the optimized gather. - Fallback: an ordinary (non one-hot) contraction is left unchanged (no
   [Get_dynamic]). - Negative (task-73617488): non-one-hot complex pointwise tensors still respect
   [max_visits]. *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
module LL = Ir.Low_level

(* task-73617488: the gather rewrite now fires under the default max_visits = 1; no override. *)
let () = assert (LL.virtualize_settings.max_visits = 1)

(* Keep the generated C-family source in [build_files/<name>_fwd.c] so we can inspect it. *)
let () = Utils.settings.output_debug_files_in_build_directory <- true
let vocab = 4
let embed = 3
let backend_name = String.lowercase (Utils.get_global_arg ~arg_name:"backend" ~default:"")

module Generated = Test_utils.Generated

let () = Generated.init ~backend_name

(* Every kernel here is compiled on an explicit [Context.cpu ()] lineage, so the artifacts are the C
   backend's regardless of the run's configured backend: the reads below pin [.c] rather than
   deriving the extension from the configured backend. *)

(* Embedding table C with C[o,i] = o*vocab + i, so row i (over the input axis) is distinctive. *)
let cvals = Array.init (embed * vocab) ~f:Float.of_int
let approx_tol _ = 1e-4

(* The first [n] cells of a readback, and the cells after them: a batch's in-range rows and the zero
   rows that follow. *)
let head a n = Array.sub a ~pos:0 ~len:n
let tail a n = Array.sub a ~pos:n ~len:(Array.length a - n)
let zeros a = Array.create ~len:(Array.length a) 0.

(* Lower the (shape-forced) forward comp and report (#Get_dynamic, #For_loop, index-tensor-is-input,
   #Trunc). The [Trunc] count distinguishes the guard flavors: float-prec ids need the integrality
   check [idx == trunc(idx)]; integer-prec ids must not emit it. *)
let inspect (t : Tensor.t) (index_tn : Ir.Tnode.t) : int * int * bool * int =
  let comp = t.Tensor.forward in
  let optim_ctx = LL.empty_optimize_ctx () in
  let opt =
    Ir.Assignments.lower optim_ctx ~unoptim_ll_source:None ~ll_source:None ~cd_source:None
      ~name:"onehot_probe" [] comp.Ir.Assignments.asgns
  in
  let dyn = ref 0 and loops = ref 0 and index_read = ref false and truncs = ref 0 in
  (* Does scalar [s] read [index_tn] via a plain [Get]? Exercises that traversals descend into a
     [Get_dynamic]'s [dyn_value] sub-expression (gh-343 read-tracking). *)
  let rec reads_index (s : LL.scalar_t) =
    match s with
    | Get (g, _) -> Ir.Tnode.equal g index_tn
    | Get_dynamic { dyn_value = v, _; _ } -> reads_index v
    | Local_scope { body; _ } -> proc_reads body
    | Ternop (_, (a, _), (b, _), (c, _)) -> reads_index a || reads_index b || reads_index c
    | Binop (_, (a, _), (b, _)) -> reads_index a || reads_index b
    | Unop (_, (a, _)) -> reads_index a
    | Round_read (r, _) -> reads_index (LL.scalar_of_read r)
    | _ -> false
  and proc_reads (llc : LL.t) =
    match llc with
    | LL.Seq (a, b) -> proc_reads a || proc_reads b
    | For_loop { body; _ } -> proc_reads body
    | Set { llsc; _ } -> reads_index llsc
    | Set_from_vec { arg = s, _; _ } -> reads_index s
    | Set_local (_, s) -> reads_index s
    | _ -> false
  in
  let rec proc (llc : LL.t) =
    match llc with
    | LL.Seq (a, b) ->
        proc a;
        proc b
    | For_loop { body; _ } ->
        Int.incr loops;
        proc body
    | Set { llsc; _ } -> scal llsc
    | Set_from_vec { arg = s, _; _ } -> scal s
    | Set_local (_, s) -> scal s
    | _ -> ()
  and scal (s : LL.scalar_t) =
    match s with
    | Get_dynamic { dyn_value = v, _; _ } ->
        Int.incr dyn;
        if reads_index v then index_read := true;
        scal v
    | Local_scope { body; _ } -> proc body
    | Ternop (_, (a, _), (b, _), (c, _)) ->
        scal a;
        scal b;
        scal c
    | Binop (_, (a, _), (b, _)) ->
        scal a;
        scal b
    | Unop (op, (a, _)) ->
        (match op with Ir.Ops.Trunc -> Int.incr truncs | _ -> ());
        scal a
    | Round_read (r, _) -> scal (LL.scalar_of_read r)
    | _ -> ()
  in
  proc opt.LL.llc;
  (!dyn, !loops, !index_read, !truncs)

let build_embedding id_values =
  let ids =
    TDSL.ndarray id_values ~label:[ "ids" ]
      ~batch_dims:[ Array.length id_values ]
      ~output_dims:[] ()
  in
  let c = TDSL.ndarray cvals ~label:[ "C" ] ~input_dims:[ vocab ] ~output_dims:[ embed ] () in
  let classes = TDSL.range vocab in
  let%op one_hot = classes = ids in
  let%op embedded = c * one_hot in
  (ids, embedded)

open Verdict.Claims

(* [Train.forward_once], with [t]'s value prefilled off every value the routine writes between the
   compile and the run: a fresh device buffer is already zero, so a zero row the routine never wrote
   would read as one it did (gh-ocannl-1625). These embeddings contain only 0..11, so positive 100+k
   distinguishes every missing write while fitting the uint32 output inferred from integer IDs
   (gh-ocannl-2144). *)
let forward_prefilled ctx (t : Tensor.t) =
  let ctx, routine = Train.to_routine ctx Train.IDX.empty (Train.forward t) in
  let n = Ir.Tnode.num_elems t.Tensor.value in
  let ctx =
    Context.set_values ctx t.Tensor.value (Array.init n ~f:(fun k -> 100. +. Float.of_int k))
  in
  Context.run ctx routine

let () =
  (* --- Forward equivalence + observability (in-range indices) --- Run first so the forward comp is
     fully assembled and memory modes are fixed, then re-lower the same graph to inspect the
     optimized IR. *)
  let id_values = [| 1.; 3.; 0. |] in
  let ids, embedded = build_embedding id_values in
  let ctx = Context.cpu () in
  (* [build_embedding] is called twice more below, and each of those forward passes recompiles the
     routine [embedded_fwd] over this one's artifact. Arming makes the read below provenance-checked
     rather than order-dependent: it sees this compile's kernel or nothing. *)
  Generated.arm ~ext:".c" "embedded_fwd";
  let ctx = Train.forward_once ctx embedded in
  let got = Context.get_values ctx embedded.Tensor.value in
  let dyn, loops, index_is_input, truncs = inspect embedded ids.Tensor.value in
  (* expected: emb[b,o] = C[o, ids[b]] = o*vocab + ids[b] *)
  let expected =
    Array.concat_map id_values ~f:(fun idf ->
        Array.init embed ~f:(fun o -> Float.of_int ((o * vocab) + Int.of_float idf)))
  in
  p_close "forward equals direct gather of table rows" got expected ~tol:approx_tol;
  p "optimized IR contains a Get_dynamic gather" (dyn >= 1);
  (* The logical embedding nests batch x output x vocab loops; after the rewrite the vocabulary
     reduction loop is gone, leaving only the 2 batch/output loops (the small literals are inlined
     as constant fills, contributing no loops). *)
  p "vocabulary reduction loop is eliminated" (loops <= 2);
  p "gather's dynamic index reads the token-id tensor" index_is_input;
  (* Positive control for the integer-ids section below: float-precision ids DO carry the
     integrality check in the optimized IR. *)
  p "float ids: guard contains the integrality Trunc" (truncs > 0);
  (* Proposal AC: the generated C for the optimized kernel contains a guarded dynamic table read and
     no reduction loop over the vocabulary axis. The dynamic index renders as a cast to
     [Ops.index_prec ()] (signed: int under default settings, long long under large_models --
     docs/design/signed-index-precision.md) inside a ternary guard; a vocabulary loop would iterate
     up to [vocab - 1] ([<= 3] here), which is distinct from the batch/output loop bounds ([<= 2]).
     Note: [iprec] (the precision of the index value expression) comes from the IDs tensor's
     precision verbatim (default: single/float32, exact for integers up to 2^24). For very large
     vocabularies, callers should use double-precision IDs so the value survives to the widened cast
     without prior float-rounding loss. *)
  (let c = Generated.read ~ext:".c" "embedded_fwd" in
   (* The cast is to Ops.index_prec () = int (default) or long long (large_models). *)
   let has_index_prec_cast =
     String.is_substring c ~substring:"((int)(" || String.is_substring c ~substring:"((long long)("
   in
   p "generated C contains a guarded dynamic table read"
     (has_index_prec_cast && String.is_substring c ~substring:"?");
   p "generated C has no vocabulary reduction loop" (not (String.is_substring c ~substring:"<= 3")));

  (* --- Out-of-bounds index yields a zero embedding row --- *)
  let oob = [| 1.; Float.of_int vocab (* == vocab, out of [0,vocab) *) |] in
  let _ids2, embedded2 = build_embedding oob in
  let ctx2 = Context.cpu () in
  let ctx2 = forward_prefilled ctx2 embedded2 in
  let got2 = Context.get_values ctx2 embedded2.Tensor.value in
  let row1 = Array.init embed ~f:(fun o -> Float.of_int ((o * vocab) + 1)) in
  p_close "in-range row of OOB batch is correct" (head got2 embed) row1 ~tol:approx_tol;
  p_close "out-of-range index gives a zero embedding row" (tail got2 embed)
    (zeros (tail got2 embed))
    ~tol:approx_tol;

  (* --- Fractional index yields a zero row (one-hot semantics: every [k == 1.5] is false). The
     guard's integrality check ([idx == trunc(idx)]) must reject it rather than gather row 1. --- *)
  let frac = [| 2.; 1.5 |] in
  let _ids3, embedded3 = build_embedding frac in
  let ctx_f = Context.cpu () in
  let ctx_f = forward_prefilled ctx_f embedded3 in
  let got3 = Context.get_values ctx_f embedded3.Tensor.value in
  let row2 = Array.init embed ~f:(fun o -> Float.of_int ((o * vocab) + 2)) in
  p_close "integer row of fractional batch is correct" (head got3 embed) row2 ~tol:approx_tol;
  p_close "fractional index gives a zero embedding row" (tail got3 embed)
    (zeros (tail got3 embed))
    ~tol:approx_tol;

  (* --- Fallback: an ordinary matmul (not a one-hot reduction) is not rewritten --- *)
  let a =
    TDSL.ndarray
      (Array.create ~len:(2 * vocab) 1.)
      ~label:[ "A" ] ~input_dims:[ vocab ] ~output_dims:[ 2 ] ()
  in
  let x = TDSL.ndarray (Array.create ~len:vocab 2.) ~label:[ "x" ] ~output_dims:[ vocab ] () in
  let%op plain = a * x in
  let ctx3 = Context.cpu () in
  let ctx3 = Train.forward_once ctx3 plain in
  ignore (Context.get_values ctx3 plain.Tensor.value : float array);
  let dyn_plain, _, _, _ = inspect plain x.Tensor.value in
  p "ordinary matmul is not rewritten to Get_dynamic" (dyn_plain = 0);

  (* --- Helper migration: Nn_blocks.one_hot_of_int_list is now logical (no dense host data) but
     still produces the correct one-hot values, and class_ids_of_int_list keeps compact IDs. --- *)
  let id_list = [ 1; 3 ] in
  let oh = Ocannl.Nn_blocks.one_hot_of_int_list ~num_classes:vocab id_list in
  let ctx4 = Context.cpu () in
  let ctx4 = Train.forward_once ctx4 oh in
  let oh_vals = Context.get_values ctx4 oh.Tensor.value in
  let oh_expected =
    Array.concat_map (Array.of_list id_list) ~f:(fun idx ->
        Array.init vocab ~f:(fun k -> if k = idx then 1. else 0.))
  in
  p_close "logical one_hot_of_int_list matches a dense one-hot" oh_vals oh_expected ~tol:approx_tol;
  let cids = Ocannl.Nn_blocks.class_ids_of_int_list id_list in
  let ctx5 = Context.cpu () in
  let ctx5 = Train.forward_once ctx5 cids in
  let cid_vals = Context.get_values ctx5 cids.Tensor.value in
  p_close "class_ids_of_int_list stores compact ids" cid_vals
    (Array.of_list_map id_list ~f:Float.of_int)
    ~tol:approx_tol;

  (* --- Integer-precision ids: [class_ids_of_int_list] stores uint32 IDs and [one_hot_of_ids] flows
     the integer precision into the gather (threefry-style backward precision). The guard then needs
     no integrality check ([Trunc]) -- integer values cannot be fractional -- and, being unsigned,
     no lower bound. Out-of-range must still yield a zero row via the upper bound. --- *)
  let ids_int = Nn_blocks.class_ids_of_int_list [ 1; 3; 0; vocab (* out of [0, vocab) *) ] in
  let c_int =
    TDSL.ndarray cvals ~label:[ "C_int" ] ~input_dims:[ vocab ] ~output_dims:[ embed ] ()
  in
  let%op embedded_int = c_int * Nn_blocks.one_hot_of_ids ~num_classes:vocab ids_int in
  let ctx6 = Context.cpu () in
  let ctx6 = forward_prefilled ctx6 embedded_int in
  let got_int = Context.get_values ctx6 embedded_int.Tensor.value in
  let expected_int =
    Array.concat_map [| 1; 3; 0 |] ~f:(fun idx ->
        Array.init embed ~f:(fun o -> Float.of_int ((o * vocab) + idx)))
  in
  p_close "uint32 ids: forward equals direct gather of table rows"
    (head got_int (3 * embed))
    expected_int ~tol:approx_tol;
  p_close "uint32 ids: out-of-range id gives a zero embedding row"
    (tail got_int (3 * embed))
    (zeros (tail got_int (3 * embed)))
    ~tol:approx_tol;
  let dyn_int, _, _, truncs_int = inspect embedded_int ids_int.Tensor.value in
  p "uint32 ids: optimized IR contains a Get_dynamic gather" (dyn_int >= 1);
  p "uint32 ids: guard has no integrality Trunc" (truncs_int = 0);

  (* --- Negative-1 (task-73617488): non-Cmpeq complex tensors still obey max_visits ---
     [not_hot[b,k] = range[k] + ids_neg[b]] is complex (reads an accessing tensor) but NOT a one-hot
     [Cmpeq], so the virtualizer exemption does NOT apply: the tensor stays materialized
     ([Never_virtual]) and the vocabulary reduction loop survives in the consumer. *)
  let ids_neg =
    TDSL.ndarray [| 1.; 0. |] ~label:[ "ids_neg" ] ~batch_dims:[ 2 ] ~output_dims:[] ()
  in
  let c_neg =
    TDSL.ndarray cvals ~label:[ "C_neg" ] ~input_dims:[ vocab ] ~output_dims:[ embed ] ()
  in
  let classes_neg = TDSL.range vocab in
  let%op not_hot = classes_neg + ids_neg in
  let%op emb_neg = c_neg * not_hot in
  let ctx_neg = Context.cpu () in
  let ctx_neg = Train.forward_once ctx_neg emb_neg in
  ignore (Context.get_values ctx_neg emb_neg.Tensor.value : float array);
  let dyn_neg, loops_neg, _, _ = inspect emb_neg ids_neg.Tensor.value in
  p "non-one-hot complex tensor does not produce Get_dynamic" (dyn_neg = 0);
  (* Without the one-hot exemption the vocab reduction loop is NOT collapsed: batch + output loops
     are 2, so total > 2 means the vocabulary loop survived. *)
  p "non-one-hot complex tensor keeps the vocab reduction loop" (loops_neg > 2);

  (* --- Negative-2 (task-73617488): Cmpeq against a non-range input tensor is NOT exempted ---
     [not_hot2[b,k] = (arb_table[k] == ids_neg2[b])] is a Cmpeq, but [arb_table] is a plain input
     (not a range producer), so [is_range_producer = false] and the indirect arm of
     [is_one_hot_selector_assignment] correctly rejects it. [not_hot2] must stay [Never_virtual]
     (forced by the visit-count cap) rather than being incorrectly inlined. *)
  let arb_table =
    TDSL.ndarray (Array.init vocab ~f:Float.of_int) ~label:[ "arb_table" ] ~output_dims:[ vocab ] ()
  in
  let ids_neg2 =
    TDSL.ndarray [| 1.; 0. |] ~label:[ "ids_neg2" ] ~batch_dims:[ 2 ] ~output_dims:[] ()
  in
  let c_neg2 =
    TDSL.ndarray cvals ~label:[ "C_neg2" ] ~input_dims:[ vocab ] ~output_dims:[ embed ] ()
  in
  let%op not_hot2 = arb_table = ids_neg2 in
  let%op emb_neg2 = c_neg2 * not_hot2 in
  let ctx_neg2 = Context.cpu () in
  let ctx_neg2 = Train.forward_once ctx_neg2 emb_neg2 in
  (* The tensor [not_hot2] must be Never_virtual after compilation: the indirect arm uses
     [is_range_producer] to reject non-range inputs. If this fails the indirect check was too broad
     (allowed arbitrary inputs as a "range side"). The decision is recorded in the lineage's
     placements (context-scoped memory modes). *)
  p "non-range Cmpeq equality tensor stays Never_virtual"
    (Ir.Tnode.Placements.known_non_virtual (Context.placements ctx_neg2) not_hot2.Tensor.value)

(* --- AC 3: generated-C inspection for the large-index (> INT_MAX) path --- A real gather with
   vocab > 2^31 is impractical. Instead verify the full codegen chain statically with a
   double-precision IDs tensor whose first entry 2_200_000_000.0 exceeds INT_MAX (2_147_483_648).
   Two properties must hold: (1) IR level: [Get_dynamic.dyn_value] carries iprec = double — the
   index value is not truncated to float32 (exact only to 2^24 = 16M) before reaching the cast. (2)
   C level: the generated C declares [ids_wide] as [double*] and casts the dynamic index to
   [Ops.index_prec ()] — signed [((int)(] by default, [((long long)(] under large_models
   (docs/design/signed-index-precision.md). An out-of-range id never reaches the cast: the in-range
   guard's ternary short-circuits (here 2_200_000_000 >= vocab, so the row is zero), and tables
   genuinely needing indices past 2^31 require [large_models] by the per-node element-count contract
   enforced in [Tnode.create]. Mutation evidence: (1) fails if [Tensor.default_value_prec] is left
   at single/float32 (ids_wide.value.storage_prec = single → iprec = single → inner cast is (float)
   not (double)). Note: a 1-element IDs array is always inlined as a [Constant] literal by
   [low_level.scalar_precision], whose [Constant] arm defaults to [single]. We use 2 elements so
   [ids_wide] has backing storage and [Get(ids_tn)] carries its declared [double] prec. *)
let () =
  (* Temporarily widen the default tensor precision so [ids_wide] is stored as double. *)
  let saved_prec = !Tensor.default_value_prec in
  Tensor.default_value_prec := Ir.Ops.double;
  (* Two-element batch: [2_200_000_000.0] and [0.0]. The large value exceeds INT_MAX; using 2
     elements prevents scalar-constexpr inlining so ids_wide retains its double* backing. *)
  let ids_wide =
    TDSL.ndarray [| 2_200_000_000.0; 0. |] ~label:[ "ids_wide" ] ~batch_dims:[ 2 ] ~output_dims:[]
      ~top_down_prec:false ()
  in
  Tensor.default_value_prec := saved_prec;
  let c_wide =
    TDSL.ndarray cvals ~label:[ "C_wide" ] ~input_dims:[ vocab ] ~output_dims:[ embed ] ()
  in
  let classes_wide = TDSL.range vocab in
  let%op one_hot_wide = classes_wide = ids_wide in
  let%op emb_wide = c_wide * one_hot_wide in
  (* Run forward pass first (fixes memory modes, generates C); mirror the [inspect] pattern. *)
  let ctx_wide = Context.cpu () in
  let ctx_wide = Train.forward_once ctx_wide emb_wide in
  ignore (Context.get_values ctx_wide emb_wide.Tensor.value : float array);
  (* (1) Lower and scan IR to verify Get_dynamic.dyn_value carries iprec = double. This scan uses
     [Ir.Assignments.lower] just like the [inspect] helper above, called after [forward_once] so
     memory modes are already fixed. Mutation evidence: reverting [Tensor.default_value_prec] to
     [Ir.Ops.single] before creating [ids_wide] would change [ids_wide.value.storage_prec] from
     [double] to [single], making [iprec = single] here. *)
  let comp_wide = emb_wide.Tensor.forward in
  let optim_ctx_wide = LL.empty_optimize_ctx () in
  let opt_wide =
    Ir.Assignments.lower optim_ctx_wide ~unoptim_ll_source:None ~ll_source:None ~cd_source:None
      ~name:"onehot_probe_wide" [] comp_wide.Ir.Assignments.asgns
  in
  let found_iprec = ref None in
  let rec scan_scalar (s : LL.scalar_t) =
    begin match s with
    | LL.Get_dynamic { dyn_value = _, iprec; _ } -> found_iprec := Some iprec
    | LL.Local_scope { body; _ } -> scan_ll body
    | LL.Ternop (_, (a, _), (b, _), (c', _)) ->
        scan_scalar a;
        scan_scalar b;
        scan_scalar c'
    | LL.Binop (_, (a, _), (b, _)) ->
        scan_scalar a;
        scan_scalar b
    | LL.Unop (_, (a, _)) -> scan_scalar a
    | LL.Round_read (r, _) -> scan_scalar (LL.scalar_of_read r)
    | _ -> ()
    end
  and scan_ll (ll : LL.t) =
    begin match ll with
    | LL.Seq (a, b) ->
        scan_ll a;
        scan_ll b
    | LL.For_loop { body; _ } -> scan_ll body
    | LL.Set { llsc; _ } -> scan_scalar llsc
    | LL.Set_from_vec { arg = s, _; _ } -> scan_scalar s
    | LL.Set_local (_, s) -> scan_scalar s
    | _ -> ()
    end
  in
  scan_ll opt_wide.LL.llc;
  p "large-index (IR): Get_dynamic.dyn_value iprec is double, not float32"
    (match !found_iprec with Some prec -> Ir.Ops.equal_prec prec Ir.Ops.double | None -> false);
  (* (2) C-level inspection: emb_wide kernel is [emb_wide_fwd.c]. The dynamic-index cast must track
     [Ops.index_prec ()] (signed since docs/design/signed-index-precision.md), not some hardcoded
     type: under large_models the same arm renders [((long long)(]. *)
  let c = Generated.read ~ext:".c" "emb_wide_fwd" in
  p "large-index (C): ids_wide parameter declared as double*"
    (String.is_substring c ~substring:"double *restrict ids_wide");
  let has_index_prec_cast =
    String.is_substring c ~substring:"((int)(" || String.is_substring c ~substring:"((long long)("
  in
  p "large-index (C): dynamic index cast tracks the index precision" has_index_prec_cast
