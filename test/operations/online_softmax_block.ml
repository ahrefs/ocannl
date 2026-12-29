(* gh-ocannl-1003: the single-pass block fold of the online-softmax attention rewrite
   ([Ir.Online_softmax] under [online_softmax_block = B > 0]).

   The two-pass rewrite (test/operations/online_softmax.ml) turns the softmax normalizer into a
   per-row scan and hoists the probability read of the value contraction, which reads the scores a
   second time. The fold makes it ONE pass: per query row, a scan over the key blocks of [B]
   carrying the row's running max and sum, whose body computes the block's scores into a [B] tile by
   the score contraction and its scale/mask chain, rescales a [d_v] numerator tile and accumulates
   [probabilities * v] into it; the last key block writes the output.

   Every executed leg compares the fold against the SAME model composed and in the two-pass form
   (the session is reinitialized before each build, so the builds mint the same tensor ids and draw
   the same initializations). Device floats stay off the golden: the claims are two-sided tolerance
   comparisons, and the digits go to stderr.

   Legs: 1. parity over block sizes and sequence lengths -- dividing, with tails, a single key
   block, blocks of one -- with the structural pins (one scan per attention, over the key blocks,
   one carried pair; no [seq, seq] node written; the tiles never a routine argument); 2. the head
   width above the recompute cap: still no [seq, seq] buffer, the scores being read once; 3. the
   special values of the masked scores -- masked prefixes, fully masked rows (NaN, as composed),
   finite and lowest-finite fills, NaN and positive-infinity fills; 4. two stacked blocks; 5.
   rectangular attention on leaf tensors, queries and keys of different lengths and unequal head
   widths; 6. the member contract: idempotence, the analysis cache across sibling lowerings, the two
   facts the in-place tiles rest on (never virtual, by a structural rule; the scan body out of the
   schedule ops' reach), and the declines (an active dropout's shape, a reader of the row state the
   fold cannot move, scores that are no contraction), each falling back to the two-pass form; 7.
   training: the fold forward under the composed backward (treatment E of the gh-1002/1003 record)
   and under the fused one (treatment F); 8. device resolution before analysis and compilation, and
   structural agreement with an explicit block size; 9. observation intent and how it differs from
   optimizer placement. *)

open Base
open Stdio
module Train = Ocannl.Train
module Nn_blocks = Ocannl.Nn_blocks
open Ocannl.Nn_blocks.DSL_modules
open Verdict.Claims
module LL = Ir.Low_level
module Tn = Ir.Tnode
module Online_softmax = Ir.Online_softmax

let fast_math = Utils.get_global_flag ~default:false ~arg_name:"cc_backend_fast_math"
let backend_name = Utils.get_global_arg ~arg_name:"backend" ~default:""
let batch = 2
let d_model = 16
let heads = 2

(* Over (query [s], key [t]): causal, with the first [prefix] keys masked for every query at or past
   [prefix], and the first [dead] query rows masked entirely. *)
let mask ~seq ~prefix ~dead =
  NTDSL.init ~batch_alignment:`Suffix ~l:"mask" ~prec:Ir.Ops.single ~b:[ seq ] ~i:[ seq ] ~o:[]
    ~f:(function
      | [| s; t |] -> if s >= dead && s >= t && (t >= prefix || s < prefix) then 1. else 0.
      | _ -> assert false)
    ()

(* [layers] attention blocks over a ramp scaled into [0, 1) (a non-saturated softmax), residually
   stacked. *)
let model ?mask_fill ?(dead = 0) ~seq ~layers ~d_k ~prefix () =
  let x =
    TDSL.range_of_shape ~label:[ "x" ] ~batch_dims:[ batch; seq ] ~input_dims:[]
      ~output_dims:[ d_model ] ()
  in
  let scale = Float.of_int (batch * seq * d_model) in
  let%op x = x /. !.scale in
  let mask = mask ~seq ~prefix ~dead in
  let blocks =
    List.init layers ~f:(fun i ->
        Nn_blocks.multi_head_attention
          ~label:[ "attn" ^ Int.to_string i ]
          ~num_heads:heads ~d_k ~d_v:d_k ?mask_fill ())
  in
  List.fold blocks ~init:x ~f:(fun x block ->
      let%op y = x + block ~train_step:None ~mask x in
      y)

module Asgns = Ir.Assignments

let training_step params loss =
  let requests =
    List.map params ~f:(fun p -> ((Option.value_exn p.Tensor.diff).Tensor.grad, Tn.Materialize))
  in
  Asgns.with_requests requests (Train.grad_update loss)

let forward_comp (t : Tensor.t) = Asgns.with_requests (Ll_test.stored t.value) t.forward

let inspect ?(name = "probe") comp : LL.optimized =
  Asgns.lower_resolved ~unoptim_ll_source:None ~ll_source:None ~cd_source:None ~name []
    (Asgns.resolve_comp (LL.empty_optimize_ctx ()) comp)

(* A hand-edited lowering must protect the same roots in the rewrite and the optimizer. *)
let raw_in comp =
  let ctx = LL.empty_optimize_ctx () in
  let resolved = Asgns.resolve_comp ctx comp in
  let placements = Asgns.resolved_placements resolved in
  ({ ctx with placements }, Asgns.to_low_level ~placements (Asgns.resolved_code resolved))

let intent_root (ctx : LL.optimize_ctx) = Ir.Online_softmax.intent_root_of_placements ctx.placements
let rewrite_in ctx = Online_softmax.rewrite ~intent_root:(intent_root ctx)
let observe ctx tn = Ll_test.admit ~requests:[ (tn, Observe) ] ctx

let rec scan_list (llc : LL.t) =
  match llc with
  | LL.Scan_loop { to_; carried; body; _ } -> (to_, List.length carried) :: scan_list body
  | LL.Seq (a, b) -> scan_list a @ scan_list b
  | LL.For_loop { body; _ } | LL.If { body; _ } -> scan_list body
  | _ -> []

let scans_of llc = List.length (scan_list llc)

(* The minted tiles the fold writes: nodes labelled [block_...] with a buffer. *)
let is_tile (tn : Tn.t) = Test_utils.Node_lookup.has_head_prefix tn ~prefix:"block_"

let written (llc : LL.t) =
  LL.affine_accesses llc
  |> List.filter_map ~f:(fun (a : Tn.t Ir.Affine.access) -> Option.some_if a.a_write a.a_tn)
  |> Set.of_list (module Tn)

let tiles llc = Set.filter (written llc) ~f:is_tile

(* The written nodes with two axes of extent [extent]: the attention's [seq, seq] intermediates (a
   tile has the block's extents, which a block covering the whole sequence makes [seq, seq] too). *)
let square_buffers ~extent llc =
  Set.filter (written llc) ~f:(fun tn ->
      (not (is_tile tn)) && Array.count (Tn.dims_array tn) ~f:(fun d -> d = extent) >= 2)

type run = {
  values : float array;
  optimized : LL.optimized;
  interface : Set.M(Tn).t;  (** The forward routine's arguments. *)
}

let with_gates ~on ~block f =
  Online_softmax.set_enabled (Some on);
  Online_softmax.set_block (Some block);
  Exn.protect ~f ~finally:(fun () ->
      Online_softmax.set_enabled None;
      Online_softmax.set_block None;
      Online_softmax.set_backward_enabled None)

let forward ?mask_fill ?dead ?(layers = 1) ?(d_k = 8) ?(prefix = 0) ~on ~block ~seq () =
  Tensor.unsafe_reinitialize ();
  with_gates ~on ~block (fun () ->
      let t = model ?mask_fill ?dead ~seq ~layers ~d_k ~prefix () in
      let ctx = Train.init_params (Context.auto ()) Ir.Indexing.Empty t in
      let captured = ref None in
      let ctx, routine =
        Context.compile ~name:"osb_forward"
          ~kernels_transform:(fun o ->
            captured := Some o;
            Ir.Schedule.default_schedule ~facts:(Context.backend_facts ctx)
              ~limits:(Context.hardware_limits ctx) ~static_indices:[] o)
          ctx (Train.forward t) Ir.Indexing.Empty
      in
      let ctx = Context.run ctx routine in
      let values = Context.get_values ctx t.Tensor.value in
      {
        values;
        optimized = Option.value_exn !captured;
        interface = Set.union routine.Context.inputs routine.Context.outputs;
      })

let close_tol ~tol w = Float.(tol *. max 1. (abs w))

let report label (got : float array) =
  eprintf "%s: %s (not part of the golden)\n%!" label
    (String.concat ~sep:" "
       (Array.to_list (Array.map (Array.sub got ~pos:0 ~len:6) ~f:(Printf.sprintf "%.9g"))))

let ceil_div a b = (a + b - 1) / b

(* Values equal within [tol] where both are numbers, and NaN in the same cells: a cell NaN on both
   sides compares as zero on both, while a NaN on one side only fails [Verdict.within]. *)
let agree ~tol name got want =
  let both_nan i =
    Array.length got = Array.length want && Float.is_nan got.(i) && Float.is_nan want.(i)
  in
  let blank a = Array.mapi a ~f:(fun i x -> if both_nan i then 0. else x) in
  Verdict.within name (blank got) (blank want) ~tol:(close_tol ~tol)

let () =
  eprintf "backend: %s (not part of the golden)\n%!" backend_name;
  printf "--- run under cc_backend_fast_math=%b ---\n" fast_math;
  printf "--- leg 1: parity over block sizes and sequence lengths ---\n";
  List.iter
    [ (24, [ 1; 8; 16; 32; 5 ]); (7, [ 3; 8 ]); (20, [ 8 ]) ]
    ~f:(fun (seq, blocks) ->
      let composed = forward ~on:false ~block:0 ~seq () in
      let two_pass = forward ~on:true ~block:0 ~seq () in
      report (Printf.sprintf "seq %d composed" seq) composed.values;
      p
        (Printf.sprintf "seq %d: the two-pass form has one scan and no tile" seq)
        (scans_of two_pass.optimized.LL.llc = 1 && Set.is_empty (tiles two_pass.optimized.LL.llc));
      List.iter blocks ~f:(fun block ->
          let fold = forward ~on:true ~block ~seq () in
          let what = Printf.sprintf "seq %d, block %d" seq block in
          report what fold.values;
          let b = Int.min block seq in
          p
            (Printf.sprintf "%s: one scan, over the %d key blocks, carrying one pair" what
               (ceil_div seq b))
            (Poly.equal (scan_list fold.optimized.LL.llc) [ (ceil_div seq b - 1, 2) ]);
          p (what ^ ": the fold writes its two tiles") (Set.length (tiles fold.optimized.LL.llc) = 2);
          p_none (what ^ ": no tile is a routine argument") (Set.to_list fold.interface) ~f:is_tile;
          p
            (what ^ ": no seq^2-sized node is written")
            (Set.is_empty (square_buffers ~extent:seq fold.optimized.LL.llc));
          p_close
            (what ^ ": matches the composed output within 1e-5 relative")
            fold.values composed.values ~tol:(close_tol ~tol:1e-5);
          p_close
            (what ^ ": matches the two-pass output within 1e-5 relative")
            fold.values two_pass.values ~tol:(close_tol ~tol:1e-5)));

  printf "--- leg 2: head width above the recompute cap ---\n";
  let seq = 24 and d_k = 32 in
  let composed = forward ~on:false ~block:0 ~seq ~d_k () in
  let two_pass = forward ~on:true ~block:0 ~seq ~d_k () in
  let fold = forward ~on:true ~block:8 ~seq ~d_k () in
  printf "seq^2 buffers: composed %d, two-pass %d, fold %d\n"
    (Set.length (square_buffers ~extent:seq composed.optimized.LL.llc))
    (Set.length (square_buffers ~extent:seq two_pass.optimized.LL.llc))
    (Set.length (square_buffers ~extent:seq fold.optimized.LL.llc));
  p "the two-pass form stores the scores, read twice"
    (Set.length (square_buffers ~extent:seq two_pass.optimized.LL.llc) = 1);
  p "the fold reads the scores once, from its tile: no seq^2 buffer"
    (Set.is_empty (square_buffers ~extent:seq fold.optimized.LL.llc));
  p_close "the fold matches the composed output within 1e-5 relative" fold.values composed.values
    ~tol:(close_tol ~tol:1e-5);

  printf "--- leg 3: special values of the masked scores, against the composed form ---\n";
  let lowest = -3.4028234663852886e38 in
  List.iter
    [
      ("masked key prefixes", None, 3, 0, `Finite);
      ("fully masked rows at -inf", None, 0, 2, `Nan_rows);
      ("fully masked rows at a finite fill", Some (-1e4), 0, 2, `Finite);
      ("fully masked rows at the lowest finite fill", Some lowest, 2, 2, `Finite);
      ("a NaN fill", Some Float.nan, 3, 0, `Nan_rows);
      ("a positive-infinity fill", Some Float.infinity, 3, 0, `Nan_rows);
    ]
    ~f:(fun (what, mask_fill, prefix, dead, expect) ->
      List.iter [ 8; 5 ] ~f:(fun block ->
          let seq = 20 in
          let composed = forward ?mask_fill ~dead ~prefix ~on:false ~block:0 ~seq () in
          let fold = forward ?mask_fill ~dead ~prefix ~on:true ~block ~seq () in
          let what = Printf.sprintf "%s, block %d" what block in
          report (what ^ " composed") composed.values;
          report (what ^ " fold") fold.values;
          (match expect with
          | `Finite ->
              p_all
                (what ^ ": every composed output is finite")
                (Array.to_list composed.values) ~f:Float.is_finite
          | `Nan_rows ->
              p
                (what ^ ": the composed output has NaN rows")
                (Array.exists composed.values ~f:Float.is_nan));
          let label =
            what ^ ": the fold is NaN exactly where the composed form is, and within 1e-5 elsewhere"
          in
          p label (agree ~tol:1e-5 label fold.values composed.values)));

  printf "--- leg 4: two stacked blocks ---\n";
  let seq = 20 in
  let composed = forward ~layers:2 ~on:false ~block:0 ~seq () in
  let fold = forward ~layers:2 ~on:true ~block:8 ~seq () in
  p "two scans" (scans_of fold.optimized.LL.llc = 2);
  p "no seq^2-sized node is written"
    (Set.is_empty (square_buffers ~extent:seq fold.optimized.LL.llc));
  p_close "matches the composed output within 1e-5 relative" fold.values composed.values
    ~tol:(close_tol ~tol:1e-5)

(* --- Leg 5: rectangular attention on leaf tensors. --- *)

let wave salt idcs =
  Float.sin
    (Array.foldi idcs ~init:salt ~f:(fun i acc x ->
         acc +. (Float.of_int ((i + 2) * (x + 1)) *. 0.37)))

let rect ~on ~block ~sq ~sk =
  Tensor.unsafe_reinitialize ();
  with_gates ~on ~block (fun () ->
      let leaf name salt ~b ~o = NTDSL.init ~l:name ~prec:Ir.Ops.single ~b ~o ~f:(wave salt) () in
      let q = leaf "q" 0.1 ~b:[ sq ] ~o:[ 2; 3 ] in
      let k = leaf "k" 0.2 ~b:[ sk ] ~o:[ 2; 3 ] in
      let v = leaf "v" 0.3 ~b:[ sk ] ~o:[ 2; 5 ] in
      let mask =
        NTDSL.init ~batch_alignment:`Suffix ~l:"rect_mask" ~prec:Ir.Ops.single ~b:[ sq ] ~i:[ sk ]
          ~o:[]
          ~f:(function [| s; t |] -> if (s + t) % 4 <> 3 then 1. else 0. | _ -> assert false)
          ()
      in
      let%op scores =
        (q +* k " ... s | h d; ... t | h d => ... s | t -> h" [ "h"; "d" ]) /. sqrt (dim d)
      in
      let%op masked = where mask scores !.Float.neg_infinity in
      let weights = Nn_blocks.softmax ~spec:" ... | t -> ..." () masked in
      let%op o = weights +* v " ... s | t -> h; ... t | h e => ... s | h e" [ "e" ] in
      let ctx = Train.forward_once (Context.auto ()) o in
      let values = Context.get_values ctx o.Tensor.value in
      (values, inspect (forward_comp o)))

let () =
  printf "--- leg 5: rectangular attention, queries and keys of different lengths ---\n";
  List.iter
    [ (9, 13, 4); (13, 9, 4); (9, 13, 16); (6, 11, 1) ]
    ~f:(fun (sq, sk, block) ->
      let composed, _ = rect ~on:false ~block:0 ~sq ~sk in
      let fold, optimized = rect ~on:true ~block ~sq ~sk in
      let what = Printf.sprintf "%d queries, %d keys, block %d" sq sk block in
      report what fold;
      let b = Int.min block sk in
      p
        (Printf.sprintf "%s: one scan over the %d key blocks" what (ceil_div sk b))
        (Poly.equal (scan_list optimized.LL.llc) [ (ceil_div sk b - 1, 2) ]);
      p_close
        (what ^ ": matches the composed output within 1e-5 relative")
        fold composed ~tol:(close_tol ~tol:1e-5))

(* --- Leg 6: the member contract, and what the fold declines. --- *)

(* [stmts] with [extra] inserted ahead of the first statement satisfying [before]. *)
let insert_before (llc : LL.t) ~before extra =
  let stmts = LL.flat_lines [ llc ] in
  let pos = Option.value_exn (List.findi stmts ~f:(fun _ s -> before s)) |> fst in
  LL.unflat_lines (List.take stmts pos @ extra @ List.drop stmts pos)

let label_is name (tn : Tn.t) = Test_utils.Node_lookup.has_name tn name

(* Whether [stmt] reads the node named [name] (the value pass reads the probabilities). *)
let reads_node name stmt =
  List.exists (LL.affine_accesses stmt) ~f:(fun (a : Tn.t Ir.Affine.access) ->
      (not a.a_write) && label_is name a.a_tn)

let map_gets ~f (s : LL.scalar_t) : LL.scalar_t =
  let rec stmt (c : LL.t) : LL.t = LL.map_stmt_children ~stmt ~scalar:go c
  and read (r : LL.read) : LL.read =
    match r with
    | LL.Read_get (tn, idcs) ->
        let tn, idcs = f tn idcs in
        LL.Read_get (tn, idcs)
    | _ -> LL.map_read_children ~stmt ~scalar:go ~read r
  and go (s : LL.scalar_t) : LL.scalar_t =
    match s with
    | LL.Get (tn, idcs) ->
        let tn, idcs = f tn idcs in
        LL.Get (tn, idcs)
    | _ -> LL.map_scalar_children ~stmt ~scalar:go ~read s
  in
  go s

let rec map_sets ~f (llc : LL.t) : LL.t =
  match llc with
  | LL.Seq (a, b) -> LL.Seq (map_sets ~f a, map_sets ~f b)
  | LL.For_loop fl -> LL.For_loop { fl with body = map_sets ~f fl.body }
  | LL.Set s -> LL.Set { s with llsc = map_gets ~f s.llsc }
  | other -> other

let rec replace_node ~from ~into (llc : LL.t) : LL.t =
  match llc with
  | LL.Seq (a, b) -> LL.Seq (replace_node ~from ~into a, replace_node ~from ~into b)
  | LL.For_loop fl -> LL.For_loop { fl with body = replace_node ~from ~into fl.body }
  | LL.Set st ->
      let llsc =
        map_gets st.llsc ~f:(fun tn i -> if Tn.equal tn from then (into, i) else (tn, i))
      in
      if Tn.equal st.tn from then LL.Set { st with tn = into; llsc } else LL.Set { st with llsc }
  | other -> other

(* A value operand aliasing a node of the score chain, on a model whose sequence length equals its
   head width, so that the masked scores have the values' shape. *)
module Value_alias = struct
  let check () =
    let module B = Ll_test in
    Tensor.unsafe_reinitialize ();
    let base, raw =
      with_gates ~on:true ~block:4 (fun () ->
          let t = model ~seq:8 ~layers:1 ~d_k:8 ~prefix:0 () in
          raw_in t.Tensor.forward)
    in
    let rewrite ~block llc = with_gates ~on:true ~block (fun () -> rewrite_in base llc) in
    let where =
      Option.value_exn (Set.find (written raw) ~f:(label_is "where")) ~message:"masked scores"
    in
    let aliased =
      LL.unflat_lines
        (List.map (LL.flat_lines [ raw ]) ~f:(fun stmt ->
             if reads_node "softmax" stmt then
               map_sets stmt ~f:(fun tn i -> if label_is "v" tn then (where, i) else (tn, i))
             else stmt))
    in
    p "a value operand aliasing the masked scores: no fold"
      (Set.is_empty (tiles (rewrite ~block:4 aliased)));
    let scratch = B.node_factory ~first_id:100450 ~dims:[| 1 |] () in
    let probe = scratch "later_reader" in
    let zero = B.fixed 0 in
    let read_first (tn : Tn.t) = B.get tn (Array.map (Ir.Tnode.dims_array tn) ~f:(fun _ -> zero)) in
    let with_later_reader llc tn = B.seq llc (B.set_at probe zero (read_first tn)) in
    (* The later reader keeps the exponential live, so the fold would move it past its own read. *)
    let e = Option.value_exn (Set.find (written raw) ~f:(label_is "exp_exp_vals")) in
    let aliased_live =
      LL.unflat_lines
        (List.map (LL.flat_lines [ raw ]) ~f:(fun stmt ->
             if reads_node "softmax" stmt then
               map_sets stmt ~f:(fun tn i -> if label_is "v" tn then (e, i) else (tn, i))
             else stmt))
    in
    p "a value operand aliasing a live row-state definition (the exponentials): no fold"
      (Set.is_empty (tiles (rewrite ~block:4 (with_later_reader aliased_live e))));
    (* A scope-valued definition can go if dead. A later reader would require moving its local
       accesses, which the fold's code-motion check cannot justify. *)
    let scoped_value = scratch "scoped_state" in
    let scoped =
      insert_before raw ~before:(reads_node "softmax")
        [
          B.set_at scoped_value zero (B.scope ~orig_indices:[| zero |] scoped_value (read_first e));
        ]
    in
    let without_reader = rewrite ~block:4 scoped in
    p "a dead definition reading a scope local is removed by the fold"
      (Set.length (tiles without_reader) = 2 && not (Set.mem (written without_reader) scoped_value));
    p "a live definition reading a scope local: no fold"
      (Set.is_empty (tiles (rewrite ~block:4 (with_later_reader scoped scoped_value))));
    (* Observing the masked scores keeps their score chain in place before the fold, so the value
       operand read keeps its definition and the fold applies. *)
    let aliased_observed =
      with_gates ~on:true ~block:4 (fun () -> rewrite_in (observe base where) aliased)
    in
    p "a value operand aliasing observed masked scores: keeps the writer and folds"
      (Set.length (tiles aliased_observed) = 2 && Set.mem (written aliased_observed) where)
end

let () =
  printf "--- leg 6: the member contract, and the declines ---\n";
  let module B = Ll_test in
  let seq = 20 in
  Tensor.unsafe_reinitialize ();
  let comp, (base, raw) =
    with_gates ~on:true ~block:8 (fun () ->
        let t = model ~seq ~layers:1 ~d_k:8 ~prefix:0 () in
        let _ctx = Train.forward_once (Context.auto ()) t in
        let comp = forward_comp t in
        (comp, raw_in comp))
  in
  let rewrite ?(ctx = base) ?(block = 8) llc =
    with_gates ~on:true ~block (fun () -> rewrite_in ctx llc)
  in
  let once = rewrite raw in
  p "the pass changes the raw lowering" (not (LL.equal once raw));
  p "the pass is idempotent on its own output" (LL.equal (rewrite once) once);
  p "block 0 is the two-pass form: one scan, no tile"
    (let two = rewrite ~block:0 raw in
     scans_of two = 1 && Set.is_empty (tiles two));
  with_gates ~on:true ~block:8 (fun () ->
      ignore (inspect comp : LL.optimized);
      let h1, m1 = LL.analysis_cache_stats () in
      ignore (inspect comp : LL.optimized);
      let h2, m2 = LL.analysis_cache_stats () in
      p "re-lowering the folded forward is an analysis-cache hit, not a miss"
        (h2 = h1 + 1 && m2 = m1));
  (* The two facts the fold's in-place tiles rest on, pinned on the optimized forward: a tile is
     never a virtualization candidate, so it is never inlined across the scan's iterations, and a
     schedule op cannot reach a loop inside the scan body, so nothing reorders the rescale against
     the accumulation. The tiles request no memory mode: the refusal is the optimizer's own, and by
     a structural rule, not a policy cap. Under the default caps a cap is recorded first (the
     recompute cap on the value update's key loop, then the visit cap), and a refused node is never
     examined again; with the caps lifted, the tile's first setter -- its whole-tile init ahead of
     the scan -- is refused as a write the enclosing row loops repeat ([147]), and every setter in
     the scan body would be by the scan's rule ([148]). *)
  let under_defaults =
    with_gates ~on:true ~block:8 (fun () -> inspect ~name:"osb_sound_default" comp)
  in
  p_all "under the default caps, each tile is non-virtual"
    (Set.to_list (tiles under_defaults.LL.llc))
    ~f:(B.known_non_virtual under_defaults);
  let vs = LL.virtualize_settings () in
  let caps = (vs.LL.max_inline_reduction, vs.LL.max_visits, vs.LL.max_inline_fanin) in
  vs.LL.max_inline_reduction <- -1;
  vs.LL.max_visits <- 1_000_000;
  vs.LL.max_inline_fanin <- 1_000_000;
  let o =
    Exn.protect
      ~f:(fun () -> with_gates ~on:true ~block:8 (fun () -> inspect ~name:"osb_sound" comp))
      ~finally:(fun () ->
        let r, v, f = caps in
        vs.LL.max_inline_reduction <- r;
        vs.LL.max_visits <- v;
        vs.LL.max_inline_fanin <- f)
  in
  let tile_nodes = Set.to_list (tiles o.LL.llc) in
  List.iter tile_nodes ~f:(fun tn ->
      eprintf "%a: %s (not part of the golden)\n%!" Tn.Debug_name.output (Tn.debug_name tn)
        (Option.value_map (B.rejection_code o tn) ~default:"undecided" ~f:Tn.provenance_to_string));
  p "the forward writes the two tiles" (List.length tile_nodes = 2);
  p_all "with the caps lifted, each tile is refused by a structural rule (147 or 148)" tile_nodes
    ~f:(fun tn ->
      Option.exists (B.rejection_code o tn) ~f:(fun prov ->
          let code = Tn.provenance_to_string prov in
          String.is_prefix code ~prefix:"147:" || String.is_prefix code ~prefix:"148:"));
  let rec loop_in_scan = function
    | LL.Scan_loop { body; _ } -> first_loop body
    | LL.Seq (a, b) -> Option.first_some (loop_in_scan a) (loop_in_scan b)
    | LL.For_loop { body; _ } | LL.If { body; _ } -> loop_in_scan body
    | _ -> None
  and first_loop = function
    | LL.For_loop { index; _ } -> Some index
    | LL.Seq (a, b) -> Option.first_some (first_loop a) (first_loop b)
    | LL.If { body; _ } -> first_loop body
    | _ -> None
  in
  let inner = Option.value_exn (loop_in_scan o.LL.llc) ~message:"a loop inside the fold's scan" in
  p "a schedule op naming a loop inside the fold's scan body declines: the body is out of reach"
    (try
       ignore
         (Ir.Schedule.apply [ Ir.Schedule.Unroll { axis = inner; materialize = false } ] o
           : LL.optimized);
       false
     with Invalid_argument msg -> String.is_substring msg ~substring:"no For_loop with index");
  (* The value pass reading the probabilities through one more elementwise step -- an active
     dropout's shape: the fold declines, and the two-pass form (whose hoist follows elementwise
     chains) takes the normalizer. *)
  let dropped =
    let softmax =
      Option.value_exn
        (Set.find (written raw) ~f:(label_is "softmax"))
        ~message:"the probabilities node"
    in
    let dims = Tn.dims_array softmax in
    let d = B.node_factory ~first_id:100300 ~dims () "dropped" in
    let syms = Array.map dims ~f:(fun _ -> B.sym ()) in
    let idcs = Array.map syms ~f:B.iter in
    let copy =
      Array.fold_right (Array.zip_exn syms dims)
        ~init:(B.set d idcs (B.mul (B.get softmax idcs) (B.c 1.)))
        ~f:(fun (s, n) body -> B.loop_n s n body)
    in
    let redirect stmt =
      if reads_node "softmax" stmt then
        map_sets stmt ~f:(fun tn i -> if Tn.equal tn softmax then (d, i) else (tn, i))
      else stmt
    in
    let with_copy = insert_before raw ~before:(reads_node "softmax") [ copy ] in
    LL.unflat_lines
      (List.map (LL.flat_lines [ with_copy ]) ~f:(fun s ->
           if LL.equal s copy then s else redirect s))
  in
  let r = rewrite dropped in
  p "a value pass reading the probabilities through an elementwise step: no fold, the two-pass form"
    (scans_of r = 1 && Set.is_empty (tiles r));
  (* A reader of the row max between the normalizer and the value pass that is no elementwise
     definition the fold could move behind it. *)
  let probe = B.node_factory ~first_id:100400 ~dims:[| 1 |] () "probe" in
  let side_read =
    let max_vals = Option.value_exn (Set.find (written raw) ~f:(label_is "max_vals")) in
    insert_before raw
      ~before:(fun s -> match s with LL.Zero_out tn -> label_is "v" tn | _ -> false)
      [
        B.set_at probe (B.fixed 0)
          (B.add
             (B.get probe [| B.fixed 0 |])
             (B.get max_vals [| B.fixed 0; B.fixed 0; B.fixed 0; B.fixed 0 |]));
      ]
  in
  let r = rewrite side_read in
  p "an accumulation reading the row max before the value pass: no fold, the two-pass form"
    (scans_of r = 1 && Set.is_empty (tiles r));
  (* Scores that are an input, no contraction: nothing to compute a tile from. *)
  let n = 6 and w = 3 in
  let mk = B.node_factory ~first_id:100500 in
  let x = mk ~dims:[| n |] () "x" and m = mk ~dims:[| 1 |] () "m" in
  let nn = mk ~dims:[| n |] () "n" and e = mk ~dims:[| n |] () "e" in
  let l = mk ~dims:[| 1 |] () "l" and pr = mk ~dims:[| n |] () "p" in
  let vals = mk ~dims:[| n; w |] () "vals" and out = mk ~dims:[| w |] () "out" in
  let op o args = LL.apply_op o args in
  let cell tn = B.get tn [| B.fixed 0 |] in
  let over f =
    let t = B.sym () in
    B.loop_n t n (f t)
  in
  let plain =
    LL.unflat_lines
      [
        B.set_at m (B.fixed 0) (B.c Float.neg_infinity);
        over (fun t ->
            B.set_at m (B.fixed 0)
              (op (Ir.Ops.Binop Ir.Ops.Max) [| cell m; B.get x [| B.iter t |] |]));
        over (fun t ->
            B.set_at nn (B.iter t)
              (op (Ir.Ops.Binop Ir.Ops.Sub) [| B.get x [| B.iter t |]; cell m |]));
        over (fun t ->
            B.set_at e (B.iter t) (op (Ir.Ops.Unop Ir.Ops.Exp) [| B.get nn [| B.iter t |] |]));
        B.zero l;
        over (fun t ->
            B.set_at l (B.fixed 0)
              (op (Ir.Ops.Binop Ir.Ops.Add) [| cell l; B.get e [| B.iter t |] |]));
        over (fun t ->
            B.set_at pr (B.iter t)
              (op (Ir.Ops.Binop Ir.Ops.Div) [| B.get e [| B.iter t |]; cell l |]));
        B.zero out;
        over (fun t ->
            let j = B.sym () in
            B.loop_n j w
              (B.set out
                 [| B.iter j |]
                 (B.add
                    (B.get out [| B.iter j |])
                    (B.mul (B.get pr [| B.iter t |]) (B.get vals [| B.iter t; B.iter j |])))));
      ]
  in
  let r = rewrite plain in
  p "scores that are an input, not a contraction: no fold, the two-pass form"
    (scans_of r = 1 && Set.is_empty (tiles r) && not (LL.equal r plain));
  (* The value pass writing a slice of its output -- [O] with an extra axis of 2, the pass at its
     index 0: the fold would replace the whole-node zeroing and write the slice only, so it
     declines, and the two-pass form keeps the zeroing. *)
  let value_pass = List.find_exn (LL.flat_lines [ raw ]) ~f:(reads_node "softmax") in
  let o =
    match Set.to_list (written value_pass) with
    | [ o ] -> o
    | _ -> failwith "expected one output from the value pass"
  in
  let wide =
    B.node_factory ~first_id:100600 ~dims:(Array.append (Tn.dims_array o) [| 2 |]) () "o_wide"
  in
  let slot idcs = B.Idx.Index_vec.concat [ idcs; B.Idx.Index_vec.singleton (B.fixed 0) ] in
  let rec widen (llc : LL.t) : LL.t =
    match llc with
    | LL.Seq (a, b) -> LL.Seq (widen a, widen b)
    | LL.For_loop fl -> LL.For_loop { fl with body = widen fl.body }
    | LL.Zero_out tn when Tn.equal tn o -> LL.Zero_out wide
    | LL.Set s ->
        let get tn i = if Tn.equal tn o then (wide, slot i) else (tn, i) in
        let llsc = map_gets ~f:get s.llsc in
        if Tn.equal s.tn o then LL.Set { s with tn = wide; idcs = slot s.idcs; llsc }
        else LL.Set { s with llsc }
    | other -> other
  in
  let r = rewrite (widen raw) in
  p "a value pass into a slice of its output: no fold, the two-pass form keeps the zeroing"
    (scans_of r = 1
    && Set.is_empty (tiles r)
    && Ll_test.count_stmt r ~f:(function LL.Zero_out tn -> Tn.equal tn wide | _ -> false) = 1);
  (* The value pass ahead of the probabilities' definition, reading those an earlier call left (read
     before write): not the pass over this call's normalizer, so no fold. *)
  let reordered =
    let stmts = LL.flat_lines [ raw ] in
    let is_pv s = reads_node "softmax" s in
    let is_zero_o = function LL.Zero_out tn -> Tn.equal tn o | _ -> false in
    let is_p_def s =
      List.exists (LL.affine_accesses s) ~f:(fun (a : Tn.t Ir.Affine.access) ->
          a.a_write && label_is "softmax" a.a_tn)
    in
    let pv, _ = Option.value_exn (List.findi stmts ~f:(fun _ s -> is_pv s)) in
    let prefix = List.take stmts (pv + 1) and suffix = List.drop stmts (pv + 1) in
    let keep s = not (is_zero_o s || is_pv s || is_p_def s) in
    LL.unflat_lines
      (List.filter prefix ~f:keep @ List.filter prefix ~f:is_zero_o @ List.filter prefix ~f:is_pv
     @ List.filter prefix ~f:is_p_def @ suffix)
  in
  p "a value pass ahead of the probabilities it would consume: no fold"
    (Set.is_empty (tiles (rewrite reordered)));
  (* A value operand aliasing a node of the score chain -- at seq 8 = head width 8 the masked scores
     sign like the values: the fold would remove that node's definition and still read it, so it
     declines. *)
  Value_alias.check ();
  (* Tiles past the stack threshold would be [On_device] buffers shared by every parallel row: the
     fold declines, and the output is the composed one (executed). *)
  let threshold_key = "stack_threshold_in_bytes" in
  Utils.state_config ~key:threshold_key ~data:"16";
  let small =
    Exn.protect
      ~f:(fun () -> forward ~on:true ~block:8 ~seq ~d_k:8 ())
      ~finally:(fun () -> Utils.unstate_config threshold_key)
  in
  let reference = forward ~on:false ~block:0 ~seq ~d_k:8 () in
  p "tiles past the stack threshold: no fold" (Set.is_empty (tiles small.optimized.LL.llc));
  p_close "tiles past the stack threshold: the output matches the composed within 1e-5 relative"
    small.values reference.values ~tol:(close_tol ~tol:1e-5);
  (* Probabilities stored at a precision other than the scores': the composed value pass reads them
     rounded to their node, which the fold never stores, so it declines. *)
  let probs = Option.value_exn (Set.find (written raw) ~f:(label_is "softmax")) in
  let narrow =
    B.node_factory ~prec:Ir.Ops.half ~first_id:100700 ~dims:(Tn.dims_array probs) () "softmax_f16"
  in
  p "probabilities stored narrower than the scores: no fold"
    (Set.is_empty (tiles (rewrite (replace_node ~from:probs ~into:narrow raw))));
  let max_vals = Option.value_exn (Set.find (written raw) ~f:(label_is "max_vals")) in
  let r = rewrite ~ctx:(Ll_test.admit ~requests:[ (max_vals, Materialize) ] base) raw in
  p "a requested row max keeps the composed forward"
    (LL.equal (LL.unflat_lines (LL.flat_lines [ raw ])) r)

(* --- Leg 7: training -- the fold forward under the composed backward and under the fused one.
   --- *)

let rowdot_writes (llc : LL.t) =
  Ll_test.count_stmt llc ~f:(function
    | LL.Set { tn; _ } -> Test_utils.Node_lookup.has_head tn "bwd_rowdot"
    | _ -> false)

let training ?mask_fill ?(prefix = 2) ~seq ~d_k ~on ~block ~bwd () =
  Tensor.unsafe_reinitialize ();
  with_gates ~on ~block (fun () ->
      Online_softmax.set_backward_enabled (Some bwd);
      let y = model ?mask_fill ~seq ~layers:1 ~d_k ~prefix () in
      let%op loss = (y *. y) ++ "... | ... => 0" in
      let params =
        Set.to_list y.Tensor.params
        |> List.sort ~compare:(fun a b -> Int.compare a.Tensor.value.Tn.id b.Tensor.value.Tn.id)
      in
      let update = training_step params loss in
      let ctx = Train.init_params (Context.auto ()) Ir.Indexing.Empty loss in
      let captured = ref None in
      let ctx, routine =
        Context.compile
          ~kernels_transform:(fun o ->
            captured := Some o;
            Ir.Schedule.default_schedule ~facts:(Context.backend_facts ctx)
              ~limits:(Context.hardware_limits ctx) ~static_indices:[] o)
          ctx update Ir.Indexing.Empty
      in
      let ctx = Context.run ctx routine in
      let grads =
        List.map params ~f:(fun p ->
            ( Test_utils.Node_lookup.stable_name p.Tensor.value,
              Context.get_values ctx (Option.value_exn p.Tensor.diff).Tensor.grad ))
      in
      let loss = Array.fold (Context.get_values ctx loss.Tensor.value) ~init:0. ~f:( +. ) in
      let rewritten =
        let base, raw = raw_in update in
        rewrite_in base raw
      in
      (loss, grads, Option.value_exn !captured, rewritten))

let () =
  printf "--- leg 7: training -- the fold forward under the composed and the fused backward ---\n";
  let seq = 20 and d_k = 8 in
  let loss_c, grads_c, _, _ = training ~seq ~d_k ~on:false ~block:0 ~bwd:false () in
  List.iter
    [ ("treatment E (composed backward)", false); ("treatment F (fused backward)", true) ]
    ~f:(fun (what, bwd) ->
      let loss, grads, optimized, rewritten = training ~seq ~d_k ~on:true ~block:8 ~bwd () in
      eprintf "%s loss: composed %.9g fold %.9g (not part of the golden)\n%!" what loss_c loss;
      p (what ^ ": the step holds the fold") (Set.length (tiles optimized.LL.llc) = 2);
      (* The row-state definitions the backward reads move behind the fold: one writer each, never a
         copy beside the original. *)
      let writers_of name =
        Ll_test.count_stmt rewritten ~f:(function
          | LL.Set { tn; _ } -> label_is name tn
          | _ -> false)
      in
      p
        (what ^ ": the moved probabilities and exponentials have one writer each")
        (writers_of "softmax" = 1 && writers_of "exp_exp_vals" = 1);
      p
        (what ^ if bwd then ": and the fused backward" else ": and no fused backward")
        (rowdot_writes optimized.LL.llc = if bwd then 1 else 0);
      p_close
        (what ^ ": the loss agrees within 1e-5 relative")
        [| loss |] [| loss_c |] ~tol:(close_tol ~tol:1e-5);
      p
        (what ^ ": the same parameters carry gradients")
        (List.equal String.equal (List.map grads ~f:fst) (List.map grads_c ~f:fst));
      List.iter2_exn grads grads_c ~f:(fun (name, gf) (_, gc) ->
          p_close
            (Printf.sprintf "%s: %s.grad agrees within 1e-4 relative" what name)
            gf gc ~tol:(close_tol ~tol:1e-4);
          p
            (Printf.sprintf "%s: %s.grad is not identically zero" what name)
            (Array.exists gc ~f:(fun v -> Float.(v <> 0.)))));
  (* The NaN fill through the whole step: the gradients poisoned exactly where the composed ones
     are. *)
  let _, grads_c, _, _ =
    training ~mask_fill:Float.nan ~prefix:3 ~seq ~d_k ~on:false ~block:0 ~bwd:false ()
  in
  let _, grads_f, _, _ =
    training ~mask_fill:Float.nan ~prefix:3 ~seq ~d_k ~on:true ~block:8 ~bwd:true ()
  in
  List.iter2_exn grads_f grads_c ~f:(fun (name, gf) (_, gc) ->
      p_all2
        ("a NaN fill: " ^ name ^ ".grad is NaN exactly where the composed one is")
        gf gc
        ~f:(fun f c -> Bool.equal (Float.is_nan f) (Float.is_nan c)))

(* --- Leg 8: automatic block size is a device fact before every lowering. --- *)
let () =
  printf "--- leg 8: auto resolves before lowering and preserves explicit sizes ---\n";
  let key = "online_softmax_block" in
  let previous = Utils.stated_config key in
  Utils.state_config ~key ~data:"auto";
  Online_softmax.set_enabled (Some true);
  Online_softmax.set_backward_enabled (Some false);
  Online_softmax.set_block None;
  Exn.protect
    ~finally:(fun () ->
      (match previous with
      | None -> Utils.unstate_config key
      | Some value -> Utils.state_config ~key ~data:value);
      Online_softmax.set_enabled None;
      Online_softmax.set_backward_enabled None;
      Online_softmax.set_block None)
    ~f:(fun () ->
      p "auto keeps block 16 where the device says the fold is profitable"
        (Online_softmax.block ~auto_block:16 () = 16);
      p "auto uses the device key-block size rather than a fixed profile constant"
        (Online_softmax.block ~auto_block:8 () = 8);
      p "auto keeps the two-pass rewrite on an unmeasured device" (Online_softmax.block () = 0);
      Tensor.unsafe_reinitialize ();
      let t = model ~seq:32 ~layers:1 ~d_k:8 ~prefix:0 () in
      let comp = Train.forward t in
      let lower auto_block =
        Asgns.lower_resolved
          ~rewrite_target:
            { Ir.Rewrites.conservative_target with online_softmax_auto_block = auto_block }
          ~unoptim_ll_source:None ~ll_source:None ~cd_source:None ~name:"osb_auto_probe" []
          (Asgns.resolve_comp (LL.empty_optimize_ctx ()) comp)
      in
      let off = lower 0 and on = lower 16 in
      p "auto on a declining device lowers to the two-pass form"
        (scans_of off.LL.llc = 1 && Set.is_empty (tiles off.LL.llc));
      p "auto on a profitable device lowers to the block fold"
        (scans_of on.LL.llc = 1 && Set.length (tiles on.LL.llc) = 2);
      let digest opt = Ir.Schedule_cache.digest (Ir.Schedule_cache.canonicalize opt) in
      p "different resolved programs have different schedule-cache code digests"
        (not (String.equal (digest off) (digest on)));
      List.iter
        [ (0, off); (16, on) ]
        ~f:(fun (size, expected) ->
          Online_softmax.set_block (Some size);
          p
            (Printf.sprintf "explicit block %d bypasses declining device economics" size)
            (String.equal (digest (lower 0)) (digest expected));
          p
            (Printf.sprintf "explicit block %d bypasses profitable device economics" size)
            (String.equal (digest (lower 16)) (digest expected)));
      Online_softmax.set_block None;
      let ctx = Train.init_params (Context.auto ()) Ir.Indexing.Empty t in
      let auto_block = (Context.hardware_limits ctx).Ir.Backend_intf.online_softmax_auto_block in
      p "the backend pins the automatic block policy (CUDA/HIP off; Metal/CPU preserved)"
        (auto_block = if List.mem [ "cuda"; "hip" ] backend_name ~equal:String.equal then 0 else 16);
      p "backend-free hardware limits conservatively decline the automatic fold"
        (Ir.Backend_intf.no_hardware_limits.online_softmax_auto_block = 0);
      let analyzed =
        Context.lowered_for_decisions ~name:"osb_auto_analysis" ctx comp Ir.Indexing.Empty
      in
      (* Linking settles placements after the transform; compare the resolved structure here. *)
      let structural_digest opt =
        Ir.Schedule_cache.digest (Ir.Schedule_cache.canonicalize ~with_placements:false opt)
      in
      let analyzed_digest = structural_digest analyzed in
      let captured_digest = ref None in
      let captured = ref None in
      let _auto_ctx, _routine =
        Context.compile ~name:"osb_auto_exec"
          ~lowered_transform:(fun opt ->
            captured := Some opt;
            captured_digest := Some (structural_digest opt);
            [ opt ])
          ctx comp Ir.Indexing.Empty
      in
      let compiled = Option.value_exn !captured in
      p "analyze-only lowering honors the run's device economics"
        (Bool.equal (Set.is_empty (tiles analyzed.LL.llc)) (auto_block = 0));
      p "backend compilation honors the same device economics"
        (Bool.equal (Set.is_empty (tiles compiled.LL.llc)) (auto_block = 0));
      p "analysis and compilation agree on the resolved code structure"
        (String.equal analyzed_digest (Option.value_exn !captured_digest));
      Online_softmax.set_block (Some auto_block);
      let forced_digest = ref None in
      let _forced_ctx, _forced =
        Context.compile ~name:"osb_auto_forced"
          ~lowered_transform:(fun opt ->
            forced_digest := Some (structural_digest opt);
            [ opt ])
          ctx comp Ir.Indexing.Empty
      in
      p "auto compilation has the same code structure as the explicit resolved size"
        (String.equal (Option.value_exn !captured_digest) (Option.value_exn !forced_digest)))

(* --- Leg 9: observation requests across refusal sites and retained cleanup producers. --- *)

let unique_writer raw ~label ~f =
  let nodes = ref [] in
  Ll_test.walk raw ~on_stmt:(function
    | LL.Set { tn; llsc; _ } -> Option.iter (f tn llsc) ~f:(fun target -> nodes := target :: !nodes)
    | _ -> ());
  match !nodes with [ node ] -> node | _ -> failwith ("expected one writer for " ^ label)

let sum_node raw =
  unique_writer raw ~label:"the row sum" ~f:(fun tn -> function
    | LL.Binop (Ir.Ops.Div, _, (LL.Get (l, _), _)) when label_is "softmax" tn -> Some l
    | _ -> None)

let scaled_scores raw =
  unique_writer raw ~label:"the scaled scores" ~f:(fun tn -> function
    | LL.Ternop (Ir.Ops.Where, _, (LL.Get (s, _), _), _) when label_is "where" tn -> Some s
    | _ -> None)

let score_contraction raw =
  let scaled = scaled_scores raw in
  unique_writer raw ~label:"the score contraction" ~f:(fun tn -> function
    | LL.Binop (Ir.Ops.Div, (LL.Get (sr, _), _), _) when Tn.equal tn scaled -> Some sr
    | _ -> None)

let negated_sum raw =
  let l = sum_node raw in
  unique_writer raw ~label:"the negated row sum" ~f:(fun tn -> function
    | LL.Binop (Ir.Ops.Mul, _, (LL.Get (sum, _), _)) when Tn.equal l sum -> Some tn
    | _ -> None)

let quotient_slope raw =
  let neg_l = negated_sum raw in
  unique_writer raw ~label:"the quotient slope" ~f:(fun tn -> function
    | LL.Binop (Ir.Ops.Div, (LL.Get (p, _), _), (LL.Get (den, _), _))
      when label_is "softmax" p && Tn.equal neg_l den ->
        Some tn
    | _ -> None)

let has_zero_out llc tn =
  Ll_test.count_stmt llc ~f:(function LL.Zero_out tn' -> Tn.equal tn tn' | _ -> false) = 1

let observation_model ~backward =
  Tensor.unsafe_reinitialize ();
  let y = model ~mask_fill:(-2.) ~seq:12 ~layers:1 ~d_k:8 ~prefix:2 () in
  let params =
    if backward then
      Set.to_list y.Tensor.params
      |> List.sort ~compare:(fun a b -> Int.compare a.Tensor.value.Tn.id b.Tensor.value.Tn.id)
    else []
  in
  let comp, primary =
    if backward then
      let%op loss = (y *. y) ++ "... | ... => 0" in
      (training_step params loss, loss.Tensor.value)
    else (Train.forward y, y.Tensor.value)
  in
  (y, params, comp, primary)

let with_visit_cap f =
  let settings = LL.virtualize_settings () in
  let max_reduction = settings.max_inline_reduction and max_visits = settings.max_visits in
  settings.max_inline_reduction <- -1;
  settings.max_visits <- 1;
  Exn.protect ~f ~finally:(fun () ->
      settings.max_inline_reduction <- max_reduction;
      settings.max_visits <- max_visits)

let observed_values ?(check_placement = false) ?(materialize = false)
    ?(check_rewritten = fun ~raw:_ ~rewritten:_ -> ()) ~name ~backward ~block ~expect target =
  let y, params, comp, primary = observation_model ~backward in
  let ctx = Train.init_params (Context.auto ()) Ir.Indexing.Empty y in
  let base, raw = raw_in comp in
  let tn = target raw in
  let with_rewrite ~on f =
    with_gates ~on ~block (fun () ->
        Online_softmax.set_backward_enabled (Some backward);
        f ())
  in
  let rewrites llc =
    ((not backward) || rowdot_writes llc = 1)
    && if block > 0 then Set.length (tiles llc) = 2 else Set.is_empty (tiles llc)
  in
  let unobserved = with_rewrite ~on:true (fun () -> rewrite_in base raw) in
  p
    (name ^ ": without observation the rewrite removes the writer")
    (rewrites unobserved && not (Set.mem (written unobserved) tn));
  if check_placement then (
    let composed =
      with_rewrite ~on:false (fun () ->
          with_visit_cap (fun () ->
              Context.lowered_for_decisions ~name:"osb_placement_composed" ctx comp
                Ir.Indexing.Empty))
    in
    p "the optimizer's visit cap materializes the probabilities in its fork"
      (Ll_test.known_non_virtual composed tn
      && Set.mem (written composed.LL.llc) tn
      && Option.equal Tn.equal_provenance (Ll_test.rejection_code composed tn) (Some Tn.Visit_cap)
      && (not (Tn.Placements.is_materialize_requested composed.optimize_ctx.placements tn))
      && not (Tn.Placements.is_observed_requested composed.optimize_ctx.placements tn));
    let folded =
      with_rewrite ~on:true (fun () ->
          Asgns.lower_resolved ~unoptim_ll_source:None ~ll_source:None ~cd_source:None
            ~name:"osb_with_placement" []
            (Asgns.resolve_comp composed.LL.optimize_ctx comp))
    in
    p "the fold fires with the visit-cap placement in the incoming lineage"
      (rewrites folded.LL.llc && not (Set.mem (written folded.LL.llc) tn)));
  let run ~on ~suffix requests =
    with_rewrite ~on (fun () ->
        let captured = ref None in
        let ctx, routine =
          Context.compile ~requests
            ~name:("osb_" ^ name ^ suffix)
            ~kernels_transform:(fun o ->
              captured := Some o;
              Ir.Schedule.default_schedule ~facts:(Context.backend_facts ctx)
                ~limits:(Context.hardware_limits ctx) ~static_indices:[] o)
            ctx comp Ir.Indexing.Empty
        in
        (Context.run ctx routine, Option.value_exn !captured))
  in
  let reference, _ = run ~on:false ~suffix:"_reference" (Ll_test.stored tn) in
  let want = Context.to_host reference tn in
  let want_values = Ir.Ndarray.retrieve_flat_values want in
  let want_primary = Context.get_values reference primary in
  let want_grads =
    List.map params ~f:(fun param ->
        ( Test_utils.Node_lookup.stable_name param.Tensor.value,
          Context.get_values reference (Option.value_exn param.Tensor.diff).Tensor.grad ))
  in
  p_all (name ^ ": the reference has finite values") (Array.to_list want_values) ~f:Float.is_finite;
  p
    (name ^ ": the reference distinguishes a missing write")
    (Array.exists want_values ~f:(fun v -> Float.(abs v > 1e-5)));
  let dims = Ir.Ndarray.dims want in
  p_alli (name ^ ": the reference varies along every non-singleton axis") (Array.to_list dims)
    ~f:(fun axis extent ->
      extent = 1
      || Ir.Ndarray.fold_as_float want ~init:false ~f:(fun varies idx v ->
          varies
          ||
          let next = Array.copy idx in
          next.(axis) <- (next.(axis) + 1) % extent;
          Float.(abs (v - Ir.Ndarray.get_as_float want next) > 1e-6)));
  let request = if materialize then Tn.Materialize else Tn.Observe in
  let requested = Ll_test.admit ~requests:[ (tn, request) ] base in
  let placements = requested.placements in
  p
    (name
    ^
    if materialize then ": the rewrite sees storage alone"
    else ": the rewrite sees observation alone")
    (Bool.equal (Tn.Placements.is_materialize_requested placements tn) materialize
    && Bool.equal (Tn.Placements.is_observed_requested placements tn) (not materialize));
  let observed = with_rewrite ~on:true (fun () -> rewrite_in requested raw) in
  let requests = if materialize then Ll_test.stored tn else [ (tn, Tn.Observe) ] in
  let ctx, executed = run ~on:true ~suffix:"_observed" requests in
  p
    (name ^ ": the producing routine grants observation")
    (Tn.Placements.is_observed_lineage (Context.placements ctx) tn);
  (match expect with
  | `Decline ->
      p
        (name ^ ": the rewrite declines and keeps the writer")
        ((if backward then rowdot_writes observed = 0 && rowdot_writes executed.LL.llc = 0
          else
            LL.equal (LL.unflat_lines (LL.flat_lines [ raw ])) observed
            && Set.is_empty (tiles executed.LL.llc))
        && Set.mem (written observed) tn)
  | `Apply ->
      p
        (name ^ ": the rewrite applies on the executed routine and keeps the writer")
        (rewrites observed && rewrites executed.LL.llc && Set.mem (written observed) tn);
      check_rewritten ~raw ~rewritten:observed);
  let got =
    try Ir.Ndarray.retrieve_flat_values (Context.to_host ctx tn)
    with Utils.User_error message ->
      eprintf "%s host read: %s\n%!" name message;
      [||]
  in
  p_close
    (name ^ ": host read matches the materialized composed computation")
    got want_values ~tol:(close_tol ~tol:1e-5);
  match expect with
  | `Decline -> ()
  | `Apply ->
      p_close
        (name ^ ": primary output matches the composed computation")
        (Context.get_values ctx primary) want_primary ~tol:(close_tol ~tol:1e-5);
      List.iter2_exn params want_grads ~f:(fun param (pname, want_grad) ->
          let got_grad = Context.get_values ctx (Option.value_exn param.Tensor.diff).Tensor.grad in
          p_close
            (Printf.sprintf "%s: %s.grad matches the composed computation" name pname)
            got_grad want_grad ~tol:(close_tol ~tol:1e-4);
          p
            (Printf.sprintf "%s: %s.grad is not identically zero" name pname)
            (Array.exists want_grad ~f:(fun v -> Float.(v <> 0.))))

let labelled label raw = Option.value_exn (Set.find (written raw) ~f:(label_is label))

let () =
  printf "--- leg 9: observation intent across refusal sites and retained cleanup producers ---\n";
  observed_values ~name:"row_max" ~backward:false ~block:4 ~expect:`Decline (labelled "max_vals");
  observed_values ~name:"row_sum" ~backward:false ~block:4 ~expect:`Decline sum_node;
  observed_values ~check_placement:true ~name:"probabilities" ~backward:false ~block:4
    ~expect:`Decline (labelled "softmax");
  observed_values ~name:"masked_scores" ~backward:false ~block:4 ~expect:`Apply
    ~check_rewritten:(fun ~raw ~rewritten ->
      let where = labelled "where" raw
      and scaled = scaled_scores raw
      and sr = score_contraction raw in
      let ws = written rewritten in
      p "masked_scores: the full score-chain writer chain stays in place"
        (Set.mem ws where && Set.mem ws scaled && Set.mem ws sr && has_zero_out rewritten sr))
    (labelled "where");
  observed_values ~materialize:true ~name:"scaled_scores" ~backward:false ~block:4 ~expect:`Apply
    ~check_rewritten:(fun ~raw ~rewritten ->
      let where = labelled "where" raw
      and scaled = scaled_scores raw
      and sr = score_contraction raw in
      let ws = written rewritten in
      p "scaled_scores: upstream writers stay while unobserved masked scores are removed"
        (Set.mem ws scaled && Set.mem ws sr && has_zero_out rewritten sr && not (Set.mem ws where)))
    scaled_scores;
  observed_values ~name:"probability_gradient" ~backward:true ~block:0 ~expect:`Decline
    (labelled "softmax.grad");
  let check_denom_selective ~name ~raw ~rewritten =
    let neg_l = negated_sum raw and slope = quotient_slope raw in
    let ws = written rewritten in
    p
      (name ^ ": negated row sum stays while the unobserved quotient slope is removed")
      (Set.mem ws neg_l && not (Set.mem ws slope))
  in
  observed_values ~name:"negated_sum" ~backward:true ~block:0 ~expect:`Apply
    ~check_rewritten:(check_denom_selective ~name:"negated_sum")
    negated_sum;
  observed_values ~name:"negated_sum_folded" ~backward:true ~block:4 ~expect:`Apply
    ~check_rewritten:(check_denom_selective ~name:"negated_sum_folded")
    negated_sum;
  (* A backward auxiliary relocated between the row sum and the value pass cannot stay in place
     under the block fold because the fold only writes [l] at the value pass: the fold declines and
     keeps the composed routine, whereas the two-pass form writes [l] at the max and still fuses the
     backward. Both arms execute the relocated IR directly. *)
  (Tensor.unsafe_reinitialize ();
   let y = model ~mask_fill:(-2.) ~seq:12 ~layers:1 ~d_k:8 ~prefix:2 () in
   let%op loss = (y *. y) ++ "... | ... => 0" in
   let comp = Train.grad_update loss in
   let ctx = Train.init_params (Context.auto ()) Ir.Indexing.Empty loss in
   let base, raw = raw_in comp in
   let l = sum_node raw in
   let neg_l = negated_sum raw in
   let raw_stmts = LL.flat_lines [ raw ] in
   let neg_l_stmts = List.filter raw_stmts ~f:(fun stmt -> Set.mem (written stmt) neg_l) in
   let neg_l_deps =
     List.concat_map neg_l_stmts ~f:(fun stmt ->
         List.filter_map (LL.affine_accesses stmt) ~f:(fun (a : Tn.t Ir.Affine.access) ->
             Option.some_if ((not a.a_write) && not (Tn.equal a.a_tn l)) a.a_tn))
   in
   let to_move, without_moved =
     List.partition_tf raw_stmts ~f:(fun stmt ->
         let ws = written stmt in
         Set.mem ws neg_l || List.exists neg_l_deps ~f:(Set.mem ws))
   in
   let relocated =
     insert_before (LL.unflat_lines without_moved) ~before:(reads_node "softmax") to_move
   in
   p "relocated_negated_sum: moves a single writer ahead of the value pass"
     (List.length neg_l_stmts = 1);
   let run_prelowered ~ctx ~name opt =
     let run_ctx, routine =
       Ll_test.link ~ctx ~program:(Ll_test.unowned_copy comp) ~default_schedule:true ~name opt
     in
     let run_ctx = Context.run run_ctx routine in
     Ir.Ndarray.retrieve_flat_values (Context.to_host run_ctx neg_l)
   in
   let ref_opt =
     Ll_test.optimize_in ~requests:(Ll_test.stored neg_l) base ~name:"osb_reloc_ref" relocated
   in
   let want_reloc =
     run_prelowered ~ctx:(Context.decide_materialized ctx [ neg_l ]) ~name:"osb_reloc_ref" ref_opt
   in
   p_all "relocated_negated_sum: the reference has finite values" (Array.to_list want_reloc)
     ~f:Float.is_finite;
   p "relocated_negated_sum: the reference distinguishes a missing write"
     (Array.exists want_reloc ~f:(fun v -> Float.(abs v > 1e-5)));
   let requested = observe base neg_l in
   let run_reloc ~block ~name =
     let rewritten =
       with_gates ~on:true ~block (fun () ->
           Online_softmax.set_backward_enabled (Some true);
           rewrite_in requested relocated)
     in
     let opt = Ll_test.optimize_in requested ~name rewritten in
     let got = run_prelowered ~ctx ~name opt in
     (rewritten, opt, got)
   in
   let folded_rewritten, folded_opt, folded_got = run_reloc ~block:4 ~name:"osb_reloc_block_fold" in
   p "relocated_negated_sum: block fold declines when producer sits before value pass"
     (LL.equal (LL.unflat_lines (LL.flat_lines [ relocated ])) folded_rewritten
     && Set.is_empty (tiles folded_opt.LL.llc)
     && rowdot_writes folded_opt.LL.llc = 0
     && Set.mem (written folded_rewritten) neg_l);
   p_close "relocated_negated_sum: declined block fold host read matches composed" folded_got
     want_reloc ~tol:(close_tol ~tol:1e-5);
   let two_pass_rewritten, two_pass_opt, two_pass_got =
     run_reloc ~block:0 ~name:"osb_reloc_two_pass"
   in
   p "relocated_negated_sum: two-pass still fuses backward and keeps the writer"
     (rowdot_writes two_pass_rewritten = 1
     && rowdot_writes two_pass_opt.LL.llc = 1
     && Set.mem (written two_pass_rewritten) neg_l);
   p_close "relocated_negated_sum: two-pass fused backward host read matches composed" two_pass_got
     want_reloc ~tol:(close_tol ~tol:1e-5);
   (* Narrowed score-chain intermediate and narrowed backward auxiliary still decline: the rewrites
      bypass their storage rounding. *)
   let scaled = scaled_scores raw in
   let narrow_scaled =
     Ll_test.node_factory ~prec:Ir.Ops.half ~first_id:100750 ~dims:(Tn.dims_array scaled) ()
       "scaled_f16"
   in
   let narrowed_fwd =
     with_gates ~on:true ~block:4 (fun () ->
         rewrite_in (observe base narrow_scaled) (replace_node ~from:scaled ~into:narrow_scaled raw))
   in
   p "narrow observed score-chain intermediate (f16 under f32): no fold"
     (Set.is_empty (tiles narrowed_fwd));
   let narrow_neg_l =
     Ll_test.node_factory ~prec:Ir.Ops.half ~first_id:100760 ~dims:(Tn.dims_array neg_l) ()
       "neg_l_f16"
   in
   let narrowed_bwd =
     with_gates ~on:true ~block:0 (fun () ->
         Online_softmax.set_backward_enabled (Some true);
         rewrite_in (observe base narrow_neg_l) (replace_node ~from:neg_l ~into:narrow_neg_l raw))
   in
   p "narrow observed negated row sum (f16 under f32): no backward fusion"
     (rowdot_writes narrowed_bwd = 0));
  (* Executed control: score accumulation moved after an observed scaled-scores reader reads the
     zeroed score buffer; the fold must decline rather than recomputing [Q * K] into the tile. *)
  (Tensor.unsafe_reinitialize ();
   let y = model ~mask_fill:(-2.) ~seq:12 ~layers:1 ~d_k:8 ~prefix:2 () in
   let comp = Train.forward y in
   let ctx = Train.init_params (Context.auto ()) Ir.Indexing.Empty y in
   let base, raw = raw_in comp in
   let scaled = scaled_scores raw and sr = score_contraction raw in
   let raw_stmts = LL.flat_lines [ raw ] in
   let is_sr_acc stmt =
     Set.mem (written stmt) sr && not (match stmt with LL.Zero_out _ -> true | _ -> false)
   in
   let sr_acc_stmts, without_sr_acc = List.partition_tf raw_stmts ~f:is_sr_acc in
   let late_sr =
     insert_before (LL.unflat_lines without_sr_acc)
       ~before:(fun stmt -> Set.mem (written stmt) (labelled "where" raw))
       sr_acc_stmts
   in
   p "late_score_accumulation: moves a single accumulation past observed scaled scores"
     (List.length sr_acc_stmts = 1);
   let run_fwd ~ctx ~name opt =
     let run_ctx, routine =
       Ll_test.link ~ctx ~program:(Ll_test.unowned_copy comp) ~default_schedule:true ~name opt
     in
     let run_ctx = Context.run run_ctx routine in
     ( Context.get_values run_ctx y.Tensor.value,
       Ir.Ndarray.retrieve_flat_values (Context.to_host run_ctx scaled) )
   in
   let normal_opt =
     Ll_test.optimize_comp ~name:"osb_late_sr_normal"
       (Asgns.with_requests (Ll_test.stored scaled) comp)
   in
   let normal_y, _ =
     run_fwd ~ctx:(Context.decide_materialized ctx [ scaled ]) ~name:"osb_late_sr_normal" normal_opt
   in
   let ref_opt =
     Ll_test.optimize_in ~requests:(Ll_test.stored scaled) base ~name:"osb_late_sr_ref" late_sr
   in
   let want_y, want_scaled =
     run_fwd ~ctx:(Context.decide_materialized ctx [ scaled ]) ~name:"osb_late_sr_ref" ref_opt
   in
   p "late_score_accumulation: reordered output differs from the normal composed output"
     (Array.exists2_exn want_y normal_y ~f:(fun a b -> Float.(abs (a - b) > 1e-3)));
   let requested = observe base scaled in
   let rewritten = with_gates ~on:true ~block:4 (fun () -> rewrite_in requested late_sr) in
   let opt = Ll_test.optimize_in requested ~name:"osb_late_sr_rewritten" rewritten in
   let got_y, got_scaled = run_fwd ~ctx ~name:"osb_late_sr_rewritten" opt in
   p "late_score_accumulation: block fold declines on both rewritten and optimized IR"
     (Set.is_empty (tiles rewritten) && Set.is_empty (tiles opt.LL.llc));
   p_close "late_score_accumulation: scaled host read matches composed" got_scaled want_scaled
     ~tol:(close_tol ~tol:1e-5);
   p_close "late_score_accumulation: attention output matches reordered composed output" got_y
     want_y ~tol:(close_tol ~tol:1e-5));
  (* Executed control: backward auxiliary placed ahead of [l]'s initialization reads the prefilled
     entry value [1.] rather than the current forward row sum; backward fusion must decline. *)
  (Tensor.unsafe_reinitialize ();
   let y = model ~mask_fill:(-2.) ~seq:12 ~layers:1 ~d_k:8 ~prefix:2 () in
   let params =
     Set.to_list y.Tensor.params
     |> List.sort ~compare:(fun a b -> Int.compare a.Tensor.value.Tn.id b.Tensor.value.Tn.id)
   in
   let%op loss = (y *. y) ++ "... | ... => 0" in
   let comp = training_step params loss in
   let ctx = Train.init_params (Context.auto ()) Ir.Indexing.Empty loss in
   let base, raw = raw_in comp in
   let l = sum_node raw and neg_l = negated_sum raw in
   let base = Ll_test.admit ~requests:(Ll_test.stored l) base in
   let ctx = Context.set_values ctx l (Array.create ~len:(Tn.num_elems l) 1.) in
   let raw_stmts = LL.flat_lines [ raw ] in
   let neg_l_stmts = List.filter raw_stmts ~f:(fun stmt -> Set.mem (written stmt) neg_l) in
   let neg_l_deps =
     List.concat_map neg_l_stmts ~f:(fun stmt ->
         List.filter_map (LL.affine_accesses stmt) ~f:(fun (a : Tn.t Ir.Affine.access) ->
             Option.some_if ((not a.a_write) && not (Tn.equal a.a_tn l)) a.a_tn))
   in
   let to_move, without_moved =
     List.partition_tf raw_stmts ~f:(fun stmt ->
         let ws = written stmt in
         Set.mem ws neg_l || List.exists neg_l_deps ~f:(Set.mem ws))
   in
   let pre_init = LL.unflat_lines (to_move @ without_moved) in
   let run_bwd ~ctx ~name opt =
     let run_ctx, routine =
       Ll_test.link ~ctx ~program:(Ll_test.unowned_copy comp) ~default_schedule:true ~name opt
     in
     let run_ctx = Context.set_values run_ctx l (Array.create ~len:(Tn.num_elems l) 1.) in
     let run_ctx = Context.run run_ctx routine in
     let grads =
       List.map params ~f:(fun param ->
           ( Test_utils.Node_lookup.stable_name param.Tensor.value,
             Context.get_values run_ctx (Option.value_exn param.Tensor.diff).Tensor.grad ))
     in
     ( Ir.Ndarray.retrieve_flat_values (Context.to_host run_ctx neg_l),
       Context.get_values run_ctx l,
       grads )
   in
   let ref_opt =
     Ll_test.optimize_in ~requests:(Ll_test.stored neg_l) base ~name:"osb_pre_init_ref" pre_init
   in
   let want_neg_l, want_l, want_grads =
     run_bwd ~ctx:(Context.decide_materialized ctx [ neg_l ]) ~name:"osb_pre_init_ref" ref_opt
   in
   p "pre_init_negated_sum: current forward row sum exceeds the prefilled entry value 1."
     (Array.exists want_l ~f:(fun v -> Float.(v > 1.5)));
   p_close "pre_init_negated_sum: composed auxiliary reads the prefilled entry value 1." want_neg_l
     (Array.create ~len:(Array.length want_neg_l) (-1.))
     ~tol:(fun _ -> 1e-5);
   let requested = observe base neg_l in
   let rewritten =
     with_gates ~on:true ~block:0 (fun () ->
         Online_softmax.set_backward_enabled (Some true);
         rewrite_in requested pre_init)
   in
   let opt = Ll_test.optimize_in requested ~name:"osb_pre_init_rewritten" rewritten in
   let got_neg_l, _, got_grads = run_bwd ~ctx ~name:"osb_pre_init_rewritten" opt in
   p "pre_init_negated_sum: backward fusion declines and keeps the writer"
     (rowdot_writes rewritten = 0
     && rowdot_writes opt.LL.llc = 0
     && Set.mem (written rewritten) neg_l);
   p_close "pre_init_negated_sum: host read matches prefilled composed value" got_neg_l want_neg_l
     ~tol:(close_tol ~tol:1e-5);
   List.iter2_exn got_grads want_grads ~f:(fun (pname, got_grad) (_, want_grad) ->
       p_close
         (Printf.sprintf "pre_init_negated_sum: %s.grad matches composed" pname)
         got_grad want_grad ~tol:(close_tol ~tol:1e-4);
       p
         (Printf.sprintf "pre_init_negated_sum: %s.grad is not identically zero" pname)
         (Array.exists want_grad ~f:(fun v -> Float.(v <> 0.)))));
  (* Executed control: observed f16 substituted constant fill [2049.] between [emit] and a masked
     gradient link rounds to [2048.] in storage; substitution must round to storage precision so
     both host readback and fused parameter gradients match the materialized composed run. *)
  (Tensor.unsafe_reinitialize ();
   let y = model ~mask_fill:(-2.) ~seq:12 ~layers:1 ~d_k:8 ~prefix:2 () in
   let params =
     Set.to_list y.Tensor.params
     |> List.sort ~compare:(fun a b -> Int.compare a.Tensor.value.Tn.id b.Tensor.value.Tn.id)
   in
   let%op loss = (y *. y) ++ "... | ... => 0" in
   let comp = training_step params loss in
   let ctx = Train.init_params (Context.auto ()) Ir.Indexing.Empty loss in
   let base, raw = raw_in comp in
   let scaled = scaled_scores raw in
   let scaled_grad_label = Test_utils.Node_lookup.stable_name scaled ^ ".grad" in
   let zero_tn =
     unique_writer raw ~label:"masked gradient zero" ~f:(fun tn -> function
       | LL.Binop (Ir.Ops.Add, _, (LL.Ternop (Ir.Ops.Where, _, _, (LL.Get (z, _), _)), _))
         when Test_utils.Node_lookup.has_name tn scaled_grad_label ->
           Some z
       | _ -> None)
   in
   let fill_f16 =
     Ll_test.node_factory ~prec:Ir.Ops.half ~first_id:100770 ~dims:[| 1 |] () "mask_fill_f16"
   in
   let fill_stmt = Ll_test.set_at fill_f16 (Ll_test.fixed 0) (Ll_test.c 2049.) in
   let raw_f16 =
     let without_zero =
       List.filter (LL.flat_lines [ raw ]) ~f:(fun stmt -> not (Set.mem (written stmt) zero_tn))
       |> List.map ~f:(replace_node ~from:zero_tn ~into:fill_f16)
     in
     insert_before (LL.unflat_lines without_zero)
       ~before:(fun stmt ->
         Set.exists (written stmt) ~f:(fun tn ->
             Test_utils.Node_lookup.has_name tn scaled_grad_label)
         && not (match stmt with LL.Zero_out _ -> true | _ -> false))
       [ fill_stmt ]
   in
   let run_sub ~ctx ~name opt =
     let run_ctx, routine =
       Ll_test.link ~ctx ~program:(Ll_test.unowned_copy comp) ~default_schedule:true ~name opt
     in
     let run_ctx = Context.run run_ctx routine in
     let grads =
       List.map params ~f:(fun param ->
           ( Test_utils.Node_lookup.stable_name param.Tensor.value,
             Context.get_values run_ctx (Option.value_exn param.Tensor.diff).Tensor.grad ))
     in
     (Ir.Ndarray.retrieve_flat_values (Context.to_host run_ctx fill_f16), grads)
   in
   let ref_opt =
     Ll_test.optimize_in ~requests:(Ll_test.stored fill_f16) base ~name:"osb_sub_f16_ref" raw_f16
   in
   let want_fill, want_grads =
     run_sub ~ctx:(Context.decide_materialized ctx [ fill_f16 ]) ~name:"osb_sub_f16_ref" ref_opt
   in
   p_close "substituted_f16_fill: materialized f16 fill rounds 2049. to 2048." want_fill
     (Array.create ~len:(Array.length want_fill) 2048.)
     ~tol:(fun _ -> 1e-5);
   let requested = observe base fill_f16 in
   let rewritten =
     with_gates ~on:true ~block:0 (fun () ->
         Online_softmax.set_backward_enabled (Some true);
         rewrite_in requested raw_f16)
   in
   let opt = Ll_test.optimize_in requested ~name:"osb_sub_f16_rewritten" rewritten in
   let got_fill, got_grads = run_sub ~ctx ~name:"osb_sub_f16_rewritten" opt in
   p "substituted_f16_fill: backward fusion applies and keeps the observed fill"
     (rowdot_writes rewritten = 1
     && rowdot_writes opt.LL.llc = 1
     && Set.mem (written rewritten) fill_f16);
   p_close "substituted_f16_fill: host read matches rounded f16 value 2048." got_fill want_fill
     ~tol:(close_tol ~tol:1e-5);
   List.iter2_exn got_grads want_grads ~f:(fun (pname, got_grad) (_, want_grad) ->
       p_close
         (Printf.sprintf "substituted_f16_fill: %s.grad matches materialized f16 composed" pname)
         got_grad want_grad ~tol:(close_tol ~tol:1e-4);
       p
         (Printf.sprintf "substituted_f16_fill: %s.grad is not identically zero" pname)
         (Array.exists want_grad ~f:(fun v -> Float.(v <> 0.))));
   (* Executed control: scalar integer (byte) zero fill between [emit] and the masked gradient link
      (both [Zero_out] and literal-zero [Constant 0.]): backward fusion applies, keeps the observed
      zero writer, overwrites a nonzero prefill to zero, and preserves parameter gradients. *)
   List.iter
     [ ("zero_out", `Zero_out, 100780); ("const_zero", `Const_zero, 100781) ]
     ~f:(fun (variant, fill_kind, first_id) ->
       let byte_zero =
         Ll_test.node_factory ~prec:Ir.Ops.byte ~first_id ~dims:[| 1 |] () ("mask_zero_" ^ variant)
       in
       let fill_stmt =
         match fill_kind with
         | `Zero_out -> Ll_test.zero byte_zero
         | `Const_zero -> Ll_test.set_at byte_zero (Ll_test.fixed 0) (Ll_test.c 0.)
       in
       let raw_byte =
         let without_zero =
           List.filter (LL.flat_lines [ raw ]) ~f:(fun stmt -> not (Set.mem (written stmt) zero_tn))
           |> List.map ~f:(replace_node ~from:zero_tn ~into:byte_zero)
         in
         insert_before (LL.unflat_lines without_zero)
           ~before:(fun stmt ->
             Set.exists (written stmt) ~f:(fun tn ->
                 Test_utils.Node_lookup.has_name tn scaled_grad_label)
             && not (match stmt with LL.Zero_out _ -> true | _ -> false))
           [ fill_stmt ]
       in
       let run_byte ~ctx ~name opt =
         let run_ctx, routine =
           Ll_test.link ~ctx ~program:(Ll_test.unowned_copy comp) ~default_schedule:true ~name opt
         in
         let run_ctx = Context.set_values run_ctx byte_zero [| 7. |] in
         let run_ctx = Context.run run_ctx routine in
         let grads =
           List.map params ~f:(fun param ->
               ( Test_utils.Node_lookup.stable_name param.Tensor.value,
                 Context.get_values run_ctx (Option.value_exn param.Tensor.diff).Tensor.grad ))
         in
         (Ir.Ndarray.retrieve_flat_values (Context.to_host run_ctx byte_zero), grads)
       in
       let tag = "substituted_byte_" ^ variant in
       let ref_opt =
         Ll_test.optimize_in ~requests:(Ll_test.stored byte_zero) base
           ~name:("osb_" ^ tag ^ "_ref")
           raw_byte
       in
       let want_zero, want_grads =
         run_byte
           ~ctx:(Context.decide_materialized ctx [ byte_zero ])
           ~name:("osb_" ^ tag ^ "_ref")
           ref_opt
       in
       p_close (tag ^ ": composed byte fill overwrites prefill 7. to 0.") want_zero [| 0. |]
         ~tol:(fun _ -> 1e-5);
       let requested = observe base byte_zero in
       let rewritten =
         with_gates ~on:true ~block:0 (fun () ->
             Online_softmax.set_backward_enabled (Some true);
             rewrite_in requested raw_byte)
       in
       let opt = Ll_test.optimize_in requested ~name:("osb_" ^ tag ^ "_rewritten") rewritten in
       let got_zero, got_grads = run_byte ~ctx ~name:("osb_" ^ tag ^ "_rewritten") opt in
       p
         (tag ^ ": backward fusion applies and keeps the observed byte zero writer")
         (rowdot_writes rewritten = 1
         && rowdot_writes opt.LL.llc = 1
         && Set.mem (written rewritten) byte_zero);
       p_close (tag ^ ": host read overwrites prefill to 0.") got_zero want_zero ~tol:(fun _ ->
           1e-5);
       List.iter2_exn got_grads want_grads ~f:(fun (pname, got_grad) (_, want_grad) ->
           p_close
             (Printf.sprintf "%s: %s.grad matches materialized composed" tag pname)
             got_grad want_grad ~tol:(close_tol ~tol:1e-4);
           p
             (Printf.sprintf "%s: %s.grad is not identically zero" tag pname)
             (Array.exists want_grad ~f:(fun v -> Float.(v <> 0.))))));
  Tensor.unsafe_reinitialize ();
  let t = model ~seq:12 ~layers:2 ~d_k:8 ~prefix:0 () in
  let base, raw = raw_in t.Tensor.forward in
  let first_max =
    List.find_map_exn (LL.flat_lines [ raw ]) ~f:(fun stmt ->
        Set.find (written stmt) ~f:(label_is "max_vals"))
  in
  let requested = observe base first_max in
  let rewritten =
    with_gates ~on:true ~block:4 (fun () ->
        Ir.Rewrites.apply ~intent_root:(intent_root requested) raw)
  in
  p "one observed attention leaves a sibling fold eligible through the tier fixpoint"
    (Set.length (tiles rewritten) = 2
    && scans_of rewritten = 1
    && Set.mem (written rewritten) first_max)

(* Keep these structural probes after all emitted routines. Rewriting mints loop symbols and nodes,
   and the latter's process-wide uids also name recomputation kernels. *)
let () =
  let check raw ~name tn =
    let folded = Ir.Rewrites.apply raw in
    let protected =
      Ir.Rewrites.apply
        ~intent_root:(fun node ->
          if Tn.equal tn node then Some (node, Ir.Online_softmax.Slice_parent)
          else Ir.Online_softmax.intent_root_of_placements Tn.Placements.empty node)
        raw
    in
    p
      (name ^ ": a slice parent keeps its definition")
      ((not (Set.mem (written folded) tn)) && Set.mem (written protected) tn)
  in
  let _, _, comp, _ = observation_model ~backward:false in
  let _, raw = raw_in comp in
  let tn = labelled "softmax" raw in
  let composed =
    with_gates ~on:false ~block:4 (fun () -> with_visit_cap (fun () -> inspect comp))
  in
  with_gates ~on:true ~block:4 (fun () ->
      check raw ~name:"row_max" (labelled "max_vals" raw);
      check raw ~name:"row_sum" (sum_node raw);
      check raw ~name:"probabilities" tn;
      check raw ~name:"masked_scores" (labelled "where" raw);
      check raw ~name:"scaled_scores" (scaled_scores raw);
      let lower indices asgns =
        Asgns.lower_resolved ~unoptim_ll_source:None ~ll_source:None ~cd_source:None
          ~name:"osb_unread_slice" indices
          (Asgns.resolve_comp composed.LL.optimize_ctx { comp with asgns })
      in
      let folded = lower [] comp.asgns in
      (* Once the fetch disappears, only the resolved placement protects the probabilities. *)
      let dims = Tn.dims_array tn in
      let batch_idx, _ = Ir.Indexing.get_static_symbol ~static_range:dims.(0) Ir.Indexing.Empty in
      let dims = Array.sub dims ~pos:1 ~len:(Array.length dims - 1) in
      let array = Ll_test.node_factory ~first_id:100790 ~dims () "unread_probabilities" in
      let fetch =
        Ir.Assignments.Leaf
          (Fetch { array; fetch_op = Slice { batch_idx; sliced = tn }; dims = lazy dims })
      in
      let protected = lower [ batch_idx ] (Seq (comp.asgns, fetch)) in
      p "lowering an unread slice preserves the probabilities writer"
        (Option.equal Tn.equal_provenance (Ll_test.rejection_code composed tn) (Some Tn.Visit_cap)
        && (not (Set.mem (written folded.source) tn))
        && Tn.Placements.is_alias_parent protected.optimize_ctx.placements tn
        && (not (Set.mem (written protected.source) array))
        && Set.mem (written protected.source) tn));
  let _, _, comp, _ = observation_model ~backward:true in
  let _, raw = raw_in comp in
  with_gates ~on:true ~block:0 (fun () ->
      Online_softmax.set_backward_enabled (Some true);
      check raw ~name:"probability_gradient" (labelled "softmax.grad" raw);
      check raw ~name:"negated_sum" (negated_sum raw));
  with_gates ~on:true ~block:4 (fun () ->
      Online_softmax.set_backward_enabled (Some true);
      check raw ~name:"negated_sum_folded" (negated_sum raw))
