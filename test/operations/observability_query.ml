(* gh-ocannl-777: [Context.observability] answers, without compiling, whether a host read of a node
   can be served from a context, and if not, why.

   The headline pair is one program with two virtual nodes reading the same [Local] scratch [h]
   (placed [Local] by the ordinary pipeline: its reduction extent, 32, exceeds
   [virtualize_max_inline_reduction]): - [v] reads it through the materialized [m]: shielded, so
   recomputable; - [u] reads it directly: unobservable, and the answer names the path [u -> h] and
   [h]'s placement provenance.

   Around it, every other answer the query gives -- [Stored], [Host_init], [Needs_context] (with
   several leaves, deduplicated over a diamond), [Launch_bound], [Slice_view], [Not_computed] -- and
   the replay filter the walk reads through ([Ir.Low_level.replay_facts]): the sibling setters of a
   shared-loop body contribute neither a read nor a launch symbol, a dead loop replays nothing, and
   a merge-buffer read is reported. The merge answer is also pinned through real contexts, one cc
   device and a multidev_cc pair, filled by [Context.copy ~into_merge_buffer] (gh-ocannl-1741), and
   the walk's internal error -- a stored computation reading an undecided node -- on a hand-built
   lineage whose stored component is replaced after its link.

   Each placement is asserted before the claim that depends on it, so no claim passes vacuously, and
   the query is pinned as pure: it decides no placement, stores no computation and compiles
   nothing. *)

open Base
open Stdio
open Ocannl
open Ocannl.Operation.DSL_modules
module IDX = Train.IDX
module Tn = Ir.Tnode
module Ll = Ir.Low_level
open Verdict.Claims

let rows = 4
let inner = 32
let a_values = Array.init (rows * inner) ~f:(fun n -> Float.of_int ((n / inner) + 1))
let x_values = Array.init inner ~f:Float.of_int
let mode ctx (t : Tensor.t) = Option.map ~f:fst (Tn.Placements.get (Context.placements ctx) t.value)
let is_mode m ctx t = Option.equal Tn.equal_memory_mode (mode ctx t) (Some m)
let obs ctx (t : Tensor.t) = Context.observability ctx t.value
let tns ts = List.map ts ~f:(fun (t : Tensor.t) -> t.value)
let same_path got want = List.equal Tn.equal got (tns want)

let show ctx name (t : Tensor.t) =
  let o = obs ctx t in
  printf "%s: %s\n" name (Option.value (Context.observability_tag o) ~default:"<readable>");
  Option.iter (Context.explain_observability ctx t.value o) ~f:(printf "  %s\n")

let snapshot ctx =
  ( Sexp.to_string (Tn.Placements.sexp_of_open_ (Context.placements ctx)),
    Context.stored_component_total ctx,
    Context.backend_compiles () )

let () =
  (* --- Shielded vs unshielded --- *)
  let x = TDSL.ndarray x_values ~label:[ "oq_x" ] ~output_dims:[ inner ] () in
  let a = TDSL.ndarray a_values ~label:[ "oq_a" ] ~input_dims:[ inner ] ~output_dims:[ rows ] () in
  let%op h = a * x in
  let%op m = h *. 2 in
  let%op v = m + 1 in
  let%op u = h + 3 in
  let%op out = v *. u in
  let comp = Train.forward out in
  let run ~name requests =
    let ctx, routine = Context.compile ~name ~requests (Context.cpu ()) comp IDX.empty in
    Context.run ctx routine
  in
  let ctx =
    run ~name:"oq_observed" [ (m.value, Materialize); (m.value, Observe); (v.value, Observe) ]
  in
  p "h is placed Local by the pipeline" (is_mode Tn.Local ctx h);
  p "m is materialized" (is_mode Tn.On_device ctx m);
  p "v and u are virtual" (is_mode Tn.Virtual ctx v && is_mode Tn.Virtual ctx u);
  let before = snapshot ctx in
  p "v, shielded from h by the materialized m, is recomputable"
    (match obs ctx v with Recomputable -> true | _ -> false);
  p "u, reading h directly, is unobservable along the path u -> h"
    (match obs ctx u with Unobservable_local path -> same_path path [ u; h ] | _ -> false);
  p "h itself is unobservable"
    (match obs ctx h with Unobservable_local path -> same_path path [ h ] | _ -> false);
  p "the stored output and an input are stored"
    (match (obs ctx out, obs ctx m, obs ctx x) with Stored, Stored, Stored -> true | _ -> false);
  let u_reason =
    Option.value_exn ~here:[%here] (Context.explain_observability ctx u.value (obs ctx u))
  in
  p "the reason names h's placement provenance"
    (String.is_substring u_reason ~substring:"39:inline-reduction-cap");
  show ctx "u" u;
  (* --- Host_init and Not_computed --- *)
  let lit = TDSL.ndarray [| 1.; 2. |] ~label:[ "oq_lit" ] ~output_dims:[ 2 ] () in
  p "an ndarray literal outside every routine is host-initialized"
    (match obs ctx lit with Host_init -> true | _ -> false);
  let fresh = TDSL.range_of_shape ~label:[ "oq_fresh" ] ~output_dims:[ 3 ] () in
  p "a tensor no routine of the lineage computes is not computed"
    (match obs ctx fresh with Not_computed -> true | _ -> false);
  let sibling = Context.cpu () in
  p "v read from a context not descending from its compile is not computed"
    (match obs sibling v with Not_computed -> true | _ -> false);
  show sibling "v from an unrelated context" v;
  p "the queries decided no placement, stored nothing and compiled nothing"
    (let (p1, s1, c1), (p2, s2, c2) = (before, snapshot ctx) in
     String.equal p1 p2 && s1 = s2 && c1 = c2);
  (* --- A diamond over materialized leaves, and Needs_context --- [d] reads [w1] twice. A
     materialized node with no buffer here needs another context; a VIRTUAL node cannot need one in
     practice, since linking a routine that stores its computation requires every leaf it reads to
     be present ([verify_prior_context]) and descendants inherit buffers -- the leaf form of the
     answer is the defensive one. *)
  let w1 = TDSL.param ~value:1. "oq_w1" ~output_dims:[ 2 ] () in
  let w2 = TDSL.param ~value:2. "oq_w2" ~output_dims:[ 2 ] () in
  let%op d = (w1 *. w2) + w1 in
  let%op dy = d *. 3 in
  let dctx = Train.forward_once ~requests:[ (d.value, Observe) ] (Context.cpu ()) dy in
  p "the diamond's d is virtual" (is_mode Tn.Virtual dctx d);
  p "d over its two present leaves is recomputable"
    (match obs dctx d with Recomputable -> true | _ -> false);
  let w3 = TDSL.param ~value:3. "oq_w3" ~output_dims:[ 2 ] () in
  p "a materialized node absent from the context needs a context"
    (match obs dctx w3 with Needs_context [ l ] -> Tn.equal l w3.value | _ -> false);
  show dctx "w3" w3;
  (* --- Launch_bound and Slice_view --- [e] embeds a static (launch) index; [s] is a slice view at
     another one. *)
  let k, bindings = IDX.get_static_symbol IDX.empty in
  let%op e = !@k + 0.5 in
  let%op ey = e *. 2 in
  let lctx = Train.forward_once ~bindings ~launch_values:[ (k, 3) ] (Context.cpu ()) ey in
  p "e is virtual" (is_mode Tn.Virtual lctx e);
  p "e depends on the launch index k"
    (match obs lctx e with
    | Launch_bound (path, syms) ->
        same_path path [ e ]
        && List.equal Ir.Indexing.equal_symbol syms [ k.Ir.Indexing.static_symbol ]
    | _ -> false);
  let i, bindings = IDX.get_static_symbol ~static_range:2 IDX.empty in
  let base =
    TDSL.ndarray [| 1.; 2.; 3.; 4. |] ~label:[ "oq_base" ] ~batch_dims:[ 2 ] ~output_dims:[ 2 ] ()
  in
  let%op s = base @| i in
  let%op sy = s *. 3 in
  let sctx = Train.forward_once ~bindings ~launch_values:[ (i, 1) ] (Context.cpu ()) sy in
  p "a slice view is read through its parent"
    (match obs sctx s with Slice_view parent -> Tn.equal parent base.value | _ -> false);
  (* --- A released context is refused, not answered --- *)
  let rctx =
    Train.forward_once (Context.cpu ())
      (TDSL.range_of_shape ~label:[ "oq_rel" ] ~output_dims:[ 2 ] ())
  in
  Context.release rctx;
  p "a released context is refused"
    (try
       ignore (Context.observability rctx out.value);
       false
     with Utils.User_error _ -> true);
  (* --- strict_observation_requests=true: Not_observed, structural precedence, sibling isolation,
     legacy mark non-authorization, read-only/noop non-authorization, and execution neutrality
     --- *)
  Utils.with_stated_config
    [ ("strict_observation_requests", "true") ]
    (fun () ->
      let ctx = run ~name:"oq_unobserved" [ (m.value, Materialize) ] in
      (* Existing contexts: structural/availability verdicts MUST take precedence over
         Not_observed. *)
      p "strict: Unobservable_local (root) keeps precedence over Not_observed"
        (match obs ctx h with Unobservable_local path -> same_path path [ h ] | _ -> false);
      p "strict: Unobservable_local (path) keeps precedence over Not_observed"
        (match obs ctx u with Unobservable_local path -> same_path path [ u; h ] | _ -> false);
      p "strict: Launch_bound keeps precedence over Not_observed"
        (match obs lctx e with Launch_bound (path, _) -> same_path path [ e ] | _ -> false);
      p "strict: Slice_view keeps precedence over Not_observed"
        (match obs sctx s with Slice_view parent -> Tn.equal parent base.value | _ -> false);
      p "strict: Needs_context keeps precedence over Not_observed"
        (match obs dctx w3 with Needs_context [ l ] -> Tn.equal l w3.value | _ -> false);
      p "strict: Not_computed keeps precedence over Not_observed"
        (match obs ctx fresh with Not_computed -> true | _ -> false);
      p "strict: Host_init remains readable under strict mode"
        (match obs ctx lit with Host_init -> true | _ -> false);
      (* Unrequested Stored and Recomputable nodes become Not_observed. *)
      p "strict: unrequested Recomputable v becomes Not_observed"
        (match obs ctx v with Not_observed -> true | _ -> false);
      p "strict: unrequested Stored m (Materialize alone) becomes Not_observed"
        (match obs ctx m with Not_observed -> true | _ -> false);
      p "strict: observability_tag for Not_observed is <not-observed>"
        (Option.equal String.equal (Context.observability_tag (obs ctx m)) (Some "<not-observed>"));
      let not_obs_msg =
        Option.value_exn ~here:[%here] (Context.explain_observability ctx m.value (obs ctx m))
      in
      p "strict: explain_observability names the node and producing-compile Observe remedy"
        (String.is_substring not_obs_msg
           ~substring:(Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name m.value))
        && String.is_substring not_obs_msg ~substring:"Tnode.Observe");
      let refuses f =
        match f () with
        | _ -> false
        | exception Utils.User_error msg -> String.is_substring msg ~substring:"Tnode.Observe"
      in
      p "strict: to_host refuses Not_observed stored node"
        (refuses (fun () -> Context.to_host ctx m.value));
      p "strict: to_host refuses Not_observed recomputable node"
        (refuses (fun () -> Context.to_host ctx v.value));
      p "strict: to_host_all refuses when any node is Not_observed"
        (refuses (fun () -> Context.to_host_all ctx [ out.value; m.value ]));
      p "strict: Tensor.print renders <not-observed> non-throwing"
        (try
           Tensor.print ~ctx ~with_code:false ~with_grad:false `Inline m;
           true
         with _ -> false);
      (* Sibling compilation in both orders: neither contaminates the other. *)
      let sx = TDSL.ndarray [| 2.; 5. |] ~label:[ "oq_sx" ] ~output_dims:[ 2 ] () in
      let%op sy = (sx *. 3) + 1 in
      let comp = Tensor.consume_forward_code sy in
      let base_root = Context.cpu () in
      (* Order A: observed sibling first, then unobserved sibling. *)
      let obs_a, r_obs_a =
        Context.compile ~name:"oq_sib_obs_a" base_root comp IDX.empty
          ~requests:[ (sy.value, Tn.Materialize); (sy.value, Tn.Observe) ]
      in
      let obs_a = Context.run obs_a r_obs_a in
      let unobs_a, r_unobs_a =
        Context.compile ~name:"oq_sib_unobs_a" base_root comp IDX.empty
          ~requests:[ (sy.value, Tn.Materialize) ]
      in
      let unobs_a = Context.run unobs_a r_unobs_a in
      (* Order B: unobserved sibling first, then observed sibling. *)
      let base_root_b = Context.cpu () in
      let unobs_b, r_unobs_b =
        Context.compile ~name:"oq_sib_unobs_b" base_root_b comp IDX.empty
          ~requests:[ (sy.value, Tn.Materialize) ]
      in
      let unobs_b = Context.run unobs_b r_unobs_b in
      let obs_b, r_obs_b =
        Context.compile ~name:"oq_sib_obs_b" base_root_b comp IDX.empty
          ~requests:[ (sy.value, Tn.Materialize); (sy.value, Tn.Observe) ]
      in
      let obs_b = Context.run obs_b r_obs_b in
      p "strict: sibling isolation in both compile orders"
        ((match (obs obs_a sy, obs unobs_a sy, obs unobs_b sy, obs obs_b sy) with
           | Stored, Not_observed, Not_observed, Stored -> true
           | _ -> false)
        && Array.equal Float.equal (Context.get_values obs_a sy.value) [| 7.; 16. |]
        && Array.equal Float.equal (Context.get_values obs_b sy.value) [| 7.; 16. |]);
      (* Legacy Tnode.set_observable (before or after compile) NEVER authorizes strict reads. *)
      let lx = TDSL.ndarray [| 4.; 9. |] ~label:[ "oq_lx" ] ~output_dims:[ 2 ] () in
      let%op ly_pre = lx + 2 in
      let%op ly_post = lx + 3 in
      Tn.set_observable ly_pre.value;
      let c_pre, r_pre =
        Context.compile ~name:"oq_legacy_pre" (Context.cpu ())
          (Tensor.consume_forward_code ly_pre)
          IDX.empty
          ~requests:[ (ly_pre.value, Tn.Materialize) ]
      in
      let c_pre = Context.run c_pre r_pre in
      let c_post, r_post =
        Context.compile ~name:"oq_legacy_post" (Context.cpu ())
          (Tensor.consume_forward_code ly_post)
          IDX.empty
          ~requests:[ (ly_post.value, Tn.Materialize) ]
      in
      let c_post = Context.run c_post r_post in
      Tn.set_observable ly_post.value;
      p "strict: legacy Tnode.set_observable before or after compile does not authorize reads"
        (match (obs c_pre ly_pre, obs c_post ly_post) with
        | Not_observed, Not_observed -> true
        | _ -> false);
      (* A later read-only or empty Noop compile carrying (tn, Observe) cannot retroactively
         authorize an unobserved computed node. *)
      let%op reader_out = sy *. 2 in
      let ro_ctx, r_ro =
        Context.compile ~name:"oq_ro_obs" unobs_a
          (Tensor.consume_forward_code reader_out)
          IDX.empty
          ~requests:
            [
              (sy.value, Tn.Observe);
              (reader_out.value, Tn.Materialize);
              (reader_out.value, Tn.Observe);
            ]
      in
      let ro_ctx = Context.run ro_ctx r_ro in
      let noop_ctx, r_noop =
        Context.compile ~name:"oq_noop_obs" unobs_a
          (Ir.Assignments.with_requests [ (sy.value, Tn.Observe) ] Ir.Assignments.empty_comp)
          IDX.empty
      in
      let noop_ctx = Context.run noop_ctx r_noop in
      p "strict: read-only compile with Observe does not retroactively authorize sy"
        ((match obs ro_ctx sy with Not_observed -> true | _ -> false)
        && Array.equal Float.equal (Context.get_values ro_ctx reader_out.value) [| 14.; 32. |]);
      p "strict: empty Noop compile with Observe does not retroactively authorize sy"
        (match obs noop_ctx sy with Not_observed -> true | _ -> false));
  (* --- Local review fixes: dead-loop write grants nothing; autotune snapshot/restore stays
     independent of strict_observation_requests without manufacturing grants --- *)
  let open Ll_test in
  let dl_mk = node_factory ~first_id:9200 ~dims:[| 4 |] () in
  let dl_src = dl_mk "dl_src" and dl_buf = dl_mk "dl_buf" in
  let dl_i = sym () and dl_j = sym () in
  let dl_prod =
    optimize_in ~materialized:[ dl_src; dl_buf ] (Ll.empty_optimize_ctx ()) ~name:"oq_dl_prod"
      (loop_n dl_i 4 (set dl_buf [| iter dl_i |] (add (get dl_src [| iter dl_i |]) (c 5.))))
  in
  let dl_ctx, dl_r = link ~ctx:(Context.cpu ()) ~name:"oq_dl_prod" dl_prod in
  let dl_ctx = Context.set_values dl_ctx dl_src [| 1.; 2.; 3.; 4. |] in
  let dl_ctx = Context.run dl_ctx dl_r in
  let dl_dead_octx =
    let placements =
      Result.ok_or_failwith
        (Result.map_error
           (Tn.Placements.apply_requests (Context.placements dl_ctx)
              ~requests:[ (dl_buf, Tn.Observe) ]
              ())
           ~f:(fun r -> Sexp.to_string (Tn.Placements.sexp_of_refusal r)))
    in
    { (Ll.empty_optimize_ctx ()) with placements }
  in
  let dl_dead_opt =
    optimize_in dl_dead_octx ~name:"oq_dl_dead"
      (loop ~from_:1 ~upto:0 dl_j (set dl_buf [| iter dl_j |] (c 99.)))
  in
  let dl_after, dl_dead_r = link ~ctx:dl_ctx ~name:"oq_dl_dead" dl_dead_opt in
  let dl_after = Context.run dl_after dl_dead_r in
  Utils.with_stated_config
    [ ("strict_observation_requests", "true") ]
    (fun () ->
      p "strict: a dead-loop write with Observe does not authorize an existing unobserved buffer"
        (match Context.observability dl_after dl_buf with Not_observed -> true | _ -> false);
      let snap = Context.snapshot_for_autotune dl_ctx dl_buf in
      let restored = Context.restore_for_autotune dl_ctx dl_buf snap in
      p
        "strict: snapshot_for_autotune reads and restore_for_autotune restores without granting \
         readback"
        (Array.equal Float.equal (Ir.Ndarray.retrieve_flat_values snap) [| 6.; 7.; 8.; 9. |]
        && match Context.observability restored dl_buf with Not_observed -> true | _ -> false);
      let diag_vals = Context.read_for_diagnostics dl_ctx dl_buf in
      p "strict: read_for_diagnostics reads an unobserved buffer without granting readback"
        (Array.equal Float.equal diag_vals [| 6.; 7.; 8.; 9. |]
        && match Context.observability dl_ctx dl_buf with Not_observed -> true | _ -> false));
  (* Padded-intermediate diagnostic readback and replay control: [read_for_diagnostics] must strip
     physical padding margins just like [get_values], so feeding its result back through
     [Context.set_values] (as [Bench_seed_parity.replayed_reference] does) preserves every logical
     interior element without shifting margins into the interior. *)
  let pad_x =
    TDSL.ndarray
      (Array.init 9 ~f:(fun i -> Float.of_int ((i + 1) * 10)))
      ~label:[ "oq_pad_x" ] ~output_dims:[ 3; 3; 1 ] ()
  in
  let%op pad_mid = pad_x + 1. in
  let pad_conv =
    Ocannl.Nn_blocks.conv2d ~label:[ "oq_pad_conv" ] ~kernel_size:3 ~use_padding:true
      ~out_channels:1 ()
  in
  let pad_out = pad_conv pad_mid in
  let pad_comp =
    Ir.Assignments.with_requests
      [
        (pad_mid.value, Tn.Materialize); (pad_out.value, Tn.Materialize); (pad_out.value, Tn.Observe);
      ]
      (Tensor.consume_forward_code pad_out)
  in
  let pad_ctx = Train.init_params (Context.cpu ()) IDX.empty pad_out in
  let pad_ctx, pad_r = Context.compile ~name:"oq_pad_prod" pad_ctx pad_comp IDX.empty in
  let pad_ctx = Context.run pad_ctx pad_r in
  let want_pad = Array.init 9 ~f:(fun i -> Float.of_int (((i + 1) * 10) + 1)) in
  let want_replay = Array.map want_pad ~f:(fun v -> v +. 100.) in
  let%op pad_copy = pad_mid + 100. in
  let pad_copy_comp =
    Ir.Assignments.with_requests
      [ (pad_copy.value, Tn.Materialize); (pad_copy.value, Tn.Observe) ]
      (Tensor.consume_forward_code pad_copy)
  in
  let replay_ctx, replay_r =
    Context.compile ~name:"oq_pad_replay" pad_ctx pad_copy_comp IDX.empty
  in
  Utils.with_stated_config
    [ ("strict_observation_requests", "true") ]
    (fun () ->
      p "premise: padded conv input intermediate has non-empty physical padding and is Not_observed"
        (Option.is_some (Tn.get_padding pad_mid.value)
        &&
        match Context.observability pad_ctx pad_mid.value with
        | Not_observed -> true
        | _ -> false);
      let diag_pad = Context.read_for_diagnostics pad_ctx pad_mid.value in
      p "strict: read_for_diagnostics returns unpadded logical values without granting readback"
        (Array.equal Float.equal diag_pad want_pad
        &&
        match Context.observability pad_ctx pad_mid.value with
        | Not_observed -> true
        | _ -> false);
      let replay_ctx = Context.set_values replay_ctx pad_mid.value (Array.create ~len:9 (-999.)) in
      let replay_ctx = Context.set_values replay_ctx pad_mid.value diag_pad in
      let replay_ctx = Context.run replay_ctx replay_r in
      p
        "strict: replaying read_for_diagnostics values through Context.set_values preserves \
         interior"
        (Array.equal Float.equal (Context.get_values replay_ctx pad_copy.value) want_replay));
  (* A scheduled transform that drops a writer kernel via [Scheduled.cut] must not grant [Observe]
     to an existing unobserved buffer from pre-transform [lowered.llc] writes. *)
  let tw_x_in = TDSL.ndarray [| 2.; 3. |] ~label:[ "oq_tw_in" ] ~output_dims:[ 2 ] () in
  let%op tw_x = tw_x_in + 10 in
  let tw_ctx, tw_prod_r =
    Context.compile ~name:"oq_tw_prod" (Context.cpu ())
      (Tensor.consume_forward_code tw_x)
      IDX.empty
      ~requests:[ (tw_x.value, Tn.Materialize) ]
  in
  let tw_ctx = Context.run tw_ctx tw_prod_r in
  let%op tw_y = tw_x_in *. 5 in
  let tw_both =
    let c =
      [%cd
        tw_x =: tw_x_in + 99;
        tw_y =: tw_x_in *. 5]
    in
    { c with asgns = Ir.Assignments.Block_comment ("oq_tw_cut", c.asgns) }
  in
  let writes_tn tn stmt =
    let found = ref false in
    Ll_test.walk stmt ~on_stmt:(fun s ->
        if Option.exists (Ll.direct_write s) ~f:(Tn.equal tn) then found := true);
    !found
  in
  let tw_after, tw_cut_r =
    Context.compile ~name:"oq_tw_cut"
      ~kernels_transform:(fun (opt : Ll.optimized) ->
        let lines = Ll.flat_lines [ opt.llc ] in
        let y_only = List.filter lines ~f:(writes_tn tw_y.value) in
        Ll.Scheduled.cut opt [ Ll.unflat_lines y_only ])
      tw_ctx tw_both IDX.empty
      ~requests:[ (tw_x.value, Tn.Observe); (tw_y.value, Tn.Materialize); (tw_y.value, Tn.Observe) ]
  in
  let tw_after = Context.run tw_after tw_cut_r in
  Utils.with_stated_config
    [ ("strict_observation_requests", "true") ]
    (fun () ->
      p "strict: surviving kernel output tw_y is Stored and reads back expected values"
        ((match obs tw_after tw_y with Stored -> true | _ -> false)
        && Array.equal Float.equal (Context.get_values tw_after tw_y.value) [| 10.; 15. |]);
      p
        "strict: a writer dropped by kernels_transform + Scheduled.cut does not authorize existing \
         unobserved tw_x"
        (match obs tw_after tw_x with Not_observed -> true | _ -> false));
  (* --- Execution neutrality of strict_observation_requests --- *)
  let module SC = Ir.Schedule_cache in
  let nx = TDSL.ndarray [| 1.5; 2.5 |] ~label:[ "oq_nx" ] ~output_dims:[ 2 ] () in
  let%op ny = (nx *. 4) + 1 in
  let ncomp =
    Ir.Assignments.with_requests
      [ (ny.value, Tn.Materialize); (ny.value, Tn.Observe) ]
      (Tensor.consume_forward_code ny)
  in
  let compile_with strict =
    Utils.with_stated_config
      [ ("strict_observation_requests", Bool.to_string strict) ]
      (fun () ->
        let root = Context.cpu () in
        let l = Context.lower ~name:("oq_neutral_" ^ Bool.to_string strict) root ncomp IDX.empty in
        let opt = Context.lowered l in
        let ctx, r = Context.link (Context.compile_lowered root l) in
        let ctx = Context.run ctx r in
        ( SC.digest (SC.canonicalize_source ~lineage:(Context.placements root) opt),
          SC.digest (SC.canonicalize opt),
          Sexp.to_string (Tn.Placements.sexp_of_open_ (Context.placements ctx)),
          Context.get_values ctx ny.value ))
  in
  let s_off, c_off, p_off, v_off = compile_with false in
  let s_on, c_on, p_on, v_on = compile_with true in
  p "strict_observation_requests is execution-neutral for authorized programs"
    (String.equal s_off s_on && String.equal c_off c_on && String.equal p_off p_on
    && Array.equal Float.equal v_off v_on)

(* --- The replay filter, on hand-built code --- *)
let () =
  let open Ll_test in
  let mk = node_factory ~first_id:9000 ~dims:[| 4 |] () in
  let self = mk "rf_self" and sib = mk "rf_sibling" and src = mk "rf_src" in
  let sib_src = mk "rf_sib_src" in
  let i = sym () and launch = sym () in
  let body extra =
    loop_n i 4
      (seq
         (set self [| iter i |] (add (get src [| iter i |]) extra))
         (* The sibling setter reads its own source at a launch index. *)
         (set sib [| iter i |] (get sib_src [| iter launch |])))
  in
  let facts = Ll.replay_facts ~self (body (c 1.)) in
  p "the replay reads self's source" (Set.equal facts.replay_reads (Set.singleton (module Tn) src));
  p "a sibling setter's read and launch symbol are not the replay's"
    (Set.is_empty facts.replay_free_symbols);
  let facts = Ll.replay_facts ~self (body (embed launch)) in
  p "self's own launch symbol is free"
    (Set.equal facts.replay_free_symbols (Set.singleton (module Ir.Indexing.Symbol) launch));
  let facts =
    Ll.replay_facts ~self (body (Ll.Get_merge_buffer (sib_src, Idx.Index_vec.singleton (iter i))))
  in
  p "a merge-buffer read in self's setter is reported" facts.replay_merge_reads;
  let dead = loop ~from_:1 ~upto:0 i (set self [| iter i |] (get src [| iter i |])) in
  p "a dead loop replays nothing" (Set.is_empty (Ll.replay_facts ~self dead).replay_reads)

(* --- A stored computation reading a merge buffer, through a real context (gh-ocannl-1741) --- [mv]
   is written from [mt]'s merge buffer, filled by a [Context.copy ~into_merge_buffer], and read
   within the same routine by the materialized [mo], so the lineage stores [mv]'s merge-reading
   computation. A merge buffer holds one transfer, so no other context can serve the read. The leg
   runs on one cc device and on a multidev_cc pair. *)
let () =
  let merge_leg ~tag make_ctx =
    let%op mt = [ 1.; 2. ] + [ 10.; 20. ] in
    let%op mv = [ 0.; 0. ] + [ 0.; 0. ] in
    let%op mo = [ 0.; 0. ] + [ 0.; 0. ] in
    let src = Train.forward_once (make_ctx ()) mt in
    let dst = Train.forward_once (make_ctx ()) mt in
    let dst = Context.copy ~into_merge_buffer:Copy ~src ~dst mt.Tensor.value in
    let consumer =
      [%cd
        mv =: mt.merge;
        mo =: mv + mv]
    in
    let consumer =
      { consumer with asgns = Ir.Assignments.Block_comment ("oq_merge_" ^ tag, consumer.asgns) }
    in
    let ctx, routine =
      Context.compile
        ~requests:[ (mo.value, Materialize); (mo.value, Observe) ]
        dst consumer IDX.empty
    in
    let ctx = Context.run ctx routine in
    p (tag ^ ": the merge reader mv is virtual") (is_mode Tn.Virtual ctx mv);
    p
      (tag ^ ": the consumer read the transferred values")
      (Array.equal Float.equal (Context.get_values ctx mo.Tensor.value) [| 22.; 44. |]);
    p
      (tag ^ ": mv, whose stored computation reads a merge buffer, is unobservable")
      (match obs ctx mv with Unobservable_merge path -> same_path path [ mv ] | _ -> false);
    Utils.with_stated_config
      [ ("strict_observation_requests", "true") ]
      (fun () ->
        p
          (tag ^ ": strict mode preserves Unobservable_merge precedence over Not_observed")
          (match obs ctx mv with Unobservable_merge path -> same_path path [ mv ] | _ -> false));
    show ctx (tag ^ " mv") mv
  in
  merge_leg ~tag:"cc" (fun () -> Context.cpu ());
  merge_leg ~tag:"multidev_cc" (fun () -> Context.cpu ~threads:2 ())

(* --- The internal-error branch, on a hand-built lineage (gh-ocannl-1741) --- A compile that stores
   a computation decides every node it reads, so no pipeline reaches the branch; a stored component
   replaced after the link, reading a node no placement was decided for, does. Before the
   replacement the same query answers. *)
let () =
  let open Ll_test in
  let mk = node_factory ~first_id:9100 ~dims:[| 4 |] () in
  let src = mk "ie_src" and v = mk "ie_v" and out = mk "ie_out" and ghost = mk "ie_ghost" in
  let i = sym () and j = sym () and k = sym () in
  let code =
    seq
      (loop_n i 4 (set v [| iter i |] (add (get src [| iter i |]) (c 1.))))
      (loop_n j 4 (set out [| iter j |] (mul (get v [| iter j |]) (c 2.))))
  in
  let o =
    optimize_in ~materialized:[ src; out ] (Ll.empty_optimize_ctx ()) ~name:"oq_internal" code
  in
  p "the hand-built v is virtual" (known_virtual o v);
  let ctx, _ = link ~ctx:(Context.cpu ()) ~name:"oq_internal" o in
  let internal_error ctx =
    match Context.observability ctx v with
    | exception Failure msg -> String.is_substring msg ~substring:"internal error"
    | _ -> false
  in
  p "before the replacement, v's query answers" (not (internal_error ctx));
  let with_comps ~name computations =
    let o' = { o with Ll.optimize_ctx = { o.Ll.optimize_ctx with Ll.computations } } in
    fst (link ~ctx:(Context.cpu ()) ~name o')
  in
  let comps = o.Ll.optimize_ctx.Ll.computations in
  let ctx_ghost =
    with_comps ~name:"oq_internal_ghost"
      (Map.update comps v ~f:(function
        | Some ((idx, _) :: _) ->
            [ (idx, loop_n k 4 (set v [| iter k |] (get ghost [| iter k |]))) ]
        | _ -> []))
  in
  p "a stored computation reading an undecided node is an internal error" (internal_error ctx_ghost);
  let ctx_empty = with_comps ~name:"oq_internal_empty" (Map.set comps ~key:v ~data:[]) in
  p "a virtual node with an empty stored computation is an internal error"
    (internal_error ctx_empty)
