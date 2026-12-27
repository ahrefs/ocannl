(* gh-ocannl-852: a compile is three explicit stages -- [Context.lower], [Context.compile_lowered],
   [Context.link] -- and [Context.compile] is their composition. Pinned here on the selected
   backend, in this order.

   The stages called one by one compute what the composition computes. Code is linked as often as
   wanted: each link is a routine of its own, on buffers of its own, and only the first can compile
   anything. A lowering belongs to the compilation lineage it was lowered from. The lineage's
   refusals are decided where a program enters: at [lower]; for a hand-built lowering carrying a
   program ([Context.lowering_as_written ~program]) at [compile_lowered]; and again at
   [compile_lowered] for a lowering whose lineage state has linked routines since. Code is compiled
   under the settings it was rendered under, whatever they are by its link. A failure of the
   lowering itself is reported at the lowering phase, by the stage and by the composition alike.

   The routine is [persistent_state]'s carried accumulator, [acc <- acc / 2 + x]: its two runs from
   a seed are exact by construction, and tell a routine's own buffer from a sibling's. *)

open Base
open Ocannl.Operation.DSL_modules
open Verdict.Claims
module Asgns = Ir.Assignments
module Tn = Ir.Tnode

let dims = 4
let empty = Ir.Indexing.Empty

let input () =
  NTDSL.init ~l:"x" ~prec:Ir.Ops.single ~o:[ dims ]
    ~f:(function [| i |] -> Float.of_int (i + 1) | _ -> assert false)
    ()

let carry () =
  Tensor.unsafe_reinitialize ();
  let x = input () in
  let comp = [%cd { acc } =: (!.0.5 *. acc) + x] in
  let acc =
    Set.find_exn comp.Asgns.embedded_nodes ~f:(fun tn -> Test_utils.Node_lookup.has_head tn "acc")
  in
  (Asgns.with_requests [ (x.Tensor.value, Tn.Materialize) ] comp, acc)

(* Two runs of acc <- acc / 2 + x from [scale * seed]: scale * seed / 4 + 3x / 2, in dyadic
   arithmetic over small integers. *)
let seed ~scale = Array.init dims ~f:(fun i -> scale *. 16. *. Float.of_int (i + 1))

let expected ~scale =
  Array.init dims ~f:(fun i ->
      (scale *. 4. *. Float.of_int (i + 1)) +. (1.5 *. Float.of_int (i + 1)))

let two_runs ~scale (ctx, routine) acc =
  let ctx = Context.set_values ctx acc (seed ~scale) in
  let ctx = Context.run ctx routine in
  Context.run ctx routine

let refused_as ~f thunk = match thunk () with _ -> false | exception exn -> f exn

let () =
  let comp, acc = carry () in
  let composed = Context.compile ~name:"cst_composed" (Context.auto ()) comp empty in
  p_all2 "the composition runs the carried accumulator"
    (Context.get_values (two_runs ~scale:1. composed acc) acc)
    (expected ~scale:1.) ~f:Float.equal;

  let comp, acc = carry () in
  let root = Context.auto () in
  let lowering = Context.lower ~name:"cst_staged" root comp empty in
  let opt_staged = Context.lowered lowering in
  let dom_staged = Placement_policy_check.domain_of ~comp ~lowered:opt_staged () in
  Placement_policy_check.check_placements ~label:"cst_staged (before sealing)"
    ~plc:opt_staged.Ir.Low_level.optimize_ctx.placements ~nodes:dom_staged ();
  let code = Context.compile_lowered root lowering in
  let first = Context.link code in
  let compiles = Context.backend_compiles () in
  let second = Context.link code in
  let dom_staged_post =
    Placement_policy_check.domain_of ~comp ~lowered:opt_staged
      ~segments:(snd first).Context.segments ()
  in
  Placement_policy_check.check_placements ~label:"cst_staged (post-compile)"
    ~plc:(Context.placements (fst first))
    ~nodes:dom_staged_post ();
  p "a second link of the same code compiles nothing" (Context.backend_compiles () = compiles);
  p "and gives a routine of its own"
    ((snd first).Context.routine_id <> (snd second).Context.routine_id);
  let ctx1 = two_runs ~scale:1. first acc in
  let ctx2 = two_runs ~scale:2. second acc in
  p_all2 "the stages called one by one compute what the composition computes"
    (Context.get_values ctx1 acc) (expected ~scale:1.) ~f:Float.equal;
  p_all2 "the second link's routine ran on buffers of its own" (Context.get_values ctx2 acc)
    (expected ~scale:2.) ~f:Float.equal;
  p_all2 "and left the first link's as they were" (Context.get_values ctx1 acc) (expected ~scale:1.)
    ~f:Float.equal;

  (* ahrefs/ocannl#1000 Slice 3: discarded open_ candidate cannot perturb sealed lineage or sibling
     links. *)
  let sealed_staged =
    Tn.Placements.seal
      (Context.placements (fst first))
      ~nodes:dom_staged_post ~writers:dom_staged_post ~provenance:(Tn.Site "99:test-setup")
  in
  let discarded = Tn.Placements.start sealed_staged in
  let _ = Tn.Placements.propose discarded acc Tn.Virtual (Tn.Site "99:test-setup") in
  let sibling_open = Tn.Placements.start sealed_staged in
  p "discarded Placements.open_ candidate cannot perturb sealed lineage"
    (Tn.equal_decision (Tn.Placements.decided_exn sealed_staged acc) Tn.On_device
    && Option.equal Tn.equal_decision (Tn.Placements.peek sibling_open acc) (Some Tn.On_device));

  (* ahrefs/ocannl#1000 Slice 4 (Y1b): candidates of one frontier place a node in different ways,
     and one of them fails halfway. Only the link of one says what the lineage holds. *)
  let module LL = Ir.Low_level in
  Tensor.unsafe_reinitialize ();
  let x = input () in
  let%op mid = x + x in
  let%op out = mid + x in
  let forward =
    Ocannl.Train.forward out |> Asgns.with_requests [ (x.Tensor.value, Tn.Materialize) ]
  in
  let site = Tn.Site "991:test-setup" in
  let mid = mid.Tensor.value in
  let nodes = Ll_test.node_factory ~first_id:1_000_400 ~dims:[| dims |] () in
  let tile_a = nodes "cst_tile_a" and tile_b = nodes "cst_tile_b" in
  (* Local by its own declaration, as some of a schedule's nodes are: no placement names it. *)
  let declared = nodes ~kind:(Minted { role = Minted_local; by = site }) "cst_declared" in
  let hold tn (seg : LL.optimized) =
    {
      seg with
      LL.traced_store = Map.add_exn seg.traced_store ~key:tn ~data:(LL.default_traced_array tn);
    }
  in
  let mint tile (seg : LL.optimized) =
    {
      seg with
      LL.optimize_ctx = LL.place seg.LL.optimize_ctx tile Tn.Local site;
      traced_store = Map.add_exn seg.traced_store ~key:tile ~data:(LL.default_traced_array tile);
    }
  in
  let entry ctx tn = Ll_test.placement_entry (Context.placements ctx) tn in
  let root = Context.decide_materialized (Context.auto ()) [ mid ] in
  let root_nodes = Tn.Placements.nodes (Context.placements root) in
  let lower name = Context.lower ~name root forward empty in
  let candidate name ~f = Context.compile_lowered ~kernels_transform:f root (lower name) in
  let failed = "injected transform failure" in
  let held = ref None in
  p "a candidate failing after it placed a node is reported"
    (refused_as
       ~f:(function Failure msg -> String.equal msg failed | _ -> false)
       (fun () ->
         candidate "cst_failed" ~f:(fun o ->
             held := Some (mint tile_a o);
             failwith failed)));
  p "(control) the failed candidate had placed it"
    (Option.exists !held ~f:(fun o -> Ll_test.known_local o tile_a));
  (* One kernel per statement: the second one mints a tile the first never sees. *)
  let fissioned =
    candidate "cst_segments" ~f:(fun o ->
        let statement = function LL.Comment _ -> false | _ -> true in
        match List.filter (LL.flat_lines [ o.LL.llc ]) ~f:statement with
        | first :: rest ->
            LL.Scheduled.build_exn o.optimize_ctx
              [ (first, Fn.id); (LL.unflat_lines rest, fun seg -> hold declared (mint tile_b seg)) ]
              ~f:(fun optimize_ctx _ (llc, prepare) -> prepare { o with llc; optimize_ctx })
        | [] -> LL.Scheduled.whole o)
  in
  (* Every kernel declares such a node and the hardware gate counts it, though no code names it: a
     cache key has to say where it lives. *)
  let declared_on_device =
    nodes ~kind:(Minted { role = Minted_device; by = site }) "cst_declared_dev"
  in
  let keys = ref None in
  let whole =
    candidate "cst_whole" ~f:(fun o ->
        let o = mint tile_a o in
        let facts tn =
          let held = hold tn o in
          let digest with_placements =
            Ir.Schedule_cache.(digest (canonicalize ~with_placements held))
          in
          (digest true, digest false, Ir.Schedule.thread_private_bytes held)
        in
        keys := Some (facts declared, facts declared_on_device);
        LL.Scheduled.whole o)
  in
  p "a node a segment only declares keys the program by where it lives, not its structure"
    (Option.exists !keys ~f:(fun ((key, structure, bytes), (key', structure', bytes')) ->
         (not (String.equal key key')) && String.equal structure structure' && bytes > bytes'));
  p "compiling candidates leaves the frontier's placements as they were"
    (Set.equal root_nodes (Tn.Placements.nodes (Context.placements root)));
  let ctx_seg, routine_seg = Context.link fissioned in
  let ctx_whole, routine_whole = Context.link whole in
  let placed_by_candidate = function
    | Some (Tn.Local, by) -> Tn.equal_provenance by site
    | _ -> false
  in
  p "the linked lineage holds the tile a segment minted, placed as the segment placed it"
    (List.length routine_seg.Context.segments = 2 && placed_by_candidate (entry ctx_seg tile_b));
  p "sibling candidates' links hold their own tiles only"
    (placed_by_candidate (entry ctx_whole tile_a)
    && Option.is_none (entry ctx_whole tile_b)
    && Option.is_none (entry ctx_seg tile_a));
  p_all "every kernel is compiled with the routine's one placement" routine_seg.Context.segments
    ~f:(fun seg ->
      Tn.equal_decision (Tn.Placements.decided_exn seg.LL.optimize_ctx.placements tile_b) Tn.Local);
  p "a node a segment declares and places nowhere is sealed with the routine"
    (placed_by_candidate (entry ctx_seg declared));
  p "a link makes the routine's placements final for the lineage"
    (match Tn.Placements.propose (Context.placements ctx_seg) tile_b Tn.On_device site with
    | Error (Tn.Placements.Already_sealed _) -> true
    | _ -> false);
  let expected_out = Array.init dims ~f:(fun i -> 3. *. Float.of_int (i + 1)) in
  p_all "both candidates compute the program's values"
    [ (ctx_seg, routine_seg); (ctx_whole, routine_whole) ]
    ~f:(fun (ctx, routine) ->
      Array.equal Float.equal
        (Context.get_values (Context.run ctx routine) out.Tensor.value)
        expected_out);

  let comp, _ = carry () in
  let lowering = Context.lower ~name:"cst_foreign" (Context.auto ()) comp empty in
  p "a lowering is compiled on the compilation lineage it was lowered from"
    (refused_as
       ~f:(function
         | Invalid_argument msg -> String.is_substring msg ~substring:"compilation lineage"
         | _ -> false)
       (fun () -> Context.compile_lowered (Context.auto ()) lowering));

  Tensor.unsafe_reinitialize ();
  let x = input () in
  let%op y = x + x in
  let forward = Ocannl.Train.forward y in
  let root = Context.auto () in
  let sibling = Context.lower ~name:"cst_fwd_sibling" root forward empty in
  let owner, _ = Context.compile ~name:"cst_fwd" root forward empty in
  let user_error = function Utils.User_error _ -> true | _ -> false in
  p "lower refuses a program whose fragment the lineage already owns"
    (refused_as ~f:user_error (fun () -> Context.lower ~name:"cst_fwd_again" owner forward empty));
  p "a hand-built lowering carrying that program is refused where it is compiled"
    (refused_as ~f:user_error (fun () ->
         Context.compile_lowered owner
           (Context.lowering_as_written ~name:"cst_fwd_as_written" ~program:forward
              (Context.lowered sibling))));
  p_all2 "the sibling lowering of it, made before the owner linked, still compiles and runs"
    (let ctx, routine = Context.link (Context.compile_lowered root sibling) in
     Context.get_values (Context.run ctx routine) y.Tensor.value)
    (Array.init dims ~f:(fun i -> 2. *. Float.of_int (i + 1)))
    ~f:Float.equal;

  (* One lineage state under two frontiers: a hand-built lowering's link keeps its record's lineage
     state, so the contexts of two such links share it. A lowering admitted on the first must not
     ride that identity past the fragments the second has linked. *)
  Tensor.unsafe_reinitialize ();
  let x = input () in
  let%op z = x + x in
  let forward = Ocannl.Train.forward z in
  let record = Context.lowered (Context.lower ~name:"cst_shared" (Context.auto ()) forward empty) in
  let as_written ?program name = Context.lowering_as_written ~name ?program record in
  let link_as_written ctx lowering =
    fst (Context.link (Context.compile_lowered ~lowered_transform:(fun o -> [ o ]) ctx lowering))
  in
  let first = link_as_written (Context.auto ()) (as_written "cst_shared_a") in
  let lowering = Context.lower ~name:"cst_shared_lowered" first forward empty in
  let second = link_as_written first (as_written ~program:forward "cst_shared_b") in
  p "a lowering is admitted again where its lineage state has since linked the program"
    (refused_as ~f:user_error (fun () -> Context.compile_lowered second lowering));
  let is_foreign_lineage = function
    | Invalid_argument msg -> String.is_substring msg ~substring:"another context's compilation"
    | _ -> false
  in
  let record_diff_comps =
    let octx = record.Ir.Low_level.optimize_ctx in
    {
      record with
      Ir.Low_level.optimize_ctx =
        { octx with computations = Map.set octx.computations ~key:x.Tensor.value ~data:[] };
    }
  in
  let second_diff =
    link_as_written first (Context.lowering_as_written ~name:"cst_shared_diff" record_diff_comps)
  in
  p "same placements with different persistent computations is refused as a foreign lineage"
    (refused_as ~f:is_foreign_lineage (fun () -> Context.compile_lowered second_diff lowering));
  (* Soft preferences on undecided nodes live in [Placements.open_] and survive [seal]/[start] via
     [pending_soft], so changing either makes [same_lineage_state] refuse the lowering as
     foreign. *)
  let pref_node = nodes "cst_pref" in
  let record_diff_inline_prefs =
    let octx = record.Ir.Low_level.optimize_ctx in
    {
      record with
      Ir.Low_level.optimize_ctx =
        {
          octx with
          placements = Tn.Placements.set_soft_preference octx.placements pref_node Pref_inline;
        };
    }
  in
  let second_diff_inline =
    link_as_written first
      (Context.lowering_as_written ~name:"cst_shared_diff_inline" record_diff_inline_prefs)
  in
  p "same placements and computations with different inline_preferences is refused as foreign"
    (refused_as ~f:is_foreign_lineage (fun () ->
         Context.compile_lowered second_diff_inline lowering));
  let record_diff_fp_prefs =
    let octx = record.Ir.Low_level.optimize_ctx in
    {
      record with
      Ir.Low_level.optimize_ctx =
        {
          octx with
          placements = Tn.Placements.set_soft_preference octx.placements pref_node Pref_footprint;
        };
    }
  in
  let second_diff_fp =
    link_as_written first
      (Context.lowering_as_written ~name:"cst_shared_diff_fp" record_diff_fp_prefs)
  in
  p "same placements and computations with different footprint_preferences is refused as foreign"
    (refused_as ~f:is_foreign_lineage (fun () -> Context.compile_lowered second_diff_fp lowering));
  (* What a compile learned about overlapping buffers is part of the state: a lowering made before
     it would link without it, and later codegen would declare those buffers [restrict]. *)
  let record_diff_alias =
    let octx = record.Ir.Low_level.optimize_ctx in
    {
      record with
      Ir.Low_level.optimize_ctx =
        { octx with alias_candidates = Set.add octx.alias_candidates x.Tensor.value };
    }
  in
  let second_diff_alias =
    link_as_written first
      (Context.lowering_as_written ~name:"cst_shared_diff_alias" record_diff_alias)
  in
  p "same placements and computations with different alias_candidates is refused as foreign"
    (refused_as ~f:is_foreign_lineage (fun () -> Context.compile_lowered second_diff_alias lowering));
  (* A decision is recorded in the child it returns, so what is decided on a sibling is nothing to
     the contexts that share the state the lowering was made from. *)
  let compiles ctx =
    match Context.compile_lowered ctx lowering with
    | (_ : Context.code) -> true
    | exception Invalid_argument _ -> false
  in
  let decided =
    Context.decide_footprint (Context.decide_inline first [ x.Tensor.value ]) [ z.Tensor.value ]
  in
  p "after a decision on a sibling, a lowering compiles on its own context" (compiles first);
  p "after a decision on a sibling, it compiles on another context of the same lineage state"
    (compiles (link_as_written first (as_written "cst_shared_c")));
  p "a sibling whose decision recorded nothing is of the same lineage state"
    (compiles (Context.decide_inline first []));
  p "the sibling that holds the decision is refused as foreign"
    (refused_as ~f:is_foreign_lineage (fun () -> Context.compile_lowered decided lowering));

  (* ahrefs/ocannl#1000 Slice 3 (Y5b): with buffer_aliasing enabled, compiling an as_written
     lowering with alias-eligible intermediates leaves the input record's persistent
     alias_candidates untouched, registers them on shipped segments and child lineage, and still
     preserves shared-record lineage identity for frontier re-admission across links. *)
  Utils.with_stated_config
    [ ("buffer_aliasing", "true") ]
    (fun () ->
      Tensor.unsafe_reinitialize ();
      let x = input () in
      let%op h1 = x + x in
      let%op h2 = h1 + x in
      let%op out = h2 + x in
      let chain_fwd =
        Ocannl.Train.forward out
        |> Asgns.with_requests
             [ (h1.Tensor.value, Tn.Materialize); (h2.Tensor.value, Tn.Materialize) ]
      in
      let chain_rec =
        Context.lowered (Context.lower ~name:"cst_alias_shared" (Context.auto ()) chain_fwd empty)
      in
      let aw ?program name = Context.lowering_as_written ~name ?program chain_rec in
      let compile_and_link ctx low =
        Context.link (Context.compile_lowered ~lowered_transform:(fun o -> [ o ]) ctx low)
      in
      let aw_first, r_first = compile_and_link (Context.auto ()) (aw "cst_alias_a") in
      p "as_written under buffer_aliasing leaves input record alias_candidates empty"
        (Set.is_empty chain_rec.Ir.Low_level.optimize_ctx.Ir.Low_level.alias_candidates);
      p "as_written under buffer_aliasing registers candidates on shipped segments"
        (List.exists r_first.Context.segments ~f:(fun seg ->
             not (Set.is_empty seg.Ir.Low_level.optimize_ctx.Ir.Low_level.alias_candidates)));
      let aw_low = Context.lower ~name:"cst_alias_low" aw_first chain_fwd empty in
      let aw_second, _ = compile_and_link aw_first (aw ~program:chain_fwd "cst_alias_b") in
      p "as_written under buffer_aliasing preserves shared lineage for frontier re-admission"
        (refused_as ~f:user_error (fun () -> Context.compile_lowered aw_second aw_low));
      let desc_low =
        Context.lower ~name:"cst_alias_desc" aw_first (Ocannl.Train.forward out) empty
      in
      p "descendant of an aliased as_written link inherits alias_candidates"
        (not
           (Set.is_empty
              (Context.lowered desc_low).Ir.Low_level.optimize_ctx.Ir.Low_level.alias_candidates)));

  (* A link is a stage of its own, so a setting can change between a compile and its link. A backend
     that compiles at link time (Metal) compiles the source under what it was rendered under:
     routine logging here, on while the code is compiled and off by its link. Nothing is run, so no
     log line is produced on any backend. *)
  let comp, _ = carry () in
  let root = Context.auto () in
  let lowering = Context.lower ~name:"cst_logged" root comp empty in
  let saved_log = Utils.settings.debug_log_from_routines in
  let saved_level = Utils.settings.log_level in
  Utils.settings.debug_log_from_routines <- true;
  Utils.settings.log_level <- Int.max 2 saved_level;
  let code =
    Exn.protect
      ~f:(fun () -> Context.compile_lowered root lowering)
      ~finally:(fun () ->
        Utils.settings.debug_log_from_routines <- saved_log;
        Utils.settings.log_level <- saved_level)
  in
  p "code rendered with routine logging links once the setting is off again"
    (match Context.link code with
    | _ -> true
    | exception exn ->
        Stdio.eprintf "link failed: %s (not part of the golden)\n" (Exn.to_string exn);
        false);

  (* A lowering that fails -- [persistent_state]'s accumulator forced virtual, which has no buffer
     to carry its state in -- is reported at the lowering phase, whichever entry lowered it. *)
  let comp, acc = carry () in
  let comp = Asgns.with_requests (Ll_test.inlined acc) comp in
  let module SO = Ir.Schedule_outcome in
  let failed_at outcome =
    match outcome () with
    | Ok _ -> None
    | Error (SO.Classified { phase; _ }) | Error (SO.Fatal { phase; _ }) -> Some phase
    | exception exn ->
        Stdio.eprintf "raised, not returned: %s (not part of the golden)\n" (Exn.to_string exn);
        None
  in
  let at_lowering phase = Option.equal SO.equal_phase phase (Some SO.Lowering) in
  p "a lowering that fails is reported at the lowering phase by its stage"
    (at_lowering
       (failed_at (fun () ->
            Context.lower_outcome ~name:"cst_unlowerable" ~provenance:SO.Candidate (Context.auto ())
              comp empty)));
  p "... and by the composition"
    (at_lowering
       (failed_at (fun () ->
            Context.compile_outcome ~name:"cst_unlowerable_composed" ~provenance:SO.Candidate
              (Context.auto ()) comp empty)))
