(* gh-ocannl-2660, gh-ocannl-2855, B16: a routine log's source line above each store names the store
   whether or not [.ll] dumps are requested, including stores built after [optimize] (such as
   [Schedule.Expand_zero]) and lowerings lowered without dumps or logging then compiled with logging
   switched on.

   [optimize] leaves stores' [debug] fields untouched, and [C_syntax] renders every blank-[debug]
   store at codegen time through one batch-wide [Low_level.store_source_printer] (minted once over
   [B.procs] with trailing ["__"] reserved), while keeping explicit non-blank [debug] verbatim and
   keeping all printers pure. Thus pre-schedule and post-schedule stores across segments always name
   a node alike. The rule runs this with routine logging to freshly cleaned stream files on and
   [.ll] dumps off. The claims hold the same on every backend; the backend that ran is printed on
   stderr. *)

open Base
open Verdict.Claims
module Asgns = Assignments
module Idx = Ir.Indexing
module LL = Ir.Low_level
module Ops = Ir.Ops
module Tn = Ir.Tnode

let backend_name = String.lowercase (Utils.get_global_arg ~arg_name:"backend" ~default:"")
let on_gpu = Ir.Backend_intf.binds_hardware_grid (Context.backend_facts_of_name backend_name)
let cc_leg = Verdict.leg ~when_:(not on_gpu) ~on:backend_name ()
let n = 4

let render doc =
  let b = Buffer.create 256 in
  PPrint.ToBuffer.pretty 0.9 100 b doc;
  Buffer.contents b

let debug_of = function
  | LL.Set { debug; _ } | LL.Set_dynamic { debug; _ } | LL.Set_from_vec { debug; _ } -> Some debug
  | _ -> None

let stores llc =
  let found = ref [] in
  Ll_test.walk llc ~on_stmt:(fun s -> if Option.is_some (debug_of s) then found := s :: !found);
  List.rev !found

(* A [Staged_compilation] counting the calls of its callback. *)
let counting_staged () =
  let calls = ref 0 in
  ( calls,
    LL.Staged_compilation
      (fun () ->
        Int.incr calls;
        PPrint.empty) )

let read_stream_files ~backend_prefix =
  let dir = Utils.log_files_dir () in
  Stdlib.Sys.readdir dir |> Array.to_list
  |> List.filter ~f:(fun file ->
      String.is_prefix file ~prefix:backend_prefix && String.is_suffix file ~suffix:".log")
  |> List.sort ~compare:String.compare
  |> List.map ~f:(fun file -> (file, Stdio.In_channel.read_lines (Stdlib.Filename.concat dir file)))
  |> Map.of_alist_exn (module String)

let new_stream_lines ~backend_prefix f =
  let before = read_stream_files ~backend_prefix in
  let result = f () in
  let after = read_stream_files ~backend_prefix in
  let lines =
    Map.fold after ~init:[] ~f:(fun ~key:file ~data:lines acc ->
        let prev = Option.value_map (Map.find before file) ~default:0 ~f:List.length in
        List.drop lines prev :: acc)
    |> List.rev |> List.concat
  in
  (result, lines)

(* A store's source line is [# <debug>]; a local's is [# local ...], which the stores' check leaves
   out. *)
let store_sources_of lines =
  List.filter_map lines ~f:(fun line ->
      Option.bind (String.chop_prefix line ~prefix:"#") ~f:(fun rest ->
          let rest = String.strip rest in
          if String.is_prefix rest ~prefix:"local " then None else Some rest))

let with_routine_logging enabled f =
  let saved = Utils.settings.debug_log_from_routines in
  Exn.protect
    ~finally:(fun () -> Utils.settings.debug_log_from_routines <- saved)
    ~f:(fun () ->
      Utils.settings.debug_log_from_routines <- enabled;
      f ())

let lhs_ident_of_source source =
  Option.map (String.lsplit2 source ~on:'[') ~f:(fun (lhs, _) -> String.strip lhs)

let identity_proj ~n_rhs () =
  let s = Idx.get_symbol () in
  let it = Idx.Iterator s in
  lazy
    Idx.
      {
        components = [| [ (n, s) ] |];
        lhs_dims = [| n |];
        rhs_dims = Array.create ~len:n_rhs [| n |];
        project_lhs = [| it |];
        project_rhs = Array.create ~len:n_rhs [| it |];
        extent_syms = [];
        debug_info = { spec = ""; derived_for = Sexp.Atom ""; trace = [] };
      }

let () =
  Stdio.eprintf "routine_log_source_lines: backend %s (not part of the golden)\n%!" backend_name;
  p "the run logs its routines to stream files and requests no .ll dumps"
    (Utils.debug_log_from_routines ()
    && Utils.get_global_flag ~default:false ~arg_name:"debug_log_to_stream_files"
    && not Utils.settings.output_debug_files_in_build_directory);
  let mk = Ll_test.node_factory ~first_id:2660000 ~dims:[| n |] () in
  let a = mk "rlsl_a" and x = mk "rlsl_x" in
  let i = Ll_test.sym () in
  let at = Ll_test.iter i in
  let value = Ll_test.add (Ll_test.get a [| at |]) (Ll_test.c 1.) in
  (* Both printers once wrote the code they printed: [to_doc] overwrote a store's [debug] text
     always, [to_doc_cstyle] where it was non-empty, and both registered the code names they minted
     and called [Staged_compilation] callbacks. Two nodes sharing a label mint disambiguated names;
     registering one sets the node's [code_name], which [Tn.debug_name] then shows. *)
  let twin_in = mk "rlsl_twin" and twin_out = mk "rlsl_twin" in
  let seeded = Ll_test.set ~debug:"seeded" twin_out [| at |] (Ll_test.get twin_in [| at |]) in
  let printed_calls, printed_staged = counting_staged () in
  let printed = Ll_test.seq printed_staged (Ll_test.loop_n i n seeded) in
  ignore (render (LL.to_doc () printed) : string);
  ignore (render (LL.to_doc_cstyle () printed) : string);
  p "printing a program leaves its stores' debug text as it was"
    (Option.equal String.equal (debug_of seeded) (Some "seeded"));
  p_none "printing a program registers a code name for neither twin" [ twin_in; twin_out ]
    ~f:(fun tn -> Option.is_some tn.Tn.code_name);
  p "printing a program calls no staged callback" (!printed_calls = 0);
  (* [store_source_printer] mints identifiers once over the whole program so two stores name a
     shared node alike, and stays pure like [to_doc]. *)
  let p_twin_a = mk "rlsl_ptwin" and p_twin_b = mk "rlsl_ptwin" in
  let p_store_a = Ll_test.set ~debug:"kept" p_twin_a [| at |] (Ll_test.c 1.) in
  let p_store_b =
    Ll_test.set p_twin_b [| at |] (Ll_test.add (Ll_test.get p_twin_a [| at |]) (Ll_test.c 1.))
  in
  let p_staged_calls, p_staged = counting_staged () in
  let p_prog = Ll_test.seq p_staged (Ll_test.loop_n i n (Ll_test.seq p_store_a p_store_b)) in
  let print_store =
    Utils.with_stated_config
      [ ("ll_ident_style", "heuristic") ]
      (fun () -> LL.store_source_printer [| p_prog |])
  in
  let printed_a = print_store p_store_a in
  let printed_b = print_store p_store_b in
  ignore (print_store p_staged : string);
  p "store_source_printer leaves stores' debug text untouched"
    (Option.equal String.equal (debug_of p_store_a) (Some "kept")
    && Option.equal String.equal (debug_of p_store_b) (Some ""));
  p_none "store_source_printer registers a code name for neither twin" [ p_twin_a; p_twin_b ]
    ~f:(fun tn -> Option.is_some tn.Tn.code_name);
  p "store_source_printer calls no staged callback" (!p_staged_calls = 0);
  p "store_source_printer mints once over the whole program so two stores name a twin node alike"
    (match lhs_ident_of_source printed_a with
    | Some id_a ->
        (not (String.equal id_a "rlsl_ptwin"))
        && String.is_substring printed_b ~substring:(id_a ^ "[")
    | None -> false);
  (* Forcing a node's storage precision settles it, after which [Tn.update_prec] refuses a change. A
     printer leaves a fresh node's precision open: [to_doc] reads it only under
     [output_prec_in_ll_files], [to_doc_cstyle] for every store's C syntax. *)
  let open_after_printing ~id ~label print =
    let tn =
      Tn.Create.node (Tn.Default Ir.Ops.single) ~id ~label:(Tn.Label.of_string label)
        ~unpadded_dims:(lazy [| n |])
        ~padding:(lazy None)
        ()
    in
    print (Ll_test.loop_n i n (Ll_test.set_at tn at value));
    Result.is_ok (Result.try_with (fun () -> Tn.update_prec tn Ir.Ops.half))
  in
  p "printing a program in %cd syntax leaves its nodes' precision open"
    (open_after_printing ~id:2660101 ~label:"rlsl_open_cd" (fun llc ->
         Utils.with_stated_config
           [ ("output_prec_in_ll_files", "true") ]
           (fun () -> ignore (render (LL.to_doc () llc) : string))));
  p "printing a program in C syntax leaves its nodes' precision open"
    (open_after_printing ~id:2660102 ~label:"rlsl_open_c" (fun llc ->
         ignore (render (LL.to_doc_cstyle () llc) : string)));
  p "store_source_printer leaves its nodes' precision open"
    (open_after_printing ~id:2660103 ~label:"rlsl_open_fallback" (fun llc ->
         Utils.with_stated_config
           [ ("output_prec_in_ll_files", "true") ]
           (fun () ->
             let pr = LL.store_source_printer [| llc |] in
             List.iter (stores llc) ~f:(fun st -> ignore (pr st : string)))));
  (* The emitted text of a [Staged_compilation] is its callback's output, called by the renderer;
     annotating the stores must not call it an extra time. *)
  let optimized_calls, optimized_staged = counting_staged () in
  ignore
    (Ll_test.optimize
       ~requests:[ (a, Materialize); (x, Materialize) ]
       ~name:"rlsl_staged"
       (Ll_test.seq optimized_staged (Ll_test.loop_n i n (Ll_test.set_at x at value)))
      : LL.optimized);
  p "optimizing under routine logging leaves a staged callback uncalled" (!optimized_calls = 0);
  let name = "rlsl_shift" in
  let o =
    Ll_test.optimize
      ~requests:[ (a, Materialize); (x, Materialize); (x, Observe) ]
      ~name
      (Ll_test.loop_n i n (Ll_test.set_at x at value))
  in
  p_all "optimizing under routine logging leaves stores' debug text empty" (stores o.LL.llc)
    ~f:(fun s -> Option.equal String.equal (debug_of s) (Some ""));
  let av = [| 3.; -1.; 4.; 1. |] in
  let ctx, values =
    let ctx, _routine = Ll_test.run_routine ~name o ~seed:[ (a, av); (x, Ll_test.blank n) ] in
    (ctx, Context.get_values ctx x)
  in
  let backend_prefix = Context.backend_name ctx ^ "-" in
  p_all2 "the logged routine computes its values" values
    (Array.map av ~f:(fun v -> v +. 1.))
    ~f:Float.equal;
  (* The stream files are named after the stream that ran the routine: [<backend>-<ordinal>-<id>].
     The rule cleans the log directory on startup, so they hold this run's lines alone. *)
  let stream_lines = read_stream_files ~backend_prefix |> Map.data |> List.concat in
  let sources = store_sources_of stream_lines in
  (* The optimized routine keeps its one store, which runs once per iteration; its source line is
     the whole statement the dump prints for it. *)
  let statements =
    List.map (stores o.LL.llc) ~f:(fun store -> String.strip (render (LL.to_doc () store)))
  in
  p "the log prints one source line per iteration of the routine's one store"
    (List.length statements = 1 && List.length sources = n);
  p_all "every store's source line is the statement the optimized code's dump prints" sources
    ~f:(fun source -> List.mem statements source ~equal:String.equal);
  let run_expand_zero ?ident_style ~in_label ~out_label ~name () =
    let ez_in = mk in_label and ez_out = mk out_label in
    let ez_i = Ll_test.sym () in
    let ez_at = Ll_test.iter ez_i in
    let ez_o =
      Ll_test.optimize
        ~requests:[ (ez_in, Materialize); (ez_out, Materialize); (ez_out, Observe) ]
        ~name
        (Ll_test.seq (LL.Zero_out ez_out)
           (Ll_test.loop_n ez_i n
              (Ll_test.set_at ez_out ez_at
                 (Ll_test.add (Ll_test.get ez_out [| ez_at |]) (Ll_test.get ez_in [| ez_at |])))))
    in
    let expand_op, _ = Ir.Schedule.expand_zero ~tn:ez_out in
    let scheduled_ref = ref None in
    let ez_transform opt =
      let scheduled = Ir.Schedule.apply [ expand_op ] opt in
      scheduled_ref := Some scheduled;
      [ scheduled ]
    in
    let values, lines =
      new_stream_lines ~backend_prefix (fun () ->
          let root = Context.auto () in
          let compile () =
            Context.compile_lowered ~lowered_transform:ez_transform root
              (Context.lowering_as_written ~name ez_o)
          in
          let code =
            match ident_style with
            | None -> compile ()
            | Some style -> Utils.with_stated_config [ ("ll_ident_style", style) ] compile
          in
          let ez_ctx =
            Ll_test.run_linked (Context.link code)
              ~seed:[ (ez_in, av); (ez_out, Array.create ~len:n 99.) ]
          in
          Context.get_values ez_ctx ez_out)
    in
    (values, store_sources_of lines, Option.value_exn !scheduled_ref)
  in
  (* gh-ocannl-2855 path 1: a schedule holding [Expand_zero] synthesizes a [Set] with [debug = ""]
     after [optimize]. Its render-time printer must name it without mutating the scheduled IR. *)
  let ez_values, ez_sources, ez_scheduled =
    run_expand_zero ~in_label:"rlsl_ez_in" ~out_label:"rlsl_ez_out" ~name:"rlsl_expand_zero" ()
  in
  let ez_empty_stores =
    List.filter (stores ez_scheduled.LL.llc) ~f:(fun s ->
        Option.equal String.equal (debug_of s) (Some ""))
  in
  let ez_expected_zeros =
    let pr = LL.store_source_printer [| ez_scheduled.LL.llc |] in
    List.map ez_empty_stores ~f:(fun s -> String.strip (pr s))
  in
  p_all2 "the Expand_zero routine computes its values" ez_values av ~f:Float.equal;
  p "Expand_zero leaves an empty-debug store untouched in the scheduled IR"
    (not (List.is_empty ez_empty_stores));
  p_all ~min:(2 * n) "no source line is bare for the Expand_zero schedule" ez_sources ~f:(fun s ->
      not (String.is_empty s));
  p_exists "the Expand_zero zeroing store is named in the stream log" ez_sources ~f:(fun s ->
      List.mem ez_expected_zeros s ~equal:String.equal && String.is_substring s ~substring:":= 0.0;");
  (* gh-ocannl-2855 path 2: [Context.lower] with dumps and logging off, followed by
     [Context.compile_lowered] with routine logging switched on. *)
  let low_in = mk "rlsl_low_in" and low_out = mk "rlsl_low_out" in
  let low_comp =
    Asgns.to_comp
      (Asgns.Leaf
         (Asgns.Accum_op
            {
              initialize_neutral = false;
              accum = Ops.Arg2;
              lhs = low_out;
              rhs = Asgns.Unop { op = Ops.Neg; rhs = Asgns.Node low_in };
              projections = identity_proj ~n_rhs:1 ();
              projections_debug = "neg";
            }))
  in
  let low_root =
    let ctx = Context.auto () in
    let ctx = Context.set_values ctx low_in av in
    Context.set_values ctx low_out (Ll_test.blank n)
  in
  let lowering =
    with_routine_logging false (fun () ->
        Context.lower
          ~requests:[ (low_in, Materialize); (low_out, Materialize); (low_out, Observe) ]
          ~name:"rlsl_lowered_unlogged" low_root low_comp Idx.Empty)
  in
  let lowered_stores = stores (Context.lowered lowering).LL.llc in
  p_all "unlogged Context.lower leaves every store's debug text empty" lowered_stores ~f:(fun s ->
      Option.equal String.equal (debug_of s) (Some ""));
  let low_values, low_lines =
    new_stream_lines ~backend_prefix (fun () ->
        let low_code = Context.compile_lowered low_root lowering in
        let low_ctx, low_routine = Context.link low_code in
        let low_ctx = Context.run low_ctx low_routine in
        Context.get_values low_ctx low_out)
  in
  let low_sources = store_sources_of low_lines in
  p_all2 "the unlogged-lowered routine computes its values" low_values (Array.map av ~f:Float.neg)
    ~f:Float.equal;
  p_all "compile_lowered's fallback leaves the lowering's store debug fields empty" lowered_stores
    ~f:(fun s -> Option.equal String.equal (debug_of s) (Some ""));
  p_all ~min:n
    "no source line is bare for Context.lower without dumps then compile_lowered with logging"
    low_sources ~f:(fun s -> not (String.is_empty s));
  (* Existing [debug] preserved, [Set_dynamic] and [Set_from_vec] fallbacks, and consistent twin
     naming across fallback stores in one logged routine. *)
  let keep = mk "rlsl_keep"
  and rtwin1 = mk "rlsl_rtwin"
  and rtwin2 = mk "rlsl_rtwin"
  and dyn_out = mk "rlsl_dyn"
  and vec_out = mk "rlsl_vec" in
  let z = Idx.Fixed_idx 0 in
  let mix_raw =
    LL.unflat_lines
      [
        Ll_test.set keep [| z |] (Ll_test.c 5.);
        Ll_test.set rtwin1 [| z |] (Ll_test.c 2.);
        Ll_test.set rtwin2 [| z |] (Ll_test.add (Ll_test.get rtwin1 [| z |]) (Ll_test.c 1.));
        Ll_test.set dyn_out [| z |] (Ll_test.c 4.);
        Ll_test.set_from_vec ~length:n ~vec_unop:Ops.Uint4x32_to_prec_uniform vec_out [| z |]
          (LL.Constant_bits 0L, Ops.uint4x32);
      ]
  in
  let mix_llc =
    LL.unflat_lines
      [
        Ll_test.set ~debug:"rlsl_custom_source" keep [| z |] (Ll_test.c 5.);
        Ll_test.set rtwin1 [| z |] (Ll_test.c 2.);
        Ll_test.set rtwin2 [| z |] (Ll_test.add (Ll_test.get rtwin1 [| z |]) (Ll_test.c 1.));
        Ll_test.scatter ~tn:dyn_out ~idcs:[| z |] ~dyn_axis:0
          ~dyn_value:(LL.Embed_index z, Ops.index_prec ())
          (Ll_test.c 4.);
        Ll_test.set_from_vec ~length:n ~vec_unop:Ops.Uint4x32_to_prec_uniform vec_out [| z |]
          (LL.Constant_bits 0L, Ops.uint4x32);
      ]
  in
  let mix_o =
    with_routine_logging false (fun () ->
        Ll_test.optimize_scoped
          ~requests:
            (Ll_test.stored keep @ Ll_test.stored rtwin1 @ Ll_test.stored rtwin2
           @ Ll_test.stored dyn_out @ Ll_test.stored vec_out)
          ~name:"rlsl_mixed_stores" ~raw:mix_raw mix_llc)
  in
  let mix_values, mix_lines =
    new_stream_lines ~backend_prefix (fun () ->
        let root = Context.auto () in
        let code =
          Utils.with_stated_config
            [ ("ll_ident_style", "heuristic") ]
            (fun () ->
              Context.compile_lowered
                ~lowered_transform:(fun opt -> [ opt ])
                root
                (Context.lowering_as_written ~name:"rlsl_mixed_stores" mix_o))
        in
        let mix_ctx =
          Ll_test.run_linked (Context.link code)
            ~seed:
              [
                (keep, Ll_test.blank n);
                (rtwin1, Ll_test.blank n);
                (rtwin2, Ll_test.blank n);
                (dyn_out, Ll_test.blank n);
                (vec_out, Ll_test.blank n);
              ]
        in
        (* Reading host values synchronizes asynchronous GPU streams (draining Metal's log handler
           before the stream file is read). *)
        [|
          (Context.get_values mix_ctx keep).(0);
          (Context.get_values mix_ctx rtwin1).(0);
          (Context.get_values mix_ctx rtwin2).(0);
          (Context.get_values mix_ctx dyn_out).(0);
        |])
  in
  let mix_sources = store_sources_of mix_lines in
  p_all2 "the mixed-store routine computes its values" mix_values [| 5.; 2.; 3.; 4. |]
    ~f:Float.equal;
  p "a store with existing debug text keeps it verbatim in the stream log"
    (List.mem mix_sources "rlsl_custom_source" ~equal:String.equal);
  p_all ~min:5 "no source line is bare across Set, Set_dynamic, and Set_from_vec" mix_sources
    ~f:(fun s -> not (String.is_empty s));
  p_exists "Set_dynamic fallback prints its @dyn syntax" mix_sources ~f:(fun s ->
      String.is_substring s ~substring:"rlsl_dyn" && String.is_substring s ~substring:"@dyn[0]=");
  p_exists "Set_from_vec fallback prints its vector op syntax" mix_sources ~f:(fun s ->
      String.is_substring s ~substring:"rlsl_vec" && String.is_substring s ~substring:"<4> :=");
  let rtwin1_src =
    List.find mix_sources ~f:(fun s ->
        String.is_substring s ~substring:"rlsl_rtwin" && String.is_substring s ~substring:":= 2.0;")
  in
  let rtwin2_src =
    List.find mix_sources ~f:(fun s ->
        String.is_substring s ~substring:"rlsl_rtwin" && String.is_substring s ~substring:"+ 1.0")
  in
  p "two fallback stores in one logged routine name a twin node alike"
    (match (Option.bind rtwin1_src ~f:lhs_ident_of_source, rtwin2_src) with
    | Some id1, Some s2 ->
        (not (String.equal id1 "rlsl_rtwin")) && String.is_substring s2 ~substring:(id1 ^ "[")
    | _ -> false);
  (* Multi-segment batch consistency: identifiers for store sources are minted once over the whole
     batch [B.procs], not per kernel segment, whether [optimize] ran with routine logging off or
     on. *)
  let seg_src = mk "rlsl_seg_src" in
  let run_shared_twin_segments ~dup_label ~seg0_name ~seg1_name ~routine_name ~k_a ~k_b0 ~k_b1
      ~log_during_optimize =
    let dup_a = mk dup_label and dup_b = mk dup_label in
    let s0 = Ll_test.sym () and s1 = Ll_test.sym () in
    let opt f = if log_during_optimize then f () else with_routine_logging false f in
    let seg_both =
      opt (fun () ->
          Ll_test.optimize
            ~requests:
              [
                (seg_src, Materialize); (dup_a, Materialize); (dup_a, Observe); (dup_b, Materialize);
              ]
            ~name:seg0_name
            (Ll_test.loop_n s0 n
               (Ll_test.seq
                  (Ll_test.set dup_a
                     [| Ll_test.iter s0 |]
                     (Ll_test.add (Ll_test.get seg_src [| Ll_test.iter s0 |]) (Ll_test.c k_a)))
                  (Ll_test.set dup_b
                     [| Ll_test.iter s0 |]
                     (Ll_test.add (Ll_test.get seg_src [| Ll_test.iter s0 |]) (Ll_test.c k_b0))))))
    in
    let seg_only_b ctx =
      opt (fun () ->
          Ll_test.optimize_in
            ~requests:[ (seg_src, Materialize); (dup_b, Materialize); (dup_b, Observe) ]
            ctx ~name:seg1_name
            (Ll_test.loop_n s1 n
               (Ll_test.set dup_b
                  [| Ll_test.iter s1 |]
                  (Ll_test.add (Ll_test.get seg_src [| Ll_test.iter s1 |]) (Ll_test.c k_b1)))))
    in
    let (a_vals, b_vals), lines =
      new_stream_lines ~backend_prefix (fun () ->
          let root = Context.auto () in
          let code =
            Utils.with_stated_config
              [ ("ll_ident_style", "heuristic") ]
              (fun () ->
                Context.compile_lowered
                  ~kernels_transform:(fun _ -> Ll_test.stitch_segments seg_both [ seg_only_b ])
                  root
                  (Context.lowering_as_written ~name:routine_name seg_both))
          in
          let seg_ctx =
            Ll_test.run_linked (Context.link code)
              ~seed:[ (seg_src, av); (dup_a, Ll_test.blank n); (dup_b, Ll_test.blank n) ]
          in
          (Context.get_values seg_ctx dup_a, Context.get_values seg_ctx dup_b))
    in
    (a_vals, b_vals, store_sources_of lines)
  in
  let seg_a_vals, seg_b_vals, seg_sources =
    run_shared_twin_segments ~dup_label:"rlsl_seg_dup" ~seg0_name:"rlsl_seg_both"
      ~seg1_name:"rlsl_seg_only_b" ~routine_name:"rlsl_seg_shared" ~k_a:5. ~k_b0:6. ~k_b1:7.
      ~log_during_optimize:false
  in
  p_all2 "the two-segment shared-twin routine computes segment 0's twin" seg_a_vals
    (Array.map av ~f:(fun v -> v +. 5.))
    ~f:Float.equal;
  p_all2 "the two-segment shared-twin routine computes segment 1's twin" seg_b_vals
    (Array.map av ~f:(fun v -> v +. 7.))
    ~f:Float.equal;
  p_all ~min:(3 * n) "no source line is bare across the two-segment shared-twin routine" seg_sources
    ~f:(fun s -> not (String.is_empty s));
  let seg0_b_src = List.find seg_sources ~f:(fun s -> String.is_substring s ~substring:"+ 6.0") in
  let seg1_b_src = List.find seg_sources ~f:(fun s -> String.is_substring s ~substring:"+ 7.0") in
  p "a node appearing in two segments keeps one disambiguated source name across both"
    (match
       (Option.bind seg0_b_src ~f:lhs_ident_of_source, Option.bind seg1_b_src ~f:lhs_ident_of_source)
     with
    | Some id0, Some id1 -> (not (String.equal id0 "rlsl_seg_dup")) && String.equal id0 id1
    | _ -> false);
  let split_a = mk "rlsl_split_dup" and split_b = mk "rlsl_split_dup" in
  let sp0 = Ll_test.sym () and sp1 = Ll_test.sym () in
  let seg_split_a =
    with_routine_logging false (fun () ->
        Ll_test.optimize
          ~requests:[ (seg_src, Materialize); (split_a, Materialize); (split_a, Observe) ]
          ~name:"rlsl_split_a"
          (Ll_test.loop_n sp0 n
             (Ll_test.set split_a
                [| Ll_test.iter sp0 |]
                (Ll_test.add (Ll_test.get seg_src [| Ll_test.iter sp0 |]) (Ll_test.c 11.)))))
  in
  let seg_split_b ctx =
    with_routine_logging false (fun () ->
        Ll_test.optimize_in
          ~requests:[ (seg_src, Materialize); (split_b, Materialize); (split_b, Observe) ]
          ctx ~name:"rlsl_split_b"
          (Ll_test.loop_n sp1 n
             (Ll_test.set split_b
                [| Ll_test.iter sp1 |]
                (Ll_test.add (Ll_test.get seg_src [| Ll_test.iter sp1 |]) (Ll_test.c 13.)))))
  in
  let (split_a_vals, split_b_vals), split_lines =
    new_stream_lines ~backend_prefix (fun () ->
        let root = Context.auto () in
        let code =
          Utils.with_stated_config
            [ ("ll_ident_style", "heuristic") ]
            (fun () ->
              Context.compile_lowered
                ~kernels_transform:(fun _ -> Ll_test.stitch_segments seg_split_a [ seg_split_b ])
                root
                (Context.lowering_as_written ~name:"rlsl_seg_split" seg_split_a))
        in
        let split_ctx =
          Ll_test.run_linked (Context.link code)
            ~seed:[ (seg_src, av); (split_a, Ll_test.blank n); (split_b, Ll_test.blank n) ]
        in
        (Context.get_values split_ctx split_a, Context.get_values split_ctx split_b))
  in
  let split_sources = store_sources_of split_lines in
  p_all2 "the two-segment split-twins routine computes segment 0's node" split_a_vals
    (Array.map av ~f:(fun v -> v +. 11.))
    ~f:Float.equal;
  p_all2 "the two-segment split-twins routine computes segment 1's node" split_b_vals
    (Array.map av ~f:(fun v -> v +. 13.))
    ~f:Float.equal;
  p_all ~min:(2 * n) "no source line is bare across the two-segment split-twins routine"
    split_sources ~f:(fun s -> not (String.is_empty s));
  let split_a_src =
    List.find split_sources ~f:(fun s -> String.is_substring s ~substring:"+ 11.0")
  in
  let split_b_src =
    List.find split_sources ~f:(fun s -> String.is_substring s ~substring:"+ 13.0")
  in
  p "same-labelled twins in separate segments take distinct disambiguated source names"
    (match
       ( Option.bind split_a_src ~f:lhs_ident_of_source,
         Option.bind split_b_src ~f:lhs_ident_of_source )
     with
    | Some id_a, Some id_b ->
        (not (String.equal id_a "rlsl_split_dup"))
        && (not (String.equal id_b "rlsl_split_dup"))
        && not (String.equal id_a id_b)
    | _ -> false);
  (* gh-ocannl-2855: on cc, [Serial_workgroup.serialize_workgroup_barriers] promotes a
     [Declare_local] crossing a [Workgroup_barrier] to a [Local] node labelled [wg_loc_0__]. A batch
     node carrying that same label must keep one disambiguated source name across both the
     serialized segment and an ordinary sibling segment, distinct from the promoted temporary. *)
  let wg_collision =
    lazy
      (let wg_x_vals = Array.init n ~f:(fun i -> Float.of_int ((i * 3) + 1)) in
       let wg_x = mk "rlsl_wg_x" and wg_out = mk "wg_loc_0__" in
       let wg_tile = mk "rlsl_wg_tile" in
       let wg_loc_tn = mk ~dims:[| 1 |] "rlsl_wg_loc" in
       let wg_loc_id = LL.get_scope wg_loc_tn in
       let w = Ll_test.sym () and wg_i = Ll_test.sym () in
       let shifted =
         LL.Binop
           ( Ops.Mod,
             ( LL.Binop
                 (Ops.Add, (Ll_test.embed w, Ops.index_prec ()), (Ll_test.ic 3, Ops.index_prec ())),
               Ops.index_prec () ),
             (Ll_test.ic n, Ops.index_prec ()) )
       in
       let seg0_raw =
         Ll_test.loop_n w n
           (Ll_test.seq
              (Ll_test.set_at wg_tile (Ll_test.iter w) (Ll_test.get wg_x [| Ll_test.iter w |]))
              (Ll_test.set_at wg_out (Ll_test.iter w) (Ll_test.get wg_tile [| Ll_test.iter w |])))
       in
       let seg0_llc =
         Ll_test.loop_n ~axis:LL.Workgroup w n
           (LL.unflat_lines
              [
                Ll_test.declare_local wg_loc_id;
                LL.Set_local (wg_loc_id, Ll_test.add (Ll_test.c 100.) (Ll_test.embed w));
                Ll_test.set_at wg_tile (Ll_test.iter w) (Ll_test.get wg_x [| Ll_test.iter w |]);
                LL.Workgroup_barrier;
                Ll_test.set_at wg_out (Ll_test.iter w)
                  (Ll_test.add (LL.Get_local wg_loc_id)
                     (Ll_test.gather ~tn:wg_tile ~idcs:[| Idx.Fixed_idx 0 |] ~dyn_axis:0
                        ~dyn_value:(shifted, Ops.index_prec ())));
              ])
       in
       let seg0 =
         let opt =
           with_routine_logging false (fun () ->
               Ll_test.optimize_scoped ~locals:[ wg_tile ]
                 ~requests:
                   [
                     (wg_x, Materialize);
                     (wg_out, Materialize);
                     (wg_out, Observe);
                     (wg_loc_tn, Require_virtual);
                   ]
                 ~name:"rlsl_wg_bar" ~raw:seg0_raw seg0_llc)
         in
         { opt with LL.workgroup_shared = Set.singleton (module Tn) wg_tile }
       in
       let seg1 ctx =
         with_routine_logging false (fun () ->
             Ll_test.optimize_in ~requests:(Ll_test.stored wg_out) ctx ~name:"rlsl_wg_sibling"
               (Ll_test.loop_n wg_i n
                  (Ll_test.set_at wg_out (Ll_test.iter wg_i)
                     (Ll_test.add (Ll_test.get wg_out [| Ll_test.iter wg_i |]) (Ll_test.c 17.)))))
       in
       let got, lines =
         new_stream_lines ~backend_prefix (fun () ->
             let root = Context.auto () in
             let code =
               Utils.with_stated_config
                 [ ("ll_ident_style", "heuristic") ]
                 (fun () ->
                   Context.compile_lowered
                     ~kernels_transform:(fun _ -> Ll_test.stitch_segments seg0 [ seg1 ])
                     root
                     (Context.lowering_as_written ~name:"rlsl_wg_collision" seg0))
             in
             let wg_ctx =
               Ll_test.run_linked (Context.link code)
                 ~seed:[ (wg_x, wg_x_vals); (wg_out, Ll_test.blank n) ]
             in
             Context.get_values wg_ctx wg_out)
       in
       let want =
         Array.init n ~f:(fun i -> 100. +. Float.of_int i +. wg_x_vals.((i + 3) % n) +. 17.)
       in
       (got, want, store_sources_of lines))
  in
  in_leg ~leg:cc_leg "the barrier-serialized collision routine computes its values" (fun label ->
      let got, want, _ = Lazy.force wg_collision in
      p_all2 label got want ~f:Float.equal);
  in_leg ~leg:cc_leg "no source line is bare across the barrier-serialized and sibling segments"
    (fun label ->
      let _, _, sources = Lazy.force wg_collision in
      p_all ~min:(4 * n) label sources ~f:(fun s -> not (String.is_empty s)));
  in_leg ~leg:cc_leg
    "a batch node colliding with a barrier-serialized temporary keeps one disambiguated source \
     name across both segments" (fun label ->
      let _, _, sources = Lazy.force wg_collision in
      let seg0_out = List.find sources ~f:(fun s -> String.is_substring s ~substring:"@dyn[0]=") in
      let seg1_out = List.find sources ~f:(fun s -> String.is_substring s ~substring:"+ 17.0") in
      let prom = List.find sources ~f:(fun s -> String.is_substring s ~substring:"100.0 +") in
      p label
        (match
           ( seg0_out,
             Option.bind seg0_out ~f:lhs_ident_of_source,
             Option.bind seg1_out ~f:lhs_ident_of_source,
             Option.bind prom ~f:lhs_ident_of_source )
         with
        | Some s0_line, Some id0, Some id1, Some id_prom ->
            (not (String.equal id0 "wg_loc_0__"))
            && String.equal id0 id1
            && (not (String.equal id_prom id0))
            && String.is_substring s0_line ~substring:(id_prom ^ "[")
        | _ -> false));
  (* B16: consistency when [optimize] itself runs WITH routine logging enabled (not wrapped in
     [with_routine_logging false]): pre-schedule stores and post-schedule stores (e.g.
     [Expand_zero]) on a ["__"]-suffixed node, and twin nodes across multi-segment batches, all
     receive names from [C_syntax]'s single batch-wide [store_source_printer]. *)
  let suf_values, suf_sources, _suf_scheduled =
    run_expand_zero ~ident_style:"heuristic" ~in_label:"rlsl_suf_in" ~out_label:"rlsl_suf_out__"
      ~name:"rlsl_suf_ez" ()
  in
  let suf_zero_src =
    List.find suf_sources ~f:(fun s -> String.is_substring s ~substring:":= 0.0;")
  in
  let suf_accum_src =
    List.find suf_sources ~f:(fun s -> String.is_substring s ~substring:"rlsl_suf_in")
  in
  p_all2 "logged-optimize Expand_zero on __-suffixed node computes its values" suf_values av
    ~f:Float.equal;
  p "logged-optimize pre-schedule and Expand_zero stores name a __-suffixed node alike"
    (match
       ( Option.bind suf_zero_src ~f:lhs_ident_of_source,
         Option.bind suf_accum_src ~f:lhs_ident_of_source )
     with
    | Some id_zero, Some id_accum ->
        (not (String.equal id_zero "rlsl_suf_out__")) && String.equal id_zero id_accum
    | _ -> false);
  let lseg_a_vals, lseg_b_vals, lseg_sources =
    run_shared_twin_segments ~dup_label:"rlsl_logged_dup" ~seg0_name:"rlsl_lseg_both"
      ~seg1_name:"rlsl_lseg_only_b" ~routine_name:"rlsl_lseg_shared" ~k_a:21. ~k_b0:22. ~k_b1:23.
      ~log_during_optimize:true
  in
  let lseg0_b_src =
    List.find lseg_sources ~f:(fun s -> String.is_substring s ~substring:"+ 22.0")
  in
  let lseg1_b_src =
    List.find lseg_sources ~f:(fun s -> String.is_substring s ~substring:"+ 23.0")
  in
  p_all2 "logged-optimize two-segment batch computes segment 0's twin" lseg_a_vals
    (Array.map av ~f:(fun v -> v +. 21.))
    ~f:Float.equal;
  p_all2 "logged-optimize two-segment batch computes segment 1's twin" lseg_b_vals
    (Array.map av ~f:(fun v -> v +. 23.))
    ~f:Float.equal;
  p
    "logged-optimize multi-segment batch keeps one disambiguated name for a shared twin across \
     segments"
    (match
       ( Option.bind lseg0_b_src ~f:lhs_ident_of_source,
         Option.bind lseg1_b_src ~f:lhs_ident_of_source )
     with
    | Some id0, Some id1 -> (not (String.equal id0 "rlsl_logged_dup")) && String.equal id0 id1
    | _ -> false);
  (* Analysis-cache separation for store [debug] annotations: consecutive [optimize] calls over
     identical materialized stores on the same nodes must not reuse an earlier call's [debug] text
     when the annotation changes (annotated -> blank, blank -> annotated, annotated ->
     different). *)
  let run_cached_debug_pair ~tag ~debug1 ~debug2 =
    let ca_in = mk ("rlsl_ca_in_" ^ tag) and ca_out = mk ("rlsl_ca_out_" ^ tag) in
    let mk_prog debug =
      let k = Ll_test.sym () in
      let at = Ll_test.iter k in
      Ll_test.loop_n k n
        (Ll_test.set ~debug ca_out [| at |]
           (Ll_test.add (Ll_test.get ca_in [| at |]) (Ll_test.c 3.)))
    in
    ignore
      (Ll_test.optimize
         ~requests:[ (ca_in, Materialize); (ca_out, Materialize); (ca_out, Observe) ]
         ~name:("rlsl_ca1_" ^ tag) (mk_prog debug1)
        : LL.optimized);
    let opt2 =
      Ll_test.optimize
        ~requests:[ (ca_in, Materialize); (ca_out, Materialize); (ca_out, Observe) ]
        ~name:("rlsl_ca2_" ^ tag) (mk_prog debug2)
    in
    let vals, lines =
      new_stream_lines ~backend_prefix (fun () ->
          let root = Context.auto () in
          let code =
            Context.compile_lowered root
              (Context.lowering_as_written ~name:("rlsl_ca2_" ^ tag) opt2)
          in
          let ca_ctx =
            Ll_test.run_linked (Context.link code) ~seed:[ (ca_in, av); (ca_out, Ll_test.blank n) ]
          in
          Context.get_values ca_ctx ca_out)
    in
    (ca_out, vals, store_sources_of lines)
  in
  let ca_out_ab, ca_vals_ab, ca_src_ab =
    run_cached_debug_pair ~tag:"ab" ~debug1:"rlsl_ca_first" ~debug2:""
  in
  p_all2 "consecutive optimize (annotated -> blank) computes its values" ca_vals_ab
    (Array.map av ~f:(fun v -> v +. 3.))
    ~f:Float.equal;
  p_all ~min:n
    "consecutive optimize (annotated -> blank) renders via batch printer, not stale debug" ca_src_ab
    ~f:(fun s ->
      (not (String.equal s "rlsl_ca_first"))
      && String.is_substring s ~substring:"rlsl_ca_out_ab"
      && String.is_substring s ~substring:"+ 3.0");
  ignore (ca_out_ab : Tn.t);
  let _ca_out_ba, ca_vals_ba, ca_src_ba =
    run_cached_debug_pair ~tag:"ba" ~debug1:"" ~debug2:"rlsl_ca_second"
  in
  p_all2 "consecutive optimize (blank -> annotated) computes its values" ca_vals_ba
    (Array.map av ~f:(fun v -> v +. 3.))
    ~f:Float.equal;
  p_all ~min:n "consecutive optimize (blank -> annotated) preserves the explicit annotation"
    ca_src_ba ~f:(String.equal "rlsl_ca_second");
  let _ca_out_aa, ca_vals_aa, ca_src_aa =
    run_cached_debug_pair ~tag:"aa" ~debug1:"rlsl_ca_first" ~debug2:"rlsl_ca_second"
  in
  p_all2 "consecutive optimize (annotated -> different) computes its values" ca_vals_aa
    (Array.map av ~f:(fun v -> v +. 3.))
    ~f:Float.equal;
  p_all ~min:n "consecutive optimize (annotated -> different) logs the current annotation" ca_src_aa
    ~f:(String.equal "rlsl_ca_second");
  (* A4 (follow-up to B16): padding-reset stores from [Assignments.reset_padding_regions] leave
     [debug] blank so [C_syntax]'s batch-wide [store_source_printer] names padded twin nodes and
     ["__"]-suffixed padded nodes identically on their padding-reset stores and regular stores. *)
  let mk_padded ~id ~label ~neutral =
    let tn =
      Tn.Create.node (Tn.Specified Ops.single) ~id ~label:(Tn.Label.of_string label)
        ~unpadded_dims:(lazy [| n |])
        ~padding:(lazy (Some ([| Ops.{ left = 1; right = 1 } |], neutral)))
        ()
    in
    tn
  in
  let pad_in = mk "rlsl_pad_in" and pad_bias = mk "rlsl_pad_bias" in
  let bias_v = [| 10.; 20.; 30.; 40. |] in
  let pad_a = mk_padded ~id:2660201 ~label:"rlsl_pad_twin" ~neutral:7. in
  let pad_b = mk_padded ~id:2660202 ~label:"rlsl_pad_twin" ~neutral:9. in
  let pad_twins_comp =
    Asgns.to_comp
      (Asgns.Seq
         ( Asgns.Leaf
             (Asgns.Accum_op
                {
                  initialize_neutral = false;
                  accum = Ops.Arg2;
                  lhs = pad_a;
                  rhs = Asgns.Unop { op = Ops.Neg; rhs = Asgns.Node pad_in };
                  projections = identity_proj ~n_rhs:1 ();
                  projections_debug = "pad_a_neg";
                }),
           Asgns.Leaf
             (Asgns.Accum_op
                {
                  initialize_neutral = false;
                  accum = Ops.Arg2;
                  lhs = pad_b;
                  rhs =
                    Asgns.Binop
                      { op = Ops.Add; rhs1 = Asgns.Node pad_in; rhs2 = Asgns.Node pad_bias };
                  projections = identity_proj ~n_rhs:2 ();
                  projections_debug = "pad_b_add";
                }) ))
  in
  let pad_root =
    let ctx = Context.auto () in
    let ctx = Context.set_values ctx pad_in av in
    let ctx = Context.set_values ctx pad_bias bias_v in
    let ctx = Context.set_values ctx pad_a (Ll_test.blank n) in
    Context.set_values ctx pad_b (Ll_test.blank n)
  in
  let pad_lowering =
    Context.lower
      ~requests:
        [
          (pad_in, Materialize);
          (pad_bias, Materialize);
          (pad_a, Materialize);
          (pad_a, Observe);
          (pad_b, Materialize);
          (pad_b, Observe);
        ]
      ~name:"rlsl_pad_twins" pad_root pad_twins_comp Idx.Empty
  in
  let pad_lowered_stores = stores (Context.lowered pad_lowering).LL.llc in
  p_all ~min:4 "lowering padded twin assignments leaves every store's debug text empty"
    pad_lowered_stores ~f:(fun s -> Option.equal String.equal (debug_of s) (Some ""));
  let (pad_a_vals, pad_b_vals), pad_lines =
    new_stream_lines ~backend_prefix (fun () ->
        let pad_code =
          Utils.with_stated_config
            [ ("ll_ident_style", "heuristic") ]
            (fun () -> Context.compile_lowered pad_root pad_lowering)
        in
        let pad_ctx, pad_routine = Context.link pad_code in
        let pad_ctx = Context.run pad_ctx pad_routine in
        (Context.get_values pad_ctx pad_a, Context.get_values pad_ctx pad_b))
  in
  let pad_sources = store_sources_of pad_lines in
  p_all2 "the padded-twins routine computes twin a's values" pad_a_vals (Array.map av ~f:Float.neg)
    ~f:Float.equal;
  p_all2 "the padded-twins routine computes twin b's values" pad_b_vals
    (Array.map2_exn av bias_v ~f:( +. ))
    ~f:Float.equal;
  let pad_a_reg =
    List.filter pad_sources ~f:(fun s -> String.is_substring s ~substring:"neg(rlsl_pad_in")
  in
  let pad_b_reg =
    List.filter pad_sources ~f:(fun s -> String.is_substring s ~substring:"rlsl_pad_bias")
  in
  let pad_a_resets =
    List.filter pad_sources ~f:(fun s -> String.is_substring s ~substring:":= 7.")
  in
  let pad_b_resets =
    List.filter pad_sources ~f:(fun s -> String.is_substring s ~substring:":= 9.")
  in
  let same_lhs_ident expected s =
    match expected with
    | Some id -> Option.equal String.equal (lhs_ident_of_source s) (Some id)
    | None -> false
  in
  let pad_a_id = Option.bind (List.hd pad_a_reg) ~f:lhs_ident_of_source in
  let pad_b_id = Option.bind (List.hd pad_b_reg) ~f:lhs_ident_of_source in
  p "padded twins take distinct disambiguated source names on their regular stores"
    (match (pad_a_id, pad_b_id) with
    | Some id_a, Some id_b ->
        (not (String.equal id_a "rlsl_pad_twin"))
        && (not (String.equal id_b "rlsl_pad_twin"))
        && not (String.equal id_a id_b)
    | _ -> false);
  p_all ~min:2 "every padding-reset store for twin a names twin a identically to its regular stores"
    pad_a_resets ~f:(same_lhs_ident pad_a_id);
  p_all ~min:2 "every padding-reset store for twin b names twin b identically to its regular stores"
    pad_b_resets ~f:(same_lhs_ident pad_b_id);
  let pad_suf = mk_padded ~id:2660203 ~label:"rlsl_pad_suf__" ~neutral:13. in
  let pad_suf_comp =
    Asgns.to_comp
      (Asgns.Leaf
         (Asgns.Accum_op
            {
              initialize_neutral = false;
              accum = Ops.Arg2;
              lhs = pad_suf;
              rhs = Asgns.Unop { op = Ops.Neg; rhs = Asgns.Node pad_in };
              projections = identity_proj ~n_rhs:1 ();
              projections_debug = "pad_suf_neg";
            }))
  in
  let pad_suf_root =
    let ctx = Context.auto () in
    let ctx = Context.set_values ctx pad_in av in
    Context.set_values ctx pad_suf (Ll_test.blank n)
  in
  let pad_suf_lowering =
    Context.lower
      ~requests:
        [
          (pad_in, Materialize); (pad_bias, Materialize); (pad_suf, Materialize); (pad_suf, Observe);
        ]
      ~name:"rlsl_pad_suf" pad_suf_root pad_suf_comp Idx.Empty
  in
  let pad_suf_vals, pad_suf_lines =
    new_stream_lines ~backend_prefix (fun () ->
        let pad_suf_code =
          Utils.with_stated_config
            [ ("ll_ident_style", "heuristic") ]
            (fun () -> Context.compile_lowered pad_suf_root pad_suf_lowering)
        in
        let pad_suf_ctx, pad_suf_routine = Context.link pad_suf_code in
        let pad_suf_ctx = Context.run pad_suf_ctx pad_suf_routine in
        Context.get_values pad_suf_ctx pad_suf)
  in
  let pad_suf_sources = store_sources_of pad_suf_lines in
  p_all2 "the __-suffixed padded routine computes its values" pad_suf_vals
    (Array.map av ~f:Float.neg) ~f:Float.equal;
  let pad_suf_reg =
    List.filter pad_suf_sources ~f:(fun s -> String.is_substring s ~substring:"neg(rlsl_pad_in")
  in
  let pad_suf_resets =
    List.filter pad_suf_sources ~f:(fun s -> String.is_substring s ~substring:":= 13.")
  in
  let pad_suf_id = Option.bind (List.hd pad_suf_reg) ~f:lhs_ident_of_source in
  p "a __-suffixed padded node takes a disambiguated source name on its regular stores"
    (match pad_suf_id with Some id -> not (String.equal id "rlsl_pad_suf__") | None -> false);
  p_all ~min:2
    "every padding-reset store for a __-suffixed node names it identically to its regular stores"
    pad_suf_resets ~f:(same_lhs_ident pad_suf_id)
