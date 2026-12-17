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
module Asgns = Ir.Assignments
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

let () =
  Stdio.eprintf "routine_log_source_lines: backend %s (not part of the golden)\n%!" backend_name;
  p "the run logs its routines to stream files and requests no .ll dumps"
    (Utils.debug_log_from_routines ()
    && Utils.get_global_flag ~default:false ~arg_name:"debug_log_to_stream_files"
    && not Utils.settings.output_debug_files_in_build_directory);
  let mk = Ll_test.node_factory ~first_id:2660000 ~dims:[| n |] () in
  let a = mk "rlsl_a" and x = mk "rlsl_x" in
  List.iter [ a; x ] ~f:Ll_test.materialize;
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
      Tn.create (Tn.Default Ir.Ops.single) ~id ~label:(Tn.Label.of_string label)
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
    (Ll_test.optimize ~materialized:[ a; x ] ~name:"rlsl_staged"
       (Ll_test.seq optimized_staged (Ll_test.loop_n i n (Ll_test.set_at x at value)))
      : LL.optimized);
  p "optimizing under routine logging leaves a staged callback uncalled" (!optimized_calls = 0);
  let name = "rlsl_shift" in
  let o =
    Ll_test.optimize ~materialized:[ a; x ] ~name (Ll_test.loop_n i n (Ll_test.set_at x at value))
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
  (* gh-ocannl-2855 path 1: a schedule holding [Expand_zero] synthesizes a [Set] with [debug = ""]
     after [optimize]. Its render-time fallback must name it without mutating the scheduled IR. *)
  let ez_in = mk "rlsl_ez_in" and ez_out = mk "rlsl_ez_out" in
  List.iter [ ez_in; ez_out ] ~f:Ll_test.materialize;
  let ez_i = Ll_test.sym () in
  let ez_at = Ll_test.iter ez_i in
  let ez_o =
    Ll_test.optimize ~materialized:[ ez_in; ez_out ] ~name:"rlsl_expand_zero"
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
  let ez_values, ez_lines =
    new_stream_lines ~backend_prefix (fun () ->
        let ez_root = Context.auto () in
        let ez_code =
          Context.compile_lowered ~lowered_transform:ez_transform ez_root
            (Context.lowering_as_written ~name:"rlsl_expand_zero" ez_o)
        in
        let ez_ctx =
          Ll_test.run_linked (Context.link ez_code)
            ~seed:[ (ez_in, av); (ez_out, Array.create ~len:n 99.) ]
        in
        Context.get_values ez_ctx ez_out)
  in
  let ez_scheduled = Option.value_exn !scheduled_ref in
  let ez_sources = store_sources_of ez_lines in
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
  List.iter [ low_in; low_out ] ~f:Ll_test.materialize;
  let low_comp =
    let s = Idx.get_symbol () in
    let it = Idx.Iterator s in
    let proj : Idx.projections =
      {
        components = [| [ (n, s) ] |];
        lhs_dims = [| n |];
        rhs_dims = [| [| n |] |];
        project_lhs = [| it |];
        project_rhs = [| [| it |] |];
        extent_syms = [];
        debug_info = { spec = ""; derived_for = Sexp.Atom ""; trace = [] };
      }
    in
    Asgns.to_comp
      (Asgns.Leaf
         (Asgns.Accum_op
            {
              initialize_neutral = false;
              accum = Ops.Arg2;
              lhs = low_out;
              rhs = Asgns.Unop { op = Ops.Neg; rhs = Asgns.Node low_in };
              projections = lazy proj;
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
        Context.lower ~name:"rlsl_lowered_unlogged" low_root low_comp Idx.Empty)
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
  List.iter [ keep; rtwin1; rtwin2; dyn_out; vec_out ] ~f:Ll_test.materialize;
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
          ~materialized:[ keep; rtwin1; rtwin2; dyn_out; vec_out ]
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
  (* Multi-segment batch consistency: identifiers for fallback store sources are minted once over
     the whole batch [B.procs], not per kernel segment. *)
  let seg_src = mk "rlsl_seg_src"
  and seg_dup_a = mk "rlsl_seg_dup"
  and seg_dup_b = mk "rlsl_seg_dup" in
  List.iter [ seg_src; seg_dup_a; seg_dup_b ] ~f:Ll_test.materialize;
  let s0 = Ll_test.sym () and s1 = Ll_test.sym () in
  let seg_both =
    with_routine_logging false (fun () ->
        Ll_test.optimize ~materialized:[ seg_src; seg_dup_a; seg_dup_b ] ~name:"rlsl_seg_both"
          (Ll_test.loop_n s0 n
             (Ll_test.seq
                (Ll_test.set seg_dup_a
                   [| Ll_test.iter s0 |]
                   (Ll_test.add (Ll_test.get seg_src [| Ll_test.iter s0 |]) (Ll_test.c 5.)))
                (Ll_test.set seg_dup_b
                   [| Ll_test.iter s0 |]
                   (Ll_test.add (Ll_test.get seg_src [| Ll_test.iter s0 |]) (Ll_test.c 6.))))))
  in
  let seg_only_b =
    with_routine_logging false (fun () ->
        Ll_test.optimize ~materialized:[ seg_src; seg_dup_b ] ~name:"rlsl_seg_only_b"
          (Ll_test.loop_n s1 n
             (Ll_test.set seg_dup_b
                [| Ll_test.iter s1 |]
                (Ll_test.add (Ll_test.get seg_src [| Ll_test.iter s1 |]) (Ll_test.c 7.)))))
  in
  let (seg_a_vals, seg_b_vals), seg_lines =
    new_stream_lines ~backend_prefix (fun () ->
        let root = Context.auto () in
        let code =
          Utils.with_stated_config
            [ ("ll_ident_style", "heuristic") ]
            (fun () ->
              Context.compile_lowered
                ~lowered_transform:(fun _ -> [ seg_both; seg_only_b ])
                root
                (Context.lowering_as_written ~name:"rlsl_seg_shared" seg_both))
        in
        let seg_ctx =
          Ll_test.run_linked (Context.link code)
            ~seed:[ (seg_src, av); (seg_dup_a, Ll_test.blank n); (seg_dup_b, Ll_test.blank n) ]
        in
        (Context.get_values seg_ctx seg_dup_a, Context.get_values seg_ctx seg_dup_b))
  in
  let seg_sources = store_sources_of seg_lines in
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
  List.iter [ split_a; split_b ] ~f:Ll_test.materialize;
  let sp0 = Ll_test.sym () and sp1 = Ll_test.sym () in
  let seg_split_a =
    with_routine_logging false (fun () ->
        Ll_test.optimize ~materialized:[ seg_src; split_a ] ~name:"rlsl_split_a"
          (Ll_test.loop_n sp0 n
             (Ll_test.set split_a
                [| Ll_test.iter sp0 |]
                (Ll_test.add (Ll_test.get seg_src [| Ll_test.iter sp0 |]) (Ll_test.c 11.)))))
  in
  let seg_split_b =
    with_routine_logging false (fun () ->
        Ll_test.optimize ~materialized:[ seg_src; split_b ] ~name:"rlsl_split_b"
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
                ~lowered_transform:(fun _ -> [ seg_split_a; seg_split_b ])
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
  (* gh-ocannl-2855: on cc, [Low_level.serialize_workgroup_barriers] promotes a [Declare_local]
     crossing a [Workgroup_barrier] to a [Local] node labelled [wg_loc_0__]. A batch node carrying
     that same label must keep one disambiguated source name across both the serialized segment and
     an ordinary sibling segment, distinct from the promoted temporary. *)
  let wg_collision =
    lazy
      (let wg_x_vals = Array.init n ~f:(fun i -> Float.of_int ((i * 3) + 1)) in
       let wg_x = mk "rlsl_wg_x" and wg_out = mk "wg_loc_0__" in
       List.iter [ wg_x; wg_out ] ~f:Ll_test.materialize;
       let wg_tile = mk "rlsl_wg_tile" in
       Tn.update_memory_mode wg_tile Tn.Local (Site "99:test-setup");
       let wg_loc_tn = mk ~dims:[| 1 |] "rlsl_wg_loc" in
       Ll_test.virtualize wg_loc_tn;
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
               Ll_test.optimize_scoped ~materialized:[ wg_x; wg_out ] ~name:"rlsl_wg_bar"
                 ~raw:seg0_raw seg0_llc)
         in
         { opt with LL.workgroup_shared = Set.singleton (module Tn) wg_tile }
       in
       let seg1 =
         with_routine_logging false (fun () ->
             Ll_test.optimize ~materialized:[ wg_out ] ~name:"rlsl_wg_sibling"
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
                     ~lowered_transform:(fun _ -> [ seg0; seg1 ])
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
  let suf_in = mk "rlsl_suf_in" and suf_out = mk "rlsl_suf_out__" in
  List.iter [ suf_in; suf_out ] ~f:Ll_test.materialize;
  let suf_i = Ll_test.sym () in
  let suf_at = Ll_test.iter suf_i in
  let suf_o =
    Ll_test.optimize ~materialized:[ suf_in; suf_out ] ~name:"rlsl_suf_ez"
      (Ll_test.seq (LL.Zero_out suf_out)
         (Ll_test.loop_n suf_i n
            (Ll_test.set_at suf_out suf_at
               (Ll_test.add (Ll_test.get suf_out [| suf_at |]) (Ll_test.get suf_in [| suf_at |])))))
  in
  let suf_expand_op, _ = Ir.Schedule.expand_zero ~tn:suf_out in
  let suf_values, suf_lines =
    new_stream_lines ~backend_prefix (fun () ->
        let root = Context.auto () in
        let code =
          Utils.with_stated_config
            [ ("ll_ident_style", "heuristic") ]
            (fun () ->
              Context.compile_lowered
                ~lowered_transform:(fun opt -> [ Ir.Schedule.apply [ suf_expand_op ] opt ])
                root
                (Context.lowering_as_written ~name:"rlsl_suf_ez" suf_o))
        in
        let suf_ctx =
          Ll_test.run_linked (Context.link code)
            ~seed:[ (suf_in, av); (suf_out, Array.create ~len:n 99.) ]
        in
        Context.get_values suf_ctx suf_out)
  in
  let suf_sources = store_sources_of suf_lines in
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
  let ldup_a = mk "rlsl_logged_dup" and ldup_b = mk "rlsl_logged_dup" in
  List.iter [ ldup_a; ldup_b ] ~f:Ll_test.materialize;
  let ls0 = Ll_test.sym () and ls1 = Ll_test.sym () in
  let lseg_both =
    Ll_test.optimize ~materialized:[ seg_src; ldup_a; ldup_b ] ~name:"rlsl_lseg_both"
      (Ll_test.loop_n ls0 n
         (Ll_test.seq
            (Ll_test.set ldup_a
               [| Ll_test.iter ls0 |]
               (Ll_test.add (Ll_test.get seg_src [| Ll_test.iter ls0 |]) (Ll_test.c 21.)))
            (Ll_test.set ldup_b
               [| Ll_test.iter ls0 |]
               (Ll_test.add (Ll_test.get seg_src [| Ll_test.iter ls0 |]) (Ll_test.c 22.)))))
  in
  let lseg_only_b =
    Ll_test.optimize ~materialized:[ seg_src; ldup_b ] ~name:"rlsl_lseg_only_b"
      (Ll_test.loop_n ls1 n
         (Ll_test.set ldup_b
            [| Ll_test.iter ls1 |]
            (Ll_test.add (Ll_test.get seg_src [| Ll_test.iter ls1 |]) (Ll_test.c 23.))))
  in
  let (lseg_a_vals, lseg_b_vals), lseg_lines =
    new_stream_lines ~backend_prefix (fun () ->
        let root = Context.auto () in
        let code =
          Utils.with_stated_config
            [ ("ll_ident_style", "heuristic") ]
            (fun () ->
              Context.compile_lowered
                ~lowered_transform:(fun _ -> [ lseg_both; lseg_only_b ])
                root
                (Context.lowering_as_written ~name:"rlsl_lseg_shared" lseg_both))
        in
        let lseg_ctx =
          Ll_test.run_linked (Context.link code)
            ~seed:[ (seg_src, av); (ldup_a, Ll_test.blank n); (ldup_b, Ll_test.blank n) ]
        in
        (Context.get_values lseg_ctx ldup_a, Context.get_values lseg_ctx ldup_b))
  in
  let lseg_sources = store_sources_of lseg_lines in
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
    | _ -> false)
