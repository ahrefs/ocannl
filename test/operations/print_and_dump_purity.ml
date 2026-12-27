(* Regression test for gh-ocannl-2854: debug dumps ([.cd] / [.ll]) and [Tensor.print] render without
   mutating compiler state (code-name registration, precision settling, or slice-alias marking).

   Each path is checked directly and end-to-end: 1. [Assignments.to_doc] and [Assignments.lower]'s
   [cd_source] disambiguate colliding labels without registering [Tn.code_name] or moving
   [Tn.debug_name]. 2. [Low_level.optimize]'s [unoptim_ll_source] and [ll_source] (via
   [ll_dump_doc]) register no code names and force no unsettled [storage_prec] under
   [output_prec_in_ll_files=true] (checked inside each callback, plus a [Specified] positive control
   and staged-callback preservation). 3. Compiling identical twin programs with dumps on vs off
   yields the same [Tn.debug_name]s, [Tn.code_name]s, settled precisions, and executed outputs. 4.
   [Tensor.print ~with_low_level:true] on a tensor holding an unmarked slice renders its copy loop
   while leaving the input lineage, the computed parent's [memory_mode_intent], [Tn.code_name], and
   [Tn.debug_name] untouched; compiling afterwards marks the alias and computes the same values as
   an unprinted twin (and exact host reference); only an explicit placement renders the alias. *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
open Verdict.Claims
module Asgns = Ir.Assignments
module Idx = Ir.Indexing
module IDX = Train.IDX
module LL = Ir.Low_level
module Ops = Ir.Ops
module Tn = Ir.Tnode

let backend_name = String.lowercase (Utils.get_global_arg ~arg_name:"backend" ~default:"")

(* The display name, read as the claims below compare it. *)
let shown tn = Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name tn)

let render doc =
  let b = Buffer.create 256 in
  PPrint.ToBuffer.pretty 0.9 100 b doc;
  Buffer.contents b

let capture_stdout f =
  let file = Stdlib.Filename.temp_file "ocannl_pdp_" ".out" in
  Exn.protect
    ~finally:(fun () -> if Stdlib.Sys.file_exists file then Stdlib.Sys.remove file)
    ~f:(fun () ->
      let flush () =
        Stdio.Out_channel.flush Stdio.stdout;
        Utils.flush_c_streams ()
      in
      flush ();
      let saved = Unix.dup Unix.stdout in
      let result =
        Exn.protect
          ~finally:(fun () ->
            flush ();
            Unix.dup2 saved Unix.stdout;
            Unix.close saved)
          ~f:(fun () ->
            let fd = Unix.openfile file [ Unix.O_WRONLY; Unix.O_TRUNC ] 0o600 in
            Exn.protect ~finally:(fun () -> Unix.close fd) ~f:(fun () -> Unix.dup2 fd Unix.stdout);
            f ())
      in
      (result, Stdio.In_channel.read_all file))

let make_input label vals ~batch ~out =
  let open Bigarray in
  let ga = Genarray.create Float32 c_layout [| Array.length vals |] in
  Array.iteri vals ~f:(fun i v -> Genarray.set ga [| i |] v);
  let nd = Ir.Ndarray.as_array Ops.Single ga in
  Tensor.term ~init_data:(Reshape nd) ~grad_spec:Tensor.Prohibit_grad ~label:[ label ]
    ~batch_dims:[ batch ] ~input_dims:[] ~output_dims:[ out ] ()

let make_1d_add_asgns ~n ~a ~b ~out =
  let s = Idx.get_symbol () in
  let it = Idx.Iterator s in
  let proj : Idx.projections =
    {
      components = [| [ (n, s) ] |];
      lhs_dims = [| n |];
      rhs_dims = [| [| n |]; [| n |] |];
      project_lhs = [| it |];
      project_rhs = [| [| it |]; [| it |] |];
      extent_syms = [];
      debug_info = { spec = "i; i => i"; derived_for = Sexp.Atom "pdp_add"; trace = [] };
    }
  in
  Asgns.Leaf
    (Asgns.Accum_op
       {
         initialize_neutral = false;
         accum = Ops.Arg2;
         lhs = out;
         rhs = Asgns.Binop { op = Ops.Add; rhs1 = Asgns.Node a; rhs2 = Asgns.Node b };
         projections = lazy proj;
         projections_debug = "i; i => i";
       })

let make_1d_scale_asgns ~n ~src ~factor ~out =
  let s = Idx.get_symbol () in
  let it = Idx.Iterator s in
  let proj : Idx.projections =
    {
      components = [| [ (n, s) ] |];
      lhs_dims = [| n |];
      rhs_dims = [| [| n |]; [| 1 |] |];
      project_lhs = [| it |];
      project_rhs = [| [| it |]; [| Idx.Fixed_idx 0 |] |];
      extent_syms = [];
      debug_info = { spec = "i; => i"; derived_for = Sexp.Atom "pdp_scale"; trace = [] };
    }
  in
  Asgns.Leaf
    (Asgns.Accum_op
       {
         initialize_neutral = false;
         accum = Ops.Arg2;
         lhs = out;
         rhs = Asgns.Binop { op = Ops.Mul; rhs1 = Asgns.Node src; rhs2 = Asgns.Node factor };
         projections = lazy proj;
         projections_debug = "i; => i";
       })

let with_dumps_setting enabled f =
  let saved = Utils.settings.output_debug_files_in_build_directory in
  Exn.protect
    ~finally:(fun () -> Utils.settings.output_debug_files_in_build_directory <- saved)
    ~f:(fun () ->
      Utils.settings.output_debug_files_in_build_directory <- enabled;
      f ())

let () =
  Stdio.eprintf "print_and_dump_purity: backend %s (not part of the golden)\n%!" backend_name;
  let n = 4 in
  let mk = Ll_test.node_factory ~first_id:2854000 ~dims:[| n |] () in

  (* --- 1. Assignments.to_doc and Assignments.lower cd_source: registration-free --- *)
  let cd_a = mk "pdp_cd_dup" and cd_b = mk "pdp_cd_dup" and cd_out = mk "pdp_cd_out" in
  let cd_code = make_1d_add_asgns ~n ~a:cd_a ~b:cd_b ~out:cd_out in
  let cd_text =
    Utils.with_stated_config
      [ ("cd_ident_style", "heuristic") ]
      (fun () -> render (Asgns.to_doc () cd_code))
  in
  p "Assignments.to_doc still disambiguates colliding labels"
    (String.is_substring cd_text ~substring:(Printf.sprintf "n%d_pdp_cd_dup" cd_a.Tn.id)
    && String.is_substring cd_text ~substring:(Printf.sprintf "n%d_pdp_cd_dup" cd_b.Tn.id));
  p_none "Assignments.to_doc registers no code_name" [ cd_a; cd_b; cd_out ] ~f:(fun tn ->
      Option.is_some tn.Tn.code_name);
  p_all "Assignments.to_doc leaves debug_name at label_name" [ cd_a; cd_b; cd_out ] ~f:(fun tn ->
      String.equal (shown tn) (Test_utils.Node_lookup.stable_name tn));

  (* B16: [Fetch { fetch_op = Slice { sliced; _ }; _ }] references [sliced] in [.cd] dumps even when
     [sliced] appears nowhere else in the [Assignments.t]; [mint_idents] must visit [sliced] so a
     label shared with another node disambiguates both. *)
  let sl_parent = mk ~dims:[| 2; n |] "pdp_slice_dup"
  and sl_other = mk "pdp_slice_dup"
  and sl_view = mk "pdp_slice_view"
  and sl_out = mk "pdp_slice_out" in
  let sl_batch, _ = IDX.get_static_symbol ~static_range:2 IDX.empty in
  let sl_code =
    Asgns.Seq
      ( Asgns.Leaf
          (Asgns.Fetch
             {
               array = sl_view;
               fetch_op = Asgns.Slice { batch_idx = sl_batch; sliced = sl_parent };
               dims = lazy [| n |];
             }),
        make_1d_add_asgns ~n ~a:sl_view ~b:sl_other ~out:sl_out )
  in
  let sl_text =
    Utils.with_stated_config
      [ ("cd_ident_style", "heuristic") ]
      (fun () -> render (Asgns.to_doc () sl_code))
  in
  p "Assignments.to_doc disambiguates a Slice parent sharing a label with another node"
    (String.is_substring sl_text ~substring:(Printf.sprintf "n%d_pdp_slice_dup @|" sl_parent.Tn.id)
    && String.is_substring sl_text ~substring:(Printf.sprintf "n%d_pdp_slice_dup" sl_other.Tn.id));
  p_none "Assignments.to_doc over Slice registers no code_name"
    [ sl_parent; sl_other; sl_view; sl_out ] ~f:(fun tn -> Option.is_some tn.Tn.code_name);

  let low_a = mk "pdp_low_dup" and low_b = mk "pdp_low_dup" and low_out = mk "pdp_low_out" in
  let low_code = make_1d_add_asgns ~n ~a:low_a ~b:low_b ~out:low_out in
  let cd_cb_text = ref "" in
  let cd_cb_registered = ref [] in
  let cd_cb_names = ref [] in
  Utils.with_stated_config
    [ ("cd_ident_style", "name_only") ]
    (fun () ->
      ignore
        (Asgns.lower
           (Ll_test.admit
              ~requests:[ (low_a, Materialize); (low_b, Materialize); (low_out, Materialize) ]
              (LL.empty_optimize_ctx ()))
           ~unoptim_ll_source:None ~ll_source:None
           ~cd_source:
             (Some
                (fun doc ->
                  cd_cb_text := render doc;
                  cd_cb_registered :=
                    List.map [ low_a; low_b; low_out ] ~f:(fun tn -> Option.is_some tn.Tn.code_name);
                  cd_cb_names :=
                    List.map [ low_a; low_b; low_out ] ~f:(fun tn ->
                        String.equal (shown tn) (Test_utils.Node_lookup.stable_name tn))))
           ~name:"pdp_cd_cb" [] low_code
          : LL.optimized));
  p "Assignments.lower cd_source renders under cd_ident_style=name_only"
    (String.is_substring !cd_cb_text ~substring:(Tn.id low_out));
  p_none "Assignments.lower cd_source registers no code_name (checked inside callback)"
    !cd_cb_registered ~f:Fn.id;
  p_all "Assignments.lower cd_source leaves debug_name at label_name (checked inside callback)"
    !cd_cb_names ~f:Fn.id;

  (* --- 2. Low_level.optimize unoptim_ll_source and ll_source (ll_dump_doc) --- *)
  let ll_a = mk "pdp_ll_dup" and ll_b = mk "pdp_ll_dup" in
  let i = Ll_test.sym () in
  let at = Ll_test.iter i in
  let staged_calls = ref 0 in
  let staged_stmt =
    LL.Staged_compilation
      (fun () ->
        Int.incr staged_calls;
        PPrint.string "/* pdp staged body */")
  in
  let ll_prog =
    Ll_test.seq staged_stmt
      (Ll_test.loop_n i n
         (Ll_test.set_at ll_b at (Ll_test.add (Ll_test.get ll_a [| at |]) (Ll_test.c 1.))))
  in
  let unoptim_text = ref "" and optim_text = ref "" in
  let unoptim_reg = ref [] and optim_reg = ref [] in
  let unoptim_names = ref [] and optim_names = ref [] in
  Utils.with_stated_config
    [ ("ll_ident_style", "heuristic") ]
    (fun () ->
      ignore
        (LL.optimize
           (Ll_test.admit
              ~requests:[ (ll_a, Materialize); (ll_b, Materialize) ]
              (LL.empty_optimize_ctx ()))
           ~unoptim_ll_source:
             (Some
                (fun doc ->
                  unoptim_text := render doc;
                  unoptim_reg :=
                    List.map [ ll_a; ll_b ] ~f:(fun tn -> Option.is_some tn.Tn.code_name);
                  unoptim_names :=
                    List.map [ ll_a; ll_b ] ~f:(fun tn ->
                        String.equal (shown tn) (Test_utils.Node_lookup.stable_name tn))))
           ~ll_source:
             (Some
                (fun doc ->
                  optim_text := render doc;
                  optim_reg := List.map [ ll_a; ll_b ] ~f:(fun tn -> Option.is_some tn.Tn.code_name);
                  optim_names :=
                    List.map [ ll_a; ll_b ] ~f:(fun tn ->
                        String.equal (shown tn) (Test_utils.Node_lookup.stable_name tn))))
           ~name:"pdp_ll_cb" [] ll_prog
          : LL.optimized));
  p "unoptim_ll_source still disambiguates colliding labels"
    (String.is_substring !unoptim_text ~substring:(Printf.sprintf "n%d_pdp_ll_dup" ll_a.Tn.id)
    && String.is_substring !unoptim_text ~substring:(Printf.sprintf "n%d_pdp_ll_dup" ll_b.Tn.id));
  p_none "unoptim_ll_source registers no code_name (checked inside callback)" !unoptim_reg ~f:Fn.id;
  p_all "unoptim_ll_source leaves debug_name at label_name (checked inside callback)" !unoptim_names
    ~f:Fn.id;
  p_none "ll_source registers no code_name (checked inside callback)" !optim_reg ~f:Fn.id;
  p_all "ll_source leaves debug_name at label_name (checked inside callback)" !optim_names ~f:Fn.id;
  p "ll_dump_doc still invokes Staged_compilation callbacks in both .ll dumps"
    (!staged_calls = 2
    && String.is_substring !unoptim_text ~substring:"/* pdp staged body */"
    && String.is_substring !optim_text ~substring:"/* pdp staged body */");

  (* Precision settling inside unoptim_ll_source and ll_source under
     output_prec_in_ll_files=true. *)
  let unsettled_zero =
    Tn.create (Tn.Default Ops.single) ~id:2854101
      ~label:(Tn.Label.of_string "pdp_unsettled_zero")
      ~unpadded_dims:(lazy [| n |])
      ~padding:(lazy None)
      ()
  in
  let specified_zero =
    Tn.create (Tn.Specified Ops.half) ~id:2854102
      ~label:(Tn.Label.of_string "pdp_specified_zero")
      ~unpadded_dims:(lazy [| n |])
      ~padding:(lazy None)
      ()
  in
  let zero_unoptim_text = ref "" and zero_optim_text = ref "" in
  let zero_unoptim_forced = ref true and zero_optim_forced = ref true in
  Utils.with_stated_config
    [ ("output_prec_in_ll_files", "true"); ("ll_ident_style", "heuristic") ]
    (fun () ->
      ignore
        (LL.optimize
           (Ll_test.admit
              ~requests:[ (unsettled_zero, Materialize); (specified_zero, Materialize) ]
              (LL.empty_optimize_ctx ()))
           ~unoptim_ll_source:
             (Some
                (fun doc ->
                  zero_unoptim_text := render doc;
                  zero_unoptim_forced := Lazy.is_val unsettled_zero.Tn.storage_prec))
           ~ll_source:
             (Some
                (fun doc ->
                  zero_optim_text := render doc;
                  zero_optim_forced := Lazy.is_val unsettled_zero.Tn.storage_prec))
           ~name:"pdp_zero_prec" []
           (LL.Seq (LL.Zero_out unsettled_zero, LL.Zero_out specified_zero))
          : LL.optimized));
  p "unoptim_ll_source prints <unsettled> for an unsettled node and <half> for a specified control"
    (String.is_substring !zero_unoptim_text ~substring:"pdp_unsettled_zero<unsettled>"
    && String.is_substring !zero_unoptim_text ~substring:"pdp_specified_zero<half>");
  p "ll_source prints <unsettled> for an unsettled node and <half> for a specified control"
    (String.is_substring !zero_optim_text ~substring:"pdp_unsettled_zero<unsettled>"
    && String.is_substring !zero_optim_text ~substring:"pdp_specified_zero<half>");
  p "unoptim_ll_source does not force storage_prec (checked inside callback)"
    (not !zero_unoptim_forced);
  p "ll_source does not force storage_prec (checked inside callback)" (not !zero_optim_forced);
  p "after .ll dumps of Zero_out, Tn.update_prec can still change the unsettled node to half"
    (Result.is_ok (Result.try_with (fun () -> Tn.update_prec unsettled_zero Ops.half))
    && Ops.equal_prec (Lazy.force unsettled_zero.Tn.storage_prec) Ops.half);

  (* Dedicated Set probe: optimize_proc will later force storage_prec, so check INSIDE
     unoptim_ll_source before optimize_proc runs. *)
  let set_unsettled =
    Tn.create (Tn.Default Ops.single) ~id:2854103
      ~label:(Tn.Label.of_string "pdp_set_unsettled")
      ~unpadded_dims:(lazy [| n |])
      ~padding:(lazy None)
      ()
  in
  let set_i = Ll_test.sym () in
  let set_unoptim_text = ref "" in
  let set_unoptim_forced = ref true in
  let set_update_ok = ref false in
  Utils.with_stated_config
    [ ("output_prec_in_ll_files", "true"); ("ll_ident_style", "heuristic") ]
    (fun () ->
      ignore
        (LL.optimize
           (Ll_test.admit ~requests:[ (set_unsettled, Materialize) ] (LL.empty_optimize_ctx ()))
           ~unoptim_ll_source:
             (Some
                (fun doc ->
                  set_unoptim_text := render doc;
                  set_unoptim_forced := Lazy.is_val set_unsettled.Tn.storage_prec;
                  set_update_ok :=
                    Result.is_ok (Result.try_with (fun () -> Tn.update_prec set_unsettled Ops.half))))
           ~ll_source:None ~name:"pdp_set_prec" []
           (Ll_test.loop_n set_i n
              (Ll_test.set_at set_unsettled (Ll_test.iter set_i) (Ll_test.c 3.)))
          : LL.optimized));
  p "unoptim_ll_source on a Set prints <unsettled> and leaves storage_prec unforced and updatable"
    (String.is_substring !set_unoptim_text ~substring:"pdp_set_unsettled<unsettled>"
    && (not !set_unoptim_forced) && !set_update_ok
    && Ops.equal_prec (Lazy.force set_unsettled.Tn.storage_prec) Ops.half);

  (* --- 3. Full compile parity: dumps ON vs dumps OFF --- *)
  let run_compile_twin ~dumps_on ~first_id ~prefix =
    let mk_t = Ll_test.node_factory ~first_id ~dims:[| n |] () in
    let x = mk_t "pdp_twin_x" in
    let one = mk_t ~dims:[| 1 |] "pdp_twin_one" in
    let two = mk_t ~dims:[| 1 |] "pdp_twin_two" in
    (* [virt_dup] and [mat_dup] share a label; [virt_dup] virtualizes away before C_syntax so only
       [mat_dup] reaches the emitter. With registering dumps, both got [n<id>_pdp_twin_node]. *)
    let virt_dup = mk_t "pdp_twin_node" in
    let mat_dup = mk_t "pdp_twin_node" in
    (* [unused_zero] has unsettled [Default] precision and is written by a [Zero_out] that
       virtualizes away, so neither [optimize_proc] nor [C_syntax] forces its precision. *)
    let unused_zero =
      Tn.create (Tn.Default Ops.single) ~id:(first_id + 100)
        ~label:(Tn.Label.of_string "pdp_twin_unused")
        ~unpadded_dims:(lazy [| n |])
        ~padding:(lazy None)
        ()
    in
    let s1 = Idx.get_symbol () in
    let it1 = Idx.Iterator s1 in
    let add_one_proj : Idx.projections =
      {
        components = [| [ (n, s1) ] |];
        lhs_dims = [| n |];
        rhs_dims = [| [| n |]; [| 1 |] |];
        project_lhs = [| it1 |];
        project_rhs = [| [| it1 |]; [| Idx.Fixed_idx 0 |] |];
        extent_syms = [];
        debug_info = { spec = "i; => i"; derived_for = Sexp.Atom "pdp_add1"; trace = [] };
      }
    in
    let step1 =
      Asgns.Leaf
        (Asgns.Accum_op
           {
             initialize_neutral = false;
             accum = Ops.Arg2;
             lhs = virt_dup;
             rhs = Asgns.Binop { op = Ops.Add; rhs1 = Asgns.Node x; rhs2 = Asgns.Node one };
             projections = lazy add_one_proj;
             projections_debug = "i; => i";
           })
    in
    let step2 = make_1d_scale_asgns ~n ~src:virt_dup ~factor:two ~out:mat_dup in
    let step_unused =
      Asgns.Leaf
        (Asgns.Fetch { array = unused_zero; fetch_op = Asgns.Constant 0.0; dims = lazy [| n |] })
    in
    let comp =
      Asgns.to_comp
        (Asgns.Block_comment (prefix, Asgns.Seq (Asgns.Seq (step_unused, step1), step2)))
    in
    let vals =
      with_dumps_setting dumps_on (fun () ->
          Utils.with_stated_config
            [
              ("output_prec_in_ll_files", "true");
              ("build_files_prefix", prefix);
              ("ll_ident_style", "heuristic");
              ("cd_ident_style", "heuristic");
            ]
            (fun () ->
              let root = Context.auto () in
              let root = Context.set_values root x [| 1.; 2.; 3.; 4. |] in
              let root = Context.set_values root one [| 1. |] in
              let root = Context.set_values root two [| 2. |] in
              let root = Context.set_values root mat_dup (Ll_test.blank n) in
              let ctx, routine =
                Context.compile
                  ~requests:
                    [
                      (x, Materialize);
                      (one, Materialize);
                      (two, Materialize);
                      (mat_dup, Materialize);
                      (mat_dup, Observe);
                      (virt_dup, Require_virtual);
                      (unused_zero, Require_virtual);
                    ]
                  root comp Idx.Empty
              in
              let ctx = Context.run ctx routine in
              Context.get_values ctx mat_dup))
    in
    let settled_prec_of tn =
      if Lazy.is_val tn.Tn.storage_prec then Some (Lazy.force tn.Tn.storage_prec)
      else Tn.get_specified_prec tn
    in
    let nodes = [ x; one; two; virt_dup; mat_dup; unused_zero ] in
    let debug_names = List.map nodes ~f:shown in
    let code_name_flags = List.map nodes ~f:(fun tn -> Option.is_some tn.Tn.code_name) in
    let prec_forced_flags = List.map nodes ~f:(fun tn -> Lazy.is_val tn.Tn.storage_prec) in
    let settled_precs = List.map nodes ~f:settled_prec_of in
    let unused_updatable =
      Result.is_ok (Result.try_with (fun () -> Tn.update_prec unused_zero Ops.half))
    in
    (vals, debug_names, code_name_flags, prec_forced_flags, settled_precs, unused_updatable)
  in
  let vals_off, names_off, reg_off, prec_forced_off, settled_off, upd_off =
    run_compile_twin ~dumps_on:false ~first_id:2854200 ~prefix:"pdp_dumps_off"
  in
  let vals_on, names_on, reg_on, prec_forced_on, settled_on, upd_on =
    run_compile_twin ~dumps_on:true ~first_id:2854400 ~prefix:"pdp_dumps_on"
  in
  p_all2 "dumps on vs off: identical debug_names across every node" (Array.of_list names_on)
    (Array.of_list names_off) ~f:String.equal;
  p_all2 "dumps on vs off: identical code_name registration across every node"
    (Array.of_list reg_on) (Array.of_list reg_off) ~f:Bool.equal;
  p_all2 "dumps on vs off: identical storage_prec forced state across every node"
    (Array.of_list prec_forced_on) (Array.of_list prec_forced_off) ~f:Bool.equal;
  p_all2 "dumps on vs off: identical settled storage_prec values across every node"
    (Array.of_list settled_on) (Array.of_list settled_off) ~f:(Option.equal Ops.equal_prec);
  p "dumps on vs off: virtualized unused node stays updatable in both runs" (upd_off && upd_on);
  p_all2 "dumps on vs off: identical computed values" vals_on vals_off ~f:Float.equal;
  p_all2 "dumps on vs off: computed values match exact host reference" vals_on [| 4.; 6.; 8.; 10. |]
    ~f:Float.equal;

  (* --- 4. Tensor.print ~with_low_level:true on an unmarked slice before & after compile --- *)
  Tensor.unsafe_reinitialize ();
  let build_slice_fixture ~suffix =
    let batch_n, bindings = IDX.get_static_symbol ~static_range:2 IDX.empty in
    let raw_in = make_input ("pdp_raw_in_" ^ suffix) [| 1.; 2.; 3.; 4.; 5.; 6. |] ~batch:2 ~out:3 in
    (* Computed parent starts with unspecified memory_mode_intent, unlike a data-backed parent whose
       intent is already On_device. *)
    let%op parent = raw_in + raw_in in
    let%op bv = parent @| batch_n in
    let%op out = bv *. 2 in
    (batch_n, bindings, raw_in, parent, bv, out)
  in
  let has_slice_copy_assignment text =
    String.split_lines text
    |> List.exists ~f:(fun line ->
        match String.substr_index line ~pattern:":=" with
        | None -> false
        | Some eq_pos ->
            let lhs = String.prefix line eq_pos in
            let rhs = String.drop_prefix line (eq_pos + 2) in
            String.is_substring lhs ~substring:"bv[" && String.is_substring rhs ~substring:"parent[")
  in

  (* 4a: Tensor.print ~with_code:false ~with_low_level:true before compile. *)
  let batch_n, bindings, raw_in, parent, bv, out = build_slice_fixture ~suffix:"printed" in
  let root = Context.auto () in
  let tracked = [ raw_in.Tensor.value; parent.Tensor.value; bv.Tensor.value; out.Tensor.value ] in
  p "precondition: slice is_slice but not yet aliased"
    (Tn.is_slice bv.value && Option.is_none (Context.slice_alias root bv.value));
  p "precondition: computed parent starts with memory_mode_intent = None"
    (Option.is_none parent.value.Tn.memory_mode_intent);
  p_none "precondition: no node has a code_name before printing" tracked ~f:(fun tn ->
      Option.is_some tn.Tn.code_name);
  let saved_fwd_asgns = out.Tensor.forward.Asgns.asgns in
  let (), printed_ll =
    Utils.with_stated_config
      [ ("output_prec_in_ll_files", "false"); ("ll_ident_style", "heuristic") ]
      (fun () ->
        capture_stdout (fun () ->
            Tensor.print ~with_grad:false ~with_code:false ~with_low_level:true `Inline out))
  in
  p "Tensor.print ~with_low_level:true before compile shows the copy loop into the unmarked slice"
    (String.is_substring printed_ll ~substring:"Current forward low-level body:"
    && has_slice_copy_assignment printed_ll);
  p "Tensor.print ~with_low_level:true leaves the lineage alias None on the unmarked slice"
    (Option.is_none (Context.slice_alias root bv.value));
  p "Tensor.print ~with_low_level:true leaves the computed parent's memory_mode_intent None"
    (Option.is_none parent.value.Tn.memory_mode_intent);
  p_none "Tensor.print ~with_low_level:true registers no code_name" tracked ~f:(fun tn ->
      Option.is_some tn.Tn.code_name);
  p_all "Tensor.print ~with_low_level:true leaves debug_name at label_name" tracked ~f:(fun tn ->
      String.equal (shown tn) (Test_utils.Node_lookup.stable_name tn));
  (* Once shapes and projections are already closed (the first print above forced them), a
     subsequent display lowering must leave the compiler's symbol supply unchanged. *)
  let next_sym_before = Idx.symbol_ident (Idx.discarding_symbols Idx.get_symbol) in
  let (), _printed_closed =
    Utils.with_stated_config
      [ ("output_prec_in_ll_files", "false"); ("ll_ident_style", "heuristic") ]
      (fun () ->
        capture_stdout (fun () ->
            Tensor.print ~with_grad:false ~with_code:false ~with_low_level:true `Inline out))
  in
  let next_sym_after = Idx.symbol_ident (Idx.discarding_symbols Idx.get_symbol) in
  p
    "Tensor.print ~with_low_level:true on a closed fixture leaves the next Indexing symbol \
     unchanged"
    (String.equal next_sym_before next_sym_after);

  (* 4b: Tensor.print ~with_code:true ~with_low_level:true under a distinguishing cd_ident_style. *)
  let _b2, _bind2, raw_in2, parent2, bv2, out2 = build_slice_fixture ~suffix:"both" in
  let tracked2 =
    [ raw_in2.Tensor.value; parent2.Tensor.value; bv2.Tensor.value; out2.Tensor.value ]
  in
  p "precondition: combined fixture parent starts with memory_mode_intent = None"
    (Option.is_none parent2.value.Tn.memory_mode_intent);
  let (), printed_both =
    Utils.with_stated_config
      [ ("cd_ident_style", "name_only"); ("ll_ident_style", "name_only") ]
      (fun () ->
        capture_stdout (fun () ->
            Tensor.print ~with_grad:false ~with_code:true ~with_low_level:true `Inline out2))
  in
  p "Tensor.print ~with_code:true ~with_low_level:true prints both bodies"
    (String.is_substring printed_both ~substring:"Current forward body:"
    && String.is_substring printed_both ~substring:"Current forward low-level body:");
  p "Tensor.print ~with_code:true ~with_low_level:true leaves alias_of None and parent intent None"
    (Option.is_none (Context.slice_alias root bv2.value)
    && Option.is_none parent2.value.Tn.memory_mode_intent);
  p_none "Tensor.print ~with_code:true ~with_low_level:true registers no code_name under name_only"
    tracked2 ~f:(fun tn -> Option.is_some tn.Tn.code_name);
  p_all "Tensor.print ~with_code:true ~with_low_level:true leaves debug_name at label_name" tracked2
    ~f:(fun tn -> String.equal (shown tn) (Test_utils.Node_lookup.stable_name tn));

  (* 4c: Compile the printed graph vs an independent unprinted twin; run both at batch 0 and 1. *)
  let ctx = root in
  let printed_fwd =
    let comp = Train.forward out in
    { comp with Asgns.asgns = Asgns.Block_comment ("pdp_slice_printed", comp.Asgns.asgns) }
  in
  let ctx, routine = Train.to_routine ctx bindings printed_fwd in
  p "after compiling the printed graph, the slice is marked as an alias of parent"
    (match Context.slice_alias ctx bv.value with
    | Some (p_tn, _) -> Tn.equal p_tn parent.value
    | None -> false);
  p "after compiling, the alias owns no context buffer while the parent does"
    ((not (Context.mem ctx bv.value)) && Context.mem ctx parent.value);
  let bref = IDX.find_exn routine.Context.bindings batch_n in
  bref := 0;
  Train.run ctx routine;
  let printed_out0 = Context.get_values ctx out.value in
  bref := 1;
  Train.run ctx routine;
  let printed_out1 = Context.get_values ctx out.value in

  let twin_b, twin_bindings, _twin_in, _twin_parent, _twin_bv, twin_out =
    build_slice_fixture ~suffix:"unprinted"
  in
  let twin_ctx = Context.auto () in
  let twin_fwd =
    let comp = Train.forward twin_out in
    { comp with Asgns.asgns = Asgns.Block_comment ("pdp_slice_unprinted", comp.Asgns.asgns) }
  in
  let twin_ctx, twin_routine = Train.to_routine twin_ctx twin_bindings twin_fwd in
  let twin_bref = IDX.find_exn twin_routine.Context.bindings twin_b in
  twin_bref := 0;
  Train.run twin_ctx twin_routine;
  let twin_out0 = Context.get_values twin_ctx twin_out.value in
  twin_bref := 1;
  Train.run twin_ctx twin_routine;
  let twin_out1 = Context.get_values twin_ctx twin_out.value in

  p_all2 "printed-then-compiled routine matches unprinted twin at batch 0" printed_out0 twin_out0
    ~f:Float.equal;
  p_all2 "printed-then-compiled routine matches unprinted twin at batch 1" printed_out1 twin_out1
    ~f:Float.equal;
  p_all2 "printed-then-compiled routine matches exact host reference at batch 0" printed_out0
    [| 4.; 8.; 12. |] ~f:Float.equal;
  p_all2 "printed-then-compiled routine matches exact host reference at batch 1" printed_out1
    [| 16.; 20.; 24. |] ~f:Float.equal;

  (* 4d: Only the explicit placement can redirect the slice after compile. *)
  let post_compile_doc =
    Utils.with_stated_config
      [ ("output_prec_in_ll_files", "false"); ("ll_ident_style", "heuristic") ]
      (fun () ->
        render (Asgns.to_low_level_doc ~placements:(Context.placements ctx) saved_fwd_asgns))
  in
  let%op after_consumer = bv *. 3 in
  let (), printed_after =
    Utils.with_stated_config
      [ ("output_prec_in_ll_files", "false"); ("ll_ident_style", "heuristic") ]
      (fun () ->
        capture_stdout (fun () ->
            Tensor.print ~with_grad:false ~with_code:false ~with_low_level:true `Inline
              after_consumer))
  in
  p "Asgns.to_low_level_doc on already-marked slice lowers Fetch.Slice to Noop and reads parent"
    ((not (String.is_substring post_compile_doc ~substring:"bv["))
    && String.is_substring post_compile_doc ~substring:"parent[");
  p "Tensor.print ~with_low_level:true without a placement still reads the slice after compile"
    (String.is_substring printed_after ~substring:"Current forward low-level body:"
    && String.is_substring printed_after ~substring:"bv["
    && not (String.is_substring printed_after ~substring:"parent["));

  (* 4e: Differentiable graph exercising both forward and backprop bodies under ~with_code:true
     ~with_low_level:true. *)
  let batch_d, _bind_d = IDX.get_static_symbol ~static_range:2 IDX.empty in
  let raw_d =
    let open Bigarray in
    let ga = Genarray.create Float32 c_layout [| 6 |] in
    Array.iteri [| 1.; 2.; 3.; 4.; 5.; 6. |] ~f:(fun i v -> Genarray.set ga [| i |] v);
    let nd = Ir.Ndarray.as_array Ops.Single ga in
    Tensor.term ~init_data:(Reshape nd) ~grad_spec:Tensor.Require_grad ~label:[ "pdp_raw_d" ]
      ~batch_dims:[ 2 ] ~input_dims:[] ~output_dims:[ 3 ] ()
  in
  let%op parent_d = raw_d + raw_d in
  let%op bv_d = parent_d @| batch_d in
  let%op out_d = bv_d *. 2 in
  let diff_nodes =
    [
      raw_d.Tensor.value;
      parent_d.Tensor.value;
      bv_d.Tensor.value;
      out_d.Tensor.value;
      (Option.value_exn raw_d.Tensor.diff).Tensor.grad;
      (Option.value_exn parent_d.Tensor.diff).Tensor.grad;
      (Option.value_exn bv_d.Tensor.diff).Tensor.grad;
      (Option.value_exn out_d.Tensor.diff).Tensor.grad;
    ]
  in
  p "precondition: gradient fixture parent starts with memory_mode_intent = None"
    (Option.is_none parent_d.value.Tn.memory_mode_intent);
  let (), printed_bwd =
    Utils.with_stated_config
      [ ("cd_ident_style", "name_only"); ("ll_ident_style", "name_only") ]
      (fun () ->
        capture_stdout (fun () ->
            Tensor.print ~with_grad:true ~with_code:true ~with_low_level:true `Inline out_d))
  in
  p "Tensor.print with gradients renders both forward and backprop low-level bodies"
    (String.is_substring printed_bwd ~substring:"Current forward low-level body:"
    && String.is_substring printed_bwd ~substring:"Current backprop low-level body:");
  p "Tensor.print with gradients leaves slice unmarked and parent memory_mode_intent None"
    (Option.is_none (Context.slice_alias root bv_d.value)
    && Option.is_none parent_d.value.Tn.memory_mode_intent);
  p_none "Tensor.print with gradients registers no code_name on any value or grad node" diff_nodes
    ~f:(fun tn -> Option.is_some tn.Tn.code_name);
  p_all "Tensor.print with gradients leaves debug_name at label_name on every value and grad node"
    diff_nodes ~f:(fun tn -> String.equal (shown tn) (Test_utils.Node_lookup.stable_name tn))
