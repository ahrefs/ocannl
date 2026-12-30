(* gh-ocannl-2921, gh-ocannl-2955: [Require_virtual] on a tensor followed by [Train.to_routine] (or
   [Train.init_params]) on a [@|] slice of it compiles, lowers the slice to its own buffer, and
   reads back directly as [Stored] (without a workaround copy routine) with the same values as a
   materialized parent; a copying slice under a different-precision parent reads back as [Stored]
   too, while an aliased slice view still refuses with [Slice_view] and host writes stay refused. *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
open Verdict.Claims
module Asgns = Ir.Assignments
module Tn = Ir.Tnode
module IDX = Train.IDX

let batches = 3
let out_dim = 2
let in_dim = 3
let data_value ~b ~o ~i = Float.of_int ((100 * (b + 1)) + (10 * (o + 1)) + (i + 1))
let parent_value ~b ~o ~i = (2. *. data_value ~b ~o ~i) +. 3.

let expected_row ~offset b =
  Array.init (out_dim * in_dim) ~f:(fun k ->
      let o = k / in_dim and i = k % in_dim in
      parent_value ~b ~o ~i +. offset)

let make_data label =
  NTDSL.init ~l:label ~prec:Ir.Ops.single ~b:[ batches ] ~o:[ out_dim ] ~i:[ in_dim ]
    ~f:(function [| b; o; i |] -> data_value ~b ~o ~i | _ -> assert false)
    ()

let set_binding_if_present routine sym value =
  match List.Assoc.find routine.Context.bindings ~equal:Ir.Indexing.equal_static_symbol sym with
  | Some r -> r := value
  | None -> ()

let named_forward name t =
  let fwd = Train.forward t in
  { fwd with Asgns.asgns = Asgns.Block_comment (name, fwd.Asgns.asgns) }

let check_batch_rows ~label ~offset ~virt_rows ~mat_rows =
  let row_len = out_dim * in_dim in
  p_all ~min:batches (label ^ ": all batch rows have expected length")
    (List.zip_exn virt_rows mat_rows) ~f:(fun (v, m) ->
      Array.length v = row_len && Array.length m = row_len);
  let virt_all = Array.concat virt_rows in
  let mat_all = Array.concat mat_rows in
  let exp_all = Array.concat (List.init batches ~f:(expected_row ~offset)) in
  p_all2 ~min:(batches * row_len)
    (label ^ ": virtual-parent values match materialized reference")
    virt_all mat_all ~f:Float.equal;
  p_all2 ~min:(batches * row_len)
    (label ^ ": virtual-parent values match exact formula")
    virt_all exp_all ~f:Float.equal

(* 1. Structural contract of [guess_materialized]: a virtual slice parent is excluded both on a bare
   [Fetch.Slice] and when written earlier in the same [Seq], while a non-virtual slice parent stays
   in the guess to back a zero-copy alias view (gh-ocannl-293 293a). Uses unforced shapes. *)
let () =
  case "guess_materialized structural contract" (fun () ->
      let unforced what = lazy (failwith ("guess_materialized forced " ^ what)) in
      let next_id = ref 29210 in
      let mk_node ?kind name =
        Int.incr next_id;
        Tn.Create.node ?kind
          (Tn.Inferred (unforced "prec"))
          ~id:!next_id ~label:(Tn.Label.of_list [ name ]) ~unpadded_dims:(unforced "dims")
          ~padding:(unforced "padding") ()
      in
      let mk_slice ~parent ~view ~idx =
        Asgns.Leaf
          (Asgns.Fetch
             {
               array = view;
               fetch_op = Slice { batch_idx = idx; sliced = parent };
               dims = unforced "dims";
             })
      in
      let mk_write ~lhs ~rhs =
        Asgns.Leaf
          (Asgns.Accum_op
             {
               initialize_neutral = true;
               accum = Ir.Ops.Arg2;
               lhs;
               rhs = Unop { op = Ir.Ops.Identity; rhs = Node rhs };
               projections = unforced "projections";
               projections_debug = "svp_write";
             })
      in
      let set tns = Set.of_list (module Tn) tns in
      let idx, _ = Ir.Indexing.get_static_symbol ~static_range:batches Ir.Indexing.Empty in
      let src = mk_node "svp_struct_src" in
      let vparent =
        mk_node
          ~kind:(Minted { role = Minted_virtual; by = Site "99:test-setup" })
          "svp_struct_vparent"
      in
      let vview = mk_node "svp_struct_vview" in
      let vslice = mk_slice ~parent:vparent ~view:vview ~idx in
      let vseq = Asgns.Seq (mk_write ~lhs:vparent ~rhs:src, vslice) in
      p "guess_materialized drops a virtual parent on a bare slice"
        (Set.equal (Asgns.guess_materialized vslice) (set [ vview ]));
      p "guess_materialized subtracts a virtual parent written earlier in a Seq"
        (Set.equal (Asgns.guess_materialized vseq) (set [ vview ]));
      let mparent = mk_node "svp_struct_mparent" in
      let mview = mk_node "svp_struct_mview" in
      let mslice = mk_slice ~parent:mparent ~view:mview ~idx in
      let mseq = Asgns.Seq (mk_write ~lhs:mparent ~rhs:src, mslice) in
      p "guess_materialized drops a non-virtual parent on a bare slice too"
        (Set.equal (Asgns.guess_materialized mslice) (set [ mview ]));
      p "guess_materialized subtracts a non-virtual parent written earlier in a Seq too"
        (Set.equal (Asgns.guess_materialized mseq) (set [ mview ])))

let is_slice_view_of ~parent = function Context.Slice_view p -> Tn.equal p parent | _ -> false
let is_stored = function Context.Stored -> true | _ -> false

let refuses_as_slice_view f =
  match f () with
  | _ -> false
  | exception Utils.User_error msg -> String.is_substring msg ~substring:"slice view"

(* 2. Direct [Train.to_routine] on [Train.forward] of a [@|] slice whose parent was set virtual:
   compiles, keeps the parent virtual, lowers the slice by copying, and reads back directly via
   [Context.get_values] as [Stored] matching the materialized reference cell for cell across every
   batch index. Negative control: the materialized reference aliases its parent and refuses direct
   readback with [Slice_view]. *)
let run_direct_slice ~tag ~virtual_parent =
  Tensor.unsafe_reinitialize ();
  let batch_n, bindings = IDX.get_static_symbol ~static_range:batches IDX.empty in
  let data = make_data ("svp_dir_data_" ^ tag) in
  let%op parent = (data *. 2) + 3 in
  let parent =
    if virtual_parent then
      Tensor.with_forward_requests [ (parent.Tensor.value, Require_virtual) ] parent
    else parent
  in
  let%op sliced = parent @| batch_n in
  let base = Context.auto () in
  Exn.protect
    ~finally:(fun () -> Context.release base)
    ~f:(fun () ->
      let ctx1, slice_routine =
        Train.to_routine base bindings (named_forward ("svp_dir_slice_" ^ tag) sliced)
      in
      Exn.protect
        ~finally:(fun () -> Context.release ctx1)
        ~f:(fun () ->
          let slice_obs = Context.observability ctx1 sliced.Tensor.value in
          let slice_set_refused =
            refuses_as_slice_view (fun () ->
                Context.set_values ctx1 sliced.Tensor.value
                  (Array.create ~len:(out_dim * in_dim) 0.))
          in
          if virtual_parent then (
            p "direct slice: virtual parent stays virtual in compiled context"
              (Tn.Placements.known_virtual (Context.placements ctx1) parent.Tensor.value);
            p "direct slice: virtual parent owns no context buffer"
              (not (Context.mem ctx1 parent.Tensor.value));
            p "direct slice: slice of virtual parent lowers via copy (not alias)"
              (not (Option.is_some (Context.slice_alias ctx1 sliced.Tensor.value)));
            p "direct slice: copying slice owns a context buffer"
              (Context.mem ctx1 sliced.Tensor.value);
            p "direct slice: copying slice observability is Stored" (is_stored slice_obs);
            p "direct slice: copying slice host write stays refused as slice view" slice_set_refused;
            List.init batches ~f:(fun b ->
                set_binding_if_present slice_routine batch_n b;
                Train.run ctx1 slice_routine;
                Context.get_values ctx1 sliced.Tensor.value))
          else (
            p "direct slice: materialized reference aliases its parent"
              (Option.is_some (Context.slice_alias ctx1 sliced.Tensor.value)
              && Context.mem ctx1 parent.Tensor.value);
            p "direct slice: aliased slice observability is Slice_view of parent"
              (is_slice_view_of ~parent:parent.Tensor.value slice_obs);
            p "direct slice: aliased slice get_values refused as slice view"
              (refuses_as_slice_view (fun () -> Context.get_values ctx1 sliced.Tensor.value));
            p "direct slice: aliased slice host write stays refused as slice view" slice_set_refused;
            set_binding_if_present slice_routine batch_n 0;
            Train.run ctx1 slice_routine;
            let parent_vals = Context.get_values ctx1 parent.Tensor.value in
            let row_len = out_dim * in_dim in
            List.init batches ~f:(fun b -> Array.sub parent_vals ~pos:(b * row_len) ~len:row_len))))

let () =
  case "direct slice" (fun () ->
      let virt_rows = run_direct_slice ~tag:"virt" ~virtual_parent:true in
      let mat_rows = run_direct_slice ~tag:"mat" ~virtual_parent:false in
      check_batch_rows ~label:"direct slice" ~offset:0. ~virt_rows ~mat_rows)

(* 3. Single-routine consumer: [out = (parent @| batch_n) + 5] compiled in one [Train.to_routine]
   with [parent] virtual. *)
let run_fused_consumer ~tag ~virtual_parent =
  Tensor.unsafe_reinitialize ();
  let batch_n, bindings = IDX.get_static_symbol ~static_range:batches IDX.empty in
  let data = make_data ("svp_fused_data_" ^ tag) in
  let%op parent = (data *. 2) + 3 in
  let parent =
    if virtual_parent then
      Tensor.with_forward_requests [ (parent.Tensor.value, Require_virtual) ] parent
    else parent
  in
  let%op out = (parent @| batch_n) + 5 in
  let base = Context.auto () in
  Exn.protect
    ~finally:(fun () -> Context.release base)
    ~f:(fun () ->
      let ctx, routine = Train.to_routine base bindings (named_forward ("svp_fused_" ^ tag) out) in
      Exn.protect
        ~finally:(fun () -> Context.release ctx)
        ~f:(fun () ->
          if virtual_parent then
            p "fused consumer: virtual parent stays virtual in compiled context"
              (Tn.Placements.known_virtual (Context.placements ctx) parent.Tensor.value);
          List.init batches ~f:(fun b ->
              IDX.find_exn routine.Context.bindings batch_n := b;
              Train.run ctx routine;
              Context.get_values ctx out.Tensor.value)))

let () =
  case "fused consumer" (fun () ->
      let virt_rows = run_fused_consumer ~tag:"virt" ~virtual_parent:true in
      let mat_rows = run_fused_consumer ~tag:"mat" ~virtual_parent:false in
      check_batch_rows ~label:"fused consumer" ~offset:5. ~virt_rows ~mat_rows)

(* 4. [Train.init_params] on a parameter initialized from a [@|] slice of a virtual parent: reads
   the initialized parameter directly via [Context.get_values] as [Stored] (no workaround routine);
   the materialized-parent reference aliases its parent and still refuses direct readback. *)
let run_param_init ~tag ~virtual_parent =
  Tensor.unsafe_reinitialize ();
  let batch_n, bindings = IDX.get_static_symbol ~static_range:batches IDX.empty in
  let data = make_data ("svp_pinit_data_" ^ tag) in
  let%op parent = (data *. 2) + 3 in
  let parent =
    if virtual_parent then
      Tensor.with_forward_requests [ (parent.Tensor.value, Require_virtual) ] parent
    else parent
  in
  let param = TDSL.param ("svp_pinit_p_" ^ tag) ~param_init:(NTDSL.slice batch_n parent) () in
  let base = Context.auto () in
  Exn.protect
    ~finally:(fun () -> Context.release base)
    ~f:(fun () ->
      let ctx1 = Train.init_params base bindings param in
      Exn.protect
        ~finally:(fun () -> Context.release ctx1)
        ~f:(fun () ->
          let param_obs = Context.observability ctx1 param.Tensor.value in
          if virtual_parent then (
            p "init_params: virtual-parent slice lowers via copy and owns a buffer"
              ((not (Option.is_some (Context.slice_alias ctx1 param.Tensor.value)))
              && Context.mem ctx1 param.Tensor.value);
            p "init_params: virtual-parent slice observability is Stored" (is_stored param_obs);
            let initial = Context.get_values ctx1 param.Tensor.value in
            let%cd step = param =: param + !.1.0 in
            let ctx, r = Context.compile ~name:"svp_param_step" ctx1 step IDX.empty in
            let ctx = Context.run ctx r in
            p_all2 ~min:(out_dim * in_dim)
              "a copied parameter can be read and updated without another fetch"
              (Context.get_values ctx param.Tensor.value)
              (expected_row ~offset:1. 0) ~f:Float.equal;
            initial)
          else (
            p "init_params: materialized-parent slice aliases its parent"
              (Option.is_some (Context.slice_alias ctx1 param.Tensor.value));
            p "init_params: aliased param slice observability is Slice_view of parent"
              (is_slice_view_of ~parent:parent.Tensor.value param_obs);
            p "init_params: aliased param slice get_values refused as slice view"
              (refuses_as_slice_view (fun () -> Context.get_values ctx1 param.Tensor.value));
            Array.sub (Context.get_values ctx1 parent.Tensor.value) ~pos:0 ~len:(out_dim * in_dim))))

let () =
  case "init_params" (fun () ->
      let virt_vals = run_param_init ~tag:"virt" ~virtual_parent:true in
      let mat_vals = run_param_init ~tag:"mat" ~virtual_parent:false in
      let min = out_dim * in_dim in
      p_all2 ~min "init_params: virtual-parent slice matches materialized reference" virt_vals
        mat_vals ~f:Float.equal;
      p_all2 ~min "init_params: virtual-parent slice matches row-0 formula" virt_vals
        (expected_row ~offset:0. 0) ~f:Float.equal)

(* 5. Deferred virtual parent: Routine 1 defers [parent] via [Context.compile], Routine 2 slices it
   via [Train.to_routine] (bare [Fetch.Slice] with no parent write in Routine 2). *)
let () =
  case "deferred virtual parent" (fun () ->
      Tensor.unsafe_reinitialize ();
      let batch_n, bindings = IDX.get_static_symbol ~static_range:batches IDX.empty in
      let data = make_data "svp_defer_data" in
      let%op parent = (data *. 2) + 3 in
      let base = Context.auto () in
      Exn.protect
        ~finally:(fun () -> Context.release base)
        ~f:(fun () ->
          let ctx1, defer_routine =
            Context.compile
              ~requests:[ (parent.Tensor.value, Require_virtual) ]
              ~name:"svp_defer_parent" base
              (Tensor.consume_forward_code parent)
              IDX.empty
          in
          let ctx1 = Context.run ctx1 defer_routine in
          Exn.protect
            ~finally:(fun () -> Context.release ctx1)
            ~f:(fun () ->
              let%op out = (parent @| batch_n) + 1 in
              let ctx2, slice_routine =
                Train.to_routine ctx1 bindings (named_forward "svp_defer_slice" out)
              in
              Exn.protect
                ~finally:(fun () -> Context.release ctx2)
                ~f:(fun () ->
                  p "deferred virtual parent: stays virtual across the slicing routine"
                    (Tn.Placements.known_virtual (Context.placements ctx2) parent.Tensor.value);
                  let row_len = out_dim * in_dim in
                  let defer_rows =
                    List.init batches ~f:(fun b ->
                        IDX.find_exn slice_routine.Context.bindings batch_n := b;
                        Train.run ctx2 slice_routine;
                        Context.get_values ctx2 out.Tensor.value)
                  in
                  p_all ~min:batches "deferred virtual parent: all batch rows have expected length"
                    defer_rows ~f:(fun r -> Array.length r = row_len);
                  p_all2 ~min:(batches * row_len)
                    "deferred virtual parent: sliced values match exact formula across batches"
                    (Array.concat defer_rows)
                    (Array.concat (List.init batches ~f:(expected_row ~offset:1.)))
                    ~f:Float.equal))))

(* 6. gh-ocannl-2955: Materialized copying slice under a parent of another precision ([single]
   parent, [half] slice -- all values are integers <= 649, exact in IEEE-754 half). Precision
   mismatch forces copy-lowering even with a materialized parent; direct readback succeeds as
   [Stored] across every batch index while host writes and absent-context reads stay refused. *)
let () =
  case "precision-converting slice" (fun () ->
      Tensor.unsafe_reinitialize ();
      let batch_n, bindings = IDX.get_static_symbol ~static_range:batches IDX.empty in
      let data = make_data "svp_prec_data" in
      let%op parent = (data *. 2) + 3 in
      let sliced = NTDSL.slice batch_n ~label:[ "svp_prec_slice" ] parent () in
      Tn.update_prec sliced.Tensor.value Ir.Ops.half;
      let base = Context.auto () in
      Exn.protect
        ~finally:(fun () -> Context.release base)
        ~f:(fun () ->
          let ctx, routine =
            Train.to_routine base bindings (named_forward "svp_prec_slice" sliced)
          in
          Exn.protect
            ~finally:(fun () -> Context.release ctx)
            ~f:(fun () ->
              p "precision-converting slice: is_slice holds while is_alias stays false"
                (Tn.is_slice sliced.Tensor.value
                && not (Option.is_some (Context.slice_alias ctx sliced.Tensor.value)));
              p "precision-converting slice: owns a context buffer"
                (Context.mem ctx sliced.Tensor.value);
              p "precision-converting slice: observability is Stored"
                (is_stored (Context.observability ctx sliced.Tensor.value));
              p "precision-converting slice: absent from base context still reports Slice_view"
                (is_slice_view_of ~parent:parent.Tensor.value
                   (Context.observability base sliced.Tensor.value));
              p "precision-converting slice: host write stays refused as slice view"
                (refuses_as_slice_view (fun () ->
                     Context.set_values ctx sliced.Tensor.value
                       (Array.create ~len:(out_dim * in_dim) 0.)));
              let row_len = out_dim * in_dim in
              let rows =
                List.init batches ~f:(fun b ->
                    set_binding_if_present routine batch_n b;
                    Train.run ctx routine;
                    Context.get_values ctx sliced.Tensor.value)
              in
              p_all ~min:batches "precision-converting slice: all batch rows have expected length"
                rows ~f:(fun r -> Array.length r = row_len);
              p_all2 ~min:(batches * row_len)
                "precision-converting slice: values match exact formula" (Array.concat rows)
                (Array.concat (List.init batches ~f:(expected_row ~offset:0.)))
                ~f:Float.equal)))

(* Only the prefix decides the parent's storage. The two descendants compile identical slice code,
   then retain it while the other descendant runs. *)
let siblings ~copy_first =
  Tensor.unsafe_reinitialize ();
  let tag = if copy_first then "copy_first" else "view_first" in
  let label claim = tag ^ " " ^ claim in
  let idx, bindings = IDX.get_static_symbol ~static_range:batches IDX.empty in
  let data = make_data "shared_data" in
  let%op parent = (data *. 2) + 3 in
  let prefix = Tensor.consume_forward_code parent in
  let%op view = parent @| idx in
  let%op out = view + 1 in
  let program =
    Tensor.consume_forward_code out
    |> Ir.Assignments.with_requests [ (view.Tensor.value, Observe); (out.Tensor.value, Observe) ]
  in
  let%op later = view + 2 in
  let reader =
    Tensor.consume_forward_code later
    |> Ir.Assignments.with_requests [ (later.Tensor.value, Observe) ]
  in
  let%cd writer = view =: !.99. in
  let root = Context.auto () in
  let parent = parent.Tensor.value and slice = view.Tensor.value in
  let compile ctx name program bindings =
    Context.compile ~name:("svp_" ^ tag ^ "_" ^ name) ctx program bindings
  in
  let prepare decide name =
    let ctx = decide root [ parent ] in
    let ctx, r = compile ctx ("parent_" ^ name) prefix IDX.empty in
    Context.run ctx r
  in
  let materialized = prepare Context.decide_materialized "device" in
  let deferred = prepare Context.decide_inline "virtual" in
  p
    (label "prefixes store and defer the same parent")
    (Context.mem materialized parent
    && Context.inherits_computation deferred parent
    && Tn.Placements.known_virtual (Context.placements deferred) parent);
  let lower ctx name =
    let ctx = Context.decide_materialized ctx [ slice; out.Tensor.value; later.Tensor.value ] in
    let ctx, r = compile ctx name program bindings in
    let ctx, follow = compile ctx (name ^ "_reader") reader bindings in
    (ctx, r, follow)
  in
  let ((a, _, _) as alias), ((b, _, _) as copy) =
    if copy_first then
      let copy = lower deferred "copy" in
      (lower materialized "alias", copy)
    else
      let alias = lower materialized "alias" in
      (alias, lower deferred "copy")
  in
  p
    (label "slice resolution leaves the shared parent undeclared")
    (Tn.equal_kind (Tn.kind parent) Computed && Option.is_none (Tn.declared_mode parent));
  p
    (label "only the view inherits the parent and batch index")
    (Option.exists (Context.slice_alias a slice) ~f:(fun (p, i) ->
         Tn.equal p parent && Ir.Indexing.equal_static_symbol i idx)
    && Option.is_none (Context.slice_alias b slice));
  p
    (label "only the copy has its own readable buffer")
    ((not (Context.mem a slice))
    && is_slice_view_of ~parent (Context.observability a slice)
    && Context.mem b slice
    && is_stored (Context.observability b slice));
  let run (ctx, r, follow) row =
    set_binding_if_present r idx row;
    set_binding_if_present follow idx row;
    let ctx = Context.run ctx r in
    let ctx = Context.run ctx follow in
    let matches tn offset =
      Array.equal Float.equal (Context.get_values ctx tn) (expected_row ~offset row)
    in
    matches out.Tensor.value 1. && matches later.Tensor.value 2.
    && ((not (Context.mem ctx slice)) || matches slice 0.)
  in
  p_all ~min:batches (label "interleaved consumer and later reader select every row")
    (List.init batches ~f:Fn.id) ~f:(fun row -> run alias row && run copy row);
  let detached f =
    match f () with
    | exception Utils.User_error msg ->
        String.is_substring msg ~substring:"view" && String.is_substring msg ~substring:"parent"
    | _ -> false
  in
  p
    (label "a device copy cannot write a detached buffer for the view")
    (detached (fun () -> Context.copy ~src:b ~dst:a slice));
  let staged = Context.lower ~name:("svp_" ^ tag ^ "_before_copy") materialized program bindings in
  let seeded = Context.copy ~src:b ~dst:materialized slice in
  p
    (label "a device copy into a fresh sibling supplies its own readable slice")
    (Context.mem seeded slice
    && Array.equal Float.equal (Context.get_values seeded slice)
         (expected_row ~offset:0. (batches - 1)));
  p
    (label "a later alias cannot detach a copied buffer")
    (detached (fun () -> compile seeded "detach" program bindings));
  p
    (label "re-admission sees the buffer copied since lowering")
    (detached (fun () -> Context.compile_lowered seeded staged));
  let refused ctx name comp fragment =
    match compile ctx name comp bindings with
    | _ -> false
    | exception Utils.User_error msg ->
        String.is_substring msg ~substring:"view" && String.is_substring msg ~substring:fragment
  in
  p (label "the copy cannot be overwritten") (refused b "copy_write" writer "fetch");
  p
    (label "a sibling cannot read an unfetched slice")
    (refused materialized "orphan_read" reader "parent");
  p
    (label "a sibling cannot write an unfetched slice")
    (refused materialized "orphan_write" writer "parent");
  p
    (label "a placement alone supplies no slice")
    (refused (Context.decide_materialized materialized [ slice ]) "orphan_decided" reader "parent");
  let ctx, w = compile a "view_write" (Asgns.with_requests [ (parent, Observe) ] writer) bindings in
  set_binding_if_present w idx 1;
  let ctx = Context.run ctx w in
  p_all2
    ~min:(batches * out_dim * in_dim)
    (label "the view writes only the selected row")
    (Context.get_values ctx parent)
    (Array.concat
       (List.init batches ~f:(fun row ->
            if row = 1 then Array.create ~len:(out_dim * in_dim) 99.
            else expected_row ~offset:0. row)))
    ~f:Float.equal

let () =
  case "view first" (fun () -> siblings ~copy_first:false);
  case "copy first" (fun () -> siblings ~copy_first:true)

(* A view fetch alone has no raw reader. Its storage requirement must still enter the source key and
   survive the link for a later consumer. *)
let () =
  case "unread view" (fun () ->
      Tensor.unsafe_reinitialize ();
      let idx, bindings = IDX.get_static_symbol ~static_range:batches IDX.empty in
      let data = make_data "unread_data" in
      let%op parent = (data *. 2) + 3 in
      let producer = Tensor.consume_forward_code parent in
      let%op view = parent @| idx in
      let fetch = Tensor.consume_forward_code view in
      let%op after = view + 1 in
      let reader = Train.forward after in
      let%cd writer = view =: !.99. in
      let root = Context.auto () in
      let tn = parent.Tensor.value in
      let module SC = Ir.Schedule_cache in
      let opt =
        Context.lowered_for_decisions ~name:"svp_problem" root
          (Asgns.sequence [ producer; fetch ])
          bindings
      in
      (* Keep the entire source, including any empty blocks left by the unread fetch, identical.
         Vary only the input to the source key, as if storage came from the lineage instead. *)
      let source ctx opt =
        SC.digest (SC.canonicalize_source ~lineage:(Context.placements ctx) opt)
      in
      let control =
        { opt with optimize_ctx = { opt.optimize_ctx with placements = Context.placements root } }
      in
      let key = source root opt in
      p "the unread view pins the parent in the source key"
        (String.equal key (source (Context.decide_materialized root [ tn ]) control)
        && not (String.equal key (source root control)));
      let lowering = Context.lower ~name:"svp_fetch_only" root fetch bindings in
      let ctx, _ = Context.link (Context.compile_lowered root lowering) in
      p "an unread view commits backing storage without allocating it"
        ((not (Context.mem ctx tn))
        &&
        match Tn.Placements.peek (Context.placements ctx) tn with
        | Some On_device -> true
        | _ -> false);
      p "the reader requires its missing parent"
        (match Context.compile ~name:"svp_missing_parent" ctx reader bindings with
        | exception Utils.User_error msg ->
            String.is_substring msg ~substring:"lacks node"
            && String.is_substring msg ~substring:"parent"
        | _ -> false);
      let ctx, r = Context.compile ~name:"svp_late_parent" ctx producer IDX.empty in
      let ctx = Context.run ctx r in
      let ctx, r = Context.compile ~name:"svp_late_read" ctx reader bindings in
      set_binding_if_present r idx 1;
      let ctx = Context.run ctx r in
      p_all2 ~min:(out_dim * in_dim) "a later producer supplies the inherited view"
        (Context.get_values ctx after.Tensor.value)
        (expected_row ~offset:1. 1) ~f:Float.equal;
      (* The as-written seam must use the record's storage even when a fresh resolution would choose
         a copy. *)
      let program = Asgns.sequence [ producer; fetch; writer ] in
      let staged = Context.lower ~name:"svp_staged_write" root program bindings in
      let program = Asgns.with_requests [ (tn, Require_virtual) ] program in
      p "fresh admission would refuse the write through a copy"
        (match Context.lower ~name:"svp_fresh_write" root program bindings with
        | exception Utils.User_error msg -> String.is_substring msg ~substring:"fetch"
        | _ -> false);
      let as_written =
        Context.lowering_as_written ~name:"svp_as_written" ~program ~bindings
          (Context.lowered staged)
      in
      let child, _ = Context.link (Context.compile_lowered root as_written) in
      p "as-written admission keeps the lowering's original redirect"
        (Option.is_some (Context.slice_alias child view.Tensor.value)))

(* Slice request isolation and backing-storage redirection (ahrefs/ocannl#1000 Slice 9): 1.
   Raw-compiled parent sealed Virtual passes through Train.to_routine on a slice using copy
   fallback, leaves parent Virtual, guesses no parent Materialize, and slice reads Stored. 2. Parent
   requested Inline or Require_virtual, or either side seeded Local, forces copy fallback; a
   data-backed view writer becoming a copy is still refused. 3. Confirmed alias view redirects
   Observe/Materialize to backing parent, authorizing readback of the backing parent without
   allocating a slice buffer. *)
let () =
  case "slice request isolation and redirection" (fun () ->
      Tensor.unsafe_reinitialize ();
      let idx, bindings = IDX.get_static_symbol ~static_range:batches IDX.empty in
      let data = make_data "sri_data" in
      let%op parent = (data *. 2) + 3 in
      let%op consumed = parent + 10 in
      let%op slice = parent @| idx in
      let prod_comp = Tensor.consume_forward_code consumed in
      let slice_comp = Tensor.consume_forward_code slice in
      let slice_comp =
        { slice_comp with asgns = Asgns.Block_comment ("sri_slice", slice_comp.asgns) }
      in
      (* The raw producer leaves the parent free to inline. *)
      let ctx, prod_r =
        Context.compile ~name:"sri_raw_prod" (Context.auto ()) prod_comp IDX.empty
          ~requests:[ (consumed.Tensor.value, Tn.Materialize); (consumed.Tensor.value, Tn.Observe) ]
      in
      let ctx = Context.run ctx prod_r in
      p "raw-compiled parent seals Virtual without an explicit request"
        (Tn.Placements.known_virtual (Context.placements ctx) parent.Tensor.value);
      let ctx, slice_r = Train.to_routine ctx bindings slice_comp in
      set_binding_if_present slice_r idx 2;
      let ctx = Context.run ctx slice_r in
      p "Train.to_routine slice over Virtual parent takes copy fallback and leaves parent Virtual"
        (Option.is_none (Context.slice_alias ctx slice.Tensor.value)
        && Context.mem ctx slice.Tensor.value
        && Tn.Placements.known_virtual (Context.placements ctx) parent.Tensor.value
        && not (Context.mem ctx parent.Tensor.value));
      p "copying slice reads Stored with exact values"
        ((match Context.observability ctx slice.Tensor.value with
           | Context.Stored -> true
           | _ -> false)
        && Array.equal Float.equal
             (Context.get_values ctx slice.Tensor.value)
             (expected_row ~offset:0. 2));
      (* 2. Parent requested Inline or Require_virtual, or either side seeded Local, forces copy
         fallback, and writer is refused. *)
      let check_copies ~tag ask =
        Tensor.unsafe_reinitialize ();
        let idx, bindings = IDX.get_static_symbol ~static_range:batches IDX.empty in
        let data = make_data ("sri_" ^ tag ^ "_data") in
        let%op parent = (data *. 2) + 3 in
        let%op view = parent @| idx in
        let%op out = view + 1 in
        let fwd =
          ask ~parent:parent.Tensor.value ~view:view.Tensor.value (Tensor.consume_forward_code out)
        in
        let ctx, r =
          Context.compile
            ~name:("sri_" ^ tag ^ "_copy")
            (Context.auto ()) fwd bindings
            ~requests:[ (out.Tensor.value, Tn.Materialize); (out.Tensor.value, Tn.Observe) ]
        in
        set_binding_if_present r idx 1;
        let ctx = Context.run ctx r in
        p
          (tag ^ ": request forces copy fallback with exact output")
          (Option.is_none (Context.slice_alias ctx view.Tensor.value)
          && Array.equal Float.equal
               (Context.get_values ctx out.Tensor.value)
               (expected_row ~offset:1. 1)
          && not (Context.mem ctx parent.Tensor.value));
        let%cd writer = view =: !.99. in
        let write_prog = Asgns.sequence [ fwd; writer ] in
        p
          (tag ^ ": writing through a view forced to copy is refused")
          (match
             Context.compile
               ~name:("sri_" ^ tag ^ "_write_refuse")
               (Context.auto ()) write_prog bindings
           with
          | _ -> false
          | exception Utils.User_error msg -> String.is_substring msg ~substring:"fetch")
      in
      let request req ~parent ~view:_ = Asgns.with_requests [ (parent, req) ] in
      check_copies ~tag:"parent_inline" (request Tn.Inline);
      check_copies ~tag:"parent_req_virtual" (request Tn.Require_virtual);
      (* Aliasing would lose either seed (gh-ocannl-3222). *)
      let local tn =
        Asgns.For_tests.with_seed_proposals [ (tn, `Local, Tn.Site "3222:test-setup") ]
      in
      check_copies ~tag:"parent_seeded_local" (fun ~parent ~view:_ -> local parent);
      check_copies ~tag:"view_seeded_local" (fun ~parent:_ ~view -> local view);
      (* 3. Confirmed alias view redirects Observe/Materialize to ultimate backing parent. *)
      Tensor.unsafe_reinitialize ();
      let idx, bindings = IDX.get_static_symbol ~static_range:batches IDX.empty in
      let data = make_data "sri_redir_data" in
      let%op parent = (data *. 2) + 3 in
      let%op view = parent @| idx in
      let fwd = Train.forward view in
      let ctx, r = Context.compile ~name:"sri_redir" (Context.auto ()) fwd bindings in
      set_binding_if_present r idx 0;
      let ctx = Context.run ctx r in
      p "confirmed view redirects Train.forward's Materialize+Observe to backing parent"
        (Option.is_some (Context.slice_alias ctx view.Tensor.value)
        && (not (Context.mem ctx view.Tensor.value))
        && Context.mem ctx parent.Tensor.value);
      p "redirected Observe authorizes readback of backing parent while view stays Slice_view"
        ((match Context.observability ctx view.Tensor.value with
           | Context.Slice_view ptn -> Tn.equal ptn parent.Tensor.value
           | _ -> false)
        && (match Context.observability ctx parent.Tensor.value with
          | Context.Stored -> true
          | _ -> false)
        && Array.equal Float.equal
             (Context.get_values ctx parent.Tensor.value)
             (Array.concat (List.init batches ~f:(expected_row ~offset:0.)))))
