(* gh-ocannl-2921, gh-ocannl-2955: [Train.set_virtual] on a tensor followed by [Train.to_routine]
   (or [Train.init_params]) on a [@|] slice of it compiles, lowers the slice to its own buffer, and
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
      let mk_node name =
        Int.incr next_id;
        Tn.create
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
      let vparent = mk_node "svp_struct_vparent" in
      let vview = mk_node "svp_struct_vview" in
      Train.set_virtual vparent;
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
      p "guess_materialized retains a non-virtual parent on a bare slice"
        (Set.equal (Asgns.guess_materialized mslice) (set [ mparent; mview ]));
      p "guess_materialized retains a non-virtual parent written earlier in a Seq"
        (Set.equal (Asgns.guess_materialized mseq) (set [ mparent; mview ])))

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
  if virtual_parent then Train.set_virtual parent.Tensor.value;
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
              (not (Tn.is_alias sliced.Tensor.value));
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
              (Tn.is_alias sliced.Tensor.value && Context.mem ctx1 parent.Tensor.value);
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
  if virtual_parent then Train.set_virtual parent.Tensor.value;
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
  if virtual_parent then Train.set_virtual parent.Tensor.value;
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
              ((not (Tn.is_alias param.Tensor.value)) && Context.mem ctx1 param.Tensor.value);
            p "init_params: virtual-parent slice observability is Stored" (is_stored param_obs);
            Context.get_values ctx1 param.Tensor.value)
          else (
            p "init_params: materialized-parent slice aliases its parent"
              (Tn.is_alias param.Tensor.value);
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
      Train.set_virtual parent.Tensor.value;
      let base = Context.auto () in
      Exn.protect
        ~finally:(fun () -> Context.release base)
        ~f:(fun () ->
          let ctx1, defer_routine =
            Context.compile ~name:"svp_defer_parent" base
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
                (Tn.is_slice sliced.Tensor.value && not (Tn.is_alias sliced.Tensor.value));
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
