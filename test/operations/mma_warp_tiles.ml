(* gh-ocannl-3107: tensorized matmul sketches whose block several warps divide.

   One GEMM with a companion nest behind it: [z = x * w], then [y = relu (z + bias)], [z] stored.
   The menu's two-warp leaves are read off the family's own seed list, at a stand-in matrix unit, so
   the structural claims hold on every host: a warp owns consecutive rows of the block, of both
   staged tiles and of the accumulator fragment. Two controls are refused: two warps on one share of
   A, and a pad-masked accumulator, whose scratch tile the warps would share -- which is why the
   menu refutes padded outputs.

   Where the device has a tile for the operands, every such leaf runs, companion included, and owes
   the reference bitwise: the operands are positive multiples of 1/4, for which
   [Ll_test.exact_partials] holds. *)

(* cc-fp-contract: exact-operands -- Ll_test.exact_partials derives the reduction's exactness from
   the operands, and the bias adds an integer *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
module LL = Ir.Low_level
module Sched = Ir.Schedule
module Idx = Ir.Indexing
open Verdict.Claims

let backend_name = String.lowercase (Utils.get_global_arg ~arg_name:"backend" ~default:"")
let is_gpu = Ir.Backend_intf.binds_hardware_grid (Context.backend_facts_of_name backend_name)
let is_metal = String.is_substring backend_name ~substring:"metal"
let accum_prec = Ll_test.backend_accum_prec

let k = 64
and n = 64

(* No structure a wrong share, row or reduction step could hide behind. *)
let pick salt a b = (((a * 37) + (b * 101) + (a * b * 13) + salt) * 7919 / 64 % 4) + 1
let xf idcs = Float.of_int (pick 3 idcs.(0) idcs.(1)) /. 4.
let wf idcs = Float.of_int (pick 11 idcs.(0) idcs.(1)) /. 4.
let bias_at j = Float.of_int ((j % 5) - 26)

let head ~prec ~rows ~tag =
  let x = NTDSL.init ~l:(tag ^ "_x") ~prec ~o:[ rows; k ] ~f:xf () in
  let w = NTDSL.init ~l:(tag ^ "_w") ~prec ~o:[ k; n ] ~f:wf () in
  let b = NTDSL.init ~l:(tag ^ "_b") ~prec ~o:[ n ] ~f:(fun i -> bias_at i.(0)) () in
  let%op z = x +* "ik;kj=>ij" w in
  let%op y = relu (z + b) in
  List.iter [ z; y ] ~f:(fun t -> Ir.Tnode.update_prec t.Tensor.value prec);
  let comp =
    Train.forward y
    |> Ir.Assignments.with_requests
         [ (z.Tensor.value, Ir.Tnode.Materialize); (z.Tensor.value, Observe) ]
  in
  let comp = { comp with asgns = Ir.Assignments.Block_comment (tag, comp.asgns) } in
  (comp, x, w, z, y)

let seeds ~limits opt = Autotune.sketch_seed_params ~is_gpu:true ~is_cpu:false ~limits opt
let several (p : Autotune.sketch_params) = p.sk_warps > 1
let geometry (p : Autotune.sketch_params) = (p.sk_bm, p.sk_bk, p.sk_warps)
let label = Autotune.sketch_params_label
let schedule p opt = Sched.or_raise_transform (Autotune.sketch_schedule ~accum_prec ~p opt)

(* The renderer's own gate, asked on every host under a GPU's binding facts: [None] where the code
   is well-formed and no two threads store one shared cell, [Some race] otherwise; another violation
   raises. *)
let race (post : LL.optimized) = Ll_test.cuda_like_binding_race ~name:"mwt" post

(* The coefficient of [sym] in [idx]. *)
let coeff sym idx =
  match Idx.terms_of_index idx with
  | Idx.Terms (terms, _) ->
      List.sum (module Int) terms ~f:(fun (c, s) -> if Idx.equal_symbol s sym then c else 0)
  | Idx.Flattened | Idx.Concatenated -> 0

let structure () =
  let limits = Ll_test.f32_mma_limits in
  let lowered ~rows ~tag =
    let comp, x, w, _, _ = head ~prec:Ir.Ops.single ~rows ~tag in
    (Ll_test.captured_lowering ~name:tag comp, x, w)
  in
  let opt, x, w = lowered ~rows:128 ~tag:"mwt" in
  let menu = seeds ~limits opt in
  let tiles = List.filter menu ~f:several in
  p "the menu's multi-warp tiles are the measured ones"
    ([%equal: (int * int * int) list] (List.map tiles ~f:geometry)
       [ (64, 32, 2); (64, 16, 2); (32, 32, 2) ]);
  p_all "each is a plain staged tile" tiles ~f:(fun q ->
      q.sk_bk > 0 && (not q.sk_epilogue) && q.sk_depth = 1 && Option.is_none q.sk_swizzle);
  let fused = List.filter menu ~f:(fun q -> q.sk_mma && q.sk_epilogue) in
  p_exists "the fused flavor is seeded here too" fused ~f:(fun _ -> true);
  p_none "no fused seed asks for several warps" fused ~f:several;
  p_none "no untuned choice may take one" tiles ~f:(fun q ->
      Autotune.model_admits ~seeding:(Some ()) q || Autotune.model_admits ~seeding:None q);
  let posts = List.map tiles ~f:(fun q -> (q, Sched.apply (schedule q opt) opt)) in
  p_all "every one passes the renderer's thread-separation gate, companion nest included" posts
    ~f:(fun (q, post) ->
      Option.iter (race post) ~f:(Stdio.eprintf "%s: %s\n" (label q));
      Option.is_none (race post));
  p_all "a workgroup launches 32 lanes of every warp" posts ~f:(fun (q, post) ->
      Array.equal Int.equal (LL.launch_dims post.LL.llc).LL.block [| 32; q.sk_warps; 1 |]);
  (* Indexed by, not copied from every lane: half the lanes sit out the copy of a 16-deep A. *)
  p_all "the stores into both staged tiles are indexed by the warp and by the lane" posts
    ~f:(fun (_, post) ->
      match Ll_test.tile_store_partitions ~tiles:post.LL.workgroup_shared post.LL.llc with
      | [ _; _ ] as stores -> List.for_all stores ~f:(fun (loops, named) -> loops = 2 && named)
      | _ -> false);
  (* The share of a warp: [axis] of the staged reads of [source] advances by it per warp. *)
  let share_of (post : LL.optimized) source ~axis =
    let warps =
      List.filter_map (LL.hardware_axes post.LL.llc) ~f:(fun a ->
          Option.some_if (Poly.equal a.LL.ha_kind `Workgroup && a.LL.ha_slot = 1) a.LL.ha_index)
    in
    LL.affine_accesses post.LL.llc
    |> List.filter_map ~f:(fun (a : Ir.Tnode.t Ir.Affine.access) ->
        if (not a.a_write) && (not a.a_whole) && Ir.Tnode.equal a.a_tn source then
          let idx = Idx.Index_vec.get a.a_map axis in
          Some (List.sum (module Int) warps ~f:(fun s -> coeff s idx))
        else None)
    |> List.dedup_and_sort ~compare:Int.compare
  in
  p_all "a warp copies consecutive rows of A, its share of the block's" posts ~f:(fun (q, post) ->
      List.equal Int.equal (share_of post x.Tensor.value ~axis:0) [ q.sk_bm / q.sk_warps ]);
  p_all "a warp copies consecutive reduction steps of B, its share of the block's" posts
    ~f:(fun (q, post) ->
      List.equal Int.equal (share_of post w.Tensor.value ~axis:0) [ q.sk_bk / q.sk_warps ]);
  p_all "the accumulator fragment is one warp's share" posts ~f:(fun (q, post) ->
      match Set.to_list post.LL.simdgroup_fragments with
      | [ f ] ->
          Array.equal Int.equal (Ir.Tnode.dims_without_padding f)
            [| q.sk_bm / q.sk_warps; q.sk_bn |]
      | _ -> false);
  (* Controls. *)
  p_all "control: with every warp on the first share, the gate finds the race" tiles ~f:(fun q ->
      let split_warps = function
        | Sched.Split { outer = LL.Workgroup; inner = LL.Serial; outer_index; _ } ->
            Some outer_index
        | _ -> None
      in
      let ops = schedule q opt in
      let stages, tensorize =
        List.partition_tf ops ~f:(function Sched.Tensorize _ -> false | _ -> true)
      in
      let staged = Sched.apply stages opt in
      let warps = List.filter_map ops ~f:split_warps in
      let llc =
        LL.map_indices staged.LL.llc ~fidx:(fun idx ->
            List.fold warps ~init:idx ~f:(fun idx s ->
                Idx.subst_symbol s ~by:(Idx.affine ~symbols:[] ~offset:0) idx))
      in
      let post = Sched.apply tensorize { staged with llc } in
      Option.iter (race post) ~f:(Stdio.eprintf "same share %s: %s\n" (label q));
      List.length warps > 0 && Option.is_some (race post));
  (* What a cooperative [Stage] owes when the caller hands it other tile loops, or another program,
     than the sketch does: one stage alone, on the first tile's schedule. *)
  let stage_alone ?(program = opt) (source : Tensor.t) tile_loops =
    let rec upto = function
      | [] -> []
      | Sched.Stage s :: _ when Ir.Tnode.equal s.source source.Tensor.value ->
          [ Sched.Stage { s with tile_loops = tile_loops s.tile_loops } ]
      | Sched.Stage _ :: rest -> upto rest
      | op :: rest -> op :: upto rest
    in
    Sched.apply (upto (schedule (List.hd_exn tiles) opt)) program
  in
  p "a warp loop that moves the staged slice must be a tile loop"
    (match stage_alone x List.tl_exn with
    | _ -> false
    | exception Invalid_argument why ->
        String.is_substring why ~substring:"moves the staged slice from one thread to another");
  (* The same program over a static slice: A's reduction index offset by a symbol no loop binds. *)
  let k_of_a =
    List.find_map_exn (LL.affine_accesses opt.LL.llc) ~f:(fun (a : Ir.Tnode.t Ir.Affine.access) ->
        if a.a_write || not (Ir.Tnode.equal a.a_tn x.Tensor.value) then None
        else match Idx.Index_vec.get a.a_map 1 with Idx.Iterator s -> Some s | _ -> None)
  in
  let slice, _ = Idx.get_static_symbol Idx.Empty in
  let sliced =
    LL.map_indices opt.LL.llc
      ~fidx:
        (Idx.subst_symbol k_of_a
           ~by:(Idx.affine ~symbols:[ (1, k_of_a); (1, slice.Idx.static_symbol) ] ~offset:0))
  in
  p "a static index of the staged slice is no thread's"
    (match stage_alone ~program:{ opt with llc = sliced } x Fn.id with
    | post -> Set.length post.LL.workgroup_shared = 1
    | exception Invalid_argument why ->
        Stdio.eprintf "static slice: %s\n" why;
        false);
  let warp_only = stage_alone x (fun loops -> [ List.hd_exn loops ]) in
  let stores = ref 0 and lane0_stores = ref 0 in
  let count into =
    Ll_test.walk ~on_stmt:(function
      | LL.Set { tn; _ } when Set.mem warp_only.LL.workgroup_shared tn -> Int.incr into
      | _ -> ())
  in
  count stores warp_only.LL.llc;
  Ll_test.walk warp_only.LL.llc ~on_stmt:(function
    | LL.If
        {
          cond =
            LL.Binop (Ir.Ops.Cmpeq, (LL.Embed_index (Idx.Iterator lane), _), (LL.Constant 0., _)), _;
          body;
        }
      when List.exists (LL.hardware_axes warp_only.LL.llc) ~f:(fun a ->
               Idx.equal_symbol a.LL.ha_index lane && a.LL.ha_slot = 0 && a.LL.ha_extent = 32) ->
        count lane0_stores body
    | _ -> ());
  p "with only a warp loop to copy along, one lane of each warp copies"
    (!stores = 1 && !lane0_stores = 1);
  (* B's cells made to depend on k and j through their sum alone. *)
  let j_of_b =
    List.find_map_exn (LL.affine_accesses opt.LL.llc) ~f:(fun (a : Ir.Tnode.t Ir.Affine.access) ->
        if a.a_write || not (Ir.Tnode.equal a.a_tn w.Tensor.value) then None
        else match Idx.Index_vec.get a.a_map 1 with Idx.Iterator s -> Some s | _ -> None)
  in
  let b_partitions llc =
    let post = stage_alone ~program:{ opt with llc } w Fn.id in
    Ll_test.tile_store_partitions ~tiles:post.LL.workgroup_shared post.LL.llc
  in
  let is_partitions = List.equal (fun (l, a) (m, b) -> l = m && Bool.equal a b) in
  p "the warps divide a copy whose iterations store distinct cells, and only such a copy"
    (is_partitions (b_partitions opt.LL.llc) [ (2, true) ]
    && is_partitions
         (b_partitions
            (LL.map_indices opt.LL.llc
               ~fidx:
                 (Idx.subst_symbol k_of_a
                    ~by:(Idx.affine ~symbols:[ (1, k_of_a); (1, j_of_b) ] ~offset:0))
            |> LL.map_indices ~fidx:(function
              | Idx.Iterator s when Idx.equal_symbol s j_of_b -> Idx.Fixed_idx 0
              | i -> i)))
         [ (2, false) ]);
  let odd, _, _ = lowered ~rows:120 ~tag:"mwt_odd" in
  p_empty "an output whose rows the block pads gets no multi-warp tile" ~over:(seeds ~limits odd)
    (List.filter (seeds ~limits odd) ~f:several);
  p_all "control: applied there by hand, every one races" tiles ~f:(fun q ->
      let found = race (Sched.apply (schedule q odd) odd) in
      Option.iter found ~f:(Stdio.eprintf "padded %s: %s\n" (label q));
      Option.is_some found);
  p_all "control: with a fused tail, [Fuse_epilogue] refuses every one" tiles ~f:(fun q ->
      match Sched.apply (schedule { q with sk_epilogue = true } opt) opt with
      | _ -> false
      | exception Invalid_argument why ->
          Stdio.eprintf "fused %s: %s\n" (label q) why;
          String.is_prefix why ~prefix:"Schedule.Fuse_epilogue: ")

(* A logged run seeds no tensorized tile, whatever the matrix unit. *)
let () =
  let saved = Utils.settings.debug_log_from_routines in
  Exn.protect
    ~finally:(fun () -> Utils.settings.debug_log_from_routines <- saved)
    ~f:(fun () ->
      Utils.settings.debug_log_from_routines <- false;
      structure ())

(* === Executed === *)

let () =
  let prec = if is_metal then Ir.Ops.single else Ir.Ops.half in
  let rows = 128 in
  let comp, x, w, z, y = head ~prec ~rows ~tag:"mwt_run" in
  let limits = Context.hardware_limits (Context.auto ()) in
  let when_, aggregation =
    match
      Ll_test.tensorized_matmul_capability ~is_gpu ~is_cpu:false ~limits ~a:x.Tensor.value
        ~b:w.Tensor.value ~d:z.Tensor.value
    with
    | `Advertised -> (true, `Backend)
    | `Withheld aggregation -> (false, aggregation)
  in
  let leg = Verdict.leg ~when_ ~aggregation ~on:backend_name () in
  let x_at = Ll_test.operand ~b:[] ~o:[ rows; k ] ~i:[] xf in
  let w_at = Ll_test.operand ~b:[] ~o:[ k; n ] ~i:[] wf in
  let products = Ll_test.matmul_products ~m:rows ~n ~k x_at w_at in
  p_all "premise: at the output's precision no order of summation rounds" products
    ~f:(Ll_test.exact_partials ~sig_bits:(Ir.Ops.significand_bits prec));
  let want_z = Array.of_list_map products ~f:(List.sum (module Float) ~f:Fn.id) in
  let want_y = Array.mapi want_z ~f:(fun c v -> Float.max 0. (v +. bias_at (c % n))) in
  (let ctx, routine = Context.compile ~name:"mwt_default" (Context.auto ()) comp Idx.Empty in
   let ctx = Context.run ctx routine in
   Exact_sums.check_sums "premise: the backend's own schedule computes the host sums" products
     (Exact_sums.get_stored_values ctx z.Tensor.value));
  p_exists "premise: the companion clips some cells" (Array.to_list want_y) ~f:(fun v ->
      Float.(v = 0.));
  p_exists "premise: and keeps some" (Array.to_list want_y) ~f:(fun v -> Float.(v > 0.));
  let results =
    lazy
      (let opt = Ll_test.captured_lowering ~name:"mwt_enum" comp in
       List.map
         (List.filter (seeds ~limits opt) ~f:several)
         ~f:(fun q ->
           let ctx, routine =
             Context.compile
               ~name:(Printf.sprintf "mwt_%dx%d" q.sk_bm q.sk_bk)
               ~lowered_transform:(fun o -> [ Sched.apply (schedule q o) o ])
               (Context.auto ()) comp Idx.Empty
           in
           let poison ctx (t : Tensor.t) =
             Context.set_values ctx t.Tensor.value
               (Array.init (rows * n)
                  ~f:(Ll_test.cycle_flat ~dims:[| rows; n |] ~modulus:13 ~offset:(-20.) ~stride:1.))
           in
           let ctx = Context.run (List.fold [ z; y ] ~init:ctx ~f:poison) routine in
           ( q,
             Exact_sums.get_stored_values ctx z.Tensor.value,
             Exact_sums.get_stored_values ctx y.Tensor.value,
             routine.Context.mma )))
  in
  let all name ~f = in_leg ~leg name (fun label -> p_all ~min:3 label (Lazy.force results) ~f) in
  let same_bits a b = Int64.equal (Int64.bits_of_float a) (Int64.bits_of_float b) in
  let same = Array.equal same_bits in
  all "every multi-warp tile renders the matrix unit, its accumulator held in registers"
    ~f:(fun (_, _, _, m) ->
      Ll_test.rendered_tensorized m
      && m.Ir.C_syntax.scalar_fallbacks = 0
      && m.Ir.C_syntax.fragment_scopes = 1);
  all "and computes the product bitwise" ~f:(fun (_, z, _, _) -> same z want_z);
  all "and the companion bitwise" ~f:(fun (_, _, y, _) -> same y want_y)
