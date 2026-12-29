(* gh-ocannl-505: the Winograd F(2x2, 3x3) convolution rewrite ([Ir.Winograd]), a member of the
   algebraic-rewrite tier over raw lowered code. A 3x3 stride-1 conv's accumulation nest becomes a
   kernel transform and one tile nest, which takes each 2x2 output tile from the input transform
   through 16 per-position channel contractions to the inverse transform accumulated into the output
   (gh-ocannl-1548); an odd output extent keeps its last row and column in the direct form. The tile
   nest has two loop orders, the backend's choice ([Winograd.order]): the legs that compile a graph
   run the backend's own, the hand-built ones run both everywhere.

   Every executed leg compares the rewritten conv against the SAME conv in the direct form (the gate
   off), with the session reinitialized before each build so both mint the same nodes.

   Legs: 1. Exact parity on bounded integer fixtures, per shape: padded and valid convs, odd output
   extents (the remainder strips), a non-square image, two batch axes, a single tile, a batch of one
   (a fixed index, which [Autotune.detect_conv] refuses and this rewrite carries through), and two
   chained conv sites. The inputs lie in [-4, 4] and the kernel in [-3, 3], varying with every axis
   (batch, both spatial axes, channel; each kernel tap and both channels), so a transposed kernel, a
   shifted tile or a wrong sign changes some cell. Exactness is argued, not assumed: every
   coefficient of the transforms is dyadic, the kernel transform scales by at most 1/4, and every
   partial sum of either form is a multiple of 1/4 below 2^20 in magnitude (the second chained
   conv's inputs are the first's outputs, at most 9 * 5 * 12 = 540), so both forms compute their
   sums exactly in f32 and must agree BITWISE. Structurally per shape: with the gate off, the direct
   nest covers every output cell and [Autotune.detect_conv] reports the 3x3 stride-1 site (except at
   batch one, its documented singleton refusal); rewritten, the direct form covers only the
   remainder strips, no full conv site is left, and the statement contracting with the transformed
   kernel is the one writing the output. The pass is idempotent. 1b. Storage and parallelism, on a
   shape whose whole transformed input and products would not fit routine scratch: what the rewrite
   stores of them is independent of the batch and the image, never a device buffer, and the tile
   nest is launched in parallel, with the direct form's values. 2. Tolerance parity on non-dyadic
   inputs: two-sided per cell, at an explicitly looser tier than the conv sketches' reassociation
   (the transformed-domain arithmetic rounds differently, not just in another order); the digits go
   to stderr. 3. The kernel transform is recomputed every call: one compiled routine, run, the
   kernel's values replaced through [Context.set_values], run again -- a transform computed once (or
   cached across calls) would serve the old kernel. 4. Training: a two-conv padded network's
   parameter gradients, gate on against gate off, within tolerance (the backward stays direct; the
   forward it reads is rewritten). 5. The tuned path: [Autotune.tune] over a rewritten conv times
   candidates, and the tuned routine is still rewritten and matches the direct form within
   tolerance. 6. Declines: 5x5, stride 2, dilation 2, a 3x1 window and an f16 conv keep their direct
   nest and mint nothing; on hand-built raw lowerings, a conv whose batch axis also reads the window
   symbol (not separable) is left alone, and an accumulation into a destination holding nonzero
   values keeps them (the rewrite accumulates, it does not overwrite). 7. The order is the target's:
   a host's for a backend-free lowering, and part of the code digest. *)

(* cc-fp-contract: exact-operands -- bounded integer fixtures with dyadic transforms, every sum
   exact in f32 *)

open Base
open Stdio
open Ocannl
open Ocannl.Nn_blocks.DSL_modules
open Verdict.Claims
module LL = Ir.Low_level
module Tn = Ir.Tnode
module Idx = Ir.Indexing
module Winograd = Ir.Winograd

let backend_name = String.lowercase (Utils.get_global_arg ~arg_name:"backend" ~default:"")

(* What a compile on the selected backend tells the rewrite tier. *)
let target =
  lazy
    (let ctx = Context.auto () in
     Comp_lowering.rewrite_target ~facts:(Context.backend_facts ctx)
       ~limits:(Context.hardware_limits ctx))

let orders = [ ("tile scratch", Winograd.Tile_scratch); ("registers", Winograd.Registers) ]

let named name (comp : Ir.Assignments.comp) : Ir.Assignments.comp =
  { comp with asgns = Ir.Assignments.Block_comment (name, comp.asgns) }

(* {1 Fixtures} *)

(* Bounded integers varying with every axis: [(sum_i w_i * idx_i) mod m - off]. *)
let ints ~weights ~m ~off idcs =
  Ll_test.weighted ~weights ~modulus:m ~offset:(Float.of_int (-off)) ~stride:1. idcs

(* Non-dyadic values in about [-0.7, 0.7]: [((sum_i w_i * idx_i) mod 11 - 4.9) / 7]. *)
let reals ~weights idcs =
  Ll_test.weighted ~weights ~modulus:11 ~offset:(-4.9) ~stride:(1. /. 7.) idcs

let image ~tag ~b ~h ~w ~ic ~f =
  let dims = Array.of_list (b @ [ h; w; ic ]) in
  let nd = Ir.Ndarray.init_array ~debug:(tag ^ "x") Ir.Ops.single ~dims ~padding:None ~f in
  NTDSL.reshape ~l:(tag ^ "x") ~b ~o:[ h; w; ic ] nd ()

let kernel ?(kh = 3) ?(kw = 3) ?(prec = Ir.Ops.single) ~tag ~ic ~oc ~f () =
  let nd =
    Ir.Ndarray.init_array ~debug:(tag ^ "k") prec ~dims:[| oc; kh; kw; ic |] ~padding:None ~f
  in
  NTDSL.reshape ~l:(tag ^ "k") ~i:[ kh; kw; ic ] ~o:[ oc ] nd ()

let spec ~padded ~stride ~dilation =
  let m = if padded then "=+" else "<+" in
  let d = if dilation = 1 then "" else Int.to_string dilation ^ "*" in
  Printf.sprintf
    "...| %d*oh%s%skh, %d*ow%s%skw, ..ic..; |kh, kw, ..ic.. -> ..oc.. => ...| oh, ow, ..oc.." stride
    m d stride m d

let conv ?(stride = 1) ?(dilation = 1) ~padded ~label x k =
  NTDSL.O.einsum ~label:[ label ] (spec ~padded ~stride ~dilation) x k

(* {1 Structure} *)

(* The output cells the DIRECT form computes: over every perfect nest whose [Set] writes [d] and
   reads [kern], the product of its loop extents divided by the reduction extents (window and
   channel), i.e. the cells it covers. *)
let direct_cells (llc : LL.t) ~(d : Tn.t) ~(kern : Tn.t) ~reduction =
  let reads_kern (sc : LL.scalar_t) =
    let found = ref false in
    Ll_test.walk_scalar sc ~on_scalar:(function
      | LL.Get (tn, _) when Tn.equal tn kern -> found := true
      | _ -> ());
    !found
  in
  let rec go extents (llc : LL.t) =
    match llc with
    | LL.Seq (a, b) -> go extents a + go extents b
    | LL.For_loop { from_; to_; body; _ } -> go ((to_ - from_ + 1) :: extents) body
    | LL.Set { tn; llsc; _ } when Tn.equal tn d && reads_kern llsc ->
        List.fold extents ~init:1 ~f:( * ) / reduction
    | _ -> 0
  in
  go [] llc

let written (llc : LL.t) =
  LL.affine_accesses llc
  |> List.filter_map ~f:(fun (a : Tn.t Ir.Affine.access) -> Option.some_if a.a_write a.a_tn)

let roles_written llc =
  List.filter_map (written llc) ~f:Winograd.minted_role |> List.dedup_and_sort ~compare:Poly.compare

(* The transforms the backend's order keeps in arrays; [Registers] holds a tile in scalar locals. *)
let array_roles () =
  List.dedup_and_sort ~compare:Poly.compare
    (match (Lazy.force target).Ir.Rewrites.winograd_order with
    | Winograd.Tile_scratch -> [ `Kernel; `Input; `Product ]
    | Winograd.Registers -> [ `Kernel ])

let has_role role tn = Option.equal Poly.equal (Winograd.minted_role tn) (Some role)

(* The top-level statements that contract with a transformed kernel, as the nodes each writes. *)
let contractions (llc : LL.t) =
  List.filter_map (LL.flat_lines [ llc ]) ~f:(fun stmt ->
      let reads_kernel =
        List.exists (LL.affine_accesses stmt) ~f:(fun (a : Tn.t Ir.Affine.access) ->
            (not a.a_write) && has_role `Kernel a.a_tn)
      in
      Option.some_if reads_kernel (written stmt))

(* A conv site [detect_conv] reports with a 3-wide window, stride 1 and dilation 1 on both axes:
   what the rewrite is meant to claim. *)
let eligible_conv llc =
  Option.filter (Autotune.detect_conv llc) ~f:(fun s ->
      List.length s.Autotune.c_axes = 2
      && List.for_all s.Autotune.c_axes ~f:(fun cx ->
          cx.Autotune.cx_nk = 3 && cx.cx_stride = 1 && cx.cx_dilation = 1))

let optimized_of ?(target = Lazy.force target) (t : Tensor.t) =
  let optim_ctx =
    LL.decide_search (LL.empty_optimize_ctx ())
      [ (t.Tensor.value, Ir.Tnode.Search_request.Materialize) ]
  in
  Ir.Assignments.lower_resolved ~rewrite_target:target ~unoptim_ll_source:None ~ll_source:None
    ~cd_source:None ~name:"wino_probe" []
    (Ir.Assignments.resolve_comp optim_ctx t.Tensor.forward)

(* {1 Runs} *)

type run = {
  values : float array;
  raw : LL.t;  (** The raw lowering, ahead of the rewrite tier. *)
  opt : LL.optimized;
  d : Tn.t;
  kern : Tn.t;
  minted : (Winograd.order * Tn.t list * Tn.t list) list;
      (** Per order, the minted nodes of two lowerings of the same program: equal by the memo the
          analysis cache relies on, keyed by the site with its loop symbols alpha-normalized (every
          lowering mints fresh ones). *)
}

let minted_of (o : LL.optimized) =
  List.filter (Ll_test.held_nodes o.LL.llc) ~f:(fun tn -> Option.is_some (Winograd.minted_role tn))

(* Every role once per site, whichever order: in an array or behind scalar locals. *)
let holds_all_roles ~sites nodes =
  let count role = List.count nodes ~f:(has_role role) in
  count `Kernel = sites && count `Input = sites && count `Product = sites

(* Build [build ()] (returning the output, the conv node checked structurally, and that conv's
   kernel) and run its forward with the rewrite [on] or off. *)
let forward ~on build =
  Tensor.unsafe_reinitialize ();
  Winograd.set_enabled (Some on);
  let y, d, kern = build () in
  let ctx = Train.forward_once (Context.auto ()) y in
  let values = Context.get_values ctx y.Tensor.value in
  let resolved = Ir.Assignments.resolve_comp (LL.empty_optimize_ctx ()) y.Tensor.forward in
  let raw =
    Ir.Assignments.to_low_level
      ~placements:(Ir.Assignments.resolved_placements resolved)
      (Ir.Assignments.resolved_code resolved)
  in
  let opt = optimized_of y in
  let minted =
    List.map orders ~f:(fun (_, winograd_order) ->
        let target = { (Lazy.force target) with Ir.Rewrites.winograd_order } in
        let lowered () = minted_of (optimized_of ~target y) in
        let first = lowered () in
        (winograd_order, first, lowered ()))
  in
  Winograd.set_enabled None;
  { values; raw; opt; d = d.Tensor.value; kern = kern.Tensor.value; minted }

let report label (got : float array) =
  eprintf "%s: %s (not part of the golden)\n%!" label
    (String.concat ~sep:" "
       (Array.to_list
          (Array.map
             (Array.sub got ~pos:0 ~len:(Int.min 8 (Array.length got)))
             ~f:(fun v -> Printf.sprintf "%.9g" v))))

(* {1 Leg 1: exact parity and structure, per shape} *)

type shape = {
  name : string;
  b : int list;
  h : int;  (** Input extent. *)
  w : int;
  ic : int;
  oc : int;
  padded : bool;
}

let out_extent s n = if s.padded then n else n - 2

let single_conv ~f_x ~f_k s () =
  let x = image ~tag:s.name ~b:s.b ~h:s.h ~w:s.w ~ic:s.ic ~f:f_x in
  let k = kernel ~tag:s.name ~ic:s.ic ~oc:s.oc ~f:f_k () in
  let y = conv ~padded:s.padded ~label:(s.name ^ "y") x k in
  (y, y, k)

let x_ints idcs =
  let weights = if Array.length idcs = 5 then [| 2; 7; 1; 3; 5 |] else [| 7; 1; 3; 5 |] in
  ints ~weights ~m:9 ~off:4 idcs

let k_ints = ints ~weights:[| 1; 3; 2; 5 |] ~m:7 ~off:3

let leg1 (s : shape) =
  printf "--- leg 1 %s: %s %dx%d, batch %s, %d -> %d channels ---\n" s.name
    (if s.padded then "padded" else "valid")
    s.h s.w
    (String.concat ~sep:"x" (List.map s.b ~f:Int.to_string))
    s.ic s.oc;
  let build = single_conv ~f_x:x_ints ~f_k:k_ints s in
  let direct = forward ~on:false build in
  let wino = forward ~on:true build in
  report (s.name ^ " direct") direct.values;
  report (s.name ^ " winograd") wino.values;
  let oh = out_extent s s.h and ow = out_extent s s.w in
  let batch = List.fold s.b ~init:1 ~f:( * ) in
  let cells = batch * oh * ow * s.oc in
  let even_cells = batch * (oh / 2 * 2) * (ow / 2 * 2) * s.oc in
  let reduction = 9 * s.ic in
  let rewrite = Winograd.rewrite ~order:(Lazy.force target).winograd_order in
  let rewritten = rewrite direct.raw in
  p
    (s.name ^ ": the direct nest covers every output cell")
    (direct_cells direct.raw ~d:direct.d ~kern:direct.kern ~reduction = cells);
  p
    (s.name ^ ": rewritten, the direct form covers only the odd-extent remainder")
    (direct_cells rewritten ~d:direct.d ~kern:direct.kern ~reduction = cells - even_cells);
  p (s.name ^ ": the pass changes the raw lowering") (not (LL.equal rewritten direct.raw));
  p (s.name ^ ": the pass is idempotent") (LL.equal (rewrite rewritten) rewritten);
  p_all (s.name ^ ": in either order, a second lowering mints the same nodes, one per transform")
    wino.minted ~f:(fun (_, first, second) ->
      holds_all_roles ~sites:1 first && List.equal Tn.equal first second);
  p_all (s.name ^ ": the gate off mints nothing") direct.minted ~f:(fun (_, first, second) ->
      List.is_empty first && List.is_empty second);
  p
    (s.name ^ ": the gate on writes the transforms the backend's order keeps in arrays")
    (List.equal Poly.equal (roles_written wino.opt.LL.llc) (array_roles ()));
  if List.mem s.b 1 ~equal:Int.equal then
    p
      (s.name ^ ": Autotune.detect_conv refuses the singleton batch, which the rewrite carries")
      (Option.is_none (Autotune.detect_conv direct.opt.LL.llc))
  else
    p
      (s.name ^ ": Autotune.detect_conv reports the 3x3 stride-1 site the rewrite claims")
      (Option.is_some (eligible_conv direct.opt.LL.llc));
  if oh % 2 = 0 && ow % 2 = 0 then
    p
      (s.name ^ ": rewritten, no conv site is left")
      (Option.is_none (Autotune.detect_conv wino.opt.LL.llc));
  p
    (s.name ^ ": the one statement contracting with the kernel transform writes the output")
    (match contractions wino.opt.LL.llc with
    | [ nodes ] -> List.mem nodes wino.d ~equal:Tn.equal
    | _ -> false);
  p_all2
    (s.name ^ ": Winograd matches the direct form bitwise")
    wino.values direct.values ~f:Float.equal

let shapes =
  [
    { name = "wpad"; b = [ 2 ]; h = 6; w = 6; ic = 3; oc = 4; padded = true };
    { name = "wval"; b = [ 2 ]; h = 8; w = 10; ic = 2; oc = 3; padded = false };
    { name = "wodd"; b = [ 2 ]; h = 7; w = 9; ic = 3; oc = 2; padded = false };
    { name = "wrect"; b = [ 3 ]; h = 5; w = 8; ic = 5; oc = 2; padded = true };
    { name = "wbb"; b = [ 2; 3 ]; h = 6; w = 5; ic = 2; oc = 3; padded = true };
    { name = "wtile"; b = [ 2 ]; h = 4; w = 4; ic = 3; oc = 2; padded = false };
    { name = "wb1"; b = [ 1 ]; h = 6; w = 4; ic = 2; oc = 3; padded = true };
  ]

let () =
  eprintf "backend: %s (not part of the golden)\n%!" backend_name;
  List.iter shapes ~f:leg1;
  (* Two chained sites: a padded conv feeding a valid one. *)
  printf "--- leg 1 wchain: two chained conv sites ---\n";
  let build () =
    let x = image ~tag:"wch" ~b:[ 2 ] ~h:6 ~w:6 ~ic:2 ~f:x_ints in
    let k1 = kernel ~tag:"wch1" ~ic:2 ~oc:3 ~f:k_ints () in
    let k2 = kernel ~tag:"wch2" ~ic:3 ~oc:2 ~f:(ints ~weights:[| 2; 1; 3; 1 |] ~m:5 ~off:2) () in
    let y1 = conv ~padded:true ~label:"wch1y" x k1 in
    let y2 = conv ~padded:false ~label:"wch2y" y1 k2 in
    (y2, y2, k2)
  in
  let direct = forward ~on:false build in
  let wino = forward ~on:true build in
  p "wchain: no conv site is left" (Option.is_none (Autotune.detect_conv wino.opt.LL.llc));
  p "wchain: each site writes transforms of its own" (holds_all_roles ~sites:2 (minted_of wino.opt));
  p_all2 "wchain: Winograd matches the direct form bitwise" wino.values direct.values ~f:Float.equal

(* {1 Leg 1b: storage and parallelism} *)

let () =
  printf "--- leg 1b: one tile is all that is stored, and tiles run in parallel ---\n";
  let ic = 8 and oc = 16 in
  let launched ~on ~name ~b ~h ~w =
    Tensor.unsafe_reinitialize ();
    Winograd.set_enabled (Some on);
    let y, _, _ =
      single_conv ~f_x:x_ints ~f_k:k_ints { name; b = [ b ]; h; w; ic; oc; padded = true } ()
    in
    let ctx, routine = Context.compile (Context.auto ()) (named name (Train.forward y)) Idx.Empty in
    let ctx = Context.run ctx routine in
    let values = Context.get_values ctx y.Tensor.value in
    Winograd.set_enabled None;
    let segments = List.map (Ll_test.reopened routine) ~f:(fun o -> o.LL.llc) in
    let nodes =
      List.concat_map segments ~f:(fun llc ->
          List.map (LL.affine_accesses llc) ~f:(fun a -> a.a_tn))
      |> List.dedup_and_sort ~compare:Tn.compare
    in
    (ctx, routine, values, segments, nodes)
  in
  let is_tile tn = has_role `Input tn || has_role `Product tn in
  let tile_cells nodes = List.sum (module Int) (List.filter nodes ~f:is_tile) ~f:Tn.num_elems in
  (* [b * oc] clears the floor below which a device runs a nest serially
     ([gpu_schedule_min_parallel], 64). *)
  let b = 8 in
  let _, _, direct, _, _ = launched ~on:false ~name:"wbig_direct" ~b ~h:16 ~w:16 in
  let ctx, routine, values, segments, nodes = launched ~on:true ~name:"wbig" ~b ~h:16 ~w:16 in
  let _, _, _, _, small = launched ~on:true ~name:"wsmall" ~b:2 ~h:8 ~w:8 in
  (* Stored whole, the smaller would take 16 * 8 * 8 * 8 * 8 cells, 256 KiB: a device buffer. *)
  p_none "wbig: no transformed input or product is a device buffer" nodes ~f:(fun tn ->
      is_tile tn && not (Ll_test.linked_local ctx tn));
  p "wbig: their storage is one tile's at most, whatever the batch and the image"
    (tile_cells nodes <= 16 * (ic + oc) && tile_cells nodes = tile_cells small);
  let grid = routine.Context.grid in
  List.iter grid.loops ~f:(fun e ->
      eprintf "wbig: grid %s (not part of the golden)\n%!"
        (Sexp.to_string_hum (Ir.C_syntax.sexp_of_grid_entry e)));
  let threads =
    List.filter segments ~f:(fun llc -> not (List.is_empty (contractions llc)))
    |> List.map ~f:(fun llc ->
        let { LL.grid; block } = LL.launch_dims llc in
        Array.fold (Array.append grid block) ~init:1 ~f:( * ))
  in
  eprintf "wbig: tile nest launches %s (not part of the golden)\n%!"
    (String.concat ~sep:" " (List.map threads ~f:Int.to_string));
  p "wbig: the tile nest runs in parallel, over the output channels too on a device"
    (match (Lazy.force target).winograd_order with
    | Tile_scratch ->
        List.exists grid.loops ~f:(fun e ->
            match e.Ir.C_syntax.site with
            | Grid_pool { private_bytes } -> private_bytes = 16 * (ic + oc) * 4
            | Grid_serial _ -> false)
    | Registers -> List.equal Int.equal threads [ b * oc ]);
  p_all2 "wbig: run in parallel, Winograd matches the direct form bitwise" values direct
    ~f:Float.equal

(* {1 Leg 2: tolerance parity on non-dyadic values} *)

let close_tol ~tol w = Float.(tol *. max 1. (abs w))

let () =
  printf "--- leg 2: non-dyadic inputs, within 1e-4 relative ---\n";
  let s = { name = "wreal"; b = [ 2 ]; h = 9; w = 8; ic = 6; oc = 5; padded = true } in
  let build =
    single_conv ~f_x:(reals ~weights:[| 3; 1; 4; 7 |]) ~f_k:(reals ~weights:[| 2; 5; 1; 3 |]) s
  in
  let direct = forward ~on:false build in
  let wino = forward ~on:true build in
  report "wreal direct" direct.values;
  report "wreal winograd" wino.values;
  let worst =
    Array.fold2_exn wino.values direct.values ~init:0. ~f:(fun acc a b ->
        Float.max acc (Float.abs (a -. b) /. Float.max 1. (Float.abs b)))
  in
  eprintf "wreal: worst relative difference %.3g (not part of the golden)\n%!" worst;
  p "wreal: the rewrite fired"
    (List.equal Poly.equal (roles_written wino.opt.LL.llc) (array_roles ()));
  p_close "wreal: Winograd matches the direct form within 1e-4 relative" wino.values direct.values
    ~tol:(close_tol ~tol:1e-4)

(* {1 Leg 3: the kernel transform is recomputed every call} *)

let () =
  printf "--- leg 3: a changed kernel is seen by the next call ---\n";
  let run_twice ~on =
    Tensor.unsafe_reinitialize ();
    Winograd.set_enabled (Some on);
    let x = image ~tag:"wst" ~b:[ 2 ] ~h:6 ~w:6 ~ic:2 ~f:x_ints in
    let k = kernel ~tag:"wst" ~ic:2 ~oc:3 ~f:k_ints () in
    let y = conv ~padded:true ~label:"wsty" x k in
    let ctx = Context.auto () in
    let ctx, routine = Context.compile ctx (named "wino_stale" (Train.forward y)) Idx.Empty in
    let ctx = Context.run ctx routine in
    let first = Context.get_values ctx y.Tensor.value in
    let dims = [| 3; 3; 3; 2 |] in
    let k2 =
      Array.init
        (3 * 3 * 3 * 2)
        ~f:(Ll_test.cycle_flat ~radix:3 ~dims ~modulus:7 ~offset:(-3.) ~stride:(-1.))
    in
    let ctx = Context.set_values ctx k.Tensor.value k2 in
    let ctx = Context.run ctx routine in
    let second = Context.get_values ctx y.Tensor.value in
    Winograd.set_enabled None;
    (first, second)
  in
  let d1, d2 = run_twice ~on:false in
  let w1, w2 = run_twice ~on:true in
  p "the replaced kernel changes the direct output" (not (Array.equal Float.equal d1 d2));
  p_all2 "first call: Winograd matches the direct form bitwise" w1 d1 ~f:Float.equal;
  p_all2 "second call, new kernel: Winograd matches the direct form bitwise" w2 d2 ~f:Float.equal

(* {1 Leg 4: training through the rewritten forward} *)

let () =
  printf "--- leg 4: training -- parameter gradients agree with the direct form ---\n";
  let train ~on =
    Tensor.unsafe_reinitialize ();
    Winograd.set_enabled (Some on);
    let x = image ~tag:"wtr" ~b:[ 2 ] ~h:6 ~w:6 ~ic:2 ~f:(reals ~weights:[| 3; 1; 4; 7 |]) in
    let%op h1 = relu (Nn_blocks.conv2d ~label:[ "wtr1" ] ~use_padding:true ~out_channels:3 () x) in
    let%op h2 = Nn_blocks.conv2d ~label:[ "wtr2" ] ~use_padding:true ~out_channels:2 () h1 in
    let%op loss = (h2 *. h2) ++ "...|... => |->0" in
    let params =
      Set.to_list loss.Tensor.params
      |> List.sort ~compare:(fun a b -> Int.compare a.Tensor.value.Tn.id b.Tensor.value.Tn.id)
    in
    let ctx =
      Train.update_once
        ~requests:
          (List.concat_map params ~f:(fun p ->
               Ll_test.stored (Option.value_exn ~here:[%here] p.Tensor.diff).Tensor.grad))
        (Context.auto ()) loss
    in
    let grads =
      List.map params ~f:(fun p ->
          ( Test_utils.Node_lookup.stable_name p.Tensor.value,
            Context.get_values ctx (Option.value_exn ~here:[%here] p.Tensor.diff).Tensor.grad ))
    in
    let loss_value = (Context.get_values ctx loss.Tensor.value).(0) in
    let minted = minted_of (optimized_of loss) in
    Winograd.set_enabled None;
    (loss_value, grads, minted)
  in
  let loss_d, grads_d, minted_d = train ~on:false in
  let loss_w, grads_w, minted_w = train ~on:true in
  p "the direct step's forward mints nothing" (List.length minted_d = 0);
  p "the rewritten step's forward writes both convs' transforms" (holds_all_roles ~sites:2 minted_w);
  eprintf "loss: direct %.9g winograd %.9g (not part of the golden)\n%!" loss_d loss_w;
  p "the loss agrees within 1e-4 relative"
    Float.(abs (loss_w - loss_d) <= close_tol ~tol:1e-4 loss_d);
  printf "parameters with gradients: %d\n" (List.length grads_w);
  p "the same parameters carry gradients in both runs"
    (List.equal String.equal (List.map grads_w ~f:fst) (List.map grads_d ~f:fst));
  List.iter2_exn grads_w grads_d ~f:(fun (name, gw) (_, gd) ->
      let worst =
        Array.fold2_exn gw gd ~init:0. ~f:(fun acc a b ->
            Float.max acc (Float.abs (a -. b) /. Float.max 1. (Float.abs b)))
      in
      eprintf "%s.grad: worst relative difference %.3g (not part of the golden)\n%!" name worst;
      p_close (name ^ ".grad agrees within 1e-4 relative") gw gd ~tol:(close_tol ~tol:1e-4);
      p (name ^ ".grad is not identically zero") (Array.exists gd ~f:(fun v -> Float.(v <> 0.))))

(* {1 Leg 5: the tuned path} *)

let () =
  printf "--- leg 5: the tuned path ---\n";
  let build () =
    let x = image ~tag:"wtu" ~b:[ 2 ] ~h:16 ~w:16 ~ic:8 ~f:(reals ~weights:[| 3; 1; 4; 7 |]) in
    let k = kernel ~tag:"wtu" ~ic:8 ~oc:8 ~f:(reals ~weights:[| 2; 5; 1; 3 |]) () in
    conv ~padded:true ~label:"wtuy" x k
  in
  Tensor.unsafe_reinitialize ();
  Winograd.set_enabled (Some false);
  let want =
    let y = build () in
    let ctx = Train.forward_once (Context.auto ()) y in
    Context.get_values ctx y.Tensor.value
  in
  Tensor.unsafe_reinitialize ();
  Winograd.set_enabled (Some true);
  let y = build () in
  let cache_dir = "autotune_cache_winograd" in
  if Stdlib.Sys.file_exists cache_dir && Stdlib.Sys.is_directory cache_dir then
    Array.iter (Stdlib.Sys.readdir cache_dir) ~f:(fun f ->
        Stdlib.Sys.remove (Stdlib.Filename.concat cache_dir f));
  let reports = ref [] in
  let ctx, routine =
    Autotune.tune ~beam_width:2 ~rounds:0 ~repeats:1 ~cache_dir
      ~report:(fun r -> reports := r :: !reports)
      (Context.auto ())
      (named "wino_tuned" (Train.forward y))
      Idx.Empty
  in
  let ctx = Context.run ctx routine in
  let got = Context.get_values ctx y.Tensor.value in
  Winograd.set_enabled None;
  List.iter !reports ~f:(fun r ->
      eprintf "wtu: timed %d, sketches %d, fissioned %d, seeded %d (not part of the golden)\n%!"
        r.Autotune.candidates_timed r.sketch_candidates r.fiss_sketch_candidates
        r.seeded_single_candidates);
  p_exists "the search times candidates for the rewritten conv" !reports ~f:(fun r ->
      r.Autotune.candidates_timed > 0);
  p_exists "the tuned routine still contracts with the transformed kernel"
    (Ll_test.reopened routine) ~f:(fun o -> not (List.is_empty (contractions o.LL.llc)));
  p_close "the tuned Winograd conv matches the direct form within 1e-4 relative" got want
    ~tol:(close_tol ~tol:1e-4)

(* {1 Leg 6: declines} *)

let () =
  printf "--- leg 6: declines ---\n";
  let declined ~what build =
    let r = forward ~on:true build in
    p_none (what ^ ": left in the direct form, nothing minted") (Ll_test.held_nodes r.opt.LL.llc)
      ~f:(fun tn -> Option.is_some (Winograd.minted_role tn))
  in
  let mk ?(kh = 3) ?(kw = 3) ?(stride = 1) ?(dilation = 1) ?(prec = Ir.Ops.single) ~tag ~h ~w () ()
      =
    let x = image ~tag ~b:[ 2 ] ~h ~w ~ic:2 ~f:x_ints in
    let k = kernel ~kh ~kw ~prec ~tag ~ic:2 ~oc:3 ~f:k_ints () in
    let y = conv ~stride ~dilation ~padded:false ~label:(tag ^ "y") x k in
    (y, y, k)
  in
  declined ~what:"5x5 window" (mk ~kh:5 ~kw:5 ~tag:"wd5" ~h:9 ~w:9 ());
  declined ~what:"stride 2" (mk ~stride:2 ~tag:"wds" ~h:9 ~w:9 ());
  declined ~what:"dilation 2" (mk ~dilation:2 ~tag:"wdd" ~h:9 ~w:9 ());
  declined ~what:"3x1 window" (mk ~kw:1 ~tag:"wd31" ~h:8 ~w:6 ());
  declined ~what:"f16 kernel" (mk ~prec:Ir.Ops.half ~tag:"wdh" ~h:6 ~w:6 ());
  ()

(* {1 Leg 6b: hand-built raw lowerings the front end never emits, but the exposed pass accepts} *)

let n_o = 4
let n_b = 2
let n_ic = 2
let n_oc = 3
let node id dims label = Ll_test.node_factory ~first_id:id ~dims () label

(* [d[b, oh, ow, oc] += x[b, oh + kh, ow + kw, ic, ..extra..] * k[oc, kh, kw, ic]], where [extra]
   adds axes to the input read. *)
let conv_nest ?(b_to = n_b - 1) ?(oh_to = n_o - 1) ?(ow_to = n_o - 1) ?(oc_to = n_oc - 1)
    ?(ic_to = n_ic - 1) ?(extra = fun ~kh:_ -> [||]) ~x ~k ~d () =
  let module B = Ll_test in
  let b = B.sym () and oh = B.sym () and ow = B.sym () and oc = B.sym () and ic = B.sym () in
  let kh = B.sym () and kw = B.sym () in
  let di = [| B.iter b; B.iter oh; B.iter ow; B.iter oc |] in
  B.loop ~from_:0 ~upto:b_to b
    (B.loop ~from_:0 ~upto:oh_to oh
       (B.loop ~from_:0 ~upto:ow_to ow
          (B.loop ~from_:0 ~upto:oc_to oc
             (B.loop ~from_:0 ~upto:ic_to ic
                (B.loop_n kh 3
                   (B.loop_n kw 3
                      (B.set d di
                         (B.add (B.get d di)
                            (B.mul
                               (B.get x
                                  (Array.append
                                     [|
                                       B.iter b;
                                       B.aff [ (1, oh); (1, kh) ] 0;
                                       B.aff [ (1, ow); (1, kw) ] 0;
                                       B.iter ic;
                                     |]
                                     (extra ~kh)))
                               (B.get k [| B.iter oc; B.iter kh; B.iter kw; B.iter ic |]))))))))))

let () =
  printf "--- leg 6b: hand-built nests ---\n";
  let module B = Ll_test in
  let k = node 50601 [| n_oc; 3; 3; n_ic |] "wak"
  and d = node 50602 [| n_b; n_o; n_o; n_oc |] "wad"
  and x5 = node 50603 [| n_b; n_o + 2; n_o + 2; n_ic; 3 |] "wax5" in
  (* Separability: the same conv, its input read at one more axis indexed by the window symbol. The
     tile transform has no value for that axis, so the nest must be left alone. *)
  let entangled = conv_nest ~x:x5 ~k ~d ~extra:(fun ~kh -> [| B.iter kh |]) () in
  p_all "a conv whose input also reads the window symbol at another axis is left alone" orders
    ~f:(fun (_, order) -> LL.equal (Winograd.rewrite ~order entangled) entangled);
  (* Accumulation: a destination holding nonzero values keeps them, over several tiles and both
     remainder strips. *)
  let n_h = 5 and n_w = 7 in
  let x_dims = [| n_b; n_h + 2; n_w + 2; n_ic |] in
  let x = node 50604 x_dims "wox" and d = node 50605 [| n_b; n_h; n_w; n_oc |] "wod" in
  let llc = conv_nest ~x ~k ~d ~oh_to:(n_h - 1) ~ow_to:(n_w - 1) () in
  let filled dims ~radix ~modulus ~offset =
    Array.init
      (Array.fold dims ~init:1 ~f:( * ))
      ~f:(Ll_test.cycle_flat ~radix ~dims ~modulus ~offset ~stride:1.)
  in
  let seed =
    [
      (x, filled x_dims ~radix:2 ~modulus:9 ~offset:(-4.));
      (k, filled [| n_oc; 3; 3; n_ic |] ~radix:3 ~modulus:7 ~offset:(-3.));
      (* The destination's prior contents: nonzero and varying, so an overwrite shows. *)
      (d, filled [| n_b; n_h; n_w; n_oc |] ~radix:2 ~modulus:5 ~offset:10.);
    ]
  in
  let run name llc =
    let _o, got =
      B.optimize_and_execute
        ~requests:(List.concat_map [ x; k; d ] ~f:B.stored)
        ~name llc ~seed ~read:[ d ]
    in
    List.hd_exn got
  in
  let want = run "wino_acc_direct" llc in
  List.iter orders ~f:(fun (what, order) ->
      let rewritten = Winograd.rewrite ~order llc in
      p
        (what ^ ": the control, the same conv without the extra read, is rewritten")
        (not (LL.equal rewritten llc));
      let name = "wino_acc_" ^ String.substr_replace_all what ~pattern:" " ~with_:"_" in
      p_all2
        (what ^ ": the rewritten conv adds onto the destination's prior contents, bitwise")
        (run name rewritten) want ~f:Float.equal)

(* {1 Leg 6c: subst_idx decline and fault-injected rewrite_site rollback} *)

let () =
  printf "--- leg 6c: subst_idx decline ---\n";
  let module B = Ll_test in
  let m = Int.max_value in
  let s = B.sym () and t = B.sym () in
  let sub1 target img = [ (target, img) ] in
  p "subst_idx: coefficient product overflow declines"
    (Option.is_none
       (Winograd.For_testing.subst_idx
          (sub1 s (B.aff [ (2, t) ] 0))
          (Idx.Index_vec.singleton (B.aff [ (m, s) ] 0))));
  p "subst_idx: offset sum overflow declines"
    (Option.is_none
       (Winograd.For_testing.subst_idx
          (sub1 s (B.fixed 1))
          (Idx.Index_vec.singleton (B.aff [ (1, s) ] m))));
  p "subst_idx: non-affine Sub_axis declines"
    (Option.is_none
       (Winograd.For_testing.subst_idx
          (sub1 s (B.iter t))
          (Idx.Index_vec.of_list [ Idx.Sub_axis; B.iter s ])));
  p "subst_idx: non-affine Concat declines"
    (Option.is_none
       (Winograd.For_testing.subst_idx
          (sub1 s (B.iter t))
          (Idx.Index_vec.of_list [ Idx.Concat [ s ]; B.iter s ])));
  p "subst_idx: non-affine image declines"
    (Option.is_none
       (Winograd.For_testing.subst_idx (sub1 s Idx.Sub_axis) (Idx.Index_vec.singleton (B.iter s))));
  p "control: subst_idx valid affine substitution succeeds"
    (Option.equal Idx.Index_vec.equal
       (Winograd.For_testing.subst_idx
          (sub1 s (B.aff [ (2, t) ] 1))
          (Idx.Index_vec.of_list [ B.iter s; B.fixed 3 ]))
       (Some (Idx.Index_vec.of_list [ B.aff [ (2, t) ] 1; B.fixed 3 ])));
  (* Odd-extent conv (3x3 output) exercises all four substitution phases: kernel, input, output, and
     remainder strips (both [di] and [rebuild]). Fault-injecting [None] in each phase must decline
     the site cleanly without mutating [llc] or minting any transformed buffers. *)
  let n_o_odd = 3 in
  let x = node 50700 [| n_b; n_o_odd + 2; n_o_odd + 2; n_ic |] "wsx"
  and k = node 50701 [| n_oc; 3; 3; n_ic |] "wsk"
  and d = node 50702 [| n_b; n_o_odd; n_o_odd; n_oc |] "wsd" in
  let b = B.sym () and oh = B.sym () and ow = B.sym () and oc = B.sym () and ic = B.sym () in
  let kh = B.sym () and kw = B.sym () in
  let di = [| B.iter b; B.iter oh; B.iter ow; B.iter oc |] in
  let odd_llc =
    B.loop_n b n_b
      (B.loop_n oh n_o_odd
         (B.loop_n ow n_o_odd
            (B.loop_n oc n_oc
               (B.loop_n ic n_ic
                  (B.loop_n kh 3
                     (B.loop_n kw 3
                        (B.set d di
                           (B.add (B.get d di)
                              (B.mul
                                 (B.get x
                                    [|
                                      B.iter b;
                                      B.aff [ (1, oh); (1, kh) ] 0;
                                      B.aff [ (1, ow); (1, kw) ] 0;
                                      B.iter ic;
                                    |])
                                 (B.get k [| B.iter oc; B.iter kh; B.iter kw; B.iter ic |]))))))))))
  in
  List.iter orders ~f:(fun (name, order) ->
      let check_phase_decline ~what ~should_fail =
        Winograd.reset ();
        Gc_witness.settle ();
        let before = Winograd.retained () in
        let fired = ref false in
        let rewritten =
          Winograd.For_testing.with_subst_idx_hook
            (fun m idcs ->
              if should_fail m idcs then (
                fired := true;
                None)
              else Winograd.For_testing.subst_idx m idcs)
            ~f:(fun () -> Winograd.rewrite ~order odd_llc)
        in
        p
          (name ^ ": subst_idx failure in " ^ what ^ " declines cleanly without minting nodes")
          (!fired && phys_equal rewritten odd_llc && Winograd.retained () = before)
      in
      check_phase_decline ~what:"kernel transform" ~should_fail:(fun m _ ->
          match List.Assoc.find m kh ~equal:Idx.equal_symbol with
          | Some (Idx.Fixed_idx _) -> true
          | _ -> false);
      check_phase_decline ~what:"input transform" ~should_fail:(fun m idcs ->
          (not (List.Assoc.mem m oh ~equal:Idx.equal_symbol))
          && Idx.Index_vec.exists idcs ~f:(Idx.axis_index_mentions_symbol oh));
      check_phase_decline ~what:"output transform" ~should_fail:(fun m _ ->
          match List.Assoc.find m oh ~equal:Idx.equal_symbol with
          | Some (Idx.Affine _) -> true
          | _ -> false);
      check_phase_decline ~what:"strip lhs" ~should_fail:(fun m _ ->
          match List.Assoc.find m oh ~equal:Idx.equal_symbol with
          | Some (Idx.Iterator _) -> true
          | _ -> false);
      let strip_calls = ref 0 in
      check_phase_decline ~what:"strip rebuild rhs" ~should_fail:(fun m _ ->
          match List.Assoc.find m oh ~equal:Idx.equal_symbol with
          | Some (Idx.Iterator _) ->
              Int.incr strip_calls;
              !strip_calls = 3
          | _ -> false);
      Winograd.reset ();
      Gc_witness.settle ();
      let before_control = Winograd.retained () in
      let control_rewritten =
        Winograd.For_testing.with_subst_idx_hook Winograd.For_testing.subst_idx ~f:(fun () ->
            Winograd.rewrite ~order odd_llc)
      in
      p
        (name ^ ": control: passthrough hook rewrites the odd-extent conv and mints its three nodes")
        ((not (LL.equal control_rewritten odd_llc)) && Winograd.retained () = before_control + 6))

(* {1 Leg 6d: loop extent overflow and non-positive upper-bound declines} *)

let () =
  printf "--- leg 6d: loop extent overflow decline ---\n";
  let module B = Ll_test in
  let m = Int.max_value in
  let x = node 50800 [| n_b; n_o + 2; n_o + 2; n_ic |] "wox"
  and k = node 50801 [| n_oc; 3; 3; n_ic |] "wok"
  and d = node 50802 [| n_b; n_o; n_o; n_oc |] "wod" in
  let nest = conv_nest ~x ~k ~d in
  List.iter orders ~f:(fun (name, order) ->
      let check_declined ~what llc =
        Winograd.reset ();
        Gc_witness.settle ();
        let before = Winograd.retained () in
        let rewritten = Winograd.rewrite ~order llc in
        p
          (name ^ ", " ^ what ^ ": declined unchanged without minting buffers")
          (phys_equal rewritten llc && Winograd.retained () = before)
      in
      check_declined ~what:"batch loop to_ = max_int" (nest ~b_to:m ());
      check_declined ~what:"output channel loop to_ = max_int" (nest ~oc_to:m ());
      check_declined ~what:"reduction channel loop to_ = max_int" (nest ~ic_to:m ());
      check_declined ~what:"spatial output loop to_ = max_int" (nest ~oh_to:m ());
      check_declined ~what:"batch loop to_ = -1 (empty)" (nest ~b_to:(-1) ());
      check_declined ~what:"batch loop to_ = -2 (negative extent)" (nest ~b_to:(-2) ());
      (* Boundary controls: [to_ = max_int - 1] (largest representable extent) and [to_ = 0] (extent
         1) are both accepted and rewrite cleanly without wrapping loop bounds. *)
      let check_accepted ~what ~expected_b_to llc =
        Winograd.reset ();
        Gc_witness.settle ();
        let before = Winograd.retained () in
        let rewritten = Winograd.rewrite ~order llc in
        let b_loops =
          B.count_stmt rewritten ~f:(function
            | LL.For_loop { from_ = 0; to_; _ } when to_ = expected_b_to -> true
            | _ -> false)
        in
        p
          (name ^ ", " ^ what ^ ": accepted, mints 3 nodes, keeps exact batch upper bound")
          ((not (LL.equal rewritten llc)) && Winograd.retained () = before + 6 && b_loops = 1)
      in
      check_accepted ~what:"control: batch loop to_ = max_int - 1" ~expected_b_to:(m - 1)
        (nest ~b_to:(m - 1) ());
      check_accepted ~what:"control: batch loop to_ = 0 (extent 1)" ~expected_b_to:0
        (nest ~b_to:0 ()))

(* {1 Leg 7: the target's order} *)

let () =
  printf "--- leg 7: the order is the target's ---\n";
  Tensor.unsafe_reinitialize ();
  Winograd.set_enabled (Some true);
  let y, _, _ = single_conv ~f_x:x_ints ~f_k:k_ints (List.hd_exn shapes) () in
  let digest winograd_order =
    let target = { Ir.Rewrites.conservative_target with winograd_order } in
    Ir.Schedule_cache.digest (Ir.Schedule_cache.canonicalize (optimized_of ~target y))
  in
  let host = digest Tile_scratch and device = digest Registers in
  Winograd.set_enabled None;
  p "the two orders have different code digests" (not (String.equal host device));
  p "a backend-free lowering takes the host's order"
    (Winograd.equal_order Ir.Rewrites.conservative_target.winograd_order Tile_scratch);
  p "the selected backend's order is a device's exactly where it binds a hardware grid"
    (Bool.equal
       (Winograd.equal_order (Lazy.force target).winograd_order Registers)
       (Ll_test.host_target ()).is_gpu)
