(* gh-ocannl-1124: the default GPU schedule's lanes over a nest whose preamble holds a reduction --
   the fused attention backward's dK nest, reduced to its shape:

   for b, t, h { for s { dp := 0; for e { dp += A[b, s, h, e] * B[b, t, h, e] }; for d { K[b, t, h,
   d] += dp * Q[b, s, h, d] } } }

   The lanes are the channel loop [d]; the preamble's [dp] is a value-width reduction over [e]. The
   config [gpu_lane_preamble_reduction] (or [default_gpu]'s [?preamble_reduction]) picks the
   treatment: [refused] keeps the plain plan (the gh-ocannl-1003 stage-1 rule), [duplicated] gives
   the nest lanes and every lane recomputes [dp] serially, [cooperative] retypes a reduction whose
   extent is the lane's workgroup [Workgroup_reduce] -- the lane's slot, no lane axis of its own --
   rendered as a simdgroup butterfly all-reduce that leaves the sum in every lane, or as the serial
   loop in every lane where the shuffle cannot render it.

   Legs, each executed on the run's backend against the serial reference (integer-valued operands,
   whose exactness in f32 under any association each case derives in [dk_nest], so the comparison is
   [Float.equal]): 1. equal widths at one simdgroup (E = D = 32), cooperative: lanes, the reduction
   retyped, the emitted GPU kernel spells the all-reduce; 2. the same nest duplicated: lanes, the
   reduction serial, no all-reduce emitted; 3. refused: no lanes, the plain plan; 4. unequal widths
   (E = 16 or 64 beside D = 32): cooperative retypes a reduction or declines the lanes, so the plain
   plan -- a reduction every lane would run whole is the duplicated arm, measured as a regression;
   5. a partial simdgroup (E = D = 16) likewise keeps the plain plan at the devices' 32-lane
   shuffles, and on a device claiming 16-lane ones the retype happens and the renderer (32-lane
   warps) declines the shuffle, every lane running the loop; 6. several simdgroups (gh-ocannl-1168):
   at the default bound of one simdgroup (E = D = 64) the plain plan; allowed two or four
   simdgroups, E = D = 64 and 128 take lanes and the renderer all-reduces across simdgroups through
   workgroup-shared partials between two barriers per pair -- executed exact against the serial
   reference AND the materialized (unscheduled) run, over operands whose per-simdgroup partials
   discriminate a dropped or misrouted partial -- while a width past the bound keeps the plain plan,
   and a device claiming 64-lane shuffles gets the retype the renderer renders as two 32-lane
   simdgroups; 7. the same nest over an ordinary scope local, not the fused backward's [dp]: the
   plain plan in every mode -- the reassociation's license is the gate that minted [dp], not the
   shape -- and so is leg 1's minted nest with a look-alike of its [dp] planted in place of it
   ([Ll_test.substitute_optimized]): the license is the minted identity, not the node's fields; 8. a
   [Workgroup_reduce] hand-retyped over an unlicensed outer scope local is refused at compilation
   (gh-ocannl-1463; binding it would leave each lane its own term only); 9. the configured [auto]
   resolves from the device's economics -- cooperative where per-lane recompute is cheap (Metal,
   CUDA), refused elsewhere (HIP, cc, unmeasured) -- and the default schedule equals the resolved
   explicit mode's. *)

open Base
open Stdio
open Ocannl.Operation.DSL_modules
open Verdict.Claims
module L = Ll_test
module LL = Ir.Low_level
module S = Ir.Schedule
module Generated = Test_utils.Generated

let () = Utils.settings.output_debug_files_in_build_directory <- true
let backend_name = String.lowercase (Utils.get_global_arg ~arg_name:"backend" ~default:"")
let () = Generated.init ~backend_name
let gpu = Ir.Backend_intf.binds_hardware_grid (Context.backend_facts_of_name backend_name)

(* The comment the all-reduce rendering opens with ([C_syntax.try_lane_all_reduce]). *)
let all_reduce_marker = "lane all-reduce into a scope local"

(* What the cross-simdgroup form's opening comment adds ([C_syntax.try_lane_all_reduce]). *)
let multi_marker k = Printf.sprintf "%d simdgroups of 32" k
let b_n = 2
let t_n = 16
let h_n = 4
let s_n = 8
let node = L.node_factory ~first_id:1124000 ~dims:[| 1 |] ()

let fill ~dims f =
  let n = Array.fold dims ~init:1 ~f:( * ) in
  Array.init n ~f:(fun i -> f (L.unflat ~dims i))

let a_value b s h e = Float.of_int (1 + ((b + (2 * s) + (3 * h) + (5 * e)) % 7))
let b_value b t h e = Float.of_int (1 + (((7 * b) + (3 * h) + (5 * t) + e) % 11))
let q_value b s h d = Float.of_int (1 + ((b + s + (2 * h) + (3 * d)) % 5))
let k_seed b t h d = Float.of_int (((((b * t_n) + t) * h_n) + h + d) % 13)

type case = {
  name : string;
  opt : LL.optimized;
  e_sym : Ir.Indexing.symbol;
  hw_syms : Ir.Indexing.symbol list;  (** [b], [t], [h] and the lane [d]. *)
  s_sym : Ir.Indexing.symbol;  (** The serial query loop. *)
  flag_lane : Ir.Indexing.symbol option;
      (** [`Lane_flag]'s workgroup loop computing the lane-dependent flag. *)
  dp_tn : Ir.Tnode.t;  (** The preamble's [dp] local: minted, or an ordinary one. *)
  seed : (Ir.Tnode.t * float array) list;
  k_tn : Ir.Tnode.t;
  expected : float array;
  k_with : (int -> int list) -> float array;
  launch_block : int;
}

(* [?guard] wraps the preamble reduction in an [If]: [`Uniform] on the serial query symbol ([s < s_n
   - 2], so the last two queries contribute nothing), [`Data_flag] on a scope local initialized from
   a data read outside any workgroup loop ([flag := a_tn[b, s, h, 0] < 5.0]) -- non-uniform to
   [uniform_scalar] without writing an outer local in a hardware loop; [`First_or_data_flag] on [s <
   1 || flag], which a materializing unroll of [s] simplifies away in the first copy only; and
   [`Lane_flag] on a scope local set inside a [Workgroup] loop ([flag := a < flag_below], 32 by
   default) -- the illegal outer-local-write shape refused by [parallel_violation] under [not
   fork_join] (gh-ocannl-1463). *)
let dk_nest ?(minted = true) ?guard ?(flag_below = 32) ~name ~e_n ~d_n () =
  let a_dims = [| b_n; s_n; h_n; e_n |]
  and bv_dims = [| b_n; t_n; h_n; e_n |]
  and q_dims = [| b_n; s_n; h_n; d_n |]
  and k_dims = [| b_n; t_n; h_n; d_n |] in
  let a_tn = node ~dims:a_dims (name ^ "_a")
  and bv_tn = node ~dims:bv_dims (name ^ "_b")
  and q_tn = node ~dims:q_dims (name ^ "_q")
  and k_tn = node ~dims:k_dims (name ^ "_k") in
  (* The fused backward's own [dp] local, the only one whose reduction the lanes may reassociate
     ([Online_softmax.reassociable_local]); [~minted:false] gives the same nest an ordinary
     local. *)
  let dp_node =
    if minted then (
      (* Minted under the approximate-tier gate that licenses the reassociation, as the rewrite
         mints it. *)
      Ir.Online_softmax.set_backward_enabled (Some true);
      let tn = Ir.Online_softmax.dprob_local ~like:a_tn Ir.Ops.single in
      Ir.Online_softmax.set_backward_enabled None;
      tn)
    else node ~dims:[| 1 |] (name ^ "_dp")
  in
  let dp = LL.get_scope dp_node in
  let b = L.sym () and t = L.sym () and h = L.sym () and s = L.sym () in
  let e = L.sym () and d = L.sym () in
  let reduction =
    L.loop_n e e_n
      (LL.Set_local
         ( dp,
           L.add (LL.Get_local dp)
             (L.mul
                (L.get a_tn [| L.iter b; L.iter s; L.iter h; L.iter e |])
                (L.get bv_tn [| L.iter b; L.iter t; L.iter h; L.iter e |])) ))
  in
  let flag_lane, flag_requests, guarded =
    match guard with
    | None -> (None, [], [ reduction ])
    | Some `Uniform -> (None, [], [ L.if_idx (L.lt (L.embed s) (L.ic (s_n - 2))) reduction ])
    | Some ((`Data_flag | `First_or_data_flag) as g) ->
        let flag_node = node ~dims:[| 1 |] (name ^ "_flag") in
        let flag = LL.get_scope flag_node in
        let flag_cmp = L.cmp_at Ir.Ops.single in
        let cond =
          match g with
          | `Data_flag -> LL.Get_local flag
          | `First_or_data_flag ->
              flag_cmp Ir.Ops.Or (flag_cmp Ir.Ops.Cmplt (L.embed s) (L.ic 1)) (LL.Get_local flag)
        in
        ( None,
          L.inlined flag_node,
          [
            L.declare_local flag;
            LL.Set_local
              ( flag,
                flag_cmp Ir.Ops.Cmplt
                  (L.get a_tn [| L.iter b; L.iter s; L.iter h; L.fixed 0 |])
                  (L.c 5.0) );
            L.if_ cond reduction;
          ] )
    | Some `Lane_flag ->
        let flag_node = node ~dims:[| 1 |] (name ^ "_flag") in
        let flag = LL.get_scope flag_node and a = L.sym () in
        (* The flag is a [single] local, so its comparisons compute at [single] and say so:
           {!Ll_test.lt}'s index-precision annotation would be refused there (gh-ocannl-1709). *)
        let flag_cmp = L.cmp_at Ir.Ops.single in
        ( Some a,
          L.inlined flag_node,
          [
            L.declare_local flag;
            L.loop_n a e_n
              (LL.Set_local (flag, flag_cmp Ir.Ops.Cmplt (L.embed a) (L.ic flag_below)));
            L.if_ (LL.Get_local flag) reduction;
          ] )
  in
  let llc =
    L.loop_n b b_n @@ L.loop_n t t_n @@ L.loop_n h h_n @@ L.loop_n s s_n
    @@ LL.unflat_lines
         ([ L.declare_local dp; LL.Set_local (dp, L.c 0.) ]
         @ guarded
         @ [
             (let k_idx = [| L.iter b; L.iter t; L.iter h; L.iter d |] in
              L.loop_n d d_n
                (L.set k_tn k_idx
                   (L.add (L.get k_tn k_idx)
                      (L.mul (LL.Get_local dp)
                         (L.get q_tn [| L.iter b; L.iter s; L.iter h; L.iter d |])))));
           ])
  in
  let opt =
    L.optimize
      ~requests:(L.stored k_tn @ L.inlined dp_node @ flag_requests)
      ~materialized:[ a_tn; bv_tn; q_tn; k_tn ] ~name llc
  in
  (* [K] when lane [d]'s [dp] sums the terms of [e] in [es d]: the whole range is the reference; a
     subset is what a wrong cross-simdgroup rendering would compute ([discriminates]). *)
  let skipped b s h =
    match guard with
    | Some `Uniform -> s >= s_n - 2
    | Some `Data_flag -> Float.( >= ) (a_value b s h 0) 5.0
    | Some `First_or_data_flag -> s >= 1 && Float.( >= ) (a_value b s h 0) 5.0
    | Some `Lane_flag | None -> false
  in
  let k_with es =
    fill ~dims:k_dims (fun i ->
        let b, t, h, d = (i.(0), i.(1), i.(2), i.(3)) in
        List.fold (List.range 0 s_n) ~init:(k_seed b t h d) ~f:(fun acc s ->
            let dp =
              List.fold
                (if skipped b s h then [] else es d)
                ~init:0.
                ~f:(fun dp e -> dp +. (a_value b s h e *. b_value b t h e))
            in
            acc +. (dp *. q_value b s h d)))
  in
  let expected = k_with (fun _ -> List.range 0 e_n) in
  (* The premise of every [Float.equal] below, from the operands themselves: each [dp] sums
     nonnegative integer products over [e], and each cell of [K] its seed and the [dp * Q] terms
     over [s], so every partial sum of either reduction, in any association, is exact in f32. *)
  let cells dims = List.init (Array.fold dims ~init:1 ~f:( * )) ~f:(L.unflat ~dims) in
  let dp_terms b s t h = List.init e_n ~f:(fun e -> a_value b s h e *. b_value b t h e) in
  let k_terms i =
    let b, t, h, d = (i.(0), i.(1), i.(2), i.(3)) in
    k_seed b t h d
    :: List.init s_n ~f:(fun s ->
        List.sum (module Float) (dp_terms b s t h) ~f:Fn.id *. q_value b s h d)
  in
  p_all
    (Printf.sprintf "%s: every partial sum of every dp and every K cell is exact in f32" name)
    (List.map (cells [| b_n; s_n; t_n; h_n |]) ~f:(fun i -> dp_terms i.(0) i.(1) i.(2) i.(3))
    @ List.map (cells k_dims) ~f:k_terms)
    ~f:(Ll_test.exact_partials ~sig_bits:(Ir.Ops.significand_bits Ir.Ops.single));
  {
    name;
    opt;
    e_sym = e;
    hw_syms = [ b; t; h; d ];
    s_sym = s;
    flag_lane;
    dp_tn = dp_node;
    seed =
      [
        (a_tn, fill ~dims:a_dims (fun i -> a_value i.(0) i.(1) i.(2) i.(3)));
        (bv_tn, fill ~dims:bv_dims (fun i -> b_value i.(0) i.(1) i.(2) i.(3)));
        (q_tn, fill ~dims:q_dims (fun i -> q_value i.(0) i.(1) i.(2) i.(3)));
        (k_tn, fill ~dims:k_dims (fun i -> k_seed i.(0) i.(1) i.(2) i.(3)));
      ];
    k_tn;
    expected;
    k_with;
    launch_block = d_n;
  }

(* The axis the scheduled code gives the reduction loop [e]. *)
let axis_of_e case (llc : LL.t) =
  let rec go (llc : LL.t) =
    match llc with
    | LL.For_loop { index; axis; body; _ } ->
        if Ir.Indexing.equal_symbol index case.e_sym then Some axis else go body
    | LL.Seq (a, b) -> Option.first_some (go a) (go b)
    | LL.If { body; _ } | LL.Scan_loop { body; _ } -> go body
    | _ -> None
  in
  go llc

(* Whether a [Workgroup] loop runs inside a [Serial] loop: the lane bound past the serial [s]. *)
let rec lane_under_serial ?(under = false) (llc : LL.t) =
  match llc with
  | LL.For_loop { axis = LL.Workgroup; _ } when under -> true
  | LL.For_loop { axis = LL.Serial; body; _ } -> lane_under_serial ~under:true body
  | LL.For_loop { body; _ } | LL.If { body; _ } | LL.Scan_loop { body; _ } ->
      lane_under_serial ~under body
  | LL.Seq (a, b) -> lane_under_serial ~under a || lane_under_serial ~under b
  | _ -> false

let axis_name = function
  | LL.Serial -> "Serial"
  | LL.Workgroup_reduce -> "Workgroup_reduce"
  | _ -> "another kind"

(* Every case [run] schedules, by name: leg 11 reads the memory estimate off them. *)
let scheduled_by_name : (string, LL.optimized) Hashtbl.t = Hashtbl.create (module String)

(* A device whose shuffles are [width] lanes wide: the GPU backends state 32. *)
let simd width = { Ir.Backend_intf.no_hardware_limits with simdgroup_width = Some width }

let run ?(preamble = S.Preamble_cooperative) ?(lanes = true) ?(limits = simd 32) ?(all_reduce = 1)
    ?(marker = all_reduce_marker) ?(materialized = false) ~reduction_axis ~emits_all_reduce case =
  let schedule () =
    S.default_gpu ~block_size:256 ~min_parallel:64 ~workgroup_fill:1 ~preamble_reduction:preamble
      ~all_reduce_simdgroups:all_reduce ~limits case.opt
  in
  let scheduled = S.apply (schedule ()) case.opt in
  Hashtbl.set scheduled_by_name ~key:case.name ~data:scheduled;
  (* What schedule-aware fission reads: the reduce lane is the output lanes' threads, not a
     dimension of its own. *)
  if lanes then
    p
      (Printf.sprintf "%s: the mapping probe counts %d active threads (a reduce lane adds none)"
         case.name
         (b_n * t_n * h_n * case.launch_block))
      (List.equal
         (fun (g1, a1) (g2, a2) -> g1 = g2 && a1 = a2)
         (S.statement_mappings case.opt.llc (schedule ()))
         [ (b_n * t_n * h_n, b_n * t_n * h_n * case.launch_block) ]);
  if lanes then (
    p
      (Printf.sprintf "%s: Grid (h, t, b) and a %d-wide lane" case.name case.launch_block)
      (Array.equal Int.equal (LL.launch_dims scheduled.llc).LL.block [| case.launch_block; 1; 1 |]
      && Array.equal Int.equal (LL.launch_dims scheduled.llc).LL.grid [| h_n; t_n; b_n |]);
    p
      (Printf.sprintf "%s: the lane sits inside the serial query loop" case.name)
      (lane_under_serial scheduled.llc))
  else
    p
      (Printf.sprintf "%s: no lane inside the serial query loop" case.name)
      (not (lane_under_serial scheduled.llc));
  p
    (Printf.sprintf "%s: the reduction loop is %s" case.name (axis_name reduction_axis))
    (Option.equal LL.equal_axis_type (axis_of_e case scheduled.llc) (Some reduction_axis));
  let got = List.hd_exn (L.execute ~name:case.name scheduled ~seed:case.seed ~read:[ case.k_tn ]) in
  p_all2
    (Printf.sprintf "%s: every cell of K holds the serial reference's exact value" case.name)
    got case.expected ~f:Float.equal;
  (if materialized then
     let plain =
       List.hd_exn
         (L.execute ~name:(case.name ^ "_mat") case.opt ~seed:case.seed ~read:[ case.k_tn ])
     in
     p_all2
       (Printf.sprintf "%s: every cell of K equals the materialized, unscheduled run's" case.name)
       got plain ~f:Float.equal);
  let claim =
    Printf.sprintf "%s: the emitted kernel %s the all-reduce" case.name
      (if emits_all_reduce then "spells" else "does not spell")
  in
  if not gpu then skipped ~backend:backend_name claim
  else if emits_all_reduce then Generated.assert_emits ~routine:case.name ~contains:marker claim
  else Generated.assert_omits ~routine:case.name ~contains:all_reduce_marker claim

(* The operands discriminate the cross-simdgroup phase: lane [d] summing only its own simdgroup's
   terms (the phase skipped), or only simdgroup 0's terms in every lane (one partial read for all),
   gives a different [K] somewhere. *)
let discriminates case =
  let simdgroup w = List.range (32 * w) (32 * (w + 1)) in
  let differs what wrong =
    p_exists
      (Printf.sprintf "%s: the operands tell %s from the whole sum" case.name what)
      (List.zip_exn (Array.to_list wrong) (Array.to_list case.expected))
      ~f:(fun (a, b) -> not (Float.equal a b))
  in
  differs "each lane's own simdgroup's partial" (case.k_with (fun d -> simdgroup (d / 32)));
  differs "simdgroup 0's partial" (case.k_with (fun _ -> simdgroup 0))

let () =
  eprintf "gpu_lane_reduction backend: %s (not part of the golden)\n%!" backend_name;
  printf "--- leg 1: equal widths at one simdgroup, cooperative ---\n";
  run ~reduction_axis:LL.Workgroup_reduce ~emits_all_reduce:true
    (dk_nest ~name:"lred_coop32" ~e_n:32 ~d_n:32 ());
  printf "--- leg 2: the same nest, duplicated ---\n";
  run ~preamble:S.Preamble_duplicated ~reduction_axis:LL.Serial ~emits_all_reduce:false
    (dk_nest ~name:"lred_dup32" ~e_n:32 ~d_n:32 ());
  printf "--- leg 3: refused keeps the plain plan ---\n";
  run ~preamble:S.Preamble_refused ~lanes:false ~reduction_axis:LL.Serial ~emits_all_reduce:false
    (dk_nest ~name:"lred_refused32" ~e_n:32 ~d_n:32 ());
  printf "--- leg 4: unequal key and value widths keep the plain plan ---\n";
  run ~lanes:false ~reduction_axis:LL.Serial ~emits_all_reduce:false
    (dk_nest ~name:"lred_e16_d32" ~e_n:16 ~d_n:32 ());
  run ~lanes:false ~reduction_axis:LL.Serial ~emits_all_reduce:false
    (dk_nest ~name:"lred_e64_d32" ~e_n:64 ~d_n:32 ());
  printf "--- leg 5: a partial simdgroup keeps the plain plan; the renderer declines it too ---\n";
  run ~lanes:false ~reduction_axis:LL.Serial ~emits_all_reduce:false
    (dk_nest ~name:"lred_coop16" ~e_n:16 ~d_n:16 ());
  (* A device claiming 16-lane shuffles gets the retype; the renderer, whose warp is 32 lanes, then
     declines the shuffle and every lane runs the loop -- still exact. *)
  run ~limits:(simd 16) ~reduction_axis:LL.Workgroup_reduce ~emits_all_reduce:false
    (dk_nest ~name:"lred_coop16r" ~e_n:16 ~d_n:16 ());
  printf "--- leg 6: several simdgroups, where the device allows them ---\n";
  (* The default bound (one simdgroup, every device until measured): the plain plan. *)
  run ~lanes:false ~reduction_axis:LL.Serial ~emits_all_reduce:false
    (dk_nest ~name:"lred_coop64" ~e_n:64 ~d_n:64 ());
  List.iter
    [ (64, 2, "lred_multi64"); (128, 4, "lred_multi128") ]
    ~f:(fun (width, k, name) ->
      let case = dk_nest ~name ~e_n:width ~d_n:width () in
      discriminates case;
      run ~all_reduce:k ~marker:(multi_marker k) ~materialized:true
        ~reduction_axis:LL.Workgroup_reduce ~emits_all_reduce:true case);
  (* Past the bound: four simdgroups allowed two keep the plain plan. *)
  run ~all_reduce:2 ~lanes:false ~reduction_axis:LL.Serial ~emits_all_reduce:false
    (dk_nest ~name:"lred_multi128_cap2" ~e_n:128 ~d_n:128 ());
  (* A device claiming 64-lane shuffles retypes at one of its simdgroups; the renderer's 32-lane
     warps make that two. *)
  run ~limits:(simd 64) ~marker:(multi_marker 2) ~reduction_axis:LL.Workgroup_reduce
    ~emits_all_reduce:true
    (dk_nest ~name:"lred_coop64r" ~e_n:64 ~d_n:64 ())

let () =
  printf "--- leg 7: an ordinary local in the same shape keeps the plain plan ---\n";
  let like = node ~dims:[| 1 |] "lred_ungated" in
  Ir.Online_softmax.set_backward_enabled (Some false);
  p "the fused backward's dp local is not minted without online_softmax_backward"
    (match Ir.Online_softmax.dprob_local ~like Ir.Ops.single with
    | _ -> false
    | exception Invalid_argument _ -> true);
  Ir.Online_softmax.set_backward_enabled (Some true);
  let single = Ir.Online_softmax.dprob_local ~like Ir.Ops.single in
  p "the dp local minted for the same node at another precision is a node of its own, at that one"
    (let double = Ir.Online_softmax.dprob_local ~like Ir.Ops.double in
     (not (Ir.Tnode.equal single double))
     && Ir.Ops.equal_prec (Lazy.force double.Ir.Tnode.storage_prec) Ir.Ops.double);
  p "the dp local minted again at its own precision is the same node"
    (Ir.Tnode.equal single (Ir.Online_softmax.dprob_local ~like Ir.Ops.single));
  Ir.Online_softmax.set_backward_enabled None;
  (* The marker is the minting, not the node's public fields: a look-alike built with the rewrite's
     namespace and label is an ordinary local. *)
  let forged =
    Ir.Tnode.Create.node
      ~namespace:(Test_utils.Node_lookup.namespace single)
      (Ir.Tnode.Specified Ir.Ops.single) ~id:1124999 ~label:single.Ir.Tnode.label
      ~unpadded_dims:(lazy [| 1 |])
      ~padding:(lazy None)
      ()
  in
  p "a node forged with the dp local's namespace and label is not reassociable"
    (Ir.Online_softmax.reassociable_local single
    && not (Ir.Online_softmax.reassociable_local forged));
  run ~lanes:false ~reduction_axis:LL.Serial ~emits_all_reduce:false
    (dk_nest ~minted:false ~name:"lred_plain32" ~e_n:32 ~d_n:32 ());
  (* End to end: leg 1's minted nest (which takes lanes and the all-reduce) with a look-alike of its
     [dp] planted in every position the IR names it, the node's per-node records carried over -- the
     program differs from leg 1's by the local's identity alone, so the plain plan here is the
     recognizer declining the forgery, not the shape. Executed against the serial reference and the
     materialized run: a declined rewrite must leave the value alone. *)
  let minted = dk_nest ~name:"lred_forged32" ~e_n:32 ~d_n:32 () in
  let look_alike = L.look_alike ~id:1124998 minted.dp_tn in
  let forged_opt = L.substitute_optimized ~from:minted.dp_tn ~to_:look_alike minted.opt in
  let names_local tn llc =
    let hit = ref false in
    let check (id : LL.scope_id) = if Ir.Tnode.equal id.LL.tn tn then hit := true in
    L.walk llc
      ~on_stmt:(function LL.Declare_local { id; _ } | LL.Set_local (id, _) -> check id | _ -> ())
      ~on_scalar:(function LL.Get_local id -> check id | _ -> ());
    !hit
  in
  p
    "lred_forged32: the forged nest names the look-alike, never the minted dp, and is the minted \
     nest up to that node"
    (Ir.Online_softmax.reassociable_local minted.dp_tn
    && (not (Ir.Online_softmax.reassociable_local look_alike))
    && names_local look_alike forged_opt.LL.llc
    && (not (names_local minted.dp_tn forged_opt.LL.llc))
    && LL.equal
         (L.substitute ~from:look_alike ~to_:minted.dp_tn forged_opt.LL.llc)
         minted.opt.LL.llc);
  run ~lanes:false ~materialized:true ~reduction_axis:LL.Serial ~emits_all_reduce:false
    { minted with opt = forged_opt };
  printf "--- leg 8: a hand-retyped Workgroup_reduce over an ordinary local is refused ---\n";
  (* gh-ocannl-1463: without [Online_softmax.reassociable_local], [try_lane_all_reduce] declines and
     a hardware binding would leave each lane its own term instead of the reduction ([C_syntax] line
     7973). [parallel_violation] refuses it under [not fork_join] (GPU), while cc ([fork_join:true])
     iterates [Workgroup_reduce] serially. *)
  let case = dk_nest ~minted:false ~name:"lred_bound32" ~e_n:32 ~d_n:32 () in
  let b, t, h, d = match case.hw_syms with [ b; t; h; d ] -> (b, t, h, d) | _ -> assert false in
  let sched =
    [
      S.Retype { axis = b; ty = LL.Grid };
      S.Retype { axis = t; ty = LL.Grid };
      S.Retype { axis = h; ty = LL.Grid };
      S.Retype { axis = d; ty = LL.Workgroup };
      S.Retype { axis = case.e_sym; ty = LL.Workgroup_reduce };
    ]
  in
  let scheduled = S.apply sched case.opt in
  p "lred_bound32: parallel_violation refuses the unlicensed outer-local Workgroup_reduce"
    (match
       LL.parallel_violation ~warp_size:32 ~reassociable:Ir.Online_softmax.reassociable_local
         ~fork_join:false (Ll_test.sealed scheduled).LL.optimize_ctx.placements scheduled.LL.llc
     with
    | Some (LL.Outer_local_write_in_hardware_loop { loop; axis = LL.Workgroup_reduce; local }) ->
        Ir.Indexing.equal_symbol loop case.e_sym && Ir.Tnode.equal local.tn case.dp_tn
    | _ -> false);
  let outcome =
    L.link_outcome ~name:case.name ~provenance:Ir.Schedule_outcome.User_schedule scheduled
  in
  p "lred_bound32: compile is refused as Illegal_schedule on GPU or compiles serially on CPU"
    (if gpu then
       match outcome with
       | Error
           (Ir.Schedule_outcome.Classified
              {
                phase = Ir.Schedule_outcome.Backend_codegen;
                cause =
                  Ir.Schedule_outcome.Illegal_schedule
                    { check = "Low_level.validate_parallel"; detail };
                _;
              }) ->
           String.is_substring detail ~substring:"bound outside it"
       | _ -> false
     else match outcome with Ok _ -> true | Error _ -> false)

let () =
  printf "--- leg 9: auto resolves from the device's economics ---\n";
  (* Under the configured [auto]: cooperative where redundant per-lane scalar work is cheap
     (measured on Metal and CUDA), refused elsewhere (HIP, the C backends, anything unmeasured) --
     and what the default schedule then emits IS the explicit mode's schedule, so the Metal and CUDA
     timings of [cooperative] are the default's. *)
  let module BI = Ir.Backend_intf in
  let cheap = { (simd 32) with lane_scalar_recompute_cheap = true } in
  p "auto on a device where per-lane recompute is cheap is cooperative"
    (S.equal_lane_preamble_reduction (S.lane_preamble_reduction_for cheap) S.Preamble_cooperative);
  p "auto on an unmeasured device is refused"
    (S.equal_lane_preamble_reduction
       (S.lane_preamble_reduction_for BI.no_hardware_limits)
       S.Preamble_refused);
  let device = Context.hardware_limits (Lazy.force L.base_ctx) in
  let expected =
    match backend_name with "metal" | "cuda" -> S.Preamble_cooperative | _ -> S.Preamble_refused
  in
  p "auto on the run's backend resolves to its measured mode"
    (S.equal_lane_preamble_reduction (S.lane_preamble_reduction_for device) expected);
  (* The cross-simdgroup bound (gh-ocannl-1168, gh-ocannl-1256): four simdgroups where measured to
     pay (Metal, CUDA), one simdgroup elsewhere -- and a 64-wide head's default schedule is the
     resolved bound's. *)
  p "auto spans one simdgroup on an unmeasured device"
    (S.lane_all_reduce_simdgroups_for BI.no_hardware_limits = 1);
  p "auto on the run's backend spans its measured number of simdgroups"
    (S.lane_all_reduce_simdgroups_for device
    = match backend_name with "metal" | "cuda" -> 4 | _ -> 1);
  (let case = dk_nest ~name:"lred_auto64" ~e_n:64 ~d_n:64 () in
   let sched ?all_reduce_simdgroups () =
     S.sexp_of_schedule
       (S.default_gpu ~block_size:256 ~min_parallel:64 ~workgroup_fill:1
          ~preamble_reduction:S.Preamble_cooperative ?all_reduce_simdgroups ~limits:device case.opt)
   in
   p "on the run's device a 64-wide head's default schedule is the resolved bound's"
     (Sexp.equal (sched ())
        (sched ~all_reduce_simdgroups:(S.lane_all_reduce_simdgroups_for device) ())));
  let case = dk_nest ~name:"lred_auto32" ~e_n:32 ~d_n:32 () in
  let sched ?preamble_reduction limits =
    S.sexp_of_schedule
      (S.default_gpu ~block_size:256 ~min_parallel:64 ~workgroup_fill:1 ?preamble_reduction ~limits
         case.opt)
  in
  List.iter
    [
      ("a cheap-recompute device", cheap);
      ("an unmeasured device", BI.no_hardware_limits);
      ("the run's device", device);
    ]
    ~f:(fun (what, limits) ->
      p
        (Printf.sprintf "on %s the default schedule is the resolved mode's" what)
        (Sexp.equal (sched limits)
           (sched ~preamble_reduction:(S.lane_preamble_reduction_for limits) limits)))

(* The sites of a scheduled case, as [Low_level.lane_all_reduce_sites] reads them: the predicate the
   renderer and the schedule's memory estimate share. *)
let sites (opt : LL.optimized) =
  LL.lane_all_reduce_sites ~reassociable:Ir.Online_softmax.reassociable_local opt.llc

let hand_schedule ?(extra_lanes = []) ?(unroll_queries = false) case =
  let b, t, h, d = match case.hw_syms with [ b; t; h; d ] -> (b, t, h, d) | _ -> assert false in
  S.apply
    ([
       S.Retype { axis = b; ty = LL.Grid };
       S.Retype { axis = t; ty = LL.Grid };
       S.Retype { axis = h; ty = LL.Grid };
       S.Retype { axis = d; ty = LL.Workgroup };
       S.Retype { axis = case.e_sym; ty = LL.Workgroup_reduce };
     ]
    @ List.map extra_lanes ~f:(fun axis -> S.Retype { axis; ty = LL.Workgroup })
    @ if unroll_queries then [ S.Unroll { axis = case.s_sym; materialize = true } ] else [])
    case.opt

(* gh-ocannl-1238: the validator's side of leg 10, at the GPU backends' 32-lane shuffles on every
   backend. *)
let reassociable = Ir.Online_softmax.reassociable_local

let validator_admits_at_32 (o : LL.optimized) =
  match
    LL.validate_parallel ~warp_size:32 ~reassociable (Ll_test.sealed o).LL.optimize_ctx.placements
      o.LL.llc
  with
  | () -> true
  | exception Invalid_argument _ -> false

let inserted_lane_barriers_uniform (o : LL.optimized) =
  (match LL.inserted_collectives ~reassociable ~warp_size:32 o.LL.llc with
    | [ { LL.ic_form = LL.Lane_all_reduce_partials; ic_uniform = true; _ } ] -> true
    | _ -> false)
  && validator_admits_at_32 o

let () =
  printf "--- leg 10: barriers only under workgroup-uniform control ---\n";
  (* A guard on the serial query symbol is the same in every lane: the site keeps the
     cross-simdgroup form, executed exact (the last two queries skip the reduction). *)
  let case = dk_nest ~guard:`Uniform ~name:"lred_guard_uniform64" ~e_n:64 ~d_n:64 () in
  let scheduled = hand_schedule case in
  Hashtbl.set scheduled_by_name ~key:case.name ~data:scheduled;
  p "lred_guard_uniform64: a guard on the serial query symbol leaves the site cross-simdgroup"
    (match sites scheduled with [ site ] -> site.LL.lar_cross_simdgroup | _ -> false);
  p
    "lred_guard_uniform64: the validator's notion lists its barriers at 32-lane shuffles, uniform, \
     and admits them"
    (inserted_lane_barriers_uniform scheduled);
  let got = List.hd_exn (L.execute ~name:case.name scheduled ~seed:case.seed ~read:[ case.k_tn ]) in
  p_all2 "lred_guard_uniform64: every cell of K holds the serial reference's exact value" got
    case.expected ~f:Float.equal;
  let claim = "lred_guard_uniform64: the emitted kernel spells the cross-simdgroup all-reduce" in
  if gpu then Generated.assert_emits ~routine:case.name ~contains:(multi_marker 2) claim
  else skipped ~backend:backend_name claim;
  (* gh-ocannl-1463: a flag written to an outer local inside a [Workgroup] loop is itself refused by
     [parallel_violation] under [not fork_join]. *)
  let div_case = dk_nest ~guard:`Lane_flag ~name:"lred_guard_lane_div64" ~e_n:64 ~d_n:64 () in
  let div_scheduled = hand_schedule ~extra_lanes:(Option.to_list div_case.flag_lane) div_case in
  p "lred_guard_lane_div64: writing an outer flag local inside a Workgroup loop is refused"
    (match
       LL.parallel_violation ~warp_size:32 ~reassociable ~fork_join:false
         (Ll_test.sealed div_scheduled).LL.optimize_ctx.placements div_scheduled.LL.llc
     with
    | Some (LL.Outer_local_write_in_hardware_loop { loop; axis = LL.Workgroup; _ }) ->
        Option.equal Ir.Indexing.equal_symbol div_case.flag_lane (Some loop)
    | _ -> false);
  (* A guard reading a data-dependent scope local initialized outside the workgroup loop:
     [uniform_scalar] conservatively treats every [Get_local] as non-uniform, so the site renders
     serially in every lane and stays legal on every backend. *)
  let case = dk_nest ~guard:`Data_flag ~name:"lred_guard_flag64" ~e_n:64 ~d_n:64 () in
  let scheduled = hand_schedule case in
  Hashtbl.set scheduled_by_name ~key:case.name ~data:scheduled;
  p "lred_guard_flag64: a guard reading a non-uniform local leaves the site serial"
    (match sites scheduled with [ site ] -> not site.LL.lar_cross_simdgroup | _ -> false);
  (* gh-ocannl-1238: this path's counterexample is a decline, not a refusal -- the serial loop in
     every lane inserts no barrier, so the validator's notion lists none and admits the kernel. *)
  p_empty
    "lred_guard_flag64: the validator's notion lists no inserted barrier for the site at 32-lane \
     shuffles"
    ~over:(sites scheduled)
    (LL.inserted_collectives ~reassociable ~warp_size:32 scheduled.LL.llc);
  p "lred_guard_flag64: the validator admits the serial fallback at 32-lane shuffles"
    (validator_admits_at_32 scheduled);
  ignore (L.link ~name:case.name scheduled : Context.t * Context.routine);
  let omits = "lred_guard_flag64: the emitted kernel does not spell the all-reduce" in
  let loops = "lred_guard_flag64: the emitted kernel loops the reduction in every lane" in
  let leg = Verdict.leg ~when_:gpu ~on:backend_name () in
  in_leg ~leg omits (fun label ->
      Generated.assert_omits ~routine:case.name ~contains:all_reduce_marker label);
  in_leg ~leg loops (fun label ->
      let ident = Ir.Indexing.symbol_ident case.e_sym in
      p label (String.is_substring (Generated.read case.name) ~substring:(" " ^ ident ^ " = 0;")));
  (* Copies sharing one reduction symbol (staging#1028 review round 2): unrolling [s] keeps [e] in
     every copy; the first copy's guard [0 < 1 || flag] simplifies away, the others keep the
     data-dependent flag. The renderer meets each copy by its symbol, so admitting the safe copy
     would admit its unsafe siblings: every copy renders serially. *)
  let case = dk_nest ~guard:`First_or_data_flag ~name:"lred_guard_unrolled64" ~e_n:64 ~d_n:64 () in
  let scheduled = hand_schedule ~unroll_queries:true case in
  Hashtbl.set scheduled_by_name ~key:case.name ~data:scheduled;
  (* The scenario itself: a copy of [e] under no guard at all beside copies under one. *)
  let rec e_copies ~guarded (llc : LL.t) =
    match llc with
    | LL.For_loop { index; body; _ } ->
        if Ir.Indexing.equal_symbol index case.e_sym then [ guarded ] else e_copies ~guarded body
    | LL.If { body; _ } -> e_copies ~guarded:true body
    | LL.Seq (a, b) -> e_copies ~guarded a @ e_copies ~guarded b
    | LL.Scan_loop { body; _ } -> e_copies ~guarded body
    | _ -> []
  in
  let copies = e_copies ~guarded:false scheduled.llc in
  p
    "lred_guard_unrolled64: the unroll leaves one copy of the reduction unguarded beside guarded \
     ones"
    (List.count copies ~f:not = 1 && List.count copies ~f:Fn.id = s_n - 1);
  p_none "lred_guard_unrolled64: no copy of the reduction symbol is admitted cross-simdgroup"
    (sites scheduled) ~f:(fun site -> site.LL.lar_cross_simdgroup);
  ignore (L.link ~name:case.name scheduled : Context.t * Context.routine);
  gated ~when_:gpu ~on:backend_name
    "lred_guard_unrolled64: the emitted kernel spells no all-reduce in any copy"
    (not (String.is_substring (Generated.read case.name) ~substring:all_reduce_marker))

(* The workgroup-shared bytes of the [lred_partials_*] arrays a generated kernel declares. An
   element type other than float/double reads as an impossible count, so the claim fails. *)
let declared_partial_bytes src =
  List.sum
    (module Int)
    (String.split_lines src)
    ~f:(fun line ->
      let line = String.strip line in
      match String.substr_index line ~pattern:"lred_partials_" with
      | Some i when String.is_suffix line ~suffix:"];" && not (String.mem line '=') -> (
          let ty = List.last_exn (String.split (String.rstrip (String.prefix line i)) ~on:' ') in
          let lb = String.index_exn line '[' and rb = String.rindex_exn line ']' in
          let slots = Int.of_string (String.sub line ~pos:(lb + 1) ~len:(rb - lb - 1)) in
          match ty with "float" -> 4 * slots | "double" -> 8 * slots | _ -> -1_000_000)
      | _ -> 0)

let () =
  printf "--- leg 11: the schedule's memory estimate counts the partials the kernel declares ---\n";
  let host_capabilities = Context.codegen_capabilities (Lazy.force L.base_ctx) in
  let estimate ?(capabilities = host_capabilities) name =
    S.workgroup_memory_bytes ~capabilities (Hashtbl.find_exn scheduled_by_name name)
    - S.workgroup_memory_bytes ~capabilities:Ir.Backend_intf.no_codegen_capabilities
        (Hashtbl.find_exn scheduled_by_name name)
  in
  let admits ?(capabilities = host_capabilities) name bytes =
    match
      S.check_hardware_limits ~name
        ~limits:{ Ir.Backend_intf.no_hardware_limits with max_workgroup_memory_bytes = Some bytes }
        ~capabilities
        (Hashtbl.find_exn scheduled_by_name name)
    with
    | () -> true
    | exception Utils.User_error _ -> false
  in
  (* On every backend: the estimate is exactly what the emitted kernel declares (none on cc). *)
  List.iter
    [
      "lred_coop32";
      "lred_dup32";
      "lred_coop16r";
      "lred_multi64";
      "lred_multi128";
      "lred_coop64r";
      "lred_guard_uniform64";
      "lred_guard_flag64";
      "lred_guard_unrolled64";
    ] ~f:(fun name ->
      p
        (Printf.sprintf "%s: the estimate counts exactly the partials the emitted kernel declares"
           name)
        (estimate name = declared_partial_bytes (Generated.read name)));
  (* On the GPU backends, the boundaries: 2 f32 slots for 64 lanes, 4 for 128, none within one
     simdgroup or for a serial site. *)
  List.iter
    [
      ("lred_multi64", 8);
      ("lred_multi128", 16);
      ("lred_guard_uniform64", 8);
      ("lred_coop32", 0);
      ("lred_guard_flag64", 0);
    ]
    ~f:(fun (name, bytes) ->
      gated ~when_:gpu ~on:backend_name
        (Printf.sprintf "%s: %d bytes of partials, admitted at that limit%s" name bytes
           (if bytes > 0 then " and refused one byte below it" else ""))
        (estimate name = bytes && admits name bytes && (bytes = 0 || not (admits name (bytes - 1))));
      (* The structural half (gh-ocannl-1626): per-PR CI runs cc, whose dialect declares no
         partials, so the boundaries above are skipped there; the same schedules are judged here
         under a GPU-like dialect's derived capabilities ([Ll_test.gpu_like_capabilities]). *)
      let capabilities = Ll_test.gpu_like_capabilities () in
      p
        (Printf.sprintf
           "%s (structural): under a GPU-like dialect, %d bytes of partials, admitted at that \
            limit%s"
           name bytes
           (if bytes > 0 then " and refused one byte below it" else ""))
        (estimate ~capabilities name = bytes
        && admits ~capabilities name bytes
        && (bytes = 0 || not (admits ~capabilities name (bytes - 1)))))

(* gh-ocannl-1334: the single-simdgroup butterfly inserts no barrier, but its shuffles need every
   lane of the warp. [Low_level.inserted_collectives] lists it only under warp-uniform control, the
   listing the renderer takes it by; elsewhere every lane loops the reduction itself. *)
let () =
  printf "--- leg 12: the butterfly only under warp-uniform control ---\n";
  let case = dk_nest ~guard:`Uniform ~name:"lred_guard_uniform32" ~e_n:32 ~d_n:32 () in
  let scheduled = hand_schedule case in
  p
    "lred_guard_uniform32: the validator's notion lists the butterfly at 32-lane shuffles, \
     uniform, and admits it"
    ((match LL.inserted_collectives ~reassociable ~warp_size:32 scheduled.LL.llc with
       | [ { LL.ic_form = LL.Lane_all_reduce_butterfly; ic_uniform = true; ic_index; _ } ] ->
           Ir.Indexing.equal_symbol ic_index case.e_sym
       | _ -> false)
    && validator_admits_at_32 scheduled);
  let got = List.hd_exn (L.execute ~name:case.name scheduled ~seed:case.seed ~read:[ case.k_tn ]) in
  p_all2 "lred_guard_uniform32: every cell of K holds the serial reference's exact value" got
    case.expected ~f:Float.equal;
  (* At one simdgroup the all-reduce is the butterfly. *)
  let claim = "lred_guard_uniform32: the emitted kernel spells the all-reduce" in
  if gpu then Generated.assert_emits ~routine:case.name ~contains:all_reduce_marker claim
  else skipped ~backend:backend_name claim;
  (* gh-ocannl-1463: the divergent-flag fixture writing an outer local in a [Workgroup] loop is
     refused by [parallel_violation] under [not fork_join] (and on GPU compile). *)
  let div32 =
    dk_nest ~guard:`Lane_flag ~flag_below:16 ~name:"lred_guard_lane_div32" ~e_n:32 ~d_n:32 ()
  in
  let div32_scheduled = hand_schedule ~extra_lanes:(Option.to_list div32.flag_lane) div32 in
  p "lred_guard_lane_div32: writing an outer flag local inside a Workgroup loop is refused"
    (match
       LL.parallel_violation ~warp_size:32 ~reassociable ~fork_join:false
         (Ll_test.sealed div32_scheduled).LL.optimize_ctx.placements div32_scheduled.LL.llc
     with
    | Some (LL.Outer_local_write_in_hardware_loop { loop; axis = LL.Workgroup; _ }) ->
        Option.equal Ir.Indexing.equal_symbol div32.flag_lane (Some loop)
    | _ -> false);
  (* Data-read [Get_local flag] initialized outside the workgroup loop: [uniform_scalar] declines
     the butterfly and the emitted kernel runs the serial loop with exact CPU/GPU parity. *)
  let case = dk_nest ~guard:`Data_flag ~name:"lred_guard_flag32" ~e_n:32 ~d_n:32 () in
  let scheduled = hand_schedule case in
  p "lred_guard_flag32: the reduction is a lane all-reduce site"
    (match sites scheduled with
    | [ site ] -> Ir.Indexing.equal_symbol site.LL.lar_index case.e_sym
    | _ -> false);
  p_empty
    "lred_guard_flag32: the validator's notion lists no lane collective for the site at 32-lane \
     shuffles"
    ~over:(sites scheduled)
    (LL.inserted_collectives ~reassociable ~warp_size:32 scheduled.LL.llc);
  p "lred_guard_flag32: the validator admits the serial fallback at 32-lane shuffles"
    (validator_admits_at_32 scheduled);
  let unguarded = dk_nest ~name:"lred_guard_flag32_ref" ~e_n:32 ~d_n:32 () in
  p_exists "lred_guard_flag32: the data guard skips some queries, changing the reference values"
    (List.zip_exn (Array.to_list case.expected) (Array.to_list unguarded.expected))
    ~f:(fun (a, b) -> not (Float.equal a b));
  let got = List.hd_exn (L.execute ~name:case.name scheduled ~seed:case.seed ~read:[ case.k_tn ]) in
  p_all2 "lred_guard_flag32: every cell of K holds the serial reference's exact value" got
    case.expected ~f:Float.equal;
  let omits = "lred_guard_flag32: the emitted kernel does not spell the all-reduce" in
  let loops = "lred_guard_flag32: the emitted kernel loops the reduction in every lane" in
  let leg = Verdict.leg ~when_:gpu ~on:backend_name () in
  in_leg ~leg omits (fun label ->
      Generated.assert_omits ~routine:case.name ~contains:all_reduce_marker label);
  in_leg ~leg loops (fun label ->
      let ident = Ir.Indexing.symbol_ident case.e_sym in
      p label (String.is_substring (Generated.read case.name) ~substring:(" " ^ ident ^ " = 0;")))
