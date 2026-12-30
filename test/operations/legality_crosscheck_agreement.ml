(* gh-ocannl-3166: where the two legality analyses and the two contraction matchers differ under
   [legality_crosscheck], each difference reduced to its smallest program.

   1. Scratch containment is a question about a whole kernel. Schedule-aware fission also asks the
   GPU preset about statement groups it only measures, whose scratch may be zeroed outside them: "no
   prior writes" is true there and no defect. A kernel that lost its zero must still raise.

   2. A contraction whose operand reads a tensor inside a [Local_scope] is not the two-operand
   product the rest of it looks like. The relation-based matcher, the one production uses, declines
   it; the procedural one did not see the read.

   3. The affine query accepts more than the agreement rules, for the one reason
   {!Ir.Affine.pinned_by_position} states: such an acceptance is silent, and any other raises. The
   accepted programs are executed against their unscheduled form.

   4. gh-ocannl-3188: a difference met inside a tuner search leaves the search, also where an
   ordinary exception raised at the same place is one candidate's decline. *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
module LL = Ir.Low_level
module Sched = Ir.Schedule
module Tn = Ir.Tnode
module Generated = Test_utils.Generated
open Ll_test
open Verdict.Claims

let backend_name = "cc"
let () = Unix.putenv "OCANNL_LEGALITY_CROSSCHECK" "true"

(* The mode in which a search contains an exception nothing classifies: section 4. *)
let () = Unix.putenv "OCANNL_STRICT_FAILURE_CLASSIFICATION" "false"
let () = Utils.settings.output_debug_files_in_build_directory <- true
let () = Generated.init ~backend_name
let () = p "the crosscheck is active" (Lazy.force Ir.Affine.crosscheck_enabled)
let mk = node_factory ~first_id:3166000 ~dims:[| 1 |] ()
let node label dims = mk ~dims label

(* The difference [f] raised, if any; its text goes to the log. *)
let divergence f =
  match f () with
  | _ -> None
  | exception Ir.Affine.Crosscheck_divergence msg ->
      Stdio.eprintf "%s (not part of the golden)\n%!" msg;
      Some msg

(* The one divergence section 1 is about, by its site and witness. *)
let containment_divergence f =
  Option.exists (divergence f) ~f:(fun msg ->
      String.is_substring msg ~substring:"schedule per-thread scratch containment"
      && String.is_substring msg ~substring:"no prior writes")

let () =
  Stdio.printf "\n=== scratch containment: fission's probes are not kernels ===\n";
  let n = 64 and m = 8 in
  let limits = Ir.Backend_intf.no_hardware_limits in
  let gpu o = Sched.default_gpu ~min_parallel:1 ~limits o in
  let nest f =
    let i = sym () and j = sym () in
    loop_n i n (loop_n j m (f i j))
  in
  let accumulate s x =
    let i = sym () and j = sym () and k = sym () in
    let cell = [| iter i; iter j |] in
    loop_n i n
      (loop_n j m (loop_n k n (set s cell (add (get s cell) (get x [| iter k; iter j |])))))
  in
  let copy out s = nest (fun i j -> set out [| iter i; iter j |] (get s [| iter i; iter j |])) in
  let segments o =
    (Sched.fission ~keep_mapping:(Sched.mapping_probe gpu) ~preset:gpu
       ~zero_sched:(Sched.zero_expansion ~limits) ~static_indices:[] o)
      .tuples
    |> List.map ~f:(fun (_, pre, _, _) -> pre)
  in
  let accumulates tn (o : LL.optimized) = count_get o tn > 0 && count_set o tn > 0 in
  (* The accumulation is probed alone: a nest writing only scratch, hence no parallel chain. *)
  (let x = node "x" [| n; m |] and s = node "s" [| n; m |] and out = node "out" [| n; m |] in
   let o =
     optimize ~materialized:[ x; out ] ~locals:[ s ] ~never_virtual:[ s ] ~name:"lca_alone"
       (LL.unflat_lines [ zero s; accumulate s x; copy out s ])
   in
   p "accumulation probed without its zero: s is scratch"
     (not (Tn.equal_decision (Tn.Placements.seal_node o.LL.optimize_ctx.placements s) Tn.On_device));
   p_exists "accumulation probed without its zero: fission completes" (segments o)
     ~f:(accumulates s));
  (* The zero joins the segment of the nests before it, and the accumulation starts the next: the
     probe holds the consumer too, whose chain is a real one. *)
  let x = node "x1" [| n; m |] and y = node "y1" [| n; m |] in
  let s = node "s1" [| n; m |] and out = node "out1" [| n; m |] in
  let o =
    optimize ~materialized:[ x; y; out ] ~locals:[ s ] ~never_virtual:[ s ] ~name:"lca_cut"
      (LL.unflat_lines
         [
           nest (fun i j -> set x [| iter i; iter j |] (tag i j));
           zero s;
           nest (fun i j -> set y [| iter i; iter j |] (tag j i));
           accumulate s x;
           copy out s;
         ])
  in
  let segs = segments o in
  p "zero cut from its accumulation: fission completes with several segments" (List.length segs > 1);
  p_exists "zero cut from its accumulation: they land in different segments" segs ~f:(fun seg ->
      accumulates s seg
      && not
           (List.exists (LL.flat_lines [ seg.LL.llc ]) ~f:(function
             | LL.Zero_out tn -> Tn.equal tn s
             | _ -> false)));
  (* The same two statements as a kernel to annotate: the scratch really is read uninitialized. *)
  let lost_zero =
    let stmts = LL.nonempty_stmts o.LL.llc in
    { o with LL.llc = LL.unflat_lines (List.drop stmts (List.length stmts - 2)) }
  in
  p "a kernel that lost its zero: the accumulation is there" (accumulates s lost_zero);
  p "a kernel that lost its zero still raises" (containment_divergence (fun () -> gpu lost_zero));
  p "and raises again after a probe has returned"
    (ignore (segments o : LL.optimized list);
     containment_divergence (fun () -> gpu lost_zero))

let () =
  Stdio.printf "\n=== matchers: a tensor read inside a scope is an operand ===\n";
  let n = 8 in
  let sq label = node label [| n; n |] in
  let a = sq "a" and b = sq "b" and h = sq "h" and v = sq "v" in
  let product ?(factor = fun _ _ -> None) d =
    let i = sym () and j = sym () and k = sym () in
    let cell = [| iter i; iter j |] in
    let lhs = get a [| iter i; iter k |] in
    let lhs = Option.value_map (factor i k) ~default:lhs ~f:(fun s -> mul s lhs) in
    loop_n i n
      (loop_n j n
         (loop_n k n (set d cell (add (get d cell) (mul lhs (get b [| iter k; iter j |]))))))
  in
  let hidden i k = Some (scope v (get h [| iter i; iter k |])) in
  let constant _ _ = Some (scope v (c 3.)) in
  let finds d llc =
    Option.exists (Autotune.detect_matmul llc) ~f:(fun site ->
        Tn.equal site.m_d d && Tn.equal site.m_a a && Tn.equal site.m_b b)
  in
  let d = sq "d" and d' = sq "d'" in
  p "matmul: a plain product is found" (finds d (product d));
  p "matmul: a scope that reads no tensor hides nothing" (finds d (product ~factor:constant d));
  p "matmul: a tensor read inside a scope refuses the site"
    (Option.is_none (Autotune.detect_matmul (product ~factor:hidden d)));
  p "matmul: the search goes on to a later plain product"
    (finds d' (LL.unflat_lines [ product ~factor:hidden d; product d' ]));
  let w = 3 and channels = 8 in
  let x = node "cx" [| n + w - 1; channels |] and hx = node "ch" [| n + w - 1; channels |] in
  let kernel = node "ck" [| w; channels; channels |] and cd = node "cd" [| n; channels |] in
  let conv ~scoped =
    let o = sym () and oc = sym () and k = sym () and ic = sym () in
    let cell = [| iter o; iter oc |] and window = [| aff [ (1, o); (1, k) ] 0; iter ic |] in
    let input = get x window in
    let input = if scoped then mul (scope v (get hx window)) input else input in
    loop_n o n
      (loop_n oc channels
         (loop_n k w
            (loop_n ic channels
               (set cd cell
                  (add (get cd cell) (mul input (get kernel [| iter k; iter ic; iter oc |])))))))
  in
  p "conv: a plain convolution is found"
    (Option.exists
       (Autotune.detect_conv (conv ~scoped:false))
       ~f:(fun site -> Tn.equal site.c_d cd));
  p "conv: a tensor read inside a scope refuses the site"
    (Option.is_none (Autotune.detect_conv (conv ~scoped:true)))

(* [llc] scheduled by [schedule], executed against its unscheduled form: the scheduled code, its
   generated source, and those of [locals] it kept as scratch. A difference met while scheduling or
   compiling it raises. *)
let executed ~leg ~name ~stored:nodes ?(locals = []) ~read ~schedule llc =
  let o =
    optimize ~requests:(List.concat_map nodes ~f:stored) ~materialized:nodes ~never_virtual:locals
      ~name llc
  in
  let o = { o with LL.optimize_ctx = place_all o.LL.optimize_ctx locals Tn.Local } in
  let run name o =
    execute_then ~ctx:(Context.cpu ()) ~name o ~seed:[] ~read:[ read ] (fun ctx _ got ->
        (List.hd_exn got, List.filter locals ~f:(linked_local ctx)))
  in
  let scheduled = Sched.apply (schedule o) o in
  let got, scratch = run name scheduled in
  let source = Generated.read name in
  let want, _ = run (name ^ "_serial") o in
  pf_all2 "%s: the scheduled kernel computes the unscheduled one's values" leg got want
    ~f:Float.equal;
  (scheduled.LL.llc, source, scratch)

let grids llc = count_stmt llc ~f:(function LL.For_loop { axis = Grid; _ } -> true | _ -> false)

let () =
  Stdio.printf "\n=== pinned acceptances are silent, others raise ===\n";
  let gpu o = Sched.default_gpu ~min_parallel:1 ~limits:Ir.Backend_intf.no_hardware_limits o in
  (let n = 8 in
   let a = node "da" [| n; n |] and d = node "dd" [| n |] in
   let i = sym () and j = sym () and k = sym () in
   let llc, _, _ =
     executed ~leg:"diagonal" ~name:"lca_diagonal" ~stored:[ a; d ] ~read:d ~schedule:gpu
       (LL.unflat_lines
          [
            loop_n i n (loop_n j n (set a [| iter i; iter j |] (tag i j)));
            loop_n k n (set d [| iter k |] (mul (get a [| iter k; iter k |]) (c 3.)));
          ])
   in
   p "diagonal: both nests are annotated" (grids llc = 2));
  (let n = 3 and m = 2 in
   let t = node "tt" [| n; n + m - 1 |] and r = node "tr" [| n; n + m - 1 |] in
   let i = sym () and j = sym () and k = sym () and l = sym () in
   let p' = sym () and q = sym () in
   let llc, _, _ =
     executed ~leg:"triangular" ~name:"lca_triangular" ~stored:[ t; r ] ~read:r ~schedule:gpu
       (LL.unflat_lines
          [
            (* Per cell: the bare zero of a materialized node bails the analysis. *)
            loop_n p' n (loop_n q (n + m - 1) (set t [| iter p'; iter q |] (c 0.)));
            loop_n i n (loop_n j m (set t [| iter i; aff [ (1, i); (1, j) ] 0 |] (tag i j)));
            loop_n k n
              (loop_n l
                 (n + m - 1)
                 (set r [| iter k; iter l |] (add (get t [| iter k; iter l |]) (c 1.))));
          ])
   in
   p "triangular: all three nests are annotated" (grids llc = 3));
  (let blocks = 8 and size = 16 and m = 256 in
   let n = blocks * size in
   let s = node "bs" [| n; m |] and out = node "bo" [| n; m |] in
   let b = sym () and t = sym () and j = sym () and t' = sym () and j' = sym () in
   let row t = aff [ (size, b); (1, t) ] 0 in
   let value = add (c 1.) (add (mul (c 1000.) (embed_idx (row t))) (embed j)) in
   let llc, source, scratch =
     executed ~leg:"split blocks" ~name:"lca_blocks" ~stored:[ out ] ~locals:[ s ] ~read:out
       ~schedule:(fun _ -> [ Sched.Retype { axis = b; ty = LL.Grid } ])
       (loop_n b blocks
          (LL.unflat_lines
             [
               loop_n t size (loop_n j m (set s [| row t; iter j |] value));
               loop_n t' size
                 (loop_n j' m
                    (set out [| row t'; iter j' |] (mul (get s [| row t'; iter j' |]) (c 2.))));
             ]))
   in
   let leg =
     Verdict.leg ~aggregation:`Environment
       ~when_:(Context.Cc_backend.pool_parallel_grid ())
       ~on:"a host with no parallel-Grid runtime" ()
   in
   p "split blocks: the row block is scratch" (List.mem scratch s ~equal:Tn.equal);
   in_leg ~leg "split blocks: the block loop renders on the pool" (fun label ->
       p label (grids llc = 1 && String.is_substring source ~substring:"Pool-backed Grid rendering")));
  (* The writer fills columns 2 and 3, the reader takes 0 and 1 of the other row: no common cell, so
     the query is right, but no axis pins the thread. *)
  let a = node "ua" [| 2; 4 |] and b = node "ub" [| 2; 2 |] in
  let i = sym () and j = sym () and k = sym () and l = sym () in
  let o =
    optimize ~materialized:[ a; b ] ~name:"lca_disjoint"
      (LL.unflat_lines
         [
           loop_n i 2 (loop_n j 2 (set a [| iter i; aff [ (1, j) ] 2 |] (tag i j)));
           loop_n k 2
             (loop_n l 2 (set b [| iter k; iter l |] (get a [| aff [ (-1, k) ] 1; iter l |])));
         ])
  in
  p "disjoint cells: the query's acceptance raises, naming the site and the node"
    (Option.exists
       (divergence (fun () -> Sched.aligned_chains o))
       ~f:(fun msg ->
         String.is_substring msg ~substring:"schedule cross-nest alignment"
         && String.is_substring msg ~substring:"the affine query accepts"
         && String.is_suffix msg ~suffix:"; context: ua"))

let () =
  Stdio.printf "\n=== a difference leaves a tuner search ===\n";
  let rows = 8 and cols = 128 in
  let a =
    TDSL.ndarray
      (Array.init (rows * cols)
         ~f:(cycle_flat ~dims:[| rows; cols |] ~modulus:11 ~offset:(-2.5) ~stride:0.5))
      ~label:[ "lca_ta" ] ~output_dims:[ rows; cols ] ()
  in
  let%op y = a ++ "ij => i" in
  let comp = Train.forward y in
  (* How a search ends whose first candidate with a schedule op, past the baseline, runs [fault]
     before that op. Only that one: the routine the search ships applies a schedule too. *)
  let search fault =
    let armed = ref false and reached = ref false in
    let outcome =
      Sched.with_transform_fault
        (fun _ ->
          if !armed && not !reached then (
            reached := true;
            fault ());
          Ok ())
        (fun () ->
          Autotune.Seam.with_value Autotune.on_candidate_attempt
            (fun label -> armed := not (String.equal label "baseline"))
            (fun () ->
              match
                Autotune.tune ~name:"lca_tuned" ~log:false ~beam_width:1 ~rounds:0 ~repeats:1
                  ~cache_dir:"" (Context.cpu ()) comp Ir.Indexing.Empty
              with
              | _ -> `Completed
              | exception Ir.Affine.Crosscheck_divergence _ -> `Diverged
              | exception Invalid_argument _ -> `Refused))
    in
    (!reached, outcome)
  in
  let differs ~explained () =
    Ir.Affine.crosscheck ~site:"lca search"
      ~context:(fun () -> "test")
      ~procedural_safe:(fun () -> false)
      ~explained:(fun () -> explained)
      ~query_safe:true ~witness:""
  in
  let ends fault expected =
    match (search fault, expected) with
    | (true, `Completed), `Completed | (true, `Diverged), `Diverged -> true
    | _ -> false
  in
  p "an ordinary exception in a candidate's transform is contained: the search completes"
    (ends (fun () -> invalid_arg "an ordinary failure") `Completed);
  p "an explained difference there: the search completes"
    (ends (differs ~explained:true) `Completed);
  p "an unexplained difference there leaves the search" (ends (differs ~explained:false) `Diverged)
