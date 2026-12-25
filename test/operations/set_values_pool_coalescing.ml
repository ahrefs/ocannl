(* Regression test for gh-ocannl-1125/1172/1204/1328/2694: transfers of nodes no routine has linked
   yet share pools.

   Loading parameters with [Transfer.put] before the first compile -- restoring a checkpoint into a
   fresh context, or a benchmark injecting fixture weights -- reaches [Backend.init_from_host] for
   every node, because none of them is in the context yet. That used to give each node a pool of its
   own, so a routine reading more of them than Metal binds per kernel (published as
   [hardware_limits.max_bound_pools]) could not link at all: [bench_gpt]'s training step failed with
   "routine needs 20 distinct pools". They are now bump-packed into the context lifecycle's upload
   arenas, whose capacities double; since BE-26 every slab of a backend has one storage mode, so
   uploads with different [Tnode.memory_mode_intent] share the same arenas, including spare room in
   an existing arena (gh-ocannl-2694).

   [n] nodes of one size are uploaded one [set_values] at a time, then one routine reads all of them
   (both uniform [On_device] parameters and mixed [None] / [On_device] / [Never_virtual] intents).
   The claims, on every backend: - the uploads took at most [1 + ceil(log2 n)] working pools (the
   doubling policy's bound; the regression is [n] of them, or one sequence per intent), holding at
   most twice the bytes uploaded; - a [None]-intent upload reuses spare capacity in an [On_device]
   arena with no new pool or bytes; - the routine computes the sum of all of them, and every node
   reads back what was uploaded (distinct per node and per element, so an overlap or a wrong offset
   shows); - pool-mates outlive a released child: a context compiled from the uploads' context gets
   arenas of its own for ITS uploads, so releasing it frees nothing the parent's routine reads. And
   on Metal only, where the binding budget exists: the routine linked. *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
open Verdict.Claims

let backend_name = String.lowercase (Utils.get_global_arg ~arg_name:"backend" ~default:"")

let () =
  Stdio.eprintf "set_values_pool_coalescing: backend=%s (not part of the golden)\n%!" backend_name

(* Exercise the same packing, sibling ownership, failure and tail reclamation scenarios through both
   transfer entry points. The temporary source has the same backend as the destination, so
   [Context.copy] reaches [init_from_device], including on a one-device Metal machine. *)
let binding_budget =
  let ctx = Context.auto () in
  let budget = (Context.hardware_limits ctx).max_bound_pools in
  Context.release ctx;
  gated
    ~when_:(String.equal backend_name "metal")
    ~on:backend_name "Metal publishes a positive pool binding budget"
    (Option.value_map budget ~default:false ~f:(fun budget -> budget > 0));
  budget

module Suite (Transfer : sig
  val put : Context.t -> Ir.Tnode.t -> float array -> Context.t
end) =
struct
  (* More nodes than the published binding budget, with room to spare. *)
  let n = Option.value_map binding_budget ~default:24 ~f:(fun budget -> budget + 8)
  let len = 64

  (* Distinct per parameter and per element, and integers: [case_packing] derives from them that the
     routine's sums are exact in single precision. *)
  let value k i = Float.of_int ((k * 1000) + i + 1)
  let values k = Array.init len ~f:(value k)
  let ceil_log2 m = if m <= 1 then 0 else Int.ceil_log2 m

  let run_packing ~prefix ~routine_prefix ~mk_node ~with_child_check ?(check_nodes = fun _ -> ()) ()
      =
    let module AC = Ir.Alloc_census in
    Tensor.unsafe_reinitialize ();
    let zeros =
      Ir.Ndarray.init_array ~debug:routine_prefix Ir.Ops.single ~dims:[| len |] ~padding:None
    in
    let params = List.init n ~f:(mk_node ~zeros) in
    check_nodes params;
    let label s = if String.is_empty prefix then s else prefix ^ ": " ^ s in
    let%op sum = List.reduce_exn params ~f:(fun a b -> a + b) in
    Train.set_materialized sum.Tensor.value;
    let before = AC.snapshot () in
    let ctx = Context.auto () in
    let ctx =
      List.foldi params ~init:ctx ~f:(fun k ctx p -> Transfer.put ctx p.Tensor.value (values k))
    in
    let after = AC.snapshot () in
    let pools = after.live_working_pools - before.live_working_pools in
    let bytes = after.live_working_bytes - before.live_working_bytes in
    let uploaded =
      List.sum
        (module Int)
        params
        ~f:(fun p -> Ir.Tnode.num_elems p.Tensor.value * Ir.Ops.prec_in_bytes Ir.Ops.single)
    in
    Stdio.eprintf "%s: %d pools, %d bytes for %d uploaded (not part of the golden)\n%!"
      (if String.is_empty prefix then "uploads" else prefix)
      pools bytes uploaded;
    pf "%s%d uploads took at most 1 + ceil(log2 %d) working pools"
      (if String.is_empty prefix then "" else prefix ^ ": ")
      n n
      (pools <= 1 + ceil_log2 n);
    p (label "the uploads' pools hold at most twice the bytes uploaded") (bytes <= 2 * uploaded);
    let uploaded_ctx = ctx in
    let sum_name = routine_prefix ^ "_sum" in
    let linked =
      match Context.compile ~name:sum_name ctx (Train.forward sum) Ir.Indexing.Empty with
      | linked -> Ok linked
      | exception Utils.User_error msg -> Error msg
    in
    gated
      ~when_:(String.equal backend_name "metal")
      ~on:backend_name
      (label "the routine reading every upload linked within Metal's pool binding budget")
      (Result.is_ok linked);
    let ctx, routine =
      match linked with
      | Ok linked -> linked
      | Error msg -> failwith (sum_name ^ " did not link: " ^ msg)
    in
    let ctx = Context.run ctx routine in
    (* The premise of [Float.equal] below: each cell of [sum] adds one value of every parameter, and
       every partial sum of those, in any association, is exact in f32. *)
    p_all
      (label "every partial sum of every cell's uploads is exact in f32")
      (List.init len ~f:(fun i -> List.init n ~f:(fun k -> value k i)))
      ~f:(Ll_test.exact_partials ~sig_bits:(Ir.Ops.significand_bits Ir.Ops.single));
    let expected_sum =
      Array.init len ~f:(fun i ->
          List.sum (module Float) (List.init n ~f:Fn.id) ~f:(fun k -> value k i))
    in
    p_all2
      (label "the routine sums every upload")
      (Context.get_values ctx sum.Tensor.value)
      expected_sum ~f:Float.equal;
    let reads_back ctx k p =
      Array.equal Float.equal (Context.get_values ctx p.Tensor.value) (values k)
    in
    p_alli (label "every parameter reads back its own upload") params ~f:(reads_back ctx);
    if with_child_check then (
      (* A child lifecycle uploading a node of its own: that upload must land in the child's arena,
         not in a parent arena the child's release would then free under the parameters. *)
      let extra =
        TDSL.wrap_param ~l:(routine_prefix ^ "_extra") ~o:[ len ] (zeros ~f:(fun _ -> 0.)) ()
      in
      let%op probe = sum + 1 in
      let child_ctx, _probe =
        Context.compile ~name:(routine_prefix ^ "_probe") ctx (Train.forward probe)
          Ir.Indexing.Empty
      in
      let child_ctx = Transfer.put child_ctx extra.Tensor.value (values n) in
      p
        (label "the child reads back its own upload")
        (Array.equal Float.equal (Context.get_values child_ctx extra.Tensor.value) (values n));
      Context.release child_ctx;
      let ctx = Context.run ctx routine in
      p_all2
        (label "after the child's release the routine still sums every upload")
        (Context.get_values ctx sum.Tensor.value)
        expected_sum ~f:Float.equal;
      p_alli
        (label "after the child's release every parameter still reads back its own upload")
        params ~f:(reads_back ctx));
    Context.release ctx;
    Context.release uploaded_ctx;
    if not with_child_check then
      let after = AC.snapshot () in
      p
        (label "releasing the upload contexts leaves no working pools or context owners")
        (after.live_working_pools = before.live_working_pools
        && after.live_working_bytes = before.live_working_bytes
        && AC.unreleased_contexts after = AC.unreleased_contexts before)

  (* Parameters the way [bench_gpt] builds its fixture-backed weights: a host init, no init code. *)
  let case_packing () =
    run_packing ~prefix:"" ~routine_prefix:"svpc" ~with_child_check:true
      ~mk_node:(fun ~zeros k ->
        TDSL.wrap_param ~l:(Printf.sprintf "svpc_p%d" k) ~o:[ len ] (zeros ~f:(fun _ -> 0.)) ())
      ()

  (* Sibling values of one lifecycle (review round 1): [a] extends a fresh root with three uploads,
     the third minting an arena with room to spare, and [b] uploads one node into the same ROOT. [b]
     does not hold [a]'s tenants, so it must not bump into [a]'s arena: releasing [a] frees the
     arenas its uploads live in, and [b]'s own upload has to survive that. *)
  let case_root_siblings () =
    let zeros =
      Ir.Ndarray.init_array ~debug:"svpc_sib" Ir.Ops.single ~dims:[| len |] ~padding:None
    in
    let fresh l = TDSL.wrap_param ~l ~o:[ len ] (zeros ~f:(fun _ -> 0.)) () in
    let xs = List.init 3 ~f:(fun k -> fresh (Printf.sprintf "svpc_sib_x%d" k)) in
    let y = fresh "svpc_sib_y" in
    let root = Context.auto () in
    let a =
      List.foldi xs ~init:root ~f:(fun k ctx x -> Transfer.put ctx x.Tensor.value (values k))
    in
    let b = Transfer.put root y.Tensor.value (values 7) in
    Context.release a;
    p "a sibling's upload survives the other sibling's release"
      (Array.equal Float.equal (Context.get_values b y.Tensor.value) (values 7));
    Context.release b

  (* gh-ocannl-1173: both siblings inherit uploaded data, including a pool that one sibling can
     extend. The other branch gets its own arena. Assert the pool-table census in both orders, then
     inject a failure after retiring shared references but before freeing the private pool. *)
  let sibling_release ~reverse ~fail =
    let module AC = Ir.Alloc_census in
    let module FI = Ir.Resource_fault_injection in
    let zeros =
      Ir.Ndarray.init_array ~debug:"svpc_refs" Ir.Ops.single ~dims:[| len |] ~padding:None
    in
    let fresh l = TDSL.wrap_param ~l ~o:[ len ] (zeros ~f:(fun _ -> 0.)) () in
    let shared = List.init 3 ~f:(fun k -> fresh (Printf.sprintf "svpc_shared%d" k)) in
    let x = fresh "svpc_left" and y = fresh "svpc_right" in
    let before = AC.snapshot () in
    let root = Context.auto () in
    let parent =
      List.foldi shared ~init:root ~f:(fun k ctx p -> Transfer.put ctx p.Tensor.value (values k))
    in
    let a = Transfer.put parent x.Tensor.value (values 8) in
    let b = Transfer.put parent y.Tensor.value (values 9) in
    let held = AC.snapshot () in
    let prefix =
      if fail then "failed sibling release" else if reverse then "right first" else "left first"
    in
    let claim name value = p (prefix ^ ": " ^ name) value in
    claim "siblings hold exactly four working pools"
      (held.live_working_pools - before.live_working_pools = 4);
    let first, remaining, node, expected_freed = if reverse then (b, a, x, 1) else (a, b, y, 0) in
    if fail then (
      let hits = ref 0 in
      let raised =
        match
          FI.with_callback
            (fun point ->
              if FI.equal_point point FI.Finalize_before_free then (
                Int.incr hits;
                failwith "svpc injected free failure"))
            ~f:(fun () -> Context.release first)
        with
        | () -> false
        | exception Failure msg -> String.equal msg "svpc injected free failure"
      in
      claim "failure occurs before the private pool free" (raised && !hits = 1);
      let failed = AC.snapshot () in
      claim "failed cleanup frees no pool and commits no context release"
        (failed.pools_freed = held.pools_freed && failed.contexts_released = held.contexts_released));
    Context.release first;
    let after_first = AC.snapshot () in
    claim "first release frees only its private pools"
      (after_first.pools_freed - held.pools_freed = expected_freed
      && held.live_working_pools - after_first.live_working_pools = expected_freed);
    p_alli (prefix ^ ": every shared upload survives the first release") shared ~f:(fun k p ->
        Array.equal Float.equal (Context.get_values remaining p.Tensor.value) (values k));
    claim "the remaining sibling's own upload survives"
      (Array.equal Float.equal
         (Context.get_values remaining node.Tensor.value)
         (values (if reverse then 8 else 9)));
    Context.release first;
    claim "releasing the first sibling twice changes no census state"
      (AC.equal after_first (AC.snapshot ()));
    Context.release remaining;
    let after = AC.snapshot () in
    claim "the last release frees all four pools exactly once"
      (after.pools_freed - held.pools_freed = 4
      && after.live_working_pools = before.live_working_pools
      && after.live_working_bytes = before.live_working_bytes);
    claim "both independent leaves are retired"
      (AC.unreleased_contexts after = AC.unreleased_contexts before);
    Context.release remaining;
    claim "the last release is idempotent" (AC.equal after (AC.snapshot ()))

  let case_shared_siblings () =
    sibling_release ~reverse:false ~fail:false;
    sibling_release ~reverse:true ~fail:false;
    sibling_release ~reverse:true ~fail:true

  (* Review round 1: an abandoned sibling must not pin an arena's last tenant. Repeatedly fork after
     appending to the current tail, then retire that append's owner. The surviving uploads should
     reuse restored tails and stay within Metal's binding budget. *)
  let case_retired_tails () =
    let module AC = Ir.Alloc_census in
    let zeros =
      Ir.Ndarray.init_array ~debug:"svpc_tail" Ir.Ops.single ~dims:[| len |] ~padding:None
    in
    let fresh l = TDSL.wrap_param ~l ~o:[ len ] (zeros ~f:(fun _ -> 0.)) () in
    let initial = List.init 3 ~f:(fun k -> fresh (Printf.sprintf "svpc_tail_initial%d" k)) in
    let survivors = List.init n ~f:(fun k -> fresh (Printf.sprintf "svpc_tail_live%d" k)) in
    let before = AC.snapshot () in
    let ctx =
      List.foldi initial ~init:(Context.auto ()) ~f:(fun k ctx p ->
          Transfer.put ctx p.Tensor.value (values k))
    in
    let ctx =
      List.foldi survivors ~init:ctx ~f:(fun k ctx live ->
          let abandoned = fresh (Printf.sprintf "svpc_tail_abandoned%d" k) in
          let discard = Transfer.put ctx abandoned.Tensor.value (values (k + 100)) in
          let survivor = Transfer.put ctx live.Tensor.value (values (k + 3)) in
          Context.release discard;
          survivor)
    in
    let held = AC.snapshot () in
    let params = initial @ survivors in
    p "repeated sibling retirement preserves logarithmic upload pool growth"
      (held.live_working_pools - before.live_working_pools <= 2 + ceil_log2 (List.length params));
    p_alli "every surviving upload remains intact after repeated sibling retirement" params
      ~f:(fun k p -> Array.equal Float.equal (Context.get_values ctx p.Tensor.value) (values k));
    let%op sum = List.reduce_exn params ~f:(fun a b -> a + b) in
    Train.set_materialized sum.Tensor.value;
    let compiled, routine =
      Context.compile ~name:"svpc_tail_sum" ctx (Train.forward sum) Ir.Indexing.Empty
    in
    let compiled = Context.run compiled routine in
    let expected =
      Array.init len ~f:(fun i ->
          List.sum (module Float) (List.init (List.length params) ~f:Fn.id) ~f:(fun k -> value k i))
    in
    p_all2 "the routine reads every surviving upload within the pool binding budget"
      (Context.get_values compiled sum.Tensor.value)
      expected ~f:Float.equal;
    Context.release compiled;
    Context.release ctx;
    let after = AC.snapshot () in
    p "repeated sibling retirement leaves no working pools or context owners"
      (after.live_working_pools = before.live_working_pools
      && after.live_working_bytes = before.live_working_bytes
      && AC.unreleased_contexts after = AC.unreleased_contexts before)

  (* gh-ocannl-1204: a new arena is sized by the arenas the uploading value holds a tenant of, not
     by every arena of the lineage. [k] forks of one parent, held simultaneously, each upload one
     node: none of them can extend another's arena, so each needs a pool of exactly its node --
     summing the siblings' capacities instead doubled each fork's arena over the last, [2^k - 1]
     nodes' worth for [k] nodes. The control continues the same parent linearly beside those
     siblings, and must take exactly the pools and bytes of the same chain in a lineage that has no
     siblings: the doubling of linear packing is what the fix keeps. *)
  let case_sibling_sizing () =
    let module AC = Ir.Alloc_census in
    let k = 8 in
    let zeros =
      Ir.Ndarray.init_array ~debug:"svpc_size" Ir.Ops.single ~dims:[| len |] ~padding:None
    in
    let fresh l = TDSL.wrap_param ~l ~o:[ len ] (zeros ~f:(fun _ -> 0.)) () in
    let node_bytes = len * Ir.Ops.prec_in_bytes Ir.Ops.single in
    let growth (from : AC.t) (till : AC.t) =
      ( till.live_working_pools - from.live_working_pools,
        till.live_working_bytes - from.live_working_bytes )
    in
    (* [k] uploads continuing [parent] linearly. Only the latest value of a linear upload chain is
       released, so [parent] and the reference root never are. *)
    let chain_from ~tag parent =
      let nodes = List.init k ~f:(fun j -> fresh (Printf.sprintf "svpc_size_%s%d" tag j)) in
      let before = AC.snapshot () in
      let ctx =
        List.foldi nodes ~init:parent ~f:(fun j ctx x ->
            Transfer.put ctx x.Tensor.value (values (200 + j)))
      in
      (ctx, nodes, growth before (AC.snapshot ()))
    in
    let before = AC.snapshot () in
    let reference_root =
      Transfer.put (Context.auto ()) (fresh "svpc_size_ref_base").Tensor.value (values 0)
    in
    let reference, _, reference_growth = chain_from ~tag:"ref" reference_root in
    Context.release reference;
    let base = fresh "svpc_size_base" in
    let parent = Transfer.put (Context.auto ()) base.Tensor.value (values 0) in
    let forked = AC.snapshot () in
    let ys = List.init k ~f:(fun j -> fresh (Printf.sprintf "svpc_size_y%d" j)) in
    let siblings =
      List.mapi ys ~f:(fun j y -> Transfer.put parent y.Tensor.value (values (100 + j)))
    in
    let sibling_pools, sibling_bytes = growth forked (AC.snapshot ()) in
    Stdio.eprintf
      "sibling sizing: %d siblings took %d pools, %d bytes for %d uploaded (not part of the golden)\n\
       %!"
      k sibling_pools sibling_bytes (k * node_bytes);
    pf "%d simultaneously held sibling uploads take one pool each" k (sibling_pools = k);
    pf "%d sibling uploads take only the bytes of their nodes" k (sibling_bytes = k * node_bytes);
    let control, chain, control_growth = chain_from ~tag:"ctl" parent in
    Stdio.eprintf
      "sibling sizing: linear control %d pools, %d bytes; without siblings %d pools, %d bytes (not \
       part of the golden)\n\
       %!"
      (fst control_growth) (snd control_growth) (fst reference_growth) (snd reference_growth);
    p "beside the siblings, a linear continuation grows exactly as without them"
      (fst control_growth = fst reference_growth && snd control_growth = snd reference_growth);
    p "the linear continuation packs geometrically"
      (fst control_growth <= 1 + ceil_log2 (k + 1) && snd control_growth <= 2 * (k + 1) * node_bytes);
    p_alli "every sibling reads back its own upload" (List.zip_exn siblings ys)
      ~f:(fun j (ctx, y) ->
        Array.equal Float.equal (Context.get_values ctx y.Tensor.value) (values (100 + j))
        && Array.equal Float.equal (Context.get_values ctx base.Tensor.value) (values 0));
    p_alli "the linear continuation reads back every upload" chain ~f:(fun j x ->
        Array.equal Float.equal (Context.get_values control x.Tensor.value) (values (200 + j)));
    List.iter siblings ~f:Context.release;
    Context.release control;
    let after = AC.snapshot () in
    p "releasing the siblings and the continuation leaves no working pools or context owners"
      (after.live_working_pools = before.live_working_pools
      && after.live_working_bytes = before.live_working_bytes
      && AC.unreleased_contexts after = AC.unreleased_contexts before)

  (* gh-ocannl-1328 cases: an arena tenant is held by the value whose map places THAT node at THAT
     location, not by any value holding the node. [chain tag] uploads three nodes into a fresh root:
     the first two arenas are exact, the third is twice a node with one node of room left after its
     [x2]. A fork from the chain's second value that uploads its own [x2] then holds the NODE that
     ends the third arena, at another location. *)
  let zeros_of ~debug n = Ir.Ndarray.init_array ~debug Ir.Ops.single ~dims:[| n |] ~padding:None

  let fresh_of ?(n = len) l =
    TDSL.wrap_param ~l ~o:[ n ] ((zeros_of ~debug:l n) ~f:(fun _ -> 0.)) ()

  let chain tag =
    let xs = List.init 3 ~f:(fun k -> fresh_of (Printf.sprintf "svpc_%s_x%d" tag k)) in
    let values_of = List.map xs ~f:(fun x -> x.Tensor.value) in
    let c2 =
      List.foldi (List.take xs 2) ~init:(Context.auto ()) ~f:(fun k ctx x ->
          Transfer.put ctx x.Tensor.value (values k))
    in
    (values_of, c2, Transfer.put c2 (List.nth_exn values_of 2) (values 2))

  (* The read-back as a claim's operand: reading a buffer whose pool was freed raises on the slab
     backends, which is the failure the claim is about, not the case's. *)
  let reads_back ctx tn k =
    match Context.get_values ctx tn with
    | got -> Array.equal Float.equal got (values k)
    | exception e ->
        Stdio.eprintf "reading %a raised %s (not part of the golden)\n%!" Ir.Tnode.Debug_name.output
          (Ir.Tnode.debug_name tn) (Exn.to_string e);
        false

  let releases_everything ~(before : Ir.Alloc_census.t) what =
    let after = Ir.Alloc_census.snapshot () in
    p what
      (after.live_working_pools = before.live_working_pools
      && after.live_working_bytes = before.live_working_bytes
      && Ir.Alloc_census.unreleased_contexts after = Ir.Alloc_census.unreleased_contexts before)

  (* The fork [f] fills its own [x2] arena with [z] and continues to [g]. [g] holds the node [x2],
     but not [c3]'s tenant [x2], so [g]'s upload must not append into [c3]'s arena: it would sit in
     a pool whose only owner is [c3], and releasing [c3] would free it under [g]. *)
  let case_same_node_siblings () =
    let before = Ir.Alloc_census.snapshot () in
    let xs, c2, c3 = chain "same" in
    let z = (fresh_of "svpc_same_z").Tensor.value and y = (fresh_of "svpc_same_y").Tensor.value in
    let f = Transfer.put c2 (List.nth_exn xs 2) (values 12) in
    let f = Transfer.put f z (values 13) in
    let g = Transfer.put f y (values 14) in
    Context.release c3;
    p "a fork's upload survives the release of a sibling holding one of its nodes elsewhere"
      (reads_back g y 14);
    p_alli "the fork's earlier uploads survive that release too"
      (List.zip_exn (xs @ [ z ]) [ 0; 1; 12; 13 ])
      ~f:(fun _ (tn, k) -> reads_back g tn k);
    Context.release g;
    releases_everything ~before
      "releasing both leaves leaves no working pools or context owners (same node, two arenas)"

  (* Retirement trims by location as well. [a] continues [c3] linearly, filling [c3]'s arena with
     its [w]; the fork [b] uploads its own [w] from [c3] into an arena sized by the three arenas it
     holds tenants of (four nodes) and fills it with [v1..v3]. Releasing [a] must drop [a]'s [w]
     from the shared arena although [b] holds the node [w] elsewhere: otherwise the trim stops at
     it, strands the tail, and [b]'s next upload mints a pool instead of taking the reclaimed
     room. *)
  let case_trimmed_tail () =
    let module AC = Ir.Alloc_census in
    let before = AC.snapshot () in
    let xs, _, c3 = chain "trim" in
    let w = (fresh_of "svpc_trim_w").Tensor.value in
    let vs = List.init 4 ~f:(fun j -> (fresh_of (Printf.sprintf "svpc_trim_v%d" j)).Tensor.value) in
    let a = Transfer.put c3 w (values 20) in
    let b = Transfer.put c3 w (values 21) in
    let b =
      List.foldi (List.take vs 3) ~init:b ~f:(fun j ctx v -> Transfer.put ctx v (values (22 + j)))
    in
    Context.release a;
    let held = AC.snapshot () in
    let b = Transfer.put b (List.nth_exn vs 3) (values 25) in
    let grown = (AC.snapshot ()).live_working_pools - held.live_working_pools in
    p "after a sibling's release, the next upload takes the room it freed rather than a new pool"
      (grown = 0);
    p_alli "every upload of the surviving fork reads back"
      (List.zip_exn (xs @ [ w ] @ vs) [ 0; 1; 2; 21; 22; 23; 24; 25 ])
      ~f:(fun _ (tn, k) -> reads_back b tn k);
    Context.release b;
    releases_everything ~before
      "releasing both leaves leaves no working pools or context owners (trimmed tail)"

  (* The ledger half. The execution ledger keys writers by concrete buffer (device and location),
     and the survivor of a release reuses the released tail at the SAME location, so a writer that
     ran on the released leaf stays recorded against a location that now holds another node. It
     cannot mislead a merge transfer: a released location is handed out again only by [upload_slot],
     whose callers record an external write -- dropping the location's writer and marking it written
     -- and a ledger writer is always an executed one, so even a stale entry would only report
     "ready" over a node that, freshly uploaded, is ready. [d] continues [c3] linearly with [m] at
     its arena's tail; a routine compiled from [d] writes [m] there and runs. The fork [s0] (from
     [c3], before the release) uploads a node exactly as large as the three arenas it holds tenants
     of, so its own arena has no room; after [d] and its compile child are released, [s0]'s next
     upload of [v] lands where [m] was, and a merge transfer of [v] must go ahead and carry [v]'s
     upload. The written records are retired, not left behind (gh-ocannl-1738): the release of [d]
     gives up [m]'s location, so the ledger no longer vouches for it before [v]'s upload writes it,
     while the locations [s0] still holds keep theirs; the release of the merge consumer's context
     frees the pool holding [out], and retires its record too. *)
  let case_reused_tail_ledger () =
    let module AC = Ir.Alloc_census in
    let before = AC.snapshot () in
    let xs, _, c3 = chain "ledger" in
    let m_t = fresh_of "svpc_ledger_m" and v_t = fresh_of "svpc_ledger_v" in
    let m = m_t.Tensor.value and v = v_t.Tensor.value in
    let big = (fresh_of ~n:(4 * len) "svpc_ledger_big").Tensor.value in
    let out = fresh_of "svpc_ledger_out" in
    let d = Transfer.put c3 m (values 30) in
    let s0 = Transfer.put c3 big (Array.init (4 * len) ~f:(fun i -> Float.of_int (i + 1))) in
    let double = [%cd m_t =+ m_t] in
    let double =
      { double with asgns = Ir.Assignments.Block_comment ("svpc_double", double.asgns) }
    in
    let written, writer = Context.compile d double Ir.Indexing.Empty in
    let written = Context.run written writer in
    p "the released leaf's writer ran on its buffer"
      (Array.equal Float.equal (Context.get_values written m)
         (Array.map (values 30) ~f:(( *. ) 2.)));
    p "before the release, the ledger records the leaf's tail as written"
      (Context.buffer_written d m);
    Context.release written;
    Context.release d;
    p "the release retires the written record of the tail it trims"
      (not (Context.buffer_written d m));
    p_all "the written records of the locations a sibling still holds stay" xs
      ~f:(Context.buffer_written s0);
    let held = AC.snapshot () in
    let s = Transfer.put s0 v (values 31) in
    p "the survivor's upload reuses the released tail"
      ((AC.snapshot ()).live_working_pools = held.live_working_pools);
    let consumer = [%cd out =: v_t.merge] in
    let consumer =
      { consumer with asgns = Ir.Assignments.Block_comment ("svpc_merge_out", consumer.asgns) }
    in
    let dst = Context.auto () in
    let filled =
      match Context.copy ~into_merge_buffer:Copy ~src:s ~dst v with
      | filled -> Ok filled
      | exception Failure msg -> Error msg
    in
    (match filled with
    | Error msg -> Verdict.fail ("the merge transfer from the reused location refused: " ^ msg)
    | Ok filled ->
        let consumed, consume = Context.compile filled consumer Ir.Indexing.Empty in
        let consumed = Context.run consumed consume in
        p "a merge transfer from the reused location carries the survivor's upload"
          (reads_back consumed out.Tensor.value 31);
        p "the reused location is recorded as written by the survivor's upload"
          (Context.buffer_written s v);
        Context.release consumed;
        p "the release retires the written record of a pool it frees"
          (not (Context.buffer_written consumed out.Tensor.value));
        Context.release filled);
    Context.release dst;
    Context.release s;
    releases_everything ~before
      "releasing every leaf leaves no working pools or context owners (reused tail)"

  (* gh-ocannl-2694: upload arenas are not split by [Tnode.memory_mode_intent]. Mixing [None], [Some
     On_device] and [Some Never_virtual] uploads shares [run_packing]'s geometric pool bound, Metal
     binding budget, exact-sum premise, and readback checks. *)
  let case_mixed_intent_packing () =
    run_packing ~prefix:"mixed-intent" ~routine_prefix:"svpc_mixed" ~with_child_check:false
      ~mk_node:(fun ~zeros k ->
        let l = Printf.sprintf "svpc_mix_%d" k in
        match k % 3 with
        | 0 -> NTDSL.term ~label:[ l ] ~batch_dims:[] ~input_dims:[] ~output_dims:[ len ] ()
        | 1 -> TDSL.wrap_param ~l ~o:[ len ] (zeros ~f:(fun _ -> 0.)) ()
        | _ ->
            let t = NTDSL.term ~label:[ l ] ~batch_dims:[] ~input_dims:[] ~output_dims:[ len ] () in
            Ir.Tnode.update_memory_mode t.Tensor.value Ir.Tnode.Never_virtual (Site "99:test-setup");
            t)
      ~check_nodes:(fun nodes ->
        let mode_of t = Option.map (Ir.Tnode.declared_mode t.Tensor.value) ~f:fst in
        let has_none = List.exists nodes ~f:(fun t -> Option.is_none (mode_of t)) in
        let has_on_device =
          List.exists nodes ~f:(fun t ->
              match mode_of t with Some Ir.Tnode.On_device -> true | _ -> false)
        in
        let has_never_virtual =
          List.exists nodes ~f:(fun t ->
              match mode_of t with Some Ir.Tnode.Never_virtual -> true | _ -> false)
        in
        p "mixed-intent uploads span None, On_device and Never_virtual"
          (has_none && has_on_device && has_never_virtual))
      ()

  (* gh-ocannl-2694: a [None]-intent upload reuses spare capacity in an existing [On_device] arena
     with no new pool and no extra bytes. *)
  let case_cross_intent_reuse () =
    let module AC = Ir.Alloc_census in
    let zeros =
      Ir.Ndarray.init_array ~debug:"svpc_reuse" Ir.Ops.single ~dims:[| len |] ~padding:None
    in
    let before_reuse = AC.snapshot () in
    let on_dev =
      List.init 3 ~f:(fun k ->
          TDSL.wrap_param
            ~l:(Printf.sprintf "svpc_reuse_od%d" k)
            ~o:[ len ]
            (zeros ~f:(fun _ -> 0.))
            ())
    in
    let plain =
      NTDSL.term ~label:[ "svpc_reuse_none" ] ~batch_dims:[] ~input_dims:[] ~output_dims:[ len ] ()
    in
    let ctx =
      List.foldi on_dev ~init:(Context.auto ()) ~f:(fun k ctx t ->
          Transfer.put ctx t.Tensor.value (values (50 + k)))
    in
    let mid = AC.snapshot () in
    let ctx = Transfer.put ctx plain.Tensor.value (values 53) in
    let after_reuse = AC.snapshot () in
    Stdio.eprintf
      "cross-intent spare slot: %d -> %d pools, %d -> %d bytes (not part of the golden)\n%!"
      (mid.live_working_pools - before_reuse.live_working_pools)
      (after_reuse.live_working_pools - before_reuse.live_working_pools)
      (mid.live_working_bytes - before_reuse.live_working_bytes)
      (after_reuse.live_working_bytes - before_reuse.live_working_bytes);
    p "a None-intent upload reuses spare capacity in an On_device arena"
      (after_reuse.live_working_pools = mid.live_working_pools
      && after_reuse.live_working_bytes = mid.live_working_bytes);
    p "the cross-intent upload reads back its own values"
      (Array.equal Float.equal (Context.get_values ctx plain.Tensor.value) (values 53));
    p_alli "earlier On_device uploads stay intact after cross-intent reuse" on_dev ~f:(fun k t ->
        Array.equal Float.equal (Context.get_values ctx t.Tensor.value) (values (50 + k)));
    Context.release ctx;
    releases_everything ~before:before_reuse
      "releasing cross-intent reuse context leaves no working pools or context owners"

  let () =
    List.iter
      [
        ("packing", case_packing);
        ("root siblings", case_root_siblings);
        ("shared siblings", case_shared_siblings);
        ("retired tails", case_retired_tails);
        ("sibling sizing", case_sibling_sizing);
        ("same node siblings", case_same_node_siblings);
        ("trimmed tail", case_trimmed_tail);
        ("reused tail ledger", case_reused_tail_ledger);
        ("mixed intent packing", case_mixed_intent_packing);
        ("cross intent reuse", case_cross_intent_reuse);
      ]
      ~f:(fun (label, run) -> Verdict.case label run)
end

let () = Stdio.printf "host uploads\n"

module Host = Suite (struct
  let put ctx tn values = Context.set_values ctx tn values
end)

(* After a large upload fills its arena, a small upload needs only a fraction of the space it would
   take to double the arena capacity. Give the device room for exactly the small upload. *)
let () =
  Verdict.case "exact upload arena retry" (fun () ->
      let module AC = Ir.Alloc_census in
      let module FI = Ir.Resource_fault_injection in
      let large_len = 4 * Host.len in
      let large = (Host.fresh_of ~n:large_len "svpc_retry_large").Tensor.value in
      let small = (Host.fresh_of "svpc_retry_small").Tensor.value in
      let large_values = Array.init large_len ~f:(Host.value 1) in
      let small_values = Host.values 2 in
      let elem_bytes = Ir.Ops.prec_in_bytes Ir.Ops.single in
      let large_bytes = large_len * elem_bytes and small_bytes = Host.len * elem_bytes in
      let before = AC.snapshot () in
      let ctx = ref (Context.set_values (Context.auto ()) large large_values) in
      Exn.protect
        ~finally:(fun () -> Context.release !ctx)
        ~f:(fun () ->
          let attempts = ref [] in
          let refuse (event : FI.event) =
            match (event.point, event.artifact) with
            | Transfer_pool_before_allocate, Upload_arena { size_in_bytes; _ } ->
                attempts := size_in_bytes :: !attempts;
                if size_in_bytes > small_bytes then
                  raise
                    (Ir.Schedule_outcome.Device_memory_exhausted
                       {
                         backend = backend_name;
                         requested = size_in_bytes;
                         free = Some small_bytes;
                         detail = "injected upload arena memory limit";
                       })
            | _ -> ()
          in
          ctx :=
            FI.with_event_callback refuse ~f:(fun () -> Context.set_values !ctx small small_values);
          p "an oversized upload arena is refused and retried once at the exact size"
            (List.equal Int.equal (List.rev !attempts) [ large_bytes; small_bytes ]);
          let after = AC.snapshot () in
          p "only the two exact upload arenas are recorded"
            (after.live_working_pools - before.live_working_pools = 2
            && after.live_working_bytes - before.live_working_bytes = large_bytes + small_bytes);
          p "both uploads read back after the exact-size retry"
            (Array.equal Float.equal (Context.get_values !ctx large) large_values
            && Array.equal Float.equal (Context.get_values !ctx small) small_values));
      Host.releases_everything ~before
        "the exact-size retry leaves no pools or context owners after release")

let () = Stdio.printf "device copies\n"

module Device = Suite (struct
  let put dst tn values =
    let src = Context.set_values (Context.auto ()) tn values in
    Exn.protect ~f:(fun () -> Context.copy tn ~src ~dst) ~finally:(fun () -> Context.release src)
end)
