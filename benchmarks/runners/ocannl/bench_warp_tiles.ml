(* gh-ocannl-3107: does a matrix tile whose block holds two or four warps (64 or 128 threads) beat
   the scalar tile at the gpt2_mini products where the one-warp tile lost (gh-ocannl-2360)?

   Kernel by kernel, on hermetic data: each site is a segment of the training step's untuned plan
   ([BENCH_FIXTURE], [BENCH_PRECISION=f16|bf16]). The scalar arm is the sketch that plan itself
   gives the segment. A matrix arm [mMxNxK@T] is the staged one-warp sketch of an [M x N] column
   block and [K]-deep reduction blocks, with the block divided between [T / 32] warps by an IR
   rewrite made here ([split_block]): no shipped sketch builds one. The rewrite runs between the
   sketch's stages and its [Tensorize]. Each warp owns one share of the accumulator, held in
   registers across the whole reduction; it copies its part of the rows of A's staged tile and of
   the reduction steps of B's; all warps meet at the k-block's barrier. A companion nest of the
   segment (gelu after [ffn_w1]) divides its rows between the warps likewise.

   Every routine is two kernels, the accumulator's zero fill then the product, so repeated launches
   compute the same values. All arms of a site are linked against one context: same buffers.

   [BENCH_WARP_MODE]: [list] prints the plan's product segments; [dry] (default) compiles every arm
   and checks it, controls included, timing nothing; [screen] checks, then reads every arm once per
   round and writes the fastest 64- and 128-thread arms to [BENCH_WARP_PICKS], replacing the file;
   [confirm] re-times in a fresh process the picks, one of each width screened on this device for
   the very same segment, and the scalar tile, two linked copies each, in mirrored complete rounds.
   A width wins at a site where [Bench_retime.controlled_ratio] resolves below 1. [BENCH_WARP_SITES]
   is a comma-separated subset of the sites; [BENCH_WARP_ROUNDS] the even round count (default 2 to
   screen, 6 to confirm). *)
open Base
open Ocannl
module H = Bench_harness
module LL = Ir.Low_level
module Sched = Ir.Schedule
module Idx = Ir.Indexing
module Tn = Ir.Tnode

let p fmt = Stdio.printf Stdlib.(fmt ^^ "\n%!")
let env = Stdlib.Sys.getenv_opt
let name_of tn = Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name tn)
let detail = Ir.Schedule_outcome.detail_of_cause
let lane_width = 32

exception Refused of string

exception Racy of string
(** The compiler's race check refused the kernel. *)

let refused fmt = Printf.ksprintf (fun s -> raise (Refused s)) fmt

(* {1 Dividing a one-warp block between warps} *)

type geometry = { bm : int; bn : int; bk : int; rows : int; cols : int }
(** The block, and how many warps divide its rows and its columns. *)

let warps g = g.rows * g.cols
let arm_name g = Printf.sprintf "m%dx%dx%d@%d" g.bm g.bn g.bk (lane_width * warps g)

(* Deliberate mistakes. The compiler's race check refuses the first, every warp accumulating one
   share; the others race on nothing, and the value check must catch them: a staged copy short of
   one iteration per warp, and a segment without its companion nest. *)
type fault = Same_share | Copy_short | No_companion

let affine terms = Idx.affine ~symbols:terms ~offset:0

let serial index extent body : LL.t =
  For_loop { index; from_ = 0; to_ = extent - 1; body; axis = Serial }

let subst sym by = LL.map_indices ~fidx:(Idx.subst_symbol sym ~by)

(* Loops over the warps, outside [body]: with the lane loop innermost in every nest, the hardware
   slots are lane [.x], then the column and the row warp index. *)
let over_warps g body =
  let loop extent body_of =
    if extent = 1 then body_of None
    else
      let index = Idx.get_symbol () in
      LL.For_loop
        { index; from_ = 0; to_ = extent - 1; body = body_of (Some index); axis = Workgroup }
  in
  loop g.rows (fun r -> loop g.cols (fun c -> body ~r ~c))

let term c = Option.value_map ~default:[] ~f:(fun s -> [ (c, s) ])

(* The loop's part for one warp, warps numbered row-major. *)
let part ?(short = false) g ~r ~c ~what (f : LL.t) =
  match f with
  | For_loop { index; from_ = 0; to_; body; axis = Serial } ->
      let extent = to_ + 1 in
      if extent % warps g <> 0 then
        refused "%s: %d iterations do not divide between %d warps" what extent (warps g);
      let own = extent / warps g in
      let index' = Idx.get_symbol () in
      let terms = term (own * g.cols) r @ term own c @ [ (1, index') ] in
      serial index' (if short then own - 1 else own) (subst index (affine terms) body)
  | _ -> refused "%s: expected a serial loop from 0" what

let has_barrier llc =
  let rec go : LL.t -> bool = function
    | Workgroup_barrier -> true
    | Seq (a, b) -> go a || go b
    | For_loop { body; _ } | If { body; _ } -> go body
    | _ -> false
  in
  go llc

(* [i], [j]: the staged micro-kernel's row and column symbols. Returns the code with the shares' own
   symbols, for [Tensorize]. *)
let split_block ?fault g ~i ~j (llc : LL.t) =
  let i' = Idx.get_symbol () and j' = Idx.get_symbol () in
  let share_m = g.bm / g.rows and share_n = g.bn / g.cols in
  let copies = ref 0 and kernels = ref 0 in
  let rec inside ~r ~c (llc : LL.t) : LL.t =
    match llc with
    | Seq _ -> LL.unflat_lines (List.map (LL.flat_lines [ llc ]) ~f:(inside ~r ~c))
    | Workgroup_barrier | Noop | Comment _ -> llc
    | For_loop ({ index; to_; axis = Workgroup; _ } as lane) when to_ = lane_width - 1 -> (
        (* A staged copy: the lane outermost, one serial loop inside. *)
        match LL.nonempty_stmts lane.body with
        | [ (For_loop { index = s; _ } as copy) ] when not (Idx.equal_symbol s index) ->
            Int.incr copies;
            let short =
              Option.exists fault ~f:(function Copy_short -> !copies = 1 | _ -> false)
            in
            For_loop { lane with body = part ~short g ~r ~c ~what:"staged copy" copy }
        | _ -> refused "a staged copy of another shape")
    | For_loop { index; from_ = 0; to_; body; axis = Serial } when Idx.equal_symbol index i -> (
        if to_ + 1 <> g.bm then refused "the row block holds %d rows" (to_ + 1);
        match LL.nonempty_stmts body with
        | [ For_loop { index; from_ = 0; to_; body; axis = Serial } ] when Idx.equal_symbol index j
          ->
            if to_ + 1 <> g.bn then refused "the column block holds %d columns" (to_ + 1);
            Int.incr kernels;
            let r = match fault with Some Same_share -> None | _ -> r in
            serial i' share_m
              (serial j' share_n
                 (subst i
                    (affine (term share_m r @ [ (1, i') ]))
                    (subst j (affine (term share_n c @ [ (1, j') ])) body)))
        | _ -> refused "the micro-kernel is not a perfect nest")
    | For_loop ({ axis = Serial; _ } as f) -> For_loop { f with body = inside ~r ~c f.body }
    | _ -> refused "an unexpected statement in the reduction"
  in
  let rec product : LL.t -> LL.t = function
    | For_loop ({ axis = Grid; _ } as f) -> For_loop { f with body = product f.body }
    | For_loop { axis = Serial; _ } as reduction ->
        over_warps g (fun ~r ~c -> inside ~r ~c reduction)
    | _ -> refused "the product's nest is not grid loops over one reduction"
  in
  let rec companion : LL.t -> LL.t = function
    | For_loop ({ axis = Grid; _ } as f) -> For_loop { f with body = companion f.body }
    | For_loop { axis = Serial; _ } as rows ->
        over_warps g (fun ~r ~c -> part g ~r ~c ~what:"companion rows" rows)
    | _ -> refused "a companion nest without serial rows"
  in
  let nests = LL.nonempty_stmts llc in
  let nests =
    match fault with Some No_companion -> List.filter nests ~f:has_barrier | _ -> nests
  in
  let llc =
    LL.unflat_lines
      (List.map nests ~f:(fun nest -> if has_barrier nest then product nest else companion nest))
  in
  if !copies <> 2 || !kernels <> 1 then
    refused "%d staged copies and %d micro-kernels" !copies !kernels;
  (llc, i', j')

(* {1 Arms} *)

type site = {
  label : string;
  digest : string;  (** The segment's structural digest: which workload a pick is of. *)
  pre : LL.optimized;
  product : Autotune.matmul_site;
  scalar : Autotune.sketch_params;
  matrix : Autotune.sketch_params;  (** A seeded matrix leaf, the arms' template. *)
}

type env = {
  capabilities : Ir.Backend_intf.codegen_capabilities;
  limits : Ir.Backend_intf.hardware_limits;
  static_indices : Idx.static_symbol list;
  bindings : Idx.unit_bindings;
}

let ( let* ) r f = Result.bind r ~f

(* The barriers [Schedule.elide_staged_barriers] and the tile's own bracket make redundant, put
   back: one on each side of every statement at the k-block loop's level. *)
let with_all_barriers (llc : LL.t) : LL.t =
  let rec holds_tile : LL.t -> bool = function
    | Tile_mma _ -> true
    | Seq (a, b) -> holds_tile a || holds_tile b
    | For_loop { body; _ } | If { body; _ } -> holds_tile body
    | _ -> false
  in
  let rec go : LL.t -> LL.t = function
    | For_loop ({ axis = Serial; _ } as f)
      when List.exists (LL.nonempty_stmts f.body) ~f:(function
             | LL.Workgroup_barrier -> true
             | _ -> false) ->
        For_loop
          {
            f with
            body =
              LL.unflat_lines
                (LL.Workgroup_barrier
                :: List.concat_map (LL.nonempty_stmts f.body) ~f:(fun s ->
                    [ s; LL.Workgroup_barrier ]));
          }
    | For_loop f when holds_tile f.body -> For_loop { f with body = go f.body }
    | Seq (a, b) -> Seq (go a, go b)
    | other -> other
  in
  go llc

let scalar_product e site (pre : LL.optimized) =
  let* sched = Autotune.sketch_schedule ~accum_prec:e.capabilities.accum_prec ~p:site.scalar pre in
  Sched.apply_classified ~static_indices:e.static_indices sched pre

let matrix_product ?fault ?(all_barriers = false) g e site (pre : LL.optimized) =
  let p =
    {
      site.matrix with
      sk_bm = g.bm;
      sk_bn = g.bn;
      sk_bk = g.bk;
      sk_batch_grid = not (List.is_empty site.product.m_bo && List.is_empty site.product.m_bi);
      sk_epilogue = false;
      sk_coalesce = None;
      sk_swizzle = None;
      sk_depth = 1;
    }
  in
  let* sched = Autotune.sketch_schedule ~accum_prec:e.capabilities.accum_prec ~p pre in
  let* scheduled =
    if warps g = 1 then Sched.apply_classified ~static_indices:e.static_indices sched pre
    else
      let stages, tensorize =
        List.partition_tf sched ~f:(function Sched.Tensorize _ -> false | _ -> true)
      in
      let i, j, k =
        match tensorize with
        | [ Sched.Tensorize { i; j; k; _ } ] -> (i, j, k)
        | _ -> refused "the sketch has %d Tensorize ops" (List.length tensorize)
      in
      let* staged = Sched.apply_classified ~static_indices:e.static_indices stages pre in
      let llc, i, j = split_block ?fault g ~i ~j staged.LL.llc in
      let tz, _lane = Sched.tensorize ~i ~j ~k ~simd_width:lane_width () in
      Sched.apply_classified ~static_indices:e.static_indices [ tz ] { staged with llc }
  in
  if not (Set.is_empty scheduled.LL.masked_fragments) then refused "the tile is padded";
  if Set.length scheduled.LL.simdgroup_fragments <> 1 then
    refused "the accumulator is not held across the reduction";
  Ok (if all_barriers then { scheduled with llc = with_all_barriers scheduled.llc } else scheduled)

let zero_fill e site (pre : LL.optimized) =
  let d = site.product.m_d in
  Sched.apply_classified ~static_indices:e.static_indices
    (Sched.zero_expansion ~limits:e.limits [ d ])
    { pre with llc = Zero_out d }

let compile e root ~name site products =
  let provenance = Ir.Schedule_outcome.User_schedule in
  let whole = { site.pre with llc = LL.unflat_lines [ Zero_out site.product.m_d; site.pre.llc ] } in
  let kernels (o : LL.optimized) =
    LL.Scheduled.build o.optimize_ctx (zero_fill e site) products
      ~f:(fun optimize_ctx _known kernel ->
        let* scheduled = kernel { o with optimize_ctx; llc = site.pre.llc } in
        Ok (scheduled, ()))
    |> Result.map ~f:fst
  in
  match
    Result.bind
      (Context.compile_lowered_outcome ~lowered_transform:kernels ~provenance root
         (Context.lowering_as_written ~name ~bindings:e.bindings whole))
      ~f:(Context.link_outcome ~provenance)
  with
  | Ok ((_, routine) as linked) ->
      List.iter routine.Context.bindings ~f:(fun (_, value) -> value := 0);
      linked
  | Error (Ir.Schedule_outcome.Classified c) -> (
      match c.cause with
      | Illegal_schedule { check = "hardware_binding_race"; detail } -> raise (Racy detail)
      | cause -> refused "%s" (detail cause))
  | Error failure -> Ir.Schedule_outcome.raise_failure failure

let product_threads (routine : Context.routine) =
  LL.launch_block_threads (LL.launch_dims (List.last_exn routine.segments).LL.llc)

let require_tensorized g (routine : Context.routine) =
  let m = routine.mma in
  if not (m.statements = 1 && m.scalar_fallbacks = 0 && m.fragment_scopes = 1) then
    refused "not one tensorized accumulation: %s" (Ir.C_syntax.mma_summary_string m);
  let threads = product_threads routine in
  if threads <> lane_width * warps g then refused "launched with %d threads per block" threads

(* {1 Data and values} *)

let accesses (site : site) =
  let accs, _ = LL.affine_relations site.pre.llc in
  let nodes ~write =
    List.filter_map accs ~f:(fun (a : Tn.t Ir.Affine.access) ->
        Option.some_if (Bool.equal a.a_write write) a.a_tn)
    |> List.dedup_and_sort ~compare:Tn.compare
  in
  let written = nodes ~write:true in
  ( List.filter (nodes ~write:false) ~f:(fun tn -> not (List.mem written tn ~equal:Tn.equal)),
    written )

let cells tn = Array.fold (Idx.Dims.map (Lazy.force tn.Tn.dims) ~f:Fn.id) ~init:1 ~f:( * )

(* Multiples of 1/64 in [-1, 1]: exact in every precision here, and every sum of products is exact
   in a single-precision accumulator. No structure a wrong share or row could hide behind. *)
let seed_inputs root inputs =
  let state = Random.State.make [| 3107 |] in
  List.fold inputs ~init:root ~f:(fun ctx tn ->
      Context.set_values ctx tn
        (Array.init (cells tn) ~f:(fun _ ->
             Float.of_int (Random.State.int_incl state (-64) 64) /. 64.)))

let poison = -12345.

let run_and_read (ctx, routine) outputs =
  let ctx =
    List.fold outputs ~init:ctx ~f:(fun ctx tn ->
        Context.set_values ctx tn (Array.create ~len:(cells tn) poison))
  in
  let ctx = Context.run ctx routine in
  List.map outputs ~f:(fun tn -> (tn, Context.get_values ctx tn))

type agreement = { worst : float; at : string; differing : int; total : int }

let compare_values ~outputs ~reference values =
  let worst, at, n = Bench_seed_parity.worst_difference ~reference ~candidate:values in
  if n <> List.length outputs then refused "%d of %d outputs compared" n (List.length outputs);
  let finite = List.for_all values ~f:(fun (_, v) -> Array.for_all v ~f:Float.is_finite) in
  let worst = if finite then worst else Float.infinity in
  let differing =
    List.fold reference ~init:0 ~f:(fun acc (tn, want) ->
        let got = List.Assoc.find_exn values tn ~equal:Tn.equal in
        acc + Array.counti want ~f:(fun c w -> not (Float.equal w got.(c))))
  in
  {
    worst;
    at;
    differing;
    total = List.sum (module Int) reference ~f:(fun (_, v) -> Array.length v);
  }

(* The seed-parity bound, or one rounding step of the narrow storage where that is wider: a bf16
   cell the two sides round apart differs by up to 2^-7 of the largest magnitude. *)
let tolerance (site : site) =
  let step =
    match Lazy.force site.product.m_d.Tn.storage_prec with
    | Ir.Ops.Bfloat16_prec _ -> 0x1p-7
    | Half_prec _ -> 0x1p-10
    | _ -> 0.
  in
  Float.max (Bench_seed_parity.default_tol ()) step

let agreement_string a =
  Printf.sprintf "worst=%.3g at=%s differing=%d/%d" a.worst a.at a.differing a.total

(* {1 Sites} *)

let step_lowering ctx bindings step_shape =
  let comp =
    match step_shape with
    | `Forward comp
    | `Train (H.Plain_step comp)
    | `Train (H.Host_gated (_, _, comp, _))
    | `Train (H.Device_gated (_, _, comp, _)) ->
        comp
  in
  let stash = ref None in
  (try
     ignore
       (Context.compile_outcome
          ~lowered_transform:(fun opt ->
            stash := Some opt;
            raise Stdlib.Exit)
          ~provenance:Ir.Schedule_outcome.User_schedule ctx comp bindings
         : (Context.t * Context.routine, Ir.Schedule_outcome.failure) Result.t)
   with Stdlib.Exit -> ());
  Option.value_exn ~here:[%here] !stash

(* What the products of the training step are called: the weight (or, for a weight gradient, the
   activation) operand, and whether the result is a weight gradient. The four layers' products of
   one kind are one code under one key, as are the query, key and value projections. *)
let site_label (s : Autotune.matmul_site) =
  let b = name_of s.m_b and d = name_of s.m_d in
  let has sub = String.is_substring b ~substring:sub in
  if String.is_suffix d ~suffix:"cast.grad" then
    if String.equal b "gelu" then Some "ffn_w2.grad"
    else if has "layer_norm_ln2" then Some "ffn_w1.grad"
    else if has "layer_norm_ln1" then Some "w_qkv.grad"
    else None
  else if String.is_substring d ~substring:".grad" then None
  else if has "ffn_w1" then Some "ffn_w1+gelu"
  else if has "ffn_w2" then Some "ffn_w2"
  else if has "w_q_" then Some "w_qkv"
  else None

let ext l = String.concat ~sep:"," (List.map l ~f:(fun (_, n) -> Int.to_string n))

let plan_sites ~list e ~facts opt =
  let plan =
    Option.value_exn ~message:"no seeded plan on this backend"
      (Autotune.seeded_plan ~capabilities:e.capabilities ~facts ~limits:e.limits
         ~accum_prec:e.capabilities.accum_prec ~static_indices:e.static_indices opt)
  in
  p "warp-tiles: plan=%s" (Autotune.seeded_plan_label plan);
  let entries =
    Autotune.seeded_single_seeds
      ~scatter_packets:(Sched.scatter_packets_enabled ~facts)
      ~capabilities:e.capabilities ~is_gpu:true ~is_cpu:false ~limits:e.limits
      ~static_indices:e.static_indices plan opt
  in
  let decision_at =
    match plan.sp_segments with
    | None -> fun _ -> None
    | Some (segmentation, decisions) ->
        let starts = List.folding_map segmentation ~init:0 ~f:(fun at (_, n) -> (at + n, at)) in
        List.Assoc.find (List.zip_exn starts decisions) ~equal:Int.equal
  in
  let seen = Hash_set.create (module String) in
  List.filter_map entries ~f:(fun (key, pre, seeds) ->
      match Autotune.detect_matmul_canonical pre with
      | None -> None
      | Some (s, _, _) ->
          let scalar =
            match decision_at (List.hd_exn key.Autotune.key_units) with
            | Some (Autotune.Seeded_sketch { params; _ }) -> Some params
            | _ -> None
          in
          let nests = List.length (LL.nonempty_stmts pre.LL.llc) in
          let label = site_label s in
          if list || Option.is_some label then
            p
              "warp-tiles: segment site=%s digest=%s segments=%d nests=%d d=%s a=%s b=%s rows=%d \
               cols=%d reduction=%d outer=[%s] batch=[%s;%s] plan=%S"
              (Option.value label ~default:"-") (String.prefix key.key_digest 8)
              (List.length key.key_units) nests (name_of s.m_d) (name_of s.m_a) (name_of s.m_b)
              s.m_ni s.m_nj s.m_nk (ext s.m_ko) (ext s.m_bo) (ext s.m_bi)
              (Option.value_map scalar ~default:"preset" ~f:Autotune.sketch_params_label);
          let want_nests =
            match label with Some "ffn_w1+gelu" -> nests = 2 | Some _ -> nests = 1 | None -> false
          in
          let label = Option.value label ~default:"-" in
          if not (want_nests && not (Hash_set.mem seen label)) then None
          else (
            Hash_set.add seen label;
            match
              ( scalar,
                List.find seeds ~f:(fun q ->
                    q.Autotune.sk_mma && (not q.sk_conv) && q.sk_simd = lane_width) )
            with
            | Some { sk_mma = true; _ }, _ ->
                p "warp-tiles: SKIPPED site=%s: the plan's own choice is a matrix tile" label;
                None
            | Some scalar, Some matrix ->
                Some { label; digest = key.key_digest; pre; product = s; scalar; matrix }
            | None, _ ->
                p "warp-tiles: SKIPPED site=%s: the plan seeds no tile" label;
                None
            | _, None ->
                p "warp-tiles: SKIPPED site=%s: no matrix tile is seeded" label;
                None))

let geometries (s : Autotune.matmul_site) =
  List.concat_map [ 16; 32 ] ~f:(fun bk ->
      [
        { bm = 32; bn = 32; bk; rows = 1; cols = 1 };
        { bm = 32; bn = 32; bk; rows = 2; cols = 1 };
        { bm = 32; bn = 32; bk; rows = 2; cols = 2 };
        { bm = 64; bn = 32; bk; rows = 2; cols = 1 };
        { bm = 64; bn = 32; bk; rows = 4; cols = 1 };
      ])
  |> List.filter ~f:(fun g -> s.m_ni % g.bm = 0 && s.m_nj % g.bn = 0 && s.m_nk % g.bk = 0)

(* {1 Timing} *)

let measure (ctx, routine) =
  Autotune.admitted_timing_ms (Autotune.time_routine ~timing:Autotune.Queued ~repeats:3 ctx routine)

(* One reading per arm and round; a refused reading drops its whole round. *)
let time_rounds ~rounds arms =
  let arms = Array.of_list arms in
  let n = Array.length arms in
  let orders = Bench_design.orders ~arms:n ~batches:rounds in
  let rows =
    Array.map orders ~f:(fun order ->
        let row = Array.create ~len:n None in
        Array.iter order ~f:(fun k -> row.(k) <- measure (snd arms.(k)));
        if Array.for_all row ~f:Option.is_some then row else Array.create ~len:n None)
  in
  let complete = Array.count rows ~f:(fun row -> Option.is_some row.(0)) in
  let admitted =
    Array.filter_mapi orders ~f:(fun b order -> Option.some_if (Option.is_some rows.(b).(0)) order)
  in
  let balance = Bench_design.balance ~arms:n admitted in
  let column name =
    let k, _ = Array.findi_exn arms ~f:(fun _ (arm, _) -> String.equal arm name) in
    Array.map rows ~f:(fun row -> row.(k))
  in
  (column, complete, balance.histograms_equal && balance.pairs_exchanged)

let median name column = (Bench_retime.spread_of (column name)).Bench_retime.ms

(* {1 Driver} *)

let () =
  let mode = Option.value (env "BENCH_WARP_MODE") ~default:"dry" in
  if not (List.mem [ "list"; "dry"; "screen"; "confirm" ] mode ~equal:String.equal) then
    failwith "BENCH_WARP_MODE must be list, dry, screen or confirm";
  let precision = Option.value (env "BENCH_PRECISION") ~default:"single" in
  let rounds default = Option.value_map (env "BENCH_WARP_ROUNDS") ~default ~f:Int.of_string in
  let picks_file () =
    Option.value_exn ~message:"BENCH_WARP_PICKS is unset" (env "BENCH_WARP_PICKS")
  in
  let st = Safetensors.read (Stdlib.Sys.getenv "BENCH_FIXTURE") in
  let { Bench_gpt_model.ctx; step_shape; bindings; batch_n; _ } =
    Bench_gpt_model.prepare ~materialize:false st
  in
  let e =
    {
      capabilities = Context.codegen_capabilities ctx;
      limits = Context.hardware_limits ctx;
      static_indices = [ batch_n ];
      bindings;
    }
  in
  let sites =
    plan_sites ~list:(String.equal mode "list") e ~facts:(Context.backend_facts ctx)
      (step_lowering ctx bindings step_shape)
  in
  let sites =
    match env "BENCH_WARP_SITES" with
    | None -> sites
    | Some want ->
        List.map (String.split want ~on:',') ~f:(fun w ->
            match List.find sites ~f:(fun s -> String.equal s.label w) with
            | Some s -> s
            | None -> failwith ("no such site: " ^ w))
  in
  (* Which device a pick was screened on: the fastest tiles differ between them. *)
  let device =
    Stdlib.Digest.(
      to_hex (string (Context.backend_name ctx ^ Sexp.to_string (Context.static_properties ctx))))
  in
  let failures = ref 0 in
  let fail fmt =
    Printf.ksprintf
      (fun s ->
        Int.incr failures;
        p "warp-tiles: FAILED %s" s)
      fmt
  in
  let picks =
    if String.equal mode "confirm" then
      List.map
        (Stdio.In_channel.read_lines (picks_file ()))
        ~f:(fun l ->
          match String.split l ~on:' ' with
          | [ screened_on; digest; arm ] ->
              if not (String.equal screened_on device) then
                failwith "the picks were screened on another device";
              (digest, arm)
          | _ -> failwith ("malformed pick: " ^ l))
    else []
  in
  if List.is_empty sites && not (String.equal mode "list") then fail "the plan has no eligible site";
  let new_picks = ref [] in
  let run_site site =
    let where = Printf.sprintf "site=%s precision=%s" site.label precision in
    let inputs, outputs = accesses site in
    let root = Context.auto () in
    let root = seed_inputs root inputs in
    let root =
      List.fold outputs ~init:root ~f:(fun ctx tn ->
          Context.set_values ctx tn (Array.create ~len:(cells tn) poison))
    in
    let live = ref [] in
    let timed ~rounds arms =
      let t0 = Unix.gettimeofday () in
      let result = time_rounds ~rounds arms in
      p "warp-tiles: timed %s calls=%d seconds=%.1f" where
        (rounds * List.length arms)
        (Unix.gettimeofday () -. t0);
      result
    in
    let compile_arm ~name products =
      let safe =
        String.map (site.label ^ "_" ^ name) ~f:(fun c -> if Char.is_alphanum c then c else '_')
      in
      let ((ctx, _) as linked) = compile e root ~name:("warp_" ^ safe) site products in
      live := ctx :: !live;
      linked
    in
    Exn.protect
      ~finally:(fun () ->
        List.iter !live ~f:Context.release;
        Context.release root)
      ~f:(fun () ->
        let scalar = compile_arm ~name:"scalar" [ scalar_product e site ] in
        let reference = run_and_read scalar outputs in
        p "warp-tiles: arm %s arm=scalar tile=%S threads=%d" where
          (Autotune.sketch_params_label site.scalar)
          (product_threads (snd scalar));
        (* The shipped one-warp tile's values, by reduction block: dividing a block changes no
           bit. *)
        let one_warp = Hashtbl.create (module Int) in
        let matrix_arm ?(suffix = "") g =
          let linked = compile_arm ~name:(arm_name g ^ suffix) [ matrix_product g e site ] in
          require_tensorized g (snd linked);
          let values = run_and_read linked outputs in
          let a = compare_values ~outputs ~reference values in
          p "warp-tiles: arm %s arm=%s%s share=%dx%d threads=%d %s" where (arm_name g) suffix
            (g.bm / g.rows) (g.bn / g.cols)
            (product_threads (snd linked))
            (agreement_string a);
          if Float.(a.worst > tolerance site) then refused "wrong values";
          if warps g = 1 then Hashtbl.set one_warp ~key:g.bk ~data:values
          else
            Option.iter (Hashtbl.find one_warp g.bk) ~f:(fun reference ->
                let a = compare_values ~outputs ~reference values in
                if a.differing > 0 then
                  refused "not the one-warp tile's bits: %s" (agreement_string a));
          List.iter outputs ~f:(fun tn ->
              if
                not
                  (Poly.equal
                     (Context.buffer_location (fst linked) tn)
                     (Context.buffer_location (fst scalar) tn))
              then refused "the arms do not share the buffer of %s" (name_of tn));
          (linked, values)
        in
        let try_arm ?suffix g =
          try Some (matrix_arm ?suffix g)
          with Refused why | Racy why ->
            fail "%s arm=%s: %s" where (arm_name g) why;
            None
        in
        let controls () =
          let g = List.last_exn (List.filter (geometries site.product) ~f:(fun g -> warps g = 4)) in
          (* A control passes when the checks reject it. *)
          let rejected name why =
            p "warp-tiles: control %s control=%s rejected: %s" where name why
          in
          let compile_faulty name fault =
            compile_arm ~name:("control_" ^ name) [ matrix_product ~fault g e site ]
          in
          let faulty name fault =
            match
              compare_values ~outputs ~reference (run_and_read (compile_faulty name fault) outputs)
            with
            | a when Float.(a.worst > tolerance site) -> rejected name (agreement_string a)
            | a -> fail "%s control=%s accepted: %s" where name (agreement_string a)
            | exception (Refused why | Racy why) ->
                fail "%s control=%s did not run: %s" where name why
          in
          (* The race check itself must refuse this one: it is never launched. *)
          (match compile_faulty "same_share" Same_share with
          | _ -> fail "%s control=same_share compiled" where
          | exception Racy why -> rejected "same_share" (String.prefix why 90)
          | exception Refused why -> fail "%s control=same_share refused otherwise: %s" where why);
          faulty "copy_short" Copy_short;
          if List.length outputs > 1 then faulty "no_companion" No_companion;
          Utils.force_tile_mma_decline := Some true;
          Exn.protect
            ~finally:(fun () -> Utils.force_tile_mma_decline := None)
            ~f:(fun () ->
              match
                require_tensorized g
                  (snd (compile_arm ~name:"control_decline" [ matrix_product g e site ]))
              with
              | () -> fail "%s control=declined_tile accepted" where
              | exception Refused why -> rejected "declined_tile" why);
          (* The same block with every barrier the schedule elided put back: equal bits. *)
          match
            let twin =
              compile_arm ~name:"all_barriers" [ matrix_product ~all_barriers:true g e site ]
            in
            let plain = compile_arm ~name:"elided_barriers" [ matrix_product g e site ] in
            compare_values ~outputs ~reference:(run_and_read twin outputs)
              (run_and_read plain outputs)
          with
          | a when a.differing = 0 ->
              p "warp-tiles: control %s control=all_barriers same bits" where
          | a -> fail "%s control=all_barriers: %s" where (agreement_string a)
          | exception (Refused why | Racy why) ->
              fail "%s control=all_barriers did not run: %s" where why
        in
        let screen () =
          let arms =
            List.filter_map (geometries site.product) ~f:(fun g ->
                Option.map (try_arm g) ~f:(fun (linked, _) -> (g, linked)))
          in
          let zero = compile_arm ~name:"zero" [] in
          let named = List.map arms ~f:(fun (g, linked) -> (arm_name g, linked)) in
          let column, complete, _ =
            timed ~rounds:(rounds 2) ((("scalar", scalar) :: named) @ [ ("zero", zero) ])
          in
          if complete = 0 then fail "%s: no complete timing round" where
          else
            let base = median "scalar" column in
            p "warp-tiles: screen %s rounds=%d zero_ms=%.4f scalar_ms=%.4f %s" where complete
              (median "zero" column) base
              (String.concat ~sep:" "
                 (List.map named ~f:(fun (name, _) ->
                      let ms = median name column in
                      Printf.sprintf "%s=%.4f(%.3f)" name ms (ms /. base))));
            List.iter [ 2; 4 ] ~f:(fun w ->
                List.filter arms ~f:(fun (g, _) -> warps g = w)
                |> List.min_elt ~compare:(fun (a, _) (b, _) ->
                    Float.compare (median (arm_name a) column) (median (arm_name b) column))
                |> Option.iter ~f:(fun (g, _) ->
                    new_picks :=
                      String.concat ~sep:" " [ device; site.digest; arm_name g ] :: !new_picks))
        in
        let confirm () =
          (* One screened arm of each width, of this very segment: anything else is another
             experiment, and more or fewer arms than the design has rounds for. *)
          let chosen =
            List.filter_map [ 2; 4 ] ~f:(fun w ->
                match
                  List.filter picks ~f:(fun (digest, arm) ->
                      String.equal digest site.digest
                      && List.exists (geometries site.product) ~f:(fun g ->
                          warps g = w && String.equal arm (arm_name g)))
                with
                | [ (_, arm) ] ->
                    List.find (geometries site.product) ~f:(fun g -> String.equal arm (arm_name g))
                | found ->
                    fail "%s: %d picks of %d threads for this segment" where (List.length found)
                      (lane_width * w);
                    None)
          in
          if List.length chosen = 2 then
            let twice =
              List.filter_map chosen ~f:(fun g ->
                  match (try_arm g, try_arm ~suffix:"_repeat" g) with
                  | Some (a, _), Some (b, _) -> Some (g, a, b)
                  | _ -> None)
            in
            let again = compile_arm ~name:"scalar_repeat" [ scalar_product e site ] in
            (* The first links in one order, their repeats in the reverse. *)
            let arms =
              (("scalar", scalar) :: List.map twice ~f:(fun (g, a, _) -> (arm_name g, a)))
              @ List.rev_map twice ~f:(fun (g, _, b) -> (arm_name g ^ "_repeat", b))
              @ [ ("scalar_repeat", again) ]
            in
            let column, complete, balanced = timed ~rounds:(rounds 6) arms in
            if complete = 0 then fail "%s: no complete timing round" where
            else
              List.iter twice ~f:(fun (g, _, _) ->
                  let name = arm_name g in
                  let r =
                    Bench_retime.controlled_ratio ~base:(column "scalar")
                      ~base_repeat:(column "scalar_repeat") ~variant:(column name)
                      ~variant_repeat:(column (name ^ "_repeat"))
                  in
                  let resolved = balanced && r.treatment.resolved in
                  p
                    "warp-tiles: confirm %s arm=%s threads=%d rounds=%d balanced=%b %s %s \
                     ratio=%.4f effect_lo=%.4f effect_hi=%.4f control_factor=%.4f verdict=%s"
                    where name
                    (lane_width * warps g)
                    complete balanced
                    (Bench_retime.spread_fields ~name:"scalar_ms"
                       (Bench_retime.spread_of (column "scalar")))
                    (Bench_retime.spread_fields ~name:"matrix_ms"
                       (Bench_retime.spread_of (column name)))
                    r.treatment.ratio r.effect_lo r.effect_hi r.control_factor
                    (if not resolved then "unresolved"
                     else if Float.(r.effect_hi < 1.) then "matrix"
                     else "scalar"))
        in
        match mode with
        | "screen" -> screen ()
        | "confirm" -> confirm ()
        | _ ->
            List.iter (geometries site.product) ~f:(fun g ->
                ignore (try_arm g : ((Context.t * Context.routine) * _) option));
            controls ())
  in
  if not (String.equal mode "list") then
    List.iter sites ~f:(fun site ->
        let t0 = Unix.gettimeofday () in
        (try run_site site
         with Refused why | Racy why -> fail "site=%s precision=%s: %s" site.label precision why);
        p "warp-tiles: done site=%s precision=%s seconds=%.1f" site.label precision
          (Unix.gettimeofday () -. t0));
  if String.equal mode "screen" then
    Stdio.Out_channel.with_file (picks_file ()) ~f:(fun ch ->
        List.iter (List.rev !new_picks) ~f:(fun l -> Stdio.Out_channel.output_string ch (l ^ "\n")));
  p "warp-tiles: %s backend=%s precision=%s sites=%d failures=%d" mode (Context.backend_name ctx)
    precision (List.length sites) !failures;
  if !failures > 0 then Stdlib.exit 1
