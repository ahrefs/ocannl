(* gh-494 waypoint 3: the op-legality oracle over hand-built programs.

   A schedule op's obligation is decided by the affine queries: pairing the op's loop symbols as
   thread identity must leave every write-involving access pair Disjoint or Same_thread, with the
   reduction-reassociation license for Vectorized retypes and Swaps of accumulations. Verdicts are
   three-valued; both proven directions are sound (Op_unknown means "compile and see"). *)

open Base
module Tn = Ir.Tnode
module LL = Ir.Low_level
module Idx = Ir.Indexing
module Sched = Ir.Schedule

let fresh_tn =
  let c = ref 970_000_000 in
  fun label dims ->
    Int.incr c;
    Tn.create (Tn.Specified Ir.Ops.single) ~id:!c ~label:(Tn.Label.of_string label)
      ~unpadded_dims:(lazy dims)
      ~padding:(lazy None)
      ()

let sp = Ir.Ops.single

let for_over ?(extent = 8) sym body =
  LL.For_loop { index = sym; from_ = 0; to_ = extent - 1; body; axis = LL.Serial }

let hand_built ~stmts ~tns_on_device ~tns_local =
  let optimize_ctx = LL.empty_optimize_ctx () in
  let plc = optimize_ctx.LL.placements in
  List.iter tns_on_device ~f:(fun tn ->
      Tn.Placements.update plc tn Tn.On_device (Site "49:test-setup"));
  List.iter tns_local ~f:(fun tn -> Tn.Placements.update plc tn Tn.Local (Site "49:test-setup"));
  let traced_store =
    List.fold (tns_on_device @ tns_local)
      ~init:(Map.empty (module Tn))
      ~f:(fun acc tn -> Map.set acc ~key:tn ~data:(LL.default_traced_array tn))
  in
  let llc = LL.unflat_lines stmts in
  {
    LL.traced_store;
    optimize_ctx;
    llc;
    merge_node = None;
    workgroup_shared = Set.empty (module Tn);
    simdgroup_fragments = Set.empty (module Tn);
    masked_fragments = Set.empty (module Tn);
    swizzled = Map.empty (module Tn);
    pipelined = Map.empty (module Tn);
    privatized_tiles = [];
    zero_fringe = Set.empty (module Tn);
    flip_candidates = [];
    spliced_rbw = Base.Set.empty (module Tn);
    source = llc;
  }

let show = function
  | Sched.Op_legal -> "Legal"
  | Sched.Op_illegal _ -> "Illegal"
  | Sched.Op_unknown _ -> "Unknown"

let p name v = Stdio.printf "%-44s %s\n" name (show v)

let () =
  (* Matmul: zero-init nest plus an accumulation nest. *)
  let a = fresh_tn "a" [| 8; 8 |] and b = fresh_tn "b" [| 8; 8 |] and c = fresh_tn "c" [| 8; 8 |] in
  let i = Idx.get_symbol () and j = Idx.get_symbol () in
  let i2 = Idx.get_symbol () and j2 = Idx.get_symbol () and k = Idx.get_symbol () in
  let get tn idcs = LL.Get (tn, Idx.Index_vec.of_array idcs) in
  let zero_nest =
    for_over i
      (for_over j
         (LL.Set
            {
              tn = c;
              idcs = Idx.Index_vec.of_list [ Idx.Iterator i; Idx.Iterator j ];
              llsc = LL.Constant 0.;
              debug = "";
            }))
  in
  let acc_nest =
    for_over i2
      (for_over j2
         (for_over k
            (LL.Set
               {
                 tn = c;
                 idcs = Idx.Index_vec.of_list [ Idx.Iterator i2; Idx.Iterator j2 ];
                 llsc =
                   LL.Binop
                     ( Ir.Ops.Add,
                       (get c [| Idx.Iterator i2; Idx.Iterator j2 |], sp),
                       ( LL.Binop
                           ( Ir.Ops.Mul,
                             (get a [| Idx.Iterator i2; Idx.Iterator k |], sp),
                             (get b [| Idx.Iterator k; Idx.Iterator j2 |], sp) ),
                         sp ) );
                 debug = "";
               })))
  in
  (* Self-contained kernel: the accumulation nest alone (its rmw serves as the init-carrying form);
     every node is accessed only under this statement, so the intra-nest proof is the whole
     obligation for hardware retypes too. *)
  let opt = hand_built ~stmts:[ acc_nest ] ~tns_on_device:[ a; b; c ] ~tns_local:[] in
  (* Two sibling statements sharing [c]: hardware annotations interleave their threads with no
     grid-wide synchronization, so hardware retypes must downgrade to Unknown (Codex P1) while
     within-nest reorderings (Vectorized, Swap) keep their intra-nest verdicts. *)
  let opt2 = hand_built ~stmts:[ zero_nest; acc_nest ] ~tns_on_device:[ a; b; c ] ~tns_local:[] in
  let check name op = p name (Sched.op_legality opt op) in
  let check2 name op = p name (Sched.op_legality opt2 op) in
  check "retype outer parallel loop to Grid" (Sched.Retype { axis = i2; ty = LL.Grid });
  check "retype inner parallel loop to Workgroup" (Sched.Retype { axis = j2; ty = LL.Workgroup });
  check "retype reduction loop to Grid" (Sched.Retype { axis = k; ty = LL.Grid });
  check "retype reduction loop to Vectorized" (Sched.Retype { axis = k; ty = LL.Vectorized });
  check2 "cross-statement retype to Grid" (Sched.Retype { axis = i2; ty = LL.Grid });
  check2 "cross-statement zero-init loop to Grid" (Sched.Retype { axis = i; ty = LL.Grid });
  check2 "cross-statement Vectorized keeps scope" (Sched.Retype { axis = k; ty = LL.Vectorized });
  check2 "cross-statement swap keeps scope" (Sched.Swap { outer = i2; inner = j2 });
  check "swap parallel pair" (Sched.Swap { outer = i2; inner = j2 });
  check "swap parallel with reduction" (Sched.Swap { outer = j2; inner = k });
  check "swap non-nested loops" (Sched.Swap { outer = i2; inner = k });
  (let op, _, _ = Sched.split ~axis:k ~factor:4 ~outer:LL.Serial ~inner:LL.Workgroup in
   check "split reduction with Workgroup inner" op);
  (let op, _, _ = Sched.split ~axis:j2 ~factor:4 ~outer:LL.Serial ~inner:LL.Workgroup in
   check "split parallel with Workgroup inner" op);
  (let op, _, _ = Sched.split ~axis:k ~factor:4 ~outer:LL.Serial ~inner:LL.Serial in
   check "split reduction serial/serial" op);
  check "unroll reduction" (Sched.Unroll { axis = k; materialize = false });

  (* Stage: apply's precondition surface is probed hermetically (a raising apply is a proven
     Illegal), then the containment query [Affine.read_covered_before] proves the staged tile covers
     the remapped reads — a covered serial packing stage is Legal; shared staging stays Unknown
     (barriers and launch geometry are validated downstream). *)
  let stage ?(source = a) ?(tile_loops = [ k ]) ?(shared = false) ?(cooperative = None)
      ?(hoisted = false) ?(swizzle = None) ?(pad_stride = None) ?(pipeline_depth = 1) () =
    Sched.Stage
      {
        source;
        tile_loops;
        shared;
        cooperative;
        hoisted;
        swizzle;
        pad_stride;
        pipeline_depth;
        tile_prec = None;
      }
  in
  check "stage packing proves coverage" (stage ());
  check "stage packing two tile loops" (stage ~tile_loops:[ i2; k ] ());
  check "stage of a written source" (stage ~source:c ~tile_loops:[ i2; j2 ] ());
  check "stage tile loop absent from the read" (stage ~tile_loops:[ j2 ] ());
  check "stage shared stays unknown" (stage ~shared:true ());
  check "stage hoisted without host-init data" (stage ~hoisted:true ());
  check "stage cooperative requires shared" (stage ~cooperative:(Some 32) ());
  (* gh-ocannl-1147: only the reads that vary with the tile loops are staged; a second consumer of
     the unwritten source at another index vector (here a transposing copy in its own nest) keeps
     reading the source. Two index vectors under the tile loops are still refused (v1). *)
  let e = fresh_tn "e" [| 8; 8 |] and i3 = Idx.get_symbol () and j3 = Idx.get_symbol () in
  let module B = Ll_test in
  let transposed_reader =
    for_over i3
      (for_over j3 (B.set e [| B.iter i3; B.iter j3 |] (B.get a [| B.iter j3; B.iter i3 |])))
  in
  let two_readers =
    hand_built ~stmts:[ acc_nest; transposed_reader ] ~tns_on_device:[ a; b; c; e ] ~tns_local:[]
  in
  p "stage with a second reader in another nest" (Sched.op_legality two_readers (stage ()));
  let cell = [| B.iter i2; B.iter j2 |] in
  let two_vectors_under_k =
    for_over i2
      (for_over j2
         (for_over k
            (B.set c cell
               (B.add (B.get c cell)
                  (B.mul (B.get a [| B.iter i2; B.iter k |]) (B.get a [| B.iter k; B.iter j2 |]))))))
  in
  p "stage two index vectors under the tile loop"
    (Sched.op_legality
       (hand_built ~stmts:[ two_vectors_under_k ] ~tns_on_device:[ a; c ] ~tns_local:[])
       (stage ()));

  (* Tensorize: role-assignment validity is decided by probing apply's micro-kernel recognition —
     the k role must be the (only) rmw-carrying loop and i/j the output dims, so of the 6 role
     permutations of the [i2 x j2 x k] accumulation only the identity assignment survives; the
     affine queries then prove i/j iteration independence (reduction reassociation licensed). *)
  let tz ~i ~j ~k name ck = ck name (fst (Sched.tensorize ~i ~j ~k ~simd_width:32 ())) in
  tz ~i:i2 ~j:j2 ~k "tensorize valid roles" check;
  tz ~i:j2 ~j:i2 ~k "tensorize i/j roles swapped" check;
  tz ~i:i2 ~j:k ~k:j2 "tensorize j role on the reduction" check;
  tz ~i:k ~j:j2 ~k:i2 "tensorize i role on the reduction" check;
  tz ~i:j2 ~j:k ~k:i2 "tensorize rotated roles (j k i)" check;
  tz ~i:k ~j:i2 ~k:j2 "tensorize rotated roles (k i j)" check;
  tz ~i:i2 ~j:j2 ~k "tensorize with cross-statement sharing" check2;

  (* A genuinely order-sensitive serial loop: lagged self-reference. *)
  let x = fresh_tn "x" [| 9 |] in
  let t = Idx.get_symbol () in
  let lag_nest =
    for_over t
      (LL.Set
         {
           tn = x;
           idcs = Idx.Index_vec.singleton (Idx.affine ~symbols:[ (1, t) ] ~offset:1);
           llsc =
             LL.Binop
               ( Ir.Ops.Add,
                 (get x [| Idx.Iterator t |], sp),
                 (get x [| Idx.affine ~symbols:[ (1, t) ] ~offset:1 |], sp) );
           debug = "";
         })
  in
  let opt_lag = hand_built ~stmts:[ lag_nest ] ~tns_on_device:[ x ] ~tns_local:[] in
  p "retype lagged recurrence to Grid"
    (Sched.op_legality opt_lag (Sched.Retype { axis = t; ty = LL.Grid }));

  (* The autotuner's menu contract on a REAL lowered matmul (not hand-built): the menu proposes all
     role permutations of a serial accumulation triple, and the oracle gates them. Pruning must
     remove exactly the proposals whose [Schedule.apply] raises (the candidate compile would fail)
     and never a viable candidate — assert the equivalence per permutation. *)
  let open Ocannl.Operation.DSL_modules in
  let m = 8 in
  let mav =
    Array.init (m * m) ~f:(Ll_test.cycle_flat ~dims:[| m; m |] ~modulus:5 ~offset:0. ~stride:0.5)
  in
  let mbv =
    Array.init (m * m) ~f:(Ll_test.cycle_flat ~dims:[| m; m |] ~modulus:7 ~offset:(-3.) ~stride:1.)
  in
  let ma = TDSL.ndarray mav ~label:[ "olma" ] ~input_dims:[ m ] ~output_dims:[ m ] () in
  let mb = TDSL.ndarray mbv ~label:[ "olmb" ] ~input_dims:[ m ] ~output_dims:[ m ] () in
  let%op olmc = ma * mb in
  let mm_comp = Ocannl.Train.forward olmc in
  let captured = ref None in
  let ctx = Context.auto () in
  let _ctx, _routine =
    Context.compile
      ~lowered_transform:(fun o ->
        captured := Some o;
        [ o ])
      ctx mm_comp Idx.Empty
  in
  let mm_opt = Option.value_exn !captured in
  (* The serial accumulation triple, as the menu's [collect_serial_triples] sees it. *)
  let strip stmts = List.filter stmts ~f:(function LL.Noop | LL.Comment _ -> false | _ -> true) in
  let rec find_triple (llc : LL.t) : (Idx.symbol * Idx.symbol * Idx.symbol) option =
    match llc with
    | LL.Seq (a, b) -> ( match find_triple a with Some _ as r -> r | None -> find_triple b)
    | LL.If { body; _ } -> find_triple body
    | LL.For_loop { index = ti; axis = LL.Serial; from_ = 0; body; _ } -> (
        match strip (LL.flat_lines [ body ]) with
        | [ LL.For_loop { index = tj; axis = LL.Serial; from_ = 0; body = jb; _ } ] -> (
            match strip (LL.flat_lines [ jb ]) with
            | [ LL.For_loop { index = tk; axis = LL.Serial; from_ = 0; body = kb; _ } ] -> (
                match strip (LL.flat_lines [ kb ]) with
                | [ LL.Set _ ] -> Some (ti, tj, tk)
                | _ -> None)
            | _ -> None)
        | _ -> None)
    | LL.For_loop { body; _ } -> find_triple body
    | _ -> None
  in
  let ti, tj, tk = Option.value_exn (find_triple mm_opt.LL.llc) in
  let perms =
    [
      ("i j k", ti, tj, tk);
      ("i k j", ti, tk, tj);
      ("j i k", tj, ti, tk);
      ("j k i", tj, tk, ti);
      ("k i j", tk, ti, tj);
      ("k j i", tk, tj, ti);
    ]
  in
  let viable = ref 0 in
  List.iter perms ~f:(fun (label, i, j, k) ->
      let op = fst (Sched.tensorize ~i ~j ~k ~simd_width:1 ()) in
      let verdict = Sched.op_legality mm_opt op in
      let hermetic = LL.hermetic_copy mm_opt in
      let applies =
        match Sched.apply [ op ] hermetic with
        | (_ : LL.optimized) -> true
        | exception Invalid_argument _ -> false
      in
      if applies then Int.incr viable;
      let pruned = match verdict with Sched.Op_illegal _ -> true | _ -> false in
      let sound = Bool.( = ) pruned (not applies) in
      Stdio.printf "menu tensorize roles (%s): %-8s apply %s  pruning %s\n" label (show verdict)
        (if applies then "succeeds" else "raises")
        (if sound then "sound" else "UNSOUND");
      Verdict.claim ("menu tensorize roles (" ^ label ^ "): pruning sound") sound);
  Stdio.printf "viable tensorize permutations survive the gate: %s\n"
    (if !viable > 0 then "yes" else "NO");
  Verdict.claim "viable tensorize permutations survive the gate" (!viable > 0);

  (* Sequential checking: verdicts against progressively applied code, stopping at illegal. *)
  let sched =
    [
      Sched.Retype { axis = i2; ty = LL.Grid };
      Sched.Retype { axis = k; ty = LL.Workgroup };
      Sched.Retype { axis = j2; ty = LL.Workgroup };
    ]
  in
  Stdio.printf "schedule_legality stops at the illegal op:\n";
  List.iter (Sched.schedule_legality opt sched) ~f:(fun (op, v) ->
      let label =
        match op with
        | Sched.Retype { axis; ty } ->
            Printf.sprintf "  Retype %s %s" (Idx.symbol_ident axis)
              (Sexp.to_string (LL.sexp_of_axis_type ty))
        | _ -> "  <op>"
      in
      p label v)

let () =
  let first_write_is_named reverse =
    let a = fresh_tn "write_a" [| 1 |] in
    let b = fresh_tn "write_b" [| 1 |] in
    let first, second = if reverse then (b, a) else (a, b) in
    let i = Idx.get_symbol () in
    let write tn = Ll_test.set tn [| Idx.Fixed_idx 0 |] (LL.Constant 7.) in
    let body = for_over i (LL.Seq (write first, write second)) in
    let opt = hand_built ~stmts:[ body ] ~tns_on_device:[ a; b ] ~tns_local:[] in
    match Sched.op_legality opt (Sched.Retype { axis = i; ty = LL.Grid }) with
    | Sched.Op_illegal witness ->
        let name = Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name first) in
        String.is_prefix witness ~prefix:(name ^ ":")
    | Sched.Op_legal | Sched.Op_unknown _ -> false
  in
  Verdict.Claims.p_all "parallel-write refusal names the first write in program order"
    (List.init 16 ~f:(fun i -> i % 2 = 0))
    ~f:first_write_is_named

(* gh-ocannl-1463 Slice 2: backend-parameterised per-move verdicts via [?facts]. *)
let () =
  let open Verdict.Claims in
  let gpu_facts = Ll_test.cuda_like_legality_facts () in
  let cc_facts = Ll_test.cc_legality_facts () in
  let is_illegal = function
    | Sched.Op_illegal _ -> true
    | Sched.Op_legal | Sched.Op_unknown _ -> false
  in
  let is_unknown = function
    | Sched.Op_unknown _ -> true
    | Sched.Op_legal | Sched.Op_illegal _ -> false
  in
  let not_illegal v = not (is_illegal v) in
  (* 1. Colliding affine map mentioning the proposed axis ([acc[i + j]] under Workgroup j),
     separated twin ([acc[2*i + j]]), and enclosing pinned guard ([If (j == 0)]). *)
  let acc_col = fresh_tn "f_acc_col" [| 16 |] in
  let j1 = Idx.get_symbol () and i1 = Idx.get_symbol () in
  let col_stmt =
    Ll_test.loop_n ~axis:LL.Workgroup j1 2
      (for_over ~extent:4 i1
         (Ll_test.set acc_col
            [| Idx.affine ~symbols:[ (1, i1); (1, j1) ] ~offset:0 |]
            (LL.Constant 1.)))
  in
  let opt_col = hand_built ~stmts:[ col_stmt ] ~tns_on_device:[ acc_col ] ~tns_local:[] in
  let retype_i1 = Sched.Retype { axis = i1; ty = LL.Workgroup } in
  p "facts: colliding acc[i + j] under Workgroup j is Op_legal without facts and under CC facts"
    (Sched.equal_op_verdict (Sched.op_legality opt_col retype_i1) Sched.Op_legal
    && Sched.equal_op_verdict (Sched.op_legality ~facts:cc_facts opt_col retype_i1) Sched.Op_legal);
  p "facts: colliding acc[i + j] under Workgroup j becomes Op_illegal under GPU facts"
    (is_illegal (Sched.op_legality ~facts:gpu_facts opt_col retype_i1));
  let sep_stmt =
    Ll_test.loop_n ~axis:LL.Workgroup j1 2
      (for_over ~extent:4 i1
         (Ll_test.set acc_col
            [| Idx.affine ~symbols:[ (2, i1); (1, j1) ] ~offset:0 |]
            (LL.Constant 1.)))
  in
  let opt_sep = hand_built ~stmts:[ sep_stmt ] ~tns_on_device:[ acc_col ] ~tns_local:[] in
  p "facts: separated twin acc[2*i + j] is not refused under GPU facts"
    (not_illegal (Sched.op_legality ~facts:gpu_facts opt_sep retype_i1));
  let pinned_stmt =
    Ll_test.loop_n ~axis:LL.Workgroup j1 2
      (Ll_test.if_idx
         (Ll_test.eq (Ll_test.embed j1) (Ll_test.ic 0))
         (for_over ~extent:4 i1
            (Ll_test.set acc_col
               [| Idx.affine ~symbols:[ (1, i1); (1, j1) ] ~offset:0 |]
               (LL.Constant 1.))))
  in
  let opt_pinned = hand_built ~stmts:[ pinned_stmt ] ~tns_on_device:[ acc_col ] ~tns_local:[] in
  p "facts: enclosing pinned guard If (j == 0) prevents false refusal on acc[i + j]"
    (not_illegal (Sched.op_legality ~facts:gpu_facts opt_pinned retype_i1));
  (* 2. Storage classes: workgroup_shared vs thread-private Local under Workgroup vs Grid. *)
  let sh = fresh_tn "f_sh" [| 1 |] and priv = fresh_tn "f_priv" [| 1 |] in
  let i2 = Idx.get_symbol () in
  let sh_stmt = for_over ~extent:4 i2 (Ll_test.set sh [| Idx.Fixed_idx 0 |] (LL.Constant 2.)) in
  let priv_stmt = for_over ~extent:4 i2 (Ll_test.set priv [| Idx.Fixed_idx 0 |] (LL.Constant 2.)) in
  let opt_sh =
    {
      (hand_built ~stmts:[ sh_stmt ] ~tns_on_device:[] ~tns_local:[ sh ]) with
      LL.workgroup_shared = Set.singleton (module Tn) sh;
    }
  in
  let opt_priv = hand_built ~stmts:[ priv_stmt ] ~tns_on_device:[] ~tns_local:[ priv ] in
  p "facts: unseparated workgroup_shared store is Op_illegal under Workgroup but not Grid"
    (is_illegal
       (Sched.op_legality ~facts:gpu_facts opt_sh (Sched.Retype { axis = i2; ty = LL.Workgroup }))
    && not_illegal
         (Sched.op_legality ~facts:gpu_facts opt_sh (Sched.Retype { axis = i2; ty = LL.Grid })));
  p "facts: unseparated thread-private Local store is not refused under GPU Workgroup"
    (not_illegal
       (Sched.op_legality ~facts:gpu_facts opt_priv (Sched.Retype { axis = i2; ty = LL.Workgroup })));
  (* 3. Hardware Split with remainder guard on colliding vs separated workgroup-shared stores. Using
     a [workgroup_shared] tile (routine-local scratch) ensures the backend-free oracle leaves the
     move [Op_unknown] (as do CC facts), so GPU facts alone are what refuse the colliding split. *)
  let sp_sh = fresh_tn "f_sp_sh" [| 10 |] in
  let k_sp = Idx.get_symbol () in
  let sp_col_stmt =
    for_over ~extent:10 k_sp (Ll_test.set sp_sh [| Idx.Fixed_idx 0 |] (LL.Constant 3.))
  in
  let sp_sep_stmt =
    for_over ~extent:10 k_sp (Ll_test.set sp_sh [| Idx.Iterator k_sp |] (LL.Constant 3.))
  in
  let opt_sp_col =
    {
      (hand_built ~stmts:[ sp_col_stmt ] ~tns_on_device:[] ~tns_local:[ sp_sh ]) with
      LL.workgroup_shared = Set.singleton (module Tn) sp_sh;
    }
  in
  let opt_sp_sep =
    {
      (hand_built ~stmts:[ sp_sep_stmt ] ~tns_on_device:[] ~tns_local:[ sp_sh ]) with
      LL.workgroup_shared = Set.singleton (module Tn) sp_sh;
    }
  in
  let split_hw, _, _ = Sched.split ~axis:k_sp ~factor:3 ~outer:LL.Serial ~inner:LL.Workgroup in
  p
    "facts: hardware Split on a workgroup_shared tile stays Op_unknown without facts and under CC \
     facts"
    (is_unknown (Sched.op_legality opt_sp_col split_hw)
    && is_unknown (Sched.op_legality ~facts:cc_facts opt_sp_col split_hw));
  p "facts: hardware Split with remainder guard refuses colliding store and admits separated store"
    (is_illegal (Sched.op_legality ~facts:gpu_facts opt_sp_col split_hw)
    && not_illegal (Sched.op_legality ~facts:gpu_facts opt_sp_sep split_hw));
  (* 4. Duplicate loop occurrences under the same symbol on workgroup_shared tiles: first copy
     separated, second copy colliding. Backend-free [op_legality] and CC facts both leave it
     [Op_unknown], so GPU facts must inspect every occurrence to refuse it. *)
  let d_sep = fresh_tn "f_dup_sep" [| 4 |] and d_col = fresh_tn "f_dup_col" [| 1 |] in
  let idup = Idx.get_symbol () in
  let opt_dup =
    {
      (hand_built
         ~stmts:
           [
             for_over ~extent:4 idup (Ll_test.set d_sep [| Idx.Iterator idup |] (LL.Constant 1.));
             for_over ~extent:4 idup (Ll_test.set d_col [| Idx.Fixed_idx 0 |] (LL.Constant 1.));
           ]
         ~tns_on_device:[] ~tns_local:[ d_sep; d_col ])
      with
      LL.workgroup_shared = Set.of_list (module Tn) [ d_sep; d_col ];
    }
  in
  let retype_idup = Sched.Retype { axis = idup; ty = LL.Workgroup } in
  p
    "facts: duplicate occurrences on workgroup_shared tiles stay Op_unknown without facts and \
     under CC facts"
    (is_unknown (Sched.op_legality opt_dup retype_idup)
    && is_unknown (Sched.op_legality ~facts:cc_facts opt_dup retype_idup));
  p "facts: duplicate occurrences refuse when any occurrence collides"
    (is_illegal (Sched.op_legality ~facts:gpu_facts opt_dup retype_idup));
  (* 5. Unit-extent outer-local loop beside a wider sibling stays Op_unknown per move (no
     kernel-wide slot maxima imported into op_legality). *)
  let u_out = fresh_tn "f_unit_out" [| 8 |] and u_loc_tn = fresh_tn "f_unit_loc" [| 1 |] in
  let u_loc = LL.get_scope u_loc_tn in
  let iw = Idx.get_symbol () and iu = Idx.get_symbol () in
  let unit_outer_opt =
    hand_built
      ~stmts:
        [
          Ll_test.loop_n ~axis:LL.Workgroup iw 8
            (Ll_test.set u_out [| Idx.Iterator iw |] (LL.Constant 1.));
          Ll_test.declare_local u_loc;
          LL.Set_local (u_loc, LL.Constant 0.);
          for_over ~extent:1 iu (LL.Set_local (u_loc, LL.Constant 2.));
        ]
      ~tns_on_device:[ u_out ] ~tns_local:[]
  in
  p "facts: unit-extent outer-local loop beside wider Workgroup sibling stays Op_unknown per move"
    (is_unknown
       (Sched.op_legality ~facts:gpu_facts unit_outer_opt
          (Sched.Retype { axis = iu; ty = LL.Workgroup })));
  (* 6. Over-refusal control: two-nest schedule where move 1 leaves sibling nest temporarily
     uncovered must not be refused by per-move op_legality. *)
  let c1 = fresh_tn "f_comp_a" [| 4 |] and c2 = fresh_tn "f_comp_b" [| 4 |] in
  let ca = Idx.get_symbol () and cb = Idx.get_symbol () in
  let opt_two =
    hand_built
      ~stmts:
        [
          for_over ~extent:4 ca (Ll_test.set c1 [| Idx.Iterator ca |] (LL.Constant 1.));
          for_over ~extent:4 cb (Ll_test.set c2 [| Idx.Iterator cb |] (LL.Constant 2.));
        ]
      ~tns_on_device:[ c1; c2 ] ~tns_local:[]
  in
  let two_verdicts =
    Sched.schedule_legality ~facts:gpu_facts opt_two
      [ Sched.Retype { axis = ca; ty = LL.Grid }; Sched.Retype { axis = cb; ty = LL.Grid } ]
  in
  p "facts: two-nest companion retype chain returns verdicts for both retypes"
    (List.length two_verdicts = 2);
  p_all
    "facts: two-nest companion retype chain is not refused mid-chain for temporary coverage debt"
    two_verdicts ~f:(fun (_, v) -> not_illegal v)
