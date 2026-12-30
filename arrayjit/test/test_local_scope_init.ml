(* Regression test for gh-ocannl-340: Local_scope and Declare_local declarations should omit the [=
   0] initializer when the body writes the local before any read (non-recurrent case), and keep it
   when the body reads the local before the first write (recurrent/accumulator case).

   This exercises [reads_scope_before_set] directly and checks generated C via [compile_main]. *)

open Base
module Tn = Ir.Tnode
module Ops = Ir.Ops
module Idx = Ir.Indexing
module LL = Ir.Low_level
module B = Ll_builders

let make_tn ~id ~label =
  Tn.Create.node (Tn.Default Ops.single) ~id ~label:(Tn.Label.of_string label)
    ~unpadded_dims:(lazy [| 1 |])
    ~padding:(lazy None)
    ()

let make_optimized llc =
  LL.
    {
      traced_store = Map.empty (module Tn);
      optimize_ctx = Ir.Low_level.empty_optimize_ctx ();
      llc;
      merge_node = None;
      workgroup_shared = Base.Set.empty (module Tn);
      simdgroup_fragments = Base.Set.empty (module Tn);
      masked_fragments = Base.Set.empty (module Tn);
      swizzled = Base.Map.empty (module Tn);
      pipelined = Base.Map.empty (module Tn);
      privatized_tiles = [];
      zero_fringe = Base.Set.empty (module Tn);
      flip_candidates = [];
      spliced_rbw = Base.Set.empty (module Tn);
      source = llc;
    }

let pp llc =
  let optimized = make_optimized llc in
  let module Syntax = Ir.C_syntax.C_syntax (Ir.C_syntax.Pure_C_config (struct
    let procs = [| optimized.LL.llc |]
    let full_printf_support = true
  end))
  in
  PPrint.ToChannel.pretty 0.9 100 Stdio.stdout
    (Syntax.compile_main
       (Syntax.create_render_ctx ~name:"local_scope_init" (Ll_builders.sealed optimized))
       llc)

(* ===== reads_scope_before_set unit tests ===== *)

let () =
  let tn = make_tn ~id:1 ~label:"t" in
  let id : LL.scope_id = { tn; scope_id = 1 } in

  (* write-before-read: Set_local(id, constant) -- target written first, no read needed *)
  let body_write_first = LL.Set_local (id, LL.Constant 0.) in
  assert (not (LL.reads_scope_before_set id body_write_first));

  (* read-before-write: acc = acc + 1 -- target read in value expression *)
  let body_acc =
    LL.Set_local
      (id, LL.Binop (Ops.Add, (LL.Get_local id, Ops.single), (LL.Constant 1., Ops.single)))
  in
  assert (LL.reads_scope_before_set id body_acc);

  (* Seq: write first, then read-via-get_local -- the first Set_local dominates *)
  let body_write_then_use =
    LL.Seq
      ( LL.Set_local (id, LL.Constant 0.),
        LL.Set_local
          (id, LL.Binop (Ops.Add, (LL.Get_local id, Ops.single), (LL.Constant 1., Ops.single))) )
  in
  assert (not (LL.reads_scope_before_set id body_write_then_use));

  (* Loop with write body -- write is definite when from_ <= to_ *)
  let idx = Idx.get_symbol () in
  let loop_with_write = B.loop ~upto:3 idx (LL.Set_local (id, LL.Constant 1.)) in
  assert (not (LL.reads_scope_before_set id loop_with_write));

  (* Loop with read body -- reads always count *)
  let loop_with_read =
    B.loop ~upto:3 idx
      (LL.Set_local
         (id, LL.Binop (Ops.Add, (LL.Get_local id, Ops.single), (LL.Constant 1., Ops.single))))
  in
  assert (LL.reads_scope_before_set id loop_with_read);

  (* Noop body: the local is never written -- needs initialization so the Local_scope expression
     value is not an uninitialized C local. scan returns `Neither`, which must map to true (needs
     init). *)
  assert (LL.reads_scope_before_set id LL.Noop);

  (* Empty loop (from_ > to_): write is NOT definite (loop never runs), so the local may be
     uninitialized after the body -- needs initialization. scan returns `Neither` for the same
     reason as Noop, so this must also return true. *)
  let empty_loop_write = B.loop ~from_:5 ~upto:0 idx (LL.Set_local (id, LL.Constant 1.)) in
  assert (LL.reads_scope_before_set id empty_loop_write);

  (* Empty loop followed by accumulator read: scan returns `Read` (the accumulator step reads the
     local after the non-definite empty-loop write), which also maps to true. A mutation that treats
     the empty-loop write as definite would make scan return `Written` after the Seq's first
     component and suppress this `Read`, failing here. *)
  let empty_loop_then_acc =
    LL.Seq
      ( empty_loop_write,
        LL.Set_local
          (id, LL.Binop (Ops.Add, (LL.Get_local id, Ops.single), (LL.Constant 1., Ops.single))) )
  in
  assert (LL.reads_scope_before_set id empty_loop_then_acc);

  (* If-guarded write: write is NOT definite (guard may be false), so the local needs initialization
     both alone and when followed by an accumulator read. *)
  let if_guarded_write = B.if_ (LL.Constant 1.) (LL.Set_local (id, LL.Constant 1.)) in
  assert (LL.reads_scope_before_set id if_guarded_write);
  let if_write_then_acc =
    LL.Seq
      ( if_guarded_write,
        LL.Set_local
          (id, LL.Binop (Ops.Add, (LL.Get_local id, Ops.single), (LL.Constant 1., Ops.single))) )
  in
  assert (LL.reads_scope_before_set id if_write_then_acc);
  (* An unconditional write after an If-guarded write dominates when neither guard nor body reads
     the local. *)
  let if_write_then_write = LL.Seq (if_guarded_write, LL.Set_local (id, LL.Constant 2.)) in
  assert (not (LL.reads_scope_before_set id if_write_then_write));

  (* Read in the If guard condition: must count as a read before any later write (both alone and
     when followed by an unconditional write). *)
  let if_read_in_guard = B.if_ (LL.Get_local id) LL.Noop in
  assert (LL.reads_scope_before_set id if_read_in_guard);
  let if_read_in_guard_then_write = LL.Seq (if_read_in_guard, LL.Set_local (id, LL.Constant 1.)) in
  assert (LL.reads_scope_before_set id if_read_in_guard_then_write);
  let if_read_in_guard_with_body_write =
    LL.Seq
      ( B.if_ (LL.Get_local id) (LL.Set_local (id, LL.Constant 1.)),
        LL.Set_local (id, LL.Constant 2.) )
  in
  assert (LL.reads_scope_before_set id if_read_in_guard_with_body_write);
  (* Read in the If body before a later unconditional write still counts as read-before-write. *)
  let if_read_in_body_then_write =
    LL.Seq
      ( B.if_ (LL.Constant 1.)
          (LL.Set_local
             (id, LL.Binop (Ops.Add, (LL.Get_local id, Ops.single), (LL.Constant 1., Ops.single)))),
        LL.Set_local (id, LL.Constant 2.) )
  in
  assert (LL.reads_scope_before_set id if_read_in_body_then_write);

  Stdio.printf "reads_scope_before_set: all unit assertions passed\n%!"

(* ===== C codegen: inline Local_scope, write-before-read (no init) ===== *)

let () =
  let tn_src = make_tn ~id:2 ~label:"src" in
  let tn_out = make_tn ~id:3 ~label:"out" in
  let id : LL.scope_id = { tn = tn_src; scope_id = 10 } in
  (* Body: unconditional assignment from tensor -- local is written before any read. *)
  let body = LL.Set_local (id, B.get tn_src [| Idx.Fixed_idx 0 |]) in
  let local_scope =
    LL.Local_scope { id; body; orig_indices = Idx.Index_vec.empty; mint = LL.Inlined_computation }
  in
  let llc = B.set ~debug:"write-first" tn_out [| Idx.Fixed_idx 0 |] local_scope in
  Stdio.printf "=== Local_scope write-before-read (no init): ===\n";
  pp llc;
  Stdio.printf "\n%!"

(* ===== C codegen: inline Local_scope, read-before-write (needs init) ===== *)

let () =
  let tn_src = make_tn ~id:4 ~label:"src2" in
  let tn_out = make_tn ~id:5 ~label:"out2" in
  let id : LL.scope_id = { tn = tn_src; scope_id = 20 } in
  (* Body: accumulator loop -- local is read before written. *)
  let idx = Idx.get_symbol () in
  let body =
    B.loop ~upto:3 idx
      (LL.Set_local
         ( id,
           LL.Binop
             ( Ops.Add,
               (LL.Get_local id, Ops.single),
               (B.get tn_src [| Idx.Iterator idx |], Ops.single) ) ))
  in
  let local_scope =
    LL.Local_scope { id; body; orig_indices = Idx.Index_vec.empty; mint = LL.Inlined_computation }
  in
  let llc = B.set ~debug:"accumulator" tn_out [| Idx.Fixed_idx 0 |] local_scope in
  Stdio.printf "=== Local_scope read-before-write (needs init): ===\n";
  pp llc;
  Stdio.printf "\n%!"

(* ===== C codegen: Noop body (needs init -- Neither case) ===== *)
(* A Local_scope whose body is Noop never writes the local, so the expression value
   would be an uninitialized C local without the initializer. *)

let () =
  let tn_src = make_tn ~id:14 ~label:"src_noop" in
  let tn_out = make_tn ~id:15 ~label:"out_noop" in
  let id : LL.scope_id = { tn = tn_src; scope_id = 60 } in
  let local_scope =
    LL.Local_scope
      { id; body = LL.Noop; orig_indices = Idx.Index_vec.empty; mint = LL.Inlined_computation }
  in
  let llc = B.set ~debug:"noop-body" tn_out [| Idx.Fixed_idx 0 |] local_scope in
  Stdio.printf "=== Local_scope Noop body (needs init, Neither case): ===\n";
  pp llc;
  Stdio.printf "\n%!"

(* ===== C codegen: empty-loop write then accumulator (needs init) ===== *)
(* The empty loop body write is not definite, so the following accumulator read is
   read-before-write -> declaration must keep the = 0 initializer. *)

let () =
  let tn_src = make_tn ~id:12 ~label:"src_el" in
  let tn_out = make_tn ~id:13 ~label:"out_el" in
  let id : LL.scope_id = { tn = tn_src; scope_id = 50 } in
  let idx = Idx.get_symbol () in
  let empty_loop = B.loop ~from_:5 ~upto:0 idx (LL.Set_local (id, LL.Constant 0.)) in
  let acc_step =
    LL.Set_local
      (id, LL.Binop (Ops.Add, (LL.Get_local id, Ops.single), (LL.Constant 1., Ops.single)))
  in
  let body = LL.Seq (empty_loop, acc_step) in
  let local_scope =
    LL.Local_scope { id; body; orig_indices = Idx.Index_vec.empty; mint = LL.Inlined_computation }
  in
  let llc = B.set ~debug:"empty-loop-then-acc" tn_out [| Idx.Fixed_idx 0 |] local_scope in
  Stdio.printf "=== Local_scope empty-loop-write then accumulator (needs init): ===\n";
  pp llc;
  Stdio.printf "\n%!"

(* ===== C codegen: hoisted Declare_local, write-before-read (no init) ===== *)

let () =
  let tn_src = make_tn ~id:6 ~label:"src3" in
  let tn_out1 = make_tn ~id:7 ~label:"out3" in
  let tn_out2 = make_tn ~id:8 ~label:"out4" in
  let scope1 : LL.scope_id = { tn = tn_src; scope_id = 30 } in
  let scope2 : LL.scope_id = { tn = tn_src; scope_id = 31 } in
  (* Simple write-before-read local scope (shared between two statements) *)
  let make_scope sid orig_indices =
    LL.Local_scope
      {
        id = sid;
        body = LL.Set_local (sid, B.get tn_src [| Idx.Fixed_idx 0 |]);
        orig_indices = Idx.Index_vec.of_array orig_indices;
        mint = LL.Inlined_computation;
      }
  in
  let stmt1 = B.set tn_out1 [| Idx.Fixed_idx 0 |] (make_scope scope1 [||]) in
  let stmt2 = B.set tn_out2 [| Idx.Fixed_idx 0 |] (make_scope scope2 [||]) in
  let hoisted = LL.hoist_cross_statement_cse (LL.Seq (stmt1, stmt2)) in
  Stdio.printf "=== Hoisted Declare_local write-before-read (no init): ===\n";
  pp hoisted;
  Stdio.printf "\n%!"

(* ===== C codegen: hoisted Declare_local, read-before-write (needs init) ===== *)

let () =
  let tn_src = make_tn ~id:9 ~label:"src4" in
  let tn_out1 = make_tn ~id:10 ~label:"out5" in
  let tn_out2 = make_tn ~id:11 ~label:"out6" in
  let scope1 : LL.scope_id = { tn = tn_src; scope_id = 40 } in
  let scope2 : LL.scope_id = { tn = tn_src; scope_id = 41 } in
  let idx1 = Idx.get_symbol () in
  let idx2 = Idx.get_symbol () in
  (* Accumulator-style local scope (shared between two statements) *)
  let make_acc_scope sid idx =
    LL.Local_scope
      {
        id = sid;
        body =
          B.loop ~upto:3 idx
            (LL.Set_local
               ( sid,
                 LL.Binop
                   ( Ops.Add,
                     (LL.Get_local sid, Ops.single),
                     (B.get tn_src [| Idx.Iterator idx |], Ops.single) ) ));
        orig_indices = Idx.Index_vec.empty;
        mint = LL.Inlined_computation;
      }
  in
  let stmt1 = B.set tn_out1 [| Idx.Fixed_idx 0 |] (make_acc_scope scope1 idx1) in
  let stmt2 = B.set tn_out2 [| Idx.Fixed_idx 0 |] (make_acc_scope scope2 idx2) in
  let hoisted = LL.hoist_cross_statement_cse (LL.Seq (stmt1, stmt2)) in
  Stdio.printf "=== Hoisted Declare_local read-before-write (needs init): ===\n";
  pp hoisted;
  Stdio.printf "\n%!"

(* ===== C codegen: If-guarded write then accumulator (needs init) ===== *)

let () =
  let tn_src = make_tn ~id:16 ~label:"src_ifw" in
  let tn_out = make_tn ~id:17 ~label:"out_ifw" in
  let id : LL.scope_id = { tn = tn_src; scope_id = 70 } in
  let body =
    LL.Seq
      ( B.if_ (B.get tn_src [| Idx.Fixed_idx 0 |]) (LL.Set_local (id, LL.Constant 1.)),
        LL.Set_local
          (id, LL.Binop (Ops.Add, (LL.Get_local id, Ops.single), (LL.Constant 2., Ops.single))) )
  in
  let local_scope = B.scope_of id body in
  let llc = B.set ~debug:"if-write-then-acc" tn_out [| Idx.Fixed_idx 0 |] local_scope in
  Stdio.printf "=== Local_scope If-guarded write then accumulator (needs init): ===\n";
  pp llc;
  Stdio.printf "\n%!"

(* ===== C codegen: read in If guard then unconditional write (needs init) ===== *)

let () =
  let tn_src = make_tn ~id:18 ~label:"src_ifg" in
  let tn_out = make_tn ~id:19 ~label:"out_ifg" in
  let id : LL.scope_id = { tn = tn_src; scope_id = 80 } in
  let body =
    LL.Seq (B.if_ (LL.Get_local id) LL.Noop, LL.Set_local (id, B.get tn_src [| Idx.Fixed_idx 0 |]))
  in
  let local_scope = B.scope_of id body in
  let llc = B.set ~debug:"if-guard-read-then-write" tn_out [| Idx.Fixed_idx 0 |] local_scope in
  Stdio.printf "=== Local_scope read in If guard then write (needs init): ===\n";
  pp llc;
  Stdio.printf "\n%!"
