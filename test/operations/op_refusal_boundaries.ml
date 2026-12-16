(* Control for TNS-14: a construction refused at each cut point of [Tensor.op] (operand ordering,
   value-node creation / [op_asn] / shape registration, and backprop assembly) leaves the session
   with the exact mutations that precede that refusal and none that follow it. *)

open Base
open Ocannl.Nn_blocks.DSL_modules
open Verdict.Claims
module Row = Ocannl.Row
module Tn = Ir.Tnode

let has_substrings ~substrings msg =
  (not (List.is_empty substrings))
  && List.for_all substrings ~f:(fun substring -> String.is_substring msg ~substring)

let refused_session_error f ~substrings =
  match f () with
  | (_ : 'a) -> false
  | exception Tensor.Session_error (msg, _) ->
      Stdio.eprintf "(not part of the golden) refused (Session_error): %s\n%!" msg;
      has_substrings ~substrings msg
  | exception exn ->
      Stdio.eprintf "(not part of the golden) unexpected exception (expected Session_error): %s\n%!"
        (Exn.to_string exn);
      false

let refused_shape_error f ~substrings =
  match f () with
  | (_ : 'a) -> false
  | exception Row.Shape_error (msg, _) ->
      Stdio.eprintf "(not part of the golden) refused (Shape_error): %s\n%!" msg;
      has_substrings ~substrings msg
  | exception exn ->
      Stdio.eprintf "(not part of the golden) unexpected exception (expected Shape_error): %s\n%!"
        (Exn.to_string exn);
      false

type seen = {
  rows : string;
  prec : Tn.delayed_prec;
  intent : (Tn.memory_mode * Tn.provenance) option;
  roots : bool * bool;
}

let see (t : Tensor.t) =
  let sh = t.shape in
  {
    rows =
      String.concat ~sep:" | "
        (List.map [ sh.batch; sh.input; sh.output ] ~f:(fun r -> Sexp.to_string (Row.sexp_of_t r)));
    prec = Tn.Prec_cell.get t.value.delayed_prec_unsafe;
    intent = t.value.memory_mode_intent;
    roots = (Tensor.is_fwd_root t, Tensor.is_bprop_root t);
  }

let same_seen a b =
  String.equal a.rows b.rows && phys_equal a.prec b.prec && phys_equal a.intent b.intent
  && Poly.equal a.roots b.roots

let leaf ?(grad_spec = Tensor.Require_grad) name n =
  Tensor.term_init
    (Array.init n ~f:(fun i -> Float.of_int (i + 1)))
    ~label:[ name ] ~grad_spec ~output_dims:[ n ] ()

(* Cut 1: [order_operands] forward-fragment dependency cycle raises before any session mutation. *)
let cut1_order_operands_cycle () =
  Tensor.unsafe_reinitialize ();
  let b1 = leaf ~grad_spec:Tensor.Prohibit_grad "c1_b1" 2 in
  let b2 = leaf ~grad_spec:Tensor.Prohibit_grad "c1_b2" 2 in
  let a2, bb2 =
    let open NTDSL.O in
    let l = b1 *. b1 in
    let p_node = relu b2 in
    let a1 = l *. l in
    let bb1 = relu p_node in
    (a1 *. p_node, bb1 *. l)
  in
  let operands = [ a2; bb2 ] in
  let before = List.map operands ~f:see in
  let next_before = Tensor.get_next_id () in
  let ck = Tensor.checkpoint ~label:"cut1" () in
  p "cut1: forward-fragment dependency cycle raises Session_error"
    (refused_session_error
       (fun () -> NTDSL.O.(a2 + bb2))
       ~substrings:[ "forward-code fragments"; "dependency cycle" ]);
  p "cut1: no node id was minted before the refusal" (Tensor.get_next_id () = next_before);
  p "cut1: session is not tainted" (Option.is_none (Shape.taint_provenance ()));
  p_empty "cut1: checkpoint observes no session or node differences"
    ~over:Tensor.For_testing.restore_categories
    (Tensor.For_testing.checkpoint_differences ck);
  p_all "cut1: operands keep their rows, precisions and roots"
    (List.zip_exn before (List.map operands ~f:see))
    ~f:(fun (a, b) -> same_seen a b)

(* Cut 2a: refusal inside [op_asn] right after [create_value_tensor] leaves only the fresh node in
   [open_nodes] -- no taint, hidden forward roots restored, no precision links on operands. *)
let cut2a_op_asn_refusal () =
  Tensor.unsafe_reinitialize ();
  let x = leaf "c2a_x" 2 in
  let w = TDSL.param ~values:[| 1.; 2. |] "c2a_w" ~output_dims:[ 2 ] () in
  let operands = [ x; w ] in
  let before = List.map operands ~f:see in
  let next_before = Tensor.get_next_id () in
  let ck = Tensor.checkpoint ~label:"cut2a" () in
  let forcing_op_asn ~t:_ ~t1:_ ~t2:_ ~projections =
    ignore (Lazy.force projections.Tensor.projections : Ir.Indexing.projections);
    Ir.Assignments.empty_comp
  in
  let no_grad ~t:_ ~g:_ ~t1:_ ~t2:_ ~projections:_ = Ir.Assignments.empty_comp in
  p "cut2a: early projection force in [op_asn] raises Session_error"
    (refused_session_error
       (fun () ->
         Tensor.binop ~op_label:"c2a_probe" ~compose_op:Shape.Pointwise_bin ~op_asn:forcing_op_asn
           ~grad_asn:no_grad x w ())
       ~substrings:[ "forced from within [op_asn]" ]);
  p "cut2a: exactly the value node id was minted" (Tensor.get_next_id () = next_before + 1);
  p "cut2a: session is not tainted" (Option.is_none (Shape.taint_provenance ()));
  (* [op_asn]'s scoped hide removes and re-inserts [forward_roots], yielding a fresh (equal,
     non-phys_equal) map; no shape step, constraint, backprop root or precision cell changed. *)
  let diffs = Tensor.For_testing.checkpoint_differences ck in
  Stdio.eprintf "(not part of the golden) cut2a diffs: %s\n%!" (String.concat ~sep:", " diffs);
  p "cut2a: checkpoint differs only in Tensor.forward_roots (re-inserted map) and Tensor.open_nodes"
    (List.equal String.equal diffs [ "Tensor.forward_roots"; "Tensor.open_nodes" ]);
  p_all "cut2a: operands keep their rows, precisions and restored roots"
    (List.zip_exn before (List.map operands ~f:see))
    ~f:(fun (a, b) -> same_seen a b);
  Tensor.rewind ck;
  p_empty "cut2a: rewind clears open_nodes" ~over:Tensor.For_testing.restore_categories
    (Tensor.For_testing.checkpoint_differences ck);
  p_all "cut2a: operands match pre-checkpoint state"
    (List.zip_exn before (List.map operands ~f:see))
    ~f:(fun (a, b) -> same_seen a b)

(* Cut 2b: refusal at [register_update_step] (shape mismatch) taints the session, but leaves
   operands' forward/backprop roots and top-down precision cells untouched. *)
let cut2b_shape_registration_refusal () =
  Tensor.unsafe_reinitialize ();
  let x = leaf "c2b_x" 3 in
  let w = TDSL.param ~values:[| 1.; 2. |] "c2b_w" ~output_dims:[ 2 ] () in
  let operands = [ x; w ] in
  let before = List.map operands ~f:see in
  let ck = Tensor.checkpoint ~label:"cut2b" () in
  p "cut2b: incompatible pointwise shapes raise Shape_error"
    (refused_shape_error
       (fun () -> TDSL.O.( + ) x w)
       ~substrings:[ "solved dimensions for axis: mismatch" ]);
  p "cut2b: session is tainted" (Option.is_some (Shape.taint_provenance ()));
  p "cut2b: leaf operand remains a forward and backprop root"
    (Tensor.is_fwd_root x && Tensor.is_bprop_root x);
  p "cut2b: parameter operand remains a backprop root"
    ((not (Tensor.is_fwd_root w)) && Tensor.is_bprop_root w);
  p "cut2b: top-down parameter precision cell received no link"
    (phys_equal (Tn.Prec_cell.get w.value.delayed_prec_unsafe) (List.nth_exn before 1).prec);
  Tensor.rewind ck;
  p "cut2b: rewind clears taint" (Option.is_none (Shape.taint_provenance ()));
  p_empty "cut2b: rewind restores checkpoint cleanly" ~over:Tensor.For_testing.restore_categories
    (Tensor.For_testing.checkpoint_differences ck);
  p_all "cut2b: operands match pre-checkpoint state"
    (List.zip_exn before (List.map operands ~f:see))
    ~f:(fun (a, b) -> same_seen a b)

(* Cut 3a: [assemble_backprop] backprop-fragment dependency cycle occurs after forward registration
   (operands lost their forward roots and session is tainted), but before any backprop root is
   removed. *)
let cut3a_backprop_cycle () =
  Tensor.unsafe_reinitialize ();
  let b1 = leaf "c3a_b1" 2 in
  let b2 = leaf "c3a_b2" 2 in
  let l = TDSL.O.( *. ) b1 b1 in
  let p_node = TDSL.O.relu b2 in
  (* Consume [l] and [p_node]'s forward roots with non-differentiable ops so forward fragments have
     no cross-dependency, leaving only their backprop roots to form the cycle. *)
  ignore (NTDSL.O.( *. ) l l : Tensor.t);
  ignore (NTDSL.O.( *. ) p_node p_node : Tensor.t);
  let a1 = TDSL.O.( *. ) l l in
  let bb1 = TDSL.O.relu p_node in
  let a2 = TDSL.O.( *. ) a1 p_node in
  let bb2 = TDSL.O.( *. ) bb1 l in
  let operands = [ a2; bb2 ] in
  let before = List.map operands ~f:see in
  let ck = Tensor.checkpoint ~label:"cut3a" () in
  p "cut3a: backprop-fragment dependency cycle raises Session_error"
    (refused_session_error
       (fun () -> TDSL.O.( + ) a2 bb2)
       ~substrings:[ "backprop-code fragments"; "dependency cycle" ]);
  p "cut3a: session is tainted" (Option.is_some (Shape.taint_provenance ()));
  p_all "cut3a: operands lost their forward roots during forward registration" operands ~f:(fun t ->
      not (Tensor.is_fwd_root t));
  p_all "cut3a: operands remain backprop roots when backprop assembly fails" operands
    ~f:Tensor.is_bprop_root;
  Tensor.rewind ck;
  p "cut3a: rewind clears taint" (Option.is_none (Shape.taint_provenance ()));
  p_empty "cut3a: rewind restores checkpoint cleanly" ~over:Tensor.For_testing.restore_categories
    (Tensor.For_testing.checkpoint_differences ck);
  p_all "cut3a: operands match pre-checkpoint state"
    (List.zip_exn before (List.map operands ~f:see))
    ~f:(fun (a, b) -> same_seen a b)

(* Cut 3b: refusal inside [grad_asn] leaves the same boundary as Cut 3a -- forward roots consumed,
   backprop roots still intact, rewind restores cleanly. *)
let cut3b_grad_asn_refusal () =
  Tensor.unsafe_reinitialize ();
  let x = leaf "c3b_x" 2 in
  let y = TDSL.O.relu x in
  let before = see y in
  let ck = Tensor.checkpoint ~label:"cut3b" () in
  let%cd op_asn ~t ~t1 ~projections = v =: relu v1 in
  let failing_grad_asn ~t:_ ~g:_ ~t1:_ ~projections:_ =
    raise (Tensor.Session_error ("synthetic grad_asn refusal", None))
  in
  p "cut3b: refusal in [grad_asn] raises Session_error"
    (refused_session_error
       (fun () ->
         Tensor.unop ~op_label:"c3b_probe" ~op_asn ~grad_asn:failing_grad_asn
           ~grad_spec:Tensor.Require_grad y ())
       ~substrings:[ "synthetic grad_asn refusal" ]);
  p "cut3b: session is tainted" (Option.is_some (Shape.taint_provenance ()));
  p "cut3b: operand lost its forward root" (not (Tensor.is_fwd_root y));
  p "cut3b: operand remains a backprop root" (Tensor.is_bprop_root y);
  Tensor.rewind ck;
  p "cut3b: rewind clears taint" (Option.is_none (Shape.taint_provenance ()));
  p_empty "cut3b: rewind restores checkpoint cleanly" ~over:Tensor.For_testing.restore_categories
    (Tensor.For_testing.checkpoint_differences ck);
  p "cut3b: operand matches pre-checkpoint state" (same_seen before (see y))

let () =
  cut1_order_operands_cycle ();
  cut2a_op_asn_refusal ();
  cut2b_shape_registration_refusal ();
  cut3a_backprop_cycle ();
  cut3b_grad_asn_refusal ()
