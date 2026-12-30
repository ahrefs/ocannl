(* gh-ocannl-1301: a construction that fails after mutating the inference session taints it, and
   [Tensor.rewind_to_last_closure] discards everything opened since the last successful closure,
   keeping closed and compiled work.

   One process runs REPL-style sequences without [unsafe_reinitialize]: fail, use (refused, naming
   the original failure), rewind, use the discarded handles (refused, naming the rewind), and build
   on the closed model again -- compiled, run, and compared against the same valid construction run
   in a FRESH process (this executable re-run with [fresh]). All data are dyadic constants, so the
   values do not depend on node ids, and the comparison is exact. *)

open Base
open Ocannl.Nn_blocks.DSL_modules
open Verdict.Claims
module Train = Ocannl.Train
module Row = Ocannl.Row

let outcome f =
  match f () with
  | (_ : 'a) -> Ok ()
  | exception Row.Shape_error (msg, _) -> Error msg
  | exception Tensor.Session_error (msg, _) -> Error msg
  | exception Utils.User_error msg -> Error msg
  | exception Failure msg -> Error msg
  | exception exn -> Error (Exn.to_string exn)

let refused_with f ~substrings =
  match outcome f with
  | Ok () -> false
  | Error msg ->
      Stdio.eprintf "(not part of the golden) refused: %s\n%!" msg;
      (* Every refusal names something: an empty list would pass any refusal. *)
      (not (List.is_empty substrings))
      && List.for_all substrings ~f:(fun substring -> String.is_substring msg ~substring)

let tainted = "the session is inconsistent after an earlier shape error at"
let discarded = "discarded by the rewind after"

let leaf ?(grad_spec = Tensor.Prohibit_grad) name values =
  Tensor.term_init values ~label:[ name ] ~grad_spec ~output_dims:[ Array.length values ] ()

(* Model A: y = w *. x, w differentiable. *)
let model_a () =
  let x = leaf "rw_x" [| 1.; 2.; 3. |] in
  let w = leaf ~grad_spec:Tensor.Require_grad "rw_w" [| 0.5; -1.; 2. |] in
  let%op y = w *. x in
  (w, y)

(* Construction C over model A: loss = sum (y - t)^2, forward and backprop. With y = [0.5; -2; 6]
   and t = 1: loss = 34.25, dloss/dw = 2 (y - t) x = [-1; -12; 30]. *)
let construction_c ctx (w, y) =
  let t = leaf "rw_t" [| 1.; 1.; 1. |] in
  let%op d = y - t in
  let%op loss = (d *. d) ++ "i => 0" in
  let grad = (Option.value_exn ~here:[%here] w.Tensor.diff).grad in
  let ctx = Train.update_once ~requests:[ (grad, Materialize); (grad, Observe) ] ctx loss in
  (Context.get_values ctx loss.Tensor.value, Context.get_values ctx grad)

let hex xs = String.concat ~sep:" " (Array.to_list (Array.map xs ~f:(Printf.sprintf "%h")))

let fresh_leg () =
  let ctx = Context.auto () in
  let loss, grad = construction_c ctx (model_a ()) in
  Stdio.printf "RESULT loss %s\nRESULT grad %s\n" (hex loss) (hex grad)

let parse_fresh stdout =
  let field key =
    List.find_map (String.split_lines stdout) ~f:(fun line ->
        String.chop_prefix line ~prefix:("RESULT " ^ key ^ " "))
    |> Option.value_map ~default:[||] ~f:(fun s ->
        Array.of_list_map (String.split s ~on:' ') ~f:Float.of_string)
  in
  (field "loss", field "grad")

let scenario () =
  let ctx = Context.auto () in
  (* 1. A failure before the first closure: the checkpoint is the empty session. *)
  let t0 = leaf "rw_t0" [| 1.; 2. |] in
  let t3 = leaf "rw_t3" [| 1.; 2.; 3. |] in
  let first_failure = outcome (fun () -> TDSL.O.( + ) t0 t3) in
  let first_msg = match first_failure with Error msg -> msg | Ok () -> "" in
  p "before any closure: a pointwise op over incompatible dims fails"
    (Result.is_error first_failure);
  p "the failure taints the session: the next construction is refused, naming it"
    (refused_with (fun () -> NTDSL.O.relu t0) ~substrings:[ tainted; first_msg ]);
  Tensor.rewind_to_last_closure ();
  p "after the rewind, an operand from the failed span is refused, naming the rewind"
    (refused_with (fun () -> NTDSL.O.relu t0) ~substrings:[ discarded; first_msg ]);
  p "a stale-handle refusal fails before mutating anything: the session stays usable"
    (Result.is_ok (outcome (fun () -> NTDSL.O.relu (leaf "rw_ok" [| 1. |]))));
  (* 2. Model B, compiled: closed and consumed. *)
  let b = leaf "rw_b" [| 1.; 2.; 3. |] in
  let%op bz = b *. 2. in
  let ctx = Train.forward_once ctx bz in
  let bz_values = Context.get_values ctx bz.Tensor.value in
  p_all2 "model B computes 2b" bz_values [| 2.; 4.; 6. |] ~f:Float.equal;
  (* 3. Model A, closed without compiling: [y] stays a forward and a backprop root. *)
  let ((w, y) as model) = model_a () in
  ignore (Lazy.force y.Tensor.value.Ir.Tnode.dims);
  p "model A is closed" y.Tensor.shape.Shape.closed;
  p "model A's result is a forward and a backprop root"
    (Tensor.is_fwd_root y && Tensor.is_bprop_root y);
  (* 4. Open work over the closed models: a [%cd] embedding of [y] (handout marker [Taken]), a
     consumer [h] of [y] (drops its backprop root), a second consumer of [bz]; then a failure. *)
  let acc = leaf "rw_acc" [| 0.; 0.; 0. |] in
  let acc_code = [%cd acc =+ y] in
  (* A program that only WRITES a discarded node (reads the live, compiled [bz]). *)
  let out = leaf "rw_out" [| 0.; 0.; 0. |] in
  let out_code = [%cd out =: bz] in
  let%op h = y *. 3. in
  let%op bh = bz + 1. in
  let big =
    TDSL.ndarray (Array.init 20 ~f:Float.of_int) ~label:[ "rw_big" ] ~output_dims:[ 20 ] ()
  in
  p "the open work consumed model A's roots"
    ((not (Tensor.is_fwd_root y)) && not (Tensor.is_bprop_root y));
  let bad = leaf "rw_bad" [| 1.; 2. |] in
  let failure = outcome (fun () -> TDSL.O.( + ) h bad) in
  let msg = match failure with Error msg -> msg | Ok () -> "" in
  p "a pointwise op over incompatible dims fails" (Result.is_error failure);
  (* 5. While tainted: constructions, finalization, code handout and compilation are refused. *)
  p "tainted: a construction over the closed model is refused, naming the first failure"
    (refused_with (fun () -> NTDSL.O.relu y) ~substrings:[ tainted; msg ]);
  p "tainted: finalizing inference (an open tensor's dims) is refused"
    (refused_with (fun () -> Shape.to_dims h.Tensor.shape) ~substrings:[ tainted ]);
  p "tainted: a closed tensor's committed dims stay readable"
    (Result.is_ok (outcome (fun () -> Shape.to_dims y.Tensor.shape)));
  p "tainted: Train.forward_once is refused"
    (refused_with (fun () -> Train.forward_once ctx y) ~substrings:[ tainted ]);
  p "tainted: compiling a program handed out earlier is refused"
    (refused_with
       (fun () -> Context.compile ctx bz.Tensor.forward Ir.Indexing.Empty)
       ~substrings:[ tainted ]);
  (* 6. The rewind. *)
  let next_before = Tensor.get_next_id () in
  Tensor.rewind_to_last_closure ();
  p "after the rewind, model A's result is a forward and a backprop root again"
    (Tensor.is_fwd_root y && Tensor.is_bprop_root y);
  p "model B stays consumed" (not (Tensor.is_fwd_root bz));
  p "ids are never reused" (Tensor.get_next_id () >= next_before);
  List.iter
    [ ("h", h); ("bh", bh); ("acc", acc); ("big", big) ]
    ~f:(fun (name, t) ->
      pf "discarded %s: used as an operand, refused naming the rewind and the failure" name
        (refused_with (fun () -> NTDSL.O.relu t) ~substrings:[ discarded; msg ]);
      pf "discarded %s: compiled, refused" name
        (refused_with (fun () -> Train.forward_once ctx t) ~substrings:[ discarded ]);
      pf "discarded %s: read through the context, refused" name
        (refused_with (fun () -> Context.get_values ctx t.value) ~substrings:[ discarded ]);
      pf "discarded %s: printed, refused" name
        (refused_with
           (fun () -> Tensor.print ~with_code:false ~with_grad:false `Inline t)
           ~substrings:[ discarded ]));
  p "a program that only writes a discarded node: compiled, refused"
    (refused_with
       (fun () -> Context.compile ctx out_code Ir.Indexing.Empty)
       ~substrings:[ discarded ]);
  let module Asgns = Ir.Assignments in
  let live = bz.Tensor.forward in
  let refused_comp comp =
    refused_with
      (fun () -> Context.compile ctx comp Ir.Indexing.Empty)
      ~substrings:[ discarded; msg ]
  in
  p "a discarded node only in persists is refused, naming the rewind and the failure"
    (refused_comp (Asgns.persisting [ out.value ] live));
  p "a discarded accumulation_runs key alone is refused, naming the rewind and the failure"
    (refused_comp { live with accumulation_runs = Map.singleton (module Ir.Tnode) out.value 2 });
  p "a discarded write is still reported before an older persists-only node"
    (refused_with
       (fun () -> Context.compile ctx (Asgns.persisting [ acc.value ] out_code) Ir.Indexing.Empty)
       ~substrings:[ discarded; msg; "rw_out" ]);
  p "a [%cd] assignment into a discarded tensor is refused at construction"
    (refused_with (fun () -> [%cd out =: bz]) ~substrings:[ discarded; "%cd assignment" ]);
  p "discarded [%cd] program: compiled, refused"
    (refused_with
       (fun () -> Context.compile ctx acc_code Ir.Indexing.Empty)
       ~substrings:[ discarded ]);
  p "model B's context values survive the rewind"
    (Array.equal Float.equal (Context.get_values ctx bz.Tensor.value) bz_values);
  let%op bz1 = bz + 1. in
  let ctx = Train.forward_once ctx bz1 in
  p_all2 "a new consumer of the compiled model B runs"
    (Context.get_values ctx bz1.Tensor.value)
    [| 3.; 5.; 7. |] ~f:Float.equal;
  (* 7. Construction C over the closed, uncompiled model A, against the fresh process. *)
  let loss, grad = construction_c ctx model in
  let child = Fresh_process.run [ "fresh" ] in
  let status, child_out, _ = child in
  p "the fresh-process reference ran" (match status with Unix.WEXITED 0 -> true | _ -> false);
  if not (match status with Unix.WEXITED 0 -> true | _ -> false) then
    Fresh_process.report ~label:"fresh leg" child;
  let fresh_loss, fresh_grad = parse_fresh child_out in
  p_all2 "construction C after the rewind: the loss equals the fresh process's" loss fresh_loss
    ~f:Float.equal;
  p_all2 "construction C after the rewind: w's gradient equals the fresh process's" grad fresh_grad
    ~f:Float.equal;
  p_all2 "and the fresh process computed the closed form" fresh_grad [| -1.; -12.; 30. |]
    ~f:Float.equal;
  ignore (w : Tensor.t)

(* Mutation timing and repeated recovery. *)
let timing () =
  let fail_after_inner ~t:_ ~t1 ~projections:_ =
    (* An inner construction registers its step, then the outer [op_asn] fails. *)
    ignore (NTDSL.O.relu t1 : Tensor.t);
    failwith "rw: op_asn failure after an inner construction"
  in
  let fail_before ~t:_ ~t1:_ ~projections:_ = failwith "rw: op_asn failure before any mutation" in
  let%cd copy_asn ~t ~t1 ~projections = v =: v1 in
  let fail_grad ~t:_ ~g:_ ~t1:_ ~projections:_ = failwith "rw: grad_asn failure" in
  let no_grad ~t:_ ~g:_ ~t1:_ ~projections:_ = Ir.Assignments.empty_comp in
  let unop ~op_asn ~grad_asn ?(grad_spec = Tensor.Prohibit_grad) t1 =
    Tensor.unop ~op_label:"rw_probe" ~op_asn ~grad_asn ~grad_spec t1 ()
  in
  let closed = leaf ~grad_spec:Tensor.Require_grad "rw_closed" [| 1.; 2. |] in
  ignore (Lazy.force closed.Tensor.value.Ir.Tnode.dims);
  let case name ~expect_taint build =
    let failure = outcome build in
    pf "%s: fails" name (Result.is_error failure);
    let next = outcome (fun () -> NTDSL.O.relu closed) in
    if expect_taint then
      pf "%s: taints the session (the next construction is refused)" name
        (match next with Error msg -> String.is_substring msg ~substring:tainted | Ok () -> false)
    else
      pf "%s: does not taint the session (the next construction succeeds)" name (Result.is_ok next);
    Tensor.rewind_to_last_closure ();
    pf "%s: after the rewind, the closed tensor is usable" name
      (Result.is_ok (outcome (fun () -> NTDSL.O.relu closed)))
  in
  case "op_asn failing after an inner construction" ~expect_taint:true (fun () ->
      unop ~op_asn:fail_after_inner ~grad_asn:no_grad closed);
  case "op_asn failing before any mutation" ~expect_taint:false (fun () ->
      unop ~op_asn:fail_before ~grad_asn:no_grad closed);
  case "grad_asn failing after registration" ~expect_taint:true (fun () ->
      unop ~op_asn:copy_asn ~grad_asn:fail_grad ~grad_spec:Tensor.Require_grad closed);
  (* An [op_asn] that embeds a closed root through [%cd] ([embed_forward_code]: a root-map change
     only, no solver write) and then fails before registering: the session is tainted, and the
     rewind gives the root back. *)
  let root = leaf "rw_root" [| 1.; 2. |] in
  ignore (Lazy.force root.Tensor.value.Ir.Tnode.dims);
  let embed_then_fail ~t:_ ~t1:_ ~projections:_ =
    (* What [%cd] generates for a tensor filler that is a forward root. *)
    if Tensor.is_fwd_root root then ignore (Tensor.embed_forward_code root : Ir.Assignments.comp);
    failwith "rw: op_asn failure after a %cd embedding"
  in
  p "a closed root is a forward root" (Tensor.is_fwd_root root);
  case "op_asn failing after a %cd embedding" ~expect_taint:true (fun () ->
      unop ~op_asn:embed_then_fail ~grad_asn:no_grad closed);
  p "after the rewind, the root the failed op_asn embedded is a forward root again"
    (Tensor.is_fwd_root root);
  (* Repeated recovery: an empty rewind, and the random-seed cache. *)
  let next = Tensor.get_next_id () in
  Tensor.rewind_to_last_closure ();
  p "an empty rewind allocates nothing and leaves closed work usable"
    (Tensor.get_next_id () = next && Result.is_ok (outcome (fun () -> NTDSL.O.relu closed)));
  Tensor.rewind_to_last_closure ();
  let _draw = TDSL.uniform () ~output_dims:[ 2 ] () in
  let seed = Tensor.get_random_seed () in
  Tensor.rewind_to_last_closure ~reason:"rw: discarding a draw" ();
  p "a seed created in the discarded span is dropped from the cache"
    (refused_with (fun () -> NTDSL.O.relu seed) ~substrings:[ discarded; "rw: discarding a draw" ]
    && Result.is_ok
         (outcome (fun () -> Tensor.check_not_discarded ~what:"rw" (Tensor.get_random_seed ()))))

(* Static-symbol roles are claimed by open work and committed by a closure: a discarded slice use
   leaves the symbol free for an extent use, a committed one does not. *)
let symbol_roles () =
  let extent_use sym =
    (* A parameter with an inferred shape: the captured axis is still open. *)
    let%op wa = { wa = 0.5 } in
    let%op _wa2 = wa ++ "u=>u" [ "u" ] in
    Shape.set_sym_dim u sym
  in
  let slice_use sym =
    let mb = TDSL.range_of_shape ~batch_dims:[ 2 ] ~output_dims:[ 3 ] () in
    let%op sl = mb @| sym in
    sl
  in
  Tensor.rewind_to_last_closure ();
  let discarded_sym, _ = Ir.Indexing.get_static_symbol ~static_range:2 Ir.Indexing.Empty in
  ignore (slice_use discarded_sym : Tensor.t);
  Tensor.rewind_to_last_closure ~reason:"rw: discarding a slice use" ();
  p "a slice role claimed by discarded work does not stick: the symbol can be an extent"
    (Result.is_ok (outcome (fun () -> extent_use discarded_sym)));
  Tensor.rewind_to_last_closure ();
  let committed_sym, _ = Ir.Indexing.get_static_symbol ~static_range:2 Ir.Indexing.Empty in
  let sl = slice_use committed_sym in
  ignore (Shape.to_dims sl.Tensor.shape : int array);
  p "a slice role committed by a closure sticks"
    (committed_sym.Ir.Indexing.used_as_slice
    && refused_with (fun () -> extent_use committed_sym) ~substrings:[ "already slices" ])

(* Caller-retained handles beyond tensors: a variable reference the discarded work bound (and
   inferred a dimension into), and the random-seed singleton replaced since the closure. *)
let retained_handles () =
  Tensor.rewind_to_last_closure ();
  let x = leaf "rw_cap" [| 1.; 2.; 3. |] in
  let%op _s = x ++ "a=>0" [ "a" ] in
  Tensor.rewind_to_last_closure ~reason:"rw: discarding a capture" ();
  p "a variable reference bound by discarded work is refused, naming the rewind"
    (refused_with
       (fun () -> Shape.set_dim a 3)
       ~substrings:[ "capture it afresh"; "rw: discarding a capture" ]);
  let fresh = leaf "rw_fresh" [| 1.; 2.; 3. |] in
  let fresh_prec = Ir.Tnode.get_specified_prec fresh.Tensor.value in
  p "a two-operand precision setter over a discarded operand is refused before writing the other"
    (refused_with
       (fun () -> Ocannl.Operation.threefry4x32_crypto fresh x ())
       ~substrings:[ discarded ]
    && Option.equal Ir.Ops.equal_prec fresh_prec (Ir.Tnode.get_specified_prec fresh.Tensor.value));
  let init ?label:_ ?node_label:_ ?top_down_prec:_ ?batch_dims:_ ?batch_axes:_ ?input_dims:_
      ?output_dims:_ ?input_axes:_ ?output_axes:_ ?deduced:_ () =
    x
  in
  p "a parameter whose initializer returns a discarded tensor is refused"
    (refused_with (fun () -> Tensor.param ~t:init "rw_p" ()) ~substrings:[ discarded ]);
  (* A low-level node created after the rewind, in the session namespace with an id inside the
     discarded range (arrayjit clients choose their own ids), is not a discarded node. *)
  let low =
    Ir.Tnode.Create.node (Ir.Tnode.Default Ir.Ops.single) ~id:x.Tensor.value.Ir.Tnode.id
      ~label:(Ir.Tnode.Label.of_string "rw_lowlevel")
      ~unpadded_dims:(lazy [| 1 |])
      ~padding:(lazy None)
      ()
  in
  p "a node created after the rewind with a discarded id is not stale"
    (Result.is_ok (outcome (fun () -> Ir.Tnode.check_valid low)));
  let seed = Tensor.get_random_seed () in
  ignore (Shape.to_dims seed.Tensor.shape : int array);
  Tensor.set_random_seed ~seed:5 ();
  Tensor.rewind_to_last_closure ();
  p "a seed replaced since the closure is restored to the closure's"
    (phys_equal seed (Tensor.get_random_seed ()));
  (* A scoped seed installed by [with_saved_random_seed] around a closure is not the closed state's
     seed. *)
  Tensor.with_saved_random_seed (fun () ->
      Tensor.set_random_seed ~seed:9 ();
      let scoped = Tensor.get_random_seed () in
      ignore (Shape.to_dims scoped.Tensor.shape : int array));
  Tensor.rewind_to_last_closure ();
  p "a scoped seed closed inside with_saved_random_seed does not come back on a rewind"
    (phys_equal seed (Tensor.get_random_seed ()));
  (* A closed root embedded by [%cd] (handout marker [Taken]) and then handed out with
     [consume_forward_code]: the caller holds its code, so a rewind does not make it a root
     again. *)
  let y2 = leaf "rw_y2" [| 1.; 2. |] in
  ignore (Lazy.force y2.Tensor.value.Ir.Tnode.dims);
  let acc2 = leaf "rw_acc2" [| 0.; 0. |] in
  let _embedding = [%cd acc2 =+ y2] in
  ignore (Tensor.consume_forward_code y2 : Ir.Assignments.comp);
  Tensor.rewind_to_last_closure ();
  p "a root handed out after a %cd embedding stays handed out across a rewind"
    (not (Tensor.is_fwd_root y2));
  (* A spec-only name clash is refused before inference-set writes (gh-ocannl-2162), so the
     unrelated construction below needs no rewind. *)
  let%op xo = { xo = 0.5 } in
  let failure = outcome (fun () -> TDSL.einsum1 "..a.. a => a" xo ()) in
  pf "a spec-only name clash (%s) leaves the session usable"
    (match failure with Error _ -> "it fails" | Ok () -> "it did not fail")
    (Result.is_error failure
    &&
    match outcome (fun () -> NTDSL.O.relu (leaf "rw_after" [| 1. |])) with
    | Error _ -> false
    | Ok () -> true);
  Tensor.rewind_to_last_closure ();
  (* A [%cd] assignment to the gradient of a tensor that has none is refused BEFORE its step is
     registered: no phantom step constrains the open target afterwards. *)
  let b2 = leaf "rw_b2" [| 1.; 2. |] in
  ignore (Lazy.force b2.Tensor.value.Ir.Tnode.dims);
  let ng =
    Tensor.term_init [| 1.; 2.; 3. |] ~label:[ "rw_ng" ] ~grad_spec:Tensor.Prohibit_grad ()
  in
  p "a %cd assignment to a missing gradient is refused"
    (Result.is_error (outcome (fun () -> [%cd ng.grad =: b2])));
  p "and leaves no step behind: the target's own shape still closes as its data says"
    (match outcome (fun () -> Shape.to_dims ng.Tensor.shape) with
    | Ok () -> Array.equal Int.equal (Shape.to_dims ng.Tensor.shape) [| 3 |]
    | Error _ -> false);
  (* A [%cd] assignment reading a discarded tensor into a live one is refused before registering,
     and taints nothing. *)
  let stale = leaf "rw_stale_src" [| 1.; 2. |] in
  Tensor.rewind_to_last_closure ~reason:"rw: discarding a source" ();
  p "a %cd assignment reading a discarded tensor is refused, naming the rewind"
    (refused_with
       (fun () -> [%cd b2 =: stale])
       ~substrings:[ discarded; "rw: discarding a source" ]);
  p "and the refusal taints nothing" (Result.is_ok (outcome (fun () -> NTDSL.O.relu b2)));
  (* Parameterization is a taint boundary: a failing post-processing hook taints. *)
  Tensor.rewind_to_last_closure ();
  let saved_hook = !Tensor.param_postprocess in
  (Tensor.param_postprocess := fun _ -> failwith "rw: param post-processing failed");
  let init ?label ?node_label ?top_down_prec:_ ?batch_dims:_ ?batch_axes:_ ?input_dims:_
      ?output_dims:_ ?input_axes:_ ?output_axes:_ ?deduced:_ () =
    Tensor.term_init [| 1.; 2. |] ?label ?node_label ~grad_spec:Tensor.Prohibit_grad
      ~output_dims:[ 2 ] ()
  in
  let failed = outcome (fun () -> Tensor.param ~t:init "rw_pp" ()) in
  Tensor.param_postprocess := saved_hook;
  p "a failing parameter post-processing hook taints the session"
    (Result.is_error failed
    &&
    match outcome (fun () -> NTDSL.O.relu b2) with
    | Error msg -> String.is_substring msg ~substring:tainted
    | Ok () -> false);
  Tensor.rewind_to_last_closure ()

(* gh-ocannl-1505: every [Context] entry point that forces a node's dims runs the stale check first.
   The discarded tensor here leaves its dims to the closure (an inferred-shape draw), so forcing
   them after the rewind fails as a shape error that names neither the node nor the rewind. *)
let context_entry_points () =
  Tensor.rewind_to_last_closure ();
  let ctx = Context.auto () in
  let live = leaf "rw_live" [| 1.; 2. |] in
  let ctx = Train.forward_once ctx live in
  let idx, bindings = Ir.Indexing.get_static_symbol ~static_range:2 Ir.Indexing.Empty in
  let batch = TDSL.uniform () ~batch_dims:[ 2 ] ~output_dims:[ 2 ] () in
  let%op discarded_slice = batch @| idx in
  let slice_code = discarded_slice.Tensor.forward in
  let slice = discarded_slice.Tensor.value in
  Tensor.rewind_to_last_closure ~reason:"rw: discarded slice" ();
  let refuses f = refused_with f ~substrings:[ discarded; "rw: discarded slice" ] in
  p "a discarded slice lookup reports the rewind"
    (refuses (fun () -> Context.slice_alias ctx slice));
  p "slice admission reports the rewind before resolving storage"
    (refuses (fun () -> Context.compile ~name:"rw_slice" ctx slice_code bindings));
  p "decision-only slice resolution also gates first"
    (refuses (fun () ->
         Context.lowered_for_decisions ~name:"rw_slice_decisions" ctx slice_code bindings));
  p "neither gate nor lookup forced the discarded slice" (not (Lazy.is_val slice.dims));
  let open_draw = TDSL.uniform () () in
  let%cd open_code = live =: open_draw in
  Tensor.rewind_to_last_closure ~reason:"rw: discarding an open draw" ();
  let tn = open_draw.Tensor.value in
  let stale =
    [
      discarded;
      "rw: discarding an open draw";
      Stdlib.Format.asprintf "%a" Ir.Tnode.Debug_name.pp (Ir.Tnode.debug_name tn);
    ]
  in
  p "the discarded draw's dims were never forced" (not (Lazy.is_val tn.Ir.Tnode.dims));
  p "Context.set_values on a discarded node is refused, naming the rewind"
    (refused_with (fun () -> Context.set_values ctx tn [| 1. |]) ~substrings:stale);
  p "Context.copy of a discarded node is refused, naming the rewind"
    (refused_with (fun () -> Context.copy ~src:ctx ~dst:ctx tn) ~substrings:stale);
  (* Any of the program's discarded nodes may be the one named: the draw embeds its own. *)
  p "Context.decision_surface over a discarded program is refused, naming the rewind"
    (refused_with
       (fun () -> Context.decision_surface ctx open_code Ir.Indexing.Empty)
       ~substrings:[ discarded; "rw: discarding an open draw" ]);
  p "no refusal computed the discarded node's dims" (not (Lazy.is_val tn.dims));
  (* The analyze-only lowering takes the session gate like a compile: a closed program, lowerable
     before the failure, is refused while the session is tainted. *)
  let lower () =
    ignore
      (Context.lowered_for_decisions ~name:"rw_decisions" ctx live.Tensor.forward Ir.Indexing.Empty
        : Ir.Low_level.optimized)
  in
  p "Context.lowered_for_decisions lowers a closed program" (Result.is_ok (outcome lower));
  let bad = outcome (fun () -> TDSL.O.( + ) live (leaf "rw_bad3" [| 1.; 2.; 3. |])) in
  let msg = match bad with Error msg -> msg | Ok () -> "" in
  p "tainted: Context.lowered_for_decisions over the closed program is refused, naming the failure"
    (Result.is_error bad && refused_with lower ~substrings:[ tainted; msg ]);
  Tensor.rewind_to_last_closure ()

(* gh-ocannl-1505: a rewind discards exactly the nodes the frontend allocated since the closure. A
   node created in the open window by anyone else -- here a hand-made one, as an arrayjit client or
   [Persistence.load] makes them -- in the session namespace with an id inside the window's id range
   is not open work: an id/uid-range record of the window refused it. *)
let exact_allocated_nodes () =
  Tensor.rewind_to_last_closure ();
  let ctx = Context.auto () in
  let open_t = leaf "rw_open" [| 1.; 2. |] in
  let%op open_u = open_t *. 2. in
  let hand_made =
    Ir.Tnode.Create.node (Ir.Tnode.Default Ir.Ops.single) ~id:open_t.Tensor.value.Ir.Tnode.id
      ~label:(Ir.Tnode.Label.of_string "rw_hand_made")
      ~unpadded_dims:(lazy [| 2 |])
      ~padding:(lazy None)
      ()
  in
  p "the hand-made node shares an open tensor's id and namespace"
    (hand_made.Ir.Tnode.id = open_t.value.id
    && Test_utils.Node_lookup.in_namespace hand_made (Test_utils.Node_lookup.namespace open_t.value)
    );
  Tensor.rewind_to_last_closure ~reason:"rw: discarding beside a hand-made node" ();
  p "the open tensors' nodes are discarded"
    (refused_with
       (fun () -> Context.get_values ctx open_u.Tensor.value)
       ~substrings:[ discarded; "rw: discarding beside a hand-made node" ]
    && refused_with (fun () -> Context.get_values ctx open_t.Tensor.value) ~substrings:[ discarded ]
    );
  let read_back = ref [||] in
  let written =
    outcome (fun () ->
        let ctx = Context.set_values ctx hand_made [| 0.5; -2. |] in
        read_back := Context.get_values ctx hand_made)
  in
  p "the hand-made node created in the window is not: it is written through the context"
    (match written with
    | Ok () -> true
    | Error msg ->
        Stdio.eprintf "(not part of the golden) hand-made node refused: %s\n%!" msg;
        false);
  p_all2 "and its values read back" !read_back [| 0.5; -2. |] ~f:Float.equal

(* gh-ocannl-2846: the frontend creates every node through one recording constructor, whatever
   initializes it. Each node a rewound window created -- a fetch-defined leaf and an operation's
   result with their gradients, a scalar fill, a reshaped, a kept-shape and a padded host array --
   is refused afterwards, checked node by node (a tensor's own check reads its value first, which
   would hide an unrecorded gradient), while a node created in the same window outside the frontend
   stays valid. *)
let every_creation_path () =
  Tensor.rewind_to_last_closure ();
  let host values =
    Ir.Ndarray.as_array Ir.Ops.Single
      (Bigarray.genarray_of_array1 (Bigarray.Array1.of_array Float32 C_layout values))
  in
  let fetched = leaf ~grad_spec:Require_grad "rw_path_fetched" [| 1.; 2. |] in
  let%op computed = relu fetched in
  let filled =
    Tensor.term ~init_data:(Broadcast 0.5) ~label:[ "rw_path_fill" ] ~output_dims:[ 2 ] ()
  in
  let reshaped =
    Tensor.term
      ~init_data:(Reshape (host [| 1.; 2. |]))
      ~label:[ "rw_path_reshape" ] ~output_dims:[ 2 ] ()
  in
  let kept =
    Tensor.term ~init_data:(Keep_shape_no_padding (host [| 1.; 2. |])) ~label:[ "rw_path_kept" ] ()
  in
  let padded =
    Tensor.term
      ~init_data:
        (Padded
           {
             data = host [| 0.; 1.; 2.; 0. |];
             padding = [| { left = 1; right = 1 } |];
             padded_value = 0.;
           })
      ~label:[ "rw_path_padded" ] ()
  in
  let standalone =
    Ir.Tnode.Create.node (Ir.Tnode.Default Ir.Ops.single) ~id:fetched.Tensor.value.Ir.Tnode.id
      ~label:(Ir.Tnode.Label.of_string "rw_path_standalone")
      ~unpadded_dims:(lazy [| 2 |])
      ~padding:(lazy None)
      ()
  in
  let reason = "rw: discarding every creation path" in
  Tensor.rewind_to_last_closure ~reason ();
  let check tn () = Ir.Tnode.check_valid tn in
  let frontend =
    [
      ("a fetch-defined leaf", fetched.Tensor.value);
      ("the leaf's gradient", (Option.value_exn fetched.Tensor.diff).grad);
      ("a computed result", computed.Tensor.value);
      ("the result's gradient", (Option.value_exn computed.Tensor.diff).grad);
      ("a scalar fill", filled.Tensor.value);
      ("a reshaped host array", reshaped.Tensor.value);
      ("a kept-shape host array", kept.Tensor.value);
      ("a padded host array", padded.Tensor.value);
    ]
  in
  p_all "every node the frontend created in the window is refused, naming the rewind" frontend
    ~f:(fun (what, tn) ->
      let ok = refused_with (check tn) ~substrings:[ discarded; reason ] in
      if not ok then Stdio.eprintf "(not part of the golden) not refused: %s\n%!" what;
      ok);
  p "a node created in the window outside the frontend is not"
    (Result.is_ok (outcome (check standalone)))

(* gh-ocannl-1624: a node's delayed precision is sealed in Tnode, written only by its guarded
   setters, and the frontend counts each write that changes it as a session mutation -- an operation
   result's [Inferred] precision made [Specified], here. Re-setting the held precision is no write,
   and a refused one writes nothing. *)
let precision_writes () =
  Tensor.rewind_to_last_closure ();
  let x = leaf "rw_prec_x" [| 1.; 2. |] in
  let%op u = x *. 2. in
  let before = Ocannl_tensor.Session.serial () in
  Ir.Tnode.update_prec u.Tensor.value Ir.Ops.half;
  let after_write = Ocannl_tensor.Session.serial () in
  Ir.Tnode.update_prec u.Tensor.value Ir.Ops.half;
  let after_noop = Ocannl_tensor.Session.serial () in
  let refused = outcome (fun () -> Ir.Tnode.update_prec u.Tensor.value Ir.Ops.double) in
  p "a write that changes a node's precision counts as a session mutation" (after_write > before);
  p "re-setting the precision the node holds is not counted" (after_noop = after_write);
  p "a conflicting precision is refused, and not counted"
    (Result.is_error refused && Ocannl_tensor.Session.serial () = after_noop)

(* gh-ocannl-2954: a host-backed literal lowers to [Noop] and never triggers a shape read during
   lowering. [Train] compilation entry points ([forward_once], [run_once], [update_once],
   [to_routine]) still close open shapes of the computation they compile -- under
   [limit_constant_fill_size=0] and for [Keep_shape_no_padding], whose [Tnode.dims] does not call
   [Shape.to_dims] -- without over-closing unrelated open work or closing on a refused compile. *)
let noop_forward_closure () =
  let is_noop asgns = Option.is_none (Ir.Assignments.find_map_leaves asgns ~f:Option.some) in
  let host values =
    Ir.Ndarray.as_array Ir.Ops.Single
      (Bigarray.genarray_of_array1 (Bigarray.Array1.of_array Float32 C_layout values))
  in
  let named_noop name =
    { Ir.Assignments.empty_comp with asgns = Ir.Assignments.Block_comment (name, Noop) }
  in
  Utils.with_stated_config
    [ ("limit_constant_fill_size", "0") ]
    (fun () ->
      p "noop_forward_closure runs under limit_constant_fill_size=0"
        (Ir.Assignments.limit_constant_fill_size () = 0);
      Tensor.rewind_to_last_closure ();
      let ctx = Context.auto () in
      (* 1. Train.forward_once on a host-backed Reshape literal (the #2954 reproducer). *)
      let live = leaf "rw_noop_fwd" [| 1.; 2. |] in
      p "under limit_constant_fill_size=0, term_init has Noop forward code"
        (is_noop live.Tensor.forward.asgns);
      let ctx = Train.forward_once ctx live in
      p "Train.forward_once closes a Noop host-backed literal" live.Tensor.shape.Shape.closed;
      let open_draw = TDSL.uniform () () in
      Tensor.rewind_to_last_closure ~reason:"rw: noop forward_once" ();
      p "rewind after forward_once of a Noop literal discards later open work"
        (refused_with
           (fun () -> Ir.Tnode.check_valid open_draw.Tensor.value)
           ~substrings:[ discarded; "rw: noop forward_once" ]);
      let lower () =
        ignore
          (Context.lowered_for_decisions ~name:"rw_noop_decisions" ctx live.Tensor.forward
             Ir.Indexing.Empty
            : Ir.Low_level.optimized)
      in
      p "Noop literal closed by forward_once survives rewind and lowers for decisions"
        (Result.is_ok (outcome lower)
        && Array.equal Float.equal (Context.get_values ctx live.Tensor.value) [| 1.; 2. |]);
      let bad = outcome (fun () -> TDSL.O.( + ) live (leaf "rw_noop_bad" [| 1.; 2.; 3. |])) in
      let msg = match bad with Error msg -> msg | Ok () -> "" in
      p "tainted: lowered_for_decisions over the Noop literal is refused, naming the failure"
        (Result.is_error bad && refused_with lower ~substrings:[ tainted; msg ]);
      Tensor.rewind_to_last_closure ();
      (* 2. Train.to_routine on Train.forward of a host-backed literal. *)
      let lit_tr = leaf "rw_noop_tr" [| 3.; 4. |] in
      let ctx, _routine = Train.to_routine ctx Train.IDX.empty (Train.forward lit_tr) in
      p "Train.to_routine closes a Noop host-backed literal" lit_tr.Tensor.shape.Shape.closed;
      Tensor.rewind_to_last_closure ~reason:"rw: noop to_routine" ();
      p "Noop literal closed by to_routine survives rewind"
        (Result.is_ok (outcome (fun () -> Ir.Tnode.check_valid lit_tr.Tensor.value))
        && Array.equal Float.equal (Context.get_values ctx lit_tr.Tensor.value) [| 3.; 4. |]);
      (* 3. Train.run_once with a custom ~f returning a bare named Noop not embedding t.value. *)
      let lit_ro = leaf "rw_noop_ro" [| 5.; 6. |] in
      let ctx = Train.run_once ~f:(fun _ -> named_noop "rw_custom_noop") ctx lit_ro in
      p "Train.run_once closes t even when ~f returns an unrelated Noop comp"
        lit_ro.Tensor.shape.Shape.closed;
      Tensor.rewind_to_last_closure ~reason:"rw: noop run_once" ();
      p "tensor closed by run_once over custom Noop survives rewind"
        (Result.is_ok (outcome (fun () -> Ir.Tnode.check_valid lit_ro.Tensor.value)));
      (* 4. Train.update_once on a Require_grad host-backed literal. *)
      let lit_upd = leaf ~grad_spec:Tensor.Require_grad "rw_noop_upd" [| 7.; 8. |] in
      p "Require_grad term_init under limit_constant_fill_size=0 has Noop forward code"
        (is_noop lit_upd.Tensor.forward.asgns);
      let ctx = Train.update_once ctx lit_upd in
      p "Train.update_once closes a host-backed literal" lit_upd.Tensor.shape.Shape.closed;
      Tensor.rewind_to_last_closure ~reason:"rw: noop update_once" ();
      p "host-backed literal closed by update_once survives rewind"
        (Result.is_ok (outcome (fun () -> Ir.Tnode.check_valid lit_upd.Tensor.value)));
      (* 5. Keep_shape_no_padding: Tnode.dims is already concrete and does not call
         Shape.to_dims. *)
      let kept_fwd =
        Tensor.term
          ~init_data:(Keep_shape_no_padding (host [| 9.; 10. |]))
          ~label:[ "rw_noop_kept_fwd" ] ()
      in
      let ctx = Train.forward_once ctx kept_fwd in
      p "Train.forward_once closes a Keep_shape_no_padding tensor"
        kept_fwd.Tensor.shape.Shape.closed;
      let kept_tr =
        Tensor.term
          ~init_data:(Keep_shape_no_padding (host [| 11.; 12. |]))
          ~label:[ "rw_noop_kept_tr" ] ()
      in
      let ctx, _ = Train.to_routine ctx Train.IDX.empty (Train.forward kept_tr) in
      p "Train.to_routine closes a Keep_shape_no_padding tensor" kept_tr.Tensor.shape.Shape.closed;
      Tensor.rewind_to_last_closure ~reason:"rw: noop kept" ();
      p "Keep_shape_no_padding tensors closed by Train entry points survive rewind"
        (Result.is_ok (outcome (fun () -> Ir.Tnode.check_valid kept_fwd.Tensor.value))
        && Result.is_ok (outcome (fun () -> Ir.Tnode.check_valid kept_tr.Tensor.value)));
      (* 6. Boundary: already-closed Noop literals, pure Noop comps and raw Context.compile do not
         close unrelated open work. *)
      let closed_fwd = leaf "rw_noop_closed_fwd" [| 1.; 2. |] in
      let closed_tr = leaf "rw_noop_closed_tr" [| 1.; 2. |] in
      ignore (Shape.to_dims closed_fwd.Tensor.shape : int array);
      let check_keeps_open what run =
        let unrel = leaf "rw_noop_unrel" [| 1.; 2. |] in
        run ();
        let stayed_open = not unrel.Tensor.shape.Shape.closed in
        Tensor.rewind_to_last_closure ~reason:("rw: " ^ what) ();
        let discarded_after =
          refused_with
            (fun () -> Ir.Tnode.check_valid unrel.Tensor.value)
            ~substrings:[ discarded; "rw: " ^ what ]
        in
        pf "%s does not close unrelated open work" what (stayed_open && discarded_after)
      in
      let ctx_ref = ref ctx in
      check_keeps_open "Train.forward_once on an already-closed Noop literal" (fun () ->
          ctx_ref := Train.forward_once !ctx_ref closed_fwd);
      check_keeps_open "Train.to_routine on an already-closed Noop literal" (fun () ->
          let c, _ = Train.to_routine !ctx_ref Train.IDX.empty (Train.forward closed_tr) in
          ctx_ref := c);
      check_keeps_open "Train.to_routine on a pure Noop comp with no tensor" (fun () ->
          let c, _ = Train.to_routine !ctx_ref Train.IDX.empty (named_noop "rw_pure_noop") in
          ctx_ref := c);
      check_keeps_open "raw Context.compile on a pure Noop comp" (fun () ->
          let c, _ = Context.compile !ctx_ref (named_noop "rw_raw_noop") Ir.Indexing.Empty in
          ctx_ref := c);
      let ctx = !ctx_ref in
      (* 7. Boundary: a refused compile (dead context) does not close the session. *)
      let dead_ctx = Context.auto () in
      Context.release dead_ctx;
      let dead_lit = leaf "rw_noop_dead" [| 1.; 2. |] in
      let dead_res = outcome (fun () -> Train.forward_once dead_ctx dead_lit) in
      p "refused Train.forward_once on a dead context does not close a Noop literal"
        (Result.is_error dead_res && not dead_lit.Tensor.shape.Shape.closed);
      Tensor.rewind_to_last_closure ();
      (* 8. Boundary: failing shape closure during forward_once over a Noop literal taints the
         session without closing the literal, and leaves the caller's context live. *)
      let _unconstrained = TDSL.param "rw_noop_unconstrained" () in
      let fail_lit = leaf "rw_noop_fail" [| 1.; 2. |] in
      let fail_res = outcome (fun () -> Train.forward_once ctx fail_lit) in
      p "failing shape closure on a Noop literal raises, taints, and leaves the literal open"
        (Result.is_error fail_res
        && (not fail_lit.Tensor.shape.Shape.closed)
        && refused_with (fun () -> NTDSL.O.relu live) ~substrings:[ tainted ]);
      Tensor.rewind_to_last_closure ();
      p "the caller's context stays live after a failing Noop shape closure"
        (Array.equal Float.equal (Context.get_values ctx live.Tensor.value) [| 1.; 2. |]);
      (* 9. Boundary: init_params inside run_once does not close the session ahead of the main
         compile, so a wrapped-parameter consumer refused by memory_budget or duplicate fragments
         leaves an earlier checkpoint rewindable. *)
      let ck_budget = Tensor.checkpoint ~label:"before_wrapped_budget_refusal" () in
      let p_budget = TDSL.wrap_param ~l:"rw_wrap_budget" (host [| 1.; 2. |]) () in
      let y_budget = TDSL.O.relu p_budget in
      let budget_res =
        Utils.with_stated_config
          [ ("buffer_aliasing", "false"); ("memory_budget", "minimize") ]
          (fun () -> outcome (fun () -> Train.forward_once ctx y_budget))
      in
      p
        "refused Train.forward_once ~budget over a wrapped parameter leaves earlier checkpoint \
         rewindable"
        (Result.is_error budget_res
        && (not y_budget.Tensor.shape.Shape.closed)
        && (not p_budget.Tensor.shape.Shape.closed)
        && Result.is_ok (outcome (fun () -> Tensor.rewind ck_budget)));
      Tensor.rewind_to_last_closure ();
      let dup_x = leaf "rw_wrap_dup_x" [| 1.; 2. |] in
      let ctx_dup = Train.forward_once ctx dup_x in
      let ck_dup = Tensor.checkpoint ~label:"before_wrapped_dup_refusal" () in
      let p_dup = TDSL.wrap_param ~l:"rw_wrap_dup" (host [| 3.; 4. |]) () in
      let y_dup = TDSL.O.relu p_dup in
      let dup_res =
        outcome (fun () -> Train.run_once ~f:(fun _ -> Train.forward dup_x) ctx_dup y_dup)
      in
      p
        "refused duplicate-fragment Train.run_once over a wrapped parameter leaves earlier \
         checkpoint rewindable"
        (Result.is_error dup_res
        && (not y_dup.Tensor.shape.Shape.closed)
        && (not p_dup.Tensor.shape.Shape.closed)
        && Result.is_ok (outcome (fun () -> Tensor.rewind ck_dup)));
      Tensor.rewind_to_last_closure ();
      (* 10. Boundary: a discarded node appearing ONLY in placement_requests or seed_proposals is
         refused by frontend_gate before dimension access. *)
      let live_ok = leaf "rw_pol_live" [| 1.; 2. |] in
      let ctx_ok = Train.forward_once ctx live_ok in
      let ck_pol = Tensor.checkpoint ~label:"before_policy_discard" () in
      let ghost_req = TDSL.param "rw_ghost_req" () in
      let ghost_seed = TDSL.param "rw_ghost_seed" () in
      Tensor.rewind ck_pol;
      let req_comp =
        Ir.Assignments.with_requests
          [ (ghost_req.Tensor.value, Ir.Tnode.Observe) ]
          (named_noop "rw_pol_req")
      in
      let seed_comp =
        Ir.Assignments.For_tests.with_seed_proposals
          [ (ghost_seed.Tensor.value, `Local, Ir.Tnode.Site "1000:test-spelling") ]
          (named_noop "rw_pol_seed")
      in
      p "discarded node in placement_requests is refused by frontend_gate"
        (refused_with
           (fun () ->
             ignore
               (Context.compile ~name:"rw_pol_req_c" ctx_ok req_comp Ir.Indexing.Empty
                 : Context.t * Context.routine))
           ~substrings:[ discarded ]);
      p "discarded node in seed_proposals is refused by frontend_gate"
        (refused_with
           (fun () ->
             ignore
               (Context.compile ~name:"rw_pol_seed_c" ctx_ok seed_comp Ir.Indexing.Empty
                 : Context.t * Context.routine))
           ~substrings:[ discarded ]);
      Tensor.rewind_to_last_closure ())

let () =
  match Sys.get_argv () with
  | [| _; "fresh" |] -> fresh_leg ()
  | _ ->
      scenario ();
      timing ();
      symbol_roles ();
      retained_handles ();
      context_entry_points ();
      exact_allocated_nodes ();
      every_creation_path ();
      precision_writes ();
      noop_forward_closure ()
