(* gh-ocannl-777: a virtual node is read from a Context by recomputation, and a node that cannot be
   read says why.

   Executed parity: one program, built twice -- once with its intermediates left to the pipeline
   (virtual, read back by [Context.get_values]'s throwaway recompute routine), once with them
   materialized (read back from their buffers). The producers discriminate: [x] holds a distinct
   dyadic value in every cell, and each intermediate depends on its cell's value, so a read of the
   wrong cell, a broadcast, or an unrun copy cannot match. Elementwise arithmetic on these values is
   exact in single precision, so the elementwise claims are bitwise; the reduction gets a two-sided
   tolerance.

   Around it: the parent context is left as it was (no buffer for the node, no ledger growth, still
   usable); a read evaluates the stored computation against the leaves as they are at the read
   (recompute-at-read, gh-617); a failure after the recompute ran propagates and still releases the
   throwaway context's pools; and each refusal names its reason. Runs on the backend [Context.auto]
   picks. *)

(* cc-fp-contract: exact-operands -- inputs are eighths and the elementwise products stay exact in
   f32 *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
module IDX = Train.IDX
module Tn = Ir.Tnode
open Verdict.Claims

let rows = 3
let cols = 4

(* Distinct per cell, dyadic: [x.(i, j) = (8i + j + 1) / 8]. *)
let x_values = Array.init (rows * cols) ~f:(fun n -> Float.of_int (n + 1) /. 8.)
let x_values' = Array.map x_values ~f:(fun v -> v +. 0.5)

let is_mode m ctx (t : Tensor.t) =
  Option.equal Tn.equal_memory_mode
    (Option.map ~f:fst (Tn.Placements.get (Context.placements ctx) t.value))
    (Some m)

let refusal f =
  match f () with (_ : float array) -> None | exception Utils.User_error msg -> Some msg

(* Non-empty by construction: a claim built on it names at least one substring. *)
let says msg substrings =
  (not (List.is_empty substrings))
  && List.for_all substrings ~f:(fun s -> String.is_substring msg ~substring:s)

(* The program; [~materialize] is the one difference between the two arms. *)
let build ~materialize =
  (* Data-backed: the host writes it after the forward is compiled, which a literal this small, a
     fetch, refuses (gh-ocannl-1959). *)
  let x =
    Operation.init ~mutable_:true ~l:"ror_x" ~prec:Ir.Ops.single ~o:[ rows; cols ]
      ~f:(function [| i; j |] -> x_values.((i * cols) + j) | _ -> assert false)
      ~grad_spec:Tensor.Prohibit_grad ()
  in
  let x1 =
    TDSL.ndarray
      (Array.sub x_values ~pos:0 ~len:cols)
      ~label:[ "ror_x1" ] ~output_dims:[ 1; cols ] ()
  in
  let%op v = (x *. 0.5) + x in
  let%op v2 = (v *. v) + 1 in
  let%op r = v2 ++ "ij => j" in
  let%op w = x1 *. 3 in
  let%op out = (r *. 2) + (w ++ "ij => j") in
  let requests =
    List.concat_map [ v; v2; r; w ] ~f:(fun (t : Tensor.t) ->
        if materialize then [ (t.value, Tn.Materialize); (t.value, Observe) ]
        else [ (t.value, Observe) ])
  in
  let ctx = Train.forward_once ~requests (Context.auto ()) out in
  (ctx, x, v, v2, r, w)

let () =
  let ctx, x, v, v2, r, w = build ~materialize:false in
  let mctx, _, mv, mv2, mr, mw = build ~materialize:true in
  p "the pipeline leaves v, v2 and w virtual"
    (is_mode Tn.Virtual ctx v && is_mode Tn.Virtual ctx v2 && is_mode Tn.Virtual ctx w);
  p "the materialized arm stores them"
    (Context.mem mctx mv.value && Context.mem mctx mv2.value && Context.mem mctx mw.value);
  (* A refused read comes back empty, so the claim reading it fails as a claim (an empty population
     fails [p_all2]) rather than ending the run before the later claims. *)
  let get ctx (t : Tensor.t) =
    try Context.get_values ctx t.value
    with Utils.User_error msg ->
      Stdio.eprintf "read of %a refused: %s (not part of the golden)\n%!" Tn.Debug_name.output
        (Tn.debug_name t.value) msg;
      [||]
  in
  p_all2 "v recomputed equals v stored, bitwise" (get ctx v) (get mctx mv) ~f:Float.equal;
  p_all2 "v2 (reading the virtual v) recomputed equals v2 stored, bitwise" (get ctx v2)
    (get mctx mv2) ~f:Float.equal;
  p_all2 "w (with a dimension-1 axis) recomputed equals w stored, bitwise" (get ctx w) (get mctx mw)
    ~f:Float.equal;
  (* [r] reads [v2] whether or not the pipeline keeps [r] itself virtual; either way the read
     matches the materialized arm. *)
  p_close "the reduction r read back matches r stored" (get ctx r) (get mctx mr) ~tol:(fun want ->
      1e-6 *. Float.max 1. (Float.abs want));
  (* The oracle is independent of both arms: the closed form of v. *)
  p_all2 "v holds 1.5 x, cell by cell" (get ctx v)
    (Array.map x_values ~f:(fun a -> 1.5 *. a))
    ~f:Float.equal;
  let nd = Context.to_host ctx v.value in
  p "to_host returns the node's own layout"
    (Array.equal Int.equal (Ir.Ndarray.dims nd) (Tn.dims_array v.value));
  (* --- The parent is left as it was --- *)
  let ledger = Context.ledger_entries ctx in
  let pools = (Ir.Alloc_census.snapshot ()).live_working_pools in
  let again = get ctx v2 in
  p "a repeated read agrees" (Array.equal Float.equal again (get mctx mv2));
  p "a read gives the parent no buffer for the node" (not (Context.mem ctx v2.value));
  p "repeated reads leave the parent's ledger as it was" (Context.ledger_entries ctx = ledger);
  p "and free the throwaway context's pools"
    ((Ir.Alloc_census.snapshot ()).live_working_pools = pools);
  (* --- Recompute-at-read --- a write to the leaf after the routine that deferred [v] is observed
     by the next read, where the materialized reading snapshots it at the routine's run. *)
  let ctx' = Context.set_values ctx x.value x_values' in
  p_all2 "after a write to x, v reads 1.5 x of the new x" (get ctx' v)
    (Array.map x_values' ~f:(fun a -> 1.5 *. a))
    ~f:Float.equal;
  p_all2 "the materialized arm keeps the value its run computed" (get mctx mv)
    (Array.map x_values ~f:(fun a -> 1.5 *. a))
    ~f:Float.equal;
  (* --- A failure after the recompute ran propagates, and the pools are still released --- *)
  let pools = (Ir.Alloc_census.snapshot ()).live_working_pools in
  let injected =
    Ir.Resource_fault_injection.with_callback
      (function Ir.Resource_fault_injection.To_host_before_copy -> failwith "injected" | _ -> ())
      ~f:(fun () ->
        match get ctx' v with _ -> false | exception Failure msg -> String.equal msg "injected")
  in
  p "a transfer failure during the recompute propagates" injected;
  p "the throwaway context's pools are released on that failure too"
    ((Ir.Alloc_census.snapshot ()).live_working_pools = pools);
  p "the parent context still reads afterwards" (Array.length (get ctx' v) = rows * cols);
  (* --- A release of the throwaway context that fails before freeing is retried --- the caller
     never held that context, so the next recompute retries it, and its ledger records are retired
     once it commits. *)
  let pools = (Ir.Alloc_census.snapshot ()).live_working_pools in
  let ledger = Context.ledger_entries ctx' in
  let failed_release =
    Ir.Resource_fault_injection.with_callback
      (function Ir.Resource_fault_injection.Finalize_before_free -> failwith "injected" | _ -> ())
      ~f:(fun () ->
        match get ctx' v with _ -> false | exception Failure msg -> String.equal msg "injected")
  in
  p "a release failing before it frees propagates from the read" failed_release;
  p "the next read succeeds" (Array.length (get ctx' v) = rows * cols);
  p "and its retry frees the pools the failed release kept"
    ((Ir.Alloc_census.snapshot ()).live_working_pools = pools);
  p "and retires the failed read's ledger records" (Context.ledger_entries ctx' = ledger)

(* --- Refusals, each naming its reason --- *)
let () =
  let inner = 32 in
  let x =
    TDSL.ndarray (Array.init inner ~f:Float.of_int) ~label:[ "rorl_x" ] ~output_dims:[ inner ] ()
  in
  let a =
    TDSL.ndarray
      (Array.init (4 * inner) ~f:(fun n -> Float.of_int ((n / inner) + 1)))
      ~label:[ "rorl_a" ] ~input_dims:[ inner ] ~output_dims:[ 4 ] ()
  in
  let%op h = a * x in
  let%op u = h + 3 in
  let%op out = u *. h in
  let ctx = Train.forward_once (Context.auto ()) out in
  p "the pipeline placed h Local and u virtual" (is_mode Tn.Local ctx h && is_mode Tn.Virtual ctx u);
  (match refusal (fun () -> Context.get_values ctx u.value) with
  | None -> p "reading u, which depends on the Local h, is refused" false
  | Some msg ->
      p "reading u, which depends on the Local h, is refused, naming the path and h's provenance"
        (says msg [ "u -> h"; "placed Local"; "39:inline-reduction-cap" ]));
  let fresh = TDSL.range_of_shape ~label:[ "rorl_fresh" ] ~output_dims:[ 3 ] () in
  (match refusal (fun () -> Context.get_values ctx fresh.value) with
  | None -> p "reading a node no routine of the lineage computes is refused" false
  | Some msg ->
      p "reading a node no routine of the lineage computes is refused as not computed"
        (says msg [ "not present in context"; "no computation stored" ]));
  let k, bindings = IDX.get_static_symbol IDX.empty in
  let%op e = !@k + 0.5 in
  let%op ey = e *. 2 in
  let lctx = Train.forward_once ~bindings ~launch_values:[ (k, 3) ] (Context.auto ()) ey in
  match refusal (fun () -> Context.get_values lctx e.value) with
  | None -> p "reading e, which embeds a launch index, is refused" false
  | Some msg ->
      p "reading e, which embeds a launch index, is refused, naming the index"
        (says msg [ "launch index"; Ir.Indexing.symbol_ident k.Ir.Indexing.static_symbol ])

(* --- Observe vs Materialize semantics under strict_observation_requests=true --- *)
let () =
  Utils.with_stated_config
    [ ("strict_observation_requests", "true") ]
    (fun () ->
      let build_arm ~name ~v_requests =
        let x =
          Operation.init ~mutable_:true ~l:("ror_strict_x_" ^ name) ~prec:Ir.Ops.single
            ~o:[ rows; cols ]
            ~f:(function [| i; j |] -> x_values.((i * cols) + j) | _ -> assert false)
            ~grad_spec:Tensor.Prohibit_grad ()
        in
        let%op v = (x *. 0.5) + x in
        let%op out = v *. 2 in
        let comp = Tensor.consume_forward_code out in
        let requests =
          List.map v_requests ~f:(fun r -> (v.value, r))
          @ [ (out.value, Tn.Materialize); (out.value, Tn.Observe) ]
        in
        let ctx, routine = Context.compile ~name (Context.auto ()) comp IDX.empty ~requests in
        let ctx = Context.run ctx routine in
        (ctx, x, v, out)
      in
      let expected_orig = Array.map x_values ~f:(fun a -> 1.5 *. a) in
      let expected_mut = Array.map x_values' ~f:(fun a -> 1.5 *. a) in
      (* Arm 1: Observe only -> stays Virtual, Recomputable, replays mutated x. *)
      let obs_ctx, obs_x, obs_v, _ = build_arm ~name:"ror_strict_obs" ~v_requests:[ Tn.Observe ] in
      p "strict Observe-only: v stays Virtual and Recomputable"
        (is_mode Tn.Virtual obs_ctx obs_v
        &&
        match Context.observability obs_ctx obs_v.value with
        | Context.Recomputable -> true
        | _ -> false);
      p_all2 "strict Observe-only: v replays initial 1.5 x"
        (Context.get_values obs_ctx obs_v.value)
        expected_orig ~f:Float.equal;
      let obs_ctx' = Context.set_values obs_ctx obs_x.value x_values' in
      p_all2 "strict Observe-only: v replays mutated 1.5 x' after leaf write"
        (Context.get_values obs_ctx' obs_v.value)
        expected_mut ~f:Float.equal;
      (* Arm 2: Observe + Materialize -> On_device, Stored, retains original snapshot after
         mutation. *)
      let om_ctx, om_x, om_v, _ =
        build_arm ~name:"ror_strict_obs_mat" ~v_requests:[ Tn.Observe; Tn.Materialize ]
      in
      p "strict Observe+Materialize: v is On_device and Stored"
        (is_mode Tn.On_device om_ctx om_v && Context.mem om_ctx om_v.value
        && match Context.observability om_ctx om_v.value with Context.Stored -> true | _ -> false);
      let om_ctx' = Context.set_values om_ctx om_x.value x_values' in
      p_all2 "strict Observe+Materialize: v retains original snapshot after leaf write"
        (Context.get_values om_ctx' om_v.value)
        expected_orig ~f:Float.equal;
      (* Arm 3: Materialize only -> On_device, Not_observed, refuses strict inspection. *)
      let mat_ctx, _, mat_v, mat_out =
        build_arm ~name:"ror_strict_mat_only" ~v_requests:[ Tn.Materialize ]
      in
      p "strict Materialize-only: v is On_device with a buffer yet Not_observed"
        (is_mode Tn.On_device mat_ctx mat_v
        && Context.mem mat_ctx mat_v.value
        &&
        match Context.observability mat_ctx mat_v.value with
        | Context.Not_observed -> true
        | _ -> false);
      p "strict Materialize-only: get_values on v is refused"
        (Option.is_some (refusal (fun () -> Context.get_values mat_ctx mat_v.value)));
      p_all2 "strict Materialize-only: observed out still reads back 3 x"
        (Context.get_values mat_ctx mat_out.value)
        (Array.map x_values ~f:(fun a -> 3. *. a))
        ~f:Float.equal;
      (* Arm 4: Materialize on a literal overrides Effectively_constant. *)
      let lit = TDSL.number ~label:[ "ror_strict_lit" ] 3.5 in
      let%op lit_out = lit + 1.5 in
      let lit_ctx, lit_r =
        Context.compile ~name:"ror_strict_lit_mat" (Context.auto ())
          (Tensor.consume_forward_code lit_out)
          IDX.empty
          ~requests:
            [
              (lit.value, Tn.Materialize);
              (lit.value, Tn.Observe);
              (lit_out.value, Tn.Materialize);
              (lit_out.value, Tn.Observe);
            ]
      in
      let lit_ctx = Context.run lit_ctx lit_r in
      p "strict Materialize on a literal seals On_device with a device buffer"
        (is_mode Tn.On_device lit_ctx lit && Context.mem lit_ctx lit.value);
      p_all2 "strict Materialize on a literal reads back exact 3.5"
        (Context.get_values lit_ctx lit.value)
        [| 3.5 |] ~f:Float.equal)
