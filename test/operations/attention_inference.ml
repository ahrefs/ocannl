(* gh-ocannl-2983. Shape inference only. Unroll the workshop's attention example with one globally
   shared input at all three projections and the residual. *)
open Base
open Ocannl.Nn_blocks.DSL_modules
open Verdict.Claims
module Row = Ocannl.Row

(* A view changes the batch marker with an order-preserving identity einsum. Export both sides, so
   the independent replay can check their flat axes and remove the extra node. *)
let view name spec t =
  match spec with
  | None -> (t, [])
  | Some spec -> (TDSL.einsum1 spec t (), [ (name ^ "_before", t) ])

(* Keep the intermediates of Nn_blocks.softmax for inspection. *)
let normalize ~exp_view scores d =
  let%op width = dim d in
  let%op scale = sqrt width in
  let%op scaled = scores /. scale in
  let spec = Ocannl.Nn_blocks.reduce_specified_axes " ... | t -> ..." in
  let max_vals = NTDSL.einmax1 spec scaled () in
  let%op centered = scaled - max_vals in
  let%op exp_vals = exp centered in
  let exp_vals, original = view "exp_vals" exp_view exp_vals in
  let%op sum = exp_vals ++ spec in
  let%op weights = exp_vals /. sum in
  ( weights,
    [
      ("width", width);
      ("scale", scale);
      ("scaled", scaled);
      ("max_vals", max_vals);
      ("centered", centered);
      ("exp_vals", exp_vals);
      ("sum", sum);
    ]
    @ original )

(* Inline registration already measures each operation. Include the three explicit dimension
   constraints in the same clock. *)
let pin variable size = Shape.timed `Inline_step (fun () -> Shape.set_dim variable size)

(* Snapshot the two batch rows before registration. A failed step taints the session and the solver
   may already have updated its operands by the time a handler runs. *)
type site = Context of Row.t * Row.t | Residual of Row.t * Row.t | Closing

exception Rejected of site * string * Row.error_trace list

let at site f = try f () with Row.Shape_error (msg, trace) -> raise (Rejected (site, msg, trace))

type finish = Through_projection | Add of int list option

let block ?exp_view ?output_view ?(finish = Add None) ~full x source =
  let w_q = TDSL.param "w_q" () in
  let w_k = TDSL.param "w_k" () in
  let w_v = TDSL.param "w_v" () in
  let w_o = TDSL.param "w_o" () in
  let%op q = w_q * x in
  let%op k = w_k * x in
  let%op v = w_v * source in
  let%op scores = q +* k " ... s | h d; ... t | h d => ... s | t -> h" [ "h"; "d" ] in
  pin h 2;
  pin d 4;
  let attn, extra = if full then normalize ~exp_view scores d else (scores, []) in
  let context, e =
    at
      (Context (attn.Tensor.shape.batch, v.Tensor.shape.batch))
      (fun () ->
        let%op context = attn +* v " ... s | t -> h; ... t | h e => ... s | h e" [ "e" ] in
        (context, e))
  in
  pin e 3;
  (* Without the residual, nothing else sizes the output matrix. *)
  let output_dims = match finish with Through_projection -> Some [ 8 ] | Add _ -> None in
  let projection = TDSL.matmul ~label:[ "projected" ] ?output_dims w_o context () in
  let projected, original = view "projected" output_view projection in
  let residual =
    match finish with
    | Through_projection -> projected
    | Add batch_dims ->
        at
          (Residual (x.Tensor.shape.batch, projected.Tensor.shape.batch))
          (fun () -> TDSL.add ~label:[ "residual" ] ?batch_dims x projected ())
  in
  ( residual,
    [
      ("x", x);
      ("w_q", w_q);
      ("w_k", w_k);
      ("w_v", w_v);
      ("w_o", w_o);
      ("q", q);
      ("k", k);
      ("v", v);
      ("scores", scores);
      ("attn", attn);
      ("context", context);
      ("projected", projected);
      ("residual", residual);
    ]
    @ extra @ original )

let input batch =
  Tensor.term ~grad_spec:Prohibit_grad ~label:[ "x" ] ~batch_dims:batch ~input_dims:[]
    ~output_dims:[ 8 ] ()

(* Every declared width in this experiment exceeds one. The four singleton occurrences below must be
   broadcast tops, including both reduction results. *)
let same_axes row dims =
  let size = function
    | Row.Dim { d; basis; _ }
      when String.equal basis (if d = 1 then Row.bcast_if_1 else Row.default_basis) ->
        Some d
    | _ -> None
  in
  Row.equal_bcast row.Row.bcast Row.Broadcastable
  && List.equal (Option.equal Int.equal)
       (List.map (row.beg_dims @ row.dims) ~f:size)
       (List.map dims ~f:Option.some)

let matches ?(marker = 0) row dims = List.length row.Row.beg_dims = marker && same_axes row dims

let shape_ok batch (name, tensor) =
  let b, i, o =
    match name with
    | "x" | "residual" | "projected" -> (batch, [], [ 8 ])
    | "w_q" | "w_k" -> ([], [ 8 ], [ 2; 4 ])
    | "w_v" -> ([], [ 8 ], [ 2; 3 ])
    | "w_o" -> ([], [ 2; 3 ], [ 8 ])
    | "q" | "k" -> (batch, [], [ 2; 4 ])
    | "v" | "context" -> (batch, [], [ 2; 3 ])
    | "scores" | "scaled" | "attn" | "centered" | "exp_vals" -> (batch, [ 3 ], [ 2 ])
    | "width" | "scale" -> ([], [], [ 1 ])
    | "max_vals" | "sum" -> (batch, [ 1 ], [ 2 ])
    | _ -> failwith name
  in
  let s = tensor.Tensor.shape in
  (* The input, projections from it and residual carry the full outer batch. The explicit [... s] of
     scores and context leaves the sequence axis on the right. *)
  let marker =
    match name with
    | "x" | "q" | "k" | "v" | "residual" -> List.length b
    | _ -> max 0 (List.length b - 1)
  in
  let ok = s.closed && matches ~marker s.batch b && matches s.input i && matches s.output o in
  if not ok then Stdio.eprintf "Unexpected shape at %s: %s\n" name (Shape.to_string_hum s);
  ok

let variant full = if full then "softmax" else "raw"

(* Let an independent reconstruction read actual closed shapes, including the gap position and basis
   of each axis. The reference table above does not feed this export. *)
let export case rank (name, tensor) =
  let row (r : Row.t) =
    let axis = function
      | Row.Dim { d; basis; _ } -> Printf.sprintf "%d@%s" d basis
      | _ -> failwith "expected a concrete attention axis"
    in
    Printf.sprintf "%d:%s" (List.length r.beg_dims)
      (String.concat ~sep:"," (List.map (r.beg_dims @ r.dims) ~f:axis))
  in
  let s = tensor.Tensor.shape in
  Stdio.eprintf "A0_PORT\t%s\t%d\t%s\t%s\t%s\t%s\n" case rank name (row s.batch) (row s.input)
    (row s.output)

let run ~full ~depth batch =
  Tensor.unsafe_reinitialize ();
  Shape.reset_registration_counts ();
  Shape.reset_registration_times ();
  Row.reset_trial_replays ();
  let layers = ref [] in
  let y =
    Fn.apply_n_times ~n:depth
      (fun x ->
        let y, trace = block ~full x x in
        layers := trace :: !layers;
        y)
      (input batch)
  in
  let edges = List.Assoc.find_exn (Row.solver_census ()) ~equal:String.equal "global_rank_edges" in
  (* Shape.to_dims forces one closure. The hook observes the applied solution before local
     projections are derived. Full closure time includes this prefix. *)
  let publication = ref None in
  let started = Mtime_clock.counter () in
  let published () =
    publication := Some (Mtime.Span.to_float_ns (Mtime_clock.count started) /. 1e9)
  in
  ignore
    (Shape.For_testing.with_closure_publication_hook published (fun () ->
         Shape.to_dims y.Tensor.shape)
      : int array);
  let t = Shape.registration_times () in
  let times = (t.inline_steps_s, Option.value_exn ~here:[%here] !publication, t.closure_s) in
  (y, !layers, Shape.registration_counts (), edges, Row.trial_replays (), times)

let model ~full ~depth batch =
  let label = Printf.sprintf "%s batch rank %d depth %d" (variant full) (List.length batch) depth in
  Verdict.case label (fun () ->
      let y, layers, c, edges, trials, _ = run ~full ~depth batch in
      p
        (label ^ " one closure, four fresh weights per block")
        (c.closures = 1 && Set.length y.params = 4 * depth);
      let ports = List.concat layers in
      p_all (label ^ " closed shapes and markers") ports ~f:(shape_ok batch);
      if depth = 1 then List.iter ports ~f:(export (variant full) (List.length batch));
      Stdio.eprintf "A0_COST %s %d %d %d %d %d %d %d %d %d %d (not part of the golden)\n"
        (variant full) (List.length batch) depth c.inline_registrations c.inline_constraints
        c.closure_constraints edges c.rank_search_visits c.row_visit_emissions c.subst_visits trials;
      (* Keep time out of the verdict. Each measured run builds a fresh stack from scratch. *)
      if List.equal Int.equal batch [ 2; 3 ] then
        for rep = 1 to 7 do
          let _, _, _, _, _, (registration, publication, closure) = run ~full ~depth batch in
          Stdio.eprintf "A0_MS %s %d %d %.6f %.6f %.6f (not part of the golden)\n" (variant full)
            depth rep (1000. *. registration) (1000. *. publication) (1000. *. closure)
        done)

let open_batch prefix suffix_length (r : Row.t) =
  (match r.bcast with Row.Row_var _ -> true | Row.Broadcastable -> false)
  && List.length r.dims = suffix_length
  && List.equal (Option.equal Int.equal)
       (List.map r.beg_dims ~f:(function Row.Dim a -> Some a.d | _ -> None))
       (List.map prefix ~f:Option.some)

let rejection label a b ~where ~check f =
  Row.reset_trial_replays ();
  match f () with
  | exception Rejected (site, msg, trace) ->
      let phase =
        match site with Context _ -> "context" | Residual _ -> "residual" | Closing -> "closure"
      in
      Stdio.eprintf "A0_REFUSAL %s at %s, replays %d (not part of the golden)\n%s\n" label phase
        (Row.trial_replays ())
        (Shape.error_to_string_hum msg trace);
      p (label ^ " " ^ where) (check site);
      p_exists (Printf.sprintf "%s conflict between %d and %d" label a b) trace ~f:(function
        | Row.Dim_mismatch [ Row.Dim x; Row.Dim y ] -> (x.d = a && y.d = b) || (x.d = b && y.d = a)
        | _ -> false)
  | _ -> p (label ^ " expected refusal") false

let closing = function Closing -> true | _ -> false

(* Use a separate source for V. The rejection claims describe the implementation's commitments. Some
   wider choices in the declarative fragment have a different verdict. *)
let control ~full batch =
  let label =
    Printf.sprintf "%s V batch [%s]" (variant full)
      (String.concat ~sep:"," (List.map batch ~f:Int.to_string))
  in
  Verdict.case label (fun () ->
      Tensor.unsafe_reinitialize ();
      let x = input [ 2; 3 ] in
      let source = input batch in
      let close () =
        let y, _ = block ~full x source in
        at Closing (fun () -> Shape.to_dims y.Tensor.shape)
      in
      match batch with
      | [ 2; 3 ] -> p (label ^ " still closes") (Array.equal Int.equal (close ()) [| 2; 3; 8 |])
      | [ 2; 4 ] ->
          rejection label 3 4 ~where:"registration succeeds, closing retries"
            ~check:(fun site -> closing site && Row.trial_replays () > 0)
            close
      | [ 7; 3 ] ->
          rejection label 2 7 ~where:"context sees incompatible first axes at registration"
            ~check:(function
              | Context (a, v) -> open_batch [ 2 ] 1 a && open_batch batch 0 v | _ -> false)
            close
      | [ 2; 5; 3 ] ->
          rejection label 3 5 ~where:"residual sees incompatible prefixes at registration"
            ~check:(function
              | Residual (x, projection) ->
                  matches ~marker:2 x [ 2; 3 ] && open_batch [ 2; 5 ] 1 projection
              | _ -> false)
            close
      | _ -> assert false)

let () =
  Tensor.For_testing.set_op_shape_schemes (Some `Off);
  List.iter [ false; true ] ~f:(fun full ->
      List.iter
        [ [ 3 ]; [ 2; 3 ]; [ 2; 5; 3 ] ]
        ~f:(fun b -> List.iter [ 1; 2; 4; 8 ] ~f:(fun depth -> model ~full ~depth b));
      List.iter [ [ 2; 3 ]; [ 2; 4 ]; [ 7; 3 ]; [ 2; 5; 3 ] ] ~f:(control ~full))

(* The controls keep both contractions and the projection parameters. *)
let modified ?(full = true) ?exp_view ?output_view ?finish batch () =
  Tensor.unsafe_reinitialize ();
  let x = input [ 2; 3 ] in
  let source = input batch in
  let y, ports = block ~full ?exp_view ?output_view ?finish x source in
  let dims = at Closing (fun () -> Shape.to_dims y.Tensor.shape) in
  (dims, ("source", source) :: ports)

let batch_of ports name = (List.Assoc.find_exn ports name ~equal:String.equal).Tensor.shape.batch

let witness name ~weights ~result ~marker f =
  Row.reset_trial_replays ();
  let shape, ports = f () in
  Stdio.eprintf "A0_WITNESS %s replays %d (not part of the golden)\n" name (Row.trial_replays ());
  p
    (name ^ " closes to the specified residual")
    (Array.equal Int.equal shape (Array.of_list (result @ [ 8 ])));
  p_all (name ^ " V, weights and context agree on the batch") [ "v"; "attn"; "context" ]
    ~f:(fun key -> same_axes (batch_of ports key) weights);
  p
    (name ^ " projection view has the chosen split")
    (matches ~marker (batch_of ports "projected") weights);
  List.iter ports ~f:(export name 2)

let () =
  Verdict.case "A0 full attention controls with separate value source" (fun () ->
      let inserted = [ 2; 5; 3 ] in
      let four = [ 2; 3; 5; 3 ] in
      let split = "but|... => b~ut|..." in
      let dims, before = modified ~finish:Through_projection inserted () in
      p "without the residual the projection closes with 5 before its marker"
        (Array.equal Int.equal dims [| 2; 5; 3; 8 |]
        && matches ~marker:2 (batch_of before "projected") inserted);
      rejection "a larger residual alone" 3 5 ~where:"fails at registration"
        ~check:(function Residual _ -> true | _ -> false)
        (modified ~finish:(Add (Some four)) inserted);
      rejection "the b~ut view alone" 3 5 ~where:"survives registration but fails at closure"
        ~check:closing
        (modified ~output_view:split inserted);
      rejection "the bu~t view with a larger residual" 3 5 ~where:"fails at registration"
        ~check:(function Residual _ -> true | _ -> false)
        (modified ~output_view:"but|... => bu~t|..." ~finish:(Add (Some four)) inserted);
      rejection "raw attention with b~ut and a larger residual" 3 5 ~where:"fails at closure"
        ~check:closing
        (modified ~full:false ~output_view:split ~finish:(Add (Some four)) inserted);
      witness "insert" ~weights:inserted ~result:four ~marker:1
        (modified ~output_view:split ~finish:(Add (Some four)) inserted);
      let result = [ 2; 3; 4; 3 ] in
      let weights = [ 2; 4; 3 ] in
      witness "extend" ~weights ~result ~marker:1
        (modified ~output_view:split ~finish:(Add (Some result)) [ 2; 4 ]);
      let result = [ 2; 3; 7; 3; 2; 3 ] in
      witness "prepend" ~weights:[ 7; 3; 2; 3 ] ~result ~marker:0
        (modified ~exp_view:"bt|... -> ... => ~bt|... -> ..." ~output_view:"butr|... => ~butr|..."
           ~finish:(Add (Some result)) [ 7; 3 ]))
