(* gh-ocannl-2914: one rule for a valid-window kernel of size zero or less.

   A valid ([use_padding = false]) convolution window [stride * over <+ dilation * kernel] requires
   [kernel_dim >= 1] (equivalently [effective_kernel_span >= 1]) in every path — kernel inference,
   forward evaluation, substitution, output inference, window pairs, held-size checks, and
   projection derivation — regardless of axis order or constraint arrival order. Any valid window
   whose kernel is inferred, stated via [Shape.set_dim], substituted, or supplied as a literal
   zero-extent axis to [< 1] is refused during shape inference (before closure publication and
   projection derivation), naming the window/kernel axis (and both extents when inferred).

   Every executed positive case uses a discriminating producer varying with every symbol (plus the
   issue's all-ones control on [[5; 7]]) and explicit [Context.cpu ()]. *)

open Base
open Ocannl
open Operation.DSL_modules
open Verdict.Claims

let dims t = Array.to_list (Lazy.force t.Tensor.value.dims)

let values t =
  Train.set_materialized t.Tensor.value;
  Context.get_values (Train.forward_once (Context.cpu ()) t) t.Tensor.value

let make_2d ~transposed ~n ~m f =
  let dims = if transposed then [ m; n ] else [ n; m ] in
  let data = Array.create ~len:(n * m) 0. in
  for i = 0 to n - 1 do
    for j = 0 to m - 1 do
      let offset = if transposed then (j * n) + i else (i * m) + j in
      data.(offset) <- f i j
    done
  done;
  Tensor.ndarray ~grad_spec:Tensor.Prohibit_grad data ~batch_dims:[] ~input_dims:[]
    ~output_dims:dims ()

let make_3d ~order ~n ~m ~k_dim f =
  let dims =
    match order with
    | `I_W_K -> [ n; m; k_dim ]
    | `I_K_W -> [ n; k_dim; m ]
    | `K_I_W -> [ k_dim; n; m ]
    | `W_I_K -> [ m; n; k_dim ]
  in
  let data = Array.create ~len:(n * m * k_dim) 0. in
  for i = 0 to n - 1 do
    for j = 0 to m - 1 do
      for t = 0 to k_dim - 1 do
        let offset =
          match order with
          | `I_W_K -> (((i * m) + j) * k_dim) + t
          | `I_K_W -> (((i * k_dim) + t) * m) + j
          | `K_I_W -> (((t * n) + i) * m) + j
          | `W_I_K -> (((j * n) + i) * k_dim) + t
        in
        data.(offset) <- f i j t
      done
    done
  done;
  Tensor.ndarray ~grad_spec:Tensor.Prohibit_grad data ~batch_dims:[] ~input_dims:[]
    ~output_dims:dims ()

let expected_2d ~stride ~dilation ~n ~k_dim f =
  Array.init n ~f:(fun i ->
      let acc = ref 0. in
      for t = 0 to k_dim - 1 do
        acc := !acc +. f i ((stride * i) + (dilation * t))
      done;
      !acc)

let expected_3d ~stride ~dilation ~n ~k_dim f =
  Array.init n ~f:(fun i ->
      let acc = ref 0. in
      for t = 0 to k_dim - 1 do
        acc := !acc +. f i ((stride * i) + (dilation * t)) t
      done;
      !acc)

let disc2 i j = Float.of_int (1 + (10 * i) + j)
let disc3 i j t = Float.of_int (1 + (100 * i) + (10 * j) + t)

type phase_outcome =
  | Succeeded of { published : bool; vals : float array }
  | Refused of { published : bool; msg : string }

(* Runs [build ()] and forces execution, recording whether [with_closure_publication_hook] fired
   before any [Row.Shape_error]. A refusal during shape inference fails with [published = false]; a
   late projection failure (like base's [projection_of_solved_dims: unknown projection: ... -1])
   fires the hook first ([published = true]). *)
let run_with_phase build =
  Tensor.unsafe_reinitialize ();
  let published = ref false in
  try
    let vals =
      Shape.For_testing.with_closure_publication_hook
        (fun () -> published := true)
        (fun () ->
          let y = build () in
          values y)
    in
    Succeeded { published = !published; vals }
  with Row.Shape_error (msg, trace) ->
    let rendered = Shape.error_to_string_hum msg trace in
    Refused { published = !published; msg = rendered }

(* Shape-only variant (no execution): used for empty operands whose storage cannot be allocated, and
   for confirming closure fails before publication. *)
let infer_with_phase build =
  Tensor.unsafe_reinitialize ();
  let published = ref false in
  try
    let ds =
      Shape.For_testing.with_closure_publication_hook
        (fun () -> published := true)
        (fun () ->
          let y = build () in
          dims y)
    in
    Ok (!published, ds)
  with Row.Shape_error (msg, trace) ->
    let rendered = Shape.error_to_string_hum msg trace in
    Error (!published, rendered)

let has_all msg needles =
  (not (List.is_empty needles))
  && List.for_all needles ~f:(fun sub -> String.is_substring msg ~substring:sub)

let claim_refused_before_pub ~needles label outcome =
  match outcome with
  | Succeeded { vals; _ } ->
      Stdio.eprintf "(not part of the golden) %s: UNEXPECTEDLY SUCCEEDED with [|%s|]\n%!" label
        (String.concat ~sep:"; " (List.map (Array.to_list vals) ~f:Float.to_string));
      p (label ^ ": refused during shape inference before publication") false
  | Refused { published; msg } ->
      Stdio.eprintf "(not part of the golden) %s (published=%b): %s\n%!" label published msg;
      p (label ^ ": refused during shape inference before publication") (not published);
      p
        (label ^ ": error names axis/extents (" ^ String.concat ~sep:", " needles ^ ")")
        (has_all msg needles)

let claim_inferred_refused_before_pub ~needles label outcome =
  match outcome with
  | Ok (_, ds) ->
      Stdio.eprintf "(not part of the golden) %s: UNEXPECTEDLY INFERRED [%s]\n%!" label
        (String.concat ~sep:"; " (List.map ds ~f:Int.to_string));
      p (label ^ ": refused during shape inference before publication") false
  | Error (published, msg) ->
      Stdio.eprintf "(not part of the golden) %s (published=%b): %s\n%!" label published msg;
      p (label ^ ": refused during shape inference before publication") (not published);
      p
        (label ^ ": error names axis/extents (" ^ String.concat ~sep:", " needles ^ ")")
        (has_all msg needles)

(* --- 1. Issue #2914's three rows in both axis orders, plus boundary k=1 --- *)
let () =
  Verdict.case "issue #2914 table: inferred valid-window kernel in both axis orders" (fun () ->
      (* Positive control: all-ones [5; 7] -> 3 3 3 3 3, and closure publication hook fires. *)
      let ones_res =
        run_with_phase (fun () ->
            let x =
              NTDSL.term ~label:[ "x" ] ~batch_dims:[] ~input_dims:[] ~output_dims:[ 5; 7 ]
                ~fetch_op:(Constant 1.) ()
            in
            NTDSL.einsum1 "i, i<+k => i" x ())
      in
      (match ones_res with
      | Succeeded { published; vals } ->
          p "control: publication hook fires on successful [5; 7] closure" published;
          pf_close "all-ones [5; 7] (inferred k=3) computes 3 3 3 3 3" vals [| 3.; 3.; 3.; 3.; 3. |]
            ~tol:(fun _ -> 0.)
      | Refused { msg; _ } ->
          Stdio.eprintf "(not part of the golden) [5; 7] unexpectedly refused: %s\n%!" msg;
          p "all-ones [5; 7] succeeds" false);

      (* Both axis orders: discriminating producer for k=3 ([5;7]/[7;5]) and k=1 ([5;5]), and
         pre-publication refusal for k=0 ([5;4]/[4;5]) and k=-1 ([5;3]/[3;5]). *)
      List.iter
        [ ("i, i<+k => i", false); ("i<+k, i => i", true) ]
        ~f:(fun (spec, transposed) ->
          (* Row 1: k = 3 *)
          let r3 =
            run_with_phase (fun () ->
                let x = make_2d ~transposed ~n:5 ~m:7 disc2 in
                NTDSL.einsum1 spec x ())
          in
          (match r3 with
          | Succeeded { published; vals } ->
              p (spec ^ " on 5x7: hook fires") published;
              pf_close "%s on 5x7 (inferred k=3): exact discriminating sums" spec vals
                (expected_2d ~stride:1 ~dilation:1 ~n:5 ~k_dim:3 disc2) ~tol:(fun _ -> 0.)
          | Refused { msg; _ } ->
              Stdio.eprintf "(not part of the golden) %s 5x7 refused: %s\n%!" spec msg;
              p (spec ^ " on 5x7 succeeds") false);

          (* Boundary k = 1: [5; 5] *)
          let r1 =
            run_with_phase (fun () ->
                let x = make_2d ~transposed ~n:5 ~m:5 disc2 in
                NTDSL.einsum1 spec x ())
          in
          (match r1 with
          | Succeeded { published; vals } ->
              p (spec ^ " on 5x5: hook fires") published;
              pf_close "%s on 5x5 (inferred k=1 identity boundary): exact discriminating sums" spec
                vals (expected_2d ~stride:1 ~dilation:1 ~n:5 ~k_dim:1 disc2) ~tol:(fun _ -> 0.)
          | Refused { msg; _ } ->
              Stdio.eprintf "(not part of the golden) %s 5x5 refused: %s\n%!" spec msg;
              p (spec ^ " on 5x5 succeeds") false);

          (* Row 2: inferred k = 0 (all-ones and discriminating) *)
          claim_refused_before_pub
            ~needles:[ "conv(5+k)"; "output extent 5"; "input extent 4" ]
            (spec ^ " on all-ones 5x4 (inferred k=0)")
            (run_with_phase (fun () ->
                 let dims = if transposed then [ 4; 5 ] else [ 5; 4 ] in
                 let x =
                   NTDSL.term ~label:[ "x" ] ~batch_dims:[] ~input_dims:[] ~output_dims:dims
                     ~fetch_op:(Constant 1.) ()
                 in
                 NTDSL.einsum1 spec x ()));

          (* Row 3: inferred k = -1 *)
          claim_refused_before_pub
            ~needles:[ "conv(5+k)"; "output extent 5"; "input extent 3" ]
            (spec ^ " on 5x3 (inferred k=-1)")
            (run_with_phase (fun () ->
                 let x = make_2d ~transposed ~n:5 ~m:3 disc2 in
                 NTDSL.einsum1 spec x ()))))

(* --- 2. Dilated and strided valid-window kernel inference in both axis orders --- *)
let () =
  Verdict.case "dilated and strided valid-window kernels in both axis orders" (fun () ->
      List.iter
        [ ("i, i<+2*k => i", false); ("i<+2*k, i => i", true) ]
        ~f:(fun (spec, transposed) ->
          (* Output 5, dilation 2: input 7 -> span 3 -> k = 2 (positive, executes). *)
          let r2 =
            run_with_phase (fun () ->
                let x = make_2d ~transposed ~n:5 ~m:7 disc2 in
                NTDSL.einsum1 spec x ())
          in
          (match r2 with
          | Succeeded { vals; _ } ->
              pf_close "%s on 5x7 (inferred k=2, dilation 2): exact discriminating sums" spec vals
                (expected_2d ~stride:1 ~dilation:2 ~n:5 ~k_dim:2 disc2) ~tol:(fun _ -> 0.)
          | Refused { msg; _ } ->
              Stdio.eprintf "(not part of the golden) %s 5x7 refused: %s\n%!" spec msg;
              p (spec ^ " on 5x7 succeeds") false);

          (* Output 5, dilation 2: input 6 -> span 2 > 0, (2-1)%2 <> 0 -> divisibility refusal. *)
          claim_refused_before_pub
            ~needles:[ "cannot infer kernel dimension" ]
            (spec ^ " on 5x6 (positive indivisible span=2)")
            (run_with_phase (fun () ->
                 let x = make_2d ~transposed ~n:5 ~m:6 disc2 in
                 NTDSL.einsum1 spec x ()));

          (* Output 5, dilation 2: input 3 -> span -1 -> implied k = 0 -> refused. *)
          claim_refused_before_pub
            ~needles:[ "conv(5+2*k)"; "output extent 5"; "input extent 3" ]
            (spec ^ " on 5x3 (dilated inferred k=0)")
            (run_with_phase (fun () ->
                 let x = make_2d ~transposed ~n:5 ~m:3 disc2 in
                 NTDSL.einsum1 spec x ()));

          (* Output 5, dilation 2: input 1 -> span -3 -> implied k = -1 -> refused. *)
          claim_refused_before_pub
            ~needles:[ "conv(5+2*k)"; "output extent 5"; "input extent 1" ]
            (spec ^ " on 5x1 (dilated inferred k=-1)")
            (run_with_phase (fun () ->
                 let x = make_2d ~transposed ~n:5 ~m:1 disc2 in
                 NTDSL.einsum1 spec x ()));

          (* Output 5, dilation 2: input 4 -> span 0 < 1 (indivisible AND nonpositive) ->
             refused. *)
          claim_refused_before_pub
            ~needles:[ "conv(5+2*k)"; "output extent 5"; "input extent 4" ]
            (spec ^ " on 5x4 (dilated span=0 < 1)")
            (run_with_phase (fun () ->
                 let x = make_2d ~transposed ~n:5 ~m:4 disc2 in
                 NTDSL.einsum1 spec x ()))));

  Verdict.case "strided valid-window kernel (stride 2) in both axis orders" (fun () ->
      List.iter
        [ ("i, 2*i<+k => i", false); ("2*i<+k, i => i", true) ]
        ~f:(fun (spec, transposed) ->
          (* Output 4, stride 2: input 9 -> span 3 -> k = 3 (positive, executes). *)
          let r3 =
            run_with_phase (fun () ->
                let x = make_2d ~transposed ~n:4 ~m:9 disc2 in
                NTDSL.einsum1 spec x ())
          in
          (match r3 with
          | Succeeded { vals; _ } ->
              pf_close "%s on 4x9 (stride 2, inferred k=3): exact discriminating sums" spec vals
                (expected_2d ~stride:2 ~dilation:1 ~n:4 ~k_dim:3 disc2) ~tol:(fun _ -> 0.)
          | Refused { msg; _ } ->
              Stdio.eprintf "(not part of the golden) %s 4x9 refused: %s\n%!" spec msg;
              p (spec ^ " on 4x9 succeeds") false);

          (* Output 4, stride 2: input 6 -> span 0 -> k = 0 -> refused. *)
          claim_refused_before_pub
            ~needles:[ "conv(2*4+k)"; "output extent 4"; "input extent 6" ]
            (spec ^ " on 4x6 (stride 2, inferred k=0)")
            (run_with_phase (fun () ->
                 let x = make_2d ~transposed ~n:4 ~m:6 disc2 in
                 NTDSL.einsum1 spec x ()))))

(* --- 3. Literal zero-extent kernel axes: all permutations from PR #2772 and binary/result-side
   --- *)
let () =
  Verdict.case "literal zero-extent kernel axes refused uniformly in every axis order" (fun () ->
      (* The four permutations from lukstafi/ocannl-staging#2772 plus k-first and window-first. *)
      List.iter
        [
          ("i, i<+k, k => i on [4;3;0]", "i, i<+k, k => i", [ 4; 3; 0 ]);
          ("i, k, i<+k => i on [4;0;3]", "i, k, i<+k => i", [ 4; 0; 3 ]);
          ("k, i, i<+k => i on [0;4;3]", "k, i, i<+k => i", [ 0; 4; 3 ]);
          ("i<+k, i, k => i on [3;4;0]", "i<+k, i, k => i", [ 3; 4; 0 ]);
          ("i<+k, k, i => i on [3;0;4]", "i<+k, k, i => i", [ 3; 0; 4 ]);
          ("i, i<+2*k, k => i on [4;2;0]", "i, i<+2*k, k => i", [ 4; 2; 0 ]);
          ("i, k, i<+2*k => i on [4;0;2]", "i, k, i<+2*k => i", [ 4; 0; 2 ]);
          ("k, i, i<+2*k => i on [0;4;2]", "k, i, i<+2*k => i", [ 0; 4; 2 ]);
          ("i<+2*k, i, k => i on [2;4;0]", "i<+2*k, i, k => i", [ 2; 4; 0 ]);
        ]
        ~f:(fun (label, spec, output_dims) ->
          claim_inferred_refused_before_pub ~needles:[ "kernel size at least 1" ] label
            (infer_with_phase (fun () ->
                 let t =
                   NTDSL.term ~label:[ "x" ] ~batch_dims:[] ~input_dims:[] ~output_dims
                     ~fetch_op:(Constant 1.) ()
                 in
                 NTDSL.einsum1 spec t ())));

      (* Binary einsum with literal [0] kernel in both operand orders, plus result-side window. *)
      List.iter
        [
          ("binary i, i<+k; k => i with w:[0]", "i, i<+k; k => i", false);
          ("binary k; i, i<+k => i with w:[0]", "k; i, i<+k => i", true);
          ("binary result-side i; k => i<+k with w:[0]", "i; k => i<+k", false);
          ("binary result-side k; i => i<+k with w:[0]", "k; i => i<+k", true);
        ]
        ~f:(fun (label, spec, w_first) ->
          claim_inferred_refused_before_pub ~needles:[ "kernel size at least 1" ] label
            (infer_with_phase (fun () ->
                 let x_dims =
                   if String.is_substring spec ~substring:"=> i<+k" then [ 4 ] else [ 4; 3 ]
                 in
                 let x =
                   NTDSL.term ~label:[ "x" ] ~batch_dims:[] ~input_dims:[] ~output_dims:x_dims
                     ~fetch_op:(Constant 1.) ()
                 and w =
                   NTDSL.term ~label:[ "w" ] ~batch_dims:[] ~input_dims:[] ~output_dims:[ 0 ]
                     ~fetch_op:(Constant 1.) ()
                 in
                 if w_first then NTDSL.einsum spec w x () else NTDSL.einsum spec x w ())));

      (* Matching positive 3-axis controls in multiple axis orders with discriminating producer. *)
      List.iter
        [
          ("i, i<+k, k => i on [4;6;3]", "i, i<+k, k => i", `I_W_K, 1, 6);
          ("i, k, i<+k => i on [4;3;6]", "i, k, i<+k => i", `I_K_W, 1, 6);
          ("k, i, i<+k => i on [3;4;6]", "k, i, i<+k => i", `K_I_W, 1, 6);
          ("i, i<+2*k, k => i on [4;8;3]", "i, i<+2*k, k => i", `I_W_K, 2, 8);
          ("i, k, i<+2*k => i on [4;3;8]", "i, k, i<+2*k => i", `I_K_W, 2, 8);
        ]
        ~f:(fun (label, spec, order, dilation, m) ->
          let r =
            run_with_phase (fun () ->
                let t = make_3d ~order ~n:4 ~m ~k_dim:3 disc3 in
                NTDSL.einsum1 spec t ())
          in
          match r with
          | Succeeded { vals; _ } ->
              pf_close "%s: exact discriminating sums" label vals
                (expected_3d ~stride:1 ~dilation ~n:4 ~k_dim:3 disc3) ~tol:(fun _ -> 0.)
          | Refused { msg; _ } ->
              Stdio.eprintf "(not part of the golden) %s refused: %s\n%!" label msg;
              p (label ^ " succeeds") false))

(* --- 4. Captured sizes via Shape.set_dim (open output and closed extents) --- *)
let () =
  Verdict.case "Shape.set_dim on valid-window kernels (open output, before/after registration)"
    (fun () ->
      (* Open output i<+k => i on width 7: setting k before or after registration. *)
      List.iter
        [ ("before registration", true); ("after registration", false) ]
        ~f:(fun (ord, set_before) ->
          List.iter
            [
              ( 0,
                if set_before then [ "conv(i+k)"; "kernel size at least 1"; "got 0" ]
                else [ ":k"; "is sized 0" ] );
              (-1, [ "conv(i+k)"; "kernel size at least 1"; "got -1" ]);
            ]
            ~f:(fun (k_val, needles) ->
              let label = Printf.sprintf "i<+k => i on [7], set_dim k=%d (%s)" k_val ord in
              claim_inferred_refused_before_pub ~needles label
                (infer_with_phase (fun () ->
                     let k = Shape.get_variable_ref "k" in
                     if set_before then Shape.set_dim k k_val;
                     let x =
                       Tensor.ndarray ~grad_spec:Tensor.Prohibit_grad
                         (Array.init 7 ~f:(fun j -> Float.of_int (j + 1)))
                         ~batch_dims:[] ~input_dims:[] ~output_dims:[ 7 ] ()
                     in
                     let y = NTDSL.einsum1 ~capture_dims:[ k ] "i<+k => i" x () in
                     if not set_before then Shape.set_dim k k_val;
                     y)));

          List.iter
            [ (1, [| 1.; 2.; 3.; 4.; 5.; 6.; 7. |]); (3, [| 6.; 9.; 12.; 15.; 18. |]) ]
            ~f:(fun (k_val, expected) ->
              let label = Printf.sprintf "i<+k => i on [7], set_dim k=%d (%s)" k_val ord in
              let r =
                run_with_phase (fun () ->
                    let k = Shape.get_variable_ref "k" in
                    if set_before then Shape.set_dim k k_val;
                    let x =
                      Tensor.ndarray ~grad_spec:Tensor.Prohibit_grad
                        (Array.init 7 ~f:(fun j -> Float.of_int (j + 1)))
                        ~batch_dims:[] ~input_dims:[] ~output_dims:[ 7 ] ()
                    in
                    let y = NTDSL.einsum1 ~capture_dims:[ k ] "i<+k => i" x () in
                    if not set_before then Shape.set_dim k k_val;
                    y)
              in
              match r with
              | Succeeded { vals; _ } ->
                  pf_close "%s: exact sums" label vals expected ~tol:(fun _ -> 0.)
              | Refused { msg; _ } ->
                  Stdio.eprintf "(not part of the golden) %s refused: %s\n%!" label msg;
                  p (label ^ " succeeds") false)))

(* --- 5. Direct Row.solve_inequalities arrival-order, orientation, composite & window-pair pins
   --- *)
let () =
  let origin : Row.constraint_origin list =
    [
      {
        lhs_name = "test";
        lhs_kind = `Output;
        rhs_name = "test";
        rhs_kind = `Output;
        operation = None;
      };
    ]
  in
  let dim d = Row.get_default_dim ~d () in
  let eq d1 d2 = Row.Dim_eq { d1; d2; origin } in
  let size dim s = Row.Dim_size { dim; size = s; fallback = Fallback_default; origin } in
  let win ?(stride = 1) ?(dilation = 1) ~kernel over =
    Row.Affine
      { stride; over; conv = Some { dilation; kernel; use_padding = false }; stride_offset = 0 }
  in
  let run_all ?(init_env = Row.empty_env) cs =
    let step (held, env) stage = Row.solve_inequalities ~stage held env in
    let stages : Row.stage list =
      [ Stage1; Stage2; Stage3; Stage4; Stage5; Stage6a; Stage6b; Stage7 ]
    in
    match List.fold stages ~init:(cs, init_env) ~f:step with
    | [], env -> Ok env
    | _ :: _, _ -> Error `Left_deferred
    | exception Row.Shape_error (msg, trace) ->
        Error (`Refused (Shape.error_to_string_hum msg trace))
  in
  let run_incremental batches =
    let step acc batch =
      Result.bind acc ~f:(fun (held, env) ->
          match Row.solve_inequalities ~stage:Stage1 (held @ batch) env with
          | res -> Ok res
          | exception Row.Shape_error (msg, trace) ->
              Error (`Refused (Shape.error_to_string_hum msg trace)))
    in
    Result.bind
      (List.fold batches ~init:(Ok ([], Row.empty_env)) ~f:step)
      ~f:(fun (held, env) ->
        let stages : Row.stage list =
          [ Stage2; Stage3; Stage4; Stage5; Stage6a; Stage6b; Stage7 ]
        in
        match
          List.fold stages ~init:(held, env) ~f:(fun (h, e) stage ->
              Row.solve_inequalities ~stage h e)
        with
        | [], env -> Ok env
        | _ :: _, _ -> Error `Left_deferred
        | exception Row.Shape_error (msg, trace) ->
            Error (`Refused (Shape.error_to_string_hum msg trace)))
  in
  let is_refused ~needles = function
    | Error (`Refused msg) -> has_all msg needles
    | Ok _ | Error `Left_deferred -> false
  in
  let closer_dims dims =
    Row.Shape_row
      ({ beg_dims = []; dims; bcast = Broadcastable; prov = Row.empty_provenance }, origin)
  in
  let closer v = closer_dims [ Var v ] in
  let at_least d d_min =
    Row.Dim_constr { d; constr = At_least_dim { d_min; sites = [] }; origin }
  in
  let ineq res opnd = Row.Dim_ineq { res; opnd; from_ = Sexp.Atom "test"; origin } in
  let emptiable_env v =
    Row.add_zero_permissions ~emptiable_vars:(Set.add Row.dim_var_set_empty v) Row.empty_env
  in
  Verdict.case "direct Row solver: arrival orders, orientations, Dim_size, composite & window pairs"
    (fun () ->
      (* Fixed output/input inverse in both equation orientations: k = 0 and k = -1. *)
      List.iter
        [
          (5, 4, 1, [ "conv(5+k)"; "output extent 5"; "input extent 4" ]);
          (5, 3, 1, [ "conv(5+k)"; "output extent 5"; "input extent 3" ]);
          (5, 3, 2, [ "conv(5+2*k)"; "output extent 5"; "input extent 3" ]);
        ]
        ~f:(fun (out_d, in_d, dilation, needles) ->
          List.iter [ false; true ] ~f:(fun flip ->
              let k = Row.get_var ~name:"k" () in
              let lhs = win ~dilation ~kernel:(Var k) (dim out_d) and rhs = dim in_d in
              let c = if flip then eq rhs lhs else eq lhs rhs in
              p
                (Printf.sprintf "Dim_eq %s (out=%d, in=%d, dil=%d) refused"
                   (if flip then "dim=win" else "win=dim")
                   out_d in_d dilation)
                (is_refused ~needles (run_all [ c ]))));

      (* Already-solved kernel 0 / -1 with open output or concrete output, and Concat [] kernel. *)
      List.iter
        [
          ("open output, kernel 0", fun o -> win ~kernel:(dim 0) (Var o));
          ("open output, kernel -1", fun o -> win ~kernel:(dim (-1)) (Var o));
          ("concrete output, kernel 0", fun _ -> win ~kernel:(dim 0) (dim 4));
          ("concrete output, kernel -1", fun _ -> win ~kernel:(dim (-1)) (dim 4));
          ("open output, Concat [] kernel", fun o -> win ~kernel:(Concat []) (Var o));
        ]
        ~f:(fun (name, mk_win) ->
          List.iter [ false; true ] ~f:(fun flip ->
              let o = Row.get_var ~name:"o" () in
              let w = mk_win o in
              let c = if flip then eq (dim 3) w else eq w (dim 3) in
              p
                (Printf.sprintf "%s (%s) refused" name (if flip then "dim=win" else "win=dim"))
                (is_refused ~needles:[ "kernel size at least 1" ] (run_all [ c ]))));

      (* Two Dim_size constraints fixing iterator and window extent (from #2847) in both orders,
         batched and incremental. *)
      List.iter
        [ (5, 4); (5, 3) ]
        ~f:(fun (out_d, in_d) ->
          List.iter [ false; true ] ~f:(fun rev ->
              let x = Row.get_var ~name:"x" () and k = Row.get_var ~name:"k" () in
              let cs = [ size (Var x) out_d; size (win ~kernel:(Var k) (Var x)) in_d ] in
              let cs = if rev then List.rev cs else cs in
              let ord = if rev then "win-size first" else "over-size first" in
              p
                (Printf.sprintf "Dim_size x=%d, x<+k=%d (%s, batched) refused" out_d in_d ord)
                (is_refused ~needles:[ "kernel size at least 1" ] (run_all cs));
              p
                (Printf.sprintf "Dim_size x=%d, x<+k=%d (%s, incremental) refused" out_d in_d ord)
                (is_refused ~needles:[ "kernel size at least 1" ]
                   (run_incremental (List.map cs ~f:(fun c -> [ c ]))))));

      (* Substitution resolves kernel to 0 or -1 while over is still open: both arrival orders. For
         k = 0, also check an emptiable-var control so stated_zero cannot mask the window kernel
         check. *)
      List.iter [ false; true ] ~f:(fun rev ->
          let ord = if rev then "k-eq first" else "win-eq first" in
          let x = Row.get_var ~name:"x" ()
          and o = Row.get_var ~name:"o" ()
          and k = Row.get_var ~name:"k" () in
          let cs_neg = [ eq (Var x) (win ~kernel:(Var k) (Var o)); eq (Var k) (dim (-1)) ] in
          let cs_neg = if rev then List.rev cs_neg else cs_neg in
          p
            (Printf.sprintf "open over, k=-1 (%s) refused by window kernel check" ord)
            (is_refused
               ~needles:[ "conv(o+k)"; "kernel size at least 1"; "got -1" ]
               (run_all cs_neg));
          let x = Row.get_var ~name:"x" ()
          and o = Row.get_var ~name:"o" ()
          and k = Row.get_var ~name:"k" () in
          let cs_zero = [ eq (Var x) (win ~kernel:(Var k) (Var o)); eq (Var k) (dim 0) ] in
          let cs_zero = if rev then List.rev cs_zero else cs_zero in
          p
            (Printf.sprintf "open over, k=0 (%s) refused by window kernel check" ord)
            (is_refused
               ~needles:[ "conv(o+k)"; "kernel size at least 1"; "got 0" ]
               (run_all cs_zero));
          let x = Row.get_var ~name:"x" ()
          and o = Row.get_var ~name:"o" ()
          and k = Row.get_var ~name:"k" () in
          let cs_zero_emp = [ eq (Var x) (win ~kernel:(Var k) (Var o)); eq (Var k) (dim 0) ] in
          let cs_zero_emp = if rev then List.rev cs_zero_emp else cs_zero_emp in
          p
            (Printf.sprintf "open over, emptiable k=0 (%s) refused by window kernel check" ord)
            (is_refused
               ~needles:[ "conv(o+k)"; "kernel size at least 1"; "got 0" ]
               (run_all ~init_env:(emptiable_env k) cs_zero_emp)));

      (* Window-pair regression controls: equal strides orient to span >= 1 in both orders while
         preserving At_least_dim bounds on either output; unequal dividing strides with span < 1
         preserve use-site GLB and At_least_dim bounds on the target output and defer cleanly when
         unbounded. *)
      List.iter [ false; true ] ~f:(fun flip ->
          let orient = if flip then "w2=w1" else "w1=w2" in
          let o1 = Row.get_var ~name:"o1" () and o2 = Row.get_var ~name:"o2" () in
          let w1 = win ~stride:2 ~kernel:(dim 1) (Var o1)
          and w2 = win ~stride:2 ~kernel:(dim 3) (Var o2) in
          let pair = if flip then eq w2 w1 else eq w1 w2 in
          let check_pair expected_o1 expected_o2 res =
            match res with
            | Ok env ->
                Option.equal Int.equal (Row.get_dim_val env o1) (Some expected_o1)
                && Option.equal Int.equal (Row.get_dim_val env o2) (Some expected_o2)
            | Error _ -> false
          in
          p
            (Printf.sprintf "equal-stride pair 2*(o1-1)+1 = 2*(o2-1)+3 (%s) closes to o1=2, o2=1"
               orient)
            (check_pair 2 1 (run_all [ pair; closer o1; closer o2 ]));
          let o1 = Row.get_var ~name:"o1" () and o2 = Row.get_var ~name:"o2" () in
          let w1 = win ~stride:2 ~kernel:(dim 1) (Var o1)
          and w2 = win ~stride:2 ~kernel:(dim 3) (Var o2) in
          let pair = if flip then eq w2 w1 else eq w1 w2 in
          let ok_o1_min =
            match run_all [ pair; at_least (Var o1) 3; closer o1; closer o2 ] with
            | Ok env ->
                Option.equal Int.equal (Row.get_dim_val env o1) (Some 3)
                && Option.equal Int.equal (Row.get_dim_val env o2) (Some 2)
            | Error _ -> false
          in
          p
            (Printf.sprintf
               "equal-stride pair 2*(o1-1)+1 = 2*(o2-1)+3 (%s) with o1>=3 closes to o1=3, o2=2"
               orient)
            ok_o1_min;
          let o1 = Row.get_var ~name:"o1" () and o2 = Row.get_var ~name:"o2" () in
          let w1 = win ~stride:2 ~kernel:(dim 1) (Var o1)
          and w2 = win ~stride:2 ~kernel:(dim 3) (Var o2) in
          let pair = if flip then eq w2 w1 else eq w1 w2 in
          let ok_o2_min =
            match run_all [ pair; at_least (Var o2) 3; closer o1; closer o2 ] with
            | Ok env ->
                Option.equal Int.equal (Row.get_dim_val env o1) (Some 4)
                && Option.equal Int.equal (Row.get_dim_val env o2) (Some 3)
            | Error _ -> false
          in
          p
            (Printf.sprintf
               "equal-stride pair 2*(o1-1)+1 = 2*(o2-1)+3 (%s) with o2>=3 closes to o1=4, o2=3"
               orient)
            ok_o2_min);

      List.iter [ false; true ] ~f:(fun flip ->
          let orient = if flip then "w2=w1" else "w1=w2" in
          let o1 = Row.get_var ~name:"o1" () and o2 = Row.get_var ~name:"o2" () in
          let w1 = win ~stride:4 ~kernel:(dim 2) (Var o1)
          and w2 = win ~stride:2 ~kernel:(dim 4) (Var o2) in
          let pair = if flip then eq w2 w1 else eq w1 w2 in
          let closed_unsized = run_all [ pair; closer o1; closer o2 ] in
          p
            (Printf.sprintf
               "unequal pair 4*(o1-1)+2 = 2*(o2-1)+4 (%s) unsized closing refuses naming both \
                windows and widths"
               orient)
            (is_refused
               ~needles:
                 [
                   "conv(4*o1+2)"; "conv(2*o2+4)"; "The widths both fit are 6 and every 4 after it.";
                 ]
               closed_unsized);
          let o1 = Row.get_var ~name:"o1" () and o2 = Row.get_var ~name:"o2" () in
          let w1 = win ~stride:4 ~kernel:(dim 2) (Var o1)
          and w2 = win ~stride:2 ~kernel:(dim 4) (Var o2) in
          let pair = if flip then eq w2 w1 else eq w1 w2 in
          let solved_2 = run_all [ pair; eq (Var o1) (dim 2) ] in
          let ok =
            match solved_2 with
            | Ok env ->
                Option.equal Int.equal (Row.get_dim_val env o1) (Some 2)
                && Option.equal Int.equal (Row.get_dim_val env o2) (Some 2)
            | Error _ -> false
          in
          p
            (Printf.sprintf "unequal pair 4*(o1-1)+2 = 2*(o2-1)+4 (%s) with o1=2 solves to o2=2"
               orient)
            ok;
          (* Use-site GLB and At_least_dim on target output o2 are preserved across deferral. *)
          let o1 = Row.get_var ~name:"o1" () and o2 = Row.get_var ~name:"o2" () in
          let w1 = win ~stride:4 ~kernel:(dim 2) (Var o1)
          and w2 = win ~stride:2 ~kernel:(dim 4) (Var o2) in
          let pair = if flip then eq w2 w1 else eq w1 w2 in
          let ok_glb =
            match run_all [ pair; ineq (dim 2) (Var o2); closer o1; closer o2 ] with
            | Ok env ->
                Option.equal Int.equal (Row.get_dim_val env o1) (Some 2)
                && Option.equal Int.equal (Row.get_dim_val env o2) (Some 2)
            | Error _ -> false
          in
          p
            (Printf.sprintf
               "unequal pair 4*(o1-1)+2 = 2*(o2-1)+4 (%s) with 2<=o2 solves to o1=2, o2=2" orient)
            ok_glb;
          List.iter
            [ (2, 2, 2); (3, 3, 4) ]
            ~f:(fun (o2_min, exp_o1, exp_o2) ->
              let o1 = Row.get_var ~name:"o1" () and o2 = Row.get_var ~name:"o2" () in
              let w1 = win ~stride:4 ~kernel:(dim 2) (Var o1)
              and w2 = win ~stride:2 ~kernel:(dim 4) (Var o2) in
              let pair = if flip then eq w2 w1 else eq w1 w2 in
              let ok_min =
                match run_all [ pair; at_least (Var o2) o2_min; closer o1; closer o2 ] with
                | Ok env ->
                    Option.equal Int.equal (Row.get_dim_val env o1) (Some exp_o1)
                    && Option.equal Int.equal (Row.get_dim_val env o2) (Some exp_o2)
                | Error _ -> false
              in
              p
                (Printf.sprintf
                   "unequal pair 4*(o1-1)+2 = 2*(o2-1)+4 (%s) with o2>=%d closes to o1=%d, o2=%d"
                   orient o2_min exp_o1 exp_o2)
                ok_min);
          (* Composed dividing-stride pair: 4*(2*x-1)+2 = 2*(o-1)+4 closes x=1, o=2 unbounded, and
             x=2, o=6 with o>=4. *)
          let x = Row.get_var ~name:"x" () and o = Row.get_var ~name:"o" () in
          let strided_x = Row.Affine { stride = 2; over = Var x; conv = None; stride_offset = 0 } in
          let w1 = win ~stride:4 ~kernel:(dim 2) strided_x
          and w2 = win ~stride:2 ~kernel:(dim 4) (Var o) in
          let pair = if flip then eq w2 w1 else eq w1 w2 in
          let composed = run_all [ pair; closer x; closer o ] in
          let ok_composed =
            match composed with
            | Ok env ->
                Option.equal Int.equal (Row.get_dim_val env x) (Some 1)
                && Option.equal Int.equal (Row.get_dim_val env o) (Some 2)
            | Error _ -> false
          in
          p
            (Printf.sprintf "composed unequal pair 4*(2*x-1)+2 = 2*(o-1)+4 (%s) closes to x=1, o=2"
               orient)
            ok_composed;
          let x = Row.get_var ~name:"x" () and o = Row.get_var ~name:"o" () in
          let strided_x = Row.Affine { stride = 2; over = Var x; conv = None; stride_offset = 0 } in
          let w1 = win ~stride:4 ~kernel:(dim 2) strided_x
          and w2 = win ~stride:2 ~kernel:(dim 4) (Var o) in
          let pair = if flip then eq w2 w1 else eq w1 w2 in
          let composed_min = run_all [ pair; at_least (Var o) 4; closer x; closer o ] in
          let ok_composed_min =
            match composed_min with
            | Ok env ->
                Option.equal Int.equal (Row.get_dim_val env x) (Some 2)
                && Option.equal Int.equal (Row.get_dim_val env o) (Some 6)
            | Error _ -> false
          in
          p
            (Printf.sprintf
               "composed unequal pair 4*(2*x-1)+2 = 2*(o-1)+4 (%s) with o>=4 closes to x=2, o=6"
               orient)
            ok_composed_min);

      (* Pre-shortcut valid-window kernel checks: concrete and open kernels in broadcast-top
         Dim_ineq, reflexive Dim_ineq, reflexive Row_eq, Shape_row, and Dim_constr must refuse in
         both arrival orders (including through variable aliasing), while an unconstrained open
         kernel still closes to 1_(bcast_if_1). *)
      List.iter [ false; true ] ~f:(fun rev ->
          let ord = if rev then "solution first" else "window first" in
          let o = Row.get_var ~name:"o" () in
          let cs =
            [ ineq (win ~kernel:(dim 0) (Var o)) (Row.get_bcast_dim ~d:1 ()); eq (Var o) (dim 4) ]
          in
          let cs = if rev then List.rev cs else cs in
          p
            (Printf.sprintf "Dim_ineq (o<+0 <= 1_bcast) with o=4 (%s) refused" ord)
            (is_refused ~needles:[ "kernel size at least 1" ] (run_all cs));

          let row_of d =
            Row.{ beg_dims = []; dims = [ d ]; bcast = Broadcastable; prov = empty_provenance }
          in
          List.iter
            [
              ("Dim_ineq against 1_bcast", fun w -> ineq w (Row.get_bcast_dim ~d:1 ()));
              ("reflexive Dim_ineq", fun w -> ineq w w);
              ("reflexive Row_eq", fun w -> Row.Row_eq { r1 = row_of w; r2 = row_of w; origin });
              ("Shape_row", fun w -> closer_dims [ w ]);
              ("Dim_constr At_least_dim 1", fun w -> at_least w 1);
            ]
            ~f:(fun (site, mk_c) ->
              let k = Row.get_var ~name:"k" () in
              let w = win ~kernel:(Var k) (dim 4) in
              let cs = [ mk_c w; eq (Var k) (dim (-1)) ] in
              let cs = if rev then List.rev cs else cs in
              p
                (Printf.sprintf "%s with open k then k=-1 (%s) refused" site ord)
                (is_refused
                   ~needles:[ "conv(4+k)"; "kernel size at least 1"; "got -1" ]
                   (run_all cs));
              let k = Row.get_var ~name:"k" () in
              let w = win ~kernel:(Var k) (dim 4) in
              let cs = [ mk_c w; eq (Var k) (dim 0) ] in
              let cs = if rev then List.rev cs else cs in
              p
                (Printf.sprintf "%s with emptiable open k then k=0 (%s) refused" site ord)
                (is_refused
                   ~needles:[ "conv(4+k)"; "kernel size at least 1"; "got 0" ]
                   (run_all ~init_env:(emptiable_env k) cs)));

          (* Variable aliasing: window registered under k, k = k2, then k2 = -1. *)
          let k = Row.get_var ~name:"k" () and k2 = Row.get_var ~name:"k2" () in
          let w = win ~kernel:(Var k) (dim 4) in
          let cs_alias =
            if rev then
              [ eq (Var k2) (dim (-1)); eq (Var k) (Var k2); ineq w (Row.get_bcast_dim ~d:1 ()) ]
            else [ ineq w (Row.get_bcast_dim ~d:1 ()); eq (Var k) (Var k2); eq (Var k2) (dim (-1)) ]
          in
          p
            (Printf.sprintf "Dim_ineq (4<+k <= 1_bcast), k=k2, k2=-1 (%s) refused" ord)
            (is_refused ~needles:[ "kernel size at least 1"; "got -1" ] (run_all cs_alias)));

      (* Concrete zero kernel inside reflexive Row_eq and Shape_row refused immediately. *)
      let w0 = win ~kernel:(dim 0) (dim 4) in
      let r0 =
        Row.{ beg_dims = []; dims = [ w0 ]; bcast = Broadcastable; prov = empty_provenance }
      in
      p "reflexive Row_eq with concrete 0 kernel refused"
        (is_refused
           ~needles:[ "kernel size at least 1"; "got 0" ]
           (run_all [ Row.Row_eq { r1 = r0; r2 = r0; origin } ]));
      p "Shape_row with concrete 0 kernel refused"
        (is_refused ~needles:[ "kernel size at least 1"; "got 0" ] (run_all [ closer_dims [ w0 ] ]));

      (* Open valid-window kernel with no size constraint still closes to 1_(bcast_if_1). *)
      let k = Row.get_var ~name:"k" () in
      let ok_open_bcast =
        match run_all [ closer_dims [ win ~kernel:(Var k) (dim 4) ] ] with
        | Ok env -> (
            match Row.get_dim_from_env env k with
            | Some (Row.Dim { d = 1; basis; _ }) -> String.equal basis Row.bcast_if_1
            | _ -> false)
        | Error _ -> false
      in
      p "unconstrained open valid-window kernel still closes to 1_(bcast_if_1)" ok_open_bcast;

      (* Retaining At_least_dim while a valid-window kernel is unresolved (Codex P2). *)
      List.iter [ false; true ] ~f:(fun rev ->
          let ord = if rev then "k-eq first" else "constr first" in
          let k = Row.get_var ~name:"k" () in
          let cs_fail = [ at_least (win ~kernel:(Var k) (dim 1)) 10; eq (Var k) (dim 1) ] in
          let cs_fail = if rev then List.rev cs_fail else cs_fail in
          p
            (Printf.sprintf "At_least_dim 10 on 1<+k then k=1 (%s) refused" ord)
            (is_refused
               ~needles:[ "At_least_dim constraint failed, expected 10" ]
               (run_all cs_fail));
          let k = Row.get_var ~name:"k" () in
          let cs_ok = [ at_least (win ~kernel:(Var k) (dim 1)) 10; eq (Var k) (dim 10) ] in
          let cs_ok = if rev then List.rev cs_ok else cs_ok in
          p
            (Printf.sprintf "At_least_dim 10 on 1<+k then k=10 (%s) accepted" ord)
            (Result.is_ok (run_all cs_ok));
          let o = Row.get_var ~name:"o" () and k = Row.get_var ~name:"k" () in
          let cs_prop =
            if rev then [ eq (Var k) (dim 3); at_least (win ~kernel:(Var k) (Var o)) 10; closer o ]
            else [ at_least (win ~kernel:(Var k) (Var o)) 10; eq (Var k) (dim 3); closer o ]
          in
          let ok_prop =
            match run_all cs_prop with
            | Ok env -> Option.equal Int.equal (Row.get_dim_val env o) (Some 8)
            | Error _ -> false
          in
          p (Printf.sprintf "At_least_dim 10 on o<+k then k=3 (%s) closes o=8" ord) ok_prop))

(* --- 6. Out-of-boundary control: plain non-window 0-extent axis stays accepted --- *)
let () =
  Verdict.case "out-of-boundary control: plain non-window 0-extent axis unchanged" (fun () ->
      match
        infer_with_phase (fun () ->
            let z = NTDSL.term ~fetch_op:(Constant 0.) ~output_dims:[ 0 ] () in
            NTDSL.einsum1 "a => a" z ())
      with
      | Ok (_, ds) -> p "plain a => a on [0] still solves to [0]" (List.equal Int.equal ds [ 0 ])
      | Error (_, msg) ->
          Stdio.eprintf "(not part of the golden) plain a => a refused: %s\n%!" msg;
          p "plain a => a on [0] still solves to [0]" false)
