(* gh-ocannl-2914, gh-ocannl-2950: valid-window kernel size check in [Row]'s solver and at
   projection derivation.

   One shared rule ([check_valid_window_kernel_size]) enforces [kernel_size >= 1] for valid
   ([use_padding = false]) convolution windows across forward evaluation ([s_dim_one], [unify_dim]'s
   solved/pair/open-window arms, [solve_row_ineq]'s [join_dim]) and kernel inversion
   ([kernel_size_of_span]), refusing size-0 and negative kernels during shape inference uniformly
   across axis orders and bases before projection derivation. Projection derivation ([to_proj] in
   [Row_proj.get_proj_equations] and [dim_to_proj] in [Row_proj.get_dim_index]) retains the same
   check as a backstop for direct projection API calls.

   Every executed positive case uses a discriminating producer varying with every symbol (plus the
   issue's all-ones control on [[5; 7]]) and explicit [Context.cpu ()]. *)

open Base
open Ocannl
open Operation.DSL_modules
open Verdict.Claims

let dims t = Array.to_list (Ir.Tnode.dims_array t.Tensor.value)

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

let run_exec build =
  Tensor.unsafe_reinitialize ();
  try Ok (values (build ()))
  with Row.Shape_error (msg, trace) -> Error (Shape.error_to_string_hum msg trace)

let run_shape_only build =
  Tensor.unsafe_reinitialize ();
  try Ok (dims (build ()))
  with Row.Shape_error (msg, trace) -> Error (Shape.error_to_string_hum msg trace)

let has_all msg needles =
  (not (List.is_empty needles))
  && List.for_all needles ~f:(fun sub -> String.is_substring msg ~substring:sub)

let claim_refused ?forbid ?(claim = "refused naming window, axis and extents") ~needles label =
  function
  | Ok vals ->
      Stdio.eprintf "(not part of the golden) %s UNEXPECTEDLY SUCCEEDED: [%s]\n%!" label
        (String.concat ~sep:" " (Array.to_list (Array.map vals ~f:(Printf.sprintf "%.4g"))));
      p (label ^ ": refused") false
  | Error msg ->
      Stdio.eprintf "(not part of the golden) %s: %s\n%!" label msg;
      let no_forbidden =
        Option.value_map forbid ~default:true ~f:(fun sub ->
            not (String.is_substring msg ~substring:sub))
      in
      p (label ^ ": " ^ claim) (has_all msg needles && no_forbidden)

(* --- 1. The issue's three rows + kernel=1 neighbour, both axis orders --- *)
let () =
  Verdict.case "issue rows [5;7], [5;4], [5;3] and k=1 neighbour [5;5] in both axis orders"
    (fun () ->
      (* Control: all-ones [5; 7] computes five 3s. *)
      (match
         run_exec (fun () ->
             let x =
               Tensor.ndarray ~grad_spec:Tensor.Prohibit_grad (Array.create ~len:35 1.)
                 ~batch_dims:[] ~input_dims:[] ~output_dims:[ 5; 7 ] ()
             in
             NTDSL.einsum1 "i, i<+k => i" x ())
       with
      | Ok vals ->
          pf_close "all-ones 5x7 computes [3;3;3;3;3]" vals [| 3.; 3.; 3.; 3.; 3. |] ~tol:(fun _ ->
              0.)
      | Error msg ->
          Stdio.eprintf "(not part of the golden) all-ones 5x7 refused: %s\n%!" msg;
          p "all-ones 5x7 succeeds" false);

      List.iter
        [ ("i, i<+k => i", false); ("i<+k, i => i", true) ]
        ~f:(fun (spec, transposed) ->
          (* Positive discriminating control: [5; 7] -> k = 3. *)
          (match
             run_exec (fun () ->
                 let x = make_2d ~transposed ~n:5 ~m:7 disc2 in
                 NTDSL.einsum1 spec x ())
           with
          | Ok vals ->
              pf_close "%s on 5x7 (k=3): exact discriminating sums" spec vals
                (expected_2d ~stride:1 ~dilation:1 ~n:5 ~k_dim:3 disc2) ~tol:(fun _ -> 0.)
          | Error msg ->
              Stdio.eprintf "(not part of the golden) %s 5x7 refused: %s\n%!" spec msg;
              p (spec ^ " on 5x7 succeeds") false);

          (* Neighbour with kernel of exactly 1: [5; 5] -> k = 1. *)
          (match
             run_exec (fun () ->
                 let x = make_2d ~transposed ~n:5 ~m:5 disc2 in
                 NTDSL.einsum1 spec x ())
           with
          | Ok vals ->
              pf_close "%s on 5x5 (k=1 neighbour): exact diagonal values" spec vals
                (expected_2d ~stride:1 ~dilation:1 ~n:5 ~k_dim:1 disc2) ~tol:(fun _ -> 0.)
          | Error msg ->
              Stdio.eprintf "(not part of the golden) %s 5x5 refused: %s\n%!" spec msg;
              p (spec ^ " on 5x5 succeeds") false);

          (* Issue row 2: all-ones [5; 4] -> k = 0 (without check computes [1;1;1;1;0]). *)
          claim_refused
            ~needles:
              [
                "valid window conv(5+k)";
                "kernel size at least 1, got 0";
                "kernel axis k";
                "output extent 5";
                "input extent 4";
              ]
            (spec ^ " on all-ones 5x4 (k=0)")
            (run_exec (fun () ->
                 let x = make_2d ~transposed ~n:5 ~m:4 (fun _ _ -> 1.) in
                 NTDSL.einsum1 spec x ()));

          (* Issue row 2 with discriminating producer: [5; 4] -> k = 0. *)
          claim_refused
            ~needles:
              [
                "valid window conv(5+k)";
                "kernel size at least 1, got 0";
                "kernel axis k";
                "output extent 5";
                "input extent 4";
              ]
            (spec ^ " on discriminating 5x4 (k=0)")
            (run_exec (fun () ->
                 let x = make_2d ~transposed ~n:5 ~m:4 disc2 in
                 NTDSL.einsum1 spec x ()));

          (* Issue row 3: [5; 3] -> k = -1 (without check fails as "unknown projection"). *)
          claim_refused ~forbid:"unknown projection"
            ~needles:
              [
                "valid window conv(5+k)";
                "kernel size at least 1, got -1";
                "kernel axis k";
                "output extent 5";
                "input extent 3";
              ]
            (spec ^ " on 5x3 (k=-1)")
            (run_exec (fun () ->
                 let x = make_2d ~transposed ~n:5 ~m:3 disc2 in
                 NTDSL.einsum1 spec x ()))))

(* --- 2. Dilated and strided windows (both axis orders, k=1 neighbours, non-divisible control)
   --- *)
let () =
  Verdict.case "dilated and strided valid windows in both axis orders" (fun () ->
      List.iter
        [ ("i, i<+2*k => i", false); ("i<+2*k, i => i", true) ]
        ~f:(fun (spec, transposed) ->
          (* Positive control: output 5, dilation 2, input 7 -> k = 2. *)
          (match
             run_exec (fun () ->
                 let x = make_2d ~transposed ~n:5 ~m:7 disc2 in
                 NTDSL.einsum1 spec x ())
           with
          | Ok vals ->
              pf_close "%s on 5x7 (k=2): exact dilated sums" spec vals
                (expected_2d ~stride:1 ~dilation:2 ~n:5 ~k_dim:2 disc2) ~tol:(fun _ -> 0.)
          | Error msg ->
              Stdio.eprintf "(not part of the golden) %s 5x7 refused: %s\n%!" spec msg;
              p (spec ^ " on 5x7 succeeds") false);

          (* Neighbour with kernel of exactly 1 at dilation 2: [5; 5] -> k = 1. *)
          (match
             run_exec (fun () ->
                 let x = make_2d ~transposed ~n:5 ~m:5 disc2 in
                 NTDSL.einsum1 spec x ())
           with
          | Ok vals ->
              pf_close "%s on 5x5 (k=1 neighbour): exact diagonal values" spec vals
                (expected_2d ~stride:1 ~dilation:2 ~n:5 ~k_dim:1 disc2) ~tol:(fun _ -> 0.)
          | Error msg ->
              Stdio.eprintf "(not part of the golden) %s 5x5 refused: %s\n%!" spec msg;
              p (spec ^ " on 5x5 succeeds") false);

          (* Output 5, dilation 2: input 3 -> k = 0, input 1 -> k = -1. *)
          claim_refused
            ~needles:
              [
                "valid window conv(5+2*k)";
                "kernel size at least 1, got 0";
                "kernel axis k";
                "output extent 5";
                "input extent 3";
                "dilation 2";
              ]
            (spec ^ " on 5x3 (dilated k=0)")
            (run_exec (fun () ->
                 let x = make_2d ~transposed ~n:5 ~m:3 disc2 in
                 NTDSL.einsum1 spec x ()));

          claim_refused ~forbid:"unknown projection"
            ~needles:
              [
                "valid window conv(5+2*k)";
                "kernel size at least 1, got -1";
                "kernel axis k";
                "output extent 5";
                "input extent 1";
                "dilation 2";
              ]
            (spec ^ " on 5x1 (dilated k=-1)")
            (run_exec (fun () ->
                 let x = make_2d ~transposed ~n:5 ~m:1 disc2 in
                 NTDSL.einsum1 spec x ()));

          (* Positive non-integral span 2 at dilation 2 keeps existing divisibility refusal. *)
          claim_refused ~claim:"refused as non-integral kernel span"
            ~needles:[ "cannot infer kernel dimension" ]
            (spec ^ " on 5x6 (positive non-integral span)")
            (run_exec (fun () ->
                 let x = make_2d ~transposed ~n:5 ~m:6 disc2 in
                 NTDSL.einsum1 spec x ())));

      List.iter
        [ ("i, 2*i<+k => i", false); ("2*i<+k, i => i", true) ]
        ~f:(fun (spec, transposed) ->
          (match
             run_exec (fun () ->
                 let x = make_2d ~transposed ~n:4 ~m:9 disc2 in
                 NTDSL.einsum1 spec x ())
           with
          | Ok vals ->
              pf_close "%s on 4x9 (stride 2, k=3): exact discriminating sums" spec vals
                (expected_2d ~stride:2 ~dilation:1 ~n:4 ~k_dim:3 disc2) ~tol:(fun _ -> 0.)
          | Error msg ->
              Stdio.eprintf "(not part of the golden) %s 4x9 refused: %s\n%!" spec msg;
              p (spec ^ " on 4x9 succeeds") false);

          (* Neighbour with kernel of exactly 1 at stride 2: [4; 7] -> k = 1. *)
          (match
             run_exec (fun () ->
                 let x = make_2d ~transposed ~n:4 ~m:7 disc2 in
                 NTDSL.einsum1 spec x ())
           with
          | Ok vals ->
              pf_close "%s on 4x7 (stride 2, k=1 neighbour): exact strided values" spec vals
                (expected_2d ~stride:2 ~dilation:1 ~n:4 ~k_dim:1 disc2) ~tol:(fun _ -> 0.)
          | Error msg ->
              Stdio.eprintf "(not part of the golden) %s 4x7 refused: %s\n%!" spec msg;
              p (spec ^ " on 4x7 succeeds") false);

          claim_refused
            ~needles:
              [
                "valid window conv(2*4+k)";
                "kernel size at least 1, got 0";
                "kernel axis k";
                "output extent 4";
                "input extent 6";
                "stride 2";
              ]
            (spec ^ " on 4x6 (stride 2, k=0)")
            (run_exec (fun () ->
                 let x = make_2d ~transposed ~n:4 ~m:6 disc2 in
                 NTDSL.einsum1 spec x ()))))

(* --- 3. Literal zero-extent kernel axes in both orders + positive 3-axis controls --- *)
let () =
  Verdict.case "literal zero-extent kernel axes refused uniformly across axis orders" (fun () ->
      (* The four permutations from lukstafi/ocannl-staging#2772 plus k-first and window-first.
         Inverse-order permutations refuse with the still-open kernel variable [k]; forward-order
         permutations substitute [k := 0] first and refuse with [0]. *)
      List.iter
        [
          ("i, i<+k, k => i on [4;3;0]", "i, i<+k, k => i", [ 4; 3; 0 ], "conv(4+k)", "k", 3, []);
          ("i, k, i<+k => i on [4;0;3]", "i, k, i<+k => i", [ 4; 0; 3 ], "conv(4+0)", "0", 3, []);
          ("k, i, i<+k => i on [0;4;3]", "k, i, i<+k => i", [ 0; 4; 3 ], "conv(4+0)", "0", 3, []);
          ("i<+k, i, k => i on [3;4;0]", "i<+k, i, k => i", [ 3; 4; 0 ], "conv(4+0)", "0", 3, []);
          ("i<+k, k, i => i on [3;0;4]", "i<+k, k, i => i", [ 3; 0; 4 ], "conv(4+0)", "0", 3, []);
          ( "i, i<+2*k, k => i on [4;2;0]",
            "i, i<+2*k, k => i",
            [ 4; 2; 0 ],
            "conv(4+2*k)",
            "k",
            2,
            [ "dilation 2" ] );
          ( "i, k, i<+2*k => i on [4;0;2]",
            "i, k, i<+2*k => i",
            [ 4; 0; 2 ],
            "conv(4+2*0)",
            "0",
            2,
            [ "dilation 2" ] );
          ( "k, i, i<+2*k => i on [0;4;2]",
            "k, i, i<+2*k => i",
            [ 0; 4; 2 ],
            "conv(4+2*0)",
            "0",
            2,
            [ "dilation 2" ] );
          ( "i<+2*k, i, k => i on [2;4;0]",
            "i<+2*k, i, k => i",
            [ 2; 4; 0 ],
            "conv(4+2*0)",
            "0",
            2,
            [ "dilation 2" ] );
        ]
        ~f:(fun (label, spec, output_dims, win_str, axis_str, in_d, extra_needles) ->
          claim_refused
            ~needles:
              ([
                 "valid window " ^ win_str;
                 "kernel size at least 1, got 0";
                 "kernel axis " ^ axis_str;
                 "output extent 4";
                 Printf.sprintf "input extent %d" in_d;
               ]
              @ extra_needles)
            label
            (run_exec (fun () ->
                 let t =
                   NTDSL.term ~label:[ "x" ] ~batch_dims:[] ~input_dims:[] ~output_dims
                     ~fetch_op:(Constant 1.) ()
                 in
                 NTDSL.einsum1 spec t ())));

      (* Binary einsum with literal [0] kernel in both operand orders, plus result-side window. When
         w:[0] arrives first, Row's entry / stored-binding validator refuses conv(i+0) immediately
         before i is sized to 4. *)
      List.iter
        [
          ("binary i, i<+k; k => i with w:[0]", "i, i<+k; k => i", false, "conv(4+k)", "k");
          ("binary k; i, i<+k => i with w:[0]", "k; i, i<+k => i", true, "conv(i+0)", "0");
          ("binary result-side i; k => i<+k with w:[0]", "i; k => i<+k", false, "conv(4+0)", "0");
          ("binary result-side k; i => i<+k with w:[0]", "k; i => i<+k", true, "conv(i+0)", "0");
        ]
        ~f:(fun (label, spec, w_first, win_str, axis_str) ->
          let extent_needles = if w_first then [] else [ "output extent 4"; "input extent 3" ] in
          claim_refused
            ~needles:
              ([
                 "valid window " ^ win_str;
                 "kernel size at least 1, got 0";
                 "kernel axis " ^ axis_str;
               ]
              @ extent_needles)
            label
            (run_exec (fun () ->
                 let x =
                   if String.is_substring spec ~substring:"=> i<+k" then
                     Tensor.ndarray ~grad_spec:Tensor.Prohibit_grad
                       (Array.init 4 ~f:(fun i -> Float.of_int (i + 1)))
                       ~batch_dims:[] ~input_dims:[] ~output_dims:[ 4 ] ()
                   else make_2d ~transposed:false ~n:4 ~m:3 disc2
                 and w =
                   NTDSL.term ~label:[ "w" ] ~batch_dims:[] ~input_dims:[] ~output_dims:[ 0 ]
                     ~fetch_op:(Constant 1.) ()
                 in
                 if w_first then NTDSL.einsum spec w x () else NTDSL.einsum spec x w ())));

      (* Positive 3-axis controls in multiple axis orders, including k=1 neighbours. *)
      List.iter
        [
          ("i, i<+k, k => i on [4;6;3]", "i, i<+k, k => i", `I_W_K, 1, 6, 3);
          ("i, k, i<+k => i on [4;3;6]", "i, k, i<+k => i", `I_K_W, 1, 6, 3);
          ("k, i, i<+k => i on [3;4;6]", "k, i, i<+k => i", `K_I_W, 1, 6, 3);
          ("i, i<+k, k => i on [4;4;1] (k=1)", "i, i<+k, k => i", `I_W_K, 1, 4, 1);
          ("i, k, i<+k => i on [4;1;4] (k=1)", "i, k, i<+k => i", `I_K_W, 1, 4, 1);
          ("i, i<+2*k, k => i on [4;8;3]", "i, i<+2*k, k => i", `I_W_K, 2, 8, 3);
          ("i, k, i<+2*k => i on [4;3;8]", "i, k, i<+2*k => i", `I_K_W, 2, 8, 3);
          ("i, i<+2*k, k => i on [4;4;1] (k=1)", "i, i<+2*k, k => i", `I_W_K, 2, 4, 1);
        ]
        ~f:(fun (label, spec, order, dilation, m, k_dim) ->
          match
            run_exec (fun () ->
                let t = make_3d ~order ~n:4 ~m ~k_dim disc3 in
                NTDSL.einsum1 spec t ())
          with
          | Ok vals ->
              pf_close "%s: exact discriminating sums" label vals
                (expected_3d ~stride:1 ~dilation ~n:4 ~k_dim disc3) ~tol:(fun _ -> 0.)
          | Error msg ->
              Stdio.eprintf "(not part of the golden) %s refused: %s\n%!" label msg;
              p (label ^ " succeeds") false))

(* --- 4. Captured sizes via Shape.set_dim (before and after registration) --- *)
let () =
  Verdict.case "Shape.set_dim on valid-window kernels (before and after registration)" (fun () ->
      List.iter
        [ ("before registration", true); ("after registration", false) ]
        ~f:(fun (ord, set_before) ->
          (* On [4; 3], set_dim k=0 used to compute [1;1;1;0] in both orders. *)
          claim_refused
            ~needles:
              [
                "valid window conv(4+k)";
                "kernel size at least 1, got 0";
                "kernel axis k";
                "output extent 4";
                "input extent 3";
              ]
            (Printf.sprintf "i, i<+k => i on [4;3], set_dim k=0 (%s)" ord)
            (run_exec (fun () ->
                 let k = Shape.get_variable_ref "k" in
                 if set_before then Shape.set_dim k 0;
                 let x = make_2d ~transposed:false ~n:4 ~m:3 disc2 in
                 let y = NTDSL.einsum1 ~capture_dims:[ k ] "i, i<+k => i" x () in
                 if not set_before then Shape.set_dim k 0;
                 y));

          (* Open output i<+k => i on [7]: k=0 hits stated-zero; k=-1 refuses in Row's
             reverse-for-output arm before fabricating an output extent. *)
          List.iter
            [
              (0, None, "refused by stated-zero check", [ ":k"; "is sized 0" ]);
              ( -1,
                Some "output extent 9",
                "refused naming window, axis and input extent",
                [
                  "valid window conv(i+-1)";
                  "kernel size at least 1, got -1";
                  "kernel axis -1";
                  "input extent 7";
                ] );
            ]
            ~f:(fun (k_val, forbid, claim, needles) ->
              let forbid_opt = match forbid with Some f -> f | None -> "unknown projection" in
              claim_refused ~forbid:forbid_opt ~claim ~needles
                (Printf.sprintf "i<+k => i on [7], set_dim k=%d (%s)" k_val ord)
                (run_exec (fun () ->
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
              match
                run_exec (fun () ->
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
              with
              | Ok vals -> pf_close "%s: exact sums" label vals expected ~tol:(fun _ -> 0.)
              | Error msg ->
                  Stdio.eprintf "(not part of the golden) %s refused: %s\n%!" label msg;
                  p (label ^ " succeeds") false)))

(* --- 4b. Shape-only (pre-lowering) refusal across axis orders and default/rgb bases
   (gh-ocannl-2950) --- *)
let () =
  let claim_shape_refused ?forbid ~needles label outcome =
    match outcome with
    | Ok ds ->
        Stdio.eprintf "(not part of the golden) %s UNEXPECTEDLY SOLVED: [%s]\n%!" label
          (String.concat ~sep:"; " (List.map ds ~f:Int.to_string));
        p (label ^ ": refused before lowering") false
    | Error msg ->
        Stdio.eprintf "(not part of the golden) %s: %s\n%!" label msg;
        let forbidden_absent =
          match forbid with
          | None -> true
          | Some sub -> not (String.is_substring msg ~substring:sub)
        in
        p (label ^ ": refused before lowering") (has_all msg needles && forbidden_absent)
  in
  let term_with_basis ~basis ds =
    match basis with
    | None ->
        NTDSL.term ~label:[ "x" ] ~batch_dims:[] ~input_dims:[] ~output_dims:ds
          ~fetch_op:(Constant 1.) ()
    | Some b ->
        NTDSL.term ~label:[ "x" ] ~batch_dims:[] ~input_dims:[]
          ~output_axes:(List.map ds ~f:(fun d -> (b, d)))
          ~fetch_op:(Constant 1.) ()
  in
  Verdict.case "shape-only (pre-lowering) refusal across axis orders and default/rgb bases"
    (fun () ->
      List.iter
        [ ("default", None); ("rgb", Some "rgb") ]
        ~f:(fun (bname, basis) ->
          (* Inversion in both axis orders: [5; 4] -> k = 0, [5; 3] -> k = -1. *)
          List.iter
            [ ("i, i<+k => i", false); ("i<+k, i => i", true) ]
            ~f:(fun (spec, transposed) ->
              List.iter
                [ (4, 0); (3, -1) ]
                ~f:(fun (in_d, k_got) ->
                  let ds = if transposed then [ in_d; 5 ] else [ 5; in_d ] in
                  claim_shape_refused
                    ~needles:
                      [
                        Printf.sprintf "kernel size at least 1, got %d" k_got;
                        "kernel axis k";
                        "output extent 5";
                        Printf.sprintf "input extent %d" in_d;
                      ]
                    (Printf.sprintf "shape-only %s %s on [%d;%d] (k=%d)" bname spec (List.hd_exn ds)
                       (List.last_exn ds) k_got)
                    (run_shape_only (fun () ->
                         let x = term_with_basis ~basis ds in
                         NTDSL.einsum1 spec x ()))));

          (* Literal zero-kernel vs kernel inversion in both axis orders (dense and dilated). *)
          List.iter
            [
              ("i, i<+k, k => i", [ 4; 3; 0 ], "k", 3, []);
              ("i, k, i<+k => i", [ 4; 0; 3 ], "0", 3, []);
              ("k, i, i<+k => i", [ 0; 4; 3 ], "0", 3, []);
              ("i, i<+2*k, k => i", [ 4; 2; 0 ], "k", 2, [ "dilation 2" ]);
              ("k, i, i<+2*k => i", [ 0; 4; 2 ], "0", 2, [ "dilation 2" ]);
            ]
            ~f:(fun (spec, ds, axis_str, in_d, extra) ->
              let axis_needles =
                match (basis, axis_str) with
                | Some b, "0" -> [ Printf.sprintf "kernel axis %s=0" b ]
                | _ -> [ "kernel axis " ^ axis_str ]
              in
              claim_shape_refused
                ~needles:
                  ([
                     "kernel size at least 1, got 0";
                     "output extent 4";
                     Printf.sprintf "input extent %d" in_d;
                   ]
                  @ axis_needles @ extra)
                (Printf.sprintf "shape-only %s %s" bname spec)
                (run_shape_only (fun () ->
                     let x = term_with_basis ~basis ds in
                     NTDSL.einsum1 spec x ())));

          (* Binary literal zero-kernel in both operand orders. *)
          List.iter
            [ ("i, i<+k; k => i", false, "k"); ("k; i, i<+k => i", true, "0") ]
            ~f:(fun (spec, w_first, axis_str) ->
              let axis_needles =
                match (basis, axis_str) with
                | Some b, "0" -> [ Printf.sprintf "kernel axis %s=0" b ]
                | _ -> [ "kernel axis " ^ axis_str ]
              in
              let extent_needles =
                if w_first then [] else [ "output extent 4"; "input extent 3" ]
              in
              claim_shape_refused
                ~needles:(("kernel size at least 1, got 0" :: extent_needles) @ axis_needles)
                (Printf.sprintf "shape-only %s binary %s with w:[0]" bname spec)
                (run_shape_only (fun () ->
                     let x = term_with_basis ~basis [ 4; 3 ] and w = term_with_basis ~basis [ 0 ] in
                     if w_first then NTDSL.einsum spec w x () else NTDSL.einsum spec x w ()))));

      (* Overflowing dilation: (k - 1) * dilation wraps to 0 at k = -3, dilation = 1 lsl (num_bits -
         2); identity detection checks k.d = 1 directly so Row refuses before solving i = 7. *)
      let overflow_dilation = 1 lsl (Int.num_bits - 2) in
      let overflow_spec = Printf.sprintf "i<+%d*k => i" overflow_dilation in
      List.iter
        [ ("before registration", true); ("after registration", false) ]
        ~f:(fun (ord, set_before) ->
          claim_shape_refused ~forbid:"output extent"
            ~needles:[ "kernel size at least 1, got -3"; "input extent 7"; "conflicting sizes:" ]
            (Printf.sprintf "shape-only overflowing dilation k=-3 (%s)" ord)
            (run_shape_only (fun () ->
                 let k = Shape.get_variable_ref "k" in
                 if set_before then Shape.set_dim k (-3);
                 let x = term_with_basis ~basis:None [ 7 ] in
                 let y = NTDSL.einsum1 ~capture_dims:[ k ] overflow_spec x () in
                 if not set_before then Shape.set_dim k (-3);
                 y))))

(* --- 5. Direct Row_proj.get_dim_index (dim_to_proj) path --- *)
let () =
  Verdict.case "Row_proj.get_dim_index refuses valid-window kernel < 1 directly" (fun () ->
      let proj_env = Row_proj.solve_proj_equations [] ~resolved_padding:[] in
      let check_direct ~kernel_size ~in_d =
        let win =
          Row.Affine
            {
              stride = 1;
              over = Row.get_default_dim ~d:5 ();
              conv =
                Some
                  {
                    dilation = 1;
                    kernel = Row.get_default_dim ~d:kernel_size ();
                    use_padding = false;
                  };
              stride_offset = 0;
            }
        in
        let outcome =
          try
            ignore (Row_proj.get_dim_index proj_env win : Ir.Indexing.axis_index);
            Ok ()
          with Row.Shape_error (msg, trace) -> Error (Shape.error_to_string_hum msg trace)
        in
        let needles =
          [
            "kernel size at least 1, got " ^ Int.to_string kernel_size;
            "output extent 5";
            "input extent " ^ Int.to_string in_d;
          ]
        in
        let ok = match outcome with Error msg -> has_all msg needles | Ok () -> false in
        p (Printf.sprintf "get_dim_index on 5<+%d refused naming extents" kernel_size) ok
      in
      check_direct ~kernel_size:0 ~in_d:4;
      check_direct ~kernel_size:(-1) ~in_d:3;
      (* Solved composite output (stride-2 over extent 5 => output extent 10, input extent 9) must
         report both extents through BOTH [get_proj_equations] ([to_proj]) and [get_dim_index]
         ([dim_to_proj]). *)
      let composite_over =
        Row.Affine
          { stride = 2; over = Row.get_default_dim ~d:5 (); conv = None; stride_offset = 0 }
      in
      let composite_win =
        Row.Affine
          {
            stride = 1;
            over = composite_over;
            conv = Some { dilation = 1; kernel = Row.get_default_dim ~d:0 (); use_padding = false };
            stride_offset = 0;
          }
      in
      let composite_needles =
        [ "kernel size at least 1, got 0"; "output extent 10"; "input extent 9" ]
      in
      let ok_to_proj =
        try
          ignore
            (Row_proj.get_proj_equations
               [ Row.Minted.Terminal_dim (false, composite_win, []) ]
               Row.dim_map_empty Row.empty_env
              : Row_proj.proj_equation list);
          false
        with Row.Shape_error (msg, trace) ->
          has_all (Shape.error_to_string_hum msg trace) composite_needles
      in
      p "get_proj_equations on (2*5)<+0 reports output extent 10 and input extent 9" ok_to_proj;
      let ok_dim_to_proj =
        try
          ignore (Row_proj.get_dim_index proj_env composite_win : Ir.Indexing.axis_index);
          false
        with Row.Shape_error (msg, trace) ->
          has_all (Shape.error_to_string_hum msg trace) composite_needles
      in
      p "get_dim_index on (2*5)<+0 reports output extent 10 and input extent 9" ok_dim_to_proj;
      (* Direct [Row_proj.get_dim_index] with a variable known only to [proj_env.v_env] refuses
         naming the window, kernel axis, and kernel size, and omits extents rather than
         reconstructing them from a projection. *)
      let fresh_dim d =
        let r =
          Row.fresh_row_proj
            {
              beg_dims = [];
              dims = [ Row.get_default_dim ~d () ];
              bcast = Broadcastable;
              prov = Row.empty_provenance;
            }
        in
        List.hd_exn r.dims
      in
      let check_var_proj_only label rhs =
        let y = Row.get_var ~name:"y" () in
        let eqs =
          Row_proj.get_proj_equations
            [ Row.Minted.Dim_eq { d1 = Var y; d2 = rhs; origin = [] } ]
            Row.dim_map_empty Row.empty_env
        in
        let penv = Row_proj.solve_proj_equations eqs ~resolved_padding:[] in
        let win_y =
          Row.Affine
            {
              stride = 1;
              over = Var y;
              conv =
                Some { dilation = 1; kernel = Row.get_default_dim ~d:0 (); use_padding = false };
              stride_offset = 0;
            }
        in
        let needles =
          [ "valid window conv(y+0)"; "kernel size at least 1, got 0"; "for kernel axis 0" ]
        in
        let ok =
          try
            ignore (Row_proj.get_dim_index penv win_y : Ir.Indexing.axis_index);
            false
          with Row.Shape_error (msg, trace) ->
            let full = Shape.error_to_string_hum msg trace in
            has_all full needles
            && (not (String.is_substring full ~substring:"output extent"))
            && not (String.is_substring full ~substring:"input extent")
        in
        p label ok
      in
      let x5 = fresh_dim 5 and d1 = fresh_dim 1 in
      check_var_proj_only
        "get_dim_index on y<+0 with y = 2*5 in v_env refuses without guessed extents"
        (Row.Affine { stride = 2; over = x5; conv = None; stride_offset = 0 });
      check_var_proj_only
        "get_dim_index on y<+0 with y = Concat [5; 1] in v_env refuses without guessed extents"
        (Row.Concat [ x5; d1 ]);
      (* Positive control: k = 1 neighbour succeeds. *)
      let o = Row.get_default_dim ~d:5 () in
      let o_row =
        Row.fresh_row_proj
          { beg_dims = []; dims = [ o ]; bcast = Broadcastable; prov = Row.empty_provenance }
      in
      let o_fresh = List.hd_exn o_row.dims in
      let eqs =
        Row_proj.get_proj_equations
          [ Row.Minted.Terminal_dim (false, o_fresh, []) ]
          Row.dim_map_empty Row.empty_env
      in
      let proj_env1 = Row_proj.solve_proj_equations eqs ~resolved_padding:[] in
      let win1 =
        Row.Affine
          {
            stride = 1;
            over = o_fresh;
            conv = Some { dilation = 1; kernel = Row.get_default_dim ~d:1 (); use_padding = false };
            stride_offset = 0;
          }
      in
      let ok1 =
        try
          ignore (Row_proj.get_dim_index proj_env1 win1 : Ir.Indexing.axis_index);
          true
        with Row.Shape_error _ -> false
      in
      p "get_dim_index on 5<+1 (k=1 neighbour) succeeds" ok1)

(* --- 6. Out-of-boundary control: plain non-window 0-extent axis stays accepted --- *)
let () =
  Verdict.case "out-of-boundary control: plain non-window 0-extent axis unchanged" (fun () ->
      Tensor.unsafe_reinitialize ();
      let z = NTDSL.term ~fetch_op:(Constant 0.) ~output_dims:[ 0 ] () in
      let y = NTDSL.einsum1 "a => a" z () in
      let ds = dims y in
      p "plain a => a on [0] still solves to [0]" (List.equal Int.equal ds [ 0 ]))
