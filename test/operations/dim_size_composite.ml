open Base
open Ocannl.Operation.DSL_modules
open Verdict.Claims

let origin : Row.constraint_origin list = []
let plain d = Row.get_default_dim ~d ()
let rgb d = Row.get_dim ~d ~basis:"rgb" ()
let xyz d = Row.get_dim ~d ~basis:"xyz" ()
let top_1 () = Row.get_dim ~d:1 ~basis:"bcast_if_1" ()
let empty_top () = Row.get_dim ~d:0 ~basis:"bcast_if_1" ()
let eq d1 d2 = Row.Dim_eq { d1; d2; origin }
let bound res_dim v = Row.Dim_ineq { res = res_dim; opnd = Row.Var v; from_ = Sexp.List []; origin }
let dim_size dim size = Row.Dim_size { dim; size; fallback = Row.Fallback_default; origin }
let stride_dim stride over = Row.Affine { stride; over; conv = None; stride_offset = 0 }

let valid_window ?(stride = 1) ?(dilation = 1) ~kernel over =
  Row.Affine
    { stride; over; conv = Some { dilation; kernel; use_padding = false }; stride_offset = 0 }

let run_incremental ?(env = Row.empty_env) batches =
  let pending, env =
    List.fold batches ~init:([], env) ~f:(fun (pending, env) batch ->
        Row.solve_inequalities ~stage:Row.Stage1 (pending @ batch) env)
  in
  let pending, env =
    List.fold [ Row.Stage2; Stage3; Stage4; Stage5 ] ~init:(pending, env)
      ~f:(fun (ineqs, env) stage -> Row.solve_inequalities ~stage ineqs env)
  in
  Row.solve_closing_stages ~stages:[ Stage6a; Stage6b; Stage7 ] pending env

let run_stages ineqs = run_incremental [ ineqs ]

let dim_str env v =
  match Row.get_dim_from_env env v with
  | Some (Row.Dim { d; basis; _ }) -> Printf.sprintf "%d_%s" d basis
  | Some other -> Row.dim_to_string Row.Axis_size other
  | None -> "<unsolved>"

let has_dim env v expected = String.equal (dim_str env v) expected
let no_pending = function [] -> true | _ :: _ -> false

let has_axis env axis expected =
  let tot = Row.get_var ~name:"tot" () in
  let pending, env' = Row.solve_inequalities ~stage:Row.Stage2 [ eq (Row.Var tot) axis ] env in
  no_pending pending && has_dim env' tot expected

let check_refused_with label ~substring ~match_dims ~expected_desc f =
  match f () with
  | () ->
      Stdio.eprintf "(not part of the golden) UNEXPECTEDLY ACCEPTED for %s\n%!" label;
      p label false
  | exception Row.Shape_error (msg, trace) ->
      let full = Shape.error_to_string_hum msg trace in
      let has_sub = String.is_substring msg ~substring && String.is_substring full ~substring in
      let matches = function Row.Dim_mismatch dims -> has_sub && match_dims dims | _ -> false in
      if not (List.exists trace ~f:matches) then
        Stdio.eprintf
          "(not part of the golden) unexpected refusal for %s: msg=%S expected=%s full=%s\n%!" label
          msg expected_desc full;
      p_exists label trace ~f:matches

let check_refused label ~substring ~dims f =
  check_refused_with label ~substring
    ~match_dims:(fun got -> List.equal Row.equal_dim got dims)
    ~expected_desc:(Sexp.to_string_hum (Sexp.List (List.map dims ~f:Row.sexp_of_dim)))
    f

(* --- 1. Master-solved regression pins --- *)
let () =
  Verdict.case "Master-solved regression pins" (fun () ->
      (* Size-1 window/stride settling with a 4_default bound -> 1_(bcast_if_1). *)
      let check_size1_top label var_name mk =
        let v = Row.get_var ~name:var_name () in
        let pending, env = run_stages [ bound (plain 4) v; mk (Row.Var v) ] in
        p
          (Printf.sprintf "%s with 4_default ⊑ %s settles to 1_(bcast_if_1)" label var_name)
          (no_pending pending && has_dim env v "1_bcast_if_1")
      in
      check_size1_top "2*i = 2" "i" (fun v -> dim_size (stride_dim 2 v) 2);
      check_size1_top "2*Concat[i] = 2" "i" (fun v -> dim_size (stride_dim 2 (Row.Concat [ v ])) 2);
      check_size1_top "2*(0_default^i) = 2" "i" (fun v ->
          dim_size (stride_dim 2 (Row.Concat [ plain 0; v ])) 2);
      check_size1_top "2*(0_(bcast_if_1)^i) = 2" "i" (fun v ->
          dim_size (stride_dim 2 (Row.Concat [ empty_top (); v ])) 2);
      check_size1_top "i<+3_default = 3" "i" (fun v ->
          dim_size (valid_window ~kernel:(plain 3) v) 3);
      check_size1_top "4_default<+k = 4" "k" (fun v ->
          dim_size (valid_window ~kernel:v (plain 4)) 4);
      check_size1_top "2*4_default<+k = 7" "k" (fun v ->
          dim_size (valid_window ~stride:2 ~kernel:v (plain 4)) 7);

      (* Competing size-one bounds under a stride. *)
      let x = Row.get_var ~name:"x" ()
      and k = Row.get_var ~name:"k" ()
      and j = Row.get_var ~name:"j" () in
      let pending, env =
        run_stages
          [
            eq (Row.Var x) (valid_window ~kernel:(Row.Var k) (plain 4));
            eq (Row.Var x) (valid_window ~kernel:(Row.Var j) (plain 4));
            bound (rgb 1) k;
            bound (xyz 1) j;
            dim_size (stride_dim 2 (Row.Var x)) 8;
          ]
      in
      p "competing bounds x=4<+k, x=4<+j, 1_rgb⊑k, 1_xyz⊑j, 2*x=8: x=4_default, k=j=1_bcast_if_1"
        (no_pending pending && has_dim env x "4_default" && has_dim env k "1_bcast_if_1"
       && has_dim env j "1_bcast_if_1");

      (* 2*Concat[x] = 2 with x = 1_(bcast_if_1)<+k keeps refusal. *)
      (let x = Row.get_var ~name:"x" () and k = Row.get_var ~name:"k" () in
       let win = valid_window ~kernel:(Row.Var k) (top_1 ()) in
       check_refused "2*Concat[x] = 2 with x = 1_(bcast_if_1)<+k refused"
         ~substring:"convolution: conflicting dimension bases"
         ~dims:[ plain 1; win ]
         (fun () ->
           ignore
             (run_stages
                [ eq (Row.Var x) win; dim_size (stride_dim 2 (Row.Concat [ Row.Var x ])) 2 ]
               : _ * _)));

      (* Indirect closing behind a default valid window. *)
      let row_of_v v =
        {
          Row.dims = [ Row.Var v ];
          bcast = Row.Broadcastable;
          beg_dims = [];
          prov = Row.empty_provenance;
        }
      in
      let x = Row.get_var ~name:"x" ()
      and i = Row.get_var ~name:"i" ()
      and k = Row.get_var ~name:"k" () in
      let pending, env =
        run_stages
          [
            eq (Row.Var x) (valid_window ~kernel:(Row.Var k) (Row.Var i));
            dim_size (valid_window ~kernel:(plain 3) (Row.Var x)) 8;
            Row.Shape_row (row_of_v k, origin);
            Row.Shape_row (row_of_v i, origin);
          ]
      in
      p "indirect closing x=i<+k, x<+3_default=8: x=6_default, i=1_bcast_if_1, k=6_default"
        (no_pending pending && has_dim env x "6_default" && has_dim env i "1_bcast_if_1"
       && has_dim env k "6_default");

      (* Empty valid-window refusals. *)
      (let w = valid_window ~kernel:(plain 3) (plain 0) in
       check_refused "empty valid window 0_default<+3_default = 2 refused"
         ~substring:"incompatible stride"
         ~dims:[ w; plain 2 ]
         (fun () -> ignore (run_stages [ dim_size w 2 ] : _ * _)));
      (let w = valid_window ~kernel:(plain 1) (plain 0) in
       check_refused "empty identity valid window 0_default<+1_default = 0 refused"
         ~substring:"incompatible stride"
         ~dims:[ w; plain 0 ]
         (fun () -> ignore (run_stages [ dim_size w 0 ] : _ * _)));

      (* Cyclic pending windows terminate without stack overflow or divergence. *)
      let x = Row.get_var ~name:"x" () in
      let pending, env =
        run_stages
          [
            eq (Row.Var x) (valid_window ~kernel:(Row.Concat [ Row.Var x; plain 0 ]) (plain 1));
            dim_size (Row.Var x) 6;
          ]
      in
      p "cyclic x = 1_default<+(x^0_default), Dim_size x 6: x = 6_default"
        (no_pending pending && has_dim env x "6_default");

      let x = Row.get_var ~name:"x" () in
      let pending, env =
        run_stages
          [
            eq (Row.Var x) (valid_window ~kernel:(Row.Concat [ Row.Var x ]) (plain 1));
            dim_size (Row.Var x) 6;
          ]
      in
      p "cyclic x = 1_default<+Concat[x], Dim_size x 6: x = 6_default"
        (no_pending pending && has_dim env x "6_default");

      check_refused
        "inconsistent cyclic x = 1_default<+(1_default^x), Dim_size (1_default^x) 100000"
        ~substring:"mismatch"
        ~dims:[ plain 99999; plain 100000 ]
        (fun () ->
          let x = Row.get_var ~name:"x" () in
          ignore
            (run_stages
               [
                 eq (Row.Var x) (valid_window ~kernel:(Row.Concat [ plain 1; Row.Var x ]) (plain 1));
                 dim_size (Row.Concat [ plain 1; Row.Var x ]) 100000;
               ]
              : _ * _));

      let x = Row.get_var ~name:"x" () and y = Row.get_var ~name:"y" () in
      let pending, env =
        run_stages
          [
            eq (Row.Var x) (valid_window ~kernel:(Row.Concat [ Row.Var y; plain 0 ]) (plain 1));
            eq (Row.Var y) (valid_window ~kernel:(Row.Concat [ Row.Var x; plain 0 ]) (plain 1));
            dim_size (Row.Var x) 6;
            dim_size (Row.Var y) 6;
          ]
      in
      p "mutual cyclic x, y with Dim_size 6: x = 6_default, y = 6_default"
        (no_pending pending && has_dim env x "6_default" && has_dim env y "6_default"))

(* --- 2. Row-level held-size limits on named composite axes and sizing-first workaround --- *)
let () =
  Verdict.case "Row-level named composite limits and workaround" (fun () ->
      (* Concat limits: 2_rgb^i = 6 and i^2_rgb = 6 refuse loudly in batched and both incremental
         arrival orders because Dim_size imposes default onto the named component. *)
      List.iter
        [ ("2_rgb^i", fun a v -> Row.Concat [ a; v ]); ("i^2_rgb", fun a v -> Row.Concat [ v; a ]) ]
        ~f:(fun (name, mk) ->
          (let i = Row.get_var ~name:"i" () in
           let axis = mk (rgb 2) (Row.Var i) in
           check_refused (name ^ " = 6 (batched) refused")
             ~substring:"concat: conflicting dimension bases"
             ~dims:[ axis; plain 6 ]
             (fun () -> ignore (run_stages [ dim_size axis 6 ] : _ * _)));
          (let a = Row.get_var ~name:"a" () and i = Row.get_var ~name:"i" () in
           check_refused
             (name ^ " = 6 (incremental: size first) refused")
             ~substring:"concat: conflicting dimension bases"
             ~dims:[ mk (rgb 2) (Row.Var i); plain 6 ]
             (fun () ->
               ignore
                 (run_incremental
                    [ [ dim_size (mk (Row.Var a) (Row.Var i)) 6 ]; [ eq (Row.Var a) (rgb 2) ] ]
                   : _ * _)));
          let a = Row.get_var ~name:"a" () and i = Row.get_var ~name:"i" () in
          check_refused
            (name ^ " = 6 (incremental: eq first) refused")
            ~substring:"concat: conflicting dimension bases"
            ~dims:[ mk (rgb 2) (Row.Var i); plain 6 ]
            (fun () ->
              ignore
                (run_incremental
                   [ [ eq (Row.Var a) (rgb 2) ]; [ dim_size (mk (Row.Var a) (Row.Var i)) 6 ] ]
                  : _ * _)));

      (* Valid-window limit with named kernel: i<+3_rgb = 6 refuses loudly in batched and both
         incremental arrival orders. *)
      (let i = Row.get_var ~name:"i" () in
       let win = valid_window ~kernel:(rgb 3) (Row.Var i) in
       check_refused "i<+3_rgb = 6 (batched) refused"
         ~substring:"convolution: conflicting dimension bases"
         ~dims:[ win; plain 6 ]
         (fun () -> ignore (run_stages [ dim_size win 6 ] : _ * _)));
      (let k = Row.get_var ~name:"k" () and i = Row.get_var ~name:"i" () in
       check_refused "i<+3_rgb = 6 (incremental: size first) refused"
         ~substring:"convolution: conflicting dimension bases"
         ~dims:[ valid_window ~kernel:(rgb 3) (Row.Var i); plain 6 ]
         (fun () ->
           ignore
             (run_incremental
                [
                  [ dim_size (valid_window ~kernel:(Row.Var k) (Row.Var i)) 6 ];
                  [ eq (Row.Var k) (rgb 3) ];
                ]
               : _ * _)));
      (let k = Row.get_var ~name:"k" () and i = Row.get_var ~name:"i" () in
       check_refused "i<+3_rgb = 6 (incremental: eq first) refused"
         ~substring:"convolution: conflicting dimension bases"
         ~dims:[ valid_window ~kernel:(rgb 3) (Row.Var i); plain 6 ]
         (fun () ->
           ignore
             (run_incremental
                [
                  [ eq (Row.Var k) (rgb 3) ];
                  [ dim_size (valid_window ~kernel:(Row.Var k) (Row.Var i)) 6 ];
                ]
               : _ * _)));

      (* Valid-window limit with named output: 4_rgb<+k = 6 refuses loudly in batched and both
         incremental arrival orders. *)
      (let k = Row.get_var ~name:"k" () in
       let win = valid_window ~kernel:(Row.Var k) (rgb 4) in
       check_refused "4_rgb<+k = 6 (batched) refused"
         ~substring:"convolution: conflicting dimension bases"
         ~dims:[ win; plain 6 ]
         (fun () -> ignore (run_stages [ dim_size win 6 ] : _ * _)));
      (let s = Row.get_var ~name:"s" () and k = Row.get_var ~name:"k" () in
       check_refused "4_rgb<+k = 6 (incremental: size first) refused"
         ~substring:"convolution: conflicting dimension bases"
         ~dims:[ valid_window ~kernel:(Row.Var k) (rgb 4); plain 6 ]
         (fun () ->
           ignore
             (run_incremental
                [
                  [ dim_size (valid_window ~kernel:(Row.Var k) (Row.Var s)) 6 ];
                  [ eq (Row.Var s) (rgb 4) ];
                ]
               : _ * _)));
      (let s = Row.get_var ~name:"s" () and k = Row.get_var ~name:"k" () in
       check_refused "4_rgb<+k = 6 (incremental: eq first) refused"
         ~substring:"convolution: conflicting dimension bases"
         ~dims:[ valid_window ~kernel:(Row.Var k) (rgb 4); plain 6 ]
         (fun () ->
           ignore
             (run_incremental
                [
                  [ eq (Row.Var s) (rgb 4) ];
                  [ dim_size (valid_window ~kernel:(Row.Var k) (Row.Var s)) 6 ];
                ]
               : _ * _)));

      (* Row-level workaround: sizing the open component via Dim_eq lets subst_dim fold the
         composite axis before Stage 2 Dim_size runs, in either order. *)
      List.iter
        [ ("size first", true); ("eq first", false) ]
        ~f:(fun (ord, size_first) ->
          let check_pair label mk_axis target expected_v =
            let v = Row.get_var ~name:"v" () in
            let axis = mk_axis (Row.Var v) in
            let cs =
              if size_first then [ dim_size axis 6; eq (Row.Var v) target ]
              else [ eq (Row.Var v) target; dim_size axis 6 ]
            in
            let pending, env = run_stages cs in
            p
              (label ^ " (" ^ ord ^ "): v = " ^ expected_v ^ ", axis = 6_rgb")
              (no_pending pending && has_dim env v expected_v && has_axis env axis "6_rgb")
          in
          check_pair "2_rgb^i = 6 with i = 4_default"
            (fun v -> Row.Concat [ rgb 2; v ])
            (plain 4) "4_default";
          check_pair "2_rgb^i = 6 with i = 4_rgb" (fun v -> Row.Concat [ rgb 2; v ]) (rgb 4) "4_rgb";
          check_pair "i<+3_rgb = 6 with i = 4_default"
            (fun v -> valid_window ~kernel:(rgb 3) v)
            (plain 4) "4_default";
          check_pair "i<+3_rgb = 6 with i = 4_rgb"
            (fun v -> valid_window ~kernel:(rgb 3) v)
            (rgb 4) "4_rgb";
          check_pair "4_rgb<+k = 6 with k = 3_default"
            (fun v -> valid_window ~kernel:v (rgb 4))
            (plain 3) "3_default";
          check_pair "4_rgb<+k = 6 with k = 3_rgb"
            (fun v -> valid_window ~kernel:v (rgb 4))
            (rgb 3) "3_rgb"))

(* --- 3. Negative controls and channel/refusal pins from the closed branch --- *)
let () =
  Verdict.case "Negative controls and channel refusals" (fun () ->
      (* Nonpositive / negative kernel targets under named output. *)
      (let k = Row.get_var ~name:"k" () in
       let win = valid_window ~kernel:(Row.Var k) (rgb 4) in
       check_refused "nonpositive kernel 4_rgb<+k = 3 (span=0) refused"
         ~substring:"requires kernel size at least 1, got 0"
         ~dims:[ win; plain 3 ]
         (fun () -> ignore (run_stages [ dim_size win 3 ] : _ * _)));
      (let k = Row.get_var ~name:"k" () in
       let win = valid_window ~kernel:(Row.Var k) (rgb 4) in
       check_refused "negative kernel 4_rgb<+k = 2 (span=-1) refused"
         ~substring:"numerically inconsistent"
         ~dims:[ win; plain 2 ]
         (fun () -> ignore (run_stages [ dim_size win 2 ] : _ * _)));

      (* Both summands stay open, so the held size needs the pass's pending equation. Running
         through Stage2 would spend the size and mask a missed Stage1 check. *)
      List.iter
        [ ("size first", true); ("equation first", false) ]
        ~f:(fun (order, size_first) ->
          let u = Row.Var (Row.get_var ()) and w = Row.Var (Row.get_var ()) in
          let sum = Row.Concat [ u; w ] and total = plain 4 in
          let equation = eq sum total in
          let run n =
            let size = dim_size u n in
            let jobs = if size_first then [ size; equation ] else [ equation; size ] in
            Row.solve_inequalities ~stage:Stage1 jobs Row.empty_env
          in
          check_refused (Printf.sprintf "Stage1 u^w = 4 with u sized 6 (%s) refused" order)
            ~substring:"components exceed" ~dims:[ sum; total ] (fun () -> ignore (run 6 : _ * _));
          let pending, _ = run 3 in
          p_exists
            (Printf.sprintf "Stage1 u^w = 4 with u sized 3 (%s) stays pending" order)
            pending ~f:(Row.equal_constraint_ equation));

      (* Shared held-size controls in both arrival orders. *)
      List.iter [ 3; 4 ] ~f:(fun target ->
          List.iter
            [ ("named first", true); ("window first", false) ]
            ~f:(fun (ord, named_first) ->
              (let x = Row.get_var ~name:"x" () and k = Row.get_var ~name:"k" () in
               let named_axis = Row.Concat [ rgb 2; Row.Var x ] in
               check_refused
                 (Printf.sprintf "shared held size 2_rgb^x = 7 and x<+k = %d (%s) refused" target
                    ord)
                 ~substring:"concat: conflicting dimension bases"
                 ~dims:[ named_axis; plain 7 ]
                 (fun () ->
                   let c_named = dim_size named_axis 7
                   and c_win = dim_size (valid_window ~kernel:(Row.Var k) (Row.Var x)) target in
                   let cs = if named_first then [ c_named; c_win ] else [ c_win; c_named ] in
                   ignore (run_stages cs : _ * _)));
              let x = Row.get_var ~name:"x" () and k = Row.get_var ~name:"k" () in
              let named_axis = valid_window ~kernel:(Row.Var x) (rgb 4) in
              check_refused
                (Printf.sprintf "shared held size 4_rgb<+x = 8 and x<+k = %d (%s) refused" target
                   ord)
                ~substring:"convolution: conflicting dimension bases"
                ~dims:[ named_axis; plain 8 ]
                (fun () ->
                  let c_named = dim_size named_axis 8
                  and c_win = dim_size (valid_window ~kernel:(Row.Var k) (Row.Var x)) target in
                  let cs = if named_first then [ c_named; c_win ] else [ c_win; c_named ] in
                  ignore (run_stages cs : _ * _))));

      (* Deferred row_eq and row_ineq shifted-flank controls. *)
      List.iter [ 3; 4 ] ~f:(fun target ->
          List.iter
            [
              ("row_eq", fun r1 r2 -> Row.Row_eq { r1; r2; origin });
              ("row_ineq", fun r1 r2 -> Row.Row_ineq { res = r1; opnd = r2; origin });
            ]
            ~f:(fun (kind, mk_rel) ->
              let mk_rows () =
                let r = Row.get_row_var ()
                and x = Row.get_var ~name:"x" ()
                and k = Row.get_var ~name:"k" () in
                let left =
                  {
                    Row.beg_dims = [ plain target ];
                    dims = [];
                    bcast = Row.Row_var r;
                    prov = Row.empty_provenance;
                  }
                and right =
                  {
                    Row.beg_dims = [];
                    dims = [ valid_window ~kernel:(Row.Var k) (Row.Var x) ];
                    bcast = Row.Row_var r;
                    prov = Row.empty_provenance;
                  }
                and closer =
                  Row.Shape_row
                    ( {
                        Row.beg_dims = [];
                        dims = [];
                        bcast = Row.Row_var r;
                        prov = Row.empty_provenance;
                      },
                      origin )
                in
                (x, mk_rel left right, closer)
              in
              (let x, rel, closer = mk_rows () in
               let named_axis = Row.Concat [ rgb 2; Row.Var x ] in
               check_refused
                 (Printf.sprintf "deferred %s [target=%d].<r> ~ <r>.[x<+k] with 2_rgb^x = 7 refused"
                    kind target)
                 ~substring:"concat: conflicting dimension bases"
                 ~dims:[ named_axis; plain 7 ]
                 (fun () -> ignore (run_stages [ rel; dim_size named_axis 7; closer ] : _ * _)));
              let x, rel, closer = mk_rows () in
              let named_axis = valid_window ~kernel:(Row.Var x) (rgb 4) in
              check_refused
                (Printf.sprintf "deferred %s [target=%d].<r> ~ <r>.[x<+k] with 4_rgb<+x = 8 refused"
                   kind target)
                ~substring:"convolution: conflicting dimension bases"
                ~dims:[ named_axis; plain 8 ]
                (fun () -> ignore (run_stages [ rel; dim_size named_axis 8; closer ] : _ * _))));

      (* Stored dim and row bound controls. *)
      List.iter [ 4; 5 ] ~f:(fun target ->
          (let x = Row.get_var ~name:"x" ()
           and y = Row.get_var ~name:"y" ()
           and k = Row.get_var ~name:"k" () in
           let named_axis = Row.Concat [ rgb 2; Row.Var x ] in
           check_refused
             (Printf.sprintf "stored dim bound (1^x)⊑y, y<+k=%d, 2_rgb^x=7 refused" target)
             ~substring:"concat: conflicting dimension bases"
             ~dims:[ named_axis; plain 7 ]
             (fun () ->
               ignore
                 (run_stages
                    [
                      bound (Row.Concat [ plain 1; Row.Var x ]) y;
                      Row.Terminal_dim (false, Row.Var y, origin);
                      eq (valid_window ~kernel:(Row.Var k) (Row.Var y)) (plain target);
                      dim_size named_axis 7;
                    ]
                   : _ * _)));
          List.iter
            [ ("y size first", true); ("named size first", false) ]
            ~f:(fun (ord, y_first) ->
              let x = Row.get_var ~name:"x" ()
              and y = Row.get_var ~name:"y" ()
              and k = Row.get_var ~name:"k" () in
              let named_axis = Row.Concat [ rgb 2; Row.Var x ] in
              check_refused
                (Printf.sprintf "stored dim bound (1^(x<+k))⊑y, y=%d, 2_rgb^x=7 (%s) refused" target
                   ord)
                ~substring:"concat: conflicting dimension bases"
                ~dims:[ named_axis; plain 7 ]
                (fun () ->
                  let c_y = dim_size (Row.Var y) target and c_named = dim_size named_axis 7 in
                  let sizes_ord = if y_first then [ c_y; c_named ] else [ c_named; c_y ] in
                  ignore
                    (run_stages
                       (bound
                          (Row.Concat [ plain 1; valid_window ~kernel:(Row.Var k) (Row.Var x) ])
                          y
                       :: sizes_ord)
                      : _ * _))));

      List.iter [ 3; 4 ] ~f:(fun target ->
          let r = Row.get_row_var ()
          and x = Row.get_var ~name:"x" ()
          and k = Row.get_var ~name:"k" () in
          let named_axis = Row.Concat [ rgb 2; Row.Var x ] in
          check_refused
            (Printf.sprintf "stored row bound [x<+k]⊑<r>, Exact[%d], 2_rgb^x=7 refused" target)
            ~substring:"concat: conflicting dimension bases"
            ~dims:[ named_axis; plain 7 ]
            (fun () ->
              let r_var =
                { Row.beg_dims = []; dims = []; bcast = Row.Row_var r; prov = Row.empty_provenance }
              and win_row =
                {
                  Row.beg_dims = [];
                  dims = [ valid_window ~kernel:(Row.Var k) (Row.Var x) ];
                  bcast = Row.Broadcastable;
                  prov = Row.empty_provenance;
                }
              in
              ignore
                (run_stages
                   [
                     Row.Row_ineq { res = win_row; opnd = r_var; origin };
                     Row.Rows_constr
                       { r = Row.One_row r_var; constr = Row.Exact [ plain target ]; origin };
                     Row.Terminal_row (false, r_var, origin);
                     dim_size named_axis 7;
                   ]
                  : _ * _)));

      (* Conflicting bases refused. *)
      (let i = Row.get_var ~name:"i" () in
       let axis = Row.Concat [ rgb 2; xyz 3; Row.Var i ] in
       check_refused "2_rgb^3_xyz^i = 7 refused" ~substring:"concat: conflicting dimension bases"
         ~dims:[ axis; plain 7 ]
         (fun () -> ignore (run_stages [ dim_size axis 7 ] : _ * _)));
      check_refused "2_rgb^i = 6 with i = 4_xyz refused"
        ~substring:"concat: conflicting dimension bases"
        ~dims:[ rgb 2; xyz 4 ]
        (fun () ->
          let i = Row.get_var ~name:"i" () in
          ignore
            (run_stages [ dim_size (Row.Concat [ rgb 2; Row.Var i ]) 6; eq (Row.Var i) (xyz 4) ]
              : _ * _));
      check_refused "i<+3_rgb = 6 with i = 4_xyz refused"
        ~substring:"convolution: conflicting dimension bases"
        ~dims:[ xyz 4; rgb 3 ]
        (fun () ->
          let i = Row.get_var ~name:"i" () in
          ignore
            (run_stages
               [ dim_size (valid_window ~kernel:(rgb 3) (Row.Var i)) 6; eq (Row.Var i) (xyz 4) ]
              : _ * _));
      check_refused "4_rgb<+k = 6 with k = 3_xyz refused"
        ~substring:"convolution: conflicting dimension bases"
        ~dims:[ rgb 4; xyz 3 ]
        (fun () ->
          let k = Row.get_var ~name:"k" () in
          ignore
            (run_stages
               [ dim_size (valid_window ~kernel:(Row.Var k) (rgb 4)) 6; eq (Row.Var k) (xyz 3) ]
              : _ * _));

      (* Size and arithmetic disagreements refused. *)
      (let i = Row.get_var ~name:"i" () in
       let axis = Row.Concat [ rgb 5; Row.Var i ] in
       check_refused "5_rgb^i = 3 excess refused" ~substring:"exceed"
         ~dims:[ axis; plain 3 ]
         (fun () -> ignore (run_stages [ dim_size axis 3 ] : _ * _)));
      (let i = Row.get_var ~name:"i" () in
       let axis = Row.Concat [ rgb 2; Row.Var i ] in
       check_refused "2_rgb^i = 6 with i = 5 refused" ~substring:"numerically inconsistent"
         ~dims:[ axis; plain 6 ]
         (fun () -> ignore (run_stages [ dim_size axis 6; eq (Row.Var i) (plain 5) ] : _ * _)));
      (let i = Row.get_var ~name:"i" () in
       let win = valid_window ~kernel:(rgb 3) (Row.Var i) in
       check_refused "i<+3_rgb = 6 with i = 5 refused" ~substring:"numerically inconsistent"
         ~dims:[ win; plain 6 ]
         (fun () -> ignore (run_stages [ dim_size win 6; eq (Row.Var i) (plain 5) ] : _ * _)));
      (let k = Row.get_var ~name:"k" () in
       let win = valid_window ~kernel:(Row.Var k) (rgb 4) in
       check_refused "4_rgb<+k = 6 with k = 4 refused" ~substring:"numerically inconsistent"
         ~dims:[ win; plain 6 ]
         (fun () -> ignore (run_stages [ dim_size win 6; eq (Row.Var k) (plain 4) ] : _ * _)));
      (let i = Row.get_var ~name:"i" () in
       let win = valid_window ~stride:2 ~kernel:(rgb 3) (Row.Var i) in
       check_refused "2*i<+3_rgb = 6 incompatible stride refused" ~substring:"incompatible stride"
         ~dims:[ win; plain 6 ]
         (fun () -> ignore (run_stages [ dim_size win 6 ] : _ * _)));
      (let k = Row.get_var ~name:"k" () in
       let win = valid_window ~dilation:2 ~kernel:(Row.Var k) (rgb 4) in
       check_refused "4_rgb<+2*k = 5 indivisible dilation refused"
         ~substring:"cannot infer kernel dimension"
         ~dims:[ win; plain 5 ]
         (fun () -> ignore (run_stages [ dim_size win 5 ] : _ * _)));

      (* Bounded, deferred-window, zero-residual, multi-open and chained forms keep refusal. *)
      (let i = Row.get_var ~name:"i" () in
       let axis = Row.Concat [ rgb 2; Row.Var i ] in
       check_refused "2_rgb^i = 6 with 4_xyz ⊑ i refused"
         ~substring:"concat: conflicting dimension bases"
         ~dims:[ axis; plain 6 ]
         (fun () -> ignore (run_stages [ dim_size axis 6; bound (xyz 4) i ] : _ * _)));
      (let i = Row.get_var ~name:"i" () in
       let axis = Row.Concat [ rgb 2; Row.Var i ] in
       check_refused "2_rgb^i = 6 with 4_rgb ⊑ i refused"
         ~substring:"concat: conflicting dimension bases"
         ~dims:[ axis; plain 6 ]
         (fun () -> ignore (run_stages [ dim_size axis 6; bound (rgb 4) i ] : _ * _)));
      (let i = Row.get_var ~name:"i" () in
       let win = valid_window ~kernel:(rgb 3) (Row.Var i) in
       check_refused "i<+3_rgb = 6 with 4_xyz ⊑ i refused"
         ~substring:"convolution: conflicting dimension bases"
         ~dims:[ win; plain 6 ]
         (fun () -> ignore (run_stages [ dim_size win 6; bound (xyz 4) i ] : _ * _)));
      (let k = Row.get_var ~name:"k" () in
       let win = valid_window ~kernel:(Row.Var k) (rgb 4) in
       check_refused "4_rgb<+k = 6 with 3_xyz ⊑ k refused"
         ~substring:"convolution: conflicting dimension bases"
         ~dims:[ win; plain 6 ]
         (fun () -> ignore (run_stages [ dim_size win 6; bound (xyz 3) k ] : _ * _)));
      (let i = Row.get_var ~name:"i" ()
       and a = Row.get_var ~name:"a" ()
       and b = Row.get_var ~name:"b" () in
       let win = valid_window ~kernel:(Row.Var b) (Row.Var a)
       and axis = Row.Concat [ rgb 2; Row.Var i ] in
       check_refused "2_rgb^i = 6 with deferred window i = a<+b refused"
         ~substring:"concat: conflicting dimension bases"
         ~dims:[ axis; plain 6 ]
         (fun () -> ignore (run_stages [ eq (Row.Var i) win; dim_size axis 6 ] : _ * _)));
      (let i = Row.get_var ~name:"i" () in
       let axis = Row.Concat [ rgb 2; Row.Var i ] in
       check_refused "zero residual 2_rgb^i = 2 refused"
         ~substring:"concat: conflicting dimension bases"
         ~dims:[ axis; plain 2 ]
         (fun () -> ignore (run_stages [ dim_size axis 2 ] : _ * _)));
      (let i = Row.get_var ~name:"i" () and j = Row.get_var ~name:"j" () in
       let axis = Row.Concat [ rgb 2; Row.Var i; Row.Var j ] in
       check_refused "multi-open 2_rgb^i^j = 9 refused"
         ~substring:"concat: conflicting dimension bases"
         ~dims:[ axis; plain 9 ]
         (fun () -> ignore (run_stages [ dim_size axis 9 ] : _ * _)));
      (let x = Row.get_var ~name:"x" () and k = Row.get_var ~name:"k" () in
       let kernel = Row.Concat [ rgb 2; Row.Var k ] in
       check_refused "x = 4_default<+(2_rgb^k), 2_default ⊑ k, Dim_size x 7 refused"
         ~substring:"concat: conflicting dimension bases"
         ~dims:[ kernel; plain 4 ]
         (fun () ->
           ignore
             (run_stages
                [
                  eq (Row.Var x) (valid_window ~kernel (plain 4));
                  bound (plain 2) k;
                  dim_size (Row.Var x) 7;
                ]
               : _ * _)));
      let x = Row.get_var ~name:"x" ()
      and k = Row.get_var ~name:"k" ()
      and j = Row.get_var ~name:"j" () in
      let inner = valid_window ~kernel:(Row.Var j) (rgb 2) in
      check_refused "chained x = 4_default<+(2_default^k), k = 2_rgb<+j, Dim_size x 8 refused"
        ~substring:"convolution: conflicting dimension bases"
        ~dims:[ plain 3; inner ]
        (fun () ->
          ignore
            (run_stages
               [
                 eq (Row.Var x) (valid_window ~kernel:(Row.Concat [ plain 2; Row.Var k ]) (plain 4));
                 eq (Row.Var k) inner;
                 dim_size (Row.Var x) 8;
               ]
              : _ * _)))

(* --- 4. End-to-end Shape.set_dim limits on named composite axes and workaround --- *)
let () =
  let open Ocannl.Nn_blocks.DSL_modules in
  let leaf label = NTDSL.term ~label:[ label ] ~fetch_op:(Constant 1.) () in
  let sized_leaf label d =
    NTDSL.term ~label:[ label ] ~batch_dims:[] ~input_dims:[] ~output_dims:[ d ]
      ~fetch_op:(Constant 1.) ()
  in
  let named label basis n =
    NTDSL.term ~label:[ label ] ~batch_dims:[] ~input_dims:[]
      ~output_axes:[ (basis, n) ]
      ~fetch_op:(Constant 1.) ()
  in
  let dims t = Array.to_list (Ir.Tnode.dims_array t.Tensor.value) in
  let bases t = Array.to_list (Shape.to_bases t.Tensor.shape) in
  let reset () = Tensor.unsafe_reinitialize () in
  Verdict.case "Shape.set_dim limits and workaround on named composite axes" (fun () ->
      (* Named-basis composite limits: Shape.set_dim on the composite axis refuses loudly naming the
         axis in both arrival orders. Here NTDSL/Shape mints internal dim_vars, so we match the
         ordered Dim_mismatch structurally with exact Row.equal_dim on concrete components. *)
      let match_concat_rgb2_6 = function
        | [ Row.Concat [ d; Row.Var _ ]; target ] ->
            Row.equal_dim d (rgb 2) && Row.equal_dim target (plain 6)
        | _ -> false
      in
      let match_win_i_rgb3_6 = function
        | [
            Row.Affine
              {
                stride = 1;
                over = Row.Var _;
                conv = Some { dilation = 1; kernel; use_padding = false };
                stride_offset = 0;
              };
            target;
          ] ->
            Row.equal_dim kernel (rgb 3) && Row.equal_dim target (plain 6)
        | _ -> false
      in
      let match_win_6_rgb4_k = function
        | [
            target;
            Row.Affine
              {
                stride = 1;
                over;
                conv = Some { dilation = 1; kernel = Row.Var _; use_padding = false };
                stride_offset = 0;
              };
          ] ->
            Row.equal_dim target (plain 6) && Row.equal_dim over (rgb 4)
        | _ -> false
      in
      List.iter
        [ ("set_dim before capture", true); ("set_dim after capture", false) ]
        ~f:(fun (ord, set_before) ->
          (* Concatenation a^i with a : rgb=2. *)
          reset ();
          check_refused_with
            ("limit: set_dim on 2_rgb^i = 6 (" ^ ord ^ ") refused")
            ~substring:"concat: conflicting dimension bases" ~match_dims:match_concat_rgb2_6
            ~expected_desc:"[Concat [rgb=2; Var _]; 6_default]"
            (fun () ->
              let tot = Shape.get_variable_ref "t" in
              if set_before then Shape.set_dim tot 6;
              let a = named "a" "rgb" 2 and open_part = leaf "open_part" in
              let cat = NTDSL.concat "a; i => a^i" [| a; open_part |] () in
              let y = NTDSL.einsum1 ~capture_dims:[ tot ] "t => t" cat () in
              if not set_before then Shape.set_dim tot 6;
              ignore (dims y : int list));
          Tensor.rewind_to_last_closure ();

          (* Valid window i<+k with k : rgb=3. *)
          reset ();
          check_refused_with
            ("limit: set_dim on i<+3_rgb = 6 (" ^ ord ^ ") refused")
            ~substring:"convolution: conflicting dimension bases" ~match_dims:match_win_i_rgb3_6
            ~expected_desc:"[conv(Var _ + rgb=3); 6_default]"
            (fun () ->
              let tot = Shape.get_variable_ref "t" in
              if set_before then Shape.set_dim tot 6;
              let input = leaf "win_input" and kernel = named "k" "rgb" 3 in
              let conv = NTDSL.einsum "i; k => i<+k" input kernel () in
              let y = NTDSL.einsum1 ~capture_dims:[ tot ] "t => t" conv () in
              if not set_before then Shape.set_dim tot 6;
              ignore (dims y : int list));
          Tensor.rewind_to_last_closure ();

          (* Valid window i<+k with i : rgb=4. *)
          reset ();
          check_refused_with
            ("limit: set_dim on 4_rgb<+k = 6 (" ^ ord ^ ") refused")
            ~substring:"convolution: conflicting dimension bases" ~match_dims:match_win_6_rgb4_k
            ~expected_desc:"[6_default; conv(rgb=4 + Var _)]"
            (fun () ->
              let tot = Shape.get_variable_ref "t" in
              if set_before then Shape.set_dim tot 6;
              let input = named "win_input" "rgb" 4 and kernel = leaf "k" in
              let conv = NTDSL.einsum "i; k => i<+k" input kernel () in
              let y = NTDSL.einsum1 ~capture_dims:[ tot ] "t => t" conv () in
              if not set_before then Shape.set_dim tot 6;
              ignore (dims y : int list));
          Tensor.rewind_to_last_closure ();

          (* Qualification: when a matching use-site bound 6_rgb ⊑ t reaches the deferred capture
             variable of 4_rgb<+k = 6, Var Fallback_default selects 6_rgb and solves without sizing
             k first. *)
          reset ();
          let tot = Shape.get_variable_ref "t" in
          if set_before then Shape.set_dim tot 6;
          let input = named "win_input" "rgb" 4 and kernel = leaf "k" in
          let conv = NTDSL.einsum "i; k => i<+k" input kernel () in
          let y = NTDSL.einsum1 ~capture_dims:[ tot ] "t => t" conv () in
          if not set_before then Shape.set_dim tot 6;
          let _use = NTDSL.add y (named "peer" "rgb" 6) () in
          p
            ("matching use-site bound on deferred 4_rgb<+k = 6 (" ^ ord
           ^ "): solves k [3] and result [6] with basis rgb")
            (List.equal Int.equal (dims kernel) [ 3 ]
            && List.equal Int.equal (dims y) [ 6 ]
            && List.equal String.equal (bases y) [ "rgb" ]));

      (* Workaround 1: state the open component's size directly (output_dims) -> the same program
         with Shape.set_dim on the composite axis solves cleanly to [6] with basis rgb in both
         arrival orders, because subst_dim folds the composite axis before Stage 2 Dim_size runs. *)
      List.iter
        [ ("set_dim before capture", true); ("set_dim after capture", false) ]
        ~f:(fun (ord, set_before) ->
          reset ();
          let tot = Shape.get_variable_ref "t" in
          if set_before then Shape.set_dim tot 6;
          let a = named "a" "rgb" 2 and open_part = sized_leaf "open_part" 4 in
          let cat = NTDSL.concat "a; i => a^i" [| a; open_part |] () in
          let y = NTDSL.einsum1 ~capture_dims:[ tot ] "t => t" cat () in
          if not set_before then Shape.set_dim tot 6;
          p
            ("workaround (explicit output_dims, " ^ ord ^ "): 2_rgb^4 solves to [6] with basis rgb")
            (List.equal Int.equal (dims open_part) [ 4 ]
            && List.equal Int.equal (dims y) [ 6 ]
            && List.equal String.equal (bases y) [ "rgb" ]);

          reset ();
          let tot = Shape.get_variable_ref "t" in
          if set_before then Shape.set_dim tot 6;
          let input = sized_leaf "win_input" 4 and kernel = named "k" "rgb" 3 in
          let conv = NTDSL.einsum "i; k => i<+k" input kernel () in
          let y = NTDSL.einsum1 ~capture_dims:[ tot ] "t => t" conv () in
          if not set_before then Shape.set_dim tot 6;
          p
            ("workaround (explicit output_dims, " ^ ord ^ "): 4<+3_rgb solves to [6] with basis rgb")
            (List.equal Int.equal (dims input) [ 4 ]
            && List.equal Int.equal (dims y) [ 6 ]
            && List.equal String.equal (bases y) [ "rgb" ]);

          reset ();
          let tot = Shape.get_variable_ref "t" in
          if set_before then Shape.set_dim tot 6;
          let input = named "win_input" "rgb" 4 and kernel = sized_leaf "k" 3 in
          let conv = NTDSL.einsum "i; k => i<+k" input kernel () in
          let y = NTDSL.einsum1 ~capture_dims:[ tot ] "t => t" conv () in
          if not set_before then Shape.set_dim tot 6;
          p
            ("workaround (explicit output_dims, " ^ ord ^ "): 4_rgb<+3 solves to [6] with basis rgb")
            (List.equal Int.equal (dims kernel) [ 3 ]
            && List.equal Int.equal (dims y) [ 6 ]
            && List.equal String.equal (bases y) [ "rgb" ]));

      (* Workaround 2: capture and Shape.set_dim the open component directly (both arrival orders)
         -> solves cleanly to [6] with basis rgb. *)
      List.iter
        [ ("set_dim before capture", true); ("set_dim after capture", false) ]
        ~f:(fun (ord, set_before) ->
          reset ();
          let open_v = Shape.get_variable_ref "i" in
          if set_before then Shape.set_dim open_v 4;
          let a = named "a" "rgb" 2 and open_part = leaf "open_part" in
          let cat = NTDSL.concat ~capture_dims:[ open_v ] "a; i => a^i" [| a; open_part |] () in
          let y = NTDSL.einsum1 "t => t" cat () in
          if not set_before then Shape.set_dim open_v 4;
          p
            ("workaround (set_dim open component, " ^ ord ^ "): 2_rgb^i solves to [6] with rgb")
            (List.equal Int.equal (dims open_part) [ 4 ]
            && List.equal Int.equal (dims y) [ 6 ]
            && List.equal String.equal (bases y) [ "rgb" ]);

          reset ();
          let open_v = Shape.get_variable_ref "i" in
          if set_before then Shape.set_dim open_v 4;
          let input = leaf "win_input" and kernel = named "k" "rgb" 3 in
          let conv = NTDSL.einsum ~capture_dims:[ open_v ] "i; k => i<+k" input kernel () in
          let y = NTDSL.einsum1 "t => t" conv () in
          if not set_before then Shape.set_dim open_v 4;
          p
            ("workaround (set_dim open component, " ^ ord ^ "): i<+3_rgb solves to [6] with rgb")
            (List.equal Int.equal (dims input) [ 4 ]
            && List.equal Int.equal (dims y) [ 6 ]
            && List.equal String.equal (bases y) [ "rgb" ]);

          reset ();
          let open_v = Shape.get_variable_ref "k" in
          if set_before then Shape.set_dim open_v 3;
          let input = named "win_input" "rgb" 4 and kernel = leaf "k" in
          let conv = NTDSL.einsum ~capture_dims:[ open_v ] "i; k => i<+k" input kernel () in
          let y = NTDSL.einsum1 "t => t" conv () in
          if not set_before then Shape.set_dim open_v 3;
          p
            ("workaround (set_dim open component, " ^ ord ^ "): 4_rgb<+k solves to [6] with rgb")
            (List.equal Int.equal (dims kernel) [ 3 ]
            && List.equal Int.equal (dims y) [ 6 ]
            && List.equal String.equal (bases y) [ "rgb" ]));

      (* End-to-end negative controls: conflicting basis and size disagreement still refuse. *)
      reset ();
      check_refused_with "set_dim on a^i with conflicting xyz partner stated elsewhere"
        ~substring:"concat: conflicting dimension bases" ~match_dims:match_concat_rgb2_6
        ~expected_desc:"[Concat [rgb=2; Var _]; 6_default]" (fun () ->
          let tot = Shape.get_variable_ref "t" in
          let a = named "a" "rgb" 2 and open_part = leaf "open_part" in
          let cat = NTDSL.concat "a; i => a^i" [| a; open_part |] () in
          let y = NTDSL.einsum1 ~capture_dims:[ tot ] "t => t" cat () in
          Shape.set_dim tot 6;
          let bad = named "bad" "xyz" 4 in
          let _use = NTDSL.add open_part bad () in
          ignore (dims y : int list));
      Tensor.rewind_to_last_closure ();

      reset ();
      check_refused "set_dim on a^i with conflicting xyz component equated directly"
        ~substring:"concat: conflicting dimension bases"
        ~dims:[ rgb 2; xyz 4 ]
        (fun () ->
          let tot = Shape.get_variable_ref "t" in
          let a = named "a" "rgb" 2 and bad = named "bad" "xyz" 4 in
          let cat = NTDSL.concat "a; i => a^i" [| a; bad |] () in
          let y = NTDSL.einsum1 ~capture_dims:[ tot ] "t => t" cat () in
          Shape.set_dim tot 6;
          ignore (dims y : int list));
      Tensor.rewind_to_last_closure ();

      reset ();
      let tot = Shape.get_variable_ref "t" in
      check_refused_with "set_dim on a^i with disagreeing size 2+5 vs 6"
        ~substring:"numerically inconsistent"
        ~match_dims:(fun got ->
          match tot.var with
          | `Dim v -> List.equal Row.equal_dim got [ Row.Var v; plain 6 ]
          | `Row _ | `Not_set_yet -> false)
        ~expected_desc:"[Var tot; 6_default]"
        (fun () ->
          Shape.set_dim tot 6;
          let a = named "a" "rgb" 2 and other = named "other" "rgb" 5 in
          let cat = NTDSL.concat "a; i => a^i" [| a; other |] () in
          let y = NTDSL.einsum1 ~capture_dims:[ tot ] "t => t" cat () in
          ignore (dims y : int list));
      Tensor.rewind_to_last_closure ())

(* --- 5. Solver-level valid-window kernel >= 1 rule across forward, inverse, join_dim and pairs
   (gh-ocannl-2950) --- *)
let () =
  let run_stage1 ?(env = Row.empty_env) ineqs =
    Row.solve_inequalities ~stage:Row.Stage1 ineqs env
  in
  let check_refused_msg label ~needles f =
    let ok =
      try
        f ();
        Stdio.eprintf "(not part of the golden) UNEXPECTEDLY ACCEPTED for %s\n%!" label;
        false
      with Row.Shape_error (msg, trace) ->
        let full = Shape.error_to_string_hum msg trace in
        let matched =
          (not (List.is_empty needles))
          && List.for_all needles ~f:(fun sub -> String.is_substring full ~substring:sub)
        in
        if not matched then
          Stdio.eprintf "(not part of the golden) unexpected refusal for %s: msg=%S full=%s\n%!"
            label msg full;
        matched
    in
    p label ok
  in
  Verdict.case "Solver-level valid-window kernel >= 1 rule (gh-ocannl-2950)" (fun () ->
      (* Direct Stage1 and staged kernel inversion in both bases and equation orientations. *)
      List.iter
        [ ("win = target", false); ("target = win", true) ]
        ~f:(fun (ord, rev_eq) ->
          let mk_eq w t = if rev_eq then eq t w else eq w t in
          let check_inv label ~dilation ~out_d ~target ~got =
            (let k = Row.get_var ~name:"k" () in
             let win = valid_window ~dilation ~kernel:(Row.Var k) out_d in
             let dims = if rev_eq then [ target; win ] else [ win; target ] in
             check_refused (Printf.sprintf "Stage1 inverse %s (%s)" label ord)
               ~substring:(Printf.sprintf "requires kernel size at least 1, got %d" got) ~dims
               (fun () -> ignore (run_stage1 [ mk_eq win target ] : _ * _)));
            let k = Row.get_var ~name:"k" () in
            let win = valid_window ~dilation ~kernel:(Row.Var k) out_d in
            let dims = if rev_eq then [ target; win ] else [ win; target ] in
            check_refused (Printf.sprintf "staged inverse %s (%s)" label ord)
              ~substring:(Printf.sprintf "requires kernel size at least 1, got %d" got) ~dims
              (fun () -> ignore (run_stages [ mk_eq win target ] : _ * _))
          in
          check_inv "4_default<+k = 3_default" ~dilation:1 ~out_d:(plain 4) ~target:(plain 3) ~got:0;
          check_inv "5_default<+k = 3_default" ~dilation:1 ~out_d:(plain 5) ~target:(plain 3)
            ~got:(-1);
          check_inv "4_rgb<+k = 3_default (kernel rule precedes basis conflict)" ~dilation:1
            ~out_d:(rgb 4) ~target:(plain 3) ~got:0;
          check_inv "4_rgb<+k = 3_rgb (same basis)" ~dilation:1 ~out_d:(rgb 4) ~target:(rgb 3)
            ~got:0;
          check_inv "4_rgb<+k = 2_rgb (same basis, k=-1)" ~dilation:1 ~out_d:(rgb 4) ~target:(rgb 2)
            ~got:(-1);
          check_inv "4_rgb<+2*k = 2_default (dilated k=0)" ~dilation:2 ~out_d:(rgb 4)
            ~target:(plain 2) ~got:0;
          check_inv "4_default<+2*k = 2_default (dilated k=0)" ~dilation:2 ~out_d:(plain 4)
            ~target:(plain 2) ~got:0);

      (* Held Dim_size nonpositive kernel targets for default and dilated rgb windows. *)
      (let k = Row.get_var ~name:"k" () in
       let win = valid_window ~kernel:(Row.Var k) (plain 4) in
       check_refused "Dim_size 4_default<+k = 3 refused by kernel rule"
         ~substring:"requires kernel size at least 1, got 0"
         ~dims:[ win; plain 3 ]
         (fun () -> ignore (run_stages [ dim_size win 3 ] : _ * _)));
      (let k = Row.get_var ~name:"k" () in
       let win = valid_window ~dilation:2 ~kernel:(Row.Var k) (rgb 4) in
       check_refused "Dim_size 4_rgb<+2*k = 2 refused by kernel rule"
         ~substring:"requires kernel size at least 1, got 0"
         ~dims:[ win; plain 2 ]
         (fun () -> ignore (run_stages [ dim_size win 2 ] : _ * _)));

      (* Forward literal k=0 and k=-1 evaluation in both orientations and both bases. *)
      List.iter
        [ ("win = target", false); ("target = win", true) ]
        ~f:(fun (ord, rev_eq) ->
          let mk_eq w t = if rev_eq then eq t w else eq w t in
          let check_fwd label ~out_d ~k_dim ~target ~got =
            let win = valid_window ~kernel:k_dim out_d in
            let dims = if rev_eq then [ target; win ] else [ win; target ] in
            check_refused (Printf.sprintf "Stage1 forward %s (%s)" label ord)
              ~substring:(Printf.sprintf "requires kernel size at least 1, got %d" got) ~dims
              (fun () -> ignore (run_stage1 [ mk_eq win target ] : _ * _))
          in
          check_fwd "4_default<+0_default = 3_default" ~out_d:(plain 4) ~k_dim:(plain 0)
            ~target:(plain 3) ~got:0;
          check_fwd "5_default<+(-1)_default = 3_default" ~out_d:(plain 5) ~k_dim:(plain (-1))
            ~target:(plain 3) ~got:(-1);
          check_fwd "4_rgb<+0_rgb = 3_rgb" ~out_d:(rgb 4) ~k_dim:(rgb 0) ~target:(rgb 3) ~got:0;
          check_fwd "4_rgb<+0_default = 3_rgb" ~out_d:(rgb 4) ~k_dim:(plain 0) ~target:(rgb 3)
            ~got:0);

      (* Reverse-for-output with solved non-positive kernel and open output refuses before solving
         output. *)
      List.iter
        [ ("win = input", false); ("input = win", true) ]
        ~f:(fun (ord, rev_eq) ->
          let mk_eq w t = if rev_eq then eq t w else eq w t in
          check_refused_msg (Printf.sprintf "reverse-for-output i<+0 = 3 (%s)" ord)
            ~needles:[ "requires kernel size at least 1, got 0"; "input extent 3" ] (fun () ->
              let i = Row.get_var ~name:"i" () in
              ignore
                (run_stage1 [ mk_eq (valid_window ~kernel:(plain 0) (Row.Var i)) (plain 3) ]
                  : _ * _));
          check_refused_msg (Printf.sprintf "reverse-for-output i<+(-1) = 7 (%s)" ord)
            ~needles:[ "requires kernel size at least 1, got -1"; "input extent 7" ] (fun () ->
              let i = Row.get_var ~name:"i" () in
              ignore
                (run_stage1 [ mk_eq (valid_window ~kernel:(plain (-1)) (Row.Var i)) (plain 7) ]
                  : _ * _));
          check_refused_msg (Printf.sprintf "reverse-for-output i<+0_rgb = 3_rgb (%s)" ord)
            ~needles:[ "requires kernel size at least 1, got 0"; "input extent 3" ] (fun () ->
              let i = Row.get_var ~name:"i" () in
              ignore
                (run_stage1 [ mk_eq (valid_window ~kernel:(rgb 0) (Row.Var i)) (rgb 3) ] : _ * _)));

      (* Substitution into a stored window (s_dim_one) and immediate refusal when k=0 arrives first,
         with k marked emptiable so stated_zero does not mask the valid-window rule. *)
      List.iter
        [ ("default", plain 4, plain 0, "conv(i+0)"); ("rgb", rgb 4, rgb 0, "conv(i+rgb=0)") ]
        ~f:(fun (bname, d4, d0, open_win_str) ->
          List.iter
            [
              ( "i first then k=0",
                true,
                [ "requires kernel size at least 1, got 0"; "output extent 4"; "input extent 3" ] );
              ("k=0 first then i", false, [ "requires kernel size at least 1, got 0"; open_win_str ]);
            ]
            ~f:(fun (ord, i_first, needles) ->
              check_refused_msg
                (Printf.sprintf "s_dim_one %s (%s) refuses stored window before folding" bname ord)
                ~needles (fun () ->
                  let x = Row.get_var ~name:"x" ()
                  and i = Row.get_var ~name:"i" ()
                  and k = Row.get_var ~name:"k" () in
                  let env =
                    Row.add_zero_permissions ~emptiable_vars:(Set.add Row.dim_var_set_empty k)
                      Row.empty_env
                  in
                  let pending, env =
                    run_stage1 ~env
                      [ eq (Row.Var x) (valid_window ~kernel:(Row.Var k) (Row.Var i)) ]
                  in
                  let step1, step2 =
                    if i_first then ([ eq (Row.Var i) d4 ], [ eq (Row.Var k) d0 ])
                    else ([ eq (Row.Var k) d0 ], [ eq (Row.Var i) d4 ])
                  in
                  let pending, env = run_stage1 ~env (pending @ step1) in
                  ignore (run_stage1 ~env (pending @ step2) : _ * _))));

      (* Open-output, open-input valid window x = i<+0 refuses immediately at Stage1. *)
      List.iter
        [ ("x = i<+0", false); ("i<+0 = x", true) ]
        ~f:(fun (ord, rev_eq) ->
          check_refused_msg (Printf.sprintf "Stage1 open window %s refuses before binding" ord)
            ~needles:[ "requires kernel size at least 1, got 0" ] (fun () ->
              let x = Row.get_var ~name:"x" () and i = Row.get_var ~name:"i" () in
              let c =
                if rev_eq then eq (valid_window ~kernel:(plain 0) (Row.Var i)) (Row.Var x)
                else eq (Row.Var x) (valid_window ~kernel:(plain 0) (Row.Var i))
              in
              ignore (run_stage1 [ c ] : _ * _)));

      (* Window-pair arms with non-positive solved kernel refuse immediately at Stage1. *)
      check_refused_msg "Stage1 valid/valid pair o1<+0 = o2<+3 refuses"
        ~needles:[ "requires kernel size at least 1, got 0" ] (fun () ->
          let o1 = Row.get_var ~name:"o1" () and o2 = Row.get_var ~name:"o2" () in
          ignore
            (run_stage1
               [
                 eq
                   (valid_window ~kernel:(plain 0) (Row.Var o1))
                   (valid_window ~kernel:(plain 3) (Row.Var o2));
               ]
              : _ * _));
      check_refused_msg "Stage1 padded/valid pair 2*o1 = o2<+0 refuses"
        ~needles:[ "requires kernel size at least 1, got 0" ] (fun () ->
          let o1 = Row.get_var ~name:"o1" () and o2 = Row.get_var ~name:"o2" () in
          ignore
            (run_stage1
               [ eq (stride_dim 2 (Row.Var o1)) (valid_window ~kernel:(plain 0) (Row.Var o2)) ]
              : _ * _));

      (* Row_ineq join_dim forward span checks: two Row_ineq bounds on the same row variable,
         testing both matching-extent (3 vs 4<+0, which would silently collapse to Dim 3) and
         differing-extent (5 vs 4<+0 and 5<+3 vs 4<+0, which would demote to broadcast top). *)
      let check_join_dim label other_dim =
        check_refused_msg label ~needles:[ "requires kernel size at least 1, got 0" ] (fun () ->
            let r = Row.get_row_var () in
            let r_var =
              { Row.beg_dims = []; dims = []; bcast = Row.Row_var r; prov = Row.empty_provenance }
            in
            let mk_row d =
              {
                Row.beg_dims = [];
                dims = [ d ];
                bcast = Row.Broadcastable;
                prov = Row.empty_provenance;
              }
            in
            let bad_win = valid_window ~kernel:(plain 0) (plain 4) in
            ignore
              (run_stage1
                 [
                   Row.Row_ineq { res = mk_row other_dim; opnd = r_var; origin };
                   Row.Row_ineq { res = mk_row bad_win; opnd = r_var; origin };
                 ]
                : _ * _))
      in
      check_join_dim "Row_ineq join_dim refuses [4<+0] against matching [3]" (plain 3);
      check_join_dim "Row_ineq join_dim refuses [4<+0] against differing [5]" (plain 5);
      check_join_dim "Row_ineq join_dim refuses [4<+0] against [5<+3]"
        (valid_window ~kernel:(plain 3) (plain 5));

      (* Whole-extent At_least_dim constraint on a concrete non-positive valid window refuses via
         solved_extent_of_dim ~check_valid_window:true. *)
      check_refused_msg "Dim_constr At_least_dim 3 on concrete 4<+0 refuses"
        ~needles:[ "requires kernel size at least 1, got 0"; "output extent 4"; "input extent 3" ]
        (fun () ->
          ignore
            (run_stage1
               [
                 Row.Dim_constr
                   {
                     d = valid_window ~kernel:(plain 0) (plain 4);
                     constr = Row.At_least_dim { d_min = 3; sites = [] };
                     origin;
                   };
               ]
              : _ * _));

      (* Concrete invalid windows through nested concrete Concat kernels, Row_eq middle absorption,
         Dim_ineq reflexivity / broadcast-top discharge, and closed / single open Row_ineq cannot
         bypass the solver rule. *)
      check_refused_msg "Dim_eq x = 4<+(0^0) refuses nested concrete zero Concat kernel"
        ~needles:[ "requires kernel size at least 1, got 0"; "output extent 4"; "input extent 3" ]
        (fun () ->
          let x = Row.get_var ~name:"x" () in
          ignore
            (run_stage1
               [ eq (Row.Var x) (valid_window ~kernel:(Row.Concat [ plain 0; plain 0 ]) (plain 4)) ]
              : _ * _));
      check_refused_msg "Dim_eq x = i<+(0^0) refuses nested concrete zero Concat kernel over open i"
        ~needles:[ "requires kernel size at least 1, got 0" ] (fun () ->
          let x = Row.get_var ~name:"x" () and i = Row.get_var ~name:"i" () in
          ignore
            (run_stage1
               [
                 eq (Row.Var x) (valid_window ~kernel:(Row.Concat [ plain 0; plain 0 ]) (Row.Var i));
               ]
              : _ * _));
      let mk_closed_row ds =
        { Row.beg_dims = []; dims = ds; bcast = Row.Broadcastable; prov = Row.empty_provenance }
      in
      let mk_var_row r =
        { Row.beg_dims = []; dims = []; bcast = Row.Row_var r; prov = Row.empty_provenance }
      in
      check_refused_msg "Row_eq bare row var = [4<+0] refuses before binding Solved_row"
        ~needles:[ "requires kernel size at least 1, got 0" ] (fun () ->
          let r = Row.get_row_var () in
          ignore
            (run_stage1
               [
                 Row.Row_eq
                   {
                     r1 = mk_var_row r;
                     r2 = mk_closed_row [ valid_window ~kernel:(plain 0) (plain 4) ];
                     origin;
                   };
               ]
              : _ * _));
      check_refused_msg "Row_eq bare row var = [4<+(0^0)] refuses before binding Solved_row"
        ~needles:[ "requires kernel size at least 1, got 0" ] (fun () ->
          let r = Row.get_row_var () in
          ignore
            (run_stage1
               [
                 Row.Row_eq
                   {
                     r1 = mk_var_row r;
                     r2 =
                       mk_closed_row
                         [ valid_window ~kernel:(Row.Concat [ plain 0; plain 0 ]) (plain 4) ];
                     origin;
                   };
               ]
              : _ * _));
      check_refused_msg "Dim_ineq 4<+0 ⊑ 1_(bcast_if_1) refuses before broadcast-top discharge"
        ~needles:[ "requires kernel size at least 1, got 0" ] (fun () ->
          ignore
            (run_stage1
               [
                 Row.Dim_ineq
                   {
                     res = valid_window ~kernel:(plain 0) (plain 4);
                     opnd = top_1 ();
                     from_ = Sexp.List [];
                     origin;
                   };
               ]
              : _ * _));
      check_refused_msg "Dim_ineq 4<+0 ⊑ 4<+0 refuses before reflexive discharge"
        ~needles:[ "requires kernel size at least 1, got 0" ] (fun () ->
          let bad = valid_window ~kernel:(plain 0) (plain 4) in
          ignore
            (run_stage1 [ Row.Dim_ineq { res = bad; opnd = bad; from_ = Sexp.List []; origin } ]
              : _ * _));
      check_refused_msg "closed Row_ineq [4<+0] ⊑ [1_(bcast_if_1)] refuses"
        ~needles:[ "requires kernel size at least 1, got 0" ] (fun () ->
          ignore
            (run_stage1
               [
                 Row.Row_ineq
                   {
                     res = mk_closed_row [ valid_window ~kernel:(plain 0) (plain 4) ];
                     opnd = mk_closed_row [ top_1 () ];
                     origin;
                   };
               ]
              : _ * _));
      check_refused_msg "single open Row_ineq [4<+0] ⊑ r refuses before recording GLB"
        ~needles:[ "requires kernel size at least 1, got 0" ] (fun () ->
          let r = Row.get_row_var () in
          ignore
            (run_stage1
               [
                 Row.Row_ineq
                   {
                     res = mk_closed_row [ valid_window ~kernel:(plain 0) (plain 4) ];
                     opnd = mk_var_row r;
                     origin;
                   };
               ]
              : _ * _));

      (* Confirm-round concrete-kernel and discharge controls (gh-ocannl-2950): concrete Affine
         kernel, Row_eq / Row_ineq equal_row & closed-row alignment discharge, and late substitution
         into stored Solved_row / Solved_dim bindings while the window output remains open. *)
      List.iter
        [ ("x = win", false); ("win = x", true) ]
        ~f:(fun (ord, rev_eq) ->
          check_refused_msg
            (Printf.sprintf "Dim_eq (%s) refuses concrete Affine zero kernel 4<+(2*0)" ord)
            ~needles:
              [ "requires kernel size at least 1, got 0"; "output extent 4"; "input extent 3" ]
            (fun () ->
              let x = Row.get_var ~name:"x" () in
              let win = valid_window ~kernel:(stride_dim 2 (plain 0)) (plain 4) in
              let c = if rev_eq then eq win (Row.Var x) else eq (Row.Var x) win in
              ignore (run_stage1 [ c ] : _ * _)));
      check_refused_msg "Row_eq ([4<+0], [4<+0]) refuses before equal_row discharge"
        ~needles:[ "requires kernel size at least 1, got 0" ] (fun () ->
          let bad = valid_window ~kernel:(plain 0) (plain 4) in
          ignore
            (run_stage1
               [ Row.Row_eq { r1 = mk_closed_row [ bad ]; r2 = mk_closed_row [ bad ]; origin } ]
              : _ * _));
      check_refused_msg "Row_ineq ([4<+0], [4<+0]) refuses before equal_row discharge"
        ~needles:[ "requires kernel size at least 1, got 0" ] (fun () ->
          let bad = valid_window ~kernel:(plain 0) (plain 4) in
          ignore
            (run_stage1
               [
                 Row.Row_ineq { res = mk_closed_row [ bad ]; opnd = mk_closed_row [ bad ]; origin };
               ]
              : _ * _));
      List.iter
        [ ("[4<+0] ⊑ []", true); ("[] ⊑ [4<+0]", false) ]
        ~f:(fun (ord, bad_on_res) ->
          check_refused_msg
            (Printf.sprintf "closed Row_ineq %s refuses before closed-row alignment drops axis" ord)
            ~needles:[ "requires kernel size at least 1, got 0" ] (fun () ->
              let bad = mk_closed_row [ valid_window ~kernel:(plain 0) (plain 4) ]
              and empty = mk_closed_row [] in
              let c =
                if bad_on_res then Row.Row_ineq { res = bad; opnd = empty; origin }
                else Row.Row_ineq { res = empty; opnd = bad; origin }
              in
              ignore (run_stage1 [ c ] : _ * _)));
      List.iter
        [ ("Row_eq first then k=-1", true); ("k=-1 first then Row_eq", false) ]
        ~f:(fun (ord, row_first) ->
          check_refused_msg
            (Printf.sprintf "late substitution into Solved_row [i<+k] with open i (%s) refuses" ord)
            ~needles:[ "requires kernel size at least 1, got -1" ] (fun () ->
              let r = Row.get_row_var ()
              and i = Row.get_var ~name:"i" ()
              and k = Row.get_var ~name:"k" () in
              let c_row =
                Row.Row_eq
                  {
                    r1 = mk_var_row r;
                    r2 = mk_closed_row [ valid_window ~kernel:(Row.Var k) (Row.Var i) ];
                    origin;
                  }
              and c_k = eq (Row.Var k) (plain (-1)) in
              let first, second = if row_first then (c_row, c_k) else (c_k, c_row) in
              let pending, env = run_stage1 [ first ] in
              ignore (run_stage1 ~env (pending @ [ second ]) : _ * _)));
      (* Stored-dimension late substitution (Boundary 2): bind x to Concat [i<+k; 1], verify no
         pending equation remains and env stores the Concat, then solve k = -1 with i still open. *)
      let check_stored_dim_late_sub ~dim_first =
        let ord = if dim_first then "Dim_eq first then k=-1" else "k=-1 first then Dim_eq" in
        let x = Row.get_var ~name:"x" ()
        and i = Row.get_var ~name:"i" ()
        and k = Row.get_var ~name:"k" () in
        let composite = Row.Concat [ valid_window ~kernel:(Row.Var k) (Row.Var i); plain 1 ] in
        let c_dim = eq (Row.Var x) composite and c_k = eq (Row.Var k) (plain (-1)) in
        if dim_first then (
          let pending, env = run_stage1 [ c_dim ] in
          let stored_concat =
            match Row.get_dim_from_env env x with Some (Row.Concat _) -> true | _ -> false
          in
          p "Dim_eq x = (i<+k)^1 stores Concat in env.dim_env with no pending equation"
            (no_pending pending && stored_concat);
          check_refused_msg
            (Printf.sprintf "late substitution into Solved_dim (i<+k)^1 with open i (%s) refuses"
               ord) ~needles:[ "requires kernel size at least 1, got -1" ] (fun () ->
              ignore (run_stage1 ~env [ c_k ] : _ * _)))
        else
          check_refused_msg
            (Printf.sprintf "late substitution into Solved_dim (i<+k)^1 with open i (%s) refuses"
               ord) ~needles:[ "requires kernel size at least 1, got -1" ] (fun () ->
              let pending, env = run_stage1 [ c_k ] in
              ignore (run_stage1 ~env (pending @ [ c_dim ]) : _ * _))
      in
      check_stored_dim_late_sub ~dim_first:true;
      check_stored_dim_late_sub ~dim_first:false;

      (* Nested valid window inside a padded window's kernel subtree: s_dim_one validates concrete
         nested kernels before padded identity (stride 1) or solved padded (stride 2) folding
         discards conv, while producer-reachable aliasing (v = 2<+p with P_s(4, kernel = v), the
         only way Shape.affine_dim_of_spec can nest a valid window in a padded kernel) remains in
         Solved_dim and still refuses late p = -1 via Boundary 2a even after P_s folds. Padded
         windows' own zero-kernel exemption is preserved. *)
      let padded_window ~stride ~kernel over =
        Row.Affine
          {
            stride;
            over;
            conv = Some { dilation = 1; kernel; use_padding = true };
            stride_offset = 0;
          }
      in
      List.iter [ 1; 2 ] ~f:(fun stride ->
          check_refused_msg
            (Printf.sprintf
               "padded stride-%d fold validates nested valid window i<+k after k=-1 in subst_dim"
               stride) ~needles:[ "requires kernel size at least 1, got -1" ] (fun () ->
              let x = Row.get_var ~name:"x" ()
              and i = Row.get_var ~name:"i" ()
              and k = Row.get_var ~name:"k" () in
              let pending, env = run_stage1 [ eq (Row.Var k) (plain (-1)) ] in
              let nested =
                padded_window ~stride
                  ~kernel:(valid_window ~kernel:(Row.Var k) (Row.Var i))
                  (plain 4)
              in
              ignore (run_stage1 ~env (pending @ [ eq (Row.Var x) nested ]) : _ * _));
          check_refused_msg
            (Printf.sprintf
               "producer-reachable v = 2<+p with P_%d(4, kernel=v) in Dim_eq refuses late p=-1"
               stride) ~needles:[ "requires kernel size at least 1, got -1" ] (fun () ->
              let x = Row.get_var ~name:"x" ()
              and v = Row.get_var ~name:"v" ()
              and p_var = Row.get_var ~name:"p" () in
              let pending, env =
                run_stage1
                  [
                    eq (Row.Var v) (valid_window ~kernel:(Row.Var p_var) (plain 2));
                    eq (Row.Var x) (padded_window ~stride ~kernel:(Row.Var v) (plain 4));
                  ]
              in
              let folded_x = has_dim env x (Printf.sprintf "%d_default" (4 * stride)) in
              p
                (Printf.sprintf "producer-reachable v = 2<+p with P_%d(4, kernel=v) folds x to %d"
                   stride (4 * stride))
                folded_x;
              ignore (run_stage1 ~env (pending @ [ eq (Row.Var p_var) (plain (-1)) ]) : _ * _));
          check_refused_msg
            (Printf.sprintf
               "producer-reachable v = (2<+p)^1 with P_%d(4, kernel=v) in Solved_dim refuses late \
                p=-1"
               stride) ~needles:[ "requires kernel size at least 1, got -1" ] (fun () ->
              let x = Row.get_var ~name:"x" ()
              and v = Row.get_var ~name:"v" ()
              and p_var = Row.get_var ~name:"p" () in
              let pending, env =
                run_stage1
                  [
                    eq (Row.Var v)
                      (Row.Concat [ valid_window ~kernel:(Row.Var p_var) (plain 2); plain 1 ]);
                    eq (Row.Var x) (padded_window ~stride ~kernel:(Row.Var v) (plain 4));
                  ]
              in
              let folded_x = has_dim env x (Printf.sprintf "%d_default" (4 * stride)) in
              p
                (Printf.sprintf
                   "producer-reachable v = (2<+p)^1 with P_%d(4, kernel=v) folds x to %d with no \
                    pending eq"
                   stride (4 * stride))
                (no_pending pending && folded_x);
              ignore (run_stage1 ~env [ eq (Row.Var p_var) (plain (-1)) ] : _ * _));
          check_refused_msg
            (Printf.sprintf
               "producer-reachable v = 2<+p with P_%d(4, kernel=v) in Solved_row refuses late p=-1"
               stride) ~needles:[ "requires kernel size at least 1, got -1" ] (fun () ->
              let r = Row.get_row_var ()
              and v = Row.get_var ~name:"v" ()
              and p_var = Row.get_var ~name:"p" () in
              let nested = padded_window ~stride ~kernel:(Row.Var v) (plain 4) in
              let pending, env =
                run_stage1
                  [
                    eq (Row.Var v) (valid_window ~kernel:(Row.Var p_var) (plain 2));
                    Row.Row_eq { r1 = mk_var_row r; r2 = mk_closed_row [ nested ]; origin };
                  ]
              in
              ignore (run_stage1 ~env (pending @ [ eq (Row.Var p_var) (plain (-1)) ]) : _ * _)));
      let x = Row.get_var ~name:"x" () in
      let pending, env =
        run_stage1 [ eq (Row.Var x) (padded_window ~stride:1 ~kernel:(plain 0) (plain 4)) ]
      in
      p "padded window own zero-kernel exemption preserved (padded stride-1 4<+0 = 4)"
        (no_pending pending && has_dim env x "4_default");

      (* Confirm-3 multi-variable and post-flank controls (gh-ocannl-2950): subst_dim separates pure
         substitution from simplification so variable-ID order never drops a concrete invalid inner
         window, and unify_row validates post-flank absorbed axes before solve_row. *)
      List.iter [ 1; 2 ] ~f:(fun stride ->
          List.iter
            [ ("i allocated before k", true); ("k allocated before i", false) ]
            ~f:(fun (ord, i_first) ->
              check_refused_msg
                (Printf.sprintf
                   "subst_dim multi-var padded stride-%d (%s, i=4 & k=-1) refuses before folding"
                   stride ord) ~needles:[ "requires kernel size at least 1, got -1" ] (fun () ->
                  let i, k =
                    if i_first then
                      let i = Row.get_var ~name:"i" () in
                      let k = Row.get_var ~name:"k" () in
                      (i, k)
                    else
                      let k = Row.get_var ~name:"k" () in
                      let i = Row.get_var ~name:"i" () in
                      (i, k)
                  in
                  let x = Row.get_var ~name:"x" () in
                  let pending, env =
                    run_stage1 [ eq (Row.Var i) (plain 4); eq (Row.Var k) (plain (-1)) ]
                  in
                  let nested =
                    padded_window ~stride
                      ~kernel:(valid_window ~kernel:(Row.Var k) (Row.Var i))
                      (plain 4)
                  in
                  ignore (run_stage1 ~env (pending @ [ eq (Row.Var x) nested ]) : _ * _))));
      (* Post-flank substitution before solve_row: Row_eq ([k; ..r..], [-1; i<+k]) and its trailing
         and reversed orientations refuse before storing [i<+(-1)]. *)
      List.iter
        [
          ("leading flank r1=r2", true, false);
          ("leading flank r2=r1", true, true);
          ("trailing flank r1=r2", false, false);
          ("trailing flank r2=r1", false, true);
        ]
        ~f:(fun (ord, leading, rev_eq) ->
          check_refused_msg
            (Printf.sprintf "post-flank Row_eq (%s) refuses before solve_row stores [i<+(-1)]" ord)
            ~needles:[ "requires kernel size at least 1, got -1" ] (fun () ->
              let r = Row.get_row_var ()
              and i = Row.get_var ~name:"i" ()
              and k = Row.get_var ~name:"k" () in
              let win = valid_window ~kernel:(Row.Var k) (Row.Var i) in
              let open_r, closed_r =
                if leading then
                  ( {
                      Row.beg_dims = [ Row.Var k ];
                      dims = [];
                      bcast = Row.Row_var r;
                      prov = Row.empty_provenance;
                    },
                    {
                      Row.beg_dims = [ plain (-1); win ];
                      dims = [];
                      bcast = Row.Broadcastable;
                      prov = Row.empty_provenance;
                    } )
                else
                  ( {
                      Row.beg_dims = [];
                      dims = [ Row.Var k ];
                      bcast = Row.Row_var r;
                      prov = Row.empty_provenance;
                    },
                    {
                      Row.beg_dims = [];
                      dims = [ win; plain (-1) ];
                      bcast = Row.Broadcastable;
                      prov = Row.empty_provenance;
                    } )
              in
              let c =
                if rev_eq then Row.Row_eq { r1 = closed_r; r2 = open_r; origin }
                else Row.Row_eq { r1 = open_r; r2 = closed_r; origin }
              in
              ignore (run_stage1 [ c ] : _ * _)));

      (* Identity detection checks k.d = 1 directly rather than effective_kernel_span = 1, so a
         negative kernel whose (k - 1) * dilation wraps to 0 cannot be erased as an identity — both
         when literal and when substituted into a stored window via s_dim_one. *)
      let overflow_dilation = 1 lsl (Int.num_bits - 2) in
      check_refused_msg
        "identity check does not erase k=-3 with overflowing dilation (1 lsl (num_bits - 2))"
        ~needles:[ "requires kernel size at least 1, got -3" ] (fun () ->
          let x = Row.get_var ~name:"x" () in
          ignore
            (run_stage1
               [
                 eq (Row.Var x)
                   (valid_window ~stride:1 ~dilation:overflow_dilation ~kernel:(plain (-3))
                      (plain 4));
               ]
              : _ * _));
      check_refused_msg
        "s_dim_one identity check does not erase substituted k=-3 with overflowing dilation"
        ~needles:[ "requires kernel size at least 1, got -3" ] (fun () ->
          let x = Row.get_var ~name:"x" ()
          and i = Row.get_var ~name:"i" ()
          and k = Row.get_var ~name:"k" () in
          let pending, env =
            run_stage1
              [
                eq (Row.Var x)
                  (valid_window ~stride:1 ~dilation:overflow_dilation ~kernel:(Row.Var k)
                     (Row.Var i));
              ]
          in
          let pending, env = run_stage1 ~env (pending @ [ eq (Row.Var k) (plain (-3)) ]) in
          ignore (run_stage1 ~env (pending @ [ eq (Row.Var i) (plain 4) ]) : _ * _));

      (* Valid window-pair closing regressions for span < 1 pairs (2*o1 = 2*(o2-1)+6 and 4*(o1-1)+2
         = 2*(o2-1)+4, including nested-output Shape_row closure, use-site resolution transfer, and
         unattainable whole-extent At_least_dim minima). *)
      let shape_row_of_dims ds =
        Row.Shape_row
          ( { Row.beg_dims = []; dims = ds; bcast = Row.Broadcastable; prov = Row.empty_provenance },
            origin )
      in
      let check_pair_solved ?env ?(before = []) label ineqs check =
        let ok =
          try
            let pending, env = run_incremental ?env (before @ [ ineqs ]) in
            no_pending pending && check env
          with Row.Shape_error (msg, trace) ->
            Stdio.eprintf "(not part of the golden) %s unexpectedly raised: %s\n%!" label
              (Shape.error_to_string_hum msg trace);
            false
        in
        p label ok
      in
      (* Nested-output unequal-stride pair: 4*(2*x-1)+2 = 2*(y-1)+4 with Shape_row closing x and y
         solves x=1_(bcast_if_1), y=2_default in both equation and row orders. *)
      List.iter
        [ ("w1 = w2", false); ("w2 = w1", true) ]
        ~f:(fun (eq_ord, rev_eq) ->
          List.iter
            [ ("x then y", true); ("y then x", false) ]
            ~f:(fun (row_ord, x_first) ->
              let x = Row.get_var ~name:"x" () and y = Row.get_var ~name:"y" () in
              let w1 = valid_window ~stride:4 ~kernel:(plain 2) (stride_dim 2 (Row.Var x))
              and w2 = valid_window ~stride:2 ~kernel:(plain 4) (Row.Var y) in
              let pair_c = if rev_eq then eq w2 w1 else eq w1 w2 in
              let sr =
                shape_row_of_dims
                  (if x_first then [ Row.Var x; Row.Var y ] else [ Row.Var y; Row.Var x ])
              in
              check_pair_solved
                (Printf.sprintf
                   "nested unequal-stride pair 4*(2*x-1)+2 = 2*(y-1)+4 (%s, %s): x=1_bcast_if_1, \
                    y=2_default"
                   eq_ord row_ord) [ pair_c; sr ] (fun env ->
                  has_dim env x "1_bcast_if_1" && has_dim env y "2_default")));
      (* Use-site resolution transfer across span < 1 pair: 2*x = 2*(y-1)+6 with 4_default ⊑ x,
         Terminal_dim y, and Shape_row [x; y] closes (x, y) = (4, 2) in both equation orders. *)
      List.iter
        [ ("2*x = 2*(y-1)+6", false); ("2*(y-1)+6 = 2*x", true) ]
        ~f:(fun (eq_ord, rev_eq) ->
          let x = Row.get_var ~name:"x" () and y = Row.get_var ~name:"y" () in
          let w1 = stride_dim 2 (Row.Var x)
          and w2 = valid_window ~stride:2 ~kernel:(plain 6) (Row.Var y) in
          let pair_c = if rev_eq then eq w2 w1 else eq w1 w2 in
          check_pair_solved
            (Printf.sprintf
               "use-site transfer across pair (%s) with 4⊑x, Terminal_dim y: x=4_default, \
                y=2_default"
               eq_ord)
            [
              pair_c;
              bound (plain 4) x;
              Row.Terminal_dim (false, Row.Var y, origin);
              shape_row_of_dims [ Row.Var x; Row.Var y ];
            ]
            (fun env -> has_dim env x "4_default" && has_dim env y "2_default"));
      (* Unattainable exact minimum on dependent output: 4*(3*x-1)+2 = 2*(y-1)+4 (y = 6*x-2) with
         At_least_dim 3 on y keeps y waiting for x, solving (x=1_bcast_if_1, y=4_default) in both
         equation orders. *)
      List.iter
        [ ("w1 = w2", false); ("w2 = w1", true) ]
        ~f:(fun (eq_ord, rev_eq) ->
          let x = Row.get_var ~name:"x" () and y = Row.get_var ~name:"y" () in
          let w1 = valid_window ~stride:4 ~kernel:(plain 2) (stride_dim 3 (Row.Var x))
          and w2 = valid_window ~stride:2 ~kernel:(plain 4) (Row.Var y) in
          let pair_c = if rev_eq then eq w2 w1 else eq w1 w2 in
          check_pair_solved
            (Printf.sprintf
               "unattainable exact minimum 4*(3*x-1)+2 = 2*(y-1)+4 with At_least_dim 3 on y (%s): \
                x=1_bcast_if_1, y=4_default"
               eq_ord)
            [
              pair_c;
              Row.Dim_constr
                { d = Row.Var y; constr = Row.At_least_dim { d_min = 3; sites = [] }; origin };
              shape_row_of_dims [ Row.Var x; Row.Var y ];
            ]
            (fun env -> has_dim env x "1_bcast_if_1" && has_dim env y "4_default"));
      (* Confirm-4 and Confirm-5 padded-window extent & closing preservation (gh-ocannl-2950):
         padded windows whose kernel contains an unresolved valid window (2<+p) solve and defer
         extent equations identically to origin/master, preserving closing_dim_dependencies across
         identity, forward, reverse, pair, and shared-claim concatenation equations. *)
      let padded_nested_k ~stride over k =
        padded_window ~stride ~kernel:(valid_window ~kernel:(Row.Var k) (plain 2)) over
      in
      List.iter
        [ ("x = P_1(4)", false); ("P_1(4) = x", true) ]
        ~f:(fun (ord, rev_eq) ->
          let x = Row.get_var ~name:"x" () and k = Row.get_var ~name:"k" () in
          let p1 = padded_nested_k ~stride:1 (plain 4) k in
          let c = if rev_eq then eq p1 (Row.Var x) else eq (Row.Var x) p1 in
          check_pair_solved
            (Printf.sprintf "padded forward with nested 2<+k (%s): x=4_default, k=1_bcast_if_1" ord)
            [ c; shape_row_of_dims [ Row.Var x; Row.Var k ] ]
            (fun env -> has_dim env x "4_default" && has_dim env k "1_bcast_if_1"));
      List.iter
        [ ("P_2(x) = 8", false); ("8 = P_2(x)", true) ]
        ~f:(fun (ord, rev_eq) ->
          let x = Row.get_var ~name:"x" () and k = Row.get_var ~name:"k" () in
          let p2 = padded_nested_k ~stride:2 (Row.Var x) k in
          let c = if rev_eq then eq (plain 8) p2 else eq p2 (plain 8) in
          check_pair_solved
            (Printf.sprintf "padded reverse with nested 2<+k (%s): x=4_default, k=1_bcast_if_1" ord)
            [ c; shape_row_of_dims [ Row.Var x; Row.Var k ] ]
            (fun env -> has_dim env x "4_default" && has_dim env k "1_bcast_if_1"));
      List.iter
        [ ("P_4(x) = 2*y", false); ("2*y = P_4(x)", true) ]
        ~f:(fun (ord, rev_eq) ->
          let x = Row.get_var ~name:"x" ()
          and y = Row.get_var ~name:"y" ()
          and k = Row.get_var ~name:"k" () in
          let p4 = padded_nested_k ~stride:4 (Row.Var x) k in
          let rhs = stride_dim 2 (Row.Var y) in
          let c = if rev_eq then eq rhs p4 else eq p4 rhs in
          check_pair_solved
            (Printf.sprintf
               "padded pair with nested 2<+k (%s): x=1_bcast_if_1, y=2_default, k=1_bcast_if_1" ord)
            [ c; shape_row_of_dims [ Row.Var x; Row.Var y; Row.Var k ] ]
            (fun env ->
              has_dim env x "1_bcast_if_1" && has_dim env y "2_default"
              && has_dim env k "1_bcast_if_1"));
      (* Confirm-5 deferred-equation closing regressions: identity P_1(x) = 4<+k, forward P_2(4) =
         i<+k, reverse P_2(i<+k) = 16, and shared-claim concat P_1(Concat [x; 4_rgb]) = Concat [y;
         2_rgb]. *)
      List.iter
        [ ("P_1(x) = 4<+k", false); ("4<+k = P_1(x)", true) ]
        ~f:(fun (ord, rev_eq) ->
          let x = Row.get_var ~name:"x" ()
          and k = Row.get_var ~name:"k" ()
          and p_var = Row.get_var ~name:"p" () in
          let lhs = padded_nested_k ~stride:1 (Row.Var x) p_var
          and rhs = valid_window ~kernel:(Row.Var k) (plain 4) in
          let c = if rev_eq then eq rhs lhs else eq lhs rhs in
          check_pair_solved
            (Printf.sprintf
               "padded identity closing (%s): x=4_default, k=1_bcast_if_1, p=1_bcast_if_1" ord)
            [ c; shape_row_of_dims [ Row.Var x; Row.Var k; Row.Var p_var ] ]
            (fun env ->
              has_dim env x "4_default" && has_dim env k "1_bcast_if_1"
              && has_dim env p_var "1_bcast_if_1"));
      List.iter
        [ ("P_2(4) = i<+k", false); ("i<+k = P_2(4)", true) ]
        ~f:(fun (ord, rev_eq) ->
          let i = Row.get_var ~name:"i" ()
          and k = Row.get_var ~name:"k" ()
          and p_var = Row.get_var ~name:"p" () in
          let lhs = padded_nested_k ~stride:2 (plain 4) p_var
          and rhs = valid_window ~kernel:(Row.Var k) (Row.Var i) in
          let c = if rev_eq then eq rhs lhs else eq lhs rhs in
          check_pair_solved
            (Printf.sprintf
               "padded forward closing (%s): i=1_bcast_if_1, k=8_default, p=1_bcast_if_1" ord)
            [ c; shape_row_of_dims [ Row.Var i; Row.Var k; Row.Var p_var ] ]
            (fun env ->
              has_dim env i "1_bcast_if_1" && has_dim env k "8_default"
              && has_dim env p_var "1_bcast_if_1"));
      List.iter
        [ ("P_2(i<+k) = 16", false); ("16 = P_2(i<+k)", true) ]
        ~f:(fun (ord, rev_eq) ->
          let i = Row.get_var ~name:"i" ()
          and k = Row.get_var ~name:"k" ()
          and p_var = Row.get_var ~name:"p" () in
          let lhs = padded_nested_k ~stride:2 (valid_window ~kernel:(Row.Var k) (Row.Var i)) p_var
          and rhs = plain 16 in
          let c = if rev_eq then eq rhs lhs else eq lhs rhs in
          check_pair_solved
            (Printf.sprintf
               "padded reverse closing (%s): i=1_bcast_if_1, k=8_default, p=1_bcast_if_1" ord)
            [ c; shape_row_of_dims [ Row.Var i; Row.Var k; Row.Var p_var ] ]
            (fun env ->
              has_dim env i "1_bcast_if_1" && has_dim env k "8_default"
              && has_dim env p_var "1_bcast_if_1"));
      List.iter
        [ ("P_1(x^4_rgb) = y^2_rgb", false); ("y^2_rgb = P_1(x^4_rgb)", true) ]
        ~f:(fun (ord, rev_eq) ->
          let x = Row.get_var ~name:"x" ()
          and y = Row.get_var ~name:"y" ()
          and p_var = Row.get_var ~name:"p" () in
          let lhs = padded_nested_k ~stride:1 (Row.Concat [ Row.Var x; rgb 4 ]) p_var
          and rhs = Row.Concat [ Row.Var y; rgb 2 ] in
          let c = if rev_eq then eq rhs lhs else eq lhs rhs in
          check_pair_solved
            (Printf.sprintf
               "padded shared-claim concat closing (%s): x=1_bcast_if_1, y=3_rgb, p=1_bcast_if_1"
               ord)
            [ c; shape_row_of_dims [ Row.Var x; Row.Var y; Row.Var p_var ] ]
            (fun env ->
              has_dim env x "1_bcast_if_1" && has_dim env y "3_rgb"
              && has_dim env p_var "1_bcast_if_1"));

      (* Nested window-pair orientation preservation (gh-ocannl-2950): when an outer reduction
         produces a Window_pair_offset against a nested plain stride or valid window of equal
         stride, keep origin/master's plain/padded-first and valid/valid operand ordering so the
         same variable closes first in both outer equation orders. *)
      List.iter
        [ ("w1 = w2", false); ("w2 = w1", true) ]
        ~f:(fun (eq_ord, rev_eq) ->
          let x = Row.get_var ~name:"x" () and y = Row.get_var ~name:"y" () in
          let w1 = valid_window ~stride:4 ~kernel:(plain 2) (Row.Var x)
          and w2 = valid_window ~stride:2 ~kernel:(plain 4) (stride_dim 2 (Row.Var y)) in
          let pair_c = if rev_eq then eq w2 w1 else eq w1 w2 in
          check_pair_solved
            (Printf.sprintf
               "nested pair with plain stride 4*(x-1)+2 = 2*(2*y-1)+4 (%s): x=2_default, \
                y=1_bcast_if_1"
               eq_ord)
            [ pair_c; shape_row_of_dims [ Row.Var x; Row.Var y ] ]
            (fun env -> has_dim env x "2_default" && has_dim env y "1_bcast_if_1"));
      List.iter
        [ ("w1 = w2", false); ("w2 = w1", true) ]
        ~f:(fun (eq_ord, rev_eq) ->
          let x = Row.get_var ~name:"x" () and y = Row.get_var ~name:"y" () in
          let w1 = valid_window ~stride:4 ~kernel:(plain 2) (Row.Var x)
          and w2 =
            valid_window ~stride:2 ~kernel:(plain 4)
              (valid_window ~stride:2 ~kernel:(plain 4) (Row.Var y))
          in
          let pair_c = if rev_eq then eq w2 w1 else eq w1 w2 in
          check_pair_solved
            (Printf.sprintf
               "nested pair with valid window 4*(x-1)+2 = 2*(2*(y-1)+4-1)+4 (%s): x=3_default, \
                y=1_bcast_if_1"
               eq_ord)
            [ pair_c; shape_row_of_dims [ Row.Var x; Row.Var y ] ]
            (fun env -> has_dim env x "3_default" && has_dim env y "1_bcast_if_1"));
      (* Bounded termination control (no settling livelock): 4*(3*x-1)+2 = 2*(y-1)+4 with
         Terminal_dim (true, Var y, origin) and Shape_row [x; y] terminates cleanly under
         Bounded_run in both equation orders, matching origin/master. *)
      List.iter
        [ ("w1 = w2", false); ("w2 = w1", true) ]
        ~f:(fun (eq_ord, rev_eq) ->
          let label =
            Printf.sprintf
              "nested pair 4*(3*x-1)+2 = 2*(y-1)+4 with Terminal_dim (true, y) (%s): terminates \
               cleanly with x=1_bcast_if_1, y=4_default"
              eq_ord
          in
          let ok =
            Bounded_run.run label (fun () ->
                let x = Row.get_var ~name:"x" () and y = Row.get_var ~name:"y" () in
                let w1 = valid_window ~stride:4 ~kernel:(plain 2) (stride_dim 3 (Row.Var x))
                and w2 = valid_window ~stride:2 ~kernel:(plain 4) (Row.Var y) in
                let pair_c = if rev_eq then eq w2 w1 else eq w1 w2 in
                let pending, env =
                  run_stages
                    [
                      pair_c;
                      Row.Terminal_dim (true, Row.Var y, origin);
                      shape_row_of_dims [ Row.Var x; Row.Var y ];
                    ]
                in
                no_pending pending && has_dim env x "1_bcast_if_1" && has_dim env y "4_default")
          in
          p label ok);
      (* Named-parameter provenance transfer via record_dim_solution: 2*x = 2*(y-1)+6 with named
         Terminal_dim (true, Var y) and unnamed Terminal_dim (true, Var x) preserves the uncapped
         parameter name in the unresolved-parameter refusal in both equation orders. *)
      let named_param_origin : Row.constraint_origin =
        {
          lhs_name = "pair_param";
          lhs_kind = `Output;
          rhs_name = Row.param_origin_rhs;
          rhs_kind = `Output;
          operation = Some "set_terminal";
        }
      in
      List.iter
        [ ("2*x = 2*(y-1)+6", false); ("2*(y-1)+6 = 2*x", true) ]
        ~f:(fun (eq_ord, rev_eq) ->
          check_refused_msg
            (Printf.sprintf
               "named parameter provenance across pair (%s) names pair_param in refusal" eq_ord)
            ~needles:[ "pair_param" ] (fun () ->
              let x = Row.get_var ~name:"x" () and y = Row.get_var ~name:"y" () in
              let w1 = stride_dim 2 (Row.Var x)
              and w2 = valid_window ~stride:2 ~kernel:(plain 6) (Row.Var y) in
              let pair_c = if rev_eq then eq w2 w1 else eq w1 w2 in
              ignore
                (run_stages
                   [
                     pair_c;
                     Row.Terminal_dim (true, Row.Var y, [ named_param_origin ]);
                     Row.Terminal_dim (true, Row.Var x, []);
                     shape_row_of_dims [ Row.Var x; Row.Var y ];
                   ]
                  : _ * _)));
      (* A fixed index on the dependent extent must size the open output before closing
         (gh-ocannl-3003). Check the least feasible pair, including a skipped stride residue. *)
      let minimum d d_min =
        Row.Dim_constr { d; constr = Row.At_least_dim { d_min; sites = [] }; origin }
      in
      let discardable_env x =
        Row.add_zero_permissions ~discardable_vars:(Set.add Row.dim_var_set_empty x) Row.empty_env
      in
      let check_minimum ?(discardable = false) label w1 w2 d_min expected_x expected_y =
        List.iter [ false; true ] ~f:(fun rev_eq ->
            List.iter [ false; true ] ~f:(fun rev_row ->
                let x = Row.get_var ~name:"x" () and y = Row.get_var ~name:"y" () in
                let lhs = w1 (Row.Var x) and rhs = w2 (Row.Var y) in
                let dims = [ Row.Var x; Row.Var y ] in
                let env = if discardable then discardable_env x else Row.empty_env in
                check_pair_solved ~env
                  (Printf.sprintf "%s, y >= %d (%s, %s) gives x=%s, y=%s" label d_min
                     (if rev_eq then "rhs first" else "lhs first")
                     (if rev_row then "y first" else "x first")
                     expected_x expected_y)
                  [
                    (if rev_eq then eq rhs lhs else eq lhs rhs);
                    minimum (Row.Var y) d_min;
                    shape_row_of_dims (if rev_row then List.rev dims else dims);
                  ]
                  (fun env -> has_dim env x expected_x && has_dim env y expected_y)))
      in
      let window stride span over = valid_window ~stride ~kernel:(plain span) over in
      (* At a stated zero the whole extent is 3. Only the higher minimum rules it out. *)
      List.iter [ `Zero_first; `Minimum_first; `Later_zero ] ~f:(fun order ->
          let x = Row.get_var ~name:"x" () and y = Row.get_var ~name:"y" () in
          let zero = eq (Row.Var x) (plain 0) in
          let batches d_min =
            let whole = [ eq (Row.Var y) (window 2 5 (Row.Var x)); minimum (Row.Var y) d_min ] in
            match order with
            | `Zero_first -> [ zero :: whole ]
            | `Minimum_first -> [ whole @ [ zero ] ]
            | `Later_zero -> [ whole; [ zero ] ]
          in
          let label, refusal =
            match order with
            | `Zero_first -> ("zero first", "At_least_dim constraint failed, expected 4")
            | `Minimum_first -> ("minimum first", "is sized 0")
            | `Later_zero -> ("later zero", "is sized 0")
          in
          let env = discardable_env x in
          let row = shape_row_of_dims [ Row.Var x; Row.Var y ] in
          check_pair_solved ~env ~before:(batches 2)
            (Printf.sprintf "stated discardable x=0 gives y=3 >= 2 (%s)" label) [ row ] (fun env ->
              has_dim env x "0_default" && has_dim env y "3_default");
          check_refused_msg (Printf.sprintf "stated discardable x=0 cannot give y >= 4 (%s)" label)
            ~needles:[ refusal ] (fun () ->
              ignore (run_incremental ~env (batches 4 @ [ [ row ] ]) : _ * _)));
      check_minimum "y = x - 2" (stride_dim 2) (window 2 6) 3 "5_default" "3_default";
      check_minimum "y = 2*(x-1)" (window 4 2) (window 2 4) 3 "3_default" "4_default";
      check_minimum ~discardable:true "y = 2*(x-1)+5, discardable x" (window 4 10) (window 2 2) 4
        "1_bcast_if_1" "5_default";
      check_minimum "y = 3*x" (stride_dim 3) Fn.id 4 "2_default" "6_default";
      check_minimum "y = padded 3*x"
        (padded_window ~stride:3 ~kernel:(plain 2))
        Fn.id 4 "2_default" "6_default";
      check_minimum "y = 6*x-2"
        (fun x -> window 4 2 (stride_dim 3 x))
        (window 2 4) 5 "2_default" "10_default";
      check_minimum "y = 2*(x-1)+3"
        (valid_window ~stride:2 ~dilation:2 ~kernel:(plain 2))
        Fn.id 4 "2_default" "5_default";
      check_minimum "y = 2*((x-2)-1)+3"
        (fun x -> window 2 3 (Row.Window_pair_offset { stride = 1; span = -1; over = x }))
        Fn.id 2 "3_default" "3_default";
      (* The outer window needs at least 0 for minimum 4, or -1 for minimum 2. At x=0 the inner
         windows of span 3 and 2 give 0 and -1 respectively. *)
      List.iter
        [ (4, 3, false); (4, 2, true); (2, 2, false) ]
        ~f:(fun (d_min, span, required) ->
          let x = Row.get_var ~name:"x" () in
          let nested = window 2 7 (window 3 span (Row.Var x)) in
          let _, env = run_stage1 ~env:(discardable_env x) [ minimum nested d_min ] in
          pf "minimum %d reaches inner span %d and %s" d_min span
            (if required then "requires a positive output" else "allows zero")
            (Bool.equal (Set.mem (Row.non_zero_vars env) x) required));
      List.iter [ false; true ] ~f:(fun outer_first ->
          let x = Row.get_var ~name:"x" ()
          and y = Row.get_var ~name:"y" ()
          and z = Row.get_var ~name:"z" () in
          let outer = [ eq (Row.Var y) (stride_dim 3 (Row.Var x)); minimum (Row.Var y) 7 ]
          and inner = [ eq (Row.Var x) (stride_dim 2 (Row.Var z)) ] in
          let before = if outer_first then [ outer; inner ] else [ inner; outer ] in
          check_pair_solved ~before
            (Printf.sprintf "y = 3*x, x = 2*z, y >= 7 (%s first) gives z=2, x=4, y=12"
               (if outer_first then "outer" else "inner"))
            [ shape_row_of_dims [ Row.Var z; Row.Var x; Row.Var y ] ]
            (fun env ->
              has_dim env z "2_default" && has_dim env x "4_default" && has_dim env y "12_default"));
      List.iter [ false; true ] ~f:(fun discardable ->
          List.iter [ `Before; `After; `Later ] ~f:(fun order ->
              let x = Row.get_var ~name:"x" () and y = Row.get_var ~name:"y" () in
              let env = if discardable then discardable_env x else Row.empty_env in
              let whole = [ eq (stride_dim 3 (Row.Var x)) (Row.Var y); minimum (Row.Var y) 2 ]
              and use = [ bound (plain 4) x; Row.Terminal_dim (false, Row.Var y, origin) ] in
              let label, before =
                match order with
                | `Before -> ("GLB first", [ use @ whole ])
                | `After -> ("minimum first", [ whole @ use ])
                | `Later -> ("later GLB", [ whole; use ])
              in
              check_pair_solved ~env ~before
                (Printf.sprintf "a minimum of one preserves use-site sizing of %s x in y = 3*x (%s)"
                   (if discardable then "discardable" else "ordinary")
                   label)
                [ shape_row_of_dims [ Row.Var x; Row.Var y ] ]
                (fun env -> has_dim env x "4_default" && has_dim env y "12_default")));
      (* Only the permission changes on this pass. The row seen first must use the mark when the
         next stage closes it, even without another binding to force a retry. *)
      let x = Row.get_var ~name:"x" () in
      let held, env =
        Row.solve_inequalities ~stage:Stage6b
          [ shape_row_of_dims [ Row.Var x ]; minimum (stride_dim 3 (Row.Var x)) 2 ]
          (discardable_env x)
      in
      let pending, closed = Row.solve_inequalities ~stage:Stage7 held env in
      p "the last constraint of stage 6b protects the first row from an empty guess"
        (Set.mem (Row.non_zero_vars env) x && no_pending pending && has_dim closed x "1_bcast_if_1");
      let x = Row.get_var ~name:"x" () in
      let source : Row.constraint_origin =
        {
          lhs_name = "i => 6";
          lhs_kind = `Output;
          rhs_name = "einsum_slot_spec_to_dims_bio";
          rhs_kind = `Output;
          operation = Some "At_least_dim";
        }
      in
      let _, env =
        run_stage1
          [
            Row.Dim_constr
              {
                d = stride_dim 3 (Row.Var x);
                constr = Row.At_least_dim { d_min = 7; sites = [] };
                origin = [ source ];
              };
          ]
      in
      p "a derived minimum retains the whole constraint's origin"
        (match Row.find_dim_entry env x with
        | Some (Row.Bounds_dim { origin = [ o ]; constr = At_least_dim { d_min = 3; _ }; _ }) ->
            String.equal o.lhs_name source.lhs_name
        | _ -> false);
      (* A solved zero leaves the other component responsible for the entire minimum
         (gh-ocannl-3053). An empty guess is not a solved zero. *)
      let a = Row.get_var ~name:"a" ()
      and w = Row.get_var ~name:"w" ()
      and y = Row.get_var ~name:"y" ()
      and z = Row.get_var ~name:"z" () in
      let window_orders sum ~f =
        let alias = eq (Row.Var w) (Row.Concat sum) in
        let sites : Row.fixed_index_site list = [ { spec = source.lhs_name; kind = `Output } ] in
        let whole =
          [
            eq (Row.Var y) (stride_dim 3 (Row.Var w));
            Row.Dim_constr
              { d = Row.Var y; constr = At_least_dim { d_min = 7; sites }; origin = [ source ] };
          ]
        in
        f "alias first" [ [ alias ]; whole ];
        f "minimum first" [ whole; [ alias ] ];
        f "batched" [ alias :: whole ]
      in
      let emptiable_z =
        Row.add_zero_permissions ~emptiable_vars:(Set.add Row.dim_var_set_empty z) Row.empty_env
      in
      let check_survivor ?env ?(later = []) label sum expected_a expected_y =
        window_orders sum ~f:(fun order before ->
            check_pair_solved ?env ~before:(before @ later)
              (Printf.sprintf "y = 3*%s, y >= 7 (%s) gives a=%s, y=%s" label order expected_a
                 expected_y)
              [ shape_row_of_dims [ Row.Var a; Row.Var y ] ]
              (fun env -> has_dim env a expected_a && has_dim env y expected_y))
      in
      check_survivor "[a; 0]" [ Row.Var a; plain 0 ] "3_default" "9_default";
      check_survivor "[0; a]" [ plain 0; Row.Var a ] "3_default" "9_default";
      check_survivor ~env:emptiable_z
        ~later:[ [ eq (Row.Var z) (plain 0) ] ]
        "[a; z] then z=0" [ Row.Var a; Row.Var z ] "3_default" "9_default";
      check_survivor "[2*a; 0]" [ stride_dim 2 (Row.Var a); plain 0 ] "2_default" "12_default";
      let no_minimum env v =
        match Row.find_dim_entry env v with
        | None | Some (Row.Bounds_dim { constr = Unconstrained_dim; _ }) -> true
        | _ -> false
      in
      let _, env =
        run_stage1 ~env:(discardable_env a)
          [ minimum (stride_dim 3 (Row.Concat [ Row.Var a; plain 0 ])) 2 ]
      in
      p "3*[a; 0] >= 2 protects discardable a without an explicit minimum"
        (Set.mem (Row.non_zero_vars env) a && no_minimum env a);
      let check_sum ?(env = Row.empty_env) label sum =
        window_orders sum ~f:(fun order batches ->
            let pending, env =
              List.fold batches ~init:([], env) ~f:(fun (pending, env) batch ->
                  run_stage1 ~env (pending @ batch))
            in
            let label = Printf.sprintf "3*%s >= 7 (%s)" label order in
            p_all (label ^ " leaves component minima open") sum ~f:(function
              | Row.Var v -> no_minimum env v && not (Set.mem (Row.non_zero_vars env) v)
              | _ -> true);
            p_exists (label ^ " retains the whole minimum and site") pending ~f:(function
              | Row.Dim_constr
                  { d; constr = At_least_dim { d_min = 7; sites = [ site ] }; origin = [ o ] } ->
                  Row.equal_dim d (stride_dim 3 (Row.Concat sum))
                  && String.equal site.spec source.lhs_name
                  && String.equal o.lhs_name source.lhs_name
              | _ -> false))
      in
      check_sum "[a; z]" [ Row.Var a; Row.Var z ];
      check_sum ~env:emptiable_z "[a; emptiable z; 0]" [ Row.Var a; Row.Var z; plain 0 ];
      check_sum "[a; 2]" [ Row.Var a; plain 2 ];
      (* Partly solved concatenations subtract solved Dim components when a single open component
         remains, while keeping the whole-sum check and refusing to distribute across multiple open
         components (gh-ocannl-3087). *)
      let window_orders_min ~d_min sum ~f =
        let alias = eq (Row.Var w) (Row.Concat sum) in
        let sites : Row.fixed_index_site list = [ { spec = source.lhs_name; kind = `Output } ] in
        let whole =
          [
            eq (Row.Var y) (stride_dim 3 (Row.Var w));
            Row.Dim_constr
              { d = Row.Var y; constr = At_least_dim { d_min; sites }; origin = [ source ] };
          ]
        in
        f "alias first" [ [ alias ]; whole ];
        f "minimum first" [ whole; [ alias ] ];
        f "batched" [ alias :: whole ]
      in
      let check_partly_solved ?(env = Row.empty_env) ?(later = []) ~d_min label sum expected_a
          expected_y =
        window_orders_min ~d_min sum ~f:(fun order before ->
            check_pair_solved ~env ~before:(before @ later)
              (Printf.sprintf "y = 3*%s, y >= %d (%s) gives a=%s, y=%s" label d_min order expected_a
                 expected_y)
              [ shape_row_of_dims [ Row.Var a; Row.Var y ] ]
              (fun env -> has_dim env a expected_a && has_dim env y expected_y))
      in
      check_partly_solved ~d_min:10 "[a; 2]" [ Row.Var a; plain 2 ] "2_default" "12_default";
      check_partly_solved ~d_min:10 "[2; a]" [ plain 2; Row.Var a ] "2_default" "12_default";
      check_partly_solved ~d_min:10 "[a; 1; 1]"
        [ Row.Var a; plain 1; plain 1 ]
        "2_default" "12_default";
      check_partly_solved ~d_min:10 "[[a; 1]; 1]"
        [ Row.Concat [ Row.Var a; plain 1 ]; plain 1 ]
        "2_default" "12_default";
      check_partly_solved ~d_min:10
        ~later:[ [ eq (Row.Var z) (plain 2) ] ]
        "[a; z] then z=2" [ Row.Var a; Row.Var z ] "2_default" "12_default";
      check_partly_solved ~d_min:13 "[2*a; 2]"
        [ stride_dim 2 (Row.Var a); plain 2 ]
        "2_default" "18_default";
      check_partly_solved ~d_min:10 "[a; 2_rgb]" [ Row.Var a; rgb 2 ] "2_default" "12_rgb";
      check_partly_solved ~env:(discardable_env a) ~d_min:10 "discardable [a; 2]"
        [ Row.Var a; plain 2 ]
        "2_default" "12_default";
      check_partly_solved ~env:(discardable_env a) ~d_min:7 "discardable [a; 2]"
        [ Row.Var a; plain 2 ]
        "1_bcast_if_1" "9_default";
      check_partly_solved ~env:(discardable_env a) ~d_min:6 "discardable [a; 2]"
        [ Row.Var a; plain 2 ]
        "0_default" "6_default";
      (* Stage 1 check: 3*[a; 2] >= 10 derives At_least_dim 2 (with site and origin) on a while
         retaining the whole 3*[a; 2] >= 10 constraint in every order. *)
      window_orders_min ~d_min:10
        [ Row.Var a; plain 2 ]
        ~f:(fun order batches ->
          let pending, env =
            List.fold batches ~init:([], Row.empty_env) ~f:(fun (pending, env) batch ->
                run_stage1 ~env (pending @ batch))
          in
          let label = Printf.sprintf "3*[a; 2] >= 10 (%s)" order in
          p
            (label ^ " derives a >= 2 with site and origin")
            (match Row.find_dim_entry env a with
            | Some
                (Row.Bounds_dim
                   { origin = [ o ]; constr = At_least_dim { d_min = 2; sites = [ site ] }; _ }) ->
                String.equal site.spec source.lhs_name && String.equal o.lhs_name source.lhs_name
            | _ -> false);
          p_exists (label ^ " retains the whole minimum and site") pending ~f:(function
            | Row.Dim_constr
                { d; constr = At_least_dim { d_min = 10; sites = [ site ] }; origin = [ o ] } ->
                Row.equal_dim d (stride_dim 3 (Row.Concat [ Row.Var a; plain 2 ]))
                && String.equal site.spec source.lhs_name
                && String.equal o.lhs_name source.lhs_name
            | _ -> false);
          check_refused_msg (label ^ " refuses later a = 1")
            ~needles:[ "At_least_dim constraint failed, expected 2" ] (fun () ->
              ignore (run_stage1 ~env (pending @ [ eq (Row.Var a) (plain 1) ]) : _ * _)));
      window_orders_min ~d_min:10
        [ Row.Var a; plain 2 ]
        ~f:(fun order batches ->
          let expected =
            if String.equal order "minimum first" then "At_least_dim constraint failed, expected 4"
            else "At_least_dim constraint failed, expected 10"
          in
          check_refused_msg (Printf.sprintf "3*[a; 2] >= 10 with prior a = 1 (%s) refuses" order)
            ~needles:[ expected ] (fun () ->
              ignore (run_incremental ([ eq (Row.Var a) (plain 1) ] :: batches) : _ * _)));
      (* Discardable a with 3*[a; 2] >= 7 marks non_zero without At_least_dim 1 so use-site sizing
         is preserved, while 3*[a; 2] >= 6 leaves discardable a free to guess empty. *)
      let _, env_d7 =
        run_stage1 ~env:(discardable_env a)
          [ minimum (stride_dim 3 (Row.Concat [ Row.Var a; plain 2 ])) 7 ]
      in
      p "3*[a; 2] >= 7 protects discardable a without an explicit minimum"
        (Set.mem (Row.non_zero_vars env_d7) a && no_minimum env_d7 a);
      check_pair_solved ~env:(discardable_env a)
        ~before:
          [
            [
              eq (Row.Var y) (stride_dim 3 (Row.Concat [ Row.Var a; plain 2 ]));
              minimum (Row.Var y) 7;
              bound (plain 4) a;
              Row.Terminal_dim (false, Row.Var a, origin);
            ];
          ]
        "3*[a; 2] >= 7 preserves use-site sizing 4 on discardable a"
        [ shape_row_of_dims [ Row.Var a; Row.Var y ] ]
        (fun env -> has_dim env a "4_default" && has_dim env y "18_default");
      (* Signed residual kept through Window_pair_offset inside Concat: [2*(a - 1) - 1; 2] >= 2
         leaves a zero residual for the offset window, which still requires a >= 2 (extent 1 +
         2). *)
      let a_off = Row.get_var ~name:"a_off" () in
      let off_concat =
        Row.Concat
          [ Row.Window_pair_offset { stride = 2; span = -1; over = Row.Var a_off }; plain 2 ]
      in
      check_pair_solved
        ~before:[ [ minimum off_concat 2 ] ]
        "[2*(a - 1) - 1; 2] >= 2 keeps zero residual into Window_pair_offset and closes a=2_default"
        [ shape_row_of_dims [ Row.Var a_off ] ]
        (fun env -> has_dim env a_off "2_default");
      (* Two open components beside a solved component never receive a distributed minimum. *)
      window_orders_min ~d_min:10
        [ Row.Var a; Row.Var z; plain 2 ]
        ~f:(fun order batches ->
          let pending, env =
            List.fold batches ~init:([], Row.empty_env) ~f:(fun (pending, env) batch ->
                run_stage1 ~env (pending @ batch))
          in
          let label = Printf.sprintf "3*[a; z; 2] >= 10 (%s)" order in
          p_all (label ^ " leaves component minima open") [ Row.Var a; Row.Var z ] ~f:(function
            | Row.Var v -> no_minimum env v && not (Set.mem (Row.non_zero_vars env) v)
            | _ -> true);
          p_exists (label ^ " retains the whole minimum and site") pending ~f:(function
            | Row.Dim_constr
                { d; constr = At_least_dim { d_min = 10; sites = [ site ] }; origin = [ o ] } ->
                Row.equal_dim d (stride_dim 3 (Row.Concat [ Row.Var a; Row.Var z; plain 2 ]))
                && String.equal site.spec source.lhs_name
                && String.equal o.lhs_name source.lhs_name
            | _ -> false));
      (* Tensor-level end-to-end pins (gh-ocannl-3087): strided window and direct fixed index over a
         partly solved concatenation close to the derived minimum in both registration orders, while
         a too-small concrete component stays refused. *)
      let fixed_vec n =
        NTDSL.term
          ~label:[ Printf.sprintf "v%d" n ]
          ~batch_dims:[] ~input_dims:[] ~output_dims:[ n ] ~fetch_op:(Constant 1.) ()
      in
      List.iter
        [ ("concat first", true); ("minimum first", false) ]
        ~f:(fun (ord, concat_first) ->
          Tensor.unsafe_reinitialize ();
          let x = NTDSL.term ~label:[ "x" ] ~fetch_op:(Constant 1.) () in
          let b_out, y, z =
            if concat_first then
              let b_out = NTDSL.concat "a^b => b" [| x |] () in
              let _tie_b = NTDSL.O.(b_out + fixed_vec 2) in
              let y = NTDSL.einsum1 "w => 3*w" x () in
              let z = NTDSL.einsum1 "9 => 0" y () in
              (b_out, y, z)
            else
              let y = NTDSL.einsum1 "w => 3*w" x () in
              let z = NTDSL.einsum1 "9 => 0" y () in
              let b_out = NTDSL.concat "a^b => b" [| x |] () in
              let _tie_b = NTDSL.O.(b_out + fixed_vec 2) in
              (b_out, y, z)
          in
          p
            (Printf.sprintf
               "tensor-level block a^b => b (b=2), w => 3*w, 9 => 0 (%s) closes x=[4], y=[12]" ord)
            (Array.equal Int.equal (Shape.to_dims x.Tensor.shape) [| 4 |]
            && Array.equal Int.equal (Shape.to_dims b_out.Tensor.shape) [| 2 |]
            && Array.equal Int.equal (Shape.to_dims y.Tensor.shape) [| 12 |]
            && Array.equal Int.equal (Shape.to_dims z.Tensor.shape) [| 1 |]));
      (Tensor.unsafe_reinitialize ();
       let open_a = NTDSL.term ~label:[ "open_a" ] ~fetch_op:(Constant 1.) () in
       let cat = NTDSL.einsum1 "a => a^2" open_a () in
       let y = NTDSL.einsum1 "w => 3*w" cat () in
       let z = NTDSL.einsum1 "9 => 0" y () in
       p "tensor-level a => a^2 on open_a, w => 3*w, 9 => 0 closes open_a=[2], cat=[4], y=[12]"
         (Array.equal Int.equal (Shape.to_dims open_a.Tensor.shape) [| 2 |]
         && Array.equal Int.equal (Shape.to_dims cat.Tensor.shape) [| 4 |]
         && Array.equal Int.equal (Shape.to_dims y.Tensor.shape) [| 12 |]
         && Array.equal Int.equal (Shape.to_dims z.Tensor.shape) [| 1 |]));
      (Tensor.unsafe_reinitialize ();
       let x = NTDSL.term ~label:[ "x" ] ~fetch_op:(Constant 1.) () in
       let b_out = NTDSL.concat "a^b => b" [| x |] () in
       let _tie_b = NTDSL.O.(b_out + fixed_vec 2) in
       let z = NTDSL.einsum1 "3 => 0" x () in
       p "tensor-level block a^b => b (b=2) with direct 3 => 0 closes x=[4]"
         (Array.equal Int.equal (Shape.to_dims x.Tensor.shape) [| 4 |]
         && Array.equal Int.equal (Shape.to_dims b_out.Tensor.shape) [| 2 |]
         && Array.equal Int.equal (Shape.to_dims z.Tensor.shape) [| 1 |]));
      check_refused_msg "tensor-level a=1, a => a^2, w => 3*w, 9 => 0 refuses naming 10"
        ~needles:[ "At_least_dim constraint failed, expected 10" ] (fun () ->
          Tensor.unsafe_reinitialize ();
          let a1 = fixed_vec 1 in
          let cat = NTDSL.einsum1 "a => a^2" a1 () in
          let y = NTDSL.einsum1 "w => 3*w" cat () in
          let z = NTDSL.einsum1 "9 => 0" y () in
          ignore (Shape.to_dims z.Tensor.shape : int array));
      check_refused_msg "a dependent fixed index adds its spec to an equal parameter bound"
        ~needles:[ "einsum spec \"i => 2\""; "einsum spec \"j => 4\""; "at least 5" ] (fun () ->
          let x = Row.Var (Row.get_var ~name:"x" ()) and y = Row.Var (Row.get_var ~name:"y" ()) in
          let sites : Row.fixed_index_site list = [ { spec = "i => 2"; kind = `Output } ] in
          ignore
            (run_stages
               [
                 eq (stride_dim 2 x) (window 2 6 y);
                 Row.Dim_constr
                   {
                     d = x;
                     constr =
                       Row.At_least_dim
                         { d_min = 5; sites = [ { spec = "j => 4"; kind = `Output } ] };
                     origin;
                   };
                 Row.Dim_constr { d = y; constr = Row.At_least_dim { d_min = 3; sites }; origin };
                 Row.Terminal_dim (true, x, origin);
                 shape_row_of_dims [ x; y ];
               ]
              : _ * _));
      (* Fixed-index minimum preserved across equal-stride span < 1 pair 2*o1 = 2*(o2-1)+6:
         At_least_dim 5 on o1 closes to (5, 3) in both row orders. *)
      List.iter
        [ ("o1 then o2", true); ("o2 then o1", false) ]
        ~f:(fun (row_ord, o1_first) ->
          let o1 = Row.get_var ~name:"o1" () and o2 = Row.get_var ~name:"o2" () in
          let sr =
            shape_row_of_dims
              (if o1_first then [ Row.Var o1; Row.Var o2 ] else [ Row.Var o2; Row.Var o1 ])
          in
          let pending, env =
            run_stages
              [
                eq (stride_dim 2 (Row.Var o1))
                  (valid_window ~stride:2 ~kernel:(plain 6) (Row.Var o2));
                Row.Dim_constr
                  { d = Row.Var o1; constr = Row.At_least_dim { d_min = 5; sites = [] }; origin };
                sr;
              ]
          in
          p
            (Printf.sprintf
               "equal-stride pair 2*o1 = 2*(o2-1)+6 with At_least_dim 5 on o1 (%s): o1=5, o2=3"
               row_ord)
            (no_pending pending && has_dim env o1 "5_default" && has_dim env o2 "3_default"));
      let check_pair_closing label ~w1 ~w2 ~glb_target ~expected_o1 ~expected_o2 =
        List.iter
          [ ("o1 terminal first", true); ("o2 terminal first", false) ]
          ~f:(fun (ord, o1_first) ->
            let o1 = Row.get_var ~name:"o1" () and o2 = Row.get_var ~name:"o2" () in
            let t1 = Row.Terminal_dim (false, Row.Var o1, origin)
            and t2 = Row.Terminal_dim (false, Row.Var o2, origin) in
            let terminals = if o1_first then [ t1; t2 ] else [ t2; t1 ] in
            let glb_c =
              match glb_target with `O1 d -> bound (plain d) o1 | `O2 d -> bound (plain d) o2
            in
            let pending, env =
              run_stages (eq (w1 (Row.Var o1)) (w2 (Row.Var o2)) :: glb_c :: terminals)
            in
            p
              (Printf.sprintf "%s (%s): o1=%s, o2=%s" label ord expected_o1 expected_o2)
              (no_pending pending && has_dim env o1 expected_o1 && has_dim env o2 expected_o2))
      in
      check_pair_closing "equal-stride deferred pair 2*o1 = 2*(o2-1)+6 with 3⊑o1"
        ~w1:(fun o1 -> stride_dim 2 o1)
        ~w2:(fun o2 -> valid_window ~stride:2 ~kernel:(plain 6) o2)
        ~glb_target:(`O1 3) ~expected_o1:"3_default" ~expected_o2:"1_default";
      check_pair_closing "unequal-stride deferral 4*(o1-1)+2 = 2*(o2-1)+4 with 2⊑o2"
        ~w1:(fun o1 -> valid_window ~stride:4 ~kernel:(plain 2) o1)
        ~w2:(fun o2 -> valid_window ~stride:2 ~kernel:(plain 4) o2)
        ~glb_target:(`O2 2) ~expected_o1:"2_default" ~expected_o2:"2_default";
      check_pair_closing "unequal-stride deferral 4*(o1-1)+2 = 2*(o2-1)+4 with 2⊑o1"
        ~w1:(fun o1 -> valid_window ~stride:4 ~kernel:(plain 2) o1)
        ~w2:(fun o2 -> valid_window ~stride:2 ~kernel:(plain 4) o2)
        ~glb_target:(`O1 2) ~expected_o1:"2_default" ~expected_o2:"2_default";
      (* Direct o2=2 -> o1=2 and o1=1 refusal on the unequal-stride deferred pair. *)
      let o1 = Row.get_var ~name:"o1" () and o2 = Row.get_var ~name:"o2" () in
      let pending, env =
        run_stages
          [
            eq
              (valid_window ~stride:4 ~kernel:(plain 2) (Row.Var o1))
              (valid_window ~stride:2 ~kernel:(plain 4) (Row.Var o2));
            eq (Row.Var o2) (plain 2);
          ]
      in
      p "unequal-stride deferral 4*(o1-1)+2 = 2*(o2-1)+4 with o2=2 solves o1=2"
        (no_pending pending && has_dim env o1 "2_default" && has_dim env o2 "2_default");
      check_refused_msg "unequal-stride deferral 4*(o1-1)+2 = 2*(o2-1)+4 with o1=1 refuses"
        ~needles:[ "incompatible stride" ] (fun () ->
          let o1 = Row.get_var ~name:"o1" () and o2 = Row.get_var ~name:"o2" () in
          ignore
            (run_stages
               [
                 eq
                   (valid_window ~stride:4 ~kernel:(plain 2) (Row.Var o1))
                   (valid_window ~stride:2 ~kernel:(plain 4) (Row.Var o2));
                 eq (Row.Var o1) (plain 1);
               ]
              : _ * _)))
