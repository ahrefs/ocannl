(* Shape-only regressions for gh-ocannl-2131. No backend is initialized. The symbolic case records
   the non-reproduction: Shape creates symbolic axes only at the default basis. *)
open Base
open Ocannl
open Nn_blocks.DSL_modules
open Verdict.Claims

let leaf () = NTDSL.term ~label:[ "open" ] ~fetch_op:(Constant 2.) ()
let tagged basis = NTDSL.ndarray [| 1.; 2.; 3. |] ~output_axes:[ (basis, 3) ] ()
let capture n x = NTDSL.einsum1 ~capture_dims:[ n ] "n => n" x ()
let dims x = Array.to_list (Ir.Tnode.dims_array x.Tensor.value)
let rgb x = Array.mem (Shape.to_bases x.Tensor.shape) "rgb" ~equal:String.equal

let case label f =
  Verdict.case label (fun () ->
      Tensor.unsafe_reinitialize ();
      try f ()
      with Row.Shape_error _ as e ->
        Tensor.rewind_to_last_closure ~reason:"gh-2131 case" ();
        raise e)

let refused label f =
  let rejected =
    match f () with
    | () -> false
    | exception Row.Shape_error _ ->
        Tensor.rewind_to_last_closure ~reason:"gh-2131 expected refusal" ();
        true
  in
  p label rejected

let () =
  case "set_dim before a named capture" (fun () ->
      let n = Shape.get_variable_ref "n" in
      Shape.set_dim n 3;
      let y = capture n (tagged "rgb") in
      p "set_dim supplies the size without replacing rgb"
        (List.equal Int.equal (dims y) [ 3 ] && rgb y);
      let m = Shape.get_variable_ref "n" in
      Shape.set_equal n m;
      let z = capture m (leaf ()) in
      p "a sized capture publishes rgb for a later equality" (rgb z));
  case "set_dim after an open capture, then a named capture" (fun () ->
      let n = Shape.get_variable_ref "n" in
      let y = capture n (leaf ()) in
      Shape.set_dim n 3;
      let z = capture n (tagged "rgb") in
      p "a pending size allows a later rgb constraint" (List.equal Int.equal (dims y) [ 3 ] && rgb z));
  List.iter
    [ (true, false); (false, true); (true, true) ]
    ~f:(fun (size_left, size_right) ->
      List.iter [ false; true ] ~f:(fun swap ->
          let name =
            Printf.sprintf "live equality, sizes %b/%b, order %s" size_left size_right
              (if swap then "reversed" else "forward")
          in
          let pair () =
            let n = Shape.get_variable_ref "n" and m = Shape.get_variable_ref "n" in
            let _x = capture n (leaf ()) and y = capture m (leaf ()) in
            if size_left then Shape.set_dim n 3;
            if size_right then Shape.set_dim m 3;
            if swap then Shape.set_equal m n else Shape.set_equal n m;
            ignore (capture n (tagged "rgb") : Tensor.t);
            (m, y)
          in
          case (name ^ ": propagation") (fun () ->
              let _, y = pair () in
              p
                (name ^ ": a later rgb basis propagates across the equality")
                (List.equal Int.equal (dims y) [ 3 ] && rgb y));
          case (name ^ ": conflict") (fun () ->
              let m, _ = pair () in
              refused (name ^ ": later different bases conflict") (fun () ->
                  ignore (dims (capture m (tagged "xyz")))))));
  List.iter [ false; true ] ~f:(fun closed ->
      List.iter [ false; true ] ~f:(fun bound ->
          List.iter [ false; true ] ~f:(fun swap ->
              let name =
                Printf.sprintf "source %s, target %s, argument order %s"
                  (if closed then "closed" else "open")
                  (if bound then "bound" else "unbound")
                  (if swap then "reversed" else "forward")
              in
              case name (fun () ->
                  let n = Shape.get_variable_ref "n" in
                  let y = capture n (tagged "rgb") in
                  if closed then ignore (dims y : int list);
                  let m = Shape.get_variable_ref "n" in
                  let z = if bound then Some (capture m (leaf ())) else None in
                  p
                    (name ^ ": the target is unsolved before set_equal")
                    (Option.is_none m.var_ref.solved_dim);
                  if swap then Shape.set_equal m n else Shape.set_equal n m;
                  let z = Option.value_or_thunk z ~default:(fun () -> capture m (leaf ())) in
                  p
                    (name ^ ": set_equal carries the solved rgb dimension")
                    (List.equal Int.equal (dims z) [ 3 ] && rgb z);
                  refused (name ^ ": set_equal still refuses another named basis") (fun () ->
                      ignore (dims (capture m (tagged "xyz"))))))));
  case "set_dim size conflict" (fun () ->
      let n = Shape.get_variable_ref "n" in
      Shape.set_dim n 4;
      refused "set_dim still refuses another size" (fun () ->
          ignore (dims (capture n (tagged "rgb")))));
  case "set_equal with an explicit size and a solved tag" (fun () ->
      let n = Shape.get_variable_ref "n" in
      let y = capture n (tagged "rgb") in
      ignore (dims y : int list);
      let m = Shape.get_variable_ref "n" in
      Shape.set_dim m 3;
      Shape.set_equal n m;
      let z = capture m (leaf ()) in
      p "a size-only solution acquires the equal dimension's tag" (rgb z));
  case "two solved dimension bases conflict" (fun () ->
      let n = Shape.get_variable_ref "n" and m = Shape.get_variable_ref "n" in
      ignore (dims (capture n (tagged "rgb")));
      ignore (dims (capture m (tagged "xyz")));
      let message =
        match Shape.set_equal n m with
        | () -> None
        | exception Row.Shape_error (msg, _) ->
            Tensor.rewind_to_last_closure ~reason:"gh-2131 named basis refusal" ();
            Some msg
      in
      p "set_equal rejects two solved same-sized axes with different bases" (Option.is_some message);
      p "the basis refusal names the reference"
        (Option.exists message ~f:(fun msg -> String.is_substring msg ~substring:"label n")));
  case "symbolic recapture and proxy" (fun () ->
      let sym, _ = Ir.Indexing.get_static_symbol ~static_range:6 Ir.Indexing.Empty in
      let n = Shape.get_variable_ref "n" in
      Shape.set_sym_dim n sym;
      let x = leaf () in
      let y = capture n x in
      p "the public symbolic setter creates a default axis"
        (List.equal Int.equal (dims y) [ 6 ]
        && Array.mem (Shape.to_bases y.Tensor.shape) Row.default_basis ~equal:String.equal);
      let z = capture n y in
      p "a solved symbolic reference survives recapture"
        (List.equal Int.equal (dims z) [ 6 ]
        && Array.equal String.equal (Shape.to_bases z.Tensor.shape) [| Row.default_basis |]);
      let proxy =
        Shape.product_space_shape ~shape:z.Tensor.shape
          ~logic:(Transpose (Permute (Shape.einsum_spec "n => n", [ n ]), y.Tensor.shape))
      in
      ignore
        (Shape.propagate_shapes
           (Shape.make_update_step ~shape:proxy ~neutral_elem:None ~result_prec:None
              ~logic:(Terminal { is_param = false; logic = Fetch (Constant 2.) }))
          : Shape.registered_step);
      p "a solved symbolic reference survives the proxy"
        (Array.equal Int.equal (Shape.to_dims proxy) [| 6 |]
        && Array.equal String.equal (Shape.to_bases proxy) [| Row.default_basis |]));
  case "a numeric size meets a named use-site bound" (fun () ->
      let n = Shape.get_variable_ref "n" in
      let x = leaf () in
      let y = capture n x in
      Shape.set_dim n 3;
      let z = NTDSL.add y (tagged "rgb") () in
      p "the numeric size takes the matching use-site basis"
        (List.equal Int.equal (dims z) [ 3 ] && rgb y));
  case "a dimension-row equality keeps only the product" (fun () ->
      let n = Shape.get_variable_ref "n" in
      ignore (dims (capture n (tagged "rgb")));
      let row = Shape.get_variable_ref "r" in
      let y = NTDSL.einsum1 ~capture_dims:[ row ] "..r.. => ..r.." (leaf ()) () in
      Shape.set_equal n row;
      ignore (dims y);
      let z = NTDSL.einsum1 ~capture_dims:[ row ] "r => r" (tagged "xyz") () in
      p "the row product does not acquire rgb"
        (List.equal Int.equal (dims z) [ 3 ]
        && Array.mem (Shape.to_bases z.Tensor.shape) "xyz" ~equal:String.equal));
  case "a held output size precedes window-pair settling" (fun () ->
      let build ~eager =
        Tensor.unsafe_reinitialize ();
        let x = leaf () and o = Shape.get_variable_ref "o" in
        let first =
          NTDSL.einsum ~capture_dims:[ o ] "2*o<+k; k => o" x (tagged "h")
            ?output_dims:(if eager then Some [ 1 ] else None)
            ()
        in
        let second = NTDSL.einsum "2*p<+k; k => p" x (tagged Row.default_basis) () in
        if not eager then Shape.set_dim o 1;
        let first_dims = dims first and second_dims = dims second in
        ( first_dims,
          Array.to_list (Shape.to_bases first.Tensor.shape),
          second_dims,
          Array.to_list (Shape.to_bases second.Tensor.shape) )
      in
      let eager = build ~eager:true in
      p "the eager window pair has distinct output tags"
        (Poly.equal eager ([ 1 ], [ Row.default_basis ], [ 1 ], [ "h" ]));
      let held = build ~eager:false in
      p "set_dim closes both windows with the eager sizes and tags" (Poly.equal eager held));
  (* A two-axis product of 1 proves each axis's size only, as held claims whose fallback is the
     broadcast top (gh-ocannl-2677). A setter's claim on the same axis falls back to [default]. The
     top satisfies the setter and not the reverse, so the product's claims resolve first, and what
     they imply runs before the setter's default is spent. *)
  let unit_product n m : Row.constraint_ =
    Rows_constr
      {
        r =
          One_row
            {
              beg_dims = [];
              dims = [ Var n; Var m ];
              bcast = Broadcastable;
              prov = Row.empty_provenance;
            };
        constr = Total_elems { numerator = Num_elems 1; divided_by = []; keep_axis = false };
        origin = [];
      }
  in
  let setter v : Row.constraint_ =
    Dim_size { dim = Var v; size = 1; fallback = Fallback_default; origin = [] }
  in
  let top env v =
    match Row.get_dim_from_env env v with
    | Some (Dim { d = 1; basis; _ }) -> String.equal basis Row.bcast_if_1
    | _ -> false
  in
  List.iter [ true; false ] ~f:(fun setter_first ->
      let order = if setter_first then "setter before" else "setter after" in
      case
        ("a size claim preserves an arithmetically inferred broadcast top, " ^ order
       ^ " the product's held claims")
        (fun () ->
          let n = Row.get_var () and m = Row.get_var () in
          let claims, env =
            Row.solve_inequalities ~stage:Stage1 [ unit_product n m ] Row.empty_env
          in
          let stage2 = if setter_first then setter n :: claims else claims @ [ setter n ] in
          let pending, env = Row.solve_inequalities ~stage:Stage2 stage2 env in
          p_empty
            (order ^ ": the numeric product and size leave no deferred constraint")
            ~over:stage2 pending;
          p_all ~min:2
            (order ^ ": a size-only 1 keeps the broadcast tops implied by a two-axis product of 1")
            [ n; m ] ~f:(top env)));
  case "a product's broadcast top reaches a setter-sized operand before its default" (fun () ->
      (* [r ⊑ o]: once [r] takes the top, the bound forces [o] to it. Spent first, the setter's
         [default] on [o] would refuse that. *)
      let r = Row.get_var () and m = Row.get_var () and o = Row.get_var () in
      let constraints : Row.constraint_ list =
        [
          setter o;
          Dim_ineq { res = Var r; opnd = Var o; from_ = Sexp.Atom "use site"; origin = [] };
          unit_product r m;
        ]
      in
      match
        let pending, env = Row.solve_inequalities ~stage:Stage1 constraints Row.empty_env in
        Row.solve_inequalities ~stage:Stage2 pending env
      with
      | exception Row.Shape_error (msg, _) ->
          Stdio.printf "refused: %s\n" msg;
          p "the bound and both claims solve" false
      | pending, env ->
          p_empty "the bound and both claims solve" ~over:constraints pending;
          p_all ~min:3 "the product's axes and the bounded setter axis take the broadcast top"
            [ r; m; o ] ~f:(top env));
  case "a product's broadcast top reaches a product axis a named use site bounds" (fun () ->
      (* [r * o = 1], [r ⊑ o] and [1_rgb ⊑ o]: the top on both axes satisfies every bound. Taking
         [o]'s use-site [rgb] in the same fold as [r]'s top would refuse [top ⊑ o]. *)
      let r = Row.get_var () and o = Row.get_var () in
      let constraints : Row.constraint_ list =
        [
          Dim_ineq { res = Var r; opnd = Var o; from_ = Sexp.Atom "use site"; origin = [] };
          Dim_ineq
            {
              res = Row.get_dim ~d:1 ~basis:"rgb" ();
              opnd = Var o;
              from_ = Sexp.Atom "use site";
              origin = [];
            };
          unit_product r o;
        ]
      in
      match
        let pending, env = Row.solve_inequalities ~stage:Stage1 constraints Row.empty_env in
        Row.solve_inequalities ~stage:Stage2 pending env
      with
      | exception Row.Shape_error (msg, _) ->
          Stdio.printf "refused: %s\n" msg;
          p "the bounds and the product's claims solve" false
      | pending, env ->
          p_empty "the bounds and the product's claims solve" ~over:constraints pending;
          p_all ~min:2 "both product axes take the broadcast top" [ r; o ] ~f:(top env));
  (* Each batch is a Stage1 call, the worklist carried, then Stage2. *)
  let staged batches =
    let pending, env =
      List.fold batches ~init:([], Row.empty_env) ~f:(fun (pending, env) batch ->
          Row.solve_inequalities ~stage:Stage1 (pending @ batch) env)
    in
    Row.solve_inequalities ~stage:Stage2 pending env
  in
  let solves_with label batches ~f =
    match staged batches with
    | exception Row.Shape_error (msg, _) ->
        Stdio.printf "%s: refused: %s\n" label msg;
        p (label ^ ": solves") false
    | pending, env ->
        p_empty (label ^ ": solves") ~over:(List.concat batches) pending;
        f env
  in
  let total_1 dims : Row.constraint_ =
    Rows_constr
      {
        r = One_row { beg_dims = []; dims; bcast = Broadcastable; prov = Row.empty_provenance };
        constr = Total_elems { numerator = Num_elems 1; divided_by = []; keep_axis = false };
        origin = [];
      }
  in
  let bound d v : Row.constraint_ =
    Dim_ineq { res = d; opnd = Var v; from_ = Sexp.Atom "use site"; origin = [] }
  in
  let plain d = Row.get_default_dim ~d () and rgb_1 = Row.get_dim ~d:1 ~basis:"rgb" () in
  case "a product's last factor is a size fact whichever factor the data sizes first" (fun () ->
      (* [a * b = 1], the data's [a = 1_default] and a consumer's [2_default ⊑ b], which only the
         top meets at size 1. Data first, substitution leaves [b] the product's only factor. *)
      List.iter [ true; false ] ~f:(fun data_first ->
          let a = Row.get_var () and b = Row.get_var () in
          let data : Row.constraint_ = Dim_eq { d1 = Var a; d2 = plain 1; origin = [] } in
          let product = total_1 [ Var a; Var b ] in
          let label = if data_first then "data first" else "product first" in
          solves_with label
            (if data_first then [ [ data ]; [ product; bound (plain 2) b ] ]
             else [ [ product ]; [ data; bound (plain 2) b ] ])
            ~f:(fun env ->
              p
                (label ^ ": a takes the data's 1_default, b the broadcast top")
                ((match Row.get_dim_from_env env a with
                   | Some (Dim { d = 1; basis; _ }) -> String.equal basis Row.default_basis
                   | _ -> false)
                && top env b))));
  case "a second total over one factor keeps the first total's top" (fun () ->
      let a = Row.get_var () and b = Row.get_var () in
      solves_with "[a; b] then [b] with total 1, 2_default ⊑ b"
        [ [ total_1 [ Var a; Var b ] ]; [ total_1 [ Var b ]; bound (plain 2) b ] ]
        ~f:(fun env -> p_all ~min:2 "both factors take the broadcast top" [ a; b ] ~f:(top env)));
  let basis_of env v =
    match Row.get_dim_from_env env v with
    | Some (Dim { d = 1; basis; _ }) -> basis
    | Some _ | None -> "(not 1)"
  in
  (* [2*o<+k] reading a plain 1. *)
  let stride2_window o k : Row.constraint_ =
    Dim_eq
      {
        d1 =
          Affine
            {
              stride = 2;
              over = Var o;
              conv = Some { dilation = 1; kernel = Var k; use_padding = false };
              stride_offset = 0;
            };
        d2 = plain 1;
        origin = [];
      }
  in
  case "a product's factors concatenated, under named bounds" (fun () ->
      (* [r * o = 1] and [r^o] equal to a plain or an [rgb] 2, under [1_rgb ⊑ r] (and [⊑ o]). The
         product's eager tops concatenate to a plain 2. Against [2_rgb] they refuse, and one factor
         at the top lets the concatenation name the other [rgb]. *)
      List.iter
        [ ("a plain 2", plain 2); ("2_rgb", Row.get_dim ~d:2 ~basis:"rgb" ()) ]
        ~f:(fun (name, two) ->
          List.iter [ true; false ] ~f:(fun both_named ->
              let r = Row.get_var () and o = Row.get_var () in
              let label =
                "r^o = " ^ name ^ if both_named then ", 1_rgb bounds both" else ", 1_rgb bounds r"
              in
              let concat : Row.constraint_ =
                Dim_eq { d1 = Concat [ Var r; Var o ]; d2 = two; origin = [] }
              in
              solves_with label
                [
                  unit_product r o :: concat :: bound rgb_1 r
                  :: (if both_named then [ bound rgb_1 o ] else []);
                ]
                ~f:(fun env ->
                  Stdio.printf "%s: r = 1_%s, o = 1_%s\n" label (basis_of env r) (basis_of env o)))));
  case "a stride-2 window over a plain 1 with both unit claims held" (fun () ->
      (* [2*o<+k] reading a plain 1, [o] and [k] each sized by its own total of 1. Two tops would
         make the window's input a top, which the plain 1 refuses; the singleton arms' eager
         [default]s fit it. *)
      let o = Row.get_var () and k = Row.get_var () in
      let window = stride2_window o k in
      let pending, _ =
        Row.solve_inequalities ~stage:Stage1
          [ total_1 [ Var o ]; total_1 [ Var k ]; window ]
          Row.empty_env
      in
      p_all ~min:2 "Stage1 holds a size claim on each of o and k" [ o; k ] ~f:(fun v ->
          List.exists pending ~f:(function
            | Row.Dim_size { dim = Var x; size = 1; _ } -> Row.equal_dim_var x v
            | _ -> false));
      solves_with "the window with o and k sized by their own totals"
        [ [ total_1 [ Var o ]; total_1 [ Var k ]; window ] ]
        ~f:(fun env ->
          Stdio.printf "window: o = 1_%s, k = 1_%s\n" (basis_of env o) (basis_of env k)));
  case "a product beside an unrelated window" (fun () ->
      (* The two cases above in one system: the eager answer, the product's tops beside the window's
         singleton [default]s, fits it; it is one candidate over every claim. *)
      let r = Row.get_var () and o = Row.get_var () in
      let wo = Row.get_var () and k = Row.get_var () in
      solves_with "r^o = a plain 2 under 1_rgb bounds, beside the window"
        [
          [
            unit_product r o;
            Dim_eq { d1 = Concat [ Var r; Var o ]; d2 = plain 2; origin = [] };
            bound rgb_1 r;
            bound rgb_1 o;
            total_1 [ Var wo ];
            total_1 [ Var k ];
            stride2_window wo k;
          ];
        ]
        ~f:(fun env ->
          Stdio.printf "joint: r = 1_%s, o = 1_%s; window: o = 1_%s, k = 1_%s\n" (basis_of env r)
            (basis_of env o) (basis_of env wo) (basis_of env k)));
  case "a product's factors apart, as pending equations and stored bounds need them" (fun () ->
      (* Each with the product's factors in both orders. The satisfying choice puts one factor, or
         the whole product, at the top and lets the equations name the rest. *)
      let edge v w : Row.constraint_ =
        Dim_ineq { res = Var v; opnd = Var w; from_ = Sexp.Atom "use site"; origin = [] }
      in
      let concat r o two : Row.constraint_ =
        Dim_eq { d1 = Concat [ Var r; Var o ]; d2 = two; origin = [] }
      in
      List.iter [ true; false ] ~f:(fun r_first ->
          let order = if r_first then "r first" else "r second" in
          let product r o =
            if r_first then total_1 [ Var r; Var o ] else total_1 [ Var o; Var r ]
          in
          (* [o] must take the top: [2_default ⊑ o], and [r^o = 2_rgb] names [r]. *)
          (let r = Row.get_var () and o = Row.get_var () in
           let label = "r^o = 2_rgb, 1_rgb ⊑ r, 2_default ⊑ o, " ^ order in
           solves_with label
             [
               [
                 product r o;
                 concat r o (Row.get_dim ~d:2 ~basis:"rgb" ());
                 bound rgb_1 r;
                 bound (plain 2) o;
               ];
             ]
             ~f:(fun env ->
               Stdio.printf "%s: r = 1_%s, o = 1_%s\n" label (basis_of env r) (basis_of env o)));
          (* The concatenation's factor [o] is also the window's output: [r] and [o] at the top
             together, and the window names [k] plain. *)
          (let r = Row.get_var () and o = Row.get_var () and k = Row.get_var () in
           let label = "r^o = 2_default under 1_rgb bounds, o the window's output, " ^ order in
           solves_with label
             [
               [
                 product r o;
                 total_1 [ Var k ];
                 concat r o (plain 2);
                 bound rgb_1 r;
                 bound rgb_1 o;
                 stride2_window o k;
               ];
             ]
             ~f:(fun env ->
               Stdio.printf "%s: r = 1_%s, o = 1_%s, k = 1_%s\n" label (basis_of env r)
                 (basis_of env o) (basis_of env k)));
          (* A stored edge [x ⊑ o]: [x] at the top forces [o] to it, and the concatenation names [r]
             plain. *)
          let r = Row.get_var () and x = Row.get_var () and o = Row.get_var () in
          let label = "r * x = 1, r^o = 2_default, 1_rgb ⊑ o, x ⊑ o, " ^ order in
          solves_with label
            [ [ product r x; concat r o (plain 2); bound rgb_1 o; edge x o ] ]
            ~f:(fun env ->
              Stdio.printf "%s: r = 1_%s, x = 1_%s, o = 1_%s\n" label (basis_of env r)
                (basis_of env x) (basis_of env o))));
  case "a window into a quotient-sized input, and a held setter" (fun () ->
      List.iter [ true; false ] ~f:(fun i_first ->
          let order = if i_first then "i's total first" else "o's total first" in
          (* [i] is the input of [2*o<+k] over a plain kernel 1, [i] and [o] each sized by its own
             total of 1: the eager [default]s fit. [i] alone at the top would refuse on its own
             commitment, as no output derives a top input from a plain kernel. *)
          (let i = Row.get_var () and o = Row.get_var () in
           let window : Row.constraint_ =
             Dim_eq
               {
                 d1 =
                   Affine
                     {
                       stride = 2;
                       over = Var o;
                       conv = Some { dilation = 1; kernel = plain 1; use_padding = false };
                       stride_offset = 0;
                     };
                 d2 = Var i;
                 origin = [];
               }
           in
           let totals =
             if i_first then [ total_1 [ Var i ]; total_1 [ Var o ] ]
             else [ total_1 [ Var o ]; total_1 [ Var i ] ]
           in
           let label = "2*o<+k over a plain kernel into i, " ^ order in
           solves_with label
             [ totals @ [ window ] ]
             ~f:(fun env ->
               Stdio.printf "%s: i = 1_%s, o = 1_%s\n" label (basis_of env i) (basis_of env o)));
          (* [r^o = 2_rgb], [1_rgb ⊑ r], and [w ⊑ o] with a setter's 2 on [w]: [r] at the top makes
             [o] [rgb], which forces [w] to [1_rgb] against the held setter. *)
          let r = Row.get_var () and o = Row.get_var () and w = Row.get_var () in
          let product = if i_first then total_1 [ Var r; Var o ] else total_1 [ Var o; Var r ] in
          let label =
            "r^o = 2_rgb, 1_rgb ⊑ r, w ⊑ o, w set to 2, " ^ if i_first then "r first" else "o first"
          in
          solves_with label
            [
              [
                product;
                Dim_eq
                  {
                    d1 = Concat [ Var r; Var o ];
                    d2 = Row.get_dim ~d:2 ~basis:"rgb" ();
                    origin = [];
                  };
                bound rgb_1 r;
                Dim_ineq { res = Var w; opnd = Var o; from_ = Sexp.Atom "use site"; origin = [] };
                Dim_size { dim = Var w; size = 2; fallback = Fallback_default; origin = [] };
              ];
            ]
            ~f:(fun env ->
              Stdio.printf "%s: r = 1_%s, o = 1_%s, w = %s\n" label (basis_of env r)
                (basis_of env o)
                (match Row.get_dim_from_env env w with
                | Some (Dim { d; basis; _ }) -> Printf.sprintf "%d_%s" d basis
                | _ -> "?"))));
  case "two deductions sharing a factor keep separate joint candidates" (fun () ->
      (* A total of 1 over [o; r], then one over [k; r] with [r^o = 2_default] under [1_rgb] bounds
         and the window [2*o<+k] over a plain 1. The first deduction's [r], [o] at the top together
         fit, and the window names [k] plain; keyed by one shared factor, the two deductions would
         merge into a candidate that puts [k] at the top too. *)
      let r = Row.get_var () and o = Row.get_var () and k = Row.get_var () in
      solves_with "[o; r] then [k; r], each with total 1"
        [
          [ total_1 [ Var o; Var r ] ];
          [
            total_1 [ Var k; Var r ];
            Dim_eq { d1 = Concat [ Var r; Var o ]; d2 = plain 2; origin = [] };
            bound rgb_1 r;
            bound rgb_1 o;
            stride2_window o k;
          ];
        ]
        ~f:(fun env ->
          Stdio.printf "shared factor: r = 1_%s, o = 1_%s, k = 1_%s\n" (basis_of env r)
            (basis_of env o) (basis_of env k)));
  (* gh-ocannl-2787: one system staged in several orders. Each order's solution is printed, and
     [same_answer] claims every order solved, or every order refused, with the same result. The
     variables are made afresh per order, always in [names]' order. *)
  let module Outcome = struct
    (* A pending constraint is neither: a refusal claim needs the solver's [Shape_error]. *)
    type t = Solved of string list | Refused of string | Pending

    let equal : t -> t -> bool = Poly.equal
  end in
  let in_orders label ~names orders =
    List.map orders ~f:(fun (order, build) ->
        let vars = List.map names ~f:(fun _ -> Row.get_var ()) in
        let outcome =
          match staged (build vars) with
          | exception Row.Shape_error (msg, _) -> Outcome.Refused msg
          | pending, env when List.is_empty pending ->
              Solved
                (List.map vars ~f:(fun v ->
                     match Row.get_dim_from_env env v with
                     | Some (Dim { d; basis; _ }) -> Printf.sprintf "%d_%s" d basis
                     | _ -> "?"))
          | _ -> Pending
        in
        (match outcome with
        | Solved bases ->
            Stdio.printf "%s, %s: %s\n" label order
              (String.concat ~sep:", " (List.map2_exn names bases ~f:(fun n b -> n ^ " = " ^ b)))
        | Refused msg -> Stdio.printf "%s, %s: refused: %s\n" label order msg
        | Pending -> Stdio.printf "%s, %s: constraints left pending\n" label order);
        outcome)
  in
  let same_answer label outcomes =
    match outcomes with
    | [] -> p (label ^ ": every order gives the same answer") false
    | first :: rest ->
        p_all ~min:1 (label ^ ": every order gives the same answer") rest ~f:(Outcome.equal first)
  in
  let solved = function Outcome.Solved _ -> true | Refused _ | Pending -> false in
  let is_refused = function Outcome.Refused _ -> true | Solved _ | Pending -> false in
  case "the eager answer, the larger deduction first" (fun () ->
      (* Totals over [o; q] and [r], [r^o = 2_default], [w ⊑ o] and [w^q = 3_default]. The search
         takes the deduction with more open factors first: [o; q]'s eager tops, then [r]'s
         [default]. Committed first, [r]'s [default] leaves no fitting choice for [o; q]. Before
         gh-ocannl-2787 the bounded candidate list gave [q] [default] with [r]'s total first and the
         top with [o; q]'s first. *)
      let label = "[o; q], [r], r^o = 2, w ⊑ o, w^q = 3" in
      let rest r o q w : Row.constraint_ list =
        [
          Dim_eq { d1 = Concat [ Var r; Var o ]; d2 = plain 2; origin = [] };
          Dim_ineq { res = Var w; opnd = Var o; from_ = Sexp.Atom "use site"; origin = [] };
          Dim_eq { d1 = Concat [ Var w; Var q ]; d2 = plain 3; origin = [] };
        ]
      in
      let outcomes =
        in_orders label ~names:[ "r"; "o"; "q"; "w" ]
          [
            ( "r's total first",
              function
              | [ r; o; q; w ] ->
                  [ [ total_1 [ Var r ] ]; total_1 [ Var o; Var q ] :: rest r o q w ]
              | _ -> assert false );
            ( "[o; q]'s total first",
              function
              | [ r; o; q; w ] ->
                  [ [ total_1 [ Var o; Var q ] ]; total_1 [ Var r ] :: rest r o q w ]
              | _ -> assert false );
          ]
      in
      p_all ~min:2 (label ^ ": solves") outcomes ~f:solved;
      same_answer label outcomes;
      (* The same with [r]'s total over [r; a; b], [a] and [b] free: now [r; a; b] goes first, and
         its tops solve [q] to 2 through [r^o] and [w^q], which refuses that branch, not the later
         decision on [o; q] that meets it. *)
      let label = "[o; q], [r; a; b], r^o = 2, w ⊑ o, w^q = 3" in
      let outcomes =
        in_orders label ~names:[ "r"; "o"; "q"; "w"; "a"; "b" ]
          [
            ( "[r; a; b]'s total first",
              function
              | [ r; o; q; w; a; b ] ->
                  [ [ total_1 [ Var r; Var a; Var b ] ]; total_1 [ Var o; Var q ] :: rest r o q w ]
              | _ -> assert false );
            ( "[o; q]'s total first",
              function
              | [ r; o; q; w; a; b ] ->
                  [ [ total_1 [ Var o; Var q ] ]; total_1 [ Var r; Var a; Var b ] :: rest r o q w ]
              | _ -> assert false );
          ]
      in
      p_all ~min:2 (label ^ ": solves") outcomes ~f:solved;
      same_answer label outcomes;
      (* The three-factor system below, after an earlier total over [k] alone: [r; o; k] goes first,
         its eager tops refuse the window, and [r], [o] at the top let the window name [k] plain,
         which satisfies [k]'s own total. *)
      let r = Row.get_var () and o = Row.get_var () and k = Row.get_var () in
      solves_with "[k], then [r; o; k] under the concatenation and the window"
        [
          [ total_1 [ Var k ] ];
          [
            total_1 [ Var r; Var o; Var k ];
            Dim_eq { d1 = Concat [ Var r; Var o ]; d2 = plain 2; origin = [] };
            bound rgb_1 r;
            bound rgb_1 o;
            stride2_window o k;
          ];
        ]
        ~f:(fun env ->
          Stdio.printf "earlier [k]: r = 1_%s, o = 1_%s, k = 1_%s\n" (basis_of env r)
            (basis_of env o) (basis_of env k)));
  case "staged deductions, each after what the earlier decisions left open" (fun () ->
      let show env v = basis_of env v in
      (* [x], then [x; k], each with total 1: [x; k], the deduction with more open factors, takes
         its eager tops first, which satisfy [x] too (gh-ocannl-2787; arrival-ordered, [x]'s
         [default] came first and left [k] alone to its closed row's [default]). *)
      (let x = Row.get_var () and k = Row.get_var () in
       solves_with "[x], then [x; k]"
         [ [ total_1 [ Var x ] ]; [ total_1 [ Var x; Var k ] ] ]
         ~f:(fun env ->
           Stdio.printf "[x], then [x; k]: x = 1_%s, k = 1_%s\n" (show env x) (show env k)));
      (* [a; b], then [a^k = 2_default], then [k; r]: the tops on [a], [b] let the concatenation
         name [k] plain before [k; r] leaves [r] alone. *)
      (let a = Row.get_var ()
       and b = Row.get_var ()
       and k = Row.get_var ()
       and r = Row.get_var () in
       solves_with "[a; b], a^k = 2, then [k; r]"
         [
           [ total_1 [ Var a; Var b ] ];
           [ Dim_eq { d1 = Concat [ Var a; Var k ]; d2 = plain 2; origin = [] } ];
           [ total_1 [ Var k; Var r ] ];
         ]
         ~f:(fun env ->
           Stdio.printf "[a; b], a^k = 2, then [k; r]: a = 1_%s, b = 1_%s, k = 1_%s, r = 1_%s\n"
             (show env a) (show env b) (show env k) (show env r)));
      (* [x], [x; k], then the three-factor system below: [r], [o] at the top and the window's plain
         [k], as alone. *)
      let x = Row.get_var () and r = Row.get_var () and o = Row.get_var () and k = Row.get_var () in
      solves_with "[x], [x; k], then [r; o; k] under the concatenation and the window"
        [
          [ total_1 [ Var x ] ];
          [ total_1 [ Var x; Var k ] ];
          [
            total_1 [ Var r; Var o; Var k ];
            Dim_eq { d1 = Concat [ Var r; Var o ]; d2 = plain 2; origin = [] };
            bound rgb_1 r;
            bound rgb_1 o;
            stride2_window o k;
          ];
        ]
        ~f:(fun env ->
          Stdio.printf "[x], [x; k], [r; o; k]: r = 1_%s, o = 1_%s, k = 1_%s\n" (show env r)
            (show env o) (show env k)));
  case "a proper subset of one deduction at the top" (fun () ->
      (* One total of 1 over [r; o; k], [r^o = 2_default] under [1_rgb] bounds, and the window
         [2*o<+k] over a plain 1: it needs [r], [o] at the top together and [k] plain, which neither
         one claim nor the whole deduction gives (refused before gh-ocannl-2787). In every factor
         order, and with the total after its equations. *)
      let label = "one total over r, o, k under the concatenation and the window" in
      let equations r o k : Row.constraint_ list =
        [
          Dim_eq { d1 = Concat [ Var r; Var o ]; d2 = plain 2; origin = [] };
          bound rgb_1 r;
          bound rgb_1 o;
          stride2_window o k;
        ]
      in
      let order name factors =
        ( name,
          function
          | [ r; o; k ] ->
              [ total_1 (List.map (factors r o k) ~f:(fun v -> Row.Var v)) :: equations r o k ]
          | _ -> assert false )
      in
      let outcomes =
        in_orders label ~names:[ "r"; "o"; "k" ]
          [
            order "[r; o; k]" (fun r o k -> [ r; o; k ]);
            order "[k; o; r]" (fun r o k -> [ k; o; r ]);
            order "[o; k; r]" (fun r o k -> [ o; k; r ]);
            ( "[r; o; k] after its equations",
              function
              | [ r; o; k ] -> [ equations r o k; [ total_1 [ Var r; Var o; Var k ] ] ]
              | _ -> assert false );
          ]
      in
      p_all ~min:4
        (label ^ ": r and o take the top, k the window's plain 1")
        outcomes
        ~f:
          (Outcome.equal
             (Solved [ "1_" ^ Row.bcast_if_1; "1_" ^ Row.bcast_if_1; "1_" ^ Row.default_basis ])));
  case "gh-ocannl-2787: many coupled factors beside the window" (fun () ->
      (* [r; o; k] with twenty more factors, each under a [1_rgb] bound, so every factor is coupled
         and [k] comes last in target order. The eager tops refuse the window, and the first subset
         one smaller, every factor but [k], solves: the subsets of each size come without walking
         the shorter suffixes that cannot hold them. *)
      let extra = List.init 20 ~f:(fun i -> "e" ^ Int.to_string i) in
      let label = "one total over r, o, twenty more and k" in
      let outcomes =
        in_orders label
          ~names:(("r" :: "o" :: extra) @ [ "k" ])
          [
            ( "as listed",
              fun vars ->
                let r = List.nth_exn vars 0 and o = List.nth_exn vars 1 in
                let k = List.last_exn vars in
                [
                  total_1 (List.map vars ~f:(fun v -> Row.Var v))
                  :: Dim_eq { d1 = Concat [ Var r; Var o ]; d2 = plain 2; origin = [] }
                  :: stride2_window o k
                  :: List.map (List.drop_last_exn vars) ~f:(bound rgb_1);
                ] );
          ]
      in
      p_all ~min:1 (label ^ ": all but k take the top, k the window's plain 1") outcomes
        ~f:(function
        | Outcome.Solved bases -> (
            match List.rev bases with
            | k :: rest ->
                String.equal k ("1_" ^ Row.default_basis)
                && List.for_all rest ~f:(String.equal ("1_" ^ Row.bcast_if_1))
            | [] -> false)
        | Refused _ | Pending -> false));
  case "gh-ocannl-2787: a repeated or aliased factor keeps the eager top" (fun () ->
      (* A closed row's eager [default] needs one open factor occurrence. A total over [x; x], or
         over [x; y] with [x = y] arriving later, has two, which the eager deduction bound to the
         top. *)
      let label = "a total of 1 over a repeated factor" in
      let repeated =
        in_orders label ~names:[ "x" ]
          [ ("[x; x]", function [ x ] -> [ [ total_1 [ Var x; Var x ] ] ] | _ -> assert false) ]
      in
      let outcomes =
        repeated
        @ in_orders label ~names:[ "x"; "y" ]
            [
              ( "[x; y], then x = y",
                function
                | [ x; y ] ->
                    [
                      [ total_1 [ Var x; Var y ] ];
                      [ Dim_eq { d1 = Var x; d2 = Var y; origin = [] } ];
                    ]
                | _ -> assert false );
            ]
      in
      p_all ~min:2 "a repeated or aliased factor takes the top" outcomes ~f:(function
        | Outcome.Solved (x :: _) -> String.equal x ("1_" ^ Row.bcast_if_1)
        | Solved [] | Refused _ | Pending -> false));
  case "gh-ocannl-2787: a setter refused by a branch's consequence" (fun () ->
      (* Totals over [r; a; b] and [o; t], [r^o = 2_rgb], [1_rgb ⊑ r], [w ⊑ o] and a setter's 2 on
         [w]. [r; a; b]'s tops make [o] [rgb] through the concatenation and [w] [rgb] through the
         edge, against the setter: that refuses the branch before [o; t]'s decision, and [o; t]'s
         tops let the concatenation name [r]. *)
      let label = "[r; a; b], [o; t], r^o = 2_rgb, 1_rgb ⊑ r, w ⊑ o, w set to 2" in
      let rest r o w : Row.constraint_ list =
        [
          Dim_eq
            { d1 = Concat [ Var r; Var o ]; d2 = Row.get_dim ~d:2 ~basis:"rgb" (); origin = [] };
          bound rgb_1 r;
          Dim_ineq { res = Var w; opnd = Var o; from_ = Sexp.Atom "use site"; origin = [] };
          Dim_size { dim = Var w; size = 2; fallback = Fallback_default; origin = [] };
        ]
      in
      let outcomes =
        in_orders label ~names:[ "r"; "o"; "w"; "a"; "b"; "t" ]
          [
            ( "[r; a; b]'s total first",
              function
              | [ r; o; w; a; b; t ] ->
                  [ [ total_1 [ Var r; Var a; Var b ] ]; total_1 [ Var o; Var t ] :: rest r o w ]
              | _ -> assert false );
            ( "[o; t]'s total first",
              function
              | [ r; o; w; a; b; t ] ->
                  [ [ total_1 [ Var o; Var t ] ]; total_1 [ Var r; Var a; Var b ] :: rest r o w ]
              | _ -> assert false );
          ]
      in
      p_all ~min:2 (label ^ ": solves") outcomes ~f:solved;
      same_answer label outcomes);
  case "gh-ocannl-2787: reversed stagings" (fun () ->
      let both label ~names first second =
        let outcomes =
          in_orders label ~names [ ("as pinned above", first); ("reversed", second) ]
        in
        same_answer label outcomes;
        outcomes
      in
      let three f = function [ a; b; c ] -> f a b c | _ -> assert false in
      let four f = function [ a; b; c; d ] -> f a b c d | _ -> assert false in
      let rok r o k : Row.constraint_ list =
        [
          total_1 [ Var r; Var o; Var k ];
          Dim_eq { d1 = Concat [ Var r; Var o ]; d2 = plain 2; origin = [] };
          bound rgb_1 r;
          bound rgb_1 o;
          stride2_window o k;
        ]
      in
      ignore
        (both "[k] and [r; o; k]" ~names:[ "r"; "o"; "k" ]
           (three (fun r o k -> [ [ total_1 [ Var k ] ]; rok r o k ]))
           (three (fun r o k -> [ rok r o k; [ total_1 [ Var k ] ] ]))
          : _ list);
      ignore
        (both "[x] and [x; k]" ~names:[ "x"; "k" ]
           (function
             | [ x; k ] -> [ [ total_1 [ Var x ] ]; [ total_1 [ Var x; Var k ] ] ]
             | _ -> assert false)
           (function
             | [ x; k ] -> [ [ total_1 [ Var x; Var k ] ]; [ total_1 [ Var x ] ] ]
             | _ -> assert false)
          : _ list);
      let concat a k : Row.constraint_ =
        Dim_eq { d1 = Concat [ Var a; Var k ]; d2 = plain 2; origin = [] }
      in
      ignore
        (both "[a; b], a^k = 2, [k; r]" ~names:[ "a"; "b"; "k"; "r" ]
           (four (fun a b k r ->
                [ [ total_1 [ Var a; Var b ] ]; [ concat a k ]; [ total_1 [ Var k; Var r ] ] ]))
           (four (fun a b k r ->
                [ [ total_1 [ Var k; Var r ] ]; [ concat a k ]; [ total_1 [ Var a; Var b ] ] ]))
          : _ list));
  case "gh-ocannl-2787: refusals reached through the search" (fun () ->
      (* A unit product with [r^o = 2_rgb] and [2_default ⊑ r], [2_default ⊑ o]: both bounds need
         the top, and two tops concatenate to a plain 2. Stage1 holds both claims, so the refusal
         comes from the search. *)
      let label = "r * o = 1, r^o = 2_rgb, 2_default bounds both" in
      let system first second : Row.constraint_ list =
        [
          total_1 [ Var first; Var second ];
          Dim_eq
            {
              d1 = Concat [ Var first; Var second ];
              d2 = Row.get_dim ~d:2 ~basis:"rgb" ();
              origin = [];
            };
          bound (plain 2) first;
          bound (plain 2) second;
        ]
      in
      (let r = Row.get_var () and o = Row.get_var () in
       let pending, _ = Row.solve_inequalities ~stage:Stage1 (system r o) Row.empty_env in
       p_all ~min:2 (label ^ ": Stage1 holds a size claim on each of r and o") [ r; o ] ~f:(fun v ->
           List.exists pending ~f:(function
             | Row.Dim_size { dim = Var x; size = 1; _ } -> Row.equal_dim_var x v
             | _ -> false)));
      let outcomes =
        in_orders label ~names:[ "r"; "o" ]
          [
            ("[r; o]", function [ r; o ] -> [ system r o ] | _ -> assert false);
            ("[o; r]", function [ r; o ] -> [ system o r ] | _ -> assert false);
          ]
      in
      p_all ~min:2 (label ^ ": every order is refused") outcomes ~f:is_refused;
      same_answer label outcomes);
  case "gh-ocannl-3000: separate unit totals can choose their tops in turn" (fun () ->
      (* The first top leaves a unit residual. Its default tag used to be committed before the
         second total could choose its own top. *)
      let label = "[r], [o], r^o = 2_default under 1_rgb bounds" in
      let split first second : Row.constraint_ list list =
        [
          [ total_1 [ Var first ] ];
          [
            total_1 [ Var second ];
            Dim_eq { d1 = Concat [ Var first; Var second ]; d2 = plain 2; origin = [] };
            bound rgb_1 first;
            bound rgb_1 second;
          ];
        ]
      in
      let outcomes =
        in_orders label ~names:[ "r"; "o" ]
          [
            ("[r] first", function [ r; o ] -> split r o | _ -> assert false);
            ("[o] first", function [ r; o ] -> split o r | _ -> assert false);
          ]
      in
      let top = "1_" ^ Row.bcast_if_1 in
      p_all ~min:2
        (label ^ ": both orders give r = o = 1_bcast_if_1")
        outcomes
        ~f:(Outcome.equal (Solved [ top; top ])));
  case "gh-ocannl-2787: a later decision cannot undo an earlier default" (fun () ->
      (* The first singleton's default leaves o and t to supply the named claim. Both need the top,
         so the later decision fails. Giving o its top first lets the search bind t and leave the
         named unit to r. *)
      let label = "[r], [o], [t], r^o^t = 3_rgb, 2_default bounds o and t" in
      let system ~reverse ~pin = function
        | [ r; o; t ] ->
            let totals =
              List.map
                (if reverse then [ t; o; r ] else [ r; o; t ])
                ~f:(fun v -> [ total_1 [ Var v ] ])
            in
            let given : Row.constraint_ list list =
              if pin then [ [ Dim_eq { d1 = Var o; d2 = Row.get_bcast_dim ~d:1 (); origin = [] } ] ]
              else []
            in
            given @ totals
            @ [
                [
                  Row.Dim_eq
                    {
                      d1 = Concat [ Var r; Var o; Var t ];
                      d2 = Row.get_dim ~d:3 ~basis:"rgb" ();
                      origin = [];
                    };
                  bound (plain 2) o;
                  bound (plain 2) t;
                ];
              ]
        | _ -> assert false
      in
      let orders ~pin =
        in_orders
          (if pin then label ^ ", o given" else label)
          ~names:[ "r"; "o"; "t" ]
          [ ("r first", system ~reverse:false ~pin); ("t first", system ~reverse:true ~pin) ]
      in
      p_all ~min:2
        (label ^ ": both orders refuse without backtracking")
        (orders ~pin:false) ~f:is_refused;
      let top = "1_" ^ Row.bcast_if_1 in
      p_all ~min:2
        (label ^ ": stating o's top first leaves the named unit to r")
        (orders ~pin:true)
        ~f:(Outcome.equal (Solved [ "1_rgb"; top; top ])));
  case "a quotient above 1 commits its default at once: an intended refusal" (fun () ->
      (* gh-ocannl-2787: a total of 3 over one factor binds [3_default] when it is deduced, so a
         strict [3_rgb] arriving later is refused, and arriving first it is accepted. Held instead,
         every total-derived size would wait past Stage1. *)
      let total_3 v : Row.constraint_ =
        Rows_constr
          {
            r =
              One_row
                {
                  beg_dims = [];
                  dims = [ Var v ];
                  bcast = Broadcastable;
                  prov = Row.empty_provenance;
                };
            constr = Total_elems { numerator = Num_elems 3; divided_by = []; keep_axis = false };
            origin = [];
          }
      in
      let data v : Row.constraint_ =
        Dim_eq { d1 = Var v; d2 = Row.get_dim ~d:3 ~basis:"rgb" (); origin = [] }
      in
      let outcomes =
        in_orders "a total of 3 over [v] and a strict v = 3_rgb" ~names:[ "v" ]
          [
            ( "the total first",
              function [ v ] -> [ [ total_3 v ]; [ data v ] ] | _ -> assert false );
            ("the data first", function [ v ] -> [ [ data v ]; [ total_3 v ] ] | _ -> assert false);
          ]
      in
      p "the total first: refused, as intended"
        (match outcomes with [ first; _ ] -> is_refused first | _ -> false);
      p "the data first: v = 3_rgb"
        (match outcomes with [ _; Solved [ "3_rgb" ] ] -> true | _ -> false));
  case "set_equal carries a closed free dimension's broadcast top" (fun () ->
      let n = Shape.get_variable_ref "n" in
      ignore (dims (capture n (leaf ())));
      let m = Shape.get_variable_ref "n" in
      let plain =
        NTDSL.init ~l:"plain_one" ~prec:Ir.Ops.single ~b:[] ~o:[ 1 ] ~f:(fun _ -> 2.) ()
      in
      ignore (dims (capture m plain));
      refused "set_equal refuses a closed broadcast top against a plain 1" (fun () ->
          Shape.set_equal n m))
