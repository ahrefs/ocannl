(* gh-ocannl-2191: a concatenation equation with tagged components gets one verdict in every order.

   The search is t2129's (gh-ocannl-2129, [test_trial_rollback]'s pool of windows, bounds, shared
   kernels and window pairs) with the concatenations added that it found order-dependent: [[v; u]]
   against a tagged size, and [[u; 2v]] against [[k; 2_t]], for each tag. Every store of two
   constraints, and of three where the third is open, is solved in every order, each constraint
   registered at its own Stage 1 pass as an operation would be, the variables closed by a shape row
   as a tensor's would be. On master [3ac86187c] 96 of the 16,730 stores depended on order, 32 of
   them refused in some orders; and in 1,492 runs the solver refused its own answer when told it
   first. Three things decided a basis on partial information: [bcast_if_1] above size 1 was
   claim-free inside concatenations alone, the [Concat]/[Dim] residual took a solved claim against a
   [default] size the fully solved arm refuses, and the [Concat]/[Concat] arms dropped one side's
   claim (subtracting a solved side, cancelling to a zero residual, cancelling claimed equal
   components).

   The claims: no store's verdict or solution depends on order; an answer is accepted when stated up
   front; registering a store's constraints in one batch agrees with registering them one by one;
   positive controls stay accepted, so refusing everything fails. Nonidentity stride families
   (gh-ocannl-2245) include plain and padded strides, solved inputs, identities and pairs. Strides
   enter every two-constraint store; three-constraint stores use the window/concat pool, including
   gh-ocannl-2254's fixed [u = 3 T] family. A solved/pinned matrix checks both equation orientations
   and registration orders. Before adding the stride families, the fixed family gave 21,124 stores,
   14 order-dependent before its fix: 12 from composite window kernels and two from gh-ocannl-2095's
   residual basis choice. Those two stores remain named, counted exceptions; every other store
   remains subject to all three claims. gh-ocannl-2268 adds a waiting-side use-site bound to
   gh-ocannl-2223's shared-claim example, solved in every order. No accepted answer sizes a
   component to 0, since none of these is discardable (gh-ocannl-2316), and a 0 stated for one is
   refused in every order and batched (gh-ocannl-2368). Counts go to stderr. The search runs whole.

   BOUNDED OUTCOMES (gh-ocannl-2369). Build [./test/einsum/test_concat_order_independence.exe] and
   [./test/einsum/ocannl_config]. After a successful build, run
   [./test_concat_order_independence.exe --dump-bounded-outcomes=/abs/path/out.tsv] from
   [_build/default/test/einsum]. A failed build can leave a previous executable there. Each
   tab-separated row gives a store, its order (zero-based constraint indices or [batch]), and the
   outcome, including each accepted variable's size and basis or [unsized]. The dump appears only
   once complete. It covers the bounded sub-search and is published before the solver verdicts, so a
   regression run can still be compared. A failed write preserves an earlier complete dump at that
   path. A retry reclaims expired staging files for that destination. Use a fresh path to identify
   the current run by its output file. The flag alone enables the export and leaves stdout and the
   verdicts alone. From the repo root, run [python3 tools/compare-bounded-outcomes.py BASE.tsv
   HEAD.tsv]. It compares by (store, order) and exits 1 on differences. To expect exactly N newly
   accepted rows, pass [--expect-refused-to-accepted N]; see [--help] for the other transition
   counts. Missing keys always fail the comparison, and malformed dumps (including duplicates) exit
   2. *)

open! Base
open Ocannl
open Verdict.Claims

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

let tagged d basis = Row.get_dim ~d ~basis ()
let eq d1 d2 : Row.constraint_ = Row.Dim_eq { d1; d2; origin }
let ineq res opnd : Row.constraint_ = Row.Dim_ineq { res; opnd; from_ = Sexp.Atom "test"; origin }
let closing = [ Row.Stage5; Stage6a; Stage6b; Stage7 ]

(* What closes [vs]: a shape row holding them, as a tensor's would. *)
let close vs : Row.constraint_ =
  Row.Shape_row
    ( {
        beg_dims = [];
        dims = List.map vs ~f:(fun v -> Row.Var v);
        bcast = Broadcastable;
        prov = Row.provenance ~sh_id:2191 ~kind:`Output;
      },
      origin )

let run ?(init = Row.empty_env) batches =
  List.fold batches
    ~init:(Ok ([], init))
    ~f:(fun acc (stage, cs) ->
      Result.bind acc ~f:(fun (deferred, env) ->
          match Row.solve_inequalities ~stage (deferred @ cs) env with
          | r -> Ok r
          | exception Row.Shape_error (msg, _) -> Error msg))

let window ?(stride = 1) ~kernel over =
  Row.Affine
    { stride; over; conv = Some { dilation = 1; kernel; use_padding = false }; stride_offset = 0 }

let strided ?(padded = false) stride over =
  Row.Affine
    {
      stride;
      over;
      conv =
        (if padded then Some { dilation = 1; kernel = tagged 3 "h"; use_padding = true } else None);
      stride_offset = 0;
    }

let tags = [ Row.default_basis; Row.bcast_if_1; "a"; "h" ]

let rec permutations = function
  | [] -> [ [] ]
  | xs ->
      List.concat_mapi xs ~f:(fun i x ->
          let rest = List.filteri xs ~f:(fun j _ -> j <> i) in
          List.map (permutations rest) ~f:(fun perm -> x :: perm))

type item = { name : string; mk : Row.dim_var -> Row.dim_var -> Row.dim_var -> Row.constraint_ }

let pool =
  let wins =
    List.concat_map tags ~f:(fun kt ->
        List.concat_map tags ~f:(fun it ->
            List.map
              [ (1, 3, 3); (1, 1, 1); (2, 3, 5) ]
              ~f:(fun (stride, ks, is) ->
                {
                  name = Printf.sprintf "w(s%d,k%d %s)(v)=%d %s" stride ks kt is it;
                  mk =
                    (fun v _ _ -> eq (window ~stride ~kernel:(tagged ks kt) (Var v)) (tagged is it));
                })))
  and bounds =
    List.concat_map tags ~f:(fun t ->
        List.map [ 1; 3 ] ~f:(fun d ->
            { name = Printf.sprintf "v>=%d %s" d t; mk = (fun v _ _ -> ineq (tagged d t) (Var v)) }))
  and kernels =
    List.concat_map tags ~f:(fun et ->
        List.map tags ~f:(fun it ->
            {
              name = Printf.sprintf "w(k)(1 %s)=3 %s" et it;
              mk = (fun _ _ k -> eq (window ~kernel:(Var k) (tagged 1 et)) (tagged 3 it));
            }))
  and pairs =
    List.map tags ~f:(fun kt ->
        {
          name = Printf.sprintf "w(k3 %s)(v)=w(k3 %s)(u)" kt kt;
          mk =
            (fun v u _ ->
              eq (window ~kernel:(tagged 3 kt) (Var v)) (window ~kernel:(tagged 3 kt) (Var u)));
        })
  and concats =
    List.concat_map tags ~f:(fun t ->
        [
          {
            name = Printf.sprintf "[u; 2v]=[k; 2 %s]" t;
            mk =
              (fun v u k ->
                eq
                  (Row.Concat
                     [ Var u; Affine { stride = 2; over = Var v; conv = None; stride_offset = 0 } ])
                  (Row.Concat [ Var k; tagged 2 t ]));
          };
          {
            name = Printf.sprintf "[v; u]=4 %s" t;
            mk = (fun v u _ -> eq (Row.Concat [ Var v; Var u ]) (tagged 4 t));
          };
        ])
  and fixed =
    List.map tags ~f:(fun t ->
        { name = Printf.sprintf "u=3 %s" t; mk = (fun _ u _ -> eq (Var u) (tagged 3 t)) })
  in
  let strides =
    List.concat_map [ false; true ] ~f:(fun padded ->
        List.concat_map [ 1; 2 ] ~f:(fun stride ->
            List.concat_map [ 1; 2 ] ~f:(fun d ->
                List.map tags ~f:(fun t ->
                    {
                      name = Printf.sprintf "stride(p%b,s%d)(v)=%d %s" padded stride d t;
                      mk = (fun v _ _ -> eq (strided ~padded stride (Var v)) (tagged d t));
                    }))))
  in
  let stride_pairs =
    List.map [ 1; 2 ] ~f:(fun stride ->
        {
          name = Printf.sprintf "stride(pair,s%d)" stride;
          mk = (fun v u _ -> eq (strided 2 (Var v)) (strided stride (Var u)));
        })
  in
  wins @ bounds @ kernels @ pairs @ concats @ fixed @ strides @ stride_pairs

let item name = List.find_exn pool ~f:(fun i -> String.equal i.name name)

(* A solution: each variable's size and basis, or [None] where it stays unsized. *)
type solution = (string * (int * string) option) list

let solution_to_string (sol : solution) =
  String.concat ~sep:" "
    (List.map sol ~f:(fun (n, x) ->
         n ^ "=" ^ match x with Some (d, b) -> Printf.sprintf "%d of %s" d b | None -> "unsized"))

let has sol name d basis =
  Option.equal
    (fun (d1, b1) (d2, b2) -> d1 = d2 && String.equal b1 b2)
    (List.Assoc.find_exn sol ~equal:String.equal name)
    (Some (d, basis))

type outcome = Refused | Accepted of solution

let outcome_to_string = function Refused -> "refused" | Accepted sol -> solution_to_string sol
let equal_outcome o1 o2 = String.equal (outcome_to_string o1) (outcome_to_string o2)

(* Solve [items] in [order]: one constraint per Stage 1 pass ([batched] puts them in one), after
   [pins], each fixing a variable to a value first. *)
let solve ?(batched = false) ?(pins = []) ?(close_u = true) items order =
  let v = Row.get_var () and u = Row.get_var () and k = Row.get_var () in
  let vars = [ ("v", v); ("u", u); ("k", k) ] in
  let pins =
    List.filter_map pins ~f:(fun (n, x) ->
        Option.map x ~f:(fun (d, b) ->
            eq (Var (List.Assoc.find_exn vars ~equal:String.equal n)) (tagged d b)))
  in
  let cs = pins @ List.map order ~f:(fun i -> (List.nth_exn items i).mk v u k) in
  let registered =
    if batched then [ (Row.Stage1, cs) ] else List.map cs ~f:(fun c -> (Row.Stage1, [ c ]))
  in
  match
    run
      (registered
      @ List.map [ Row.Stage2; Stage3 ] ~f:(fun s -> (s, []))
      @ [ (Row.Stage4, [ close (if close_u then [ v; u; k ] else [ v; k ]) ]) ]
      @ List.map closing ~f:(fun s -> (s, [])))
  with
  | Error _ -> Refused
  | Ok (_, env) ->
      Accepted
        (List.map vars ~f:(fun (n, var) ->
             ( n,
               match Row.get_dim_from_env env var with
               | Some (Dim { d; basis; _ }) -> Some (d, basis)
               | _ -> None )))

let store_name items = String.concat ~sep:" ; " (List.map items ~f:(fun i -> i.name))
let orders items = permutations (List.init (List.length items) ~f:Fn.id)
let outcomes ?close_u items = List.map (orders items) ~f:(solve ?close_u items)

let batch ?close_u items =
  solve ?close_u ~batched:true items (List.init (List.length items) ~f:Fn.id)

type store = { items : item list; outs : outcome list; batched : outcome Lazy.t }

let store ?close_u items =
  { items; outs = outcomes ?close_u items; batched = lazy (batch ?close_u items) }

let bounded_outcomes_path () =
  let flag = "--dump-bounded-outcomes" in
  match
    Array.filter_map (Sys.get_argv ()) ~f:(fun arg ->
        if String.equal arg flag then failwith (flag ^ " requires =PATH");
        String.chop_prefix arg ~prefix:(flag ^ "="))
  with
  | [||] -> None
  | [| path |] when not (String.is_empty path) -> Some path
  | _ -> failwith (flag ^ " requires one nonempty output path")

let dump_bounded_outcomes path stores =
  Utils.Atomic_file.cleanup_stale_for path;
  Utils.Atomic_file.with_channel ~path () ~f:(fun out ->
      List.iter stores ~f:(fun ({ items; outs; batched }, _) ->
          let name = store_name items in
          let write run outcome =
            Stdio.Out_channel.fprintf out "%s\t%s\t%s\n" name run (outcome_to_string outcome)
          in
          List.iter2_exn (orders items) outs ~f:(fun order outcome ->
              write (String.concat ~sep:"," (List.map order ~f:Int.to_string)) outcome);
          write "batch" (Lazy.force batched)))

let check_bounded_dump_publication () =
  let path = Stdlib.Filename.temp_file "ocannl-bounded-outcomes-" ".tsv" in
  Stdlib.Sys.remove path;
  Exn.protect
    ~finally:(fun () -> if Stdlib.Sys.file_exists path then Stdlib.Sys.remove path)
    ~f:(fun () ->
      let exception Batch_interrupted in
      (* The ordered row is written before the exporter forces the failing batch. *)
      let fixture =
        {
          items = [ List.hd_exn pool ];
          outs = [ Refused ];
          batched = lazy (raise Batch_interrupted);
        }
      in
      let interrupted =
        match dump_bounded_outcomes path [ (fixture, false) ] with
        | () -> false
        | exception Batch_interrupted -> true
      in
      p "bounded dump propagates a failed batch" interrupted;
      p "a failed batch leaves no published bounded dump" (not (Stdlib.Sys.file_exists path)))

let order_dependent { items; outs; _ } =
  let dependent = not (List.for_all outs ~f:(equal_outcome (List.hd_exn outs))) in
  if dependent then
    Stdio.eprintf "order-dependent: %s => %s (not part of the golden)\n" (store_name items)
      (String.concat ~sep:" | " (List.map outs ~f:outcome_to_string));
  dependent

(* An answer the solver gives, stated first, is one it accepts. *)
let refuses_own_answer (items, order, sol) =
  match solve ~pins:sol items order with
  | Accepted _ -> false
  | Refused ->
      Stdio.eprintf "refuses its own answer: %s => %s (not part of the golden)\n" (store_name items)
        (solution_to_string sol);
      true

let batch_differs { items; outs; batched } =
  let batched = Lazy.force batched in
  let differs = not (equal_outcome batched (List.hd_exn outs)) in
  if differs then
    Stdio.eprintf "batched differs: %s => %s against %s (not part of the golden)\n"
      (store_name items) (outcome_to_string batched)
      (outcome_to_string (List.hd_exn outs));
  differs

let rec choose k = function
  | _ when k = 0 -> [ [] ]
  | [] -> []
  | x :: xs -> List.map (choose (k - 1) xs) ~f:(fun c -> x :: c) @ choose k xs

let stride_matrix () =
  let cases =
    List.cartesian_product [ false; true ] [ 1; 2 ]
    |> List.concat_map ~f:(fun (padded, stride) ->
        List.cartesian_product [ 1; 2 ] tags
        |> List.concat_map ~f:(fun (d, basis) ->
            List.cartesian_product tags [ false; true ]
            |> List.map ~f:(fun (input_basis, reverse) ->
                (padded, stride, d, basis, input_basis, reverse))))
    |> List.concat_map ~f:(fun c -> List.map [ [ 0; 1 ]; [ 1; 0 ] ] ~f:(fun order -> (c, order)))
  in
  p_all "stride basis rule agrees with pinned extents in both orientations and orders" cases
    ~f:(fun ((padded, stride, d, basis, input_basis, reverse), order) ->
      let expected_basis =
        if stride = 2 && d = 1 && String.equal basis Row.bcast_if_1 then Row.default_basis
        else basis
      in
      let items =
        [
          { name = "pinned extent"; mk = (fun v _ _ -> eq (Var v) (tagged d basis)) };
          {
            name = "stride";
            mk =
              (fun v _ _ ->
                let affine = strided ~padded stride (Var v)
                and input = tagged (stride * d) input_basis in
                if reverse then eq input affine else eq affine input);
          };
        ]
      in
      match solve items order with
      | Accepted _ -> String.equal expected_basis input_basis
      | Refused -> not (String.equal expected_basis input_basis))

let stride_pair_controls () =
  let pairs =
    List.cartesian_product [ false; true ] [ false; true ]
    |> List.concat_map ~f:(fun (left, right) ->
        List.map [ false; true ] ~f:(fun reverse ->
            {
              name = "stride pair";
              mk =
                (fun v u _ ->
                  let lhs = strided ~padded:left 2 (Var v)
                  and rhs = strided ~padded:right 2 (Var u) in
                  if reverse then eq rhs lhs else eq lhs rhs);
            }))
  in
  let pinned =
    List.cartesian_product pairs [ (2, "a"); (4, Row.default_basis); (1, Row.bcast_if_1) ]
    |> List.concat_map ~f:(fun (pair, (d, basis)) ->
        let pin = { name = "pin"; mk = (fun v _ _ -> eq (Var v) (tagged d basis)) } in
        List.map [ [ 0; 1 ]; [ 1; 0 ] ] ~f:(fun order -> (pair, pin, d, basis, order)))
  in
  p_all ~min:48 "pinned stride pairs size the other extent in both orders" pinned
    ~f:(fun (pair, pin, d, basis, order) ->
      match solve [ pair; pin ] order with
      | Refused -> false
      | Accepted sol ->
          let expected =
            if d = 1 && String.equal basis Row.bcast_if_1 then Row.default_basis else basis
          in
          Option.equal
            (fun (d1, b1) (d2, b2) -> d1 = d2 && String.equal b1 b2)
            (List.Assoc.find_exn sol ~equal:String.equal "u")
            (Some (d, expected)));
  p_all ~min:8 "open stride pairs close to equal sized extents" pairs ~f:(fun pair ->
      match solve [ pair ] [ 0 ] with
      | Refused -> false
      | Accepted sol -> (
          match
            ( List.Assoc.find_exn sol ~equal:String.equal "v",
              List.Assoc.find_exn sol ~equal:String.equal "u" )
          with
          | Some (d1, b1), Some (d2, b2) -> d1 > 0 && d1 = d2 && String.equal b1 b2
          | _ -> false))

let () =
  let dump_path = bounded_outcomes_path () in
  (* As in [test_trial_rollback]: a third constraint is an open window, a shared kernel, a pair or a
     concatenation. *)
  let held =
    List.filter pool ~f:(fun i ->
        not
          (String.is_prefix i.name ~prefix:"stride("
          || String.is_prefix i.name ~prefix:"v>="
          || String.is_prefix i.name ~prefix:"w(s1,k1"
          || String.is_prefix i.name ~prefix:"w(s2"))
  in
  let stores = List.map (choose 2 pool @ choose 3 held) ~f:(fun items -> store items) in
  let original =
    List.filter stores ~f:(fun { items; _ } ->
        List.for_all items ~f:(fun i -> not (String.is_prefix i.name ~prefix:"stride(")))
  in
  Stdio.eprintf "%d original stores, %d accepted in some order (not part of the golden)\n"
    (List.length original)
    (List.count original ~f:(fun { outs; _ } ->
         List.exists outs ~f:(function Accepted _ -> true | Refused -> false)));
  let accepted_runs =
    List.concat_map stores ~f:(fun { items; outs; _ } ->
        List.filter_map
          (List.zip_exn (orders items) outs)
          ~f:(fun (order, out) ->
            match out with Refused -> None | Accepted sol -> Some (items, order, sol)))
  in
  let accepted_stores =
    List.count stores ~f:(fun { outs; _ } ->
        List.exists outs ~f:(function Accepted _ -> true | Refused -> false))
  in
  Stdio.eprintf "%d stores, %d accepted in some order, %d accepted runs (not part of the golden)\n"
    (List.length stores) accepted_stores (List.length accepted_runs);
  let stride_top_stores =
    let concat = item "[u; 2v]=[k; 2 default]" in
    let pairs = List.filter pool ~f:(fun i -> String.is_prefix i.name ~prefix:"w(k3 ") in
    let top_sources =
      List.filter pool ~f:(fun i ->
          String.is_prefix i.name ~prefix:"v>="
          || String.is_prefix i.name ~prefix:"w(k3 "
          || String.equal i.name "w(s1,k1 default)(v)=1 bcast_if_1"
          || String.equal i.name "w(s1,k1 bcast_if_1)(v)=1 bcast_if_1")
    in
    List.map top_sources ~f:(fun i -> [ i; concat ])
    @ List.map (choose 2 pairs) ~f:(fun is -> is @ [ concat ])
  in
  Stdio.eprintf "%d stride-top stores (not part of the golden)\n" (List.length stride_top_stores);
  let known_2095 { items; _ } =
    List.exists [ "a"; "h" ] ~f:(fun tag ->
        String.equal (store_name items)
          (Printf.sprintf "w(s1,k3 default)(v)=3 %s ; [v; u]=4 %s ; u=3 default" tag tag))
  in
  (* gh-ocannl-2268's sub-search: gh-ocannl-2223's store with at most one bound on [k] and at most
     one on [u], sizes 2-6, every tag on the bounds and on the store. The pool above bounds only
     [v], so it never reaches [concat_bounded_waiting]; this does. Its reach: a non-default shared
     claim and a bound on [k] above the sum difference plus 1 (here 3). *)
  let bounded_stores =
    let bound name pick =
      None
      :: List.concat_map [ 2; 3; 4; 5; 6 ] ~f:(fun d ->
          List.map tags ~f:(fun t ->
              Some
                {
                  name = Printf.sprintf "%s >= %d %s" name d t;
                  mk = (fun _ u k -> ineq (tagged d t) (Var (pick u k)));
                }))
    in
    List.concat_map tags ~f:(fun t ->
        List.concat_map
          (bound "k" (fun _ k -> k))
          ~f:(fun kb ->
            List.map
              (bound "u" (fun u _ -> u))
              ~f:(fun ub ->
                let items =
                  List.map [ "w(s2,k3 default)(v)=5 " ^ t; "[u; 2v]=[k; 2 " ^ t ^ "]" ] ~f:item
                  @ Option.to_list kb @ Option.to_list ub
                in
                let in_reach =
                  (not (String.equal t Row.default_basis))
                  && Option.exists kb ~f:(fun b ->
                      List.exists [ 4; 5; 6 ] ~f:(fun d ->
                          String.is_prefix b.name ~prefix:(Printf.sprintf "k >= %d " d)))
                in
                (store items, in_reach))))
  in
  (* The two impossible zero residuals below need a shared open [k] in the GLB trial. Keep these
     named stores outside [pool] and the waiting-side bound rule's reach. Only the window has an
     extent [u] to close; closing a dummy variable would invent a broadcast unit for the symbol. *)
  let impossible_zero ~close_u name component =
    let bound parts v k = ineq (Row.Concat ((Row.Var k :: parts) @ [ tagged 3 "rgb" ])) (Var v) in
    ( store ~close_u
        [
          { name = "v >= [k; " ^ name ^ "; 3 rgb]"; mk = (fun v u k -> bound [ component u ] v k) };
          { name = "v >= [k; 3 rgb]"; mk = (fun v _ k -> bound [] v k) };
        ],
      false )
  in
  let bounded_stores =
    bounded_stores
    @ [
        impossible_zero ~close_u:false "sym(3)" (fun _ ->
            let sym, _ = Ir.Indexing.get_static_symbol ~static_range:3 Ir.Indexing.Empty in
            Row.get_sym_dim sym);
        impossible_zero ~close_u:true "w(k3 default)(u)" (fun u ->
            window ~kernel:(tagged 3 Row.default_basis) (Var u));
      ]
  in
  Option.iter dump_path ~f:(fun path -> dump_bounded_outcomes path bounded_stores);
  let bounded_accepted =
    List.count bounded_stores ~f:(fun ({ outs; _ }, _) ->
        List.exists outs ~f:(function Accepted _ -> true | Refused -> false))
  and reach_accepted =
    List.count bounded_stores ~f:(fun ({ outs; _ }, in_reach) ->
        in_reach && List.exists outs ~f:(function Accepted _ -> true | Refused -> false))
  in
  Stdio.eprintf
    "%d bounded stores, %d accepted in some order; %d in the rule's reach, %d of them accepted \
     (not part of the golden)\n"
    (List.length bounded_stores) bounded_accepted
    (List.count bounded_stores ~f:snd)
    reach_accepted;
  (* A component sized 0. Only a block spec's discardable component may be empty, and these stores
     have none, so no accepted answer may size one to 0 (gh-ocannl-2316): concatenation arithmetic
     waits instead of sizing it, and a zero residual carries no claim. On the base, eighteen bounded
     runs (three stores, [k >= 2_t] for [t] = [default], [a], [h]) sized [u] to 0, and the named
     ones were refused when stated first. *)
  let zero_component (_, _, sol) =
    List.exists sol ~f:(fun (_, x) -> Option.exists x ~f:(fun (d, _) -> d = 0))
  in
  let bounded_runs =
    List.concat_map bounded_stores ~f:(fun ({ items; outs; _ }, _) ->
        List.filter_map
          (List.zip_exn (orders items) outs)
          ~f:(fun (order, out) ->
            match out with Refused -> None | Accepted sol -> Some (items, order, sol)))
  in
  let dependent = List.filter stores ~f:order_dependent in
  Stdio.eprintf "%d order-dependent stores, %d named #2095 exceptions (not part of the golden)\n"
    (List.length dependent) (List.count stores ~f:known_2095);
  let verdicts names = outcomes (List.map names ~f:item) in
  Verdict.case "bounded dump publication" check_bounded_dump_publication;
  Verdict.case "stride basis derivation" stride_matrix;
  Verdict.case "stride pair solutions" stride_pair_controls;
  Verdict.case "concatenations with tagged components settle alike in every order" (fun () ->
      p "exactly two order-dependent stores are #2095 residue"
        (List.count dependent ~f:known_2095 = 2);
      p_none ~min:16000 "stores whose verdict or solution depends on the order, except #2095"
        (List.filter stores ~f:(Fn.non known_2095))
        ~f:order_dependent;
      p_none ~min:7000 "accepted answers refused when stated up front" accepted_runs
        ~f:refuses_own_answer;
      p_none ~min:7000 "accepted runs that size a component to 0" accepted_runs ~f:zero_component;
      p_none ~min:16000 "stores registered in one batch settling otherwise" stores ~f:batch_differs;
      p "over 1,500 stores are accepted, so refusing everything fails" (accepted_stores > 1500);
      List.iter [ "a"; "h"; Row.bcast_if_1 ] ~f:(fun tag ->
          p_all
            ("shared claim with a zero residual settles to u = 1, k = 3_" ^ tag)
            (let names = [ "w(s2,k3 default)(v)=5 " ^ tag; "[u; 2v]=[k; 2 " ^ tag ^ "]" ] in
             let outs = verdicts names in
             Stdio.eprintf "shared-claim control: %s => %s (not part of the golden)\n"
               (String.concat ~sep:" ; " names)
               (String.concat ~sep:" | " (List.map outs ~f:outcome_to_string));
             outs)
            ~f:(function
              | Accepted sol ->
                  has sol "v" 2 tag && has sol "u" 1 Row.bcast_if_1 && has sol "k" 3 tag
              | Refused -> false));
      List.iter [ "a"; "h"; Row.bcast_if_1 ] ~f:(fun tag ->
          let items =
            List.map [ "w(s2,k3 default)(v)=5 " ^ tag; "[u; 2v]=[k; 2 " ^ tag ^ "]" ] ~f:item
            @ [
                {
                  name = "k = 3 default";
                  mk = (fun _ _ k -> eq (Var k) (tagged 3 Row.default_basis));
                };
              ]
          in
          p_all ("a later plain k keeps both concatenations' shared claim " ^ tag) (outcomes items)
            ~f:(function
            | Accepted sol -> has sol "u" 1 tag
            | Refused -> false));
      (* gh-ocannl-2268: a use-site bound on the waiting side. The sum forces k above 1, so k takes
         its bound and the equation sizes u with the shared claim: the answer accepted when stated
         up front. A bound below the sum's minimum (k >= u + 2 >= 3) stays refused, and one at it
         keeps the base's closing order (the local review's store). *)
      List.iter [ "a"; "h"; Row.bcast_if_1 ] ~f:(fun tag ->
          let bounded d =
            List.map [ "w(s2,k3 default)(v)=5 " ^ tag; "[u; 2v]=[k; 2 " ^ tag ^ "]" ] ~f:item
            @ [
                {
                  name = Printf.sprintf "k >= %d default" d;
                  mk = (fun _ _ k -> ineq (tagged d Row.default_basis) (Var k));
                };
              ]
          in
          let items = bounded 5 in
          let ground = function
            | Accepted sol ->
                has sol "v" 2 tag && has sol "u" 3 tag && has sol "k" 5 Row.default_basis
            | Refused -> false
          in
          let outs = outcomes items in
          Stdio.eprintf "waiting-side bound: %s => %s (not part of the golden)\n" (store_name items)
            (String.concat ~sep:" | " (List.map outs ~f:outcome_to_string));
          p_all ~min:6
            ("a waiting-side k >= 5_default settles to u = 3_" ^ tag
           ^ ", k = 5_default in every order")
            outs ~f:ground;
          p
            ("and so does registering that store in one batch, " ^ tag)
            (ground (solve ~batched:true items [ 0; 1; 2 ]));
          p_all ~min:6
            ("u = 3_" ^ tag ^ ", k = 5_default is accepted when stated up front in every order")
            (orders items)
            ~f:(fun order ->
              ground
                (solve
                   ~pins:
                     [
                       ("v", Some (2, tag)); ("u", Some (3, tag)); ("k", Some (5, Row.default_basis));
                     ]
                   items order));
          p_all ~min:6
            ("a waiting-side k >= 2_default, below the sum's minimum, is refused in every order, "
           ^ tag)
            (outcomes (bounded 2))
            ~f:(equal_outcome Refused);
          (* At the sum's minimum the closing side's guess already reaches k's bound and stays
             claim-free, as u's own plain bound needs: k is not closed first there. *)
          let at_minimum =
            List.map [ "w(s2,k3 default)(v)=5 " ^ tag; "[u; 2v]=[k; 2 " ^ tag ^ "]" ] ~f:item
            @ [
                { name = "k >= 3 " ^ tag; mk = (fun _ _ k -> ineq (tagged 3 tag) (Var k)) };
                {
                  name = "u >= 2 default";
                  mk = (fun _ u _ -> ineq (tagged 2 Row.default_basis) (Var u));
                };
              ]
          in
          p_all ~min:24
            ("k >= 3_" ^ tag ^ " with u >= 2_default settles to u = 1_bcast_if_1, k = 3_" ^ tag
           ^ " in every order")
            (outcomes at_minimum)
            ~f:(function
              | Accepted sol ->
                  has sol "v" 2 tag && has sol "u" 1 Row.bcast_if_1 && has sol "k" 3 tag
              | Refused -> false));
      (* gh-ocannl-2317: both sums already carry the shared claim, so the free components can retain
         their own plain bounds. At the sum's minimum the unbounded component takes the claim from
         the positive residual instead. *)
      let shared = List.map [ "w(s2,k3 default)(v)=5 a"; "[u; 2v]=[k; 2 a]" ] ~f:item in
      let plain_bound label pick d =
        {
          name = Printf.sprintf "%s >= %d default" label d;
          mk = (fun _ u k -> ineq (tagged d Row.default_basis) (Var (pick u k)));
        }
      in
      let check_plain_bounds label ~n ~k ~u ~u_basis additional =
        let items = shared @ (plain_bound "k" (fun _ k -> k) k :: additional) in
        let ground = function
          | Accepted sol ->
              has sol "v" 2 "a" && has sol "u" u u_basis && has sol "k" k Row.default_basis
          | Refused -> false
        in
        p_all ~min:n (label ^ " in every order") (outcomes items) ~f:ground;
        p (label ^ " in one batch") (ground (batch items));
        let pins =
          [ ("v", Some (2, "a")); ("u", Some (u, u_basis)); ("k", Some (k, Row.default_basis)) ]
        in
        p_all ~min:n (label ^ " when stated up front") (orders items) ~f:(fun order ->
            ground (solve ~pins items order))
      in
      check_plain_bounds "k >= 5_default with u >= 3_default gives both plain sizes" ~n:24 ~k:5 ~u:3
        ~u_basis:Row.default_basis
        [ plain_bound "u" (fun u _ -> u) 3 ];
      check_plain_bounds "k >= 3_default with no u bound gives u = 1_a and k = 3_default" ~n:6 ~k:3
        ~u:1 ~u_basis:"a" [];
      let bounded = List.map bounded_stores ~f:fst in
      (* These two bounds fix both components. The size-one residual can satisfy its bound only as
         the broadcast top, without claiming the prefix's basis. *)
      let check_shared_bounds ~k_size ~k_basis ~u_bound:(u_bound, u_bound_basis) ~u_size ~u_basis =
        let name =
          Printf.sprintf "%s ; k >= %d %s ; u >= %d %s" (store_name shared) k_size k_basis u_bound
            u_bound_basis
        in
        let { items; outs; batched } =
          List.find_exn bounded ~f:(fun { items; _ } -> String.equal name (store_name items))
        in
        let pins =
          [ ("v", Some (2, "a")); ("u", Some (u_size, u_basis)); ("k", Some (k_size, k_basis)) ]
        in
        let ground = function
          | Accepted sol -> equal_outcome (Accepted sol) (Accepted pins)
          | Refused -> false
        in
        claim
          (name ^ " settles to its exact witness in all 24 orders")
          (List.count outs ~f:ground = 24);
        claim (name ^ " settles to its exact witness in one batch") (ground (Lazy.force batched));
        claim
          (name ^ " accepts its stated witness in all 24 orders")
          (List.count (orders items) ~f:(fun order -> ground (solve ~pins items order)) = 24)
      in
      check_shared_bounds ~k_size:5 ~k_basis:"a" ~u_bound:(3, Row.default_basis) ~u_size:3
        ~u_basis:Row.default_basis;
      List.iter tags ~f:(fun tag ->
          check_shared_bounds ~k_size:3 ~k_basis:Row.default_basis ~u_bound:(2, tag) ~u_size:1
            ~u_basis:Row.bcast_if_1);
      p_none ~min:1700 "bounded stores whose verdict or solution depends on the order" bounded
        ~f:order_dependent;
      p_none ~min:1000 "bounded accepted runs that size a component to 0" bounded_runs
        ~f:zero_component;
      (* gh-ocannl-2368, gh-ocannl-2418: a 0 stated outright binds only an emptiable component
         (whose spec lets it be empty), and none of these is marked emptiable, so stating [u = 0]
         beside a concatenation is refused in every order and batched. On the base, [[v; u] = 4_t]
         took it, giving [v = 4]. *)
      let zero_stated_runs =
        List.concat_map tags ~f:(fun t ->
            List.concat_map
              [ "[u; 2v]=[k; 2 " ^ t ^ "]"; "[v; u]=4 " ^ t ]
              ~f:(fun concat ->
                let items =
                  [
                    item concat;
                    {
                      name = Printf.sprintf "u=0 %s" t;
                      mk = (fun _ u _ -> eq (Var u) (tagged 0 t));
                    };
                  ]
                in
                List.map (batch items :: outcomes items) ~f:(fun out -> (items, out))))
      in
      p_all ~min:24
        "runs with a 0 stated for a non-discardable component, refused in every order and batched"
        zero_stated_runs ~f:(fun (items, out) ->
          match out with
          | Refused -> true
          | Accepted sol ->
              Stdio.eprintf "stated 0 accepted: %s => %s (not part of the golden)\n"
                (store_name items) (solution_to_string sol);
              false);
      p_none ~min:1000 "bounded accepted answers refused when stated up front" bounded_runs
        ~f:refuses_own_answer;
      (* What the rule newly solves, derived from its reach: a bound on k at d > 3, tagged default
         or with the shared claim, and no bound on u or one u = d - 2 meets with the shared
         claim. *)
      let newly_solved =
        List.concat_map [ "a"; "h"; Row.bcast_if_1 ] ~f:(fun t ->
            List.concat_map [ 4; 5; 6 ] ~f:(fun d ->
                List.concat_map [ Row.default_basis; t ] ~f:(fun kt ->
                    List.map
                      [ []; [ Printf.sprintf "u >= %d %s" (d - 2) t ] ]
                      ~f:(fun ub ->
                        ( t,
                          d,
                          kt,
                          [
                            "w(s2,k3 default)(v)=5 " ^ t;
                            "[u; 2v]=[k; 2 " ^ t ^ "]";
                            Printf.sprintf "k >= %d %s" d kt;
                          ]
                          @ ub )))))
      in
      p_all ~min:36
        "a bounded waiting side above the sum's minimum settles to its bound in every order"
        newly_solved ~f:(fun (t, d, kt, names) ->
          match
            List.find bounded ~f:(fun { items; _ } ->
                String.equal (store_name items) (String.concat ~sep:" ; " names))
          with
          | None -> false
          | Some { outs; _ } ->
              (not (List.is_empty outs))
              && List.for_all outs ~f:(function
                | Accepted sol -> has sol "u" (d - 2) t && has sol "k" d kt
                | Refused -> false));
      p_none ~min:1700 "bounded stores registered in one batch settling otherwise" bounded
        ~f:batch_differs;
      p "over 700 bounded stores are in the rule's reach, over 30 of them accepted"
        (List.count bounded_stores ~f:snd > 700 && reach_accepted > 30);
      (* Twenty stores yield 64 orderings: the floor guards the name-based selection. *)
      p_all ~min:64 "a stride of the broadcast top settles in every order"
        (List.concat_map stride_top_stores ~f:outcomes) ~f:(function
        | Accepted _ -> true
        | Refused -> false);
      p_all "a filler stride cannot also supply a size-2 broadcast-atom claim"
        (verdicts [ "[u; 2v]=[k; 2 default]"; "[u; 2v]=[k; 2 bcast_if_1]" ])
        ~f:(equal_outcome Refused);
      let kernel_controls =
        List.concat_map [ Row.default_basis; Row.bcast_if_1 ] ~f:(fun et ->
            List.concat_map tags ~f:(fun it ->
                let fixed_tags =
                  if String.equal it "a" || String.equal it "h" then [ Row.default_basis; it ]
                  else [ Row.default_basis ]
                in
                List.concat_map fixed_tags ~f:(fun xt ->
                    List.map
                      (verdicts
                         [
                           Printf.sprintf "w(k)(1 %s)=3 %s" et it;
                           "[u; 2v]=[k; 2 default]";
                           Printf.sprintf "u=3 %s" xt;
                         ])
                      ~f:(fun out -> (it, out)))))
      in
      (* gh-ocannl-2245: 2 * 1_(bcast_if_1) is a claim-free filler. With u = 3_default, a size-3
         broadcast-atom kernel would claim a basis only on the right of the concat equation. Those
         two formerly accepted stores now refuse; all twelve remain checked. *)
      p_all ~min:72 "all twelve composite-kernel stores obey the stride basis rule in every order"
        kernel_controls ~f:(fun (input_basis, out) ->
          match out with
          | Accepted _ -> not (String.equal input_basis Row.bcast_if_1)
          | Refused -> String.equal input_basis Row.bcast_if_1);
      p_all "the issue's example is refused in every order"
        (verdicts [ "w(s1,k3 default)(v)=3 default"; "[v; u]=4 default"; "[v; u]=4 bcast_if_1" ])
        ~f:(equal_outcome Refused);
      p_all "and so is #1935's held-set vetting case, a named claim against a plain size"
        (verdicts [ "w(s1,k3 a)(v)=3 a"; "[v; u]=4 default"; "[v; u]=4 a" ])
        ~f:(equal_outcome Refused);
      p_all "control: [v; u] = 4 a with v = 1 a takes u = 3 a in every order"
        (verdicts [ "w(s1,k3 a)(v)=3 a"; "[v; u]=4 a" ])
        ~f:(function
          | Accepted sol ->
              Option.equal
                (fun (d1, b1) (d2, b2) -> d1 = d2 && String.equal b1 b2)
                (List.Assoc.find_exn sol ~equal:String.equal "u")
                (Some (3, "a"))
          | Refused -> false);
      p_all "control: [u; 2v] = [k; 2 a] with k = 3 default takes u = 3 a in every order"
        (verdicts [ "w(s1,k3 default)(v)=3 a"; "w(k)(1 default)=3 default"; "[u; 2v]=[k; 2 a]" ])
        ~f:(function
          | Accepted sol ->
              Option.equal
                (fun (d1, b1) (d2, b2) -> d1 = d2 && String.equal b1 b2)
                (List.Assoc.find_exn sol ~equal:String.equal "u")
                (Some (3, "a"))
          | Refused -> false))

(* Composite kernels meet the same arithmetic and closing rules as a bare variable. These probes
   also exercise a kernel equation that cannot solve eagerly, so recursing on the unchanged window
   would livelock. *)
let () =
  let dim d = tagged d Row.default_basis in
  let affine v = Row.Affine { stride = 2; over = Row.Var v; conv = None; stride_offset = 0 } in
  let settled batches =
    match run batches with Ok ([], env) -> Some env | Ok (_ :: _, _) | Error _ -> None
  in
  let sized env v d =
    match Row.get_dim_from_env env v with
    | Some (Dim { d = actual; basis; _ }) -> actual = d && String.equal basis Row.default_basis
    | _ -> false
  in
  Verdict.case "composite window kernel arithmetic and deferral" (fun () ->
      let v = Row.get_var () in
      p "an affine kernel is solved through its expression"
        (Option.value_map
           (settled [ (Row.Stage1, [ eq (window ~kernel:(affine v) (dim 1)) (dim 4) ]) ])
           ~default:false
           ~f:(fun env -> sized env v 2));
      let v = Row.get_var () and u = Row.get_var () in
      let kernel = Row.Concat [ Var v; Var u ] in
      let held = eq (window ~kernel (dim 1)) (dim 3) in
      p "a multi-variable kernel equation defers, then drains after a component is sized"
        (match run [ (Row.Stage1, [ held ]) ] with
        | Ok (_ :: _, _) ->
            Option.value_map
              (settled [ (Row.Stage1, [ held ]); (Row.Stage1, [ eq (Var u) (dim 1) ]) ])
              ~default:false
              ~f:(fun env -> sized env v 2 && sized env u 1)
        | _ -> false);
      let v = Row.get_var () and u = Row.get_var () in
      let kernel = Row.Concat [ affine v; dim 1 ] in
      Row.add_resolve_at_use_dim u;
      p "composite kernel variables wait for the iterator before guessing"
        (Option.value_map
           (settled
              ([ (Row.Stage1, [ eq (window ~kernel (Var u)) (dim 7); ineq (dim 3) (Var u) ]) ]
              @ List.map [ Row.Stage2; Stage3 ] ~f:(fun stage -> (stage, []))
              @ [ (Row.Stage4, [ close [ v; u ] ]) ]
              @ List.map closing ~f:(fun stage -> (stage, []))))
           ~default:false
           ~f:(fun env -> sized env v 2 && sized env u 3));
      let v = Row.get_var () and u = Row.get_var () in
      let kernel = Row.Concat [ affine v; dim 1 ] in
      p "an unbounded iterator closes before the composite kernel variables"
        (Option.value_map
           (settled
              ([ (Row.Stage1, [ eq (window ~kernel (Var u)) (dim 7) ]) ]
              @ List.map [ Row.Stage2; Stage3 ] ~f:(fun stage -> (stage, []))
              @ [ (Row.Stage4, [ close [ v; u ] ]) ]
              @ List.map closing ~f:(fun stage -> (stage, []))))
           ~default:false
           ~f:(fun env ->
             sized env v 3
             &&
             match Row.get_dim_from_env env u with
             | Some (Dim { d = 1; basis; _ }) -> String.equal basis Row.bcast_if_1
             | _ -> false));
      let v = Row.get_var () and u = Row.get_var () in
      let kernel = Row.Concat [ affine v; dim 1 ] in
      let minimum v d_min : Row.constraint_ =
        Row.Dim_constr { d = Var v; constr = At_least_dim { d_min; sites = [] }; origin }
      in
      p "a fixed-index kernel component waits for the iterator minimum before closing"
        (Option.value_map
           (settled
              ([ (Row.Stage1, [ eq (window ~kernel (Var u)) (dim 9); minimum v 2; minimum u 3 ]) ]
              @ List.map [ Row.Stage2; Stage3 ] ~f:(fun stage -> (stage, []))
              @ [ (Row.Stage4, [ close [ v; u ] ]) ]
              @ List.map closing ~f:(fun stage -> (stage, []))))
           ~default:false
           ~f:(fun env -> sized env v 3 && sized env u 3));
      let sym, _ = Ir.Indexing.get_static_symbol ~static_range:3 Ir.Indexing.Empty in
      p "a rigid symbolic kernel cannot be equated with a concrete kernel size"
        (match
           run [ (Row.Stage1, [ eq (window ~kernel:(Row.get_sym_dim sym) (dim 1)) (dim 3) ]) ]
         with
        | Error _ -> true
        | Ok _ -> false))

(* gh-ocannl-2948: [s_dim_one] keeps an open [Concat] intact and folds concrete sums only through
   [sum_solved_components], matching unsubstituted [subst_dim], while [unify_dim] holds [v = [v; 0]]
   until [v] is solved. These probes cover the latent master counterexample, the four gh-ocannl-2916
   / gh-ocannl-2948 counterexamples under every arrival order + batched + answer-first replay
   (inspecting whole axes, intermediate representations, pending counts, and incompatible-basis
   controls), and the [marked] / [resolve_at_use_dim] readers of [c := Concat [a; 0]]. *)
let () =
  let dim0 = tagged 0 Row.default_basis in
  let bcast0 = tagged 0 Row.bcast_if_1 in
  let bcast1 = tagged 1 Row.bcast_if_1 in
  let rgb0 = tagged 0 "rgb" in
  let dim_is d expected_d expected_basis =
    match d with
    | Row.Dim { d; basis; _ } -> d = expected_d && String.equal basis expected_basis
    | _ -> false
  in
  let var_is env v expected_d expected_basis =
    match Row.get_dim_from_env env v with
    | Some d -> dim_is d expected_d expected_basis
    | None -> false
  in
  let subst_axis env d =
    let r : Row.t =
      {
        beg_dims = [];
        dims = [ d ];
        bcast = Broadcastable;
        prov = Row.provenance ~sh_id:2948 ~kind:`Output;
      }
    in
    match (Row.subst_row env r).dims with [ d' ] -> d' | _ -> assert false
  in
  let is_two_part_concat = function Row.Concat [ _; _ ] -> true | _ -> false in
  let env_with ?(discardable = []) ?(emptiable = []) ?(non_zero = []) () =
    let of_list vs = List.fold vs ~init:Row.dim_var_set_empty ~f:Set.add in
    Row.add_zero_permissions ~discardable_vars:(of_list discardable)
      ~emptiable_vars:(of_list emptiable) ~non_zero_vars:(of_list non_zero) Row.empty_env
  in
  let all_orders_and_batched ~mk =
    let sample_init, sample_cs, sample_check = mk () in
    let idx = List.init (List.length sample_cs) ~f:Fn.id in
    let tail = [ (Row.Stage2, []); (Row.Stage3, []); (Row.Stage4, []) ] in
    let batched = sample_check (run ~init:sample_init ((Row.Stage1, sample_cs) :: tail)) in
    let permuted =
      List.map (permutations idx) ~f:(fun ord ->
          let init, cs, check = mk () in
          check (run ~init (List.map ord ~f:(fun i -> (Row.Stage1, [ List.nth_exn cs i ])) @ tail)))
    in
    batched :: permuted
  in
  let through_closing ~init ~vars cs =
    run ~init
      ([ (Row.Stage4, cs); (Row.Stage4, [ close vars ]) ] @ List.map closing ~f:(fun s -> (s, [])))
  in
  Verdict.case "concat tag choices wait for registration (gh-ocannl-3000)" (fun () ->
      let pad v = Row.Concat [ Var v; dim0 ] and single v = Row.Concat [ Var v ] in
      let pair x y = eq (pad x) (pad y) in
      let plain n = tagged n Row.default_basis in
      let refused = function Error _ -> true | Ok _ -> false in
      let every ~min name mk = p_all ~min name (all_orders_and_batched ~mk) ~f:Fn.id in
      p_all ~min:112 "neutral pairs preserve mixed zero and unit tags in every order"
        (List.concat_map
           [ (single, single); (pad, pad); (single, pad); (pad, single) ]
           ~f:(fun (left, right) ->
             List.concat_map
               [ (0, bcast0); (1, bcast1) ]
               ~f:(fun (n, b) ->
                 List.concat_map [ true; false ] ~f:(fun flip ->
                     all_orders_and_batched ~mk:(fun () ->
                         let x = Row.get_var () and y = Row.get_var () in
                         let lhs = left x and rhs = right y in
                         let a, c = if flip then (x, y) else (y, x) in
                         ( env_with ~emptiable:(if n = 0 then [ x; y ] else []) (),
                           [ eq lhs rhs; eq (Var a) b; eq (Var c) (plain n) ],
                           function
                           | Ok ([], env) ->
                               var_is env a n Row.bcast_if_1 && var_is env c n Row.default_basis
                               && dim_is (subst_axis env lhs) n Row.default_basis
                               && dim_is (subst_axis env rhs) n Row.default_basis
                           | _ -> false ))))))
        ~f:Fn.id;
      p_all ~min:14 "neutral pairs still refuse distinct claims"
        (List.concat_map
           [ (1, "rgb"); (2, Row.bcast_if_1) ]
           ~f:(fun (n, basis) ->
             all_orders_and_batched ~mk:(fun () ->
                 let x = Row.get_var () and y = Row.get_var () in
                 let other = tagged n basis in
                 (Row.empty_env, [ pair x y; eq (Var x) other; eq (Var y) (plain n) ], refused))))
        ~f:Fn.id;
      p "a lone neutral pair waits at Stage 1 and links at Stage 2"
        (let x = Row.get_var () and y = Row.get_var () in
         match run [ (Row.Stage1, [ pair x y ]) ] with
         | Ok (([ _ ] as pending), env) -> (
             match run ~init:env [ (Row.Stage2, pending) ] with
             | Ok ([], env) -> Row.equal_dim (subst_axis env (Var x)) (subst_axis env (Var y))
             | _ -> false)
         | _ -> false);
      every ~min:3 "a unit sum accepts a later broadcast tag" (fun () ->
          let x = Row.get_var () in
          ( Row.empty_env,
            [ eq (pad x) (plain 1); eq (Var x) bcast1 ],
            function Ok ([], env) -> var_is env x 1 Row.bcast_if_1 | _ -> false ));
      every ~min:7 "a solved broadcast unit on either side preserves the other broadcast unit"
        (fun () ->
          let x = Row.get_var () and y = Row.get_var () in
          ( Row.empty_env,
            [ eq (Var x) bcast1; pair y x; eq (Var y) bcast1 ],
            function
            | Ok ([], env) -> var_is env x 1 Row.bcast_if_1 && var_is env y 1 Row.bcast_if_1
            | _ -> false ));
      every ~min:7
        "unit tags settle before pairing, with broadcast fallback only on the bounded side"
        (fun () ->
          let x = Row.get_var () and y = Row.get_var () in
          ( Row.empty_env,
            [ pair x y; eq (pad y) (plain 1); ineq (plain 4) (Var x) ],
            function
            | Ok ([], env) -> var_is env x 1 Row.bcast_if_1 && var_is env y 1 Row.default_basis
            | _ -> false ));
      every ~min:7 "empty permission crosses a chain before a stated zero consumes its middle"
        (fun () ->
          let x = Row.get_var () and y = Row.get_var () and z = Row.get_var () in
          ( env_with ~emptiable:[ x ] (),
            [ eq (Var y) dim0; pair y z; pair x y ],
            function
            | Ok ([], env) ->
                var_is env x 0 Row.default_basis && var_is env y 0 Row.default_basis
                && var_is env z 0 Row.default_basis
            | _ -> false ));
      every ~min:7 "a required middle component blocks empty permission through closing" (fun () ->
          let x = Row.get_var () and y = Row.get_var () and z = Row.get_var () in
          ( env_with ~emptiable:[ x ] ~non_zero:[ y ] (),
            [ eq (Var y) dim0; pair y z; pair x y ],
            function
            | Error _ -> true
            | Ok (pending, env) ->
                (not (Set.mem (Row.emptiable_vars env) y))
                && refused (through_closing ~init:env ~vars:[ x; y; z ] pending) ));
      every ~min:3 "a named zero sum forces its sole empty component's tag" (fun () ->
          let x = Row.get_var () and y = Row.get_var () in
          ( env_with ~emptiable:[ x ] (),
            [ pair x y; eq (Var x) rgb0 ],
            function Ok ([], env) -> var_is env x 0 "rgb" && var_is env y 0 "rgb" | _ -> false ));
      let named k = Row.Concat [ Var k; rgb0 ] in
      every ~min:3 "a forced named zero precedes an optional zero default" (fun () ->
          let x = Row.get_var () in
          ( env_with ~emptiable:[ x ] (),
            [ eq (named x) rgb0; eq (pad x) rgb0 ],
            function Ok ([], env) -> var_is env x 0 "rgb" | _ -> false ));
      p_all ~min:6 "a rigid symbolic component links across neutral padding in either order"
        (List.concat_map [ true; false ] ~f:(fun flip ->
             all_orders_and_batched ~mk:(fun () ->
                 let x = Row.get_var () and y = Row.get_var () in
                 let sym, _ = Ir.Indexing.get_static_symbol ~static_range:3 Ir.Indexing.Empty in
                 let rigid = Row.get_sym_dim sym in
                 let c = if flip then eq (pad y) (single x) else eq (single x) (pad y) in
                 ( Row.empty_env,
                   [ c; eq (Var x) rigid ],
                   function
                   | Ok ([], env) -> Row.equal_dim (subst_axis env (Var y)) rigid
                   | _ -> false ))))
        ~f:Fn.id;
      every ~min:3 "a cancelled component supplies the missing named claim" (fun () ->
          let k = Row.get_var () in
          ( Row.empty_env,
            [ eq (named k) (pad k); eq (Var k) (tagged 4 "rgb") ],
            function Ok ([], env) -> var_is env k 4 "rgb" | _ -> false ));
      every ~min:7 "zero residual keeps the cancelled component's claim" (fun () ->
          let k = Row.get_var () and u = Row.get_var () in
          ( env_with ~emptiable:[ u ] (),
            [
              eq (Row.Concat [ Var k; Var u; plain 2 ]) (Row.Concat [ Var k; plain 2 ]);
              eq (Var k) (tagged 4 "rgb");
              eq (Var u) rgb0;
            ],
            function Ok ([], env) -> var_is env k 4 "rgb" && var_is env u 0 "rgb" | _ -> false ));
      let extra k u zero = Row.Concat [ Var k; Var u; zero ] in
      p_all ~min:4 "one-sided zero residual waits through settlement for the cancelled basis"
        (List.cartesian_product [ true; false ] [ true; false ])
        ~f:(fun (claim_left, compatible) ->
          let k = Row.get_var () and u = Row.get_var () in
          let c =
            if claim_left then eq (extra k u rgb0) (pad k) else eq (named k) (extra k u dim0)
          in
          let init = env_with ~emptiable:[ u ] () in
          match run ~init [ (Row.Stage1, [ c ]); (Row.Stage2, []) ] with
          | Ok (([ _ ] as pending), env) ->
              let size = if compatible then tagged 4 "rgb" else plain 4 in
              let result =
                run ~init:env [ (Row.Stage3, pending @ [ eq (Var k) size; eq (Var u) dim0 ]) ]
              in
              if compatible then match result with Ok ([], _) -> true | _ -> false
              else refused result
          | _ -> false);
      p "distinct named claims refuse immediately and demote a speculative bound"
        (let k = Row.get_var () and u = Row.get_var () and v = Row.get_var () in
         let a = extra k u rgb0 and b = Row.Concat [ Var k; tagged 0 "hsv" ] in
         let init = env_with ~emptiable:[ u ] () in
         refused (run ~init [ (Row.Stage1, [ eq a b ]) ])
         &&
         match run ~init [ (Row.Stage1, [ ineq a (Var v); ineq b (Var v) ]) ] with
         | Ok ([], env) -> var_is env v 1 Row.bcast_if_1
         | _ -> false);
      every ~min:3
        "a cancelled named component rejects a conflicting basis in either order and batched"
        (fun () ->
          let k = Row.get_var () and u = Row.get_var () in
          ( env_with ~emptiable:[ u ] (),
            [ eq (extra k u rgb0) (named k); eq (Var k) (tagged 4 "hsv") ],
            refused ));
      p_all ~min:2 "a Stage 4 batch checks the cancelled named component in either order"
        [ true; false ] ~f:(fun first ->
          let k = Row.get_var () and u = Row.get_var () in
          let init = env_with ~emptiable:[ u ] () in
          let c = eq (extra k u rgb0) (named k) and size = eq (Var k) (tagged 4 "hsv") in
          refused (run ~init [ (Row.Stage4, if first then [ size; c ] else [ c; size ]) ]));
      p "zero settlement retains the named equation for a late conflict"
        (let k = Row.get_var () and u = Row.get_var () in
         let init = env_with ~emptiable:[ u ] () in
         match run ~init [ (Row.Stage1, [ eq (extra k u rgb0) (named k) ]); (Row.Stage2, []) ] with
         | Ok (([ _ ] as pending), env) ->
             var_is env u 0 Row.default_basis
             && refused (run ~init:env [ (Row.Stage3, pending @ [ eq (Var k) (tagged 4 "hsv") ]) ])
         | _ -> false);
      (* The shared k must stay open during the trial. The cancelled remainder alone shows that the
         longer bound cannot equal the shorter one, even though both claim rgb. *)
      let impossible_zero make_component () =
        let k = Row.get_var () and v = Row.get_var () in
        let component, outputs = make_component () in
        let rgb3 = tagged 3 "rgb" in
        let bound parts = ineq (Row.Concat (Var k :: parts)) (Var v) in
        ( Row.empty_env,
          [ bound [ component; rgb3 ]; bound [ rgb3 ] ],
          function
          | Ok ([], env) when Option.is_none (Row.get_dim_from_env env k) -> (
              match through_closing ~init:env ~vars:(k :: v :: outputs) [] with
              | Ok ([], env) -> var_is env v 1 Row.bcast_if_1
              | _ -> false)
          | _ -> false )
      in
      every ~min:3 "a rigid zero residual demotes matching named bounds through closing"
        (impossible_zero (fun () ->
             let sym, _ = Ir.Indexing.get_static_symbol ~static_range:3 Ir.Indexing.Empty in
             (Row.get_sym_dim sym, [])));
      every ~min:3 "an impossible window residual demotes matching named bounds through closing"
        (impossible_zero (fun () ->
             let o = Row.get_var () in
             (window ~kernel:(plain 3) (Var o), [ o ])));
      (* gh-ocannl-3052: cancelling a claim-free size preserves equality of sums, which is weaker
         than equality of the components' unit tags. *)
      let equation c x y = eq (Row.Concat [ Var x; c ]) (Row.Concat [ Var y; c ]) in
      let positive = equation (plain 2) in
      let stated a b check () =
        let x = Row.get_var () and y = Row.get_var () in
        (Row.empty_env, [ positive x y; eq (Var x) a; eq (Var y) b ], check x y)
      in
      every ~min:7 "mixed unit tags survive after cancelling 2"
        (stated (plain 1) bcast1 (fun x y -> function
          | Ok ([], env) -> var_is env x 1 Row.default_basis && var_is env y 1 Row.bcast_if_1
          | _ -> false));
      every ~min:7 "different sizes conflict after cancelling 2"
        (stated (plain 1) (plain 2) (fun _ _ -> refused));
      every ~min:7 "different names conflict after cancelling 2"
        (stated (tagged 3 "a") (tagged 3 "h") (fun _ _ -> refused));
      p "unsized pair links at settlement after cancelling 2"
        (let x = Row.get_var () and y = Row.get_var () in
         match run [ (Row.Stage1, [ positive x y ]); (Row.Stage2, []) ] with
         | Ok ([], env) -> Row.equal_dim (subst_axis env (Var x)) (subst_axis env (Var y))
         | _ -> false);
      let zero_orders = List.cartesian_product [ Row.default_basis; "rgb" ] [ false; true ] in
      let prov = Row.provenance ~sh_id:3101 ~kind:`Output in
      let row d : Row.t = { beg_dims = []; dims = [ d ]; bcast = Broadcastable; prov } in
      let row_eq r1 r2 = Row.Row_eq { r1; r2; origin } in
      let axes lhs rhs = row_eq (row lhs) (row rhs) in
      let zero_case ?(tie = false) ?(padding = 2) ?(non_zero = false) route ~size_first
          (basis, batched) =
        let x = Row.get_var () and y = Row.get_var () in
        let init = env_with ~emptiable:[ x ] ~non_zero:(if non_zero then [ y ] else []) () in
        let sum v = Row.Concat [ Var v; plain padding ] in
        let lhs = sum x and rhs = sum y in
        let size = eq (Var x) (tagged 0 basis) in
        let initial, meeting =
          match route with
          | `Direct -> ([], eq lhs rhs)
          | `Row -> ([], axes lhs rhs)
          | `Literal -> ([], axes dim0 rhs)
          | `Leading ->
              let leading = { (row rhs) with beg_dims = [ rhs ]; dims = [] } in
              ([], row_eq leading (row lhs))
          | `Stored_row ->
              let rv = Row.get_row_for_var prov (Row.get_row_var ()) in
              ([ row_eq rv (row lhs) ], row_eq rv (row rhs))
          | `Stored_dim ->
              let v = Row.Var (Row.get_var ()) in
              ([ eq v lhs ], eq v rhs)
        in
        let cs =
          initial
          @ (if size_first then [ size; meeting ] else [ meeting; size ])
          @ if tie then [ eq (Var x) (Var y) ] else []
        in
        let batches =
          if batched then [ (Row.Stage1, cs) ] else List.map cs ~f:(fun c -> (Row.Stage1, [ c ]))
        in
        let result =
          match run ~init batches with
          | Error msg -> Error (`Registration msg)
          | Ok (pending, env) ->
              Result.map_error
                (run ~init:env [ (Row.Stage2, pending) ])
                ~f:(fun msg -> `Settlement msg)
        in
        (x, y, lhs, rhs, result)
      in
      let zero_case_ok ?(padding = 2) basis (x, y, lhs, rhs, res) =
        match res with
        | Ok ([], env) ->
            var_is env x 0 basis && var_is env y 0 basis
            && Set.mem (Row.emptiable_vars env) y
            && dim_is (subst_axis env lhs) padding basis
            && dim_is (subst_axis env rhs) padding basis
        | _ -> false
      in
      p_all ~min:4
        "cancelling 2 shares empty permission and preserves a forced zero claim given the equation \
         first"
        zero_orders ~f:(fun ((basis, _) as case) ->
          zero_case_ok basis (zero_case `Direct ~size_first:false case));
      p_all ~min:4
        "cancelling 2 shares empty permission and preserves a forced zero claim given zero first"
        zero_orders ~f:(fun ((basis, _) as case) ->
          zero_case_ok basis (zero_case `Direct ~size_first:true case));
      (* gh-ocannl-3101: a raw row still has both sums. A stored binding has already become a plain
         size when the zero arrives before the second binding. *)
      p_all ~min:16 "closed row axes share zero permission in both orders"
        (List.cartesian_product [ `Row; `Leading ]
           (List.cartesian_product [ false; true ] zero_orders))
        ~f:(fun (route, (size_first, ((basis, _) as case))) ->
          zero_case_ok basis (zero_case route ~size_first case));
      (* gh-ocannl-3134: a literal zero is neutral padding. Only two sums connect the parts. *)
      let orders = List.cartesian_product [ false; true ] zero_orders in
      let neutral route (size_first, ((basis, _) as case)) =
        zero_case_ok ~padding:0 basis (zero_case ~padding:0 route ~size_first case)
      in
      p_all ~min:8 "neutral dimension pairs share zero permission in both orders" orders
        ~f:(neutral `Direct);
      let neutral_rows = List.cartesian_product [ `Row; `Leading ] zero_orders in
      p_all ~min:8 "neutral closed row axes share permission given the equation first" neutral_rows
        ~f:(fun (route, case) -> neutral route (false, case));
      p_all ~min:8 "neutral closed row axes share permission given zero first" neutral_rows
        ~f:(fun (route, case) -> neutral route (true, case));
      let blocked = function
        | _, _, _, _, Error (`Settlement msg) ->
            String.is_substring msg ~substring:"conflicting dimension bases"
        | x, y, _, _, Ok (pending, env) ->
            (not (Set.mem (Row.emptiable_vars env) y))
            && refused (through_closing ~init:env ~vars:[ x; y ] pending)
        | _ -> false
      in
      p_all ~min:8 "a required nonzero part blocks neutral row propagation in both orders" orders
        ~f:(fun (size_first, case) ->
          blocked (zero_case ~padding:0 ~non_zero:true `Row ~size_first case));
      p_all ~min:8 "a literal zero opposite a padded row axis grants no permission" orders
        ~f:(fun (size_first, case) -> blocked (zero_case ~padding:0 `Literal ~size_first case));
      let stored route label =
        p_all ~min:4 (label ^ " shares permission given the equation first") zero_orders
          ~f:(fun ((basis, _) as case) ->
            zero_case_ok basis (zero_case route ~size_first:false case));
        p_all ~min:4 (label ^ " limit: zero first loses permission and refuses") zero_orders
          ~f:(fun ((basis, _) as case) ->
            match zero_case route ~size_first:true case with
            | x, y, _, _, Ok (([ Row.Dim_eq _ ] as pending), env) -> (
                String.equal basis Row.default_basis
                && var_is env x 0 basis
                && Option.is_none (Row.get_dim_from_env env y)
                && (not (Set.mem (Row.emptiable_vars env) y))
                &&
                match through_closing ~init:env ~vars:[ x; y ] pending with
                | Error msg ->
                    String.is_substring msg ~substring:"solved dimensions for axis: mismatch"
                | Ok _ -> false)
            | _, _, _, _, Error (`Settlement msg) ->
                String.equal basis "rgb"
                && String.is_substring msg ~substring:"conflicting dimension bases"
            | _ -> false);
        p_all ~min:4 (label ^ " accepts zero first with the parts equated") zero_orders
          ~f:(fun ((basis, _) as case) ->
            zero_case_ok basis (zero_case ~tie:true route ~size_first:true case))
      in
      stored `Stored_row "stored row";
      stored `Stored_dim "stored dimension";
      let positive_shapes =
        [
          (2, fun x y -> (Row.Concat [ Var x; plain 2 ], Row.Concat [ Var y; plain 2 ]));
          (2, fun x y -> (Row.Concat [ plain 2; Var x ], Row.Concat [ plain 2; Var y ]));
          (2, fun x y -> (Row.Concat [ Var x; plain 2 ], Row.Concat [ plain 2; Var y ]));
          (2, fun x y -> (Row.Concat [ plain 2; Var x ], Row.Concat [ Var y; plain 2 ]));
          (3, fun x y -> (Row.Concat [ Var x; plain 3 ], Row.Concat [ Var y; plain 3 ]));
          ( 5,
            fun x y ->
              (Row.Concat [ Var x; plain 2; plain 3 ], Row.Concat [ Var y; plain 2; plain 3 ]) );
          ( 5,
            fun x y ->
              (Row.Concat [ plain 2; Var x; plain 3 ], Row.Concat [ plain 3; Var y; plain 2 ]) );
          (5, fun x y -> (Row.Concat [ Var x; plain 2; plain 3 ], Row.Concat [ Var y; plain 5 ]));
        ]
      in
      let positive_matrix =
        List.concat_map positive_shapes ~f:(fun shape ->
            List.concat_map [ Row.default_basis; "rgb"; Row.bcast_if_1 ] ~f:(fun basis ->
                List.concat_map [ false; true ] ~f:(fun swap_roles ->
                    List.concat_map [ false; true ] ~f:(fun size_first ->
                        List.map [ false; true ] ~f:(fun batched ->
                            (shape, basis, swap_roles, size_first, batched))))))
      in
      p_all ~min:192
        "positive-padded zero propagation agrees across swapped roles, side positions, extra \
         sizes, and broadcast zero"
        positive_matrix ~f:(fun ((total, mk_pair), basis, swap_roles, size_first, batched) ->
          let x = Row.get_var () and y = Row.get_var () in
          let src, dst = if swap_roles then (y, x) else (x, y) in
          let lhs, rhs = mk_pair x y in
          let init = env_with ~emptiable:[ src ] () in
          let size = eq (Var src) (tagged 0 basis) in
          let cs = if size_first then [ size; eq lhs rhs ] else [ eq lhs rhs; size ] in
          let batches =
            if batched then [ (Row.Stage1, cs) ] else List.map cs ~f:(fun c -> (Row.Stage1, [ c ]))
          in
          let folded_basis =
            if String.equal basis Row.bcast_if_1 then Row.default_basis else basis
          in
          match run ~init (batches @ [ (Row.Stage2, []) ]) with
          | Ok ([], env) ->
              var_is env src 0 basis && var_is env dst 0 folded_basis
              && Set.mem (Row.emptiable_vars env) dst
              && dim_is (subst_axis env lhs) total folded_basis
              && dim_is (subst_axis env rhs) total folded_basis
          | _ -> false);
      p_all ~min:48
        "alias-inherited zero propagates across positive and neutral padding in all orders"
        (List.concat_map [ `Positive; `Neutral ] ~f:(fun padding ->
             List.concat_map [ Row.default_basis; "rgb" ] ~f:(fun basis ->
                 List.concat_map [ false; true ] ~f:(fun batched ->
                     List.map
                       (permutations [ 0; 1; 2 ])
                       ~f:(fun perm -> (padding, basis, batched, perm))))))
        ~f:(fun (padding, basis, batched, perm) ->
          let w = Row.get_var () and x = Row.get_var () and y = Row.get_var () in
          let init = env_with ~emptiable:[ w ] () in
          let concat_eq = match padding with `Positive -> positive x y | `Neutral -> pair x y in
          let items = [ eq (Var x) (Var w); eq (Var w) (tagged 0 basis); concat_eq ] in
          let cs = List.map perm ~f:(List.nth_exn items) in
          let batches =
            if batched then [ (Row.Stage1, cs) ] else List.map cs ~f:(fun c -> (Row.Stage1, [ c ]))
          in
          match run ~init (batches @ [ (Row.Stage2, []) ]) with
          | Ok ([], env) ->
              var_is env w 0 basis && var_is env x 0 basis && var_is env y 0 basis
              && Set.mem (Row.emptiable_vars env) y
          | _ -> false);
      p_all ~min:16
        "a non-zero target blocks positive-padded zero permission at Stage 1 and refuses"
        (List.cartesian_product [ eq; axes ] (List.cartesian_product [ false; true ] zero_orders))
        ~f:(fun (meet, (size_first, (basis, batched))) ->
          let x = Row.get_var () and y = Row.get_var () in
          let init = env_with ~emptiable:[ x ] ~non_zero:[ y ] () in
          let size = eq (Var x) (tagged 0 basis) in
          let pair = meet (Row.Concat [ Var x; plain 2 ]) (Row.Concat [ Var y; plain 2 ]) in
          let cs = if size_first then [ size; pair ] else [ pair; size ] in
          let batches =
            if batched then [ (Row.Stage1, cs) ] else List.map cs ~f:(fun c -> (Row.Stage1, [ c ]))
          in
          match run ~init batches with
          | Ok (pending1, env1) when not (Set.mem (Row.emptiable_vars env1) y) -> (
              match run ~init:env1 [ (Row.Stage2, pending1) ] with
              | Ok (pending2, env2) ->
                  String.equal basis Row.default_basis
                  && (not (Set.mem (Row.emptiable_vars env2) y))
                  && refused (through_closing ~init:env2 ~vars:[ x; y ] pending2)
              | Error msg ->
                  String.equal basis "rgb"
                  && String.is_substring msg ~substring:"conflicting dimension bases")
          | _ -> false);
      p_all ~min:8
        "a required middle component blocks positive-padded zero permission across a chain"
        (List.cartesian_product [ Row.default_basis; "rgb" ]
           (List.cartesian_product [ false; true ] [ false; true ]))
        ~f:(fun (basis, (size_first, batched)) ->
          let x = Row.get_var () and y = Row.get_var () and z = Row.get_var () in
          let init = env_with ~emptiable:[ x ] ~non_zero:[ y ] () in
          let size = eq (Var x) (tagged 0 basis) in
          let p1 = positive x y in
          let p2 = equation (plain 3) y z in
          let cs = if size_first then [ size; p1; p2 ] else [ p1; p2; size ] in
          let batches =
            if batched then [ (Row.Stage1, cs) ] else List.map cs ~f:(fun c -> (Row.Stage1, [ c ]))
          in
          match run ~init batches with
          | Ok (pending1, env1)
            when (not (Set.mem (Row.emptiable_vars env1) y))
                 && not (Set.mem (Row.emptiable_vars env1) z) ->
              refused (through_closing ~init:env1 ~vars:[ x; y; z ] pending1)
          | _ -> false);
      p_all ~min:24 "impossible zero beside positive padding is refused in both orders"
        (List.concat_map [ `Rigid; `Window; `At_least ] ~f:(fun kind ->
             List.concat_map [ Row.default_basis; "rgb" ] ~f:(fun basis ->
                 List.concat_map [ false; true ] ~f:(fun size_first ->
                     List.map [ false; true ] ~f:(fun batched -> (kind, basis, size_first, batched))))))
        ~f:(fun (kind, basis, size_first, batched) ->
          let x = Row.get_var () in
          let init = env_with ~emptiable:[ x ] () in
          let size = eq (Var x) (tagged 0 basis) in
          let pair_and_extra =
            match kind with
            | `Rigid ->
                let sym, _ = Ir.Indexing.get_static_symbol ~static_range:3 Ir.Indexing.Empty in
                [ eq (Row.Concat [ Var x; plain 2 ]) (Row.Concat [ Row.get_sym_dim sym; plain 2 ]) ]
            | `Window ->
                let o = Row.get_var () in
                [
                  eq
                    (Row.Concat [ Var x; plain 2 ])
                    (Row.Concat [ window ~kernel:(plain 3) (Var o); plain 2 ]);
                ]
            | `At_least ->
                let y = Row.get_var () in
                [
                  positive x y;
                  Row.Dim_constr
                    { d = Var y; constr = At_least_dim { d_min = 1; sites = [] }; origin };
                ]
          in
          let cs = if size_first then size :: pair_and_extra else pair_and_extra @ [ size ] in
          let batches =
            if batched then [ (Row.Stage1, cs) ] else List.map cs ~f:(fun c -> (Row.Stage1, [ c ]))
          in
          refused (run ~init (batches @ [ (Row.Stage2, []) ])));
      p_all ~min:20 "distinct claims conflict beside positive padding in every order"
        (List.concat_map
           [
             (fun () ->
               let x = Row.get_var () and y = Row.get_var () in
               ( env_with ~emptiable:[ x; y ] (),
                 [ positive x y; eq (Var x) rgb0; eq (Var y) (tagged 0 "hsv") ],
                 refused ));
             (fun () ->
               let x = Row.get_var () and y = Row.get_var () in
               ( env_with ~emptiable:[ x; y ] (),
                 [ positive x y; eq (Var x) rgb0; eq (Var y) dim0 ],
                 refused ));
             (fun () ->
               let x = Row.get_var () and y = Row.get_var () in
               ( env_with ~emptiable:[ x ] (),
                 [
                   eq (Row.Concat [ Var x; tagged 2 "rgb" ]) (Row.Concat [ Var y; plain 2 ]);
                   eq (Var x) dim0;
                 ],
                 refused ));
             (fun () ->
               let x = Row.get_var () and y = Row.get_var () in
               ( env_with ~emptiable:[ x ] (),
                 [
                   eq (Row.Concat [ Var x; tagged 2 "rgb" ]) (Row.Concat [ Var y; tagged 2 "hsv" ]);
                   eq (Var x) dim0;
                 ],
                 refused ));
           ]
           ~f:(fun mk -> all_orders_and_batched ~mk))
        ~f:Fn.id;
      every ~min:3 "a claimed row padding cannot supply empty permission" (fun () ->
          let x = Row.get_var () and y = Row.get_var () in
          ( env_with ~emptiable:[ x ] (),
            [
              axes (Row.Concat [ Var x; tagged 2 "rgb" ]) (Row.Concat [ Var y; plain 2 ]);
              eq (Var x) dim0;
            ],
            refused ));
      p_all ~min:8
        "standalone positive-total or literal-zero equations do not grant empty permission"
        (List.cartesian_product [ eq; axes ]
           (List.cartesian_product [ Row.default_basis; "rgb" ] [ `Standalone; `Literal_zero ]))
        ~f:(fun (meet, (basis, kind)) ->
          let y = Row.get_var () in
          let c =
            match kind with
            | `Standalone -> meet (Row.Concat [ Var y; plain 2 ]) (tagged 2 basis)
            | `Literal_zero ->
                meet (Row.Concat [ tagged 0 basis; plain 2 ]) (Row.Concat [ Var y; plain 2 ])
          in
          match run [ (Row.Stage1, [ c ]); (Row.Stage2, []) ] with
          | Ok ([ Row.Dim_eq _ ], env) ->
              String.equal basis Row.default_basis && not (Set.mem (Row.emptiable_vars env) y)
          | Error msg ->
              String.equal basis "rgb"
              && String.is_substring msg ~substring:"conflicting dimension bases"
          | _ -> false);
      p_all ~min:2 "an open common component still refuses mixed units only equation-first"
        [ eq; axes ] ~f:(fun meet ->
          let solve first =
            let x = Row.get_var () and y = Row.get_var () in
            let k = Row.Var (Row.get_var ()) in
            let pair = meet (Row.Concat [ k; Var x ]) (Row.Concat [ k; Var y ]) in
            let sizes = [ eq (Var x) (plain 1); eq (Var y) bcast1 ] in
            run
              (List.map
                 (if first then pair :: sizes else sizes @ [ pair ])
                 ~f:(fun c -> (Row.Stage1, [ c ])))
          in
          refused (solve true) && match solve false with Ok ([], _) -> true | _ -> false);
      p "cancelling open k links eagerly even when k later supplies a name"
        (let x = Row.get_var () and y = Row.get_var () and k = Row.get_var () in
         match run [ (Row.Stage1, [ equation (Var k) x y ]) ] with
         | Ok ([], env) -> (
             Row.equal_dim (subst_axis env (Var x)) (subst_axis env (Var y))
             &&
             match
               run ~init:env
                 [
                   (Row.Stage1, [ eq (Var k) (tagged 2 "rgb") ]);
                   (Row.Stage1, [ eq (Var x) (plain 1) ]);
                   (Row.Stage1, [ eq (Var y) (plain 1) ]);
                 ]
             with
             | Ok ([], _) -> true
             | _ -> false)
         | _ -> false);
      every ~min:7 "incompatible named and plain bounds demote in every order" (fun () ->
          let k = Row.get_var () and v = Row.get_var () in
          ( Row.empty_env,
            [ ineq (named k) (Var v); ineq (pad k) (Var v); eq (Var k) (plain 4) ],
            function Ok ([], env) -> var_is env v 1 Row.bcast_if_1 | _ -> false ));
      every ~min:7 "unit sum and size four bounds demote in every order" (fun () ->
          let x = Row.get_var () and v = Row.get_var () in
          ( Row.empty_env,
            [ eq (pad x) (plain 1); ineq (pad x) (Var v); ineq (plain 4) (Var v) ],
            function
            | Ok ([], env) -> var_is env x 1 Row.default_basis && var_is env v 1 Row.bcast_if_1
            | _ -> false ));
      p_all ~min:50 "zero-residual bounds keep a shared claim or demote conflicting sums"
        (List.concat_map [ true; false ] ~f:(fun compatible ->
             all_orders_and_batched ~mk:(fun () ->
                 let k = Row.get_var () and u = Row.get_var () and v = Row.get_var () in
                 Row.add_resolve_at_use_dim v;
                 let size = if compatible then tagged 4 "rgb" else plain 4 in
                 ( env_with ~emptiable:[ u ] (),
                   [
                     ineq (extra k u rgb0) (Var v);
                     ineq (pad k) (Var v);
                     eq (Var k) size;
                     eq (Var u) dim0;
                   ],
                   function
                   | Ok ([], env) -> (
                       match through_closing ~init:env ~vars:[ v ] [] with
                       | Ok ([], env) ->
                           if compatible then var_is env v 4 "rgb"
                           else var_is env v 1 Row.bcast_if_1
                       | _ -> false)
                   | _ -> false ))))
        ~f:Fn.id);
  Verdict.case "open Concat preserved across substitution (gh-ocannl-2948)" (fun () ->
      (* Latent master counterexample: [y; z] <= v with z = 0_default and y in {0_(bcast_if_1),
         1_(bcast_if_1), 0_rgb} in both sizing orders, batched, and answer-first replay. *)
      p_all ~min:9
        "latent [y; z] <= v with z = 0_default and y = 0_bcast / 1_bcast / 0_rgb agrees in both \
         orders and replay"
        (List.cartesian_product
           [
             (true, bcast0, 0, Row.default_basis);
             (false, bcast1, 1, Row.default_basis);
             (true, rgb0, 0, "rgb");
           ]
           [ `Z_first; `Y_first; `Replay ])
        ~f:(fun ((y_emp, y_val, exp_d, exp_basis), mode) ->
          let y = Row.get_var () and z = Row.get_var () and v = Row.get_var () in
          Row.add_resolve_at_use_dim v;
          let init = env_with ~emptiable:(if y_emp then [ y; z; v ] else [ z; v ]) () in
          let bound = ineq (Row.Concat [ Var y; Var z ]) (Var v) in
          let ez = eq (Var z) dim0 and ey = eq (Var y) y_val in
          let ev = eq (Var v) (tagged exp_d exp_basis) in
          let check_first_glb ~first ~second =
            match run ~init [ (Row.Stage1, [ bound ]); (Row.Stage1, [ first ]) ] with
            | Ok ([], env1) -> (
                let glb_kept_concat =
                  match Row.find_dim_entry env1 v with
                  | Some (Bounds_dim { glb = Some (Row.Concat [ _; _ ]); _ }) -> true
                  | _ -> false
                in
                match
                  run ~init:env1
                    ([ (Row.Stage1, [ second ]); (Row.Stage4, [ close [ v ] ]) ]
                    @ List.map closing ~f:(fun s -> (s, [])))
                with
                | Ok ([], env2) -> glb_kept_concat && var_is env2 v exp_d exp_basis
                | _ -> false)
            | _ -> false
          in
          match mode with
          | `Z_first -> check_first_glb ~first:ez ~second:ey
          | `Y_first -> check_first_glb ~first:ey ~second:ez
          | `Replay -> (
              match run ~init [ (Row.Stage4, [ ey; ez; ev; bound ]) ] with
              | Ok ([], env) -> var_is env v exp_d exp_basis
              | _ -> false));
      p_all ~min:2 "latent [y; z] <= v with z = 0_default refuses v = 0_bcast in both orders"
        [ false; true ] ~f:(fun z_first ->
          let y = Row.get_var () and z = Row.get_var () and v = Row.get_var () in
          let init = env_with ~emptiable:[ y; z; v ] () in
          let bound = ineq (Row.Concat [ Var y; Var z ]) (Var v) in
          let ez = eq (Var z) dim0 and ey = eq (Var y) bcast0 and ev = eq (Var v) bcast0 in
          let steps =
            if z_first then [ (Row.Stage4, [ bound; ez ]); (Row.Stage4, [ ey; ev ]) ]
            else [ (Row.Stage4, [ bound; ey ]); (Row.Stage4, [ ez; ev ]) ]
          in
          match run ~init steps with Error _ -> true | Ok _ -> false);

      (* Counterexample 1: emptiable x, y with [y; 0_default] = [x; 0_default]. *)
      p_all ~min:14
        "counterexample 1: [y; 0] = [x; 0] with x = y = 0_rgb or 0_bcast keeps bindings and whole \
         sum in all orders"
        (List.concat_map
           [ (rgb0, "rgb", "rgb"); (bcast0, Row.bcast_if_1, Row.default_basis) ]
           ~f:(fun (zval, var_basis, sum_basis) ->
             all_orders_and_batched ~mk:(fun () ->
                 let x = Row.get_var () and y = Row.get_var () in
                 let lhs = Row.Concat [ Var y; dim0 ] and rhs = Row.Concat [ Var x; dim0 ] in
                 ( env_with ~emptiable:[ x; y ] (),
                   [ eq lhs rhs; eq (Var x) zval; eq (Var y) zval ],
                   function
                   | Ok ([], env) ->
                       var_is env x 0 var_basis && var_is env y 0 var_basis
                       && dim_is (subst_axis env lhs) 0 sum_basis
                       && dim_is (subst_axis env rhs) 0 sum_basis
                   | _ -> false ))))
        ~f:Fn.id;
      p_all ~min:7
        "counterexample 1 incompatible control: [y; 0] = [x; 0] with x = 0_rgb, y = 0_default \
         refuses in all orders"
        (all_orders_and_batched ~mk:(fun () ->
             let x = Row.get_var () and y = Row.get_var () in
             ( env_with ~emptiable:[ x; y ] (),
               [
                 eq (Row.Concat [ Var y; dim0 ]) (Row.Concat [ Var x; dim0 ]);
                 eq (Var x) rgb0;
                 eq (Var y) dim0;
               ],
               function Error _ -> true | Ok _ -> false )))
        ~f:Fn.id;

      (* Counterexample 2: y = x before vs after [y; 0] = [x; 0] (and [y; 0_rgb] = [x; 0_rgb]). *)
      p_all ~min:2
        "counterexample 2: y = x keeps [y; 0] as a 2-part Concat and settles to 0_rgb in both \
         orders"
        [ true; false ] ~f:(fun alias_first ->
          let x = Row.get_var () and y = Row.get_var () in
          let init = env_with ~emptiable:[ x; y ] () in
          let lhs = Row.Concat [ Var y; dim0 ] and rhs = Row.Concat [ Var x; dim0 ] in
          let c_alias = eq (Var y) (Var x) and c_eq = eq lhs rhs and c_size = eq (Var x) rgb0 in
          let first, second = if alias_first then (c_alias, c_eq) else (c_eq, c_alias) in
          match run ~init [ (Row.Stage4, [ first ]) ] with
          | Ok ([], env1) -> (
              let still_concat = is_two_part_concat (subst_axis env1 lhs) in
              match run ~init:env1 [ (Row.Stage4, [ second ]); (Row.Stage4, [ c_size ]) ] with
              | Ok ([], env2) ->
                  still_concat && var_is env2 x 0 "rgb" && var_is env2 y 0 "rgb"
                  && dim_is (subst_axis env2 lhs) 0 "rgb"
                  && dim_is (subst_axis env2 rhs) 0 "rgb"
              | _ -> false)
          | _ -> false);
      p_all ~min:2
        "counterexample 2 tagged-zero control: y = x before vs after [y; 0_rgb] = [x; 0_rgb], x = \
         4_default accepts in both orders"
        [ true; false ] ~f:(fun alias_first ->
          let x = Row.get_var () and y = Row.get_var () in
          let lhs = Row.Concat [ Var y; rgb0 ] and rhs = Row.Concat [ Var x; rgb0 ] in
          let c_alias = eq (Var y) (Var x)
          and c_eq = eq lhs rhs
          and c_size = eq (Var x) (tagged 4 Row.default_basis) in
          let steps =
            if alias_first then
              [ (Row.Stage4, [ c_alias ]); (Row.Stage4, [ c_eq ]); (Row.Stage4, [ c_size ]) ]
            else [ (Row.Stage4, [ c_eq ]); (Row.Stage4, [ c_alias ]); (Row.Stage4, [ c_size ]) ]
          in
          match run steps with
          | Ok ([], env) ->
              var_is env x 4 Row.default_basis && var_is env y 4 Row.default_basis
              && dim_is (subst_axis env lhs) 4 "rgb"
              && dim_is (subst_axis env rhs) 4 "rgb"
          | _ -> false);
      p_all ~min:7
        "counterexample 2 tagged-zero all orders: y = x, [y; 0_rgb] = [x; 0_rgb], x = 4_rgb \
         accepts in all orders"
        (all_orders_and_batched ~mk:(fun () ->
             let x = Row.get_var () and y = Row.get_var () in
             let lhs = Row.Concat [ Var y; rgb0 ] and rhs = Row.Concat [ Var x; rgb0 ] in
             ( Row.empty_env,
               [ eq (Var y) (Var x); eq lhs rhs; eq (Var x) (tagged 4 "rgb") ],
               function
               | Ok ([], env) ->
                   var_is env x 4 "rgb" && var_is env y 4 "rgb"
                   && dim_is (subst_axis env lhs) 4 "rgb"
                   && dim_is (subst_axis env rhs) 4 "rgb"
               | _ -> false )))
        ~f:Fn.id;
      p_all ~min:7
        "counterexample 2 tagged-zero incompatible control: y = x, [y; 0_rgb] = [x; 0_rgb], x = \
         4_hsv refuses in all orders"
        (all_orders_and_batched ~mk:(fun () ->
             let x = Row.get_var () and y = Row.get_var () in
             ( Row.empty_env,
               [
                 eq (Var y) (Var x);
                 eq (Row.Concat [ Var y; rgb0 ]) (Row.Concat [ Var x; rgb0 ]);
                 eq (Var x) (tagged 4 "hsv");
               ],
               function Error _ -> true | Ok _ -> false )))
        ~f:Fn.id;

      (* Counterexample 3: only w emptiable; v = [v; 0], v = w, then w = 0_rgb (accepts) vs w =
         0_bcast / 1_bcast (refuses), checking held pending count before/after aliasing. *)
      p_all ~min:4
        "counterexample 3: v = [v; 0] stays pending before and after v = w, then accepts w = 0_rgb"
        (List.cartesian_product [ false; true ] [ false; true ])
        ~f:(fun (flip_eq, alias_first) ->
          let v = Row.get_var () and w = Row.get_var () in
          let init = env_with ~emptiable:[ w ] () in
          let self_eq =
            if flip_eq then eq (Row.Concat [ Var v; dim0 ]) (Var v)
            else eq (Var v) (Row.Concat [ Var v; dim0 ])
          in
          let alias = eq (Var v) (Var w) in
          let s1, s2 = if alias_first then (alias, self_eq) else (self_eq, alias) in
          match run ~init [ (Row.Stage4, [ s1 ]) ] with
          | Ok (p1, env1) -> (
              let p1_ok = if alias_first then List.is_empty p1 else List.length p1 = 1 in
              match run ~init:env1 [ (Row.Stage4, p1 @ [ s2 ]) ] with
              | Ok (p2, env2) when p1_ok && List.length p2 = 1 -> (
                  match run ~init:env2 [ (Row.Stage4, p2 @ [ eq (Var w) rgb0 ]) ] with
                  | Ok ([], env3) -> var_is env3 v 0 "rgb" && var_is env3 w 0 "rgb"
                  | _ -> false)
              | _ -> false)
          | _ -> false);
      p_all ~min:14
        "counterexample 3: v = [v; 0], v = w, w = 0_rgb accepts in all arrival orders and replay"
        (List.concat_map [ false; true ] ~f:(fun flip_eq ->
             all_orders_and_batched ~mk:(fun () ->
                 let v = Row.get_var () and w = Row.get_var () in
                 let self_eq =
                   if flip_eq then eq (Row.Concat [ Var v; dim0 ]) (Var v)
                   else eq (Var v) (Row.Concat [ Var v; dim0 ])
                 in
                 ( env_with ~emptiable:[ w ] (),
                   [ self_eq; eq (Var v) (Var w); eq (Var w) rgb0 ],
                   function
                   | Ok ([], env) -> var_is env v 0 "rgb" && var_is env w 0 "rgb"
                   | _ -> false ))))
        ~f:Fn.id;
      p_all ~min:14
        "counterexample 3 incompatible control: v = [v; 0], v = w refuses w = 0_bcast / 1_bcast in \
         all orders"
        (List.concat_map [ bcast0; bcast1 ] ~f:(fun bad_val ->
             all_orders_and_batched ~mk:(fun () ->
                 let v = Row.get_var () and w = Row.get_var () in
                 ( env_with ~emptiable:[ w ] (),
                   [
                     eq (Var v) (Row.Concat [ Var v; dim0 ]); eq (Var v) (Var w); eq (Var w) bad_val;
                   ],
                   function Error _ -> true | Ok _ -> false ))))
        ~f:Fn.id;

      (* Counterexample 4: [y; 0] <= v, [x; 0] <= v keeps composite solution on v and agrees with
         answer-first replay for 0_bcast, 1_bcast, and 0_rgb, including interleaved Stage 4
         orders. *)
      p_all ~min:6
        "counterexample 4: [y; 0] <= v, [x; 0] <= v keeps Concat on v and matches replay for \
         0_bcast / 1_bcast / 0_rgb"
        (List.cartesian_product
           [
             (true, bcast0, 0, Row.default_basis);
             (false, bcast1, 1, Row.default_basis);
             (true, rgb0, 0, "rgb");
           ]
           [ false; true ])
        ~f:(fun ((emp_xy, cval, exp_d, exp_basis), flip_bounds) ->
          let x = Row.get_var () and y = Row.get_var () and v = Row.get_var () in
          let init = env_with ~emptiable:(if emp_xy then [ x; y; v ] else [ v ]) () in
          let b1 = ineq (Row.Concat [ Var y; dim0 ]) (Var v)
          and b2 = ineq (Row.Concat [ Var x; dim0 ]) (Var v) in
          let bounds = if flip_bounds then [ b2; b1 ] else [ b1; b2 ] in
          let sizes = [ eq (Var x) cval; eq (Var y) cval ] in
          let bounds_first =
            match run ~init [ (Row.Stage4, bounds) ] with
            | Ok ([], env1) -> (
                let kept_concat =
                  match Row.get_dim_from_env env1 v with
                  | Some (Row.Concat [ _; _ ]) -> true
                  | _ -> false
                in
                match run ~init:env1 [ (Row.Stage4, sizes) ] with
                | Ok ([], env2) -> kept_concat && var_is env2 v exp_d exp_basis
                | _ -> false)
            | _ -> false
          in
          let x2 = Row.get_var () and y2 = Row.get_var () and v2 = Row.get_var () in
          let init2 = env_with ~emptiable:(if emp_xy then [ x2; y2; v2 ] else [ v2 ]) () in
          let replay =
            match
              run ~init:init2
                [
                  ( Row.Stage4,
                    [
                      eq (Var x2) cval;
                      eq (Var y2) cval;
                      eq (Var v2) (tagged exp_d exp_basis);
                      ineq (Row.Concat [ Var y2; dim0 ]) (Var v2);
                      ineq (Row.Concat [ Var x2; dim0 ]) (Var v2);
                    ] );
                ]
            with
            | Ok ([], env) -> var_is env v2 exp_d exp_basis
            | _ -> false
          in
          bounds_first && replay);
      p_all ~min:2
        "counterexample 4 incompatible control: [y; 0] <= v, [x; 0] <= v refuses v = 0_bcast in \
         both orders"
        [ false; true ] ~f:(fun sizes_first ->
          let x = Row.get_var () and y = Row.get_var () and v = Row.get_var () in
          let init = env_with ~emptiable:[ x; y; v ] () in
          let bounds =
            [ ineq (Row.Concat [ Var y; dim0 ]) (Var v); ineq (Row.Concat [ Var x; dim0 ]) (Var v) ]
          in
          let sizes = [ eq (Var x) bcast0; eq (Var y) bcast0; eq (Var v) bcast0 ] in
          let steps =
            if sizes_first then [ (Row.Stage4, sizes); (Row.Stage4, bounds) ]
            else [ (Row.Stage4, bounds); (Row.Stage4, sizes) ]
          in
          match run ~init steps with Error _ -> true | Ok _ -> false);

      (* Additional structural controls: open singleton preserved until concrete, distinct-var [x] =
         [y; 0] preserves sum semantics at 0_bcast and 1_bcast, conflicting named zero + positive
         component refused. *)
      p "open singleton Concat [a] stays Concat [b] under a = b and folds 1_bcast -> 1_default"
        (let a = Row.get_var () and b = Row.get_var () in
         let single = Row.Concat [ Var a ] in
         match run [ (Row.Stage4, [ eq (Var a) (Var b) ]) ] with
         | Ok ([], env1) -> (
             let kept_singleton =
               match subst_axis env1 single with
               | Row.Concat [ Row.Var b' ] -> Row.equal_dim_var b b'
               | _ -> false
             in
             match run ~init:env1 [ (Row.Stage4, [ eq (Var b) bcast1 ]) ] with
             | Ok ([], env2) ->
                 kept_singleton && dim_is (subst_axis env2 single) 1 Row.default_basis
             | _ -> false)
         | _ -> false);
      p_all ~min:14
        "distinct-var singleton [x] = [y; 0] accepts x = y = 0_bcast in both orientations and all \
         orders"
        (List.concat_map [ false; true ] ~f:(fun flip_eq ->
             all_orders_and_batched ~mk:(fun () ->
                 let x = Row.get_var () and y = Row.get_var () in
                 let lhs = Row.Concat [ Var x ] and rhs = Row.Concat [ Var y; dim0 ] in
                 let c_eq = if flip_eq then eq rhs lhs else eq lhs rhs in
                 ( env_with ~emptiable:[ x; y ] (),
                   [ c_eq; eq (Var x) bcast0; eq (Var y) bcast0 ],
                   function
                   | Ok ([], env) ->
                       var_is env x 0 Row.bcast_if_1 && var_is env y 0 Row.bcast_if_1
                       && dim_is (subst_axis env lhs) 0 Row.default_basis
                       && dim_is (subst_axis env rhs) 0 Row.default_basis
                   | _ -> false ))))
        ~f:Fn.id;
      p_all ~min:8
        "distinct-var singleton [x] = [y; 0] accepts x = y = 1_bcast in equation-first and \
         sizes-first orders in both orientations"
        (List.cartesian_product [ false; true ] [ `Eq_x_y; `Eq_y_x; `X_y_eq; `Y_x_eq ])
        ~f:(fun (flip_eq, mode) ->
          let x = Row.get_var () and y = Row.get_var () in
          let lhs = Row.Concat [ Var x ] and rhs = Row.Concat [ Var y; dim0 ] in
          let c_eq = if flip_eq then eq rhs lhs else eq lhs rhs in
          let ex = eq (Var x) bcast1 and ey = eq (Var y) bcast1 in
          let seq =
            match mode with
            | `Eq_x_y -> [ c_eq; ex; ey ]
            | `Eq_y_x -> [ c_eq; ey; ex ]
            | `X_y_eq -> [ ex; ey; c_eq ]
            | `Y_x_eq -> [ ey; ex; c_eq ]
          in
          let batches =
            List.map seq ~f:(fun c -> (Row.Stage1, [ c ]))
            @ [ (Row.Stage2, []); (Row.Stage3, []); (Row.Stage4, []) ]
          in
          match run batches with
          | Ok ([], env) ->
              var_is env x 1 Row.bcast_if_1 && var_is env y 1 Row.bcast_if_1
              && dim_is (subst_axis env lhs) 1 Row.default_basis
              && dim_is (subst_axis env rhs) 1 Row.default_basis
          | _ -> false);
      p_all ~min:2 "conflicting named zero and positive component [x; y] = [0_rgb; 4_hsv] refuses"
        [ false; true ] ~f:(fun y_first ->
          let x = Row.get_var () and y = Row.get_var () and v = Row.get_var () in
          let init = env_with ~emptiable:[ x ] () in
          let ex = eq (Var x) rgb0 and ey = eq (Var y) (tagged 4 "hsv") in
          let ec = eq (Var v) (Row.Concat [ Var x; Var y ]) in
          let steps =
            if y_first then [ (Row.Stage4, [ ec; ey ]); (Row.Stage4, [ ex ]) ]
            else [ (Row.Stage4, [ ec; ex ]); (Row.Stage4, [ ey ]) ]
          in
          match run ~init steps with
          | Error msg -> String.is_substring msg ~substring:"conflicting dimension bases"
          | Ok _ -> false);

      (* Representation-change readers of [c := Concat [a; 0]]: [marked] (non_zero, emptiable,
         discardable, concat_component) and [is_resolve_at_use_dim_in]. *)
      p "marked is_non_zero: c non-zero, a emptiable, c = [a; 0], a = 0 is refused"
        (let c = Row.get_var () and a = Row.get_var () in
         let init = env_with ~emptiable:[ a ] ~non_zero:[ c ] () in
         match
           run ~init
             [
               (Row.Stage4, [ eq (Var c) (Row.Concat [ Var a; dim0 ]) ]);
               (Row.Stage4, [ eq (Var a) dim0 ]);
             ]
         with
         | Error _ -> true
         | Ok _ -> false);
      p "marked may_be_empty: c emptiable, c = [a; 0], a = 0 is accepted"
        (let c = Row.get_var () and a = Row.get_var () in
         let init = env_with ~emptiable:[ c ] () in
         match
           run ~init
             [
               (Row.Stage4, [ eq (Var c) (Row.Concat [ Var a; dim0 ]) ]);
               (Row.Stage4, [ eq (Var a) dim0 ]);
             ]
         with
         | Ok ([], env) -> var_is env a 0 Row.default_basis && var_is env c 0 Row.default_basis
         | _ -> false);
      p "marked closure_guesses_empty: c discardable, c = [a; 0] closes both to 0_default"
        (let c = Row.get_var () and a = Row.get_var () in
         let init = env_with ~discardable:[ c ] () in
         match through_closing ~init ~vars:[ a ] [ eq (Var c) (Row.Concat [ Var a; dim0 ]) ] with
         | Ok ([], env) -> var_is env a 0 Row.default_basis && var_is env c 0 Row.default_basis
         | _ -> false);
      p "marked is_concat_component: c component, c = [a; 0] refuses unconstrained guess of a"
        (let c = Row.get_var () and a = Row.get_var () in
         Row.add_concat_component c;
         match
           through_closing ~init:Row.empty_env ~vars:[ a ]
             [ eq (Var c) (Row.Concat [ Var a; dim0 ]) ]
         with
         | Error msg -> String.is_substring msg ~substring:"Shape.set_dim"
         | Ok _ -> false);
      p_all ~min:4
        "resolve_at_use_dim: c marked, c = [a; z] and c = [2*a; z], z = 0 before or after binding \
         closes a = 4_default"
        (List.cartesian_product [ false; true ] [ false; true ])
        ~f:(fun (with_affine, z_first) ->
          let c = Row.get_var () and a = Row.get_var () and z = Row.get_var () in
          Row.add_resolve_at_use_dim c;
          let init = env_with ~emptiable:[ z ] () in
          let elem =
            if with_affine then
              Row.Affine { stride = 2; over = Var a; conv = None; stride_offset = 0 }
            else Var a
          in
          let bind_c = eq (Var c) (Row.Concat [ elem; Var z ]) in
          let solve_z = eq (Var z) dim0 in
          let steps =
            (if z_first then [ (Row.Stage1, [ solve_z ]); (Row.Stage1, [ bind_c ]) ]
             else [ (Row.Stage1, [ bind_c ]); (Row.Stage1, [ solve_z ]) ])
            @ [ (Row.Stage4, [ ineq (tagged 4 Row.default_basis) (Var a); close [ a ] ]) ]
            @ List.map closing ~f:(fun s -> (s, []))
          in
          let exp_c = if with_affine then 8 else 4 in
          match run ~init steps with
          | Ok ([], env) -> var_is env a 4 Row.default_basis && var_is env c exp_c Row.default_basis
          | _ -> false);

      (* Local review & checkpoint pins: zero-residual GLB basis check, broadcast-top concat
         rejection, open cancellation basis retention, multi-var residual claim retention, late
         At_least_dim transfer, Total_elems factorization, and Stage-1 named-zero deferral. *)
      p_all ~min:2
        "zero-residual GLB basis check: [4_rgb; u] = 4_rgb with 0_hsv <= u refuses in both orders"
        [ false; true ] ~f:(fun glb_first ->
          let u = Row.get_var () in
          let init = env_with ~emptiable:[ u ] () in
          let c_eq = eq (Row.Concat [ tagged 4 "rgb"; Var u ]) (tagged 4 "rgb")
          and c_glb = ineq (tagged 0 "hsv") (Var u) in
          let cs = if glb_first then [ c_glb; c_eq ] else [ c_eq; c_glb ] in
          match run ~init [ (Row.Stage4, cs) ] with Error _ -> true | Ok _ -> false);
      p_all ~min:4
        "open Concat = 1_bcast / 0_bcast refuses in both orders (cannot survive \
         sum_solved_components)"
        (List.cartesian_product
           [ (fun x -> Row.Concat [ Var x ]); (fun x -> Row.Concat [ Var x; dim0 ]) ]
           [ (bcast1, false); (bcast0, true) ])
        ~f:(fun (mk, (target, emp)) ->
          let x1 = Row.get_var () and x2 = Row.get_var () in
          let init1 = if emp then env_with ~emptiable:[ x1 ] () else Row.empty_env in
          let init2 = if emp then env_with ~emptiable:[ x2 ] () else Row.empty_env in
          let r1 = run ~init:init1 [ (Row.Stage4, [ eq (mk x1) target ]) ]
          and r2 = run ~init:init2 [ (Row.Stage4, [ eq (Var x2) target; eq (mk x2) target ]) ] in
          match (r1, r2) with Error _, Error _ -> true | _ -> false);
      p_all ~min:6
        "2*Concat[x] = 2_default and 2*[x; 0] = 2_default with 4_default <= x settle to x = \
         1_bcast in all orders and replay"
        (List.concat_map
           [ (fun x -> Row.Concat [ Var x ]); (fun x -> Row.Concat [ Var x; dim0 ]) ]
           ~f:(fun mk ->
             let stride2 over = Row.Affine { stride = 2; over; conv = None; stride_offset = 0 } in
             all_orders_and_batched ~mk:(fun () ->
                 let x = Row.get_var () in
                 ( Row.empty_env,
                   [
                     eq (stride2 (mk x)) (tagged 2 Row.default_basis);
                     ineq (tagged 4 Row.default_basis) (Var x);
                   ],
                   fun res ->
                     let x_r = Row.get_var () in
                     let replay =
                       run
                         [
                           ( Row.Stage1,
                             [
                               eq (Var x_r) bcast1;
                               eq (stride2 (mk x_r)) (tagged 2 Row.default_basis);
                               ineq (tagged 4 Row.default_basis) (Var x_r);
                             ] );
                           (Row.Stage4, []);
                         ]
                     in
                     match (res, replay) with
                     | Ok ([], env1), Ok ([], env2) ->
                         var_is env1 x 1 Row.bcast_if_1 && var_is env2 x_r 1 Row.bcast_if_1
                     | _ -> false ))))
        ~f:Fn.id;
      p_all ~min:2
        "nested window over positive-prefix Concat with 4_default <= x settles to x = 1_bcast in \
         both directions"
        [ `Over; `Kernel ] ~f:(fun dir ->
          let x = Row.get_var () in
          let concat_x = Row.Concat [ tagged 1 Row.default_basis; Var x ] in
          let w =
            match dir with
            | `Over -> window ~kernel:(tagged 2 "rgb") concat_x
            | `Kernel -> window ~kernel:concat_x (tagged 2 "rgb")
          in
          let cs = [ ineq (tagged 4 Row.default_basis) (Var x); eq w (tagged 3 "rgb") ] in
          match run [ (Row.Stage1, cs); (Row.Stage2, []); (Row.Stage4, []) ] with
          | Ok ([], env) -> var_is env x 1 Row.bcast_if_1
          | _ -> false);
      p_all ~min:3
        "Stage-4 GLB merges demote incompatible Concat bounds to 1_bcast (matching origin/master)"
        [ `Named_vs_default; `Zero_res_named; `Size1_vs_4 ] ~f:(fun kind ->
          match kind with
          | `Named_vs_default -> (
              let k = Row.get_var () and v = Row.get_var () in
              let cs =
                [
                  ineq (Row.Concat [ Var k; rgb0 ]) (Var v);
                  ineq (Row.Concat [ Var k; dim0 ]) (Var v);
                  eq (Var k) (tagged 4 Row.default_basis);
                ]
              in
              match run [ (Row.Stage4, cs) ] with
              | Ok ([], env) -> var_is env v 1 Row.bcast_if_1
              | _ -> false)
          | `Zero_res_named -> (
              let k = Row.get_var () and u = Row.get_var () and v = Row.get_var () in
              let init = env_with ~emptiable:[ u ] () in
              let cs =
                [
                  ineq (Row.Concat [ Var k; Var u; rgb0 ]) (Var v);
                  ineq (Row.Concat [ Var k; dim0 ]) (Var v);
                  eq (Var k) (tagged 4 Row.default_basis);
                  eq (Var u) dim0;
                ]
              in
              match run ~init [ (Row.Stage4, cs) ] with
              | Ok ([], env) -> var_is env v 1 Row.bcast_if_1
              | _ -> false)
          | `Size1_vs_4 -> (
              let x = Row.get_var () and v = Row.get_var () in
              let cs =
                [
                  eq (Row.Concat [ Var x; dim0 ]) (tagged 1 Row.default_basis);
                  ineq (Row.Concat [ Var x; dim0 ]) (Var v);
                  ineq (tagged 4 Row.default_basis) (Var v);
                ]
              in
              match run [ (Row.Stage4, cs) ] with
              | Ok ([], env) -> var_is env v 1 Row.bcast_if_1
              | _ -> false));
      p_all ~min:7
        "multi-var residual retains bcast claim: [2_bcast; x; y] = 3_bcast, x = 0_default, y = \
         1_bcast accepts in all orders"
        (all_orders_and_batched ~mk:(fun () ->
             let x = Row.get_var () and y = Row.get_var () in
             ( env_with ~emptiable:[ x ] (),
               [
                 eq (Row.Concat [ tagged 2 Row.bcast_if_1; Var x; Var y ]) (tagged 3 Row.bcast_if_1);
                 eq (Var x) dim0;
                 eq (Var y) bcast1;
               ],
               function
               | Ok ([], env) -> var_is env x 0 Row.default_basis && var_is env y 1 Row.bcast_if_1
               | _ -> false )))
        ~f:Fn.id;
      p "late At_least_dim after v = [a; z] and z = 0 attaches to a and closes both to 5_default"
        (let v = Row.get_var () and a = Row.get_var () and z = Row.get_var () in
         let init = env_with ~emptiable:[ z ] () in
         let c_min =
           Row.Dim_constr { d = Var v; constr = At_least_dim { d_min = 5; sites = [] }; origin }
         in
         match
           run ~init
             ([
                (Row.Stage1, [ eq (Var v) (Row.Concat [ Var a; Var z ]) ]);
                (Row.Stage1, [ eq (Var z) dim0 ]);
                (Row.Stage1, [ c_min ]);
                (Row.Stage4, [ close [ a ] ]);
              ]
             @ List.map closing ~f:(fun s -> (s, [])))
         with
         | Ok ([], env) -> var_is env a 5 Row.default_basis && var_is env v 5 Row.default_basis
         | _ -> false);
      p "Total_elems 4 over closed row [[a; z]] with z = 0 factors a = 4_default"
        (let a = Row.get_var () and z = Row.get_var () in
         let init = env_with ~emptiable:[ z ] () in
         let r : Row.t =
           {
             beg_dims = [];
             dims = [ Row.Concat [ Var a; Var z ] ];
             bcast = Broadcastable;
             prov = Row.provenance ~sh_id:2948 ~kind:`Output;
           }
         in
         let tot : Row.constraint_ =
           Row.Rows_constr
             {
               r = One_row r;
               constr = Total_elems { numerator = Num_elems 4; divided_by = []; keep_axis = false };
               origin;
             }
         in
         match run ~init [ (Row.Stage1, [ eq (Var z) dim0; tot ]); (Row.Stage4, []) ] with
         | Ok ([], env) -> var_is env a 4 Row.default_basis
         | _ -> false);
      p_all ~min:7
        "Stage-1 named zero residual: [v] = 0_rgb, v = w (only w emptiable), w = 0_rgb accepts in \
         all orders"
        (all_orders_and_batched ~mk:(fun () ->
             let v = Row.get_var () and w = Row.get_var () in
             ( env_with ~emptiable:[ w ] (),
               [ eq (Row.Concat [ Var v ]) rgb0; eq (Var v) (Var w); eq (Var w) rgb0 ],
               function Ok ([], env) -> var_is env v 0 "rgb" && var_is env w 0 "rgb" | _ -> false )))
        ~f:Fn.id)

(* The setter carries no basis, so its [Dim_size] waits for the equations in both source orders.
   Only projection refuses, when the consumer checks its own spec again. *)
let () =
  let open Operation.DSL_modules in
  let program ~size_first ~complement =
    Tensor.unsafe_reinitialize ();
    let a = TDSL.term ~label:[ "a" ] ~batch_dims:[] ~input_dims:[] ~output_dims:[ 2 ] () in
    let x = Shape.get_variable_ref "x" and y = Shape.get_variable_ref "y" in
    let shared = TDSL.einsum1 ~capture_dims:[ x ] "a => x^a" a () in
    if size_first then Shape.set_dim x 0;
    let out =
      if complement then (
        let b = Shape.get_variable_ref "b" in
        let out = TDSL.einsum1 ~capture_dims:[ y; b ] "y^b => b" shared () in
        Shape.set_dim b 2;
        out)
      else TDSL.einsum1 ~capture_dims:[ y ] "y^2 => " shared ()
    in
    if not size_first then Shape.set_dim x 0;
    let published = ref false in
    match
      Shape.For_testing.with_closure_publication_hook
        (fun () -> published := true)
        (fun () -> Shape.to_dims out.Tensor.shape)
    with
    | dims ->
        complement
        && Array.equal Int.equal dims [| 2 |]
        && Array.equal Int.equal (Shape.to_dims shared.Tensor.shape) [| 2 |]
        && Option.equal Int.equal y.var_ref.solved_dim (Some 0)
    | exception Row.Shape_error (msg, _) ->
        (not complement) && !published
        && String.is_substring msg ~substring:":y is sized 0, which only a concatenation component"
  in
  p_all ~min:2 "shared tensor limit: y^2 reduction refuses empty y during projection"
    [ false; true ] ~f:(fun size_first -> program ~size_first ~complement:false);
  p_all ~min:2 "shared tensor: sizing the complement of y permits empty y" [ false; true ]
    ~f:(fun size_first -> program ~size_first ~complement:true)
