(* Inputs from gh-ocannl-3141. Keep the populations independent of the comparison's expected counts.
   The same source runs against both solver revisions. *)
open! Base
open Ocannl.Operation.DSL_modules

let origin : Row.constraint_origin list = []
let dim_default d = Row.get_default_dim ~d ()

let open_row ?(beg_dims = []) ?(dims = []) ?(prov = Row.empty_provenance) v : Row.t =
  { beg_dims; dims; bcast = Row_var v; prov }

let closed_row ?(beg_dims = []) ?(dims = []) () : Row.t =
  { beg_dims; dims; bcast = Broadcastable; prov = Row.empty_provenance }

let total_elems n : Row.row_constraint =
  Total_elems { numerator = Num_elems n; divided_by = []; keep_axis = false }

(* A partial packed answer still tells us which axes the solver fixed. *)
let row_dims_str env v =
  match Row.get_row_from_env env v with
  | Some { beg_dims; dims; bcast = Broadcastable; _ } ->
      let axes =
        List.map (beg_dims @ dims) ~f:(function
          | Row.Dim { d; basis; _ } -> Some (Printf.sprintf "%d(%s)" d basis)
          | _ -> None)
      in
      let text = List.map axes ~f:(Option.value ~default:"non-dim") in
      (List.for_all axes ~f:Option.is_some, "[" ^ String.concat ~sep:"; " text ^ "]")
  | Some _ -> (false, "open-row")
  | None -> (false, "unsolved")

let out_dir = Stdlib.Sys.argv.(1)
let refusal msg = "refused " ^ String.substr_replace_all ~pattern:"\n" ~with_:" " msg

let answer v pending env =
  match (pending, row_dims_str env v) with [], (true, text) -> text | _ -> "pending"

let total_constraint lo hi =
  if lo = hi then total_elems lo
  else Row.Total_elems { numerator = Range_elems { lo; hi }; divided_by = []; keep_axis = false }

let cap_dims x ns = List.map ns ~f:(function 0 -> Row.Var x | n -> dim_default n)

let cap_name ns =
  String.concat ~sep:"," (List.map ns ~f:(function 0 -> "x" | n -> Int.to_string n))

let iter_caps f =
  let rec go ns n =
    if n > 0 then
      List.iter [ 0; 1; 2; 3; 4; 6 ] ~f:(fun d ->
          if d <> 0 || not (List.mem ns 0 ~equal:Int.equal) then (
            let ns = d :: ns in
            f ns;
            go ns (n - 1)))
  in
  go [] 3

let () =
  Stdio.Out_channel.with_file (out_dir ^ "/cases.tsv") ~f:(fun out ->
      let solve terminal queued ns lo hi =
        let v = Row.get_row_var () and x = Row.get_var () in
        let r = open_row v in
        let dims = cap_dims x ns in
        let bound = Row.Row_ineq { res = closed_row ~dims (); opnd = r; origin } in
        let constr = total_constraint lo hi in
        let owner, stage, later =
          if terminal then
            ( Row.Terminal_row (false, r, origin),
              Row.Stage3,
              [ Row.Stage4; Stage5; Stage6a; Stage6b; Stage7 ] )
          else (Row.Shape_row (r, origin), Row.Stage6a, [ Row.Stage6b; Stage7 ])
        in
        try
          let pending, env =
            Row.solve_inequalities ~stage:Stage1
              (Row.Rows_constr { r = One_row r; constr; origin }
              :: (if queued then [] else [ bound ]))
              Row.empty_env
          in
          let pending, env =
            Row.solve_inequalities ~stage
              (owner :: (if queued then bound :: pending else pending))
              env
          in
          let pending, env =
            List.fold later ~init:(pending, env) ~f:(fun (pending, env) stage ->
                Row.solve_inequalities ~stage pending env)
          in
          answer v pending env
        with Row.Shape_error (msg, _) -> refusal msg
      in
      iter_caps (fun ns ->
          let name = cap_name ns in
          for lo = 1 to 7 do
            for hi = lo to 7 do
              List.iter [ true; false ] ~f:(fun term ->
                  List.iter [ true; false ] ~f:(fun q ->
                      Stdio.Out_channel.fprintf out "%s\t%s\t%s\t%d\t%d\t%s\n"
                        (if term then "terminal" else "shape")
                        (if q then "queued" else "installed")
                        name lo hi (solve term q ns lo hi)))
            done
          done))

let () =
  Stdio.Out_channel.with_file (out_dir ^ "/bounded.tsv") ~f:(fun out ->
      let solve owner queued ns lo hi axis =
        let v = Row.get_row_var () and x = Row.get_var () in
        let r = open_row v in
        let dims = cap_dims x ns in
        let bound = Row.Row_ineq { res = closed_row ~dims (); opnd = r; origin } in
        let constr = total_constraint lo hi in
        let db =
          match axis with
          | 0 -> []
          | n ->
              let res = if Int.abs n = 3 then dim_default 3 else Row.get_dim ~basis:"rgb" ~d:4 () in
              [ Row.Dim_ineq { res; opnd = Row.Var x; from_ = Sexp.List []; origin } ]
        in
        let early, late = if axis >= 0 then (db, []) else ([], db) in
        let cap1, cap2 = if queued then ([], [ bound ]) else ([ bound ], []) in
        let terminal = Row.Terminal_row (false, r, origin) in
        let shape env = Row.Shape_row (Row.subst_row env r, origin) in
        try
          let pending, env =
            Row.solve_inequalities ~stage:Stage1
              (Row.Rows_constr { r = One_row r; constr; origin } :: (cap1 @ early))
              Row.empty_env
          in
          let pending, env =
            match owner with
            | `Terminal ->
                let pending, env =
                  Row.solve_inequalities ~stage:Stage3 (terminal :: (cap2 @ pending)) env
                in
                let pending, env =
                  Row.solve_inequalities ~stage:Stage4 (shape env :: (late @ pending)) env
                in
                let pending, env = Row.solve_inequalities ~stage:Stage5 pending env in
                Row.solve_closing_stages ~stages:[ Stage6a; Stage6b; Stage7 ] pending env
            | `Shape ->
                let pending, env =
                  Row.solve_inequalities ~stage:Stage6a (shape env :: (cap2 @ pending)) env
                in
                Row.solve_closing_stages ~stages:[ Stage6b; Stage7 ] (late @ pending) env
            | `Unit ->
                let pending, env =
                  Row.solve_inequalities ~stage:Stage5
                    (terminal :: shape env :: (cap2 @ pending))
                    env
                in
                Row.solve_closing_stages ~stages:[ Stage6a; Stage6b; Stage7 ] pending env
          in
          answer v pending env
        with Row.Shape_error (msg, _) -> refusal msg
      in
      let sample owner q ns lo hi axis =
        let name = cap_name ns in
        let baseline = Row.capture_globals () in
        let result = solve owner q ns lo hi axis in
        Row.restore_globals baseline;
        Stdio.Out_channel.fprintf out "%s\t%s\t%s\t%d\t%d\t%d\t%s\n"
          (match owner with `Terminal -> "terminal" | `Shape -> "shape" | `Unit -> "unit")
          (if q then "queued" else "installed")
          name lo hi axis result
      in
      iter_caps (fun ns ->
          let axes = if List.mem ns 0 ~equal:Int.equal then [ 0; 3; 4; -3; -4 ] else [ 0 ] in
          for lo = 1 to 8 do
            for hi = lo to 8 do
              List.iter [ `Terminal; `Shape ] ~f:(fun owner ->
                  List.iter [ true; false ] ~f:(fun q ->
                      List.iter axes ~f:(sample owner q ns lo hi)))
            done
          done);
      List.iter [ true; false ] ~f:(fun q -> sample `Unit q [ 1 ] 1 1 0))

let () =
  Stdio.Out_channel.with_file (out_dir ^ "/reapply.tsv") ~f:(fun out ->
      let solve mode ns lo hi second =
        let v = Row.get_row_var () and x = Row.get_var () in
        let r = open_row v in
        let dims = cap_dims x ns in
        let cap dims = Row.Row_ineq { res = closed_row ~dims (); opnd = r; origin } in
        let other = if second = 0 then [] else [ cap [ dim_default second ] ] in
        let constr = total_constraint lo hi in
        let reapply = Row.Rows_constr { r = One_row r; constr; origin } in
        let shape env = Row.Shape_row (Row.subst_row env r, origin) in
        let run stage jobs (pending, env) = Row.solve_inequalities ~stage (jobs @ pending) env in
        try
          let init =
            run Stage1
              (reapply :: cap dims :: (if String.equal mode "early" then other else []))
              ([], Row.empty_env)
          in
          let pending, env =
            match mode with
            | "early" -> run Stage3 [ reapply ] init
            | "late" -> run Stage4 other (run Stage3 [ reapply ] init)
            | "shape" -> run Stage5 other (run Stage4 [ shape (snd init) ] init)
            | _ -> run Stage5 [ reapply ] init
          in
          let pending, env =
            Row.solve_inequalities ~stage:Stage6a
              (if String.equal mode "shape" then pending else shape env :: pending)
              env
          in
          let pending, env = Row.solve_closing_stages ~stages:[ Stage6b; Stage7 ] pending env in
          answer v pending env
        with Row.Shape_error (msg, _) -> refusal msg
      in
      let sample ns lo hi second mode =
        let name = cap_name ns in
        let baseline = Row.capture_globals () in
        let result = solve mode ns lo hi second in
        Row.restore_globals baseline;
        Stdio.Out_channel.fprintf out "%s\t%s\t%d\t%d\t%d\t%s\n" mode name second lo hi result
      in
      iter_caps (fun ns ->
          for lo = 1 to 8 do
            for hi = lo to 8 do
              sample ns lo hi 0 "rank";
              List.iter [ 1; 2; 3; 4; 6 ] ~f:(fun second ->
                  List.iter [ "early"; "late"; "shape" ] ~f:(sample ns lo hi second))
            done
          done))

let () =
  Stdio.Out_channel.with_file (out_dir ^ "/later-eq.tsv") ~f:(fun out ->
      let sample shape name ns lo hi eq =
        let baseline = Row.capture_globals () in
        let v = Row.get_row_var () and x = Row.get_var () in
        let r = open_row v in
        let dims = cap_dims x ns in
        let cap = Row.Row_ineq { res = closed_row ~dims (); opnd = r; origin } in
        let constr =
          Row.Total_elems { numerator = Range_elems { lo; hi }; divided_by = []; keep_axis = false }
        in
        let reapply = Row.Rows_constr { r = One_row r; constr; origin } in
        let closing env = Row.Shape_row (Row.subst_row env r, origin) in
        let dims =
          List.map eq ~f:(function 1 -> Row.get_bcast_dim ~d:1 () | n -> dim_default n)
        in
        let equality = Row.Row_eq { r1 = r; r2 = closed_row ~dims (); origin } in
        let run stage jobs (pending, env) = Row.solve_inequalities ~stage (jobs @ pending) env in
        let result =
          try
            let init = run Stage1 [ reapply; cap ] ([], Row.empty_env) in
            let pending, env =
              if shape then run Stage5 [ equality ] (run Stage4 [ closing (snd init) ] init)
              else run Stage4 [ equality ] (run Stage3 [ reapply ] init)
            in
            let pending, env =
              Row.solve_closing_stages ~stages:[ Stage6a; Stage6b; Stage7 ]
                (if shape then pending else closing env :: pending)
                env
            in
            answer v pending env
          with Row.Shape_error (msg, _) -> refusal msg
        in
        Row.restore_globals baseline;
        Stdio.Out_channel.fprintf out "%s\t%s\t%s\n"
          (if shape then "shape" else "reapply")
          name result
      in
      List.iter [ true; false ] ~f:(fun shape ->
          sample shape "[2;3], 2..4, [2;top]" [ 2; 3 ] 2 4 [ 2; 1 ];
          sample shape "[2;6], 5..7, [top;6]" [ 2; 6 ] 5 7 [ 1; 6 ];
          sample shape "[6], 5..7, [6]" [ 6 ] 5 7 [ 6 ];
          sample shape "[x], 2..4, [3]" [ 0 ] 2 4 [ 3 ]))

(* Multi-row packed-draw sweep covering Two_rows/Three_rows round-up draws across marker orders,
   open/closed bounds, output modes, counter sharing, conflicts, and arrival orders. *)
let () =
  Stdio.Out_channel.with_file (out_dir ^ "/packed-multi.tsv") ~f:(fun out ->
      let next_sh = ref 0 in
      let prov kind =
        Int.incr next_sh;
        Row.provenance ~sh_id:!next_sh ~kind
      in
      let mk_open kind =
        let v = Row.get_row_var () in
        Row.add_resolve_at_use v;
        (v, open_row ~prov:(prov kind) v)
      in
      let mk_bound ~opnd (kind, ns) =
        let dims = List.map ns ~f:dim_default in
        match kind with
        | `Open_prefix ->
            let t = Row.get_row_var () in
            let r = open_row ~beg_dims:dims ~prov:(prov `Batch) t in
            ([ Row.Row_ineq { res = r; opnd; origin } ], [ Row.Shape_row (r, origin) ])
        | `Open_suffix ->
            let t = Row.get_row_var () in
            let r = open_row ~dims ~prov:(prov `Batch) t in
            ([ Row.Row_ineq { res = r; opnd; origin } ], [ Row.Shape_row (r, origin) ])
        | `Closed_prefix ->
            let r = closed_row ~beg_dims:dims () in
            ([ Row.Row_ineq { res = r; opnd; origin } ], [])
        | `Closed_suffix ->
            let r = closed_row ~dims () in
            ([ Row.Row_ineq { res = r; opnd; origin } ], [])
      in
      let mk_total counter group =
        Row.Rows_constr
          {
            r = group;
            constr =
              Total_elems
                {
                  numerator =
                    Strided_var
                      {
                        coeff = Utils.safe_lazy "block" (fun () -> 4);
                        var = counter;
                        denom = 1;
                        round_up = true;
                      };
                  divided_by = [];
                  keep_axis = false;
                };
            origin;
          }
      in
      let solve ~out_mode ~shared ~rev_order ~incremental bounds =
        let baseline = Row.capture_globals () in
        let res =
          try
            let counter = Row.get_var () in
            let bv, br = mk_open `Batch in
            let iv, ir = mk_open `Input in
            let ov, or_ = mk_open `Output in
            let group = Row.Three_rows (br, or_, ir) in
            let total = mk_total counter group in
            let out_ineqs, out_shapes =
              match out_mode with
              | `Open_empty ->
                  let ao = Row.get_row_var () in
                  let aor = open_row ~prov:(prov `Output) ao in
                  ( [ Row.Row_ineq { res = aor; opnd = or_; origin } ],
                    [ Row.Shape_row (aor, origin) ] )
              | `Closed_empty -> ([ Row.Row_ineq { res = closed_row (); opnd = or_; origin } ], [])
              | `Demanded_3 ->
                  ( [
                      Row.Row_ineq
                        { res = closed_row ~dims:[ dim_default 3 ] (); opnd = or_; origin };
                    ],
                    [] )
            in
            let b_ineqs, b_shapes =
              List.fold bounds ~init:([], []) ~f:(fun (is, ss) b ->
                  let i1, s1 = mk_bound ~opnd:br b in
                  (is @ i1, ss @ s1))
            in
            let s_ineqs, s_shapes, sbv =
              if not shared then ([], [], None)
              else
                let bv2, br2 = mk_open `Batch
                and _iv2, ir2 = mk_open `Input
                and _ov2, or2 = mk_open `Output in
                let t2 = mk_total counter (Row.Three_rows (br2, or2, ir2)) in
                let i1, s1 = mk_bound ~opnd:br2 (`Open_prefix, [ 9 ]) in
                let i2, s2 = mk_bound ~opnd:br2 (`Open_suffix, [ 9 ]) in
                let i3 = [ Row.Row_ineq { res = closed_row (); opnd = or2; origin } ] in
                ( t2 :: (i1 @ i2 @ i3),
                  s1 @ s2
                  @ [
                      Row.Shape_row (br2, origin);
                      Row.Shape_row (or2, origin);
                      Row.Shape_row (ir2, origin);
                    ],
                  Some bv2 )
            in
            let all_shapes =
              Row.Shape_row (br, origin)
              :: Row.Shape_row (or_, origin)
              :: Row.Shape_row (ir, origin)
              :: (out_shapes @ b_shapes @ s_shapes)
            in
            let stage1_batches =
              if incremental then
                let first = [ total ] @ out_ineqs @ s_ineqs in
                first :: List.map b_ineqs ~f:(fun x -> [ x ])
              else
                let base = total :: (out_ineqs @ b_ineqs @ s_ineqs) in
                [ (if rev_order then List.rev base else base) ]
            in
            let all_pending, env =
              List.fold stage1_batches ~init:([], Row.empty_env) ~f:(fun (acc, env) batch ->
                  let p, env = Row.solve_inequalities ~stage:Stage1 batch env in
                  (p @ acc, env))
            in
            let pending, env = Row.solve_inequalities ~stage:Stage2 all_pending env in
            let pending, env = Row.solve_inequalities ~stage:Stage3 pending env in
            let pending, env = Row.solve_inequalities ~stage:Stage4 (all_shapes @ pending) env in
            let pending, env = Row.solve_inequalities ~stage:Stage5 pending env in
            let pending, env =
              Row.solve_closing_stages ~stages:[ Stage6a; Stage6b; Stage7 ] pending env
            in
            let b_ok, b = row_dims_str env bv in
            let o_ok, o = row_dims_str env ov in
            let i_ok, i = row_dims_str env iv in
            let s_ok, s = match sbv with None -> (true, "-") | Some v -> row_dims_str env v in
            let counter = Row.get_dim_val env counter in
            let c = Option.value_map counter ~default:"?" ~f:Int.to_string in
            let text = Printf.sprintf "b=%s o=%s i=%s c=%s s=%s" b o i c s in
            if List.is_empty pending && b_ok && o_ok && i_ok && s_ok && Option.is_some counter then
              text
            else "pending " ^ text
          with Row.Shape_error (msg, _) -> refusal msg
        in
        Row.restore_globals baseline;
        res
      in
      let kinds =
        [
          (`Open_prefix, "OP"); (`Open_suffix, "OS"); (`Closed_prefix, "CP"); (`Closed_suffix, "CS");
        ]
      in
      let word_pairs =
        [
          ("agree6", [ 6 ], [ 6 ], None);
          ("agree23", [ 2; 3 ], [ 2; 3 ], None);
          ("conflict_perm", [ 2; 3 ], [ 3; 2 ], None);
          ("conflict_size", [ 6 ], [ 9 ], None);
          ("agree6_conflict3", [ 6 ], [ 6 ], Some [ 5 ]);
          ("agree23_conflict3", [ 2; 3 ], [ 2; 3 ], Some [ 3; 2 ]);
        ]
      in
      List.iter
        [ (`Open_empty, "open_o"); (`Closed_empty, "closed_o"); (`Demanded_3, "dem3_o") ]
        ~f:(fun (out_mode, oname) ->
          List.iter
            [ (false, "sole"); (true, "shared") ]
            ~f:(fun (shared, sname) ->
              List.iter
                [ (true, false, "incr"); (false, false, "batch_fwd"); (false, true, "batch_rev") ]
                ~f:(fun (incremental, rev_order, mname) ->
                  List.iter word_pairs ~f:(fun (wname, w1, w2, w3) ->
                      List.iter kinds ~f:(fun (k1, kn1) ->
                          List.iter kinds ~f:(fun (k2, kn2) ->
                              let bounds =
                                (k1, w1) :: (k2, w2)
                                :: (match w3 with None -> [] | Some w -> [ (`Open_prefix, w) ])
                              in
                              let key =
                                Printf.sprintf "%s\t%s\t%s\t%s\t%s_%s" oname sname mname wname kn1
                                  kn2
                              in
                              Stdio.Out_channel.fprintf out "%s\t%s\n" key
                                (solve ~out_mode ~shared ~rev_order ~incremental bounds))))))))

let values n =
  Ir.Ndarray.init_array ~debug:"t" Ir.Ops.single ~dims:[| n |] ~padding:None ~f:(fun idx ->
      Float.of_int idx.(0))

let total dims = List.fold dims ~init:1 ~f:( * )
let const b o = NTDSL.reshape ~l:"c" ~b ~o (values (total (b @ o))) ()

let dims t =
  let sh = t.Tensor.shape in
  (* Shape.to_dims validates and flattens in batch, output, input order. Retain the boundaries, as
     moving an axis changes the program. *)
  let sizes = Array.to_list (Shape.to_dims sh) in
  let rank (r : Row.t) = List.length r.beg_dims + List.length r.dims in
  let batch, rest = List.split_n sizes (rank sh.batch) in
  let output, input = List.split_n rest (rank sh.output) in
  let row ds = "[" ^ String.concat ~sep:"," (List.map ds ~f:Int.to_string) ^ "]" in
  Printf.sprintf "%s|%s->%s" (row batch) (row input) (row output)

let both reverse a b =
  if reverse then
    let y = b () in
    (a (), y)
  else
    let x = a () in
    (x, b ())

let tensor_answer f =
  Tensor.unsafe_reinitialize ();
  try
    let ts = f () in
    Shape.finish_inference ();
    String.concat ~sep:" " (List.map ts ~f:dims)
  with
  | Row.Shape_error (msg, _) -> refusal msg
  | exn -> "other " ^ String.substr_replace_all (Exn.to_string exn) ~pattern:"\n" ~with_:" "

let () =
  Stdio.Out_channel.with_file (out_dir ^ "/tensor.tsv") ~f:(fun out ->
      (* Different paths through the size list can name the same program. *)
      let serial = ref 0 in
      let sample name reverse f =
        Int.incr serial;
        let result =
          tensor_answer (fun () ->
              let bits, u, y = f () in
              [ bits; u; y ])
        in
        Stdio.Out_channel.fprintf out "%d\t%s\t%b\t%s\n" !serial name reverse result
      in
      List.iter [ false; true ] ~f:(fun reverse ->
          sample "capture" reverse (fun () ->
              let r = Shape.get_variable_ref "r" in
              let u = TDSL.einsum1 ~capture_dims:[ r ] "..r.. => ..r.." (TDSL.uniform () ()) () in
              if reverse then Shape.set_dim r 6;
              let y = TDSL.pointmul u (const [] [ 2; 3 ]) () in
              if not reverse then Shape.set_dim r 6;
              (u, u, y)));
      List.iter [ false; true ] ~f:(fun reverse ->
          let both a b = both reverse a b in
          let test key k tag b o =
            sample
              (Printf.sprintf "%s %d %s %s" key k tag
                 (String.concat ~sep:"," (List.map o ~f:Int.to_string)))
              reverse
              (fun () ->
                let offsets =
                  NTDSL.term ~fetch_op:Range_over_offsets
                    ?output_dims:(Option.some_if (String.equal key "stated") [ k ])
                    ()
                in
                let bits =
                  TDSL.threefry4x32 ~spec:Ocannl.Operation.pin_counter_spec (TDSL.embed_self_id ())
                    offsets ()
                in
                let draw = TDSL.uint4x32_to_prec_uniform bits in
                let one () =
                  match tag with
                  | "param" ->
                      TDSL.param
                        ~param_init:(NTDSL.uint4x32_to_prec_uniform bits)
                        ~input_dims:[] "w" ()
                  | "mixed" -> draw ~output_dims:[] ~input_dims:[] ()
                  | "only" -> draw ~input_dims:[] ~batch_dims:[] ()
                  | _ -> draw ()
                in
                let use () =
                  match tag with
                  | "late" -> NTDSL.reshape ~l:"c" (values (total o)) ()
                  | "late3" -> NTDSL.reshape ~l:"c" ~b:[] (values (total o)) ()
                  | _ -> const b o
                in
                let u, c =
                  if String.equal key "shared" then
                    let u, _v =
                      both one (fun () ->
                          draw ~output_dims:[ 4 * k ] ~input_dims:[] ~batch_dims:[] ())
                    in
                    (u, use ())
                  else both one use
                in
                Ir.Tnode.update_prec u.Tensor.value Ir.Ops.single;
                let y =
                  match tag with
                  | "mixed" ->
                      let apply batch_alignment () =
                        let c =
                          NTDSL.reshape ~batch_alignment ~l:"c" ~b:o ~o:[] (values (total o)) ()
                        in
                        TDSL.einsum "..b..|; ..b..| => |" (TDSL.relu u ()) c ()
                      in
                      let a, b = both (apply `Prefix) (apply `Suffix) in
                      TDSL.add a b ()
                  | "index" -> TDSL.einsum1 "5 => 0" (TDSL.stretch u ()) ()
                  | "relu" -> TDSL.pointmul (TDSL.relu u ()) c ()
                  | _ -> TDSL.pointmul u c ()
                in
                (bits, u, y))
          in
          List.iter [ "stated"; "shared"; "open" ] ~f:(fun key ->
              for k = 1 to 3 do
                for b = 1 to 4 do
                  for o = 1 to 4 do
                    test key k (Printf.sprintf "batch%dby%d" b o) [ b ] [ o ]
                  done
                done;
                List.iter
                  [ [ 4 * k ]; [ (4 * k) - 3 ]; [ 3; 4 ]; [ 9 ]; [ 3 ]; [ 2; 3 ]; [ 6 ] ]
                  ~f:(fun o ->
                    List.iter
                      [ "direct"; "only"; "late"; "late3"; "param"; "mixed"; "relu"; "index" ]
                      ~f:(fun tag -> test key k tag [] o))
              done)))

(* Match packed_draw_known_blocks. Reverse seed/offset construction even for the direct read, and
   also swap the two operands or readers where there are two. *)
let () =
  Stdio.Out_channel.with_file (out_dir ^ "/indexed.tsv") ~f:(fun out ->
      for blocks = 1 to 3 do
        List.iter
          (List.dedup_and_sort ~compare:Int.compare [ 0; 5; (4 * blocks) - 1; 4 * blocks ])
          ~f:(fun index ->
            List.iter [ false; true ] ~f:(fun reverse ->
                let sample label f =
                  Stdio.Out_channel.fprintf out "%s\t%d\t%d\t%b\t%s\n" label blocks index reverse
                    (tensor_answer f)
                in
                let draw ?batch_dims ?input_dims () =
                  let seed, offsets =
                    both reverse
                      (fun () -> TDSL.embed_self_id ())
                      (fun () -> NTDSL.term ~fetch_op:Range_over_offsets ~output_dims:[ blocks ] ())
                  in
                  let bits =
                    TDSL.threefry4x32 ~spec:Ocannl.Operation.pin_counter_spec seed offsets ()
                  in
                  let u = TDSL.uint4x32_to_prec_uniform bits ?batch_dims ?input_dims () in
                  Ir.Tnode.update_prec u.Tensor.value Ir.Ops.single;
                  u
                in
                let read t = TDSL.einsum1 (Printf.sprintf "%d => 0" index) t () in
                let stretch t = TDSL.stretch t () in
                sample "independent" (fun () ->
                    let one () = draw ~batch_dims:[] ~input_dims:[] () in
                    let u, v = both reverse one one in
                    [ u; v; read (TDSL.pointmul (stretch u) (stretch v) ()) ]);
                sample "direct" (fun () ->
                    let u = draw () in
                    [ u; read u ]);
                sample "reader" (fun () ->
                    let u = draw () in
                    let s = stretch u in
                    let r, y =
                      both reverse
                        (fun () -> read s)
                        (fun () -> TDSL.einsum1 "i => 0" (TDSL.pointmul s (TDSL.number 2.) ()) ())
                    in
                    [ u; s; r; y ])))
      done)
