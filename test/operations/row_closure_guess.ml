open! Base
open Ocannl.Nn_blocks.DSL_modules
open Verdict.Claims
module Train = Ocannl.Train
module Idx = Ir.Indexing
module Row = Ocannl.Row
module Operation = Ocannl.Operation

(* gh-ocannl-1961: the executed side of the row solver's closures of a packed draw. A draw sized by
   inference must equal its twin given the same sizes explicitly: a closure by guess left it smaller
   and broadcast it, so every value downstream was right for some smaller draw and nothing but the
   draw's own element count tells. Shape and count are claimed with distinctness, because a smaller
   draw is distinct too. The row-level pins, with the state each closure enters, are in
   test/einsum/test_row_closure_guess.ml.

   [uniform1]'s equality specs never had this; it is the control where the claim is about the packed
   draw, and the route a symbolic extent has to take. *)

let dims t = Array.to_list (Shape.to_dims t.Tensor.shape)
let total dims = List.fold dims ~init:1 ~f:( * )
let unique values = List.length (List.dedup_and_sort ~compare:Float.compare (Array.to_list values))

(* A value any backend computes, and a golden that cannot say which one did. *)
let context () =
  let ctx = Context.auto () in
  Stdio.eprintf "(not part of the golden) backend: %s\n%!" (Context.backend_name ctx);
  ctx

let observe t = [ (t.Tensor.value, Ir.Tnode.Materialize); (t.Tensor.value, Ir.Tnode.Observe) ]

let draw_shape_and_values (build : unit -> Tensor.t * Tensor.t) =
  Tensor.unsafe_reinitialize ();
  let u, y = build () in
  let ctx = Train.forward_once ~requests:(observe u) (context ()) y in
  (u.Tensor.shape, Context.get_values ctx u.Tensor.value)

let draw_of (build : unit -> Tensor.t * Tensor.t) =
  let sh, values = draw_shape_and_values build in
  (Array.to_list (Shape.to_dims sh), values)

let same_draw name ~inferred ~explicit =
  Verdict.case name @@ fun () ->
  let dims_i, values_i = draw_of inferred and dims_e, _ = draw_of explicit in
  pf "%s: the same shape as the explicit twin" name (List.equal Int.equal dims_i dims_e);
  pf "%s: a value for every cell" name (Array.length values_i = total dims_e);
  pf "%s: all distinct" name (unique values_i = Array.length values_i)

let values n =
  Ir.Ndarray.init_array ~debug:"t" Ir.Ops.single ~dims:[| n |] ~padding:None ~f:(fun idx ->
      Float.of_int idx.(0))

(* Sized by [Num_elems] at stage 3, or stage 5 with the batch row open too. *)
let late ?b n = NTDSL.reshape ~l:"t" ?b (values n) ()
let sized n = NTDSL.reshape ~l:"t" ~b:[] ~o:[ n ] (values n) ()

let fixed_index m =
  let%op y = m ++ "...|3 => ...|0" in
  y

(* (a): the fixed index's axis closes at the final stage, and a batch of 4 or 8 used to take the
   stage-7 guess, a batch of 3 not. *)
let () =
  List.iter [ 3; 4; 8 ] ~f:(fun b ->
      let draw ?output_dims () = TDSL.uniform () ~batch_dims:[ b ] ?output_dims () in
      let chain u =
        let%op m = u *. !.2. in
        (u, fixed_index m)
      in
      same_draw
        (Printf.sprintf "final-stage bound, batch %d" b)
        ~inferred:(fun () -> chain (draw ()))
        ~explicit:(fun () -> chain (draw ~output_dims:[ 4 ] ())));
  let stretched u =
    let%op m = stretch u in
    (u, fixed_index m)
  in
  same_draw "final-stage bound through stretch"
    ~inferred:(fun () -> stretched (TDSL.uniform () ~batch_dims:[ 4 ] ()))
    ~explicit:(fun () -> stretched (TDSL.uniform () ~batch_dims:[ 4 ] ~output_dims:[ 4 ] ()))

(* (b): a draw's input row meets the reshape through a pointwise result, so its bound arrives after
   stage 3, and a closed batch makes the row the only one that matters. *)
let () =
  let through_pointwise ?b t =
    let u = TDSL.uniform () ?batch_dims:b () in
    let%op y = (u + !.1.) * t in
    (u, y)
  in
  List.iter
    [ (None, "no batch"); (Some [ 2 ], "batch 2"); (Some [ 4 ], "batch 4") ]
    ~f:(fun (b, name) ->
      same_draw ("sibling bounded late, " ^ name)
        ~inferred:(fun () -> through_pointwise ?b (late ~b:[] 12))
        ~explicit:(fun () -> through_pointwise ?b (sized 12)));
  let through_stretch ?b t =
    let u = TDSL.uniform () ?batch_dims:b () in
    let%op y = stretch u * t in
    (u, y)
  in
  same_draw "sibling bounded at stage 6, through stretch"
    ~inferred:(fun () -> through_stretch ~b:[ 4 ] (sized 12))
    ~explicit:(fun () ->
      let u = TDSL.uniform () ~batch_dims:[ 4 ] ~input_dims:[ 12 ] () in
      let t = sized 12 in
      let%op y = stretch u * t in
      (u, y));
  same_draw "sibling bounded late, sized with the batch row open too"
    ~inferred:(fun () ->
      let t = late 12 in
      through_pointwise ~b:[ 2 ] t)
    ~explicit:(fun () ->
      through_pointwise ~b:[ 2 ] (NTDSL.reshape ~l:"t" ~b:[ 2 ] ~o:[ 6 ] (values 12) ()));
  same_draw "the same, the reshape built before the draw and after it"
    ~inferred:(fun () ->
      let u = TDSL.uniform () ~batch_dims:[ 2 ] () in
      let t = late 12 in
      let%op y = (u + !.1.) * t in
      (u, y))
    ~explicit:(fun () ->
      let u = TDSL.uniform () ~batch_dims:[ 2 ] () in
      let t = NTDSL.reshape ~l:"t" ~b:[ 2 ] ~o:[ 6 ] (values 12) () in
      let%op y = (u + !.1.) * t in
      (u, y));
  let matmul t =
    let u = TDSL.uniform () () in
    let%op y = u * t in
    (u, y)
  in
  (* Refused outright before: the sibling closing empty took the reshape's row with it. *)
  same_draw "a sibling shared with a reshape, its size arriving at stage 3"
    ~inferred:(fun () -> matmul (late ~b:[] 12))
    ~explicit:(fun () -> matmul (sized 12));
  same_draw "a sibling shared with a reshape, its size arriving at stage 5"
    ~inferred:(fun () -> matmul (late 12))
    ~explicit:(fun () -> matmul (sized 12))

(* gh-ocannl-2025: a reshape's fixed total, which keeps its stage-3 closing. The claim is the
   explicit twin's, with the same split: shapes, and every value of the result. *)
let same_result name ~inferred ~explicit =
  Verdict.case name @@ fun () ->
  let run build =
    Tensor.unsafe_reinitialize ();
    let a, y = build () in
    let ctx = Train.forward_once (context ()) y in
    (dims a, dims y, Context.get_values ctx y.Tensor.value)
  in
  let a_i, y_i, v_i = run inferred and a_e, y_e, v_e = run explicit in
  pf "%s: the same shapes as the explicit twin" name
    (List.equal Int.equal a_i a_e && List.equal Int.equal y_i y_e);
  pf "%s: the same values" name (Array.equal Float.equal v_i v_e)

let () =
  let weights () = NTDSL.reshape ~l:"c" ~b:[] ~i:[ 4 ] ~o:[ 3 ] (values 12) () in
  (* Refused before: [a]'s batch closed empty at stage 3, though its output can hold only 4. *)
  same_result "a reshape whose output is bounded short of its total"
    ~inferred:(fun () ->
      let a = late 12 and c = weights () in
      let%cd y = c * a in
      (a, y))
    ~explicit:(fun () ->
      let a = NTDSL.reshape ~l:"t" ~b:[ 3 ] ~o:[ 4 ] (values 12) () and c = weights () in
      let%cd y = c * a in
      (a, y));
  (* The issue's case: [b]'s output is bounded empty by [a]'s input, so its batch holds the 12. Its
     twin with that split agrees; the one with both outputs [12] is a different program. *)
  same_result "two reshapes multiplied, both rows inferred"
    ~inferred:(fun () ->
      let a = late 12 and b = late 12 in
      let%cd y = a * b in
      (b, y))
    ~explicit:(fun () ->
      let a = sized 12 and b = NTDSL.reshape ~l:"t" ~b:[ 12 ] ~o:[] (values 12) () in
      let%cd y = a * b in
      (b, y))

(* The issue's own probe: both rows of a packed parameter bounded through pointwise chains. Rows in
   a parameter never were closeable; it stays correct. *)
let () =
  let chained init =
    Tensor.unsafe_reinitialize ();
    TDSL.default_param_init := init;
    let t = late 12 in
    let s = NTDSL.reshape ~l:"s" (values 5) () in
    let%op y = s *. ({ w } + 1) * t in
    let ctx = Train.forward_once (context ()) y in
    let w =
      Test_utils.Node_lookup.find_by_name_prefix_exn
        ~tnode:(fun p -> p.Tensor.value)
        (Set.to_list y.Tensor.params) ~prefix:"w"
    in
    TDSL.default_param_init := Operation.default_uniform_param_init;
    (dims w, Context.get_values ctx w.Tensor.value)
  in
  List.iter
    [
      ("packed", Operation.default_uniform_param_init);
      ("uniform1", Operation.default_uniform1_param_init);
    ]
    ~f:(fun (name, init) ->
      Verdict.case ("parameter, " ^ name) @@ fun () ->
      let w_dims, w_values = chained init in
      pf "parameter bounded through chains, %s: [5; 12]" name
        (List.equal Int.equal w_dims [ 5; 12 ]);
      pf "parameter bounded through chains, %s: all distinct" name
        (Array.length w_values = 60 && unique w_values = 60))

(* (c): a statistic [..c..] used by a tensor over [h, w, ..c..] through a pointwise result. The
   tail's axes are the statistic's; the flanks are the rest of the spatial row. *)
let () =
  Verdict.case "refuted GLB" @@ fun () ->
  (* Check both graph queries against the walk. The pending crossing equates ranks but cannot
     justify copying the spatial axes into the statistic (gh-ocannl-2985). *)
  Row.with_unbounded_rank_search @@ fun () ->
  let d, _ =
    draw_of (fun () ->
        let st = TDSL.uniform () () in
        let x = TDSL.range_of_shape ~label:[ "x" ] ~output_dims:[ 3; 4; 5 ] () in
        let%op y = (st *. x) +* "...|h,w,..c..; ...|..c.. => ...|h" st in
        (st, y))
  in
  p "a GLB the rank facts refute leaves the statistic its own axes" (List.equal Int.equal d [ 5 ])

(* Least commitment: what no bound speaks to stays as it was. *)
let () =
  Verdict.case "least commitment" @@ fun () ->
  let d, values =
    draw_of (fun () ->
        let u = TDSL.uniform () () in
        (u, u))
  in
  p "a bare draw is one block" (List.equal Int.equal d [ 4 ] && unique values = 4);
  let d, _ =
    draw_of (fun () ->
        let u = TDSL.uniform () () in
        let%op y = u + !.1. in
        (u, y))
  in
  p "a draw meeting a scalar stays one element" (List.equal Int.equal d [ 1 ])

(* A symbolic extent sizes no total (gh-ocannl-817), through a use site as well as directly. The
   closed batch is the case that used to pass silently: 4 values across a 6-extent axis. *)
let () =
  Verdict.case "symbolic use sites" @@ fun () ->
  let refused y =
    match Train.forward_once (context ()) y with
    | _ -> false
    | exception Row.Shape_error (msg, _) ->
        String.is_substring msg ~substring:"not supported with symbolic dimensions"
  in
  let extent () =
    Tensor.unsafe_reinitialize ();
    fst (Idx.get_static_symbol ~static_range:6 Idx.Empty)
  in
  let symbol = extent () in
  let u = TDSL.uniform () () in
  let%op y = (u *. !.2.) ++ "s=>s" [ "s" ] in
  Shape.set_sym_dim s symbol;
  p "a draw over a symbolic use site is refused, naming why" (refused y);
  let symbol = extent () in
  let u = TDSL.uniform () ~batch_dims:[ 4 ] () in
  let%op y = (u *. !.2.) ++ "...|s=>...|s" [ "s" ] in
  Shape.set_sym_dim s symbol;
  p "so is a batched one, whose total the closed axis divides" (refused y);
  let symbol = extent () in
  let u = TDSL.uniform1 () () in
  let%op y = (u *. !.2.) ++ "s=>s" [ "s" ] in
  Shape.set_sym_dim s symbol;
  let ctx = Train.forward_once (context ()) y in
  p "uniform1 is the route that sizes one" (Array.length (Context.get_values ctx y.Tensor.value) = 6)

(* gh-ocannl-3050: the einsums fix the rows of the pointwise consumers. Count the materialized draw
   itself, since the tables make a pointwise result vary even with a scalar. *)
let row_dims (r : Row.t) =
  match r.bcast with
  | Row.Row_var _ -> None
  | Row.Broadcastable ->
      Option.all
        (List.map (r.beg_dims @ r.dims) ~f:(function Row.Dim { d; _ } -> Some d | _ -> None))

let shape_matches (sh : Shape.t) ~b ~i ~o =
  match (row_dims sh.batch, row_dims sh.input, row_dims sh.output) with
  | Some rb, Some ri, Some ro ->
      List.equal Int.equal rb b && List.equal Int.equal ri i && List.equal Int.equal ro o
  | _ -> false

let batch_table ?(o = []) batch_alignment b =
  NTDSL.reshape ~batch_alignment ~l:"c" ~b ~o (values (total (b @ o))) ()

let batch_draw ?(batch = [ 6 ]) ?(path = `Direct) make first second =
  let u = make () in
  (* Extra pointwise results leave inherited bounds, including cases where the draw has no direct
     bound or receives only the first marker. *)
  let shared = lazy (TDSL.relu u ()) in
  let consume ~second_site alignment =
    let c = batch_table alignment batch in
    let x =
      match path with
      | `Direct -> u
      | `Second when not second_site -> u
      | `Second | `Nested -> TDSL.relu u ()
      | `Shared -> Lazy.force shared
    in
    let%op y = relu x +* "..b..|; ..b..| => ..b..|" c in
    y
  in
  let a = consume ~second_site:false first in
  let b = consume ~second_site:true second in
  let%op y = a + b in
  (u, y)

(* Parameters have no batch. Put the marker after the output axis by appending an empty row. *)
let packed_param first second =
  let u = TDSL.param ~param_init:(TDSL.uniform ()) ~input_dims:[] "w" () in
  let consume alignment =
    let c = sized 6 in
    let c =
      match alignment with
      | `Suffix -> c
      | `Prefix ->
          let s = NTDSL.reshape ~l:"s" ~b:[] ~o:[] (values 1) () in
          let%op z = c +* "a; ..t.. => a..t.." s in
          z
    in
    let%op y = relu u +* "..b..; ..b.. => 0" c in
    y
  in
  let a = consume first in
  let b = consume second in
  let%op y = a + b in
  (u, y)

let mixed_draw ?(batch = [ 6 ]) name make =
  Verdict.case name @@ fun () ->
  List.iter
    [ (`Prefix, `Suffix); (`Suffix, `Prefix) ]
    ~f:(fun (first, second) ->
      let control, equal = draw_of (fun () -> make first first) in
      let shape, mixed = draw_of (fun () -> make first second) in
      pf "%s mixed markers (%s first) preserve six distinct draws" name
        (match first with `Prefix -> "prefix" | `Suffix -> "suffix")
        (List.equal Int.equal control batch
        && List.equal Int.equal shape batch
        && unique mixed = unique equal
        && unique equal = 6))

let explicit_batch () = TDSL.uniform () ~input_dims:[] ~output_dims:[] ()
let all_open () = TDSL.uniform () ()

(* Each addition creates a remainder at the table's marker. A fixed slot can close one before its
   peer. Separate reductions leave no final batch link. *)
let pointwise_pair ?(path = `Sum) ?(o = []) u batch first second =
  let consume ~first_site alignment =
    let c = batch_table ~o alignment batch in
    let%op y = u + c in
    match (path, first_site) with
    | `Sum, _ -> y
    | `First, true | `Second, false ->
        let%op z = y ++ "i| => |" in
        z
    | _ ->
        let%op z = y ++ "..b..| => |" in
        z
  in
  let a = consume ~first_site:true first in
  let b = consume ~first_site:false second in
  let%op y = a + b in
  y

let pointwise_twins ?(make = explicit_batch) ?path ?(o = []) name batch =
  Verdict.case name @@ fun () ->
  let expected_cells = total (batch @ o) in
  let run first second =
    draw_shape_and_values (fun () ->
        let u = make () in
        (u, pointwise_pair ?path ~o u batch first second))
  in
  let prefix = run `Prefix `Prefix and suffix = run `Suffix `Suffix in
  List.iter
    [ (`Prefix, `Suffix); (`Suffix, `Prefix) ]
    ~f:(fun (first, second) ->
      let shape, mixed = run first second in
      let matches (sh, values) =
        shape_matches sh ~b:batch ~i:[] ~o && Array.equal Float.equal mixed values
      in
      let count = if expected_cells = 6 then "six" else Int.to_string expected_cells in
      pf "%s (%s first) has %s distinct draws matching both equal-marker twins" name
        (match first with `Prefix -> "prefix" | `Suffix -> "suffix")
        count
        (shape_matches shape ~b:batch ~i:[] ~o
        && Array.length mixed = expected_cells
        && unique mixed = expected_cells
        && matches prefix && matches suffix))

let () =
  pointwise_twins "pointwise rank one" [ 6 ];
  pointwise_twins "pointwise rank two" [ 2; 3 ];
  pointwise_twins ~path:`Reduce "independent reductions" [ 6 ];
  pointwise_twins ~path:`Reduce "rank two reductions" [ 2; 3 ];
  pointwise_twins ~path:`First "first fixed" [ 6 ];
  pointwise_twins ~path:`Second "second fixed" [ 6 ];
  pointwise_twins ~make:all_open "all-open pointwise rank one" [ 6 ];
  pointwise_twins ~make:all_open "all-open pointwise rank two" [ 2; 3 ];
  pointwise_twins ~make:all_open ~path:`Reduce "all-open independent reductions" [ 6 ];
  pointwise_twins ~make:all_open ~path:`Reduce "all-open rank two reductions" [ 2; 3 ];
  pointwise_twins ~make:all_open ~path:`First "all-open first fixed" [ 6 ];
  pointwise_twins ~make:all_open ~path:`Second "all-open second fixed" [ 6 ];
  pointwise_twins ~make:all_open ~o:[ 3 ] "all-open pointwise rank one with output" [ 6 ];
  pointwise_twins ~make:all_open ~o:[ 3 ] "all-open pointwise rank two with output" [ 2; 3 ]

let () =
  mixed_draw "uniform with only batch open" (batch_draw explicit_batch);
  mixed_draw "uniform" (batch_draw (fun () -> TDSL.uniform () ()));
  List.iter
    [
      ("nested", `Nested, [ 6 ]);
      ("second nested", `Second, [ 6 ]);
      ("shared", `Shared, [ 6 ]);
      ("nested rank two", `Nested, [ 2; 3 ]);
      ("shared rank two", `Shared, [ 2; 3 ]);
    ]
    ~f:(fun (name, path, batch) ->
      mixed_draw ~batch name (batch_draw ~batch ~path (fun () -> TDSL.uniform () ())));
  mixed_draw "uniform_at" (batch_draw (fun () -> TDSL.uniform_at (NTDSL.number 3.) ()));
  mixed_draw "packed parameter" packed_param

(* Reducing each consumer keeps the final addition from unifying their batch rows. *)
let reduce u alignment b =
  let c = batch_table alignment b in
  let%op y = relu u +* "..b..|; ..b..| => |" c in
  y

let reduce_pair u b =
  let a = reduce u `Prefix b in
  let b = reduce u `Suffix b in
  let%op y = a + b in
  y

let () =
  Verdict.case "mixed markers with a conflicting inherited cap" (fun () ->
      let shape, _ =
        draw_of (fun () ->
            let u = explicit_batch () in
            let a = reduce_pair u [ 2; 3 ] in
            let b = reduce (TDSL.relu u ()) `Prefix [ 5; 7 ] in
            let%op y = a + b in
            (u, y))
      in
      p "a third consumer with an incompatible batch still permits scalar broadcast"
        (List.equal Int.equal shape []))

let shared_counter ?(all_rows_open = false) pair claim =
  Verdict.case claim @@ fun () ->
  Tensor.unsafe_reinitialize ();
  let offsets = NTDSL.term ~fetch_op:Range_over_offsets () in
  let bits =
    TDSL.threefry4x32 ~spec:"..p..|..q..->..r..; ..b.. => ..b.." (TDSL.embed_self_id ()) offsets ()
  in
  let one () =
    if all_rows_open then TDSL.uint4x32_to_prec_uniform bits ()
    else TDSL.uint4x32_to_prec_uniform bits ~input_dims:[] ~output_dims:[] ()
  in
  let u = one () and v = one () in
  let a = pair u [ 6 ] in
  let b = pair v [ 9 ] in
  let%op y = a + b in
  let (_ : Context.t) = Train.forward_once (context ()) y in
  let expected_i = if all_rows_open then [ 4 ] else [] in
  p claim
    (shape_matches u.Tensor.shape ~b:[] ~i:expected_i ~o:[]
    && shape_matches v.Tensor.shape ~b:[] ~i:expected_i ~o:[]
    && total (dims bits) = 1)

let () =
  shared_counter reduce_pair "two and three block demands still share a one-block broadcast";
  shared_counter
    (fun u batch ->
      let pair = pointwise_pair u batch `Prefix `Suffix in
      let%op y = pair ++ "..b..| => |" in
      y)
    "mixed pointwise batches sharing a counter still broadcast one block";
  shared_counter
    (fun u batch -> pointwise_pair ~path:`First u batch `Prefix `Suffix)
    "first-fixed mixed pointwise batches sharing a counter still broadcast one block";
  shared_counter ~all_rows_open:true
    (fun u batch ->
      let pair = pointwise_pair u batch `Prefix `Suffix in
      let%op y = pair ++ "..b..| => |" in
      y)
    "all-open mixed pointwise batches sharing a counter still broadcast one block";
  shared_counter ~all_rows_open:true
    (fun u batch -> pointwise_pair ~path:`First u batch `Prefix `Suffix)
    "all-open first-fixed mixed pointwise batches sharing a counter still broadcast one block";
  Verdict.case "conflicting pointwise batches" @@ fun () ->
  let shape, _ =
    draw_of (fun () ->
        let u = explicit_batch () in
        let a = pointwise_pair u [ 2; 3 ] `Prefix `Suffix in
        let b = batch_table `Prefix [ 3; 2 ] in
        let%op y = a ++ "..b..| => |" + (u + b ++ "..b..| => |") in
        (u, y))
  in
  p "equal cell counts with different ordered axes still broadcast" (List.equal Int.equal shape []);
  Verdict.case "all-open conflicting pointwise batches" @@ fun () ->
  let shape, _ =
    draw_shape_and_values (fun () ->
        let u = all_open () in
        let a = pointwise_pair u [ 2; 3 ] `Prefix `Suffix in
        let b = batch_table `Prefix [ 3; 2 ] in
        let%op y = a ++ "..b..| => |" + (u + b ++ "..b..| => |") in
        (u, y))
  in
  p "all-open draw with a conflicting third consumer still broadcasts"
    (shape_matches shape ~b:[] ~i:[ 4 ] ~o:[])

(* The peer fixes the count while the opposite batch markers still wait for closing. *)
let settled_counter ~all_rows_open ~peer_first source =
  Tensor.unsafe_reinitialize ();
  let bits ?output_dims () =
    let offsets = NTDSL.term ~fetch_op:Range_over_offsets ?output_dims () in
    TDSL.threefry4x32 ~spec:Operation.pin_counter_spec (TDSL.embed_self_id ()) offsets ()
  in
  let shared = match source with `Stated -> bits ~output_dims:[ 1 ] () | _ -> bits () in
  let peer () =
    let n = match source with `Fits -> 12 | `Double -> 9 | `Shared | `Stated | `Separate -> 4 in
    let u =
      TDSL.uint4x32_to_prec_uniform shared ~batch_dims:[ n ] ~input_dims:[] ~output_dims:[] ()
    in
    Ir.Tnode.update_prec u.Tensor.value
      (match source with `Double -> Ir.Ops.double | _ -> Ir.Ops.single);
    u
  in
  let waiter () =
    let b = match source with `Separate -> bits () | _ -> shared in
    if all_rows_open then TDSL.uint4x32_to_prec_uniform b ()
    else TDSL.uint4x32_to_prec_uniform b ~input_dims:[] ~output_dims:[] ()
  in
  let u, v =
    if peer_first then
      let u = peer () in
      (u, waiter ())
    else
      let v = waiter () in
      (peer (), v)
  in
  Ir.Tnode.update_prec v.Tensor.value Ir.Ops.single;
  let pair = pointwise_pair v [ 9 ] `Prefix `Suffix in
  let%op y = u ++ "..b..| => |" + (pair ++ "..b..| => |") in
  let ctx = Train.forward_once ~requests:(observe v) (context ()) y in
  let values = Context.get_values ctx v.Tensor.value in
  shape_matches v.Tensor.shape ~b:[ 9 ] ~o:[] ~i:[] && Array.length values = 9 && unique values = 9

let () =
  List.iter [ false; true ] ~f:(fun all_rows_open ->
      List.iter [ false; true ] ~f:(fun peer_first ->
          let name =
            Printf.sprintf "%s, peer %s"
              (if all_rows_open then "all open" else "batch only")
              (if peer_first then "first" else "last")
          in
          let run = settled_counter ~all_rows_open ~peer_first in
          Verdict.case name @@ fun () ->
          let refused source =
            match run source with exception Row.Shape_error (msg, _) -> Some msg | _ -> None
          in
          let check source blocks clause =
            let msg = refused source in
            let has substring = Option.exists msg ~f:(String.is_substring ~substring) in
            pf "%s: %s cannot serve nine cells" name blocks (has clause);
            pf "%s: names the shared %s, demand and remedies" name blocks
              (has "same blocks" && has "shared counter" && has blocks && has "9 cells (3 blocks)"
             && has "separate bits" && has "match the block counts" && has "same size and precision"
              )
          in
          check `Shared "1 block" "no total in 1..4 is a multiple of 9";
          (* Equal sizes alone do not suffice: nine doubles take five blocks. With all rows open an
             extra axis can fit them. *)
          if not all_rows_open then check `Double "5 blocks" "slack window failed";
          pf "%s: stated count keeps the range diagnostic" name
            (Option.exists (refused `Stated) ~f:(fun msg ->
                 String.is_prefix msg
                   ~prefix:"Total_elems range constraint: no total in 1..4 is a multiple of 9"
                 && not (String.is_substring msg ~substring:"same blocks")));
          pf "%s: separate bits fill nine distinct cells" name (run `Separate);
          pf "%s: three shared blocks fill nine distinct cells" name (run `Fits)))

let packed_bits ?output_dims () =
  let offsets = NTDSL.term ~fetch_op:Range_over_offsets ?output_dims () in
  TDSL.threefry4x32 ~spec:Operation.pin_counter_spec (TDSL.embed_self_id ()) offsets ()

let labeled_draw bits label ?batch_dims prec =
  let u =
    TDSL.uint4x32_to_prec_uniform bits ~label:[ label ] ?batch_dims ~input_dims:[] ~output_dims:[]
      ()
  in
  Ir.Tnode.update_prec u.Tensor.value prec;
  u

let draw_pair ~reverse first second =
  if reverse then
    let v = second () in
    (first (), v)
  else
    let u = first () in
    (u, second ())

let closed_counters ?stated ~separate ~reverse (n1, prec1) (n2, prec2) =
  Tensor.unsafe_reinitialize ();
  let shared = packed_bits ?output_dims:stated () in
  let second_bits = if separate then packed_bits () else shared in
  let u, v =
    draw_pair ~reverse
      (fun () -> labeled_draw shared "first_draw" ~batch_dims:[ n1 ] prec1)
      (fun () -> labeled_draw second_bits "second_draw" ~batch_dims:[ n2 ] prec2)
  in
  Shape.finish_inference ();
  [ dims u; dims v; dims shared; dims second_bits ]

let einsum_sized_draw ~reverse =
  Tensor.unsafe_reinitialize ();
  let bits = packed_bits () in
  let _, v =
    draw_pair ~reverse
      (fun () -> labeled_draw bits "first_draw" ~batch_dims:[ 4 ] Ir.Ops.single)
      (fun () -> labeled_draw bits "second_draw" Ir.Ops.single)
  in
  let table = batch_table `Suffix [ 9 ] in
  let%op _sized = v +* "a|; a| => |" table in
  Shape.finish_inference ()

let packed_total counter r origin : Row.constraint_ =
  let coeff = Utils.safe_lazy "four cells per block" (fun () -> 4) in
  let constr : Row.row_constraint =
    Total_elems
      {
        numerator = Strided_var { coeff; var = counter; denom = 1; round_up = true };
        divided_by = [];
        keep_axis = false;
      }
  in
  Rows_constr { r = One_row r; constr; origin }

let known_batch n : Row.t =
  {
    beg_dims = [];
    dims = [ Row.get_default_dim ~d:n () ];
    bcast = Broadcastable;
    prov = Row.empty_provenance;
  }

let draw_origin lhs_name : Row.constraint_origin =
  {
    lhs_name;
    lhs_kind = `Batch;
    rhs_name = "bits";
    rhs_kind = `Output;
    operation = Some Row.packed_draw_total_operation;
  }

(* Linked open draws sized at use did not reach this state in the ordinary programs tried. Give
   Stage 2 the mixed origins directly, with the peer first so a first-match lookup would misname the
   three-block demand. *)
let closed_with_ambiguous_origin ~reverse =
  Tensor.unsafe_reinitialize ();
  let counter = Row.get_var () in
  let first_origin = draw_origin "first_draw" in
  let first = packed_total counter (known_batch 4) [ first_origin ] in
  let second = packed_total counter (known_batch 9) [ first_origin; draw_origin "second_draw" ] in
  Row.solve_inequalities ~stage:Stage2
    (if reverse then [ second; first ] else [ first; second ])
    Row.empty_env

(* Give Stage 1 the row equality of an einsum operand. It closes the open batch and contributes the
   consumer's origin ahead of the packed total's own origin. *)
let batch_closed_by_consumer ~reverse =
  Tensor.unsafe_reinitialize ();
  let counter = Row.get_var () in
  let inferred = { (known_batch 9) with dims = []; bcast = Row_var (Row.get_row_var ()) } in
  let first = packed_total counter (known_batch 4) [ draw_origin "first_draw" ] in
  let second = packed_total counter inferred [ draw_origin "second_draw" ] in
  let consumer =
    Row.Row_eq
      {
        r1 = known_batch 9;
        r2 = inferred;
        origin =
          [
            {
              lhs_name = "a|; a| => |";
              lhs_kind = `Batch;
              rhs_name = "second_draw";
              rhs_kind = `Batch;
              operation = Some "Broadcast ARGUMENT 1";
            };
          ];
      }
  in
  let pending, env =
    Row.solve_inequalities ~stage:Stage1
      (if reverse then [ second; consumer; first ] else [ first; second; consumer ])
      Row.empty_env
  in
  Row.solve_inequalities ~stage:Stage2 pending env

let () =
  let refused f = match f () with exception Row.Shape_error (msg, _) -> Some msg | _ -> None in
  let single = Ir.Ops.single and double = Ir.Ops.double in
  let origin_cap = Utils.registered_int ~arg_name:"max_shape_error_origins" in
  let has msg substring = Option.exists msg ~f:(String.is_substring ~substring) in
  let unnamed_demand msg blocks =
    let suffix = " needs " ^ blocks ^ "." in
    has msg ("One draw" ^ suffix) || has msg ("The other draw" ^ suffix)
  in
  let demand ?(need_origin = 1) msg draw blocks =
    if need_origin <= origin_cap then has msg ("Draw " ^ draw ^ " needs " ^ blocks ^ ".")
    else unnamed_demand msg blocks && not (has msg draw)
  in
  List.iter [ false; true ] ~f:(fun reverse ->
      let name = if reverse then "second draw first" else "first draw first" in
      Verdict.case name @@ fun () ->
      let run = closed_counters ~reverse in
      let check ?(consumer = false) msg count1 count2 label =
        let has = has msg in
        pf "%s: %s are refused" name label (Option.is_some msg);
        pf "%s: %s identify both block demands and the remedies" name label
          (has "same blocks" && has "shared counter" && demand msg "first_draw" count1
          && demand ~need_origin:(if consumer then 2 else 1) msg "second_draw" count2
          && (not (has "Draw a|; a| => |"))
          && has "Use separate bits or match the block counts"
          && has "same size and precision")
      in
      let closed first second = refused (fun () -> run ~separate:false first second) in
      check (closed (4, single) (9, single)) "1 block" "3 blocks" "four and nine singles";
      check ~consumer:true
        (refused (fun () -> batch_closed_by_consumer ~reverse))
        "1 block" "3 blocks" "four singles and an einsum-sized draw";
      let ambiguous = refused (fun () -> closed_with_ambiguous_origin ~reverse) in
      pf "%s: ambiguous draw is unnamed and retains its three-block demand" name
        (unnamed_demand ambiguous "3 blocks"
        && (not (has ambiguous "Draw first_draw needs 3 blocks."))
        && not (has ambiguous "Draw second_draw needs 3 blocks."));
      pf "%s: the unambiguous one-block demand keeps its available name" name
        (demand ambiguous "first_draw" "1 block");
      let rendered =
        match einsum_sized_draw ~reverse with
        | exception Row.Shape_error (msg, trace) -> Some (Shape.error_to_string_hum msg trace)
        | () -> None
      in
      (* The trace can name tensors even when the header uses unnamed draws. *)
      let header =
        Option.map rendered ~f:(fun text ->
            match String.lsplit2 text ~on:'\n' with Some (header, _) -> header | None -> text)
      in
      check header "1 block" "3 blocks" "rendered einsum-sized draw and four singles";
      pf "%s: rendered draw error has no internal ids" name
        (Option.exists rendered ~f:(fun text ->
             not
               (String.foldi text ~init:false ~f:(fun i found ch ->
                    found
                    || (Char.equal ch '$' || Char.equal ch '#')
                       && i + 1 < String.length text
                       && Char.is_digit text.[i + 1]))));
      check (closed (9, single) (9, double)) "3 blocks" "5 blocks" "nine singles and nine doubles";
      pf "%s: nine and twelve singles share three blocks" name
        (List.equal (List.equal Int.equal)
           (run ~separate:false (9, single) (12, single))
           [ [ 9 ]; [ 12 ]; [ 3 ]; [ 3 ] ]);
      pf "%s: separate bits keep both stated draw sizes" name
        (List.equal (List.equal Int.equal)
           (run ~separate:true (4, single) (9, single))
           [ [ 4 ]; [ 9 ]; [ 1 ]; [ 3 ] ]);
      pf "%s: a stated block count keeps the range diagnostic" name
        (Option.equal String.equal
           (refused (fun () -> run ~stated:[ 1 ] ~separate:false (4, single) (9, single)))
           (Some "Total_elems range constraint: no total in 1..4 is a multiple of 9")));
  let mismatch =
    refused (fun () ->
        let counter = Row.get_var () in
        (* Both totals emit their witnesses before the ordinary equation independently fixes the
           counter at one block. The matching integer alone must not identify a draw. *)
        let ordinary =
          Row.Dim_eq { d1 = Var counter; d2 = Row.get_default_dim ~d:1 (); origin = [] }
        in
        Row.solve_inequalities ~stage:Stage2
          [
            packed_total counter (known_batch 4) [];
            packed_total counter (known_batch 9) [];
            ordinary;
          ]
          Row.empty_env)
  in
  p "an ordinary dimension equation keeps the mismatch diagnostic"
    (Option.equal String.equal mismatch (Some "solved dimensions for axis: mismatch"))
