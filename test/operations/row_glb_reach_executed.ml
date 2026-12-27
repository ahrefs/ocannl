(* gh-ocannl-2126: a row's lower bound travels the whole chain of bounds, pinned on executed
   programs. A tensor that resolves at its use sites (a draw, a parameter) takes the bound however
   many operation results stand between it and the use site, and however the chain branches; the
   results close after their arguments, to what those require. The row-level stores are
   test/einsum/test_row_glb_reach.ml.

   Each draw case prints the draw's shape and how many distinct values it holds against how many
   cells its use site has; each parameter case prints the parameters' shapes.

   What changed with gh-ocannl-2126: [(u + v) *. c] was refused ("Too many axes in an operand": the
   result closed empty while the draws under it took the bound), a draw with two consumers closed to
   one element, and a parameter behind a pointwise result of two parameters, or behind a pointwise
   result of two results, was refused as a hidden dimension.

   What changed with gh-ocannl-2180: a numeric literal has one size-1 output axis, so [u + 1] has an
   output axis of its own, and the draw, closing to its bound, took that very axis, which closes
   minimal as the result's does: the batch filled and the output repeated. The draw now takes axes
   of its own, bounded by the result's, so it fills like the draw beside a constant with no axes;
   with two consumers each one's axis stays related to the draw.

   What changed with gh-ocannl-2244: a draw behind a unary result, behind a pointwise result of the
   draw with itself, or under a compose, closed to one element (or lost its output axes) when the
   use site's axes were concrete: the draw waited at stage 6a and the result above it, closing at
   6b, closed it empty.

   What changed with gh-ocannl-2247: a draw read through an einsum spec ([u ++ "ab => ba"]) is
   solved to the spec's axes, minted for the operation's result, and they closed minimal: the draw
   was one value under [c[|5,3]]. A solved row now passes its mark to the axes it absorbs, so they
   resolve at their use sites as the draw does.

   What changed with gh-ocannl-2229: a fixed-index input's minimum above 1 closes before
   unconstrained results guess minimal. The concrete size then travels through the existing
   leaf-before-result stages, so both two-result and three-result chains fill the indexed axis.

   What changed with gh-ocannl-2318: that minimum did not reach a draw behind a pointwise result
   whose operand is a stretch or a reduction. The stretch closed to the result's open axis by role
   at stage 6a, and the inequality it held closed the waiting draw under it empty at stage 6b. The
   reduction's axis, a leaf axis of the reduced draw, guessed 1 at stage 5. A draw whose block
   counter is its own now takes such an axis by role, and a leaf axis below it waits for stage 7;
   [stretch u *. 2] is the minimal stretch case, [(u1 ++ "ab => a") *. v] the reduction case. With
   gh-ocannl-2370 draws sharing a counter take it too when they need the same number of blocks at
   their minima (9 and 12 cells); 8 and 12 still broadcast one block.

   With gh-ocannl-2257, the open result remainder in [relu u + (c[3] ++ "a => a...")] settles at
   stage 6a. Previously [relu] closed empty at stage 6b and the draw closed against it, giving one
   value for three cells. *)

open! Base
open Ocannl.Nn_blocks.DSL_modules
open Verdict.Claims
module Train = Ocannl.Train

let context () =
  let ctx = Context.auto () in
  Stdio.eprintf "(not part of the golden) backend: %s\n%!" (Context.backend_name ctx);
  ctx

let values n =
  Ir.Ndarray.init_array ~debug:"c" Ir.Ops.single ~dims:[| n |] ~padding:None ~f:(fun idx ->
      Float.of_int idx.(0))

let unique v = List.length (List.dedup_and_sort ~compare:Float.compare (Array.to_list v))
let cells t = Array.fold (Shape.to_dims t.Tensor.shape) ~init:1 ~f:( * )
let shape t = Shape.to_string_hum t.Tensor.shape

(* Each draw's shape and distinct values, and the use site's cells. [build] returns the draws, their
   use site, and the tensor to run. *)
let observe build =
  Tensor.unsafe_reinitialize ();
  let draws, use, root = build () in
  let requests =
    List.concat_map draws ~f:(fun u ->
        [ (u.Tensor.value, Ir.Tnode.Materialize); (u.Tensor.value, Observe) ])
  in
  let ctx = Train.forward_once ~requests (context ()) root in
  (List.map draws ~f:(fun u -> (shape u, unique (Context.get_values ctx u.Tensor.value))), cells use)

(* [want] is the shape every draw of the case closes to. A draw that fills holds a value per cell of
   its use site; one that repeats holds fewer. [~fills:None] makes no such claim: where the use site
   has one cell, filling it is [1 = 1] whatever the solver did. *)
let draws name ~want ~(fills : bool option) build =
  Verdict.case name @@ fun () ->
  let seen, total = observe build in
  Stdio.printf "%s\n" name;
  List.iter seen ~f:(fun (shape, n) ->
      Stdio.printf "  draw = %s, %d distinct values for %d cells\n" shape n total);
  p_all ~min:1
    (name ^ ": every draw closes to " ^ want)
    seen
    ~f:(fun (shape, _) -> String.equal shape want);
  match fills with
  | None -> ()
  | Some true ->
      p_all ~min:1 (name ^ ": every draw fills its use site") seen ~f:(fun (_, n) -> n = total)
  | Some false ->
      p_all ~min:1 (name ^ ": every draw repeats along its use site") seen ~f:(fun (_, n) ->
          n < total)

(* The parameters' shapes after the program ran. *)
let params name ~want build =
  Verdict.case name @@ fun () ->
  Tensor.unsafe_reinitialize ();
  let ps, root = build () in
  let (_ : Context.t) = Train.forward_once (context ()) root in
  let seen = List.map ps ~f:shape in
  Stdio.printf "%s\n  %s\n" name (String.concat ~sep:", " seen);
  pf_all2 "%s: the parameters take the shapes their use sites give" name (Array.of_list seen)
    (Array.of_list want) ~f:String.equal

let plus1 r =
  let%op r2 = r + !.1. in
  r2

let times2 r =
  let%op r2 = r *. !.2. in
  r2

let stretched r =
  let%op s = stretch r in
  s

let c53 () = NTDSL.reshape ~l:"c" ~b:[ 5 ] ~o:[ 3 ] (values 15) ()

(* An unbatched constant with output axes [o]: the use site's axes are concrete by the time the draw
   under a result closes. *)
let const o = NTDSL.reshape ~l:"c" ~b:[] ~o (values (List.fold o ~init:1 ~f:( * ))) ()

let () =
  draws "u *. c[5|3]" ~want:"5|3" ~fills:(Some true) (fun () ->
      let u = TDSL.uniform () () in
      let%op y = u *. c53 () in
      ([ u ], y, y));
  draws "stretch (stretch (stretch u)) *. c[5|3]" ~want:"5|3" ~fills:(Some true) (fun () ->
      let u = TDSL.uniform () () in
      let%op y = stretched (stretched (stretched u)) *. c53 () in
      ([ u ], y, y));
  (* A chain that branches: neither draw is the result's only argument. *)
  draws "(u + v) *. c[5|3], two draws" ~want:"5|3" ~fills:(Some true) (fun () ->
      let u = TDSL.uniform () () and v = TDSL.uniform () () in
      let%op y = (u + v) *. c53 () in
      ([ u; v ], y, y));
  (* A constant with no axes gives the result no axis of its own. *)
  draws "(u + z) *. c[5|3], z a constant with no axes" ~want:"5|3" ~fills:(Some true) (fun () ->
      let u = TDSL.uniform () () in
      let z = NTDSL.reshape ~l:"z" ~b:[] ~o:[] (values 1) () in
      let%op y = (u + z) *. c53 () in
      ([ u ], y, y));
  (* A literal has one size-1 output axis of its own, which the draw does not adopt. *)
  draws "(u + 1) *. c[5|3]" ~want:"5|3" ~fills:(Some true) (fun () ->
      let u = TDSL.uniform () () in
      let%op y = plus1 u *. c53 () in
      ([ u ], y, y));
  draws "((u + 1) + (u *. 2)) *. c[5|3], one draw with two consumers" ~want:"5|3" ~fills:(Some true)
    (fun () ->
      let u = TDSL.uniform () () in
      let%op y = (plus1 u + times2 u) *. c53 () in
      ([ u ], y, y));
  (* Unbatched: the draw's bound is the result's open row with one axis, no batch to fill. *)
  draws "(u + 1) *. c[16]" ~want:"16" ~fills:(Some true) (fun () ->
      let u = TDSL.uniform () () in
      let c = NTDSL.reshape ~l:"c" ~b:[] ~o:[ 16 ] (values 16) () in
      let%op y = plus1 u *. c in
      ([ u ], y, y));
  (* Control: nothing sizes the draw, so it closes minimal with the literal's axis (an axis of its
     own would have been sized by the packed draw's block, 4). *)
  draws "u + 1, nothing sizing u" ~want:"1" ~fills:None (fun () ->
      let u = TDSL.uniform () () in
      let y = plus1 u in
      ([ u ], y, y));
  (* gh-ocannl-1961's executed shape: the use site's bound arrives at the final stage, through a
     fixed index, and a chain of two operation results stands between it and the draw. *)
  draws "(u *. 2) *. 2, then a fixed index, batch 4" ~want:"4|4" ~fills:(Some true) (fun () ->
      let u = TDSL.uniform () ~batch_dims:[ 4 ] () in
      let m = times2 (times2 u) in
      let%op y = m ++ "...|3 => ...|0" in
      ([ u ], m, y));
  draws "((u *. 2) *. 2) *. 2, then a fixed index, batch 4" ~want:"4|4" ~fills:(Some true)
    (fun () ->
      let u = TDSL.uniform () ~batch_dims:[ 4 ] () in
      let m = times2 (times2 (times2 u)) in
      let%op y = m ++ "...|3 => ...|0" in
      ([ u ], m, y));
  draws "u *. 2, then a fixed index, batch 4" ~want:"4|4" ~fills:(Some true) (fun () ->
      let u = TDSL.uniform () ~batch_dims:[ 4 ] () in
      let m = times2 u in
      let%op y = m ++ "...|3 => ...|0" in
      ([ u ], m, y));
  (* gh-ocannl-2318: the fixed index's minimum behind a pointwise result whose operand is a stretch
     or a reduction. A stretch between the draw and the pointwise result closed to the result's axis
     by role at stage 6a, and the draw under it closed empty at stage 6b; a reduction's axis under
     it, a leaf axis of the draw, guessed 1 at stage 5. Both drew one value for 4 cells. *)
  draws "stretch u *. 2, then a fixed index" ~want:"4" ~fills:(Some true) (fun () ->
      let u = TDSL.uniform () () in
      let%op m = stretch u *. !.2. in
      let%op y = m ++ "...|3 => ...|0" in
      ([ u ], m, y));
  draws "(stretch u + u) ++ \"...|3 => ...|0\"" ~want:"4" ~fills:(Some true) (fun () ->
      let u = TDSL.uniform () () in
      let%op m = stretch u + u in
      let%op y = m ++ "...|3 => ...|0" in
      ([ u ], m, y));
  draws "(stretch u + stretch (stretch u)) ++ \"...|3 => ...|0\"" ~want:"4" ~fills:(Some true)
    (fun () ->
      let u = TDSL.uniform () () in
      let%op m = stretch u + stretched (stretched u) in
      let%op y = m ++ "...|3 => ...|0" in
      ([ u ], m, y));
  draws "((u1 ++ \"ab => a\") *. v) ++ \"...|3 => ...|0\", the reduced draw" ~want:"4,1"
    ~fills:(Some true) (fun () ->
      let u1 = TDSL.uniform1 () () and v = TDSL.uniform () () in
      let%op m = (u1 ++ "ab => a") *. v in
      let%op y = m ++ "...|3 => ...|0" in
      ([ u1 ], m, y));
  draws "(((u1 ++ \"ab => a\") *. v) *. 2) ++ \"...|3 => ...|0\", the reduced draw" ~want:"4,1"
    ~fills:(Some true) (fun () ->
      let u1 = TDSL.uniform1 () () and v = TDSL.uniform () () in
      let%op r = (u1 ++ "ab => a") *. v in
      let m = times2 r in
      let%op y = m ++ "...|3 => ...|0" in
      ([ u1 ], m, y));
  (* gh-ocannl-2247: a draw read through an einsum spec is solved to the spec's axes; they take the
     draw's role and fill the use site. *)
  draws "(u ++ \"ab => ba\") *. c[|5,3]" ~want:"3,5" ~fills:(Some true) (fun () ->
      let u = TDSL.uniform () () in
      let c = NTDSL.reshape ~l:"c" ~b:[] ~o:[ 5; 3 ] (values 15) () in
      let%op y = (u ++ "ab => ba") *. c in
      ([ u ], y, y));
  draws "(u ++ \"ab => a\") *. c[5|3]" ~want:"5|3,1" ~fills:(Some true) (fun () ->
      let u = TDSL.uniform () () in
      let%op y = (u ++ "ab => a") *. c53 () in
      ([ u ], y, y));
  (* Keeping both window axes makes the stride-two windows tile the draw, so the pointwise use site
     requires one distinct draw value per cell. *)
  draws "(u +* \"2*o<+k; k => o,k\" [1;2]) *. c[|3,2]" ~want:"6" ~fills:(Some true) (fun () ->
      let u = TDSL.uniform () () in
      let c = const [ 3; 2 ] in
      let%op y = (u +* "2*o<+k; k => o,k" [ 1; 2 ]) *. c in
      ([ u ], y, y));
  (* The identity gives the draw a named axis before the window binds it to an affine axis. *)
  draws "((u ++ \"i => i\") +* \"2*o<+k; k => o,k\" [1;2]) *. c[|3,2]" ~want:"6" ~fills:(Some true)
    (fun () ->
      let u = TDSL.uniform () () in
      let c = const [ 3; 2 ] in
      let%op v = u ++ "i => i" in
      let%op y = (v +* "2*o<+k; k => o,k" [ 1; 2 ]) *. c in
      ([ u ], y, y))

(* gh-ocannl-2244: a draw whose use site's axes are concrete, behind a result: a unary result, one
   draw as both operands of a pointwise result, a compose result. The use site's bound reached the
   draw, but the draw, waiting on the open tail of that bound, was still open when the result above
   it closed, and the result closing empty closed the draw empty with it. *)
let () =
  draws "relu u *. c[|2,5]" ~want:"2,5" ~fills:(Some true) (fun () ->
      let u = TDSL.uniform () () in
      let c = const [ 2; 5 ] in
      let%op y = relu u *. c in
      ([ u ], y, y));
  draws "c[|2,5] + relu u" ~want:"2,5" ~fills:(Some true) (fun () ->
      let u = TDSL.uniform () () in
      let c = const [ 2; 5 ] in
      let%op y = c + relu u in
      ([ u ], y, y));
  draws "relu (relu u) *. c[|2,5]" ~want:"2,5" ~fills:(Some true) (fun () ->
      let u = TDSL.uniform () () in
      let c = const [ 2; 5 ] in
      let%op y = relu (relu u) *. c in
      ([ u ], y, y));
  draws "(u *. u) + c[|2]" ~want:"2" ~fills:(Some true) (fun () ->
      let u = TDSL.uniform () () in
      let c = const [ 2 ] in
      let%op y = (u *. u) + c in
      ([ u ], y, y));
  draws "(u + u) + c[|2]" ~want:"2" ~fills:(Some true) (fun () ->
      let u = TDSL.uniform () () in
      let c = const [ 2 ] in
      let%op y = u + u + c in
      ([ u ], y, y));
  (* The compose's draw takes its input axis from the contraction and its output axes from the outer
     use site: the whole shape is claimed, and the draw fills it. *)
  draws "(c[|3,2] *. v) *. (u * c[|5]), the compose's draw" ~want:"5->3,2" ~fills:(Some true)
    (fun () ->
      let u = TDSL.uniform () () and v = TDSL.uniform () () in
      let c32 = const [ 3; 2 ] and c5 = const [ 5 ] in
      let%op y = c32 *. v *. (u * c5) in
      ([ u ], u, y))

let () =
  (* The bias-like [1;2] sizes both parameters' outputs through the pointwise result of the two. *)
  params "[1;2] + (({w} + {v}) * [3;4;5])" ~want:[ "3->2"; "3->2" ] (fun () ->
      let%op y = [ 1; 2 ] + (({ w = uniform1 () } + { v = uniform1 () }) * [ 3; 4; 5 ]) in
      ([ w; v ], y));
  (* Through two unary results and a pointwise result of two results. *)
  params "[1;2] + relu (relu (({w} * [3;4;5]) *. ({v} * [6;7])))" ~want:[ "3->2"; "2->2" ]
    (fun () ->
      let%op h = { w = uniform1 () } * [ 3; 4; 5 ] *. ({ v = uniform1 () } * [ 6; 7 ]) in
      let%op y = [ 1; 2 ] + relu (relu h) in
      ([ w; v ], y))

(* gh-ocannl-2225: these formerly refused or repeated over an unbatched use site. Both leaf
   constructors and both creation orders already fill after gh-ocannl-2244/2247/2229. Build the
   whole noise expression before or after the leaf, so its intermediate rows change age too. Only
   the draws' values are claimed: nested log is undefined on these uniform draws. *)
let () =
  let programs =
    [
      ( "scaled log",
        fun () ->
          let u = TDSL.uniform () () in
          let%op n = 2. *. log u in
          ([ u ], n) );
      ( "box muller",
        fun () ->
          let u = TDSL.uniform () () and v = TDSL.uniform () () in
          let%op n = -2. *. log (1. + (2. *. u)) *. cos v in
          ([ u; v ], n) );
      ( "sum",
        fun () ->
          let u = TDSL.uniform () () and v = TDSL.uniform () () in
          let%op n = u + v in
          ([ u; v ], n) );
      ( "nested log",
        fun () ->
          let u = TDSL.uniform () () in
          let%op n = log (log u) in
          ([ u ], n) );
    ]
  in
  List.iter [ false; true ] ~f:(fun reshape ->
      List.iter [ false; true ] ~f:(fun leaf_first ->
          List.iter programs ~f:(fun (program, make_noise) ->
              let name =
                Printf.sprintf "%s, %s, %s" program
                  (if reshape then "reshape" else "term_init")
                  (if leaf_first then "leaf first" else "draws first")
              in
              draws name ~want:"16" ~fills:(Some true) (fun () ->
                  let make_leaf () =
                    let ones = Array.create ~len:16 1. in
                    if reshape then
                      NTDSL.reshape ~l:"x" ~b:[] ~o:[ 16 ]
                        (Ir.Ndarray.init_array ~debug:"x" Ir.Ops.single ~dims:[| 16 |] ~padding:None
                           ~f:(fun _ -> 1.))
                        ()
                    else Tensor.term_init ones ()
                  in
                  let used, noise, x =
                    if leaf_first then
                      let x = make_leaf () in
                      let used, noise = make_noise () in
                      (used, noise, x)
                    else
                      let used, noise = make_noise () in
                      let x = make_leaf () in
                      (used, noise, x)
                  in
                  let%op y = x *. noise in
                  (used, y, y)))))

(* gh-ocannl-2224: reducing the second consumer keeps its axis separate from the concrete bound.
   Without that reduction the final pointwise result sizes both consumers alike. *)
let () =
  draws "(u *. c[|3]) + reduce (u + 1), mixed separate bounds" ~want:"3" ~fills:(Some true)
    (fun () ->
      let u = TDSL.uniform () () in
      let c = const [ 3 ] in
      let%op r = plus1 u ++ "a => 0" in
      let%op y = (u *. c) + r in
      ([ u ], y, y));
  draws "reduce (u + 1) + (u *. c[|3]), mixed separate bounds reversed" ~want:"3" ~fills:(Some true)
    (fun () ->
      let u = TDSL.uniform () () in
      let c = const [ 3 ] in
      let%op r = plus1 u ++ "a => 0" in
      let%op y = r + (u *. c) in
      ([ u ], y, y))

(* The varying constant would make the sum vary even with a scalar draw. Check the materialized draw
   against the use site's cells. *)
let () =
  draws "relu u + (c[3] ++ \"a => a...\")" ~want:"3" ~fills:(Some true) (fun () ->
      let u = TDSL.uniform () () in
      let c = const [ 3 ] in
      let%op y = relu u + (c ++ "a => a...") in
      ([ u ], y, y));
  draws "(c[3] ++ \"a => a...\") + relu u" ~want:"3" ~fills:(Some true) (fun () ->
      let u = TDSL.uniform () () in
      let c = const [ 3 ] in
      let%op y = c ++ "a => a..." + relu u in
      ([ u ], y, y));
  draws "relu u + (c[2,5] ++ \"ab => ab...\")" ~want:"2,5" ~fills:(Some true) (fun () ->
      let u = TDSL.uniform () () in
      let c = const [ 2; 5 ] in
      let%op y = relu u + (c ++ "ab => ab...") in
      ([ u ], y, y))

let dims t = Array.to_list (Shape.to_dims t.Tensor.shape)

(* The draw holds a finite value in each of its [n] cells, none repeated. *)
let distinct_label n = Printf.sprintf "the %d-cell draw holds a distinct value in every cell" n

let distinct_cell label ctx (draw, n) =
  let seen = Hash_set.create (module Float) in
  p_all ~min:n label
    (Array.to_list (Context.get_values ctx draw.Tensor.value))
    ~f:(fun value ->
      let fresh = Float.is_finite value && not (Hash_set.mem seen value) in
      Hash_set.add seen value;
      fresh)

let distinct_cells ctx draws =
  List.iter draws ~f:(fun ((_, n) as draw) -> distinct_cell (distinct_label n) ctx draw)

(* Eight cells require two blocks and twelve require three. With one shared counter the conversions
   each close to a scalar and repeat its value across their respective use sites. *)
let () =
  Verdict.case "draws sharing a packed counter" @@ fun () ->
  Tensor.unsafe_reinitialize ();
  let offsets = NTDSL.term ~fetch_op:Range_over_offsets () in
  let bits =
    TDSL.threefry4x32 ~spec:"..p..|..q..->..r..; ..b.. => ..b.." (TDSL.embed_self_id ()) offsets ()
  in
  let u = TDSL.uint4x32_to_prec_uniform bits () in
  let v = TDSL.uint4x32_to_prec_uniform bits () in
  let c8 = const [ 8 ] and c12 = const [ 12 ] in
  let%op y = relu u + (c8 ++ "a => a...") in
  let%op z = relu v + (c12 ++ "a => a...") in
  p_all ~min:5 "both uses can broadcast a one-block draw when their block counts would differ"
    [ (bits, [ 1 ]); (u, []); (v, []); (y, [ 8 ]); (z, [ 12 ]) ]
    ~f:(fun (t, want) -> List.equal Int.equal (Array.to_list (Shape.to_dims t.Tensor.shape)) want)

(* Nine and twelve cells both need three blocks. Read the draws themselves: the constants would make
   even a broadcast scalar look like a draw that filled its use site. *)
let () =
  Verdict.case "draws sharing a three-block counter" @@ fun () ->
  Tensor.unsafe_reinitialize ();
  let offsets = NTDSL.term ~fetch_op:Range_over_offsets () in
  let bits =
    TDSL.threefry4x32 ~spec:"..p..|..q..->..r..; ..b.. => ..b.." (TDSL.embed_self_id ()) offsets ()
  in
  let u = TDSL.uint4x32_to_prec_uniform bits () in
  let v = TDSL.uint4x32_to_prec_uniform bits () in
  let c9 = const [ 9 ] and c12 = const [ 12 ] in
  let%op y = relu u + (c9 ++ "a => a...") in
  let%op z = relu v + (c12 ++ "a => a...") in
  (* Sequence the roots without adding a tensor operation that would constrain their shapes. *)
  let forward y =
    let y_code = Train.forward y in
    Ir.Assignments.sequence [ y_code; Train.forward z ]
  in
  let ctx =
    Train.run_once
      ~requests:
        [
          (u.Tensor.value, Materialize);
          (u.Tensor.value, Observe);
          (v.Tensor.value, Materialize);
          (v.Tensor.value, Observe);
        ]
      ~f:forward (context ()) y
  in
  p_all ~min:3 "the shared bits and both draws take their full shapes"
    [ (bits, [ 3 ]); (u, [ 9 ]); (v, [ 12 ]) ]
    ~f:(fun (t, want) -> List.equal Int.equal (dims t) want);
  distinct_cells ctx [ (u, 9); (v, 12) ]

(* gh-ocannl-2370: the agreeing-block rules compute each draw's demand with its own coefficient. A
   block holds four single-precision cells and two double-precision ones, so 9 single and 6 double
   cells both need three blocks of the same bits; one coefficient for both would see 3 and 2 (or 5
   and 3) blocks and keep the ordinary closing order. [uses u v] builds the two use sites, sized by
   constants (gh-ocannl-2319's remainders) or by fixed-index minima (the role arm). The roots are
   sequenced without a tensor operation that would constrain their shapes. Metal has no f64, so each
   case is a leg; its labels name the case, as a skip's record is keyed by its label. *)
let lane_width_pair name uses =
  Verdict.case name @@ fun () ->
  let ctx = context () in
  let leg =
    Verdict.leg ~when_:(Context.codegen_capabilities ctx).supports_f64
      ~on:(Context.backend_name ctx) ()
  in
  let run =
    lazy
      (Tensor.unsafe_reinitialize ();
       let offsets = NTDSL.term ~fetch_op:Range_over_offsets () in
       let bits =
         TDSL.threefry4x32 ~spec:"..p..|..q..->..r..; ..b.. => ..b.." (TDSL.embed_self_id ())
           offsets ()
       in
       let u = TDSL.uint4x32_to_prec_uniform bits () in
       let v = TDSL.uint4x32_to_prec_uniform bits () in
       Ir.Tnode.update_prec u.Tensor.value Ir.Ops.single;
       Ir.Tnode.update_prec v.Tensor.value Ir.Ops.double;
       let y, z = uses u v in
       let forward y =
         let y_code = Train.forward y in
         Ir.Assignments.sequence [ y_code; Train.forward z ]
       in
       ( Train.run_once
           ~requests:
             [
               (u.Tensor.value, Materialize);
               (u.Tensor.value, Observe);
               (v.Tensor.value, Materialize);
               (v.Tensor.value, Observe);
             ]
           ~f:forward ctx y,
         bits,
         u,
         v ))
  in
  in_legf ~leg "%s: the draws keep their lane widths" name (fun label ->
      let _, _, u, v = Lazy.force run in
      p_all ~min:2 label
        [ (u, Ir.Ops.single); (v, Ir.Ops.double) ]
        ~f:(fun (t, prec) -> Ir.Ops.equal_prec (Lazy.force t.Tensor.value.storage_prec) prec));
  in_legf ~leg "%s: the shared bits and both draws take their full shapes" name (fun label ->
      let _, bits, u, v = Lazy.force run in
      p_all ~min:3 label
        [ (bits, [ 3 ]); (u, [ 9 ]); (v, [ 6 ]) ]
        ~f:(fun (t, want) -> List.equal Int.equal (dims t) want));
  List.iter
    [ (9, fun (_, _, u, _) -> u); (6, fun (_, _, _, v) -> v) ]
    ~f:(fun (n, pick) ->
      in_legf ~leg "%s: %s" name (distinct_label n) (fun label ->
          let ((ran, _, _, _) as run) = Lazy.force run in
          distinct_cell label ran (pick run, n)))

let () =
  lane_width_pair "three blocks at two lane widths, sized by constants" (fun u v ->
      let c9 = const [ 9 ] and c6 = const [ 6 ] in
      let%op y = relu u + (c9 ++ "a => a...") in
      let%op z = relu v + (c6 ++ "a => a...") in
      (y, z));
  lane_width_pair "three blocks at two lane widths, sized by fixed-index minima" (fun u v ->
      let%op mu = stretch u *. !.2. in
      let%op mv = stretch v *. !.2. in
      let%op y = mu ++ "...|8 => ...|0" in
      let%op z = mv ++ "...|5 => ...|0" in
      (y, z))

module Row = Ocannl.Row

(* A concrete lower bound can restrict the counter while leaving it unsolved at Stage6a. Solving the
   same store without that bound witnesses that both remainders are eligible. *)
let shared_remainders_after_stage6a ~one_block_bound =
  Tensor.unsafe_reinitialize ();
  let prov = Row.provenance ~sh_id:2319 ~kind:`Output in
  let fresh () = Row.get_row_for_var prov (Row.get_row_var ()) in
  let counter = Row.get_var () in
  let origin = [] in
  let coeff = Utils.safe_lazy "shared counter block" (fun () -> 4) in
  let fixture n =
    let draw = fresh () and tail = fresh () and operand = fresh () in
    (match draw.bcast with Row_var v -> Row.add_resolve_at_use v | Broadcastable -> assert false);
    let glb = { tail with beg_dims = [ Row.get_default_dim ~d:n () ] } in
    ( tail,
      [
        Row.Shape_row (draw, origin);
        Row.Row_ineq { res = tail; opnd = operand; origin };
        Row.Row_ineq { res = glb; opnd = draw; origin };
        Row.Rows_constr
          {
            r = One_row draw;
            constr =
              Total_elems
                {
                  numerator = Strided_var { coeff; var = counter; denom = 1; round_up = true };
                  divided_by = [];
                  keep_axis = false;
                };
            origin;
          };
      ] )
  in
  let t9, c9 = fixture 9 and t12, c12 = fixture 12 in
  let constraints =
    if one_block_bound then
      let one = Row.get_default_dim ~d:1 () in
      Row.Dim_ineq { res = one; opnd = Var counter; from_ = Sexp.Atom "one block"; origin }
      :: (c9 @ c12)
    else c9 @ c12
  in
  let _, env =
    List.fold [ Row.Stage1; Stage2; Stage3; Stage4; Stage5; Stage6a ]
      ~init:(constraints, Row.empty_env) ~f:(fun (cs, env) stage ->
        Row.solve_inequalities ~stage cs env)
  in
  List.map [ t9; t12 ] ~f:(fun tail -> Row.is_broadcastable (Row.subst_row env tail).bcast)

let () =
  Verdict.case "agreeing draws with a free counter" (fun () ->
      p_all ~min:2 "both remainders close when the counter can take three blocks"
        (shared_remainders_after_stage6a ~one_block_bound:false)
        ~f:Fn.id);
  Verdict.case "agreeing draws with a bound on their counter" (fun () ->
      p_none ~min:2 "both remainders stay open when the counter's bound requires one block"
        (shared_remainders_after_stage6a ~one_block_bound:true)
        ~f:Fn.id)

(* gh-ocannl-2318, gh-ocannl-2370: a shared counter whose use sites' sizes arrive as fixed-index
   minima behind a stretch under a pointwise result instead of as constants. Before gh-ocannl-2370 a
   minimum sized only a draw whose counter was its own, so both draws kept the ordinary closing
   order and broadcast one block. A minimum now sizes the draws when every draw on the counter needs
   the same number of blocks at its minima: 9 and 12 cells (indices 8 and 11) both need three, and
   both draws fill. 8 and 12 cells need two and three blocks. No counter serves both at their
   minima: a round-up total over [k] blocks of 4 holds [4k - 3] to [4k] cells, so three blocks
   cannot hold 8 cells and two cannot hold 12. Filling them would mean growing the 8-cell result
   past its minimum, which a fixed index does not ask for, so that pair keeps the ordinary closing
   order and repeats one block: printed (into the golden), not claimed, so a later fix that fills it
   is a re-promotion, not a red. Taken by both, the block counts 2 and 3 conflicted and the store
   was refused, so the claim for that pair is the acceptance and the results' minima. *)
let minima_pair ~ia ~ib =
  Tensor.unsafe_reinitialize ();
  let offsets = NTDSL.term ~fetch_op:Range_over_offsets () in
  let bits =
    TDSL.threefry4x32 ~spec:"..p..|..q..->..r..; ..b.. => ..b.." (TDSL.embed_self_id ()) offsets ()
  in
  let u = TDSL.uint4x32_to_prec_uniform bits () in
  let v = TDSL.uint4x32_to_prec_uniform bits () in
  let%op mu = stretch u *. !.2. in
  let%op mv = stretch v *. !.2. in
  let y = TDSL.einsum1 (Printf.sprintf "...|%d => ...|0" ia) mu () in
  let z = TDSL.einsum1 (Printf.sprintf "...|%d => ...|0" ib) mv () in
  let%op root = y + z in
  let ctx =
    Train.forward_once
      ~requests:
        [
          (u.Tensor.value, Materialize);
          (u.Tensor.value, Observe);
          (v.Tensor.value, Materialize);
          (v.Tensor.value, Observe);
        ]
      (context ()) root
  in
  Stdio.printf "shared counter, fixed-index minima %d and %d: bits %s, u %s, v %s, mu %s, mv %s\n"
    (ia + 1) (ib + 1) (shape bits) (shape u) (shape v) (shape mu) (shape mv);
  (ctx, bits, u, v, mu, mv)

let () =
  Verdict.case "draws sharing a three-block counter, sized by fixed-index minima" @@ fun () ->
  let ctx, bits, u, v, mu, mv = minima_pair ~ia:8 ~ib:11 in
  p_all ~min:5 "the shared bits, both draws and both results take the minima's shapes"
    [ (bits, [ 3 ]); (u, [ 9 ]); (v, [ 12 ]); (mu, [ 9 ]); (mv, [ 12 ]) ]
    ~f:(fun (t, want) -> List.equal Int.equal (dims t) want);
  List.iter
    [ (u, 9); (v, 12) ]
    ~f:(fun ((_, n) as draw) ->
      distinct_cell ("sized by fixed-index minima, " ^ distinct_label n) ctx draw)

let () =
  Verdict.case "draws sharing a packed counter, sized by disagreeing fixed-index minima"
  @@ fun () ->
  let _ctx, _bits, _u, _v, mu, mv = minima_pair ~ia:7 ~ib:11 in
  p_all ~min:2 "accepted, and the pointwise results take the fixed indices' minima"
    [ (mu, [ 8 ]); (mv, [ 12 ]) ]
    ~f:(fun (t, want) -> List.equal Int.equal (dims t) want)

(* gh-ocannl-2224: the late-tail boundary is staged deliberately: ordinary program constraints
   register before closing. The GLB has a leading axis over a tail held open through Stage6a; supply
   the tail equation at Stage6b. Concrete axes already work through generic elimination, but an
   unmarked variable bounded by 3 waited until stage 7 and closed to 1. The packed role arm must
   retry after stage 6a. No natural program reaching this exact late-tail path was found; the staged
   solver claims pin it and the configured draws are execution smoke checks. *)
let late_tail_dims ?(variable_axis = false) () =
  let prov = Row.provenance ~sh_id:2224 ~kind:`Output in
  let fresh () = Row.get_row_for_var prov (Row.get_row_var ()) in
  let draw = fresh () and tail = fresh () in
  let v = match draw.bcast with Row_var v -> v | Broadcastable -> assert false in
  Row.add_resolve_at_use v;
  let concrete = Row.get_default_dim ~d:3 () in
  let axis = if variable_axis then Row.Var (Row.get_var ()) else concrete in
  let glb = { tail with beg_dims = [ axis ] } in
  let fixture = if variable_axis then "late-tail variable fixture" else "late-tail fixture" in
  let counter = Row.get_var () in
  let origin = [] in
  let constraints =
    (if variable_axis then
       [
         Row.Dim_ineq { res = concrete; opnd = axis; from_ = Sexp.Atom "late-tail"; origin };
         Row.Shape_row ({ glb with bcast = Broadcastable }, origin);
       ]
     else [])
    @ [
        Row.Shape_row (draw, origin);
        Row.Row_ineq { res = glb; opnd = draw; origin };
        Row.Rows_constr
          {
            r = One_row draw;
            constr =
              Total_elems
                {
                  numerator =
                    Strided_var
                      {
                        coeff = Utils.safe_lazy "late-tail block" (fun () -> 4);
                        var = counter;
                        denom = 1;
                        round_up = true;
                      };
                  divided_by = [];
                  keep_axis = false;
                };
            origin;
          };
      ]
  in
  let pending, env =
    List.fold [ Row.Stage1; Stage2; Stage3; Stage4; Stage5; Stage6a ]
      ~init:(constraints, Row.empty_env) ~f:(fun (cs, env) stage ->
        Row.solve_inequalities ~stage cs env)
  in
  p
    (fixture ^ ": the packed draw is open after Stage6a")
    (match (Row.subst_row env draw).bcast with Row_var _ -> true | Broadcastable -> false);
  let empty = { tail with bcast = Broadcastable } in
  let pending, env =
    Row.solve_inequalities ~stage:Stage6b
      (Row.Row_eq { r1 = tail; r2 = empty; origin } :: pending)
      env
  in
  let solved = Row.subst_row env draw in
  p
    (fixture ^ ": the closed GLB is retained at Stage6b")
    (Row.is_broadcastable solved.bcast
    && List.equal Int.equal
         (List.map (solved.beg_dims @ solved.dims) ~f:(function Row.Dim { d; _ } -> d | _ -> 0))
         [ 3 ]);
  p
    (fixture ^ ": three cells use one counter block")
    (Option.equal Int.equal (Row.get_dim_val env counter) (Some 1));
  let pending, env = Row.solve_inequalities ~stage:Stage7 pending env in
  Shape.refuse_unsolved ~where:"late packed draw tail" pending;
  let solved = Row.subst_row env draw in
  List.map (solved.beg_dims @ solved.dims) ~f:(fun d ->
      match d with Row.Dim { d; _ } -> d | _ -> failwith "late-tail dimension unresolved")

let () =
  draws "packed draw using late-tail fixture dimensions (smoke)" ~want:"3" ~fills:(Some true)
    (fun () ->
      let dims = late_tail_dims () in
      let u = TDSL.uniform () ~output_dims:dims () in
      let c = const [ 3 ] in
      let%op y = u *. c in
      ([ u ], y, y))

let () =
  draws "packed draw using bounded-variable late-tail fixture dimensions (smoke)" ~want:"3"
    ~fills:(Some true) (fun () ->
      let dims = late_tail_dims ~variable_axis:true () in
      let u = TDSL.uniform () ~output_dims:dims () in
      let c = const [ 3 ] in
      ([ u ], c, u))
