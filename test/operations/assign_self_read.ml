(* gh-ocannl-3246: a plain assignment has no snapshot. On the old lowering the cc loop produced [1 4
   7; 4 5 8; 7 8 9] for both transposes, and [1 1 7] for the middle row of the partial copy. Print
   the executed result if the check ever lets one through. *)
open Base
open Ocannl
open Ocannl.Operation.DSL_modules
open Verdict.Claims
module Idx = Ir.Indexing
module Asgns = Ir.Assignments
module Tn = Ir.Tnode

let matrix ?(b = []) label =
  NTDSL.term ~label:[ label ] ~batch_dims:b ~input_dims:[] ~output_dims:[ 3; 3 ] ()

let old = [| 1.; 2.; 3.; 4.; 5.; 6.; 7.; 8.; 9. |]
let other = Array.map old ~f:(fun x -> x +. 10.)

let run ?(bindings = Idx.Empty) ?(bind = []) name ~seed (target : Tensor.t) comp =
  let ctx =
    List.fold seed ~init:(Context.auto ()) ~f:(fun ctx ((m : Tensor.t), values) ->
        Context.set_values ctx m.value values)
  in
  let ctx, r =
    Context.compile ~name
      ~requests:[ (target.value, Tn.Materialize); (target.value, Tn.Observe) ]
      ctx comp bindings
  in
  List.iter bind ~f:(fun (sym, v) -> Idx.find_exn r.Context.bindings sym := v);
  Context.get_values (Context.run ctx r) target.value

let refuses label f =
  match f () with
  | exception Utils.User_error msg ->
      p label
        (String.is_substring msg ~substring:"=: may read a cell"
        && String.is_substring msg ~substring:"Assign to another tensor")
  | got ->
      Stdio.eprintf "%s ran: %s (not part of the golden)\n" label
        (String.concat_array ~sep:" " (Array.map got ~f:Float.to_string));
      p label false

let direct name statement =
  let m = matrix "m" in
  run name ~seed:[ (m, old) ] m (statement m)

let views name row statement =
  let i, b = Idx.get_static_symbol ~static_range:2 Idx.Empty in
  let j, bindings = Idx.get_static_symbol ~static_range:2 b in
  let parent = matrix ~b:[ 2 ] "parent" in
  let%op x = parent @| i in
  let%op y = parent @| j in
  let a = Train.forward x in
  let b = Train.forward y in
  run ~bindings
    ~bind:[ (i, 0); (j, row) ]
    name
    ~seed:[ (parent, Array.append old other) ]
    parent
    (Asgns.sequence [ a; b; statement x y ])

let () =
  Stdio.eprintf "backend: %s\n" (Context.backend_name (Context.auto ()));
  refuses "transpose" (fun () ->
      direct "assign_transpose" (fun m -> [%cd m =: id m ~logic:"ij => ji"]));
  refuses "transpose through two views" (fun () ->
      views "assign_views" 0 (fun x y -> [%cd x =: id y ~logic:"ij => ji"]));
  refuses "column into overlapping row" (fun () ->
      direct "assign_partial" (fun m -> [%cd m =: id m ~logic:"i0 => 1i"]));
  refuses "row reduced onto its diagonal cell" (fun () ->
      direct "assign_reduce" (fun m -> [%cd m =: id m ~logic:"ij => ii"]));
  refuses "a reduction revisits the same self-read" (fun () ->
      let m = matrix "m" and y = matrix "y" in
      run "assign_revisit" ~seed:[ (m, old); (y, other) ] m [%cd m =: m + y ~logic:"ij; ik => ij"]);
  refuses "swap concatenated segments" (fun () ->
      direct "assign_segments" (fun m ->
          let%cd comp = m =: id m ~logic:"a^b, i => b^a, i" [ "a" ] in
          Shape.set_dim a 1;
          comp));
  let src = matrix "src" and dst = matrix "dst" in
  let got =
    run "assign_other" ~seed:[ (src, old); (dst, other) ] dst [%cd dst =: id src ~logic:"ij => ji"]
  in
  let check label got want = p label (Array.equal Float.equal got want) in
  check "transpose into another tensor" got [| 1.; 4.; 7.; 2.; 5.; 8.; 3.; 6.; 9. |];
  check "disjoint rows"
    (direct "assign_rows" (fun m -> [%cd m =: id m ~logic:"0i => 1i"]))
    [| 1.; 2.; 3.; 1.; 2.; 3.; 7.; 8.; 9. |];
  let twice = Array.map ~f:(fun x -> x +. x) in
  check "pointwise update" (direct "assign_update" (fun m -> [%cd m =: m + m])) (twice old);
  check "pointwise update across concatenation blocks"
    (direct "assign_segment_update" (fun m ->
         let%cd comp = m =: m + m ~logic:"a^b, i; a^b, i => a^b, i" [ "a" ] in
         Shape.set_dim a 1;
         comp))
    (twice old);
  let update x y = [%cd x =: y + y] in
  check "pointwise through views of the same row" (views "assign_same" 0 update)
    (Array.append (twice old) other);
  check "pointwise through views of different rows"
    (views "assign_different" 1 update)
    (Array.append (twice other) other)
