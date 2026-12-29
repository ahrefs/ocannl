(* gh-ocannl-3158. Only the loop bounds grow. Model Stage's zero-fringe operands so a pad guard
   exercises the covering-iterator check. These schedules never run. *)
open Base
open Ll_test
open Verdict.Claims
module Sched = Ir.Schedule

let tensorize ~i ~j ~k ~zero_fringe opt llc =
  let op = Sched.Tensorize { i; j; k; lane = sym (); simd_width = 8; tile = None } in
  Sched.apply_classified [ op ]
    { opt with LL.llc; zero_fringe = Set.of_list (module Tn) zero_fringe }

(* One tile over the 2 x 3 x [depth] block. *)
let has_tile ?(depth = 4) = function
  | Error _ -> false
  | Ok opt ->
      count_stmt opt.LL.llc ~f:(function
        | LL.Tile_mma { m = 2; n = 3; k; _ } -> k = depth
        | _ -> false)
      = 1

let refused_as_uncovered = function
  | Error (Ir.Schedule_outcome.Illegal_schedule { detail; _ }) ->
      String.is_suffix detail ~suffix:"as a plain covering iterator"
  | _ -> false

let () =
  let node = node_factory ~first_id:3158000 ~dims:[| 2; 3 |] () in
  let a = node ~dims:[| 2; 4 |] "a" and b = node ~dims:[| 4; 3 |] "b" and d = node "d" in
  let i = sym () and j = sym () and k = sym () in
  let cell = [| iter i; iter j |] in
  let product = mul (get a [| iter i; iter k |]) (get b [| iter k; iter j |]) in
  let update = set d cell (add (get d cell) product) in
  let nest upto body =
    loop ~upto:(upto i 1) i (loop ~upto:(upto j 2) j (loop ~upto:(upto k 3) k body))
  in
  let small = nest (fun _ n -> n) update in
  let opt = optimize ~materialized:[ a; b; d ] ~name:"tensorize_widths" small in
  let apply = tensorize ~i ~j ~k ~zero_fringe:[ a; b ] opt in
  p "plain tile retains m, n and k" (has_tile (apply small));
  List.iter
    [ ("i", i); ("j", j); ("k", k) ]
    ~f:(fun (name, s) ->
      let oversized axis n = if Idx.equal_symbol axis s then Int.max_value else n in
      let padded = if_idx (lt (embed s) (ic 1)) update in
      p (name ^ " padded tile retains m, n and k") (has_tile (apply (nest (fun _ n -> n) padded)));
      let one_more axis n = if Idx.equal_symbol axis s then n + 1 else n in
      p
        (name ^ " padded width must fit the operand")
        (refused_as_uncovered (apply (nest one_more padded)));
      List.iter
        [ ("plain", update); ("padded", padded) ]
        ~f:(fun (kind, body) ->
          p
            (name ^ " " ^ kind ^ " refuses overflowing width")
            (match apply (nest oversized body) with
            | Error (Ir.Schedule_outcome.Illegal_schedule { detail; _ }) ->
                String.equal detail "Schedule.Tensorize: trip count exceeds the integer range"
            | _ -> false)))

(* gh-ocannl-3168. The padded operand is read at [4 * o + k], so whether its slots lie in the tile
   depends on the range of the enclosing loop [o]. At [o = 2^61] the product is [2^63], which wraps
   to zero in OCaml's 63-bit integers and reads as inside the tile. *)
let () =
  let node = node_factory ~first_id:3168000 ~dims:[| 2; 3 |] () in
  let a = node ~dims:[| 2; 8 |] "a" and b = node ~dims:[| 4; 3 |] "b" and d = node "d" in
  let o = sym () and i = sym () and j = sym () and k = sym () in
  let cell = [| iter i; iter j |] in
  let nest ?(coeff = 4) ?(offset = 0) ?(depth = 4) upto =
    let at = aff [ (coeff, o); (1, k) ] offset in
    let update =
      set d cell (add (get d cell) (mul (get a [| iter i; at |]) (get b [| iter k; iter j |])))
    in
    loop ~upto o (loop_n i 2 (loop_n j 3 (loop_n k depth (if_idx (lt (embed k) (ic 1)) update))))
  in
  let opt = optimize ~materialized:[ a; b; d ] ~name:"tensorize_coverage" (nest 1) in
  let apply = tensorize ~i ~j ~k ~zero_fringe:[ a; b ] opt in
  p "affine padded read inside the tile is accepted" (has_tile (apply (nest 1)));
  p "descending affine padded read inside the tile is accepted"
    (has_tile (apply (nest ~coeff:(-4) ~offset:4 1)));
  (* A dead loop's read executes nothing. Taking either loop below to run once would put its read
     past the tile. *)
  p "affine padded read under a dead loop is accepted" (has_tile (apply (nest ~offset:8 (-1))));
  p "affine padded read in a dead micro-loop is accepted"
    (has_tile ~depth:0 (apply (nest ~depth:0 2)));
  p "affine padded read one block past the tile is refused" (refused_as_uncovered (apply (nest 2)));
  p "affine padded read whose range wraps into the tile is refused"
    (refused_as_uncovered (apply (nest (1 lsl 61))))
