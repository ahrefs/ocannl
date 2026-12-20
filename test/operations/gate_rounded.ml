(* gh-ocannl-2977. In y[i,j,r] = max_k (x[i,k] + z[j]), replicas have identical projections on both
   inputs. Columns do not, even though z[j] is constant across k. *)

open Base
open Ocannl
open Ocannl.Nn_blocks.DSL_modules
open Verdict.Claims
module N = Ir.Tnode
module A = Ir.Assignments
module I = Ir.Indexing

let rows = 2
let cols = 2
let repeats = 3
let taps = 3
let x = [| 1.; 0.; -4.; 0.; 4.; 4. |]
let z = [| 0.; 16777216. |]
let dy = Array.init (rows * cols * repeats) ~f:(fun n -> Float.of_int (1 lsl n))
let exact label got expected = p_close label got expected ~tol:(fun _ -> 0.)

(* Independent of generated projections. Round each sum before comparing, so 1 + 2^24 ties with 0 +
   2^24. Distinct powers of two expose missing, duplicated or misdirected contributions, and all
   cotangent sums are exact binary32. *)
let oracle () =
  let round a = Int32.float_of_bits (Int32.bits_of_float a) in
  let dx = Array.create ~len:(rows * taps) 0. and dz = Array.create ~len:cols 0. in
  let bits = Array.create ~len:(rows * cols * taps) 0. in
  let output =
    Array.mapi dy ~f:(fun n weight ->
        let pair = n / repeats in
        let i = pair / cols and j = pair % cols in
        let scores = Array.init taps ~f:(fun k -> round (x.((i * taps) + k) +. z.(j))) in
        let best = Array.fold scores ~init:Float.neg_infinity ~f:Float.max in
        Array.iteri scores ~f:(fun k s ->
            if Float.equal best s then (
              bits.((pair * taps) + k) <- 1.;
              let a = (i * taps) + k in
              dx.(a) <- dx.(a) +. weight;
              dz.(j) <- dz.(j) +. weight));
        best)
  in
  (output, bits, dx, dz)

(* Inspect the actual write domain. One assignment alone would still allow multiple writes from an
   unnecessary replica loop. For these non-singleton axes the destination must permute the full list
   of loops with matching extents. *)
let single_writer (r : Tropical_routes.t) =
  let writes =
    A.fold_leaves r.update.asgns ~init:[] ~f:(fun writes -> function
      | Accum_op { lhs; projections; _ } when N.equal lhs r.gate -> Lazy.force projections :: writes
      | _ -> writes)
  in
  match writes with
  | [ p ] ->
      let loops = I.iterator_sizes p in
      let assigned =
        Array.to_list
          (Array.map2_exn p.lhs_dims p.project_lhs ~f:(fun d -> function
            | I.Iterator s when Map.find_exn loops s = d -> s
            | _ -> failwith "expected a direct loop per gate dimension"))
      in
      List.is_empty p.extent_syms
      && List.equal I.equal_symbol (List.sort assigned ~compare:I.compare_symbol) (Map.keys loops)
  | _ -> false

let run route name =
  Verdict.case name @@ fun () ->
  Tensor.unsafe_reinitialize ();
  let r = Tropical_routes.build route ~name ~rows ~cols ~repeats ~taps ~x ~z ~dy in
  List.iter [ r.gate; r.dx; r.dz; r.output ] ~f:(fun n ->
      N.set_observable n;
      Train.set_materialized n);
  let ctx = Train.run_once ~f:(fun _ -> r.update) (Context.auto ()) r.loss in
  let get = Context.get_values ctx in
  let output, bits, dx, dz = oracle () in
  exact (name ^ " rounded maxima") (get r.output) output;
  exact (name ^ " left gradient") (get r.dx) dx;
  exact (name ^ " right gradient") (get r.dz) dz;
  let cells = match route with Product -> Array.length dy * taps | Compact -> Array.length bits in
  let gate = get r.gate in
  p
    (name ^ " expected binary32 mask allocation")
    (N.Placements.is_materialized_peek (Context.placements ctx) r.gate
    && Array.length gate = cells
    && N.size_in_bytes_peek r.gate = 4 * cells);
  (match route with
  | Product -> ()
  | Compact ->
      p "one writer per compact mask cell" (single_writer r);
      exact "all compact mask cells match rounding before comparison" gate bits;
      p "the second tap loses at 0 and ties at 2^24"
        (Float.equal gate.(1) 0. && Float.equal gate.(taps + 1) 1.));
  Context.release ctx

let () =
  run Product "gr_full";
  run Compact "gr_compact"
