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
let check_writer (r : Tropical_routes.t) =
  let writes =
    A.fold_leaves r.update.asgns ~init:[] ~f:(fun writes -> function
      | Accum_op { lhs; projections; _ } when N.equal lhs r.gate -> Lazy.force projections :: writes
      | _ -> writes)
  in
  match writes with
  | [ proj ] ->
      let loops = I.iterator_sizes proj in
      let assigned =
        Array.to_list
          (Array.map2_exn proj.lhs_dims proj.project_lhs ~f:(fun d -> function
            | I.Iterator s when Map.find_exn loops s = d -> s
            | _ -> failwith "expected a direct loop per gate dimension"))
      in
      p_empty "the mask writer has static extents" ~over:assigned proj.extent_syms;
      p "one writer per compact mask cell"
        (Array.length proj.components = Map.length loops
        && List.length (I.all_iterators proj) = Map.length loops
        && List.equal I.equal_symbol (List.sort assigned ~compare:I.compare_symbol) (Map.keys loops)
        )
  | _ -> failwith "expected a single compact gate assignment"

type arm = Stored of Tropical_routes.route | Recompute

let run arm name =
  let route = match arm with Stored route -> route | Recompute -> Tropical_routes.Compact in
  Verdict.case name @@ fun () ->
  Tensor.unsafe_reinitialize ();
  let r = Tropical_routes.build route ~name ~rows ~cols ~repeats ~taps ~x ~z ~dy in
  let gate =
    match arm with
    | Stored _ -> [ (r.gate, N.Materialize); (r.gate, N.Observe) ]
    | Recompute -> [ (r.gate, N.Require_virtual) ]
  in
  let requests =
    gate
    @ List.concat_map [ r.dx; r.dz; r.output ] ~f:(fun n -> [ (n, N.Materialize); (n, N.Observe) ])
  in
  let ctx = Train.run_once ~requests ~f:(fun _ -> r.update) (Context.auto ()) r.loss in
  let get = Context.get_values ctx in
  let output, bits, dx, dz = oracle () in
  exact (name ^ " rounded maxima") (get r.output) output;
  exact (name ^ " left gradient") (get r.dx) dx;
  exact (name ^ " right gradient") (get r.dz) dz;
  let plc = Context.placements ctx in
  p_all (name ^ " binary32 results and mask") [ r.output; r.dx; r.dz; r.gate ] ~f:(fun n ->
      Ir.Ops.equal_prec (Lazy.force n.storage_prec) Ir.Ops.single);
  (match arm with
  | Recompute ->
      (* Placement only applies to the final comparison. Its input sums may still materialize. *)
      p "recompute leaves no saved mask"
        (N.Placements.known_virtual plc r.gate && not (Context.mem ctx r.gate))
  | Stored route -> (
      let cells =
        match route with Product -> Array.length dy * taps | Compact -> Array.length bits
      in
      let gate = get r.gate in
      p
        (name ^ " expected binary32 mask allocation")
        (N.equal_decision (N.Placements.seal_node plc r.gate) N.On_device
        && Context.mem ctx r.gate
        && Array.length gate = cells
        && N.size_in_bytes_peek r.gate = 4 * cells);
      match route with
      | Product -> ()
      | Compact ->
          check_writer r;
          exact "all compact mask cells match rounding before comparison" gate bits;
          p "the second tap loses at 0 and ties at 2^24"
            (Float.equal gate.(1) 0. && Float.equal gate.(taps + 1) 1.)));
  Context.release ctx

let () =
  run (Stored Product) "gr_full";
  run (Stored Compact) "gr_compact";
  run Recompute "gr_recompute"
