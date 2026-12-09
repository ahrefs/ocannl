open Base

type t = { rm : int; rn : int; lanes : int } [@@deriving sexp, compare, equal]

let to_string { rm; rn; lanes } = Printf.sprintf "rm%d rn%d lanes%d" rm rn lanes
let width { rn; lanes; _ } = rn * lanes
let live_registers { rm; rn; _ } = (rm * rn) + rm + rn
let resident_floor { rm; rn; _ } = (rm * rn) + min rm rn + 1

let simd_lane_ladder ~vector_bytes ~elt_bytes =
  if elt_bytes <= 0 || vector_bytes < 8 then []
  else
    let floor_bytes = min vector_bytes 32 in
    let rec ladder bytes =
      let lanes = bytes / elt_bytes in
      let rest = if bytes / 2 >= floor_bytes then ladder (bytes / 2) else [] in
      if lanes >= 2 then lanes :: rest else rest
    in
    ladder vector_bytes

let rm_cap = 4

(* The largest [rn] whose [rm_cap]-row pass keeps every operand resident on [vector_registers]
   registers: 6 on 32 (NEON, AVX-512), 3 on 16 (AVX2, SSE). Counted by [resident_floor], not by the
   model's [live_registers]: the 4 x 6 tile's 34 "live" registers would not fit 32, but no
   allocation needs them -- 24 accumulators, the 4 A splats and one B row streamed at a time are 29
   (gh-ocannl-1285). *)
let rn_cap ~vector_registers =
  (* Solved in closed form rather than walked up from zero, so the cost does not grow with the
     count: up to [rn = rm] the floor is [(rm + 1) * rn + 1], past it [rm * rn + rm + 1]. *)
  let rm = rm_cap in
  if vector_registers < 1 then 0
  else if resident_floor { rm; rn = rm; lanes = 1 } <= vector_registers then
    (vector_registers - rm - 1) / rm
  else Int.max 0 ((vector_registers - 1) / (rm + 1))

let budget ~vector_registers =
  live_registers { rm = rm_cap; rn = rn_cap ~vector_registers; lanes = 1 }

(* The widths the register file renders, narrowed to those the column extent can fill. *)
let ladder_for ~vector_bytes ~elt_bytes ~n =
  simd_lane_ladder ~vector_bytes ~elt_bytes |> List.filter ~f:(fun lanes -> n >= lanes)

let default_rm ~m = min rm_cap m

(* The largest [rn] the seeding budget admits beside [rm] rows: [rm * rn + rm + rn <= budget]. Used
   by [alternatives] and [rm_twin]; [check] enforces the physical [resident_floor] instead, so
   requests can name tiles the file holds without pushing the row-major [rm_twin] into a spill. *)
let rn_budget_cap ~vector_registers ~rm = (budget ~vector_registers - rm) / (rm + 1)

type coverage = { m_full : int; n_full : int; tail_widths : int list }

let coverage ~m ~n t =
  let m_full = m - (m % t.rm) and n_full = n - (n % width t) in
  let n_tail = n - n_full in
  let tail_widths =
    List.init ((n_tail + t.lanes - 1) / t.lanes) ~f:(fun c -> min t.lanes (n_tail - (c * t.lanes)))
  in
  { m_full; n_full; tail_widths }

(* Per unit of m*k, in vector-issue slots: one fused FMA per vector column, plus the B row loads
   (1/rm of one per FMA) and the A splats (1/rn). The columns the width does not cover are a
   narrower tile of [tail_widths] vector columns (gh-ocannl-620) -- whole issues at less A-reuse,
   the last of them possibly partial -- never scalar code, so there is no fitted constant to carry.

   Summed over the site, that is [ceil(n / lanes) * (1 + 1/rm)] for the vector columns -- the same
   count whatever [rn] is, the tail's partial vector being a whole issue -- plus one A splat per row
   per PASS, i.e. [ceil(n / (rn * lanes))] once divided by the [rm] rows: the full passes, and the
   tail pass if there is one. Scaled by [rm] it is an integer, and it is computed as one: in floats
   the [1/rn] and [1/rm] terms of two candidates the model prices EQUALLY differ in their last bits,
   which decided such ties by rounding rather than by the documented tie-break -- at rm = 3 or 1 (m
   < 4), on 16- and 64-byte files, the tail-bearing [rn] beat the tail-free one it tied
   (gh-ocannl-947). Every candidate [default] ranks shares [rm], so the scaling ranks the same.

   There is no C-tile term. A pass loads and stores its accumulators once per k block: twice rm*rn
   vector moves for a full pass. But the column tail's grid has only its own tail_widths columns, so
   summed over a row band the moves are twice rm*ceil(n/lanes), whatever [rn] is. Counted at its
   rendered width, the traffic cannot rank columns at one width, at any k (gh-ocannl-1099;
   docs/research/gh-1099-register-tile-c-traffic.md). *)
let cost ~n ~rm ~lanes ~rn =
  let ceil_div a b = (a + b - 1) / b in
  (ceil_div n lanes * (rm + 1)) + (rm * ceil_div n (rn * lanes))

let default ~(file : Vector_file.t) ~elt_bytes ~m ~n =
  let { Vector_file.bytes = vector_bytes; registers = vector_registers } = file in
  if m < 1 || n < 1 then None
  else
    let rm = default_rm ~m in
    let candidates =
      List.concat_map (ladder_for ~vector_bytes ~elt_bytes ~n) ~f:(fun lanes ->
          let cap = min (rn_cap ~vector_registers) (n / lanes) in
          List.range 1 (cap + 1) |> List.map ~f:(fun rn -> { rm; rn; lanes }))
    in
    let tail_free t = List.is_empty (coverage ~m ~n t).tail_widths in
    List.min_elt candidates ~compare:(fun t1 t2 ->
        (* Ties go to the wider vector (more work per issue), then to the tail-free tile (one tile
           body rather than two), then to the smaller tile. At one width an equal price is an equal
           pass count, and no two tail-free tiles share one ([passes * rn * lanes = n]), so the last
           key only ever ranks tiles that BOTH carry a column tail: two tile bodies each, the same A
           splats, and the same C-tile traffic (the tail's accumulators are its own narrower grid,
           gh-ocannl-1099). What still differs is the register pressure -- [live_registers] grows
           with [rn] -- so the smaller tile, whose passes are the most even split of the vector
           columns, is the one the model can justify. The larger-tile key it replaced claimed an
           A-reuse the price shows is not there, and lost the measured case (AVX2 n = 28, 4x2 over
           4x3 in 10/10 serial pairs; gh-ocannl-1180). *)
        match
          Int.compare
            (cost ~n ~rm ~lanes:t1.lanes ~rn:t1.rn)
            (cost ~n ~rm ~lanes:t2.lanes ~rn:t2.rn)
        with
        | 0 -> (
            match Int.compare t2.lanes t1.lanes with
            | 0 -> (
                match Bool.compare (tail_free t2) (tail_free t1) with
                | 0 -> Int.compare t1.rn t2.rn
                | c -> c)
            | c -> c)
        | c -> c)

(* Every file the renderer accepts at all is at least 8 bytes wide (the [vector_bytes < 8] decline),
   and a file contains every narrower one down to it: each halving of the width. *)
let renderable_lanes ~vector_bytes ~elt_bytes =
  let rec widths bytes = if bytes < 8 then [] else bytes :: widths (bytes / 2) in
  List.concat_map (widths vector_bytes) ~f:(fun bytes ->
      simd_lane_ladder ~vector_bytes:bytes ~elt_bytes)
  |> List.dedup_and_sort ~compare:(fun a b -> Int.compare b a)

let check ~(file : Vector_file.t) ~elt_bytes ~m ~n t =
  let { Vector_file.bytes = vector_bytes; registers = vector_registers } = file in
  let renderable = renderable_lanes ~vector_bytes ~elt_bytes in
  if t.rm < 1 || t.rn < 1 || t.lanes < 1 then
    Error (Printf.sprintf "degenerate geometry %s" (to_string t))
  else if not (List.mem renderable t.lanes ~equal:Int.equal) then
    Error
      (Printf.sprintf
         "lanes=%d is not a width a %d-byte vector file renders at %d-byte elements (%s)" t.lanes
         vector_bytes elt_bytes
         (String.concat ~sep:"/" (List.map renderable ~f:Int.to_string)))
  else if n < t.lanes then
    Error (Printf.sprintf "n = %d below the vector width (lanes = %d)" n t.lanes)
  else if rn_cap ~vector_registers < 1 then
    Error
      (Printf.sprintf "a %d-register vector file holds no %d-row register tile" vector_registers
         rm_cap)
  else if t.rm > m then Error (Printf.sprintf "rm=%d exceeds the row extent m=%d" t.rm m)
  else if width t > n then
    Error (Printf.sprintf "width rn*lanes=%d exceeds the column extent n=%d" (width t) n)
  else
    (* Compare [resident_floor t <= vector_registers] without multiplying [rm * rn] first, so an
       oversized request cannot wrap a machine int past the check. *)
    let avail = vector_registers - min t.rm t.rn - 1 in
    if avail < 1 || t.rm > avail / t.rn then
      if t.rm <= Int.max_value / t.rn && t.rm * t.rn <= Int.max_value - min t.rm t.rn - 1 then
        Error
          (Printf.sprintf
             "%d resident registers (rm*rn + min(rm, rn) + 1) exceed the %d-register vector file"
             (resident_floor t) vector_registers)
      else
        Error
          (Printf.sprintf
             "resident registers of %s (rm*rn + min(rm, rn) + 1) exceed the %d-register vector file"
             (to_string t) vector_registers)
    else Ok ()

let alternatives ~(file : Vector_file.t) ~elt_bytes ~m ~n =
  let { Vector_file.bytes = vector_bytes; registers = vector_registers } = file in
  match (default ~file ~elt_bytes ~m ~n, ladder_for ~vector_bytes ~elt_bytes ~n) with
  | None, _ | _, [] -> []
  | Some dflt, lanes :: _ ->
      let rm = default_rm ~m in
      let cap = min (rn_budget_cap ~vector_registers ~rm) (n / lanes) in
      (* Among tail-free widths the model's ranking is exact -- equal issue counts, strictly more
         A-reuse at the larger [rn] -- so only the largest is worth a timing; the smaller ones are
         dominated on its own terms. What it cannot see is how a tail-bearing default's second tile
         really costs, which is what that one twin measures. *)
      let tail_free =
        List.range 2 (cap + 1) |> List.filter ~f:(fun rn -> n % (rn * lanes) = 0) |> List.last
      in
      (* The budget cap joins only when its column tail is at most one vector: a fatter tail is a
         narrower second tile whose lower A-reuse the model already prices, and seeding the cap on
         every leaf doubled the CPU tensorized seed count for candidates the tuner rejects. gh-614's
         n = 512 AVX2 site (rn = 3, a one-vector tail) stays in. *)
      let budget_cap =
        if
          cap >= 2
          && (not (Option.equal Int.equal tail_free (Some cap)))
          && n % (cap * lanes) <= lanes
        then Some cap
        else None
      in
      (* The other side of a tie [default] broke: the largest tile it ranked at the same price as a
         tail-bearing default. The model prices no difference there -- the default took the smaller
         tile on register pressure alone (gh-ocannl-1180) -- so a timing decides, and the
         larger-tile pick the tie rule replaced stays reachable. At four rows it is the budget cap
         whatever its tail. *)
      let tied_larger =
        if dflt.lanes <> lanes || n % width dflt = 0 then None
        else
          List.range (dflt.rn + 1) (min (rn_cap ~vector_registers) (n / lanes) + 1)
          |> List.filter ~f:(fun rn -> cost ~n ~rm ~lanes ~rn = cost ~n ~rm ~lanes ~rn:dflt.rn)
          |> List.last
      in
      let rns =
        List.fold
          (List.filter_opt [ tail_free; budget_cap; tied_larger ])
          ~init:[]
          ~f:(fun acc rn -> if List.mem acc rn ~equal:Int.equal then acc else acc @ [ rn ])
      in
      List.map rns ~f:(fun rn -> { rm; rn; lanes })
      |> List.filter ~f:(fun t -> not (equal t dflt))
      |> List.filter ~f:(fun t -> Result.is_ok (check ~file ~elt_bytes ~m ~n t))

(* Two rows, at the default's width, with every vector column the budget affords beside them: the
   least register pressure and the most A-reuse a two-row tile has, which is the question a timing
   answers and the model cannot (at rm = 2 each B vector is reloaded twice as often, so the model
   ranks it below the four-row default everywhere). *)
let rm_twin ~(file : Vector_file.t) ~elt_bytes ~m ~n =
  let vector_registers = file.registers in
  match default ~file ~elt_bytes ~m ~n with
  | Some dflt when dflt.rm = rm_cap ->
      let rm = 2 in
      let rn = min (rn_budget_cap ~vector_registers ~rm) (n / dflt.lanes) in
      let t = { rm; rn; lanes = dflt.lanes } in
      (* Distinct from the default and from every alternative by construction: those all take the
         default's four rows. *)
      if rn >= 1 && Result.is_ok (check ~file ~elt_bytes ~m ~n t) then Some t else None
  | _ -> None
