(* gh-ocannl-2980. Finite experiment corresponding to lean/observations. The fixtures supply stable
   site names in Set.debug, distinct unaliased buffers, unchanged arithmetic and the same iteration
   order within a site. The test checks read sources under these assumptions. No backend code
   runs. *)

open Base
open Ocannl.Operation.DSL_modules
open Ll_test
open Verdict.Claims
module F = Ir.Low_level.Access_fold

type cell = (string * int) * int
type site = Zero | Assign of string | Output
type access = Write | Read of int
type event = { cell : cell; site : site; occurrence : int; access : access }

exception Unsupported

let require condition = if not condition then raise Unsupported

let cell (tn : Tn.t) i =
  require (Option.is_none (Tn.slice_of tn));
  match Ir.Tnode.dims_array tn with
  | [| n |] when 0 <= i && i < n -> ((Test_utils.Node_lookup.namespace tn, tn.id), i)
  | _ -> raise Unsupported

let index env = function
  | Idx.Iterator s -> ( match Map.find env s with Some i -> i | None -> raise Unsupported)
  | Idx.Fixed_idx i -> i
  | _ -> raise Unsupported

let address env tn idcs =
  if Idx.Index_vec.length idcs = 1 then cell tn (index env (Idx.Index_vec.get idcs 0))
  else raise Unsupported

(* Repeat the body, rather than repeating each access separately. Re-enter Access_fold at each trip
   with a fresh iterator binding. Snapshot integer coordinates from each Set or Get. *)
let extract code =
  let counts = Hashtbl.Poly.create () in
  let next site =
    let n = Option.value (Hashtbl.find counts site) ~default:0 in
    Hashtbl.set counts ~key:site ~data:(n + 1);
    n
  in
  let rec visit env rev code =
    let statement _ rev stmt =
      match LL.classify_statement stmt with
      | Benign -> F.Prune rev
      | Structural -> (
          match stmt with
          | Seq _ -> Continue rev
          | For_loop { index; from_; to_; axis = Serial; body } ->
              let events = ref rev in
              for i = from_ to to_ do
                events := visit (Map.set env ~key:index ~data:i) !events body
              done;
              Prune !events
          | _ -> raise Unsupported)
      | Zero_write tn ->
          let occurrence = next Zero in
          let events =
            List.init (Tn.num_elems tn) ~f:(fun i ->
                { cell = cell tn i; site = Zero; occurrence; access = Write })
          in
          Prune (List.rev_append events rev)
      | Indexed_write (tn, idcs) -> (
          match stmt with
          | Set { llsc; debug; _ } ->
              require (not (String.is_empty debug));
              let site = Assign debug in
              let occurrence = next site in
              let scalar _ (n, events) = function
                | LL.Get (source, at) ->
                    let e = { cell = address env source at; site; occurrence; access = Read n } in
                    F.Prune (n + 1, e :: events)
                | Binop (Ops.Add, _, _) | Constant _ -> Continue (n, events)
                | Embed_index idx ->
                    ignore (index env idx : int);
                    Continue (n, events)
                | _ -> raise Unsupported
              in
              let _, events =
                F.fold_scalar ~policy:F.structural
                  ~hooks:{ (F.hooks ()) with scalar }
                  ~init:(0, rev) llsc
              in
              Prune ({ cell = address env tn idcs; site; occurrence; access = Write } :: events)
          | _ -> raise Unsupported)
      | Dynamic_write _ | Cooperative_write _ | Local_write | Local_decl | Guard | Scan
      | Sync_effect | Opaque_effect ->
          raise Unsupported
    in
    F.fold ~policy:F.structural ~hooks:{ (F.hooks ()) with statement } ~init:rev code
  in
  try Some (List.rev (visit (Map.empty (module Idx.Symbol)) [] code)) with Unsupported -> None

let writes e = match e.access with Write -> true | Read _ -> false
let same a b = Poly.equal a.cell b.cell

let source trace read =
  List.take_while trace ~f:(fun e -> not (Poly.equal e read))
  |> List.rev
  |> List.find ~f:(fun e -> writes e && same e read)

type result = Changed_events | Unordered | Wrong_source of event | Accept

(* Reference.sourceAt and Checker.checkRead. Include final readback as an extra read. Requiring
   equal per-cell writer identities is stronger than checking whether a single interpretation
   happens to give equal numbers. *)
let check ~reference ~initial ~before events =
  let all = List.for_all events in
  let rec forward = function
    | [] -> true
    | e :: rest ->
        (not (before e e))
        && List.for_all rest ~f:(fun x -> not (Poly.equal e x || before x e))
        && forward rest
  in
  let valid_read r =
    match source reference r with
    | None ->
        List.mem initial r.cell ~equal:Poly.equal
        && all ~f:(fun w -> (not (writes w && same w r)) || before r w)
    | Some s ->
        before s r
        && all ~f:(fun w ->
            (not (writes w && same w r)) || Poly.equal w s || before w s || before r w)
  in
  if
    List.length reference <> List.length events
    || (not (List.for_all reference ~f:(List.mem events ~equal:Poly.equal)))
    || List.contains_dup reference ~compare:Poly.compare
  then Changed_events
  else if
    not
      (forward events
      && all ~f:(fun a ->
          all ~f:(fun b ->
              Poly.equal a b
              || (not (same a b && (writes a || writes b)))
              || before a b || before b a)))
  then Unordered
  else
    match List.find events ~f:(fun r -> not (writes r || valid_read r)) with
    | Some r -> Wrong_source r
    | None -> Accept

let serial ?(initial = []) ~reference events =
  let pos e = fst (Option.value_exn (List.findi events ~f:(fun _ x -> Poly.equal x e))) in
  check ~reference ~initial ~before:(fun a b -> pos a < pos b) events

let trace code = Option.value_exn (extract code)

let readback tn =
  List.init (Tn.num_elems tn) ~f:(fun i ->
      { cell = cell tn i; site = Output; occurrence = i; access = Read 0 })

let run ?(seed = []) out code =
  let memory = interp_memory seed in
  interpret memory code;
  Hashtbl.find_exn memory out

let node = node_factory ~first_id:298000 ~dims:[| 2 |] ()
let at site tn i = set ~debug:site tn [| i |]
let equal = Array.equal Float.equal

let relocation ~whole =
  let d = node "d" and out = node "out" in
  let x = sym () and t = sym () in
  let tail i = at "tail" out (iter i) (add (get d [| iter i |]) (c 10.)) in
  let clear = if whole then zero d else at "clear" d (iter x) (c 0.) in
  let body = seq clear (at "produce" d (iter x) (tick x)) in
  let original = seq (loop_n x 2 body) (loop_n t 2 (tail t)) in
  let moved = loop_n x 2 (seq body (tail x)) in
  let reference = trace original @ readback out and events = trace moved @ readback out in
  let result = serial ~reference events in
  if whole then (
    p "the second zero replaces the first producer before the reference tail"
      (match result with
      | Wrong_source ({ site = Assign "tail"; occurrence = 0; access = Read 0; _ } as r) -> (
          Poly.equal r.cell (cell d 0)
          &&
          match (source reference r, source events r) with
          | ( Some { site = Zero; occurrence = 1; _ },
              Some { site = Assign "produce"; occurrence = 0; _ } ) ->
              true
          | _ -> false)
      | _ -> false);
    p "whole clear changes the interpreted tail from [10,12] to [11,12] after motion"
      (equal (run out original) [| 10.; 12. |] && equal (run out moved) [| 11.; 12. |]))
  else (
    p "clearing only the current cell permits the same relocation"
      (Poly.equal result Accept && List.length events = 10);
    p "both current-cell tails interpret to [11,12]"
      (equal (run out original) [| 11.; 12. |] && equal (run out moved) [| 11.; 12. |]))

let holes () =
  let d = node "partial" and out = node ~dims:[| 1 |] "sample" in
  let sample i =
    seq (at "fill" d (fixed 0) (c 7.)) (at "sample" out (fixed 0) (get d [| fixed i |]))
  in
  let covered = sample 0 and hole = sample 1 in
  let judge ~initial code =
    let events = trace code in
    serial ~initial ~reference:events events
  in
  p "a read that avoids the hole needs no initial coverage"
    (Poly.equal (judge ~initial:[] covered) Accept && equal (run out covered) [| 7. |]);
  p "a read of the hole needs that exact initial cell"
    ((match judge ~initial:[ cell d 0 ] hole with
       | Wrong_source r -> Poly.equal r.cell (cell d 1)
       | _ -> false)
    &&
      try
        ignore (run out hole : float array);
        false
      with Interp_fault _ -> true);
  p "initial coverage at the hole supplies the observed value"
    (Poly.equal (judge ~initial:[ cell d 1 ] hole) Accept
    && equal (run ~seed:[ (d, [| 2.; 9. |]) ] out hole) [| 9. |]);
  p "unsupported guards and out-of-range reads cannot certify a trace"
    (Option.is_none (extract (if_ (c 1.) covered)) && Option.is_none (extract (sample 2)))

(* Two programs can be legal individually while their correspondence differs. After gh-ocannl-2923
   stage a, Get holds an immutable Index_vec.t so mutating the caller's array no longer alters the
   validated candidate; a fresh candidate built from the mutated array is still individually legal
   while failing the correspondence check against the original reference. *)
let mutation () =
  let d = node "source" and out = node ~dims:[| 1 |] "result" in
  let sample idx =
    seq
      (at "first" d (fixed 0) (c 11.))
      (seq (at "second" d (fixed 1) (c 22.)) (at "sample" out (fixed 0) (get d idx)))
  in
  let raw = sample [| fixed 0 |] and idx = [| fixed 0 |] in
  let candidate =
    optimize_scoped
      ~requests:[ (d, Materialize); (out, Materialize) ]
      ~name:"obs_mutation" ~raw (sample idx)
  in
  let legal cand = Result.is_ok (Ir.Schedule.Validated.check ~facts:(cc_legality_facts ()) cand) in
  let reference = trace raw in
  let snapshot = trace candidate.llc in
  p "the original legal candidate reads the first cell"
    (legal candidate
    && Poly.equal (serial ~reference snapshot) Accept
    && equal (run out candidate.llc) [| 11. |]);
  idx.(0) <- fixed 1;
  p "mutating the caller's Get array leaves the validated candidate unchanged"
    (legal candidate
    && Poly.equal (serial ~reference (trace candidate.llc)) Accept
    && equal (run out candidate.llc) [| 11. |]);
  let changed =
    optimize_scoped
      ~requests:[ (d, Materialize); (out, Materialize) ]
      ~name:"obs_changed" ~raw (sample idx)
  in
  p "a second legal candidate reading the other cell fails the correspondence check"
    (legal changed
    && Poly.equal (serial ~reference snapshot) Accept
    && Poly.equal (serial ~reference (trace changed.llc)) Changed_events
    && equal (run out changed.llc) [| 22. |])

let final_read () =
  let d = node ~dims:[| 1 |] "last" in
  let first = at "first" d (fixed 0) (c 2.) and last = at "last" d (fixed 0) (c 5.) in
  let original = seq first last and moved = seq last first in
  let reference = trace original and events = trace moved in
  p "two serial stores agree on all internal reads vacuously"
    (Poly.equal (serial ~reference events) Accept);
  let observe = readback d in
  p "the final readback exposes the changed last writer"
    ((match serial ~reference:(reference @ observe) (events @ observe) with
       | Wrong_source { site = Output; _ } -> true
       | _ -> false)
    && equal (run d original) [| 5. |]
    && equal (run d moved) [| 2. |]);
  p "a missing or duplicated access fails the permutation check"
    (Poly.equal (serial ~reference (trace first)) Changed_events
    && Poly.equal (serial ~reference (trace (seq first first))) Changed_events)

(* gh-ocannl-963. Two pre-expanded lanes in one workgroup. Each non-barrier statement touches at
   most one shared cell. The terminal writes go to lane-private outputs, so interleaving whole
   statements suffices. The IR has no space mask. Supply the backend visibility for each
   rendezvous. *)
let lane_events ~visible lane code =
  let rec go n epoch = function
    | [] ->
        require (n = List.length visible);
        []
    | LL.Workgroup_barrier :: rest ->
        require (n < List.length visible);
        go (n + 1) (if List.nth_exn visible n then epoch + 1 else epoch) rest
    | stmt :: rest -> List.map (trace stmt) ~f:(fun e -> (e, (lane, epoch))) @ go n epoch rest
  in
  go 0 0 code

let concurrent ~visible ~reference a b =
  let lanes = lane_events ~visible 0 a @ lane_events ~visible 1 b in
  let events = List.map lanes ~f:fst in
  let where e = List.Assoc.find_exn lanes ~equal:Poly.equal e in
  let pos e = fst (Option.value_exn (List.findi events ~f:(fun _ x -> Poly.equal x e))) in
  let before x y =
    let i, m = where x and j, n = where y in
    m < n || (i = j && pos x < pos y)
  in
  (* One legal interleaving for the acyclicity witness. *)
  let order =
    List.stable_sort events ~compare:(fun x y -> Int.compare (snd (where x)) (snd (where y)))
  in
  check ~reference ~initial:[] ~before order

(* Independently step either lane. A covering barrier waits for the peer. An uncovered barrier
   contributes no visibility edge for the device buffer. *)
let rec covered visible = function
  | [] ->
      require (List.is_empty visible);
      []
  | LL.Workgroup_barrier :: rest ->
      let tail = covered (List.tl_exn visible) rest in
      if List.hd_exn visible then LL.Workgroup_barrier :: tail else tail
  | stmt :: rest -> stmt :: covered visible rest

let rec executions a b =
  let prepend x runs = List.map runs ~f:(fun run -> seq x run) in
  match (a, b) with
  | [], [] -> [ LL.Noop ]
  | LL.Workgroup_barrier :: xs, LL.Workgroup_barrier :: ys -> executions xs ys
  | LL.Workgroup_barrier :: _, y :: ys -> prepend y (executions a ys)
  | x :: xs, LL.Workgroup_barrier :: _ -> prepend x (executions xs b)
  | x :: xs, y :: ys -> prepend x (executions xs b) @ prepend y (executions a ys)
  | [], LL.Workgroup_barrier :: _ | LL.Workgroup_barrier :: _, [] -> raise Unsupported
  | [], y :: ys -> prepend y (executions [] ys)
  | x :: xs, [] -> prepend x (executions xs [])

let barriers () =
  let d = node "shared" and out = node "answer" in
  let z0 = at "zero0" d (fixed 0) (c 0.) and z1 = at "zero1" d (fixed 1) (c 0.) in
  let w = at "publish" d (fixed 1) (c 37.) in
  let load label lane = at label out (fixed lane) (get d [| fixed 1 |]) in
  let r0 = load "read0" 0 and r1 = load "read1" 1 in
  let sync = LL.Workgroup_barrier in
  let a = [ z0; sync; w; sync; r0 ] and b = [ z1; sync; sync; r1 ] in
  let reference = trace (List.reduce_exn [ z0; z1; w; r0; r1 ] ~f:seq) in
  let census visible =
    let result = concurrent ~visible ~reference a b in
    let runs = executions (covered visible a) (covered visible b) in
    let observations =
      List.map runs ~f:(fun code ->
          let memory = interp_memory [] in
          interpret memory code;
          ( equal (Hashtbl.find_exn memory out) [| 37.; 37. |],
            equal (Hashtbl.find_exn memory d) [| 0.; 37. |] ))
    in
    (result, List.length runs, List.count observations ~f:fst, List.count observations ~f:snd)
  in
  p "two device fences order all four shuffles"
    (Poly.equal (census [ true; true ]) (Accept, 4, 4, 4));
  p "without publication after writeback two of six shuffles read the wrong value"
    (Poly.equal (census [ true; false ]) (Unordered, 6, 4, 6));
  p "without publication before writeback two of six shuffles overwrite the result"
    (Poly.equal (census [ false; true ]) (Unordered, 6, 4, 4));
  p "threadgroup-only fences leave six of ten device shuffles wrong"
    (Poly.equal (census [ false; false ]) (Unordered, 10, 4, 7));
  p "missing participation cannot supply a barrier edge"
    (try
       ignore (concurrent ~visible:[ true; true ] ~reference a [ z1; sync; r1 ] : result);
       false
     with Unsupported -> true)

let () =
  relocation ~whole:true;
  relocation ~whole:false;
  holes ();
  mutation ();
  final_read ();
  barriers ()
