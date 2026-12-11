open Base
module Idx = Indexing

(** Affine legality queries over access index vectors (gh-ocannl-494, manifesto §6 waypoints 1-2).

    Loop nests are generated from einsum projections, so every access in optimized [Low_level.t]
    code carries its affine index map ([Indexing.axis_index array]) natively. This module is the
    query engine over those maps: the procedural schedule-legality analyses (the default annotator's
    per-nest hazard agreement rule, the cross-nest alignment rule, [C_syntax.parallel_grid_safe]'s
    shared rule, the covering checks) are conservative special cases of the decision procedures
    here, and are being re-derived as queries — one implementation of "is this access pattern
    race-free" instead of three.

    Scope: linear-integer reasoning over box domains — per-axis linear Diophantine equations with
    gcd/interval infeasibility and forced-equality derivation via the mixed-radix injectivity
    criterion (the same criterion as {!Indexing.affine_injective}). No full Presburger machinery:
    every query form needed so far is decided (or conservatively declined) at this level. The
    address queries read accesses through the coordinate view ({!type-coord}, gh-ocannl-1162): a
    coordinate the caller does not know ([Unknown]: a dynamic axis, a vector run) contributes no
    information, which errs on the side of declining — soundness is preserved by construction. *)

(** {2 The pair-conflict query}

    Can two accesses touch a common cell from different "threads"? Thread identity is a tuple of
    parallel loop indices; the query works over two copies of the iteration space (the [`Left] and
    [`Right] access's enclosing loops), sharing the symbols that are equal across concurrently
    executing threads (static indices, loops enclosing the parallel region — a join separates their
    iterations). *)

type var = Shared of Idx.symbol | Left_v of Idx.symbol | Right_v of Idx.symbol
[@@deriving compare, sexp_of]

module Var = struct
  module T = struct
    type t = var [@@deriving compare, sexp_of]
  end

  include T
  include Comparator.Make (T)
end

type verdict =
  | Disjoint  (** The two accesses never touch a common cell at all. *)
  | Same_thread
      (** Common cells occur only when every paired parallel symbol is equal — conflicts are
          confined to a single thread, where program order applies. *)
  | Cross_thread of string
      (** A cross-thread conflict is possible, or the engine cannot rule one out; the payload is the
          witness/explanation (the axis or symbol pair that failed). *)
[@@deriving sexp_of]

let rec gcd a b = if b = 0 then abs a else gcd b (Int.rem a b)

(** {2 The coordinate view}

    gh-ocannl-1162. [Indexing.Sub_axis] has one meaning in the IR: the axis contributes zero to the
    row-major flat offset while keeping its stride ([Indexing.reflect_projection], the renderers'
    Horner sum). A [Sub_axis] run followed by a component therefore makes that component a FLATTENED
    index ranging over the run's whole extent — lowering's flat stores ([Row]'s strided projection:
    every axis but the innermost non-unit one is [Sub_axis]). The queries, though, also need to be
    told that a component is UNKNOWN — a dynamic access's data-dependent axis, a vector store's run
    — and those two readings need opposite treatment: "no information" is unsound for a flattened
    index (its neighbour escapes its own axis's dim), and folding a run into its following component
    is unsound for a placeholder (it turns ignorance into a known address). So the placeholder never
    enters the map: callers state what they do not know out of band ([?dyn_axis], [?vec]) and
    {!view} builds the query input, in which [Sub_axis] no longer occurs.

    A coordinate folds [span] consecutive physical axes of extent product [size]. A [Sub_axis] run
    and the component after it are one [Known] coordinate whose index is that component (its stride
    is the group's innermost stride, so the coordinate IS the flattened index); a trailing
    [Sub_axis] with no component after it is a [Known] zero of its own axis; every other axis is its
    own coordinate. A group containing the dynamic axis, or a [Concat] component, is [Unknown]. Pair
    queries re-coarsen both sides to the coarsest grouping either needs (the un-flattened [[h; e]]
    over [[H; E]] becomes the single coordinate [E·h + e]); a group containing an [Unknown] part
    coarsens to [Unknown].

    Coordinates are assumed in bounds — each index within [0 <= index < size] — the same assumption
    the per-axis reading has always made of ordinary components: with every coordinate in bounds,
    two addresses coincide exactly when every coordinate does (mixed radix). *)

type coord =
  | Known of { span : int; size : int; terms : (int * Idx.symbol) list; offset : int }
  | Unknown of { span : int; size : int }
[@@deriving sexp_of]

type vec_view = Run of int | Blocks of int [@@deriving sexp_of]

let coord_span = function Known { span; _ } | Unknown { span; _ } -> span
let coord_size = function Known { size; _ } | Unknown { size; _ } -> size
let to_unknown c = Unknown { span = coord_span c; size = coord_size c }

let coord_to_string c =
  let group s = match coord_span c with 1 -> s | n -> Printf.sprintf "[%d axes: %s]" n s in
  match c with
  | Known { terms; offset; _ } ->
      group (Sexp.to_string_hum ([%sexp_of: Idx.axis_index] (Idx.affine ~symbols:terms ~offset)))
  | Unknown _ -> group "unknown"

(* The spelling witnesses use for a view. *)
let coords_to_string cs = String.concat_array ~sep:"," (Array.map cs ~f:coord_to_string)

(* The coordinates [cs] (outermost first) as one: [Known] only when every part is, with the parts
   composed mixed-radix — [Σ_i (Π_{j>i} size_j)·idx_i]. *)
let merge (cs : coord list) : coord =
  let span = List.fold cs ~init:0 ~f:(fun n c -> n + coord_span c) in
  let size = List.fold cs ~init:1 ~f:(fun n c -> n * coord_size c) in
  let composed =
    List.fold cs
      ~init:(Some ([], 0))
      ~f:(fun acc c ->
        match (acc, c) with
        | Some (terms, offset), Known k ->
            Some
              ( List.map terms ~f:(fun (co, s) -> (co * k.size, s)) @ k.terms,
                (offset * k.size) + k.offset )
        | _ -> None)
  in
  match composed with
  | Some (terms, offset) -> Known { span; size; terms = Idx.coalesce_affine_terms terms; offset }
  | None -> Unknown { span; size }

(* The interval a known coordinate's index ranges over, when every symbol's range is known. *)
let interval ~range (terms, offset) =
  List.fold terms
    ~init:(Some (offset, offset))
    ~f:(fun acc (c, s) ->
      match (acc, range s) with
      | Some (lo, hi), Some (slo, shi) ->
          Some (lo + min (c * slo) (c * shi), hi + max (c * slo) (c * shi))
      | _ -> None)

(* The minor coordinate a vector run moves along: the group holding the innermost axis of extent [>
   1] merged with every (unit-extent) group after it — stride 1, so a run of [len] consecutive flat
   cells from base [v] is [v .. v + len - 1] of it while it does not spill. *)
let split_minor (v : coord array) : coord array * coord =
  let k = Array.length v in
  let m =
    Option.value ~default:0
      (Array.fold v ~init:(0, None) ~f:(fun (i, last) c ->
           (i + 1, if coord_size c > 1 then Some i else last))
      |> snd)
  in
  (Array.sub v ~pos:0 ~len:m, merge (Array.to_list (Array.sub v ~pos:m ~len:(k - m))))

(* Whether a run of [len] consecutive flat cells starting at the [minor] coordinate stays inside it
   for every symbol in [range], or nothing lies outside it ([outer] is empty): the run cannot carry
   into an outer coordinate. *)
let run_stays_in_minor ~range ~len outer minor =
  Array.is_empty outer
  ||
  match minor with
  | Known k -> (
      match interval ~range (k.terms, k.offset) with
      | Some (lo, hi) -> lo >= 0 && hi + len <= k.size
      | None -> false)
  | Unknown _ -> false

(* A vector store's opacity. The run is [len] consecutive FLAT cells ([Set_from_vec]), so it moves
   along the minor coordinate and could carry into the outer ones: the minor coordinate becomes
   [Unknown] when the run provably stays inside it (or nothing lies outside it), otherwise the whole
   map does. [Blocks len] is the separation form (a store's instances told apart by their aligned
   runs): a minor index divisible by [len] is replaced by its quotient — distinct quotients are
   disjoint runs — provided the runs cannot spill into an outer coordinate. *)
let apply_vec ~range (vec : vec_view) (v : coord array) : coord array =
  let len = match vec with Run l | Blocks l -> l in
  if len <= 1 || Array.is_empty v then v
  else
    let outer, minor = split_minor v in
    let no_spill () = run_stays_in_minor ~range ~len outer minor in
    let opaque () =
      if no_spill () then Array.append outer [| to_unknown minor |]
      else [| to_unknown (merge (Array.to_list v)) |]
    in
    match (vec, minor) with
    | Blocks _, Known k
      when k.offset % len = 0
           && List.for_all k.terms ~f:(fun (c, _) -> c % len = 0)
           && (k.size % len = 0 || no_spill ()) ->
        Array.append outer
          [|
            Known
              {
                k with
                size = (k.size + len - 1) / len;
                terms = List.map k.terms ~f:(fun (c, s) -> (c / len, s));
                offset = k.offset / len;
              };
          |]
    | _ -> opaque ()

let view ?(range = fun _ -> None) ?dyn_axis ?vec ~(dims : int array) (idcs : Idx.axis_index array) :
    coord array =
  let n = Array.length dims in
  let product lo hi =
    let p = ref 1 in
    for a = lo to hi do
      p := !p * dims.(a)
    done;
    !p
  in
  (* A map shorter than the node addresses what the renderers' Horner sum over its own length
     addresses: the missing trailing axes contribute nothing, which is index 0 of each exactly when
     their extents are 1 (an empty map — a scalar node's, or a whole-node placeholder — is cell 0 in
     every case). Any other rank mismatch is not a map of this node's cells: nothing is known. *)
  let idcs =
    let k = Array.length idcs in
    if k < n && (k = 0 || Array.for_alli dims ~f:(fun a d -> a < k || d = 1)) then
      Array.append idcs (Array.create ~len:(n - k) (Idx.Fixed_idx 0))
    else idcs
  in
  if Array.length idcs <> n then
    if n = 0 then [||] else [| Unknown { span = n; size = product 0 (n - 1) } |]
  else
    let is_dyn a = Option.exists dyn_axis ~f:(fun d -> d = a) in
    let groups = ref [] and run_start = ref 0 in
    Array.iteri idcs ~f:(fun a idx ->
        match idx with
        | Idx.Sub_axis -> ()
        | _ ->
            let lo = !run_start in
            let span = a - lo + 1 and size = product lo a in
            let dyn = List.exists (List.range lo (a + 1)) ~f:is_dyn in
            let g =
              match idx with
              | _ when dyn -> Unknown { span; size }
              | Idx.Fixed_idx c -> Known { span; size; terms = []; offset = c }
              | Idx.Iterator s -> Known { span; size; terms = [ (1, s) ]; offset = 0 }
              | Idx.Affine { symbols; offset } ->
                  Known { span; size; terms = Idx.coalesce_affine_terms symbols; offset }
              | Idx.Concat _ | Idx.Sub_axis -> Unknown { span; size }
            in
            groups := g :: !groups;
            run_start := a + 1);
    (* A trailing [Sub_axis] adds zero: its own axis at index 0. *)
    for a = !run_start to n - 1 do
      let size = dims.(a) in
      groups :=
        (if is_dyn a then Unknown { span = 1; size }
         else Known { span = 1; size; terms = []; offset = 0 })
        :: !groups
    done;
    let v = Array.of_list_rev !groups in
    match vec with None -> v | Some vec -> apply_vec ~range vec v

(* Per axis, the extent of the coordinate its component indexes: the group's size at the group's
   last axis (a component after a [Sub_axis] run ranges over the run's whole extent product), the
   axis's own dim everywhere else. *)
let axis_extents ~(dims : int array) (idcs : Idx.axis_index array) : int array =
  let out = Array.copy dims in
  if Array.length idcs = Array.length dims then begin
    let last = ref (-1) in
    Array.iter (view ~dims idcs) ~f:(fun c ->
        last := !last + coord_span c;
        out.(!last) <- coord_size c)
  end;
  out

(* Group boundaries of a view: the cumulative axis counts at which its coordinates end. *)
let ends_of (v : coord array) : Set.M(Int).t =
  Array.fold v
    ~init:(0, Set.empty (module Int))
    ~f:(fun (pos, acc) c ->
      let pos = pos + coord_span c in
      (pos, Set.add acc pos))
  |> snd

let total_span v = Array.fold v ~init:0 ~f:(fun n c -> n + coord_span c)

(* Re-coarsen [v] to the boundaries [ends] (a subset of its own). *)
let regroup ~(ends : Set.M(Int).t) (v : coord array) : coord array =
  let out = ref [] and pending = ref [] and pos = ref 0 in
  Array.iter v ~f:(fun c ->
      pending := c :: !pending;
      pos := !pos + coord_span c;
      if Set.mem ends !pos then (
        out := merge (List.rev !pending) :: !out;
        pending := []));
  if not (List.is_empty !pending) then out := merge (List.rev !pending) :: !out;
  Array.of_list_rev !out

(* The views re-coarsened to one common frame — the coarsest grouping any of them needs — or [None]
   when they do not span the same axes (maps of different ranks). *)
let common_frame (views : coord array list) : coord array list option =
  match views with
  | [] -> Some []
  | v0 :: _ ->
      let total = total_span v0 in
      if not (List.for_all views ~f:(fun v -> total_span v = total)) then None
      else
        let ends = List.fold views ~init:(ends_of v0) ~f:(fun acc v -> Set.inter acc (ends_of v)) in
        Some (List.map views ~f:(regroup ~ends))

(* gh-ocannl-1898: re-express two full-rank access maps of one node in one coordinate layout. Each
   coordinate of the common frame is written back at the node's rank as IR -- [span - 1] [Sub_axis]
   entries, then the coordinate's composed index -- so the two results carry [Sub_axis] at the same
   positions and each addresses exactly the flat cells its original does: a [Known] coordinate's
   index IS the row-major Horner sum of its axes' components ({!merge}), the sum the renderers
   compute over the [Sub_axis] run. The frame is the coarsest either side needs and is never refined
   below a side's own grouping: a flattened index is never split into per-axis components, which
   would assert a decomposition the access does not have. [None] when either map is not of the
   node's rank or a common coordinate is [Unknown] (a [Concat] component). *)
let common_layout ~(dims : int array) (a : Idx.axis_index array) (b : Idx.axis_index array) :
    (Idx.axis_index array * Idx.axis_index array) option =
  let n = Array.length dims in
  if Array.length a <> n || Array.length b <> n then None
  else
    match common_frame [ view ~dims a; view ~dims b ] with
    | Some [ va; vb ] ->
        let reemit v =
          let out = Array.create ~len:n Idx.Sub_axis in
          (* A fold, left to right: Base's [Array.for_all] runs from the last element, which here
             wrote the coordinates back in reverse order. Both sides reversing alike hid it from the
             pairwise solving, and not from [axis_extents], which then read a wide coordinate at a
             unit axis (gh-ocannl-1964). *)
          let pos, ok =
            Array.fold v ~init:(0, true) ~f:(fun (pos, ok) c ->
                let pos = pos + coord_span c in
                match c with
                | Known { terms; offset; _ } ->
                    out.(pos - 1) <- Idx.affine ~symbols:terms ~offset;
                    (pos, ok)
                | Unknown _ -> (pos, false))
          in
          if ok && pos = n then Some out else None
        in
        Option.both (reemit va) (reemit vb)
    | _ -> None

(* The two sides' range environments. A [Left_v]/[Right_v] variable ranges over its own side's
   bounds — two sibling loops may bind one symbol with different bounds, and either side's bounds
   would drop the other's values (gh-ocannl-1282). A [Shared] variable is one value on both sides,
   so it ranges over the hull of the bounds of every side it is shared on (each a sound superset of
   its values; [None] when any of them is unknown). *)
type ranges = {
  left_range : Idx.symbol -> (int * int) option;
  right_range : Idx.symbol -> (int * int) option;
  dup_left : Idx.symbol -> bool;
  dup_right : Idx.symbol -> bool;
}

let var_range (r : ranges) = function
  | Left_v s -> r.left_range s
  | Right_v s -> r.right_range s
  | Shared s -> (
      let sides =
        (if r.dup_left s then [] else [ r.left_range s ])
        @ if r.dup_right s then [] else [ r.right_range s ]
      in
      match Option.all sides with
      | Some ((lo, hi) :: rest) ->
          Some
            (List.fold rest ~init:(lo, hi) ~f:(fun (lo, hi) (lo', hi') -> (min lo lo', max hi hi')))
      | Some [] | None -> None)

let tag_left (r : ranges) s = if r.dup_left s then Left_v s else Shared s
let tag_right (r : ranges) s = if r.dup_right s then Right_v s else Shared s

(* Linear terms of one known coordinate on one side. Width-1 variables are substituted by their
   lower bound: they are constants, and removing them unclutters the matched-pair forcing below. *)
let terms_of (r : ranges) ~(tag : Idx.symbol -> var)
    ((terms, offset) : (int * Idx.symbol) list * int) : (int * var) list * int =
  let term (c, s) =
    let v = tag s in
    match var_range r v with
    | Some (lo, hi) when lo = hi -> Either.Second (c * lo)
    | _ -> Either.First (c, v)
  in
  let ts, cs = List.partition_map terms ~f:term in
  (ts, offset + List.fold cs ~init:0 ~f:( + ))

(* Combine left and right coordinates into [Σ d·v = δ] with per-var coalescing (a [Shared] symbol
   appearing with equal coefficients on both sides cancels). [None] when either side is [Unknown]:
   no information, conservatively. *)
let equation_of (rg : ranges) (l : coord) (r : coord) : ((int * var) list * int) option =
  match (l, r) with
  | Known l, Known r ->
      let lt, lc = terms_of rg ~tag:(tag_left rg) (l.terms, l.offset) in
      let rt, rc = terms_of rg ~tag:(tag_right rg) (r.terms, r.offset) in
      let combined =
        List.fold
          (lt @ List.map rt ~f:(fun (c, v) -> (-c, v)))
          ~init:(Map.empty (module Var))
          ~f:(fun acc (c, v) -> Map.update acc v ~f:(function None -> c | Some c0 -> c0 + c))
        |> Map.filter ~f:(fun c -> c <> 0)
      in
      Some (Map.to_alist combined |> List.map ~f:(fun (v, c) -> (c, v)), rc - lc)
  | Unknown _, _ | _, Unknown _ -> None

(* No solution within bounds: the gcd of the coefficients does not divide the constant, or the
   interval of the left-hand side (when all variables are bounded) misses it. *)
let infeasible (rg : ranges) (terms, rhs) =
  match terms with
  | [] -> rhs <> 0
  | _ -> (
      let g = List.fold terms ~init:0 ~f:(fun g (c, _) -> gcd g c) in
      rhs % g <> 0
      ||
      let bounds =
        List.fold terms
          ~init:(Some (0, 0))
          ~f:(fun acc (c, v) ->
            match (acc, var_range rg v) with
            | Some (lo, hi), Some (vlo, vhi) ->
                Some (lo + min (c * vlo) (c * vhi), hi + max (c * vlo) (c * vhi))
            | _ -> None)
      in
      match bounds with Some (lo, hi) -> rhs < lo || rhs > hi | None -> false)

(* A unit difference [x - y = 0] forces [x = y] without bounds, including for shared launch symbols.
   For a mixed-radix equation [Σ_k c_k·(x_k − y_k) = 0] with [x_k] all-[Left_v], [y_k]
   all-[Right_v], match pairwise by coefficient. The form [Σ c_k·z_k] must be injective on the
   per-pair combined box: the criterion of {!Indexing.affine_injective} is that each [abs c_k], in
   ascending order, exceeds [Σ_{i<k} abs c_i·(w_i − 1)]. Each edge holds for every solution of its
   equation, so edges from different axes can be composed. *)
let forced_equalities (rg : ranges) = function
  | [ (1, x); (-1, y) ], 0 | [ (-1, y); (1, x) ], 0 -> [ (x, y) ]
  | terms, 0 -> (
      let ls, rest =
        List.partition_tf terms ~f:(fun (_, v) -> match v with Left_v _ -> true | _ -> false)
      in
      let rs, shared =
        List.partition_tf rest ~f:(fun (_, v) -> match v with Right_v _ -> true | _ -> false)
      in
      if (not (List.is_empty shared)) || List.length ls <> List.length rs || List.is_empty ls then
        []
      else
        let cmp (c1, _) (c2, _) = Int.compare c1 c2 in
        let ls = List.sort ls ~compare:cmp in
        let rs = List.sort rs ~compare:(fun (c1, _) (c2, _) -> Int.compare (-c1) (-c2)) in
        let paired =
          List.zip_exn ls rs
          |> List.map ~f:(fun ((cl, vl), (cr, vr)) ->
              if cl <> -cr then None
              else
                match (var_range rg vl, var_range rg vr) with
                | Some (llo, lhi), Some (rlo, rhi) ->
                    let w = max lhi rhi - min llo rlo + 1 in
                    Some (abs cl, w, (vl, vr))
                | _ -> None)
        in
        match Option.all paired with
        | None -> []
        | Some triples ->
            let sorted =
              List.sort triples ~compare:(fun (c1, _, _) (c2, _, _) -> Int.compare c1 c2)
            in
            let rec radix acc = function
              | [] -> true
              | (c, w, _) :: tl -> c >= 1 + acc && radix (acc + (c * (w - 1))) tl
            in
            if radix 0 sorted then List.map triples ~f:(fun (_, _, p) -> p) else [])
  | _, _ -> []

let axis_index_to_string (idx : Idx.axis_index) =
  Sexp.to_string_hum ([%sexp_of: Idx.axis_index] idx)

module Loop_ranges = struct
  type t = (int * int) Map.M(Idx.Symbol).t

  let empty : t = Map.empty (module Idx.Symbol)

  let bind (r : t) s (lo, hi) : t =
    Map.update r s ~f:(function None -> (lo, hi) | Some (lo', hi') -> (min lo lo', max hi hi'))

  let of_bindings bindings = List.fold bindings ~init:empty ~f:(fun r (s, b) -> bind r s b)
  let find (r : t) s = Map.find r s
  let mem (r : t) s = Map.mem r s
  let to_alist (r : t) = Map.to_alist r
end

module Loop_chain = struct
  type t = (Idx.symbol * (int * int)) list [@@deriving sexp_of, equal]

  type duplicate = { symbol : Idx.symbol; outer : int * int; inner : int * int }
  [@@deriving sexp_of, equal]

  exception Duplicate_binder of duplicate [@@deriving sexp_of]

  let empty : t = []
  let is_empty (c : t) = List.is_empty c
  let length (c : t) = List.length c
  let find (c : t) s = List.Assoc.find c s ~equal:Idx.equal_symbol
  let mem (c : t) s = List.Assoc.mem c s ~equal:Idx.equal_symbol
  let to_alist (c : t) = c
  let ranges (c : t) = Loop_ranges.of_bindings c

  let enter (c : t) symbol inner =
    match find c symbol with
    | Some outer -> Error { symbol; outer; inner }
    | None -> Ok (c @ [ (symbol, inner) ])

  let enter_exn c symbol inner =
    match enter c symbol inner with Ok c -> c | Error dup -> raise (Duplicate_binder dup)

  let of_bindings bindings =
    let rec go seen acc = function
      | [] -> Ok (List.rev acc)
      | (symbol, inner) :: rest -> (
          match Map.find seen symbol with
          | Some outer -> Error { symbol; outer; inner }
          | None -> go (Map.set seen ~key:symbol ~data:inner) ((symbol, inner) :: acc) rest)
    in
    go (Map.empty (module Idx.Symbol)) [] bindings

  let of_bindings_exn bindings =
    match of_bindings bindings with Ok c -> c | Error dup -> raise (Duplicate_binder dup)

  let map_symbols (c : t) ~f = of_bindings (List.map c ~f:(fun (s, b) -> (f s, b)))

  let map_symbols_exn (c : t) ~f =
    match map_symbols c ~f with Ok c -> c | Error dup -> raise (Duplicate_binder dup)
end

(** [pair_conflict ~left_range ~right_range ~dup_left ~dup_right ~pairs ~left ~right]: verdict on
    whether the accesses viewed as [left] and [right] (over the same tensor node, re-coarsened here
    to a common frame) can touch a common cell from different threads. [left_range s] /
    [right_range s] give the inclusive iteration bounds of loop symbol [s] on that side ([None] for
    static/unknown symbols): each side's occurrences of a symbol it iterates range over its OWN
    bounds, a shared symbol over the hull of the sides it is shared on. [dup_left]/[dup_right]
    select the symbols iterated independently by each side (its enclosing loops within the analyzed
    parallel region); other symbols are shared — equal across concurrently executing threads.
    [pairs] is the thread identity: the parallel symbols of the left copy paired with those of the
    right copy (for same-nest analyses, pairs of the form [(p, p)]).

    Sound and conservative: [Disjoint] and [Same_thread] are proven; everything else is
    [Cross_thread]. *)
let pair_conflict ~left_range ~right_range ~dup_left ~dup_right
    ~(pairs : (Idx.symbol * Idx.symbol) list) ~(left : coord array) ~(right : coord array) : verdict
    =
  let rg = { left_range; right_range; dup_left; dup_right } in
  let describe witness =
    Printf.sprintf "%s (left %s, right %s)" witness (coords_to_string left) (coords_to_string right)
  in
  match common_frame [ left; right ] with
  | Some [ l; r ] -> (
      let eqs = Array.to_list (Array.map2_exn l r ~f:(equation_of rg)) in
      if List.exists eqs ~f:(fun eq -> Option.value_map eq ~default:false ~f:(infeasible rg)) then
        Disjoint
      else if List.is_empty pairs then
        Cross_thread (describe "no parallel symbols to confine the conflict")
      else
        let equal_var a b = compare_var a b = 0 in
        let classes =
          List.fold eqs
            ~init:(Map.empty (module Var))
            ~f:(fun classes -> function
              | None -> classes
              | Some eq ->
                  List.fold (forced_equalities rg eq) ~init:classes ~f:(fun classes (a, b) ->
                      Utils.union_add ~equal:equal_var classes a b))
        in
        let root key = fst (Utils.union_find ~equal:equal_var classes ~key ~rank:0) in
        let pair_forced (p, p') =
          let l = tag_left rg p and r = tag_right rg p' in
          (* A width-1 parallel symbol has a single thread coordinate, so equality across threads
             holds by definition — necessary because {!terms_of} substitutes width-1 symbols away
             before the equation-level forcing can see them. *)
          (match (var_range rg l, var_range rg r) with
            | Some (lo, hi), Some (lo', hi') -> lo = hi && lo' = hi' && lo = lo'
            | _ -> false)
          || equal_var (root l) (root r)
        in
        match List.find pairs ~f:(Fn.non pair_forced) with
        | Some (p, p') when Idx.equal_symbol p p' ->
            Cross_thread
              (describe
                 (Printf.sprintf "parallel symbol %s is not forced equal across threads"
                    (Idx.symbol_ident p)))
        | Some (p, p') ->
            Cross_thread
              (describe
                 (Printf.sprintf
                    "paired parallel symbols %s ~ %s are not forced equal across threads"
                    (Idx.symbol_ident p) (Idx.symbol_ident p')))
        | None -> Same_thread)
  | _ -> Cross_thread (describe "the two views do not span the same axes")

(** {2 The separation query}

    Does an index vector tell apart the iterations of a set of loop symbols? Where {!pair_conflict}
    asks whether two accesses of DIFFERENT program positions can collide, this asks the same engine
    about ONE access taken twice — the instance-vs-instance form of the question: two instances of
    the same statement, iterating [concurrent] symbols independently, can address a common cell of
    [idcs] only if they agree on every symbol of [syms].

    [concurrent] must cover every symbol whose value may differ between the two instances, not only
    those of [syms]: with [idcs = acc[w1 + w2]] and [syms = [w1]], holding [w2] equal would "prove"
    that a common cell forces [w1] equal, while instances [(0, 1)] and [(1, 0)] share [acc[1]].
    [syms] is then the subset the caller needs told apart. *)
let separation_failure ~range ~(concurrent : Idx.symbol -> bool) ~(syms : Idx.symbol list)
    ~(coords : coord array) : string option =
  if List.is_empty syms then None
  else
    match
      pair_conflict ~left_range:range ~right_range:range ~dup_left:concurrent ~dup_right:concurrent
        ~pairs:(List.map syms ~f:(fun s -> (s, s)))
        ~left:coords ~right:coords
    with
    | Disjoint | Same_thread -> None
    | Cross_thread witness -> Some witness

let separates ~range ~concurrent ~syms ~coords =
  Option.is_none (separation_failure ~range ~concurrent ~syms ~coords)

(** [within_box ~range coords]: does the viewed access address a cell INSIDE its node for every
    valuation of its symbols within their ranges — every coordinate within [0 <= index < size]? The
    interval companion of {!covers_box}, which asks about a bijection onto the box; this asks only
    that nothing leaves it. A flattened coordinate is bounded by its run's whole extent.

    Access validity, as distinct from the distinctness {!separates} proves. A symbol with no range
    (a static index parameter) and an [Unknown] coordinate both answer [false]: an unknown value can
    be anywhere, and this query is only ever used to license moving an access to where a guard no
    longer covers it. *)
let within_box ~range (coords : coord array) : bool =
  Array.for_all coords ~f:(function
    | Unknown _ -> false
    | Known { size; terms; offset; _ } -> (
        match interval ~range (terms, offset) with
        | Some (lo, hi) -> lo >= 0 && hi < size
        | None -> false))

(** {2 The peel-guard legality query}

    Peeling a reduction nest down to its accumulation base ([Low_level.peel_accum_nest]) licenses a
    form that opens the accumulated cell and closes it OUTSIDE the peeled levels — every guard among
    them keeps its place around the accumulating update only. That matches the original program
    exactly when the guard's truth is not fixed for the whole nest instance; where it is fixed and
    false, the localized form turns "this instance performs no access" into a load and a store.

    Two hazards follow, and this is the one place they are decided (gh-ocannl-722; before it the
    rule was re-derived as an ad hoc predicate over five review rounds of gh-ocannl-693):

    - A guard mentioning NO peeled symbol is fixed for the entire nest, so the hoist invents both
      accesses where the original made none — the dead-level hazard arriving through a guard.
    - A guard mentioning an ENCLOSING loop symbol selects among that level's iterations. For
      [Workgroup w -> Serial k -> If (w < 1) (acc[0] += x[k])] every lane would load [acc[0]] and
      write its unchanged local back, so a lane reading before lane 0's store and writing after it
      silently discards the reduction.

    The second hazard is about lanes SHARING a cell, not about the guard being mixed. When the
    accumulated cell separates the enclosing symbols the guard mentions — [acc[w]] under
    [If (w + k < n)], every lane owning a distinct cell — the invented load/store pair is private to
    its own instance and idempotent, so the hoist is race-free and the localization is legal
    (gh-ocannl-721). That is exactly {!separates}, asked of the cell; the peel collects the symbols
    it must tell apart here and asks once it has reached the base (the cell is not known on the way
    down).

    A guard symbol that is not loop-bound at all — a static index parameter, gh-490's runtime extent
    — cannot select among any level's iterations and is harmless by construction. Which symbols
    those are is read off the program (the complement of its loop indices) rather than promised by a
    caller, so no call site can forget to say.

    Separation is distinctness, not validity, and the escape needs both. A guard mentioning an
    enclosing symbol may be the very thing that keeps the cell IN BOUNDS: with a one-element [acc],
    [w] over [0..3] and [If (w + k < 1) (acc[w] += ...)], [acc[w]] separates [w] while lanes 1-3
    address cells that do not exist, and the original program never reached them. So a consumer
    admitting a [Lane_private_if_separated] guard must also ask {!within_box} of the cell over the
    enclosing symbols' full ranges — independently of the guard, which is what it is about to hoist
    the accesses out of. The confined case needs no such check: there the guard mentions only peeled
    symbols and symbols no loop binds, while the cell is invariant across the peeled levels, so the
    guard cannot bound anything the cell mentions.

    What the escape deliberately does NOT require is that the cell separate every enclosing symbol,
    only the ones the guard mentions. Two instances agreeing on those share the guard's truth, so
    either both accumulate — and if they also share a cell they were racing before the peel, in the
    program as written — or both merely round-trip the cell through a local, which is idempotent.
    Requiring more would decline the ordinary shape of an outer serial level the cell is free of. *)

type peel_guard =
  | Confined_to_peel  (** Every symbol the guard mentions is peeled or bound outside every loop. *)
  | Lane_private_if_separated of Idx.symbol list
      (** Legal exactly if the accumulated cell {!separates} these enclosing loop symbols. *)
  | Not_peelable of string  (** With the reason, for a decline log. *)

let peel_guard ~(loop_bound : Idx.symbol -> bool) ~(peeled : Idx.symbol -> bool)
    ~(guard_syms : Idx.symbol list) : peel_guard =
  if not (List.exists guard_syms ~f:peeled) then
    Not_peelable
      (if List.is_empty guard_syms then
         "the guard mentions no index at all: its truth is fixed for the whole nest"
       else
         Printf.sprintf
           "the guard mentions no peeled level (%s): its truth is fixed for the whole nest"
           (String.concat ~sep:"," (List.map guard_syms ~f:Idx.symbol_ident)))
  else
    match
      List.dedup_and_sort ~compare:Idx.compare_symbol
        (List.filter guard_syms ~f:(fun s -> loop_bound s && not (peeled s)))
    with
    | [] -> Confined_to_peel
    | enclosing -> Lane_private_if_separated enclosing

(** {2 The covering query} *)

(** [covers_box ~range coords]: whether the viewed access, as its symbols range over their (loop)
    bounds, enumerates every cell of its node exactly once — a bijection onto the box. This is the
    write-dominance building block: a covering unguarded write rewrites the whole array.
    Requirements: each symbol used at most once across the view; per coordinate, a zero-based
    full-extent iterator, a mixed-radix affine combination of zero-based symbols whose radix chain
    exactly composes to the coordinate's size (a flattened coordinate: its run's whole extent), or
    [0] on a unit-size coordinate. Generalizes (and is checked against) the procedural per-axis rule
    of [C_syntax.first_access_standalone_covering]. *)
let covers_box ~range (coords : coord array) : bool =
  let used = ref [] in
  let fresh s =
    if List.mem !used s ~equal:Idx.equal_symbol then false
    else (
      used := s :: !used;
      true)
  in
  let extent_of s = match range s with Some (0, hi) -> Some (hi + 1) | _ -> None in
  Array.for_all coords ~f:(function
    | Unknown _ -> false
    | Known { size; terms; offset; _ } ->
        offset = 0
        &&
        let sorted = List.sort terms ~compare:(fun (c1, _) (c2, _) -> Int.compare c1 c2) in
        let rec radix r = function
          | [] -> r = size
          | (c, s) :: tl -> (
              c = r && fresh s
              && match extent_of s with Some e -> radix (r * e) tl | None -> false)
        in
        radix 1 sorted)

(** {2 Counting}

    [fiber_cardinality ~domain idcs]: how many points of the loop box [domain] (symbol, width pairs)
    map to one given cell in the image of the access map [idcs] — the per-cell visit count of a read
    access, and the recompute cost per read site of inlining a setter (the retired [Low_level]
    concrete tracer's reduction extent, [virtualize_max_inline_reduction]'s subject). Domain symbols
    absent from the map contribute the product of their widths; when the map is injective on its
    mentioned symbols ({!Indexing.affine_injective}) that product is the exact fiber size of every
    image cell (cells outside the image have zero), otherwise it is a lower bound. *)
let fiber_cardinality ~(domain : (Idx.symbol * int) list) (idcs : Idx.axis_index array) :
    [ `Exact of int | `At_least of int ] =
  let mentions s =
    Array.exists idcs ~f:(function
      | Idx.Iterator s' -> Idx.equal_symbol s s'
      | Idx.Affine { symbols; _ } ->
          (* Coalesced, so that zero or cancelling terms do not count as mentions —
             [Indexing.affine_injective] coalesces too, and a symbol it never sees must contribute
             its width to the fiber (Codex P2 on PR #181). *)
          List.exists (Idx.coalesce_affine_terms symbols) ~f:(fun (_, s') -> Idx.equal_symbol s s')
      | Idx.Concat syms -> List.exists syms ~f:(Idx.equal_symbol s)
      | Idx.Fixed_idx _ | Idx.Sub_axis -> false)
  in
  let base = List.fold domain ~init:1 ~f:(fun acc (s, w) -> if mentions s then acc else acc * w) in
  let symbol_range s =
    List.Assoc.find domain s ~equal:Idx.equal_symbol |> Option.value ~default:1
  in
  if Idx.affine_injective ~symbol_range idcs then `Exact base else `At_least base

(** Upper-bound companion of {!fiber_cardinality}: at most how many points of the loop box [domain]
    map to any single cell of the image of [idcs]. Domain symbols absent from the map contribute the
    product of their widths exactly; when the map is injective on its mentioned symbols that is the
    whole fiber and the bound is exact. Otherwise the mentioned symbols' contribution is bounded per
    component: the solutions of [Σ c_k·s_k = const] over a box are pinned once all symbols but one
    are fixed, so one component admits at most the product of its symbols' widths divided by the
    largest of them, times the widths of the mentioned symbols it does not constrain; the smallest
    component-wise bound is taken. Uninterpretable components ([Sub_axis], [Concat]) constrain
    nothing. *)
let fiber_cardinality_ub ~(domain : (Idx.symbol * int) list) (idcs : Idx.axis_index array) :
    [ `Exact of int | `At_most of int ] =
  let mentioned_in (idx : Idx.axis_index) : Idx.symbol list =
    match idx with
    | Idx.Iterator s -> [ s ]
    | Idx.Affine { symbols; _ } -> List.map (Idx.coalesce_affine_terms symbols) ~f:snd
    | Idx.Concat syms -> syms
    | Idx.Fixed_idx _ | Idx.Sub_axis -> []
  in
  let in_domain s = List.Assoc.mem domain s ~equal:Idx.equal_symbol in
  let width s = List.Assoc.find domain s ~equal:Idx.equal_symbol |> Option.value ~default:1 in
  let mentioned =
    Array.to_list idcs |> List.concat_map ~f:mentioned_in
    |> List.dedup_and_sort ~compare:Idx.compare_symbol
    |> List.filter ~f:in_domain
  in
  let base =
    List.fold domain ~init:1 ~f:(fun acc (s, w) ->
        if List.mem mentioned s ~equal:Idx.equal_symbol then acc else acc * w)
  in
  if Idx.affine_injective ~symbol_range:width idcs then `Exact base
  else
    let product syms = List.fold syms ~init:1 ~f:(fun acc s -> acc * width s) in
    let component_bound (idx : Idx.axis_index) : int option =
      match idx with
      | Idx.Fixed_idx _ | Idx.Sub_axis | Idx.Concat _ -> None
      | Idx.Iterator _ | Idx.Affine _ -> (
          let syms = List.filter (mentioned_in idx) ~f:in_domain in
          match syms with
          | [] -> None
          | _ ->
              let widths = List.map syms ~f:width in
              let wmax = List.fold widths ~init:1 ~f:max in
              let own = List.fold widths ~init:1 ~f:( * ) / wmax in
              let others =
                List.filter mentioned ~f:(fun s -> not (List.mem syms s ~equal:Idx.equal_symbol))
              in
              Some (own * product others))
    in
    let best =
      Array.fold idcs ~init:(product mentioned) ~f:(fun acc idx ->
          match component_bound idx with Some b -> min acc b | None -> acc)
    in
    `At_most (base * best)

(* gh-ocannl-1676: the frame a vector run of [len] consecutive FLAT cells moves in, read off a view
   built WITHOUT [?vec] — the run as one more term of one known coordinate, where {!apply_vec}'s
   [Run] makes that coordinate opaque (the pair queries need the opacity; the cardinality counts do
   not). The run moves along the minor coordinate ({!split_minor}); where it provably stays inside
   it ({!run_stays_in_minor}, every symbol's range known), the cells are the tuples [(outer, minor +
   t)] for [t < len]; otherwise the run can carry into the outer coordinates, and the cells are the
   merged flat index plus [t]. [Some (v', r)]: the regrouped view and the position of the coordinate
   [t] adds to; [None] when that coordinate is not known. *)
let vec_run_frame ~range ~len (v : coord array) : (coord array * int) option =
  if len <= 1 || Array.is_empty v then None
  else
    let outer, minor = split_minor v in
    let no_spill = run_stays_in_minor ~range ~len outer minor in
    if no_spill then
      match minor with
      | Known _ -> Some (Array.append outer [| minor |], Array.length outer)
      | Unknown _ -> None
    else match merge (Array.to_list v) with Known _ as m -> Some ([| m |], 0) | Unknown _ -> None

(* Saturating arithmetic below a cap every real count lies under: a saturated value is still a valid
   upper bound once a caller takes its [min] with the node's cells, and still a valid lower bound by
   itself. *)
let card_cap = Int.max_value / 4
let sat_add a b = if a > card_cap - b then card_cap else a + b
let sat_mul a b = if a = 0 || b = 0 then 0 else if a > card_cap / b then card_cap else a * b

(* A view's coordinates, each with its varying terms as [(|c|, Some symbol, width)] — the width the
   symbol has in [domain], absent symbols fixed — plus, on the run's coordinate, the run's own
   symbol-less unit term [(1, None, len)]: [t] ranges over [0, len) and occurs nowhere else, so the
   cells are the image of an ordinary affine map over the extended box. [None] for an [Unknown]
   coordinate. With [?run], a view whose run frame is not known is read as {!apply_vec}'s [Run]
   reads it. *)
let card_coords ~range ?run ~(domain : (Idx.symbol * int) list) (v : coord array) =
  let width s = List.Assoc.find domain s ~equal:Idx.equal_symbol |> Option.value ~default:1 in
  let varying terms =
    List.filter_map terms ~f:(fun (c, s) ->
        let w = width s in
        if c = 0 || w <= 1 then None else Some (abs c, Some s, w))
  in
  let coords ?run_at v =
    Array.to_list v
    |> List.mapi ~f:(fun i c ->
        match c with
        | Known { terms; size; _ } ->
            let extra =
              match run_at with Some (r, len) when r = i -> [ (1, None, len) ] | _ -> []
            in
            `Known (varying terms @ extra, size)
        | Unknown { size; _ } -> `Unknown size)
  in
  match run with
  | None | Some 1 | Some 0 -> coords v
  | Some len -> (
      match vec_run_frame ~range ~len v with
      | Some (v', r) -> coords ~run_at:(r, len) v'
      | None -> coords (apply_vec ~range (Run len) v))

(* gh-ocannl-1601 / gh-ocannl-1706: the distinct values of one known coordinate, bounded on both
   sides by one walk — so the two bounds take the same branch at every step and meet exactly where
   the walk is exact. The value set is the sumset of the terms' sets [{c*x : x < w}] ([w] values per
   nonzero term). Dividing every coefficient by their gcd keeps the count. Adding the terms in
   ascending [|c|] order:

   - an interval of [n] values plus a term with [|c| <= n] stays an interval, of [n + |c|*(w-1)]
   values (the translates overlap or abut): exact; - a set of span [span] plus a term with [|c| >
   span] has [n*w] values (the translates are disjoint): exact when [n] was, and [|S + T| <= |S| *
   |T|] bounds it from above either way; - otherwise the translates may overlap in holes: the
   integer sumset bound [|S + T| >= |S| + |T| - 1] gives at least [n + w - 1], and at most the
   product or the values between the extremes, [min (n*w) (span' + 1)].

   Both are at most the coordinate's [size] under the in-bounds assumption every view makes. The
   upper side never exceeds the coordinate's value range [span + 1]: each branch stays within the
   extremes of the normalized coordinate. Returns the coordinate's varying symbols with [(lb, ub)];
   arithmetic saturates ({!card_cap}). *)
let coord_card terms size =
  let g = List.fold terms ~init:0 ~f:(fun g (c, _, _) -> gcd g c) in
  let sorted =
    List.sort
      ~compare:(fun (c1, _, _) (c2, _, _) -> Int.compare c1 c2)
      (List.map terms ~f:(fun (c, s, w) -> (c / max 1 g, s, w)))
  in
  let lb, ub, _, _ =
    List.fold sorted ~init:(1, 1, 0, true) ~f:(fun (lb, ub, span, interval) (c, _, w) ->
        let d = sat_mul c (w - 1) in
        let span' = sat_add span d in
        if interval && c <= lb then
          let n' = sat_add lb d in
          (n', n', span', n' < card_cap)
        else if c > span then (sat_mul lb w, sat_mul ub w, span', false)
        else (sat_add lb (w - 1), min (sat_mul ub w) (sat_add span' 1), span', false))
  in
  let size = max 1 size in
  ( List.filter_map sorted ~f:(fun (_, s, _) -> s) |> List.dedup_and_sort ~compare:Idx.compare_symbol,
    min lb size,
    min ub size )

(* gh-ocannl-1601: a lower bound on the distinct cells a viewed access touches, for the floor
   extraction's non-exact images (an overlapping window's [s*o + d*k]). Three integer facts, each
   only shrinking what is counted:

   - one coordinate's value set is counted from below by {!coord_card}; - coordinates whose varying
   symbols are pairwise disjoint take their value sets independently, so the image's projection onto
   them is the product of their counts, and a projection has at most as many points as the image; -
   an [Unknown] coordinate (a dynamic axis, a [Concat], a vector run whose frame is not known) is
   left out of the projection, which stays a projection.

   A vector run ([?run], gh-ocannl-1676) is one more unit term of its frame's coordinate
   ({!vec_run_frame}), its variable shared with no other coordinate.

   Arithmetic saturates at a cap below which every real count lies, so a saturated value is still a
   lower bound. *)
let image_cardinality_lb ?(range = fun _ -> None) ?run ~(domain : (Idx.symbol * int) list)
    (v : coord array) : int =
  if List.exists domain ~f:(fun (_, w) -> w <= 0) then 0
  else
    let coords =
      card_coords ~range ?run ~domain v
      |> List.filter_map ~f:(function
        | `Known (terms, size) ->
            let syms, lb, _ = coord_card terms size in
            Some (syms, lb)
        | `Unknown _ -> None)
      |> List.filter ~f:(fun (_, n) -> n > 1)
    in
    let disjoint s1 s2 = not (List.exists s1 ~f:(fun s -> List.mem s2 s ~equal:Idx.equal_symbol)) in
    (* The best product over symbol-disjoint subsets: exhaustively for the ranks tensors have, a
       greedy pick (largest count first) beyond that — any such subset is sound. *)
    let rec best chosen = function
      | [] -> 1
      | (syms, n) :: rest ->
          let skip = best chosen rest in
          if List.for_all chosen ~f:(disjoint syms) then
            max skip (sat_mul n (best (syms :: chosen) rest))
          else skip
    in
    if List.length coords <= 12 then best [] coords
    else
      let sorted = List.sort coords ~compare:(fun (_, a) (_, b) -> Int.compare b a) in
      List.fold sorted ~init:([], 1) ~f:(fun (chosen, acc) (syms, n) ->
          if List.for_all chosen ~f:(disjoint syms) then (syms :: chosen, sat_mul acc n)
          else (chosen, acc))
      |> snd

(* gh-ocannl-1601 / gh-ocannl-1676 / gh-ocannl-1706: the upper companion over the same coordinates.
   The image lies in the product of its coordinates' value sets, whatever symbols they share: a
   known coordinate contributes {!coord_card}'s upper count (a run's unit term is one more term), an
   [Unknown] one its whole size. Never above the coordinates' value ranges. Saturates upward
   ({!card_cap}): the caller's [min] with the node's cells keeps it a bound. *)
let image_cardinality_ub ?(range = fun _ -> None) ?run ~(domain : (Idx.symbol * int) list)
    (v : coord array) : int =
  List.fold (card_coords ~range ?run ~domain v) ~init:1 ~f:(fun acc -> function
    | `Known (terms, size) ->
        let _, _, ub = coord_card terms size in
        sat_mul acc ub
    | `Unknown size -> sat_mul acc (max 1 size))

(** {2 Projection-level predicates}

    Moved from [Indexing] (they are queries about the affine LHS map of a projection, this module's
    home turf): [is_surjective] decides whether every LHS position is written — used to elide
    zero-initialization before assignments; [is_injective] whether no LHS position is written twice
    — used with [is_surjective] to elide initialization entirely. *)

(* Value set of one axis component, abstracted as an arithmetic progression {ap_lo, ap_lo + ap_step,
   ..., ap_hi} (ap_step = 0 iff singleton). For the write (superset) side the form must be dense —
   actually attaining every progression point — for the read (subset) side a hull suffices (superset
   of the actual set, sound on the left of ⊆). *)
type ap = { ap_lo : int; ap_hi : int; ap_step : int } [@@deriving sexp_of]

let floor_div a b = if a >= 0 then a / b else -((-a + b - 1) / b)
let ceil_div a b = if a >= 0 then (a + b - 1) / b else -(-a / b)

(* [terms]: [(coeff, (lo, hi))] with nonzero coeffs and nondegenerate ranges (width-1 symbols are
   folded into the offset by the caller). *)
let ap_of_form ~exact terms offset : ap option =
  match terms with
  | [] -> Some { ap_lo = offset; ap_hi = offset; ap_step = 0 }
  | _ ->
      let lo, hi =
        List.fold terms ~init:(offset, offset) ~f:(fun (lo, hi) (c, (vlo, vhi)) ->
            (lo + min (c * vlo) (c * vhi), hi + max (c * vlo) (c * vhi)))
      in
      let g = List.fold terms ~init:0 ~f:(fun g (c, _) -> gcd g c) in
      let dense =
        (* Sorted by ascending magnitude, each coefficient must not out-jump the span already
           reachable plus one step: then every multiple of [g] in [lo, hi] is attained. *)
        let sorted =
          List.sort
            (List.map terms ~f:(fun (c, (vlo, vhi)) -> (abs c, vhi - vlo)))
            ~compare:(fun (c1, _) (c2, _) -> Int.compare c1 c2)
        in
        let rec go span = function
          | [] -> true
          | (c, w) :: tl -> c <= g + span && go (span + (c * w)) tl
        in
        go 0 sorted
      in
      if exact && not dense then None else Some { ap_lo = lo; ap_hi = hi; ap_step = g }

(* The blocks of a product space: one symbol of each component, the last component's first. With
   [max], [None] once the count would pass it. *)
let product_blocks ?max (components : Idx.component array) =
  Array.fold components ~init:(Some [ [] ]) ~f:(fun blocks comp ->
      Option.bind blocks ~f:(fun blocks ->
          match max with
          | Some max when List.length blocks > max / List.length comp -> None
          | _ ->
              Some
                (List.concat_map blocks ~f:(fun block ->
                     List.map comp ~f:(fun (_, s) -> s :: block)))))

(** Prove coverage of the actual row-major cell addresses, rather than counting symbols. A complete
    concat component is one dense coordinate (its segments run sequentially); singleton components
    are independent bounded coordinates. Reusing a coordinate coalesces its coefficients, preserving
    dependencies between axes. [Sub_axis] contributes zero but retains its row-major stride, just as
    in the renderer. The resulting affine image must attain every integer from zero to the last
    cell, with no out-of-buffer addresses.

    Partial concat coordinates can describe a target slice (the other segments do not write that
    target). Mixing that slice with the whole concat, or two different slices of the same component,
    is refused. Unknown/static symbols and runtime extent guards are refused too. *)
let is_surjective (proj : Idx.projections) =
  let exception Unknown in
  (* Keep all proof arithmetic well inside the machine integer, including the dense-image helper's
     intermediate span/gcd additions. Overflow is a refusal, never evidence. *)
  let limit = Int.max_value / 4 in
  let magnitude x = if x < -limit || x > limit then raise Unknown else abs x in
  let add a b =
    let _ = magnitude a and _ = magnitude b in
    let c = a + b in
    ignore (magnitude c : int);
    c
  in
  let mul a b =
    let aa = magnitude a and bb = magnitude b in
    if aa <> 0 && bb > limit / aa then raise Unknown;
    a * b
  in
  try
    if Array.length proj.project_lhs <> Array.length proj.lhs_dims then raise Unknown;
    if not (List.is_empty proj.extent_syms) then raise Unknown;
    let total =
      Array.fold proj.lhs_dims ~init:1 ~f:(fun n d ->
          if d < 0 then raise Unknown;
          mul n d)
    in
    if total = 0 then true
    else begin
      let owner = ref (Map.empty (module Idx.Symbol)) in
      Array.iteri proj.components ~f:(fun i comp ->
          if List.is_empty comp then raise Unknown;
          List.iter comp ~f:(fun (d, sym) ->
              if d <= 0 || Map.mem !owner sym then raise Unknown;
              owner := Map.set !owner ~key:sym ~data:(i, d)));
      (* One coordinate choice per component: a full concatenation or one active segment. *)
      let choices = Hashtbl.create (module Int) in
      let widths = ref (Map.empty (module Idx.Symbol)) in
      let coordinate syms =
        let first = match syms with s :: _ -> s | [] -> raise Unknown in
        let i, _ = match Map.find !owner first with Some p -> p | None -> raise Unknown in
        let comp = proj.components.(i) in
        let all = List.map comp ~f:snd in
        if not (List.equal Idx.equal_symbol syms all || List.length syms = 1) then raise Unknown;
        List.iter syms ~f:(fun sym ->
            match Map.find !owner sym with Some (j, _) when i = j -> () | _ -> raise Unknown);
        (match Hashtbl.find choices i with
        | Some prev when not (List.equal Idx.equal_symbol prev syms) -> raise Unknown
        | Some _ -> ()
        | None -> Hashtbl.set choices ~key:i ~data:syms);
        let width =
          List.fold syms ~init:0 ~f:(fun n sym -> add n (snd (Map.find_exn !owner sym)))
        in
        widths := Map.set !widths ~key:first ~data:width;
        first
      in
      let terms = ref (Map.empty (module Idx.Symbol)) and offset = ref 0 and stride = ref 1 in
      let term c sym =
        terms := Map.update !terms sym ~f:(function None -> c | Some prev -> add prev c)
      in
      for ax = Array.length proj.project_lhs - 1 downto 0 do
        (match proj.project_lhs.(ax) with
        | Idx.Fixed_idx k -> offset := add !offset (mul !stride k)
        | Idx.Sub_axis -> ()
        | Idx.Iterator sym -> term !stride (coordinate [ sym ])
        | Idx.Concat syms -> term !stride (coordinate syms)
        | Idx.Affine { symbols; offset = k } ->
            offset := add !offset (mul !stride k);
            List.iter symbols ~f:(fun (c, sym) ->
                (* An affine term has no inactive-segment semantics in lowering. *)
                let i, _ = match Map.find !owner sym with Some p -> p | None -> raise Unknown in
                if List.length proj.components.(i) <> 1 then raise Unknown;
                term (mul !stride c) (coordinate [ sym ])));
        stride := mul !stride proj.lhs_dims.(ax)
      done;
      (* Without a flattened axis, lowering clamps each coordinate independently. Address
         cancellation across out-of-range axes must not erase those guards in this proof. *)
      if not (Array.exists proj.project_lhs ~f:(function Idx.Sub_axis -> true | _ -> false)) then
        Array.iteri proj.project_lhs ~f:(fun ax idx ->
            let bound symbols offset =
              List.fold symbols ~init:(offset, offset) ~f:(fun (lo, hi) (c, sym) ->
                  let w = Map.find_exn !widths (coordinate [ sym ]) in
                  let delta = mul c (w - 1) in
                  (add lo (min 0 delta), add hi (max 0 delta)))
            in
            let lo, hi =
              match idx with
              | Idx.Fixed_idx k -> (k, k)
              | Idx.Iterator sym -> bound [ (1, sym) ] 0
              | Idx.Affine { symbols; offset } -> bound symbols offset
              | Idx.Concat syms -> (0, Map.find_exn !widths (coordinate syms) - 1)
              | Idx.Sub_axis -> assert false
            in
            if lo < 0 || hi >= proj.lhs_dims.(ax) then raise Unknown);
      (* A product block with no available RHS emits no store. Complete independent concat
         coordinates alone therefore do not prove coverage of a sparse block matrix. Quantify over
         the bounded segment choices (not over cells): each target-coordinate choice needs an
         available producer; unused reduction components may provide an existential witness. *)
      if not (Array.is_empty proj.project_rhs) then begin
        let blocks =
          Option.value_or_thunk (product_blocks ~max:1024 proj.components) ~default:(fun () ->
              raise Unknown)
          |> List.map ~f:(fun block -> Array.of_list_rev block)
          |> List.filter ~f:(fun block ->
              Hashtbl.for_alli choices ~f:(fun ~key:i ~data:syms ->
                  List.mem syms block.(i) ~equal:Idx.equal_symbol))
        in
        let signature block =
          Array.to_list block |> List.filteri ~f:(fun i _ -> Hashtbl.mem choices i)
        in
        let selector =
          match
            Array.filter_map proj.project_lhs ~f:(function
              | Idx.Concat syms -> Some syms
              | _ -> None)
          with
          | [| syms |] when List.length syms = Array.length proj.project_rhs ->
              Some (Array.of_list syms)
          | _ -> None
        in
        let available block =
          let active s = Array.mem block s ~equal:Idx.equal_symbol in
          let bound s = (not (Map.mem !owner s)) || active s in
          Array.existsi proj.project_rhs ~f:(fun i idcs ->
              (match selector with None -> true | Some syms -> active syms.(i))
              && Array.for_all idcs ~f:(function
                | Idx.Iterator s -> bound s
                | Idx.Affine { symbols; _ } -> List.for_all symbols ~f:(fun (_, s) -> bound s)
                | Idx.Concat syms -> List.exists syms ~f:active
                | Idx.Fixed_idx _ | Idx.Sub_axis -> true))
        in
        let covered = List.filter blocks ~f:available |> List.map ~f:signature in
        if
          not
            (List.for_all blocks ~f:(fun block ->
                 List.mem covered (signature block) ~equal:(List.equal Idx.equal_symbol)))
        then raise Unknown
      end;
      let ranged =
        Map.to_alist !terms
        |> List.filter_map ~f:(fun (sym, c) ->
            let width = Map.find_exn !widths sym in
            if c = 0 || width = 1 then None else Some (c, (0, width - 1)))
      in
      ignore
        (List.fold ranged ~init:(magnitude !offset) ~f:(fun n (c, (_, hi)) ->
             add n (mul (magnitude c) hi))
          : int);
      match ap_of_form ~exact:true ranged !offset with
      | Some { ap_lo = 0; ap_hi; ap_step } -> ap_hi = total - 1 && (total = 1 || ap_step = 1)
      | _ -> false
    end
  with Unknown -> false

let is_injective (proj : Idx.projections) =
  let all_product_iterators = Set.of_list (module Idx.Symbol) (Idx.all_iterators proj) in
  let product_iterator_sets =
    Option.value_exn (product_blocks proj.Idx.components)
    |> List.map ~f:(Set.of_list (module Idx.Symbol))
  in
  (* Per-symbol loop width (range), derived from the product space. Symbols absent from the product
     space (e.g. static indices) default to range 1 and are treated as pinned/static. *)
  let symbol_range_map = Idx.iterator_sizes proj in
  let symbol_range s = Map.find symbol_range_map s |> Option.value ~default:1 in
  (* gh-133 Stage B: the affine LHS map must be injective over its non-static symbols (mixed-radix
     per-position criterion + whole-LHS pinning fixpoint). Previously any [Affine] position with
     more than one product iterator was rejected outright. *)
  let is_injective_mapping = Idx.affine_injective ~symbol_range proj.Idx.project_lhs in
  (* Symbols (product iterators only) appearing on the LHS, for the block-coverage check below. *)
  let lhs_symbols =
    Array.fold proj.Idx.project_lhs ~init:[] ~f:(fun syms idx ->
        match idx with
        | Idx.Iterator s -> s :: syms
        | Idx.Fixed_idx _ | Idx.Sub_axis -> syms
        | Idx.Affine { symbols; _ } ->
            List.filter_map symbols ~f:(fun (_coeff, s) ->
                Option.some_if (Set.mem all_product_iterators s) s)
            @ syms
        | Idx.Concat syms_list -> syms_list @ syms)
  in

  if not is_injective_mapping then false
  else
    let lhs_symbol_set = Set.of_list (module Idx.Symbol) lhs_symbols in
    (* For injectivity, each product iterator of a valid input block must map to at most one
       position *)
    let good, bad =
      List.partition_tf product_iterator_sets ~f:(Set.is_subset ~of_:lhs_symbol_set)
    in
    if List.is_empty good then false
    else List.for_all bad ~f:(fun s -> not @@ Set.is_subset ~of_:s lhs_symbol_set)

(** {2 Access records}

    The extraction target for [Low_level.affine_accesses] (gh-494 waypoint 1): each tensor-node
    access as an explicit affine relation — the enclosing loop box, the index map into the node's
    cells, and the program placement. ['tn] abstracts the tensor-node type to keep this module below
    [Tnode] in the dependency order. *)

(** gh-561: one component of an access's program position ({!field-a_path}). [Stmt] components are
    per-[Seq] statement indices as before; the other constructors encode {e intra-statement} order,
    which bare statement positions cannot express — an [If] body that is not a [Seq] used to share
    its condition's path, so a consumer ordering reads against writes by path aliased a guarded
    body's write with its own condition's read (the gh-554 round-3 bug). Constructor order is
    execution order, so the derived compare makes lexicographic path comparison program order: a
    statement's [Cond] ([If] condition) evaluates before its [Body], and a [Set]-family statement's
    [Rhs] (right-hand side and dynamic-index reads, including [Local_scope] bodies inlined there)
    executes before its [Write]. Every access path ends in [Cond], [Rhs] or [Write], and nothing
    extends a path past [Write] (writes have no interior), so a write's path is never a proper
    prefix of a read's. *)
type path_comp =
  | Stmt of int  (** Statement index at one [Seq] nesting level. *)
  | Arg of int
      (** A [Local_scope] occurrence's per-statement evaluation position: two scope bodies inlined
          into one statement's scalar tree extend {e distinct} bases, so their interior components
          never interleave (bare-bodied and [Seq]-bodied siblings used to collide — a later
          operand's [Stmt] sorted before an earlier operand's [Rhs]). Sibling positions are
          deliberately {e incomparable} in the visibility rule ([path_before]): evaluation order
          among one statement's operands is not modeled, so no cross-operand ordering is claimed.
          Codegen does order them (hoisted, a body after the siblings it reads, otherwise by
          [scope_id]), but that order is unobservable under the scope-purity contract — a body
          writes only scope locals ([Low_level.Local_scope], gh-ocannl-584) — so the two views agree
          rather than merely erring apart. *)
  | Cond  (** Inside an [If] statement's condition. *)
  | Body  (** Inside an [If] statement's guarded body. *)
  | Rhs  (** Inside a [Set]-family statement's right-hand side (or a [Set_local]'s). *)
  | Write  (** The [Set]-family or [Zero_out] statement's own write. *)
[@@deriving sexp_of, compare, equal]

(** Whether two accesses sit in the same [Set]-family statement — their paths agree above their
    final component (the write's [Write] against the statement's own direct [Rhs]/[Cond] reads;
    reads nested deeper, e.g. in a [Local_scope] body's statements, have longer paths and do not
    match). This is the path-level counterpart of the [a_stmt_write] subordination. *)
let same_statement p q =
  match (List.drop_last p, List.drop_last q) with
  | Some p', Some q' -> List.equal equal_path_comp p' q'
  | _ -> false

(** The path's leading [Stmt] component -- the index of its top-level statement -- or [None] when
    the whole routine is a single statement (its accesses' paths start with an intra-statement
    component; gh-ocannl-1451). A path component, not necessarily an index into [flat_lines]: a loop
    enclosing a sequence adds no component of its own. *)
let stmt_head = function Stmt h :: _ -> Some h | _ -> None

type 'tn access = {
  a_tn : 'tn;
  a_map : Idx.axis_index array;
      (** The affine map from the loop box into the node's cells. Empty and standing for every cell
          when [a_whole]. *)
  a_write : bool;
  a_dyn_axis : int option;
      (** The data-dependent axis of a dynamic gather/scatter ([Get_dynamic]/[Set_dynamic]'s
          [dyn_axis]); [None] for a static access. The map holds a placeholder there, so it is read
          through {!view} with [~dyn_axis] — that axis an [Unknown] coordinate, every other axis
          still known — never by interpreting the placeholder (gh-ocannl-1174). *)
  a_whole : bool;  (** A whole-node access ([Zero_out]). *)
  a_vec_last : bool;
      (** A vectorized write ([Set_from_vec]): the map is the base of a run of [a_vec_len]
          consecutive flat cells along the minor coordinate, not a single cell — viewed through
          {!vec_view}, never by writing a placeholder into the map. *)
  a_vec_len : int;
      (** The run length of a vectorized write along the minor axis; [0] unless [a_vec_last]. *)
  a_guarded : bool;  (** Under an [If] guard: executes conditionally, never a definite write. *)
  a_gated : bool;
      (** Under a SCALAR gate (gh-ocannl-1016): a read inside a [Where] arm or a gated operand
          ({!Ops.binop_conditionality} [Gated_second], {!Ops.ternop_conditionality}
          [Cond_and_one_arm]) — evaluated only when the gate selects it, a conditionality inside one
          statement that [a_guarded] (the [If] statement) does not carry. A [Local_scope] body under
          a gate clears it: its definition is hoisted out of the expression and executes
          unconditionally; one under a [Where] arm keeps it, since C_syntax renders the arm's
          definitions under the select's condition (gh-ocannl-2145). Always [false] for a write
          (statements are never gated). *)
  a_rmw : bool;
      (** The statement also reads [a_tn] on its right-hand side (an accumulation): the write
          carries a reduction dependence — an order-sensitive legality dimension (the determinism
          contract): a loop carrying only reduction edges may be reassociated (vectorized) under an
          explicit license, but never parallelized. *)
  a_val_syms : Idx.symbol list;
      (** Writes only: loop symbols the written value depends on syntactically (index symbols of rhs
          reads, embedded indices, dynamic-index sub-expressions). Direct dependence only — a chain
          through another node's cells is not tracked. *)
  a_stmt_write : Idx.axis_index array option;
      (** Reads only: the index map of the enclosing [Set]/[Set_from_vec]/[Set_dynamic] statement's
          write when the read occurs in that statement's right-hand side; [None] elsewhere ([If]
          conditions and [Local_scope] inner statements carry their own statements' writes), and
          [None] when the read's dynamic coordinate ([a_dyn_axis]) disagrees with the write's — one
          side static and the other dynamic, or two dynamic coordinates of different axes or runtime
          values — since a dynamic slot holds a placeholder, never a position (gh-ocannl-1244). The
          subject of the read-modify-write exemption ([Low_level.rmw_exempt]): matching by statement
          subordination rather than by program path, so a guarded body's write cannot alias its [If]
          condition's read (they share a path). *)
  a_loops : Loop_chain.t;
      (** Enclosing loops, outermost first, with inclusive iteration bounds and unique binders. *)
  a_path : path_comp list;
      (** Lexicographic program-order position: statement indices per [Seq] nesting level,
          interleaved with intra-statement components ({!path_comp}) at each statement the traversal
          descends into. *)
}
[@@deriving sexp_of]

(** {2 Statement effects}

    gh-ocannl-1016: the sibling view of {!type-access}, from the same walk
    ([Low_level.affine_relations]) — what a statement does that no tensor-node access carries. A
    "between two points, what else runs?" question is a query over the two lists: a tensor write is
    an access, everything else that can make code motion observable is a row here. Before the view,
    every such question re-walked the raw code with a hand-rolled variant of the same read, and each
    variant was where the next missed effect hid. *)

type 'tn local = { local_tn : 'tn; local_id : int } [@@deriving sexp_of]
(** A scope local's identity, as [Low_level.scope_id] spells it: the node naming the local and its
    scope id. Two locals are the same local only when both agree. *)

type 'tn effect_kind =
  | Local_write of 'tn local
      (** A [Set_local], or a [Scan_loop]'s carried-state initialization or per-iteration rotation:
          the scope local changes value. *)
  | Local_read of 'tn local
      (** A [Get_local], or a [Scan_loop]'s per-iteration rotation reading the carried [next]
          (gh-ocannl-1050): the half of a scope body's inputs no tensor-node access carries. *)
  | Local_declare  (** A [Declare_local]: a statement-level local comes into scope. *)
  | Scope_body
      (** A [Local_scope] occurrence: its body's statements run at this position, hoisted ahead of
          the statement whose expression holds it, unconditionally under a gate and under the
          condition of a [Where] arm holding it (gh-ocannl-2145). The body's own accesses and
          effects are rows too, under the path this row names ({!in_scope_body}). *)
  | Barrier  (** A [Workgroup_barrier]. *)
  | Staged  (** [Staged_compilation]: opaque code, whose accesses are not enumerated at all. *)
  | Mma
      (** A [Tile_mma]: its [fallback]'s accesses stand for its footprint, but the construct itself
          is emitted as one tensor-core operation — a code-motion barrier, not the loop nest the
          fallback spells. *)
  | Merge_read of 'tn
      (** A read of the merge buffer sourced from the node ([Get_merge_buffer]): a separate,
          transient input — not an access of the node's own buffer, which is why it is no
          {!type-access}. *)
[@@deriving sexp_of]

type 'tn statement_effect = {
  e_kind : 'tn effect_kind;
  e_loops : Loop_chain.t;  (** Enclosing loops, outermost first, as {!field-a_loops}. *)
  e_guarded : bool;  (** Under an [If] guard, as {!field-a_guarded}. *)
  e_gated : bool;
      (** Under a scalar gate, as {!field-a_gated}: only a [Merge_read] or a [Local_read] can be; a
          [Scope_body] is not, its body being hoisted out of the gate. *)
  e_path : path_comp list;
      (** The program position, in the components of {!field-a_path}: a statement-shaped effect
          (every kind but [Scope_body], [Merge_read] and [Local_read]) sits at its statement's
          [Write] — a [Set_local]'s right-hand-side reads at the same statement's [Rhs] order before
          it; a [Merge_read] or [Local_read] at its reading expression's position, like a read
          access (a scan rotation's read of [next] at the rotation's [Rhs]); a [Scope_body] at the
          base its body's rows extend (the [Arg] component). *)
}
[@@deriving sexp_of]

(** Whether every enclosing loop of an access or effect executes: a row under a dead loop
    ([to_ < from_]) never happens. *)
let loops_live (loops : Loop_chain.t) : bool =
  List.for_all (Loop_chain.to_alist loops) ~f:(fun (_, (lo, hi)) -> hi >= lo)

(** Whether a path lies inside a [Local_scope] body (it crosses an [Arg] component). *)
let in_scope_body (path : path_comp list) : bool =
  List.exists path ~f:(function Arg _ -> true | _ -> false)

(** [within_statement ~write path]: whether [path] lies inside the [Set]-family statement whose own
    write sits at [write] — its right-hand side, the [Local_scope] bodies inlined there, or the
    write itself. [false] when [write] is not a write position. *)
let within_statement ~(write : path_comp list) (path : path_comp list) : bool =
  match (List.drop_last write, List.last write) with
  | Some base, Some Write -> List.is_prefix path ~prefix:base ~equal:equal_path_comp
  | _ -> false

(** Whether two accesses (of the same node) can touch a common cell, each access taken over its
    whole loop box — the two sides' iterations paired independently, including iterations of loops
    the sides share (the accesses need not be simultaneous, so a shared loop's symbol varies
    independently between one side's visit and the other's). Symbols bound by neither side's loops
    (static indices) are shared parameters, equal on both sides, bounded by [static_range] when
    known. Each side's loop symbols range over that side's own bounds, so a symbol both sides bind
    with different bounds keeps both ({!pair_conflict}'s per-side ranges). [dims] is the node's
    (physical) dims, which the coordinate view reads flattened indices against. Conservative:
    [false] only when {!pair_conflict} proves disjointness. A dynamic access's data-dependent axis
    is an [Unknown] coordinate of its view (gh-ocannl-1174), so disjointness is decided from the
    coordinates both sides know — a gather's rows never meet another column, whatever row the data
    names. A vectorized access is the base of a [Run] of flat cells, as [Schedule.query_view] states
    it: its minor coordinate is [Unknown] when its own loop bounds prove the run stays inside it,
    the whole map otherwise. Whole-node accesses count as overlapping. *)
let may_touch_same_cell ?(static_range = fun _ -> None) ~dims (a : 'tn access) (b : 'tn access) :
    bool =
  if a.a_whole || b.a_whole then true
  else
    (* Each side's own loop bounds, the static range beyond them: they range the side's symbols in
       the pair solver and prove its run's no-spill in the view. *)
    let side_range (x : 'tn access) =
      let own = Loop_chain.ranges x.a_loops in
      fun s -> match Loop_ranges.find own s with Some _ as r -> r | None -> static_range s
    in
    let side_view (x : 'tn access) =
      view ~range:(side_range x) ?dyn_axis:x.a_dyn_axis
        ?vec:(if x.a_vec_last then Some (Run x.a_vec_len) else None)
        ~dims x.a_map
    in
    let dup_left s = Loop_chain.mem a.a_loops s in
    let dup_right s = Loop_chain.mem b.a_loops s in
    match
      pair_conflict ~left_range:(side_range a) ~right_range:(side_range b) ~dup_left ~dup_right
        ~pairs:[] ~left:(side_view a) ~right:(side_view b)
    with
    | Disjoint -> false
    | Same_thread | Cross_thread _ -> true

(** {2 The containment query}

    [read_covered_before ~read ~writes ()]: is every cell the [read] access can touch necessarily
    written before the read executes — the dominance side of dependence analysis, and the fifth
    decision procedure (gh-494 waypoint 2). Unlike the ∃-flavored {!pair_conflict} (negated to prove
    disjointness), containment is a ∀∃ query — for every read instance there must exist a covering
    write instance — so the variable treatment differs: the read's own loop symbols are universal, a
    write's own loop symbols (below the loops common with the read) are existential, and symbols
    shared by both sides (common enclosing loops, thread identity under [?thread], static indices)
    are parameters that must cancel per axis. A residual parameter on the write side declines that
    write (it would pin the write to one parameter value, or — for a common loop — refer to other
    iterations of that loop); a residual common-loop or static parameter on the read side is soundly
    universalized over its range; a residual thread parameter on the read side declines against a
    thread-bound write (the thread would read a cell another thread wrote), but universalizes
    against a write not under that thread loop — such a write executes redundantly on every thread,
    so each thread's copy receives it.

    Visibility is same-common-iteration program order: a write is usable when its statement path is
    lexicographically before the read's, and coverage is proven within the current iteration of the
    common enclosing loops (the write's whole subtree, including its own inner loops, has then
    executed). Loop-carried coverage — a read covered only by earlier iterations of a shared loop —
    is declined, conservatively.

    Accesses are read through their coordinate views. An [Unknown] read coordinate — a dynamic
    gather's row (gh-ocannl-1174) — is one more universal variable over the coordinate's extent, so
    the gather is covered exactly when the prior writes cover every row at the cells its known
    coordinates name; an [Unknown] write coordinate (a scatter's row) declines that write.

    With [?thread] naming the parallel (thread-identity) symbols, [`Covered] proves the cell side of
    the per-thread-copy transform: the thread reads only cells it wrote itself, earlier in its own
    serial chunk. For reads covered within the same top-level statement that also proves the VALUE
    correct — chunks are serially contiguous there, so the thread's own write is the serial
    last-writer. A cross-statement covering write needs a side condition the caller must supply:
    other chunks of the writing statement run serially after the reader's own chunk, so the values
    coincide only when the written value cannot vary across the chunks writing the same cell — every
    thread symbol feeding the value ([a_val_syms]) must also pin the written cell (appear in the
    write's map).

    Guarded writes are the caller's choice: include them to mirror guards-taken analyses
    ([Low_level.trace_node_facts] and the coverage queries take guards unconditionally), pre-filter
    [a_guarded] for execution-accurate coverage. [writes] must be accesses of the same node as
    [read]. *)

(* r ⊆ w, where w is dense. *)
let ap_subset r w =
  r.ap_lo >= w.ap_lo && r.ap_hi <= w.ap_hi
  &&
  if w.ap_step = 0 then r.ap_lo = r.ap_hi
  else (r.ap_lo - w.ap_lo) % w.ap_step = 0 && r.ap_step % w.ap_step = 0

(* The contiguous run of r's lattice indices k (cell [r.ap_lo + k * r.ap_step]) that dense w covers;
   [None] when w's lattice does not include r's points wholesale. *)
let ap_covered_chunk r w : (int * int) option =
  let k_max = if r.ap_step = 0 then 0 else (r.ap_hi - r.ap_lo) / r.ap_step in
  let k_of v = if r.ap_step = 0 then 0 else (v - r.ap_lo) / r.ap_step in
  if w.ap_step = 0 then
    if
      w.ap_lo >= r.ap_lo && w.ap_lo <= r.ap_hi
      && (r.ap_step = 0 || (w.ap_lo - r.ap_lo) % r.ap_step = 0)
    then
      let k = k_of w.ap_lo in
      Some (k, k)
    else None
  else if (r.ap_lo - w.ap_lo) % w.ap_step = 0 && r.ap_step % w.ap_step = 0 then
    let k_lo =
      if r.ap_step = 0 then if w.ap_lo <= r.ap_lo then 0 else 1
      else max 0 (ceil_div (w.ap_lo - r.ap_lo) r.ap_step)
    and k_hi =
      if r.ap_step = 0 then if w.ap_hi >= r.ap_lo then 0 else -1
      else min k_max (floor_div (w.ap_hi - r.ap_lo) r.ap_step)
    in
    if k_lo <= k_hi then Some (k_lo, k_hi) else None
  else None

(** Whether the runs of a vectorized access ([a_vec_last]) are pairwise disjoint in the node's flat
    cell space — the access then touches exactly [base image * a_vec_len] distinct cells
    (gh-ocannl-578). Sufficient conditions on the minor coordinate of the access's view (the
    innermost non-unit axis with the unit axes after it, and a flattened [Sub_axis] run before it —
    stride 1, which the run moves along; [dims] are the node's dims): it is known with every
    symbol's range known from [a_loops]; every run stays within it ([lo >= 0] and
    [hi + a_vec_len <= size] — a spilling run could overlap a base in the next row); and any two
    attained base values differ by a multiple of the coefficient gcd [g] with [g >= a_vec_len] (or
    the coordinate is constant, [g = 0]). Distinct base cells then differ either in an outer
    coordinate — disjoint runs, since none spills — or by at least a run length along the minor one.
    Conservative: [false] when any condition is not proved. *)
let vec_runs_disjoint ~dims (a : 'tn access) : bool =
  a.a_vec_last
  && Array.length a.a_map > 0
  &&
  match split_minor (view ~dims a.a_map) with
  | _, Unknown _ -> false
  | _, Known { size; terms; offset; _ } -> (
      let ranged =
        List.map terms ~f:(fun (c, s) ->
            Option.map (Loop_chain.find a.a_loops s) ~f:(fun r -> (c, r)))
        |> Option.all
      in
      match ranged with
      | None -> false
      | Some cts ->
          let lo, hi =
            List.fold cts ~init:(offset, offset) ~f:(fun (lo, hi) (c, (vlo, vhi)) ->
                (lo + min (c * vlo) (c * vhi), hi + max (c * vlo) (c * vhi)))
          in
          let g = List.fold cts ~init:0 ~f:(fun g (c, _) -> gcd g c) in
          lo >= 0 && hi + a.a_vec_len <= size && (g = 0 || g >= a.a_vec_len))

(* Exact box-union coverage of the lattice box [target] (inclusive per-axis bounds) by [boxes] (each
   one inclusive bound pair per axis), by coordinate-compression sweep: the first axis is cut at
   every box boundary, and the boxes spanning an elementary strip recurse on the remaining axes.
   [?budget] bounds the number of strips visited; exhausting it answers [false] (no proof). *)
let boxes_cover ?budget (target : (int * int) list) (boxes : (int * int) list list) : bool =
  let exception Exhausted in
  let spend () =
    Option.iter budget ~f:(fun b ->
        Int.decr b;
        if !b < 0 then raise Exhausted)
  in
  let rec go (target : (int * int) list) (boxes : (int * int) list list) =
    spend ();
    match target with
    | [] -> not (List.is_empty boxes)
    | (lo, hi) :: rest_t ->
        if lo > hi then true
        else
          let cuts =
            lo :: List.concat_map boxes ~f:(function (bl, bh) :: _ -> [ bl; bh + 1 ] | [] -> [])
            |> List.filter ~f:(fun x -> x >= lo && x <= hi)
            |> List.dedup_and_sort ~compare:Int.compare
          in
          List.for_all cuts ~f:(fun x ->
              let spanning =
                List.filter_map boxes ~f:(function
                  | (bl, bh) :: rest when bl <= x && x <= bh -> Some rest
                  | _ -> None)
              in
              go rest_t spanning)
  in
  try go target boxes with Exhausted -> false

let read_covered_before ?(thread = fun _ -> false) ?(static_range = fun _ -> None) ~dims
    ~(read : 'tn access) ~(writes : 'tn access list) () : [ `Covered | `Unknown of string ] =
  let exception Fail of string in
  let path_before p q =
    (* Lexicographic order over {!path_comp} is program order (gh-561): intra-statement components
       order an [If] condition before its guarded body and a statement's rhs (including
       [Local_scope] bodies inlined there) before its own write — the case that used to need a
       prefix-exclusion hack, since an enclosing write's bare statement position was a prefix of its
       rhs body's positions. A write's path can no longer be a proper prefix of a read's (every
       write path ends in [Write], which nothing extends). The one non-lexicographic rule: paths
       diverging at sibling [Arg] positions are incomparable — evaluation order among one
       statement's inlined scope bodies is not modeled, so a write there proves nothing about reads
       in a sibling operand. Scope purity (gh-ocannl-584) is what keeps that free of cost: a body
       writes only scope locals, so the incomparable case carries no tensor write to decline in the
       first place. *)
    let rec before p q =
      match (p, q) with
      | [], [] | _ :: _, [] -> false
      | [], _ :: _ -> true
      | a :: p', b :: q' -> (
          if equal_path_comp a b then before p' q'
          else match (a, b) with Arg _, Arg _ -> false | _ -> compare_path_comp a b < 0)
    in
    before p q
  in
  let known = function Known k -> Some (k.terms, k.offset) | Unknown _ -> None in
  try
    if read.a_whole || read.a_vec_last then raise (Fail "uninterpretable read kind");
    let read_view = view ?dyn_axis:read.a_dyn_axis ~dims read.a_map in
    let usable = List.filter writes ~f:(fun w -> w.a_write && path_before w.a_path read.a_path) in
    if List.is_empty usable then raise (Fail "no prior writes");
    if List.exists usable ~f:(fun w -> w.a_whole) then `Covered
    else begin
      let read_range s = Loop_chain.find read.a_loops s in
      (* Per write: per-coordinate relation to the read's cells, in the common coordinate frame of
         the two views and the residual frame left by parameter cancellation. [None] = this write
         proves nothing. *)
      let analyze (w : 'tn access) :
          (string * ap array * [ `Full | `Chunk of int * int | `Nope ] array) option =
        let exception Skip in
        try
          (* Extend a vectorized write's base along its final coordinate below. Keep the
             minor-coordinate frame only when the run cannot carry into the outer coordinates. *)
          let w_view =
            let v = view ?dyn_axis:w.a_dyn_axis ~dims w.a_map in
            if w.a_vec_last then
              let range s =
                match Loop_chain.find w.a_loops s with
                | Some _ as bounds -> bounds
                | None -> static_range s
              in
              match vec_run_frame ~range ~len:w.a_vec_len v with
              | Some (frame, _) -> frame
              | None ->
                  (* A one-lane tail still shares the body's frame after trailing unit axes have
                     been folded into the minor coordinate. *)
                  let outer, minor = split_minor v in
                  Array.append outer [| minor |]
            else v
          in
          let r_view, w_view =
            match common_frame [ read_view; w_view ] with
            | Some [ r; w ] -> (r, w)
            | _ -> raise Skip
          in
          let rank = Array.length r_view in
          let read_loops = Loop_chain.to_alist read.a_loops
          and w_loops = Loop_chain.to_alist w.a_loops in
          let c_len =
            let rec go n rl wl =
              match (rl, wl) with
              | (s1, b1) :: rt, (s2, b2) :: wt
                when Idx.equal_symbol s1 s2 && [%equal: int * int] b1 b2 ->
                  go (n + 1) rt wt
              | _ -> n
            in
            go 0 read_loops w_loops
          in
          let common = List.map (List.take read_loops c_len) ~f:fst in
          let is_common s = List.mem common s ~equal:Idx.equal_symbol in
          let w_own_loops = List.drop w_loops c_len in
          let w_own_range s = List.Assoc.find w_own_loops s ~equal:Idx.equal_symbol in
          (* Existential symbols used so far, per write: a symbol tying two axes of the write makes
             the per-axis image factorization an overapproximation of the written set — unsound on
             the superset side — so reuse declines the write. *)
          let used_exist = ref [] in
          let sig_parts = ref [] in
          let vec_axis = if w.a_vec_last then rank - 1 else -1 in
          let r_aps = Array.create ~len:rank { ap_lo = 0; ap_hi = 0; ap_step = 0 } in
          let rels =
            Array.init rank ~f:(fun p ->
                match known w_view.(p) with
                | None -> raise Skip
                | Some (wts, wo) -> (
                    (* An unknown read coordinate — a dynamic axis, or a group the common frame
                       merged with an unknown part — is one more universal variable, ranging over
                       the coordinate's whole extent (coordinates are in bounds, {!type-coord}): a
                       write covers it only by covering every value. An unknown WRITE coordinate
                       proves nothing (a scatter's row is not a definite cell). *)
                    let rts, ro, r_unknown =
                      match r_view.(p) with
                      | Known k -> (k.terms, k.offset, [])
                      | Unknown { size; _ } -> ([], 0, [ (1, (0, size - 1)) ])
                    in
                    (* Split each side into shared-parameter terms and own terms. *)
                    let shared_of side_own_range (c, s) =
                      if thread s || is_common s || Option.is_none (side_own_range s) then
                        Either.First (c, s)
                      else Either.Second (c, s)
                    in
                    let r_shared, r_own = List.partition_map rts ~f:(shared_of read_range) in
                    (* A read-own symbol is one of the read's loops below the common prefix. *)
                    let r_own =
                      List.map r_own ~f:(fun (c, s) ->
                          match read_range s with
                          | Some b -> (c, b)
                          | None -> raise Skip (* cannot happen: partition used read_range *))
                    in
                    let w_shared, w_own = List.partition_map wts ~f:(shared_of w_own_range) in
                    let w_own =
                      List.map w_own ~f:(fun (c, s) ->
                          match w_own_range s with
                          | Some b ->
                              if List.mem !used_exist s ~equal:Idx.equal_symbol then raise Skip;
                              used_exist := s :: !used_exist;
                              (c, s, b)
                          | None -> raise Skip)
                    in
                    (* Cancel parameters matched by coefficient; residuals: write side declines,
                       read side universalizes over its range when one is known. *)
                    let w_par = ref w_shared in
                    let r_resid =
                      List.filter_map r_shared ~f:(fun (c, s) ->
                          match
                            List.findi !w_par ~f:(fun _ (c', s') -> Idx.equal_symbol s s' && c = c')
                          with
                          | Some (i, _) ->
                              w_par := List.filteri !w_par ~f:(fun j _ -> j <> i);
                              None
                          | None -> Some (c, s))
                    in
                    if not (List.is_empty !w_par) then raise Skip;
                    let r_univ =
                      List.map r_resid ~f:(fun (c, s) ->
                          (* A residual thread parameter declines only against a thread-bound write
                             (the thread would read a cell another thread wrote); a write not under
                             the thread loop executes redundantly on every thread — each thread's
                             copy receives it — so the read side universalizes. *)
                          if thread s && Loop_chain.mem w.a_loops s then raise Skip;
                          match
                            if is_common s || thread s then read_range s else static_range s
                          with
                          | Some b -> (c, b)
                          | None -> raise Skip)
                    in
                    (* Fold width-1 ranges into offsets; drop zero-width... widths >= 1 always. *)
                    let fold_const terms off =
                      List.fold terms ~init:([], off) ~f:(fun (ts, off) (c, (lo, hi)) ->
                          if lo = hi then (ts, off + (c * lo)) else ((c, (lo, hi)) :: ts, off))
                    in
                    let r_terms, r_off = fold_const (r_own @ r_univ @ r_unknown) ro in
                    let w_terms, w_off =
                      fold_const (List.map w_own ~f:(fun (c, _, b) -> (c, b))) wo
                    in
                    sig_parts :=
                      (p, List.sort r_resid ~compare:[%compare: int * Idx.symbol]) :: !sig_parts;
                    let r_ap = Option.value_exn (ap_of_form ~exact:false r_terms r_off) in
                    r_aps.(p) <- r_ap;
                    let w_ap =
                      match ap_of_form ~exact:true w_terms w_off with
                      | None -> None
                      | Some w_ap when p = vec_axis ->
                          (* The vectorized run extends the base progression along the minor axis;
                             contiguous only when runs at least abut. *)
                          let len = w.a_vec_len in
                          if w_ap.ap_step = 0 then
                            Some { ap_lo = w_ap.ap_lo; ap_hi = w_ap.ap_lo + len - 1; ap_step = 1 }
                          else if w_ap.ap_step <= len then
                            Some { ap_lo = w_ap.ap_lo; ap_hi = w_ap.ap_hi + len - 1; ap_step = 1 }
                          else None
                      | some -> some
                    in
                    match w_ap with
                    | None -> `Nope
                    | Some w_ap -> (
                        if ap_subset r_ap w_ap then `Full
                        else
                          match ap_covered_chunk r_ap w_ap with
                          | Some (kl, kh) -> `Chunk (kl, kh)
                          | None -> `Nope)))
          in
          (* The residual coordinate frame: which parameters were cancelled vs. universalized shifts
             what the chunk indices mean, so unionable writes must agree on the coordinate grouping,
             the residual parameter lists and the resulting read-side progressions. *)
          let signature =
            Sexp.to_string
              ([%sexp_of: int list * (int * (int * Idx.symbol) list) list * ap array]
                 ( Array.to_list (Array.map r_view ~f:coord_span),
                   List.sort !sig_parts ~compare:(fun (p, _) (q, _) -> Int.compare p q),
                   r_aps ))
          in
          Some (signature, r_aps, rels)
        with Skip -> None
      in
      let analyzed = List.filter_map usable ~f:analyze in
      if
        List.exists analyzed ~f:(fun (_, _, rels) ->
            Array.for_all rels ~f:(function `Full -> true | _ -> false))
      then `Covered
      else begin
        (* Union rule: writes sharing a residual frame contribute product boxes of per-axis chunks
           (sound: per-axis independence of each write's existentials makes its image the product of
           its per-axis sets); exact box-union coverage of the read's lattice box by
           coordinate-compression sweep — the first axis is cut at every box boundary, boxes
           spanning an elementary strip recurse on the remaining axes. This is what covers padded
           tensors (margin strips plus the interior tile the box) and literal initializations
           (pointwise writes tile it). *)
        let by_sig = Hashtbl.create (module String) in
        List.iter analyzed ~f:(fun ((s, _, _) as a) -> Hashtbl.add_multi by_sig ~key:s ~data:a);
        let union_covers group =
          match group with
          | [] -> false
          | (_, r_aps, _) :: _ ->
              let k_max r = if r.ap_step = 0 then 0 else (r.ap_hi - r.ap_lo) / r.ap_step in
              let target = Array.to_list (Array.map r_aps ~f:(fun r -> (0, k_max r))) in
              let boxes =
                List.filter_map group ~f:(fun (_, r_aps', rels) ->
                    Array.to_list
                      (Array.mapi rels ~f:(fun p rel ->
                           match rel with
                           | `Full -> Some (0, k_max r_aps'.(p))
                           | `Chunk (kl, kh) -> Some (kl, kh)
                           | `Nope -> None))
                    |> Option.all)
              in
              boxes_cover target boxes
        in
        if Hashtbl.exists by_sig ~f:union_covers then `Covered
        else
          raise
            (Fail
               (Printf.sprintf "read cells not covered by prior writes (read %s)"
                  (String.concat_array ~sep:"," (Array.map read.a_map ~f:axis_index_to_string))))
      end
    end
  with Fail witness -> `Unknown witness

(** {2 The union-covering query}

    [union_covers_box writes]: whether the accesses together touch every cell of their node, each as
    its symbols range over its own bounds ([range], [None] for a symbol with no known range) — the
    definite-coverage companion of {!covers_box} for a node written piecewise (gh-ocannl-1795), with
    no exactly-once promise. Sound and conservative: an access is evidence only where its written
    set is proved to be a box, and [false] means "not proved".

    The views are re-coarsened to their common frame ({!common_frame}); maps of different ranks
    answer [false]. Each coordinate's image is the exact progression of its linear form
    ([ap_of_form ~exact:true]; width-1 symbols fold into the offset), admitted when it is a single
    cell or a contiguous run, and clipped to the coordinate's extent. The product of those images is
    the access's written set only when no varying symbol occurs in two coordinates — a diagonal
    [x[i; i]] has a full-sized bounding box and an off-diagonal hole — so such an access proves
    nothing, as does one with an [Unknown] coordinate, an unranged symbol, a strided image, an empty
    range (a dead loop) or a magnitude beyond [2^30]. The admitted boxes are decided by
    {!boxes_cover} with a strip budget; exhausting it, or more than [max_boxes] accesses, answers
    [false]. *)
let union_covers_box ?(max_boxes = 4096) ?(budget = 1_000_000)
    (writes : ((Idx.symbol -> (int * int) option) * coord array) list) : bool =
  if List.is_empty writes || List.length writes > max_boxes then false
  else
    match common_frame (List.map writes ~f:snd) with
    | None -> false
    | Some views ->
        let limit = 1 lsl 30 in
        let small x = x >= -limit && x <= limit in
        let box_of (range, view) : (int * int) list option =
          let exception Decline in
          try
            let varying = ref [] in
            let interval = function
              | Unknown _ -> raise Decline
              | Known { size; terms; offset; _ } -> (
                  if not (small offset && small size) then raise Decline;
                  let offset = ref offset in
                  let terms =
                    List.filter_map terms ~f:(fun (c, s) ->
                        match range s with
                        | None -> raise Decline
                        | Some (lo, hi) ->
                            if lo > hi || not (small c && small lo && small hi) then raise Decline;
                            if lo = hi then (
                              offset := !offset + (c * lo);
                              None)
                            else (
                              if List.mem !varying s ~equal:Idx.equal_symbol then raise Decline;
                              varying := s :: !varying;
                              Some (c, (lo, hi))))
                  in
                  match ap_of_form ~exact:true terms !offset with
                  | Some { ap_lo; ap_hi; ap_step } when ap_step <= 1 ->
                      let lo = max ap_lo 0 and hi = min ap_hi (size - 1) in
                      if lo > hi then raise Decline else (lo, hi)
                  | _ -> raise Decline)
            in
            Some (Array.to_list (Array.map view ~f:interval))
          with Decline -> None
        in
        let boxes = List.filter_map (List.zip_exn (List.map writes ~f:fst) views) ~f:box_of in
        let target =
          match views with
          | [] -> []
          | v :: _ ->
              Array.to_list
                (Array.map v ~f:(function Known { size; _ } | Unknown { size; _ } -> (0, size - 1)))
        in
        boxes_cover ~budget:(ref budget) target boxes

(** {2 Crosscheck}

    Config [legality_crosscheck]: when enabled, the call sites swapped onto the queries also run the
    legacy procedural analysis and compare. A query stricter than the procedural answer raises —
    either a query precision regression or a latent unsoundness of the procedural rule, both needing
    eyes. A query more permissive than the procedural answer is the expected precision gain, logged
    to stderr for review. *)

let crosscheck_enabled = lazy (Utils.get_global_flag ~default:false ~arg_name:"legality_crosscheck")

let crosscheck ~site ~context ~(procedural_safe : unit -> bool) ~query_safe ~witness =
  if Lazy.force crosscheck_enabled && Bool.(procedural_safe () <> query_safe) then
    if not query_safe then
      invalid_arg
        (Printf.sprintf
           "Affine.crosscheck %s: the procedural analysis accepts but the affine query declines \
            (%s) — query precision regression or latent procedural unsoundness; context: %s"
           site witness context)
    else
      Stdio.eprintf
        "[legality_crosscheck] %s: the affine query accepts where the procedural analysis \
         declined; context: %s\n\
         %!"
        site context
