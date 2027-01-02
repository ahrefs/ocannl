open Base
module Idx = Indexing

(** {2 The pair-conflict query} *)

type var = Shared of Idx.symbol | Left_v of Idx.symbol | Right_v of Idx.symbol
[@@deriving compare, sexp_of]

module Var = struct
  module T = struct
    type t = var [@@deriving compare, sexp_of]
  end

  include T
  include Comparator.Make (T)
end

type verdict = Disjoint | Same_thread | Cross_thread of string [@@deriving sexp_of]

let rec gcd a b = if b = 0 then abs a else gcd b (Int.rem a b)

(* Rounded division by [b > 0] from the truncated quotient and remainder: no intermediate leaves the
   integer ([(a + b - 1) / b] wraps for [a] near [max_int]). *)
let floor_div a b =
  let q = a / b in
  if Int.rem a b < 0 then q - 1 else q

let ceil_div a b =
  let q = a / b in
  if Int.rem a b > 0 then q + 1 else q

(** {2 The coordinate view} *)

(* Where [Sub_axis] runs come from: [Row]'s strided projection makes every axis but the innermost
   non-unit one a [Sub_axis] (lowering's flat stores), and [Indexing.reflect_projection] and the
   renderers' Horner sum give it a zero offset contribution while keeping its stride. The index of a
   [Known] group is the component after the run, whose stride is the group's innermost stride, so
   the coordinate IS the flattened index. *)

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

(* The coordinates [cs] (outermost first) as one: [Known] only when every part is and every
   composition product/sum/coalescing fits in [int], with the parts composed mixed-radix — [Σ_i
   (Π_{j>i} size_j)·idx_i]. [None] when the extent product [Π size_i] itself overflows [int]: even
   an [Unknown] coordinate carries an extent that coverage queries trust, so an unrepresentable size
   must decline at the caller rather than wrap or fabricate a bound. *)
let merge (cs : coord list) : coord option =
  let ( let* ) x f = Option.bind x ~f in
  let module C = Idx.Checked.Int in
  let span = List.fold cs ~init:0 ~f:(fun n c -> n + coord_span c) in
  let* size =
    List.fold cs ~init:(Some 1) ~f:(fun acc c ->
        let* n = acc in
        C.mul n (coord_size c))
  in
  let composed =
    List.fold cs
      ~init:(Some ([], 0))
      ~f:(fun acc c ->
        match (acc, c) with
        | Some (terms, offset), Known k ->
            let* scaled_terms =
              List.map terms ~f:(fun (co, s) ->
                  Option.map (C.mul co k.size) ~f:(fun co' -> (co', s)))
              |> Option.all
            in
            let* scaled_offset = C.mul offset k.size in
            let* new_offset = C.add scaled_offset k.offset in
            Some (scaled_terms @ k.terms, new_offset)
        | _ -> None)
  in
  match composed with
  | Some (terms, offset) -> (
      match Idx.coalesce_affine_terms_opt terms with
      | Some terms -> Some (Known { span; size; terms; offset })
      | None -> Some (Unknown { span; size }))
  | None -> Some (Unknown { span; size })

(* The minor coordinate a vector run moves along: the group holding the innermost axis of extent [>
   1] merged with every (unit-extent) group after it — stride 1, so a run of [len] consecutive flat
   cells from base [v] is [v .. v + len - 1] of it while it does not spill. *)
let split_minor (v : coord array) : (coord array * coord) option =
  let k = Array.length v in
  let m =
    Option.value ~default:0
      (Array.fold v ~init:(0, None) ~f:(fun (i, last) c ->
           (i + 1, if coord_size c > 1 then Some i else last))
      |> snd)
  in
  Option.map
    (merge (Array.to_list (Array.sub v ~pos:m ~len:(k - m))))
    ~f:(fun minor -> (Array.sub v ~pos:0 ~len:m, minor))

(* Whether a run of [len] consecutive flat cells starting at the [minor] coordinate stays inside it
   for every symbol in [range], or nothing lies outside it ([outer] is empty): the run cannot carry
   into an outer coordinate. *)
let run_stays_in_minor ~range ~len outer minor =
  Array.is_empty outer
  ||
  match minor with
  | Known k -> (
      match Idx.affine_range ~range (k.terms, k.offset) with
      (* [k.size - len], not [hi + len]: both are non-negative, so the bound cannot wrap. *)
      | Bounded (lo, hi) -> lo >= 0 && hi <= k.size - len
      | Unbounded | Overflow -> false)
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
    match split_minor v with
    | None -> Array.map v ~f:to_unknown
    | Some (outer, minor) -> (
        let no_spill () = run_stays_in_minor ~range ~len outer minor in
        let opaque () =
          if no_spill () then Array.append outer [| to_unknown minor |]
          else
            match merge (Array.to_list v) with
            | Some merged -> [| to_unknown merged |]
            | None -> Array.map v ~f:to_unknown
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
                    size = ceil_div k.size len;
                    terms = List.map k.terms ~f:(fun (c, s) -> (c / len, s));
                    offset = k.offset / len;
                  };
              |]
        | _ -> opaque ())

(* Checked extent product of physical axes [lo .. hi] of [dims]. *)
let checked_extent_product ~(dims : Idx.Dims.t) lo hi : int option =
  let rec go a p =
    if a > hi then Some p
    else Option.bind (Idx.Checked.Int.mul p (Idx.Dims.get dims a)) ~f:(go (a + 1))
  in
  go lo 1

(* Single owner of [Sub_axis] run grouping and checked group extents, shared by {!view} (which falls
   back to per-physical-axis [Unknown] on [None]) and {!checked_axis_extents} (an [Error] on
   [None]). Calls [f ~lo ~hi ~idx ~extent] for every non-[Sub_axis] component ending a run [lo ..
   hi], and returns the index of the first trailing [Sub_axis] (or [Index_vec.length idcs] when
   none). *)
let iter_flattened_groups ~(dims : Idx.Dims.t) (idcs : Idx.Index_vec.t)
    ~(f : lo:int -> hi:int -> idx:Idx.axis_index -> extent:int option -> unit) : int =
  let run_start = ref 0 in
  Idx.Index_vec.iteri idcs ~f:(fun a idx ->
      match idx with
      | Idx.Sub_axis -> ()
      | _ ->
          let lo = !run_start in
          f ~lo ~hi:a ~idx ~extent:(checked_extent_product ~dims lo a);
          run_start := a + 1);
  !run_start

let view ?(range = fun _ -> None) ?dyn_axis ?vec ~(dims : Idx.Dims.t) (idcs : Idx.Index_vec.t) :
    coord array =
  let n = Idx.Dims.length dims in
  (* A map shorter than the node addresses what the renderers' Horner sum over its own length
     addresses: the missing trailing axes contribute nothing, which is index 0 of each exactly when
     their extents are 1 (an empty map — a scalar node's, or a whole-node placeholder — is cell 0 in
     every case). Any other rank mismatch is not a map of this node's cells: nothing is known. *)
  let idcs =
    let k = Idx.Index_vec.length idcs in
    if k < n && (k = 0 || Idx.Dims.for_alli dims ~f:(fun a d -> a < k || d = 1)) then
      Idx.Index_vec.append idcs (Idx.Index_vec.create ~len:(n - k) (Idx.Fixed_idx 0))
    else idcs
  in
  if Idx.Index_vec.length idcs <> n then
    if n = 0 then [||]
    else
      match checked_extent_product ~dims 0 (n - 1) with
      | Some size -> [| Unknown { span = n; size } |]
      | None -> Idx.Dims.map dims ~f:(fun size -> Unknown { span = 1; size })
  else
    let is_dyn a = Option.exists dyn_axis ~f:(fun d -> d = a) in
    let groups = ref [] in
    let trailing_start =
      iter_flattened_groups ~dims idcs ~f:(fun ~lo ~hi ~idx ~extent ->
          let span = hi - lo + 1 in
          let dyn = List.exists (List.range lo (hi + 1)) ~f:is_dyn in
          match extent with
          | Some size ->
              let g =
                match Idx.affine_terms idx with
                | Some (terms, offset) when not dyn -> Known { span; size; terms; offset }
                | _ -> Unknown { span; size }
              in
              groups := g :: !groups
          | None ->
              (* An unrepresentable flattened extent falls back to per-physical-axis [Unknown]
                 coordinates so every coordinate keeps its exact extent and no proof fires. *)
              for k = lo to hi do
                groups := Unknown { span = 1; size = Idx.Dims.get dims k } :: !groups
              done)
    in
    (* A trailing [Sub_axis] adds zero: its own axis at index 0. *)
    for a = trailing_start to n - 1 do
      let size = Idx.Dims.get dims a in
      groups :=
        (if is_dyn a then Unknown { span = 1; size }
         else Known { span = 1; size; terms = []; offset = 0 })
        :: !groups
    done;
    let v = Array.of_list_rev !groups in
    match vec with None -> v | Some vec -> apply_vec ~range vec v

(* Per axis, the extent of the coordinate its component indexes: the group's size at the group's
   last axis (a component after a [Sub_axis] run ranges over the run's whole extent product), the
   axis's own dim everywhere else. Refuses loudly if a flattened run's extent product overflows
   [int] rather than silently returning the final physical dimension as a guard bound. *)
let checked_axis_extents ~(dims : Idx.Dims.t) (idcs : Idx.Index_vec.t) :
    (int array, string) Result.t =
  let out = Idx.Dims.to_array dims in
  let overflow = ref None in
  if Idx.Index_vec.length idcs = Idx.Dims.length dims then
    ignore
      (iter_flattened_groups ~dims idcs ~f:(fun ~lo ~hi ~idx:_ ~extent ->
           match extent with
           | Some prod -> out.(hi) <- prod
           | None -> if Option.is_none !overflow then overflow := Some (lo, hi))
        : int);
  match !overflow with
  | None -> Ok out
  | Some (lo, hi) ->
      Error
        (Printf.sprintf "flattened extent over axes %d..%d of dims %s overflows int" lo hi
           (Idx.Dims.to_string dims))

let axis_extents ~dims idcs =
  match checked_axis_extents ~dims idcs with
  | Ok extents -> extents
  | Error why -> invalid_arg ("Affine.axis_extents: " ^ why)

(* Group boundaries of a view: the cumulative axis counts at which its coordinates end. *)
let ends_of (v : coord array) : Set.M(Int).t =
  Array.fold v
    ~init:(0, Set.empty (module Int))
    ~f:(fun (pos, acc) c ->
      let pos = pos + coord_span c in
      (pos, Set.add acc pos))
  |> snd

let total_span v = Array.fold v ~init:0 ~f:(fun n c -> n + coord_span c)

(* Re-coarsen [v] to the boundaries [ends] (a subset of its own); [None] if any merged group's
   extent product overflows [int]. *)
let regroup ~(ends : Set.M(Int).t) (v : coord array) : coord array option =
  let out = ref [] and pending = ref [] and pos = ref 0 and ok = ref true in
  let flush () =
    match merge (List.rev !pending) with
    | Some c ->
        out := c :: !out;
        pending := []
    | None -> ok := false
  in
  Array.iter v ~f:(fun c ->
      if !ok then (
        pending := c :: !pending;
        pos := !pos + coord_span c;
        if Set.mem ends !pos then flush ()));
  if !ok && not (List.is_empty !pending) then flush ();
  if !ok then Some (Array.of_list_rev !out) else None

(* The views re-coarsened to one common frame — the coarsest grouping any of them needs — or [None]
   when they do not span the same axes (maps of different ranks) or a merged extent overflows. *)
let common_frame (views : coord array list) : coord array list option =
  match views with
  | [] -> Some []
  | v0 :: _ ->
      let total = total_span v0 in
      if not (List.for_all views ~f:(fun v -> total_span v = total)) then None
      else
        let ends = List.fold views ~init:(ends_of v0) ~f:(fun acc v -> Set.inter acc (ends_of v)) in
        Option.all (List.map views ~f:(regroup ~ends))

(* gh-ocannl-1898: re-express two full-rank access maps of one node in one coordinate layout. Each
   coordinate of the common frame is written back at the node's rank as IR -- [span - 1] [Sub_axis]
   entries, then the coordinate's composed index -- so the two results carry [Sub_axis] at the same
   positions and each addresses exactly the flat cells its original does: a [Known] coordinate's
   index IS the row-major Horner sum of its axes' components ({!merge}), the sum the renderers
   compute over the [Sub_axis] run. The frame is the coarsest either side needs and is never refined
   below a side's own grouping: a flattened index is never split into per-axis components, which
   would assert a decomposition the access does not have. [None] when either map is not of the
   node's rank or a common coordinate is [Unknown] (a [Concat] component). *)
let common_layout ~(dims : Idx.Dims.t) (a : Idx.Index_vec.t) (b : Idx.Index_vec.t) :
    (Idx.Index_vec.t * Idx.Index_vec.t) option =
  let n = Idx.Dims.length dims in
  if Idx.Index_vec.length a <> n || Idx.Index_vec.length b <> n then None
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
          if ok && pos = n then Some (Idx.Index_vec.of_array out) else None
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
   lower bound: they are constants, and removing them unclutters the matched-pair forcing below.
   [None] when folding a width-1 constant overflows [int]. *)
let terms_of (r : ranges) ~(tag : Idx.symbol -> var)
    ((terms, offset) : (int * Idx.symbol) list * int) : ((int * var) list * int) option =
  let module C = Idx.Checked.Int in
  List.fold terms
    ~init:(Some ([], offset))
    ~f:(fun acc (c, s) ->
      Option.bind acc ~f:(fun (ts, off) ->
          let v = tag s in
          match var_range r v with
          | Some (lo, hi) when lo = hi ->
              Option.bind (C.mul c lo) ~f:(fun prod ->
                  Option.map (C.add off prod) ~f:(fun off' -> (ts, off')))
          | _ -> Some ((c, v) :: ts, off)))
  |> Option.map ~f:(fun (ts, off) -> (List.rev ts, off))

(* Combine left and right coordinates into [Σ d·v = δ] with per-var coalescing (a [Shared] symbol
   appearing with equal coefficients on both sides cancels). Right terms are subtracted directly
   from the running coefficient rather than negated standalone, so equal [Int.min_value] terms
   cancel while a lone right-side [Int.min_value] still declines. [None] when either side is
   [Unknown] or any coefficient/offset arithmetic overflows: no information, conservatively. *)
let equation_of (rg : ranges) (l : coord) (r : coord) : ((int * var) list * int) option =
  let ( let* ) x f = Option.bind x ~f in
  let module C = Idx.Checked.Int in
  match (l, r) with
  | Known l, Known r ->
      let* lt, lc = terms_of rg ~tag:(tag_left rg) (l.terms, l.offset) in
      let* rt, rc = terms_of rg ~tag:(tag_right rg) (r.terms, r.offset) in
      let* rhs = C.sub rc lc in
      let* after_left =
        List.fold lt
          ~init:(Some (Map.empty (module Var)))
          ~f:(fun acc (c, v) ->
            let* acc = acc in
            match Map.find acc v with
            | None -> Some (Map.set acc ~key:v ~data:c)
            | Some c0 -> Option.map (C.add c0 c) ~f:(fun sum -> Map.set acc ~key:v ~data:sum))
      in
      let* combined =
        List.fold rt ~init:(Some after_left) ~f:(fun acc (c, v) ->
            let* acc = acc in
            let c0 = Option.value (Map.find acc v) ~default:0 in
            Option.map (C.sub c0 c) ~f:(fun diff -> Map.set acc ~key:v ~data:diff))
      in
      let terms =
        Map.filter combined ~f:(fun c -> c <> 0)
        |> Map.to_alist
        |> List.map ~f:(fun (v, c) -> (c, v))
      in
      Some (terms, rhs)
  | Unknown _, _ | _, Unknown _ -> None

(* No solution within bounds: the gcd of the coefficients does not divide the constant, or the
   interval of the left-hand side (when all variables are bounded) misses it. *)
let infeasible (rg : ranges) (terms, rhs) =
  match terms with
  | [] -> rhs <> 0
  | _ ->
      (* [abs Int.min_value] is negative: a gcd taken over it is no modulus. *)
      (not (List.exists terms ~f:(fun (c, _) -> c = Int.min_value)))
      && (rhs % List.fold terms ~init:0 ~f:(fun g (c, _) -> gcd g c) <> 0
         ||
         match Idx.affine_range ~range:(var_range rg) (terms, 0) with
         | Bounded (lo, hi) -> rhs < lo || rhs > hi
         | Unbounded | Overflow -> false)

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
                    Option.map
                      (Option.bind
                         (Idx.Checked.Int.sub (max lhi rhi) (min llo rlo))
                         ~f:(Idx.Checked.Int.add 1))
                      ~f:(fun w -> (cl, w, (vl, vr)))
                | _ -> None)
        in
        match Option.all paired with
        | None -> []
        | Some triples ->
            if Idx.mixed_radix_injective (List.map triples ~f:(fun (c, w, _) -> (c, w))) then
              List.map triples ~f:(fun (_, _, p) -> p)
            else [])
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

(** {2 The separation query} *)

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

let within_box ~range (coords : coord array) : bool =
  Array.for_all coords ~f:(function
    | Unknown _ -> false
    | Known { size; terms; offset; _ } -> (
        match Idx.affine_range ~range (terms, offset) with
        | Bounded (lo, hi) -> lo >= 0 && hi < size
        | Unbounded | Overflow -> false))

(** {2 The peel-guard legality query}

    Peeling a reduction nest down to its accumulation base ([Low_level.peel_accum_nest]) licenses a
    form that opens the accumulated cell and closes it OUTSIDE the peeled levels — every guard among
    them keeps its place around the accumulating update only. That matches the original program
    exactly when the guard's truth is not fixed for the whole nest instance; where it is fixed and
    false, the localized form turns "this instance performs no access" into a load and a store.

    Two hazards follow, and this is the one place they are decided (gh-ocannl-722):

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
  | Confined_to_peel
  | Lane_private_if_separated of Idx.symbol list
  | Not_peelable of string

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

let covers_box ~range (coords : coord array) : bool =
  let used = ref [] in
  let fresh s =
    if List.mem !used s ~equal:Idx.equal_symbol then false
    else (
      used := s :: !used;
      true)
  in
  let extent_of s = match range s with Some (0, hi) -> Idx.Checked.Int.add hi 1 | _ -> None in
  Array.for_all coords ~f:(function
    | Unknown _ -> false
    | Known { size; terms; offset; _ } ->
        offset = 0
        &&
        let sorted = List.sort terms ~compare:(fun (c1, _) (c2, _) -> Int.compare c1 c2) in
        let rec radix r = function
          | [] -> r = size
          | (c, s) :: tl ->
              c = r && fresh s
              &&
              let next = Option.bind (extent_of s) ~f:(Idx.Checked.Int.mul r) in
              Option.exists next ~f:(fun r -> radix r tl)
        in
        radix 1 sorted)

(** {2 Counting} *)

let fiber_product domain ~pinned =
  List.fold domain ~init:(Some 1) ~f:(fun acc (s, w) ->
      if pinned s then acc else Option.bind acc ~f:(Idx.Checked.Int.mul w))

let fiber_cardinality ~(domain : (Idx.symbol * int) list) (idcs : Idx.Index_vec.t) :
    [ `Exact of int | `At_least of int ] =
  (* An [Affine]'s terms are coalesced ({!Indexing.affine}), so zero or cancelling terms do not
     count as mentions -- [Indexing.affine_injective] never sees them either, and a symbol it never
     sees must contribute its width to the fiber. *)
  let mentions s = Idx.Index_vec.exists idcs ~f:(Idx.axis_index_mentions_symbol s) in
  match fiber_product domain ~pinned:mentions with
  | None -> `At_least Int.max_value
  | Some base ->
      let symbol_range s =
        List.Assoc.find domain s ~equal:Idx.equal_symbol |> Option.value ~default:1
      in
      if Idx.Index_vec.affine_injective ~symbol_range idcs then `Exact base else `At_least base

let fiber_cardinality_ub ~(domain : (Idx.symbol * int) list) (idcs : Idx.Index_vec.t) :
    [ `Exact of int | `At_most of int | `Unknown ] =
  match fiber_cardinality ~domain idcs with
  | `Exact n -> `Exact n
  | `At_least _ -> (
      (* Each affine component pins any one of its symbols once all others are fixed. The tightest
         such bound omits the widest pinnable symbol from the whole box. Omit it before multiplying,
         since even a representable quotient can have an oversized numerator. *)
      let pinnable s =
        Idx.Index_vec.exists idcs ~f:(function
          | Idx.Fixed_idx _ | Idx.Sub_axis | Idx.Concat _ -> false
          | (Idx.Iterator _ | Idx.Affine _) as idx -> Idx.axis_index_mentions_symbol s idx)
      in
      let widest =
        List.filter domain ~f:(fun (s, _) -> pinnable s)
        |> List.max_elt ~compare:(fun (_, a) (_, b) -> Int.compare a b)
      in
      let pinned s = Option.exists widest ~f:(fun (t, _) -> Idx.equal_symbol s t) in
      match fiber_product domain ~pinned with Some n -> `At_most n | None -> `Unknown)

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
    Option.bind (split_minor v) ~f:(fun (outer, minor) ->
        let no_spill = run_stays_in_minor ~range ~len outer minor in
        if no_spill then
          match minor with
          | Known _ -> Some (Array.append outer [| minor |], Array.length outer)
          | Unknown _ -> None
        else
          match merge (Array.to_list v) with Some (Known _ as m) -> Some ([| m |], 0) | _ -> None)

(* A byte node can have [Int.max_value] cells. A smaller cap could make an upper bound fall below
   the real image and even meet the lower bound there. *)
let card_cap = Int.max_value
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

   Saturating at [Int.max_value] preserves a lower bound. *)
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

(** {2 Projection-level predicates} *)

(* Value set of one axis component, abstracted as an arithmetic progression {ap_lo, ap_lo + ap_step,
   ..., ap_hi} (ap_step = 0 iff singleton). For the write (superset) side the form must be dense —
   actually attaining every progression point — for the read (subset) side a hull suffices (superset
   of the actual set, sound on the left of ⊆). *)
type ap = { ap_lo : int; ap_hi : int; ap_step : int } [@@deriving sexp_of]

(* A progression's span [ap_hi - ap_lo] is representable: {!ap_of_form} and the vector-run extension
   refuse one that is not, so [k_max] and a difference between two points of one progression need no
   check. A difference between points of two progressions is checked where it is taken. *)
let ap_spanned ap = Option.map (Idx.Checked.Int.sub ap.ap_hi ap.ap_lo) ~f:(fun _ -> ap)

(* [terms]: [(coeff, (lo, hi))] with nonzero coeffs and nondegenerate ranges (width-1 symbols are
   folded into the offset by the caller). [None] when the form is not proved dense under [exact],
   when a value of its range (or, under [exact], its density proof) leaves [[lo, hi]] (default: the
   whole integer), or when its span is not representable ({!ap_spanned}). *)
let ap_of_form ?lo ?hi ~exact terms offset : ap option =
  let module C = Idx.Checked.Int in
  match Idx.affine_range ?lo ?hi ~range:Option.some (terms, offset) with
  | Unbounded | Overflow -> None
  | Bounded (ap_lo, ap_hi) when Option.is_none (C.sub ap_hi ap_lo) -> None
  (* [abs Int.min_value] is negative: no gcd step or magnitude order over it. *)
  | Bounded _ when List.exists terms ~f:(fun (c, _) -> c = Int.min_value) -> None
  | Bounded (ap_lo, ap_hi) -> (
      match terms with
      | [] -> Some { ap_lo; ap_hi; ap_step = 0 }
      | _ when not exact ->
          Some { ap_lo; ap_hi; ap_step = List.fold terms ~init:0 ~f:(fun g (c, _) -> gcd g c) }
      | _ ->
          let g = List.fold terms ~init:0 ~f:(fun g (c, _) -> gcd g c) in
          let dense =
            (* Sorted by ascending magnitude, each coefficient must not out-jump the span already
               reachable plus one step: then every multiple of [g] in [lo, hi] is attained. No [c]
               is [Int.min_value] (above), so [abs c] is exact. *)
            let widths =
              List.map terms ~f:(fun (c, (vlo, vhi)) ->
                  Option.map (C.sub ?lo ?hi vhi vlo) ~f:(fun w -> (abs c, w)))
              |> Option.all
            in
            let rec go span = function
              | [] -> Some true
              | (c, w) :: tl -> (
                  match C.add ?lo ?hi g span with
                  | None -> None
                  | Some reach when c > reach -> Some false
                  | Some _ ->
                      Option.bind
                        (Option.bind (C.mul ?lo ?hi c w) ~f:(C.add ?lo ?hi span))
                        ~f:(fun span -> go span tl))
            in
            Option.bind widths ~f:(fun ws ->
                go 0 (List.sort ws ~compare:(fun (c1, _) (c2, _) -> Int.compare c1 c2)))
          in
          if Option.value dense ~default:false then Some { ap_lo; ap_hi; ap_step = g } else None)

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

let segment_width (projections : Idx.projections) sym =
  Array.find_map projections.components
    ~f:(List.find_map ~f:(fun (d, s) -> Option.some_if (Idx.equal_symbol s sym) d))

(* The segments of the LHS [Concat], when it is the only one and has one segment per operand. *)
let operand_segments ~arity (projections : Idx.projections) =
  match
    Array.filter_map projections.project_lhs ~f:(function
      | Idx.Concat syms -> Some syms
      | _ -> None)
  with
  | [| syms |] when List.length syms = arity -> Some (Array.of_list syms)
  | _ -> None

(* Which operand each segment of a single LHS [Concat] selects, when there is one per operand: the
   operand at the segment's position (Shape refuses operands out of order). An operand that names no
   segment is a width-1 one, whose axis indexes at [Fixed_idx 0]. Any other operand -- naming
   another segment, or none where its position's segment is wider -- makes the positions
   meaningless, and every operand takes part, so that blocks are told apart by what they can
   substitute and two viable operands are refused as ambiguous. *)
let block_selector ~arity (projections : Idx.projections) =
  Option.filter (operand_segments ~arity projections) ~f:(fun syms ->
      let selects i idcs =
        let names s = Array.exists idcs ~f:(Idx.axis_index_mentions_symbol s) in
        (names syms.(i) || Option.equal Int.equal (segment_width projections syms.(i)) (Some 1))
        && not (Array.existsi syms ~f:(fun j s -> j <> i && names s))
      in
      Array.for_alli projections.project_rhs ~f:selects)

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
  let lo = -limit and hi = limit in
  let checked = function Some v -> v | None -> raise Unknown in
  let magnitude x = abs (checked (Idx.Checked.Int.in_range ~lo ~hi x)) in
  let add a b = checked (Idx.Checked.Int.add ~lo ~hi a b) in
  let mul a b = checked (Idx.Checked.Int.mul ~lo ~hi a b) in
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
              match
                Idx.affine_range ~lo ~hi
                  ~range:(fun sym -> Some (0, Map.find_exn !widths (coordinate [ sym ]) - 1))
                  (symbols, offset)
              with
              | Bounded range -> range
              | Unbounded | Overflow -> raise Unknown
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
         available producer; unused reduction components may provide an existential witness. With no
         operand there is no producer, and the target keeps its initialization. *)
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
      (* The operand at the segment's position, even where lowering lets every operand take part
         ([block_selector] is [None]): it is one of those, so the proof is sound. The interface says
         why the others do not count. *)
      let selector = operand_segments ~arity:(Array.length proj.project_rhs) proj in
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
      then raise Unknown;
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
      match ap_of_form ~lo ~hi ~exact:true ranged !offset with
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

(** {2 Access records} *)

(* [Cond] and [Body] exist because an [If] body that is not a [Seq] would otherwise share its
   condition's path, and a consumer ordering reads against writes by path would alias a guarded
   body's write with its own condition's read. *)
type path_comp =
  | Stmt of int
  | Arg of int
    (* Bare-bodied and [Seq]-bodied sibling scope bodies would otherwise collide (a later operand's
       [Stmt] sorting before an earlier operand's [Rhs]). Codegen does order the siblings (hoisted,
       a body after the siblings it reads, otherwise by [scope_id]), but that order is unobservable
       under the scope-purity contract — a body writes only scope locals ([Low_level.Local_scope],
       gh-ocannl-584) — so leaving siblings incomparable in [path_before] agrees with codegen rather
       than merely erring apart. *)
  | Cond
  | Body
  | Rhs
  | Write
[@@deriving sexp_of, compare, equal]

let same_statement p q =
  match (List.drop_last p, List.drop_last q) with
  | Some p', Some q' -> List.equal equal_path_comp p' q'
  | _ -> false

let stmt_head = function Stmt h :: _ -> Some h | _ -> None

type 'tn access = {
  a_tn : 'tn;
  a_map : Idx.Index_vec.t;
  a_write : bool;
  a_dyn_axis : int option;
  a_whole : bool;
  a_vec_last : bool;
  a_vec_len : int;
  a_guarded : bool;
  a_gated : bool;
  a_rmw : bool;
  a_val_syms : Idx.symbol list;
  a_stmt_write : Idx.Index_vec.t option;
  a_loops : Loop_chain.t;
  a_path : path_comp list;
}
[@@deriving sexp_of]

(** {2 Statement effects} *)

type 'tn local = { local_tn : 'tn; local_id : int } [@@deriving sexp_of]

type 'tn effect_kind =
  | Local_write of 'tn local
  | Local_read of 'tn local
  | Local_declare of 'tn local
  | Scope_body
  | Barrier
  | Staged
  | Mma
  | Merge_read of 'tn
[@@deriving sexp_of]

type 'tn statement_effect = {
  e_kind : 'tn effect_kind;
  e_loops : Loop_chain.t;
  e_guarded : bool;
  e_gated : bool;
  e_path : path_comp list;
}
[@@deriving sexp_of]

let loops_live (loops : Loop_chain.t) : bool =
  List.for_all (Loop_chain.to_alist loops) ~f:(fun (_, (lo, hi)) -> hi >= lo)

let in_scope_body (path : path_comp list) : bool =
  List.exists path ~f:(function Arg _ -> true | _ -> false)

let within_statement ~(write : path_comp list) (path : path_comp list) : bool =
  match (List.drop_last write, List.last write) with
  | Some base, Some Write -> List.is_prefix path ~prefix:base ~equal:equal_path_comp
  | _ -> false

(* Each side's loop symbols range over that side's own bounds ([pair_conflict]'s per-side ranges),
   so a symbol both sides bind with different bounds keeps both. *)
let access_pair_conflict ?(static_range = fun _ -> None) ~dims ~pairs (a : 'tn access)
    (b : 'tn access) =
  if a.a_whole || b.a_whole then Cross_thread "whole-node access"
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
    pair_conflict ~left_range:(side_range a) ~right_range:(side_range b) ~dup_left ~dup_right ~pairs
      ~left:(side_view a) ~right:(side_view b)

let may_touch_same_cell ?static_range ~dims a b =
  match access_pair_conflict ?static_range ~dims ~pairs:[] a b with
  | Disjoint -> false
  | Same_thread | Cross_thread _ -> true

let may_read_other_iteration ~dims ~read ~write =
  if not (within_statement ~write:write.a_path read.a_path) then
    may_touch_same_cell ~dims read write
  else
    (* The write's loops identify an iteration, including any reduction index absent from both maps.
       Loops inside an inlined operand vary independently on the read side. *)
    match Loop_chain.to_alist write.a_loops with
    | [] -> false
    | loops -> (
        let pairs = List.map loops ~f:(fun (s, _) -> (s, s)) in
        match access_pair_conflict ~dims ~pairs read write with
        | Disjoint | Same_thread -> false
        | Cross_thread _ -> true)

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
  else
    (* Points of two progressions: their differences are checked, and a difference that is not
       representable proves nothing. *)
    let ( let* ) x f = Option.bind x ~f in
    let* offset = Idx.Checked.Int.sub r.ap_lo w.ap_lo in
    if offset % w.ap_step = 0 && r.ap_step % w.ap_step = 0 then
      let* to_lo = Idx.Checked.Int.sub w.ap_lo r.ap_lo in
      let* to_hi = Idx.Checked.Int.sub w.ap_hi r.ap_lo in
      let k_lo =
        if r.ap_step = 0 then if w.ap_lo <= r.ap_lo then 0 else 1
        else max 0 (ceil_div to_lo r.ap_step)
      and k_hi =
        if r.ap_step = 0 then if w.ap_hi >= r.ap_lo then 0 else -1
        else min k_max (floor_div to_hi r.ap_step)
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
  && Idx.Index_vec.length a.a_map > 0
  &&
  match split_minor (view ~dims a.a_map) with
  | None | Some (_, Unknown _) -> false
  | Some (_, Known { size; terms; offset; _ }) -> (
      let ranged =
        List.map terms ~f:(fun (c, s) ->
            Option.map (Loop_chain.find a.a_loops s) ~f:(fun r -> (c, r)))
        |> Option.all
      in
      match ranged with
      | None -> false
      | Some cts -> (
          match Idx.affine_range ~range:Option.some (cts, offset) with
          | Unbounded | Overflow -> false
          | Bounded (lo, hi) ->
              let g = List.fold cts ~init:0 ~f:(fun g (c, _) -> gcd g c) in
              (* [size - a_vec_len], not [hi + a_vec_len]: both are non-negative, so the bound
                 cannot wrap. *)
              lo >= 0 && hi <= size - a.a_vec_len && (g = 0 || g >= a.a_vec_len)))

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
              | None -> (
                  (* A one-lane tail still shares the body's frame after trailing unit axes have
                     been folded into the minor coordinate. *)
                  match split_minor v with
                  | Some (outer, minor) -> Array.append outer [| minor |]
                  | None -> raise Skip)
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
                          if lo = hi then
                            match
                              Option.bind (Idx.Checked.Int.mul c lo) ~f:(Idx.Checked.Int.add off)
                            with
                            | Some off -> (ts, off)
                            | None -> raise Skip
                          else ((c, (lo, hi)) :: ts, off))
                    in
                    let r_terms, r_off = fold_const (r_own @ r_univ @ r_unknown) ro in
                    let w_terms, w_off =
                      fold_const (List.map w_own ~f:(fun (c, _, b) -> (c, b))) wo
                    in
                    sig_parts :=
                      (p, List.sort r_resid ~compare:[%compare: int * Idx.symbol]) :: !sig_parts;
                    let r_ap =
                      match ap_of_form ~exact:false r_terms r_off with
                      | Some r_ap -> r_ap
                      | None -> raise Skip
                    in
                    r_aps.(p) <- r_ap;
                    let w_ap =
                      match ap_of_form ~exact:true w_terms w_off with
                      | None -> None
                      | Some w_ap when p = vec_axis ->
                          (* The vectorized run extends the base progression along the minor axis;
                             contiguous only when runs at least abut. *)
                          let len = w.a_vec_len in
                          let run_end last =
                            Option.bind
                              (Idx.Checked.Int.add last (len - 1))
                              ~f:(fun ap_hi ->
                                ap_spanned { ap_lo = w_ap.ap_lo; ap_hi; ap_step = 1 })
                          in
                          if w_ap.ap_step = 0 then run_end w_ap.ap_lo
                          else if w_ap.ap_step <= len then run_end w_ap.ap_hi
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
                  (String.concat ~sep:","
                     (List.map (Idx.Index_vec.to_list read.a_map) ~f:axis_index_to_string))))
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
                              (* Each product is below [2^60], but the sum of several is not. *)
                              (match
                                 Option.bind (Idx.Checked.Int.mul c lo)
                                   ~f:(Idx.Checked.Int.add !offset)
                               with
                              | Some o -> offset := o
                              | None -> raise Decline);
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

(** {2 Crosscheck} *)

exception Crosscheck_divergence of string

let crosscheck_enabled = lazy (Utils.get_global_flag ~default:false ~arg_name:"legality_crosscheck")

(* [s]'s coefficient in component [p], with the interval of everything else there. *)
let leading_term ~range (idcs : Idx.Index_vec.t) p s : (int * (int * int)) option =
  match Idx.Index_vec.get idcs p with
  | Idx.Iterator s' when Idx.equal_symbol s s' -> Some (1, (0, 0))
  | Idx.Affine { symbols; offset } -> (
      let own, rest = List.partition_tf symbols ~f:(fun (_, s') -> Idx.equal_symbol s s') in
      match (own, Idx.affine_range ~range (rest, offset)) with
      | [ (c, _) ], Bounded rem when c > 0 -> Some (c, rem)
      | _ -> None)
  | Iterator _ | Fixed_idx _ | Sub_axis | Concat _ -> None

let pinned_by_position ~left_range ~right_range ~(pairs : (Idx.symbol * Idx.symbol) list)
    ~(left : Idx.Index_vec.t) ~(right : Idx.Index_vec.t) : bool =
  let per_axis idcs =
    Idx.Index_vec.for_all idcs ~f:(function
      | Idx.Iterator _ | Affine _ | Fixed_idx _ -> true
      | Sub_axis | Concat _ -> false)
  in
  (* [x - y < c], a difference that is not representable proving nothing. *)
  let within c x y = Option.exists (Idx.Checked.Int.sub x y) ~f:(fun d -> d < c) in
  let rank = Idx.Index_vec.length left in
  rank = Idx.Index_vec.length right
  && per_axis left && per_axis right
  && List.for_all pairs ~f:(fun (s, s') ->
      List.exists (List.range 0 rank) ~f:(fun p ->
          match
            (leading_term ~range:left_range left p s, leading_term ~range:right_range right p s')
          with
          (* [c*s + r = c*s' + r'] makes [r - r'] a multiple of [c]; smaller than [c], it is 0. *)
          | Some (c, (lo, hi)), Some (c', (lo', hi')) ->
              c = c' && within c hi lo' && within c hi' lo
          | _ -> false))

let crosscheck ~site ~context ~(procedural_safe : unit -> bool) ~(explained : unit -> bool)
    ~query_safe ~witness =
  if Lazy.force crosscheck_enabled && Bool.(procedural_safe () <> query_safe) then
    let diverge what =
      raise
        (Crosscheck_divergence
           (Printf.sprintf "Affine.crosscheck %s: %s; context: %s" site what (context ())))
    in
    if not query_safe then
      diverge
        (Printf.sprintf
           "the procedural analysis accepts but the affine query declines (%s) — query precision \
            regression or latent procedural unsoundness"
           witness)
    else if not (explained ()) then
      diverge "the affine query accepts where the procedural analysis declines, for no known reason"
