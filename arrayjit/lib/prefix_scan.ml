(* The prefix-scan rewrite (gh-ocannl-1758); the contract is in the interface. *)

open Base
module LL = Low_level
module Tn = Tnode
module Idx = Indexing
open Lowered_nests

let override : bool option ref = ref None
let set_enabled b = override := b

let enabled () =
  match !override with
  | Some b -> b
  | None -> Utils.get_global_flag ~default:false ~arg_name:"prefix_scan"

(* {1 Minted state}

   One carried scalar per rewritten nest, in a namespace of its own (the online softmax's [rewrite]
   namespace numbers its nodes from its own counter). Sibling lowerings of one program must mint the
   SAME nodes, or the analysis cache misses on every one of them, so a state node is memoized by the
   matched site: the target node, the match's ordinal among the scans into that target, and the
   precision -- never by the target alone, which would make two scans accumulating into one gradient
   share a carried local. *)

let namespace = "prefix_scan"
let provenance = Tn.Site "1758:prefix-scan-state"

let fresh_id =
  let c = ref (-1) in
  fun () ->
    Int.incr c;
    !c

module Site_key = struct
  type t = int * int * string [@@deriving compare, hash, sexp_of]
end

let minted : (Site_key.t, Tn.t) Hashtbl.t Tn.Weak_table.t = Tn.Weak_table.create 16

(* State node uid to the uid of the target it accumulates into: the census of scans already in a
   routine, so that a later fixpoint round numbers new sites after them. Keyed by the state node, so
   it lasts as long as the node: the reset must not orphan a state already in some lowered code, and
   a dropped state's goes with it (gh-ocannl-1859). *)
let owners : int Tn.Weak_table.t = Tn.Weak_table.create 16
let reset () = Tn.Weak_table.reset minted
let retained () = Tn.live_entries minted + Tn.live_entries owners
let () = Tn.register_before_accessibility_snapshot reset
let state_owner (tn : Tn.t) = Tn.Weak_table.find_opt owners tn

(* The carried state's precision: the target's widened to f32, f64 kept. A target that is not a
   float declines: an f32 state would round an integer sum the composed reduction holds exactly. *)
let state_prec_of_prec = function
  | Ops.Double_prec _ as p -> Some p
  | Ops.Single_prec _ | Ops.Half_prec _ | Ops.Bfloat16_prec _ | Ops.Fp8_prec _ -> Some Ops.single
  | _ -> None

let state_prec (tn : Tn.t) = state_prec_of_prec (Lazy.force tn.Tn.storage_prec)

(* [role] tells the carried values and minted locals of one site apart: the gradient gate's scan
   carries the run's sum and the previous extremum, and a narrow computed payload mints its own
   scope node (not registered in [owners], so [state_owner] and [existing_scans] count carried scan
   states only). *)
let minted_node ~register_owner ?(role = "") ~(y : Tn.t) ~ordinal prec =
  Hashtbl.find_or_add
    (Tn.memo_bucket minted y ~create:(fun () -> Hashtbl.create (module Site_key)))
    (y.Tn.uid, ordinal, role ^ Ops.prec_string prec)
    ~default:(fun () ->
      let tn =
        Tn.create ~namespace (Tn.Specified prec) ~id:(fresh_id ())
          ~label:
            (Tn.Label.cons
               (if String.is_empty role then "prefix_state" else "prefix_" ^ role)
               y.Tn.label)
          ~unpadded_dims:(lazy [| 1 |])
          ~padding:(lazy None)
          ()
      in
      Tn.update_memory_mode tn Tn.Virtual provenance;
      if register_owner then Tn.Weak_table.replace owners tn y.Tn.uid;
      tn)

let state_node ?role ~(y : Tn.t) ~ordinal prec =
  minted_node ~register_owner:true ?role ~y ~ordinal prec

let payload_scope_node ~(y : Tn.t) ~ordinal prec =
  minted_node ~register_owner:false ~role:"payload_" ~y ~ordinal prec

(* {1 The index-only domain}

   A mask is proven a triangle by evaluating it symbolically over the reduction's two coordinates:
   the reduced [r] and the output [q]. A value is either an exact affine form [c_r r + c_q q + c],
   or a function of the difference [d = r - q] alone. Comparisons take the difference of their
   affine operands first, so [range[q] < range[r]] is a function of [d]; any other operation is
   evaluated pointwise through [Ops.interpret_*] once its operands are functions of [d]. A symbol
   other than [r] and [q], a tensor the domain cannot follow, or an affine form that is not a
   function of [d] where one is needed makes the mask unrecognized. A function of [d] is then a
   finite table: the check against the four triangles costs O(extent). *)

(* A difference-only function DAG node: evaluated one [d = r - q] at a time through a transient
   per-[d] memo table so shared subexpressions on a diamond DAG evaluate once per [d] without
   retaining a full difference-range table per operation. *)
type d_node = { id : int; eval_at : (d_node -> float) -> int -> float }
type value = Lin of { cr : int; cq : int; c : float } | D of d_node

type domain = {
  r : Idx.symbol;
  q : Idx.symbol;
  lo : int;  (** The loops' common range... *)
  hi : int;  (** ...inclusive. *)
  store_prec : Ops.prec;  (** Enclosing store precision of the expression being split. *)
  mutable precs : Ops.prec list;  (** Every precision a mask value was computed or stored at. *)
  mutable values : value list;  (** Every intermediate value, checked representable at the end. *)
  next_d_id : int ref;
}

let mk_d dom eval_at =
  let id = !(dom.next_d_id) in
  Int.incr dom.next_d_id;
  { id; eval_at }

let rec eval_d_with seen d (node : d_node) =
  match Hashtbl.find seen node.id with
  | Some v -> v
  | None ->
      let v = node.eval_at (eval_d_with seen d) d in
      Hashtbl.set seen ~key:node.id ~data:v;
      v

let eval_d_node node d = eval_d_with (Hashtbl.create (module Int)) d node

let lin_of_index dom (i : Idx.axis_index) =
  let* terms, offset = Idx.affine_terms i in
  List.fold terms
    ~init:(Some (0, 0))
    ~f:(fun acc (coef, s) ->
      let* cr, cq = acc in
      if Idx.equal_symbol s dom.r then Some (cr + coef, cq)
      else if Idx.equal_symbol s dom.q then Some (cr, cq + coef)
      else None)
  |> Option.map ~f:(fun (cr, cq) -> Lin { cr; cq; c = Float.of_int offset })

let to_d dom = function
  | D n -> Some n
  | Lin { cr; cq; c } when cr + cq = 0 -> Some (mk_d dom (fun _ d -> Float.of_int (cr * d) +. c))
  | Lin _ -> None

(* The exact-integer reach of a precision: every integer of at most this magnitude is representable,
   so index arithmetic within it computes exactly; and whether it holds infinities (a log-mask's
   rejected cells). The float reach is {!Ops.float_exact_int_limit}'s; fp8 declines, since that
   bound covers e4m3, whose format holds no infinities. The signed index precisions are what a
   selector annotated at index precision computes in. Other precisions decline. *)
let exact_bound = function
  | Ops.Fp8_prec _ -> None
  | Ops.Int32_prec _ -> Some (2147483647., false)
  | Ops.Int64_prec _ -> Some (Ops.exact_int_cutoff, false)
  | p -> Option.map (Ops.float_exact_int_limit p) ~f:(fun limit -> (limit, true))

let representable dom =
  let* bound, infinities =
    List.fold dom.precs
      ~init:(Some (Float.infinity, true))
      ~f:(fun acc p ->
        let* acc, inf = acc in
        let* b, inf' = exact_bound p in
        Some (Float.min acc b, inf && inf'))
  in
  let reach = Float.of_int (Int.max (Int.abs dom.lo) (Int.abs dom.hi)) in
  let fits v = (Float.is_inf v && infinities) || (Float.is_integer v && Float.(abs v <= bound)) in
  let lin_ok =
    List.for_all dom.values ~f:(function
      | Lin { cr = 0; cq = 0; c } -> fits c
      | Lin { cr; cq; c } ->
          Float.is_integer c
          && Float.(
               (of_int (Int.abs cr) *. reach) + (of_int (Int.abs cq) *. reach) + abs c <= bound)
      | D _ -> true)
  in
  let d_nodes = List.filter_map dom.values ~f:(function D n -> Some n | Lin _ -> None) in
  let d_ok =
    List.is_empty d_nodes
    || List.for_all
         (List.range ~stop:`inclusive (dom.lo - dom.hi) (dom.hi - dom.lo))
         ~f:(fun d ->
           let seen = Hashtbl.create (module Int) in
           List.for_all d_nodes ~f:(fun node -> fits (eval_d_with seen d node)))
  in
  Option.some_if (lin_ok && d_ok) ()

(* A read of a host constant (an [ndarray] literal or an immutable [init] tensor) at subscripts
   affine in [r] and [q]: the cells it reads over the whole [(r, q)] square, each subscript in
   range, must be a function of [d = r - q] alone -- bit for bit, so a [-0.] and a [0.] differ.
   O(extent^2) once, the size of the data itself; a square past [max_host_square] cells declines.
   The data's precision and the node's join the precisions the values must be exact in. [init
   ~mutable_:true] allows host writes, so its registered data cannot prove the values an executing
   routine reads. *)
let max_host_square = 1 lsl 24

let host_constant_read dom (tn : Tn.t) (idcs : Idx.axis_index array) : value option =
  let* data = Host_inits.find tn in
  let nd = Lazy.force data in
  let dims = Ndarray.dims nd in
  let extent = dom.hi - dom.lo + 1 in
  let* forms =
    Array.to_list idcs
    |> List.map ~f:(fun i ->
        match lin_of_index dom i with Some (Lin { cr; cq; c }) -> Some (cr, cq, c) | _ -> None)
    |> Option.all
  in
  let forms = Array.of_list forms in
  if Array.length forms <> Array.length dims || extent * extent > max_host_square then None
  else
    let span = dom.hi - dom.lo in
    let table = Array.create ~len:((2 * span) + 1) None in
    let cell r q =
      let idx = Array.map forms ~f:(fun (cr, cq, c) -> (cr * r) + (cq * q) + Float.to_int c) in
      if Array.for_alli idx ~f:(fun a k -> k >= 0 && k < dims.(a)) then
        Some (Ndarray.get_as_float nd idx)
      else None
    in
    let consistent =
      List.for_all (List.range ~stop:`inclusive dom.lo dom.hi) ~f:(fun r ->
          List.for_all (List.range ~stop:`inclusive dom.lo dom.hi) ~f:(fun q ->
              match cell r q with
              | None -> false
              | Some v -> (
                  let slot = r - q + span in
                  match table.(slot) with
                  | None ->
                      table.(slot) <- Some v;
                      true
                  | Some w -> Int64.equal (Int64.bits_of_float v) (Int64.bits_of_float w))))
    in
    if not consistent then None
    else (
      dom.precs <- Ndarray.get_prec nd :: Lazy.force tn.Tn.storage_prec :: dom.precs;
      let table = Array.map table ~f:(fun v -> Option.value_exn v) in
      Some (D (mk_d dom (fun _ d -> table.(d + span)))))

(* The affine form's coefficients stay far inside an OCaml [int], so its arithmetic cannot wrap: a
   scale is an integer of at most f32's exact reach, and a coefficient past [2^30] declines (no
   index grid representable in any supported precision needs one). *)
let small_int c = Float.is_integer c && Float.(abs c <= 16777216.)
let coefficient_bound = 1 lsl 30

module Eval_key = struct
  type arg = Iter of Idx.symbol | Fixed of int [@@deriving compare, hash, sexp_of]
  type t = int * arg list [@@deriving compare, hash, sexp_of]
end

(* [eval rt dom ~before sub s]: the value of [s], read at a statement at position [before] whose
   loop symbols [sub] maps to indices over [r] and [q]. A read follows the read node's one
   definition -- a single-writer elementwise nest covering its whole node, at a position strictly
   before the read, unpadded, read at plain subscripts -- and the definition's body computes at its
   node's precision, which joins the precisions the values must be exact in. Because [pos < before]
   strictly decreases, the recursion terminates without a depth cap; memoizing [(pos, sub)] and
   representing [D] values as DAG nodes evaluated with a transient per-[d] memo keep diamond DAGs
   polynomial in routine size and constant-factor in memory per difference. *)
let eval (rt : routine) dom ~before sub (s : LL.scalar_t) : value option =
  let memo : (Eval_key.t, value option) Hashtbl.t = Hashtbl.create (module Eval_key) in
  let rec go ~before sub (s : LL.scalar_t) : value option =
    let note v =
      match v with
      | Lin { cr; cq; _ } when Int.abs cr > coefficient_bound || Int.abs cq > coefficient_bound ->
          None
      | _ ->
          dom.values <- v :: dom.values;
          Some v
    in
    let arg (s, prec) =
      dom.precs <- prec :: dom.precs;
      go ~before sub s
    in
    let pointwise_d op vs =
      Option.all (List.map vs ~f:(to_d dom))
      |> Option.map ~f:(fun ns ->
          D (mk_d dom (fun eval_child _d -> op (List.map ns ~f:eval_child))))
    in
    match s with
    | LL.Constant c -> note (Lin { cr = 0; cq = 0; c })
    | LL.Embed_index i ->
        let* i = Idx.subst_affine sub i in
        let* v = lin_of_index dom i in
        note v
    | LL.Get (tn, idcs) -> (
        if Option.is_some (Lazy.force tn.Tn.padding) then None
        else
          let* idcs =
            Array.to_list idcs
            |> List.map ~f:(Idx.subst_affine sub)
            |> Option.all |> Option.map ~f:Array.of_list
          in
          match writers rt tn with
          | [ pos ] when pos < before -> (
              match rt.nests.(pos) with
              | _ when match rt.stmts.(pos) with LL.Zero_out _ -> true | _ -> false ->
                  (* A zero fill: the lowering of a [0.] literal. *)
                  dom.precs <- Lazy.force tn.Tn.storage_prec :: dom.precs;
                  note (Lin { cr = 0; cq = 0; c = 0. })
              | Some n when pointwise n && covers_whole n && Array.length n.idcs = Array.length idcs
                -> (
                  let pairs = Array.zip_exn n.idcs idcs |> Array.to_list in
                  let* bindings =
                    List.fold pairs ~init:(Some []) ~f:(fun acc pair ->
                        let* acc = acc in
                        match pair with
                        | Idx.Iterator s, Idx.Iterator s' ->
                            Some ((s, Idx.Iterator s', Eval_key.Iter s') :: acc)
                        | Idx.Iterator s, Idx.Fixed_idx k ->
                            Some ((s, Idx.Fixed_idx k, Eval_key.Fixed k) :: acc)
                        | Idx.Fixed_idx k, Idx.Fixed_idx k' when k = k' -> Some acc
                        | _ -> None)
                  in
                  let key = (pos, List.map bindings ~f:(fun (_, _, k) -> k)) in
                  match Hashtbl.find memo key with
                  | Some res -> res
                  | None ->
                      let sub' s =
                        List.find_map bindings ~f:(fun (s', i, _) ->
                            Option.some_if (Idx.equal_symbol s' s) i)
                      in
                      dom.precs <- Lazy.force tn.Tn.storage_prec :: dom.precs;
                      let res =
                        let* v = go ~before:pos sub' n.llsc in
                        note v
                      in
                      Hashtbl.set memo ~key ~data:res;
                      res)
              | _ -> None)
          | [] when Tn.known_host_constant tn ->
              (* No writer here, and values declared forever equal to the registered host data,
                 which no routine or host write can change (gh-ocannl-2021): the data is the
                 mask. *)
              let* v = host_constant_read dom tn idcs in
              note v
          | _ -> None)
    (* Rounding to [p] is the identity whenever [representable dom] proves every intermediate exact
       in [p]; non-integers, out-of-range integers, and fp8 decline at [representable]
       (gh-ocannl-2810). *)
    | LL.Round_read (r, p) ->
        dom.precs <- p :: dom.precs;
        go ~before sub (LL.scalar_of_read r)
    | LL.Unop (op, a) -> (
        let* a = arg a in
        match (op, a) with
        | Ops.Neg, Lin { cr; cq; c } -> note (Lin { cr = -cr; cq = -cq; c = -.c })
        | _ ->
            let* v = pointwise_d (fun xs -> Ops.interpret_unop op (List.hd_exn xs)) [ a ] in
            note v)
    | LL.Binop (op, a, b) -> (
        let* a = arg a in
        let* b = arg b in
        let binary = function [ x; y ] -> Ops.interpret_binop op x y | _ -> assert false in
        match (op, a, b) with
        | (Ops.Add | Ops.Sub), Lin x, Lin y ->
            let sg = match op with Ops.Sub -> -1 | _ -> 1 in
            note
              (Lin
                 {
                   cr = x.cr + (sg * y.cr);
                   cq = x.cq + (sg * y.cq);
                   c = x.c +. (Float.of_int sg *. y.c);
                 })
        | Ops.Mul, Lin x, Lin y
          when (y.cr = 0 && y.cq = 0 && small_int y.c) || (x.cr = 0 && x.cq = 0 && small_int x.c) ->
            (* Scaling by an integer constant. *)
            let cr, cq, c, k =
              if y.cr = 0 && y.cq = 0 && small_int y.c then (x.cr, x.cq, x.c, y.c)
              else (y.cr, y.cq, y.c, x.c)
            in
            let ki = Float.to_int k in
            note (Lin { cr = ki * cr; cq = ki * cq; c = k *. c })
        | (Ops.Cmplt | Ops.Cmple | Ops.Cmpeq | Ops.Cmpne), Lin x, Lin y
          when Float.is_finite x.c && Float.is_finite y.c ->
            (* Exact integers compare as their difference compares with zero; infinities do not
               ([inf <= inf], but not [inf - inf <= 0]), and compare directly below. *)
            let diff = Lin { cr = x.cr - y.cr; cq = x.cq - y.cq; c = x.c -. y.c } in
            let* n = to_d dom diff in
            note (D (mk_d dom (fun eval_child _d -> Ops.interpret_binop op (eval_child n) 0.)))
        | _ ->
            let* v = pointwise_d binary [ a; b ] in
            note v)
    | LL.Ternop (op, a, b, c) ->
        let* a = arg a in
        let* b = arg b in
        let* c = arg c in
        let* v =
          pointwise_d
            (function [ x; y; z ] -> Ops.interpret_ternop op x y z | _ -> assert false)
            [ a; b; c ]
        in
        note v
    | LL.Constant_bits _ | LL.Local_scope _ | LL.Get_local _ | LL.Get_dynamic _
    | LL.Get_merge_buffer _ ->
        None
  in
  go ~before sub s

(* A mask factor: index-only, a function of [d], and not constant over the range (a constant factor
   is payload). *)
let mask_of rt dom ~before s =
  let saved_precs = dom.precs and saved_values = dom.values in
  let restore () =
    dom.precs <- saved_precs;
    dom.values <- saved_values
  in
  match Option.bind (eval rt dom ~before (fun _ -> None) s) ~f:(to_d dom) with
  | Some node ->
      let f = eval_d_node node in
      let span = List.range ~stop:`inclusive (dom.lo - dom.hi) (dom.hi - dom.lo) in
      let v0 = f (List.hd_exn span) in
      if List.exists span ~f:(fun d -> not (Float.equal (f d) v0)) then Some f
      else (
        restore ();
        None)
  | None ->
      restore ();
      None

(* {1 Matching} *)

type triangle = { direction : LL.scan_direction; inclusive : bool }

(* Which triangle a selection over [d = r - q] is, if any: [r <= q] is a prefix ending at [q], [r >=
   q] a suffix starting at it. *)
let triangle dom (sel : int -> bool) =
  let span = List.range ~stop:`inclusive (dom.lo - dom.hi) (dom.hi - dom.lo) in
  let is p = List.for_all span ~f:(fun d -> Bool.equal (sel d) (p d)) in
  List.find_map
    [
      ((fun d -> d <= 0), { direction = LL.Forward; inclusive = true });
      ((fun d -> d < 0), { direction = LL.Forward; inclusive = false });
      ((fun d -> d >= 0), { direction = LL.Backward; inclusive = true });
      ((fun d -> d > 0), { direction = LL.Backward; inclusive = false });
    ]
    ~f:(fun (p, t) -> Option.some_if (is p) t)

let neutral = function
  | (Ops.Add | Ops.Max | Ops.Min) as op -> Some (Ops.neutral_elem op)
  | _ -> None

(* [reduction] with [Min] among the commutative operators. *)
let accumulation (n : nest) =
  match reduction n with
  | Some _ as found -> found
  | None -> (
      match n.llsc with
      | LL.Binop (Ops.Min, (rhs, _), (LL.Get (tn, idcs), _))
        when Tn.equal tn n.tn
             && [%equal: Idx.axis_index array] idcs n.idcs
             && not (LL.scalar_mentions_tn ~merge_buffer:true n.tn rhs) ->
          Some (Ops.Min, rhs)
      | _ -> None)

let rec factors = function
  | LL.Binop (Ops.Mul, (a, _), (b, _)) -> factors a @ factors b
  | s -> [ s ]

(* Whether [s], read at [before], is the constant [v]: a literal, or a read of a node the domain
   follows to one (a scalar literal of [%op] is a node with a constant fill). *)
let is_const rt dom ~before v s =
  match s with
  | LL.Constant c -> Float.equal c v
  | _ -> (
      (* Held to the masks' standard: a constant derived through stored definitions is the value the
         composed form reads only when every intermediate is exact where it was computed, including
         the enclosing store's precision (where native narrow backends evaluate the arm). *)
      let scratch = { dom with precs = [ dom.store_prec ]; values = [] } in
      match eval rt scratch ~before (fun _ -> None) s with
      | Some (Lin { cr = 0; cq = 0; c }) ->
          Float.equal c v && Option.is_some (representable scratch)
      | _ -> false)

let rec index_mentions sym (s : LL.scalar_t) =
  let idx i =
    match Idx.affine_terms i with
    | Some (terms, _) -> List.exists terms ~f:(fun (_, s) -> Idx.equal_symbol s sym)
    | None -> true
  in
  match s with
  | LL.Get (_, idcs) -> Array.exists idcs ~f:idx
  | LL.Embed_index i -> idx i
  | LL.Constant _ | LL.Constant_bits _ -> false
  | LL.Round_read (r, _) -> index_mentions sym (LL.scalar_of_read r)
  | LL.Unop (_, (a, _)) -> index_mentions sym a
  | LL.Binop (_, (a, _), (b, _)) -> index_mentions sym a || index_mentions sym b
  | LL.Ternop (_, (a, _), (b, _), (c, _)) ->
      index_mentions sym a || index_mentions sym b || index_mentions sym c
  | LL.Local_scope _ | LL.Get_local _ | LL.Get_dynamic _ | LL.Get_merge_buffer _ -> true

let rec read_nodes (s : LL.scalar_t) =
  match s with
  | LL.Get (tn, _) -> [ tn ]
  | LL.Embed_index _ | LL.Constant _ | LL.Constant_bits _ -> []
  | LL.Round_read (r, _) -> read_nodes (LL.scalar_of_read r)
  | LL.Unop (_, (a, _)) -> read_nodes a
  | LL.Binop (_, (a, _), (b, _)) -> read_nodes a @ read_nodes b
  | LL.Ternop (_, (a, _), (b, _), (c, _)) -> read_nodes a @ read_nodes b @ read_nodes c
  | LL.Local_scope _ | LL.Get_local _ | LL.Get_dynamic _ | LL.Get_merge_buffer _ -> []

(* The reduction's operand, with a read of a materialized node replaced by the node's definition
   while the operand is one read: the masked operand of a max ([where tri a (-inf)] stored, then
   reduced) is only visible through its definition. Only through nodes at the target's precision --
   so the copies between are exact, and the one store the unfolding skips, the last definition's,
   rounds to that precision, which [restore_store_rounding] puts back -- each definition ahead of
   the read it stands for ([dpos < first], so [go] terminates without a depth cap), and only while
   the nodes the last one reads have no writer between it and the reduction. Accepts [Idx.Affine]
   subscripts in both the read and the definition body through {!subst_scalar} / {!Idx.subst_affine}
   (matching the direct path), and returns every [(tn, dpos)] unfolded so {!rewrite} can drop
   provably dead, unobserved intermediates ahead of visit counting (gh-ocannl-2959). *)
let operand rt ~(y : Tn.t) ~pos rhs =
  let prec = Lazy.force y.Tn.storage_prec in
  let rec go first unfolded s =
    match s with
    | LL.Get (tn, idcs) when Ops.equal_prec (Lazy.force tn.Tn.storage_prec) prec -> (
        match definition rt tn with
        | Some (dpos, n)
          when dpos < first (* ahead of the read it replaces, not only of the reduction *)
               && covers_whole n
               && Option.is_none (Lazy.force tn.Tn.padding)
               && Array.length n.idcs = Array.length idcs -> (
            let pairs = Array.zip_exn n.idcs idcs |> Array.to_list in
            let affine_ok =
              List.for_all pairs ~f:(function
                | Idx.Iterator _, (Idx.Iterator _ | Idx.Fixed_idx _ | Idx.Affine _) -> true
                | Idx.Fixed_idx k, Idx.Fixed_idx k' -> k = k'
                | _ -> false)
            in
            if not affine_ok then (s, first, unfolded)
            else
              let sub s =
                List.find_map pairs ~f:(function
                  | Idx.Iterator s', i when Idx.equal_symbol s' s -> Some i
                  | _ -> None)
              in
              match subst_scalar sub n.llsc with
              | Some body -> go dpos ((tn, dpos) :: unfolded) body
              | None -> (s, first, unfolded))
        | _ -> (s, first, unfolded))
    | _ -> (s, first, unfolded)
  in
  let s, first, unfolded = go pos [] rhs in
  let moved_ok =
    first = pos
    || List.for_all (read_nodes s) ~f:(fun tn ->
        (not (Tn.equal tn y)) && List.for_all (writers rt tn) ~f:(fun w -> w < first || w >= pos))
  in
  Option.some_if moved_ok (s, first, List.rev unfolded)

type site = {
  rows : loop list;
  y : Tn.t;
  y_idcs : Idx.axis_index array;
  op : Ops.binop;
  scan : loop;  (** The output coordinate's loop, which the scan runs over. *)
  shape : triangle;
  payload : LL.scalar_t;  (** In the scan's symbols. *)
  payload_scope_prec : Ops.prec option;
      (** When [Some prec], [emit] wraps [payload] in a narrow [Read_local_scope] under
          [Round_read (_, prec)]. *)
  unfolded : (Tn.t * int) list;  (** Stored intermediates [(tn, dpos)] unfolded by {!operand}. *)
}

(* Split the operand into a payload, a triangle, and whether the payload expression stayed intact
   (true for [Where], tropical [Add], and at most one multiplicative payload factor; false when
   [factors] flattened and reassociated multiple payload factors). The mask's reads ran at [pos] in
   the original: the reduction, or the earliest definition the operand unfolded. *)
let split rt dom ~pos ~op (s : LL.scalar_t) : (LL.scalar_t * triangle * bool) option =
  let* fill = neutral op in
  let of_mask (f : int -> float) ~valid ~sel =
    let span = List.range ~stop:`inclusive (dom.lo - dom.hi) (dom.hi - dom.lo) in
    if List.for_all span ~f:(fun d -> valid (f d)) then triangle dom (fun d -> sel (f d)) else None
  in
  let truthy v = not (Float.equal v 0.) in
  let selected =
    match s with
    | LL.Ternop (Ops.Where, (c, _), (a, _), (b, _)) when is_const rt dom ~before:pos fill b ->
        let* f = mask_of rt dom ~before:pos c in
        let* t = of_mask f ~valid:(fun _ -> true) ~sel:truthy in
        Some (a, t, true)
    | LL.Ternop (Ops.Where, (c, _), (a, _), (b, _)) when is_const rt dom ~before:pos fill a ->
        let* f = mask_of rt dom ~before:pos c in
        let* t = of_mask f ~valid:(fun _ -> true) ~sel:(fun v -> not (truthy v)) in
        Some (b, t, true)
    | LL.Binop (Ops.Add, (a, _), (b, _)) when not (Ops.equal_binop op Ops.Add) -> (
        (* The tropical form: a log-mask of [0] and the neutral element. *)
        let log_mask m v =
          let* f = mask_of rt dom ~before:pos m in
          let* t =
            of_mask f
              ~valid:(fun x -> Float.equal x 0. || Float.equal x fill)
              ~sel:(fun x -> Float.equal x 0.)
          in
          Some (v, t, true)
        in
        match log_mask b a with Some _ as found -> found | None -> log_mask a b)
    | _ when Ops.equal_binop op Ops.Add -> (
        let masks, payload =
          List.partition_map (factors s) ~f:(fun x ->
              match mask_of rt dom ~before:pos x with Some f -> First f | None -> Second x)
        in
        match masks with
        | [] -> None
        | _ ->
            let f d = List.fold masks ~init:1. ~f:(fun acc g -> acc *. g d) in
            let* t = of_mask f ~valid:(fun x -> Float.equal x 0. || Float.equal x 1.) ~sel:truthy in
            let v, intact =
              match payload with
              | [] -> (LL.Constant 1., true)
              | [ x ] -> (x, true)
              | x :: xs ->
                  ( List.fold xs ~init:x ~f:(fun acc x ->
                        LL.apply_op (Ops.Binop Ops.Mul) [| acc; x |]),
                    false )
            in
            Some (v, t, intact))
    | _ -> None
  in
  let* v, t, intact = selected in
  let* () = representable dom in
  Some (v, t, intact)

let f32_exact_const c = Float.equal (Int32.float_of_bits (Int32.bits_of_float c)) c

(* Stored reads that widen into f32 without rounding, so a single [Round_read (_, prec)] reproduces
   the narrow store on every backend without double-rounding f64 or wide integer leaves. *)
let safe_round_read_arg (r : LL.read) =
  match r with
  | LL.Read_get (src, _) ->
      Ops.widens_exactly ~from:(Lazy.force src.Tn.storage_prec) ~to_:Ops.single
  | LL.Read_constant c -> f32_exact_const c
  | LL.Read_local_scope _ | LL.Read_local _ | LL.Read_get_dynamic _ | LL.Read_merge_buffer _
  | LL.Read_constant_bits _ | LL.Read_round _ ->
      false

(* Computed payloads safe to evaluate inside a minted narrow [Read_local_scope] wrapped in
   [Round_read (_, prec)]: every read leaf widens into f32 without rounding, and any nested
   [Round_read] targets [prec] over a safe read, keeping f64, [Constant_bits], wide integers,
   dynamic gathers, merge buffers, mismatched rounding targets, and pre-existing scopes out of the
   narrow-scope admission (gh-ocannl-2810). *)
let rec safe_narrow_computed ~prec (s : LL.scalar_t) =
  match s with
  | LL.Get (src, _) -> Ops.widens_exactly ~from:(Lazy.force src.Tn.storage_prec) ~to_:Ops.single
  | LL.Round_read (r, p) -> Ops.equal_prec p prec && safe_round_read_arg r
  | LL.Constant _ | LL.Embed_index _ -> true
  | LL.Unop (_, (a, _)) -> safe_narrow_computed ~prec a
  | LL.Binop (_, (a, _), (b, _)) -> safe_narrow_computed ~prec a && safe_narrow_computed ~prec b
  | LL.Ternop (_, (a, _), (b, _), (c, _)) ->
      safe_narrow_computed ~prec a && safe_narrow_computed ~prec b && safe_narrow_computed ~prec c
  | LL.Constant_bits _ | LL.Local_scope _ | LL.Get_local _ | LL.Get_dynamic _
  | LL.Get_merge_buffer _ ->
      false

(* gh-ocannl-2730, gh-ocannl-2810: an unfolded definition stored its value at [y]'s precision, which
   is the value the composed reduction read; the scan computes the payload at the state's precision,
   wider for a narrow target. A payload whose own precision widens exactly into [y]'s needs nothing.
   A read (or f32-exact literal) widening into f32 is rounded to [y]'s precision in one step (a
   virtual source stays a read and inlines as a [Read_local_scope], gh-ocannl-2809); an already-
   rounded [Round_read] at [y]'s precision over such a read stays as-is with no double rounding
   (gh-ocannl-2811). An intact computed payload for an f16 or bf16 target is flagged for emission
   inside a minted narrow [Read_local_scope] wrapped in [Round_read (_, prec)]: native narrow
   backends compute the scope at [prec] while wide-compute cc computes at f32 and rounds once at the
   outer [Round_read], reproducing the materialized store on every backend. f64 sources, fp8
   computed payloads, [Constant_bits], wide integer leaves, mismatched rounding targets, and
   reassociated multi-factor products decline. *)
let restore_store_rounding ~(y : Tn.t) ~unfolded ~intact (payload : LL.scalar_t) =
  let prec = Lazy.force y.Tn.storage_prec in
  let* state = state_prec y in
  if (not unfolded) || Ops.equal_prec state prec then Some (payload, None)
  else
    let round_leaf own read =
      if Ops.widens_exactly ~from:own ~to_:prec then Some (payload, None)
      else if Ops.widens_exactly ~from:own ~to_:Ops.single then
        Some (LL.Round_read (read, prec), None)
      else None
    in
    match payload with
    | LL.Get (src, idcs) -> round_leaf (Lazy.force src.Tn.storage_prec) (LL.Read_get (src, idcs))
    | LL.Get_dynamic { tn; idcs; dyn_axis; dyn_value } ->
        round_leaf (Lazy.force tn.Tn.storage_prec)
          (LL.Read_get_dynamic { tn; idcs; dyn_axis; dyn_value })
    | LL.Constant c when f32_exact_const c -> round_leaf Ops.single (LL.Read_constant c)
    | LL.Round_read (r, p) when Ops.equal_prec p prec && safe_round_read_arg r ->
        Some (payload, None)
    | (LL.Unop _ | LL.Binop _ | LL.Ternop _ | LL.Embed_index _)
      when intact
           && (match prec with Ops.Half_prec _ | Ops.Bfloat16_prec _ -> true | _ -> false)
           && (not (LL.mentions_rng_conversion payload))
           && safe_narrow_computed ~prec payload ->
        Some (payload, Some prec)
    | LL.Constant _ | LL.Round_read _ | LL.Constant_bits _ | LL.Local_scope _ | LL.Get_local _
    | LL.Get_merge_buffer _ | LL.Unop _ | LL.Binop _ | LL.Ternop _ | LL.Embed_index _ ->
        None

let find_site rt pos (n : nest) : site option =
  let* op, rhs = accumulation n in
  let* _ = neutral op in
  (* Code the census cannot see anywhere ahead of the reduction -- staged code, say -- may write the
     selector or the payload's sources where [writers] does not look, so nothing is proven across
     it: neither a mask's definitions nor an unfolded operand's reads. *)
  let* () = Option.some_if (not (Array.existsi rt.opaque ~f:(fun i o -> o && i <= pos))) () in
  let y = n.tn in
  let* _ = state_prec y in
  let* outputs =
    Array.to_list n.idcs
    |> List.map ~f:(function
      | Idx.Iterator s -> Some (Some s)
      | Idx.Fixed_idx _ -> Some None
      | _ -> None)
    |> Option.all |> Option.map ~f:List.filter_opt
  in
  let* () = Option.some_if (not (List.contains_dup outputs ~compare:Idx.compare_symbol)) () in
  let is_output s = List.mem outputs s ~equal:Idx.equal_symbol in
  let* r =
    match List.filter n.loops ~f:(fun lp -> not (is_output lp.index)) with
    | [ r ] when r.from_ <= r.to_ -> Some r
    | _ -> None
  in
  let* s, first, unfolded = operand rt ~y ~pos rhs in
  let* () = Option.some_if (not (LL.scalar_mentions_tn ~merge_buffer:true y s)) () in
  List.find_map n.loops ~f:(fun q ->
      if (not (is_output q.index)) || q.from_ <> r.from_ || q.to_ <> r.to_ then None
      else
        let y_prec = Lazy.force y.Tn.storage_prec in
        let dom =
          {
            r = r.index;
            q = q.index;
            lo = r.from_;
            hi = r.to_;
            store_prec = y_prec;
            precs = [ y_prec ];
            values = [];
            next_d_id = ref 0;
          }
        in
        let* v, shape, intact = split rt dom ~pos:first ~op s in
        let* () = Option.some_if (not (index_mentions q.index v)) () in
        let* payload =
          subst_scalar
            (fun s -> Option.some_if (Idx.equal_symbol s r.index) (Idx.Iterator q.index))
            v
        in
        let* payload, payload_scope_prec =
          restore_store_rounding ~y ~unfolded:(first < pos) ~intact payload
        in
        let rows =
          List.filter n.loops ~f:(fun lp ->
              not (Idx.equal_symbol lp.index r.index || Idx.equal_symbol lp.index q.index))
        in
        Some
          { rows; y; y_idcs = n.idcs; op; scan = q; shape; payload; payload_scope_prec; unfolded })

(* {1 The extremum's gradient gate (gh-ocannl-1858)}

   The backward of a cumulative max (min) through [einmax1]'s product-space gate lowers to

   - [P[i, o] = where(M(i, o), v[i], -inf)], [Y[o] = -inf], [Y[o] = max(Y[o], P[i, o])] -- the
   forward, which [find_site] reads; - [C[o, i] = (Y[o] = P[i, o])], then [A[i, o] = 0], [A[i, o] +=
   where(C[o, i], g[o], 0)]; - [T[i] += where(M(i, o), A[i, o], 0)], reducing over [o]: O(n^2).

   So [T[i] += sum over the [o] selecting [i] of [Y[o] == v[i]] g[o]]: every position attaining an
   output's extremum takes its whole upstream gradient (duplication, the tie rule [einmax1]
   documents). [Y] reduces over nested selections, so it is monotone along the forward's direction,
   and with [o*] the first output selecting [i], [Y[o] == v[i]] iff [v[i] == Y[o*]] and [Y[o] ==
   Y[o*]] -- a sandwich, in the IEEE order where the two zeros are equal. The outputs equal to
   [Y[o*]] from [o*] on are a run, so [T[i] += [v[i] == Y[o*]] R[o*]], where [R] sums [g] over the
   rest of a run: a scan in the reverse direction carrying the run's sum and the previous [Y],
   restarting the sum where [Y] changes. The sum is regrouped (from the run's end), the comparisons
   are the composed form's own. *)

type gate = {
  g_rows : loop list;
  g_t : Tn.t;
  g_t_idcs : Idx.axis_index array;
  g_scan : loop;  (** [T]'s output loop over [i]: the scan's position [p]. *)
  g_shape : triangle;  (** [T]'s own triangle: the reverse of the forward's. *)
  g_y : LL.scalar_t;  (** [Y] at the forward output [p]. *)
  g_y_prec : Ops.prec;
  g_v : LL.scalar_t;  (** The forward payload at [p]. *)
  g_v_scope_prec : Ops.prec option;
      (** When [Some prec], [emit_gate] wraps [g_v] in a narrow [Read_local_scope] under
          [Round_read (_, prec)]. *)
  g_eq : LL.scalar_t -> LL.scalar_t -> LL.scalar_t;
      (** [v == y] with [C]'s own operand order and precisions. *)
  g_u : LL.scalar_t;  (** The upstream gradient at the forward output [p]. *)
  g_u_prec : Ops.prec;
  g_intermediates : (Tn.t * int list) list;
      (** Bypassed gate intermediates ([A], [C]) with all their writer positions. *)
}

let flip = function LL.Forward -> LL.Backward | LL.Backward -> LL.Forward

(* [sub] from a nest's target subscripts (plain iterators, or a fixed index matched exactly) to the
   indices a read of its node uses. *)
let unify (target : Idx.axis_index array) (read : Idx.axis_index array) =
  if Array.length target <> Array.length read then None
  else
    let* pairs =
      Array.to_list (Array.zip_exn target read)
      |> List.map ~f:(function
        | Idx.Iterator s, i -> Some (Some (s, i))
        | Idx.Fixed_idx k, Idx.Fixed_idx k' when k = k' -> Some None
        | _ -> None)
      |> Option.all
    in
    let pairs = List.filter_opt pairs in
    Some (fun s -> List.Assoc.find pairs ~equal:Idx.equal_symbol s)

let instantiate (n : nest) read =
  Option.bind (unify n.idcs read) ~f:(fun sub -> subst_scalar sub n.llsc)

let fill_of rt pos ~(tn : Tn.t) =
  match rt.stmts.(pos) with
  | LL.Zero_out tn' when Tn.equal tn tn' -> Some 0.
  | _ -> (
      match rt.nests.(pos) with
      | Some ({ llsc = LL.Constant c; _ } as n) when Tn.equal n.tn tn && covers_whole n -> Some c
      | _ -> None)

let find_gate rt pos (n : nest) : gate option =
  let* op, rhs = reduction n in
  let* () = Option.some_if (Ops.equal_binop op Ops.Add) () in
  let* () = Option.some_if (not (Array.existsi rt.opaque ~f:(fun i o -> o && i <= pos))) () in
  let t = n.tn in
  let t_prec = Lazy.force t.Tn.storage_prec in
  let* _ = state_prec t in
  let* outputs =
    Array.to_list n.idcs
    |> List.map ~f:(function
      | Idx.Iterator s -> Some (Some s)
      | Idx.Fixed_idx _ -> Some None
      | _ -> None)
    |> Option.all |> Option.map ~f:List.filter_opt
  in
  let* () = Option.some_if (not (List.contains_dup outputs ~compare:Idx.compare_symbol)) () in
  let is_output s = List.mem outputs s ~equal:Idx.equal_symbol in
  let* r =
    match List.filter n.loops ~f:(fun lp -> not (is_output lp.index)) with
    | [ r ] when r.from_ < r.to_ -> Some r
    | _ -> None
  in
  List.find_map n.loops ~f:(fun q ->
      if (not (is_output q.index)) || q.from_ <> r.from_ || q.to_ <> r.to_ then None
      else
        let dom =
          {
            r = r.index;
            q = q.index;
            lo = r.from_;
            hi = r.to_;
            store_prec = t_prec;
            precs = [ t_prec ];
            values = [];
            next_d_id = ref 0;
          }
        in
        let at_p s =
          subst_scalar
            (fun s -> Option.some_if (Idx.equal_symbol s r.index) (Idx.Iterator q.index))
            s
        in
        let* a, shape, _intact = split rt dom ~pos ~op:Ops.Add rhs in
        (* [A[i, o]]: one zero fill, then one accumulation covering it, both ahead of [T]'s. *)
        let* a_tn, a_idcs = match a with LL.Get (tn, idcs) -> Some (tn, idcs) | _ -> None in
        let* () = Option.some_if (index_mentions q.index a) () in
        let a_prec = Lazy.force a_tn.Tn.storage_prec in
        let* () = Option.some_if (Ops.equal_prec a_prec t_prec) () in
        let* z_pos, g_pos =
          match writers rt a_tn with [ z; g ] when g < pos -> Some (z, g) | _ -> None
        in
        let* zero = fill_of rt z_pos ~tn:a_tn in
        let* () = Option.some_if (Float.equal zero 0.) () in
        let* g_nest = rt.nests.(g_pos) in
        let* () = Option.some_if (covers_whole g_nest) () in
        let* g_op, g_rhs = reduction g_nest in
        let* () = Option.some_if (Ops.equal_binop g_op Ops.Add) () in
        (* [A += where(C, u, 0)], in [T]'s coordinates. *)
        let* g_rhs =
          Option.bind (unify g_nest.idcs a_idcs) ~f:(fun sub -> subst_scalar sub g_rhs)
        in
        let* c_tn, c_idcs, u, u_prec =
          match g_rhs with
          | LL.Ternop (Ops.Where, (LL.Get (c, ci), _), (u, u_prec), (z, _))
            when is_const rt dom ~before:g_pos 0. z ->
              Some (c, ci, u, u_prec)
          | _ -> None
        in
        (* Likewise [A] stores the gradient rounded to its precision, and the scan sums [u] itself:
           a plain read of a node stored at [A]'s precision. *)
        let* () =
          Option.some_if
            (Ops.equal_prec u_prec a_prec
            &&
            match u with
            | LL.Get (src, _) -> Ops.equal_prec (Lazy.force src.Tn.storage_prec) a_prec
            | _ -> false)
            ()
        in
        let* () = Option.some_if (not (index_mentions q.index u)) () in
        let* () = Option.some_if (not (LL.scalar_mentions_tn ~merge_buffer:true t u)) () in
        (* [C[o, i] = (Y[o] = P[i, o])], defined once ahead of the accumulation. *)
        let* c_pos, c_nest = definition rt c_tn in
        let* () = Option.some_if (c_pos < g_pos && covers_whole c_nest) () in
        let* c_body = instantiate c_nest c_idcs in
        let* (ya, ia, pa), (yb, ib, pb) =
          match c_body with
          | LL.Binop (Ops.Cmpeq, (LL.Get (ya, ia), pa), (LL.Get (yb, ib), pb)) ->
              Some ((ya, ia, pa), (yb, ib, pb))
          | _ -> None
        in
        let cmp x y = LL.Binop (Ops.Cmpeq, (x, pa), (y, pb)) in
        (* Either operand may be the extremum. *)
        List.find_map
          [ ((ya, ia), (yb, ib), fun ~v ~y -> cmp y v); ((yb, ib), (ya, ia), fun ~v ~y -> cmp v y) ]
          ~f:(fun ((y_tn, y_read), (p_tn, p_read), eq) ->
            (* [Y]: the neutral fill, then a forward the scan recognizer accepts, reading [P]. *)
            let* yf_pos, yr_pos =
              match writers rt y_tn with [ f; r ] when r < c_pos -> Some (f, r) | _ -> None
            in
            (* The equality computes at its node's precision (a homogeneous operation's arguments
               take the enclosing one), so the scan's -- at [T]'s -- is the same comparison only
               when [C], [Y] and [T] share a precision; the run test, at the state's widening of it,
               is then exact too. *)
            let y_prec = Lazy.force y_tn.Tn.storage_prec in
            let* () =
              Option.some_if
                (Ops.equal_prec (Lazy.force c_tn.Tn.storage_prec) y_prec
                && Ops.equal_prec y_prec t_prec)
                ()
            in
            let* y_nest = rt.nests.(yr_pos) in
            let* fwd = find_site rt yr_pos y_nest in
            let* fill = neutral fwd.op in
            let* () =
              Option.some_if (Ops.equal_binop fwd.op Ops.Max || Ops.equal_binop fwd.op Ops.Min) ()
            in
            let* y_fill = fill_of rt yf_pos ~tn:y_tn in
            let* () = Option.some_if (Float.equal y_fill fill) () in
            let* y_op, y_rhs = accumulation y_nest in
            let* () = Option.some_if (Ops.equal_binop y_op fwd.op) () in
            let* p_fwd_read =
              match y_rhs with LL.Get (p', ip) when Tn.equal p' p_tn -> Some ip | _ -> None
            in
            (* The forward's coordinates in [T]'s: its outputs as [C] reads [Y], its reduced loop
               [i]. *)
            let y_outputs =
              Array.to_list y_nest.idcs
              |> List.filter_map ~f:(function Idx.Iterator s -> Some s | _ -> None)
            in
            let* y_r =
              match
                List.filter y_nest.loops ~f:(fun lp ->
                    not (List.mem y_outputs lp.index ~equal:Idx.equal_symbol))
              with
              | [ lp ] -> Some lp
              | _ -> None
            in
            let* sub_y = unify y_nest.idcs y_read in
            let phi s =
              if Idx.equal_symbol s y_r.index then Some (Idx.Iterator q.index) else sub_y s
            in
            let* () =
              Option.some_if
                (match phi fwd.scan.index with
                | Some (Idx.Iterator s) -> Idx.equal_symbol s r.index
                | _ -> false)
                ()
            in
            let* () = Option.some_if (fwd.scan.from_ = r.from_ && fwd.scan.to_ = r.to_) () in
            (* Every other loop of the forward is a row, and stays one: its image reads neither of
               [T]'s triangular coordinates, or the scan would walk across rows (and could leave an
               index unbound). *)
            let triangular sym = Idx.equal_symbol sym r.index || Idx.equal_symbol sym q.index in
            let* () =
              Option.some_if
                (List.for_all y_nest.loops ~f:(fun lp ->
                     Idx.equal_symbol lp.index y_r.index
                     || Idx.equal_symbol lp.index fwd.scan.index
                     ||
                     match Option.bind (phi lp.index) ~f:Idx.affine_terms with
                     | Some (terms, _) -> not (List.exists terms ~f:(fun (_, s) -> triangular s))
                     | None -> false))
                ()
            in
            let* p_mapped =
              Array.to_list p_fwd_read
              |> List.map ~f:(Idx.subst_affine phi)
              |> Option.all |> Option.map ~f:Array.of_list
            in
            let* () = Option.some_if ([%equal: Idx.axis_index array] p_mapped p_read) () in
            (* One relation: [T]'s triangle is the forward's, read from the other side. *)
            let* () =
              Option.some_if
                (LL.equal_scan_direction shape.direction (flip fwd.shape.direction)
                && Bool.equal shape.inclusive fwd.shape.inclusive)
                ()
            in
            (* [T] is none of the nodes the gate reads. *)
            let* () =
              Option.some_if (not (List.exists [ y_tn; p_tn; a_tn; c_tn ] ~f:(Tn.equal t))) ()
            in
            let at_fwd_p s =
              subst_scalar
                (fun s ->
                  if Idx.equal_symbol s fwd.scan.index then Some (Idx.Iterator q.index) else phi s)
                s
            in
            let* v = at_fwd_p fwd.payload in
            let* () = Option.some_if (not (LL.scalar_mentions_tn ~merge_buffer:true t v)) () in
            (* [C] compares the STORED [P]; the scan compares [v] itself, which a backend may
               compute wider than [P] stores (the CPU's wide compute of a narrow precision). Accept
               only forms guaranteed to equal stored [P] at every compute width: a plain read stored
               at [P]'s precision, a [Round_read] at [P]'s precision over an f32-widening read
               (gh-ocannl-2810), or a narrow computed payload whose emission wraps it in a narrow
               [Read_local_scope] under [Round_read (_, y_prec)]. *)
            let v_matches_stored_p =
              match (fwd.payload_scope_prec, v) with
              | Some p, _ -> Ops.equal_prec p y_prec
              | None, LL.Get (src, _) -> Ops.equal_prec (Lazy.force src.Tn.storage_prec) y_prec
              | None, LL.Round_read (r, p) -> Ops.equal_prec p y_prec && safe_round_read_arg r
              | None, _ -> false
            in
            let* () = Option.some_if v_matches_stored_p () in
            (* What the scan reads at [T]'s position: nothing writes it in between. *)
            let quiet ~from tns =
              List.for_all tns ~f:(fun tn ->
                  List.for_all (writers rt tn) ~f:(fun w -> w < from || w >= pos))
            in
            let* () =
              Option.some_if
                (quiet ~from:yr_pos (read_nodes v) && quiet ~from:g_pos (read_nodes u))
                ()
            in
            let* y_at = at_p (LL.Get (y_tn, y_read)) in
            let* u_at = at_p u in
            let* () = representable dom in
            let rows =
              List.filter n.loops ~f:(fun lp ->
                  not (Idx.equal_symbol lp.index r.index || Idx.equal_symbol lp.index q.index))
            in
            Some
              {
                g_rows = rows;
                g_t = t;
                g_t_idcs = n.idcs;
                g_scan = q;
                g_shape = shape;
                g_y = y_at;
                g_y_prec = y_prec;
                g_v = v;
                g_v_scope_prec = fwd.payload_scope_prec;
                g_eq = (fun v y -> eq ~v ~y);
                g_u = u_at;
                g_u_prec = u_prec;
                g_intermediates = [ (a_tn, [ z_pos; g_pos ]); (c_tn, [ c_pos ]) ];
              }))

(* {1 Emission} *)

let wrap_narrow_scope ~(y : Tn.t) ~ordinal ~prec (payload : LL.scalar_t) : LL.scalar_t =
  let tn = payload_scope_node ~y ~ordinal prec in
  let id = LL.get_scope tn in
  LL.Round_read
    ( LL.Read_local_scope
        {
          id;
          body = LL.Set_local (id, payload);
          orig_indices = [| Idx.Fixed_idx 0 |];
          mint = LL.Inlined_computation;
        },
      prec )

let emit ~ordinal (s : site) : LL.t =
  let open LL in
  let prec = Option.value_exn (state_prec s.y) in
  let st = state_node ~y:s.y ~ordinal prec in
  let fill = Option.value_exn (neutral s.op) in
  let c = { prev = get_scope st; next = get_scope st; init = Constant fill } in
  let combine a b = apply_op (Ops.Binop s.op) [| a; b |] in
  let raw_payload =
    match s.payload_scope_prec with
    | None -> s.payload
    | Some p -> wrap_narrow_scope ~y:s.y ~ordinal ~prec:p s.payload
  in
  (* An exclusive scan's last step folds in a payload no output reads -- [v] at the scan's final
     position, which the composed form never selected, so a payload selected by a [Where] may not
     even be in range there. That step folds the neutral element instead, behind an index guard, the
     form lowering's own clamps take, which the renderers honor as a guard. *)
  let payload =
    if s.shape.inclusive then raw_payload
    else
      let iprec = Ops.index_prec () in
      let at = Embed_index (Idx.Iterator s.scan.index) in
      let cond =
        match s.shape.direction with
        | Forward -> Binop (Ops.Cmplt, (at, iprec), (Constant (Float.of_int s.scan.to_), iprec))
        | Backward -> Binop (Ops.Cmplt, (Constant (Float.of_int s.scan.from_), iprec), (at, iprec))
      in
      apply_op (Ops.Ternop Ops.Where) [| cond; raw_payload; Constant fill |]
  in
  let step = Set_local (c.next, combine (Get_local c.prev) payload) in
  let store x =
    Set { tn = s.y; idcs = s.y_idcs; llsc = combine (Get (s.y, s.y_idcs)) x; debug = "" }
  in
  let body =
    if s.shape.inclusive then unflat_lines [ step; store (Get_local c.next) ]
    else unflat_lines [ store (Get_local c.prev); step ]
  in
  wrap s.rows
    (Scan_loop
       {
         index = s.scan.index;
         from_ = s.scan.from_;
         to_ = s.scan.to_;
         direction = s.shape.direction;
         carried = [ c ];
         body;
       })

let emit_gate ~ordinal (g : gate) : LL.t =
  let open LL in
  let sprec = Option.value_exn (state_prec g.g_t) in
  let yprec = Option.value_exn (state_prec_of_prec g.g_y_prec) in
  let sum_tn = state_node ~y:g.g_t ~ordinal sprec in
  let ext_tn = state_node ~role:"extremum" ~y:g.g_t ~ordinal yprec in
  let s = { prev = get_scope sum_tn; next = get_scope sum_tn; init = Constant 0. } in
  let e = { prev = get_scope ext_tn; next = get_scope ext_tn; init = Constant 0. } in
  let where_ c a b = apply_op (Ops.Ternop Ops.Where) [| c; a; b |] in
  (* The run continues while the extremum holds; the first step's [prev] is [init], under a zero
     sum, so it never matters. *)
  let same = Binop (Ops.Cmpeq, (Get_local e.prev, g.g_y_prec), (g.g_y, g.g_y_prec)) in
  let sum_step =
    Set_local
      ( s.next,
        Binop (Ops.Add, (g.g_u, g.g_u_prec), (where_ same (Get_local s.prev) (Constant 0.), sprec))
      )
  in
  let ext_step = Set_local (e.next, g.g_y) in
  let store x =
    Set
      {
        tn = g.g_t;
        idcs = g.g_t_idcs;
        llsc = apply_op (Ops.Binop Ops.Add) [| Get (g.g_t, g.g_t_idcs); x |];
        debug = "";
      }
  in
  let g_v =
    match g.g_v_scope_prec with
    | None -> g.g_v
    | Some p -> wrap_narrow_scope ~y:g.g_t ~ordinal ~prec:p g.g_v
  in
  let body =
    if g.g_shape.inclusive then
      unflat_lines
        [ sum_step; ext_step; store (where_ (g.g_eq g_v g.g_y) (Get_local s.next) (Constant 0.)) ]
    else
      (* A strict selection's first output is the one after [i]: the state before the step. The
         scan's first position selects nothing, and its payload -- which the composed form never
         compared -- may be out of range there, so that step stays behind an index guard. *)
      let iprec = Ops.index_prec () in
      let at = Embed_index (Idx.Iterator g.g_scan.index) in
      let not_first =
        match g.g_shape.direction with
        | Backward -> Binop (Ops.Cmplt, (at, iprec), (Constant (Float.of_int g.g_scan.to_), iprec))
        | Forward -> Binop (Ops.Cmplt, (Constant (Float.of_int g.g_scan.from_), iprec), (at, iprec))
      in
      unflat_lines
        [
          store
            (where_ not_first
               (where_ (g.g_eq g_v (Get_local e.prev)) (Get_local s.prev) (Constant 0.))
               (Constant 0.));
          sum_step;
          ext_step;
        ]
  in
  wrap g.g_rows
    (Scan_loop
       {
         index = g.g_scan.index;
         from_ = g.g_scan.from_;
         to_ = g.g_scan.to_;
         direction = g.g_shape.direction;
         carried = [ s; e ];
         body;
       })

(* The scans into each target already in the routine, by the targets' uids: a later fixpoint round
   numbers its sites after them. *)
let existing_scans (stmts : LL.t array) =
  let counts = Hashtbl.create (module Int) in
  let rec go = function
    | LL.Seq (a, b) ->
        go a;
        go b
    | LL.For_loop { body; _ } -> go body
    | LL.Scan_loop { carried; body; _ } ->
        (* One per scan: the gradient gate's carries two states into one target. *)
        Option.iter
          (List.find_map carried ~f:(fun (c : LL.carried) -> state_owner c.prev.tn))
          ~f:(fun y -> Hashtbl.incr counts y);
        go body
    | _ -> ()
  in
  Array.iter stmts ~f:go;
  counts

(* Matches the rewrite-tier observation boundary (docs/design/gh-ocannl-483.md#observed-nodes): a
   node is protected from dead-intermediate pruning by declared non-virtual memory-mode intent or
   host observation intent. *)
let is_unobserved (tn : Tn.t) = (not (Tn.known_non_virtual tn)) && not (Tn.is_observable tn)

let reads_of_stmt (stmt : LL.t) =
  let accs, effs = LL.affine_relations stmt in
  let reads =
    List.filter_map accs ~f:(fun (a : Tn.t Affine.access) -> Option.some_if (not a.a_write) a.a_tn)
  in
  let merge_reads =
    List.filter_map effs ~f:(fun (e : Tn.t Affine.statement_effect) ->
        match e.e_kind with Affine.Merge_read tn -> Some tn | _ -> None)
  in
  Set.of_list (module Tn) (merge_reads @ reads)

let rewrite (llc : LL.t) : LL.t =
  let rt = routine_of llc in
  let sites =
    Array.to_list rt.nests
    |> List.filter_mapi ~f:(fun pos n ->
        Option.bind n ~f:(fun n ->
            if rt.opaque.(pos) then None
            else
              match find_site rt pos n with
              | Some s -> Some (pos, `Prefix s)
              | None -> Option.map (find_gate rt pos n) ~f:(fun g -> (pos, `Gate g))))
  in
  if List.is_empty sites then llc
  else
    let stmts = Array.copy rt.stmts in
    let reads = Array.copy rt.reads in
    let ordinals = existing_scans rt.stmts in
    let site_positions = Set.of_list (module Int) (List.map sites ~f:fst) in
    let candidates = Hashtbl.create (module Tn) in
    let add_candidate tn ws =
      let ws = List.sort ~compare:Int.compare ws in
      ignore (Hashtbl.add candidates ~key:tn ~data:ws : [ `Ok | `Duplicate ])
    in
    List.iter sites ~f:(fun (pos, site) ->
        let target = match site with `Prefix s -> s.y | `Gate g -> g.g_t in
        let ordinal = Option.value (Hashtbl.find ordinals target.Tn.uid) ~default:0 in
        Hashtbl.set ordinals ~key:target.Tn.uid ~data:(ordinal + 1);
        let replacement =
          match site with
          | `Prefix s ->
              List.iter s.unfolded ~f:(fun (tn, dpos) -> add_candidate tn [ dpos ]);
              emit ~ordinal s
          | `Gate g ->
              List.iter g.g_intermediates ~f:(fun (tn, ws) -> add_candidate tn ws);
              emit_gate ~ordinal g
        in
        stmts.(pos) <- replacement;
        reads.(pos) <- reads_of_stmt replacement);
    (* Drop provably dead, unobserved intermediates unfolded or bypassed by the rewritten sites so
       their unread nests do not inflate [Low_level.analyze_proc] visit counts (gh-ocannl-2959).
       Opaque statements (e.g. [Staged_compilation]) may read any node unseen by [reads], so keep
       all intermediates whenever any opaque statement exists in the routine. Count live external
       readers once and propagate removals via a worklist so long copy chains prune in linear
       time. *)
    if not (Array.exists rt.opaque ~f:Fn.id) then (
      let eligible = Hashtbl.create (module Tn) in
      Hashtbl.iteri candidates ~f:(fun ~key:tn ~data:ws ->
          if
            (not (List.exists ws ~f:(Set.mem site_positions)))
            && is_unobserved tn
            && List.equal Int.equal (writers rt tn) ws
          then Hashtbl.set eligible ~key:tn ~data:ws);
      let ext_readers = Hashtbl.create (module Tn) in
      Array.iteri reads ~f:(fun p rset ->
          Set.iter rset ~f:(fun tn ->
              match Hashtbl.find eligible tn with
              | Some ws when not (List.mem ws p ~equal:Int.equal) -> Hashtbl.incr ext_readers tn
              | _ -> ()));
      let worklist = Queue.create () in
      Hashtbl.iteri eligible ~f:(fun ~key:tn ~data:ws ->
          if Option.value (Hashtbl.find ext_readers tn) ~default:0 = 0 then
            Queue.enqueue worklist (tn, ws));
      let removed = ref (Set.empty (module Int)) in
      let rec drain () =
        match Queue.dequeue worklist with
        | None -> ()
        | Some (_, ws) ->
            if not (List.exists ws ~f:(Set.mem !removed)) then
              List.iter ws ~f:(fun w ->
                  removed := Set.add !removed w;
                  stmts.(w) <- LL.Noop;
                  Set.iter reads.(w) ~f:(fun dep ->
                      match Hashtbl.find eligible dep with
                      | Some dep_ws when not (List.mem dep_ws w ~equal:Int.equal) ->
                          let count = Hashtbl.find_exn ext_readers dep - 1 in
                          Hashtbl.set ext_readers ~key:dep ~data:count;
                          if count = 0 then Queue.enqueue worklist (dep, dep_ws)
                      | _ -> ()));
            drain ()
      in
      drain ());
    LL.unflat_lines (Array.to_list stmts)
