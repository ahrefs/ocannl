(* The nest view of raw lowered code shared by the rewrite tier's recognizers; the contract is in
   the interface. *)

open Base
module LL = Low_level
module Tn = Tnode
module Idx = Indexing

let ( let* ) x f = Option.bind x ~f

(* {1 Nests}

   Every [Accum_op] lowers to one top-level nest: serial loops from the outside in and a single
   [Set] at the bottom. The recognizers read nests, never raw statements, so a guard, a scan or a
   hardware-annotated loop anywhere in a statement makes it invisible to them. *)

type loop = { index : Idx.symbol; from_ : int; to_ : int }
type nest = { loops : loop list; tn : Tn.t; idcs : Idx.Index_vec.t; llsc : LL.scalar_t }

let nest_of (stmt : LL.t) : nest option =
  let rec go loops = function
    | LL.For_loop { index; from_; to_; body; axis = LL.Serial } ->
        go ({ index; from_; to_ } :: loops) body
    | LL.Set { tn; idcs; llsc; _ } -> Some { loops = List.rev loops; tn; idcs; llsc }
    | _ -> None
  in
  go [] stmt

(* Whether a statement holds code the census cannot see, or that the rewrite must not move a write
   across: a query over the statement's effect rows (gh-ocannl-1016), the one view of what runs
   beside its accesses. *)
let opaque_effect (e : Tn.t Affine.statement_effect) =
  match e.e_kind with
  | Affine.Staged | Affine.Barrier -> true
  | Affine.Mma ->
      (* A code-motion barrier as a construct, whatever its scalar fallback spells (gh-1001). *)
      true
  | Affine.Scope_body ->
      (* The census is the same relations, which descend into a scope body at its use site: what a
         body reads or writes -- an impure one included, whose purity only the optimizer checks,
         downstream of the tier -- is counted at the top-level statement holding it, where it runs
         (gh-ocannl-1050). A body's staged code or barrier is a row of its own. *)
      false
  | Affine.Local_write _ | Affine.Local_read _ | Affine.Local_declare _ | Affine.Merge_read _ ->
      false

let wrap loops body =
  List.fold_right loops ~init:body ~f:(fun { index; from_; to_ } body ->
      LL.For_loop { index; from_; to_; body; axis = LL.Serial })

let mentions sym (idcs : Idx.Index_vec.t) =
  Idx.Index_vec.exists idcs ~f:(function Idx.Iterator s -> Idx.equal_symbol s sym | _ -> false)

let is_loop (n : nest) sym = List.exists n.loops ~f:(fun lp -> Idx.equal_symbol lp.index sym)

(* [reduction n] is the accumulation operator and the accumulated operand of a nest of the shape
   [lhs[i] := lhs[i] op rhs] (either operand order for a commutative [op]) where [rhs] does not read
   [lhs]. *)
let reduction (n : nest) : (Ops.binop * LL.scalar_t) option =
  let self = function
    | LL.Get (tn, idcs) -> Tn.equal tn n.tn && Idx.Index_vec.equal idcs n.idcs
    | _ -> false
  in
  let plain op rhs =
    if LL.scalar_mentions_tn ~merge_buffer:true n.tn rhs then None else Some (op, rhs)
  in
  match n.llsc with
  | LL.Binop (op, (acc, _), (rhs, _)) when self acc -> plain op rhs
  | LL.Binop (((Ops.Add | Ops.Max) as op), (rhs, _), (acc, _)) when self acc -> plain op rhs
  | _ -> None

(* An elementwise definition: the value reads no cell of its own target. *)
let pointwise (n : nest) = not (LL.scalar_mentions_tn ~merge_buffer:true n.tn n.llsc)

(* [s] with every index rewritten by [idx], every read [get] answers replaced, and every local read
   [local] answers replaced, and whether any read was replaced. Only plain arithmetic moves: a
   scope, a dynamic, a merge-buffer or an unhandled local read declines. *)
let rec map_scalar_impl ?(local = fun _ -> None) ?has_get
    ~(idx : Idx.axis_index -> Idx.axis_index option)
    ~(get : Tn.t -> Idx.Index_vec.t -> LL.scalar_t option) (s : LL.scalar_t) :
    (LL.scalar_t * bool) option =
  let idcs a =
    Idx.Index_vec.to_list a |> List.map ~f:idx |> Option.all |> Option.map ~f:Idx.Index_vec.of_list
  in
  (* An argument whose subtree was substituted takes the substitute's precision. *)
  let arg (s, prec) =
    let* s', changed = map_scalar_impl ~local ?has_get ~idx ~get s in
    Some ((s', if changed then LL.scalar_precision s' else prec), changed)
  in
  let rec map_read (r : LL.read) : LL.read option =
    match r with
    | LL.Read_get (tn, i) ->
        (* Decline substituting a definition under a rounding (gh-ocannl-2871): replacing a read
           with another node's load drops the intermediate storage rounding; keep index remapping so
           [Prefix_scan.find_gate] still maps already-rounded payloads. When [has_get] is supplied
           (by [unfold]), check eligibility without triggering recursive/effectful expansion. *)
        let blocked = match has_get with Some f -> f tn i | None -> Option.is_some (get tn i) in
        if blocked then None
        else
          let* i = idcs i in
          Some (LL.Read_get (tn, i))
    | LL.Read_local id -> ( match local id with Some _ -> None | None -> None)
    | LL.Read_constant _ | LL.Read_constant_bits _ -> Some r
    | LL.Read_round (inner, t) ->
        let* inner = map_read inner in
        Some (LL.Read_round (inner, t))
    | LL.Read_local_scope _ | LL.Read_get_dynamic _ | LL.Read_merge_buffer _ -> None
  in
  match s with
  | LL.Get (tn, i) -> (
      match get tn i with
      | Some s' -> Some (s', true)
      | None ->
          let* i = idcs i in
          Some (LL.Get (tn, i), false))
  | LL.Get_local id -> ( match local id with Some s' -> Some (s', true) | None -> None)
  | LL.Round_read (r, t) ->
      let* r = map_read r in
      Some (LL.Round_read (r, t), false)
  | LL.Embed_index i ->
      let* i = idx i in
      Some (LL.Embed_index i, false)
  | LL.Constant _ | LL.Constant_bits _ -> Some (s, false)
  | LL.Unop (op, a) ->
      let* a, ca = arg a in
      Some (LL.Unop (op, a), ca)
  | LL.Binop (op, a, b) ->
      let* a, ca = arg a in
      let* b, cb = arg b in
      Some (LL.Binop (op, a, b), ca || cb)
  | LL.Ternop (op, a, b, c) ->
      let* a, ca = arg a in
      let* b, cb = arg b in
      let* c, cc = arg c in
      Some (LL.Ternop (op, a, b, c), ca || cb || cc)
  | LL.Local_scope _ | LL.Get_dynamic _ | LL.Get_merge_buffer _ -> None

let map_scalar ~idx ~get s = map_scalar_impl ~idx ~get s

(* The rewrite's view of a routine: its top-level statements, their nests, and the census -- who
   writes what, what each statement reads, and which statements hold code the census cannot see --
   read off each statement's relations (gh-ocannl-1050), which enter loop, scan, guard and scope
   bodies alike. A merge-buffer read counts as a read of its source node, conservatively. *)
type routine = {
  stmts : LL.t array;
  nests : nest option array;
  writers : (Tn.t, int list) Hashtbl.t;
  reads : Set.M(Tn).t array;
  opaque : bool array;
}

let routine_of (llc : LL.t) : routine =
  let stmts = Array.of_list (LL.flat_lines [ llc ]) in
  let writers = Hashtbl.create (module Tn) in
  let census =
    Array.mapi stmts ~f:(fun pos stmt ->
        let accs, effs = LL.affine_relations stmt in
        let nodes l = Set.of_list (module Tn) l in
        let writes, reads = List.partition_tf accs ~f:(fun (a : Tn.t Affine.access) -> a.a_write) in
        Set.iter
          (nodes (List.map writes ~f:(fun a -> a.a_tn)))
          ~f:(fun tn -> Hashtbl.add_multi writers ~key:tn ~data:pos);
        let merge_reads =
          List.filter_map effs ~f:(fun (e : Tn.t Affine.statement_effect) ->
              match e.e_kind with Affine.Merge_read tn -> Some tn | _ -> None)
        in
        ( nodes (merge_reads @ List.map reads ~f:(fun a -> a.a_tn)),
          List.exists effs ~f:opaque_effect ))
  in
  {
    stmts;
    nests = Array.map stmts ~f:nest_of;
    writers;
    reads = Array.map census ~f:fst;
    opaque = Array.map census ~f:snd;
  }

let writers r tn = Hashtbl.find_multi r.writers tn |> List.sort ~compare:Int.compare
let reads_at r pos = r.reads.(pos)

let readers r tn =
  List.filter (List.range 0 (Array.length r.stmts)) ~f:(fun pos -> Set.mem r.reads.(pos) tn)

(* The positions reading [tn] other than the statements writing it (an accumulation reads its own
   target). *)
let outside_readers r tn =
  let ws = writers r tn in
  List.filter (readers r tn) ~f:(fun pos -> not (List.mem ws pos ~equal:Int.equal))

let target_of r pos =
  match (r.stmts.(pos), r.nests.(pos)) with
  | LL.Zero_out tn, _ -> Some tn
  | _, Some n -> Some n.tn
  | _ -> None

(* [tn]'s writers are a zeroing followed by accumulating nests: its value is the sum of their
   contributions, [(zeroing, [(position, nest, contribution)])]. *)
let accumulated r tn =
  match writers r tn with
  | z :: accs when match r.stmts.(z) with LL.Zero_out tn' -> Tn.equal tn tn' | _ -> false ->
      List.map accs ~f:(fun pos ->
          let* n = r.nests.(pos) in
          match reduction n with Some (Ops.Add, rhs) -> Some (pos, n, rhs) | _ -> None)
      |> Option.all
      |> Option.map ~f:(fun accs -> (z, accs))
  | _ -> None

(* The one pointwise nest defining [tn], if it is defined exactly once and elementwise. *)
let definition r tn =
  match writers r tn with
  | [ pos ] -> Option.bind r.nests.(pos) ~f:(fun n -> Option.some_if (pointwise n) (pos, n))
  | _ -> None

(* Whether a nest writes every cell of its node, once: each axis a plain iterator of its own loop
   over the axis's whole extent, or the fixed index of a unit axis. Instantiating a definition at
   arbitrary subscripts is sound only then -- a partial writer's node keeps whatever else it held in
   the cells it skips. *)
let covers_whole (n : nest) =
  let dims = Lazy.force n.tn.Tn.dims in
  Idx.Dims.length dims = Idx.Index_vec.length n.idcs
  && List.length n.loops
     = Idx.Index_vec.count n.idcs ~f:(function Idx.Iterator _ -> true | _ -> false)
  && Idx.Index_vec.for_alli n.idcs ~f:(fun a -> function
    | Idx.Fixed_idx k -> k = 0 && Idx.Dims.get dims a = 1
    | Idx.Iterator s -> (
        match List.find n.loops ~f:(fun lp -> Idx.equal_symbol lp.index s) with
        | Some lp -> lp.from_ = 0 && lp.to_ = Idx.Dims.get dims a - 1
        | None -> false)
    | _ -> false)
  && not
       (List.contains_dup ~compare:Idx.compare_symbol
          (Idx.Index_vec.to_list n.idcs
          |> List.filter_map ~f:(function Idx.Iterator s -> Some s | _ -> None)))

type shared_binding = { id : LL.scope_id; rhs : LL.scalar_t }
type unfolded = { bindings : shared_binding list; expr : LL.scalar_t; defs : int list }

module Unfold_key = struct
  type arg = Iter of Idx.symbol | Fixed of int [@@deriving compare, hash, sexp_of]
  type t = int * arg list [@@deriving compare, hash, sexp_of]
end

(* The expression a read stands for, unfolded through single-writer elementwise definitions and
   constant fills (short of the [stop] nodes) that write their whole node at a position before
   [before] -- where the reads being replaced ran -- with the positions of the definitions it went
   through. A definition's target symbols map positionally to the read's indices (a read whose
   subscript rank differs from its definition's declines). Each recursive call passes [~before:pos]
   with [0 <= pos < before], so termination is guaranteed without a depth cap; compound definitions
   referenced more than once at the same [(pos, subscripts)] are unfolded once into [bindings] and
   read via placeholder [Get_local], keeping unfolding linear in the DAG without declining shared
   intermediates. *)
let unfold r ~stop ~before (s : LL.scalar_t) : unfolded option =
  let is_leaf_scalar = function
    | LL.Constant _ | LL.Constant_bits _ | LL.Embed_index _ -> true
    | _ -> false
  in
  let instantiate_nest (n : nest) (idcs : Idx.Index_vec.t) =
    let* pairs =
      match List.zip (Idx.Index_vec.to_list n.idcs) (Idx.Index_vec.to_list idcs) with
      | Ok ps -> Some ps
      | Unequal_lengths -> None
    in
    let subst =
      List.filter_map pairs ~f:(function Idx.Iterator s, i -> Some (s, i) | _ -> None)
    in
    let plain =
      List.for_all pairs ~f:(function
        | Idx.Iterator _, (Idx.Iterator _ | Idx.Fixed_idx _) -> true
        | Idx.Fixed_idx k, Idx.Fixed_idx k' -> k = k'
        | _ -> false)
      && List.length n.loops = List.length subst
      && List.for_all n.loops ~f:(fun lp -> List.Assoc.mem subst ~equal:Idx.equal_symbol lp.index)
    in
    if not plain then None
    else
      let key_args =
        List.map subst ~f:(fun (_, i) ->
            match i with
            | Idx.Iterator s -> Unfold_key.Iter s
            | Idx.Fixed_idx k -> Unfold_key.Fixed k
            | _ -> assert false)
      in
      let idx = function
        | Idx.Iterator s -> List.Assoc.find subst ~equal:Idx.equal_symbol s
        | Idx.Fixed_idx _ as i -> Some i
        | _ -> None
      in
      let* body, _ = map_scalar ~idx ~get:(fun _ _ -> None) n.llsc in
      Some (key_args, body)
  in
  let refcount : (Unfold_key.t, int) Hashtbl.t = Hashtbl.create (module Unfold_key) in
  let visited : Hash_set.M(Unfold_key).t = Hash_set.create (module Unfold_key) in
  let rec count ~before (sc : LL.scalar_t) =
    match sc with
    | LL.Get (tn, idcs) -> (
        if not (List.mem stop tn ~equal:Tn.equal) then
          match writers r tn with
          | [ pos ] when pos < before -> (
              match (r.stmts.(pos), r.nests.(pos)) with
              | LL.Zero_out _, _ -> ()
              | _, Some n when pointwise n && covers_whole n && not (is_leaf_scalar n.llsc) -> (
                  match instantiate_nest n idcs with
                  | Some (key_args, body) ->
                      let key = (pos, key_args) in
                      Hashtbl.incr refcount key;
                      if not (Hash_set.mem visited key) then (
                        Hash_set.add visited key;
                        count ~before:pos body)
                  | None -> ())
              | _ -> ())
          | _ -> ())
    | LL.Unop (_, (a, _)) -> count ~before a
    | LL.Binop (_, (a, _), (b, _)) ->
        count ~before a;
        count ~before b
    | LL.Ternop (_, (a, _), (b, _), (c, _)) ->
        count ~before a;
        count ~before b;
        count ~before c
    | LL.Embed_index _ | LL.Constant _ | LL.Constant_bits _ | LL.Local_scope _ | LL.Get_local _
    | LL.Get_dynamic _ | LL.Get_merge_buffer _ | LL.Round_read _ ->
        ()
  in
  count ~before s;
  let bound : (Unfold_key.t, LL.scope_id) Hashtbl.t = Hashtbl.create (module Unfold_key) in
  let bindings = ref [] in
  let next_slot = ref 0 in
  let defs = ref [] in
  let exception Unfold_blocked in
  let rec go ~before (s : LL.scalar_t) : LL.scalar_t option =
    let get tn idcs =
      if List.mem stop tn ~equal:Tn.equal then None
      else
        match writers r tn with
        | [ pos ] when pos < before -> (
            match (r.stmts.(pos), r.nests.(pos)) with
            | LL.Zero_out _, _ ->
                defs := pos :: !defs;
                Some (LL.Constant 0.)
            | _, Some ({ llsc = LL.Constant c; _ } as n) when covers_whole n ->
                defs := pos :: !defs;
                Some (LL.Constant c)
            | _, Some n when pointwise n && covers_whole n -> (
                match instantiate_nest n idcs with
                | None -> None
                | Some (key_args, body) -> (
                    let key = (pos, key_args) in
                    match Hashtbl.find bound key with
                    | Some id -> Some (LL.Get_local id)
                    | None ->
                        let shared =
                          (not (is_leaf_scalar n.llsc))
                          && Hashtbl.find refcount key |> Option.value ~default:0 > 1
                        in
                        let rhs =
                          match go ~before:pos body with
                          | Some rhs -> rhs
                          | None -> raise Unfold_blocked
                        in
                        defs := pos :: !defs;
                        if shared then (
                          let scope_id = !next_slot in
                          Int.incr next_slot;
                          let id : LL.scope_id = { tn; scope_id } in
                          Hashtbl.set bound ~key ~data:id;
                          bindings := { id; rhs } :: !bindings;
                          Some (LL.Get_local id))
                        else Some rhs))
            | _ -> None)
        | _ -> None
    in
    let would_unfold tn idcs =
      (not (List.mem stop tn ~equal:Tn.equal))
      &&
      match writers r tn with
      | [ pos ] when pos < before -> (
          match (r.stmts.(pos), r.nests.(pos)) with
          | LL.Zero_out _, _ -> true
          | _, Some ({ llsc = LL.Constant _; _ } as n) when covers_whole n -> true
          | _, Some n when pointwise n && covers_whole n -> Option.is_some (instantiate_nest n idcs)
          | _ -> false)
      | _ -> false
    in
    let* s, _ =
      map_scalar_impl
        ~local:(fun id -> Some (LL.Get_local id))
        ~has_get:would_unfold ~idx:Option.some ~get s
    in
    Some s
  in
  match go ~before s with
  | Some expr -> Some { bindings = List.rev !bindings; expr; defs = List.rev !defs }
  | None | (exception Unfold_blocked) -> None

let unfolded_reads (u : unfolded) =
  let reads = ref [] in
  let collect s =
    map_scalar_impl
      ~local:(fun id -> Some (LL.Get_local id))
      ~idx:Option.some
      ~get:(fun tn i ->
        reads := (tn, i) :: !reads;
        None)
      s
  in
  let* _ = List.map u.bindings ~f:(fun b -> collect b.rhs) |> Option.all in
  let* _ = collect u.expr in
  Some !reads

let bind_shared (u : unfolded) ~fresh ~idx ~get =
  let locals = List.map u.bindings ~f:(fun b -> (b.id.scope_id, fresh b.id)) in
  let local (id : LL.scope_id) =
    List.Assoc.find locals ~equal:Int.equal id.scope_id |> Option.map ~f:(fun l -> LL.Get_local l)
  in
  let instantiate s = Option.map (map_scalar_impl ~local ~idx ~get s) ~f:fst in
  let* stmts =
    List.map2_exn u.bindings locals ~f:(fun b (_, id) ->
        let* rhs = instantiate b.rhs in
        Some [ LL.Declare_local { id; needs_init = false }; LL.Set_local (id, rhs) ])
    |> Option.all
  in
  let* expr = instantiate u.expr in
  Some (List.concat stmts, expr)

(* {2 Index arithmetic} *)

let subst_scalar ?(get = fun _ _ -> None) sub s =
  Option.map (map_scalar ~idx:(Idx.subst_affine sub) ~get s) ~f:fst
