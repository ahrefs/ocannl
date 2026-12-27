(* What the online-softmax rewrite's shapes share; the contract is in the interface. *)

open Base
module LL = Low_level
module Tn = Tnode
module Idx = Indexing
open Lowered_nests
open Rewrite_kit

type root = Declared of Tn.provenance | Slice_parent | Observable | Reader of int
type intent_root_fn = Tn.t -> (Tn.t * root) option

(* This runs before optimization. A placement chosen for a lineage cannot protect a definition. *)
let intent_root_of_placements (plc : Tn.Placements.open_) (tn : Tn.t) =
  match Tn.declared_mode tn with
  | Some (_, provenance) when Tn.known_non_virtual tn -> Some (tn, Declared provenance)
  | _ when Tn.Placements.is_materialize_requested plc tn ->
      Some (tn, Declared (Tn.Site "1005:request-materialize"))
  | _ when Tn.Placements.is_alias_parent plc tn -> Some (tn, Slice_parent)
  | _ when Tn.Placements.is_effective_observable_open plc tn -> Some (tn, Observable)
  | _ -> None

let is_unobserved ~intent_root tn = Option.is_none (intent_root tn)

let report_refusal ~rewrite (tn, root) =
  if Utils.settings.log_level > 1 then
    let why =
      match root with
      | Declared provenance -> "declared memory mode at " ^ Tn.provenance_to_string provenance
      | Slice_parent -> "slice backing storage"
      | Observable -> "observation request"
      | Reader pos -> Printf.sprintf "raw reader at statement %d" pos
    in
    Stdio.eprintf "online_softmax: %s declined for %a [%s] (%s)\n%!" rewrite Tn.Debug_name.output
      (Tn.debug_name tn) (Tn.id tn) why

let report_reader_shape ~expected tn positions =
  if Utils.settings.log_level > 1 then
    let statements = String.concat ~sep:", " (List.map positions ~f:Int.to_string) in
    Stdio.eprintf
      "online_softmax: backward fusion reader shape miss for %a [%s] (expected %s, reader \
       statements [%s])\n\
       %!"
      Tn.Debug_name.output (Tn.debug_name tn) (Tn.id tn) expected statements

let allow_unobserved ~intent_root ~rewrite nodes =
  match List.find_map nodes ~f:intent_root with
  | None -> Some ()
  | Some root ->
      report_refusal ~rewrite root;
      None

(* {1 Minted nodes}

   The rewrite mints scalar nodes for its scope locals -- the carried state of the scan, the score
   it reads once per step, the hoisted probability. Each is declared [Virtual] at creation: a scope
   local's node names and types the local and is never a buffer. *)

let provenance = Tn.Site "483:online-softmax-state"

(* A node is keyed by its role, with whatever else its shape and precision vary by. *)
module Minted = Minted.Make (struct
  let own_namespace = "rewrite"

  module Key = String
end)

(* Memoized per [like], label AND precision: one scalar per role and width, so a request at another
   precision is a node of its own rather than the first request's node at the wrong width. *)
let scalar_node ~label ~(like : Tn.t) prec =
  Minted.mint
    ~kind:(Minted { role = Minted_virtual; by = provenance })
    ~like
    ~key:(label ^ "@" ^ Ops.prec_string prec)
    ~label
    ~dims:(lazy [| 1 |])
    prec

(* {1 Axis roles}

   The recognizer relates nests through the axes of the nodes they share, never through loop
   symbols, which every nest mints afresh. The max-reduction fixes the vocabulary: each of its loops
   is a row of the max -- [Row a], named by the axis [a] of the max it indexes -- or the one
   [Reduced] axis. A node's signature gives each of its axes a role or a fixed index; reading a
   signed node in another nest binds that nest's loop symbols to roles, and a write through bound
   symbols signs the written node. *)

type role =
  | Row of int
  | Reduced
  | Chan of int
      (** A loop the max-reduction does not have: a contraction's channel (the fused backward's
          value width is [Chan 0], its head width [Chan 1]). *)
[@@deriving equal, compare, sexp_of]

type slot = Role of role | Fixed of int
type signature = slot array
type env = (Idx.symbol * role) list
type vocabulary = { env : env; extents : (role * int) list  (** Each role's inclusive bound. *) }

let role_of (env : env) s = List.Assoc.find env ~equal:Idx.equal_symbol s

(* [bind env sg idcs] extends [env] with what a read at [idcs] of a node signed [sg] imposes: a role
   slot wants a loop symbol carrying that role (fresh, or already bound to it) and a fixed slot
   wants that fixed index. Roles are injective over symbols. *)
let bind (env : env) (sg : signature) (idcs : Idx.Index_vec.t) : env option =
  if Array.length sg <> Idx.Index_vec.length idcs then None
  else
    Idx.Index_vec.foldi idcs ~init:(Some env) ~f:(fun i env idx ->
        Option.bind env ~f:(fun env ->
            match (sg.(i), idx) with
            | Fixed k, Idx.Fixed_idx k' when k = k' -> Some env
            | Role r, Idx.Iterator s -> (
                match role_of env s with
                | Some r' -> Option.some_if (equal_role r r') env
                | None ->
                    Option.some_if
                      (not (List.exists env ~f:(fun (_, r') -> equal_role r r')))
                      ((s, r) :: env))
            | _ -> None))

(* [sign env idcs] is the signature a write at [idcs] gives its node under [env]: every iterator
   bound, no symbol indexing two axes, nothing but iterators and fixed indices. *)
let sign (env : env) (idcs : Idx.Index_vec.t) : signature option =
  let seen = ref [] in
  Idx.Index_vec.to_list idcs
  |> List.map ~f:(function
    | Idx.Fixed_idx k -> Some (Fixed k)
    | Idx.Iterator s when not (List.mem !seen s ~equal:Idx.equal_symbol) ->
        seen := s :: !seen;
        Option.map (role_of env s) ~f:(fun r -> Role r)
    | _ -> None)
  |> Option.all |> Option.map ~f:Array.of_list

let roles_of (sg : signature) =
  Array.to_list sg |> List.filter_map ~f:(function Role r -> Some r | Fixed _ -> None)

let same_roles a b =
  let sort = List.sort ~compare:compare_role in
  List.equal equal_role (sort (roles_of a)) (sort (roles_of b))

(* [consistent voc env loops] holds when [env] binds exactly the loops of a nest, each over the full
   extent its role has in the vocabulary. *)
let consistent (voc : vocabulary) (env : env) (loops : loop list) =
  List.length env = List.length loops
  && List.for_all loops ~f:(fun lp ->
      match role_of env lp.index with
      | None -> false
      | Some r ->
          lp.from_ = 0
          && Option.equal Int.equal (List.Assoc.find voc.extents ~equal:equal_role r) (Some lp.to_))

(* The reads of signed nodes in a fresh nest: the bindings they impose together, if consistent. *)
let reads_in voc (n : nest) (reads : (signature * Idx.Index_vec.t) list) =
  List.fold reads ~init:(Some []) ~f:(fun env (sg, idcs) ->
      let* env = env in
      bind env sg idcs)
  |> Option.filter ~f:(fun env -> consistent voc env n.loops)

let one = function [ x ] -> Some x | _ -> None
let pos_of (pos, _, _) = pos

(* The two plain reads of a product, in its operand order. *)
let product = function
  | LL.Binop (Ops.Mul, (LL.Get (a, ai), _), (LL.Get (b, bi), _)) -> Some ((a, ai), (b, bi))
  | _ -> None

(* The read of [tn] in a product of two plain reads, and the other one. *)
let factor rhs tn =
  let* (a, ai), (b, bi) = product rhs in
  if Tn.equal a tn && not (Tn.equal b tn) then Some (ai, (b, bi))
  else if Tn.equal b tn && not (Tn.equal a tn) then Some (bi, (a, ai))
  else None

(* [reads_in] for a nest with one loop more than the reads bind: that loop is the channel [Chan c],
   of the extent the vocabulary already gives it or, the first time, of its own. *)
let with_channel (voc : vocabulary) env (n : nest) reads c =
  let* env =
    List.fold reads ~init:(Some env) ~f:(fun env (sg, idcs) ->
        let* env = env in
        bind env sg idcs)
  in
  let* lp = one (List.filter n.loops ~f:(fun lp -> Option.is_none (role_of env lp.index))) in
  let* () = Option.some_if (lp.from_ = 0 && lp.from_ <= lp.to_) () in
  let known = List.Assoc.find voc.extents ~equal:equal_role (Chan c) in
  let* () = Option.some_if (Option.for_all known ~f:(Int.equal lp.to_)) () in
  let voc =
    if Option.is_some known then voc else { voc with extents = (Chan c, lp.to_) :: voc.extents }
  in
  let env = (lp.index, Chan c) :: env in
  Option.some_if (consistent voc env n.loops) (voc, env)

let has_role sg r = List.mem (roles_of sg) r ~equal:equal_role

(* {1 The online normalizer}

   The four nests the composed softmax lowers to,

   [m := max over t of x; n := x - m; e := exp n; l := sum over t of e]

   (with [m]'s neutral-element initialization and [l]'s zeroing), become one scan per row carrying
   the running max and the rescaled running sum, writing both trajectories to [m] and [l]: [m'] =
   max(m, x); [l'] = l * exp(m - m') + exp(x - m'). The pointwise nests stay: they define [n] and
   [e] for whoever reads them, and the virtualizer inlines them per cell. *)

type normalizer = {
  a_init : int;  (** The position of [m]'s initialization. *)
  a : int;  (** The max-reduction. *)
  c_init : int;  (** [l]'s zeroing. *)
  c : int;  (** The sum-reduction. *)
  m : Tn.t;
  l : Tn.t;
  x : Tn.t;
  x_idcs : Idx.Index_vec.t;
  rows : loop list;  (** The max-reduction's loops other than [t], in their order. *)
  t : loop;
  m_idcs : Idx.Index_vec.t;
  l_idcs : Idx.Index_vec.t;  (** [l]'s cell in the max-reduction's symbols. *)
  voc : vocabulary;  (** The max-reduction's roles and their extents. *)
  sig_x : signature;
  sig_m : signature;
  sig_l : signature;
  n : Tn.t;  (** The shifted scores [x - m]. *)
  e : Tn.t;  (** The exponential [exp n]. *)
  e_pos : int;  (** [e]'s pointwise definition. *)
  sig_e : signature;
}

(* The vocabulary: a max-reduction over exactly one loop of a plain read. *)
let max_reduce (n : nest) =
  match reduction n with
  | Some (Ops.Max, LL.Get (x, x_idcs)) -> (
      let rows_env =
        Idx.Index_vec.to_list n.idcs
        |> List.filter_mapi ~f:(fun a -> function Idx.Iterator s -> Some (s, Row a) | _ -> None)
      in
      let reduced = List.filter n.loops ~f:(fun lp -> Option.is_none (role_of rows_env lp.index)) in
      let distinct =
        not (List.contains_dup (List.map rows_env ~f:fst) ~compare:Idx.compare_symbol)
      in
      match reduced with
      | [ t ] when distinct && t.from_ <= t.to_ ->
          let env = (t.index, Reduced) :: rows_env in
          let extents =
            List.filter_map n.loops ~f:(fun lp ->
                Option.map (role_of env lp.index) ~f:(fun r -> (r, lp.to_)))
          in
          let voc = { env; extents } in
          if consistent voc env n.loops then
            Option.bind (sign env x_idcs) ~f:(fun sig_x ->
                Option.bind (sign env n.idcs) ~f:(fun sig_m ->
                    Option.some_if
                      (List.mem (roles_of sig_x) Reduced ~equal:equal_role)
                      (voc, x, x_idcs, sig_x, sig_m, t)))
          else None
      | _ -> None)
  | _ -> None

let find_normalizer r (a : int) : normalizer option =
  let* an = r.nests.(a) in
  let* voc, x, x_idcs, sig_x, sig_m, t = max_reduce an in
  let m = an.tn in
  (* The one elementwise definition whose reads are [reads], signing its node. *)
  let defined_by reads (n : nest) =
    let* env = reads_in voc n reads in
    let* pos, _ = definition r n.tn in
    let* sg = sign env n.idcs in
    Some (sg, n.tn, pos)
  in
  (* The three links of the chain, each as the list of its candidates: a max may feed more than one
     subtraction (an auxiliary chain that never reaches a sum), so the first candidate at a link can
     dead-end while a later one is the normalizer -- the search below tries every subtraction, every
     exponential of it and every sum of that before giving up. *)
  let candidates f = Array.to_list r.nests |> List.filter_map ~f in
  (* [n := x - m], elementwise over the max's rows and reduced axis. *)
  let subtractions =
    candidates (function
      | Some ({ llsc = LL.Binop (Ops.Sub, (LL.Get (x', xi), _), (LL.Get (m', mi), _)); _ } as nn)
        when Tn.equal x' x && Tn.equal m' m ->
          defined_by [ (sig_x, xi); (sig_m, mi) ] nn
      | _ -> None)
  in
  (* [e := exp n]. *)
  let exponentials (sig_n, n_tn, _) =
    candidates (function
      | Some ({ llsc = LL.Unop (Ops.Exp, (LL.Get (n', ni), _)); _ } as en) when Tn.equal n' n_tn ->
          defined_by [ (sig_n, ni) ] en
      | _ -> None)
  in
  (* [l := sum over t of e], reducing the same axis into the same rows. *)
  let sums (sig_e, e_tn, _) =
    Array.to_list r.nests
    |> List.filter_mapi ~f:(fun c nest ->
        let* cn = nest in
        match reduction cn with
        | Some (Ops.Add, LL.Get (e', ei)) when Tn.equal e' e_tn ->
            let* env = reads_in voc cn [ (sig_e, ei) ] in
            let* sig_l = sign env cn.idcs in
            Option.some_if (same_roles sig_l sig_m) (c, cn.tn, sig_l)
        | _ -> None)
  in
  (* The rest of the contract, for one complete chain. *)
  let complete (_, n_tn, n_pos) (sig_e, e_tn, e_pos) (c, l, l_sig) : normalizer option =
    (* The state accumulates fractional exponentials at f32 or f64; an integer node's own reduction
       truncated after every step, which the scan would not reproduce. *)
    let float_node (tn : Tn.t) = Ops.is_float (Lazy.force tn.Tn.storage_prec) in
    let* () = Option.some_if (List.for_all [ m; l; x; n_tn; e_tn ] ~f:float_node) () in
    (* The chain -- max, subtraction, exponential, normalizer -- is at one precision, the scores'.
       The composed form rounds at each materialized node, so a node narrower than the scores rounds
       where the carried state does not (an out-of-range score to [-inf], a small exponential to
       zero), and a node wider than the others accumulates terms the composed form had rounded
       through the narrower ones. At one precision the two forms differ by the state's widening to
       f32 alone, which is the contract: the running pair lives at f32 under narrow scores
       (gh-ocannl-483), never per-step at the storage width. *)
    let prec (tn : Tn.t) = Lazy.force tn.Tn.storage_prec in
    let* () =
      Option.some_if
        (List.for_all [ m; n_tn; e_tn; l ] ~f:(fun tn -> Ops.equal_prec (prec tn) (prec x)))
        ()
    in
    (* [m]'s neutral-element fill covering all of [m]'s rows, and [l]'s zeroing. *)
    let covers sg (n : nest) = Option.is_some (reads_in voc n [ (sg, n.idcs) ]) in
    let filled tn sg value pos =
      match r.nests.(pos) with
      | Some ({ llsc = LL.Constant v; _ } as n) ->
          Tn.equal n.tn tn && Float.equal v value && covers sg n
      | _ -> false
    in
    (* A whole-node zeroing clears every cell; the scan writes the reduction's cells, so it may only
       replace the zeroing when those are all of them. *)
    let covers_node (tn : Tn.t) (sg : signature) =
      let dims = Lazy.force tn.Tn.dims in
      Idx.Dims.length dims = Array.length sg
      && Array.for_alli sg ~f:(fun a slot ->
          match slot with
          | Fixed k -> k = 0 && Idx.Dims.get dims a = 1
          | Role role ->
              Option.equal Int.equal
                (List.Assoc.find voc.extents ~equal:equal_role role)
                (Some (Idx.Dims.get dims a - 1)))
    in
    let zeroed tn sg pos =
      match r.stmts.(pos) with
      | LL.Zero_out tn' -> Tn.equal tn' tn && covers_node tn sg
      | _ -> false
    in
    let* a_init, c_init =
      match (writers r m, writers r l) with
      | [ a_init; a' ], [ c_init; c' ]
        when a' = a && c' = c
             && filled m sig_m Float.neg_infinity a_init
             && (zeroed l l_sig c_init || filled l l_sig 0. c_init) ->
          Some (a_init, c_init)
      | _ -> None
    in
    let reads_between lo hi tn =
      List.exists (List.range (lo + 1) hi) ~f:(fun pos -> Set.mem (reads_at r pos) tn)
    in
    (* The chain runs in program order, max first and sum last, with its pointwise definitions in
       between: a definition outside that span consumed a stale [m] or a stale [n] in the original,
       which the scan would not reproduce. Between its initialization and the max, [l] holds its
       zero and [m] its neutral fill, and the scan deletes both fills -- so nothing may read either
       there, and nothing may redefine [x] once the max has read it. Staged code is invisible to the
       census, and barriers and tensor-core statements are fences code motion must not cross, so
       none may sit in the span the rewrite reorders. *)
    let untouched =
      a < n_pos && n_pos < e_pos && e_pos < c
      && List.for_all (writers r x) ~f:(fun w -> w < a)
      && (not (reads_between (Int.min a c_init) c l))
      && (not (reads_between a_init a m))
      && not
           (List.exists (List.range (Int.min a_init c_init) (c + 1)) ~f:(fun pos -> r.opaque.(pos)))
    in
    let* () = Option.some_if untouched () in
    let rows = List.filter an.loops ~f:(fun lp -> not (Idx.equal_symbol lp.index t.index)) in
    let symbol_of role =
      List.find_map_exn voc.env ~f:(fun (s, r) -> Option.some_if (equal_role r role) s)
    in
    let l_idcs =
      Idx.Index_vec.of_array_map l_sig ~f:(function
        | Fixed k -> Idx.Fixed_idx k
        | Role r -> Idx.Iterator (symbol_of r))
    in
    Some
      {
        a_init;
        a;
        c_init;
        c;
        m;
        l;
        x;
        x_idcs;
        rows;
        t;
        m_idcs = an.idcs;
        l_idcs;
        voc;
        sig_x;
        sig_m;
        sig_l = l_sig;
        n = n_tn;
        e = e_tn;
        e_pos;
        sig_e;
      }
  in
  List.find_map subtractions ~f:(fun n ->
      List.find_map (exponentials n) ~f:(fun e -> List.find_map (sums e) ~f:(complete n e)))

(* A local's precision: its node's, widened to f32 -- the state must not round per step under narrow
   storage, and a double node keeps its double. *)
let state_prec (tn : Tn.t) =
  match Lazy.force tn.Tn.storage_prec with Ops.Double_prec _ as p -> p | _ -> Ops.single

(* The most negative finite value of a state precision: the floor the rescaling reads the running
   max through, so that [-inf] never meets itself in a subtraction (see the recurrence below). Not
   [Float.max_value], which Base defines as [infinity]: that floor is [-inf] itself, and a masked
   prefix at f64 made every such row NaN. *)
let lowest_finite = function
  | Ops.Double_prec _ -> -.Float.max_finite_value
  | _ -> -3.4028234663852886e38

(* A running max read through that floor. *)
let floor_at prec v = LL.Binop (Ops.Max, (v, prec), (LL.Constant (lowest_finite prec), prec))

(* The probabilities [P := e / l] a normalizer's value pass consumes, and that pass [O += P * v]:
   [P] elementwise over the scores' roles, the pass a reduction whose target names [O], whose other
   operand names [v], and whose extra loop is the value width [Chan 0]. Shared by the fused backward
   and the block fold, which both anchor on it. *)
type value_pass = {
  p_tn : Tn.t;
  sig_p : signature;
  p_pos : int;  (** The probabilities' definition. *)
  v_pos : int;
  vp_voc : vocabulary;  (** The normalizer's vocabulary with the value width [Chan 0]. *)
  o_tn : Tn.t;
  sig_o : signature;
  v_tn : Tn.t;
  sig_v : signature;
}

let find_value_pass r (nz : normalizer) : value_pass option =
  let all_pos = List.range 0 (Array.length r.stmts) in
  let nests_where f =
    List.filter_map all_pos ~f:(fun pos -> Option.bind r.nests.(pos) ~f:(f pos))
  in
  let rows_roles = roles_of nz.sig_m in
  let all_rows sg = List.for_all rows_roles ~f:(has_role sg) in
  (* 1. The probabilities [P := e / l], elementwise over the scores' roles. *)
  let* p_tn, sig_p, p_pos =
    one
      (nests_where (fun pos n ->
           match n.llsc with
           | LL.Binop (Ops.Div, (LL.Get (e', ei), _), (LL.Get (l', li), _))
             when Tn.equal e' nz.e && Tn.equal l' nz.l ->
               let* env = reads_in nz.voc n [ (nz.sig_e, ei); (nz.sig_l, li) ] in
               let* def_pos, _ = definition r n.tn in
               let* sg = sign env n.idcs in
               Option.some_if (def_pos = pos && same_roles sg nz.sig_x) (n.tn, sg, pos)
           | _ -> None))
  in
  (* 2. The value pass [O += P * v]: its target names [O], its other operand [v], and its extra loop
     the value width [Chan 0]. *)
  let* v_pos, vp_voc, o_tn, sig_o, v_tn, sig_v =
    one
      (nests_where (fun pos n ->
           let* op, rhs = reduction n in
           let* () = Option.some_if (Ops.equal_binop op Ops.Add) () in
           let* pi, (v, vi) = factor rhs p_tn in
           let* voc, env = with_channel nz.voc [] n [ (sig_p, pi) ] 0 in
           let* sig_o = sign env n.idcs in
           let* sig_v = sign env vi in
           Option.some_if
             (all_rows sig_o && has_role sig_o (Chan 0)
             && (not (has_role sig_o Reduced))
             && has_role sig_v Reduced && has_role sig_v (Chan 0))
             (pos, voc, n.tn, sig_o, v, sig_v)))
  in
  Some { p_tn; sig_p; p_pos; v_pos; vp_voc; o_tn; sig_o; v_tn; sig_v }
