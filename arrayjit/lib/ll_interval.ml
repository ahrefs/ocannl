open Base
module Lazy = Utils.Lazy
module Tn = Tnode
open Ll_ir
open Ll_precision
open Ll_precision.For_low_level

let static_intervals (static_indices : Indexing.static_symbol list) =
  List.fold static_indices
    ~init:(Map.empty (module Indexing.Symbol))
    ~f:(fun env { Indexing.static_symbol; static_range; used_as_extent; used_as_slice = _ } ->
      (* [static_range] is a declared-bounds slot ([None] = unbounded, hence top); see
         docs/design/signed-index-precision.md on bind-time validation. A symbolic extent (gh-490)
         is a size, bind-validated inclusively: its value ranges over [0, range] for any [range >=
         0] (including singleton [0, 0] at [range = 0]). Empty declared ranges ([range < 0], or
         [range <= 0] when not [used_as_extent] — bind validation rejects every value) stay
         [Interval.top]. *)
      let iv =
        match static_range with
        | Some range when range >= 0 && used_as_extent -> Interval.of_int_range 0 range
        | Some range when range > 0 -> Interval.of_int_range 0 (range - 1)
        | _ -> Interval.top
      in
      Map.set env ~key:static_symbol ~data:iv)

(* Exact integer bounds of a symbol under [sym_env]; [None] when unbounded or inexact (loop ranges
   and bounded static indices below [2^53] qualify). *)
let sym_int_bounds sym_env s =
  match Map.find sym_env s with
  | Some { Interval.integral = true; exact = true; lo; hi }
    when Float.is_finite lo && Float.is_finite hi ->
      Some (Float.to_int lo, Float.to_int hi)
  | _ -> None

(* Inclusive value bounds of a static symbol, derived from {!static_intervals} (gh-ocannl-2573): a
   [used_as_extent] range with [r >= 0] gives [(0, r)], any other positive range gives [(0, r - 1)],
   and unbounded, empty ([r < 0], or [r <= 0] when not [used_as_extent]), or inexact ([>= 2^53])
   ranges return [None] so [Affine] never receives an inverted [(lo > hi)] pair. *)
let static_bounds (static_indices : Indexing.static_symbol list) =
  let env = static_intervals static_indices in
  fun s -> sym_int_bounds env s

(** {2 Interval analysis over [scalar_t]}

    Phase A of docs/design/interval-analysis-scalar-t.md: [interval_of] computes machine-value
    bounds of a scalar expression as consumed at a given precision, threading a total symbol
    environment (every in-scope symbol comes from a [For_loop] or a static binding) -- the abstract
    twin of the retired concrete tracer's [symbol -> int] env. Results carry the set of tensor nodes
    whose {e proposed} (unsettled) bounds candidates were consulted; any rewrite that consumes a
    result must settle those sources ({!Tnode.settle_bounds}, binding constraint 2) -- facts derived
    purely from precisions and loop extents have no sources and need no settlement. *)

type interval_result = { ival : Interval.t; srcs : Set.M(Tn).t }

let no_srcs = Set.empty (module Tn)

(* Physical-identity memo keyed per expression node ([Stdlib.Hashtbl.hash] is total, including on
   the closures inside [Tnode.t]; physically equal keys are structurally equal, so the hash is
   consistent). One table per symbol-environment scope, shared across queries within the scope
   (binding constraint 8); the same subtree can be physically shared under different loop nests with
   different intervals, so the memo must not outlive its scope. *)
module Phys_memo = Stdlib.Hashtbl.Make (struct
  type t = scalar_t

  let equal = phys_equal
  let hash = Stdlib.Hashtbl.hash
end)

type ienv = {
  sym_env : Interval.t Map.M(Indexing.Symbol).t;
  memo : (Ops.prec * interval_result) list Phys_memo.t;
  node_bounds : bool;
      (** Whether a tensor read's interval may use the node's bounds candidate. Off only where a
          stored template's unselected operands are elided ({!elide_unevaluated_operands},
          gh-ocannl-625): a decision resting on a candidate settles it, and a template is stored
          long before -- and possibly without -- any read that would consume it. *)
}

let interval_of_symbol ienv s =
  match Map.find ienv.sym_env s with Some iv -> iv | None -> Interval.top

(* [from_ > to_] (a dead loop) yields an empty range; give the singleton [from_] -- the loop body
   never executes, so any interval is sound for its occurrences. *)
let interval_of_loop_range ~from_ ~to_ =
  if from_ <= to_ then Interval.of_int_range from_ to_ else Interval.of_int from_

(* gh-ocannl-1480: set while a transform must be a function of its input code alone. A tensor node's
   bounds candidate is process state that grows as routines link (a [Host_inits] upload proposes its
   scanned range), so a fold that reads it makes the same transform of the same code come out
   differently before and after an unrelated link -- which a replay digest-checked against the code
   its schedule was saved for reads as "no longer applies". *)
let suppress_node_bounds = Stdlib.Domain.DLS.new_key (fun () -> false)

let without_node_bounds f =
  let prior = Stdlib.Domain.DLS.get suppress_node_bounds in
  Stdlib.Domain.DLS.set suppress_node_bounds true;
  Exn.protect ~f ~finally:(fun () -> Stdlib.Domain.DLS.set suppress_node_bounds prior)

let ienv_of_static_indices ?node_bounds (static_indices : Indexing.static_symbol list) =
  let node_bounds =
    match node_bounds with Some b -> b | None -> not (Stdlib.Domain.DLS.get suppress_node_bounds)
  in
  { sym_env = static_intervals static_indices; memo = Phys_memo.create 64; node_bounds }

let ienv_extend ienv sym ~from_ ~to_ =
  {
    ienv with
    sym_env = Map.set ienv.sym_env ~key:sym ~data:(interval_of_loop_range ~from_ ~to_);
    memo = Phys_memo.create 16;
  }

(** {3 Narrowing the environment from a statement guard (gh-ocannl-566)}

    An [If] condition holds on every execution that reaches its body, so it is a fact about the
    body's symbols just as a loop range is. Without it the environment only knows loop extents, and
    a guard the enclosing condition proves survives as a per-element ternary -- the pipelined
    prefetch's zero-fringe edge guard (gh-ocannl-487 phase 1), whose [k := k+1] substitution widens
    the index interval past the extent that the enclosing [If (k < to_)] excludes.

    Recognized conditions are conjunctions of integer-affine index comparisons -- the same shapes
    {!Schedule.partition_breakpoints} reads. Everything else contributes nothing. Only loop-range /
    static-index facts are consulted, never tensor-node bounds candidates, so a narrowing never
    creates a source needing settlement (binding constraint 2). A comparison contributes only when
    its machine evaluation is faithful to the mathematical integers over the incoming bounds
    (binding constraint 5): each side must survive [Interval.at_prec] unchanged at both the index
    precision and the condition's evaluation precision.

    The result is guard-relative: a statement simplified under a condition is valid only where that
    condition holds, exactly as a statement simplified under a loop range is valid only within it.
    Nothing in [optimize_proc] moves statements across an [If] afterwards
    ([hoist_cross_statement_cse] descends only into [Seq]/[For_loop]/[Scan_loop] and never lifts a
    guarded body), and a schedule transform that relocates code owes the same re-derivation it
    already owes for loop extents (docs/design/schedule-ir-optops.md §2). *)

(* Integer-affine view of a scalar as [(coefficient, symbol) terms, constant offset]; [None] for
   anything that is not an integer index expression. *)
let affine_terms_of_scalar (sc : scalar_t) : ((int * Indexing.symbol) list * int) option =
  match sc with
  | Constant c when Float.is_integer c && Float.(abs c < Interval.exact_int_cutoff) ->
      Some ([], Float.to_int c)
  | Embed_index (Indexing.Fixed_idx i) -> Some ([], i)
  | Embed_index Indexing.Sub_axis -> Some ([], 0)
  | Embed_index (Indexing.Iterator s) -> Some ([ (1, s) ], 0)
  | Embed_index (Indexing.Affine { symbols; offset }) ->
      Some (Indexing.coalesce_affine_terms symbols, offset)
  | _ -> None

(* Floor resp. ceiling division, for a nonzero divisor of either sign ([/] truncates towards zero
   and [rem] takes the dividend's sign). *)
let fdiv_int a b =
  let q = a / b and r = Int.rem a b in
  if r <> 0 && Bool.( <> ) (r > 0) (b > 0) then q - 1 else q

let cdiv_int a b =
  let q = a / b and r = Int.rem a b in
  if r <> 0 && Bool.equal (r > 0) (b > 0) then q + 1 else q

(* Narrows [sym_env] by the integer constraint [Σ terms + offset <= 0] (with [terms] coalesced, so
   each symbol occurs once): rewriting it as [k*s <= -rest] for one term at a time, the minimum of
   the remaining terms bounds [s] from above (positive [k]) or below (negative [k]). Every symbol is
   narrowed against the {e incoming} bounds, so the result is a conjunction of independently sound
   facts. Requires every symbol of the constraint to be bounded -- an unbounded one leaves the
   remainder unbounded too, and the constraint yields nothing. *)
let narrow_sym_env_le sym_env ~terms ~offset =
  match
    List.map terms ~f:(fun (c, s) -> Option.map (sym_int_bounds sym_env s) ~f:(fun b -> (c, s, b)))
    |> Option.all
  with
  | None -> sym_env
  | Some bounded ->
      List.fold bounded ~init:sym_env ~f:(fun env (k, s, (lo, hi)) ->
          (* [rest]'s minimum is the lower end of its range; a range or bound the integer cannot
             hold narrows nothing. *)
          let rest = List.filter bounded ~f:(fun (_, s', _) -> not (Indexing.equal_symbol s s')) in
          match
            Indexing.affine_range
              ~range:(fun b -> Some b)
              (List.map rest ~f:(fun (c, _, b) -> (c, b)), offset)
          with
          | Unbounded | Overflow -> env
          | Bounded (rest_lo, _) -> (
              match Indexing.Checked.Int.neg rest_lo with
              | None -> env
              | Some bound ->
                  let lo, hi =
                    if k > 0 then (lo, min hi (fdiv_int bound k))
                    else (max lo (cdiv_int bound k), hi)
                  in
                  (* An empty range means the guard is unsatisfiable and the body dead; any
                     environment is sound there, so keep the incoming one rather than fabricating an
                     empty interval. *)
                  if lo > hi then env else Map.set env ~key:s ~data:(Interval.of_int_range lo hi)))

(* The inliner's eager range conjunction is a product of two pure index comparisons, each 0/1 at
   signed integer precision. Do not interpret arbitrary numeric multiplication as logical
   conjunction (e.g. float 0 * infinity is NaN). *)
let is_pure_index_conjunction (sc : scalar_t) =
  let signed = function Ops.Int32_prec _ | Ops.Int64_prec _ -> true | _ -> false in
  let index_value = function
    | Embed_index _ -> true
    (* [simplify_llc] turns fixed embedded indices into constants before narrowing. *)
    | Constant c -> Float.is_finite c && Float.is_integer c
    | _ -> false
  in
  let comparison = function
    | Constant c when Float.(c = 0. || c = 1.) -> true
    | Binop ((Ops.Cmplt | Ops.Cmple | Ops.Cmpeq | Ops.Cmpne), (a, pa), (b, pb)) ->
        signed pa && signed pb && index_value a && index_value b
    | _ -> false
  in
  match sc with
  | Binop ((Ops.Mul | Ops.And), (a, pa), (b, pb)) ->
      signed pa && signed pb && comparison a && comparison b
  | _ -> false

let ienv_narrow_from_cond ienv ~(cprec : Ops.prec) (cond : scalar_t) : ienv =
  (* The machine evaluates each comparison side at the index precision (the [Embed_index] boundary,
     cf. [interval_of]) and converts it to the condition's evaluation precision. Both steps must be
     faithful over the side's whole range at every precision [cprec] can run at: even a [double]
     guard [k <= 2^24] admits [k = 2^24 + 1] on Metal, which compares in [float] and rounds down.
     Integer wrap is modular, so an in-range final value suffices; float rounding is not, so
     [Interval.at_prec] widening to top declines the narrowing. (Checking the index precision is
     conservative for a pure-constant side, which skips that step.) *)
  let side_faithful sym_env (terms, offset) =
    match Indexing.affine_range ~range:(sym_int_bounds sym_env) (terms, offset) with
    | Unbounded | Overflow -> false
    | Bounded (lo, hi) ->
        let iv = Interval.of_int_range lo hi in
        let faithful prec = Interval.equal (Interval.at_prec prec iv) iv in
        faithful (Ops.index_prec ()) && List.for_all (eval_prec_candidates cprec) ~f:faithful
  in
  let le sym_env a b ~shift =
    (* On integers [a < b] is [a - b + 1 <= 0] and [a <= b] is [a - b <= 0]. *)
    match Option.both (affine_terms_of_scalar a) (affine_terms_of_scalar b) with
    | Some ((ta, oa), (tb, ob)) when side_faithful sym_env (ta, oa) && side_faithful sym_env (tb, ob)
      -> (
        let (* The difference's coefficients and offset, checked: a wrapped one narrows by a
               constraint the guard does not state. *)
          module
          C =
          Indexing.Checked.Int
        in
        let negated =
          Option.all (List.map tb ~f:(fun (c, s) -> Option.map (C.neg c) ~f:(fun c -> (c, s))))
        in
        let offset = Option.bind (C.sub oa ob) ~f:(C.add shift) in
        let terms =
          Option.bind negated ~f:(fun negated -> Indexing.coalesce_affine_terms_opt (ta @ negated))
        in
        match (terms, offset) with
        | Some terms, Some offset -> narrow_sym_env_le sym_env ~terms ~offset
        | _ -> sym_env)
    | _ -> sym_env
  in
  let rec narrow sym_env (sc : scalar_t) =
    match sc with
    (* Both conjuncts hold in the body; a disjunction implies neither. *)
    | Binop (Ops.And, (a, _), (b, _)) -> narrow (narrow sym_env a) b
    | Binop (Ops.Mul, (a, _), (b, _)) as sc when is_pure_index_conjunction sc ->
        narrow (narrow sym_env a) b
    | Binop (Ops.Cmplt, (a, _), (b, _)) -> le sym_env a b ~shift:1
    | Binop (Ops.Cmple, (a, _), (b, _)) -> le sym_env a b ~shift:0
    | Binop (Ops.Cmpeq, (a, _), (b, _)) -> le (le sym_env a b ~shift:0) b a ~shift:0
    | _ -> sym_env
  in
  let sym_env = narrow ienv.sym_env cond in
  (* The memo is scoped to a symbol environment (binding constraint 8): keep it only when nothing
     narrowed. *)
  if Map.equal Interval.equal sym_env ienv.sym_env then ienv
  else { ienv with sym_env; memo = Phys_memo.create 16 }

(* Exact integral intervals of index expressions; machine validity (the unsigned index precision,
   binding constraint 7's crosses-zero widening) is applied by [interval_of] via [Interval.at_prec
   (Ops.index_prec ())] at the [Embed_index] boundary. *)
let interval_of_index ienv (idx : Indexing.axis_index) : Interval.t =
  match idx with
  | Indexing.Fixed_idx i -> Interval.of_int i
  | Iterator s -> interval_of_symbol ienv s
  | Sub_axis -> Interval.of_int 0
  | Affine { symbols; offset } ->
      List.fold symbols ~init:(Interval.of_int offset) ~f:(fun acc (coeff, s) ->
          Interval.add acc (Interval.mul (Interval.of_int coeff) (interval_of_symbol ienv s)))
  | Concat _ -> Interval.top (* Eliminated during lowering; conservative if ever reached. *)

let interval_safe_at prec iv =
  let dtype = Interval.dtype_range prec in
  iv.Interval.exact
  && Interval.equal (Interval.at_prec prec iv) iv
  (* The non-exact int64/uint64 upper dtype endpoint is rounded OUT of the type's range. A numeric
     constant can be an exact float at that endpoint without being a valid integer. *)
  && (dtype.exact || Float.(iv.hi < dtype.hi))

(* gh-ocannl-2573: totality of an axis index expression at [prec]. Checks every symbol range,
   multiplication, left-associated partial sum and offset in the order
   [Indexing.Doc_helpers.pp_axis_index] emits: a final in-range sum can hide an overflowing partial
   sum, and a negative offset is rendered as unary [-] applied to [-offset] so [-offset] must also
   fit at [prec] (declining [Int32.min_value] at [int32]). Use only exact intervals; unknown or
   rounded bounds decline, including large int64 domains rather than treating their rounded dtype
   endpoint as representable. [Sub_axis] and [Concat] decline (callers handling flattened
   coordinates skip [Sub_axis] themselves). *)
let axis_index_total ~prec ~sym_interval = function
  | Indexing.Fixed_idx i -> interval_safe_at prec (Interval.of_int i)
  | Iterator s -> interval_safe_at prec (sym_interval s)
  | Affine { symbols; offset } ->
      let term (coeff, s) =
        let c = Interval.of_int coeff and v = sym_interval s in
        if coeff = 1 then Option.some_if (interval_safe_at prec v) v
        else
          let product = Interval.mul c v in
          if interval_safe_at prec c && interval_safe_at prec v && interval_safe_at prec product
          then Some product
          else None
      in
      let sum =
        match symbols with
        | [] -> Some (Interval.of_int 0)
        | first :: rest ->
            List.fold rest ~init:(term first) ~f:(fun acc item ->
                match Option.both acc (term item) with
                | None -> None
                | Some (a, b) ->
                    let sum = Interval.add a b in
                    Option.some_if (interval_safe_at prec sum) sum)
      in
      let off = Interval.of_int offset in
      let off_ok =
        interval_safe_at prec off && (offset >= 0 || interval_safe_at prec (Interval.neg off))
      in
      off_ok
      && Option.value_map sum ~default:false ~f:(fun sum ->
          match symbols with
          | [] -> true
          | _ -> offset = 0 || interval_safe_at prec (Interval.add sum off))
  | Sub_axis | Concat _ -> false

(* The concrete-value twin of {!axis_index_total}: the checked signed 64-bit arithmetic below
   ({!Indexing.Checked.Int64}) evaluates in the same order, with the parity [eval_axis_index]'s
   interface states, so a transform proving a guard true on one iteration ([Schedule.Privatize]'s
   touched-flag elision) and the totality check that lets it hoist a bounds test outside that guard
   cannot drift apart. *)
let signed_index_bounds = function
  | Ops.Int32_prec _ -> Some (Int64.of_int32 Int32.min_value, Int64.of_int32 Int32.max_value)
  | Ops.Int64_prec _ -> Some (Int64.min_value, Int64.max_value)
  | _ -> None

module C64 = Indexing.Checked.Int64

let int64_of_float ~lo ~hi x =
  if
    Float.is_finite x
    && Float.equal x (Float.round_towards_zero x)
    && Float.(x >= -0x1p53 && x <= 0x1p53)
  then C64.in_range ~lo ~hi (Int64.of_float x)
  else None

let eval_axis_index ~prec ~env idx =
  Option.bind (signed_index_bounds prec) ~f:(fun (lo, hi) ->
      let value s = List.Assoc.find env ~equal:Indexing.equal_symbol s in
      match idx with
      | Indexing.Fixed_idx n -> C64.in_range ~lo ~hi (Int64.of_int n)
      | Indexing.Iterator s -> Option.bind (value s) ~f:(C64.in_range ~lo ~hi)
      | Indexing.Affine { symbols; offset } ->
          let term (c, s) =
            Option.bind (value s) ~f:(fun v ->
                Option.bind (C64.in_range ~lo ~hi v) ~f:(fun v ->
                    if c = 1 then Some v
                    else
                      Option.bind
                        (C64.in_range ~lo ~hi (Int64.of_int c))
                        ~f:(fun c -> C64.mul ~lo ~hi c v)))
          in
          let sum =
            match symbols with
            | [] -> Some 0L
            | first :: rest ->
                List.fold_until rest ~init:(term first)
                  ~f:(fun acc item ->
                    match Option.both acc (term item) with
                    | None -> Stop None
                    | Some (a, b) -> (
                        match C64.add ~lo ~hi a b with
                        | Some s -> Continue (Some s)
                        | None -> Stop None))
                  ~finish:Fn.id
          in
          Option.bind sum ~f:(fun sum ->
              if offset = 0 then Some sum
              else
                let off64 = Int64.of_int offset in
                let off_ok =
                  if offset > 0 then C64.in_range ~lo ~hi off64
                  else Option.map (C64.neg ~lo ~hi off64) ~f:(fun _ -> off64)
                in
                Option.bind off_ok ~f:(fun off ->
                    match symbols with [] -> Some off | _ -> C64.add ~lo ~hi sum off))
      | Indexing.Sub_axis | Indexing.Concat _ -> None)

let eval_index_condition ~prec ~env (cond : scalar_t) =
  let ip = Ops.index_prec () in
  Option.bind (signed_index_bounds prec) ~f:(fun (lo, hi) ->
      let rec int_value (llsc : scalar_t) =
        match llsc with
        | Constant x -> int64_of_float ~lo ~hi x
        | Embed_index idx ->
            Option.bind (eval_axis_index ~prec:ip ~env idx) ~f:(C64.in_range ~lo ~hi)
        | Unop (Ops.Identity, (a, _)) -> int_value a
        | Unop (Ops.Neg, (a, _)) -> Option.bind (int_value a) ~f:(C64.neg ~lo ~hi)
        | Binop (Ops.Add, (a, _), (b, _)) -> binop (C64.add ~lo ~hi) a b
        | Binop (Ops.Sub, (a, _), (b, _)) -> binop (C64.sub ~lo ~hi) a b
        | Binop (Ops.Mul, (a, _), (b, _)) -> binop (C64.mul ~lo ~hi) a b
        | _ -> None
      and binop op a b =
        Option.bind (Option.both (int_value a) (int_value b)) ~f:(fun (x, y) -> op x y)
      in
      let compare cmp a b =
        Option.map (Option.both (int_value a) (int_value b)) ~f:(fun (x, y) -> cmp x y)
      in
      let rec bool_value (llsc : scalar_t) =
        match llsc with
        | Binop (Ops.Cmplt, (a, _), (b, _)) -> compare Int64.( < ) a b
        | Binop (Ops.Cmple, (a, _), (b, _)) -> compare Int64.( <= ) a b
        | Binop (Ops.Cmpeq, (a, _), (b, _)) -> compare Int64.( = ) a b
        | Binop (Ops.Cmpne, (a, _), (b, _)) -> compare Int64.( <> ) a b
        | Binop (Ops.And, (a, _), (b, _)) -> (
            match (bool_value a, bool_value b) with
            | Some true, Some true -> Some true
            | Some false, _ | _, Some false -> Some false
            | _ -> None)
        | Binop (Ops.Or, (a, _), (b, _)) -> (
            match (bool_value a, bool_value b) with
            | Some true, _ | _, Some true -> Some true
            | Some false, Some false -> Some false
            | _ -> None)
        | Constant x -> Option.map (int64_of_float ~lo ~hi x) ~f:(fun n -> Int64.(n <> 0L))
        | _ -> None
      in
      bool_value cond)

(* Eager comparison evaluation must be total, not merely free of reads/effects. Delegates each
   embedded index's arithmetic to {!axis_index_total} at [Ops.index_prec ()] and additionally checks
   that the resulting value survives conversion to [prec]. No non-negativity assumption is needed,
   including for negative solved indices. *)
let index_comparisons_total ~ienv ~prec (sc : scalar_t) =
  let ip = Ops.index_prec () in
  let sym_interval = interval_of_symbol ienv in
  let value_total = function
    | Embed_index idx ->
        axis_index_total ~prec:ip ~sym_interval idx
        && interval_safe_at prec (interval_of_index ienv idx)
    | Constant c -> interval_safe_at prec (Interval.point c)
    | _ -> false
  in
  let comparison_total = function
    | Constant c when Float.(c = 0. || c = 1.) -> true
    | Binop ((Ops.Cmplt | Ops.Cmple | Ops.Cmpeq | Ops.Cmpne), (a, _), (b, _)) ->
        value_total a && value_total b
    | _ -> false
  in
  match sc with
  | Binop (Ops.And, (a, _), (b, _)) -> comparison_total a && comparison_total b
  | sc -> comparison_total sc

(* Bounds of a tensor-node read: the machine range of the stored precision, narrowed by the node's
   bounds candidate when one exists. The node becomes a source only when the candidate actually
   narrows -- folds justified by the dtype range alone are static facts requiring no settlement. *)
let interval_of_node ~node_bounds ~prec (tn : Tn.t) : interval_result =
  let stored_prec = Lazy.force tn.Tn.storage_prec in
  let dtype = Interval.dtype_range stored_prec in
  let ival, srcs =
    match Tn.bounds_candidate tn with
    | Some c when node_bounds && not (Interval.is_top c) ->
        let narrowed = Interval.inter c dtype in
        if Interval.equal narrowed dtype then (dtype, no_srcs)
        else (narrowed, Set.singleton (module Tn) tn)
    | _ -> (dtype, no_srcs)
  in
  { ival = Interval.at_prec prec ival; srcs }

(** [interval_of ~ienv ~prec llsc] bounds the value [llsc] has where it is rendered at precision
    [prec] -- matching [C_syntax.pp_scalar]'s convention that homogeneous operations evaluate their
    arguments at the consumer's precision, while [Where] conditions keep their annotation precision.
    It is the value the expression has there, not the one a store would keep. A leaf converts to
    [prec], so its interval goes through [Interval.at_prec prec]. An operator's result does not (the
    renderer has no conversion there): it goes through [Interval.at_prec] at what the operator
    computes in, [int] at byte and uint16 ({!Ops.operator_prec}, gh-ocannl-1957), accounting for
    wrapping/rounding there (binding constraint 5), and at any integer precision a float-valued
    operator ({!float_valued}) computes in float, so it is [top]. A byte [a + b] is 300 to whatever
    compares it, as is C, and only a store or a scope makes it 44: the store's conversion is no
    consumer of this function, and a kept scope is a leaf. Currently-unhandled operations return top
    explicitly (exhaustive match: adding an op to [Ops] forces a conscious interval-rule decision).
*)
let rec interval_of ~ienv ~(prec : Ops.prec) (llsc : scalar_t) : interval_result =
  let cached =
    match Phys_memo.find_opt ienv.memo llsc with
    | Some entries -> List.Assoc.find entries ~equal:Ops.equal_prec prec
    | None -> None
  in
  match cached with
  | Some r -> r
  | None ->
      let r = interval_of_uncached ~ienv ~prec llsc in
      let entries = Option.value (Phys_memo.find_opt ienv.memo llsc) ~default:[] in
      Phys_memo.replace ienv.memo llsc ((prec, r) :: entries);
      r

and interval_of_uncached ~ienv ~(prec : Ops.prec) (llsc : scalar_t) : interval_result =
  let pure iv = { ival = Interval.at_prec prec iv; srcs = no_srcs } in
  (* An operator's real-arithmetic result, where the renderer leaves it. *)
  let at iv =
    if Ops.is_integer prec && float_valued llsc then Interval.top
    else Interval.at_prec (Ops.operator_prec prec) iv
  in
  let bool_undecided = { ival = Interval.bool_range; srcs = no_srcs } in
  let decided ~srcs b = { ival = (if b then Interval.true_ else Interval.false_); srcs } in
  match llsc with
  | Constant c -> pure (Interval.point c)
  | Constant_bits _ -> pure Interval.top
  | Embed_index idx ->
      (* The symbol crosses from the index world into the value world: computed at the index
         precision, then converted to the consumer's precision. *)
      pure (Interval.at_prec (Ops.index_prec ()) (interval_of_index ienv idx))
  | Get (tn, _) | Get_merge_buffer (tn, _) | Get_dynamic { tn; _ } ->
      interval_of_node ~node_bounds:ienv.node_bounds ~prec tn
  | Get_local _ | Local_scope _ -> pure Interval.top (* Phase A: locals are unanalyzed. *)
  | Binop (Arg1, (v1, _), _) -> interval_of ~ienv ~prec v1
  | Binop (Arg2, _, (v2, _)) -> interval_of ~ienv ~prec v2
  | Binop (op, (v1, _), (v2, _)) -> (
      let r1 () = interval_of ~ienv ~prec v1 in
      let r2 () = interval_of ~ienv ~prec v2 in
      let lift2 rule =
        let a = r1 () and b = r2 () in
        { ival = at (rule a.ival b.ival); srcs = Set.union a.srcs b.srcs }
      in
      let cmp decides =
        let a = r1 () and b = r2 () in
        match decides a.ival b.ival with
        | Some v -> decided ~srcs:(Set.union a.srcs b.srcs) v
        | None -> bool_undecided
      in
      match op with
      | Ops.Arg1 | Ops.Arg2 -> assert false
      | Ops.Add -> lift2 Interval.add
      | Ops.Sub -> lift2 Interval.sub
      | Ops.Mul -> lift2 Interval.mul
      | Ops.Div -> lift2 Interval.div
      | Ops.Mod -> lift2 Interval.mod_
      | Ops.Max -> lift2 Interval.max_
      | Ops.Min -> lift2 Interval.min_
      | Ops.Relu_gate | Ops.Satur01_gate ->
          (* Hull of [0] (gate shut, also the NaN-condition outcome) and the gated argument. *)
          let b = r2 () in
          { ival = at (Interval.join Interval.false_ b.ival); srcs = b.srcs }
      | Ops.Cmplt -> cmp Interval.cmplt_decides
      | Ops.Cmple -> cmp Interval.cmple_decides
      | Ops.Cmpeq -> cmp Interval.cmpeq_decides
      | Ops.Cmpne -> cmp (fun a b -> Option.map (Interval.cmpeq_decides a b) ~f:not)
      | Ops.And ->
          let a = r1 () and b = r2 () in
          if Interval.definitely_false a.ival then decided ~srcs:a.srcs false
          else if Interval.definitely_false b.ival then decided ~srcs:b.srcs false
          else if Interval.definitely_true a.ival && Interval.definitely_true b.ival then
            decided ~srcs:(Set.union a.srcs b.srcs) true
          else bool_undecided
      | Ops.Or ->
          let a = r1 () and b = r2 () in
          if Interval.definitely_true a.ival then decided ~srcs:a.srcs true
          else if Interval.definitely_true b.ival then decided ~srcs:b.srcs true
          else if Interval.definitely_false a.ival && Interval.definitely_false b.ival then
            decided ~srcs:(Set.union a.srcs b.srcs) false
          else bool_undecided
      | Ops.ToPowOf | Ops.Threefry4x32_crypto | Ops.Threefry4x32_light
      | Ops.Uint4x32_to_prec_uniform_lane ->
          { ival = at Interval.top; srcs = no_srcs })
  | Ternop (op, ((v1, p1) as _a1), (v2, _), (v3, _)) -> (
      match op with
      | Ops.Where ->
          (* Heterogeneous: the condition is evaluated at its annotation precision mapped through
             backend [compute_prec] / [accum_prec] (and Metal's [double]-to-[float] scalar guard
             fallback), so select a branch only when every precision in {!eval_prec_candidates} of
             [p1] decides the same way. Branch selection propagates all consulted sources (binding
             constraint 2). *)
          let cs = List.map (eval_prec_candidates p1) ~f:(fun q -> interval_of ~ienv ~prec:q v1) in
          let c_srcs = List.fold cs ~init:no_srcs ~f:(fun acc r -> Set.union acc r.srcs) in
          if List.for_all cs ~f:(fun r -> Interval.definitely_true r.ival) then
            let t = interval_of ~ienv ~prec v2 in
            { t with srcs = Set.union c_srcs t.srcs }
          else if List.for_all cs ~f:(fun r -> Interval.definitely_false r.ival) then
            let e = interval_of ~ienv ~prec v3 in
            { e with srcs = Set.union c_srcs e.srcs }
          else
            let t = interval_of ~ienv ~prec v2 and e = interval_of ~ienv ~prec v3 in
            { ival = at (Interval.join t.ival e.ival); srcs = Set.union t.srcs e.srcs }
      | Ops.FMA ->
          let a = interval_of ~ienv ~prec v1
          and b = interval_of ~ienv ~prec v2
          and c = interval_of ~ienv ~prec v3 in
          {
            ival = at (Interval.add (Interval.mul a.ival b.ival) c.ival);
            srcs = Set.union a.srcs (Set.union b.srcs c.srcs);
          }
      | Ops.Mul3 ->
          let a = interval_of ~ienv ~prec v1
          and b = interval_of ~ienv ~prec v2
          and c = interval_of ~ienv ~prec v3 in
          (* [Mul3] renders left-associated ([v1 * v2 * v3]) on every backend: pass the intermediate
             product through [at] so an overflowing/wrapping intermediate (e.g. [Mul3(500., 500.,
             0.)] in native half, where [500h * 500h = +inf] and [+inf * 0 = NaN]) widens before
             multiplying by [c]. *)
          let ab = at (Interval.mul a.ival b.ival) in
          { ival = at (Interval.mul ab c.ival); srcs = Set.union a.srcs (Set.union b.srcs c.srcs) })
  | Unop (op, (v, _)) -> (
      let r () = interval_of ~ienv ~prec v in
      let lift1 rule =
        let a = r () in
        { ival = at (rule a.ival); srcs = a.srcs }
      in
      match op with
      | Ops.Identity -> interval_of ~ienv ~prec v
      | Ops.Relu -> lift1 Interval.relu
      | Ops.Satur01 -> lift1 Interval.satur01
      | Ops.Neg -> lift1 Interval.neg
      | Ops.Trunc -> lift1 Interval.trunc
      | Ops.Exp | Ops.Exp2 -> lift1 Interval.exp_like
      | Ops.Sin | Ops.Cos | Ops.Tanh_approx -> lift1 Interval.abs_le_1
      | Ops.Sqrt -> lift1 Interval.sqrt_
      | Ops.Not ->
          let a = r () in
          if Interval.definitely_false a.ival then decided ~srcs:a.srcs true
          else if Interval.definitely_true a.ival then decided ~srcs:a.srcs false
          else bool_undecided
      (* A local's value, the scope this rounding replaces: rounding can leave [v]'s interval. *)
      | Ops.Log | Ops.Log2 | Ops.Recip | Ops.Recip_sqrt | Ops.Uint4x32_to_prec_uniform1 ->
          { ival = at Interval.top; srcs = no_srcs })
  | Round_read _ -> { ival = at Interval.top; srcs = no_srcs }

(** Settles the bounds of every source node consumed by a fold decision (binding constraint 2:
    settlement is transitive and fires at every consumption point). *)
let settle_srcs { srcs; _ } = Set.iter srcs ~f:Tn.settle_bounds

(* Closed, read-free, index-free, constant-free RNG conversion witness kept in the discarded slot of
   an [Arg1]/[Arg2] projection when the original discarded operand carried the sole
   {!mentions_rng_conversion} pin (gh-ocannl-2946). [C_syntax] never renders a projection's
   discarded operand, while {!rendered_store_prec} checks {!mentions_rng_conversion} before peeling
   projections; normalizing to this closed witness avoids retaining dead tensor reads or invalid
   lane moduli that structural walks visit. *)
let rng_pin_witness : scalar_arg =
  (Unop (Ops.Uint4x32_to_prec_uniform1, (Constant_bits 0L, Ops.uint4x32)), Ops.uint4x32)

(* Strip an [Arg1]/[Arg2] projection after walking its selected operand, or retain the projection
   with {!rng_pin_witness} in the discarded slot when only the discarded operand carried
   {!mentions_rng_conversion} (gh-ocannl-2946). *)
let strip_or_pin_projection ~op ~kept_arg ~discarded =
  if mentions_rng_conversion discarded && not (mentions_rng_conversion (fst kept_arg)) then
    match op with
    | Ops.Arg1 -> Binop (Ops.Arg1, kept_arg, rng_pin_witness)
    | Ops.Arg2 -> Binop (Ops.Arg2, rng_pin_witness, kept_arg)
    | _ -> invalid_arg "Low_level.strip_or_pin_projection: expected Arg1 or Arg2"
  else fst kept_arg

(* Whether replacing [orig] with [replacement] at evaluation precision [eval] preserves store-width
   RNG pinning, integer-slot [float_valued] promotion, and (when [preserve_c_type] is true) C
   arithmetic promotion width ({!c_int_typed} and {!renders_no_wider_at_slot}, requiring both to
   satisfy {!renders_no_wider_at_slot} because that predicate is conservative under binary operators
   such as [Tanh_approx x * 1.0] at [double]). Shared by {!try_interval_fold}, {!fp_algebra_step},
   [fold_llc]'s constant [Binop] and [Unop] and exact-identity arms, and [preserve_where_arm]. *)
let preserves_scalar_replacement ~eval ~preserve_c_type ~orig ~replacement =
  ((not (mentions_rng_conversion orig)) || mentions_rng_conversion replacement)
  && ((not (Ops.is_integer eval)) || Bool.equal (float_valued orig) (float_valued replacement))
  && ((not preserve_c_type)
     || Bool.equal
          (c_int_typed ~strict:false ~prec:eval orig)
          (c_int_typed ~strict:false ~prec:eval replacement)
        && Bool.equal
             (c_int_typed ~strict:true ~prec:eval orig)
             (c_int_typed ~strict:true ~prec:eval replacement)
        && renders_no_wider_at_slot ~prec:eval orig
        && renders_no_wider_at_slot ~prec:eval replacement)

(* A truth can have different proofs at different precisions: [Or] can be true by its left operand
   at double but only by its right at single. A fold consumes both proofs, and only after the caller
   accepts the replacement. Capture only needs the verdict. *)
let unanimous_truth ~ienv ~prec c =
  let candidate q = interval_of ~ienv ~prec:q c in
  let results = List.map (eval_prec_candidates prec) ~f:candidate in
  let decided truth =
    let srcs = List.fold results ~init:no_srcs ~f:(fun acc r -> Set.union acc r.srcs) in
    Some { ival = (if truth then Interval.true_ else Interval.false_); srcs }
  in
  match results with
  | [] -> None
  | _ when List.for_all results ~f:(fun r -> Interval.definitely_true r.ival) -> decided true
  | _ when List.for_all results ~f:(fun r -> Interval.definitely_false r.ival) -> decided false
  | _ -> None

(* Interval-driven comparison folding for [simplify_llc]: when every evaluation precision agrees on
   a comparison or logical connective, replace it by the constant and settle the consumed bounds.
   Only these [0,1]-valued operations are folded -- their decided intervals are exact points by
   construction. [prec] is the precision the expression is evaluated at, not its annotation: at a
   homogeneous slot the operands render at the slot's precision (gh-ocannl-1957). Declines before
   [interval_of]/[settle_srcs] when folding would drop an RNG pin or an observable C-[int] truth
   type (gh-ocannl-2946). *)
let try_interval_fold ~ienv ~prec ?(preserve_c_type = false) (llsc : scalar_t) : scalar_t option =
  match llsc with
  | Binop ((Ops.Cmplt | Ops.Cmple | Ops.Cmpeq | Ops.Cmpne | Ops.And | Ops.Or), _, _)
    when (not (mentions_rng_conversion llsc))
         && not (preserve_c_type && c_int_typed ~strict:false ~prec llsc) ->
      Option.bind (unanimous_truth ~ienv ~prec llsc) ~f:(fun r ->
          let folded = Constant r.ival.Interval.lo in
          if preserves_scalar_replacement ~eval:prec ~preserve_c_type ~orig:llsc ~replacement:folded
          then (
            settle_srcs r;
            Some folded)
          else None)
  | _ -> None

(* gh-ocannl-625: a stored template with its UNEVALUATED operands elided -- the arm of a [Where]
   whose condition is decided, the second operand of an [And] / [Or] / [Relu_gate] whose first
   decides the gate shut and erasure preserves its numeric typing -- replaced by the constant [0.]. That
   is the whole rewrite: every operand that is evaluated, conditions and gates included, stays as
   captured, and an elided operand is never evaluated, so the template computes the same value in
   the same representation wherever it replays. The routine's simplify is NOT that: its interval
   decisions rest on the producer's loop extents and bounds candidates, which need not hold where
   the template replays (below); the consumer's own simplify runs at every replay site, threefry
   operands included (gh-ocannl-1498). What this buys is the readers of the computations table -- the merge-taint and spliced-read scans,
   the fan-in guard, footprint eligibility, flip pricing -- not seeing reads that never execute. Decisions are what hold wherever the template replays: the loops of the write
   index's symbols ([~opaque]) do not extend the interval environment, since the inliner substitutes
   the read site's index for them and it need not lie in the producer's extent (a kept loop keeps
   its extent, freshened); and no bounds candidate is consulted ([node_bounds = false]). *)
(* A test is decided only if it comes out the same at every precision it may be EVALUATED at. That
   is the precision of its slot as the renderer reads it -- a homogeneous operator's operands at the
   operator's result precision, a [Where] condition at its own annotation ([C_syntax.pp_scalar_op])
   -- mapped through {!eval_prec_candidates} (which models backend [compute_prec] / [accum_prec]
   widening of narrow floats and Metal's [double]-to-[float] scalar guard fallback; nested [Where]
   conditions inside [interval_of] share the same candidates). Thus narrow floats and [double] ask
   [[ prec; Ops.single ]] (a half gate of [1e-8] is shut in half where it is open in single,
   [2048 < 2049] is false in half where it is true in single, and [16777216 < 16777217] is true in
   double where Metal's float guard sees false), while [single] and integer slots ask only
   [[ prec ]]. *)
let decided_at_every_precision ~ienv ~prec (c : scalar_t) : bool option =
  Option.map (unanimous_truth ~ienv ~prec c) ~f:(fun r -> Interval.definitely_true r.ival)

(* gh-ocannl-1469: the decision [virtual_llc] uses to skip the arm of a [Where] its condition never
   selects, in the routine's own code. The environment is the static indices plus the loops
   [virtual_llc] passes -- those whose extent holds at every place the walked code runs (its
   [decision_loops]) -- and, as for a stored template, no bounds candidate is consulted: a decision
   resting on one would have to settle it, and the walk is no consumption point of the node's
   bounds. *)
let where_condition_decided static_indices ~(loops : (Indexing.symbol * (int * int)) list)
    ((cnd, cprec) : scalar_arg) : bool option =
  let ienv =
    List.fold loops ~init:(ienv_of_static_indices ~node_bounds:false static_indices)
      ~f:(fun ienv (s, (from_, to_)) -> ienv_extend ienv s ~from_ ~to_)
  in
  decided_at_every_precision ~ienv ~prec:cprec cnd

(* gh-ocannl-1620: an analysis view of the raw code its emitted walk evaluates. The static indices
   and enclosing loop extents can decide a [Where] or shut a gate. A condition reading a buffer is
   kept unknown here: the emit walk decides after inlining, and interval analysis cannot see through
   the resulting scope. Projections' discarded operands are the access folds' to skip. *)
let live_view static_indices (llc : t) : t =
  let rec reads_buffer (sc : scalar_t) =
    match sc with
    | Get _ | Get_dynamic _ | Get_merge_buffer _ | Local_scope _ -> true
    | _ -> exists_scalar_children ~stmt:(Fn.const false) ~scalar:reads_buffer sc
  in
  elide_operands_walk ~drop_dead_loops:true
    ~extend:(fun loops index ~from_ ~to_ -> (index, (from_, to_)) :: loops)
    ~decided:(fun loops ((value, _) as arg) ->
      if reads_buffer value then None else where_condition_decided static_indices ~loops arg)
    ~init:[] llc

let elide_unevaluated_operands static_indices ~(opaque : Indexing.symbol -> bool) (llc : t) : t =
  let extend ienv index ~from_ ~to_ =
    if opaque index then ienv else ienv_extend ienv index ~from_ ~to_
  in
  elide_operands_walk ~extend
    ~decided:(fun ienv (value, prec) -> decided_at_every_precision ~ienv ~prec value)
    ~init:(ienv_of_static_indices ~node_bounds:false static_indices)
    llc

module For_low_level = struct
  let sym_int_bounds = sym_int_bounds
  let static_bounds = static_bounds

  type nonrec interval_result = interval_result = { ival : Interval.t; srcs : Set.M(Tn).t }

  module Phys_memo = Phys_memo

  type nonrec ienv = ienv = {
    sym_env : Interval.t Map.M(Indexing.Symbol).t;
    memo : (Ops.prec * interval_result) list Phys_memo.t;
    node_bounds : bool;
  }

  let interval_of_symbol = interval_of_symbol
  let ienv_of_static_indices = ienv_of_static_indices
  let ienv_extend = ienv_extend
  let affine_terms_of_scalar = affine_terms_of_scalar
  let fdiv_int = fdiv_int
  let cdiv_int = cdiv_int
  let ienv_narrow_from_cond = ienv_narrow_from_cond
  let interval_of_index = interval_of_index
  let index_comparisons_total = index_comparisons_total
  let interval_of = interval_of
  let settle_srcs = settle_srcs
  let strip_or_pin_projection = strip_or_pin_projection
  let preserves_scalar_replacement = preserves_scalar_replacement
  let unanimous_truth = unanimous_truth
  let try_interval_fold = try_interval_fold
  let where_condition_decided = where_condition_decided
  let live_view = live_view
  let elide_unevaluated_operands = elide_unevaluated_operands
end
