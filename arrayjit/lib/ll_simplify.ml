open Base
module Lazy = Utils.Lazy
module Tn = Tnode
open Ll_ir
open Ll_ir.For_low_level
open Ll_precision
open Ll_precision.For_low_level
open Ll_interval
open Ll_interval.For_low_level

(* Total renaming of one scope local to another, across both scalar and rounded-read positions. *)
let rec substitute_local_id_scalar ~from ~to_ (llsc : scalar_t) : scalar_t =
  match llsc with
  | Get_local id when equal_scope_id id from -> Get_local to_
  | _ ->
      map_scalar_children
        ~stmt:(substitute_local_id_proc ~from ~to_)
        ~scalar:(substitute_local_id_scalar ~from ~to_)
        ~read:(substitute_local_id_read ~from ~to_)
        llsc

and substitute_local_id_read ~from ~to_ (r : read) : read =
  match r with
  | Read_local id when equal_scope_id id from -> Read_local to_
  | _ ->
      map_read_children
        ~stmt:(substitute_local_id_proc ~from ~to_)
        ~scalar:(substitute_local_id_scalar ~from ~to_)
        ~read:(substitute_local_id_read ~from ~to_)
        r

and substitute_local_id_proc ~from ~to_ (llc : t) : t =
  map_stmt_children
    ~stmt:(substitute_local_id_proc ~from ~to_)
    ~scalar:(substitute_local_id_scalar ~from ~to_)
    llc

(* Substitute [value] for unrounded reads of [id] ([Get_local id]). Refuses ([None]) if any rounded
   read of [id] ([Read_local id] under [Round_read]) is reached: a rounded read would round [value]
   from its own precision rather than the scope's, and [value : scalar_t] cannot even sit in a
   [read] position (gh-ocannl-2809, gh-ocannl-2871). *)
let substitute_unrounded_local ~id ~(value : scalar_t) (llsc : scalar_t) : scalar_t option =
  let exception Rounded_local in
  let rec subst_scalar (s : scalar_t) : scalar_t =
    match s with
    | Get_local id' when equal_scope_id id id' -> value
    | _ -> map_scalar_children ~stmt:subst_proc ~scalar:subst_scalar ~read:subst_read s
  and subst_read (r : read) : read =
    match r with
    | Read_local id' when equal_scope_id id id' -> raise Rounded_local
    | _ -> map_read_children ~stmt:subst_proc ~scalar:subst_scalar ~read:subst_read r
  and subst_proc (c : t) : t = map_stmt_children ~stmt:subst_proc ~scalar:subst_scalar c in
  match subst_scalar llsc with s -> Some s | exception Rounded_local -> None

module Fp_licence = struct
  type t = { contract : bool; reassociate : bool; finite_math : bool }
  [@@deriving sexp, equal, compare]

  let exact = { contract = false; reassociate = false; finite_math = false }
  let all = { contract = true; reassociate = true; finite_math = true }

  (* Each licence is its own key, read where the algebra runs, and off by default: they change
     results, so the [approximate] profile is the word that opts in (gh-ocannl-998). *)
  let of_config () =
    {
      contract = Utils.get_global_flag ~default:false ~arg_name:"fp_contract";
      reassociate = Utils.get_global_flag ~default:false ~arg_name:"fp_reassociate";
      finite_math = Utils.get_global_flag ~default:false ~arg_name:"fp_finite_math";
    }

  let fields { contract; reassociate; finite_math } =
    [ ("fp_contract", contract); ("fp_reassociate", reassociate); ("fp_finite_math", finite_math) ]
end

let optimize_integer_pow = ref true

let rec unroll_pow ~(base : scalar_t) ~(exp : int) : scalar_t =
  if exp < 0 then
    unroll_pow
      ~base:(Binop (Div, (Constant 1., Ops.single), (base, scalar_precision base)))
      ~exp:(Int.neg exp)
  else if exp = 0 then Constant 1.
  else
    Fn.apply_n_times ~n:(exp - 1)
      (fun accu -> Binop (Mul, (base, scalar_precision base), (accu, scalar_precision accu)))
      base

(* One step of the rounding-changing algebra at the root of [llsc]: the first licensed arm that
   matches, unsimplified (the caller re-simplifies the result), or [None]. Arm order is the
   first-match order of the simplifier it was lifted from. Integer precisions take every licence but
   the floating-only arms (multiplication/division interchange, contraction): their reassociation is
   exact in wrapping arithmetic, but a constant an arm mints is a leaf, rendered at the slot's
   [eval] (gh-ocannl-2018): [Ops.integer_leaf_holds] gates it, so [(x + 3) - 5] stays as it is at
   uint32 and [0 - x] stays a subtraction at any unsigned precision. [ToPowOf] expects its operands
   simplified. *)
let fp_algebra_step ?eval ?(preserve_c_type = false) (licence : Fp_licence.t)
    ((llsc, prec) : scalar_t * Ops.prec) : (scalar_t * Ops.prec) option =
  let eval = Option.value eval ~default:prec in
  let mintable c = (not (Ops.is_integer eval)) || Ops.integer_leaf_holds eval c in
  (* Declining here, not in the arm's guard: an or-pattern's bindings cannot reach a guard, and no
     later arm matches the shapes these do. *)
  let minted c build = if mintable c then Some (build (Constant c)) else None in
  let licensed flag = flag || (Ops.is_integer eval && not (float_valued llsc)) in
  let float_only flag = flag && Ops.is_float eval in
  let identities = licensed licence.finite_math in
  let reassociate = licensed licence.reassociate in
  let mul_div = float_only licence.reassociate in
  let contract = float_only licence.contract in
  let candidate =
    match llsc with
    | Binop (Add, (v, prec1), (Constant 0., _))
    | Binop (Sub, (v, prec1), (Constant 0., _))
    | Binop (Add, (Constant 0., _), (v, prec1))
      when identities ->
        Some (v, prec1)
    | Binop (Sub, (Constant 0., _), (llsc, prec1)) when identities && mintable (-1.) ->
        Some (Binop (Mul, (Constant (-1.), eval), (llsc, prec1)), prec)
    | Binop (Mul, (_, _), (Constant 0., _))
    | Binop (Div, (Constant 0., _), (_, _))
    | Binop (Mul, (Constant 0., _), (_, _))
      when identities ->
        Some (Constant 0., prec)
    | Binop
        ( Add,
          (Binop (Add, (Constant c2, _), llsc), _ | Binop (Add, llsc, (Constant c2, _)), _),
          (Constant c1, _) )
    | Binop
        ( Add,
          (Constant c1, _),
          (Binop (Add, (Constant c2, _), llsc), _ | Binop (Add, llsc, (Constant c2, _)), _) )
      when reassociate ->
        minted (c1 +. c2) (fun c -> (Binop (Add, (c, eval), llsc), prec))
    | Binop
        ( Sub,
          (Binop (Add, (Constant c2, _), llsc), _ | Binop (Add, llsc, (Constant c2, _)), _),
          (Constant c1, _) )
      when reassociate ->
        minted (c2 -. c1) (fun c -> (Binop (Add, (c, eval), llsc), prec))
    | Binop
        ( Sub,
          (Constant c1, _),
          (Binop (Add, (Constant c2, _), llsc), _ | Binop (Add, llsc, (Constant c2, _)), _) )
      when reassociate ->
        (* c1 - (c2 + x) = (c1 - c2) - x: the summand keeps its negation. *)
        minted (c1 -. c2) (fun c -> (Binop (Sub, (c, eval), llsc), prec))
    | Binop (Add, llv1, (Binop (Sub, llv2, llv3), _))
    | Binop (Add, (Binop (Sub, llv2, llv3), _), llv1)
      when reassociate ->
        Some (Binop (Sub, (Binop (Add, llv1, llv2), eval), llv3), prec)
    | Binop (Sub, llv1, (Binop (Sub, llv2, llv3), _)) when reassociate ->
        Some (Binop (Sub, (Binop (Add, llv1, llv3), eval), llv2), prec)
    | Binop (Sub, (Binop (Sub, llv1, llv2), _), llv3) when reassociate ->
        Some (Binop (Sub, llv1, (Binop (Add, llv2, llv3), eval)), prec)
    | Binop
        ( Mul,
          (Binop (Mul, (Constant c2, _), llsc), _ | Binop (Mul, llsc, (Constant c2, _)), _),
          (Constant c1, _) )
    | Binop
        ( Mul,
          (Constant c1, _),
          (Binop (Mul, (Constant c2, _), llsc), _ | Binop (Mul, llsc, (Constant c2, _)), _) )
      when reassociate ->
        minted (c1 *. c2) (fun c -> (Binop (Mul, (c, eval), llsc), prec))
    | Binop
        ( Div,
          (Binop (Mul, (Constant c2, _), llsc), _ | Binop (Mul, llsc, (Constant c2, _)), _),
          (Constant c1, _) )
      when mul_div ->
        Some (Binop (Mul, (Constant (c2 /. c1), eval), llsc), prec)
    | Binop (Div, (Constant c1, _), (Binop (Mul, (Constant c2, _), llsc), _))
    | Binop (Div, (Constant c1, _), (Binop (Mul, llsc, (Constant c2, _)), _))
      when mul_div ->
        (* TODO: this might worsen the conditioning in hand-designed formula cases. *)
        Some (Binop (Div, (Constant (c1 /. c2), eval), llsc), prec)
    | Binop (Mul, llv1, (Binop (Div, llv2, llv3), _))
    | Binop (Mul, (Binop (Div, llv2, llv3), _), llv1)
      when mul_div ->
        (* Decline moving operands across an inner [Div] that renders as C [int] or narrower than
           [eval] (gh-ocannl-2946): turning an integer division into a floating division changes
           truncation, not floating-point rounding. *)
        if typed_at_slot ~prec:eval (Binop (Div, llv2, llv3)) then
          Some (Binop (Div, (Binop (Mul, llv1, llv2), eval), llv3), prec)
        else None
    | Binop (Div, llv1, (Binop (Div, llv2, llv3), _))
      when mul_div && typed_at_slot ~prec:eval (Binop (Div, llv2, llv3)) ->
        Some (Binop (Div, (Binop (Mul, llv1, llv3), eval), llv2), prec)
    | Binop (Div, (Binop (Div, llv1, llv2), _), llv3)
      when mul_div && typed_at_slot ~prec:eval (Binop (Div, llv1, llv2)) ->
        (* (a / b) / c = a / (b * c). *)
        Some (Binop (Div, llv1, (Binop (Mul, llv2, llv3), eval)), prec)
    | Binop (ToPowOf, (v1, _), (Constant c, _))
      when !optimize_integer_pow && reassociate
           (* A base that exact simplification folds to a constant stays a power: the folded product
              would be computed in double, not at the target's multiplication rounding. On the raw
              lowering such a base can still be wrapped ([Identity], a fixed embedded index). *)
           && (not
                 (Ops.is_float eval
                 &&
                 let rec folds_to_constant = function
                   | Constant _ | Constant_bits _ | Embed_index (Fixed_idx _ | Sub_axis) -> true
                   | Binop (Arg1, (a, _), _) | Binop (Arg2, _, (a, _)) -> folds_to_constant a
                   | Get _ | Get_dynamic _ | Get_local _ | Get_merge_buffer _ | Local_scope _
                   | Embed_index _ ->
                       false
                   | sc ->
                       not
                         (exists_scalar_children ~stmt:(Fn.const false)
                            ~scalar:(Fn.non folds_to_constant) sc)
                 in
                 folds_to_constant v1))
           && Float.is_finite c && Float.is_integer c
           (* Negative powers keep the helper's reciprocal-after-positive-power order; [unroll_pow]
              instead reciprocates the base before multiplication. *)
           && Float.(c >= 0. && c <= 8.)
           &&
           let rec effect_free = function
             | Local_scope _ -> false
             | sc ->
                 not (exists_scalar_children ~stmt:(Fn.const false) ~scalar:(Fn.non effect_free) sc)
           in
           effect_free v1 ->
        Some (unroll_pow ~base:v1 ~exp:(Float.to_int c), prec)
    | Binop (Add, (Binop (Mul, llv1, llv2), _), llv3)
    | Binop (Add, llv3, (Binop (Mul, llv1, llv2), _))
      when contract ->
        Some (Ternop (FMA, llv1, llv2, llv3), prec)
    | _ -> None
  in
  Option.filter candidate ~f:(fun (replacement, _) ->
      preserves_scalar_replacement ~eval ~preserve_c_type ~orig:llsc ~replacement)

(* Exact canonicalization: every rewrite here preserves IEEE results. The licensed floating-point
   algebra runs once, on the raw lowering ({!Fp_algebra}, gh-ocannl-998); here [fp_algebra_step]
   runs unlicensed, which still canonicalizes integer arithmetic. *)
let rec rendered_store_prec ~comp_prec ~store_prec (llsc : scalar_t) =
  match llsc with
  | Get _ | Get_dynamic _ | Get_merge_buffer _ | Get_local _ | Local_scope _ | Constant _
  | Constant_bits _ | Embed_index _ ->
      store_prec
  (* Check before peeling a projection to preserve the pin for the whole expression. *)
  | _ when mentions_rng_conversion llsc -> store_prec
  | Unop (Ops.Identity, (v, _)) | Binop (Ops.Arg1, (v, _), _) | Binop (Ops.Arg2, _, (v, _)) ->
      rendered_store_prec ~comp_prec ~store_prec v
  (* The explicit conversion is followed only by a copy, as in the scope it replaces. *)
  | Round_read _ -> store_prec
  | Unop _ | Binop _ | Ternop _ -> comp_prec store_prec

(* The value a projection passes on: [Identity], [Arg1] and [Arg2] compute nothing. *)
let rec strip_projections = function
  | Unop (Identity, (v, _)) | Binop (Arg1, (v, _), _) | Binop (Arg2, _, (v, _)) ->
      strip_projections v
  | v -> v

(* The precision of the stored value [llsc] reads: a tensor's or a merge buffer's load, a local's
   read, the scope computing a local (which holds its value at its node's precision), or a rounding,
   which reads as what it rounded to. [None] for anything computed. *)
let stored_read_prec (llsc : scalar_t) =
  match llsc with
  | Get (tn, _)
  | Get_dynamic { tn; _ }
  | Get_merge_buffer (tn, _)
  | Get_local { tn; _ }
  | Local_scope { id = { tn; _ }; _ } ->
      Some (Lazy.force tn.Tn.storage_prec)
  | Round_read (_, from) -> Some from
  | _ -> None

(* Whether a value stored at [from] changes when converted to [to_]. A packed integer is not a
   number the conversion rounds. *)
let narrows_into ~to_ ~from =
  (match Ops.prec_family from with Packed_integer -> false | _ -> true)
  && not (Ops.widens_exactly ~from ~to_)

let narrowing_read ~scope_prec (llsc : scalar_t) =
  Ops.is_narrow_float scope_prec
  && Option.exists
       (stored_read_prec (strip_projections llsc))
       ~f:(fun from -> narrows_into ~from ~to_:scope_prec)

let fold_read_roundings llc ~init ~f =
  let open Access_fold in
  let policy =
    {
      discarded_operands = Visit;
      gated_operands = Visit;
      dead_loops = Visit;
      local_scopes = Visit;
      guards = Ignore;
      scan_implicit = Visit;
    }
  in
  let rec read_node = function
    | Read_get (read, _) -> Some (read, None)
    | Read_get_dynamic { tn = read; dyn_value = v, _; _ } -> Some (read, Some v)
    | Read_round (inner, _) -> read_node inner
    | Read_local_scope _ | Read_local _ | Read_merge_buffer _ | Read_constant _
    | Read_constant_bits _ ->
        None
  in
  let rec scalar _ acc (sc : scalar_t) =
    match sc with
    | Round_read (inner, t) -> (
        match read_node inner with
        | Some (read, dyn_opt) ->
            let acc = f acc read t in
            let acc =
              match dyn_opt with
              | None -> acc
              | Some dyn -> fold_scalar ~policy ~hooks:{ (hooks ()) with scalar } ~init:acc dyn
            in
            Prune acc
        | None -> Continue acc)
    | _ -> Continue acc
  in
  fold ~policy ~hooks:{ (hooks ()) with scalar } ~init llc

let rounded_read_prec llc tn =
  fold_read_roundings llc ~init:None ~f:(fun acc read prec ->
      if Tn.equal read tn then Some prec else acc)

(* True when every integer in [iv] is represented exactly and distinctly at precision [q] -- no
   modular wrap-around for integers, and strictly below [float_exact_int_limit] for floats (so no
   out-of-range integer can round onto an in-range value either). Shared by [integer_scope_exact]
   (gh-ocannl-1884) and [match_one_hot_cmpeq] (gh-ocannl-2374). *)
let interval_fits_exact_in (q : Ops.prec) (iv : Interval.t) =
  iv.integral && iv.exact
  &&
  match (Ops.integer_range q, Ops.float_exact_int_limit q) with
  | Some (lo, hi), _ -> Float.(lo <= iv.lo && iv.hi <= hi)
  | None, Some limit -> Float.(abs iv.lo < limit && abs iv.hi < limit)
  | None, None -> false

(* gh-ocannl-1884: whether collapsing a [Local_scope] of integer precision [scope_prec], over [v],
   into a slot evaluating at [eval] leaves its value alone. A collapse drops two things: the
   conversion to the scope's precision, where C's integer promotion computes byte and uint16
   arithmetic in [int] (a byte [a + b] holds 44 where the expression gives 300), and the evaluation
   at it, since the body renders at the slot's precision instead (a byte [a / b] in a float slot
   gives 3.5 where the scope gives 3). The materialized node is the oracle, and a kept scope already
   is its rounded form, so what cannot be proven stays a scope.

   Same type: at [eval = scope_prec], unpromoted, it is the same expression of the same type -- the
   leaves render through a conversion to the precision -- unless it holds a truth, which C types
   [int] (Metal [bool]) at any precision: [Cmplt(Neg(c1), Neg(c2))] at uint32 compares signed
   collapsed and unsigned kept. Such a value falls through to the walk.

   Otherwise [value q v] is the exact integer interval of [v]'s machine value when rendered at [q],
   or [None]. It is not {!interval_of}: that bounds a value as if the operands were exact, so at
   double it misses a leaf's conversion to byte (an embedded index of 256 compares equal to 0), and
   a final bound does not say that no operator wrapped on the way. Each leaf must convert to [q]
   without changing value, and each operator's result must fit what [q] computes in. Exact integers
   then compute the same in C integer arithmetic and in float. The operators are a list, not a
   default: a range says nothing of an operator's domain ([FMA] has a range and no integer spelling,
   an integer [Div] truncates).

   A comparison at a float [q] also holds with one operand exact there and the other an integer read
   converted once: the exact one lies strictly inside [float_exact_int_limit], and an integer past
   the limit rounds monotonically to at least the limit, so no decision flips. That is the gh-343
   one-hot comparison, a uint32 [ids] against an embedded class index in a single product, whose
   collapse the gather rewrite depends on.

   Only precisions and loop extents are read: a decision resting on a node's bounds candidate would
   have to settle it, and a collapse is not worth refusing a later upload. *)
let integer_scope_exact ~ienv ~(scope_prec : Ops.prec) ~(eval : Ops.prec) (v : scalar_t) =
  let holds = interval_fits_exact_in in
  let read q ~from =
    let iv = Interval.dtype_range from in
    Option.some_if (Ops.is_integer from && (holds q iv || Ops.widens_exactly ~from ~to_:q)) iv
  in
  let integer_read = function
    | Get (tn, _) | Get_merge_buffer (tn, _) | Get_dynamic { tn; _ } -> Ops.is_integer (tn_prec tn)
    | Get_local { tn; _ } | Local_scope { id = { tn; _ }; _ } -> Ops.is_integer (tn_prec tn)
    | _ -> false
  in
  let rec value q v =
    let result iv = Option.some_if (holds (Ops.operator_prec q) iv) iv in
    let unary rule a = Option.bind (value q a) ~f:(fun i -> result (rule i)) in
    let binary rule a b =
      match (value q a, value q b) with Some i, Some j -> result (rule i j) | _ -> None
    in
    let truth operands =
      Option.some_if
        (List.for_all operands ~f:(fun a -> Option.is_some (value q a)))
        Interval.bool_range
    in
    let comparison a b =
      match (value q a, value q b) with
      | Some _, Some _ -> Some Interval.bool_range
      | Some _, None when Ops.is_float q && integer_read b -> Some Interval.bool_range
      | None, Some _ when Ops.is_float q && integer_read a -> Some Interval.bool_range
      | _ -> None
    in
    match v with
    | Constant c ->
        let iv = Interval.point c in
        Option.some_if (holds q iv) iv
    | Embed_index idx ->
        let iv = interval_of_index ienv idx in
        Option.some_if (holds q iv) iv
    | Get (tn, _) | Get_merge_buffer (tn, _) | Get_dynamic { tn; _ } | Get_local { tn; _ } ->
        read q ~from:(tn_prec tn)
    | Local_scope { id; body; _ } -> (
        (* Top-down simplification still sees an inner scope here. Its local holds the body's value
           where that fits, and otherwise something of its own precision. *)
        let from = tn_prec id.tn in
        let held =
          match body with
          | Set_local (id2, w) when equal_scope_id id id2 && Ops.is_integer from ->
              Option.filter (value from w) ~f:(holds from)
          | _ -> None
        in
        match held with Some iv -> Option.some_if (holds q iv) iv | None -> read q ~from)
    | Unop (op, (a, _)) -> (
        match op with
        | Identity | Trunc -> value q a
        | Neg -> unary Interval.neg a
        | Relu -> unary Interval.relu a
        | Satur01 -> unary Interval.satur01 a
        | Not -> truth [ a ]
        | Exp | Log | Exp2 | Log2 | Sin | Cos | Sqrt | Recip | Recip_sqrt | Tanh_approx
        | Uint4x32_to_prec_uniform1 ->
            None)
    | Round_read _ -> None
    | Binop (op, (a, _), (b, _)) -> (
        match op with
        | Arg1 -> value q a
        | Arg2 -> value q b
        | Add -> binary Interval.add a b
        | Sub -> binary Interval.sub a b
        | Mul -> binary Interval.mul a b
        | Max -> binary Interval.max_ a b
        | Min -> binary Interval.min_ a b
        | Mod -> binary Interval.mod_ a b
        | Cmplt | Cmple | Cmpeq | Cmpne -> comparison a b
        | And | Or -> truth [ a; b ]
        | Div | Relu_gate | Satur01_gate | ToPowOf | Threefry4x32_crypto | Threefry4x32_light
        | Uint4x32_to_prec_uniform_lane ->
            None)
    | Ternop (Where, _, (a, _), (b, _)) -> binary Interval.join a b
    | Ternop ((FMA | Mul3), _, _, _) | Constant_bits _ -> None
  in
  let rec holds_a_truth v =
    match v with
    | Unop (op, _) when Ops.(equal_integer_valuation (unop_integer_valuation op) Truth) -> true
    | Binop (op, _, _) when Ops.(equal_integer_valuation (binop_integer_valuation op) Truth) -> true
    | Ternop (Where, _, (a, _), (b, _)) -> holds_a_truth a || holds_a_truth b
    | Local_scope _ | Get_dynamic _ -> false
    | _ -> exists_scalar_children ~stmt:(Fn.const false) ~scalar:holds_a_truth v
  in
  let fits q = Option.exists (value q v) ~f:(holds q) in
  (Ops.equal_prec eval scope_prec && (not (Ops.promoted_to_int scope_prec)) && not (holds_a_truth v))
  || (fits scope_prec && fits eval)

exception
  Unrepresentable_integer_constant of {
    tn : Tn.t option;
    scope : Tn.t option;
    prec : Ops.prec;
    value : float;
  }

let () =
  Stdlib.Printexc.register_printer (function
    | Unrepresentable_integer_constant { tn; scope; prec; value } ->
        let p = Ops.prec_string prec in
        let range =
          match Ops.integer_range prec with
          | Some (lo, hi) -> Printf.sprintf "[%.0f, %.0f]" lo hi
          | None -> "(none)"
        in
        Some
          (Printf.sprintf
             "Low_level.Unrepresentable_integer_constant: the constant %s renders at %s %s%s, but \
              %s; C's conversion is then undefined and the backends drop the store or produce \
              garbage (gh-ocannl-2085). Use a value whose truncation toward zero lies in %s's \
              range %s, or give %s a precision that holds it"
             (Float.to_string value) p
             (match tn with
             | Some tn ->
                 Stdlib.Format.asprintf "in the value stored to tensor node %a" Tn.Debug_name.pp
                   (Tn.debug_name tn)
             | None -> "in a guard condition")
             (match scope with
             | Some scope ->
                 Stdlib.Format.asprintf " (in the inlined computation of %a)" Tn.Debug_name.pp
                   (Tn.debug_name scope)
             | None -> "")
             (if Float.is_finite value then "its truncation toward zero is outside the range"
              else "it is not finite")
             p range
             (match tn with
             | Some tn ->
                 Stdlib.Format.asprintf "tensor node %a" Tn.Debug_name.pp (Tn.debug_name tn)
             | None -> "the operand"))
    | _ -> None)

(* Top-down algebraic simplification and interval-driven comparison folding (pass 1 of
   {!simplify_llc}). *)
let fold_llc static_indices llc =
  let licence = Fp_licence.exact in
  let positive_zero c = Float.(c = 0.) && not (Stdlib.Float.sign_bit c) in
  let negative_zero c = Float.(c = 0.) && Stdlib.Float.sign_bit c in
  (* Exact IEEE unit/signed-zero identities that drop a typed constant operand: [x * 1 = x], [x / 1
     = x], [x - (+0) = x], and [x + (-0) = x]. [x + (+0)] is not one ([-0 + 0 = +0]): it is
     [fp_finite_math]'s. *)
  let strip_exact_identity = function
    | Binop (Mul, llv, (Constant 1., _))
    | Binop (Div, llv, (Constant 1., _))
    | Binop (Mul, (Constant 1., _), llv) ->
        Some llv
    | Binop (Sub, llv, (Constant c, _)) when positive_zero c -> Some llv
    | Binop (Add, llv, (Constant c, _)) when negative_zero c -> Some llv
    | Binop (Add, (Constant c, _), llv) when negative_zero c -> Some llv
    | _ -> None
  in
  (* gh-ocannl-2258, gh-ocannl-2551: a [Local_scope] whose [id] is read or written outside its own
     body (e.g. by a sibling operand's inlined computation) must not collapse away its binder,
     matching [C_syntax.collapse_exact_scopes]'s [get_local_read_ids] guard. *)
  let externally_referenced_locals =
    let refs = Hash_set.create (module Scope_id) in
    let note owner id =
      if not (Option.exists owner ~f:(equal_scope_id id)) then Hash_set.add refs id
    in
    let rec walk_proc owner (c : t) =
      (match c with Set_local (id, _) -> note owner id | _ -> ());
      fold_stmt_children
        ~stmt:(fun () b -> walk_proc owner b)
        ~scalar:(fun () s -> walk_scalar owner s)
        ~init:() c
    and walk_scalar owner (sc : scalar_t) =
      match sc with
      | Get_local id -> note owner id
      | Local_scope { id; body; _ } -> walk_proc (Some id) body
      | _ ->
          fold_scalar_children
            ~stmt:(fun () b -> walk_proc owner b)
            ~scalar:(fun () s -> walk_scalar owner s)
            ~init:() sc
    in
    walk_proc None llc;
    refs
  in
  let unreferenced_externally id = not (Hash_set.mem externally_referenced_locals id) in
  (* gh-ocannl-3098: deciding a bare [If] or [Where] condition would erase the only site where
     [close_constants] can reject its conversion. Leave it for that walk. An [If] has no destination
     node, so only the integer check applies there. *)
  let constant_refused_by_close ~fp16_guarded ~prec f =
    (Ops.is_integer prec && not (Ops.integer_constant_converts prec f))
    || fp16_guarded && Ops.is_up_to_fp16 prec
       && (Ops.exceeds_fp16_cutoff f
          || (Ops.is_narrow_float prec && Ops.exceeds_fp16_cutoff (Ops.round_to_prec prec f)))
  in
  (* Implements top-down rewriting. The interval environment [ienv] tracks every in-scope symbol's
     bounds (seeded from the static indices, extended per [For_loop]) for the interval-driven
     comparison folds. *)
  let rec loop_proc ~ienv (llc : t) : t =
    let loop = loop_proc ~ienv in
    (* Every scalar a statement holds is rendered at the precision it is simplified at here: a
       store's value at its target's storage precision, a scope local's at its scope's. A
       statement's slot is also evaluated there, and a heterogeneous slot (a guard, a dynamic index,
       a vector argument) at its own annotation (gh-ocannl-1788). *)
    let loop_scalar ?fp16_guarded ((_, prec) as arg) =
      let fp16_guarded = Option.value fp16_guarded ~default:(Ops.is_up_to_fp16 prec) in
      loop_scalar ~ienv ~render:(Some prec) ~fp16_guarded ~eval:prec ~divided:false
        ~preserve_c_type:false arg
    in
    match llc with
    | Noop -> Noop
    | Seq (c1, c2) ->
        let c1 = loop c1 in
        let c2 = loop c2 in
        Seq (c1, c2)
    | For_loop for_config ->
        For_loop
          {
            for_config with
            body =
              loop_proc
                ~ienv:
                  (ienv_extend ienv for_config.index ~from_:for_config.from_ ~to_:for_config.to_)
                for_config.body;
          }
    | Scan_loop ({ index; from_; to_; carried; body; _ } as scan_config) ->
        Scan_loop
          {
            scan_config with
            carried =
              List.map carried ~f:(fun c ->
                  { c with init = fst (loop_scalar (c.init, Lazy.force c.prev.tn.Tn.storage_prec)) });
            body = loop_proc ~ienv:(ienv_extend ienv index ~from_ ~to_) body;
          }
    | Zero_out _ -> llc
    | Set { tn; idcs; llsc; debug } ->
        let store_prec = Lazy.force tn.Tn.storage_prec in
        let llsc =
          match fst (loop_scalar (llsc, store_prec)) with
          (* gh-ocannl-1975: the store rounds it, in the one step a [Round_read] stands for, so this
             is the materialized copy's text. The one place a slot's precision discharges one, since
             a store is the one slot that cannot render wider than its node. *)
          | Round_read (r, t) when Ops.equal_prec t store_prec -> scalar_of_read r
          | llsc -> llsc
        in
        Set { tn; idcs; llsc; debug }
    | Set_dynamic { tn; idcs; dyn_axis; dyn_value; llsc; debug } ->
        (* gh-466: reached via [Schedule.apply]'s simplify of post-rewrite code. The scatter itself
           is never folded; its index value and RHS are. *)
        let fp16_guarded = Ops.is_up_to_fp16 (Lazy.force tn.Tn.storage_prec) in
        Set_dynamic
          {
            tn;
            idcs;
            dyn_axis;
            dyn_value = loop_scalar ~fp16_guarded dyn_value;
            llsc = fst (loop_scalar (llsc, Lazy.force tn.Tn.storage_prec));
            debug;
          }
    | Set_from_vec { tn; idcs; length; vec_unop; arg; debug } ->
        let fp16_guarded = Ops.is_up_to_fp16 (Lazy.force tn.Tn.storage_prec) in
        Set_from_vec { tn; idcs; length; vec_unop; arg = loop_scalar ~fp16_guarded arg; debug }
    | Set_local (id, llsc) ->
        Set_local (id, fst (loop_scalar (llsc, Lazy.force id.tn.Tn.storage_prec)))
    | Declare_local _ -> llc
    | Comment _ -> llc
    | Staged_compilation _ -> llc
    | Workgroup_barrier -> llc
    (* The base indices and block extents are already static; only the scalar fallback benefits from
       simplification. The statement itself is never folded. *)
    | Tile_mma ({ fallback; _ } as tm) -> Tile_mma { tm with fallback = loop fallback }
    | If { cond = c, cprec; body } -> (
        (* Construct-then-fold (axis-types proposal §2): a guard whose condition the interval
           environment decides is erased -- provably true folds to the body, provably false to
           [Noop]. The comparison folds happen inside [loop_scalar]. *)
        let c', _ = loop_scalar ~fp16_guarded:false (c, cprec) in
        let truth =
          match c' with
          | Constant f when not (constant_refused_by_close ~fp16_guarded:false ~prec:cprec f) ->
              literal_truth ~prec:cprec Ops.Cmpne f 0.
          | _ -> None
        in
        match truth with
        | Some false -> Noop
        | Some true -> loop body
        | None ->
            (* gh-ocannl-566: a surviving guard is a fact about its body -- narrow the environment
               with it, so the interval queries inside can discharge what only it proves. *)
            If
              {
                cond = (c', cprec);
                body = loop_proc ~ienv:(ienv_narrow_from_cond ienv ~cprec c') body;
              })
  and loop_scalar ~ienv ~render ~fp16_guarded ~eval ~divided ~preserve_c_type
      ((llsc, prec) : scalar_t * Ops.prec) : scalar_t * Ops.prec =
    (* [prec] is the operand's annotation, [eval] the precision its slot evaluates it at: the
       enclosing homogeneous operator's evaluation precision, or a heterogeneous slot's own
       annotation (gh-ocannl-1788). A homogeneous child keeps [eval]; a heterogeneous one is
       evaluated at its own annotation. [render] is the enclosing store's precision
       (gh-ocannl-1769), or [None] inside a condition that may widen independently (gh-ocannl-3078).
       [fp16_guarded]: the enclosing statement's destination or scope node is [Ops.is_up_to_fp16],
       matching [close_constants]'s [check_fp16] target. [divided]: the slot is under a [Div] with
       no conversion between (gh-ocannl-1958). [preserve_c_type]: an enclosing operator or sibling
       can observe the difference between a narrower C type ({!c_int_typed} /
       non-[renders_no_wider_at_slot]) and a slot-typed [Constant] at [eval] (gh-ocannl-2946). *)
    let own ?(render = render) ?(preserve_c_type = false) ((_, p) as arg) =
      loop_scalar ~ienv ~render ~fp16_guarded ~eval:p ~divided:false ~preserve_c_type arg
    in
    let divided = divided || match llsc with Binop (Div, _, _) -> true | _ -> false in
    let at_precision ~preserve_c_type p arg =
      loop_scalar ~ienv ~render ~fp16_guarded ~eval:p
        ~divided:(divided && Ops.equal_prec p eval)
        ~preserve_c_type arg
    in
    let loop_scalar = loop_scalar ~ienv ~render ~fp16_guarded ~eval ~divided ~preserve_c_type in
    let loop_proc = loop_proc ~ienv in
    let fold_constant = function
      | Some v
        when preserves_scalar_replacement ~eval ~preserve_c_type ~orig:llsc
               ~replacement:(Constant v) ->
          (Constant v, prec)
      | Some _ | None -> (llsc, prec)
    in
    let truth_value op x y =
      Option.map (literal_truth ~prec:eval op x y) ~f:(fun b -> if b then 1. else 0.)
    in
    (* Structural C-type boundary (gh-ocannl-2946): [preserve_c_type = false] holds only at
       truth-only or direct-conversion boundaries (store roots, [If]/[Where] conditions, [And]/[Or]
       operands, [Not] at float slots) and through transparent wrappers ([Arg1]/[Arg2], [Identity]);
       every other operator sets [preserve_c_type = true] on its operands. *)
    (* gh-ocannl-1498: in a [uint4x32] slot the SOURCE precision of what renders there picks the
       conversion, so a rewrite that hands a child the wrapper's place -- a projection, an
       [Identity], a decided [Where], a unit or signed-zero identity, a [Where] branch or a
       homogeneous operand -- simplifies the child at the slot, where the renderer reads it, not at
       the child's own annotation ([mk_binop] annotates an embedded index at the index precision).
       Arithmetic at [uint4x32] has no rendering, so its folds are out of this rule's scope. *)
    let packed = match Ops.prec_family prec with Packed_integer -> true | _ -> false in
    let at_slot ((v, p) : scalar_arg) : scalar_arg = if packed then (v, prec) else (v, p) in
    (* A scope converts its value into its own precision before the slot converts it again; in a
       [uint4x32] slot, collapsing a scope of another precision would drop that step and re-key the
       conversion. *)
    let collapsible (id : scope_id) (v : scalar_t) =
      let scope_prec = Lazy.force id.tn.Tn.storage_prec in
      let exact_load =
        match v with
        | Get (tn, _) | Get_merge_buffer (tn, _) | Get_dynamic { tn; _ } ->
            Ops.widens_exactly ~from:(Lazy.force tn.Tn.storage_prec) ~to_:scope_prec
        | _ -> false
      in
      ((not packed) || Ops.equal_prec scope_prec prec)
      (* gh-ocannl-1788: a scope also rounds its value to its own precision. Collapsing it is exact
         only when the slot evaluates at that same precision, or when the value is a load whose
         storage precision the scope's widens exactly -- the rounding is then the identity.
         Otherwise a narrow scope collapsed into a wider slot would skip its rounding (a bfloat16
         cast read in a single sum, wherever the scope's local is declared narrow: the GPU backends,
         and cc under [narrow_compute_f32=false]), and a wide scope collapsed into a narrower slot
         would evaluate its arithmetic narrow. This clause covers a float scope; an integer scope
         has its own, last.

         gh-ocannl-1785 extends the rule to a float scope read where the slot evaluates at an
         INTEGER precision: collapsed, its arithmetic would be evaluated at the integer precision,
         every operand converted first ([(uchar)0.5 + (uchar)0.75] where the scope holds 1.25);
         kept, it is computed in float and converted once, where it is read. *)
      && ((not (Ops.is_float scope_prec && (Ops.is_float eval || Ops.is_integer eval)))
         || Ops.equal_prec scope_prec eval || exact_load)
      (* gh-ocannl-1785: an integer scope holding a float-valued value ({!float_valued}) rounds it
         to the scope's precision, as the materialized node's store would. Collapsed, the value
         would reach its consumer unrounded wherever the consumer computes in float -- under an
         operator following its operands, [3 * sqrt(8)] gives 8 where the scope gives [3 * 2] -- and
         the simplifier cannot see which kind of consumer the slot is. *)
      && (not (Ops.is_integer scope_prec && float_valued v))
      (* gh-ocannl-1866: the first clause's [equal_prec scope_prec eval] is a statement about the
         slot's annotation. A narrow slot can render wider ([compute_prec], which lowered code must
         not depend on: gh-ocannl-568), where it would read a collapsed cast unrounded while the
         materialized node holds the rounded value. So a narrowing read stays a scope on every
         backend, and {!C_syntax} rounds it. Only a read: narrow ARITHMETIC computes wide on purpose
         (gh-ocannl-517). *)
      && (not (narrowing_read ~scope_prec v))
      (* gh-ocannl-1958: agreeing precisions are not a typed value. Where the rendering is wider,
         the local's declaration is the conversion, and the arithmetic around a collapsed value
         would run wider. A truth converts exactly, so only a division can tell. *)
      && ((not (Ops.is_float scope_prec))
         || (renders_no_wider ~prec:scope_prec v && not (divided && int_typed v)))
      (* gh-ocannl-1884: an integer scope collapses only where the value provably stays the same. *)
      && ((not (Ops.is_integer scope_prec))
         || exact_load
         || integer_scope_exact ~ienv ~scope_prec ~eval v)
    in
    (* gh-ocannl-1769: an RNG conversion renders at the precision of the store holding it
       ({!is_rng_conversion}), and a scope body is a store at the scope's precision -- the one a
       virtualized packed uniform's lane-extract form ([instantiate_computations]) sized its lane
       index for. Collapsed into a store of another precision, the conversion would re-render there:
       another generator, and past a narrower-laned block an out-of-bounds lane read -- an f16 draw
       (8 lanes) collapsed into an f32 store read lanes 4..7 of a 4-lane block, garbage that x86/gcc
       turned into infinite losses. *)
    let rng_collapsible (id : scope_id) v =
      (not (mentions_rng_conversion v))
      || Option.exists render ~f:(Ops.equal_prec (Lazy.force id.tn.Tn.storage_prec))
    in
    let preserves_where_fold ~cond ~kept ~dropped =
      preserves_elision_types ~prec:eval kept dropped
      && ((not (mentions_rng_conversion (fst cond))) || mentions_rng_conversion (fst kept))
      && renders_no_wider_at_slot ~prec:eval (fst kept)
      && ((not (c_int_typed ~strict:false ~prec:eval (fst kept)))
         || c_int_typed ~strict:true ~prec:eval (fst dropped))
    in
    let preserve_where_arm ~orig ~simp =
      if
        preserves_scalar_replacement ~eval ~preserve_c_type:true ~orig:(fst orig)
          ~replacement:(fst simp)
      then simp
      else orig
    in
    let local_scope_body, llsc' =
      match llsc with
      | Local_scope opts ->
          (opts.body, Local_scope { opts with body = unflat_lines (nonempty_stmts opts.body) })
      | _ -> (Noop, llsc)
    in
    match llsc' with
    | Constant _ -> (llsc, prec)
    | Constant_bits _ -> (llsc, prec)
    (* gh-ocannl-1788: a leaf keeps its annotation. Re-annotating a load at its storage precision
       erased a request an as-written routine carried before codegen's exit gate could judge it
       ({!validate_operand_precisions}), and in a heterogeneous slot -- where the annotation is the
       evaluation precision -- it changed what the renderer computes. *)
    | Get _ -> (llsc, prec)
    | Get_dynamic { tn; idcs; dyn_axis; dyn_value } ->
        (* gh-343: defensive -- simplify runs before the one-hot rewrite, so this is unreachable in
           practice; still simplify the dynamic index sub-expression and never fold to a
           constant. *)
        (Get_dynamic { tn; idcs; dyn_axis; dyn_value = own dyn_value }, prec)
    (* Collapsing a single-assignment scope into the enclosing expression demotes its hoisted reads
       to in-expression reads, i.e. moves them relative to any sibling scope body's effects. That is
       unconditionally sound under scope purity (gh-ocannl-584, {!validate_scope_bodies}): sibling
       bodies touch only their own locals, so no read can observe where it was placed. *)
    (* The collapsed value takes the scope's place, so it keeps the scope's annotation: the
       semantics in a heterogeneous slot, and in a homogeneous one the slot's precision or the
       scope's -- the latter, when the two differ, describes neither the value nor the slot, which
       {!describe_operand_precisions} repairs downstream. *)
    | Local_scope { id; body = Set_local (id2, v); _ }
      when equal_scope_id id id2 && unreferenced_externally id && collapsible id v
           && rng_collapsible id v ->
        (fst (loop_scalar (v, Lazy.force id.tn.Tn.storage_prec)), prec)
    | Local_scope ({ id; body = Seq (Set_local (id1, v1), Set_local (id2, v2)); _ } as opts)
      when equal_scope_id id id1 && equal_scope_id id id2 && unreferenced_externally id
           && collapsible id v1 && rng_collapsible id v1 && rng_collapsible id v2 -> (
        match substitute_unrounded_local ~id ~value:v1 v2 with
        | Some result when collapsible id result ->
            (fst (loop_scalar (result, Lazy.force id.tn.Tn.storage_prec)), prec)
        | Some _ | None -> (Local_scope { opts with body = loop_proc local_scope_body }, prec))
    (* gh-ocannl-1975: a narrowing read the clause above refuses to collapse rounds in-expression,
       so the schedule's recognizers and the vectorizer see a read of the enclosing statement. Only
       a plain load, or a cast of one: what else [narrowing_read] accepts reaches no tile or lane,
       and stays the scope [C_syntax] pins. A [uint4x32] slot keys its conversion on what renders
       there, so it keeps the scope too. *)
    | Local_scope ({ id; body = Set_local (id2, v); _ } as opts)
      when equal_scope_id id id2 && unreferenced_externally id && (not packed)
           && narrowing_read ~scope_prec:(Lazy.force id.tn.Tn.storage_prec) v -> (
        let scope_prec = Lazy.force id.tn.Tn.storage_prec in
        match fst (own (v, scope_prec)) with
        | Get (tn, idcs) -> (Round_read (Read_get (tn, idcs), scope_prec), prec)
        | Round_read (r, t) -> (Round_read (Read_round (r, t), scope_prec), prec)
        | _ -> (Local_scope { opts with body = loop_proc local_scope_body }, prec))
    | Local_scope opts -> (Local_scope { opts with body = loop_proc local_scope_body }, prec)
    | Get_local _ -> (llsc, prec)
    | Get_merge_buffer _ -> (llsc, prec)
    | Round_read (r, t) ->
        let rec loop_read ~eval (r : read) : read =
          match r with
          | Read_constant _ | Read_constant_bits _ | Read_get _ | Read_local _ | Read_merge_buffer _
            ->
              r
          | Read_get_dynamic gd -> Read_get_dynamic { gd with dyn_value = own gd.dyn_value }
          | Read_round (inner, t') -> Read_round (loop_read ~eval:t' inner, t')
          | Read_local_scope opts -> (
              let v' =
                fst
                  (own
                     ( Local_scope
                         {
                           id = opts.id;
                           body = opts.body;
                           orig_indices = opts.orig_indices;
                           mint = opts.mint;
                         },
                       eval ))
              in
              (* gh-ocannl-2809, gh-ocannl-2871: a collapse the slot's precision permits (rounding
                 to the scope's own precision, say) can yield arithmetic, which cannot sit in a
                 [read]: keep the scope. *)
              match read_of_scalar v' with
              | Some r' -> r'
              | None -> Read_local_scope { opts with body = loop_proc opts.body })
        in
        (Round_read (loop_read ~eval:t r, t), prec)
    (* gh-ocannl-1468: an index embedded into a [uint4x32] slot stays an index. The renderer picks
       the conversion by its SOURCE precision -- [int32_to_uint4x32] spreads an index over four
       words, [double_to_uint4x32] copies a double's bit pattern -- so folding it to a [Constant]
       re-keys the conversion and changes the random bits drawn from it. Inlined beneath a threefry
       or materialized, a counter reaches this arm at its [uint4x32] slot (gh-ocannl-1498), so both
       placements keep the [int32] conversion every default random stream was drawn with. Into a
       scalar precision both conversions convert the index's value, so the fold stays there. *)
    | Embed_index (Fixed_idx _ | Sub_axis)
      when match Ops.prec_family prec with Packed_integer -> true | _ -> false ->
        (llsc, prec)
    (* gh-ocannl-2018: an index past an integer slot's range converts from an integer, modularly. A
       [Constant] would convert from a double, where that is undefined. *)
    | Embed_index (Fixed_idx i)
      when Ops.is_integer eval && not (Ops.integer_leaf_holds eval (Float.of_int i)) ->
        (llsc, prec)
    | Embed_index (Fixed_idx i) -> (Constant (Float.of_int i), prec)
    | Embed_index Sub_axis -> (Constant 0., prec)
    | Embed_index (Iterator _) -> (llsc, prec)
    | Embed_index (Affine _) -> (llsc, prec) (* Cannot simplify affine expressions to constants *)
    | Embed_index (Concat _) -> (llsc, prec) (* Cannot simplify concat to constants *)
    | Binop (Arg1, llv1, (discarded, _)) ->
        let v1 = loop_scalar (at_slot llv1) in
        (strip_or_pin_projection ~op:Ops.Arg1 ~kept_arg:v1 ~discarded, prec)
    | Binop (Arg2, (discarded, _), llv2) ->
        let v2 = loop_scalar (at_slot llv2) in
        (strip_or_pin_projection ~op:Ops.Arg2 ~kept_arg:v2 ~discarded, prec)
    (* gh-ocannl-1498: an RNG binop is never folded itself ([Ops.interpret_binop] has no reading of
       it on doubles), but its operands are simplified like any others. So a producer inlined
       beneath a threefry goes through the same rewrites as its materialized setter, whose
       right-hand side the [Set] arm simplifies at the node's own precision. Each operand is
       simplified into the slot the renderer converts it to: a threefry renders both operands at the
       slot's precision ([uint4x32] in well-typed code), the lane conversion each operand at the
       operand's own. *)
    | Binop
        ( ((Threefry4x32_crypto | Threefry4x32_light | Uint4x32_to_prec_uniform_lane) as op),
          (v1, prec1),
          (v2, prec2) ) ->
        let ps = operand_eval_precisions ~eval (Ops.Binop op) [| prec1; prec2 |] in
        ( Binop (op, own ~preserve_c_type:true (v1, ps.(0)), own ~preserve_c_type:true (v2, ps.(1))),
          prec )
    | Binop (ToPowOf, (Constant _, prec1), (Constant exponent, prec2))
      when Ops.is_float (Ops.promote_prec prec1 prec2)
           && Float.is_finite exponent && Float.is_integer exponent ->
        (* Host-float folding would multiply at f64, unlike the target's f32 helper for single and
           narrow storage. Keep integer powers for codegen so constants and materialized bases share
           the same multiplication and reciprocal rounding. *)
        (llsc, prec)
    (* gh-ocannl-1785: at an integer evaluation precision the renderer converts each constant
       operand to the integer precision first, so folding in double agrees with it only over
       integral constants -- [10 rem 2.83] would fold to 1.51 where [Mod] converts its operand and
       gives [10 % 2].

       gh-ocannl-2018: and only where a leaf can hold the result. [(uchar)300.0] is undefined, so a
       byte [200 + 100] stays an operator: the store converts its [int] 300 to 44, and [Min] reads
       300, which no wrapped fold would give. A uint32 [3 - 5] stays too, wrapping in the kernel. An
       out-of-range operand of arithmetic or a comparison needs no check: its conversion is
       undefined as written, so a fold to a value that fits is a refinement. An integer [Div]
       truncates, and a double quotient can round onto a neighboring integer, so it folds only where
       it divides exactly. *)
    | Binop (op, (Constant c1, _), (Constant c2, _))
      when Ops.is_integer eval
           && not
                (Float.is_integer c1 && Float.is_integer c2
                && Ops.integer_leaf_holds eval (Ops.interpret_binop op c1 c2)
                && ((not (Ops.equal_binop op Div)) || Float.(Stdlib.Float.rem c1 c2 = 0.))) ->
        (llsc, prec)
    | Binop (op, (Constant c1, _), (Constant c2, _)) ->
        (* Arithmetic is folded in double and rounded once, to its slot's precision by the closing
           walk at a narrow float (gh-ocannl-2046) and by the literal's parse otherwise. For
           operands representable at the target precision (f32, f16, bf16) that is the target's
           correctly rounded result: 53 >= 2p + 2 bits, so double rounding is innocuous. A constant
           that is not representable there is rounded once after folding, where a kernel would round
           each operand first. This includes a literal exposed by folding a decided [Where], [Arg1],
           [Arg2] or [Identity]. If [Where] survives, the closing walk rounds its arms before the
           kernel computes with them. Decline when folding would change an observable C type (e.g. a
           C-[int] comparison becoming a float literal under [Div] or beside a nonfinite literal at
           double, gh-ocannl-2946). *)
        let value =
          match op with
          | Cmplt | Cmple | Cmpeq | Cmpne | And | Or -> truth_value op c1 c2
          | Relu_gate | Satur01_gate ->
              Option.map (literal_gate_open ~prec:eval op c1) ~f:(fun open_ ->
                  if open_ then c2 else 0.)
          | _ -> Some (Ops.interpret_binop op c1 c2)
        in
        fold_constant value
    | Binop (ToPowOf, llv1, llv2) -> (
        let ps = operand_eval_precisions ~eval (Ops.Binop ToPowOf) [| snd llv1; snd llv2 |] in
        let v1 = at_precision ~preserve_c_type:true ps.(0) llv1 in
        let v2 = at_precision ~preserve_c_type:true ps.(1) llv2 in
        let result = (Binop (ToPowOf, v1, v2), prec) in
        match fp_algebra_step ~eval ~preserve_c_type licence result with
        | Some r -> (fst (loop_scalar r), prec)
        | None -> result)
    | Binop (op, llv1, llv2) -> (
        match strip_exact_identity llsc with
        | Some llv
          when preserves_scalar_replacement ~eval ~preserve_c_type ~orig:llsc ~replacement:(fst llv)
          ->
            (* Keep the replaced [Binop]'s annotation [prec] so heterogeneous consumers such as a
               [Where] condition keep evaluating at [prec] (gh-ocannl-2946). *)
            (fst (loop_scalar (at_slot llv)), prec)
        | Some _ | None -> (
            match fp_algebra_step ~eval ~preserve_c_type licence (llsc, prec) with
            | Some rewritten -> (fst (loop_scalar rewritten), prec)
            | None ->
                let ps = operand_eval_precisions ~eval (Ops.Binop op) [| snd llv1; snd llv2 |] in
                let child_preserve = match op with Ops.And | Ops.Or -> false | _ -> true in
                let v1 = at_precision ~preserve_c_type:child_preserve ps.(0) llv1 in
                let v2 = at_precision ~preserve_c_type:child_preserve ps.(1) llv2 in
                let result = (Binop (op, v1, v2), prec) in
                if
                  Ops.equal_binop op Ops.And
                  && is_pure_index_conjunction (fst result)
                  && index_comparisons_total ~ienv ~prec (fst result)
                  && ((not preserve_c_type)
                     || c_int_typed ~strict:true ~prec:eval (fst v1)
                        && c_int_typed ~strict:true ~prec:eval (fst v2))
                then
                  (* Two total pure comparisons yield 0/1; their product is an eager conjunction.
                     [Where] still gates its arms, so an unmatched solved index never reads a
                     tensor. *)
                  loop_scalar (Binop (Ops.Mul, v1, v2), prec)
                else if equal_scalar_arg llv1 v1 && equal_scalar_arg llv2 v2 then
                  (* At the rewriting fixpoint, try the interval-driven comparison fold. *)
                  match try_interval_fold ~ienv ~prec:eval ~preserve_c_type (fst result) with
                  | Some c -> (c, prec)
                  | None -> result
                else loop_scalar result))
    | Ternop
        (Where, ((Binop (Cmpeq, (Embed_index a, _), (Embed_index b, _)), _) as cond), then_, else_)
      when Indexing.equal_axis_index a b && preserves_where_fold ~cond ~kept:then_ ~dropped:else_ ->
        (* gh-133 Stage A: a repeated-symbol equality guard whose two embedded indices are
           syntactically identical is always taken; fold it to its then-branch when dropping the
           dead arm preserves integer-slot typing, C-type promotion, and store-width RNG pinning.
           Keep the replaced [Where]'s annotation [prec] so a heterogeneous consumer still evaluates
           the folded expression at [prec]. *)
        let orig = at_slot then_ in
        let v = preserve_where_arm ~orig ~simp:(loop_scalar orig) in
        (fst v, prec)
    | Ternop (op, llv1, llv2, llv3) ->
        (* A [Where]'s branches, and every operand of a homogeneous ternop, render at its slot. *)
        let ps = operand_eval_precisions ~eval (Ops.Ternop op) [| snd llv1; snd llv2; snd llv3 |] in
        let llv1 = match op with Ops.Where -> llv1 | _ -> at_slot llv1 in
        let llv2 = at_slot llv2 and llv3 = at_slot llv3 in
        let v1, v2, v3 =
          match op with
          | Ops.Where ->
              (* A condition is independent of an enclosing division, even at the same precision. *)
              let v1 =
                (* The store's RNG pin does not reach through [Where] into its condition. A backend
                   may widen even a matching narrow annotation to single, changing the generator and
                   leaving only four lanes. Keep the draw's own store through homogeneous children
                   such as [draw < 0.5] (gh-ocannl-3078). *)
                let render = if Ops.is_narrow_float ps.(0) then None else render in
                let simp = own ~render (fst llv1, ps.(0)) in
                if mentions_rng_conversion (fst llv1) && not (mentions_rng_conversion (fst simp))
                then llv1
                else simp
              in
              let v2 =
                preserve_where_arm ~orig:llv2 ~simp:(at_precision ~preserve_c_type:true ps.(1) llv2)
              in
              let v3 =
                preserve_where_arm ~orig:llv3 ~simp:(at_precision ~preserve_c_type:true ps.(2) llv3)
              in
              (v1, v2, v3)
          | Ops.FMA | Ops.Mul3 ->
              ( at_precision ~preserve_c_type:true ps.(0) llv1,
                at_precision ~preserve_c_type:true ps.(1) llv2,
                at_precision ~preserve_c_type:true ps.(2) llv3 )
        in
        let result = (Ternop (op, v1, v2, v3), prec) in
        if equal_scalar_arg llv1 v1 && equal_scalar_arg llv2 v2 && equal_scalar_arg llv3 v3 then
          match op with
          | Ops.Where -> (
              (* Decide a bare literal condition with {!literal_truth} (shared with [If],
                 gh-ocannl-3086) so non-integral float literals and narrow literals that round to
                 zero fold in one pass; every other condition uses interval analysis
                 ({!unanimous_truth}), settling any tensor-node bounds the decision consumed
                 (binding constraint 2). Fold to the taken branch provided dropping the dead arm and
                 the condition preserves integer-slot typing, C-type promotion, and store-width RNG
                 pinning, then revisit the kept branch under the enclosing slot's [preserve_c_type]
                 while keeping the replaced [Where]'s annotation [prec] for heterogeneous
                 consumers. *)
              let decision =
                match v1 with
                | Constant f, cprec
                  when (Ops.is_float cprec || Ops.is_integer cprec)
                       && not (constant_refused_by_close ~fp16_guarded ~prec:cprec f) ->
                    Option.map (literal_truth ~prec:cprec Ops.Cmpne f 0.) ~f:(fun taken ->
                        (taken, None))
                | Constant _, _ -> None
                | cnd, cprec ->
                    Option.map (unanimous_truth ~ienv ~prec:cprec cnd) ~f:(fun c ->
                        (Interval.definitely_true c.ival, Some c))
              in
              match decision with
              | None -> result
              | Some (taken, settled) ->
                  let kept, dropped = if taken then (v2, v3) else (v3, v2) in
                  if preserves_where_fold ~cond:v1 ~kept ~dropped then (
                    Option.iter settled ~f:settle_srcs;
                    (fst (loop_scalar kept), prec))
                  else result)
          | _ -> result
        else loop_scalar result
    | Unop (Identity, llsc) -> (fst (loop_scalar (at_slot llsc)), prec)
    (* Packed random bits have no float interpretation, even for a literal seed. *)
    | Unop (Uint4x32_to_prec_uniform1, (Constant _, _)) -> (llsc, prec)
    (* gh-ocannl-1785: at an integer evaluation precision a real-valued operator yields a float the
       renderer carries in float to its conversion point, where a folded [Constant] would be
       converted wherever it is read -- [2 * sin(1)] would fold its sine to 0.84 and render [2 *
       (uchar)0.84]. A non-integral operand is converted first by the renderer, unlike the fold. As
       for a binop, a leaf must also hold the result (gh-ocannl-2018): uint32 [Neg 3] compares above
       zero, where a fold to -3 compared below it. *)
    | Unop (op, (Constant c, _))
      when Ops.is_integer eval
           && (Ops.equal_integer_valuation (Ops.unop_integer_valuation op) Ops.Real_valued
              || (not (Float.is_integer c))
              || not (Ops.integer_leaf_holds eval (Ops.interpret_unop op c))) ->
        (llsc, prec)
    | Unop (op, (Constant c, _)) ->
        let value =
          match op with Not -> truth_value Ops.Cmpeq c 0. | _ -> Some (Ops.interpret_unop op c)
        in
        fold_constant value
    | Unop (op, llsc) ->
        let ps = operand_eval_precisions ~eval (Ops.Unop op) [| snd llsc |] in
        let child_preserve = match op with Ops.Not -> not (Ops.is_float eval) | _ -> true in
        let v = at_precision ~preserve_c_type:child_preserve ps.(0) llsc in
        let result = (Unop (op, v), prec) in
        if equal_scalar_arg llsc v then result else loop_scalar result
  in
  loop_proc ~ienv:(ienv_of_static_indices static_indices) llc

(* Constant closing (pass 2 of {!simplify_llc}): checks every constant against its evaluation slot's
   integer range and FP16 cutoff, and rounds narrow-float constants to their slot's precision. Reads
   nothing from {!fold_llc}. *)
let close_constants (llc : t) : t =
  (* gh-ocannl-2112: a constant is checked at the precision its slot evaluates it at, by the same
     discipline [fold_llc]'s [loop_scalar] simplifies under (gh-ocannl-1788): a store's value at its
     node's storage precision, kept by every homogeneous operator, while a heterogeneous slot (a
     [Where] condition, a dynamic index, a vector argument, a [Round_prec] or uint4x32 conversion
     operand) evaluates its operand at the operand's own annotation. An index bound -- [Stage]'s
     edge guard [Where (idx < extent, load, 0)], a launch or fringe guard -- is evaluated at index
     precision, so however far past the cutoff its extent lies it is no fp16 constant. The node's
     storage precision must be narrow as well: the refusal's remedy is to widen that node, which
     does nothing for a narrow slot inside a wide node's statement. [fp16_tn] is the node that check
     names: the statement's, or the inlined computation's within it; [None] in a guard. *)
  let check_fp16 fp16_tn ~eval c =
    match fp16_tn with
    | None -> ()
    | Some tn ->
        if
          Ops.exceeds_fp16_cutoff c && Ops.is_up_to_fp16 eval
          && Ops.is_up_to_fp16 (Lazy.force tn.Tn.storage_prec)
        then
          raise
          @@ Utils.User_error
               (Stdlib.Format.asprintf
                  "Constant %s is too big for FP16 aka. half precision, risk of overflow; increase \
                   precision of tensor node %a"
                  (Float.to_string c) Tn.Debug_name.pp (Tn.debug_name tn))
  in
  (* gh-ocannl-2085: at the same slot precision, and whatever the fp16 cutoff says, a constant whose
     conversion to a scalar integer [eval] is undefined is refused. [tn] is the statement's
     destination, the node a user acts on, and [scope] the innermost inlined computation. *)
  let check_constant ~tn ~scope ~eval c =
    if Option.is_some (Ops.integer_range eval) && not (Ops.integer_constant_converts eval c) then
      raise (Unrepresentable_integer_constant { tn; scope; prec = eval; value = c });
    check_fp16 (match scope with Some _ -> scope | None -> tn) ~eval c
  in
  (* gh-ocannl-2046: a constant is a value of its slot's precision. At a narrow float evaluation
     precision every GPU renderer converts the literal to it, and a materialized node's store rounds
     it, while a backend computing that format wider ([narrow_compute_f32] on cc, fp8 on Metal) kept
     it unrounded in a virtual node or in narrow arithmetic. Rounding here, after every fold, gives
     every backend and placement the one value, at no run-time cost: a folded constant is rounded
     once, the fold arm's documented choice, and rounding is idempotent, so a later simplify keeps
     it. The checks read the UNROUNDED value: a literal past fp16's range rounds to an infinity,
     which [Ops.exceeds_fp16_cutoff] passes on purpose (reduction identities, gh-ocannl-547). The
     fp16 cutoff reads the rounded value too, which is what a later simplify (a schedule's) sees: a
     literal just below the cutoff can round onto it, and accepting it here would refuse it
     there. *)
  let close_constant ~tn ~scope ~eval c =
    check_constant ~tn ~scope ~eval c;
    if Ops.is_narrow_float eval then (
      let rounded = Ops.round_to_prec eval c in
      check_fp16 (match scope with Some _ -> scope | None -> tn) ~eval rounded;
      Constant rounded)
    else Constant c
  in
  (* An integer exponent of a float power is no value of the slot: [C_syntax.integer_power_doc]
     renders it as repeated multiplication, so rounding it would change the operator (fp8 [x ** 9]
     would become [x ** 8]). It is still checked. *)
  let integer_exponent ~eval c = Ops.is_float eval && Float.is_finite c && Float.is_integer c in
  (* [within] is [Some dest] inside an inlined computation: the refusal still names the statement's
     destination [dest]. The walk checks each constant and returns the code with each constant at
     its slot's value. *)
  let rec round_proc ~within llc =
    let loop = round_proc ~within in
    let at_storage tn llsc =
      round_float ~tn:(Some tn) ~scope:None ~eval:(Lazy.force tn.Tn.storage_prec) llsc
    in
    match llc with
    (* No scalar child: the map only walks the statement children, in order. *)
    | Seq _ | For_loop _ | Tile_mma _ | Zero_out _ | Declare_local _ | Noop | Comment _
    | Staged_compilation _ | Workgroup_barrier ->
        map_stmt_bodies ~stmt:loop llc
    | Scan_loop ({ carried; body; _ } as scan_config) ->
        let carried =
          List.map carried ~f:(fun c -> { c with init = at_storage c.prev.tn c.init })
        in
        Scan_loop { scan_config with carried; body = loop body }
    | Set ({ tn; llsc; _ } as set) -> Set { set with llsc = at_storage tn llsc }
    | Set_dynamic ({ tn; dyn_value = v, p; llsc; _ } as set) ->
        let v = round_float ~tn:(Some tn) ~scope:None ~eval:p v in
        Set_dynamic { set with dyn_value = (v, p); llsc = at_storage tn llsc }
    | Set_from_vec ({ tn; vec_unop; arg = arg_scalar, p; _ } as set) ->
        let arg_scalar =
          if Ops.is_homogeneous_prec_vec_unop vec_unop then at_storage tn arg_scalar
          else round_float ~tn:(Some tn) ~scope:None ~eval:p arg_scalar
        in
        Set_from_vec { set with arg = (arg_scalar, p) }
    | Set_local (id, llsc) -> (
        match within with
        | Some dest ->
            Set_local
              ( id,
                round_float ~tn:dest ~scope:(Some id.tn)
                  ~eval:(Lazy.force id.tn.Tn.storage_prec)
                  llsc )
        | None -> Set_local (id, at_storage id.tn llsc))
    | If { cond = _, p; _ } ->
        (* A guard feeds no node: the fp16 check passes it, and it is rounded at its own precision,
           before the body. *)
        map_stmt_children ~stmt:loop ~scalar:(round_float ~tn:None ~scope:None ~eval:p) llc
  and round_float ~tn ~scope ~eval llsc =
    let loop = round_float ~tn ~scope ~eval in
    let own (v, p) = (round_float ~tn ~scope ~eval:p v, p) in
    let at_eval (v, p) = (loop v, p) in
    let operands op args =
      let ps = operand_eval_precisions ~eval op (Array.map args ~f:snd) in
      Array.mapi args ~f:(fun i (v, p) -> (round_float ~tn ~scope ~eval:ps.(i) v, p))
    in
    match llsc with
    | Constant c -> close_constant ~tn ~scope ~eval c
    | Constant_bits _ -> llsc (* An int64 literal: its integer conversions are defined. *)
    | Local_scope ({ body; _ } as opts) ->
        Local_scope { opts with body = round_proc ~within:(Some tn) body }
    | Ternop (op, v1, v2, v3) ->
        let vs = operands (Ops.Ternop op) [| v1; v2; v3 |] in
        Ternop (op, vs.(0), vs.(1), vs.(2))
    | Binop (Ops.ToPowOf, v1, (Constant c, p2)) when integer_exponent ~eval c ->
        check_constant ~tn ~scope ~eval c;
        Binop (Ops.ToPowOf, at_eval v1, (Constant c, p2))
    | Binop (op, v1, v2) ->
        let vs = operands (Ops.Binop op) [| v1; v2 |] in
        Binop (op, vs.(0), vs.(1))
    | Unop (op, v) -> Unop (op, (operands (Ops.Unop op) [| v |]).(0))
    (* An index converts from an integer, which is defined: only the fp16 check judges it. *)
    | Embed_index (Indexing.Fixed_idx i) ->
        check_fp16 (match scope with Some _ -> scope | None -> tn) ~eval (Float.of_int i);
        llsc
    | Get_dynamic ({ dyn_value; _ } as get) -> Get_dynamic { get with dyn_value = own dyn_value }
    | Round_read (r, t) -> Round_read (round_read ~tn ~scope ~eval:t r, t)
    | Embed_index _ | Get_local _ | Get_merge_buffer (_, _) | Get (_, _) -> llsc
  and round_read ~tn ~scope ~eval (r : read) : read =
    let own ((v, p) : scalar_arg) = (round_float ~tn ~scope ~eval:p v, p) in
    match r with
    | Read_constant c -> (
        match close_constant ~tn ~scope ~eval c with
        | Constant c' -> Read_constant c'
        | _ -> assert false)
    | Read_constant_bits _ | Read_local _ | Read_merge_buffer _ | Read_get _ -> r
    | Read_local_scope ({ body; _ } as opts) ->
        Read_local_scope { opts with body = round_proc ~within:(Some tn) body }
    | Read_get_dynamic ({ dyn_value; _ } as get) ->
        Read_get_dynamic { get with dyn_value = own dyn_value }
    | Read_round (inner, t) -> Read_round (round_read ~tn ~scope ~eval:t inner, t)
  in
  round_proc ~within:None llc

let simplify_llc static_indices llc = llc |> fold_llc static_indices |> close_constants

module For_low_level = struct
  let substitute_local_id_proc = substitute_local_id_proc
  let strip_projections = strip_projections
  let stored_read_prec = stored_read_prec
  let narrows_into = narrows_into
  let fold_read_roundings = fold_read_roundings
  let interval_fits_exact_in = interval_fits_exact_in
end
