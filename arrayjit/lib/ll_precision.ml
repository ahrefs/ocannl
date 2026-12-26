open Base
open Ll_ir
open Ll_ir.For_low_level

let operand_eval_precisions ~eval (op : Ops.op) precs =
  match (op, precs) with
  | Unop op, [| p |] -> [| (if Ops.is_homogeneous_prec_unop op then eval else p) |]
  | Binop op, [| p1; p2 |] ->
      if Ops.is_homogeneous_prec_binop op then [| eval; eval |] else [| p1; p2 |]
  | Ternop op, [| p1; p2; p3 |] -> (
      if Ops.is_homogeneous_prec_ternop op then [| eval; eval; eval |]
      else match op with Ops.Where -> [| p1; eval; eval |] | _ -> [| p1; p2; p3 |])
  | _ -> invalid_arg "Low_level.operand_eval_precisions: invalid number of operands"

let rec float_valued (llsc : scalar_t) =
  match llsc with
  | Unop (op, (v, _)) -> (
      match Ops.unop_integer_valuation op with
      | Real_valued -> true
      | Follows_operands -> float_valued v
      | Truth | Integer_only | Projection | Integer_table -> false)
  | Binop (op, (v1, _), (v2, _)) -> (
      match Ops.binop_integer_valuation op with
      | Real_valued -> true
      | Follows_operands -> float_valued v1 || float_valued v2
      | Projection -> (
          match Ops.binop_conditionality op with
          | Only_first -> float_valued v1
          | Only_second -> float_valued v2
          | Both_operands | Gated_second -> false)
      | Truth | Integer_only | Integer_table -> false)
  | Ternop (op, (v1, _), (v2, _), (v3, _)) -> (
      match (Ops.ternop_integer_valuation op, op) with
      | Follows_operands, Ops.Where -> float_valued v2 || float_valued v3
      | Follows_operands, _ -> float_valued v1 || float_valued v2 || float_valued v3
      | Real_valued, _ -> true
      | (Truth | Integer_only | Projection | Integer_table), _ -> false)
  | Local_scope _ | Get _ | Get_local _ | Get_dynamic _ | Get_merge_buffer _ | Round_read _
  | Constant _ | Constant_bits _ | Embed_index _ ->
      false

(* The RNG lane conversions pick both their result type and which of the 128 random bits they
   consume from the precision they are rendered at ([uint4x32_to_fp8_uniform_lane] is a different
   generator from [uint4x32_to_single_uniform_lane], not a rounding of it), so an expression
   carrying one renders at its target's storage precision. Anywhere in the expression, not just at
   its root: a narrow uniform is routinely consumed by further arithmetic. Not descended into
   [Local_scope], whose body renders at its own scope precision. Shared by [C_syntax]'s storage pin
   and [Schedule.Privatize]'s tile precision ({!accum_update_widens}). *)
let is_rng_conversion (llsc : scalar_t) =
  match llsc with
  | Binop (Ops.Uint4x32_to_prec_uniform_lane, _, _) | Unop (Ops.Uint4x32_to_prec_uniform1, _) ->
      true
  | _ -> false

let rec mentions_rng_conversion (llsc : scalar_t) =
  is_rng_conversion llsc
  ||
  match llsc with
  | Local_scope _ | Get_dynamic _ -> false
  | _ -> exists_scalar_children ~stmt:(Fn.const false) ~scalar:mentions_rng_conversion llsc

(* gh-ocannl-1739: the operand an arm that is never evaluated becomes -- a decided [Where]'s dead
   arm, a shut gate's gated operand. Annotated at the [Constant]'s own precision, which describes it
   in every slot (the renderer evaluates a homogeneous slot at the slot's precision, whatever the
   annotation says), so the elisions need no knowledge of the slot and all write one form. *)
let elided_operand : scalar_arg =
  let c = Constant 0. in
  (c, scalar_precision c)

(* The renderer can skip the second operand of these three homogeneous operators. A floating
   judgment must hold even under a backend that widens the evaluation precision. *)
let gate_shut ~decided ~prec op ((value, _) as gate) =
  match op with
  | Ops.And -> Option.equal Bool.equal (decided (value, prec)) (Some false)
  | Ops.Or -> Option.equal Bool.equal (decided (value, prec)) (Some true)
  | Ops.Relu_gate ->
      Option.equal Bool.equal
        (decided (Binop (Ops.Cmplt, (Constant 0., prec), gate), prec))
        (Some false)
  | _ -> false

(* A narrow slot can widen to single. Metal also evaluates double-annotated scalar guards at single
   precision, though it cannot store a double. *)
let eval_prec_candidates (prec : Ops.prec) : Ops.prec list =
  match prec with
  | Ops.Half_prec _ | Ops.Bfloat16_prec _ | Ops.Fp8_prec _ | Ops.Double_prec _ ->
      [ prec; Ops.single ]
  | Ops.Single_prec _ | Ops.Void_prec | Ops.Byte_prec _ | Ops.Uint16_prec _ | Ops.Int32_prec _
  | Ops.Uint32_prec _ | Ops.Int64_prec _ | Ops.Uint64_prec _ | Ops.Uint4x32_prec _ ->
      [ prec ]

(* gh-ocannl-3049: unlike arithmetic results, a truth cannot be rounded after the fold. Even a
   widened evaluation reads the narrow literal that [close_constants] would leave. A nonzero f32
   subnormal (including widened bf16) can flush to zero on Metal and under CUDA fast math. Leave
   that case to the device. Half and fp8 subnormals widen to normal f32. At an integer precision the
   device converts each constant first (truncating toward zero), so decline non-integral literals
   just like the unary and binary constant-fold arms (gh-ocannl-3074). *)
let literal_truth ~prec op x y =
  if Ops.is_integer prec && not (Float.is_integer x && Float.is_integer y) then None
  else
    let x = Ops.round_to_prec prec x and y = Ops.round_to_prec prec y in
    let candidate p =
      let round v =
        match p with Ops.Single_prec _ -> Int32.float_of_bits (Int32.bits_of_float v) | _ -> v
      in
      let x = round x and y = round y in
      let subnormal v = Float.(v <> 0. && abs v < 0x1p-126) in
      if Ops.equal_prec p Ops.single && (subnormal x || subnormal y) then None
      else Some Float.(Ops.interpret_binop op x y <> 0.)
    in
    match List.map (eval_prec_candidates prec) ~f:candidate with
    | Some b :: rest when List.for_all rest ~f:(Option.equal Bool.equal (Some b)) -> Some b
    | _ -> None

(* A unit payload exposes the gate predicate without rounding the payload being selected.
   [Interval.at_prec] alone widens non-integral literals to the whole line. *)
let literal_gate_open ~prec op x = literal_truth ~prec op x 1.

let const_in_open_unit prec c =
  Ops.is_float prec && Float.is_finite c
  && Option.equal Bool.equal (literal_gate_open ~prec Ops.Satur01_gate c) (Some true)

let gate_open ~decided ~prec op ((value, _) as gate) =
  match op with
  | Ops.And -> Option.equal Bool.equal (decided (value, prec)) (Some true)
  | Ops.Or -> Option.equal Bool.equal (decided (value, prec)) (Some false)
  | Ops.Relu_gate ->
      Option.equal Bool.equal
        (decided (Binop (Ops.Cmplt, (Constant 0., prec), gate), prec))
        (Some true)
  | Ops.Satur01_gate ->
      (match value with Constant c -> const_in_open_unit prec c | _ -> false)
      || Option.equal Bool.equal
           (decided (Binop (Ops.Cmplt, (Constant 0., prec), gate), prec))
           (Some true)
         && Option.equal Bool.equal
              (decided (Binop (Ops.Cmplt, gate, (Constant 1., prec)), prec))
              (Some true)
  | _ -> false

(* Whether the rendering at [prec] is no wider than [prec]'s C type: {!typed_at} but for
   {!int_typed}. *)
let rec renders_no_wider ~prec (value : scalar_t) =
  let fits ((v, _) : scalar_arg) = renders_no_wider ~prec v in
  let double = match prec with Ops.Double_prec _ -> true | _ -> false in
  match value with
  (* C99 [INFINITY], [(-INFINITY)], and [NAN] macros have type [float], not [double]
     ([C_syntax.c_float_literal]). *)
  | Constant c -> (not double) || Float.is_finite c
  | Constant_bits _ | Embed_index _ | Get _ | Get_dynamic _ | Get_merge_buffer _ | Get_local _
  | Local_scope _ | Round_read _ ->
      true
  | Unop ((Identity | Neg), a) -> fits a
  | Unop
      ( ( Relu | Satur01 | Exp | Log | Exp2 | Log2 | Sin | Cos | Sqrt | Trunc | Recip | Recip_sqrt
        | Not | Uint4x32_to_prec_uniform1 ),
        _ ) ->
      true
  | Unop (Tanh_approx, _) -> not double
  | Binop (Arg1, a, _) | Binop (Arg2, _, a) -> fits a
  | Binop ((Add | Sub | Mul | Div), a, b) -> fits a && fits b
  | Binop
      ( ( ToPowOf | Max | Min | Mod | Cmplt | Cmple | Cmpeq | Cmpne | Or | And | Relu_gate
        | Satur01_gate | Uint4x32_to_prec_uniform_lane ),
        _,
        _ ) ->
      true
  | Binop ((Threefry4x32_crypto | Threefry4x32_light), _, _) -> false
  | Ternop (Where, _, a, b) -> fits a && fits b
  | Ternop (Mul3, a, b, c) -> fits a && fits b && fits c
  | Ternop (FMA, _, _, _) -> true

(* C [int] (CUDA and HIP [bool]) whatever the precision it renders at: a truth, and arithmetic over
   nothing else. Metal renders a truth at a float precision as that precision's type
   (gh-ocannl-2729), so on Metal this is conservative there. Exact in every float, so rounding it is
   the identity, but C divides two of them as integers. *)
let rec int_typed = function
  | Binop ((Cmplt | Cmple | Cmpeq | Cmpne | Or | And), _, _) -> true
  | Unop ((Identity | Neg), (a, _)) | Binop (Arg1, (a, _), _) | Binop (Arg2, _, (a, _)) ->
      int_typed a
  | Binop ((Add | Sub | Mul | Div), (a, _), (b, _)) | Ternop (Where, _, (a, _), (b, _)) ->
      int_typed a && int_typed b
  | Ternop (Mul3, (a, _), (b, _), (c, _)) -> int_typed a && int_typed b && int_typed c
  | _ -> false

let typed_at ~prec value = renders_no_wider ~prec value && not (int_typed value)

(* Like {!int_typed}, extended for integer-precision operators whose C rendering stays [int] unless
   [C_syntax.integer_op] converts a float-valued operand back to [prec]: [Not] renders [(a == 0)],
   [Trunc]/[Relu]/[Satur01]/[Mod]/[Max]/[Min] preserve [int] operands, and
   [Relu_gate]/[Satur01_gate] pair their second operand with an [int] [0] on cc and Metal (while
   CUDA and HIP emit [0u]/[0ULL]/[0LL] for unsigned and 64-bit precisions). When [strict = false]
   ("may be C [int]"), those gates are included; when [strict = true] ("must be C [int] on every
   backend"), they are excluded so a cross-backend gate is never assumed to be C [int]. *)
let rec c_int_typed ~strict ~prec = function
  | Binop ((Cmplt | Cmple | Cmpeq | Cmpne | Or | And), (a, _), (b, _)) ->
      not (Ops.is_integer prec && (float_valued a || float_valued b))
  | Unop (Not, (a, _)) when Ops.is_integer prec -> not (float_valued a)
  | Unop ((Identity | Neg), (a, _)) | Binop (Arg1, (a, _), _) | Binop (Arg2, _, (a, _)) ->
      c_int_typed ~strict ~prec a
  | Unop ((Trunc | Relu | Satur01), (a, _)) when Ops.is_integer prec -> c_int_typed ~strict ~prec a
  | Binop ((Relu_gate | Satur01_gate), (a, _), (b, _)) when (not strict) && Ops.is_integer prec ->
      (not (float_valued a)) && c_int_typed ~strict ~prec b
  | Binop ((Add | Sub | Mul | Div), (a, _), (b, _)) | Ternop (Where, _, (a, _), (b, _)) ->
      c_int_typed ~strict ~prec a && c_int_typed ~strict ~prec b
  | Binop ((Mod | Max | Min), (a, _), (b, _)) when Ops.is_integer prec ->
      c_int_typed ~strict ~prec a && c_int_typed ~strict ~prec b
  | Ternop (Mul3, (a, _), (b, _), (c, _)) ->
      c_int_typed ~strict ~prec a && c_int_typed ~strict ~prec b && c_int_typed ~strict ~prec c
  | _ -> false

(* [C_syntax.integer_op] renders real-valued integer arithmetic at [int_math_prec] ([double] on f64
   backends), where [Tanh_approx] still renders as [tanhf] ([float]) on cc. Check [renders_no_wider]
   at [double] there so a [Where] promoting [Tanh_approx] to [double] is not collapsed. *)
let renders_no_wider_at_slot ~prec value =
  let eff_prec = if Ops.is_integer prec && float_valued value then Ops.double else prec in
  renders_no_wider ~prec:eff_prec value

let typed_at_slot ~prec value =
  renders_no_wider_at_slot ~prec value && not (c_int_typed ~strict:false ~prec value)

(* An erased operand -- a shut gate's second operand or a decided [Where]'s dead arm -- can still
   type enclosing integer arithmetic (when [prec] is an integer slot and the operand is
   [float_valued]), keep an expression's C type narrower than [prec] (since [elided_operand] is
   [Constant 0.], which renders typed at [prec] and would promote a C-[int] or [tanhf]-typed [Where]
   or integer [Relu_gate]/[Satur01_gate] to [prec]), or pin an enclosing store to its storage width
   ([mentions_rng_conversion], which descends into heterogeneous sub-expressions such as a [Where]
   condition and so is checked regardless of [prec]). Visit the operand normally when erasing it
   would lose any of these properties. *)
let preserves_elision_types ~prec ?(extra_rng = false) ?(where_arm = false) ?gate_op
    ((kept, _) : scalar_arg) ((dropped, _) : scalar_arg) =
  let preserves_int_float_prom =
    (not (Ops.is_integer prec)) || (not (float_valued dropped)) || float_valued kept
  in
  let preserves_rng =
    (not (mentions_rng_conversion dropped)) || extra_rng || mentions_rng_conversion kept
  in
  let preserves_c_type =
    if where_arm then typed_at_slot ~prec kept
    else
      match gate_op with
      | Some (Ops.Relu_gate | Ops.Satur01_gate) when Ops.is_integer prec && not (float_valued kept)
        ->
          not (c_int_typed ~strict:false ~prec dropped)
      | _ -> true
  in
  preserves_int_float_prom && preserves_rng && preserves_c_type

let walk_scalar_operands ?walk_conditional ~decided ~prec ~walk (value : scalar_t) =
  let walk_cond = Option.value walk_conditional ~default:walk in
  let at prec (value, ann) = (walk ~prec value, ann) in
  let at_cond prec (value, ann) = (walk_cond ~prec value, ann) in
  match value with
  | Ternop (op, ((_, pa) as a), ((_, pb) as b), ((_, pc) as c)) ->
      let slots = operand_eval_precisions ~eval:prec (Ops.Ternop op) [| pa; pb; pc |] in
      let a = at slots.(0) a in
      let selection = match op with Ops.Where -> decided (fst a, slots.(0)) | _ -> None in
      let b, c =
        match selection with
        | Some true ->
            let b = at slots.(1) b in
            let c =
              if
                preserves_elision_types ~prec:slots.(2) ~where_arm:true
                  ~extra_rng:(mentions_rng_conversion (fst a))
                  b c
              then elided_operand
              else at_cond slots.(2) c
            in
            (b, c)
        | Some false ->
            if
              preserves_elision_types ~prec:slots.(1) ~where_arm:true
                ~extra_rng:(mentions_rng_conversion (fst a))
                c b
            then (elided_operand, at slots.(2) c)
            else
              let b = at_cond slots.(1) b in
              (b, at slots.(2) c)
        | None -> (
            match Ops.ternop_conditionality op with
            | Ops.All_three ->
                let b = at slots.(1) b in
                (b, at slots.(2) c)
            | Ops.Cond_and_one_arm ->
                let b = at_cond slots.(1) b in
                (b, at_cond slots.(2) c))
      in
      Ternop (op, a, b, c)
  | Binop (op, ((_, pa) as a), ((_, pb) as b)) ->
      let slots = operand_eval_precisions ~eval:prec (Ops.Binop op) [| pa; pb |] in
      let a = at slots.(0) a in
      let b =
        if
          gate_shut ~decided ~prec:slots.(0) op a
          && preserves_elision_types ~prec:slots.(0) ~gate_op:op a b
        then elided_operand
        else
          match Ops.binop_conditionality op with
          | Ops.Gated_second -> at_cond slots.(1) b
          | Ops.Both_operands | Ops.Only_first | Ops.Only_second -> at slots.(1) b
      in
      Binop (op, a, b)
  | Unop (op, ((_, ann) as a)) ->
      let slots = operand_eval_precisions ~eval:prec (Ops.Unop op) [| ann |] in
      Unop (op, at slots.(0) a)
  | _ -> value

(* Shared operand-elision walk over [walk_scalar_operands] (audit LL-20): threads a caller-chosen
   loop environment ['env] via [~extend], evaluates each scalar at its slot precision, and drops
   never-evaluated operands decided by [~decided]. *)
let elide_operands_walk (type env) ?(drop_dead_loops = false) ?(strip_projections = false)
    ?(only_local_stmts = false) ~(extend : env -> Indexing.symbol -> from_:int -> to_:int -> env)
    ~(decided : env -> scalar_arg -> bool option) ~(init : env) (llc : t) : t =
  let rec stmt ~env (c : t) : t =
    match c with
    | Noop | Comment _ | Staged_compilation _ | Workgroup_barrier | Declare_local _ | Zero_out _ ->
        c
    | Seq (a, b) ->
        let a = stmt ~env a in
        let b = stmt ~env b in
        Seq (a, b)
    | For_loop { from_; to_; _ } when drop_dead_loops && to_ < from_ -> Noop
    | For_loop ({ index; from_; to_; body; _ } as fc) ->
        For_loop { fc with body = stmt ~env:(extend env index ~from_ ~to_) body }
    | Set_local (id, v) -> Set_local (id, scalar ~env ~prec:(tn_prec id.tn) v)
    | (Scan_loop _ | If _ | Set _ | Set_dynamic _ | Set_from_vec _ | Tile_mma _)
      when only_local_stmts ->
        c
    | Scan_loop ({ index; from_; to_; carried; body; _ } as sc) ->
        let carried =
          List.map carried ~f:(fun cr ->
              { cr with init = scalar ~env ~prec:(tn_prec cr.prev.tn) cr.init })
        in
        let body = stmt ~env:(extend env index ~from_ ~to_) body in
        Scan_loop { sc with carried; body }
    | Set ({ tn; llsc; _ } as set) -> Set { set with llsc = scalar ~env ~prec:(tn_prec tn) llsc }
    | Set_dynamic ({ tn; dyn_value; llsc; _ } as set) ->
        let dyn_value = own ~env dyn_value in
        let llsc = scalar ~env ~prec:(tn_prec tn) llsc in
        Set_dynamic { set with dyn_value; llsc }
    | Set_from_vec ({ arg = a; _ } as set) -> Set_from_vec { set with arg = own ~env a }
    | If { cond; body } ->
        let cond = own ~env cond in
        let body = stmt ~env body in
        If { cond; body }
    | Tile_mma ({ fallback; _ } as tm) -> Tile_mma { tm with fallback = stmt ~env fallback }
  and own ~env ((sc, ann) : scalar_arg) : scalar_arg = (scalar ~env ~prec:ann sc, ann)
  and read ~env (r : read) : read =
    match r with
    | Read_constant _ | Read_constant_bits _ | Read_get _ | Read_local _ | Read_merge_buffer _ -> r
    | Read_get_dynamic ({ dyn_value; _ } as g) ->
        Read_get_dynamic { g with dyn_value = own ~env dyn_value }
    | Read_local_scope ({ body; _ } as scope) ->
        Read_local_scope { scope with body = stmt ~env body }
    | Read_round (inner, t) -> Read_round (read ~env inner, t)
  and scalar ~env ~prec (sc : scalar_t) : scalar_t =
    match sc with
    | Constant _ | Constant_bits _ | Embed_index _ | Get _ | Get_local _ | Get_merge_buffer _ -> sc
    | Get_dynamic ({ dyn_value; _ } as g) -> Get_dynamic { g with dyn_value = own ~env dyn_value }
    | Local_scope ({ body; _ } as scope) -> Local_scope { scope with body = stmt ~env body }
    | Round_read (r, t) -> Round_read (read ~env r, t)
    | Binop (Arg1, (a, _), _) when strip_projections -> scalar ~env ~prec a
    | Binop (Arg2, _, (a, _)) when strip_projections -> scalar ~env ~prec a
    | Ternop _ | Binop _ | Unop _ ->
        walk_scalar_operands ~decided:(decided env) ~prec
          ~walk:(fun ~prec s -> scalar ~env ~prec s)
          sc
  in
  stmt ~env:init llc

module For_low_level = struct
  let gate_shut = gate_shut
  let eval_prec_candidates = eval_prec_candidates
  let literal_truth = literal_truth
  let literal_gate_open = literal_gate_open
  let gate_open = gate_open
  let renders_no_wider = renders_no_wider
  let int_typed = int_typed
  let c_int_typed = c_int_typed
  let renders_no_wider_at_slot = renders_no_wider_at_slot
  let typed_at_slot = typed_at_slot
  let preserves_elision_types = preserves_elision_types
  let walk_scalar_operands = walk_scalar_operands
  let elide_operands_walk = elide_operands_walk
end
