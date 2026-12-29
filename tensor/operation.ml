(** Computational primitives for neural networks, integrating [Tensor] with [Assignments]. *)

open Base
module Asgns = Assignments
module Idx = Ir.Indexing
module Tn = Ir.Tnode

let _get_local_debug_runtime = Utils.get_local_debug_runtime

(* [operation.ml] has no [.mli]; each [open struct] keeps a helper no other module uses out of
   [Operation]'s implicit interface. *)
open struct
  (* What [%cd] generates names [Ir.Assignments]; [Assignments] is this package's, above [Ir]. *)
  module Ir = struct
    include Ir
    module Assignments = Assignments
  end

  let grad t = (Option.value_exn ~here:[%here] ~message:"No-gradient tensor" t.Tensor.diff).grad
end

(* There is no host copy on a tensor node (gh-ocannl-333): value access is an on-demand,
   context-mediated device-to-host transfer. The [At] accessors therefore take an explicit
   [(context, tensor)] pair. Setters return the updated context (it carries initialized-node
   tracking); discard it when writing to an already-initialized node. *)
module At = struct
  (** Get the value at the given indices: [At.((ctx, t).@{idx})]. *)
  let ( .@{} ) (ctx, t) idx = Context.get_value ctx t.Tensor.value idx

  let ( .@%{} ) (ctx, t) idx = Context.get_value ctx (grad t) idx

  (** Set the value at the given indices: [At.((ctx, t).@{idx} <- v)]; returns the updated context.
  *)
  let ( .@{}<- ) (ctx, t) idx v = Context.set_value ctx t.Tensor.value idx v

  let ( .@%{}<- ) (ctx, t) idx v = Context.set_value ctx (grad t) idx v

  (** Get the value at the given index from a single-axis shape tensor. *)
  let ( .@[] ) (ctx, t) indx = Context.get_value ctx t.Tensor.value [| indx |]

  let ( .@%[] ) (ctx, t) indx = Context.get_value ctx (grad t) [| indx |]

  (** Set the value at the given index for a single-axis shape tensor; returns the updated context.
  *)
  let ( .@[]<- ) (ctx, t) indx v = Context.set_value ctx t.Tensor.value [| indx |] v

  let ( .@%[]<- ) (ctx, t) indx v = Context.set_value ctx (grad t) [| indx |] v
end

module Initial_NTDSL = struct
  let term = Tensor.term ~grad_spec:Prohibit_grad
  let number = Tensor.number ~grad_spec:Prohibit_grad
  let ndarray = Tensor.ndarray ~grad_spec:Prohibit_grad

  module O = struct end
end

(** Helper to compute compose_op: if spec is provided, use Einsum; otherwise use Pointwise_bin. *)
let compose_op_of_spec ?spec ?spec_source ?(capture_dims = []) () : Shape.compose_type =
  match spec with
  | None -> Pointwise_bin
  | Some s -> Einsum (Shape.einsum_spec ?source:spec_source s, capture_dims)

open struct
  (** Helper to compute transpose_op: if spec is provided, use Permute; otherwise use Pointwise_un.
  *)
  let transpose_op_of_spec ?spec ?(capture_dims = []) () : Shape.transpose_type =
    match spec with None -> Pointwise_un | Some s -> Permute (Shape.einsum_spec s, capture_dims)
end

let add ?spec ?spec_source ?(capture_dims = []) =
  let module NTDSL = Initial_NTDSL in
  let%cd op_asn ~t ~t1 ~t2 ~projections = v =:+ v1 + v2 in
  let%cd grad_asn ~t:_ ~g ~t1 ~t2 ~projections =
    g1 =+ g;
    g2 =+ g
  in
  Tensor.binop ~op_label:"+"
    ~compose_op:(compose_op_of_spec ?spec ?spec_source ~capture_dims ())
    ~op_asn ~grad_asn

let sub ?spec ?(capture_dims = []) =
  let module NTDSL = Initial_NTDSL in
  let%cd op_asn ~t ~t1 ~t2 ~projections = v =:+ v1 - v2 in
  let%cd grad_asn ~t:_ ~g ~t1 ~t2 ~projections =
    g1 =+ g;
    g2 =- g
  in
  Tensor.binop ~op_label:"-"
    ~compose_op:(compose_op_of_spec ?spec ~capture_dims ())
    ~op_asn ~grad_asn

open struct
  let mul compose_op ~op_asn =
    let module NTDSL = Initial_NTDSL in
    let%cd grad_asn ~t:_ ~g ~t1 ~t2 ~projections =
      g1 =+ g * v2;
      g2 =+ v1 * g
    in
    Tensor.binop ~compose_op ~op_asn ~grad_asn
end

let pointmul ?spec ?spec_source ?(capture_dims = []) =
  let module NTDSL = Initial_NTDSL in
  let%cd op_asn ~t ~t1 ~t2 ~projections = v =:+ v1 * v2 in
  mul (compose_op_of_spec ?spec ?spec_source ~capture_dims ()) ~op_asn ~op_label:"*."

(* N1: AxB, N2 BxC, v: AxC, A: output of N1, B: input/output of N1/N2, C: input of N2. Although the
   matrix algebra would require that we insert additional transposes in gradient multiplies: AxB =
   AxC * CxB = AxC * (BxC)^T -> N1g += Ng * N2v^T, BxC = BxA * AxC = (AxB)^T * AxC -> N2g += N1v^T *
   Ng, in our setup there is no transposing to do, since the projections produce correct indices for
   their corresponding matrices. *)

let matmul =
  let module NTDSL = Initial_NTDSL in
  let%cd op_asn ~t ~t1 ~t2 ~projections = v =:+ v1 * v2 in
  mul Compose ~op_asn ~op_label:"*"

open struct
  module NDO_before_pow = struct
    let ( *. ) t1 t2 = pointmul ~grad_spec:Prohibit_grad t1 t2 ()
    let ( !. ) f = Tensor.number ~grad_spec:Prohibit_grad f
    let ( - ) t1 t2 = sub ~grad_spec:Prohibit_grad t1 t2 ()
  end
end

open struct
  let is_prohibit_grad = function Some Tensor.Prohibit_grad -> true | _ -> false
end

let rec pointpow ?spec ?(capture_dims = []) ?grad_spec p t1 : Tensor.op_fun =
  let module NTDSL = struct
    include Initial_NTDSL

    module O = struct
      include NDO_before_pow

      let ( **. ) base exp = pointpow ~grad_spec:Tensor.Prohibit_grad exp base ()
    end
  end in
  let p_t = NTDSL.number p in
  let%cd op_asn ~t ~t1 ~t2 ~projections = v =:+ v1 ** v2 ~projections in

  let%cd grad_asn =
    if is_prohibit_grad grad_spec then fun ~t:_ ~g:_ ~t1:_ ~t2:_ ~projections:_ -> Asgns.empty_comp
    else if Float.equal p 2.0 then fun ~t:_ ~g ~t1 ~t2:_ ~projections -> g1 =+ p_t *. t1 * g
    else if Float.equal p 1.0 then fun ~t:_ ~g ~t1 ~t2:_ ~projections -> g1 =+ g
    else fun ~t:_ ~g ~t1 ~t2:_ ~projections -> g1 =+ p_t *. (t1 **. (p -. 1.)) * g
  in
  Tensor.binop
    ~compose_op:(compose_op_of_spec ?spec ~capture_dims ())
    ~op_asn ~grad_asn t1 p_t ?grad_spec ~op_label:"**."

open struct
  module NDO_before_div = struct
    include NDO_before_pow

    let ( **. ) base exp = pointpow ~grad_spec:Tensor.Prohibit_grad exp base ()
  end

  module NTDSL_before_div = struct
    include Initial_NTDSL
    module O = NDO_before_div
  end
end

let rec pointdiv ?spec ?(capture_dims = []) ?grad_spec t1 t2 : Tensor.op_fun =
  let module NTDSL = NTDSL_before_div in
  let%cd op_asn ~t ~t1 ~t2 ~projections = v =:+ v1 / v2 in
  let grad_asn ~t ~g ~t1 ~t2 ~projections =
    let temporary label shape =
      let tmp = NTDSL.term ~label:[ label ] () in
      Shape.infer_equal tmp.shape shape;
      (* A raw assignment does not link precisions. Follow the quotient even if its precision will
         only be settled by a later consumer. *)
      Tn.update_infer_prec tmp.value t.Tensor.value.storage_prec;
      tmp
    in
    let%cd numerator ~projections = g1 =+ g / v2 in
    let denominator =
      match (t2.Tensor.diff, spec) with
      | None, _ -> Asgns.empty_comp
      | Some _, None ->
          (* Reuse the quotient to avoid overflowing 1/y². A derived tensor keeps the result's batch
             row open during inference. The rank-zero sign adds no output axis. *)
          let minus_one =
            NTDSL.term ~fetch_op:(Constant (-1.)) ~batch_dims:[] ~input_dims:[] ~output_dims:[] ()
          in
          let negated = NTDSL.O.(minus_one *. t2) in
          let slope_lhs = pointdiv ~grad_spec:Tensor.Prohibit_grad t negated () in
          let%cd update ~projections = g2 =+ g * slope_lhs in
          update ~projections
      | Some _, Some _ ->
          (* A spec may reduce the quotient. Form x * (1/y²) before multiplying by g so a large
             upstream gradient cannot overflow an intermediate g * (x/y). In FP32, 1/y² overflows
             below |y| ≈ 2^-64, whereas the old y² rounded to zero below about 2^-75. *)
          let inverse_rhs2 = temporary "inverse_rhs2" t2.shape in
          let inverse_square_rhs2 = temporary "inverse_square_rhs2" t2.shape in
          let%cd update ~projections =
            inverse_rhs2 =: recip t2 ~logic:".";
            inverse_square_rhs2 =: inverse_rhs2 / t2 ~logic:".";
            g2 =- mul3 v1 inverse_square_rhs2 g
          in
          update ~projections
    in
    Asgns.sequence [ numerator ~projections; denominator ]
  in

  Tensor.binop
    ~compose_op:(compose_op_of_spec ?spec ~capture_dims ())
    ~op_asn ~grad_asn ?grad_spec t1 t2 ~op_label:"/."

let relu ?spec ?(capture_dims = []) =
  let module NTDSL = Initial_NTDSL in
  let%cd op_asn ~t ~t1 ~projections = v =:+ relu v1 in
  let%cd grad_asn ~t:_ ~g ~t1 ~projections = g1 =+ relu_gate (v1, g) in
  Tensor.unop ~op_label:"relu"
    ~transpose_op:(transpose_op_of_spec ?spec ~capture_dims ())
    ~op_asn ~grad_asn

let sat01 ?spec ?(capture_dims = []) =
  let module NTDSL = Initial_NTDSL in
  let%cd op_asn ~t ~t1 ~projections = v =:+ sat01 v1 in
  let%cd grad_asn ~t:_ ~g ~t1 ~projections = g1 =+ sat01_gate (v1, g) in
  Tensor.unop ~op_label:"sat01"
    ~transpose_op:(transpose_op_of_spec ?spec ~capture_dims ())
    ~op_asn ~grad_asn

let exp ?spec ?(capture_dims = []) =
  let module NTDSL = Initial_NTDSL in
  let%cd op_asn ~t ~t1 ~projections = v =:+ exp v1 in
  let%cd grad_asn ~t ~g ~t1 ~projections = g1 =+ g * t in
  Tensor.unop ~op_label:"exp"
    ~transpose_op:(transpose_op_of_spec ?spec ~capture_dims ())
    ~op_asn ~grad_asn

let log ?spec ?(capture_dims = []) =
  let module NTDSL = Initial_NTDSL in
  let%cd op_asn ~t ~t1 ~projections = v =:+ log v1 in
  let%cd grad_asn ~t:_ ~g ~t1 ~projections = g1 =+ g / v1 in
  Tensor.unop ~op_label:"log"
    ~transpose_op:(transpose_op_of_spec ?spec ~capture_dims ())
    ~op_asn ~grad_asn

open struct
  let log_2 = Float.log 2.0
end

let exp2 ?spec ?(capture_dims = []) =
  let module NTDSL = NTDSL_before_div in
  let%cd op_asn ~t ~t1 ~projections = v =:+ exp2 v1 in
  let%cd grad_asn ~t ~g ~t1 ~projections = g1 =+ g * (!.log_2 *. t) in
  Tensor.unop ~op_label:"exp2"
    ~transpose_op:(transpose_op_of_spec ?spec ~capture_dims ())
    ~op_asn ~grad_asn

let log2 ?spec ?(capture_dims = []) =
  let module NTDSL = NTDSL_before_div in
  let%cd op_asn ~t ~t1 ~projections = v =:+ log2 v1 in
  let%cd grad_asn ~t:_ ~g ~t1 ~projections = g1 =+ g / (t1 *. !.log_2) in
  Tensor.unop ~op_label:"log2"
    ~transpose_op:(transpose_op_of_spec ?spec ~capture_dims ())
    ~op_asn ~grad_asn

let rec sin ?spec ?(capture_dims = []) ?grad_spec =
  let module NTDSL = NTDSL_before_div in
  let%cd op_asn ~t ~t1 ~projections = v =:+ sin v1 in
  let%cd grad_asn ~t:_ ~g ~t1 ~projections =
    g1 =+ g * (cos ?grad_spec:(Some Tensor.Prohibit_grad)) t1 ()
  in

  Tensor.unop ?grad_spec
    ~transpose_op:(transpose_op_of_spec ?spec ~capture_dims ())
    ~op_asn ~grad_asn ~op_label:"sin"

and cos ?spec ?(capture_dims = []) ?grad_spec : Tensor.t -> Tensor.op_fun =
  let module NTDSL = NTDSL_before_div in
  let%cd op_asn ~t ~t1 ~projections = v =:+ cos v1 in
  let%cd grad_asn ~t:_ ~g ~t1 ~projections =
    g1 =+ g * (-1 *. (sin ?grad_spec:(Some Tensor.Prohibit_grad)) t1 ())
  in
  fun t ->
    Tensor.unop ?grad_spec
      ~transpose_op:(transpose_op_of_spec ?spec ~capture_dims ())
      ~op_asn ~grad_asn t ~op_label:"cos"

let sqrt ?spec ?(capture_dims = []) =
  let module NTDSL = NTDSL_before_div in
  let%cd op_asn ~t ~t1 ~projections = v =:+ sqrt v1 in
  let%cd grad_asn ~t ~g ~t1 ~projections = g1 =+ g / (2 *. t) in
  Tensor.unop ~op_label:"sqrt"
    ~transpose_op:(transpose_op_of_spec ?spec ~capture_dims ())
    ~op_asn ~grad_asn

let recip ?spec ?(capture_dims = []) =
  let module NTDSL = NTDSL_before_div in
  let%cd op_asn ~t ~t1 ~projections = v =:+ recip v1 in
  let%cd grad_asn ~t ~g ~t1 ~projections = g1 =+ g * (-1 *. (t **. 2)) in
  Tensor.unop ~op_label:"recip"
    ~transpose_op:(transpose_op_of_spec ?spec ~capture_dims ())
    ~op_asn ~grad_asn

let recip_sqrt ?spec ?(capture_dims = []) =
  let module NTDSL = NTDSL_before_div in
  let%cd op_asn ~t ~t1 ~projections = v =:+ recip_sqrt v1 in
  let%cd grad_asn ~t ~g ~t1 ~projections = g1 =+ g * (-0.5 *. (t **. 3)) in
  Tensor.unop ~op_label:"recip_sqrt"
    ~transpose_op:(transpose_op_of_spec ?spec ~capture_dims ())
    ~op_asn ~grad_asn

let tanh ?spec ?(capture_dims = []) =
  let module NTDSL = NTDSL_before_div in
  let%cd op_asn ~t ~t1 ~projections = v =:+ tanh v1 in
  let%cd grad_asn ~t ~g ~t1 ~projections = g1 =+ g * (1 - (t **. 2)) in
  Tensor.unop ~op_label:"tanh"
    ~transpose_op:(transpose_op_of_spec ?spec ~capture_dims ())
    ~op_asn ~grad_asn

let neg ?spec ?(capture_dims = []) =
  let module NTDSL = NTDSL_before_div in
  let%cd op_asn ~t ~t1 ~projections = v =:+ neg v1 in
  let%cd grad_asn ~t:_ ~g ~t1 ~projections = g1 =+ neg g in
  Tensor.unop ~op_label:"neg"
    ~transpose_op:(transpose_op_of_spec ?spec ~capture_dims ())
    ~op_asn ~grad_asn

(** An identity operation whose sole purpose is to give the result a tensor node distinct from the
    argument's: the assignment-level precision conversion then happens between the two nodes when
    their precisions differ. This is the "cast twin" primitive of the mixed-precision recipes
    (gh-ocannl-492): pin the result at a reduced precision to make it a low-precision copy of an f32
    master weight; the gradient accumulates back through the cast, widening (e.g. f16 -> f32) at the
    accumulating assignment. Where the cast narrows, a read of the result gives the rounded value
    whether the node is virtual or materialized, even where the compute precision is wider than the
    node's (gh-ocannl-1866). A cast to the precision its argument already has is the identity, and
    rounds nothing (gh-ocannl-1965). *)
let cast ?spec ?(capture_dims = []) =
  let module NTDSL = Initial_NTDSL in
  let%cd op_asn ~t ~t1 ~projections = v =:+ id v1 in
  let%cd grad_asn ~t:_ ~g ~t1 ~projections = g1 =+ id g in
  Tensor.unop ~op_label:"cast"
    ~transpose_op:(transpose_op_of_spec ?spec ~capture_dims ())
    ~op_asn ~grad_asn

(** An identity operation whose result's rows resolve at the use site (gh-ocannl-544): the result
    widens to what its consumers demand, and the argument broadcasts into it. Operation results
    otherwise close down to their arguments' shapes, so this is the explicit request for use-site
    widening — e.g. [stretch !.1.0] is a shape-inferred constant 1 usable as an einsum operand of
    any shape (formerly spelled [0.5 + 0.5]). *)
let stretch ?spec ?(capture_dims = []) =
  let module NTDSL = Initial_NTDSL in
  let%cd op_asn ~t ~t1 ~projections = v =:+ id v1 in
  let%cd grad_asn ~t:_ ~g ~t1 ~projections = g1 =+ id g in
  fun ?grad_spec
    t1
    ?label
    ?node_label
    ?top_down_prec
    ?batch_dims
    ?batch_axes
    ?input_dims
    ?output_dims
    ?input_axes
    ?output_axes
    ?deduced
    ()
  ->
    let result =
      Tensor.unop ~op_label:"stretch"
        ~transpose_op:(transpose_op_of_spec ?spec ~capture_dims ())
        ~op_asn ~grad_asn ?grad_spec t1 ?label ?node_label ?top_down_prec ?batch_dims ?batch_axes
        ?input_dims ?output_dims ?input_axes ?output_axes ?deduced ()
    in
    Shape.set_resolve_at_use result.Tensor.shape;
    result

let not ?spec ?(capture_dims = []) =
  let module NTDSL = Initial_NTDSL in
  let%cd op_asn ~t ~t1 ~projections = v =:+ not v1 in
  let%cd grad_asn ~t:_ ~g:_ ~t1:_ ~projections:_ = Asgns.empty_comp in
  Tensor.unop ~op_label:"not"
    ~transpose_op:(transpose_op_of_spec ?spec ~capture_dims ())
    ~op_asn ~grad_asn

open struct
  (* The body shared by the two uint4x32-to-precision converters; [unop] is the converter's
     operation with its [%cd] primitive and shape logic, awaiting its operand. *)
  let uint4x32_to_prec_conversion (unop : Tensor.t -> Tensor.op_fun) t1 ?label ?node_label
      ?top_down_prec ?batch_dims ?batch_axes ?input_dims ?output_dims ?input_axes ?output_axes
      ?deduced () =
    (* Ignore what the caller says, since we must learn the precision from the outside. *)
    ignore (top_down_prec : bool option);
    Tensor.update_operand_prec t1 Ir.Ops.uint4x32;
    let result =
      (* Modifying the label would cause identifier pollution. *)
      unop ?label ?node_label ~top_down_prec:true t1 ?batch_dims ?batch_axes ?input_dims
        ?output_dims ?input_axes ?output_axes ?deduced ()
    in
    (* A sampler's result resolves at its use site (gh-ocannl-544): a random draw must fill whatever
       shape the context demands — closing it down and broadcasting would repeat random values along
       the broadcast axes. *)
    Shape.set_resolve_at_use result.Tensor.shape;
    result
end

let uint4x32_to_prec_uniform ?grad_spec =
  let module NTDSL = Initial_NTDSL in
  let%cd op_asn ~t ~t1 ~projections = v =: uint4x32_to_prec_uniform v1 in
  let%cd grad_asn ~t:_ ~g:_ ~t1:_ ~projections:_ = Asgns.empty_comp in
  uint4x32_to_prec_conversion
    (Tensor.unop ?op_label:None ~transpose_op:Shape.Uint4x32_to_prec ~op_asn ~grad_asn ?grad_spec)

let uint4x32_to_prec_uniform1 ?grad_spec =
  let module NTDSL = Initial_NTDSL in
  let%cd op_asn ~t ~t1 ~projections = v =: uint4x32_to_prec_uniform1 v1 in
  let%cd grad_asn ~t:_ ~g:_ ~t1:_ ~projections:_ = Asgns.empty_comp in
  uint4x32_to_prec_conversion
    (Tensor.unop
       ?op_label:None
         (* The argument's shape must EQUAL the result's: with [Pointwise_un] the random bits tensor
            could close smaller than the result and broadcast, repeating random values along the
            broadcast axes (few unique values in inferred-shape params). The batch and input rows
            are left implicit (shared context ellipsis), so they remain safe to close to empty rows
            when nothing constrains them. *)
       ~transpose_op:(Permute (Shape.einsum_spec "..b.. => ..b..", []))
       ~op_asn ~grad_asn ?grad_spec)

let lt ?spec ?(capture_dims = []) =
  let module NTDSL = Initial_NTDSL in
  let%cd op_asn ~t ~t1 ~t2 ~projections = v =:+ (v1 < v2) in
  let%cd grad_asn ~t:_ ~g:_ ~t1:_ ~t2:_ ~projections:_ = Asgns.empty_comp in
  Tensor.binop ~op_label:"<"
    ~compose_op:(compose_op_of_spec ?spec ~capture_dims ())
    ~op_asn ~grad_asn

let le ?spec ?(capture_dims = []) =
  let module NTDSL = Initial_NTDSL in
  let%cd op_asn ~t ~t1 ~t2 ~projections = v =:+ (v1 <= v2) in
  let%cd grad_asn ~t:_ ~g:_ ~t1:_ ~t2:_ ~projections:_ = Asgns.empty_comp in
  Tensor.binop ~op_label:"<="
    ~compose_op:(compose_op_of_spec ?spec ~capture_dims ())
    ~op_asn ~grad_asn

let eq ?spec ?(capture_dims = []) =
  let module NTDSL = Initial_NTDSL in
  let%cd op_asn ~t ~t1 ~t2 ~projections = v =:+ (v1 = v2) in
  let%cd grad_asn ~t:_ ~g:_ ~t1:_ ~t2:_ ~projections:_ = Asgns.empty_comp in
  Tensor.binop ~op_label:"="
    ~compose_op:(compose_op_of_spec ?spec ~capture_dims ())
    ~op_asn ~grad_asn

let ne ?spec ?(capture_dims = []) =
  let module NTDSL = Initial_NTDSL in
  let%cd op_asn ~t ~t1 ~t2 ~projections = v =:+ (v1 <> v2) in
  let%cd grad_asn ~t:_ ~g:_ ~t1:_ ~t2:_ ~projections:_ = Asgns.empty_comp in
  Tensor.binop ~op_label:"<>"
    ~compose_op:(compose_op_of_spec ?spec ~capture_dims ())
    ~op_asn ~grad_asn

let interleave =
  let module NTDSL = Initial_NTDSL in
  let%cd op_asn ~t ~t1 ~t2 ~projections:_ =
    t =:+ id t1 ~logic:"... | ... -> ..., i => ... | ... -> ..., 2*i";
    t =+ id t2 ~logic:"... | ... -> ..., i => ... | ... -> ..., 2*i + 1"
  in
  let%cd grad_asn ~t ~g:_ ~t1 ~t2 ~projections:_ =
    t1.grad =+ id t.grad ~logic:"... | ... -> ..., 2*i => ... | ... -> ..., i";
    t2.grad =+ id t.grad ~logic:"... | ... -> ..., 2*i + 1 => ... | ... -> ..., i"
  in
  Tensor.binop ~op_label:"interleave" ~compose_op:Defined_by_cd_logic ~op_asn ~grad_asn

let deinterleave_even =
  let module NTDSL = Initial_NTDSL in
  let%cd op_asn ~t ~t1 ~projections:_ =
    t =:+ id t1 ~logic:"... | ... -> ..., 2*i => ... | ... -> ..., i"
  in
  let%cd grad_asn ~t ~g:_ ~t1 ~projections:_ =
    t1.grad =+ id t.grad ~logic:"... | ... -> ..., i => ... | ... -> ..., 2*i"
  in
  Tensor.unop ~op_label:"deinterleave_even" ~transpose_op:Defined_by_cd_logic ~op_asn ~grad_asn

let deinterleave_odd =
  let module NTDSL = Initial_NTDSL in
  let%cd op_asn ~t ~t1 ~projections:_ =
    t =:+ id t1 ~logic:"... | ... -> ..., 2*i + 1 => ... | ... -> ..., i"
  in
  let%cd grad_asn ~t ~g:_ ~t1 ~projections:_ =
    t1.grad =+ id t.grad ~logic:"... | ... -> ..., i => ... | ... -> ..., 2*i + 1"
  in
  Tensor.unop ~op_label:"deinterleave_odd" ~transpose_op:Defined_by_cd_logic ~op_asn ~grad_asn

open struct
  (* The body shared by the two threefry4x32 variants, which differ in their [%cd] primitive. *)
  let threefry4x32_variant ~op_label ~op_asn ?spec =
    let module NTDSL = Initial_NTDSL in
    let%cd grad_asn ~t:_ ~g:_ ~t1:_ ~t2:_ ~projections:_ = Asgns.empty_comp in
    fun t1 t2 ->
      Tensor.update_operands_prec [ t1; t2 ] Ir.Ops.uint4x32;
      fun ?grad_spec
        ?label
        ?node_label
        ?batch_dims
        ?batch_axes
        ?input_dims
        ?output_dims
        ?input_axes
        ?output_axes
        ?deduced
        ()
      ->
        let result =
          Tensor.binop ~compose_op:(compose_op_of_spec ?spec ()) ~op_asn ~grad_asn t1 t2 ~op_label
            ?grad_spec ?label ?node_label ?batch_dims ?batch_axes ?input_dims ?output_dims
            ?input_axes ?output_axes ?deduced ()
        in
        (* Set output precision to uint4x32 *)
        Tn.update_prec result.value Ir.Ops.uint4x32;
        result
end

let threefry4x32_crypto ?spec =
  let module NTDSL = Initial_NTDSL in
  let%cd op_asn ~t ~t1 ~t2 ~projections = v =: v1 ^^^^ v2 in
  threefry4x32_variant ~op_label:"threefry4x32_crypto" ~op_asn ?spec

let threefry4x32_light ?spec =
  let module NTDSL = Initial_NTDSL in
  let%cd op_asn ~t ~t1 ~t2 ~projections = v =: v1 ^^ v2 in
  threefry4x32_variant ~op_label:"threefry4x32_light" ~op_asn ?spec

let threefry4x32 =
 (* Select based on configuration *)
 fun ?spec t1 t2 ->
  let variant = Utils.settings.default_prng_variant in
  if String.equal variant "crypto" then threefry4x32_crypto ?spec t1 t2
  else threefry4x32_light ?spec t1 t2

(* In the [uniform]/[uniform1] builders, the counter operand's ([range_over_offsets]'s) shape must
   EQUAL the result's: with [Pointwise_bin] the counter could close smaller than the result and
   broadcast, repeating random values along the broadcast axes (few unique values in inferred-shape
   params). The key operand keeps private rows: they are reduced away (trivially, since the key is
   scalar-like), so the key broadcasts as before. The counter's and result's batch and input rows
   are left implicit (shared context ellipsis), so they remain safe to close to empty rows when
   nothing constrains them. *)
let pin_counter_spec = "..p..|..q..->..r..; ..b.. => ..b.."

let fma ~grad_spec t1 t2 t3 =
  let module NTDSL = Initial_NTDSL in
  let%cd op_asn ~t ~t1 ~t2 ~t3 ~projections = v =: fma v1 v2 v3 in
  let%cd grad_asn ~t:_ ~g ~t1 ~t2 ~t3 ~projections =
    g1 =+ g * v2;
    g2 =+ g * v1;
    g3 =+ g
  in
  Tensor.ternop ~op_label:"fma" ~ternary_op:Pointwise_tern ~op_asn ~grad_asn ~grad_spec t1 t2 t3

(** Ternary select: computes [where(pred, a, b)] element-wise. When [~spec] is given it routes
    through ternary einsum: over the product space of all spec labels, at each point the predicate
    element selects the branch-2 or branch-3 element (select happens *before* accumulation). Labels
    absent from the LHS become reduction axes.

    Gradient: flows to [a] masked by the predicate and to [b] masked by its complement; no gradient
    to the predicate.

    Documented caveat: when a reduced axis is absent from a branch (branch broadcasts along it), the
    broadcast value is accumulated once per selected reduction iteration ("count-weighted") — this
    is the honest semantics of reduce-after-select. For example, with spec ["p;a;b=>out"] and [a]
    broadcasting along a reduced axis, [a]'s scalar value is summed once for each reduction step
    where the predicate is 1. *)
let where ?spec ?(capture_dims = []) ~grad_spec t1 t2 t3 =
  let module NTDSL = NTDSL_before_div in
  let ternary_op =
    match spec with
    | None -> Shape.Pointwise_tern
    | Some s -> Shape.Einsum_tern (Shape.einsum_spec s, capture_dims)
  in
  let%cd op_asn ~t ~t1 ~t2 ~t3 ~projections = v =:+ where v1 v2 v3 in
  let%cd grad_asn ~t:_ ~g ~t1 ~t2 ~t3 ~projections =
    g2 =+ where v1 g 0;
    g3 =+ where v1 0 g
  in
  Tensor.ternop ~op_label:"where" ~ternary_op ~op_asn ~grad_asn ~grad_spec t1 t2 t3

(** Similar to the explicit mode of [numpy.einsum], the binary variant. Can compute various forms of
    matrix multiplication, inner and outer products, etc.

    Note that ["a,b->c"] from [numpy] is ["a;b=>c"] in OCANNL, since ["->"] is used to separate the
    input and the output axes. *)
let einsum ?(capture_dims = []) ?spec_source spec = pointmul ~spec ?spec_source ~capture_dims

(** Like [einsum], but adds instead than multiplying the resulting values. *)
let outer_sum ?(capture_dims = []) ?spec_source spec = add ~spec ?spec_source ~capture_dims

(** Ternary einsum: contracts three tensors under a three-RHS spec [rhs1 ; rhs2 ; rhs3 => lhs]. The
    forward pass computes [v[lhs] =+ mul3(v1[rhs1], v2[rhs2], v3[rhs3])] over the product space of
    all axis labels. Axis labels present in any RHS but absent from the LHS become reduction axes.

    WARNING: for chain-structured contractions such as ["ij;jk;km=>im"] the fused kernel iterates
    the full product space (O(N⁴) for N-dimensional operands), which is less efficient than a binary
    chain (O(N³)). Use ternary einsum for patterns where all three operands share reduction axes,
    e.g. bilinear forms. *)
let einsum3 ?(capture_dims = []) ?spec_source spec =
  let module NTDSL = Initial_NTDSL in
  let%cd op_asn ~t ~t1 ~t2 ~t3 ~projections = v =:+ mul3 v1 v2 v3 in
  let%cd grad_asn ~t:_ ~g ~t1 ~t2 ~t3 ~projections =
    g1 =+ mul3 g v2 v3;
    g2 =+ mul3 v1 g v3;
    g3 =+ mul3 v1 v2 g
  in
  Tensor.ternop ~op_label:"einsum3"
    ~ternary_op:(Shape.Einsum_tern (Shape.einsum_spec ?source:spec_source spec, capture_dims))
    ~op_asn ~grad_asn

(** Similar to the explicit mode of [numpy.einsum], the unary variant. Can permute axes, extract
    diagonals, compute traces etc.

    Note that ["a->c"] from [numpy] is ["a=>c"] in OCANNL, since ["->"] is used to separate the
    input and the output axes. *)
let einsum1 ?(capture_dims = []) ?spec_source spec =
  let module NTDSL = Initial_NTDSL in
  let%cd op_asn ~t ~t1 ~projections = v =:+ v1 in
  let%cd grad_asn ~t:_ ~g ~t1 ~projections = g1 =+ g in
  Tensor.unop
    ~transpose_op:(Shape.Permute (Shape.einsum_spec ?source:spec_source spec, capture_dims))
    ~op_asn ~grad_asn ~op_label:"=>"

let concat_sum ?(capture_dims = []) ?(negated = false) ?spec_source spec ?grad_spec rhses =
  let op = if negated then Ir.Ops.Neg else Ir.Ops.Identity in
  let op_asn ~t ~projections =
    let rhses = Array.map rhses ~f:(fun rhs -> Asgns.Node rhs.Tensor.value) in
    Asgns.to_comp
    @@ Asgns.Leaf
         (Asgns.Accum_op
            {
              initialize_neutral = true;
              accum = Ir.Ops.Add;
              lhs = t.Tensor.value;
              rhs = Asgns.Block { op; rhses };
              projections = projections.Tensor.projections;
              projections_debug = projections.Tensor.projections_debug;
            })
  in
  let grad_asn ~t:_ ~g ~projections =
    let lhses =
      Array.map rhses ~f:(fun rhs ->
          Option.map rhs.Tensor.diff ~f:(fun diff -> Asgns.Node diff.Tensor.grad))
    in
    Asgns.to_comp
    @@ Asgns.Leaf
         (Asgns.Accum_op
            {
              initialize_neutral = false;
              accum = Ir.Ops.Add;
              lhs = g;
              rhs = Asgns.Rev_sides { op; lhses };
              projections = projections.Tensor.projections;
              projections_debug = projections.Tensor.projections_debug;
            })
  in
  Tensor.blockop ~op_label:"++^" ~spec ?spec_source ~delayed_vars:capture_dims ~op_asn ~grad_asn
    ?grad_spec rhses

let concat = concat_sum

type stack_axis = [ `Output | `Batch | `Input ]
(** The axis kind along which {!stack} introduces the fresh leading axis. *)

(** Stack [rhses] along a fresh leading axis of kind [axis] (result rank = operand rank + 1, true
    stacking rather than concatenation along an existing axis). Each operand is unsqueezed with a
    size-1 axis via {!einsum1}, then the unsqueezed intermediates are concatenated along that new
    axis via {!concat}. The expansion and concatenation einsum specs are generated on the fly from
    the operand count. *)
let stack (axis : stack_axis) ?grad_spec rhses =
  if Array.length rhses = 0 then invalid_arg "Operation.stack: empty rhses";
  let unsqueeze_spec =
    match axis with
    | `Output -> "...|...->... => ...|...->0,..."
    | `Input -> "...|...->... => ...|0,...->..."
    | `Batch -> "...|...->... => 0,...|...->..."
  in
  let labels = List.init (Array.length rhses) ~f:(fun i -> "bt" ^ Int.to_string i) in
  let concat_parts = String.concat ~sep:"^" labels in
  let concat_spec =
    match axis with
    | `Output ->
        String.concat ~sep:"; " (List.map labels ~f:(fun l -> "...|...-> " ^ l ^ ",..."))
        ^ " => ...|...-> " ^ concat_parts ^ ",..."
    | `Input ->
        String.concat ~sep:"; " (List.map labels ~f:(fun l -> "...|" ^ l ^ ",...->..."))
        ^ " => ...|" ^ concat_parts ^ ",...->..."
    | `Batch ->
        String.concat ~sep:"; " (List.map labels ~f:(fun l -> l ^ ",...|...->..."))
        ^ " => " ^ concat_parts ^ ",...|...->..."
  in
  let unsqueezed = Array.map rhses ~f:(fun e -> einsum1 unsqueeze_spec ?grad_spec e ()) in
  concat concat_spec ?grad_spec unsqueezed

(** Max-reduction einsum. The gradient gate lives in the product space of the operation — one bit
    per (result position, reduced position) pair — so it is exact even when reduction windows
    overlap (e.g. convolution-style specs with stride < window). Ties gate the full upstream
    gradient to every achieving position (duplication, not a normalized split).

    [nonoverlapping] (gh-ocannl-527): the caller asserts that each RHS1 position feeds at most one
    result position — per convolution axis, stride at least the window extent (a full reduction
    trivially qualifies). On that domain the gate contracts to one bit per {e input} position
    ([cond_rhs1], the pre-gh-512 formulation): every input position belongs to at most one window,
    so no gate-bit collisions exist and the two formulations agree exactly, ties included — this is
    a cost specialization, not a semantics choice. The product-space intermediates it avoids cost
    1.8-2.6x on the non-overlapping conv-pooling benchmarks. Outside the asserted domain the cheap
    gate is last-write-wins across colliding windows, i.e. wrong — the flag is a contract, not a
    heuristic; when in doubt keep the default. *)
let einmax1 ?(capture_dims = []) ?(nonoverlapping = false) ?spec_source spec =
  let module NTDSL = Initial_NTDSL in
  let%cd op_asn ~t ~t1 ~projections = v =:@^ v1 in
  (* Both variants bind as [grad_asn]: the %cd binding name feeds generated labels and comments, so
     the default path must keep producing byte-identical code to before the flag existed. *)
  let grad_asn =
    if nonoverlapping then
      let%cd grad_asn ~t ~g ~t1 ~projections =
        (* Clamped windows (gh-504) need no validity mask here: the proxies live in t1's own index
           space, where every cell is in range — out-of-range (result, window) iterations are
           skipped by the clamp guards and their [cond_rhs1] cells keep the 0 initialization. *)
        { cond_rhs1 } =: eq (t, t1);
        g1 =+ where cond_rhs1 g 0
      in
      grad_asn
    else
      let%cd grad_asn ~t ~g ~t1 ~projections =
        (* The gate statement reads t1 itself, so a clamped out-of-range access (gh-504 padded
           windows) substitutes the whole rhs with the Arg2 neutral 0: invalid pairs gate nothing,
           even when t is -inf. *)
        { cond_pspace } =: eq (t, t1);
        g1 =+ where cond_pspace g 0
      in
      grad_asn
  in
  Tensor.unop
    ~transpose_op:(Shape.Permute (Shape.einsum_spec ?source:spec_source spec, capture_dims))
    ~op_asn ~grad_asn ~op_label:"@^=>"

(** This generalizes the tropical matrix multiplication to arbitrary indices combinations.

    The gradient gate lives in the product space of the operation — one bit per (result position,
    contracted position) pair — so both gradients are exact for arbitrary specs, including
    overlapping reduction windows (stride < window) and RHS2 indices independent of RHS1. Ties gate
    the full upstream gradient to every achieving pair (duplication, not a normalized split).

    [nonoverlapping] (gh-ocannl-527): the caller asserts the {!einmax1} domain condition — each RHS1
    position feeds at most one result position — {e and} additionally that the (result, contracted)
    pair is recoverable from the RHS1 position (RHS1's index space covers RHS2's, the
    convolution-like shape: kernel indices contracted against strided input indices; the pre-gh-512
    g2 limitation delimits exactly this). On that domain the gate contracts to one bit per input
    position and both gradients agree with the product-space gate exactly, ties included — a cost
    specialization, not a semantics choice (1.8-2.6x on the non-overlapping conv-pooling
    benchmarks). Outside it the cheap gate is wrong (last-write-wins collisions, misattributed g2);
    when in doubt keep the default. *)
let tropical ?(capture_dims = []) ?(nonoverlapping = false) ?spec_source spec =
  let module NTDSL = Initial_NTDSL in
  let%cd op_asn ~t ~t1 ~t2 ~projections = v =:@^ v1 + v2 in
  (* Both variants bind as [grad_asn]: the %cd binding name feeds generated labels and comments, so
     the default path must keep producing byte-identical code to before the flag existed. *)
  let grad_asn =
    if nonoverlapping then
      let%cd grad_asn ~t ~g ~t1 ~t2 ~projections =
        (* The [_rhs1] proxies live in t1's index space: with non-overlapping windows each cell is
           written by at most one (result, contracted) pair, so [=:@^] never mixes windows and the
           gate is exact. Clamped windows (gh-504) need no validity mask: every proxy cell is in
           range, and cells of skipped (out-of-clamp) iterations keep their neutral initialization,
           gating nothing. *)
        { sum_rhs1 } =:@^ add (t1, t2);
        { cond_rhs1 } =: eq (t, sum_rhs1);
        g1 =+ where cond_rhs1 g 0;
        g2 =+ where cond_rhs1 g 0
      in
      grad_asn
    else
      let%cd grad_asn ~t ~g ~t1 ~t2 ~projections =
        (* [=:@^] gives pairs whose t1 access is clamped out of range (gh-504 padded windows) the
           max-neutral -inf; that alone leaves them gated when t itself is -inf (an all-[-inf] valid
           window — legitimate in the tropical semiring), and the g2 scatter has a valid kernel
           projection for them, so an explicit validity mask conjoins the gate: [=:||] reads t1, and
           an out-of-range access substitutes the Or neutral 0 where an in-range one contributes
           1. *)
        { sum_pspace } =:@^ add (t1, t2);
        { cond_pspace } =: eq (t, sum_pspace);
        { valid_pspace } =:|| eq (t1, t1);
        cond_pspace =&& valid_pspace;
        g1 =+ where cond_pspace g 0;
        g2 =+ where cond_pspace g 0
      in
      grad_asn
  in
  Tensor.binop
    ~compose_op:(Shape.Einsum (Shape.einsum_spec ?source:spec_source spec, capture_dims))
    ~op_asn ~grad_asn ~op_label:"@^=>+"

(** A fully-shape-inferred tensor that is initialized with the offset of each cell. *)
let offsets = Tensor.term ~fetch_op:Range_over_offsets ?init_data:None

(** [range] is a 1D tensor of shape [upto], spans [0] inclusive, [upto] exclusive. *)
let range ?(label = []) ?(grad_spec = Tensor.Prohibit_grad) ?axis_basis upto =
  let result =
    Tensor.term ~fetch_op:Range_over_offsets ~grad_spec ~batch_dims:[]
      ~label:(("0" ^ "..." ^ Int.to_string (upto - 1)) :: label)
      ~input_dims:[]
  in
  match axis_basis with
  | None -> result ~output_dims:[ upto ] ()
  | Some b -> result ~output_axes:[ (b, upto) ] ()

let range_of_shape ?(label = []) ?(grad_spec = Tensor.Prohibit_grad) ?batch_dims ?input_dims
    ?output_dims ?batch_axes ?input_axes ?output_axes () =
  let f (dims, axes) =
    Array.of_list @@ Option.value ~default:[] @@ Option.first_some dims
    @@ Option.map axes ~f:(List.map ~f:snd)
  in
  let dims =
    Array.concat_map ~f
      [| (batch_dims, batch_axes); (output_dims, output_axes); (input_dims, input_axes) |]
  in
  let batch_dims = Option.first_some batch_dims @@ Option.some_if (Option.is_none batch_axes) [] in
  let input_dims = Option.first_some input_dims @@ Option.some_if (Option.is_none input_axes) [] in
  let output_dims =
    Option.first_some output_dims @@ Option.some_if (Option.is_none output_axes) []
  in
  Tensor.term ~fetch_op:Range_over_offsets ~grad_spec ?batch_dims ?batch_axes
    ~label:(("r" ^ Idx.dims_to_string dims) :: label)
    ?input_dims ?output_dims ?input_axes ?output_axes ()

(** A [stop_gradient] is an identity in the forward pass and a no-op in the backprop pass. *)
let stop_gradient ?spec ?(capture_dims = []) =
  let module NTDSL = Initial_NTDSL in
  let grad_asn ~t:_ ~g:_ ~t1:_ ~projections:_ = Asgns.empty_comp in
  let%cd op_asn ~t ~t1 ~projections = v =:+ v1 in
  Tensor.unop ~op_label:"stop_grad"
    ~transpose_op:(transpose_op_of_spec ?spec ~capture_dims ())
    ~op_asn ~grad_asn ~grad_spec:Prohibit_grad

let slice (batch_idx : Idx.static_symbol) =
  let module NTDSL = Initial_NTDSL in
  let op_asn ~t ~t1 ~projections =
    Asgns.to_comp
    @@ Asgns.Leaf
         (Fetch
            {
              array = t.Tensor.value;
              fetch_op = Slice { batch_idx; sliced = t1.Tensor.value };
              dims = lazy (Lazy.force projections.Tensor.projections).Idx.lhs_dims;
            })
  in
  let%cd grad_asn ~t:_ ~g ~t1 ~projections = g1 =+ g in

  Tensor.slice_unop batch_idx ~op_asn ~grad_asn

(* The embedded size-1 output axes below are internal broadcast fill (a scalar id / symbol that must
   multiply into a value of any shape), so they mint the claim-free broadcast top [1_(bcast_if_1)]
   explicitly — not [default] (which is reserved for unannotated user axes). *)
let embed_symbol ?grad_spec ?(label = []) ?node_label static_sym =
  Tensor.term ~fetch_op:(Embed_symbol static_sym) ?grad_spec ~label:("!@" :: label) ?node_label
    ~batch_dims:[] ~input_dims:[]
    ~output_axes:[ (Row.bcast_if_1, 1) ]
    ()

let embed_self_id ?grad_spec ?(label = []) ?node_label () =
  Tensor.term ~fetch_op:Embed_self_id ?grad_spec ~label:("!@self_id" :: label) ?node_label
    ~batch_dims:[] ~input_dims:[]
    ~output_axes:[ (Row.bcast_if_1, 1) ]
    ()

let embed_dim ?grad_spec ?(label = []) ?node_label variable_ref =
  Tensor.term ~fetch_op:(Embed_dim variable_ref.Shape.var_ref) ?grad_spec
    ~label:("!@self_id" :: label) ?node_label ~batch_dims:[] ~input_dims:[]
    ~output_axes:[ (Row.bcast_if_1, 1) ]
    ()

open struct
  (* The random bits [uniform] and [uniform1] convert: the self id and seed hashed with the block
     counter. *)
  let uniform_with (convert : ?grad_spec:Tensor.grad_spec -> Tensor.t -> Tensor.op_fun) ?grad_spec
      () =
    convert ?grad_spec
      (threefry4x32 ~spec:pin_counter_spec
         (threefry4x32 (embed_self_id ()) (Tensor.get_random_seed ()) ())
         (Tensor.term ~fetch_op:Range_over_offsets ~grad_spec:Prohibit_grad
            ~label:[ "range_over_offsets" ] ())
         ())
end

let uniform ?grad_spec () = uniform_with uint4x32_to_prec_uniform ?grad_spec ()

open struct
  (* The random bits [uniform_at] and [uniform_at1] convert: the self id, seed and user [counter]
     hashed with the block counter. *)
  let uniform_at_with (convert : ?grad_spec:Tensor.grad_spec -> Tensor.t -> Tensor.op_fun)
      ?grad_spec counter =
    convert ?grad_spec
      (threefry4x32
         (threefry4x32 (threefry4x32 (embed_self_id ()) (Tensor.get_random_seed ()) ()) counter ())
         (Tensor.term ~fetch_op:Range_over_offsets ~grad_spec:Prohibit_grad
            ~label:[ "range_over_offsets" ] ())
         ())
end

(** Generates a single uniform random number using a counter symbol for PRNG state. This is useful
    for sequential sampling in recurrent contexts.

    Note: unlike {!uniform}, this stays pointwise (no [pin_counter_spec]): the user counter's shape
    must propagate to the result through the key operand, so the key slot cannot be reduced away.
    Entropy across draws comes from the user counter; within one draw, [range_over_offsets] closes
    after the draw sizes its block counter, so each block hashes its own offset (gh-ocannl-2141). *)
let uniform_at ?grad_spec counter = uniform_at_with uint4x32_to_prec_uniform ?grad_spec counter

(** DEPRECATED (gh-ocannl-509): a wasteful variant of {!uniform} that produces a single value from
    each 4x32 random bits. The packed {!uniform} is now total over shapes (round-up counter
    inference, tail-peeled lowering) and virtualizes via lane extraction, so this shape-safety
    fallback is no longer needed; it remains as the IR-internal substrate and for reproducing
    pre-0.9 random streams. The bit-spreading in int32_to_uint4x32/uint32_to_uint4x32 ensures good
    entropy even with the 2-round "light" threefry variant. *)
let uniform1 ?grad_spec () = uniform_with uint4x32_to_prec_uniform1 ?grad_spec ()

(** A centered uniform distribution over [\[-scale/2, scale/2)] built from the packed {!uniform}.
    With the default [scale = 0.5] this is the default parameter initialization (see
    {!Make_DSL.default_param_init}). *)
let centered_uniform_param_init ?(scale = 0.5) () ?label ?node_label ?top_down_prec ?batch_dims
    ?batch_axes ?input_dims ?output_dims ?input_axes ?output_axes ?deduced () =
  let number = Tensor.number ~grad_spec:Prohibit_grad in
  let u =
    uniform ~grad_spec:Prohibit_grad () ?top_down_prec ?batch_dims ?batch_axes ?input_dims
      ?output_dims ?input_axes ?output_axes ?deduced ()
  in
  let centered = sub ~grad_spec:Prohibit_grad u (number 0.5) () in
  pointmul ~grad_spec:Prohibit_grad (number scale) centered ?label ?node_label ?top_down_prec
    ?batch_dims ?batch_axes ?input_dims ?output_dims ?input_axes ?output_axes ?deduced ()

let default_uniform_param_init = centered_uniform_param_init ?scale:None

(** DEPRECATED (gh-ocannl-509): use {!centered_uniform_param_init}. Kept for reproducing pre-0.9
    random streams. *)
let centered_uniform1_param_init ?(scale = 0.5) () ?label ?node_label ?top_down_prec ?batch_dims
    ?batch_axes ?input_dims ?output_dims ?input_axes ?output_axes ?deduced () =
  let number = Tensor.number ~grad_spec:Prohibit_grad in
  let u =
    uniform1 ~grad_spec:Prohibit_grad () ?top_down_prec ?batch_dims ?batch_axes ?input_dims
      ?output_dims ?input_axes ?output_axes ?deduced ()
  in
  let centered = sub ~grad_spec:Prohibit_grad u (number 0.5) () in
  pointmul ~grad_spec:Prohibit_grad (number scale) centered ?label ?node_label ?top_down_prec
    ?batch_dims ?batch_axes ?input_dims ?output_dims ?input_axes ?output_axes ?deduced ()

(** DEPRECATED (gh-ocannl-509): use {!default_uniform_param_init}. Kept for reproducing pre-0.9
    random streams, as the value to assign to [TDSL.default_param_init]. *)
let default_uniform1_param_init = centered_uniform1_param_init ?scale:None

(** A wasteful variant of {!uniform_at} that produces a single value from each 4x32 random bits. The
    bit-spreading in int32_to_uint4x32/uint32_to_uint4x32 ensures good entropy even with the 2-round
    "light" threefry variant. *)
let uniform_at1 ?grad_spec counter = uniform_at_with uint4x32_to_prec_uniform1 ?grad_spec counter

(** The input [i] dimensions default to empty. The batch and output dimensions will be inferred if
    omitted. Note: the data should have no padding and if padding is inferred, the data will be
    copied; otherwise, the resulting tensor value shares host memory with the ndarray. *)
let reshape ?(batch_alignment = `Prefix) ~l ?b ?(i = []) ?o ndarray =
  Tensor.term_with_batch_alignment ~batch_alignment ~init_data:(Asgns.Reshape ndarray) ?batch_dims:b
    ~label:[ l ] ~input_dims:i ?output_dims:o

(** The dimensions are taken from the provided ndarray, but the split into axis kinds still needs to
    be inferred (or provided). Input axes are not inferred (empty if omitted). The tensor keeps the
    array as its layout, committed unpadded at creation: a consumer demanding margins is refused,
    and {!reshape} (which copies when padding is inferred) or {!wrap_padded} serves it instead. See
    also: {!TDSL.wrap_param}. *)
let wrap ?(batch_alignment = `Prefix) ~l ?prec ?b ?(i = []) ?o ndarray =
  (* [prec] converts the ndarray at ingestion (gh-ocannl-492): the tensor's storage is natively
     [prec], values converted through float, the original ndarray unchanged. This is the
     inference-side reduced-precision path — data-backed tensors are precision-[Specified] at
     creation, so a storage policy cannot re-assign them, and with no optimizer there is no master
     copy for a cast twin to preserve: re-precision at load, like torch's [model.half ()]. *)
  let ndarray = match prec with Some prec -> Ir.Ndarray.convert prec ndarray | None -> ndarray in
  Tensor.term_with_batch_alignment ~batch_alignment ~init_data:(Asgns.Keep_shape_no_padding ndarray)
    ?batch_dims:b ~label:[ l ] ~input_dims:i ?output_dims:o

(** Assumes the ndarray is padded as given. This means the dimensions of the ndarray will differ
    from the dimensions of the tensor by the padding. See also: {!TDSL.wrap}. *)
let wrap_padded ?(batch_alignment = `Prefix) ~l ?b ?(i = []) ?o ~padding ~padded_value ndarray =
  Tensor.term_with_batch_alignment ~batch_alignment
    ~init_data:(Padded { data = ndarray; padding; padded_value })
    ?batch_dims:b ~label:[ l ] ~input_dims:i ?output_dims:o

(** The output dimensions are taken from the provided ndarray, assuming precisely the first axis is
    a batch axis, assumes no input axes and the batch dimensions are inferred. Empty output
    dimensions are allowed and represent scalars. Assumes the data has no padding, and data is
    copied if padding is inferred. See also: {!reshape} and {!wrap}. *)
let rebatch ~l ndarray =
  let output_dims = Ir.Ndarray.dims ndarray |> Array.to_list |> List.tl_exn in
  Tensor.term ~init_data:(Reshape ndarray) ~label:[ l ] ~input_dims:[] ?input_axes:None ~output_dims
    ?output_axes:None

(** Creates a tensor by initializing values using a function from indices to values. The dimensions
    are split into axis kinds as specified, there is no shape inference. Recall that input axes are
    rightmost. The padding is inferred, as for a {!range_of_shape} leaf: nothing else holds the
    array, so a padded consumer gets its margins, the values copied into a padded buffer.

    Pass [~batch_alignment:`Suffix] for a table indexed by the innermost batch axes, such as
    sequence positions. The initialized value, including any inferred padding, is constant by
    default. Pass [~mutable_:true] if a host write or routine will update the value. Differentiation
    can still accumulate into the separate gradient, and {!Make_DSL.param} makes its initializer
    writable. *)
let init ?(batch_alignment = `Prefix) ?(mutable_ = false) ~l ~prec ?(b = []) ?(i = []) ?(o = []) ~f
    =
  let all_dims = Array.of_list (b @ o @ i) in
  let ndarray = Ir.Ndarray.init_array ~debug:l prec ~dims:all_dims ~padding:None ~f in
  fun ?grad_spec ?top_down_prec ?batch_axes ?input_axes ?output_axes ?deduced () ->
    Tensor.init_term ~batch_alignment ~mutable_ ~init_data:(Asgns.Reshape ndarray) ?grad_spec
      ~label:[ l ] ?top_down_prec ~batch_dims:b ?batch_axes ~input_dims:i ~output_dims:o ?input_axes
      ?output_axes ?deduced ()

module Make_DSL (Grad_spec : sig
  val grad_spec : Tensor.grad_spec
end) =
struct
  include Grad_spec

  let term = Tensor.term ~grad_spec
  let number = Tensor.number ~grad_spec
  let bits = Tensor.bits ~grad_spec
  let ndarray = Tensor.ndarray ~grad_spec
  let threefry4x32 = threefry4x32 ~grad_spec
  let uint4x32_to_prec_uniform = uint4x32_to_prec_uniform ~grad_spec
  let uint4x32_to_prec_uniform1 = uint4x32_to_prec_uniform1 ~grad_spec
  let embed_self_id = embed_self_id ~grad_spec

  (** The default initialization operation for {!param} calls.

      Defaults to a centered, scaled packed {!uniform} distribution from -0.25 inclusive to 0.25
      exclusive. Since gh-ocannl-509 the packed [uniform] is total over shapes (the counter extent
      rounds up and the last 128-bit block is consumed partially), so the pointwise {!uniform1}
      fallback is no longer needed; set this to [default_uniform1_param_init] to reproduce pre-0.9
      random streams. Initialization expressions are forward-only; {!param} adds the final parameter
      gradient when needed. *)
  let default_param_init = ref default_uniform_param_init
  (* Useful for debugging: *)
  (* let default_param_init =
    ref (fun () -> Tensor.term ~grad_spec:Require_grad ?init_data:None ~fetch_op:(Constant 0.)) *)

  let param ?value ?values ?param_init =
    let require_grad = Fn.non Tensor.is_prohibit_grad Grad_spec.grad_spec in
    let t =
      match (value, values, param_init) with
      | Some value, None, None -> Tensor.param_value_init ~require_grad [| value |]
      | None, Some values, None -> Tensor.param_value_init ~require_grad values
      | None, None, Some param_init -> param_init
      | None, None, None ->
          if Tensor.is_prohibit_grad Grad_spec.grad_spec then
            raise
            @@ Utils.User_error
                 "Operation.Make_DSL.param: in non-grad contexts like %%extend_dsls, inline \
                  definitions with initialization require explicit initialization"
          else !default_param_init ()
      | _ -> invalid_arg "TDSL.param: at most one of value, values, and param_init can be set"
    in
    Tensor.param ~require_grad ~t

  let einsum = einsum ~grad_spec
  let outer_sum = outer_sum ~grad_spec
  let einsum1 = einsum1 ~grad_spec
  let einsum3 = einsum3 ~grad_spec
  let einmax1 = einmax1 ~grad_spec
  let tropical = tropical ~grad_spec

  let concat_sum ?capture_dims ?negated ?spec_source spec =
    concat_sum ?capture_dims ?negated ?spec_source spec ~grad_spec

  let concat ?capture_dims ?negated ?spec_source spec =
    concat ?capture_dims ?negated ?spec_source spec ~grad_spec

  let stack axis = stack axis ~grad_spec
  let offsets = offsets ~grad_spec
  let range = range ~grad_spec
  let range_of_shape = range_of_shape ~grad_spec
  let stop_gradient ?spec ?capture_dims = stop_gradient ?spec ?capture_dims
  let reshape = reshape ~grad_spec
  let wrap = wrap ~grad_spec
  let wrap_padded = wrap_padded ~grad_spec
  let rebatch = rebatch ~grad_spec
  let init = init ~grad_spec
  let uniform = uniform ~grad_spec

  (** The input and output dimensions will be inferred if omitted. See {!reshape}. *)
  let reshape_param ~l ?i ?o ndarray =
    let t = Tensor.term ~grad_spec:Prohibit_grad ~init_data:(Reshape ndarray) ?fetch_op:None in
    let require_grad = Fn.non Tensor.is_prohibit_grad Grad_spec.grad_spec in
    Tensor.param ~require_grad ~t ?input_dims:i ?output_dims:o l

  (** See {!wrap}. *)
  let wrap_param ~l ?i ?o ndarray =
    let t =
      Tensor.term ~grad_spec:Prohibit_grad ~init_data:(Keep_shape_no_padding ndarray) ?fetch_op:None
    in
    let require_grad = Fn.non Tensor.is_prohibit_grad Grad_spec.grad_spec in
    Tensor.param ~require_grad ?input_dims:i ?output_dims:o ~t l

  let matmul = matmul ~grad_spec
  let pointmul ?spec ?capture_dims = pointmul ?spec ?capture_dims ~grad_spec
  let add ?spec ?capture_dims = add ?spec ?capture_dims ~grad_spec
  let pointpow ?spec ?capture_dims = pointpow ?spec ?capture_dims ~grad_spec
  let relu ?spec ?capture_dims = relu ?spec ?capture_dims ~grad_spec
  let sat01 ?spec ?capture_dims = sat01 ?spec ?capture_dims ~grad_spec
  let fma = fma ~grad_spec

  let number_int ?label ?node_label ?axis_basis i =
    Tensor.number ?label ?node_label ?axis_basis ~grad_spec (Float.of_int i)

  let embed_symbol = embed_symbol ~grad_spec
  let embed_dim = embed_dim ~grad_spec
  let sub ?spec ?capture_dims = sub ?spec ?capture_dims ~grad_spec
  let pointdiv ?spec ?capture_dims = pointdiv ?spec ?capture_dims ~grad_spec
  let slice = slice ~grad_spec
  let exp ?spec ?capture_dims = exp ?spec ?capture_dims ~grad_spec
  let log ?spec ?capture_dims = log ?spec ?capture_dims ~grad_spec
  let exp2 ?spec ?capture_dims = exp2 ?spec ?capture_dims ~grad_spec
  let log2 ?spec ?capture_dims = log2 ?spec ?capture_dims ~grad_spec
  let sin ?spec ?capture_dims = sin ?spec ?capture_dims ~grad_spec
  let cos ?spec ?capture_dims = cos ?spec ?capture_dims ~grad_spec
  let neg ?spec ?capture_dims = neg ?spec ?capture_dims ~grad_spec
  let cast ?spec ?capture_dims = cast ?spec ?capture_dims ~grad_spec
  let stretch ?spec ?capture_dims = stretch ?spec ?capture_dims ~grad_spec
  let sqrt ?spec ?capture_dims = sqrt ?spec ?capture_dims ~grad_spec
  let recip ?spec ?capture_dims = recip ?spec ?capture_dims ~grad_spec
  let recip_sqrt ?spec ?capture_dims = recip_sqrt ?spec ?capture_dims ~grad_spec
  let tanh ?spec ?capture_dims = tanh ?spec ?capture_dims ~grad_spec
  let where = where ~grad_spec
  let not ?spec ?capture_dims = not ?spec ?capture_dims ~grad_spec
  let lt ?spec ?capture_dims = lt ?spec ?capture_dims ~grad_spec
  let le ?spec ?capture_dims = le ?spec ?capture_dims ~grad_spec
  let eq ?spec ?capture_dims = eq ?spec ?capture_dims ~grad_spec
  let ne ?spec ?capture_dims = ne ?spec ?capture_dims ~grad_spec
  let uniform_at = uniform_at ~grad_spec
  let uniform1 = uniform1 ~grad_spec
  let uniform_at1 = uniform_at1 ~grad_spec
  let interleave = interleave ~grad_spec
  let deinterleave_even = deinterleave_even ~grad_spec
  let deinterleave_odd = deinterleave_odd ~grad_spec

  module O = struct
    let ( * ) ?label ?node_label t1 t2 = matmul ?label ?node_label t1 t2 ()
    let ( *. ) ?label ?node_label t1 t2 = pointmul ?label ?node_label t1 t2 ()
    let ( + ) ?label ?node_label t1 t2 = add ?label ?node_label t1 t2 ()
    let threefry4x32 ?label ?node_label t1 t2 = threefry4x32 ?label ?node_label t1 t2 ()

    let uint4x32_to_prec_uniform ?label ?node_label t1 =
      uint4x32_to_prec_uniform ?label ?node_label t1 ()

    let uint4x32_to_prec_uniform1 ?label ?node_label t1 =
      uint4x32_to_prec_uniform1 ?label ?node_label t1 ()

    let ( **. ) ?label ?node_label base exp = pointpow ?label ?node_label exp base ()
    let relu ?label ?node_label t = relu ?label ?node_label t ()
    let stretch ?label ?node_label t = stretch ?label ?node_label t ()
    let sat01 ?label ?node_label t = sat01 ?label ?node_label t ()
    let fma ?label ?node_label t1 t2 t3 = fma ?label ?node_label t1 t2 t3 ()
    let ( !. ) f = number f
    let ( !.. ) ?label ?node_label i = number ?label ?node_label @@ Float.of_int i
    let ( !% ) ?label ?node_label i = bits ?label ?node_label i
    let ( !@ ) = embed_symbol
    let dim = embed_dim
    let ( - ) ?label ?node_label t1 t2 = sub ?label ?node_label t1 t2 ()
    let ( ~- ) ?label ?node_label t = neg ?label ?node_label t ()
    let ( /. ) ?label ?node_label t1 t2 = pointdiv ?label ?node_label t1 t2 ()
    let ( @| ) ?label ?node_label t1 idx = slice ?label ?node_label idx t1 ()
    let exp ?label ?node_label t = exp ?label ?node_label t ()
    let log ?label ?node_label t = log ?label ?node_label t ()
    let exp2 ?label ?node_label t = exp2 ?label ?node_label t ()
    let log2 ?label ?node_label t = log2 ?label ?node_label t ()
    let sin ?label ?node_label t = sin ?label ?node_label t ()
    let cos ?label ?node_label t = cos ?label ?node_label t ()
    let neg ?label ?node_label t = neg ?label ?node_label t ()
    let sqrt ?label ?node_label t = sqrt ?label ?node_label t ()
    let stop_gradient ?label ?node_label t = stop_gradient ?label ?node_label t ()
    let recip ?label ?node_label t = recip ?label ?node_label t ()
    let recip_sqrt ?label ?node_label t = recip_sqrt ?label ?node_label t ()
    let tanh ?label ?node_label t = tanh ?label ?node_label t ()
    let where ?label ?node_label t1 t2 t3 = where ?label ?node_label t1 t2 t3 ()
    let not ?label ?node_label t = not ?label ?node_label t ()
    let ( < ) ?label ?node_label t1 t2 = lt ?label ?node_label t1 t2 ()
    let ( <= ) ?label ?node_label t1 t2 = le ?label ?node_label t1 t2 ()

    (* [>] and [>=] are exact operand swaps of [<] and [<=] (NaN-correct, unlike negation). *)
    let ( > ) ?label ?node_label t1 t2 = lt ?label ?node_label t2 t1 ()
    let ( >= ) ?label ?node_label t1 t2 = le ?label ?node_label t2 t1 ()
    let ( = ) ?label ?node_label t1 t2 = eq ?label ?node_label t1 t2 ()
    let ( <> ) ?label ?node_label t1 t2 = ne ?label ?node_label t1 t2 ()
    let add ?label ?node_label t1 t2 = add ?label ?node_label t1 t2 ()
    let sub ?label ?node_label t1 t2 = sub ?label ?node_label t1 t2 ()
    let mul ?label ?node_label t1 t2 = pointmul ?label ?node_label t1 t2 ()
    let div ?label ?node_label t1 t2 = pointdiv ?label ?node_label t1 t2 ()
    let lt ?label ?node_label t1 t2 = lt ?label ?node_label t1 t2 ()
    let le ?label ?node_label t1 t2 = le ?label ?node_label t1 t2 ()
    let eq ?label ?node_label t1 t2 = eq ?label ?node_label t1 t2 ()
    let ne ?label ?node_label t1 t2 = ne ?label ?node_label t1 t2 ()
    let embed_self_id = embed_self_id

    let einsum ?label ?node_label ?capture_dims ?spec_source spec t1 t2 =
      einsum ?label ?node_label ?capture_dims ?spec_source spec t1 t2 ()

    let outer_sum ?label ?node_label ?capture_dims ?spec_source spec t1 t2 =
      outer_sum ?label ?node_label ?capture_dims ?spec_source spec t1 t2 ()

    let einsum1 ?label ?node_label ?capture_dims ?spec_source spec t1 =
      einsum1 ?label ?node_label ?capture_dims ?spec_source spec t1 ()

    let einsum3 ?label ?node_label ?capture_dims ?spec_source spec t1 t2 t3 =
      einsum3 ?label ?node_label ?capture_dims ?spec_source spec t1 t2 t3 ()

    let einmax1 ?label ?node_label ?capture_dims ?spec_source ?nonoverlapping spec t1 =
      einmax1 ?label ?node_label ?capture_dims ?spec_source ?nonoverlapping spec t1 ()

    let tropical ?label ?node_label ?capture_dims ?spec_source ?nonoverlapping spec t1 t2 =
      tropical ?label ?node_label ?capture_dims ?spec_source ?nonoverlapping spec t1 t2 ()

    let concat_sum ?label ?node_label ?capture_dims ?spec_source ?negated spec rhses =
      concat_sum ?label ?node_label ?capture_dims ?spec_source ?negated spec rhses ()

    let concat ?label ?node_label ?capture_dims ?spec_source ?negated spec rhses =
      concat ?label ?node_label ?capture_dims ?spec_source ?negated spec rhses ()

    let stack ?label ?node_label axis rhses = stack axis rhses ?label ?node_label ()
    let offsets ?label ?node_label () = offsets ?label ?node_label ()
    let uniform ?label ?node_label () = uniform () ?label ?node_label ()
    let uniform_at ?label ?node_label counter = uniform_at counter ?label ?node_label ()
    let uniform1 ?label ?node_label () = uniform1 () ?label ?node_label ()
    let uniform_at1 ?label ?node_label counter = uniform_at1 counter ?label ?node_label ()
    let interleave ?label ?node_label t1 t2 = interleave ?label ?node_label t1 t2 ()
    let deinterleave_even ?label ?node_label t = deinterleave_even ?label ?node_label t ()
    let deinterleave_odd ?label ?node_label t = deinterleave_odd ?label ?node_label t ()
  end
end

module DSL_modules = struct
  (** [arrayjit]'s [Ir], with this package's [Assignments] in it. *)
  module Ir = struct
    include Ir
    module Assignments = Assignments
  end

  module Row = Row
  module Shape = Shape
  module Tensor = Tensor

  module TDSL = Make_DSL (struct
    let grad_spec = Tensor.If_needed
  end)

  module NTDSL = Make_DSL (struct
    let grad_spec = Tensor.Prohibit_grad
  end)
end
