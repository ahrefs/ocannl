open Base
module Tn = Ir.Tnode
module Asgns = Ir.Assignments
module Idx = Ir.Indexing
open Ocannl_tensor.Operation.DSL_modules

let _get_local_debug_runtime = Utils.get_local_debug_runtime

[%%global_debug_log_level 0]

(* export OCANNL_LOG_LEVEL_TRAIN=9 to enable debugging into the log_files/ directory. *)
[%%global_debug_log_level_from_env_var "OCANNL_LOG_LEVEL_TRAIN"]

module CDSL = struct
  let virtualize_settings = Ir.Low_level.virtualize_settings

  let enable_all_debugs ?(debug_logs = false) () =
    Utils.set_log_level @@ max 2 @@ Utils.settings.log_level;
    Utils.settings.output_debug_files_in_build_directory <- true;
    if debug_logs then Utils.settings.debug_log_from_routines <- true

  let disable_all_debugs () =
    Utils.settings.debug_log_from_routines <- false;
    Utils.set_log_level 0;
    Utils.settings.output_debug_files_in_build_directory <- false
end

module IDX = struct
  let empty = Idx.Empty
  let get_static_symbol = Idx.get_static_symbol
  let find_exn = Idx.find_exn
end

let run ctx routine = ignore (Context.run ctx routine)

(* Parameter persistence now lives in {!Persistence} (gh-ocannl-373) and is context-mediated; the
   old hosted-array-based save/restore helpers were removed with the hosted memory mode
   (gh-ocannl-333). *)

let forward t =
  let fwd = Tensor.consume_forward_code t in
  let comment = Stdlib.Format.asprintf "%a fwd" Tn.pp_label_name t.value in
  Asgns.with_requests
    [ (t.Tensor.value, Tn.Materialize); (t.Tensor.value, Tn.Observe) ]
    { fwd with asgns = Asgns.Block_comment (comment, fwd.asgns) }

let loss_accumulator ?(label = "loss_accum") () =
  NTDSL.init ~mutable_:true ~l:label ~prec:Ir.Ops.single ~o:[ 1 ] ~f:(fun _ -> 0.) ()

let trainable_params loss =
  match loss.Tensor.diff with
  | None -> Set.empty (module Tensor)
  | Some diff ->
      let written = Asgns.collect_written diff.Tensor.backprop.Asgns.asgns in
      Set.filter loss.Tensor.params ~f:(fun p ->
          match p.Tensor.diff with None -> false | Some d -> Set.mem written d.Tensor.grad)

(* The differentiable terminals whose gradient [loss]'s backprop writes: parameters and
   [~grad_spec:Require_grad] leaves alike (gh-ocannl-1743). A terminal is recognized by the
   gh-ocannl-1724 contract -- its backprop owns no [(grad, Bprop)] fragment -- rather than by an
   empty [children] list, which a parameter with a computed initializer does not have. The walk
   stops at terminals (a parameter's children are its initialization, which no gradient flows
   through) and at non-differentiable tensors; the [written] filter drops a leaf detached behind
   {!Operation.stop_gradient}. These are the gradients nothing inside the backprop reads, so they
   are what gradient accumulation keeps and what its per-cycle reset zeroes -- whether a leaf is a
   registered parameter decides its initialization, not its gradient's life cycle. *)
let trained_leaves loss =
  match loss.Tensor.diff with
  | None -> Set.empty (module Tensor)
  | Some diff ->
      let written = Asgns.collect_written diff.Tensor.backprop.Asgns.asgns in
      let visited = ref (Set.empty (module Tensor)) in
      let rec walk acc (t : Tensor.t) =
        if Set.mem !visited t then acc
        else (
          visited := Set.add !visited t;
          match t.Tensor.diff with
          | None -> acc
          | Some d when not (Set.mem d.Tensor.backprop.Asgns.owned (d.Tensor.grad, Asgns.Bprop)) ->
              if Set.mem written d.Tensor.grad then Set.add acc t else acc
          | Some _ ->
              List.fold t.Tensor.children ~init:acc ~f:(fun acc c -> walk acc c.Tensor.subtensor))
      in
      List.fold loss.Tensor.children
        ~init:(Set.empty (module Tensor))
        ~f:(fun acc c -> walk acc c.Tensor.subtensor)

(* The set an optimizer-side helper operates on: [?params] when given -- the way to select a
   [Require_grad] leaf (input optimization, an adversarial perturbation) or a gradient written
   outside this loss's backprop -- and the helper's [derived] default otherwise. An empty derived
   set fails loudly: the helpers would otherwise compile empty or vacuous routines that run as
   no-ops, silently at every stage (gh-ocannl-670). *)
let params_for ~fn_name ?params ~derived ~what loss =
  match params with
  | Some ps -> ps
  | None ->
      if Option.is_none loss.Tensor.diff then
        raise @@ Tensor.Session_error (fn_name ^ ": loss is not differentiable", Some loss);
      let ps = derived loss in
      if Set.is_empty ps then raise @@ Tensor.Session_error (fn_name ^ ": " ^ what, Some loss);
      ps

(* The optimizer's default: the weights it steps. [Require_grad] leaves are left out by design -- an
   adversarial perturbation is stepped apart from the weights, and an input gradient must not
   rescale ({!clip_by_global_norm}) or gate ({!grad_checksum}) the weight step -- and are selected
   through [?params]. *)
let stepped_params_for ~fn_name ?params loss =
  params_for ~fn_name ?params ~derived:trainable_params
    ~what:
      "the loss trains no parameters -- no [loss.params] member's gradient is written by the \
       backprop code (a parameter behind [stop_gradient] is not trained). A non-parameter \
       differentiable leaf ([Operation.init ~mutable_:true ~grad_spec:Require_grad], an optimized \
       input) is not selected by default: pass it in [?params]"
    loss

(** Replaces the zeroing of the given gradient nodes with [Noop] inside a [zero_grads] computation
    (each per-tensor zeroing is a [Fetch] of zeros — see [Tensor.fetch_zeros]). Used by the
    gradient-accumulation variant of {!grad_update}, which must keep zeroing the {e intermediate}
    gradients every micro-step (their backprop contributions are plain [=+] accumulations relying on
    a same-routine reset) while the {e leaf} gradients (parameters' and [Require_grad] leaves', see
    [trained_leaves]) accumulate across micro-steps.

    Only the members of [grads] the computation zeroes ({!Ir.Assignments.field-zeroes}) are
    stripped: a leaf shared with an earlier-constructed loss had its zeroing carried by that loss
    (gh-ocannl-1744), so this one has none to strip -- its reset is a separate routine's, which is
    the common reset two accumulating routines need. The match is by [Fetch] constructor and tnode
    identity, and the [Fetch]es removed must be exactly [grads ∩ zeroes]: a change to how zeroing is
    emitted (a different constructor, a gradient dropping out of the tree) or to the metadata that
    describes it raises here rather than silently keep zeroing leaf gradients -- corrupting the
    accumulation -- or leave a stated reset that no longer runs. Pass only the gradients backprop
    reaches — a parameter detached from the loss (behind {!Operation.stop_gradient}, say) stays in
    [loss.params] while its gradient is neither zeroed nor accumulated. *)
let filter_out_grad_zeroing ~grads (comp : Asgns.comp) =
  let removed = Hash_set.create (module Tn) in
  let result =
    Asgns.filter_leaves comp.asgns ~f:(function
      | Asgns.Fetch { array; _ } when Set.mem grads array ->
          Hash_set.add removed array;
          false
      (* Exhaustive on purpose: a new statement kind must say whether it can zero a gradient. *)
      | Asgns.Fetch _ | Asgns.Accum_op _ | Asgns.Set_vec_unop _ -> true)
  in
  let stated = Set.inter grads comp.Asgns.zeroes in
  let removed = Set.of_list (module Tn) (Hash_set.to_list removed) in
  let drift what nodes =
    invalid_arg
      (Stdlib.Format.asprintf
         "Train.filter_out_grad_zeroing: %s: %s -- the shape of the zero_grads code changed, \
          gradient accumulation would be corrupted"
         what
         (String.concat ~sep:", "
            (List.map (Set.to_list nodes) ~f:(fun tn ->
                 Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name tn)))))
  in
  let missing = Set.diff stated removed in
  if not (Set.is_empty missing) then drift "no zeroing found for accumulated gradient(s)" missing;
  let unstated = Set.diff removed stated in
  if not (Set.is_empty unstated) then
    drift "zeroing found for gradient(s) the computation does not state it zeroes" unstated;
  (* The leaf gradients stay embedded: the surrounding {!grad_update} backprop accumulates into them
     regardless, and they are materialized so they persist across micro-steps. *)
  { comp with Asgns.asgns = result; zeroes = Set.diff comp.Asgns.zeroes removed }

let grad_update ?(setup_for_parallel = false) ?accum_steps ?accum_loss ?loss_scale loss =
  Option.iter accum_steps ~f:(fun k ->
      if k <= 0 then invalid_arg "Train.grad_update: accum_steps must be positive");
  let requests =
    let loss_reqs = [ (loss.Tensor.value, Tn.Materialize); (loss.Tensor.value, Tn.Observe) ] in
    if setup_for_parallel || Option.is_some accum_steps then
      (* Only the leaf gradients the backprop writes ([trained_leaves]): a frozen parameter's
         gradient is never written, so declaring it materialized would demand a buffer nothing
         computes (gh-ocannl-673). Accumulated gradients must persist across runs, which observation
         intent alone does not promise (it leaves [Virtual] open). *)
      Set.fold (trained_leaves loss) ~init:loss_reqs ~f:(fun acc p ->
          ((Option.value_exn ~here:[%here] p.diff).grad, Tn.Materialize) :: acc)
    else loss_reqs
  in
  let zero_grads =
    match loss.Tensor.diff with
    | None ->
        raise @@ Tensor.Session_error ("Train.grad_update: loss is not differentiable", Some loss)
    | Some diff -> (
        match accum_steps with
        | None -> diff.zero_grads
        | Some _ ->
            (* Every leaf gradient the backprop writes ([trained_leaves]), parameter or
               [Require_grad] leaf (gh-ocannl-1743): an input's gradient accumulates like a
               weight's. One detached behind {!Operation.stop_gradient} (a frozen backbone) is still
               in [loss.params], but its gradient is neither zeroed here nor accumulated into, so it
               is not ours to strip -- and demanding a zeroing for it would reject the freezing flow
               outright. *)
            let grads =
              Set.filter_map
                (module Tn)
                (trained_leaves loss)
                ~f:(fun p -> Option.map p.Tensor.diff ~f:(fun d -> d.Tensor.grad))
            in
            filter_out_grad_zeroing ~grads diff.zero_grads)
  in
  let inv_accum = 1. /. Float.of_int (Option.value accum_steps ~default:1) in
  (* Note: the %cd syntax for [loss.grad] does not modify roots. *)
  let comp =
    [%cd
      ~~(loss "forward and gradient update";
         (* In the accumulating branch, referencing [loss] embeds its forward code (the single
            consumption of it), so the one statement computes the loss and accumulates it. *)
         (match accum_loss with
         | Some acc -> acc =+ loss
         | None -> loss.forward);
         ~~(loss "zero grads and backprop";
            zero_grads;
            (match (loss_scale, accum_steps) with
            | Some scale, None -> loss.grad =: scale
            | Some scale, Some _ -> loss.grad =: scale * !.inv_accum ~logic:"."
            | None, Some _ -> loss.grad =: !.inv_accum
            | None, None -> loss.grad =: 1);
            loss.backprop))]
  in
  let comp = Asgns.with_requests requests comp in
  match accum_steps with
  | None -> comp
  | Some k ->
      (* gh-ocannl-1781: the explicit opt-in -- every gradient this micro-step accumulates into
         without zeroing (the stripped leaves, and a shared leaf another loss carries the zeroing
         of) may take [k] runs per reset. *)
      {
        comp with
        accumulation_runs =
          Set.fold
            (Set.diff comp.Asgns.accumulates comp.Asgns.zeroes)
            ~init:(Map.empty (module Tn))
            ~f:(fun runs g -> Map.set runs ~key:g ~data:k);
      }

let zero_params_grads ?params loss =
  let one_param p =
    match p.Tensor.diff with
    | None -> raise @@ Tensor.Session_error ("Train.zero_params_grads: not differentiable", Some p)
    | Some diff -> diff.zero_grads
  in
  let comp =
    Set.to_list
      (params_for ~fn_name:"Train.zero_params_grads" ?params ~derived:trained_leaves
         ~what:"the loss's backprop writes no leaf gradient (no parameter or Require_grad leaf)"
         loss)
    |> List.map ~f:one_param |> Asgns.sequence
  in
  { comp with asgns = Asgns.Block_comment ("zero_params_grads", comp.asgns) }

(* The skeleton of {!grad_checksum} and {!grad_l2_norm}: an observable scalar [acc] that [comp]
   resets to 0, accumulates [term acc p] into over the stepped parameters [p], then post-processes
   with [finish acc]. *)
let reduce_param_grads ~fn_name ~label ?params ~term ~finish loss =
  let params = stepped_params_for ~fn_name ?params loss in
  let acc = loss_accumulator ~label () in
  (* Settle shape inference for the parameters first: the total-reduce einsum of [term] unifies each
     parameter's rows with the spec's row variables, and a parameter row still unsolved at
     settlement would then be refused the close-to-empty guess (row.ml's "You forgot to specify the
     hidden dimension(s)" — a row variable used in an einsum spec is no longer safe to guess).
     Forcing dims here closes e.g. a bias's inferred-empty input row before the spec touches it —
     which is also why these reductions must be called only after the model and the loss are fully
     constructed. *)
  Set.iter params ~f:(fun p -> ignore (Lazy.force p.Tensor.value.Tn.dims));
  let one_param p =
    if Option.is_none p.Tensor.diff then
      raise @@ Tensor.Session_error (fn_name ^ ": not differentiable", Some p);
    term acc p
  in
  let comps = Set.to_list params |> List.map ~f:one_param in
  let reset = [%cd acc =: 0] in
  let comp =
    Asgns.with_requests
      [ (acc.Tensor.value, Tn.Materialize); (acc.Tensor.value, Tn.Observe) ]
      (Asgns.sequence ((reset :: comps) @ finish acc))
  in
  (acc, { comp with asgns = Asgns.Block_comment (label, comp.asgns) })

let grad_checksum ?params loss =
  reduce_param_grads ~fn_name:"Train.grad_checksum" ~label:"grad_checksum" ?params
    ~term:(fun flag p -> [%cd flag =+ id p.grad ~logic:"...|...->... => |->0"])
    ~finish:(fun _ -> [])
    loss

let sgd_one ~learning_rate ?(momentum = 0.0) ?(weight_decay = 0.0) ?(nesterov = false) ?grad_unscale
    ?grad_scale ?update_gate p =
  if Option.is_none p.Tensor.diff then
    raise @@ Tensor.Session_error ("Train.sgd_one: not differentiable", Some p);
  (* The [%cd] payload is written once and the [update_gate] arms differ only where the gating
     actually changes the emitted assignment. Inline declarations ([{ sgd_delta }], [{ sgd_momentum
     }]) are hoisted by the ppx above the enclosing [match]/[if], so an arm that declares a tensor
     and an arm that only reads it name the same tensor. gh-ocannl-2027: the step is meant to last,
     whatever the options: [Context.run] refuses a later run of forward code recomputing [p] over
     it. *)
  let comp =
    Asgns.persisting [ p.Tensor.value ]
    @@ [%cd
         ~~(p "param sgd step";
            (match grad_unscale with
            (* The binary form: a unary [p.grad =* unscale] would be a Pointwise_un, which does not
               broadcast the scalar's closed rows against parameters with input axes. *)
            | Some unscale -> p.grad =: p.grad * unscale ~logic:"."
            | None -> Asgns.empty_comp);
            (* Gradients can only be read as direct operands (not inside subexpressions), hence the
               scaled read is its own statement. *)
            (match grad_scale with
            | Some scale ->
                { sgd_delta } =: p.grad * scale ~logic:".";
                sgd_delta =+ !.weight_decay *. p
            | None -> sgd_delta =: p.grad + (!.weight_decay *. p));
            if Float.(momentum > 0.0) then (
              (* [=:] reading its own lhs makes the buffer read-before-write: the compiler keeps it
                 on the device, carrying its value from one step to the next (gh-ocannl-793). The
                 first step reads allocation's zero, which [zero_valid] declares correct
                 (gh-ocannl-1966). *)
              (match update_gate with
              | None ->
                  { sgd_momentum; zero_valid = true } =: (!.momentum *. sgd_momentum) + sgd_delta
              | Some gate ->
                  sgd_momentum =: where gate ((!.momentum *. sgd_momentum) + sgd_delta) sgd_momentum);
              if nesterov then sgd_delta =+ !.momentum *. sgd_momentum
              else sgd_delta =: sgd_momentum);
            (* The final selection covers every path: without momentum it discards the possibly
               non-finite delta; with momentum the buffer kept its old (finite) value above, and
               this still zeroes the step so [p] is untouched. *)
            (match update_gate with
            | Some gate -> sgd_delta =: where gate sgd_delta 0
            | None -> Asgns.empty_comp);
            p =- learning_rate * sgd_delta ~logic:".")]
  in
  if Float.(momentum > 0.0) then
    let momentum_reqs =
      Set.to_list comp.Asgns.embedded_nodes
      |> List.filter_map ~f:(fun tn -> Option.some_if (Tn.is_zero_valid tn) (tn, Tn.Observe))
    in
    Asgns.with_requests momentum_reqs comp
  else comp

(* gh-ocannl-1776: a stepped tensor whose value [loss]'s forward code re-establishes with a fetch on
   every run. A [Tensor.term_init] (or literal) leaf with at most [limit_constant_fill_size] values
   is such a fetch op, not data, so the next forward pass would silently overwrite every step.
   Refused, naming the fix, rather than promoted to a data-backed node behind the user's back: a
   hidden memory-mode change is the kind of semantics gh-ocannl-1743's audit removed. Only a [Fetch]
   re-establishes; a read-modify-write the forward makes (a running statistic) builds on the stepped
   value instead. This is the early, tensor-naming refusal; [Context.compile]'s (gh-ocannl-1876)
   covers what never reaches here: [sgd_one], hand-written [%cd] steps.

   Both refuse by {!Asgns.forward_fetched}. A slice is no leaf, but [?params] is taken as given and
   a view is differentiable, so one does arrive here: a step through an alias of data reaches the
   parent and stays. Shapes may still be open here, so the alias is taken on trust: a view lowering
   to a copy, whose step the next copy undoes, is refused by [Context.compile].

   A computed node, or a view of one, is the same trap by recomputation (gh-ocannl-1998), and is not
   refused here: [sgd_one] marks its step as meant to last ({!Asgns.persisting}), and [Context]
   refuses what would undo it (gh-ocannl-2027): [compile] a routine carrying the recomputing forward
   with the step, [run] a separate forward's run after the steps, while a forward run once before
   the steps stays legal. *)
let refuse_reestablished ~fn_name loss stepped =
  let fetched = Asgns.forward_fetched loss.Tensor.forward in
  Set.iter stepped ~f:(fun p ->
      if Set.mem fetched p.Tensor.value then
        raise
        @@ Tensor.Session_error
             ( Stdlib.Format.asprintf
                 "%s: %a is fetch-defined: the loss's forward code re-establishes its value on \
                  every run (a [Tensor.term_init] or literal with at most \
                  [limit_constant_fill_size] values is a fetch, not data, and a slice of one \
                  follows it), which would silently undo each step. Build an optimized input \
                  data-backed, with [Operation.init ~mutable_:true ~grad_spec:Require_grad], or \
                  make it a parameter"
                 fn_name Tn.Debug_name.pp (Tensor.debug_name p),
               Some p ))

let sgd_update ~learning_rate ?momentum ?weight_decay ?nesterov ?grad_unscale ?grad_scale
    ?update_gate ?params loss =
  let f =
    sgd_one ~learning_rate ?momentum ?weight_decay ?nesterov ?grad_unscale ?grad_scale ?update_gate
  in
  let stepped = stepped_params_for ~fn_name:"Train.sgd_update" ?params loss in
  refuse_reestablished ~fn_name:"Train.sgd_update" loss stepped;
  let comp = Set.to_list stepped |> List.map ~f |> Asgns.sequence in
  { comp with asgns = Asgns.Block_comment ("sgd_update", comp.asgns) }

let%track3_sexp sequential_loop ~f lowered_bindings =
  let rec loop = function
    | [] -> f ()
    | ({ Idx.static_range = None; static_symbol = _; _ }, _) :: more -> loop more
    | ({ Idx.used_as_extent = true; _ }, _) :: more -> loop more
    | ({ Idx.static_range = Some range; static_symbol = _; _ }, idx) :: more ->
        let old_idx = !idx in
        for i = 0 to range - 1 do
          idx := i;
          loop more
        done;
        idx := old_idx
  in
  loop lowered_bindings

module Lr_schedule = struct
  type kind = Constant | Cosine | Linear | Wsd of { decay_frac : float }

  type t = {
    kind : kind;
    base_lr : float;
    warmup_steps : int;
    total_steps : int;
    final_frac : float;
  }

  let learning_rate t ~step =
    let clamped_frac ~from =
      let denom = t.total_steps - from in
      if denom <= 0 then 1.0
      else Float.max 0.0 @@ Float.min 1.0 @@ (Float.of_int (step - from) /. Float.of_int denom)
    in
    let min_lr = t.base_lr *. t.final_frac in
    (* The [total_steps] clamp outranks warmup: a warmup longer than the horizon (a degenerate but
       constructible config — the record is transparent and unvalidated) must not keep ramping past
       the documented endpoint, so past [total_steps] the decay branch answers (its clamped ratio is
       1 there, i.e. the final value). *)
    let with_warmup decayed =
      if step < t.warmup_steps && step < t.total_steps then
        t.base_lr *. Float.of_int (step + 1) /. Float.of_int t.warmup_steps
      else decayed ()
    in
    match t.kind with
    | Constant -> with_warmup (fun () -> t.base_lr)
    | Cosine ->
        with_warmup (fun () ->
            let ratio = clamped_frac ~from:t.warmup_steps in
            min_lr +. (0.5 *. (1.0 +. Float.cos (Float.pi *. ratio)) *. (t.base_lr -. min_lr)))
    | Linear ->
        with_warmup (fun () ->
            let ratio = clamped_frac ~from:t.warmup_steps in
            min_lr +. ((1.0 -. ratio) *. (t.base_lr -. min_lr)))
    | Wsd { decay_frac } ->
        with_warmup (fun () ->
            let decay_point = Float.to_int ((1.0 -. decay_frac) *. Float.of_int t.total_steps) in
            if step < decay_point then t.base_lr
            else
              let ratio = clamped_frac ~from:decay_point in
              min_lr +. ((1.0 -. Float.sqrt ratio) *. (t.base_lr -. min_lr)))
end

let host_scalar ~l v =
  let ndarray =
    Ir.Ndarray.init_array ~debug:l Ir.Ops.single ~dims:[| 1 |] ~padding:None ~f:(fun _ -> v)
  in
  let t =
    (* Reshape rather than Keep_shape_no_padding: the latter pins the data axis at the default
       basis, which conflicts with the [bcast_if_1] tag (bases are incompatible atoms). *)
    Tensor.term ~grad_spec:Tensor.Prohibit_grad ~init_data:(Asgns.Reshape ndarray) ~label:[ l ]
      ~batch_dims:[] ~input_dims:[]
      ~output_axes:[ (Row.bcast_if_1, 1) ]
      ()
  in
  t

let scheduled_learning_rate ?(label = "learning_rate") schedule =
  let lr = host_scalar ~l:label (Lr_schedule.learning_rate schedule ~step:0) in
  let set_step ctx ~step =
    Context.set_values ctx lr.Tensor.value [| Lr_schedule.learning_rate schedule ~step |]
  in
  (lr, set_step)

let grad_l2_norm ?grad_unscale ?(label = "grad_norm") ?params loss =
  reduce_param_grads ~fn_name:"Train.grad_l2_norm" ~label ?params
    ~term:(fun norm p -> [%cd norm =+ p.grad * p.grad ~logic:"...|...->...; ...|...->... => |->0"])
    ~finish:(fun norm ->
      match grad_unscale with
      | Some unscale ->
          [
            [%cd
              norm =: sqrt norm;
              norm =: norm * unscale ~logic:"."];
          ]
      | None -> [ [%cd norm =: sqrt norm] ])
    loss

type grad_clipping = { grad_norm : Tensor.t; grad_scale : Tensor.t; clip_comp : Asgns.comp }

let clip_by_global_norm ?grad_unscale ?(label = "grad_clip") ?params ~max_norm loss =
  (* Validated because this is where configuration-derived floats arrive: a negative threshold would
     REVERSE gradients (negative ratio), and a nan one fails the ordered comparison and silently
     disables clipping. 0 stays legal — "clip to zero" freezes the gradient term. *)
  if (not (Float.is_finite max_norm)) || Float.(max_norm < 0.) then
    invalid_arg "Train.clip_by_global_norm: max_norm must be finite and nonnegative";
  let grad_norm, norm_comp = grad_l2_norm ?grad_unscale ~label:(label ^ "_norm") ?params loss in
  let grad_scale = host_scalar ~l:(label ^ "_scale") 1. in
  let scale_comp =
    (* Ordered comparison and selection: norm = 0 selects 1 (the division's [inf] is discarded by
       the [Where] selection). The [i => j] copy bridges the axis bases — [clip_sel] inherits the
       norm's default-basis axis while [grad_scale] carries the broadcastable [bcast_if_1] axis
       (distinct spec variables keep the two from unifying — incompatible basis atoms). *)
    [%cd
      { clip_ratio } =: !.max_norm /. grad_norm;
      { clip_sel } =: where (!.max_norm < grad_norm) clip_ratio 1;
      grad_scale =: id clip_sel ~logic:"i => j"]
  in
  let comp = Asgns.sequence [ norm_comp; scale_comp ] in
  {
    grad_norm;
    grad_scale;
    clip_comp = { comp with asgns = Asgns.Block_comment (label, comp.asgns) };
  }

module Outlier_detector = struct
  type t = {
    window : float array;
    mutable count : int; (* Number of recorded values while the window is still filling. *)
    mutable index : int; (* Replacement position once the window is full. *)
  }

  let create ?(window_size = 128) () =
    if window_size <= 0 then
      invalid_arg "Train.Outlier_detector.create: window_size must be positive";
    { window = Array.create ~len:window_size 0.; count = 0; index = 0 }

  let update t v =
    if not (Float.is_finite v) then Float.infinity
    else
      let n = Array.length t.window in
      if t.count < n then (
        t.window.(t.count) <- v;
        t.count <- t.count + 1;
        Float.nan)
      else
        let nf = Float.of_int n in
        let mag = Array.fold t.window ~init:0. ~f:(fun acc x -> Float.max acc (Float.abs x)) in
        let z =
          if Float.(mag = 0.) then
            (* All-zero window: any nonzero [v] is infinitely surprising. *)
            if Float.(v = 0.) then 0. else Float.copysign Float.infinity v
          else
            let smean = Array.fold t.window ~init:0. ~f:(fun acc x -> acc +. (x /. mag /. nf)) in
            let s =
              Array.fold t.window ~init:0. ~f:(fun acc x ->
                  let d = (x /. mag) -. smean in
                  acc +. (d *. d))
            in
            let rstd = Float.sqrt (s /. nf) in
            let num = (v /. mag) -. smean in
            if Float.(rstd = 0.) then
              if Float.(num = 0.) then 0. else Float.copysign Float.infinity num
            else num /. rstd
        in
        t.window.(t.index) <- v;
        t.index <- (t.index + 1) % n;
        z

  let state_tag = "outlier_detector/1"

  let save_state t =
    State_codec.encode ~tag:state_tag
      [
        ("window_size", Int.to_string (Array.length t.window));
        ("count", Int.to_string t.count);
        ("index", Int.to_string t.index);
        ("window", String.concat_array ~sep:"," (Array.map t.window ~f:(Printf.sprintf "%h")));
      ]

  let restore_state t s =
    let d = State_codec.decode ~owner:"Train.Outlier_detector.restore_state" ~tag:state_tag s in
    let fail = State_codec.fail d and int_field = State_codec.int_field d in
    let n = Array.length t.window in
    let saved_n = int_field "window_size" in
    if saved_n <> n then
      failwith
        ("Train.Outlier_detector.restore_state: the state was saved from a detector over a window \
          of " ^ Int.to_string saved_n ^ " samples, but this one's window holds " ^ Int.to_string n
       ^ ": its scores would not continue the saved run's (create it with the saved window_size)");
    let count = int_field "count" and index = int_field "index" in
    (* [index] only advances once the window is full. *)
    if count < 0 || count > n || index < 0 || index >= n || (count < n && index <> 0) then
      fail "inconsistent count and index";
    let window =
      String.split (State_codec.field d "window") ~on:','
      |> List.map ~f:(fun v ->
          match Float.of_string_opt v with
          | Some x when Float.is_finite x -> x
          | _ -> fail "malformed window sample")
      |> Array.of_list
    in
    if Array.length window <> n then fail "window length differs from window_size";
    Array.blit ~src:window ~src_pos:0 ~dst:t.window ~dst_pos:0 ~len:n;
    t.count <- count;
    t.index <- index
end

let materialize_non_literals ?comp t =
  let req_virt =
    Option.value_map comp ~default:(Set.empty (module Tn)) ~f:Asgns.require_virtual_nodes
  in
  let reqs = ref [] in
  Tensor.iter_embedded
    ~f:(fun a ->
      if Tn.mode_is_unspecified a && (not (Tn.known_constant a)) && not (Set.mem req_virt a) then
        reqs := (a, Tn.Materialize) :: !reqs)
    t;
  List.rev !reqs

(* Placement autotuning lives in {!Placement_tuning}; these are its public names. *)

type placement_arm = Placement_tuning.placement_arm = Measured_winner | Force_arm_a | Force_arm_b

let placement_arm_of_string = Placement_tuning.placement_arm_of_string

type shipped = Placement_tuning.shipped = {
  ship_arm : string;
  ship_replayed : bool;
  ship_routine : string;
  ship_report : Autotune.report option;
  ship_compiles : int;
  ship_substituted : bool;
}

let tune_placements = Placement_tuning.tune_placements
let embedded_nodes = Placement_tuning.embedded_nodes
let placement_problem = Placement_tuning.placement_problem
let placement_outcome_digest = Placement_tuning.placement_outcome_digest
let placement_final_identity = Placement_tuning.placement_final_identity
let placement_evidence_clean = Placement_tuning.placement_evidence_clean

(* The untuned compile of the recipes ({!Autotune.untuned_compile}): with
   [model_default_schedule=true] (gh-ocannl-491), the default schedule is picked by the analytic
   cost model ({!Autotune.model_default} — zero timing runs, advisory, falls back to the ordinary
   default pipeline); otherwise the default pipeline with its large GPU contractions seeded with the
   matmul family's reuse-tiled sketch ({!Autotune.seeded_default}, gh-ocannl-1324 — untimed, results
   unchanged). *)
let compile_with_model_gate ?(budgeted = false) ctx comp bindings =
  (* gh-ocannl-498: a memory budget is scored against the DEFAULT schedule pipeline
     ({!Ir.Schedule.maybe_default_schedules}, what [Backends.score_footprint] runs). The model gate
     picks a different segmentation, and alias spans and arena size are functions of the final
     segmentation — so honoring the gate on a budgeted compile would link a layout nobody scored,
     and a plan reported within budget could still exhaust the device. The budget is a constraint
     and the model pick is an advisory optimization, so the constraint wins: a budgeted compile uses
     the pipeline that was scored. The seeded default (gh-ocannl-1324) keeps the default
     segmentation but stages tiles and moves accumulators the scorer did not see, so it yields to
     the budget too. Documented at [memory_budget] in ocannl_config.reference. *)
  if budgeted then (
    if Lazy.force Autotune.model_default_enabled then
      Stdio.eprintf
        "Train: memory_budget is set, so this compile uses the default schedule pipeline that the \
         budget was scored against, not model_default_schedule's pick.\n\
         %!";
    Context.compile ctx comp bindings)
  else Autotune.untuned_compile ctx comp bindings

let memory_budget_setting () =
  let raw = String.strip (Utils.get_global_arg ~arg_name:"memory_budget" ~default:"0") in
  let bad () =
    raise
    @@ Utils.User_error
         (Printf.sprintf
            "Train: ocannl_memory_budget should be a byte count (optionally suffixed K, M or G), \
             the word \"minimize\", or 0 to disable; found: %s"
            raw)
  in
  match String.lowercase raw with
  | "" | "0" | "off" | "false" | "none" -> None
  | "minimize" -> Some Memory_budget.Minimize
  | lower ->
      let lower = Option.value (String.chop_suffix lower ~suffix:"b") ~default:lower in
      let mult, digits =
        match String.chop_suffix lower ~suffix:"k" with
        | Some d -> (1024, d)
        | None -> (
            match String.chop_suffix lower ~suffix:"m" with
            | Some d -> (1024 * 1024, d)
            | None -> (
                match String.chop_suffix lower ~suffix:"g" with
                | Some d -> (1024 * 1024 * 1024, d)
                | None -> (1, lower)))
      in
      let n = match Int.of_string_opt (String.strip digits) with Some n -> n | None -> bad () in
      (* The suffix scaling is where a syntactically fine setting turns into nonsense: "5000000000G"
         parses, then wraps to a negative or tiny target that the planner would honor as an
         unreachably tight budget and rematerialize hard against. Reject instead. *)
      if n <= 0 || n > Int.max_value / mult then bad () else Some (Memory_budget.Bytes (n * mult))

(** gh-ocannl-498: plan [comp]'s inlining decision vector against a device-memory budget and return
    the context to compile it from. [budget] overrides the config key [memory_budget]; with neither,
    this is the identity on [ctx] and returns [None] — the default-off path does not lower, score or
    decide anything. See {!Memory_budget.fit} for what the planner does and what it requires (config
    [buffer_aliasing]). *)
let fit_memory_budget ?budget ?max_candidates ?name ctx comp bindings =
  match match budget with Some _ as b -> b | None -> memory_budget_setting () with
  | None -> (ctx, None)
  | Some budget ->
      let ctx, plan = Memory_budget.fit ?name ?max_candidates ~budget ctx comp bindings in
      (ctx, Some plan)

(** The routine name [comp]'s code derives ({!Asgns.derived_name}), for [caller], a compile entry
    point taking no [?name] ({!to_routine}, {!run_once}). Asked first, so a nameless [comp] is
    refused before any work, naming [caller] and only the fixes [caller] can take:
    {!Asgns.get_name_exn}'s own refusal also offers the compile's [~name], which [caller] does not
    pass on. The code excerpt follows the first line, as in [get_name_exn]'s; an error rendering it
    (a configuration error, say) propagates as it is. *)
let routine_name ~caller (comp : Asgns.comp) =
  match Asgns.derived_name comp.Asgns.asgns with
  | Some name -> name
  | None ->
      let code = Asgns.nameless_code_excerpt comp.Asgns.asgns in
      raise
      @@ Utils.User_error
           (caller
          ^ ": the routine has no name: its code carries no Block_comment naming it. Pass \
             [Train.forward t] rather than the bare [t.forward] (it wraps the code in a comment \
             naming the routine), or name the code with a %cd block comment [~~(\"name\"; code)].\n\
             The code:\n" ^ code)

(** Dumps [comp] as a [.cd] file named [name] in the build directory, for the [?output_cd_file]
    argument of {!to_routine} and {!run_once}. [caller] names the calling function in the error
    raised when the global setting [output_debug_files_in_build_directory] is false. *)
let dump_cd_file ~caller ~name bindings (comp : Asgns.comp) =
  if not Utils.settings.output_debug_files_in_build_directory then
    raise
    @@ Utils.User_error
         (caller ^ ": output_cd_file is true, but output_debug_files_in_build_directory is false");
  let cd_source = Utils.output_to_build_file ~suffix:"-debug" ~extension:".cd" name in
  let static_indices = Idx.bound_symbols bindings in
  match cd_source with
  | None -> ()
  | Some callback -> callback (Asgns.to_doc ~name ~static_indices () comp.Asgns.asgns)

(* gh-ocannl-1762: [result] made responsible for [minted], a context this module derived from the
   caller's [caller] and returns only through [result] -- unless it is [caller]'s own release unit,
   which the caller holds. *)
let adopt_minted ~caller ~minted result =
  if not (Context.same_release_unit minted caller) then
    Context.adopt_ancestor result ~ancestor:minted

(** The gh-ocannl-498 rematerialization seam shared by {!to_routine} and {!run_once}: plan [comp]'s
    inlining decision vector against the budget, compile from the planned context, and only then let
    [budget_report] observe the plan.

    The report fires AFTER the compile so it observes the plan that SHIPPED — a compile or link
    failure must not have announced one. It also keeps a callback from reaching the compile it is
    reporting on: the config gates the scoring depends on ([buffer_aliasing]) are re-read at each
    compile, so a callback that flipped one would make the routine use a layout other than the one
    just scored.

    The plan's decision context is minted here and returned only through its compiled child, so the
    child adopts it (gh-ocannl-1762, {!Context.adopt_ancestor}): releasing the returned context
    releases it too, with the constant pools it holds. *)
let compile_within_budget ?extra_nodes ?budget ?max_candidates ?budget_report ctx comp bindings =
  let planned, budget_plan = fit_memory_budget ?budget ?max_candidates ctx comp bindings in
  let budgeted = Option.is_some budget_plan in
  let compiled, routine =
    Placement_tuning.release_on_raise ~caller:ctx
      ~what:"releasing a memory budget's decision context"
      (fun () -> planned)
      (fun () -> compile_with_model_gate ~budgeted planned comp bindings)
  in
  adopt_minted ~caller:ctx ~minted:planned compiled;
  Placement_tuning.release_on_raise ~caller:ctx
    ~what:"releasing a compile whose shape closure or budget report failed"
    (fun () -> compiled)
    (fun () ->
      (* gh-ocannl-2954: lowering closes shapes when it reads them; a [Noop] routine over an open
         host-backed literal reads none, so close here after admission/compilation succeeds. *)
      Tensor.close_if_open_comp ?extra_nodes comp;
      Option.iter budget_report ~f:(fun f -> Option.iter budget_plan ~f));
  (compiled, routine)

let guess_requests ~ctx comp =
  let req_virt = Asgns.require_virtual_nodes comp in
  let plc = Context.placements ctx in
  Set.fold (Asgns.guess_materialized comp.Asgns.asgns) ~init:[] ~f:(fun acc tn ->
      if Set.mem req_virt tn || Tn.known_virtual tn || Tn.Placements.known_virtual plc tn then acc
      else (tn, Tn.Materialize) :: (tn, Tn.Observe) :: acc)

let%track7_sexp to_routine (ctx : Context.t) ?(output_cd_file = false) ?(requests = []) ?budget
    ?max_candidates ?budget_report bindings comp =
  let caller = "Train.to_routine" in
  let name = routine_name ~caller comp in
  if output_cd_file then dump_cd_file ~caller ~name bindings comp;
  (* Merge caller requests first so [guess_requests] sees any caller [Require_virtual] passed
     through [~requests] identically to [Assignments.with_requests] (ahrefs/ocannl#1000). *)
  let comp = Asgns.with_requests requests comp in
  let comp = Asgns.with_requests (guess_requests ~ctx comp) comp in
  (* gh-ocannl-498: budget planning goes AFTER the output-materialization requests above (those
     nodes must not be flip candidates) and BEFORE the compile whose placements it steers. Off by
     default: with no budget this is the identity and the compile below is unchanged. *)
  compile_within_budget ?budget ?max_candidates ?budget_report ctx comp bindings

let ranged_launch_param (s : Idx.static_symbol) =
  if Row.is_used_as_slice s then Some "batch-slice index"
  else if Row.is_used_as_extent s then Some "symbolic extent"
  else Option.map s.Idx.static_range ~f:(fun _ -> "ranged static index")

let bind_all_to_zero (routine : Context.routine) =
  List.iter routine.Context.bindings ~f:(fun (_, r) -> r := 0)

let init_params ?(reinit_all = false) ctx bindings t =
  let skip =
    if reinit_all then None
    else
      (* Check which params are already initialized. *)
      Some
        (Set.fold t.Tensor.params
           ~init:(Map.empty (module Tn))
           ~f:(fun skip p ->
             if Context.is_initialized ctx p.Tensor.value then
               Map.set skip ~key:p.Tensor.value ~data:()
             else skip))
  in
  let comp = Tensor.init_params ?skip t in
  (* Mirror the selected parameter initialization graph, including parameters read by another
     parameter's initializer. Those must be restored before executing the dependent initializer. *)
  let rec collect_host_params nodes (t : Tensor.t) =
    Set.fold t.params ~init:nodes ~f:(fun nodes p ->
        if Option.exists skip ~f:(fun skip -> Map.mem skip p.Tensor.value) then nodes
        else
          let nodes =
            if Ir.Host_inits.mem p.Tensor.value then Set.add nodes p.Tensor.value else nodes
          in
          collect_host_params nodes p)
  in
  let host_params = collect_host_params (Set.empty (module Tn)) t in
  (* Materialize and observe the parameters being initialized so they persist and are inspectable on
     demand. *)
  let comp = Asgns.with_requests (guess_requests ~ctx comp) comp in
  (* Linking initializes newly allocated literal buffers. Reinitialization must also restore
     existing host-backed parameters (gh-ocannl-641), which have no executable forward initializer.
     Upload after compilation finalizes shapes, before running computed initializers that may read
     these parameters. A newly linked buffer needs no second upload during ordinary
     initialization. *)
  let compiled, routine = Context.compile ctx comp bindings in
  (* Initialization runs once, not per launch-parameter value: it binds every parameter to 0,
     explicitly, since linking leaves them unassigned (gh-ocannl-940). *)
  bind_all_to_zero routine;
  (* gh-ocannl-1859: a failure leaves the caller nothing to release this through, and an upload's
     value is the one holding what it allocated. *)
  let latest = ref compiled in
  Placement_tuning.release_on_raise ~caller:ctx ~what:"releasing a failed initialization's context"
    (fun () -> !latest)
    (fun () ->
      Set.iter host_params ~f:(fun tn ->
          if reinit_all || not (Context.is_initialized !latest tn) then
            latest :=
              Context.from_host !latest tn (Lazy.force (Option.value_exn (Ir.Host_inits.find tn))));
      Context.run !latest routine)

let%track3_sexp run_once ?(output_cd_file = false) ?(skip_init = false) ?reinit_all
    ?(bindings = IDX.empty) ?(launch_values = []) ?(requests = []) ?budget ?max_candidates
    ?budget_report ~f ctx (t : Tensor.t) : Context.t =
  (* A one-off run (gh-ocannl-1629): the caller's values, an unranged parameter at 0, and a ranged
     one the caller left out refused -- first, so a refusal leaves [t] as it was (its forward code
     not yet consumed) for a retry with values. [t]'s construction already claimed any batch-slice
     role [ranged_launch_param] reads. *)
  let launch =
    Idx.resolve_launch_values ~caller:"Train.run_once" ~ranged:ranged_launch_param
      ~hint:
        "pass each one's value through ~launch_values, or, to run every value of the range, \
         compile with Train.to_routine and iterate with Train.sequential_loop"
      launch_values (Idx.bound_symbols bindings)
  in
  (* Compute the update early, to ensure the shape inference is done. *)
  let update =
    Asgns.with_requests
      ((t.Tensor.value, Tn.Materialize) :: (t.Tensor.value, Tn.Observe) :: requests)
      (f t)
  in
  let caller = "Train.run_once" in
  let name = routine_name ~caller update in
  if output_cd_file then dump_cd_file ~caller ~name bindings update;
  let initialized =
    if skip_init || Set.is_empty t.params then ctx else init_params ?reinit_all ctx bindings t
  in
  let compiled, routine =
    Placement_tuning.release_on_raise ~caller:ctx ~what:"releasing an initialization context"
      (fun () -> initialized)
      (fun () ->
        compile_within_budget
          ~extra_nodes:(Set.singleton (module Tn) t.Tensor.value)
          ?budget ?max_candidates ?budget_report initialized update bindings)
  in
  (* gh-ocannl-1762: the initialization context is an ancestor the caller never holds, so the
     returned context releases it (and the parameter pools it owns) with its own. *)
  adopt_minted ~caller:ctx ~minted:initialized compiled;
  (* gh-ocannl-1859: and when the run fails, nobody receives that context. *)
  Placement_tuning.release_on_raise ~caller:ctx ~what:"releasing a failed run's context"
    (fun () -> compiled)
    (fun () ->
      Idx.copy_launch_values ~from:launch routine.Context.bindings;
      Context.run compiled routine)

let forward_once ?output_cd_file ?(skip_init = false) ?reinit_all ?(bindings = IDX.empty)
    ?launch_values ?requests ?budget ?max_candidates ?budget_report ctx t =
  run_once ?output_cd_file ~skip_init ?reinit_all ~bindings ?launch_values ?requests ?budget
    ?max_candidates ?budget_report ~f:forward ctx t

let update_once ?output_cd_file ?(skip_init = false) ?reinit_all ?(bindings = IDX.empty)
    ?launch_values ?requests ?budget ?max_candidates ?budget_report ctx t =
  run_once ?output_cd_file ~skip_init ?reinit_all ~bindings ?launch_values ?requests ?budget
    ?max_candidates ?budget_report ~f:grad_update ctx t

let%debug7_sexp printf ?here ?(with_grad = true) ?(with_code = false) ?(with_low_level = false)
    ?(style = `Default) (ctx : Context.t) (t : Tensor.t) : unit =
  Tensor.print ?here ~ctx ~with_grad ~with_code ~with_low_level style t

let printf_tree ?here ?with_value ?(with_grad = true) ?(depth = 9) (ctx : Context.t) t =
  Tensor.print_tree ?here ~ctx ?with_value ~with_grad ~depth t
