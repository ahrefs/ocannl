open Ocannl
open Nn_blocks.DSL_modules
[@@@warning "-unused-var"]
let let_bound a b =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some (let add ?label:_ a b = NTDSL.sub a b in add a b))
         "w") () in
    w
let let_unlabelled a b =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some (let add a b = NTDSL.sub a b in add a b)) "w") () in
    w
let let_pattern a b =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some
                        (let (add, _) = ((fun a b -> NTDSL.sub a b), ()) in
                         add a b)) "w") () in
    w
let let_rec a b swaps =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some
                        (let rec add ?label:_ a b =
                           if let open Stdlib in (!swaps) > 0
                           then (decr swaps; add ?label:(Some ["add"]) b a)
                           else NTDSL.sub a b in
                         add a b)) "w") () in
    w
let let_outer_name a b =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some
                        (let add a b =
                           let sum = add ?label:(Some ["sum"]) a b in
                           NTDSL.sub sum b in
                         add a b)) "w") () in
    w
let branch_scope own a b =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some
                        (if own
                         then let add a b = NTDSL.sub a b in add a b
                         else NTDSL.add a b)) "w") () in
    w
let infix a b =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some (let (-) a b = NTDSL.add a b in a - b)) "w") () in
    w
let power a =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some
                        (let ( **. ) base _ = NTDSL.relu base in
                         a **. (TDSL.number ?label:None 2.0))) "w") () in
    w
let pipeline a b =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some
                        (let sub b a = NTDSL.sub a b in
                         let __x = a in (sub b) __x)) "w") () in
    w
let sequence a b =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some (let add a b = NTDSL.sub a b in ignore b; add a b))
         "w") () in
    w
let escaped_call a b =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some (let add a b = NTDSL.sub a b in add a b)) "w") () in
    w
let escaped_head a b =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some (let add a b = NTDSL.sub a b in add a b)) "w") () in
    w
let parameter_before_unit =
  let open! TDSL.O in
    fun (uniform : unit -> Tensor.op_fun) () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some (uniform () : _)) "w") () in
      w
let labelled_before_unit =
  let open! TDSL.O in
    fun ~stretch:(stretch : Tensor.t -> Tensor.op_fun) a () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some (stretch a : _)) "w") () in
      w
let escaped_parameter =
  let open! TDSL.O in
    fun add a b () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some (add a b)) "w") () in
      w
let escaped_branch =
  let open! TDSL.O in
    fun ~own add a b () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some (if own then add a b else NTDSL.add a b)) "w")
          () in
      w
let escaped_literal =
  let open! TDSL.O in
    fun add a () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some (add a (!. 1.0))) "w") () in
      w
let parameter_pipeline =
  let open! TDSL.O in
    fun (|>) a b () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some (a |> b)) "w") () in
      w
module Own_add =
  struct let add a b = NTDSL.sub a b
         let stretch a = NTDSL.neg a end
let name_from_open a b =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some (let open! Own_add in NTDSL.add a b)) "w") () in
    w
let name_through_open a b =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some (let open! Own_add in Own_add.add a b)) "w") () in
    w
let let_then_open a b =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some
                        (let add a _ = NTDSL.relu a in
                         let _ = add in let open! Own_add in add a b)) "w")
        () in
    w
let apart a b = NTDSL.sub a b
let arm k a b =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some
                        (match k with | 0 -> NTDSL.add a b | _ -> apart a b))
         "w") () in
    w
let arm_under_open k a =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some
                        (let open! Own_add in
                           match k with | 0 -> stretch a | _ -> NTDSL.relu a))
         "w") () in
    w
let arm_with_open k a =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some
                        (match k with
                         | 0 -> let open Own_add in stretch a
                         | _ -> NTDSL.relu a)) "w") () in
    w
let arm_own k a b =
  let open! TDSL.O in
    let w =
      (TDSL.param ?more_label:None ?value:None ?values:None
         ?param_init:(Some
                        (let add a b = NTDSL.sub a b in
                         match k with | 0 -> add a b | _ -> NTDSL.relu a))
         "w") () in
    w
let arm_parameter =
  let open! TDSL.O in
    fun ~k ~stretch:(stretch : Tensor.t -> Tensor.op_fun) a () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some
                          (match k with | 0 -> stretch a | _ -> NTDSL.relu a))
           "w") () in
      w
let inner_pipeline_parameter =
  let open! TDSL.O in
    fun (|>) a b () ->
      let w =
        (TDSL.param ?more_label:None ?value:None ?values:None
           ?param_init:(Some (let _ = () in a |> b)) "w") () in
      w
let () =
  let source =
    Tensor.term_init [|2.;(-4.);8.;(-16.)|] ~grad_spec:Prohibit_grad () in
  let other = Tensor.term_init [|1.;2.;(-3.);4.|] ~grad_spec:Prohibit_grad () in
  let ctx =
    Train.forward_once
      ~requests:[((source.Tensor.value), Materialize);
                ((other.Tensor.value), Materialize)] (Context.cpu ())
      (TDSL.O.add source other) in
  let sum = [|3.;(-2.);5.;(-12.)|]
  and difference = [|1.;(-6.);11.;(-20.)|] in
  let negated = [|(-2.);4.;(-8.);16.|] in
  let cases =
    [("let", (let_bound source other), difference);
    ("let without a label", (let_unlabelled source other), difference);
    ("let with a tuple pattern", (let_pattern source other), difference);
    ("let rec, swapping once", (let_rec source other (ref 1)),
      [|(-1.);6.;(-11.);20.|]);
    ("let over the outer name", (let_outer_name source other),
      [|2.;(-4.);8.;(-16.)|]);
    ("branch with its own binding", (branch_scope true source other),
      difference);
    ("branch without one", (branch_scope false source other), sum);
    ("infix operator", (infix source other), sum);
    ("power operator", (power source), [|2.;0.;8.;0.|]);
    ("pipeline", (pipeline source other), difference);
    ("sequence", (sequence source other), difference);
    ("escaped call", (escaped_call source other), difference);
    ("escaped head", (escaped_head source other), difference);
    ("constrained call of a parameter before ()",
      (parameter_before_unit (fun () -> NTDSL.sub source other) ()),
      difference);
    ("constrained call of a labelled parameter before ()",
      (labelled_before_unit ~stretch:(fun a -> NTDSL.sub a other) source ()),
      difference);
    ("escaped call of a parameter before ()",
      (escaped_parameter (fun a b -> NTDSL.sub a b) source other ()),
      difference);
    ("escaped branch calling the parameter",
      (escaped_branch ~own:true (fun a b -> NTDSL.sub a b) source other ()),
      difference);
    ("escaped branch calling the DSL",
      (escaped_branch ~own:false (fun a b -> NTDSL.sub a b) source other ()),
      sum);
    ("escaped call with an embedded number",
      (escaped_literal (fun a b -> NTDSL.sub a b) source ()),
      [|1.;(-5.);7.;(-17.)|]);
    ("pipeline operator before ()",
      (parameter_pipeline (fun a b -> NTDSL.sub a b) source other ()),
      difference);
    ("name from an open", (name_from_open source other), sum);
    ("name qualified by its module", (name_through_open source other),
      difference);
    ("let, then an open", (let_then_open source other), difference);
    ("an arm calling the DSL", (arm 0 source other), sum);
    ("an arm calling an outer function", (arm 1 source other), difference);
    ("an arm under an open", (arm_under_open 0 source), negated);
    ("an arm with an open", (arm_with_open 0 source), negated);
    ("an arm calling a local add", (arm_own 0 source other), difference);
    ("an arm calling a parameter before ()",
      (arm_parameter ~k:0 ~stretch:(fun a -> NTDSL.sub a other) source ()),
      difference);
    ("escaped pipeline operator before ()",
      (inner_pipeline_parameter (fun a b -> NTDSL.sub a b) source other ()),
      difference)] in
  let requests =
    List.concat_map
      (fun (_, t, _) ->
         [((t.Tensor.value), Ir.Tnode.Materialize);
         ((t.Tensor.value), Ir.Tnode.Observe)]) cases in
  let combined =
    List.fold_left (fun acc (_, t, _) -> TDSL.O.add acc t)
      (TDSL.O.add source other) cases in
  let ctx = Train.forward_once ~requests ctx combined in
  List.iter
    (fun (name, t, expected) ->
       Verdict.Claims.pf "%s: the initializer computes its expected values"
         name
         (Array.for_all2 Float.equal (Context.get_values ctx t.Tensor.value)
            expected)) cases
