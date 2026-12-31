(* gh-ocannl-3245: an initializing accumulation gives [lhs = neutral; lhs = lhs accum rhs], as
   docs/syntax_extensions.md defines it, whether or not each cell is written once.

   Lowering skips the read of the target when no cell gets two contributions, and it used to store
   the operand itself then. That is right only where [neutral accum e = e]: [x =:- w] stored [+w],
   [x =:/ w] stored [w], and [x =:|| w] stored a nonzero [w] as it was. So one axis size changed the
   sign.

   Every initializing operator of [%cd] runs as a reduction [ji => i] with [j] of size 1 (each cell
   written once) and of size 2 (the control, which reads the target), and as the reverse scatter of
   a concatenation, whose lowering decides per target. The expected value folds the host's
   [Ops.interpret_binop] from the neutral element. The operators are the ones [Ops] gives an
   initializing spelling, so a new one without a case fails here.

   Operands are dyadic, so results are exact, but for the exponentials, whose truncations are. Not
   covered: a NaN operand of a maximum and the sign of a zero, which [Ops.neutral_is_identity]
   leaves open, and an operand that is the target itself (gh-ocannl-3244). *)

open Base
open Ocannl.Operation.DSL_modules
module Asgns = Ir.Assignments
module Ops = Ir.Ops
module Tn = Ir.Tnode
open Verdict.Claims

let () = Stdio.eprintf "backend: %s\n" (Context.backend_name (Context.auto ()))
let n = 4

let initializing_ops =
  List.filter Ops.all_of_binop ~f:(fun op ->
      match Ops.assign_op_cd_syntax ~initialize_neutral:true op with
      | syntax -> not (String.equal syntax (Ops.assign_op_cd_syntax ~initialize_neutral:false op))
      | exception Invalid_argument _ -> false)

let spelled = Ops.assign_op_cd_syntax ~initialize_neutral:true

let neutral prec op =
  match Ops.neutral_elem_at prec op with Either.First c -> c | Second bits -> Int64.to_float bits

(* Every step lands in the target's slot, which truncates at an integer precision. *)
let documented ~prec accum contributions =
  List.fold contributions ~init:(neutral prec accum) ~f:(fun acc e ->
      let v = Ops.interpret_binop accum acc e in
      if Ops.is_integer prec then Float.round_towards_zero v +. 0. else v)

(* Four decimals hold every value here exactly. *)
let show a = String.concat_array ~sep:" " (Array.map a ~f:(Printf.sprintf "%.4f"))

let node ~prec label dims =
  let t = NTDSL.term ~label:[ label ] ~batch_dims:[] ~input_dims:[] ~output_dims:dims () in
  Tn.update_prec t.Tensor.value prec;
  t

(* What the statement accumulates with, and whether lowering may skip the read of its target. *)
let initializing_leaf (comp : Asgns.comp) =
  Asgns.find_map_leaves comp.asgns ~f:(function
    | Asgns.Accum_op { initialize_neutral = true; accum; projections; _ } ->
        Some (accum, Ir.Affine.is_injective (Lazy.force projections))
    | _ -> None)
  |> Option.value_exn ~here:[%here]

(* The targets start from old contents no result has, so a statement that reads them shows. *)
let execute ~name ~operand ~targets comp =
  let old tn = (tn, Array.create ~len:(Tn.num_elems tn) 99.) in
  let seed = operand :: List.map targets ~f:old in
  let ctx =
    List.fold seed ~init:(Context.auto ()) ~f:(fun ctx (tn, v) -> Context.set_values ctx tn v)
  in
  let requests =
    List.concat_map (List.map seed ~f:fst) ~f:(fun tn -> [ (tn, Tn.Materialize); (tn, Tn.Observe) ])
  in
  let ctx, routine = Context.compile ~name ~requests ctx comp Ir.Indexing.Empty in
  let ctx = Context.run ctx routine in
  List.map targets ~f:(Context.get_values ctx)

let same got want = Array.equal Float.equal got want

type case = {
  code : Tensor.t -> Tensor.t -> Asgns.comp;  (** the statement, given the target and operand *)
  rows : float array * float array;  (** the operand's rows, [j = 0] and [j = 1] *)
  int_rows : (float array * float array) option;
      (** the same at [int32]; [None] where the operator is refused there *)
}

let signed = [| 4.; -2.; 0.5; 8. |]
let zeroed = [| 4.; 0.; -2.; 0. |]

(* 2^24 + 1 is no [single]: an integer accumulation that went through one would miss it. *)
let ints = [| 16777217.; -3.; 1.; 2. |]
let int_zeroed = [| 3.; 0.; 1.; -2. |]

let arithmetic code =
  { code; rows = (signed, [| 2.; 8.; -4.; 0.25 |]); int_rows = Some (ints, [| 5.; 2.; -7.; 1. |]) }

(* A gate returns one of its operands, so its fold depends on the order; equal rows give one
   value. *)
let gate code = { code; rows = (signed, signed); int_rows = Some (ints, ints) }

let connective code =
  {
    code;
    rows = (zeroed, [| 0.; 0.; 1.; 8. |]);
    int_rows = Some (int_zeroed, [| 0.; 0.; 5.; 4. |]);
  }

let cases =
  [
    arithmetic (fun x w -> [%cd x =:+ id w ~logic:"ji => i"]);
    arithmetic (fun x w -> [%cd x =:- id w ~logic:"ji => i"]);
    arithmetic (fun x w -> [%cd x =:* id w ~logic:"ji => i"]);
    arithmetic (fun x w -> [%cd x =:/ id w ~logic:"ji => i"]);
    { (arithmetic (fun x w -> [%cd x =:** id w ~logic:"ji => i"])) with int_rows = None };
    gate (fun x w -> [%cd x =:?/ id w ~logic:"ji => i"]);
    gate (fun x w -> [%cd x =:?^ id w ~logic:"ji => i"]);
    connective (fun x w -> [%cd x =:|| id w ~logic:"ji => i"]);
    connective (fun x w -> [%cd x =:&& id w ~logic:"ji => i"]);
    arithmetic (fun x w -> [%cd x =:@^ id w ~logic:"ji => i"]);
    arithmetic (fun x w -> [%cd x =:@- id w ~logic:"ji => i"]);
  ]

let routine = ref 0

(* [value] is what the operand of [accum] is at a cell of [w]. *)
let reduction ?(suffix = "") ?(value = Fn.id) ~prec ~rows:(row1, row2) code =
  let run size =
    let x = node ~prec "x" [ n ] and w = node ~prec "w" [ size; n ] in
    let comp = code x w in
    let accum, once = initializing_leaf comp in
    let rows = List.take [ row1; row2 ] size in
    let want =
      Array.init n ~f:(fun i -> documented ~prec accum (List.map rows ~f:(fun r -> value r.(i))))
    in
    Int.incr routine;
    let got =
      execute
        ~name:(Printf.sprintf "ans_reduce_%d" !routine)
        ~operand:(w.value, Array.concat rows)
        ~targets:[ x.value ] comp
      |> List.hd_exn
    in
    let label = Printf.sprintf "%s %s%s, j=%d" (Ops.prec_string prec) (spelled accum) suffix size in
    Stdio.printf "%s: documented [%s]\n" label (show want);
    Stdio.eprintf "%s: got [%s] (not part of the golden)\n" label (show got);
    pf "%s: each cell is written once exactly when j has size 1" label (Bool.equal once (size = 1));
    pf "%s: the value is the documented one" label (same got want);
    accum
  in
  let accum = run 1 in
  ignore (run 2 : Ops.binop);
  accum

(* The gradient scatter of a concatenation, made initializing with each operator: [%cd] cannot spell
   one, and the front end emits only [=+]. *)
let scatter accum =
  let%op u = { u = 0.5 } in
  let%op v = { v = 0.5 } in
  let%op cat = (u, v) ++^ "b; c => b^c" [ "b"; "c" ] in
  Shape.set_dim b 1;
  Shape.set_dim c 3;
  let grad_of t = (Option.value_exn ~here:[%here] t.Tensor.diff).Tensor.grad in
  let backprop = (Option.value_exn ~here:[%here] cat.Tensor.diff).Tensor.backprop in
  let leaf =
    Asgns.find_map_leaves backprop.asgns ~f:(function
      | Asgns.Accum_op ({ rhs = Rev_sides _; _ } as r) ->
          Some (Asgns.Accum_op { r with initialize_neutral = true; accum })
      | _ -> None)
    |> Option.value_exn ~here:[%here]
  in
  let row = match accum with Ops.Or | Ops.And -> zeroed | _ -> signed in
  let want = Array.map row ~f:(fun e -> documented ~prec:Ops.single accum [ e ]) in
  let got =
    execute
      ~name:("ans_scatter_" ^ Ops.binop_cd_fallback_syntax accum)
      ~operand:(grad_of cat, row)
      ~targets:[ grad_of u; grad_of v ]
      (Asgns.to_comp (Asgns.Leaf leaf))
    |> Array.concat
  in
  Stdio.eprintf "scatter %s: got [%s] (not part of the golden)\n" (spelled accum) (show got);
  Stdio.printf "scatter %s: documented [%s]\n" (spelled accum) (show want);
  pf "scatter %s: the value is the documented one" (spelled accum) (same got want)

(* The statement of [neutral accum e = e] against the operators' own meaning: what it allows holds
   at every probe, and what it refuses fails at one, so it gives up no store. *)
let check_statement prec =
  let probes = [ -3.; -1.; 0.; 1.; 2.; 7. ] in
  let probes = if Ops.is_integer prec then probes else 0.5 :: -0.25 :: probes in
  let kept accum e = Float.equal (documented ~prec accum [ e ]) e in
  let name = Ops.prec_string prec in
  let allowed, refused =
    List.partition_tf initializing_ops ~f:(Ops.neutral_is_identity prec ~operand:(Unop Identity))
  in
  let spell ops = String.concat ~sep:" " (List.map ops ~f:spelled) in
  Stdio.printf "%s: stores any operand: %s\n%s: accumulates: %s\n" name (spell allowed) name
    (spell refused);
  p_all (name ^ ": an operator that stores its operand keeps every probe") allowed ~f:(fun op ->
      List.for_all probes ~f:(kept op));
  p_all (name ^ ": an operator that accumulates changes some probe") refused ~f:(fun op ->
      List.exists probes ~f:(fun e -> not (kept op e)));
  let truths = List.filter refused ~f:(Ops.neutral_is_identity prec ~operand:(Unop Not)) in
  Stdio.printf "%s: stores a truth value: %s\n" name (spell truths);
  p_all (name ^ ": an operator that stores a truth value keeps both") truths ~f:(fun op ->
      List.for_all [ 0.; 1. ] ~f:(kept op))

let () =
  Tensor.unsafe_reinitialize ();
  List.iter [ Ops.single; Ops.int32 ] ~f:check_statement;
  let covered =
    List.map cases ~f:(fun { code; rows; _ } -> reduction ~prec:Ops.single ~rows code)
  in
  p_empty "every initializing operator of %cd has a case" ~over:initializing_ops
    (List.filter initializing_ops ~f:(fun op -> not (List.mem covered op ~equal:Ops.equal_binop)));
  List.iter cases ~f:(fun { code; int_rows; _ } ->
      Option.iter int_rows ~f:(fun rows ->
          ignore (reduction ~prec:Ops.int32 ~rows code : Ops.binop)));
  (* The operand's value can lie outside an integer slot, being computed in C's [int] or in float,
     and the neutral element of an extremum is the end of the slot's range. [exp]'s probes stay
     clear of the integers, where a backend's rounding would decide the truncation. *)
  List.iter
    [ (Ops.byte, 200., [| 6.; 1.; 7.; 2. |]); (Ops.uint16, 40000., [| 12.; 1.; 13.; 2. |]) ]
    ~f:(fun (prec, big, exponents) ->
      let rows = ([| big; 100.; 3.; big |], [| 7.; big; 1.; big |]) in
      List.iter
        [
          (" of a sum", (fun e -> e +. e), rows, fun x w -> [%cd x =:@- w + w ~logic:"ji; ji => i"]);
          (" of a negative", Float.neg, rows, fun x w -> [%cd x =:@^ neg w ~logic:"ji => i"]);
          ( " of an exponential",
            Float.exp,
            (exponents, [| 1.; 7.; 2.; 2. |]),
            fun x w -> [%cd x =:@- exp w ~logic:"ji => i"] );
        ]
        ~f:(fun (suffix, value, rows, code) ->
          ignore (reduction ~suffix ~value ~prec ~rows code : Ops.binop)));
  (* A truth value is stored as it is. *)
  let truth e = if Float.(e = 0.) then 1. else 0. in
  List.iter
    [
      (fun x w -> [%cd x =:|| not w ~logic:"ji => i"]);
      (fun x w -> [%cd x =:&& not w ~logic:"ji => i"]);
    ]
    ~f:(fun code ->
      ignore
        (reduction ~suffix:" of a negation" ~value:truth ~prec:Ops.single
           ~rows:(zeroed, [| 0.; 0.; 1.; 8. |])
           code
          : Ops.binop));
  List.iter initializing_ops ~f:scatter
