(* gh-ocannl-1965: what placement may change at a narrow precision. The contract is in
   docs/precision_inference.md: a store rounds, a narrowing read rounds (a [where] selecting among
   reads, one narrowing, is one: gh-ocannl-2811), a narrow constant is rounded at lowering
   (gh-ocannl-2046), and virtual narrow arithmetic and a virtual accumulation have no store, so they
   stay at the precision they render at. So placement decides a value exactly where that precision
   is wider than the node's storage (gh-ocannl-517's policy). This pins both directions, on every
   backend and under each narrow-compute policy: the values agree where the precisions do, and where
   they do not the virtual form holds exactly the unrounded value.

   Whether a precision is wider is the backend's own answer ([Context.codegen_capabilities]), the
   same functions code generation reads, so a claim here predicts from the renderer's precisions and
   checks the executed value against them; nothing restates a per-backend table.

   Every input lies on the narrow grid and every expectation is exact by construction, so the claims
   are equalities and their digits go to stderr. With [u] the narrow ulp at 1 and [e = 3/8 u], [1 +
   e] rounds to [1], and [3 (1 + e)] rounds up to [3 + 2 u], the grid point above 3: that is what
   carries an omitted rounding past the store of a slot of the node's own precision, where a single
   factor would be rounded away. All three fit f32 exactly. *)

open! Base
open Ocannl.Operation.DSL_modules
module Train = Ocannl.Train
module Tn = Ir.Tnode
module Ops = Ir.Ops
open Verdict.Claims

type form = Virtual | Materialized

let forms = [ ("materialized", Materialized); ("virtual", Virtual) ]

let place form (t : Tensor.t) =
  match form with
  | Virtual -> Tensor.with_forward_requests [ (t.Tensor.value, Require_virtual) ] t
  | Materialized -> Tensor.with_forward_requests [ (t.Tensor.value, Materialize) ] t

(* The placement the compile resolved, from the context that ran it: a declared intent alone would
   let a case compare a form with itself. *)
let placed ~label ctx (t : Tensor.t) form =
  let plc = Context.placements ctx in
  Stdio.eprintf "%s: node placed %s (not part of the golden)\n" label
    (Tn.debug_memory_mode (Tn.Placements.get plc t.value));
  match form with
  | Virtual -> Tn.Placements.known_virtual plc t.value
  | Materialized -> Tn.Placements.known_non_virtual plc t.value

let ulp prec = 2. **. Float.of_int (1 - Ops.significand_bits prec)
let excess prec = 3. /. 8. *. ulp prec
let leaf ~prec l v = NTDSL.init ~l ~prec ~o:[ 1 ] ~f:(fun _ -> v) ()

let forward_values y ~out_prec =
  Tn.update_prec y.Tensor.value out_prec;
  let ctx = Train.forward_once (Context.auto ()) y in
  (Context.get_values ctx y.Tensor.value, ctx)

let forward y ~out_prec =
  let values, ctx = forward_values y ~out_prec in
  (values.(0), ctx)

let backend = Context.backend_name (Context.auto ())
let every_backend = Verdict.leg ~when_:true ~on:backend ()

(* [node] makes the node under test, which [read] consumes. The predictions are the value of each
   form, already resolved from the backend's precisions by the caller. A run happens only where
   [leg] is open. *)
let check ?(leg = every_backend) name ~node ~read ~materialized ~virtual_ =
  List.iter forms ~f:(fun (where, form) ->
      let label = name ^ ", " ^ where in
      let expected = match form with Virtual -> virtual_ | Materialized -> materialized in
      let run =
        lazy
          (Tensor.unsafe_reinitialize ();
           let t = node () in
           let t = place form t in
           let v, ctx = read t in
           Stdio.eprintf "%s: reads %h, predicted %h (not part of the golden)\n" label v expected;
           (placed ~label ctx t form, v))
      in
      in_legf ~leg "%s: placed as asked" label (fun l -> p l (fst (Lazy.force run)));
      in_legf ~leg "%s: gives what the precisions predict" label (fun l ->
          p l Float.(snd (Lazy.force run) = expected)))

(* The two slots a read can sit in. The first shows the node's value directly. The second is a store
   at the node's own precision, whose rounding would hide a single factor. *)
let in_slots ?(leg = every_backend) name ~prec ~node ~wider ~rounded ~unrounded =
  let u = ulp prec in
  pf "%s: the rounded and the unrounded value differ" name Float.(rounded <> unrounded);
  check ~leg (name ^ ", read in an f32 slot") ~node
    ~read:(fun t ->
      let one = leaf ~prec:Ops.single "one" 1. in
      let%op y = t *. one in
      forward y ~out_prec:Ops.single)
    ~materialized:rounded
    ~virtual_:(if wider then unrounded else rounded);
  check ~leg
    (name ^ ", read in a slot of its own precision")
    ~node
    ~read:(fun t ->
      let three = leaf ~prec "three" 3. in
      let%op y = t *. three in
      forward y ~out_prec:prec)
    ~materialized:3.
    ~virtual_:(if wider then 3. +. (2. *. u) else 3.)

let sum_of ~prec ~a ~e =
  let%op y = a + e in
  Tn.update_prec y.Tensor.value prec;
  y

let arithmetic prec ~wider =
  let name = Ops.prec_string prec in
  let e = excess prec in
  in_slots (name ^ " arithmetic") ~prec ~wider ~rounded:1. ~unrounded:(1. +. e) ~node:(fun () ->
      sum_of ~prec ~a:(leaf ~prec "a" 1.) ~e:(leaf ~prec "e" e))

(* A literal has no operator, and is no read of stored data either: its value is off the grid. It is
   a value of its slot's precision, rounded at lowering in either placement (gh-ocannl-2046), so it
   reads as a node that rounds, whatever the backend computes the format in. *)
let constant prec =
  let name = Ops.prec_string prec in
  let c = 1. +. excess prec in
  in_slots (name ^ " constant") ~prec ~wider:false ~rounded:1. ~unrounded:c ~node:(fun () ->
      let t = NTDSL.number c in
      Tn.update_prec t.Tensor.value prec;
      t)

(* A cast to the precision its argument already has is the identity: nothing narrows, so it is no
   way to ask for a rounding. It behaves as any other node, here over a virtual argument. *)
let same_precision_cast prec ~wider =
  let name = Ops.prec_string prec in
  let e = excess prec in
  in_slots (name ^ " cast of virtual arithmetic to its own precision")
    ~prec ~wider ~rounded:1. ~unrounded:(1. +. e) ~node:(fun () ->
      let y = sum_of ~prec ~a:(leaf ~prec "a" 1.) ~e:(leaf ~prec "e" e) in
      let y = Tensor.with_forward_requests [ (y.Tensor.value, Require_virtual) ] y in
      let t = Ocannl.Operation.cast y () in
      Tn.update_prec t.Tensor.value prec;
      t)

(* The way to ask for one: compute wider and cast. The narrowing read rounds in either placement,
   whatever the backend computes in, though its source is virtual arithmetic. *)
let narrowing_cast prec =
  let name = Ops.prec_string prec in
  let e = excess prec in
  in_slots (name ^ " narrowing cast of virtual f32 arithmetic")
    ~prec ~wider:false ~rounded:1. ~unrounded:(1. +. e) ~node:(fun () ->
      let y =
        sum_of ~prec:Ops.single ~a:(leaf ~prec:Ops.single "a" 1.) ~e:(leaf ~prec:Ops.single "e" e)
      in
      let y = Tensor.with_forward_requests [ (y.Tensor.value, Require_virtual) ] y in
      let t = Ocannl.Operation.cast y () in
      Tn.update_prec t.Tensor.value prec;
      t)

(* An accumulation resides at [accum_prec], which is not [compute_prec]: a backend can compute a
   format at storage width and accumulate it wider. [1, e, e] tells the three outcomes apart:
   rounded at every update it stays [1]; held wide it reaches [1 + 2 e = 1 + 3/4 u], which the store
   of a materialized node rounds up to [1 + u] and a virtual read in an f32 slot sees as it is. *)
let reduction prec ~accum_wider =
  let name = Ops.prec_string prec in
  let u = ulp prec and e = excess prec in
  let cells = [| 1.; e; e |] in
  pf "%s reduction: the three outcomes differ" name
    Float.(1. <> 1. +. u && 1. <> 1. +. (2. *. e) && 1. +. u <> 1. +. (2. *. e));
  check
    (name ^ " reduction, read in an f32 slot")
    ~node:(fun () ->
      let v = NTDSL.init ~l:"v" ~prec ~o:[ 2; 3 ] ~f:(fun idcs -> cells.(idcs.(1))) () in
      let%op s = v ++ "ab => a" in
      Tn.update_prec s.Tensor.value prec;
      s)
    ~read:(fun t ->
      let ones = NTDSL.init ~l:"ones" ~prec:Ops.single ~o:[ 2 ] ~f:(fun _ -> 1.) () in
      let%op y = t *. ones in
      forward y ~out_prec:Ops.single)
    ~materialized:(if accum_wider then 1. +. u else 1.)
    ~virtual_:(if accum_wider then 1. +. (2. *. e) else 1.)

(* gh-ocannl-2811: a [where] selecting among reads, one of them narrowing, does no arithmetic, so it
   is a narrowing read: rounding commutes with selection, and the store rounds each read it selects
   ([Low_level.round_selected_reads]). It rounds in either placement on every backend. *)
let selection_of ~prec ~mask ~then_ ~else_ =
  let p = NTDSL.O.where mask then_ else_ in
  Tn.update_prec p.Tensor.value prec;
  p

let selection prec =
  let name = Ops.prec_string prec in
  let e = excess prec in
  in_slots (name ^ " selection of an f32 read") ~prec ~wider:false ~rounded:1. ~unrounded:(1. +. e)
    ~node:(fun () ->
      selection_of ~prec ~mask:(leaf ~prec:Ops.single "m" 1.)
        ~then_:(leaf ~prec:Ops.single "v" (1. +. e))
        ~else_:(leaf ~prec "z" 0.))

(* The issue's graph: a masked selection of f32 data, reduced in f32. [d] is a quarter of the ulp at
   1, an eighth of the one at 2, so the selected cells round to [1] and [2], and the masked-out [7]
   tells a leak of the other arm. *)
let masked_sum prec =
  let name = Ops.prec_string prec ^ " masked selection, reduced in f32" in
  let d = ulp prec /. 4. in
  let mask = [| 1.; 0.; 1. |] and data = [| 1. +. d; 7.; 2. +. d |] in
  pf "%s: the rounded and the unrounded sum differ" name Float.(3. <> 3. +. (2. *. d));
  check name
    ~node:(fun () ->
      let cells l prec a = NTDSL.init ~l ~prec ~o:[ 3 ] ~f:(fun idcs -> a.(idcs.(0))) () in
      selection_of ~prec ~mask:(cells "m" Ops.single mask) ~then_:(cells "v" Ops.single data)
        ~else_:(cells "z" prec [| 0.; 0.; 0. |]))
    ~read:(fun t ->
      let%op y = t ++ "a => 0" in
      forward y ~out_prec:Ops.single)
    ~materialized:3. ~virtual_:3.

let read_in_f32_slot t =
  let one = leaf ~prec:Ops.single "one" 1. in
  let%op y = t *. one in
  forward y ~out_prec:Ops.single

(* A truth is any non-zero value: an f32 mask of [0.5] selects the f32 arm under every
   narrow-compute policy, in either placement (gh-ocannl-2868). *)
let fractional_mask prec =
  let name = Ops.prec_string prec ^ " selection under a fractional mask" in
  let e = excess prec in
  in_slots name ~prec ~wider:false ~rounded:1. ~unrounded:(1. +. e) ~node:(fun () ->
      selection_of ~prec ~mask:(leaf ~prec:Ops.single "m" 0.5)
        ~then_:(leaf ~prec:Ops.single "v" (1. +. e))
        ~else_:(leaf ~prec "z" 0.))

(* gh-ocannl-2868: a condition of the node's own narrow precision tests at that precision, so
   fractional values select the then-arm and [-0.0] selects the else-arm even where storage bits are
   an unsigned integer (where [-0.0] has a non-zero sign bit). Discriminating arms distinguish every
   cell and stay exact in half, bfloat16 and fp8. *)
let narrow_condition prec =
  let p_name = Ops.prec_string prec in
  let name = p_name ^ " selection under a " ^ p_name ^ " condition" in
  let masks = [| ("0.5", 0.5); ("0", 0.); ("-0.0", -0.); ("1", 1.) |] in
  let then_vals = [| 1.; 2.; 3.; 4. |] and else_vals = [| 5.; 6.; 7.; 8. |] in
  let expected =
    Array.mapi masks ~f:(fun i (_, m) -> if Float.(m <> 0.) then then_vals.(i) else else_vals.(i))
  in
  let cells l a =
    let t = NTDSL.init ~l ~prec ~o:[ Array.length a ] ~f:(fun idcs -> a.(idcs.(0))) () in
    Tensor.with_forward_requests [ (t.Tensor.value, Materialize) ] t
  in
  let slots =
    [
      ( "read in an f32 slot",
        fun t ->
          let ones = NTDSL.init ~l:"ones" ~prec:Ops.single ~o:[ 4 ] ~f:(fun _ -> 1.) () in
          let%op y = t *. ones in
          forward_values y ~out_prec:Ops.single );
      ( "read in a slot of its own precision",
        fun t ->
          let ones = NTDSL.init ~l:"ones" ~prec ~o:[ 4 ] ~f:(fun _ -> 1.) () in
          let%op y = t *. ones in
          forward_values y ~out_prec:prec );
    ]
  in
  List.iter slots ~f:(fun (slot_name, read) ->
      List.iter forms ~f:(fun (where, form) ->
          let label = Printf.sprintf "%s, %s, %s" name slot_name where in
          Tensor.unsafe_reinitialize ();
          let t =
            selection_of ~prec
              ~mask:(cells "m" (Array.map masks ~f:snd))
              ~then_:(cells "t" then_vals) ~else_:(cells "e" else_vals)
          in
          let t = place form t in
          let got, ctx = read t in
          Array.iteri masks ~f:(fun i (m_label, _) ->
              Stdio.eprintf "%s (%s): reads %h, predicted %h (not part of the golden)\n" label
                m_label got.(i) expected.(i));
          pf "%s: placed as asked" label (placed ~label ctx t form);
          let rows =
            Array.to_list
              (Array.mapi masks ~f:(fun i (m_label, _) -> (m_label, got.(i), expected.(i))))
          in
          p_all (label ^ ": matches host values for 0.5, 0, -0.0 and 1") rows
            ~f:(fun (_, g, want) -> Float.(g = want))))

(* gh-ocannl-2868: selecting an already-typed fp8 infinity arm is a read, not a float round-trip:
   preserving [0x7C] keeps [+inf] on CUDA too, where widening to [float] and re-narrowing through
   [(__nv_fp8_e5m2)] would saturate to 57344. *)
let fp8_infinity_selection () =
  check "fp8 selection of a materialized +inf arm, cast to f32"
    ~node:(fun () ->
      let inf = leaf ~prec:Ops.fp8 "inf" Float.infinity in
      let zero = leaf ~prec:Ops.fp8 "z" 0. in
      let mask = leaf ~prec:Ops.fp8 "m" 1. in
      let inf = Tensor.with_forward_requests [ (inf.Tensor.value, Materialize) ] inf
      and zero = Tensor.with_forward_requests [ (zero.Tensor.value, Materialize) ] zero
      and mask = Tensor.with_forward_requests [ (mask.Tensor.value, Materialize) ] mask in
      selection_of ~prec:Ops.fp8 ~mask ~then_:inf ~else_:zero)
    ~read:(fun t ->
      let y = Ocannl.Operation.cast t () in
      forward y ~out_prec:Ops.single)
    ~materialized:Float.infinity ~virtual_:Float.infinity

(* An arm reading virtual arithmetic of the node's own precision is still a read. Whichever arm is
   selected, the selection rounds: the f32 load's excess, and the virtual sum's, which the sum holds
   unrounded where the backend computes wider (gh-ocannl-1965) until the selection rounds it. *)
let selection_over_virtual_arithmetic prec =
  let name = Ops.prec_string prec in
  let e = excess prec in
  List.iter
    [ ("the f32 arm", 1.); ("the virtual arithmetic arm", 0.) ]
    ~f:(fun (arm, m) ->
      check
        (name ^ " selection of " ^ arm ^ " over virtual arithmetic, read in an f32 slot")
        ~node:(fun () ->
          let s = sum_of ~prec ~a:(leaf ~prec "a" 1.) ~e:(leaf ~prec "e" e) in
          let s = Tensor.with_forward_requests [ (s.Tensor.value, Require_virtual) ] s in
          selection_of ~prec ~mask:(leaf ~prec:Ops.single "m" m)
            ~then_:(leaf ~prec:Ops.single "v" (1. +. e))
            ~else_:s)
        ~read:read_in_f32_slot ~materialized:1. ~virtual_:1.)

(* An f64 arm above a tie of the narrow grid, but on it at f32: read rounded, it rounds once,
   directly, up -- not through the compute precision, where it would land on the tie and round to
   even, [1]. Both placements, whatever the backend computes in. A backend computing f64 only. *)
let f64_arm prec ~caps =
  let name = Ops.prec_string prec ^ " selection of an f64 read above a narrow tie" in
  let u = ulp prec in
  let leg = Verdict.leg ~when_:caps.Ir.Backend_intf.supports_f64 ~on:backend () in
  let tie = 1. +. (u /. 2.) in
  let v = tie +. Float.ldexp 1. (-40) in
  let expected = 1. +. u in
  check ~leg (name ^ ", read in an f32 slot")
    ~node:(fun () ->
      selection_of ~prec ~mask:(leaf ~prec:Ops.single "m" 1.) ~then_:(leaf ~prec:Ops.double "v" v)
        ~else_:(leaf ~prec "z" 0.))
    ~read:read_in_f32_slot ~materialized:expected ~virtual_:expected

let contract prec =
  let caps = Context.codegen_capabilities (Context.auto ()) in
  let wider = not (Ops.equal_prec (caps.compute_prec prec) prec) in
  let accum_wider = not (Ops.equal_prec (caps.accum_prec prec) prec) in
  Stdio.eprintf "%s: compute %s, accumulator %s (not part of the golden)\n" (Ops.prec_string prec)
    (Ops.prec_string (caps.compute_prec prec))
    (Ops.prec_string (caps.accum_prec prec));
  arithmetic prec ~wider;
  constant prec;
  same_precision_cast prec ~wider;
  narrowing_cast prec;
  reduction prec ~accum_wider;
  selection prec;
  masked_sum prec;
  fractional_mask prec;
  narrow_condition prec;
  if Ops.equal_prec prec Ops.fp8 then fp8_infinity_selection ();
  selection_over_virtual_arithmetic prec;
  f64_arm prec ~caps

let () =
  let saved = Ir.Numerics.get () in
  let policy name policy precs =
    Ir.Numerics.set_policy policy;
    Verdict.case name (fun () -> List.iter precs ~f:contract)
  in
  let narrow = [ Ops.half; Ops.bfloat16; Ops.fp8 ] in
  policy "narrow floats computed in single" { saved with narrow_compute_f32 = true } narrow;
  policy "narrow floats computed at storage width" { saved with narrow_compute_f32 = false } narrow;
  (* Where the target's arithmetic is not genuinely 16-bit the policy is ignored, and the prediction
     follows the backend's answer. *)
  policy "f16 computed in f16 where the target can"
    { saved with narrow_compute_f32 = true; fp16_arithmetic = Fp16_narrow }
    [ Ops.half ];
  Ir.Numerics.set_policy saved
