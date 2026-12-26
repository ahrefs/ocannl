(* gh-ocannl-1656: operand-side concatenation -- slicing a segment out of a concatenated axis ([p^o
   => o], [o^q => o], [p^o^q => o]), the replace forms writing a segment of one ([a => a^b], [b =>
   a^b^c]), and integer-sized components ([3^o => o], [a => 2^a^1]).

   Before the fix the extract forms died in projection inference: the concatenated axis is an
   OPERAND axis there, every operand axis is iterated, so it got a product iterator of its own and
   the deferred concat-target pass refused the conflict ("Concat target projection ... conflicts").
   A middle extraction also asserted in [derive_projections], whose projection-local re-solve saw
   only the sum of the captured components; integer components did not parse.

   Every case is executed and checked against a host oracle built from the definitions: the forward
   values, and the gradient of [sum (t *. w)] with distinct prime weights [w], over the WHOLE
   operand -- the cells an extraction skips must get a zero gradient, the cells a replacement does
   not touch must be the result's zero initialization. Operand values are distinct, so a wrong
   segment or a wrong offset changes a value. Each case runs through [++] ([Shape.Permute]) and
   single-operand [++^] ([Shape.Block]), whose lowerings differ. All values are small integers,
   exact in single precision. The [%cd] replace forms assign over a target holding sentinels and
   check that the untouched cells keep them. The refusals: an underdetermined component is a shape
   error naming it, never a guess (and never an assertion failure); an empty integer component is
   refused. *)

open Base
open Ocannl
open Operation.DSL_modules
open Verdict.Claims

let primes =
  [|
    2.;
    3.;
    5.;
    7.;
    11.;
    13.;
    17.;
    19.;
    23.;
    29.;
    31.;
    37.;
    41.;
    43.;
    47.;
    53.;
    59.;
    61.;
    67.;
    71.;
    73.;
    79.;
    83.;
    89.;
  |]

let grad_of t = (Option.value_exn ~here:[%here] t.Tensor.diff).Tensor.grad

let capture name n =
  let r = Shape.get_variable_ref name in
  Shape.set_dim r n;
  r

(* The operand and result are laid out [lead; trail] in memory: the concatenated (resp. sliced) axis
   is [trail] for [`Trailing], [lead] for [`Leading], and [rows] is the other one. *)
type layout = Trailing | Leading

let flat ~layout ~rows ~width r c =
  match layout with Trailing -> (r * width) + c | Leading -> (c * rows) + r

(* A leaf holding [11 + 3 * i] at flat position [i]; [`Leading] puts the concatenated axis in the
   output row and [rows] in the input row (the input row is innermost in memory). *)
let leaf ~layout ~rows width =
  let values = Array.init (rows * width) ~f:(fun i -> Float.of_int (11 + (3 * i))) in
  let batch_dims, input_dims, output_dims =
    match (layout, rows) with
    | Trailing, 1 -> ([], [], [ width ])
    | Trailing, _ -> ([], [], [ rows; width ])
    | Leading, _ -> ([], [ rows ], [ width ])
  in
  ( Tensor.ndarray ~grad_spec:Tensor.Require_grad values ~batch_dims ~input_dims ~output_dims (),
    values )

type mode =
  | Extract  (** The result is the operand's segment at [offset]. *)
  | Replace  (** The result's segment at [offset] is the operand; the rest is zero. *)

(* One case: the operand is [rows] x [src], the result [rows] x [dst]; [offset] places the narrower
   axis inside the wider one. [make] builds the result from the operand. *)
let run_case ~label ~layout ~rows ~src ~dst ~offset ~mode make =
  Verdict.case label (fun () ->
      Tensor.unsafe_reinitialize ();
      let x, xs = leaf ~layout ~rows src in
      let t = make x in
      let w_values = Array.sub primes ~pos:0 ~len:(rows * dst) in
      let w =
        let _, input_dims, output_dims =
          match (layout, rows) with
          | Trailing, 1 -> ([], [], [ dst ])
          | Trailing, _ -> ([], [], [ rows; dst ])
          | Leading, _ -> ([], [ rows ], [ dst ])
        in
        Tensor.ndarray ~grad_spec:Tensor.Prohibit_grad w_values ~batch_dims:[] ~input_dims
          ~output_dims ()
      in
      let%op loss = (t *. w) ++ "...|... => |->0" in
      let ctx =
        Train.update_once
          ~requests:
            [
              (t.Tensor.value, Materialize);
              (t.Tensor.value, Observe);
              (grad_of x, Materialize);
              (grad_of x, Observe);
            ]
          ~output_cd_file:false (Context.auto ()) loss
      in
      let want_dims =
        match (layout, rows) with
        | Trailing, 1 -> [ dst ]
        | Trailing, _ -> [ rows; dst ]
        | Leading, _ -> [ dst; rows ]
      in
      p
        (label ^ ": the result has the expected dims")
        (List.equal Int.equal (Array.to_list (Ir.Tnode.dims_array t.value)) want_dims);
      let fwd = Array.create ~len:(rows * dst) 0. and grad = Array.create ~len:(rows * src) 0. in
      let narrow = match mode with Extract -> dst | Replace -> src in
      for r = 0 to rows - 1 do
        for j = 0 to narrow - 1 do
          let s_c, d_c =
            match mode with Extract -> (offset + j, j) | Replace -> (j, offset + j)
          in
          let si = flat ~layout ~rows ~width:src r s_c
          and di = flat ~layout ~rows ~width:dst r d_c in
          fwd.(di) <- xs.(si);
          grad.(si) <- w_values.(di)
        done
      done;
      pf_all2 "%s: the forward is the operand's segment, every other result cell zero" label
        (Context.get_values ctx t.value) fwd ~f:Float.equal;
      pf_all2 "%s: the operand's gradient is the segment's weights, zero elsewhere" label
        (Context.get_values ctx (grad_of x))
        grad ~f:Float.equal)

(* Both front ends of one spec: the unary einsum and the single-operand concatenation. *)
let both ~label ~spec ?(captures = fun () -> []) ~layout ~rows ~src ~dst ~offset mode =
  run_case ~label:(label ^ " (++)") ~layout ~rows ~src ~dst ~offset ~mode (fun x ->
      TDSL.einsum1 ~capture_dims:(captures ()) spec x ());
  run_case ~label:(label ^ " (++^)") ~layout ~rows ~src ~dst ~offset ~mode (fun x ->
      TDSL.concat ~capture_dims:(captures ()) spec [| x |] ())

let () =
  (* Extraction with captured, set components. *)
  both ~label:"prefix dropped, p^o => o" ~spec:"p^o => o"
    ~captures:(fun () -> [ capture "p" 2 ])
    ~layout:Trailing ~rows:1 ~src:5 ~dst:3 ~offset:2 Extract;
  both ~label:"suffix dropped, o^q => o" ~spec:"o^q => o"
    ~captures:(fun () -> [ capture "q" 2 ])
    ~layout:Trailing ~rows:1 ~src:5 ~dst:3 ~offset:0 Extract;
  both ~label:"middle, p^o^q => o, unequal margins" ~spec:"p^o^q => o"
    ~captures:(fun () -> [ capture "p" 1; capture "q" 3 ])
    ~layout:Trailing ~rows:1 ~src:7 ~dst:3 ~offset:1 Extract;
  both ~label:"middle, singleton selected segment" ~spec:"p^o^q => o"
    ~captures:(fun () -> [ capture "p" 2; capture "q" 1 ])
    ~layout:Trailing ~rows:1 ~src:4 ~dst:1 ~offset:2 Extract;
  both ~label:"middle, zero-width suffix" ~spec:"p^o^q => o"
    ~captures:(fun () -> [ capture "p" 2; capture "q" 0 ])
    ~layout:Trailing ~rows:1 ~src:5 ~dst:3 ~offset:2 Extract;
  both ~label:"middle, forced zero-width suffix (q uncaptured)" ~spec:"p^o^q => o"
    ~captures:(fun () -> [ capture "p" 2; capture "o" 3 ])
    ~layout:Trailing ~rows:1 ~src:5 ~dst:3 ~offset:2 Extract;
  both ~label:"batched rows, s, p^o => s, o" ~spec:"s, p^o => s, o"
    ~captures:(fun () -> [ capture "p" 1 ])
    ~layout:Trailing ~rows:3 ~src:4 ~dst:3 ~offset:1 Extract;
  both ~label:"leading sliced axis, s -> p^o^q => s -> o" ~spec:"s -> p^o^q => s -> o"
    ~captures:(fun () -> [ capture "p" 1; capture "q" 2 ])
    ~layout:Leading ~rows:2 ~src:5 ~dst:2 ~offset:1 Extract;
  (* Integer components: no capture needed, the spec sizes them. Through the non-ppx API, so that a
     parser without them fails these cases rather than the build. *)
  both ~label:"integer prefix, 3^o => o" ~spec:"3^o => o" ~layout:Trailing ~rows:1 ~src:5 ~dst:2
    ~offset:3 Extract;
  both ~label:"integer suffix, o^2 => o" ~spec:"o^2 => o" ~layout:Trailing ~rows:1 ~src:5 ~dst:3
    ~offset:0 Extract;
  both ~label:"integer middle, s, 1^o^2 => s, o" ~spec:"s, 1^o^2 => s, o" ~layout:Trailing ~rows:2
    ~src:6 ~dst:3 ~offset:1 Extract;
  both ~label:"mixed, p^o^1 => o" ~spec:"p^o^1 => o"
    ~captures:(fun () -> [ capture "p" 2 ])
    ~layout:Trailing ~rows:1 ~src:6 ~dst:3 ~offset:2 Extract;
  (* Replacement: the operand fills one segment of a fresh result, the rest is its zero init. *)
  both ~label:"replace prefix, a => a^b" ~spec:"a => a^b"
    ~captures:(fun () -> [ capture "b" 2 ])
    ~layout:Trailing ~rows:1 ~src:3 ~dst:5 ~offset:0 Replace;
  both ~label:"replace prefix, zero-width suffix, a => a^b" ~spec:"a => a^b"
    ~captures:(fun () -> [ capture "b" 0 ])
    ~layout:Trailing ~rows:1 ~src:3 ~dst:3 ~offset:0 Replace;
  (* gh-ocannl-2418: differentiable [einmax1] forces [Shape.product_space_shape], whose fresh
     re-elaboration must also receive [emptiable_vars] so forced [b = 0] solves on the proxy too. *)
  run_case ~label:"differentiable einmax1 forced zero-width suffix, a => a^b" ~layout:Trailing
    ~rows:1 ~src:3 ~dst:3 ~offset:0 ~mode:Replace (fun x ->
      TDSL.einmax1 "a => a^b" x ~output_dims:[ 3 ] ());
  both ~label:"replace suffix, b => a^b" ~spec:"b => a^b"
    ~captures:(fun () -> [ capture "a" 2 ])
    ~layout:Trailing ~rows:1 ~src:3 ~dst:5 ~offset:2 Replace;
  both ~label:"replace middle, b => a^b^c" ~spec:"b => a^b^c"
    ~captures:(fun () -> [ capture "a" 1; capture "c" 2 ])
    ~layout:Trailing ~rows:1 ~src:3 ~dst:6 ~offset:1 Replace;
  both ~label:"replace middle, singleton source, b => a^b^c" ~spec:"b => a^b^c"
    ~captures:(fun () -> [ capture "a" 2; capture "c" 1 ])
    ~layout:Trailing ~rows:1 ~src:1 ~dst:4 ~offset:2 Replace;
  both ~label:"integer padding, s, a => s, 2^a^1" ~spec:"s, a => s, 2^a^1" ~layout:Trailing ~rows:2
    ~src:3 ~dst:6 ~offset:2 Replace;
  (* The [%op] literal path: the PPX passes the literal on as written (gh-ocannl-2163). *)
  run_case ~label:"ppx literal, x ++ \"2^o => o\"" ~layout:Trailing ~rows:1 ~src:5 ~dst:3 ~offset:2
    ~mode:Extract (fun x ->
      let%op t = x ++ "2^o => o" in
      t);
  (* The binary and ternary einsum branches size their captures for projection derivation too
     (gh-ocannl-2043): [o] is on every operand, but only the captures split [p^o^q]. The extra
     operands are ones, so the expected values are the unary case's. A capture size reaching the
     projection equations raised [to_proj: Dim without proj_id]; one lost left [p + q] unsolved. *)
  let ones n =
    Tensor.ndarray ~grad_spec:Tensor.Prohibit_grad (Array.create ~len:n 1.) ~batch_dims:[]
      ~input_dims:[] ~output_dims:[ n ] ()
  in
  run_case ~label:"binary einsum, p^o^q; o => o" ~layout:Trailing ~rows:1 ~src:7 ~dst:3 ~offset:1
    ~mode:Extract (fun x ->
      TDSL.einsum ~capture_dims:[ capture "p" 1; capture "q" 3 ] "p^o^q; o => o" x (ones 3) ());
  run_case ~label:"ternary einsum, p^o^q; o; o => o" ~layout:Trailing ~rows:1 ~src:7 ~dst:3
    ~offset:1 ~mode:Extract (fun x ->
      TDSL.einsum3
        ~capture_dims:[ capture "p" 1; capture "q" 3 ]
        "p^o^q; o; o => o" x (ones 3) (ones 3) ())

(* A slice inside a concatenation: [1^a; b => a^b] drops the first operand's first cell and
   concatenates the rest with the second operand. [a] occurs only inside concatenated axes, so the
   result's [a^b] must still count it as named by the first operand and stay a concatenation -- not
   read as a replacement of [b] that the first operand never reaches. *)
let () =
  Verdict.case "slice inside a concatenation, 1^a; b => a^b" (fun () ->
      Tensor.unsafe_reinitialize ();
      let label = "slice inside a concatenation, 1^a; b => a^b" in
      let x1, v1 = leaf ~layout:Trailing ~rows:1 3 in
      let v2 = [| 101.; 102. |] in
      let x2' =
        Tensor.ndarray ~grad_spec:Tensor.Require_grad v2 ~batch_dims:[] ~input_dims:[]
          ~output_dims:[ 2 ] ()
      in
      let t = TDSL.concat "1^a; b => a^b" [| x1; x2' |] () in
      let w_values = Array.sub primes ~pos:0 ~len:4 in
      let w =
        Tensor.ndarray ~grad_spec:Tensor.Prohibit_grad w_values ~batch_dims:[] ~input_dims:[]
          ~output_dims:[ 4 ] ()
      in
      let%op loss = (t *. w) ++ "...|... => |->0" in
      let ctx =
        Train.update_once
          ~requests:
            [
              (t.Tensor.value, Materialize);
              (t.Tensor.value, Observe);
              (grad_of x1, Materialize);
              (grad_of x1, Observe);
              (grad_of x2', Materialize);
              (grad_of x2', Observe);
            ]
          ~output_cd_file:false (Context.auto ()) loss
      in
      pf_all2 "%s: the forward is the first operand's tail, then the second operand" label
        (Context.get_values ctx t.value)
        [| v1.(1); v1.(2); v2.(0); v2.(1) |]
        ~f:Float.equal;
      pf_all2 "%s: the first operand's gradient skips its dropped cell" label
        (Context.get_values ctx (grad_of x1))
        [| 0.; w_values.(0); w_values.(1) |]
        ~f:Float.equal;
      pf_all2 "%s: the second operand's gradient is the suffix's weights" label
        (Context.get_values ctx (grad_of x2'))
        [| w_values.(2); w_values.(3) |]
        ~f:Float.equal)

(* [%cd] replacement assigns into an existing target: the cells outside the segment keep the
   target's prior values (sentinels), which a fresh [++]/[++^] result instead zero-initializes. *)
let cd_replace ~label ~name ~dst ~offset ~src make =
  Verdict.case label (fun () ->
      Tensor.unsafe_reinitialize ();
      let sentinel i = Float.of_int (-100 - i) and value i = Float.of_int (11 + (3 * i)) in
      let tgt =
        NTDSL.init ~mutable_:true ~l:"cd_tgt" ~prec:Ir.Ops.single ~o:[ dst ]
          ~f:(fun i -> sentinel i.(0))
          ()
      in
      let srct =
        NTDSL.init ~l:"cd_src" ~prec:Ir.Ops.single ~o:[ src ] ~f:(fun i -> value i.(0)) ()
      in
      let comp = make ~tgt ~srct in
      let ctx = Context.auto () in
      let ctx, routine =
        Context.compile
          ~requests:[ (tgt.Tensor.value, Materialize); (tgt.Tensor.value, Observe) ]
          ~name ctx comp Ir.Indexing.Empty
      in
      let ctx = Context.run ctx routine in
      let want =
        Array.init dst ~f:(fun i ->
            if i >= offset && i < offset + src then value (i - offset) else sentinel i)
      in
      pf_all2 "%s: the segment holds the source, every other cell its prior value" label
        (Context.get_values ctx tgt.value)
        want ~f:Float.equal)

let () =
  cd_replace ~label:"%cd prefix, a => a^b" ~name:"cdr_prefix" ~dst:5 ~offset:0 ~src:3
    (fun ~tgt ~srct -> [%cd tgt =: id srct ~logic:"a => a^b"]);
  cd_replace ~label:"%cd suffix, b => a^b" ~name:"cdr_suffix" ~dst:5 ~offset:2 ~src:3
    (fun ~tgt ~srct -> [%cd tgt =: id srct ~logic:"b => a^b"]);
  cd_replace ~label:"%cd middle, b => 1^b^c" ~name:"cdr_middle" ~dst:6 ~offset:1 ~src:3
    (fun ~tgt ~srct -> [%cd tgt =: id srct ~logic:"b => 1^b^c"])

(* An underdetermined component is refused at closure with a message naming it and the fix -- not
   closed to 1 (which used to pick the last element silently for [p^o => o] and a one-element tail
   for [a => a^b]), and not an assertion failure (the uncaptured middle form). *)
let refused ~label ~needle make =
  Verdict.case label (fun () ->
      Tensor.unsafe_reinitialize ();
      let outcome =
        match
          let t = make () in
          Ir.Tnode.dims_array t.Tensor.value
        with
        | _ -> `Accepted
        | exception Row.Shape_error (msg, _) -> `Shape_error msg
        | exception e -> `Other (Exn.to_string e)
      in
      (match outcome with
      | `Shape_error msg when String.is_substring msg ~substring:needle -> ()
      | `Shape_error msg -> Stdio.eprintf "%s: the shape error reads: %s\n" label msg
      | `Accepted -> Stdio.eprintf "%s: accepted\n" label
      | `Other e -> Stdio.eprintf "%s: raised %s\n" label e);
      p
        (label ^ ": refused with a shape error naming the fix")
        (match outcome with
        | `Shape_error msg -> String.is_substring msg ~substring:needle
        | `Accepted | `Other _ -> false))

let () =
  let x n = fst (leaf ~layout:Trailing ~rows:1 n) in
  let open_x () = NTDSL.term ~fetch_op:(Constant 1.) () in
  refused ~label:"uncaptured prefix, p^o => o" ~needle:"Shape.set_dim" (fun () ->
      NTDSL.einsum1 "p^o => o" (x 5) ());
  refused ~label:"uncaptured prefix through ++^, p^o => o" ~needle:"Shape.set_dim" (fun () ->
      NTDSL.concat "p^o => o" [| x 5 |] ());
  refused ~label:"uncaptured replacement, a => a^b" ~needle:"Shape.set_dim" (fun () ->
      NTDSL.einsum1 "a => a^b" (x 3) ());
  refused ~label:"uncaptured middle, p^o^q => o" ~needle:"Shape.set_dim" (fun () ->
      NTDSL.einsum1 "p^o^q => o" (x 6) ());
  (* gh-ocannl-2418: an aliased concat component is refused in both binding orders, even when a
     pre-existing non-concat variable represents the equivalence class. *)
  refused ~label:"aliased replacement component, non-concat bound first, a => a^b"
    ~needle:"Shape.set_dim" (fun () ->
      let r = Shape.get_variable_ref "b" in
      let _ = NTDSL.einsum1 ~capture_dims:[ r ] "b => b" (open_x ()) () in
      NTDSL.einsum1 ~capture_dims:[ r ] "a => a^b" (x 3) ());
  refused ~label:"aliased replacement component, concat bound first, a => a^b"
    ~needle:"Shape.set_dim" (fun () ->
      let r = Shape.get_variable_ref "b" in
      let t = NTDSL.einsum1 ~capture_dims:[ r ] "a => a^b" (x 3) () in
      let _ = NTDSL.einsum1 ~capture_dims:[ r ] "b => b" (open_x ()) () in
      t);
  (* gh-ocannl-2418: a stated 0 binds only a component the spec structurally allows to be empty,
     never a component the result or another operand needs as a standalone axis. *)
  refused ~label:"needed output component set to 0, p^o => o (++), o = 0"
    ~needle:"spec lets be empty" (fun () ->
      NTDSL.einsum1 ~capture_dims:[ capture "o" 0 ] "p^o => o" (x 5) ());
  refused ~label:"needed output component set to 0, p^o => o (++^), o = 0"
    ~needle:"spec lets be empty" (fun () ->
      NTDSL.concat ~capture_dims:[ capture "o" 0 ] "p^o => o" [| x 5 |] ());
  refused ~label:"needed source component set to 0, a => a^b (++), a = 0"
    ~needle:"spec lets be empty" (fun () ->
      NTDSL.einsum1 ~capture_dims:[ capture "a" 0 ] "a => a^b" (open_x ()) ());
  refused ~label:"component also a standalone operand axis, a^b; b => a, b = 0"
    ~needle:"spec lets be empty" (fun () ->
      NTDSL.einsum ~capture_dims:[ capture "b" 0 ] "a^b; b => a" (x 5) (open_x ()) ());
  (* gh-ocannl-2418: sharing a capture between an emptiable component ([b] in [a => a^b] forced to
     0) and a required standalone axis ([b] in [p^b => b]) refuses in every order (the forced zero
     residual cannot bind a required axis, so closure refuses the undetermined component) and across
     a closure (the carried 0 is refused as a stated 0 on the required axis). *)
  refused ~label:"shared capture: forced empty a => a^b then required p^b => b"
    ~needle:"Shape.set_dim" (fun () ->
      let r = Shape.get_variable_ref "b" in
      let _ = NTDSL.einsum1 ~capture_dims:[ r ] ~output_dims:[ 3 ] "a => a^b" (x 3) () in
      NTDSL.einsum1 ~capture_dims:[ r ] "p^b => b" (x 5) ());
  refused ~label:"shared capture: required p^b => b then forced empty a => a^b"
    ~needle:"Shape.set_dim" (fun () ->
      let r = Shape.get_variable_ref "b" in
      let t = NTDSL.einsum1 ~capture_dims:[ r ] "p^b => b" (x 5) () in
      let _ = NTDSL.einsum1 ~capture_dims:[ r ] ~output_dims:[ 3 ] "a => a^b" (x 3) () in
      t);
  refused ~label:"shared capture across closure: closed 0 from a => a^b into required p^b => b"
    ~needle:"spec lets be empty" (fun () ->
      let r = Shape.get_variable_ref "b" in
      let t1 = NTDSL.einsum1 ~capture_dims:[ r ] ~output_dims:[ 3 ] "a => a^b" (x 3) () in
      ignore (Lazy.force t1.Tensor.value.dims);
      NTDSL.einsum1 ~capture_dims:[ r ] "p^b => b" (x 5) ());
  refused ~label:"margins wider than the operand, p^o => o with p = 6" ~needle:"exceed" (fun () ->
      NTDSL.einsum1 ~capture_dims:[ capture "p" 6 ] "p^o => o" (x 5) ());
  refused ~label:"empty integer component, 0^o => o" ~needle:"is empty" (fun () ->
      NTDSL.einsum1 "0^o => o" (x 5) ());
  (* gh-ocannl-2418: [Shape.Scheme] carries [emptiable] across trace/instantiation without turning
     it into closure's guess-to-0 permission. *)
  Verdict.case "shape scheme preserves emptiable without closure guess" (fun () ->
      Tensor.unsafe_reinitialize ();
      let s_forced =
        Tensor.Scheme.trace ~label:"forced_q" 1 (function
          | [ x ] -> [ NTDSL.einsum1 ~capture_dims:[ capture "p" 2 ] "p^o^q => o" x () ]
          | _ -> assert false)
      in
      let x5 = x 5 in
      let res = Shape.make ~output_dims:[ 3 ] ~debug_name:"scheme_res" ~id:99001 () in
      Tensor.Scheme.instantiate s_forced ~args:[ x5.shape ] ~results:[ res ];
      let ok_forced =
        match Shape.to_dims res with
        | dims -> List.equal Int.equal (Array.to_list dims) [ 3 ]
        | exception _ -> false
      in
      p "instantiated scheme solves forced zero-width suffix (p^o^q => o, p=2, o=3, src=5)"
        ok_forced;
      Tensor.unsafe_reinitialize ();
      let s_uncap =
        Tensor.Scheme.trace ~label:"uncap_b" 1 (function
          | [ x ] -> [ NTDSL.einsum1 "a => a^b" x () ]
          | _ -> assert false)
      in
      let x3 = x 3 in
      let res2 = Shape.make ~debug_name:"scheme_res2" ~id:99002 () in
      Tensor.Scheme.instantiate s_uncap ~args:[ x3.shape ] ~results:[ res2 ];
      let refused_uncap =
        match Shape.to_dims res2 with
        | _ -> false
        | exception Row.Shape_error (msg, _) -> String.is_substring msg ~substring:"Shape.set_dim"
        | exception _ -> false
      in
      p "instantiated scheme still refuses uncaptured a => a^b" refused_uncap);
  (* gh-ocannl-2418: [non_zero_vars] only marks variables appearing both as a concat component and
     as a non-concat axis in the same spec, so a literal 0-extent axis passed through a plain
     non-concat einsum keeps its base verdict (out of scope for the zero rules). *)
  Verdict.case "plain einsum keeps 0-extent row axis out of scope" (fun () ->
      Tensor.unsafe_reinitialize ();
      let z = NTDSL.term ~fetch_op:(Constant 0.) ~output_dims:[ 0 ] () in
      let t = NTDSL.einsum1 "a => a" z () in
      let ok =
        match Ir.Tnode.dims_array t.Tensor.value with
        | dims -> List.equal Int.equal (Array.to_list dims) [ 0 ]
        | exception _ -> false
      in
      p "0-extent operand through plain einsum a => a still solves to [0]" ok)
