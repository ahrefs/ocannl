(* gh-ocannl-2237: operator initialization and annotated uncurried heads use the DSL signatures. *)
open Base
open Ocannl
open Nn_blocks.DSL_modules
open Verdict.Claims

(* A power the user wrote with its qualifier keeps it: the initializer is this module's operation,
   not [NTDSL.pointpow]. *)
module Custom_power = struct
  module TDSL = struct
    include TDSL

    module O = struct
      include TDSL.O

      let ( **. ) base _exponent = NTDSL.relu base
    end
  end

  let explicit_power source e = [%op { w = TDSL.O.( **. ) source e }]
end

module Extended = struct
  [%%extend_dsls let f a b = add (a, b)]
end

(* Closures that return a tensor: their constrained calls stay under the DSL's [O]. *)
module Extended_returned = struct
  [%%extend_dsls
  let quotient a b =
   fun ?label:(_ : string list option) ?node_label:(_ : Ir.Tnode.Label.t option) () ->
    (a /. b : Tensor.t)

  let difference a b =
   fun ?label:(_ : string list option) ?node_label:(_ : Ir.Tnode.Label.t option) () -> (sub a : _) b]
end

let () =
  let source = Tensor.term_init [| 2.; -4.; 8.; -16. |] ~grad_spec:Prohibit_grad () in
  let other = Tensor.term_init [| 1.; 2.; -3.; 4. |] ~grad_spec:Prohibit_grad () in
  (* Initializers share these computed sources with the ordinary calls below. Establish them before
     parameter initialization reads them from the context. *)
  let ctx =
    Train.forward_once
      ~requests:[ (source.Tensor.value, Materialize); (other.Tensor.value, Materialize) ]
      (Context.cpu ()) (TDSL.O.add source other)
  in
  (* A non-literal exponent: the power arm's other route. *)
  let e = 3.0 in
  (* Embedded constants (from [!.] and [!..]) fill the declaration as a literal would. *)
  let x = 1.5 and n = 3 in
  let evaluations = ref 0 in
  let count t =
    Int.incr evaluations;
    t
  in
  let order = ref [] in
  let note name t =
    order := name :: !order;
    t
  in
  let cases =
    [
      ("tensor initializer", [%op { w = source + other }], [| 3.; -2.; 5.; -12. |]);
      ("literal initializer", [%op { w = source + 0.0 }], [| 2.; -4.; 8.; -16. |]);
      ("subtraction initializer", [%op { w = source - 2.0 }], [| 0.; -6.; 6.; -18. |]);
      ("multiplication initializer", [%op { w = source *. 2.0 }], [| 4.; -8.; 16.; -32. |]);
      ("division initializer", [%op { w = source /. 2.0 }], [| 1.; -2.; 4.; -8. |]);
      ("integer power initializer", [%op { w = source **. 2 }], [| 4.; 16.; 64.; 256. |]);
      ("float power initializer", [%op { w = source **. 2.0 }], [| 4.; 16.; 64.; 256. |]);
      ("non-literal power initializer", [%op { w = source **. e }], [| 8.; -64.; 512.; -4096. |]);
      ( "effectful-base power initializer",
        (let n = ref 2 in
         [%op
           {
             w =
               [%oc
                 Int.incr n;
                 source]
               **. Float.of_int !n;
           }]),
        [| 4.; 16.; 64.; 256. |] );
      ("explicit power head", Custom_power.explicit_power source e, [| 2.; 0.; 8.; 0. |]);
      ("embedded float initializer", [%op { w = !.x; o = [ 4 ] }], [| 1.5; 1.5; 1.5; 1.5 |]);
      ("embedded integer initializer", [%op { w = !..n; o = [ 4 ] }], [| 3.; 3.; 3.; 3. |]);
      ("nested embedded float initializer", [%op { w = source + !.x }], [| 3.5; -2.5; 9.5; -14.5 |]);
      ("named binary initializer", [%op { w = add source other }], [| 3.; -2.; 5.; -12. |]);
      ("constrained initializer head", [%op { w = (add : _) source other }], [| 3.; -2.; 5.; -12. |]);
      ( "constrained initializer result",
        [%op { w = (add source other : _) }],
        [| 3.; -2.; 5.; -12. |] );
      ( "constrained initializer tuple",
        [%op { w = add (([%oc count source], other) : Tensor.t * Tensor.t) }],
        [| 3.; -2.; 5.; -12. |] );
      ( "nested initializer constraints",
        [%op
          {
            w =
              ((((fma : _) : _) (((source, 2.0, 3.0) : Tensor.t * Tensor.t * Tensor.t) : _)
                 : Tensor.op_fun)
                : _);
          }],
        [| 7.; -5.; 19.; -29. |] );
      (* gh-ocannl-3167: division and subtraction tell the order of the operands. *)
      ( "constrained pointwise product",
        [%op { w = (source *. other : _) }],
        [| 2.; -8.; -24.; -64. |] );
      ( "constrained pointwise quotient",
        [%op { w = (2.0 /. source : Tensor.op_fun) }],
        [| 1.; -0.5; 0.25; -0.125 |] );
      ( "constrained partial application",
        [%op { w = (add [%oc note "first" source] : _) [%oc note "second" other] }],
        [| 3.; -2.; 5.; -12. |] );
      ( "constrained partial difference",
        [%op { w = (sub source : Tensor.t -> _) other }],
        [| 1.; -6.; 11.; -20. |] );
      ( "nested constrained partial quotient",
        [%op { w = (((( /. ) : _) 2.0 : _) source : _) }],
        [| 1.; -0.5; 0.25; -0.125 |] );
      ("constrained power", [%op { w = (source **. 2 : _) }], [| 4.; 16.; 64.; 256. |]);
      ( "constrained call of a let-bound name",
        [%op
          {
            w =
              (let add ?label:_ a b = NTDSL.sub a b in
               (add source other : _));
          }],
        [| 1.; -6.; 11.; -20. |] );
      ( "constrained quotient a TDSL extension returns",
        Extended_returned.DSL_modules.TDSL.O.quotient (NTDSL.number 2.0) source,
        [| 1.; -0.5; 0.25; -0.125 |] );
      ( "constrained quotient an NTDSL extension returns",
        Extended_returned.DSL_modules.NTDSL.O.quotient (NTDSL.number 2.0) source,
        [| 1.; -0.5; 0.25; -0.125 |] );
      ( "constrained partial difference a TDSL extension returns",
        Extended_returned.DSL_modules.TDSL.O.difference source other,
        [| 1.; -6.; 11.; -20. |] );
      ( "constrained partial difference an NTDSL extension returns",
        Extended_returned.DSL_modules.NTDSL.O.difference source other,
        [| 1.; -6.; 11.; -20. |] );
      ( "uncurried TDSL extension",
        Extended.DSL_modules.TDSL.O.f source other,
        [| 3.; -2.; 5.; -12. |] );
      ( "uncurried NTDSL extension",
        Extended.DSL_modules.NTDSL.O.f source other,
        [| 3.; -2.; 5.; -12. |] );
      ("named unary initializer", [%op { w = relu source }], [| 2.; 0.; 8.; 0. |]);
      ("named ternary initializer", [%op { w = fma source 2.0 3.0 }], [| 7.; -5.; 19.; -29. |]);
      (* The named [O] spellings [Ppx_shared.operators] renames (ahrefs/ocannl#2758): operands kept
         in order (swapped, the division gives [| 1.; -2.; 4.; -8. |] and the comparison its
         complement), and [exp2] distinct from [exp]. *)
      ("named mul initializer", [%op { w = mul source other }], [| 2.; -8.; -24.; -64. |]);
      ("named div initializer", [%op { w = div 2.0 source }], [| 1.; -0.5; 0.25; -0.125 |]);
      ("named le initializer", [%op { w = source <= other }], [| 0.; 1.; 0.; 1. |]);
      ("named exp2 initializer", [%op { w = exp2 other }], [| 2.; 4.; 0.125; 16. |]);
      (* gh-ocannl-3252: the einsum operators. Summing over [other] alone tells the operands apart,
         and no two operators, nor the pointwise operation without its spec, give the same
         values. *)
      ("++ initializer", [%op { w = source ++ "i => " }], [| -10. |]);
      ("@^^ initializer", [%op { w = source @^^ "i => " }], [| 8. |]);
      ("+* initializer", [%op { w = source +* "i; j => i" other }], [| 8.; -16.; 32.; -64. |]);
      ("+++ initializer", [%op { w = source +++ "i; j => i" other }], [| 12.; -12.; 36.; -60. |]);
      ("@^+ initializer", [%op { w = source @^+ "i; j => i" other }], [| 6.; 0.; 12.; -12. |]);
      ( "++^ initializer",
        [%op { w = (source, other) ++^ "i; j => i^j" }],
        [| 2.; -4.; 8.; -16.; 1.; 2.; -3.; 4. |] );
      (* A list that is the whole initializer is read as numbers, so the block tensors are in the
         body of a [let]. A parameter has no batch axes, so there is none in array syntax. *)
      ( "block tensor initializer",
        [%op
          {
            w =
              (let first = source in
               [ first; other ]);
          }],
        [| 2.; -4.; 8.; -16.; 1.; 2.; -3.; 4. |] );
      ( "nested block tensor initializer",
        [%op
          {
            w =
              (let first = source in
               [ (first, other); (other, first) ]);
          }],
        [| 2.; 1.; -4.; 2.; 8.; -3.; -16.; 4.; 1.; 2.; 2.; -4.; -3.; 8.; 4.; -16. |] );
      ("binary head", [%op (add : _) (source, other)], [| 3.; -2.; 5.; -12. |]);
      ( "binary head and tuple",
        [%op (add : _) ((source, other) : Tensor.t * Tensor.t)],
        [| 3.; -2.; 5.; -12. |] );
      ("ternary head", [%op (fma : _) (source, 2.0, 3.0)], [| 7.; -5.; 19.; -29. |]);
      ( "ternary head and tuple",
        [%op ((fma : _) : _) (((source, 2.0, 3.0) : Tensor.t * Tensor.t * Tensor.t) : _)],
        [| 7.; -5.; 19.; -29. |] );
    ]
  in
  p "constrained tuple evaluates its effectful operand once" (Int.equal !evaluations 1);
  p "constrained partial application evaluates each operand once, the outer one first"
    (List.equal String.equal (List.rev !order) [ "second"; "first" ]);
  let requests =
    List.concat_map cases ~f:(fun (_, t, _) ->
        [ (t.Tensor.value, Ir.Tnode.Materialize); (t.Tensor.value, Ir.Tnode.Observe) ])
  in
  (* The cases differ in shape, so their sums are what is combined. The [|->] closes the rows of a
     sum: an input axis that it kept would widen the other parameters. *)
  let combined =
    List.map cases ~f:(fun (_, t, _) -> [%op t ++ "...|...->... => |->0"])
    |> List.reduce_exn ~f:TDSL.O.add
  in
  let ctx = Train.forward_once ~requests ctx combined in
  List.iter cases ~f:(fun (name, t, expected) ->
      pf "%s computes its expected values" name
        (Array.equal Float.equal (Context.get_values ctx t.Tensor.value) expected))
