open Base
open Ocannl
open Nn_blocks.DSL_modules

(* gh-ocannl-1987: parameters %op cannot honour where they are written, refused with the fix named.
   This file is only expanded, so the golden can pin both error nodes and accepted expansions.

   An inline declaration is created where the enclosing [()] is applied -- without one, when the
   function is defined -- so a field naming a parameter bound later than that was OCaml's "Unbound
   value", or a capture of an outer value of that name. *)
let%op late_field hid_dim x = ({ w } * x) + { b; o = [ hid_dim ] }
let%op late_field_labelled ~hid_dim x = ({ w } * x) + { b; o = [ hid_dim ] }
let%op late_init ~scale x = { w = uniform_at scale } * x
let%op late_number ~scale x = { w = !.scale } * x
let%op late_constrained_call ~scale x = { w = (add scale 1.0 : _) } * x
let%op late_constrained_partial ~scale x = { w = (add 1.0 : _) scale } * x
let%op field_after_unit () ~hid_dim x = ({ w } * x) + { b; o = [ hid_dim ] }

let%op field_in_nested () x =
  let g n y = y + { b; o = [ n ] } in
  g 3 x

(* Bound before [()], or rebound inside the field, the name is in scope. *)
let%op field_before_unit ~hid_dim () x = ({ w } * x) + { b; o = [ hid_dim ] }
let%op field_rebinds hid_dim x = x + { b; o = List.map [ 3 ] ~f:(fun hid_dim -> hid_dim) }

(* gh-ocannl-2058: a name the body binds -- by a let, a match or function case, a for loop -- is
   bound below the lift point as well. A let rebinding a parameter bound before [()] was a silent
   read of the parameter. *)
let%op field_let_bound ~dims () x =
  let n = List.length dims in
  x + { b; o = [ n ] }

let%op field_let_bound_no_unit x =
  let n = [%oc 3] in
  x + { b; o = [ n ] }

let%op field_let_shadows ~n () x =
  let n = [%oc n + 1] in
  x + { b; o = [ n ] }

let%op init_let_bound () x =
  let scale = [%oc 7] in
  { w = uniform_at scale } * x

let%op field_let_tuple () x =
  let ((_, n) as _pair) = [%oc 2, 3] in
  x + { b; o = [ n ] }

let%op field_let_rec () x =
  let rec n = [%oc 3] and f y = y + { b; o = [ n ] } in
  f x

(* Without a [()] directly under [%op], the declarations are created at the definition, above any
   let. *)
let%op let_above_unit =
  let n = [%oc 3] in
  fun () x -> x + { b; o = [ n ] }

let%op field_match_case ~dims () x = match dims with n :: _ -> x + { b; o = [ n ] } | [] -> x

let%op field_function_case ~dims () x =
  List.fold dims ~init:x ~f:(fun x -> function n -> x + { b; o = [ n ] })

let%op field_for_loop () x =
  for n = 1 to 2 do
    ignore (x + { b; o = [ n ] })
  done;
  x

(* Accepted: a binder of the body no field names, and one bound inside the field itself. *)
let%op let_unnamed ~hid_dim () x =
  let n = [%oc 2 * hid_dim] in
  let y = x + { b; o = [ hid_dim ] } in
  y + !..n

let%op let_in_field () x =
  x
  + {
      b;
      o =
        (let n = 3 in
         [ n ]);
    }

(* An unlabelled parameter is taken for a tensor: a label source without [()], a scheme's argument
   after it. One the body uses as an integer or a float was a type error at that use. *)
let%op spec_stride stride x = x +* "stride*o<+k; k => o" { kernel }
let%op spec_dilation dil x = x +* "o<+dil*k; k => o" { kernel }
let%op embedded_float scale x = x *. !.scale
let%op embedded_int count x = x *. !..count
let%op float_exponent n x = x **. n
let%op stride_after_unit () stride x = x +* "stride*o<+k; k => o" { kernel }

(* Not refused: a name the body rebinds (the outer [n] is a tensor), and a function that gets no
   scheme. *)
let%op exponent_rebound n x =
  let pow n = x **. n in
  pow [%oc 2.0] + n

let%op stride_unschemed () stride x = x +* "stride*o<+k; k => o" { kernel } [@@ocannl.no_scheme]

(* Not refused: the operator that takes the name is the definition's own, not the DSL's
   (gh-ocannl-3223). *)
let%op own_exponent n x =
  let ( **. ) a b = a - b in
  x + (x **. n)

let%op own_embedding ~embed:( !. ) n x = x *. !.n

(* Refused: this power is outside the scope of the definition's own. *)
let%op own_operator_elsewhere n x =
  (x **. n)
  +
  let ( **. ) a b = a - b in
  x **. x

(* gh-ocannl-2060: a named einsum form reads the identifiers of its literal spec as an operator
   does, and an integer-to-float conversion takes an integer. *)
let%op named_einsum stride x = einsum "stride*o<+k; k => o" x { kernel }
let%op named_einsum1 stride x = einsum1 "stride*o => o" x
let%op named_outer_sum dil x = outer_sum "o<+dil*k; k => o" x { kernel }
let%op named_tropical stride x = tropical "stride*o<+k; k => o" x { kernel }
let%op named_einmax1 stride x = einmax1 "stride*o => o" x
let%op named_concat stride x y = concat "stride*a; b => a^b" [| x; y |]
let%op named_concat_sum stride x y = concat_sum "stride*a; b => a^b" [| x; y |]
let%op float_of_int_module n x = x *. !.(Float.of_int n)
let%op float_of_int_stdlib n x = x *. !.(float_of_int n)
let%op int_to_float n x = x **. Int.to_float n
let%op named_after_unit () stride x = einsum1 "stride*o => o" x
let%op conversion_after_unit () n x = x *. !.(Float.of_int n)

(* Not refused: a labelled parameter (the spec is substituted), one bound before [()], a function
   that gets no scheme, a name the spec uses only as an axis label, a spec without identifiers
   (expanded as written), and uses this check does not read -- inside [%oc], a conversion spelled
   otherwise, an argument of any other function -- which remain type errors at the use. *)
let%op named_labelled ~stride x = einsum1 "stride*o => o" x
let%op named_before_unit stride () x = einsum1 "stride*o => o" x
let%op named_unschemed () stride x = einsum1 "stride*o => o" x [@@ocannl.no_scheme]
let%op named_axis_label o x = einsum1 "2*o => o" x + o
let%op named_no_identifier x = einsum1 "o => o" x
let%op conversion_in_oc n x = x *. !.[%oc Float.of_int n]
let%op conversion_qualified n x = x *. !.(Stdlib.Float.of_int n)
let%op forwarded n x = x *. !.(Float.of_string (Int.to_string n))

(* An operator that the body binds is not in scope where the declaration is created: refused, not
   replaced by the DSL's (gh-ocannl-3223). *)
let%op own_power_in_declaration () x =
  let ( **. ) a _ = relu a in
  x + { p = x **. 2.0 }

let%op own_embedding_in_declaration () x =
  let ( !. ) _ = x in
  x + { q = !.2.0 }

(* Newly traversed binders still cannot supply a hoisted declaration. *)
let%op field_try_case () x = try x with Failure n -> x + { caught; label = [ n ] }

let%op field_letop () x =
  let* n = [%oc 3] and* m = [%oc 4] in
  x + { first; o = [ n ] } + { second; o = [ m ] }

(* The initializer's non-recursive binder does not cover the reference in its right-hand side. *)
let%op number_let_rhs n () x =
  let n = [%oc Int.succ n] in
  {
    w =
      !..(let n = Int.succ n in
          n);
  }
  * x

let%op init_let_rhs n () x =
  let n = [%oc Int.succ n] in
  {
    w =
      uniform_at
        (let n = Int.succ n in
         n);
  }
  * x

(* The object field binds the method's read. The addition still reads the body's [n]. *)
let%op number_beside_object () x =
  let n = [%oc 3] in
  {
    w =
      !..(object
            val n = 2
            method value = n
          end
            #value + n);
  }
  * x
  + !..n

let%op number_in_val_rhs () x =
  let n = [%oc 3] in
  {
    w =
      !..(object
            val n = 2
            val m = n
            method value = n + m
          end
           #value);
  }
  * x
  + !..n

(* A method declared before a field can read the enclosing name. *)
let%op number_before_val n () x =
  let n = [%oc Int.succ n] in
  {
    w =
      !..(object
            method value = n
            val n = 2
          end
           #value);
  }
  * x
  + !..n

(* An initializer before the field still reads the late-bound enclosing name. *)
let%op number_initializer_before_val n () x =
  let n = [%oc Int.succ n] in
  {
    w =
      !..(object
            initializer ignore n
            val n = 3
            method value = n
          end
           #value);
  }
  * x
  + !..n

class initializer_parent =
  object
    val n = 2
  end

let%op number_in_inherited_method () x =
  let n = [%oc 3] in
  {
    w =
      !..(object
            inherit initializer_parent
            method value = n
          end
           #value);
  }
  * x
  + !..n

class alias_parent =
  object
    method value = 7
  end

let%op number_without_inherited_alias () x =
  let parent =
    [%oc
      object
        method value = 41
      end]
  in
  {
    w =
      !..(object
            inherit alias_parent
            method selected = parent#value
          end
           #selected);
  }
  * x
  + !..(parent#value)

let%op number_before_inherited_alias () x =
  let parent =
    [%oc
      object
        method value = 41
      end]
  in
  {
    w =
      !..(object
            method selected = parent#value
            inherit alias_parent as parent
          end
           #selected);
  }
  * x
  + !..(parent#value)

(* An optional default can read preceding parameters. Its own pattern binds in the body. *)
let%op number_default_earlier_param () x =
  let n = [%oc 3] in
  ({ w = !..((fun n ?(scale = n) () -> scale) 2 ()) } * x) + !..n

let%op number_default_own_param () x =
  let n = [%oc 3] in
  ({ w = !..((fun ?(n = n) () -> n) ()) } * x) + !..n

(* The case pattern binds in its guard as well as its result. *)
let%op number_guard_case_param () x =
  let n = [%oc 3] in
  ({ w = !..(match Some 2 with Some n when n > 0 -> n | _ -> 1) } * x) + !..n

let%op number_guard_free_param () x =
  let n = [%oc 3] in
  ({ w = !..(match Some 2 with Some m when n > 0 -> m | _ -> 1) } * x) + !..n

(* gh-ocannl-3172: raw bits are a tensor, not an initializer, in every position the initializer
   returns. *)
let%op bits_initializer ~bits () x = { w = !%Int64.(bits + bits) } * x
let%op bits_initializer_open ~bits () x = { w = Int64.(!%(bits + bits)) } * x

let%op bits_initializer_let ~bits () x =
  {
    w =
      (let b = bits in
       ();
       !%Int64.(b + b));
  }
  * x

let%op bits_initializer_if ~flag ~bits () x = { w = (if flag then !%bits else !%1L) } * x

let%op bits_initializer_match ~opt ~bits () x =
  { w = (match opt with Some b -> !%b | None -> !%bits) } * x

let%op bits_initializer_try ~bits () x = { w = (try !%bits with _ -> !%1L) } * x

let%op bits_initializer_local ~bits () x =
  {
    w =
      (let module M = Int64 in
       let exception E in
       !%M.(bits + bits));
  }
  * x

(* gh-ocannl-2802: the result's label is fixed at [()], so a [~binding_label] after it is refused
   rather than read as an ordinary parameter. *)
let%op binding_label_after_unit () ~binding_label x = relu x

(* gh-ocannl-2802: the result's label reads the [~binding_label] once the parameters up to its
   capture are bound, so a later one rebinding its name is refused; one after [()] is not read
   there. *)
let%op binding_label_rebound ~binding_label ?(binding_label = [ "late" ]) () x = relu x
let%op binding_label_rebound_no_unit ~binding_label ?(binding_label = [ "late" ]) x = relu x

(* A body operand reading a later binder of the name is no tensor evidence for the [~binding_label]:
   each of these is refused, before [()], without one, and after it. *)
let%op binding_label_operand_rebound ~binding_label:p ?(_saved = (p : string list)) ~operand:p () x
    =
  p + x

let%op binding_label_operand_rebound_no_unit ~binding_label:p ?(_saved = (p : string list))
    ~operand:p x =
  p + x

let%op binding_label_operand_rebound_late () ~binding_label:p ?(_saved = (p : string list))
    ~operand:p x =
  p + x

(* The function a unit stage returns is after [()] too, behind a [let] as well. *)
let%op binding_label_returned () =
  let apply = Fun.id in
  fun ~(binding_label : string list) x ->
    ignore binding_label;
    relu (apply x)

let%op binding_label_returned_cases () =
 fun ~(binding_label : string list) -> function
  | x ->
      ignore binding_label;
      relu x

(* gh-ocannl-3219: an initializer's function is prefixed with [NTDSL], which ignored a parameter or
   a local value of the same name. Refused, with the escape that calls the user's own. *)
let%op shadowed_parameter uniform () x = { w = uniform () } * x
let%op shadowed_labelled ~uniform_at () x = { w = uniform_at 2.0 () } * x
let%op shadowed_no_unit ~uniform x = { w = uniform () } * x

let%op shadowed_nested () x =
  let layer uniform y = { w = uniform () } * y in
  layer [%oc NTDSL.uniform] x

let%op shadowed_let () x =
  let uniform = [%oc NTDSL.uniform1] in
  { w = uniform () } * x

let%op shadowed_case ~init () x =
  match init with Some uniform -> { w = uniform () } * x | None -> x

(* Every name that would be prefixed is refused: a primitive, an operator, and one that only an
   extension of the DSL may have. *)
let%op shadowed_primitive add a b () x = { w = add a b } * x
let%op shadowed_operator ( - ) a b () x = { w = a - b } * x
let%op shadowed_negation ( ~- ) a () x = { w = -a } * x
let%op shadowed_slice ( @| ) a i () x = { w = a @| i } * x
let%op shadowed_unknown make_init () x = { w = make_init 3 () } * x

(* And every form in which it would be. *)
let%op shadowed_pipeline sub a b () x = { w = a |> sub b } * x
let%op shadowed_pair add a b () x = { w = add (a, b) } * x
let%op shadowed_constrained add a b () x = { w = (add a b : _) } * x
let%op shadowed_constrained_late a b () (add : Tensor.t) = { w = (add a b : _) } + [%oc add]
let%op shadowed_constrained_head_late a b () (add : Tensor.t) = { w = (add : _) a b } + [%oc add]
let%op shadowed_branch ~flag uniform () x = { w = (if flag then uniform () else uniform1 ()) } * x

(* The escape must hold the whole initializer: this one is within it. *)
let%op shadowed_inner_escape uniform () x =
  {
    w =
      (let _unused = 1 in
       [%oc uniform ()]);
  }
  * x

(* Under such an escape an operator that is otherwise called as written would be prefixed too. *)
let%op shadowed_inner_power a ( **. ) () x =
  {
    w =
      (let _unused = 1 in
       [%oc a **. 2.0]);
  }
  * x

(* A primitive or an operator that is not applied gets a label, and with it the prefix. *)
let%op shadowed_bare relu () x = { w = relu } * x
let%op shadowed_bare_constrained ( + ) () x = { w = (( + ) : _) } * x

(* The escape is spelled out only for a function applied to [()]. Any other argument can hold what
   [%op] translates and an escape would not: a number, a runtime spec, a nested escape. *)
let%op shadowed_runtime_spec ~stride einsum1 a () x = { w = einsum1 "stride*o => o" a } * x
let%op shadowed_concat concat a b () x = { w = concat "a; b => a^b" [| a *. 2; b |] () } * x
let%op shadowed_concat_escape concat a b () x = { w = concat "a; b => a^b" [%oc [| a; b |]] () } * x
let%op shadowed_argument_escape make_init n () x = { w = make_init [%oc n] () } * x
let%op shadowed_literal add a () x = { w = add a 1.0 } * x

(* Accepted, and expanded as without the check: no binding of the applied name; the whole
   initializer escaped; calls that are not prefixed, and so reach the parameter -- constrained, in a
   [match], not applied, an argument, an operand, an operator called as written; a name that the
   initializer binds again; and an operator that expands to a function of the parameter's name. *)
let%op unshadowed init () x = ({ w = uniform () } * x) + { b = init }
let%op unshadowed_escaped uniform () x = { w = [%oc uniform ()] } * x
let%op unshadowed_constrained uniform () x = { w = (uniform () : _) } * x

let%op unshadowed_match ~init uniform () x =
  { w = (match init with Some init -> init | None -> uniform ()) } * x

let%op unshadowed_argument uniform () x = { w = kaiming uniform () } * x
let%op unshadowed_operand a uniform () x = { w = a + uniform () } * x
let%op unshadowed_power a ( **. ) () x = { w = a **. 2.0 } * x
let%op unshadowed_own_pipeline a ( |> ) g () x = { w = a |> g } * x
let%op unshadowed_bare init () x = { w = init } * x

let%op unshadowed_rebound uniform () x =
  {
    w =
      (let uniform () = NTDSL.uniform1 () in
       uniform ());
  }
  * x

let%op unshadowed_generated a einsum1 () x = { w = a ++ "i => i" } * einsum1 x

(* OCaml's operators are not the DSL's: one reaches the parameter in an escape within the
   initializer too (gh-ocannl-3218). *)
let%op unshadowed_inner_pipeline a ( |> ) g () x =
  {
    w =
      (let _unused = 1 in
       [%oc a |> g]);
  }
  * x

let%op unshadowed_inner_application a ( @@ ) g () x =
  {
    w =
      (let _unused = 1 in
       [%oc g @@ a]);
  }
  * x

(* In an arm a name that the definition binds is left as written, a named einsum form included. *)
let%op unshadowed_arm ~stride ~k einsum1 a () x =
  { w = (match k with 0 -> uniform () | _ -> einsum1 "stride*o => o" a) } * x

(* No operator of the DSL is ever bare in an initializer's result: [NTDSL] has no [( > )] or [( >=
   )], and bare they would be [TDSL.O]'s. Nor is an operator that the PPX does not know, which an
   extension of the DSL may have. *)
let comparison a b =
  [%op
    {
      w =
        (let x = b in
         [%oc a > x]);
    }]

let comparison_or_equal a b =
  [%op
    {
      w =
        (let x = b in
         [%oc a >= x]);
    }]

let comparison_arm k a b = [%op { w = (match k with 0 -> a > b | _ -> [%oc a >= b]) }]

let unknown_operator a b =
  [%op
    {
      w =
        (let x = b in
         [%oc a <+> x]);
    }]

(* A parameter that the declaration does not name may be bound after the [()]. *)
let%op unshadowed_generated_late a () einsum1 x = { w = neg (a ++ "i => i") } * einsum1 x

(* An [open] of a DSL's [O] makes the names of [O] the DSL's again, and an inline declaration is
   lifted out of it (gh-ocannl-3218). There such a name would be the parameter before the [()],
   without a word: refused, in every field, and also where a [let] binds the name in between. *)
let%op opened_operand ~stretch a () x =
  (let open! NTDSL.O in
   { w = NTDSL.neg (stretch a) })
  * stretch x

let%op opened_operand_after_let ~stretch a () x =
  let stretch t = NTDSL.O.relu t in
  (let open! NTDSL.O in
   { w = NTDSL.neg (stretch a) })
  + stretch x

let%op opened_operator ( + ) a () x =
  (let open! NTDSL.O in
   { w = neg (a + a) })
  * x

let%op opened_field ~offsets () x =
  (let open! NTDSL.O in
   { b; o = [ offsets ] })
  + x

(* Accepted: the result, which is qualified; an [open] inside the declaration; and a name that no
   parameter before the [()] has, which is the DSL's at the [()] too. *)
let%op opened_result ~uniform () x =
  (let open! NTDSL.O in
   { w = uniform () })
  * uniform x

let%op open_in_initializer ~uniform () x =
  {
    w =
      (let open! NTDSL.O in
       uniform ());
  }
  * uniform x

let%op open_in_operand ~stretch a () x =
  (let open! NTDSL.O in
   { w = NTDSL.neg NTDSL.O.(stretch a) })
  * stretch x

let%op opened_let_only a () x =
  let stretch t = NTDSL.O.relu t in
  (let open! NTDSL.O in
   { w = NTDSL.neg (stretch a) })
  + stretch x

(* Bound again under the [open], in the initializer or around it, the name is no longer the
   DSL's. *)
let%op rebound_in_initializer ~stretch a () x =
  {
    w =
      (let open! NTDSL.O in
       let stretch t = NTDSL.neg t in
       stretch a);
  }
  * stretch x

let%op rebound_under_open a () x =
  let open! NTDSL.O in
  let stretch t = relu t in
  { w = NTDSL.neg (stretch a) } * stretch x

(* The evidence that a parameter is no tensor follows the same scope: under the [open] these are the
   DSL's einsum form and power, whatever the definition binds around it. *)
let%op opened_stride ~einsum1 stride a = NTDSL.O.(einsum1 "stride*i => i" a) + einsum1 "i" a
let%op opened_exponent ~pow:( **. ) x p = NTDSL.O.(x **. p) + (x **. 2.0)

let%op opened_exponent_after_let x p =
  let ( **. ) b _ = relu b in
  NTDSL.O.(x **. p) + (x **. 2.0)

let%op rebound_exponent x p =
  let open! NTDSL.O in
  let ( **. ) b e = b - e in
  x **. p

(* In an arm too, an operator that the PPX does not know is not called without a word. One that the
   definition binds is, and so is a function of the user's. *)
let unknown_operator_arm k a b = [%op { w = (match k with 0 -> [%oc a <+> b] | _ -> add a b) }]

let%op own_operator_arm ~k ( <+> ) a b () x =
  { w = (match k with 0 -> [%oc a <+> b] | 1 -> [%oc my_init a] | _ -> add a b) } * x

(* What is an operator is OCaml's to say. A word can be one, and an underscore is a letter. *)
let word_operator_arms k a b =
  [%op
    {
      w =
        (match k with
        | 0 -> [%oc a mod b]
        | 1 -> [%oc a land b]
        | 2 -> [%oc a lor b]
        | 3 -> [%oc a lxor b]
        | 4 -> [%oc a lsl b]
        | 5 -> [%oc a lsr b]
        | 6 -> [%oc a asr b]
        | 7 -> [%oc a or b]
        | _ -> a mod b);
    }]

let%op own_word_operator_arm ~k ( mod ) a b () x =
  { w = (match k with 0 -> [%oc a mod b] | _ -> add a b) } * x

let underscore_function_arms k a =
  [%op { w = (match k with 0 -> [%oc __ a] | 1 -> [%oc _init a] | _ -> neg a) }]

(* An operator in an argument is no result: it is OCaml's, as anywhere in an escape. *)
let operator_argument_arms k n =
  [%op
    {
      w =
        (match k with
        | 0 -> my_init [%oc n mod 2]
        | 1 -> [%oc my_init (n mod 2)]
        | _ -> uniform_at [%oc n mod 2] ());
    }]

(* The result is followed through every form, so an enclosing operator is not called without a word
   in any. One that the initializer binds is, and so is one in an operand. *)
let wrapped_operator_arms k a b =
  [%op
    {
      w =
        (match k with
        | 0 ->
            [%oc
              let* x = a in
              x mod b]
        | 1 ->
            [%oc
              let exception E in
              try a mod b with E -> NTDSL.add a b]
        | 2 ->
            [%oc
              let module M = NTDSL.O in
              a mod M.relu b]
        | _ -> NTDSL.add a b);
    }]

let own_wrapped_operator_arms k a b =
  [%op
    {
      w =
        (match k with
        | 0 ->
            [%oc
              let* ( mod ) = NTDSL.sub in
              a mod b]
        | 1 ->
            [%oc
              let ( mod ) = NTDSL.sub in
              let exception E in
              try a mod b with E -> NTDSL.add a b]
        | _ ->
            [%oc
              let module M = NTDSL.O in
              my_init (a mod M.relu b)]);
    }]
