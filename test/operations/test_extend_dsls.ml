open! Base
open Ocannl.Nn_blocks.DSL_modules

(* Read by [counted_power]'s exponent and bumped by its base, to show which runs first. *)
let counter = ref 2

(* An exponent the helper reads through an escape. *)
let exponent = ref 2.0

(* Test module-level expansion *)
[%%extend_dsls
let my_tensor x = TDSL.O.( + ) x !.2.0 + !.1.0

let my_complex_op a b c =
  let d = a * b in
  let e = d + c in
  relu e

let my_random_op () = { u1 = uniform () } - { u2 = uniform () }

(* A bare [**.] tail is the named [pointpow], exponent first (gh-ocannl-2320); the exponent stays a
   float, an integer literal converted. *)
let squared x = x **. 2
let float_squared x = x **. 2.0
let escaped_squared x = x **. [%oc !exponent]

(* Return the intermediate unchanged so its own gradient state is observable. *)
let non_tail_square x =
  let square = x **. 2 in
  fun ?label:_ ?node_label:_ () -> square

(* The infix application runs the exponent before the base: the power is the counter's value before
   the base bumps it. *)
let counted_power x =
  [%oc
    Int.incr counter;
    x]
  **. Float.of_int !counter]

(* The above should create TDSL and NTDSL modules, each containing the functions with appropriate
   DSL operators. *)

let () =
  (* Test that the functions are available in each DSL module *)
  let open! DSL_modules.TDSL.O in
  let x = uniform () in
  let result = my_complex_op (my_tensor x) (my_random_op ()) x in
  Tensor.print ~here:[%here] ~with_code:false ~with_grad:true `Inline result

let () =
  let open! DSL_modules.NTDSL.O in
  let x = uniform () in
  let result = my_complex_op (my_tensor x) (my_random_op ()) x in
  if Set.exists result.Tensor.params ~f:(fun p -> Option.is_some p.Tensor.diff) then
    failwith "NTDSL %%extend_dsls helper unexpectedly created gradient-bearing inline params";
  Tensor.print ~here:[%here] ~with_code:false ~with_grad:true `Inline result

let () =
  let open Verdict.Claims in
  let source = Tensor.term_init [| 2.; -4.; 8.; -16. |] ~grad_spec:Prohibit_grad () in
  let with_grad = Tensor.term_init [| 2.; -4.; 8.; -16. |] ~grad_spec:Require_grad () in
  p "TDSL non-tail power carries a gradient"
    (Option.is_some (DSL_modules.TDSL.O.non_tail_square with_grad).Tensor.diff);
  p "NTDSL non-tail power has no gradient"
    (Option.is_none (DSL_modules.NTDSL.O.non_tail_square with_grad).Tensor.diff);
  (* The counted power starts from 2, which its exponent reads before its base bumps it to 3. Only
     the NTDSL helper shows it: the TDSL one is shape-schemed, and its first application also runs
     the body under a trace: an effectful body is outside gh-ocannl-1751's determinism premise. Its
     expansion is pinned by test/ppx/test_extend_dsls_power. *)
  ignore
    (DSL_modules.TDSL.O.counted_power
      : ?label:string list -> ?node_label:Ir.Tnode.Label.t -> Tensor.t -> Tensor.t);
  counter := 2;
  let ntdsl_counted = DSL_modules.NTDSL.O.counted_power source in
  p "the effectful base ran once, after its exponent" (!counter = 3);
  let plain_escaped = [%op source **. [%oc !exponent]] in
  let squares = [| 4.; 16.; 64.; 256. |] in
  let cases =
    [
      ("TDSL integer power", DSL_modules.TDSL.O.squared source);
      ("NTDSL integer power", DSL_modules.NTDSL.O.squared source);
      ("TDSL float power", DSL_modules.TDSL.O.float_squared source);
      ("NTDSL float power", DSL_modules.NTDSL.O.float_squared source);
      ("TDSL escaped power", DSL_modules.TDSL.O.escaped_squared source);
      ("NTDSL escaped power", DSL_modules.NTDSL.O.escaped_squared source);
      ("Plain %op escaped power", plain_escaped);
      ("NTDSL effectful-base power", ntdsl_counted);
    ]
  in
  let combined =
    List.reduce_exn (List.map cases ~f:(fun (_, t) -> t)) ~f:(fun a b -> TDSL.O.(a + b))
  in
  let ctx =
    Ocannl.Train.forward_once
      ~requests:
        (List.concat_map cases ~f:(fun (_, t) ->
             [ (t.Tensor.value, Ir.Tnode.Materialize); (t.Tensor.value, Ir.Tnode.Observe) ]))
      (Context.cpu ()) combined
  in
  List.iter cases ~f:(fun (name, t) ->
      pf "%s computes the squares" name
        (Array.equal Float.equal (Context.get_values ctx t.Tensor.value) squares))

(* gh-ocannl-2846: generated %%extend_dsls wrappers accept and forward ?node_label through
   Tensor.op_fun across all five routes (plain extension, overridden primitive, escaped helper,
   terminal constructor, chained extension) without capturing user parameter names. *)
module Extended_inherited_labels = struct
  [%%extend_dsls
  let ( +! ) x y = x + y
  let relu x = x + !.1.0
  let ( +$ ) x y = [%oc Ocannl.Operation.add ~grad_spec x y]
  let ( !+ ) _x = term ?init_data:None ~fetch_op:Tensor.Range_over_offsets
  let ( +@ ) node_label y = node_label + y
  let ( +@@ ) __ocannl_node_label y = __ocannl_node_label + y
  let ( +@@@@ ) label y = label + y
  let ( +~ ) (_ as node_label) y = node_label + y
  let ( +~~ ) (_ as label) y = label + y]

  open DSL_modules

  (* Binding-0 callee-name controls: the first binding in each block gets index 0, so a plain value
     alias would collide directly with the parameter or alias name. *)
  module First_binding_callee_capture = struct
    [%%extend_dsls let ( +@@@ ) __ocannl_ext_0 y = __ocannl_ext_0 + y]
  end

  module First_binding_alias_capture = struct
    [%%extend_dsls let ( +~~~ ) (_ as ext_0) y = ext_0 + y]
  end

  module First_binding_unused_alias_capture = struct
    [%%extend_dsls let ( +~~~~ ) (_ as __ocannl_ext_0) y = y + !.1.0]
  end

  (* Chained extension where an earlier %%extend_dsls exports [__ocannl_ext_0] and [ext_0] in its
     [O] submodule: the second extension's [include TDSL.O] must not shadow its own private
     callee. *)
  module Chained_shadow_stage1 = struct
    [%%extend_dsls
    let __ocannl_ext_0 x y = x + y
    let ext_0 x y = x + y]
  end

  module Chained_shadow_stage2 = struct
    open Chained_shadow_stage1.DSL_modules

    [%%extend_dsls let ( +! ) x y = x - y]
  end

  (* Module-name freshness: the user's binding mentions a module named [Ocannl_ext_callees]. *)
  module Module_name_capture = struct
    module Ocannl_ext_callees = struct
      type t = Tensor.t
    end

    [%%extend_dsls let ( +* ) (x : Ocannl_ext_callees.t) y = x + y]
  end

  module Chained = struct
    [%%extend_dsls let ( +!! ) x y = x +$ y]
  end

  let%op combine x y = x +! y
  let%op r x = relu x
  let%op combine_u ?label () x y = x +! y
  let%op combine_esc x y = x +$ y
  let%op term_ext x = !+x
  let%op cap_nl x y = x +@ y
  let%op cap_onl x y = x +@@ y
  let%op cap_l x y = x +@@@@ y
  let%op cap_alias_nl x y = x +~ y
  let%op cap_alias_l x y = x +~~ y

  let%op cap_ext0 x y =
    let open First_binding_callee_capture.DSL_modules.TDSL.O in
    x +@@@ y

  let%op cap_alias_ext0 x y =
    let open First_binding_alias_capture.DSL_modules.TDSL.O in
    x +~~~ y

  let%op cap_unused_alias_ext0 x y =
    let open First_binding_unused_alias_capture.DSL_modules.TDSL.O in
    x +~~~~ y

  let%op combine_shadow_chain x y =
    let open Chained_shadow_stage2.DSL_modules.TDSL.O in
    x +! y

  let%op cap_mod_name x y =
    let open Module_name_capture.DSL_modules.TDSL.O in
    x +* y

  let%op combine_chain x y =
    let open Chained.DSL_modules.TDSL.O in
    x +!! y

  let () =
    let open Verdict.Claims in
    let label_sexp (t : Tensor.t) = Ir.Tnode.Label.sexp_of_t t.Tensor.value.label in
    let expected_sexp xs = Sexp.List (List.map xs ~f:(fun s -> Sexp.Atom s)) in
    let a = NTDSL.number ~label:[ "a" ] 1.0 in
    let b = NTDSL.number ~label:[ "b" ] 2.0 in
    let c = combine a b in
    let ra = r a in
    let cu = combine_u ~label:[ "u" ] () a b in
    let ce = combine_esc a b in
    let te = term_ext a in
    let cc = combine_chain a b in
    let c_nl = cap_nl a b in
    let c_onl = cap_onl a b in
    let c_l = cap_l a b in
    let c_alias_nl = cap_alias_nl a b in
    let c_alias_l = cap_alias_l a b in
    let c_ext0 = cap_ext0 a b in
    let c_alias_ext0 = cap_alias_ext0 a b in
    let c_unused_alias_ext0 = cap_unused_alias_ext0 a b in
    let c_shadow_chain = combine_shadow_chain a b in
    let c_mod_name = cap_mod_name a b in
    let nc = DSL_modules.NTDSL.O.( +! ) ~node_label:(Ir.Tnode.Label.of_list [ "ncomb" ]) a b in
    let nra = DSL_modules.NTDSL.O.relu ~node_label:(Ir.Tnode.Label.of_list [ "nr" ]) a in
    let nce = DSL_modules.NTDSL.O.( +$ ) ~node_label:(Ir.Tnode.Label.of_list [ "nesc" ]) a b in
    let nte = DSL_modules.NTDSL.O.( !+ ) ~node_label:(Ir.Tnode.Label.of_list [ "nterm" ]) a in
    let ncc =
      Chained.DSL_modules.NTDSL.O.( +!! ) ~node_label:(Ir.Tnode.Label.of_list [ "nchain" ]) a b
    in
    let _ =
      ( DSL_modules.NTDSL.O.( +@ ) a b,
        DSL_modules.NTDSL.O.( +@@ ) a b,
        DSL_modules.NTDSL.O.( +@@@@ ) a b,
        DSL_modules.NTDSL.O.( +~ ) a b,
        DSL_modules.NTDSL.O.( +~~ ) a b,
        First_binding_callee_capture.DSL_modules.NTDSL.O.( +@@@ ) a b,
        First_binding_alias_capture.DSL_modules.NTDSL.O.( +~~~ ) a b,
        First_binding_unused_alias_capture.DSL_modules.NTDSL.O.( +~~~~ ) a b,
        Chained_shadow_stage1.DSL_modules.TDSL.O.ext_0 a b,
        Chained_shadow_stage1.DSL_modules.NTDSL.O.__ocannl_ext_0 a b,
        Chained_shadow_stage1.DSL_modules.NTDSL.O.ext_0 a b,
        Chained_shadow_stage2.DSL_modules.NTDSL.O.( +! ) a b,
        Module_name_capture.DSL_modules.NTDSL.O.( +* ) a b )
    in
    p "plain %%extend_dsls operator inherits no-unit %op label components"
      (Sexp.equal (label_sexp c) (expected_sexp [ "+"; "combine"; "1"; "a"; "2"; "b" ]));
    p "overridden primitive %%extend_dsls operator inherits no-unit %op label components"
      (Sexp.equal (label_sexp ra) (expected_sexp [ "+"; "r"; "1"; "a" ]));
    p "plain %%extend_dsls operator preserves unit-staged %op label components"
      (Sexp.equal (label_sexp cu) (expected_sexp [ "+"; "combine_u"; "u" ]));
    p "escaped helper %%extend_dsls operator inherits no-unit %op label components"
      (Sexp.equal (label_sexp ce) (expected_sexp [ "+"; "combine_esc"; "1"; "a"; "2"; "b" ]));
    p "terminal constructor %%extend_dsls operator inherits no-unit %op label components"
      (Sexp.equal (label_sexp te) (expected_sexp [ "term_ext"; "1"; "a" ]));
    p "chained %%extend_dsls operator over escaped helper inherits no-unit %op label components"
      (Sexp.equal (label_sexp cc) (expected_sexp [ "+"; "combine_chain"; "1"; "a"; "2"; "b" ]));
    p "positional param named node_label does not capture ?node_label"
      (Sexp.equal (label_sexp c_nl) (expected_sexp [ "+"; "cap_nl"; "1"; "a"; "2"; "b" ]));
    p "positional param named __ocannl_node_label does not capture ?node_label"
      (Sexp.equal (label_sexp c_onl) (expected_sexp [ "+"; "cap_onl"; "1"; "a"; "2"; "b" ]));
    p "positional param named label does not capture ?label"
      (Sexp.equal (label_sexp c_l) (expected_sexp [ "+"; "cap_l"; "1"; "a"; "2"; "b" ]));
    p "pattern alias (_ as node_label) does not capture ?node_label"
      (Sexp.equal (label_sexp c_alias_nl)
         (expected_sexp [ "+"; "cap_alias_nl"; "1"; "a"; "2"; "b" ]));
    p "pattern alias (_ as label) does not capture ?label"
      (Sexp.equal (label_sexp c_alias_l) (expected_sexp [ "+"; "cap_alias_l"; "1"; "a"; "2"; "b" ]));
    p "binding-0 param named __ocannl_ext_0 does not capture wrapper callee"
      (Sexp.equal (label_sexp c_ext0) (expected_sexp [ "+"; "cap_ext0"; "1"; "a"; "2"; "b" ]));
    p "binding-0 pattern alias (_ as ext_0) does not capture wrapper callee"
      (Sexp.equal (label_sexp c_alias_ext0)
         (expected_sexp [ "+"; "cap_alias_ext0"; "1"; "a"; "2"; "b" ]));
    p "binding-0 unused pattern alias (_ as __ocannl_ext_0) does not capture wrapper callee"
      (Sexp.equal (label_sexp c_unused_alias_ext0)
         (expected_sexp [ "+"; "cap_unused_alias_ext0"; "1"; "a"; "2"; "b" ]));
    p "chained %%extend_dsls after exporting __ocannl_ext_0 and ext_0 keeps its own callee"
      (Sexp.equal (label_sexp c_shadow_chain)
         (expected_sexp [ "-"; "combine_shadow_chain"; "1"; "a"; "2"; "b" ]));
    p "user module named Ocannl_ext_callees does not capture wrapper callee module"
      (Sexp.equal (label_sexp c_mod_name)
         (expected_sexp [ "+"; "cap_mod_name"; "1"; "a"; "2"; "b" ]));
    p "NTDSL plain %%extend_dsls operator forwards ?node_label"
      (Sexp.equal (label_sexp nc) (expected_sexp [ "+"; "ncomb" ]));
    p "NTDSL overridden primitive %%extend_dsls operator forwards ?node_label"
      (Sexp.equal (label_sexp nra) (expected_sexp [ "+"; "nr" ]));
    p "NTDSL escaped helper %%extend_dsls operator forwards ?node_label"
      (Sexp.equal (label_sexp nce) (expected_sexp [ "+"; "nesc" ]));
    p "NTDSL terminal constructor %%extend_dsls operator forwards ?node_label"
      (Sexp.equal (label_sexp nte) (expected_sexp [ "nterm" ]));
    p "NTDSL chained %%extend_dsls operator forwards ?node_label"
      (Sexp.equal (label_sexp ncc) (expected_sexp [ "+"; "nchain" ]));
    let ctx =
      Ocannl.Train.forward_once
        ~requests:
          [
            (c.value, Ir.Tnode.Materialize);
            (ra.value, Ir.Tnode.Materialize);
            (ce.value, Ir.Tnode.Materialize);
            (cc.value, Ir.Tnode.Materialize);
            (c_shadow_chain.value, Ir.Tnode.Materialize);
            (c.value, Ir.Tnode.Observe);
            (ra.value, Ir.Tnode.Observe);
            (ce.value, Ir.Tnode.Observe);
            (cc.value, Ir.Tnode.Observe);
            (c_shadow_chain.value, Ir.Tnode.Observe);
          ]
        (Context.cpu ())
        (TDSL.O.( + ) (TDSL.O.( + ) (TDSL.O.( + ) c ra) (TDSL.O.( + ) ce cc)) c_shadow_chain)
    in
    p "plain %%extend_dsls operator computes expected sum"
      (Array.equal Float.equal (Context.get_values ctx c.Tensor.value) [| 3.0 |]);
    p "overridden primitive %%extend_dsls operator computes expected shifted value"
      (Array.equal Float.equal (Context.get_values ctx ra.Tensor.value) [| 2.0 |]);
    p "escaped helper %%extend_dsls operator computes expected sum"
      (Array.equal Float.equal (Context.get_values ctx ce.Tensor.value) [| 3.0 |]);
    p "chained %%extend_dsls operator computes expected sum"
      (Array.equal Float.equal (Context.get_values ctx cc.Tensor.value) [| 3.0 |]);
    p "chained %%extend_dsls after __ocannl_ext_0/ext_0 export computes expected difference"
      (Array.equal Float.equal (Context.get_values ctx c_shadow_chain.Tensor.value) [| -1.0 |])
end
