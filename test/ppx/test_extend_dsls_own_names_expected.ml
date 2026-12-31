open Ocannl
open Nn_blocks.DSL_modules
[@@@warning "-unused-var-unused-value-declaration"]
module Own_add = struct let add a b = NTDSL.sub a b end
module DSL_modules =
  struct
    module Ir = Ir
    module Shape = Shape
    module Tensor = Tensor
    open
      struct
        module Ocannl_extended_tdsl =
          struct
            include TDSL
            let other_name =
              let open! TDSL.O in
                let __ocannl_body a b =
                  let my_sub a b =
                    Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                      (fun () -> NTDSL.sub a b) in
                  Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                    (fun () -> my_sub a b) in
                let __ocannl_scheme =
                  Tensor.Scheme.For_ppx.deferred
                    ~name:"%op function at ./test_extend_dsls_own_names.ml:19"
                    ~arity:2
                    (function
                     | a::b::[] -> __ocannl_body a b
                     | _ -> assert false) in
                fun a b ->
                  Tensor.Scheme.For_ppx.apply __ocannl_scheme [a; b]
                    (fun () -> __ocannl_body a b)
            and let_bound =
              let open! TDSL.O in
                let __ocannl_body a b =
                  let add a b =
                    Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                      (fun () -> NTDSL.sub a b) in
                  Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                    (fun () -> add a b) in
                let __ocannl_scheme =
                  Tensor.Scheme.For_ppx.deferred
                    ~name:"%op function at ./test_extend_dsls_own_names.ml:23"
                    ~arity:2
                    (function
                     | a::b::[] -> __ocannl_body a b
                     | _ -> assert false) in
                fun a b ->
                  Tensor.Scheme.For_ppx.apply __ocannl_scheme [a; b]
                    (fun () -> __ocannl_body a b)
            and let_pattern =
              let open! TDSL.O in
                let __ocannl_body a b =
                  let (add, _) = ((fun a b -> NTDSL.sub a b), ()) in
                  Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                    (fun () -> add a b) in
                let __ocannl_scheme =
                  Tensor.Scheme.For_ppx.deferred
                    ~name:"%op function at ./test_extend_dsls_own_names.ml:27"
                    ~arity:2
                    (function
                     | a::b::[] -> __ocannl_body a b
                     | _ -> assert false) in
                fun a b ->
                  Tensor.Scheme.For_ppx.apply __ocannl_scheme [a; b]
                    (fun () -> __ocannl_body a b)
            and let_rec =
              let open! TDSL.O in
                let __ocannl_body a b =
                  let rec add ?label:_ ?(swap= true) a b =
                    if swap
                    then add ?label:(Some ["add"]) ~swap:false b a
                    else
                      Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                        (fun () -> NTDSL.sub a b) in
                  Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                    (fun () -> add a b) in
                let __ocannl_scheme =
                  Tensor.Scheme.For_ppx.deferred
                    ~name:"%op function at ./test_extend_dsls_own_names.ml:31"
                    ~arity:2
                    (function
                     | a::b::[] -> __ocannl_body a b
                     | _ -> assert false) in
                fun a b ->
                  Tensor.Scheme.For_ppx.apply __ocannl_scheme [a; b]
                    (fun () -> __ocannl_body a b)
            and let_outer_name =
              let open! TDSL.O in
                let __ocannl_body a b =
                  let add a b =
                    let sum = add ?label:(Some ["sum"]) a b in
                    Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                      (fun () -> NTDSL.sub sum b) in
                  Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                    (fun () -> add a b) in
                let __ocannl_scheme =
                  Tensor.Scheme.For_ppx.deferred
                    ~name:"%op function at ./test_extend_dsls_own_names.ml:37"
                    ~arity:2
                    (function
                     | a::b::[] -> __ocannl_body a b
                     | _ -> assert false) in
                fun a b ->
                  Tensor.Scheme.For_ppx.apply __ocannl_scheme [a; b]
                    (fun () -> __ocannl_body a b)
            and parameter =
              let open! TDSL.O in
                fun ~add:(add : Tensor.t -> Tensor.t -> Tensor.op_fun) a b ->
                  Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                    (fun () -> add a b)
            and branch_scope =
              let open! TDSL.O in
                fun ~own a b ->
                  if own
                  then
                    let add a b =
                      Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                        (fun () -> NTDSL.sub a b) in
                    Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                      (fun () -> add a b)
                  else
                    Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                      (fun () -> TDSL.add a b)
            and sequence =
              let open! TDSL.O in
                let __ocannl_body a b =
                  let add a b =
                    Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                      (fun () -> NTDSL.sub a b) in
                  Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                    (fun () -> ignore b);
                  Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                    (fun () -> add a b) in
                let __ocannl_scheme =
                  Tensor.Scheme.For_ppx.deferred
                    ~name:"%op function at ./test_extend_dsls_own_names.ml:53"
                    ~arity:2
                    (function
                     | a::b::[] -> __ocannl_body a b
                     | _ -> assert false) in
                fun a b ->
                  Tensor.Scheme.For_ppx.apply __ocannl_scheme [a; b]
                    (fun () -> __ocannl_body a b)
            and infix =
              let open! TDSL.O in
                let __ocannl_body a b =
                  let (-) a b =
                    Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                      (fun () -> NTDSL.add a b) in
                  Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                    (fun () -> a - b) in
                let __ocannl_scheme =
                  Tensor.Scheme.For_ppx.deferred
                    ~name:"%op function at ./test_extend_dsls_own_names.ml:58"
                    ~arity:2
                    (function
                     | a::b::[] -> __ocannl_body a b
                     | _ -> assert false) in
                fun a b ->
                  Tensor.Scheme.For_ppx.apply __ocannl_scheme [a; b]
                    (fun () -> __ocannl_body a b)
            and power =
              let open! TDSL.O in
                let __ocannl_body a =
                  let ( **. ) base _ =
                    Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                      (fun () -> NTDSL.relu base) in
                  Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                    (fun () -> a **. (TDSL.number ?label:None 2.0)) in
                let __ocannl_scheme =
                  Tensor.Scheme.For_ppx.deferred
                    ~name:"%op function at ./test_extend_dsls_own_names.ml:62"
                    ~arity:1
                    (function | a::[] -> __ocannl_body a | _ -> assert false) in
                fun a ->
                  Tensor.Scheme.For_ppx.apply __ocannl_scheme [a]
                    (fun () -> __ocannl_body a)
            and pipeline =
              let open! TDSL.O in
                fun ~own a b ->
                  let sub b a =
                    Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                      (fun () -> NTDSL.sub b a) in
                  let add b a =
                    Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                      (fun () -> NTDSL.sub a b) in
                  let __x = (+) ?label:None a (TDSL.number ?label:None 0.0) in
                  Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                    (fun () ->
                       (if own
                        then
                          Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                            (fun () -> sub b)
                        else
                          Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                            (fun () -> add b)) __x)
            and escaped_head =
              let open! TDSL.O in
                let __ocannl_body a b =
                  let add a b =
                    Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                      (fun () -> NTDSL.sub a b) in
                  Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                    (fun () -> add a b) in
                let __ocannl_scheme =
                  Tensor.Scheme.For_ppx.deferred
                    ~name:"%op function at ./test_extend_dsls_own_names.ml:74"
                    ~arity:2
                    (function
                     | a::b::[] -> __ocannl_body a b
                     | _ -> assert false) in
                fun a b ->
                  Tensor.Scheme.For_ppx.apply __ocannl_scheme [a; b]
                    (fun () -> __ocannl_body a b)
            and name_from_open =
              let open! TDSL.O in
                let __ocannl_body a b =
                  let open! Own_add in
                    Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                      (fun () -> TDSL.add a b) in
                let __ocannl_scheme =
                  Tensor.Scheme.For_ppx.deferred
                    ~name:"%op function at ./test_extend_dsls_own_names.ml:79"
                    ~arity:2
                    (function
                     | a::b::[] -> __ocannl_body a b
                     | _ -> assert false) in
                fun a b ->
                  Tensor.Scheme.For_ppx.apply __ocannl_scheme [a; b]
                    (fun () -> __ocannl_body a b)
            and let_then_open =
              let open! TDSL.O in
                let __ocannl_body a b =
                  let add a _ =
                    Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                      (fun () -> NTDSL.relu a) in
                  let _ = add in
                  let open! Own_add in
                    Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                      (fun () -> add a b) in
                let __ocannl_scheme =
                  Tensor.Scheme.For_ppx.deferred
                    ~name:"%op function at ./test_extend_dsls_own_names.ml:84"
                    ~arity:2
                    (function
                     | a::b::[] -> __ocannl_body a b
                     | _ -> assert false) in
                fun a b ->
                  Tensor.Scheme.For_ppx.apply __ocannl_scheme [a; b]
                    (fun () -> __ocannl_body a b)
            and mul =
              let open! TDSL.O in
                let __ocannl_body a b =
                  Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                    (fun () -> TDSL.pointmul a b) in
                let __ocannl_scheme =
                  Tensor.Scheme.For_ppx.deferred
                    ~name:"%op function at ./test_extend_dsls_own_names.ml:91"
                    ~arity:2
                    (function
                     | a::b::[] -> __ocannl_body a b
                     | _ -> assert false) in
                fun a b ->
                  Tensor.Scheme.For_ppx.apply __ocannl_scheme [a; b]
                    (fun () -> __ocannl_body a b)
            module O =
              struct
                open
                  struct
                    module Ocannl_ext_callees =
                      struct
                        let ext_0 = other_name
                        and ext_1 = let_bound
                        and ext_2 = let_pattern
                        and ext_3 = let_rec
                        and ext_4 = let_outer_name
                        and ext_5 = parameter
                        and ext_6 = branch_scope
                        and ext_7 = sequence
                        and ext_8 = infix
                        and ext_9 = power
                        and ext_10 = pipeline
                        and ext_11 = escaped_head
                        and ext_12 = name_from_open
                        and ext_13 = let_then_open
                        and ext_14 = mul
                      end
                  end
                include TDSL.O
                let other_name ?label ?node_label a b =
                  Ocannl_ext_callees.ext_0 a b ?label ?node_label ()
                and let_bound ?label ?node_label a b =
                  Ocannl_ext_callees.ext_1 a b ?label ?node_label ()
                and let_pattern ?label ?node_label a b =
                  Ocannl_ext_callees.ext_2 a b ?label ?node_label ()
                and let_rec ?label ?node_label a b =
                  Ocannl_ext_callees.ext_3 a b ?label ?node_label ()
                and let_outer_name ?label ?node_label a b =
                  Ocannl_ext_callees.ext_4 a b ?label ?node_label ()
                and parameter ?label ?node_label
                  ~add:(add : Tensor.t -> Tensor.t -> Tensor.op_fun) a b =
                  Ocannl_ext_callees.ext_5 ~add a b ?label ?node_label ()
                and branch_scope ?label ?node_label ~own a b =
                  Ocannl_ext_callees.ext_6 ~own a b ?label ?node_label ()
                and sequence ?label ?node_label a b =
                  Ocannl_ext_callees.ext_7 a b ?label ?node_label ()
                and infix ?label ?node_label a b =
                  Ocannl_ext_callees.ext_8 a b ?label ?node_label ()
                and power ?label ?node_label a =
                  Ocannl_ext_callees.ext_9 a ?label ?node_label ()
                and pipeline ?label ?node_label ~own a b =
                  Ocannl_ext_callees.ext_10 ~own a b ?label ?node_label ()
                and escaped_head ?label ?node_label a b =
                  Ocannl_ext_callees.ext_11 a b ?label ?node_label ()
                and name_from_open ?label ?node_label a b =
                  Ocannl_ext_callees.ext_12 a b ?label ?node_label ()
                and let_then_open ?label ?node_label a b =
                  Ocannl_ext_callees.ext_13 a b ?label ?node_label ()
                and mul ?label ?node_label a b =
                  Ocannl_ext_callees.ext_14 a b ?label ?node_label ()
              end
          end
      end
    module NTDSL =
      struct
        include NTDSL
        let other_name =
          let open! NTDSL.O in
            fun a b ->
              let my_sub a b =
                Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                  (fun () -> NTDSL.sub a b) in
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () -> my_sub a b)
        and let_bound =
          let open! NTDSL.O in
            fun a b ->
              let add a b =
                Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                  (fun () -> NTDSL.sub a b) in
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () -> add a b)
        and let_pattern =
          let open! NTDSL.O in
            fun a b ->
              let (add, _) = ((fun a b -> NTDSL.sub a b), ()) in
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () -> add a b)
        and let_rec =
          let open! NTDSL.O in
            fun a b ->
              let rec add ?label:_ ?(swap= true) a b =
                if swap
                then add ?label:(Some ["add"]) ~swap:false b a
                else
                  Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                    (fun () -> NTDSL.sub a b) in
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () -> add a b)
        and let_outer_name =
          let open! NTDSL.O in
            fun a b ->
              let add a b =
                let sum = add ?label:(Some ["sum"]) a b in
                Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                  (fun () -> NTDSL.sub sum b) in
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () -> add a b)
        and parameter =
          let open! NTDSL.O in
            fun ~add:(add : Tensor.t -> Tensor.t -> Tensor.op_fun) a b ->
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () -> add a b)
        and branch_scope =
          let open! NTDSL.O in
            fun ~own a b ->
              if own
              then
                let add a b =
                  Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                    (fun () -> NTDSL.sub a b) in
                Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                  (fun () -> add a b)
              else
                Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                  (fun () -> NTDSL.add a b)
        and sequence =
          let open! NTDSL.O in
            fun a b ->
              let add a b =
                Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                  (fun () -> NTDSL.sub a b) in
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () -> ignore b);
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () -> add a b)
        and infix =
          let open! NTDSL.O in
            fun a b ->
              let (-) a b =
                Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                  (fun () -> NTDSL.add a b) in
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__ (fun () -> a - b)
        and power =
          let open! NTDSL.O in
            fun a ->
              let ( **. ) base _ =
                Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                  (fun () -> NTDSL.relu base) in
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () -> a **. (NTDSL.number ?label:None 2.0))
        and pipeline =
          let open! NTDSL.O in
            fun ~own a b ->
              let sub b a =
                Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                  (fun () -> NTDSL.sub b a) in
              let add b a =
                Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                  (fun () -> NTDSL.sub a b) in
              let __x = (+) ?label:None a (NTDSL.number ?label:None 0.0) in
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () ->
                   (if own
                    then
                      Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                        (fun () -> sub b)
                    else
                      Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                        (fun () -> add b)) __x)
        and escaped_head =
          let open! NTDSL.O in
            fun a b ->
              let add a b =
                Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                  (fun () -> NTDSL.sub a b) in
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () -> add a b)
        and name_from_open =
          let open! NTDSL.O in
            fun a b ->
              let open! Own_add in
                Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                  (fun () -> NTDSL.add a b)
        and let_then_open =
          let open! NTDSL.O in
            fun a b ->
              let add a _ =
                Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                  (fun () -> NTDSL.relu a) in
              let _ = add in
              let open! Own_add in
                Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                  (fun () -> add a b)
        and mul =
          let open! NTDSL.O in
            fun a b ->
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () -> NTDSL.pointmul a b)
        module O =
          struct
            open
              struct
                module Ocannl_ext_callees =
                  struct
                    let ext_0 = other_name
                    and ext_1 = let_bound
                    and ext_2 = let_pattern
                    and ext_3 = let_rec
                    and ext_4 = let_outer_name
                    and ext_5 = parameter
                    and ext_6 = branch_scope
                    and ext_7 = sequence
                    and ext_8 = infix
                    and ext_9 = power
                    and ext_10 = pipeline
                    and ext_11 = escaped_head
                    and ext_12 = name_from_open
                    and ext_13 = let_then_open
                    and ext_14 = mul
                  end
              end
            include NTDSL.O
            let other_name ?label ?node_label a b =
              Ocannl_ext_callees.ext_0 a b ?label ?node_label ()
            and let_bound ?label ?node_label a b =
              Ocannl_ext_callees.ext_1 a b ?label ?node_label ()
            and let_pattern ?label ?node_label a b =
              Ocannl_ext_callees.ext_2 a b ?label ?node_label ()
            and let_rec ?label ?node_label a b =
              Ocannl_ext_callees.ext_3 a b ?label ?node_label ()
            and let_outer_name ?label ?node_label a b =
              Ocannl_ext_callees.ext_4 a b ?label ?node_label ()
            and parameter ?label ?node_label
              ~add:(add : Tensor.t -> Tensor.t -> Tensor.op_fun) a b =
              Ocannl_ext_callees.ext_5 ~add a b ?label ?node_label ()
            and branch_scope ?label ?node_label ~own a b =
              Ocannl_ext_callees.ext_6 ~own a b ?label ?node_label ()
            and sequence ?label ?node_label a b =
              Ocannl_ext_callees.ext_7 a b ?label ?node_label ()
            and infix ?label ?node_label a b =
              Ocannl_ext_callees.ext_8 a b ?label ?node_label ()
            and power ?label ?node_label a =
              Ocannl_ext_callees.ext_9 a ?label ?node_label ()
            and pipeline ?label ?node_label ~own a b =
              Ocannl_ext_callees.ext_10 ~own a b ?label ?node_label ()
            and escaped_head ?label ?node_label a b =
              Ocannl_ext_callees.ext_11 a b ?label ?node_label ()
            and name_from_open ?label ?node_label a b =
              Ocannl_ext_callees.ext_12 a b ?label ?node_label ()
            and let_then_open ?label ?node_label a b =
              Ocannl_ext_callees.ext_13 a b ?label ?node_label ()
            and mul ?label ?node_label a b =
              Ocannl_ext_callees.ext_14 a b ?label ?node_label ()
          end
      end
    module TDSL = Ocannl_extended_tdsl
  end
let () =
  let source =
    Tensor.term_init [|2.;(-4.);8.;(-16.)|] ~grad_spec:Prohibit_grad () in
  let other = Tensor.term_init [|1.;2.;(-3.);4.|] ~grad_spec:Prohibit_grad () in
  let sum = [|3.;(-2.);5.;(-12.)|]
  and difference = [|1.;(-6.);11.;(-20.)|] in
  let positives = [|2.;0.;8.;0.|] in
  let swapped a b = NTDSL.sub b a in
  let tdsl =
    let open DSL_modules.TDSL.O in
      [("other name", (other_name source other), difference);
      ("let", (let_bound source other), difference);
      ("let with a tuple pattern", (let_pattern source other), difference);
      ("let rec, swapping once", (let_rec source other),
        [|(-1.);6.;(-11.);20.|]);
      ("let over the outer name", (let_outer_name source other),
        [|2.;(-4.);8.;(-16.)|]);
      ("parameter", (parameter ~add:swapped source other),
        [|(-1.);6.;(-11.);20.|]);
      ("branch with its own binding", (branch_scope ~own:true source other),
        difference);
      ("branch without one", (branch_scope ~own:false source other), sum);
      ("sequence", (sequence source other), difference);
      ("infix operator", (infix source other), sum);
      ("power operator", (power source), positives);
      ("pipeline into a branch", (pipeline ~own:true source other),
        [|(-1.);6.;(-11.);20.|]);
      ("pipeline into the other branch", (pipeline ~own:false source other),
        difference);
      ("escaped head", (escaped_head source other), difference);
      ("name from an open", (name_from_open source other), sum);
      ("let, then an open", (let_then_open source other), difference);
      ("the definition's own name", (mul source other),
        [|2.;(-8.);(-24.);(-64.)|])] in
  let ntdsl =
    let open DSL_modules.NTDSL.O in
      [("other name", (other_name source other), difference);
      ("let", (let_bound source other), difference);
      ("parameter", (parameter ~add:swapped source other),
        [|(-1.);6.;(-11.);20.|]);
      ("infix operator", (infix source other), sum);
      ("power operator", (power source), positives)] in
  let cases =
    (List.map (fun (name, t, expected) -> ("TDSL", name, t, expected)) tdsl)
      @
      (List.map (fun (name, t, expected) -> ("NTDSL", name, t, expected))
         ntdsl) in
  let requests =
    List.concat_map
      (fun (_, _, t, _) ->
         [((t.Tensor.value), Ir.Tnode.Materialize);
         ((t.Tensor.value), Ir.Tnode.Observe)]) cases in
  let combined =
    List.fold_left (fun acc (_, _, t, _) -> TDSL.O.add acc t)
      (TDSL.O.add source other) cases in
  let ctx = Train.forward_once ~requests (Context.cpu ()) combined in
  let values t = Context.get_values ctx t.Tensor.value in
  List.iter
    (fun (dsl, name, t, expected) ->
       Verdict.Claims.pf
         "%s, %s: the definition computes its expected values" dsl name
         (Array.for_all2 Float.equal (values t) expected)) cases;
  (let value_of name =
     let (_, _, t, _) =
       List.find (fun (dsl, n, _, _) -> (dsl = "TDSL") && (n = name)) cases in
     values t in
   Verdict.Claims.p
     "a local add computes what the same function of another name does"
     (Array.for_all2 Float.equal (value_of "let") (value_of "other name")))
