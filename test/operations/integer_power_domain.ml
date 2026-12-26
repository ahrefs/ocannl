(* Known integer exponents use a multiplication/reciprocal algorithm, independently of the optional
   algebra simplifier. Rounding is that algorithm's rounding, not libm pow's rounding. NaN^0 = 1;
   other NaN powers are NaN. Odd powers preserve the sign of zero and infinity; negative powers
   reciprocate the positive power. Fractional powers retain the vendor policy. *)
let () = Unix.putenv "OCANNL_CC_BACKEND_FP_CONTRACT" "off"

open Base
open Ocannl.Operation.DSL_modules
module LL = Ir.Low_level
module Ops = Ir.Ops
module Generated = Test_utils.Generated
open Verdict.Claims

let backend_name = String.lowercase (Utils.get_global_arg ~arg_name:"backend" ~default:"")
let () = Stdio.eprintf "integer-power backend: %s\n" backend_name
let () = Utils.settings.output_debug_files_in_build_directory <- true
let () = Generated.init ~backend_name
let () = LL.optimize_integer_pow := false
let f32 x = Int32.float_of_bits (Int32.bits_of_float x)

let bitwise a b =
  if Float.is_nan b then Float.is_nan a
  else Int64.equal (Int64.bits_of_float a) (Int64.bits_of_float b)

let bases = Integer_power_cases.bases
let exponents = Integer_power_cases.exponents

(* Independent, linear materialized-multiplication oracle: dyadic inputs keep the finite answers
   exact, so this check asks about domain and exceptional values without assuming pow rounding. *)
let oracle ~narrow x n =
  let positive =
    List.fold (List.init (Int.abs n) ~f:Fn.id) ~init:1. ~f:(fun acc _ -> narrow (acc *. x))
  in
  if n < 0 then narrow (1. /. positive) else positive

let run ?(when_ = true) ~prec ~name ~narrow () =
  Verdict.case name (fun () ->
      let cases = List.concat_map bases ~f:(fun x -> List.map exponents ~f:(fun n -> (x, n))) in
      let leg = Verdict.leg ~when_ ~on:backend_name () in
      let evidence =
        lazy
          (let len = List.length cases in
           let node = Ll_test.node_factory ~prec ~first_id:18100 ~dims:[| len |] () in
           let input = node "ipow_input" and output = node "ipow_output" in
           let body =
             List.foldi cases ~init:LL.Noop ~f:(fun i acc (_, n) ->
                 let value =
                   LL.Binop
                     ( ToPowOf,
                       (Ll_test.get input [| Ll_test.fixed i |], prec),
                       (Ll_test.c (Float.of_int n), prec) )
                 in
                 Ll_test.seq acc (Ll_test.set output [| Ll_test.fixed i |] value))
           in
           let o =
             Ll_test.optimize ~materialized:[ input ] ~requests:(Ll_test.stored output) ~name body
           in
           let input_values = Array.of_list_map cases ~f:(fun (x, _) -> narrow x) in
           let got =
             List.hd_exn
               (Ll_test.execute ~name o
                  ~seed:[ (input, input_values); (output, Ll_test.blank len) ]
                  ~read:[ output ])
           in
           got)
      in
      in_leg ~leg
        (name ^ ": integer powers match independent multiplication including exceptional values")
        (fun label ->
          let got = Lazy.force evidence in
          p_alli label cases ~f:(fun i (x, n) ->
              let want = oracle ~narrow (narrow x) n in
              let ok = bitwise got.(i) want in
              if not ok then
                Stdio.eprintf "(not part of the golden) %h^%d: got %h want %h\n" x n got.(i) want;
              ok));
      in_leg ~leg (name ^ ": known integers bypass floating pow") (fun label ->
          ignore (Lazy.force evidence);
          let src = Generated.read name in
          p label
            (String.is_substring src ~substring:"ocannl_powi_"
            && not (String.is_substring src ~substring:"powf("))))

let () = run ~prec:Ops.single ~name:"ipow_f32" ~narrow:f32 ()

let () =
  Verdict.case "constant rounding" (fun () ->
      let base = 0.5657068490982056 in
      let node = Ll_test.node_factory ~first_id:18500 ~dims:[| 4 |] () in
      let input = node "ipow_round_input" and output = node "ipow_round_output" in
      let power x n = LL.Binop (ToPowOf, (x, Ops.single), (Ll_test.c n, Ops.single)) in
      let constant = Ll_test.set output [| Ll_test.fixed 0 |] (power (Ll_test.c base) 3.) in
      p "constant integer powers remain at target precision through simplification"
        (match LL.simplify_llc [] constant with
        | LL.Set { llsc = LL.Binop (ToPowOf, (LL.Constant _, _), _); _ } -> true
        | _ -> false);
      let body =
        List.foldi [ 3.; -3. ] ~init:LL.Noop ~f:(fun i acc n ->
            Ll_test.seq acc
              (Ll_test.seq
                 (Ll_test.set output [| Ll_test.fixed (2 * i) |] (power (Ll_test.c base) n))
                 (Ll_test.set output
                    [| Ll_test.fixed ((2 * i) + 1) |]
                    (power (Ll_test.get input [| Ll_test.fixed 0 |]) n))))
      in
      let o =
        Ll_test.optimize ~materialized:[ input ] ~requests:(Ll_test.stored output)
          ~name:"ipow_round" body
      in
      let got =
        List.hd_exn
          (Ll_test.execute ~name:"ipow_round" o
             ~seed:[ (input, Array.create ~len:4 base); (output, Ll_test.blank 4) ]
             ~read:[ output ])
      in
      p_alli "constant and materialized integer powers share f32 multiplication rounding"
        [ 3.; -3. ] ~f:(fun i _ -> bitwise got.(2 * i) got.((2 * i) + 1));
      p "non-dyadic cubic rounds each target multiplication"
        (Int32.equal (Int32.bits_of_float got.(0)) 0x3e396287l))

let () =
  Verdict.case "simplified constant base" (fun () ->
      let before = !LL.optimize_integer_pow in
      Exn.protect
        ~finally:(fun () -> LL.optimize_integer_pow := before)
        ~f:(fun () ->
          LL.optimize_integer_pow := true;
          let base = 0.5657068490982056 in
          let node = Ll_test.node_factory ~first_id:18550 ~dims:[| 2 |] () in
          let input = node "ipow_wrap_input" and output = node "ipow_wrap_output" in
          let power x = LL.Binop (ToPowOf, (x, Ops.single), (Ll_test.c 3., Ops.single)) in
          let wrapped = LL.Unop (Identity, (Ll_test.c base, Ops.single)) in
          let constant =
            Ir.Fp_algebra.rewrite
              { LL.Fp_licence.exact with reassociate = true }
              (Ll_test.set output [| Ll_test.fixed 0 |] (power wrapped))
          in
          let materialized =
            Ll_test.set output
              [| Ll_test.fixed 1 |]
              (power (Ll_test.get input [| Ll_test.fixed 0 |]))
          in
          let o =
            Ll_test.optimize ~materialized:[ input ] ~requests:(Ll_test.stored output)
              ~name:"ipow_wrap"
              (Ll_test.seq constant materialized)
          in
          let got =
            List.hd_exn
              (Ll_test.execute ~name:"ipow_wrap" o
                 ~seed:[ (input, [| base; base |]); (output, [| 99.; 99. |]) ]
                 ~read:[ output ])
          in
          p "bases simplified to constants retain materialized target-precision rounding"
            (bitwise got.(0) got.(1) && Int32.equal (Int32.bits_of_float got.(0)) 0x3e396287l)))

let () =
  Verdict.case "runtime debug rendering" (fun () ->
      let before = Utils.settings.debug_log_from_routines in
      let log_level = Utils.settings.log_level in
      Exn.protect
        ~finally:(fun () ->
          Utils.settings.debug_log_from_routines <- before;
          Utils.set_log_level log_level)
        ~f:(fun () ->
          Utils.settings.debug_log_from_routines <- true;
          Utils.set_log_level 2;
          let node = Ll_test.node_factory ~first_id:18700 ~dims:[| 1 |] () in
          let input = node "ipow_debug_input" and output = node "ipow_debug_output" in
          let body =
            Ll_test.set output
              [| Ll_test.fixed 0 |]
              (LL.Binop
                 ( ToPowOf,
                   (Ll_test.get input [| Ll_test.fixed 0 |], Ops.single),
                   (Ll_test.c (-2.), Ops.single) ))
          in
          let o = Ll_test.optimize ~materialized:[ input; output ] ~name:"ipow_debug" body in
          ignore (Ll_test.link ~name:"ipow_debug" o);
          let src = Generated.read "ipow_debug" in
          p "runtime debug trace names the same integer-power helper as executed code"
            (List.length
               (String.substr_index_all src ~pattern:"ocannl_powi_f32(" ~may_overlap:false)
             >= 3
            && not (String.is_substring src ~substring:"powf("))))

let () =
  Verdict.case "reciprocal ordering" (fun () ->
      LL.optimize_integer_pow := true;
      let node = Ll_test.node_factory ~first_id:18600 ~dims:[| 2 |] () in
      let input = node "ipow_recip_input" and output = node "ipow_recip_output" in
      let body i =
        Ll_test.set output
          [| Ll_test.fixed i |]
          (LL.Binop
             ( ToPowOf,
               (Ll_test.get input [| Ll_test.fixed 0 |], Ops.single),
               (Ll_test.c (-2.), Ops.single) ))
      in
      let without_pow = LL.simplify_llc [] (body 0) in
      let with_pow =
        Ir.Fp_algebra.rewrite { LL.Fp_licence.exact with reassociate = true } (body 1)
      in
      p "negative powers retain reciprocal-after-positive-power ordering when unrolling is enabled"
        (match with_pow with LL.Set { llsc = LL.Binop (ToPowOf, _, _); _ } -> true | _ -> false);
      let o =
        Ll_test.optimize ~materialized:[ input ] ~requests:(Ll_test.stored output)
          ~name:"ipow_recip"
          (Ll_test.seq without_pow with_pow)
      in
      let got =
        List.hd_exn
          (Ll_test.execute ~name:"ipow_recip" o
             ~seed:[ (input, [| f32 1e20; f32 1e20 |]); (output, [| 99.; 99. |]) ]
             ~read:[ output ])
      in
      p
        "executed negative powers agree across simplifier configurations after positive-power \
         overflow"
        (bitwise got.(0) 0. && bitwise got.(1) got.(0));
      LL.optimize_integer_pow := false)

let () =
  run ~prec:Ops.half ~name:"ipow_f16"
    ~narrow:(fun x -> Ops.half_to_single (Ops.single_to_half (f32 x)))
    ()

let () =
  run ~when_:(Context.codegen_capabilities (Context.auto ())).supports_f64 ~prec:Ops.double
    ~name:"ipow_f64" ~narrow:Fn.id ()

(* Exponents outside every machine int range still retain parity and sign, without narrowing a
   host-double exponent to float. *)
let () =
  Verdict.case "large exponents" (fun () ->
      let cases = Integer_power_cases.large_exponents in
      let len = List.length cases in
      let node = Ll_test.node_factory ~first_id:18200 ~dims:[| len |] () in
      let input = node "ipow_large_input" and output = node "ipow_large_output" in
      let body =
        List.foldi cases ~init:LL.Noop ~f:(fun i acc (_, n, _) ->
            Ll_test.seq acc
              (Ll_test.set output
                 [| Ll_test.fixed i |]
                 (LL.Binop
                    ( ToPowOf,
                      (Ll_test.get input [| Ll_test.fixed i |], Ops.single),
                      (Ll_test.c n, Ops.single) ))))
      in
      let o =
        Ll_test.optimize ~materialized:[ input ] ~requests:(Ll_test.stored output)
          ~name:"ipow_large" body
      in
      let got =
        List.hd_exn
          (Ll_test.execute ~name:"ipow_large" o
             ~seed:
               [
                 (input, Array.of_list_map cases ~f:(fun (x, _, _) -> x));
                 (output, Ll_test.blank len);
               ]
             ~read:[ output ])
      in
      p_all "host interpretation accepts integral float exponents outside the machine-int range"
        cases ~f:(fun (x, n, want) -> bitwise (Ops.interpret_binop ToPowOf x n) want);
      p_alli "edge exponents preserve exact parity without integer overflow or float narrowing"
        cases ~f:(fun i (_, _, want) -> bitwise got.(i) want))

let () =
  Verdict.case "scoped base" (fun () ->
      LL.optimize_integer_pow := true;
      let node = Ll_test.node_factory ~first_id:18300 ~dims:[| 1 |] () in
      let input = node "ipow_once_input"
      and output = node "ipow_once_output"
      and local = node "ipow_local" in
      let id = LL.get_scope local in
      let index = [| Ll_test.fixed 0 |] in
      let base =
        LL.Local_scope
          {
            id;
            orig_indices = Ir.Indexing.Index_vec.of_array index;
            mint = LL.Inlined_computation;
            body =
              Ll_test.seq
                (LL.Set_local (id, Ll_test.get input index))
                (Ll_test.seq
                   (LL.Set_local (id, Ll_test.add (LL.Get_local id) (Ll_test.c 1.)))
                   (LL.Set_local (id, Ll_test.add (LL.Get_local id) (Ll_test.c 1.))));
          }
      in
      let body =
        Ll_test.set output index
          (LL.Binop (ToPowOf, (base, Ops.single), (Ll_test.c 2., Ops.single)))
      in
      p "integer-power simplification retains a scoped base without duplicating its body"
        (match Ir.Fp_algebra.rewrite { LL.Fp_licence.exact with reassociate = true } body with
        | LL.Set { llsc = LL.Binop (ToPowOf, (LL.Local_scope _, _), _); _ } -> true
        | _ -> false);
      let raw = Ll_test.set output index (Ll_test.add (Ll_test.get input index) (Ll_test.c 1.)) in
      let o =
        Ll_test.optimize_scoped ~materialized:[ input ]
          ~requests:(Ll_test.inlined local @ Ll_test.stored output)
          ~name:"ipow_once" ~raw
          (Ir.Fp_algebra.rewrite { LL.Fp_licence.exact with reassociate = true } body)
      in
      let got =
        List.hd_exn
          (Ll_test.execute ~name:"ipow_once" o
             ~seed:[ (input, [| 1. |]); (output, [| 99. |]) ]
             ~read:[ output ])
      in
      p "scoped integer-power base produces the correct executed value with unrolling enabled"
        (Float.equal got.(0) 9.);
      let src = Generated.read "ipow_once" in
      p "scoped integer-power base remains a single helper argument with unrolling enabled"
        (String.is_substring src ~substring:"ocannl_powi_f32("
        && List.length
             (String.substr_index_all
                (String.substr_replace_all src ~pattern:")[" ~with_:"[")
                ~pattern:"ipow_once_input[" ~may_overlap:false)
           = 1))

let () =
  Verdict.case "fractional exponent" (fun () ->
      LL.optimize_integer_pow := false;
      let node = Ll_test.node_factory ~first_id:18400 ~dims:[| 1 |] () in
      let input = node "ipow_fraction_input" and output = node "ipow_fraction_output" in
      let index = [| Ll_test.fixed 0 |] in
      let body =
        Ll_test.set output index
          (LL.Binop (ToPowOf, (Ll_test.get input index, Ops.single), (Ll_test.c 0.5, Ops.single)))
      in
      let o =
        Ll_test.optimize ~materialized:[ input ] ~requests:(Ll_test.stored output)
          ~name:"ipow_fraction" body
      in
      let got =
        List.hd_exn
          (Ll_test.execute ~name:"ipow_fraction" o
             ~seed:[ (input, [| 4. |]); (output, [| 99. |]) ]
             ~read:[ output ])
      in
      let src = Generated.read "ipow_fraction" in
      p "fractional exponents retain vendor floating pow and its positive-base result"
        (Float.(abs (got.(0) - 2.) < 1e-6)
        && (String.is_substring src ~substring:"pow(" || String.is_substring src ~substring:"powf(")
        && not (String.is_substring src ~substring:"ocannl_powi_")))
