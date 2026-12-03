(* gh-ocannl-2614: pin [Builtins_cc]'s Payne-Hanek trig reduction ([ocannl_cc_sin], [ocannl_cc_cos],
   [ocannl_cc_sinf], [ocannl_cc_cosf]), executed cc f64 [Sin]/[Cos] kernels, and host
   constant-folded [Sin]/[Cos] ([Ops.interpret_unop] via [builtins.c]).

   Compiles [Builtins_cc.source] with [-DARRAYJIT_FORCE_TRIG_REDUCTION] so the exact MSVCRT
   mingw-w64 C reducer executes on Linux and macOS as well as native Windows, and checks on
   non-Windows hosts that [Ops.interpret_unop] for [Sin]/[Cos] remains bitwise identical to
   [Float.sin]/[Float.cos]. *)
let () = Unix.putenv "OCANNL_BACKEND" "cc"
let () = Unix.putenv "OCANNL_CC_BACKEND_FP_CONTRACT" "off"
let () = Unix.putenv "OCANNL_CC_BACKEND_FAST_MATH" "false"

open Base
open Ocannl.Operation.DSL_modules
open Verdict.Claims
module B = Context.Builtins_cc
module Cc = Context.Cc_backend
module LL = Ir.Low_level
module Ops = Ir.Ops

let spacing ~mant ~emin v =
  let e = snd (Float.frexp (Float.abs v)) - 1 in
  Float.ldexp 1.0 (Int.max e emin - mant)

let f64_ulp = spacing ~mant:52 ~emin:(-1022)
let f32_ulp = spacing ~mant:23 ~emin:(-126)
let f64_tol w = 2.0 *. f64_ulp w
let f32_tol w = 1.0 *. f32_ulp w
let f32 x = Int32.float_of_bits (Int32.bits_of_float x)

let same_bits a b =
  (Float.is_nan a && Float.is_nan b) || Int64.equal (Int64.bits_of_float a) (Int64.bits_of_float b)

let specials = [ -0.0; 0.0; Float.infinity; Float.neg_infinity; Float.nan ]

let pinned_f64 =
  [
    0x1p-149;
    -0x1p-140;
    0.5;
    -3.25;
    100.;
    0x1p22;
    0x1.e5p+23;
    0x1p30;
    0x1p62;
    0x1.2cp+90;
    0x1.2c4p+90;
    -0x1p100;
    0x1.fffffep+127;
    0x1.6ac5b262ca1ffp+849;
    0x1p1023;
    0x1.fffffffffffffp+1023;
  ]

let pinned_f32 =
  List.map ~f:f32
    [
      0x1p-149;
      -0x1p-149;
      0x1p-140;
      -0x1p-140;
      0x1p-126;
      0x1p-26;
      0x1p-20;
      -0x1p-12;
      0x1.ebp-6;
      0.5;
      -3.25;
      20.;
      43.75;
      50.;
      100.;
      0x1p22;
      0x1.921fb6p+22;
      0x1.921fb8p+22;
      0x1.e5p+23;
      0x1p30;
      0x1p62;
      0x1.2cp+90;
      0x1.2c4p+90;
      -0x1p100;
      0x1.fffffep+127;
    ]

let sweep_f64 =
  let mantissas = [ 1.0; 1.25; 0x1.921fb54442d18p+0; 0x1.fffffffffffffp+0 ] in
  List.concat_map (List.init 1024 ~f:Fn.id) ~f:(fun exp ->
      List.concat_map mantissas ~f:(fun m ->
          let x = Float.ldexp m exp in
          [ x; -.x ]))

let probe_c =
  {|
double probe_ocannl_cc_sin(double x) { return ocannl_cc_sin(x); }
double probe_ocannl_cc_cos(double x) { return ocannl_cc_cos(x); }
double probe_ocannl_cc_sinf(double x) { return (double)ocannl_cc_sinf((float)x); }
double probe_ocannl_cc_cosf(double x) { return (double)ocannl_cc_cosf((float)x); }
|}

let max_ulp ~ulp got want =
  Array.fold2_exn got want ~init:0.0 ~f:(fun acc g w -> Float.max acc (Float.abs (g -. w) /. ulp w))

let run_forced_c_probe () =
  let src = Stdlib.Filename.temp_file "ocannl_trig_probe_" ".c" in
  let dll =
    Stdlib.Filename.temp_file "ocannl_trig_probe_" (if Stdlib.Sys.win32 then ".dll" else ".so")
  in
  let log = Stdlib.Filename.temp_file "ocannl_trig_probe_" ".log" in
  let cleanup () =
    List.iter [ src; dll; log ] ~f:(fun p ->
        try Stdlib.Sys.remove p with Stdlib.Sys_error _ -> ())
  in
  Exn.protect ~finally:cleanup ~f:(fun () ->
      Stdio.Out_channel.with_file ~binary:true src ~f:(fun oc ->
          Stdio.Out_channel.output_string oc B.source;
          Stdio.Out_channel.output_string oc probe_c);
      let command =
        Printf.sprintf "%s -O2 -DARRAYJIT_FORCE_TRIG_REDUCTION %s -o %s %s -lm >%s 2>&1"
          (Cc.compiler_command ()) (Lazy.force Cc.kernel_link_flags) (Stdlib.Filename.quote dll)
          (Stdlib.Filename.quote src) (Stdlib.Filename.quote log)
      in
      let code = Stdlib.Sys.command command in
      if code <> 0 then (
        let text = Stdio.In_channel.read_all log in
        Stdio.eprintf "%s\n%!" text;
        failwith ("cannot compile forced trig probe: " ^ command));
      let lib = Dl.dlopen ~filename:dll ~flags:[ RTLD_NOW; RTLD_LOCAL ] in
      Exn.protect
        ~finally:(fun () -> Dl.dlclose ~handle:lib)
        ~f:(fun () ->
          let open Ctypes in
          let bind name = Foreign.foreign ~from:lib name (double @-> returning double) in
          let c_sin = bind "probe_ocannl_cc_sin" in
          let c_cos = bind "probe_ocannl_cc_cos" in
          let c_sinf = bind "probe_ocannl_cc_sinf" in
          let c_cosf = bind "probe_ocannl_cc_cosf" in
          p_all "forced C ocannl_cc_sin/cos/sinf/cosf preserve +-0 and return NaN on +-inf and NaN"
            specials ~f:(fun x ->
              let want_s = Trig_reference.sin x and want_c = Trig_reference.cos x in
              same_bits (c_sin x) want_s
              && same_bits (c_cos x) want_c
              && same_bits (c_sinf x) want_s
              && same_bits (c_cosf x) want_c);
          let pinned_got =
            Array.of_list (List.concat_map pinned_f64 ~f:(fun x -> [ c_sin x; c_cos x ]))
          in
          let pinned_want =
            Array.of_list
              (List.concat_map pinned_f64 ~f:(fun x ->
                   [ Trig_reference.sin x; Trig_reference.cos x ]))
          in
          p_close
            "forced C ocannl_cc_sin and ocannl_cc_cos match Trig_reference within 2 f64 ulps on \
             pinned inputs"
            pinned_got pinned_want ~tol:f64_tol;
          Stdio.eprintf "(not part of the golden) forced C pinned max f64 ulps: %g\n"
            (max_ulp ~ulp:f64_ulp pinned_got pinned_want);
          let sweep_got =
            Array.of_list (List.concat_map sweep_f64 ~f:(fun x -> [ c_sin x; c_cos x ]))
          in
          let sweep_want =
            Array.of_list
              (List.concat_map sweep_f64 ~f:(fun x ->
                   [ Trig_reference.sin x; Trig_reference.cos x ]))
          in
          p_close
            "forced C ocannl_cc_sin and ocannl_cc_cos match Trig_reference within 2 f64 ulps \
             across all f64 exponents 0..1023"
            sweep_got sweep_want ~tol:f64_tol;
          Stdio.eprintf "(not part of the golden) forced C sweep max f64 ulps: %g\n"
            (max_ulp ~ulp:f64_ulp sweep_got sweep_want);
          let f32_got =
            Array.of_list (List.concat_map pinned_f32 ~f:(fun x -> [ c_sinf x; c_cosf x ]))
          in
          let f32_want =
            Array.of_list
              (List.concat_map pinned_f32 ~f:(fun x ->
                   [ Trig_reference.sin x; Trig_reference.cos x ]))
          in
          p_close
            "forced C ocannl_cc_sinf and ocannl_cc_cosf match Trig_reference within 1 f32 ulp on \
             pinned f32 inputs"
            f32_got f32_want ~tol:f32_tol;
          Stdio.eprintf "(not part of the golden) forced C f32 max ulps: %g\n"
            (max_ulp ~ulp:f32_ulp f32_got f32_want)))

let run_cc_f64_kernel () =
  let inputs = specials @ pinned_f64 in
  let n = List.length inputs in
  let name = "cc_trig_f64" in
  let node = Ll_test.node_factory ~prec:Ops.double ~first_id:24000 ~dims:[| n |] () in
  let inp = node (name ^ "_in") and out = node ~dims:[| 2 * n |] (name ^ "_out") in
  List.iter [ inp; out ] ~f:Ll_test.materialize;
  let body =
    List.foldi [ Ops.Sin; Ops.Cos ] ~init:LL.Noop ~f:(fun k acc op ->
        List.foldi inputs ~init:acc ~f:(fun i acc _ ->
            Ll_test.seq acc
              (Ll_test.set out
                 [| Ll_test.fixed ((k * n) + i) |]
                 (LL.Unop (op, (Ll_test.get inp [| Ll_test.fixed i |], Ops.double))))))
  in
  let o = Ll_test.optimize ~name body in
  let got =
    List.hd_exn
      (Ll_test.execute ~name o
         ~seed:[ (inp, Array.of_list inputs); (out, Ll_test.blank (2 * n)) ]
         ~read:[ out ])
  in
  let n_spec = List.length specials in
  p_all "executed cc f64 sin and cos preserve +-0 and return NaN on +-inf and NaN"
    (List.mapi specials ~f:(fun i x -> (i, x)))
    ~f:(fun (i, x) ->
      same_bits got.(i) (Trig_reference.sin x) && same_bits got.(n + i) (Trig_reference.cos x));
  let fin_got =
    Array.of_list
      (List.concat_mapi pinned_f64 ~f:(fun i _ -> [ got.(n_spec + i); got.(n + n_spec + i) ]))
  in
  let fin_want =
    Array.of_list
      (List.concat_map pinned_f64 ~f:(fun x -> [ Trig_reference.sin x; Trig_reference.cos x ]))
  in
  p_close
    "executed cc f64 sin and cos match Trig_reference within 2 f64 ulps on finite inputs up to \
     2^1023"
    fin_got fin_want ~tol:f64_tol

let run_folded ~name ~prec ~first_id ~tol ~label inputs =
  let pairs = List.concat_map inputs ~f:(fun x -> [ (Ops.Sin, x); (Ops.Cos, x) ]) in
  let n = List.length pairs in
  let out = Ll_test.node_factory ~prec ~first_id ~dims:[| n |] () (name ^ "_out") in
  Ll_test.materialize out;
  let body =
    List.foldi pairs ~init:LL.Noop ~f:(fun j acc (op, x) ->
        Ll_test.seq acc
          (Ll_test.set out [| Ll_test.fixed j |] (LL.Unop (op, (LL.Constant x, prec)))))
  in
  let o = Ll_test.optimize ~name body in
  let got = List.hd_exn (Ll_test.execute ~name o ~seed:[ (out, Ll_test.blank n) ] ~read:[ out ]) in
  let want =
    Array.of_list
      (List.map pairs ~f:(fun (op, x) ->
           match op with
           | Ops.Sin -> Trig_reference.sin x
           | Ops.Cos -> Trig_reference.cos x
           | _ -> assert false))
  in
  p_close label got want ~tol

let () =
  Verdict.case "forced C Payne-Hanek trig probe" run_forced_c_probe;
  Verdict.case "executed cc f64 sin/cos kernel" run_cc_f64_kernel;
  Verdict.case "host constant-folded sin/cos" (fun () ->
      run_folded ~name:"cc_trig_fold_f32" ~prec:Ops.single ~first_id:24100 ~tol:f32_tol
        ~label:
          "host constant-folded f32 sin and cos match Trig_reference within 1 f32 ulp on huge \
           inputs"
        pinned_f32;
      run_folded ~name:"cc_trig_fold_f64" ~prec:Ops.double ~first_id:24200 ~tol:f64_tol
        ~label:
          "host constant-folded f64 sin and cos match Trig_reference within 2 f64 ulps on huge \
           inputs"
        pinned_f64);
  Verdict.case "non-Windows Ops.interpret_unop bit-identity" (fun () ->
      let posix_leg =
        Verdict.leg ~aggregation:`Environment ~when_:(not Stdlib.Sys.win32)
          ~on:"native Windows (mingw-w64 libm)" ()
      in
      let sample =
        specials @ pinned_f64
        @ List.concat_map
            (List.init 64 ~f:(fun k -> k * 16))
            ~f:(fun exp ->
              let a = Float.ldexp 1.25 exp and b = Float.ldexp 0x1.921fb54442d18p+0 exp in
              [ a; -.a; b; -.b ])
      in
      in_leg ~leg:posix_leg
        "on non-Windows, Ops.interpret_unop Sin and Cos are bitwise identical to Float.sin and \
         Float.cos" (fun label ->
          p_all label sample ~f:(fun x ->
              same_bits (Ops.interpret_unop Ops.Sin x) (Float.sin x)
              && same_bits (Ops.interpret_unop Ops.Cos x) (Float.cos x))))
