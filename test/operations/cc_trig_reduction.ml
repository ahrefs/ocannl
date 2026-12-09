(* gh-ocannl-2614, gh-ocannl-2617, gh-ocannl-2620: pin [Builtins_cc]'s Payne-Hanek trig reduction
   ([ocannl_cc_sin], [ocannl_cc_cos], [ocannl_cc_sinf], [ocannl_cc_cosf]), executed cc f64
   [Sin]/[Cos] kernels, host constant-folded [Sin]/[Cos], and direct [Ops.interpret_unop]
   ([builtins.c]).

   On every OS, compiles [Builtins_cc.source] with [-DARRAYJIT_FORCE_TRIG_REDUCTION] so OCANNL's
   exact C Payne-Hanek reducer is held to 2 f64 ulps / 1 f32 ulp against [Trig_reference]. Executed
   cc f64 [Sin]/[Cos] are held everywhere to emitting runtime trig calls, special-value
   bit-identity, and agreement with host [Ops.interpret_unop]; host constant-folded f32/f64
   [Sin]/[Cos] are held everywhere to emitting no runtime trig call ([Test_utils.Generated]) and
   bit-identity with [Ops.interpret_unop]; direct [Ops.interpret_unop] is held everywhere to
   special-value bit-identity, and deviations from [Trig_reference] are logged on stderr.

   Where the unforced build routes executed cc and host folding through OCANNL's reducer
   ([Sys.win32] with [defined(__MINGW32__) && !defined(_UCRT)]), executed cc f64, host-folded
   f32/f64, and direct [Ops.interpret_unop] (over pinned inputs and all f64 exponents [0..1023]) are
   additionally held to 2 f64 ulps / 1 f32 ulp against [Trig_reference]. On other toolchains they
   delegate to host libm by design (Linux glibc 2.43's [cos(0x1.6ac5b262ca1ffp+849)] is 7.96 f64
   ulps off). On non-Windows hosts, [Ops.interpret_unop] for [Sin]/[Cos] is held bitwise identical
   to [Float.sin]/[Float.cos] over specials, pinned inputs, and the [0..1023] sweep. *)
let () = Unix.putenv "OCANNL_BACKEND" "cc"
let () = Unix.putenv "OCANNL_CC_BACKEND_FP_CONTRACT" "off"
let () = Unix.putenv "OCANNL_CC_BACKEND_FAST_MATH" "false"

open Base
open Ocannl.Operation.DSL_modules
open Verdict.Claims
module B = Context.Builtins_cc
module Cc = Context.Cc_backend
module Generated = Test_utils.Generated
module LL = Ir.Low_level
module Ops = Ir.Ops

let () = Utils.settings.output_debug_files_in_build_directory <- true
let () = Generated.init ~backend_name:"cc"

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

let specials = List.map Trig_reference_cases.specials ~f:(fun (x, _, _) -> x)
let pinned_f64 = List.map Trig_reference_cases.pinned_f64 ~f:(fun (x, _, _) -> x)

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

let sweep_f64 = Trig_reference_cases.sweep_f64

let pinned_f64_ref =
  Array.of_list
    (List.concat_map pinned_f64 ~f:(fun x -> [ Trig_reference.sin x; Trig_reference.cos x ]))

let sweep_f64_ref =
  Array.of_list
    (List.concat_map sweep_f64 ~f:(fun x -> [ Trig_reference.sin x; Trig_reference.cos x ]))

let probe_c =
  {|
double probe_ocannl_cc_sin(double x) { return ocannl_cc_sin(x); }
double probe_ocannl_cc_cos(double x) { return ocannl_cc_cos(x); }
double probe_ocannl_cc_sinf(double x) { return (double)ocannl_cc_sinf((float)x); }
double probe_ocannl_cc_cosf(double x) { return (double)ocannl_cc_cosf((float)x); }
|}

let max_ulp ~ulp got want =
  Array.fold2_exn got want ~init:0.0 ~f:(fun acc g w -> Float.max acc (Float.abs (g -. w) /. ulp w))

let report_ref_deviation ~tag ~ulp ~bound ~inputs got want =
  Stdio.eprintf "(not part of the golden) %s vs Trig_reference max ulps: %g\n" tag
    (max_ulp ~ulp got want);
  List.iteri inputs ~f:(fun i x ->
      List.iter
        [ ("sin", 0); ("cos", 1) ]
        ~f:(fun (op_name, k) ->
          let idx = (2 * i) + k in
          let g = got.(idx) and w = want.(idx) in
          let err = Float.abs (g -. w) /. ulp w in
          if Float.(err > bound) then
            Stdio.eprintf "(not part of the golden) %s %s(%h) = %h, Trig_reference %h (%g ulps)\n"
              tag op_name x g w err))

let report_sweep_ref_deviation ~tag ~ulp ~bound ~inputs got want =
  let worst_err = ref (-1.0) and worst = ref None in
  List.iteri inputs ~f:(fun i x ->
      List.iter
        [ ("sin", 0); ("cos", 1) ]
        ~f:(fun (op_name, k) ->
          let idx = (2 * i) + k in
          let g = got.(idx) and w = want.(idx) in
          let err = Float.abs (g -. w) /. ulp w in
          if Float.(err > !worst_err) then (
            worst_err := err;
            worst := Some (op_name, x, g, w))));
  Stdio.eprintf "(not part of the golden) %s vs Trig_reference max ulps: %g\n" tag !worst_err;
  Option.iter !worst ~f:(fun (op_name, x, g, w) ->
      if Float.(!worst_err > bound) then
        Stdio.eprintf
          "(not part of the golden) %s worst: %s(%h) = %h, Trig_reference %h (%g ulps)\n" tag
          op_name x g w !worst_err)

(* True when this build's unforced cc kernels and host folding run [Builtins_cc]'s Payne-Hanek
   reducer rather than delegating to host libm: [Cc_backend] emits [ocannl_cc_*] under [Sys.win32],
   and [Builtins_cc] enables the reducer under [defined(__MINGW32__) && !defined(_UCRT)]. Including
   [<math.h>] pulls in mingw-w64's [_mingw.h], which is what defines [_UCRT] on UCRT toolchains.
   Assumes the host OCaml C compiler that compiled [builtins.c] targets the same Windows CRT as
   [Cc.compiler_command ()] (both MSVCRT mingw-w64 or both UCRT, as on standard opam switches). *)
let cc_uses_msvcrt_trig_reducer =
  if not Stdlib.Sys.win32 then false
  else
    let src = Stdlib.Filename.temp_file "ocannl_trig_guard_" ".c" in
    let out = Stdlib.Filename.temp_file "ocannl_trig_guard_" ".i" in
    let err = Stdlib.Filename.temp_file "ocannl_trig_guard_" ".err" in
    let cleanup () =
      List.iter [ src; out; err ] ~f:(fun p ->
          try Stdlib.Sys.remove p with Stdlib.Sys_error _ -> ())
    in
    Exn.protect ~finally:cleanup ~f:(fun () ->
        Stdio.Out_channel.with_file ~binary:true src ~f:(fun oc ->
            Stdio.Out_channel.output_string oc
              "#include <math.h>\n\
               #if defined(__MINGW32__) && !defined(_UCRT)\n\
               TRIG_REDUCER_MSVCRT_MINGW_ACTIVE\n\
               #endif\n");
        let command =
          Printf.sprintf "%s -E %s >%s 2>%s" (Cc.compiler_command ()) (Stdlib.Filename.quote src)
            (Stdlib.Filename.quote out) (Stdlib.Filename.quote err)
        in
        let code = Stdlib.Sys.command command in
        if code <> 0 then (
          let text = Stdio.In_channel.read_all err in
          Stdio.eprintf "%s\n%!" text;
          failwith ("cannot probe trig reduction guard: " ^ command));
        let preprocessed = Stdio.In_channel.read_all out in
        String.is_substring preprocessed ~substring:"TRIG_REDUCER_MSVCRT_MINGW_ACTIVE")

(* Every declared fleet-sweep box is POSIX (macOS or Linux), where unforced cc and host folding
   delegate to host libm by design. The MSVCRT mingw-w64 reducer execution is owned by the daily
   scheduled Windows CI job (gh-ocannl-2525, gh-ocannl-2620). *)
let msvcrt_reducer_leg =
  Verdict.leg
    ~aggregation:
      (`Outside_sweep
         (Verdict.Ci_job
            {
              workflow = "ci.yml";
              job = "run";
              os = "windows-latest";
              target = "runtest";
              alias = "test/operations/runtest-cc_trig_reduction";
            }))
    ~when_:cc_uses_msvcrt_trig_reducer ~on:"host libm (non-MSVCRT-mingw toolchain)" ()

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
          p_close
            "forced C ocannl_cc_sin and ocannl_cc_cos match Trig_reference within 2 f64 ulps on \
             pinned inputs"
            pinned_got pinned_f64_ref ~tol:f64_tol;
          Stdio.eprintf "(not part of the golden) forced C pinned max f64 ulps: %g\n"
            (max_ulp ~ulp:f64_ulp pinned_got pinned_f64_ref);
          let sweep_got =
            Array.of_list (List.concat_map sweep_f64 ~f:(fun x -> [ c_sin x; c_cos x ]))
          in
          p_close
            "forced C ocannl_cc_sin and ocannl_cc_cos match Trig_reference within 2 f64 ulps \
             across all f64 exponents 0..1023"
            sweep_got sweep_f64_ref ~tol:f64_tol;
          Stdio.eprintf "(not part of the golden) forced C sweep max f64 ulps: %g\n"
            (max_ulp ~ulp:f64_ulp sweep_got sweep_f64_ref);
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
  let main = Generated.main_logic (Generated.read name) in
  p "executed cc f64 kernel emits runtime sin and cos calls"
    (if Stdlib.Sys.win32 then
       String.is_substring main ~substring:"ocannl_cc_sin("
       && String.is_substring main ~substring:"ocannl_cc_cos("
     else String.is_substring main ~substring:"sin(" && String.is_substring main ~substring:"cos(");
  let n_spec = List.length specials in
  p_all "executed cc f64 sin and cos preserve +-0 and return NaN on +-inf and NaN"
    (List.mapi specials ~f:(fun i x -> (i, x)))
    ~f:(fun (i, x) ->
      same_bits got.(i) (Trig_reference.sin x) && same_bits got.(n + i) (Trig_reference.cos x));
  let fin_got =
    Array.of_list
      (List.concat_mapi pinned_f64 ~f:(fun i _ -> [ got.(n_spec + i); got.(n + n_spec + i) ]))
  in
  let fin_host_op =
    Array.of_list
      (List.concat_map pinned_f64 ~f:(fun x ->
           [ Ops.interpret_unop Ops.Sin x; Ops.interpret_unop Ops.Cos x ]))
  in
  (* 1-ulp bound rather than bit-identity: [builtins.c] (behind [Ops.interpret_unop]) is built with
     OCaml/Dune's default C flags rather than the kernel's [-ffp-contract=off] and target SIMD
     flags, so compiler or contraction differences can shift the last bit. *)
  p_close
    "executed cc f64 sin and cos agree with host Ops.interpret_unop within 1 f64 ulp on finite \
     inputs up to 2^1023"
    fin_got fin_host_op ~tol:f64_ulp;
  Stdio.eprintf
    "(not part of the golden) executed cc f64 vs host Ops.interpret_unop max f64 ulps: %g\n"
    (max_ulp ~ulp:f64_ulp fin_got fin_host_op);
  report_ref_deviation ~tag:"executed cc f64" ~ulp:f64_ulp ~bound:2.0 ~inputs:pinned_f64 fin_got
    pinned_f64_ref;
  in_leg ~leg:msvcrt_reducer_leg
    "executed cc f64 sin and cos match Trig_reference within 2 f64 ulps on finite inputs up to \
     2^1023" (fun label -> p_close label fin_got pinned_f64_ref ~tol:f64_tol)

let eval_folded ~name ~prec ~first_id ~narrow inputs =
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
  let main = Generated.main_logic (Generated.read name) in
  let has_runtime_trig_call =
    String.is_substring main ~substring:"sin("
    || String.is_substring main ~substring:"cos("
    || String.is_substring main ~substring:"sinf("
    || String.is_substring main ~substring:"cosf("
    || String.is_substring main ~substring:"ocannl_cc_sin("
    || String.is_substring main ~substring:"ocannl_cc_cos("
    || String.is_substring main ~substring:"ocannl_cc_sinf("
    || String.is_substring main ~substring:"ocannl_cc_cosf("
  in
  let op_want =
    Array.of_list (List.map pairs ~f:(fun (op, x) -> narrow (Ops.interpret_unop op x)))
  in
  let ref_want =
    Array.of_list
      (List.map pairs ~f:(fun (op, x) ->
           match op with
           | Ops.Sin -> Trig_reference.sin x
           | Ops.Cos -> Trig_reference.cos x
           | _ -> assert false))
  in
  (got, op_want, ref_want, not has_runtime_trig_call)

let () =
  Stdio.eprintf "(not part of the golden) cc trig implementation: %s\n"
    (if cc_uses_msvcrt_trig_reducer then "OCANNL Payne-Hanek reducer (MSVCRT mingw-w64)"
     else "host libm");
  Verdict.case "forced C Payne-Hanek trig probe" run_forced_c_probe;
  Verdict.case "executed cc f64 sin/cos kernel" run_cc_f64_kernel;
  Verdict.case "host constant-folded sin/cos" (fun () ->
      let f32_got, f32_op, f32_ref, f32_no_trig =
        eval_folded ~name:"cc_trig_fold_f32" ~prec:Ops.single ~first_id:24100 ~narrow:f32 pinned_f32
      in
      p "host constant-folded f32 kernel emits no runtime sin/cos call" f32_no_trig;
      p_all2 "host constant-folded f32 sin and cos match f32(Ops.interpret_unop) on huge inputs"
        f32_got f32_op ~f:same_bits;
      report_ref_deviation ~tag:"host constant-folded f32" ~ulp:f32_ulp ~bound:1.0
        ~inputs:pinned_f32 f32_got f32_ref;
      in_leg ~leg:msvcrt_reducer_leg
        "host constant-folded f32 sin and cos match Trig_reference within 1 f32 ulp on huge inputs"
        (fun label -> p_close label f32_got f32_ref ~tol:f32_tol);
      let f64_got, f64_op, f64_ref, f64_no_trig =
        eval_folded ~name:"cc_trig_fold_f64" ~prec:Ops.double ~first_id:24200 ~narrow:Fn.id
          pinned_f64
      in
      p "host constant-folded f64 kernel emits no runtime sin/cos call" f64_no_trig;
      p_all2 "host constant-folded f64 sin and cos match Ops.interpret_unop on huge inputs" f64_got
        f64_op ~f:same_bits;
      report_ref_deviation ~tag:"host constant-folded f64" ~ulp:f64_ulp ~bound:2.0
        ~inputs:pinned_f64 f64_got f64_ref;
      in_leg ~leg:msvcrt_reducer_leg
        "host constant-folded f64 sin and cos match Trig_reference within 2 f64 ulps on huge inputs"
        (fun label -> p_close label f64_got f64_ref ~tol:f64_tol));
  Verdict.case "direct Ops.interpret_unop sin/cos" (fun () ->
      p_all "Ops.interpret_unop Sin and Cos preserve +-0 and return NaN on +-inf and NaN" specials
        ~f:(fun x ->
          same_bits (Ops.interpret_unop Ops.Sin x) (Trig_reference.sin x)
          && same_bits (Ops.interpret_unop Ops.Cos x) (Trig_reference.cos x));
      let pinned_op =
        Array.of_list
          (List.concat_map pinned_f64 ~f:(fun x ->
               [ Ops.interpret_unop Ops.Sin x; Ops.interpret_unop Ops.Cos x ]))
      in
      let sweep_op =
        Array.of_list
          (List.concat_map sweep_f64 ~f:(fun x ->
               [ Ops.interpret_unop Ops.Sin x; Ops.interpret_unop Ops.Cos x ]))
      in
      report_ref_deviation ~tag:"Ops.interpret_unop pinned f64" ~ulp:f64_ulp ~bound:2.0
        ~inputs:pinned_f64 pinned_op pinned_f64_ref;
      report_sweep_ref_deviation ~tag:"Ops.interpret_unop sweep f64" ~ulp:f64_ulp ~bound:2.0
        ~inputs:sweep_f64 sweep_op sweep_f64_ref;
      in_leg ~leg:msvcrt_reducer_leg
        "Ops.interpret_unop Sin and Cos match Trig_reference within 2 f64 ulps on pinned inputs"
        (fun label -> p_close label pinned_op pinned_f64_ref ~tol:f64_tol);
      in_leg ~leg:msvcrt_reducer_leg
        "Ops.interpret_unop Sin and Cos match Trig_reference within 2 f64 ulps across all f64 \
         exponents 0..1023" (fun label -> p_close label sweep_op sweep_f64_ref ~tol:f64_tol);
      let posix_leg =
        Verdict.leg ~aggregation:`Environment ~when_:(not Stdlib.Sys.win32)
          ~on:"native Windows (mingw-w64 libm)" ()
      in
      let sample = specials @ pinned_f64 @ sweep_f64 in
      in_leg ~leg:posix_leg
        "on non-Windows, Ops.interpret_unop Sin and Cos are bitwise identical to Float.sin and \
         Float.cos" (fun label ->
          p_all label sample ~f:(fun x ->
              same_bits (Ops.interpret_unop Ops.Sin x) (Float.sin x)
              && same_bits (Ops.interpret_unop Ops.Cos x) (Float.cos x))))
