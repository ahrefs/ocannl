(* Pins [Trig_reference.sin] and [Trig_reference.cos] (gh-ocannl-2614): 1. Exact special-value
   behaviour on [+-0.], [+-inf], and [NaN]. 2. Agreement within 2 f64 ulps against independently
   derived 600-digit Python [Decimal] hex-float literals on every OS, covering subnormals,
   medium-large inputs, [unary_math_special_values]'s huge f32/bf16 arguments, Ng's 1992 worst-case
   double cancellation ([0x1.6ac5b262ca1ffp+849]), and f64 extremes up to [0x1.fffffffffffffp+1023].
   3. On non-Windows hosts, agreement within 2 f64 ulps against host [Float.sin]/[Float.cos] across
   every IEEE-754 double binary exponent [0..1023] with multiple mantissas and both signs,
   exercising every limb of the 1200-bit [2/pi] table.

   Also logs any pinned finite input where host [Float.sin]/[Float.cos] departs by >2 f64 ulps to
   stderr (silent on POSIX, diagnostic on native Windows mingw-w64). *)

open Base
open Verdict.Claims

let f64_ulp v =
  let e = snd (Float.frexp (Float.abs v)) - 1 in
  Float.ldexp 1.0 (Int.max e (-1022) - 52)

let ulp_err ~want got = Float.abs (got -. want) /. f64_ulp want

(* Error budget: [float_of_scaled_big_int] rounds [r] to within 0.51 f64 ulps; evaluating the
   10-term Horner polynomial on [r] in [[-pi/4, pi/4]] adds at most 1 f64 ulp, so the combined error
   stays within 2 f64 ulps. *)
let ulp_bound = 2.0
let ulp_tol w = ulp_bound *. f64_ulp w

let specials : (float * float * float) list =
  [
    (-0.0, -0.0, 1.0);
    (0.0, 0.0, 1.0);
    (Float.infinity, Float.nan, Float.nan);
    (Float.neg_infinity, Float.nan, Float.nan);
    (Float.nan, Float.nan, Float.nan);
  ]

(* Independently computed with Python [decimal.Decimal] at 600-digit precision (Machin formula for
   [pi]) and cross-checked against macOS/glibc libm. Each row is [(x, sin x, cos x)]. *)
let pinned_finite : (float * float * float) list =
  [
    (0x1p-149, 0x1.0000000000000p-149, 0x1.0000000000000p+0);
    (-0x1p-140, -0x1.0000000000000p-140, 0x1.0000000000000p+0);
    (0.5, 0x1.eaee8744b05f0p-2, 0x1.c1528065b7d50p-1);
    (-3.25, 0x1.bb2ad2464a48cp-4, -0x1.fcfe909d7f7f8p-1);
    (100., -0x1.03425b78c4db8p-1, 0x1.b981dbf665fdfp-1);
    (0x1p22, 0x1.f34428f9492a2p-1, 0x1.c5e944c25ddfcp-3);
    (0x1.e5p+23, -0x1.ffffffebcc68fp-1, -0x1.1fa7b2c4ead13p-14);
    (0x1p30, -0x1.3c12353728cafp-1, 0x1.92cb46a920144p-1);
    (0x1p62, -0x1.67e57355f0147p-1, -0x1.6c2b1f820c708p-1);
    (0x1.2cp+90, -0x1.06be1572ac4edp-1, 0x1.b77178e75af49p-1);
    (0x1.2c4p+90, -0x1.fffffffefff94p-1, -0x1.0003613122e60p-16);
    (-0x1p100, 0x1.be8ed97ac1f59p-1, 0x1.f4eb3ff66e36dp-2);
    (0x1.fffffep+127, -0x1.0b33665089575p-1, 0x1.b4bf2c79bdfcep-1);
    (0x1.6ac5b262ca1ffp+849, 0x1.0000000000000p+0, -0x1.14ae72e6ba22fp-61);
    (0x1p1023, 0x1.205248cbdb760p-1, -0x1.a719f26c232bfp-1);
    (0x1.fffffffffffffp+1023, 0x1.452fc98b34e97p-8, -0x1.fffe62ecfab75p-1);
  ]

let sweep_inputs =
  let mantissas = [ 1.0; 1.25; 0x1.921fb54442d18p+0; 0x1.fffffffffffffp+0 ] in
  List.concat_map (List.init 1024 ~f:Fn.id) ~f:(fun exp ->
      List.concat_map mantissas ~f:(fun m ->
          let x = Float.ldexp m exp in
          [ x; -.x ]))

let exact_special ~want got =
  if Float.is_nan want then Float.is_nan got
  else Int64.equal (Int64.bits_of_float got) (Int64.bits_of_float want)

let max_ulp_over got want =
  Array.fold2_exn got want ~init:0.0 ~f:(fun acc g w -> Float.max acc (ulp_err ~want:w g))

let () =
  Verdict.case "trig reference values" (fun () ->
      p_all "Trig_reference.sin and cos preserve signed zero and return NaN on +-inf and NaN"
        specials ~f:(fun (x, want_s, want_c) ->
          let got_s = Trig_reference.sin x and got_c = Trig_reference.cos x in
          let ok_s = exact_special ~want:want_s got_s in
          let ok_c = exact_special ~want:want_c got_c in
          if not ok_s then
            Stdio.eprintf "(not part of the golden) Trig_reference.sin(%h) = %h, want %h\n" x got_s
              want_s;
          if not ok_c then
            Stdio.eprintf "(not part of the golden) Trig_reference.cos(%h) = %h, want %h\n" x got_c
              want_c;
          ok_s && ok_c);
      let pinned_got =
        Array.of_list
          (List.concat_map pinned_finite ~f:(fun (x, _, _) ->
               [ Trig_reference.sin x; Trig_reference.cos x ]))
      in
      let pinned_want =
        Array.of_list
          (List.concat_map pinned_finite ~f:(fun (_, want_s, want_c) -> [ want_s; want_c ]))
      in
      p_close
        "Trig_reference.sin and cos match 600-digit pinned finite f64 values within 2 f64 ulps"
        pinned_got pinned_want ~tol:ulp_tol;
      Stdio.eprintf "(not part of the golden) pinned max f64 ulps: %g\n"
        (max_ulp_over pinned_got pinned_want);
      (* Diagnostic only: log host libm departures on pinned finite inputs (Windows reading). *)
      List.iter pinned_finite ~f:(fun (x, _, _) ->
          let ref_s = Trig_reference.sin x and ref_c = Trig_reference.cos x in
          let host_s = Float.sin x and host_c = Float.cos x in
          if Float.(ulp_err ~want:ref_s host_s > ulp_bound) then
            Stdio.eprintf
              "(not part of the golden) host libm sin(%h) = %h, reduced %h (%g f64 ulps)\n" x host_s
              ref_s (ulp_err ~want:ref_s host_s);
          if Float.(ulp_err ~want:ref_c host_c > ulp_bound) then
            Stdio.eprintf
              "(not part of the golden) host libm cos(%h) = %h, reduced %h (%g f64 ulps)\n" x host_c
              ref_c (ulp_err ~want:ref_c host_c));
      let posix_leg =
        Verdict.leg ~aggregation:`Environment ~when_:(not Stdlib.Sys.win32)
          ~on:"native Windows (mingw-w64 libm)" ()
      in
      in_leg ~leg:posix_leg
        "Trig_reference.sin and cos agree with POSIX host libm within 2 f64 ulps across all f64 \
         exponents 0..1023" (fun label ->
          let sweep_got =
            Array.of_list
              (List.concat_map sweep_inputs ~f:(fun x ->
                   [ Trig_reference.sin x; Trig_reference.cos x ]))
          in
          let sweep_host =
            Array.of_list (List.concat_map sweep_inputs ~f:(fun x -> [ Float.sin x; Float.cos x ]))
          in
          p_close label sweep_got sweep_host ~tol:ulp_tol;
          Stdio.eprintf "(not part of the golden) exponent sweep max f64 ulps: %g\n"
            (max_ulp_over sweep_got sweep_host)))
