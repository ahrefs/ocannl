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
let specials = Trig_reference_cases.specials
let pinned_finite = Trig_reference_cases.pinned_f64
let sweep_inputs = Trig_reference_cases.sweep_f64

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
