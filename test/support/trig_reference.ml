open Base

(* Exact Payne–Hanek argument reduction + Taylor evaluation on [-pi/4, pi/4] (gh-ocannl-2614).

   Constants below are deliberately independent mathematical constants derived with Python's
   [decimal.Decimal] at 600-digit precision (Machin formula for [pi]) and pinned end-to-end by
   [test/operations/trig_reference_values.ml]: - [two_over_pi_hex]: [round((2 / pi) * 2^1200)] in
   hex (300 hex digits = 1200 fractional bits). The largest finite double has [|x| = m * 2^971] ([m
   < 2^53]), so [shift = 1200 - e >= 229]; even after the ~61-bit worst-case f64 cancellation (Ng
   1992, [0x1.6ac5b262ca1ffp+849]), >160 exact bits remain. - [pi_over_2_hex]: [round((pi / 2) *
   2^128)] in hex (1 integer hex digit + 32 fractional hex digits = 128 fractional bits). *)

let two_over_pi_bits = 1200

let two_over_pi_hex =
  "a2f9836e4e441529fc2757d1f534ddc0db6295993c439041fe5163abdebb"
  ^ "c561b7246e3a424dd2e006492eea09d1921cfe1deb1cb129a73ee88235f5"
  ^ "2ebb4484e99c7026b45f7e413991d639835339f49c845f8bbdf9283b1ff8"
  ^ "97ffde05980fef2f118b5a0a6d1f6d367ecf27cb09b74f463f669e5fea2d"
  ^ "7527bac7ebe5f17b3d0739f78a5292ea6bfb5fb11f8d5d0856033046fc7b"

let pi_over_2_bits = 128
let pi_over_2_hex = "1921fb54442d18469898cc51701b839a2"

let big_int_of_hex ~expected_digits s =
  let count = ref 0 in
  let acc = ref Big_int.zero_big_int in
  let sixteen = Big_int.big_int_of_int 16 in
  String.iter s ~f:(fun c ->
      let digit =
        match c with
        | '0' .. '9' -> Char.to_int c - Char.to_int '0'
        | 'a' .. 'f' -> 10 + Char.to_int c - Char.to_int 'a'
        | 'A' .. 'F' -> 10 + Char.to_int c - Char.to_int 'A'
        | _ ->
            invalid_arg (Printf.sprintf "Trig_reference: unexpected character %C in hex constant" c)
      in
      Int.incr count;
      acc := Big_int.add_int_big_int digit (Big_int.mult_big_int !acc sixteen));
  if !count <> expected_digits then
    invalid_arg
      (Printf.sprintf "Trig_reference: expected %d hex digits, got %d" expected_digits !count);
  !acc

let inv_pi_2 = big_int_of_hex ~expected_digits:(two_over_pi_bits / 4) two_over_pi_hex
let pi_over_2_int = big_int_of_hex ~expected_digits:(1 + (pi_over_2_bits / 4)) pi_over_2_hex
let four = Big_int.big_int_of_int 4

(* Convert [n * 2^(-shift)] to IEEE-754 double, retaining the top 62 significant bits before
   [Int64.to_float] (error < 0.51 f64 ulp). *)
let float_of_scaled_big_int n ~shift =
  let sign = Big_int.sign_big_int n in
  if sign = 0 then 0.0
  else
    let mag = Big_int.abs_big_int n in
    let bits = Big_int.num_bits_big_int mag in
    let v =
      if bits <= 62 then Float.ldexp (Int64.to_float (Big_int.int64_of_big_int mag)) (-shift)
      else
        let drop = bits - 62 in
        let top = Big_int.int64_of_big_int (Big_int.shift_right_big_int mag drop) in
        Float.ldexp (Int64.to_float top) (drop - shift)
    in
    if sign < 0 then -.v else v

(* 10-term Horner Taylor series on [-pi/4, pi/4]: truncation error < 2^-72 for sin, < 2^-68 for cos.
   Preserves subnormals for sin and never invokes host libm. *)
let horner x coeffs = List.fold coeffs ~init:0. ~f:(fun acc c -> c +. (x *. acc))

let sin_coeffs =
  [
    1. /. 51090942171709440000.;
    -1. /. 121645100408832000.;
    1. /. 355687428096000.;
    -1. /. 1307674368000.;
    1. /. 6227020800.;
    -1. /. 39916800.;
    1. /. 362880.;
    -1. /. 5040.;
    1. /. 120.;
    -1. /. 6.;
  ]

let cos_coeffs =
  [
    1. /. 2432902008176640000.;
    -1. /. 6402373705728000.;
    1. /. 20922789888000.;
    -1. /. 87178291200.;
    1. /. 479001600.;
    -1. /. 3628800.;
    1. /. 40320.;
    -1. /. 720.;
    1. /. 24.;
    -0.5;
  ]

let sin_small r =
  let r2 = r *. r in
  r +. (r *. (r2 *. horner r2 sin_coeffs))

let cos_small r =
  let r2 = r *. r in
  1. +. (r2 *. horner r2 cos_coeffs)

(* Largest IEEE-754 double <= pi/4. *)
let pi_over_4 = 0x1.921fb54442d18p-1

(* Reduce finite [ax > pi/4] into quadrant [q mod 4] and [r] in [[-pi/4, pi/4]]. *)
let reduce ax =
  let frac, exp = Float.frexp ax in
  let m = Int64.of_float (Float.ldexp frac 53) in
  let e = exp - 53 in
  let prod = Big_int.mult_big_int (Big_int.big_int_of_int64 m) inv_pi_2 in
  let shift = two_over_pi_bits - e in
  let half = Big_int.shift_left_big_int Big_int.unit_big_int (shift - 1) in
  let q = Big_int.shift_right_big_int (Big_int.add_big_int prod half) shift in
  let rem = Big_int.sub_big_int prod (Big_int.shift_left_big_int q shift) in
  let quad = Big_int.int_of_big_int (Big_int.mod_big_int q four) in
  let r_num = Big_int.mult_big_int rem pi_over_2_int in
  let r = float_of_scaled_big_int r_num ~shift:(shift + pi_over_2_bits) in
  (quad, r)

let sin x =
  if not (Float.is_finite x) then Float.nan
  else if Float.(x = 0.) then x
  else
    let ax = Float.abs x in
    if Float.(ax <= pi_over_4) then sin_small x
    else
      let quad, r = reduce ax in
      let sin_ax =
        match quad with
        | 0 -> sin_small r
        | 1 -> cos_small r
        | 2 -> -.sin_small r
        | 3 -> -.cos_small r
        | _ -> assert false
      in
      if Float.is_negative x then -.sin_ax else sin_ax

let cos x =
  if not (Float.is_finite x) then Float.nan
  else if Float.(x = 0.) then 1.0
  else
    let ax = Float.abs x in
    if Float.(ax <= pi_over_4) then cos_small ax
    else
      let quad, r = reduce ax in
      match quad with
      | 0 -> cos_small r
      | 1 -> -.sin_small r
      | 2 -> -.cos_small r
      | 3 -> sin_small r
      | _ -> assert false
