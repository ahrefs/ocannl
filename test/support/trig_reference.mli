(** Host-independent double-precision [sin] and [cos] references (gh-ocannl-2614).

    Native Windows (mingw-w64 / msvcrt) [Float.sin]/[Float.cos] lose argument reduction at huge
    inputs (x87 [fsin]-style ~66-bit pi), making host libm unsuitable as an oracle for GPU or
    cross-backend trig accuracy tests. This module performs exact Payne–Hanek reduction over the
    full finite IEEE-754 double exponent range (using [Big_int] with 1200 fractional bits of [2/pi]
    and 128 fractional bits of [pi/2]) and evaluates the reduced angle on [[-pi/4, pi/4]] via a
    10-term Horner Taylor polynomial, never calling host [Float.sin]/[Float.cos].

    Accuracy: within 2 f64 ulps across all finite IEEE-754 doubles (including worst-case
    near-multiples of [pi/2] such as [0x1.6ac5b262ca1ffp+849]), and bitwise exact on [+-0.],
    [+-inf], and [NaN]. Not intended to be correctly rounded to 0.5 f64 ulp; more than 25 bits finer
    than f32/half/bfloat16 ulp bounds. *)

val sin : float -> float
val cos : float -> float
