(* Shared f64 trig test inputs and 600-digit Python [Decimal] reference triples (gh-ocannl-2614).
   Both [trig_reference_values] (oracle check) and [cc_trig_reduction] (C reducer + executed cc
   kernel + host constant fold) draw their f64 cases from this single table. *)

open Base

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
let pinned_f64 : (float * float * float) list =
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

let sweep_f64 : float list =
  let mantissas = [ 1.0; 1.25; 0x1.921fb54442d18p+0; 0x1.fffffffffffffp+0 ] in
  List.concat_map (List.init 1024 ~f:Fn.id) ~f:(fun exp ->
      List.concat_map mantissas ~f:(fun m ->
          let x = Float.ldexp m exp in
          [ x; -.x ]))
