open Base
open Backend_intf
open C_identifiers

(* {3 Vector-extension accumulator grids (gh-ocannl-468 / gh-ocannl-469)}

   Emission helpers for grids of vector-register accumulators in the [`Vec_extensions] style. The
   SIMD reduction rendering of [Vectorized] accumulation loops (gh-ocannl-468; ggml's
   [ggml_vec_dot_f32] pattern) uses a 1×N grid — N independent accumulator chains folded at loop
   exit — and the register-tiled [Tile_mma] micro-kernel (gh-ocannl-469) will hold its C-tile as an
   RM×RN grid of vector registers across the fused k-loop. *)

(* Broadcast the scalar VARIABLE [src] across every lane of [vtyp], as an initializer holding
   [lanes] copies of it. The vector extensions splat a scalar operand of a binary operator but have
   no cast or intrinsic form that does it, and the two arithmetic spellings that look like they
   would both change bits the scalar twin keeps — while a remainder loop and the serial fallback
   consume the element itself, so the rendering's BITWISE-equality promise covers every input, not
   merely the well-behaved ones:

   - [((vtyp){0} + x)] normalizes a negative-zero [x] to [+0.0], since IEEE-754 has [(+0.0) + (-0.0)
   = +0.0] (gh-ocannl-615); - [(x - (vtyp){0})], its replacement, is the identity on both zeros —
   but it is still ARITHMETIC, so it quiets a signaling NaN: verified as [0x7f800001 -> 0x7fc00001]
   under gcc [-fsignaling-nans], and by inspection at clang [-O0]. That it usually survives is only
   the optimizer folding the subtraction into a broadcast because nothing requires it to respect
   sNaN — the same "the compiler will probably do the right thing" dependency that [vec_fma_builtin]
   refuses for [a * b + c] (Codex P2 on PR #360).

   An initializer performs no arithmetic — each lane is a copy — so it preserves every bit pattern
   unconditionally. Taking a variable rather than an expression is what keeps that cheap: the
   callers bind the scalar once (the operand can be a memory load under a [convert_precision]
   wrapper), so the [lanes] repetitions below are repetitions of an identifier. *)
let vec_splat ~vtyp ~lanes src =
  let open PPrint in
  string
    (Printf.sprintf "(%s){%s}" vtyp (String.concat ~sep:", " (List.init lanes ~f:(fun _ -> src))))

(* {4 Convert-on-load / convert-on-store for narrow storage (gh-ocannl-517)}

   A node stored at a narrow float precision but computed in f32 ({!C_syntax_config.compute_prec})
   reaches a vector register through a conversion. The lane geometry is keyed off the {e compute}
   vector — [lanes] f32 elements, so the narrow side is a half-width vector of [lanes] elements —
   which is the whole point: converting per lane inside the loop body would keep the loop scalar and
   give back the traffic win.

   [vec_bridge] returns the [load]/[store] statement builders for one (storage, compute) pair. It is
   the identity memcpy when they coincide (the pre-gh-517 f32/f64 path, unchanged byte for byte at
   full width; a partial vector crosses lane by lane, gh-ocannl-1071, and so do a bf16 or fp16 one's
   storage bits, gh-ocannl-1102), and otherwise:

   - bf16 is the top 16 bits of an f32, so widening is a zero-extend and a shift, and narrowing is
   [single_to_bfloat16]'s round-to-nearest-even done with vector arithmetic — bitwise what the
   scalar path computes, by construction. - fp16 converts in one instruction on [_Float16] targets.
   Whether the type exists is a C-preprocessor fact the renderer cannot see (gh-ocannl-516's design
   problem), so both arms are emitted under [#if HAS_NATIVE_FLOAT16]. Only the conversion is
   duplicated, never the arithmetic, so this stays a few lines rather than a second copy of the
   kernel body. - everything else (fp8), and every fallback arm, converts per lane through the
   backend's own [convert_precision] — the scalar path's conversion, so parity is not something to
   verify — while the arithmetic around it stays vectorized. *)

let vec_typedef_doc ~ctyp ~name ~bytes =
  PPrint.string (Printf.sprintf "typedef %s %s __attribute__((vector_size(%d)));" ctyp name bytes)

(* The auxiliary typedefs a bridge registered, in name order: a hash table's traversal order would
   make the emitted source depend on hashing, and generated sources are snapshot-compared. *)
let registered_typedefs tbl =
  Hashtbl.to_alist tbl
  |> List.sort ~compare:(fun (a, _) (b, _) -> String.compare a b)
  |> List.map ~f:snd

(* The [lanes]-lane integer vectors a bf16 widening works in -- the storage bits, and the f32 bits
   they shift into -- registered with the kernel's typedefs; their names, as [(u16, u32)]. *)
let bf16_bit_typedefs ~lanes ~need_typedef =
  let u16 = Printf.sprintf "ocannl_vec%du16" lanes in
  let u32 = Printf.sprintf "ocannl_vec%du32" lanes in
  need_typedef u16 (vec_typedef_doc ~ctyp:"unsigned short" ~name:u16 ~bytes:(lanes * 2));
  need_typedef u32 (vec_typedef_doc ~ctyp:"uint32_t" ~name:u32 ~bytes:(lanes * 4));
  (u16, u32)

(* The names of a [rows]×[cols] grid of vector accumulator registers. *)
let vec_acc_grid ~prefix ~rows ~cols : string array array =
  Array.init rows ~f:(fun r -> Array.init cols ~f:(fun c -> Printf.sprintf "%s_%d_%d__" prefix r c))

(* The target builtins spelling a WHOLE-VECTOR [fmax]/[fmin] for this (compute precision, lane
   count), in the shape and with the guard discipline of {!vec_fma_builtin} next door: an arm here
   is preferred over the portable mask blend below, and a compiler that spells it differently falls
   through to that blend rather than failing to compile.

   Only aarch64 has one. gcc's internal NEON [fmax]/[fmin] builtins render as a single [FMAXNM] /
   [FMINNM], which is IEEE 754 [maxNum]/[minNum] and therefore exactly C's [fmax]/[fmin] -- [fmaxnm
   v0.4s, v0.4s, v1.4s] against the blend's compare, or and bit-select. gcc's NaN- propagating
   [FMAX] is a DIFFERENT builtin ([__builtin_aarch64_fmax_nan*]), so the naming does not silently
   hand back the wrong one. x86 has no counterpart worth an arm: the [__builtin_ia32_maxps] family
   and clang's [__builtin_elementwise_max] both return their second operand when either is NaN,
   which is not what [fmax] means, and the blend already compiles to the two packed instructions
   those would be.

   The fp16 arm exists at every [-march]: [__has_builtin(__builtin_aarch64_fmaxv8hf)] is 1 even
   under plain [armv8-a], where the instruction is unavailable, so it takes the same
   [__ARM_FEATURE_FP16_VECTOR_ARITHMETIC] guard the fp16 FMA arm does. It is also the arm that
   MATTERS: gcc scalarizes a 16-bit vector COMPARISON on aarch64, so the blend that costs three
   vector instructions at f32/f64 is scalar code at fp16 (measured in section "Min-max and FMA
   lowering diagnostics" of docs/agent-notes/backend-precision-and-simd.md) -- the one cell of
   [test/operations/cc_march_census]'s matrix this arm exists to close. *)
let vec_minmax_builtin ~prec ~lanes ~op : (string * (dst:string -> src:string -> string)) list =
  let name = match op with Ops.Max -> "fmax" | _ -> "fmin" in
  let builtin suffix = Printf.sprintf "__builtin_aarch64_%s%s" name suffix in
  let neon suffix =
    ( Printf.sprintf "defined(__aarch64__) && __has_builtin(%s)" (builtin suffix),
      fun ~dst ~src -> Printf.sprintf "%s = %s(%s, %s);" dst (builtin suffix) dst src )
  in
  (* Typed in [__fp16], a distinct type from the [_Float16] the emitted vectors carry, so the arm
     casts both ways through a block-local typedef -- the same shape [neon_half_render] uses for the
     fp16 FMA builtin, and for the same reason (gh-ocannl-621). *)
  let neon_half suffix ~bytes =
    ( Printf.sprintf
        "HAS_NATIVE_FLOAT16 && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) && __has_builtin(%s)"
        (builtin suffix),
      fun ~dst ~src ->
        Printf.sprintf
          "{ typedef __fp16 ocannl_hfv__ __attribute__((vector_size(%d))); %s = \
           (__typeof__(%s))%s((ocannl_hfv__)%s, (ocannl_hfv__)%s); }"
          bytes dst dst (builtin suffix) dst src )
  in
  match (prec, lanes) with
  | Ops.Single_prec _, 4 -> [ neon "v4sf" ]
  | Ops.Double_prec _, 2 -> [ neon "v2df" ]
  | Ops.Half_prec _, 8 -> [ neon_half "v8hf" ~bytes:16 ]
  | _ -> []

(** The portable whole-vector [Max]/[Min] accumulator update [dst = op(dst, src)] that
    [vec_acc_combine] renders where no target builtin arm applies: a packed compare OR'd with
    [src]'s NaN test, then a bitwise select, so a NaN lane of [src] preserves [dst], as
    [fmax]/[fmin] do, and the vectorized and serial renderings agree. *)
let vec_minmax_blend ~prec ~op ~dst ~src =
  let cmp =
    match op with Ops.Max -> ">=" | Ops.Min -> "<=" | _ -> invalid_arg "vec_minmax_blend"
  in
  (* clang 18 folds a floating self-comparison of widened fp16 back onto the half lanes and
     scalarizes it without AVX512-FP16 (gh-ocannl-1157). Inspect the f32 magnitude bits instead:
     they exceed infinity exactly for a NaN. The comparison's signed integer vector type is also the
     bit-cast type; masking the sign keeps the integer comparison nonnegative. *)
  let nan =
    match prec with
    | Ops.Single_prec _ ->
        Printf.sprintf "(((__typeof__(%s %s %s))%s & 0x7fffffff) > 0x7f800000)" dst cmp src src
    | _ -> Printf.sprintf "(%s != %s)" src src
  in
  Printf.sprintf
    "{ __typeof__(%s %s %s) ocannl_m__ = (%s %s %s) | %s; %s = (__typeof__(%s))((ocannl_m__ & \
     (__typeof__(ocannl_m__))%s) | (~ocannl_m__ & (__typeof__(ocannl_m__))%s)); }"
    dst cmp src dst cmp src nan dst dst dst src

(* [dst = op(dst, src)] on whole vector registers ([src] must also name a register): vector infix
   arithmetic for the ring operators, a COMPARE-AND-SELECT for [Max]/[Min] -- never a per-lane loop
   calling the scalar [fmaxf]/[fminf], which under the default numerics (no [-ffinite-math-only])
   gcc compiles to a libm call per lane (gh-ocannl-649; the census: section "Min-max and FMA
   lowering diagnostics" of docs/agent-notes/backend-precision-and-simd.md). Look for CALLS before
   reasoning about allocation: an opaque call cannot be vectorized at any grid size.

   The faithful whole-vector form is the C definition of [fmax] written out: [fmax(a, b)] is [a]
   when [a >= b] or when [b] is NaN, and [b] otherwise. GNU C vector comparisons yield an
   all-ones/all-zeros integer vector of the element width, so the select is a mask blend
   ({!vec_minmax_blend}), spelled through [__typeof__] so that no auxiliary typedef has to be
   registered, preceded by a target builtin arm where one exists ({!vec_minmax_builtin}). It
   implements what C specifies of [fmax]/[fmin]: the larger (smaller) operand, the non-NaN one when
   exactly one is NaN, a NaN when both are. It agrees with glibc bitwise everywhere except the two
   cases C leaves UNSPECIFIED: which of [+0]/[-0] a tie returns, and which payload a both-NaN pair
   returns. Both are order-dependent under a [Vectorized] retype regardless -- splitting the fold
   into [chains * lanes] independent chains already changes which of several equal-comparing
   operands reaches the final combine -- so neither is a behaviour this could preserve if it tried.

   Two deviations that ARE real, and are accepted rather than unnoticed. A SIGNALING NaN differs in
   both value and flag: glibc's [fmax] propagates it, this selects the numeric operand. It is
   reachable, contrary to what this comment claimed until gh-ocannl-649 review round 1 -- an OCaml
   float carries whatever payload it was built with and [Ndarray.set_from_float] stores it into a
   [Float64] bigarray unnarrowed, so no conversion quiets it on the way to an f64 kernel. And
   [>=]/[<=] are SIGNALING comparisons (C's relational operators are, unlike [!=]), so a quiet NaN
   raises [FE_INVALID] here where [fmax] would not. Neither is chased because GNU C has no quiet
   whole-vector comparison to chase them with -- x86's quiet predicate is reachable only through
   per-width [__builtin_ia32_cmp*] arms carrying an [_CMP_*_OQ] immediate, and the aarch64 arm above
   sidesteps the question entirely since [FMAXNM] does not signal -- and because a kernel runs with
   FP traps disabled, where a raised flag nothing reads costs nothing. A build that enables
   invalid-operation trapping and feeds NaNs to a [Max] reduction is the case this would hurt; it
   does not exist here, and this note is what makes it findable if it comes to.

   Only float precisions reach here at all ([vector_prec_ok]: f32, f64, and fp16 where the target
   has native 16-bit arithmetic), so the blend never has to mean anything on an integer vector.
   [test/operations/cpu_simd_reduction] executes the NaN case, which no structural check can see. *)
let vec_acc_combine ~prec ~lanes ~op ~dst ~src =
  match op with
  | Ops.Add | Ops.Sub | Ops.Mul | Ops.Div ->
      let inf = match op with Ops.Add -> " + " | Sub -> " - " | Mul -> " * " | _ -> " / " in
      PPrint.string (Printf.sprintf "%s = %s%s%s;" dst dst inf src)
  | Ops.Max | Ops.Min -> (
      let open PPrint in
      let blend = string (vec_minmax_blend ~prec ~op ~dst ~src) in
      match vec_minmax_builtin ~prec ~lanes ~op with
      | [] -> blend
      | arms ->
          let first = ref true in
          let chain =
            List.map arms ~f:(fun (guard, render) ->
                let kw = if !first then "#if " else "#elif " in
                first := false;
                string (kw ^ guard) ^^ hardline ^^ string (render ~dst ~src) ^^ hardline)
            |> concat
          in
          chain ^^ string "#else" ^^ hardline ^^ blend ^^ hardline ^^ string "#endif")
  | _ -> invalid_arg "Vector_spelling.vec_acc_combine: not an accumulation operator"

(* The target builtins spelling a WHOLE-VECTOR fused multiply-add for this (compute precision, lane
   count), most preferred first: each is the preprocessor condition under which the arm exists,
   paired with a rendering of the statement [dst = fma(a, b, dst)]. Empty where nothing is known;
   the guards within one entry are mutually exclusive, so the list becomes a chain of [#elif]s.

   Why this table exists at all: gcc has no generic vector [fma] builtin (clang's
   [__builtin_elementwise_fma], the first arm of [vec_acc_fma], is a clang extension), so on gcc the
   accumulator update falls to the per-lane loop, which gcc mis-compiles in two distinct ways
   (gh-ocannl-614, gh-ocannl-621): it SPILLS the C-tile at -O3, the lane subscripting itself being
   the cause, while ANY form reaching gcc as one vector operation costs the -O2 instruction count at
   -O3; or it SCALARIZES, SLP not reassembling the lane loop, so one lanes-wide FMA becomes [lanes]
   scalar ones with no spill to give it away. The per-width census and the throughput it costs:
   section "SIMD operations and rounding" of docs/agent-notes/backend-precision-and-simd.md.

   Which is why these are builtins and not the obvious [dst = a * b + dst]: that reaches gcc as one
   vector operation too, and allocates perfectly, but it is only MAYBE contracted into an FMA —
   under [cc_backend_fp_contract=off] it measurably is not (a mul and an add, two roundings,
   verified against these builtins), and then each accumulator UPDATE in the vector body would round
   twice where the serial remainder and the serial fallback round once. Be precise about which
   promise that breaks: it is not whole-result bit equality, which never held for a reduction
   anyway. Vector accumulation reassociates -- [vec_acc_grid_fold] folds the register grid into one
   accumulator and [vec_acc_lane_fold] then chains that vector's lanes into a scalar, so the lanes
   accumulate independently and are combined at the end, a different summation order from the serial
   fallback's (which is why the [reproducible] profile pins [cc_vector_bytes=0]). What the three
   paths do promise each other is the rounding of each individual UPDATE: an FMA rounds once, and
   all three spell that same single-rounded operation, so they differ by summation order alone and
   not by the semantics of each step. Every builtin here is fused by definition, so that per-update
   promise holds under every flag; each was checked to render exactly one fused instruction at
   [-ffp-contract=off], computing [a * b + dst]. The masked forms are spelled the way gcc's own
   [<immintrin.h>] spells them: with an all-ones mask and [_MM_FROUND_CUR_DIRECTION] (= 4, i.e. obey
   MXCSR rather than an embedded rounding mode) these calls are character for character what
   [_mm512_fmadd_ps], [_mm512_fmadd_pd], [_mm_fmadd_ph], [_mm256_fmadd_ph] and [_mm512_fmadd_ph]
   expand to, so their semantics are the ISA's rather than something inferred here.

   The AVX-512, AVX512-FP16 and aarch64 rows carry a second guard the AVX/AVX2 rows do not:
   [__has_builtin], which on gcc tracks the enabled target features exactly. It cannot catch a wrong
   signature — that is what the compile checks are for — but it turns "this compiler spells it
   differently" into a fall-through to the per-lane arm rather than a failed kernel compile. The
   cost is that a gcc older than 10, which has no [__has_builtin], takes the per-lane arm at those
   widths (the prelude shims the macro to 0). Which rows have run on which hardware, and what checks
   the rest: sections "Assembly census and compiler differences" and "SIMD widths and narrow-storage
   performance" of the same note. *)
let vec_fma_builtin ~prec ~lanes : (string * (dst:string -> a:string -> b:string -> string)) list =
  let call name extra ~dst ~a ~b = Printf.sprintf "%s = %s(%s, %s, %s%s);" dst name a b dst extra in
  let has name = Printf.sprintf "__has_builtin(%s)" name in
  (* [__FMA__] is x86-only, so these arms self-select away on every other target. The AVX/AVX2
     widths are the shipped, hardware-measured ones (gh-ocannl-614). *)
  let x86 name = ("defined(__FMA__)", call name "") in
  (* AVX-512F: the 512-bit forms take an all-ones write mask and a rounding mode
     ([_MM_FROUND_CUR_DIRECTION] = 4). [__mmask16]/[__mmask8] are [<immintrin.h>] names for plain
     integer types, which is what a kernel writes — it includes no intrinsics header. *)
  let avx512 name mask =
    ( Printf.sprintf "defined(__AVX512F__) && %s" (has name),
      call name (Printf.sprintf ", (%s)-1, 4" mask) )
  in
  (* AVX512-FP16: the VL (128/256-bit) forms take a mask and no rounding argument, the 512-bit one
     takes both. *)
  let avx512fp16 ?(vl = true) ?(round = false) name mask =
    ( Printf.sprintf "HAS_NATIVE_FLOAT16 && defined(__AVX512FP16__)%s && %s"
        (if vl then " && defined(__AVX512VL__)" else "")
        (has name),
      call name (Printf.sprintf ", (%s)-1%s" mask (if round then ", 4" else "")) )
  in
  (* aarch64: gcc's internal NEON [fma] builtins. Undocumented, which is the whole reason for the
     [__has_builtin] guard — [<arm_neon.h>]'s [vfmaq_f32] would be the documented spelling but the
     header cannot be included (its native vector typedefs collide with the emitted pack-struct
     typedefs; see [Builtins_cc.includes]). Inline [fmla] asm was the other candidate and censused
     three instructions per k step worse, so the builtin wins on both counts. *)
  let neon name =
    ( Printf.sprintf "defined(__aarch64__) && defined(__ARM_FEATURE_FMA) && %s" (has name),
      call name "" )
  in
  (* The fp16 NEON builtin is typed in [__fp16], a DISTINCT type from the [_Float16] the emitted
     vectors carry, so its arm casts both ways through a block-local typedef rather than being a
     plain call. (The f32/f64 builtins take the element types the emission already uses.) *)
  let neon_half_render name ~bytes ~dst ~a ~b =
    Printf.sprintf
      "{ typedef __fp16 ocannl_hfv__ __attribute__((vector_size(%d))); %s = \
       (__typeof__(%s))%s((ocannl_hfv__)%s, (ocannl_hfv__)%s, (ocannl_hfv__)%s); }"
      bytes dst dst name a b dst
  in
  let neon_half name ~bytes =
    ( Printf.sprintf "HAS_NATIVE_FLOAT16 && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) && %s"
        (has name),
      neon_half_render name ~bytes )
  in
  match (prec, lanes) with
  | Ops.Single_prec _, 4 -> [ x86 "__builtin_ia32_vfmaddps"; neon "__builtin_aarch64_fmav4sf" ]
  | Ops.Single_prec _, 8 -> [ x86 "__builtin_ia32_vfmaddps256" ]
  | Ops.Single_prec _, 16 -> [ avx512 "__builtin_ia32_vfmaddps512_mask" "unsigned short" ]
  | Ops.Double_prec _, 2 -> [ x86 "__builtin_ia32_vfmaddpd"; neon "__builtin_aarch64_fmav2df" ]
  | Ops.Double_prec _, 4 -> [ x86 "__builtin_ia32_vfmaddpd256" ]
  | Ops.Double_prec _, 8 -> [ avx512 "__builtin_ia32_vfmaddpd512_mask" "unsigned char" ]
  | Ops.Half_prec _, 8 ->
      [
        avx512fp16 "__builtin_ia32_vfmaddph128_mask" "unsigned char";
        neon_half "__builtin_aarch64_fmav8hf" ~bytes:16;
      ]
  | Ops.Half_prec _, 16 -> [ avx512fp16 "__builtin_ia32_vfmaddph256_mask" "unsigned short" ]
  | Ops.Half_prec _, 32 ->
      [ avx512fp16 ~vl:false ~round:true "__builtin_ia32_vfmaddph512_mask" "unsigned int" ]
  | _ -> []

(* [dst = fma(a, b, dst)] elementwise-fused on vector registers (single rounding, matching the
   scalar path's [fmaf]/[fma]): clang's [__builtin_elementwise_fma] where available, else the
   target's whole-vector builtins ({!vec_fma_builtin}), else the per-lane fused loop. *)
let vec_acc_fma ~prec ~lanes ~dst ~a ~b =
  let open PPrint in
  (* At fp16 the per-lane fallback must be the *same* fused multiply-add the scalar path emits, or
     the arms of the [#if] -- and the vector rendering and its serial remainder -- would round
     differently: promoting to [fmaf] rounds at float and again at fp16, while a native fp16 FMA
     rounds once. [OCANNL_HALF_FMA] switches on the same target facts as the arms below (clang's
     elementwise builtin, then a native [__builtin_fmaf16]), so every configuration agrees by
     construction (gh-ocannl-516, gh-ocannl-621). *)
  let fma_fn =
    match prec with
    | Ops.Double_prec _ -> "fma"
    | Ops.Half_prec _ -> "OCANNL_HALF_FMA"
    | _ -> "fmaf"
  in
  let builtin_arms =
    vec_fma_builtin ~prec ~lanes
    |> List.map ~f:(fun (guard, render) ->
        string ("#elif " ^ guard) ^^ hardline ^^ string (render ~dst ~a ~b) ^^ hardline)
    |> concat
  in
  string "#if OCANNL_HAS_ELEMENTWISE_FMA"
  ^^ hardline
  ^^ string (Printf.sprintf "%s = __builtin_elementwise_fma(%s, %s, %s);" dst a b dst)
  ^^ hardline ^^ builtin_arms ^^ string "#else" ^^ hardline
  ^^ string
       (Printf.sprintf
          "for (int ocannl_l__ = 0; ocannl_l__ < %d; ++ocannl_l__) %s[ocannl_l__] = \
           %s(%s[ocannl_l__], %s[ocannl_l__], %s[ocannl_l__]);"
          lanes dst fma_fn a b dst)
  ^^ hardline ^^ string "#endif"

(* [dst = dst + a * b] on vector registers, UNFUSED (gh-ocannl-1457): the register tile's update
   under a compile that pins contraction off, where the scalar fallback and the serial loop it
   stands for round the product and the sum separately and the compiler may not fuse either. *)
let vec_acc_muladd ~prec:_ ~lanes:_ ~dst ~a ~b =
  PPrint.string (Printf.sprintf "%s = %s + %s * %s;" dst dst a b)

(* Fold every register of the grid into [grid.(0).(0)] (a statement list; empty for a 1×1 grid). *)
let vec_acc_grid_fold ~prec ~lanes ~op (grid : string array array) : PPrint.document list =
  let dst = grid.(0).(0) in
  Array.concat_map grid ~f:Fn.id |> Array.to_list
  |> List.filter ~f:(fun s -> not (String.equal s dst))
  |> List.map ~f:(fun src -> vec_acc_combine ~prec ~lanes ~op ~dst ~src)

(* The spellings and the register file the renderings below take from the backend. *)
module type Dialect = sig
  val typ_of_prec : Ops.prec -> string
  val vec_typ_of_prec : length:int -> Ops.prec -> string
  val convert_precision : from:Ops.prec -> to_:Ops.prec -> string * string
  val binop_syntax : Ops.prec -> Ops.binop -> PPrint.document -> PPrint.document -> PPrint.document
  val vector_file : Vector_file.t
end

module Make (B : Dialect) = struct
  let packed_lanes prec = B.vector_file.bytes / Ops.prec_in_bytes prec

  (* The vector-extension typedef shared by the explicit-SIMD renderings: [lanes] elements of the
     compute precision (f32, f64, or -- where the target has native 16-bit arithmetic, gh-ocannl-516
     -- fp16, whose element type [HALF_T] is [_Float16] exactly when that probe passed). *)
  let vec_ext_typ ~prec ~lanes =
    let vtyp =
      Printf.sprintf "ocannl_vec%d%s" lanes
        (match prec with Ops.Double_prec _ -> "d" | Ops.Half_prec _ -> "h" | _ -> "f")
    in
    ( vtyp,
      PPrint.string
        (Printf.sprintf "typedef %s %s __attribute__((vector_size(%d)));" (B.typ_of_prec prec) vtyp
           (lanes * Ops.prec_in_bytes prec)) )

  (* The widest vector this loop can fill, [None] where even the narrowest cannot: see
     {!Backend_intf.simd_lanes_for} for why the width degrades per loop instead of being one number
     per machine, and for what the floor protects. *)
  let vec_lanes_for ~prec ~extent =
    simd_lanes_for ~vector_bytes:B.vector_file.bytes ~elt_bytes:(Ops.prec_in_bytes prec) ~extent

  (* The [`Packed_struct] rendering's own gate (gh-ocannl-1295). It does no vector arithmetic: it
     moves whole [vector_bytes] packs and computes every lane as a scalar, so the SIMD-arithmetic
     predicate [vector_prec_ok] is not its question. Its question is whether a pack type of the full
     width exists ([vec_typ_of_prec], the owner of that fact, asked through {!dialect_probe}: its
     refusal declines, its bug propagates; every one the gate admits is declared 16-byte aligned in
     the backend's builtins) and whether the packs are the nodes' own cells: a float precision that
     is the storage precision of every store target, as [lane_expr] requires of every load. A
     storage/compute seam (Metal's fp8, stored as a byte and computed in f32) declines here rather
     than reinterpreting a byte buffer as a [float4_t]. *)
  let packed_prec_ok ~store_precs prec =
    (match prec with
      | Ops.Half_prec _ | Ops.Bfloat16_prec _ | Ops.Single_prec _ | Ops.Double_prec _ -> true
      | _ -> false)
    && packed_lanes prec >= 2
    && List.for_all store_precs ~f:(Ops.equal_prec prec)
    && Option.is_some (dialect_probe (fun () -> B.vec_typ_of_prec ~length:(packed_lanes prec) prec))

  (* [mem] is an element access document ([x[offset]]); [&x[offset]] is the base of the narrow run
     it starts. The conversions themselves are backend builtins ([OCANNL_VEC_WIDEN_BFLOAT16] and
     friends in {!Builtins_cc}) rather than inline preprocessor arms, so a kernel body stays one
     line per load. A widening at an x86 register's width calls that width's macro
     ({!vec_widen_macro}, gh-ocannl-1072): gcc lowers the portable [__builtin_convertvector]
     spelling through general-purpose registers and the stack inside the register tile's k-loop. An
     fp16 narrowing does the same ({!vec_narrow_macro}, gh-ocannl-1101): gcc converts the portable
     spelling one lane at a time. *)
  let vec_bridge ~store_prec ~prec ~lanes ~vtyp ~need_typedef =
    let open PPrint in
    let base mem = string "&" ^^ mem in
    let call fn args = string (fn ^ "(") ^^ separate (string ", ") args ^^ string ");" in
    let widen_macro () = Option.value_exn (vec_widen_macro ~store_prec ~prec ~lanes) in
    let narrow_macro () = Option.value_exn (vec_narrow_macro ~store_prec ~prec ~lanes) in
    (* [~width] is the number of VALID lanes, [lanes] for a whole vector. A PARTIAL vector -- the
       register tiling's last column group, gh-ocannl-620 -- is zeroed, so its lanes past [width]
       hold 0 rather than whatever the register held, and only [width] elements cross the memory
       boundary in either direction: nothing past the extent is read or written. At full width every
       spelling below is the pre-gh-620 one, byte for byte. *)
    let declare ~width dst =
      string (if width < lanes then vtyp ^ " " ^ dst ^ " = {0};" else vtyp ^ " " ^ dst ^ ";")
    in
    let per_lane_load ~width ~dst ~mem =
      let pre, post = B.convert_precision ~from:store_prec ~to_:prec in
      string
        (Printf.sprintf "for (int ocannl_l__ = 0; ocannl_l__ < %d; ++ocannl_l__) %s[ocannl_l__] = "
           width dst)
      ^^ string pre
      ^^ parens (base mem)
      ^^ string "[ocannl_l__]" ^^ string post ^^ semi
    in
    let per_lane_store ~width ~src ~mem =
      let pre, post = B.convert_precision ~from:prec ~to_:store_prec in
      string (Printf.sprintf "for (int ocannl_l__ = 0; ocannl_l__ < %d; ++ocannl_l__) " width)
      ^^ parens (base mem)
      ^^ string "[ocannl_l__] = " ^^ string pre
      ^^ string (Printf.sprintf "%s[ocannl_l__]" src)
      ^^ string post ^^ semi
    in
    let lane ~mem l = parens (base mem) ^^ string (Printf.sprintf "[%d]" l) in
    if Ops.equal_prec store_prec prec then
      (* A partial vector crosses lane by lane: an initializer naming its [width] elements (the
         lanes it omits are zero, as C specifies for an aggregate initializer) and one element store
         per lane. The whole-vector [__builtin_memcpy] at a byte count short of the vector
         (gh-ocannl-1071) made gcc materialize the zeroed register in a stack slot and copy the row
         into it, on every k step of the register tile's column tail; and a vector whose address
         [memcpy] takes lives in memory for the whole k-loop, so the width-counted store of a
         partial accumulator kept its register on the stack too. gcc builds the lane initializer
         with loads and inserts, and the per-lane stores with extracts, in registers; clang lowers
         either form in registers. *)
      ( (fun ~width ~dst ~mem ->
          if width < lanes then
            string (vtyp ^ " " ^ dst ^ " = {")
            ^^ nest 2 (flow (comma ^^ break 1) (List.init width ~f:(fun l -> lane ~mem l)))
            ^^ string "};"
          else
            declare ~width dst ^^ hardline
            ^^ string ("__builtin_memcpy(&" ^ dst ^ ", &")
            ^^ mem
            ^^ string (", sizeof(" ^ dst ^ "));")),
        fun ~width ~src ~mem ->
          if width < lanes then
            separate hardline
              (List.init width ~f:(fun l ->
                   lane ~mem l ^^ string (Printf.sprintf " = %s[%d];" src l)))
          else
            string "__builtin_memcpy(&" ^^ mem
            ^^ string (Printf.sprintf ", &%s, sizeof(%s));" src src) )
    else
      (* A PARTIAL vector of 16-bit storage crosses lane by lane too, for the identity arm's reason
         (gh-ocannl-1102): the bridges' width-counted [__builtin_memcpy] between the storage run and
         a zeroed vector made gcc build the vector in a stack slot on every k step of the register
         tile's column tail, and round-trip the narrowed accumulator through one at its store. So
         the storage bits are staged in a whole [lanes]-lane vector, built by a lane initializer
         (its lanes past [width] are zero) and stored by per-lane extracts, and the bridge converts
         that whole vector: a copy between two whole vectors is a register move. The staging lanes
         are 16-bit integers whatever the storage type is, reached through a [may_alias] pointer:
         where [HALF_T] is [_Float16], gcc moved each extracted [_Float16] lane through a stack slot
         of its own at [-march=sapphirerapids]. The bridge itself is handed a vector of the storage
         type ([conv], where that is not the staging type), bit-cast from or to the staging one as a
         whole, so a fallback arm that reads or writes it element by element accesses [HALF_T]s as
         [HALF_T]s. Each staging vector lives in a block of its own, so any number of them share one
         name. *)
      let elt = B.typ_of_prec store_prec in
      let pv, pc = partial_staging_idents in
      let staging ?conv () =
        Option.iter conv ~f:(fun c ->
            need_typedef c (vec_typedef_doc ~ctyp:elt ~name:c ~bytes:(lanes * 2)));
        let u16 = Printf.sprintf "ocannl_vec%du16" lanes in
        need_typedef u16 (vec_typedef_doc ~ctyp:"unsigned short" ~name:u16 ~bytes:(lanes * 2));
        need_typedef "ocannl_u16_alias"
          (string "typedef unsigned short ocannl_u16_alias __attribute__((may_alias));");
        u16
      in
      let bits_lane ~qual ~mem l =
        parens (string (Printf.sprintf "(%socannl_u16_alias *)" qual) ^^ base mem)
        ^^ string (Printf.sprintf "[%d]" l)
      in
      let block stmts = Indexing.Doc_helpers.brace_block (separate hardline stmts) in
      let bridge ?conv ~widen ~narrow () =
        let bridged ~qual =
          string (Printf.sprintf "(%s%s *)&%s" qual elt (if Option.is_some conv then pc else pv))
        in
        ( (fun ~width ~dst ~mem ->
            if width < lanes then
              let u16 = staging ?conv () in
              declare ~width:lanes dst ^^ hardline
              ^^ block
                   ((string (Printf.sprintf "%s %s = {" u16 pv)
                    ^^ nest 2
                         (flow
                            (comma ^^ break 1)
                            (List.init width ~f:(bits_lane ~qual:"const " ~mem)))
                    ^^ string "};")
                    :: Option.to_list
                         (Option.map conv ~f:(fun c ->
                              string (Printf.sprintf "%s %s = (%s)%s;" c pc c pv)))
                   @ [ widen ~dst (bridged ~qual:"const ") ])
            else declare ~width dst ^^ hardline ^^ widen ~dst (base mem)),
          fun ~width ~src ~mem ->
            if width < lanes then
              let u16 = staging ?conv () in
              let lanes_out =
                List.init width ~f:(fun l ->
                    bits_lane ~qual:"" ~mem l ^^ string (Printf.sprintf " = %s[%d];" pv l))
              in
              block
                (match conv with
                | None ->
                    string (Printf.sprintf "%s %s;" u16 pv)
                    :: narrow ~src (bridged ~qual:"")
                    :: lanes_out
                | Some c ->
                    string (Printf.sprintf "%s %s;" c pc)
                    :: narrow ~src (bridged ~qual:"")
                    :: string (Printf.sprintf "%s %s = (%s)%s;" u16 pv u16 pc)
                    :: lanes_out)
            else narrow ~src (base mem) )
      in
      match store_prec with
      | Ops.Bfloat16_prec _ ->
          let u16, u32 = bf16_bit_typedefs ~lanes ~need_typedef in
          let args = [ string u16; string u32; OCaml.int lanes ] in
          bridge
            ~widen:(fun ~dst src -> call (widen_macro ()) (args @ [ string dst; src ]))
            ~narrow:(fun ~src dst -> call (narrow_macro ()) (args @ [ dst; string src ]))
            ()
      | Ops.Half_prec _ ->
          let h = Printf.sprintf "ocannl_vec%dh" lanes in
          (* [_Float16] exists only where the C preprocessor says so, and this typedef is the one
             place that needs the type name itself rather than a macro argument. *)
          need_typedef h
            (string "#if HAS_NATIVE_FLOAT16" ^^ hardline
            ^^ vec_typedef_doc ~ctyp:"_Float16" ~name:h ~bytes:(lanes * 2)
            ^^ hardline ^^ string "#endif");
          (* The storage-typed vector a partial column's bits are bit-cast to and from. *)
          bridge
            ~conv:(Printf.sprintf "ocannl_vec%dhs" lanes)
            ~widen:(fun ~dst src ->
              call (widen_macro ()) [ string vtyp; string h; OCaml.int lanes; string dst; src ])
            ~narrow:(fun ~src dst ->
              call (narrow_macro ()) [ string h; OCaml.int lanes; dst; string src ])
            ()
      | _ ->
          (* fp8 and any other narrow format: the arithmetic still vectorizes, only the conversion
             is per lane -- through the scalar path's own conversion, so parity is by
             construction. *)
          ( (fun ~width ~dst ~mem ->
              declare ~width dst ^^ hardline ^^ per_lane_load ~width ~dst ~mem),
            fun ~width ~src ~mem -> per_lane_store ~width ~src ~mem )

  (* Horizontal reduction of one vector register into the fresh scalar [out] (a statement list): a
     linear lane chain through the scalar combine — per-element semantics identical to the serial
     loop's. *)
  let vec_acc_lane_fold ~prec ~lanes ~op ~vname ~out : PPrint.document list =
    let open PPrint in
    string (Printf.sprintf "%s %s = %s[0];" (B.typ_of_prec prec) out vname)
    :: List.init (lanes - 1) ~f:(fun l ->
        string (out ^ " = ")
        ^^ B.binop_syntax prec op (string out) (string (Printf.sprintf "%s[%d]" vname (l + 1)))
        ^^ semi)
end
