(* Pure assembly dialect and source-anchor controls (gh-ocannl-937). Run without emitting a kernel
   or invoking any compiler. *)
open Base
module Census = Test_utils.Asm_census

(* The statement lines of a generated kernel's source, as the census reads them. *)
let main_logic source = Set.of_list (module Int) (Test_utils.Generated.main_logic_lines source)
let routine = "census_kernel"

(* {2 Assembler dialects this host cannot produce}

   Finding after finding here has been about an assembly shape a Linux/gcc box never emits, on a
   platform CI actually builds. Three silenced the census WHOLESALE rather than skewing a number --
   Apple's dot-less [LBB0_9] labels, which made every branch target unrecognizable; clang's [.file 0
   "dir" "name" md5 0x...], whose checksum reads as the path and leaves no file number matched; and
   the [; =>This Inner Loop Header] annotation, which stops a label line from ending in a colon. All
   three fail the same way, every row reporting "no loop", which is loud.

   The fourth is quieter and is the one to learn from: Apple's arm64 assembler writes a NEON
   instruction's arrangement on the MNEMONIC ([fmla.4s v0, v1, v2]), so the loops were found, their
   spans and instruction totals were right, and only the vector/scalar SPLIT read zero. A claim
   asking for more vector than scalar work then reads [0 > 0] on a perfectly rendered tile, while
   its neighbours pass on whatever few instructions the operand rules still caught. So a dialect
   fixture owes a claim about the COUNTS and not only about the loop being found.

   None of the four is reachable from a fixture compiled here, so they are pinned against SYNTHETIC
   assembly instead. That is not a weaker check for these properties -- what is being tested is the
   parser's handling of a documented syntax, and the syntax is what is written down. *)

let dialect_probes () =
  (* Line 3 carries the anchor; the [.loc] directives below point at it. *)
  let source = "int f(void) {\n  /* prologue */\n  ACC = MAXOF(ACC, SRC);\n  return 0;\n}\n" in
  let anchor = Census.anchor_lines ~source ~patterns:[ "MAXOF" ] in
  let elf =
    String.concat ~sep:"\n"
      [
        "\t.file\t\"census_kernel.c\"";
        "\t.file 1 \"/build/census_kernel.c\"";
        "f:";
        ".L2:";
        "\t.loc 1 3 12";
        "\taddps\t%xmm1, %xmm0";
        "\tjne\t.L2";
        "\tret";
      ]
  in
  (* Every Mach-O detail that has silenced this census, in ONE fixture, because they were found one
     round at a time: dot-less [LBB] labels, a checksummed [.file], the [;] loop-header annotation
     Apple clang writes after a label, and the underscore Mach-O puts on every C symbol. The first
     version of this probe used a BARE [LBB0_1:] and so did not exercise the annotation -- which is
     how the [;] gap survived the round that added the probe. A fixture for a dialect should carry
     the dialect's noise, not just its identifiers. *)
  let darwin_clang =
    String.concat ~sep:"\n"
      [
        "\t.file\t0 \"/build\" \"census_kernel.c\" md5 0x0123456789abcdef0123456789abcdef";
        "\t.file\t1 \"/build\" \"census_kernel.c\" md5 0x0123456789abcdef0123456789abcdef";
        "_f:                                     ; @f";
        "LBB0_1:                                 ; =>This Inner Loop Header: Depth=1";
        "\t.loc\t1 3 12";
        "\tfmax.4s\tv0, v0, v1";
        "\tb.ne\tLBB0_1";
        "\tret";
      ]
  in
  (* The same loop with a libm call in it, which the census must SEE. Mach-O spells it [_fmaxf];
     matching [libm_names] without stripping that underscore reports zero calls and passes the
     central gh-ocannl-649 claim over a loop that is exactly the regression. *)
  let darwin_with_libm =
    String.concat ~sep:"\n"
      [
        "\t.file\t1 \"/build\" \"census_kernel.c\" md5 0x0123456789abcdef0123456789abcdef";
        "_f:";
        "LBB0_1:                                 ; =>This Inner Loop Header: Depth=1";
        "\t.loc\t1 3 12";
        "\tcallq\t_fmaxf";
        "\tjne\tLBB0_1";
        "\tretq";
      ]
  in
  (* {b The same aarch64 loop in the two dialects that assemble it.} GAS puts a NEON instruction's
     arrangement on the REGISTERS ([fmla v2.4s, v3.4s, v4.4s]) and Apple's assembler puts it on the
     MNEMONIC ([fmla.4s v2, v3, v4]), and the counts have to read the same either way: an
     instruction's class is a fact about the instruction, not about how a listing spells it.

     This is the fourth Mach-O detail to have silenced the census (gh-ocannl-752), and the first to
     silence only the COUNTS: the dot-less labels, the checksummed [.file] and the [;] annotation
     each made every loop go missing, which every "found" claim reports at once. Here the loops were
     found, the spans and instruction totals were right, and only the vector/scalar split read zero
     -- so the tile rows on CI's macos-latest leg were being judged on the handful of instructions
     the operand rules happened to catch ([ldr q0], [fcvtl v2.4s, v0.4h], which have no Apple alias)
     out of the 28 to 78 real ones. That is why these two fixtures carry the counting claim below
     and not merely the "is it found" one the probe started with: the found-ness was never in
     question on this dialect. *)
  let arm64_body spelling =
    String.concat ~sep:"\n"
      ([ "\t.file 1 \"/build/census_kernel.c\""; "f:"; ".L2:"; "\t.loc 1 3 12" ]
      @ spelling
      @ [ "\tfmax\ts5, s5, s6"; "\tb.ne\t.L2"; "\tret" ])
  in
  let arm64_gnu = arm64_body [ "\tfmax\tv0.4s, v0.4s, v1.4s"; "\tfmla\tv2.4s, v3.4s, v4.4s" ] in
  let arm64_apple = arm64_body [ "\tfmax.4s\tv0, v0, v1"; "\tfmla.4s\tv2, v3, v4" ] in
  (* Clang may attribute an inlined expression to another line of the generated construct. This
     synthetic ELF/clang listing points at line 8, while the unique [START] anchor is line 6. The
     brace-delimited range models that toolchain without admitting a neighbouring construct. *)
  let clang_source =
    String.concat ~sep:"\n"
      [
        "int f(void) {";
        "  " ^ Ir.C_syntax.main_logic_marker;
        "  { /* one generated reduction */";
        "    /* A } in prose is not the end of the construct. */";
        "    const char *brace = \"{\";";
        "    START = SOURCE;";
        "    for (;;) {";
        "      ACC = MAXOF(ACC, SOURCE);";
        "    }";
        "  }";
        "}";
      ]
  in
  let clang_exact = Census.anchor_lines ~source:clang_source ~patterns:[ "START =" ] in
  let clang_range =
    Census.anchor_block_lines ~source:clang_source ~within:(main_logic clang_source)
      ~patterns:[ "START =" ]
  in
  let clang_x86 =
    String.concat ~sep:"\n"
      [
        "\t.file\t1 \"/build\" \"census_kernel.c\" md5 0x0123456789abcdef0123456789abcdef";
        "f:";
        ".LBB0_1:";
        "\t.loc\t1 8 12";
        "\tmaxps\t%xmm1, %xmm0";
        "\tjne\t.LBB0_1";
        "\tretq";
      ]
  in
  (* The fp8 codec loop and accumulator loop share source attribution. The ordinary selector below
     sees the smaller codec loop; [Smallest_outer_anchor_carrier] must see the immediate combine and
     therefore the deliberately injected libm call after the codec loop. This is the negative
     control for the production no-libm claims: the same predicate must reject this wrong
     combine. *)
  let nested =
    String.concat ~sep:"\n"
      [
        "\t.file 1 \"/build/census_kernel.c\"";
        "f:";
        ".Louter:";
        "\t.loc 1 8 12";
        "\taddps\t%xmm1, %xmm0";
        ".Lcodec:";
        "\t.loc 1 8 12";
        "\taddps\t%xmm2, %xmm0";
        "\tjne\t.Lcodec";
        "\tcallq\tfmaxf";
        "\tjne\t.Louter";
        "\tretq";
      ]
  in
  let nested_parsed = Census.parse ~asm:nested ~source_basename:(routine ^ ".c") in
  let innermost = Census.census_in nested_parsed Census.Max_min ~anchor:clang_range in
  let combine =
    Census.census_in ~selection:Census.Smallest_outer_anchor_carrier nested_parsed Census.Max_min
      ~anchor:clang_range
  in
  let has_libm = function Some c -> c.Census.counts.Census.libm_calls > 0 | None -> false in
  let unknown =
    String.concat ~sep:"\n"
      [
        "\t.file 1 \"/build/census_kernel.c\"";
        "f:";
        ".L2:";
        "\t.loc 1 3 12";
        "\tocannl_future_dialect\tfoo, bar";
        "\tjne\t.L2";
        "\tret";
      ]
  in
  let censused asm = Census.census Census.Max_min ~asm ~source_basename:(routine ^ ".c") ~anchor in
  Verdict.p_all "the census models GCC/GAS and Clang assembly on x86-64 and aarch64"
    [
      ("gnu/elf", elf);
      ("apple-clang", darwin_clang);
      ("apple-clang+libm", darwin_with_libm);
      ("arm64/gas", arm64_gnu);
      ("arm64/apple", arm64_apple);
      ("x86/elf-clang", clang_x86);
    ]
    ~f:(fun (name, asm) ->
      Census.loop_edges ~asm > 0
      && Option.is_some
           (if String.equal name "x86/elf-clang" then
              Census.census Census.Max_min ~asm ~source_basename:(routine ^ ".c")
                ~anchor:clang_range
            else censused asm));
  (* Exact counts rather than "the two agree": agreement alone is what the blind reading also
     satisfied, both dialects having answered [vector=0 scalar_fp=0] before the arrangement
     mnemonics were read. Two packed instructions and one scalar one, in a fixture of three, so the
     claim fails if either dialect's packed forms stop counting AND if a packed form starts counting
     as scalar work (or the [fmax s5] scalar one as packed). *)
  Verdict.p_all "both arm64 dialects' instructions are classified, not only their loops found"
    [ ("arm64/gas", arm64_gnu); ("arm64/apple", arm64_apple) ]
    ~f:(fun (_, asm) ->
      match censused asm with
      | Some c -> c.Census.counts.Census.vector_ops = 2 && c.Census.counts.Census.scalar_fp_ops = 1
      | None -> false);
  Verdict.p "a libm call spelled the Mach-O way is still counted as one"
    (match censused darwin_with_libm with
    | Some c -> c.Census.counts.Census.libm_calls > 0
    | None -> false);
  Verdict.p "clang line attribution is found through the construct range, not the exact anchor line"
    (Option.is_none
       (Census.census Census.Max_min ~asm:clang_x86 ~source_basename:(routine ^ ".c")
          ~anchor:clang_exact)
    && Option.is_some
         (Census.census_source_in
            (Census.parse ~asm:clang_x86 ~source_basename:(routine ^ ".c"))
            Census.Max_min ~source:clang_source ~patterns:[ "START =" ]
            ~within:(main_logic clang_source)));
  Verdict.p "the fp8 combine selector rejects a deliberate libm regression outside its codec loop"
    ((not (has_libm innermost))
    && has_libm combine
    && Option.value_map innermost ~default:false ~f:(fun inner ->
        Option.value_map combine ~default:false ~f:(fun outer -> inner.span < outer.span)));
  Verdict.p "an instruction in an unknown dialect is reported as residual"
    (match censused unknown with
    | Some c ->
        c.Census.counts.Census.instructions = 2
        && c.Census.counts.Census.residual = 2
        && String.is_substring (Census.to_line c)
             ~substring:"residual_mnemonics=[jne:1,ocannl_future_dialect:1]"
        && c.Census.counts.Census.vector_ops = 0
        && c.Census.counts.Census.scalar_fp_ops = 0
    | None -> false)

(* {2 That the exact anchor is tried before the range}

   The range fallback is a WIDENING, and a widening that fires unconditionally changes the answer on
   the toolchain that never needed it. gcc attributes the established rows precisely AND emits loops
   of its own inside the same construct -- a staging copy, a vectorizer peel -- which the
   construct's brace-delimited range names just as readily as the accumulator loop the widening was
   for. [Innermost] then reports the compiler's little loop: a smaller span, a handful of
   instructions, and every inequality about "the accumulator loop" evaluated over something that is
   not one. That is what the first CI cycle of the fallback showed on the gcc columns
   (gh-ocannl-844), and it is a regression no fixture here could have caught: the clang probe above
   pins the case where the exact anchor answers NOTHING, so the two readings never disagree in it
   and the ordering between them is unobservable. Hence a fixture whose readings DISAGREE, and a
   claim on each of the three answers -- what the range alone says, what the exact lines alone say,
   and which of the two {!Census.census_source_in} returns. Pinning only the third would pass just
   as well over a fixture that had stopped discriminating.

   The source is a reduction whose tensor-derived name appears on its accumulator declaration, its
   update and its store, so the smallest brace-delimited block containing all three is the
   construct's -- which also contains the staging loop's line, one nesting level in. The exact lines
   name the update alone, which only the accumulator loop carries. *)
let anchor_precedence_probe () =
  (* Line 4 declares the accumulator, line 10 updates it and line 13 stores it, all three carrying
     the row's tensor-derived name; line 7 is the staging copy's, which no anchor pattern names. *)
  let source =
    String.concat ~sep:"\n"
      [
        "int f(void) {";
        "  " ^ Ir.C_syntax.main_logic_marker;
        "  { /* one generated reduction */";
        "    float acc_dot_bf16[K];";
        "    for (int i = 0; i < N; ++i) {";
        "      for (int lane = 0; lane < K; ++lane) {";
        "        stage[lane] = bfloat16_to_single(raw[i][lane]);";
        "      }";
        "      for (int k = 0; k < K; ++k) {";
        "        acc_dot_bf16[k] = ocannl_fma(acc_dot_bf16[k], stage[k], wgt[i][k]);";
        "      }";
        "    }";
        "    out_dot_bf16 = ocannl_hsum(acc_dot_bf16);";
        "  }";
        "  return 0;";
        "}";
      ]
  in
  (* [.Li] is the row's own outer loop, [.Lk] its accumulator loop, and [.Lstage] the staging copy
     gcc emitted for line 7 -- inside [.Li], nested beside [.Lk] and shorter than it, which is the
     whole point: [Innermost] prefers whichever candidate is shortest, so admitting [.Lstage] as a
     candidate is admitting it as the answer. Only [.Lk] carries a [.loc] for an exact anchor line;
     [.Li] carries one only by containing [.Lk]. *)
  let asm =
    String.concat ~sep:"\n"
      [
        "\t.file 1 \"/build/census_kernel.c\"";
        "f:";
        ".Li:";
        "\t.loc 1 5 3";
        "\taddq\t$1, %rax";
        ".Lstage:";
        "\t.loc 1 7 9";
        "\tmovdqu\t(%rsi), %xmm3";
        "\tcvtph2ps\t%xmm3, %xmm3";
        "\tjne\t.Lstage";
        ".Lk:";
        "\t.loc 1 10 9";
        "\tvmovups\t(%rdi), %ymm1";
        "\tvfmadd231ps\t(%rdx), %ymm1, %ymm0";
        "\tvmovups\t%ymm0, (%rdi)";
        "\taddq\t$32, %rdi";
        "\taddq\t$32, %rdx";
        "\tcmpq\t%rcx, %rdi";
        "\tjne\t.Lk";
        "\tjne\t.Li";
        "\tret";
      ]
  in
  let patterns = [ "dot_bf16" ] in
  let parsed = Census.parse ~asm ~source_basename:(routine ^ ".c") in
  let read anchor = Census.census_in parsed Census.Fma ~anchor in
  let exact = read (Census.anchor_lines ~source ~patterns) in
  let range = read (Census.anchor_block_lines ~source ~within:(main_logic source) ~patterns) in
  (* Label AND span, so a reading that found the right loop under the wrong edge, or the wrong loop
     under a label rename, is not a pass. *)
  let is c ~label ~span =
    match c with
    | Some (c : Census.t) -> String.equal c.Census.loop_label label && c.Census.span = span
    | None -> false
  in
  Verdict.p "the brace range alone reads the staging loop gcc nested beside the accumulator"
    (is range ~label:".Lstage" ~span:4);
  Verdict.p "the exact source anchor reads the accumulator loop" (is exact ~label:".Lk" ~span:8);
  Verdict.p "a census row takes its exact source anchor ahead of the brace-range fallback"
    (is
       (Census.census_source_in parsed Census.Fma ~source ~patterns ~within:(main_logic source))
       ~label:".Lk" ~span:8)

(* Residual diagnostics use the same classification and selected span as the totals. Classified
   arithmetic, calls and stack traffic must not appear, nor assembly directives or labels. *)
let residual_probe () =
  let profile instructions =
    Census.profile_all Census.Fma ~asm:(String.concat ~sep:"\n" instructions)
  in
  let mixed =
    profile
      [
        ".Lfixture:";
        "\t.loc 1 3 0";
        "\taddps %xmm1, %xmm0";
        "\taddss %xmm1, %xmm0";
        "\tcall fmaf";
        "\tmovq %rax, (%rsp)";
        "\tzzz foo";
        "\tzzz bar";
        "\taaa foo";
      ]
  in
  Verdict.p "residual mnemonics count only unclassified instructions, ordered by frequency"
    (mixed.residual = 3 && String.equal (Census.residual_to_line mixed) "[zzz:2,aaa:1]");
  let crowded =
    profile
      (List.init 10 ~f:(fun i -> Printf.sprintf "\tunknown_%02d foo" (9 - i))
      @ [ "\tunknown_09 bar"; "\tunknown_08 bar" ])
  in
  Verdict.p "residual display breaks frequency ties by mnemonic and bounds the omitted total"
    (crowded.residual = 12
    && String.equal (Census.residual_to_line crowded)
         "[unknown_08:2,unknown_09:2,unknown_00:1,unknown_01:1,unknown_02:1,unknown_03:1,unknown_04:1,unknown_05:1,other:2]"
    );
  Verdict.p "a fully classified listing has an empty residual diagnostic"
    (String.equal (Census.residual_to_line (profile [ "\taddps %xmm1, %xmm0" ])) "[]")

(* {2 Which vector instructions are fused multiply-adds (gh-ocannl-948)}

   [cc_march_census]'s register-tile rows claim that every C-tile update of a k-step is ONE vector
   FMA, reading the [vector_fma_ops] count against the pass's grid. That count has four spellings to
   recognize -- x86's packed FMA3 forms, GAS's aarch64 [fmla] with the arrangement on the registers,
   Apple's with it on the mnemonic, and either one lane-indexed, which is how clang multiplies by a
   splat -- and three look-alikes to refuse: the scalar [vfmadd231ss] and [fmadd s0, s1, s2, s3],
   which a per-lane rendering of the same update leaves behind, and a packed multiply that is not
   fused. Each FMA's register width is summed beside the count, which is how the census tells an
   update the compiler split into halves from one it issued whole. Each listing below holds one of
   each, so an exact count fails both when a real spelling stops counting and when a look-alike
   starts. *)
let fma_probe () =
  let count instructions =
    let c = Census.profile_all Census.Fma ~asm:(String.concat ~sep:"\n" instructions) in
    (c.vector_fma_ops, c.vector_fma_bytes)
  in
  let x86 =
    [
      "\tvfmadd231ps %ymm1, %ymm2, %ymm0";
      "\tvfnmadd213pd %zmm1, %zmm2, %zmm0";
      "\tvfmadd231ss %xmm1, %xmm2, %xmm0";
      "\tvmulps %ymm1, %ymm2, %ymm0";
    ]
  in
  let arm64_gas =
    [
      "\tfmla\tv0.4s, v1.4s, v2.4s";
      "\tfmla\tv3.2s, v1.2s, v2.s[0]";
      "\tfmadd\ts0, s1, s2, s3";
      "\tfmul\tv4.4s, v1.4s, v2.4s";
    ]
  in
  let arm64_apple =
    [
      "\tfmla.4s\tv0, v1, v2";
      "\tfmla.2s\tv3, v1, v2[0]";
      "\tfmadd\ts0, s1, s2, s3";
      "\tfmul.4s\tv4, v1, v2";
    ]
  in
  (* Two vector FMAs per listing, of two different widths, so the width sum fails both when a
     register class stops being read and when two classes read alike. *)
  Verdict.p_all
    "vector FMAs are counted with their register widths in every dialect, and scalar FMAs and \
     packed multiplies are not"
    [
      ("x86", x86, 32 + 64); ("arm64/gas", arm64_gas, 16 + 8); ("arm64/apple", arm64_apple, 16 + 8);
    ]
    ~f:(fun (_, listing, bytes) ->
      let ops, summed = count listing in
      ops = 2 && summed = bytes)

(* {2 Stack traffic, in a loop and outside one (gh-ocannl-1102)}

   A stack reference is a MEMORY access through the stack or frame pointer. gcc omits the frame
   pointer at [-O2] and allocates [%rbp] as an ordinary register, and a bf16 register tile's k-loop
   that loaded into [%ebp] read as a spill until the census asked for the memory operand. The
   listing below holds each x86 form once -- a store and a reload through [%rsp], a frame-pointer
   load, a [push] -- beside two look-alikes, a register [%ebp] and a [popcnt].

   And a memory operand through [%rbp] is a stack reference only where the function made [%rbp] its
   frame pointer: clang at [-O2] keeps a register tile's B-row pointer there, and its loads read as
   spills on every clang x86 tile row until the census asked (gh-ocannl-1103). Three functions in
   one listing tell the cases apart, the frame of the first ending with its [.cfi_endproc]; the
   third sets its frame up the way clang does for mingw, at an offset ([leaq 128(%rsp), %rbp] and
   [.seh_setframe]), whose [%rbp] stores are spills too.

   And a register tile's C-tile load and store are straight-line code, read by attributing
   instructions to source lines ({!Census.attributed_in}) rather than by finding a loop: the
   instruction under a [.loc] belongs to that line until the next [.loc], labels between them
   included, and a [.loc] naming another file or another line ends the attribution. *)
let stack_probe () =
  let stack instructions =
    (Census.profile_all Census.Fma ~asm:(String.concat ~sep:"\n" instructions)).stack_refs
  in
  Verdict.p
    "a memory operand through the stack or frame pointer is a stack reference, a register is not"
    (stack
       [
         "\tmovq %rsp, %rbp";
         "\tvmovdqa %xmm0, (%rsp)";
         "\tmovzwl 4(%rsp), %eax";
         "\tmovq -8(%rbp), %rax";
         "\tpushq %rbx";
         "\tmovzwl (%r14), %ebp";
         "\tsall $16, %ebp";
         "\tpopcntq %rax, %rbx";
       ]
    = 4);
  let frames =
    Census.profile_all Census.Fma
      ~asm:
        (String.concat ~sep:"\n"
           [
             "\t.cfi_startproc";
             "\tpushq %rbp";
             "\tmovq %rsp, %rbp";
             "\tvmovaps %zmm0, -64(%rbp)";
             "\tvmovups -128(%rbp), %zmm1";
             "\tpopq %rbp";
             "\t.cfi_endproc";
             "\t.cfi_startproc";
             "\tvmovups -460(%rbp), %ymm14";
             "\tvpmovzxwd (%rbp), %ymm1";
             "\tvmovaps %ymm2, 32(%rbp)";
             "\t.cfi_endproc";
             "\t.seh_proc g";
             "\tpushq %rbp";
             "\t.seh_pushreg %rbp";
             "\tleaq 128(%rsp), %rbp";
             "\t.seh_setframe %rbp, 128";
             "\tvmovaps %ymm0, -32(%rbp)";
             "\t.seh_endproc";
           ])
  in
  Verdict.p
    "a memory operand through %rbp is a stack reference only in a function that made %rbp its \
     frame pointer"
    (Poly.equal (frames.stack_refs, frames.stack_writes) (7, 4));
  let source = "void f(void) {\n  LOAD;\n  LOOP;\n  STORE;\n}\n" in
  let listing =
    String.concat ~sep:"\n"
      [
        "\t.file 1 \"/build/census_kernel.c\"";
        "\t.file 2 \"/usr/include/other.h\"";
        "f:";
        "\t.loc 1 2 3";
        "\tvmovdqa %xmm0, (%rsp)";
        ".L1:";
        "\tvpmovzxwd (%rsp), %ymm0";
        "\t.loc 1 3 3";
        "\tvfmadd231ps %ymm0, %ymm1, %ymm2";
        "\tjne .L1";
        "\t.loc 2 2 1";
        "\tmovq 8(%rsp), %rax";
        "\t.loc 1 4 3";
        "\tvpextrw $2, %xmm2, 4(%rdi)";
        "\tret";
      ]
  in
  (* Of the references, the ones that store: the value a round trip parks is WRITTEN first, where a
     reload of a spilled invariant only reads. The destination is AT&T's last operand, so a compare
     against a stack slot is a read; aarch64 stores are the [st*] mnemonics. *)
  let writes instructions =
    let c = Census.profile_all Census.Fma ~asm:(String.concat ~sep:"\n" instructions) in
    (c.stack_refs, c.stack_writes)
  in
  Verdict.p "a stack write is a store to the stack in either dialect, a reload or a compare is not"
    (Poly.equal
       (writes
          [
            "\tvmovdqa %xmm0, (%rsp)";
            "\tmovw %cx, 100(%rsp)";
            "\tpushq %rbx";
            "\tvmovdqa -96(%rsp), %ymm7";
            "\tvpmovzxwd 96(%rsp), %ymm0";
            "\tcmpl $0, 8(%rsp)";
            "\tvpextrw $2, %xmm5, 196(%r8)";
          ])
       (6, 3)
    && Poly.equal
         (writes
            [
              "\tstr\tq0, [sp, 16]";
              "\tstp\tx29, x30, [sp, -16]!";
              "\tldr\tq1, [sp, 16]";
              "\tstr\th31, [x7, 192]";
            ])
         (3, 2));
  let parsed = Census.parse ~asm:listing ~source_basename:"census_kernel.c" in
  let edge patterns =
    let c =
      Census.attributed_in parsed Census.Fma ~anchor:(Census.anchor_lines ~source ~patterns)
    in
    (c.instructions, c.stack_refs)
  in
  Verdict.p
    "line attribution reads the instructions under a line's .loc, across a label, and no other \
     line's or file's"
    (Poly.equal (edge [ "LOAD" ]) (2, 2)
    && Poly.equal (edge [ "STORE" ]) (2, 0)
    && Poly.equal (edge [ "LOAD"; "STORE" ]) (4, 2))

(* {2 A load is not scalar FP work (gh-ocannl-1103)}

   clang loads the four fp16 lanes of a 4-lane f32 bridge with [vmovsd] from memory where gcc spells
   the same 8-byte load [vmovq], and the scalar-double suffix read clang's packed [Max]/[Min] fp16
   reductions as scalarized. A scalar move from memory is a load; a scalar STORE is what a
   scalarized loop writes its lanes back with, and scalar arithmetic is what it does to them, so
   both still count. AVX512-FP16 spells its packed conversions with a trailing [x], and AT&T adds an
   operand-width letter after it for a memory source ([vcvtps2phxy]). *)
let scalar_load_probe () =
  let c =
    Census.profile_all Census.Max_min
      ~asm:
        (String.concat ~sep:"\n"
           [
             "\tvmovsd 32(%r8,%r14,2), %xmm5";
             "\tmovss (%rax), %xmm1";
             "\tvmovss %xmm0, 4(%rdi)";
             "\tvmaxss %xmm1, %xmm0, %xmm0";
             "\tvcvtph2psx %xmm5, %xmm9";
             "\tvcvtps2phxx (%rax), %xmm1";
             "\tvcvtps2phxy (%rax), %xmm1";
             "\tvcvtsh2ss %xmm1, %xmm1, %xmm1";
           ])
  in
  Verdict.p
    "a scalar move from memory is a load, not scalar FP work, and an x-suffixed AVX512-FP16 \
     conversion is packed"
    (Poly.equal (c.vector_ops, c.scalar_fp_ops) (3, 3))

(* GCC derives [-dumpbase] and [-dumpdir] from the OUTPUT filename, sometimes with the source
   extension or no extension, so neither original probe path names it. *)
let compilation_plan_probe () =
  let plan ~src ~asm ~cwd =
    Printf.sprintf
      "cc1 -O2 -dumpdir %s. -dumpbase %s.c -dumpbase-ext .c %s -o %s -I/sdk/include \
       -fdebug-compilation-dir=%s -dumpdir %s/\n\
       COLLECT_GCC_OPTIONS='-dumpdir' '%s/'\n\
       cc1 -dumpdir \"%s/\""
      (Stdlib.Filename.remove_extension asm)
      (Stdlib.Filename.basename (Stdlib.Filename.remove_extension asm))
      src asm cwd (Stdlib.Filename.dirname asm) (Stdlib.Filename.dirname asm)
      (Stdlib.Filename.dirname asm)
  in
  let normalized ?(flags = "-O2") ?(sdk = "/sdk/include") suffix =
    let dir = "/tmp/probe " ^ suffix ^ "/" in
    let src = dir ^ "ocannl_census_plan_source" ^ suffix ^ ".c" in
    let asm = dir ^ "ocannl_census_plan_output" ^ suffix ^ ".s" in
    let cwd = "/work/tree" ^ suffix in
    let out = plan ~src ~asm ~cwd in
    let out = String.substr_replace_all out ~pattern:"-O2" ~with_:flags in
    let out = String.substr_replace_all out ~pattern:"/sdk/include" ~with_:sdk in
    Census.normalize_compilation_plan ~src ~asm ~cwd out
  in
  let first = normalized "aaa" in
  let second = normalized "bbb" in
  Verdict.p "compiler plans ignore probe paths and GCC's derived dump names"
    (String.equal first second);
  Verdict.p "compiler plan normalization retains SDK paths and effective flags"
    ((not (String.equal first (normalized ~flags:"-O3" "aaa")))
    && (not (String.equal first (normalized ~sdk:"/another-sdk/include" "aaa")))
    && not
         (String.equal
            (normalized ~sdk:"/tmp/probe aaa/include" "aaa")
            (normalized ~sdk:"/tmp/probe bbb/include" "aaa")))

(* {2 A failing branch claim names its branches}

   CI's gcc 13.3 attributed a peeled loop's control, [cmpl $1, %r14d; jg], to a select's line, and
   [branchless_select] printed only the count: naming the branch took a recompile on Compiler
   Explorer. A census branch claim that fails now prints each attributed conditional branch with the
   instruction before it and its source line; one that holds prints nothing. The fixture carries a
   select's own branch ([vucomiss; jp]), a counter test set apart, a counter-shaped compare that a
   label separates from the branch after it (a join, whose flags may come from another path, so the
   branch is counted), and a branch on another line, which is not attributed. *)
let branch_explanation_probe () =
  let source = "int f(void) {\n  ACC = SELECT(c, g, 0.0);\n  return 0;\n}\n" in
  let anchor = Census.anchor_lines ~source ~patterns:[ "SELECT" ] in
  let asm =
    String.concat ~sep:"\n"
      [
        "\t.file 1 \"/build/census_kernel.c\"";
        "f:";
        ".L2:";
        "\t.loc 1 2 9";
        "\tvucomiss\t%xmm1, %xmm0";
        "\tjp\t.L3";
        "\tcmpl\t$1, %r14d";
        "\tjg\t.L2";
        "\tcmpl\t$7, %r14d";
        ".L3:";
        "\tjne\t.L2";
        "\t.loc 1 3 3";
        "\tjne\t.L2";
        "\tret";
      ]
  in
  let parsed = Census.parse ~asm ~source_basename:"census_kernel.c" in
  let sites, instructions = Census.conditional_branch_sites parsed ~anchor in
  Verdict.p
    "each branch attributed to a line comes with the instruction before it, a loop counter's test \
     set apart"
    (Poly.equal
       (List.map sites ~f:(fun (s : Census.branch_site) ->
            (s.source_line, s.source_column, s.branch, s.preceding, s.label_between, s.counter_test)))
       [
         (2, Some 9, "jp .L3", Some "vucomiss %xmm1, %xmm0", false, false);
         (2, Some 9, "jg .L2", Some "cmpl $1, %r14d", false, true);
         (2, Some 9, "jne .L2", Some "cmpl $7, %r14d", true, false);
       ]
    && instructions = 6
    && Poly.equal (Census.conditional_branches_in parsed ~anchor) (2, 1, 6));
  (* What a claim prints, captured from a file standing in for stderr. *)
  let explain ~holds =
    let path = Stdlib.Filename.temp_file "ocannl_census_explain_" ".txt" in
    let out = Stdio.Out_channel.create path in
    let result = Census.explain_branch_claim ~out ~source ~prefix:"probe" ~holds sites in
    Stdio.Out_channel.close out;
    let text = Stdio.In_channel.read_all path in
    (try Stdlib.Sys.remove path with _ -> ());
    (result, text)
  in
  let failed, printed = explain ~holds:false in
  Stdio.eprintf "asm_census_cases: a failing branch claim prints:\n%s" printed;
  let printed_lines = String.split_lines printed in
  Verdict.p
    "a failing branch claim prints each branch with the instruction before it and its source line, \
     off the golden"
    ((not failed)
    && List.length printed_lines = 3
    && List.for_all printed_lines ~f:(fun l ->
        String.is_suffix l ~suffix:"(not part of the golden)"
        && String.is_substring l ~substring:"line 2:9"
        && String.is_substring l ~substring:"ACC = SELECT(c, g, 0.0);")
    && List.for_all2_exn printed_lines
         [
           "jp .L3 after vucomiss %xmm1, %xmm0";
           "jg .L2 after cmpl $1, %r14d";
           "jne .L2 after cmpl $7, %r14d (a label between)";
         ] ~f:(fun l pair -> String.is_substring l ~substring:pair));
  let held, silent = explain ~holds:true in
  Verdict.p "a branch claim that holds prints nothing" (held && String.is_empty silent)

(* {2 GPU dumps (gh-ocannl-1695)}

   Excerpts of real listings, kept in their tools' exact syntax: [nvdisasm -g -c] over [ptxas
   -arch=sm_120 -lineinfo] (CUDA 13.4) and [llvm-objdump -d -l] (LLVM 21, gfx1151) of the gate
   [out[i] = (x[i] == m[i]) ? g[i] : 0.0f] -- spelled short-circuiting, which branches around the
   load, and blended, which selects ([FSEL] / [v_cndmask_b32]). Line 5 of [k.cu] / [k.hip] is the
   select, line 4 the kernel's bounds guard. *)
let gpu_probes () =
  let source = "#\n#\n#\n  if (i < n) {\n    out[i] = SELECT;\n  }\n" in
  let anchor = Census.anchor_lines ~source ~patterns:[ "SELECT" ] in
  let sass_branching =
    String.concat ~sep:"\n"
      [
        "//--------------------- .text.k_eq                --------------------------";
        "\t.section\t.text.k_eq,\"ax\",@progbits";
        ".text.k_eq:";
        "\t//## File \"/tmp/k.cu\", line 4";
        "        /*0060*/                   ISETP.GE.AND P0, PT, R9, UR5, PT ;";
        "        /*0070*/               @P0 EXIT ;";
        "\t//## File \"/tmp/k.cu\", line 5";
        "        /*00d0*/                   LDG.E.CONSTANT R2, desc[UR4][R2.64] ;";
        "        /*00f0*/                   LDG.E.CONSTANT R5, desc[UR4][R4.64] ;";
        "        /*0100*/                   BSSY.RECONVERGENT B0, `(.L_x_4) ;";
        "        /*0130*/                   FSETP.NEU.FTZ.AND P0, PT, R2, R5, PT ;";
        "        /*0140*/               @P0 BRA `(.L_x_5) ;";
        "        /*0170*/                   LDG.E.CONSTANT R11, desc[UR4][R2.64] ;";
        "        /*0190*/                   BSYNC.RECONVERGENT B0 ;";
        "\t//## File \"/tmp/k.cu\", line 7";
        "        /*01b0*/                   EXIT ;";
        "        /*01c0*/                   BRA `(.L_x_6);";
      ]
  in
  let sass_blended =
    String.concat ~sep:"\n"
      [
        ".text.b_eq:";
        "\t//## File \"/tmp/k.cu\", line 5";
        "        /*00e0*/                   LDG.E.CONSTANT R4, desc[UR4][R4.64] ;";
        "        /*0100*/                   LDG.E.CONSTANT R7, desc[UR4][R6.64] ;";
        "        /*0120*/                   LDG.E.CONSTANT R2, desc[UR4][R2.64] ;";
        "        /*0140*/                   FSETP.NEU.FTZ.AND P0, PT, R4, R7, PT ;";
        "        /*0150*/                   FSEL R11, R2, RZ, !P0 ;";
        "        /*0160*/              @!P1 LDG.E.CONSTANT R9, desc[UR4][R2.64] ;";
        "        /*0170*/              @PT BRA `(.L_x_1) ;";
      ]
  in
  let amdgpu_branching =
    String.concat ~sep:"\n"
      [
        "0000000000002600 <k_eq>:";
        "; k_eq():";
        "; /usr/include/hip/amd_detail/amd_hip_runtime.h:264";
        "\ts_load_b32 s3, s[0:1], 0x34                                // 000000002604: F40000C0 \
         F8000034";
        "; /tmp/k.hip:4";
        "\tv_cmpx_gt_i32_e64 s4, v0                                   // 000000002630: D4C4007E \
         00020004";
        "\ts_cbranch_execz 47                                         // 000000002638: BFA5002F \
         <k_eq+0xf8>";
        "; /tmp/k.hip:5";
        "\tglobal_load_b32 v2, v[2:3], off                            // 000000002688: DC520000 \
         027C0002";
        "\tglobal_load_b32 v3, v[4:5], off                            // 000000002690: DC520000 \
         037C0004";
        "\tv_cmp_eq_f32_e32 vcc_lo, v2, v3                            // 00000000269C: 7C240702";
        "\ts_and_saveexec_b32 s4, vcc_lo                              // 0000000026A4: BE84206A";
        "\ts_cbranch_execz 10                                         // 0000000026A8: BFA5000A \
         <k_eq+0xd4>";
        "\tglobal_load_b32 v2, v[2:3], off                            // 0000000026CC: DC520000 \
         027C0002";
        "; /tmp/k.hip:6";
        "\ts_endpgm                                                   // 0000000026F0: BFB00000";
      ]
  in
  let amdgpu_blended =
    String.concat ~sep:"\n"
      [
        "0000000000001f00 <b_eq>:";
        "; /tmp/k.hip:5";
        "\tglobal_load_b32 v2, v[2:3], off                            // 000000001F90: DC520000 \
         027C0002";
        "\tv_cmp_eq_f32_e32 vcc_lo, v2, v3                            // 000000001FAC: 7C240702";
        "\ts_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(VALU_DEP_1)// \
         000000001FB0: BF8700A1";
        "\tv_cndmask_b32_e32 v2, 0, v4, vcc_lo                        // 000000001FB4: 02040880";
        "\ts_branch 3                                                 // 000000001FB8: BFA00003 \
         <b_eq+0xc8>";
      ]
  in
  let census dialect ~basename dump =
    let parsed = Census.parse_gpu dialect ~dump ~source_basename:basename in
    let sites, instructions = Census.gpu_branch_sites parsed ~anchor in
    (List.length sites, instructions, parsed.Census.g_markers)
  in
  Verdict.p "a GPU census anchor is the select's line alone"
    (Set.equal anchor (Set.singleton (module Int) 5));
  Verdict.p
    "SASS: the branch around a gate's load is counted, the bounds guard's exit and the \
     unconditional trap are not"
    (Poly.equal (census Census.Sass ~basename:"k.cu" sass_branching) (1, 7, 3));
  Verdict.p
    "SASS: a blended select has no branch, a predicated load is no branch, and nor is an [@PT] \
     branch"
    (Poly.equal (census Census.Sass ~basename:"k.cu" sass_blended) (0, 7, 1));
  Verdict.p
    "AMDGPU: the exec-mask skip around a gate's load is counted, the bounds guard's is not, nor a \
     vendor header's line"
    (Poly.equal (census Census.Amdgpu ~basename:"k.hip" amdgpu_branching) (1, 6, 3));
  Verdict.p "AMDGPU: a blended select has no conditional branch ([s_branch] is unconditional)"
    (Poly.equal (census Census.Amdgpu ~basename:"k.hip" amdgpu_blended) (0, 5, 1));
  (* The failures a census must not read as success: line tables naming another file (or none), and
     a listing of nothing. *)
  Verdict.p
    "a listing whose line tables name another source has no markers and no instructions there"
    (Poly.equal (census Census.Sass ~basename:"other.cu" sass_blended) (0, 0, 0)
    && Poly.equal (census Census.Amdgpu ~basename:"other.hip" amdgpu_blended) (0, 0, 0));
  (* A native Windows run's markers: the drive letter's colon is the path's, and a trailing column
     is not the line. *)
  let amdgpu_windows =
    String.concat ~sep:"\n"
      [
        "; C:/checkout/k.hip:5";
        "\ts_and_saveexec_b32 s4, vcc_lo                              // 0000000026A4: BE84206A";
        "\ts_cbranch_execz 10                                         // 0000000026A8: BFA5000A \
         <k_eq+0xd4>";
        "; C:/checkout/k.hip:5:7";
        "\tglobal_load_b32 v2, v[2:3], off                            // 0000000026CC: DC520000 \
         027C0002";
        "; C:/checkout/k.hip:6:1";
        "\ts_endpgm                                                   // 0000000026F0: BFB00000";
      ]
  in
  Verdict.p "AMDGPU: a Windows path's drive letter and a trailing column leave the line read"
    (Poly.equal (census Census.Amdgpu ~basename:"k.hip" amdgpu_windows) (1, 3, 3));
  (* A native Windows run's markers: the drive letter's colon is the path's, and a trailing column
     is not the line. *)
  let amdgpu_windows =
    String.concat ~sep:"\n"
      [
        "; C:/checkout/k.hip:5";
        "\ts_and_saveexec_b32 s4, vcc_lo                              // 0000000026A4: BE84206A";
        "\ts_cbranch_execz 10                                         // 0000000026A8: BFA5000A \
         <k_eq+0xd4>";
        "; C:/checkout/k.hip:5:7";
        "\tglobal_load_b32 v2, v[2:3], off                            // 0000000026CC: DC520000 \
         027C0002";
        "; C:/checkout/k.hip:6:1";
        "\ts_endpgm                                                   // 0000000026F0: BFB00000";
      ]
  in
  Verdict.p "AMDGPU: a Windows path's drive letter and a trailing column leave the line read"
    (Poly.equal (census Census.Amdgpu ~basename:"k.hip" amdgpu_windows) (1, 3, 3));
  (* AIR (gh-ocannl-1828), shaped as [xcrun metal -S -emit-llvm -gline-tables-only] writes it: a
     position is an instruction's [!dbg] reference into metadata at the module's end, the
     subprogram's file a path relative to its directory. The bounds guard's [br i1] is on line 4;
     the select's on line 5, around the arm's load; an inlined [metal_stdlib] helper's branch
     carries the header's location, not the source's; [br label] is unconditional. *)
  let air_metadata =
    [
      "!3 = !DIFile(filename: \"/tmp/k.metal\", directory: \"/tmp\")";
      "!7 = !DIFile(filename: \"checkout/_build/k.metal\", directory: \"/Users/x\")";
      "!8 = !DIFile(filename: \"/toolchain/usr/metal/include/metal/metal_math\", directory: \
       \"/tmp\")";
      "!10 = distinct !DISubprogram(name: \"k\", scope: !7, file: !7, line: 1, type: !11, \
       scopeLine: 3, flags: DIFlagPrototyped, spFlags: DISPFlagDefinition | DISPFlagOptimized, \
       unit: !2)";
      "!12 = distinct !DISubprogram(name: \"isnan\", scope: !8, file: !8, line: 120, type: !11, \
       unit: !2)";
      "!20 = !DILocation(line: 4, column: 7, scope: !10)";
      "!21 = !DILocation(line: 5, column: 34, scope: !10)";
      "!22 = !DILocation(line: 5, column: 33, scope: !10)";
      "!23 = !DILocation(line: 5, column: 60, scope: !10)";
      "!24 = !DILocation(line: 6, column: 1, scope: !10)";
      "!25 = !DILocation(line: 121, column: 10, scope: !12, inlinedAt: !22)";
    ]
  in
  let air_module body = String.concat ~sep:"\n" ((body @ [ "" ]) @ air_metadata) in
  let air_branching =
    air_module
      [
        "; ModuleID = '/tmp/k.metal'";
        "define void @k(float addrspace(1)* noundef \"air-buffer-no-alias\" %0, i32 %1) \
         local_unnamed_addr #0 !dbg !10 {";
        "  %3 = icmp ult i32 %1, 6, !dbg !20";
        "  br i1 %3, label %4, label %11, !dbg !20";
        "";
        "4:                                                ; preds = %2";
        "  %5 = load float, float addrspace(1)* %0, align 4, !dbg !21, !tbaa !30";
        "  %6 = tail call i1 @air.convert.u.i1.f.f32(float %5) #4, !dbg !22";
        "  %7 = fcmp uno float %5, 0.000000e+00, !dbg !25";
        "  br i1 %7, label %11, label %8, !dbg !25";
        "";
        "8:                                                ; preds = %4";
        "  br i1 %6, label %9, label %11, !dbg !22";
        "";
        "9:                                                ; preds = %8";
        "  %10 = load float, float addrspace(1)* %0, align 4, !dbg !23, !tbaa !30";
        "  br label %11, !dbg !22";
        "";
        "11:                                               ; preds = %2, %4, %8, %9";
        "  %12 = phi float [ %10, %9 ], [ 0.000000e+00, %8 ], [ 0.000000e+00, %4 ]";
        "  ret void, !dbg !24";
        "}";
        "";
        "declare i1 @air.convert.u.i1.f.f32(float) local_unnamed_addr #1";
      ]
  in
  let air_blended =
    air_module
      [
        "define void @k(float addrspace(1)* noundef %0, i32 %1) local_unnamed_addr #0 !dbg !10 {";
        "  %3 = load float, float addrspace(1)* %0, align 4, !dbg !21, !tbaa !30";
        "  %4 = fcmp ogt float %3, 0.000000e+00, !dbg !22";
        "  %5 = select i1 %4, float %3, float 0.000000e+00, !dbg !22";
        "  store float %5, float addrspace(1)* %0, align 4, !dbg !23, !tbaa !30";
        "  br label %6, !dbg !22";
        "";
        "6:                                                ; preds = %2";
        "  ret void, !dbg !24";
        "}";
      ]
  in
  Verdict.p
    "AIR: the branch around a gate's load is counted, the bounds guard's is not, nor an inlined \
     header's"
    (Poly.equal (census Census.Air ~basename:"k.metal" air_branching) (1, 5, 8));
  Verdict.p "AIR: a [select] is no branch, and nor is an unconditional [br label]"
    (Poly.equal (census Census.Air ~basename:"k.metal" air_blended) (0, 5, 6));
  (* LLVM prints a [switch] over several lines, its [!dbg] after the closing bracket. *)
  let air_switch =
    air_module
      [
        "define void @k(i32 %0) local_unnamed_addr #0 !dbg !10 {";
        "  switch i32 %0, label %3 [";
        "    i32 0, label %2";
        "    i32 1, label %2";
        "  ], !dbg !22";
        "";
        "2:                                                ; preds = %1, %1";
        "  br label %3, !dbg !22";
        "";
        "3:                                                ; preds = %1, %2";
        "  ret void, !dbg !24";
        "}";
      ]
  in
  Verdict.p
    "AIR: a [switch] printed over several lines is one branch, at its closing line's location"
    (Poly.equal (census Census.Air ~basename:"k.metal" air_switch) (1, 2, 3));
  Verdict.p "AIR: locations whose subprogram names another source attribute nothing to this one"
    (Poly.equal (census Census.Air ~basename:"other.metal" air_branching) (0, 0, 0));
  Verdict.p "an empty listing has no markers and no instructions"
    (Poly.equal (census Census.Sass ~basename:"k.cu" "") (0, 0, 0)
    && Poly.equal (census Census.Amdgpu ~basename:"k.hip" "") (0, 0, 0)
    && Poly.equal (census Census.Air ~basename:"k.metal" "") (0, 0, 0));
  Verdict.p "a PTX file's target is what ptxas assembles for"
    (Poly.equal
       (Census.ptx_target "//\n.version 9.0\n.target sm_120\n.address_size 64\n")
       (Some "sm_120")
    && Poly.equal (Census.ptx_target ".target sm_90a, debug\n") (Some "sm_90a"));
  (* gh-ocannl-2609: the release a claim scoped to a toolchain reads, from the build lines the 13.1
     and 13.2 toolkits print. *)
  Verdict.p "a ptxas build line names its toolkit release"
    (Poly.equal (Census.cuda_release "Build cuda_13.1.r13.1/compiler.37061995_0") (Some (13, 1))
    && Poly.equal (Census.cuda_release "Build cuda_13.2.r13.2/compiler.37953736_0") (Some (13, 2))
    && Poly.equal (Census.cuda_release "?") None)

let () =
  branch_explanation_probe ();
  gpu_probes ();
  compilation_plan_probe ();
  dialect_probes ();
  anchor_precedence_probe ();
  residual_probe ();
  fma_probe ();
  stack_probe ();
  scalar_load_probe ()
