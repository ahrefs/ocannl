(** Static census of a generated kernel's innermost loops, and the [-march] compile matrix that
    feeds it (gh-ocannl-650).

    Two questions about an emitted kernel are answerable without owning the hardware it targets, and
    neither was answerable by anything in the repository until this module:

    - {b does the guarded arm even compile where its guard is true?} Every [#elif] for a foreign
      target ({!Vector_spelling.vec_fma_builtin}'s AVX-512, AVX512-FP16 and NEON rows) is emitted
      unconditionally and preprocessed away on the build host, so a syntax error, a wrong arity or a
      type mismatch inside one ships silently. gh-ocannl-621 caught exactly that -- gcc's aarch64
      fp16 vector builtin is typed in [__fp16], not the [_Float16] the emission carries -- by
      compiling [build_files/*.c] under seven [-march] flags in a scratch directory that died with
      the session.
    - {b does it compile WELL?} The same sweep was gh-ocannl-621's actual measurement: instructions,
      vector and scalar arithmetic, and stack references in the innermost loop that carries the
      accumulator update. That is a compile-time property, so it needs no hardware either, and it is
      what separates "gcc accepted the arm" from "gcc kept it in registers as one vector operation".

    {1 The two false readings this module is shaped around}

    Re-deriving the census by hand cost gh-ocannl-621 three iterations and two wrong answers, both
    of which a naive implementation reproduces:

    - {b selecting an outer loop.} A reduction kernel nests: the accumulator update sits in the
      innermost loop, and counting an enclosing one dilutes every ratio. {!census} therefore selects
      the {e smallest-span} loop whose body carries the construct being censused, and it identifies
      that construct through DWARF line numbers ([-g] puts [.loc] directives in the assembly) rather
      than by guessing from the instruction mix. {!census_in}'s explicit outer-carrier selector is
      the narrow exception for a construct with its own nested codec loop. The caller supplies the
      source-line set; a loop is a candidate only if its body's [.loc] set meets it.
    - {b counting only the instructions the good outcome produces.} Scoring vector FMAs alone makes
      a fully scalarized loop read as "no FMA loop found" -- a pass, from the failure. So the counts
      are separated ({!counts.vector_ops} against {!counts.scalar_fp_ops} against
      {!counts.libm_calls}) and the SELECTION never consults them: it is anchored on the source, so
      a loop whose combine compiled to nothing but library calls is still found and still censused.
      {!census} answering [None] means the anchor was not reached at all, which callers report as a
      failure rather than as an absence of findings.

    {1 What the counts mean}

    Classification is by mnemonic, from GCC/GAS and Clang assembly output for x86-64 and aarch64:

    - {b vector_ops}: packed-SIMD instructions -- an x86 mnemonic ending in [ps]/[pd]/[ph], a packed
      integer mnemonic, an operand naming [%ymm]/[%zmm], an aarch64 operand in vector-lane form
      ([v0.2d], [q0]), or an aarch64 mnemonic carrying the arrangement instead ([fmla.4s]), which is
      how Apple's assembler spells the same instruction.
    - {b scalar_fp_ops}: an x86 mnemonic ending in [ss]/[sd]/[sh] other than a move from memory (a
      load, whatever its width), or an aarch64 [f...] instruction on a scalar FP register. This is
      the count that gives away SLP scalarization, which leaves no stack traffic behind.
    - {b libm_calls}: a call to the censused class's library function ([fmax]/[fmin] and friends,
      [fma]/[fmaf]). One of these inside a vector loop is the worst outcome of all: an opaque call
      cannot be vectorized at any optimization level or grid size.
    - {b vector_fma_ops}: the subset of [vector_ops] that are fused multiply-adds -- an x86
      [vfmadd]/[vfmsub]/[vfnmadd]/[vfnmsub] family mnemonic on packed operands, an aarch64 [fmla] or
      [fmls] in either dialect's vector form, lane-indexed ([v2.s[0]]) included. It is what says an
      accumulator update stayed ONE vector operation: a register-tiled k-step issues exactly one per
      C-tile register, and a per-lane rendering of the same update issues none (gh-ocannl-948).
    - {b vector_fma_bytes}: those FMAs' register widths, summed ([%xmm]/[%ymm]/[%zmm] = 16/32/64; an
      aarch64 arrangement's 8 or 16; 0 for a width no operand states). Against [vector_fma_ops] this
      tells a whole-width update from one the compiler SPLIT: clang on [-march=x86-64-v4] prefers
      256-bit vectors and legalizes a 64-byte GNU C vector as two [ymm] halves -- twice the FMAs,
      the count of a loop unrolled by two, at half the width each.
    - {b stack_refs}: instructions addressing through the stack or frame pointer -- the spill signal
      gh-ocannl-614 measured. [%rbp] is a frame pointer only in a function that made it one
      ({!frame_pointer_lines}); elsewhere both compilers allocate it as an ordinary register.
    - {b stack_writes}: of those, the ones that WRITE the stack. A value round-tripping through a
      stack slot begins with one, where a reload of a spilled loop invariant does not
      (gh-ocannl-1102).
    - {b residual}: instructions matched by none of those classifiers. Loop-control and integer
      bookkeeping legitimately live there, so it is reported rather than bounded; its purpose is to
      make a newly encountered dialect visible instead of silently returning zeroes. Stderr profiles
      show the eight most frequent residual mnemonics, with spelling breaking frequency ties and
      [other] counting remaining instructions (gh-ocannl-924).

    Both aarch64 spellings are read, because both are compiled in CI and a dialect must not change
    the reading: a count is a fact about the instruction, and the same loop assembled two ways has
    to census the same. Both are exercised in [test/operations/asm_census_cases]'s pure dialect
    probes.

    Moves are the fuzzy edge (an [%xmm] operand does not by itself say whether a [movq] moved a lane
    or a vector), so the mnemonic rule below is deliberately narrow and the counts are reported as a
    profile rather than compared against fitted thresholds. Every claim built on them is an
    inequality that a wrong classification of a move cannot flip. *)

open Base

(** {1 Toolchains} *)

type toolchain = {
  label : string;  (** how the census table names this column, e.g. ["x86-64-v3"] *)
  command : string;  (** the compiler command, possibly a cross compiler *)
  march : string;  (** the [-march=] value, or [""] for the compiler's default target *)
  note : string;  (** what this column is here to exercise, for the skip line *)
}

let flags t = if String.is_empty t.march then "" else "-march=" ^ t.march

(* Compiler invocations go through the shell with output captured to a file, the way [Cc_backend]'s
   own probes do: the exit status is what decides, and the output is only wanted when it is nonzero.
   Paths are quoted -- these sit under the build directory or the system temp directory, either of
   which can contain whitespace. On Windows [Sys.command] runs [cmd.exe /c], which strips the first
   and last quote of a line that starts with one (a quoted tool path such as ["C:\Program
   Files\...\ptxas.exe"]), so the whole line is wrapped in one more pair, as
   [Filename.quote_command] does: the redirection keeps cmd from taking the line verbatim, so it
   strips exactly that added pair. *)
let run_capture cmdline =
  let log = Stdlib.Filename.temp_file "ocannl_census_" ".log" in
  let line = Printf.sprintf "%s > %s 2>&1" cmdline (Stdlib.Filename.quote log) in
  let rc = Stdlib.Sys.command (if Stdlib.Sys.win32 then "\"" ^ line ^ "\"" else line) in
  let out = try Stdio.In_channel.read_all log with _ -> "(unable to read compiler output)" in
  (try Stdlib.Sys.remove log with _ -> ());
  (rc, out)

(** [toolchain_identity t] asks the compiler to identify the whole toolchain it will run: compiler
    build and version, configured target, and installation/configuration details. The result is
    deliberately the complete [-v] response rather than a version parsed from [t.command] or from a
    package name. A caller may digest it, but should not reinterpret it: the toolchain owns the
    identity and a changed answer is what invalidates compiler-derived data. *)
let toolchain_identity t =
  let rc, out = run_capture (Printf.sprintf "%s -v" t.command) in
  if rc = 0 then Ok out else Error out

(** [preprocessed_source t ~opt_level ~source] asks the toolchain for its complete resolved view of
    a translation unit under the target and optimization flags the measured compile uses. This
    includes the exact SDK/header inputs selected by conditional compilation and include-search
    environment, without parsing their versions or paths. *)
let preprocessed_source t ~opt_level ~source =
  let src = Stdlib.Filename.temp_file "ocannl_census_preprocess_" ".c" in
  Stdio.Out_channel.write_all src ~data:source;
  (* [-dD] retains macro definitions as well as declarations: a header or predefined macro can
     change generated assembly without changing any declaration text that survives ordinary
     preprocessing. [-P] removes temp-file line markers, so the probe is stable across runs. *)
  let rc, out =
    run_capture
      (Printf.sprintf "%s %s -O%d -E -P -dD %s" t.command (flags t) opt_level
         (Stdlib.Filename.quote src))
  in
  (try Stdlib.Sys.remove src with _ -> ());
  if rc = 0 then Ok out else Error out

(** Remove only probe-owned path spellings, longest first. GCC derives dump names from the assembly
    stem: [-dumpbase] may append [.c] and [-dumpdir] may append a dot. These names never identify
    compiler inputs, whereas SDK and option paths still do. *)
let normalize_compilation_plan ~src ~asm ~cwd out =
  let spellings path = [ path; String.substr_replace_all path ~pattern:"\\" ~with_:"/" ] in
  let file_paths path marker =
    List.concat_map [ path; Stdlib.Filename.basename path ] ~f:spellings
    |> List.map ~f:(fun path -> (path, marker))
  in
  let replacements =
    file_paths src "<SOURCE>" @ file_paths asm "<ASSEMBLY>"
    @ file_paths (Stdlib.Filename.remove_extension src) "<SOURCE-STEM>"
    @ file_paths (Stdlib.Filename.remove_extension asm) "<ASSEMBLY-STEM>"
    @ List.map (spellings cwd) ~f:(fun path -> (path, "<CWD>"))
    |> List.filter ~f:(fun (path, _) -> not (String.is_empty path))
    |> List.sort ~compare:(fun (a, _) (b, _) -> Int.compare (String.length b) (String.length a))
  in
  (* GCC also prints a directory-only [-dumpdir]. Normalize it only at that option, so an include
     path or a compiler executable under the same root retains its identity. *)
  let out =
    List.fold
      [ Stdlib.Filename.dirname src; Stdlib.Filename.dirname asm ]
      ~init:out
      ~f:(fun out dir ->
        List.fold (spellings dir) ~init:out ~f:(fun out dir ->
            let prefixes =
              List.concat_map [ "-dumpdir"; "'-dumpdir'"; "\"-dumpdir\"" ] ~f:(fun option ->
                  List.map [ ""; "'"; "\"" ] ~f:(fun quote -> option ^ " " ^ quote))
            in
            List.fold prefixes ~init:out ~f:(fun out prefix ->
                String.substr_replace_all out
                  ~pattern:(prefix ^ dir ^ "/")
                  ~with_:(prefix ^ "<DUMP-DIR>/"))))
  in
  List.fold replacements ~init:out ~f:(fun out (pattern, with_) ->
      String.substr_replace_all out ~pattern ~with_)

(** [compilation_plan t ~opt_level ~source] asks the compiler driver to expand the effective
    compilation it would run, including response files, GCC specs, wrapper-injected options and
    target subtools. Probe-local paths are normalized out; they name scratch files rather than an
    input to code generation. *)
let compilation_plan t ~opt_level ~source =
  let src = Stdlib.Filename.temp_file "ocannl_census_plan_" ".c" in
  let asm = Stdlib.Filename.temp_file "ocannl_census_plan_" ".s" in
  Stdio.Out_channel.write_all src ~data:source;
  let rc, out =
    run_capture
      (Printf.sprintf "%s %s -O%d -g -S -### -o %s %s" t.command (flags t) opt_level
         (Stdlib.Filename.quote asm) (Stdlib.Filename.quote src))
  in
  let out = normalize_compilation_plan ~src ~asm ~cwd:(Stdlib.Sys.getcwd ()) out in
  (try Stdlib.Sys.remove src with _ -> ());
  (try Stdlib.Sys.remove asm with _ -> ());
  if rc = 0 then Ok out else Error out

(** [accepts t] is whether this toolchain exists and accepts its [-march]. A column that answers
    [false] must be reported (see [Verdict.skipped]) rather than dropped: a silently missing column
    is indistinguishable from a passing one. *)
let accepts t =
  let src = Stdlib.Filename.temp_file "ocannl_census_probe_" ".c" in
  (* A temp file, NOT [-o /dev/null]: [Sys.command] hands the line to the platform shell, and on
     native Windows there is no [/dev/null] to hand it -- every probe would fail, every column would
     report itself [Verdict.skipped], and the golden would be green having compiled nothing. That is
     the exact failure this module's "a missing column is not a passing one" rule exists to prevent,
     so it must not be reintroduced by the probe that decides which columns exist (AGENTS.md names
     Windows a supported environment). Writing real assembly costs a few kilobytes and is
     portable. *)
  let out = Stdlib.Filename.temp_file "ocannl_census_probe_" ".s" in
  Stdio.Out_channel.write_all src ~data:"int ocannl_census_probe(void) { return 0; }\n";
  let rc, _ =
    run_capture
      (Printf.sprintf "%s %s -S -o %s %s" t.command (flags t) (Stdlib.Filename.quote out)
         (Stdlib.Filename.quote src))
  in
  (try Stdlib.Sys.remove src with _ -> ());
  (try Stdlib.Sys.remove out with _ -> ());
  rc = 0

(** [defines t] is the set of preprocessor macro NAMES this toolchain predefines for its target.

    This is how a column whose ISA its label does not spell out -- the host's own default target,
    which is whatever machine the run landed on -- can still be held to an ISA-scoped claim: the
    compiler is asked what it targets, instead of a hard-coded table asserting what a [-march]
    string implies. It answers for the named columns too, which is strictly better than the table
    was: [-march=x86-64-v3] implying [__FMA__] is gcc's fact to state, not this module's. *)
let defines t =
  let src = Stdlib.Filename.temp_file "ocannl_census_macros_" ".c" in
  Stdio.Out_channel.write_all src ~data:"";
  let _, out =
    run_capture (Printf.sprintf "%s %s -dM -E %s" t.command (flags t) (Stdlib.Filename.quote src))
  in
  (try Stdlib.Sys.remove src with _ -> ());
  String.split_lines out
  |> List.filter_map ~f:(fun l ->
      match String.split_on_chars (String.strip l) ~on:[ ' '; '\t' ] with
      | "#define" :: name :: _ ->
          (* A function-like macro's name ends at its parenthesis. *)
          Some (match String.lsplit2 name ~on:'(' with Some (n, _) -> n | None -> name)
      | _ -> None)
  |> Set.of_list (module String)

(** [compile t ~opt_level ~src_path ~asm_path] compiles [src_path] to assembly, with [-g] so that
    {!census} can anchor on source lines. [Error output] carries the compiler's diagnostics.

    Assembly rather than an object file: [-S] runs the whole front end and code generator, which is
    everything a generated kernel can trip, and it produces the census input in the same invocation.
*)
let compile t ~opt_level ~src_path ~asm_path =
  let rc, out =
    run_capture
      (Printf.sprintf "%s %s -O%d -g -S -o %s %s" t.command (flags t) opt_level
         (Stdlib.Filename.quote asm_path) (Stdlib.Filename.quote src_path))
  in
  if rc = 0 then Ok () else Error out

(** {1 Counting} *)

type op_class = Fma | Max_min

type counts = {
  instructions : int;
  vector_ops : int;
  vector_fma_ops : int;  (** of [vector_ops], the fused multiply-adds *)
  vector_fma_bytes : int;  (** their register widths, summed *)
  scalar_fp_ops : int;
  libm_calls : int;
  stack_refs : int;
  stack_writes : int;  (** of [stack_refs], the ones storing to the stack *)
  residual_mnemonics : (string * int) list;
      (** Exact residual histogram, sorted by descending frequency then mnemonic. Only its profile
          display is bounded; this is diagnostic data, never a compiler-sensitive threshold. *)
  residual : int;
      (** Instructions recognized by none of the classifiers above. This is descriptive rather than
          a failure threshold: ordinary loop-control instructions live here too, but a dialect
          surprise can no longer disappear into passing-looking zeroes. *)
}

type t = { loop_label : string; span : int; counts : counts }

let libm_names = function
  | Fma -> [ "fma"; "fmaf"; "fmal"; "fmaf16" ]
  | Max_min -> [ "fmax"; "fmaxf"; "fmaxl"; "fmaxf16"; "fmin"; "fminf"; "fminl"; "fminf16"; "fdim" ]

(* A GAS line, already stripped of its trailing comment. *)
type line =
  | Label of string
  | Directive of string list
  | Insn of { mnemonic : string; rest : string }

let strip_comment s =
  (* x86 GAS comments start with '#', aarch64 GAS with "//", and Apple's arm64 assembler with ';'.
     None appears inside the operand syntaxes we look at, and compiler-generated assembly writes one
     instruction per line, so ';' is never the statement separator GAS also allows it to be.

     The ';' case is not cosmetic: Apple clang annotates loop headers as [LBB0_7: ; =>This Inner
     Loop Header: Depth=1], and a line that does not END in ':' is not classified as a label, so
     every backward branch to it is discarded and macOS reports no recognizable loops -- the third
     distinct Mach-O detail to silence this census wholesale, after the dot-less labels and the
     checksummed [.file]. *)
  let s =
    match String.substr_index s ~pattern:"//" with Some i -> String.prefix s i | None -> s
  in
  let s = match String.index s ';' with Some i -> String.prefix s i | None -> s in
  match String.index s '#' with Some i -> String.prefix s i | None -> s

let classify_line raw =
  let s = strip_comment raw in
  let trimmed = String.strip s in
  if String.is_empty trimmed then None
  else if
    (not (Char.is_whitespace raw.[0])) && String.is_suffix trimmed ~suffix:":"
    (* A label, including the compiler-internal [.L]/[.LVL]/[.LBB] ones, is written at column 0;
       directives and instructions are indented. *)
  then Some (Label (String.drop_suffix trimmed 1))
  else if String.is_prefix trimmed ~prefix:"." then
    Some
      (Directive
         (String.split_on_chars trimmed ~on:[ ' '; '\t' ]
         |> List.filter ~f:(fun w -> not (String.is_empty w))))
  else
    match String.lsplit2 trimmed ~on:'\t' with
    | Some (m, rest) -> Some (Insn { mnemonic = String.strip m; rest = String.strip rest })
    | None -> (
        match String.lsplit2 trimmed ~on:' ' with
        | Some (m, rest) -> Some (Insn { mnemonic = String.strip m; rest = String.strip rest })
        | None -> Some (Insn { mnemonic = trimmed; rest = "" }))

(* {2 Mnemonic classification}

   [v]-prefixed VEX/EVEX forms are stripped once, and an EVEX mask suffix ([{%k1}], [{z}]) lives in
   the operands rather than the mnemonic, so the suffix test below is on the plain mnemonic. *)

let x86_fp_suffix m =
  let m = if String.is_prefix m ~prefix:"v" then String.drop_prefix m 1 else m in
  let classify m =
    (* [push]/[pop] would otherwise read as scalar-single-precision by their last two characters. *)
    if String.is_prefix m ~prefix:"push" || String.is_prefix m ~prefix:"pop" then None
    else if String.length m < 3 then None
    else
      match String.suffix m 2 with
      | ("ps" | "pd" | "ph") as s -> Some (`Packed, s)
      | ("ss" | "sd" | "sh") as s -> Some (`Scalar, s)
      | _ -> None
  in
  match classify m with
  | Some _ as c -> c
  | None when String.is_prefix m ~prefix:"cvt" ->
      (* A conversion can end in up to two letters past its precision pair: AVX512-FP16's [x]
         ([vcvtph2psx], [vcvtps2phx]) and AT&T's operand-width suffix for a memory operand
         ([vcvtps2phxx], [vcvtps2phxy], [vcvtpd2psy]). Both left gcc's and clang's [sapphirerapids]
         fp16 bridges unclassified. *)
      let width_letter c = List.mem [ 'x'; 'y'; 'z' ] c ~equal:Char.equal in
      let rec strip m n =
        if n = 0 || String.is_empty m || not (width_letter m.[String.length m - 1]) then None
        else
          let m = String.drop_suffix m 1 in
          match classify m with Some _ as c -> c | None -> strip m (n - 1)
      in
      strip m 2
  | None -> None

let packed_integer_mnemonic m =
  let m = if String.is_prefix m ~prefix:"v" then String.drop_prefix m 1 else m in
  String.is_prefix m ~prefix:"movdq"
  || List.exists
       [ "pand"; "pandn"; "por"; "pxor"; "pcmp"; "punpck"; "pblend"; "pshuf"; "pinsr"; "pextr" ]
       ~f:(fun p -> String.is_prefix m ~prefix:p)

let has_substr s ~sub = String.is_substring s ~substring:sub

(* An aarch64 operand in vector-lane form ([v3.2d], [v10.16b]) or a full 128-bit register ([q7]).
   Written as a scan rather than a regex to keep this module's dependencies at [base]. *)
let aarch64_vector_operand rest =
  let n = String.length rest in
  let rec scan i =
    if i >= n then false
    else if Char.equal rest.[i] 'v' && i + 1 < n && Char.is_digit rest.[i + 1] then
      (* v<digits>.<digits><lane letter> *)
      let rec digits j = if j < n && Char.is_digit rest.[j] then digits (j + 1) else j in
      let j = digits (i + 1) in
      if j < n && Char.equal rest.[j] '.' then true else scan j
    else if
      Char.equal rest.[i] 'q'
      && i + 1 < n
      && Char.is_digit rest.[i + 1]
      && (i = 0 || not (Char.is_alphanum rest.[i - 1]))
    then true
    else scan (i + 1)
  in
  scan 0

(* Apple's arm64 assembler writes a NEON instruction's ARRANGEMENT on the mnemonic ([fmla.4s v0, v1,
   v2]) where GAS writes it on the registers ([fmla v0.4s, v1.4s, v2.4s]), so on that dialect
   {!aarch64_vector_operand} sees three plain [v] names and reports nothing. That silences the
   COUNTERS -- not the selection, and not the loop edges, which is why it survived the three earlier
   Mach-O rounds: the loop was found, its span and instruction total were right, and only the
   vector/scalar split read zero. CI's macos-latest leg censused a register-tiled bf16 k-loop of 24
   [fmla.4s], 6 [shll.4s] and 4 [dup.4s] as [vector=0 scalar_fp=0] and failed the vector-majority
   claim on [0 > 0]; the two tile rows beside it PASSED that claim on 3 and 10 instructions the
   [q<n>] and [v<n>.<arr>] rules happened to catch out of 28 and 78 real ones -- a pass arrived at
   from the same blindness (gh-ocannl-752).

   The suffix has to be an arrangement and not merely a dot: aarch64 spells its conditional branches
   [b.ne], and counting those as vector work would make every loop in every listing report at least
   one. *)
let aarch64_arrangements = [ "8b"; "16b"; "4h"; "8h"; "2s"; "4s"; "1d"; "2d" ]

let aarch64_arrangement_mnemonic m =
  match String.rsplit2 m ~on:'.' with
  | Some (_, suffix) -> List.mem aarch64_arrangements suffix ~equal:String.equal
  | None -> false

let aarch64_scalar_fp rest =
  let n = String.length rest in
  let rec scan i =
    if i >= n then false
    else
      let c = rest.[i] in
      if
        (Char.equal c 's' || Char.equal c 'd' || Char.equal c 'h')
        && i + 1 < n
        && Char.is_digit rest.[i + 1]
        && (i = 0 || not (Char.is_alphanum rest.[i - 1]))
      then true
      else scan (i + 1)
  in
  scan 0

let is_vector_insn ~mnemonic ~rest =
  match x86_fp_suffix mnemonic with
  | Some (`Packed, _) -> true
  | Some (`Scalar, _) -> false
  | None ->
      packed_integer_mnemonic mnemonic || has_substr rest ~sub:"%ymm" || has_substr rest ~sub:"%zmm"
      || aarch64_arrangement_mnemonic mnemonic
      || aarch64_vector_operand rest

(* An x86 scalar MOVE from memory -- [movss], [movsd], [movsh], VEX-encoded or not -- is a load, and
   its width is all it says: clang loads four fp16 lanes of a vector with [vmovsd] where gcc spells
   the same 8-byte load [vmovq], and counting it as scalar FP read clang's whole-vector fp16
   reductions at [x86-64-v4] and [sapphirerapids] as scalarized (gh-ocannl-1103). What a scalarized
   loop does with a lane it loaded is scalar ARITHMETIC, which is still counted. *)
let x86_scalar_load ~mnemonic ~rest =
  let m =
    if String.is_prefix mnemonic ~prefix:"v" then String.drop_prefix mnemonic 1 else mnemonic
  in
  List.mem [ "movss"; "movsd"; "movsh" ] m ~equal:String.equal
  &&
  match String.lsplit2 rest ~on:',' with
  | Some (source, _) -> String.is_substring source ~substring:"("
  | None -> false

let is_scalar_fp_insn ~mnemonic ~rest =
  match x86_fp_suffix mnemonic with
  | Some (`Scalar, _) -> not (x86_scalar_load ~mnemonic ~rest)
  | Some (`Packed, _) -> false
  | None ->
      (* aarch64: an [f...] instruction whose operands are scalar FP registers. [fcmp s0, s0] and
         [fcsel s1, s2, s3, ne] are what a scalarized lane loop leaves behind. An Apple-dialect
         [fmla.4s v0, v1, v2] is excluded by the mnemonic, the way its GAS spelling is excluded by
         the operands: neither count may claim it twice, and it is the packed one. *)
      String.is_prefix mnemonic ~prefix:"f"
      && (not (aarch64_arrangement_mnemonic mnemonic))
      && (not (aarch64_vector_operand rest))
      && aarch64_scalar_fp rest

(* A fused multiply-add mnemonic, whatever its operands: x86's FMA3 [vfmadd231ps] and FMA4
   [vfmaddps] families (the [v] prefix stripped, so the scalar [vfmadd231ss] matches too -- the
   packed test is {!is_vector_insn}'s), and aarch64's [fmla]/[fmls], whose Apple spelling carries
   the arrangement on the mnemonic ([fmla.4s]). aarch64's scalar four-operand [fmadd s0, s1, s2, s3]
   matches the x86 prefix and is then excluded by the vector test, like [vfmadd231ss]. *)
let is_fma_mnemonic mnemonic =
  let m =
    if String.is_prefix mnemonic ~prefix:"v" then String.drop_prefix mnemonic 1 else mnemonic
  in
  let base = match String.lsplit2 m ~on:'.' with Some (b, _) -> b | None -> m in
  List.exists [ "fmadd"; "fmsub"; "fnmadd"; "fnmsub" ] ~f:(fun p -> String.is_prefix base ~prefix:p)
  || List.mem [ "fmla"; "fmls" ] base ~equal:String.equal

(* The width in bytes of a vector instruction's registers: the widest x86 register class an operand
   names, or an aarch64 arrangement on the mnemonic (Apple) or on an operand (GAS) -- [4s], [2d],
   [8h], [16b] are a q register's 16 bytes, [2s], [4h], [8b], [1d] a d register's 8. 0 when nothing
   says, which a caller comparing widths reads as a mismatch rather than as a pass. *)
let vector_bytes_of ~mnemonic ~rest =
  let arrangement_bytes = function
    | "4s" | "2d" | "8h" | "16b" -> Some 16
    | "2s" | "4h" | "8b" | "1d" -> Some 8
    | _ -> None
  in
  let on_operand () =
    String.split_on_chars rest ~on:[ ','; ' '; '\t' ]
    |> List.find_map ~f:(fun w ->
        match String.lsplit2 w ~on:'.' with
        | Some (reg, a)
          when String.length reg > 1
               && Char.equal reg.[0] 'v'
               && String.for_all (String.drop_prefix reg 1) ~f:Char.is_digit ->
            arrangement_bytes a
        | _ -> None)
  in
  if has_substr rest ~sub:"%zmm" then 64
  else if has_substr rest ~sub:"%ymm" then 32
  else if has_substr rest ~sub:"%xmm" then 16
  else
    match Option.bind (String.rsplit2 mnemonic ~on:'.') ~f:(fun (_, a) -> arrangement_bytes a) with
    | Some b -> b
    | None -> Option.value (on_operand ()) ~default:0

(* A memory access through the stack or frame pointer. On x86 that is a memory OPERAND based on
   [%rsp] -- [96(%rsp)], [(%rsp,%rax,4)] -- or on [%rbp] where the enclosing function made it the
   frame pointer ([-8(%rbp)] after [movq %rsp, %rbp]), or an implicit one, [push]/[pop]. Both
   compilers omit the frame pointer at [-O2] and allocate [%rbp]/[%ebp] as a general register, so a
   register operand is no stack traffic ([movzwl (%r14), %ebp] in a bf16 register tile's k-loop read
   as one, gh-ocannl-1102) -- and neither is a memory operand through it where no frame was set up:
   clang keeps a register tile's B-row pointer there ([vmovups -460(%rbp), %ymm14]), which read as a
   spill on every clang x86 register-tile row that touched no stack (gh-ocannl-1103). [~frame] is
   whether [%rbp] is the frame pointer at the instruction's line ({!frame_pointer_lines}). *)
let x86_stack_bases ~frame = "(%rsp" :: "(%esp" :: (if frame then [ "(%rbp"; "(%ebp" ] else [])

(* An aarch64 register operand [sp] or [x29] ahead of a comma: [add x0, sp, 16] takes a stack slot's
   address. Not preceded by a letter, digit or [%], so that x86's [%rsp, %rbp] -- the prologue that
   makes [%rbp] the frame pointer -- is not one. *)
let aarch64_stack_register rest =
  List.exists [ "sp,"; "x29," ] ~f:(fun sub ->
      List.exists (String.substr_index_all rest ~may_overlap:false ~pattern:sub) ~f:(fun i ->
          i = 0
          ||
          let c = rest.[i - 1] in
          not (Char.is_alphanum c || Char.equal c '%')))

let is_stack_ref ~frame ~mnemonic ~rest =
  List.mem [ "push"; "pushq"; "pushl"; "pop"; "popq"; "popl" ] mnemonic ~equal:String.equal
  || List.exists (x86_stack_bases ~frame @ [ "[sp"; "[x29" ]) ~f:(fun p -> has_substr rest ~sub:p)
  || aarch64_stack_register rest

(* A stack reference that stores to the stack: a [push], an x86 instruction whose LAST operand (the
   AT&T destination) is a stack memory operand, other than a compare or test that only reads it, or
   an aarch64 store ([str], [stp], [stur], [st1], ...) addressing through [sp] or [x29]. *)
let is_stack_write ~frame ~mnemonic ~rest =
  let x86_destination () =
    let depth = ref 0 and last = ref 0 in
    String.iteri rest ~f:(fun i c ->
        match c with
        | '(' -> Int.incr depth
        | ')' -> Int.decr depth
        | ',' when !depth = 0 -> last := i + 1
        | _ -> ());
    String.drop_prefix rest !last
  in
  let reads_only =
    List.exists [ "cmp"; "test"; "bt"; "ucomi"; "comi"; "vucomi"; "vcomi"; "vptest"; "ptest" ]
      ~f:(fun prefix -> String.is_prefix mnemonic ~prefix)
  in
  List.mem [ "push"; "pushq"; "pushl" ] mnemonic ~equal:String.equal
  || String.is_prefix mnemonic ~prefix:"st"
     && (has_substr rest ~sub:"[sp" || has_substr rest ~sub:"[x29")
  || (not reads_only)
     && List.exists (x86_stack_bases ~frame) ~f:(fun p -> has_substr (x86_destination ()) ~sub:p)

let call_target ~mnemonic ~rest =
  if String.equal mnemonic "call" || String.equal mnemonic "callq" || String.equal mnemonic "bl"
  then
    let target = String.strip rest in
    let target =
      match String.substr_index target ~pattern:"@" with
      | Some i -> String.prefix target i
      | None -> target
    in
    let target = String.strip target in
    (* Mach-O prefixes every C symbol with an underscore, so a libm call Apple clang leaves in an
       accumulator loop is [callq _fmaxf] and would not match [libm_names]' [fmaxf]. Left
       unstripped, the macOS column reports ZERO libm calls and passes the central gh-ocannl-649
       claim while containing exactly the regression it exists to catch -- a green that checked
       nothing, which is the failure mode this whole test is shaped against. *)
    Some (String.chop_prefix_if_exists target ~prefix:"_")
  else None

(* The aarch64 condition codes, as an explicit list rather than a prefix test, because the mnemonics
   a prefix test would sweep in are the ones that must NOT count: [bl] and [blr] are calls, [br] is
   an indirect jump with no label operand. GNU as accepts both [b.ne] and [bne] and gcc emits the
   SECOND -- which is how this started out recognizing no loop at all on either aarch64 column,
   every anchor reported missing across three widths and two optimization levels (the "no loop
   carried the anchor" reading is a failure precisely so that a gap like this one surfaces as a red
   run rather than as a quiet column of absences). *)
let aarch64_conds =
  [
    "eq";
    "ne";
    "cs";
    "hs";
    "cc";
    "lo";
    "mi";
    "pl";
    "vs";
    "vc";
    "hi";
    "ls";
    "ge";
    "lt";
    "gt";
    "le";
    "al";
  ]

let is_cond mnemonic ~prefix =
  match String.chop_prefix mnemonic ~prefix with
  | Some c -> List.mem aarch64_conds c ~equal:String.equal
  | None -> false

let is_branch ~mnemonic =
  (* x86 conditional and unconditional jumps; aarch64 [b], [b<cc>]/[b.<cc>] and the
     compare-and-branch forms. *)
  String.is_prefix mnemonic ~prefix:"j"
  || String.equal mnemonic "b" || is_cond mnemonic ~prefix:"b." || is_cond mnemonic ~prefix:"b"
  || List.mem [ "cbz"; "cbnz"; "tbz"; "tbnz" ] mnemonic ~equal:String.equal

(* The branch's label operand is its last one ([b .L3], [cbnz w0, .L5], [jne .L2]). It is returned
   UNFILTERED and {!backward_edges} decides whether it names a label, rather than being screened
   here for a leading [.]: that prefix is an ELF-assembler convention, and Apple's assembler spells
   its compiler-local labels [LBB0_9] with no dot at all. Screening on it rejected every branch
   target on Darwin, which does not read as "this ISA is unsupported" -- it reads as a file with no
   loops in it, i.e. every anchor missing at once, on a platform AGENTS.md supports and CI builds.
   The label table is the honest filter: an operand that is not a label is not in it. *)
let branch_target ~rest =
  String.split_on_chars rest ~on:[ ','; ' '; '\t' ]
  |> List.filter ~f:(fun w -> not (String.is_empty w))
  |> List.last

(** {1 Source anchoring} *)

(** [anchor_lines ~source ~patterns] is the set of 1-based line numbers of [source] containing any
    of [patterns]. This is how a caller names the construct to census -- the accumulator combine,
    the FMA update -- without depending on which preprocessor arm the target selected: list a
    substring of every arm and the one that survived is the one whose lines the assembly mentions.
*)
let anchor_lines ~source ~patterns =
  String.split_lines source
  |> List.filter_mapi ~f:(fun i l ->
      if List.exists patterns ~f:(fun p -> has_substr l ~sub:p) then Some (i + 1) else None)
  |> Set.of_list (module Int)

(** [anchor_block_lines ~source ~within ~patterns] is the smallest brace-delimited source range
    containing every line of [within] (1-based line numbers) that holds one of [patterns]. The
    generated-kernel census passes the kernel's statement lines ({!Generated.main_logic_lines}:
    after its main-logic marker, an outlined kernel's parts included), and uses a range rather than
    only the exact matching lines because clang may attribute an inlined conversion to another line
    of the construct. Braces in comments and literals are ignored ({!Generated.brace_intervals}), so
    prose or macro strings cannot silently widen the range.

    An empty [within], an absent anchor, or unbalanced enclosing block returns the empty set.
    Callers already treat an empty anchor as a failed census rather than guessing at a wider range.
*)
let anchor_block_lines ~source ~within ~patterns =
  let lines = String.split_lines source |> Array.of_list in
  let matches =
    Array.filter_mapi lines ~f:(fun i line ->
        if Set.mem within (i + 1) && List.exists patterns ~f:(fun p -> has_substr line ~sub:p) then
          Some i
        else None)
    |> Array.to_list
  in
  match (List.min_elt matches ~compare:Int.compare, List.max_elt matches ~compare:Int.compare) with
  | Some first, Some last ->
      Generated.brace_intervals lines
      |> List.filter ~f:(fun (opening, closing) -> opening <= first && last <= closing)
      |> List.min_elt ~compare:(fun (o1, c1) (o2, c2) -> Int.compare (c1 - o1) (c2 - o2))
      |> Option.value_map
           ~default:(Set.empty (module Int))
           ~f:(fun (opening, closing) ->
             List.range opening (closing + 1)
             |> List.map ~f:(fun zero_based -> zero_based + 1)
             |> Set.of_list (module Int))
  | _ -> Set.empty (module Int)

(** {1 The census itself} *)

(* The DWARF file number standing for [basename]: [.file N "path"] entries name every header the
   kernel included, and an inline function from [math.h] would otherwise contribute anchor lines
   that collide with the kernel's own numbering. *)
let source_file_numbers lines ~basename =
  List.filter_map lines ~f:(function
    | Some (Directive (".file" :: num :: rest)) -> (
        match Int.of_string_opt num with
        | None -> None
        | Some n ->
            (* Every QUOTED field is a candidate path, and any one of them ending in the basename
               settles it. Not [List.last_exn rest]: a [.file] directive has three shapes here --
               [.file N "path"], gcc's two-field [.file 0 "dir" "path"], and clang's [.file 0 "dir"
               "path" md5 0x<digest>] -- and taking the last token reads the DIGEST as the path on
               the third, leaving no file number recognized, hence no anchor line matched, hence
               [census] answering [None] for every row on any clang-based host. Filtering on the
               quote is what tells a path field from the trailing metadata; the checksum and the
               [md5] keyword are unquoted. (A directory containing a space splits into tokens that
               no longer parse as quoted, which costs nothing: the FILENAME field is the one the
               basename test needs, and it is a separate field in every shape.) *)
            let quoted =
              List.filter_map rest ~f:(fun tok ->
                  if String.is_prefix tok ~prefix:"\"" then
                    Some (String.strip tok ~drop:(fun c -> Char.equal c '"'))
                  else None)
            in
            if List.exists quoted ~f:(fun path -> String.is_suffix path ~suffix:basename) then
              Some n
            else None)
    | _ -> None)
  |> Set.of_list (module Int)

let classify_asm asm = String.split_lines asm |> List.map ~f:classify_line |> Array.of_list

(** [frame_pointer_lines lines] is, per line, whether [%rbp] is the frame pointer there: from the
    prologue step that makes it one to the end of that function, as its unwind directives delimit it
    ([.cfi_startproc]/[.cfi_endproc], and mingw's [.seh_proc]/[.seh_endproc]). A function keeps a
    frame to realign its stack for 64-byte spills, say, and sets it up by any of: [movq %rsp, %rbp];
    an offset one, [leaq 128(%rsp), %rbp] (clang for mingw); and the unwind directive that records
    either, [.cfi_def_cfa_register %rbp] (or DWARF register [6]) or [.seh_setframe %rbp, N] -- any
    one suffices, since a form this misses hides the function's spills. A listing without function
    delimiters keeps the frame from the first such line on, which errs toward counting. *)
let frame_pointer_lines lines =
  let frame = ref false in
  let operands rest = String.filter rest ~f:(fun c -> not (Char.is_whitespace c)) in
  let sets_frame = function
    | Directive (".cfi_def_cfa_register" :: reg :: _) ->
        List.mem [ "%rbp"; "6" ] reg ~equal:String.equal
    | Directive (".seh_setframe" :: reg :: _) -> String.is_prefix reg ~prefix:"%rbp"
    | Insn { mnemonic; rest } when List.mem [ "mov"; "movq"; "movl" ] mnemonic ~equal:String.equal
      ->
        List.mem [ "%rsp,%rbp"; "%esp,%ebp" ] (operands rest) ~equal:String.equal
    | Insn { mnemonic; rest } when List.mem [ "lea"; "leaq"; "leal" ] mnemonic ~equal:String.equal
      -> (
        match String.rsplit2 (operands rest) ~on:',' with
        | Some (source, destination) ->
            List.mem [ "%rbp"; "%ebp" ] destination ~equal:String.equal
            && (String.is_substring source ~substring:"(%rsp"
               || String.is_substring source ~substring:"(%esp")
        | None -> false)
    | _ -> false
  in
  Array.map lines ~f:(fun line ->
      (match line with
      | Some (Directive (d :: _))
        when List.mem
               [ ".cfi_startproc"; ".cfi_endproc"; ".seh_proc"; ".seh_endproc" ]
               d ~equal:String.equal ->
          frame := false
      | Some l when sets_frame l -> frame := true
      | _ -> ());
      !frame)

(* Every backward branch is a loop edge; its body is the span from the target label to the branch.
   Nested loops both span an anchor, so the smallest span is the innermost. *)
let backward_edges lines =
  let label_at = Hashtbl.create (module String) in
  Array.iteri lines ~f:(fun i -> function
    | Some (Label l) -> Hashtbl.set label_at ~key:l ~data:i
    | _ -> ());
  Array.foldi lines ~init:[] ~f:(fun i acc -> function
    | Some (Insn { mnemonic; rest }) when is_branch ~mnemonic -> (
        match branch_target ~rest with
        | Some t -> (
            match Hashtbl.find label_at t with Some j when j < i -> (t, j, i) :: acc | _ -> acc)
        | None -> acc)
    | _ -> acc)

type parsed = {
  lines : line option array;
  frame : bool array;  (** {!frame_pointer_lines} of [lines] *)
  edges : (string * int * int) list;  (** (label, body start, backward branch) *)
  files : Set.M(Int).t;  (** the DWARF file numbers naming the censused source *)
}
(** One assembly file, classified once.

    Everything below the line classification -- the loop edges, and the DWARF file numbers standing
    for the kernel's own source -- is a property of the FILE, not of the construct being censused,
    while a run asks about several dozen constructs per file. Parsing per question made the driver
    re-scan every one of a 40000-line listing's lines once per anchor, which was the larger half of
    [test/operations/cc_march_census]'s wall clock once gh-ocannl-752 raised the loop count. Hence
    the split: {!parse} once per compiled file, {!census_in} once per anchor. *)

let parse ~asm ~source_basename =
  let lines = classify_asm asm in
  {
    lines;
    frame = frame_pointer_lines lines;
    edges = backward_edges lines;
    files = source_file_numbers (Array.to_list lines) ~basename:source_basename;
  }

(** [edge_count p] is how many loop edges the branch vocabulary recognized in [p] at all, which is
    what separates the two readings of a {!census_in} answering [None]: this construct was hoisted
    or folded away (some other loop was still found), or {!is_branch} does not know this ISA's
    spelling and no loop in the file was found. The second is a defect in this module and reports
    every anchor missing at once, so it is worth a claim of its own. *)
let edge_count p = List.length p.edges

let loop_edges ~asm = List.length (backward_edges (classify_asm asm))

(* The instruction profile of one span of classified lines. Shared by {!census_in}, which asks it
   about a loop body, and {!profile_all}, which asks it about a whole listing. *)
let count_range lines ~frame op_class ~from_ ~to_ =
  let libm = libm_names op_class in
  let residual_mnemonics = Hashtbl.create (module String) in
  let counts =
    ref
      {
        instructions = 0;
        vector_ops = 0;
        vector_fma_ops = 0;
        vector_fma_bytes = 0;
        scalar_fp_ops = 0;
        libm_calls = 0;
        stack_refs = 0;
        stack_writes = 0;
        residual = 0;
        residual_mnemonics = [];
      }
  in
  for k = from_ to to_ do
    match lines.(k) with
    | Some (Insn { mnemonic; rest }) ->
        let c = !counts in
        let vector = is_vector_insn ~mnemonic ~rest in
        let scalar_fp = is_scalar_fp_insn ~mnemonic ~rest in
        let libm_call =
          match call_target ~mnemonic ~rest with
          | Some t -> List.mem libm t ~equal:String.equal
          | None -> false
        in
        let frame = frame.(k) in
        let stack_ref = is_stack_ref ~frame ~mnemonic ~rest in
        let c = { c with instructions = c.instructions + 1 } in
        let c = if vector then { c with vector_ops = c.vector_ops + 1 } else c in
        let c =
          if vector && is_fma_mnemonic mnemonic then
            {
              c with
              vector_fma_ops = c.vector_fma_ops + 1;
              vector_fma_bytes = c.vector_fma_bytes + vector_bytes_of ~mnemonic ~rest;
            }
          else c
        in
        let c = if scalar_fp then { c with scalar_fp_ops = c.scalar_fp_ops + 1 } else c in
        let c = if libm_call then { c with libm_calls = c.libm_calls + 1 } else c in
        let c = if stack_ref then { c with stack_refs = c.stack_refs + 1 } else c in
        let c =
          if stack_ref && is_stack_write ~frame ~mnemonic ~rest then
            { c with stack_writes = c.stack_writes + 1 }
          else c
        in
        let c =
          if vector || scalar_fp || libm_call || stack_ref then c
          else (
            Hashtbl.update residual_mnemonics mnemonic ~f:(function None -> 1 | Some n -> n + 1);
            { c with residual = c.residual + 1 })
        in
        counts := c
    | _ -> ()
  done;
  {
    !counts with
    residual_mnemonics =
      Hashtbl.to_alist residual_mnemonics
      |> List.sort ~compare:(fun (a, na) (b, nb) ->
          let frequency = Int.compare nb na in
          if frequency = 0 then String.compare a b else frequency);
  }

(** [profile_all op_class ~asm] is the instruction profile of an ENTIRE listing, with no loop
    selection and no source anchoring.

    For a listing that is one small function, which is what a toolchain PROBE compiles: the question
    there is what the compiler made of one expression, and there is no enclosing loop to find. A
    census of a generated kernel wants {!census_in} instead -- counting a whole kernel would average
    every loop in it together. *)
let profile_all op_class ~asm =
  let lines = classify_asm asm in
  count_range lines ~frame:(frame_pointer_lines lines) op_class ~from_:0
    ~to_:(Array.length lines - 1)

type selection = Innermost | Smallest_outer_anchor_carrier

(** [census_in p op_class ~anchor] is a loop of [p] whose body carries a source line in [anchor],
    with that loop's instruction profile. [Innermost], the default, selects the smallest span.
    [Smallest_outer_anchor_carrier] takes the smallest candidate that contains another
    anchor-carrying candidate. The latter reads a vector reduction's immediate accumulator loop
    rather than either its per-lane codec or a more distant compiler loop that happens to share
    source attribution. If no nested pair exists it falls back to the ordinary candidates.

    [None] means no loop carried the anchor -- the construct was hoisted, folded away, or never
    emitted. That is a finding, not an absence of one: report it as a failure. *)
let census_in ?(selection = Innermost) ({ lines; frame; edges = loops; files } : parsed) op_class
    ~anchor =
  let carries (_, j, i) =
    let rec go k =
      if k > i then false
      else
        match lines.(k) with
        | Some (Directive (".loc" :: fno :: lno :: _)) -> (
            match (Int.of_string_opt fno, Int.of_string_opt lno) with
            | Some f, Some l when Set.mem files f && Set.mem anchor l -> true
            | _ -> go (k + 1))
        | _ -> go (k + 1)
    in
    go j
  in
  let candidates = List.filter loops ~f:carries in
  let candidates =
    match selection with
    | Innermost -> candidates
    | Smallest_outer_anchor_carrier ->
        let contains_another =
          List.filter candidates ~f:(fun (_, outer_j, outer_i) ->
              List.exists candidates ~f:(fun (_, j, i) ->
                  (outer_j < j || i < outer_i) && outer_j <= j && i <= outer_i))
        in
        if List.is_empty contains_another then candidates else contains_another
  in
  let best =
    List.min_elt candidates ~compare:(fun (_, j1, i1) (_, j2, i2) ->
        Int.compare (i1 - j1) (i2 - j2))
  in
  Option.map best ~f:(fun (label, j, i) ->
      {
        loop_label = label;
        span = i - j;
        counts = count_range lines ~frame op_class ~from_:j ~to_:i;
      })

(** Prefer exact source anchors; only when none carries a loop, try the smallest enclosing construct
    of the [within] lines ({!anchor_block_lines}). Trying the range eagerly can select unrelated
    compiler loops nested beside the accumulator (gh-ocannl-844). Shared by the real census and its
    pure controls. *)
let census_source_in ?(selection = Innermost) parsed op_class ~source ~patterns ~within =
  let read anchor = census_in ~selection parsed op_class ~anchor in
  match read (anchor_lines ~source ~patterns) with
  | Some _ as profile -> profile
  | None -> read (anchor_block_lines ~source ~patterns ~within)

(** [attributed_in p op_class ~anchor] is the profile of every instruction [p] attributes to a
    source line in [anchor], in a loop or not: the reading for a construct that is not a loop of its
    own, such as the load of a register tile's C-tile before its k-loop and the store after it. An
    instruction belongs to the line of the last [.loc] above it, as in the DWARF line table.
    [instructions = 0] means no instruction was attributed to the lines at all. *)
let attributed_in ({ lines; frame; files; _ } : parsed) op_class ~anchor =
  let current = ref false in
  let attributed =
    Array.map lines ~f:(function
      | Some (Directive (".loc" :: fno :: lno :: _)) as line ->
          (current :=
             match (Int.of_string_opt fno, Int.of_string_opt lno) with
             | Some f, Some l -> Set.mem files f && Set.mem anchor l
             | _ -> false);
          line
      | Some (Insn _) as line when !current -> line
      | Some (Insn _) -> None
      | line -> line)
  in
  count_range attributed ~frame op_class ~from_:0 ~to_:(Array.length attributed - 1)

(** Whether a branch mnemonic is CONDITIONAL: {!is_branch} less the unconditional jumps ([b], [jmp],
    [jmpq]). *)
let is_conditional_branch ~mnemonic =
  is_branch ~mnemonic && not (List.mem [ "b"; "jmp"; "jmpq" ] mnemonic ~equal:String.equal)

(** Whether an instruction compares an INTEGER register with an immediate ([cmpl $3, %r14d] on x86,
    [cmp w3, #3] on AArch64): the shape of a loop's control testing its counter against a constant
    bound, as unrolled and peeled loops do. A select over float data never compiles to it -- its
    test is a floating-point compare, or a test of a boolean computed from one. *)
let is_counter_test ~mnemonic ~rest =
  let operands =
    String.split rest ~on:',' |> List.map ~f:String.strip
    |> List.filter ~f:(fun w -> not (String.is_empty w))
  in
  let int_reg r =
    String.is_prefix r ~prefix:"%r" || String.is_prefix r ~prefix:"%e"
    || (String.is_prefix r ~prefix:"w" || String.is_prefix r ~prefix:"x")
       && String.length r > 1
       && String.for_all (String.drop_prefix r 1) ~f:Char.is_digit
  in
  match (mnemonic, operands) with
  | ("cmp" | "cmpb" | "cmpw" | "cmpl" | "cmpq"), [ imm; reg ] when String.is_prefix imm ~prefix:"$"
    ->
      int_reg reg
  | "cmp", [ reg; imm ] when String.is_prefix imm ~prefix:"#" -> int_reg reg
  | _ -> false

type branch_site = {
  source_line : int;  (** the source line in the anchor the branch is attributed to *)
  source_column : int option;  (** that [.loc]'s column, where it states one *)
  asm_line : int;  (** 1-based, in the listing *)
  branch : string;  (** the conditional branch, mnemonic and operands *)
  preceding : string option;  (** the instruction before it in the listing, labels skipped *)
  label_between : bool;  (** whether a label separates the two *)
  counter_test : bool;  (** set apart as a loop counter's test, rather than counted *)
}
(** One conditional branch {!conditional_branch_sites} attributes to an anchored source line, with
    what a reader needs to tell a construct's own branch from a loop's control DWARF attributed to
    it: the instruction that set its flags (gh-ocannl-1660 identified gcc 13's peeled loop control
    [cmpl $1, %r14d; jg] by recompiling on Compiler Explorer, because the census printed counts
    only). *)

let insn_text ~mnemonic ~rest = if String.is_empty rest then mnemonic else mnemonic ^ " " ^ rest

(** [conditional_branch_sites p ~anchor] is [(sites, instructions)]: every conditional branch [p]
    attributes to a source line in [anchor], in listing order, and how many instructions it
    attributes there at all -- attribution as in {!attributed_in}, by the last [.loc] above an
    instruction. {!conditional_branches_in} is its count. *)
let conditional_branch_sites ({ lines; files; _ } : parsed) ~anchor =
  let current = ref None and sites = ref [] and instructions = ref 0 in
  (* The previous instruction, and whether a label came after it. *)
  let previous = ref None and label_between = ref false in
  Array.iteri lines ~f:(fun k line ->
      (match line with
      | Some (Directive (".loc" :: fno :: lno :: rest)) -> (
          current :=
            match (Int.of_string_opt fno, Int.of_string_opt lno) with
            | Some f, Some l when Set.mem files f && Set.mem anchor l ->
                Some (l, Option.bind (List.hd rest) ~f:Int.of_string_opt)
            | _ -> None)
      | Some (Insn { mnemonic; rest }) -> (
          match !current with
          | Some (source_line, source_column) ->
              Int.incr instructions;
              if is_conditional_branch ~mnemonic then
                let counter_test =
                  (not !label_between)
                  &&
                  match !previous with
                  | Some (mnemonic, rest) -> is_counter_test ~mnemonic ~rest
                  | None -> false
                in
                sites :=
                  {
                    source_line;
                    source_column;
                    asm_line = k + 1;
                    branch = insn_text ~mnemonic ~rest;
                    preceding =
                      Option.map !previous ~f:(fun (mnemonic, rest) -> insn_text ~mnemonic ~rest);
                    label_between = !label_between;
                    counter_test;
                  }
                  :: !sites
          | None -> ())
      | _ -> ());
      match line with
      | Some (Insn { mnemonic; rest }) ->
          previous := Some (mnemonic, rest);
          label_between := false
      | Some (Label _) -> label_between := true
      | Some (Directive _) | None -> ());
  (List.rev !sites, !instructions)

(** [conditional_branches_in p ~anchor] is [(branches, counter_tests, instructions)]: how many
    conditional branch instructions [p] attributes to a source line in [anchor], how many further
    ones it attributes there that test a loop counter, and how many instructions it attributes there
    at all ({!conditional_branch_sites}, counted). The question it answers is whether a construct
    COMPILED to a branch (gh-ocannl-1622: a value select whose arm holds a load), which a loop
    census cannot tell from the loop's own control; the instruction count is there so that a
    construct the compiler folded away, or an anchor naming nothing, reads as [0] instructions
    rather than as a branch-free success.

    A branch whose flags come from the instruction right before it, with no label between, and that
    instruction is {!is_counter_test}, is counted apart (gh-ocannl-1660): DWARF attribution puts a
    loop's control on whatever line the compiler last stepped through, and gcc 13 attributed a
    peeled outer loop's [cmpl $1, %r14d; jg] to a select's line. It reads line-shaped forms only: a
    loop control with a register bound counts as a branch (a false red, never a false green). *)
let conditional_branches_in parsed ~anchor =
  let sites, instructions = conditional_branch_sites parsed ~anchor in
  let counters = List.count sites ~f:(fun s -> s.counter_test) in
  (List.length sites - counters, counters, instructions)

(** [branch_site_to_line ?source s] is one stderr line naming [s]: its source line (and column), the
    branch, the instruction before it, and, given the [source] the listing was compiled from, that
    line's text. *)
let branch_site_to_line ?source s =
  let text =
    Option.bind source ~f:(fun source ->
        List.nth (String.split_lines source) (s.source_line - 1)
        |> Option.map ~f:(fun l -> ": " ^ String.strip l))
  in
  Printf.sprintf "line %d%s, asm line %d: %s after %s%s -- %s%s" s.source_line
    (Option.value_map s.source_column ~default:"" ~f:(Printf.sprintf ":%d"))
    s.asm_line s.branch
    (Option.value s.preceding ~default:"(no instruction)")
    (if s.label_between then " (a label between)" else "")
    (if s.counter_test then "set apart as a loop-counter test" else "counted")
    (Option.value text ~default:"")

(** [explain_branch_claim ?out ?source ~prefix ~holds sites] is [holds], and when it is [false]
    prints every site of [sites] -- each conditional branch with the instruction before it and its
    source line ({!branch_site_to_line}) -- to [out] (stderr by default), one line each behind
    [prefix] and tagged [(not part of the golden)]. A claim that holds prints nothing, so a golden
    cannot depend on what a compiler emitted around it. *)
let explain_branch_claim ?(out = Stdio.stderr) ?source ~prefix ~holds sites =
  if not holds then (
    if List.is_empty sites then
      Stdio.Out_channel.fprintf out
        "%s: no conditional branch on the anchored lines (not part of the golden)\n" prefix;
    List.iter sites ~f:(fun s ->
        Stdio.Out_channel.fprintf out "%s: %s (not part of the golden)\n" prefix
          (branch_site_to_line ?source s));
    Stdio.Out_channel.flush out);
  holds

(** {!census_in} over an assembly listing parsed for this one question. Convenient where a caller
    asks about one construct in one file; a caller asking about many should {!parse} once. *)
let census op_class ~asm ~source_basename ~anchor =
  census_in (parse ~asm ~source_basename) op_class ~anchor

(** At most eight residual mnemonics keep stderr profiles readable, even for codec-heavy loops. The
    remainder counts instructions, not distinct spellings. *)
let residual_to_line counts =
  let shown, omitted = List.split_n counts.residual_mnemonics 8 in
  let entries = List.map shown ~f:(fun (mnemonic, n) -> Printf.sprintf "%s:%d" mnemonic n) in
  let entries =
    if List.is_empty omitted then entries
    else
      entries @ [ Printf.sprintf "other:%d" (List.sum (module Int) omitted ~f:(fun (_, n) -> n)) ]
  in
  "[" ^ String.concat ~sep:"," entries ^ "]"

(** A one-line profile, for the stderr table a census run prints. *)
let to_line
    {
      loop_label;
      span;
      counts =
        {
          instructions;
          vector_ops;
          vector_fma_ops;
          vector_fma_bytes;
          scalar_fp_ops;
          libm_calls;
          stack_refs;
          residual;
          _;
        } as counts;
    } =
  Printf.sprintf
    "%s span=%d insns=%d vector=%d vector_fma=%d (%d bytes) scalar_fp=%d libm_calls=%d stack=%d \
     residual=%d residual_mnemonics=%s"
    loop_label span instructions vector_ops vector_fma_ops vector_fma_bytes scalar_fp_ops libm_calls
    stack_refs residual (residual_to_line counts)

(** {1 GPU machine code (gh-ocannl-1695)}

    The branch question of {!conditional_branch_sites}, asked of a GPU kernel the backend compiled.
    The device compilers are in-process libraries (NVRTC, HIPRTC) whose options a test cannot reach,
    so nothing is re-compiled: the census reads the code object the run produced, which its
    debug-artifact compile carries line tables for ([Compiler_options.nvrtc]'s and [hiprtc]'s
    [?with_line_info]).

    - {b CUDA}: the run's [<routine>.ptx], assembled for the [.target] it names by the toolkit's
      [ptxas] (the driver's JIT does the same at load; the toolkit's version is the reading's
      provenance), then [nvdisasm -g -c]: SASS, each instruction under a
      [//## File "<file>", line <n>] marker.
    - {b HIP}: the run's [<routine>.hsaco], through [llvm-objdump -d -l], each instruction under a
      [; <path>:<n>] marker.
    - {b Metal} (gh-ocannl-1828): the run compiles in process ([newLibraryWithSource:], the OS's
      runtime compiler) and keeps no code object, so this one IS a re-compile, and says so: the
      run's [<routine>.metal] artifact -- byte for byte the source the run handed the runtime --
      through the Metal Toolchain's front end,
      [xcrun -sdk macosx metal -S -emit-llvm -gline-tables-only], under the flags {!metal_cli_flags}
      derives from the run's own [Compiler_options.metal] sequence (language version, math mode,
      function family, logging), at the driver's default optimization level (as [MTLCompileOptions]'
      default). What it reads is AIR, the front end's LLVM IR, each instruction's [!dbg] location
      naming its source line: not the GPU's machine code, which Apple's backend compiler produces
      from AIR unseen, and not necessarily the runtime compiler's own front end, whose version the
      toolchain's need not match. A [br i1] there is the front end keeping a short-circuit; whether
      the GPU backend then predicates it is outside the reading.

    A CONDITIONAL branch is a [BRA] / [BRX] / [JMP] / [JMX] whose guard predicate is not the
    always-true [PT] (a predicated load or arithmetic instruction is not one: that is what an
    if-converted select looks like), and any AMDGPU [s_cbranch_*] -- the exec-mask skip around a
    divergent region included, which is how AMDGPU spells a branch around a load -- and any AIR
    [br i1], [switch], [indirectbr] or [callbr] (an AIR [select] is the branch-free form). Loop
    control is NOT exempted: no GPU dump has yet shown it attributed to a select's line, and a form
    no fixture pins would be filtered unexplained. *)

type gpu_dialect = Sass | Amdgpu | Air

let gpu_dialect_name = function Sass -> "SASS" | Amdgpu -> "AMDGPU" | Air -> "AIR"

(* A GPU instruction listing as [parsed]-like data: per listing line, the source line it is
   attributed to (when the marker names [source_basename]) and the instruction. *)
type gpu_line = { g_source : int option; g_text : string; g_mnemonic : string; g_cond : bool }

type gpu_parsed = {
  g_lines : (int * gpu_line) list;  (** (1-based listing line, instruction), instructions only *)
  g_markers : int;  (** source-line markers naming [source_basename] *)
}

let basename_of s = Stdlib.Filename.basename (String.strip s)

(* [//## File "<path>", line <n>] (possibly followed by [inlined at ...]): the first file and
   line. *)
let sass_marker line =
  let line = String.strip line in
  match String.chop_prefix line ~prefix:"//## File \"" with
  | None -> None
  | Some rest -> (
      match String.lsplit2 rest ~on:'"' with
      | None -> None
      | Some (file, after) -> (
          match String.chop_prefix (String.strip after) ~prefix:", line " with
          | None -> None
          | Some n ->
              let n = String.strip n in
              let digits =
                String.prefix n
                  (Option.value
                     (String.lfindi n ~f:(fun _ c -> not (Char.is_digit c)))
                     ~default:(String.length n))
              in
              Option.map (Int.of_string_opt digits) ~f:(fun l -> (basename_of file, l))))

(* [/*0110*/ @!P0 BRA `(.L_x_2) ;] -> the instruction text without its address. *)
let sass_insn line =
  let s = String.strip line in
  match String.chop_prefix s ~prefix:"/*" with
  | None -> None
  | Some rest -> (
      match String.lsplit2 rest ~on:'*' with
      | Some (addr, after)
        when (not (String.is_empty addr)) && String.for_all addr ~f:Char.is_hex_digit ->
          let body = String.strip (String.chop_prefix_if_exists after ~prefix:"/") in
          let body = String.strip (String.chop_suffix_if_exists body ~suffix:";") in
          if String.is_empty body then None else Some body
      | _ -> None)

let sass_classify body =
  let words = String.split body ~on:' ' |> List.filter ~f:(fun w -> not (String.is_empty w)) in
  let guard, rest =
    match words with
    | w :: rest when String.is_prefix w ~prefix:"@" -> (Some (String.drop_prefix w 1), rest)
    | rest -> (None, rest)
  in
  let mnemonic = match rest with m :: _ -> m | [] -> "" in
  let base = match String.lsplit2 mnemonic ~on:'.' with Some (b, _) -> b | None -> mnemonic in
  let is_branch = List.mem [ "BRA"; "BRX"; "JMP"; "JMX" ] base ~equal:String.equal in
  let always = match guard with None | Some "PT" -> true | Some _ -> false in
  (mnemonic, is_branch && not always)

(* [; /tmp/x.hip:6] (or [:6:3], or [; C:/x.hip:6] on Windows, whose drive letter's colon is the
   path's): the line is the last field, or the one before a trailing column, read from the right so
   no colon of the path splits it; a [; name():] function line is not a marker. *)
let amdgpu_marker line =
  match String.chop_prefix (String.strip line) ~prefix:"; " with
  | None -> None
  | Some rest -> (
      let fields = String.split rest ~on:':' in
      let int_of f = Int.of_string_opt (String.strip f) in
      let file_and_line =
        match List.rev fields with
        | col :: l :: (_ :: _ as file) when Option.is_some (int_of col) && Option.is_some (int_of l)
          ->
            Some (List.rev file, l)
        | l :: (_ :: _ as file) when Option.is_some (int_of l) -> Some (List.rev file, l)
        | _ -> None
      in
      match file_and_line with
      | Some (file, l) when not (String.is_empty (String.concat ~sep:":" file)) ->
          Option.map (int_of l) ~f:(fun n -> (basename_of (String.concat ~sep:":" file), n))
      | _ -> None)

let amdgpu_insn line =
  if String.is_empty line || not (Char.equal line.[0] '\t') then None
  else
    let body = String.strip line in
    let body =
      match String.substr_index body ~pattern:"//" with
      | Some i -> String.strip (String.prefix body i)
      | None -> body
    in
    if String.is_empty body then None else Some body

let amdgpu_classify body =
  let mnemonic = List.hd (String.split body ~on:' ') |> Option.value ~default:"" in
  (mnemonic, String.is_prefix mnemonic ~prefix:"s_cbranch_")

(* A disassembly listing: markers between instructions, each instruction attributed to the line of
   the last marker above it when that marker names [source_basename]. *)
let parse_listing ~marker ~insn ~classify ~dump ~source_basename =
  let current = ref None and markers = ref 0 and out = ref [] in
  List.iteri (String.split_lines dump) ~f:(fun k line ->
      match marker line with
      | Some (file, l) ->
          if String.equal file source_basename then (
            Int.incr markers;
            current := Some l)
          else current := None
      | None -> (
          match insn line with
          | None -> ()
          | Some body ->
              let g_mnemonic, g_cond = classify body in
              out := (k + 1, { g_source = !current; g_text = body; g_mnemonic; g_cond }) :: !out));
  { g_lines = List.rev !out; g_markers = !markers }

(* AIR is textual LLVM IR, whose positions are not markers between instructions but metadata at the
   module's end: an instruction ends [, !dbg !<n>], [!<n> = !DILocation(line: <l>, column: <c>,
   scope: !<s>[, inlinedAt: !<m>])], the scope (a [DISubprogram], [DILexicalBlock] or
   [DILexicalBlockFile]) names [file: !<f>], and [!<f> = !DIFile(filename: "<path>", ...)]. An
   inlined helper's instruction is attributed by its own innermost location, as the SASS and AMDGPU
   markers are: a [metal_stdlib] header's line is not the source's. *)

(* The [<n>] of the first [<key><n>] in [s]. *)
let int_after s ~key =
  Option.bind (String.substr_index s ~pattern:key) ~f:(fun i ->
      let rest = String.drop_prefix s (i + String.length key) in
      Int.of_string_opt
        (String.prefix rest
           (Option.value
              (String.lfindi rest ~f:(fun _ c -> not (Char.is_digit c)))
              ~default:(String.length rest))))

(* [!<n> = [distinct ]!DI<kind>(<fields>)] -> [(n, kind ^ "(" ^ fields)]. *)
let air_metadata_node line =
  match String.chop_prefix line ~prefix:"!" with
  | None -> None
  | Some rest -> (
      match String.lsplit2 rest ~on:'=' with
      | None -> None
      | Some (n, body) -> (
          let body = String.strip body in
          let body = String.chop_prefix_if_exists body ~prefix:"distinct " in
          match (Int.of_string_opt (String.strip n), String.chop_prefix body ~prefix:"!DI") with
          | Some n, Some node -> Some (n, node)
          | _ -> None))

(* An instruction of a function body (two-space indented, inside [define ... {] .. [}]) -> its text,
   its mnemonic (the opcode after any [%x = ]) and whether it branches conditionally. *)
let air_classify body =
  let op =
    match String.lsplit2 body ~on:'=' with
    | Some (lhs, rhs) when String.is_prefix (String.strip lhs) ~prefix:"%" -> String.strip rhs
    | _ -> body
  in
  let mnemonic = List.hd (String.split op ~on:' ') |> Option.value ~default:"" in
  let cond =
    match mnemonic with
    | "br" -> String.is_prefix op ~prefix:"br i1 "
    | "switch" | "indirectbr" | "callbr" -> true
    | _ -> false
  in
  (mnemonic, cond)

let parse_air ~dump ~source_basename =
  let lines = String.split_lines dump in
  let files = Hashtbl.create (module Int)
  and scopes = Hashtbl.create (module Int)
  and locations = Hashtbl.create (module Int) in
  List.iter lines ~f:(fun line ->
      match air_metadata_node line with
      | None -> ()
      | Some (n, node) -> (
          if String.is_prefix node ~prefix:"File(" then
            match String.substr_index node ~pattern:"filename: \"" with
            | Some i -> (
                let rest = String.drop_prefix node (i + String.length "filename: \"") in
                match String.lsplit2 rest ~on:'"' with
                | Some (path, _) -> Hashtbl.set files ~key:n ~data:(basename_of path)
                | None -> ())
            | None -> ()
          else if String.is_prefix node ~prefix:"Location(" then
            match (int_after node ~key:"(line: ", int_after node ~key:"scope: !") with
            | Some l, Some scope -> Hashtbl.set locations ~key:n ~data:(l, scope)
            | _ -> ()
          else
            match int_after node ~key:"file: !" with
            | Some f -> Hashtbl.set scopes ~key:n ~data:f
            | None -> ()));
  let source_line_of dbg =
    Option.bind (Hashtbl.find locations dbg) ~f:(fun (l, scope) ->
        Option.bind (Hashtbl.find scopes scope) ~f:(fun f ->
            match Hashtbl.find files f with
            | Some file when l > 0 && String.equal file source_basename -> Some l
            | _ -> None))
  in
  let in_body = ref false and markers = ref 0 and out = ref [] in
  (* A [switch] prints over several lines -- [switch i32 %x, label %d [], one case per line, then
     [], !dbg !<n>] -- so an instruction whose line ends in [[] is held open, its cases skipped, and
     attributed by the line that closes it. *)
  let open_insn = ref None in
  let emit k body =
    let g_source = Option.bind (int_after body ~key:"!dbg !") ~f:source_line_of in
    if Option.is_some g_source then Int.incr markers;
    let g_mnemonic, g_cond = air_classify body in
    out := (k + 1, { g_source; g_text = body; g_mnemonic; g_cond }) :: !out
  in
  List.iteri lines ~f:(fun k line ->
      if String.is_prefix line ~prefix:"define " then in_body := true
      else if String.equal (String.rstrip line) "}" then in_body := false
      else if !in_body && String.is_prefix line ~prefix:"  " then
        let body = String.strip line in
        match !open_insn with
        | Some (k0, opening) ->
            if String.is_prefix body ~prefix:"]" then (
              open_insn := None;
              emit k0 (opening ^ " " ^ body))
        | None ->
            if (not (String.is_empty body)) && not (String.is_prefix body ~prefix:";") then
              if String.is_suffix body ~suffix:"[" then open_insn := Some (k, body) else emit k body);
  { g_lines = List.rev !out; g_markers = !markers }

(** [parse_gpu dialect ~dump ~source_basename] reads a disassembly listing ([nvdisasm -g -c] or
    [llvm-objdump -d -l] output) or an AIR module ([xcrun metal -S -emit-llvm]): every instruction
    with the source line of [source_basename] the last marker above it names (on AIR, its own [!dbg]
    location; [None] under a marker naming another file, a vendor header's inlined helper say), and
    how many markers named [source_basename] at all (on AIR, how many instructions' locations do) --
    zero means the code object carries no line tables for it, which a caller reports as a failure.
*)
let parse_gpu dialect ~dump ~source_basename =
  match dialect with
  | Air -> parse_air ~dump ~source_basename
  | Sass ->
      parse_listing ~marker:sass_marker ~insn:sass_insn ~classify:sass_classify ~dump
        ~source_basename
  | Amdgpu ->
      parse_listing ~marker:amdgpu_marker ~insn:amdgpu_insn ~classify:amdgpu_classify ~dump
        ~source_basename

(** [gpu_branch_sites p ~anchor] is [(sites, instructions)] as {!conditional_branch_sites} answers
    it: every conditional branch attributed to a line of [anchor], with the instruction before it in
    the listing, and how many instructions are attributed there at all. *)
let gpu_branch_sites p ~anchor =
  let sites = ref [] and instructions = ref 0 and previous = ref None in
  List.iter p.g_lines ~f:(fun (asm_line, g) ->
      (match g.g_source with
      | Some source_line when Set.mem anchor source_line ->
          Int.incr instructions;
          if g.g_cond then
            sites :=
              {
                source_line;
                source_column = None;
                asm_line;
                branch = g.g_text;
                preceding = !previous;
                label_between = false;
                counter_test = false;
              }
              :: !sites
      | _ -> ());
      previous := Some g.g_text);
  (List.rev !sites, !instructions)

(* A tool's file name on this host: Windows executables carry [.exe], which [Sys.file_exists] does
   not supply. *)
let executable_name n = if Stdlib.Sys.win32 then n ^ ".exe" else n

(* The first of [candidates] that exists, else the first [name] the shell finds on [PATH] ([where]
   on Windows, whose [cmd.exe] has no [command -v]; it may list several matches, the first wins). *)
let find_tool ~candidates ~names =
  match List.find candidates ~f:Stdlib.Sys.file_exists with
  | Some p -> Some p
  | None ->
      List.find_map names ~f:(fun n ->
          let lookup = if Stdlib.Sys.win32 then "where " else "command -v " in
          let rc, out = run_capture (lookup ^ Stdlib.Filename.quote n) in
          let p = Option.value_map (List.hd (String.split_lines out)) ~default:"" ~f:String.strip in
          if rc = 0 && not (String.is_empty p) then Some p else None)

let cuda_bin_dirs () =
  (match Stdlib.Sys.getenv_opt "CUDA_PATH" with
    | Some d when not (String.is_empty d) -> [ Stdlib.Filename.concat d "bin" ]
    | _ -> [])
  @ [ "/usr/local/cuda/bin" ]

(* A CUDA toolkit tool, from [CUDA_PATH/bin], [/usr/local/cuda/bin] or [PATH]: the binary a [Sass]
   census runs, which {!ptxas_release} reads too, so a claim scoped to a toolchain is scoped to the
   one the census assembled with. *)
let find_cuda_tool n =
  find_tool
    ~candidates:
      (List.map (cuda_bin_dirs ()) ~f:(fun d -> Stdlib.Filename.concat d (executable_name n)))
    ~names:[ n ]

(* The last line of [ptxas --version], its build ([Build cuda_13.1.r13.1/compiler.37061995_0]): the
   toolkit a [Sass] reading names as its provenance. *)
let ptxas_build ptxas =
  let _, version = run_capture (Printf.sprintf "%s --version" (Stdlib.Filename.quote ptxas)) in
  List.last (String.split_lines version) |> Option.value ~default:"?"

(** [cuda_release build] is the toolkit release, [(major, minor)], a [ptxas --version] build line
    names: [Build cuda_13.1.r13.1/compiler.37061995_0] -> [Some (13, 1)]; [None] where the line
    names none. *)
let cuda_release build =
  Option.bind (String.substr_index build ~pattern:"cuda_") ~f:(fun i ->
      let rest = String.drop_prefix build (i + String.length "cuda_") in
      Option.bind (String.lsplit2 rest ~on:'.') ~f:(fun (major, rest) ->
          let minor =
            Option.value_map
              (String.lfindi rest ~f:(fun _ c -> not (Char.is_digit c)))
              ~default:rest ~f:(String.prefix rest)
          in
          Option.both (Int.of_string_opt major) (Int.of_string_opt minor)))

(** [ptxas_release ()] is the toolkit release ({!cuda_release}) of the [ptxas] a [Sass] census
    assembles with ({!disassemble_gpu}); [None] where there is no [ptxas] or its build line names no
    release. *)
let ptxas_release () =
  Option.bind (find_cuda_tool "ptxas") ~f:(fun p -> cuda_release (ptxas_build p))

(* The distribution's versioned LLVM trees ([/usr/lib/llvm-<N>/bin], Ubuntu's ROCm packaging),
   newest first, after ROCm's own. *)
let llvm_objdump_candidates () =
  let versioned =
    try
      Stdlib.Sys.readdir "/usr/lib" |> Array.to_list
      |> List.filter_map ~f:(fun d ->
          Option.bind (String.chop_prefix d ~prefix:"llvm-") ~f:Int.of_string_opt
          |> Option.map ~f:(fun v -> (v, "/usr/lib/" ^ d ^ "/bin/llvm-objdump")))
      |> List.sort ~compare:(fun (a, _) (b, _) -> Int.compare b a)
      |> List.map ~f:snd
    with Sys_error _ -> []
  in
  [ "/opt/rocm/llvm/bin/llvm-objdump"; "/opt/rocm/lib/llvm/bin/llvm-objdump" ] @ versioned

(* The [.target sm_XX] a PTX file names, as [ptxas -arch] spells it. *)
let ptx_target ptx =
  List.find_map (String.split_lines ptx) ~f:(fun l ->
      match String.split (String.strip l) ~on:' ' |> List.filter ~f:(Fn.non String.is_empty) with
      | ".target" :: t :: _ -> Some (List.hd_exn (String.split t ~on:','))
      | _ -> None)

(** [metal_cli_flags options] is the [xcrun metal] command line's spelling of a
    [Compiler_options.metal] sequence, option for option and in order: the compile options a Metal
    run applies to [MTLCompileOptions], which an AIR census re-compiling its artifact must apply too
    (gh-ocannl-1828). Total over the option type, so a new option is a compile error here, not a
    flag the census silently drops. *)
let metal_cli_flags options =
  List.map options ~f:(function
    | Ir.Compiler_options.Language_version_3_1 -> "-std=metal3.1"
    | Language_version_3_2 -> "-std=metal3.2"
    | Fast_math_enabled true -> "-ffast-math"
    | Fast_math_enabled false -> "-fno-fast-math"
    | Math_mode_safe -> "-fmetal-math-mode=safe"
    | Math_functions_fast -> "-fmetal-math-fp32-functions=fast"
    | Enable_logging -> "-fmetal-enable-logging")

let metal_compiler = "xcrun -sdk macosx metal"

(** [metal_toolchain_version line] is the version number a Metal Toolchain's [--version] line names
    ([Apple metal version 32023.922 (metalfe-32023.922.4)] -> [32023.922]; the backend reports the
    line as its [metal_toolchain] host capability): what a census pinning exact AIR counts pins. *)
let metal_toolchain_version line =
  match String.chop_prefix line ~prefix:"Apple metal version " with
  | Some rest -> List.hd (String.split rest ~on:' ')
  | None -> None

let find_amdgpu_objdump () =
  find_tool ~candidates:(llvm_objdump_candidates ())
    ~names:[ "llvm-objdump"; "llvm-objdump-21"; "llvm-objdump-20"; "llvm-objdump-19" ]

(** [disassemble_gpu dialect ?cuda_arch ~artifact] is the listing of the code object at [artifact]
    (a [.ptx] for [Sass], a [.hsaco] for [Amdgpu]), with the tool chain that produced it, or why
    there is none. [?cuda_arch] is the EXECUTING device's architecture as [ptxas -arch] spells it
    ([sm_120]), which the caller reads from the backend's own device query: the PTX may target an
    older architecture than the device (NVRTC's default, when no kernel marker raises it), and the
    driver's JIT assembles it for the device, so the census does too; absent, the PTX's own
    [.target]. For [Air], [artifact] is the run's [.metal] source, re-compiled under
    [?metal_options], the run's own [Compiler_options.metal] sequence, by the toolchain whose
    version line [?metal_toolchain] is (the Metal backend's [metal_toolchain] host capability), both
    of which it requires. *)
let disassemble_gpu ?cuda_arch ?metal_options ?metal_toolchain dialect ~artifact =
  let q = Stdlib.Filename.quote in
  match dialect with
  | Air -> (
      match (metal_options, metal_toolchain) with
      | None, _ -> Error "an AIR census needs the run's Metal compile options"
      | _, None -> Error ("no Metal Toolchain (" ^ metal_compiler ^ ")")
      | Some options, Some version ->
          let flags =
            String.concat ~sep:" "
              (metal_cli_flags options @ [ "-gline-tables-only"; "-S"; "-emit-llvm" ])
          in
          let ll = Stdlib.Filename.temp_file "ocannl_gpu_census_" ".ll" in
          let rc, out =
            run_capture (Printf.sprintf "%s %s -o %s %s" metal_compiler flags (q ll) (q artifact))
          in
          let dump = try Stdio.In_channel.read_all ll with _ -> "" in
          (try Stdlib.Sys.remove ll with _ -> ());
          if rc <> 0 then Error ("xcrun metal failed: " ^ out)
          else Ok (dump, Printf.sprintf "%s %s (%s)" metal_compiler flags version))
  | Sass -> (
      match (find_cuda_tool "ptxas", find_cuda_tool "nvdisasm") with
      | None, _ | _, None -> Error "no ptxas / nvdisasm (CUDA_PATH/bin, /usr/local/cuda/bin, PATH)"
      | Some ptxas, Some nvdisasm -> (
          let ptx = Stdio.In_channel.read_all artifact in
          let arch, arch_source =
            match cuda_arch with
            | Some a -> (Some a, "the executing device's")
            | None -> (ptx_target ptx, "the PTX's own .target")
          in
          match arch with
          | None -> Error (artifact ^ " names no .target")
          | Some arch ->
              let cubin = Stdlib.Filename.temp_file "ocannl_gpu_census_" ".cubin" in
              let rc, out =
                run_capture
                  (Printf.sprintf "%s -arch=%s -lineinfo -o %s %s" (q ptxas) arch (q cubin)
                     (q artifact))
              in
              if rc <> 0 then (
                (try Stdlib.Sys.remove cubin with _ -> ());
                Error ("ptxas failed: " ^ out))
              else
                let rc, out = run_capture (Printf.sprintf "%s -g -c %s" (q nvdisasm) (q cubin)) in
                (try Stdlib.Sys.remove cubin with _ -> ());
                let version = ptxas_build ptxas in
                if rc <> 0 then Error ("nvdisasm failed: " ^ out)
                else
                  Ok
                    ( out,
                      Printf.sprintf "ptxas -arch=%s (%s; PTX .target %s; %s), nvdisasm -g" arch
                        arch_source
                        (Option.value (ptx_target ptx) ~default:"?")
                        version )))
  | Amdgpu -> (
      match find_amdgpu_objdump () with
      | None -> Error "no llvm-objdump (ROCm's, /usr/lib/llvm-<N>/bin, PATH)"
      | Some objdump ->
          let rc, out = run_capture (Printf.sprintf "%s -d -l %s" (q objdump) (q artifact)) in
          if rc <> 0 then Error ("llvm-objdump failed: " ^ out) else Ok (out, objdump ^ " -d -l"))
