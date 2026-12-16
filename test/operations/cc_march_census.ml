(* The [-march] compile matrix and the kernel-loop census (gh-ocannl-650, gh-ocannl-649,
   gh-ocannl-752, gh-ocannl-844, gh-ocannl-845).

   Emitted kernels are only ever compiled for the build host, so every [#elif] written for a foreign
   target -- {!C_syntax.vec_fma_builtin}'s AVX-512, AVX512-FP16 and NEON rows -- is preprocessed
   away locally and a syntax error, a wrong arity or a type mismatch inside one ships silently.
   gh-ocannl-621 caught exactly that (gcc's aarch64 fp16 vector builtin is typed in [__fp16], not
   the [_Float16] the emission carries) with a shell loop over [build_files/*.c] and seven [-march]
   flags, in a scratch directory that died with the session. This is that loop, as a check.

   The generated [.c] is self-contained -- it includes only libc headers -- so compiling it under an
   arbitrary [-march] needs no hardware and no runtime, only the toolchain. What that buys over and
   above "it compiles" is the {b census} ({!Test_utils.Asm_census}) of the loop carrying each
   accumulator update: also a compile-time property, also needing no hardware, and the thing that
   separates "the compiler accepted the arm" from "the compiler kept it in registers as one vector
   operation". gh-ocannl-621 used it to find the gh-ocannl-614 spill and the scalarization class;
   gh-ocannl-649 used it to find that [Max]/[Min] were worse off than either.

   {1 Why the emission settings come from child processes}

   [Cc_backend]'s vector width binds at module initialization and the numerics policy is a global,
   so one process emits under one setting. The driver therefore re-executes ITSELF once per (vector
   width, fp16 policy) pair, and each child writes the kernel it emitted into a directory the driver
   hands it. Five settings are forced on every child besides those two:

   - [OCANNL_BACKEND=cc], because this is a check about the cc backend's C emission and nothing
   else. The stanza therefore pins its backend rather than declaring [OCANNL_BACKEND], and the
   driver itself never creates a context. - [OCANNL_CC_FP16_ARITHMETIC=native], which is what makes
   the native-fp16 rows REAL on a host that merely has [_Float16] with every operation promoted to
   float (x86 without AVX512-FP16 -- see [Cc_backend]'s three-state probe). Forcing the probe's
   answer changes what is EMITTED, which is the whole subject here, and nothing in this check
   executes a kernel, so the host's inability to run 16-bit arithmetic natively costs nothing. Every
   (precision, lane count) row of {!C_syntax.vec_fma_builtin}'s table is reachable this way. -
   [OCANNL_FP16_ARITHMETIC], the one setting that VARIES between children, because it is what
   decides whether fp16 computes in fp16 (the builtin rows) or in f32 (the bridge pair) -- see the
   fixture header below. - [OCANNL_NARROW_COMPUTE_F32=true], because the narrow-storage rows are
   that path and nothing else; the reason it is pinned rather than declared is argued at the forcing
   site. - [OCANNL_CC_VECTOR_REGISTERS], the register file each width's geometries are fitted to
   ({!census_registers}), so that they are the width's and not the host's: auto would count the
   register file the HOST's flags target (gh-ocannl-1285), while every kernel is compiled for the
   matrix's named targets.

   {1 What the claims are, and what they are not}

   Census counts are host-toolchain facts -- they move with the compiler version and the [-march] --
   so the table goes to [cc_march_census_kernels/<piece>/rows.txt] (stderr carries its path and a
   row count per column) and NOT into the golden. What the goldens hold are inequalities that a
   misclassified move instruction cannot flip:

   - every kernel compiles clean under every accepted target at [-O2] and at [-O3]; - every loop is
   FOUND: a census that answers "no loop carried the anchor" is a failure, because scoring only the
   instructions the good outcome produces is what made a fully scalarized loop read as "no FMA loop
   found" for gh-ocannl-621 -- a pass, arrived at from the failure. For a [Tile_mma] row this claim
   does double duty: its anchor is a name only the register-tiled rendering emits, so a silently
   DECLINED tiling (the gh-ocannl-479 failure mode) reports "no loop"; - no accumulator loop calls
   [fmax]/[fmin]/[fma]. An opaque call cannot be vectorized at any optimization level or grid size,
   and until gh-ocannl-649 the [Max]/[Min] combine compiled to exactly that -- at every [-march] and
   both optimization levels, because gcc will not contract [fmax] into [maxsd] without
   [-ffinite-math-only], those instructions having the wrong NaN behaviour; - no accumulator loop is
   rendered WHOLLY scalar on a target whose ISA has the packed operations it needs, and whose
   rendering set out to be whole-vector in the first place (the two exclusions -- fp8's per-lane
   bridge and the GEBP grid's A splats -- are argued at the claim); - no such loop carries scalar FP
   work AT ALL, which is the same claim sharpened, held over the rows whose storage bridge this
   TOOLCHAIN lowers whole-vector. The two are separate because the sharp reading is not purely a
   fact about the emission: gcc 13.4 lowered the portable fp16 widening bridge one lane at a time on
   [-march=sapphirerapids] where gcc 15.2 lowered it packed, from identical emission, and a golden
   holding the sharp claim over those rows would be pinning a compiler version. Which rows those are
   is asked of the compiler ({!packed_half_widen}), not assumed; - every register-tiled [Tile_mma]
   k-loop does more vector than scalar work where the ISA has an FMA (over its full passes); - and,
   per register-tile GEOMETRY -- the renderer's default and every alternative the sketch seeding
   proposes, full passes and column tails alike (gh-ocannl-948) -- every accumulator update is one
   whole-width vector FMA per k step, and no k-loop whose pass fits the target's vector registers
   references the stack. That last one is gh-ocannl-614's spill, reported by the matrix rather than
   found by an asm read.

   A target the toolchain does not accept is reported with {!Verdict.skipped}, never dropped: a
   silently missing column reads exactly like a passing one. So is a claim whose population a
   toolchain empties.

   {1 The census is a measurement of a COMPILER, and two of them build this repository}

   Every reading above is taken from assembly, so it is a joint fact about the emission and the
   compiler that rendered it, and CI runs two: gcc on ubuntu-latest and clang on macos-latest
   (arm64, where every named x86 [-march] is skipped and the [native] column is the whole matrix).
   Both of the census's inputs turned out to be compiler-dependent in ways a gcc-only box cannot
   see, and both made CI red at gh-ocannl-752 with this box green. So clang is also a column of its
   own on the x86 targets the strict claims cover ([clang/x86-64-v3], [clang/x86-64-v4],
   [clang/sapphirerapids], gh-ocannl-1103), held to the same claims as gcc's: an x86 developer's cc
   compiler may be clang, and a column only its host compiler reaches is one CI's x86 leg never
   runs. The reader explicitly models GCC and Clang output on x86-64 and aarch64; synthetic probes
   carry every assembler dialect below:

   - {b which line the loop's instructions are attributed to}, which is how a row is FOUND. clang
   attributes an inlined function's instructions to the CALLEE's lines, so an exact anchor on a line
   whose only content is a call to a same-kernel conversion carries no [.loc] inside the loop at
   all. Every row tries its exact source lines first and, only when none is carried, falls back to
   the smallest brace-delimited range containing its unique patterns among the generated kernel's
   statements -- after its [Main logic] marker, an outlined kernel's parts included -- in that
   order, because the range also names the compiler's OWN loops inside the construct, and the
   shortest of those is what [Innermost] would then report on the gcc columns that never needed the
   widening. See [asm_census_cases.ml]. - {b whether a whole-vector builtin is lowered
   whole-vector}, which is what the sharp scalarization claim reads -- see {!packed_half_widen}. -
   {b how the assembler SPELLS a packed instruction}, which is what every count reads. Apple's arm64
   dialect carries the arrangement on the mnemonic ([fmla.4s v0, v1, v2]) rather than on the
   registers, and a census blind to that spelling reports a fully packed k-loop as [vector=0
   scalar_fp=0] -- 34 of its 49 instructions invisible -- which is how macos-latest failed the
   vector-majority claim on [0 > 0] over a tile nothing was wrong with. See [asm_census_cases.ml].

   Before claiming a count is zero, ask whether the zero is the emission's, the compiler's, or the
   reader's: every census profile prints a [residual] count of instructions no classifier
   understood. The aarch64 columns need a cross gcc, which installs without root -- [apt-get
   download gcc-<n>-aarch64-linux-gnu cpp-<n>-... binutils- aarch64-linux-gnu libc6-dev-arm64-cross
   linux-libc-dev-arm64-cross libgcc-<n>-dev-arm64-cross] then [dpkg-deb -x] each into one prefix.
   Point [AARCH64_CROSS_GCC] at the resulting [aarch64-linux-gnu-gcc-<n>], or leave it unset and the
   check looks for [aarch64-linux-gnu-gcc] on [PATH]; only the unset form skips an absent compiler,
   a named one that does not compile fails. CI stages gcc 13 this way with
   [tools/ci-aarch64-cross.sh] (gh-ocannl-1120), the oldest of the three majors the claims hold on:
   gcc 13 and 14 failed five that gcc 15 passed until gh-ocannl-1158 fixed the emission (the last
   item of the "no known defects" note below). *)

open Base
open Ocannl.Operation.DSL_modules
module LL = Ir.Low_level
module Tn = Ir.Tnode
module Idx = Ir.Indexing
module Cc_backend = Context.Cc_backend
module Census = Test_utils.Asm_census
module Generated = Test_utils.Generated

(* {1 The emission fixture}

   [Vectorized] accumulation loops and register-tiled [Tile_mma] blocks in one kernel, the census
   telling them apart by anchoring on a substring each one alone carries, through the DWARF line
   numbers [-g] leaves in the assembly. One kernel per emission setting rather than one per loop
   keeps the compile matrix small.

   {2 The three groups of loops (gh-ocannl-650, then gh-ocannl-752)}

   - {b uniform-precision reductions}: a [Max], a [Min] and an FMA dot product, at f32, f64 and fp16
   storage, all with storage precision equal to compute precision. These are gh-ocannl-650's
   original six-then-nine, and they are what reaches {!C_syntax.vec_fma_builtin} and
   {!C_syntax.vec_minmax_builtin}: [vec_bridge] is the identity memcpy for all of them. - {b
   narrow-storage reductions}: the same three combines over bf16, fp8 and fp16 storage computing in
   f32 -- the [narrow_compute_f32] path most real kernels take (gh-ocannl-517). These are the ones
   that reach {!C_syntax.vec_bridge}'s widening and narrowing arms and, at the accumulator's store,
   [Ops.convert_precision]'s bf16/fp8/fp16 codecs. Every one of those is per-(storage, compute)-pair
   preprocessor text or a per-pair builtin, i.e. exactly the shape that is dead on the build host
   unless something forces it into a source. - {b a register-tiled [Tile_mma]}: the RMxRN GEBP grid
   ({!C_syntax.try_register_tile}), a different emission path from the 1xN accumulator fold with its
   own register-allocation behaviour -- and the one that carries the GFLOP/s. Emitted at f32 storage
   (the shipped, hardware-measured configuration) and at a narrow storage, so that the grid's
   [vec_bridge] loads and stores are compiled too.

   {2 Why two emission settings, and how a child knows which it is}

   fp16 is the one narrow format whose compute precision is a POLICY question rather than a fact
   about the format ({!Ir.Numerics.fp16_mode}), and a policy is per process. Under
   [fp16_arithmetic=true] on a native-16-bit target the fp16 rows compute in fp16 -- which is what
   makes {!C_syntax.vec_fma_builtin}'s AVX512-FP16 and ARMv8.2-FP16 rows real -- and under
   [fp16_arithmetic=false] they compute in f32, which is the (fp16, f32) bridge pair and the CPU
   default. Neither is redundant, so the driver emits both, and each child asks
   {!Ir.Numerics.cpu_compute_prec} -- the resolution [Cc_backend.compute_prec] itself defers to --
   which one it is, rather than being told a second time through the environment.

   {2 Extents}

   The reduction extent is a multiple of [chains * lanes] at every width the ladder can pick (4
   chains x up to 32 lanes = 128, and 4096 = 32 * 128), so the serial tail loop has zero trips and
   constant bounds and gcc deletes it. That is not cosmetic: a surviving tail is a SMALLER innermost
   loop mentioning the same array, and the census -- which picks the smallest span carrying the
   anchor -- would then report the tail's profile as the vector loop's.

   The [Tile_mma] block extents are chosen the same way, against the tiling's own geometry: [m] a
   multiple of [rm = 4], and [n = 192] divisible by every [rn * lanes] the cost model can pick at
   these widths, so the tile is its full passes alone and each row names exactly one k-loop. The
   column tails, and every other geometry the tuner would time, are the next section's kernels.

   {2 The register-tile geometry kernels (gh-ocannl-948)}

   The tile above is the renderer's DEFAULT geometry at one site that has no alternatives -- and
   gh-ocannl-614 found the spill at a geometry other than the default: whether gcc keeps the C-tile
   in registers (18 instructions, no stack references) or spills it (279 and 73) is decided by [rm x
   rn x lanes], a dimension no ranking model sees. Since gh-ocannl-619 the tuner times every
   geometry {!Ir.Register_tile.alternatives} seeds, so every one of them is a kernel a timing could
   ship, and a spill in one of them belongs in this matrix rather than in the next asm read.

   So the f32 child also emits one kernel per (site, geometry): the renderer's own
   {!Ir.Register_tile.default} (requested as [None], exactly as a schedule without a geometry leaves
   it) and each alternative (requested by value, as the seeding does), at two sites chosen for what
   their geometries' passes contain at EVERY width of the ladder:

   - [n = 512], gh-ocannl-614's own site: every width's default ends in whole-vector column tail
   passes and the seeding proposes the tail-free width twin beside it; - [n = 99], [3 mod 16] and
   hence [3 mod] every f32 lane count here: every width's default ends in a 3-lane PARTIAL vector --
   the zeroed-register load and width-counted store gh-ocannl-620 made the edge of every tile, which
   the [n = 192] tile deliberately never emits.

   The [n = 99] geometries are emitted a second and third time over bf16 and fp16 STORAGE computing
   in f32 (gh-ocannl-1102), the rows [rt/n99/bf16/...] and [rt/n99/f16w/...]: a narrow partial
   column crosses through {!C_syntax.vec_bridge}'s storage bridges rather than its identity arm,
   which the f32 rows never reach.

   The geometry is a field of the [Tile_mma] statement, not a process-wide setting, so it needs no
   child of its own: the child that owns the width computes the seeds with the same vector width its
   renderer reads, and each geometry gets a routine (hence a source file) of its own so that its
   passes' anchors cannot meet another tile's. A pass is anchored on its B-row load, whose column
   expression is [tmma_j__] in the full passes and the tail's literal first column in the tail pass
   -- the two k-loops of one tile, told apart. The sites hold no row band ([m] is a multiple of
   every seeded [rm]); the child refuses to emit one that does, since a band's k-loop repeats the
   full passes' B-row lines. *)

let extent = 4096
let routine = "census_kernel"

(* The [Tile_mma] block: [m] rows, [n] columns, [k] deep. Small (one C-tile pass at every width) --
   the census is a static reading of the innermost k-loop, so a bigger block buys nothing and costs
   compile time in eight columns. *)
let mma_m = 8
let mma_n = 192
let mma_k = 32

(* The geometry kernels' sites: (name, [n]); [m] and [k] are the tile's above. See the fixture
   header for why these two column counts. *)
let geometry_sites = [ ("n512", 512); ("n99", 99) ]

(* The sites the narrow-storage twins are emitted at: the partial column tail's. *)
let narrow_sites = List.filter geometry_sites ~f:(fun (site, _) -> String.equal site "n99")

(* The compute precision the cc backend resolves a storage precision to under this process's
   numerics policy. Not a second copy of that rule: [Cc_backend.compute_prec] is
   [Numerics.cpu_compute_prec] at the same probe, so a policy change moves both together. *)
let comp_prec p =
  Ir.Numerics.cpu_compute_prec ~native_fp16_arithmetic:(Cc_backend.has_native_fp16_arithmetic ()) p

(** Which emission the loop belongs to. The claims below differ by it, and asking a field is what
    keeps a renamed row from silently changing which claims cover it. *)
type loop_kind =
  | Reduce  (** a [Vectorized] accumulation loop: {!C_syntax.try_vectorize_reduce}'s chain fold *)
  | Tile
      (** the k-loop of a register-tiled [Tile_mma]: {!C_syntax.try_register_tile}'s GEBP grid *)

type tile_pass = Full | Tail

type tile_geometry = {
  site : string;
  tile : Ir.Register_tile.t;
  seeded : bool;
      (** an alternative the sketch seeding proposes, requested by value; [false] for the renderer's
          own default, requested as [None] *)
  pass : tile_pass;
  rows : int;
  cols : int;  (** vector columns of this pass's accumulator grid *)
  partial : bool;  (** whether this pass's last column is a partial vector *)
}
(** Which register-tile pass a [Tile] row is, at which geometry. *)

type kernel_loop = {
  anchors : string list;
      (** substrings of the generated source that only this loop's body carries: the source array
          for a reduction, and for a [Tile_mma] both its A-splat binding and its B-row load.

          A LIST rather than one substring because which of a statement's lines the compiler
          attributes the loop's instructions to is a compiler decision, and the two compilers CI
          builds on disagree. Where a line's only content is a call to a function defined in the
          same kernel -- the bf16 tile's [tmma_as_0__ = bfloat16_to_single(...)] -- gcc attributes
          the inlined body to the CALL SITE and clang attributes it to the CALLEE's lines, so on
          clang no [.loc] for the call site appears anywhere in the k-loop and the row reports "no
          loop carried the anchor". That is what made CI's macos-latest leg red across all three
          widths and both optimization levels (gh-ocannl-752), and clang folding a plain load into
          its use does the same to the f32 tile's [tmma_as_0__ = tmma_a__[...]] under some
          [-march]es. The B-row load survives both: it is a macro (or a [__builtin_memcpy], or at a
          partial width a lane initializer whose every line names the row) whose instructions no
          inliner can move to another line. Listing both keeps the anchor working where either does,
          and every pattern of one loop must still name only that loop's lines -- which is a claim
          of its own below. *)
  op_class : Census.op_class;
  kind : loop_kind;
  what : string;  (** how the census table names the row *)
  store : string;  (** the precision the loop's operands are STORED at *)
  comp : string;
      (** the precision this loop's ARITHMETIC resolved to, which is what an ISA-scoped claim has to
          ask about -- not the storage precision the row's name leads with. Recorded by the child
          that emitted the loop, from the same {!comp_prec} the emission used. *)
  widen : string;
      (** the [Ops.c_convert_precision] prefix that takes this loop's STORAGE precision to its
          COMPUTE precision, and {!field-narrow} the prefix that takes it back. Empty for a
          uniform-precision loop, which converts nothing. Taken from the compiler's own table by the
          child that emitted the loop rather than spelled here: the codec-coverage claim below is
          about whether the emission REACHED that table's entry, and a second copy of the entry
          would make the claim true of itself. *)
  narrow : string;
  geometry : tile_geometry option;
      (** the register-tile geometry and pass a [Tile] row censuses, as the emitting child computed
          it from {!Ir.Register_tile}; [None] for a reduction *)
  edge : string list;
      (** substrings naming the source lines that move a [Tile] pass's PARTIAL C-tile column between
          memory and registers -- its load before the k-loop and its store after it, which no loop
          of their own carries; empty where the pass has no partial column *)
}

let geometry_to_field = function
  | None -> "-"
  | Some { site; tile = { Ir.Register_tile.rm; rn; lanes }; seeded; pass; rows; cols; partial } ->
      Printf.sprintf "%s,%d,%d,%d,%b,%s,%d,%d,%b" site rm rn lanes seeded
        (match pass with Full -> "full" | Tail -> "tail")
        rows cols partial

let geometry_of_field field =
  match String.split field ~on:',' with
  | [ site; rm; rn; lanes; seeded; pass; rows; cols; partial ] ->
      Some
        {
          site;
          tile =
            {
              Ir.Register_tile.rm = Int.of_string rm;
              rn = Int.of_string rn;
              lanes = Int.of_string lanes;
            };
          seeded = Bool.of_string seeded;
          pass = (if String.equal pass "tail" then Tail else Full);
          rows = Int.of_string rows;
          cols = Int.of_string cols;
          partial = Bool.of_string partial;
        }
  | _ -> None

(* The rendered tile's own header names the geometry it rendered ([C_syntax.try_register_tile]); a
   row's label is only true of the measurement if the header agrees with it. *)
let tile_header { Ir.Register_tile.rm; rn; lanes } =
  Printf.sprintf "Tile_mma register tiling: %dx%d C-tile of %d-lane" rm rn lanes

(* Directory handling through the OCaml stdlib rather than [Sys.command "mkdir -p"] / [Sys.command
   "rm -rf"]: those are POSIX shell spellings, and this test has to work on the native Windows
   environment AGENTS.md supports, where neither exists. Same reasoning as the null device in
   {!Test_utils.Asm_census.accepts}. *)
let rec mkdir_p dir =
  if not (Stdlib.Sys.file_exists dir) then (
    let parent = Stdlib.Filename.dirname dir in
    if not (String.equal parent dir) then mkdir_p parent;
    try Stdlib.Sys.mkdir dir 0o755 with Sys_error _ -> ())

let rec rm_rf path =
  if Stdlib.Sys.file_exists path then
    if Stdlib.Sys.is_directory path then (
      Array.iter (Stdlib.Sys.readdir path) ~f:(fun e -> rm_rf (Stdlib.Filename.concat path e));
      try Stdlib.Sys.rmdir path with Sys_error _ -> ())
    else try Stdlib.Sys.remove path with Sys_error _ -> ()

let build (emit_dir : string) =
  Utils.settings.output_debug_files_in_build_directory <- true;
  let backend_name = String.lowercase (Utils.get_global_arg ~arg_name:"backend" ~default:"") in
  (* Into the emit directory before the first artifact: [build_files/<exe>/] is relative to the
     working directory, and the census's pieces run concurrently (gh-ocannl-1502), so in the dune
     action's own directory every child of every piece would share one artifact directory --
     [Generated.init] emptying it under a sibling's compile, and same-named routines overwriting
     each other between a compile and its read. The emit directory is this child's alone. The
     configuration was found at startup, from the action's directory. *)
  Stdlib.Sys.chdir emit_dir;
  Generated.init ~backend_name;
  (* The vector file this child's renderer reads, width and register count, which is what its
     register-tile geometries are ranked and fit against: the seeds below are computed from the same
     value, never restated. *)
  let file = Cc_backend.vector_file_setting () in
  let nodes = ref [] in
  let mk =
    let next = ref 8100 in
    fun ~prec ~dims label ->
      Int.incr next;
      let tn =
        Tn.create (Tn.Specified prec) ~id:!next ~label:(Tn.Label.of_string label)
          ~unpadded_dims:(lazy dims)
          ~padding:(lazy None)
          ()
      in
      Ll_test.materialize tn;
      nodes := tn :: !nodes;
      tn
  in
  let loops = ref [] in
  let add ?geometry ?(edge = []) ~anchors ~op_class ~kind ~what ~store_prec () =
    let compute_prec = comp_prec store_prec in
    loops :=
      {
        anchors;
        op_class;
        kind;
        what;
        store = Ir.Ops.prec_string store_prec;
        comp = Ir.Ops.prec_string compute_prec;
        widen = fst (Ir.Ops.c_convert_precision ~from:store_prec ~to_:compute_prec);
        narrow = fst (Ir.Ops.c_convert_precision ~from:compute_prec ~to_:store_prec);
        geometry;
        edge;
      }
      :: !loops
  in
  (* The register-tile passes of one [Tile_mma] at geometry [tile] over an [mma_m x n] site, as
     {!Ir.Register_tile.coverage} decomposes it: the full passes, then the column tail when there is
     one. *)
  let tile_passes ~site ~seeded ~n (tile : Ir.Register_tile.t) =
    let { Ir.Register_tile.m_full; n_full; tail_widths } =
      Ir.Register_tile.coverage ~m:mma_m ~n tile
    in
    if m_full <> mma_m then
      failwith
        (Printf.sprintf "census site %s: geometry %s leaves a row band of %d rows" site
           (Ir.Register_tile.to_string tile) (mma_m - m_full));
    let g pass ~cols ~partial = { site; tile; seeded; pass; rows = tile.rm; cols; partial } in
    (if n_full > 0 then [ (g Full ~cols:tile.rn ~partial:false, None) ] else [])
    @
    match List.last tail_widths with
    | None -> []
    | Some last ->
        [ (g Tail ~cols:(List.length tail_widths) ~partial:(last < tile.lanes), Some n_full) ]
  in
  (* One (storage precision, row-name tag) group of three reduction loops. [tag] names the row, and
     is also what makes each loop's arrays -- hence its anchor -- unique in the kernel. *)
  let reductions (tag, prec) =
    let da = mk ~prec ~dims:[| extent |] ("dta_" ^ tag) in
    let db = mk ~prec ~dims:[| extent |] ("dtb_" ^ tag) in
    let dacc = mk ~prec ~dims:[| 1 |] ("dtc_" ^ tag) in
    let cell tn = LL.Get (tn, [| Idx.Fixed_idx 0 |]) in
    let at tn s = LL.Get (tn, [| Idx.Iterator s |]) in
    let vloop body =
      let index = Idx.get_symbol () in
      LL.For_loop { index; from_ = 0; to_ = extent - 1; axis = LL.Vectorized; body = body index }
    in
    (* [Max] AND [Min], each at each precision. Emitting only [Max] would leave
       [__builtin_aarch64_fminv4sf]/[fminv2df]/[fminv8hf] in no generated source at all, so the
       whole point of the matrix -- catching a missing builtin, a wrong signature or a broken guard
       in an arm no local hardware selects -- would not reach the [Min] half of
       {!C_syntax.vec_minmax_builtin}. The host runtime test cannot cover them either: it
       preprocesses those arms away. *)
    let minmax op name =
      let src = mk ~prec ~dims:[| extent |] (name ^ "s_" ^ tag) in
      let acc = mk ~prec ~dims:[| 1 |] (name ^ "a_" ^ tag) in
      add
        ~anchors:[ name ^ "s_" ^ tag ]
        ~op_class:Census.Max_min ~kind:Reduce
        ~what:(name ^ "/" ^ tag)
        ~store_prec:prec ();
      vloop (fun i ->
          LL.Set
            {
              tn = acc;
              idcs = [| Idx.Fixed_idx 0 |];
              llsc = LL.Binop (op, (cell acc, prec), (at src i, prec));
              debug = "";
            })
    in
    let max_loop = minmax Ir.Ops.Max "max" in
    let min_loop = minmax Ir.Ops.Min "min" in
    add
      ~anchors:[ "dta_" ^ tag ]
      ~op_class:Census.Fma ~kind:Reduce ~what:("dot/" ^ tag) ~store_prec:prec ();
    let dot_loop =
      vloop (fun j ->
          LL.Set
            {
              tn = dacc;
              idcs = [| Idx.Fixed_idx 0 |];
              llsc = LL.Ternop (Ir.Ops.FMA, (at da j, prec), (at db j, prec), (cell dacc, prec));
              debug = "";
            })
    in
    LL.Seq (max_loop, LL.Seq (min_loop, dot_loop))
  in
  (* One [Tile_mma] block and the scalar micro-kernel it is equivalent to.
     {!Ll_test.optimize_scoped} needs both: [Tile_mma] is minted by schedule transforms AFTER the
     optimization pipeline and [Ir.Low_level.optimize] rejects it outright, so the [raw] twin -- the
     same nodes, reads and writes as a plain [i,j,k] nest -- is what builds the traced store and the
     placements, and the [Tile_mma] form then replaces the schedule wholesale.

     [anchor] is the tile's own A-splat binding, [tmma_as_0__ = <the A element>]. The A element
     carries the storage precision's scalar [convert_precision] spelling, which is what tells two
     tiles in one kernel apart; and the binding name is what keeps a scalar peel, which reads the
     same array through the same conversion into [tmma_acc__], from being the smaller loop the
     census would prefer. Where the tile widens its A column a group of rows at a time
     ({!Ir.C_syntax.vec_widen_rows_macros}), the binding reads the group's row macro and carries the
     conversion as that macro's last argument, so the anchor names the macro instead. *)
  let tile_mma ?tile ?(n = mma_n) ~tag ~prec ~rows () =
    let d = mk ~prec ~dims:[| mma_m; n |] ("mmad_" ^ tag) in
    let a = mk ~prec ~dims:[| mma_m; mma_k |] ("mmaa_" ^ tag) in
    let b = mk ~prec ~dims:[| mma_k; n |] ("mmab_" ^ tag) in
    let i = Idx.get_symbol () and j = Idx.get_symbol () and k = Idx.get_symbol () in
    let lane = Idx.get_symbol () in
    let it s = Idx.Iterator s in
    let fallback =
      let serial index to_ body = LL.For_loop { index; from_ = 0; to_; axis = LL.Serial; body } in
      serial i (mma_m - 1)
      @@ serial j (n - 1)
      @@ serial k (mma_k - 1)
      @@ LL.Set
           {
             tn = d;
             idcs = [| it i; it j |];
             llsc =
               LL.Ternop
                 ( Ir.Ops.FMA,
                   (LL.Get (a, [| it i; it k |]), prec),
                   (LL.Get (b, [| it k; it j |]), prec),
                   (LL.Get (d, [| it i; it j |]), prec) );
             debug = "";
           }
    in
    let origin = [| Idx.Fixed_idx 0; Idx.Fixed_idx 0 |] in
    List.iter rows ~f:(fun (what, anchors, geometry, edge) ->
        add ?geometry ~edge ~anchors ~op_class:Census.Fma ~kind:Tile ~what ~store_prec:prec ());
    (* Lane extent 1: the cc backends render the [Workgroup] axis serially and guard the statement
       with [if (lane == 0)], so a wider lane loop would only wrap the tile in a loop that does
       nothing on all but one trip. *)
    let tile =
      LL.For_loop
        {
          index = lane;
          from_ = 0;
          to_ = 0;
          axis = LL.Workgroup;
          body =
            Ll_test.tile_mma ?tile ~m:mma_m ~n ~k:mma_k ~lane ~d:(d, origin) ~a:(a, origin)
              ~b:(b, origin) fallback;
        }
    in
    (fallback, tile)
  in
  let seq = List.reduce_exn ~f:(fun a b -> LL.Seq (a, b)) in
  (* Which loops this child emits is decided by what its numerics policy resolves fp16 to -- see the
     fixture's header. The f32/f64 rows and the narrow bf16/fp8 ones do not depend on that policy,
     so they are emitted once, by the native-fp16 child, rather than compiled twice in eight
     columns. *)
  let native_fp16 = Ir.Ops.equal_prec (comp_prec Ir.Ops.half) Ir.Ops.half in
  (* The head of a narrow tile's A-splat binding at the lane count its default geometry renders: the
     row macro where the renderer widens the A column by row groups, the scalar conversion
     otherwise. *)
  let a_binding store_prec ~scalar =
    let comp = comp_prec store_prec in
    let lanes =
      Option.map
        (Ir.Register_tile.default ~file ~elt_bytes:(Ir.Ops.prec_in_bytes comp) ~m:mma_m ~n:mma_n)
        ~f:(fun t -> t.Ir.Register_tile.lanes)
    in
    match
      Option.bind lanes ~f:(fun lanes ->
          Ir.C_syntax.vec_widen_rows_macros ~store_prec ~prec:comp ~lanes)
    with
    | Some (_, row) -> row ^ "("
    | None -> scalar
  in
  let reduction_groups, tiles =
    if native_fp16 then
      ( [
          ("f32", Ir.Ops.single);
          ("f64", Ir.Ops.double);
          ("f16", Ir.Ops.half);
          ("bf16", Ir.Ops.bfloat16);
          ("fp8", Ir.Ops.fp8);
        ],
        [
          (* Identity bridges, f32 arithmetic: the shipped configuration. *)
          ( "f32",
            Ir.Ops.single,
            [ "float tmma_as_0__ = tmma_a__"; "__builtin_memcpy(&tmma_b_0__, &tmma_b__[" ] );
          (* The widening bridge inside the grid: the A splat converts per element, the B rows and
             the C tile cross through [vec_bridge]'s bf16 arms. *)
          ( "bf16",
            Ir.Ops.bfloat16,
            [
              "tmma_as_0__ = " ^ a_binding Ir.Ops.bfloat16 ~scalar:"bfloat16_to_single(";
              ", tmma_b_0__, &tmma_b__[";
            ] );
        ] )
    else
      ( [ ("f16w", Ir.Ops.half) ],
        [
          ( "f16w",
            Ir.Ops.half,
            [
              "tmma_as_0__ = " ^ a_binding Ir.Ops.half ~scalar:"HALF_TO_FLOAT(";
              ", tmma_b_0__, &tmma_b__[";
            ] );
        ] )
  in
  (* The main kernel's tiles are the renderer's default geometry over the [n = 192] site, whose full
     passes cover it (see the fixture header), so each is one [Full] row. The geometry is the one
     {!Ir.Register_tile.default} picks at the loop's COMPUTE precision -- the renderer ranks there
     -- and the header claim in the driver checks that it is the one rendered. *)
  let default_rows ~prec ~what ~anchors =
    let elt_bytes = Ir.Ops.prec_in_bytes (comp_prec prec) in
    let geometry =
      Option.map (Ir.Register_tile.default ~file ~elt_bytes ~m:mma_m ~n:mma_n) ~f:(fun tile ->
          {
            site = "n192";
            tile;
            seeded = false;
            pass = Full;
            rows = tile.rm;
            cols = tile.rn;
            partial = false;
          })
    in
    [ (what, anchors, geometry, []) ]
  in
  let raw_tiles, scoped_tiles =
    List.map tiles ~f:(fun (tag, prec, anchors) ->
        tile_mma ~tag ~prec ~rows:(default_rows ~prec ~what:("mma/" ^ tag) ~anchors) ())
    |> List.unzip
  in
  let reduce_llc = seq (List.map reduction_groups ~f:reductions) in
  let raw = seq (reduce_llc :: raw_tiles) in
  let scoped = seq (reduce_llc :: scoped_tiles) in
  (* One routine: optimized, linked, and its source and loop manifest written where the driver reads
     them. Resets the per-kernel node and loop lists for the next one. *)
  let emit ~name ~raw scoped =
    (* [optimize_scoped] injects the nest AS WRITTEN past [LL.optimize], which is what keeps the
       [Vectorized] annotations, the [Tile_mma] statements and the exact loop shapes -- the subject
       of the census -- from being rewritten on the way to the backend. *)
    let o = Ll_test.optimize_scoped ~materialized:!nodes ~name ~raw scoped in
    ignore (Ll_test.link ~name o : Context.t * Context.routine);
    Stdio.Out_channel.write_all
      (Stdlib.Filename.concat emit_dir (name ^ ".c"))
      ~data:(Generated.read name);
    Stdio.Out_channel.write_all
      (Stdlib.Filename.concat emit_dir (name ^ ".loops"))
      ~data:
        (String.concat ~sep:"\n"
           (List.rev_map !loops
              ~f:(fun
                  { anchors; op_class; kind; what; store; comp; widen; narrow; geometry; edge } ->
                Printf.sprintf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s"
                  (String.concat ~sep:"|" anchors)
                  (match op_class with Census.Fma -> "fma" | Census.Max_min -> "maxmin")
                  (match kind with Reduce -> "reduce" | Tile -> "tile")
                  what store comp widen narrow (geometry_to_field geometry)
                  (String.concat ~sep:"|" edge))));
    nodes := [];
    loops := [];
    name
  in
  let main = emit ~name:routine ~raw scoped in
  (* {2 The geometry kernels} -- see the fixture header. f32 storage at every site, from one child
     per width: f32 does not depend on the fp16 policy, and f32 is the configuration the tuner times
     these geometries in. Plus the narrow-storage twins, f32 compute over bf16 and fp16 storage, at
     the partial-tail site. Each twin comes from the child whose policy computes its storage in f32
     -- bf16 always, so the native child emits it once; fp16 only under the wide policy -- and its
     geometries are f32's, since the renderer ranks and seeds at the COMPUTE precision. *)
  let geometry_storages =
    if native_fp16 then
      [ ("", Ir.Ops.single, geometry_sites); ("bf16", Ir.Ops.bfloat16, narrow_sites) ]
    else [ ("f16w", Ir.Ops.half, narrow_sites) ]
  in
  let geometry_kernels =
    List.concat_map geometry_storages ~f:(fun (storage, prec, sites) ->
        let elt_bytes = Ir.Ops.prec_in_bytes (comp_prec prec) in
        List.concat_map sites ~f:(fun (site, n) ->
            let requests =
              (match Ir.Register_tile.default ~file ~elt_bytes ~m:mma_m ~n with
                | Some t -> [ (None, t) ]
                | None -> [])
              @ List.map (Ir.Register_tile.alternatives ~file ~elt_bytes ~m:mma_m ~n) ~f:(fun t ->
                  (Some t, t))
            in
            List.map requests ~f:(fun (tile, (g : Ir.Register_tile.t)) ->
                let seeded = Option.is_some tile in
                let shape = Printf.sprintf "%dx%dx%d" g.rm g.rn g.lanes in
                let tag = Printf.sprintf "%s%s_%d_%d_%d" site storage g.rm g.rn g.lanes in
                let label =
                  Printf.sprintf "rt/%s/%s%s%s" site
                    (if String.is_empty storage then "" else storage ^ "/")
                    (if seeded then "alt" else "dflt")
                    shape
                in
                let rows =
                  List.map (tile_passes ~site ~seeded ~n g) ~f:(fun (geometry, tail_from) ->
                      (* The B-row load's column expression: [tmma_j__] in a full pass, the tail's
                         literal first column in the tail pass. *)
                      let column =
                        match tail_from with
                        | None -> "tmma_j__"
                        | Some n_full -> Int.to_string n_full
                      in
                      (* The lines that move the partial column: its C-tile accesses,
                         [tmma_d__[(<row>) * n + n_full + <offset>]] on every line of its load and
                         its store (the tail pass's last column group, [cols - 1] whole vectors past
                         [n_full]), and for narrow storage every line of the blocks staging it --
                         the B row's in the k-loop among them -- which name the staging locals
                         {!Ir.C_syntax.partial_staging_idents} (gh-ocannl-1102). *)
                      let edge =
                        match tail_from with
                        | Some n_full when geometry.partial ->
                            let bits, conv = Ir.C_syntax.partial_staging_idents in
                            [
                              Printf.sprintf ") * %d + %d + %d]" n n_full
                                ((geometry.cols - 1) * g.lanes);
                              bits;
                              conv;
                            ]
                        | _ -> []
                      in
                      ( (match tail_from with None -> label | Some _ -> label ^ "+tail"),
                        [ Printf.sprintf "&tmma_b__[tmma_l__ * %d + %s + " n column ],
                        Some geometry,
                        edge ))
                in
                let raw, scoped = tile_mma ?tile ~n ~tag ~prec ~rows () in
                emit ~name:("census_rt_" ^ tag) ~raw scoped)))
  in
  Stdio.Out_channel.write_all
    (Stdlib.Filename.concat emit_dir "kernels")
    ~data:(String.concat ~sep:"\n" (main :: geometry_kernels))

(* {1 The driver} *)

let widths = [ 16; 32; 64 ]

(* The cross gcc a run was explicitly pointed at, as opposed to the [PATH] default it looks for
   otherwise. A column whose compiler was NAMED and that still does not compile is a broken setup,
   not an absent toolchain, and is reported as a failure rather than {!Verdict.skipped}: CI names
   one (gh-ocannl-1120), and a skip there would be the silent regression to "no aarch64 coverage"
   that the columns went unnoticed in before. *)
let aarch64_cross_override () =
  match Stdlib.Sys.getenv_opt "AARCH64_CROSS_GCC" with
  | Some c when not (String.is_empty (String.strip c)) -> Some (String.strip c)
  | _ -> None

let column label command march note = { Census.label; command; march; note }

(* The columns [AARCH64_CROSS_GCC] answers for, and only these: the override names a compiler, which
   on a native aarch64 host can be the host compiler itself, so matching columns by command would
   turn that host's rejected x86 [-march]es into failures too. *)
let aarch64_columns cross =
  [
    column "aarch64/armv8-a" cross "armv8-a" "NEON f32/f64 builtins, no fp16 arithmetic";
    column "aarch64/armv8.2-a+fp16" cross "armv8.2-a+fp16"
      "ARMv8.2-FP16: the NEON fp16 vector rows, typed in __fp16";
  ]

(* The columns, in two FAMILIES: the host compiler's ([native] and its named x86 targets), and the
   compilers named beside it (clang on x86, the aarch64 cross gcc). The census runs as one piece per
   (vector width, family) -- see {!pieces} -- and a family is the column seam that keeps each
   piece's populations as full as the whole matrix's: both families carry named targets with an FMA,
   packed fp16 conversion and 64-byte vectors on a provisioned x86 host, so no claim is left
   structurally empty in a piece, and each holds about half of the columns. *)
let toolchain_families () =
  let host = Cc_backend.compiler_command () in
  let cross = Option.value (aarch64_cross_override ()) ~default:"aarch64-linux-gnu-gcc" in
  (* clang beside the host compiler on the x86 targets whose rows the claims below hold strictly
     (gh-ocannl-1103). The census is a measurement of a compiler, and clang is the other one an x86
     developer's cc backend may be running: until these columns it was censused only when it WAS the
     host compiler, which CI's x86 leg never is, and a clang-only defect read as coverage. What
     their first run (clang 21) found red was OCANNL's, not clang's -- see the resident claim's
     comment; CI's clang 18 then found one that is clang's, pinned as a class at the scalarization
     claim. Where the named clang does not accept a target -- or is not installed, or targets MSVC,
     as the clang on a Windows PATH does by default -- its column is skipped with the reason, like
     any other. [X86_CLANG] names another clang (a version to compare against); the default is the
     one on [PATH]. *)
  let clang =
    match Stdlib.Sys.getenv_opt "X86_CLANG" with
    | Some c when not (String.is_empty (String.strip c)) -> String.strip c
    | _ -> "clang"
  in
  let t = column in
  [
    ( "host",
      [
        (* The host's own default target, with no [-march] at all: the one column every toolchain
           accepts, and therefore the one that keeps the matrix from being VACUOUS. Without it, a
           run on a host whose compiler accepts none of the named targets -- Apple clang on Apple
           Silicon rejects every x86 [-march] here, which is what CI's macos-latest is -- produces
           no rows, and the aggregate claims fail on emptiness having tested nothing. That failure
           is honest (the non-emptiness guards did their job) but useless: the fix is to give that
           host a column it can actually compile, not to let the claims pass empty. *)
        t "native" host "" "the host's own default target: the column that cannot be skipped";
        t "x86-64" host "x86-64" "SSE2 baseline: no FMA arm, no AVX";
        t "x86-64-v2" host "x86-64-v2" "SSE4.2: packed compares, still no FMA arm";
        t "x86-64-v3" host "x86-64-v3" "AVX2 + FMA: the shipped, hardware-measured x86 rows";
        t "x86-64-v4" host "x86-64-v4" "AVX-512F/VL/BW/DQ: the masked 512-bit FMA builtins";
        t "sapphirerapids" host "sapphirerapids"
          "AVX512-FP16: the only x86 target with native 16-bit arithmetic";
      ] );
    ( "foreign",
      [
        t "clang/x86-64-v3" clang "x86-64-v3" "clang, AVX2 + FMA";
        t "clang/x86-64-v4" clang "x86-64-v4" "clang, AVX-512 under a 256-bit vector preference";
        t "clang/sapphirerapids" clang "sapphirerapids" "clang, AVX512-FP16";
      ]
      @ aarch64_columns cross );
  ]

(* The two numerics settings a child can emit under, named by what they resolve fp16 to. Only
   [fp16_arithmetic] differs: [native] keeps fp16 arithmetic 16-bit (so
   {!C_syntax.vec_fma_builtin}'s AVX512-FP16 and ARMv8.2-FP16 rows are real), [wide] computes fp16
   in f32 (the CPU default, and the (fp16, f32) pair of {!C_syntax.vec_bridge}). The child does not
   read this tag: it asks its own resolved compute precision which side it is on. *)
let fp16_settings = [ ("native", "true"); ("wide", "false") ]

(* The register file a [width]-byte child fits its register-tile geometries to: the ISA whose
   columns that width's kernels are for -- 32 registers at 16 bytes (NEON, the aarch64 columns) and
   at 64 (AVX-512, [x86-64-v4] and [sapphirerapids]), 16 at 32 (AVX2, [x86-64-v3]). The x86 columns
   also compile the 16-byte kernels, on 16 registers; the resident claim lists the rows that crowds
   on stderr rather than asserting them, as it does any geometry a target cannot hold. *)
let census_registers ~width = if width = 32 then 16 else 32

(* The environment a child emits under: this process's, with every setting the child must not
   inherit replaced. Removing them first matters -- [Unix.create_process_env] passes the array
   verbatim, and a duplicate key resolves to whichever copy the child's getenv finds first. *)
let child_env ~outlined ~width ~fp16 ~dir =
  let forced =
    (* The [emission-outlined] piece's children render every kernel OUTLINED (gh-ocannl-1708): at
       the default part weight no census kernel is, so a reading of their statements that misses an
       outlined kernel's parts would pass here and fail on a kernel large enough to outline. *)
    (if outlined then
       [ ("OCANNL_CC_KERNEL_PART_WEIGHT", "1"); ("OCANNL_CC_COMPILE_UNIT_MIN_BYTES", "0") ]
     else [])
    @ [
        ("OCANNL_BACKEND", "cc");
        ("OCANNL_CC_VECTOR_BYTES", Int.to_string width);
        ("OCANNL_CC_VECTOR_REGISTERS", Int.to_string (census_registers ~width));
        ("OCANNL_CC_FP16_ARITHMETIC", "native");
        ("OCANNL_FP16_ARITHMETIC", fp16);
        (* The narrow-storage rows ARE the [narrow_compute_f32] path (gh-ocannl-517): with it off,
           bf16 and fp8 compute at their storage precision, no [vec_bridge] arm is reached and the
           register tiling can decline outright -- and every claim below would then hold over a
           fixture that no longer exercises what it names. Pinned rather than declared on the
           stanza: a value the children are given cannot be changed out from under them by the
           ambient environment or by a config file an ancestor directory grows. *)
        ("OCANNL_NARROW_COMPUTE_F32", "true");
        ("CC_MARCH_CENSUS_EMIT", dir);
      ]
  in
  let overridden = List.map forced ~f:fst in
  let inherited =
    Unix.environment () |> Array.to_list
    |> List.filter ~f:(fun kv ->
        match String.lsplit2 kv ~on:'=' with
        | Some (k, _) -> not (List.mem overridden k ~equal:String.equal)
        | None -> true)
  in
  Array.of_list (inherited @ List.map forced ~f:(fun (k, v) -> k ^ "=" ^ v))

let spawn_emit ~outlined ~exe ~width ~fp16 ~dir =
  mkdir_p dir;
  (* The child's stdout is captured, not inherited: it must not reach the golden, and a failed child
     is worth reporting in full. *)
  let log = Stdlib.Filename.concat dir "emit.log" in
  let out = Unix.openfile log [ Unix.O_WRONLY; Unix.O_CREAT; Unix.O_TRUNC ] 0o644 in
  let pid =
    Unix.create_process_env exe [| exe |]
      (child_env ~outlined ~width ~fp16 ~dir)
      Unix.stdin out Unix.stderr
  in
  let _, status = Unix.waitpid [] pid in
  Unix.close out;
  match status with
  | Unix.WEXITED 0 -> Ok ()
  | _ -> Error (try Stdio.In_channel.read_all log with _ -> "(no output)")

type caps = {
  vector_bytes : int;  (** the widest vector register the target has *)
  vector_registers : int;
      (** how many of them: 32 on aarch64 and with AVX-512 (whose EVEX encoding reaches [xmm16] to
          [xmm31] at every width on the targets here), 16 on every other x86 target *)
  has_fma : bool;
  fp16_vector : bool;  (** 16-bit vector ARITHMETIC *)
  fp16_convert : bool;
      (** packed fp16 <-> f32 CONVERSION, which is a different ISA question from arithmetic and the
          one a narrow-fp16-storage loop asks: [OCANNL_VEC_WIDEN_HALF]'s [__builtin_convertvector]
          arm and its x86 per-width arms need an instruction to convert with, and where there is
          none gcc widens lane by lane. x86 gets it with F16C (from [x86-64-v3]), aarch64 has it at
          the armv8-a baseline. *)
  named : bool;  (** a column whose [-march] this test chose, as opposed to the host's default *)
}

(* Read off the compiler's own predefined macros rather than pattern-matched from the label: what
   [-march=x86-64-v3] implies is gcc's fact to state, and the [native] column has no label to match
   in the first place. *)
let caps_of t =
  let d = Census.defines t in
  let has m = Set.mem d m in
  {
    vector_bytes =
      (if has "__AVX512F__" then 64 else if has "__AVX2__" || has "__AVX__" then 32 else 16);
    vector_registers = (if has "__aarch64__" || has "__AVX512F__" then 32 else 16);
    has_fma = has "__FMA__" || has "__ARM_FEATURE_FMA";
    fp16_vector = has "__AVX512FP16__" || has "__ARM_FEATURE_FP16_VECTOR_ARITHMETIC";
    fp16_convert = has "__F16C__" || has "__AVX512FP16__" || has "__ARM_FP16_FORMAT_IEEE";
    named = not (String.is_empty t.Census.march);
  }

(* Whether this target's ISA has the operations the loop wants, so that a claim about how well gcc
   rendered it means anything. Asked of the loop's own recorded facts, not of its row NAME: the
   arithmetic precision is the emission's decision (a narrow-storage loop computes in f32 and needs
   nothing 16-bit of the ISA), and whether a loop is an FMA one is the [op_class] the census is
   already told. Both used to be read back out of the [what] string, which meant a new row name
   silently changed which claims covered it. *)
let half = Ir.Ops.prec_string Ir.Ops.half

let isa_has ~caps ~(loop : kernel_loop) ~width =
  if width > caps.vector_bytes then
    false (* 16-bit ARITHMETIC, which only a loop that computes in fp16 needs. *)
  else if String.equal loop.comp half && not caps.fp16_vector then
    false
    (* 16-bit CONVERSION, which a loop that STORES fp16 and computes in f32 needs on both sides of
       its bridge -- and which gcc has no vector form for without F16C, widening each lane through a
       scalar [vcvtsh2ss] instead (visible as ~20 scalar FP ops in an otherwise packed loop at
       [x86-64] and [x86-64-v2]). *)
  else if
    String.equal loop.store half && (not (String.equal loop.comp half)) && not caps.fp16_convert
  then false
  else match loop.op_class with Census.Fma -> caps.has_fma | Census.Max_min -> true

(* {2 What this TOOLCHAIN can express, as opposed to what the ISA HAS}

   [caps] above is read from the compiler's predefined macros and so answers what the TARGET has:
   [__AVX512FP16__] means the ISA converts fp16 to float a whole vector at a time. Whether the
   compiler USES that instruction for the bridge the emission writes is a second question, and the
   two gcc versions CI and this box run answer it differently: on [-march=sapphirerapids], where
   [_Float16] is a native arithmetic type, gcc 13.4 lowers [__builtin_convertvector] over a
   [_Float16] vector one lane at a time ([vcvtsh2ss] per lane, measured 4/8/16 of them at the three
   widths) while gcc 15.2 emits one [vcvtph2psx]. Both compile, both keep the ARITHMETIC packed, and
   the emission is the same whole-vector [__builtin_convertvector] either way -- so a claim that the
   loop carries no scalar FP at all is, on those rows, a claim about the compiler's version. That is
   what turned CI's ubuntu-latest leg red on 18 rows this box reported clean (gh-ocannl-752).

   So the toolchain is ASKED, the way it is asked which [-march]es it accepts: compile the bridge
   {!C_syntax.vec_bridge} emits for (fp16 storage, f32 compute) -- the macro
   {!Ir.C_syntax.vec_widen_macro} names at this lane count, with the definitions the cc builtins
   table gives it ({!Ir.C_syntax.builtin_definitions}, the closure a kernel's prelude is built by)
   -- and census the probe function. Any scalar FP instruction in a function whose whole content is
   one whole-vector conversion means this compiler lowers that conversion per lane. A version test
   would be a second copy of gcc's changelog; this is the property itself.

   The probe compiles the macro rather than a copy of its body because the two stopped being one
   thing: since gh-ocannl-1072 the macro at an x86 register's width is one [vcvtph2ps] wherever F16C
   is, so gcc 13.4 lowers the EMITTED bridge packed on [-march=sapphirerapids] although its
   [__builtin_convertvector] arm is still per lane there. A probe of the arm would exclude rows
   whose bridge is packed. *)

(* The narrowing direction (gh-ocannl-1101) is asked the same way, of the macro
   {!Ir.C_syntax.vec_narrow_macro} names, and for a different reason: the store sits after the
   k-loop, where no row's census reads it, so the probe IS its census. gcc lowers the portable
   [__builtin_convertvector] to a [_Float16] vector one lane at a time at [x86-64-v3] and
   [x86-64-v4]: each lane isolated in a register of its own and converted by its own [vcvtps2ph].
   [scalar_fp_ops] sees that only by accident of where the vector comes from -- the probe's lanes
   arrive through scalar [vmovss] loads, but from a register (a C-tile accumulator) gcc isolates
   them with packed shuffles ([vinsertps], [vshufps]), and [vcvtps2ph] is a packed mnemonic whatever
   it converts. So that probe's reading is the number of conversion instructions, which a
   whole-vector lowering keeps at one per vector register. *)
type bridge_direction = Widen | Narrow

let probe_function_name = function Widen -> "ocannl_probe_widen" | Narrow -> "ocannl_probe_narrow"

let half_bridge_probe_source direction ~lanes =
  let macro =
    Option.value_exn
      ((match direction with
       | Widen -> Ir.C_syntax.vec_widen_macro
       | Narrow -> Ir.C_syntax.vec_narrow_macro)
         ~store_prec:Ir.Ops.half ~prec:Ir.Ops.single ~lanes)
  in
  let body =
    match direction with
    | Widen ->
        Printf.sprintf
          {|void ocannl_probe_widen(ocannl_probe_f *dst, const HALF_T *src) {
  ocannl_probe_f d;
  %s(ocannl_probe_f, ocannl_probe_h, %d, d, src);
  *dst = d;
}
|}
          macro lanes
    | Narrow ->
        Printf.sprintf
          {|void ocannl_probe_narrow(HALF_T *dst, const ocannl_probe_f *src) {
  ocannl_probe_f s = *src;
  %s(ocannl_probe_h, %d, dst, s);
}
|}
          macro lanes
  in
  String.concat ~sep:"\n"
    (Context.Builtins_cc.includes
     :: Ir.C_syntax.builtin_definitions Context.Builtins_cc.builtins ~keys:[ "HALF_T"; macro ]
    @ [
        Printf.sprintf
          {|#if HAS_NATIVE_FLOAT16
typedef _Float16 ocannl_probe_h __attribute__((vector_size(%d)));
#endif
typedef float ocannl_probe_f __attribute__((vector_size(%d)));
%s|}
          (lanes * 2) (lanes * 4) body;
      ])

(* The probe function's own instructions: the prelude it compiles with defines functions of its own
   (the software fp16 codec a portable arm falls back to), which would read as scalar FP work of the
   probe. They are defined above it, and compilers emit functions in definition order, so the probe
   runs from its label to the end of its frame description. The label is read as the census reads
   one ({!Census.classify_line}): clang annotates it, [ocannl_probe_narrow: # @ocannl_probe_narrow],
   and a label read as the line's text found no probe on any clang x86 column -- which reported
   every fp16 bridge there as lowered per lane, and failed the narrowing claim on a probe that
   compiled to one [vcvtps2ph] (gh-ocannl-1103). Mach-O prefixes the symbol with an underscore. *)
let probe_function_asm ~name asm =
  let lines = String.split_lines asm in
  let is_label l =
    match Census.classify_line l with
    | Some (Census.Label label) -> String.equal label name || String.equal label ("_" ^ name)
    | Some (Census.Insn _ | Census.Directive _) | None -> false
  in
  match List.drop_while lines ~f:(fun l -> not (is_label l)) with
  | [] -> None
  | body ->
      let rec until_end acc = function
        | [] -> List.rev acc
        | l :: rest ->
            if String.is_substring l ~substring:".cfi_endproc" then List.rev (l :: acc)
            else until_end (l :: acc) rest
      in
      Some (String.concat ~sep:"\n" (until_end [] body))

(* {2 Persistent compile cache (gh-ocannl-847)}

   A listing is a pure function of four inputs: the GENERATED source bytes, the toolchain's own
   probed identity, [-march], and [-O]. Cache exactly that tuple. Width, fp16 policy and row names
   do not belong in the key: they matter only insofar as they change the generated source. Likewise,
   the compiler command's path or package alone does not identify a toolchain --
   {!Census.toolchain_identity} asks the compiler, and the identity component combines its opaque
   [-v], preprocessed-header and effective-compilation-plan answers with the complete configured
   command and resolved executable fingerprint so wrapper flags, mutable specs/response files, an
   in-place compiler replacement, resolved SDK/header contents and include-search changes cannot
   alias one another.

   Entries live outside [_build], under a per-user cache by default, so [dune clean] does not throw
   them away. [OCANNL_TOOL_CC_MARCH_CENSUS_CACHE_DIR] overrides the directory for controlled runs
   and unusual hosts. The implicit per-user directory and its files are made owner-only; an explicit
   override is treated as a caller-chosen sharing policy. If neither the override nor a per-user
   XDG/HOME root exists, persistent caching is disabled rather than using a predictable shared
   temporary directory. Entries unused for 30 days are expired and the remaining most recently used
   entries are capped at 512 MiB, so source/toolchain generations cannot accumulate indefinitely. CI
   keeps the directory between runs with [actions/cache] (gh-ocannl-1502), which is sound for the
   same reason the tuple is: nothing restored can stand in for a listing of a different kernel or
   compiler. A missing, insecure, unwritable or malformed cache is only a cache miss: the census
   still compiles and measures the same listing it did before this memoization existed.

   Several dune processes can miss the same entry together. They may all compile it; publication is
   through [Utils.Atomic_file], so a reader sees one whole listing and never a mixture. The
   generated source has the same basename in every worktree, which is all the DWARF parser relies
   on; absolute source-directory differences inside a cached listing do not change the census. *)
let cache_marker = "ocannl-cc-march-census-v3\n"
let cache_max_age_seconds = 30. *. 24. *. 60. *. 60.
let cache_max_bytes = 512 * 1024 * 1024
let cache_hits = ref 0
let cache_misses = ref 0
let cache_bypasses = ref 0
let cache_active = ref false

type cache_location = { path : string; owner_only_root : string option }

let cache_dir =
  lazy
    (match Stdlib.Sys.getenv_opt "OCANNL_TOOL_CC_MARCH_CENSUS_CACHE_DIR" with
    | Some dir when not (String.is_empty (String.strip dir)) ->
        Some { path = String.strip dir; owner_only_root = None }
    | _ ->
        let base =
          match Stdlib.Sys.getenv_opt "XDG_CACHE_HOME" with
          | Some dir when not (String.is_empty (String.strip dir)) -> Some (String.strip dir)
          | _ -> (
              match Stdlib.Sys.getenv_opt "HOME" with
              | Some home when not (String.is_empty (String.strip home)) ->
                  Some (Stdlib.Filename.concat (String.strip home) ".cache")
              | _ -> None)
        in
        Option.map base ~f:(fun base ->
            {
              path = Stdlib.Filename.concat (Stdlib.Filename.concat base "ocannl") "cc_march_census";
              owner_only_root = Some base;
            }))

(* Native Windows reports synthetic uid/mode values (uid 0 here versus [getuid () = 1], mode 0777),
   so its proof is the real file kind plus the user-cache directory's inherited Windows ACL. This is
   the same boundary as [Cc_backend]'s persistent probe cache. POSIX additionally enforces the
   owner/mode checks below. *)
let secure_owner_only_dir ~root path =
  try
    let root_was_present = match Unix.lstat root with _ -> true | exception _ -> false in
    Utils.Atomic_file.ensure_dir path;
    let secure_one dir =
      match Unix.lstat dir with
      | { Unix.st_kind = Unix.S_DIR; _ } when Sys.win32 -> true
      | { Unix.st_kind = Unix.S_DIR; st_uid; _ } when st_uid = Unix.getuid () -> (
          Unix.chmod dir 0o700;
          match Unix.lstat dir with
          | { Unix.st_kind = Unix.S_DIR; st_uid; st_perm; _ } ->
              st_uid = Unix.getuid () && st_perm land 0o077 = 0
          | _ -> false)
      | _ -> false
    in
    let parent_protects child =
      (* Follow a parent symlink: macOS's standard [/tmp] is one, and it is the resolved directory's
         write/sticky policy that governs whether a child can be renamed. The cache root itself is
         still checked with [lstat] and cannot be a symlink. *)
      match Unix.stat (Stdlib.Filename.dirname child) with
      | { Unix.st_kind = Unix.S_DIR; _ } when Sys.win32 -> true
      | { Unix.st_kind = Unix.S_DIR; st_perm; _ } ->
          st_perm land 0o022 = 0 || st_perm land 0o1000 <> 0
      | _ -> false
    in
    let existing_root_is_safe dir =
      match Unix.lstat dir with
      | { Unix.st_kind = Unix.S_DIR; _ } when Sys.win32 -> true
      | { Unix.st_kind = Unix.S_DIR; st_uid; st_perm; _ } ->
          st_uid = Unix.getuid () && st_perm land 0o022 = 0 && parent_protects dir
      | _ -> false
    in
    (* Secure from the implicit XDG/HOME root down. [ensure_dir] may just have created that root
       under a permissive umask; protecting only its descendants would still let another account
       rename the OCANNL parent through the writable root after this check. A PRE-EXISTING root is
       user-owned policy, however: validate it and its parent but never rewrite its permissions. *)
    (if root_was_present then existing_root_is_safe root
     else secure_one root && parent_protects root)
    && secure_one (Stdlib.Filename.dirname path)
    && secure_one path
  with _ -> false

let secure_owner_only_file path =
  try
    match Unix.lstat path with
    | { Unix.st_kind = Unix.S_REG; _ } when Sys.win32 -> true
    | { Unix.st_kind = Unix.S_REG; st_uid; _ } when st_uid = Unix.getuid () -> (
        Unix.chmod path 0o600;
        match Unix.lstat path with
        | { Unix.st_kind = Unix.S_REG; st_uid; st_perm; _ } ->
            st_uid = Unix.getuid () && st_perm land 0o077 = 0
        | _ -> false)
    | _ -> false
  with _ -> false

(* Length-prefix the tuple fields before digesting them: separators inside the toolchain's opaque
   answer or a future [-march] spelling cannot make two distinct tuples serialize alike. *)
let tuple_field s = Printf.sprintf "%d:%s" (String.length s) s

let cache_tuple ~source ~toolchain_identity ~march ~opt_level =
  String.concat
    [
      tuple_field (Stdlib.Digest.to_hex (Stdlib.Digest.string source));
      tuple_field (Stdlib.Digest.to_hex (Stdlib.Digest.string toolchain_identity));
      tuple_field march;
      tuple_field (Int.to_string opt_level);
    ]

let probed_toolchains : (string, string option) Hashtbl.t = Hashtbl.create (module String)

let probed_toolchain (t : Census.toolchain) =
  Hashtbl.find_or_add probed_toolchains t.command ~default:(fun () ->
      match Census.toolchain_identity t with
      | Ok probed ->
          Some
            (tuple_field t.command
            ^ tuple_field (Cc_backend.compiler_executable_identity t.command)
            ^ tuple_field probed)
      | Error out ->
          Stdio.eprintf
            "cc census cache bypassed: toolchain identity probe failed for %s (not part of the \
             golden):\n\
             %s\n"
            t.label out;
          None)

let toolchain_identities : (string * string * int * string, string option) Hashtbl.t =
  Hashtbl.Poly.create ()

(* Sources with the same preprocessor directives resolve the same external inputs. The emitted
   kernels differ in their routine bodies but deliberately share this signature, so one exact-source
   probe per target/level covers them all instead of launching a preprocessor for every listing. A
   newly added include, condition or definition makes a new signature and therefore a new probe. *)
let preprocessing_signature source =
  let rec collect continued acc = function
    | [] -> List.rev acc
    | line :: rest ->
        let directive = String.is_prefix (String.strip line) ~prefix:"#" in
        let keep = continued || directive in
        let continued = keep && String.is_suffix (String.rstrip line) ~suffix:"\\" in
        collect continued (if keep then line :: acc else acc) rest
  in
  collect false [] (String.split_lines source) |> String.concat ~sep:"\n"

(* These compiler modes consume mutable code-generation inputs whose CONTENTS are not represented by
   preprocessing or the driver's [-###] expansion. Persisting their assembly would require parsing
   compiler-specific option grammars and recursively fingerprinting profiles, plugins, PCHs or
   module graphs. Bypass instead: this test still compiles and measures exactly as before, only
   without memoization. Deliberately match option families, including their [=path] forms. The
   attribute tells the generated-text inventory that these needles classify a COMPILER PLAN; its
   scope is this binding, so generated-source assertions elsewhere in this file remain visible. *)
let plan_has_mutable_codegen_inputs plan =
  List.exists
    [
      (* Generation is output-name sensitive: stripping probe stems without refusing it could serve
         a listing containing another output's .gcda path or checksum. *)
      "-fprofile-arcs";
      "-fprofile-generate";
      "-fprofile-instr-generate";
      "-fprofile-instrument=";
      "-fcs-profile-generate";
      "-fcoverage-mapping";
      "-femit-coverage-data";
      "-femit-coverage-notes";
      "-coverage-data-file";
      "-coverage-notes-file";
      "-fprofile-use";
      "-ftest-coverage";
      "--coverage";
      "-fauto-profile";
      "-fbranch-probabilities";
      "-fprofile-instr-use";
      "-fprofile-instrument-use-path";
      "-fprofile-sample-use";
      "-fprofile-sample-use-path";
      "-fprofile-remapping-file";
      "-fprofile-list";
      "-fplugin";
      "-fpass-plugin";
      "-fsanitize-blacklist";
      "-fsanitize-ignorelist";
      "-fsanitize-coverage-ignorelist";
      "-fsanitize-coverage-allowlist";
      "-include-pch";
      "-include-pth";
      "-fmodule-file";
      "-fmodule-map-file";
      "-load";
    ] ~f:(fun option -> String.is_substring plan ~substring:option)
[@@ocannl.codegen_text.compiler_plan]

let toolchain_identity (t : Census.toolchain) ~opt_level ~source =
  let signature = Stdlib.Digest.to_hex (Stdlib.Digest.string (preprocessing_signature source)) in
  Hashtbl.find_or_add toolchain_identities (t.command, t.march, opt_level, signature)
    ~default:(fun () ->
      match probed_toolchain t with
      | None -> None
      | Some probed -> (
          match Census.preprocessed_source t ~opt_level ~source with
          | Ok resolved -> (
              match Census.compilation_plan t ~opt_level ~source with
              | Ok plan when plan_has_mutable_codegen_inputs plan ->
                  Stdio.eprintf
                    "cc census cache bypassed: %s -O%d uses mutable code-generation inputs (not \
                     part of the golden)\n"
                    t.label opt_level;
                  None
              | Ok plan ->
                  Some
                    (probed ^ tuple_field resolved ^ tuple_field plan
                    ^ tuple_field (Cc_backend.compiler_executable_identity plan))
              | Error out ->
                  Stdio.eprintf
                    "cc census cache bypassed: compilation-plan probe failed for %s -O%d (not part \
                     of the golden):\n\
                     %s\n"
                    t.label opt_level out;
                  None)
          | Error out ->
              Stdio.eprintf
                "cc census cache bypassed: source-input probe failed for %s -O%d (not part of the \
                 golden):\n\
                 %s\n"
                t.label opt_level out;
              None))

type cache_file = { path : string; mtime : float }

let is_cache_entry name =
  match
    String.chop_prefix name ~prefix:"listing-" |> Option.bind ~f:(String.chop_suffix ~suffix:".s")
  with
  | Some digest ->
      String.length digest = 32
      && String.for_all digest ~f:(fun c -> Char.is_digit c || Char.between c ~low:'a' ~high:'f')
  | None -> false

(* The directory is dedicated to this cache. Still recognize the complete filename before deleting:
   an override may point at a directory containing something else, and eviction does not own it. *)
let prune_cache dir =
  try
    let now = Unix.time () in
    let retained =
      Stdlib.Sys.readdir dir |> Array.to_list
      |> List.filter_map ~f:(fun name ->
          if not (is_cache_entry name) then None
          else
            let path = Stdlib.Filename.concat dir name in
            match Unix.lstat path with
            | { Unix.st_kind = Unix.S_REG; st_mtime = mtime; _ } ->
                let file = { path; mtime } in
                if Float.(now -. mtime > cache_max_age_seconds) then
                  try
                    Stdlib.Sys.remove path;
                    None
                  with _ -> Some file
                else Some file
            | _ -> None
            | exception _ -> None)
    in
    let current_bytes () =
      Stdlib.Sys.readdir dir |> Array.to_list
      |> List.filter_map ~f:(fun name ->
          if not (is_cache_entry name) then None
          else
            match Unix.lstat (Stdlib.Filename.concat dir name) with
            | { Unix.st_kind = Unix.S_REG; st_size; _ } -> Some (Int64.of_int st_size)
            | _ -> None
            | exception _ -> None)
      |> List.fold ~init:0L ~f:Int64.( + )
    in
    (* Re-read the live total before every removal, and give tied mtimes a deterministic path order.
       Concurrent pruners therefore target the same oldest file; after one wins, the others observe
       its removal before deciding whether another file still needs eviction. *)
    let rec trim = function
      | [] -> ()
      | _ when Int64.(current_bytes () <= of_int cache_max_bytes) -> ()
      | f :: rest ->
          (try Stdlib.Sys.remove f.path with _ -> ());
          trim rest
    in
    trim
      (List.sort retained ~compare:(fun a b ->
           match Float.compare a.mtime b.mtime with
           | 0 -> String.compare a.path b.path
           | by_mtime -> by_mtime))
  with _ -> ()

let cache_pruned = ref false

let prune_cache_once dir =
  if not !cache_pruned then (
    cache_pruned := true;
    prune_cache dir)

let cache_data ~header asm =
  Printf.sprintf "%s%s\n%d\n%s" header
    (Stdlib.Digest.to_hex (Stdlib.Digest.string asm))
    (String.length asm) asm

let decode_cache_data ~header ~validate data =
  match String.chop_prefix data ~prefix:header with
  | None -> None
  | Some data -> (
      match String.lsplit2 data ~on:'\n' with
      | None -> None
      | Some (digest, data) -> (
          match String.lsplit2 data ~on:'\n' with
          | None -> None
          | Some (length, asm) ->
              Option.bind (Int.of_string_opt length) ~f:(fun length ->
                  Option.some_if
                    (length = String.length asm
                    && String.equal digest (Stdlib.Digest.to_hex (Stdlib.Digest.string asm))
                    && validate asm)
                    asm)))

let cache_format_probes () =
  let header = "synthetic-header\n" in
  let asm = "synthetic listing for expected_function\n" in
  let data = cache_data ~header asm in
  let valid data =
    decode_cache_data ~header ~validate:(String.is_substring ~substring:"expected_function") data
  in
  Verdict.claim "a complete cache payload validates"
    (Option.equal String.equal (valid data) (Some asm));
  Verdict.claim "a truncated cache payload is rejected"
    (Option.is_none (valid (String.drop_suffix data 1)));
  Verdict.claim "a cache payload for the wrong listing is rejected"
    (Option.is_none
       (decode_cache_data ~header ~validate:(String.is_substring ~substring:"other_function") data))

let compile_cached (t : Census.toolchain) ~opt_level ~source ~src_path ~asm_path ~validate =
  match Lazy.force cache_dir with
  | None ->
      Int.incr cache_bypasses;
      Census.compile t ~opt_level ~src_path ~asm_path
  | Some { path = dir; owner_only_root = Some root } when not (secure_owner_only_dir ~root dir) ->
      Int.incr cache_bypasses;
      Census.compile t ~opt_level ~src_path ~asm_path
  | Some { path = dir; owner_only_root } -> (
      let owner_only = Option.is_some owner_only_root in
      cache_active := true;
      match toolchain_identity t ~opt_level ~source with
      | None ->
          Int.incr cache_bypasses;
          Census.compile t ~opt_level ~src_path ~asm_path
      | Some toolchain_identity -> (
          let tuple = cache_tuple ~source ~toolchain_identity ~march:t.march ~opt_level in
          let path =
            Stdlib.Filename.concat dir
              (Printf.sprintf "listing-%s.s" (Stdlib.Digest.to_hex (Stdlib.Digest.string tuple)))
          in
          let header = cache_marker ^ tuple ^ "\n" in
          prune_cache_once dir;
          (try Utils.Atomic_file.cleanup_stale_once dir with _ -> ());
          let cached =
            if owner_only && not (secure_owner_only_file path) then None
            else
              try
                let data = Stdio.In_channel.read_all path in
                decode_cache_data ~header ~validate data
              with _ -> None
          in
          match cached with
          | Some asm ->
              Int.incr cache_hits;
              (* A hit refreshes the entry's mtime, which is what both bounds read: the age limit
                 then expires an entry 30 days after its LAST use rather than its creation, and the
                 size cap evicts the least recently used first. Without it a cache that is restored
                 into a fresh directory every run (CI's, gh-ocannl-1502) would evict exactly the
                 listings it keeps hitting, the oldest-written ones, ahead of a codegen change's
                 dead generation. Best effort, like every other write here. *)
              (try Unix.utimes path 0. 0. with _ -> ());
              Stdio.Out_channel.write_all asm_path ~data:asm;
              Ok ()
          | None -> (
              Int.incr cache_misses;
              match Census.compile t ~opt_level ~src_path ~asm_path with
              | Error _ as error -> error
              | Ok () as ok ->
                  let asm = Stdio.In_channel.read_all asm_path in
                  (* This is memoization, never a prerequisite for the measurement: inability to
                     create or publish in the chosen directory leaves the successful compile
                     authoritative. *)
                  (try
                     Utils.Atomic_file.ensure_dir dir;
                     Utils.Atomic_file.cleanup_stale_once dir;
                     Utils.Atomic_file.write_all ~path ~data:(cache_data ~header asm) ();
                     if owner_only then Unix.chmod path 0o600
                   with _ -> ());
                  ok)))

(* Exercise the real cache in fresh processes, so neither the memoized toolchain identity nor an
   existing user cache can conceal a probe-local name in the persistent key. *)
let cache_probe_child ~src ~asm ~report =
  let source = Stdio.In_channel.read_all src in
  let t : Census.toolchain =
    { label = "cache probe"; command = Cc_backend.compiler_command (); march = ""; note = "" }
  in
  (match
     compile_cached t ~opt_level:2 ~source ~src_path:src ~asm_path:asm
       ~validate:(String.is_substring ~substring:"census_cache_probe")
   with
  | Ok () -> ()
  | Error out -> failwith out);
  Stdio.Out_channel.write_all report
    ~data:(Printf.sprintf "%d %d %d" !cache_hits !cache_misses !cache_bypasses)

let cache_reuse_probe ~exe ~root =
  let dir = Stdlib.Filename.concat root "cache_probe" in
  mkdir_p dir;
  let src = Stdlib.Filename.concat dir "census_cache_probe.c" in
  let cache = Stdlib.Filename.concat dir "cache" in
  let compiler = Cc_backend.compiler_command () in
  let source = "int census_cache_probe(int x) { return x + 1; }\n" in
  (* Classify the cause before collecting any counters. A cache that starts bypassing an ordinary
     plan must fail the reuse claims, never decide their availability. *)
  let mutable_inputs =
    let t : Census.toolchain =
      { label = "cache probe"; command = compiler; march = ""; note = "" }
    in
    match Census.compilation_plan t ~opt_level:2 ~source with
    | Ok plan -> plan_has_mutable_codegen_inputs plan
    | Error out -> failwith ("cannot inspect the configured compiler's cache-probe plan: " ^ out)
  in
  let run ?(compiler = compiler) name =
    let asm = Stdlib.Filename.concat dir (name ^ ".s") in
    let report = Stdlib.Filename.concat dir (name ^ ".counts") in
    let log = Stdlib.Filename.concat dir (name ^ ".log") in
    let tmp = Stdlib.Filename.concat dir (name ^ " tmp") in
    mkdir_p tmp;
    let env =
      Unix.environment () |> Array.to_list
      |> List.filter ~f:(fun kv ->
          (not (String.is_prefix kv ~prefix:"OCANNL_TOOL_CC_MARCH_CENSUS_CACHE_DIR="))
          && (not (String.is_prefix kv ~prefix:"CC_MARCH_CENSUS_EMIT="))
          && (not (String.is_prefix kv ~prefix:"TMPDIR="))
          && not (String.is_prefix kv ~prefix:"OCANNL_CC_BACKEND_COMPILER_COMMAND="))
      |> fun env ->
      Array.of_list
        (env
        @ [
            "OCANNL_TOOL_CC_MARCH_CENSUS_CACHE_DIR=" ^ cache;
            "TMPDIR=" ^ tmp;
            "OCANNL_CC_BACKEND_COMPILER_COMMAND=" ^ compiler;
          ])
    in
    let out = Unix.openfile log [ Unix.O_WRONLY; Unix.O_CREAT; Unix.O_TRUNC ] 0o600 in
    let pid =
      Unix.create_process_env exe
        [| exe; "--cache-probe"; src; asm; report |]
        env Unix.stdin out out
    in
    let _, status = Unix.waitpid [] pid in
    Unix.close out;
    (match status with Unix.WEXITED 0 -> () | _ -> failwith (Stdio.In_channel.read_all log));
    (Stdio.In_channel.read_all report, Stdio.In_channel.read_all asm)
  in
  Stdio.Out_channel.write_all src ~data:source;
  let cold, first = run "cold" in
  let warm, second = run "warm" in
  Stdio.Out_channel.write_all src ~data:"int census_cache_probe(int x) { return x + 2; }\n";
  let changed, third = run "changed" in
  let profiling, _ = run ~compiler:(Cc_backend.compiler_command () ^ " -fprofile-arcs") "profile" in
  Verdict.p "output-name-sensitive profiling bypasses listing memoization"
    (String.equal profiling "0 0 1");
  let leg =
    Verdict.leg ~when_:(not mutable_inputs) ~aggregation:`Environment
      ~on:"configured compiler (mutable code-generation inputs)" ()
  in
  Verdict.in_leg ~leg "a fresh process reuses an identical-source census listing" (fun label ->
      Verdict.p label
        (String.equal cold "0 1 0" && String.equal warm "1 0 0" && String.equal first second));
  Verdict.in_leg ~leg "a source change invalidates the census listing cache" (fun label ->
      Verdict.p label (String.equal changed "0 1 0" && not (String.equal first third)));
  let expected_counts =
    if mutable_inputs then [| "0 0 1"; "0 0 1"; "0 0 1" |] else [| "0 1 0"; "1 0 0"; "0 1 0" |]
  in
  Verdict.p_all2 "the configured compiler's lookup counters follow its compilation plan"
    [| cold; warm; changed |] expected_counts ~f:String.equal

let cache_policy_probes () =
  Verdict.p_all "profile and coverage generation bypass listing memoization"
    [
      "-fprofile-arcs";
      "-fprofile-generate=/tmp/profile";
      "-fprofile-instr-generate";
      "-ftest-coverage";
      "--coverage";
      "-femit-coverage-data";
      "-femit-coverage-notes";
      "-coverage-data-file";
      "-coverage-notes-file";
    ]
    ~f:plan_has_mutable_codegen_inputs;
  Verdict.p_none "ordinary compiler coverage metadata permits listing memoization"
    [ "clang -cc1 -fcoverage-compilation-dir=/build -fprofile-update=atomic" ]
    ~f:plan_has_mutable_codegen_inputs

let half_bridge_cache : (bridge_direction * string * int * int, string option) Hashtbl.t =
  Hashtbl.Poly.create ()

(* [half_bridge_probe t direction ~width ~opt_level] is the probe function's assembly for the
   emitted fp16 bridge in [direction] at the lane count [width] implies, as [t] compiles it at
   [opt_level]; [None] where [t] does not compile the probe.

   The optimization level is part of the question and not a constant, for the same reason the width
   is: a widening probe decides which rows a claim is held over, and a row is a (column, width, -O)
   triple. Vectorizing a whole-vector builtin per lane is a lowering decision, and a compiler that
   makes it at one level and not the other would have the probe excluding a row whose bridge is
   packed, or holding the strict claim over one whose bridge is not -- a false green as easily as a
   false red, from an answer taken at an optimization level nothing here compiles the row at.
   Memoized per (direction, column, width, level): the widening one is asked once per row and a run
   has hundreds. *)
let half_bridge_probe t direction ~width ~opt_level =
  Hashtbl.find_or_add half_bridge_cache (direction, t.Census.label, width, opt_level)
    ~default:(fun () ->
      let name = probe_function_name direction in
      let src = Stdlib.Filename.temp_file ("ocannl_census_" ^ name) ".c" in
      let asm = Stdlib.Filename.temp_file ("ocannl_census_" ^ name) ".s" in
      let source = half_bridge_probe_source direction ~lanes:(width / 4) in
      Stdio.Out_channel.write_all src ~data:source;
      let listing =
        match
          compile_cached t ~opt_level ~source ~src_path:src ~asm_path:asm ~validate:(fun asm ->
              String.is_substring asm ~substring:name)
        with
        | Error _ -> None
        | Ok () -> probe_function_asm ~name (Stdio.In_channel.read_all asm)
      in
      (try Stdlib.Sys.remove src with _ -> ());
      (try Stdlib.Sys.remove asm with _ -> ());
      listing)

(* [packed_half_widen t ~width ~opt_level] is whether [t] lowers the emitted fp16 widening bridge to
   whole-vector instructions at the lane count [width] implies, WHEN COMPILING THE WAY THE ROW IT
   excludes was compiled. A toolchain that does not COMPILE the probe answers [false]: it cannot
   express the bridge whole-vector either, and the rows that would be excluded are reported. *)
let packed_half_widen t ~width ~opt_level =
  match half_bridge_probe t Widen ~width ~opt_level with
  | None -> false
  | Some asm -> (Census.profile_all Census.Fma ~asm).Census.scalar_fp_ops = 0

(* [half_narrow_conversions t ~width ~opt_level] is how many conversion instructions [t] spends on
   the emitted fp16 narrowing bridge of one [width]-byte f32 vector, and how many scalar FP ones;
   [None] where the probe does not compile. A conversion is any mnemonic carrying [cvt]: x86's
   [vcvtps2ph] and [vcvtps2phx], aarch64's [fcvtn] and [fcvtn2]. *)
let half_narrow_conversions t ~width ~opt_level =
  Option.map (half_bridge_probe t Narrow ~width ~opt_level) ~f:(fun asm ->
      let conversions =
        Array.count (Census.classify_asm asm) ~f:(function
          | Some (Census.Insn { mnemonic; _ }) -> String.is_substring mnemonic ~substring:"cvt"
          | Some (Census.Label _ | Census.Directive _) | None -> false)
      in
      (conversions, (Census.profile_all Census.Fma ~asm).Census.scalar_fp_ops))

type emitted = {
  width : int;
  fp16 : string;  (** the [fp16_arithmetic] setting this kernel was emitted under *)
  kernel : string;  (** the routine's name, which is also its source file's basename *)
  src_path : string;
  source : string;
  main_logic : Set.M(Int).t;
      (** {!Generated.main_logic_lines} of [source]: the kernel's statement lines, its outlined
          parts' bodies included *)
  loops : kernel_loop list;
}

(* A compiler may attribute an inlined conversion to the callee or to another statement in the
   generated construct. The exact tensor-derived lines remain the first choice: widening every GCC
   row eagerly admits unrelated nested compiler loops. When no loop carries an exact line, fall back
   to the construct's brace-delimited source range. Reading only the kernel's statement lines
   ({!Generated.main_logic_lines}) excludes the same names in the function signature, and follows a
   kernel rendered outlined into its parts (gh-ocannl-1678); the smallest enclosing block then
   distinguishes every reduction/tile from its neighbours. *)

let loop_anchor_range (e : emitted) (loop : kernel_loop) =
  Census.anchor_block_lines ~source:e.source ~within:e.main_logic ~patterns:loop.anchors

let loop_selection (loop : kernel_loop) =
  match loop.kind with
  | Reduce when String.equal loop.store (Ir.Ops.prec_string Ir.Ops.fp8) ->
      Census.Smallest_outer_anchor_carrier
  | Reduce | Tile -> Census.Innermost

let census_loop parsed (e : emitted) (loop : kernel_loop) =
  Census.census_source_in ~selection:(loop_selection loop) parsed loop.op_class ~source:e.source
    ~patterns:loop.anchors ~within:e.main_logic

type row = {
  toolchain : string;
  caps : caps;  (** this column's ISA facts, read from its own compiler *)
  width : int;
  opt : int;
  loop : kernel_loop;
  bridge_packed : bool;
      (** whether this column's TOOLCHAIN lowers this loop's storage bridge whole-vector -- see
          {!packed_half_widen}. [true] for a loop that bridges nothing, and for a narrow bridge
          whose codec is integer shifts (bf16) rather than a conversion instruction. *)
  profile : Census.t option;  (** [None]: no loop carried the anchor *)
  edge_profile : Census.counts option;
      (** the instructions attributed to the loop's {!field-kernel_loop.edge} lines; [None] where it
          has none *)
}

let is_fma_row r = match r.loop.op_class with Census.Fma -> true | Census.Max_min -> false

(* How the census table and the file names name a kernel: its emission setting, and for a geometry
   kernel the site and geometry its routine name carries. *)
let kernel_label (e : emitted) =
  let setting = Printf.sprintf "w%d-%s" e.width e.fp16 in
  match String.chop_prefix e.kernel ~prefix:"census_rt_" with
  | Some geometry -> setting ^ "-" ^ geometry
  | None -> setting

let emit_all ?(settings = fp16_settings) ?(outlined = false) ~exe ~root ~widths () =
  List.cartesian_product widths settings
  |> List.concat_map ~f:(fun (width, (fp16_tag, fp16)) ->
      let describe = Printf.sprintf "width %d, fp16 %s" width fp16_tag in
      let dir = Stdlib.Filename.concat root (Printf.sprintf "w%d-%s" width fp16_tag) in
      match spawn_emit ~outlined ~exe ~width ~fp16 ~dir with
      | Error out ->
          Verdict.fail (Printf.sprintf "%s: the emit child failed:\n%s" describe out);
          []
      | Ok () -> (
          let index = Stdlib.Filename.concat dir "kernels" in
          let kernels =
            if Stdlib.Sys.file_exists index then Stdio.In_channel.read_lines index else []
          in
          (* The main kernel is always first: a child that indexed nothing, or lost it, emitted
             nothing this test knows how to read. *)
          match kernels with
          | first :: _ when String.equal first routine ->
              List.filter_map kernels ~f:(fun kernel ->
                  let src_path = Stdlib.Filename.concat dir (kernel ^ ".c") in
                  let loops_path = Stdlib.Filename.concat dir (kernel ^ ".loops") in
                  if not (Stdlib.Sys.file_exists src_path && Stdlib.Sys.file_exists loops_path) then (
                    Verdict.fail
                      (Printf.sprintf
                         "%s: the emit child indexed %s but wrote no source for it in %s" describe
                         kernel dir);
                    None)
                  else
                    let loops =
                      Stdio.In_channel.read_lines loops_path
                      |> List.filter_map ~f:(fun l ->
                          match String.split l ~on:'\t' with
                          | [ anchors; cls; kind; what; store; comp; widen; narrow; geometry; edge ]
                            ->
                              Some
                                {
                                  anchors = String.split anchors ~on:'|';
                                  op_class =
                                    (if String.equal cls "fma" then Census.Fma else Census.Max_min);
                                  kind = (if String.equal kind "tile" then Tile else Reduce);
                                  what;
                                  store;
                                  comp;
                                  widen;
                                  narrow;
                                  geometry = geometry_of_field geometry;
                                  edge =
                                    (if String.is_empty edge then [] else String.split edge ~on:'|');
                                }
                          | _ -> None)
                    in
                    let source = Stdio.In_channel.read_all src_path in
                    Some
                      {
                        width;
                        fp16 = fp16_tag;
                        kernel;
                        src_path;
                        source;
                        main_logic = Set.of_list (module Int) (Generated.main_logic_lines source);
                        loops;
                      })
          | _ ->
              Verdict.fail
                (Printf.sprintf "%s: the emit child produced no kernel in %s" describe dir);
              []))

(* {2 What each target's ISA can be held to}

   A claim about an accumulator loop is only meaningful where the ISA has the operation the loop
   wants, so each row is asked of its own target:

   - the [Max]/[Min] combine is a packed compare, a packed bitwise select and nothing else, which
   every x86 target from SSE2 up and every aarch64 target has; - the FMA update needs a fused
   multiply-add INSTRUCTION, which on x86 arrives with [x86-64-v3] and on aarch64 is baseline NEON
   ([fmla]). Below that the emission falls back to per-lane [fmaf] -- a libm call, and deliberately
   so: an FMA rounds once, so on a machine without the instruction the library call is what
   preserves the rounding the scalar path has, and substituting [a * b + c] would make the
   vectorized and serial paths disagree. That fallback is a cost of correctness, not a defect, so
   the libm claim excludes it and says so; - 16-bit arithmetic is the exception under both headings:
   it needs AVX512-FP16 or ARMv8.2-FP16, and elsewhere gcc widens every lane to float, which is
   scalar work by construction; - and the requested WIDTH has to fit the target's registers. A 32-
   or 64-byte GNU C vector on an SSE2-only target is emulated -- gcc splits it into 16-byte pieces
   and spills the rest -- which is why the same [Max] loop that is 49 instructions with 42 vector
   operations and no stack traffic at [cc_vector_bytes=16] is 677 instructions with 128 scalar ones
   and 238 stack references at 32. That is the configuration being wrong for the machine, not the
   emission being wrong: [cc_vector_bytes] is auto-probed from the host when unset, and the widths
   here are forced precisely so that every arm of the builtin table gets compiled. *)

(* {2 The pieces (gh-ocannl-1502)}

   The whole matrix in one action took 16 to 21 minutes of one CI job slot, compiling one listing at
   a time, so it set its shard's length by itself. It runs instead as one action per PIECE, each
   with its own golden and its own [runtest-cc_march_census-<piece>] alias that the CI sharder
   places independently:

   - [emission]: the cache probes and every claim about what the children EMITTED -- the claims that
   span widths and fp16 settings, so they need every child, and none of which compiles for a foreign
   target. Emission is cheap (seconds: one host compile per kernel), so this piece emits everything
   again rather than sharing it; - one piece per (emit child, column family)
   ({!toolchain_families}): one (vector width, fp16 setting) child's kernels, compiled under that
   family's columns at [-O2] and [-O3] and held to every row claim. A row is a (column, kernel,
   level) triple and a kernel comes from one child, so the rows of the twelve pieces partition the
   whole matrix's, and a claim "every row satisfies P" is the conjunction of the pieces' claims. The
   fp16 narrowing probe is a (column, width, level) reading, so it goes with its width, in the one
   child of that width whose kernels carry the bridge it probes (see {!census}). Each claim is named
   with its piece, since the pieces share one executable and a skip record is keyed by executable
   and claim.

   Per child rather than per width because the first CI run of per-width pieces (cold cache) read
   [w64_host] at 368 s, against the about-5-minute ceiling a piece is held to; the 64-byte kernels
   are the expensive ones, and the native-fp16 child carries most of the kernels.

   And [emission-outlined] (gh-ocannl-1708): the emission piece's claims about what was emitted,
   over children forced to render every kernel OUTLINED ({!child_env}). The claims read the kernels'
   statements through {!Generated.main_logic_lines}; at the default part weight no census kernel is
   outlined, so this piece is what would notice a reading that missed an outlined kernel's parts. It
   claims the outlining too, so that a threshold change leaving the kernels whole cannot make it a
   second run of the plain piece.

   The list is derived, never kept: the two emission pieces, then the children ({!widths} times
   {!fp16_settings}) times the families' names. What the dune file runs is held to it by the
   emission piece. *)
type piece =
  | Emission
  | Emission_outlined
  | Columns of { width : int; fp16 : string * string; family : string }

let piece_name = function
  | Emission -> "emission"
  | Emission_outlined -> "emission-outlined"
  | Columns { width; fp16 = tag, _; family } -> Printf.sprintf "w%d_%s_%s" width tag family

let pieces () =
  Emission :: Emission_outlined
  :: List.concat_map (List.cartesian_product widths fp16_settings) ~f:(fun (width, fp16) ->
      List.map (toolchain_families ()) ~f:(fun (family, _) -> Columns { width; fp16; family }))

(* The piece each rule of a dune file runs: the argument that follows each mention of this
   executable as a rule dependency. *)
let dune_pieces dune_text =
  let needle = "%{dep:cc_march_census.exe}" in
  String.substr_index_all dune_text ~may_overlap:false ~pattern:needle
  |> List.map ~f:(fun i ->
      let rest = String.lstrip (String.drop_prefix dune_text (i + String.length needle)) in
      let ends c = Char.is_whitespace c || Char.equal c ')' in
      String.prefix rest
        (Option.value (String.lfindi rest ~f:(fun _ c -> ends c)) ~default:(String.length rest)))

(* The claims about what the children emitted, shared by the two emission pieces; [label] names a
   claim with its piece where the plain one's names are already taken. *)
let emitted_claims ~label (emitted : emitted list) =
  Verdict.p_all (label "every requested vector width emitted a kernel") widths ~f:(fun w ->
      List.exists emitted ~f:(fun e -> e.width = w));
  (* The (fp16, f32) bridge pair and the native-fp16 builtin rows live in different children, so a
     child that silently emitted the other one's loop set would leave one of the two groups in no
     source at all -- and every claim below would still pass, over the surviving group.

     Asked of what each child RESOLVED, not of the tag the driver asked for: the tag is this
     process's own string and a kernel is tagged with it whatever the child did, so a numerics
     regression that made the [true] child compute fp16 in f32 as well would leave both tags present
     and the AVX512-FP16 / ARMv8.2-FP16 builtin rows in no source at all. The child records each
     loop's resolved compute precision in the manifest (it asks {!Ir.Numerics.cpu_compute_prec}, the
     same resolution the emission used), so the two policies are told apart by the only thing that
     distinguishes them: what a half-storage loop computes in. Asked of each child's MAIN kernel,
     one per width: the wide child's fp16 geometry twins are more half-storage kernels computing in
     f32. *)
  let half_rows_computing_in p =
    List.filter emitted ~f:(fun e ->
        String.equal e.kernel routine
        && List.exists e.loops ~f:(fun l -> String.equal l.store half && String.equal l.comp p))
  in
  Verdict.p_all
    (label "every fp16 numerics setting emitted a kernel")
    [ ("native", half); ("wide", Ir.Ops.prec_string Ir.Ops.single) ]
    ~f:(fun (tag, p) ->
      let kernels = half_rows_computing_in p in
      List.exists kernels ~f:(fun e -> String.equal e.fp16 tag)
      && List.length kernels = List.length widths);
  (* {2 That the narrow-storage rows are really narrow}

     Every claim below this point is about how well gcc rendered a loop, and a loop that stopped
     being a NARROW-storage one -- a numerics default flipped, a [vec_bridge] arm lost, a storage
     precision the emission silently computed at -- passes all of them. It is still a [Vectorized]
     fold over an array called [maxs_bf16]; it is just no longer the thing gh-ocannl-752 added it
     for, and nothing in a golden of inequalities would say so. So the COVERAGE is claimed too, from
     the emitted source rather than from the row names:

     - the whole-vector bridges, which are the discriminating half. [OCANNL_VEC_WIDEN_BFLOAT16] and
     its siblings are emitted by {!C_syntax.vec_bridge}'s narrow arms and by nothing else, and
     {!Cc_backend} prepends a builtin only where the kernel calls it (or something it calls does),
     so a kernel carrying the name is a kernel that bridged. The set comes from
     {!Context.Builtins_cc.builtins}: a bridge added for a fourth format fails this claim until the
     fixture emits a loop that reaches it. - the scalar codecs, which is where fp8 lives.
     {!C_syntax.vec_bridge} has no vector arm for it and converts per lane through
     [Ops.c_convert_precision] instead, so no [OCANNL_VEC_*] name attests to an fp8 bridge and the
     codec's own spelling is what does. Asked of every loop whose storage and compute precisions
     differ, in BOTH directions -- the load's widening and the accumulator store's narrowing are
     separate entries of that table, and a rendering that reached only one of them is a rendering
     this fixture was meant to catch. *)
  let vec_bridges =
    List.filter_map Context.Builtins_cc.builtins ~f:(fun (key, _, _) ->
        if
          String.is_prefix key ~prefix:"OCANNL_VEC_WIDEN_"
          || String.is_prefix key ~prefix:"OCANNL_VEC_NARROW_"
        then Some key
        else None)
  in
  Verdict.p_all (label "every whole-vector storage bridge the cc builtins define reaches a kernel")
    vec_bridges ~f:(fun key ->
      List.exists emitted ~f:(fun e -> String.is_substring e.source ~substring:key));
  let narrow_rows =
    List.concat_map emitted ~f:(fun e ->
        List.filter_map e.loops ~f:(fun l ->
            if String.equal l.store l.comp then None else Some (e, l)))
  in
  (* The codec a prefix calls, without what it applies to its operand first: the narrowing prefix
     casts the operand to [float] before the codec's call (gh-ocannl-1768), and a register tile
     narrows through [OCANNL_VEC_NARROW_*], whose body calls the codec on each lane without it. *)
  let codec_call prefix =
    let ident c = Char.is_alphanum c || Char.equal c '_' in
    match String.lfindi prefix ~f:(fun _ c -> not (ident c)) with
    | Some i when i > 0 && Char.equal prefix.[i] '(' -> String.prefix prefix (i + 1)
    | _ -> prefix
  in
  Verdict.p_all
    (label "every narrow-storage loop's kernel spells both directions of its conversion")
    narrow_rows ~f:(fun (e, l) ->
      (not (String.is_empty l.widen))
      && (not (String.is_empty l.narrow))
      && String.is_substring e.source ~substring:l.widen
      && String.is_substring e.source ~substring:(codec_call l.narrow));
  (* {2 That each row's anchor names its own loop and no other}

     The census selects the SMALLEST-span loop carrying an anchor line, so two loops of one kernel
     whose anchors overlap do not report a conflict -- one of them silently answers for the other,
     at whichever profile is smaller. That is invisible in every claim below: the row is found, it
     compiles, it counts something. Only this says the anchors still partition the kernel's loops,
     which is what lets a claim be attributed to the loop it names. It matters most for the
     [Tile_mma] rows, whose anchors are now two patterns each rather than one, and for the narrow
     reduction groups, whose tags are substrings of one another's ([f16] of [f16w]) whenever a
     future setting emits both from the same child. *)
  Verdict.p_all
    (label "no two censused loops of a kernel share an anchor line")
    (List.concat_map emitted ~f:(fun e ->
         List.map e.loops ~f:(fun l -> (e, l, loop_anchor_range e l))))
    ~f:(fun (e, l, mine) ->
      (not (Set.is_empty mine))
      && List.for_all e.loops ~f:(fun other ->
          String.equal other.what l.what
          || Set.is_empty (Set.inter mine (loop_anchor_range e other))));
  (* {2 That the geometry rows cover what they were added for, and are what they say}

     Every claim about a register-tile row below is quantified over the rows the children emitted,
     so a seeding change that stopped proposing alternatives at these sites -- or a coverage change
     that stopped leaving a partial vector at [n = 99] -- would shrink the population to the default
     tiles and leave every claim passing over less than it names. So the coverage is claimed per
     width, asked of the rows' own recorded geometries (which the child took from
     {!Ir.Register_tile}), not of the site table.

     And a row's geometry is the child's REQUEST; what was measured is what the renderer made of it.
     [C_syntax.try_register_tile] honours a requested geometry exactly or declines it (and a decline
     is already a "no loop carried the anchor" failure), but the default rows are requested as
     [None], and there the geometry the row names is the child's own call of
     {!Ir.Register_tile.default}: the rendered header is the only evidence that the renderer,
     reading its own vector width, picked the same one. *)
  let geometry_loops =
    List.concat_map emitted ~f:(fun e ->
        List.filter_map e.loops ~f:(fun l -> Option.map l.geometry ~f:(fun g -> (e, g))))
  in
  Verdict.p_all
    (label
       "every vector width censuses a register-tile geometry the sketch seeding proposes beside \
        the default") widths ~f:(fun w ->
      List.exists geometry_loops ~f:(fun (e, g) -> e.width = w && g.seeded));
  Verdict.p_all
    (label
       "every vector width censuses a register-tile pass whose column tail ends in a partial vector")
    widths ~f:(fun w -> List.exists geometry_loops ~f:(fun (e, g) -> e.width = w && g.partial));
  Verdict.p_all (label "every censused register tile rendered the geometry its row names")
    geometry_loops ~f:(fun (e, g) -> String.is_substring e.source ~substring:(tile_header g.tile))

let emission ~exe ~root ~dune_file =
  cache_format_probes ();
  cache_policy_probes ();
  cache_reuse_probe ~exe ~root;
  emitted_claims ~label:Fn.id (emit_all ~exe ~root ~widths ());
  (* {2 That the dune rules run the whole matrix}

     The pieces are derived from the column table and the width list ({!pieces}), so the matrix they
     cover is the whole one by construction; what is NOT derived is which pieces dune runs. A rule
     dropped from [test/operations/dune], or one passing a misspelled piece, would leave a slice of
     the matrix censused by nothing while every golden stayed green. So the rules are read back
     here, from the dune file this action depends on, and held to the derived list: every piece run
     exactly once. *)
  let declared = dune_pieces (Stdio.In_channel.read_all dune_file) in
  let derived = List.map (pieces ()) ~f:piece_name in
  let sorted = List.sort ~compare:String.compare in
  let partition_holds = List.equal String.equal (sorted declared) (sorted derived) in
  if not partition_holds then
    Stdio.eprintf
      "  the dune rules run census pieces [%s]; the column table and widths derive [%s] (not part \
       of the golden)\n"
      (String.concat ~sep:"; " (sorted declared))
      (String.concat ~sep:"; " (sorted derived));
  Verdict.p "the dune rules run every census piece exactly once" partition_holds

(* The cache probes and the dune-rules claim are the plain piece's: neither reads an emitted kernel,
   so a second run of them here would census nothing new. *)
let emission_outlined ~exe ~root =
  let label claim = Printf.sprintf "[%s] %s" (piece_name Emission_outlined) claim in
  let emitted = emit_all ~outlined:true ~exe ~root ~widths () in
  emitted_claims ~label emitted;
  (* Over each child's main kernel, the one carrying the reduction loops the claims read: a
     register-tile geometry twin is one tiled loop, a single statement, and a kernel of one part
     stays whole at any weight ({!Ir.Kernel_outline.groups}). *)
  Verdict.p_all
    (label "every child's main kernel was rendered outlined")
    (List.filter emitted ~f:(fun e -> String.equal e.kernel routine))
    ~f:(fun e -> not (List.is_empty (Generated.outlined_parts e.source)))

let census ~exe ~root ~piece ~width ~fp16 ~columns =
  let in_piece claim = Printf.sprintf "[%s] %s" (piece_name piece) claim in
  let emitted = emit_all ~exe ~root ~widths:[ width ] ~settings:[ fp16 ] () in
  let all = columns in
  (* Why a column is not censused, per column that is not. A toolchain that rejects the target is
     the usual reason. The other is a toolchain that accepts it but writes no line table this census
     reads: one targeting MSVC -- the clang on a Windows PATH, by default -- emits CodeView's
     [.cv_file]/[.cv_loc] rather than [.file]/[.loc], and every row of its column would report no
     loop. *)
  let skip_reasons =
    List.filter_map all ~f:(fun t ->
        if not (Census.accepts t) then Some (t, t.Census.label ^ ", " ^ t.Census.note)
        else if Set.mem (Census.defines t) "_MSC_VER" then
          Some
            ( t,
              t.Census.label
              ^ ", whose compiler targets MSVC: CodeView line tables, which this census does not \
                 read" )
        else None)
  in
  let available =
    List.filter all ~f:(fun t -> not (List.Assoc.mem skip_reasons t ~equal:phys_equal))
  in
  (* The per-row table goes to a file beside the kernels it describes, not to stderr: dune cuts a
     long stderr down to its head and tail with [...TRUNCATED BY DUNE...], and the rows it cuts are
     whichever happen to sit in the middle -- which hid rows during the staging#865 triage. Stderr
     keeps the table's path, a row count per column, and the violator lists below. Each row is
     flushed as it is censused, so a run killed or raising partway through the matrix still leaves
     every row it finished -- which is where such a run stopped. *)
  let table_path = Stdlib.Filename.concat root "rows.txt" in
  let table = Stdio.Out_channel.create table_path in
  let row fmt =
    Printf.ksprintf
      (fun line ->
        Stdio.Out_channel.output_string table line;
        Stdio.Out_channel.flush table)
      fmt
  in
  row "=== cc kernel census ===\n";
  row "host toolchain: %s\n" (Cc_backend.compiler_command ());
  let failed_compiles = ref [] in
  let edges = ref [] in
  (* Once per toolchain, not once per row: [caps_of] launches a compiler process, and the rows below
     map over every loop x kernel x optimization level, so computing it there cost hundreds of
     redundant `cc -dM -E` invocations per run. *)
  let columns = List.map available ~f:(fun t -> (t, caps_of t)) in
  let rows =
    List.concat_map columns ~f:(fun (t, caps) ->
        List.concat_map emitted ~f:(fun e ->
            List.concat_map [ 2; 3 ] ~f:(fun opt ->
                let kernel = kernel_label e in
                let asm_path =
                  Stdlib.Filename.concat root
                    (Printf.sprintf "%s-%s-O%d.s"
                       (String.map t.Census.label ~f:(fun c ->
                            if Char.is_alphanum c then c else '_'))
                       kernel opt)
                in
                match
                  compile_cached t ~opt_level:opt ~source:e.source ~src_path:e.src_path ~asm_path
                    ~validate:(fun asm -> String.is_substring asm ~substring:(e.kernel ^ ".c"))
                with
                | Error out ->
                    failed_compiles :=
                      Printf.sprintf "%s -O%d %s" t.Census.label opt kernel :: !failed_compiles;
                    Verdict.fail
                      (Printf.sprintf "%s -O%d, %s: the emitted kernel does not compile:\n%s"
                         t.Census.label opt kernel out);
                    []
                | Ok () ->
                    (* Parsed once per compiled file, then asked about each of its loops: the line
                       classification, the loop edges and the DWARF file numbers are properties of
                       the listing, and a listing runs to tens of thousands of lines. *)
                    let parsed =
                      Census.parse
                        ~asm:(Stdio.In_channel.read_all asm_path)
                        ~source_basename:(e.kernel ^ ".c")
                    in
                    (* Recorded before any anchor is looked for: an ISA whose branch spelling
                       {!Census.is_branch} does not know reports every anchor missing at once, which
                       is a defect in the census and not a finding about the kernel. *)
                    edges :=
                      ( Printf.sprintf "%s %s -O%d" t.Census.label kernel opt,
                        Census.edge_count parsed )
                      :: !edges;
                    List.map e.loops ~f:(fun loop ->
                        let c = census_loop parsed e loop in
                        let edge_profile =
                          if List.is_empty loop.edge then None
                          else
                            Some
                              (Census.attributed_in parsed Census.Fma
                                 ~anchor:(Census.anchor_lines ~source:e.source ~patterns:loop.edge))
                        in
                        let edge_line =
                          match edge_profile with
                          | Some p ->
                              Printf.sprintf " edge: insns=%d stack=%d writes=%d"
                                p.Census.instructions p.Census.stack_refs p.Census.stack_writes
                          | None -> ""
                        in
                        (match c with
                        | Some c ->
                            row "  %-24s %-11s -O%d %-11s %s%s\n" t.Census.label kernel opt
                              loop.what (Census.to_line c) edge_line
                        | None ->
                            row "  %-24s %-11s -O%d %-11s NO LOOP CARRIED THE ANCHOR%s\n"
                              t.Census.label kernel opt loop.what edge_line);
                        {
                          toolchain = t.Census.label;
                          caps;
                          width = e.width;
                          opt;
                          loop;
                          bridge_packed =
                            (if String.equal loop.store half && not (String.equal loop.comp half)
                             then packed_half_widen t ~width:e.width ~opt_level:opt
                             else true);
                          profile = c;
                          edge_profile;
                        }))))
  in
  (* The fp16 narrowing probe, per (column, width, level) that the narrowing claim below is held
     over (its population is argued there), read here so its table lines sit beside the rows. A
     probe of the width, not of a kernel, so one of the width's two pieces per family holds it: the
     one whose kernels narrow f32 to fp16 storage, which is asked of what the child EMITTED -- an
     fp16-storage loop computing wider -- rather than of its tag. *)
  let narrows_half =
    List.exists emitted ~f:(fun e ->
        List.exists e.loops ~f:(fun l ->
            String.equal l.store half && not (String.equal l.comp half)))
  in
  let narrow_population =
    List.concat_map columns ~f:(fun (t, caps) ->
        if not (narrows_half && caps.named && caps.fp16_convert) then []
        else
          List.concat_map [ width ] ~f:(fun width ->
              if width > caps.vector_bytes then []
              else
                List.map [ 2; 3 ] ~f:(fun opt ->
                    ( Printf.sprintf "%s w%d -O%d" t.Census.label width opt,
                      half_narrow_conversions t ~width ~opt_level:opt ))))
  in
  List.iter narrow_population ~f:(fun (what, reading) ->
      row "  %-40s narrow-half probe: %s\n" what
        (match reading with
        | Some (conversions, scalar) ->
            Printf.sprintf "conversions=%d scalar_fp=%d" conversions scalar
        | None -> "DOES NOT COMPILE"));
  row "=== end census ===\n";
  Stdio.Out_channel.close table;
  Stdio.eprintf "\n=== cc kernel census (not part of the golden) ===\n";
  Stdio.eprintf "host toolchain: %s\n" (Cc_backend.compiler_command ());
  Stdio.eprintf "per-row table: %s\n" table_path;
  List.iter available ~f:(fun t ->
      let mine = List.filter rows ~f:(fun r -> String.equal r.toolchain t.Census.label) in
      Stdio.eprintf "  %-24s %d row(s), %d with no loop carrying the anchor\n" t.Census.label
        (List.length mine)
        (List.count mine ~f:(fun r -> Option.is_none r.profile)));
  Stdio.eprintf "=== end census ===\n\n";
  if !cache_active then Option.iter (Lazy.force cache_dir) ~f:(fun cache -> prune_cache cache.path);
  Stdio.eprintf
    "cc census cache: %d hit(s), %d miss(es), %d bypass(es)%s (not part of the golden)\n\n"
    !cache_hits !cache_misses !cache_bypasses
    (match Lazy.force cache_dir with
    | Some cache -> " in " ^ cache.path
    | None -> " (disabled: no per-user cache root)");
  let describe r = Printf.sprintf "%s w%d -O%d %s" r.toolchain r.width r.opt r.loop.what in
  (* One line per COLUMN, always -- printed by {!Verdict.skipped} where the toolchain is absent,
     which prints exactly the line the verified case prints. Without this the golden would have a
     line count that depended on whether the box has a cross gcc: [skipped] emits a stdout line of
     its own, so reporting only the absent columns would make a machine WITH the cross compiler and
     a machine without disagree about the expected output. Here the count is fixed at one per
     toolchain and it is the run's stderr that says which were really evaluated. *)
  List.iter all ~f:(fun t ->
      let name =
        Printf.sprintf "%s: the -march column compiles clean and its loops are censused"
          t.Census.label
        |> in_piece
      in
      if List.mem available t ~equal:phys_equal then
        let mine = List.filter rows ~f:(fun r -> String.equal r.toolchain t.Census.label) in
        Verdict.p name
          ((not (List.is_empty mine)) && List.for_all mine ~f:(fun r -> Option.is_some r.profile))
      else if
        Option.exists (aarch64_cross_override ()) ~f:(fun cross ->
            List.mem (aarch64_columns cross) t ~equal:Poly.equal)
      then (
        Stdio.eprintf
          "  %s: AARCH64_CROSS_GCC names %s, which does not accept -march=%s (not part of the \
           golden)\n"
          t.Census.label t.Census.command t.Census.march;
        Verdict.p name false)
      else
        Verdict.skipped ~aggregation:`Environment
          ~backend:(List.Assoc.find_exn skip_reasons t ~equal:phys_equal)
          name);
  (* A piece whose every column this host's toolchains skip has no rows at all -- the [foreign]
     family on a host without clang's x86 targets or an aarch64 cross gcc, which is every macOS run
     -- and that is the environment's doing, reported as such. Gated on the columns rather than on
     the rows: a piece whose every compile FAILED has no rows either, and that must fail the first
     claim, not skip it. *)
  let over_rows label claim =
    if List.is_empty available then
      Verdict.skipped ~aggregation:`Environment
        ~backend:"no column of this piece accepted by this host's toolchains" label
    else claim label
  in
  over_rows
    (in_piece "every emitted kernel compiles clean at -O2 and -O3 under every accepted -march")
    (fun label -> Verdict.p_empty label ~over:rows !failed_compiles);
  over_rows (in_piece "every compiled kernel has recognizable loop edges") (fun label ->
      Verdict.p_all label !edges ~f:(fun (_, n) -> n > 0));
  over_rows (in_piece "every accumulator loop is found by the census") (fun label ->
      Verdict.p_all label rows ~f:(fun r -> Option.is_some r.profile));
  let counts r = Option.map r.profile ~f:(fun p -> p.Census.counts) in
  let libm r = match counts r with Some c -> c.Census.libm_calls > 0 | None -> false in
  let scalarized r =
    match counts r with
    | Some c -> c.Census.scalar_fp_ops > 0 || c.Census.vector_ops = 0
    | None -> false
  in
  (* Each claim's population is named once and used twice: for the claim, and for the report of what
     violated it. Only a claim's OWN population is reported -- the populations exclude
     configurations the target cannot serve, and printing those too buries the handful of real
     offenders in a page of expected ones. *)
  let report label population ~f =
    let bad = List.filter population ~f in
    if not (List.is_empty bad) then (
      Stdio.eprintf "  %d row(s) violating %S (not part of the golden):\n" (List.length bad) label;
      List.iter bad ~f:(fun r ->
          Stdio.eprintf "    %s -> %s\n" (describe r)
            (match r.profile with Some p -> Census.to_line p | None -> "no loop")))
  in
  let claim_none label population ~f =
    Verdict.p_none label population ~f;
    report label population ~f
  in
  let claim_all label population ~f =
    Verdict.p_all label population ~f;
    report label population ~f:(fun r -> not (f r))
  in
  (* The scalarization claim is held only over columns whose [-march] this test named -- it is a
     claim about how gcc vectorizes a known target, and the [native] column is whatever compiler the
     run landed on (Apple clang on macOS CI), whose vectorizer this test does not model. The other
     two claims DO cover it: "compiles clean" and "no libm call in a Max/Min loop" hold by
     construction of the emission, whatever the host compiler does with it, which is what keeps a
     macOS run from verifying nothing. *)
  let served = List.filter rows ~f:(fun r -> isa_has ~caps:r.caps ~loop:r.loop ~width:r.width) in
  let served_named = List.filter served ~f:(fun r -> r.caps.named) in
  (* Every reduction profile now names the accumulator loop. fp8 is the exceptional shape: its
         per-lane codec is nested inside that loop and carries the same anchor range, so
         [loop_selection] selects the smallest anchor carrier that contains a nested carrier. The
         synthetic control in [asm_census_cases.ml] proves that a libm call outside the codec but inside
         the combine makes the predicate below fail. *)
  (* The gh-ocannl-649 claim proper. Unconditional across the matrix, unlike the two below:
         [Max]/[Min] have a whole-vector spelling on every target here at every width -- an emulated
         wide vector still compiles to packed compares and selects, just more of them -- so a libm
         call in one of these loops is a defect wherever it appears. *)
  over_rows (in_piece "no Max/Min accumulator loop calls libm") (fun label ->
      claim_none label (List.filter rows ~f:(fun r -> not (is_fma_row r))) ~f:libm);
  (* Served rows can be absent where columns are not: a host whose only accepted column is its own
     16-byte aarch64 target serves no 32- or 64-byte row, so the wider pieces have no population
     here on macOS. The whole matrix had one through its 16-byte rows; a piece has one width. *)
  let fma_libm_claim =
    in_piece "no FMA accumulator loop calls libm where the ISA has a fused multiply-add"
  in
  let fma_served = List.filter served ~f:is_fma_row in
  if List.is_empty fma_served then
    Verdict.skipped ~aggregation:`Environment
      ~backend:"no accepted target serves an FMA row at this width" fma_libm_claim
  else claim_none fma_libm_claim fma_served ~f:libm;
  let scalarization_claim =
    in_piece "no accumulator loop is scalarized where a named target's ISA has the operation"
  in
  (* {b Which rows the scalarization claim can be held over.} "Scalarized" means [scalar_fp_ops > 0
     || vector_ops = 0], and that reading is only a defect where the emission set out to render the
     whole loop as vector operations. Two groups of rows it did not, both by construction and both
     documented at their emission site, so a row of theirs is excluded here rather than left to
     fail:

     - {b the [Tile_mma] k-loop}. A GEBP grid's A feeds are scalar element loads by design -- [rm]
     of them per k step, each splat across a vector -- so [scalar_fp_ops] is [rm] in a perfectly
     rendered tile (measured: exactly 4 at every x86 column with FMA). What pins these rows instead
     is the anchor itself: [tmma_as_0__] is a name only {!C_syntax.try_register_tile}'s full-block
     body emits, so a tiling that DECLINED and rendered the lane-0 scalar fallback carries it
     nowhere and the row reports "no loop carried the anchor" -- which "every accumulator loop is
     found by the census" above already treats as a failure. Declines being silent is exactly the
     gh-ocannl-479 failure mode, and this is the census's version of the check. The vector-majority
     claim below is what the rows say positively. - {b fp8 operands}. {!C_syntax.vec_bridge} has no
     vector codec for fp8 and says so: it converts one lane at a time through the scalar path's own
     [convert_precision], with the arithmetic around it staying vectorized. The census deliberately
     selects the accumulator loop outside that codec, so its scalar counts include the codec's
     designed per-lane work. Excluding fp8 from a claim about wholly-vector rendering is therefore
     still necessary even though its profile now genuinely covers the combine and its libm claim. *)
  let whole_vector_rendering r =
    match r.loop.kind with
    | Tile -> false
    | Reduce -> not (String.equal r.loop.store (Ir.Ops.prec_string Ir.Ops.fp8))
  in
  (* On a host whose compiler accepts none of the named [-march] targets -- Apple clang on Apple
     Silicon, which is CI's macos-latest -- only the [native] column survives, and this claim's
     population is empty. Reported as SKIPPED rather than left to fail on emptiness: the claim
     genuinely was not evaluated there, and [Verdict.skipped] is the channel that says so while
     keeping the golden one line per claim on every host. The two claims above still cover that
     run. *)
  let whole_vector_population = List.filter served_named ~f:whole_vector_rendering in
  (* {b The half of the reading that is not a compiler-version fact.} "Wholly scalar" -- [vector_ops
     = 0] -- is the gh-ocannl-621 class: an arm gcc accepted and then rendered element by element,
     which is the outcome the census exists to catch and which no gcc since has disagreed about on
     any row here. It is held over EVERY row of the population, including the ones the strict claim
     below has to let go of, so that dropping a row from that claim never leaves it unclaimed. *)
  let wholly_scalar r = match counts r with Some c -> c.Census.vector_ops = 0 | None -> false in
  let wholly_scalar_claim =
    in_piece
      "no accumulator loop is rendered wholly scalar where a named target's ISA has the operation"
  in
  if List.is_empty whole_vector_population then
    Verdict.skipped ~aggregation:`Environment
      ~backend:"no named -march target accepted by this host's toolchain" wholly_scalar_claim
  else claim_none wholly_scalar_claim whole_vector_population ~f:wholly_scalar;
  (* {b And the half that is.} [scalar_fp_ops = 0] additionally asks that the loop's storage
         BRIDGE compiled whole-vector, and for (fp16 storage, f32 compute) that can be the
         compiler's choice rather than the target's -- gcc 13.4 lowers the portable
         [__builtin_convertvector] per lane on [-march=sapphirerapids] where gcc 15.2 lowers it
         packed, over identical emission (see {!packed_half_widen}, which asks it of the macro the
         emission calls). Those rows are excluded HERE, on the toolchain's own answer to a probe of
         that one conversion, rather than the claim being lowered for every row to what the older
         compiler can do: on a toolchain that lowers the bridge packed -- which since the x86
         bridges became one F16C instruction (gh-ocannl-1072) is every x86 column with F16C, on
         either gcc -- the strict claim still covers them. The excluded rows are named on stderr;
         they keep the wholly-scalar claim above, and their bridge is still pinned by the
         codec-coverage claims, which are about the source and so are compiler-independent. *)
  (* gh-ocannl-1157: the f32 blend tests NaN through integer magnitude bits, keeping
         clang 18's widened-fp16 Max/Min rows under this same strict claim. *)
  let scalarization_population =
    List.filter whole_vector_population ~f:(fun r -> r.bridge_packed)
  in
  let bridge_excluded = List.filter whole_vector_population ~f:(fun r -> not r.bridge_packed) in
  if not (List.is_empty bridge_excluded) then (
    Stdio.eprintf
      "  %d row(s) outside %S: this toolchain lowers their fp16 widening bridge per lane (not part \
       of the golden):\n"
      (List.length bridge_excluded) scalarization_claim;
    List.iter bridge_excluded ~f:(fun r -> Stdio.eprintf "    %s\n" (describe r)));
  if List.is_empty scalarization_population then
    Verdict.skipped ~aggregation:`Environment
      ~backend:
        "no named -march target whose toolchain lowers these loops' storage bridges whole-vector"
      scalarization_claim
  else claim_none scalarization_claim scalarization_population ~f:scalarized;
  (* {b The narrowing store, one conversion per vector} (gh-ocannl-1101). The fp16 narrowing bridge
     writes the register tile's C-tile and every vectorized fp16-storage store, after the loop the
     rows above census, so it is asked of the probe {!half_narrow_conversions} compiles -- the macro
     the emission calls, at each width, at each level. Held where the target converts fp16 packed at
     all ([fp16_convert]: F16C, AVX512-FP16, aarch64's baseline) and the width is one of its
     registers: a wider vector is emulated in pieces, which is the configuration being wrong for the
     machine, as for the rows above. Named columns only, like the scalarization claim: the [native]
     column's compiler is whatever the run landed on. The reading is exact -- one conversion
     instruction, no scalar FP: the lane-by-lane lowering gcc gives the portable spelling on
     [x86-64-v3] and [x86-64-v4] is 4, 8 or 16 [vcvtps2ph], and their count tells it from the one
     packed instruction wherever the lanes come from. *)
  let narrow_claim =
    in_piece
      "the emitted fp16 narrowing bridge is one packed conversion per vector where a named target \
       converts fp16 packed"
  in
  let one_conversion (_, reading) =
    match reading with Some (1, 0) -> true | Some _ | None -> false
  in
  if not narrows_half then ()
  else if List.is_empty narrow_population then
    Verdict.skipped ~aggregation:`Environment
      ~backend:"no named -march target that converts fp16 packed accepted by this toolchain"
      narrow_claim
  else (
    Verdict.p_all narrow_claim narrow_population ~f:one_conversion;
    List.iter narrow_population ~f:(fun ((what, _) as probe) ->
        if not (one_conversion probe) then
          Stdio.eprintf "  %s violates %S (not part of the golden)\n" what narrow_claim));
  (* The [Tile_mma] rows' own claim, in the shape gh-ocannl-614 measured the GEBP kernel in: the
     k-loop's work is vector work. An inequality between the two counts rather than a threshold on
     either, so a misclassified move cannot flip it, and it is two-sided in the way that matters --
     it fails both when the vector body collapses to per-lane arithmetic and when the bridges stop
     being whole-vector loads (a per-lane [vec_bridge] arm inside the k-loop would put [lanes]
     scalar conversions against the same [rm * rn] fused updates). Held where the ISA has a fused
     multiply-add, since without one the tile's updates are [fmaf] calls per lane and the row is
     about that instead (the "calls libm" claim above covers it there).

     Held over the FULL passes only. A column-tail pass's grid can be one vector wide, which puts
     its [rm] A splats -- scalar-classified on x86, where [vbroadcastss] is a scalar-single mnemonic
     -- against as few as [rm] fused updates, and a zeroed partial load adds scalar moves of its
     own: the inequality stops measuring the rendering there (clang at [x86-64-v3] reads [vector=10
     scalar_fp=10] on a 4x1 tail it rendered perfectly). The per-geometry FMA claim below is what
     covers the tail passes. *)
  let tile_rows =
    List.filter served ~f:(fun r -> match r.loop.kind with Tile -> true | Reduce -> false)
  in
  let full_pass_rows =
    List.filter tile_rows ~f:(fun r ->
        match r.loop.geometry with Some { pass = Tail; _ } -> false | _ -> true)
  in
  let tile_claim =
    in_piece
      "every register-tiled Tile_mma k-loop does more vector than scalar work where the ISA has a \
       fused multiply-add"
  in
  if List.is_empty full_pass_rows then
    Verdict.skipped ~aggregation:`Environment ~backend:"no accepted target serves the Tile_mma rows"
      tile_claim
  else
    claim_all tile_claim full_pass_rows ~f:(fun r ->
        match counts r with Some c -> c.Census.vector_ops > c.Census.scalar_fp_ops | None -> false);
  (* {2 Per geometry: one vector FMA per C-tile register per k step, and a resident C-tile}

     The two claims gh-ocannl-614's measurement was an asm read of, held over every register-tile
     row -- the default tiles, every seeded alternative, and every column-tail pass -- in every
     column whose ISA serves it (the population of the claim above).

     {b One whole-width vector FMA per update.} A k-step of a [rows x cols] pass issues [rows *
     cols] fused updates, one per C-tile register, and a rendering that kept each one ONE vector
     operation issues exactly that many vector FMAs per k-step, each at the row's vector width. The
     loop may be unrolled, so the count is a positive multiple of the grid rather than equal to it;
     a per-lane rendering of the update issues no vector FMA at all; and an update the compiler
     SPLIT issues a count an unroll by two would also give, at half the width -- which the summed
     register widths ({!Census.counts.vector_fma_bytes}) tell apart. That last one is not
     hypothetical: clang on [-march=x86-64-v4] and [sapphirerapids] prefers 256-bit vectors and
     legalized the 64-byte tile as [ymm] halves, doubling the grid's register demand into a spill,
     until the emission stated the width it meant ([OCANNL_WIDE_VECTOR_KERNEL], gh-ocannl-1103) --
     the clang columns hold it to that. The vector-majority claim above sees none of the three as
     long as the loads around them stay packed. *)
  let geometry_rows =
    List.filter_map tile_rows ~f:(fun r -> Option.map r.loop.geometry ~f:(fun g -> (r, g)))
  in
  let fma_claim =
    in_piece
      "every register-tile accumulator update is one whole-width vector FMA per k step where the \
       ISA has a fused multiply-add"
  in
  let one_whole_fma (r, g) =
    match counts r with
    | Some c ->
        c.Census.vector_fma_ops > 0
        && c.Census.vector_fma_ops % (g.rows * g.cols) = 0
        && c.Census.vector_fma_bytes = c.Census.vector_fma_ops * r.width
    | None -> false
  in
  if List.is_empty geometry_rows then
    Verdict.skipped ~aggregation:`Environment
      ~backend:"no accepted target serves the register-tile rows" fma_claim
  else (
    Verdict.p_all fma_claim geometry_rows ~f:one_whole_fma;
    report fma_claim (List.map geometry_rows ~f:fst) ~f:(fun r ->
        match r.loop.geometry with Some g -> not (one_whole_fma (r, g)) | None -> true));
  (* {b A resident C-tile.} gh-ocannl-614's spill -- 73 stack references in a k-loop that holds none
     when the tile fits -- is the finding this matrix exists to report rather than an asm read to
     rediscover. Claimed where the pass CAN be resident: its accumulator grid, the smaller of its
     two operand sets (the [cols] B rows reused down the rows, or the [rows] A splats reused across
     the columns) and one register for the other operand fit the target's vector registers --
     {!Ir.Register_tile.resident_floor}, the count {!Ir.Register_tile.rn_cap} fits the default tile
     to (gh-ocannl-1285). That is the least any allocation keeping every operand in a register
     needs, so a stack reference there is the allocator's (or the emission's) doing, not the
     geometry's. Held against each COLUMN's register count rather than the one the emitting child
     fitted its geometries to ({!census_registers}), because one kernel is compiled for several
     targets: the 16-byte kernels are fitted to NEON's 32 registers and also compiled for the x86
     columns' 16 -- the rows that fall outside are listed on stderr, where a geometry the target
     cannot hold is visible without failing a golden that is about the emission. *)
  let resident_floor (g : tile_geometry) =
    Ir.Register_tile.resident_floor { rm = g.rows; rn = g.cols; lanes = 1 }
  in
  let fits (r, g) = resident_floor g <= r.caps.vector_registers in
  let resident_rows = List.filter geometry_rows ~f:fits in
  let crowded = List.filter geometry_rows ~f:(fun rg -> not (fits rg)) in
  if not (List.is_empty crowded) then (
    Stdio.eprintf
      "  %d register-tile row(s) whose pass needs more vector registers than the target has (not \
       part of the golden):\n"
      (List.length crowded);
    List.iter crowded ~f:(fun (r, g) ->
        Stdio.eprintf "    %s needs %d of %d -> %s\n" (describe r) (resident_floor g)
          r.caps.vector_registers
          (match r.profile with Some p -> Census.to_line p | None -> "no loop")));
  (* {b No known defects.} The first gcc run of these rows (gh-ocannl-948) found two constructs
     whose k-loop touches the stack although the pass fits, on every x86 column with an FMA --
     defects in the EMISSION, which this claim pinned as CLASSES (a predicate over rows, asked of
     the column's compiler as well as its target) rather than as a list of rows, since which widths
     and targets show them is a fact about the gcc version as much as about the emission
     (gh-ocannl-752's lesson), and a row list would pin CI's compiler. A second claim held that each
     class still reproduced somewhere, so that a fix failed the golden and the class had to leave
     the list: it could only shrink, and it is empty now.

     - The partial-vector column tail, [vtyp x = {0}; __builtin_memcpy(&x, p, <width>)], went
     through a stack slot on every k step (6 to 8 references in a one-column tail). gh-ocannl-1071
     fixed it in the emission: a partial vector crosses lane by lane. - The narrow-storage widening
     bridges ([vec_bridge]'s arms for a storage precision narrower than the compute one) went
     through general-purpose registers ([movq]/[shrq]) and the stack: the (fp16, f32) tile at 12 to
     35 references on gcc 15, where [__builtin_convertvector] from [_Float16] has no packed lowering
     without AVX512-FP16, and on CI's gcc 13 the bf16 tile at [-march=sapphirerapids] (2
     references), where the zero-extension of an 8-byte vector lowered as a split whose temporaries
     spilled a 31-register tile. gh-ocannl-1072 fixed it in the emission: a bridge at an x86
     register's width calls one packed instruction ([Builtins_cc]'s [OCANNL_VEC_WIDEN_*_X<lanes>]).

     The first run that compiled the aarch64 columns found a third construct, which no class had
     covered because none had been compiled: the bf16 tile at 16 bytes and [-O3], 4 references on
     both aarch64 targets. The widening itself was vector; gcc's pre-RA scheduler, on at [-O3] only
     on aarch64, hoisted the four rows' scalar A widenings ([ldrh]/[fmov]/[shl]) above the FMAs, and
     24 accumulators + 6 B vectors + 4 A registers are 34 of 32, so two accumulators went to the
     stack. The emission now widens the A column four rows at a time there
     ({!Ir.C_syntax.vec_widen_rows_macros}): one register, which NEON's by-lane [fmla] reads each
     row from.

     The narrow-storage twins of the partial-tail rows (gh-ocannl-1102) found a fourth, the first
     class's narrow sibling: [vec_bridge]'s bf16 and fp16 arms still crossed a partial vector with a
     width-counted [__builtin_memcpy] against a zeroed one, inside the bridge macros, so the column
     tail's B-row load built its vector in a stack slot on every k step (2 to 4 references) on every
     x86 column with an FMA and on both aarch64 targets, and the store after the k-loop
     round-tripped through one too. The emission now stages the partial column's storage bits lane
     by lane in a whole vector the bridge converts, and the claim below reads the load and the store
     as well as the k-loop.

     The clang x86 columns (gh-ocannl-1103) arrived red on 42 resident rows and on the FMA and
     narrowing claims -- and, once the probes read, on the scalarization claim -- and none of it was
     clang's codegen. Three were this census's READER: clang allocates [%rbp] as a data pointer (a
     tile's B row, [vmovups -460(%rbp), %ymm14]), whose loads read as spills -- a memory operand
     through [%rbp] is now a stack reference only in a function that made it the frame pointer;
     clang loads four fp16 lanes with [vmovsd] where gcc writes [vmovq], which read as scalar FP --
     a scalar move from memory is now a load; and clang annotates a function label ([name: #
     @name]), so the fp16 bridge probes found no function and reported every bridge per lane. The
     fourth was the EMISSION: under clang's 256-bit preference at [x86-64-v4] and [sapphirerapids] a
     64-byte vector the kernel declares is legalized as [ymm] halves, 24 accumulators became 48 and
     spilled (22 to 74 references per k step), and nothing in the kernel said that the width was
     meant. A kernel with a vector wider than 32 bytes now carries [OCANNL_WIDE_VECTOR_KERNEL]
     ([min_vector_width(512)] where the compiler has it), and every clang row reads 0.

     The aarch64 columns under gcc 13 and 14 (gh-ocannl-1158) arrived red on five claims gcc 15
     passes, from two constructs gcc 15 lowers well and its predecessors do not. The bridges:
     [__builtin_convertvector] at NEON's 4-lane width -- the bf16 zero-extension and the fp16
     widening and narrowing -- went lane by lane through general-purpose registers or a scalar
     [fcvt] each, so the bf16 reductions scalarized, the (fp16, f32) tile did more scalar than
     vector work, and the bf16 and fp16 tiles and their column tails spilled. The X4 bridges now
     call [<arm_neon.h>]'s builtins as gcc spells them there, one [shll], [fcvtl] or [fcvtn] each.
     And the schedule: gcc 13's pre-RA scheduler hoisted all four rows' A elements to the top of the
     f32 4x6 tile's k step, 34 of 32 registers, and interleaved the bf16 C-tile's narrowing stores
     until accumulators spilled. A scheduling fence ([OCANNL_TILE_FENCE], gcc on aarch64 only) now
     separates the k step's rows and the narrowing stores. gcc 15's 16-byte rows read exactly as
     before, and over the 72 16-byte tile rows the three majors now read the same totals: 80 scalar
     FP instructions, no stack reference.

     The clang 21 aarch64 proxy (gh-ocannl-1934) arrived red on eight wide-fp16 rows: [mma/f16w] and
     [rt/n99/f16w/alt4x6x4], both ARM targets at -O2 and -O3, each with four stack references. These
     were real vector spills in the k-loop, not the READER: [str q31, [sp]], [ldr q1, [sp, #16]],
     [str q1, [sp, #16]], [ldr q31, [sp]]. Argument loads and frame-record traffic were outside it.
     The EMISSION widened each row's A scalar separately; clang kept four live alongside 24
     accumulators and six B vectors, exceeding NEON's 32 registers. Empty scheduling fences did not
     cure it. The clang aarch64 arm now widens four fp16 A values together with one [fcvtl] and
     supplies the FMAs from lanes of that vector, as the bf16 arm already does. gcc's per-row fp16
     form stays unchanged; the reader and resident claim stay strict.

     A defect found here again is a failure of this claim, which is the point: fix it, or reinstate
     the class list and its reproduction claim with the defect named -- asked of the column's
     compiler ([__clang__] in its predefined macros) where it is one compiler's. *)
  let spills r = match counts r with Some c -> c.Census.stack_refs > 0 | None -> true in
  let resident_claim =
    in_piece
      "no register-tile k-loop references the stack where its pass fits the target's vector \
       registers"
  in
  if List.is_empty resident_rows then
    Verdict.skipped ~aggregation:`Environment
      ~backend:"no accepted target holds a register-tile pass in its vector registers"
      resident_claim
  else claim_none resident_claim (List.map resident_rows ~f:fst) ~f:spills;
  (* {b A resident partial column at its edges too} (gh-ocannl-1102). The claim above reads the
     k-loop; a column tail's partial vector also crosses memory once before it, as the C-tile load,
     and once after it, as the store -- straight-line code no loop of its own carries, so it is read
     by line attribution instead ({!Census.attributed_in}): every instruction the listing attributes
     to a line that moves the partial column ({!field-kernel_loop.edge}), the staging blocks' casts
     and bridge calls included. A value round-tripping through a stack slot begins with a STORE to
     it, which is what the width-counted [__builtin_memcpy] of the storage bridges did at every
     narrow tail's store (found at gh-ocannl-1101): [vmovdqa %xmm0, (%rsp)] then [movzwl 4(%rsp)]
     for a three-lane fp16 store, 5 to 16 stack writes on these lines per row before the fix. So the
     reading is stack WRITES, not references: the bf16 narrowing's rounding constants are loop
     invariants the enclosing pass hoists, and where its registers run out gcc reloads them at the
     bridge call -- a read of a slot written once, outside, which reads 1 to 3 references on the
     fixed rows at [x86-64-v3], [x86-64-v4] and [sapphirerapids]. A row whose lines carry no
     instruction at all fails too: the reading would be vacuous. *)
  let edge_claim =
    in_piece
      "no register-tile column tail stores its partial vector to the stack where its pass fits the \
       target's vector registers"
  in
  let edge_rows =
    List.filter_map resident_rows ~f:(fun (r, _) -> Option.map r.edge_profile ~f:(fun p -> (r, p)))
  in
  let edge_spills (_, (p : Census.counts)) = p.instructions = 0 || p.stack_writes > 0 in
  if List.is_empty edge_rows then
    Verdict.skipped ~aggregation:`Environment
      ~backend:"no accepted target holds a register-tile column tail in its vector registers"
      edge_claim
  else (
    Verdict.p_none edge_claim edge_rows ~f:edge_spills;
    List.iter edge_rows ~f:(fun ((r, p) as row) ->
        if edge_spills row then
          Stdio.eprintf
            "  %s violates %S: edge insns=%d stack=%d writes=%d (not part of the golden)\n"
            (describe r) edge_claim p.Census.instructions p.Census.stack_refs p.Census.stack_writes))

let () =
  match (Array.to_list Stdlib.Sys.argv, Stdlib.Sys.getenv_opt "CC_MARCH_CENSUS_EMIT") with
  | [ _; "--cache-probe"; src; asm; report ], _ -> cache_probe_child ~src ~asm ~report
  | _, Some dir -> build dir
  | args, None ->
      let exe = Stdlib.Sys.executable_name in
      let usage () =
        failwith
          (Printf.sprintf "usage: %s emission DUNE_FILE | %s PIECE, where PIECE is one of: %s" exe
             exe
             (String.concat ~sep:", " (List.map (pieces ()) ~f:piece_name)))
      in
      let piece, run =
        match args with
        | [ _; "emission"; dune_file ] -> (Emission, fun ~root -> emission ~exe ~root ~dune_file)
        | [ _; "emission-outlined" ] ->
            (Emission_outlined, fun ~root -> emission_outlined ~exe ~root)
        | [ _; name ] -> (
            match List.find (pieces ()) ~f:(fun p -> String.equal (piece_name p) name) with
            | Some (Columns { width; fp16; family } as piece) ->
                let columns =
                  List.Assoc.find_exn (toolchain_families ()) family ~equal:String.equal
                in
                (piece, fun ~root -> census ~exe ~root ~piece ~width ~fp16 ~columns)
            | Some (Emission | Emission_outlined) | None -> usage ())
        | _ -> usage ()
      in
      (* Each piece in a directory of its own: the pieces run concurrently, in one dune action
         directory, and each empties its directory first. *)
      let root =
        Stdlib.Filename.concat
          (Stdlib.Filename.concat (Stdlib.Sys.getcwd ()) "cc_march_census_kernels")
          (piece_name piece)
      in
      rm_rf root;
      mkdir_p root;
      let start = Unix.gettimeofday () in
      run ~root;
      Stdio.eprintf "cc census piece %s: %.0fs (not part of the golden)\n" (piece_name piece)
        (Unix.gettimeofday () -. start)
