open Base

(* Whether bf16 reduction accumulators reside in f32 on this backend: under [Numerics.Bf16_wide],
   and since gh-ocannl-2029 under [Bf16_auto] too -- only [Bf16_narrow] (the [approximate] profile's
   pin) keeps the [simdgroup_bfloat8x8] accumulator and storage-width serial accumulators. Why
   (measured on an M4 Max, mixed-sign bf16-exact inputs, K = 8..256): the uniform-bf16
   [simdgroup_multiply_accumulate] is a k-blocked schedule of its own -- it sums each 8-deep k block
   in f32 and rounds to bf16 once per block -- while the serial bfloat loop is a per-step FMA
   rounded to bf16, so the two narrow legs disagree in most cells of any reduction whose partials
   leave bf16's exact range (the 8-deep blocks are the more accurate). The wide arm
   ([simdgroup_float8x8] over bfloat operand fragments) is an f32 FMA chain in k order whose
   partials equal the serial f32 accumulation BITWISE, so under the wide resolution a seeded tile
   and its serial twin narrow once, to the same value, and [tune] crowning a tile changes no value.
   (f16 needs no counterpart: both its tile and its serial loop are per-step half FMAs, bitwise
   equal.) The one predicate behind [Metal_backend]'s [accum_prec] and [mma_accumulator], so
   emission and residency cannot disagree; read per call, never folded into the lazily cached device
   descriptor. The cache key follows by derivation
   ([Device_description.codegen_capabilities_fingerprint] tabulates [accum_prec] and [mma_arm],
   gh-ocannl-1117/1153). Pinned by [test/operations/mma_bf16_seed_parity]. *)
let bf16_accum_wide () =
  match (Numerics.get ()).Numerics.bf16_arithmetic with
  | Numerics.Bf16_auto | Numerics.Bf16_wide -> true
  | Numerics.Bf16_narrow -> false

(* Whether [Numerics.Fp16_auto] resolves wide on this backend: no (gh-ocannl-2195, reaffirmed by
   gh-ocannl-2372). The storage-width [simdgroup_half8x8] accumulate and the half serial loop are
   both per-step half FMAs on the M4 Max (gh-ocannl-2151's census), bitwise equal, so the narrow
   auto is schedule-uniform here; CUDA and HIP, whose f16-accumulate tensor units narrow at other
   points, resolve it wide. Even after gh-ocannl-2372's per-simdgroup scratch boundary made wide f16
   n=2048 GEMM tiles 4.2x faster than narrow tiles (0.864x vs narrow's fastest regtile), tuned
   [gpt2_mini_train] f16 training on M4 Max (mac-studio, macOS 27.2.1) showed no gain (88.416 ms
   wide vs 87.531 ms narrow, paired 1.011 [0.989-1.040], f32 control 0.998 [0.992-1.006]), so
   [Fp16_auto] stays narrow while explicit [Fp16_wide] carries the fast wide tile. Published to
   seeding as [capability.mma_f16_auto_wide]. *)
let fp16_auto_wide = false

(* Whether this backend floors [Numerics.Fp16_prefer_narrow] (the profiles' request) to its auto: no
   (gh-ocannl-2233); it resolves as [Fp16_narrow], which is what auto means here anyway. Published
   to seeding as [capability.mma_f16_narrow_floored]. *)
let fp16_narrow_floored = false

let fp16_accum_wide () =
  Numerics.fp16_accum_wide ~auto_wide:fp16_auto_wide ~narrow_floored:fp16_narrow_floored ()

(* The one combination resolver both MMA hooks consult: the precision a storage triple's accumulator
   fragment resides at, every fragment type then following from its precision
   ([mma_fragment_types]); [mma_d_boundary_lines] converts at the destination boundary exactly where
   the accumulator's and the destination's differ. Arms and [capability]'s STORAGE triples must
   correspond: an advertised triple with no arm makes autotune time seeds that render the scalar
   fallback, and an arm with no triple is never seeded. [test/operations/mma_format_arm_tables]
   checks the correspondence as a pure query, under every numerics policy (gh-ocannl-1246);
   [schedule_mma_matmul]'s format-triple leg ties it to the rendering on the device. [mma_arm]
   publishes this table to the schedule cache's identity (gh-ocannl-1153). *)
let mma_accumulator ~d_prec ~a_prec ~b_prec =
  match (a_prec, b_prec, d_prec) with
  | Ops.Single_prec _, Ops.Single_prec _, Ops.Single_prec _ -> Some Ops.single
  (* gh-ocannl-923: half operands into f32 destination STORAGE. The mixed multiply surface is
     gh-ocannl-837's wide-f16 one ([simdgroup_multiply_accumulate] over half A/B fragments and a
     float accumulator), but the destination already is the accumulator's type, so there is no
     staging fragment and no conversion: [simdgroup_load]/[simdgroup_store] move the float tile
     directly, in both emission scopes. Independent of [fp16_arithmetic], which is about f16
     DESTINATIONS. *)
  | Ops.Half_prec _, Ops.Half_prec _, Ops.Single_prec _ -> Some Ops.single
  | Ops.Half_prec _, Ops.Half_prec _, Ops.Half_prec _ when fp16_accum_wide () -> Some Ops.single
  | Ops.Half_prec _, Ops.Half_prec _, Ops.Half_prec _ -> Some Ops.half
  (* The bf16 twins of the two f16 arms above (gh-ocannl-923, completing gh-ocannl-838's [Bf16_wide]
     on Metal): [simdgroup_multiply_accumulate] is generic over its operand element type, and bfloat
     operands into a float accumulator compile and execute on Apple silicon (schedule_mma_matmul's
     bf32 and [Bf16_wide] legs, M4 Max). The f32-storage arm needs no conversion; the wide arm
     converts at the bfloat destination through the per-simdgroup threadgroup scratch exactly as the
     wide-f16 one does (gh-ocannl-2372). Since gh-ocannl-2029 the wide arm is [Bf16_auto]'s too
     ([bf16_accum_wide]); only [Bf16_narrow] reaches the bfloat accumulator, whose 8-deep blocks
     narrow differently from the per-step serial loop. *)
  | Ops.Bfloat16_prec _, Ops.Bfloat16_prec _, Ops.Single_prec _ -> Some Ops.single
  | Ops.Bfloat16_prec _, Ops.Bfloat16_prec _, Ops.Bfloat16_prec _ when bf16_accum_wide () ->
      Some Ops.single
  | Ops.Bfloat16_prec _, Ops.Bfloat16_prec _, Ops.Bfloat16_prec _ -> Some Ops.bfloat16
  | _ -> None

(* Both hooks consult one table in both scopes, and the Apple7 gate is the device's
   ([hardware_limits.mma]), so the arm names no floor. *)
let mma_arm ~a_prec ~b_prec ~d_prec ~scope:_ =
  Option.map (mma_accumulator ~d_prec ~a_prec ~b_prec) ~f:(fun arm_accumulator ->
      { Device_description.arm_name = "simdgroup"; arm_accumulator; arm_floor = None })

(* [simdgroup_matrix] (docs/design/tensorize-mma.md): 8x8x8 tiles cooperatively held by the
   32-thread simdgroup. Supported storage precisions are decided per call by [mma_accumulator]
   (f32/f16/bf16 uniform, plus f16 or bf16 operands into f32 storage since gh-ocannl-923); under
   [Fp16_wide], the uniform-f16 storage arm uses an f32 accumulator fragment and converts only at
   the destination boundary (gh-ocannl-837). *)
let capability =
  {
    Device_description.mma_simd_width = 32;
    mma_tile = (8, 8, 8);
    (* These triples describe storage formats, one per [mma_accumulator] arm. The wide-f16 exception
       below uses the same f16 storage triple with an f32 accumulator fragment internally. *)
    mma_format_tiles =
      [
        ( (Device_description.Mma_f32, Device_description.Mma_f32, Device_description.Mma_f32),
          (8, 8, 8) );
        ( (Device_description.Mma_f16, Device_description.Mma_f16, Device_description.Mma_f16),
          (8, 8, 8) );
        (* gh-ocannl-923: half fragments into a float accumulator that IS the f32 destination's
           storage — no boundary conversion, so both emission scopes and no policy gate. *)
        ( (Device_description.Mma_f16, Device_description.Mma_f16, Device_description.Mma_f32),
          (8, 8, 8) );
        ( (Device_description.Mma_bf16, Device_description.Mma_bf16, Device_description.Mma_bf16),
          (8, 8, 8) );
        (* gh-ocannl-923: its bf16 twin, bfloat fragments into the f32 destination. *)
        ( (Device_description.Mma_bf16, Device_description.Mma_bf16, Device_description.Mma_f32),
          (8, 8, 8) );
      ];
    (* MSL's generic [simdgroup_multiply_accumulate] accepts half A/B fragments and an f32
       accumulator. [mma_syntax]/[mma_fragment_syntax] bridge that accumulator to f16 destination
       storage elementwise at the outer boundary (gh-ocannl-837). *)
    mma_f16_wide_acc_scopes =
      [ Device_description.Mma_per_statement; Device_description.Mma_fragment_scope ];
    mma_f16_auto_wide = fp16_auto_wide;
    mma_f16_narrow_floored = fp16_narrow_floored;
    (* gh-ocannl-923: the uniform-bf16 arm's wide counterpart, the same float accumulator and
       coordinate-table boundary in both hooks. *)
    mma_bf16_wide_acc_scopes =
      [ Device_description.Mma_per_statement; Device_description.Mma_fragment_scope ];
    (* Metal banks too, but [simdgroup_load] takes a plain pointer and leading dimension — no
       [ldmatrix] analogue (gh-ocannl-481 item 3, D3). *)
    mma_staged_layouts = [];
    mma_pipeline_depths = [ 2 ];
  }

let tile = 8

(* One 8x8 operand tile at role-space block [(row_i, col_i)] from [ptr]: transposed storage keeps
   the operand's own leading dimension and indexes the STORED matrix at [(col_i, row_i)];
   [simdgroup_load]'s [transpose_matrix] flag transposes the tile in flight. *)
let load_line frag ptr ~row_i ~col_i ld ~transpose =
  if transpose then
    Printf.sprintf
      "    simdgroup_load(%s, %s + %s * %d * %d + %s * %d, (ulong)%d, ulong2(0), true);" frag ptr
      col_i tile ld row_i tile ld
  else
    Printf.sprintf "    simdgroup_load(%s, %s + %s * %d * %d + %s * %d, (ulong)%d);" frag ptr row_i
      tile ld col_i tile ld

(* The serial [k] extent of one block statement, shared by the self-contained rendering ([acc] = its
   block-local [__mma_acc]) and the update-only one against a resident fragment array
   (gh-ocannl-480): per reduction step, the row of [nt] [b] fragments, then for each of the [mt] [a]
   fragments its updates across that row. Each fragment is one whole [simdgroup_load], once per
   step, reused across the other operand's free axis: what [operand_fragments] says. *)
let k_loop_lines ~a_frag ~b_frag ~acc ~ta ~tb ~lda ~ldb ~m ~n ~k =
  let mt = m / tile and nt = n / tile and kt = k / tile in
  [
    Printf.sprintf "for (int __ki = 0; __ki < %d; ++__ki) {" kt;
    Printf.sprintf "  %s __mma_bf[%d];" b_frag nt;
    Printf.sprintf "  for (int __ni = 0; __ni < %d; ++__ni) {" nt;
    load_line "__mma_bf[__ni]" "__mma_bp" ~row_i:"__ki" ~col_i:"__ni" ldb ~transpose:tb;
    "  }";
    Printf.sprintf "  for (int __mi = 0; __mi < %d; ++__mi) {" mt;
    Printf.sprintf "    %s __mma_af;" a_frag;
    load_line "__mma_af" "__mma_ap" ~row_i:"__mi" ~col_i:"__ki" lda ~transpose:ta;
    Printf.sprintf "    for (int __ni = 0; __ni < %d; ++__ni) {" nt;
    Printf.sprintf
      "      simdgroup_multiply_accumulate(%s[__mi][__ni], __mma_af, __mma_bf[__ni], \
       %s[__mi][__ni]);"
      acc acc;
    "    }";
    "  }";
    "}";
  ]

(* [k_loop_lines]' loads, as the cost model counts them (gh-ocannl-1456): the arm's own [tile]
   cubed, each fragment once per reduction step, loaded whole by one [simdgroup_load]. The same in
   both emission scopes, whose hooks share [k_loop_lines]. *)
let operand_fragments ~a_prec ~b_prec ~d_prec ~scope:_ =
  Option.map (mma_accumulator ~d_prec ~a_prec ~b_prec) ~f:(fun _ ->
      { Device_description.mf_tile = (tile, tile, tile); mf_reloads = false })

(* [simdgroup_load] takes a plain pointer and leading dimension; the hooks decline a swizzled
   operand (gh-ocannl-481 item 3, D2) and every load [k_loop_lines] emits is that whole-fragment
   call, so no operand of an accepted call loads through a swizzle-aware matrix load. *)
let operand_loads ~a_prec:_ ~b_prec:_ ~d_prec:_ ~scope:_ ~ta:_ ~tb:_ ~a:_ ~b:_ =
  (Device_description.Fragment_load, Device_description.Fragment_load)

(* --- MSL text of the hooks --- *)

open PPrint

let simdgroup_fragment = function
  | Ops.Single_prec _ -> "simdgroup_float8x8"
  | Ops.Half_prec _ -> "simdgroup_half8x8"
  | Ops.Bfloat16_prec _ -> "simdgroup_bfloat8x8"
  | prec -> invalid_arg ("Metal_mma.simdgroup_fragment: " ^ Ops.prec_string prec)

(* [(accumulator, a, b, destination)] fragment types of [mma_accumulator]'s arm. *)
let mma_fragment_types ~d_prec ~a_prec ~b_prec =
  Option.map (mma_accumulator ~d_prec ~a_prec ~b_prec) ~f:(fun acc_prec ->
      ( simdgroup_fragment acc_prec,
        simdgroup_fragment a_prec,
        simdgroup_fragment b_prec,
        simdgroup_fragment d_prec ))

(* gh-ocannl-2372: stage the converted destination boundary through a per-simdgroup 8x8 [float]
   scratch in [threadgroup] memory rather than elementwise [thread_elements()] through a coordinate
   table (gh-ocannl-1075). Each simdgroup owns 64 [float]s (256 B) indexed by [ocannl_simdgroup],
   and its 32 lanes widen/narrow their two cells via [ocannl_simd_lane] between
   [simdgroup_barrier(mem_flags::mem_threadgroup)] pairs around [simdgroup_load]/[simdgroup_store].
   That keeps the accumulator out of [thread_elements()] while preserving the exact
   [(float)]/[(half)]/[(bfloat)] conversions, and requires no kernel-prologue initialization because
   every cell is written before it is read. One array per kernel serves every converted scope in
   sequence (gh-ocannl-1255). *)
let mma_d_scratch_tile_elems = tile * tile
let mma_d_scratch_prec = Ops.single
let mma_simd_width = capability.mma_simd_width

(* Whether the destination boundary converts: the accumulator fragment type differs from the
   destination's. The one predicate behind the scratch, the boundary lines and the estimate. *)
let mma_d_converts ~acc_frag ~d_frag = not (String.equal acc_frag d_frag)

let triple_converts (d_prec, a_prec, b_prec) =
  match mma_fragment_types ~d_prec ~a_prec ~b_prec with
  | Some (acc_frag, _, _, d_frag) -> mma_d_converts ~acc_frag ~d_frag
  | None -> false

let mma_d_scratch_elems ~workgroup_threads ~triples =
  if not (List.exists triples ~f:triple_converts) then 0
  else
    let simdgroups = Int.max 1 ((workgroup_threads + mma_simd_width - 1) / mma_simd_width) in
    simdgroups * mma_d_scratch_tile_elems

let mma_kernel_prologue ~typ_of_prec ~workgroup_threads ~triples =
  let elems = mma_d_scratch_elems ~workgroup_threads ~triples in
  if elems = 0 then []
  else
    let typ = typ_of_prec mma_d_scratch_prec in
    [
      Printf.sprintf "threadgroup %s ocannl_mma_dscr[%d];" typ elems;
      Printf.sprintf "threadgroup %s *__mma_dscr = ocannl_mma_dscr + ocannl_simdgroup * %d;" typ
        mma_d_scratch_tile_elems;
    ]

(* The scratch's bytes, for the schedule-level shared-memory estimate (gh-ocannl-1205,
   gh-ocannl-2372): the same predicate and sizing helper as [mma_kernel_prologue], once per kernel
   (gh-ocannl-1255) and scaled by the workgroup's simdgroup count. *)
let mma_kernel_workgroup_bytes ~workgroup_threads ~triples =
  mma_d_scratch_elems ~workgroup_threads ~triples * Ops.prec_in_bytes mma_d_scratch_prec

let mma_d_boundary_lines ~dir ~acc_frag ~d_frag ~acc ~ldd ~mt ~nt =
  let ptr = Printf.sprintf "__mma_dp + __mi * %d * %d + __ni * %d" tile ldd tile in
  let frag = Printf.sprintf "%s[__mi][__ni]" acc in
  let inner =
    if not (mma_d_converts ~acc_frag ~d_frag) then
      [
        (match dir with
        | `Load -> Printf.sprintf "simdgroup_load(%s, %s, (ulong)%d);" frag ptr ldd
        | `Store -> Printf.sprintf "simdgroup_store(%s, %s, (ulong)%d);" frag ptr ldd);
      ]
    else
      let d_elem =
        match d_frag with
        | "simdgroup_half8x8" -> "half"
        | "simdgroup_bfloat8x8" -> "bfloat"
        | _ -> invalid_arg ("Metal_mma.mma_d_boundary_lines: unconverted " ^ d_frag)
      in
      let cell = Printf.sprintf "(%s)[(__e >> 3) * %d + (__e & 7)]" ptr ldd in
      let loop body =
        Printf.sprintf "  for (int __e = (int)ocannl_simd_lane; __e < %d; __e += %d) %s"
          mma_d_scratch_tile_elems mma_simd_width body
      in
      let sg_barrier = "  simdgroup_barrier(mem_flags::mem_threadgroup);" in
      [ "{ /* simdgroup converted d boundary: staged via ocannl_mma_dscr */" ]
      @ (match dir with
        | `Load ->
            [
              loop (Printf.sprintf "__mma_dscr[__e] = (float)%s;" cell);
              sg_barrier;
              Printf.sprintf "  simdgroup_load(%s, __mma_dscr, (ulong)%d);" frag tile;
              sg_barrier;
            ]
        | `Store ->
            [
              Printf.sprintf "  simdgroup_store(%s, __mma_dscr, (ulong)%d);" frag tile;
              sg_barrier;
              loop (Printf.sprintf "%s = (%s)__mma_dscr[__e];" cell d_elem);
              sg_barrier;
            ])
      @ [ "}" ]
  in
  [
    Printf.sprintf "for (int __mi = 0; __mi < %d; ++__mi) {" mt;
    Printf.sprintf "  for (int __ni = 0; __ni < %d; ++__ni) {" nt;
  ]
  @ List.map inner ~f:(fun line -> "    " ^ line)
  @ [ "  }"; "}" ]

let mma_address_space = function
  | `Device -> Some "device"
  | `Shared -> Some "threadgroup"
  | `Thread | `Fragment _ -> None

(* All three emission paths load A and B with [simdgroup_load]. The update-only path already has a
   destination fragment, while the other two also load/store D at the boundary. *)
let mma_tile_fragments ~mma_available ~d_prec ~a_prec ~b_prec ~m ~n ~k ~d_layout
    ~a:(a_space, a_layout) ~b:(b_space, b_layout) =
  (* Metal has no [ldmatrix]-style load for swizzled storage (gh-ocannl-481). *)
  match (d_layout, a_layout, b_layout, mma_address_space a_space, mma_address_space b_space) with
  | `Plain, `Plain, `Plain, Some a_as, Some b_as when m % tile = 0 && n % tile = 0 && k % tile = 0
    ->
      Option.bind (mma_fragment_types ~d_prec ~a_prec ~b_prec) ~f:(fun types ->
          Option.some_if (mma_available ()) (types, a_as, b_as))
  | _ -> None

let ptr_decl name aspace elem ptr =
  string (Printf.sprintf "%s %s *%s = " aspace elem name) ^^ ptr ^^ semi

(* Cooperative tile-MMA emission for [Low_level.Tile_mma] via MSL [simdgroup_matrix]
   (docs/design/tensorize-mma.md §4): fragment blocks of 8×8 tiles held jointly by the 32-thread
   simdgroup, loaded with [simdgroup_load] straight from [device] memory or [threadgroup] tiles
   (i.e. out of [Stage]'s shared staging), accumulated with [simdgroup_multiply_accumulate], stored
   once at the end — the accumulator fragments are resident across the whole [k] extent of the block
   statement. Transposed-stored operands ([ta]/[tb]) load with [simdgroup_load]'s [transpose_matrix]
   flag and swapped tile-offset arithmetic. Declines (fallback path) on: a precision combination
   [mma_fragment_types] does not resolve, extents not multiples of 8, thread-space (stack-array)
   operands (not loadable by [simdgroup_load]), and devices below the Apple7 family. *)
let mma_syntax ~typ_of_prec ~mma_available ~d_prec ~a_prec ~b_prec ~ta ~tb ~m ~n ~k
    ~d:(d_ptr, ldd, d_space, d_layout) ~a:(lda, a_space, a_layout) ~b:(ldb, b_space, b_layout) =
  let fragments =
    mma_tile_fragments ~mma_available ~d_prec ~a_prec ~b_prec ~m ~n ~k ~d_layout
      ~a:(a_space, a_layout) ~b:(b_space, b_layout)
  in
  match (fragments, d_space) with
  | Some ((_acc_frag, a_frag, b_frag, _d_frag), a_as, b_as), `Fragment fragment ->
      let body_lines = k_loop_lines ~a_frag ~b_frag ~acc:fragment ~ta ~tb ~lda ~ldb ~m ~n ~k in
      let body ~a_ptr ~b_ptr =
        ptr_decl "__mma_ap" (Printf.sprintf "const %s" a_as) (typ_of_prec a_prec) a_ptr
        ^^ hardline
        ^^ ptr_decl "__mma_bp" (Printf.sprintf "const %s" b_as) (typ_of_prec b_prec) b_ptr
        ^^ hardline
        ^^ separate_map hardline string body_lines
      in
      Some
        (fun ~a_ptr ~b_ptr ->
          group
            (string (Printf.sprintf "{ /* tile_mma fragment update %dx%dx%d */" m n k)
            ^^ nest 2 (hardline ^^ body ~a_ptr ~b_ptr)
            ^^ hardline
            ^^ string "threadgroup_barrier(mem_flags::mem_threadgroup);"
            ^^ hardline ^^ rbrace))
  | _ -> (
      match (fragments, mma_address_space d_space) with
      | Some ((acc_frag, a_frag, b_frag, d_frag), a_as, b_as), Some d_as ->
          let mt = m / tile and nt = n / tile in
          (* Bracketing barriers: sibling statements (zeroing of [d], cooperative staging) execute
             lane-partitioned, so the fragment loads must observe the other lanes' writes, and later
             statements the stores. Uniform per the barrier-strength validation. *)
          let barrier =
            "threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);"
          in
          let body_lines =
            [ barrier; Printf.sprintf "%s __mma_acc[%d][%d];" acc_frag mt nt ]
            @ mma_d_boundary_lines ~dir:`Load ~acc_frag ~d_frag ~acc:"__mma_acc" ~ldd ~mt ~nt
            @ k_loop_lines ~a_frag ~b_frag ~acc:"__mma_acc" ~ta ~tb ~lda ~ldb ~m ~n ~k
            @ mma_d_boundary_lines ~dir:`Store ~acc_frag ~d_frag ~acc:"__mma_acc" ~ldd ~mt ~nt
            @ [ barrier ]
          in
          let body ~a_ptr ~b_ptr =
            ptr_decl "__mma_dp" d_as (typ_of_prec d_prec) d_ptr
            ^^ hardline
            ^^ ptr_decl "__mma_ap" (Printf.sprintf "const %s" a_as) (typ_of_prec a_prec) a_ptr
            ^^ hardline
            ^^ ptr_decl "__mma_bp" (Printf.sprintf "const %s" b_as) (typ_of_prec b_prec) b_ptr
            ^^ hardline
            ^^ separate_map hardline string body_lines
          in
          Some
            (fun ~a_ptr ~b_ptr ->
              group
                (string (Printf.sprintf "{ /* tile_mma %dx%dx%d */" m n k)
                ^^ nest 2 (hardline ^^ body ~a_ptr ~b_ptr)
                ^^ hardline ^^ rbrace))
      | _ -> None)

(* Cross-[k_o] accumulator residency (gh-ocannl-480): one marked local tile becomes a
   simdgroup-fragment array whose load/store bracket the whole serial reduction. The nested
   [Tile_mma] calls see [`Fragment fragment] and therefore emit update-only MMA steps. *)
let mma_fragment_syntax ~typ_of_prec ~mma_available ~d_prec ~a_prec ~b_prec ~m ~n ~k ~fragment
    ~target:(d_ptr, ldd, d_space, d_layout) ~a:(_, a_space, a_layout) ~b:(_, b_space, b_layout)
    ~body =
  let fragments =
    mma_tile_fragments ~mma_available ~d_prec ~a_prec ~b_prec ~m ~n ~k ~d_layout
      ~a:(a_space, a_layout) ~b:(b_space, b_layout)
  in
  match (fragments, mma_address_space d_space) with
  | Some ((acc_frag, _a_frag, _b_frag, d_frag), _, _), Some d_as ->
      let mt = m / tile and nt = n / tile in
      let barrier = "threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);" in
      let lines_before =
        [ barrier; Printf.sprintf "%s %s[%d][%d];" acc_frag fragment mt nt ]
        @ mma_d_boundary_lines ~dir:`Load ~acc_frag ~d_frag ~acc:fragment ~ldd ~mt ~nt
        @ [ "/* simdgroup fragment reduction body begins */" ]
      in
      let lines_after =
        [ "/* simdgroup fragment reduction body ends */" ]
        @ mma_d_boundary_lines ~dir:`Store ~acc_frag ~d_frag ~acc:fragment ~ldd ~mt ~nt
        @ [ barrier ]
      in
      let d_decl = ptr_decl "__mma_dp" d_as (typ_of_prec d_prec) d_ptr in
      Some
        (group
           (string (Printf.sprintf "{ /* simdgroup fragment %dx%d across k_o */" m n)
           ^^ nest 2
                (hardline ^^ d_decl ^^ hardline
                ^^ separate_map hardline string lines_before
                ^^ hardline ^^ body () ^^ hardline
                ^^ separate_map hardline string lines_after)
           ^^ hardline ^^ rbrace))
  | _ -> None
