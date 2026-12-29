(** What the codegen-text scan calls a member, on input built to break it rather than on whatever
    the repository happens to hold today (gh-ocannl-712).

    The live census in [codegen_text_inventory] exercises only the shapes some golden or some test
    currently spells, and both halves of the classifier are wrong in ways that are silent. A marker
    that stops matching shrinks the inventory rather than failing it, so a golden quietly leaves the
    list a codegen author reads. A marker that matches too much adds a file nobody has to re-run,
    which is the cheaper error but trains the reader to skim. And on the source side an unrecognised
    idiom loses the fragment, not the file, so the inventory keeps looking complete.

    So each rule is pinned here on input of its own, and -- for every marker whose needle a claim
    label could plausibly contain -- beside the nearest thing that must NOT be a member: a
    {!Verdict} line quoting the kernel's vocabulary, a memory-mode table naming [On_device], prose
    about how a constant is spelled. Those are the negative controls of the RULE. *)

(* This file's own fixtures spell emitted-kernel syntax, and this file is deliberately NOT a member
   of either population: the fixtures are inputs to the classifier, not assertions about a kernel
   this repository emits, so a codegen change owes them nothing. What decides that is the rule
   itself rather than an exemption -- the source rule asks whether a file READS generated source,
   and nothing here does. *)

(* cc-fp-contract: not-executed -- the bitwise text is fixture prose a codegen-text scan
   classifies *)

open Base
module Scan = Test_scan.Codegen_text_scan
module Attempt = Test_scan.Scan_attempt
module Rerun = Test_scan.Rerun_aliases
module Exec = Test_scan.Kernel_exec_scan

let printf = Stdio.printf
let fail fmt = Printf.ksprintf Verdict.fail fmt

(** How a classified golden reads, for comparison: the families, then where the evidence came from.
    [none] is a file the scan does not call a member. *)
let render_golden = function
  | None -> "none"
  | Some (g : Scan.golden) ->
      Printf.sprintf "[%s]%s%s"
        (String.concat ~sep:" " g.Scan.families)
        (match g.Scan.by_extension with Some ext -> " extension " ^ ext | None -> "")
        (match g.Scan.tags with [] -> "" | tags -> " markers " ^ String.concat ~sep:" " tags)

let c_kernel =
  {|
 void zero_out_codegen(
    float *restrict out) {

  /* Local declarations and initialization. */
  float acc_a[2] __attribute__((aligned(32))) = {0};

  /* Main logic. */
  for (int32_t i2 = 0; i2 <= 1; ++i2) {
    acc_a[i2] = (float)(0.0);
  }
}
|}

let golden_cases =
  [
    (* The marker families, each on the text it was written for. *)
    ( "a C kernel is a member by its markers, under any name",
      "some_test.expected",
      c_kernel,
      "[c] markers c-align-attr c-decl-banner c-for c-logic-banner c-prec-cast c-restrict" );
    ( "a CUDA kernel names the launch vocabulary",
      "gpu_test.expected",
      "__global__ void k(float *restrict o) { o[threadIdx.x] = (float)(1.0); }",
      "[c cuda] markers c-prec-cast c-restrict cuda-kernel" );
    ( "a Metal kernel names its address spaces",
      "msl_test.expected",
      "kernel void k(device float *o [[buffer(0)]]) { threadgroup float frag[8]; }",
      "[metal] markers metal-kernel" );
    ( "the compact IR serialization is an assignment without the spaces",
      "canonical_render.expected",
      "rendering:\n\
      \       c;zero <cr_out>;for b0=0..2@Grid{set \
       <cr_out>[(2*b0+1*b1+5),]:=scope(<cr_acc>.1)[b0,]{nop;};}\n\
      \       an alpha-variant lowering renders identically: true\n",
      "[ll] markers ll-assign" );
    ( "a low-level IR dump is a member by its loop headers and assignments",
      "dump_test.expected",
      "c_fwd (): /* c fwd */\n  for i10 = 0 to 2 {\n    a[i10] := 5*i10;\n  }\n  /* end */",
      "[ll] markers ll-assign ll-end ll-loop" );
    ( "a routine log carries both the IR line and the C rendering",
      "run-cc-0-0.log.expected",
      "COMMENT: init params for g\n# a[0] := -4.0;\na[0]{=MAYBE UNINITIALIZED} = (float)(-4.0)",
      "[c ll routine-log] markers c-prec-cast ll-assign routine-log" );
    (* Declared by extension: a member whatever it holds, because the name says which artifact it
       snapshots. A machine without the toolchain records a notice here and the file is still that
       backend's snapshot, to be re-recorded when the hardware next runs. *)
    ( "a snapshot is a member by its extension whatever it holds",
      "top_down_prec.cu.expected",
      "CUDA is not available on this machine.\n",
      "[cuda] extension .cu.expected" );
    ( "a declaring extension names the substrate; markers stay as evidence",
      "top_down_prec.metal.expected",
      "kernel void k() { }",
      "[metal] extension .metal.expected markers metal-kernel" );
    ( "HIP spells CUDA's launch vocabulary, and is still HIP",
      "zero_out_local_decl.hip.expected",
      "__global__ void k(float *restrict o) { o[threadIdx.x] = (float)(1.0); }",
      "[hip] extension .hip.expected markers c-prec-cast c-restrict cuda-kernel" );
    ( "a .hip snapshot is its own family, not CUDA's",
      "x.hip.expected",
      "nothing here\n",
      "[hip] extension .hip.expected" );
    ( "an .ll snapshot is declared even when the dump is empty",
      "x.ll.expected",
      "",
      "[ll] extension .ll.expected" );
    (* The negative controls: the nearest legitimate goldens the classifier must leave alone. Every
       one of these is a real shape from this repository's test output. *)
    ( "a verdict quoting the kernel's vocabulary is prose, not Metal",
      "schedule_pad.expected",
      "padded GPU intrinsics fire against the threadgroup fragment: true\n\
       padded 33x65x70 runs the register-tiled micro-kernel: true\n",
      "none" );
    ( "a claim about how a constant is spelled is not a constant",
      "prose.expected",
      "every emitted float constant carries a radix point, as in (float)(0.0): true\n",
      "none" );
    ( "a PASS column is a verdict however it reads",
      "columns.expected",
      "the kernel declares threadgroup float fragments: PASS\n",
      "none" );
    ( "a memory-mode table is not device code",
      "test_metal_storage_mode.expected",
      "On_device              -> Shared\nOn_host                -> Managed\n",
      "none" );
    ( "a numeric table of shapes is not a loop nest",
      "shapes.expected",
      "batch 4 x input 3 -> output 2\ntotal elements: 24\n",
      "none" );
    ( "a failure line is a verdict too",
      "failed.expected",
      "FAIL: the kernel contains (float)(0.0) where it should not\n",
      "none" );
  ]

(** The emitters these cases are written against.

    A FIXTURE, not the frontier. The live census derives its set from the compiler libraries'
    compiled interfaces ({!Emitter_frontier}, gh-ocannl-748) and [emitter_frontier_cases] controls
    that derivation on interfaces built to break it; what is pinned HERE is what the scan does with
    such a set once it has one -- which call sites it recognises, which it refuses, and where the
    text a buffer-writing emitter deposits travels. *)
let emitters =
  let emitter ?(destinations = []) name origin =
    { Scan.emitter_name = name; Scan.origins = [ origin ]; Scan.destinations }
  in
  [
    emitter "compile_proc" "Ir.C_syntax.C_syntax.compile_proc";
    emitter "compile_main" "Ir.C_syntax.C_syntax.compile_main";
    emitter "to_doc" "Ir.Low_level.to_doc";
    emitter "to_doc_cstyle" "Ir.Low_level.to_doc_cstyle";
    (* A name some unrelated module also exports ([TDSL.wrap]): what makes a call this emitter's is
       its qualifier, resolved, as well as its name. *)
    emitter "wrap" "Ir.C_syntax.Result_type_probes.wrap";
    emitter "emit" "Ir.Low_level.Canonical_render.emit" ~destinations:[ Scan.At_label "buf" ];
    (* An emitter whose buffer carries no label, so a call site addresses it by position. Nothing in
       the libraries has that shape today; the rule has to have it either way, since a position is
       what an unlabelled destination is. *)
    emitter "render_into" "Ir.Low_level.render_into" ~destinations:[ Scan.At_position 0 ];
  ]

let render_site = function
  | None -> "none"
  | Some (s : Scan.site) -> (
      Printf.sprintf "%s%s%s%s%s"
        (String.concat ~sep:" " s.Scan.pins)
        (match s.Scan.partial with
        | [] -> ""
        | boundaries ->
            " +partial(" ^ String.concat ~sep:", " (List.map boundaries ~f:Scan.boundary_tag) ^ ")")
        (if s.Scan.direct then " +direct" else "")
        (if s.Scan.after_marker then " +after_marker" else "")
        (if s.Scan.rendered then " +rendered" else "")
      ^
      match s.Scan.through with
      | [] -> ""
      | through ->
          " +through("
          ^ String.concat ~sep:", "
              (List.map through ~f:(fun (helper, validated) ->
                   if validated then helper else helper ^ "?"))
          ^ ")")

(** The support helpers the source cases are classified with (gh-ocannl-1772): derived by the scan's
    own reader from a module built to hold each shape it follows -- a literal, a fragment the caller
    supplies, a record field built in two branches and once computed, a nested function closing over
    the haystack, another helper lending its fragments, a field no record builds -- and a predicate
    over a name rather than a text, which a caller handing it ordinary text does not use. *)
let helper_module =
  {|type markers = { load : string; store : string }

let markers ~metal =
  if metal then { load = "simdgroup_load("; store = "simdgroup_store(" }
  else { load = "wmma::load_matrix_sync("; store = store_spelling () }

let has_barrier src = String.is_substring src ~substring:"__syncthreads()"
let (has_return as has_return_alias) = fun src -> String.is_substring src ~substring:"return"

module Predicate = struct type t = string -> bool end
let Predicate.((has_open_marker : t)) = fun src -> String.is_substring src ~substring:"open marker"
let (tuple_helper, _) = ((fun src -> String.is_substring src ~substring:"tuple marker"), ())

let stores src m = String.is_substring src ~substring:m.store

let resident src m =
  let all pattern = String.substr_index_all src ~may_overlap:false ~pattern in
  List.length (all m.load) = 1 && stores src m

let resident_alias src m =
  let (all as _all) = fun pattern -> String.substr_index_all src ~may_overlap:false ~pattern in
  List.length (all m.load) = 1 && stores src m

let contains src fragment = String.is_substring src ~substring:fragment
let absent src m = not (String.is_substring (String.lowercase src) ~substring:m.missing)
let lines src = String.split_lines src
let names_metal backend = String.is_substring backend ~substring:"metal"|}

let helpers =
  Scan.helper_predicates ~emitters ~support_aliases:Scan.empty_support_aliases ~module_name:"Kit"
    ~path:"t/kit.ml" ~contents:helper_module

let render_destination = function
  | Scan.At_label label -> "~" ^ label
  | Scan.At_position position -> Int.to_string position

let render_helper (h : Scan.helper) =
  Printf.sprintf "%s [%s]%s%s source %s" h.Scan.helper_key
    (String.concat ~sep:" " h.Scan.helper_pins)
    (match h.Scan.helper_partial with
    | [] -> ""
    | boundaries ->
        " +partial(" ^ String.concat ~sep:", " (List.map boundaries ~f:Scan.boundary_tag) ^ ")")
    (match h.Scan.helper_text with
    | [] -> ""
    | texts ->
        " text "
        ^ String.concat ~sep:","
            (List.map texts ~f:(fun t -> render_destination t.Scan.destination)))
    (render_destination h.Scan.helper_source.Scan.destination)

(* In binding order, with both names of the alias. [markers] and [lines] test no text. *)
let helper_frontier_expected =
  [
    {|Kit.has_barrier ["__syncthreads()"] source 0|};
    {|Kit.has_return ["return"] source 0|};
    {|Kit.has_return_alias ["return"] source 0|};
    {|Kit.has_open_marker ["open marker"] source 0|};
    {|Kit.stores ["simdgroup_store("] +partial(computed) source 0|};
    {|Kit.resident ["simdgroup_load(" "simdgroup_store(" "wmma::load_matrix_sync("] +partial(computed) source 0|};
    {|Kit.resident_alias ["simdgroup_load(" "simdgroup_store(" "wmma::load_matrix_sync("] +partial(computed) source 0|};
    {|Kit.contains [] text 1 source 0|};
    {|Kit.absent [] +partial(forwarded) source 0|};
    {|Kit.names_metal ["metal"] source 0|};
  ]

(** Calls of the [Kit] helpers, each judged by the caller's provenance (gh-ocannl-1772). *)
let helper_cases =
  [
    ( "a helper handed generated source is a pin through it",
      {ocaml|let () = p "b" (Kit.has_barrier (Generated.read "r"))|ocaml},
      "+through(Kit.has_barrier)" );
    ( "a caller's fragment through a helper's text parameter is the caller's pin",
      {ocaml|let () =
  let src = Generated.read "r" in
  p "s" (Kit.contains src "__shared__")|ocaml},
      {|"__shared__" +through(Kit.contains)|} );
    ( "ordinary text handed to a helper is no use of it",
      {ocaml|let () =
  let src = Generated.read "r" in
  p "m" (Kit.names_metal backend_name && Kit.has_barrier src)|ocaml},
      "+through(Kit.has_barrier)" );
    ( "a haystack the model cannot decide lists the call, unvalidated",
      {ocaml|let cell = ref ""
let () =
  cell := Generated.read "r";
  p "b" (Kit.has_barrier !cell)|ocaml},
      "+partial(mutation) +through(Kit.has_barrier?)" );
    ( "a helper passed as a callback is listed, unvalidated",
      {ocaml|let () = p "b" (List.for_all [ Generated.read "r" ] ~f:Kit.has_barrier)|ocaml},
      "+partial(callback) +through(Kit.has_barrier?)" );
    ( "a helper's bare name under an open of its module",
      {ocaml|open Kit
let () = p "b" (has_barrier (Generated.read "r"))|ocaml},
      "+through(Kit.has_barrier)" );
    ( "a helper reached through an alias of a library's qualifier",
      {ocaml|module K = Test_utils.Kit
let () = p "b" (K.has_barrier (Generated.read "r"))|ocaml},
      "+through(Kit.has_barrier)" );
    ( "a test's own value of a helper's name, nothing opened, is not",
      {ocaml|let has_barrier s = String.length s > 0
let () = p "b" (has_barrier (Generated.read "r"))|ocaml},
      "" );
    ( "an object val initializer sees an opened helper even when the val shadows its name",
      {ocaml|open Kit
let o = object
  val has_barrier = has_barrier (Generated.read "r")
  method m = has_barrier
end|ocaml},
      "+through(Kit.has_barrier)" );
    ( "an object method sees its own val shadowing an opened helper",
      {ocaml|open Kit
let o = object
  val has_barrier = fun _ -> true
  method m = p "b" (has_barrier (Generated.read "r"))
end|ocaml},
      "" );
    ( "an object method before a shadowing val still sees an opened helper",
      {ocaml|open Kit
let o = object
  method before = p "b" (has_barrier (Generated.read "r"))
  val has_barrier = fun _ -> true
  method after = p "b" (has_barrier (Generated.read "r"))
end|ocaml},
      "+through(Kit.has_barrier)" );
    ( "a pattern local open does not leak its helper into the match branch body",
      {ocaml|let has_barrier s = String.length s > 0
let f (m : Kit.markers) =
  match m with
  | Kit.({ load; _ }) -> ignore load; p "b" (has_barrier (Generated.read "r"))|ocaml},
      "" );
  ]

(** Support-module top-level aliases derived by {!Scan.support_module_aliases} (gh-ocannl-2178).
    [Ll_test] is placed BEFORE [Ll_builders] to pin order-independence of the fixed-point closure
    over [include]. *)
let support_modules : Scan.support_module list =
  [
    {
      Scan.support_name = "Ll_test";
      support_contents = {|include Ll_builders
module Syntax = Ir.C_syntax.C_syntax (Cfg)|};
      support_interface = None;
    };
    {
      Scan.support_name = "Ll_builders";
      support_contents =
        {|module LL = Ir.Low_level
module CR = LL.Canonical_render
module G = Test_utils.Generated
module U = Utils
module Claims = struct let x = 1 end|};
      support_interface = None;
    };
    {
      Scan.support_name = "Ll_opener";
      support_contents = {|open Ll_builders
module My_LL = LL|};
      support_interface = None;
    };
    {
      Scan.support_name = "Ll_shadower";
      support_contents = {|include Ll_builders
module LL = struct let to_doc x = x end|};
      support_interface = None;
    };
    {
      Scan.support_name = "Hidden_sig";
      support_contents = {|module LL = Ir.Low_level
module G = Other_reader|};
      support_interface = Some {|val run : unit -> unit|};
    };
    {
      Scan.support_name = "Exported_sig";
      support_contents =
        {|module LL = Ir.Low_level
module CR = Ir.Low_level.Canonical_render
module G = Test_utils.Generated|};
      support_interface = Some {|module LL = Ir.Low_level
module CR : sig val emit : unit end|};
    };
    {
      Scan.support_name = "Include_sig";
      support_contents = {|module LL = Ir.Low_level|};
      support_interface = Some {|include Some_sig|};
    };
  ]

let support_aliases = Scan.support_module_aliases support_modules

let render_support_aliases aliases =
  Map.to_alist aliases
  |> List.map ~f:(fun (owner, exported) ->
      let entries =
        Map.to_alist exported
        |> List.map ~f:(fun (name, denotes) ->
            match denotes with
            | Scan.Named target -> name ^ "->" ^ target
            | Scan.Opaque -> name ^ "->?")
      in
      owner ^ " [" ^ String.concat ~sep:", " entries ^ "]")

let support_alias_frontier_expected =
  [
    "Exported_sig [CR->Canonical_render, LL->Low_level]";
    "Include_sig [LL->Low_level]";
    "Ll_builders [CR->Canonical_render, Claims->Claims, G->Generated, LL->Low_level, U->Utils]";
    "Ll_opener [My_LL->Low_level]";
    "Ll_shadower [CR->Canonical_render, Claims->Claims, G->Generated, LL->LL, U->Utils]";
    "Ll_test [CR->Canonical_render, Claims->Claims, G->Generated, LL->Low_level, Syntax->C_syntax, \
     U->Utils]";
  ]

let support_alias_cases =
  [
    ( "an emitter called through an alias exported by an opened support module is recognized",
      {ocaml|open Ll_builders
let () = PPrint.ToChannel.pretty 0.9 100 Stdio.stdout (LL.to_doc () llc)|ocaml},
      "+rendered" );
    ( "an inline pin through an opened support module's emitter alias records its fragment",
      {ocaml|open Ll_builders
let () = p "radix" (String.is_substring (render (LL.to_doc () llc)) ~substring:"-0.0")|ocaml},
      {|"-0.0" +rendered|} );
    ( "an emitter alias re-exported through a support module's include is recognized",
      {ocaml|open Ll_test
let () = PPrint.ToChannel.pretty 0.9 100 Stdio.stdout (LL.to_doc () llc)|ocaml},
      "+rendered" );
    ( "a functor-application alias exported by a support module is recognized",
      {ocaml|open Ll_test
let () =
  let doc = Syntax.compile_main ~name [] optimized in
  p "guard" (String.is_substring (doc_to_string doc) ~substring:"? producer[")|ocaml},
      {|"? producer[" +rendered|} );
    ( "a buffer-writing emitter reached through an opened support alias seeds its buffer",
      {ocaml|open Ll_builders
let () =
  let buf = Buffer.create 64 in
  CR.emit ~buf policy llc;
  p "free" (String.is_substring (Buffer.contents buf) ~substring:"s0")|ocaml},
      {|"s0" +rendered|} );
    ( "a local let open brings a support module's aliases into that body alone",
      {ocaml|let rendered llc =
  let open Ll_builders in
  LL.to_doc () llc|ocaml},
      "+rendered" );
    ( "a class-expression open brings a support module's aliases into that class body",
      {ocaml|class c =
  let open Ll_builders in
  object
    method render llc = PPrint.ToChannel.pretty 0.9 100 Stdio.stdout (LL.to_doc () llc)
  end|ocaml},
      "+rendered" );
    ( "a support alias does not leak past a local let open",
      {ocaml|let describe () =
  let open Ll_builders in
  ignore 1
let () = ignore (LL.to_doc () other)|ocaml},
      "none" );
    ( "a dotted path through a support module resolves its exported alias without an open",
      {ocaml|let () = PPrint.ToChannel.pretty 0.9 100 Stdio.stdout (Ll_builders.LL.to_doc () llc)|ocaml},
      "+rendered" );
    ( "a dotted path through a local alias of a support module resolves its exported alias",
      {ocaml|module B = Ll_builders
let () = PPrint.ToChannel.pretty 0.9 100 Stdio.stdout (B.LL.to_doc () llc)|ocaml},
      "+rendered" );
    ( "a shadowed support module name does not resolve the original support module's aliases",
      {ocaml|module Ll_builders = Other_module
let () = ignore (Ll_builders.LL.to_doc () other)|ocaml},
      "none" );
    ( "a local module binding shadows an alias brought in by an opened support module",
      {ocaml|open Ll_builders
module LL = Other_module
let () = ignore (LL.to_doc () other)|ocaml},
      "none" );
    ( "an alias bound in a support module through an open is exported, while the opened one is not",
      {ocaml|open Ll_opener
let () = PPrint.ToChannel.pretty 0.9 100 Stdio.stdout (My_LL.to_doc () llc)|ocaml},
      "+rendered" );
    ( "an open inside a support module does not re-export the opened module's aliases",
      {ocaml|open Ll_opener
let () = ignore (LL.to_doc () other)|ocaml},
      "none" );
    ( "a support module redefining an included alias as a struct shadows it",
      {ocaml|open Ll_shadower
let () = ignore (LL.to_doc () other)|ocaml},
      "none" );
    ( "an alias hidden by a support module's .mli is not imported by open",
      {ocaml|open Hidden_sig
let () = ignore (LL.to_doc () other)|ocaml},
      "none" );
    ( "an alias hidden by a support module's .mli does not shadow a caller's own alias",
      {ocaml|module G = Test_utils.Generated
open Hidden_sig
let () = G.assert_emits ~routine:"r" ~contains:"__shared__" "shared"|ocaml},
      {|"__shared__"|} );
    ( "aliases exported by a support module's .mli are imported, while unexported ones stay hidden",
      {ocaml|open Exported_sig
let () =
  let buf = Buffer.create 64 in
  CR.emit ~buf policy llc;
  p "free" (String.is_substring (Buffer.contents buf) ~substring:"s0")|ocaml},
      {|"s0" +rendered|} );
    ( "an alias omitted from a support module's .mli stays hidden even when another is exported",
      {ocaml|open Exported_sig
let () = ignore (G.read "r")|ocaml},
      "none" );
    ( "a support module whose .mli has an opaque include conservatively keeps its .ml aliases",
      {ocaml|open Include_sig
let () = PPrint.ToChannel.pretty 0.9 100 Stdio.stdout (LL.to_doc () llc)|ocaml},
      "+rendered" );
    ( "a reader or direct artifact alias exported by an opened support module is attributed",
      {ocaml|open Ll_builders
let () =
  G.assert_emits ~routine:"r" ~contains:"__shared__" "shared";
  ignore (U.build_file "k.c")|ocaml},
      {|"__shared__" +direct|} );
  ]

let support_alias_rejection_cases =
  [
    ( "calling an emitter qualified by an opened support alias is accepted",
      {ocaml|open Ll_builders
let () = PPrint.ToChannel.pretty 0.9 100 Stdio.stdout (LL.to_doc () llc)|ocaml},
      0 );
    ( "opening an emitter alias imported from an opened support module is refused",
      {ocaml|open Ll_builders
open LL
let () = PPrint.ToChannel.pretty 0.9 100 Stdio.stdout (to_doc () llc)|ocaml},
      1 );
    ( "opening a support module's emitter alias by dotted path is refused",
      {ocaml|open Ll_builders.LL
let () = PPrint.ToChannel.pretty 0.9 100 Stdio.stdout (to_doc () llc)|ocaml},
      1 );
    ( "opening an emitter alias re-exported through a support module's include is refused",
      {ocaml|open Ll_test
open LL
let () = PPrint.ToChannel.pretty 0.9 100 Stdio.stdout (to_doc () llc)|ocaml},
      1 );
    ( "opening a reader alias imported from an opened support module is refused",
      {ocaml|open Ll_builders
open G
let () = ignore (read "r")|ocaml},
      1 );
    ( "opening a name hidden by a support module's .mli is not refused",
      {ocaml|open Hidden_sig
open LL
let () = ignore (to_doc () other)|ocaml},
      0 );
  ]

let source_cases =
  [
    ( "assert_emits pins its contains argument",
      {ocaml|let () = Generated.assert_emits ~routine:"r" ~contains:"__shared__" "shared"|ocaml},
      {|"__shared__"|} );
    ( "assert_omits pins the fragment that must be absent",
      {ocaml|let () = Test_utils.Generated.assert_omits ~routine:r ~contains:"volatile" "no rmw"|ocaml},
      {|"volatile"|} );
    ( "the has idiom: a predicate closing over the source",
      {ocaml|let () =
  let src = Generated.read "pad_packed" in
  let has s = String.is_substring src ~substring:s in
  p "tiled" (has "Tile_mma register tiling" && not (has "tmma_"))|ocaml},
      {|"Tile_mma register tiling" "tmma_"|} );
    ( "a predicate taking the source as a parameter pins at a tainted call site",
      {ocaml|let src_has src s = String.is_substring src ~substring:s
let () =
  let vec = Generated.read "nsc_vec_bf16" in
  p "widened" (src_has vec "OCANNL_VEC_WIDEN_BFLOAT16")|ocaml},
      {|"OCANNL_VEC_WIDEN_BFLOAT16"|} );
    ( "the same predicate over text that is not generated source pins nothing",
      {ocaml|let src_has src s = String.is_substring src ~substring:s
let () =
  let _ = Generated.read "r" in
  p "backend" (src_has backend_name "metal")|ocaml},
      "+partial(unvalidated)" );
    ( "a substring test straight against the read is a pin",
      {ocaml|let () = p "cast" (String.is_substring (Generated.read "r") ~substring:"(float)(0.0)")|ocaml},
      {|"(float)(0.0)"|} );
    ( "a sprintf format is a pinned fragment with a hole in it",
      {ocaml|let () =
  let src = Generated.read "pad_packed" in
  let has s = String.is_substring src ~substring:s in
  p "bound" (has (Printf.sprintf "< (int)(%d.0))) {" m_ext))|ocaml},
      {|sprintf "< (int)(%d.0))) {"|} );
    ( "text the scan cannot name marks the itemisation partial, without losing the file",
      {ocaml|let () =
  let src = Generated.read "r" in
  let has s = String.is_substring src ~substring:s in
  p "shared" (has shared_keyword)|ocaml},
      "+partial(computed)" );
    ( "taint reaches through a helper that returns the source",
      {ocaml|let read_on_cpu routine = if on_cpu then Generated.read routine else ""
let () =
  let src = read_on_cpu "nsc_half_fma" in
  let has t = String.is_substring src ~substring:t in
  p "fma" (has "OCANNL_HALF_FMA")|ocaml},
      {|"OCANNL_HALF_FMA"|} );
    ( "a routine name is not a pinned fragment",
      {ocaml|let () = Generated.assert_emits ~routine:"aw_bf16_naive" ~contains:"fmaf(" "fma"|ocaml},
      {|"fmaf("|} );
    ( "a test opening build_files/ itself is a member, and is told apart",
      {ocaml|let sources =
  Stdlib.Sys.readdir (Utils.build_files_dir ())
  |> Array.to_list
  |> List.map ~f:(fun f -> Stdio.In_channel.read_all f)
let () =
  let has substring = List.exists sources ~f:(String.is_substring ~substring) in
  p "guard" (has ": (float)(0.0))")|ocaml},
      {|": (float)(0.0))" +direct|} );
    ( "counting occurrences with ~pattern pins the fragment counted",
      {ocaml|let () =
  let count_sub src sub = String.substr_index_all src ~may_overlap:false ~pattern:sub |> List.length in
  let src2 = Generated.read "pipe_mm_d2" in
  p "rotated" (count_sub src2 "% 2" >= 4)|ocaml},
      {|"% 2"|} );
    ( "a concatenation with a literal part is a fragment with a hole in it",
      {ocaml|let () =
  let src = Generated.read "flit_f32" in
  let has s = String.is_substring src ~substring:s in
  p "spelled" (has ("(float)(" ^ spelling ^ ")"))|ocaml},
      {|"(float)(" ^ ... ^ ")"|} );
    ( "the haystack may reach the test through a local binding",
      {ocaml|let has sub s =
  let body = match String.substr_index s ~pattern:"Main logic" with
    | Some i -> String.subo s ~pos:i
    | None -> s
  in
  String.is_substring body ~substring:sub
let () =
  let src = Generated.read "uvl_fwd" in
  p "lane" (has "_uniform_lane(" src)|ocaml},
      {|"Main logic" "_uniform_lane(" +after_marker|} );
    (* gh-ocannl-1708: the after-marker reading, which [codegen_text_inventory] refuses -- the two
       cases above are its old shape, and these its other spellings beside the readings that are not
       it. *)
    ( "a banner search through the renderer's own marker value reads after the marker",
      {ocaml|let () =
  let src = Generated.read "r" in
  match String.substr_index src ~pattern:Ir.C_syntax.main_logic_marker with
  | Some i -> p "loop" (String.is_substring (String.subo src ~pos:i) ~substring:"for (")
  | None -> ()|ocaml},
      {|"for (" +partial(computed) +after_marker|} );
    ( "a banner bound by a let, searched with substr_index_exn, reads after the marker",
      {ocaml|let () =
  let marker = "/* Main logic. */" in
  let src = Generated.read "r" in
  let body = String.subo src ~pos:(String.substr_index_exn src ~pattern:marker) in
  p "store" (not (String.is_substring body ~substring:"_vec("))|ocaml},
      {|"/* Main logic. */" "_vec(" +after_marker|} );
    ( "a banner search is a read of generated text by itself",
      {ocaml|let statements s =
  match String.substr_index s ~pattern:"/* Main logic. */" with
  | Some i -> String.subo s ~pos:i
  | None -> s|ocaml},
      "+partial(callback) +after_marker" );
    ( "a line-by-line test of the banner slices nothing, so it does not read after the marker",
      {ocaml|let declared src =
  List.take_while (String.split_lines src) ~f:(fun l ->
      not (String.is_substring l ~substring:"Main logic"))
let () = p "decls" (List.length (declared (Generated.read "r")) > 2)|ocaml},
      "+partial(callback)" );
    ( "the statements read through Generated.main_logic do not read after the marker",
      {ocaml|let () =
  p "lane" (String.is_substring (Generated.main_logic (Generated.read "r")) ~substring:"_lane(")|ocaml},
      {|"_lane("|} );
    ( "a search for another banner does not read after the marker",
      {ocaml|let () =
  let src = Generated.read "r" in
  p "decls" (Option.is_some (String.substr_index src ~pattern:"Local declarations"))|ocaml},
      {|"Local declarations"|} );
    ( "a predicate over the backend's NAME pins nothing, however it is spelled",
      {ocaml|let () =
  let _ = Generated.read "r" in
  let on s = String.is_substring backend_name ~substring:s in
  p "gpu" (on "cuda" || on "metal")|ocaml},
      "" );
    ( "an unannotated compiler-plan classifier remains visible as an unattributed pin",
      {ocaml|let plan_has_mutable_input plan =
  List.exists ["-fplugin"; "-fprofile-use"]
    ~f:(fun option -> String.is_substring plan ~substring:option)
let () = ignore (Generated.read "r")|ocaml},
      "+partial(callback)" );
    ( "the compiler-plan annotation is binding-scoped and cannot hide a real generated-text pin",
      {ocaml|let plan_has_mutable_input plan =
  List.exists ["-fplugin"; "-fprofile-use"]
    ~f:(fun option -> String.is_substring plan ~substring:option)
[@@ocannl.codegen_text.compiler_plan]
let () =
  p "real pin"
    (String.is_substring (Generated.read "r") ~substring:"emitted_kernel_token")|ocaml},
      {|"emitted_kernel_token"|} );
    ( "a source reached through a tuple pattern is still a source",
      {ocaml|let run () = (values, Generated.read "uvl_fwd")
let () =
  let _vals, src = run () in
  p "vec" (String.is_substring src ~substring:"_uniform_vec(")|ocaml},
      {|"_uniform_vec(" +partial(opaque)|} );
    ( "a source reached through a top-level as alias is still a source",
      {ocaml|let run () = (values, Generated.read "uvl_fwd")
let () =
  let (_vals, _src) as pair = run () in
  p "vec" (String.is_substring (snd pair) ~substring:"_uniform_vec(")|ocaml},
      {|"_uniform_vec("|} );
    ( "a source reached only through a nested as alias is still a source",
      {ocaml|let run () = ((values, Generated.read "uvl_fwd"), 0)
let () =
  let ((_vals, _src) as pair), _tag = run () in
  p "vec" (String.is_substring (snd pair) ~substring:"_uniform_vec(")|ocaml},
      {|"_uniform_vec(" +partial(opaque)|} );
    ( "a source matched only through a nested as alias is still a source",
      {ocaml|let run () = ((values, Generated.read "uvl_fwd"), 0)
let () =
  match run () with
  | ((_vals, _src) as pair), _tag ->
      p "vec" (String.is_substring (snd pair) ~substring:"_uniform_vec(")|ocaml},
      {|"_uniform_vec(" +partial(opaque)|} );
    ( "a function parameter bound only through an as alias stays parameter-dependent",
      {ocaml|let check ((_, _) as pair) =
  p "vec" (String.is_substring (snd pair) ~substring:"_uniform_vec(")
let () = ignore (Generated.read "uvl_fwd")|ocaml},
      "+partial(callback)" );
    ( "a source parameter rebound through an as alias is marked replaced",
      {ocaml|let has src ~marker =
  let (_ as src) = default_source () in
  String.is_substring src ~substring:marker
let () = p "m" (has (Generated.read "r") ~marker:"replaced alias marker")|ocaml},
      "+partial(rebound)" );
    ( "an emitter alias bound through an as pattern is still an emitter",
      {ocaml|module CR = Ir.Low_level.Canonical_render
let (_ as write) = CR.emit
let () =
  write ~buf policy llc;
  p "free" (String.is_substring (Buffer.contents buf) ~substring:"s0")|ocaml},
      {|"s0" +rendered|} );
    ( "an emitter alias with a variable and an as-alias is still an emitter",
      {ocaml|module CR = Ir.Low_level.Canonical_render
let (write as _write) = CR.emit
let () =
  write ~buf policy llc;
  p "free" (String.is_substring (Buffer.contents buf) ~substring:"s0")|ocaml},
      {|"s0" +rendered|} );
    ( "a local predicate with a variable and an as-alias still pins caller fragments",
      {ocaml|let (has as _has) = fun src marker -> String.is_substring src ~substring:marker
let () = p "m" (has (Generated.read "r") "needle")|ocaml},
      {|"needle"|} );
    ( "a local predicate bound through a pattern-local open still pins caller fragments",
      {ocaml|module T = struct type t = string -> string -> bool end
let T.((has : t)) = fun src marker -> String.is_substring src ~substring:marker
let () = p "m" (has (Generated.read "r") "needle")|ocaml},
      {|"needle"|} );
    ( "a test binding its own build_file is not reading the artifact directory",
      {ocaml|let build_file path ~extra_pad entries = write path entries ~extra_pad
let () =
  let _ = build_file "aligned.safetensors" ~extra_pad:0 entries in
  p "aligned" true|ocaml},
      "none" );
    ( "the qualified Utils.build_file is a read of the artifact directory",
      {ocaml|let () = p "wrote" (Stdlib.Sys.file_exists (Utils.build_file "k.c"))|ocaml},
      "+direct" );
    ( "the qualified Utils.routine_artifact_path is a read of the artifact directory",
      {ocaml|let () = p "wrote" (Stdlib.Sys.file_exists (Utils.routine_artifact_path ~extension:".c" "k"))|ocaml},
      "+direct" );
    ( "the qualified Utils.routine_artifact_lookup is a read of the artifact directory",
      {ocaml|let () = p "wrote" (Stdlib.Sys.file_exists (Utils.routine_artifact_lookup ~extension:".c" "k"))|ocaml},
      "+direct" );
    (* Module aliases. A conventional short alias is ordinary OCaml, and a scan matching the literal
       component would not merely mis-attribute such a file -- it would drop it from the inventory
       entirely, which is the silent direction (Codex P2, round 1). *)
    ( "a module alias of the reader is the reader",
      {ocaml|module G = Test_utils.Generated
let () = G.assert_emits ~routine:"r" ~contains:"__syncthreads()" "synced"|ocaml},
      {|"__syncthreads()"|} );
    ( "an alias of an alias is an alias",
      {ocaml|module G = Test_utils.Generated
module H = G
let () =
  let src = H.read "r" in
  p "shared" (String.is_substring src ~substring:"__shared__")|ocaml},
      {|"__shared__"|} );
    ( "an alias bound in expression position counts too",
      {ocaml|let go () =
  let module G = Test_utils.Generated in
  let src = G.read "r" in
  String.is_substring src ~substring:"threadgroup float"|ocaml},
      {|"threadgroup float"|} );
    ( "an alias of Utils is a direct artifact read",
      {ocaml|module U = Utils
let () = p "wrote" (Stdlib.Sys.file_exists (U.build_file "k.c"))|ocaml},
      "+direct" );
    (* Lexical scope (gh-ocannl-1079): an alias is the module it names only where its binding is in
       scope. Collected file-wide, an alias of the reader made a same-named module elsewhere the
       reader too, and its fixture text a pin. *)
    ( "a same-named alias in another scope is not the reader",
      {ocaml|let fixture () =
  let module G = struct
    let read name = Stdio.In_channel.read_all name
  end in
  p "fixture" (String.is_substring (G.read "fixture.txt") ~substring:"(float)(0.0)")
let kernel () =
  let module G = Test_utils.Generated in
  G.assert_emits ~routine:"r" ~contains:"__shared__" "shared"|ocaml},
      {|"__shared__"|} );
    ( "an alias shadowed by a later binding is no longer the reader",
      {ocaml|module G = Test_utils.Generated
let () = G.assert_emits ~routine:"r" ~contains:"__shared__" "shared"
let fixture () =
  let module G = Fixture_reader in
  p "fixture" (String.is_substring (G.read "fixture.txt") ~substring:"(float)(0.0)")|ocaml},
      {|"__shared__"|} );
    ( "a functor parameter shadows an alias of the reader in the functor's body",
      {ocaml|module G = Test_utils.Generated
let () = G.assert_emits ~routine:"r" ~contains:"__shared__" "shared"
module Check (G : READER) = struct
  let () = p "fixture" (String.is_substring (G.read "fixture.txt") ~substring:"(float)(0.0)")
end|ocaml},
      {|"__shared__"|} );
    ( "an unqualified read is not the reader, which is what the qualifier is for",
      {ocaml|let read routine = Stdio.In_channel.read_all routine
let () = p "loaded" (String.is_substring (read "fixture.txt") ~substring:"(float)(0.0)")|ocaml},
      "none" );
    (* The third route to generated text: rendering it in memory, with no artifact in between. A
       rule naming only the other two left five sources and a whole scan root invisible (Codex P2,
       round 2). *)
    ( "rendering the emitter's document is reaching generated text",
      {ocaml|let compile optimized =
  let module Syntax = Ir.C_syntax.C_syntax (Ir.C_syntax.Pure_C_config (struct
    let procs = [| optimized |]
  end)) in
  let _kparams, doc, _launch = Syntax.compile_proc ~name [] optimized in
  doc_to_string doc
let () =
  let c = compile opt in
  p "guard" (String.is_substring c ~substring:"? producer[")|ocaml},
      {|"? producer[" +rendered|} );
    ( "a dump printer is an emitter too, under whatever alias",
      {ocaml|module LL = Ir.Low_level
let () =
  let src = render (LL.to_doc_cstyle () stmt) in
  p "radix" (String.is_substring src ~substring:"-0.0")|ocaml},
      {|"-0.0" +rendered|} );
    ( "a test emitting to a golden pins nothing and is still a member",
      {ocaml|module LL = Ir.Low_level
let () = PPrint.ToChannel.pretty 0.9 100 Stdio.stdout (LL.to_doc () llc)|ocaml},
      "+rendered" );
    ( "an unqualified to_doc is the test's own, not an emitter",
      {ocaml|let to_doc row = PPrint.string (render_row row)
let () = PPrint.ToChannel.pretty 0.9 100 Stdio.stdout (to_doc header)|ocaml},
      "none" );
    (* An emitter is matched by its module as well as its name: [TDSL.wrap] built a model's tensor
       and read as [Result_type_probes.wrap] once that module exported one (gh-ocannl-2117's
       hand-back). The positive controls beside it: the emitter's own module, spelled out, under an
       alias, and behind a functor parameter the scan cannot see into. *)
    ( "an emitter's name under another library's module is not the emitter",
      {ocaml|let () =
  let t = TDSL.wrap ~l:"w" ~o:[ 2 ] values () in
  p "label" (String.is_substring (Tensor.debug_name t) ~substring:"w")|ocaml},
      "none" );
    ( "an emitter's name under its own module is the emitter",
      {ocaml|let () =
  let src = render (Ir.C_syntax.Result_type_probes.wrap C_probes ~typ:"float" ~what:"x" body) in
  p "probe" (String.is_substring src ~substring:"ocannl_result_type__")|ocaml},
      {|"ocannl_result_type__" +rendered|} );
    ( "an emitter's name under an alias of its module is the emitter",
      {ocaml|module Probes = Ir.C_syntax.Result_type_probes
let () =
  let src = render (Probes.wrap C_probes ~typ:"float" ~what:"x" body) in
  p "probe" (String.is_substring src ~substring:"ocannl_result_type__")|ocaml},
      {|"ocannl_result_type__" +rendered|} );
    ( "an emitter's name behind a functor parameter is still taken for the emitter",
      {ocaml|module Check (P : PROBES) = struct
  let () =
    let src = render (P.wrap C_probes ~typ:"float" ~what:"x" body) in
    p "probe" (String.is_substring src ~substring:"ocannl_result_type__")
end|ocaml},
      {|"ocannl_result_type__" +rendered|} );
    (* Round 3's genre: the membership rules learned the third route and the PIN rules had not, so a
       fragment could be dropped while the file stayed listed -- nothing looked wrong, and a grep of
       the inventory missed the assertion. *)
    ( "an inline emitter render in the haystack still pins its fragment",
      {ocaml|module LL = Ir.Low_level
let () = p "radix" (String.is_substring (render (LL.to_doc () llc)) ~substring:"-0.0")|ocaml},
      {|"-0.0" +rendered|} );
    ( "an inline build_files read in the haystack still pins its fragment",
      {ocaml|let () =
  p "slots"
    (String.is_substring (Stdio.In_channel.read_all (Utils.build_file "k.metal"))
       ~substring:"uint* __pool_slots")|ocaml},
      {|"uint* __pool_slots" +direct|} );
    ( "a helper that hard-codes the fragment pins it, taking the source as its parameter",
      {ocaml|let has_barrier src = String.is_substring src ~substring:"__syncthreads()"
let () = p "barrier" (has_barrier (Generated.read "r"))|ocaml},
      {|"__syncthreads()"|} );
    ( "a helper that slices on a banner and tests its own parameter pins both",
      {ocaml|let has sub s =
  let body = match String.substr_index s ~pattern:"Main logic" with
    | Some i -> String.subo s ~pos:i
    | None -> s
  in
  String.is_substring body ~substring:sub
let () = p "lane" (has "_uniform_lane(" (Generated.read "r"))|ocaml},
      {|"Main logic" "_uniform_lane(" +after_marker|} );
    ( "a fragment named through a binding is still that fragment",
      {ocaml|let () =
  let arrow = " := " in
  let statement = render (Ir.Low_level.to_doc () stmt) in
  p "arrow" (Option.is_some (String.substr_index statement ~pattern:arrow))|ocaml},
      {|" := " +rendered|} );
    (* A fragment named through a binding is the binding the name reaches WHERE IT IS SPELLED
       (gh-ocannl-1079). Keyed by name file-wide, two legs binding one name -- the shape of
       schedule_mma_matmul's per-backend [body_begin] markers -- lost both pins even when the values
       agreed (staging#855), and a parameter or a shadowing binding of the name read as some literal
       elsewhere in the file (gh-ocannl-1063 recorded another leg's text that way). *)
    ( "same-named literal lets in different scopes each pin their own text",
      {ocaml|let metal_leg () =
  let src = Generated.read "r_metal" in
  let body_begin = "/* simdgroup fragment reduction body begins */" in
  p "metal" (Option.is_some (String.substr_index src ~pattern:body_begin))
let cuda_leg () =
  let src = Generated.read "r_cuda" in
  let body_begin = "/* mma.sync fragment reduction body begins */" in
  p "cuda" (Option.is_some (String.substr_index src ~pattern:body_begin))|ocaml},
      {|"/* mma.sync fragment reduction body begins */" "/* simdgroup fragment reduction body begins */"|}
    );
    ( "same-named literal lets pin their text even when the values agree",
      {ocaml|let register_body_begin = "/* mma.sync fragment reduction body begins */"
let bf16_leg () =
  let src = Generated.read "r_bf16" in
  p "bf16" (Option.is_some (String.substr_index src ~pattern:register_body_begin))
let f16_leg () =
  let src = Generated.read "r_f16" in
  let register_body_begin = "/* mma.sync fragment reduction body begins */" in
  p "f16" (Option.is_some (String.substr_index src ~pattern:register_body_begin))|ocaml},
      {|"/* mma.sync fragment reduction body begins */"|} );
    ( "a parameter is not a same-named literal let elsewhere in the file",
      {ocaml|let resident src ~body_begin = Option.is_some (String.substr_index src ~pattern:body_begin)
let () = p "resident" (resident (Generated.read "r") ~body_begin:"/* wmma body begins */")
let metal_marker () =
  let body_begin = "/* simdgroup fragment reduction body begins */" in
  describe body_begin|ocaml},
      {|"/* wmma body begins */"|} );
    ( "labelled source and several text parameters match reordered call arguments",
      {ocaml|let resident ~body_begin ~src ~body_end =
  Option.is_some (String.substr_index src ~pattern:body_begin)
  && Option.is_some (String.substr_index src ~pattern:body_end)
let () = p "resident" (resident ~body_end:"end marker" ~src:(Generated.read "r") ~body_begin:"begin marker")|ocaml},
      {|"begin marker" "end marker"|} );
    ( "labelled parameters do not shift positional source or text arguments",
      {ocaml|let has ?(enabled = true) ~unused src sub = String.is_substring src ~substring:sub
let () = p "marker" (has ~unused:"not a pin" (Generated.read "r") "real marker")|ocaml},
      {|"real marker"|} );
    ( "a helper reading generated source internally pins its labelled markers",
      {ocaml|let check ~build ~marker =
  let src = Generated.read (build ()) in
  String.is_substring src ~substring:marker
let () = p "marker" (check ~build:compile ~marker:"internal marker")|ocaml},
      {|"internal marker"|} );
    ( "each test in a helper checks its own haystack",
      {ocaml|let src = Generated.read "r"
let check ~marker ~backend_marker =
  String.is_substring src ~substring:marker
  && String.is_substring backend_name ~substring:backend_marker
let () = p "marker" (check ~marker:"kernel marker" ~backend_marker:"cuda")|ocaml},
      {|"kernel marker"|} );
    ( "a helper reading generated source inline pins its labelled marker",
      {ocaml|let check ~routine ~marker =
  String.is_substring (Generated.read routine) ~substring:marker
let () = p "marker" (check ~routine:"r" ~marker:"inline marker")|ocaml},
      {|"inline marker"|} );
    ( "omitted optional markers use their defaults and explicit markers override them",
      {ocaml|let has src ?(marker = "default marker") () = String.is_substring src ~substring:marker
let explicit src ?(marker = "unused default") () = String.is_substring src ~substring:marker
let () =
  p "default" (has (Generated.read "r") ());
  p "explicit" (explicit (Generated.read "r") ~marker:"explicit marker" ())|ocaml},
      {|"default marker" "explicit marker"|} );
    ( "callbacks retain hard-coded markers whose source the helper validates",
      {ocaml|let check routine =
  String.is_substring (Generated.read routine) ~substring:"callback marker"
let () = List.iter ["r"] ~f:check|ocaml},
      {|"callback marker" +partial(callback)|} );
    ( "constrained labelled source and marker parameters retain their names",
      {ocaml|let has ~(src : string) ~(marker : string) =
  String.is_substring src ~substring:marker
let () = p "marker" (has ~src:(Generated.read "r") ~marker:"typed marker")|ocaml},
      {|"typed marker"|} );
    ( "a shadowed source parameter does not validate the caller marker",
      {ocaml|let has ~src ~marker =
  describe src;
  let src = backend_name in
  String.is_substring src ~substring:marker
let () = p "ordinary" (has ~src:(Generated.read "r") ~marker:"not a pin")|ocaml},
      "+partial(rebound)" );
    ( "forwarding wrappers with generated defaults stay visibly partial",
      {ocaml|let has src ~marker = String.is_substring src ~substring:marker
let check ?(src = Generated.read "r") ~marker () = has src ~marker
let () = p "marker" (check ~marker:"default source marker" ())|ocaml},
      "+partial(forwarded)" );
    ( "anonymous forwarding callbacks stay visibly partial",
      {ocaml|let barrier src = String.is_substring src ~substring:"eta marker"
let () = List.iter [Generated.read "r"] ~f:(fun src -> barrier src)|ocaml},
      {|"eta marker" +partial(callback)|} );
    ( "generated source stored through mutation stays visibly partial",
      {ocaml|let has src = String.is_substring src ~substring:"mutated marker"
let source = ref ""
let () = source := Generated.read "r"; p "marker" (has !source)|ocaml},
      "+partial(mutation)" );
    ( "a prefix ! the file binds itself is not a dereference",
      {ocaml|let ( ! ) s = String.lowercase s
let has src = String.is_substring src ~substring:"bang marker"
let () = ignore (Generated.read "r"); p "m" (has !backend_name)|ocaml},
      "+partial(unvalidated)" );
    ( "an infix := the file binds itself is not a write",
      {ocaml|let ( := ) _ text = text
let has src = String.is_substring src ~substring:"assign marker"
let probe () = ignore (dummy := Generated.read "r"); backend_name
let () = p "m" (has (probe ()))|ocaml},
      "+partial(unvalidated)" );
    ( "a partial application keeps the callee's own buffer boundary beside its unsupplied one",
      {ocaml|let render flag src =
  let b = Buffer.create 8 in
  Buffer.add_string b src;
  if flag then Buffer.contents b else src
let partial = render true
let () = p "m" (String.is_substring (partial (Generated.read "r")) ~substring:"buffered partial marker")|ocaml},
      {|"buffered partial marker" +partial(unsupplied, mutation)|} );
    ( "a forwarding wrapper used as a callback stays visibly partial",
      {ocaml|let has src marker = String.is_substring src ~substring:marker
let check src = has src "callback wrapper marker"
let () = List.iter [Generated.read "r"] ~f:check|ocaml},
      {|"callback wrapper marker" +partial(callback)|} );
    ( "a forwarding wrapper keeps unresolved caller markers visibly partial",
      {ocaml|let has src marker = String.is_substring src ~substring:marker
let check src marker = has src marker
let () = p "marker" (check (Generated.read "r") "forwarded marker")|ocaml},
      "+partial(forwarded)" );
    ( "a self-sourcing wrapper has no false partial",
      {ocaml|let has src ~marker = String.is_substring src ~substring:marker
let check name = p "marker" (has (Generated.read name) ~marker:"own marker")
let () = check "r"|ocaml},
      {|"own marker"|} );
    ( "an unused self-sourcing wrapper has no false partial",
      {ocaml|let has src ~marker = String.is_substring src ~substring:marker
let check name = p "marker" (has (Generated.read name) ~marker:"unused own marker")
let unused_check = check|ocaml},
      {|"unused own marker"|} );
    ( "a wrapper sourcing through local aliases has no false partial",
      {ocaml|let has src ~marker = String.is_substring src ~substring:marker
let check name =
  let src = Generated.read name in
  let src = strip_volatile_casts src in
  p "marker" (has src ~marker:"normalized own marker")
let () = check "r"|ocaml},
      {|"normalized own marker"|} );
    ( "same-parameter source normalization preserves real pins despite a callback",
      {ocaml|let has src ~marker =
  let src = strip_volatile_casts src in
  String.is_substring src ~substring:marker
let () =
  p "marker" (has (Generated.read "r") ~marker:"real marker");
  List.iter [Generated.read "other"] ~f:(has ~marker:"callback marker")|ocaml},
      {|"real marker" +partial(unsupplied)|} );
    ( "normalizing an unrelated shadow preserves uncertainty without caller pins",
      {ocaml|let has src ~marker =
  let src = strip_volatile_casts backend_name in
  String.is_substring src ~substring:marker
let () = p "ordinary" (has (Generated.read "r") ~marker:"not a pin")|ocaml},
      "+partial(rebound)" );
    ( "a generated collection callback keeps its known fragment and explicit uncertainty",
      {ocaml|let src = Generated.read "r"
let () = List.iter (String.split_lines src) ~f:(fun line ->
  String.is_substring line ~substring:"known callback marker")|ocaml},
      {|"known callback marker" +partial(callback)|} );
    ( "pattern-bound source fragments inherit the scrutinee provenance",
      {ocaml|let src = Generated.read "r"
let () = match String.split_lines src with
  | line :: _ -> p "marker" (String.is_substring line ~substring:"first line marker")
  | [] -> ()|ocaml},
      {|"first line marker"|} );
    ( "ordinary arguments forwarded by a known wrapper contribute no fragments",
      {ocaml|let has src marker = String.is_substring src ~substring:marker
let check src = has src "ordinary wrapper marker"
let () = ignore (Generated.read "r"); p "ordinary" (check backend_name)|ocaml},
      "+partial(forwarded)" );
    ( "exception messages do not inherit generated source from the protected computation",
      {ocaml|let () = try
  ignore (Generated.read "r"); failwith "failure"
with Failure msg -> p "exception" (String.is_substring msg ~substring:"ordinary failure marker")|ocaml},
      "" );
    ( "a completed predicate result is an ordinary value in either conditional branch",
      {ocaml|let has src = String.is_substring src ~substring:"result marker"
let () =
  let src = Generated.read "r" in
  let ok = if enabled then has src else not (has src) in
  p "marker" ok|ocaml},
      {|"result marker"|} );
    ( "a normalizer never borrows generated provenance from a different call",
      {ocaml|let normalize src = String.lowercase src
let has src ~marker =
  let src = normalize src in
  String.is_substring src ~substring:marker
let () =
  p "kernel" (has (Generated.read "r") ~marker:"kernel marker");
  p "ordinary" (has backend_name ~marker:"not a kernel marker")|ocaml},
      {|"kernel marker" +partial(unvalidated)|} );
    ( "a source-returning helper validates an internal read through its routine parameter",
      {ocaml|let read routine = Generated.read routine
let check ~routine ~marker =
  let src = read routine in
  String.is_substring src ~substring:marker
let () = p "marker" (check ~routine:"r" ~marker:"returned source marker")|ocaml},
      {|"returned source marker"|} );
    ( "a source-returning buffer helper preserves the unresolved-buffer backstop",
      {ocaml|let read buf = Buffer.contents buf
let () =
  ignore (Generated.read "r");
  p "marker" (String.is_substring (read buf) ~substring:"buffer marker")|ocaml},
      "+partial(mutation)" );
    ( "a buffer-returning helper preserves inputs used by earlier writes with explicit uncertainty",
      {ocaml|module LL = Ir.Low_level
let render doc =
  let buf = Buffer.create 100 in
  PPrint.ToBuffer.pretty 0.7 100 buf doc;
  Buffer.contents buf
let src = render (LL.to_doc value)
let () = p "marker" (String.is_substring src ~substring:"buffered document marker")|ocaml},
      {|"buffered document marker" +partial(mutation) +rendered|} );
    ( "a helper result depends only on its returned formal argument",
      {ocaml|let first x ignored = x
let src = first backend_name (Generated.read "r")
let () = p "ordinary" (String.is_substring src ~substring:"not a returned pin")|ocaml},
      "" );
    ( "the returned formal still carries generated provenance past an ignored ordinary argument",
      {ocaml|let first x ignored = x
let src = first (Generated.read "r") backend_name
let () = p "marker" (String.is_substring src ~substring:"returned formal marker")|ocaml},
      {|"returned formal marker"|} );
    ( "a constant-returning helper does not borrow generated argument provenance",
      {ocaml|let ordinary src = backend_name
let src = ordinary (Generated.read "r")
let () = p "ordinary" (String.is_substring src ~substring:"constant is not a pin")|ocaml},
      "" );
    ( "exception match patterns are independent of the successful generated result",
      {ocaml|let () = match Generated.read "r" with
  | src -> p "marker" (String.is_substring src ~substring:"successful result marker")
  | exception Failure msg -> p "exception" (String.is_substring msg ~substring:"ordinary exception marker")|ocaml},
      {|"successful result marker"|} );
    ( "an ordinary tuple-match sibling does not borrow generated provenance",
      {ocaml|let () = match (Generated.read "r", backend_name) with
  | src, name -> p "ordinary" (String.is_substring name ~substring:"cuda")|ocaml},
      "" );
    ( "a generated tuple-match component retains its own marker",
      {ocaml|let () = match (Generated.read "r", backend_name) with
  | src, name -> p "marker" (String.is_substring src ~substring:"tuple marker")|ocaml},
      {|"tuple marker"|} );
    ( "an ordinary record-match sibling does not borrow generated provenance",
      {ocaml|let () = match { src = Generated.read "r"; name = backend_name } with
  | { src; name } -> p "ordinary" (String.is_substring name ~substring:"cuda")|ocaml},
      "" );
    ( "a generated record-match component retains its own marker",
      {ocaml|let () = match { src = Generated.read "r"; name = backend_name } with
  | { src; name } -> p "marker" (String.is_substring src ~substring:"record marker")|ocaml},
      {|"record marker"|} );
    ( "tuple-let components keep generated and ordinary sources separate",
      {ocaml|let src, name = (Generated.read "r", backend_name)
let () =
  p "marker" (String.is_substring src ~substring:"tuple-let marker");
  p "ordinary" (String.is_substring name ~substring:"cuda")|ocaml},
      {|"tuple-let marker"|} );
    ( "record-let components keep generated and ordinary sources separate",
      {ocaml|let { src; name } = { src = Generated.read "r"; name = backend_name }
let () =
  p "marker" (String.is_substring src ~substring:"record-let marker");
  p "ordinary" (String.is_substring name ~substring:"cuda")|ocaml},
      {|"record-let marker"|} );
    ( "a match over a try result retains the successful generated payload",
      {ocaml|let () = match (try Some (Generated.read "r") with _ -> None) with
  | Some src -> p "marker" (String.is_substring src ~substring:"try result marker")
  | None -> ()|ocaml},
      {|"try result marker"|} );
    ( "a match over an ordinary try result ignores a preceding generated read",
      {ocaml|let () = match (try ignore (Generated.read "r"); Some backend_name with _ -> None) with
  | Some src -> p "ordinary" (String.is_substring src ~substring:"cuda")
  | None -> ()|ocaml},
      "" );
    ( "a selected optional default leaves no callable identity on the completed boolean",
      {ocaml|let has ?(marker = "selected default marker") src () =
  String.is_substring src ~substring:marker
let () = let ok = has (Generated.read "r") () in p "marker" ok|ocaml},
      {|"selected default marker"|} );
    ( "an ordinary replacement retains uncertainty without contributing a body literal",
      {ocaml|let has src = let src = backend_name in String.is_substring src ~substring:"cuda"
let () = p "ordinary" (has (Generated.read "r"))|ocaml},
      "+partial(rebound)" );
    ( "an aliased ordinary replacement retains uncertainty without contributing a body literal",
      {ocaml|let has src =
  let src = String.lowercase backend_name in
  let alias = src in String.is_substring alias ~substring:"cuda"
let () = p "ordinary" (has (Generated.read "r"))|ocaml},
      "+partial(rebound)" );
    ( "a followed partial call retains its unresolved source dependency and known fragment",
      {ocaml|let second ignored src = src
let partial = second backend_name
let src = partial (Generated.read "r")
let () = p "marker" (String.is_substring src ~substring:"partial source marker")|ocaml},
      {|"partial source marker" +partial(unsupplied)|} );
    ( "a partial call returning an ordinary supplied argument ignores later generated text",
      {ocaml|let first src ignored = src
let partial = first backend_name
let src = partial (Generated.read "r")
let () = p "ordinary" (String.is_substring src ~substring:"not a partial pin")|ocaml},
      "" );
    ( "dynamic optional source forwarding retains generated evidence with uncertainty",
      {ocaml|let id ?src () = Option.value_exn src
let forwarded = Some (Generated.read "r")
let src = id ?src:forwarded ()
let () = p "marker" (String.is_substring src ~substring:"forwarded source marker")|ocaml},
      {|"forwarded source marker" +partial(unsupplied)|} );
    ( "dynamic optional source forwarding preserves its possible generated default",
      {ocaml|let id ?(src = Generated.read "r") () = src
let forwarded = None
let src = id ?src:forwarded ()
let () = p "marker" (String.is_substring src ~substring:"possible default marker")|ocaml},
      {|"possible default marker" +partial(unsupplied)|} );
    ( "dynamic ordinary forwarding with an ordinary default contributes no fragment",
      {ocaml|let id ?(src = backend_name) () = src
let forwarded = Some backend_name
let src = id ?src:forwarded ()
let () = ignore (Generated.read "r"); p "ordinary" (String.is_substring src ~substring:"not a forwarded pin")|ocaml},
      "" );
    ( "a function-case result inherits its actual positional input",
      {ocaml|let id = function src -> src
let src = id (Generated.read "r")
let () = p "marker" (String.is_substring src ~substring:"case source marker")|ocaml},
      {|"case source marker"|} );
    ( "a function-case constant result does not borrow its generated input",
      {ocaml|let id = function _ -> backend_name
let src = id (Generated.read "r")
let () = p "ordinary" (String.is_substring src ~substring:"not a case pin")|ocaml},
      "" );
    ( "a function-case predicate validates its source and caller marker",
      {ocaml|let has ~marker = function src -> String.is_substring src ~substring:marker
let () = p "marker" (has ~marker:"case predicate marker" (Generated.read "r"))|ocaml},
      {|"case predicate marker"|} );
    ( "a function-case predicate on ordinary input contributes no caller marker",
      {ocaml|let has ~marker = function src -> String.is_substring src ~substring:marker
let () = ignore (Generated.read "r"); p "ordinary" (has ~marker:"not a case predicate pin" backend_name)|ocaml},
      "+partial(unvalidated)" );
    ( "an untraced diagnostic callback contributes uncertainty but no generated fragment",
      {ocaml|let () = ignore (Generated.read "r")
let () = List.iter nodes ~f:(fun node ->
  String.is_substring (Ir.Tnode.debug_name node) ~substring:"bwd_rowdot")|ocaml},
      "+partial(callback)" );
    ( "an untraced refutation callback contributes no emitted-text marker",
      {ocaml|let () = ignore (Generated.read "r")
let () = p_all "refutation" (Sspace.refutations tree) ~f:(fun wit ->
  String.is_substring wit ~substring:"does not divide innermost contraction extent k=12")|ocaml},
      "+partial(callback)" );
    ( "a known helper preserves the predicate callable it returns",
      {ocaml|let has src marker = String.is_substring src ~substring:marker
let id f = f
let check = id has
let () = p "marker" (check (Generated.read "r") "returned callable marker")|ocaml},
      {|"returned callable marker" +partial(callback)|} );
    ( "a returned predicate callable on ordinary input contributes no marker",
      {ocaml|let has src marker = String.is_substring src ~substring:marker
let id f = f
let check = id has
let () = ignore (Generated.read "r"); p "ordinary" (check backend_name "cuda")|ocaml},
      "+partial(callback, unvalidated)" );
    ( "an opaque function-case ordinary tuple component stays partial without a pin",
      {ocaml|let second = function src, name -> name
let name = second (Generated.read "r", backend_name)
let () = p "ordinary" (String.is_substring name ~substring:"cuda")|ocaml},
      "+partial(opaque)" );
    ( "an opaque function-case generated tuple component remains explicitly uncertain",
      {ocaml|let first = function src, name -> src
let src = first (Generated.read "r", backend_name)
let () = p "marker" (String.is_substring src ~substring:"opaque tuple marker")|ocaml},
      "+partial(opaque)" );
    ( "an opaque function-case ordinary record component stays partial without a pin",
      {ocaml|let second = function { src; name } -> name
let name = second { src = Generated.read "r"; name = backend_name }
let () = p "ordinary" (String.is_substring name ~substring:"cuda")|ocaml},
      "+partial(opaque)" );
    ( "a function-case internal read remains independent of opaque components",
      {ocaml|let read = function src, name -> Generated.read "internal"
let src = read (backend_name, backend_name)
let () = p "marker" (String.is_substring src ~substring:"independent case marker")|ocaml},
      {|"independent case marker"|} );
    ( "a source returned through ref mutation remains visibly uncorrelated",
      {ocaml|let store x = let r = ref "" in r := x; !r
let src = store (Generated.read "r")
let () = p "marker" (String.is_substring src ~substring:"mutation marker")|ocaml},
      "+partial(mutation)" );
    ( "ordinary input through ref mutation cannot validate a source marker",
      {ocaml|let store x = let r = ref "" in r := x; !r
let src = store backend_name
let () = ignore (Generated.read "r"); p "ordinary" (String.is_substring src ~substring:"cuda")|ocaml},
      "+partial(mutation)" );
    ( "a discarded record write keeps the source dependency explicitly uncertain",
      {ocaml|let store x = let r = { value = "" } in r.value <- x; r.value
let src = store (Generated.read "r")
let () = p "marker" (String.is_substring src ~substring:"record mutation marker")|ocaml},
      "+partial(mutation)" );
    ( "a let-bound write keeps its source dependency explicitly uncertain",
      {ocaml|let store x = let r = ref "" in let () = r := x in !r
let src = store (Generated.read "r")
let () = p "marker" (String.is_substring src ~substring:"let mutation marker")|ocaml},
      "+partial(mutation)" );
    ( "a generated ref initializer cannot validate text after an ordinary overwrite",
      {ocaml|let store x = let r = ref (Generated.read "initial") in r := x; !r
let src = store backend_name
let () = p "ordinary" (String.is_substring src ~substring:"cuda")|ocaml},
      "+partial(mutation)" );
    ( "a generated record initializer cannot validate an overwritten field",
      {ocaml|let store x = let r = { value = Generated.read "initial" } in r.value <- x; r.value
let src = store backend_name
let () = p "ordinary" (String.is_substring src ~substring:"cuda")|ocaml},
      "+partial(opaque, mutation)" );
    (* gh-ocannl-1237: a full application substitutes every argument, and used to discharge the
       callee's boundaries with them -- including the [Mutation] of an argument the callee stores
       into a cell and reads back. The returned [^ y] keeps a parameter in the result, which is what
       sent the write boundary down the [Unresolved] arm that forgot the stored argument. *)
    ( "a stored argument keeps its mutation boundary through a full application",
      {ocaml|let store x y = let r = ref "" in r := x; !r ^ y
let () = p "marker" (String.is_substring (store (Generated.read "w") "") ~substring:"m5")|ocaml},
      "+partial(mutation)" );
    ( "a stored argument keeps its mutation boundary through a named result",
      {ocaml|let store x y = let r = ref "" in r := x; !r ^ y
let src = store (Generated.read "w") ""
let () = p "marker" (String.is_substring src ~substring:"m5")|ocaml},
      "+partial(mutation)" );
    ( "a stored source beside a returned one keeps the direct pin and the mutation",
      {ocaml|let store x y = let r = ref "" in r := x; !r ^ y
let () = p "marker" (String.is_substring (store (Generated.read "a") (Generated.read "w")) ~substring:"m6")|ocaml},
      {|"m6" +partial(mutation)|} );
    (* The boundary is the stored TEXT's, not the write's: ordinary text through the cell carries
       nothing a site could pin, so the returned source's pin stays whole. *)
    ( "an ordinary stored argument does not mark a direct pin partial",
      {ocaml|let store x y = let r = ref "" in r := x; !r ^ y
let () = p "marker" (String.is_substring (store backend_name (Generated.read "w")) ~substring:"m7")|ocaml},
      {|"m7"|} );
    (* Stored AND returned: the direct flow still names the text, so the pin stays beside the
       boundary rather than vanishing into an uncorrelated cell (the live census's [reduction_forms]
       counts subscripts into a ref while returning the text it scanned). *)
    ( "an argument both stored and returned keeps its pin beside the mutation",
      {ocaml|let store x = let n = ref 0 in n := String.length x; x
let () = p "marker" (String.is_substring (store (Generated.read "w")) ~substring:"m9")|ocaml},
      {|"m9" +partial(mutation)|} );
    (* A wrapper that hands its own parameter to a storing callee stores it too (review round 1). *)
    ( "a wrapper forwarding a stored argument keeps the mutation boundary",
      {ocaml|let store x y = let r = ref "" in r := x; !r ^ y
let wrapper z = store z ""
let () = p "marker" (String.is_substring (wrapper (Generated.read "w")) ~substring:"m10")|ocaml},
      "+partial(mutation)" );
    ( "a wrapper forwarding a stored and returned argument keeps the mutation boundary",
      {ocaml|let store x = let n = ref 0 in n := String.length x; x
let wrapper z = store z
let () = p "marker" (String.is_substring (wrapper (Generated.read "w")) ~substring:"m11")|ocaml},
      {|"m11" +partial(mutation)|} );
    (* A storing helper called for its effect alone writes what it stores (review round 3). *)
    ( "a discarded call to a storing helper is a write of its argument",
      {ocaml|let cell = ref ""
let store x = cell := x; ()
let wrapper z = store z; !cell
let () = p "marker" (String.is_substring (wrapper (Generated.read "w")) ~substring:"m12")|ocaml},
      "+partial(mutation)" );
    ( "a discarded call storing generated text directly is a write of it",
      {ocaml|let cell = ref ""
let store x = cell := x
let src = (store (Generated.read "w"); !cell)
let () = p "marker" (String.is_substring src ~substring:"m13")|ocaml},
      "+partial(mutation)" );
    ( "a helper whose body is a field write stores its argument",
      {ocaml|let cell = { value = "" }
let store x = cell.value <- x
let wrapper z = store z; cell.value
let () = p "marker" (String.is_substring (wrapper (Generated.read "w")) ~substring:"m14")|ocaml},
      "+partial(mutation)" );
    ( "a storing call computing a discarded field write's target is a write",
      {ocaml|let cell = ref ""
let box = { value = "" }
let store x = cell := x; box
let wrapper z = (store z).value <- ""; !cell
let () = p "marker" (String.is_substring (wrapper (Generated.read "w")) ~substring:"m15")|ocaml},
      "+partial(mutation)" );
    ( "a storing call computing a field write's target, as a helper's body, is a write",
      {ocaml|let cell = ref ""
let box = { value = "" }
let store x = cell := x; box
let wrapper z = (store z).value <- ""
let outer z = wrapper z; !cell
let () = p "marker" (String.is_substring (outer (Generated.read "w")) ~substring:"m16")|ocaml},
      "+partial(mutation)" );
    ( "a parameter written under a loop is stored",
      {ocaml|let cell = ref ""
let store x = for _ = 1 to 1 do cell := x done
let wrapper z = store z; !cell
let () = p "marker" (String.is_substring (wrapper (Generated.read "w")) ~substring:"m17")|ocaml},
      "+partial(mutation)" );
    (* gh-ocannl-1237: the [Stdlib]-qualified spellings of the cell operators are the same cells. *)
    ( "Stdlib-qualified reference operators are a cell write and read",
      {ocaml|let store x = let r = ref "" in Stdlib.( := ) r x; Stdlib.( ! ) r
let src = store (Generated.read "r")
let () = p "marker" (String.is_substring src ~substring:"qualified mutation marker")|ocaml},
      "+partial(mutation)" );
    ( "a Stdlib-qualified stored argument keeps its boundary through a full application",
      {ocaml|let store x y = let r = ref "" in Stdlib.( := ) r x; Stdlib.( ! ) r ^ y
let () = p "marker" (String.is_substring (store (Generated.read "w") "") ~substring:"m5")|ocaml},
      "+partial(mutation)" );
    ( "a Stdlib-qualified dereference of an initialised ref is a cell read",
      {ocaml|let store x = let r = ref x in Stdlib.( ! ) r
let src = store (Generated.read "r")
let () = p "marker" (String.is_substring src ~substring:"qualified read marker")|ocaml},
      "+partial(mutation)" );
    ( "an unqualified dereference of an initialised ref is a cell read",
      {ocaml|let store x = let r = ref x in !r
let src = store (Generated.read "r")
let () = p "marker" (String.is_substring src ~substring:"read marker")|ocaml},
      "+partial(mutation)" );
    ( "Stdlib.Array.get is a cell read",
      {ocaml|let store x = let a = [| x |] in Stdlib.Array.get a 0
let src = store (Generated.read "r")
let () = p "marker" (String.is_substring src ~substring:"array read marker")|ocaml},
      "+partial(mutation)" );
    ( "Stdlib.Array.set is a cell write",
      {ocaml|let store x y = let a = [| "" |] in Stdlib.Array.set a 0 x; a.(0) ^ y
let () = p "marker" (String.is_substring (store (Generated.read "w") "") ~substring:"m8")|ocaml},
      "+partial(mutation)" );
    ( "an independent generated result survives a preceding write boundary",
      {ocaml|let store x = let r = ref "" in r := x; Generated.read "internal"
let src = store backend_name
let () = p "marker" (String.is_substring src ~substring:"independent mutation marker")|ocaml},
      {|"independent mutation marker" +partial(mutation)|} );
    ( "a helper-local generated read propagates through normalization aliases",
      {ocaml|let check ~routine ~marker =
  let src = Generated.read routine in
  let alias = String.lowercase src in
  let second = String.strip alias in
  String.is_substring second ~substring:marker
let () = p "marker" (check ~routine:"r" ~marker:"aliased marker")|ocaml},
      {|"aliased marker"|} );
    ( "same-named local predicates pin only their in-scope composite context",
      {ocaml|let kernel () =
  let has ~src ~marker = String.is_substring src ~substring:("kernel:" ^ marker) in
  has ~src:(Generated.read "r") ~marker:"actual marker"
let ordinary () =
  let has ~src ~marker = String.is_substring src ~substring:("backend:" ^ marker) in
  has ~src:backend_name ~marker:"not a pin"
let () = p "kernel" (kernel ()); p "ordinary" (ordinary ())|ocaml},
      {|"actual marker" "kernel:" ^ ... +partial(unvalidated)|} );
    ( "a nested predicate validates an enclosing source parameter at its call",
      {ocaml|let outer src =
  let inner ~marker = String.is_substring src ~substring:marker in
  inner ~marker:"captured marker"
let () = p "marker" (outer (Generated.read "r"))|ocaml},
      {|"captured marker"|} );
    ( "a nested predicate validates its captured source through an alias",
      {ocaml|let outer src =
  let inner ~marker =
    let alias = String.lowercase src in
    String.is_substring alias ~substring:marker
  in
  inner ~marker:"captured marker"
let () = p "marker" (outer (Generated.read "r"))|ocaml},
      {|"captured marker"|} );
    ( "a nested backend-name predicate does not capture an unrelated source parameter",
      {ocaml|let outer src =
  let inner ~marker = String.is_substring backend_name ~substring:marker in
  describe src;
  inner ~marker:"cuda"
let () = p "ordinary" (outer (Generated.read "r"))|ocaml},
      "" );
    ( "nested helpers own their tests independently of enclosing predicates",
      {ocaml|let outer ~routine =
  let src = Generated.read routine in
  let inner ~inner_marker = String.is_substring src ~substring:inner_marker in
  inner ~inner_marker:"inner marker"
let () = p "marker" (outer ~routine:"r")|ocaml},
      {|"inner marker"|} );
    ( "validated source aliases propagate into nested predicate calls",
      {ocaml|let inner code = String.is_substring code ~substring:"inner marker"
let outer input =
  let alias = input in
  String.is_substring input ~substring:"outer marker" && inner alias
let () = p "markers" (outer (Generated.read "r"))|ocaml},
      {|"inner marker" "outer marker"|} );
    ( "an ordinary direct call does not hide an unresolved generated-source callback",
      {ocaml|let barrier src = String.is_substring src ~substring:"barrier marker"
let () =
  p "ordinary" (barrier backend_name);
  List.iter [Generated.read "r"] ~f:barrier|ocaml},
      "+partial(callback, unvalidated)" );
    ( "unfollowed callbacks keep hard-coded predicate text visibly partial",
      {ocaml|let barrier src = String.is_substring src ~substring:"barrier marker"
let () = List.iter [Generated.read "r"] ~f:barrier|ocaml},
      "+partial(callback)" );
    (* A leg claim hands its make function the claim's label, a plain string: the function is the
       leg's body, read as ordinary code, and a text test over the label is no untraced callback
       (gh-ocannl-1703). *)
    ( "a leg claim's make function is the leg's body, its label plain text",
      {ocaml|open Verdict.Claims
let () =
  in_leg ~leg "l" (fun label ->
      p label
        (String.is_substring (Generated.read "r") ~substring:"m"
        && not (String.is_substring label ~substring:"label text")))|ocaml},
      {|"m"|} );
    ( "a formatted leg claim qualified by Verdict reads its make function the same way",
      {ocaml|let () =
  Verdict.in_legf ~leg "%s: l" name (fun label ->
      p label
        (String.is_substring (Generated.read "r") ~substring:"m"
        && not (String.is_substring label ~substring:"label text")))|ocaml},
      {|"m"|} );
    ( "a file-local in_leg is no leg claim, and its callback stays untraced",
      {ocaml|let in_leg f = ignore f
let () =
  in_leg (fun label ->
      p label
        (String.is_substring (Generated.read "r") ~substring:"m"
        && not (String.is_substring label ~substring:"label text")))|ocaml},
      {|"m" +partial(callback)|} );
    ( "validated source parameters propagate through nested predicate calls",
      {ocaml|let inner code = String.is_substring code ~substring:"inner marker"
let outer input = String.is_substring input ~substring:"outer marker" && inner input
let () = p "markers" (outer (Generated.read "r"))|ocaml},
      {|"inner marker" "outer marker"|} );
    ( "marker-first partial applications remain visibly partial",
      {ocaml|let has src ~marker = String.is_substring src ~substring:marker
let check = has ~marker:"actual marker"
let () = p "marker" (check (Generated.read "r"))|ocaml},
      "+partial(unsupplied)" );
    ( "explicit optional absence selects a generated-source default",
      {ocaml|let has ?(src = Generated.read "r") ~marker () = String.is_substring src ~substring:marker
let () = p "marker" (has ?src:None ~marker:"actual marker" ())|ocaml},
      {|"actual marker"|} );
    ( "unresolved optional source forwarding remains visibly partial",
      {ocaml|let absent = None
let has ?(src = Generated.read "r") ~marker () = String.is_substring src ~substring:marker
let () = p "marker" (has ?src:absent ~marker:"actual marker" ())|ocaml},
      {|"actual marker" +partial(unsupplied)|} );
    ( "explicit optional presence unwraps the supplied generated source",
      {ocaml|let has ?(src = backend_name) ~marker () = String.is_substring src ~substring:marker
let () = p "marker" (has ?src:(Some (Generated.read "r")) ~marker:"actual marker" ())|ocaml},
      {|"actual marker"|} );
    ( "hard-coded predicate fragments require their own call-site source",
      {ocaml|let check src1 src2 ~marker =
  String.is_substring src1 ~substring:marker
  && String.is_substring src2 ~substring:"backend-only literal"
let () = p "marker" (check (Generated.read "r") backend_name ~marker:"kernel marker")|ocaml},
      {|"kernel marker" +partial(unvalidated)|} );
    ( "partial applications do not select optional defaults prematurely",
      {ocaml|let has src ?(marker = "unused default") () = String.is_substring src ~substring:marker
let check = has (Generated.read "r")
let () = p "marker" (check ~marker:"actual marker" ())|ocaml},
      "+partial(unsupplied, unvalidated)" );
    ( "a composite marker retains every caller-supplied parameter",
      {ocaml|let has src ~prefix ~suffix = String.is_substring src ~substring:(prefix ^ ":" ^ suffix)
let () = p "marker" (has (Generated.read "r") ~prefix:"first" ~suffix:"second")|ocaml},
      {|"first" "second" ... ^ ":" ^ ...|} );
    ( "a later generated binding does not taint an earlier source parameter",
      {ocaml|let has src ~marker =
  let earlier = String.is_substring src ~substring:marker in
  let src = Generated.read "r" in
  describe src;
  earlier
let () = p "ordinary" (has backend_name ~marker:"cuda")|ocaml},
      "+partial(unvalidated)" );
    ( "a labelled marker inside an expression keeps its literal context",
      {ocaml|let symbol ~emitted src = String.is_substring src ~substring:("void " ^ emitted ^ "(")
let () = p "symbol" (symbol ~emitted:"asm__" (Generated.read "r"))|ocaml},
      {|"asm__" "void " ^ ... ^ "("|} );
    ( "a labelled text parameter shadowed by a lambda pattern stays partial",
      {ocaml|let check ~marker src =
  Option.iter (current_marker ()) ~f:(fun (marker, other) ->
    String.is_substring src ~substring:marker)
let () = p "marker" (check ~marker:"caller marker" (Generated.read "r"))|ocaml},
      "+partial(callback)" );
    ( "a local source alias is not generated because another scope uses its name",
      {ocaml|let other () = let src = Generated.read "r" in describe src
let has ~s ~sub =
  let src = String.lowercase s in
  String.is_substring src ~substring:sub
let () = p "ordinary" (has ~s:backend_name ~sub:"cuda")|ocaml},
      "+partial(unvalidated)" );
    ( "labelled predicates over ordinary text pin no generated fragments",
      {ocaml|let has ~src ~sub = String.is_substring src ~substring:sub
let () =
  let generated = Generated.read "r" in
  p "ordinary" (has ~src:backend_name ~sub:"not a pin")|ocaml},
      "+partial(unvalidated)" );
    ( "a binding shadowing a literal let is not that literal",
      {ocaml|let marker = "/* stale marker */"
let () =
  let src = Generated.read "r" in
  let marker = current_marker () in
  p "marker" (String.is_substring src ~substring:marker)|ocaml},
      "+partial(computed)" );
    ( "a buffer-writing serializer is an emitter too",
      {ocaml|module CR = Ir.Low_level.Canonical_render
let render llc =
  let buf = Buffer.create 256 in
  CR.emit ~buf policy llc;
  Buffer.contents buf
let () = p "free" (String.is_substring (render llc) ~substring:"s0")|ocaml},
      {|"s0" +rendered|} );
    (* Round 5's genre: the write and the read of a buffer-writing emitter can sit in different
       bindings, and then neither carries taint -- the first binds no name, the second calls no
       emitter. The DESTINATION is what the text lands in, so it is seeded from the call. *)
    ( "the buffer a serializer writes into carries the text, across bindings",
      {ocaml|module CR = Ir.Low_level.Canonical_render
let buf = Buffer.create 256
let () = CR.emit ~buf policy llc
let source = Buffer.contents buf
let () = p "free" (String.is_substring source ~substring:"s0")|ocaml},
      {|"s0" +rendered|} );
    ( "an emitter bound to a local name is still the emitter",
      {ocaml|module CR = Ir.Low_level.Canonical_render
let write = CR.emit
let () =
  let buf = Buffer.create 256 in
  write ~buf policy llc;
  p "free" (String.is_substring (Buffer.contents buf) ~substring:"s0")|ocaml},
      {|"s0" +rendered|} );
    ( "an alias of that alias is the emitter too",
      {ocaml|module CR = Ir.Low_level.Canonical_render
let write = CR.emit
let write_again = write
let () =
  let buf = Buffer.create 256 in
  write_again ~buf policy llc;
  p "free" (String.is_substring (Buffer.contents buf) ~substring:"s0")|ocaml},
      {|"s0" +rendered|} );
    (* Round 2's genre, and the last shape of it a scan of one file can follow: the emitter behind a
       WRAPPER, whose own parameter is what the caller's buffer arrives through. *)
    ( "a wrapper around an emitter carries its caller's buffer",
      {ocaml|module CR = Ir.Low_level.Canonical_render
let write ~buf policy llc = CR.emit ~buf policy llc
let () =
  let output = Buffer.create 256 in
  write ~buf:output policy llc;
  p "free" (String.is_substring (Buffer.contents output) ~substring:"s0")|ocaml},
      {|"s0" +rendered|} );
    ( "a compiler-plan annotation does not hide an exported emitter wrapper",
      {ocaml|module CR = Ir.Low_level.Canonical_render
let write ~buf policy llc = CR.emit ~buf policy llc
[@@ocannl.codegen_text.compiler_plan]
let () =
  let output = Buffer.create 256 in
  write ~buf:output policy llc;
  p "free" (String.is_substring (Buffer.contents output) ~substring:"s0")|ocaml},
      {|"s0" +rendered|} );
    ( "a wrapper whose buffer parameter carries no label is addressed by position",
      {ocaml|module LL = Ir.Low_level
let write buf llc = LL.render_into buf llc
let () =
  let output = Buffer.create 256 in
  write output llc;
  p "radix" (String.is_substring (Buffer.contents output) ~substring:"-0.0")|ocaml},
      {|"-0.0" +rendered|} );
    (* And the backstop for the shapes it cannot: PPrint's own buffer renderer is not an emitter of
       ours, so nothing taints [buf] -- the file is a member through [LL.to_doc] all the same, and
       what must not happen is the fragment vanishing with no sign. *)
    ( "a buffer this scan did not see filled marks the itemisation partial",
      {ocaml|module LL = Ir.Low_level
let () =
  let buf = Buffer.create 256 in
  PPrint.ToBuffer.pretty 0.9 100 buf (LL.to_doc () llc);
  p "radix" (String.is_substring (Buffer.contents buf) ~substring:"-0.0")|ocaml},
      "+partial(mutation) +rendered" );
    ( "a buffer read through an alias of Buffer marks it partial just the same",
      {ocaml|module LL = Ir.Low_level
module B = Buffer
let () =
  let buf = B.create 256 in
  PPrint.ToBuffer.pretty 0.9 100 buf (LL.to_doc () llc);
  p "radix" (String.is_substring (B.contents buf) ~substring:"-0.0")|ocaml},
      "+partial(mutation) +rendered" );
    ( "an unattributed buffer read travels along bindings like taint does",
      {ocaml|module LL = Ir.Low_level
let () =
  let buf = Buffer.create 256 in
  PPrint.ToBuffer.pretty 0.9 100 buf (LL.to_doc () llc);
  let source = Buffer.contents buf in
  p "radix" (String.is_substring source ~substring:"-0.0")|ocaml},
      "+partial(mutation) +rendered" );
    ( "an unattributed buffer reaching a helper marks it partial too",
      {ocaml|module LL = Ir.Low_level
let has src sub = String.is_substring src ~substring:sub
let () =
  let buf = Buffer.create 256 in
  PPrint.ToBuffer.pretty 0.9 100 buf (LL.to_doc () llc);
  let source = Buffer.contents buf in
  p "radix" (has source "-0.0")|ocaml},
      "+partial(mutation) +rendered" );
    ( "a buffer aliased under a signature constraint is still a buffer",
      {ocaml|module LL = Ir.Low_level
module B = (Buffer : module type of Buffer)
let () =
  let buf = B.create 256 in
  PPrint.ToBuffer.pretty 0.9 100 buf (LL.to_doc () llc);
  p "radix" (String.is_substring (B.contents buf) ~substring:"-0.0")|ocaml},
      "+partial(mutation) +rendered" );
    ( "a local name bound to something else is not an emitter",
      {ocaml|let write = Buffer.add_string
let () =
  let buf = Buffer.create 256 in
  write buf (describe shape);
  p "shapes agree" (String.is_substring (Buffer.contents buf) ~substring:"3x5")|ocaml},
      "none" );
    ( "a buffer nobody wrote generated text into carries nothing",
      {ocaml|let buf = Buffer.create 256
let () = Buffer.add_string buf (describe shape)
let source = Buffer.contents buf
let () = p "shapes agree" (String.is_substring source ~substring:"3x5")|ocaml},
      "none" );
    ( "a test that reads no generated source is not a member",
      {ocaml|let () = p "shapes agree" (String.is_substring rendered ~substring:"3x5")|ocaml},
      "none" );
    ( "naming the reader in a comment is not reading it",
      {ocaml|(* Generated.read would answer this, but the check is on values. *)
let () = p_all2 "values" got want ~f:Float.equal|ocaml},
      "none" );
  ]

(** One source per partial-itemisation boundary (gh-ocannl-1210), each built to meet that boundary
    alone: the comparison is exact, so a case reporting its own category beside another one fails as
    surely as one reporting the wrong category. Above, the controls inherited from the provenance
    model pin the category each existing shape earns; these state the categories themselves, and
    every constructor of {!Scan.boundary} must have one -- quantified over its derived enumeration,
    so a constructor added without a case fails the claim. Each case is the boundary, a name, the
    source, and the fragments it still names. *)
let boundary_cases =
  [
    ( Scan.Computed_fragment,
      "a fragment computed from ordinary values has no spelling to name",
      {ocaml|let () =
  let src = Generated.read "r" in
  p "m" (String.is_substring src ~substring:(marker_for backend))|ocaml},
      "" );
    ( Scan.Untraced_callback,
      "a source-taking helper handed to a combinator is an untraced callback",
      {ocaml|let check src = String.is_substring src ~substring:"callback-only marker"
let () = ignore (Generated.read "r"); p_all "m" sources ~f:check|ocaml},
      "" );
    ( Scan.Forwarded_parameter,
      "a fragment arriving as a wrapper's parameter is forwarded",
      {ocaml|let has src marker = String.is_substring src ~substring:marker
let expect marker = p marker (has (Generated.read "r") marker)
let () = expect "wrapper marker"|ocaml},
      "" );
    ( Scan.Opaque_component,
      "generated text read back out of a record field is an opaque component",
      {ocaml|let compile () = { source = Generated.read "r"; ok = true }
let () =
  let out = compile () in
  p "m" (String.is_substring out.source ~substring:"field marker")|ocaml},
      "" );
    ( Scan.Unsupplied_application,
      "a partial application leaves the source it depends on unsupplied",
      {ocaml|let choose flag src = if flag then src else ""
let pick = choose true
let () = p "m" (String.is_substring (pick (Generated.read "r")) ~substring:"chosen marker")|ocaml},
      {|"chosen marker"|} );
    ( Scan.Mutation,
      "a haystack read back out of an array cell is a mutation",
      {ocaml|let has src = String.is_substring src ~substring:"cell marker"
let cache = Array.create ~len:1 ""
let () = cache.(0) <- Generated.read "r"; p "m" (has cache.(0))|ocaml},
      "" );
    ( Scan.Replaced_binding,
      "a source parameter rebound to other text",
      {ocaml|let has src ~marker =
  let src = default_source () in
  String.is_substring src ~substring:marker
let () = p "m" (has (Generated.read "r") ~marker:"replaced marker")|ocaml},
      "" );
    ( Scan.Unvalidated_haystack,
      "a source-taking helper handed ordinary text is unvalidated",
      {ocaml|let has src ~marker = String.is_substring src ~substring:marker
let () = ignore (Generated.read "r"); p "m" (has device_name ~marker:"plain marker")|ocaml},
      "" );
  ]

(** Spellings the scan refuses rather than approximates: {!Scan.rejections}. Each case is a source
    and how many refusals it earns.

    Every route is attributed by the qualifier at the call site, and an [open] takes the qualifier
    away -- after which the call reads exactly like a local function of the same name and the file
    drops out of the census silently. Refusing is what keeps that convention from being adopted
    without anyone noticing; the negative controls below are the shapes that must stay legal, since
    a refusal that fires on an innocent file is a broken build (gh-ocannl-748). *)
let rejection_cases =
  [
    ( "opening the reader hides its calls from the qualifier",
      {ocaml|open Test_utils.Generated
let () = p "shared" (String.is_substring (read "r") ~substring:"__shared__")|ocaml},
      1 );
    ( "opening an ALIAS of the reader hides them just the same",
      {ocaml|module G = Test_utils.Generated
open G
let () = assert_emits ~routine:"r" ~contains:"__syncthreads()" "synced"|ocaml},
      1 );
    ( "opening the emitter's module hides the render",
      {ocaml|open Ir.Low_level.Canonical_render
let () =
  emit ~buf policy llc;
  p "free" (String.is_substring (Buffer.contents buf) ~substring:"s0")|ocaml},
      1 );
    ( "an open in expression position is an open",
      {ocaml|let go () =
  let open Test_utils.Generated in
  String.is_substring (read "r") ~substring:"threadgroup float"|ocaml},
      1 );
    ( "opening an ALIAS of the emitter's module hides it under a name no origin spells",
      {ocaml|module CR = Ir.Low_level.Canonical_render
open CR
let () =
  emit ~buf policy llc;
  p "free" (String.is_substring (Buffer.contents buf) ~substring:"s0")|ocaml},
      1 );
    (* The controls. Opening a module is ordinary OCaml; what is refused is opening one whose names
       this scan attributes, and then using one of THOSE names. *)
    ( "opening a module a FUNCTOR produced hides the emitter too",
      {ocaml|let compile optimized =
  let module Syntax = Ir.C_syntax.C_syntax (Ir.C_syntax.Pure_C_config (struct
    let procs = [| optimized |]
  end)) in
  let open Syntax in
  let _kparams, doc, _launch = compile_proc ~name [] optimized in
  doc_to_string doc|ocaml},
      1 );
    ( "opening a functor application directly hides the emitter as surely",
      {ocaml|let compile optimized =
  let open Ir.C_syntax.C_syntax (Ir.C_syntax.Pure_C_config (struct
    let procs = [| optimized |]
  end)) in
  let _kparams, doc, _launch = compile_proc ~name [] optimized in
  doc_to_string doc|ocaml},
      1 );
    ( "an include hides the emitter as an open does",
      {ocaml|include Ir.Low_level.Canonical_render

let () =
  emit ~buf policy llc;
  p "free" (String.is_substring (Buffer.contents buf) ~substring:"s0")|ocaml},
      1 );
    ( "a name the file binds for itself is not refused where that binding is in scope",
      {ocaml|open Ir.Low_level

let to_doc x = local_render x
let () = PPrint.ToChannel.pretty 0.9 100 Stdio.stdout (to_doc value)|ocaml},
      0 );
    (* And the other half of scope (gh-ocannl-1079): a binding of the name somewhere ELSE in the
       file does not take the opened one out of reach, and an alias rebound in a later scope does
       not change what an earlier open of it opened. Both were refusals not made -- the silent
       direction. *)
    ( "a name bound only in another scope does not shadow the opened one",
      {ocaml|open Ir.Low_level

let helper () =
  let to_doc x = local_render x in
  to_doc value
let () = PPrint.ToChannel.pretty 0.9 100 Stdio.stdout (to_doc llc)|ocaml},
      1 );
    ( "an alias rebound in a later scope does not change what an earlier open opened",
      {ocaml|module CR = Ir.Low_level.Canonical_render
open CR
let () = emit ~buf policy llc
let other () =
  let module CR = Fixture in
  CR.describe ()|ocaml},
      1 );
    ( "an open governs its own scope, not the whole file",
      {ocaml|let render_row row =
  let open Ir.Low_level in
  describe row
let to_doc row = PPrint.string (render_row row)
let () = PPrint.ToChannel.pretty 0.9 100 Stdio.stdout (to_doc header)|ocaml},
      0 );
    ( "a structure-level open governs the items after it",
      {ocaml|module CR = Ir.Low_level.Canonical_render
let () = p "before" (emit_count = 3)
open CR
let () = emit ~buf policy llc|ocaml},
      1 );
    ( "an open inside a nested module dies with it",
      {ocaml|module Inner = struct
  open Ir.Low_level
  let () = p "inner" (describe llc <> "")
end

let to_doc row = PPrint.string (render_row row)
let () = PPrint.ToChannel.pretty 0.9 100 Stdio.stdout (to_doc header)|ocaml},
      0 );
    ( "opening Utils without reading the artifact directory is fine",
      {ocaml|open Utils
let () = p "tree" (Tree_map.is_empty (Tree_map.empty ()))|ocaml},
      0 );
    ( "a name an emitter shares with an unopened module is not hidden",
      {ocaml|open Base
let () = p "count" (to_doc rows = 3)|ocaml},
      0 );
    ( "the qualified spelling is what everything already uses",
      {ocaml|module G = Test_utils.Generated
let () = G.assert_emits ~routine:"r" ~contains:"__shared__" "shared"|ocaml},
      0 );
  ]

(** The goldens a test's own output makes members, or does not: {!Scan.classify_associated}. Each
    case is the golden's contents, and what the rule answers for a golden sitting beside a source
    member. *)
let association_cases =
  [
    ( "a table of dumped constants is text derived from generated code",
      "exact value                %cd dump                   C-style dump\n\
      \       0x1.999999999999ap-4       0.1                        0.1\n\
      \       every dumped constant parses back to the double it names: true\n",
      "[derived] beside t.ml" );
    ( "a census of the decisions a kernel was built from moves with them",
      "seeds: standard, both hoistable: total=18 whole=2 packed=12\n\
      \       seeded packed pad-composition matches the serial twin bitwise: true\n",
      "[derived] beside t.ml" );
    (* The negative control that decides the rule: a schedule test's golden is a column of booleans,
       and a boolean does not move when codegen does -- the claim goes on reading true. Pulling
       those in would add a line per schedule test and train the reader to skim. *)
    ( "a golden of nothing but claims is the test's verdict, not its output",
      "padded packed matmul matches the serial twin bitwise: true\n\
      \       pad guard over an unstaged operand is rejected: true\n",
      "none" );
    ( "blank lines do not make a verdict golden into output",
      "first claim holds: true\n\n   \nsecond claim holds: PASS\n",
      "none" );
    ("an empty golden is not output either", "", "none");
  ]

(** How {!Attempt.run} tells the input's fault from the scanner's: the parser's syntax and lexical
    errors are the file's, anything else -- here {!Scan.boundaries_of}'s precondition, broken by a
    provenance no source can produce -- is reported as itself. *)
let attempt_cases =
  let parse source () =
    ignore
      (Scan.rejections ~emitters ~support_aliases:Scan.empty_support_aliases ~path:"case.ml"
         ~contents:source)
  in
  [
    ( "a syntax error is the file's, with where the parser stopped",
      parse "let =\n",
      "unparsed at line 1, characters 4-5: Syntax error" );
    ( "a lexical error is the file's, with where the lexer stopped",
      parse "let s = \"unterminated\n",
      "unparsed at line 1, characters 8-9: String literal not terminated" );
    ("a source that parses is scanned", parse "let x = 1\n", "scanned");
    ( "a scanner exception is the scanner's, with its text",
      (fun () ->
        ignore (Scan.boundaries_of { Scan.no_provenance with Scan.uncertainty = Scan.Unresolved })),
      "raised Invalid_argument(\"Codegen_text_scan: an uncertain provenance names no boundary\")" );
  ]

(** Which aliases re-run a member (gh-ocannl-1533), on dune files built to hold every shape
    {!Rerun.for_golden} and {!Rerun.for_source} read -- and beside each, the nearest file that names
    the member without re-running it: the produced side of a diff, a same-named golden in another
    directory, a module only an exclusion names. *)
let rerun_tree =
  Rerun.stanzas_of
    [
      ( "t",
        {|(test (name plain) (modules plain))
(test (name kernel) (modules kernel))
(rule
 (targets kernel.extension.actual)
 (action (run %{dep:kernel.exe} --emit)))
(rule
 (alias runtest-kernel-extension)
 (action
  (diff
   "kernel.%{read:../config/ocannl_backend_extension.txt}.expected"
   "kernel.extension.actual")))
(rule
 (alias runtest-kernel-log)
 (action (diff "kernel-%{read:../config/ocannl_backend.txt}.log.expected" kernel.log)))
(rule
 (alias runtest-flavoured)
 (action (diff "flavoured.%{read:flavour.txt}.expected" flavoured.actual)))
(rule
 (alias runtest-backwards)
 (action (diff produced.actual reversed.expected)))
(executable (name tool) (modules tool))
(rule (target tool.actual) (action (with-stdout-to %{target} (run ./tool.exe))))
(rule (target tool.sorted) (deps tool.actual) (action (copy tool.actual %{target})))
(rule (alias runtest-tool) (action (diff tool.expected tool.sorted)))
(test
 (name gated)
 (modules gated)
 (libraries (select gated.ml from (metal -> gated.real.ml) (-> gated.missing.ml))))
(library (name tutorials) (modules (:standard \ excluded)) (inline_tests))
(library (name lessons) (modules lesson_a lesson_b) (inline_tests))
(rule
 (alias runtest-lesson_a)
 (action
  (run %{dep:.lessons.inline-tests/inline-test-runner.exe} inline-test-runner lessons
   -only-test lesson_a.ml)))
(subdir nested (rule (alias runtest-deep) (action (diff deep.expected deep.actual))))
(library (name support) (modules helper))
|}
      );
      ("u", {|(rule (alias runtest-remote) (action (run %{dep:../t/tool.exe})))|});
    ]

let rerun_cases =
  let golden path () = Rerun.for_golden rerun_tree ~path in
  let source path () = Rerun.for_source rerun_tree ~path in
  [
    ("a test stanza's own golden", golden "t/plain.expected", "@t/runtest-plain");
    ( "a pform in the golden path is a substitution, reported",
      golden "t/kernel.cu.expected",
      "@t/runtest-kernel-extension when %{read:../config/ocannl_backend_extension.txt} is cu (cuda)"
    );
    ( "the shortest backend extension substitutes as well",
      golden "t/kernel.c.expected",
      "@t/runtest-kernel-extension when %{read:../config/ocannl_backend_extension.txt} is c (cc, \
       multidev_cc)" );
    (* gh-ocannl-1581: the backends a value means, as the reader writing the file decides it. *)
    ( "an extension no backend emits means no backend",
      golden "t/kernel.opencl.expected",
      "@t/runtest-kernel-extension when %{read:../config/ocannl_backend_extension.txt} is opencl \
       (no backend)" );
    ( "the backend file's value is the backend itself",
      golden "t/kernel-multidev_cc.log.expected",
      "@t/runtest-kernel-log when %{read:../config/ocannl_backend.txt} is multidev_cc (multidev_cc)"
    );
    ( "the reader writes a backend under its canonical name, never a deprecated alias",
      golden "t/kernel-sync_cc.log.expected",
      "@t/runtest-kernel-log when %{read:../config/ocannl_backend.txt} is sync_cc (no backend)" );
    ( "a pform reading a file the reader does not write names nothing",
      golden "t/flavoured.mild.expected",
      "@t/runtest-flavoured when %{read:flavour.txt} is mild" );
    ("a pform substitutes a file name, never a path", golden "t/kernel.sub/cu.expected", "none");
    ("the produced side of a diff is not re-run by it", golden "t/reversed.expected", "none");
    ("a golden of the same name in another directory is not", golden "u/plain.expected", "none");
    ( "a (subdir) rule diffs the golden of that directory",
      golden "t/nested/deep.expected",
      "@t/nested/runtest-deep" );
    ( "a test's module runs under the test and every rule running its executable",
      source "t/kernel.ml",
      "@t/runtest-kernel; @t/runtest-kernel-extension" );
    ( "an executable reaches the alias reading what its rule writes, however many rules on",
      source "t/tool.ml",
      "@t/runtest-tool; @u/runtest-remote" );
    ("a select arm is the module its target names", source "t/gated.real.ml", "@t/runtest-gated");
    ( "an inline-test module with its own runner rule runs under it",
      source "t/lesson_a.ml",
      "@t/runtest-lesson_a" );
    ( "an inline-test module without one runs under the library's alias",
      source "t/lesson_b.ml",
      "@t/runtest-lessons" );
    ( "a module only :standard takes runs under the stanza taking it",
      source "t/stray.ml",
      "@t/runtest-tutorials" );
    ("a module another stanza lists is not :standard's", source "t/plain.ml", "@t/runtest-plain");
    ("a module an exclusion names is not :standard's", source "t/excluded.ml", "none");
    ("a module in a directory of rules alone is run by nothing", source "u/stray.ml", "none");
  ]

(** On which backends a route re-runs its golden (gh-ocannl-1581): what the per-backend lists of the
    inventory are made of, and what its unselected-route refusal reads. *)
let selection_cases =
  let selection path () = List.map (Rerun.for_golden rerun_tree ~path) ~f:Rerun.selection in
  [
    ("no substitution is every backend", selection "t/plain.expected", "every backend");
    ("a CUDA snapshot is CUDA's alone", selection "t/kernel.cu.expected", "only cuda");
    ("a C snapshot is both CPU backends'", selection "t/kernel.c.expected", "only cc, multidev_cc");
    ("a value no build writes is no backend's", selection "t/kernel.opencl.expected", "only none");
    ( "a pform the reader does not write is unnamed",
      selection "t/flavoured.mild.expected",
      "unnamed read:flavour.txt" );
  ]

let render_selections selections =
  String.concat ~sep:"; "
    (List.map selections ~f:(function
      | Rerun.Every_backend -> "every backend"
      | Rerun.Only [] -> "only none"
      | Rerun.Only backends -> "only " ^ String.concat ~sep:", " backends
      | Rerun.Unnamed pform -> "unnamed " ^ pform))

(** Which sources are support modules -- run only inside the tests linking them, so a harness the
    gh-ocannl-1685 census reads and never a member it must re-run by name. *)
let library_cases =
  [
    ("a plain library's module is a support module", "t/helper.ml", true);
    ("an inline-test library's module is one too", "t/lesson_a.ml", true);
    ("a test's module is not", "t/plain.ml", false);
    ("a module no stanza owns is not", "u/stray.ml", false);
  ]

(** The tests compiling or executing kernel text they built themselves (gh-ocannl-1685), on a
    harness built to hold each route {!Exec.harness} follows -- a seam call, a value reaching one,
    an [include] passing values on -- beside the values that reach nothing. *)
let exec_harness =
  Exec.harness
    [
      ( "Ll_test",
        {|let link ~name o = Context.link (Context.compile_lowered ctx (Context.lowering_as_written ~name o))
let run ~name o = Context.run (link ~name o)
let execute ~name o ~seed ~read = ignore (seed, read); run ~name o
let cycle x = x + 1|}
      );
      ( "Transform_kit",
        {|module LL = Ir.Low_level
let build o = { o with LL.llc = Ll_builders.zero dst }
let forward ctx ~lowered_transform = Context.compile ctx ~lowered_transform
let run ctx = Context.compile ctx ~lowered_transform:(fun o -> [build o])|}
      );
      ("Ll_wrap", {|include Ll_test|});
      ("Bridge", {|module Ll_test = Ll_test|});
      ("Ctx_wrap", {|include Context|});
      ("Ctx_shadow", {|include Context
let compile x = x|});
      ("Pure_compile", {|let compile x = x|});
      ("Ctx_include_shadow", {|include Context
include Pure_compile|});
      ("Ctx_capture", {|let compile = Context.compile
let execute = compile
let compile x = x|});
      ( "Rebind_cycle",
        {|let a = LL.Staged_compilation (fun () -> assert false)
let b = a
let a = b|} );
      ( "Mod_capture",
        {|module C = struct
  let compile = Context.compile
end
let execute = C.compile
module C = struct
  let compile x = x
end|}
      );
      ( "Mod_compile_capture",
        {|module C = struct
  let compile = Context.compile
end
let execute = C.compile|} );
      ( "Mod_nonfinal_sub_open",
        {|module Sub = struct
  let x = 1
end
module C = Context
open Sub
let execute = C.compile
include struct
  module Sub = struct
    module C = struct
      let compile x = x
    end
  end
end|}
      );
      ("Dispatch_kit", {|let dispatch = Backends.with_backend
let run_query = Backends.query|});
      ( "Dispatch_compile_kit",
        {|let compile_staged () =
  let llc = LL.Staged_compilation (fun () -> PPrint.string "sk_staged[0] = 2.0f;") in
  Context.compile ~lowered_transform:(fun o -> [ { o with llc } ]) ctx comp bindings
let dispatch =
  let _ = compile_staged () in
  Backends.query
let saved = dispatch|}
      );
      ("Outer_trunc", {|module Kit_trunc = struct
  module Sub = struct
    let y = 1
  end
end|});
      ("Kit_trunc", {|module Sub = struct
  module Context = struct
    let x = 1
  end
end|});
      ("Cc_backend", {|let helper = 1|});
      ( "Local_mod_dispatch_kit",
        {|module S = struct
  module D = struct
    let dispatch = Backends.query
  end
  let n =
    let module D = struct
      let n = 1
    end in
    D.n
end
let saved = S.D.dispatch|}
      );
      ( "Local_mod_pure_dispatch_kit",
        {|module S = struct
  module D = struct
    let dispatch renderer op = op.q renderer
  end
  let n =
    let module D = struct
      let dispatch = Backends.query
    end in
    ignore D.dispatch;
    1
end
let saved = S.D.dispatch|}
      );
      ( "Rec_capture",
        {|let rec compile x = Context.compile x
and execute x = compile x
let compile x = x|} );
      ( "Mod_nested_capture",
        {|module C = struct
  module D = struct
    let staged = LL.Staged_compilation (fun () -> assert false)
  end
end
let execute = C.D.staged
module C = struct
  module D = struct
    let staged = ()
  end
end|}
      );
      ( "Inline_include",
        {|include struct
  let compile = Context.compile
end
let execute = compile|} );
      ( "Mod_internal_capture",
        {|module C = struct
  let staged = LL.Staged_compilation (fun () -> assert false)
  let wrapped = staged
end
let execute = C.wrapped
module C = struct end|}
      );
      ( "Mod_harness_alias",
        {|module C = struct
  include Ll_test
end
module Saved = C
module C = struct end|} );
      ( "Anon_open_shadow",
        {|let execute = Ll_test.execute
open struct
  let execute x = x
end
let pure = execute|} );
      ( "Anon_open_export",
        {|open struct
  module C = struct
    let execute = Ll_test.execute
  end
end
module Saved = C
include C|}
      );
      ("Backend_kit", {|let backend = Backends.backend_module Backends.Cuda|});
      ( "Bench_harness",
        {|let compile_shipped_kernel ~ctx seg =
  let compile () = Context.compile_lowered_outcome ctx (Context.lowering_as_written ~name:"k" seg) in
  compile
let time_shipped_kernels routines = List.map routines ~f:(fun r -> compile_shipped_kernel ~ctx r)
let run_train_step routines ctx_ref ~step = ignore step; ctx_ref := Context.run !ctx_ref routines
let writes_of llc = llc|}
      );
      ( "Ast_kit",
        {|let dummy_staged () = LL.Staged_compilation (fun () -> assert false)
let compile_staged ctx comp bindings =
  let llc = dummy_staged () in
  Context.compile ~lowered_transform:(fun o -> [ { o with llc } ]) ctx comp bindings
let local_module_compile o ctx comp bindings =
  let module M = struct
    let compiled = Context.link (Context.compile_lowered ctx (Context.lowering_as_written ~name:"m" o))
  end in
  M.compiled|}
      );
      ("Ast_wrap", {|include Ast_kit|});
      ( "Kit",
        {|module Inner = struct
  let run ~name o = Context.link (Context.compile_lowered ctx (Context.lowering_as_written ~name o))
end
module Pure = struct
  let run ~name o = Context.link (Context.compile_lowered ctx (Context.lowering_as_written ~name o))
end|}
      );
      ("Pure", {|let delta ctx o = Context.link_delta ~as_written:true ctx o [ o ]|});
      ("Run_kit", {|let run routines = Bench_harness.time_shipped_kernels routines|});
      ( "Asm_kit",
        {|let compile ~src = Sys.command (Context.Cc_backend.compiler_command () ^ " " ^ src)|} );
    ]

let exec_frontier_expected =
  "Anon_open_export.Saved.execute [through Ll_test.execute]; Anon_open_export.execute [through \
   Ll_test.execute]; Anon_open_shadow.execute [through Ll_test.execute]; Asm_kit.compile [calls \
   cc's compiler]; Ast_kit.compile_staged [hand-built transform; through Ast_kit.dummy_staged]; \
   Ast_kit.dummy_staged [staged callback]; Ast_kit.local_module_compile [as-written lowering]; \
   Ast_wrap.compile_staged [through Ast_kit.compile_staged]; Ast_wrap.dummy_staged [through \
   Ast_kit.dummy_staged]; Ast_wrap.local_module_compile [through Ast_kit.local_module_compile]; \
   Bench_harness.compile_shipped_kernel [as-written lowering]; Bench_harness.time_shipped_kernels \
   [through Bench_harness.compile_shipped_kernel]; Bridge.Ll_test.execute [through \
   Ll_test.execute]; Bridge.Ll_test.link [through Ll_test.link]; Bridge.Ll_test.run [through \
   Ll_test.run]; Dispatch_compile_kit.compile_staged [staged callback; hand-built transform]; \
   Dispatch_compile_kit.dispatch [through Dispatch_compile_kit.compile_staged]; \
   Dispatch_compile_kit.saved [through Dispatch_compile_kit.dispatch]; Kit.Inner.run [as-written \
   lowering]; Kit.Pure.run [as-written lowering]; Ll_test.execute [through Ll_test.run]; \
   Ll_test.link [as-written lowering]; Ll_test.run [through Ll_test.link]; Ll_wrap.execute \
   [through Ll_test.execute]; Ll_wrap.link [through Ll_test.link]; Ll_wrap.run [through \
   Ll_test.run]; Mod_harness_alias.Saved.execute [through Ll_test.execute]; \
   Mod_harness_alias.Saved.link [through Ll_test.link]; Mod_harness_alias.Saved.run [through \
   Ll_test.run]; Mod_internal_capture.execute [staged callback]; Mod_nested_capture.execute \
   [staged callback]; Rebind_cycle.a [through Rebind_cycle.b]; Rebind_cycle.b [staged callback]; \
   Run_kit.run [through Bench_harness.time_shipped_kernels]; Transform_kit.run [hand-built \
   transform]"

let exec_callbacks_expected =
  "Dispatch_compile_kit.dispatch; Dispatch_compile_kit.saved; Dispatch_kit.dispatch; \
   Dispatch_kit.run_query; Local_mod_dispatch_kit.S.D.dispatch; Local_mod_dispatch_kit.saved"

let exec_cases =
  [
    (* The negative control of the whole census: gh-ocannl-1338's red, a staged callback writing a
       node by its bare label where the GPU dialects declare [t_<label>], executed through a harness
       helper that reaches [Context.run]. *)
    ( "a staged callback naming a node is a member",
      {|module H = Bench_harness
let llc = LL.Staged_compilation (fun () -> PPrint.string "sk_staged[0] = 2.0f;")
let () = H.run_train_step routines ctx_ref ~step:0|},
      "staged callback" );
    (* gh-ocannl-2669: the compile must receive the built code. Structural probes can share a file,
       or even a binding, with a compile of the unmodified program. *)
    ( "a driver prepending a segment to the transformed candidate",
      {|module LL = Ir.Low_level
let compile ?lowered_transform ctx =
  let lowered_transform = Option.map lowered_transform ~f:(fun transform o ->
    Result.map (transform o) ~f:(fun s ->
      LL.Scheduled.build_exn ctx (head :: LL.Scheduled.segments s) ~f:prepare)) in
  Autotune.Context_driver.compile_lowered_outcome ctx ?lowered_transform|},
      "hand-built transform" );
    ( "a named transform cutting a program into kernels",
      {|module LL = Ir.Low_level
let split o = LL.flat_lines [o.LL.llc] |> LL.Scheduled.cut o
let run ctx = Context.compile ctx ~kernels_transform:split|},
      "hand-built transform" );
    ( "a transform building a schedule with a fallible builder",
      {|let run ctx = Context.compile_outcome ctx
  ~lowered_transform:(fun o -> Ir.Low_level.Scheduled.build ctx [o] ~f:prepare)|},
      "hand-built transform" );
    ( "a transform installing a locally built statement",
      {|module B = Ll_builders
let replace o = let llc = B.loop_n i n (B.zero dst) in { o with LL.llc }
let run ctx = Context.compile_outcome ctx
  ~lowered_transform:(fun o -> Ok (LL.Scheduled.whole (replace o)))|},
      "hand-built transform" );
    ( "a transform installing a statement constructor",
      {|let run ctx = Context.compile ctx ~lowered_transform:(fun o ->
  [ { o with LL.llc = LL.Seq (LL.Zero_out dst, o.LL.llc) } ])|},
      "hand-built transform" );
    ( "a local helper returns the statement installed by the transform",
      {|let make () = LL.Zero_out dst
let run ctx = Context.compile ctx ~lowered_transform:(fun o -> [{o with LL.llc = make ()}])|},
      "hand-built transform" );
    ( "a successful try body returns a hand-built segment",
      {|let run ctx = Context.compile ctx ~lowered_transform:(fun o ->
  try [{o with LL.llc = LL.Zero_out dst}] with _ -> [o])|},
      "hand-built transform" );
    ( "a local identity shadows an opened statement builder",
      {|open Ll_builders
let zero x = x
let run ctx = Context.compile ctx ~lowered_transform:(fun o -> [{o with LL.llc = zero o.llc}])|},
      "none" );
    ( "a transform joining a list containing a fresh barrier",
      {|module LL = Ir.Low_level
let replace o =
  let stmts = LL.flat_lines [o.LL.llc] @ (LL.Workgroup_barrier :: tail) in
  { o with LL.llc = LL.unflat_lines stmts }
let run ctx = Context.compile ctx ~lowered_transform:(fun o -> [replace o])|},
      "hand-built transform" );
    ( "joining the original lines builds no statements",
      {|module LL = Ir.Low_level
let run ctx = Context.compile ctx ~lowered_transform:(fun o ->
  [{o with LL.llc = LL.unflat_lines (LL.flat_lines [o.llc])}])|},
      "none" );
    ( "a transform using a statement builder exported by Ll_test",
      {|module L = Ll_test
let run ctx = Context.compile ctx ~lowered_transform:(fun o ->
  [{o with LL.llc = L.loop_n i n o.llc}])|},
      "hand-built transform" );
    ( "a transform sequencing copies in a reduction",
      {|module LL = Ir.Low_level
let run ctx = Context.compile ctx ~lowered_transform:(fun o ->
  [{o with LL.llc = List.reduce_exn copies ~f:(fun a b -> LL.Seq (a,b))}])|},
      "hand-built transform" );
    ( "a reduction selecting an original statement constructs nothing",
      {|let run ctx = Context.compile ctx ~lowered_transform:(fun o ->
  [{o with LL.llc = List.reduce_exn copies ~f:(fun a _ -> a)}])|},
      "none" );
    ( "a conditional returns a fresh statement on one branch",
      {|let run ctx = Context.compile ctx ~lowered_transform:(fun o ->
  [{o with LL.llc = if keep then o.llc else LL.Zero_out dst}])|},
      "hand-built transform" );
    ( "a driver only forwarding a transform",
      {|let compile ?lowered_transform ctx =
  Autotune.Context_driver.compile_lowered_outcome ctx ?lowered_transform|},
      "none" );
    ( "a transform applying only a schedule",
      {|let run ctx = Context.compile ctx ~lowered_transform:(fun o -> [Schedule.apply plan o])|},
      "none" );
    ( "wrapping and inspecting the existing segment",
      {|let run ctx = Context.compile ctx ~lowered_transform:(fun o ->
  Ir.Low_level.Scheduled.segments (Ir.Low_level.Scheduled.whole o))|},
      "none" );
    ( "a built statement without compilation",
      {|let replace o = { o with LL.llc = LL.Zero_out dst }|},
      "none" );
    ( "mapping over the incoming statements",
      {|let rec rewrite = function LL.Seq (a,b) -> LL.Seq (rewrite a,rewrite b) | x -> x
let run ctx = Context.compile ctx ~lowered_transform:(fun o ->
  [{o with LL.llc = rewrite o.LL.llc}])|},
      "none" );
    ( "a pattern matching a statement constructs nothing",
      {|let run ctx = Context.compile ctx ~lowered_transform:(fun o ->
  match o.LL.llc with LL.Seq (a,_) -> [{o with LL.llc = a}] | _ -> [o])|},
      "none" );
    ( "structural probes beside an ordinary compile",
      {|let cut o = Ir.Low_level.Scheduled.cut o parts
let run ctx = Context.compile ctx ~lowered_transform:(fun o ->
  let probe = {o with LL.llc = LL.Zero_out dst} in inspect probe; [o])|},
      "none" );
    ( "a local compile shadows the open even beside a real compile",
      {|open Context
let compile ~lowered_transform o = lowered_transform o
let inspect = compile ~lowered_transform:(fun o -> [{o with LL.llc = LL.Noop}])
let real ctx = Context.compile ctx comp bindings|},
      "none" );
    ( "a support value both building and compiling",
      {|let run ctx = Transform_kit.run ctx|},
      "through Transform_kit.run" );
    ( "a support builder and a forwarder export no route on their own",
      {|let inspect o = Transform_kit.build o
let run ctx = Transform_kit.forward ctx ~lowered_transform:identity|},
      "none" );
    (* gh-ocannl-2537: pure AST tests constructing dummy [Staged_compilation] opacity probes do not
       compile or run a kernel, while real staged-callback compilation tests stay classified. *)
    ( "a dummy staged callback in a pure AST walk is not a member",
      {|let _ = LL.buffer_access_spans [ LL.Staged_compilation (fun () -> assert false) ]|},
      "none" );
    ( "a dummy staged callback with pure harness builders and in-memory rendering is not a member",
      {|let llc = LL.Staged_compilation (fun () -> PPrint.empty)
let _ = Ll_test.cycle 3
let _, doc, _ = C_syntax.compile_proc ~name:"k" [] opt|},
      "none" );
    ( "a dummy staged callback beside an unqualified local compile is not a member",
      {|let compile x = x
let _ = compile (LL.Staged_compilation (fun () -> PPrint.empty))|},
      "none" );
    ( "a staged callback compiled through lowered_transform is a member",
      {|let llc = LL.Staged_compilation (fun () -> PPrint.string "sk_staged[0] = 2.0f;")
let _ = Context.compile ~lowered_transform:(fun o -> [ { o with llc } ]) ctx comp bindings|},
      "staged callback; hand-built transform" );
    ( "a staged callback in a test calling Train.forward_once is a member",
      {|let llc = LL.Staged_compilation (fun () -> PPrint.string "sk_staged[0] = 2.0f;")
let _ = Train.forward_once ctx t|},
      "staged callback" );
    ( "a staged callback in a test tuning through Autotune.Make is a member",
      {|module Search = Autotune.Make (Driver)
let llc = LL.Staged_compilation (fun () -> PPrint.string "sk_staged[0] = 2.0f;")
let _ = Search.tune ctx comp bindings|},
      "staged callback" );
    ( "a staged callback in a test aliasing Autotune.Make under open Autotune is a member",
      {|open Autotune
module Search = Make (Autotune.Context_driver)
let llc = LL.Staged_compilation (fun () -> PPrint.string "sk_staged[0] = 2.0f;")
let _ = Search.compile_advisory ctx comp bindings|},
      "staged callback" );
    ( "a staged callback compiled through a named backend module is a member",
      {|let llc = LL.Staged_compilation (fun () -> PPrint.string "sk_staged[0] = 2.0f;")
let _ = Backends.Cuda_b.compile_lowered ~lowered_transform:(fun o -> [ { o with llc } ]) lowering|},
      "staged callback" );
    ( "a dummy staged callback beside Backends.backend_module lookup alone is not a member",
      {|let _ = LL.Staged_compilation (fun () -> assert false)
let _ = Backends.backend_module Backends.Cc|},
      "none" );
    ( "a dummy staged callback unpacking a backend module without compile or link is not a member",
      {|let _ = LL.Staged_compilation (fun () -> assert false)
let (module B) = Backends.backend_module Backends.Cc
let _ = B.num_devices ()|},
      "none" );
    ( "a dummy staged callback calling Backends.impl_of_backend or unwrap without compile or link \
       is not a member",
      {|let _ = LL.Staged_compilation (fun () -> assert false)
let Backends.Packed_impl impl = Backends.impl_of_backend Backends.Cc
let Backends.Unwrapped (impl2, _) = Backends.unwrap ctx
let _ = (impl.bi_backend, impl2.bi_backend)|},
      "none" );
    ( "a dummy staged callback in Backends.with_backend without compile or link is not a member",
      {|let _ = LL.Staged_compilation (fun () -> assert false)
let _ = Backends.with_backend ctx { f = (fun (module B) raw -> (raw, B.name)) }|},
      "none" );
    ( "a staged callback compiled through an unpacked Backends.backend_module is a member",
      {|let llc = LL.Staged_compilation (fun () -> PPrint.string "sk_staged[0] = 2.0f;")
let () =
  let backend = Backends.backend_module (Backends.get_backend ~backend_name:"cuda" ()) in
  let module Backend = (val backend : Ir.Backend_intf.Backend) in
  ignore (Backend.compile_lowered ~lowered_transform:(fun o -> [ { o with llc } ]) lowering)|},
      "staged callback" );
    ( "a staged callback compiled through a conditional Backends.backend_module is a member",
      {|let llc = LL.Staged_compilation (fun () -> PPrint.string "sk_staged[0] = 2.0f;")
let () =
  let backend =
    if use_cuda then Backends.backend_module Backends.Cuda
    else Backends.backend_module Backends.Cc
  in
  let module B = (val backend) in
  ignore (B.compile_lowered ~lowered_transform:(fun o -> [ { o with llc } ]) lowering)|},
      "staged callback" );
    ( "a dummy staged callback unpacking a conditional backend without compile or link is not a \
       member",
      {|let _ = LL.Staged_compilation (fun () -> assert false)
let () =
  let backend =
    if use_cuda then Backends.backend_module Backends.Cuda
    else Backends.backend_module Backends.Cc
  in
  let module B = (val backend) in
  ignore (B.num_devices ())|},
      "none" );
    ( "a staged callback linked through Backends.unwrap and bi_module is a member",
      {|let llc = LL.Staged_compilation (fun () -> PPrint.string "sk_staged[0] = 2.0f;")
let Backends.Unwrapped (impl, raw) = Backends.unwrap ctx
let (module B) = impl.bi_module
let _ = B.link raw code|},
      "staged callback" );
    ( "a staged callback compiled inside Backends.with_backend is a member",
      {|let llc = LL.Staged_compilation (fun () -> PPrint.string "sk_staged[0] = 2.0f;")
let _ =
  Backends.with_backend ctx
    {
      f =
        (fun (module B) raw ->
          (raw, B.compile_lowered ~lowered_transform:(fun o -> [ { o with llc } ]) lowering));
    }|},
      "staged callback" );
    ( "a staged callback compiled through Autotune.Context_driver.compile without an as-written \
       lowering is a member",
      {|let llc = LL.Staged_compilation (fun () -> PPrint.string "sk_staged[0] = 2.0f;")
let _ = Autotune.Context_driver.compile ~lowered_transform:(fun o -> [ { o with llc } ]) ctx comp bindings|},
      "staged callback; hand-built transform" );
    ( "a staged callback compiled through Autotune.Context_driver.compile_outcome under open \
       Autotune is a member",
      {|open Autotune
let llc = LL.Staged_compilation (fun () -> PPrint.string "sk_staged[0] = 2.0f;")
let _ = Context_driver.compile_outcome ~lowered_transform:(fun o -> [ { o with llc } ]) ctx comp bindings|},
      "staged callback; hand-built transform" );
    ( "a staged callback compiled through a five-step module alias chain is a member",
      {|module A = Context
module B = A
module C = B
module D = C
module E = D
let llc = LL.Staged_compilation (fun () -> PPrint.string "sk_staged[0] = 2.0f;")
let _ = E.compile ~lowered_transform:(fun o -> [ { o with llc } ]) ctx comp bindings|},
      "staged callback; hand-built transform" );
    ( "a dummy staged callback calling a locally shadowed Context module is not a member",
      {|module Context = struct
  let compile x = x
end
let _ = Context.compile (LL.Staged_compilation (fun () -> assert false))|},
      "none" );
    ( "a staged callback compiled through a parameter annotated with Backends.backend_module is a \
       member",
      {|let llc = LL.Staged_compilation (fun () -> PPrint.string "sk_staged[0] = 2.0f;")
let run_with (backend : ('d, 'r, 'e) Backends.backend_module) =
  let (module B) = backend in
  B.compile_lowered ~lowered_transform:(fun o -> [ { o with llc } ]) lowering|},
      "staged callback" );
    ( "a staged callback compiled through a let binding annotated with Ir.Backend_intf.Backend is \
       a member",
      {|let llc = LL.Staged_compilation (fun () -> PPrint.string "sk_staged[0] = 2.0f;")
let () =
  let b : (module Ir.Backend_intf.Backend) = Option.get selected in
  let module B = (val b) in
  ignore (B.compile_lowered ~lowered_transform:(fun o -> [ { o with llc } ]) lowering)|},
      "staged callback" );
    ( "a dummy staged callback unpacking a let binding annotated with Ir.Backend_intf.Backend \
       without compile or link is not a member",
      {|let _ = LL.Staged_compilation (fun () -> assert false)
let () =
  let b : (module Ir.Backend_intf.Backend) = Option.get selected in
  let module B = (val b) in
  ignore (B.num_devices ())|},
      "none" );
    ( "a later open overrides an earlier value binding of a harness value",
      {|let execute = ()
open Ll_test
let got = execute ~name o ~seed ~read|},
      "through Ll_test.execute" );
    ( "a later open of Context overrides an earlier local compile binding",
      {|let compile x = x
open Context
let llc = LL.Staged_compilation (fun () -> PPrint.string "sk_staged[0] = 2.0f;")
let _ = compile ~lowered_transform:(fun o -> [ { o with llc } ]) ctx comp bindings|},
      "staged callback; hand-built transform" );
    ( "a harness helper compiling inside a local module retains its route",
      {|let _ = Ast_kit.local_module_compile o ctx comp bindings|},
      "through Ast_kit.local_module_compile" );
    ( "a qualified call into a nested harness module keeps its route",
      {|let _ = Kit.Inner.run ~name o|},
      "through Kit.Inner.run" );
    ( "a nested harness module reached under open of its parent keeps its route",
      {|open Kit
let _ = Inner.run ~name o|},
      "through Kit.Inner.run" );
    ( "a later open of Ocannl overrides an earlier local module Train",
      {|module Train = struct end
open Ocannl
let llc = LL.Staged_compilation (fun () -> PPrint.string "sk_staged[0] = 2.0f;")
let _ = Train.run_once ctx t|},
      "staged callback" );
    ( "a local module Train after open Ocannl shadows Ocannl.Train",
      {|open Ocannl
module Train = struct
  let run_once _ _ = ()
end
let llc = LL.Staged_compilation (fun () -> assert false)
let _ = Train.run_once ctx t|},
      "none" );
    ( "a later open of Base does not override an earlier local module Context",
      {|module Context = struct
  let compile x = x
end
open Base
let _ = Context.compile (LL.Staged_compilation (fun () -> assert false))|},
      "none" );
    ( "an unrelated record with a bi_module field unpacked for an in-memory renderer is not a member",
      {|type renderer = { bi_module : (module S) }
let r = { bi_module = (module Pure_renderer) }
let (module B) = r.bi_module
let _ = B.compile_lowered (LL.Staged_compilation (fun () -> assert false))|},
      "none" );
    ( "an unrelated record pattern matching a bare bi_module field is not a member",
      {|let render_it { bi_module = (module B) } =
  B.compile_lowered (LL.Staged_compilation (fun () -> assert false))|},
      "none" );
    ( "a qualified Backends.bi_module record pattern unpacking and compiling is a member",
      {|let llc = LL.Staged_compilation (fun () -> PPrint.string "sk_staged[0] = 2.0f;")
let run { Backends.bi_module = (module B); _ } =
  B.compile_lowered ~lowered_transform:(fun o -> [ { o with llc } ]) lowering|},
      "staged callback" );
    ( "open Ocannl does not override a local Context = Train alias",
      {|module Context = Train
open Ocannl
let llc = LL.Staged_compilation (fun () -> PPrint.string "sk_staged[0] = 2.0f;")
let _ = Context.run_once ctx t|},
      "staged callback" );
    ( "a nested harness module colliding with another top-level support module keeps its route",
      {|let _ = Kit.Pure.run ~name o|},
      "through Kit.Pure.run" );
    ( "a support module re-exporting another harness module via module alias keeps its route",
      {|let got = Bridge.Ll_test.execute ~name o ~seed ~read|},
      "through Bridge.Ll_test.execute" );
    ( "a staged callback compiled inside a Backends.with_backend function callback is a member",
      {|let llc = LL.Staged_compilation (fun () -> PPrint.string "sk_staged[0] = 2.0f;")
let _ =
  Backends.with_backend ctx
    {
      f =
        (function
        | (module B) ->
            fun raw ->
              ( raw,
                B.compile_lowered ~lowered_transform:(fun o -> [ { o with llc } ]) lowering ));
    }|},
      "staged callback" );
    ( "a shadowed with_backend under open Backends does not qualify a pure renderer",
      {|open Backends
let with_backend renderer visitor = visitor.f renderer
let dummy = LL.Staged_compilation (fun () -> assert false)
let _ = with_backend renderer { f = (function (module R) -> R.compile_lowered dummy) }|},
      "none" );
    ( "a later open Backends overrides an earlier local with_backend",
      {|let with_backend renderer visitor = visitor.f renderer
open Backends
let llc = LL.Staged_compilation (fun () -> PPrint.string "sk_staged[0] = 2.0f;")
let _ =
  with_backend ctx
    {
      f =
        (function
        | (module B) ->
            fun raw ->
              ( raw,
                B.compile_lowered ~lowered_transform:(fun o -> [ { o with llc } ]) lowering ));
    }|},
      "staged callback" );
    ( "opening a local renderer module after open Backends shadows with_backend",
      {|module Renderer = struct
  let with_backend renderer visitor = visitor.f renderer
end
open Backends
open Renderer
let dummy = LL.Staged_compilation (fun () -> assert false)
let _ = with_backend renderer { f = (function (module R) -> R.compile_lowered dummy) }|},
      "none" );
    ( "opening Backends after a local renderer module overrides its with_backend",
      {|module Renderer = struct
  let with_backend renderer visitor = visitor.f renderer
end
open Renderer
open Backends
let llc = LL.Staged_compilation (fun () -> PPrint.string "sk_staged[0] = 2.0f;")
let _ =
  with_backend ctx
    {
      f =
        (function
        | (module B) ->
            fun raw ->
              ( raw,
                B.compile_lowered ~lowered_transform:(fun o -> [ { o with llc } ]) lowering ));
    }|},
      "staged callback" );
    ( "a staged callback compiled through a local module unpacking a backend binding is a member",
      {|module M = struct
  let backend = Backends.backend_module Backends.Cuda
  module B = (val backend)
end
let llc = LL.Staged_compilation (fun () -> PPrint.string "sk_staged[0] = 2.0f;")
let _ = M.B.compile_lowered ~lowered_transform:(fun o -> [ { o with llc } ]) lowering|},
      "staged callback" );
    ( "a staged callback compiled through a support module including Context is a member",
      {|let llc = LL.Staged_compilation (fun () -> PPrint.string "sk_staged[0] = 2.0f;")
let _ = Ctx_wrap.compile ~lowered_transform:(fun o -> [ { o with llc } ]) ctx comp bindings|},
      "staged callback" );
    ( "a support module including Context then shadowing compile does not qualify a dummy staged \
       callback",
      {|let _ = Ctx_shadow.compile (LL.Staged_compilation (fun () -> assert false))|},
      "none" );
    ( "an unshadowed compiler entry from a support module including Context still qualifies staged",
      {|let llc = LL.Staged_compilation (fun () -> PPrint.string "sk_staged[0] = 2.0f;")
let _ = Ctx_shadow.run ctx routine|},
      "staged callback" );
    ( "a support module including Context then a pure module exporting compile drops compile",
      {|let _ = Ctx_include_shadow.compile (LL.Staged_compilation (fun () -> assert false))|},
      "none" );
    ( "an unshadowed compiler entry after a pure include still qualifies staged",
      {|let llc = LL.Staged_compilation (fun () -> PPrint.string "sk_staged[0] = 2.0f;")
let _ = Ctx_include_shadow.run ctx routine|},
      "staged callback" );
    ( "opening a pure support module after Autotune.Context_driver shadows compile",
      {|open Autotune.Context_driver
open Pure_compile
let _ = compile (LL.Staged_compilation (fun () -> assert false))|},
      "none" );
    ( "opening Autotune.Context_driver after a pure support module restores compile",
      {|open Pure_compile
open Autotune.Context_driver
let llc = LL.Staged_compilation (fun () -> PPrint.string "sk_staged[0] = 2.0f;")
let _ = compile ~lowered_transform:(fun o -> [ { o with llc } ]) ctx comp bindings|},
      "staged callback; hand-built transform" );
    (* The sealed driver executes through [dispatch]: it has no [run] to supply or to shadow. *)
    ( "opening Autotune.Context_driver does not make a test's own run an entry",
      {|let run _ = ()
let _ = run (LL.Staged_compilation (fun () -> assert false))
let _ = let open Autotune.Context_driver in run (routine_id r)|},
      "none" );
    ( "opening Autotune.Context_driver keeps an opened support module's run",
      {|let kernels = let open Run_kit in let open Autotune.Context_driver in run routines|},
      "through Run_kit.run" );
    ( "Autotune.Context_driver.dispatch under an open qualifies a staged callback",
      {|open Autotune.Context_driver
let llc = LL.Staged_compilation (fun () -> PPrint.string "sk_staged[0] = 2.0f;")
let _ = dispatch ctx routine|},
      "staged callback" );
    ( "a support helper capturing an earlier compiler binding before rebinding keeps reach",
      {|let llc = LL.Staged_compilation (fun () -> PPrint.string "sk_staged[0] = 2.0f;")
let _ = Ctx_capture.execute ~lowered_transform:(fun o -> [ { o with llc } ]) ctx comp bindings|},
      "staged callback" );
    ( "the rebound pure helper in that support module does not qualify a dummy staged callback",
      {|let _ = Ctx_capture.compile (LL.Staged_compilation (fun () -> assert false))|},
      "none" );
    ( "a support module rebinding a staged helper through another binding converges and stays pure \
       alone",
      {|let _ = Rebind_cycle.a|},
      "none" );
    ( "a support module rebinding a staged helper qualifies alongside compilation",
      {|let _ = (Rebind_cycle.a, Context.compile ctx comp bindings)|},
      "through Rebind_cycle.a" );
    ( "a support helper capturing a submodule compiler before module rebinding keeps reach",
      {|let llc = LL.Staged_compilation (fun () -> PPrint.string "sk_staged[0] = 2.0f;")
let _ = Mod_capture.execute ~lowered_transform:(fun o -> [ { o with llc } ]) ctx comp bindings|},
      "staged callback" );
    ( "the rebound pure submodule in that support module does not qualify a dummy staged callback",
      {|let _ = Mod_capture.C.compile (LL.Staged_compilation (fun () -> assert false))|},
      "none" );
    (* gh-ocannl-2590: pure-submodule open shadowing and value-aliased backend dispatchers. *)
    ( "opening a support module with a pure submodule C shadows an earlier C = Context alias",
      {ocaml|module C = Context
open Mod_capture
let _ = C.compile (LL.Staged_compilation (fun () -> assert false))|ocaml},
      "none" );
    ( "a local open of a support module with a pure submodule C shadows C = Context in its body",
      {ocaml|module C = Context
let _ =
  let open Mod_capture in
  C.compile (LL.Staged_compilation (fun () -> assert false))|ocaml},
      "none" );
    ( "rebinding C = Context after opening a support module with a pure submodule C restores reach",
      {ocaml|open Mod_capture
module C = Context
let llc = LL.Staged_compilation (fun () -> PPrint.string "sk_staged[0] = 2.0f;")
let _ = C.compile ~lowered_transform:(fun o -> [ { o with llc } ]) ctx comp bindings|ocaml},
      "staged callback; hand-built transform" );
    ( "opening a support module whose submodule C exports a compiler keeps reach",
      {ocaml|module C = struct
  let compile x = x
end
open Mod_compile_capture
let llc = LL.Staged_compilation (fun () -> PPrint.string "sk_staged[0] = 2.0f;")
let _ = C.compile ~lowered_transform:(fun o -> [ { o with llc } ]) ctx comp bindings|ocaml},
      "staged callback" );
    ( "opening a non-final submodule inside a support module does not inherit a later rebound pure C",
      {ocaml|let llc = LL.Staged_compilation (fun () -> PPrint.string "sk_staged[0] = 2.0f;")
let _ = Mod_nonfinal_sub_open.execute ~lowered_transform:(fun o -> [ { o with llc } ]) ctx comp bindings|ocaml},
      "staged callback" );
    ( "a staged callback compiled through a value alias of Backends.with_backend is a member",
      {ocaml|type ('d, 'r, 'e) bm = ('d, 'r, 'e) Backends.backend_module
let llc = LL.Staged_compilation (fun () -> PPrint.string "sk_staged[0] = 2.0f;")
let _ =
  let dispatch = Backends.with_backend in
  dispatch ctx
    {
      f =
        (fun (type d r e) ((module B) : (d, r, e) bm) raw ->
          ignore (B.compile_lowered ~lowered_transform:(fun o -> [ { o with llc } ]) lowering);
          (raw, ()));
    }|ocaml},
      "staged callback" );
    ( "a staged callback compiled through a chained value alias of Backends.query is a member",
      {ocaml|type ('d, 'r, 'e) bm = ('d, 'r, 'e) Backends.backend_module
let q1 = Backends.query
let q2 = q1
let llc = LL.Staged_compilation (fun () -> PPrint.string "sk_staged[0] = 2.0f;")
let _ =
  q2 ctx
    {
      q =
        (fun (type d r e) ((module B) : (d, r, e) bm) _raw ->
          ignore (B.compile_lowered ~lowered_transform:(fun o -> [ { o with llc } ]) lowering));
    }|ocaml},
      "staged callback" );
    ( "a staged callback compiled through a local-module value alias of Backends.with_backend is a \
       member",
      {ocaml|type ('d, 'r, 'e) bm = ('d, 'r, 'e) Backends.backend_module
module D = struct
  let dispatch = Backends.with_backend
end
let llc = LL.Staged_compilation (fun () -> PPrint.string "sk_staged[0] = 2.0f;")
let _ =
  D.dispatch ctx
    {
      f =
        (fun (type d r e) ((module B) : (d, r, e) bm) raw ->
          ignore (B.compile_lowered ~lowered_transform:(fun o -> [ { o with llc } ]) lowering);
          (raw, ()));
    }|ocaml},
      "staged callback" );
    ( "a staged callback compiled through a support-module alias of Backends.with_backend is a \
       member",
      {ocaml|type ('d, 'r, 'e) bm = ('d, 'r, 'e) Backends.backend_module
let llc = LL.Staged_compilation (fun () -> PPrint.string "sk_staged[0] = 2.0f;")
let _ =
  Dispatch_kit.dispatch ctx
    {
      f =
        (fun (type d r e) ((module B) : (d, r, e) bm) raw ->
          ignore (B.compile_lowered ~lowered_transform:(fun o -> [ { o with llc } ]) lowering);
          (raw, ()));
    }|ocaml},
      "staged callback" );
    ( "a dummy staged callback in a shadowing local dispatch function is not a member",
      {ocaml|let dispatch = fun renderer op -> op.f renderer
let dummy = LL.Staged_compilation (fun () -> assert false)
let _ = dispatch renderer { f = (fun (module R) -> R.compile_lowered dummy) }|ocaml},
      "none" );
    ( "re-shadowing a Backends.with_backend alias with a local function drops callback provenance",
      {ocaml|let dispatch = Backends.with_backend
let dummy = LL.Staged_compilation (fun () -> assert false)
let _ =
  let dispatch = fun renderer op -> op.f renderer in
  dispatch renderer { f = (fun (module R) -> R.compile_lowered dummy) }|ocaml},
      "none" );
    ( "a dummy staged callback through a Backends.with_backend alias without compile or link is \
       not a member",
      {ocaml|type ('d, 'r, 'e) bm = ('d, 'r, 'e) Backends.backend_module
let dispatch = Backends.with_backend
let _ = LL.Staged_compilation (fun () -> assert false)
let _ =
  dispatch ctx
    { f = (fun (type d r e) ((module B) : (d, r, e) bm) raw -> (raw, B.num_devices ())) }|ocaml},
      "none" );
    ( "a support dispatcher alias that also compiles a staged kernel preserves its route",
      {ocaml|let _ = Dispatch_compile_kit.saved|ocaml},
      "through Dispatch_compile_kit.saved" );
    ( "a support dispatcher alias that also compiles a staged kernel keeps callback provenance",
      {ocaml|type ('d, 'r, 'e) bm = ('d, 'r, 'e) Backends.backend_module
let llc = LL.Staged_compilation (fun () -> PPrint.string "sk_staged[0] = 2.0f;")
let _ =
  Dispatch_compile_kit.saved ctx
    {
      q =
        (fun (type d r e) ((module B) : (d, r, e) bm) _raw ->
          ignore (B.compile_lowered ~lowered_transform:(fun o -> [ { o with llc } ]) lowering));
    }|ocaml},
      "staged callback; through Dispatch_compile_kit.saved" );
    ( "an open of a deep pure support submodule does not suppress library Context.compile",
      {ocaml|open Outer_trunc.Kit_trunc.Sub
let llc = LL.Staged_compilation (fun () -> PPrint.string "sk_staged[0] = 2.0f;")
let _ = Context.compile ~lowered_transform:(fun o -> [ { o with llc } ]) ctx comp bindings|ocaml},
      "staged callback; hand-built transform" );
    ( "a support module named Cc_backend does not suppress Context.Cc_backend.compiler_command",
      {ocaml|let _ = Context.Cc_backend.compiler_command ()|ocaml},
      "calls cc's compiler" );
    ( "an expression-local module D inside a support module does not replace S.D.dispatch",
      {ocaml|type ('d, 'r, 'e) bm = ('d, 'r, 'e) Backends.backend_module
let llc = LL.Staged_compilation (fun () -> PPrint.string "sk_staged[0] = 2.0f;")
let _ =
  Local_mod_dispatch_kit.saved ctx
    {
      q =
        (fun (type d r e) ((module B) : (d, r, e) bm) _raw ->
          ignore (B.compile_lowered ~lowered_transform:(fun o -> [ { o with llc } ]) lowering));
    }|ocaml},
      "staged callback" );
    ( "an expression-local dispatcher module D does not replace a pure exported S.D.dispatch",
      {ocaml|let dummy = LL.Staged_compilation (fun () -> assert false)
let _ = Local_mod_pure_dispatch_kit.saved renderer { q = (fun (module R) -> R.compile_lowered dummy) }|ocaml},
      "none" );
    ( "a support helper in a let rec group capturing a later-rebound sibling compiler keeps reach",
      {|let llc = LL.Staged_compilation (fun () -> PPrint.string "sk_staged[0] = 2.0f;")
let _ = Rec_capture.execute ~lowered_transform:(fun o -> [ { o with llc } ]) ctx comp bindings|},
      "staged callback" );
    ( "the rebound pure sibling after that let rec group does not qualify a dummy staged callback",
      {|let _ = Rec_capture.compile (LL.Staged_compilation (fun () -> assert false))|},
      "none" );
    ( "a support helper capturing a nested submodule staged callback before outer rebinding keeps \
       its route",
      {|let _ = (Mod_nested_capture.execute, Context.compile ctx comp bindings)|},
      "through Mod_nested_capture.execute" );
    ( "the replaced nested submodule does not keep the earlier staged route",
      {|let _ = (Mod_nested_capture.C.D.staged, Context.compile ctx comp bindings)|},
      "none" );
    ( "a support helper referencing a compiler from an inline struct include keeps reach",
      {|let llc = LL.Staged_compilation (fun () -> PPrint.string "sk_staged[0] = 2.0f;")
let _ = Inline_include.execute ~lowered_transform:(fun o -> [ { o with llc } ]) ctx comp bindings|},
      "staged callback" );
    ( "a support helper capturing an internal sibling value before enclosing module rebinding \
       keeps its route",
      {|let _ = (Mod_internal_capture.execute, Context.compile ctx comp bindings)|},
      "through Mod_internal_capture.execute" );
    ( "a support module aliasing a submodule that included a harness before rebinding keeps its \
       route",
      {|let _ = Mod_harness_alias.Saved.execute ~name o ~seed ~read|},
      "through Mod_harness_alias.Saved.execute" );
    ( "the replaced submodule in that harness alias support module loses its route",
      {|let _ = Mod_harness_alias.C.execute ~name o ~seed ~read|},
      "none" );
    ( "an anonymous open inside a support module does not overwrite its earlier exported helper",
      {|let _ = Anon_open_shadow.execute ~name o ~seed ~read|},
      "through Anon_open_shadow.execute" );
    ( "a support helper referencing a binding shadowed by an anonymous open stays pure",
      {|let _ = Anon_open_shadow.pure 1|},
      "none" );
    ( "an exported alias of a module opened from an anonymous struct forwards its routes",
      {|let _ = Anon_open_export.Saved.execute ~name o ~seed ~read|},
      "through Anon_open_export.Saved.execute" );
    ( "an include of a module opened from an anonymous struct forwards its routes",
      {|let _ = Anon_open_export.execute ~name o ~seed ~read|},
      "through Anon_open_export.execute" );
    ( "the anonymously opened module itself is not exported",
      {|let _ = Anon_open_export.C.execute ~name o ~seed ~read|},
      "none" );
    ( "a staged callback compiled through a backend carrier exported by a support module is a member",
      {|let llc = LL.Staged_compilation (fun () -> PPrint.string "sk_staged[0] = 2.0f;")
let (module B) = Backend_kit.backend
let _ = B.compile_lowered ~lowered_transform:(fun o -> [ { o with llc } ]) lowering|},
      "staged callback" );
    ( "a dummy staged callback unpacking a support module backend carrier without compile is not a \
       member",
      {|let _ = LL.Staged_compilation (fun () -> assert false)
let (module B) = Backend_kit.backend
let _ = B.num_devices ()|},
      "none" );
    ( "calling a support module including Context without staged or as-written is not a member",
      {|let _ = Ctx_wrap.compile ctx comp bindings|},
      "none" );
    ( "a staged callback compiled through a local module including Context is a member",
      {|module C = struct
  include Context
end
let llc = LL.Staged_compilation (fun () -> PPrint.string "sk_staged[0] = 2.0f;")
let _ = C.compile ~lowered_transform:(fun o -> [ { o with llc } ]) ctx comp bindings|},
      "staged callback; hand-built transform" );
    ( "a local module including Context then shadowing compile does not qualify a dummy staged \
       callback",
      {|module C = struct
  include Context
  let compile x = x
end
let _ = C.compile (LL.Staged_compilation (fun () -> assert false))|},
      "none" );
    ( "a staged callback beside Ll_test.execute keeps both routes",
      {|let llc = LL.Staged_compilation (fun () -> PPrint.string "sk_staged[0] = 2.0f;")
let got = Ll_test.execute ~name o ~seed ~read|},
      "staged callback; through Ll_test.execute" );
    ( "a pure staged-building harness helper called without compilation is not a member",
      {|let _ = Ast_kit.dummy_staged ()|},
      "none" );
    ( "a pure staged-building harness helper called alongside Context.compile is a member",
      {|let llc = Ast_kit.dummy_staged ()
let _ = Context.compile ~lowered_transform:(fun o -> [ { o with llc } ]) ctx comp bindings|},
      "through Ast_kit.dummy_staged" );
    ( "a compiling staged-building harness helper is a member through include",
      {|let _ = Ast_wrap.compile_staged ctx comp bindings|},
      "through Ast_wrap.compile_staged" );
    ( "matching on the constructor builds nothing",
      {|let opaque = function LL.Staged_compilation _ -> true | _ -> false|},
      "none" );
    ( "a hand-held lowering through the seam is a member",
      {|let _ = Context.link (Context.compile_lowered ctx (Context.lowering_as_written ~name o))|},
      "as-written lowering" );
    ( "a lowering made here and compiled by its caller is one too",
      {|let hand_built ~name o = Context.lowering_as_written ~name o|},
      "as-written lowering" );
    ( "the lowering of a program compiled in stages is not",
      {|let _ = Context.link (Context.compile_lowered ctx (Context.lower ctx comp bindings))|},
      "none" );
    ( "link_delta's ~as_written:true links nothing",
      {|let _ = Context.link_delta ~as_written:true ctx o [ o ]|},
      "none" );
    ( "a harness value reaching the seam, by its qualifier",
      {|let got = Ll_test.execute ~name o ~seed ~read|},
      "through Ll_test.execute" );
    ("a harness value reaching nothing is not", {|let v = Ll_test.cycle 3|}, "none");
    ( "a harness value reached through an alias of its module",
      {|module H = Bench_harness
let kernels = H.time_shipped_kernels routines|},
      "through Bench_harness.time_shipped_kernels" );
    ( "a harness value reached through a library's qualifier",
      {|let got = Test_support.Ll_test.run ~name o|},
      "through Ll_test.run" );
    ( "a harness value reached by its bare name under an open",
      {|open Ll_test
let got = execute ~name o ~seed ~read|},
      "through Ll_test.execute" );
    ( "a test's own value of a harness value's name, nothing opened, is not",
      {|let execute x = x
let got = execute 1|},
      "none" );
    ( "a support module including the harness passes its values on",
      {|let got = Ll_wrap.run ~name o|},
      "through Ll_wrap.run" );
    ("a link-free harness value is not", {|let d = Pure.delta ctx o|}, "none");
    ( "a comment or a string naming the routes is not",
      {|(* Context.lowering_as_written ~name o *)
let note = "LL.Staged_compilation"|},
      "none" );
    (* gh-ocannl-1772's negative control: a test compiling a literal source through cc's compiler
       command, under the alias every such test binds. *)
    ( "a literal source compiled with cc's compiler command is a member",
      {|module Cc = Context.Cc_backend
let () = ignore (Sys.command (Cc.compiler_command () ^ " -O0 -c probe.c -o probe.o"))|},
      "calls cc's compiler" );
    ( "cc's compiler command through the backends library is a member",
      {|open Backends
let () = ignore (Sys.command (Cc_backend.compiler_command () ^ " -O0 -c probe.c -o probe.o"))|},
      "calls cc's compiler" );
    ( "a compiler entry by its bare name under an open",
      {|open Context.Cc_backend
let flags = kernel_compiler_flags ()|},
      "calls cc's compiler" );
    ( "a test's own compiler_command, nothing opened, is not",
      {|let compiler_command () = "cc"
let c = compiler_command ()|},
      "none" );
    ( "a backend value that compiles nothing is not",
      {|let id = Context.Cc_backend.compiler_executable_identity "cc"|},
      "none" );
    ( "nvrtc on a literal source",
      {|let _ = Cudajit.Nvrtc.compile_to_ptx ~cu_src:"bad" ~name:"t.cu" ~options:[] ~with_debug:false|},
      "calls cuda's compiler" );
    ( "HIP's seam through its implementation module",
      {|let _ = Hip_backend.Impl.hip_to_code ~name:"p" "extern \"C\" __global__ void p() {}"|},
      "calls hip's compiler" );
    ( "Metal's library from source under an alias of the bindings",
      {|module Me = Metal
let library = Me.Library.on_device device ~source options|},
      "calls metal's compiler" );
    ( "a harness value calling a compiler",
      {|let _ = Asm_kit.compile ~src:"x.c"|},
      "through Asm_kit.compile" );
  ]

(** How the two populations the harness routes reach are told apart, and the evidence a compiler
    entry is still spelled (gh-ocannl-1772). *)
let population_cases =
  [
    ( "a value reaching the seam reaches an as-written lowering",
      (fun () -> Exec.base_routes exec_harness [ Exec.Through "Ll_wrap.execute" ]),
      "as-written lowering" );
    ( "a support transform belongs to kernel execution",
      (fun () ->
        Exec.base_routes exec_harness [ Exec.Through "Transform_kit.run" ]
        |> List.filter ~f:Exec.builds_kernel_text),
      "hand-built transform" );
    ( "a value calling a compiler reaches that compiler alone",
      (fun () -> Exec.base_routes exec_harness [ Exec.Through "Asm_kit.compile" ]),
      "calls cc's compiler" );
    ( "the kernel-text population keeps only the routes reaching a built kernel",
      (fun () ->
        Exec.restrict exec_harness ~keep:Exec.builds_kernel_text
          [ Exec.Through "Asm_kit.compile"; Exec.Through "Ll_test.run"; Exec.Compiles "cc" ]),
      "through Ll_test.run" );
  ]

let entry_cases =
  [
    ( "an entry spelled through an alias",
      {|module Cc = Context.Cc_backend
let c = Cc.compiler_command|},
      "Cc_backend.compiler_command" );
    ("an entry in a comment is not spelled", {|(* Nvrtc.compile_to_ptx *) let x = 1|}, "none");
  ]

let render_exec = function
  | [] -> "none"
  | routes -> String.concat ~sep:"; " (List.map routes ~f:Exec.route_name)

let render_routes = function
  | [] -> "none"
  | routes -> String.concat ~sep:"; " (List.map routes ~f:Rerun.render)

let render_attempt = function
  | Attempt.Scanned () -> "scanned"
  | Attempt.Unparsed where -> "unparsed at " ^ where
  | Attempt.Raised exn -> "raised " ^ exn

let render_association = function
  | None -> "none"
  | Some (g : Scan.golden) ->
      Printf.sprintf "[%s]%s"
        (String.concat ~sep:" " g.Scan.families)
        (match g.Scan.beside with Some source -> " beside " ^ source | None -> "")

let () =
  List.iter association_cases ~f:(fun (name, contents, expected) ->
      let found =
        render_association (Scan.classify_associated ~path:"t.expected" ~contents ~source:"t.ml")
      in
      if String.equal found expected then printf "ok: association -- %s\n" name
      else fail "association -- %s: expected [%s], found [%s]" name expected found);
  List.iter
    [
      ("a plain source", "d/x.ml", "d/x");
      ("a select real", "d/x.real.ml", "d/x");
      ("a select stub", "d/x.missing.ml", "d/x");
    ]
    ~f:(fun (name, path, expected) ->
      let found = Scan.source_stem path in
      if String.equal found expected then printf "ok: stem -- %s\n" name
      else fail "stem -- %s: expected [%s], found [%s]" name expected found);
  List.iter golden_cases ~f:(fun (name, path, contents, expected) ->
      let found = render_golden (Scan.classify_golden ~path ~contents) in
      if String.equal found expected then printf "ok: golden -- %s\n" name
      else fail "golden -- %s: expected [%s], found [%s]" name expected found);
  List.iter source_cases ~f:(fun (name, source, expected) ->
      let found =
        Attempt.attempted ~what:"source" ~name ~default:"<unscanned>" (fun () ->
            render_site
              (Scan.classify_source ~emitters ~helpers ~support_aliases:Scan.empty_support_aliases
                 ~path:"case.ml" ~contents:source))
      in
      if String.equal (String.strip found) (String.strip expected) then
        printf "ok: source -- %s\n" name
      else fail "source -- %s: expected [%s], found [%s]" name expected found);
  List.iter boundary_cases ~f:(fun (boundary, name, source, pins) ->
      let expected = String.strip (pins ^ " +partial(" ^ Scan.boundary_tag boundary ^ ")") in
      let found =
        Attempt.attempted ~what:"boundary" ~name ~default:"<unscanned>" (fun () ->
            render_site
              (Scan.classify_source ~emitters ~helpers ~support_aliases:Scan.empty_support_aliases
                 ~path:"case.ml" ~contents:source))
      in
      if String.equal (String.strip found) expected then printf "ok: boundary -- %s\n" name
      else fail "boundary -- %s: expected [%s], found [%s]" name expected found);
  Verdict.p_all "every partial-itemisation boundary has a case meeting it alone"
    Scan.all_of_boundary ~f:(fun boundary ->
      List.exists boundary_cases ~f:(fun (b, _, _, _) -> Poly.equal b boundary));
  List.iter library_cases ~f:(fun (name, path, expected) ->
      let found = Rerun.owned_by_library rerun_tree ~path in
      if Bool.equal found expected then printf "ok: support module -- %s\n" name
      else fail "support module -- %s: expected %b, found %b" name expected found);
  let frontier =
    String.concat ~sep:"; "
      (List.map (Map.to_alist exec_harness.Exec.values) ~f:(fun (value, routes) ->
           value ^ " [" ^ String.concat ~sep:"; " (List.map routes ~f:Exec.route_name) ^ "]"))
  in
  if String.equal frontier exec_frontier_expected then
    printf "ok: harness -- the frontier closes under reference and include, and nothing else\n"
  else fail "harness: expected [%s], found [%s]" exec_frontier_expected frontier;
  let callback_frontier =
    String.concat ~sep:"; " (Set.to_list exec_harness.Exec.backend_callbacks)
  in
  if String.equal callback_frontier exec_callbacks_expected then
    printf "ok: harness callbacks -- exported backend callback dispatchers match expected set\n"
  else fail "harness callbacks: expected [%s], found [%s]" exec_callbacks_expected callback_frontier;
  let helper_frontier = List.map helpers ~f:render_helper in
  if List.equal String.equal helper_frontier helper_frontier_expected then
    printf
      "ok: helpers -- the support helper list includes both alias names and the pattern-local open \
       with their fragments\n"
  else
    fail "helpers: expected [%s], found [%s]"
      (String.concat ~sep:"; " helper_frontier_expected)
      (String.concat ~sep:"; " helper_frontier);
  (* Check before helper classification, which would discard a tuple RHS even for a name that
     slipped through the pattern reader. *)
  let support_bindings =
    Test_scan.Ocaml_source.parse helper_module |> Scan.top_level_values_with_rhs
  in
  Verdict.Claims.p_none "the support binding reader excludes tuple components" support_bindings
    ~f:(fun (name, _) -> String.equal name "tuple_helper");
  List.iter helper_cases ~f:(fun (name, source, expected) ->
      let found =
        Attempt.attempted ~what:"helper" ~name ~default:"<unscanned>" (fun () ->
            render_site
              (Scan.classify_source ~emitters ~helpers ~support_aliases:Scan.empty_support_aliases
                 ~path:"case.ml" ~contents:source))
      in
      if String.equal (String.strip found) (String.strip expected) then
        printf "ok: helper -- %s\n" name
      else fail "helper -- %s: expected [%s], found [%s]" name expected found);
  let support_alias_frontier = render_support_aliases support_aliases in
  if List.equal String.equal support_alias_frontier support_alias_frontier_expected then
    printf
      "ok: support aliases -- top-level aliases close over include and respect .mli hiding, and \
       nothing else\n"
  else
    fail "support aliases: expected [%s], found [%s]"
      (String.concat ~sep:"; " support_alias_frontier_expected)
      (String.concat ~sep:"; " support_alias_frontier);
  List.iter support_alias_cases ~f:(fun (name, source, expected) ->
      let found =
        Attempt.attempted ~what:"support alias" ~name ~default:"<unscanned>" (fun () ->
            render_site
              (Scan.classify_source ~emitters ~helpers ~support_aliases ~path:"case.ml"
                 ~contents:source))
      in
      if String.equal (String.strip found) (String.strip expected) then
        printf "ok: support alias -- %s\n" name
      else fail "support alias -- %s: expected [%s], found [%s]" name expected found);
  List.iter support_alias_rejection_cases ~f:(fun (name, source, expected) ->
      let found =
        Attempt.attempted ~what:"support alias rejection" ~name ~default:(-1) (fun () ->
            List.length
              (Scan.rejections ~emitters ~support_aliases ~path:"case.ml" ~contents:source))
      in
      if expected = found then printf "ok: support alias rejection -- %s\n" name
      else fail "support alias rejection -- %s: expected %d refusals, found %d" name expected found);
  List.iter population_cases ~f:(fun (name, f, expected) ->
      let found = render_exec (f ()) in
      if String.equal found expected then printf "ok: population -- %s\n" name
      else fail "population -- %s: expected [%s], found [%s]" name expected found);
  List.iter entry_cases ~f:(fun (name, source, expected) ->
      let found =
        Attempt.attempted ~what:"entry" ~name ~default:"<unscanned>" (fun () ->
            match Exec.entries_named ~contents:source with
            | [] -> "none"
            | entries -> String.concat ~sep:", " (List.map entries ~f:Exec.entry_name))
      in
      if String.equal found expected then printf "ok: entry -- %s\n" name
      else fail "entry -- %s: expected [%s], found [%s]" name expected found);
  List.iter exec_cases ~f:(fun (name, source, expected) ->
      let found =
        Attempt.attempted ~what:"executing" ~name ~default:"<unscanned>" (fun () ->
            render_exec (Exec.classify exec_harness ~contents:source))
      in
      if String.equal found expected then printf "ok: executing -- %s\n" name
      else fail "executing -- %s: expected [%s], found [%s]" name expected found);
  List.iter rerun_cases ~f:(fun (name, f, expected) ->
      let found = render_routes (f ()) in
      if String.equal found expected then printf "ok: rerun -- %s\n" name
      else fail "rerun -- %s: expected [%s], found [%s]" name expected found);
  List.iter selection_cases ~f:(fun (name, f, expected) ->
      let found = render_selections (f ()) in
      if String.equal found expected then printf "ok: selection -- %s\n" name
      else fail "selection -- %s: expected [%s], found [%s]" name expected found);
  List.iter attempt_cases ~f:(fun (name, f, expected) ->
      let found = render_attempt (Attempt.run f) in
      if String.equal found expected then printf "ok: attempt -- %s\n" name
      else fail "attempt -- %s: expected [%s], found [%s]" name expected found);
  List.iter rejection_cases ~f:(fun (name, source, expected) ->
      let found =
        Attempt.attempted ~what:"rejection" ~name ~default:(-1) (fun () ->
            List.length
              (Scan.rejections ~emitters ~support_aliases:Scan.empty_support_aliases ~path:"case.ml"
                 ~contents:source))
      in
      if expected = found then printf "ok: rejection -- %s\n" name
      else fail "rejection -- %s: expected %d refusals, found %d" name expected found);
  Test_scan.Refusal_control_manifest.print "codegen_text_inventory.ml"
