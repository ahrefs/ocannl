open Base
open Verdict.Claims
module Cs = Ir.C_syntax
module LL = Ir.Low_level
module Tn = Ir.Tnode
module Idx = Ir.Indexing

module Config (Input : sig
  val procs : LL.t array
end) =
struct
  include Cs.Pure_C_config (struct
    let procs = Input.procs
    let full_printf_support = true
  end)
end

module Driver = Cs.Compile_driver (Config)

module Syntax = Cs.C_syntax (Config (struct
  let procs = [||]
end))

let optimized llc =
  Ll_builders.sealed
    {
      LL.traced_store = Map.empty (module Tn);
      llc;
      optimize_ctx = LL.empty_optimize_ctx ();
      merge_node = None;
      workgroup_shared = Set.empty (module Tn);
      simdgroup_fragments = Set.empty (module Tn);
      masked_fragments = Set.empty (module Tn);
      swizzled = Map.empty (module Tn);
      pipelined = Map.empty (module Tn);
      privatized_tiles = [];
      zero_fringe = Set.empty (module Tn);
      flip_candidates = [];
      spliced_rbw = Set.empty (module Tn);
      source = llc;
    }

let headers =
  [
    ("nvcuda::wmma", "#include <mma.h>");
    ("rocwmma::", "#include <rocwmma/rocwmma.hpp>");
    ("simdgroup_load", "#include <metal_simdgroup_matrix>");
  ]

let prepare text =
  Syntax.filter_and_prepend_builtins ~conditional_includes:headers ~routine_names:[]
    ~includes:"BASE" ~builtins:[] ~proc_doc:(PPrint.string text) ()

let () =
  p_all "vendor headers follow real identifier and namespace tokens" headers
    ~f:(fun (marker, header) ->
      String.is_prefix (prepare (marker ^ "(x);")) ~prefix:(header ^ "\nBASE\n"));
  let decoys =
    List.concat_map headers ~f:(fun (marker, _) ->
        [
          "prefix_" ^ marker;
          "/* " ^ marker ^ " */";
          "// " ^ marker ^ "\n";
          "printf(\"" ^ marker ^ "\");";
          "'" ^ marker ^ "'";
        ])
    @ [
        "nvcuda::wmma_suffix";
        "simdgroup_load_suffix";
        {|printf("escaped \" simdgroup_load");|};
        {|nvcuda "literal" :: wmma|};
      ]
  in
  p_all "longer identifiers comments and literals cannot inject vendor headers" decoys
    ~f:(fun source -> String.is_prefix (prepare source) ~prefix:"BASE\n");
  p "qualified tokens match across spaces and comments"
    (String.is_prefix
       (prepare "nvcuda /* namespace */ :: wmma::load_matrix_sync(x);")
       ~prefix:"#include <mma.h>\n");
  p "a commented include cannot suppress a required header"
    (String.is_prefix
       (prepare "/*\n#include <mma.h>\n*/ nvcuda::wmma::fragment x;")
       ~prefix:"#include <mma.h>\n");
  let prepared = prepare "rocwmma::fragment x;" in
  p "direct compiler preparation is idempotent"
    (String.equal prepared (Cs.prepend_conditional_includes ~conditional_includes:headers prepared));
  let builtins = [ ("dependency", "DEPENDENCY", []); ("helper", "HELPER", [ "dependency" ]) ] in
  let source =
    Syntax.filter_and_prepend_builtins ~routine_names:[] ~includes:"BASE" ~builtins
      ~proc_doc:(PPrint.string "helper(x);") ()
  in
  p "builtin dependencies retain declaration order"
    (String.equal source "BASE\nDEPENDENCY\nHELPER\nhelper(x);");
  p "builtin decoys share the vendor token scan"
    (String.equal
       (Syntax.filter_and_prepend_builtins ~routine_names:[] ~includes:"BASE" ~builtins
          ~proc_doc:(PPrint.string {|helper_suffix(); /* helper */ puts("helper");|})
          ())
       {|BASE
helper_suffix(); /* helper */ puts("helper");|})

(* {2 The cached batch compile, over a fake compiler}

   Its files are [test/operations/batch_compile_artifacts]'s. *)

module BC = Ir.Batch_compile
module CC = Ir.Compile_cost

(* An ambient [log_level] above 1 with debug files on is device debugging, which bypasses the
   cache. *)
let () = Utils.settings.log_level <- 0
let injected = Failure "injected compiler failure"

(* CUDA's conventions; the cases below vary one field at a time. *)
let gpu : BC.conventions =
  {
    facts = Ir.Backend_intf.cc_facts;
    empty_prefix_name = "";
    compiler_writes_sources = false;
    uncached_compile_locks = true;
    always_lock = true;
    stale_artifacts = Stale_outputs_cleared { code = ".fakecode"; log = ".fakelog" };
    at_link = false;
  }

let driver ?(capacity = 1024) conventions : int ref BC.t =
  BC.create conventions ~capacity_bytes:(fun () -> capacity)

let proc text = optimized (LL.Comment text)

let prepare ?(bindings = Idx.Empty) ?(batch = true) t kernels =
  let names, texts = List.unzip kernels in
  BC.prepare t ~batch ~render:(fun () ->
      Driver.render_batch ~names:(Array.of_list names) bindings (Array.of_list_map texts ~f:proc)
        ~includes:"BASE" ~builtins:[] ())

(* Compiles with a compiler that answers a new program per call: the programs, and the jobs in the
   order they ran. *)
let compile ?cacheable ?(options = BC.Per_batch (fun () -> [ "opt" ])) ?extra_key_parts ?diagnose
    ?concurrent ?(on_call = fun _ -> ()) t b =
  let jobs = ref [] in
  let programs =
    BC.compile t b ?cacheable ~options ?extra_key_parts ?diagnose ?concurrent
      ~start:(fun job () ->
        jobs := job :: !jobs;
        on_call job;
        ref (List.length !jobs))
      ~program_of:(fun _ program -> (program, 1))
      ()
  in
  (programs, List.rev !jobs)

let suffixes jobs = List.map jobs ~f:(fun (job : BC.job) -> job.suffix)
let same_suffixes jobs expected = List.equal String.equal (suffixes jobs) expected
let raised f = match f () with _ -> None | exception exn -> Some exn

let () =
  let first, bindings = Idx.get_static_symbol Idx.Empty in
  let second, bindings = Idx.get_static_symbol bindings in
  let t = driver gpu in
  let b = prepare ~bindings ~batch:false t [ ("asm", "first procedure") ] in
  let programs, jobs = compile t b in
  p "single compiler receives the sanitized emitted symbol once"
    (List.length jobs = 1
    && String.equal b.artifact_name "asm__"
    && String.equal (snd programs.(0)) "asm__");
  let kparams, _, _ = b.rendered.entries.(0) in
  let actual_symbols =
    List.filter_map kparams ~f:(function _, Ir.Backend_intf.Static_idx s -> Some s | _ -> None)
  in
  p_all2 "static parameters retain binding order" (Array.of_list actual_symbols) [| first; second |]
    ~f:Idx.equal_static_symbol

let () =
  let t = driver gpu in
  let kernels = [ ("batch_first", "first procedure"); ("batch_second", "second procedure") ] in
  let b = prepare t kernels in
  let (programs, jobs), cold = CC.with_census (fun () -> compile t b) in
  p "batch compiles one source and shares compiler ownership"
    (same_suffixes jobs [ "" ] && phys_equal (fst programs.(0)) (fst programs.(1)));
  p "batch artifact uses the trimmed common prefix" (String.equal b.artifact_name "batch");
  p_all2 "batch metadata preserves routine order"
    (Array.map b.rendered.entries ~f:(fun (_, name, _) -> name))
    [| "batch_first"; "batch_second" |]
    ~f:String.equal;
  let source = (List.hd_exn jobs).source in
  p "batch source preserves procedure order"
    (Option.value_exn (String.substr_index source ~pattern:"first procedure")
    < Option.value_exn (String.substr_index source ~pattern:"second procedure"));
  p "a cold compile is counted and timed"
    (cold.kernels_compiled = 2 && cold.kernels_reused = 0 && Option.is_some cold.device_s);
  let (again, jobs), warm = CC.with_census (fun () -> compile t (prepare t kernels)) in
  p_empty "a warm repeat calls no compiler" ~over:kernels jobs;
  p "and is counted as reuse" (warm.kernels_compiled = 0 && warm.kernels_reused = 2);
  p_all2 "and answers the programs of the first compile" programs again
    ~f:(fun (program, symbol) (program', symbol') ->
      phys_equal program program' && String.equal symbol symbol');
  let partial, jobs = compile t (prepare t (kernels @ [ ("batch_third", "third procedure") ])) in
  p "a partial hit compiles its misses as a part, although they are one group"
    (same_suffixes jobs [ ".part0" ]
    && List.equal Int.equal (List.hd_exn jobs).kernels [ 2 ]
    && not (String.is_substring (List.hd_exn jobs).source ~substring:"first procedure"));
  p "and reuses the rest"
    (phys_equal (fst partial.(0)) (fst programs.(0))
    && not (phys_equal (fst partial.(2)) (fst programs.(0))));
  p "its log header counts both"
    (String.equal (List.hd_exn jobs).log_header
       "/* kernel code cache: compiled 1 of 3 kernels, reused 2 */\n")

(* What the keys and the option groups are made of. *)
let () =
  let t = driver gpu in
  let kernels = [ ("keyed_a", "alpha text"); ("keyed_b", "beta text") ] in
  let run ?options ?extra_key_parts () =
    snd (compile ?options ?extra_key_parts t (prepare t kernels))
  in
  p "options that only join the keys are not in the job"
    (List.equal (List.equal String.equal) (List.map (run ()) ~f:(fun job -> job.options)) [ [] ]);
  p "other options compile afresh"
    (same_suffixes (run ~options:(Per_batch (fun () -> [ "other" ])) ()) [ "" ]);
  p "an extra key part compiles afresh"
    (same_suffixes (run ~extra_key_parts:(fun () -> [ "epoch=1" ]) ()) [ "" ]);
  p_empty "and the same one does not" ~over:kernels
    (run ~extra_key_parts:(fun () -> [ "epoch=1" ]) ());
  let of_source source =
    [ (if String.is_substring source ~substring:"alpha" then "with-alpha" else "plain") ]
  in
  let jobs = run ~options:(Of_source of_source) () in
  p "kernels whose standalone sources take different options compile apart"
    (same_suffixes jobs [ ".part0"; ".part1" ]
    && List.equal (List.equal String.equal)
         (List.map jobs ~f:(fun job -> job.options))
         [ [ "with-alpha" ]; [ "plain" ] ])

(* The compiles the cache does not apply to. *)
let () =
  let kernels = [ ("uncached_a", "a text"); ("uncached_b", "b text") ] in
  let locked_during t on =
    let locked = ref false in
    ignore
      (on (fun _ ->
           let lock = BC.compile_lock t in
           if Stdlib.Mutex.try_lock lock then Stdlib.Mutex.unlock lock else locked := true)
        : _ * _);
    !locked
  in
  let asked = ref 0 in
  let ask () =
    Int.incr asked;
    []
  in
  let uncached ?capacity ?cacheable conventions =
    let t = driver ?capacity conventions in
    let run on_call =
      compile ?cacheable ~options:(Per_batch ask) ~extra_key_parts:ask ~on_call t
        (prepare t kernels)
    in
    let locked = locked_during t run in
    (snd (run (fun _ -> ())), locked)
  in
  let jobs, locked = uncached ~capacity:0 gpu in
  p "a disabled cache compiles the whole batch every time" (same_suffixes jobs [ "" ]);
  p "under the compile lock where the conventions say so" locked;
  let _, locked = uncached ~capacity:0 { gpu with uncached_compile_locks = false } in
  p "and outside it where they do not" (not locked);
  let jobs, _ = uncached ~cacheable:(fun () -> false) gpu in
  p "a compile its backend calls not cacheable is one of these" (same_suffixes jobs [ "" ]);
  p "none of them asks for key material" (!asked = 0);
  let t = driver { gpu with uncached_compile_locks = false } in
  p "a cached compile holds the lock whatever the uncached rule"
    (locked_during t (fun on_call -> compile ~on_call t (prepare t kernels)))

let () =
  let name conventions kernels = (prepare (driver conventions) kernels).BC.artifact_name in
  let disjoint = [ ("alpha", "a"); ("beta", "b") ] in
  p "names without a common prefix take the conventions' name"
    (String.equal (name gpu disjoint) ""
    && String.equal (name { gpu with empty_prefix_name = "batch" } disjoint) "batch")

let () =
  let failing ?diagnose ?concurrent conventions exn =
    let t = driver conventions in
    raised (fun () ->
        compile ?diagnose ?concurrent
          ~on_call:(fun _ -> raise exn)
          t
          (prepare t [ ("fails_a", "a text"); ("fails_b", "b text") ]))
  in
  p "compiler failure crosses the driver without replacing its identity"
    (Option.exists (failing gpu injected) ~f:(phys_equal injected));
  let names_a = Failure "k.c:1:6: error: conflicting types for 'fails_a'" in
  let attributed = function Some (Utils.User_error _) -> true | _ -> false in
  p "a failure that names a routine is attributed to it" (attributed (failing gpu names_a));
  p "but at link it is the backend's to attribute"
    (Option.exists (failing { gpu with at_link = true } names_a) ~f:(phys_equal names_a));
  p "a diagnosis replaces the exception before attribution"
    (attributed
       (failing gpu injected ~diagnose:(fun _ exn ->
            if phys_equal exn injected then Some names_a else None)));
  let concurrent worker () : _ BC.concurrent =
    { split = { max_programs = 2; min_kernels = 1 }; worker; collect = (fun _ program -> program) }
  in
  p "a concurrent program's failure is attributed too"
    (attributed (failing gpu injected ~concurrent:(concurrent (fun _ () -> raise names_a))));
  let t = driver gpu in
  let workers = ref [] in
  let (programs, jobs), census =
    CC.with_census (fun () ->
        compile t
          (prepare t [ ("split_a", "a text"); ("split_b", "b text") ])
          ~concurrent:
            (concurrent (fun job ->
                 workers := !workers @ [ job ];
                 fun () -> ref 0)))
  in
  p "concurrent programs are parts, each kernel with its own"
    (same_suffixes jobs []
    && same_suffixes !workers [ ".part0"; ".part1" ]
    && not (phys_equal (fst programs.(0)) (fst programs.(1))));
  p "and are counted and timed" (census.kernels_compiled = 2 && Option.is_some census.device_s);
  let t = driver { gpu with at_link = true } in
  let _, census = CC.with_census (fun () -> compile t (prepare t [ ("linked", "linked text") ])) in
  p "a compile at link is counted and not timed"
    (census.kernels_compiled = 1 && Option.is_none census.device_s)

let () =
  let includes = "simdgroup_load(x);" in
  let r =
    Driver.render_batch ~names:[| "headed" |] Idx.Empty
      [| proc "text" |]
      ~includes ~builtins:[] ~conditional_includes:headers ()
  in
  let source = r.assemble [ 0 ] in
  p "an assembled source has its conditional includes, and takes none again"
    (String.is_prefix source ~prefix:"#include <metal_simdgroup_matrix>\n"
    && String.equal source (Cs.prepend_conditional_includes ~conditional_includes:headers source))

let () =
  let options = [ "--fast-math"; "--no-reassociate" ] in
  let enriched =
    try
      Cs.with_compiler_options ~compiler:"vendor" ~options
        ~enrich:(fun exn ~suffix ->
          match exn with Failure msg -> Some (Failure (msg ^ suffix)) | _ -> None)
        (fun () -> raise injected)
    with Failure msg -> msg
  in
  p "failure context appends the exact effective option vector"
    (String.equal enriched
       ("injected compiler failure\nvendor options: " ^ Ir.Compiler_options.render options))
