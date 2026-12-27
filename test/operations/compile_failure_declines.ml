(* ahrefs/ocannl#1387: generated code that the backend's compiler rejects is a typed decline of that
   kernel on every backend — [Backend_rejected] at stage ["compiler"], a [Compiler_bug] that wrote
   nothing — and not an untyped exception. Under [User_schedule] provenance (the isolated per-kernel
   instrument's: [Bench_harness.compile_shipped_kernel]) an untyped compile failure is classified
   [Fatal], so before the fix one kernel hiprtc or Metal refused ended the whole per-kernel table
   partway, while cc (a typed [Cause_at] at the compiler call) and CUDA (its [classify_failure]
   recognizing [NVRTC_ERROR_COMPILATION]) declined just that kernel.

   The rejected code is a staged statement naming an identifier nothing declares, which no C-family
   compiler accepts; the rest of the kernel is ordinary.

   The second leg is the boundary: a header the compiler cannot open arrives under the same status
   (nvrtc's and hiprtc's [*_ERROR_COMPILATION], a non-zero cc exit, a Metal [program_source]
   diagnostic) but is the toolchain's fault and fails every kernel alike, so it must stay an untyped
   failure — [Fatal] under the tests' strict classification — rather than one more decline.

   ahrefs/ocannl#3027: a refusal a transform returns is the failure that raising it would have been,
   whatever its cause, entry and provenance. *)

open Base
open Ocannl.Operation.DSL_modules
open Verdict.Claims
module Outcome = Ir.Schedule_outcome

let backend_name = String.lowercase (Utils.get_global_arg ~arg_name:"backend" ~default:"")

let describe = function
  | Ok _ -> "compiled"
  | Error (Outcome.Classified { phase; cause; execution_effect }) ->
      Printf.sprintf "classified at %s, %s, %s"
        (Sexp.to_string_hum (Outcome.sexp_of_phase phase))
        (Sexp.to_string_hum (Outcome.sexp_of_rejection_key (Outcome.key_of_cause cause)))
        (Sexp.to_string_hum (Outcome.sexp_of_execution_effect execution_effect))
  | Error (Outcome.Fatal { exn; _ }) -> "FATAL " ^ String.prefix (Exn.to_string exn) 400

(* A kernel writing [cfd_out] whose only statement is [staged]; [id] keeps the two legs' nodes and
   routine names apart. *)
let compile_staged ~id ~name staged =
  let tn = (Ll_test.node_factory ~first_id:id ~dims:[| 1 |] ()) "cfd_out" in
  let cell = [| Ll_test.fixed 0 |] in
  let o =
    Ll_test.optimize_scoped ~requests:(Ll_test.stored tn) ~materialized:[ tn ] ~name
      ~raw:(Ll_test.set tn cell (Ir.Low_level.Constant 1.0))
      (Ir.Low_level.Staged_compilation (fun () -> staged))
  in
  let outcome =
    Result.bind
      (Context.compile_lowered_outcome
         ~lowered_transform:(fun x -> Ok (Ir.Low_level.Scheduled.whole x))
         ~provenance:Outcome.User_schedule (Lazy.force Ll_test.base_ctx)
         (Context.lowering_as_written ~name o))
      ~f:(Context.link_outcome ~provenance:Outcome.User_schedule)
  in
  Stdio.eprintf "%s: %s (not part of the golden)\n%!" name (describe outcome);
  outcome

let () =
  Stdio.eprintf "backend: %s (not part of the golden)\n%!" backend_name;
  let rejected =
    compile_staged ~id:13870 ~name:"cfd_rejected"
      (* The node spelled as the dialect emits it (gh-ocannl-1338), so the one undeclared name is
         the one meant. *)
      (PPrint.string
         ((Context.backend_facts_of_name backend_name).node_ident_prefix
        ^ "cfd_out[0] = ocannl_gh1387_undeclared_identifier;"))
  in
  p
    "a compiler-rejected kernel is a typed decline: the backend's own compiler stage, a codegen \
     bug, no device writes"
    (match rejected with
    | Error
        (Outcome.Classified
           {
             cause =
               Outcome.Backend_rejected { stage = "compiler"; severity = Outcome.Compiler_bug; _ };
             execution_effect = Outcome.No_device_writes;
             _;
           }) ->
        true
    | Ok _ | Error _ -> false);
  let missing_header =
    compile_staged ~id:13880 ~name:"cfd_missing_header"
      PPrint.(hardline ^^ string "#include \"ocannl_gh1387_absent_header.h\"" ^^ hardline)
  in
  p "a header the compiler cannot open is not a decline: it propagates untyped, as Fatal"
    (match missing_header with Error (Outcome.Fatal _) -> true | Ok _ | Error _ -> false)

(* {1 A returned refusal against the same cause raised} *)

let refusals =
  Outcome.
    [
      Illegal_schedule { check = "cfd"; detail = "illegal" };
      Unsupported { feature = "cfd"; detail = "unsupported" };
      Resource_exceeded
        { resource = Workgroup_memory; requested = 2; limit = Some 1; detail = "exceeded" };
      (* Uncontainable at [Backend_link], an ordinary decline at [Transform]. *)
      Backend_rejected
        { backend = "cfd"; stage = dlopen_stage; severity = Environment; detail = "rejected" };
      Not_dispatched { origin = "cfd"; detail = "not dispatched" };
    ]

let equal_failure a b =
  match (a, b) with
  | Error (Outcome.Classified a), Error (Outcome.Classified b) -> Outcome.equal_classified_cause a b
  | Error (Outcome.Fatal a), Error (Outcome.Fatal b) ->
      String.equal (Exn.to_string a.exn) (Exn.to_string b.exn)
      && Outcome.equal_phase a.phase b.phase
      && Option.equal String.equal a.candidate b.candidate
      && Option.equal Poly.equal a.cause b.cause
  | _ -> false

let () =
  let ctx = Lazy.force Ll_test.base_ctx in
  let program =
    let x = TDSL.ndarray [| 1.; 2. |] ~label:[ "cfd_x" ] ~output_dims:[ 2 ] () in
    Ocannl.Train.forward TDSL.O.(x + x)
  in
  let empty = Ir.Indexing.Empty in
  let entries =
    [
      ( "compile_outcome",
        fun ~provenance lowered_transform ->
          Context.compile_outcome ~name:"cfd_refused" ~lowered_transform ~provenance ~candidate:"c"
            ctx program empty
          |> Result.map ~f:ignore );
      ( "compile_lowered_outcome",
        fun ~provenance lowered_transform ->
          Context.compile_lowered_outcome ~lowered_transform ~provenance ~candidate:"c" ctx
            (Context.lower ~name:"cfd_refused" ctx program empty)
          |> Result.map ~f:ignore );
    ]
  in
  List.iter
    (List.cartesian_product entries Outcome.[ Candidate; Cache_replay; User_schedule ])
    ~f:(fun ((entry, compile), provenance) ->
      List.iter refusals ~f:(fun cause ->
          let label =
            Printf.sprintf "%s, %s, %s" entry
              (Sexp.to_string (Outcome.sexp_of_provenance provenance))
              (Sexp.to_string (Outcome.sexp_of_rejection_key (Outcome.key_of_cause cause)))
          in
          let calls = ref 0 and compiles = Context.backend_compiles () in
          let returned =
            compile ~provenance (fun _ ->
                Int.incr calls;
                Error cause)
          in
          claimf "%s: a refused transform runs once and nothing is compiled" label
            (!calls = 1 && Context.backend_compiles () = compiles);
          claimf "%s: the refusal is a decline at Transform that wrote nothing" label
            (equal_failure returned
               (Error
                  (Outcome.Classified
                     { phase = Transform; cause; execution_effect = No_device_writes })));
          claimf "%s: the refusal raised is the same failure" label
            (equal_failure returned
               (compile ~provenance (fun _ -> raise (Outcome.Cause_at (Outcome.Transform, cause)))))));
  (* The entries only return refusals at [Transform], where every cause is containable. *)
  let judge protect = protect ~classify_backend:(fun _ _ -> None) ~provenance:Outcome.Candidate in
  let phase = Outcome.Backend_link in
  List.iter refusals ~f:(fun cause ->
      let returned =
        judge (Outcome.protect_result ?strict:None) ~phase ?candidate:(Some "c") (fun () ->
            Error cause)
      in
      claimf "at Backend_link, %s is as fatal returned as raised"
        (Sexp.to_string (Outcome.sexp_of_rejection_key (Outcome.key_of_cause cause)))
        (equal_failure returned
           (judge (Outcome.protect ?strict:None) ~phase ?candidate:(Some "c") (fun () ->
                raise (Outcome.Cause_at (phase, cause))))
        && Bool.equal
             (Outcome.uncontainable phase cause)
             (match returned with Error (Fatal _) -> true | _ -> false)))
