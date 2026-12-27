open Base

(* Per-chunk private tiles are one copy per chunk, so cap their combined footprint per Grid loop
   (declining just keeps the loop serial). Config [cc_grid_private_bytes_cap] (gh-ocannl-474); the
   default is [C_syntax.chunk_stack_locals_bytes], past which a chunk's tiles go to the heap rather
   than a worker's stack (gh-ocannl-1669), so it can be raised whatever the workers' stacks — for
   instance to let a grid-outermost packed GEMM privatize a whole B~ panel per chunk
   (gh-ocannl-475). Non-positive or unparsable values are refused with [Utils.Invalid_config_value]
   (gh-ocannl-2626) rather than silently falling back to the default. The cc backend's
   cache-identity tag and the renderer must share the same resolved cap (gh-ocannl-572). *)
let per_chunk_private_bytes_cap =
  lazy
    (match Utils.registered_int ~arg_name:"cc_grid_private_bytes_cap" with
    | n when n > 0 -> n
    | n ->
        raise
          (Utils.Invalid_config_value
             {
               key = "cc_grid_private_bytes_cap";
               value = Int.to_string n;
               expected = "a positive integer (bytes)";
             }))

(* Every pool-parallel CPU Grid launch must amortize one native fork/join: a launch whose estimated
   work ([C_syntax.grid_update_count]) is below this floor renders as a serial loop. Repeated inner
   launches pay that fork/join once per enclosing iteration (gh-ocannl-933); a top-level launch pays
   it once per routine call, which still dominates a small kernel -- [narrow_gebp_bench]'s
   [packmma_par] at n <= 32 ran 10x slower than its serial twin on rog's hybrid CPU
   (gh-ocannl-1564). A fixed IR-work floor keeps eligibility independent of the host pool width, so
   emitted code does not depend on the machine. This is a decline heuristic, not a prediction that
   every admitted loop will speed up. Config [cc_grid_min_updates]; 0 (or negative) admits every
   launch the safety rules admit, the fine-grained concurrency stress of
   [test/operations/cpu_parallel]. Read per compile, so a test can flip it between compiles. *)
let default_grid_min_updates =
  match Utils.registered_config_default "cc_grid_min_updates" with
  | Some (Utils.Integer, s) -> (
      match Int.of_string_opt s with
      | Some n -> n
      | None ->
          failwith
            "C_syntax: cc_grid_min_updates has a non-integer default in Utils.config_key_registry")
  | _ ->
      failwith "C_syntax: cc_grid_min_updates must have an Integer row in Utils.config_key_registry"

let grid_min_updates () = Int.max 0 (Utils.registered_int ~arg_name:"cc_grid_min_updates")

(* Explicit configuration parses for the CPU thread-pool Grid switches ([cc_parallel_grid],
   [cc_parallel_chunks]): owned here below [context] so [Cc_backend] and [Sketch_families] share one
   parse without [autotune] reaching [Context] (ahrefs/ocannl#852). *)
let parallel_grid_of_string = function
  | "dispatch" -> Some `Dispatch
  | "openmp" -> Some `Openmp
  | "none" | "false" -> Some `None
  | _ -> None

let explicit_parallel_grid () =
  Utils.registered_keyword ~arg_name:"cc_parallel_grid"
    ~expected:"auto, dispatch, openmp, none or false" ~parse:(function
    | "auto" -> Some None
    | other -> Option.map (parallel_grid_of_string other) ~f:Option.some)

let explicit_parallel_chunks () =
  match Utils.registered_int ~arg_name:"cc_parallel_chunks" with
  | n when n > 0 -> Some n
  | _ -> None
