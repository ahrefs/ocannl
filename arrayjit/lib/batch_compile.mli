(** The cached compile of a rendered batch, shared by every backend (ahrefs/ocannl#2666, row H4).

    A batch compiles only the kernels no earlier compile in the process produced
    ({!Kernel_code_cache}) and reuses the rest. This module owns what surrounds the vendor compiler:
    the artifacts' name, the source artifacts, whether the cache applies, the keys, the parts a
    partial compile is written as, the compile census and the attribution of failures. The lookup
    itself is {!Kernel_code_cache.resolve}'s. A backend supplies its compiler and one
    {!type-conventions} record.

    There are two stages because Metal renders when it compiles and calls its compiler when it
    links: {!prepare}, then {!compile}.

    {b Boundary.} The backends differ in the ways {!type-conventions} lists, and this module keeps
    each difference rather than choosing among them. *)

(** What is removed, with debug files on, before a compile writes its own artifacts. A part is a
    file named [<name>.part<k>] or [<name>.part<k>.tu<j>] and an extension, a spelling no routine
    name takes.

    Nothing is removed while another process that writes to the directory is running
    ({!Utils.remove_build_files}, which says where that cannot be told): the files are named for the
    routine alone and may be that process's. They then stay until a compile of the name that finds
    no such process. cc's owner-named source copies and libraries are never removed.

    {b Boundary.} Writes are not coordinated: processes that compile one name in one directory
    overwrite each other's files, which can then show a mixture of the two. *)
type stale_artifacts =
  | Stale_parts_cleared  (** The source parts of an earlier compile of the name (cc, Metal). *)
  | Stale_outputs_cleared of { code : string; log : string }
      (** The parts' sources, compiled code and compiler's logs, and the compiled code and log of
          the whole, by extension (CUDA, HIP). A compile whose kernels all hit then writes the log's
          header alone, having no compiler call to write it. *)

type conventions = {
  facts : Backend_intf.backend_facts;  (** Whose [source_extension] the sources take. *)
  compiler_writes_sources : bool;
      (** The compiler callback writes the sources it is given; the routine's full source is then
          written once a cached compile succeeded. Otherwise {!compile} writes the full source first
          and each part before it is compiled. *)
  uncached_compile_locks : bool;
      (** Whether a compile the cache does not apply to takes the compile lock. *)
  stale_artifacts : stale_artifacts;
  at_link : bool;
      (** The compiler runs inside a link (Metal). Its time is then the link's, not [device_s]
          ({!Compile_cost}), and it attributes its own failures: its exception can quote the whole
          source, where every routine's declaration appears. *)
}

type 'p t
(** One backend's kernel code cache, holding its compiled programs ['p], with the lock its compiles
    take. The lock is held from the lookup of a batch's misses to their publication, so two domains
    compiling the same kernels compile them once. With debug files on, a compile whose kernels all
    hit takes it too, to remove what an earlier compile left; with them off it takes no lock. *)

val create : conventions -> capacity_bytes:(unit -> int) -> 'p t
(** [capacity_bytes] as for {!Kernel_code_cache.create}. *)

val stats : 'p t -> Kernel_code_cache.stats

val compile_lock : 'p t -> Stdlib.Mutex.t
(** Exposed for tests. *)

type 'kparams batch = {
  artifact_name : string;  (** The name every artifact of the batch is written under. *)
  full_source : string;  (** Every kernel, in batch order. *)
  symbols : string array;  (** Each kernel's emitted name. *)
  rendered : 'kparams C_syntax.rendered_batch;
}
[@@deriving sexp_of]
(** A rendered batch, not yet compiled. *)

val prepare : batch:bool -> render:(unit -> 'kparams C_syntax.rendered_batch) -> 'kparams batch
(** Renders and counts the kernels as rendered. The artifact name is the kernels' common prefix
    without its outer underscores, or ["batch"] where that leaves nothing (ahrefs/ocannl#2638): two
    such batches of one process write the same files. Unless [batch], it is the only kernel's name.
    The compile is marked as going through a kernel code cache whether or not the cache is enabled:
    a test gated on that mark must then see reuse fail. *)

type job = {
  suffix : string;
      (** [""] for the routine's own full source, [".part<k>"] for any other set of kernels. *)
  kernels : int list;
  source : string;
  source_path : string option;  (** Where {!compile} wrote [source], if it did. *)
  options : string list;  (** The {!Of_source} options; [[]] under {!Per_batch}. *)
  log_header : string;
      (** How many of the batch's kernels were compiled and how many reused, as a C comment line. *)
}
(** One call of the vendor compiler. *)

type options =
  | Per_batch of (unit -> string list)
      (** The same for every kernel, applied by the compiler callback itself: here they only join
          the keys, and they are not asked for when the cache does not apply. *)
  | Of_source of (string -> string list)
      (** What a source compiles under. A kernel is keyed on the options of its standalone source,
          and kernels with different options compile as separate programs. *)

type ('c, 'w) concurrent = {
  split : Kernel_code_cache.split;
  worker : job -> unit -> 'w;
      (** [worker job] runs on the calling domain; the function it answers runs on a domain of its
          own, under the restrictions of {!Kernel_code_cache.concurrent}. *)
  collect : job -> 'w -> 'c;  (** Back on the calling domain, in batch order. *)
}
(** How to compile several programs at once ({!Kernel_code_cache.concurrent}). *)

val compile :
  'p t ->
  'kparams batch ->
  ?cacheable:(unit -> bool) ->
  options:options ->
  ?extra_key_parts:(unit -> string list) ->
  ?diagnose:(job -> exn -> exn option) ->
  ?concurrent:(unit -> ('c, 'w) concurrent) ->
  start:(job -> unit -> 'c) ->
  program_of:(job -> 'c -> 'p * int) ->
  unit ->
  ('p * string) array
(** Each kernel's program and the symbol to look it up by, which a reused kernel may have taken from
    another name.

    The cache applies when it has a capacity, nothing is compiled for a device debugger (whose debug
    info would name a source file a later compile rewrites) and [cacheable ()] holds. Where it does
    not, the batch compiles as one program of all its kernels. A key is the kernel's options, its
    [key_text] and [extra_key_parts ()], read once per batch after the options.

    [start job] prepares a compiler call; the function it answers is the call itself, which is timed
    and has its failure attributed (but see [at_link]). [program_of] makes the program out of its
    result, with its weight in the cache.

    [diagnose] may replace a compiler's exception before it is attributed to a routine's name; it is
    not asked about [concurrent] programs. [concurrent] is asked for only when the cache applies. *)
