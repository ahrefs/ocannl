(** {1 Tensor checkpoint persistence: save, load, and restore.}

    A checkpoint file is a 4-byte big-endian header length, an S-expression header of per-tensor
    metadata, then the binary payloads in little-endian native precision format, in the header's
    order.

    Payload offsets are relative to the first byte past the header, and are multiples of the
    header's declared [alignment] (gh-ocannl-467) -- as is that first byte itself, the header being
    space-padded to the boundary. So the offsets are absolute file alignments, which is what lets
    the payloads be mapped rather than copied (see {!load}).

    Every function reading a checkpoint ({!load}, {!restore}, {!metadata} and an appending {!save})
    refuses a damaged header -- a length the file cannot hold, text that does not parse or is no
    checkpoint header, invalid fields (a namespace {!Ir.Tnode.validate_namespace} refuses, say) --
    with a [Failure] whose message starts with [checkpoint <path>:]. {!load} and {!restore} name the
    file the same way when they refuse a readable one: their own refusals (listed with each) are
    [Failure]s, and a [Failure], [Invalid_argument] or {!Utils.User_error} raised while a payload is
    read or uploaded keeps its constructor, its message prefixed. *)

val max_header_bytes : int
(** The largest padded header length the 4-byte signed length prefix can encode ([2^31 - 1] on
    64-bit platforms). {!save} refuses any checkpoint whose padded header would exceed this limit
    before writing to disk. *)

val padded_header_length : alignment:int -> int -> int
(** [padded_header_length ~alignment len] is the padded header byte count written to the 4-byte
    length prefix for an unpadded header of [len] bytes at [alignment], so that [4 + padded_len] is
    a multiple of [alignment]. Raises [Invalid_argument] if [alignment < 1] or [len < 0], and
    [Failure] if the unpadded or padded length exceeds {!max_header_bytes}. *)

val node_key : Ir.Tnode.t -> string
(** A node's identity as a checkpoint matches it: its namespace and id, as [namespace:id].
    {!restore} finds a node's payload by it, and [Checkpoint] records its state set as these keys.
*)

exception Tensor_read_failed of { tensor : string; cause : exn }
(** Raised by {!save} when reading a node from its context failed with an exception carrying no
    message to prefix (a device's or driver's own, a worker's re-raised failure): [tensor] is the
    node's id ([Ir.Tnode.id]), [cause] the original exception, raised with its backtrace. Printed as
    [Persistence.save: cannot read tensor <tensor>: <cause>]. *)

val save :
  ctx:Context.t ->
  appending:bool ->
  ?alignment:int ->
  ?metadata:(string * string) list ->
  Ocannl_tensor.Tensor.tn_set ->
  string ->
  unit
(** [save ~ctx ~appending t_set path] writes tensor data to a checkpoint file.

    When [~appending:false], creates a fresh checkpoint (overwriting any existing file). When
    [~appending:true] and the file exists, replaces tensors with matching (namespace, id) pairs and
    keeps non-overlapping entries from the existing file.

    Each tensor's data is retrieved on demand from its device buffer in [ctx] via {!Context.to_host}
    (gh-ocannl-333). A node it cannot read -- absent from [ctx], [ctx] released, a refused or failed
    recompute, a device or driver failure during the transfer -- raises {!Context.to_host}'s own
    reason under the node's id, and nothing is written: a {!Utils.User_error} (a refusal) or a
    [Failure] (an internal error) keeps its constructor, its message prefixed with the id; any other
    exception is wrapped in {!Tensor_read_failed} with its cause, except the runtime's own
    ([Out_of_memory], [Stack_overflow], [Sys.Break]), which pass through.

    An appending save validates the existing file's header and every payload extent (as {!load}
    does) before it starts writing. When validation raises -- a corrupt or truncated header, any
    payload whose extent runs past the end of the file, even one this save would replace -- the save
    raises it, writes nothing, leaves the existing file untouched, and closes the file it opened.
    The payloads it keeps are then copied from the existing file into a staging file in chunks of at
    most 1 MiB while the new checkpoint streams, so the save's memory does not grow with what the
    checkpoint keeps (gh-ocannl-2761). A failure during that copy (an I/O error, say) comes after
    staging has begun: the partial staging file is removed, the exception propagates, and the
    existing file is left untouched and closed. On success the existing file is closed before the
    new one replaces it.

    The header's 4-byte length prefix is a signed 32-bit count; if the serialized header padded to
    [alignment] would exceed {!max_header_bytes} bytes, [save] raises [Failure] before writing
    anything or touching [path].

    The file is published through {!Utils.Atomic_file}: written to a staging sibling of [path] and
    renamed over it, so a failed save leaves the previous checkpoint intact and leaves no staging
    artifact, and -- because the rename replaces the directory entry rather than the inode --
    mappings taken by an earlier {!load} of the same path keep seeing the data they were mapped
    from. The staging name is unique per writer, so two processes checkpointing the same path do not
    stream into one file. A save also reclaims the staging files of THIS checkpoint left by an
    earlier save that was killed mid-stream — nothing else would, and an abandoned one is the size
    of the model.

    [?alignment] (default 32, GGUF's [general.alignment] default) is the boundary payload offsets
    are rounded up to. It buys SIMD-friendly data pointers; mapping works at any alignment.

    [?metadata] (default none) is a list of key-value pairs stored in the header, published in the
    same atomic write as the tensors and read back by {!metadata} (gh-ocannl-96). An appending save
    replaces the keys it names and keeps the file's others, as it does tensors. Raises
    [Invalid_argument] on a duplicate key. *)

val metadata : string -> (string * string) list
(** [metadata path] reads the key-value pairs a {!save} stored in the checkpoint's header, without
    reading any payload: empty for a checkpoint saved without them. *)

val load :
  ctx:Context.t ->
  ?prefix_namespace:string ->
  ?mmap:bool ->
  string ->
  Context.t * Ocannl_tensor.Tensor.tn_set
(** [load ~ctx ?prefix_namespace path] reads tensors from a checkpoint file, creates new tnodes,
    uploads their data into [ctx] via {!Context.from_host}, and returns the updated context together
    with the loaded set (gh-ocannl-333).

    [?mmap] overrides the [checkpoint_load_mmap] setting for this call: with mapping on (the
    default), a payload whose file bytes are already its host buffer's bytes is wrapped as a
    private, copy-on-write {!Unix.map_file} region instead of being decoded element by element into
    a fresh buffer (gh-ocannl-467). Two kinds of payload keep the decoding path: padded nodes, whose
    payload stores only the logical region and has to be scattered into the padded buffer, and
    payloads whose file offset is not a multiple of their element size, which a checkpoint written
    with a small [?alignment] can produce. The mapping outlives the call, so the values are the same
    either way but the pages are read from the file lazily. Which path each payload took is counted
    in {!Ir.Ndarray.ingestion_counts}, the one place that observes it for every reader.

    A later {!save} over the same path is safe while those mappings are live, on every platform
    (gh-ocannl-588): the rename succeeds and the mappings keep reading the file they were taken
    from, which is why this is no longer conditional on the host being POSIX.

    Raises if any loaded tensor's (namespace, id) pair clashes with an existing tnode in the
    registry. After loading, bumps the session ID floor so that subsequently created tensors get IDs
    strictly above any loaded ID that landed in the ambient namespace.

    A load refused before its uploads registers no tensor, so a good file with the same ids can be
    loaded next (gh-ocannl-3217): the header, the clashes and every payload are checked or read
    first. An upload that fails comes after that. It returns no context, and leaves all the file's
    tensors registered until they are collected, which nothing bounds: until then, loading the same
    ids again is refused as a clash, unless under another [?prefix_namespace].

    [?prefix_namespace] (gh-ocannl-372) rewrites each loaded tensor's namespace to
    [prefix ^ "__" ^ file_namespace], preserving the file's internal namespace structure and the
    session ids (so [Embed_self_id] values are invariant under prefixing). The prefix must match
    [A-Za-z_][A-Za-z0-9_]*; [None] and [Some ""] keep the file namespaces as-is. Pre-namespace
    checkpoints that recorded the namespace as [""] are read as the default namespace [ocannl]. *)

val restore :
  ctx:Context.t ->
  ?mmap:bool ->
  ?check_metadata:((string * string) list -> unit) ->
  Ocannl_tensor.Tensor.tn_set ->
  string ->
  Context.t
(** [restore ~ctx t_set path] updates existing tensor device buffers from a checkpoint file,
    returning the updated context.

    For each tnode in [t_set], finds its data in the file by (namespace, id) — file entries with the
    legacy [""] namespace match the default namespace — reads it into a temporary host buffer (or
    maps it, see {!load}'s [?mmap]), and uploads it into the node's device buffer in [ctx] via
    {!Context.from_host} (gh-ocannl-333).

    [?check_metadata] is called with the header's {!save} metadata before any tensor is read or
    uploaded, from the same open file as the payloads, so a concurrent save over [path] cannot pair
    one checkpoint's metadata with another's tensors; an exception it raises aborts the restore with
    [ctx] untouched. Given, it is called even for an empty [t_set].

    Raises if:
    - A tensor in [t_set] is missing from the file
    - Precision, dimensions or padding don't match between live tensor and file *)
