(** N-dimensional arrays: a precision-handling wrapper for [Bigarray.Genarray] and its utilities. *)

open Base

(** {2 *** Handling of precisions ***} *)

type ('ocaml, 'elt_t) bigarray = ('ocaml, 'elt_t, Bigarray.c_layout) Bigarray.Genarray.t
type byte_nd = (char, Ops.uint8_elt) bigarray
type uint16_nd = (int, Ops.uint16_elt) bigarray
type int32_nd = (int32, Ops.int32_elt) bigarray
type uint32_nd = (int32, Ops.int32_elt) bigarray
type int64_nd = (int64, Ops.int64_elt) bigarray
type uint64_nd = (int64, Ops.int64_elt) bigarray
type uint4x32_nd = (Stdlib.Complex.t, Bigarray.complex64_elt) bigarray
type half_nd = (float, Ops.float16_elt) bigarray
type bfloat16_nd = (int, Ops.uint16_elt) bigarray
type fp8_nd = (char, Ops.uint8_elt) bigarray
type single_nd = (float, Ops.float32_elt) bigarray
type double_nd = (float, Ops.float64_elt) bigarray

type t =
  | Byte_nd of byte_nd
  | Uint16_nd of uint16_nd
  | Int32_nd of int32_nd
  | Uint32_nd of uint32_nd
  | Int64_nd of int64_nd
  | Uint64_nd of uint64_nd
  | Uint4x32_nd of uint4x32_nd
  | Half_nd of half_nd
  | Bfloat16_nd of bfloat16_nd
  | Fp8_nd of fp8_nd
  | Single_nd of single_nd
  | Double_nd of double_nd
[@@deriving sexp_of]

val as_array : ('ocaml, 'elt_t) Ops.precision -> ('ocaml, 'elt_t) bigarray -> t
val precision_string : t -> string
val get_prec : t -> Ops.prec

type 'r apply_with_prec = {
  f : 'ocaml 'elt_t. ('ocaml, 'elt_t) Ops.precision -> ('ocaml, 'elt_t) bigarray -> 'r;
}

val apply_with_prec : 'r apply_with_prec -> t -> 'r

(** {2 *** Initialization ***} *)

exception Unrepresentable_integer_value of { prec : Ops.prec; value : float }

(** {2 *** Accessing ***} *)

type 'r apply_as_bigarray = { f : 'ocaml 'elt_t. ('ocaml, 'elt_t) bigarray -> 'r }

val apply : 'r apply_as_bigarray -> t -> 'r

type 'r apply2_as_bigarray = {
  f2 : 'ocaml 'elt_t. ('ocaml, 'elt_t) bigarray -> ('ocaml, 'elt_t) bigarray -> 'r;
}

val apply2 : 'r apply2_as_bigarray -> t -> t -> 'r
val dims : t -> int array
val get_fatptr_not_managed : t -> ('a option, unit Ctypes_static.typ) Ctypes_ptr.Fat.t
val set_from_float : ?padding:Ops.axis_padding array -> t -> int array -> float -> unit

val iter_interior_runs :
  ?padding:Ops.axis_padding array -> int array -> f:(int -> int -> unit) -> unit
(** [iter_interior_runs ?padding dims ~f] calls [f lo hi] on each maximal contiguous run [\[lo, hi)]
    of row-major linear indices of a [dims]-shaped buffer that lies inside [padding]'s margins, in
    row-major order. A run is the interior of the last padded axis together with every unpadded axis
    after it; without margins there is one run, the whole buffer. Axes past the end of [padding] are
    unpadded. It allocates nothing per run or per cell (gh-ocannl-1218): an [Array1.sub] view per
    run would cost about 7 heap words each, which for a short innermost run is proportional to the
    cell count again -- so its callers write through one flat view ({!Bigarray.reshape_1}) cell by
    cell. *)

val fill_from_float : ?padding:Ops.axis_padding array -> t -> float -> unit
(** [fill_from_float ?padding arr v] sets every cell of [arr] to [v]; with [~padding], only the
    cells inside the margins, which keep their contents. *)

val fold_bigarray :
  ?padding:Ops.axis_padding array ->
  ('ocaml, 'elt_t) bigarray ->
  init:'acc ->
  f:('acc -> int array -> 'ocaml -> 'acc) ->
  'acc
(** [fold_bigarray ?padding arr ~init ~f] folds [f] over the cells of [arr] inside [padding]'s
    margins, in row-major order. [f] gets the cell's before-padding index in an array the fold
    reuses for every cell: copy it to keep it. The fold itself allocates nothing per cell
    (gh-ocannl-1333) -- the padded index is updated in place beside the unpadded one -- but
    [Bigarray.Genarray.get] on a kind not known here boxes a float, [int32] or [int64] cell, and so
    does [f] for whatever it takes or returns boxed. *)

val fold_as_float :
  ?padding:Ops.axis_padding array ->
  init:'acc ->
  f:('acc -> int array -> float -> 'acc) ->
  t ->
  'acc

val size_in_bytes : t -> int
val get_as_float : ?padding:Ops.axis_padding array -> t -> int array -> float

val retrieve_2d_points :
  ?from_axis:int ->
  ?padding:Ops.axis_padding array ->
  xdim:int ->
  ydim:int ->
  t ->
  (float * float) array

val retrieve_1d_points :
  ?from_axis:int -> ?padding:Ops.axis_padding array -> xdim:int -> t -> float array

val retrieve_flat_values : ?padding:Ops.axis_padding array -> t -> float array
(** [retrieve_flat_values ?padding arr] returns the values of the cells of [arr] inside [padding]'s
    margins, in row-major order, through the same conversions as {!get_as_float}; a rank-0 [arr]
    gives its one cell. This is the host reader behind [Context.get_values].

    It allocates its result and a constant number of heap words more, whatever the cell count
    (gh-ocannl-1333): runs come from {!iter_interior_runs} and cells from a kind-specialized flat
    reader. *)

val set_flat_values : ?padding:Ops.axis_padding array -> ?cycle:bool -> t -> float array -> unit
(** [set_flat_values ?padding ?cycle arr values] writes [values] into the cells of [arr] inside
    [padding]'s margins, in row-major order, through the same conversions as {!set_from_float}; the
    margins keep their contents. Cells past the end of [values] keep theirs too, and surplus values
    are ignored -- unless [~cycle:true], where the values repeat from the start to cover every
    interior cell ([Constant_fill]'s semantics; an empty [values] then writes nothing). A rank-0
    [arr] takes [values.(0)].

    It allocates a constant number of heap words whatever the cell count (gh-ocannl-1258): runs come
    from {!iter_interior_runs}, and cells go through a kind-specialized flat writer segment by
    segment. *)

val to_native : t -> nativeint

val equal : t -> t -> bool
(** Pointer identity on the underlying bigarray address ({!to_native}); for value comparison, see
    {!payloads_equal}. *)

val copy_with_padding : source:t -> target:t -> padding:Ops.axis_padding array -> unit
(** Copies the whole of [source] onto the parts of [target] skipping over padding margins --
    requires that source dimensions + padding = target dimensions. *)

(** {2 *** Creating ***} *)

val create_array :
  debug:string -> Ops.prec -> dims:int array -> padding:(Ops.axis_padding array * float) option -> t
(** Allocates a host ndarray of precision [prec] and padded [dims] (filling padding margins if
    provided), tracking its byte size in {!get_used_memory}. Raises {!Utils.User_error} naming
    [debug] before allocating or updating {!get_used_memory} if any extent is negative or the
    element count or byte size overflows [int]. *)

val map_file_array :
  ?shared:bool -> Ops.prec -> dims:int array -> byte_offset:int -> Unix.file_descr -> t
(** [map_file_array ?shared prec ~dims ~byte_offset fd] wraps the [dims]-shaped region of the file
    [fd] starting at [byte_offset] as an ndarray of precision [prec], via {!Unix.map_file}
    (gh-ocannl-467).

    The returned array {e owns} its mapping: the runtime unmaps it when the array is collected, and
    the mapping stays valid after [fd] is closed. [byte_offset] need not be page aligned -- the
    runtime maps from the enclosing page (on Windows, allocation-granularity) boundary and offsets
    the data pointer accordingly.

    With [~shared:false] (the default) the mapping is copy-on-write: writes to the array stay
    private to the process and never reach the file.

    A mapped array is read with the {e host's} byte order, whereas the payloads written by
    {!write_payload_to_channel} are little-endian, so the caller is responsible for checking
    {!Stdlib.Sys.big_endian} before mapping a payload. The mapping is not counted in
    {!get_used_memory}: its pages are file-backed, not heap. *)

val reshape : t -> int array -> t
(** [reshape nd dims] reshapes [nd] to [dims] (see {!Bigarray.reshape}). The view shares [nd]'s
    data, so it keeps [nd] itself alive: [nd] is the wrapper carrying the {!get_used_memory}
    finalizer, and collecting it while a view still holds the bytes would end their accounting
    early. *)

val host_chunk_cells : int
(** Number of cells {!init_array} and {!convert} carry through their float buffer at a time: big
    enough that the per-chunk work vanishes, small enough that the buffer is no copy of the array.
*)

val init_array :
  debug:string ->
  Ops.prec ->
  dims:int array ->
  padding:(Ops.axis_padding array * float) option ->
  f:(int array -> float) ->
  t
(** Initializes an array using a function from indices to values. Note: [dims] must include padding
    if padding is specified, but the callback [f] indices operate in the before-padding space. [f]
    is called once per interior cell, in row-major order, and is handed the same index array every
    time: copy it to keep it.

    Values pass through a fixed-size float buffer of {!host_chunk_cells} elements, so beyond what
    [f] allocates -- a float it computes comes back boxed -- the initialization allocates a constant
    number of heap words (gh-ocannl-1333). *)

val convert : Ops.prec -> t -> t
(** [convert prec src] is a fresh ndarray of precision [prec] with [src]'s dimensions and values
    (converted through float); [src] itself when the precision already matches. Padding is not
    carried — the source's raw dims are used as-is. Load-time conversion for data-backed tensors
    (gh-ocannl-492): the inference-side counterpart of the training recipe's cast twins.

    The values go through a fixed-size float buffer of {!host_chunk_cells} elements, so the
    conversion allocates a constant number of heap words whatever the cell count (gh-ocannl-1333), a
    [uint4x32] side's per-cell record aside. *)

val get_used_memory : unit -> int
(** Bytes currently held by live host arrays created through {!create_array} (and therefore
    {!init_array}, which delegates to it). A {e live gauge}, not a cumulative total: the allocation
    adds and the array's finalizer subtracts, so the count returns to its earlier value once the
    arrays are collected. Since finalizers only run at collection time, a reading right after
    dropping the arrays can still include them -- force a {!Stdlib.Gc.full_major} first. A
    {!reshape} view is not counted on its own but keeps its source's bytes counted, since it shares
    them; a {!map_file_array} mapping is not counted at all. The backends' own device-side counters
    are separate (see [Context.get_used_memory]). *)

(** {2 *** Printing ***} *)

val int_dims_to_string :
  ?with_axis_numbers:bool -> ?padding:Ops.axis_padding array -> int array -> string
(** Dimensions to string, ["x"]-separated, e.g. 1x2x3 for batch dims 1, input dims 3, output dims 2.
    Outputs ["-"] for empty dimensions. *)

val concise_float : prec:int -> float -> string

val render_array :
  ?brief:bool ->
  ?prefix:string ->
  ?entries_per_axis:int ->
  ?labels:string array ->
  indices:int array ->
  t ->
  PrintBox.t
(** [render_array ?brief ?prefix ?entries_per_axis ?labels ~indices arr] prints 0-based [indices]
    entries out of [arr], where a number between [-5] and [-1] in an axis means to print out the
    axis, and a non-negative number means to print out only the indexed dimension of the axis.
    Prints up to [entries_per_axis] or [entries_per_axis+1] entries per axis, possibly with ellipsis
    in the middle. [labels] provides the axis labels for all axes (use [""] or ["_"] for no label).
    The last label corresponds to axis [-1] etc. The printed out axes are arranged as:
    - [-1]: a horizontal segment in an inner rectangle (i.e. column numbers of the inner rectangle),
    - [-2]: a sequence of segments in a line of text (i.e. column numbers of an outer rectangle),
    - [-3]: a vertical segment in an inner rectangle (i.e. row numbers of the inner rectangle),
    - [-4]: a vertical sequence of segments (i.e. column numbers of an outer rectangle),
    - [-5]: a sequence of screens of text (i.e. stack numbers of outer rectangles). *)

val to_doc :
  ?prefix:string ->
  ?entries_per_axis:int ->
  ?labels:string array ->
  indices:int array ->
  t ->
  PPrint.document

val to_doc_inline :
  num_batch_axes:int ->
  num_output_axes:int ->
  num_input_axes:int ->
  ?axes_spec:string ->
  t ->
  PPrint.document
(** Prints the whole array in an inline syntax. *)

(** {2 *** Binary payload I/O for persistence ***} *)

val write_payload_to_channel : ?padding:Ops.axis_padding array -> t -> Stdlib.out_channel -> int
(** Write the logical (unpadded) payload of an ndarray to a channel in native binary format
    (little-endian). Returns the number of bytes written. *)

val read_payload_from_channel :
  ?padding:Ops.axis_padding array -> t -> Stdlib.in_channel -> int -> unit
(** Read native binary data from a channel into an ndarray, populating only the logical (unpadded)
    region. *)

(** {2 *** Payload ingestion: mapped or decoded ***} *)

(** Which path {!ingest_payload} took for one payload. The two produce equal values by construction,
    so this -- and the running {!ingestion_counts} -- is the only way to observe which one ran. *)
type ingestion = Mapped | Decoded

val ingestion_counts : unit -> int * int
(** [(mapped, decoded)] payload counts since the start of the process: how many payloads
    {!ingest_payload} wrapped as file mappings, and how many it decoded into fresh host buffers. One
    pair for every reader that ingests through {!ingest_payload} -- checkpoints and safetensors
    alike -- so a caller interested in a single file's split reads it before and after that file's
    payloads. For tests, and for diagnosing a load that decodes more than expected. *)

val ingest_payload :
  ?padding:Ops.axis_padding array * float ->
  ?mmap:bool ->
  debug:string ->
  Ops.prec ->
  dims:int array ->
  byte_offset:int ->
  nbytes:int ->
  Stdlib.in_channel ->
  t * ingestion
(** [ingest_payload ?padding ?mmap ~debug prec ~dims ~byte_offset ~nbytes ic] ingests one payload of
    a little-endian binary file: the [dims]-shaped, [prec]-typed region of [nbytes] bytes at
    [byte_offset] of [ic], as a mapping of the file where that is byte-equivalent (gh-ocannl-467,
    gh-ocannl-587) and otherwise as a fresh host buffer decoded from the channel. Returns the array
    and which of the two ran; both are counted in {!ingestion_counts}.

    A mapping is byte-equivalent when the file's bytes {e are} the buffer's bytes. Three of the four
    conditions are the caller's format speaking through the arguments: [?padding] means the payload
    holds only the logical region, which {!read_payload_from_channel} has to scatter into the padded
    buffer; an empty [dims] has no mapping to take; and [nbytes] must be exactly the buffer, which
    also rejects a header claiming a byte length its dimensions and precision do not add up to. The
    fourth covers the conditions the mapping itself imposes -- host byte order (little-endian),
    non-emptiness, and element alignment of [byte_offset], which no format guarantees for free: a
    packed layout puts a wide payload at an odd offset as soon as a narrow one precedes it.
    [?mmap:false] declines mapping outright, for a caller that offers the choice.

    The mapping is taken from the descriptor behind [ic] -- the channel the caller read the file's
    header through -- and NOT from a fresh open of its path: a concurrent atomic save would put a
    different inode at that name, and the offsets, extents and precisions being mapped describe the
    file this read started on. The mapping outlives the descriptor, and the directory entry, so
    nothing here depends on the file staying put; it is the returned array that owns it, and the
    caller's remaining duty is to keep whatever holds [ic] alive across this call. *)

val payloads_equal : ?padding:Ops.axis_padding array -> t -> t -> bool
(** Byte-for-byte comparison of logical payloads of two ndarrays. Both must have the same precision
    and logical dimensions. *)
