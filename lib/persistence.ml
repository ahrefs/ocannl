open Base
module Tn = Ir.Tnode
module Nd = Ir.Ndarray
module Ops = Ir.Ops

(** {1 Checkpoint file format for tensor persistence} *)

type tensor_meta = {
  id : int;
  namespace : string;
      (** The tnode's namespace (gh-ocannl-372). The empty string is a legacy encoding of
          {!Ir.Tnode.default_namespace}, produced by pre-namespace checkpoints. *)
  label : Tn.Label.t;
  prec : Ops.prec;
  dims : int array;  (** Padded (buffer) dimensions. *)
  padding : (Ops.axis_padding array * float) option;
  offset : int;  (** Byte offset in the data section. *)
  byte_length : int;  (** Bytes in the data section for this tensor. *)
}
(** Metadata for a single tensor in a checkpoint file. *)

type checkpoint_header = {
  version : int;  (** Currently 1. *)
  alignment : int;
      (** The boundary every payload offset is a multiple of, counted from the start of the file
          (gh-ocannl-467): the data section itself starts on such a boundary, and the offsets are
          relative to it. Files written before the field existed are read as [alignment = 1], i.e.
          payloads packed back to back. Compare GGUF's [general.alignment]. *)
  tensors : tensor_meta list;
  metadata : (string * string) list;
      (** Free-form key-value pairs riding with the tensors (gh-ocannl-96): what {!Checkpoint} keeps
          of a training run's host-side progress, so that it is published in the same atomic write
          as the state it describes. Written only when non-empty, so a checkpoint without metadata
          is byte-identical to one written before the field existed; readers predating it ignore the
          field. *)
}

(** {2 S-expression serialization for checkpoint types} *)

(* Manual sexp conversion for tensor_meta since Ops.prec uses manual sexp *)
let sexp_of_tensor_meta m =
  Sexp.List
    [
      Sexp.List [ Sexp.Atom "id"; Sexp.Atom (Int.to_string m.id) ];
      Sexp.List [ Sexp.Atom "namespace"; Sexp.Atom m.namespace ];
      Sexp.List [ Sexp.Atom "label"; Tn.Label.sexp_of_t m.label ];
      Sexp.List [ Sexp.Atom "prec"; Ops.sexp_of_prec m.prec ];
      Sexp.List
        [
          Sexp.Atom "dims";
          Sexp.List (Array.to_list (Array.map m.dims ~f:(fun d -> Sexp.Atom (Int.to_string d))));
        ];
      Sexp.List
        [
          Sexp.Atom "padding";
          (match m.padding with
          | None -> Sexp.Atom "none"
          | Some (padding_arr, pad_val) ->
              Sexp.List
                [
                  Sexp.List
                    (Array.to_list
                       (Array.map padding_arr ~f:(fun Ops.{ left; right } ->
                            Sexp.List
                              [ Sexp.Atom (Int.to_string left); Sexp.Atom (Int.to_string right) ])));
                  Sexp.Atom (Float.to_string pad_val);
                ]);
        ];
      Sexp.List [ Sexp.Atom "offset"; Sexp.Atom (Int.to_string m.offset) ];
      Sexp.List [ Sexp.Atom "byte_length"; Sexp.Atom (Int.to_string m.byte_length) ];
    ]

(* The header's records are lists of [(key value)] pairs: returns the pairs, and the lookup of a
   required one. [reader] names the parser in the refusals. *)
let sexp_record ~reader sexp =
  let fields =
    match sexp with
    | Sexp.List fields ->
        List.map fields ~f:(function
          | Sexp.List [ Sexp.Atom key; value ] -> (key, value)
          | _ -> failwith (reader ^ ": expected (key value) pair"))
    | _ -> failwith (reader ^ ": expected list")
  in
  let find key =
    match List.Assoc.find fields key ~equal:String.equal with
    | Some v -> v
    | None -> failwith (reader ^ ": missing field " ^ key)
  in
  (fields, find)

let tensor_meta_of_sexp sexp =
  let _fields, find = sexp_record ~reader:"tensor_meta_of_sexp" sexp in
  let id = match find "id" with Sexp.Atom s -> Int.of_string s | _ -> failwith "bad id" in
  let namespace = match find "namespace" with Sexp.Atom s -> s | _ -> failwith "bad namespace" in
  let label =
    match find "label" with
    | Sexp.List atoms ->
        Tn.Label.of_list
          (List.map atoms ~f:(function Sexp.Atom s -> s | _ -> failwith "bad label element"))
    | _ -> failwith "bad label"
  in
  let prec = Ops.prec_of_sexp (find "prec") in
  let dims =
    match find "dims" with
    | Sexp.List atoms ->
        Array.of_list
          (List.map atoms ~f:(function Sexp.Atom s -> Int.of_string s | _ -> failwith "bad dim"))
    | _ -> failwith "bad dims"
  in
  let padding =
    match find "padding" with
    | Sexp.Atom "none" -> None
    | Sexp.List [ Sexp.List padding_sexps; pad_val_sexp ] ->
        let padding_arr =
          Array.of_list
            (List.map padding_sexps ~f:(function
              | Sexp.List [ Sexp.Atom l; Sexp.Atom r ] ->
                  Ops.{ left = Int.of_string l; right = Int.of_string r }
              | _ -> failwith "bad padding entry"))
        in
        let pad_val =
          match pad_val_sexp with
          | Sexp.Atom "none" ->
              (* Pre-neutral-commit files: the margins' neutral was undetermined (managed by
                 per-operation resets, which no longer exist). *)
              failwith
                "tensor_meta_of_sexp: legacy padding without a committed neutral element; re-save \
                 the checkpoint"
          | Sexp.Atom s -> Float.of_string s
          | _ -> failwith "bad padding value"
        in
        Some (padding_arr, pad_val)
    | _ -> failwith "bad padding"
  in
  let offset =
    match find "offset" with Sexp.Atom s -> Int.of_string s | _ -> failwith "bad offset"
  in
  let byte_length =
    match find "byte_length" with Sexp.Atom s -> Int.of_string s | _ -> failwith "bad byte_length"
  in
  { id; namespace; label; prec; dims; padding; offset; byte_length }

let sexp_of_checkpoint_header h =
  Sexp.List
    ([
       Sexp.List [ Sexp.Atom "version"; Sexp.Atom (Int.to_string h.version) ];
       Sexp.List [ Sexp.Atom "alignment"; Sexp.Atom (Int.to_string h.alignment) ];
       Sexp.List [ Sexp.Atom "tensors"; Sexp.List (List.map h.tensors ~f:sexp_of_tensor_meta) ];
     ]
    @
    if List.is_empty h.metadata then []
    else
      [
        Sexp.List
          [
            Sexp.Atom "metadata";
            Sexp.List
              (List.map h.metadata ~f:(fun (k, v) -> Sexp.List [ Sexp.Atom k; Sexp.Atom v ]));
          ];
      ])

let checkpoint_header_of_sexp sexp =
  let fields, find = sexp_record ~reader:"checkpoint_header_of_sexp" sexp in
  let version =
    match find "version" with Sexp.Atom s -> Int.of_string s | _ -> failwith "bad version"
  in
  (* Absent in checkpoints written before the field existed: they pack payloads back to back. *)
  let alignment =
    match List.Assoc.find fields "alignment" ~equal:String.equal with
    | None -> 1
    | Some (Sexp.Atom s) -> Int.of_string s
    | Some _ -> failwith "bad alignment"
  in
  let tensors =
    match find "tensors" with
    | Sexp.List metas -> List.map metas ~f:tensor_meta_of_sexp
    | _ -> failwith "bad tensors"
  in
  (* Absent in checkpoints written without metadata, and in every one written before the field
     existed. *)
  let metadata =
    match List.Assoc.find fields "metadata" ~equal:String.equal with
    | None -> []
    | Some (Sexp.List pairs) ->
        List.map pairs ~f:(function
          | Sexp.List [ Sexp.Atom k; Sexp.Atom v ] -> (k, v)
          | _ -> failwith "bad metadata entry")
    | Some _ -> failwith "bad metadata"
  in
  { version; alignment; tensors; metadata }

(** {2 File I/O helpers} *)

(** The payload alignment written by default (gh-ocannl-467): SIMD-friendly data pointers, and the
    same value GGUF defaults [general.alignment] to. Mapping does not need it -- {!Unix.map_file}
    handles an arbitrary offset by mapping from the enclosing page boundary. *)
let default_alignment = 32

(* The 4-byte length field is written with [Stdlib.output_binary_int] and read back as a signed
   32-bit integer by [Stdlib.input_binary_int], so no header longer than [2^31 - 1] bytes can be
   expressed in the format (gh-ocannl-2682). *)
let max_header_bytes = match Int32.to_int Int32.max_value with Some n -> n | None -> Int.max_value

let round_up n alignment =
  if alignment <= 1 then n
  else
    let rem = n % alignment in
    if rem = 0 then n else n + (alignment - rem)

(* The header is padded with spaces up to a multiple of the alignment, so that the data section --
   which starts wherever the header ends -- begins on an aligned boundary and the payload offsets
   relative to it are absolute file alignments too. Padding the header rather than the gap after it
   keeps "the data starts at the first byte past the header" true, so a reader that predates the
   alignment field still finds the payloads where their offsets say.

   [Stdlib.output_binary_int] writes a 4-byte length read back as a signed 32-bit integer by
   [Stdlib.input_binary_int], so refuse before writing anything when the padded header would wrap
   (gh-ocannl-2682). *)
let padded_header_length ~alignment len =
  if alignment < 1 then
    invalid_arg
      ("Persistence.padded_header_length: alignment must be positive, got "
     ^ Int.to_string alignment);
  if len < 0 then
    invalid_arg
      ("Persistence.padded_header_length: length must be non-negative, got " ^ Int.to_string len);
  if len > max_header_bytes then
    failwith
      [%string
        "Persistence.padded_header_length: unpadded header length %{len#Int} exceeds the format's \
         %{max_header_bytes#Int}-byte limit"];
  (* [output_binary_int] contributes the 4 bytes preceding the header string. *)
  let padded_len = round_up (4 + len) alignment - 4 in
  if padded_len > max_header_bytes then
    failwith
      [%string
        "Persistence.padded_header_length: header length %{padded_len#Int} (unpadded %{len#Int}, \
         alignment %{alignment#Int}) exceeds the format's %{max_header_bytes#Int}-byte limit"];
  padded_len

let prepare_header header =
  let sexp = sexp_of_checkpoint_header header in
  let header_str = Sexp.to_string_hum sexp in
  let padded_len = padded_header_length ~alignment:header.alignment (String.length header_str) in
  (header_str, padded_len)

(* The bound on any one buffer [save] streams through. Alignment padding is written in chunks of at
   most this size, so a large [~alignment] never allocates a string of the full gap, which can
   approach [max_header_bytes]; an appending save copies each kept payload through one buffer of at
   most this size, so its heap does not grow with the checkpoint it keeps. *)
let stream_chunk_bytes = 1 lsl 20

let make_padding_writer ~char =
  let chunk = ref "" in
  fun oc count ->
    if count < 0 then
      invalid_arg ("Persistence.make_padding_writer: negative count " ^ Int.to_string count);
    if count > 0 then (
      let needed = Int.min count stream_chunk_bytes in
      if String.length !chunk < needed then
        chunk :=
          String.make (Int.min stream_chunk_bytes (Int.max needed (2 * String.length !chunk))) char;
      let buf = !chunk in
      let buf_len = String.length buf in
      let rec loop remaining =
        if remaining > 0 then (
          let n = Int.min remaining buf_len in
          Stdlib.output_substring oc buf 0 n;
          loop (remaining - n))
      in
      loop count)

(* Copies the [len] bytes at [pos] of [ic] to [oc] through [buf], whose size bounds the copy's
   footprint whatever the payload's. *)
let copy_payload ~buf ~ic ~pos ~len ~tensor oc =
  Stdlib.seek_in ic pos;
  let rec loop remaining =
    if remaining > 0 then (
      let n = Int.min remaining (Bytes.length buf) in
      (try Stdlib.really_input ic buf 0 n
       with End_of_file -> failwith ("save: failed to read existing payload for tensor " ^ tensor));
      Stdlib.output oc buf 0 n;
      loop (remaining - n))
  in
  loop len

let write_header oc ~header_str ~padded_len =
  (* [padded_header_length] owns the 4-byte limit; assert its postcondition before streaming. *)
  assert (String.length header_str <= padded_len && padded_len <= max_header_bytes);
  Stdlib.output_binary_int oc padded_len;
  Stdlib.output_string oc header_str;
  make_padding_writer ~char:' ' oc (padded_len - String.length header_str)

(* The only bound on the header is the file it sits in (gh-ocannl-2654): a length field claiming
   more bytes than follow it is corrupt, and is refused before a buffer of that size is allocated.
   The field itself is a signed 32-bit count, so no header past 2^31 - 1 bytes can be expressed at
   all. Its refusals name the file, as {!validate_header}'s do: they are the first a truncated or
   foreign file hits, whether at the length or in the text (gh-ocannl-2835). *)
let read_header ~path ic =
  let refuse reason = failwith ("checkpoint " ^ path ^ ": " ^ reason) in
  let len =
    try Stdlib.input_binary_int ic
    with End_of_file -> refuse "unexpected end of file (header length)"
  in
  let remaining = Stdlib.in_channel_length ic - Stdlib.pos_in ic in
  if len < 0 || len > remaining then
    refuse
      [%string
        "invalid header length %{len#Int}: the file has %{remaining#Int} bytes after the length \
         field"];
  (* Read straight into a string, with no [Bytes] buffer copied into one afterwards. A corrupt
     length that still fits the file (the payloads count toward it) is still read in full, up to the
     field's 2 GiB, and [String.strip] may copy it again, before the parse rejects it. *)
  let header_str =
    try String.strip (Stdlib.really_input_string ic len)
    with End_of_file -> refuse "unexpected end of file (header data)"
  in
  (* What the parser and the decoder raise on malformed text, and nothing wider: [Out_of_memory] or
     an interrupt says nothing about the file. *)
  try checkpoint_header_of_sexp (Sexplib.Sexp.of_string header_str) with
  | Failure reason | Invalid_argument reason -> refuse reason
  | Sexplib.Sexp.Parse_error _ as exn -> refuse (Exn.to_string exn)

(* The namespace charset excludes ':', so this key encoding is injective. *)
let key_of ~namespace ~id = namespace ^ ":" ^ Int.to_string id

(* A node's namespace as the header stores it. *)
let namespace_text tn = Stdlib.Format.asprintf "%a" Tn.Namespace.pp tn.Tn.namespace
let node_key tn = key_of ~namespace:(namespace_text tn) ~id:tn.Tn.id

(* Pre-namespace checkpoints wrote namespace = "". *)
let meta_namespace m = if String.is_empty m.namespace then Tn.default_namespace else m.namespace
let meta_key m = key_of ~namespace:(meta_namespace m) ~id:m.id
let meta_name m = Tn.ident_prefix (meta_namespace m) ^ Int.to_string m.id

(** Compute the byte length for a tensor's logical payload. *)
let compute_byte_length ~subject prec dims padding =
  let invalid reason = failwith (subject ^ ": " ^ reason) in
  let padding = Option.map padding ~f:fst in
  let logical_dims =
    Array.mapi dims ~f:(fun axis d ->
        if d < 0 then invalid "negative logical dimension";
        match padding with
        | Some margins when axis < Array.length margins ->
            let Ops.{ left; right } = margins.(axis) in
            if left < 0 || right < 0 then invalid "negative padding";
            if left > d || right > d - left then invalid "negative logical dimension";
            d - left - right
        | _ -> d)
  in
  (* A zero axis makes the whole payload empty even if a prefix would overflow. *)
  if Array.exists logical_dims ~f:(Int.equal 0) then 0
  else
    Array.fold logical_dims ~init:(Ops.prec_in_bytes prec) ~f:(fun bytes dim ->
        if bytes > Int.max_value / dim then invalid "payload size overflows int";
        bytes * dim)

(* Every refusal names the file, as {!validate_extents}' does: a user holding several checkpoints
   must be able to tell which one is corrupt. *)
let validate_header ~path header =
  let refuse reason = failwith ("checkpoint " ^ path ^ ": " ^ reason) in
  if header.version <> 1 then
    refuse ("unsupported checkpoint version: " ^ Int.to_string header.version);
  if header.alignment < 1 then
    refuse ("invalid checkpoint payload alignment: " ^ Int.to_string header.alignment);
  (* What creating the tensors would refuse, and what keeps the keys compared next injective. *)
  List.iter header.tensors ~f:(fun meta ->
      try Tn.validate_namespace (meta_namespace meta)
      with Invalid_argument reason -> refuse [%string "tensor with id %{meta.id#Int}: %{reason}"]);
  (* Check for duplicate (namespace, id) pairs *)
  let ids = List.map header.tensors ~f:meta_key in
  let unique_ids = Set.of_list (module String) ids in
  if Set.length unique_ids <> List.length ids then refuse "duplicate tensor IDs";
  if List.contains_dup header.metadata ~compare:(fun (k1, _) (k2, _) -> String.compare k1 k2) then
    refuse "duplicate metadata keys";
  List.iter header.tensors ~f:(fun meta ->
      let subject = "checkpoint " ^ path ^ ": tensor " ^ meta_name meta in
      let expected = compute_byte_length ~subject meta.prec meta.dims meta.padding in
      if meta.byte_length <> expected then
        failwith
          [%string
            "%{subject}: byte_length %{meta.byte_length#Int} does not match expected payload size \
             %{expected#Int}"])

(** {2 Payload ingestion: mapped or decoded (gh-ocannl-467)} *)

(* Whether a payload is wrapped as a mapping of the file instead of being decoded into a fresh host
   buffer. On by default everywhere, Windows included (gh-ocannl-588). Windows was the platform this
   was expected to break on: a mapped view keeps the file object referenced, so [save]'s replacing
   rename over a path it has loaded from should fail with a sharing violation. Measured instead of
   assumed, it does not -- the rename succeeds, and the live mapping goes on reading the bytes it
   was taken from, exactly as a POSIX rename leaves the mapped inode alone -- presumably because the
   descriptor the section was created from carries delete sharing, though what was measured is the
   behaviour, not the mechanism. Test 15 of test/operations/test_tensor_persistence.ml is that
   measurement, and it makes the same claims on every platform. The setting stays, for a filesystem
   that does refuse. *)
let mmap_by_default = lazy (Utils.get_global_flag ~default:true ~arg_name:"checkpoint_load_mmap")
let use_mmap = function Some flag -> flag | None -> Lazy.force mmap_by_default

type payload_reader = { ic : Stdlib.in_channel; data_start : int; mmap : bool }

(* The payload extents are checked against the file size up front: mapping past the end of a file is
   an error worth reporting against the checkpoint rather than a partially-read buffer. An appending
   [save] shares this check before reading or replacing anything, so writers and readers enforce one
   validity contract (gh-ocannl-2682). *)
let validate_extents ~path ~ic ~data_start header =
  let file_size = Stdlib.in_channel_length ic in
  let data_bytes = file_size - data_start in
  List.iter header.tensors ~f:(fun meta ->
      if
        meta.offset < 0 || meta.byte_length < 0 || meta.offset > data_bytes
        || meta.byte_length > data_bytes - meta.offset
      then
        failwith
          ("checkpoint " ^ path ^ ": the payload of tensor " ^ meta_name meta
         ^ " extends past the end of the file"))

(* The frame of every read of a checkpoint's payloads: open [path], run [after_open], read and
   validate its header, run [check_metadata] on it, check the payload extents, then [f] with
   [after_open]'s result -- the payloads are read through the same channel, so header and payloads
   are one snapshot even if a concurrent atomic save replaces the directory entry. The channel is
   closed on every path, a refusal included. [after_open] is where a reader resolves a process-
   lifetime setting such as {!use_mmap}: only once the file has opened, so that a failed open
   neither fixes the setting nor reports it in place of the missing file. *)
let with_checked_header ?check_metadata path ~after_open ~f =
  Stdlib.In_channel.with_open_bin path @@ fun ic ->
  let opened = after_open () in
  let header = read_header ~path ic in
  validate_header ~path header;
  Option.iter check_metadata ~f:(fun check -> check header.metadata);
  let data_start = Stdlib.pos_in ic in
  validate_extents ~path ~ic ~data_start header;
  f ~ic ~data_start opened header

(* Runs what a reader does with a file whose header has passed: matching it against the live
   tensors, reading its payloads and uploading them. Whatever is refused there is raised under the
   file's name, as a damaged header is, with its constructor kept: besides the readers' own
   refusals, the payload's and [Context.from_host]'s (integer values outside the bounds compiled
   code relies on, say) turn on what this file holds and cannot name it. [check_metadata] runs
   outside, since its caller writes its own messages. *)
let naming_checkpoint path f =
  let named reason = "checkpoint " ^ path ^ ": " ^ reason in
  let reraise exn =
    Stdlib.Printexc.raise_with_backtrace exn (Stdlib.Printexc.get_raw_backtrace ())
  in
  try f () with
  | Failure reason -> reraise (Failure (named reason))
  | Invalid_argument reason -> reraise (Invalid_argument (named reason))
  | Utils.User_error reason -> reraise (Utils.User_error (named reason))

(** Ingests one tensor's payload through {!Nd.ingest_payload}: a mapping of the file where that is
    byte-equivalent, otherwise a fresh buffer decoded from the channel. The format's half of that
    question is what gets passed in. Padding is the only format-level disqualifier: a padded node's
    payload holds just the logical region, which the decoding path scatters into the padded buffer.
    Header validation has already matched [byte_length] against this logical region. Mapping also
    depends on the writer's alignment choice: at [~alignment:1] -- the packed layout of
    pre-alignment-field checkpoints -- a byte payload ahead of a float one leaves the latter at an
    odd offset, and that one decodes.

    The channel is the one the header was read through, which is what {!Nd.ingest_payload} maps
    from: a concurrent atomic save would put a different inode at the checkpoint's path. *)
let ingest_payload reader ~debug meta =
  let byte_offset = reader.data_start + meta.offset in
  let nd, (_ : Nd.ingestion) =
    Nd.ingest_payload ?padding:meta.padding ~mmap:reader.mmap ~debug meta.prec ~dims:meta.dims
      ~byte_offset ~nbytes:meta.byte_length reader.ic
  in
  nd

(** {2 Public API} *)

exception Tensor_read_failed of { tensor : string; cause : exn }

let () =
  Stdlib.Printexc.register_printer (function
    | Tensor_read_failed { tensor; cause } ->
        Some
          ("Persistence.save: cannot read tensor " ^ tensor ^ ": " ^ Stdlib.Printexc.to_string cause)
    | _ -> None)

let save ~ctx ~appending ?(alignment = default_alignment) ?(metadata = []) t_set path =
  if alignment < 1 then
    invalid_arg ("Persistence.save: alignment must be positive, got " ^ Int.to_string alignment);
  if List.contains_dup metadata ~compare:(fun (k1, _) (k2, _) -> String.compare k1 k2) then
    invalid_arg "Persistence.save: duplicate metadata keys";
  let tn_list = Set.to_list t_set in
  (* Retrieve each tnode's data from its device buffer on demand (gh-ocannl-333). A read that fails
     is reported as what it is -- [Context.to_host]'s own reason (a node absent from the context is
     only one of them: a released context, a [Local] or aliased node, a failed recompute, a device
     or driver failure during the transfer) -- under the node's id, which a refusal of the context
     or a device's failure does not carry. A message-carrying exception keeps its constructor, so a
     caller telling a refusal ([User_error]) from an internal error ([Failure]) still can; any other
     operational exception is wrapped in [Tensor_read_failed] with its cause. The runtime's own
     ([Out_of_memory], [Stack_overflow], [Sys.Break]) pass through untouched. *)
  let host_of = Hashtbl.create (module Int) in
  let reading tn msg = "Persistence.save: cannot read tensor " ^ Tn.id tn ^ ": " ^ msg in
  List.iter tn_list ~f:(fun tn ->
      let nd =
        try Context.to_host ctx tn with
        | (Out_of_memory | Stack_overflow | Stdlib.Sys.Break) as exn ->
            Stdlib.Printexc.raise_with_backtrace exn (Stdlib.Printexc.get_raw_backtrace ())
        | exn ->
            let backtrace = Stdlib.Printexc.get_raw_backtrace () in
            let wrapped =
              match exn with
              | Utils.User_error msg -> Utils.User_error (reading tn msg)
              | Failure msg -> Failure (reading tn msg)
              | cause -> Tensor_read_failed { tensor = Tn.id tn; cause }
            in
            Stdlib.Printexc.raise_with_backtrace wrapped backtrace
      in
      Hashtbl.set host_of ~key:tn.Tn.uid ~data:nd);
  (* Collect current tensor data *)
  let new_entries =
    List.map tn_list ~f:(fun tn ->
        let prec = Lazy.force tn.Tn.storage_prec in
        let dims = Tn.dims_array tn in
        let padding = Tn.get_padding tn in
        let byte_length =
          compute_byte_length ~subject:("checkpoint tensor " ^ Tn.id tn) prec dims padding
        in
        let meta =
          {
            id = tn.Tn.id;
            namespace = namespace_text tn;
            label = tn.Tn.label;
            prec;
            dims;
            padding;
            offset = 0;
            (* Will be computed later *)
            byte_length;
          }
        in
        (meta, tn))
  in
  let new_tagged = List.map new_entries ~f:(fun (m, tn) -> `New (m, tn)) in
  (* Lay out [entries] and stream them into a staging sibling, then rename it over [path]. A kept
     payload ([`Existing (meta, copy)]) is written by [copy] through the shared copy buffer. *)
  let publish ?before_commit ~existing_metadata entries =
    (* Compute sequential offsets, each rounded up to the declared alignment. *)
    let _, entries_with_offsets =
      List.fold entries ~init:(0, []) ~f:(fun (cursor, acc) entry ->
          let offset = round_up cursor alignment in
          let byte_length =
            match entry with `Existing (m, _) -> m.byte_length | `New (m, _) -> m.byte_length
          in
          let entry_with_offset =
            match entry with
            | `Existing (m, copy) -> `Existing ({ m with offset }, copy)
            | `New (m, tn) -> `New ({ m with offset }, tn)
          in
          (offset + byte_length, entry_with_offset :: acc))
    in
    let entries_with_offsets = List.rev entries_with_offsets in
    let header =
      {
        version = 1;
        alignment;
        tensors =
          List.map entries_with_offsets ~f:(function `Existing (m, _) -> m | `New (m, _) -> m);
        (* Like the tensors: an appending save replaces the keys it names and keeps the rest. *)
        metadata =
          List.filter existing_metadata ~f:(fun (k, _) ->
              not (List.Assoc.mem metadata k ~equal:String.equal))
          @ metadata;
      }
    in
    let header_str, padded_len = prepare_header header in
    (* One copy buffer for every kept payload, no larger than the largest of them. *)
    let copy_buf =
      Bytes.create
        (List.fold entries ~init:0 ~f:(fun acc -> function
          | `Existing (m, _) -> Int.max acc (Int.min m.byte_length stream_chunk_bytes)
          | `New _ -> acc))
    in
    (* A save killed between streaming and commit cannot run its own cleanup, and what it abandons
       is the size of the model. The next save of that checkpoint is the event that reclaims it —
       but only over ITS OWN staging files: a checkpoint sits among the user's other files, where
       another process's publication is none of this call's business. *)
    Utils.Atomic_file.cleanup_stale_for path;
    (* Stream into a staging sibling, then rename over [path]. [Atomic_file] owns the whole dance:
       the staging name is unique per writer, so two processes checkpointing the same path no longer
       stream into one file, and the staging artifact is removed on every failing path — including a
       rename a filesystem refuses because this process still has the target mapped. *)
    Utils.Atomic_file.with_channel ?before_commit ~path () ~f:(fun oc ->
        write_header oc ~header_str ~padded_len;
        let write_zero_padding = make_padding_writer ~char:'\000' in
        let cursor = ref 0 in
        List.iter entries_with_offsets ~f:(fun entry ->
            let meta = match entry with `Existing (m, _) -> m | `New (m, _) -> m in
            (* Fill the alignment gap ahead of this payload. *)
            write_zero_padding oc (meta.offset - !cursor);
            (match entry with
            | `Existing (_, copy) -> copy ~buf:copy_buf oc
            | `New (meta, tn) ->
                let nd = Hashtbl.find_exn host_of tn.Tn.uid in
                let padding = Option.map ~f:fst meta.padding in
                let _n = Nd.write_payload_to_channel ?padding nd oc in
                ());
            cursor := meta.offset + meta.byte_length))
  in
  if appending && Stdlib.Sys.file_exists path then
    (* The kept payloads are copied straight from the existing file while the new one streams, so
       the heap holds one bounded buffer rather than everything the checkpoint keeps
       (gh-ocannl-2761); header and payloads are still one snapshot, read through one channel. That
       channel is closed before the replacing rename: Windows refuses to rename over a file this
       process holds open, since the C runtime opens it without delete sharing. *)
    with_checked_header path ~after_open:Fn.id ~f:(fun ~ic ~data_start () existing_header ->
        let new_ids =
          Set.of_list (module String) (List.map new_entries ~f:(fun (m, _) -> meta_key m))
        in
        let kept_entries =
          List.filter_map existing_header.tensors ~f:(fun meta ->
              if Set.mem new_ids (meta_key meta) then None
              else
                Some
                  (`Existing
                     ( meta,
                       copy_payload ~ic ~pos:(data_start + meta.offset) ~len:meta.byte_length
                         ~tensor:(meta_name meta) )))
        in
        publish
          ~before_commit:(fun () -> Stdlib.close_in ic)
          ~existing_metadata:existing_header.metadata (kept_entries @ new_tagged))
  else publish ~existing_metadata:[] new_tagged

let metadata path =
  let ic = Stdlib.open_in_bin path in
  Exn.protect
    ~finally:(fun () -> Stdlib.close_in_noerr ic)
    ~f:(fun () ->
      let header = read_header ~path ic in
      validate_header ~path header;
      header.metadata)

let load ~ctx ?prefix_namespace ?mmap path =
  let prefix_namespace =
    match prefix_namespace with
    | None | Some "" -> None
    | Some p ->
        Tn.validate_namespace p;
        Some p
  in
  (* [prefix_namespace] preserves the internal namespace structure of a multi-namespace file:
     corresponding s_ids stay equal, keeping [Embed_self_id] semantics invariant. *)
  let target_namespace meta =
    match prefix_namespace with
    | None -> meta_namespace meta
    | Some p -> p ^ "__" ^ meta_namespace meta
  in
  with_checked_header path
    ~after_open:(fun () -> use_mmap mmap)
    ~f:(fun ~ic ~data_start mmap header ->
      naming_checkpoint path @@ fun () ->
      let reader = { ic; data_start; mmap } in
      (* Creating a node registers it, and one registered by a load that then fails makes a retry
         clash with it (gh-ocannl-3217). So everything that can be refused short of the uploads
         comes first: ID clashes, dimensions no node can have, then the payloads. *)
      List.iter header.tensors ~f:(fun meta ->
          Tn.validate_padded_numel_contract ~id:meta.id ~label:meta.label
            (Ir.Indexing.Dims.of_array meta.dims);
          match Tn.find_namespaced ~namespace:(target_namespace meta) ~id:meta.id with
          | Some _ ->
              failwith
                ("tensor with id "
                ^ Tn.ident_prefix (target_namespace meta)
                ^ Int.to_string meta.id ^ " already exists in registry")
          | None -> ());
      let payloads = List.map header.tensors ~f:(ingest_payload reader ~debug:"loaded") in
      let max_id = ref (-1) in
      let loaded =
        List.map2_exn header.tensors payloads ~f:(fun meta nd ->
            (* Create the tnode (no host data is stored on it); register the loaded buffer so it is
               uploaded into the context below (gh-ocannl-333). *)
            let tn, init =
              Tn.Create.from_padded ~namespace:(target_namespace meta) ~id:meta.id ~label:meta.label
                ~ndarray:nd ~padding:meta.padding ()
            in
            Ir.Host_inits.register tn init;
            (* Only nodes landing in the ambient namespace can collide with future session ids. *)
            if
              String.equal (target_namespace meta) (Tn.get_current_namespace ())
              && meta.id > !max_id
            then max_id := meta.id;
            (tn, nd))
      in
      (* Bump session ID floor *)
      if !max_id >= 0 then Ocannl_tensor.Tensor.bump_next_id !max_id;
      (* Upload each loaded node into the context, returning the updated context. *)
      let ctx = List.fold loaded ~init:ctx ~f:(fun ctx (tn, nd) -> Context.from_host ctx tn nd) in
      (ctx, Set.of_list (module Tn) (List.map loaded ~f:fst)))

let restore ~ctx ?mmap ?check_metadata t_set path =
  if Set.is_empty t_set && Option.is_none check_metadata then ctx
  else begin
    (* The metadata is checked through the same channel as the payloads are read: one snapshot. *)
    with_checked_header ?check_metadata path
      ~after_open:(fun () -> use_mmap mmap)
      ~f:(fun ~ic ~data_start mmap header ->
        naming_checkpoint path @@ fun () ->
        let reader = { ic; data_start; mmap } in
        (* Build lookup map *)
        let file_tensors =
          Map.of_alist_exn (module String) (List.map header.tensors ~f:(fun m -> (meta_key m, m)))
        in
        Set.fold t_set ~init:ctx ~f:(fun ctx tn ->
            match Map.find file_tensors (node_key tn) with
            | None -> failwith ("tensor " ^ Tn.id tn ^ " not found")
            | Some meta ->
                (* Verify precision matches *)
                let tn_prec = Lazy.force tn.Tn.storage_prec in
                if not (Ops.equal_prec tn_prec meta.prec) then
                  failwith ("precision mismatch for tensor " ^ Tn.id tn);
                (* Verify padded dims match *)
                let tn_dims = Lazy.force tn.Tn.dims in
                if not (Ir.Indexing.Dims.equal_array tn_dims meta.dims) then
                  failwith ("dimension mismatch for tensor " ^ Tn.id tn);
                (* Verify padding matches *)
                let tn_padding = Tn.get_padding tn in
                let padding_equal =
                  match (tn_padding, meta.padding) with
                  | None, None -> true
                  | Some (p1, v1), Some (p2, v2) ->
                      Array.equal Ops.equal_axis_padding p1 p2 && Float.equal v1 v2
                  | _ -> false
                in
                if not padding_equal then failwith ("padding mismatch for tensor " ^ Tn.id tn);
                (* Ingest the payload as a host buffer and upload it into the context's device
                   buffer (gh-ocannl-333). *)
                let nd = ingest_payload reader ~debug:"restored" meta in
                Context.from_host ctx tn nd))
  end
