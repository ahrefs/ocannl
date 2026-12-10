open Base
module Persistence = Ocannl.Persistence
open Verdict.Claims

(* gh-ocannl-2654 / gh-ocannl-2682: a checkpoint's header is bounded by the file it sits in on read,
   not by a fixed byte count, and by the 4-byte signed length field's 2^31 - 1 limit on write. On
   read, a length field claiming more bytes than follow it is refused up front, naming both numbers,
   while a header longer than the old 100,000,000-byte cap is read like any other. On write, a
   header whose padded length would wrap the 32-bit signed prefix is refused before writing.

   Every read fixture starts from a checkpoint [Persistence.save] really wrote, so the header text
   is the writer's own; only its length field and its trailing space padding are rewritten here. The
   reader under test is [Persistence.metadata], which reads the header and nothing else. *)

let metadata = [ ("probe", "header-bound") ]

(* The header text a real save writes. At [~alignment:1] the writer pads nothing, so every fixture
   below, whatever length its header is padded to, still keeps the format's header-boundary
   invariant ([lib/persistence.mli]): the data section may start at any byte. *)
let saved_header_text () =
  let path = Stdlib.Filename.temp_file "ocannl_header_bound" ".ckpt" in
  let ctx = Context.cpu () in
  Persistence.save ~ctx ~appending:false ~alignment:1 ~metadata (Set.empty (module Ir.Tnode)) path;
  let ic = Stdlib.open_in_bin path in
  let len = Stdlib.input_binary_int ic in
  let text = Stdlib.really_input_string ic len in
  Stdlib.close_in ic;
  Stdlib.Sys.remove path;
  String.rstrip text

(* Writes a checkpoint whose length field says [len] and whose header is [text] padded with spaces
   to [padded_to] bytes (the reader strips them, as it does the writer's own alignment padding). *)
let write_checkpoint ~len ~text ~padded_to =
  let path = Stdlib.Filename.temp_file "ocannl_header_bound" ".ckpt" in
  let oc = Stdlib.open_out_bin path in
  Stdlib.output_binary_int oc len;
  Stdlib.output_string oc text;
  let chunk = String.make (1 lsl 20) ' ' in
  let rec pad remaining =
    if remaining > 0 then (
      let n = Int.min remaining (String.length chunk) in
      Stdlib.output_substring oc chunk 0 n;
      pad (remaining - n))
  in
  pad (padded_to - String.length text);
  Stdlib.close_out oc;
  path

let read_metadata path =
  Exn.protect
    ~finally:(fun () -> Stdlib.Sys.remove path)
    ~f:(fun () -> try Ok (Persistence.metadata path) with Failure msg -> Error msg)

(* A refusal is printed to stderr, so that a failed claim says what the reader objected to. *)
let reads_back = function
  | Ok m ->
      List.equal (fun (k1, v1) (k2, v2) -> String.equal k1 k2 && String.equal v1 v2) m metadata
  | Error msg ->
      Stdio.eprintf "refused: %s\n" msg;
      false

let () =
  let text = saved_header_text () in
  let size = String.length text in
  Stdio.printf "=== A header filling the rest of the file exactly ===\n";
  p "is accepted, its metadata read back"
    (reads_back (read_metadata (write_checkpoint ~len:size ~text ~padded_to:size)));

  Stdio.printf "=== A length field one byte past the end of the file ===\n";
  (match read_metadata (write_checkpoint ~len:(size + 1) ~text ~padded_to:size) with
  | Ok _ -> fail "a header one byte longer than the file was accepted"
  | Error msg ->
      p "is refused, naming the remaining byte count"
        (String.is_substring msg
           ~substring:[%string "the file has %{size#Int} bytes after the length field"]));

  (* Under the old cap, this length allocated a 50 MB buffer and then hit the end of the file; it is
     now refused before any allocation, with a message saying why the length is wrong. *)
  Stdio.printf "=== A corrupt length field far past the end of the file ===\n";
  (match read_metadata (write_checkpoint ~len:50_000_000 ~text ~padded_to:size) with
  | Ok _ -> fail "a 50,000,000-byte header length in a small file was accepted"
  | Error msg ->
      (* The byte count is the fixture's own, measured above, not the writer's serialization. *)
      let names_both =
        String.is_substring msg
          ~substring:
            [%string
              "invalid header length 50000000: the file has %{size#Int} bytes after the length \
               field"]
      in
      if not names_both then Stdio.eprintf "refused with: %s\n" msg;
      p "is refused, naming the claimed length and the remaining byte count" names_both);

  Stdio.printf "=== A negative length field ===\n";
  (match read_metadata (write_checkpoint ~len:(-1) ~text ~padded_to:size) with
  | Ok _ -> fail "a negative header length was accepted"
  | Error msg ->
      p "is refused, naming the negative length"
        (String.is_substring msg ~substring:"invalid header length -1"));

  (* One byte past the 100,000,000-byte limit the reader used to impose: the file is written for
     real, about 100 MB of space padding behind the saved header text. *)
  Stdio.printf "=== A header of 100,000,001 bytes ===\n";
  let big = 100_000_001 in
  p "is accepted, its metadata read back"
    (reads_back (read_metadata (write_checkpoint ~len:big ~text ~padded_to:big)));

  (* gh-ocannl-2682: the 4-byte length prefix is written with [output_binary_int] and read back as a
     signed 32-bit integer, so any padded header past 2^31 - 1 bytes would wrap and be refused by
     the reader. [save] refuses it before writing anything. *)
  let limit = Persistence.max_header_bytes in
  p "max_header_bytes matches the 4-byte signed length field limit"
    (limit = Option.value (Int32.to_int Int32.max_value) ~default:Int.max_value);
  let padded_refusal ~alignment len =
    match Persistence.padded_header_length ~alignment len with
    | n ->
        Stdio.eprintf "padded_header_length unexpectedly returned %d\n" n;
        Error ()
    | exception Failure msg ->
        Stdio.eprintf "refused: %s\n" msg;
        Ok msg
  in
  let names_limit msg =
    String.is_substring msg ~substring:"Persistence.padded_header_length:"
    && String.is_substring msg ~substring:(Int.to_string limit)
  in
  Stdio.printf "=== Exact header-length boundary calculation ===\n";
  p "accepts an unpadded header of exactly max_header_bytes at alignment 1"
    (Persistence.padded_header_length ~alignment:1 limit = limit);
  p "refuses an unpadded header of max_header_bytes + 1 at alignment 1"
    (match padded_refusal ~alignment:1 (limit + 1) with
    | Ok msg -> names_limit msg && String.is_substring msg ~substring:(Int.to_string (limit + 1))
    | Error () -> false);
  p "refuses a max_header_bytes header whose alignment padding pushes it over the limit"
    (match padded_refusal ~alignment:32 limit with Ok msg -> names_limit msg | Error () -> false);
  p "accepts alignment padding that lands on exactly max_header_bytes"
    (Persistence.padded_header_length ~alignment:(limit + 4) 84 = limit);
  p "refuses alignment padding one byte past max_header_bytes"
    (match padded_refusal ~alignment:(limit + 5) 84 with
    | Ok msg -> names_limit msg && String.is_substring msg ~substring:(Int.to_string (limit + 1))
    | Error () -> false);
  p "refuses alignment = Int.max_value without integer overflow"
    (match padded_refusal ~alignment:Int.max_value 84 with
    | Ok msg -> names_limit msg
    | Error () -> false);

  let run_write_refusal ~appending ~alignment path =
    let ctx = Context.cpu () in
    let before_bytes = Stdlib.In_channel.with_open_bin path Stdlib.In_channel.input_all in
    let outcome =
      match
        Persistence.save ~ctx ~appending ~alignment ~metadata (Set.empty (module Ir.Tnode)) path
      with
      | () -> Ok ()
      | exception Failure msg -> Error (`Failure msg)
      | exception exn -> Error (`Other (Exn.to_string exn))
    in
    let dir = Stdlib.Filename.dirname path in
    let staging_left =
      Array.to_list (Stdlib.Sys.readdir dir)
      |> List.filter ~f:(Utils.Atomic_file.is_staging_file_for ~path)
    in
    let after_size = Stdlib.In_channel.with_open_bin path Stdlib.in_channel_length in
    (match outcome with
    | Ok () -> Stdio.eprintf "save unexpectedly succeeded (file now %d bytes)\n" after_size
    | Error (`Failure msg) -> Stdio.eprintf "refused: %s\n" msg
    | Error (`Other msg) -> Stdio.eprintf "raised non-Failure: %s\n" msg);
    let unchanged =
      after_size = String.length before_bytes
      && String.equal before_bytes
           (Stdlib.In_channel.with_open_bin path Stdlib.In_channel.input_all)
    in
    (outcome, unchanged, staging_left)
  in
  let sentinel_path = Stdlib.Filename.temp_file "ocannl_header_bound_write" ".ckpt" in
  Exn.protect
    ~finally:(fun () ->
      if Stdlib.Sys.file_exists sentinel_path then Stdlib.Sys.remove sentinel_path)
    ~f:(fun () ->
      let ctx = Context.cpu () in
      Persistence.save ~ctx ~appending:false ~alignment:1 ~metadata
        (Set.empty (module Ir.Tnode))
        sentinel_path;

      (* End-to-end [save] uses [alignment = Int.max_value] so that even if [padded_header_length]'s
         guard regressed, [write_header]'s own ceiling check would raise [Invalid_argument]
         immediately rather than streaming gigabytes of padding to disk. *)
      Stdio.printf "=== Writing a header with alignment = Int.max_value ===\n";
      let outcome, unchanged, staging =
        run_write_refusal ~appending:false ~alignment:Int.max_value sentinel_path
      in
      p "is refused without integer overflow, naming the format limit"
        (match outcome with Error (`Failure msg) -> names_limit msg | _ -> false);
      p "leaves an existing file untouched" unchanged;
      p_empty "leaves no staging file behind" ~over:[ sentinel_path ] staging;

      Stdio.printf "=== Appending with alignment = Int.max_value ===\n";
      let outcome, unchanged, staging =
        run_write_refusal ~appending:true ~alignment:Int.max_value sentinel_path
      in
      p "is refused without integer overflow, naming the format limit"
        (match outcome with Error (`Failure msg) -> names_limit msg | _ -> false);
      p "leaves the existing checkpoint intact" unchanged;
      p_empty "leaves no staging file behind" ~over:[ sentinel_path ] staging)
