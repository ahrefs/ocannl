open Base
module Persistence = Ocannl.Persistence
open Verdict.Claims

(* gh-ocannl-2654: a checkpoint's header is bounded by the file it sits in, not by a fixed byte
   count. A length field claiming more bytes than follow it is corrupt and refused up front, naming
   both numbers; a header longer than the old 100,000,000-byte cap is read like any other.

   Every fixture starts from a checkpoint [Persistence.save] really wrote, so the header text is the
   writer's own; only its length field and its trailing space padding are rewritten here. The reader
   under test is [Persistence.metadata], which reads the header and nothing else. *)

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
    (reads_back (read_metadata (write_checkpoint ~len:big ~text ~padded_to:big)))
