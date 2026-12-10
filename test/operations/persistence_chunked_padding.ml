open Base
module Tn = Ir.Tnode
module Nd = Ir.Ndarray
module Ops = Ir.Ops
module Tensor = Ocannl_tensor.Tensor
module Persistence = Ocannl.Persistence
open Verdict.Claims

(* Pins bounded chunked padding writes in [Persistence.save]: both header space padding and
   inter-payload zero padding stream in bounded chunks rather than allocating a single string of the
   full alignment gap.

   Using an alignment larger than 5 MiB with a non-multiple-of-chunk remainder exercises multiple
   full 1 MiB chunks plus a partial tail chunk in both [write_header] and [save]'s payload loop, and
   makes a single unbounded [String.make] at either call site exceed the 4 MiB allocation
   ceiling. *)

let alignment = (5 lsl 20) + 37
let metadata = [ ("probe", "chunked-padding") ]

let make_tn ctx ~id ~label values =
  let nd = Nd.create_array ~debug:"test" Ops.single ~dims:[| Array.length values |] ~padding:None in
  Nd.set_flat_values nd values;
  let tn, _init = Tn.create_from_padded ~id ~label ~ndarray:nd ~padding:None () in
  (Context.from_host ctx tn nd, tn)

(* Scans [len] bytes from [ic] starting at [offset] in 64 KiB chunks so the check itself stays
   bounded in memory. *)
let region_all_bytes_equal ic ~offset ~len ~expected =
  Stdlib.seek_in ic offset;
  let buf = Bytes.create 65536 in
  let rec loop remaining =
    if remaining <= 0 then true
    else
      let n = Int.min remaining (Bytes.length buf) in
      Stdlib.really_input ic buf 0 n;
      let rec check i =
        if i >= n then true
        else if Char.equal (Bytes.get buf i) expected then check (i + 1)
        else false
      in
      check 0 && loop (remaining - n)
  in
  loop len

let () =
  Tensor.unsafe_reinitialize ();
  let ctx = Context.cpu () in
  let expected_tensors =
    [ (0, [ "t0" ], [| 1.0; 2.0 |]); (1, [ "t1" ], [| 3.0; 4.0 |]); (2, [ "t2" ], [| 5.0; 6.0 |]) ]
  in
  let ctx, tns =
    List.fold expected_tensors ~init:(ctx, []) ~f:(fun (ctx, acc) (id, label, values) ->
        let ctx, tn = make_tn ctx ~id ~label values in
        (ctx, tn :: acc))
  in
  let t_set = Set.of_list (module Tn) tns in
  let payload_bytes = 2 * Ops.prec_in_bytes Ops.single in
  let path = Stdlib.Filename.temp_file "ocannl_chunked_padding" ".ckpt" in
  Exn.protect
    ~finally:(fun () -> if Stdlib.Sys.file_exists path then Stdlib.Sys.remove path)
    ~f:(fun () ->
      let before = Stdlib.Gc.allocated_bytes () in
      Persistence.save ~ctx ~appending:false ~alignment ~metadata t_set path;
      let allocated = Stdlib.Gc.allocated_bytes () -. before in
      Stdio.eprintf
        "save allocated %.0f bytes across ~%d bytes of alignment padding (not part of the golden)\n"
        allocated (3 * alignment);
      (* Three ~5 MiB gaps total ~15 MiB; chunking both [write_header] and the payload loop at 1 MiB
         keeps total allocation well under 4 MiB, whereas a single unbounded [String.make] at either
         site exceeds 5 MiB. *)
      p "save allocation stays bounded below a single alignment gap"
        Float.(allocated > 0.0 && allocated < of_int (4 lsl 20));

      Stdlib.In_channel.with_open_bin path (fun ic ->
          let file_size = Stdlib.in_channel_length ic in
          let padded_len = Stdlib.input_binary_int ic in
          let data_start = 4 + padded_len in
          p "header is padded to the declared alignment" (data_start = alignment);
          let prefix_len = Int.min 4096 padded_len in
          let header_prefix = Stdlib.really_input_string ic prefix_len in
          let unpadded_len = String.length (String.rstrip header_prefix) in
          p "unpadded header sits well before the alignment boundary"
            (unpadded_len > 0 && unpadded_len < prefix_len);
          p "every byte of multi-chunk header padding is a space"
            (region_all_bytes_equal ic ~offset:(4 + unpadded_len) ~len:(padded_len - unpadded_len)
               ~expected:' ');
          let expected_size = data_start + (2 * alignment) + payload_bytes in
          p "file length matches three aligned payloads" (file_size = expected_size);
          let payload_gaps =
            [
              (data_start + payload_bytes, alignment - payload_bytes);
              (data_start + alignment + payload_bytes, alignment - payload_bytes);
            ]
          in
          p_all ~min:2 "every byte of multi-chunk inter-payload padding is zero" payload_gaps
            ~f:(fun (offset, len) -> region_all_bytes_equal ic ~offset ~len ~expected:'\000'));

      let loaded_meta = Persistence.metadata path in
      p "metadata reads back intact"
        (List.equal
           (fun (k1, v1) (k2, v2) -> String.equal k1 k2 && String.equal v1 v2)
           loaded_meta metadata);

      Tensor.unsafe_reinitialize ();
      let ctx = Context.cpu () in
      let ctx, loaded = Persistence.load ~ctx path in
      let loaded_by_id =
        Set.to_list loaded
        |> List.map ~f:(fun tn -> (tn.Tn.id, Context.get_values ctx tn))
        |> Map.of_alist_exn (module Int)
      in
      p "all three tensors reload" (Map.length loaded_by_id = List.length expected_tensors);
      p_all ~min:3 "reloaded tensor values match exactly" expected_tensors
        ~f:(fun (id, _, expected) ->
          match Map.find loaded_by_id id with
          | None -> false
          | Some actual -> Array.equal Float.equal actual expected))
