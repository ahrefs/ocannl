open Base
module Tn = Ir.Tnode
module Nd = Ir.Ndarray
module Ops = Ir.Ops
module Persistence = Ocannl.Persistence
open Verdict.Claims

(* gh-ocannl-2655: how [Persistence.save] fails.

   A node it cannot read is reported with [Context.to_host]'s own reason under the node's name. It
   used to swallow every failure of the read into "is not present in the given context", which sent
   a user whose context had been released looking for a missing node. A failure carrying no message
   to prefix -- a device's or driver's own exception during the transfer -- is wrapped in
   [Persistence.Tensor_read_failed] with the node's id and the original cause.

   An appending save over an existing file that is not a valid checkpoint -- corrupt or truncated
   header, or any payload extent past the end of the file, even one the save would replace
   (gh-ocannl-2682) -- refuses with the reader's reason, leaves the file untouched, and closes the
   channel it opened. It used to close it only on success, leaking one descriptor per refused
   save. *)

let tmp_path name = Stdlib.Filename.temp_file ("ocannl_save_failures_" ^ name) ".ckpt"

(* A node holding [values], uploaded into [ctx] or (with [~upload:false]) left out of it. *)
let make_tn ?(upload = true) ctx ~id ~label values =
  let nd = Nd.create_array ~debug:"test" Ops.single ~dims:[| Array.length values |] ~padding:None in
  Nd.set_flat_values nd values;
  let tn, _init =
    Tn.create_from_padded ~id ~label:(Tn.Label.of_list label) ~ndarray:nd ~padding:None ()
  in
  ((if upload then Context.from_host ctx tn nd else ctx), tn)

(* The message of the exception [save] raised, and whether it kept the [User_error] constructor. *)
let save_refusal ~ctx ?(appending = false) tns path =
  match Persistence.save ~ctx ~appending (Set.of_list (module Tn) tns) path with
  | () -> None
  | exception Utils.User_error msg -> Some (`User_error, msg)
  | exception Failure msg -> Some (`Failure, msg)

(* A refusal is printed to stderr, so that a failed claim says what [save] objected to. *)
let show_refusal = function
  | None -> Stdio.eprintf "save succeeded\n"
  | Some (_, msg) -> Stdio.eprintf "refused: %s\n" msg

let mentions msg substring = String.is_substring msg ~substring

let patch_header path ~pattern ~with_ =
  let header, payload =
    Stdlib.In_channel.with_open_bin path (fun ic ->
        let len = Stdlib.input_binary_int ic in
        let header = Stdlib.really_input_string ic len in
        (header, Stdlib.In_channel.input_all ic))
  in
  let patched = String.substr_replace_first header ~pattern ~with_ in
  if String.equal header patched then Verdict.fail ("could not patch checkpoint header: " ^ pattern);
  Stdlib.Out_channel.with_open_bin path (fun oc ->
      Stdlib.output_binary_int oc (String.length patched);
      Stdlib.output_string oc patched;
      Stdlib.output_string oc payload)

(* A failure the device transfer raises with no message for [save] to prefix, standing for a
   backend's or driver's own exception (a failed command buffer, a driver error, a wedged
   device). *)
exception Injected_transfer_failure of string

let () =
  Stdio.printf "=== A node the context never held ===\n";
  let ctx = Context.cpu () in
  let _ctx, absent = make_tn ~upload:false ctx ~id:0 ~label:[ "absent" ] [| 1.; 2. |] in
  let path = tmp_path "absent" in
  let refusal = save_refusal ~ctx [ absent ] path in
  show_refusal refusal;
  (match refusal with
  | Some (`User_error, msg) ->
      p "is refused as not present, naming the node"
        (mentions msg ("cannot read tensor " ^ Tn.id absent)
        && mentions msg "is not present in context")
  | _ -> fail "a node absent from the context was not refused with a User_error");

  Stdio.printf "=== A released context ===\n";
  let ctx = Context.cpu () in
  let ctx, held = make_tn ctx ~id:1 ~label:[ "held" ] [| 3.; 4. |] in
  Context.release ctx;
  let refusal = save_refusal ~ctx [ held ] path in
  show_refusal refusal;
  (match refusal with
  | Some (`User_error, msg) ->
      p "is refused as released, naming the node"
        (mentions msg ("cannot read tensor " ^ Tn.id held)
        && mentions msg "was released by Context.release");
      p "is not reported as an absent node" (not (mentions msg "not present"))
  | _ -> fail "a save from a released context was not refused with a User_error");

  (* The cc transfer's own fault seam, hit right before the device-to-host copy of a stored node. *)
  Stdio.printf "=== A device transfer that fails ===\n";
  let ctx = Context.cpu () in
  let ctx, stored = make_tn ctx ~id:2 ~label:[ "stored" ] [| 5.; 6. |] in
  let reason = "simulated device fault" in
  let outcome =
    Ir.Resource_fault_injection.with_callback
      (function
        | Ir.Resource_fault_injection.To_host_before_copy ->
            raise (Injected_transfer_failure reason)
        | _ -> ())
      ~f:(fun () ->
        match Persistence.save ~ctx ~appending:false (Set.singleton (module Tn) stored) path with
        | () -> Error "save succeeded"
        | exception (Persistence.Tensor_read_failed { tensor; cause } as exn) ->
            Ok (tensor, cause, exn)
        | exception exn -> Error ("raised " ^ Stdlib.Printexc.to_string exn))
  in
  (match outcome with
  | Ok (tensor, cause, exn) ->
      let shown = Stdlib.Printexc.to_string exn in
      Stdio.eprintf "refused: %s\n" shown;
      p "is wrapped with the node's id and its cause"
        (String.equal tensor (Tn.id stored)
        && match cause with Injected_transfer_failure r -> String.equal r reason | _ -> false);
      p "is printed with both the id and the cause's reason"
        (mentions shown ("cannot read tensor " ^ Tn.id stored) && mentions shown reason)
  | Error what -> fail ("a failed device transfer was not wrapped in Tensor_read_failed: " ^ what));
  Stdlib.Sys.remove path;

  (* A real checkpoint cut short inside its 4-byte header-length field. *)
  Stdio.printf "=== Appending onto a truncated checkpoint, repeatedly ===\n";
  let path = tmp_path "truncated" in
  let ctx = Context.cpu () in
  Persistence.save ~ctx ~appending:false (Set.empty (module Tn)) path;
  let truncated =
    String.prefix (Stdlib.In_channel.with_open_bin path Stdlib.In_channel.input_all) 2
  in
  Stdlib.Out_channel.with_open_bin path (fun oc -> Stdlib.Out_channel.output_string oc truncated);
  (* The process's open descriptors, where the platform lists them; a gate on the platform, not on
     the values under test. Listing the directory opens one descriptor, the same one each time. *)
  let fd_dir = "/dev/fd" in
  let lists_fds = Stdlib.Sys.file_exists fd_dir && Stdlib.Sys.is_directory fd_dir in
  let fd_leg =
    Verdict.leg ~aggregation:`Environment ~when_:lists_fds ~on:"a platform without /dev/fd" ()
  in
  (* No collection is forced: the runtime never closes the descriptor of a channel it reclaims. *)
  let before = if lists_fds then Test_utils.Descriptors.count () else 0 in
  let attempts = 16 in
  let refusals = List.init attempts ~f:(fun _ -> save_refusal ~ctx ~appending:true [] path) in
  show_refusal (List.hd_exn refusals);
  p_all "every attempt is refused by the header reader, naming the file" refusals ~f:(function
    | Some (`Failure, msg) ->
        mentions msg "unexpected end of file (header length)" && mentions msg path
    | _ -> false);
  in_leg ~leg:fd_leg "no attempt leaves a descriptor open" (fun label ->
      let after = Test_utils.Descriptors.count () in
      if after <> before then Stdio.eprintf "open descriptors: %d before, %d after\n" before after;
      p label (after = before));
  p "the truncated file is left as it was"
    (String.equal (Stdlib.In_channel.with_open_bin path Stdlib.In_channel.input_all) truncated);
  Stdlib.Sys.remove path;

  (* gh-ocannl-2682: an appending save validates every payload extent in the existing file up front,
     just as [load] does. A checkpoint whose last payload is cut short is refused even when the
     appending save would replace that very tensor, leaving the file untouched and leaking no
     descriptors. *)
  Stdio.printf "=== Appending onto a checkpoint with a truncated payload ===\n";
  let payload_path = tmp_path "truncated_payload" in
  let ctx = Context.cpu () in
  let ctx, kept = make_tn ctx ~id:10 ~label:[ "kept" ] [| 10.; 20. |] in
  let ctx, replaced = make_tn ctx ~id:11 ~label:[ "replaced" ] [| 30.; 40. |] in
  Persistence.save ~ctx ~appending:false (Set.of_list (module Tn) [ kept; replaced ]) payload_path;
  let full_bytes = Stdlib.In_channel.with_open_bin payload_path Stdlib.In_channel.input_all in
  let truncated_payload = String.drop_suffix full_bytes 4 in
  Stdlib.Out_channel.with_open_bin payload_path (fun oc ->
      Stdlib.Out_channel.output_string oc truncated_payload);
  let before = if lists_fds then Test_utils.Descriptors.count () else 0 in
  let replace_refusals =
    List.init attempts ~f:(fun _ -> save_refusal ~ctx ~appending:true [ replaced ] payload_path)
  in
  let first_replace_refusal = List.hd_exn replace_refusals in
  show_refusal first_replace_refusal;
  p_all "replacing the damaged tensor is refused as extending past the end of the file"
    replace_refusals ~f:(function
    | Some (`Failure, msg) ->
        mentions msg (Tn.id replaced)
        && String.is_suffix msg ~suffix:"extends past the end of the file"
    | _ -> false);
  in_leg ~leg:fd_leg "no extent-refused append leaves a descriptor open" (fun label ->
      let after = Test_utils.Descriptors.count () in
      if after <> before then Stdio.eprintf "open descriptors: %d before, %d after\n" before after;
      p label (after = before));
  p "the truncated-payload file is left as it was"
    (String.equal
       (Stdlib.In_channel.with_open_bin payload_path Stdlib.In_channel.input_all)
       truncated_payload);
  let dir = Stdlib.Filename.dirname payload_path in
  let staging_left =
    Array.to_list (Stdlib.Sys.readdir dir)
    |> List.filter ~f:(Utils.Atomic_file.is_staging_file_for ~path:payload_path)
  in
  p_empty "a refused append leaves no staging file behind" ~over:[ payload_path ] staging_left;
  let keep_damaged_refusal = save_refusal ~ctx ~appending:true [ kept ] payload_path in
  show_refusal keep_damaged_refusal;
  p "keeping the damaged tensor is refused by validate_extents up front"
    (match keep_damaged_refusal with
    | Some (`Failure, msg) ->
        mentions msg (Tn.id replaced)
        && String.is_suffix msg ~suffix:"extends past the end of the file"
    | _ -> false);
  let load_refusal =
    match Persistence.load ~ctx ~mmap:true payload_path with
    | _ -> None
    | exception Failure msg -> Some (`Failure, msg)
  in
  p "appending save and load report the exact same refusal"
    (match (first_replace_refusal, load_refusal) with
    | Some (`Failure, m1), Some (`Failure, m2) -> String.equal m1 m2
    | _ -> false);
  (* Control: a non-appending save creates a fresh checkpoint without reading the old file. *)
  Persistence.save ~ctx ~appending:false (Set.singleton (module Tn) replaced) payload_path;
  let ctx_overwritten = Context.set_values ctx replaced [| 0.; 0. |] in
  let ctx_overwritten =
    Persistence.restore ~ctx:ctx_overwritten (Set.singleton (module Tn) replaced) payload_path
  in
  p "a non-appending save still overwrites the truncated file with a readable checkpoint"
    (Array.equal Float.equal (Context.get_values ctx_overwritten replaced) [| 30.; 40. |]);
  Stdlib.Sys.remove payload_path;

  (* An extent whose [data_start + offset + byte_length] would overflow signed [int] must still be
     refused by both [load] and an appending [save]. *)
  Stdio.printf "=== Appending onto a checkpoint with an overflowing payload extent ===\n";
  let overflow_path = tmp_path "overflow_extent" in
  Persistence.save ~ctx ~appending:false ~alignment:1
    (Set.singleton (module Tn) replaced)
    overflow_path;
  patch_header overflow_path ~pattern:"(offset 0)"
    ~with_:("(offset " ^ Int.to_string Int.max_value ^ ")");
  let overflow_bytes = Stdlib.In_channel.with_open_bin overflow_path Stdlib.In_channel.input_all in
  let overflow_append = save_refusal ~ctx ~appending:true [ replaced ] overflow_path in
  show_refusal overflow_append;
  p "appending save refuses an overflowing payload extent"
    (match overflow_append with
    | Some (`Failure, msg) ->
        mentions msg (Tn.id replaced)
        && String.is_suffix msg ~suffix:"extends past the end of the file"
    | _ -> false);
  p "the overflowing-extent file is left as it was"
    (String.equal
       (Stdlib.In_channel.with_open_bin overflow_path Stdlib.In_channel.input_all)
       overflow_bytes);
  let overflow_load =
    match Persistence.load ~ctx ~mmap:true overflow_path with
    | _ -> None
    | exception Failure msg -> Some (`Failure, msg)
  in
  p "load refuses the same overflowing payload extent"
    (match (overflow_append, overflow_load) with
    | Some (`Failure, m1), Some (`Failure, m2) -> String.equal m1 m2
    | _ -> false);
  Stdlib.Sys.remove overflow_path;

  Stdio.printf "=== Appending onto a checkpoint with an inconsistent payload size ===\n";
  let path = tmp_path "wrong_size" in
  let stored = Set.singleton (module Tn) replaced in
  let read_file () = Stdlib.In_channel.with_open_bin path Stdlib.In_channel.input_all in
  let write_checkpoint () = Persistence.save ~ctx ~appending:false ~alignment:1 stored path in
  let refusal expected check =
    match check () with
    | _ -> false
    | exception Failure msg ->
        (* gh-ocannl-2761: the refusal names the file as well as the tensor. *)
        mentions msg path && mentions msg (Tn.id replaced) && mentions msg expected
    | exception exn ->
        Stdio.eprintf "unexpected refusal: %s\n" (Stdlib.Printexc.to_string exn);
        false
  in
  write_checkpoint ();
  (* The payload is intact and the shorter declared extent still lies within the file. *)
  patch_header path ~pattern:"(byte_length 8)" ~with_:"(byte_length 4)";
  let corrupt = read_file () in
  let expected = "byte_length 4 does not match expected payload size 8" in
  p "metadata refuses the inconsistent byte_length from the header alone"
    (refusal expected (fun () -> Persistence.metadata path));
  p "load refuses the inconsistent byte_length before ingesting the payload"
    (refusal expected (fun () -> Persistence.load ~ctx ~prefix_namespace:"corrupt_size" path));
  p "restore refuses the inconsistent byte_length before ingesting the payload"
    (refusal expected (fun () -> Persistence.restore ~ctx stored path));
  let append = save_refusal ~ctx ~appending:true [] path in
  show_refusal append;
  p "appending save refuses the inconsistent byte_length before copying it"
    (match append with
    | Some (`Failure, msg) ->
        mentions msg path && mentions msg (Tn.id replaced) && mentions msg expected
    | _ -> false);
  p "the inconsistent-size file is left as it was" (String.equal (read_file ()) corrupt);
  write_checkpoint ();
  (* Two negatives would yield the same product as the valid shape. *)
  patch_header path ~pattern:"(dims (2))" ~with_:"(dims (-1 -2))";
  p "metadata refuses negative dimensions even when the product matches"
    (refusal "negative logical dimension" (fun () -> Persistence.metadata path));
  write_checkpoint ();
  patch_header path ~pattern:"(padding none)" ~with_:"(padding (((3 0)) 0))";
  p "metadata refuses padding that leaves a negative logical dimension"
    (refusal "negative logical dimension" (fun () -> Persistence.metadata path));
  write_checkpoint ();
  patch_header path ~pattern:"(padding none)" ~with_:"(padding (((-1 1)) 0))";
  p "metadata refuses negative padding even when the margins cancel"
    (refusal "negative padding" (fun () -> Persistence.metadata path));
  write_checkpoint ();
  let wrapping_dim = (1 lsl (Int.num_bits - 2)) + 2 in
  patch_header path ~pattern:"(dims (2))" ~with_:(Printf.sprintf "(dims (%d))" wrapping_dim);
  p "metadata refuses dimensions whose byte size would wrap to the recorded length"
    (refusal "payload size overflows" (fun () -> Persistence.metadata path));
  Stdlib.Sys.remove path
