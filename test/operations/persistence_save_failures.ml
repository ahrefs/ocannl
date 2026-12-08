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

   An appending save over an existing file that is not a valid checkpoint refuses with the reader's
   reason and closes the channel it opened to read that file. It used to close it only on success,
   leaking one descriptor per refused save. *)

let tmp_path name = Stdlib.Filename.temp_file ("ocannl_save_failures_" ^ name) ".ckpt"

(* A node holding [values], uploaded into [ctx] or (with [~upload:false]) left out of it. *)
let make_tn ?(upload = true) ctx ~id ~label values =
  let nd = Nd.create_array ~debug:"test" Ops.single ~dims:[| Array.length values |] ~padding:None in
  Nd.set_flat_values nd values;
  let tn, _init = Tn.create_from_padded ~id ~label ~ndarray:nd ~padding:None () in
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
  p_all "every attempt is refused by the header reader" refusals ~f:(function
    | Some (`Failure, msg) -> mentions msg "read_header: unexpected end of file (header length)"
    | _ -> false);
  in_leg ~leg:fd_leg "no attempt leaves a descriptor open" (fun label ->
      let after = Test_utils.Descriptors.count () in
      if after <> before then Stdio.eprintf "open descriptors: %d before, %d after\n" before after;
      p label (after = before));
  p "the truncated file is left as it was"
    (String.equal (Stdlib.In_channel.with_open_bin path Stdlib.In_channel.input_all) truncated);
  Stdlib.Sys.remove path
