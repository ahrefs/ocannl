open Base
module Tn = Ir.Tnode
module Nd = Ir.Ndarray
module Ops = Ir.Ops
module Persistence = Ocannl.Persistence
open Verdict.Claims

(* gh-ocannl-3217: a [Persistence.load] refused before its uploads registers no tensor, so that
   loading a good file with the same ids is not refused in turn, as a clash with what the first load
   left behind. It used to create the tensors one by one as it read them.

   Each damaged file below is a real checkpoint of two tensors whose second one alone is damaged, in
   the header's text: the first is what a load creating tensors as it goes leaves registered. The
   registry is weak, so whatever a refused load left there is looked up at once and held until the
   good file has been loaded: a clash then does not depend on the collector. *)

let tmp_path name = Stdlib.Filename.temp_file ("ocannl_load_failures_" ^ name) ".ckpt"
let first_key = (Tn.default_namespace, 0)
let second_key = ("aux", 1)
let first_values = [| 1.; 2.; 3. |]
let second_values = [| 4.; 5. |]

(* A neutral element no other number of the header is spelled like. *)
let neutral = 1234567.

let make_tn ctx (namespace, id) prec ~dims ~padding values =
  let nd = Nd.create_array ~debug:"test" prec ~dims ~padding in
  Nd.set_flat_values ?padding:(Option.map padding ~f:fst) nd values;
  let tn, _init =
    Tn.create_from_padded ~namespace ~id ~label:(Tn.Label.of_list [ "t" ]) ~ndarray:nd ~padding ()
  in
  (Context.from_host ctx tn nd, tn)

let write_checkpoint ~padded path =
  Tn.clear_registry ();
  let ctx = Context.cpu () in
  let ctx, first = make_tn ctx first_key Ops.single ~dims:[| 3 |] ~padding:None first_values in
  let dims, padding =
    if padded then ([| 4 |], Some ([| Ops.{ left = 1; right = 1 } |], neutral)) else ([| 2 |], None)
  in
  let ctx, second = make_tn ctx second_key Ops.int32 ~dims ~padding second_values in
  Persistence.save ~ctx ~appending:false (Set.of_list (module Tn) [ first; second ]) path;
  Tn.clear_registry ()

(* Copies the checkpoint [path] to [damaged] with its header's text edited; the payloads' offsets
   count from the end of the header, so its length may change. *)
let write_damaged path ~damaged edits =
  let header, payloads =
    Stdlib.In_channel.with_open_bin path (fun ic ->
        let len = Stdlib.input_binary_int ic in
        let header = Stdlib.really_input_string ic len in
        (header, Stdlib.In_channel.input_all ic))
  in
  let header =
    List.fold edits ~init:header ~f:(fun header (pattern, with_) ->
        (match String.substr_index_all header ~may_overlap:false ~pattern with
        | [ _ ] -> ()
        | sites -> fail (Printf.sprintf "%d sites to damage for %s" (List.length sites) pattern));
        String.substr_replace_first header ~pattern ~with_)
  in
  Stdlib.Out_channel.with_open_bin damaged (fun oc ->
      Stdlib.output_binary_int oc (String.length header);
      Stdlib.output_string oc header;
      Stdlib.output_string oc payloads)

let refusal f =
  match f () with
  | _ -> None
  | exception exn ->
      Stdio.eprintf "refused: %s\n" (Stdlib.Printexc.to_string exn);
      Some exn

let payloads_read () =
  let mapped, decoded = Nd.ingestion_counts () in
  mapped + decoded

(* Loads a checkpoint damaged by [edits], then the good one, claiming [expected] of the refusal and
   of the number of payloads read before it. *)
let refused_then_retried ~what ~padded ~edits ~claim ~expected =
  Stdio.printf "=== %s ===\n" what;
  let path = tmp_path "good" and damaged = tmp_path "damaged" in
  Exn.protect
    ~finally:(fun () ->
      Stdlib.Sys.remove path;
      Stdlib.Sys.remove damaged)
    ~f:(fun () ->
      write_checkpoint ~padded path;
      write_damaged path ~damaged edits;
      let ctx = Context.cpu () in
      let read_before = payloads_read () in
      let refused = refusal (fun () -> Persistence.load ~ctx damaged) in
      let left =
        List.filter_map [ first_key; second_key ] ~f:(fun (namespace, id) ->
            Tn.find_namespaced ~namespace ~id)
      in
      p claim
        (match refused with
        | Some exn -> expected ~damaged ~read:(payloads_read () - read_before) exn
        | None -> false);
      p_empty "the refused load leaves no tensor registered" ~over:[ first_key; second_key ] left;
      (match Persistence.load ~ctx path with
      | ctx, loaded ->
          let values (namespace, id) =
            Option.map (Tn.find_namespaced ~namespace ~id) ~f:(Context.get_values ctx)
          in
          let holds key want =
            Option.value_map (values key) ~default:false ~f:(Array.equal Float.equal want)
          in
          p "the good file with the same ids then loads its values"
            (Set.length loaded = 2 && holds first_key first_values && holds second_key second_values)
      | exception Failure msg ->
          Stdio.eprintf "%s\n" msg;
          fail "the good file with the same ids was refused");
      ignore (Stdlib.Sys.opaque_identity left : Tn.t list))

let named_after ~damaged msg = String.is_prefix msg ~prefix:("checkpoint " ^ damaged ^ ": ")

let () =
  (* The margins are filled before the payload is decoded, and [int32] cannot hold this neutral. *)
  refused_then_retried ~what:"A second payload that cannot be read" ~padded:true
    ~edits:[ ("1234567.", "1.0e+300") ]
    ~claim:"the load is refused while reading the second payload"
    ~expected:(fun ~damaged:_ ~read -> function
      | Nd.Unrepresentable_integer_value _ -> read = 2 | _ -> false);

  refused_then_retried ~what:"A second tensor whose namespace is no identifier" ~padded:false
    ~edits:[ ("(namespace aux)", "(namespace not-ok)") ]
    ~claim:"the load is refused with the header, naming the file"
    ~expected:(fun ~damaged ~read -> function
      | Failure msg ->
          read = 0 && named_after ~damaged msg
          && String.is_substring msg ~substring:"invalid namespace not-ok"
      | _ -> false);

  (* An empty payload, so that reading it succeeds: only a node of these dimensions is refused. *)
  let large_models = Utils.settings.large_models in
  Utils.settings.large_models <- false;
  refused_then_retried ~what:"A second tensor past the int32 index range" ~padded:false
    ~edits:[ ("(dims (2))", "(dims (0 3000000000))"); ("(byte_length 8)", "(byte_length 0)") ]
    ~claim:"the load is refused before any payload is read, naming the file"
    ~expected:(fun ~damaged ~read -> function
      | Utils.User_error msg ->
          read = 0 && named_after ~damaged msg
          && String.is_substring msg ~substring:"exceed the int32 index range"
      | _ -> false);
  Utils.settings.large_models <- large_models;

  Stdio.printf "=== The other readers of a header with that namespace ===\n";
  let path = tmp_path "good" and damaged = tmp_path "damaged" in
  write_checkpoint ~padded:false path;
  write_damaged path ~damaged [ ("(namespace aux)", "(namespace not-ok)") ];
  let ctx = Context.cpu () in
  let none = Set.empty (module Tn) in
  p_all "metadata, restore and an appending save refuse it with a Failure naming the file"
    [
      (fun () -> ignore (Persistence.metadata damaged : (string * string) list));
      (* [check_metadata] makes a restore of no tensors read the header. *)
      (fun () -> ignore (Persistence.restore ~ctx ~check_metadata:ignore none damaged : Context.t));
      (fun () -> Persistence.save ~ctx ~appending:true none damaged);
    ]
    ~f:(fun read ->
      match refusal read with Some (Failure msg) -> named_after ~damaged msg | _ -> false);
  Stdlib.Sys.remove path;
  Stdlib.Sys.remove damaged
