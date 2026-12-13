(* gh-ocannl-2791: two values a link or a transfer reads were plain [lazy] suspensions, and a domain
   forcing a suspension another domain is still forcing raises [Lazy.Undefined]. [Context] is not a
   concurrent interface (the boundary beside [Context.link]), but the backend state several domains
   do reach below it is hardened, and these two are part of it.

   1. The host timing environment ([Utils.macos_timing_environment]), which the cc and Metal timing
   identities both read. Four domains released together ask for it while the first [ioreg] query is
   still running (tens of milliseconds): every one must get the same answer and none may raise.
   Hosts without [ioreg] answer at once with nothing to race, so the claim skips there.

   2. A node's size on a device-to-device transfer, once a per-node suspension. The transfers read
   [Tn.size_in_bytes_peek]: a node caches no separate byte count, and the dims, padding and
   precision the peek reads were forced when the contexts compiled the node, so the size leaves two
   domains nothing to race on. What is left to pin is that a copy between two contexts holding the
   node (the transfer-routine path) sized that way moves the values. Runs on the selected
   backend. *)

open Base
open Ocannl
open Operation.DSL_modules
open Verdict.Claims

let timing_environment_race () =
  let domains = 4 in
  let ready = Atomic.make 0 and go = Atomic.make false in
  let spawned =
    List.init domains ~f:(fun _ ->
        Stdlib.Domain.spawn (fun () ->
            Atomic.incr ready;
            while not (Atomic.get go) do
              Stdlib.Domain.cpu_relax ()
            done;
            Result.try_with Utils.macos_timing_environment))
  in
  while Atomic.get ready < domains do
    Stdlib.Domain.cpu_relax ()
  done;
  Atomic.set go true;
  let results = List.map spawned ~f:Stdlib.Domain.join in
  let show = function
    | Ok None -> "none"
    | Ok (Some (host, build)) -> host ^ "/" ^ Option.value build ~default:"-"
    | Error exn -> "raised " ^ Exn.to_string exn
  in
  List.iteri results ~f:(fun i r ->
      Stdio.eprintf "timing environment, domain %d: %s (not part of the golden)\n%!" i (show r));
  results

let same_answer ~first = function
  | Ok answer ->
      Option.equal
        (fun (h1, b1) (h2, b2) -> String.equal h1 h2 && Option.equal String.equal b1 b2)
        answer first
  | Error _ -> false

let device_to_device_copy () =
  let%op t = [ 1.; 2.; 3. ] + [ 10.; 20.; 30. ] in
  let src = Train.forward_once (Context.auto ()) t in
  let dst = Context.copy ~src ~dst:(Context.auto ()) t.Tensor.value in
  let src = Context.set_values src t.Tensor.value [| 100.; 200.; 300. |] in
  (* Both contexts hold the node now: this copy is a device-to-device transfer. *)
  let dst = Context.copy ~src ~dst t.Tensor.value in
  (Context.backend_name dst, Context.get_values dst t.Tensor.value)

let () =
  let macos =
    Verdict.leg ~aggregation:`Environment
      ~when_:(Stdlib.Sys.file_exists "/usr/sbin/ioreg")
      ~on:"no-ioreg" ()
  in
  in_leg ~leg:macos
    "four domains asking for the host timing environment at once all get the same answer, and none \
     raises" (fun label ->
      let results = timing_environment_race () in
      match results with
      | Ok first :: _ -> p_all label results ~f:(same_answer ~first)
      | _ -> p label false);
  let backend, copied = device_to_device_copy () in
  Stdio.eprintf "backend: %s (not part of the golden)\n%!" backend;
  p_all2 "a device-to-device copy moves the source's values" copied [| 100.; 200.; 300. |]
    ~f:Float.equal
