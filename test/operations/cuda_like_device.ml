(* gh-ocannl-2666: what CUDA and HIP share of a device's opening ([Ir.Cuda_like_device]) and of the
   copies to, from and between devices ([Ir.Cuda_like_transfer]), over a fake driver.

   [device_open_race] opens real devices from two domains, and every GPU test copies. Here each
   driver call and each function the backend supplies is one event, in order, and can fail on
   demand. Not covered, because they are the backends' own: what a [dev] record reads, HIP's
   tolerance of a refused [printf] limit, and CUDA's page-locking of host arrays. *)

open Base
open Verdict.Claims
module Fake = Cuda_like_fake_driver
module BI = Ir.Backend_intf
module Ops = Ir.Ops

let merge = BI.merge_buffer_pool_id

exception Foreign

module Setup () = struct
  module Driver = Fake.Make ()
  module Slab = Ir.Cuda_like_slab.Make (Driver.Backend)
  module Device = Ir.Backend_impl.Device (Driver.Device_types) (Slab)
  module Transfer = Ir.Cuda_like_transfer.Make (Driver.Backend) (Slab)

  let events : string list ref = ref []
  let at_event : (string -> unit) ref = ref (fun _ -> ())

  let event name =
    events := name :: !events;
    !at_event name

  let () = Driver.on_call := fun c -> event (Fake.call_name c)
  let device_count = ref 2
  let fifo_size : int option ref = ref None

  module Devices =
    Ir.Cuda_like_device.Make (Driver.Backend) (Slab)
      (struct
        let num_devices () =
          event "count";
          !device_count

        (* The context of an ordinal, so that a device given another's shows. *)
        let connect ~ordinal =
          event (Printf.sprintf "connect %d" ordinal);
          Driver.dev (10 + ordinal)

        let printf_fifo_key = "fake_printf_fifo_size"

        let printf_fifo_size () =
          event "read the size";
          !fifo_size

        let set_printf_fifo_size size = event (Printf.sprintf "set %d" size)
        let before_stream () = event "before the stream"
      end)

  (** Runs [f] with [at] at every event, and answers its outcome and the events. *)
  let step ?(at = fun _ -> ()) f =
    events := [];
    at_event := at;
    let outcome = Result.try_with f in
    at_event := Fn.const ();
    (outcome, List.rev !events)

  let open_ ?at ordinal = step ?at (fun () -> Devices.get_device ~ordinal)
  let opened () = List.length (Devices.open_devices ())
end

let show (_, events) () = String.concat ~sep:"; " events
let events_are (_, events) = List.equal String.equal events
let ok (outcome, _) = Result.is_ok outcome

(* For every claim of success: the events alone would also match a step that raised after the last
   of them. *)
let succeeds_with r events = ok r && events_are r events
let raises_with (outcome, _) f = match outcome with Ok _ -> false | Error exn -> f exn
let is_foreign = function Foreign -> true | _ -> false
let raise_at name at = if String.equal name at then raise Foreign
let count (_, events) name = List.count events ~f:(String.equal name)

let while_logging f =
  Utils.settings.debug_log_from_routines <- true;
  Utils.settings.log_level <- 2;
  Exn.protect ~f ~finally:(fun () -> Utils.settings.debug_log_from_routines <- false)

let opening () =
  case "a first and a second opening" (fun () ->
      let open Setup () in
      let first = open_ 1 in
      p "opening connects, prepares, then creates the device's stream" ~detail:(show first)
        (succeeds_with first [ "count"; "connect 1"; "before the stream"; "create stream 101" ]);
      let again = open_ 1 in
      p "opening again answers the same device and calls nothing" ~detail:(show again)
        (succeeds_with again [ "count" ]
        &&
        match (fst first, fst again) with
        | Ok a, Ok b -> phys_equal a b && a.ordinal = 1 && a.runner = 101 && a.dev.context = 11
        | _ -> false);
      let other = open_ 0 in
      p "another ordinal is another device, and both are listed as open" ~detail:(show other)
        (match (fst first, fst other) with
        | Ok a, Ok b ->
            b.runner = 102 && a.device_id <> b.device_id
            && List.equal phys_equal
                 (List.sort (Devices.open_devices ()) ~compare:(fun x y ->
                      Int.compare x.ordinal y.ordinal))
                 [ b; a ]
        | _ -> false));

  case "no such device" (fun () ->
      let open Setup () in
      p_all ~min:3 "an ordinal the driver does not have is refused by name, and nothing is opened"
        [ -1; 2; 7 ] ~f:(fun ordinal ->
          let r = open_ ordinal in
          events_are r [ "count" ]
          && raises_with r (function
            | Invalid_argument message ->
                String.equal message
                  (Printf.sprintf "Exec_as_fake.get_device %d: not enough devices" ordinal)
            | _ -> false));
      device_count := 0;
      let r = open_ 0 in
      p "with no device at all the backend is unavailable" ~detail:(show r)
        (raises_with r (function
          | BI.Backend_unavailable { backend = "fake"; detail } ->
              String.equal detail "the driver reports no FAKE devices"
          | _ -> false)))

let printf_size () =
  case "the printf buffer" (fun () ->
      let sized size f =
        let open Setup () in
        fifo_size := size;
        let opening () =
          let outcome, events = open_ 0 in
          (Result.map outcome ~f:(fun _ -> ()), events)
        in
        f (opening ()) opening opened
      in
      while_logging (fun () ->
          sized (Some 4096) (fun r _ _ ->
              p "a configured size is set before the stream is created" ~detail:(show r)
                (succeeds_with r
                   [
                     "count";
                     "connect 0";
                     "read the size";
                     "set 4096";
                     "before the stream";
                     "create stream 101";
                   ]));
          sized None (fun r _ _ ->
              p "with none configured the driver's own is kept" ~detail:(show r)
                (succeeds_with r
                   [
                     "count"; "connect 0"; "read the size"; "before the stream"; "create stream 101";
                   ]));
          p_all ~min:2 "a size that is not positive is refused by its key, at every opening"
            [ 0; -5 ] ~f:(fun size ->
              sized (Some size) (fun r again opened ->
                  List.for_all
                    [ r; again () ]
                    ~f:(fun r ->
                      events_are r [ "count"; "connect 0"; "read the size" ]
                      && raises_with r (function
                        | Utils.Invalid_config_value { key = "fake_printf_fifo_size"; value; _ } ->
                            String.equal value (Int.to_string size)
                        | _ -> false))
                  && opened () = 0)));
      sized (Some 4096) (fun r _ _ ->
          p "without routine logging the size is not even read" ~detail:(show r)
            (ok r && count r "read the size" = 0)))

let failures () =
  case "a failed opening" (fun () ->
      while_logging (fun () ->
          (* The step that fails, and whether the retry sets the size again. *)
          p_all ~min:6 "a failure at any step opens nothing, and the next call opens the device"
            [
              ("count", true);
              ("connect 0", true);
              ("read the size", true);
              ("set 4096", true);
              ("before the stream", false);
              ("create stream 101", false);
            ]
            ~f:(fun (failing, sets_again) ->
              let open Setup () in
              fifo_size := Some 4096;
              let failed = open_ 0 ~at:(raise_at failing) in
              let none_open = opened () = 0 in
              let retried = open_ 0 in
              let good =
                raises_with failed is_foreign && none_open && ok retried
                && count retried "create stream 101" = 1
                && Bool.equal (count retried "set 4096" = 1) sets_again
                && opened () = 1
              in
              if not good then Stdio.eprintf "%s: %s\n" failing (show retried ());
              good)))

let domains () =
  (* A mutex refuses a second lock by its owner, so a table lock held at the step, or a lock shared
     by the two ordinals, would make the inner opening raise. *)
  p_all ~min:6 "another ordinal can be opened from inside every step of an opening"
    [ "count"; "connect 0"; "read the size"; "set 4096"; "before the stream"; "create stream 101" ]
    ~f:(fun step_name ->
      let open Setup () in
      fifo_size := Some 4096;
      let inner = ref None in
      let at name =
        if String.equal name step_name && Option.is_none !inner then (
          inner := Some (Error Foreign);
          inner := Some (Result.try_with (fun () -> Devices.get_device ~ordinal:1)))
      in
      let outer = while_logging (fun () -> open_ 0 ~at) in
      match (fst outer, !inner) with
      | Ok zero, Some (Ok one) ->
          zero.ordinal = 0 && one.ordinal = 1
          && List.for_all [ zero; one ] ~f:(List.mem (Devices.open_devices ()) ~equal:phys_equal)
      | _ -> false);

  case "a peer" (fun () ->
      let open Setup () in
      let peer_asked = Atomic.make false and peer = ref None in
      let main = Stdlib.Domain.self () in
      let at name =
        if phys_equal (Stdlib.Domain.self () :> int) (main :> int) then (
          if String.equal name "connect 0" && Option.is_none !peer then (
            peer := Some (Stdlib.Domain.spawn (fun () -> Devices.get_device ~ordinal:0));
            while not (Atomic.get peer_asked) do
              Stdlib.Domain.cpu_relax ()
            done;
            (* Not needed for the claim to hold: time for a peer that does not wait to connect. *)
            Unix.sleepf 0.1))
        else if String.equal name "count" then Atomic.set peer_asked true
      in
      let r = open_ 0 ~at in
      let theirs = Option.map !peer ~f:Stdlib.Domain.join in
      p "a peer that asks for an ordinal being opened waits, and gets the same device"
        ~detail:(show r)
        (match (fst r, theirs) with
        | Ok ours, Some theirs ->
            phys_equal ours theirs
            && List.count !events ~f:(String.is_prefix ~prefix:"connect") = 1
            && List.count !events ~f:(String.is_prefix ~prefix:"create") = 1
        | _ -> false))

let constant tn_id =
  BI.Constant_key.Shared
    (Ir.Tnode.Create.node (Ir.Tnode.Default Ops.single) ~id:tn_id
       ~label:(Ir.Tnode.Label.of_string "constant")
       ~unpadded_dims:(lazy [| 1 |])
       ~padding:(lazy None)
       ())

(* Not inlined, so that no frame of the caller holds the module whose table keeps the device. *)
let[@inline never] dropped_device calls =
  let open Setup () in
  let device = Devices.get_device ~ordinal:0 in
  (Driver.on_call := fun c -> calls := Fake.call_name c :: !calls);
  Gc_witness.witness device

let open_device () =
  case "an open device" (fun () ->
      let open Setup () in
      let device = Devices.get_device ~ordinal:0 in
      let await () = step (fun () -> Devices.await device) in
      let quiet = await () and logged = while_logging await in
      p "awaiting a device waits for its stream" ~detail:(show quiet)
        (succeeds_with quiet [ "current 10"; "synchronize 101" ]);
      p "while routines log it waits for the context" ~detail:(show logged)
        (succeeds_with logged [ "current 10"; "synchronize the context" ]);
      let memory = step (fun () -> Devices.get_free_and_total_memory device) in
      p "the memory query is of the device asked about" ~detail:(show memory)
        (succeeds_with memory [ "current 10"; "query" ]
        &&
        match fst memory with
        | Ok (Some (free, total)) -> free = Driver.free_memory && total = Driver.total_memory
        | _ -> false);
      List.iter [ 3; 5; 6 ] ~f:(fun pool_id -> Slab.alloc_pool device ~pool_id ~size_in_bytes:8);
      List.iter
        [ (901, 5, 0); (902, 3, 0); (903, 5, 4) ]
        ~f:(fun (id, pool_id, offset) ->
          Hashtbl.set device.constant_buffer_cache ~key:(constant id) ~data:{ BI.pool_id; offset });
      let r = step (fun () -> Devices.finalize device) in
      p "finalizing waits for the device, then frees each constant slab once and no other"
        ~detail:(show r)
        (succeeds_with r [ "current 10"; "synchronize the context"; "free #1"; "free #2" ]
        && Slab.has_pool device ~pool_id:6));

  case "a dropped device" (fun () ->
      let calls = ref [] in
      let device = dropped_device calls in
      let gone = Gc_witness.reclaimed device in
      p "a collected device was finalized"
        ~detail:(fun () -> String.concat ~sep:"; " (List.rev !calls))
        (gone
        && List.equal String.equal (List.rev !calls) [ "current 10"; "synchronize the context" ]))

let host prec cells = Ir.Ndarray.create_array ~debug:"host" prec ~dims:[| cells |] ~padding:None

let precisions =
  [ (Ops.byte, 1); (Ops.half, 2); (Ops.bfloat16, 2); (Ops.single, 4); (Ops.double, 8) ]

let node id cells =
  Ir.Tnode.Create.node (Ir.Tnode.Default Ops.single) ~id
    ~label:(Ir.Tnode.Label.of_string "moved")
    ~unpadded_dims:(lazy [| cells |])
    ~padding:(lazy None)
    ()

let transfers () =
  case "host copies" (fun () ->
      let open Setup () in
      let device = Devices.get_device ~ordinal:1 in
      let ctx = Device.make_context device in
      Slab.alloc_pool device ~pool_id:3 ~size_in_bytes:256;
      let plain copy = copy () in
      p_all ~min:5 "a copy moves the whole array, at an offset equal to its own size too" precisions
        ~f:(fun (prec, width) ->
          let bytes = 6 * width in
          List.for_all [ 0; bytes ] ~f:(fun offset ->
              let loc = { BI.pool_id = 3; offset } in
              let up =
                step (fun () ->
                    Transfer.from_host ~around:plain ~dst:ctx ~dst_loc:loc (host prec 6))
              in
              let down = step (fun () -> Transfer.to_host ~src:ctx ~src_loc:loc (host prec 6)) in
              succeeds_with up
                [ "current 11"; Printf.sprintf "stream 101: host to #1+%d, %d B" offset bytes ]
              && succeeds_with down
                   [ "current 11"; Printf.sprintf "stream 101: #1+%d to host, %d B" offset bytes ]));
      let around copy =
        event "pin";
        copy ();
        event "wait"
      in
      let upload pool_id =
        step (fun () ->
            Transfer.from_host ~around ~dst:ctx ~dst_loc:{ BI.pool_id; offset = 0 }
              (host Ops.single 2))
      in
      let r = upload 3 in
      p "the backend's part runs around the copy, inside the device's context" ~detail:(show r)
        (succeeds_with r [ "current 11"; "pin"; "stream 101: host to #1+0, 8 B"; "wait" ]);
      let missing = upload 4 in
      let missing_down =
        step (fun () ->
            Transfer.to_host ~src:ctx ~src_loc:{ BI.pool_id = 4; offset = 0 } (host Ops.single 2))
      in
      p "a location without a slab is refused before anything is pinned or copied"
        ~detail:(show missing)
        ((not (ok missing))
        && events_are missing [ "current 11" ]
        && (not (ok missing_down))
        && events_are missing_down [ "current 11" ]));

  case "device copies" (fun () ->
      let open Setup () in
      let near = Devices.get_device ~ordinal:0 in
      let far = Devices.get_device ~ordinal:1 in
      let near_ctx = Device.make_context near and far_ctx = Device.make_context far in
      Slab.alloc_pool near ~pool_id:3 ~size_in_bytes:64;
      Slab.alloc_pool near ~pool_id:4 ~size_in_bytes:64;
      Slab.alloc_pool far ~pool_id:3 ~size_in_bytes:64;
      let loc pool_id offset = { BI.pool_id; offset } in
      let copy ?(cells = 2) ?(src = near_ctx) ?(src_pool = 3) ?dst_loc into_merge_buffer =
        step (fun () ->
            Transfer.device_to_device (node 911 cells) ~into_merge_buffer ~dst_loc ~dst:near_ctx
              ~src_loc:(loc src_pool 16) ~src)
      in
      let within = copy No ~dst_loc:(loc 4 24) in
      p "a copy within a device is queued on its stream" ~detail:(show within)
        (succeeds_with within [ "current 10"; "stream 101: #1+16 to #2+24, 8 B" ]);
      let across = copy No ~dst_loc:(loc 4 24) ~src:far_ctx in
      p "one between devices runs on the destination's stream and names each end's device"
        ~detail:(show across)
        (succeeds_with across [ "current 10"; "stream 101: #3+16 of 11 to #2+24 of 10, 8 B" ]);
      let nowhere = copy No in
      p "a copy to nowhere is refused in the backend's name" ~detail:(show nowhere)
        (events_are nowhere []
        && raises_with nowhere (function
          | Invalid_argument message ->
              String.equal message "Fake_backend.device_to_device: missing dst_loc"
          | _ -> false));
      let unsourced = copy Copy ~src_pool:9 in
      p "a copy from a missing slab allocates no merge buffer" ~detail:(show unsourced)
        ((not (ok unsourced)) && events_are unsourced [] && not (Slab.has_pool near ~pool_id:merge));
      let first = copy Copy in
      p "a first merge copy allocates the merge slab" ~detail:(show first)
        (succeeds_with first
           [ "current 10"; "current 10"; "alloc 8"; "stream 101: #1+16 to #4+0, 8 B" ]);
      let smaller = copy Copy ~cells:1 and same = copy Copy ~dst_loc:(loc 4 24) in
      p "one that fits reuses it, whatever location it is given" ~detail:(show same)
        (succeeds_with smaller [ "current 10"; "stream 101: #1+16 to #4+0, 4 B" ]
        && succeeds_with same [ "current 10"; "stream 101: #1+16 to #4+0, 8 B" ]);
      let larger = copy Copy ~cells:3 ~src:far_ctx in
      p "a larger one replaces it first" ~detail:(show larger)
        (succeeds_with larger
           [
             "current 10";
             "current 10";
             "free #4";
             "alloc 12";
             "stream 101: #3+16 of 11 to #5+0 of 10, 12 B";
           ]);
      near.merge_buffer := None;
      let unclaimed = copy Copy ~cells:3 in
      p "a merge slab whose claim was dropped is not copied into" ~detail:(show unclaimed)
        (List.mem (snd unclaimed) "alloc 12" ~equal:String.equal
        && String.is_suffix (List.last_exn (snd unclaimed)) ~suffix:"to #6+0, 12 B"))

let () =
  (* Stated here, for a run whose environment turns it on. *)
  Utils.settings.debug_log_from_routines <- false;
  opening ();
  printf_size ();
  failures ();
  domains ();
  open_device ();
  transfers ()
