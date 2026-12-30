(* gh-ocannl-2666: the slab allocator CUDA and HIP share ([Ir.Cuda_like_slab]), over a fake driver.

   The hardware tests ([gpu_resource_fault_injection], [slab_pools_race], [device_memory_refused])
   run the same code over the real bindings. Here every driver call, fault point and graph callback
   is one event, in order, and can fail on demand. From inside each event the test reads the slab:
   the table's mutex refuses a second lock by its owner, so an event that ran while the slab held it
   shows as a read that raised. *)

open Base
open Verdict.Claims
module Fake = Cuda_like_fake_driver
module FI = Ir.Resource_fault_injection
module BI = Ir.Backend_intf
module SO = Ir.Schedule_outcome

let merge = BI.merge_buffer_pool_id

type seen = { name : string; merge_held : bool; used : int; read_raised : string option }
(** One event, and what the slab answered from inside it. *)

(* Every event of every case below, newest first. *)
let all_seen : seen list ref = ref []
let point point = "at " ^ Sexp.to_string (FI.sexp_of_point point)

let call_name : Fake.call -> string = function
  | Set_current context -> Printf.sprintf "current %d" context
  | Query_memory -> "query"
  | Alloc { size_in_bytes } -> Printf.sprintf "alloc %d" size_in_bytes
  | Free ptr -> Printf.sprintf "free #%d" ptr
  | Memset { stream; ptr; offset; length } ->
      Printf.sprintf "memset stream %d #%d+%d for %d" stream ptr offset length

let stale_writer =
  lazy
    (Ir.Tnode.Create.node (Ir.Tnode.Default Ir.Ops.single) ~id:571
       ~label:(Ir.Tnode.Label.of_string "stale merge writer")
       ~unpadded_dims:(lazy [| 1 |])
       ~padding:(lazy None)
       ())

module Setup () = struct
  module Driver = Fake.Make ()
  module Slab = Ir.Cuda_like_slab.Make (Driver.Backend)
  module Device = Ir.Backend_impl.Device (Driver.Device_types) (Slab)

  let device = Device.make_device 1 10 ~ordinal:0
  let events : seen list ref = ref []

  (* What the current step does at an event besides recording it: raise, or use the slab. *)
  let at_event : (string -> unit) ref = ref (fun _ -> ())

  let event name =
    let seen =
      match (Slab.has_pool device ~pool_id:merge, Slab.used_memory device) with
      | merge_held, used -> { name; merge_held; used; read_raised = None }
      | exception exn ->
          { name; merge_held = false; used = -1; read_raised = Some (Exn.to_string exn) }
    in
    events := seen :: !events;
    all_seen := seen :: !all_seen;
    !at_event name

  (* Once each, as a backend registers its callback. *)
  let () =
    (Driver.on_call := fun c -> event (call_name c));
    Slab.set_on_invalidate_merge_slab (fun d ->
        event (Printf.sprintf "graphs of device %d" (d.device_id - device.device_id)))

  (** Runs [f] with [at] at every event, and answers its outcome and the events it made. *)
  let step ?(at = fun _ -> ()) f =
    events := [];
    at_event := at;
    let outcome = Result.try_with (fun () -> FI.with_callback (fun pt -> event (point pt)) ~f) in
    at_event := Fn.const ();
    (outcome, List.rev !events)

  let alloc ?at ?(device = device) pool_id size_in_bytes =
    step ?at (fun () -> Slab.alloc_pool device ~pool_id ~size_in_bytes)

  let free ?at ?(device = device) pool_id =
    step ?at (fun () -> (Option.value_exn Slab.free_pool) device ~pool_id)

  let resolve ?(device = device) ?(offset = 0) pool_id =
    match Slab.resolve_pool device { BI.pool_id; offset } with
    | ptr -> Some ptr.id
    | exception _ -> None

  let seed_writer () = device.updating_for_merge_buffer <- Some (Lazy.force stale_writer, None)
  let writer_seeded () = Option.is_some device.updating_for_merge_buffer

  (** The merge claims: the slab's pointer and requested size, and the device's own three. *)
  let merge_is ~ptr ~used ~capacity ~writer =
    Option.equal Int.equal (resolve merge) ptr
    && Slab.used_memory device = used
    && Bool.equal
         (Option.equal BI.equal_buffer_loc !(device.merge_buffer)
            (Some { BI.pool_id = merge; offset = 0 }))
         (capacity > 0)
    && Bool.equal (Option.is_none !(device.merge_buffer)) (capacity = 0)
    && device.merge_buffer_capacity = capacity
    && Bool.equal (writer_seeded ()) writer
end

let names = List.map ~f:(fun seen -> seen.name)
let ok (outcome, _) = Result.is_ok outcome
let show events () = String.concat ~sep:"; " (names events)
let events_are (_, events) expected = List.equal String.equal (names events) expected
let raises_with (outcome, _) f = match outcome with Ok () -> false | Error exn -> f exn
let refused status message = Fake.Driver_error { status; message }
let raise_at name exn at = if String.equal name at then raise exn

let () =
  case "replacing the merge slab" (fun () ->
      let open Setup () in
      let first = alloc merge 16 in
      p "a first merge allocation calls no graph callback and frees nothing"
        ~detail:(show (snd first))
        (ok first
        && events_are first [ "current 1"; point Merge_slab_before_allocate; "alloc 16" ]
        && merge_is ~ptr:(Some 1) ~used:16 ~capacity:16 ~writer:false);
      seed_writer ();
      let grown = alloc merge 32 in
      p "replacing it drops the graphs, frees the old slab, then allocates the new one"
        ~detail:(show (snd grown))
        (ok grown
        && events_are grown
             [
               "current 1";
               "graphs of device 0";
               point Gpu_slab_before_free;
               "free #1";
               point Gpu_slab_freed;
               point Merge_slab_before_allocate;
               "alloc 32";
             ]);
      p "the replacement commits its pointer, size, location and capacity, and clears the writer"
        (merge_is ~ptr:(Some 2) ~used:32 ~capacity:32 ~writer:false);
      let through_graphs, after =
        List.split_while (snd grown) ~f:(fun seen -> not (String.is_prefix seen.name ~prefix:"at "))
      in
      p_all ~min:2 "the old slab is held and counted until the graphs are dropped" through_graphs
        ~f:(fun seen -> seen.merge_held && seen.used = 16);
      p_all ~min:5 "and is gone from the table and the count from then on" after ~f:(fun seen ->
          (not seen.merge_held) && seen.used = 0);
      seed_writer ();
      let other = alloc 1 8 in
      let replaced = alloc 1 9 in
      p "another pool runs neither the graph callback nor the merge fault point"
        ~detail:(show (snd other @ snd replaced))
        (ok other && ok replaced
        && events_are other [ "current 1"; "alloc 8" ]
        && events_are replaced
             [ "current 1"; point Gpu_slab_before_free; "free #3"; point Gpu_slab_freed; "alloc 9" ]
        );
      p "and leaves the merge claims alone"
        (merge_is ~ptr:(Some 2) ~used:(32 + 9) ~capacity:32 ~writer:true);
      let regrown = alloc merge 64 in
      p "a second replacement drops the graphs again"
        ~detail:(show (snd regrown))
        (ok regrown
        && events_are regrown
             [
               "current 1";
               "graphs of device 0";
               point Gpu_slab_before_free;
               "free #2";
               point Gpu_slab_freed;
               point Merge_slab_before_allocate;
               "alloc 64";
             ]
        && merge_is ~ptr:(Some 5) ~used:(64 + 9) ~capacity:64 ~writer:false));

  case "a graph callback that raises" (fun () ->
      let open Setup () in
      ignore (alloc merge 16);
      seed_writer ();
      let failed = alloc merge 32 ~at:(raise_at "graphs of device 0" (Failure "graphs")) in
      p "a graph callback that raises leaves the old slab and every merge claim in place"
        ~detail:(show (snd failed))
        (raises_with failed (function Failure m -> String.equal m "graphs" | _ -> false)
        && events_are failed [ "current 1"; "graphs of device 0" ]
        && merge_is ~ptr:(Some 1) ~used:16 ~capacity:16 ~writer:true));

  case "a refused free" (fun () ->
      let open Setup () in
      ignore (alloc 1 8);
      let is_refusal = function Fake.Driver_error _ -> true | _ -> false in
      let first = free 1 ~at:(raise_at "free #1" (refused Invalid_value "fake_free")) in
      let kept = Option.equal Int.equal (resolve 1) (Some 1) && Slab.used_memory device = 8 in
      let retry = free 1 in
      let again = free 1 in
      p "a slab whose free the driver refuses stays held and counted, and a retry frees it once"
        ~detail:(show (List.concat_map [ first; retry; again ] ~f:snd))
        (raises_with first is_refusal && kept && ok retry
        && events_are retry [ point Gpu_slab_before_free; "free #1"; point Gpu_slab_freed ]
        && Option.is_none (resolve 1)
        && Slab.used_memory device = 0
        && ok again && events_are again []);
      ignore (alloc merge 16);
      seed_writer ();
      let merge_refused =
        alloc merge 32 ~at:(raise_at "free #2" (refused Invalid_value "fake_free"))
      in
      p "a refused free in a merge replacement keeps the old slab but none of the merge claims"
        ~detail:(show (snd merge_refused))
        (raises_with merge_refused is_refusal
        && merge_is ~ptr:(Some 2) ~used:16 ~capacity:0 ~writer:false);
      let retried = alloc merge 32 in
      p "and the retry drops the graphs again, frees the old slab once and commits the new one"
        ~detail:(show (snd retried))
        (ok retried
        && events_are retried
             [
               "current 1";
               "graphs of device 0";
               point Gpu_slab_before_free;
               "free #2";
               point Gpu_slab_freed;
               point Merge_slab_before_allocate;
               "alloc 32";
             ]
        && merge_is ~ptr:(Some 3) ~used:32 ~capacity:32 ~writer:false));

  case "a competing install" (fun () ->
      let open Setup () in
      ignore (alloc merge 16);
      let competing = ref true in
      let at name =
        if String.equal name "free #1" && !competing then (
          competing := false;
          Slab.alloc_pool device ~pool_id:merge ~size_in_bytes:8;
          raise (refused Invalid_value "fake_free"))
      in
      let lost = alloc merge 32 ~at in
      p "a slab installed while the old one's free is refused is not replaced by the old one"
        ~detail:(show (snd lost))
        ((not (ok lost)) && merge_is ~ptr:(Some 2) ~used:8 ~capacity:8 ~writer:false));

  case "an exception past the free" (fun () ->
      let open Setup () in
      ignore (alloc 1 8);
      let raised = free 1 ~at:(raise_at (point Gpu_slab_freed) (Failure "hook")) in
      let retry = free 1 in
      p "an exception after a successful free leaves nothing held, and a retry frees nothing"
        ~detail:(show (snd raised @ snd retry))
        ((not (ok raised))
        && Option.is_none (resolve 1)
        && Slab.used_memory device = 0
        && ok retry && events_are retry []));

  p_all ~min:2 "a replacement that fails after the free leaves no merge slab and no claim"
    [ point Merge_slab_before_allocate; "alloc 32" ]
    ~f:(fun failing ->
      let open Setup () in
      ignore (alloc merge 16);
      seed_writer ();
      let failed = alloc merge 32 ~at:(raise_at failing (Failure "gone")) in
      (not (ok failed)) && merge_is ~ptr:None ~used:0 ~capacity:0 ~writer:false);

  case "a refused allocation" (fun () ->
      let open Setup () in
      let exhausted = refused Out_of_memory "fake_alloc" in
      let typed_with expected = function
        | SO.Device_memory_exhausted { backend; requested; free; detail } ->
            String.equal backend "fake" && requested = 64
            && Option.equal Int.equal free expected
            && String.equal detail "FAKE_ERROR_OUT_OF_MEMORY raised by fake_alloc"
        | _ -> false
      in
      let typed = alloc 1 64 ~at:(raise_at "alloc 64" exhausted) in
      p "out of memory is typed with the backend, the request, the free bytes and the status"
        ~detail:(show (snd typed))
        (raises_with typed (typed_with (Some Driver.free_memory))
        && events_are typed [ "current 1"; "alloc 64"; "query" ]
        && Slab.used_memory device = 0);
      let failing_query exn name =
        raise_at "alloc 64" exhausted name;
        raise_at "query" exn name
      in
      let blind = alloc 1 64 ~at:(failing_query (refused Invalid_value "fake_query")) in
      p "and without the free bytes when the driver refuses to tell them"
        (raises_with blind (typed_with None));
      let unchanged exn = phys_equal exn in
      let interrupt = Failure "interrupt" in
      let interrupted = alloc 1 64 ~at:(failing_query interrupt) in
      p "an exception in that query which is no driver error passes"
        (raises_with interrupted (unchanged interrupt));
      p_all ~min:2 "any other failure of the allocation passes unchanged, and queries nothing"
        [ refused Invalid_value "fake_alloc"; Failure "not the driver" ]
        ~f:(fun exn ->
          let failed = alloc 1 64 ~at:(raise_at "alloc 64" exn) in
          raises_with failed (unchanged exn) && events_are failed [ "current 1"; "alloc 64" ]));

  case "two devices" (fun () ->
      let open Setup () in
      let second = Device.make_device 2 20 ~ordinal:1 in
      let on_first = alloc 1 8 in
      let on_second = alloc 1 0 ~device:second in
      p "each allocation is made in its own device's context, and of at least one byte"
        ~detail:(show (snd on_first @ snd on_second))
        (events_are on_first [ "current 1"; "alloc 8" ]
        && events_are on_second [ "current 2"; "alloc 1" ]);
      let apart =
        Option.equal Int.equal (resolve 1) (Some 1)
        && Option.equal Int.equal (resolve 1 ~device:second) (Some 2)
        && Slab.used_memory device = 8
        && Slab.used_memory second = 1
      in
      ignore (free 1);
      p "one pool id on two devices is two slabs, counted and freed apart"
        (apart
        && Option.is_none (resolve 1)
        && Slab.used_memory device = 0
        && Slab.has_pool second ~pool_id:1
        && Slab.used_memory second = 1);
      let absent = free 7 in
      p "freeing a pool that is not held does nothing" (ok absent && events_are absent []));

  case "offsets" (fun () ->
      let open Setup () in
      ignore (alloc 1 64);
      p "a location resolves to its slab's base, whatever its offset"
        (Option.equal Int.equal (resolve 1) (Some 1)
        && Option.equal Int.equal (resolve 1 ~offset:24) (Some 1));
      let zero ranges =
        step (fun () ->
            Slab.zero_ranges device
              (List.map ranges ~f:(fun (pool_id, offset, size) -> ({ BI.pool_id; offset }, size))))
      in
      let zeroed = zero [ (1, 24, 16); (1, 40, 0); (1, 0, 8) ] in
      p "zeroing passes the stream, the offset and the length, and skips an empty range"
        ~detail:(show (snd zeroed))
        (ok zeroed
        && events_are zeroed [ "memset stream 10 #1+24 for 16"; "memset stream 10 #1+0 for 8" ]);
      let missing = zero [ (2, 0, 0) ] in
      p "zeroing a pool that is not held raises, even for an empty range"
        ((not (ok missing)) && events_are missing []));

  (* Last, over the events of all the cases above, the ones that raised included. *)
  p_all ~min:50 "the slab can be read from inside every driver call, fault point and graph callback"
    !all_seen ~f:(fun seen -> Option.is_none seen.read_raised);
  p_all ~min:9 "and the cases reached every kind of them"
    [
      "current ";
      "query";
      "alloc ";
      "free ";
      "memset ";
      "graphs ";
      point Gpu_slab_before_free;
      point Gpu_slab_freed;
      point Merge_slab_before_allocate;
    ]
    ~f:(fun prefix -> List.exists !all_seen ~f:(fun seen -> String.is_prefix seen.name ~prefix))
