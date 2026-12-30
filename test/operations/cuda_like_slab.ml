(* gh-ocannl-2666: the runtime code CUDA and HIP share, over a fake driver: the slab allocator
   ([Ir.Cuda_like_slab]), then the graph capture ([Ir.Cuda_like_graph_capture]).

   The hardware tests ([gpu_resource_fault_injection], [slab_pools_race], [device_memory_refused],
   [graph_exec_release], [exit_stream_teardown]) run the same code over the real bindings. Here
   every driver call, fault point and callback is one event, in order, and can fail on demand. From
   inside each event of the slab's cases the test reads the slab: the table's mutex refuses a second
   lock by its owner, so an event that ran while the slab held it shows as a read that raised. *)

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
  | Synchronize stream -> Printf.sprintf "synchronize %d" stream
  | Query_stream stream -> Printf.sprintf "ready? %d" stream
  | Destroy_stream stream -> Printf.sprintf "destroy stream %d" stream
  | Begin_capture { stream; relaxed } ->
      Printf.sprintf "begin %d%s" stream (if relaxed then " relaxed" else "")
  | End_capture stream -> Printf.sprintf "end %d" stream
  | Instantiate graph -> Printf.sprintf "instantiate graph %d" graph
  | Launch_graph { exec; stream } -> Printf.sprintf "launch exec %d on %d" exec stream
  | Destroy_graph graph -> Printf.sprintf "destroy graph %d" graph
  | Destroy_exec exec -> Printf.sprintf "destroy exec %d" exec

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

  let device = Device.make_device (Driver.dev 1) 10 ~ordinal:0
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
      let second = Device.make_device (Driver.dev 2) 20 ~ordinal:1 in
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

(* The graph capture over the same driver and the shared slab. Not covered, because they are the
   backends': the back-off, the depot CUDA's policy carries, and what a kernel launch does while it
   is only recorded. *)
module Graph_capture = struct
  module Capture = Ir.Cuda_like_graph_capture

  (* What the drivers of all the cases below saw. *)
  let all_events : string list ref = ref []
  let all_violations : (unit -> string list) list ref = ref []

  type routine = { run : unit -> unit; release : unit -> unit }

  (* The module finds a cache through a weak registry, so a routine that a case no longer mentions
     could be collected before the merge slab grows or the device exits. *)
  let held : routine list ref = ref []

  module Setup () = struct
    module Driver = Fake.Make ()
    module Slab = Ir.Cuda_like_slab.Make (Driver.Backend)
    module Graphs = Capture.Make (Driver.Backend) (Slab)
    module Device = Ir.Backend_impl.Device (Driver.Device_types) (Slab)

    let device = Device.make_device (Driver.dev 1) 10 ~ordinal:0
    let events : string list ref = ref []

    (* What the current step does at an event besides recording it: raise, or use the module. *)
    let at_event : (string -> unit) ref = ref (fun _ -> ())

    let event name =
      events := name :: !events;
      all_events := name :: !all_events;
      !at_event name

    let () =
      all_violations := (fun () -> !Driver.violations) :: !all_violations;
      Driver.on_call := fun c -> event (call_name c)

    (** Runs [f] with [at] at every event, and answers its outcome and the events it made. *)
    let step ?(at = fun _ -> ()) f =
      events := [];
      at_event := at;
      let outcome = Result.try_with (fun () -> FI.with_callback (fun pt -> event (point pt)) ~f) in
      at_event := Fn.const ();
      (outcome, List.rev !events)

    (** A segment says whether it was recorded or run, by the policy and by the driver at once. *)
    let routine ?(device = device) ?(segments = 2) ?(merge = false) ?(bindings = []) name =
      let recording = ref false in
      let segment i =
        Ir.Task.Task
          {
            context_lifetime = ();
            description = "segment";
            work =
              (fun () ->
                event
                  (Printf.sprintf "%s %d"
                     (match (!recording, Driver.is_capturing device.BI.runner) with
                     | true, true -> "record"
                     | false, false -> "run"
                     | _ -> "MISMATCHED")
                     (i + 1)));
          }
      in
      let policy =
        {
          Capture.recording =
            (fun run ->
              recording := true;
              Exn.protect ~f:run ~finally:(fun () -> recording := false);
              event "recorded");
          instantiating =
            (fun instantiate ->
              event "back-off";
              instantiate ());
          after_launch = (fun () -> event "after launch");
          before_drop = (fun () -> event "before drop");
        }
      in
      Graphs.sequence_segments device ~stream_name:"fake stream" ~name ~bindings
        ~uses_merge_buffer:merge ~policy (List.init segments ~f:segment)
      |> Option.map ~f:(fun (task, release) -> { run = (fun () -> Ir.Task.run task); release })

    let captured ?device ?merge ?bindings name =
      let r = Option.value_exn (routine ?device ?merge ?bindings name) in
      held := r :: !held;
      r

    let run ?at r = step ?at r.run
    let release ?at r = step ?at r.release

    (** Live, created, destroyed, dropped at a refused launch. *)
    let counts_are ?(drops = 0) live created destroyed =
      let c = Graphs.counts () in
      c.live = live && c.created = created && c.destroyed = destroyed && c.launch_drops = drops

    let show_counts () =
      let c = Graphs.counts () in
      Printf.sprintf "live %d created %d destroyed %d drops %d" c.live c.created c.destroyed
        c.launch_drops

    let destroyed_once execs =
      List.equal Int.equal (List.sort !Driver.destroyed_execs ~compare:Int.compare) execs

    let teardown (device : Device.device) =
      Graphs.exit_teardown_resource device ~after_stream:(fun d ->
          event (Printf.sprintf "after stream %d" d.runner))

    (** As at exit: polled first, which settles the launches of an idle stream. *)
    let tear_down ?at device =
      let resource = teardown device in
      if not (resource.is_idle ()) then failwith "a busy stream";
      step ?at resource.teardown
  end

  let ok (outcome, _) = Result.is_ok outcome
  let events_are (_, events) expected = List.equal String.equal events expected

  let raises (outcome, _) exn =
    match outcome with Ok () -> false | Error raised -> phys_equal raised exn

  let show steps () =
    String.concat ~sep:" | "
      (List.map steps ~f:(fun (outcome, events) ->
           String.concat ~sep:"; " events
           ^ match outcome with Ok () -> "" | Error exn -> " RAISED " ^ Exn.to_string exn))

  let refused = Fake.Driver_error { status = Invalid_value; message = "fake_call" }
  let exhausted = Fake.Driver_error { status = Out_of_memory; message = "fake_call" }
  let foreign = Failure "not the driver"

  (* Raises at the first event of that name only. *)
  let raise_at name exn =
    let armed = ref true in
    fun at ->
      if !armed && String.equal name at then (
        armed := false;
        raise exn)

  let both f g name =
    f name;
    g name

  (* The events of a capture that instantiates exec [n] from graph [n], and of a launch of it. *)
  let capture n =
    [
      point Graph_capture_begin;
      "begin 10 relaxed";
      point Graph_capture_launch;
      "record 1";
      "record 2";
      "recorded";
      point Graph_capture_end;
      "end 10";
      point Graph_capture_instantiate;
      "back-off";
      Printf.sprintf "instantiate graph %d" n;
      Printf.sprintf "destroy graph %d" n;
    ]

  let launch n =
    [ point Graph_capture_replay; Printf.sprintf "launch exec %d on 10" n; "after launch" ]

  let destroy n = [ point Graph_exec_before_destroy; Printf.sprintf "destroy exec %d" n ]
  let plain = [ "run 1"; "run 2" ]
  let current = [ "current 1" ]
  let synchronize = [ "synchronize 10" ]
  let with_capture on f = Utils.with_stated_config [ ("gpu_graph_capture", Bool.to_string on) ] f

  let capture_and_release () =
    case "capture, replay, release" (fun () ->
        let open Setup () in
        let r = captured "r" in
        let first = run r in
        let second = run r in
        p "the first run captures, destroys the template and launches; the second only launches"
          ~detail:(show [ first; second ])
          (events_are first (current @ capture 1 @ launch 1)
          && events_are second (current @ launch 1)
          && counts_are 1 1 0);
        let released = release r in
        let again = release r in
        p "a release synchronizes the stream, then destroys the exec, once"
          ~detail:(show [ released; again ])
          (events_are released (current @ synchronize @ destroy 1)
          && events_are again [] && destroyed_once [ 1 ] && counts_are 0 1 1);
        let after = run r in
        p "a released routine captures afresh" ~detail:(show [ after ])
          (events_are after (current @ capture 2 @ launch 2));
        p "one segment, none, or capture turned off leaves the segments to the caller"
          (Option.is_none (routine ~segments:1 "one")
          && Option.is_none (routine ~segments:0 "none")
          && with_capture false (fun () -> Option.is_none (routine "off"))));

    case "two routines" (fun () ->
        let open Setup () in
        let a = captured "a" and b = captured "b" in
        ignore (run a);
        ignore (run b);
        ignore (release a);
        let survivor = run b in
        p "releasing one routine leaves the graphs of another" ~detail:(show [ survivor ])
          (events_are survivor (current @ launch 2) && destroyed_once [ 1 ] && counts_are 1 2 1))

  let keys () =
    case "keys" (fun () ->
        let open Setup () in
        let symbol () = fst (Ir.Indexing.get_static_symbol Ir.Indexing.Empty) in
        let i = ref 0 and j = ref 0 in
        let bindings = [ (symbol (), i); (symbol (), j) ] in
        let created r =
          let before = (Graphs.counts ()).created in
          ignore (run r);
          (Graphs.counts ()).created - before
        in
        let r = captured ~bindings "bound" in
        let at (vi, vj) =
          i := vi;
          j := vj;
          created r
        in
        p "each value of each binding has a graph of its own, replayed when the value returns"
          (List.equal Int.equal
             (List.map [ (0, 0); (1, 0); (0, 1); (0, 0); (1, 0); (0, 1) ] ~f:at)
             [ 1; 1; 1; 0; 0; 0 ]);
        let merge = captured ~merge:true "merge" and other = captured "no merge" in
        let place loc = device.merge_buffer := loc in
        let slab pool_id = Slab.alloc_pool device ~pool_id ~size_in_bytes:8 in
        slab 1;
        let with_merge loc =
          place loc;
          let of_merge = created merge in
          (of_merge, created other)
        in
        let absent = with_merge None in
        let first = with_merge (Some { pool_id = 1; offset = 0 }) in
        let shifted = with_merge (Some { pool_id = 1; offset = 4 }) in
        (* An ordinary pool, so its replacement drops no graph, and the key alone tells them
           apart. *)
        slab 1;
        let moved = with_merge (Some { pool_id = 1; offset = 4 }) in
        let back = with_merge None in
        p "a routine that reads the merge buffer has a graph for each address and offset of it"
          (List.equal Int.equal
             (List.map [ absent; first; shifted; moved; back ] ~f:fst)
             [ 1; 1; 1; 1; 0 ]);
        p "and one that does not keeps its one graph"
          (List.equal Int.equal
             (List.map [ absent; first; shifted; moved; back ] ~f:snd)
             [ 1; 0; 0; 0; 0 ]));

    case "eviction" (fun () ->
        let open Setup () in
        let i = ref 0 in
        let bindings = [ (fst (Ir.Indexing.get_static_symbol Ir.Indexing.Empty), i) ] in
        let r = captured ~bindings "bound" in
        let at v =
          i := v;
          run r
        in
        let kept = 128 in
        List.iter (List.range 0 kept) ~f:(fun v -> ignore (at v));
        let full = counts_are kept kept 0 in
        let hit = at 0 in
        let next = kept + 1 in
        let over = at kept in
        p
          "a graph past the bound destroys the oldest, after a synchronization and before its \
           launch"
          ~detail:(show [ hit; over ])
          (full
          && events_are hit (current @ launch 1)
          && events_are over
               (current @ capture next @ synchronize @ [ "destroy exec 1" ] @ launch next)
          && counts_are kept next 1);
        let evicted = at 0 in
        let recent = at kept in
        p "the evicted key is captured again, evicting the next oldest"
          ~detail:(show [ evicted; recent ])
          (events_are evicted
             (current @ capture (next + 1) @ synchronize @ [ "destroy exec 2" ] @ launch (next + 1))
          && events_are recent (current @ launch next)));

    p_all ~min:2 "a refusal during an eviction is raised, and nothing is launched or run"
      [ "synchronize"; "destroy exec" ] ~f:(fun prefix ->
        let open Setup () in
        let i = ref 0 in
        let r =
          captured ~bindings:[ (fst (Ir.Indexing.get_static_symbol Ir.Indexing.Empty), i) ] "r"
        in
        List.iter (List.range 0 128) ~f:(fun v ->
            i := v;
            ignore (run r));
        i := 128;
        let failed = run r ~at:(fun name -> if String.is_prefix name ~prefix then raise refused) in
        raises failed refused
        && not
             (List.exists (snd failed) ~f:(fun e ->
                  String.is_prefix e ~prefix:"launch" || String.is_prefix e ~prefix:"run")))

  (* One capture that fails at [failing] with [exn], then a second run with no failure. *)
  let failed_capture ?(also = fun _ -> ()) failing exn =
    let open Setup () in
    let r = captured "r" in
    let first = run r ~at:(both (raise_at failing exn) also) in
    let open_after = Driver.is_capturing 10 in
    let created = (Graphs.counts ()).created and live = (Graphs.counts ()).live in
    let second = run r in
    (first, second, `Capturing open_after, `Created created, `Live live, show_counts ())

  let capture_failures () =
    let driver_steps =
      [
        "begin 10 relaxed";
        "record 1";
        "record 2";
        "end 10";
        "instantiate graph 1";
        "destroy graph 1";
      ]
    in
    let points : FI.point list =
      [ Graph_capture_begin; Graph_capture_launch; Graph_capture_end; Graph_capture_instantiate ]
    in
    let ends_plain (_, events) =
      List.equal String.equal (List.drop events (List.length events - 2)) plain
      && List.count events ~f:(fun e -> String.is_prefix e ~prefix:"run") = 2
    in
    let created_iff_instantiated failing created =
      created = if String.equal failing "destroy graph 1" then 1 else 0
    in
    p_all ~min:6
      "a driver error anywhere in a capture runs the segments plainly, now and from then on"
      driver_steps ~f:(fun failing ->
        let first, second, `Capturing capturing, `Created created, `Live live, _ =
          failed_capture failing refused
        in
        ok first && ends_plain first && (not capturing) && live = 0
        && created_iff_instantiated failing created
        && events_are second plain);
    p_all ~min:4 "so does a simulated capture error at each fault point" points ~f:(fun failing ->
        let first, second, `Capturing capturing, `Created created, `Live live, _ =
          failed_capture (point failing) (FI.Simulated_capture_error "simulated")
        in
        ok first && ends_plain first && (not capturing) && created = 0 && live = 0
        && events_are second plain);
    let captures_again (outcome, events) =
      Result.is_ok outcome
      && List.mem events "begin 10 relaxed" ~equal:String.equal
      && List.mem events "after launch" ~equal:String.equal
      && not (List.mem events "run 1" ~equal:String.equal)
    in
    p_all ~min:6 "one refused memory runs them plainly once, and the next run captures" driver_steps
      ~f:(fun failing ->
        let first, second, `Capturing capturing, `Created created, `Live live, _ =
          failed_capture failing exhausted
        in
        ok first && ends_plain first && (not capturing) && live = 0
        && created_iff_instantiated failing created
        && captures_again second);
    p_all ~min:10 "any other exception is raised, runs nothing plainly, and the next run captures"
      (driver_steps @ List.map points ~f:point)
      ~f:(fun failing ->
        let first, second, `Capturing capturing, `Created created, `Live live, _ =
          failed_capture failing foreign
        in
        raises first foreign
        && (not (List.mem (snd first) "run 1" ~equal:String.equal))
        && (not capturing) && live = 0
        && created_iff_instantiated failing created
        && captures_again second);
    case "failures while a capture is ended" (fun () ->
        let first, _, `Capturing capturing, _, _, _ = failed_capture "record 2" foreign in
        p "a capture that fails is ended and its template destroyed before the failure is raised"
          ~detail:(show [ first ])
          ((not capturing)
          && events_are first
               (current
               @ [
                   point Graph_capture_begin;
                   "begin 10 relaxed";
                   point Graph_capture_launch;
                   "record 1";
                   "record 2";
                   "end 10";
                   "destroy graph 1";
                 ]));
        let begun, _, _, _, _, _ = failed_capture "begin 10 relaxed" foreign in
        p "a capture that never began is not ended" ~detail:(show [ begun ])
          (events_are begun (current @ [ point Graph_capture_begin; "begin 10 relaxed" ]));
        let during cleanup =
          let first, _, _, _, _, _ =
            failed_capture "record 2" foreign ~also:(raise_at "destroy graph 1" cleanup)
          in
          first
        in
        let by_driver = during refused and by_user = during Stdlib.Sys.Break in
        p "a driver error of that cleanup does not hide the failure, and an interrupt is raised"
          ~detail:(show [ by_driver; by_user ])
          (raises by_driver foreign && raises by_user Stdlib.Sys.Break))

  let launch_failures () =
    p_all ~min:2 "a graph launch refused memory drops its exec, runs plainly, and is not retried"
      [
        ("launch exec 1 on 10", exhausted);
        (point Graph_capture_replay, FI.Simulated_graph_replay_oom "simulated");
      ]
      ~f:(fun (failing, exn) ->
        let open Setup () in
        let r = captured "r" in
        ignore (run r);
        let dropped = run r ~at:(raise_at failing exn) in
        let through_failure =
          List.take_while (launch 1) ~f:(fun e -> not (String.equal e failing))
        in
        let expected =
          current @ through_failure @ [ failing; "before drop" ] @ synchronize
          @ [ "destroy exec 1" ] @ plain
        in
        let counted = counts_are 0 1 1 ~drops:1 in
        let again = run r in
        ok dropped && events_are dropped expected && counted
        && events_are again (current @ capture 2 @ launch 2));
    case "a launch that fails otherwise" (fun () ->
        p_all ~min:2
          "any other failure of a launch is raised, runs nothing plainly and keeps the exec"
          [ refused; foreign ] ~f:(fun exn ->
            let open Setup () in
            let r = captured "r" in
            let failed = run r ~at:(raise_at "launch exec 1 on 10" exn) in
            let again = run r in
            raises failed exn
            && events_are failed
                 (current @ capture 1 @ [ point Graph_capture_replay; "launch exec 1 on 10" ])
            && events_are again (current @ launch 1));
        p_all ~min:3 "a failure after the submission is raised, and the segments are not run again"
          [ exhausted; refused; foreign ] ~f:(fun exn ->
            let open Setup () in
            let r = captured "r" in
            let failed = run r ~at:(raise_at "after launch" exn) in
            raises failed exn && events_are failed (current @ capture 1 @ launch 1));
        p_all ~min:3 "a refusal while an exec is dropped is raised, and the segments are not run"
          [ "before drop"; "synchronize 10"; "destroy exec 1" ] ~f:(fun failing ->
            let open Setup () in
            let r = captured "r" in
            ignore (run r);
            let failed =
              run r ~at:(both (raise_at "launch exec 1 on 10" exhausted) (raise_at failing refused))
            in
            raises failed refused && not (List.mem (snd failed) "run 1" ~equal:String.equal)))

  let release_failures () =
    let one_binding () =
      let i = ref 0 in
      (i, [ (fst (Ir.Indexing.get_static_symbol Ir.Indexing.Empty), i) ])
    in
    p_all ~min:2 "a release that cannot synchronize destroys nothing, and a retry destroys all"
      [ "current 1"; "synchronize 10" ] ~f:(fun failing ->
        let open Setup () in
        let r = captured "r" in
        ignore (run r);
        let failed = release r ~at:(raise_at failing refused) in
        let kept = counts_are 1 1 0 && destroyed_once [] in
        let retried = release r in
        raises failed refused && kept && ok retried && destroyed_once [ 1 ] && counts_are 0 1 1);
    case "an exec whose destruction fails" (fun () ->
        let open Setup () in
        let i, bindings = one_binding () in
        let r = captured ~bindings "r" in
        List.iter [ 0; 1; 2 ] ~f:(fun v ->
            i := v;
            ignore (run r));
        let failed = release r ~at:(raise_at (point Graph_exec_before_destroy) foreign) in
        let two_gone = List.length !Driver.destroyed_execs = 2 && counts_are 1 3 2 in
        let retried = release r in
        p "every exec is attempted, the failure is raised, and a retry destroys only the one left"
          ~detail:(show [ failed; retried ])
          (raises failed foreign && two_gone && ok retried
          && List.length (snd retried) = 4
          && destroyed_once [ 1; 2; 3 ]
          && counts_are 0 3 3);
        let j, bindings = one_binding () in
        let r = captured ~bindings "two failures" in
        List.iter [ 0; 1 ] ~f:(fun v ->
            j := v;
            ignore (run r));
        let seen = ref 0 in
        let at name =
          if String.equal name (point Graph_exec_before_destroy) then (
            Int.incr seen;
            raise (if !seen = 1 then foreign else refused))
        in
        let failed = release r ~at in
        p "the first of two failures is the one raised" (raises failed foreign && !seen = 2));
    case "recapture during a release" (fun () ->
        let open Setup () in
        let r = captured "r" in
        ignore (run r);
        (* As a sibling upload fork would: its run takes the routine's lock, so the release must not
           hold it, and captures under the key of the exec being destroyed. *)
        let armed = ref true in
        let at name =
          if !armed && String.equal name (point Graph_exec_before_destroy) then (
            armed := false;
            r.run ();
            raise foreign)
        in
        let failed = release r ~at in
        let both_held = counts_are 2 2 0 in
        let replayed = run r in
        let released = release r in
        p "a run during a destruction captures afresh, and its exec is the one replayed"
          ~detail:(show [ failed; replayed ])
          (raises failed foreign && both_held && events_are replayed (current @ launch 2));
        p "and the next release destroys both" ~detail:(show [ released ])
          (events_are released (current @ synchronize @ destroy 1 @ destroy 2)
          && destroyed_once [ 1; 2 ]
          && counts_are 0 2 2))

  let merge_growth () =
    case "merge growth" (fun () ->
        let open Setup () in
        let second = Device.make_device (Driver.dev 2) 20 ~ordinal:1 in
        let merge = BI.merge_buffer_pool_id in
        let grow size_in_bytes =
          step (fun () -> Slab.alloc_pool device ~pool_id:merge ~size_in_bytes)
        in
        Slab.alloc_pool second ~pool_id:merge ~size_in_bytes:16;
        ignore (grow 16);
        let reader = captured ~merge:true "reader" and bystander = captured "bystander" in
        let elsewhere = captured ~merge:true ~device:second "elsewhere" in
        List.iter [ reader; bystander; elsewhere ] ~f:(fun r -> ignore (run r));
        Gc_witness.settle ();
        let refused_growth =
          step
            (fun () -> Slab.alloc_pool device ~pool_id:merge ~size_in_bytes:24)
            ~at:(raise_at "synchronize 10" refused)
        in
        p "a merge slab whose graphs cannot be synchronized is not freed"
          ~detail:(show [ refused_growth ])
          (raises refused_growth refused
          && events_are refused_growth (current @ current @ synchronize)
          && counts_are 3 3 0);
        let grown = grow 32 in
        p "replacing the merge slab first destroys the graphs that read it, on its device only"
          ~detail:(show [ grown ])
          (events_are grown
             (current @ current @ synchronize @ destroy 1
             @ [
                 point Gpu_slab_before_free;
                 "free #2";
                 point Gpu_slab_freed;
                 point Merge_slab_before_allocate;
                 "alloc 32";
               ])
          && destroyed_once [ 1 ] && counts_are 2 3 1))

  let exit () =
    case "exit" (fun () ->
        let open Setup () in
        let r = captured "cached" and interrupted = captured "interrupted" in
        ignore (run r);
        (* Instantiated, but interrupted before it reached its routine's cache. *)
        let broke = run interrupted ~at:(raise_at "destroy graph 2" Stdlib.Sys.Break) in
        let uncached = raises broke Stdlib.Sys.Break && counts_are 1 2 0 in
        let gone = tear_down device in
        p "the exit teardown destroys the cached execs, then the others, then the stream"
          ~detail:(show [ broke; gone ])
          (uncached
          && events_are gone
               (current @ synchronize @ destroy 1 @ current @ [ "destroy exec 2" ] @ current
               @ [ "destroy stream 10"; "after stream 10" ])
          && destroyed_once [ 1; 2 ]));

    case "exit after a collection" (fun () ->
        let open Setup () in
        let[@inline never] run_and_drop () = ignore (run (Option.value_exn (routine "dropped"))) in
        run_and_drop ();
        Gc_witness.settle ();
        let collected = counts_are 0 1 0 in
        let gone = tear_down device in
        p "an exec whose routine was collected is destroyed at exit all the same"
          ~detail:(show [ gone ])
          (collected
          && events_are gone (current @ [ "destroy exec 1"; "destroy stream 10"; "after stream 10" ])
          ));

    p_all ~min:4 "whatever fails among the execs, the others are attempted and the stream destroyed"
      [
        ("current 1", [ 1; 2 ]);
        ("synchronize 10", [ 1; 2 ]);
        (point Graph_exec_before_destroy, [ 1; 2 ]);
        ("destroy exec 1", [ 2 ]);
      ]
      ~f:(fun (failing, destroyed) ->
        let open Setup () in
        let a = captured "a" and b = captured "b" in
        ignore (run a);
        ignore (run b);
        let gone = tear_down device ~at:(raise_at failing foreign) in
        raises gone foreign
        && List.equal String.equal
             (List.drop (snd gone) (List.length (snd gone) - 2))
             [ "destroy stream 10"; "after stream 10" ]
        && destroyed_once destroyed);

    p_all ~min:7 "so with an exec that no cache holds, wherever its own destruction fails"
      [
        (true, None, [ 1; 2; 3 ]);
        (true, Some "destroy exec 2", [ 1; 3 ]);
        (true, Some "destroy exec 3", [ 1; 2 ]);
        (false, None, [ 1; 2 ]);
        (false, Some "current 1", [ 1 ]);
        (false, Some "destroy exec 1", [ 2 ]);
        (false, Some "destroy exec 2", [ 1 ]);
      ]
      ~f:(fun (with_cached, failing, destroyed) ->
        let open Setup () in
        if with_cached then ignore (run (captured "cached"));
        let interrupt name =
          let at name =
            if String.is_prefix name ~prefix:"destroy graph" then raise Stdlib.Sys.Break
          in
          raises (run (captured name) ~at) Stdlib.Sys.Break
        in
        let interrupted = interrupt "one" && interrupt "another" in
        let gone =
          tear_down device
            ~at:(Option.value_map failing ~default:ignore ~f:(fun name -> raise_at name foreign))
        in
        interrupted
        && (if Option.is_none failing then ok gone else raises gone foreign)
        && List.equal String.equal
             (List.drop (snd gone) (List.length (snd gone) - 2))
             [ "destroy stream 10"; "after stream 10" ]
        && destroyed_once destroyed);

    (* Each on devices of its own: a process tears its devices down once. Device 1 has exec 1 and
       stream 10, device 2 exec 2 and stream 20. *)
    let exit_two ?at ?(busy = []) ~timeout f =
      let open Setup () in
      let second = Device.make_device (Driver.dev 2) 20 ~ordinal:1 in
      ignore (run (captured "first"));
      ignore (run (captured ~device:second "second"));
      Gc_witness.settle ();
      Driver.busy_streams := busy;
      let outcomes = ref [] in
      let _, events =
        step ?at (fun () ->
            Utils.with_stated_config
              [ ("exit_stream_teardown_timeout", timeout) ]
              (fun () ->
                outcomes := Utils.bounded_exit_teardown [ teardown device; teardown second ]))
      in
      let times name = List.count events ~f:(String.equal name) in
      (* How often each of the device's exec, its stream and what follows the stream was reached. *)
      let reached n =
        ( times (Printf.sprintf "destroy exec %d" n),
          times (Printf.sprintf "destroy stream %d0" n),
          times (Printf.sprintf "after stream %d0" n) )
      in
      f ~events ~outcomes:!outcomes ~first:(reached 1) ~second:(reached 2)
        ~intact:(List.is_empty !Driver.destroyed_streams && destroyed_once [])
    in
    case "exit of two devices" (fun () ->
        exit_two ~timeout:"0" (fun ~events ~outcomes ~first:_ ~second:_ ~intact ->
            p "a teardown that is turned off touches no device"
              (List.is_empty events && intact
              && match outcomes with [ Utils.Disabled; Utils.Disabled ] -> true | _ -> false));
        exit_two ~timeout:"5" (fun ~events:_ ~outcomes ~first ~second ~intact:_ ->
            p "each idle device has its exec, its stream and what follows it released once"
              (match (outcomes, first, second) with
              | [ Utils.Torn_down; Utils.Torn_down ], (1, 1, 1), (1, 1, 1) -> true
              | _ -> false));
        exit_two ~timeout:"0.02" ~busy:[ 10 ] (fun ~events:_ ~outcomes ~first ~second ~intact:_ ->
            p "a busy device keeps its graphs and its stream, and the idle one is torn down"
              (match (outcomes, first, second) with
              | [ Utils.Still_busy; Utils.Torn_down ], (0, 0, 0), (1, 1, 1) -> true
              | _ -> false)));
    let failed_exit failing expected =
      exit_two ~timeout:"5" ~at:(raise_at failing refused)
        (fun ~events:_ ~outcomes ~first ~second ~intact:_ ->
          match (outcomes, second) with
          | [ Utils.Failed exn; Utils.Torn_down ], (1, 1, 1) ->
              phys_equal exn refused && Poly.equal first expected
          | _ -> false)
    in
    p_all ~min:2 "a device that cannot be polled keeps everything, and the other is torn down"
      [ "current 1"; "ready? 10" ] ~f:(fun failing -> failed_exit failing (0, 0, 0));
    p "a stream whose destruction fails keeps what the backend releases after it"
      (failed_exit "destroy stream 10" (1, 1, 0));
    p "a failure of that release comes after the stream is gone, and spares the other device"
      (failed_exit "after stream 10" (1, 1, 1))

  let run_all () =
    (* Routine logging turns the capture off too, and the environment may ask for it. Not restored:
       these are the last cases of the program. *)
    Utils.settings.debug_log_from_routines <- false;
    with_capture true (fun () ->
        capture_and_release ();
        keys ();
        capture_failures ();
        launch_failures ();
        release_failures ();
        merge_growth ();
        exit ());
    p_empty ~min:15 "no case made the driver do what it would fault on" ~over:!all_violations
      (List.concat_map !all_violations ~f:(fun violations -> violations ()));
    p_none ~min:500 "no segment ran while the driver and the policy disagreed about recording"
      !all_events
      ~f:(String.is_prefix ~prefix:"MISMATCHED")
end

let () = Graph_capture.run_all ()
