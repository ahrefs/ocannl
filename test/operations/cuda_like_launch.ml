(* gh-ocannl-2666: a kernel launch as CUDA and HIP share it ([Ir.Cuda_like_launch]), over a fake
   driver: the back-off from a refusal of device memory, the arguments, and the log window.

   [cuda_launch_reservation] runs the same code on a GPU. Here a refusal costs no wait, because the
   sleep is an event like the driver calls and the fault points. Not covered, because they are the
   backends' own: CUDA's scratch buffer and stack limit, what each vendor demands, and that a launch
   is not retried while a graph records it. *)

open Base
open Verdict.Claims
module Fake = Cuda_like_fake_driver
module FI = Ir.Resource_fault_injection
module BI = Ir.Backend_intf
module Idx = Ir.Indexing
module Launch = Ir.Cuda_like_launch

let merge = BI.merge_buffer_pool_id
let point point = "at " ^ Sexp.to_string (FI.sexp_of_point point)

(* The points and calls of one attempt that is refused, and of the query that follows it. *)
let submit = point Gpu_launch_before_submit
let query = [ point Gpu_launch_backoff_before_mem_query; "query" ]
let out_of_memory = Fake.Driver_error { status = Out_of_memory; message = "fake_launch" }
let invalid = Fake.Driver_error { status = Invalid_value; message = "fake_launch" }

exception Foreign

module Setup () = struct
  module Driver = Fake.Make ()
  module Slab = Ir.Cuda_like_slab.Make (Driver.Backend)
  module Device = Ir.Backend_impl.Device (Driver.Device_types) (Slab)

  let device = Device.make_device (Driver.dev 1) 10 ~ordinal:0
  let events : string list ref = ref []
  let at_event : (string -> unit) ref = ref (fun _ -> ())

  let event name =
    events := name :: !events;
    !at_event name

  let () = Driver.on_call := fun c -> event (Fake.call_name c)

  module Launches =
    Launch.Make (Driver.Backend) (Slab)
      (struct
        let issue = "gh-ocannl-0"
        let sleep seconds = event (Printf.sprintf "sleep %g" seconds)
      end)

  (** Runs [f] with [at] at every event, and answers its outcome, the events and the stderr lines.
  *)
  let step ?(at = fun _ -> ()) f =
    events := [];
    at_event := at;
    let outcome, lines =
      Stderr_capture.capture ~echo:false (fun () ->
          Result.try_with (fun () -> FI.with_callback (fun pt -> event (point pt)) ~f))
    in
    at_event := Fn.const ();
    ( outcome,
      List.rev !events,
      String.split_lines lines |> List.filter ~f:(String.is_prefix ~prefix:"fake: ") )

  let counts_are retries refusals =
    let counts = Launches.counts () in
    counts.retries = retries && counts.refusals = refusals

  let sized ?(bytes = 1) () =
    Launch.Sized
      (lazy
        (event "demand";
         (bytes, "it wants memory")))

  let described () =
    Launch.Described
      (lazy
        (event "demand";
         "it wants memory"))

  (** A call that raises each of [failures] in turn, then answers 42. *)
  let back_off ?at ?verb ~demand failures =
    let failures = ref failures in
    step ?at (fun () ->
        Launches.with_memory_backoff ?verb ~name:"k" ~demand (fun () ->
            event "call";
            match !failures with
            | [] -> 42
            | exn :: rest ->
                failures := rest;
                raise exn))
end

let show (_, events, lines) () = String.concat ~sep:"; " (events @ lines)
let events_are (_, events, _) = List.equal String.equal events
let answers (outcome, _, _) = match outcome with Ok answer -> answer = 42 | Error _ -> false
let raises (outcome, _, _) exn = match outcome with Ok _ -> false | Error e -> phys_equal e exn
let raise_at name exn at = if String.equal name at then raise exn
let ok (outcome, _, _) = Result.is_ok outcome
let sleeps (_, events, _) = List.filter events ~f:(String.is_prefix ~prefix:"sleep")
let events_of (_, events, _) = events
let calls (_, events, _) = List.count events ~f:(String.equal "call")
let all_sleeps = [ "sleep 0.5"; "sleep 1"; "sleep 2"; "sleep 4"; "sleep 8" ]

let line outcome =
  "fake: launching k was refused device memory (FAKE_ERROR_OUT_OF_MEMORY): it wants memory, with \
   1000 of 2000 B free; " ^ outcome ^ " (gh-ocannl-0)"

let lines_are (_, _, lines) = List.equal String.equal lines

let back_off () =
  case "an accepted call" (fun () ->
      let open Setup () in
      let r = back_off ~demand:(sized ()) [] in
      p "a call that is accepted runs once, with no query, no pause and no message" ~detail:(show r)
        (answers r && events_are r [ submit; "call" ] && lines_are r [] && counts_are 0 0));

  p_all ~min:5 "a call refused fewer times than there are pauses succeeds after that many of them"
    [ 1; 2; 3; 4; 5 ] ~f:(fun refused ->
      let open Setup () in
      let r = back_off ~demand:(sized ()) (List.init refused ~f:(fun _ -> out_of_memory)) in
      answers r
      && calls r = refused + 1
      && List.equal String.equal (sleeps r) (List.take all_sleeps refused)
      && counts_are refused 0);

  let demands = [ ("sized", true); ("described", false) ] in
  p_all ~min:2 "a device that keeps refusing is asked six times, over all five pauses" demands
    ~f:(fun (_, is_sized) ->
      let open Setup () in
      let demand = if is_sized then sized () else described () in
      let r = back_off ~demand (List.init 20 ~f:(fun _ -> out_of_memory)) in
      raises r out_of_memory
      && calls r = 6
      && List.equal String.equal (sleeps r) all_sleeps
      && counts_are 5 1
      && lines_are r
           (List.map [ "0.5"; "1"; "2"; "4"; "8" ] ~f:(fun s -> line ("retrying in " ^ s ^ "s"))
           @ [ line "giving up after the back-off" ]));

  case "the order of a refusal" (fun () ->
      let open Setup () in
      let refused = [ out_of_memory; out_of_memory ] in
      let r = back_off ~demand:(sized ()) refused in
      p "a sized demand is computed before the memory query, once for all the retries"
        ~detail:(show r)
        (events_are r
           ([ submit; "call"; "demand" ] @ query @ [ "sleep 0.5"; submit; "call" ] @ query
          @ [ "sleep 1"; submit; "call" ]));
      let r = back_off ~demand:(described ()) refused in
      p "a described one after the query, once for all the retries" ~detail:(show r)
        (events_are r
           ([ submit; "call" ] @ query
           @ [ "demand"; "sleep 0.5"; submit; "call" ]
           @ query @ [ "sleep 1"; submit; "call" ])));

  case "a demand the device cannot hold" (fun () ->
      let open Setup () in
      let r = back_off ~demand:(sized ~bytes:2001 ()) [ out_of_memory ] in
      p "more than the device's memory is given up on at once" ~detail:(show r)
        (raises r out_of_memory
        && events_are r ([ submit; "call"; "demand" ] @ query)
        && counts_are 0 1
        && lines_are r [ line "more than the device holds, so not retried" ]);
      let r = back_off ~demand:(sized ~bytes:2000 ()) [ out_of_memory ] in
      p "all of the device's memory is waited for" ~detail:(show r) (answers r && counts_are 1 1);
      let r =
        back_off ~demand:(sized ~bytes:2001 ()) [ out_of_memory ] ~at:(raise_at "query" invalid)
      in
      p "with no answer to the query no demand is hopeless, and the message says so"
        ~detail:(show r)
        (answers r && counts_are 2 1
        && lines_are r
             [
               String.substr_replace_all (line "retrying in 0.5s") ~pattern:"1000 of 2000"
                 ~with_:"-1 of -1";
             ]));

  case "the verb" (fun () ->
      let open Setup () in
      let r = back_off ~verb:"instantiating" ~demand:(sized ()) [ out_of_memory ] in
      p "the message names what was refused" ~detail:(show r)
        (lines_are r
           [
             String.substr_replace_all (line "retrying in 0.5s") ~pattern:"launching"
               ~with_:"instantiating";
           ]));

  p_all ~min:3 "only a refusal of memory is retried: anything else is raised at once"
    [ invalid; Foreign; Stdlib.Sys.Break ] ~f:(fun exn ->
      let open Setup () in
      let first = back_off ~demand:(sized ()) [ exn ] in
      let at_once = raises first exn && events_are first [ submit; "call" ] && counts_are 0 0 in
      let second = back_off ~demand:(sized ()) [ out_of_memory; exn ] in
      at_once && raises second exn && calls second = 2 && counts_are 1 0);

  case "a simulated refusal" (fun () ->
      let open Setup () in
      let refused = ref false in
      let r =
        back_off ~demand:(sized ()) [] ~at:(fun name ->
            if String.equal name submit && not !refused then (
              refused := true;
              raise (FI.Simulated_launch_oom "simulated")))
      in
      p "a simulated refusal is retried, and named as the driver would name it" ~detail:(show r)
        (answers r && calls r = 1 && counts_are 1 0 && lines_are r [ line "retrying in 0.5s" ]));

  p_all ~min:4 "what is raised inside a query or a pause ends the back-off"
    [
      ("query", Stdlib.Sys.Break, 0);
      ("query", Foreign, 0);
      (List.hd_exn query, Stdlib.Sys.Break, 0);
      ("sleep 0.5", Stdlib.Sys.Break, 1);
    ]
    ~f:(fun (at, exn, retries) ->
      let open Setup () in
      let r = back_off ~demand:(described ()) [ out_of_memory ] ~at:(raise_at at exn) in
      let demanded = List.mem (events_of r) "demand" ~equal:String.equal in
      raises r exn && calls r = 1 && counts_are retries 0 && Bool.equal demanded (retries = 1))

let tensor id =
  Ir.Tnode.Create.node (Ir.Tnode.Default Ir.Ops.single) ~id
    ~label:(Ir.Tnode.Label.of_string (Printf.sprintf "argument %d" id))
    ~unpadded_dims:(lazy [| 1 |])
    ~padding:(lazy None)
    ()

let a = tensor 571
let b = tensor 572
let located = Map.of_alist_exn (module Ir.Tnode)
let dims : Ir.Low_level.launch_dims = { grid = [| 2; 3; 5 |]; block = [| 7; 11; 13 |] }
let on_dims = "launch f on 10, grid 2x3x5 block 7x11x13 shared 0 "

let arguments () =
  let open Setup () in
  let alloc pool_id size_in_bytes = Slab.alloc_pool device ~pool_id ~size_in_bytes in
  let free pool_id = (Option.value_exn Slab.free_pool) device ~pool_id in
  let index, bindings = Idx.get_static_symbol ~static_range:4 Idx.Empty in
  let cell = Idx.fresh_launch_param () in
  let bound = List.map (Idx.bound_symbols bindings) ~f:(fun s -> (s, cell)) in
  let launch buffers kparams () =
    Launches.submit device "f" ~launch:dims
      (Launches.args device ~log_id:77 buffers bound (List.map kparams ~f:(fun k -> ("", k))))
  in
  let everything =
    [ BI.Kparam_ptr b; Log_file_name; Kparam_ptr a; Static_idx index; Merge_buffer ]
  in
  alloc 1 64;
  alloc 2 64;
  alloc merge 16;
  let buffers =
    Launches.resolve_buffers device
      (located [ (a, { BI.pool_id = 1; offset = 24 }); (b, { BI.pool_id = 2; offset = 8 }) ])
  in
  case "arguments" (fun () ->
      cell := 3;
      let r = step (launch buffers everything) in
      p "arguments keep the parameters' order, each address with its offset" ~detail:(show r)
        (ok r && events_are r [ on_dims ^ "(#2+8, int 77, #1+24, int 3, #3+0)" ]);
      cell := 0;
      alloc merge 32;
      device.merge_buffer := Some { BI.pool_id = merge; offset = 4 };
      let r = step (launch buffers everything) in
      p "the merge buffer and the bindings are read at each launch" ~detail:(show r)
        (ok r && events_are r [ on_dims ^ "(#2+8, int 77, #1+24, int 0, #4+4)" ]));
  p_all ~min:4 "a bound value outside its range is refused before the driver is called"
    [ -1; 4; 5; !(Idx.fresh_launch_param ()) ]
    ~f:(fun value ->
      cell := value;
      match step (launch buffers everything) with
      | Error (Utils.User_error _), [], _ -> true
      | _ -> false);
  p_all ~min:3 "a parameter of another backend is refused in the backend's name"
    [ BI.Kparam_serial_scratch 8; Kparam_pool_slab 0; Kparam_pool_slots [ a ] ] ~f:(fun kparam ->
      match step (launch buffers [ kparam ]) with
      | Error (Invalid_argument message), [], _ ->
          String.is_prefix message ~prefix:"Fake_backend.link: "
      | _ -> false);
  case "a slab replaced after the link" (fun () ->
      free 1;
      alloc 1 64;
      let r = step (launch buffers [ Kparam_ptr a ]) in
      p "a routine never launches on a slab that took the place of its own" ~detail:(show r)
        (match r with Error (Fake.Use_after_free _), [], _ -> true | _ -> false));
  case "what holds the arguments" (fun () ->
      (* Freeing a pool takes its pointer out of the slab's table, so only the launch's own values
         can keep it. *)
      let[@inline never] witness pool_id =
        Gc_witness.witness (Slab.resolve_pool device { BI.pool_id; offset = 0 })
      in
      let[@inline never] link pool_id =
        ref (Some (Launches.resolve_buffers device (located [ (a, { BI.pool_id; offset = 0 }) ])))
      in
      alloc 5 64;
      let base = witness 5 and held = link 5 in
      free 5;
      let kept = Gc_witness.kept base in
      ignore (Stdlib.Sys.opaque_identity !held);
      held := None;
      p "the buffers hold the base of each slab, and nothing else does"
        (kept && Gc_witness.reclaimed base);
      let base = witness merge in
      let kept = ref false in
      let[@inline never] refused_once () =
        let args =
          Launches.args device ~log_id:0
            (Launches.resolve_buffers device (located []))
            []
            [ ("", BI.Merge_buffer) ]
        in
        let refused = ref false in
        step
          (fun () ->
            Launches.with_memory_backoff ~name:"k" ~demand:(sized ()) (fun () ->
                if !refused then ignore (Stdlib.Sys.opaque_identity args)
                else (
                  refused := true;
                  raise out_of_memory)))
          ~at:(fun name ->
            if String.equal name "sleep 0.5" then (
              free merge;
              kept := Gc_witness.kept base))
      in
      let r = refused_once () in
      p "the argument list holds the merge slab's base through a pause" ~detail:(show r)
        (ok r && !kept && Gc_witness.reclaimed base))

let log_window () =
  let open Setup () in
  let stream_name = "fake-stream" in
  let launch () = Launches.with_routine_log ~log_id:77 ~stream_name (fun () -> event "launch") in
  (* The runtimes hand over a kernel's [printf] at a synchronization, not at its launch. *)
  let print_when_synchronized name =
    if String.equal name "synchronize the context" then
      Stdio.printf "%s77: a line of the routine\n%!" !Utils.captured_log_prefix
  in
  case "the log window" (fun () ->
      let file = Utils.diagn_log_file (stream_name ^ ".log") in
      if Stdlib.Sys.file_exists file then Stdlib.Sys.remove file;
      Utils.settings.debug_log_from_routines <- true;
      Utils.settings.log_level <- 2;
      let r =
        Utils.with_stated_config
          [ ("debug_log_to_stream_files", "true"); ("never_capture_stdout", "false") ]
          (fun () -> step launch ~at:print_when_synchronized)
      in
      let logged = if Stdlib.Sys.file_exists file then Stdio.In_channel.read_lines file else [] in
      p "a logged launch is drained inside its window, and its lines reach the stream's log"
        ~detail:(show r)
        (ok r
        && events_are r [ "launch"; "synchronize the context" ]
        && List.equal String.equal logged [ "a line of the routine" ]);
      Utils.settings.debug_log_from_routines <- false;
      let r = step launch in
      p "without logging a launch is not waited for" ~detail:(show r) (events_are r [ "launch" ]))

let () =
  back_off ();
  arguments ();
  log_window ()
