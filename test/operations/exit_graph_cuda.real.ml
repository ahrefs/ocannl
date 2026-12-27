(* gh-ocannl-3100: [exec_destroy] is idempotent. Only a successful driver call counts, including
   when the same exec is visited through both the cache and the device. Each child opens one device
   stream and keeps the hook installed through process exit. *)
let observe () =
  let previous = !Cuda.cuda_call_hook in
  let created = Atomic.make 0 and destroyed = Atomic.make 0 in
  let at_stream = Atomic.make (-1) in
  Cuda.cuda_call_hook :=
    Some
      (fun ~message ~status ->
        Option.iter (fun hook -> hook ~message ~status) previous;
        if Cuda.is_success status then
          match message with
          | "cu_graph_instantiate_with_flags" -> Atomic.incr created
          | "cu_graph_exec_destroy" -> Atomic.incr destroyed
          | "cu_stream_destroy" ->
              ignore (Atomic.compare_and_set at_stream (-1) (Atomic.get destroyed))
          | _ -> ());
  Utils.exit_teardown_observer :=
    Some
      (fun ~what:_ _ ->
        Printf.printf "driver destroyed before stream: %d\ndriver destroyed after teardown: %d\n%!"
          (Atomic.get at_stream) (Atomic.get destroyed));
  fun () ->
    Printf.printf "driver created: %d\ndriver destroyed before exit: %d\n%!" (Atomic.get created)
      (Atomic.get destroyed)
