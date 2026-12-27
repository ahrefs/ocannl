let observe ~instantiated ~destroyed ~stream_destroyed =
  let previous = !Cuda.cuda_call_hook in
  Cuda.cuda_call_hook :=
    Some
      (fun ~message ~status ->
        Option.iter (fun hook -> hook ~message ~status) previous;
        if Cuda.is_success status then
          match message with
          | "cu_graph_instantiate_with_flags" -> instantiated ()
          | "cu_graph_exec_destroy" -> destroyed ()
          | "cu_stream_destroy" -> stream_destroyed ()
          | _ -> ())
