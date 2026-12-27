let observe ~instantiated ~destroyed ~stream_destroyed =
  let previous = !Hip.hip_call_hook in
  Hip.hip_call_hook :=
    Some
      (fun ~message ~status ->
        Option.iter (fun hook -> hook ~message ~status) previous;
        if Hip.is_success status then
          match message with
          | "hip_graph_instantiate_with_flags" -> instantiated ()
          | "hip_graph_exec_destroy" -> destroyed ()
          | "hip_stream_destroy" -> stream_destroyed ()
          | _ -> ())
