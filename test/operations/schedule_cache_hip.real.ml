(* Whether hiprtc reports the headers a compile read, asked of a header only this probe includes:
   comgr's compilation cache, or a toolchain ignoring the dependency options, makes the list
   unavailable, and the backend's header digest is then absent by contract. *)
let dependency_list_available () =
  let dir = Filename.temp_dir "ocannl_dependency_probe_" "" in
  let header = Filename.concat dir "ocannl_dependency_probe.h" in
  Out_channel.with_open_text header (fun oc -> output_string oc "#define PROBE_MARKER 1\n");
  let available =
    match
      Hiprtc.compile_to_code_with_includes
        ~hip_src:
          "#include \"ocannl_dependency_probe.h\"\n\
           extern \"C\" __global__ void ocannl_dependency_probe() {}\n"
        ~name:"ocannl_dependency_probe.hip"
        ~options:[ "-I" ^ dir ]
        ~with_debug:false
    with
    | code -> (
        match Hiprtc.included_files code with
        | Some files ->
            List.exists (fun f -> String.ends_with ~suffix:"ocannl_dependency_probe.h" f) files
        | None -> false)
    | exception (Hiprtc.Hiprtc_error _ | Hiprtc.Library_not_found _) -> false
  in
  Sys.remove header;
  Sys.rmdir dir;
  available
