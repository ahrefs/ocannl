(* Query the loaded driver and compiler independently of the backend's cache identity. *)
let versions () = (Cuda.driver_get_version (), Nvrtc.version ())
