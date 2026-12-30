(** A stand-in for the driver binding under the runtime code CUDA and HIP share
    ({!Ir.Cuda_like_driver}), so that the production code runs on a host with no GPU. Nothing here
    links a backend.

    It allocates nothing: a pointer is an identity with the bindings' freed flag. Each driver call
    is handed to [on_call], which can record it, use the slab from inside it, or raise in the
    driver's place. The free follows the bindings' documented order (the flag set before the call,
    cleared when the driver refuses). What it does not model is the driver: timing, streams that run
    behind the host, and memory contents. *)

open Base
module Driver_intf = Ir.Cuda_like_driver

type call =
  | Set_current of int
  | Query_memory
  | Alloc of { size_in_bytes : int }
  | Free of int
  | Memset of { stream : int; ptr : int; offset : int; length : int }
[@@deriving sexp_of]

type status = Out_of_memory | Invalid_value

exception Driver_error of { status : status; message : string }

(* Each application is a driver of its own, so every case starts from an empty one. *)
module Make () = struct
  let on_call : (call -> unit) ref = ref (fun _ -> ())
  let call c = !on_call c
  let free_memory = 1000

  module Driver = struct
    module Device = struct
      let get_free_and_total_mem () =
        call Query_memory;
        (free_memory, 2 * free_memory)
    end

    module Deviceptr = struct
      type t = { id : int; mutable freed : bool }

      let next = ref 0

      let mem_alloc ~size_in_bytes =
        call (Alloc { size_in_bytes });
        Int.incr next;
        { id = !next; freed = false }

      let mem_free ptr =
        if not ptr.freed then (
          ptr.freed <- true;
          try call (Free ptr.id)
          with Driver_error _ as refusal ->
            ptr.freed <- false;
            raise refusal)

      let is_freed ptr = ptr.freed
    end

    module Stream = struct
      type t = int

      let memset_d8 ?(offset = 0) (ptr : Deviceptr.t) _byte ~length stream =
        call (Memset { stream; ptr = ptr.id; offset; length })
    end

    let error_of_exn = function
      | Driver_error { status; message } ->
          Some
            {
              Driver_intf.status =
                (match status with
                | Out_of_memory -> "FAKE_ERROR_OUT_OF_MEMORY"
                | Invalid_value -> "FAKE_ERROR_INVALID_VALUE");
              message;
              out_of_memory = (match status with Out_of_memory -> true | Invalid_value -> false);
            }
      | _ -> None
  end

  module Device_config = struct
    (* The context [Backend.set_current] selects. *)
    type dev = int
    type runner = Driver.Stream.t
    type event = unit

    let sexp_of_dev = Int.sexp_of_t
    let sexp_of_runner = Int.sexp_of_t
    let sexp_of_event = Unit.sexp_of_t
    let name = "fake"
  end

  module Device_types = Ir.Backend_impl.Device_types_ll (Device_config)

  module Backend = struct
    module Driver = Driver
    include Device_types

    let set_current context = call (Set_current context)
  end
end
