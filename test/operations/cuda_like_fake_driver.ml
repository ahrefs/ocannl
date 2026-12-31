(** A stand-in for the driver binding under the runtime code CUDA and HIP share
    ({!Ir.Cuda_like_driver}), so that the production code runs on a host with no GPU. Nothing here
    links a backend.

    It allocates nothing: a pointer, a graph and an exec are each an identity with the bindings'
    freed flag. Each driver call is handed to [on_call], which can record it, use the shared code
    from inside it, or raise in the driver's place. The flags follow the bindings: set before the
    call, and cleared when the driver refuses a free, but not when it refuses to destroy a graph, an
    exec or a stream. A refused call changes no other state.

    It models what graph capture must respect: a stream is capturing from the begin to the end that
    succeeds, a launched exec is pending until its stream is synchronized or found ready, and any
    use of a destroyed stream but another destruction raises, as in the bindings. {!Make.violations}
    lists the uses the driver would fault on. What it does not model is the driver: timing, streams
    that run behind the host, and memory contents. Nor does it retain the arguments of a launch, as
    the bindings' streams do. *)

open Base
module Driver_intf = Ir.Cuda_like_driver

type call =
  | Set_current of int
  | Query_memory
  | Alloc of { size_in_bytes : int }
  | Free of int
  | Memset of { stream : int; ptr : int; offset : int; length : int }
  | Create_stream of { stream : int; non_blocking : bool }
  | Host_to_device of { stream : int; ptr : int; offset : int; bytes : int }
  | Device_to_host of { stream : int; ptr : int; offset : int; bytes : int }
  | Device_to_device of { stream : int; dst : int * int; src : int * int; bytes : int }
      (** Each end is a pointer and an offset. *)
  | Peer_to_peer of {
      stream : int;
      dst : int * int;
      dst_context : int;
      src : int * int;
      src_context : int;
      bytes : int;
    }
  | Synchronize of int
  | Query_stream of int
  | Destroy_stream of int
  | Begin_capture of { stream : int; relaxed : bool }
  | End_capture of int
  | Instantiate of int
  | Launch_graph of { exec : int; stream : int }
  | Destroy_graph of int
  | Destroy_exec of int
  | Synchronize_context
  | Launch_kernel of {
      func : string;
      grid : int list;
      block : int list;
      shared_mem_bytes : int;
      stream : int;
      args : string list;
    }
[@@deriving sexp_of]

(** One line for a call, in the words the tests' claims use. *)
let call_name : call -> string = function
  | Set_current context -> Printf.sprintf "current %d" context
  | Query_memory -> "query"
  | Alloc { size_in_bytes } -> Printf.sprintf "alloc %d" size_in_bytes
  | Free ptr -> Printf.sprintf "free #%d" ptr
  | Memset { stream; ptr; offset; length } ->
      Printf.sprintf "memset stream %d #%d+%d for %d" stream ptr offset length
  | Create_stream { stream; non_blocking } ->
      Printf.sprintf "create stream %d%s" stream (if non_blocking then "" else " blocking")
  | Host_to_device { stream; ptr; offset; bytes } ->
      Printf.sprintf "stream %d: host to #%d+%d, %d B" stream ptr offset bytes
  | Device_to_host { stream; ptr; offset; bytes } ->
      Printf.sprintf "stream %d: #%d+%d to host, %d B" stream ptr offset bytes
  | Device_to_device { stream; dst = dst, dst_offset; src = src, src_offset; bytes } ->
      Printf.sprintf "stream %d: #%d+%d to #%d+%d, %d B" stream src src_offset dst dst_offset bytes
  | Peer_to_peer
      { stream; dst = dst, dst_offset; dst_context; src = src, src_offset; src_context; bytes } ->
      Printf.sprintf "stream %d: #%d+%d of %d to #%d+%d of %d, %d B" stream src src_offset
        src_context dst dst_offset dst_context bytes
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
  | Synchronize_context -> "synchronize the context"
  | Launch_kernel { func; grid; block; shared_mem_bytes; stream; args } ->
      let dims dims = String.concat ~sep:"x" (List.map dims ~f:Int.to_string) in
      Printf.sprintf "launch %s on %d, grid %s block %s shared %d (%s)" func stream (dims grid)
        (dims block) shared_mem_bytes (String.concat ~sep:", " args)

type status = Out_of_memory | Invalid_value

exception Driver_error of { status : status; message : string }

exception Use_after_free of string
(** The bindings' own check, which is no driver error. *)

(* Each application is a driver of its own, so every case starts from an empty one. *)
module Make () = struct
  let on_call : (call -> unit) ref = ref (fun _ -> ())
  let call c = !on_call c
  let free_memory = 1000
  let total_memory = 2000

  (* The driver's state, by identity. *)
  let capturing : int list ref = ref []
  let busy_streams : int list ref = ref []
  let pending : (int * int) list ref = ref []
  let destroyed_execs : int list ref = ref []
  let destroyed_streams : int list ref = ref []
  let violations : string list ref = ref []
  let is_capturing stream = List.mem !capturing stream ~equal:Int.equal
  let violate what = violations := what :: !violations

  (* A violation too, because the exit teardown swallows what a poll raises. *)
  let use_stream func stream =
    if List.mem !destroyed_streams stream ~equal:Int.equal then (
      violate (func ^ " on a destroyed stream");
      raise (Use_after_free func))

  let settle stream = pending := List.filter !pending ~f:(fun (_, s) -> s <> stream)

  module Driver = struct
    module Device = struct
      let get_free_and_total_mem () =
        call Query_memory;
        (free_memory, total_memory)
    end

    module Context = struct
      let synchronize () = call Synchronize_context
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
      let string_of ptr = Printf.sprintf "0x%d" ptr.id

      type region = { base : t; offset_bytes : int }

      let offset base ~bytes = { base; offset_bytes = bytes }
    end

    module Module = struct
      type func = string
    end

    module Stream = struct
      type t = int

      (* Apart from the ids the tests give the streams they do not create. *)
      let created = ref 100

      let create ?(non_blocking = false) ?lower_priority:_ () =
        let stream = !created + 1 in
        call (Create_stream { stream; non_blocking });
        created := stream;
        stream

      let live func (ptr : Deviceptr.t) = if ptr.freed then raise (Use_after_free func)

      (* As the bindings: without a length, what is left of the array's size past the offset. *)
      let host_bytes array ~length ~offset =
        match length with
        | Some cells -> cells * Bigarray.kind_size_in_bytes (Bigarray.Genarray.kind array)
        | None -> Bigarray.Genarray.size_in_bytes array - offset

      let memcpy_H_to_D ?host_offset:_ ?length ?dst_offset:(offset = 0) ~dst ~src stream =
        use_stream "Stream.memcpy_H_to_D" stream;
        live "Stream.memcpy_H_to_D" dst;
        call
          (Host_to_device { stream; ptr = dst.id; offset; bytes = host_bytes src ~length ~offset })

      let memcpy_D_to_H ?host_offset:_ ?length ?src_offset:(offset = 0) ~dst ~src stream =
        use_stream "Stream.memcpy_D_to_H" stream;
        live "Stream.memcpy_D_to_H" src;
        call
          (Device_to_host { stream; ptr = src.id; offset; bytes = host_bytes dst ~length ~offset })

      let memcpy_D_to_D ?kind:_ ?length:_ ?size_in_bytes ?(dst_offset = 0) ?(src_offset = 0) ~dst
          ~src stream =
        use_stream "Stream.memcpy_D_to_D" stream;
        live "Stream.memcpy_D_to_D" dst;
        live "Stream.memcpy_D_to_D" src;
        call
          (Device_to_device
             {
               stream;
               dst = (dst.id, dst_offset);
               src = (src.id, src_offset);
               bytes = Option.value_exn size_in_bytes;
             })

      let memset_d8 ?(offset = 0) (ptr : Deviceptr.t) _byte ~length stream =
        use_stream "Stream.memset_d8" stream;
        call (Memset { stream; ptr = ptr.id; offset; length })

      let synchronize stream =
        use_stream "Stream.synchronize" stream;
        if is_capturing stream then violate "synchronized a capturing stream";
        call (Synchronize stream);
        settle stream

      let is_ready stream =
        use_stream "Stream.is_ready" stream;
        call (Query_stream stream);
        let ready = not (List.mem !busy_streams stream ~equal:Int.equal) in
        if ready then settle stream;
        ready

      let destroy stream =
        if not (List.mem !destroyed_streams stream ~equal:Int.equal) then (
          destroyed_streams := stream :: !destroyed_streams;
          call (Destroy_stream stream))

      type kernel_param =
        | Tensor of Deviceptr.t
        | Tensor_at of Deviceptr.region
        | Int of int
        | Size_t of Unsigned.size_t
        | Single of float
        | Double of float

      let launch_kernel func ~grid_dim_x ?(grid_dim_y = 1) ?(grid_dim_z = 1) ~block_dim_x
          ?(block_dim_y = 1) ?(block_dim_z = 1) ~shared_mem_bytes stream params =
        use_stream "Stream.launch_kernel" stream;
        let pointer (ptr : Deviceptr.t) offset =
          if ptr.freed then raise (Use_after_free "Stream.launch_kernel");
          Printf.sprintf "#%d+%d" ptr.id offset
        in
        let args =
          List.map params ~f:(function
            | Tensor ptr -> pointer ptr 0
            | Tensor_at { base; offset_bytes } -> pointer base offset_bytes
            | Int i -> Printf.sprintf "int %d" i
            | Size_t n -> "size_t " ^ Unsigned.Size_t.to_string n
            | Single x -> Printf.sprintf "single %h" x
            | Double x -> Printf.sprintf "double %h" x)
        in
        call
          (Launch_kernel
             {
               func;
               grid = [ grid_dim_x; grid_dim_y; grid_dim_z ];
               block = [ block_dim_x; block_dim_y; block_dim_z ];
               shared_mem_bytes;
               stream;
               args;
             })
    end

    module Graph = struct
      type t = { id : int; mutable destroyed : bool }
      type exec = { exec : int; mutable exec_destroyed : bool }
      type capture_mode = GLOBAL | THREAD_LOCAL | RELAXED

      let graphs = ref 0

      (* Every exec, newest first. The bindings' finalizer also keeps an exec reachable until it is
         destroyed. *)
      let execs : exec list ref = ref []

      let begin_capture ?(mode = GLOBAL) stream =
        use_stream "Graph.begin_capture" stream;
        if is_capturing stream then violate "began a capture inside another";
        call
          (Begin_capture
             {
               stream;
               relaxed = (match mode with RELAXED -> true | GLOBAL | THREAD_LOCAL -> false);
             });
        capturing := stream :: !capturing

      let end_capture stream =
        use_stream "Graph.end_capture" stream;
        call (End_capture stream);
        if not (is_capturing stream) then
          raise (Driver_error { status = Invalid_value; message = "fake_end_capture" });
        capturing := List.filter !capturing ~f:(fun s -> s <> stream);
        Int.incr graphs;
        { id = !graphs; destroyed = false }

      let instantiate graph =
        if graph.destroyed then raise (Use_after_free "Graph.instantiate");
        call (Instantiate graph.id);
        let exec = { exec = List.length !execs + 1; exec_destroyed = false } in
        execs := exec :: !execs;
        exec

      let launch exec stream =
        if exec.exec_destroyed then raise (Use_after_free "Graph.launch");
        use_stream "Graph.launch" stream;
        if is_capturing stream then violate "launched a graph on a capturing stream";
        call (Launch_graph { exec = exec.exec; stream });
        pending := (exec.exec, stream) :: !pending

      let destroy graph =
        if not graph.destroyed then (
          graph.destroyed <- true;
          call (Destroy_graph graph.id))

      let exec_destroy exec =
        if not exec.exec_destroyed then (
          exec.exec_destroyed <- true;
          if List.Assoc.mem !pending exec.exec ~equal:Int.equal then
            violate "destroyed an exec whose launch is pending";
          call (Destroy_exec exec.exec);
          destroyed_execs := exec.exec :: !destroyed_execs)
    end

    let out_of_memory_status = "FAKE_ERROR_OUT_OF_MEMORY"

    let error_of_exn = function
      | Driver_error { status; message } ->
          Some
            {
              Driver_intf.status =
                (match status with
                | Out_of_memory -> out_of_memory_status
                | Invalid_value -> "FAKE_ERROR_INVALID_VALUE");
              message;
              out_of_memory = (match status with Out_of_memory -> true | Invalid_value -> false);
            }
      | _ -> None
  end

  module Device_config = struct
    type dev = {
      context : int;  (** What [Backend.set_current] selects. *)
      graph_execs : (Driver.Graph.exec Ir.Backend_impl.Weak_registry.t[@sexp.opaque]);
    }
    [@@deriving sexp_of]

    type runner = Driver.Stream.t
    type event = unit

    let sexp_of_runner = Int.sexp_of_t
    let sexp_of_event = Unit.sexp_of_t
    let name = "fake"
  end

  module Device_types = Ir.Backend_impl.Device_types_ll (Device_config)

  module Backend = struct
    module Driver = Driver
    include Device_types

    let set_current (dev : dev) = call (Set_current dev.context)
    let display_name = "FAKE"
    let error_prefix = "Fake_backend"
    let graph_execs (dev : dev) = dev.graph_execs

    let memcpy_peer ~size_in_bytes ~dst_offset ~src_offset ~(dst : Driver.Deviceptr.t)
        ~(dst_dev : dev) ~(src : Driver.Deviceptr.t) ~(src_dev : dev) stream =
      call
        (Peer_to_peer
           {
             stream;
             dst = (dst.id, dst_offset);
             dst_context = dst_dev.context;
             src = (src.id, src_offset);
             src_context = src_dev.context;
             bytes = size_in_bytes;
           })
  end

  let dev context : Device_types.dev =
    { context; graph_execs = Ir.Backend_impl.Weak_registry.create () }
end
