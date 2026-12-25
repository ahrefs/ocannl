open Base
open Ir

module Missing (Config : sig
  val name : string
  val backend_facts : Backend_intf.backend_facts
end) =
struct
  type buffer_ptr
  type dev
  type runner
  type event

  open struct
    let detail = "missing -- install the corresponding library"
    let message = "Backend " ^ Config.name ^ " " ^ detail
    let missing () = failwith message
  end

  let sexp_of_dev _dev = missing ()
  let sexp_of_runner _runner = missing ()
  let sexp_of_event _event = missing ()
  let name = Config.name

  type nonrec device = (dev, runner, event) Backend_intf.device

  let sexp_of_device _device = missing ()

  type nonrec context = (dev, runner, event) Backend_intf.context

  let sexp_of_context _context = missing ()
  let alloc_pool _device ~pool_id:_ ~size_in_bytes:_ = missing ()
  let free_pool = None
  let has_pool _device ~pool_id:_ = false
  let zero_ranges _device _ranges = missing ()
  let make_device _dev _runner ~ordinal:_ = missing ()
  let make_context ?ctx_buffers:_ ?optimize_ctx:_ _device = missing ()
  let make_child ?ctx_buffers:_ ?optimize_ctx:_ ?merge_buffer_node:_ _context = missing ()
  let get_name _device = missing ()
  let sexp_of_buffer_ptr _buffer_ptr = missing ()
  let event_device_id _event = None
  let sync _event = missing ()
  let is_done _event = missing ()
  let will_wait_for _context = missing ()
  let get_used_memory _device = missing ()
  let get_free_and_total_memory _device = missing ()
  let get_global_debug_info () = missing ()

  (* The deliberate non-enumerating dump of [Backend_intf.parse_static_properties]' contract
     (gh-ocannl-710): the group atom does NOT end in ["_devices"], so a reader can tell this is not
     a list of devices without having to guess from an unfamiliar child. *)
  let static_properties () =
    Sexp.List
      [ Sexp.Atom (Config.name ^ "_missing"); Sexp.List [ Sexp.Atom "error"; Sexp.Atom message ] ]

  let timing_identity _ = None
  let complete_timing_identity _ identity = identity
  let hardware_limits () = Backend_intf.no_hardware_limits
  let thread_scratch_limit _device = None
  let codegen_capabilities () = Backend_intf.no_codegen_capabilities

  (* The real backend's facts, not a placeholder's: static, they answer without the library, and a
     test on a box without the toolkit still models this backend's scheduling through them. *)
  let backend_facts = Config.backend_facts
  let classify_failure _phase _exn = None
  let bounded_await = None
  let align_timing_queue _device ~await:_ = None
  let await _device = missing ()
  let all_work _device = missing ()
  let is_idle _device = missing ()

  (* Device acquisition is the discovery seam [Context.auto] falls through on, so it signals the
     narrow [Backend_unavailable] rather than a generic [Failure]. The remaining stubs keep
     [failwith]: reaching them means a caller already holds a device of a backend that has none. *)
  let get_device ~ordinal:_ =
    raise @@ Backend_intf.Backend_unavailable { backend = Config.name; detail }

  let num_devices () = 0
  let from_host ~dst:_ ~dst_loc:_ _nd = missing ()
  let to_host ~src:_ ~src_loc:_ _nd = missing ()
  let device_to_device _tn = missing ()

  type code

  let sexp_of_code _code = missing ()

  type code_batch

  let sexp_of_code_batch _code_batch = missing ()
  let compile ~name:_ _unit_bindings _optimized = missing ()
  let compile_batch ~names:_ _unit_bindings _optimizeds = missing ()
  let link _context _code = missing ()
  let link_batch _context _code_batch = missing ()
  let sequence_segments _context ~name:_ ~bindings:_ ~uses_merge_buffer:_ _tasks = missing ()
end
