module Impl : sig
  include Ir.Backend_impl.Lowered_backend

  val routine_name_probe : unit -> Ir.C_syntax.routine_name_probe
  (** What [tools/vendor_idents.exe] measures this backend's routine-name table through
      (gh-ocannl-1338): the kernel prelude, [newLibraryWithSource:] on the first device under the
      options a link compiles with, and the routine-name mangling. *)
end

val host_capabilities : unit -> (string * string) list
(** The host-side capabilities this backend probes without opening a device (gh-ocannl-1038): the
    Metal math API the running runtime's compile options accept ([metal_math_api], the same query
    every compile makes, named by [Compiler_options.metal_math_api_name]), the Metal Toolchain's
    [xcrun -sdk macosx metal --version] line or [absent] ([metal_toolchain], gh-ocannl-1828: the
    compiler a test's AIR census re-compiles a run's artifact with, which the backend itself never
    runs), and the bundled driver's macOS build when available ([metal_driver_build]).
    {!Context.host_capabilities} collects them. *)

val host_capabilities_from : system_version_plist:string -> (string * string) list
(** Same probes with a supplied system version plist, for testing build changes in isolation. *)

val with_select_rendering_policy :
  policy:Ir.Backend_intf.select_blend_policy -> (unit -> 'a) -> 'a * string list
(** Run a synchronous comparison on the calling domain with Metal's value selects rendered under
    [policy] ({!Ir.Backend_intf.with_select_rendering_policy}) and return the full emitted source of
    each compile in order. *)

val with_select_rendering : blend:bool -> (unit -> 'a) -> 'a * string list
(** Shorthand for {!with_select_rendering_policy} with [Blend_speculable] when [blend] is true and
    [No_blend] otherwise (gh-ocannl-2326, gh-ocannl-2400). *)

(** What {!device_open_test_hook} is told. *)
type device_open_event =
  | Creating_queue
      (** A device open, holding the ordinal's initialization lock, is about to create its command
          queue. *)
  | Waiting_for_open
      (** A device open found the ordinal unopened and its initialization lock held, and is about to
          block on it. *)

val device_open_test_hook : (device_open_event -> unit) option ref
(** Test-only: when set, called on the opening domain at each {!device_open_event} -- so a
    concurrent-open probe can hold the first opener at queue creation until its peer's outcome is
    observable (gh-ocannl-2764). *)
