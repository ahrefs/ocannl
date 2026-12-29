(** Checks of rendered text and of what a backend's compiler says about it: the operand-evaluation
    contract of the operator renderings, the test seams that make a kernel's own compile check
    builtin arguments and result types, and the reading of a failed compile's report. {!Ir.C_syntax}
    includes this module. *)

open Base
open C_syntax_intf

val blend_local_a : string
(** The local a [Blend_over_locals] blend binds its first arm to; tests find blends by it. *)

(** The [Blend_over_locals] renderings, shared by the emitter and
    {!operand_conditionality_violations}. *)
module Over_locals : sig
  val blend_where :
    wrap:blend_wrapper ->
    decl:string ->
    ternop_syntax:
      (Ops.prec ->
      Ops.ternop ->
      PPrint.document ->
      PPrint.document ->
      PPrint.document ->
      PPrint.document) ->
    Ops.prec ->
    PPrint.document ->
    PPrint.document ->
    PPrint.document ->
    PPrint.document

  val blend_gate :
    wrap:blend_wrapper ->
    decl:string ->
    binop_syntax:(Ops.prec -> Ops.binop -> PPrint.document -> PPrint.document -> PPrint.document) ->
    Ops.prec ->
    Ops.binop ->
    PPrint.document ->
    PPrint.document ->
    PPrint.document
end

val operand_conditionality_violations :
  ternop_syntax:
    (Ops.prec ->
    Ops.ternop ->
    PPrint.document ->
    PPrint.document ->
    PPrint.document ->
    PPrint.ToBuffer.document) ->
  binop_syntax:
    (Ops.prec -> Ops.binop -> PPrint.document -> PPrint.document -> PPrint.ToBuffer.document) ->
  select_blend_syntax:(Ops.prec -> select_blend option) ->
  string List.t
(** Where a backend's operator renderings break the operand-evaluation contract; [[]] when nowhere.
*)

(** Builtin parameter guards: a test seam checking builtin calls pass arguments without narrowing.
*)
module Param_guards : sig
  val parameter_types : key:string -> string -> (string list, string) Result.t
  (** The parameter types of the function [key] that a table entry's [definition] defines, read off
      its signature, or why there are none to guard: {!a_macro} and {!not_a_function} for an entry
      that is no function, another reason for a function the guard skips. *)

  val a_macro : string
  (** The reason given for a macro. *)

  val not_a_function : string
  (** The reason given for an entry that names [key] nowhere as a call or a definition: a type, a
      constant, a header. *)

  val prelude : param_guard_dialect -> string
  (** The helpers the guards of {!guard} expand to, emitted once before them. *)

  val guard : param_guard_dialect -> key:string -> string list -> string
  (** The macro shadowing [key], whose parameters have these types. *)

  val with_guards : ?guard:bool -> ?overrides:(string * string) list -> (unit -> 'a) -> 'a
  (** [with_guards ?guard ?overrides f] runs [f] with every kernel prelude of a backend that
      declares a {!Ir.C_syntax_intf.param_guard_dialect} guarding the functions the kernel calls
      (unless [guard] is [false]), and with each [(key, definition)] of [overrides] replacing that
      key's definition in the backend's table -- how a test plants a defect, and shows both that it
      compiles unguarded and that the guards catch it. A test seam: kernels are never guarded
      outside it. An override naming a key the table lacks fails the prelude's assembly. *)

  val active : unit -> (bool * (string * string) list) option
  (** [Some (guard, overrides)] inside {!with_guards}, [None] outside it. *)

  val note_emitted : int -> unit
  (** Add to {!emitted}: how many guards a prelude just assembled carries. *)

  val emitted : unit -> int
  (** How many guards the preludes assembled in this process carried: zero where no backend declares
      a dialect, which is how a test sees that its guards were never emitted. *)
end

(** Result-type probes (gh-ocannl-2117): a test seam asserting, at compile time, the type of each
    scalar a kernel renders at a float precision. Scope collapse assumes that where
    {!Low_level.typed_at} holds, the rendered text already has the type a local of its precision is
    declared with ([typ_of_prec]); under {!Result_type_probes.with_probes} every such node of every
    kernel, leaves included, fails the backend's compile unless it does. Not probed: the
    explicit-SIMD lanes, integer compute precisions (whose scopes never collapse), and MMA
    fragments. *)
module Result_type_probes : sig
  type claim = prec:Ops.prec -> Low_level.scalar_t -> bool
  (** Which nodes a probe asserts on: those rendered at [prec] it holds for. *)

  val call : string
  (** The macro or function a probe calls: a kernel mentioning it needs {!prelude}. *)

  val marker : string
  (** A string every probe's failure message carries, so a test can tell a result-type failure from
      another compile failure. *)

  val prelude : result_probe_dialect -> string
  (** The definition of {!call}. *)

  val wrap : result_probe_dialect -> typ:string -> what:string -> PPrint.document -> PPrint.document
  (** The operand, evaluated once and unconverted, asserted at compile time to have type [typ];
      [what] names it in the failure. *)

  val describe : prec:Ops.prec -> Low_level.scalar_t -> string
  (** The [what] of a node rendered at [prec]. *)

  val with_probes : ?claim:claim -> ?asserted:(Ops.prec -> Ops.prec) -> (unit -> 'a) -> 'a
  (** [with_probes ?claim ?asserted f] runs [f] with every kernel rendered in it probed wherever
      [claim] (default {!Low_level.typed_at}) holds, each probe asserting the type of [asserted]
      applied to the node's precision (default the identity). A test seam: kernels are never probed
      outside it. A test passes another [claim], or an [asserted] naming a type the node does not
      have, to show that a backend's compiler refuses a probe on a type it does not hold. *)

  val active : unit -> claim option
  (** The claim inside {!with_probes}, [None] outside it. *)

  val asserted_prec : Ops.prec -> Ops.prec
  (** The precision whose type a probe at this precision asserts. *)

  val note_emitted : unit -> unit
  (** Count one rendered probe in {!emitted}. *)

  val emitted : unit -> int
  (** How many probes the kernels rendered in this process carried. *)
end

val diagnostic_scopes : String.t -> ([> `Error | `Other | `Unscoped ] * String.t) List.t
(** Each line of a compiler report paired with its diagnostic's severity, or [`Unscoped]. *)

val routine_name_in_diagnostics : routine_names:String.t List.t -> String.t -> String.t option
(** The first of [routine_names] whose declaration a compiler's error report blames, if any. *)

val codegen_bug_claim_prefix : string
(** The opening of the sentence a compile-failure report blames OCANNL's codegen with. *)

val codegen_bug_claim : artifact:String.t -> String.t
(** The one-line codegen-bug sentence, asking for [artifact]. *)

val compiler_rejection :
  backend:string ->
  ?kernel:string ->
  ?status:string ->
  artifact:string ->
  ?invocation:string ->
  compiler:string ->
  string ->
  Schedule_outcome.cause
(** [compiler_rejection ~backend ~artifact ~compiler output] is the typed decline of a kernel whose
    generated code [compiler] rejected with [output], at {!Schedule_outcome.compiler_stage}. *)

val missing_include : String.t -> bool
(** Whether a failed compile's report says a header could not be opened: a toolchain fault. *)

val attribute_routine_name_failure :
  ?report:string ->
  routine_names:(String.t * String.t) List.t ->
  exn ->
  Stdlib.Printexc.raw_backtrace ->
  'a
(** Re-raise a failed compile, as a [Utils.User_error] naming the routine when its name caused it.
*)

val with_compiler_options :
  compiler:String.t ->
  options:string list ->
  enrich:(exn -> suffix:String.t -> exn Option.t) ->
  (unit -> 'a) ->
  'a
(** Run [compile], attaching the compiler's options to an exception [enrich] recognizes. *)
