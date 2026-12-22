(** The names of emitted C-family source: harvesting them from rendered text, the tables of words no
    tensor node or routine may take, the templates the emitter derives its own names from, and the
    builtins it calls by name. {!Ir.C_syntax} includes this module. *)

open Base

val extract_idents : string -> string list
(** The identifier-like substrings of a text, a numeric literal's suffix excluded. *)

val all_precs : Ops.prec List.t
(** Every storage-bearing precision: an alias of {!Ops.storage_precs}. *)

val dialect_probe : (unit -> 'a) -> 'a option
(** Run a backend's syntax hook: [None] where it refuses the pair with [Invalid_argument] or
    {!Utils.User_error}; any other exception propagates. *)

val op_syntax_idents :
  ternop_syntax:
    (Ops.prec ->
    Ops.ternop ->
    PPrint.document ->
    PPrint.document ->
    PPrint.document ->
    PPrint.document) ->
  binop_syntax:(Ops.prec -> Ops.binop -> PPrint.document -> PPrint.document -> PPrint.document) ->
  unop_syntax:(Ops.prec -> Ops.unop -> PPrint.document -> PPrint.document) ->
  vec_unop_syntax:(Ops.prec -> Ops.vec_unop -> PPrint.document -> PPrint.document) ->
  convert_precision:(from:Ops.prec -> to_:Ops.prec -> string * string) ->
  string list
(** Every function and type name a backend's operator and conversion renderings can emit. *)

val builtin_idents : ('a * 'b * 'c) List.t -> 'a List.t
(** The names a builtins table defines (its entries' keys), for a backend's [ident_blacklist]. *)

val builtin_definitions :
  (String.t * 'a * String.t List.t) List.t -> keys:String.t List.t -> 'a List.t
(** The definitions [keys] need from a builtins table, dependencies included, in table order. *)

val vec_widen_macro : store_prec:Ops.prec -> prec:Ops.prec -> lanes:int -> String.t option
(** The cc builtin widening a 16-bit-storage vector to [lanes] lanes of [prec]; [None] otherwise. *)

val vec_narrow_macro : store_prec:Ops.prec -> prec:Ops.prec -> lanes:int -> String.t option
(** The cc builtin narrowing [lanes] lanes of [prec] to 16-bit storage; [None] otherwise. *)

val partial_staging_idents : string * string
(** The [(bits, conv)] locals a register tile's partial bf16/fp16 column is staged through. *)

val log_set_temporary : string
(** The temporary a routine-logging [Set] / [Set_dynamic] copies its stored value into. *)

val log_set_local_temporary : string
(** The temporary a routine-logging [Set_local] copies its assigned value into. *)

val vec_result_temporary : string
(** The vector temporary a [Set_from_vec] computes its lanes into. *)

val fixed_temporaries : string list
(** The three temporaries above: names the renderers declare outside every reserved namespace. *)

val derived_name : String.t * String.t -> String.t -> String.t
(** The identifier [prefix ^ base ^ suffix] a derivation template spells from [base]. *)

val mem_alias_derivation : string * string
(** Derivation template of a local array's alias pointer. *)

val heap_local_derivation : string * string
(** Derivation template of the allocation a heap-declared local array points into. *)

val grid_chunk_derivations : (string * string) * (string * string) * (string * string)
(** Derivation templates of a pool-chunked [Grid] loop's chunk index, lower and upper bounds. *)

val lane_reduce_derivations : (string * string) * (string * string)
(** Derivation templates of a lane all-reduce's value and partials. *)

val warp_reduce_derivations : (string * string) * (string * string)
(** Derivation templates of a warp-shuffle reduction's value and partials. *)

val mma_fragment_derivation : string * string
(** Derivation template of an MMA fragment register, applied to its node's uid. *)

val acc_touched_derivation : string * string
(** Derivation template of a guarded localized accumulator's write-back flag, applied to its scope
    id. *)

val minted_derivations : (string * string) list
(** Every derivation template the emitter mints names with, for the kernel code cache's renaming. *)

val vec_widen_rows_macros :
  store_prec:Ops.prec -> prec:Ops.prec -> lanes:int -> (string * string) option
(** The [(pack, row)] cc builtins a register tile's A column widens through; [None]: per-row
    widening. *)

val c_keywords : string list
(** The words C reserves, with the scaffolding names every rendering emits. *)

val c_stdlib_macros : string list
(** Macro names the C preludes' headers define: no identifier may take one. *)

val c_stdlib_idents : string list
(** Function and type names the C preludes' headers declare: routine names alone avoid them. *)

val cpp_keywords : string list
(** The words C++ reserves beyond C's, for the CUDA, HIP and MSL backends' blacklists. *)

val implementation_reserved : String.t -> bool
(** Whether [name] lies in the implementation-reserved namespace: [__x] or [_X]. *)

val system_macro_idents : string list
(** Predefined compiler macros outside the reserved namespace ([linux], [unix], ...). *)

type routine_name_probe = {
  prelude : string;
      (** The source every kernel follows: the unconditional includes, with every conditional
          include ahead of them, so a name any kernel's headers declare is measured. *)
  type_spellings : string list;
      (** The dialect's scalar and vector type spellings at its rendered storage widths. *)
  kernel_definition : string -> string;
      (** A minimal kernel DEFINITION of the given name, one line, as the backend declares one. *)
  compile : string -> (unit, string) Result.t;
      (** The backend's runtime compiler on a whole source; [Error] carries its report. *)
  kernel_ident : string -> string;
      (** The backend's routine-name mangling ({!Ir.C_syntax.C_syntax.kernel_ident}). *)
  routine_floor_idents : string list;
      (** What routine names avoid besides [vendor_routine_idents]: the node-name blacklist and the
          C library's names. The reserved namespace ({!implementation_reserved}) is a rule, not a
          list. *)
  vendor_routine_idents : string list;  (** The backend's harvested table. *)
}
(** What [tools/vendor_idents.exe] needs from a backend to harvest its toolchain's file-scope names.
*)

val vector_type_names :
  prefixes:String.t List.t -> scalars:String.t List.t -> widths:Int.t List.t -> String.t List.t
(** Every [<prefix><scalar><width>] spelling: GPU dialects' vector-type names, for name blacklists.
*)
