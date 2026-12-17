(** Shared queries and constructor inventories for tests over assignment and Low_level IR. *)

(** [find_accum ?f asgns] returns the first accumulation in execution order whose RHS satisfies [f],
    which defaults to accepting any RHS. *)
let find_accum ?(f = fun _ -> true) asgns =
  let open Ir.Assignments in
  find_map_leaves asgns ~f:(function
    | Accum_op { rhs; _ } as leaf when f rhs -> Some leaf
    | Accum_op _ | Set_vec_unop _ | Fetch _ -> None)

module LL = Ir.Low_level

(* Exhaustive classifiers tie the enumerated cases to the IR types. *)
type stmt_ctor =
  | C_noop
  | C_comment
  | C_seq
  | C_for_loop
  | C_set_local
  | C_declare_local
  | C_if
  | C_scan_loop
  | C_workgroup_barrier
  | C_staged_compilation
  | C_zero_out
  | C_set
  | C_set_from_vec
  | C_set_dynamic
  | C_tile_mma
[@@deriving enumerate]

let ctor_of_t : LL.t -> stmt_ctor = function
  | LL.Noop -> C_noop
  | LL.Comment _ -> C_comment
  | LL.Seq _ -> C_seq
  | LL.For_loop _ -> C_for_loop
  | LL.Set_local _ -> C_set_local
  | LL.Declare_local _ -> C_declare_local
  | LL.If _ -> C_if
  | LL.Scan_loop _ -> C_scan_loop
  | LL.Workgroup_barrier -> C_workgroup_barrier
  | LL.Staged_compilation _ -> C_staged_compilation
  | LL.Zero_out _ -> C_zero_out
  | LL.Set _ -> C_set
  | LL.Set_from_vec _ -> C_set_from_vec
  | LL.Set_dynamic _ -> C_set_dynamic
  | LL.Tile_mma _ -> C_tile_mma

type scalar_ctor =
  | C_local_scope
  | C_get_local
  | C_get
  | C_get_dynamic
  | C_get_merge_buffer
  | C_round_read
  | C_ternop
  | C_binop
  | C_unop
  | C_constant
  | C_constant_bits
  | C_embed_index
[@@deriving enumerate]

let ctor_of_scalar : LL.scalar_t -> scalar_ctor = function
  | LL.Local_scope _ -> C_local_scope
  | LL.Get_local _ -> C_get_local
  | LL.Get _ -> C_get
  | LL.Get_dynamic _ -> C_get_dynamic
  | LL.Get_merge_buffer _ -> C_get_merge_buffer
  | LL.Round_read _ -> C_round_read
  | LL.Ternop _ -> C_ternop
  | LL.Binop _ -> C_binop
  | LL.Unop _ -> C_unop
  | LL.Constant _ -> C_constant
  | LL.Constant_bits _ -> C_constant_bits
  | LL.Embed_index _ -> C_embed_index
