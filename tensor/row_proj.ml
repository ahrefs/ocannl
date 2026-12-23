(** Projection inference over the solver's finished {!Row.environment}. *)

open Base
open Row
module Idx = Ir.Indexing

let _get_local_debug_runtime = Utils.get_local_debug_runtime

[%%global_debug_log_level 0]

(* export OCANNL_LOG_LEVEL_ROW_PROJ=9 to enable debugging into the log_files/ directory. *)
[%%global_debug_log_level_from_env_var "OCANNL_LOG_LEVEL_ROW_PROJ"]

type convolution_proj = { dilation : int; kernel : proj; kernel_size : int; use_padding : bool }
[@@deriving compare, equal, sexp]

and proj =
  (* TODO: remove this variant Var to see if it breaks anything *)
  | Var of dim_var
  | Proj of proj_id * solved_dim
  | Solved of Idx.axis_index
  | Conv_input of {
      stride : int;
      over : proj;
      conv : convolution_proj option;
      stride_offset : int;
      mutable target_id : proj_id option;
    }
  | Concat of (proj_id * solved_dim) list
[@@deriving compare, equal, sexp]

type error_trace += Projection_mismatch of proj list

let sexp_of_error_trace = function
  | Projection_mismatch ps ->
      Sexp.List (Sexp.Atom "Projection_mismatch" :: List.map ps ~f:sexp_of_proj)
  | error_trace -> sexp_of_error_trace error_trace

type proj_to_index = Idx.axis_index Map.M(Proj_id).t [@@deriving sexp]
type proj_classes = Proj_id.t Map.M(Proj_id).t [@@deriving sexp]

type committed_padding = { padding : axis_padding; operand : string; at_creation : bool }
[@@deriving sexp_of]

type proj_env = {
  v_env : proj dim_map;
  proj_to_index : proj_to_index;
  resolved_padding : committed_padding list Map.M(Proj_id).t;
      (** Every committed layout read through the class, one entry per locked operand axis. *)
  inferred_padding : axis_padding Hashtbl.M(Proj_id).t;
  proj_classes : proj_classes;
  product_dim : int Map.M(Proj_id).t;
  clamp_padded : bool;
      (** gh-504: the operation's accumulation identity is non-finite (max/tropical family), so its
          padded ([=]-mode) window projections lower with clamped window bounds instead of margin
          demands: [get_proj_index] skips padding registration (and the exceeds-resolved check) for
          them, and the lowering guards the accumulation to the operand's valid range — an
          out-of-range position contributes the accumulation identity, which is the same as not
          visiting it. *)
}
[@@deriving sexp_of]

type proj_equation = Proj_eq of proj * proj | Iterated of proj [@@deriving compare, equal, sexp]

(** The refusal of a padded window whose margins exceed a committed layout (gh-ocannl-2041): it
    names the operand and gives only the remedies that apply to how its layout was committed. *)
let exceeds_committed_padding_message ~(operation_padding : axis_padding)
    { padding = resolved_pad; operand; at_creation } =
  let need = [%string "left=%{operation_padding.left#Int}, right=%{operation_padding.right#Int}"] in
  let head =
    [%string
      "Operation padding (%{need}) exceeds resolved padding (left=%{resolved_pad.left#Int}, \
       right=%{resolved_pad.right#Int}) of the operand %{operand}: "]
  in
  let copy =
    "read through a materialized copy of the operand (for a padded max-pool, \
     Nn_blocks.max_pool2d_copy)"
  in
  if at_creation then
    [%string
      "%{head}its buffer layout was committed at creation, since it keeps the array it was given \
       (wrap, wrap_padded, wrap_param, a loaded checkpoint). Create the data through reshape or \
       init, which copy it into a padded buffer, or through wrap_padded with margins of at least \
       (%{need}); or %{copy}"]
  else
    [%string
      "%{head}its buffer layout was committed at its first compilation or host access, before this \
       padded consumer was composed. Compose the padded consumer before that first compilation or \
       host access, or %{copy}"]

(** The refusal of a window kernel nothing sized (gh-ocannl-1691): no operand axis sizes it, and a
    padded window's extent equation omits it. Raised at construction when the spec and captures
    alone decide it ([Shape.propagate_shapes], gh-ocannl-1803, gh-ocannl-1983), by
    [get_proj_equations] for the kernel its local solve left a variable or closed by guess, and by
    [dim_to_proj] for one the projection environment does not reach (gh-ocannl-1734). [spec] is the
    einsum spec, where the raiser has one. *)
let unsized_kernel_error ?spec ~use_padding (v : dim_var) (dim : dim) =
  let name = dim_var_name v in
  let window = if use_padding then "a padded (=+) window's" else "the window's" in
  let in_spec =
    Option.value_map spec ~default:"" ~f:(fun spec -> [%string " in einsum spec \"%{spec}\""])
  in
  Shape_error
    ( [%string
        "the window kernel %{name} has no size%{in_spec}: no operand axis sizes it, and %{window} \
         extents do not determine it. Capture the kernel label and set it (x ++ \"s, 2*o=+k => s, \
         o\" [\"k\"], then Shape.set_dim k 3), or give the window a kernel operand of known extent \
         (x +* \"s, 2*o=+k; k => s, o\" w)"],
      [ Dim_mismatch [ dim ] ] )

let symbolic_kernel_error dim =
  Shape_error
    ( "projection_of_solved_dims: symbolic dimension not supported as convolution kernel",
      [ Dim_mismatch [ dim ] ] )

(** gh-ocannl-1971: a component with a symbolic extent keeps a [Concat] in a closed row, there being
    no [Dim] to sum it to. Where the segments after it start depends on the launch-time extent,
    which no index of a [Concat] can say, and such an axis was never lowered. *)
let symbolic_concat_error dim =
  Shape_error
    ( "a concatenation component has a symbolic extent, which is not supported: where the segments \
       after it start would depend on the launch-time extent. Concatenate along an axis of fixed \
       size",
      [ Dim_mismatch [ dim ] ] )

let%track4_sexp get_proj_equations ?spec (inequalities : Minted.t list) proj_axis_env env :
    proj_equation list =
  (* The difference between to_proj and dim_to_proj is that here we do not have a projection
     environment. *)
  (* [where] names the conversion in its refusals. *)
  let dim_leaf ~where (solved_dim : solved_dim) : proj =
    match solved_dim with
    | { d = 0; _ } -> Solved (Fixed_idx 0)
    | { proj_id = Some proj_id; _ } -> Proj (proj_id, solved_dim)
    | { d = 1; proj_id = None; _ } ->
        (* d=1 dims created during constraint solving don't need iteration *)
        Solved (Fixed_idx 0)
    | { d; basis; proj_id = None; _ } ->
        raise
        @@ Shape_error
             (where ^ ": Dim without proj_id (d=" ^ Int.to_string d ^ ", basis=" ^ basis ^ ")", [])
  in
  let sym_leaf ~where (s : sym_dim) : proj =
    match s.sym_proj_id with
    | Some proj_id ->
        (* Symbolic axes iterate at their maximum extent until launch-time binding lands. *)
        Proj (proj_id, solved_dim_of_sym s)
    | None -> raise @@ Shape_error (where ^ ": Sym without proj_id", [ Dim_mismatch [ Sym s ] ])
  in
  let rec to_proj : dim -> proj = function
    | Var v when Map.mem proj_axis_env v -> Solved (Map.find_exn proj_axis_env v)
    | Dim solved_dim -> dim_leaf ~where:"to_proj" solved_dim
    | Sym s -> sym_leaf ~where:"to_proj" s
    | Affine { stride; over; conv = None; stride_offset } ->
        (* Strided iteration: no convolution *)
        Conv_input { stride; over = to_proj over; conv = None; stride_offset; target_id = None }
    | Affine { stride; over; conv = Some { dilation; kernel; use_padding }; stride_offset } as
      window ->
        let kernel_size =
          match (subst_dim ~keep_affine:true env kernel, kernel) with
          | (Var v as dim), _ ->
              (* gh-ocannl-1691: no operand axis carries the kernel, and a padded window's extent
                 equation omits it, so nothing sized it. A captured, set kernel reaches here solved
                 (the projection-local sizing constraints of [Shape.bind_delayed_vars_to_envs]). *)
              raise @@ unsized_kernel_error ?spec ~use_padding v dim
          | (Dim { d = 1; basis; _ } as dim), Var v
            when use_padding && String.equal basis bcast_if_1 ->
              (* gh-ocannl-1983: an axis of the result (or of an operand) carried the kernel, and
                 nothing sized that axis, so closure guessed it: for a padded window the guess would
                 silently change the taps, not just an extent. An explicit 1 is [default]. *)
              raise @@ unsized_kernel_error ?spec ~use_padding v dim
          | Dim { d; _ }, _ -> d
          | (Sym _ as dim), _ -> raise @@ symbolic_kernel_error dim
          | ((Affine _ | Window_pair_offset _) as dim), _ ->
              raise
              @@ Shape_error
                   ("projection_of_solved_dims: still not fully inferred", [ Dim_mismatch [ dim ] ])
          | (Concat _ as dim), _ ->
              raise
              @@ Shape_error
                   ( "projection_of_solved_dims: concat not supported as kernel",
                     [ Dim_mismatch [ dim ] ] )
        in
        check_valid_window_kernel_size ?spec ~window ~stride ~dilation ~use_padding ~kernel
          ~kernel_size
          ~output_extent:(fun () -> solved_extent_of_dim (subst_dim env over))
          ();
        Conv_input
          {
            stride;
            over = to_proj over;
            conv = Some { dilation; kernel = to_proj kernel; kernel_size; use_padding };
            stride_offset;
            target_id = None;
          }
    | Window_pair_offset _ as dim ->
        raise
        @@ Shape_error
             ( "to_proj: solver-internal Window_pair_offset reached projection derivation",
               [ Dim_mismatch [ dim ] ] )
    | d -> (
        match subst_dim ~keep_affine:true env d with
        | Dim solved_dim -> dim_leaf ~where:"to_proj (subst)" solved_dim
        | Sym s -> sym_leaf ~where:"to_proj (subst)" s
        | Var v when Map.mem proj_axis_env v -> Solved (Map.find_exn proj_axis_env v)
        | Var v -> Var v
        | Affine _ as affine -> to_proj affine
        | Window_pair_offset _ as dim ->
            raise
            @@ Shape_error
                 ( "to_proj (subst): solver-internal Window_pair_offset reached projection \
                    derivation",
                   [ Dim_mismatch [ dim ] ] )
        | Concat dims ->
            let proj_dims =
              List.map dims ~f:(fun d ->
                  match subst_dim ~keep_affine:true env d with
                  | Dim ({ proj_id = Some proj_id; _ } as solved_dim) -> (proj_id, solved_dim)
                  | Dim ({ proj_id = None; _ } as sd) ->
                      let proj_id = Proj_id.fresh () in
                      (proj_id, { sd with proj_id = Some proj_id })
                  | Sym _ as dim -> raise @@ symbolic_concat_error dim
                  | _ ->
                      raise
                      @@ Shape_error
                           ("to_proj: concat component not fully solved", [ Dim_mismatch [ d ] ]))
            in
            Concat proj_dims)
  in
  (* Keep the operand marker through row substitution. Substituting the dimensions themselves here
     would lose the indexing information that [to_proj] reads from them. *)
  let rec expand_flanks = function
    | { beg_dims; dims; bcast = Row_var v; _ } -> (
        match get_row_from_env env v with
        | Some r ->
            let left, right = expand_flanks r in
            (beg_dims @ left, right @ dims)
        | None -> (beg_dims, dims))
    | { beg_dims; dims; bcast = Broadcastable; _ } -> (beg_dims, dims)
  in
  let expand_dims r =
    let left, right = expand_flanks r in
    left @ right
  in
  let match_rows ~(with_broadcasting : bool) (r1 : row) (r2 : row) : proj_equation list =
    let dims1 = expand_dims r1 in
    let left, right = expand_flanks r2 in
    let dims2 = left @ right in
    let len1 = List.length dims1 in
    let len = min len1 (List.length dims2) in
    let extras, aligned =
      if with_broadcasting && len1 > len then
        (* As in [solve_row_ineq], insert the extra iterators at the operand marker. Right-aligning
           the whole operand silently reads a different axis when the displaced extents happen to
           agree (test_marker_composition). *)
        let prefix, rest = List.split_n dims1 (List.length left) in
        let gap, suffix = List.split_n rest (len1 - len) in
        (List.map ~f:(fun d -> Iterated (to_proj d)) gap, prefix @ suffix)
      else ([], take_from_end dims1 len)
    in
    extras
    @ (List.zip_exn aligned (take_from_end dims2 len)
      |> List.map ~f:(fun (d1, d2) -> Proj_eq (to_proj d1, to_proj d2)))
  in
  let f : Minted.t -> proj_equation list = function
    | Dim_eq { d1; d2; origin = _ } -> [ Proj_eq (to_proj d1, to_proj d2) ]
    | Row_eq { r1; r2; origin = _ } -> match_rows ~with_broadcasting:false r1 r2
    | Row_ineq { res = r1; opnd = r2; origin = _ } ->
        match_rows ~with_broadcasting:true r1 r2
        |> List.concat_map ~f:(function
          | Proj_eq (proj1, (Proj (_, { d = 1; _ }) as proj2)) ->
              [ Iterated proj1; Proj_eq (proj2, Solved (Fixed_idx 0)) ]
          | eq -> [ eq ])
    | Terminal_dim (_is_param, d, _origin) -> [ Iterated (to_proj d) ]
    | Terminal_row (_is_param, r, _origin) ->
        List.map ~f:(fun d -> Iterated (to_proj d)) (expand_dims r)
    | Strided_total { r; coeff; var; round_up; origin = _ } as minted -> (
        let subst_r = List.map ~f:(subst_row env) (row_group_to_list r) in
        (* The rows hold [coeff * var] elements, so one step of [var]'s counter advances their flat
           offset by [coeff] (under [round_up] too: every block but the last is whole, and lowering
           peels the last). *)
        let stride = Utils.safe_force coeff in
        let open_row_vars =
          Utils.unique_keep_first ~equal:equal_row_var
          @@ List.filter_map subst_r ~f:(function
            | { bcast = Row_var v; _ } -> Some v
            | { bcast = Broadcastable; _ } -> None)
        in
        if not (List.is_empty open_row_vars) then
          (* Through [Shape], every row in [r] is closed through Stage 7 before projection
             derivation; a hand-built call with an unclosed environment can leave some open. *)
          let total = total_elems_to_string (Minted.strided_numerator ~coeff ~var ~round_up) in
          let noun = match open_row_vars with [ _ ] -> "variable" | _ -> "variables" in
          let vars = String.concat ~sep:", " (List.map open_row_vars ~f:row_var_to_string) in
          raise
          @@ Shape_error
               ( [%string
                   "get_proj_equations: Total_elems constraint %{total} has unsolved row %{noun}: \
                    %{vars}"],
                 [ Constraint_failed (Minted.to_constraint minted); Row_mismatch subst_r ] )
        else
          let dims = List.concat_map subst_r ~f:(fun r -> r.beg_dims @ r.dims) in
          (* The strided projection [stride * counter] carries the whole flat offset: it must pair
             with the innermost axis of dimension > 1, because dim-1 axes' projections are pinned to
             [Fixed_idx 0] elsewhere -- pairing with a trailing dim-1 axis (e.g. a conv kernel's
             single input channel) would silently collapse the stride and make every block store at
             offset 0. All other axes map to [Sub_axis]; in the row-major flat offset trailing dim-1
             axes then multiply the accumulated offset by 1, so the store offsets are unchanged. *)
          let rec split_at_inner rev_dims =
            match rev_dims with
            | [] -> (None, [])
            | (Dim { d = 1; _ } as d1) :: rest ->
                let inner, others = split_at_inner rest in
                (inner, d1 :: others)
            | inner :: rest -> (Some inner, rest)
          in
          match split_at_inner (List.rev dims) with
          | None, all_ones ->
              let output = subst_dim ~keep_affine:true env (Var var) in
              Iterated (to_proj output)
              :: List.map all_ones ~f:(fun d -> Proj_eq (to_proj d, Solved Sub_axis))
          | Some inner, other_dims ->
              let output = subst_dim ~keep_affine:true env (Var var) in
              let input = to_proj inner in
              Iterated (to_proj output)
              :: Proj_eq
                   ( to_proj (Affine { stride; over = output; conv = None; stride_offset = 0 }),
                     input )
              :: List.map other_dims ~f:(fun d -> Proj_eq (to_proj d, Solved Sub_axis)))
    | Dim_constr _ | Exact _ | Num_elems _ -> []
  in
  List.concat_map inequalities ~f

let unknown_projection proj_id d =
  raise
  @@ Shape_error
       ([%string "projection_of_solved_dims: unknown projection: %{proj_id#Proj_id} %{d#Int}"], [])

let proj_repr proj_env p =
  fst @@ Utils.union_find ~equal:Proj_id.equal proj_env.proj_classes ~key:p ~rank:0

(* The index of an axis whose projection id is [proj_id] and extent [d]: its class's index, or the
   one position an extent of at most one has. *)
let index_of_proj_id proj_env proj_id d =
  match (d, Map.find proj_env.proj_to_index (proj_repr proj_env proj_id)) with
  | _, Some i -> i
  | (0 | 1), None -> Idx.Fixed_idx 0
  | _ -> unknown_projection proj_id d

(* Adds [coeff] times [idx] to the affine index accumulated in [symbols] and [offset]. *)
let add_scaled ~symbols ~offset coeff : Idx.axis_index -> unit = function
  | Idx.Fixed_idx i -> offset := !offset + (coeff * i)
  | Idx.Sub_axis -> ()
  | Idx.Iterator s -> symbols := (coeff, s) :: !symbols
  | Idx.Affine { symbols = syms; offset = idx_offset } ->
      symbols := List.map syms ~f:(fun (c, s) -> (coeff * c, s)) @ !symbols;
      offset := !offset + (coeff * idx_offset)
  | Idx.Concat syms -> symbols := List.map syms ~f:(fun s -> (coeff, s)) @ !symbols

let%track7_sexp get_proj_index (proj_env : proj_env) (proj : proj) : Idx.axis_index =
  let rec loop (proj : proj) : Idx.axis_index =
    match proj with
    | Proj (proj_id, { d; _ }) -> index_of_proj_id proj_env proj_id d
    | Solved idx -> idx
    | Conv_input { stride; over; conv = None; stride_offset; target_id = _ } ->
        (* Strided iteration: skip kernel computation since no convolution *)
        let over_idx = loop over in
        let symbols = ref [] in
        let offset = ref stride_offset in
        add_scaled ~symbols ~offset stride over_idx;

        Idx.affine ~symbols:!symbols ~offset:!offset
    | Conv_input
        {
          stride;
          over;
          conv = Some { dilation; kernel; kernel_size; use_padding };
          stride_offset;
          target_id;
        } ->
        let over_idx = loop over in
        let kernel_idx = loop kernel in
        let symbols = ref [] in
        let offset = ref stride_offset in
        add_scaled ~symbols ~offset stride over_idx;
        add_scaled ~symbols ~offset dilation kernel_idx;

        (* Subtract padding if use_padding is true *)
        let offset =
          if use_padding then (
            (* The margins follow the DILATED kernel extent, so a dilated window is centered like a
               dense one: [o=+2*k] over a kernel of 3 reads [o - 2], [o], [o + 2]. Sizing them by
               the undilated kernel left a dilated window off-center, its right taps past the
               margins (gh-ocannl-1657). [left] is PyTorch's [padding='same'], so an even span's
               extra tap goes on the right: [o=+k] over a kernel of 4 reads [o - 1] to [o + 2], and
               a 2/2 pool tiles its operand, [2*o], [2*o + 1] (gh-ocannl-1692). *)
            let span = effective_kernel_span ~dilation ~kernel_size in
            let left_padding = (span - 1) / 2 in
            let right_padding = (span + 1) / 2 in
            let operation_padding : axis_padding =
              Ir.Ops.{ left = left_padding; right = right_padding }
            in

            (* Check and update padding based on projection ID from over *)
            (let check_and_update_padding proj_id =
               let repr = proj_repr proj_env proj_id in
               let exceeded =
                 List.find
                   (Option.value ~default:[] @@ Map.find proj_env.resolved_padding repr)
                   ~f:(fun { padding = resolved_pad; _ } ->
                     operation_padding.left > resolved_pad.left
                     || operation_padding.right > resolved_pad.right)
               in
               match exceeded with
               | Some committed ->
                   raise
                   @@ Shape_error
                        ( exceeds_committed_padding_message ~operation_padding committed,
                          [ Projection_mismatch [ proj ] ] )
               | _ -> (
                   (* Update inferred padding to be sufficient for this operation, even if resolved
                      padding is present. *)
                   match Hashtbl.find proj_env.inferred_padding repr with
                   | Some existing_pad
                     when operation_padding.left > existing_pad.left
                          || operation_padding.right > existing_pad.right ->
                       let updated_pad : axis_padding =
                         Ir.Ops.
                           {
                             left = Int.max operation_padding.left existing_pad.left;
                             right = Int.max operation_padding.right existing_pad.right;
                           }
                       in
                       Hashtbl.set proj_env.inferred_padding ~key:repr ~data:updated_pad
                   | None -> Hashtbl.set proj_env.inferred_padding ~key:repr ~data:operation_padding
                   | Some _ -> (* Existing inferred padding is sufficient *) ())
             in
             (* gh-504: a clamp-lowered window (max/tropical family) demands no margins — the
                lowering guards the window to the operand's valid range instead — so neither the
                registration nor the exceeds-resolved check applies. *)
             if proj_env.clamp_padded then ()
             else
               match target_id with
               | Some proj_id -> check_and_update_padding proj_id
               | None -> () (* No target projection ID available to check *));

            !offset - left_padding)
          else !offset
        in

        Idx.affine ~symbols:!symbols ~offset
    | Var v when Map.mem proj_env.v_env v -> loop (Map.find_exn proj_env.v_env v)
    | Var v ->
        raise
        @@ Shape_error
             ( "projection_of_solved_dims: still not fully inferred for variable "
               ^ Sexp.to_string_hum ([%sexp_of: dim_var] v),
               [ Projection_mismatch [ proj ] ] )
    | Concat proj_dims ->
        (* For concatenation, collect all component iterators *)
        let syms =
          List.concat_map proj_dims ~f:(fun (proj_id, { d; _ }) ->
              match (d, Map.find proj_env.proj_to_index (proj_repr proj_env proj_id)) with
              | _, Some (Idx.Iterator s) -> [ s ]
              | (0 | 1), _ -> []
              | _, Some (Idx.Fixed_idx _) -> []
              | _, Some (Idx.Affine { symbols; _ }) -> List.map symbols ~f:snd
              | _, Some (Idx.Concat syms) -> syms
              | _, Some Idx.Sub_axis -> []
              | _, None -> [])
        in
        if List.is_empty syms then Idx.Fixed_idx 0 else Idx.Concat syms
  in
  loop proj

let rec dim_to_proj proj_env : dim -> proj = function
  | Var v -> Var v
  | Dim ({ proj_id = Some proj_id; _ } as solved_dim) -> Proj (proj_id, solved_dim)
  | Dim s -> Proj (Proj_id.fresh (), s)
  | Sym ({ sym_proj_id = Some proj_id; _ } as s) -> Proj (proj_id, solved_dim_of_sym s)
  | Sym s -> Proj (Proj_id.fresh (), solved_dim_of_sym s)
  | Affine { stride; over; conv = None; stride_offset } ->
      Conv_input
        { stride; over = dim_to_proj proj_env over; conv = None; stride_offset; target_id = None }
  | Affine { stride; over; conv = Some { dilation; kernel; use_padding }; stride_offset } as window
    ->
      (* gh-ocannl-1734: the kernel's extent sizes a padded window's margins. The kernel here is the
         dim as the row holds it, not substituted, so a variable is read through the projection
         environment, as [get_proj_index] reads it; a kernel that environment does not size is the
         same refusal as [get_proj_equations]'. *)
      let rec extent_of_proj : proj -> int option = function
        | Proj (_, { d; _ }) -> Some d
        | Var v -> Option.bind (Map.find proj_env.v_env v) ~f:extent_of_proj
        (* A kernel pinned to one position: [to_proj] maps every extent-1 axis there. *)
        | Solved (Fixed_idx _) -> Some 1
        | Solved _ | Conv_input _ | Concat _ -> None
      in
      let kernel_size =
        match kernel with
        | Dim { d; _ } -> d
        | Var v -> (
            match extent_of_proj (Var v) with
            | Some d -> d
            | None -> raise @@ unsized_kernel_error ~use_padding v kernel)
        | Sym _ -> raise @@ symbolic_kernel_error kernel
        | Affine _ | Window_pair_offset _ | Concat _ ->
            raise
            @@ Shape_error
                 ( "projection_of_solved_dims: a window kernel must be a single axis",
                   [ Dim_mismatch [ kernel ] ] )
      in
      check_valid_window_kernel_size ~window ~stride ~dilation ~use_padding ~kernel ~kernel_size
        ~output_extent:(fun () -> solved_extent_of_dim over)
        ();
      Conv_input
        {
          stride;
          over = dim_to_proj proj_env over;
          conv = Some { dilation; kernel = dim_to_proj proj_env kernel; kernel_size; use_padding };
          stride_offset;
          target_id = None;
        }
  | Window_pair_offset _ as dim ->
      raise
      @@ Shape_error
           ( "dim_to_proj: solver-internal Window_pair_offset reached projection derivation",
             [ Dim_mismatch [ dim ] ] )
  | Concat dims ->
      let proj_dims =
        List.map dims ~f:(fun d ->
            match d with
            | Dim ({ proj_id = Some proj_id; _ } as solved_dim) -> (proj_id, solved_dim)
            | Dim ({ proj_id = None; _ } as sd) ->
                let proj_id = Proj_id.fresh () in
                (proj_id, { sd with proj_id = Some proj_id })
            | Sym ({ sym_proj_id = Some proj_id; _ } as s) -> (proj_id, solved_dim_of_sym s)
            | Sym ({ sym_proj_id = None; _ } as s) ->
                let proj_id = Proj_id.fresh () in
                (proj_id, { (solved_dim_of_sym s) with proj_id = Some proj_id })
            | d ->
                raise
                @@ Shape_error
                     ("dim_to_proj: concat component not fully solved", [ Dim_mismatch [ d ] ]))
      in
      Concat proj_dims

let get_dim_index proj_env =
  let rec loop = function
    | Sym s ->
        (* Symbolic axes index like their materialized (maximum-extent) dimension. *)
        loop (Dim (solved_dim_of_sym s))
    | Dim { d; _ } when not @@ Idx.iterated d -> Idx.Fixed_idx 0
    | Dim { d; basis; proj_id = None; _ } as dim ->
        (* gh-ocannl-1790: every route through [Shape] freshens the projection ids of the step's
           shapes ([Shape.fresh_proj_ids]) before deriving the equations and indexing those dims, so
           only a direct caller indexing some other dim reaches this. *)
        raise
        @@ Shape_error
             ( [%string
                 "get_dim_index: an iterated axis (d=%{d#Int}, basis=%{basis}) has no projection \
                  id, so the projection environment never saw it: index the dims the projection \
                  equations were derived from (their ids come from Row.fresh_row_proj)"],
               [ Dim_mismatch [ dim ] ] )
    | Var v when Map.mem proj_env.v_env v ->
        get_proj_index proj_env @@ Map.find_exn proj_env.v_env v
    | Var v as dim ->
        raise
        @@ Shape_error
             ( "projection_of_solved_dims: still not fully inferred for variable "
               ^ Sexp.to_string_hum ([%sexp_of: dim_var] v),
               [ Dim_mismatch [ dim ] ] )
    | Dim { proj_id = Some proj_id; d; _ } -> index_of_proj_id proj_env proj_id d
    | Affine _ as dim -> get_proj_index proj_env (dim_to_proj proj_env dim)
    | Concat _ as dim -> get_proj_index proj_env (dim_to_proj proj_env dim)
    | Window_pair_offset _ as dim ->
        raise
        @@ Shape_error
             ( "get_dim_index: solver-internal Window_pair_offset reached projection derivation",
               [ Dim_mismatch [ dim ] ] )
  in
  loop

(* Output of phase 1 ([classify_proj_equations]) of [solve_proj_equations]: after classifying every
   equation and resolving deferred iterated variables, [v_env] and [proj_classes] are final and no
   ref crosses into the later phases. *)
type classified_proj_equations = {
  v_env : proj dim_map;
  proj_classes : proj_classes;
  p_solved : (proj_id * Idx.axis_index) list;
  p_conv_input : (proj_id * proj) list;
  p_dims : (proj_id * int) list;
  p_concat_targets : (proj_id * (proj_id * solved_dim) list) list;
  p_concat_components : Set.M(Proj_id).t;
  verify_when_solved1 : (Idx.axis_index * proj) list;
  verify_when_solved2 : (proj * proj) list;
}
[@@deriving sexp_of]

let%debug4_sexp classify_proj_equations (eqs : proj_equation list) : classified_proj_equations =
  let v_env = ref dim_map_empty in
  let p_solved = ref [] in
  let p_conv_input = ref [] in
  let verify_when_solved1 = ref [] in
  let verify_when_solved2 = ref [] in
  let p_dims = ref [] in
  let iterated_vars = ref [] in
  let p_concat_targets = ref [] in
  (* (target_pid, component proj_dims) for deferred Concat handling *)
  let p_concat_components = ref @@ Set.empty (module Proj_id) in
  (* proj_ids that are Concat components *)
  let proj_classes = ref @@ Map.empty (module Proj_id) in
  (* gh-ocannl-1790: the bindings must stay acyclic, since every reader of [v_env] follows them
     without a visited set ([get_proj_index], [dim_to_proj], the deferred passes below). [resolve]
     follows the bindings at the head of a projection; [occurrence v p] is the chain of variables
     through which [v] occurs in [p], a window's [over] and [kernel] included, if it does. Both
     terminate because the binding arm of [loop] keeps the bindings acyclic. *)
  let rec resolve = function
    | Var v as p -> ( match Map.find !v_env v with Some p -> resolve p | None -> p)
    | p -> p
  in
  let rec occurrence v = function
    | Var w when equal_dim_var v w -> Some []
    | Var w ->
        Option.bind (Map.find !v_env w) ~f:(fun p ->
            Option.map (occurrence v p) ~f:(fun chain -> w :: chain))
    | Conv_input { over; conv; _ } -> (
        match occurrence v over with
        | Some _ as found -> found
        | None -> Option.bind conv ~f:(fun { kernel; _ } -> occurrence v kernel))
    | Proj _ | Solved _ | Concat _ -> None
  in
  (* A solved [Concat [s]] enters as [Iterator s], the one form of the pair [Idx.index_alike]
     equates. A projection's merge and a variable's binding keep whichever solved index reached them
     first, and the passes below read an index by its form (a concat component keeps only an
     [Iterator], a shift shifts no [Concat]): two forms of one index made the outcome depend on the
     order of the equations. *)
  let canonical = function Solved (Idx.Concat [ s ]) -> Solved (Idx.Iterator s) | p -> p in
  let rec loop (eq : proj_equation) : unit =
    match
      match eq with
      | Proj_eq (p1, p2) -> Proj_eq (canonical p1, canonical p2)
      | Iterated p -> Iterated (canonical p)
    with
    | Proj_eq (Proj (p1, { d; _ }), Proj (p2, _)) when Proj_id.equal p1 p2 ->
        p_dims := (p1, d) :: !p_dims
    | Proj_eq (Var v1, Var v2) when equal_dim_var v1 v2 -> ()
    | Proj_eq ((Proj (p1, { d = d1; _ }) as proj1), (Proj (p2, { d = d2; _ }) as proj2)) ->
        if d1 <> d2 then
          raise
          @@ Shape_error
               ( "Conflicting dimensions for the same projection",
                 [ Projection_mismatch [ proj1; proj2 ] ] );
        p_dims := (p1, d1) :: !p_dims;
        proj_classes := Utils.union_add ~equal:Proj_id.equal !proj_classes p1 p2
    | Proj_eq (Proj (p, _), Solved idx) | Proj_eq (Solved idx, Proj (p, _)) ->
        p_solved := (p, idx) :: !p_solved
    | Proj_eq (Proj (p, _), (Conv_input c as conv_input))
    | Proj_eq ((Conv_input c as conv_input), Proj (p, _)) ->
        (match c.target_id with
        | Some pid when Proj_id.equal p pid -> ()
        | Some pid -> proj_classes := Utils.union_add ~equal:Proj_id.equal !proj_classes pid p
        | None -> c.target_id <- Some p);
        (* [get_proj_index] will need indices for the compound's nested projections when this
           equation is processed below. Register them here: in a unary einsum the convolution window
           may have no standalone occurrence that would otherwise make it iterated. *)
        loop (Iterated conv_input);
        (* We will substitute variables in conv_input later *)
        p_conv_input := (p, conv_input) :: !p_conv_input
    | Proj_eq (Solved idx, ((Conv_input _ | Concat _) as conv_input))
    | Proj_eq (((Conv_input _ | Concat _) as conv_input), Solved idx) ->
        verify_when_solved1 := (idx, conv_input) :: !verify_when_solved1
    | Proj_eq
        ( (Conv_input { stride = stride1; over = over1; _ } as conv_input1),
          (Conv_input { stride = stride2; over = over2; _ } as conv_input2) )
      when stride1 = stride2 ->
        loop (Proj_eq (over1, over2));
        if equal_proj conv_input1 conv_input2 then ()
        else verify_when_solved2 := (conv_input1, conv_input2) :: !verify_when_solved2
    | Proj_eq ((Conv_input _ as conv_input1), ((Conv_input _ | Concat _) as conv_input2))
    | Proj_eq ((Concat _ as conv_input1), (Conv_input _ as conv_input2)) ->
        (* Conv_input vs Conv_input/Concat - defer verification *)
        if equal_proj conv_input1 conv_input2 then ()
        else verify_when_solved2 := (conv_input1, conv_input2) :: !verify_when_solved2
    | Proj_eq (Solved idx1, Solved idx2) when Idx.index_alike idx1 idx2 -> ()
    | Proj_eq (Solved idx1, Solved idx2) ->
        raise
        @@ Shape_error
             ("Conflicting indices for the same axis/projection", [ Index_mismatch [ idx1; idx2 ] ])
    | Proj_eq (Var v, p) | Proj_eq (p, Var v) -> (
        match Map.find !v_env v with
        | Some p2 -> loop (Proj_eq (p, p2))
        | None -> (
            match (resolve p, occurrence v p) with
            | Var w, _ when equal_dim_var v w ->
                (* The equation already holds through the bindings ([b = a] after [a = b]): binding
                   [v] would close the chain into a cycle. *)
                ()
            | _, None -> v_env := Map.add_exn !v_env ~key:v ~data:p
            | _, Some chain ->
                (* [v] occurs inside a window of its own projection ([v = 2*v]), directly or through
                   the variables of [chain]: no binding can index it. *)
                let through =
                  if List.is_empty chain then ""
                  else " (through " ^ String.concat ~sep:", " (List.map chain ~f:dim_var_name) ^ ")"
                in
                raise
                @@ Shape_error
                     ( [%string
                         "solve_proj_equations: the projection variable %{dim_var_name v} is \
                          equated to a window over itself%{through}: the projection equations are \
                          cyclic"],
                       [ Projection_mismatch [ Var v; p ] ] )))
    | Iterated (Solved _) -> ()
    | Iterated (Proj (pid, { d; _ })) -> p_dims := (pid, d) :: !p_dims
    | Iterated (Conv_input { over; conv = None; _ }) ->
        (* Strided iteration: only process over since no convolution *)
        loop (Iterated over)
    | Iterated (Conv_input { over; conv = Some { kernel; _ }; _ }) ->
        loop (Iterated over);
        loop (Iterated kernel)
    | Iterated (Var v) -> (
        match Map.find !v_env v with
        | None ->
            (* Defer: record that v needs iteration, will resolve after all equations processed *)
            iterated_vars := v :: !iterated_vars
        | Some proj -> loop @@ Iterated proj)
    | Iterated (Concat proj_dims) ->
        (* Each component of a concat needs iteration, including d=1 *)
        List.iter proj_dims ~f:(fun (pid, { d; _ }) ->
            p_dims := (pid, d) :: !p_dims;
            p_concat_components := Set.add !p_concat_components pid)
    | Proj_eq (Concat proj_dims1, Concat proj_dims2)
      when List.length proj_dims1 = List.length proj_dims2 ->
        (* Pairwise unification - projections must match structurally *)
        List.iter2_exn proj_dims1 proj_dims2 ~f:(fun (p1, s1) (p2, s2) ->
            p_concat_components := Set.add !p_concat_components p1;
            p_concat_components := Set.add !p_concat_components p2;
            loop (Proj_eq (Proj (p1, s1), Proj (p2, s2))))
    | Proj_eq (Concat proj_dims1, Concat proj_dims2) ->
        (* Mismatched Concat lengths - record all components for iteration *)
        List.iter proj_dims1 ~f:(fun (pid, { d; _ }) ->
            p_dims := (pid, d) :: !p_dims;
            p_concat_components := Set.add !p_concat_components pid);
        List.iter proj_dims2 ~f:(fun (pid, { d; _ }) ->
            p_dims := (pid, d) :: !p_dims;
            p_concat_components := Set.add !p_concat_components pid)
    | Proj_eq (Concat proj_dims, Proj (target_pid, _))
    | Proj_eq (Proj (target_pid, _), Concat proj_dims) ->
        (* Record components for iteration, including d=1 *)
        List.iter proj_dims ~f:(fun (pid, { d; _ }) ->
            p_dims := (pid, d) :: !p_dims;
            p_concat_components := Set.add !p_concat_components pid);
        (* Defer: target will get Concat index after components have iterators *)
        p_concat_targets := (target_pid, proj_dims) :: !p_concat_targets
  in
  let no_proj_assigned v =
    raise
    @@ Shape_error
         ( "Iterated variable has no projection assigned: "
           ^ Sexp.to_string_hum ([%sexp_of: dim_var] v),
           [] )
  in
  List.iter eqs ~f:loop;
  (* Process deferred iterated variables: they should now have projections assigned *)
  let pending_vars = !iterated_vars in
  iterated_vars := [];
  List.iter pending_vars ~f:(fun v ->
      match Map.find !v_env v with None -> no_proj_assigned v | Some proj -> loop @@ Iterated proj);
  (* Any variables added during the above iteration have no valid projection chain *)
  List.iter !iterated_vars ~f:no_proj_assigned;
  {
    v_env = !v_env;
    proj_classes = !proj_classes;
    p_solved = !p_solved;
    p_conv_input = !p_conv_input;
    p_dims = !p_dims;
    p_concat_targets = !p_concat_targets;
    p_concat_components = !p_concat_components;
    verify_when_solved1 = List.rev !verify_when_solved1;
    verify_when_solved2 = List.rev !verify_when_solved2;
  }

let%debug4_sexp assign_proj_indices ~(clamp_padded : bool)
    ~(resolved_padding : (proj_id, committed_padding) List.Assoc.t) (eqs : proj_equation list)
    (classified : classified_proj_equations) : proj_env =
  let {
    v_env;
    proj_classes;
    p_solved;
    p_conv_input;
    p_dims;
    p_concat_targets = all_concat_targets;
    p_concat_components;
    verify_when_solved1 = _;
    verify_when_solved2 = _;
  } =
    classified
  in
  let repr_of p = fst @@ Utils.union_find ~equal:Proj_id.equal proj_classes ~key:p ~rank:0 in
  (* gh-ocannl-1656: a concatenated axis exactly one of whose components another access names is an
     extraction ([p^o^q => o]: the result names [o]) or a replacement ([b => a^b^c]: the operand
     names [b]). Its index is a SHIFT, not a [Concat]: the named component's index plus the extents
     of the components before it ([s_o + p]). The unnamed components are iterated by nothing and get
     no iterator -- as [Concat] segments they lowered to loops whose every block was empty, and a
     width-1 named component, indexed at [Fixed_idx 0] like any dimension-1 axis, then selected no
     segment at all, so every segment read into (wrote from) the one cell. A concatenation proper
     ([a; b => a^b]: every component named) keeps its [Concat] index. *)
  let rec named = function
    | Proj (pid, _) -> [ pid ]
    | Conv_input { over; conv; _ } -> (
        named over @ match conv with Some { kernel; _ } -> named kernel | None -> [])
    | Var v -> ( match Map.find v_env v with Some p -> named p | None -> [])
    | Solved _ | Concat _ -> []
  in
  let named_reprs =
    let outside =
      List.concat_map eqs ~f:(function
        | Proj_eq (p1, p2) -> named p1 @ named p2
        | Iterated p -> named p)
      |> List.map ~f:repr_of
    in
    (* A component another concatenated axis also has is named by that access too: in [1^a; b =>
       a^b] the operand's [1^a] is a slice, and [a] is what the result's [a^b] concatenates. One
       axis can reach several equations, so the concatenations are told apart by their components,
       not counted per equation. *)
    let concats =
      List.concat_map eqs ~f:(function Proj_eq (p1, p2) -> [ p1; p2 ] | Iterated p -> [ p ])
      |> List.filter_map ~f:(function
        | Concat proj_dims ->
            Some
              (List.map proj_dims ~f:(fun (pid, _) -> repr_of pid)
              |> List.sort ~compare:Proj_id.compare)
        | _ -> None)
      |> List.dedup_and_sort ~compare:[%compare: Proj_id.t list]
    in
    let shared =
      List.concat_map concats ~f:(List.dedup_and_sort ~compare:Proj_id.compare)
      |> List.sort_and_group ~compare:Proj_id.compare
      |> List.filter_map ~f:(function p :: _ :: _ -> Some p | _ -> None)
    in
    Set.of_list (module Proj_id) (outside @ shared)
  in
  let shift_targets, concat_targets =
    List.partition_map all_concat_targets ~f:(fun ((target_pid, proj_dims) as target) ->
        match List.filter proj_dims ~f:(fun (pid, _) -> Set.mem named_reprs (repr_of pid)) with
        | [ (named_pid, _) ] when List.length proj_dims > 1 ->
            let offset, _ =
              List.fold proj_dims ~init:(0, false) ~f:(fun (offset, passed) (pid, { d; _ }) ->
                  if passed || Proj_id.equal pid named_pid then (offset, true)
                  else (offset + d, false))
            in
            First (target_pid, named_pid, offset, proj_dims)
        | _ -> Second target)
  in
  let shifted_components =
    List.concat_map shift_targets ~f:(fun (_, _, _, proj_dims) -> List.map proj_dims ~f:fst)
    |> Set.of_list (module Proj_id)
  in
  let kept_components =
    List.concat_map concat_targets ~f:(fun (_, proj_dims) -> List.map proj_dims ~f:fst)
    |> Set.of_list (module Proj_id)
  in
  let p_concat_components =
    Set.union
      (Set.diff p_concat_components shifted_components)
      (Set.inter p_concat_components kept_components)
  in
  let p_dims =
    List.filter p_dims ~f:(fun (p, _) ->
        Set.mem named_reprs (repr_of p) || not (Set.mem shifted_components p))
  in
  let projs = ref @@ Map.empty (module Proj_id) in
  let concat_reprs =
    Set.of_list (module Proj_id) (Set.to_list p_concat_components |> List.map ~f:repr_of)
  in
  List.iter p_solved ~f:(fun (p, idx) ->
      let repr = repr_of p in
      if Idx.equal_axis_index idx (Idx.Fixed_idx 0) && Set.mem concat_reprs repr then ()
      else
        Utils.mref_add projs ~key:repr ~data:idx ~or_:(fun idx2 ->
            if not @@ Idx.index_alike idx idx2 then
              raise
              @@ Shape_error
                   ("Multiple constraints on the same projection", [ Index_mismatch [ idx; idx2 ] ])));
  let product_dim = ref @@ Map.empty (module Proj_id) in
  let concat_dims =
    List.filter_map p_dims ~f:(fun (p, d) ->
        if Set.mem p_concat_components p then Some (p, d) else None)
  in
  (* Collect projection IDs that will get their index from Conv_input (target_id projections). These
     should NOT get fresh iterators from product_dim processing. *)
  let conv_input_targets =
    Set.of_list (module Proj_id)
    @@ List.filter_map p_conv_input ~f:(fun (p, _) ->
        let repr = repr_of p in
        Some repr)
  in
  (* Likewise, a concatenated axis gets its index -- [Concat] over its components' iterators -- from
     the deferred concat-target pass below, never an iterator of its own (gh-ocannl-1656). The
     target is the result axis for a concatenation ([a; b => a^b]) but an OPERAND axis for an
     extraction ([a^b => a]), and every operand axis is [Iterated]: without this exclusion it got a
     fresh product iterator first and the deferred pass refused the conflict. Representatives are
     taken after all unions; a target that is itself a concat component keeps its iterator. *)
  let concat_target_reprs =
    Set.of_list (module Proj_id)
    @@ List.filter_map all_concat_targets ~f:(fun (p, _) ->
        let repr = repr_of p in
        if Set.mem concat_reprs repr then None else Some repr)
  in
  List.iter p_dims ~f:(fun (p, d) ->
      let repr = repr_of p in
      (* Include d=1 if it's a concat component - they need iterators for proper Concat indexing *)
      let needs_iterator = Idx.iterated d || (d = 1 && Set.mem p_concat_components p) in
      if needs_iterator && (not @@ Map.mem !projs repr) && not (Set.mem concat_target_reprs repr)
      then
        Utils.mref_add product_dim ~key:repr ~data:d ~or_:(fun d2 ->
            (* TODO: consider updating padding *)
            if d <> d2 then
              raise
              @@ Shape_error
                   ( [%string
                       "Conflicting dimensions for the same projection: %{p#Proj_id} %{d#Int} \
                        %{d2#Int}"],
                     [] )));
  List.iter concat_dims ~f:(fun (p, d) ->
      let repr = repr_of p in
      if not @@ Map.mem !product_dim repr then product_dim := Map.set !product_dim ~key:repr ~data:d);
  (* Create fresh iterators for product dimensions, EXCEPT for those that will get their index from
     Conv_input (they will be processed later). *)
  Map.iteri !product_dim ~f:(fun ~key:p ~data:_ ->
      let repr = repr_of p in
      if not (Set.mem conv_input_targets repr) then
        Utils.mref_add_missing projs repr ~f:(fun () -> Idx.(Iterator (get_symbol ()))));
  Set.iter concat_reprs ~f:(fun repr ->
      if Set.mem conv_input_targets repr then ()
      else
        match Map.find !projs repr with
        | Some (Idx.Iterator _) -> ()
        | _ -> projs := Map.set !projs ~key:repr ~data:Idx.(Iterator (get_symbol ())));

  (* Process p_conv_input to populate projs and compute padding *)
  let resolved_padding =
    (* Since locked (layout-committed) tensors register resolved padding for every axis, several
       axes of a class can carry entries; a padding demand routed through the class must fit every
       locked buffer read through it, so every entry is kept, and the check names the first that the
       demand exceeds (gh-ocannl-2041). *)
    Map.of_alist_multi (module Proj_id)
    @@ List.map resolved_padding ~f:(fun (p, committed) -> (repr_of p, committed))
  in
  let inferred_padding = Hashtbl.create (module Proj_id) in

  let proj_env_so_far () =
    {
      v_env;
      proj_classes;
      proj_to_index = !projs;
      inferred_padding;
      resolved_padding;
      product_dim = !product_dim;
      clamp_padded;
    }
  in
  (* Process postponed Conv_input equations, in dependency order (gh-ocannl-1971): a window's index
     is built from the indices of what it ranges over, so a window over another window's target ([u
     = 2*t] with [t = 1*x]) waits for that target, and each window reads every index assigned so
     far. When no window is ready the rest are cyclic ([t = 2*u], [u = 2*t]): each reads what it
     can, which is an unknown projection for an iterated axis. *)
  let index_window (p, conv_input) =
    let idx = get_proj_index (proj_env_so_far ()) conv_input in
    Utils.mref_add projs ~key:(repr_of p) ~data:idx ~or_:(fun idx2 ->
        if not @@ Idx.index_alike idx idx2 then
          raise
          @@ Shape_error
               ( "Multiple constraints on the same Conv_input projection",
                 [ Index_mismatch [ idx; idx2 ] ] ))
  in
  let rec index_windows pending =
    let waits_for_no_target (_, conv_input) =
      List.for_all (named conv_input) ~f:(fun p ->
          let repr = repr_of p in
          Map.mem !projs repr || not (Set.mem conv_input_targets repr))
    in
    match List.partition_tf pending ~f:waits_for_no_target with
    | [], cyclic -> List.iter cyclic ~f:index_window
    | ready, blocked ->
        List.iter ready ~f:index_window;
        index_windows blocked
  in
  index_windows p_conv_input;

  (* Now create fresh iterators for product dimensions that still don't have an index. This is done
     after p_conv_input processing so Conv_input projections don't conflict. *)
  Map.iteri !product_dim ~f:(fun ~key:p ~data:_ ->
      let repr = repr_of p in
      Utils.mref_add_missing projs repr ~f:(fun () -> Idx.(Iterator (get_symbol ()))));

  (* Process deferred concat targets: build Concat indices from component iterators *)
  List.iter concat_targets ~f:(fun (target_pid, proj_dims) ->
      let target_repr = repr_of target_pid in
      let syms =
        List.filter_map proj_dims ~f:(fun (pid, { d; _ }) ->
            let repr = repr_of pid in
            match Map.find !projs repr with
            | Some (Idx.Iterator s) -> Some s
            | Some (Idx.Fixed_idx 0) when d = 0 -> None (* d=0 is invalid dimension, skip *)
            | _ when d = 0 -> None
            | _ ->
                raise
                @@ Shape_error
                     ( [%string
                         "Concat component projection %{pid#Proj_id} (d=%{d#Int}) has no iterator"],
                       [] ))
      in
      let expected_idx = if List.is_empty syms then Idx.Fixed_idx 0 else Idx.Concat syms in
      match Map.find !projs target_repr with
      | None -> projs := Map.set !projs ~key:target_repr ~data:expected_idx
      | Some existing_idx ->
          if not (Idx.index_alike existing_idx expected_idx) then
            raise
            @@ Shape_error
                 ( [%string
                     "Concat target projection %{target_pid#Proj_id} conflicts with existing index"],
                   [ Index_mismatch [ existing_idx; expected_idx ] ] ));
  List.iter shift_targets ~f:(fun (target_pid, named_pid, offset, _) ->
      let expected_idx =
        match Map.find !projs (repr_of named_pid) with
        | Some (Idx.Iterator s) -> Idx.affine ~symbols:[ (1, s) ] ~offset
        | Some (Idx.Fixed_idx k) -> Idx.Fixed_idx (k + offset)
        | Some (Idx.Affine { symbols; offset = o }) -> Idx.affine ~symbols ~offset:(o + offset)
        | None -> Idx.Fixed_idx offset (* a dimension-1 (or empty) named component *)
        | Some idx ->
            raise
            @@ Shape_error
                 ( [%string
                     "Concat target projection %{target_pid#Proj_id}: the named component's index \
                      cannot be shifted"],
                   [ Index_mismatch [ idx ] ] )
      in
      let target_repr = repr_of target_pid in
      match Map.find !projs target_repr with
      | None -> projs := Map.set !projs ~key:target_repr ~data:expected_idx
      | Some existing_idx when Idx.index_alike existing_idx expected_idx -> ()
      | Some existing_idx ->
          raise
          @@ Shape_error
               ( [%string
                   "Concat target projection %{target_pid#Proj_id} conflicts with existing index"],
                 [ Index_mismatch [ existing_idx; expected_idx ] ] ));
  proj_env_so_far ()

let%debug4_sexp verify_proj_equations (proj_env : proj_env)
    ~(verify_when_solved1 : (Idx.axis_index * proj) list)
    ~(verify_when_solved2 : (proj * proj) list) : unit =
  (* gh-ocannl-1889: the equations no binding could carry -- a window or concatenation equated to a
     solved index, or to another window -- are checked once every index is assigned, against the
     environment the caller gets. They were checked before the indices of the windows' own targets
     and of the concat targets existed (so a window over another window's target read as an unknown
     projection), under a catch-all: every error was swallowed, and a window equated to an index it
     does not reach passed silently. Checked last, nothing here fails on a consistent program, so
     nothing is caught. Indices compare by [Idx.index_alike], as in the concat-target pass. A
     [Concat] side comes from an axis that did not close to a plain [Dim]: hand-built equations,
     since a symbolic component is refused by [get_proj_equations] (gh-ocannl-1971). *)
  List.iter verify_when_solved1 ~f:(fun (idx, proj) ->
      let proj_idx = get_proj_index proj_env proj in
      if not @@ Idx.index_alike idx proj_idx then
        raise
        @@ Shape_error
             ( "solve_proj_equations: a window or concatenation is equated to a solved index it \
                does not reach",
               [ Index_mismatch [ idx; proj_idx ]; Projection_mismatch [ Solved idx; proj ] ] ));
  List.iter verify_when_solved2 ~f:(fun (proj1, proj2) ->
      let idx1 = get_proj_index proj_env proj1 in
      let idx2 = get_proj_index proj_env proj2 in
      if not @@ Idx.index_alike idx1 idx2 then
        raise
        @@ Shape_error
             ( "solve_proj_equations: two equated windows (or a window and a concatenation) index \
                differently",
               [ Index_mismatch [ idx1; idx2 ]; Projection_mismatch [ proj1; proj2 ] ] ))

let%debug4_sexp solve_proj_equations ?(clamp_padded = false) (eqs : proj_equation list)
    ~(resolved_padding : (proj_id, committed_padding) List.Assoc.t) : proj_env =
  let classified = classify_proj_equations eqs in
  let proj_env = assign_proj_indices ~clamp_padded ~resolved_padding eqs classified in
  verify_proj_equations proj_env ~verify_when_solved1:classified.verify_when_solved1
    ~verify_when_solved2:classified.verify_when_solved2;
  proj_env

let rec get_product_proj proj_env dim =
  match dim with
  | Sym s -> get_product_proj proj_env (Dim (solved_dim_of_sym s))
  | Dim { proj_id = Some proj_id; d; _ } -> (
      let repr = proj_repr proj_env proj_id in
      if not (Map.mem proj_env.product_dim repr) then None
      else
        match Map.find proj_env.proj_to_index repr with
        | Some (Iterator s) -> Some (repr, d, s)
        | _ -> None)
  | Dim { proj_id = None; _ } -> None
  | Var v ->
      raise
      @@ Shape_error
           ( "projection_of_solved_dims: still not fully inferred for variable "
             ^ Sexp.to_string_hum ([%sexp_of: dim_var] v),
             [ Dim_mismatch [ dim ] ] )
  | Affine _ | Window_pair_offset _ -> None
  | Concat _ -> None

let%debug6_sexp get_dim_padding (proj_env : proj_env) (dim : dim) : axis_padding option =
  match dim with
  | Dim { proj_id = Some proj_id; _ } | Sym { sym_proj_id = Some proj_id; _ } ->
      let repr = proj_repr proj_env proj_id in
      Hashtbl.find proj_env.inferred_padding repr
  | _ -> assert false

let product_dim_iterators proj_env =
  Map.to_alist proj_env.product_dim
  |> List.filter_map ~f:(fun (p, d) ->
      match Map.find proj_env.proj_to_index p with
      | Some (Idx.Iterator s) -> Some (p, d, s)
      | _ -> None)

module For_testing = struct
  let zero_pinned eqs =
    List.filter_map eqs ~f:(function
      | Proj_eq (Proj (p, _), Solved (Idx.Fixed_idx 0))
      | Proj_eq (Solved (Idx.Fixed_idx 0), Proj (p, _)) ->
          Some p
      | _ -> None)
end
