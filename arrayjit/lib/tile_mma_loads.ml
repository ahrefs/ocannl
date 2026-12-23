open Base
module Idx = Indexing
module Tn = Tnode

(* Where a node lives once scheduled: workgroup-shared when the schedule placed it there, per-thread
   when its placement is [Local], device otherwise. *)
let node_space (opt : Low_level.optimized) (tn : Tn.t) =
  if Set.mem opt.Low_level.workgroup_shared tn then `Shared
  else if Tn.Placements.is_local_peek opt.Low_level.optimize_ctx.Low_level.placements tn then
    `Thread
  else `Device

(* A [Tile_mma]'s operations per execution, before its lane group shares them. *)
let tile_mma_ops ~m ~n ~k = 2 * m * n * k

type operand_load =
  | Ldmatrix of { lane_bytes : int }
  | Fragment_load
  | Gather of { elt_bytes : int }
[@@deriving sexp_of, equal]

(* A [Tile_mma] operand's space and layout as the renderer classifies them: its {!node_space};
   [`Swizzled_b128] for a [Swizzle_b128] entry of [optimized.swizzled]. *)
let operand_place (opt : Low_level.optimized) (tn : Tn.t) : Device_description.mma_operand_place =
  let space = node_space opt tn in
  let layout =
    match Map.find opt.Low_level.swizzled tn with
    | Some Low_level.Swizzle_b128 -> `Swizzled_b128
    | Some Low_level.Swizzle_elem | None -> `Plain
  in
  (space, layout)

let operand_load_instructions ~lanes ~elements ~elt_bytes = function
  (* One matrix load delivers [lane_bytes] to each lane; a partial one still costs an
     instruction. *)
  | Ldmatrix { lane_bytes } ->
      ((elements * elt_bytes) + (lane_bytes * lanes) - 1) / (lane_bytes * lanes)
  (* One cooperative load per fragment ([nvcuda::wmma::load_matrix_sync]). *)
  | Fragment_load -> 1
  (* One load per element a lane gathers, whatever its width. *)
  | Gather _ -> (elements + lanes - 1) / lanes

(* One execution of an accepted statement, per lane: per intrinsic tile [(tm, tn, tk)] of the arm's
   own description, the emission loads [a] fragments ([tm x tk]) and [b] fragments ([tk x tn]): once
   per reduction step each, reused across the other's free axis, or -- where the arm reloads -- for
   every tile of that axis too. [a]'s [ldmatrix] form is [.x4] (16 bytes per lane), [b]'s [.x2] (8
   bytes per lane), in every inline-PTX arm; an arm whose fragments load whole ([mf_fragment_loads]:
   wmma, [simdgroup_load], rocWMMA) issues one load per fragment. Extents the tile does not divide
   (the arm declines them) have no count. *)
let statement_operand_load_forms (fragments : Device_description.mma_fragments)
    ~ldmatrix:(a_ldm, b_ldm) ~a_prec ~b_prec ~lanes ~m ~n ~k =
  let { Device_description.mf_tile = tm, tn, tk; mf_reloads; mf_fragment_loads } = fragments in
  if tm > 0 && tn > 0 && tk > 0 && m % tm = 0 && n % tn = 0 && k % tk = 0 then
    let mt = m / tm and nt = n / tn and kt = k / tk in
    let a_frags, b_frags =
      if mf_reloads then (mt * nt * kt, mt * nt * kt) else (mt * kt, nt * kt)
    in
    let loads prec ldm ~lane_bytes ~elements ~frags =
      let elt_bytes = Ops.prec_in_bytes prec in
      let form =
        if ldm then Ldmatrix { lane_bytes }
        else if mf_fragment_loads then Fragment_load
        else Gather { elt_bytes }
      in
      (form, frags * operand_load_instructions ~lanes:(max 1 lanes) ~elements ~elt_bytes form)
    in
    Some
      ( loads a_prec a_ldm ~lane_bytes:16 ~elements:(tm * tk) ~frags:a_frags,
        loads b_prec b_ldm ~lane_bytes:8 ~elements:(tk * tn) ~frags:b_frags )
  else None

let statement_operand_loads fragments ~ldmatrix ~a_prec ~b_prec ~lanes ~m ~n ~k =
  Option.map (statement_operand_load_forms fragments ~ldmatrix ~a_prec ~b_prec ~lanes ~m ~n ~k)
    ~f:(fun ((_, a), (_, b)) -> (a, b))

(* Every [Tile_mma] statement the statement walk reaches, with its executions per lane group ([scale
   / lanes]), lanes and emission scope -- [None] where the renderer's layouts or the backend's hook
   decline it, so its scalar fallback renders. Shared by the operand-load count and the accepted
   tile-MMA work the ranking score prices at the matrix units' rate (gh-ocannl-1442). *)
type mma_site = {
  ms_stmt : Low_level.t;
  ms_scale : int;
  ms_lanes : int;
  ms_scope :
    (Device_description.mma_emission_scope
    * Device_description.mma_operand_place
    * Device_description.mma_operand_place)
    option;
}

let tile_mma_scopes ~(capabilities : Device_description.codegen_capabilities)
    (opt : Low_level.optimized) : mma_site list =
  let prec tn = Lazy.force tn.Tn.storage_prec in
  let layout tn ~ld ~idcs =
    Low_level.mma_operand_layout
      (Map.find opt.Low_level.swizzled tn)
      ~ld ~idcs ~dims:(Lazy.force tn.Tn.dims)
  in
  (* An operand as the hooks receive it: its leading dimension, space and layout — or nothing, where
     the renderer declines the layout before any hook (the scalar fallback renders). *)
  let operand tn ~ld ~idcs =
    match layout tn ~ld ~idcs with
    | `Decline _ -> None
    | (`Plain | `Swizzled_b128) as layout -> Some (ld, (fst (operand_place opt tn), layout))
  in
  (* The persistent-fragment regions the renderer recognizes ([Low_level.fragment_region], its own
     recognition), keyed by fragment: the backing target as the fragment scope addresses it, or
     [None] where the target's layout declines the scope (the ordinary rendering follows). *)
  let regions = Hashtbl.create (module Tn) in
  let rec find_regions () (c : Low_level.t) =
    match c with
    (* A fragment region encloses a [Tile_mma]; its scalar fallback holds none. *)
    | Low_level.Tile_mma _ -> ()
    | other ->
        (match Low_level.fragment_region other with
        | Some r when Set.mem opt.Low_level.simdgroup_fragments r.Low_level.fr_fragment ->
            Hashtbl.set regions ~key:r.fr_fragment
              ~data:(operand r.fr_target ~ld:r.fr_target_ld ~idcs:r.fr_target_base)
        | Some _ | None -> ());
        Low_level.fold_stmt_children ~stmt:find_regions ~scalar:(fun () _ -> ()) ~init:() other
  in
  find_regions () opt.Low_level.llc;
  let sites = ref [] in
  let rec go ~scale ~env () (c : Low_level.t) =
    match c with
    | Low_level.For_loop { index; from_; to_; body; _ } | Scan_loop { index; from_; to_; body; _ }
      ->
        let extent = max 0 (to_ - from_ + 1) in
        go ~scale:(scale * extent) ~env:((index, extent) :: env) () body
    | Tile_mma
        {
          d = d_tn, d_idcs;
          a = a_tn, a_idcs;
          b = b_tn, b_idcs;
          ta;
          tb;
          m;
          n;
          k;
          ldd;
          lda;
          ldb;
          lane;
          _;
        } ->
        let lanes =
          max 1 (List.Assoc.find env lane ~equal:Idx.equal_symbol |> Option.value ~default:1)
        in
        let a_prec = prec a_tn and b_prec = prec b_tn and d_prec = prec d_tn in
        (* The emission scope and acceptance, both the renderer's and the backend hook's own
           decisions, asked in the renderer's order. A recognized region of a marked fragment
           renders in the fragment scope over its backing target when the hook accepts it there,
           else as statements against the target; any other statement on its own, with its own
           destination. A statement whose layouts or hooks decline renders scalar or register-tiled
           code: nothing the arm description says applies to it. *)
        let scope =
          match
            ( operand a_tn ~ld:lda ~idcs:a_idcs,
              operand b_tn ~ld:ldb ~idcs:b_idcs,
              operand d_tn ~ld:ldd ~idcs:d_idcs )
          with
          | Some a, Some b, own -> (
              let accepts ~fragment_target ~d =
                capabilities.mma_accepts ~d_prec ~a_prec ~b_prec ~ta ~tb ~m ~n ~k ~fragment_target
                  ~d ~a ~b
              in
              let on_its_own =
                Option.bind own ~f:(fun own ->
                    Option.some_if
                      (accepts ~fragment_target:None ~d:own)
                      (Device_description.Mma_per_statement, snd a, snd b))
              in
              match Hashtbl.find regions d_tn with
              | Some (Some target) ->
                  let fragment_update =
                    match own with
                    | Some own -> accepts ~fragment_target:(Some target) ~d:own
                    | None -> false
                  in
                  if fragment_update then Some (Device_description.Mma_fragment_scope, snd a, snd b)
                  else
                    Option.some_if
                      (accepts ~fragment_target:None ~d:target)
                      (Device_description.Mma_per_statement, snd a, snd b)
              | Some None | None -> on_its_own)
          | _ -> None
        in
        sites := { ms_stmt = c; ms_scale = scale; ms_lanes = lanes; ms_scope = scope } :: !sites
    | other ->
        Low_level.fold_stmt_children ~stmt:(go ~scale ~env) ~scalar:(fun () _ -> ()) ~init:() other
  in
  go ~scale:1 ~env:[] () opt.Low_level.llc;
  List.rev !sites

(* Per [Tile_mma] statement the walk reaches: its executions per lane group and, per operand, its
   place, load form and per-lane instructions per execution -- [None] where the statement is
   declined or its arm undescribed. The one description both the operand-load count and the
   device-gather count (gh-ocannl-1495) read. *)
let tile_mma_operand_forms ~(capabilities : Device_description.codegen_capabilities)
    (opt : Low_level.optimized) =
  let prec tn = Lazy.force tn.Tn.storage_prec in
  List.map (tile_mma_scopes ~capabilities opt)
    ~f:(fun { ms_stmt; ms_scale = scale; ms_lanes = lanes; ms_scope = scope } ->
      match ms_stmt with
      | Low_level.Tile_mma { d = d_tn, _; a = a_tn, _; b = b_tn, _; ta; tb; m; n; k; _ } -> (
          let a_prec = prec a_tn and b_prec = prec b_tn and d_prec = prec d_tn in
          let description =
            Option.map scope ~f:(fun (scope, a_place, b_place) ->
                ( (a_place, b_place),
                  capabilities.mma_operand_loads ~a_prec ~b_prec ~d_prec ~scope ~ta ~tb ~a:a_place
                    ~b:b_place,
                  capabilities.mma_operand_fragments ~a_prec ~b_prec ~d_prec ~scope ))
          in
          match description with
          | Some ((a_place, b_place), ldmatrix, Some fragments) ->
              Option.map
                (statement_operand_load_forms fragments ~ldmatrix ~a_prec ~b_prec ~lanes ~m ~n ~k)
                ~f:(fun ((a_form, a_loads), (b_form, b_loads)) ->
                  (scale / lanes, [ (a_place, a_form, a_loads); (b_place, b_form, b_loads) ]))
          | Some (_, _, None) | None -> None)
      | _ -> None)

let tile_mma_operand_loads ~capabilities opt =
  List.map
    (tile_mma_operand_forms ~capabilities opt)
    ~f:
      (Option.map ~f:(fun (executions, operands) ->
           (executions, List.sum (module Int) operands ~f:(fun (_, _, loads) -> loads))))

(* gh-ocannl-1495: the per-lane gathers a kernel's accepted [Tile_mma] statements issue straight
   from device memory -- operands the arm gathers element by element ([Gather]) from a [`Device]
   place -- in the operand-load count's unit. A declined or undescribed statement adds nothing: its
   pricing is the score's as before. *)
let device_operand_gathers ~capabilities opt =
  List.sum
    (module Int)
    (tile_mma_operand_forms ~capabilities opt)
    ~f:(function
      | None -> 0
      | Some (executions, operands) ->
          executions
          * List.sum
              (module Int)
              operands
              ~f:(fun (((space, _) : Device_description.mma_operand_place), form, loads) ->
                match (space, form) with `Device, Gather _ -> loads | _ -> 0))

let accepted_tile_mma_flops ~capabilities (opt : Low_level.optimized) =
  List.sum
    (module Int)
    (tile_mma_scopes ~capabilities opt)
    ~f:(fun { ms_stmt; ms_scale; ms_lanes; ms_scope } ->
      match (ms_stmt, ms_scope) with
      | Low_level.Tile_mma { m; n; k; _ }, Some _ -> ms_scale / ms_lanes * tile_mma_ops ~m ~n ~k
      | _ -> 0)

type load_count = No_tile_mma | Undescribed | Loads of int [@@deriving sexp_of, equal]

let combine_load_counts counts =
  if List.exists counts ~f:(equal_load_count Undescribed) then Undescribed
  else
    match
      List.filter_map counts ~f:(function Loads n -> Some n | No_tile_mma | Undescribed -> None)
    with
    | [] -> No_tile_mma
    | ns -> Loads (List.sum (module Int) ns ~f:Fn.id)

let operand_load_count ~capabilities opt =
  match tile_mma_operand_loads ~capabilities opt with
  | [] -> No_tile_mma
  | sites when List.exists sites ~f:Option.is_none -> Undescribed
  | sites ->
      Loads
        (List.sum
           (module Int)
           (List.filter_opt sites)
           ~f:(fun (executions, loads) -> executions * loads))
