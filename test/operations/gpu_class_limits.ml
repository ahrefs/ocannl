(* The device-free half of the CUDA and HIP limits (ahrefs/ocannl#2666, row H1).

   [Ir.Cuda_limits.class_limits] holds what no CUDA device attribute answers, and [Ir.Hip_limits]
   the scratch arithmetic a HIP link is judged by. Both are read here on every backend. The golden
   states the CUDA constants: a refit moves it deliberately. The CUDA-gated leg holds the backend's
   published limits to them on every field it does not query. *)

open Base
open Verdict.Claims
module BI = Ir.Backend_intf
module HL = Ir.Hip_limits

(* A record's sexp as its fields. Comparing these rather than reading the fields keeps the
   ranking-only ones behind their accessor ([limits_field_classes]). *)
let fields limits =
  match BI.sexp_of_hardware_limits limits with
  | Sexp.List fields ->
      List.map fields ~f:(function
        | Sexp.List [ Sexp.Atom name; value ] -> (name, Some value)
        | Sexp.List [ Sexp.Atom name ] | Sexp.Atom name -> (name, None)
        | other -> failwith ("gpu_class_limits: unexpected field " ^ Sexp.to_string other))
  | Sexp.Atom atom -> failwith ("gpu_class_limits: unexpected record " ^ atom)

let differing a b =
  let a = fields a and b = fields b in
  let value of_ name = List.Assoc.find of_ name ~equal:String.equal in
  List.map (a @ b) ~f:fst
  |> List.dedup_and_sort ~compare:String.compare
  |> List.filter ~f:(fun name ->
      not (Option.equal (Option.equal Sexp.equal) (value a name) (value b name)))

(* What [Cuda_backend.hardware_limits] fills over the class. *)
let queried =
  [
    "codegen_tag";
    "device_wavefronts";
    "max_grid_x";
    "max_resident_threads";
    "max_threads_per_workgroup";
    "max_workgroup_dims";
    "max_workgroup_memory_bytes";
    "multiprocessors";
    "workgroup_residency";
  ]

(* Below, at and past each tensor-core cutoff. *)
let capabilities = [ 61; 70; 75; 80; 86; 89; 90; 100; 120 ]

let () =
  let base = Ir.Cuda_limits.class_limits ~cc:61 in
  Stdio.printf "CUDA class constants, the tensor-core fields and the warp apart:\n";
  (* The warp has a claim of its own: its field's name would file this golden as Metal kernel text
     ([codegen_text_inventory]). *)
  List.iter
    (fields { base with mma = None; simdgroup_width = None })
    ~f:(fun (name, value) ->
      Option.iter value ~f:(fun value ->
          if not (Sexp.equal value (Sexp.List [])) then
            Stdio.printf "  %s = %s\n" name (Sexp.to_string value)));
  p "the CUDA class shuffles over a warp of 32"
    (Option.equal Int.equal base.simdgroup_width (Some 32));
  p_all ~min:9 "the CUDA class varies with the compute capability in its tensor-core fields only"
    capabilities ~f:(fun cc ->
      List.for_all
        (differing base (Ir.Cuda_limits.class_limits ~cc))
        ~f:(String.is_prefix ~prefix:"mma"));
  p_all ~min:9 "the CUDA class carries Cuda_mma's descriptor for its compute capability"
    capabilities ~f:(fun cc ->
      Option.equal BI.equal_mma_capability (Ir.Cuda_limits.class_limits ~cc).mma
        (Ir.Cuda_mma.capability ~cc))

let () =
  let limit resident_threads = HL.scratch_limit_per_work_item ~resident_threads in
  (* minix's gfx1151: 20 multiprocessors of 2048 resident work-items. 4 GiB over them is 104857.6
     bytes, and the granule is 64. *)
  let gfx1151 = 20 * 2048 in
  p "gfx1151's scratch limit is the largest whole granule its full occupancy leaves"
    (Option.equal Int.equal (limit gfx1151) (Some 104832));
  p "a frame of exactly the limit is allocated as is"
    (HL.scratch_allocated_per_work_item 104832 = 104832);
  p "a frame under the unrounded share is refused once rounded up to its granule"
    (104848 * gfx1151 < HL.scratch_total_cap_bytes
    && HL.scratch_allocated_per_work_item 104848 = 104896
    && HL.scratch_allocated_per_work_item 104848 > Option.value_exn (limit gfx1151));
  p_all ~min:2 "a device reporting no usable occupancy refuses nothing" [ 0; -1 ] ~f:(fun r ->
      Option.is_none (limit r));
  p "an occupancy leaving less than one granule states no limit"
    (Option.is_none (limit (HL.scratch_total_cap_bytes / 32)));
  p "the declared-array budget stays 1024 bytes under the 262136-byte frame hiprtc compiles"
    (HL.declared_frame_limit_bytes = 262136 - 1024)

(* The minimum over the attached devices, off the backend's own dump. *)
let live_compute_capability ctx =
  let of_fields device =
    let find key = List.Assoc.find device key ~equal:String.equal in
    match (find "compute_capability_major", find "compute_capability_minor") with
    | Some major, Some minor -> Some ((Int.t_of_sexp major * 10) + Int.t_of_sexp minor)
    | _ -> None
  in
  Option.bind
    (BI.parse_static_properties (Context.static_properties ctx))
    ~f:(fun { devices; _ } ->
      Option.bind
        (Option.all (List.map devices ~f:of_fields))
        ~f:(List.min_elt ~compare:Int.compare))

let () =
  let ctx = Context.auto () in
  let backend = Context.backend_name ctx in
  let cuda_leg = Verdict.leg ~when_:(String.equal backend "cuda") ~on:backend () in
  in_leg ~leg:cuda_leg
    "on CUDA, the published limits are Cuda_limits.class_limits on every field not queried"
    (fun label ->
      p label
        (match live_compute_capability ctx with
        | None -> false
        | Some cc ->
            let moved = differing (Ir.Cuda_limits.class_limits ~cc) (Context.hardware_limits ctx) in
            Stdio.eprintf
              "gpu_class_limits: cc=%d filled by the backend: %s (not part of the golden)\n%!" cc
              (String.concat ~sep:" " moved);
            (not (List.is_empty moved))
            && List.for_all moved ~f:(List.mem queried ~equal:String.equal)))
