open Base

external native_core_classes_str : unit -> string = "ocannl_core_classes_str"
external effective_cpu_count_stub : unit -> int = "ocannl_effective_cpu_count"
external affinity_mask_stub : unit -> int64 = "ocannl_affinity_mask"
external hypervisor_present_stub : unit -> int = "ocannl_hypervisor_present"
external set_process_affinity_stub : int64 -> int = "ocannl_set_process_affinity"

type core_class = { perf_rank : int; count : int; mask : int64 } [@@deriving sexp, compare, equal]

(* --- Pure parsing, exposed for tests. --- *)

let parse_cpu_list s =
  let parse_range part =
    match String.lsplit2 part ~on:'-' with
    | None -> Option.map (Int.of_string_opt (String.strip part)) ~f:(fun c -> [ c ])
    | Some (lo, hi) -> (
        match (Int.of_string_opt (String.strip lo), Int.of_string_opt (String.strip hi)) with
        | Some lo, Some hi when lo <= hi -> Some (List.range lo (hi + 1))
        | _ -> None)
  in
  let s = String.strip s in
  if String.is_empty s then None
  else String.split s ~on:',' |> List.map ~f:parse_range |> Option.all |> Option.map ~f:List.concat

let mask_of_cpu_list cpus =
  if List.is_empty cpus then None
  else if List.exists cpus ~f:(fun c -> c < 0 || c >= 64) then None
  else Some (List.fold cpus ~init:0L ~f:(fun acc c -> Int64.(acc lor shift_left 1L c)))

(* [decide_pool_restriction] picks classes positionally (fastest first), so the one ordering
   convention lives here and both parsers share it. *)
let sort_fastest_first classes =
  List.sort classes ~compare:(fun a b -> Int.compare b.perf_rank a.perf_rank)

let parse_classes_str s =
  let parse_item item =
    match String.split item ~on:':' with
    | [ rank; count; mask ] -> (
        match
          (Int.of_string_opt rank, Int.of_string_opt count, Int64.of_string_opt ("0x" ^ mask))
        with
        | Some perf_rank, Some count, Some mask when count > 0 -> Some { perf_rank; count; mask }
        | _ -> None)
    | _ -> None
  in
  if String.is_empty s then []
  else
    match String.split s ~on:';' |> List.map ~f:parse_item |> Option.all with
    | None -> []
    | Some classes -> sort_fastest_first classes

let classes_of_ranked_cpu_lists ranked =
  ranked
  |> List.map ~f:(fun (perf_rank, cpus) ->
      Option.map (mask_of_cpu_list cpus) ~f:(fun mask ->
          { perf_rank; count = List.length cpus; mask }))
  |> Option.all
  |> Option.value_map ~default:[] ~f:sort_fastest_first

(* --- Platform probes. --- *)

let read_sys_file path = try Some (String.strip (Stdio.In_channel.read_all path)) with _ -> None

(* Intel hybrid exposes the two classes directly; ARM big.LITTLE (and DynamIQ) exposes per-CPU
   relative capacity instead, so group CPUs by capacity and rank the groups by it. Any missing or
   unparsable piece yields [[]] (read as: uniform or unknown). *)
let linux_classes () =
  match
    (read_sys_file "/sys/devices/cpu_core/cpus", read_sys_file "/sys/devices/cpu_atom/cpus")
  with
  | Some core, Some atom -> (
      match (parse_cpu_list core, parse_cpu_list atom) with
      | Some core, Some atom -> classes_of_ranked_cpu_lists [ (1, core); (0, atom) ]
      | _ -> [])
  | _ when not (Stdlib.Sys.file_exists "/sys/devices/system/cpu/cpu0/cpu_capacity") ->
      (* The common uniform-x86 case: skip the per-CPU walk below (one failed open per CPU on a big
         server) when the first capacity file is already absent. *)
      []
  | _ -> (
      match Option.bind (read_sys_file "/sys/devices/system/cpu/present") ~f:parse_cpu_list with
      | None -> []
      | Some cpus -> (
          let capacities =
            List.map cpus ~f:(fun c ->
                Option.bind
                  (read_sys_file (Printf.sprintf "/sys/devices/system/cpu/cpu%d/cpu_capacity" c))
                  ~f:Int.of_string_opt
                |> Option.map ~f:(fun cap -> (cap, c)))
            |> Option.all
          in
          match capacities with
          | None -> []
          | Some pairs ->
              let groups =
                Hashtbl.of_alist_multi (module Int) pairs
                |> Hashtbl.to_alist
                |> List.sort ~compare:(fun (a, _) (b, _) -> Int.compare a b)
              in
              if List.length groups < 2 then []
              else classes_of_ranked_cpu_lists (List.mapi groups ~f:(fun i (_, cpus) -> (i, cpus))))
      )

let core_classes =
  let classes =
    lazy
      (let s = native_core_classes_str () in
       if not (String.is_empty s) then parse_classes_str s
       else if Stdlib.Sys.file_exists "/sys/devices/system/cpu" then linux_classes ()
       else [])
  in
  fun () -> Lazy.force classes

let total_logical_count classes = List.sum (module Int) classes ~f:(fun c -> c.count)

let effective_cpu_count () =
  let n = effective_cpu_count_stub () in
  if n > 0 then n else max 1 (Stdlib.Domain.recommended_domain_count ())

let current_affinity_mask () = match affinity_mask_stub () with 0L -> None | m -> Some m

(* On Windows, "Microsoft Hv" reads as [`No] on both native hosts with WSL2/VBS and Hyper-V guests.
   The guests expose uniform topology, so the core-classes check gates them. See
   [ocannl_hypervisor_present] for the KVM exception and why the root-partition check fails. *)
let hypervisor_present () =
  match hypervisor_present_stub () with 1 -> `Yes | 0 -> `No | _ -> `Unknown

type pool_decision = { pool_restrict : core_class option; pool_width : int; pool_tag : string }
[@@deriving sexp_of]

let unrestricted_decision ~effective ~affinity_mask =
  let pool_tag =
    match affinity_mask with
    | Some m when Int64.popcount m = effective && effective < 64 ->
        Printf.sprintf "w%dx%Lx" effective m
    | _ -> "w" ^ Int.to_string effective
  in
  { pool_restrict = None; pool_width = effective; pool_tag }

let decide_pool_restriction ~openmp ~setting ~classes ~hypervisor ~effective ~affinity_mask =
  let keep = unrestricted_decision ~effective ~affinity_mask in
  let restrict_to (cls : core_class) suffix =
    {
      pool_restrict = Some cls;
      pool_width = cls.count;
      pool_tag = "w" ^ Int.to_string cls.count ^ suffix;
    }
  in
  let hybrid_restrictable =
    List.length classes >= 2
    && List.for_all classes ~f:(fun (c : core_class) -> Int64.(c.mask <> 0L))
  in
  let native = match hypervisor with `No -> true | `Yes | `Unknown -> false in
  let externally_pinned = effective < total_logical_count classes in
  if not (openmp && hybrid_restrictable) then keep
  else
    match setting with
    | `All -> keep
    | `Auto when (not native) || externally_pinned -> keep
    | `Auto | `Performance -> restrict_to (List.hd_exn classes) "P"
    | `Efficiency -> restrict_to (List.nth_exn classes 1) "E"

let restrict_process_to_mask mask =
  match set_process_affinity_stub mask with
  | 0 -> Ok ()
  | -1 -> Error "process affinity is not supported on this platform"
  | _ -> Error (Printf.sprintf "setting the process affinity mask 0x%Lx failed" mask)
