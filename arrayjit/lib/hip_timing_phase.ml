open Base

let unread_sentinel = Unsigned.UInt32.max_int
let simd_pair_bit = Unsigned.UInt32.of_int 0x100

let is_odd_simd_pair id =
  not (Unsigned.UInt32.equal (Unsigned.UInt32.logand id simd_pair_bit) Unsigned.UInt32.zero)

let padding ids =
  let workgroups = Array.length ids in
  if workgroups = 0 || workgroups % 2 <> 0 then None
  else
    let half = workgroups / 2 in
    Array.find_mapi ids ~f:(fun i id ->
        Option.some_if
          ((not (is_odd_simd_pair id)) && is_odd_simd_pair ids.((i + workgroups - 1) % workgroups))
          i)
    |> Option.filter ~f:(fun start ->
        Array.for_alli ids ~f:(fun i id ->
            (not (Unsigned.UInt32.equal id unread_sentinel))
            && Bool.equal (is_odd_simd_pair id) ((i + workgroups - start) % workgroups >= half)))

let parity_string ids =
  String.init (Array.length ids) ~f:(fun i ->
      let id = ids.(i) in
      if Unsigned.UInt32.equal id unread_sentinel then '?'
      else if is_odd_simd_pair id then '1'
      else '0')

let ids_hex ids =
  Array.to_list ids
  |> List.map ~f:(fun id -> Printf.sprintf "0x%08lx" (Unsigned.UInt32.to_int32 id))
  |> String.concat ~sep:","

type probe_event = { ids : Unsigned.uint32 array; padding : int option }

let observer : (probe_event -> unit) option Stdlib.Domain.DLS.key =
  Stdlib.Domain.DLS.new_key (fun () -> None)

let notify ~ids ~padding =
  match Stdlib.Domain.DLS.get observer with
  | None -> ()
  | Some f -> (
      try f { ids = Array.copy ids; padding }
      with exn -> (
        Stdlib.Domain.DLS.set observer None;
        try Stdio.eprintf "hip-phase: observer raised and was dropped: %s\n%!" (Exn.to_string exn)
        with _ -> ()))

let with_observer f thunk =
  let prev = Stdlib.Domain.DLS.get observer in
  Stdlib.Domain.DLS.set observer (Some f);
  Exn.protect ~f:thunk ~finally:(fun () -> Stdlib.Domain.DLS.set observer prev)
