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

type reading = { ids : Unsigned.uint32 array; padding : int option }
type probe_event = (reading, string) Result.t
