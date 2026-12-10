type peer = Waiting | Creating | Finished | Not_seen
type counts = { queue_creations : int; peer : peer }

let available = false

let peer_name = function
  | Waiting -> "waiting"
  | Creating -> "creating"
  | Finished -> "finished"
  | Not_seen -> "not_seen"

let with_open_rendezvous _ = failwith "Metal device-open probe requires arrayjit.metal_backend"
