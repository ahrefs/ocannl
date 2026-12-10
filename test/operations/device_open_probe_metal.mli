(** The Metal device-open rendezvous for [device_open_race] (gh-ocannl-2764). *)

(** What the peer of the first domain to reach queue creation was seen doing while that domain was
    held there. *)
type peer =
  | Waiting  (** Found the ordinal's initialization lock held: the opens are serialized. *)
  | Creating  (** Reached queue creation too: the opens are not serialized. *)
  | Finished  (** Returned or raised from its open without either. *)
  | Not_seen  (** No domain reached queue creation. *)

type counts = { queue_creations : int; peer : peer }

val available : bool
val peer_name : peer -> string

val with_open_rendezvous : (((unit -> 'b) -> 'b) -> 'a) -> 'a * counts
(** [with_open_rendezvous f] runs [f racing] with {!Metal_backend.device_open_test_hook} set. Each
    racing domain makes its open as [racing (fun () -> open ...)]. The first domain to reach queue
    creation is held there until its peer is seen waiting for the ordinal's lock, reaching queue
    creation itself, or finishing its open -- a peer cannot take the warm path while the device is
    unpublished, so one of the three follows. The wait has no bound of its own: a hang is left to
    the caller's process cap. *)
