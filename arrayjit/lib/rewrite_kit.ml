(* The kit the rewrite tier's members share; the contract is in the interface. *)

open Base
module LL = Low_level
module Tn = Tnode

module Gate = struct
  type t = { mutable override : bool option; setting : unit -> bool }

  let make setting = { override = None; setting }
  let set gate b = gate.override <- b
  let enabled gate = match gate.override with Some b -> b | None -> gate.setting ()
end

module Minted = struct
  let resets : (unit -> unit) list ref = ref []
  let reset_all () = List.iter !resets ~f:(fun reset -> reset ())
  let () = Tn.register_before_accessibility_snapshot reset_all

  module Make (Member : sig
    val own_namespace : string

    module Key : Hashtbl.Key.S
  end) =
  struct
    let last_id = ref (-1)

    let fresh_id () =
      Int.incr last_id;
      !last_id

    let memo : (Member.Key.t, Tn.t) Hashtbl.t Tn.Weak_table.t = Tn.Weak_table.create 16
    let reset () = Tn.Weak_table.reset memo
    let () = resets := reset :: !resets
    let retained () = Tn.live_entries memo

    let mint ?memory_mode ~(like : Tn.t) ~key ~label ~dims prec =
      Hashtbl.find_or_add
        (Tn.memo_bucket memo like ~create:(fun () -> Hashtbl.create (module Member.Key)))
        key
        ~default:(fun () ->
          let tn =
            Tn.create ~namespace:Member.own_namespace (Tn.Specified prec) ~id:(fresh_id ())
              ~label:(Tn.Label.cons label like.Tn.label)
              ~unpadded_dims:dims
              ~padding:(lazy None)
              ()
          in
          Option.iter memory_mode ~f:(fun (mode, provenance) ->
              Tn.update_memory_mode tn mode provenance);
          tn)
  end
end

let carried st init : LL.carried =
  let next = LL.get_scope st in
  let prev = LL.get_scope st in
  { prev; next; init }
