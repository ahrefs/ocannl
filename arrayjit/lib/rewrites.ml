(* The algebraic-rewrite tier over raw lowered code; the contract is in the interface. *)

open Base

type target = { online_softmax_auto_block : int; winograd_order : Winograd.order }

let conservative_target = { online_softmax_auto_block = 0; winograd_order = Tile_scratch }

type rewrite = {
  name : string;
  enabled : unit -> bool;
  apply : intent_root:Online_softmax.intent_root_fn -> target -> Low_level.t -> Low_level.t;
  retained : unit -> int;
}

let tier : rewrite list =
  [
    {
      name = "online_softmax";
      enabled = Online_softmax.enabled;
      apply =
        (fun ~intent_root target ->
          Online_softmax.rewrite ~intent_root ~auto_block:target.online_softmax_auto_block);
      retained = Online_softmax.retained;
    };
    {
      name = "winograd_conv";
      enabled = Winograd.enabled;
      apply = (fun ~intent_root:_ target -> Winograd.rewrite ~order:target.winograd_order);
      retained = Winograd.retained;
    };
    {
      name = "prefix_scan";
      enabled = Prefix_scan.enabled;
      apply = (fun ~intent_root:_ _target -> Prefix_scan.rewrite);
      retained = Prefix_scan.retained;
    };
    {
      name = "fp_contract, fp_reassociate, fp_finite_math";
      enabled = Fp_algebra.enabled;
      apply = (fun ~intent_root:_ _target -> Fp_algebra.rewrite (Low_level.Fp_licence.of_config ()));
      retained = Fn.const 0;
    };
  ]

let reset = Rewrite_kit.Minted.reset_all
let retained () = List.map tier ~f:(fun r -> (r.name, r.retained ()))
let max_rounds = 8

let apply ?(intent_root = Online_softmax.intent_root_of_placements Tnode.Placements.empty)
    ?(target = conservative_target) (llc : Low_level.t) : Low_level.t =
  match List.filter tier ~f:(fun r -> r.enabled ()) with
  | [] -> llc
  | enabled ->
      let rec fixpoint round llc =
        let llc' = List.fold enabled ~init:llc ~f:(fun llc r -> r.apply ~intent_root target llc) in
        if Low_level.equal llc' llc then llc'
        else if round >= max_rounds then
          invalid_arg
            (Printf.sprintf
               "Rewrites.apply: no fixpoint after %d rounds of [%s] -- a rewrite keeps changing \
                its own output, so it is not idempotent or does not consume its pattern"
               max_rounds
               (String.concat ~sep:"; " (List.map enabled ~f:(fun r -> r.name))))
        else fixpoint (round + 1) llc'
      in
      fixpoint 1 llc
