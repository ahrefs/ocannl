(* The algebraic-rewrite tier over raw lowered code; the contract is in the interface. *)

open Base

type target = { online_softmax_auto_block : int }

let conservative_target = { online_softmax_auto_block = 0 }

type rewrite = {
  name : string;
  enabled : unit -> bool;
  apply : is_alias_parent:(Tnode.t -> bool) -> target -> Low_level.t -> Low_level.t;
  retained : unit -> int;
}

let tier : rewrite list =
  [
    {
      name = "online_softmax";
      enabled = Online_softmax.enabled;
      apply =
        (fun ~is_alias_parent target ->
          Online_softmax.rewrite ~is_alias_parent ~auto_block:target.online_softmax_auto_block);
      retained = Online_softmax.retained;
    };
    {
      name = "winograd_conv";
      enabled = Winograd.enabled;
      apply = (fun ~is_alias_parent:_ _target -> Winograd.rewrite);
      retained = Winograd.retained;
    };
    {
      name = "prefix_scan";
      enabled = Prefix_scan.enabled;
      apply = (fun ~is_alias_parent:_ _target -> Prefix_scan.rewrite);
      retained = Prefix_scan.retained;
    };
    {
      name = "fp_contract, fp_reassociate, fp_finite_math";
      enabled = Fp_algebra.enabled;
      apply =
        (fun ~is_alias_parent:_ _target -> Fp_algebra.rewrite (Low_level.Fp_licence.of_config ()));
      retained = Fn.const 0;
    };
  ]

let reset = Rewrite_kit.Minted.reset_all
let retained () = List.map tier ~f:(fun r -> (r.name, r.retained ()))
let max_rounds = 8

let apply ?(is_alias_parent = Fn.const false) ?(target = conservative_target) (llc : Low_level.t) :
    Low_level.t =
  match List.filter tier ~f:(fun r -> r.enabled ()) with
  | [] -> llc
  | enabled ->
      let rec fixpoint round llc =
        let llc' =
          List.fold enabled ~init:llc ~f:(fun llc r -> r.apply ~is_alias_parent target llc)
        in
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
