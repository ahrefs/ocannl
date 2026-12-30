(** [Ll_test.optimize] refuses a [~locals] node that would not be sealed [Local]. The controls hold
    what it must still accept: the same two requests within the stack threshold, and a node of any
    size in [~locals] alone. *)

open Base
open Verdict.Claims
module L = Ll_test
module Tn = Ir.Tnode

let limit = 16384
let () = Utils.state_config ~key:"stack_threshold_in_bytes" ~data:(Int.to_string limit)

(* The single-precision cells that fill the threshold exactly. *)
let at_limit = limit / Ir.Ops.prec_in_bytes Ir.Ops.single
let node = L.node_factory ~first_id:3_166_000 ~dims:[| 1 |] ()

(* [scratch[i] = 1 + i; out[j] = scratch[j] * 2] *)
let program label n =
  let scratch = node ~dims:[| n |] (label ^ "_scratch")
  and out = node ~dims:[| n |] (label ^ "_out") in
  let i = L.sym () and j = L.sym () in
  let llc =
    L.seq
      (L.loop_n i n (L.set_at scratch (L.iter i) (L.tick i)))
      (L.loop_n j n (L.set_at out (L.iter j) (L.mul (L.get scratch [| L.iter j |]) (L.c 2.))))
  in
  (scratch, out, llc)

let sealed_local (o : Ir.Low_level.optimized) tn =
  Tn.equal_decision (Tn.Placements.seal_node o.optimize_ctx.placements tn) Tn.Local

let refusal f =
  match f () with
  | (_ : Ir.Low_level.optimized) -> None
  | exception Invalid_argument msg ->
      Stdio.eprintf "%s (not part of the golden)\n%!" msg;
      Some msg

let names msg parts =
  Option.exists msg ~f:(fun msg ->
      List.for_all parts ~f:(fun substring -> String.is_substring msg ~substring))

(* A case each, so that one unexpected refusal does not hide the others' claims. *)
let () =
  case "over" (fun () ->
      let scratch, out, llc = program "over" (at_limit + 1) in
      let msg =
        refusal (fun () ->
            L.optimize ~requests:(L.stored out) ~locals:[ scratch ] ~never_virtual:[ scratch ]
              ~name:"ltl_over" llc)
      in
      p "a node over the stack threshold that loses its Local proposal is refused"
        (Option.is_some msg);
      p "the refusal names the node, the routine and the placement"
        (names msg [ "over_scratch"; "ltl_over"; "On_device"; "not Local" ]);
      p "the refusal gives the reason, with the size and the threshold"
        (names msg
           [
             "~never_virtual replaced the Local proposal";
             Printf.sprintf "%d bytes" (Tn.size_in_bytes_peek scratch);
             Printf.sprintf "stack_threshold_in_bytes=%d" limit;
           ]));
  case "alone" (fun () ->
      let scratch, out, llc = program "alone" (at_limit + 1) in
      p "(control) in ~locals alone a node over the threshold is Local"
        (sealed_local
           (L.optimize ~requests:(L.stored out) ~locals:[ scratch ] ~name:"ltl_alone" llc)
           scratch));
  case "within" (fun () ->
      let scratch, out, llc = program "within" at_limit in
      p "(control) at the threshold both requests leave the node Local"
        (sealed_local
           (L.optimize ~requests:(L.stored out) ~locals:[ scratch ] ~never_virtual:[ scratch ]
              ~name:"ltl_within" llc)
           scratch));
  case "observed" (fun () ->
      let scratch, out, llc = program "observed" at_limit in
      let msg =
        refusal (fun () ->
            L.optimize
              ~requests:((scratch, Tn.Observe) :: L.stored out)
              ~locals:[ scratch ] ~never_virtual:[ scratch ] ~name:"ltl_observed" llc)
      in
      p "an observed node is refused at any size, for that reason"
        (names msg [ "observed_scratch"; "On_device"; "the node is observed" ]))
