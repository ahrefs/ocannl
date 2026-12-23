(* The recompute pricer is installed by the link: [Cost_model]'s module initializer registers it
   with [Low_level], and what brings [Cost_model] into a program is that the C renderer and the
   scheduler read its [fork_join_updates]. A move that cut that dependency would leave a program of
   hand-built IR pricing every recompute with the traced proxy, silently. So this program links
   [arrayjit.ir] alone and names [C_syntax], never [Cost_model]. *)

open Base
module LL = Ir.Low_level
module Tn = Ir.Tnode
open Ll_builders
open Verdict.Claims

let node = node_factory ~first_id:2666160 ~dims:[| 8 |] ()

let () =
  p "the C renderer is linked" (not (String.is_empty Ir.C_syntax.main_logic_marker));
  let x = node "x" and a = node "a" in
  let i = sym () in
  let cell = [| iter i |] in
  let producer = loop_n i 8 (set a cell (add (mul (get x cell) (c 2.)) (c 1.))) in
  let world _ = Ok (Tn.Placements.create (), [ (Some (Idx.Index_vec.of_array cell), producer) ]) in
  p "one read of a multiply-and-add producer is priced at its two operations"
    (Option.equal Int.equal (!LL.recompute_pricer ~static_indices:[] world a) (Some 2))
