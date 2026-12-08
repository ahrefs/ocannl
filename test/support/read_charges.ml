(* The contributors of one evaluation, each load charged as itself: [Low_level.resolve_charge] of
   [Low_level.read_charge], every tied widest alternative. A [Where] charges its condition and its
   wider arm (both alternatives on a tie), or with [blends] the union of its arms when
   [Low_level.speculable_select] admits it. The library reads charges through
   [Low_level.resolve_alternatives_from] instead, so this composition lives here (audit LL-33, row
   B8 of ahrefs/ocannl#2666). *)

open Base
module LL = Ir.Low_level
module Tn = Ir.Tnode

let evaluation_reads ~blends ~(self : Tn.t) (llsc : LL.scalar_t) : Set.M(Tn).t list =
  LL.resolve_charge ~blends ~expand:Set.add (LL.read_charge ~self llsc)

(* [evaluation_reads] of a statement: the contributors of one replay of [code], a stored computation
   of [self]. *)
let evaluation_reads_of_proc ~blends ~(self : Tn.t) (code : LL.t) : Set.M(Tn).t list =
  LL.resolve_charge ~blends ~expand:Set.add (LL.read_charge_of_proc ~self code)
