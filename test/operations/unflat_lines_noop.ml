(** [Low_level.unflat_lines] drops every [Noop] wherever it sits in the list (gh-ocannl-2723).

    It used to match the singleton case before skipping a [Noop], so a leading or interior [Noop]
    was dropped while a trailing one survived as [Seq (a, Noop)]. Each row places [Noop]s among
    distinct comment statements and claims that the result, flattened back along [Seq], holds the
    non-[Noop] statements alone, in order -- or is the lone [Noop] when none remain. *)

open Base
module LL = Ir.Low_level
open Verdict.Claims

let lines_of (llc : LL.t) =
  String.concat ~sep:"; "
  @@ List.map (LL.flat_lines [ llc ]) ~f:(function LL.Noop -> "Noop" | Comment s -> s | _ -> "?")

let a = LL.Comment "a"
let b = LL.Comment "b"

let rows =
  [
    ("empty", [], "Noop");
    ("only Noop", [ LL.Noop ], "Noop");
    ("two Noops", [ LL.Noop; Noop ], "Noop");
    ("leading", [ LL.Noop; a ], "a");
    ("interior", [ a; LL.Noop; b ], "a; b");
    ("trailing", [ a; LL.Noop ], "a");
    ("trailing after two", [ a; b; LL.Noop ], "a; b");
    ("everywhere", [ LL.Noop; a; Noop; Noop; b; Noop ], "a; b");
  ]

let () =
  List.iter rows ~f:(fun (label, lines, _) ->
      Stdio.printf "%-20s -> %s\n" label (lines_of (LL.unflat_lines lines)));
  p_all "unflat_lines keeps exactly the non-Noop statements" rows ~f:(fun (_, lines, want) ->
      String.equal (lines_of (LL.unflat_lines lines)) want)
