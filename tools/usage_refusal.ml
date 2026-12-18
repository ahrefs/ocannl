(* Shared command-line argument refusal for OCaml tools whose callers branch on exit status. It
   exits 64 (EX_USAGE), never 2: OCaml exits 2 on an uncaught exception, so a driver such as
   benchmarks/gh1253_cells.sh or tools/typecheck-scan-cases.sh must tell arguments it passed wrongly
   from a run that crashed under valid ones. Stdlib-only so minimal-switch tools like
   scan_case_snippets keep their ppxlib-only dependency set. *)

let refuse message =
  Stdlib.prerr_endline message;
  Stdlib.exit 64
