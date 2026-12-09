(** Parse OCaml warning-8 (non-exhaustive match) diagnostics from a constructor-probe build log,
    deduplicate bytecode+native emissions, attribute each site to its enclosing OCaml definition via
    [Ppxlib.Parse.implementation], and diff base-versus-head reports.

    {1 Closed recognition boundary}

    {2 Diagnostic log grammar}
    - {b Refused (fail closed)}: any line containing ["...TRUNCATED BY DUNE..."] (Dune's ~100 KB
      per-action buffered output cap), any ANSI escape byte ([0x1b]), any line starting with
      ["Error:"] or ["Error ("], any ["Command exited with code N"] or ["tools/test-run.sh"] footer
      ["exit: N"] with [N <> 0], any ["Command got signal "] line, and any ["Warning 8"] line with
      no preceding parsed ["File \"...\""] location header.
    - {b Accepted location headers}: ["File \"<path>\", line <L>, characters <C1>-<C2>:"],
      ["File \"<path>\", lines <L1>-<L2>, characters <C1>-<C2>:"], and the same two forms without
      [", characters ..."].
    - {b Accepted contextual lines between header and warning}: source-excerpt lines
      (["<spaces><digits> | ..."]), caret/tilde underline lines, and exact ["..."] ellipsis lines.
      Any other non-blank line clears the pending location so a stale header cannot attach to a
      later warning.
    - {b Accepted warning lines}: ["Warning 8 [partial-match]:"] or ["Warning 8:"] followed by zero
      or more counterexample continuation lines (both OCaml 5.3 unindented and OCaml 5.4+ indented
      forms), stopping at a blank line, a ["(cd ..."] command line, a ["test-run:"] / ["EXECUTION "]
      harness line, an ["exit: "] footer, or the next ["File \"...\""] / ["Warning "] header. Other
      ["Warning <n>"] diagnostics clear the pending location and are ignored.
    - {b Deduplication}: exact [(file, start_line, end_line, start_char, end_char, example)] tuples
      are collapsed because [dune build @check] compiles libraries in both bytecode ([.cmo]) and
      native ([.cmx]).

    {2 Enclosing-definition attribution}
    - Parses [.ml] files with [Ppxlib.Parse.implementation] (no regex heuristics; parse errors fail
      closed).
    - {b Pushed scopes}: top-level and nested modules ([Pstr_module], [Pstr_recmodule],
      [Pexp_letmodule]), all top-level value bindings ([Pstr_value], including inside extension
      nodes such as [let%debug_sexp]), nested expression-level [let] bindings whose RHS is a
      function expression ([Pexp_function] after unwrapping constraints, coercions, newtypes, opens,
      local modules, single-eval extensions, and wrapping [let]s), and class/method bindings.
    - {b Deliberately excluded}: anonymous lambdas and non-function local value bindings are
      attributed to their nearest named enclosing definition; top-level expressions outside any
      [let] bind under ["<top-level>"]. *)

open Base

type site = {
  file : string;
  start_line : int;
  end_line : int;
  start_char : int option;
  end_char : int option;
  example : string;
}

type parsed_log = { raw_count : int; sites : site list }
type def_count = { file : string; enclosing_def : string; count : int; lines : int list }
type report = { raw_count : int; unique_count : int; filtered_out : int; by_def : def_count list }
type tsv_row = { file : string; enclosing_def : string; count : int }

val equal_tsv_row : tsv_row -> tsv_row -> bool

type diff_result = {
  base_total : int;
  head_total : int;
  removed : tsv_row list;
  added : tsv_row list;
  changed : (string * string * int * int) list;
  unchanged_defs : int;
  unchanged_sites : int;
}

val parse_log : string -> (parsed_log, string) Result.t
(** Parse a Dune/OCaml build log. Fails closed on Dune truncation, ANSI escapes, compiler errors,
    nonzero command exits, or a Warning 8 without a preceding location header. *)

val validate_ctor_name : string -> (unit, string) Result.t
(** Validate an OCaml constructor name (uppercase ASCII letter followed by ASCII letters, digits,
    underscores, or single quotes). *)

val filter_by_ctor : ctor:string -> site list -> (site list * int, string) Result.t
(** Keep only sites whose counterexample mentions [ctor] as a whole OCaml identifier. Returns
    [(kept, filtered_out_count)]. *)

val enclosing_defs_of_source :
  filename:string ->
  source:string ->
  positions:(int * int option) list ->
  ((int * int option * string) list, string) Result.t
(** Parse [source] with [Ppxlib.Parse.implementation] and return [(line, col_opt, enclosing_def)]
    for each requested [(line, start_char)] position. When [col_opt] is [Some col], containment uses
    exact [(line, column)] spans so same-line definitions are distinguished. *)

val build_report :
  ?ctor:string ->
  read_file:(string -> (string, string) Result.t) ->
  string ->
  (report, string) Result.t
(** Parse [log], optionally filter by [ctor], read each referenced source file via [read_file], and
    aggregate deduplicated Warning 8 sites by [(file, enclosing_def)]. *)

val render_human : report -> string

val render_tsv : ?allow_filtered:bool -> report -> (string, string) Result.t
(** Render [report] as sorted 3-column TSV ([file\tenclosing_def\tcount]). Fails closed when
    [report.filtered_out > 0] unless [~allow_filtered:true], so sites masked by a second probe
    constructor cannot vanish silently from a base-vs-head diff. *)

val parse_tsv : string -> (tsv_row list, string) Result.t
val diff_tsv : base:tsv_row list -> head:tsv_row list -> diff_result
val render_diff : diff_result -> string
