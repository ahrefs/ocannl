(** Shared [ocamlc] snippet-compilation and diagnostic-matching helpers for interface compile
    controls (gh-ocannl-1506, gh-ocannl-2853, gh-ocannl-2876).

    Links no backend and no [compiler-libs]: callers that need in-file AST splicing supply their own
    [~write] callback to {!compile_file}. *)

type result = Unix.process_status * string

val compile_file :
  ?prefix:string ->
  ?suffix:string ->
  ?flags:string list ->
  ?hidden_dirs:string list ->
  compiler:string ->
  include_dirs:string list ->
  write:(string -> unit) ->
  unit ->
  result
(** Create a temporary source file with [prefix] and [suffix] (defaults ["compile_control"] and
    [".ml"]), populate it with [write], compile it with [compiler] (passing [-color never -w -a],
    [flags], [-I] for each [include_dirs], [-H] for each [hidden_dirs], and
    [-c -o <cmo> -impl <source>]), return [(status, combined_output)], and always remove the
    temporary source, [.cmo] and [.cmi] files. *)

val compile :
  ?prefix:string ->
  ?flags:string list ->
  compiler:string ->
  include_dirs:string list ->
  string ->
  result
(** Write an OCaml snippet to a temporary [.ml] file and compile it with {!compile_file}. *)

val contains_run : string -> string list -> bool
(** Whether the consecutive word sequence [run] appears in [text] after punctuation and quoting are
    dropped, so matching does not depend on how a compiler release quotes identifiers
    (gh-ocannl-1223). *)

val is_rejected : ?anywhere:bool -> expected:string list -> result -> bool
(** Whether compilation exited with status 2 and its output matched [expected]. By default
    [expected] must immediately follow [Error]; with [~anywhere:true], [Error] and [expected] may
    appear separately. *)

val assert_compiles : name:string -> result -> unit
(** Assert [result] exited 0 through [Verdict.p], echoing the compiler log to stderr on failure. *)

val assert_rejected : ?anywhere:bool -> name:string -> expected:string list -> result -> unit
(** Assert {!is_rejected} through [Verdict.p], echoing the compiler log to stderr on failure. *)
