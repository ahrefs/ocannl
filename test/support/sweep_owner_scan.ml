(** The reader behind [test/operations/sweep_owner_scan] (gh-ocannl-926): every [`Outside_sweep]
    skip names the matrix that owns its execution ({!Verdict.sweep_owner}), and that matrix still
    exists.

    An [`Outside_sweep] skip leaves both sweep intersections, so a claim recorded that way is
    covered only by whatever runs it elsewhere. Before the owner was an argument, that relationship
    lived in comments: deleting the compiler-trace CI step would have left [cc_backend_trace_name]'s
    level-3 claim excluded from the backend and the environment dimension alike, with nothing
    turning red.

    {1 What it reads}

    - {b The corpus}: every [.ml] file of the source tree whose text spells [Outside_sweep], parsed
      with ppxlib. A use is an EXPRESSION [`Outside_sweep <arg>] (a pattern or a type is not a use).
      Its argument must be a literal owner: a constructor whose last path component is [Ci_step],
      [Ci_job] or [Plain_run] (the type checker has already made it {!Verdict.sweep_owner}'s)
      applied to a record of string constants, every field of the constructor present. Anything else
      -- a variable, a function call, a computed string, the tag with no argument -- is refused. A
      file in {!exemptions} spells fixture owners, not the tree's: its uses are neither required to
      be literal nor resolved, and an exemption whose file has no use is refused as stale.
    - {b An owner's alias} must lie in the use's own directory (only a stanza there can compile the
      source) and be defined by exactly one stanza of that directory's [dune] file: a
      [(test)]/[(tests)] stanza through its per-test alias [runtest-<name>], or a [(rule)] through
      its [(alias …)]/[(aliases …)]. That stanza must RUN the use's source.
    - {b Running the source} means a command in command position ([Dune_stanza_scan.commands_in]): a
      test stanza compiling it (its [(modules …)] list the file's module, or a [(select …)] names
      the file as an arm) runs itself, through its default action or its own [(run %{test} …)]; any
      stanza's [(run %{dep:X.exe} …)] or [(run %{exe:X.exe} …)] runs [X] when [X] is an executable
      or test stanza of the file compiling it. A golden-diff rule whose action contains [(diff A B)]
      / [(diff? A B)] / [(cmp A B)] (outside [chdir]) is followed to any [(rule)] stanza of the same
      [dune] file whose [(target …)]/[(targets …)] produces [A] or [B]. A module a rule of the file
      copies the source into ([(copy# F X.ml)], [(copy F X.ml)]) is the same source. A stanza that
      only names an executable -- copies it, depends on it -- runs nothing.
    - {b A [Ci_step] owner}: [.github/workflows/<workflow>] holds exactly one list item whose
      [name:] (on the item's dash line or at the item's own key indentation, quotes stripped) is the
      step, and one of that item's lines, a trailing YAML or shell comment cut off, spells
      [dune build] and after it [@<alias>] followed by a character that cannot continue an alias;
      and the item's own [env:] block sets one of the [(env_var …)] dependencies the owning stanza
      (or a followed golden-diff target rule) declares -- the gate that makes the step's run differ
      from the sweep's. A stanza declaring none is refused: nothing the scan reads would tell the
      two runs apart.
    - {b A [Ci_job] owner}: [target] is a bare directory-recursive alias name (no [/] or leading
      [@]) that reaches the owning stanza in its [dune] file (through
      [Dune_stanza_scan.aliases_reached_from], covering both [(test)]'s implicit [runtest] and
      explicit [(alias (name <target>) (deps (alias …)))] aggregation);
      [.github/workflows/<workflow>] holds exactly one job keyed [job] under top-level [jobs:]; that
      job runs on [os] (either literal [runs-on: <os>], or [runs-on: ${{ matrix.os }}] with [os]
      declared in [strategy.matrix.os] as a list item, quoted string, or flow-sequence element); and
      at least one step of that job whose [if:] does not exclude [os] (via case-insensitive
      [runner.os] or [matrix.os] equality/inequality checks), whose effective [working-directory:]
      (single-line step value, falling back to block-mapping job or workflow
      [defaults.run.working-directory], refusing block scalars and opaque/flow [defaults:] blocks,
      defaulting to repository root) is repository root or a path-segment ancestor/equal of the
      owning stanza's directory, whose effective [shell:] (single-line step value, falling back to
      block-mapping job or workflow [defaults.run.shell], defaulting to PowerShell on Windows and
      POSIX shell otherwise) is one of [pwsh], [powershell], [bash], or [sh] (block scalars and
      unrecognized shells are refused), and whose uncommented [run:] line spells [dune build]
      followed by either an exact single-[@] [@<target>] (quoted on PowerShell, where bare [@word]
      splats) or a reference ([$env:VAR] on PowerShell, with [VAR] case-insensitive on Windows and
      case-sensitive on Linux/macOS, or [$VAR]/[${VAR}] case-sensitively on [bash]/[sh]) to an
      effective [env:] variable (step [env:] shadowing job [env:], case-insensitively on Windows)
      whose uncommented value is either a literal without [${{] or a standalone
      [${{ matrix.suite == '<S>' && '<then>' || '<else>' }}] expression (other [${{ ... }}]
      expressions are refused) yielding exact single-[@] [@<target>] at an alias boundary for a
      suite reachable on that step.
    - {b A [Plain_run] owner}: none of the owning stanza's runs of the source passes the atom
      [forcing], and some stanza of the same [dune] file runs the source with it -- the forced run
      whose skips the owner answers for.

    {1 What it deliberately does not read}

    - Whether a workflow step or job runs at all: workflow triggers, job-level [if:], [Ci_step] step
      [if:], Dune [(enabled_if …)], [strategy.matrix.include] combinations, and general GitHub
      Actions conditional/matrix expressions beyond direct [runner.os]/[matrix.os]/[matrix.suite]
      comparisons and single-ternary [matrix.suite] [env:] values are not evaluated
      ([test/operations/ci_matrix.sh] evaluates [ci.yml]'s full schedule/dispatch matrix
      expressions). A [dune build @<alias>] or [dune build @<target>] inside an [echo] or a quoted
      string in a [run:] block reads as a build. For [Ci_step], the gate's VALUE is not read (that
      it opens the gate is the test's), nor a job- or workflow-level [env:], nor a variable set
      inside the [run:] script: a gate set those ways is refused, the loud direction. A build
      spelled any other way -- through [tools/test-run.sh], or with the alias on a continuation line
      -- is refused, the loud direction.
    - Whether the owning run evaluates the same CLAIMS: the claim identity differs between the two
      runs anyway (a forced copy has its own executable name), and labels are the test's to keep
      equal. The scan pins that the owner exists and compiles the same source, not what it prints.
    - Owners spelled outside the source tree's [.ml] files, and [`Outside_sweep] reached through a
      ppx or a functor: none exists, and the tag must be spelled for the type to be inhabited. *)

open Base
open Ppxlib

(** Files whose owners are fixtures rather than the tree's, each with the reason. *)
let exemptions =
  [
    ( "test/operations/verdict_skip_probe.ml",
      "replays fixture records for sweep_harness.sh: its owners are the fixture's, read back \
       through Verdict.sweep_owner_of_field, not the tree's" );
    ( "test/operations/verdict_quantified.ml",
      "its children hand Verdict owners the record grammar cannot carry, to pin that the skip \
       fails the run and writes no record" );
  ]

let tag = "Outside_sweep"

type use = { file : string; line : int; owner : (Verdict.sweep_owner, string) Result.t }

let parse ~file source =
  let lexbuf = Lexing.from_string source in
  Lexing.set_filename lexbuf file;
  Parse.implementation lexbuf

let last_component (lid : longident) =
  match lid with Lident name | Ldot (_, name) -> Some name | Lapply _ -> None

let string_constant (e : expression) =
  match e.pexp_desc with Pexp_constant (Pconst_string (s, _, _)) -> Some s | _ -> None

(* The literal owner [arg] spells, or why it is not one. *)
let literal_owner (arg : expression option) : (Verdict.sweep_owner, string) Result.t =
  match arg with
  | None -> Error "carries no owner"
  | Some { pexp_desc = Pexp_construct ({ txt; _ }, payload); _ } -> (
      let fields =
        match payload with
        | Some { pexp_desc = Pexp_record (fields, None); _ } ->
            Some
              (List.map fields ~f:(fun ({ txt; _ }, value) ->
                   (last_component txt, string_constant value)))
        | _ -> None
      in
      let get fields name =
        match
          List.filter fields ~f:(fun (field, _) -> Option.equal String.equal field (Some name))
        with
        | [ (_, Some value) ] -> Ok value
        | [ (_, None) ] -> Error (Printf.sprintf "field %s is not a string literal" name)
        | _ -> Error (Printf.sprintf "field %s is not given exactly once" name)
      in
      match (last_component txt, fields) with
      | Some "Ci_step", Some fields -> (
          match (get fields "workflow", get fields "step", get fields "alias") with
          | Ok workflow, Ok step, Ok alias -> Ok (Verdict.Ci_step { workflow; step; alias })
          | Error e, _, _ | _, Error e, _ | _, _, Error e -> Error ("its Ci_step " ^ e))
      | Some "Ci_job", Some fields -> (
          match
            ( get fields "workflow",
              get fields "job",
              get fields "os",
              get fields "target",
              get fields "alias" )
          with
          | Ok workflow, Ok job, Ok os, Ok target, Ok alias ->
              Ok (Verdict.Ci_job { workflow; job; os; target; alias })
          | Error e, _, _, _, _
          | _, Error e, _, _, _
          | _, _, Error e, _, _
          | _, _, _, Error e, _
          | _, _, _, _, Error e ->
              Error ("its Ci_job " ^ e))
      | Some "Plain_run", Some fields -> (
          match (get fields "alias", get fields "forcing") with
          | Ok alias, Ok forcing -> Ok (Verdict.Plain_run { alias; forcing })
          | Error e, _ | _, Error e -> Error ("its Plain_run " ^ e))
      | _ -> Error "carries an owner that is not a literal Ci_step, Ci_job or Plain_run record")
  | Some _ -> Error "carries an owner that is not a literal Ci_step, Ci_job or Plain_run record"

(** Every expression [`Outside_sweep …] of one source. Raises on a source that does not parse. *)
let uses ~file source =
  if not (String.is_substring source ~substring:tag) then []
  else
    let found = ref [] in
    let iter =
      object
        inherit Ast_traverse.iter as super

        method! expression e =
          (match e.pexp_desc with
          | Pexp_variant (label, arg) when String.equal label tag ->
              found :=
                { file; line = e.pexp_loc.loc_start.pos_lnum; owner = literal_owner arg } :: !found
          | _ -> ());
          super#expression e
      end
    in
    iter#structure (parse ~file source);
    List.rev !found

(* ---- Resolution against the dune file ---- *)

module Stanza = Dune_stanza_scan

let stanza_kind = function Sexp.List (Sexp.Atom kind :: _) -> Some kind | _ -> None

(* [file] (a basename) and every module a rule of [stanzas] copies it into ([(copy# F X.ml)], [(copy
   F X.ml)]): the forced missing-toolkit arm runs such a copy. *)
let copies_of stanzas ~file =
  file
  :: List.concat_map stanzas ~f:(fun stanza ->
      match (stanza_kind stanza, Stanza.field stanza "action") with
      | ( Some "rule",
          Some [ Sexp.List [ Sexp.Atom ("copy#" | "copy"); Sexp.Atom src; Sexp.Atom dst ] ] )
        when String.equal src file ->
          [ dst ]
      | _ -> [])

(* Whether [stanza] compiles one of [sources] (basenames): its modules list one's module, or a
   select of its libraries names one as an arm. *)
let compiles stanza ~sources =
  let modules = List.map sources ~f:(String.chop_suffix_if_exists ~suffix:".ml") in
  let listed =
    match Stanza.field stanza "modules" with
    | Some args ->
        List.exists args ~f:(function
          | Sexp.Atom m -> List.mem modules (String.uncapitalize m) ~equal:String.equal
          | Sexp.List _ -> false)
    | None -> false
  in
  listed
  || List.exists (Stanza.select_arms stanza) ~f:(fun (_, arm) ->
      List.mem sources arm ~equal:String.equal)

let builds_executables stanza =
  match stanza_kind stanza with
  | Some ("executable" | "executables" | "test" | "tests") -> true
  | _ -> false

(* The executable a command names in command position: [%{dep:X.exe}] or [%{exe:X.exe}] as the whole
   atom. *)
let command_executable cmd =
  match Stanza.pieces cmd with
  | [ Stanza.Pform pform ] -> (
      match String.lsplit2 pform ~on:':' with
      | Some (("dep" | "exe"), path) when String.is_suffix path ~suffix:".exe" ->
          Some (String.chop_suffix_exn path ~suffix:".exe")
      | _ -> None)
  | _ -> None

let targets_of stanza =
  match stanza_kind stanza with
  | Some "rule" -> (
      (match Stanza.field stanza "target" with Some [ Sexp.Atom t ] -> [ t ] | _ -> [])
      @
      match Stanza.field stanza "targets" with
      | Some args ->
          List.filter_map args ~f:(function Sexp.Atom t -> Some t | Sexp.List _ -> None)
      | None -> [])
  | _ -> []

(* Files named by [(diff A B)] / [(diff? A B)] / [(cmp A B)] inside action combinators (outside
   [chdir], where a filename belongs to another directory). *)
let rec diff_files_in = function
  | Sexp.List [ Sexp.Atom ("diff" | "diff?" | "cmp"); Sexp.Atom a; Sexp.Atom b ] -> [ a; b ]
  | Sexp.List (Sexp.Atom ("progn" | "concurrent" | "or" | "and" | "not") :: rest) ->
      List.concat_map rest ~f:diff_files_in
  | Sexp.List (Sexp.Atom ("no-infer" | "ignore-stdout" | "ignore-stderr" | "ignore-outputs") :: rest)
    ->
      List.concat_map rest ~f:diff_files_in
  | Sexp.List
      (Sexp.Atom
         ( "with-stdout-to" | "with-stderr-to" | "with-outputs-to" | "with-stdin-from"
         | "with-accepted-exit-codes" )
      :: _ :: rest) ->
      List.concat_map rest ~f:diff_files_in
  | Sexp.List (Sexp.Atom "setenv" :: _ :: _ :: rest) -> List.concat_map rest ~f:diff_files_in
  | Sexp.List (Sexp.Atom ("pipe-stdout" | "pipe-stderr" | "pipe-outputs") :: rest) ->
      List.concat_map rest ~f:diff_files_in
  | Sexp.Atom _ | Sexp.List _ -> []

(* [stanza] and any [(rule (target …))] stanzas of [stanzas] that produce files diffed by it
   (transitively, cycle-safe). *)
let diff_produced_stanzas stanzas stanza =
  let rec visit visited acc = function
    | [] -> List.rev acc
    | current :: queue ->
        let files =
          Option.value (Stanza.field current "action") ~default:[]
          |> List.concat_map ~f:diff_files_in
        in
        let visited, next =
          List.fold files ~init:(visited, []) ~f:(fun (visited, next) file ->
              if Set.mem visited file then (visited, next)
              else
                let visited = Set.add visited file in
                let producers =
                  List.filter stanzas ~f:(fun other ->
                      List.mem (targets_of other) file ~equal:String.equal)
                in
                (visited, producers @ next))
        in
        visit visited (current :: acc) (queue @ next)
  in
  visit (Set.empty (module String)) [] [ stanza ]

(* The argument lists with which [stanza] RUNS an executable compiling one of [sources]: a test
   stanza compiling them runs itself, through its default action (no arguments) or each [(run
   %{test} …)] of its own; any stanza's [(run %{dep:X.exe} …)] or [(run %{exe:X.exe} …)] in command
   position runs [X] when [X] is an executable or test stanza of [stanzas] compiling them. A
   golden-diff rule's [(diff … <actual>)] follows through to the [(rule (target <actual>) …)]
   producing it. A rule that only names the executable -- copies it, depends on it -- runs
   nothing. *)
let direct_runs_of stanzas stanza ~sources =
  let action = Stanza.field stanza "action" in
  let programs =
    List.concat_map (Option.value action ~default:[]) ~f:(fun sexp -> Stanza.commands_in sexp)
    |> List.filter_map ~f:(function
      | _, _, Stanza.Program (cmd, args) -> Some (cmd, args)
      | _ -> None)
  in
  let self =
    (match stanza_kind stanza with Some ("test" | "tests") -> true | _ -> false)
    && compiles stanza ~sources
  in
  let compiled_executable exe =
    List.exists stanzas ~f:(fun other ->
        builds_executables other
        && List.mem (Stanza.names_of other) exe ~equal:String.equal
        && compiles other ~sources)
  in
  (if self && Option.is_none action then [ [] ] else [])
  @ List.filter_map programs ~f:(fun (cmd, args) ->
      if self && String.equal cmd "%{test}" then Some args
      else
        match command_executable cmd with
        | Some exe when compiled_executable exe -> Some args
        | _ -> None)

let runs_of stanzas stanza ~sources =
  List.concat_map (diff_produced_stanzas stanzas stanza) ~f:(direct_runs_of stanzas ~sources)

let defines_alias stanza alias =
  match stanza_kind stanza with
  | Some ("test" | "tests") ->
      List.exists (Stanza.names_of stanza) ~f:(fun name -> String.equal ("runtest-" ^ name) alias)
  | Some "rule" -> List.mem (Stanza.aliases_of stanza) alias ~equal:String.equal
  | _ -> false

type owning = {
  stanzas : Sexp.t list;  (** the use's directory's dune file *)
  stanza : Sexp.t;  (** the stanza defining the owner's alias *)
  sources : string list;  (** the skipping source and the copies made of it *)
  runs : string list list;  (** the argument lists the owning stanza runs the source with *)
  env_vars : string list;  (** the [(env_var …)] dependencies the owning stanza declares *)
}

(* The variables a stanza's [(deps …)] declares through [(env_var NAME)]. *)
let env_vars_of stanza =
  Option.value (Stanza.field stanza "deps") ~default:[]
  |> List.filter_map ~f:(function
    | Sexp.List [ Sexp.Atom "env_var"; Sexp.Atom name ] -> Some name
    | _ -> None)

(** The stanza owning [alias] for the use at [file], when it runs [file]. *)
let owning_stanza ~read ~file alias_path =
  let dir = Stdlib.Filename.dirname file and base = Stdlib.Filename.basename file in
  let alias_dir = Stdlib.Filename.dirname alias_path
  and alias = Stdlib.Filename.basename alias_path in
  let dune = dir ^ "/dune" in
  if not (String.equal alias_dir dir) then
    Error
      (Printf.sprintf
         "owner alias @%s lies outside %s, the directory of the skipping source, where no stanza \
          can compile it"
         alias_path dir)
  else
    match read dune with
    | None -> Error (Printf.sprintf "%s is not among the files read" dune)
    | Some content -> (
        let stanzas = Stanza.stanzas content in
        let sources = copies_of stanzas ~file:base in
        match List.filter stanzas ~f:(fun stanza -> defines_alias stanza alias) with
        | [] -> Error (Printf.sprintf "no stanza of %s defines @%s" dune alias_path)
        | _ :: _ :: _ as several ->
            Error
              (Printf.sprintf "%d stanzas of %s define @%s; the owner names one run"
                 (List.length several) dune alias_path)
        | [ stanza ] -> (
            let followed = diff_produced_stanzas stanzas stanza in
            match List.concat_map followed ~f:(direct_runs_of stanzas ~sources) with
            | [] ->
                Error
                  (Printf.sprintf
                     "the stanza of %s defining @%s does not run an executable compiling %s" dune
                     alias_path base)
            | runs ->
                let env_vars =
                  List.concat_map followed ~f:env_vars_of
                  |> List.dedup_and_sort ~compare:String.compare
                in
                Ok { stanzas; stanza; sources; runs; env_vars }))

(* ---- Resolution against the workflow ---- *)

let indentation line = String.length line - String.length (String.lstrip line)

let unquote value =
  let value = String.strip value in
  let n = String.length value in
  if
    n >= 2
    && Char.equal value.[0] value.[n - 1]
    && (Char.equal value.[0] '"' || Char.equal value.[0] '\'')
  then String.sub value ~pos:1 ~len:(n - 2)
  else value

let is_comment line = String.is_prefix (String.lstrip line) ~prefix:"#"

(* [line] without a trailing comment: YAML's and the shell's alike start at a [#] after whitespace.
   A [#] inside a quoted string is cut too, which can only hide a mention -- the refusing
   direction. *)
let uncommented line =
  if is_comment line then ""
  else
    match String.substr_index line ~pattern:" #" with
    | Some at -> String.prefix line at
    | None -> line

(* Every YAML list item of [lines] as its (start line, lines): the dash line and the lines indented
   past the dash, blank ones included. *)
let list_items lines =
  let lines = Array.of_list lines in
  let n = Array.length lines in
  List.filter_map (List.range 0 n) ~f:(fun i ->
      let line = lines.(i) in
      if String.is_prefix (String.lstrip line) ~prefix:"- " && not (is_comment line) then (
        let dash = indentation line in
        let j = ref (i + 1) in
        while
          !j < n && (String.is_empty (String.strip lines.(!j)) || indentation lines.(!j) > dash)
        do
          Int.incr j
        done;
        Some (i + 1, dash, Array.to_list (Array.sub lines ~pos:i ~len:(!j - i))))
      else None)

let item_name ~dash item =
  let key_column = dash + 2 in
  List.find_mapi item ~f:(fun k line ->
      let text =
        if k = 0 then String.drop_prefix line (dash + 2)
        else if indentation line = key_column then String.lstrip line
        else ""
      in
      Option.map (String.chop_prefix text ~prefix:"name:") ~f:unquote)

let alias_char c = Char.is_alphanum c || List.mem [ '_'; '-'; '.'; '/' ] c ~equal:Char.equal

let has_alias_token text alias =
  let pattern = "@" ^ alias in
  let n = String.length text and plen = String.length pattern in
  List.exists (String.substr_index_all text ~may_overlap:false ~pattern) ~f:(fun at ->
      let before_ok =
        at = 0 || ((not (alias_char text.[at - 1])) && not (Char.equal text.[at - 1] '@'))
      in
      let after = at + plen in
      let after_ok = after >= n || not (alias_char text.[after]) in
      before_ok && after_ok)

(* Whether [line] builds [@alias]: the exact single-[@] token, bounded by characters that cannot
   continue an alias, is preceded on the same line by a [dune build] invocation. When
   [require_quoted] is true (PowerShell on Windows, where bare [@word] splats), the token must be
   wrapped in matching quotes. *)
let builds_alias ?(require_quoted = false) line alias =
  let pattern = "@" ^ alias in
  let n = String.length line and plen = String.length pattern in
  match String.substr_index line ~pattern:"dune build" with
  | None -> false
  | Some build ->
      List.exists (String.substr_index_all line ~may_overlap:false ~pattern) ~f:(fun at ->
          let before_ok =
            at = 0 || ((not (alias_char line.[at - 1])) && not (Char.equal line.[at - 1] '@'))
          in
          let after = at + plen in
          let after_ok = after >= n || not (alias_char line.[after]) in
          let quote_ok =
            (not require_quoted)
            || at > 0 && after < n
               && Char.equal line.[at - 1] line.[after]
               && (Char.equal line.[at - 1] '"' || Char.equal line.[at - 1] '\'')
          in
          at > build && before_ok && after_ok && quote_ok)

(* The variables an item's own [env:] block sets: the key lines indented past the item's [env:] key,
   which sits at the item's key column. *)
let item_env ~dash item =
  let key_column = dash + 2 in
  let rec collect inside = function
    | [] -> []
    | line :: rest ->
        let text = String.lstrip line in
        let column = indentation line in
        if String.is_empty (String.strip line) || is_comment line then collect inside rest
        else if column = key_column || (column = dash && String.is_prefix text ~prefix:"- ") then
          let key = if column = dash then String.drop_prefix text 2 else text in
          collect (String.equal (String.strip key) "env:") rest
        else if inside && column > key_column then
          match String.lsplit2 text ~on:':' with
          | Some (name, _) -> String.strip name :: collect inside rest
          | None -> collect inside rest
        else collect inside rest
  in
  collect false item

let ci_step_builds ~read ~workflow ~step ~alias ~env_vars =
  let path = ".github/workflows/" ^ workflow in
  if String.mem workflow '/' then
    Error (Printf.sprintf "workflow %S is not a file directly under .github/workflows" workflow)
  else
    match read path with
    | None -> Error (Printf.sprintf "%s is not among the files read" path)
    | Some content -> (
        let items =
          List.filter
            (list_items (String.split_lines content))
            ~f:(fun (_, dash, item) -> Option.equal String.equal (item_name ~dash item) (Some step))
        in
        match items with
        | [] -> Error (Printf.sprintf "%s has no step named %S" path step)
        | _ :: _ :: _ -> Error (Printf.sprintf "%s has several steps named %S" path step)
        | [ (start, dash, item) ] -> (
            let set = item_env ~dash item in
            let gates = List.filter env_vars ~f:(List.mem set ~equal:String.equal) in
            if not (List.exists item ~f:(fun line -> builds_alias (uncommented line) alias)) then
              Error
                (Printf.sprintf "step %S of %s (line %d) no longer builds @%s" step path start alias)
            else
              match (env_vars, gates) with
              | [], _ ->
                  Error
                    (Printf.sprintf
                       "the stanza of @%s declares no (env_var ...) dependency, so no setting of \
                        step %S of %s tells its run from the sweep's"
                       alias step path)
              | _, [] ->
                  Error
                    (Printf.sprintf
                       "step %S of %s (line %d) builds @%s but its env: sets none of %s, the \
                        variables the alias's stanza declares, so it runs what the sweep runs"
                       step path start alias
                       (String.concat ~sep:", " env_vars))
              | _, gates ->
                  Ok
                    (Printf.sprintf "step %S of %s builds @%s with %s set" step path alias
                       (String.concat ~sep:", " gates))))

let is_blank_or_comment line = String.is_empty (String.strip line) || is_comment line

let is_yaml_list_line line =
  let stripped = String.lstrip line in
  String.is_prefix stripped ~prefix:"- " || String.equal (String.strip stripped) "-"

(* Split a YAML mapping block (lines paired with 1-based line numbers) into entries [(line_no, key,
   inline_value, body_lines)]. A sequence item at [key_col] stays attached to the preceding key,
   matching YAML's sequence-under-mapping indentation. *)
let yaml_mapping numbered_lines =
  let rec drop_leading = function
    | (_, line) :: rest when is_blank_or_comment line -> drop_leading rest
    | rest -> rest
  in
  match drop_leading numbered_lines with
  | [] -> []
  | (_, first) :: _ as lines ->
      if is_yaml_list_line first then []
      else
        let key_col = indentation first in
        let finish acc current =
          match current with
          | None -> acc
          | Some (lno, key, inline, body) -> (lno, key, inline, List.rev body) :: acc
        in
        let rec go acc current = function
          | [] -> List.rev (finish acc current)
          | (lno, line) :: rest ->
              if is_blank_or_comment line then
                let current =
                  Option.map current ~f:(fun (kl, k, iv, body) -> (kl, k, iv, (lno, line) :: body))
                in
                go acc current rest
              else
                let col = indentation line in
                if col < key_col then List.rev (finish acc current)
                else if col = key_col && not (is_yaml_list_line line) then
                  let text = uncommented (String.lstrip line) in
                  match String.lsplit2 text ~on:':' with
                  | Some (raw_key, inline) ->
                      let key = unquote (String.strip raw_key) in
                      let acc = finish acc current in
                      go acc (Some (lno, key, String.strip inline, [])) rest
                  | None ->
                      let acc = finish acc current in
                      go acc None rest
                else
                  let current =
                    Option.map current ~f:(fun (kl, k, iv, body) ->
                        (kl, k, iv, (lno, line) :: body))
                  in
                  go acc current rest
        in
        go [] None lines

let step_mapping ~dash item =
  match item with
  | [] -> []
  | first :: rest ->
      let key_col = dash + 2 in
      let first_line = String.make key_col ' ' ^ String.drop_prefix first key_col in
      let numbered = List.mapi (first_line :: rest) ~f:(fun idx line -> (idx + 1, line)) in
      yaml_mapping numbered

let find_entry entries key = List.find entries ~f:(fun (_, k, _, _) -> String.equal k key)

let is_matrix_os_ref value =
  let stripped = String.strip value in
  match String.chop_prefix stripped ~prefix:"${{" with
  | None -> false
  | Some rest -> (
      match String.chop_suffix rest ~suffix:"}}" with
      | None -> false
      | Some inner -> String.equal (String.strip inner) "matrix.os")

(* Whether a YAML flow sequence (e.g. [[ubuntu-latest, windows-latest]]) contains [os] as an
   item. *)
let flow_sequence_has ~os line =
  let rec search pos =
    match String.substr_index ~pos line ~pattern:"[" with
    | None -> false
    | Some open_i -> (
        match String.substr_index ~pos:(open_i + 1) line ~pattern:"]" with
        | None -> false
        | Some close_i ->
            let items =
              String.sub line ~pos:(open_i + 1) ~len:(close_i - open_i - 1)
              |> String.split ~on:','
              |> List.map ~f:(fun item -> unquote (String.strip item))
            in
            List.mem items os ~equal:String.equal || search (close_i + 1))
  in
  search 0

let matrix_os_declares ~os ~inline ~body =
  let lines = uncommented inline :: List.map body ~f:(fun (_, l) -> uncommented l) in
  let dq = Printf.sprintf "\"%s\"" os and sq = Printf.sprintf "'%s'" os in
  List.exists lines ~f:(fun line ->
      let stripped = String.strip line in
      (match String.chop_prefix stripped ~prefix:"- " with
        | Some item -> String.equal (unquote (String.strip item)) os
        | None -> false)
      || String.is_substring line ~substring:dq
      || String.is_substring line ~substring:sq
      || flow_sequence_has ~os line)

let runner_os_of os =
  if String.is_prefix os ~prefix:"windows" then Some "Windows"
  else if String.is_prefix os ~prefix:"macos" then Some "macOS"
  else if String.is_prefix os ~prefix:"ubuntu" then Some "Linux"
  else None

let ident_char c = Char.is_alphanum c || Char.equal c '_'

(* Parse direct comparisons [<expr> == 'val'] / [<expr> != 'val'] (single or double quotes) from an
   [if:] expression. *)
let os_comparisons ~expr text =
  let n = String.length text and elen = String.length expr in
  let skip_spaces i =
    let j = ref i in
    while !j < n && Char.is_whitespace text.[!j] do
      Int.incr j
    done;
    !j
  in
  List.filter_map (String.substr_index_all text ~may_overlap:false ~pattern:expr) ~f:(fun at ->
      let before_ok = at = 0 || not (ident_char text.[at - 1] || Char.equal text.[at - 1] '.') in
      if not before_ok then None
      else
        let op_pos = skip_spaces (at + elen) in
        let op =
          if op_pos + 2 <= n then
            match String.sub text ~pos:op_pos ~len:2 with
            | ("==" | "!=") as op -> Some op
            | _ -> None
          else None
        in
        match op with
        | None -> None
        | Some op -> (
            let qpos = skip_spaces (op_pos + 2) in
            if qpos >= n then None
            else
              let q = text.[qpos] in
              if not (Char.equal q '\'' || Char.equal q '"') then None
              else
                match String.index_from text (qpos + 1) q with
                | None -> None
                | Some end_q -> Some (op, String.sub text ~pos:(qpos + 1) ~len:(end_q - qpos - 1))))

let step_eligible_for_os ~os if_text =
  let excludes ~expected cmps =
    List.exists cmps ~f:(fun (op, rhs) ->
        String.equal op "!=" && String.Caseless.equal rhs expected)
    || List.exists cmps ~f:(fun (op, rhs) ->
           String.equal op "==" && not (String.Caseless.equal rhs expected))
       && not
            (List.exists cmps ~f:(fun (op, rhs) ->
                 String.equal op "==" && String.Caseless.equal rhs expected))
  in
  let runner_excluded =
    match runner_os_of os with
    | None -> false
    | Some runner_os -> excludes ~expected:runner_os (os_comparisons ~expr:"runner.os" if_text)
  in
  let matrix_excluded = excludes ~expected:os (os_comparisons ~expr:"matrix.os" if_text) in
  not (runner_excluded || matrix_excluded)

let suite_eligible ~suite cmps =
  (not
     (List.exists cmps ~f:(fun (op, rhs) -> String.equal op "!=" && String.Caseless.equal rhs suite)))
  && ((not (List.exists cmps ~f:(fun (op, _) -> String.equal op "==")))
     || List.exists cmps ~f:(fun (op, rhs) ->
         String.equal op "==" && String.Caseless.equal rhs suite))

(* Parse [strategy.matrix.suite] values when declared as a YAML list or flow sequence. *)
let matrix_suite_values ~inline ~body =
  let lines = uncommented inline :: List.map body ~f:(fun (_, l) -> uncommented l) in
  List.concat_map lines ~f:(fun line ->
      let stripped = String.strip line in
      match String.chop_prefix stripped ~prefix:"- " with
      | Some item -> [ unquote (String.strip item) ]
      | None -> (
          match
            (String.substr_index stripped ~pattern:"[", String.substr_index stripped ~pattern:"]")
          with
          | Some open_i, Some close_i when close_i > open_i ->
              String.sub stripped ~pos:(open_i + 1) ~len:(close_i - open_i - 1)
              |> String.split ~on:','
              |> List.map ~f:(fun item -> unquote (String.strip item))
              |> List.filter ~f:(Fn.non String.is_empty)
          | _ -> []))

(* Parse a standalone [${{ matrix.suite == '<S>' && '<then>' || '<else>' }}] expression in an [env:]
   value. Returns [Some (suite_name, then_val, else_val)] only when the whole value is that single
   ternary; any other [${{ ... }}] expression returns [None] and is refused below. *)
let parse_suite_ternary text =
  let stripped = unquote (String.strip text) in
  match (String.chop_prefix stripped ~prefix:"${{", String.chop_suffix stripped ~suffix:"}}") with
  | Some rest, Some _ ->
      let inner = String.sub rest ~pos:0 ~len:(String.length rest - 2) in
      let n = String.length inner in
      let skip_spaces i =
        let j = ref i in
        while !j < n && Char.is_whitespace inner.[!j] do
          Int.incr j
        done;
        !j
      in
      let read_quoted i =
        let i = skip_spaces i in
        if i >= n then None
        else
          let q = inner.[i] in
          if not (Char.equal q '\'' || Char.equal q '"') then None
          else
            match String.index_from inner (i + 1) q with
            | None -> None
            | Some end_q -> Some (String.sub inner ~pos:(i + 1) ~len:(end_q - i - 1), end_q + 1)
      in
      let expect_token i tok =
        let i = skip_spaces i in
        let tlen = String.length tok in
        if i + tlen <= n && String.equal (String.sub inner ~pos:i ~len:tlen) tok then Some (i + tlen)
        else None
      in
      Option.bind (expect_token 0 "matrix.suite") ~f:(fun p0 ->
          Option.bind (expect_token p0 "==") ~f:(fun p1 ->
              Option.bind (read_quoted p1) ~f:(fun (suite_name, p2) ->
                  Option.bind (expect_token p2 "&&") ~f:(fun p3 ->
                      Option.bind (read_quoted p3) ~f:(fun (then_val, p4) ->
                          Option.bind (expect_token p4 "||") ~f:(fun p5 ->
                              Option.bind (read_quoted p5) ~f:(fun (else_val, p6) ->
                                  if skip_spaces p6 = n then Some (suite_name, then_val, else_val)
                                  else None)))))))
  | _ -> None

let env_var_carries_target ~target ~matrix_suites ~suite_cmps text =
  match parse_suite_ternary text with
  | None ->
      if String.is_substring text ~substring:"${{" then false
      else
        (match matrix_suites with
          | [] -> true
          | suites -> List.exists suites ~f:(fun s -> suite_eligible ~suite:s suite_cmps))
        && has_alias_token text target
  | Some (guarded_suite, then_val, else_val) -> (
      let branch_for suite =
        if String.Caseless.equal suite guarded_suite then then_val else else_val
      in
      match matrix_suites with
      | [] ->
          let then_ok = suite_eligible ~suite:guarded_suite suite_cmps in
          let else_ok =
            not
              (List.exists suite_cmps ~f:(fun (op, rhs) ->
                   String.equal op "==" && String.Caseless.equal rhs guarded_suite)
              && not
                   (List.exists suite_cmps ~f:(fun (op, rhs) ->
                        String.equal op "==" && not (String.Caseless.equal rhs guarded_suite))))
          in
          (then_ok && has_alias_token then_val target)
          || (else_ok && has_alias_token else_val target)
      | suites ->
          List.exists suites ~f:(fun suite ->
              suite_eligible ~suite suite_cmps && has_alias_token (branch_for suite) target))

(* Closed shell classification: PowerShell ([pwsh]/[powershell], or omitted on Windows) vs POSIX
   shell ([bash]/[sh], or omitted on non-Windows). Any other shell value fails closed. *)
let classify_shell ~os shell =
  match shell with
  | None -> ( match runner_os_of os with Some "Windows" -> Ok `Powershell | _ -> Ok `Posix_sh)
  | Some sh -> (
      match String.lowercase sh with
      | "pwsh" | "powershell" -> Ok `Powershell
      | "bash" | "sh" -> Ok `Posix_sh
      | _ -> Error ())

let has_env_var_ref ~is_powershell ~env_case_insensitive line ~after_pos var =
  let n = String.length line in
  if is_powershell then
    let lower_line = String.lowercase line in
    let vlen = String.length var in
    let same = if env_case_insensitive then String.Caseless.equal else String.equal in
    List.exists (String.substr_index_all lower_line ~may_overlap:false ~pattern:"$env:")
      ~f:(fun at ->
        let vstart = at + 5 in
        let after = vstart + vlen in
        at > after_pos && after <= n
        && same (String.sub line ~pos:vstart ~len:vlen) var
        && (after >= n || not (ident_char line.[after])))
  else
    let has_bounded prefix =
      let plen = String.length prefix in
      List.exists (String.substr_index_all line ~may_overlap:false ~pattern:prefix) ~f:(fun at ->
          let after = at + plen in
          at > after_pos && (after >= n || not (ident_char line.[after])))
    in
    let has_braced =
      let pattern = "${" ^ var ^ "}" in
      List.exists (String.substr_index_all line ~may_overlap:false ~pattern) ~f:(fun at ->
          at > after_pos)
    in
    has_bounded ("$" ^ var) || has_braced

let line_builds_target ~is_powershell ~env_case_insensitive ~target ~target_env_vars line =
  match String.substr_index line ~pattern:"dune build" with
  | None -> false
  | Some build ->
      builds_alias ~require_quoted:is_powershell line target
      || List.exists target_env_vars ~f:(fun var ->
          has_env_var_ref ~is_powershell ~env_case_insensitive line ~after_pos:build var)

let first_content_line body =
  List.find_map body ~f:(fun (_, line) ->
      let t = String.strip (uncommented line) in
      Option.some_if (not (String.is_empty t)) t)

let is_opaque_mapping_start text =
  String.is_prefix text ~prefix:"{" || String.is_prefix text ~prefix:"["
  || String.is_prefix text ~prefix:"&" || String.is_prefix text ~prefix:"*"
  || String.is_prefix text ~prefix:"?"
  || String.is_prefix text ~prefix:"<<"

let block_mapping_strict ~inline ~body =
  let inline = String.strip (uncommented inline) in
  if not (String.is_empty inline) then Error ()
  else
    match first_content_line body with
    | None -> Ok []
    | Some first when is_opaque_mapping_start first -> Error ()
    | Some _ ->
        let entries = yaml_mapping body in
        if
          List.exists entries ~f:(fun (_, k, _, _) ->
              is_opaque_mapping_start k || String.mem k '{' || String.mem k '}')
        then Error ()
        else Ok entries

let single_line_scalar ~inline ~body =
  let raw = String.strip (uncommented inline) in
  if
    String.is_empty raw
    || Option.is_some (first_content_line body)
    || String.is_prefix raw ~prefix:"|" || String.is_prefix raw ~prefix:">"
  then Error ()
  else
    let v = unquote raw in
    if String.is_empty v then Error () else Ok (Some v)

(* Read [defaults.run.<field>]. Inline/flow [defaults:] or [defaults.run:] blocks (whether on the
   key line or on indented continuation lines), YAML merge/anchor keys, and block-scalar or empty
   field values return [Error ()] (fail-closed) unless a step sets an explicit valid value. *)
let defaults_run_field entries field_name =
  match find_entry entries "defaults" with
  | None -> Ok None
  | Some (_, _, defaults_inline, defaults_body) -> (
      match block_mapping_strict ~inline:defaults_inline ~body:defaults_body with
      | Error () -> Error ()
      | Ok defaults_entries -> (
          match find_entry defaults_entries "run" with
          | None -> Ok None
          | Some (_, _, run_inline, run_body) -> (
              match block_mapping_strict ~inline:run_inline ~body:run_body with
              | Error () -> Error ()
              | Ok run_entries -> (
                  match find_entry run_entries field_name with
                  | None -> Ok None
                  | Some (_, _, inline, body) -> single_line_scalar ~inline ~body))))

let inherit_default ~base ~override =
  match override with Ok (Some v) -> Ok (Some v) | Ok None -> base | Error () -> Error ()

(* Whether a step's effective [working-directory] (empty for repository root) contains [dir] so that
   a recursive [@target] built from there reaches [dir]. Refuses expressions, parent hops, and
   absolute paths. *)
let working_dir_contains ~dir wd =
  let raw = String.strip wd in
  if String.is_empty raw then true
  else if
    String.is_substring raw ~substring:"${{"
    || String.is_prefix raw ~prefix:"/" || String.is_prefix raw ~prefix:"\\" || String.mem raw ':'
  then false
  else
    let segments =
      String.split_on_chars raw ~on:[ '/'; '\\' ]
      |> List.filter ~f:(fun s -> (not (String.is_empty s)) && not (String.equal s "."))
    in
    if List.exists segments ~f:(String.equal "..") then false
    else
      match segments with
      | [] -> true
      | _ ->
          let norm = String.concat ~sep:"/" segments in
          String.equal norm dir || String.is_prefix dir ~prefix:(norm ^ "/")

(* Split a YAML flow mapping [{ k1: v1, k2: v2 }] on top-level commas, respecting quotes. *)
let split_flow_entries inner =
  let n = String.length inner in
  let rec go acc start quote i =
    if i >= n then List.rev (String.sub inner ~pos:start ~len:(n - start) :: acc)
    else
      let c = inner.[i] in
      match quote with
      | Some q -> if Char.equal c q then go acc start None (i + 1) else go acc start quote (i + 1)
      | None ->
          if Char.equal c '\'' || Char.equal c '"' then go acc start (Some c) (i + 1)
          else if Char.equal c ',' then
            go (String.sub inner ~pos:start ~len:(i - start) :: acc) (i + 1) None (i + 1)
          else go acc start None (i + 1)
  in
  if String.is_empty (String.strip inner) then [] else go [] 0 None 0

let parse_flow_mapping text =
  let text = String.strip text in
  match (String.chop_prefix text ~prefix:"{", String.chop_suffix text ~suffix:"}") with
  | Some rest, Some _ ->
      let inner = String.sub rest ~pos:0 ~len:(String.length rest - 1) in
      let parsed =
        List.map (split_flow_entries inner) ~f:(fun part ->
            match String.lsplit2 part ~on:':' with
            | Some (k, v) ->
                let k = unquote (String.strip k) in
                if String.is_empty k || is_opaque_mapping_start k then None
                else Some (k, String.strip v)
            | None -> None)
      in
      if List.exists parsed ~f:Option.is_none then Error () else Ok (List.filter_opt parsed)
  | _ -> Error ()

let read_env_entries entries =
  match find_entry entries "env" with
  | None -> Ok []
  | Some (_, _, inline, env_body) -> (
      match block_mapping_strict ~inline ~body:env_body with
      | Ok block_entries ->
          Ok
            (List.map block_entries ~f:(fun (_, var, val_inline, body) ->
                 let text =
                   String.concat ~sep:" "
                     (uncommented val_inline :: List.map body ~f:(fun (_, l) -> uncommented l))
                 in
                 (var, text)))
      | Error () ->
          let joined =
            String.concat ~sep:" "
              (uncommented inline :: List.map env_body ~f:(fun (_, l) -> uncommented l))
          in
          parse_flow_mapping joined)

let merge_env_entries ~case_insensitive ~base ~override =
  let same = if case_insensitive then String.Caseless.equal else String.equal in
  let kept =
    List.filter base ~f:(fun (var, _) ->
        not (List.exists override ~f:(fun (ovar, _) -> same var ovar)))
  in
  kept @ override

let ci_job_builds ~read ~workflow ~job ~os ~target ~dir ~alias =
  let path = ".github/workflows/" ^ workflow in
  if String.mem workflow '/' then
    Error (Printf.sprintf "workflow %S is not a file directly under .github/workflows" workflow)
  else
    match read path with
    | None -> Error (Printf.sprintf "%s is not among the files read" path)
    | Some content -> (
        let numbered = List.mapi (String.split_lines content) ~f:(fun i line -> (i + 1, line)) in
        let top_level = yaml_mapping numbered in
        let workflow_wd = defaults_run_field top_level "working-directory" in
        let workflow_shell = defaults_run_field top_level "shell" in
        match find_entry top_level "jobs" with
        | None -> Error (Printf.sprintf "%s has no top-level jobs: block" path)
        | Some (_, _, _, jobs_body) -> (
            let jobs =
              List.filter (yaml_mapping jobs_body) ~f:(fun (_, name, _, _) -> String.equal name job)
            in
            match jobs with
            | [] -> Error (Printf.sprintf "%s has no job named %S" path job)
            | _ :: _ :: _ -> Error (Printf.sprintf "%s has several jobs named %S" path job)
            | [ (job_line, _, _, job_body) ] ->
                let fields = yaml_mapping job_body in
                let matrix_fields =
                  match find_entry fields "strategy" with
                  | None -> []
                  | Some (_, _, _, strategy_body) -> (
                      match find_entry (yaml_mapping strategy_body) "matrix" with
                      | None -> []
                      | Some (_, _, _, matrix_body) -> yaml_mapping matrix_body)
                in
                let runs_on_os =
                  match find_entry fields "runs-on" with
                  | None -> false
                  | Some (_, _, inline, _) ->
                      let value = unquote (String.strip (uncommented inline)) in
                      if String.Caseless.equal value os then true
                      else if is_matrix_os_ref value then
                        match find_entry matrix_fields "os" with
                        | None -> false
                        | Some (_, _, os_inline, os_body) ->
                            matrix_os_declares ~os ~inline:os_inline ~body:os_body
                      else false
                in
                if not runs_on_os then
                  Error
                    (Printf.sprintf "job %S of %s (line %d) does not run on %S" job path job_line os)
                else
                  let matrix_suites =
                    match find_entry matrix_fields "suite" with
                    | None -> []
                    | Some (_, _, inline, body) -> matrix_suite_values ~inline ~body
                  in
                  let job_env_entries =
                    Result.ok (read_env_entries fields) |> Option.value ~default:[]
                  in
                  let job_wd =
                    inherit_default ~base:workflow_wd
                      ~override:(defaults_run_field fields "working-directory")
                  in
                  let job_shell =
                    inherit_default ~base:workflow_shell
                      ~override:(defaults_run_field fields "shell")
                  in
                  let env_case_insensitive =
                    Option.equal String.equal (runner_os_of os) (Some "Windows")
                  in
                  let step_lines =
                    match find_entry fields "steps" with
                    | None -> []
                    | Some (_, _, _, steps_body) -> List.map steps_body ~f:snd
                  in
                  let all_items = list_items step_lines in
                  let step_dash = List.find_map all_items ~f:(fun (_, dash, _) -> Some dash) in
                  let steps =
                    match step_dash with
                    | None -> []
                    | Some d -> List.filter all_items ~f:(fun (_, dash, _) -> dash = d)
                  in
                  let has_build =
                    List.exists steps ~f:(fun (_, dash, item) ->
                        let sfields = step_mapping ~dash item in
                        let step_wd =
                          match find_entry sfields "working-directory" with
                          | Some (_, _, inline, body) -> single_line_scalar ~inline ~body
                          | None -> job_wd
                        in
                        let wd_ok =
                          match step_wd with
                          | Error () -> false
                          | Ok wd -> working_dir_contains ~dir (Option.value wd ~default:"")
                        in
                        let if_text =
                          match find_entry sfields "if" with
                          | None -> ""
                          | Some (_, _, inline, body) ->
                              String.concat ~sep:" "
                                (uncommented inline
                                :: List.map body ~f:(fun (_, l) -> uncommented l))
                        in
                        if (not wd_ok) || not (step_eligible_for_os ~os if_text) then false
                        else
                          let suite_cmps = os_comparisons ~expr:"matrix.suite" if_text in
                          let suite_reachable =
                            match matrix_suites with
                            | [] -> true
                            | suites ->
                                List.exists suites ~f:(fun suite ->
                                    suite_eligible ~suite suite_cmps)
                          in
                          if not suite_reachable then false
                          else
                            let target_env_vars =
                              match read_env_entries sfields with
                              | Error () -> []
                              | Ok step_env ->
                                  let effective_env =
                                    merge_env_entries ~case_insensitive:env_case_insensitive
                                      ~base:job_env_entries ~override:step_env
                                  in
                                  List.filter_map effective_env ~f:(fun (var, text) ->
                                      Option.some_if
                                        (env_var_carries_target ~target ~matrix_suites ~suite_cmps
                                           text)
                                        var)
                            in
                            let step_shell =
                              match find_entry sfields "shell" with
                              | Some (_, _, inline, body) -> single_line_scalar ~inline ~body
                              | None -> job_shell
                            in
                            match
                              ( Result.bind step_shell ~f:(classify_shell ~os),
                                find_entry sfields "run" )
                            with
                            | Error (), _ | _, None -> false
                            | Ok shell_kind, Some (_, _, inline, body) ->
                                let is_powershell = Poly.equal shell_kind `Powershell in
                                let run_lines =
                                  uncommented inline
                                  :: List.map body ~f:(fun (_, l) -> uncommented l)
                                in
                                List.exists run_lines
                                  ~f:
                                    (line_builds_target ~is_powershell ~env_case_insensitive ~target
                                       ~target_env_vars))
                  in
                  if not has_build then
                    Error
                      (Printf.sprintf "job %S of %s (line %d) has no %s-eligible step building @%s"
                         job path job_line os target)
                  else
                    Ok
                      (Printf.sprintf "job %S of %s runs on %s and builds @%s, which reaches @%s"
                         job path os target alias)))

(** The resolution of one literal owner of a use at [file]. *)
let resolve ~read ~file (owner : Verdict.sweep_owner) =
  match Verdict.sweep_owner_problem owner with
  | Some why -> Error ("the record grammar cannot carry it: " ^ why)
  | None -> (
      match owner with
      | Verdict.Ci_step { workflow; step; alias } ->
          Result.bind (owning_stanza ~read ~file alias) ~f:(fun { env_vars; _ } ->
              ci_step_builds ~read ~workflow ~step ~alias ~env_vars)
      | Verdict.Ci_job { workflow; job; os; target; alias } ->
          if String.is_prefix target ~prefix:"@" || String.mem target '/' then
            Error
              (Printf.sprintf
                 "target %S must be a directory-recursive alias name without a leading '@' or '/'"
                 target)
          else
            Result.bind (owning_stanza ~read ~file alias) ~f:(fun { stanzas; stanza; _ } ->
                let dir = Stdlib.Filename.dirname file in
                let alias_name = Stdlib.Filename.basename alias in
                let reached = Stanza.aliases_reached_from stanzas target in
                let reaches =
                  Set.mem reached alias_name
                  || List.exists (Stanza.aliases_of stanza) ~f:(Set.mem reached)
                in
                if not reaches then
                  Error (Printf.sprintf "@%s in %s/dune does not reach @%s" target dir alias)
                else ci_job_builds ~read ~workflow ~job ~os ~target ~dir ~alias)
      | Verdict.Plain_run { alias; forcing } ->
          Result.bind (owning_stanza ~read ~file alias) ~f:(fun { stanzas; sources; runs; _ } ->
              let forced args = List.mem args forcing ~equal:String.equal in
              if List.exists runs ~f:forced then
                Error (Printf.sprintf "@%s itself passes the forcing argument `%s`" alias forcing)
              else if
                not
                  (List.exists stanzas ~f:(fun stanza ->
                       List.exists (runs_of stanzas stanza ~sources) ~f:forced))
              then
                Error
                  (Printf.sprintf
                     "no stanza beside @%s runs the source with `%s`, so the forced skip this \
                      owner answers for never runs"
                     alias forcing)
              else Ok (Printf.sprintf "@%s runs the source without `%s`" alias forcing)))

type report = {
  resolved : string list;  (** [<file>: <owner field> -- <how it resolved>], one per use. *)
  findings : string list;  (** Each refusal, as [<file>:<line>: <message>]. *)
}

(** The whole check over [uses] (every use of the corpus); [read] looks up a repository file.
    [?exemptions] is for the synthetic trees of the cases test. *)
let check ?(exemptions = exemptions) ~read uses =
  let exempt file = List.Assoc.mem exemptions file ~equal:String.equal in
  let per_use =
    List.map uses ~f:(fun use ->
        let where = Printf.sprintf "%s:%d" use.file use.line in
        match use.owner with
        | _ when exempt use.file -> `Exempt use.file
        | Error why -> `Finding (Printf.sprintf "%s: an `Outside_sweep skip %s" where why)
        | Ok owner -> (
            let field = Verdict.sweep_owner_field owner in
            match resolve ~read ~file:use.file owner with
            | Ok how -> `Resolved (Printf.sprintf "%s: %s -- %s" use.file field how)
            | Error why ->
                `Finding
                  (Printf.sprintf "%s: the outside-sweep owner %s does not resolve: %s" where field
                     why)))
  in
  let stale =
    List.filter_map exemptions ~f:(fun (file, _) ->
        if List.exists per_use ~f:(function `Exempt f -> String.equal f file | _ -> false) then None
        else
          Some
            (Printf.sprintf
               "%s: exempted as spelling fixture owners, but it spells no outside-sweep owner" file))
  in
  {
    resolved = List.filter_map per_use ~f:(function `Resolved line -> Some line | _ -> None);
    findings =
      List.filter_map per_use ~f:(function `Finding line -> Some line | _ -> None) @ stale;
  }
