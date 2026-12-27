(** Reading dune files for the places that run a test executable.

    A test executable resolves its configuration by walking UP from its working directory, which
    under dune is [_build/default/<test dir>] — so it reads the [ocannl_config] that
    [(copy_files ../config/ocannl_config)] materialized there, but only if the stanza that runs it
    DEPENDS on that file. Nothing is sandboxed, so a stanza that omits the dep does not fail: it
    reads whatever happens to be in the directory when it runs, which makes both the run and any
    [.exe.output] probe order-dependent (gh-ocannl-586, and gh-ocannl-597 for why a convention in
    prose was not enough).

    This module answers, for one dune file, the two questions that check has to ask: which of its
    stanzas run a test executable, and whether each of them declares the dependency.

    {1 Reading dune files as s-expressions}

    Dune's syntax is s-expressions with [;] line comments and quoted strings, which is what sexplib
    reads — so this parses rather than splitting on parens. The lesson is {!Config_key_scan}'s: an
    approximation of a grammar has no natural stopping point, and every mistake here is silent in
    the same way, since a stanza the scan fails to recognise looks exactly like a stanza that does
    not exist.

    Sexplib is not dune's own reader, and the two disagree in exactly two places, both handled:

    - [#|…|#] and [#;] are comments to sexplib and ordinary atom characters to dune. A file
      containing either would be read with a hole in it, so {!stanzas} refuses it instead.
    - Dune's multi-line string blocks (a quoted string opening with a backslash and a bar) use an
      escape sexplib rejects, so such a file raises rather than being misread. No dune file in this
      repository uses one; if one appears, the failure names the file. *)

open Base

let config_file = "ocannl_config"

(** The record of the ambient environment [test/config/dune] writes (gh-ocannl-1149): a rule that
    reads a configuration checked in beside it, rather than the shared one that carries this record,
    depends on it directly. *)
let ambient_file = "ocannl_ambient"

(* Dune runs a scanning rule from the rule's own directory inside the build tree and hands it paths
   relative to that directory. [%{workspace_root}] arrives as the way back out ("../.."), so the
   number of its components says how many of the working directory's trailing components name the
   rule's directory -- which turns those paths into repository-relative ones without a scan having
   to assume what the build directory is called. Shared by the checks that read dune files, so that
   two of them cannot disagree about what a path names. *)
let split_path path = String.split_on_chars path ~on:[ '/'; '\\' ]

let base_dir workspace_root =
  let depth = List.count (split_path workspace_root) ~f:(String.equal "..") in
  let cwd = List.filter (split_path (Stdlib.Sys.getcwd ())) ~f:(Fn.non String.is_empty) in
  List.drop cwd (max 0 (List.length cwd - depth))

let repo_relative base path =
  let components =
    List.fold
      (base @ split_path path)
      ~init:[]
      ~f:(fun acc component ->
        match component with
        | "" | "." -> acc
        | ".." -> ( match acc with _ :: rest -> rest | [] -> [])
        | component -> component :: acc)
  in
  String.concat ~sep:"/" (List.rev components)

(** [in_subdir parent child] joins two relative directories, either of which may be empty or [.] —
    [(chdir . …)] and a plain [./] say "here", and saying it must not make a directory look like a
    different one. *)
let in_subdir parent child =
  let clean d =
    if String.is_empty d || String.equal d "." then ""
    else Option.value (String.chop_prefix d ~prefix:"./") ~default:d
  in
  match (clean parent, clean child) with
  | "", child -> child
  | parent, "" -> parent
  | parent, child -> parent ^ "/" ^ child

type comment = { comment_start : int; comment_text : string }
(** A [;] line comment, at the offset of its [;] and with everything after it up to the end of the
    line. Comments are what sexplib throws away, and gh-ocannl-659 put a machine-checked declaration
    in one, so this scan has to keep them. *)

type raw_form = {
  raw_start : int;  (** offset of the form's first character *)
  raw_stop : int;  (** one past its last, so a list's range includes its closing parenthesis *)
  raw_atom : string option;  (** the atom as the source spells it; [None] for a list *)
  raw_quoted : bool;  (** whether that atom arrived in quotes, and so may carry escapes *)
  raw_children : raw_form list;
}
(** A form and where it sits, which is what turns "this comment is inside that stanza" into a
    question the file's own structure answers. *)

(* The raw reader: every form and every comment, by nothing but parentheses, quotes and tokens.

   This is a CROSS-CHECK, not a second parser. What it produces is compared against sexplib's tree
   SHAPE FOR SHAPE, so the two readers cannot quietly disagree; an earlier version compared only how
   many forms there are in total, which was already enough to catch the disagreement that matters
   and is strictly weaker than comparing the trees.

   The disagreement it exists to catch is `#|…|#` and `#;`, which sexplib reads as comments and dune
   does not, so sexplib could swallow a whole stanza: `(progn (echo #|) (run ./probe.exe) (echo
   |#))` is one stanza to both readers while sexplib drops the middle of it, and the executable
   action with it (Codex P2, round 17 of PR #343). An even earlier version refused any file
   CONTAINING those two characters, which is wrong in the ordinary case -- inside a quoted argument
   or after a `;`, sexplib does not treat them as comments either, and refusing there would take the
   whole suite down over an unrelated string (round 12).

   Positions are the reason this reader now returns a tree rather than a number. gh-ocannl-659's
   marker is a comment INSIDE a stanza's parentheses, and containment is the one attribution rule
   that no whitespace convention can defeat: this repository's dune files habitually separate a
   comment block from the stanza below it with a blank line, so "the comment above the stanza" would
   have to guess how far above, and would hand a marker to the wrong stanza the first time someone
   left a note between two rules. *)
let read_raw content =
  let length = String.length content in
  let comments = ref [] in
  let pos = ref 0 in
  let delimiter c = Char.is_whitespace c || List.mem [ '('; ')'; ';'; '"' ] c ~equal:Char.equal in
  let rec skip_trivia () =
    if !pos < length then
      match content.[!pos] with
      | ';' ->
          let start = !pos in
          let stop = ref (start + 1) in
          while !stop < length && not (Char.equal content.[!stop] '\n') do
            Int.incr stop
          done;
          comments :=
            {
              comment_start = start;
              comment_text = String.sub content ~pos:(start + 1) ~len:(!stop - start - 1);
            }
            :: !comments;
          pos := !stop;
          skip_trivia ()
      | c when Char.is_whitespace c ->
          Int.incr pos;
          skip_trivia ()
      | _ -> ()
  in
  let rec form () =
    skip_trivia ();
    if !pos >= length then None
    else
      match content.[!pos] with
      | ')' -> None
      | '(' ->
          let start = !pos in
          Int.incr pos;
          let children = forms () in
          (* An unbalanced file is refused below rather than patched over here. *)
          if !pos < length && Char.equal content.[!pos] ')' then Int.incr pos;
          Some
            {
              raw_start = start;
              raw_stop = !pos;
              raw_atom = None;
              raw_quoted = false;
              raw_children = children;
            }
      | '"' ->
          let start = !pos in
          Int.incr pos;
          let closed = ref false in
          while (not !closed) && !pos < length do
            (match content.[!pos] with '\\' -> Int.incr pos | '"' -> closed := true | _ -> ());
            Int.incr pos
          done;
          Some
            {
              raw_start = start;
              raw_stop = !pos;
              raw_atom = Some (String.sub content ~pos:start ~len:(!pos - start));
              raw_quoted = true;
              raw_children = [];
            }
      | _ ->
          (* A bare atom is a form too, at the top level as much as inside a stanza: dune would
             reject one there and sexplib happily returns it, so the two still agree and the caller
             reports it. *)
          let start = !pos in
          while !pos < length && not (delimiter content.[!pos]) do
            Int.incr pos
          done;
          Some
            {
              raw_start = start;
              raw_stop = !pos;
              raw_atom = Some (String.sub content ~pos:start ~len:(!pos - start));
              raw_quoted = false;
              raw_children = [];
            }
  and forms () = match form () with None -> [] | Some f -> f :: forms () in
  let top = forms () in
  skip_trivia ();
  if !pos < length then
    failwith
      (Printf.sprintf "dune file has a stray `%c` at offset %d -- it is not balanced" content.[!pos]
         !pos);
  (top, List.rev !comments)

(* Shape for shape, and text for text wherever the text is unambiguous. A quoted atom's escapes are
   decoded by sexplib and kept verbatim here, so only its ATOM-ness is compared; everything else --
   how many children a list has, at every depth, and what each bare atom spells -- has to match. *)
let rec shapes_agree raw sexp =
  match (raw.raw_atom, sexp) with
  | Some _, Sexp.Atom _ when raw.raw_quoted -> true
  | Some atom, Sexp.Atom parsed -> String.equal atom parsed
  | None, Sexp.List children ->
      List.length raw.raw_children = List.length children
      && List.for_all2_exn raw.raw_children children ~f:shapes_agree
  | _ -> false

(* Both readings of [content], checked to agree. *)
let agreed content =
  let parsed = Sexplib.Sexp.scan_sexps (Lexing.from_string content) in
  let raw, _comments = read_raw content in
  if List.length raw <> List.length parsed || not (List.for_all2_exn raw parsed ~f:shapes_agree)
  then
    failwith
      (Printf.sprintf
         "dune file parses as %d top-level forms and reads as %d, or the two trees differ in shape \
          -- sexplib and dune disagree about what is a comment here (`#|…|#` and `#;` are comments \
          to the one and atoms to the other), so this scan would read the file with a hole in it"
         (List.length parsed) (List.length raw));
  List.zip_exn parsed raw

(** Raises if [content] is not something both readers agree on: a scan that cannot read its input
    must say so rather than report a file with a hole in it. *)
let stanzas content = List.map (agreed content) ~f:fst

(** Each stanza beside its source spelling, the same tree form for form ({!shapes_agree}), for a
    reader that has to see what sexplib decodes away -- {!live_pforms}. *)
let spelled_stanzas content = agreed content

(** The pforms an atom's SOURCE SPELLING makes live, each as the text between [%{] and [}]
    (gh-ocannl-1264). The decoded atom cannot answer this: dune's escape for a literal [%{] inside
    quotes is [\%{], and sexplib keeps the backslash of an escape it does not know, so
    ["\%{read:f}"] (literal text) and ["\\%{read:f}"] (an escaped backslash before a live pform)
    parse to one atom. Inside quotes a backslash escapes the character after it -- a percent sign
    and a second backslash alike, and a numeric escape such as [\x25] spells a literal [%] -- while
    a line continuation leaves the next line's pform live; outside quotes a backslash is an ordinary
    character. Each reading checked against dune 3.20. *)
let live_pforms raw =
  match raw.raw_atom with
  | None -> []
  | Some spelling ->
      let n = String.length spelling in
      let rec go i acc =
        if i + 1 >= n then List.rev acc
        else if raw.raw_quoted && Char.equal spelling.[i] '\\' then go (i + 2) acc
        else if Char.equal spelling.[i] '%' && Char.equal spelling.[i + 1] '{' then
          match String.index_from spelling (i + 2) '}' with
          | None -> List.rev acc
          | Some stop -> go (stop + 1) (String.sub spelling ~pos:(i + 2) ~len:(stop - i - 2) :: acc)
        else go (i + 1) acc
      in
      go 0 []

(** The 1-based line an offset falls on, for a diagnostic that a reader can go to. *)
let line_of content offset =
  let stop = min offset (String.length content) in
  1 + String.count (String.sub content ~pos:0 ~len:stop) ~f:(Char.equal '\n')

let head = function Sexp.List (Sexp.Atom h :: _) -> Some h | _ -> None

(** The arguments of a stanza's [(<name> …)] field, where it has one. *)
let field_in fields name =
  List.find_map fields ~f:(function
    | Sexp.List (Sexp.Atom f :: args) when String.equal f name -> Some args
    | _ -> None)

let field stanza name =
  match stanza with Sexp.List (_ :: fields) -> field_in fields name | _ -> None

let rec atoms = function Sexp.Atom a -> [ a ] | Sexp.List l -> List.concat_map l ~f:atoms

(** A stanza's [(select <target> from (<libs> -> <arm>) … (-> <arm>))] choices in its [libraries],
    as [(target, condition, arm)] triples: [condition] is the library list before the [->], each
    forbidden one spelled with its [!], and empty for the fallback [(-> <arm>)]. *)
let library_select_choices ?(unreadable = ignore) stanza =
  Option.value (field stanza "libraries") ~default:[]
  |> List.concat_map ~f:(function
    | Sexp.List (Sexp.Atom "select" :: Sexp.Atom target :: Sexp.Atom "from" :: arms) as form ->
        if List.is_empty arms then unreadable form;
        List.filter_map arms ~f:(function
          | Sexp.List terms as arm -> (
              let condition, rest =
                List.split_while terms ~f:(fun term -> not (Sexp.equal term (Sexp.Atom "->")))
              in
              match rest with
              | [ Sexp.Atom "->"; Sexp.Atom source ] ->
                  Some
                    ( target,
                      List.filter_map condition ~f:(function
                        | Sexp.Atom l -> Some l
                        | other ->
                            unreadable other;
                            None),
                      source )
              | _ ->
                  unreadable arm;
                  None)
          | other ->
              unreadable other;
              None)
    | _ -> [])

(** Follow every possible positive edge. Verdict capture needs the known edges even in an unfamiliar
    form. Callers certifying absence must also handle [unreadable]. *)
let library_dependencies ?(unreadable = ignore) stanza =
  let check name =
    if
      String.is_empty name
      || not
           (String.for_all name ~f:(function
             | 'a' .. 'z' | 'A' .. 'Z' | '0' .. '9' | '_' | '-' | '.' | '+' -> true
             | _ -> false))
    then unreadable (Sexp.Atom name)
  in
  let direct =
    Option.value (field stanza "libraries") ~default:[]
    |> List.filter_map ~f:(function
      | Sexp.Atom name | Sexp.List [ Sexp.Atom "re_export"; Sexp.Atom name ] ->
          check name;
          Some name
      | Sexp.List (Sexp.Atom "select" :: Sexp.Atom _ :: Sexp.Atom "from" :: _) -> None
      | other ->
          unreadable other;
          None)
  in
  let selected =
    List.concat_map (library_select_choices ~unreadable stanza) ~f:(fun (_, conditions, _) ->
        List.filter conditions ~f:(fun name ->
            match String.chop_prefix name ~prefix:"!" with
            | Some forbidden ->
                check forbidden;
                false
            | None ->
                check name;
                true))
  in
  direct @ selected

(** The choices that generate implementation modules. *)
let select_choices stanza =
  List.filter (library_select_choices stanza) ~f:(fun (target, _, _) ->
      String.is_suffix target ~suffix:".ml")

(** {!select_choices} as [(target, arm)] pairs: an arm is source for the generated target module,
    never a module named [*.real] or [*.missing] (gh-ocannl-964). *)
let select_arms stanza =
  List.map (select_choices stanza) ~f:(fun (target, _condition, arm) -> (target, arm))

(** Whether a [copy_files] pattern could name [name] — the literal spelling, or a wildcard that
    covers it. Only [*] and [?] are interpreted; a pattern using dune's set syntax ([{a,b}], [[ab]])
    is taken as possibly matching, since this decides where a config EXISTS and guessing wide only
    risks accepting a directory that has one anyway, while guessing narrow rejects a correctly
    configured one (Codex P2, round 12 of PR #343). *)
let glob_could_match pattern ~name =
  if String.exists pattern ~f:(fun c -> List.mem [ '{'; '[' ] c ~equal:Char.equal) then true
  else
    let pattern = String.to_array pattern and name = String.to_array name in
    let rec go p n =
      if p = Array.length pattern then n = Array.length name
      else
        match pattern.(p) with
        | '*' -> go (p + 1) n || (n < Array.length name && go p (n + 1))
        | '?' -> n < Array.length name && go (p + 1) (n + 1)
        | c -> n < Array.length name && Char.equal c name.(n) && go (p + 1) (n + 1)
    in
    go 0 0

(** Dependency-specification forms that really depend on the file they name, so that the config
    named inside one is built before the test runs.

    Only [(file …)] and a bare path. Dune's dependency language has forms that name something else
    entirely — [(alias ocannl_config)], [(env_var ocannl_config)], [(package ocannl_config)] — and
    reading those as a file dependency lets a stanza pass while depending on no config at all (Codex
    P2, round 3 of PR #343). The GLOB forms are excluded for a subtler reason of the same kind
    (round 7): they match the source tree, and in a directory whose config arrives through
    [(copy_files …)] the file is a generated target, so [(deps (glob_files ocannl_config))] matches
    nothing and builds nothing. Checked against dune 3.18 in a cleaned build directory, where such a
    rule fails with "cat: ocannl_config: No such file or directory" exactly as a rule with no deps
    at all does.

    Anything not listed does not count, which fails safe: a form that does depend on the file fails
    loudly and is added, rather than one that does not silently passing. *)
let file_dep_forms = [ "file" ]

(** Forms that name paths, for finding what a [(:name …)] binding might point at. Wider than
    {!file_dep_forms} on purpose: here the question is what an executable could be called, and
    recognising more spellings only means recognising more of the executables that get run. *)
let path_bearing_forms = [ "file"; "glob_files"; "glob_files_rec"; "source_tree" ]

(** Every config file a [(deps …)] field really depends on, as the path is written — relative to the
    stanza's directory.

    Which of them is the one that MATTERS this module cannot say. OCANNL walks UP from the process
    directory and reads the first config it finds ([Utils.config_file_args]), so the dependency has
    to name that one: an ancestor's will do while no nearer directory has its own, and a rule that
    chdirs out of the stanza's subtree may legitimately name a common parent (Codex P2, rounds 9 to
    11 of PR #343). Where the files exist, and hence which directory wins, is the caller's
    knowledge. *)
let declared_config_paths ?(name = config_file) args =
  let rec collect sexp =
    match sexp with
    | Sexp.Atom atom -> if String.equal (Stdlib.Filename.basename atom) name then [ atom ] else []
    | Sexp.List (Sexp.Atom head :: rest)
      when String.is_prefix head ~prefix:":" || List.mem file_dep_forms head ~equal:String.equal ->
        List.concat_map rest ~f:collect
    | Sexp.List _ -> []
  in
  match args with
  | None -> []
  | Some args -> List.concat_map args ~f:collect |> List.dedup_and_sort ~compare:String.compare

(** Whether [args] — ONE dependency field's arguments — include [(universe)], directly or inside a
    [(:name …)] binding: the dependency dune reruns a rule for on every invocation, so no cached
    result of it can outlive a change of the environment. *)
let depends_on_universe args =
  let rec found sexp =
    match sexp with
    | Sexp.List [ Sexp.Atom "universe" ] -> true
    | Sexp.List (Sexp.Atom head :: rest) when String.is_prefix head ~prefix:":" ->
        List.exists rest ~f:found
    | Sexp.List _ | Sexp.Atom _ -> false
  in
  match args with None -> false | Some args -> List.exists args ~f:found

(** Whether [args] — ONE dependency field's arguments — run the action in a sandbox where an
    unlisted file is ABSENT: a top-level [(sandbox …)] naming both [always] and
    [preserve_file_kind], in either order (gh-ocannl-1359). Neither alone is that. Without [always]
    the rule is sandboxed only when the invocation asks, and dune's default asks for none. Without
    [preserve_file_kind] dune may pick the symlink sandbox, which isolates nothing from a script
    interpreter: Python puts a symlinked script's RESOLVED directory on [sys.path], so an unlisted
    module beside it in [_build/default] is found anyway (lukstafi/ocannl-staging#1151 measured it:
    a dropped dependency still passed under [(sandbox always)]). A [none] anywhere in the form is
    not isolation either, whatever else it says. *)
let isolating_sandbox args =
  let isolates = function
    | Sexp.List (Sexp.Atom "sandbox" :: settings) ->
        let has name =
          List.exists settings ~f:(function Sexp.Atom a -> String.equal a name | _ -> false)
        in
        has "always" && has "preserve_file_kind" && not (has "none")
    | _ -> false
  in
  match args with None -> false | Some args -> List.exists args ~f:isolates

(** The one spelling OCANNL reads the backend under (gh-ocannl-652 dropped the lowercase form). *)
let backend_env_var = "OCANNL_BACKEND"

(** Whether [args] — ONE dependency field's arguments — declare [(env_var name)].

    Scoped to a field rather than searched over a whole stanza, which is the whole point of it: a
    stanza may carry several dependency fields and an action runs under exactly one of them, so a
    declaration in a neighbouring field reruns nothing that matters while reading, to a whole-stanza
    search, as a declaration (Codex P2, round 3). Recursion is through the dependency forms only —
    the same shapes {!val-declared_config_paths} descends — so an [(env_var …)] appearing somewhere
    that is not a dependency at all is not mistaken for one. *)
let declares_env_var args name =
  let rec collect sexp =
    match sexp with
    | Sexp.List [ Sexp.Atom "env_var"; Sexp.Atom declared ] -> String.equal declared name
    | Sexp.List (Sexp.Atom head :: rest)
      when String.is_prefix head ~prefix:":" || List.mem file_dep_forms head ~equal:String.equal ->
        List.exists rest ~f:collect
    | Sexp.List _ | Sexp.Atom _ -> false
  in
  match args with None -> false | Some args -> List.exists args ~f:collect

(** The names a [(name …)] or [(names …)] field gives, in order. *)
let names_of stanza =
  match field stanza "name" with
  | Some [ Sexp.Atom name ] -> [ name ]
  | _ -> (
      match field stanza "names" with
      | Some args -> List.filter_map args ~f:(function Sexp.Atom n -> Some n | _ -> None)
      | _ -> [])

(** {1 Aliases} *)

(* The aliases a stanza's actions attach to: a rule's own `(alias …)` field -- not an `(alias …)`
   inside its `deps`, which is a dependency on another alias and is read by {!alias_deps} -- and
   `runtest` for a `(test)`/`(tests)` stanza, dune's shorthand for a runtest action that names no
   alias of its own. Asked per alias rather than per directory (Codex P1 round 3): a `(test)` stanza
   contributes to `runtest` alone, so a directory whose gate is a test stanza is ungated for `@slow`
   -- which is a separately documented entry point, and which `dune build @slow` reaches without
   building a single `(test)`. A gate on one alias must not vouch for another. *)
let aliases_of stanza =
  match stanza with
  | Sexp.List (Sexp.Atom ("test" | "tests") :: _) -> [ "runtest" ]
  | Sexp.List (Sexp.Atom "rule" :: fields) ->
      (* Both spellings: `(alias A)` and dune's plural `(aliases A B)`, which is how a rule sits on
         `runtest` and on its own per-test alias at once (gh-ocannl-726). Reading only the singular
         would take those rules for attaching to nothing, and a rule attached to nothing is a rule
         no gate has to reach. *)
      List.concat_map fields ~f:(function
        | Sexp.List [ Sexp.Atom "alias"; Sexp.Atom n ] -> [ n ]
        | Sexp.List (Sexp.Atom "aliases" :: args) ->
            List.filter_map args ~f:(function Sexp.Atom n -> Some n | _ -> None)
        | _ -> [])
  | _ -> []

(* The aliases a stanza's `deps` field names, which dune builds before it: before a rule's action
   runs, or whenever the alias an `(alias (name A) (deps …))` stanza defines is built. Both `(alias
   A)` and `(alias_rec A)` build `@A` in this directory (and, for `alias_rec`, beneath it),
   including inside `(:name …)` bindings. *)
let alias_deps stanza =
  let rec collect = function
    | Sexp.List [ Sexp.Atom ("alias" | "alias_rec"); Sexp.Atom n ] -> [ n ]
    | Sexp.List (Sexp.Atom head :: rest) when String.is_prefix head ~prefix:":" ->
        List.concat_map rest ~f:collect
    | Sexp.List _ | Sexp.Atom _ -> []
  in
  match field stanza "deps" with None -> [] | Some args -> List.concat_map args ~f:collect

(* The alias an `(alias (name A) …)` stanza defines: since dune 2.0 it carries no action of its own
   and only aggregates what its `deps` name. *)
let alias_stanza_name = function
  | Sexp.List (Sexp.Atom "alias" :: _) as stanza -> (
      match names_of stanza with [ n ] -> Some n | _ -> None)
  | _ -> None

(* The aliases building `@<alias>` reaches, through the same two routes -- what a suite
   aggregates. *)
let aliases_reached_from stanzas alias =
  let rec close reached =
    let next =
      List.fold stanzas ~init:reached ~f:(fun reached stanza ->
          let attached = aliases_of stanza @ Option.to_list (alias_stanza_name stanza) in
          if List.exists attached ~f:(Set.mem reached) then
            List.fold (alias_deps stanza) ~init:reached ~f:Set.add
          else reached)
    in
    if Set.equal next reached then reached else close next
  in
  close (Set.singleton (module String) alias)

(** A command atom, split at dune's [%{…}] boundaries and nowhere else.

    An earlier version tokenized on an allowlist of "characters a path may contain", which quietly
    cut valid filenames in half: [%{dep:helper+pp.exe}] came out as [pp.exe] and matched an
    exemption written for a different executable (Codex P2, round 4 of PR #343). A filename
    allowlist is a guess about the filesystem; [%{] and [}] are dune's own delimiters, and they are
    all this needs to know. *)
type piece = Literal of string | Pform of string

let pieces atom =
  let length = String.length atom in
  let rec go acc position =
    let literal_from start =
      if start < length then [ Literal (String.subo atom ~pos:start) ] else []
    in
    match String.substr_index atom ~pos:position ~pattern:"%{" with
    | None -> List.rev acc @ literal_from position
    | Some start -> (
        let acc =
          if start > position then
            Literal (String.sub atom ~pos:position ~len:(start - position)) :: acc
          else acc
        in
        match String.index_from atom (start + 2) '}' with
        (* Unterminated: not a pform at all, so the rest is text. *)
        | None -> List.rev acc @ literal_from start
        | Some stop ->
            go (Pform (String.sub atom ~pos:(start + 2) ~len:(stop - start - 2)) :: acc) (stop + 1))
  in
  go [] 0

(** What a [(run …)] action's command names.

    {1 Why command position, and why an unrecognized command fails}

    Looking for a [.exe] anywhere in the stanza is the tempting rule and the wrong one in both
    directions: it counts a rule that merely copies an executable, and it misses every way of naming
    one that does not spell the extension — [%{bin:probe}] the first among them (Codex P2, round 2
    of PR #343), which is the same fall-through as round 1's [(alias …)] one spelling further in.
    Patching spellings one at a time invites a further round, so what this reads is the command
    position of a program action, and a command it cannot place FAILS rather than counting as
    nothing.

    The spellings it places, all of them present in this repository or in dune's own manual: a
    literal path ending in [.exe]; [%{dep:…}] and [%{exe:…}], which name a path the same way;
    [%{bin:name}], which resolves a PUBLIC executable — conservatively a site, because dune resolves
    it from this workspace before PATH, and an external tool that reads no configuration is what the
    exemption list is for; [%{name}] bound by a named dependency [(:name pp.exe)], which the action
    reaches without ever spelling the file; and the toolchain pforms, which run a compiler. A bare
    word is a tool on PATH ([python3], [diff]): not something this repository builds, so not a site.
*)
type command =
  | Runs of string  (** a literal executable path, relative to the action's working directory *)
  | Runs_dependency of string
      (** an executable dependency expansion, relative to the stanza's directory. Dune adjusts the
          expanded path under [chdir]; applying the action's cwd again changes its identity
          (gh-ocannl-982). Named dependency bindings have the same origin. *)
  | Runs_public of string
      (** the executable, by the PUBLIC name [%{bin:…}] gave. Kept apart from {!Runs} because the
          two carry the same string and mean different things: [%{bin:pkg.probe}] resolves a public
          name, [(run ./pkg.probe)] names a file, and a consumer matching an
          [(executable (public_name pkg.probe))] against the first must not accept the second
          (gh-ocannl-783, Codex P2 round 8) *)
  | External  (** a tool on PATH or in the toolchain, which this repository does not build *)
  | Unrecognized of string  (** command position this scan cannot read — reported, never ignored *)
  | Unknown_directory of string
  | Path_rewritten of string
      (** a bare command under [(setenv PATH …)]: unnameable for a REASON of its own, kept apart
          from the other unnameable programs so a check can tell them apart. Grouping them all as
          {!Unknown_directory} let a surviving [(bash …)] site answer for a dropped one (Codex P2,
          round 10). *)
(** a shell command line: not only is the program unreadable, the directory it runs in is too,
    because [cd] inside the line moves it without dune knowing (Codex P2, round 8) *)

(** Pforms naming a program that is part of the toolchain rather than of this repository.

    DATA both readers consult, not machinery either of them owns. The raw-text floor has to know
    which pforms name something this workspace provides in order to see
    [(run python3 %{dep:orchestrate.py})] at all: an external command handed a file we build, whose
    only evidence is in its ARGUMENT. What it must NOT do is re-derive {!classify_command} to find
    out — a second reader that runs the first reader's classifier is a copy, and the floor exists to
    be a second opinion. A list is inert: it says which spellings mean what, and leaves each reader
    to decide what to do about it (gh-ocannl-708). *)
let toolchain_pforms = [ "ocaml"; "ocamlc"; "ocamlopt"; "cc"; "cxx"; "make" ]

(** Pform prefixes that expand to the PATH of something dune builds or knows about in this
    workspace: [%{dep:x}] and its synonyms. Shared for the reason above. *)
let path_pforms = [ "dep"; "exe"; "path"; "file" ]

(** The pform that names a PUBLIC executable of this workspace by name rather than by path. Dune
    resolves it here before it looks at PATH, which is why it counts as ours. *)
let binary_pform = "bin"

(** How a [(test)] stanza's custom action names the test binary. *)
let test_pform = "%{test}"

(* The path AS WRITTEN, less a leading [./] that only says "here". Reducing it to a basename would
   make `%{dep:../../tools/pp.exe}` and a local `pp.exe` the same identity, and an exemption naming
   one would cover the other -- the same collapse the config scanner's duplicate-basename check
   exists to prevent (Codex P2, round 3, and #340 round 10 before it). *)
let program_path path = Option.value (String.chop_prefix path ~prefix:"./") ~default:path
let is_executable path = String.is_suffix path ~suffix:".exe"

(* An explicit RELATIVE path is not a PATH lookup. `./probe` and `../tools/probe` name something
   this repository produced, whatever their extension, and stripping the `./` before asking loses
   the one thing that distinguishes them from `python3` (Codex P2, round 8). An ABSOLUTE one names
   something the system provides -- `/usr/bin/python3` is no more ours than `python3` is (round
   18). *)
let is_absolute path =
  String.is_prefix path ~prefix:"/"
  || String.is_prefix path ~prefix:"\\"
  || (String.length path >= 2 && Char.equal path.[1] ':')

let is_explicit_path path =
  (not (is_absolute path)) && (String.is_prefix path ~prefix:"./" || String.contains path '/')

let is_path_lookup_token token =
  match pieces token with
  | [ Literal _ ] -> (not (is_absolute token)) && not (is_explicit_path token)
  | _ -> false

let classify_command ~named_deps cmd =
  let explicit = is_explicit_path cmd in
  let cmd = program_path cmd in
  match pieces cmd with
  | [ Literal path ] -> if is_executable path || explicit then Runs path else External
  | [ Pform pform ] -> (
      match String.lsplit2 pform ~on:':' with
      | Some (prefix, path) when List.mem path_pforms prefix ~equal:String.equal ->
          if is_executable path then Runs_dependency (program_path path) else Unrecognized cmd
      | Some (prefix, name) when String.equal prefix binary_pform -> Runs_public name
      | Some _ -> Unrecognized cmd
      | None -> (
          if String.equal pform "test" then Runs test_pform
          else if List.mem toolchain_pforms pform ~equal:String.equal then External
          else
            (* [./%{pp}] with [(deps (:pp pp.exe))]: the action names the dependency, not the
               file. *)
            match List.Assoc.find named_deps pform ~equal:String.equal with
            | Some paths -> (
                match List.find paths ~f:is_executable with
                | Some path -> Runs_dependency (program_path path)
                (* A binding that resolves to no executable is not evidence of an external tool: the
                   action runs whatever it binds, and this scan did not recognise it. *)
                | None -> Unrecognized cmd)
            | None -> Unrecognized cmd))
  (* Text and pforms mixed, or a pform inside a path: rather than guess where the program's name
     begins, say so. *)
  | _ -> Unrecognized cmd

(** The [(:name …)] bindings of a stanza's [(deps …)] field, with the paths each one binds.

    The paths are collected through the dependency forms that wrap them, because
    [(:runner (file probe.exe))] binds an executable as surely as [(:runner probe.exe)] does, and
    keeping only the bare atoms lost it — after which the binding looked empty and the command
    reading it looked external (Codex P2, round 6 of PR #343). *)
let named_deps_of stanza =
  let rec paths sexp =
    match sexp with
    | Sexp.Atom a -> [ a ]
    | Sexp.List (Sexp.Atom head :: rest) when List.mem path_bearing_forms head ~equal:String.equal
      ->
        List.concat_map rest ~f:paths
    | Sexp.List _ -> []
  in
  match field stanza "deps" with
  | None -> []
  | Some args ->
      List.filter_map args ~f:(function
        | Sexp.List (Sexp.Atom name :: values) when String.is_prefix name ~prefix:":" ->
            Some (String.drop_prefix name 1, List.concat_map values ~f:paths)
        | _ -> None)

(** Actions that execute a program. [dynamic-run] is here because dune runs one there too (Codex P2,
    round 3); [system] and [bash] hand a command line to a shell. *)
let program_actions = [ "run"; "dynamic-run"; "system"; "bash" ]

(** Every other head dune's action language admits, including the predicate heads that appear in a
    [(with-accepted-exit-codes …)] test. None of them executes a program of its own — they nest
    actions, move bytes around, or compare files.

    The list is here so that {!unclassified_action_heads} can report a head on neither list. Three
    review rounds found this scan missing a way to run something — a stanza kind, then a command
    spelling, then [dynamic-run] — each patched instance leaving the next one waiting. What ends
    that is the fall-through, not the third patch: dune's action vocabulary is closed and short, so
    the scan can say what it knows and fail on the rest. *)
let inert_actions =
  [
    "progn";
    "concurrent";
    "chdir";
    "setenv";
    "with-stdout-to";
    "with-stderr-to";
    "with-outputs-to";
    "with-stdin-from";
    "with-accepted-exit-codes";
    "ignore-stdout";
    "ignore-stderr";
    "ignore-outputs";
    "no-infer";
    "echo";
    "write-file";
    "cat";
    "copy";
    "copy#";
    "copy-and-add-line-directive";
    "diff";
    "diff?";
    "cmp";
    "pipe-stdout";
    "pipe-stderr";
    "pipe-outputs";
    "format-dune-file";
    "or";
    "and";
    "not";
  ]

(** What an action puts in a position where a program could be named. [Elsewhere] wraps another of
    these with the destination of a [chdir] this scan cannot resolve. *)
type command_site =
  | Program of string * string list  (** the command, and the arguments it was given *)
  | Shell of string
  | Elsewhere of string * command_site
      (** a destination this scan cannot resolve, wrapping what runs there *)
  | Unnameable of string * command_site
      (** a rewritten PATH, wrapping what runs under it: there a bare command name no longer says
          what it names *)

type stderr_capture = { variable : string; captured : bool; cleared : bool }

(* Every command an action runs, at any depth: [(with-stdout-to … (run …))], [(no-infer (progn (run
   …) …))] and the rest nest the one that matters. Each comes with the directory the process will
   run in, relative to the stanza's own: [chdir] moves it, and the configuration an OCANNL
   executable finds is the one it searches upward from THERE, not the one next to the dune file
   (Codex P2, round 6 of PR #343). *)
let rec commands_in ?(cwd = "") ?(pinned = Set.empty (module String)) ?stderr_capture sexp =
  let descend = commands_in ~cwd ~pinned ?stderr_capture in
  let nested () = match sexp with Sexp.List l -> List.concat_map l ~f:descend | _ -> [] in
  match sexp with
  | Sexp.List [ Sexp.Atom ("with-stderr-to" | "with-outputs-to"); Sexp.Atom destination; action ]
    when Option.is_some stderr_capture ->
      let scope = Option.value_exn stderr_capture in
      let captured = not (String.equal destination "%{null}") in
      commands_in ~cwd ~pinned ~stderr_capture:{ scope with captured } action
  | Sexp.List [ Sexp.Atom ("ignore-stderr" | "ignore-outputs"); action ]
    when Option.is_some stderr_capture ->
      let scope = Option.value_exn stderr_capture in
      commands_in ~cwd ~pinned ~stderr_capture:{ scope with captured = false } action
  (* A destination built out of a pform ([%{workspace_root}]) is not a path this scan can resolve,
     and treating it as a literal directory name would have the process searching from a directory
     that does not exist -- possibly landing back on the stanza's own config (Codex P2, round 12).
     Everything under it is reported as running somewhere unestablished. *)
  (* Rewriting PATH changes what a bare command name means, so nothing under it can be placed by
     reading the atom: `(setenv PATH . (run env probe))` may launch a local `probe` this scan would
     otherwise call a tool (Codex P2, round 16). Modelling the environment is not on the table;
     saying so is. *)
  | Sexp.List (Sexp.Atom "setenv" :: Sexp.Atom name :: value :: rest)
    when String.equal (String.uppercase name) "PATH" ->
      let value = match value with Sexp.Atom v -> v | _ -> "..." in
      List.concat_map rest ~f:(commands_in ~cwd ~pinned:(Set.add pinned "PATH") ?stderr_capture)
      (* The directory a nested `chdir` chose is still where the process runs; PATH says nothing
         about it (Codex P2, round 17). *)
      |> List.map ~f:(fun (inner_cwd, inner_pinned, command) ->
          let named =
            match command with
            | Program (cmd, _) -> cmd
            | Shell line -> "shell: " ^ line
            | Elsewhere (what, _) | Unnameable (what, _) -> what
          in
          ( inner_cwd,
            inner_pinned,
            Unnameable (Printf.sprintf "%s, under `(setenv PATH %s ...)`" named value, command) ))
  (* Any other `setenv` pins that variable over WHAT IT WRAPS, and nothing else: a `progn` that pins
     one branch has not pinned the run in another (gh-ocannl-749, Codex P1 round 1), and a pin
     around a helper does not protect the subject beside it (Codex P2, round 4). Carried per run
     site rather than per stanza, so both directions fall out of the same traversal. *)
  (* A value that reads the same variable back through `%{env:NAME=…}` passes the ambient value on:
     that pform declares no dependency, so the run still varies with the variable and pins nothing
     (gh-ocannl-1320, Codex P2 round 1). *)
  | Sexp.List (Sexp.Atom "setenv" :: Sexp.Atom name :: value :: rest) ->
      (* Case-insensitively: Windows environment names are (Codex P2, round 7). *)
      let reads_itself =
        List.exists (atoms value) ~f:(fun v ->
            List.exists [ "="; "}" ] ~f:(fun stop ->
                String.is_substring (String.lowercase v)
                  ~substring:(String.lowercase ("%{env:" ^ name ^ stop))))
      in
      let stderr_capture =
        Option.map stderr_capture ~f:(fun scope ->
            (* A deeper binding can undo the clear. Treat case variants as possible overrides
               because Windows folds case, but require the portable uppercase spelling to clear. *)
            if String.Caseless.equal name scope.variable || String.is_substring name ~substring:"%{"
            then
              {
                scope with
                cleared = String.equal name scope.variable && Sexp.equal value (Sexp.Atom "");
              }
            else scope)
      in
      List.concat_map rest
        ~f:
          (commands_in ~cwd
             ~pinned:(if reads_itself then pinned else Set.add pinned name)
             ?stderr_capture)
  | Sexp.List (Sexp.Atom "chdir" :: Sexp.Atom dir :: rest)
    when String.is_substring dir ~substring:"%{" ->
      List.concat_map rest ~f:descend
      |> List.map ~f:(fun (_, inner_pinned, command) ->
          let named =
            match command with
            | Program (cmd, _) -> cmd
            | Shell line -> "shell: " ^ line
            | Elsewhere (what, _) | Unnameable (what, _) -> what
          in
          (* Kept as the command it is, tagged with the destination: an unresolvable directory only
             matters for something that might read configuration there, and a PATH tool reads none
             wherever it runs (Codex P2, round 13). *)
          ( cwd,
            inner_pinned,
            Elsewhere (Printf.sprintf "%s, under `(chdir %s ...)`" named dir, command) ))
  | Sexp.List (Sexp.Atom "chdir" :: Sexp.Atom dir :: rest) ->
      List.concat_map rest ~f:(commands_in ~cwd:(in_subdir cwd dir) ~pinned ?stderr_capture)
  | Sexp.List (Sexp.Atom ("run" | "dynamic-run" | "bash" | "system") :: _)
    when Option.exists stderr_capture ~f:(fun scope -> (not scope.captured) || scope.cleared) ->
      []
  | Sexp.List (Sexp.Atom ("run" | "dynamic-run") :: Sexp.Atom cmd :: args) ->
      ( cwd,
        pinned,
        Program (cmd, List.filter_map args ~f:(function Sexp.Atom a -> Some a | _ -> None)) )
      :: nested ()
  (* A shell action hands a command line to a shell, and this scan does not parse shell. Splitting
     it on whitespace looked like reading it and was not: `if ready; then ./probe.exe; fi` yields
     `./probe.exe;`, which ends in no extension and passes for an external tool -- so the rule runs
     a test executable and the check says nothing (Codex P2, round 5). A shell line is reported
     whole instead, and as something stronger than an unreadable command: `cd ../sibling &&
     ./probe.exe` moves the working directory with no dune `chdir` to show for it, so the directory
     whose config the process will find is unknown too (round 8). *)
  | Sexp.List (Sexp.Atom ("bash" | "system") :: args) ->
      List.filter_map args ~f:(function Sexp.Atom a -> Some (cwd, pinned, Shell a) | _ -> None)
      @ nested ()
  | _ -> nested ()

(** Heads inside a stanza's [(action …)] that are on neither action list, each once. *)
let unclassified_action_heads stanza =
  (* With the directory it sits in: an unknown action may run an OCANNL program, and a `chdir`
     around it moves where that would read its configuration (Codex P2, round 18). *)
  let rec walk_action ~cwd sexp =
    match sexp with
    | Sexp.Atom _ -> []
    (* A destination built out of a pform is no directory this scan can resolve, here as much as in
       `commands_in`: taking it literally would put the site in a directory whose ancestors include
       the stanza's own, and accept the stanza-local dependency for a process running elsewhere
       (Codex P2, round 19 of PR #343). *)
    | Sexp.List (Sexp.Atom "chdir" :: Sexp.Atom dir :: rest)
      when String.is_substring dir ~substring:"%{" ->
        List.map
          (List.concat_map rest ~f:(walk_action ~cwd))
          ~f:(fun (_, head) -> (None, Printf.sprintf "%s, under `(chdir %s ...)`" head dir))
    | Sexp.List (Sexp.Atom "chdir" :: Sexp.Atom dir :: rest) ->
        List.concat_map rest ~f:(walk_action ~cwd:(in_subdir cwd dir))
    | Sexp.List (Sexp.Atom head :: args) ->
        let nested =
          (* A program action's arguments are its command line, not further actions. *)
          if List.mem program_actions head ~equal:String.equal then []
          else List.concat_map args ~f:(walk_action ~cwd)
        in
        if
          List.mem program_actions head ~equal:String.equal
          || List.mem inert_actions head ~equal:String.equal
        then nested
        else (Some cwd, head) :: nested
    | Sexp.List l -> List.concat_map l ~f:(walk_action ~cwd)
  in
  match field stanza "action" with
  | None -> []
  | Some args ->
      List.concat_map args ~f:(walk_action ~cwd:"") |> List.dedup_and_sort ~compare:Poly.compare

(** Every command site in a stanza, including commands classified as external tools. The original
    site, directory, enclosing environment pins, and classification are preserved so a closed-world
    consumer can distinguish a verified no-argument helper from an opaque launcher. *)
let classified_command_sites_with_pins_preserving_multiplicity ?stderr_capture stanza =
  let named_deps = named_deps_of stanza in
  let rec classify command =
    match command with
    | Program (cmd, args) -> (
        match classify_command ~named_deps cmd with
        (* A PATH tool is only the end of the story while it is handed nothing this repository
           builds. `env probe.exe` launches it; `diff old.exe new.exe` reads it; `env -C ../s
           probe.exe` launches it SOMEWHERE ELSE -- and dune's grammar says which of the three it is
           no more than a list of launchers would (Codex P2, rounds 12 to 14). So the strongest of
           the three is assumed: something may run, in a directory this scan cannot establish. A
           command that IS a workspace executable answers for itself, and its arguments are its
           data. *)
        | External -> (
            let handed =
              List.filter args ~f:(fun arg ->
                  match classify_command ~named_deps arg with
                  | Runs _ | Runs_dependency _ | Runs_public _ | Unrecognized _ -> true
                  | External | Unknown_directory _ | Path_rewritten _ -> false)
            in
            match handed with
            | [] -> External
            | handed ->
                Unknown_directory
                  (Printf.sprintf "%s, handed %s" cmd (String.concat ~sep:", " handed)))
        | classified -> classified)
    | Shell line -> Unknown_directory ("shell: " ^ line)
    (* Only what could read a configuration cares which directory it runs in: a PATH tool reads none
       wherever it is (Codex P2, round 13). *)
    | Elsewhere (what, command) -> (
        match classify command with External -> External | _ -> Unknown_directory what)
    (* Under a rewritten PATH no BARE literal can be trusted, including [probe.exe]: the suffix
       makes it workspace-shaped but does not stop PATH from selecting another file. A path or pform
       still names what it names (gh-ocannl-874, Codex P2 round 4). *)
    | Unnameable (what, Program (cmd, _)) when is_path_lookup_token cmd -> Path_rewritten what
    | Unnameable (what, command) -> (
        match classify command with External -> Path_rewritten what | other -> other)
  in
  let commands =
    match stderr_capture with
    | None -> commands_in stanza
    | Some variable ->
        let actions =
          match (field stanza "action", stanza) with
          | Some actions, _ -> actions
          | None, Sexp.List [ Sexp.Atom "rule"; action ] -> [ action ]
          | None, _ -> []
        in
        List.concat_map actions
          ~f:(commands_in ~stderr_capture:{ variable; captured = false; cleared = false })
  in
  List.map commands ~f:(fun (cwd, pinned, command) -> (cwd, pinned, command, classify command))

let classified_commands_with_pins_preserving_multiplicity stanza =
  List.map (classified_command_sites_with_pins_preserving_multiplicity stanza)
    ~f:(fun (cwd, pinned, _site, command) -> (cwd, pinned, command))

(** What a stanza runs from this workspace. This form preserves one entry per command site;
    consumers enforcing execution multiplicity must use it rather than the deduplicated census. *)
let executables_run_with_pins_preserving_multiplicity stanza =
  List.filter (classified_commands_with_pins_preserving_multiplicity stanza)
    ~f:(fun (_, _, command) -> match command with External -> false | _ -> true)

(** The set-like reading used by directory and dependency checks, where two identical command sites
    ask the same question. *)
let executables_run_with_pins stanza =
  executables_run_with_pins_preserving_multiplicity stanza
  |> List.dedup_and_sort ~compare:Poly.compare

(** What a stanza runs, each with the directory it runs in — the shape every caller but the runner
    machinery wants. *)
let executables_run stanza =
  List.map (executables_run_with_pins stanza) ~f:(fun (cwd, _pinned, command) -> (cwd, command))
  |> List.dedup_and_sort ~compare:Poly.compare

type kind =
  | Test  (** a [(test)] or [(tests)] stanza, which dune runs itself *)
  | Inline_tests  (** a [(library)] with an [(inline_tests)] field, ditto *)
  | Runs_executable
      (** a [(rule)] that runs an executable — where an [(executable)] stanza's dependencies have to
          live, there being no [deps] field on one *)
  | Unreadable_command
      (** a [(run …)] whose command this scan cannot place: reported, so that what it runs is
          settled by a reader rather than by silence *)
  | Unreadable_directory
      (** a shell action: the directory the process ends up in is unknown, so no dependency of this
          stanza's can be shown to be the right one *)
  | Unclassified_action
      (** an action head on neither {!program_actions} nor {!inert_actions} — it might run a
          program, so it is reported too *)

type site = {
  kind : kind;
  name : string;
  declares_config : bool;
      (** whether the deps depend on any config file at all; WHICH one had to be named is
          {!val-declared_config_paths}, since only the caller knows where configs exist *)
  declared_config_paths : string list;
  declared_ambient_paths : string list;
      (** the [ocannl_ambient] files the same deps depend on, as written (gh-ocannl-1149) *)
  depends_on_universe : bool;  (** whether the same deps include [(universe)] (gh-ocannl-1149) *)
  isolating_sandbox : bool;
      (** whether the same deps run the action in a sandbox that ISOLATES it:
          {!val-isolating_sandbox} (gh-ocannl-1359) *)
  declares_backend : bool;
      (** whether THE DEPS THIS SITE RUNS UNDER declare [(env_var OCANNL_BACKEND)] — read from the
          same field as {!declares_config}, and for the same reason. A stanza can carry dependency
          fields that the action does not run under: an inline-test library's own
          [(preprocessor_deps …)] is not [(inline_tests (deps …))], and a declaration in the former
          leaves the test action just as undeclared as none at all while looking, to anything that
          searches the stanza as a whole, exactly like a declaration (Codex P2, round 3). Scoping it
          per site is what keeps that answer tied to the thing dune will actually rerun. *)
  path_rewritten : bool;
      (** whether this site is a program the walk refuses to name because [(setenv PATH …)] decides
          what it resolves to — as opposed to the other reasons a site can be unnameable, which a
          caller must be able to tell apart (Codex P2, round 10). *)
  executables : string list;
      (** for a {!Runs_executable} site, the executables it covers, each as {!classify_command}
          named it — the identities kept apart, rather than the display [name] that joins them with
          ", ". A caller matching sites against executables must read them from here: recovering
          them by splitting [name] loses a path that itself contains a comma (Codex P2, round 2).
          Empty for every other kind. *)
  test_names : string list;
      (** for a {!Test} site, the structured member names from {!names_of} (one for [(test)], each
          member for [(tests)]) — kept apart from the display [name] that joins them with ", ",
          mirroring {!executables} (gh-ocannl-3030). Empty for every other kind. *)
  subdir : string;
  cwd : string;
}
(** [subdir] is the directory the stanza applies to, relative to the dune file's own: empty at the
    top level, and the path a [(subdir …)] wrapper names inside one. A wrapped stanza runs
    elsewhere, so it is that directory's config it needs — test/operations/dune configures
    test/operations/config this way.

    [cwd] is the directory the process runs in, relative to the stanza's: empty unless a [chdir]
    moved it. The two compose — [in_subdir subdir cwd] is the directory whose configuration the
    executable will actually find, and the one that has to have one. *)

(* [(subdir <dir> <stanza>…)] applies its body to another directory. Descending into it is what
   keeps its stanzas subject to the same rules; ignoring it would drop them silently, which is the
   one thing this scan must not do. *)
let rec walk dir stanzas ~f =
  List.concat_map stanzas ~f:(fun stanza ->
      match stanza with
      | Sexp.List (Sexp.Atom "subdir" :: Sexp.Atom sub :: body) -> walk (in_subdir dir sub) body ~f
      | stanza -> f dir stanza)

let kind_name = function
  | Test -> "test"
  | Inline_tests -> "inline tests"
  | Runs_executable -> "rule running"
  | Unreadable_command -> "rule whose command this scan cannot read:"
  | Unreadable_directory -> "rule whose working directory this scan cannot establish:"
  | Unclassified_action -> "rule with an action this scan cannot place:"

(** Stanza heads that carry an action, so one of them may run a test executable. [alias] is here for
    the same reason [rule] is: it took an [action] field before dune 2.0, and it can still depend on
    an executable. *)
let action_heads = [ "rule"; "alias" ]

(** Stanza heads classified as running no test executable. Declaring things to build ([executable],
    [ocamllex]), placing files ([copy_files], [install]), or describing the directory ([env],
    [dirs]) — none of them run anything of their own.

    The list exists so that {!unclassified_heads} can report what is on neither list. A head nobody
    has classified might carry an action, and passing over it in silence is the failure this whole
    scan exists to end (Codex P2, round 1 of PR #343) — [cram] is the live example: dune runs cram
    tests, this repository has none, and the day one appears the scan says so rather than counting
    it as nothing. *)
let inert_heads =
  [
    "executable";
    "executables";
    "copy_files";
    "copy_files#";
    "install";
    "env";
    "dirs";
    "data_only_dirs";
    "vendored_dirs";
    "include_subdirs";
    "documentation";
    "ocamllex";
    "ocamlyacc";
    "menhir";
    "toplevel";
    "deprecated_library_name";
  ]

type raw_stanza = {
  raw_head : string;  (** the atom the stanza opens with *)
  raw_inline_tests : bool;  (** whether it has an [(inline_tests …)] field of its own *)
  raw_unnameable : string list;
      (** the directories of the bare commands the stanza runs under a [(setenv PATH …)] — each one
          a program the walk refuses to name for that reason, and so a site it must have placed
          carrying {!site.path_rewritten}. *)
  raw_subdir : string;
      (** the directory the stanza's [(subdir …)] nesting puts it in — where dune runs what it
          declares, and so where the config is resolved from. [""] for a top-level stanza. *)
  raw_runs : (string * string) list;
      (** the executables it runs, each with the directory the process ends up in — the stanza's
          [(subdir …)] composed with the [chdir] actions around the command, which is the directory
          whose config the executable will find. Deduplicated within the stanza, since {!sites}
          reports one site per distinct executable per directory, and named as {!classify_command}
          names a [Runs]. *)
  raw_test_cwds : string list;
      (** for a [test]/[tests] stanza, the directories its own binary runs in: one per [chdir]
          branch running [%{test}], and [[""]] composed with the subdirectory when the stanza has no
          custom action — which is how {!sites} counts its [Test] sites, one per directory. Empty
          for every other head. *)
  raw_opaque : string list;
      (** what the stanza demonstrably runs and this reader will not name: the command line of a
          [(bash …)] or [(system …)] action, which it does not parse; a command sitting under a
          [(chdir %{…} …)] whose destination it cannot resolve; and a command it cannot name handed
          something this workspace provides, which the walk reads as a program that may run
          somewhere it cannot establish (gh-ocannl-708). Recorded rather than dropped — THAT
          something runs is the whole of what gh-ocannl-659's per-stanza floor asks, and none of the
          three can be placed any further without parsing shell, resolving a pform, or deciding
          which of `env probe.exe` and `diff old.exe new.exe` is a launcher (gh-ocannl-690).

          Carried without a directory, deliberately. {!sites} places each of these as an
          [Unreadable_directory] site precisely BECAUSE the directory is unknown, so a per-directory
          floor built on them would be holding the walk's refusal to guess against this reader's
          guess. Only the per-stanza floor consumes them. *)
}
(** One stanza as a SECOND reader sees it. *)

(* One thing a stanza's actions run, as this reader sees it before deciding what to record of it. A
   variant rather than the tuple this used to be, because the two shapes gh-ocannl-690 added carry
   weaker evidence than a placed command does: a [(run …)] answers "what, and where", while a shell
   line answers only "something". *)
type raw_ran =
  | Raw_command of {
      cwd : string;  (** where the process ends up, when that is knowable *)
      token : string;  (** the command position, as written *)
      args : string list;
          (** the atoms the command was handed, as written. A command this reader cannot name is not
              the end of the story while one of them names something this workspace provides:
              [(run python3 %{dep:orchestrate.py})] runs a file we build, and the walk places a site
              for exactly that reading (gh-ocannl-708). *)
      under_path : bool;  (** whether a [(setenv PATH …)] encloses it *)
      unresolved : string option;
          (** [Some dir] when a [(chdir dir …)] whose destination holds a pform encloses it, which
              makes [cwd] a fiction — the command is still evidence that something runs *)
    }
  | Raw_opaque of string  (** something runs here and this reader will not say what *)

(* The raw reading of ONE stanza, lifted out of {!raw_stanzas} so that a caller holding a stanza can
   ask this reader about THAT stanza rather than about a whole file. {!raw_stanzas} is this over a
   document; gh-ocannl-659's floor pairs it with the walk stanza by stanza, which needs both
   classifiers reachable from one place (Codex P2, round 2).

   Sharing the traversal costs nothing this module was protecting: the independence it documents
   lives in the CLASSIFICATION -- how a stanza is decided to run something -- and that is still two
   separate pieces of machinery, answering the same question from different sides. *)

(** [raw_stanzas content] reads [content] as a second opinion on {!sites}: the stanzas it declares,
    with what each of them runs and where.

    This is the independent floor the checks are held to. A check phrased in terms of {!sites}
    cannot notice that walk going blind — a stanza it stops recognising looks exactly like a stanza
    that is not there — so the numbers it reports need a source that cannot go blind with it.

    {2 Where the independence lies, and where it deliberately does not}

    In the CLASSIFICATION, not in the parsing. What can go blind is {!sites}' own machinery — its
    traversal, {!executables_run}, {!classify_command} — and none of that is shared here: this
    module answers the same questions with its own small traversal, so a regression in one shows up
    as a disagreement with the other.

    The LEXING is not re-derived, and an earlier version of this reader that did re-derive it is why
    the point is worth stating. Dune's syntax has quoted atoms, comments, and whitespace wherever an
    atom may begin — and a hand-rolled scan of the raw text got each of those wrong in turn, in one
    position after another, every mistake either failing a correct scan or silently covering
    nothing. That is this module's own opening lesson, arrived at from the other side: an
    approximation of a grammar has no natural stopping point. So the text is PARSED, by the same
    reader dune's own syntax admits, and only the meaning is worked out here.

    {2 Agreeing with the walk about scope}

    Independent, but not free to disagree about what it is looking at:

    - STANZA POSITION. A stanza is a top-level form, or one inside a [(subdir …)], recursively.
      [(env (test (flags …)))] declares a build PROFILE named [test], and {!sites} rightly makes no
      test site of it. [inline_tests] counts only as a direct field of its stanza.
    - WHAT RUNS THINGS. Only [test], [tests] and the {!action_heads} — a [(run …)] under a library's
      [(preprocess …)] is a build-time action that {!sites} makes no site of.
    - WHERE IT RUNS. [(subdir …)] and [(chdir …)] both move the process, and {!sites} emits one site
      per resulting directory because each resolves a different config. The two compose through
      {!in_subdir}, and what is recorded here is the composition, ready to compare against
      [in_subdir site.subdir site.cwd].
    - WHAT CANNOT BE RESOLVED. Under a [chdir] whose destination holds a pform neither reader can
      say where the process runs: the walk emits an {!Unreadable_directory} site carrying no
      executables, and this one records the command in {!raw_stanza.raw_opaque} — tagged rather than
      dropped, since THAT something runs there is what the per-stanza floor rests on. A command that
      is external wherever it runs is passed over by both, the walk placing no site for it either.
    - IDENTITY. Commands are recognised as {!classify_command} recognises them, [(:name …)] bindings
      included, and normalised to the same string.

    What it still declines to NAME is a [(bash …)] or [(system …)] command line, and an external
    command handed something this workspace provides: the text does not say what those run. Both are
    recorded as running something unnamed, which is the whole of what the per-stanza floor asks of
    them. Where it under-reports it does so knowingly: a floor may under-claim, and then holds a
    weaker statement about that one stanza, but may never over-claim, which would report a hole in a
    correct scan. *)
let raw_stanza_of =
  let counted_heads = "test" :: "tests" :: action_heads in
  let test_heads = [ "test"; "tests" ] in
  (* Every `(:name …)` the stanza binds, with the first executable it names -- the binding may wrap
     its path in a dependency form, and it is found wherever in the stanza it sits. *)
  (* A binding's paths, the way [named_deps_of] reads them: atoms, and the forms that CARRY paths.
     Descending into any form instead would take `(:runner (alias fake.exe) (file real.exe))` for
     the alias -- which dune does not run and the walk does not name (Codex P2, round 9). *)
  let rec first_executable sexp =
    match sexp with
    | Sexp.Atom a when is_executable a -> Some (program_path a)
    | Sexp.Atom _ -> None
    | Sexp.List (Sexp.Atom head :: rest) when List.mem path_bearing_forms head ~equal:String.equal
      ->
        List.find_map rest ~f:first_executable
    | Sexp.List _ -> None
  in
  (* And only from the stanza's own `deps` field, which is the only place [named_deps_of] looks. *)
  let bindings_of fields =
    match
      List.find_map fields ~f:(function
        | Sexp.List (Sexp.Atom "deps" :: args) -> Some args
        | _ -> None)
    with
    | None -> []
    | Some args ->
        List.filter_map args ~f:(function
          | Sexp.List (Sexp.Atom name :: values)
            when String.is_prefix name ~prefix:":" && String.length name > 1 -> (
              match List.find_map values ~f:first_executable with
              | Some path -> Some (String.drop_prefix name 1, path)
              | None -> None)
          | _ -> None)
  in
  (* The program a command token names, mirroring [classify_command] for the spellings the stanza
     itself settles: a `.exe`, any explicit relative path (`./probe` is ours whatever its
     extension), the pforms naming a path in this workspace, and a `%{name}` the deps bind. *)
  let program ~bindings token =
    let bare = program_path token in
    match String.chop_prefix bare ~prefix:"%{" with
    | None when String.is_substring bare ~substring:"%{" -> None
    | None ->
        if is_executable token || is_explicit_path token then Some (program_path token) else None
    | Some rest -> (
        match String.chop_suffix rest ~suffix:"}" with
        | None -> None
        | Some inner -> (
            match String.lsplit2 inner ~on:':' with
            | Some (prefix, path) when List.mem path_pforms prefix ~equal:String.equal ->
                if is_executable path then Some (program_path path) else None
            | Some (prefix, name) when String.equal prefix binary_pform -> Some name
            | Some _ -> None
            | None -> List.Assoc.find bindings inner ~equal:String.equal))
  in
  (* A command name PATH decides the meaning of: no pform and no explicit path to read it off. An
     [.exe] suffix makes the name workspace-shaped but does not stop PATH from selecting another
     file. Under a rewritten PATH the walk refuses to vouch for such a name, so it places a site for
     it wherever it runs -- which is what the [raw_unnameable] floor and the opaque one both rest
     on, so they read one predicate rather than restating it. *)
  let is_bare_name cmd =
    (not (String.is_substring cmd ~substring:"%{"))
    && (not (is_absolute cmd))
    && not (is_explicit_path cmd)
  in
  (* Whether a command-line word names something this workspace provides, as far as the RAW TEXT can
     tell: a `.exe`, an explicit relative path, or a pform that is not one of the toolchain's.

     This is what lets the floor see a command it cannot NAME running something of ours -- `(run
     python3 %{dep:orchestrate.py})`, and `env -C ../sibling ./probe.exe` in the same shape. The
     walk reaches the same stanzas by asking {!classify_command} about every argument; this asks a
     coarser question of the text, and shares only the LISTS the answer is written in
     ({!toolchain_pforms} first among them, which is what keeps `(run tool %{ocaml})` invisible to
     both). Coarser is the safe direction: a floor may under-claim -- it then holds a weaker
     statement about that one stanza -- and may not over-claim, which would report a hole in a
     correct scan. The `%{…}` boundaries are dune's own delimiters and are read with {!pieces}, the
     way {!is_explicit_path} and {!is_executable} are already read from one place: what stays apart
     between the two readers is the judgement, not the lexing. *)
  let names_workspace_file arg =
    is_executable arg || is_explicit_path arg
    || List.exists (pieces arg) ~f:(function
      | Literal _ -> false
      | Pform pform ->
          let head =
            match String.lsplit2 pform ~on:':' with Some (head, _) -> head | None -> pform
          in
          not (List.mem toolchain_pforms head ~equal:String.equal))
  in
  (* Every command the stanza runs, with the directory it runs in. Its own traversal, deliberately:
     this is the question [executables_run] answers, and answering it twice is the point. *)
  let rec commands ~cwd ~unresolved ~under_path sexp =
    match sexp with
    | Sexp.Atom _ -> []
    (* `(setenv PATH …)` changes what a BARE command name resolves to, so the walk stops vouching
       for where such a program runs. Descending through it as an ordinary form would lose that
       (Codex P2, round 9); what is beneath it is marked instead. *)
    | Sexp.List (Sexp.Atom "setenv" :: Sexp.Atom name :: _value :: rest)
      when String.equal (String.uppercase name) "PATH" ->
        List.concat_map rest ~f:(commands ~cwd ~unresolved ~under_path:true)
    | Sexp.List (Sexp.Atom "chdir" :: Sexp.Atom dir :: rest) ->
        if String.is_substring dir ~substring:"%{" then
          List.concat_map rest ~f:(commands ~cwd ~unresolved:(Some dir) ~under_path)
        else List.concat_map rest ~f:(commands ~cwd:(in_subdir cwd dir) ~unresolved ~under_path)
    (* A shell action hands a command line to a shell, and this reader parses shell no more than
       [commands_in] does -- splitting it on whitespace would be reading it, and reading it wrong.
       What the text does say is that the stanza runs SOMETHING, which is the whole of what the
       per-stanza floor asks; before gh-ocannl-690 it said nothing, and a stanza running its test
       through `bash` had no floor under it at all. The arguments are that command line rather than
       nested actions, so the traversal stops here. *)
    | Sexp.List (Sexp.Atom (("bash" | "system") as action) :: args) ->
        List.filter_map args ~f:(function
          | Sexp.Atom line -> Some (Raw_opaque (Printf.sprintf "(%s %s)" action line))
          | _ -> None)
    (* Kept whatever encloses it: what an unresolvable `chdir` costs is the DIRECTORY, and
       [of_stanza] is where that decides which list the command lands in. *)
    | Sexp.List (Sexp.Atom ("run" | "dynamic-run") :: Sexp.Atom cmd :: args) ->
        let args = List.filter_map args ~f:(function Sexp.Atom a -> Some a | _ -> None) in
        [ Raw_command { cwd; token = cmd; args; under_path; unresolved } ]
    | Sexp.List l -> List.concat_map l ~f:(commands ~cwd ~unresolved ~under_path)
  in
  let of_stanza ~subdir sexp =
    match sexp with
    | Sexp.Atom _ | Sexp.List [] | Sexp.List (Sexp.List _ :: _) -> []
    | Sexp.List (Sexp.Atom head :: fields) ->
        let inline =
          List.exists fields ~f:(function
            | Sexp.List (Sexp.Atom "inline_tests" :: _) -> true
            | _ -> false)
        in
        let ran =
          if List.mem counted_heads head ~equal:String.equal then
            commands ~cwd:subdir ~unresolved:None ~under_path:false sexp
          else []
        in
        let bindings = bindings_of fields in
        (* What this reader can place: everything but the shell lines and what an unresolvable
           `chdir` moved. Both of those are evidence that something runs and no evidence of WHERE,
           so letting them through here would put a fabricated directory into the per-directory
           floors `config_dep_completeness` builds out of [raw_runs] and [raw_unnameable]. *)
        let placed =
          List.filter_map ran ~f:(function
            | Raw_command { cwd; token; under_path; unresolved = None; _ } ->
                Some (cwd, token, under_path)
            | Raw_command _ | Raw_opaque _ -> None)
        in
        let is_test = List.mem test_heads head ~equal:String.equal in
        let test_cwds =
          if not is_test then []
          else
            match
              List.filter_map placed ~f:(fun (cwd, cmd, _) ->
                  (* `./%{test}` is the test binary too: the `./` says only "here". *)
                  if String.equal (program_path cmd) test_pform then Some cwd else None)
            with
            | [] -> [ subdir ]
            | cwds -> List.dedup_and_sort cwds ~compare:String.compare
        in
        [
          {
            raw_head = head;
            raw_inline_tests = inline;
            raw_subdir = subdir;
            raw_runs =
              List.filter_map placed ~f:(fun (cwd, cmd, under_path) ->
                  if under_path && is_bare_name cmd then None
                  else if String.equal (program_path cmd) test_pform then None
                  else
                    match program ~bindings cmd with Some path -> Some (cwd, path) | None -> None)
              |> List.dedup_and_sort ~compare:(fun (c1, e1) (c2, e2) ->
                  match String.compare c1 c2 with 0 -> String.compare e1 e2 | n -> n);
            raw_test_cwds = test_cwds;
            (* A bare name under `(setenv PATH …)`: the only shape whose site the walk is certain to
               make {!Unreadable_directory}, since a command it CAN name stays a [Runs] even there.
               Deduplicated by (directory, command), which is how the walk's own sites collapse. *)
            raw_unnameable =
              List.filter_map placed ~f:(fun (cwd, cmd, under_path) ->
                  if under_path && is_bare_name cmd then Some (cwd, cmd) else None)
              |> List.dedup_and_sort ~compare:Poly.compare
              |> List.map ~f:fst;
            raw_opaque =
              (* An unresolvable `chdir` costs the DIRECTORY and nothing else, so it tags whatever
                 it encloses rather than replacing it. *)
              (let where unresolved what =
                 match unresolved with
                 | None -> what
                 | Some dir -> Printf.sprintf "%s, under `(chdir %s ...)`" what dir
               in
               List.filter_map ran ~f:(function
                 | Raw_opaque what -> Some what
                 (* Under an unresolvable `chdir` what is lost is the DIRECTORY, not the evidence
                    that something runs -- and evidence from two enclosing forms must not cancel
                    out. Several things can supply it: a command this reader could otherwise name, a
                    bare name under a rewritten PATH, which the walk places a site for precisely
                    because PATH may point it at a workspace executable, and a command handed
                    something of ours. Reading only the first left a command enclosed by BOTH with
                    no floor under it, in either nesting order (Codex P2, round 1 of PR #422). *)
                 | Raw_command { token; args; unresolved; under_path; _ } -> (
                     match program ~bindings token with
                     (* A named command is already in [raw_runs] where its directory is known; only
                        an unresolvable `chdir` moves it here. *)
                     | Some exe -> Option.map unresolved ~f:(fun dir -> where (Some dir) exe)
                     (* The test binary is the stanza's own, and [raw_test_cwds] is where it is
                        floored -- with the directory it runs in, which is more than this list can
                        carry. *)
                     | None when String.equal (program_path token) test_pform -> None
                     | None -> (
                         if under_path && is_bare_name token then
                           (* Likewise [raw_unnameable], which carries the directory when there is
                              one. *)
                           Option.map unresolved ~f:(fun dir ->
                               Printf.sprintf "%s, under `(setenv PATH ...)` and `(chdir %s ...)`"
                                 token dir)
                         else
                           (* gh-ocannl-708: a command this reader cannot name, handed something
                              this workspace provides. The walk reads that as a program that may
                              run, in a directory it cannot establish -- `env -C ../sibling
                              ./probe.exe` is the shape that makes it more than a tool reading our
                              files -- and places a site accordingly. A PATH tool handed nothing of
                              ours stays invisible to both readers. *)
                           match List.filter args ~f:names_workspace_file with
                           | handed when not (List.is_empty handed) ->
                               Some
                                 (where unresolved
                                    (Printf.sprintf "%s, handed %s" token
                                       (String.concat ~sep:", " handed)))
                           (* Or spelled, in command position, as something out of this workspace
                              that this reader cannot resolve to a program: `%{dep:x.py}` names a
                              file we build without naming an executable. *)
                           | _ ->
                               if names_workspace_file token then
                                 Some
                                   (where unresolved
                                      (Printf.sprintf "%s, itself named out of this workspace" token))
                               else None))))
              |> List.dedup_and_sort ~compare:String.compare;
          };
        ]
  in
  fun ~subdir sexp -> of_stanza ~subdir sexp

(** Whether the raw reader thinks this stanza runs something — the floor's side of "is this stanza
    subject to the backend rule", kept in ONE place so a caller cannot drift from it.

    Deliberately a lower bound, and safe to be one — but a lower bound over what a stanza RUNS, not
    over what this reader can name. It reads [run] and [dynamic-run] commands, [bash] and [system]
    actions, and commands under a [chdir] it cannot resolve; the last two it can only report as
    {!raw_stanza.raw_opaque}, and that is enough, because the question here is whether the stanza is
    subject to the rule and not which program answers for it (gh-ocannl-690).

    What still passes it by is an action head nobody has classified and which encloses no [(run …)]:
    {!sites_of_stanza} places an {!Unclassified_action} site where this reader, which knows [run]
    and the shell actions by name, sees nothing at all. Under-claiming is harmless exactly as long
    as the comparison is made STANZA BY STANZA: it weakens the floor for that stanza alone. Compared
    in aggregate it is not harmless at all — a stanza the walk counts and this reader does not
    contributes slack that hides a DIFFERENT stanza dropping out of enforcement (Codex P2, round 2).
*)
let raw_runs_something r =
  (not (List.is_empty r.raw_runs))
  || (not (List.is_empty r.raw_test_cwds))
  || r.raw_inline_tests
  || (not (List.is_empty r.raw_unnameable))
  || not (List.is_empty r.raw_opaque)

let raw_stanzas content =
  (* Parsed rather than scanned. [sites] has already refused any file the two readers disagree
     about, so what arrives here is a file both read the same way. *)
  let parsed = Sexplib.Sexp.scan_sexps (Lexing.from_string content) in
  (* A `(subdir …)` holds stanzas, and the directory it names is where they run. *)
  let rec walk_stanzas ~subdir sexp =
    match sexp with
    | Sexp.List (Sexp.Atom "subdir" :: Sexp.Atom dir :: rest) ->
        raw_stanza_of ~subdir sexp
        @ List.concat_map rest ~f:(walk_stanzas ~subdir:(in_subdir subdir dir))
    | sexp -> raw_stanza_of ~subdir sexp
  in
  List.concat_map parsed ~f:(walk_stanzas ~subdir:"")

(** Every place ONE stanza runs a test executable, given the directory a [(subdir …)] nesting puts
    it in. {!sites} is this over a whole file; a caller that needs to ask a stanza something else at
    the same time — gh-ocannl-659 asks what comments sit inside it — walks the file itself and calls
    this per stanza, rather than re-deriving what counts as a site. *)
let sites_of_stanza subdir stanza =
  let deps () = field stanza "deps" in
  let site ?(cwd = "") ?deps:(deps_field = deps ()) ?(executables = []) ?(test_names = [])
      ?(path_rewritten = false) kind name =
    [
      {
        kind;
        name;
        declares_config = not (List.is_empty (declared_config_paths deps_field));
        declared_config_paths = declared_config_paths deps_field;
        declared_ambient_paths = declared_config_paths ~name:ambient_file deps_field;
        depends_on_universe = depends_on_universe deps_field;
        isolating_sandbox = isolating_sandbox deps_field;
        declares_backend = declares_env_var deps_field backend_env_var;
        path_rewritten;
        executables;
        test_names;
        subdir;
        cwd;
      };
    ]
  in
  let stanza_name () = String.concat ~sep:", " (names_of stanza) in
  (* Everything a stanza's actions run, each with the directory it runs in. A `(test)` may carry a
     custom action, so this serves both branches; the difference is only WHICH of the commands is
     the test itself. *)
  let run = executables_run stanza in
  let sites_for ~is_test =
    List.map run ~f:fst
    |> List.dedup_and_sort ~compare:String.compare
    |> List.concat_map ~f:(fun cwd ->
        let for_cwd f =
          List.filter_map run ~f:(fun (c, command) ->
              if String.equal c cwd then f command else None)
        in
        let exes =
          for_cwd (function
            (* In a test stanza, `%{test}` is the test binary itself, reported as the Test site
               rather than as something the action also runs. *)
            | Runs name when is_test && String.equal name test_pform -> None
            (* A public-name run launches a program exactly as a path does; only a CONSUMER matching
               it against a declared executable has to tell the two apart. *)
            | Runs name | Runs_dependency name | Runs_public name -> Some name
            | _ -> None)
        in
        let unreadable = for_cwd (function Unrecognized cmd -> Some cmd | _ -> None) in
        let unlocatable = for_cwd (function Unknown_directory cmd -> Some cmd | _ -> None) in
        let rewritten = for_cwd (function Path_rewritten cmd -> Some cmd | _ -> None) in
        (if List.is_empty exes then []
         else site ~cwd ~executables:exes Runs_executable (String.concat ~sep:", " exes))
        @ List.concat_map unreadable ~f:(fun cmd -> site ~cwd Unreadable_command cmd)
        @ List.concat_map unlocatable ~f:(fun cmd -> site ~cwd Unreadable_directory cmd)
        @ List.concat_map rewritten ~f:(fun cmd ->
            site ~cwd ~path_rewritten:true Unreadable_directory cmd))
  in
  match head stanza with
  | Some ("test" | "tests") ->
      (* Where the TEST runs, which is where its own command runs -- not where a helper in the same
         action happens to be sent (Codex P2, round 10). With no custom action, dune runs it in the
         stanza's directory. *)
      let test_cwds =
        List.filter_map run ~f:(function
          | cwd, Runs name when String.equal name test_pform -> Some cwd
          | _ -> None)
        |> List.dedup_and_sort ~compare:String.compare
      in
      let test_cwds = if List.is_empty test_cwds then [ "" ] else test_cwds in
      let test_names = names_of stanza in
      List.concat_map test_cwds ~f:(fun cwd -> site ~cwd ~test_names Test (stanza_name ()))
      @ sites_for ~is_test:true
  | Some "library" -> (
      match field stanza "inline_tests" with
      | None -> []
      | Some inline -> site ~deps:(field_in inline "deps") Inline_tests (stanza_name ()))
  | Some h when List.mem action_heads h ~equal:String.equal ->
      (* One site per directory the rule runs something in: what each needs is that directory's
         config, declared by the path that reaches it from here. *)
      sites_for ~is_test:false
      @ List.concat_map (unclassified_action_heads stanza) ~f:(function
        | Some cwd, head -> site ~cwd Unclassified_action head
        | None, what -> site Unreadable_directory what)
  | _ -> []

(** Every place in [content] that runs a test executable.

    An [(executable)] stanza is not one: it declares something to build, and dune runs it only where
    a rule says so — which is why a diagnostic executable such as [bench_circles_step] or a tutorial
    such as [gpt2_generate] needs no exemption from the check built on this. It is structurally not
    a site, rather than a name on a list someone has to keep true.

    What a rule runs is read from the command position of its [run] actions, in every spelling
    {!classify_command} places — and a command it cannot place becomes an {!Unreadable_command}
    site, which the caller fails on. *)
let sites content = walk "" (stanzas content) ~f:sites_of_stanza

(** Stanza heads in [content] that {!sites} has no classification for, each once. The caller fails
    on them: see {!inert_heads} for why silence is not an option here. *)
let unclassified_heads content =
  walk "" (stanzas content) ~f:(fun _subdir stanza ->
      match head stanza with
      | Some h
        when List.mem action_heads h ~equal:String.equal
             || List.mem inert_heads h ~equal:String.equal
             || List.mem [ "test"; "tests"; "library"; "subdir" ] h ~equal:String.equal ->
          []
      | Some h -> [ h ]
      (* A bare atom or a list that does not start with one is not a stanza dune would accept, so it
         is reported the same way rather than passed over. *)
      | None -> [ "<not a stanza>" ])
  |> List.dedup_and_sort ~compare:String.compare

(** Stanzas that override command resolution for a whole directory: PATH bindings and
    [(env (_ (binaries …)))] mappings.

    There a bare command name may resolve to something this repository builds, so every
    classification that reads one off an atom is unreliable -- and unlike the action-local
    [(setenv PATH …)], the effect reaches other dune files, since an [env] stanza applies to
    subdirectories too. A [binaries] mapping poses the same problem without spelling PATH.
    [path_rewriting_stanza_scopes] retains the [(subdir …)] placement so a caller can refuse exactly
    the affected directory tree; [path_rewriting_stanzas] is the older head-only census used by
    checks that reject every occurrence. This repository has no [env] stanza at all, and the day one
    overrides command resolution those checks say so rather than quietly reading bare names as tools
    (Codex P2, round 17 of PR #343; PR #623 rounds 12-13). *)
let path_rewriting_stanza_scopes content =
  (* The NAME position of an `env-vars` binding, not any atom in the stanza: setting some other
     variable to the literal value `PATH` rewrites nothing. `binaries` is itself a command lookup
     override (Codex P2, round 18 of PR #343; round 13 of PR #623). *)
  let rec overrides_resolution sexp =
    match sexp with
    | Sexp.List (Sexp.Atom "env-vars" :: bindings) ->
        List.exists bindings ~f:(function
          | Sexp.List (Sexp.Atom name :: _) -> String.equal (String.uppercase name) "PATH"
          | _ -> false)
    | Sexp.List (Sexp.Atom "binaries" :: _) -> true
    | Sexp.List l -> List.exists l ~f:overrides_resolution
    | Sexp.Atom _ -> false
  in
  walk "" (stanzas content) ~f:(fun subdir stanza ->
      match head stanza with Some "env" when overrides_resolution stanza -> [ subdir ] | _ -> [])
  |> List.dedup_and_sort ~compare:String.compare

let path_rewriting_stanzas content =
  path_rewriting_stanza_scopes content
  |> List.map ~f:(fun _subdir -> "env")
  |> List.dedup_and_sort ~compare:String.compare

(** The directories this dune file materializes the shared configuration into with a
    [(copy_files …ocannl_config)] stanza, relative to its own as in {!site}. The other way for a
    directory to have one is a file checked in next to the dune file, which this cannot see and the
    caller supplies. *)
let config_copy_dirs content =
  walk "" (stanzas content) ~f:(fun subdir stanza ->
      match head stanza with
      (* [copy_files#] is the preprocessing spelling of the same stanza. A wildcard is read as
         possibly matching the config: this decides where a config EXISTS, so guessing wide only
         risks accepting a directory that has one by another route, while guessing narrow would
         reject a correctly configured one (Codex P2, round 12). *)
      | Some ("copy_files" | "copy_files#")
        when List.exists (atoms stanza) ~f:(fun atom ->
                 glob_could_match (Stdlib.Filename.basename atom) ~name:config_file) ->
          [ subdir ]
      | _ -> [])

(** The sources this dune file's [(copy_files …)] stanzas could copy a file called [name] from: the
    directory each copies into, relative to the dune file's own as in {!config_copy_dirs}, with the
    source as written, relative to that directory. A wildcard source is reported as written, so a
    caller comparing sources sees it match nothing. *)
let copy_sources content ~name =
  walk "" (stanzas content) ~f:(fun subdir stanza ->
      match head stanza with
      | Some ("copy_files" | "copy_files#") ->
          List.filter_map (atoms stanza) ~f:(fun atom ->
              if glob_could_match (Stdlib.Filename.basename atom) ~name then Some (subdir, atom)
              else None)
      | _ -> [])

(** {1 The backend marker (gh-ocannl-659)}

    [env_var_deps] (gh-ocannl-628) checks that a stanza declaring one spelling of an ambient
    variable declares both. What it could not see is a stanza declaring NEITHER: a backend-sensitive
    test added with no [(env_var OCANNL_BACKEND)] at all is invisible to a pairing check, and dune
    then serves the previous backend's output as a pass under [OCANNL_BACKEND=cuda dune build @…] —
    the exact failure the declaration exists to prevent.

    The rule that closes it is an exclusive or, over every stanza that runs an executable: either
    the stanza declares [(env_var OCANNL_BACKEND)], or it carries a marker comment saying which
    backend it is pinned to — or none at all — and why. Both absent is the hole; both present is
    contradictory intent, since a stanza that names its backend has nothing to invalidate on.

    The marker is a COMMENT, in place, rather than a line in a central list. A central per-stanza
    list is a churn and conflict magnet (the gh-ocannl-665 lesson), and — the reason that decides it
    — the next author copies the stanza next to the one they are writing, so the teaching text has
    to live there rather than in a file they will never open (the recurrence mechanism gh-ocannl-668
    diagnosed). *)

(* [backend_env_var] and [declares_env_var] are defined up with [declared_config_paths]: the
   declaration is read from a site's own dependency field, so it has to be available where a site is
   built. *)

(** What makes a comment a marker rather than prose. Distinctive enough that a check can also ask
    whether every occurrence of it in a dune file became a marker, which is how a misplaced or
    misspelled one is caught rather than silently reading as no marker at all. *)
let marker_sentinel = "ocannl-backend:"

(** The words the marker admits in the backend position.

    [none] says the run does not depend on the configured backend AT ALL — usually because it links
    none, and sometimes because it links one and reaches no context. It is about the RUN, not the
    link line, since what the declaration protects is the output: a test that links [ocannl] for its
    DSL modules and calls a parser has nothing for [OCANNL_BACKEND] to invalidate.

    The rest are the backends OCANNL has, for a stanza that NAMES one instead of selecting it.
    Adding a backend adds a word here — and a marker naming a word that is not one of these fails,
    which is the point: [; ocannl-backend: metl -- …] would otherwise read as a truthful exemption.

    Kept as text rather than taken from [Backends.get_backend] on purpose: the scanning tests link
    [arrayjit.utils] and the source scanners, and pulling the whole backend closure — Metal and CUDA
    bindings included — into a check that reads dune files would trade a six-word list for a link
    line that has to resolve on every platform.

    That leaves a restatement, and a restatement nothing relates to its original goes stale in the
    worse direction: a backend added here would make the TRUTHFUL marker for it fail as malformed,
    whose remedy is to reach for [none] — a lie this grammar accepts. So the relationship is
    asserted where the link cost is already paid rather than here:
    [test/operations/marker_backend_vocabulary] holds this list equal to the names of
    [Backends.all_of_backend] plus ["none"], and fails whichever side moves alone (gh-ocannl-689).
*)
let marker_backends = [ "none"; "cc"; "multidev_cc"; "cuda"; "hip"; "metal" ]

(** The separators the marker admits between the backend and the reason. The em dash is what this
    repository's prose uses; [--] is what an ASCII keyboard produces, and refusing it would be a
    grammar that fails for a reason nobody can see in a diff. *)
let marker_separators = [ "--"; "\xe2\x80\x94" ]

type 'error marker_malformed =
  | Repeated_sentinel
  | Missing_reason_separator
  | Short_reason of string
  | Declaration_error of 'error

type ('a, 'error) marker_text =
  | Not_a_marker
  | Parsed_marker of 'a
  | Malformed_marker_text of 'error marker_malformed list

let marker_malformed_reason ~sentinel ~separator_subject ~grammar = function
  | Repeated_sentinel ->
      Printf.sprintf
        "two `%s` declarations in one comment -- the second would be read as part of the first's \
         reason; put each on its own line"
        sentinel
  | Missing_reason_separator ->
      Printf.sprintf "no `--` separating the %s from the reason -- the grammar is `; %s`"
        separator_subject grammar
  | Short_reason reason -> Printf.sprintf "the reason `%s` is one word -- say why, not what" reason
  | Declaration_error why -> why

(** [parse_marker_text] is the grammar shared by every machine-checked Dune comment marker.

    A marker announces itself by containing [sentinel] anywhere in a [;] comment. It contains that
    sentinel exactly once, separates its declaration from a reason with the earliest admitted
    spelling of [--] or an em dash, and gives a reason of at least two words. [parse_declaration]
    owns only the convention-specific declaration to the left of that separator.

    Nothing malformed is normalised: a second sentinel, a missing separator, or a one-word reason is
    returned as [Malformed_marker_text]. This is the common outer grammar; the contained-marker
    contract below adds comment, stanza, and subject attribution. *)
let parse_marker_text ~sentinel ~parse_declaration text =
  let trimmed = String.strip text in
  match String.substr_index trimmed ~pattern:sentinel with
  | None -> Not_a_marker
  | Some at -> (
      let rest = String.strip (String.subo trimmed ~pos:(at + String.length sentinel)) in
      if Option.is_some (String.substr_index rest ~pattern:sentinel) then
        Malformed_marker_text [ Repeated_sentinel ]
      else
        let split =
          List.filter_map marker_separators ~f:(fun separator ->
              Option.map (String.substr_index rest ~pattern:separator) ~f:(fun index ->
                  (index, separator)))
          |> List.min_elt ~compare:(fun (a, _) (b, _) -> Int.compare a b)
          |> Option.map ~f:(fun (index, separator) ->
              ( String.strip (String.sub rest ~pos:0 ~len:index),
                String.strip (String.subo rest ~pos:(index + String.length separator)) ))
        in
        match split with
        | None -> Malformed_marker_text [ Missing_reason_separator ]
        | Some (declaration, reason) -> (
            if
              List.length
                (String.split_on_chars reason ~on:[ ' '; '\t' ]
                |> List.filter ~f:(Fn.non String.is_empty))
              < 2
            then Malformed_marker_text [ Short_reason reason ]
            else
              match parse_declaration ~declaration ~reason with
              | Ok marker -> Parsed_marker marker
              | Error why -> Malformed_marker_text (List.map why ~f:(fun s -> Declaration_error s)))
      )

type marker_body = { backend : string; reason : string }
(** [backend] is the comma-separated list as normalised by {!parse_marker}: the words with their
    spacing removed, so a caller can split it on [','] without re-trimming. *)

type marker =
  | Marker of marker_body
  | Malformed of string  (** what is wrong with it, phrased for the author of the comment *)

(** [parse_marker text] reads the text of one [;] comment (everything after the semicolon).

    [None] means it is not a marker at all — ordinary prose, which a dune file is full of.
    [Some (Malformed …)] means it announced itself as one and does not parse, which is a failure
    rather than a shrug: a marker the grammar rejects would otherwise leave its stanza declaring
    nothing, reported as if the author had written no marker.

    The grammar, all of it:
    {v ; ocannl-backend: <backend>[,<backend>…] -- <reason> v}
    where each [<backend>] is one of {!marker_backends}, the separator is one of
    {!marker_separators}, and [<reason>] is at least two words. A reason is required even for
    [none], and a one-word reason is a label rather than a reason: writing down WHICH backend and
    WHY is the friction that stops a reflexive exemption, and a grammar that accepts
    [; ocannl-backend: none -- pure] has given that away. A reason too long for one line continues
    as an ordinary comment on the next, which needs no grammar of its own.

    Everything the grammar refuses it refuses OUT LOUD, and nothing it can repair does it repair.
    That distinction is the whole value of the construct: this is the one comment in the tree whose
    job is to be checkable, so an empty entry between commas, a backend named twice, or a second
    declaration sharing the line are all {!Malformed} rather than normalised away — silently reading
    [cc,] as [cc] would hand back a clean answer for a marker its author got wrong. *)
let parse_backend_list ~admitted ~empty_error raw =
  let named = String.split raw ~on:',' |> List.map ~f:String.strip in
  if String.is_empty raw then Error [ empty_error ]
  else if List.exists named ~f:String.is_empty then
    Error
      [
        Printf.sprintf
          "`%s` has an empty entry between commas -- name each backend, or drop the comma" raw;
      ]
  else if List.exists named ~f:(fun word -> not (List.mem admitted word ~equal:String.equal)) then
    Error [ Printf.sprintf "`%s` is not one of %s" raw (String.concat ~sep:", " admitted) ]
  else if List.contains_dup named ~compare:String.compare then
    Error [ Printf.sprintf "`%s` names the same backend twice" raw ]
  else Ok named

let parse_backend_declaration ~declaration:backend ~reason =
  (* A stanza may name more than one backend -- `data_parallel` runs the same model on cc and on
     multidev_cc -- and writing both is more truthful than picking one. `none` makes no such pair.

     Every rejection is a rejection rather than a normalisation. Dropping an empty entry would read
     `cc,` and `cc,,metal` as a clean `cc`/`cc,metal`, and deduplicating would read `cc,cc` as `cc`
     -- silently repairing a typo in the one place whose purpose is to be wrong out loud. *)
  match
    parse_backend_list ~admitted:marker_backends ~empty_error:"no backend named before the reason"
      backend
  with
  | Error _ as err -> err
  | Ok named ->
      if List.mem named "none" ~equal:String.equal && List.length named > 1 then
        Error
          [
            Printf.sprintf
              "`%s` says both that the run depends on a backend and that it depends on none" backend;
          ]
      else Ok { backend = String.concat ~sep:"," named; reason }

(** What is wrong with one malformed backend marker, phrased for the author of the comment: the one
    wording [env_var_deps] fails it with and [Slot_kind] refuses a batch over. *)
let backend_marker_malformed_reason =
  marker_malformed_reason ~sentinel:marker_sentinel ~separator_subject:"backend"
    ~grammar:
      (Printf.sprintf "%s <%s> -- <reason>" marker_sentinel
         (String.concat ~sep:"|" marker_backends))

let parse_marker text =
  match
    parse_marker_text ~sentinel:marker_sentinel ~parse_declaration:parse_backend_declaration text
  with
  | Not_a_marker -> None
  | Parsed_marker marker -> Some (Marker marker)
  | Malformed_marker_text malformed ->
      Some
        (Malformed (List.map malformed ~f:backend_marker_malformed_reason |> String.concat ~sep:"; "))

type marked_stanza = {
  marked_head : string;  (** the atom the stanza opens with, or ["<not a stanza>"] *)
  marked_name : string;  (** its [(name …)]/[(names …)], joined, for a diagnostic *)
  marked_line : int;  (** the line its opening parenthesis sits on *)
  marked_sites : site list;  (** what it runs; empty means it is not subject to the rule *)
  marked_raw_subject : bool;
      (** what {!raw_runs_something} — the SECOND reader — makes of the same stanza. Carried here so
          the floor can be checked per stanza against [marked_sites] instead of as a total: two
          answers about one stanza cannot be traded off against a third stanza the way two counts
          over a file can. *)
  marked_declares_backend : bool;  (** whether it declares [(env_var OCANNL_BACKEND)] *)
  marked_comments : (int * string) list;
      (** the comments inside its parentheses, each with the line it sits on — not those of a
          [(subdir …)] this walk descends past, since those belong to no stanza *)
  marked_subdir : string;
      (** the [(subdir …)] path this stanza was found under, relative to the dune file, or [""] at
          the top level — so a caller can resolve its modules and its aliases in the directory dune
          actually applies it to *)
  marked_sexp : Sexp.t;
      (** the stanza itself. Carried so that a caller which decided something FROM the marker can go
          on to ask the stanza the ordinary structural questions — which aliases it attaches to,
          which modules it names — without having to find it again by name, which for a [(rule …)]
          (the placement a marker takes on an [(executable)]'s runner) is not possible at all. *)
}

(** [marked_stanzas content] is {!sites} again, per stanza and with the comments each stanza
    encloses — the two questions gh-ocannl-659's rule asks of one stanza at once.

    A comment belongs to a stanza when it sits BETWEEN ITS PARENTHESES. That is the whole
    attribution rule, and it is deliberately not "the comment above the stanza": this repository's
    dune files habitually leave a blank line between a comment block and the stanza it introduces,
    so an adjacency rule would have to guess how far above to look, and would hand a marker to the
    wrong stanza the first time someone left a note between two rules. Containment is decided by the
    file's own structure and cannot be moved by whitespace. *)
let marked_stanzas content =
  let parsed = stanzas content in
  let raw, comments = read_raw content in
  let enclosed form =
    List.filter_map comments ~f:(fun c ->
        if c.comment_start >= form.raw_start && c.comment_start < form.raw_stop then
          Some (line_of content c.comment_start, c.comment_text)
        else None)
  in
  let rec go dir form sexp =
    match (sexp, form.raw_children) with
    (* A `(subdir …)` holds stanzas and is not one: the walk descends, exactly as {!walk} does, so
       what is reported is the stanzas dune will apply -- and a comment sitting in the subdir but in
       none of its stanzas is attributed to nothing, which is what makes a misplaced marker
       reportable rather than invisible. *)
    | Sexp.List (Sexp.Atom "subdir" :: Sexp.Atom sub :: body), _ :: _ :: body_forms
      when List.length body_forms = List.length body ->
        List.concat (List.map2_exn body_forms body ~f:(go (in_subdir dir sub)))
    | _ ->
        let sites = sites_of_stanza dir sexp in
        [
          {
            marked_head = (match head sexp with Some h -> h | None -> "<not a stanza>");
            marked_name = String.concat ~sep:", " (names_of sexp);
            marked_line = line_of content form.raw_start;
            marked_sites = sites;
            (* The same stanza, put to the other reader. `raw_stanza_of` returns nothing for a form
               that is not a stanza at all, which is itself an honest "runs nothing". *)
            marked_raw_subject = List.exists (raw_stanza_of ~subdir:dir sexp) ~f:raw_runs_something;
            (* Read from the SITES' own dependency fields, not from the stanza as a whole. Which
               field carries a site's deps is already worked out per site -- an inline-test library
               declares under `(inline_tests (deps …))`, not in the library stanza at large -- and
               asking the stanza instead would certify a test action against a declaration it does
               not run under (Codex P2, round 3). A stanza that runs nothing declares nothing, which
               is what the XOR's "a marker here declares nothing" arm already says of it. *)
            marked_declares_backend = List.exists sites ~f:(fun s -> s.declares_backend);
            marked_comments = enclosed form;
            marked_subdir = dir;
            marked_sexp = sexp;
          };
        ]
  in
  List.concat (List.map2_exn raw parsed ~f:(go ""))

type 'a contained_marker = {
  contained_line : int;
  contained_text : string;
  contained_value : 'a;
  containing_stanza : marked_stanza;
}
(** A successfully parsed marker and the stanza whose parentheses contain it. *)

type 'a marker_stanza = { marker_stanza : marked_stanza; stanza_markers : 'a contained_marker list }
(** A stanza paired with the valid markers the contained-marker contract attributed to it. *)

(** Every refusal the generic contained-marker contract can make.

    Convention-specific declaration errors arrive as [Malformed_marker]; the other constructors are
    the reusable structural contract. A well-formed marker must be in a Dune comment, inside one
    stanza, and accepted by that convention's [belongs] predicate. *)
type 'error marker_issue =
  | Malformed_marker of {
      issue_line : int;
      issue_text : string;
      issue_malformed : 'error marker_malformed;
    }
  | Marker_outside_stanza of { issue_line : int; issue_text : string }
  | Marker_in_wrong_stanza of {
      issue_line : int;
      issue_text : string;
      issue_stanza : marked_stanza;
      issue_why : 'error;
    }
  | Marker_outside_comment of { issue_text_occurrences : int; issue_comment_occurrences : int }

type ('a, 'error) marker_contract = {
  contract_stanzas : 'a marker_stanza list;
  contract_issues : 'error marker_issue list;
  contract_text_occurrences : int;
  contract_comment_occurrences : int;
  contract_stanza_occurrences : int;
      (** how many of the [contract_comment_occurrences] sit in a comment the walk attributed to a
          stanza — the count a placement diagnostic actually wants, since a marker in a comment
          between stanzas declares nothing. It is the contract's own answer rather than a
          subtraction the caller performs: deriving it as "comments minus the ones the
          [Marker_outside_stanza] issues mention" makes every consumer re-implement the relationship
          between an issue and the occurrences it accounts for, and quietly returns the wrong number
          the moment an issue carries more than one occurrence or the contract gains another
          placement refusal. Malformed and wrong-stanza markers are counted here: they were placed
          inside a stanza, and what is wrong with them is said by their own issues. *)
}

let sentinel_occurrences ~sentinel text =
  let rec count from found =
    match String.substr_index text ~pos:from ~pattern:sentinel with
    | None -> found
    | Some at -> count (at + String.length sentinel) (found + 1)
  in
  if String.is_empty sentinel then 0 else count 0 0

(** [contained_marker_contract] applies the complete reusable marker contract to one Dune file.

    [parse_declaration] receives the containing stanza, the convention-specific declaration, and the
    already-validated reason. [belongs] states which containing stanza may carry the parsed marker.
    The result always retains every stanza; invalid markers become issues and are not attributed as
    valid markers.

    Sentinel accounting deliberately compares the dumb text count with the lexer-derived comment
    count. This makes a marker in a quoted action argument or ordinary field a refusal rather than
    invisible text. Comments inside a [(subdir ...)] wrapper but no child stanza likewise become
    [Marker_outside_stanza], because {!marked_stanzas} attributes by actual parentheses. The three
    counts nest — [contract_stanza_occurrences] is at most [contract_comment_occurrences], which is
    at most [contract_text_occurrences] — so a consumer states whichever placement it cares about by
    comparing two of them rather than by reconstructing one. *)
let contained_marker_contract content ~sentinel ~parse_declaration ~belongs =
  let stanzas = marked_stanzas content in
  let _, comments = read_raw content in
  let comment_occurrences =
    List.sum
      (module Int)
      comments
      ~f:(fun comment -> sentinel_occurrences ~sentinel comment.comment_text)
  in
  let issues = ref [] in
  let markers = ref [] in
  let stanza_occurrences = ref 0 in
  let stanza_of_comment line text =
    List.find stanzas ~f:(fun stanza ->
        List.exists stanza.marked_comments ~f:(fun (candidate_line, candidate_text) ->
            Int.equal line candidate_line && String.equal text candidate_text))
  in
  List.iter comments ~f:(fun comment ->
      let line = line_of content comment.comment_start in
      let text = comment.comment_text in
      let occurrences = sentinel_occurrences ~sentinel text in
      if occurrences > 0 then
        match stanza_of_comment line text with
        | None ->
            issues := Marker_outside_stanza { issue_line = line; issue_text = text } :: !issues
        | Some stanza -> (
            stanza_occurrences := !stanza_occurrences + occurrences;
            match
              parse_marker_text ~sentinel ~parse_declaration:(parse_declaration stanza) text
            with
            | Not_a_marker -> ()
            | Malformed_marker_text malformed ->
                List.iter malformed ~f:(fun issue_malformed ->
                    issues :=
                      Malformed_marker { issue_line = line; issue_text = text; issue_malformed }
                      :: !issues)
            | Parsed_marker value -> (
                match belongs stanza value with
                | Error reasons ->
                    List.iter reasons ~f:(fun issue_why ->
                        issues :=
                          Marker_in_wrong_stanza
                            {
                              issue_line = line;
                              issue_text = text;
                              issue_stanza = stanza;
                              issue_why;
                            }
                          :: !issues)
                | Ok () ->
                    markers :=
                      {
                        contained_line = line;
                        contained_text = text;
                        contained_value = value;
                        containing_stanza = stanza;
                      }
                      :: !markers)));
  let text_occurrences = sentinel_occurrences ~sentinel content in
  if not (Int.equal text_occurrences comment_occurrences) then
    issues :=
      Marker_outside_comment
        {
          issue_text_occurrences = text_occurrences;
          issue_comment_occurrences = comment_occurrences;
        }
      :: !issues;
  let markers = List.rev !markers in
  {
    contract_stanzas =
      List.map stanzas ~f:(fun marker_stanza ->
          {
            marker_stanza;
            stanza_markers =
              List.filter markers ~f:(fun marker ->
                  phys_equal marker.containing_stanza marker_stanza);
          });
    contract_issues = List.rev !issues;
    contract_text_occurrences = text_occurrences;
    contract_comment_occurrences = comment_occurrences;
    contract_stanza_occurrences = !stanza_occurrences;
  }

(** How gh-ocannl-659's rule reads ONE stanza: whether it is subject to the rule, and which of the
    two declarations it carries.

    Only the DECISION lives here. The diagnostics stay with the check, which owns their wording and
    their counters — what moves is the part that has to be put to a stanza the repository does not
    contain, so that "a stanza running its test through [bash] and declaring nothing is reported"
    can be asserted on synthetic text rather than inferred from the live tree (gh-ocannl-690; the
    same shape gh-ocannl-603 asks for on [config_dep_completeness]'s resolution half). *)
type backend_rule =
  | Runs_nothing  (** not subject to the rule, and carrying no marker: nothing to say of it *)
  | Declares_variable  (** subject, and declares [(env_var OCANNL_BACKEND)] *)
  | Names_backend of int * marker_body  (** subject, and carrying exactly one well-formed marker *)
  | Declares_and_names of int * marker_body
      (** subject, and carrying both — a stanza that names its backend has nothing for the variable
          to invalidate *)
  | Names_twice of int  (** subject, and carrying more than one marker: the line of the second *)
  | Names_neither  (** subject, and carrying neither — the hole gh-ocannl-659 closed *)

(** Apply the shared contained-marker contract to the backend declaration. A marker on a stanza that
    runs nothing is a wrong-stanza issue and is not handed to {!backend_rule_of}. *)
let backend_marker_contract content =
  contained_marker_contract content ~sentinel:marker_sentinel
    ~parse_declaration:(fun _stanza -> parse_backend_declaration)
    ~belongs:(fun stanza _marker ->
      if List.is_empty stanza.marked_sites then Error [ "the containing stanza runs no executable" ]
      else Ok ())

let backend_rule_of marked =
  let stanza = marked.marker_stanza in
  let well_formed =
    List.map marked.stanza_markers ~f:(fun marker ->
        (marker.contained_line, marker.contained_value))
  in
  let subject = not (List.is_empty stanza.marked_sites) in
  match (subject, stanza.marked_declares_backend, well_formed) with
  | false, _, [] -> Runs_nothing
  | false, _, _ :: _ -> assert false
  | true, _, _ :: (line, _) :: _ -> Names_twice line
  | true, true, [ (line, m) ] -> Declares_and_names (line, m)
  | true, true, [] -> Declares_variable
  | true, false, [ (line, m) ] -> Names_backend (line, m)
  | true, false, [] -> Names_neither

(** {1 Backend-default dependency markers (gh-ocannl-2382)}

    Two forms joined by a default name, sharing {!contained_marker_contract}:
    {ul
     {- Definition form, on a [(library)] stanza:
        {v
        ; ocannl-backend-default: <name> = <backend>[,<backend>...] <Module.def>[,<Module.def>...] -- <reason>
        v}
     }
     {- Reader form, on a [(test)], [(tests)], [(executable)], [(executables)], or inline-test
        [(library)] stanza:
        {v ; ocannl-backend-default: <name> -- <reason> v}
     }
    }

    Nothing malformed is normalised: empty list entries, duplicates, unknown backends, [none],
    invalid names, or spaces inside either comma list are refused. *)

let default_marker_sentinel = "ocannl-backend-default:"
let default_marker_backends = List.filter marker_backends ~f:(fun b -> not (String.equal b "none"))

type default_marker =
  | Default_definition of {
      default_name : string;
      default_backends : string list;
      default_targets : (string * string) list;
      default_reason : string;
    }
  | Default_reader of { default_name : string; default_reason : string }

let is_default_name s =
  (not (String.is_empty s))
  && Char.is_lowercase s.[0]
  && String.for_all s ~f:(fun c -> Char.is_lowercase c || Char.is_digit c || Char.equal c '-')

let is_ocaml_module_name s =
  (not (String.is_empty s))
  && Char.is_uppercase s.[0]
  && String.for_all s ~f:(fun c -> Char.is_alphanum c || Char.equal c '_' || Char.equal c '\'')

let is_ocaml_ident_name s =
  (not (String.is_empty s))
  && (not (String.equal s "_"))
  && (Char.is_alpha s.[0] || Char.equal s.[0] '_')
  && String.for_all s ~f:(fun c -> Char.is_alphanum c || Char.equal c '_' || Char.equal c '\'')

let parse_default_targets raw =
  let entries = String.split raw ~on:',' in
  if String.is_empty raw then Error [ "no target definition named after the backend list" ]
  else if List.exists entries ~f:String.is_empty then
    Error
      [
        Printf.sprintf
          "`%s` has an empty entry between commas -- name each `Module.def`, or drop the comma" raw;
      ]
  else
    let parsed =
      List.fold_result entries ~init:[] ~f:(fun acc entry ->
          match String.lsplit2 entry ~on:'.' with
          | Some (mod_name, def_name)
            when is_ocaml_module_name mod_name && is_ocaml_ident_name def_name ->
              Ok ((mod_name, def_name) :: acc)
          | _ ->
              Error
                [
                  Printf.sprintf
                    "`%s` is not a valid `Module.def` target (use an OCaml module and top-level \
                     identifier)"
                    entry;
                ])
    in
    match parsed with
    | Error _ as err -> err
    | Ok rev_targets ->
        let targets = List.rev rev_targets in
        let compare_pair (m1, d1) (m2, d2) =
          match String.compare m1 m2 with 0 -> String.compare d1 d2 | c -> c
        in
        if List.contains_dup targets ~compare:compare_pair then
          Error [ Printf.sprintf "`%s` names the same target definition twice" raw ]
        else Ok targets

let parse_default_declaration ~declaration ~reason =
  match String.lsplit2 declaration ~on:'=' with
  | None ->
      let name = String.strip declaration in
      if String.is_empty name then Error [ "no backend-default name before the reason" ]
      else if not (is_default_name name) then
        Error
          [ Printf.sprintf "`%s` is not a valid backend-default name (use `[a-z][a-z0-9-]*`)" name ]
      else Ok (Default_reader { default_name = name; default_reason = reason })
  | Some (lhs, rhs) -> (
      if String.contains rhs '=' then
        Error [ "expected a single `=` in a backend-default definition" ]
      else
        let name = String.strip lhs in
        if String.is_empty name then Error [ "no backend-default name before `=`" ]
        else if not (is_default_name name) then
          Error
            [
              Printf.sprintf "`%s` is not a valid backend-default name (use `[a-z][a-z0-9-]*`)" name;
            ]
        else
          let tokens =
            String.split_on_chars (String.strip rhs) ~on:[ ' '; '\t' ]
            |> List.filter ~f:(Fn.non String.is_empty)
          in
          match tokens with
          | [ backends_raw; targets_raw ] -> (
              match
                parse_backend_list ~admitted:default_marker_backends
                  ~empty_error:"no backend named after `=`" backends_raw
              with
              | Error _ as err -> err
              | Ok default_backends -> (
                  match parse_default_targets targets_raw with
                  | Error _ as err -> err
                  | Ok default_targets ->
                      Ok
                        (Default_definition
                           {
                             default_name = name;
                             default_backends;
                             default_targets;
                             default_reason = reason;
                           })))
          | _ ->
              Error
                [
                  "expected `<backend>[,<backend>...] <Module.def>[,<Module.def>...]` after `=` \
                   (no spaces inside either comma list)";
                ])

let default_marker_malformed_reason =
  marker_malformed_reason ~sentinel:default_marker_sentinel ~separator_subject:"declaration"
    ~grammar:
      (Printf.sprintf "%s <name> [= <backend>[,...] <Module.def>[,...]] -- <reason>"
         default_marker_sentinel)

let default_marker_contract content =
  contained_marker_contract content ~sentinel:default_marker_sentinel
    ~parse_declaration:(fun _stanza -> parse_default_declaration)
    ~belongs:(fun stanza marker ->
      match (marker, stanza.marked_head) with
      | Default_definition _, "library" -> Ok ()
      | Default_definition _, head ->
          Error
            [
              Printf.sprintf
                "a `%s` stanza cannot define a backend default -- place definition markers on a \
                 `(library)` stanza"
                head;
            ]
      | Default_reader _, ("test" | "tests" | "executable" | "executables") -> Ok ()
      | Default_reader _, "library" when Option.is_some (field stanza.marked_sexp "inline_tests") ->
          Ok ()
      | Default_reader _, head ->
          Error
            [
              Printf.sprintf
                "a `%s` stanza cannot read a backend default -- place reader markers on a \
                 `(test)`, `(tests)`, `(executable)`, `(executables)`, or inline-test `(library)` \
                 stanza"
                head;
            ])

(** {1 A backend fixed in the action (gh-ocannl-1518)}

    A stanza can fix its backend past the configuration, inside what it runs:
    [(setenv OCANNL_BACKEND hip …)] around a run, or [--ocannl_backend=cc] on a program's command
    line, which outranks the environment. The ambient variable then decides nothing for that run, so
    the declaration has nothing to invalidate -- and every consumer of the markers reads the
    backends a stanza holds off its marker alone: [Slot_kind] sizes a batch's width and its fleet
    slot from them and never analyses an action, so a [cc]-marked rule running
    [(setenv OCANNL_BACKEND hip …)] would take a CPU slot and run HIP at the CPU width. A pinned
    backend is therefore the marker's to name, and this section reads what an action pins.

    It reads a CLOSED list of forms, anywhere in the stanza (the same reach as {!commands_in}), each
    command in the context the site walk reads it in -- under a [(setenv PATH …)] a bare name is not
    ours, under a [chdir] to a pform nothing but a PATH tool keeps its name -- and refuses as
    unread, never passes, every position where a backend could be fixed and whose expansion it does
    not see. The genre is "an expansion this reader cannot see": a text-valued pform, a path that
    begins with a dash (every backend spelling does), a launcher's argument, an include.
    - [(setenv <name> <value> …)] whose [<name>] is exactly [OCANNL_BACKEND] ([Utils.env_var_name]),
      the one spelling every platform reads: a literal, nonempty [<value>] pins that backend for
      every run it wraps that fixes none on its own command line, the command line outranking the
      environment. A value carrying a pform, an empty one (which unsets it and hands the run back to
      the configuration), any other name addressing the key (case folded or dashed, which the
      startup check aborts on outside native Windows), or a name carrying a pform is unread, and
      stays unread under a command-line setting. A [setenv] wrapping only PATH tools handed nothing
      of ours pins nothing the walk places.
    - an argument of a [(run …)]/[(dynamic-run …)] that the runtime's own reader takes as the
      backend ([Utils.cmdline_arg_value "backend"], so every spelling and separator OCANNL accepts):
      a literal, nonempty value handed to a program of this workspace (a {!Runs}, {!Runs_dependency}
      or {!Runs_public} command, in context) pins it; anywhere else, or with a pform in its value,
      it is unread. For a program of ours only the arguments up to the FIRST such one are read --
      the runtime takes it, and nothing after it changes the backend.
    - an argument holding an unseen piece -- a pform expanding to text rather than to paths
      ([%{read-lines:…}], [%{read:…}], [%{env:…}]: anything but {!path_valued_pform_prefixes},
      {!path_valued_pforms} and the stanza's named dependencies), or a path pform whose file begins
      with a dash -- where the literal text before it is compatible with a backend spelling: unread.
    - an argument assigning a variable that addresses the backend key ([OCANNL_BACKEND=cuda], what
      an [env] launcher takes): unread -- spell it as [setenv].
    - any argument naming the backend (as the shell-line test below reads it) handed to a launcher
      the walk places without naming ([sh -c "…"]): unread.
    - a command that is itself, or holds, an unseen piece ([(run %{read-lines:cmd.txt})]): unread.
    - a [(bash …)]/[(system …)] line naming the key ([ocannl_backend] or [ocannl-backend], any
      case), carrying a word the runtime reader takes as the backend, or holding an unseen piece:
      unread, since no reader here parses shell.
    - an atom of a library's [(inline_tests (flags …))] the runtime reader takes as the backend, an
      [:include] there, or an unseen piece: unread -- pin it on a rule running the runner instead.

    The named exclusions, each a decision rather than an end of the walk: an argument whose text
    before its first unseen piece cannot begin a backend spelling (a path, a word) is read by that
    text, since no expansion after it can make the argument a setting; a bare command name is a PATH
    tool, as the site walk reads it everywhere -- that dune would resolve it to a workspace
    executable of that public name first is the walk's own boundary, shared by every check built on
    it; and the backend in the configuration file a run finds, which [config_dep_completeness] owns.
    A directory-wide [(env … (env-vars …))] binding is refused outright, by
    {!backend_env_vars_scopes}. *)

type backend_pin =
  | Pinned_backend of { pin_backend : string; pin_form : string }
      (** the backend a recognised form fixes, and the form as written *)
  | Unread_pin of string  (** a form in a pinning position this reader does not resolve *)

(** Whether an environment variable name addresses the backend key on SOME platform: Windows folds
    case, and a dashed spelling is still one its author meant as the backend. *)
let addresses_backend name =
  match Utils.classify_env_var ~case_insensitive:true name with
  | Utils.Env_config_key "backend" | Utils.Env_unread_spelling "backend" -> true
  | _ -> false

(** Whether that name is the one the runtime READS as the backend on every platform: the exact
    uppercase spelling. A lowercase one is read only on native Windows and aborts the startup check
    everywhere else, and a dashed one aborts it everywhere (Codex P2, rounds 1 and 5). *)
let reads_as_backend name = String.equal name (Utils.env_var_name "backend")

let backend_of_argument = Utils.cmdline_arg_value "backend"

(** The pforms that, standing as a whole argument, expand to PATHS (or to nothing): a dependency, an
    executable, a target, the test binary, a root, a toolchain program. Any other pform standing as
    a whole argument -- [%{read-lines:…}], [%{read:…}], [%{env:…}] -- expands to text this reader
    does not see, which could carry a backend flag (Codex P1, round 1). *)
let path_valued_pform_prefixes = path_pforms @ [ binary_pform; "lib"; "libexec" ]

let path_valued_pforms =
  [ "deps"; "target"; "targets"; "test"; "workspace_root"; "project_root"; "null" ]
  @ toolchain_pforms

let backend_pins stanza =
  let named_deps = named_deps_of stanza in
  (* What a run's command is, in the context of the action around it: under a rewritten PATH a bare
     name no longer says what it names (as in
     {!classified_command_sites_with_pins_preserving_multiplicity}), so a flag handed to it is not a
     pin of ours (Codex P1, round 1). [`Ours] a program of this workspace; [`Site] something the
     walk places a site for without naming it; [`Tool] a PATH tool handed nothing of ours, which the
     walk drops. *)
  let command_kind ~path_rewritten ~elsewhere cmd args =
    (* An absolute path is something the system provides, whatever its suffix (Codex P1, round
       5). *)
    if is_absolute cmd || (path_rewritten && is_path_lookup_token cmd) then `Site
    else if elsewhere then
      (* Under a `chdir` this scan cannot resolve, nothing but a PATH tool keeps its name: the site
         walk reads it as `Unknown_directory` (Codex P1, round 4). *)
      match classify_command ~named_deps cmd with
      | External
        when not
               (List.exists args ~f:(fun arg ->
                    match classify_command ~named_deps arg with
                    | Runs _ | Runs_dependency _ | Runs_public _ | Unrecognized _ -> true
                    | External | Unknown_directory _ | Path_rewritten _ -> false)) ->
          `Tool
      | _ -> `Site
    else
      match classify_command ~named_deps cmd with
      | Runs _ | Runs_dependency _ | Runs_public _ -> `Ours
      | Unrecognized _ | Unknown_directory _ | Path_rewritten _ -> `Site
      | External ->
          if
            path_rewritten
            || List.exists args ~f:(fun arg ->
                match classify_command ~named_deps arg with
                | Runs _ | Runs_dependency _ | Runs_public _ | Unrecognized _ -> true
                | External | Unknown_directory _ | Path_rewritten _ -> false)
          then `Site
          else `Tool
  in
  let literal value =
    (not (String.is_empty value)) && not (String.is_substring value ~substring:"%{")
  in
  let assigns_backend word =
    match String.lsplit2 word ~on:'=' with
    | Some (name, _) -> addresses_backend name
    | None -> false
  in
  (* Whether an argument's expansion could BE a backend setting this reader does not see: a pform
     expanding to text (not one of the path-valued ones) whose literal text before it is compatible
     with a spelling the runtime reads -- a prefix of one, or one of them a prefix of it. Every
     command-line spelling begins with a dash ([Utils.cmdline_var_prefixes], asked rather than
     restated), so `log/%{read:b.txt}.log` cannot become one while `%{env:P=--backend=}cuda` can
     (Codex P1, rounds 1 and 2). A path-valued pform before it starts the argument with a path. *)
  let text_valued = function
    | Pform pform -> (
        match String.lsplit2 pform ~on:':' with
        | Some (prefix, _) -> not (List.mem path_valued_pform_prefixes prefix ~equal:String.equal)
        | None ->
            not
              (List.mem path_valued_pforms pform ~equal:String.equal
              || List.Assoc.mem named_deps pform ~equal:String.equal))
    | Literal _ -> false
  in
  (* A path-valued pform expands to a path, and a path begins a backend spelling only when the file
     it names begins with a dash -- every spelling does. So the files such a pform can name are
     asked: its own payload, or the stanza's dependency and target atoms for `%{deps}`, a named
     dependency or `%{target}` (Codex P2, round 4). *)
  let field_atoms names =
    List.concat_map names ~f:(fun name ->
        Option.value_map (field stanza name) ~default:[] ~f:(List.concat_map ~f:atoms))
  in
  let dashed path = String.is_prefix (Stdlib.Filename.basename path) ~prefix:"-" in
  let dashed_path = function
    | Pform pform -> (
        match String.lsplit2 pform ~on:':' with
        | Some (_, payload) -> dashed payload
        | None ->
            List.exists
              (field_atoms [ "deps"; "target"; "targets" ])
              ~f:(fun atom -> (not (String.is_prefix atom ~prefix:":")) && dashed atom))
    | Literal _ -> false
  in
  let unseen piece = text_valued piece || dashed_path piece in
  let spellings =
    Utils.cmdline_var_prefixes "backend"
    @ List.map
        [ Utils.env_var_name "backend"; String.lowercase (Utils.env_var_name "backend") ]
        ~f:(fun name -> name ^ "=")
  in
  let opaque_argument argument =
    let before, rest = List.split_while (pieces argument) ~f:(fun piece -> not (unseen piece)) in
    match rest with
    | [] -> false
    | _ :: _ -> (
        match
          Option.all (List.map before ~f:(function Literal text -> Some text | Pform _ -> None))
        with
        | None -> false
        | Some texts ->
            let prefix = String.concat texts in
            List.exists spellings ~f:(fun spelling ->
                String.is_prefix spelling ~prefix || String.is_prefix prefix ~prefix:spelling))
  in
  (* The runtime takes the FIRST argument it reads as the backend ([Utils.read_cmdline_var]'s
     [Array.find_map]), so later ones decide nothing (Codex P2, round 2). *)
  let names_key line =
    let lower = String.lowercase line in
    List.exists [ "ocannl_backend"; "ocannl-backend" ] ~f:(fun key ->
        String.is_substring lower ~substring:key)
    || List.exists
         (String.split_on_chars line ~on:[ ' '; '\t'; '\n'; ';'; '&'; '|'; '"'; '\'' ])
         ~f:(fun word -> Option.is_some (backend_of_argument word) || assigns_backend word)
  in
  (* A launcher this scan cannot read ([`Site]) takes its arguments in an order of its own -- `sh -c
     "./probe.exe --backend=cuda"` -- so any of them naming the backend is unread, and no cutoff
     applies (Codex P1, round 4). *)
  let arguments_pins ~ours ~site ~reads_opaque arguments =
    let flag_seen = ref false in
    let pins =
      List.filter_map arguments ~f:(fun argument ->
          match backend_of_argument argument with
          (* Once the runtime has its setting, nothing after it changes the backend: no later flag,
             assignment or expansion (Codex P2, round 3). *)
          | _ when !flag_seen && ours -> None
          | Some value ->
              flag_seen := true;
              if ours && literal value then
                Some (Pinned_backend { pin_backend = value; pin_form = argument })
              else Some (Unread_pin argument)
          | None ->
              if
                assigns_backend argument
                || (reads_opaque && opaque_argument argument)
                || (site && names_key argument)
              then Some (Unread_pin argument)
              else None)
    in
    (pins, !flag_seen)
  in
  (* [env_pin] is the innermost backend `setenv` around the node, as a pin of the runs it wraps:
     emitted per RUN, and only where nothing on that run's command line outranks it -- the runtime
     takes a command-line setting over the environment, so `(setenv OCANNL_BACKEND hip (run
     %{dep:p.exe} --ocannl_backend=cc))` runs cc (Codex P2, round 1). *)
  let rec walk ~path_rewritten ~elsewhere ~env_pin sexp =
    let walk_on = walk ~path_rewritten ~elsewhere ~env_pin in
    match sexp with
    | Sexp.Atom _ -> []
    (* A variable NAME carrying a pform may expand to the backend's (Codex P1, round 4). *)
    | Sexp.List (Sexp.Atom "setenv" :: Sexp.Atom name :: value :: rest)
      when String.is_substring name ~substring:"%{" ->
        let form = Printf.sprintf "(setenv %s %s …)" name (Sexp.to_string value) in
        List.concat_map rest ~f:(walk ~path_rewritten ~elsewhere ~env_pin:(Some (Unread_pin form)))
    | Sexp.List (Sexp.Atom "setenv" :: Sexp.Atom name :: value :: rest) when addresses_backend name
      ->
        let form = Printf.sprintf "(setenv %s %s …)" name (Sexp.to_string value) in
        let pin =
          match value with
          | Sexp.Atom v when literal v && reads_as_backend name ->
              Pinned_backend { pin_backend = v; pin_form = form }
          | _ -> Unread_pin form
        in
        List.concat_map rest ~f:(walk ~path_rewritten ~elsewhere ~env_pin:(Some pin))
    | Sexp.List (Sexp.Atom "setenv" :: Sexp.Atom name :: _ :: rest)
      when String.equal (String.uppercase name) "PATH" ->
        List.concat_map rest ~f:(walk ~path_rewritten:true ~elsewhere ~env_pin)
    | Sexp.List (Sexp.Atom "chdir" :: Sexp.Atom dir :: rest)
      when String.is_substring dir ~substring:"%{" ->
        List.concat_map rest ~f:(walk ~path_rewritten ~elsewhere:true ~env_pin)
    | Sexp.List (Sexp.Atom ("run" | "dynamic-run") :: Sexp.Atom cmd :: args) ->
        let arguments = List.filter_map args ~f:(function Sexp.Atom a -> Some a | _ -> None) in
        let kind = command_kind ~path_rewritten ~elsewhere cmd arguments in
        let ours = match kind with `Ours -> true | `Site | `Tool -> false in
        let site = match kind with `Site -> true | `Ours | `Tool -> false in
        let reads_opaque = match kind with `Ours | `Site -> true | `Tool -> false in
        let from_arguments, flag_set = arguments_pins ~ours ~site ~reads_opaque arguments in
        (* A command that is itself a text-valued pform expands to a command line this reader does
           not see -- `%{read-lines:cmd.txt}` can be a program and its flag (Codex P1, round 3). *)
        let from_command = if List.exists (pieces cmd) ~f:unseen then [ Unread_pin cmd ] else [] in
        (* What the environment contributes: nothing for a PATH tool handed nothing of ours, which
           the walk drops; a canonical pin only where no command-line setting outranks it; and an
           UNREAD form always, since a dashed name aborts the run at startup whatever the command
           line says (Codex P2, round 3). *)
        let from_environment =
          match (kind, env_pin) with
          | `Tool, _ | _, None -> []
          | _, Some (Pinned_backend _) when flag_set -> []
          | _, Some pin -> [ pin ]
        in
        from_command @ from_arguments @ from_environment
    | Sexp.List (Sexp.Atom ("bash" | "system") :: args) ->
        (* A text-valued pform in the line expands to shell text this reader does not see (Codex P1,
           round 3). *)
        let lines =
          List.filter_map args ~f:(function
            | Sexp.Atom line when names_key line || List.exists (pieces line) ~f:unseen ->
                Some (Unread_pin line)
            | _ -> None)
        in
        if List.is_empty lines then Option.to_list env_pin else lines
    (* The runner's flags are an ordered set: an `:include` brings in flags unseen, as does a
       text-valued pform (Codex P1, round 4). *)
    | Sexp.List (Sexp.Atom "inline_tests" :: fields) ->
        Option.value (field_in fields "flags") ~default:[]
        |> List.concat_map ~f:atoms
        |> List.filter_map ~f:(fun atom ->
            if
              Option.is_some (backend_of_argument atom)
              || String.equal atom ":include"
              || List.exists (pieces atom) ~f:unseen
            then Some (Unread_pin atom)
            else None)
    | Sexp.List l -> List.concat_map l ~f:walk_on
  in
  (* One pin per distinct form: a `setenv` around two runs is one pin. *)
  walk ~path_rewritten:false ~elsewhere:false ~env_pin:None stanza
  |> List.fold ~init:[] ~f:(fun seen pin ->
      if List.mem seen pin ~equal:Poly.equal then seen else pin :: seen)
  |> List.rev

(** What is wrong with a stanza's pins, given how the backend rule reads it. *)
type pin_issue =
  | Pin_unread of string  (** a form this reader does not resolve, as written *)
  | Pin_off_vocabulary of { off_backend : string; off_form : string }
      (** a pinned value that is not one of {!marker_backends}' backends -- [none], a typo, or a
          deprecated alias such as [sync_cc], which the marker cannot name *)
  | Pin_unnamed of { unnamed_backend : string; unnamed_form : string; named : string list option }
      (** a pinned backend the stanza's marker does not name; [named] is what the marker does name,
          [None] where there is no marker *)

(** The DECISION of gh-ocannl-1518's rule, apart from its diagnostics so that it can be put to
    stanzas the repository does not contain. Every pinned backend is one of {!marker_backends} and
    is named by the stanza's one marker; an unread form is always an issue. A stanza the XOR already
    refuses -- naming neither, both, or two markers -- is not also told its pins are unnamed: fixing
    the XOR lands it on a marker, where this rule then applies. *)
let backend_pin_issues rule pins =
  let named =
    match rule with
    | Names_backend (_, m) -> `Named (Some (String.split m.backend ~on:','))
    | Declares_variable | Runs_nothing -> `Named None
    | Names_neither | Declares_and_names _ | Names_twice _ -> `Xor_refused
  in
  List.concat_map pins ~f:(function
    | Unread_pin form -> [ Pin_unread form ]
    | Pinned_backend { pin_backend; pin_form } -> (
        if
          String.equal pin_backend "none"
          || not (List.mem marker_backends pin_backend ~equal:String.equal)
        then [ Pin_off_vocabulary { off_backend = pin_backend; off_form = pin_form } ]
        else
          match named with
          | `Xor_refused -> []
          | `Named (Some words) when List.mem words pin_backend ~equal:String.equal -> []
          | `Named named ->
              [ Pin_unnamed { unnamed_backend = pin_backend; unnamed_form = pin_form; named } ]))

(** The [(subdir …)] scopes of the [env] stanzas binding a variable that addresses the backend key
    in [env-vars]. Such a binding pins every stanza below it, in other dune files too, where no
    marker of one stanza can say so -- refused outright rather than modelled. *)
let backend_env_vars_scopes content =
  let rec binds sexp =
    match sexp with
    | Sexp.List (Sexp.Atom "env-vars" :: bindings) ->
        List.exists bindings ~f:(function
          | Sexp.List (Sexp.Atom name :: _) -> addresses_backend name
          | _ -> false)
    | Sexp.List l -> List.exists l ~f:binds
    | Sexp.Atom _ -> false
  in
  walk "" (stanzas content) ~f:(fun subdir stanza ->
      match head stanza with Some "env" when binds stanza -> [ subdir ] | _ -> [])
  |> List.dedup_and_sort ~compare:String.compare

(** {1 Which rules run which program}

    Shared by every check phrased as "the rules dune runs this module under say X" -- the cc
    search's vector-file pin and the ambient gate in [env_var_deps], and the refused-action scan --
    since a second copy of the identity rules is exactly the restatement those checks exist to
    replace. *)

(* The path AS WRITTEN, which is the executable's identity here for the reason {!program_path}
   gives: `../support/probe.exe` and a local `probe.exe` are different programs, and reducing both
   to a basename made a rule running the first count as the runner of the second -- crediting a
   local executable with a declaration made elsewhere, and hiding that nothing runs it (Codex P2,
   round 2 of PR #457). *)
let exes_run stanza =
  List.filter_map (executables_run stanza) ~f:(fun (_cwd, command) ->
      match command with
      | Runs path | Runs_dependency path -> Some (`File path)
      | Runs_public name -> Some (`Public name)
      | _ -> None)
  |> List.dedup_and_sort ~compare:Poly.compare

(** A directory-qualified path with its [.] and [..] segments resolved, so that two spellings of one
    program compare equal and two programs never do. [..] above the root is kept, since a path
    leaving the workspace names something this scan cannot place and must not conflate with a local
    program. *)
let normalize_path path =
  let parts = String.split path ~on:'/' in
  List.fold parts ~init:[] ~f:(fun acc part ->
      match part with
      | "" | "." -> acc
      | ".." -> ( match acc with ".." :: _ | [] -> ".." :: acc | _ :: rest -> rest)
      | part -> part :: acc)
  |> List.rev |> String.concat ~sep:"/"

(** A file command's path relative to its stanza. Literal paths follow [chdir]; dependency
    expansions retain the stanza-relative path Dune resolves before the action runs. This says
    nothing about the process's configuration search, which still starts from its action cwd. *)
let command_file_path ~cwd = function
  | Runs path -> Some (in_subdir cwd path)
  | Runs_dependency path -> Some path
  | Runs_public _ | External | Unrecognized _ | Unknown_directory _ | Path_rewritten _ -> None

(** Every program a stanza runs, resolved to a workspace-relative path, with the variables pinned
    around THAT run.

    For literal paths the working directory is part of the identity: [(chdir ../a (run probe.exe))]
    in a rule under [b] runs [a]'s program, not [b]'s, so resolving only the rule's own subdirectory
    would report the real program as unrun and credit a same-named local one with this rule's
    declarations (Codex P2, round 4 of PR #484). [commands_in] already tracked the directory for the
    configuration search; this is the same fact answering a second question. Dependency expansions
    instead keep the stanza-relative path from which Dune resolves them. *)
let runs_of_with_multiplicity ~subdir stanza =
  List.filter_map (executables_run_with_pins_preserving_multiplicity stanza)
    ~f:(fun (cwd, pinned, command) ->
      match command with
      (* A FILE is resolved to a workspace-relative path -- the working directory is part of its
         identity, since `(chdir ../a (run probe.exe))` in a rule under `b` runs `a`'s program. A
         PUBLIC name is not a path and is carried as written: `%{bin:pkg.probe}` names the same
         program from anywhere, and `classify_command` keeps the two apart precisely so a `(run
         ./pkg.probe)` here is not credited to the executable installed under that name
         (gh-ocannl-783). *)
      | (Runs _ | Runs_dependency _) as command ->
          Option.map (command_file_path ~cwd command) ~f:(fun path ->
              (`File (normalize_path (in_subdir subdir path)), pinned))
      | Runs_public name -> Some (`Public name, pinned)
      | _ -> None)

(** The set-like counterpart to {!runs_of_with_multiplicity}. *)
let runs_of ~subdir stanza =
  runs_of_with_multiplicity ~subdir stanza |> List.dedup_and_sort ~compare:Poly.compare

(** The public names a stanza gives, in the order it gives them. [(public_names a b)] pairs
    POSITIONALLY with [(names a b)], which is what lets one name of an [(executables …)] be asked
    about on its own (gh-ocannl-747); [-] is dune's placeholder for a name that is not installed. *)
let public_names stanza =
  match field stanza "public_names" with
  | Some args -> List.filter_map args ~f:(function Sexp.Atom p -> Some p | _ -> None)
  | None -> ( match field stanza "public_name" with Some [ Sexp.Atom p ] -> [ p ] | _ -> [])

(* Both identities an executable can be run under: the local `probe.exe` a `%{dep:…}` names, and the
   public name a `%{bin:pkg.probe}` resolves to, which `classify_command` already records as `Runs
   "pkg.probe"`. Searching only for the first left a public-name runner unrecognised, and its
   executable reported as though nothing ran it (Codex P2, round 3 of PR #457).

   A rule OUTSIDE a `(subdir gen …)` runs the executable declared inside it as `gen/probe.exe`, so
   the executable answers to both spellings (Codex P2, round 4). *)
let program_public_name stanza ~index =
  match List.nth (public_names stanza) index with
  | Some public when not (String.equal public "-") -> Some public
  | _ -> None

(** Each PROGRAM an [(executable)]/[(executables)] stanza declares, paired with the stanzas that run
    it. One name is one program: a rule running `b.exe` is not a runner of `a` (gh-ocannl-747).

    [runner_stanzas] pairs each candidate runner with the SUBDIRECTORY it was found in, and defaults
    to [stanzas] in [subdir]. A caller descending into a [(subdir …)] passes the whole file, since a
    top-level rule may run a nested executable — and it has to pass each rule's own subdirectory
    along with it, because the path a rule writes is relative to where the rule lives. Resolving
    both sides to a directory-qualified path is what tells `(subdir a (rule … probe.exe))` from
    `(subdir b (rule … probe.exe))`: comparing the written path against an unqualified `probe.exe`
    made each a runner of the other's program, so an unrun executable in [a] could inherit [b]'s
    declaration (Codex P2, round 3 of PR #484). It is also what keeps `../support/probe.exe` a
    different program from the local one, which is why the path is matched AS WRITTEN and not by
    basename (Codex P2, round 2 of PR #457).

    A public name is not a path and is compared as written: [%{bin:pkg.probe}] names the same
    program from anywhere, which is what `classify_command` records as {!Runs_public}
    (gh-ocannl-783). *)
let program_runners ?(subdir = "") ?runner_stanzas stanzas stanza =
  let runner_stanzas =
    match runner_stanzas with
    | Some runners -> runners
    | None -> List.map stanzas ~f:(fun s -> (subdir, s))
  in
  let names = match names_of stanza with [] -> [ "<unnamed>" ] | names -> names in
  List.mapi names ~f:(fun index name ->
      let canonical = normalize_path (in_subdir subdir (name ^ ".exe")) in
      let public = program_public_name stanza ~index in
      ( name,
        List.filter_map runner_stanzas ~f:(fun (runner_subdir, s) ->
            (* The runs of THIS program, and the variables pinned around each of them. A pin counts
               only where it is in force at every run of this program: an unpinned run of a HELPER
               beside it says nothing about the subject (Codex P2, round 4), and a pin around the
               helper alone protects nothing here (Codex P1, round 1). *)
            let mine =
              List.filter_map (runs_of ~subdir:runner_subdir s) ~f:(fun (identity, pinned) ->
                  match (identity, public) with
                  | `File resolved, _ when String.equal resolved canonical -> Some pinned
                  | `Public name, Some public when String.equal name public -> Some pinned
                  | _ -> None)
            in
            match mine with
            | [] -> None
            | first :: rest -> Some (s, List.fold rest ~init:first ~f:Set.inter)) ))

(** Dune's own main-module rule (gh-ocannl-747): the executable named [a] is built from the module
    [a] of the stanza's module set, and every module that is no name's main module is linked into
    all of them. Matched case-insensitively, since a module name is the capitalized source basename
    and the [(names …)] field spells the file's.

    What it decides is attribution. Before it, an [(executables (names a b) (modules a b))] stanza
    combined both programs into one subject, so a rule running EITHER counted as a runner of both:
    with `a.ml` calling the initializer and only `b.exe`'s rule omitting the declaration, `a` was
    reported undeclared over a rule that runs neither its main module nor its initializer. *)
let main_module_of modules name =
  List.find modules ~f:(fun m -> String.equal (String.lowercase m) (String.lowercase name))

(** The modules of [stanza] that belong to the program called [name]: its own main module, plus
    every module that is no name's main module and so is linked into all of them. *)
let program_modules stanza ~modules ~name =
  let mains = List.filter_map (names_of stanza) ~f:(main_module_of modules) in
  Option.to_list (main_module_of modules name)
  @ List.filter modules ~f:(fun m -> not (List.mem mains m ~equal:String.equal))

(** The stanza heads that name their own modules, and so can be asked what those modules call. *)
let module_bearing_heads = [ "test"; "tests"; "executable"; "executables"; "library" ]

(** The module names a [(modules …)] field lists EXPLICITLY, or [None] where the field is absent or
    reaches for dune's default set.

    Both of those mean the same thing to a reader of the file alone: the stanza's modules are
    whatever the directory holds and no other stanza claims. [(test (name t))] with no [(modules …)]
    at all is the common shape of it — dune builds [t.ml] — and [(modules :standard \ helper)] is
    the same default written down (Codex P2, round 2). Treating either as "names no modules" made a
    stanza own nothing, which turned a required declaration into a stale one. *)
type module_set =
  | Named of string list  (** the field lists them, and no default is involved *)
  | Default_less of string list
      (** the default set, less the modules subtracted from it. [(modules :standard \ helper)] is
          this with [helper] subtracted, and an absent field is this with nothing subtracted.
          Resolving the subtraction matters as much as resolving the default: a stanza that EXCLUDES
          a module does not link it, so demanding a declaration of it would be a demand about a
          module the test never builds (Codex P2, round 3). *)

(* Dune's ordered-set language, evaluated with its GROUPING rather than flattened.

   `\` is a binary difference between what stands to its left and what stands to its right, WITHIN
   the parentheses that hold it -- so `(modules (:standard \ helper) guard)` subtracts `helper` from
   the default set and then adds `guard`, and flattening the whole field to `:standard \ helper
   guard` subtracted `guard` as well (Codex P2, round 6 of PR #484). A module wrongly subtracted is
   a module no stanza claims, which takes its reads out of every check phrased over a stanza's
   modules -- silently.

   The result of evaluating a set is what it includes, what it subtracts, and whether `:standard` is
   among its terms; a nested set contributes all three to the one that holds it. Over-subtracting
   remains the safe direction where a term cannot be evaluated, since what falls out of one stanza's
   claim is caught by the census over sources no stanza claims. *)
type ordered_set = { standard : bool; included : string list; excluded : string list }

let empty_set = { standard = false; included = []; excluded = [] }

(* A term that INCLUDES a name cancels an exclusion of it made elsewhere in the same set: `(modules
   (main guard \ guard) guard)` links `guard`, the nested difference having been undone by the term
   beside it. Keeping both and subtracting at the end dropped it (Codex P2, round 8). *)
let union a b =
  {
    standard = a.standard || b.standard;
    included = a.included @ b.included;
    excluded =
      List.filter a.excluded ~f:(fun m -> not (List.mem b.included m ~equal:String.equal))
      @ List.filter b.excluded ~f:(fun m -> not (List.mem a.included m ~equal:String.equal));
  }

let difference left right =
  {
    standard = left.standard;
    (* What the right-hand side would have ADDED is what the left loses; what it subtracts in turn
       is a nesting this language admits and dune resolves the same way. *)
    included =
      List.filter left.included ~f:(fun m -> not (List.mem right.included m ~equal:String.equal));
    (* An exclusion is only meaningful against `:standard`, whose members are not known here. Where
       the left side is a CONCRETE set the subtraction has already happened above, and carrying a
       symbolic exclusion out of it let `(guard \ guard)` -- an empty set -- take `guard` out of a
       `:standard` beside it (Codex P2, round 9 of PR #484). *)
    excluded = (if left.standard then left.excluded @ right.included else left.excluded);
  }

let rec eval_ordered_set terms =
  match List.split_while terms ~f:(fun t -> not (Sexp.equal t (Sexp.Atom "\\"))) with
  | left, [] -> List.fold left ~init:empty_set ~f:(fun acc term -> union acc (eval_term term))
  | left, _ :: right -> difference (eval_ordered_set left) (eval_ordered_set right)

and eval_term = function
  | Sexp.Atom ":standard" -> { empty_set with standard = true }
  | Sexp.Atom name -> { empty_set with included = [ name ] }
  | Sexp.List terms -> eval_ordered_set terms

let explicit_modules stanza =
  match field stanza "modules" with
  | None -> Default_less []
  | Some args ->
      let set = eval_ordered_set args in
      (* A subtraction has already removed what it removes, so what is left is the set. Under
         `:standard` the exclusions are what a caller needs, the default set not being known
         here. *)
      if set.standard then Default_less set.excluded
      else Named (List.dedup_and_sort set.included ~compare:String.compare)

(** The modules a stanza owns, given every module the directory holds. Dune's default set is the
    directory less what other stanzas claim, which is what makes an explicit list elsewhere in the
    file narrow this one — and less whatever this stanza itself subtracts. *)
let modules_of ?(directory_modules = []) stanzas stanza =
  match explicit_modules stanza with
  | Named modules -> modules
  | Default_less excluded ->
      let claimed =
        List.concat_map stanzas ~f:(fun other ->
            match explicit_modules other with Named modules -> modules | Default_less _ -> [])
        @ excluded
        |> List.map ~f:String.lowercase
        |> Set.of_list (module String)
      in
      List.filter directory_modules ~f:(fun m -> not (Set.mem claimed (String.lowercase m)))

(** The modules a directory holds, from the repository-relative [paths] of the sources a scan was
    handed and the directory's [stanzas]: the basename of every plain [.ml] directly in [dir] ([""]
    or [.] for the root) -- omitting dotted [(select)] arms such as [helper.real.ml] -- plus the
    logical target module of every [(select <target>.ml from …)] in [stanzas] (gh-ocannl-2482). What
    {!modules_of} takes as [directory_modules]. *)
let directory_modules ?(stanzas = []) ~dir paths =
  let dir = in_subdir "" dir in
  let from_paths =
    List.filter_map paths ~f:(fun path ->
        let parent = in_subdir "" (Stdlib.Filename.dirname path) in
        if String.equal parent dir then
          match String.chop_suffix (Stdlib.Filename.basename path) ~suffix:".ml" with
          | Some stem when not (String.contains stem '.') -> Some stem
          | _ -> None
        else None)
  in
  let from_selects =
    List.concat_map stanzas ~f:(fun stanza ->
        List.filter_map (select_arms stanza) ~f:(fun (target, _arm) ->
            String.chop_suffix (Stdlib.Filename.basename target) ~suffix:".ml"))
  in
  let seen = Hash_set.create (module String) in
  List.filter (from_paths @ from_selects) ~f:(fun m ->
      let key = String.lowercase m in
      if Hash_set.mem seen key then false
      else (
        Hash_set.add seen key;
        true))

(** The modules a stanza tells dune have no implementation, lowercased: an [.mli] runs nothing, so a
    scan handed no [.ml] for one of them is missing no input. *)
let modules_without_implementation stanza =
  List.concat_map [ "modules_without_implementation"; "virtual_modules" ] ~f:(fun name ->
      match field stanza name with
      | Some args ->
          List.filter_map args ~f:(function Sexp.Atom m -> Some (String.lowercase m) | _ -> None)
      | None -> [])

type program = {
  program : string;  (** the name dune builds [<program>.exe] from *)
  own_modules : string list;  (** {!program_modules}: its main module and the shared ones *)
  rule_runners : (Sexp.t * (string, String.comparator_witness) Set.t) list;
      (** {!program_runners}: the stanzas that run it by name, each with what it pins *)
}
(** One program of a stanza that declares programs. *)

type stanza_programs = {
  programs_head : string;  (** [test], [tests], [executable] or [executables] *)
  stanza_modules : string list;  (** {!modules_of}: every module the stanza links *)
  without_implementation : string list;  (** {!modules_without_implementation} *)
  runs_itself : bool;
      (** a [(test)]/[(tests)] stanza: dune runs each of its programs on its own alias, beside
          whatever [rule_runners] run it. Whether a caller counts the stanza, the rules or both is
          the caller's question: [generated_lock_scan] and [env_var_deps]' width pin both count both
          (every concurrent run sweeps the same artifacts; a rule re-running a test by name can
          select cc where the stanza does not, ahrefs/ocannl#1901). *)
  programs : program list;  (** one per name, in [(names …)] order *)
}

(** The stanza heads that declare programs, which {!val-stanza_programs} answers for. *)
let program_heads = [ "test"; "tests"; "executable"; "executables" ]

(** The programs a [(test)], [(tests)], [(executable)] or [(executables)] stanza declares, or [None]
    for any other stanza: its module set resolved against [directory_modules] and its [group] (the
    stanzas dune applies in the same directory), each name's own modules, and the runners
    {!program_runners} finds among [runner_stanzas] — whose coordinates [subdir] is in. The one
    reading [env_var_deps] and [generated_lock_scan] each rebuilt (ahrefs/ocannl#1749). *)
let stanza_programs ?subdir ?runner_stanzas ~directory_modules group stanza =
  match head stanza with
  | Some programs_head when List.mem program_heads programs_head ~equal:String.equal ->
      let modules = modules_of ~directory_modules group stanza in
      Some
        {
          programs_head;
          stanza_modules = modules;
          without_implementation = modules_without_implementation stanza;
          runs_itself = List.mem [ "test"; "tests" ] programs_head ~equal:String.equal;
          programs =
            List.map (program_runners ?subdir ?runner_stanzas group stanza)
              ~f:(fun (program, rule_runners) ->
                {
                  program;
                  own_modules = program_modules stanza ~modules ~name:program;
                  rule_runners;
                });
        }
  | _ -> None

(** Whether a scan handed no source for module [m] of the stanza is missing an input: false of a
    module the stanza declares has no implementation. *)
let needs_source programs m =
  not (List.mem programs.without_implementation (String.lowercase m) ~equal:String.equal)
