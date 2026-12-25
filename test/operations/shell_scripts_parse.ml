(* Every shell script in the repository parses, checked by the shell its shebang names.

   Nothing else in `dune build @check` or `dune runtest` looks at shell at all, and the repository
   runs a fair amount of it in places where a syntax error is expensive and late-discovered:
   `scripts/setup-ocaml-env.sh` is the SessionStart hook, so a broken one greets every session with
   a failing hook rather than a failing test; `tools/test-run.sh` fronts every suite run, and its
   Windows-only branches are exercised so rarely that CI added a step of its own to keep them from
   rotting. During PR #438 `bash -n` was run by hand about a dozen times and caught real breakage
   twice -- an edit that produced `D_IGN_PARENT="93.$$"# comment` (a `#` that starts no comment
   there, so the line is not the assignment it reads as), and a scratch harness whose sed-driven
   mutations kept emitting invalid shell until it grew a `bash -n` guard of its own. Both were found
   because someone thought to run the parser; nothing made them run it.

   `-n` parses and executes nothing, so this costs one short-lived process per script and cannot run
   anything the scripts do. That property is load-bearing rather than incidental, and two rules
   below exist to keep it: only shells whose `-n` means "parse only" are ever invoked, and only
   shebang options that cannot redirect what is read are carried through. The one thing this file
   does execute is its own literal fixtures: {!Errexit_execution_controls} runs them under bash to
   measure the errexit scans against the shell. No repository script is ever run.

   {!Real_dune_legs} attributes literal real-Dune calls in manifest members and their sourced
   siblings. The analysis follows named calls through the shared shell structure and reads only
   literal runner registrations and inline leg gates. Computed commands and eval are outside that
   boundary.

   {1 How the scripts are found}

   By the rule's `(glob_files_rec ../../*.sh)` dependency, not by `git ls-files`. The glob is what
   makes a new script covered the day it lands, and -- the part git cannot do from inside a dune
   action -- it is also what makes dune RERUN this check when a script changes. A list recovered
   from git would leave the rule depending on nothing that moves when a script is edited, so the
   first run's pass would be served from cache forever after, which is the failure mode this
   repository keeps rediscovering. (`(universe)` would force the reruns, at the price of running
   every check on every dune invocation; the glob gets both properties for free.)

   The glob is over dune's view of the source tree, which also reaches scripts git does not track --
   deliberately: a scratch harness that keeps generating invalid shell is exactly the case PR #438
   hit, and one that lives in `tools/` for an afternoon is worth the same parse.

   Dune's scan skips dot-directories, which used to leave `.github/scripts/*.sh` uncovered, and the
   floor below did NOT catch that -- the twelve visible scripts keep it satisfied however many
   hidden ones are broken (Codex review round 3). The root `dune` names `.github` into the scan
   instead, and says there why it names that one and not `.claude/`. The floor is still worth having
   for what it does cover: a directory that drops out of the scan entirely.

   {1 The shebang is a command line, not a name}

   The first version of this check read the shebang for a word and threw the rest away, which is
   wrong in three ways that all have the same shape (Codex review round 2 on PR #454, three P2s):
   `#!/usr/bin/env -S -u FOO bash` names `FOO` as the interpreter if you take the first token
   without a leading dash, since `-u` has an operand; `#!/usr/bin/env -S bash -O extglob` parses
   only with `-O extglob`, so dropping it turns a valid script into a reported syntax error; and
   `#!/bin/dash` collapsed to `sh` is checked by whatever the host calls `sh`, which on macOS is
   bash -- so `function f() { :; }`, which dash rejects, would be reported as parsing.

   So {!Shebang.parse} reads the line as the command line it is -- but as the KERNEL builds it,
   which is the correction of round 3: everything after the interpreter path is ONE argument, not a
   word list. Only `env`'s `-S`/`--split-string` splits it, which is what that option exists for.
   The difference is not academic in either direction. `#!/usr/bin/env -u FOO bash` hands env the
   single argument `-u FOO bash`, so env unsets a variable named " FOO bash" and execs the script
   itself -- measured here, it does not reach bash, it HANGS (the kernel re-enters the same shebang
   until it gives up). And `#!/bin/bash -O extglob` hands bash the single argument `-O extglob`,
   which bash rejects with "invalid option". Reading either as a word list made this check pin a
   broken script as valid; both are now refused, naming the kernel semantics and pointing at `-S`.

   Beyond that, what the parser will not do is guess. An interpreter outside {!parse_only_shells} is
   refused rather than run, because `-n` means "parse only" for shells and something else entirely
   for a `python3` that a `.sh` file might name -- `perl -n` wraps the program in a read loop and
   RUNS it. An option in {!Shebang.refused_short}/{!Shebang.refused_long} is refused too, because
   `-c` and `-s` make the shell read its program from somewhere other than the file and `--version`
   exits before reading it at all. Every other option is carried through to the shell, which is the
   authority on its own: a universal "harmless flags" list is a guess, and it was wrong for
   `#!/bin/dash -B`. An `env` shebang that assigns a variable or asks for `-0` output is refused for
   the same reason -- the first changes the environment the lookup happens in, and the second is an
   `env` invocation that exits 125 rather than running anything. Refused means a failing verdict
   naming the token, not a silent pass.

   The per-format refusal catalogue covers the lexical and execution-context branches directly.
   Shebang parsing remains a closed table of exact rendered results on literal first lines.
   Interpreter lookup depends on the host, and parser stderr comes from that host's executable;
   those diagnostics stay outside per-format extraction.

   {!shebang_cases} pins that parser on synthetic lines -- the three above among them -- since the
   repository's own scripts exercise two shapes of the grammar and would not notice the rest
   regressing.

   {1 What the golden holds}

   The parser table, then one line per script, so that a script dropping out of the scan is visible
   in the diff, plus two claims that are NOT promotable: a floor on how many scripts were reached,
   and the presence of the two scripts named above. The diff alone would not do -- a scan that finds
   nothing produces an empty golden, and `dune promote` would record it.

   Which shell checked which script goes to stderr, which a `(test)` diff does not read, because it
   is machine-dependent: a host without `dash` checks a dash script with another POSIX shell. *)

open Base
open Stdio

(* The dependency set arrives as a `@<path>` response file, because a list that grows with the
   repository does not belong on a Windows command line (gh-ocannl-1748); see
   [Test_scan.Scan_argv]. *)
module Refusals = Test_scan.Refusal_control_manifest

let argv = Test_scan.Scan_argv.expand Stdlib.Sys.argv
let base_dir = Test_scan.Dune_stanza_scan.base_dir
let repo_relative = Test_scan.Dune_stanza_scan.repo_relative

(* The scripts tracked when this check was written, and the floor it holds the scan to. A floor
   rather than a count: adding a script must not make anyone promote a number, while a scan that
   stops reaching a directory has to fail rather than shrink the golden. *)
let script_floor = 12

(** Well below the repository's count of [trap] commands (gh-ocannl-2332). *)
let trap_floor = 40

(** Well below the repository's count of standalone [tools/*.sh] scripts checked for an unset-locale
    startup guard (gh-ocannl-2484). *)
let locale_guard_floor = 8

(* Named because their breakage is not discovered by a test run: the first is the SessionStart hook,
   the second is what runs the suite. If the scan can no longer see these two it is not seeing the
   repository, whatever else it found. *)
let must_be_scanned = [ "scripts/setup-ocaml-env.sh"; "tools/test-run.sh" ]

module Shebang = struct
  (** What a script's first line says about how to parse it.

      {1 Why this grammar accepts no arguments at all}

      Seven review rounds on PR #454 went into reconstructing what the kernel, `env` and the shell
      would do with a shebang, and the option surface was wrong in both directions to the end:

      - round 6's P1 -- `#!/usr/bin/env -S bash helper.sh` built `bash helper.sh -n target`, and a
        shell stops processing options at its first operand, so `-n` became an argument and bash
        EXECUTED helper.sh (measured, with a marker file);
      - round 7's P1 -- `#!/usr/bin/env -S zsh --exec` builds `zsh -n --exec path`, and zsh's named
        options make `--exec` turn execution back ON after `-n` turned it off;
      - and round 7 again, in the other direction: `bash -n --posix path` exits 2, "invalid option",
        because bash wants its GNU long options BEFORE the short ones -- so the round-6 guard of
        putting `-n` first turned a shebang the table explicitly accepts into a reported syntax
        error (measured, both orderings).

      Placing `-n` is thus not safe in either position, and no ordering rule fixes an option that
      re-enables execution. Each of those was a fix for the round before it. So the grammar accepts
      a shell and NOTHING ELSE: the invocation is always exactly [<shell> -n <path>], with nothing
      from the shebang between the program and the file, and there is no argument surface left to be
      wrong about. What is accepted:

      - no shebang: the file is sourced, checked under both `sh` and `bash`;
      - [#!<path>], where the basename is in {!parse_only_shells};
      - [#!/usr/bin/env <shell>], and the same through [-S <shell>] / [-S<shell>] /
        [--split-string=<shell>].

      Everything else -- any argument to the shell, any `env` option, any `NAME=VALUE` assignment,
      an interpreter outside the whitelist -- is REFUSED: a failing verdict naming what could not be
      vouched for, never a silent pass. Nothing in this repository uses any of it, and a script that
      later wants to gets a message saying exactly why this check will not speak for it.

      The whitelist itself is load-bearing: `-n` means "parse only" for shells and something else
      entirely elsewhere -- `python3 -n` is an error and `perl -n` wraps the program in a read loop
      and RUNS it -- and a `.sh` file is free to name one of those. *)
  type t =
    | Sourced
        (** No shebang: the file is sourced rather than run, so it has no interpreter of its own and
            must parse under whichever shell sources it. *)
    | Interp of launch  (** The interpreter the kernel, or `env`, would exec. *)

  (** How the interpreter is found, which is not the same question for the two shebang forms and
      cannot be flattened to a name (round 4).

      A direct `#!/bin/bash` names a FILE, and the kernel execs that file; resolving `bash` on PATH
      instead can run a different build entirely -- on macOS `/bin/bash` is 3.2 while a Homebrew
      `bash` 5 sits earlier on PATH, and 5 accepts `declare -A` and [${v^^}] that 3.2 rejects. That
      skew is on this repository's own macOS CI leg. A shebang going through `env` is a PATH lookup
      by definition, so a name is the faithful reading there. *)
  and launch =
    | Path of string  (** A direct shebang: exec this exact file, as the kernel would. *)
    | Via_env of { env_path : string; command : string }
        (** Selected through `env`: the kernel execs [env_path], which then resolves [command] on
            PATH. BOTH have to exist for the script to launch, and the env binary was the half this
            check did not verify (round 9) -- it accepted `/bin/env` from the table and probed only
            the command, so on a host with just `/usr/bin/env` an unlaunchable script passed. Same
            rule as [Path] now, applied to the binary the kernel actually execs. *)

  let parse_only_shells = [ "sh"; "bash"; "dash"; "ash"; "ksh"; "mksh"; "zsh" ]

  (** POSIX shells that can stand in for one another. Consulted ONLY for the no-shebang case, where
      `sh` and `bash` are this check's own choice of checkers rather than anything the file asked
      for; a shell a shebang actually names is never substituted (round 7). bash is not a member in
      either direction: standing in for dash it accepts what dash rejects, and standing in for bash
      it rejects every bashism. *)
  let posix_family = [ "sh"; "dash"; "ash" ]

  let basename p = List.last_exn (String.split_on_chars p ~on:[ '/'; '\\' ])

  (** The interpreter paths that get `env` semantics. A basename test is not enough (round 8):
      `#!/opt/custom/env bash` was handed env's meaning and resolved `bash` on PATH, while the
      kernel would have tried to exec `/opt/custom/env` -- a path that may not exist, and if it does
      is not necessarily GNU env. These two are what every `env` shebang in the wild names; anything
      else basenamed `env` falls through to the direct-interpreter path, where it is refused for not
      being a shell. *)
  let env_paths = [ "/usr/bin/env"; "/bin/env" ]

  let words line =
    List.filter (String.split_on_chars line ~on:[ ' '; '\t' ]) ~f:(Fn.non String.is_empty)

  let no_arguments who args =
    Printf.sprintf
      "%s is given %s, and this check runs `<shell> -n <file>` and nothing else -- no placement of \
       `-n` is safe among shell options"
      who (String.concat ~sep:" " args)

  (** What `env` would exec, from the single argument the kernel hands it.

      That argument must be a bare command name. Nothing else is accepted, and `-S`/`--split-string`
      is the notable removal (round 10): whether an `env` implementation supports it is a property
      of the BINARY, not of its path -- BSD env and coreutils before 8.30 have no `-S` -- so
      accepting it meant either probing the feature or passing a shebang that fails before the shell
      starts. Neither was necessary, because since round 7 removed shell arguments the payload can
      only ever be a bare command name, which plain `env` resolves without `-S`. The option had
      become pure surface, so it is gone and `#!/usr/bin/env -S bash` is refused pointing at the
      plain spelling.

      `env` options and `NAME=VALUE` assignments are refused for the older reason: they build an
      environment that both the lookup and the shell's own startup depend on, which this check
      cannot reproduce -- `env -S PATH=/definitely/missing bash` exits 127, and a broken `BASH_ENV`
      makes `bash -n` fail a valid file (both measured). *)
  let env_command env_path argument =
    if String.is_prefix argument ~prefix:"-S" || String.is_prefix argument ~prefix:"--split-string"
    then
      Error
        "`env -S` support is a property of the env binary, not its path, and buys nothing here \
         since no shell arguments are accepted -- write `#!/usr/bin/env <shell>`"
    else if String.exists argument ~f:Char.is_whitespace then
      Error
        (Printf.sprintf
           "the kernel passes `%s` to `env` as ONE argument -- there is no command by that name"
           argument)
    else if String.is_prefix argument ~prefix:"-" then
      Error
        (Printf.sprintf
           "`env` option this check cannot vouch for: %s -- it builds an environment the command's \
            parsing depends on"
           argument)
    else if String.contains argument '=' then
      Error
        (Printf.sprintf
           "`env` assignment `%s`: the command is looked up, and parses, in an environment this \
            check cannot reproduce"
           argument)
    else Ok (Via_env { env_path; command = argument })

  let parse first_line =
    (* `#!` must be the file's first two BYTES: the kernel does not look past anything, so `
       #!/bin/bash` is not a shebang -- exec fails ENOEXEC and the caller's shell runs the file with
       `sh` (measured: such a file executes, under sh, not bash). *)
    if not (String.is_prefix first_line ~prefix:"#!") then Ok Sourced
    else
      let body = String.drop_prefix first_line 2 in
      (* A CR belongs to the interpreter PATH as far as the kernel is concerned: a CRLF
         `#!/bin/bash` file fails to exec with "/bin/bash^M: bad interpreter" (126) while `bash -n`
         on it exits 0 -- so normalising the byte away here would report a script that cannot run as
         parsing (round 7, measured). `.gitattributes` pins `*.sh` to LF, which is what makes this a
         guard rather than a routine path. *)
      if String.exists body ~f:(fun c -> Char.equal c '\r') then
        Error
          "the shebang line ends CRLF, and the kernel keeps the CR in the interpreter path (`bad \
           interpreter`); this file needs LF endings"
      else
        match words body with
        | [] -> Ok Sourced
        | first :: _ ->
            (* The kernel splits a shebang in exactly one place: the interpreter path, then the
               whole remainder as a single argument. *)
            let body = String.strip body in
            let argument = String.strip (String.drop_prefix body (String.length first)) in
            let resolved =
              if List.mem env_paths first ~equal:String.equal then
                if String.is_empty argument then Error "`env` with no command"
                else env_command first argument
              else if
                (* Whitelist first on this branch, so that a path this check gives no special
                   meaning to -- `/opt/custom/env`, a `python3` -- is refused for WHAT IT IS rather
                   than for the arguments it happens to carry. *)
                not (List.mem parse_only_shells (basename first) ~equal:String.equal)
              then
                Error
                  (Printf.sprintf "interpreter whose `-n` this check cannot vouch for: %s"
                     (basename first))
              else if String.is_empty argument then Ok (Path first)
              else Error (no_arguments (Printf.sprintf "`%s`" (basename first)) [ argument ])
            in
            Result.bind resolved ~f:(fun launch ->
                let shell =
                  basename (match launch with Path p -> p | Via_env { command; _ } -> command)
                in
                if List.mem parse_only_shells shell ~equal:String.equal then Ok (Interp launch)
                else
                  Error
                    (Printf.sprintf "interpreter whose `-n` this check cannot vouch for: %s" shell))

  (** Whether a first line looks like a shell shebang at all, decided WITHOUT regard to whether
      {!parse} accepts its arguments.

      This is what puts an unsuffixed file into the scan, and it has to be the looser question
      (round 7): `tools/run-tests` carrying `#!/bin/bash -c` is a file this check must report on,
      and keying scope off a successful parse silently dropped exactly those -- the twelve suffixed
      scripts kept the floor satisfied, so a broken executable could vanish from both the golden and
      the check. Mentioning a shell anywhere in the line is deliberately generous: over-including
      costs a refusal that names the file, while under-including costs silence. *)
  let mentions_a_shell first_line =
    (* A word can carry the shell attached to `env`'s split-string option, and both spellings are
       forms {!parse} accepts -- so a predicate that only basenamed the raw word filtered
       `#!/usr/bin/env -Sbash` out of the scan entirely, before anything could report on it (round
       8). Stripping those prefixes here keeps the two in step. *)
    let shell_of word =
      let word = String.strip word in
      let word =
        match String.chop_prefix word ~prefix:"--split-string=" with
        | Some rest -> rest
        | None -> (
            match String.chop_prefix word ~prefix:"-S" with Some rest -> rest | None -> word)
      in
      basename word
    in
    String.is_prefix first_line ~prefix:"#!"
    && List.exists
         (words (String.drop_prefix first_line 2))
         ~f:(fun word -> List.mem parse_only_shells (shell_of word) ~equal:String.equal)

  (** Lines whose SCOPE must hold whatever {!parse} makes of them, pinned separately because the two
      questions come apart: round 7 found scope keyed off a successful parse, which dropped the
      broken files this check exists for, and round 8 found the looser predicate blind to two
      spellings `parse` accepts. Neither bug is visible in the parse table. *)
  let scope_cases =
    [
      ("#!/bin/bash", true);
      ("#!/usr/bin/env bash", true);
      ("#!/usr/bin/env -Sbash", true);
      ("#!/usr/bin/env -S bash", true);
      ("#!/usr/bin/env --split-string=bash", true);
      (* In scope precisely BECAUSE parse refuses them: these are the files that must be
         reported. *)
      ("#!/bin/bash -c", true);
      ("#!/usr/bin/env -S bash helper.sh", true);
      (* Not shell scripts, and not this check's business. *)
      ("#!/usr/bin/env python3", false);
      ("#!/usr/bin/perl", false);
      ("", false);
      (" #!/bin/bash", false);
    ]

  (** How a parse reads in a verdict label, so that the golden is a table of what the parser does
      rather than a column of booleans. *)
  let render = function
    | Ok Sourced -> "sourced"
    | Ok (Interp (Path p)) -> p
    | Ok (Interp (Via_env { env_path; command })) -> command ^ " via " ^ env_path
    | Error reason -> "refused (" ^ reason ^ ")"

  (** The grammar, as a table of lines and what {!parse} must make of them. The repository's own
      scripts exercise two shapes of it; every other entry comes from a review round that found the
      parser wrong about that line, and is kept so the case cannot regress quietly. *)
  let shebang_cases =
    [
      (* What this repository's scripts use. A direct shebang renders as the PATH it names and an
         `env` one as a bare name (round 4): the kernel execs the file `#!/bin/bash` names, while
         `env` performs a PATH lookup. Flattening both to "bash" let a macOS `/bin/bash` 3.2 script
         be accepted by a Homebrew bash 5. *)
      ("#!/bin/bash", "/bin/bash");
      ("#!/usr/bin/env bash", "bash via /usr/bin/env");
      ("#!/bin/sh", "/bin/sh");
      ("#!/bin/dash", "/bin/dash");
      ("", "sourced");
      (* `env -S`, all three spellings (the attached one is round 6's). *)
      ( "#!/usr/bin/env -S bash",
        "refused (`env -S` support is a property of the env binary, not its path, and buys nothing \
         here since no shell arguments are accepted -- write `#!/usr/bin/env <shell>`)" );
      ( "#!/usr/bin/env -Sbash",
        "refused (`env -S` support is a property of the env binary, not its path, and buys nothing \
         here since no shell arguments are accepted -- write `#!/usr/bin/env <shell>`)" );
      ( "#!/usr/bin/env --split-string=bash",
        "refused (`env -S` support is a property of the env binary, not its path, and buys nothing \
         here since no shell arguments are accepted -- write `#!/usr/bin/env <shell>`)" );
      (* Not a shebang: `#!` must be the first two bytes, so the file is run by the caller's shell
         and gets the no-shebang treatment (round 5). *)
      (" #!/bin/bash", "sourced");
      (* CRLF: the kernel keeps the CR in the interpreter path, so the file cannot exec (126) even
         though `bash -n` on it exits 0 (round 7). *)
      ( "#!/bin/bash\r",
        "refused (the shebang line ends CRLF, and the kernel keeps the CR in the interpreter path \
         (`bad interpreter`); this file needs LF endings)" );
      (* No arguments, in either direction and for every reason rounds 5 to 7 found: an operand is
         EXECUTED (round 6's P1, measured with a marker), `--exec` turns execution back on after
         `-n` turned it off (round 7's P1), `-t` makes `bash -n` exit 0 on a file whose second line
         is a syntax error, `--` makes `-n` the filename (127), and `bash -n --posix` is itself
         rejected (2) because bash wants long options first. No placement of `-n` is safe among
         them, so none of them is accepted. *)
      ( "#!/bin/bash helper.sh",
        "refused (`bash` is given helper.sh, and this check runs `<shell> -n <file>` and nothing \
         else -- no placement of `-n` is safe among shell options)" );
      ( "#!/bin/zsh --exec",
        "refused (`zsh` is given --exec, and this check runs `<shell> -n <file>` and nothing else \
         -- no placement of `-n` is safe among shell options)" );
      ( "#!/bin/bash --posix",
        "refused (`bash` is given --posix, and this check runs `<shell> -n <file>` and nothing \
         else -- no placement of `-n` is safe among shell options)" );
      ( "#!/bin/bash -eu",
        "refused (`bash` is given -eu, and this check runs `<shell> -n <file>` and nothing else -- \
         no placement of `-n` is safe among shell options)" );
      ( "#!/bin/bash -O extglob",
        "refused (`bash` is given -O extglob, and this check runs `<shell> -n <file>` and nothing \
         else -- no placement of `-n` is safe among shell options)" );
      (* Kernel semantics (round 3): everything after the interpreter path is ONE argument, so an
         `env` shebang without `-S` names no command. This one measurably HANGS -- env execs the
         script, which re-enters the same shebang. *)
      ( "#!/usr/bin/env -u FOO bash",
        "refused (the kernel passes `-u FOO bash` to `env` as ONE argument -- there is no command \
         by that name)" );
      (* `env` builds an environment, and both the lookup and the shell's startup depend on it
         (rounds 5 and 6). Refused rather than emulated. *)
      ( "#!/usr/bin/env PATH=/missing",
        "refused (`env` assignment `PATH=/missing`: the command is looked up, and parses, in an \
         environment this check cannot reproduce)" );
      ( "#!/usr/bin/env -i",
        "refused (`env` option this check cannot vouch for: -i -- it builds an environment the \
         command's parsing depends on)" );
      (* `env` semantics belong to the canonical paths, not to every basename `env` (round 8): the
         kernel would try to exec `/opt/custom/env`, which may not exist and need not be GNU env,
         while this check was resolving `bash` on PATH and passing the file. *)
      ("#!/opt/custom/env bash", "refused (interpreter whose `-n` this check cannot vouch for: env)");
      (* Both accepted env paths are named in the rendering, because BOTH have to exist for the
         script to launch and they are not equally present -- most distributions ship only
         /usr/bin/env, and round 9 caught this check accepting /bin/env without asking. *)
      ("#!/bin/env bash", "bash via /bin/env");
      (* An interpreter whose `-n` is not a parse at all. *)
      ( "#!/usr/bin/env python3",
        "refused (interpreter whose `-n` this check cannot vouch for: python3)" );
    ]
end

(** Variables that make a shell parse something other than -- or in addition to -- the file it is
    handed, cleared for the child. `BASH_ENV` is the sharp one: bash expands and PARSES it before a
    non-interactive script, so an exported `BASH_ENV` pointing at a file with a syntax error makes
    `bash -n` fail every valid script in the repository (measured). `ENV` is its POSIX-shell
    counterpart, and `SHELLOPTS`/`BASHOPTS` set shell options at startup, which can reach the
    grammar. Clearing them is better than declaring them as dune dependencies: the check should not
    depend on the ambient environment at all, and a variable that cannot influence the run needs no
    dependency edge (Codex review round 6). *)
let cleared_variables = [ "BASH_ENV"; "ENV"; "SHELLOPTS"; "BASHOPTS" ]

let isolated_environment =
  lazy (Fresh_process.strip_env_vars ~names:cleared_variables (Unix.environment ()))

(** Run [prog -n args… path] with stdin closed, an isolated environment, and both output streams
    captured; return the exit status together with what the shell said.

    The argument vector is fixed -- program, `-n`, file -- and nothing from the shebang goes into
    it. That is what makes the promise to execute nothing structural rather than a property of the
    parser: round 6's P1 (`bash helper.sh -n target` executed helper.sh) and round 7's (`zsh -n
    --exec path` turns execution back on) both needed a shebang token to reach this vector, and none
    can. It also removes the ordering question round 7 raised in the other direction, where `bash -n
    --posix path` exits 2 because bash wants long options first.

    A missing [prog] arrives as exit 127 on Unix (the forked child cannot exec and exits with it)
    and as [Unix_error] on Windows; both mean the same thing here, so both become [None]. *)
let parse_check prog path =
  let tmp = Stdlib.Filename.temp_file "ocannl_shell_parse" ".log" in
  let devnull = if Stdlib.Sys.win32 then "NUL" else "/dev/null" in
  Exn.protect
    ~finally:(fun () -> try Stdlib.Sys.remove tmp with _ -> ())
    ~f:(fun () ->
      let out = Unix.openfile tmp [ Unix.O_WRONLY; Unix.O_TRUNC ] 0o600 in
      let inp = Unix.openfile devnull [ Unix.O_RDONLY ] 0o400 in
      let argv = [| prog; "-n"; path |] in
      let status =
        Exn.protect
          ~finally:(fun () ->
            Unix.close out;
            Unix.close inp)
          ~f:(fun () ->
            match Unix.create_process_env prog argv (force isolated_environment) inp out out with
            | pid -> Some (snd (Unix.waitpid [] pid))
            | exception Unix.Unix_error _ -> None)
      in
      match status with
      | None | Some (Unix.WEXITED 127) -> None
      | Some status -> Some (status, String.strip (In_channel.read_all tmp)))

(** Whether [prog] exists here and can be executed, probed once per name by handing it a file that
    is a valid script in every shell there is.

    "Exists" is the question, deliberately, and it is not the same as "passed the probe". An earlier
    version answered false whenever the probe exited nonzero, which quietly conflated a missing
    binary with a present one that rejected `:` -- and since a false answer sends [resolve] to a
    substitute, a broken or non-shell interpreter would have been swapped out and the script judged
    by a DIFFERENT shell than its shebang names, silently. That is the same class of defect as the
    stand-in the round-2 review caught. So only a failure to exec at all (see [parse_check]) counts
    as absent; anything that ran keeps its verdict, and a `bash` on PATH that cannot parse `:` is a
    reported failure rather than a reason to consult another shell. *)
let available =
  let cache = Hashtbl.create (module String) in
  fun prog ->
    Hashtbl.find_or_add cache prog ~default:(fun () ->
        let tmp = Stdlib.Filename.temp_file "ocannl_shell_probe" ".sh" in
        Exn.protect
          ~finally:(fun () -> try Stdlib.Sys.remove tmp with _ -> ())
          ~f:(fun () ->
            Out_channel.write_all tmp ~data:":\n";
            Option.is_some (parse_check prog tmp)))

(** The shells that may stand in for [shell] when it is not installed, in preference order.

    Only within the POSIX family, and bash is not a member of it in either direction. Checking a
    dash script with bash is what the review objected to (bash accepts what dash rejects, so the
    check passes vacuously); checking a BASH script with dash is worse in the other direction --
    dash rejects arrays, [\[\[], and process substitution, so every bashism becomes a reported
    syntax error in a script that is perfectly valid. bash's absence is therefore a failure, not a
    substitution, and so is ksh's and zsh's. The narrow remaining case -- `sh` where the host has
    only `dash`, or the reverse -- is a genuine equivalence, and it is still announced. *)
let stand_ins shell =
  if List.mem Shebang.posix_family shell ~equal:String.equal then
    List.filter Shebang.posix_family ~f:(Fn.non (String.equal shell))
  else []

(** Whether a path names something this host can execute. Existence is not enough -- a present but
    non-executable interpreter fails exec just as surely -- so this asks the kernel's question. *)
let executable path =
  try
    Unix.access path [ Unix.X_OK ];
    true
  with Unix.Unix_error _ -> false

(** Where Git for Windows keeps the shells it ships, most preferred first; empty off Windows.

    `C:\Windows\System32\bash.exe` is the WSL launcher stub, and on a stock Windows runner image
    System32 precedes Git's `bin` on PATH. The stub is not a shell and parses nothing: it prints
    "Windows Subsystem for Linux has no installed distributions." and exits nonzero without ever
    opening the file. It is also not something [available] may call absent, and must not become one:
    it EXECS, so "exists" is the true answer to the question that function asks, and answering false
    there would send a present-but-broken shell to a stand-in and judge a script by a grammar its
    shebang never named -- the defect its comment above records. The shadowing is a defect of the
    LOOKUP, so it is fixed in the lookup: a shell Git ships is named by its own absolute path, which
    nothing on PATH can precede.

    The environment variables come first because they are what a non-default install has;
    `C:\Progra~1\Git` is the last resort and the same 8.3 spelling `ci.yml` pins for its Git Bash
    smoke step -- space-free, because a path with a space is a path something downstream will
    eventually split. *)
let windows_git_roots =
  lazy
    (if not Stdlib.Sys.win32 then []
     else
       let under name suffix =
         match Stdlib.Sys.getenv_opt name with
         | Some dir when not (String.is_empty dir) ->
             [ List.fold suffix ~init:dir ~f:Stdlib.Filename.concat ]
         | _ -> []
       in
       under "ProgramFiles" [ "Git" ] @ under "ProgramW6432" [ "Git" ]
       @ under "ProgramFiles(x86)" [ "Git" ]
       @ under "LOCALAPPDATA" [ "Programs"; "Git" ]
       @ [ {|C:\Progra~1\Git|} ])

(** The absolute path of [command] as Git for Windows ships it, if it ships it and it runs.

    `bin\<shell>.exe` before `usr\bin\<shell>.exe`: the former is Git's LAUNCHER, which prepends its
    own `/mingw64/bin:/usr/bin` to whatever PATH it inherits, and it is the file `ci.yml` vouches
    for on this image; the raw binary under `usr\bin` provisions nothing. `-n` needs no
    provisioning, but preferring the file CI already exercises keeps one answer to "which bash". Git
    ships `bash`, `sh` and `dash` and no `ksh` or `zsh`, which simply find no candidate here and
    fall back to the name on PATH. *)
let git_for_windows command =
  List.find_map (force windows_git_roots) ~f:(fun root ->
      List.find
        [
          Stdlib.Filename.concat (Stdlib.Filename.concat root "bin") (command ^ ".exe");
          Stdlib.Filename.concat
            (Stdlib.Filename.concat (Stdlib.Filename.concat root "usr") "bin")
            (command ^ ".exe");
        ]
        ~f:(fun path -> Stdlib.Sys.file_exists path && available path))

(** [command] as a program this host can run: what Git for Windows ships under that name, else the
    name itself for PATH to resolve. Off Windows this is exactly [available]. *)
let resolvable command =
  match git_for_windows command with
  | Some shipped -> Some shipped
  | None -> if available command then Some command else None

(** Resolve one wanted interpreter to a program that exists here, or say why it does not.

    Two rules, and round 9 is what made them one rule rather than two. Every path the KERNEL would
    exec must exist: the interpreter of a direct shebang, and the `env` binary of an `env` one. An
    absent one means the script cannot launch at all on this host, so reporting success for it would
    be reporting on something unrunnable. Windows is the exception throughout, and the only one: the
    shebang is honoured there by the shell rather than the kernel, so `/bin/sh` never resolves as a
    literal path and the basename on PATH is the faithful reading rather than a papering-over.

    A shell that a shebang NAMES is never substituted (round 7). Stand-ins apply only when [ours] is
    set -- the no-shebang case, where `sh` and `bash` are this check's own choice of checkers rather
    than anything the file asked for. *)
let rec resolve ~rel ?(ours = false) launch =
  let kernel_path_missing path =
    Error
      (Printf.sprintf "the kernel cannot exec `%s` on this host, so this script cannot run at all"
         path)
  in
  match launch with
  | Shebang.Path path ->
      if available path then Ok path
      else if Stdlib.Sys.win32 then (
        let name = Shebang.basename path in
        (* Announced AFTER resolving, so the name in the message is the program that will actually
           be handed the file rather than the basename the lookup started from. *)
        let resolved = resolve ~rel ~ours (Shebang.Via_env { env_path = ""; command = name }) in
        (match resolved with
        | Ok prog ->
            eprintf "%s: no `%s` on this host (Windows resolves the shebang itself), using `%s`\n"
              rel path prog
        | Error _ -> ());
        resolved)
      else kernel_path_missing path
  | Shebang.Via_env { env_path; command } -> (
      if
        (* [env_path] is empty only for the Windows fallback above and the no-shebang checkers,
           where there is no env binary in the picture. *)
        (not (String.is_empty env_path)) && (not Stdlib.Sys.win32) && not (executable env_path)
      then kernel_path_missing env_path
      else
        match resolvable command with
        | Some prog -> Ok prog
        | None -> (
            if not ours then
              Error
                (Printf.sprintf
                   "`%s` is not installed here, and a shell a shebang names is not substituted"
                   command)
            else
              (* The stand-in is announced by NAME -- which grammar checked the file is the fact a
                 reader needs -- while the program run is whatever that name resolved to. *)
              match
                List.find_map (stand_ins command) ~f:(fun name ->
                    Option.map (resolvable name) ~f:(fun prog -> (name, prog)))
              with
              | Some (name, prog) ->
                  eprintf "%s: no `%s` on this host, parsing with `%s` instead\n" rel command name;
                  Ok prog
              | None ->
                  Error (Printf.sprintf "neither `%s` nor a stand-in is installed here" command)))

(** The first line of a file, or [None] if it cannot be read as text at all. Binary files reach here
    through the directory globs, so a failure to read one is "not a script", not an error.

    [~fix_win_eol:false] is load-bearing, not tidiness: Stdio strips a trailing CR by DEFAULT, which
    silently repaired exactly the CRLF shebang round 7 is about -- the parser refused
    ["#!/bin/bash\r"] in its own table while the file it was handed arrived already normalised, so
    the check passed a script the kernel cannot exec. Read the bytes the kernel would read. *)
let first_line_of path =
  try In_channel.with_file path ~f:(In_channel.input_line ~fix_win_eol:false) with _ -> None

(** The shared lexical reader of the two errexit checks below: quote, substitution and comment
    skipping, shell words, the [set]/[shopt] reading of an errexit option, and
    {!numbered_spliced_lines}, which carries lexical context across physical lines. Both arms read a
    script through it and nothing else. *)
module Shell_lexer = struct
  let starts_at text ~pos token =
    let token_length = String.length token in
    pos + token_length <= String.length text
    && String.equal (String.sub text ~pos ~len:token_length) token

  let decode_shell_word ~dynamic word =
    let decoded = Buffer.create (String.length word) in
    let digit_value character =
      if Char.between character ~low:'0' ~high:'9' then
        Some (Char.to_int character - Char.to_int '0')
      else if Char.between character ~low:'a' ~high:'f' then
        Some (Char.to_int character - Char.to_int 'a' + 10)
      else if Char.between character ~low:'A' ~high:'F' then
        Some (Char.to_int character - Char.to_int 'A' + 10)
      else None
    in
    let add_ansi_escape index =
      let length = String.length word in
      if index + 1 >= length then (
        Buffer.add_char decoded '\\';
        index + 1)
      else
        let escaped = word.[index + 1] in
        let add character =
          Buffer.add_char decoded character;
          index + 2
        in
        match escaped with
        | 'a' -> add '\007'
        | 'b' -> add '\b'
        | 'e' | 'E' -> add '\027'
        | 'f' -> add '\012'
        | 'n' -> add '\n'
        | 'r' -> add '\r'
        | 't' -> add '\t'
        | 'v' -> add '\011'
        | '\\' | '\'' | '"' | '?' -> add escaped
        | 'x' ->
            let rec hexadecimal position count value =
              if position >= length || count = 2 then (position, value)
              else
                match digit_value word.[position] with
                | Some digit -> hexadecimal (position + 1) (count + 1) ((value * 16) + digit)
                | None -> (position, value)
            in
            let finish, value = hexadecimal (index + 2) 0 0 in
            if finish = index + 2 then add 'x'
            else (
              Buffer.add_char decoded (Char.of_int_exn value);
              finish)
        | ('u' | 'U') as kind ->
            let maximum = if Char.equal kind 'u' then 4 else 8 in
            let rec unicode position count value =
              if position >= length || count = maximum then (position, value)
              else
                match digit_value word.[position] with
                | Some digit -> unicode (position + 1) (count + 1) ((value * 16) + digit)
                | None -> (position, value)
            in
            let finish, value = unicode (index + 2) 0 0 in
            if finish = index + 2 then add kind
            else (
              if value <= 0x7f then Buffer.add_char decoded (Char.of_int_exn value)
              else if value <= 0x7ff then (
                Buffer.add_char decoded (Char.of_int_exn (0xc0 lor (value lsr 6)));
                Buffer.add_char decoded (Char.of_int_exn (0x80 lor (value land 0x3f))))
              else if value <= 0xffff && not (value >= 0xd800 && value <= 0xdfff) then (
                Buffer.add_char decoded (Char.of_int_exn (0xe0 lor (value lsr 12)));
                Buffer.add_char decoded (Char.of_int_exn (0x80 lor ((value lsr 6) land 0x3f)));
                Buffer.add_char decoded (Char.of_int_exn (0x80 lor (value land 0x3f))))
              else if value <= 0x10ffff then (
                Buffer.add_char decoded (Char.of_int_exn (0xf0 lor (value lsr 18)));
                Buffer.add_char decoded (Char.of_int_exn (0x80 lor ((value lsr 12) land 0x3f)));
                Buffer.add_char decoded (Char.of_int_exn (0x80 lor ((value lsr 6) land 0x3f)));
                Buffer.add_char decoded (Char.of_int_exn (0x80 lor (value land 0x3f))));
              finish)
        | '0' .. '7' ->
            let rec octal position count value =
              if position >= length || count = 3 then (position, value)
              else
                match digit_value word.[position] with
                | Some digit when digit < 8 -> octal (position + 1) (count + 1) ((value * 8) + digit)
                | _ -> (position, value)
            in
            let finish, value = octal (index + 1) 0 0 in
            Buffer.add_char decoded (Char.of_int_exn (value land 0xff));
            finish
        | _ -> add escaped
    in
    let rec loop index quote escaped =
      if index >= String.length word then Buffer.contents decoded
      else
        let character = word.[index] in
        match quote with
        | `Single ->
            if Char.equal character '\'' then loop (index + 1) `None false
            else (
              Buffer.add_char decoded character;
              loop (index + 1) `Single false)
        | `Double ->
            if escaped then (
              (* Inside double quotes a backslash escapes only these; before anything else it is
                 itself a character. *)
              if not (List.mem [ '$'; '`'; '"'; '\\'; '\n' ] character ~equal:Char.equal) then
                Buffer.add_char decoded '\\';
              Buffer.add_char decoded character;
              loop (index + 1) `Double false)
            else if Char.equal character '\\' then loop (index + 1) `Double true
            else if Char.equal character '"' then loop (index + 1) `None false
            else (
              if Char.equal character '$' || Char.equal character '`' then dynamic ();
              Buffer.add_char decoded character;
              loop (index + 1) `Double false)
        | `Ansi_c ->
            if Char.equal character '\\' then loop (add_ansi_escape index) `Ansi_c false
            else if Char.equal character '\'' then loop (index + 1) `None false
            else (
              Buffer.add_char decoded character;
              loop (index + 1) `Ansi_c false)
        | `None ->
            if escaped then (
              Buffer.add_char decoded character;
              loop (index + 1) `None false)
            else if Char.equal character '\\' then loop (index + 1) `None true
            else if starts_at word ~pos:index "$'" then loop (index + 2) `Ansi_c false
            else if Char.equal character '\'' then loop (index + 1) `Single false
            else if Char.equal character '"' then loop (index + 1) `Double false
            else if List.mem [ ';'; '&'; '|' ] character ~equal:Char.equal then
              Buffer.contents decoded
            else (
              if List.mem [ '$'; '`'; '*'; '?'; '['; '{'; '~' ] character ~equal:Char.equal then
                dynamic ();
              Buffer.add_char decoded character;
              loop (index + 1) `None false)
    in
    loop 0 `None false

  let literal_shell_word word = decode_shell_word ~dynamic:ignore word

  let static_shell_word word =
    let literal = ref true in
    let decoded = decode_shell_word ~dynamic:(fun () -> literal := false) word in
    Option.some_if !literal decoded

  let is_named_errexit word = String.equal (literal_shell_word word) "errexit"

  (** The errexit effect of a [set] option list: [Some true] when it turns errexit on, [Some false]
      when it turns it off, [None] when it leaves it alone. Options apply left to right, so the last
      mention wins ([set -e +e] ends off), up to [--], a lone [-] or the first positional. *)
  let options_errexit options =
    let rec go last = function
      | [] | "--" :: _ -> last
      | option :: rest -> (
          let option = literal_shell_word option in
          match (option, rest) with
          | "-", _ -> last
          | ("-o" | "+o"), name :: rest ->
              go (if is_named_errexit name then Some (String.equal option "-o") else last) rest
          | ("-o" | "+o"), [] -> last
          | _ ->
              if String.is_prefix option ~prefix:"-" && not (String.is_prefix option ~prefix:"--")
              then go (if String.contains option 'e' then Some true else last) rest
              else if
                String.is_prefix option ~prefix:"+" && not (String.is_prefix option ~prefix:"++")
              then go (if String.contains option 'e' then Some false else last) rest
              else last)
    in
    go None options

  (* Skip one [$()] body while preserving its recursive quote scopes. The caller only needs the byte
     after the matching close: every list operator inside the substitution is nested by definition
     and cannot consume the outer negated pipeline.

     The body is a command list, so a [case] in it carries patterns whose [)] closes nothing
     (gh-ocannl-1266): a [case] word in command position -- first in the body, after a separator or
     a parenthesis, or after a reserved word that a command follows -- opens a frame, [in] starts
     its patterns, a pattern's [)] at the frame's own depth starts its arm without closing a
     parenthesis, an arm terminator ([;;], [;&], [;;&]) starts the next pattern, and [esac] closes
     the frame. A pattern's optional leading [(] opens nothing either; any other parenthesis (an
     extglob, a subshell in an arm) is counted as before. A comment -- a [#] starting a word -- runs
     to its line's end and holds nothing: no [case], and no parenthesis. *)
  let rec skip_command_substitution line index =
    let length = String.length line in
    let body = index in
    let is_meta character =
      Char.is_whitespace character
      || List.mem [ ';'; '&'; '|'; '('; ')'; '<'; '>' ] character ~equal:Char.equal
    in
    let word_at index =
      let rec finish index =
        if index < length && not (is_meta line.[index]) then finish (index + 1) else index
      in
      String.sub line ~pos:index ~len:(finish index - index)
    in
    (* The last index a word continues past -- a closing quote, a nested substitution's or
       expansion's closer -- so the character after it starts no word: [$(x)#y] holds no comment. *)
    let glued = ref (-1) in
    let glue finish =
      glued := finish - 1;
      finish
    in
    (* A word starts after an unescaped blank or separator, as {!comment_starts} reads one: an
       escaped space ([foo\ #bar]) continues its word, and so does a glued closer. *)
    let word_start index =
      let rec backslashes index count =
        if index > body && Char.equal line.[index - 1] '\\' then backslashes (index - 1) (count + 1)
        else count
      in
      index = body
      || !glued <> index - 1
         && (Char.is_whitespace line.[index - 1]
            || List.mem [ ';'; '&'; '|'; '('; ')' ] line.[index - 1] ~equal:Char.equal)
         && backslashes (index - 1) 0 % 2 = 0
    in
    (* Whether the next word is in command position, tracked forward through the body: true at its
       start and after a separator or a parenthesis, kept across a reserved word a command follows,
       and false after any other word -- so [echo then case] holds no [case]. *)
    let at_command = ref true in
    let function_head = ref false in
    (* Right after [time] in command position, where its [-p] and [--] keep command position. *)
    let after_time = ref false in
    let keeps_command_position =
      [ "then"; "do"; "else"; "elif"; "if"; "while"; "until"; "{"; "!"; "time" ]
    in
    (* The open [case] frames, innermost first: the depth each opened at, and where it is. *)
    let cases : (int * [ `Subject | `Pattern of bool | `Arm ] ref) list ref = ref [] in
    (* An arithmetic body ([$((], or [((] handed over from its second parenthesis) holds
       expressions, not commands: its words are variables, so nothing in it opens a [case]. *)
    let arithmetic = index < length && Char.equal line.[index] '(' in
    let rec loop index quote escaped depth =
      if index >= length then index
      else
        let character = line.[index] in
        match quote with
        | `Single ->
            if Char.equal character '\'' then loop (glue (index + 1)) `None false depth
            else loop (index + 1) `Single false depth
        | `Ansi_c ->
            if escaped then loop (index + 1) `Ansi_c false depth
            else if Char.equal character '\\' then loop (index + 1) `Ansi_c true depth
            else if Char.equal character '\'' then loop (glue (index + 1)) `None false depth
            else loop (index + 1) `Ansi_c false depth
        | `Double ->
            if escaped then loop (index + 1) `Double false depth
            else if Char.equal character '\\' then loop (index + 1) `Double true depth
            else if starts_at line ~pos:index "$(" then
              loop (skip_command_substitution line (index + 2)) `Double false depth
            else if starts_at line ~pos:index "${" then
              loop
                (skip_parameter_expansion ~in_double_quotes:true line (index + 2))
                `Double false depth
            else if Char.equal character '`' then loop (index + 1) `Backtick_double false depth
            else if Char.equal character '"' then loop (glue (index + 1)) `None false depth
            else loop (index + 1) `Double false depth
        | (`Backtick_none | `Backtick_double) as backtick ->
            if escaped then loop (index + 1) backtick false depth
            else if Char.equal character '\\' then loop (index + 1) backtick true depth
            else if Char.equal character '`' then
              loop
                (glue (index + 1))
                (match backtick with `Backtick_double -> `Double | `Backtick_none -> `None)
                false depth
            else loop (index + 1) backtick false depth
        | `None when arithmetic -> plain index escaped depth
        | `None when (not escaped) && Char.equal character '#' && word_start index ->
            (* A comment, to its line's end: its words open no [case]. *)
            loop
              (Option.value (String.index_from line index '\n') ~default:length)
              `None false depth
        | `None when (not escaped) && !at_command && starts_at line ~pos:index "((" ->
            (* An arithmetic command, read as an arithmetic body. *)
            loop (skip_command_substitution line (index + 1)) `None false depth
        | `None -> (
            let command = !at_command in
            if escaped then at_command := false
            else if List.mem [ ';'; '&'; '|'; '('; ')'; '\n' ] character ~equal:Char.equal then (
              (* A new command: nothing pending from the previous one's head carries over. *)
              at_command := true;
              after_time := false;
              function_head := false)
            else if Char.is_whitespace character then ()
            else if word_start index then (
              let word = word_at index in
              let timed =
                !after_time && command && List.mem [ "-p"; "--" ] word ~equal:String.equal
              in
              after_time := command && (String.equal word "time" || timed);
              if timed then at_command := true
              else if !function_head then (
                (* [function NAME]: the body that follows starts in command position. *)
                function_head := false;
                at_command := true)
              else if command && String.equal word "function" then (
                function_head := true;
                at_command := false)
              else at_command := command && List.mem keeps_command_position word ~equal:String.equal);
            let frame =
              match !cases with (opened, where) :: _ when opened = depth -> Some where | _ -> None
            in
            let keyword =
              if (not escaped) && word_start index && Char.is_alpha character then word_at index
              else ""
            in
            let close () =
              cases := List.tl_exn !cases;
              loop (index + 4) `None false depth
            in
            match (keyword, frame) with
            | "case", (None | Some { contents = `Arm }) when command ->
                cases := (depth, ref `Subject) :: !cases;
                loop (index + 4) `None false depth
            | "in", Some ({ contents = `Subject } as where) ->
                where := `Pattern false;
                loop (index + 2) `None false depth
            | "esac", Some { contents = `Pattern false } -> close ()
            | "esac", Some { contents = `Arm } when command -> close ()
            | _ -> (
                match frame with
                | Some ({ contents = `Pattern started } as where)
                  when (not escaped) && not (Char.is_whitespace character) ->
                    if Char.equal character '(' && not started then (
                      where := `Pattern true;
                      loop (index + 1) `None false depth)
                    else if Char.equal character ')' then (
                      where := `Arm;
                      loop (index + 1) `None false depth)
                    else (
                      where := `Pattern true;
                      plain index escaped depth)
                | Some ({ contents = `Arm } as where)
                  when (not escaped) && Char.equal character ';'
                       && index + 1 < length
                       && List.mem [ ';'; '&' ] line.[index + 1] ~equal:Char.equal ->
                    where := `Pattern false;
                    let width = if starts_at line ~pos:index ";;&" then 3 else 2 in
                    loop (index + width) `None false depth
                | _ -> plain index escaped depth))
    and plain index escaped depth =
      let character = line.[index] in
      if escaped then loop (index + 1) `None false depth
      else if Char.equal character '\\' then loop (index + 1) `None true depth
      else if starts_at line ~pos:index "$'" then loop (index + 2) `Ansi_c false depth
      else if starts_at line ~pos:index "$(" then
        (* A nested substitution is a body of its own, an arithmetic one included. *)
        loop (glue (skip_command_substitution line (index + 2))) `None false depth
      else if starts_at line ~pos:index "${" then
        loop (glue (skip_parameter_expansion line (index + 2))) `None false depth
      else if Char.equal character '\'' then loop (index + 1) `Single false depth
      else if Char.equal character '"' then loop (index + 1) `Double false depth
      else if Char.equal character '`' then loop (index + 1) `Backtick_none false depth
      else if Char.equal character '(' then loop (index + 1) `None false (depth + 1)
      else if Char.equal character ')' then
        if depth = 1 then index + 1 else loop (index + 1) `None false (depth - 1)
      else loop (index + 1) `None false depth
    in
    loop index `None false 1

  and skip_parameter_expansion ?(in_double_quotes = false) ?(substitution = fun _ _ -> ())
      ?(backtick = fun _ _ -> ()) line index =
    let skip_substitution start =
      let finish = skip_command_substitution line (start + 2) in
      substitution start finish;
      finish
    in
    let skip_backticks start =
      let finish = skip_backtick line (start + 1) in
      backtick start finish;
      finish
    in
    (* Inside [${name[subscript]...}], [subscript] is an arithmetic context where [<]/[>] followed
       by [(] are comparisons, not process substitutions. *)
    let subscript_end =
      let len = String.length line in
      let i =
        if index < len && (Char.equal line.[index] '!' || Char.equal line.[index] '#') then
          index + 1
        else index
      in
      let rec scan_name i =
        if i < len && (Char.is_alphanum line.[i] || Char.equal line.[i] '_') then scan_name (i + 1)
        else i
      in
      let name_end = scan_name i in
      if name_end > i && name_end < len && Char.equal line.[name_end] '[' then Some name_end
      else None
    in
    let rec loop index quote escaped depth subscript_depth =
      if index >= String.length line then index
      else
        let character = line.[index] in
        match quote with
        | `Single ->
            if Char.equal character '\'' then loop (index + 1) `None false depth subscript_depth
            else if in_double_quotes then
              if
                Char.equal character '\\'
                && index + 1 < String.length line
                && List.mem [ '$'; '`'; '"'; '\\'; '\n' ] line.[index + 1] ~equal:Char.equal
              then loop (index + 2) `Single false depth subscript_depth
              else if starts_at line ~pos:index "$(" then
                loop (skip_substitution index) `Single false depth subscript_depth
              else if starts_at line ~pos:index "${" then
                loop
                  (skip_parameter_expansion ~in_double_quotes:true ~substitution ~backtick line
                     (index + 2))
                  `Single false depth subscript_depth
              else if Char.equal character '`' then
                loop (skip_backticks index) `Single false depth subscript_depth
              else loop (index + 1) `Single false depth subscript_depth
            else loop (index + 1) `Single false depth subscript_depth
        | `Ansi_c ->
            if escaped then loop (index + 1) `Ansi_c false depth subscript_depth
            else if Char.equal character '\\' then
              loop (index + 1) `Ansi_c true depth subscript_depth
            else if Char.equal character '\'' then
              loop (index + 1) `None false depth subscript_depth
            else loop (index + 1) `Ansi_c false depth subscript_depth
        | `Double ->
            if escaped then loop (index + 1) `Double false depth subscript_depth
            else if Char.equal character '\\' then
              loop (index + 1) `Double true depth subscript_depth
            else if starts_at line ~pos:index "$(" then
              loop (skip_substitution index) `Double false depth subscript_depth
            else if starts_at line ~pos:index "${" then
              loop
                (skip_parameter_expansion ~in_double_quotes:true ~substitution ~backtick line
                   (index + 2))
                `Double false depth subscript_depth
            else if Char.equal character '`' then
              loop (skip_backticks index) `Double false depth subscript_depth
            else if Char.equal character '"' then loop (index + 1) `None false depth subscript_depth
            else loop (index + 1) `Double false depth subscript_depth
        | `None ->
            if escaped then loop (index + 1) `None false depth subscript_depth
            else if Char.equal character '\\' then loop (index + 1) `None true depth subscript_depth
            else if starts_at line ~pos:index "$(" then
              loop (skip_substitution index) `None false depth subscript_depth
            else if starts_at line ~pos:index "${" then
              loop
                (skip_parameter_expansion ~in_double_quotes ~substitution ~backtick line (index + 2))
                `None false depth subscript_depth
            else if
              (not in_double_quotes) && subscript_depth = 0
              && (starts_at line ~pos:index "<(" || starts_at line ~pos:index ">(")
            then loop (skip_substitution index) `None false depth 0
            else if (not in_double_quotes) && starts_at line ~pos:index "$'" then
              loop (index + 2) `Ansi_c false depth subscript_depth
            else if Char.equal character '\'' then
              loop (index + 1) `Single false depth subscript_depth
            else if Char.equal character '"' then
              loop (index + 1) `Double false depth subscript_depth
            else if Char.equal character '`' then
              loop (skip_backticks index) `None false depth subscript_depth
            else if
              Char.equal character '['
              && (subscript_depth > 0 || Option.equal Int.equal subscript_end (Some index))
            then loop (index + 1) `None false depth (subscript_depth + 1)
            else if Char.equal character ']' && subscript_depth > 0 then
              loop (index + 1) `None false depth (subscript_depth - 1)
            else if Char.equal character '{' then
              loop (index + 1) `None false (depth + 1) subscript_depth
            else if Char.equal character '}' then
              if depth = 1 then index + 1
              else loop (index + 1) `None false (depth - 1) subscript_depth
            else loop (index + 1) `None false depth subscript_depth
    in
    loop index `None false 1 0

  and skip_backtick text start =
    let length = String.length text in
    let rec loop index =
      if index >= length then length
      else
        match text.[index] with '\\' -> loop (index + 2) | '`' -> index + 1 | _ -> loop (index + 1)
    in
    loop start

  (** Whether an unquoted [#] at [index] starts a comment: only at the start of a word, so [foo#bar]
      is one word and [foo\ #bar] too (the space is escaped when an odd run of backslashes precedes
      it). *)
  let comment_starts line index =
    let rec backslashes_before index count =
      if index > 0 && Char.equal line.[index - 1] '\\' then
        backslashes_before (index - 1) (count + 1)
      else count
    in
    index = 0
    || (Char.is_whitespace line.[index - 1]
       || List.mem [ ';'; '&'; '|'; '('; ')' ] line.[index - 1] ~equal:Char.equal)
       && backslashes_before (index - 1) 0 % 2 = 0

  (** [line] cut at top-level [;], [&&], [||], [|], [&] and a comment: the pieces
      {!numbered_spliced_lines} searches for the [then]/[do] that closes a condition header. *)
  let command_fragments line =
    let length = String.length line in
    let add_fragment fragments start finish =
      String.sub line ~pos:start ~len:(finish - start) :: fragments
    in
    let rec loop index start quote escaped nesting fragments =
      if index >= length then List.rev (add_fragment fragments start length)
      else
        let character = line.[index] in
        match quote with
        | `Single ->
            if Char.equal character '\'' then loop (index + 1) start `None false nesting fragments
            else loop (index + 1) start `Single false nesting fragments
        | `Ansi_c ->
            if escaped then loop (index + 1) start `Ansi_c false nesting fragments
            else if Char.equal character '\\' then
              loop (index + 1) start `Ansi_c true nesting fragments
            else if Char.equal character '\'' then
              loop (index + 1) start `None false nesting fragments
            else loop (index + 1) start `Ansi_c false nesting fragments
        | `Double ->
            if escaped then loop (index + 1) start `Double false nesting fragments
            else if Char.equal character '\\' then
              loop (index + 1) start `Double true nesting fragments
            else if starts_at line ~pos:index "$(" then
              loop
                (skip_command_substitution line (index + 2))
                start `Double false nesting fragments
            else if starts_at line ~pos:index "${" then
              loop
                (skip_parameter_expansion ~in_double_quotes:true line (index + 2))
                start `Double false nesting fragments
            else if Char.equal character '`' then
              loop (index + 1) start `Backtick_double false nesting fragments
            else if Char.equal character '"' then
              loop (index + 1) start `None false nesting fragments
            else loop (index + 1) start `Double false nesting fragments
        | (`Backtick_none | `Backtick_double) as backtick ->
            if escaped then loop (index + 1) start backtick false nesting fragments
            else if Char.equal character '\\' then
              loop (index + 1) start backtick true nesting fragments
            else if Char.equal character '`' then
              loop (index + 1) start
                (match backtick with `Backtick_double -> `Double | `Backtick_none -> `None)
                false nesting fragments
            else loop (index + 1) start backtick false nesting fragments
        | `None ->
            if escaped then loop (index + 1) start `None false nesting fragments
            else if Char.equal character '\\' then
              loop (index + 1) start `None true nesting fragments
            else if Char.equal character '#' && comment_starts line index then
              List.rev (add_fragment fragments start index)
            else if starts_at line ~pos:index "$(" then
              loop (skip_command_substitution line (index + 2)) start `None false nesting fragments
            else if starts_at line ~pos:index "${" then
              loop (skip_parameter_expansion line (index + 2)) start `None false nesting fragments
            else if starts_at line ~pos:index "$'" then
              loop (index + 2) start `Ansi_c false nesting fragments
            else if Char.equal character '\'' then
              loop (index + 1) start `Single false nesting fragments
            else if Char.equal character '"' then
              loop (index + 1) start `Double false nesting fragments
            else if Char.equal character '`' then
              loop (index + 1) start `Backtick_none false nesting fragments
              (* Parentheses only: a single bracket is a word ([\[ \[ = x \]] is a valid test), so
                 balancing brackets let a literal one hide every separator after it. *)
            else if Char.equal character '(' then
              loop (index + 1) start `None false (nesting + 1) fragments
            else if Char.equal character ')' then
              loop (index + 1) start `None false (Int.max 0 (nesting - 1)) fragments
            else if nesting = 0 && Char.equal character ';' then
              loop (index + 1) (index + 1) `None false nesting (add_fragment fragments start index)
            else if
              nesting = 0
              && index + 1 < length
              && ((Char.equal character '&' && Char.equal line.[index + 1] '&')
                 || (Char.equal character '|' && Char.equal line.[index + 1] '|'))
            then
              loop (index + 2) (index + 2) `None false nesting (add_fragment fragments start index)
            else if
              nesting = 0 && Char.equal character '|'
              && (index = 0 || not (Char.equal line.[index - 1] '>'))
            then
              let next =
                if index + 1 < length && Char.equal line.[index + 1] '&' then index + 2
                else index + 1
              in
              loop next next `None false nesting (add_fragment fragments start index)
            else if
              nesting = 0 && Char.equal character '&'
              && (index = 0 || not (List.mem [ '>'; '<'; '|' ] line.[index - 1] ~equal:Char.equal))
              && (index + 1 >= length || not (Char.equal line.[index + 1] '>'))
            then
              loop (index + 1) (index + 1) `None false nesting (add_fragment fragments start index)
            else loop (index + 1) start `None false nesting fragments
    in
    loop 0 0 `None false 0 []

  let assignment_prefix word =
    let word = literal_shell_word word in
    match String.lsplit2 word ~on:'=' with
    | Some (name, _) when not (String.is_empty name) ->
        let name = if String.is_suffix name ~suffix:"+" then String.drop_suffix name 1 else name in
        (not (String.is_empty name))
        && (Char.is_alpha name.[0] || Char.equal name.[0] '_')
        && String.for_all (String.drop_prefix name 1) ~f:(fun character ->
            Char.is_alphanum character || Char.equal character '_')
    | _ -> false

  let variable_descriptor word =
    Option.bind (String.chop_prefix word ~prefix:"{") ~f:(fun rest ->
        match String.lsplit2 rest ~on:'}' with
        | Some (name, following) when assignment_prefix (name ^ "=") -> Some following
        | _ -> None)

  let redirection_operator_end text start =
    List.find_map [ "&>>"; "<<<"; "<<-"; "<<"; ">>"; ">&"; "<&"; ">|"; "<>"; "&>"; "<"; ">" ]
      ~f:(fun op -> Option.some_if (starts_at text ~pos:start op) (start + String.length op))

  (** Whether a raw redirection has its target attached to the operator. *)
  let redirection_prefix word =
    let word = Option.value (variable_descriptor word) ~default:word in
    let rec skip_descriptor index =
      if index < String.length word && Char.is_digit word.[index] then skip_descriptor (index + 1)
      else index
    in
    Option.map
      (redirection_operator_end word (skip_descriptor 0))
      ~f:(fun finish -> finish < String.length word)

  (* Verify that [command.[start]] opens a balanced subscript [...] immediately followed by [=] or
     [+=], so an unclosed bracket or literal word such as a here-string operand [<<<item[] never
     swallows following words. *)
  let has_closed_subscript_assignment command start =
    let len = String.length command in
    let rec scan index quote escaped depth =
      if index >= len then false
      else
        let c = command.[index] in
        match quote with
        | `Single ->
            if Char.equal c '\'' then scan (index + 1) `None false depth
            else scan (index + 1) `Single false depth
        | `Ansi_c ->
            if escaped then scan (index + 1) `Ansi_c false depth
            else if Char.equal c '\\' then scan (index + 1) `Ansi_c true depth
            else if Char.equal c '\'' then scan (index + 1) `None false depth
            else scan (index + 1) `Ansi_c false depth
        | `Double ->
            if escaped then scan (index + 1) `Double false depth
            else if Char.equal c '\\' then scan (index + 1) `Double true depth
            else if starts_at command ~pos:index "$(" then
              scan (skip_command_substitution command (index + 2)) `Double false depth
            else if starts_at command ~pos:index "${" then
              scan
                (skip_parameter_expansion ~in_double_quotes:true command (index + 2))
                `Double false depth
            else if Char.equal c '`' then scan (index + 1) `Backtick_double false depth
            else if Char.equal c '"' then scan (index + 1) `None false depth
            else scan (index + 1) `Double false depth
        | (`Backtick_none | `Backtick_double) as bt ->
            if escaped then scan (index + 1) bt false depth
            else if Char.equal c '\\' then scan (index + 1) bt true depth
            else if Char.equal c '`' then
              scan (index + 1)
                (match bt with `Backtick_double -> `Double | `Backtick_none -> `None)
                false depth
            else scan (index + 1) bt false depth
        | `None ->
            if escaped then scan (index + 1) `None false depth
            else if Char.equal c '\\' then scan (index + 1) `None true depth
            else if starts_at command ~pos:index "$(" then
              scan (skip_command_substitution command (index + 2)) `None false depth
            else if starts_at command ~pos:index "${" then
              scan (skip_parameter_expansion command (index + 2)) `None false depth
            else if starts_at command ~pos:index "$'" then scan (index + 2) `Ansi_c false depth
            else if Char.equal c '\'' then scan (index + 1) `Single false depth
            else if Char.equal c '"' then scan (index + 1) `Double false depth
            else if Char.equal c '`' then scan (index + 1) `Backtick_none false depth
            else if Char.equal c '[' then scan (index + 1) `None false (depth + 1)
            else if Char.equal c ']' then
              if depth = 1 then
                let after = index + 1 in
                (after < len && Char.equal command.[after] '=') || starts_at command ~pos:after "+="
              else scan (index + 1) `None false (depth - 1)
            else scan (index + 1) `None false depth
    in
    start < len && Char.equal command.[start] '[' && scan (start + 1) `None false 1

  (* Only an assignment as written: a quoted ['X=1'] is the command it names, not a prefix. *)
  let syntactic_assignment word =
    let len = String.length word in
    let rec scan_name i =
      if i < len && (Char.is_alphanum word.[i] || Char.equal word.[i] '_') then scan_name (i + 1)
      else i
    in
    len > 0
    && (Char.is_alpha word.[0] || Char.equal word.[0] '_')
    &&
    let i = scan_name 1 in
    if i >= len then false
    else if Char.equal word.[i] '=' || starts_at word ~pos:i "+=" then true
    else if Char.equal word.[i] '[' then has_closed_subscript_assignment word i
    else false

  let rec strip_redirections = function
    | [] -> []
    | word :: rest -> (
        match redirection_prefix word with
        | Some true -> strip_redirections rest
        | Some false -> strip_redirections (List.drop rest 1)
        | None -> word :: strip_redirections rest)

  let is_shell_identifier name =
    (not (String.is_empty name))
    && (Char.is_alpha name.[0] || Char.equal name.[0] '_')
    && String.for_all name ~f:(fun c -> Char.is_alphanum c || Char.equal c '_')

  let rec drop_pipeline_prefix = function
    | "!" :: rest -> drop_pipeline_prefix rest
    | "time" :: "-p" :: "--" :: rest | "time" :: "--" :: rest -> drop_pipeline_prefix rest
    | "time" :: "-p" :: rest -> drop_pipeline_prefix rest
    | "time" :: rest -> drop_pipeline_prefix rest
    | words -> words

  let shell_words ?(split_redirections = false) ?(preserve_arrays = false) command =
    let current = Buffer.create (String.length command) in
    let expecting_redirection_target = function
      | prev :: _ -> Poly.equal (redirection_prefix prev) (Some false)
      | [] -> false
    in
    let in_assignment_prefix words =
      (not (expecting_redirection_target words))
      && List.for_all
           (drop_pipeline_prefix (strip_redirections (List.rev words)))
           ~f:syntactic_assignment
    in
    let finish words =
      if Buffer.length current = 0 then words
      else
        let word = Buffer.contents current in
        Buffer.clear current;
        word :: words
    in
    let rec loop index quote escaped array_depth subscript_depth words =
      if index >= String.length command then List.rev (finish words)
      else
        let character = command.[index] in
        match quote with
        | `Single ->
            Buffer.add_char current character;
            if Char.equal character '\'' then
              loop (index + 1) `None false array_depth subscript_depth words
            else loop (index + 1) `Single false array_depth subscript_depth words
        | `Ansi_c ->
            Buffer.add_char current character;
            if escaped then loop (index + 1) `Ansi_c false array_depth subscript_depth words
            else if Char.equal character '\\' then
              loop (index + 1) `Ansi_c true array_depth subscript_depth words
            else if Char.equal character '\'' then
              loop (index + 1) `None false array_depth subscript_depth words
            else loop (index + 1) `Ansi_c false array_depth subscript_depth words
        | `Double ->
            Buffer.add_char current character;
            if escaped then loop (index + 1) `Double false array_depth subscript_depth words
            else if Char.equal character '\\' then
              loop (index + 1) `Double true array_depth subscript_depth words
            else if starts_at command ~pos:index "$(" then (
              let finish = skip_command_substitution command (index + 2) in
              Buffer.add_substring current command ~pos:(index + 1) ~len:(finish - index - 1);
              loop finish `Double false array_depth subscript_depth words)
            else if starts_at command ~pos:index "${" then (
              let finish = skip_parameter_expansion ~in_double_quotes:true command (index + 2) in
              Buffer.add_substring current command ~pos:(index + 1) ~len:(finish - index - 1);
              loop finish `Double false array_depth subscript_depth words)
            else if Char.equal character '`' then
              loop (index + 1) `Backtick_double false array_depth subscript_depth words
            else if Char.equal character '"' then
              loop (index + 1) `None false array_depth subscript_depth words
            else loop (index + 1) `Double false array_depth subscript_depth words
        | (`Backtick_none | `Backtick_double) as backtick ->
            Buffer.add_char current character;
            if escaped then loop (index + 1) backtick false array_depth subscript_depth words
            else if Char.equal character '\\' then
              loop (index + 1) backtick true array_depth subscript_depth words
            else if Char.equal character '`' then
              loop (index + 1)
                (match backtick with `Backtick_double -> `Double | `Backtick_none -> `None)
                false array_depth subscript_depth words
            else loop (index + 1) backtick false array_depth subscript_depth words
        | `None ->
            if escaped then (
              Buffer.add_char current character;
              loop (index + 1) `None false array_depth subscript_depth words)
            else if Char.equal character '\\' then (
              Buffer.add_char current character;
              loop (index + 1) `None true array_depth subscript_depth words)
            else if starts_at command ~pos:index "$(" then (
              let finish = skip_command_substitution command (index + 2) in
              Buffer.add_substring current command ~pos:index ~len:(finish - index);
              loop finish `None false array_depth subscript_depth words)
            else if starts_at command ~pos:index "${" then (
              let finish = skip_parameter_expansion command (index + 2) in
              Buffer.add_substring current command ~pos:index ~len:(finish - index);
              loop finish `None false array_depth subscript_depth words)
            else if starts_at command ~pos:index "$'" then (
              Buffer.add_string current "$'";
              loop (index + 2) `Ansi_c false array_depth subscript_depth words)
            else if Char.equal character '\'' then (
              Buffer.add_char current character;
              loop (index + 1) `Single false array_depth subscript_depth words)
            else if Char.equal character '"' then (
              Buffer.add_char current character;
              loop (index + 1) `Double false array_depth subscript_depth words)
            else if Char.equal character '`' then (
              Buffer.add_char current character;
              loop (index + 1) `Backtick_none false array_depth subscript_depth words)
            else if array_depth > 0 then (
              Buffer.add_char current character;
              let next_depth =
                if Char.equal character '(' then array_depth + 1
                else if Char.equal character ')' then array_depth - 1
                else array_depth
              in
              loop (index + 1) `None false next_depth subscript_depth words)
            else if subscript_depth > 0 then (
              Buffer.add_char current character;
              let next_sub =
                if Char.equal character '[' then subscript_depth + 1
                else if Char.equal character ']' then subscript_depth - 1
                else subscript_depth
              in
              loop (index + 1) `None false array_depth next_sub words)
            else if Char.is_whitespace character then
              loop (index + 1) `None false 0 0 (finish words)
            else if
              split_redirections
              && (starts_at command ~pos:index "<(" || starts_at command ~pos:index ">(")
            then (
              let finish = skip_command_substitution command (index + 2) in
              Buffer.add_substring current command ~pos:index ~len:(finish - index);
              loop finish `None false 0 0 words)
            else if
              split_redirections
              && (Char.equal character '<' || Char.equal character '>'
                || starts_at command ~pos:index "&>")
            then (
              let previous = Buffer.contents current in
              let descriptor =
                String.for_all previous ~f:Char.is_digit
                || Option.value_map (variable_descriptor previous) ~default:false ~f:String.is_empty
              in
              let words = if descriptor then words else finish words in
              let stop = Option.value_exn (redirection_operator_end command index) in
              Buffer.add_substring current command ~pos:index ~len:(stop - index);
              loop stop `None false 0 0 (finish words))
            else if
              preserve_arrays && Char.equal character '('
              && (not (expecting_redirection_target words))
              &&
              let previous = Buffer.contents current in
              String.is_suffix previous ~suffix:"=" && syntactic_assignment previous
            then (
              Buffer.add_char current character;
              loop (index + 1) `None false 1 0 words)
            else if
              preserve_arrays && Char.equal character '[' && in_assignment_prefix words
              && is_shell_identifier (Buffer.contents current)
              && has_closed_subscript_assignment command index
            then (
              Buffer.add_char current character;
              loop (index + 1) `None false 0 1 words)
            else (
              Buffer.add_char current character;
              loop (index + 1) `None false 0 0 words)
    in
    loop 0 `None false 0 0 []

  (** The errexit effect of one simple command (see {!options_errexit}), read through what can stand
      in front of the builtin: redirections, assignments, [!], [time] ([-p], [--]), and the
      builtin-runners [builtin] ([--]) and [command] ([-p], [--]). [shopt -s -o errexit] is
      [set -o errexit] by another name and [shopt -u -o errexit] is [set +o errexit]. Nothing else
      is followed: a [set] behind [eval], [source], [env] or [bash -c] is not read.

      Turning errexit OFF is reported only for the plainest spelling, where the builtin certainly
      runs in this shell and the words are what they look like: a bare, unquoted [set] with nothing
      in front of it -- no assignment, redirection (a failed one skips the command), [!], [time] (an
      external command under a POSIX shell), [builtin] or [command] (either may itself be a
      function) -- that the script does not shadow with a function of that name or may switch off
      with [enable] ([~shadowed]), and whose option words, up to the first positional, are literal
      [-]/[+] bundles of letters bash knows or [-o]/[+o] with a name it knows (bash rejects the
      whole command otherwise). Every other spelling ([shopt -u -o errexit], a Bash-only builtin a
      POSIX shell lacks; [builtin set +e]; [set +"$e"]) may turn it off at run time but is not
      trusted to -- loud. Turning it on is reported for every spelling, wherever it may run. *)
  let command_errexit ?(shadowed = []) command =
    let is_time word = String.equal (literal_shell_word word) "time" in
    let rec drop_command_prefixes = function
      | word :: rest when assignment_prefix word -> drop_command_prefixes rest
      | time :: option :: dashdash :: rest
        when is_time time
             && String.equal (literal_shell_word option) "-p"
             && String.equal (literal_shell_word dashdash) "--" ->
          drop_command_prefixes rest
      | time :: option :: rest
        when is_time time && List.mem [ "-p"; "--" ] (literal_shell_word option) ~equal:String.equal
        ->
          drop_command_prefixes rest
      | word :: rest when List.mem [ "!"; "time" ] (literal_shell_word word) ~equal:String.equal ->
          drop_command_prefixes rest
      | words -> words
    in
    let all_words = shell_words (String.strip command) in
    let unredirected = strip_redirections all_words in
    let bare = drop_command_prefixes unredirected in
    let words = List.map bare ~f:literal_shell_word in
    let rec unwrap = function
      | "builtin" :: rest -> unwrap_options rest
      | "command" :: rest -> unwrap_command rest
      | words -> words
    and unwrap_options = function "--" :: rest -> unwrap rest | words -> unwrap words
    and unwrap_command = function
      | ("-p" | "--") :: rest -> unwrap_command rest
      | words -> unwrap words
    in
    let unwrapped = unwrap words in
    (* Bash rejects a whole [set] whose option letters or names it does not know. *)
    let letters = "abefhkmnptuvxBCEHPT" in
    let names =
      [
        "allexport";
        "braceexpand";
        "emacs";
        "errexit";
        "errtrace";
        "functrace";
        "hashall";
        "histexpand";
        "history";
        "ignoreeof";
        "keyword";
        "monitor";
        "noclobber";
        "noexec";
        "noglob";
        "nolog";
        "notify";
        "nounset";
        "onecmd";
        "physical";
        "pipefail";
        "posix";
        "privileged";
        "verbose";
        "vi";
        "xtrace";
      ]
    in
    let rec plain_options = function
      | [] | ("--" | "-") :: _ -> true
      | option :: _
        when String.is_prefix option ~prefix:"--" || String.is_prefix option ~prefix:"++" ->
          (* A long spelling: bash rejects the whole command. *) false
      | ("-o" | "+o") :: name :: rest ->
          List.mem names name ~equal:String.equal && plain_options rest
      | option :: rest when String.length option > 1 && Char.(option.[0] = '-' || option.[0] = '+')
        ->
          String.for_all (String.drop_prefix option 1) ~f:(String.mem letters) && plain_options rest
      | _ -> (* the first positional ends the options *) true
    in
    let certain =
      List.length unredirected = List.length all_words
      &&
      match all_words with
      | "set" :: options ->
          (not (List.mem shadowed "set" ~equal:String.equal)) && plain_options options
      | _ -> false
    in
    Option.filter ~f:(fun on -> on || certain)
    @@
    match unwrapped with
    | "set" :: options -> options_errexit options
    | "shopt" :: arguments ->
        let flags, names =
          List.split_while arguments ~f:(fun word ->
              String.is_prefix word ~prefix:"-" && not (String.equal word "--"))
        in
        let has flag = List.exists flags ~f:(fun word -> String.contains word flag) in
        if
          has 'o'
          && List.mem
               (List.filter names ~f:(Fn.non (String.equal "--")))
               "errexit" ~equal:String.equal
        then
          match (has 's', has 'u') with
          | true, false -> Some true
          | false, true -> Some false
          | _ -> (* Both: bash refuses the command. *) None
        else None
    | _ -> None

  (** Shared cross-line lexical context for the two errexit checks. This is a logical-line reader,
      not an execution model: quotes and opaque substitutions stay in one line, and outer heredoc
      bodies never become code. Multiple literal delimiters, quoted/escaped delimiters
      (single/double quotes and backslashes) and [<<-] are supported; [<<<] is a here-string.
      Dollar-quoted delimiters, multiline delimiters, continued unquoted bodies and unterminated
      bodies are refused explicitly: none is guessed at or allowed to hide the rest of the file. The
      condition grammar is bounded to headers beginning with raw [if]/[elif]/[while]/[until],
      through a raw [then]/[do] in command position. Compound structure and option transitions are
      {!Shell_context}'s to read; heredocs inside substitutions remain outside both.

      Preserve physical start numbers and newline bytes inside quotes. A closing quote followed by
      code must remain visible to the statement scanner, not disappear with its data. *)
  let numbered_spliced_lines ?(refuse = fun _line _reason -> ())
      ?(heredoc = fun ~opener:_ ~opener_end:_ ~first:_ ~last:_ ~quoted:_ _ -> ()) text =
    let length = String.length text in
    let current = Buffer.create length in
    let lines = ref [] and first = ref 1 and number = ref 1 in
    let heredocs = ref [] in
    let condition = ref false in
    let starts_comment () =
      (* Judge word boundaries after backslash-newline removal, not against the original preceding
         newline: [foo\\] / [#bar] is the single word [foo#bar]. *)
      let prefix = Buffer.contents current in
      comment_starts (prefix ^ "#") (String.length prefix)
    in
    let condition_closed line =
      List.exists (command_fragments line) ~f:(fun fragment ->
          match shell_words (String.strip fragment) with ("then" | "do") :: _ -> true | _ -> false)
    in
    let emit () =
      let line = Buffer.contents current in
      let begins_condition =
        match shell_words (String.strip line) with
        | ("if" | "elif" | "while" | "until") :: _ -> true
        | _ -> false
      in
      if (!condition || begins_condition) && not (condition_closed line) then (
        condition := true;
        (* A newline after the header keyword or a list operator continues its operand; otherwise it
           separates condition commands, just like a semicolon. *)
        let words = shell_words (String.strip line) in
        let last = Option.value (List.last words) ~default:"" in
        Buffer.add_string current
          (if List.mem [ "if"; "elif"; "while"; "until"; "&&"; "||"; "|" ] last ~equal:String.equal
           then " "
           else "; "))
      else (
        lines := (!first, line) :: !lines;
        Buffer.clear current;
        condition := false;
        first := !number + 1)
    in
    let add_range start finish =
      Buffer.add_substring current text ~pos:start ~len:(finish - start);
      for index = start to finish - 1 do
        if Char.equal text.[index] '\n' then Int.incr number
      done
    in
    (* Delimiter words undergo quote removal, never expansion. Read that word separately from code
       so a delimiter's quote does not open a multiline value in the surrounding command. *)
    let delimiter start =
      let rec skip index =
        if index < length && List.mem [ ' '; '\t' ] text.[index] ~equal:Char.equal then
          skip (index + 1)
        else index
      in
      let start = skip start in
      let decoded = Buffer.create 32 in
      let quoted = ref false in
      let rec word index quote =
        if index >= length then index
        else
          let c = text.[index] in
          let add () =
            Buffer.add_char decoded c;
            word (index + 1) quote
          in
          match quote with
          | `Single -> if Char.equal c '\'' then word (index + 1) `None else add ()
          | `Double ->
              if Char.equal c '"' then word (index + 1) `None
              else if
                Char.equal c '\\'
                && index + 1 < length
                && List.mem [ '$'; '`'; '"'; '\\'; '\n' ] text.[index + 1] ~equal:Char.equal
              then (
                if not (Char.equal text.[index + 1] '\n') then
                  Buffer.add_char decoded text.[index + 1];
                word (index + 2) `Double)
              else add ()
          | `None ->
              if starts_at text ~pos:index "$'" || starts_at text ~pos:index "$\"" then (
                quoted := true;
                refuse !number (Refusals.fail "dollar-quoted heredoc delimiter");
                Buffer.add_char decoded '$';
                word (index + 2) (if Char.equal text.[index + 1] '\'' then `Single else `Double))
              else if Char.equal c '\\' && index + 1 < length then (
                if not (Char.equal text.[index + 1] '\n') then (
                  quoted := true;
                  Buffer.add_char decoded text.[index + 1]);
                word (index + 2) `None)
              else if Char.equal c '\'' then (
                quoted := true;
                word (index + 1) `Single)
              else if Char.equal c '"' then (
                quoted := true;
                word (index + 1) `Double)
              else if
                Char.is_whitespace c
                || List.mem [ ';'; '&'; '|'; '<'; '>'; '('; ')' ] c ~equal:Char.equal
              then index
              else add ()
      in
      let finish = word start `None in
      (finish, Buffer.contents decoded, !quoted)
    in
    let rec skip_bodies ~opener_end index = function
      | [] -> index
      | (delimiter, strip_tabs, quoted, opener) :: rest ->
          let first = !number in
          let rec body cursor =
            if cursor >= length then (
              refuse !number (Refusals.fail "unterminated outer heredoc");
              cursor)
            else
              let finish =
                match String.index_from text cursor '\n' with
                | Some finish -> finish
                | None -> length
              in
              let line = String.sub text ~pos:cursor ~len:(finish - cursor) in
              let line = if strip_tabs then String.lstrip ~drop:(Char.equal '\t') line else line in
              (* Unquoted bodies remove escaped newlines before delimiter recognition. Refuse that
                 form rather than guess which later physical lines remain shell code. *)
              let rec backslashes index count =
                if index >= 0 && Char.equal line.[index] '\\' then
                  backslashes (index - 1) (count + 1)
                else count
              in
              if
                (not quoted) && finish < length
                && Int.rem (backslashes (String.length line - 1) 0) 2 = 1
              then refuse !number (Refusals.fail "continued unquoted heredoc body");
              let next = if finish < length then finish + 1 else finish in
              let last = !number in
              if finish < length then Int.incr number;
              if String.equal line delimiter then (
                heredoc ~opener ~opener_end ~first ~last ~quoted
                  (String.sub text ~pos:index ~len:(cursor - index));
                skip_bodies ~opener_end next rest)
              else body next
          in
          body index
    in
    let rec loop index quote =
      if index >= length then (
        ignore (skip_bodies ~opener_end:!number index (List.rev !heredocs));
        if Buffer.length current > 0 then lines := (!first, Buffer.contents current) :: !lines;
        List.rev !lines)
      else
        let c = text.[index] in
        let take finish next_quote =
          add_range index finish;
          loop finish next_quote
        in
        match quote with
        | `Single -> take (index + 1) (if Char.equal c '\'' then `None else `Single)
        | `Ansi_c ->
            if Char.equal c '\\' then take (Int.min length (index + 2)) `Ansi_c
            else take (index + 1) (if Char.equal c '\'' then `None else `Ansi_c)
        | `Double ->
            if starts_at text ~pos:index "$(" then
              take (skip_command_substitution text (index + 2)) `Double
            else if starts_at text ~pos:index "${" then
              take (skip_parameter_expansion ~in_double_quotes:true text (index + 2)) `Double
            else if Char.equal c '`' then take (index + 1) `Backtick_double
            else if Char.equal c '\\' && index + 1 < length && Char.equal text.[index + 1] '\n' then (
              Int.incr number;
              loop (index + 2) `Double)
            else if Char.equal c '\\' then take (Int.min length (index + 2)) `Double
            else take (index + 1) (if Char.equal c '"' then `None else `Double)
        | (`Backtick_none | `Backtick_double) as backtick ->
            if Char.equal c '\\' then take (Int.min length (index + 2)) backtick
            else
              take (index + 1)
                (if Char.equal c '`' then
                   match backtick with `Backtick_double -> `Double | `Backtick_none -> `None
                 else backtick)
        | `None ->
            if Char.equal c '\n' then (
              emit ();
              Int.incr number;
              let next = skip_bodies ~opener_end:(!number - 1) (index + 1) (List.rev !heredocs) in
              heredocs := [];
              if Buffer.length current = 0 then first := !number;
              loop next `None)
            else if Char.equal c '\\' && index + 1 < length && Char.equal text.[index + 1] '\n' then (
              Int.incr number;
              loop (index + 2) `None)
            else if Char.equal c '\\' then take (Int.min length (index + 2)) `None
            else if Char.equal c '#' && starts_comment () then
              let finish = Option.value (String.index_from text index '\n') ~default:length in
              loop finish `None
            else if starts_at text ~pos:index "$(" then
              take (skip_command_substitution text (index + 2)) `None
            else if starts_at text ~pos:index "${" then
              take (skip_parameter_expansion text (index + 2)) `None
            else if starts_at text ~pos:index "$'" then take (index + 2) `Ansi_c
            else if Char.equal c '\'' then take (index + 1) `Single
            else if Char.equal c '"' then take (index + 1) `Double
            else if Char.equal c '`' then take (index + 1) `Backtick_none
            else if starts_at text ~pos:index "((" then
              take (skip_command_substitution text (index + 1)) `None
            else if starts_at text ~pos:index "<<<" then take (index + 3) `None
            else if starts_at text ~pos:index "<<" then (
              let strip_tabs = index + 2 < length && Char.equal text.[index + 2] '-' in
              let finish, word, quoted = delimiter (index + if strip_tabs then 3 else 2) in
              if String.contains word '\n' then
                refuse !number (Refusals.fail "multiline heredoc delimiter");
              let opener = (!first, Buffer.length current) in
              heredocs := (word, strip_tabs, quoted, opener) :: !heredocs;
              take finish `None)
            else take (index + 1) `None
    in
    loop 0 `None

  type expansion =
    | Substitution of string
    | Backtick of string
    | Heredoc of { body : string; quoted : bool }

  let command_substitution text index finish =
    if
      finish > index + 2
      && Char.equal text.[finish - 1] ')'
      && not (starts_at text ~pos:index "$((")
    then Some (Substitution (String.sub text ~pos:(index + 2) ~len:(finish - index - 3)))
    else None

  let decode_backtick_escapes ~in_double_quotes raw =
    let len = String.length raw in
    let buf = Buffer.create len in
    let rec loop i =
      if i >= len then Buffer.contents buf
      else if Char.equal raw.[i] '\\' && i + 1 < len then
        let next = raw.[i + 1] in
        if
          Char.equal next '$' || Char.equal next '`' || Char.equal next '\\'
          || (in_double_quotes && Char.equal next '"')
        then (
          Buffer.add_char buf next;
          loop (i + 2))
        else (
          Buffer.add_char buf '\\';
          loop (i + 1))
      else (
        Buffer.add_char buf raw.[i];
        loop (i + 1))
    in
    loop 0

  let backtick ?(in_double_quotes = false) text index finish =
    let stop = if Char.equal text.[finish - 1] '`' then finish - 1 else finish in
    let raw = String.sub text ~pos:(index + 1) ~len:(Int.max 0 (stop - index - 1)) in
    Backtick (decode_backtick_escapes ~in_double_quotes raw)

  (* Collect executable substitutions ([$(...)], backticks) across [text.[index..stop-1]], recursing
     through arithmetic expansions [$((...))] and parameter expansions [${...}]. *)
  let rec scan_substitutions ~line_of ~emit text index stop quote escaped =
    if index < stop then
      let c = text.[index] in
      match quote with
      | `Single ->
          scan_substitutions ~line_of ~emit text (index + 1) stop
            (if Char.equal c '\'' then `None else `Single)
            false
      | `Ansi_c ->
          if escaped then scan_substitutions ~line_of ~emit text (index + 1) stop `Ansi_c false
          else if Char.equal c '\\' then
            scan_substitutions ~line_of ~emit text (index + 1) stop `Ansi_c true
          else
            scan_substitutions ~line_of ~emit text (index + 1) stop
              (if Char.equal c '\'' then `None else `Ansi_c)
              false
      | `Double ->
          if escaped then scan_substitutions ~line_of ~emit text (index + 1) stop `Double false
          else if Char.equal c '\\' then
            scan_substitutions ~line_of ~emit text (index + 1) stop `Double true
          else if starts_at text ~pos:index "$(" then
            let finish = emit_substitution ~line_of ~emit text index in
            scan_substitutions ~line_of ~emit text finish stop `Double false
          else if starts_at text ~pos:index "${" then
            let finish = emit_parameter ~in_double_quotes:true ~line_of ~emit text index in
            scan_substitutions ~line_of ~emit text finish stop `Double false
          else if Char.equal c '`' then
            let finish = emit_backtick ~in_double_quotes:true ~line_of ~emit text index in
            scan_substitutions ~line_of ~emit text finish stop `Double false
          else
            scan_substitutions ~line_of ~emit text (index + 1) stop
              (if Char.equal c '"' then `None else `Double)
              false
      | `None ->
          if escaped then scan_substitutions ~line_of ~emit text (index + 1) stop `None false
          else if Char.equal c '\\' then
            scan_substitutions ~line_of ~emit text (index + 1) stop `None true
          else if starts_at text ~pos:index "$'" then
            scan_substitutions ~line_of ~emit text (index + 2) stop `Ansi_c false
          else if starts_at text ~pos:index "$(" then
            let finish = emit_substitution ~line_of ~emit text index in
            scan_substitutions ~line_of ~emit text finish stop `None false
          else if starts_at text ~pos:index "${" then
            let finish = emit_parameter ~line_of ~emit text index in
            scan_substitutions ~line_of ~emit text finish stop `None false
          else if Char.equal c '`' then
            let finish = emit_backtick ~line_of ~emit text index in
            scan_substitutions ~line_of ~emit text finish stop `None false
          else if Char.equal c '\'' then
            scan_substitutions ~line_of ~emit text (index + 1) stop `Single false
          else if Char.equal c '"' then
            scan_substitutions ~line_of ~emit text (index + 1) stop `Double false
          else scan_substitutions ~line_of ~emit text (index + 1) stop `None false

  and emit_substitution ~line_of ~emit text index =
    let finish = skip_command_substitution text (index + 2) in
    if starts_at text ~pos:index "$((" then
      scan_substitutions ~line_of ~emit text (index + 3)
        (Int.max (index + 3) (finish - 2))
        `None false
    else Option.iter (command_substitution text index finish) ~f:(emit (line_of index));
    finish

  and emit_backtick ?(in_double_quotes = false) ~line_of ~emit text index =
    let finish = skip_backtick text (index + 1) in
    emit (line_of index) (backtick ~in_double_quotes text index finish);
    finish

  and emit_parameter ?(in_double_quotes = false) ~line_of ~emit text index =
    skip_parameter_expansion ~in_double_quotes
      ~substitution:(fun start finish ->
        if starts_at text ~pos:start "$((" then
          scan_substitutions ~line_of ~emit text (start + 3)
            (Int.max (start + 3) (finish - 2))
            `None false
        else Option.iter (command_substitution text start finish) ~f:(emit (line_of start)))
      ~backtick:(fun start finish ->
        emit (line_of start) (backtick ~in_double_quotes text start finish))
      text (index + 2)

  (* In unquoted heredoc data only escapes and expansions have shell syntax. Quote marks are
     data. *)
  let heredoc_expansions ~first text =
    let length = String.length text in
    let line_of offset =
      first
      + String.count (String.sub text ~pos:0 ~len:(Int.min length offset)) ~f:(Char.equal '\n')
    in
    let acc = ref [] in
    let emit line exp = acc := (line, exp) :: !acc in
    let rec loop index =
      if index < length then
        if Char.equal text.[index] '\\' then loop (Int.min length (index + 2))
        else if starts_at text ~pos:index "$(" then
          loop (emit_substitution ~line_of ~emit text index)
        else if starts_at text ~pos:index "${" then
          loop (emit_parameter ~in_double_quotes:true ~line_of ~emit text index)
        else if Char.equal text.[index] '`' then loop (emit_backtick ~line_of ~emit text index)
        else loop (index + 1)
    in
    loop 0;
    List.rev !acc
end

(** The execution context the two errexit checks judge a statement in (gh-ocannl-1220).

    [! cmd] and [[ A ] && [ B ]] are inert assertions only where errexit is on and nothing consumes
    the statement's status, and neither question is answered by the statement's own line: errexit is
    whatever the [set] commands before it left, and a statement's status is consumed by more than
    the operators around it -- a function returns its last command's status. This module reads that
    much of a script and no more. It asserts that assertions are live; it does not emulate bash.
    Every rule below is pinned by a row of {!Errexit_execution_controls}, which runs it under the
    host's bash -- 3.2 on macOS, 5 on Linux -- against a plain [false] in the same place.

    {1 What it reads}

    The compound structure, over {!Shell_lexer.numbered_spliced_lines}' logical lines in source
    order: brace groups and subshells in command position; function bodies ([f() {], [f() (],
    [function f {], [function f() (], also with the body opening on the next line);
    [if]/[elif]/[else]/[fi]; [while]/[until]/[for]/[select] through [do]/[done]; and [case] through
    [in], its patterns (an optional leading [(], [|] alternatives, extglob parentheses) and its
    arms, each ended by [;;], [;&] or [;;&]. Reserved words are matched raw and only in command
    position: first in a statement, after [!]/[time] for the openers, or right after a compound's
    closer. A statement ends at [;], a lone [&], an arm terminator, or a newline that no
    [&&]/[||]/[|] carries over; its operands are its [&&]/[||]/[|] elements, and a compound is one
    operand of the statement it sits in. Quotes, command and process substitutions, [[[ ... ]]]
    (across lines too) and parentheses that open no command (arrays, [(( ))]) are text; a
    substitution's end is found through the [case] patterns in it, whose [)] closes nothing
    ({!Shell_lexer.skip_command_substitution}, gh-ocannl-1266).

    Errexit, as a single may-be-on bit that flows through that tree in source order from off. A
    simple command turns it on or off through {!Shell_lexer.command_errexit}. Wherever bash could
    have errexit on, the reading has it on, so its imprecision can only refuse a live assertion
    (loud), never pass an inert one (silent):
    - turning errexit off counts only where it certainly runs in this shell: as the first operand of
      its statement, outside any pipeline or background job, in a brace group or branch the flow is
      in, and through {!Shell_lexer.command_errexit}'s certainty (no redirection, no [time], no
      [set]/[shopt] function shadowing the builtin). Turning it on counts wherever it may run: after
      [&&]/[||], and as a pipeline's last element ([shopt -s lastpipe] runs it here); in any other
      pipeline element, a subshell or a background job it changes nothing outside;
    - [if]: each condition starts where the previous one ended and each body where its condition
      ended; after [fi] errexit may be on if any body, or (without [else]) the last condition, may
      leave it on. [case]: each arm starts from the state before [case] ([;&]/[;;&] also from the
      arm falling into it); afterwards it may be on if any arm, or no arm, leaves it on. A loop body
      is read again from a head that may be on when one pass may leave it on, or when the loop holds
      a [set -e] that may run in its shell ([continue] can re-enter the head right after it), so a
      [set -e] late in a body reaches its earlier statements. A [while]/[until] loop is left where
      its condition ends, so a condition that turns errexit off leaves it off (gh-ocannl-1266); a
      [for]/[select] loop from its head, which it may leave untouched; and a loop holding a [set -e]
      that may run in its shell may leave errexit on ([break] can leave right after it). A [set -e]
      in a subshell, or in a pipeline element or background job other than a [lastpipe] last
      element, counts for neither: a [break], [continue] or [return] beside it leaves only that
      subshell (gh-ocannl-1577);
    - inside a compound whose status a condition, a [!] or a following [&&]/[||] reads, bash ignores
      errexit for every command, so nothing there is judged under it;
    - a function body runs where it is called, which a text scan cannot see: it is entered with
      errexit on when the file may turn it on anywhere outside that body (a subshell included, where
      a function defined beside the [set -e] may run). And since the scan does not follow calls, a
      body that may hand errexit back ON to a caller that called it with errexit off -- any [set -e]
      in it that may run in the body's shell (by the loop's rule above), since [return] can leave
      right after one; so [enable() { set -e; }], but not [f() { ( set -e; x ); }], and the
      [set +e ... set -e] save-and-restore that assumes its caller had it on -- makes every off
      state in the file untrustworthy: such a script is read with errexit on from its first line,
      and no [set +e] in it turns it off. The scan names those functions on a line of its golden
      ({!note}), so the switch is never silent.

    Status consumers. A statement's status is consumed -- it is not an assertion errexit has to stop
    on -- when the statement is a condition ([if]/[elif]/[while]/[until]), when its own list
    consumes it (each arm's rule), or when it is the LAST statement of a context that hands its
    status on:
    - a function body: its status is the return value the call site weighs -- unless the file shows
      calls of the function and every one discards that status (gh-ocannl-1266): a pipe after it
      ([pipefail] is not read, as for a piped subshell), a background job, or a statement nothing
      consumes where errexit is certainly off. A call is a simple command whose command word, past
      [!], [time], unquoted assignments and redirections, names a function the file defines. A name
      the file defines more than once -- redefined, or defined in a branch, a subshell or another
      body -- is not bound to a definition at all: each of its bodies stops handing its status on as
      soon as any visible call of the name discards it. A call the scan cannot see -- another
      command's argument ([run f], [command f], [trap f EXIT]), a substitution, another file --
      discards nothing, and a function with no visible call at all keeps the return value as read;
    - a subshell, whose nonzero exit is a failure of its own, unless a pipeline discards it or it
      runs in the background;
    - a brace group, [if] branch or [case] arm whose compound hands its status on in turn: as a
      non-last operand of an [&&]/[||] list, or as the last operand of the last statement of a
      context that hands its status on.

    The genre this guards is a status overwritten before it reaches its consumer, so two contexts
    hand nothing on: a loop body, whose last statement a later iteration overwrites, and a [case]
    arm ending in [;&]/[;;&], whose status the arm it falls into overwrites.

    {1 What it refuses}

    In a script that may turn errexit on somewhere -- elsewhere nothing is judged, so nothing rests
    on the structure -- loudly, as unsupported: a closer or continuation word that does not fit the
    innermost open construct, a [)] or [}] that closes nothing, a construct still open at the end of
    the file (a script the parse check above accepts is valid shell, so a mismatch means the reading
    lost the structure, and every judgement after it would be a guess).

    {1 What it deliberately does not read}

    Loud (a live assertion flagged): an errexit transition inside a branch is read as possibly not
    taken; a [set +e] behind [time] or a redirection is read as possibly not run, and a [set -e]
    ending a pipeline as possibly run here; a function body is judged under errexit even where every
    call runs with it off; a function that may turn errexit on discards every off state in the file,
    called or not; a loop body's last statement is not consumed even where the loop runs once, nor a
    fall-through arm's where no arm follows it at run time; the script's own last statement is not a
    consumer, since an EXIT trap can replace the exit status -- [|| exit 1] is the explicit
    spelling; a [rc=$?] or a bare [return] on the next statement is not one either -- [|| rc=$?] and
    [|| return 1] are; and a statement whose status a pipeline discards is flagged although a plain
    failure there is lost too -- also a function's last statement where every visible call discards
    the function's status.

    Silent (an inert assertion not flagged): errexit turned on by [eval], a sourced file, an
    invocation flag ([bash -e script]; a shebang flag is refused by {!Shebang} already), or a caller
    of a sourced library; a function's last statement where only some visible calls discard its
    status, or where the calls are out of sight (above) -- the fix for a discarding call is at the
    call, not in the body; commands inside substitutions; the statements of an [if]/[while]/[until]
    condition other than its last, which are read as consumed although bash discards their status;
    and what each arm declares of its own. *)
module Shell_context = struct
  module L = Shell_lexer

  type connector = And | Or | Pipe
  type kind = Group of [ `Paren | `Brace ] | Function of [ `Paren | `Brace ] | If | Loop | Case

  type statement = {
    id : int;
    line : int;  (** The physical line of the logical line it starts on. *)
    end_line : int;  (** The physical line of the logical line it ends on. *)
    operands : operand list;
    connectors : connector list;  (** Between consecutive operands. *)
    async : bool;  (** Ended by a lone [&]. *)
  }

  and operand = {
    text : string;
        (** A simple command's text, or what precedes a compound's opener ([!], [time], a function
            head). *)
    compound : compound option;
    expansions : (int * L.expansion) list;
  }

  and compound = { kind : kind; branches : branch list }

  and branch = {
    condition : bool;
    fallthrough : bool;  (** A [case] arm the previous arm may fall into ([;&], [;;&]). *)
    statements : statement list;
  }

  let describe = function
    | Group `Paren -> "a subshell"
    | Group `Brace -> "a brace group"
    | Function _ -> "a function body"
    | If -> "an `if`"
    | Loop -> "a loop"
    | Case -> "a `case`"

  (** What a [(] or [{] opens, judged by the operand text before it: a group when nothing precedes
      it but [!] or [time] ([-p], [--]); a function body after a function head in any spelling
      ([f()], [f ()], [function f], [function f()]); otherwise nothing ([arr=(], [<(]). *)
  let opener text =
    (* A function name is any word that is not an assignment and needs no quoting. *)
    let name word =
      (not (String.is_empty word))
      && not (String.exists word ~f:(List.mem [ '='; '$'; '\''; '"'; '`'; '\\' ] ~equal:Char.equal))
    in
    match L.drop_pipeline_prefix (L.shell_words text) with
    | [] -> `Group
    | [ head ] when Option.exists (String.chop_suffix head ~suffix:"()") ~f:name -> `Function_body
    | [ head; "()" ] when name head -> `Function_body
    | [ "function"; head; "()" ] when name head -> `Function_body
    | [ "function"; head ]
      when name head || Option.exists (String.chop_suffix head ~suffix:"()") ~f:name ->
        `Function_body
    | _ -> `No

  type phase =
    | Commands
    | Header of { mutable words : int; mutable ended : bool }
        (** [for]/[select] words before [do]; a [case] subject before [in]. *)
    | Pattern of { mutable started : bool }  (** A [case] pattern before its [)]. *)

  type frame = {
    kind : kind option;  (** [None]: the script's top level. *)
    opened_at : int;
    mutable phase : phase;
    mutable open_branch : (bool * bool) option;  (** Its [condition] and [fallthrough]. *)
    mutable statements : statement list;  (** Of the open branch, latest first. *)
    mutable branches : branch list;  (** Closed, latest first. *)
    mutable falls_through : bool;  (** The next arm is entered by fall-through. *)
    mutable header_expansions : (int * L.expansion) list;
    outer : operand list * connector list * int option * string;
        (** The enclosing statement so far, and the text before the opener. *)
    outer_expansions : (int * L.expansion) list;
  }

  (** The compound tree of a script's logical lines (see the module header), with a refusal for each
      structural mismatch. *)
  let structure ~refuse ~heredocs lines =
    let buffer = Buffer.create 4096 in
    let starts =
      Array.of_list_map lines ~f:(fun (number, line) ->
          let start = Buffer.length buffer in
          Buffer.add_string buffer line;
          Buffer.add_char buffer '\n';
          (start, number))
    in
    let text = Buffer.contents buffer in
    let length = String.length text in
    let line_of offset =
      let rec search low high =
        if high - low <= 1 then snd starts.(low)
        else
          let middle = (low + high) / 2 in
          if fst starts.(middle) <= offset then search middle high else search low middle
      in
      if Array.is_empty starts then 1 else search 0 (Array.length starts)
    in
    let sub start finish = String.sub text ~pos:start ~len:(finish - start) in
    let heredocs =
      List.filter_map heredocs ~f:(fun ((line, column), body) ->
          Array.find_map starts ~f:(fun (offset, number) ->
              Option.some_if (number = line) (offset + column, body)))
      |> Hashtbl.of_alist_exn (module Int)
    in
    let ids = ref 0 in
    let operands = ref [] and connectors = ref [] and operand_start = ref 0 in
    let statement_start = ref None and closed = ref None and expansions = ref [] in
    let new_frame kind ~at ~phase ~open_branch ~prefix =
      {
        kind;
        opened_at = at;
        phase;
        open_branch;
        statements = [];
        branches = [];
        falls_through = false;
        header_expansions = [];
        outer = (!operands, !connectors, Some (Option.value !statement_start ~default:at), prefix);
        outer_expansions = !expansions;
      }
    in
    let frames =
      ref [ new_frame None ~at:0 ~phase:Commands ~open_branch:(Some (false, false)) ~prefix:"" ]
    in
    let top () = List.hd_exn !frames in
    let note_expansion line payload =
      let frame = top () in
      match frame.phase with
      | Commands -> expansions := (line, payload) :: !expansions
      | Header _ | Pattern _ ->
          frame.header_expansions <- (line, payload) :: frame.header_expansions
    in
    let close_operand finish =
      let expansions = List.rev !expansions in
      let operand =
        match !closed with
        | Some (compound, prefix) -> { text = prefix; compound = Some compound; expansions }
        | None -> { text = String.strip (sub !operand_start finish); compound = None; expansions }
      in
      closed := None;
      operands := operand :: !operands
    in
    let end_statement ?(async = false) finish next =
      close_operand finish;
      (match (!connectors, !operands) with
      | [], [ { text = ""; compound = None; expansions = [] } ] -> ()
      | _ ->
          Int.incr ids;
          let frame = top () in
          let start_offset = Option.value !statement_start ~default:finish in
          let end_offset = if finish > start_offset then finish - 1 else finish in
          frame.statements <-
            {
              id = !ids;
              line = line_of start_offset;
              end_line = line_of end_offset;
              operands = List.rev !operands;
              connectors = List.rev !connectors;
              async;
            }
            :: frame.statements);
      operands := [];
      expansions := [];
      connectors := [];
      statement_start := None;
      operand_start := next
    in
    let connect finish connector next =
      close_operand finish;
      expansions := [];
      connectors := connector :: !connectors;
      operand_start := next
    in
    let close_branch frame =
      Option.iter frame.open_branch ~f:(fun (condition, fallthrough) ->
          frame.branches <-
            { condition; fallthrough; statements = List.rev frame.statements } :: frame.branches);
      frame.statements <- [];
      frame.open_branch <- None
    in
    let open_branch frame ~condition =
      close_branch frame;
      frame.open_branch <- Some (condition, frame.falls_through);
      frame.falls_through <- false
    in
    let push kind ~at ~next ~phase ~open_branch =
      let prefix = String.strip (sub !operand_start at) in
      frames := new_frame (Some kind) ~at ~phase ~open_branch ~prefix :: !frames;
      operands := [];
      expansions := [];
      connectors := [];
      statement_start := None;
      closed := None;
      operand_start := next
    in
    let pop at next =
      end_statement at next;
      let frame = top () in
      close_branch frame;
      frames := List.tl_exn !frames;
      let outer_operands, outer_connectors, outer_start, prefix = frame.outer in
      operands := outer_operands;
      expansions := frame.header_expansions @ frame.outer_expansions;
      connectors := outer_connectors;
      statement_start := outer_start;
      closed :=
        Some ({ kind = Option.value_exn frame.kind; branches = List.rev frame.branches }, prefix);
      operand_start := next
    in
    let mismatch at word =
      refuse (line_of at)
        (Refusals.fail "`%s` does not close or continue the innermost open construct (%s)" word
           (Option.value_map (top ()).kind ~default:"the top level" ~f:describe))
    in
    let is_meta c =
      Char.is_whitespace c || List.mem [ ';'; '&'; '|'; '('; ')'; '<'; '>' ] c ~equal:Char.equal
    in
    let word_ends_at index = index >= length || is_meta text.[index] in
    let word_at index =
      let rec finish index =
        if index < length && not (is_meta text.[index]) then finish (index + 1) else index
      in
      sub index (finish index)
    in
    let starts_at index token = L.starts_at text ~pos:index token in
    (* Blank since the operand began: where a closer or continuation word is one. *)
    let blank index = String.is_empty (String.strip (sub !operand_start index)) in
    (* The last index that a word continues past -- an escaped character, a substitution's closer --
       so the character after it starts no word: [foo\ #bar] and [$(x)#y] hold no comment. *)
    let glued_at = ref (-1) in
    let finish_substitution index = L.emit_substitution ~line_of ~emit:note_expansion text index in
    let finish_backtick ?(in_double_quotes = false) index =
      L.emit_backtick ~in_double_quotes ~line_of ~emit:note_expansion text index
    in
    let finish_parameter ?(in_double_quotes = false) index =
      L.emit_parameter ~in_double_quotes ~line_of ~emit:note_expansion text index
    in
    let rec loop index quote escaped parens arithmetic dbracket =
      if index < length then
        let c = text.[index] in
        let continue ?(quote = quote) ?(escaped = false) ?(parens = parens)
            ?(arithmetic = arithmetic) ?(dbracket = dbracket) next =
          loop next quote escaped parens arithmetic dbracket
        in
        match quote with
        | `Single -> continue ?quote:(Option.some_if (Char.equal c '\'') `None) (index + 1)
        | `Ansi_c ->
            if escaped then continue (index + 1)
            else if Char.equal c '\\' then continue ~escaped:true (index + 1)
            else continue ?quote:(Option.some_if (Char.equal c '\'') `None) (index + 1)
        | `Double ->
            if escaped then continue (index + 1)
            else if Char.equal c '\\' then continue ~escaped:true (index + 1)
            else if starts_at index "$(" then continue (finish_substitution index)
            else if starts_at index "${" then
              continue (finish_parameter ~in_double_quotes:true index)
            else if Char.equal c '`' then continue (finish_backtick ~in_double_quotes:true index)
            else continue ?quote:(Option.some_if (Char.equal c '"') `None) (index + 1)
        | `None -> (
            let frame = top () in
            let word_start =
              index = 0
              || !glued_at <> index - 1
                 && (Char.is_whitespace text.[index - 1]
                    || List.mem [ ';'; '&'; '|'; '('; ')' ] text.[index - 1] ~equal:Char.equal)
            in
            let mark () =
              if not (Char.is_whitespace c) then
                match frame.phase with
                | Commands -> if Option.is_none !statement_start then statement_start := Some index
                | Pattern pattern -> pattern.started <- true
                | Header header -> if word_start then header.words <- header.words + 1
            in
            (* What a [(] or [{] here would open; nothing right after a compound's closer. *)
            let opening () =
              if Option.is_some !closed then `No else opener (sub !operand_start index)
            in
            (* Words, quotes and substitutions in every phase; command structure in [Commands]. *)
            let rec text_step () =
              mark ();
              let glued finish =
                glued_at := finish - 1;
                continue finish
              in
              let is_process_substitution () =
                (not arithmetic) && Char.equal c '(' && index > 0
                && List.mem [ '<'; '>' ] text.[index - 1] ~equal:Char.equal
              in
              if starts_at index "$'" then continue ~quote:`Ansi_c (index + 2)
              else if starts_at index "$(" then glued (finish_substitution index)
              else if starts_at index "${" then glued (finish_parameter index)
              else if Char.equal c '\'' then continue ~quote:`Single (index + 1)
              else if Char.equal c '"' then continue ~quote:`Double (index + 1)
              else if Char.equal c '`' then glued (finish_backtick index)
              else if is_process_substitution () then glued (finish_substitution (index - 1))
              else if dbracket then
                if word_start && starts_at index "]]" && word_ends_at (index + 2) then
                  continue ~dbracket:false (index + 2)
                else continue (index + 1)
              else if parens > 0 then
                if Char.equal c '(' then continue ~parens:(parens + 1) (index + 1)
                else if Char.equal c ')' then
                  let next_parens = parens - 1 in
                  continue ~parens:next_parens
                    ~arithmetic:(arithmetic && next_parens > 0)
                    (index + 1)
                else continue (index + 1)
              else
                match frame.phase with
                | Header _ | Pattern _ ->
                    if Char.equal c '(' then
                      continue ~parens:1 ~arithmetic:(starts_at index "((") (index + 1)
                    else continue (index + 1)
                | Commands -> command_step ()
            and command_step () =
              if word_start && starts_at index "[[" && word_ends_at (index + 2) then
                continue ~dbracket:true (index + 2)
              else if Char.equal c '(' then
                let rec skip_blank index =
                  if index < length && List.mem [ ' '; '\t' ] text.[index] ~equal:Char.equal then
                    skip_blank (index + 1)
                  else index
                in
                let after = skip_blank (index + 1) in
                if after < length && Char.equal text.[after] ')' then
                  (* A function head's [()]: the body is what opens next. *)
                  continue (after + 1)
                else
                  match opening () with
                  | `Group when not (starts_at index "((") ->
                      push (Group `Paren) ~at:index ~next:(index + 1) ~phase:Commands
                        ~open_branch:(Some (false, false));
                      continue (index + 1)
                  | `Function_body ->
                      push (Function `Paren) ~at:index ~next:(index + 1) ~phase:Commands
                        ~open_branch:(Some (false, false));
                      continue (index + 1)
                  | `Group | `No -> continue ~parens:1 ~arithmetic:(starts_at index "((") (index + 1)
              else if Char.equal c ')' then (
                (match frame.kind with
                | Some (Group `Paren | Function `Paren) -> pop index (index + 1)
                | _ ->
                    refuse (line_of index)
                      (Refusals.fail "a `)` that closes no subshell or case pattern");
                    end_statement index (index + 1));
                continue (index + 1))
              else
                match if word_start then keyword (word_at index) else None with
                | Some next -> continue next
                | None ->
                    if Char.equal c ';' then (
                      match frame.kind with
                      | Some Case when starts_at index ";;" || starts_at index ";&" ->
                          let width = if starts_at index ";;&" then 3 else 2 in
                          end_statement index (index + width);
                          close_branch frame;
                          frame.phase <- Pattern { started = false };
                          frame.falls_through <- not (width = 2 && starts_at index ";;");
                          continue (index + width)
                      | _ ->
                          end_statement index (index + 1);
                          continue (index + 1))
                    else if starts_at index "&&" then (
                      connect index And (index + 2);
                      continue (index + 2))
                    else if starts_at index "||" then (
                      connect index Or (index + 2);
                      continue (index + 2))
                    else if starts_at index "|&" then (
                      connect index Pipe (index + 2);
                      continue (index + 2))
                    else if Char.equal c '|' && not (index > 0 && Char.equal text.[index - 1] '>')
                    then (
                      connect index Pipe (index + 1);
                      continue (index + 1))
                    else if
                      Char.equal c '&'
                      && (not
                            (index > 0 && List.mem [ '>'; '<' ] text.[index - 1] ~equal:Char.equal))
                      && not (starts_at index "&>")
                    then (
                      end_statement ~async:true index (index + 1);
                      continue (index + 1))
                    else if Char.equal c '\n' then
                      if
                        ((not (List.is_empty !connectors)) && blank index && Option.is_none !closed)
                        || Poly.equal (opening ()) `Function_body
                      then
                        (* An operand still to come, or a function body on the next line. *)
                        continue (index + 1)
                      else (
                        end_statement index (index + 1);
                        continue (index + 1))
                    else continue (index + 1)
            (* A reserved word in command position: where the scan resumes after it, if it was
               one. *)
            and keyword word =
              let next = index + String.length word in
              let fits = blank index in
              let opens () = Poly.equal (opening ()) `Group in
              let continue_after () = Some next in
              let enter kind ~phase ~open_branch =
                push kind ~at:index ~next ~phase ~open_branch;
                continue_after ()
              in
              let switch ~condition =
                end_statement index next;
                open_branch frame ~condition;
                continue_after ()
              in
              let misfit () =
                mismatch index word;
                continue_after ()
              in
              match (word, frame.kind, frame.open_branch) with
              | "{", _, _ when opens () ->
                  enter (Group `Brace) ~phase:Commands ~open_branch:(Some (false, false))
              | "{", _, _ when Poly.equal (opening ()) `Function_body ->
                  enter (Function `Brace) ~phase:Commands ~open_branch:(Some (false, false))
              | "if", _, _ when opens () ->
                  enter If ~phase:Commands ~open_branch:(Some (true, false))
              | ("while" | "until"), _, _ when opens () ->
                  enter Loop ~phase:Commands ~open_branch:(Some (true, false))
              | ("for" | "select"), _, _ when opens () ->
                  enter Loop ~phase:(Header { words = 0; ended = false }) ~open_branch:None
              | "case", _, _ when opens () ->
                  enter Case ~phase:(Header { words = 0; ended = false }) ~open_branch:None
              | "}", Some (Group `Brace | Function `Brace), _ when fits ->
                  pop index next;
                  continue_after ()
              | "then", Some If, Some (true, _) when fits -> switch ~condition:false
              | "elif", Some If, Some (false, _) when fits -> switch ~condition:true
              | "else", Some If, Some (false, _) when fits -> switch ~condition:false
              | "do", Some Loop, Some (true, _) when fits -> switch ~condition:false
              | ("fi", Some If, Some (false, _) | "done", Some Loop, Some (false, _)) when fits ->
                  pop index next;
                  continue_after ()
              | "esac", Some Case, _ when fits ->
                  pop index next;
                  continue_after ()
              | ("}" | "then" | "elif" | "else" | "do" | "fi" | "done" | "esac"), _, _ when fits ->
                  misfit ()
              | _ -> None
            in
            if Char.equal c '<' then
              Option.iter (Hashtbl.find heredocs index) ~f:(fun (line, payload) ->
                  note_expansion line payload);
            if escaped then (
              glued_at := index;
              continue (index + 1))
            else if Char.equal c '\\' then (
              mark ();
              continue ~escaped:true (index + 1))
            else if Char.equal c '#' && word_start then
              continue (Option.value (String.index_from text index '\n') ~default:length)
            else if parens > 0 || dbracket then text_step ()
            else
              match frame.phase with
              | Commands -> text_step ()
              | Pattern pattern ->
                  (* An unquoted [;] cannot be part of a pattern; it is the separator
                     {!Shell_lexer.numbered_spliced_lines} adds when it joins a condition header
                     that holds a [case]. *)
                  if Char.is_whitespace c || List.mem [ '|'; ';' ] c ~equal:Char.equal then
                    continue (index + 1)
                  else if Char.equal c '(' && not pattern.started then (
                    pattern.started <- true;
                    continue (index + 1))
                  else if Char.equal c ')' then (
                    frame.phase <- Commands;
                    open_branch frame ~condition:false;
                    operand_start := index + 1;
                    continue (index + 1))
                  else if word_start && (not pattern.started) && String.equal (word_at index) "esac"
                  then (
                    pop index (index + 4);
                    continue (index + 4))
                  else text_step ()
              | Header header ->
                  let word = if word_start then word_at index else "" in
                  let loop_header = match frame.kind with Some Loop -> true | _ -> false in
                  if Char.equal c '\n' || (loop_header && Char.equal c ';') then (
                    header.ended <- true;
                    continue (index + 1))
                  else if Char.is_whitespace c then continue (index + 1)
                  else if loop_header && String.equal word "do" && (header.ended || header.words = 1)
                  then (
                    frame.phase <- Commands;
                    open_branch frame ~condition:false;
                    operand_start := index + 2;
                    continue (index + 2))
                  else if (not loop_header) && String.equal word "in" && header.words = 1 then (
                    frame.phase <- Pattern { started = false };
                    continue (index + 2))
                  else text_step ())
    in
    loop 0 `None false 0 false false;
    end_statement length length;
    while List.length !frames > 1 do
      let frame = top () in
      refuse (line_of frame.opened_at)
        (Refusals.fail "%s still open at the end of the file"
           (Option.value_map frame.kind ~default:"" ~f:describe));
      pop length length
    done;
    let top = top () in
    close_branch top;
    match top.branches with
    | [ branch ] -> branch
    | _ -> { condition = false; fallthrough = false; statements = [] }

  let is_pipe = function Pipe -> true | And | Or -> false

  (** [text] without the [time] ([-p], [--]) that may stand in front of the [!] of the pipeline it
      times. *)
  let untimed text =
    let strip word text =
      match String.chop_prefix text ~prefix:word with
      | Some rest when (not (String.is_empty rest)) && Char.is_whitespace rest.[0] ->
          Some (String.lstrip rest)
      | Some _ | None -> None
    in
    match strip "time" text with
    | None -> text
    | Some rest ->
        let rest = Option.value (strip "-p" rest) ~default:rest in
        Option.value (strip "--" rest) ~default:rest

  (** Whether operand [index] of [statement] runs in a shell of its own: a pipeline element, or part
      of a background job. *)
  let runs_apart statement index =
    statement.async
    || (index > 0 && is_pipe (List.nth_exn statement.connectors (index - 1)))
    || index < List.length statement.connectors
       && is_pipe (List.nth_exn statement.connectors index)

  (** Every command that may turn errexit on anywhere -- in a subshell or pipeline too, where a
      function defined beside it may run -- with the function bodies it sits in. *)
  let rec enabling_sites ~functions sites (branch : branch) =
    List.fold branch.statements ~init:sites ~f:(fun sites statement ->
        List.fold statement.operands ~init:sites ~f:(fun sites operand ->
            match operand.compound with
            | None -> (
                match L.command_errexit operand.text with
                | Some true -> functions :: sites
                | Some false | None -> sites)
            | Some ({ kind; branches } as compound) ->
                let functions =
                  match kind with Function _ -> compound :: functions | _ -> functions
                in
                List.fold branches ~init:sites ~f:(enabling_sites ~functions)))

  (** Every word of every simple command in [branch], anywhere -- so a command run through
      [builtin]/[command] is among them too. *)
  let rec command_words (branch : branch) =
    List.concat_map branch.statements ~f:(fun statement ->
        List.concat_map statement.operands ~f:(fun operand ->
            match operand.compound with
            | None -> List.map (L.shell_words operand.text) ~f:L.literal_shell_word
            | Some compound -> List.concat_map compound.branches ~f:command_words))

  let definition_name text =
    match L.drop_pipeline_prefix (L.shell_words text) with
    | [ head ] | [ "function"; head ] | [ head; "()" ] | [ "function"; head; "()" ] ->
        Some (Option.value (String.chop_suffix head ~suffix:"()") ~default:head)
    | _ -> None

  (** The functions [branch] defines anywhere, by name. *)
  let rec definitions (branch : branch) =
    List.concat_map branch.statements ~f:(fun statement ->
        List.concat_map statement.operands ~f:(fun operand ->
            match operand.compound with
            | None -> []
            | Some compound ->
                let own =
                  match compound.kind with
                  | Function _ ->
                      Option.to_list
                        (Option.map (definition_name operand.text) ~f:(fun n -> (n, compound)))
                  | _ -> []
                in
                own @ List.concat_map compound.branches ~f:definitions))

  let defined_functions branch = List.map (definitions branch) ~f:fst

  (** The words of a simple command from its command name on, as written (not decoded), past what
      can stand in front of it: [!], [time] ([-p], [--]), assignments and redirections. *)
  let command_argv ?(split_redirections = false) text =
    let rec drop = function
      | "!" :: rest -> drop rest
      | "time" :: "-p" :: "--" :: rest | "time" :: ("-p" | "--") :: rest | "time" :: rest ->
          drop rest
      | word :: rest when L.syntactic_assignment word -> drop rest
      | word :: rest -> (
          match L.redirection_prefix word with
          | Some true -> drop rest
          | Some false -> drop (List.drop rest 1)
          | None -> word :: rest)
      | [] -> []
    in
    let words = L.shell_words ~split_redirections text in
    drop (if split_redirections then L.strip_redirections words else words)

  (** The command name a simple command runs, past what can stand in front of it ({!command_argv}).
      [command] and [builtin] are names of their own: neither runs a function. *)
  let command_name text = Option.map (List.hd (command_argv text)) ~f:L.literal_shell_word

  (** Every simple command in [branch], anywhere, with the statement it is operand [index] of. *)
  let rec simple_commands (branch : branch) =
    List.concat_map branch.statements ~f:(fun statement ->
        List.concat_mapi statement.operands ~f:(fun index operand ->
            match operand.compound with
            | None -> [ (operand.text, statement, index) ]
            | Some compound -> List.concat_map compound.branches ~f:simple_commands))

  type judgement = {
    statement : statement;
    errexit : bool;  (** Errexit may be on where the statement runs. *)
    consumed : bool;  (** Its status reaches a condition or a context that hands it on. *)
  }

  (** Every statement of [top] with the errexit state it may run under and whether its status is
      consumed (see the module header), in source order; and whether the script may turn errexit on
      at all. *)
  let judge top =
    let sites = enabling_sites ~functions:[] [] top in
    (* A [set] that may not be the builtin: shadowed by a function, or switched off by [enable -n]
       (an [enable] word in any command at all is distrusted). *)
    let shadowed =
      List.filter (defined_functions top) ~f:(String.equal "set")
      @ if List.mem (command_words top) "enable" ~equal:String.equal then [ "set" ] else []
    in
    let errexit_of text = L.command_errexit ~shadowed text in
    (* A loop or function body holding a [set -e] that runs in its own shell may be left -- by
       [break], [continue] or [return] -- right after it, whatever its end state says. A [set -e] in
       a subshell (a [( )] group, a [( )]-bodied function's definition) or in a pipeline element or
       background job that cannot run here changes nothing the body hands on, and the [break] or
       [return] beside it leaves only that subshell (gh-ocannl-1577). A brace-bodied function
       defined in the body is read through: its own leak is judged where it is entered. *)
    let rec may_enable branches =
      List.exists branches ~f:(fun (b : branch) ->
          List.exists b.statements ~f:(fun statement ->
              List.existsi statement.operands ~f:(fun index operand ->
                  let after = List.nth statement.connectors index in
                  let may_run_here =
                    (not statement.async) && not (Option.value_map after ~default:false ~f:is_pipe)
                  in
                  may_run_here
                  &&
                  match operand.compound with
                  | None -> Option.equal Bool.equal (L.command_errexit operand.text) (Some true)
                  | Some { kind = Group `Paren | Function `Paren; _ } -> false
                  | Some { branches; _ } -> may_enable branches)))
    in
    (* One reading of the tree. [leaky]: some function body may turn errexit on for a caller that
       had it off, so no off state can be trusted. [unread]: the function bodies whose status every
       call the file shows discards. Returns the judgements and the bodies found to be leaky. *)
    let reading ~leaky ~unread =
      let judgements = Hashtbl.create (module Int) in
      let leak = ref [] in
      (* Off while a function body's transfer is computed from an entry it is not judged under. *)
      let recording = ref true in
      let record statement ~errexit ~consumed =
        if !recording then
          Hashtbl.update judgements statement.id ~f:(function
            | None -> { statement; errexit; consumed }
            | Some previous -> { previous with errexit = previous.errexit || errexit })
      in
      (* [ignored]: inside a compound whose status a condition, a [!] or a following [&&]/[||]
         reads, where bash ignores errexit for every command (the module header). *)
      let rec branch (b : branch) ~entry ~hands_on ~ignored =
        let last = List.length b.statements - 1 in
        let ignored = ignored || b.condition in
        List.foldi b.statements ~init:entry ~f:(fun index errexit statement ->
            let consumed = b.condition || (hands_on && index = last) in
            record statement ~errexit:(errexit && not ignored) ~consumed;
            run statement ~errexit ~consumed ~ignored)
      and run statement ~errexit ~consumed ~ignored =
        List.foldi statement.operands ~init:errexit ~f:(fun index errexit operand ->
            let apart = runs_apart statement index in
            let after = List.nth statement.connectors index in
            (* A pipeline's last element may run in this shell ([shopt -s lastpipe]). *)
            let may_run_here =
              (not statement.async) && not (Option.value_map after ~default:false ~f:is_pipe)
            in
            match operand.compound with
            | None -> (
                match errexit_of operand.text with
                | Some true when may_run_here -> true
                | Some false when (not leaky) && (not apart) && index = 0 -> false
                | _ -> errexit)
            | Some compound -> (
                (* The compound's own status: a following [&&]/[||] reads it, a following [|]
                   discards it, and as the last operand it is the statement's. *)
                let status_consumed =
                  match after with
                  | Some (And | Or) -> true
                  | Some Pipe -> false
                  | None -> consumed && not statement.async
                in
                let discarded =
                  statement.async || Option.value_map after ~default:false ~f:is_pipe
                in
                let ignored =
                  ignored
                  || (match after with Some (And | Or) -> true | Some Pipe | None -> false)
                  || String.is_prefix (untimed operand.text) ~prefix:"!"
                in
                let exit = enter compound ~entry:errexit ~status_consumed ~discarded ~ignored in
                match compound.kind with
                | (Group `Brace | If | Loop | Case) when apart && may_run_here -> errexit || exit
                | _ when apart -> errexit
                | Group `Paren | Function _ -> errexit
                | Group `Brace | If | Loop | Case -> if index = 0 then exit else errexit || exit))
      and enter compound ~entry ~status_consumed ~discarded ~ignored =
        let branch ?(ignored = ignored) b ~entry ~hands_on = branch b ~entry ~hands_on ~ignored in
        match compound.kind with
        | Group `Brace ->
            List.fold compound.branches ~init:entry ~f:(fun entry body ->
                branch body ~entry ~hands_on:status_consumed)
        | Group `Paren ->
            List.iter compound.branches ~f:(fun body ->
                ignore (branch body ~entry ~hands_on:(not discarded) : bool));
            entry
        | Function shape ->
            (* A subshell body's own [set -e] cannot leak to its caller, but it reaches a recursive
               call of the same function. *)
            let entry' =
              List.exists sites ~f:(fun functions ->
                  (match shape with `Paren -> true | `Brace -> false)
                  || not (List.mem functions compound ~equal:phys_equal))
            in
            let hands_on = not (List.mem unread compound ~equal:phys_equal) in
            List.iter compound.branches ~f:(fun body ->
                (* Where the body runs is unknown: neither the definition's context nor its ignoring
                   applies. *)
                ignore (branch body ~entry:(leaky || entry') ~hands_on ~ignored:false : bool);
                (* A call from a caller with errexit off: may the body hand it back on? *)
                match shape with
                | `Brace ->
                    let saved = !recording in
                    recording := false;
                    if branch body ~entry:false ~hands_on ~ignored:false || may_enable [ body ] then
                      leak := compound :: !leak;
                    recording := saved
                | `Paren -> ());
            entry
        | If ->
            let last_condition, exits, bodies, conditions =
              List.fold compound.branches ~init:(entry, [], 0, 0)
                ~f:(fun (state, exits, bodies, conditions) b ->
                  if b.condition then
                    (branch b ~entry:state ~hands_on:false, exits, bodies, conditions + 1)
                  else
                    ( state,
                      branch b ~entry:state ~hands_on:status_consumed :: exits,
                      bodies + 1,
                      conditions ))
            in
            List.exists exits ~f:Fn.id || (bodies <= conditions && last_condition)
        | Loop ->
            (* A body hands nothing on: a later iteration overwrites its last statement's status. *)
            (* One pass from [head]: its end state, every state it passes through, and the states
               its condition ends in -- where a [while]/[until] loop is left when it is not left by
               [break]. *)
            let pass head =
              List.fold compound.branches ~init:(head, head, false)
                ~f:(fun (state, joined, tested) b ->
                  let exit = branch b ~entry:state ~hands_on:false in
                  (exit, joined || exit, tested || (b.condition && exit)))
            in
            (* [break] and [continue] can leave a body right after any [set -e] in it. *)
            let enables = may_enable compound.branches in
            let ((exit, _, _) as first) = pass entry in
            let head = entry || exit || enables in
            let _, joined, tested = if Bool.equal head entry then first else pass head in
            let conditional = List.exists compound.branches ~f:(fun b -> b.condition) in
            (if conditional then tested else joined) || enables
        | Case ->
            (* An arm ending in [;&]/[;;&] hands nothing on: the arm it falls into overwrites its
               status. *)
            (* [carried]: what arms that fall through may hand on -- with [;;&], past arms whose
               patterns do not match, so to every later arm. *)
            let rec arms carried joined = function
              | [] -> joined
              | arm :: rest ->
                  let falls_on = match rest with next :: _ -> next.fallthrough | [] -> false in
                  let exit =
                    branch arm ~entry:(entry || carried) ~hands_on:(status_consumed && not falls_on)
                  in
                  arms (carried || (falls_on && exit)) (joined || exit) rest
            in
            arms false entry compound.branches
      in
      ignore (branch top ~entry:leaky ~hands_on:false ~ignored:false : bool);
      (judgements, !leak)
    in
    let definitions = definitions top in
    let _, leaks = reading ~leaky:false ~unread:[] in
    let leaky = not (List.is_empty leaks) in
    (* The calls the file shows, by the function name each runs: a simple command whose command word
       names a function the file defines. *)
    let calls =
      List.filter_map (simple_commands top) ~f:(fun (text, statement, index) ->
          Option.bind (command_name text) ~f:(fun name ->
              Option.some_if
                (List.exists definitions ~f:(fun (defined, _) -> String.equal defined name))
                (name, (statement, index))))
    in
    (* Whether a call's status reaches nothing: a pipe after it discards it, and so does a
       background job; as its statement's status, it reaches something when the statement's is
       consumed or may be weighed by errexit. *)
    let discards judgements (statement, index) =
      match List.nth statement.connectors index with
      | Some (And | Or) -> false
      | Some Pipe -> true
      | None ->
          statement.async
          || Option.value_map (Hashtbl.find judgements statement.id) ~default:false
               ~f:(fun { errexit; consumed; _ } -> not (errexit || consumed))
    in
    (* The visible calls of a name. *)
    let calls_of name =
      List.filter_map calls ~f:(fun (called, site) ->
          Option.some_if (String.equal called name) site)
    in
    (* Which definition a call runs is a question of run-time order and shell scope, so a name
       defined more than once binds no call to one body: each of its bodies counts as discarded as
       soon as any of the name's calls discards -- loud where the discarding call ran another body,
       never silent. *)
    let ambiguous name =
      List.count definitions ~f:(fun (defined, _) -> String.equal defined name) > 1
    in
    (* A body hands its status on unless the file shows calls of it and every one discards the
       status; discarding a body's status can make a call in it discard too, so to a fixpoint. *)
    let rec settle unread =
      let judgements, _ = reading ~leaky ~unread in
      let found =
        List.filter_map definitions ~f:(fun (name, compound) ->
            let sites = calls_of name in
            Option.some_if
              (if ambiguous name then List.exists sites ~f:(discards judgements)
               else (not (List.is_empty sites)) && List.for_all sites ~f:(discards judgements))
              compound)
      in
      let grown =
        List.fold found ~init:unread ~f:(fun grown compound ->
            if List.mem grown compound ~equal:phys_equal then grown else compound :: grown)
      in
      if List.length grown = List.length unread then judgements else settle grown
    in
    let judgements =
      Hashtbl.data (settle [])
      |> List.sort ~compare:(fun a b -> Int.compare a.statement.id b.statement.id)
    in
    let leaking =
      List.filter_map definitions ~f:(fun (name, compound) ->
          Option.some_if (List.mem leaks compound ~equal:phys_equal) name)
      |> List.dedup_and_sort ~compare:String.compare
    in
    (judgements, not (List.is_empty sites), leaking)

  type t = {
    top : branch;  (** The compound structure, as read. *)
    structure_refusals : (int * Refusals.refusal) list;
        (** The structure's refusals in every script, whether or not it may turn errexit on. *)
    judgements : judgement list;
    lexical : (int * Refusals.refusal) list;
        (** {!Shell_lexer.numbered_spliced_lines}' refusals. *)
    refusals : (int * Refusals.refusal) list;
        (** This module's, for a script that may turn errexit on: elsewhere nothing is judged, so
            nothing rests on the structure. *)
    leaking : string list;
        (** The functions whose body may turn errexit back on for a caller that had it off, which
            make the whole file read with errexit on from its first line. *)
  }

  let parse ?(quoted_heredocs = false) text =
    let lexical = ref [] and refusals = ref [] and heredocs = ref [] in
    let lines =
      L.numbered_spliced_lines text
        ~refuse:(fun line reason -> lexical := (line, reason) :: !lexical)
        ~heredoc:(fun ~opener ~opener_end:_ ~first ~last:_ ~quoted body ->
          if quoted_heredocs || not quoted then
            heredocs := (opener, (first, L.Heredoc { body; quoted })) :: !heredocs)
    in
    let refuse line reason = refusals := (line, reason) :: !refusals in
    let top = structure ~refuse ~heredocs:!heredocs lines in
    let structure_refusals =
      List.dedup_and_sort !refusals ~compare:(fun (line, reason) (line', reason') ->
          match Int.compare line line' with
          | 0 ->
              let by_message = String.compare reason.Refusals.message reason'.Refusals.message in
              if Int.equal by_message 0 then String.compare reason.format reason'.format
              else by_message
          | order -> order)
    in
    (top, List.rev !lexical, structure_refusals)

  let read text =
    let top, lexical, structure_refusals = parse text in
    let judgements, enables_errexit, leaking = judge top in
    let refusals = if enables_errexit then structure_refusals else [] in
    { top; structure_refusals; judgements; lexical; refusals; leaking }

  (** The note that makes the whole-file reading visible in the golden (gh-ocannl-1266): a file read
      this way loses every [set +e] in it silently otherwise. *)
  let note ~rel t =
    Option.some_if
      (not (List.is_empty t.leaking))
      (Printf.sprintf
         "%s: read with errexit on from its first line: %s may turn errexit back on for a caller \
          that had it off"
         rel
         (String.concat ~sep:", "
            (List.map t.leaking ~f:(fun name -> Printf.sprintf "function `%s`" name))))

  (** The lines of the statements [shape] picks that run under errexit with their status consumed by
      nothing. *)
  let flagged t ~shape =
    List.filter_map t.judgements ~f:(fun { statement; errexit; consumed } ->
        Option.some_if (errexit && (not consumed) && shape statement) statement.line)
    |> List.dedup_and_sort ~compare:Int.compare

  let diagnostics ~rel t =
    let contextualize kind (line, (reason : Refusals.refusal)) =
      Refusals.with_message reason
        (Printf.sprintf "%s:%d: shell %s context is unsupported: %s" rel line kind reason.message)
    in
    List.map t.lexical ~f:(contextualize "lexical")
    @ List.map t.refusals ~f:(contextualize "execution")

  let controls () =
    List.iter
      [
        ("quoted", "cat <<'END'\nEN\\\nD\nEND\n");
        ("escaped", "cat <<E\\ND\nEN\\\nD\nEND\n");
        ("paired backslashes", "cat <<END\nEN\\\\\nD\nEND\n");
      ]
      ~f:(fun (name, text) ->
        let messages = diagnostics ~rel:"fixture.sh" (read text) in
        Verdict.p_empty
          (Printf.sprintf "heredoc fixture %s preserves its supported body" name)
          ~over:[ text ] messages);
    let refuses refusals ~format ~message =
      Refusals.check_failures ~source:"test/operations/shell_scripts_parse.ml" ~formats:[ format ]
        refusals
      && List.equal String.equal
           (List.map refusals ~f:(fun refusal -> refusal.Refusals.message))
           [ message ]
    in
    List.iter
      [
        ("cat <<END\ndata\n", 3, "unterminated outer heredoc");
        ("cat <<END", 1, "unterminated outer heredoc");
        ("cat <<$'END'\ndata\nEND\n", 1, "dollar-quoted heredoc delimiter");
        ("cat <<$\"END\"\ndata\nEND\n", 1, "dollar-quoted heredoc delimiter");
        ("cat <<'two\nlines'\ndata\n", 1, "multiline heredoc delimiter");
        ("set -e\ncat <<END\nEN\\\nD\n! probe\nEND\n", 3, "continued unquoted heredoc body");
        ("set -e\ncat <<EN\\\nD\nEN\\\nD\n! probe\nEND\n", 4, "continued unquoted heredoc body");
      ]
      ~f:(fun (text, line, reason) ->
        (* A delimiter the lexer cannot read can also leave the body unterminated. Each fixture pins
           its first refusal, and missing terminators have their own fixtures. *)
        let first = List.take (diagnostics ~rel:"fixture.sh" (read text)) 1 in
        Verdict.pf "unsupported shell lexical fixture %s reaches its refusal" reason
          (refuses first ~format:reason
             ~message:
               (Printf.sprintf "fixture.sh:%d: shell lexical context is unsupported: %s" line reason)));
    List.iter
      [
        ( "set -e\nfi\n",
          2,
          "`%s` does not close or continue the innermost open construct (%s)",
          "`fi` does not close or continue the innermost open construct (the top level)" );
        ( "set -e\nif true; then\n  :\ndone\nfi\n",
          4,
          "`%s` does not close or continue the innermost open construct (%s)",
          "`done` does not close or continue the innermost open construct (an `if`)" );
        ( "set -e\necho x )\n",
          2,
          "a `)` that closes no subshell or case pattern",
          "a `)` that closes no subshell or case pattern" );
        ( "set -e\n}\n",
          2,
          "`%s` does not close or continue the innermost open construct (%s)",
          "`}` does not close or continue the innermost open construct (the top level)" );
        ( "set -e\nwhile true; do\n  :\n",
          2,
          "%s still open at the end of the file",
          "a loop still open at the end of the file" );
        ( "set -e\ncase x in\n  x) : ;;\n",
          2,
          "%s still open at the end of the file",
          "a `case` still open at the end of the file" );
      ]
      ~f:(fun (text, line, format, reason) ->
        Verdict.pf "unsupported shell execution context %S reaches its refusal" text
          (refuses
             (diagnostics ~rel:"fixture.sh" (read text))
             ~format
             ~message:
               (Printf.sprintf "fixture.sh:%d: shell execution context is unsupported: %s" line
                  reason)));
    (* The opposing control: without errexit there is nothing to judge, so nothing is refused. *)
    let messages = diagnostics ~rel:"fixture.sh" (read "fi\n") in
    Verdict.p_empty "a script that never turns errexit on is not refused for its structure"
      ~over:[ "fi\n" ] messages;
    (* A command list inside a substitution is text to this module, and a [case] in one closes no
       parenthesis with its patterns (gh-ocannl-1266). *)
    List.iter
      [
        ("command substitution", "set -e\nx=$(case $y in a) echo 1 ;; *) echo 2 ;; esac)\n");
        ( "multiline command substitution",
          "set -e\nx=$(\n  case $y in\n    (a) echo 1 ;;\n    @(b|c)) echo 2 ;&\n  esac\n)\n" );
        ("nested case", "set -e\nx=$(case $y in a) case $z in b) : ;; esac ;; esac)\n");
        ("timed case in a command substitution", "set -e\nx=$(time -p case y in y) : ;; esac)\n");
        ( "function-keyword body in a command substitution",
          "set -e\nx=$(function f { case x in a) : ;; esac; }; f)\n" );
        ("process substitution", "set -e\ncat <(case $y in a) echo 1 ;; esac) >/dev/null\n");
      ]
      ~f:(fun (name, text) ->
        let messages = diagnostics ~rel:"fixture.sh" (read text) in
        Verdict.p_empty
          (Printf.sprintf "a case inside a %s keeps the structure readable" name)
          ~over:[ text ] messages);
    (* The whole-file errexit reading is named in the golden, and only where it happens. *)
    let restore = "set -e\nf() {\n  set +e\n  x\n  set -e\n}\nset +e\n! probe\n" in
    Verdict.p "a save-and-restore function is named as the reason for the whole-file reading"
      (Option.equal String.equal
         (note ~rel:"fixture.sh" (read restore))
         (Some
            "fixture.sh: read with errexit on from its first line: function `f` may turn errexit \
             back on for a caller that had it off"));
    Verdict.p "a file whose functions leave errexit alone carries no whole-file note"
      (Option.is_none (note ~rel:"fixture.sh" (read "set -e\nf() {\n  x\n}\nset +e\n! probe\n")));
    Verdict.p "a function whose only set -e is in a subshell carries no whole-file note"
      (Option.is_none
         (note ~rel:"fixture.sh" (read "set -e\nf() {\n  ( set -e; x )\n}\nset +e\n! probe\n")));
    Verdict.p
      "a function that returns right after a direct set -e is named for the whole-file reading"
      (Option.equal String.equal
         (note ~rel:"fixture.sh"
            (read "set -e\nf() {\n  set -e\n  return 0\n  set +e\n}\nset +e\n! probe\n"))
         (Some
            "fixture.sh: read with errexit on from its first line: function `f` may turn errexit \
             back on for a caller that had it off"))
end

(** A deliberately textual check for statement-position command negation in scripts that enable
    errexit (gh-ocannl-895).

    Bash exempts [! command] from errexit because the command's status is being inverted. With
    nothing consuming that inverted status, the spelling looks like a negative assertion but cannot
    stop a [set -e] harness. A statement is flagged when the pipeline whose status its list hands on
    -- the last one, after any [&&]/[||], since a connector reads each earlier one -- begins with a
    [!] word (also with a redirection glued to it, [!>file]), and {!Shell_context} judges that it
    may run under errexit with its status consumed by nothing else: not a condition, not the last
    statement of a function body or a subshell. A [!] inside a command substitution or a test
    bracket is not a statement's first word, so those shapes stay valid. Beyond {!Shell_context}'s
    own boundary nothing is excluded: the arm is the shape above. *)
module Errexit_negation = struct
  module C = Shell_context

  type finding = { line : int }

  (* The pipeline whose status the list hands on is its last one, after the last [&&]/[||]: an
     earlier [! cmd] is read by the connector after it. *)
  let negated (statement : C.statement) =
    let start =
      List.foldi statement.connectors ~init:0 ~f:(fun index start -> function
        | C.And | C.Or -> index + 1
        | C.Pipe -> start)
    in
    match List.drop statement.operands start with
    | { text; _ } :: _ ->
        let text = C.untimed text in
        String.is_prefix text ~prefix:"!"
        && (String.length text = 1
           || Char.is_whitespace text.[1]
           || List.mem [ '<'; '>' ] text.[1] ~equal:Char.equal)
    | [] -> false

  let findings text = List.map (C.flagged (C.read text) ~shape:negated) ~f:(fun line -> { line })

  let report ~fail ~rel context =
    List.iter (C.flagged context ~shape:negated) ~f:(fun line ->
        fail
          (Printf.sprintf
             "%s:%d: statement-position `! command` is inert under errexit; route the assertion \
              through an `absent()`-style helper whose body uses `if`"
             rel line))

  let cases =
    [
      ("multiline single quote", "set -e\nx='data\n! probe\n'\n", []);
      ("multiline double quote", "set -e\nx=\"data\n! probe\n\"\n", []);
      ("quoted heredoc", "set -e\ncat <<'END'\n! probe\nEND\n", []);
      ("tab-stripped heredoc", "set -e\ncat <<-END\n\t! probe\n\tEND\n", []);
      ("continued if condition", "set -e\nif\n! probe\nthen :; fi\n", []);
      ("continued while condition", "set -e\nwhile\n! probe\ndo :; done\n", []);
      ("continued until condition", "set -e\nuntil\n! probe\ndo :; done\n", []);
      ("negation after heredoc", "set -e\ncat <<END\n! data\nEND\n! probe\n", [ 5 ]);
      ("negation after quote", "set -e\nx='data\n! data\n'\n! probe\n", [ 5 ]);
      ("negation in if body", "set -e\nif\n! probe\nthen\n! assertion\nfi\n", [ 5 ]);
      ("multiple heredocs", "set -e\ncat <<A <<'B'\n! data\nA\n! data\nB\n! probe\n", [ 7 ]);
      ("escaped delimiter", "set -e\ncat <<E\\ND\n! data\nEND\n! probe\n", [ 5 ]);
      ("quoted body preserves continuation", "set -e\ncat <<'END'\nEN\\\nD\nEND\n! probe\n", [ 6 ]);
      ("escaped body preserves continuation", "set -e\ncat <<E\\ND\nEN\\\nD\nEND\n! probe\n", [ 6 ]);
      ( "unquoted body with paired backslashes",
        "set -e\ncat <<END\nEN\\\\\nD\nEND\n! probe\n",
        [ 6 ] );
      ( "double quote preserves ordinary backslash",
        "set -e\ncat <<\"E\\ND\"\n! data\nE\\ND\n! probe\n",
        [ 5 ] );
      ( "quoted delimiter has whitespace",
        "set -e\ncat <<'END HERE'\n! data\nEND HERE\n! probe\n",
        [ 5 ] );
      ( "continued condition with heredoc",
        "set -e\nif cat <<END\n! data\nthen\nEND\n! probe\nthen :; fi\n! assertion\n",
        [ 8 ] );
      ("heredoc set text is data", "cat <<END\nset -e\nEND\n! probe\n", []);
      ("quoted set text is data", "x='data\nset -e\n'\n! probe\n", []);
      ("here-string resumes code", "set -e\ncat <<<word\n! probe\n", [ 3 ]);
      ("arithmetic shift resumes code", "set -e\n((x<<1))\n! probe\n", [ 3 ]);
      ("real comment hides consumer", "set -e\n! probe # || recover\n", [ 2 ]);
      ("continued consumer", "set -e\n! probe \\\n || recover\n", []);
      ("hash after spliced word", "set -e\n! probe foo\\\n#bar || recover\n", []);
      ("comment after spliced whitespace", "set -e\n! probe \\\n# || recover\n", [ 2 ]);
      ("statement-position ! grep", "set -e\n! grep -q missing output\n", [ 2 ]);
      ("combined errexit option", "set -euo pipefail\n! grep -q missing output\n", [ 2 ]);
      ("named errexit option", "set -o errexit\n! grep -q missing output\n", [ 2 ]);
      ("punctuated named errexit option", "set -o errexit;\n! grep -q missing output\n", [ 2 ]);
      ("quoted named errexit option", "set -o 'errexit'\n! grep -q missing output\n", [ 2 ]);
      ("quoted short errexit option", "set \"-e\"\n! grep -q missing output\n", [ 2 ]);
      ("concatenated quoted errexit name", "set -o erre'x'it\n! grep -q missing output\n", [ 2 ]);
      ("concatenated quoted short option", "set \"-\"e\n! grep -q missing output\n", [ 2 ]);
      ("builtin set", "builtin set -e\n! grep -q missing output\n", [ 2 ]);
      ("command set", "command set -e\n! grep -q missing output\n", [ 2 ]);
      ("command -- set", "command -- set -e\n! grep -q missing output\n", [ 2 ]);
      ("command -p set", "command -p set -e\n! grep -q missing output\n", [ 2 ]);
      ("command -p -- set", "command -p -- set -e\n! grep -q missing output\n", [ 2 ]);
      ("builtin -- set", "builtin -- set -e\n! grep -q missing output\n", [ 2 ]);
      ("plus bundle before errexit", "set +u -e\n! grep -q missing output\n", [ 2 ]);
      ("named plus option before errexit", "set +o nounset -e\n! grep -q missing output\n", [ 2 ]);
      ("assignment-prefixed set", "X=y set -e\n! grep -q missing output\n", [ 2 ]);
      ("append-assignment-prefixed set", "X+=y set -e\n! grep -q missing output\n", [ 2 ]);
      ("quoted assignment-prefixed set", "X='a b' set -e\n! grep -q missing output\n", [ 2 ]);
      ("redirection-prefixed set", ">/dev/null set -e\n! grep -q missing output\n", [ 2 ]);
      ("separate redirection-prefixed set", "> /dev/null set -e\n! grep -q missing output\n", [ 2 ]);
      ("ampersand-redirection-prefixed set", "&>/dev/null set -e\n! grep -q missing output\n", [ 2 ]);
      ( "separate ampersand-redirection-prefixed set",
        "&> /dev/null set -e\n! grep -q missing output\n",
        [ 2 ] );
      ("quoted set command", "s'et' -e\n! grep -q missing output\n", [ 2 ]);
      ("ANSI-C octal errexit option", "set -$'\\145'\n! grep -q missing output\n", [ 2 ]);
      ("ANSI-C hexadecimal errexit option", "set $'-\\x65'\n! grep -q missing output\n", [ 2 ]);
      ("ANSI-C short Unicode errexit option", "set -$'\\u0065'\n! grep -q missing output\n", [ 2 ]);
      ( "ANSI-C long Unicode errexit option",
        "set -$'\\U00000065'\n! grep -q missing output\n",
        [ 2 ] );
      ( "command-substitution assignment prefix",
        "X=$(printf value) set -e\n! grep -q missing output\n",
        [ 2 ] );
      ( "double-quoted command-substitution assignment prefix",
        "X=\"$(printf \"%s\" \"some value\")\" set -e\n! grep -q missing output\n",
        [ 2 ] );
      ( "double-quoted parameter-expansion assignment prefix",
        "X=\"${x:-\"some value\"}\" set -e\n! grep -q missing output\n",
        [ 2 ] );
      ( "parameter-expansion assignment prefix",
        "X=${x:-some value} set -e\n! grep -q missing output\n",
        [ 2 ] );
      ("noclobber redirection-prefixed set", ">| output set -e\n! grep -q missing output\n", [ 2 ]);
      ( "attached noclobber redirection-prefixed set",
        ">|output set -e\n! grep -q missing output\n",
        [ 2 ] );
      ("later set after set", "set -u; set -e\n! grep -q missing output\n", [ 2 ]);
      ("later set after command", "prepare; set -e\n! grep -q missing output\n", [ 2 ]);
      ("later set after AND", "prepare && set -e\n! grep -q missing output\n", [ 2 ]);
      ("later set after OR", "prepare || set -e\n! grep -q missing output\n", [ 2 ]);
      ("later set after async command", "prepare & set -e\n! grep -q missing output\n", [ 2 ]);
      ("timed set", "time set -e\n! grep -q missing output\n", [ 2 ]);
      ("portable timed set", "time -p set -e\n! grep -q missing output\n", [ 2 ]);
      ("piped timed set does not affect parent", "time set -e | cat\n! grep -q missing output\n", []);
      ("pipeline set does not affect parent", "set -e | cat\n! grep -q missing output\n", []);
      ("pipe-and set does not affect parent", "set -e |& cat\n! grep -q missing output\n", []);
      ("background set does not affect parent", "set -e &\n! grep -q missing output\n", []);
      ( "set after pipeline affects parent",
        "set -u | cat; set -e\n! grep -q missing output\n",
        [ 2 ] );
      ("set inside brace group", "{ set -e; }\n! grep -q missing output\n", [ 2 ]);
      ("set inside later brace group", "prepare; { set -e; }\n! grep -q missing output\n", [ 2 ]);
      ("set inside parenthesized group", "( set -e; )\n! grep -q missing output\n", []);
      ("set inside piped brace group", "{ set -e; } | cat\n! grep -q missing output\n", []);
      ("set inside pipe-and brace group", "{ set -e; } |& cat\n! grep -q missing output\n", []);
      ("set inside background brace group", "{ set -e; } &\n! grep -q missing output\n", []);
      ( "set inside redirected piped brace group",
        "{ set -e; } >/dev/null | cat\n! grep -q missing output\n",
        [] );
      ( "set inside separately redirected piped brace group",
        "{ set -e; } > /dev/null | cat\n! grep -q missing output\n",
        [] );
      ("set in if condition", "if set -e; then :; fi\n! grep -q missing output\n", [ 2 ]);
      ("set in while condition", "while set -e; do :; done\n! grep -q missing output\n", [ 2 ]);
      ("set in then body", "if true; then set -e; fi\n! grep -q missing output\n", [ 2 ]);
      ("set in case arm", "case x in x) set -e;; esac\n! grep -q missing output\n", [ 2 ]);
      ("quoted set text", "printf '%s' 'set -e;'; set -u\n! grep -q missing output\n", []);
      ( "set text inside unquoted parameter expansion",
        "echo ${x:-foo; set -e}\n! grep -q missing output\n",
        [] );
      ( "set text inside unquoted command substitution",
        "echo $(printf x; set -e)\n! grep -q missing output\n",
        [] );
      ("if ! command", "set -e\nif ! grep -q missing output; then :; fi\n", []);
      ("while ! command", "set -e\nwhile ! ready; do :; done\n", []);
      ("until ! command", "set -e\nuntil ! ready; do :; done\n", []);
      ("! command || fallback", "set -e\n! grep -q missing output || recover\n", []);
      ("! command && continuation", "set -e\n! grep -q missing output && continue_run\n", []);
      ("command substitution", "set -e\nresult=$(! grep -q missing output)\n", []);
      ("single-bracket test", "set -e\n[ ! -f output ]\n", []);
      ("double-bracket test", "set -e\n[[ ! -f output ]]\n", []);
      ("negation without errexit", "set -u\n! grep -q missing output\n", []);
      ("quoted AND/OR text", "set -e\n! printf '%s\\n' 'not || consumed'\n", [ 2 ]);
      ("nested AND/OR group", "set -e\n! (probe || recover)\n", [ 2 ]);
      ("nested AND/OR substitution", "set -e\n! cmd $(probe || recover)\n", [ 2 ]);
      ("nested AND/OR backtick substitution", "set -e\n! cmd `probe || recover`\n", [ 2 ]);
      ( "nested AND/OR double-quoted backtick substitution",
        "set -e\n! true \"`printf \"%s\" \"x || y\"`\"\n",
        [ 2 ] );
      ( "nested quotes in double-quoted substitution",
        "set -e\n! true \"$(printf \"%s\" \"x || y\")\"\n",
        [ 2 ] );
      ("nested quotes in parameter expansion", "set -e\n! true \"${x:-\"a || b\"}\"\n", [ 2 ]);
      ("ANSI-C quoted AND/OR text", "set -e\n! true $'can\\'t || consume'\n", [ 2 ]);
      ("outer AND/OR after nested group", "set -e\n! (probe || recover) || fallback\n", []);
      ("later OR after semicolon", "set -e\n! probe; cleanup || recover\n", [ 2 ]);
      ("later OR after async terminator", "set -e\n! probe & cleanup || recover\n", [ 2 ]);
      ("outer OR after stderr redirect", "set -e\n! probe &>/dev/null || recover\n", []);
      ("outer OR after descriptor redirect", "set -e\n! probe 2>&1 || recover\n", []);
      ("outer OR after pipe-and", "set -e\n! probe |& sink || recover\n", []);
      ("nested AND/OR in if command", "set -e\n! if probe && ready; then :; fi\n", [ 2 ]);
      ("outer OR after if command", "set -e\n! if probe && ready; then :; fi || recover\n", []);
      ( "if keyword used as an argument",
        "set -e\n! if probe; then echo fi; ready && steady; fi\n",
        [ 2 ] );
      ("nested if command", "set -e\n! if if probe || recover; then :; fi; then :; fi\n", [ 2 ]);
      ("ordinary if argument before outer OR", "set -e\n! echo if || recover\n", []);
      ("nested AND/OR in while command", "set -e\n! while probe || recover; do :; done\n", [ 2 ]);
      ("nested AND/OR in case command", "set -e\n! case x in x) probe || recover ;; esac\n", [ 2 ]);
      ("bang-adjacent output redirect", "set -e\n!>/dev/null probe\n", [ 2 ]);
      ("bang-adjacent input redirect", "set -e\n!</dev/null probe\n", [ 2 ]);
      ("bang-prefixed command name", "set -e\n!probe\n", []);
      ( "errexit set after an embedded hash",
        "echo foo#bar; set -e\n! grep -q missing output\n",
        [ 2 ] );
      ("errexit set by a continued command", "set \\\n-e\n! grep -q missing output\n", [ 3 ]);
      ("errexit set through shopt", "shopt -s -o errexit\n! grep -q missing output\n", [ 2 ]);
      ("builtin takes no -p", "builtin -p set -e\n! grep -q missing output\n", []);
      ( "errexit set after a literal-bracket test",
        "[ [ = x ]; set -e\n! grep -q missing output\n",
        [ 2 ] );
      ("errexit set through bundled shopt", "shopt -so errexit\n! grep -q missing output\n", [ 2 ]);
      ("errexit unset through shopt", "shopt -u -o errexit\n! grep -q missing output\n", []);
      ( "errexit set behind a variable-descriptor redirection",
        "{fd}>/dev/null set -e\n! grep -q missing output\n",
        [ 2 ] );
      ("embedded hash before an outer OR", "set -e\n! grep -q x#y output || recover\n", []);
      (* Execution context: any statement position, option transitions, status consumers. *)
      ("negation after a semicolon", "set -e\nprepare; ! probe\n", [ 2 ]);
      ("negation on a then line", "set -e\nif x; then ! probe; fi\n", [ 2 ]);
      ("negation in a brace group", "set -e\n{ ! probe; }\n", [ 2 ]);
      ("negation before a function's last statement", "set -e\nf() {\n  ! probe\n  :\n}\n", [ 3 ]);
      ("function's final negation", "set -e\nabsent() {\n  ! grep -q x f\n}\n", []);
      ("subshell's final negation", "set -e\n( ! probe )\n", []);
      ("negation before set -e", "! probe\nset -e\n", []);
      ("negation after set +e", "set -e\nset +e\n! probe\n", []);
      ("negation after set +e and set -e", "set -e\nset +e\nset -e\n! probe\n", [ 4 ]);
      ("negation after a conditional set +e", "set -e\nif x; then set +e; fi\n! probe\n", [ 3 ]);
      ("negation after a guarded set +e", "set -e\nx && set +e\n! probe\n", [ 3 ]);
      ("negation after a subshell set +e", "set -e\n( set +e )\n! probe\n", [ 3 ]);
      ("negation after set -e +e", "set -e +e\n! probe\n", []);
      ("negation after shopt -u -o errexit", "set -e\nshopt -u -o errexit\n! probe\n", [ 3 ]);
      (* A status overwritten before it reaches its consumer, and a call that turns errexit on. *)
      ( "function's final negation in a loop body",
        "set -e\nf() {\n  for x in y; do\n    ! probe\n  done\n}\n",
        [ 4 ] );
      ( "function's final negation in a fall-through arm",
        "set -e\nf() {\n  case $1 in\n    a) ! probe ;&\n    b) : ;;\n  esac\n}\n",
        [ 4 ] );
      ( "function's final negation in the last arm, ending in ;&",
        "set -e\nf() {\n  case $1 in\n    a) : ;;\n    b) ! probe ;&\n  esac\n}\n",
        [] );
      ( "negation after a call that turns errexit on",
        "set -e\nf() { set -e; }\nset +e\nf\n! probe\n",
        [ 5 ] );
      ( "negation after a builtin shadowed by a function",
        "set -e\nbuiltin() { :; }\nbuiltin set +e\n! probe\n",
        [ 4 ] );
      ("negation after an assignment and a ! word", "set -e\nX=y ! set +e || :\n! probe\n", [ 3 ]);
      ("negation after set + an expansion", "set -e\nset +\"$e\" || :\n! probe\n", [ 3 ]);
      ("timed negation", "set -e\ntime ! probe\n", [ 2 ]);
      ("tab-timed negation", "set -e\ntime\t! probe\n", [ 2 ]);
      ("negation after a quoted enable", "set -e\n\"enable\" -n set\nset +e || :\n! probe\n", [ 4 ]);
      ("negation after set +e with a long option", "set -e\nset +e --bad || :\n! probe\n", [ 3 ]);
      ( "negation after builtin enable",
        "set -e\nbuiltin enable -n set\nset +e || :\n! probe\n",
        [ 4 ] );
      ( "negation after a ;;& arm past a nonmatching one",
        "case x in x) set -e ;;& y) : ;; *) ! probe ;; esac\n",
        [ 1 ] );
      ("negation in a recursive subshell function", "f() (\n  ! probe\n  :\n  set -e\n)\n", [ 2 ]);
      ("portably timed negation", "set -e\ntime -p ! probe\n", [ 2 ]);
      ("negation after set +e with an unknown option", "set -e\nset +e -Z || :\n! probe\n", [ 3 ]);
      ( "negation after set +o with an unknown name",
        "set -e\nset +o errexit +o nonsense || :\n! probe\n",
        [ 3 ] );
      ("negation after enable", "set -e\nenable -n set\nset +e || :\n! probe\n", [ 4 ]);
      ("negation as the last operand of an AND list", "set -e\nprepare && ! probe\n", [ 2 ]);
      ("negation as the last operand of an OR list", "set -e\nprepare || ! probe\n", [ 2 ]);
      ("negation after set -e - +e", "set -e - +e\n! probe\n", [ 2 ]);
      ("negation after a conflicting shopt", "set -e\nshopt -s -u -o errexit || :\n! probe\n", [ 3 ]);
      ( "negation after a double-quoted backslash name",
        "set -e\n\"s\\et\" +e || :\n! probe\n",
        [ 3 ] );
      ( "negation after a set -e ending a pipeline",
        "shopt -s lastpipe\n: | set -e\n! probe\n",
        [ 3 ] );
      ("negation in a group an || tail reads", "set -e\n{ ! probe; x; } || recover\n", []);
      ("negation after a redirected set +e", "set -e\nset +e 2>/dev/null\n! probe\n", [ 3 ]);
      ( "negation after a builtin set +e beside a set function",
        "set -e\nset() { :; }\nbuiltin set +e\n! probe\n",
        [ 4 ] );
      ( "negation after set +e in a file with a save-and-restore function",
        "set -e\nf() {\n  set +e\n  x\n  set -e\n}\nset +e\n! probe\n",
        [ 8 ] );
      (* gh-ocannl-1577: a [set -e] in a subshell inside a brace-bodied function, or a loop, never
         reaches the caller -- the [return] or [break] beside it leaves only the subshell -- while a
         direct one followed by [return] does. *)
      ( "negation after set +e beside a function whose subshell turns errexit on",
        "set -e\nf() {\n  ( set -e; x )\n}\nset +e\nf\n! probe\n",
        [] );
      ( "negation after set +e beside a function whose subshell returns after set -e",
        "set -e\nf() {\n  ( set -e; return 0 )\n  set +e\n}\nset +e\nf\n! probe\n",
        [] );
      ( "negation after set +e beside a function whose piped group turns errexit on",
        "set -e\nf() {\n  { set -e; return 0; } | cat\n}\nset +e\nf\n! probe\n",
        [] );
      ( "negation after set +e beside a function that returns right after set -e",
        "set -e\nf() {\n  set -e\n  return 0\n  set +e\n}\nset +e\nf\n! probe\n",
        [ 9 ] );
      ( "negation after a loop whose subshell runs set -e before break",
        "set -e\nset +e\nfor x in a; do\n  ( set -e; break )\ndone\n! probe\n",
        [] );
      ( "negation after a loop left by break right after set -e",
        "set -e\nset +e\nfor x in a; do\n  set -e\n  break\n  set +e\ndone\n! probe\n",
        [ 8 ] );
      (* gh-ocannl-1266: a loop left through a condition that turns errexit off, a [case] inside a
         substitution, and the calls that decide whether a function's status is read. *)
      ( "negation after a loop whose condition turns errexit off",
        "set -e\nwhile set +e; read -r x; do :; done\n! probe\n",
        [] );
      ( "negation after a loop whose condition turns errexit off, then set -e",
        "set -e\nwhile set +e; read -r x; do :; done\nset -e\n! probe\n",
        [ 4 ] );
      ( "negation after a for loop whose body turns errexit off",
        "set -e\nfor x in a; do set +e; done\n! probe\n",
        [ 3 ] );
      ( "negation in a loop body re-entered by continue after set -e",
        "while read -r x; do\n  ! probe\n  set -e\n  continue\n  set +e\ndone\n",
        [ 2 ] );
      ( "negation after a case inside a command substitution",
        "set -e\nx=$(case $y in\n  a) echo 1 ;;\nesac)\n! probe\n",
        [ 5 ] );
      ( "negation after reserved-word spellings as arguments in a substitution",
        "set -e\nx=$(echo then case x in foo)\n! probe\n",
        [ 3 ] );
      ( "negation after a case spelled in a comment inside a substitution",
        "set -e\nx=$( # ; case x in\n  echo 1\n)\n! probe\n",
        [ 5 ] );
      ( "negation after an escaped space before a hash inside a substitution",
        "set -e\nx=$(echo foo\\ #literal)\n! probe\n",
        [ 3 ] );
      ( "negation after case and in as arithmetic variables inside a substitution",
        "set -e\nx=$(echo $((case + in)))\n! probe\n",
        [ 3 ] );
      ( "negation after an arithmetic command naming case inside a substitution",
        "set -e\nx=$( (( case = in )); echo 1 )\n! probe\n",
        [ 3 ] );
      ( "negation after an arithmetic substitution naming case",
        "set -e\nx=$((case + in))\n! probe\n",
        [ 3 ] );
      ( "negation after a substitution closer glued to a hash",
        "set -e\nx=$(echo $(echo x)#literal)\n! probe\n",
        [ 3 ] );
      ( "negation after a quote glued to a hash inside a substitution",
        "set -e\nx=$(echo 'x'#literal)\n! probe\n",
        [ 3 ] );
      ( "negation after an argument -p before case inside a substitution",
        "set -e\nx=$(echo -p case x in foo)\n! probe\n",
        [ 3 ] );
      ( "negation after a finished time and a command named -p before case inside a substitution",
        "set -e\nx=$(time; -p case x in foo)\n! probe\n",
        [ 3 ] );
      ( "negation after an esac argument inside a substitution's case arm",
        "set -e\nx=$(case $y in a) echo esac ;; esac)\n! probe\n",
        [ 3 ] );
      ( "negation inside a case inside a command substitution",
        "set -e\nx=$(case $y in a) ! probe ;; esac)\n",
        [] );
      ( "function's final negation, every call piped",
        "set -e\nabsent() {\n  ! grep -q x f\n}\nabsent | cat\n",
        [ 3 ] );
      ( "function's final negation, every call in the background",
        "set -e\nabsent() {\n  ! grep -q x f\n}\nabsent &\nwait\n",
        [ 3 ] );
      ( "function's final negation, called with errexit off",
        "set -e\nabsent() {\n  ! grep -q x f\n}\nset +e\nabsent\n",
        [ 3 ] );
      ( "function's final negation, one call piped and one weighed",
        "set -e\nabsent() {\n  ! grep -q x f\n}\nabsent | cat\nabsent\n",
        [] );
      ( "function's final negation, called as a condition",
        "set -e\nabsent() {\n  ! grep -q x f\n}\nif absent; then :; fi\n",
        [] );
      ( "function's final negation, through a caller whose status is discarded",
        "set -e\nabsent() {\n  ! grep -q x f\n}\ncheck() {\n  set +e\n  absent\n}\ncheck | cat\n",
        [ 3 ] );
      ( "function's final negation, its only call before a redefinition piped",
        "set -e\nf() {\n  ! grep -q x f\n}\nf | cat\nf() {\n  :\n}\nf\n",
        [ 3 ] );
      ( "function's final negation, its only call before a same-line redefinition piped",
        "set -e\nf() { ! probe; }; f | cat; f() { :; }; f\n",
        [ 2 ] );
      ( "function's final negation, every real call piped beside a quoted assignment-shaped command",
        "set -e\nf() {\n  ! probe\n}\nf | cat\nif 'X=1' f; then :; fi\n",
        [ 3 ] );
      ( "function's final negation, called after a conditional redefinition (declared loud)",
        "set -e\nf() { ! probe; }; f | cat; if false; then f() { :; }; fi; f\n",
        [ 2 ] );
      ( "function's final negation, every call piped under pipefail (declared loud)",
        "set -eo pipefail\nf() {\n  ! probe\n}\nf | cat\n",
        [ 3 ] );
      ( "function's final negation, called after a redefinition behind && (declared loud)",
        "set -e\nf() { ! probe; }; f | cat; false && f() { :; }; f\n",
        [ 2 ] );
      ( "function's final negation, defined and piped in a subshell beside a parent definition",
        "set -e\nf() { :; }\n( f() {\n  ! probe\n}; f | cat )\nf\n",
        [ 4 ] );
      ( "timed function's final negation, every call piped",
        "set -e\ntime f() {\n  ! probe\n}\nf | cat\n",
        [ 3 ] );
      ( "function's final negation, every call piped behind an array assignment",
        "set -e\nf() {\n  ! probe\n}\nA[0]=x f | cat\n",
        [ 3 ] );
      ( "function's final negation, run only as another command's argument",
        "set -e\nabsent() {\n  ! grep -q x f\n}\nrun absent | cat\ncommand absent | cat\n",
        [] );
    ]

  let controls () =
    List.iter cases ~f:(fun (name, text, expected) ->
        let actual = List.map (findings text) ~f:(fun finding -> finding.line) in
        if not (List.equal Int.equal actual expected) then
          eprintf "errexit-negation case %s: expected lines %s, found %s\n" name
            (String.concat ~sep:"," (List.map expected ~f:Int.to_string))
            (String.concat ~sep:"," (List.map actual ~f:Int.to_string));
        Verdict.pf "errexit-negation fixture %s is classified as specified" name
          (List.equal Int.equal actual expected));
    let messages = ref [] in
    report
      ~fail:(fun message -> messages := message :: !messages)
      ~rel:"fixture.sh"
      (C.read "set -e\n! grep -q missing output\n");
    let refused =
      List.equal String.equal !messages
        [
          "fixture.sh:2: statement-position `! command` is inert under errexit; route the \
           assertion through an `absent()`-style helper whose body uses `if`";
        ]
    in
    if refused then
      Test_scan.Refusal_control_manifest.observe_failure
        ~source:"test/operations/shell_scripts_parse.ml"
        ~format:
          "%s:%d: statement-position `! command` is inert under errexit; route the assertion \
           through an `absent()`-style helper whose body uses `if`";
    Verdict.p "the statement-position ! grep fixture reaches the absent()-style refusal" refused
end

(** The second member of the errexit-exempt family: a statement-position AND list of tests,
    [[ A ] && [ B ]], in a script that enables errexit (gh-ocannl-1023).

    Bash exempts every command of an [&&]/[||] list except the last from errexit, so when [A] fails
    the list is simply false and the script carries on. Only [B] can stop the harness. The pair
    reads as two checks and performs one, and it goes wrong only when the LEFT test fails -- which
    for an assertion is usually the case it was written for: `cancel_sweep`'s readiness check in
    `test/operations/sweep_harness.sh` was silent in exactly the tick-budget case it guarded. Unlike
    [! cmd], which any positive control exposes, the pair passes every control that breaks its right
    operand.

    {1 What it reads}

    The statements {!Shell_context} reads, under its errexit and consumer judgement. A statement is
    flagged when all of these hold:
    - it is an [&&]-only list of at least two operands, and every operand is a test command
      ({!is_test}: [\[], [\[\[] or [test], also by path and through [command]/[builtin], after [!],
      [time], assignments and redirections); a compound operand is not one;
    - {!Shell_context} judges that it may run under errexit with nothing consuming its status: not a
      condition, and not the last statement of a function body or a subshell -- directly, or as the
      last statement of a group, branch or arm that is itself such a last statement.

    A [||] anywhere in the list is its consumer: [[ A ] && [ B ] || die ...] makes the failure
    explicit, so nothing is exempt. That is the spelling the refusal points at, together with one
    predicate per statement. It is also the spelling for capturing the status in an expected-error
    control: [[ A ] && [ B ] || rc=$?]. A [rc=$?] as the NEXT statement is refused like any other --
    whether a later expansion still sees the list's status is a lexer of its own, and each of its
    mistakes would be a silent pass.

    {1 What it deliberately does not read}

    Beyond {!Shell_context}'s own boundary, everything below is outside this arm. The LOUD items
    (valid shell refused) are accepted costs; the SILENT ones are named so a reader knows exactly
    what the scan cannot vouch for.
    - Lists that mix a non-test command in, such as [[ A ] && grep -q x f] or
      [grep -q x f && [ B ]]. [[ A ] && action] is the conditional-execution idiom and is correct;
      telling an assertion from an action for arbitrary commands is not a textual question.
    - Lists whose connectors mix [||] and [&&] (the [||] is read as the consumer), and pipelines.
    - Wrappers beyond the POSIX builtin-runners: a test run through [env], [nice], [exec], [sudo]
      and the like is not recognized as a test. (Silent; {!Errexit_execution_controls} measures the
      [env] case.)
    - Operators glued to the word before them without whitespace, other than a redirection's own
      descriptor ([2>], [{fd}>]): [command>/dev/null test -e a] keeps [command>/dev/null] as one
      word, so the operand is not recognized as a test. (Silent.) *)
module Errexit_and_list = struct
  module L = Shell_lexer
  module C = Shell_context

  type finding = { line : int }

  (** Whether [operand] is a test command: its command word is [\[], [\[\[] or [test] -- or a path
      naming one, [/bin/test] -- once everything that can stand in front of it is dropped: [!],
      [time]/[time -p], assignments, redirections ([{fd}>] too), and the wrappers that run a builtin
      as such ([command], [command -p], [builtin]); [time] and each wrapper with an optional [--].
      [command -v test] is not a test: [-v] is not a dropped option. *)
  let is_test operand =
    let literal = L.literal_shell_word in
    let is word expected = String.equal (literal word) expected in
    let rec drop = function
      | "!" :: rest -> drop rest
      | "time" :: "-p" :: rest | "time" :: rest -> drop (drop_raw_dashdash rest)
      | word :: rest when L.assignment_prefix word -> drop rest
      | word :: rest when Option.is_some (L.redirection_prefix word) -> (
          match L.redirection_prefix word with
          | Some false -> drop (List.drop rest 1)
          | _ -> drop rest)
      | word :: rest when is word "command" || is word "builtin" -> (
          match rest with
          | option :: rest when is option "-p" && is word "command" -> drop (drop_dashdash rest)
          | rest -> drop (drop_dashdash rest))
      | words -> words
    and drop_dashdash = function word :: rest when is word "--" -> rest | words -> words
    and drop_raw_dashdash = function "--" :: rest -> rest | words -> words in
    match drop (L.shell_words operand) with
    | word :: _ ->
        List.mem [ "["; "[["; "test" ] (Shebang.basename (literal word)) ~equal:String.equal
    | [] -> false

  let bare_test_list (statement : C.statement) =
    List.length statement.operands >= 2
    && List.for_all statement.connectors ~f:(function C.And -> true | C.Or | C.Pipe -> false)
    && List.for_all statement.operands ~f:(fun (operand : C.operand) ->
        Option.is_none operand.compound && is_test operand.text)

  let findings text =
    List.map (C.flagged (C.read text) ~shape:bare_test_list) ~f:(fun line -> { line })

  let report ~fail ~rel context =
    List.iter (C.flagged context ~shape:bare_test_list) ~f:(fun line ->
        fail
          (Printf.sprintf
             "%s:%d: statement-position `[ A ] && [ B ]` passes silently when its FIRST test fails \
              under errexit; write one predicate per statement, or end the list with `|| die ...` \
              / `|| return 1`"
             rel line))

  let cases =
    [
      ("pair in multiline quote", "set -e\nx='data\n[ -e a ] && [ -e b ]\n'\n", []);
      ("pair in heredoc", "set -e\ncat <<END\n[ -e a ] && [ -e b ]\nEND\n", []);
      ("pair in continued if", "set -e\nif\n[ -e a ] && [ -e b ]\nthen :; fi\n", []);
      ("pair in continued while", "set -e\nwhile\n[ -e a ] && [ -e b ]\ndo :; done\n", []);
      ("pair in continued until", "set -e\nuntil\n[ -e a ] && [ -e b ]\ndo :; done\n", []);
      ("pair after heredoc", "set -e\ncat <<END\ndata\nEND\n[ -e a ] && [ -e b ]\n", [ 5 ]);
      ("quote closes before pair", "set -e\nx='data\n' ; [ -e a ] && [ -e b ]\n", [ 2 ]);
      (* Flagged: the shape, and each place a body statement can sit. *)
      ("bare pair", "set -e\n[ -e ready ] && [ -e running ]\n", [ 2 ]);
      ( "the cancel_sweep readiness check",
        "set -e\n[ -e \"$p.ready\" ] && [ -e \"$p.ssh\" ]\n",
        [ 2 ] );
      ("double-bracket pair", "set -e\n[[ -e ready ]] && [[ -e running ]]\n", [ 2 ]);
      ("test-command pair", "set -e\ntest -e ready && test -e running\n", [ 2 ]);
      ("three tests", "set -e\n[ -n \"$a\" ] && [ -d \"$a\" ] && [ \"$a\" != / ]\n", [ 2 ]);
      ("negated left test", "set -e\n! [ -e ready ] && [ -e running ]\n", [ 2 ]);
      ("negated right test", "set -e\n[ -e ready ] && ! [ -e running ]\n", [ 2 ]);
      ("pair after semicolon", "set -e\nprepare; [ -e ready ] && [ -e running ]\n", [ 2 ]);
      ("pair before semicolon", "set -e\n[ -e ready ] && [ -e running ]; cleanup\n", [ 2 ]);
      ("pair before comment", "set -e\n[ -e ready ] && [ -e running ] # both up\n", [ 2 ]);
      ("pair in then branch", "set -e\nif probe; then [ -e a ] && [ -e b ]; fi\n", [ 2 ]);
      ("pair in else branch", "set -e\nif probe; then :; else [ -e a ] && [ -e b ]; fi\n", [ 2 ]);
      ("pair in loop body", "set -e\nfor f in x; do [ -e a ] && [ -e b ]; done\n", [ 2 ]);
      ("pair in brace group", "set -e\n{ [ -e a ] && [ -e b ]; }\n", [ 2 ]);
      ("pair opening a subshell", "set -e\n( [ -e a ] && [ -e b ]; cleanup )\n", [ 2 ]);
      ("pair in case arm", "set -e\ncase $x in\n  y) [ -e a ] && [ -e b ] ;;\nesac\n", [ 3 ]);
      ( "pair in multi-pattern case arm",
        "set -e\ncase $x in\n  y|z) [ -e a ] && [ -e b ] ;;\nesac\n",
        [ 3 ] );
      ("indented pair", "set -e\nf() {\n  [ -e a ] && [ -e b ]\n  cleanup\n}\n", [ 3 ]);
      ("pair wrapped after &&", "set -e\n[ -e a ] &&\n  [ -e b ]\ncleanup\n", [ 2 ]);
      ("pair wrapped by backslash", "set -e\n[ -e a ] \\\n  && [ -e b ]\ncleanup\n", [ 2 ]);
      ("pair wrapped after && and comment", "set -e\n[ -e a ] && # a first\n  [ -e b ]\n", [ 2 ]);
      ("literal opening-bracket argument", "set -e\n[ [ = x ] && [ -e b ]\n", [ 2 ]);
      ("literal closing-bracket argument", "set -e\n[ x = ] ] && [ -e b ]\n", [ 2 ]);
      ("timed subshell", "set -e\ntime ( [ -e a ] && [ -e b ]; : )\n", [ 2 ]);
      ("portable timed subshell", "set -e\ntime -p ( [ -e a ] && [ -e b ]; : )\n", [ 2 ]);
      ("negated subshell", "set -e\n! ( [ -e a ] && [ -e b ]; : )\n", []);
      ("group as a later operand", "set -e\nprobe && { [ -e a ] && [ -e b ]; y; }\n", [ 2 ]);
      ("subshell as a later operand", "set -e\nprobe || ( [ -e a ] && [ -e b ]; y )\n", [ 2 ]);
      ("group in a pipeline", "set -e\n{ [ -e a ] && [ -e b ]; y; } | cat\n", [ 2 ]);
      ("group nested in a subshell", "set -e\n( { [ -e a ] && [ -e b ]; y; } )\n", [ 2 ]);
      ( "group opened on the pair's line",
        "set -e\nprobe && {\n  [ -e a ] && [ -e b ]\n  y\n}\n",
        [ 3 ] );
      ( "double-bracket pair with a regex group",
        "set -e\n[[ $x =~ ^(a|b)$ ]] && [[ -e b ]]\n",
        [ 2 ] );
      ("quoted operator in a test", "set -e\n[ \"$x\" = '||' ] && [ -e b ]\n", [ 2 ]);
      ("pair after async command", "set -e\nserver & [ -e a ] && [ -e b ]\n", [ 2 ]);
      (* A function's last command is its return value, which the call site weighs. *)
      ("function's final pair", "set -e\nready() {\n  [ -e a ] && [ -e b ]\n}\n", []);
      ("one-line function body", "set -e\nready() { [ -e a ] && [ -e b ]; cleanup; }\n", [ 2 ]);
      ("spaced one-line function body", "set -e\nready () { [ -e a ] && [ -e b ]; x; }\n", [ 2 ]);
      ("function-keyword body", "set -e\nfunction ready { [ -e a ] && [ -e b ]; x; }\n", [ 2 ]);
      ( "function-keyword body with parens",
        "set -e\nfunction ready() { [ -e a ] && [ -e b ]; x; }\n",
        [ 2 ] );
      ("one-line function's final pair", "set -e\nready() { [ -e a ] && [ -e b ]; }\n", []);
      ( "one-line function's final pair, explicit",
        "set -e\nready() { [ -e a ] && [ -e b ] || return 1; }\n",
        [] );
      ("compact function head", "set -e\nready(){ [ -e a ] && [ -e b ]; cleanup; }\n", [ 2 ]);
      ( "compact function-keyword head",
        "set -e\nfunction ready(){ [ -e a ] && [ -e b ]; x; }\n",
        [ 2 ] );
      ("command-wrapped tests", "set -e\ncommand test -e a && command test -e b\n", [ 2 ]);
      ("builtin-wrapped tests", "set -e\nbuiltin [ -e a ] && builtin -- test -e b\n", [ 2 ]);
      ("command -p wrapped tests", "set -e\ncommand -p test -e a && command -- [ -e b ]\n", [ 2 ]);
      ("tests named by path", "set -e\n/bin/test -e a && /usr/bin/test -e b\n", [ 2 ]);
      ( "parenthesized case pattern on the case line",
        "set -e\ncase x in (x) [ -e a ] && [ -e b ]; echo y;; esac\n",
        [ 2 ] );
      ( "parenthesized case pattern on its own line",
        "set -e\ncase $x in\n  (a|b) [ -e a ] && [ -e b ] ;;\nesac\n",
        [ 3 ] );
      ("redirected subshell", "set -e\n( y; [ -e a ] && [ -e b ]; z ) 2>/dev/null\n", [ 2 ]);
      ("escaped space before a hash", "set -e\n[ \"$x\" = foo\\ #bar ] && [ -e b ]\n", [ 2 ]);
      ( "redirected parenthesized case arm",
        "set -e\ncase x in (x) >/dev/null [ -e a ] && [ -e b ]; echo y;; esac\n",
        [ 2 ] );
      ("separately redirected subshell", "set -e\n( y; [ -e a ] && [ -e b ]; z ) > out\n", [ 2 ]);
      ( "timed subshell with an option terminator",
        "set -e\ntime -- ( [ -e a ] && [ -e b ]; : )\n",
        [ 2 ] );
      ( "portably timed subshell with an option terminator",
        "set -e\ntime -p -- ( [ -e a ] && [ -e b ]; : )\n",
        [ 2 ] );
      ("subshell function body", "set -e\nf() ( [ -e a ] && [ -e b ]; : )\n", [ 2 ]);
      ("spaced subshell function body", "set -e\nf () ( [ -e a ] && [ -e b ]; : )\n", [ 2 ]);
      ("function-keyword subshell body", "set -e\nfunction f() ( [ -e a ] && [ -e b ]; : )\n", [ 2 ]);
      ("errexit set by a continued command", "set \\\n-e\n[ -e a ] && [ -e b ]\n", [ 3 ]);
      ( "errexit set behind a variable-descriptor redirection",
        "{fd}>/dev/null set -e\n[ -e a ] && [ -e b ]\n",
        [ 2 ] );
      ( "function-keyword subshell body without parens",
        "set -e\nfunction f ( [ -e a ] && [ -e b ]; : )\n",
        [ 2 ] );
      ("errexit set by a timed command", "time -- set -e\n[ -e a ] && [ -e b ]\n", [ 2 ]);
      ("errexit set by a portably timed command", "time -p -- set -e\n[ -e a ] && [ -e b ]\n", [ 2 ]);
      ( "pair after a spliced line keeps its line number",
        "set -e\necho a \\\n  b\n[ -e a ] && [ -e b ]\n",
        [ 4 ] );
      ( "double-bracket regex with a character class",
        "set -e\n[[ $x =~ [[:space:]] && -e a ]] && [[ -e b ]]\n",
        [ 2 ] );
      ( "errexit set after a literal-bracket test",
        "[ [ = x ]; set -e\n[ -e a ] && [ -e b ]\n",
        [ 2 ] );
      ( "parenthesized case arm whose body is a subshell",
        "set -e\ncase x in (x) ( [ -e a ] && [ -e b ]; : );; esac\n",
        [ 2 ] );
      ( "pair after a comment ending in a backslash",
        "set -e\n# note \\\n[ -e a ] && [ -e b ]\n",
        [ 3 ] );
      ( "pair after a single-quoted trailing backslash",
        "set -e\necho 'x\\'\n[ -e a ] && [ -e b ]\n",
        [ 3 ] );
      ("builtin takes no -p", "builtin -p set -e\n[ -e a ] && [ -e b ]\n", []);
      ("timed test", "set -e\ntime [ -e a ] && [ -e b ]\n", [ 2 ]);
      ("timed test with an option terminator", "set -e\ntime -- [ -e a ] && [ -e b ]\n", [ 2 ]);
      ( "portably timed test with an option terminator",
        "set -e\ntime -p -- [ -e a ] && time -- [ -e b ]\n",
        [ 2 ] );
      ( "variable-descriptor redirected tests",
        "set -e\n{fd}>/dev/null [ -e a ] && {fd2}> /dev/null [ -e b ]\n",
        [ 2 ] );
      ( "separated here-document redirections",
        "set -e\n<<- EOF [ -e a ] && <<- EOF2 [ -e b ]\n",
        [ 2 ] );
      ("errexit set after an embedded hash", "echo foo#bar; set -e\n[ -e a ] && [ -e b ]\n", [ 2 ]);
      ("redirected test", "set -e\n2>/dev/null [ -e a ] && [ -e b ]\n", [ 2 ]);
      ("assignment-prefixed test", "set -e\nLC_ALL=C [ a \\< b ] && [ -e b ]\n", [ 2 ]);
      ( "function's final pair, explicit",
        "set -e\nready() {\n  [ -e a ] && [ -e b ] || return 1\n}\n",
        [] );
      (* Not flagged: the list's value is consumed. *)
      ("or-die tail", "set -e\n[ -e a ] && [ -e b ] || die 'not ready'\n", []);
      ("or-exit tail", "set -e\n[ -e a ] && [ -e b ] || exit 2\n", []);
      ("or-brace tail", "set -e\n[ -e a ] && [ -e b ] || { echo no >&2; exit 2; }\n", []);
      ("or tail on the next line", "set -e\n[ -e a ] && [ -e b ] ||\n  die 'not ready'\n", []);
      ("if condition", "set -e\nif [ -e a ] && [ -e b ]; then :; fi\n", []);
      ("elif condition", "set -e\nif x; then :; elif [ -e a ] && [ -e b ]; then :; fi\n", []);
      ("while condition", "set -e\nwhile [ -e a ] && [ -e b ]; do :; done\n", []);
      ("until condition", "set -e\nuntil [ -e a ] && [ -e b ]; do :; done\n", []);
      ("wrapped if condition", "set -e\nif [ -e a ] &&\n   [ -e b ]; then :; fi\n", []);
      ( "condition keyword on an earlier line",
        "set -e\nif\n  [ -e a ] && [ -e b ]; then :; fi\n",
        [] );
      (* A status capture is not a consumer: `|| rc=$?` is the spelling that is. *)
      ("status captured on the same line", "set -e\n[ -e a ] && [ -e b ]; rc=$?\n", [ 2 ]);
      ("status captured on the next line", "set -e\n[ -e a ] && [ -e b ]\nrc=$?\n", [ 2 ]);
      ("status captured by an or-tail", "set -e\n[ -e a ] && [ -e b ] || rc=$?\n", []);
      (* Option transitions in source order. *)
      ( "status captured with errexit off",
        "set -e\nset +e\n[ -e a ] && [ -e b ]; rc=$?\nset -e\n",
        [] );
      ("pair before set -e", "[ -e a ] && [ -e b ]\nset -e\n", []);
      ("pair after set +e and set -e", "set -e\nset +e\nset -e\n[ -e a ] && [ -e b ]\n", [ 4 ]);
      ( "pair after set +e in a piped group",
        "set -e\n{ set +e; } | cat\n[ -e a ] && [ -e b ]\n",
        [ 3 ] );
      ( "pair in a loop before a later set -e",
        "for f in x y; do\n  [ -e a ] && [ -e b ]\n  set -e\ndone\n",
        [ 2 ] );
      ( "pair in a function whose file turns errexit off",
        "set -e\nf() {\n  [ -e a ] && [ -e b ]\n  :\n}\nset +e\n",
        [ 3 ] );
      (* More status consumers: the last statement of a subshell, and through compound commands. *)
      ("subshell's final pair", "set -e\n( [ -e a ] && [ -e b ] )\n", []);
      ("piped subshell's final pair", "set -e\n( [ -e a ] && [ -e b ] ) | cat\n", [ 2 ]);
      ( "function's final pair in an if branch",
        "set -e\nf() {\n  if x; then\n    [ -e a ] && [ -e b ]\n  fi\n}\n",
        [] );
      ( "function's final pair in a case arm",
        "set -e\nf() {\n  case $1 in\n    a) [ -e a ] && [ -e b ] ;;\n  esac\n}\n",
        [] );
      ( "function's final pair before break",
        "set -e\nf() {\n  for x in y; do\n    [ -e a ] && [ -e b ]\n    break\n  done\n}\n",
        [ 4 ] );
      ( "function's final group read by an or-tail",
        "set -e\nf() {\n  { [ -e a ] && [ -e b ]; } || return 1\n  :\n}\n",
        [] );
      ("top-level if branch's final pair", "set -e\nif x; then\n  [ -e a ] && [ -e b ]\nfi\n", [ 3 ]);
      ("script's final pair", "set -e\nprepare\n[ -e a ] && [ -e b ]\n", [ 3 ]);
      (* A status overwritten before it reaches its consumer, and a call that turns errexit on. *)
      ( "function's final pair in a loop body",
        "set -e\nf() {\n  for x in y; do\n    [ -e a ] && [ -e b ]\n  done\n}\n",
        [ 4 ] );
      ( "function's final pair in a fall-through arm",
        "set -e\nf() {\n  case $1 in\n    a) [ -e a ] && [ -e b ] ;&\n    b) : ;;\n  esac\n}\n",
        [ 4 ] );
      ( "function's final pair in a ;;& arm",
        "set -e\nf() {\n  case $1 in\n    a) [ -e a ] && [ -e b ] ;;&\n    *) : ;;\n  esac\n}\n",
        [ 4 ] );
      ( "function's final pair in the last arm, ending in ;&",
        "set -e\nf() {\n  case $1 in\n    a) : ;;\n    b) [ -e a ] && [ -e b ] ;&\n  esac\n}\n",
        [] );
      ("pair in a timed negated subshell", "set -e\ntime ! ( [ -e a ] && [ -e b ]; x )\n", []);
      ( "pair after a call that turns errexit on",
        "set -e\nf() { set -e; }\nset +e\nf\n[ -e a ] && [ -e b ]\n",
        [ 5 ] );
      (* The shared reader carries the header to its keyword, and excludes heredoc data. *)
      ("condition before a do line", "set -e\nwhile\n  [ -e a ] && [ -e b ]\ndo :; done\n", []);
      ("condition before a then line", "set -e\nif\n  [ -e a ] && [ -e b ];\nthen :; fi\n", []);
      ( "heredoc data line reading as a keyword",
        "set -e\n[ -e a ] && [ -e b ] <<EOF\nthen\nEOF\n",
        [ 2 ] );
      ("quoted do after the pair", "set -e\n[ -e a ] && [ -e b ]; \"do\"\n", [ 2 ]);
      ("escaped then after the pair", "set -e\n[ -e a ] && [ -e b ]; \\then\n", [ 2 ]);
      (* Not flagged: outside the declared shape. *)
      ("command -v lookups", "set -e\ncommand -v test && command -v jq\n", []);
      ("conditional action", "set -e\n[ -n \"$a\" ] && echo \"$a\"\n", []);
      ("tests then an action", "set -e\n[ -e a ] && [ -e b ] && touch ready\n", []);
      ("single double-bracket test", "set -e\n[[ -e a && -e b ]]\n", []);
      ("double-bracket test with a group", "set -e\n[[ ( -e a || -e b ) && -e c ]]\n", []);
      ("subshell as an if condition", "set -e\nif ( [ -e a ] && [ -e b ] ); then :; fi\n", []);
      ("mixed or-and list", "set -e\n[ -e a ] || [ -e b ] && [ -e c ]\n", []);
      ("pair piped", "set -e\n[ -e a ] && [ -e b ] | cat\n", []);
      ("quoted pair", "set -e\necho '[ -e a ] && [ -e b ]'\n", []);
      ("pair in command substitution", "set -e\nok=$([ -e a ] && [ -e b ] && echo y)\n", []);
      ("assignment then a test", "set -e\nx=1 && [ -e b ]\n", []);
      ("pair without errexit", "set -u\n[ -e a ] && [ -e b ]\n", []);
      (* gh-ocannl-1266. *)
      ( "pair after a loop whose condition turns errexit off",
        "set -e\nwhile set +e; read -r x; do :; done\n[ -e a ] && [ -e b ]\n",
        [] );
      ( "pair after a case inside a command substitution",
        "set -e\nx=$(case $y in a) echo 1 ;; esac)\n[ -e a ] && [ -e b ]\n",
        [ 3 ] );
      ( "function's final pair, every call piped",
        "set -e\nready() {\n  [ -e a ] && [ -e b ]\n}\nready | cat\n",
        [ 3 ] );
      ( "function's final pair, one call piped and one an or-tail",
        "set -e\nready() {\n  [ -e a ] && [ -e b ]\n}\nready | cat\nready || exit 1\n",
        [] );
    ]

  let controls () =
    List.iter cases ~f:(fun (name, text, expected) ->
        let actual = List.map (findings text) ~f:(fun finding -> finding.line) in
        if not (List.equal Int.equal actual expected) then
          eprintf "errexit-and-list case %s: expected lines %s, found %s\n" name
            (String.concat ~sep:"," (List.map expected ~f:Int.to_string))
            (String.concat ~sep:"," (List.map actual ~f:Int.to_string));
        Verdict.pf "errexit-and-list fixture %s is classified as specified" name
          (List.equal Int.equal actual expected));
    (* The negative control: a genuine bare pair reaches the refusal the repository scan issues. *)
    let messages = ref [] in
    report
      ~fail:(fun message -> messages := message :: !messages)
      ~rel:"fixture.sh"
      (C.read "set -e\n[ -e ready ] && [ -e running ]\n");
    let refused =
      List.equal String.equal !messages
        [
          "fixture.sh:2: statement-position `[ A ] && [ B ]` passes silently when its FIRST test \
           fails under errexit; write one predicate per statement, or end the list with `|| die \
           ...` / `|| return 1`";
        ]
    in
    if refused then
      Test_scan.Refusal_control_manifest.observe_failure
        ~source:"test/operations/shell_scripts_parse.ml"
        ~format:
          "%s:%d: statement-position `[ A ] && [ B ]` passes silently when its FIRST test fails \
           under errexit; write one predicate per statement, or end the list with `|| die ...` / \
           `|| return 1`";
    Verdict.p "the bare [ A ] && [ B ] fixture reaches the one-predicate-per-statement refusal"
      refused
end

(** {!Shell_context}'s contract, measured: each row places one assertion in a context, runs the
    script under the host's bash, and runs it again with a plain [false] in the assertion's place.
    The assertion is inert exactly when bash's outcome -- exit status and output -- differs from
    [false]'s: a failure that does not stop where [false] stops is one errexit lets past. A row
    declares what the scan does with it, and its claim holds only when bash agrees:
    - inert: flagged, and bash runs past the failure where [false] stops;
    - live: not flagged, and bash treats the failure exactly as it treats [false];
    - loud: flagged although bash treats it as [false] -- a declared over-approximation;
    - silent: not flagged although bash runs past it -- a declared blind spot;
    - refused: the script is refused as unsupported, and bash runs past it.

    These are the only scripts this file executes rather than parses, and they are this file's own
    literals: no repository script is ever run. Each row runs both arms' assertion ([! true] and
    [[ -n "" ] && [ -n x ]]) unless it names its own. The host decides the bash -- 3.2 on macOS, 5
    on Linux, Git for Windows' on Windows -- so a disagreement between versions surfaces as a failed
    claim on that platform rather than as a golden difference. *)
module Errexit_execution_controls = struct
  type arm = Negation | Pair
  type boundary = Inert | Live | Loud | Silent

  let default = function Negation -> "! true" | Pair -> "[ -n \"\" ] && [ -n x ]"

  let describe = function
    | Inert -> "flagged; bash runs past its failure where `false` stops"
    | Live -> "not flagged; bash treats its failure as it treats `false`"
    | Loud -> "flagged although bash treats its failure as `false` (declared loud)"
    | Silent -> "not flagged although bash runs past its failure (declared silent)"

  (** [;&] and [;;&], which bash 3.2 does not parse: a row that uses them states it, and is measured
      only where the host's bash runs this probe. *)
  let fallthrough = ("`;&` and `;;&`", "case x in x) : ;& y) : ;;& esac\n")

  (** [shopt -s lastpipe], which bash 3.2 lacks. *)
  let lastpipe = ("`lastpipe`", "shopt -s lastpipe\n")

  (** A [case] pattern without its leading [(] inside a substitution, which bash 3.2 reads as the
      substitution's closer. *)
  let case_in_substitution =
    ("a `case` inside `$( )`", "x=$(case y in y) : ;; esac)\ncat <(case y in y) : ;; esac)\n")

  let both ?requires boundary name template =
    ( name,
      template,
      [ (Negation, default Negation, boundary); (Pair, default Pair, boundary) ],
      requires )

  let rows =
    [
      (* Option transitions, in source order. *)
      both Inert "after set -e" "set -e\n@@\necho SURVIVED\n";
      both Live "before set -e" "@@\nset -e\necho SURVIVED\n";
      both Live "after set +e" "set -e\nset +e\n@@\nset -e\necho SURVIVED\n";
      both Inert "after set +e and set -e again" "set -e\nset +e\nset -e\n@@\necho SURVIVED\n";
      both Live "after set +o errexit" "set -o errexit\nset +o errexit\n@@\necho SURVIVED\n";
      both Inert "after set +e in a subshell" "set -e\n( set +e )\n@@\necho SURVIVED\n";
      both Inert "after set +e in a pipeline" "set -e\nset +e | :\n@@\necho SURVIVED\n";
      both Inert "after set +e in a background job" "set -e\nset +e &\nwait\n@@\necho SURVIVED\n";
      both Live "after set +e in a brace group" "set -e\n{ set +e; }\n@@\necho SURVIVED\n";
      both Inert "after set +e on an untaken branch"
        "set -e\nif [ -n \"\" ]; then set +e; fi\n@@\necho SURVIVED\n";
      both Loud "after set +e on a taken branch"
        "set -e\nif [ -n x ]; then set +e; fi\n@@\necho SURVIVED\n";
      both Inert "after set +e behind a failed &&"
        "set -e\n[ -n \"\" ] && set +e\n@@\necho SURVIVED\n";
      both Loud "after set +e behind a passed &&" "set -e\n[ -n x ] && set +e\n@@\necho SURVIVED\n";
      both Inert "after set -e in a case arm" "case x in x) set -e ;; esac\n@@\necho SURVIVED\n";
      both Inert "in a loop body before a later set -e"
        "for i in 1 2; do\n\
        \  if [ \"$i\" = 2 ]; then\n\
        \    @@\n\
        \    echo REACHED\n\
        \  fi\n\
        \  set -e\n\
         done\n\
         echo SURVIVED\n";
      both Inert "after a function that turns errexit on" "f() { set -e; }\nf\n@@\necho SURVIVED\n";
      both Inert "after a function that turns errexit on, called after set +e"
        "set -e\nf() { set -e; }\nset +e\nf\n@@\necho SURVIVED\n";
      both Loud "after set +e, beside an uncalled function that turns errexit on"
        "set -e\nf() { set -e; }\nset +e\n@@\necho SURVIVED\n";
      both Silent "after eval set -e" "eval 'set -e'\n@@\necho SURVIVED\n";
      both Inert "after set -e - +e" "set -e - +e\n@@\necho SURVIVED\n";
      both Inert "after set +e with an unknown option" "set -e\nset +e -Z || :\n@@\necho SURVIVED\n";
      both Inert "after set -e with a positional before +e"
        "set -e positional +e\n@@\necho SURVIVED\n";
      both Inert "after set +e behind a failed redirection"
        "set -e\nset +e >/nonexistent-ocannl-dir/out || :\n@@\necho SURVIVED\n";
      both Inert "after set +e, shadowed by a function named set"
        "set -e\nset() { :; }\nset +e\n@@\necho SURVIVED\n";
      both Loud "after time set +e" "set -e\ntime set +e\n@@\necho SURVIVED\n";
      both Loud "after builtin set +e" "set -e\nbuiltin set +e\n@@\necho SURVIVED\n";
      both Loud "after shopt -u -o errexit" "set -e\nshopt -u -o errexit\n@@\necho SURVIVED\n";
      both Inert "after set + an expansion that is not e"
        "set -e\ne=x\nset +\"$e\" || :\n@@\necho SURVIVED\n";
      both ~requires:lastpipe Inert "after set -e ending a lastpipe pipeline"
        "shopt -s lastpipe\n: | set -e\n@@\necho SURVIVED\n";
      both Inert "after a loop left by break right after set -e"
        "for i in 1; do\n  set -e\n  break\n  set +e\ndone\n@@\necho SURVIVED\n";
      both Live "after a loop whose subshell runs set -e before break"
        "set -e\nset +e\nfor i in 1; do\n  ( set -e; break )\ndone\n@@\necho SURVIVED\n";
      both Inert "after a function that returns right after set -e, called after set +e"
        "set -e\nf() {\n  set -e\n  return 0\n  set +e\n}\nset +e\nf\n@@\necho SURVIVED\n";
      both Live "after a function whose subshell returns after set -e, called after set +e"
        "set -e\nf() {\n  ( set -e; return 0 )\n  :\n}\nset +e\nf\n@@\necho SURVIVED\n";
      both Live "after a function whose piped group returns after set -e, called after set +e"
        "set -e\nf() {\n  { set -e; return 0; } | cat\n}\nset +e\nf\n@@\necho SURVIVED\n";
      both Inert "in a function defined and called in one subshell"
        "(\n  set -e\n  f() {\n    @@\n    :\n  }\n  f\n  echo REACHED\n)\necho SURVIVED\n";
      both Live "after a loop whose condition turns errexit off"
        "set -e\nn=0\nwhile set +e; [ \"$n\" = 0 ]; do n=1; done\n@@\necho SURVIVED\n";
      both Inert "after a for loop whose body turns errexit off, run zero times"
        "set -e\nset --\nfor i in \"$@\"; do set +e; done\n@@\necho SURVIVED\n";
      both Inert "in a loop body re-entered by continue after set -e"
        "for i in 1 2; do\n\
        \  if [ \"$i\" = 2 ]; then\n\
        \    @@\n\
        \    echo REACHED\n\
        \  fi\n\
        \  set -e\n\
        \  continue\n\
        \  set +e\n\
         done\n\
         echo SURVIVED\n";
      both ~requires:case_in_substitution Inert "after a case inside a command substitution"
        "set -e\nx=$(case y in y) echo 1 ;; esac)\n@@\necho SURVIVED\n";
      both ~requires:case_in_substitution Inert "after a case inside a process substitution"
        "set -e\ncat <(case y in y) echo 1 ;; esac) >/dev/null\n@@\necho SURVIVED\n";
      both ~requires:case_in_substitution Live "inside a case inside a command substitution"
        "set -e\nx=$(case y in y) @@ ;; esac)\necho SURVIVED\n";
      (* Status consumers. *)
      both Live "as a function's last statement" "set -e\nf() {\n  @@\n}\nf\necho SURVIVED\n";
      both Loud "as a function's last statement, every call piped"
        "set -e\nf() {\n  @@\n}\nf | cat\necho SURVIVED\n";
      both Loud "as a function's last statement, called with errexit off"
        "set -e\nf() {\n  @@\n}\nset +e\nf\necho SURVIVED\n";
      both Live "as a function's last statement, one call piped and one weighed"
        "set -e\nf() {\n  @@\n}\nf | cat\nf\necho SURVIVED\n";
      both Inert "before a function's last statement"
        "set -e\nf() {\n  @@\n  :\n}\nf\necho SURVIVED\n";
      both Live "as a function's last if branch"
        "set -e\nf() {\n  if [ -n x ]; then\n    @@\n  fi\n}\nf\necho SURVIVED\n";
      both Loud "as a function's last loop body, run once"
        "set -e\nf() {\n  for i in 1; do\n    @@\n  done\n}\nf\necho SURVIVED\n";
      both Inert "in a function's last loop body, overwritten by a later iteration"
        "set -e\n\
         f() {\n\
        \  for i in 1 2; do\n\
        \    if [ \"$i\" = 1 ]; then\n\
        \      @@\n\
        \    else\n\
        \      :\n\
        \    fi\n\
        \  done\n\
         }\n\
         f\n\
         echo SURVIVED\n";
      both Inert "before a break in a function's last loop"
        "set -e\nf() {\n  for i in 1; do\n    @@\n    break\n  done\n}\nf\necho SURVIVED\n";
      both Live "as a function's last case arm"
        "set -e\nf() {\n  case x in\n    x) @@ ;;\n  esac\n}\nf\necho SURVIVED\n";
      both ~requires:fallthrough Inert "as a function's case arm falling through with ;&"
        "set -e\nf() {\n  case x in\n    x) @@ ;&\n    y) : ;;\n  esac\n}\nf\necho SURVIVED\n";
      both ~requires:fallthrough Inert "as a function's case arm continuing with ;;&"
        "set -e\nf() {\n  case x in\n    x) @@ ;;&\n    x) : ;;\n  esac\n}\nf\necho SURVIVED\n";
      both ~requires:fallthrough Live "as a function's last case arm, ending in ;&"
        "set -e\nf() {\n  case x in\n    y) : ;;\n    x) @@ ;&\n  esac\n}\nf\necho SURVIVED\n";
      both Live "as a function's last brace group"
        "set -e\nf() {\n  {\n    @@\n  }\n}\nf\necho SURVIVED\n";
      both Live "as a function's last && operand group"
        "set -e\nf() {\n  [ -n x ] && {\n    @@\n  }\n}\nf\necho SURVIVED\n";
      both Live "as a subshell's last statement" "set -e\n(\n  @@\n)\necho SURVIVED\n";
      both Live "as a subshell's last statement in a branch"
        "set -e\nif [ -n x ]; then\n  ( @@ )\nfi\necho SURVIVED\n";
      both Loud "as the last statement of a piped subshell" "set -e\n( @@ ) | cat\necho SURVIVED\n";
      both Inert "as a top-level if branch's last statement"
        "set -e\nif [ -n x ]; then\n  @@\nfi\necho SURVIVED\n";
      both Inert "as a top-level brace group's last statement" "set -e\n{\n  @@\n}\necho SURVIVED\n";
      both Loud "as the script's last statement" "set -e\n@@\n";
      both Loud "before a statement reading its status"
        "set -e\n@@\nrc=$?\n[ \"$rc\" -eq 0 ]\necho SURVIVED\n";
      both Live "as an if condition" "set -e\nif @@; then :; fi\necho SURVIVED\n";
      both Live "before an || tail" "set -e\n@@ || echo caught\necho SURVIVED\n";
      ( "as a timed pipeline",
        "set -e\n@@\necho SURVIVED\n",
        [ (Negation, "time ! true", Inert) ],
        None );
      ( "as the last operand of an && list",
        "set -e\n[ -n x ] && @@\necho SURVIVED\n",
        [ (Negation, default Negation, Inert) ],
        None );
      both Live "in a group an || tail reads"
        "set -e\n{\n  @@\n  echo AFTER\n} || echo caught\necho SURVIVED\n";
      (* Pair only: the [!] in front is itself a negation statement, which the other arm flags. *)
      ( "in a negated subshell",
        "set -e\n! (\n  @@\n  echo AFTER\n)\necho SURVIVED\n",
        [ (Pair, default Pair, Live) ],
        None );
      both Loud "in a function only called with errexit off"
        "set -e\nf() {\n  @@\n  :\n}\nset +e\nf\necho SURVIVED\n";
      (* Wrappers. *)
      ( "through builtin-runners",
        "set -e\n@@\necho SURVIVED\n",
        [ (Pair, "command [ -n \"\" ] && builtin test -n x", Inert) ],
        None );
      ( "through time",
        "set -e\n@@\necho SURVIVED\n",
        [ (Pair, "time [ -n \"\" ] && [ -n x ]", Inert) ],
        None );
      ( "through env",
        "set -e\n@@\necho SURVIVED\n",
        [ (Pair, "env test -n \"\" && env test -n x", Silent) ],
        None );
    ]

  (** The exit status and standard output of [bash] running [text], with stdin and stderr closed to
      [/dev/null] and the startup variables {!cleared_variables} names cleared. *)
  let run bash text =
    let script = Stdlib.Filename.temp_file "ocannl_errexit_control" ".sh" in
    let output = Stdlib.Filename.temp_file "ocannl_errexit_control" ".out" in
    Exn.protect
      ~finally:(fun () ->
        List.iter [ script; output ] ~f:(fun path -> try Stdlib.Sys.remove path with _ -> ()))
      ~f:(fun () ->
        Out_channel.write_all script ~data:text;
        let devnull = if Stdlib.Sys.win32 then "NUL" else "/dev/null" in
        let out = Unix.openfile output [ Unix.O_WRONLY; Unix.O_TRUNC ] 0o600 in
        let inp = Unix.openfile devnull [ Unix.O_RDONLY ] 0o400 in
        let err = Unix.openfile devnull [ Unix.O_WRONLY ] 0o200 in
        let status =
          Exn.protect
            ~finally:(fun () -> List.iter [ out; inp; err ] ~f:Unix.close)
            ~f:(fun () ->
              let pid =
                Unix.create_process_env bash [| bash; script |] (force isolated_environment) inp out
                  err
              in
              snd (Unix.waitpid [] pid))
        in
        (status, In_channel.read_all output))

  let controls () =
    (* Resolved, and refused when absent, exactly as a bash script's checker is. *)
    let rel = "errexit execution controls" in
    match resolve ~rel (Shebang.Via_env { env_path = ""; command = "bash" }) with
    | Error reason -> Verdict.fail (Printf.sprintf "%s: %s" rel reason)
    | Ok bash ->
        let version = snd (run bash "printf '%s' \"$BASH_VERSION\"\n") in
        eprintf "errexit execution controls run under `%s`, bash %s (not part of the golden)\n" bash
          version;
        List.iter rows ~f:(fun (name, template, legs, requires) ->
            let hole =
              1
              + String.count
                  (String.prefix template (String.substr_index_exn template ~pattern:"@@"))
                  ~f:(Char.equal '\n')
            in
            let fill assertion =
              String.substr_replace_all template ~pattern:"@@" ~with_:assertion
            in
            (* Where the host's bash lacks the syntax a row needs, its bash half cannot be measured;
               the arms' fixture tables pin the scan's half of such a row on every host. *)
            let measurable, lacking =
              match requires with
              | None -> (true, "")
              | Some (syntax, probe) -> (Poly.equal (fst (run bash probe)) (Unix.WEXITED 0), syntax)
            in
            let reference = run bash (fill "false") in
            List.iter legs ~f:(fun (arm, assertion, boundary) ->
                let text = fill assertion in
                let observed = run bash text in
                let differs = not (Poly.equal observed reference) in
                let lines =
                  match arm with
                  | Negation -> List.map (Errexit_negation.findings text) ~f:(fun f -> f.line)
                  | Pair -> List.map (Errexit_and_list.findings text) ~f:(fun f -> f.line)
                in
                let reading =
                  match ((Shell_context.read text).refusals, lines) with
                  | _ :: _, _ -> `Refused
                  | [], [] -> `Unflagged
                  | [], [ line ] when line = hole -> `Flagged
                  | [], _ :: _ -> `Flagged_elsewhere
                in
                (* What the scan must read, and whether bash must show the assertion inert. *)
                let expected, inert =
                  match boundary with
                  | Inert -> (`Flagged, true)
                  | Live -> (`Unflagged, false)
                  | Loud -> (`Flagged, false)
                  | Silent -> (`Unflagged, true)
                in
                let holds = Poly.equal reading expected && Bool.equal differs inert in
                if measurable && not holds then
                  eprintf
                    "errexit execution control %s with `%s`: flagged lines %s (hole %d), refused \
                     %b, bash %s `false`\n"
                    name assertion
                    (String.concat ~sep:"," (List.map lines ~f:Int.to_string))
                    hole (Poly.equal reading `Refused)
                    (if differs then "differs from" else "matches");
                Verdict.gated ~aggregation:`Environment ~when_:measurable
                  ~on:(Printf.sprintf "bash %s, which lacks %s" version lacking)
                  (Printf.sprintf "errexit execution control %s, `%s`: %s" name assertion
                     (describe boundary))
                  holds))
end

(** A terminating signal trapped after an EXIT trap in the same shell (gh-ocannl-2332).

    Setting an EXIT trap makes Bash (3.2 and 5.x alike) install its own deferring handler on every
    terminating signal not yet trapped, and the first [trap] a script then sets on such a signal
    records THAT handler as the signal's original disposition: the one a subshell gets back when it
    resets the traps it inherited. So a subshell of that shell does not die when the signal is
    delivered; it handles it at its next signal check, after finishing the builtin or the fork it
    was in (the gh-ocannl-2242 bullet of build-and-test.md, under "The harness, shells and
    processes", says what that cost). Trapped before the EXIT trap, the signal keeps its default as
    the original, and a subshell dies on delivery. {!Trap_order.controls} measures the rules below
    against the host's bash.

    {1 What it reads}

    The simple commands of {!Shell_context}'s compound structure, per shell:
    - [trap ACTION SIGNAL...] (after an optional [--]), its words decoded as literals. Each signal
      is a name, with or without [SIG], in any case, or one of the numbers 0, 1, 2, 3, 6, 9, 13, 14
      and 15, which POSIX fixes; [0] is [EXIT]. The signals are read in the command's own order, so
      [trap f EXIT TERM] traps [TERM] after [EXIT]. An empty ACTION ([trap '' TERM]) ignores the
      signal, which a subshell inherits as ignored whatever the order, so it is never a finding;
      but, like any other trap, it records the signal's original disposition. [trap - SIGNAL...], a
      lone [trap SIGNAL] and a numeric first word reset, which records nothing here; [trap],
      [trap -p] and [trap -l] read nothing.
    - [harness_scratch], the shared harness support's (scripts/harness-support.sh), where the file
      does not define it, as the traps it sets: [INT] and [TERM], then [EXIT].
    - The terminating signals are bash's own list (sig.c's [terminating_signals]): [HUP], [INT],
      [ILL], [TRAP], [ABRT] ([IOT]), [EMT], [FPE], [BUS], [SEGV], [SYS], [PIPE], [ALRM], [TERM],
      [XCPU], [XFSZ], [VTALRM], [PROF], [LOST], [USR1], [USR2]. Any other signal name bash knows is
      read and needs no order.
    - The shell a command runs in: brace groups, [if], loops, [case] arms and [{ }] function bodies
      are the shell they sit in; a [( )] subshell, a [( )] function body, a pipeline element and a
      background job (its whole [&&]/[||] list) are a shell of their own, which starts with the
      original dispositions of the shell around it (a fork copies them) and its EXIT trap too: bash
      5.3 records its deferring handler as the original of a subshell's first trap after the
      parent's EXIT trap, where bash 3.2 records the default (loud there).
    - The order, as the paths through the file, each with a state of its own (past 32 distinct
      states at one point they merge, an EXIT trap on any counting and a signal recorded on one only
      unrecorded): an [if]'s bodies and a [case]'s arms are alternatives (and so is none of them,
      without [else] or with no arm taken), every arm after one ending in [;&] or [;;&] may carry
      that arm's exit, an operand after [&&] or [||] may not run, and a loop body is read twice, so
      that a trap early in it meets an EXIT trap set late in it. A function body is read where it is
      defined, from a fresh shell, for its own order, and again at each call of the function the
      file shows, in the caller's shell; a name defined more than once may run any of its bodies
      there.

    A finding is a [trap] with a non-empty ACTION on a terminating signal whose original
    disposition, recorded by that command or an earlier one in the same shell, is the deferring
    handler: a trap that came after an EXIT trap there. The finding stands whether or not the shell
    forks a subshell that receives the signal, which a text scan cannot see; trapping the signal
    before the EXIT trap costs nothing.

    {1 What it refuses}

    Loudly, as unread: a signal word that is not a literal signal name or one of those numbers
    ([$sig], [7]); and a script holding a [trap] whose compound structure {!Shell_context} could not
    read, since its shells would be a guess.

    {1 What it deliberately does not read}

    Silent: a function defined in another file sets no trap at its call, [harness_scratch] aside;
    nothing reaches across files, so a trap set in a sourced file or in a caller counts in neither;
    commands inside substitutions, [bash -c '...'] strings and heredoc bodies are text, so a script
    a harness generates is not read (gh-ocannl-2332's PR audits those by hand); a call through
    [eval], [command], [trap] or another command's argument is not followed. Loud: a condition is
    read as run, and an [exit] does not end the path it is on; and a reset records nothing, so a
    [trap] after it stands on whatever was recorded before (bash 3.2 records the original at a
    reset, bash 5 does not). *)
module Trap_order = struct
  module L = Shell_lexer
  module C = Shell_context

  let terminating =
    String.split ~on:' '
      "HUP INT ILL TRAP ABRT IOT EMT FPE BUS SEGV SYS PIPE ALRM TERM XCPU XFSZ VTALRM PROF LOST \
       USR1 USR2"

  (** The rest of bash's trap names, which need no order. *)
  let others =
    String.split ~on:' '
      "QUIT KILL STOP CHLD CLD CONT TSTP TTIN TTOU URG WINCH IO POLL INFO PWR STKFLT DEBUG ERR \
       RETURN"

  let numbers =
    [
      ("0", "EXIT");
      ("1", "HUP");
      ("2", "INT");
      ("3", "QUIT");
      ("6", "ABRT");
      ("9", "KILL");
      ("13", "PIPE");
      ("14", "ALRM");
      ("15", "TERM");
    ]

  (** A signal word as bash's [trap] reads it, or [None] for one this check cannot read. *)
  let signal word =
    match List.Assoc.find numbers word ~equal:String.equal with
    | Some name -> Some name
    | None ->
        let upper = String.uppercase word in
        let name = Option.value (String.chop_prefix upper ~prefix:"SIG") ~default:upper in
        Option.some_if (List.mem ("EXIT" :: (terminating @ others)) name ~equal:String.equal) name

  type original = Default | Deferring

  type shell = { exit_at : (int * string) option; originals : original Map.M(String).t }
  (** A shell's trap state: where it first set an EXIT trap, and the original disposition each
      terminating signal has recorded. *)

  let fresh = { exit_at = None; originals = Map.empty (module String) }

  (** A fork copies the originals, and for the order the parent's EXIT trap stands in the subshell
      too (bash 5.3; the module header). *)
  let subshell shell = shell

  (** Either of two states: an EXIT trap set if either set one; a signal recorded only where both
      recorded it, as the deferring handler if either recorded that. A signal one of them left
      unrecorded is recorded afresh by the next [trap] on it. *)
  let join a b =
    {
      exit_at = Option.first_some a.exit_at b.exit_at;
      originals =
        Map.merge a.originals b.originals ~f:(fun ~key:_ -> function
          | `Both (Default, Default) -> Some Default
          | `Both _ -> Some Deferring
          | `Left _ | `Right _ -> None);
    }

  type finding =
    | Deferred of { line : int; signal : string; exit_line : int; exit_by : string }
    | Unread_signal of { line : int; word : string }
    | Unread_structure of { line : int; reason : string }

  let line_of = function
    | Deferred { line; _ } | Unread_signal { line; _ } | Unread_structure { line; _ } -> line

  (** The repository's [trap] commands read, by distinct line, for the floor. *)
  let trap_sites = ref 0

  type reading = {
    findings : finding list ref;
    trap_lines : int Hash_set.t;
    definitions : (string * C.compound) list;  (** Every definition, a redefined name's each. *)
    inlining : string list;  (** The functions whose call is being read, innermost first. *)
  }

  (* Redirections after the command name are no arguments. *)
  let rec unredirected = function
    | word :: rest -> (
        match L.redirection_prefix word with
        | Some true -> unredirected rest
        | Some false -> unredirected (List.drop rest 1)
        | None -> word :: unredirected rest)
    | [] -> []

  (** The states a shell may be in at a point of the file, one per distinct path. Past [max_paths]
      they collapse into their {!join}, which can only add findings. *)
  let max_paths = 32

  let paths states =
    let states =
      List.dedup_and_sort states ~compare:(fun a b ->
          Poly.compare (a.exit_at, Map.to_alist a.originals) (b.exit_at, Map.to_alist b.originals))
    in
    if List.length states > max_paths then [ List.reduce_exn states ~f:join ] else states

  let rec branch r states (b : C.branch) =
    List.fold b.statements ~init:states ~f:(fun states (statement : C.statement) ->
        (* A background job is one shell for its whole list; within it, as anywhere, a pipeline
           element is a shell of its own. *)
        let job_entry = if statement.async then List.map states ~f:subshell else states in
        let piped index =
          (index > 0 && C.is_pipe (List.nth_exn statement.connectors (index - 1)))
          || index < List.length statement.connectors
             && C.is_pipe (List.nth_exn statement.connectors index)
        in
        let job_exit =
          List.foldi statement.operands ~init:job_entry
            ~f:(fun index states (operand : C.operand) ->
              let apart = piped index in
              let entry = if apart then List.map states ~f:subshell else states in
              let exits =
                match operand.compound with
                | None -> command r entry ~line:statement.line operand.text
                | Some compound -> compound_ r entry compound
              in
              (* After [&&] or [||] an operand may not run. *)
              let conditional =
                index > 0
                &&
                match List.nth_exn statement.connectors (index - 1) with
                | C.And | C.Or -> true
                | C.Pipe -> false
              in
              if apart then states else if conditional then paths (states @ exits) else exits)
        in
        if statement.async then states else job_exit)

  and sequence r states branches = List.fold branches ~init:states ~f:(branch r)

  and compound_ r states (c : C.compound) =
    match c.kind with
    | C.Group `Brace -> sequence r states c.branches
    | C.Group `Paren ->
        ignore (sequence r (List.map states ~f:subshell) c.branches : shell list);
        states
    | C.Function _ ->
        (* A definition runs nothing: its body is read here, from a fresh shell, for its own order,
           and at each call in the caller's shell. *)
        ignore (sequence r [ fresh ] c.branches : shell list);
        states
    | C.If ->
        (* Each condition runs after the ones before it, each body after its condition; with no
           [else], the states after the last condition are ways out too. *)
        let rec go states exits = function
          | (cond : C.branch) :: body :: rest when cond.condition ->
              let states = branch r states cond in
              go states (branch r states body @ exits) rest
          | [ last ] when not last.C.condition -> branch r states last @ exits
          | [] -> states @ exits
          | b :: rest -> go (branch r states b) exits rest
        in
        paths (go states [] c.branches)
    | C.Loop ->
        (* Read twice, the second time after the first, so a trap early in the body meets an EXIT
           trap set late in it; the loop may also run zero times. *)
        let once = sequence r states c.branches in
        let twice = sequence r once c.branches in
        paths (states @ once @ twice)
    | C.Case ->
        (* An arm ending in [;&] or [;;&] (its successor's [fallthrough]) may reach any later arm:
           [;;&] skips the arms whose patterns fail on its way to the next match. *)
        let arms = Array.of_list c.branches in
        let ends_falling index = index + 1 < Array.length arms && arms.(index + 1).C.fallthrough in
        let _, exits =
          Array.foldi arms ~init:([], []) ~f:(fun index (carried, exits) arm ->
              let exit = branch r (paths (states @ carried)) arm in
              ((if ends_falling index then carried @ exit else carried), exit @ exits))
        in
        paths (states @ exits)

  and command r states ~line text = paths (List.concat_map states ~f:(command_one r ~line text))

  (** What simple command [text] does to [shell]: the states it may leave. *)
  and command_one r ~line text shell =
    let shell = ref [ shell ] in
    let one () = List.hd_exn !shell in
    let record ?(action = true) name =
      let s = one () in
      if String.equal name "EXIT" then (
        if Option.is_none s.exit_at then
          shell := [ { s with exit_at = Some (line, "the EXIT trap") } ])
      else if List.mem terminating name ~equal:String.equal then (
        let s =
          if Map.mem s.originals name then s
          else
            {
              s with
              originals =
                Map.set s.originals ~key:name
                  ~data:(if Option.is_some s.exit_at then Deferring else Default);
            }
        in
        shell := [ s ];
        match (action, Map.find s.originals name, s.exit_at) with
        | true, Some Deferring, Some (exit_line, exit_by) ->
            r.findings := Deferred { line; signal = name; exit_line; exit_by } :: !(r.findings)
        | _ -> ())
    in
    (match List.map (unredirected (C.command_argv text)) ~f:L.literal_shell_word with
    | name :: _
      when List.Assoc.mem r.definitions name ~equal:String.equal
           && not (List.mem r.inlining name ~equal:String.equal) ->
        (* A redefined name may run any of its bodies: each is a path. *)
        let r' = { r with inlining = name :: r.inlining } in
        let entry = !shell in
        shell :=
          List.concat_map r.definitions ~f:(fun (defined, (body : C.compound)) ->
              if not (String.equal defined name) then []
              else
                match body.kind with
                | C.Function `Paren ->
                    ignore (sequence r' (List.map entry ~f:subshell) body.branches : shell list);
                    entry
                | _ -> sequence r' entry body.branches)
    | "harness_scratch" :: _ ->
        List.iter [ "INT"; "TERM" ] ~f:(fun name -> record name);
        let s = one () in
        if Option.is_none s.exit_at then
          shell := [ { s with exit_at = Some (line, "the EXIT trap `harness_scratch` sets") } ]
    | "trap" :: args -> (
        Hash_set.add r.trap_lines line;
        let args = match args with "--" :: rest -> rest | args -> args in
        let signals words =
          List.filter_map words ~f:(fun word ->
              match signal word with
              | Some name -> Some name
              | None ->
                  r.findings := Unread_signal { line; word } :: !(r.findings);
                  None)
        in
        match args with
        | [] | ("-p" | "-l" | "-lp" | "-pl") :: _ -> ()
        | "-" :: words -> ignore (signals words : string list)
        | [ word ] -> ignore (signals [ word ] : string list)
        | first :: words when (not (String.is_empty first)) && String.for_all first ~f:Char.is_digit
          ->
            ignore (signals (first :: words) : string list)
        | action :: words ->
            List.iter (signals words) ~f:(fun name ->
                record ~action:(not (String.is_empty action)) name))
    | _ -> ());
    !shell

  let findings (context : C.t) =
    let r =
      {
        findings = ref [];
        trap_lines = Hash_set.create (module Int);
        definitions = C.definitions context.top;
        inlining = [];
      }
    in
    ignore (branch r [ fresh ] context.top : shell list);
    trap_sites := !trap_sites + Hash_set.length r.trap_lines;
    let unread =
      if Hash_set.is_empty r.trap_lines then []
      else
        List.map context.structure_refusals ~f:(fun (line, reason) ->
            Unread_structure { line; reason = reason.Refusals.message })
    in
    (* One finding per line and signal, whichever path's EXIT trap it names. *)
    let key = function
      | Deferred { line; signal; _ } -> (line, 0, signal)
      | Unread_signal { line; word } -> (line, 1, word)
      | Unread_structure { line; reason } -> (line, 2, reason)
    in
    List.stable_sort
      (unread @ List.rev !(r.findings))
      ~compare:(fun a b -> Poly.compare (key a) (key b))
    |> List.remove_consecutive_duplicates ~equal:(fun a b -> Poly.equal (key a) (key b))

  let message ~rel = function
    | Deferred { line; signal; exit_line; exit_by } ->
        Printf.sprintf
          "%s:%d: `trap` on %s after %s at line %d: a subshell of this shell defers %s instead of \
           dying on delivery; trap it before the EXIT trap (gh-ocannl-2332)"
          rel line signal exit_by exit_line signal
    | Unread_signal { line; word } ->
        Printf.sprintf
          "%s:%d: `trap` names `%s`, which the trap-order check cannot read as a signal; spell it \
           as a literal signal name"
          rel line word
    | Unread_structure { line; reason } ->
        Printf.sprintf
          "%s:%d: the trap order of this script is unread: its shells could not be told apart (%s)"
          rel line reason

  let report ~fail ~rel context = List.iter (findings context) ~f:(fun f -> fail (message ~rel f))

  (** Synthetic texts and the lines the check must flag, each with its nearest unflagged neighbour.
  *)
  let cases =
    [
      ("EXIT then TERM", "trap : EXIT\ntrap 'exit 143' TERM\n", [ 2 ]);
      ("TERM then EXIT", "trap 'exit 143' TERM\ntrap : EXIT\n", []);
      ( "EXIT then HUP USR1 PIPE ALRM",
        "trap : EXIT\ntrap 'exit 1' HUP USR1 PIPE ALRM\n",
        [ 2; 2; 2; 2 ] );
      ("EXIT then QUIT, which bash does not defer", "trap : EXIT\ntrap 'exit 1' QUIT\n", []);
      ("one command, EXIT first", "trap 'exit 1' EXIT TERM\n", [ 1 ]);
      ("one command, TERM first", "trap 'exit 1' TERM EXIT\n", []);
      ("numbered and prefixed", "trap : 0\ntrap 'exit 1' 15 SIGHUP sigusr1\n", [ 2; 2; 2 ]);
      ("ignored after EXIT", "trap : EXIT\ntrap '' TERM\n", []);
      ("ignored after EXIT, then trapped", "trap : EXIT\ntrap '' TERM\ntrap 'exit 1' TERM\n", [ 3 ]);
      ("ignored before EXIT, then trapped", "trap '' TERM\ntrap : EXIT\ntrap 'exit 1' TERM\n", []);
      ( "pinned by an ignore and a reset before EXIT",
        "trap '' TERM\ntrap - TERM\ntrap : EXIT\ntrap 'exit 1' TERM\n",
        [] );
      ("reset after EXIT, then trapped", "trap : EXIT\ntrap - TERM\ntrap 'exit 1' TERM\n", [ 3 ]);
      ( "trapped, reset, re-trapped after EXIT",
        "trap 'exit 1' TERM\ntrap : EXIT\ntrap - TERM\ntrap 'exit 2' TERM\n",
        [] );
      ("after harness_scratch, a new signal", "harness_scratch t\ntrap 'exit 129' HUP\n", [ 2 ]);
      ("after harness_scratch, TERM again", "harness_scratch t\ntrap 'exit 1' TERM INT\n", []);
      ( "in a subshell setting its own EXIT trap first",
        "( trap : EXIT; trap 'exit 1' TERM )\n",
        [ 1 ] );
      ("in a subshell after the parent's EXIT trap", "trap : EXIT\n( trap 'exit 1' TERM )\n", [ 2 ]);
      ( "in a subshell after the parent's EXIT trap and TERM trap",
        "trap 'exit 1' TERM\ntrap : EXIT\n( trap : EXIT; trap 'exit 2' TERM )\n",
        [] );
      ("in a background job after EXIT", "trap : EXIT\n{ trap 'exit 1' TERM; } &\n", [ 2 ]);
      ("in a pipeline after EXIT", "trap : EXIT\ntrap 'exit 1' TERM | cat\n", [ 2 ]);
      ( "in an uncalled function body after EXIT",
        "trap : EXIT\nf() {\n  trap 'exit 1' TERM\n}\n",
        [] );
      ( "in a function body setting its own EXIT trap first",
        "f() {\n  trap : EXIT\n  trap 'exit 1' TERM\n}\n",
        [ 3 ] );
      ( "in a function called only in a subshell after EXIT",
        "trap : EXIT\nf() {\n  trap 'exit 1' TERM\n}\n( f )\n",
        [ 3 ] );
      ( "after a redefined function's later body sets the EXIT trap",
        "setup() { :; }\nsetup() {\n  trap : EXIT\n}\nsetup\ntrap 'exit 1' TERM\n",
        [ 6 ] );
      ( "in a background && list after its EXIT trap",
        "trap : EXIT && trap 'exit 1' TERM &\nwait\n",
        [ 1 ] );
      ( "in a case arm a ;;& reaches past another",
        "case a in\n  a) trap : EXIT ;;&\n  b) : ;;\n  a) trap 'exit 1' TERM ;;\nesac\n",
        [ 4 ] );
      ("in a function called after EXIT", "f() {\n  trap 'exit 1' TERM\n}\ntrap : EXIT\nf\n", [ 2 ]);
      ("in a function called before EXIT", "f() {\n  trap 'exit 1' TERM\n}\nf\ntrap : EXIT\n", []);
      ( "after a function that sets the EXIT trap",
        "setup() {\n  trap : EXIT\n}\nsetup\ntrap 'exit 1' TERM\n",
        [ 5 ] );
      ( "in case arms apart",
        "case $1 in\n  a) trap : EXIT ;;\n  b) trap 'exit 1' TERM ;;\nesac\n",
        [] );
      ( "after a case arm's EXIT trap",
        "case $1 in\n  a) trap : EXIT ;;\nesac\ntrap 'exit 1' TERM\n",
        [ 4 ] );
      ( "after a branch that pins TERM before its EXIT trap",
        "if [ -n \"$1\" ]; then\n\
        \  trap '' TERM\n\
        \  trap - TERM\n\
        \  trap : EXIT\n\
         fi\n\
         trap 'exit 1' TERM\n",
        [] );
      ( "in if branches apart",
        "if [ -n \"$1\" ]; then\n  trap : EXIT\nelse\n  trap 'exit 1' TERM\nfi\n",
        [] );
      ( "in a later iteration, after an EXIT trap later in the body",
        "for i in 1 2; do\n  [ \"$i\" = 2 ] && trap 'exit 1' TERM\n  trap : EXIT\ndone\n",
        [ 2 ] );
      ( "in every iteration, before the body's EXIT trap",
        "for i in 1 2; do\n  trap 'exit 1' TERM\n  trap : EXIT\ndone\n",
        [] );
      ("in a subshell function body after EXIT", "trap : EXIT\nf() (\n  trap 'exit 1' TERM\n)\n", []);
      ("in a branch after EXIT", "if true; then trap : EXIT; fi\ntrap 'exit 1' TERM\n", [ 2 ]);
      ("behind a redirection and --", "trap : EXIT\ntrap -- 'exit 1' TERM 2>/dev/null\n", [ 2 ]);
      ("in a comment", "trap : EXIT\n# trap 'exit 1' TERM\n", []);
      ("in a heredoc body", "trap : EXIT\ncat <<'X'\ntrap 'exit 1' TERM\nX\n", []);
      ("in a command substitution", "trap : EXIT\nx=$(trap 'exit 1' TERM; jobs)\n", []);
      ("listed traps", "trap : EXIT\ntrap -p TERM\ntrap\n", []);
    ]

  (** The probe a row's [@@] stands for: a subshell of the shell there sends [SIGNAL] to itself and
      then to a witness, in one [kill] builtin. At the signal's default the subshell dies inside its
      first [kill(2)] and the witness is spared; deferred, bash finishes the builtin first and the
      witness records the signal. The subshell sets no trap of its own (bash 5.3 re-arms its
      deferring handler for one that does). *)
  let probe signal =
    Printf.sprintf
      "w=$(mktemp -d \"${TMPDIR:-/tmp}/ocannl_trap_order.XXXXXX\") || exit 9\n\
       perl -e '$SIG{%s} = sub { open my $f, \">\", $ARGV[0]; close $f; exit 0 }; open my $r, \
       \">\", $ARGV[1]; close $r; select(undef, undef, undef, 0.05) while 1' \"$w/got\" \
       \"$w/ready\" &\n\
       p=$!\n\
       i=0\n\
       while [ ! -e \"$w/ready\" ] && [ \"$i\" -lt 200 ]; do sleep 0.05; i=$((i + 1)); done\n\
       ( kill -%s \"$(exec sh -c 'echo \"$PPID\"')\" \"$p\" ) 2>/dev/null\n\
       i=0\n\
       while [ ! -e \"$w/got\" ] && [ \"$i\" -lt 20 ]; do sleep 0.05; i=$((i + 1)); done\n\
       kill -KILL \"$p\" 2>/dev/null\n\
       wait \"$p\" 2>/dev/null\n\
       if [ ! -e \"$w/ready\" ]; then echo unready; elif [ -e \"$w/got\" ]; then echo deferred; \
       else echo default; fi\n\
       rm -rf \"$w\"\n"
      signal signal

  (** Rows run under the host's bash: the text, with [@@] where the probe goes, the signal it sends,
      and whether bash must defer it there. The check must flag the row exactly where bash defers.
  *)
  let rows =
    [
      ("EXIT then TERM", "trap : EXIT\ntrap 'exit 143' TERM\n@@", "TERM", [ 2 ]);
      ("TERM then EXIT", "trap 'exit 143' TERM\ntrap : EXIT\n@@", "TERM", []);
      ("EXIT alone", "trap : EXIT\n@@", "TERM", []);
      ("EXIT then HUP", "trap : EXIT\ntrap 'exit 129' HUP\n@@", "HUP", [ 2 ]);
      ("HUP then EXIT", "trap 'exit 129' HUP\ntrap : EXIT\n@@", "HUP", []);
      ("EXIT then USR1", "trap : EXIT\ntrap 'exit 1' USR1\n@@", "USR1", [ 2 ]);
      ("one command, EXIT first", "trap 'exit 1' EXIT TERM\n@@", "TERM", [ 1 ]);
      ("one command, TERM first", "trap 'exit 1' TERM EXIT\n@@", "TERM", []);
      ("numbered", "trap : 0\ntrap 'exit 1' 15\n@@", "TERM", [ 2 ]);
      ( "ignored after EXIT, then trapped",
        "trap : EXIT\ntrap '' TERM\ntrap 'exit 1' TERM\n@@",
        "TERM",
        [ 3 ] );
      ( "ignored before EXIT, then trapped",
        "trap '' TERM\ntrap : EXIT\ntrap 'exit 1' TERM\n@@",
        "TERM",
        [] );
      ( "pinned by an ignore and a reset before EXIT",
        "trap '' TERM\ntrap - TERM\ntrap : EXIT\ntrap 'exit 1' TERM\n@@",
        "TERM",
        [] );
      ( "trapped, reset, re-trapped after EXIT",
        "trap 'exit 1' TERM\ntrap : EXIT\ntrap - TERM\ntrap 'exit 2' TERM\n@@",
        "TERM",
        [] );
      ( "in a subshell setting its own EXIT trap first",
        "(\n  trap : EXIT\n  trap 'exit 1' TERM\n@@)\n",
        "TERM",
        [ 3 ] );
      ( "in a subshell after the parent's EXIT trap",
        "trap : EXIT\n(\n  trap 'exit 1' TERM\n@@)\n",
        "TERM",
        [ 3 ] );
      ( "in a subshell after the parent's TERM and EXIT traps",
        "trap 'exit 1' TERM\ntrap : EXIT\n(\n  trap : EXIT\n  trap 'exit 2' TERM\n@@)\n",
        "TERM",
        [] );
      ( "in a function body after EXIT",
        "trap : EXIT\nf() {\n  trap 'exit 1' TERM\n}\nf\n@@",
        "TERM",
        [ 3 ] );
      ( "in a branch after EXIT",
        "if true; then trap : EXIT; fi\ntrap 'exit 1' TERM\n@@",
        "TERM",
        [ 2 ] );
      ( "in a function called after EXIT",
        "f() {\n  trap 'exit 1' TERM\n}\ntrap : EXIT\nf\n@@",
        "TERM",
        [ 2 ] );
      ( "in a later iteration, after an EXIT trap later in the body",
        "for i in 1 2; do\n  [ \"$i\" = 2 ] && trap 'exit 1' TERM\n  trap : EXIT\ndone\n@@",
        "TERM",
        [ 2 ] );
      ( "in every iteration, before the body's EXIT trap",
        "for i in 1 2; do\n  trap 'exit 1' TERM\n  trap : EXIT\ndone\n@@",
        "TERM",
        [] );
      ("in a comment", "trap : EXIT\n# trap 'exit 1' TERM\n@@", "TERM", []);
      ( "in a heredoc body",
        "trap : EXIT\ncat >/dev/null <<'X'\ntrap 'exit 1' TERM\nX\n@@",
        "TERM",
        [] );
    ]

  (** Rows whose bash half differs between versions, with what each does: the check flags them, and
      either reading of bash holds. *)
  let version_dependent =
    [
      ( "in a subshell after the parent's EXIT trap",
        "bash 3.2 lets the subshell die on delivery, bash 5.3 defers the signal" );
    ]

  (** Runs [texts] under [bash] at once, each with stdin and stderr on /dev/null, and returns each
      one's standard output. *)
  let run_all bash texts =
    let devnull = "/dev/null" in
    let started =
      List.map texts ~f:(fun text ->
          let script = Stdlib.Filename.temp_file "ocannl_trap_order" ".sh" in
          let output = Stdlib.Filename.temp_file "ocannl_trap_order" ".out" in
          Out_channel.write_all script ~data:text;
          let out = Unix.openfile output [ Unix.O_WRONLY; Unix.O_TRUNC ] 0o600 in
          let inp = Unix.openfile devnull [ Unix.O_RDONLY ] 0o400 in
          let err = Unix.openfile devnull [ Unix.O_WRONLY ] 0o200 in
          let pid =
            Exn.protect
              ~finally:(fun () -> List.iter [ out; inp; err ] ~f:Unix.close)
              ~f:(fun () ->
                Unix.create_process_env bash [| bash; script |] (force isolated_environment) inp out
                  err)
          in
          (pid, script, output))
    in
    List.map started ~f:(fun (pid, script, output) ->
        ignore (Unix.waitpid [] pid : int * Unix.process_status);
        let said = String.strip (In_channel.read_all output) in
        List.iter [ script; output ] ~f:(fun path -> try Stdlib.Sys.remove path with _ -> ());
        said)

  let controls () =
    List.iter cases ~f:(fun (name, text, expected) ->
        let actual = List.map (findings (C.read text)) ~f:line_of in
        if not (List.equal Int.equal actual expected) then
          eprintf "trap-order case %s: expected lines %s, found %s\n" name
            (String.concat ~sep:"," (List.map expected ~f:Int.to_string))
            (String.concat ~sep:"," (List.map actual ~f:Int.to_string));
        Verdict.pf "trap-order fixture %s is classified as specified" name
          (List.equal Int.equal actual expected));
    (* Each refusal, reached from a fixture and observed under its own format. *)
    let refuses text ~expected ~format =
      let messages = ref [] in
      report ~fail:(fun message -> messages := message :: !messages) ~rel:"fixture.sh" (C.read text);
      let refused = List.mem !messages expected ~equal:String.equal in
      if refused then
        Test_scan.Refusal_control_manifest.observe_failure
          ~source:"test/operations/shell_scripts_parse.ml" ~format;
      refused
    in
    Verdict.p "a TERM trap after an EXIT trap reaches the trap-order refusal"
      (refuses "trap : EXIT\ntrap 'exit 143' TERM\n"
         ~expected:
           "fixture.sh:2: `trap` on TERM after the EXIT trap at line 1: a subshell of this shell \
            defers TERM instead of dying on delivery; trap it before the EXIT trap \
            (gh-ocannl-2332)"
         ~format:
           "%s:%d: `trap` on %s after %s at line %d: a subshell of this shell defers %s instead of \
            dying on delivery; trap it before the EXIT trap (gh-ocannl-2332)");
    Verdict.p "a trap on an expanded signal reaches the unread-signal refusal"
      (refuses "trap 'exit 1' \"$sig\"\n"
         ~expected:
           "fixture.sh:1: `trap` names `$sig`, which the trap-order check cannot read as a signal; \
            spell it as a literal signal name"
         ~format:
           "%s:%d: `trap` names `%s`, which the trap-order check cannot read as a signal; spell it \
            as a literal signal name");
    Verdict.p "a trap in a script whose structure is lost reaches the unread-structure refusal"
      (refuses "trap 'exit 1' TERM\n}\n"
         ~expected:
           "fixture.sh:2: the trap order of this script is unread: its shells could not be told \
            apart (`}` does not close or continue the innermost open construct (the top level))"
         ~format:
           "%s:%d: the trap order of this script is unread: its shells could not be told apart (%s)");
    Verdict.p_empty "a script whose structure is lost but that holds no trap is not refused here"
      ~over:[ "echo x\n}\n" ]
      (findings (C.read "echo x\n}\n"));
    (* The rows, against the host's bash: resolved, and refused when absent, as a script's checker
       is. MSYS emulates fork and signals, so Windows reads only the fixtures above. *)
    let rel = "trap-order execution controls" in
    let measurable = not Stdlib.Sys.win32 in
    let bash =
      if measurable then resolve ~rel (Shebang.Via_env { env_path = ""; command = "bash" })
      else Error ""
    in
    let observed =
      match bash with
      | Ok bash ->
          (* A caller under nohup or a detached slot hands its ignored HUP down, and a signal
             ignored at entry cannot be trapped: the rows run with their signals at the default. *)
          let row_signals = [ Stdlib.Sys.sighup; Stdlib.Sys.sigterm; Stdlib.Sys.sigusr1 ] in
          let previous =
            List.map row_signals ~f:(fun signal ->
                (signal, Stdlib.Sys.signal signal Stdlib.Sys.Signal_default))
          in
          let said =
            Exn.protect
              ~finally:(fun () ->
                List.iter previous ~f:(fun (signal, behavior) ->
                    Stdlib.Sys.set_signal signal behavior))
              ~f:(fun () ->
                run_all bash
                  (List.map rows ~f:(fun (_, template, signal, _) ->
                       String.substr_replace_all template ~pattern:"@@" ~with_:(probe signal))))
          in
          List.map said ~f:Option.some
      | Error reason ->
          if measurable then Verdict.fail (Printf.sprintf "%s: %s" rel reason);
          List.map rows ~f:(fun _ -> None)
    in
    List.iter2_exn rows observed ~f:(fun (name, template, _, lines) said ->
        let text = String.substr_replace_all template ~pattern:"@@" ~with_:":\n" in
        let flagged =
          List.filter_map
            (findings (C.read text))
            ~f:(function
              | Deferred { line; _ } -> Some line | Unread_signal _ | Unread_structure _ -> None)
        in
        let deferred = not (List.is_empty lines) in
        let either = List.Assoc.find version_dependent name ~equal:String.equal in
        let expected =
          match either with
          | Some _ -> "deferred or default"
          | None -> if deferred then "deferred" else "default"
        in
        let bash_holds said =
          match either with
          | Some _ -> List.mem [ "deferred"; "default" ] said ~equal:String.equal
          | None -> String.equal said expected
        in
        let holds =
          List.equal Int.equal flagged lines && Option.value_map said ~default:false ~f:bash_holds
        in
        if measurable && not holds then
          eprintf "trap-order execution control %s: flagged lines %s, bash said %s (want %s)\n" name
            (String.concat ~sep:"," (List.map flagged ~f:Int.to_string))
            (Option.value said ~default:"nothing")
            expected;
        Verdict.gated ~aggregation:`Environment ~when_:measurable
          ~on:"Windows, whose bash emulates fork and signals"
          (Printf.sprintf "trap-order execution control %s: %s, and flagged %s" name
             (match either with
             | Some versions -> versions
             | None ->
                 if deferred then "bash defers the signal in a subshell"
                 else "a subshell dies on delivery")
             (if deferred then "there" else "nowhere"))
          holds)
end

module Harness_contract = struct
  (* test-run.sh and test-harnesses.sh are production entrypoints, not fixture harnesses, and
     test-test-run.sh is the command that runs the members of test-run.sh's harness, with no leg of
     its own (gh-ocannl-2002), as test-affected-tests.sh and test-merge-build-check.sh are for their
     harnesses. The merge harness common file supplies setup and each member calls [finish].
     Standalone harnesses outside the filename convention declare their lifecycle explicitly; Dune
     actions use the function-only API. *)
  let nonmembers =
    [
      "tools/test-run.sh";
      "tools/test-harnesses.sh";
      "tools/test-test-run.sh";
      "tools/test-affected-tests.sh";
      "tools/test-merge-build-check.sh";
      "tools/test-merge-build-check-common.sh";
    ]

  let member path text =
    String.is_suffix path ~suffix:".sh"
    && (not (List.mem nonmembers path ~equal:String.equal))
    && (String.is_prefix path ~prefix:"tools/test-"
       || String.is_prefix path ~prefix:"scripts/test-"
       || String.is_substring text ~substring:"# ocannl-harness: standalone\n")

  let reserved_functions = [ "report()"; "skip()"; "finish()"; "mutant()"; "expect_rejected()" ]

  type violation =
    | Empty
    | Missing_support_source
    | Missing_harness_args
    | Missing_harness_scratch
    | Missing_finish
    | Redefines of string

  let equal_outcome = Result.equal Unit.equal Poly.equal

  let describe_violation = function
    | Empty -> "empty script"
    | Missing_support_source -> "does not source harness-support.sh"
    | Missing_harness_args -> "missing harness_args \"$@\""
    | Missing_harness_scratch -> "missing harness_scratch"
    | Missing_finish -> "missing finish"
    | Redefines name -> "redefines " ^ name

  (* Line-oriented check over stripped lines of the script and its sourced siblings
     (gh-ocannl-2887): checks the six contract rules in fixed order -- non-empty, sources
     [harness-support.sh], [harness_args "$@"], [harness_scratch ], [finish], and no redefinition of
     the five reserved helpers in the three compacted spellings -- and returns the first failing
     rule. Does not parse shell syntax, heredocs or comments beyond leading-line prefixes. *)
  let compliant text =
    let lines = String.split_lines text |> List.map ~f:String.strip in
    let source =
      List.exists lines ~f:(fun line ->
          (String.is_prefix line ~prefix:". " || String.is_prefix line ~prefix:"source ")
          && String.is_substring line ~substring:"harness-support.sh")
    in
    let redefined () =
      List.find_map lines ~f:(fun line ->
          let compact = String.filter line ~f:(Fn.non Char.is_whitespace) in
          List.find reserved_functions ~f:(fun name ->
              String.is_prefix compact ~prefix:name
              || String.is_prefix compact ~prefix:("function" ^ name)
              || String.is_prefix compact ~prefix:("function" ^ String.drop_suffix name 2 ^ "{")))
    in
    if List.is_empty lines then Error Empty
    else if not source then Error Missing_support_source
    else if not (List.mem lines "harness_args \"$@\"" ~equal:String.equal) then
      Error Missing_harness_args
    else if
      not (List.exists lines ~f:(fun line -> String.is_prefix line ~prefix:"harness_scratch "))
    then Error Missing_harness_scratch
    else if not (List.mem lines "finish" ~equal:String.equal) then Error Missing_finish
    else match redefined () with Some name -> Error (Redefines name) | None -> Ok ()

  (* The scripts a text sources, by file name, the shared support aside: it defines the very
     functions a harness may not redefine. *)
  let sourced_scripts text =
    String.split_lines text |> List.map ~f:String.strip
    |> List.filter_map ~f:(fun line ->
        if String.is_prefix line ~prefix:". " || String.is_prefix line ~prefix:"source " then
          let name =
            String.split_on_chars line ~on:[ '/'; ' '; '"'; '\'' ]
            |> List.filter ~f:(Fn.non String.is_empty)
            |> List.last |> Option.value ~default:""
          in
          Option.some_if
            (String.is_suffix name ~suffix:".sh" && not (String.equal name "harness-support.sh"))
            name
        else None)

  (* A harness split into members takes its lifecycle from the one file they all source
     (gh-ocannl-2002: tools/test-test-run-NAME.sh over tools/test-test-run-common.sh), so the text
     judged is the script's with that of each script beside it that it sources, to a fixpoint:
     [sibling] reads one by its file name, [None] where the directory holds none. A redefinition in
     any of them is still refused. *)
  let with_sourced ~sibling text =
    let rec go seen text =
      List.fold (sourced_scripts text) ~init:(seen, text) ~f:(fun (seen, acc) name ->
          if Set.mem seen name then (seen, acc)
          else
            match sibling name with
            | None -> (seen, acc)
            | Some sourced ->
                let seen, sourced = go (Set.add seen name) sourced in
                (seen, acc ^ "\n" ^ sourced))
    in
    snd (go (Set.empty (module String)) text)

  let controls () =
    let correct =
      ". \"$HERE/harness-support.sh\"\nharness_args \"$@\"\nharness_scratch example\nfinish\n"
    in
    let member_text = ". \"$HERE/common.sh\"\nleg\nclose\n" in
    let sibling ~common name = Option.some_if (String.equal name "common.sh") common in
    Verdict.p "a member takes its lifecycle from the file it sources"
      (equal_outcome (compliant member_text) (Error Missing_support_source)
      && equal_outcome
           (compliant (with_sourced ~sibling:(sibling ~common:correct) member_text))
           (Ok ()));
    Verdict.p "a member whose sourced file holds no lifecycle, or redefines it, does not comply"
      (equal_outcome
         (compliant (with_sourced ~sibling:(sibling ~common:"helper() { :; }\n") member_text))
         (Error Missing_support_source)
      && equal_outcome
           (compliant
              (with_sourced ~sibling:(sibling ~common:(correct ^ "report() { :; }\n")) member_text))
           (Error (Redefines "report()"))
      && equal_outcome
           (compliant (with_sourced ~sibling:(fun _ -> None) member_text))
           (Error Missing_support_source));
    Verdict.p "the command running the members is outside the harness family"
      (not (member "tools/test-test-run.sh" ""));
    let correct_outcome = compliant correct in
    Verdict.p "shared harness source and lifecycle are accepted"
      (equal_outcome correct_outcome (Ok ()));
    Verdict.p "new hand-run harnesses are discovered"
      (member "scripts/test-new.sh" ""
      && member "test/operations/new.sh" "# ocannl-harness: standalone\n"
      && not (member "test/operations/action.sh" ""));
    Verdict.p "production test-run is outside the harness family"
      ((not (member "tools/test-run.sh" "# ocannl-harness: standalone\n"))
      && (not (member "tools/test-harnesses.sh" ""))
      && member "tools/test-test-harnesses.sh" "");
    List.iter reserved_functions ~f:(fun name ->
        List.iter
          [
            name ^ " { :; }";
            String.drop_suffix name 2 ^ " () { :; }";
            "function " ^ name ^ " { :; }";
            "function " ^ String.drop_suffix name 2 ^ " { :; }";
          ]
          ~f:(fun definition ->
            let outcome = compliant (correct ^ definition ^ "\n") in
            Verdict.pf "duplicate harness %s is refused" name
              (match outcome with
              | Error (Redefines found as violation) ->
                  String.equal found name
                  && String.equal (describe_violation violation) ("redefines " ^ name)
              | Ok () | Error _ -> false)));
    Verdict.p "a comment mentioning support cannot satisfy sourcing"
      (equal_outcome
         (compliant "# harness-support.sh\nharness_args \"$@\"\nharness_scratch example\nfinish\n")
         (Error Missing_support_source));
    List.iter
      [
        ("empty script", "", Empty, "empty script");
        ( "missing harness-support.sh source",
          "harness_args \"$@\"\nharness_scratch example\nfinish\n",
          Missing_support_source,
          "does not source harness-support.sh" );
        ( "missing harness_args",
          ". \"$HERE/harness-support.sh\"\nharness_scratch example\nfinish\n",
          Missing_harness_args,
          "missing harness_args \"$@\"" );
        ( "missing harness_scratch",
          ". \"$HERE/harness-support.sh\"\nharness_args \"$@\"\nfinish\n",
          Missing_harness_scratch,
          "missing harness_scratch" );
        ( "missing finish",
          ". \"$HERE/harness-support.sh\"\nharness_args \"$@\"\nharness_scratch example\n",
          Missing_finish,
          "missing finish" );
        ( "redefined reserved function",
          correct ^ "mutant() { :; }\n",
          Redefines "mutant()",
          "redefines mutant()" );
      ]
      ~f:(fun (case_name, text, expected, expected_description) ->
        let outcome = compliant text in
        let ok =
          match outcome with
          | Error violation ->
              Poly.equal violation expected
              && String.equal (describe_violation violation) expected_description
          | Ok () -> false
        in
        if not ok then
          eprintf "harness-contract control %s: got %s\n" case_name
            (match outcome with
            | Ok () -> "Ok ()"
            | Error violation -> describe_violation violation);
        Verdict.pf "harness-contract control (%s) reports `%s`" case_name expected_description ok)
end

(** Static real-Dune leg discovery reads literal runner calls and the successful branch of a literal
    [if harness_leg] gate. It follows named functions and sourced sibling scripts only.
    Substitutions are read in their enclosing operand's scope. Quoted heredocs are data. Backticks
    naming the probe are refused, and computed commands and [eval] are outside the reader. *)
module Real_dune_legs = struct
  module C = Shell_context
  module L = Shell_lexer

  let probe = "harness_real_dune"
  let source = "test/operations/shell_scripts_parse.ml"

  type owner = Top | Function of string | Leg of string
  type site = { path : string; line : int }
  type call = { owner : owner; name : string; site : site }

  let diagnostic (site, message) =
    Refusals.fail "%s:%d: real-Dune discovery: %s" site.path site.line message

  type script = {
    calls : call list;
    registrations : (string * string) list;
    sources : string list;
    issues : (site * string) list;
    uncertain_gates : site list;
    incomplete : (site * string) list;
    mentions_probe : bool;
  }

  let command text =
    let rec unwrap = function
      | "command" :: ("-v" | "-V") :: _ -> None
      | "command" :: "-p" :: args -> unwrap args
      | ("command" | "builtin" | "exec") :: "--" :: args | ("command" | "builtin" | "exec") :: args
        ->
          unwrap args
      | word :: args -> Option.map (L.static_shell_word word) ~f:(fun name -> (name, args))
      | [] -> None
    in
    unwrap (C.command_argv ~split_redirections:true text)

  let label word =
    Option.filter (L.static_shell_word word) ~f:(fun name ->
        not
          (String.is_empty name
          || String.exists name ~f:(List.mem [ '\t'; '\r'; '\n' ] ~equal:Char.equal)))

  let sibling_script word =
    let name = Stdlib.Filename.basename (L.literal_shell_word word) in
    Option.some_if
      (String.is_suffix name ~suffix:".sh"
      && (not (String.equal name "harness-support.sh"))
      && String.for_all name ~f:(fun c ->
          Char.is_alphanum c || List.mem [ '_'; '-'; '.' ] c ~equal:Char.equal))
      name

  let collect ~path text =
    let calls = ref []
    and registrations = ref []
    and sources = ref []
    and issues = ref []
    and uncertain_gates = ref []
    and incomplete = ref [] in
    let parse ~first text =
      let top, lexical, structural = C.parse ~quoted_heredocs:true text in
      List.iter (lexical @ structural) ~f:(fun (line, (reason : Refusals.refusal)) ->
          incomplete := ({ path; line = first + line - 1 }, reason.message) :: !incomplete);
      top
    in
    let rec branch ~first owner (node : C.branch) =
      List.iter node.statements ~f:(fun (stmt : C.statement) ->
          let site = { path; line = first + stmt.line - 1 } in
          List.iter stmt.operands ~f:(fun (operand : C.operand) ->
              List.iter operand.expansions ~f:(fun (line, body) -> expansion ~first owner line body);
              match operand.compound with
              | None -> Option.iter (command operand.text) ~f:(record owner site)
              | Some { kind = Function _; branches } ->
                  Option.iter (C.definition_name operand.text) ~f:(fun name ->
                      List.iter branches ~f:(branch ~first (Function name)))
              | Some { kind = If; branches } -> conditional ~first owner site branches
              | Some { branches; _ } -> List.iter branches ~f:(branch ~first owner)))
    and expansion ~first owner line = function
      | L.Substitution body ->
          let first = first + line - 1 in
          branch ~first owner (parse ~first body)
      | L.Backtick body ->
          if String.is_substring body ~substring:probe then
            issues :=
              ({ path; line = first + line - 1 }, "live backtick mentions harness_real_dune")
              :: !issues
      | L.Heredoc { quoted = false; body } ->
          List.iter (L.heredoc_expansions ~first:line body) ~f:(fun (line, body) ->
              expansion ~first owner line body)
      | L.Heredoc { quoted = true; _ } -> ()
    and record owner site (name, args) =
      calls := { owner; name; site } :: !calls;
      match (name, args) with
      | ("harness_leg_run" | "harness_leg_run_errexit"), name :: fn :: _ -> (
          match (label name, L.static_shell_word fn) with
          | Some name, Some fn -> registrations := (name, fn) :: !registrations
          | _ -> uncertain_gates := site :: !uncertain_gates)
      | ("harness_leg_run" | "harness_leg_run_errexit"), _ ->
          uncertain_gates := site :: !uncertain_gates
      | ("." | "source"), file :: _ ->
          Option.iter (sibling_script file) ~f:(fun p -> sources := p :: !sources)
      | _ -> ()
    and conditional ~first owner site = function
      | condition :: success :: rest when condition.C.condition ->
          let leg =
            match condition.C.statements with
            | [ { async = false; operands = [ { text; compound = None; _ } ]; _ } ] -> (
                match L.shell_words text with
                | [ "harness_leg"; word ] ->
                    let leg = label word in
                    if Option.is_none leg then uncertain_gates := site :: !uncertain_gates;
                    leg
                | _ -> None)
            | _ -> None
          in
          branch ~first owner condition;
          branch ~first (Option.value_map leg ~default:owner ~f:(fun name -> Leg name)) success;
          conditional ~first owner site rest
      | branches -> List.iter branches ~f:(branch ~first owner)
    in
    branch ~first:1 Top (parse ~first:1 text);
    {
      calls = List.rev !calls;
      registrations = List.rev !registrations;
      sources = List.rev !sources;
      issues = List.rev !issues;
      uncertain_gates = List.rev !uncertain_gates;
      incomplete = List.rev !incomplete;
      mentions_probe = String.is_substring text ~substring:probe;
    }

  let discover ~lookup path =
    let loaded = Hash_set.create (module String) in
    let rec load path =
      if Hash_set.mem loaded path then []
      else (
        Hash_set.add loaded path;
        match lookup path with
        | None -> []
        | Some text ->
            let script = collect ~path text in
            let beside name =
              Test_scan.Dune_stanza_scan.in_subdir (Stdlib.Filename.dirname path) name
            in
            script :: List.concat_map script.sources ~f:(fun name -> load (beside name)))
    in
    let scripts = load path in
    let calls = List.concat_map scripts ~f:(fun script -> script.calls) in
    let functions = Hashtbl.create (module String) in
    let inline_legs = Hashtbl.create (module String) in
    let top = ref [] in
    List.iter calls ~f:(fun call ->
        match call.owner with
        | Top -> top := call :: !top
        | Function name -> Hashtbl.add_multi functions ~key:name ~data:call
        | Leg name -> Hashtbl.add_multi inline_legs ~key:name ~data:call);
    let registered =
      List.concat_map scripts ~f:(fun script -> script.registrations)
      |> List.fold
           ~init:(Map.empty (module String))
           ~f:(fun map (leg, fn) -> Map.add_multi map ~key:leg ~data:fn)
    in
    let reaching initial =
      let seen = Hash_set.create (module String) in
      let rec walk acc calls =
        List.fold calls ~init:acc ~f:(fun acc call ->
            if String.equal call.name probe then call :: acc
            else if Hash_set.mem seen call.name then acc
            else (
              Hash_set.add seen call.name;
              walk acc (Hashtbl.find_multi functions call.name)))
      in
      walk [] initial
    in
    let used = Hash_set.Poly.create () in
    let gate_names = Set.of_list (module String) (Map.keys registered @ Hashtbl.keys inline_legs) in
    let legs =
      Set.to_list gate_names
      |> List.filter ~f:(fun leg ->
          let starters =
            Hashtbl.find_multi inline_legs leg
            @ List.concat_map (Map.find_multi registered leg) ~f:(Hashtbl.find_multi functions)
          in
          let reached = reaching starters in
          List.iter reached ~f:(Hash_set.add used);
          not (List.is_empty reached))
    in
    let issues = List.concat_map scripts ~f:(fun script -> script.issues) in
    let probe_calls = List.filter calls ~f:(fun call -> String.equal call.name probe) in
    let top_calls = reaching !top in
    let live = not (List.is_empty probe_calls && List.is_empty issues) in
    let issues =
      List.concat_map scripts ~f:(fun script ->
          (if live || script.mentions_probe then script.incomplete else [])
          @
          if live then
            List.map script.uncertain_gates ~f:(fun site -> (site, "non-literal harness leg gate"))
          else [])
      @ issues
    in
    let issues =
      List.filter_map probe_calls ~f:(fun call ->
          Option.some_if
            (not (Poly.equal call.owner Top || Hash_set.mem used call))
            (call.site, "call outside a recognised leg"))
      @ List.map top_calls ~f:(fun call -> (call.site, "call reachable outside a recognised leg"))
      @ issues
    in
    (legs, List.dedup_and_sort issues ~compare:Poly.compare)

  let controls () =
    let cases =
      [
        ( "redirection in a quoted substitution",
          "leg() { found=\"$(</dev/null harness_real_dune)\"; }\nharness_leg_run '1: probe' leg\n",
          [ "1: probe" ],
          [] );
        ( "attached redirection",
          "leg() { if harness_real_dune>/dev/null; then :; fi; }\n\
           harness_leg_run '1: attached' leg\n",
          [ "1: attached" ],
          [] );
        ( "literal elif gate",
          "if false; then :; elif harness_leg '1: elif'; then harness_real_dune; fi\n",
          [ "1: elif" ],
          [] );
        ( "substitution inside a parameter expansion",
          "leg() { found=\"${value:-$(harness_real_dune)}\"; }\nharness_leg_run '1: probe' leg\n",
          [ "1: probe" ],
          [] );
        ( "inline success branch",
          "if harness_leg '2: inline'; then harness_real_dune; else :; fi\n",
          [ "2: inline" ],
          [] );
        ( "inline else branch",
          "if harness_leg '2: inline'; then :; else harness_real_dune; fi\n",
          [],
          [ "call reachable outside a recognised leg" ] );
        ( "unquoted heredoc expansion",
          "leg() {\ncat <<END\n$(harness_real_dune)\nEND\n}\nharness_leg_run '3: hidden' leg\n",
          [ "3: hidden" ],
          [] );
        ( "quoted heredoc data",
          "leg() {\ncat <<'END'\n$(harness_real_dune)\nEND\n}\nharness_leg_run '3: hidden' leg\n",
          [],
          [] );
        ("comment mention", "# harness_real_dune\n:\n", [], []);
        ( "quoted string argument",
          "leg() { echo \"harness_real_dune\" >/dev/null; }\nharness_leg_run '1: data' leg\n",
          [],
          [] );
        ( "orphan function",
          "orphan() { harness_real_dune; }\n",
          [],
          [ "call outside a recognised leg" ] );
        ( "live backticks",
          "leg() { echo `harness_real_dune`; }\nharness_leg_run '4: backtick' leg\n",
          [],
          [ "live backtick mentions harness_real_dune" ] );
        ( "dynamic gate",
          "leg() { harness_real_dune; }\nharness_leg_run \"$name\" leg\n",
          [],
          [ "call outside a recognised leg"; "non-literal harness leg gate" ] );
        ( "sourced helper",
          ". \"$here/real-helper.sh\"\n\
           leg() { found=$(indirect); }\n\
           harness_leg_run '5: sourced' leg\n",
          [ "5: sourced" ],
          [] );
      ]
    in
    List.iter cases ~f:(fun (name, text, expected, expected_issues) ->
        let lookup = function
          | "tools/test-fixture.sh" -> Some text
          | "tools/real-helper.sh" ->
              Some "indirect() { helper; }\nhelper() { harness_real_dune; }\n"
          | _ -> None
        in
        let legs, issues = discover ~lookup "tools/test-fixture.sh" in
        let formats = List.map expected_issues ~f:(fun _ -> "%s:%d: real-Dune discovery: %s") in
        Verdict.pf "real-Dune discovery %s" name
          (List.equal String.equal legs expected
          && List.equal String.equal (List.map issues ~f:snd) expected_issues
          && Refusals.check_failures ~source ~formats (List.map issues ~f:diagnostic)))

  (* The manifest's quoted data is the root set, so a sourced sibling that happens to have a
     test-*.sh name is still read only where a manifest member sources it. *)
  let manifest_roots ~lookup =
    let path = "tools/test-harnesses.sh" in
    let unread details = Error (Refusals.fail "%s: unread harness manifest: %s" path details) in
    let refuse () = unread "expected manifest() to contain one literal HARNESS_LIST heredoc" in
    match lookup path with
    | None -> refuse ()
    | Some text -> (
        let tree, _, _ = C.parse ~quoted_heredocs:true text in
        match
          List.filter (C.definitions tree) ~f:(fun (name, _) -> String.equal name "manifest")
        with
        | [ (_, { branches = [ { statements = [ { operands = [ operand ]; _ } ]; _ } ]; _ }) ]
          when List.equal String.equal (L.shell_words operand.text) [ "cat"; "<<'HARNESS_LIST'" ]
          -> (
            match operand.expansions with
            | [ (_, L.Heredoc { body; quoted = true }) ] ->
                String.split_lines body
                |> List.map ~f:(fun line ->
                    match
                      String.split_on_chars line ~on:[ ' '; '\t' ]
                      |> List.filter ~f:(Fn.non String.is_empty)
                    with
                    | [ ("shell" | "toolchain" | "promotion"); member ]
                      when Option.is_some (lookup member) ->
                        Ok member
                    | _ -> unread (Printf.sprintf "unexpected row %S" line))
                |> Result.all
                |> Result.map ~f:(List.dedup_and_sort ~compare:String.compare)
            | _ -> refuse ())
        | _ -> refuse ())

  let manifest_controls () =
    let lookup text = function
      | "tools/test-harnesses.sh" -> Some text
      | "tools/test-fixture.sh" -> Some ":\n"
      | _ -> None
    in
    let manifest row = "manifest() {\ncat <<'HARNESS_LIST'\n" ^ row ^ "\nHARNESS_LIST\n}\n" in
    Verdict.p "real-Dune manifest reads its literal members"
      (Result.equal (List.equal String.equal) Poly.equal
         (manifest_roots ~lookup:(lookup (manifest "shell tools/test-fixture.sh")))
         (Ok [ "tools/test-fixture.sh" ]));
    List.iter
      [
        ( "dynamic form",
          "manifest() { printf '%s' \"$members\"; }\n",
          "expected manifest() to contain one literal HARNESS_LIST heredoc" );
        ( "unread row",
          manifest "unknown tools/test-fixture.sh",
          {|unexpected row "unknown tools/test-fixture.sh"|} );
      ]
      ~f:(fun (name, text, details) ->
        let refuses =
          match manifest_roots ~lookup:(lookup text) with
          | Ok _ -> false
          | Error issue ->
              Refusals.check_failures ~source
                ~formats:[ "%s: unread harness manifest: %s" ]
                [ issue ]
              && String.equal issue.message
                   ("tools/test-harnesses.sh: unread harness manifest: " ^ details)
        in
        Verdict.pf "real-Dune manifest refuses %s" name refuses)

  let write output scripts =
    let files = Hashtbl.of_alist_exn (module String) scripts in
    let texts = Hashtbl.create (module String) in
    let lookup rel =
      Option.map (Hashtbl.find files rel) ~f:(fun path ->
          Hashtbl.find_or_add texts rel ~default:(fun () -> In_channel.read_all path))
    in
    let members =
      match manifest_roots ~lookup with
      | Ok members -> members
      | Error issue ->
          Verdict.fail issue.message;
          []
    in
    let rows =
      List.concat_map members ~f:(fun rel ->
          let legs, issues = discover ~lookup rel in
          List.iter issues ~f:(fun issue -> Verdict.fail (diagnostic issue).message);
          match legs with
          | [] -> [ rel ^ "\n" ]
          | legs -> List.map legs ~f:(fun leg -> rel ^ "\t" ^ leg ^ "\n"))
    in
    Out_channel.write_all output ~data:(String.concat rows)
end

(** Standalone Bash scripts under [tools/*.sh] that assign a locale variable carry an unset-locale
    startup guard (gh-ocannl-2002, gh-ocannl-2462, gh-ocannl-2484).

    {1 Trap}

    Under Homebrew Bash 5.3 on macOS with neither [LANG] nor [LC_ALL] set (e.g. a headless SSH
    session carrying only [LC_CTYPE=UTF-8]), assigning a locale variable ([local LC_ALL=C] or a
    command-prefix [LC_ALL=C cmd]) inside a forked subshell invokes CoreFoundation through
    [libintl_setlocale], which segfaults (exit 139). Exporting [LANG=C] once at startup before any
    subshell forks prevents the lookup.

    {1 Closed boundary}

    - {b Scope:} direct children [tools/*.sh] whose first line parses via {!Shebang.parse} as Bash
      ([#!/usr/bin/env bash], [#!/bin/bash], etc.). Non-Bash scripts ([#!/bin/sh], sourced files
      without a Bash shebang) and scripts outside [tools/*.sh] are outside this check.
    - {b Harness initialization:} an unconditional top-level statement before any conditional/loop
      or locale assignment that sources [test-test-run-common.sh] or [test-affected-tests-common.sh]
      or [test-merge-build-check-common.sh], or sources [harness-support.sh] followed by an
      unconditional top-level [harness_args] call, is covered by [harness_args] and needs no
      separate standalone guard.
    - {b Locale assignments:} any shell command (top-level, inside compounds or functions, or inside
      [$(...)], backticks, process substitutions, or unquoted heredoc expansions) assigning one of
      [LC_ALL], [LC_CTYPE], [LC_COLLATE], [LC_NUMERIC], [LC_TIME], [LC_MESSAGES], or [LANG] via a
      bare/command-prefix assignment ([VAR=...], [VAR+=...]) or via an assignment argument to
      [export], [local], [declare], [typeset], [readonly], or [env] (unwrapping [builtin],
      [command], [exec]; stopping at the first non-option, non-assignment word for [env]).
    - {b Accepted startup guards:} an unconditional top-level statement at column 0 occupying its
      complete physical line (not async, no trailing statement/semicolon/continuation, outside every
      compound block/function/conditional/loop/subshell, and preceded by no subshell, pipeline,
      background job, conditional/loop, or earlier locale assignment) whose tokens match either
      [[ -n "${LANG:-}" ] || [ -n "${LC_ALL:-}" ] || export LANG=C], [export LC_ALL=C], or
      [export LANG=C].
    - {b Closed over the former line scanner:} comments, quoted string arguments
      ([echo "LC_ALL=C"]), and heredoc literal bodies are data rather than assignments or guards,
      while live expansions inside unquoted heredocs remain scanned; array literals ([arr=(...)])
      and arithmetic ([((...))], [$((...))]) are not mistaken for subshells.
    - {b Out of scope:} indirect assignments via [eval] or [printf -v], dynamic variable or command
      names, assignments inside sourced external files, and scripts outside [tools/*.sh]. *)
module Locale_guard = struct
  module C = Shell_context
  module L = Shell_lexer

  let source = "test/operations/shell_scripts_parse.ml"

  let locale_vars =
    [ "LC_ALL"; "LC_CTYPE"; "LC_COLLATE"; "LC_NUMERIC"; "LC_TIME"; "LC_MESSAGES"; "LANG" ]

  let checked_scripts = ref 0

  type violation =
    | Missing_guard
    | Guard_in_block
    | Guard_in_subshell
    | Guard_after_conditional
    | Guard_after_subshell
    | Guard_after_locale_assignment
    | Unread_structure of { line : int; reason : string }

  type outcome = Out_of_scope | Harness | No_locale | Guarded | Violation of violation

  let in_scope ~rel ~first_line =
    String.is_prefix rel ~prefix:"tools/"
    && String.is_suffix rel ~suffix:".sh"
    && (not (String.contains (String.drop_prefix rel 6) '/'))
    &&
    match Shebang.parse first_line with
    | Ok (Shebang.Interp (Shebang.Path path)) -> String.equal (Shebang.basename path) "bash"
    | Ok (Shebang.Interp (Shebang.Via_env { command; _ })) -> String.equal command "bash"
    | Ok Shebang.Sourced | Error _ -> false

  let refusal ~rel = function
    | Missing_guard -> Refusals.fail "%s: missing startup locale guard (gh-ocannl-2484)" rel
    | Guard_in_block ->
        Refusals.fail "%s: startup locale guard sits inside an open block (gh-ocannl-2484)" rel
    | Guard_in_subshell ->
        Refusals.fail "%s: startup locale guard sits inside a subshell (gh-ocannl-2484)" rel
    | Guard_after_conditional ->
        Refusals.fail "%s: conditional or loop precedes startup locale guard (gh-ocannl-2484)" rel
    | Guard_after_subshell ->
        Refusals.fail "%s: subshell precedes startup locale guard (gh-ocannl-2484)" rel
    | Guard_after_locale_assignment ->
        Refusals.fail "%s: locale assignment precedes startup locale guard (gh-ocannl-2484)" rel
    | Unread_structure { line; reason } ->
        Refusals.fail
          "%s:%d: the locale-guard check cannot read this script's structure (%s) (gh-ocannl-2484)"
          rel line reason

  (* Decode the literal path suffix of a sourced target word while skipping command and parameter
     substitutions so embedded quotes or [&&] inside [$(...)] never truncate the path. *)
  let sourced_target_basename word =
    let length = String.length word in
    let buf = Buffer.create length in
    let rec loop index quote escaped =
      if index >= length then Buffer.contents buf
      else
        let c = word.[index] in
        match quote with
        | `Single ->
            if Char.equal c '\'' then loop (index + 1) `None false
            else (
              Buffer.add_char buf c;
              loop (index + 1) `Single false)
        | `Ansi_c ->
            if escaped then (
              Buffer.add_char buf c;
              loop (index + 1) `Ansi_c false)
            else if Char.equal c '\\' then loop (index + 1) `Ansi_c true
            else if Char.equal c '\'' then loop (index + 1) `None false
            else (
              Buffer.add_char buf c;
              loop (index + 1) `Ansi_c false)
        | `Double ->
            if escaped then (
              Buffer.add_char buf c;
              loop (index + 1) `Double false)
            else if Char.equal c '\\' then loop (index + 1) `Double true
            else if L.starts_at word ~pos:index "$(" then (
              Buffer.add_char buf 'X';
              loop (L.skip_command_substitution word (index + 2)) `Double false)
            else if L.starts_at word ~pos:index "${" then (
              Buffer.add_char buf 'X';
              loop
                (L.skip_parameter_expansion ~in_double_quotes:true word (index + 2))
                `Double false)
            else if Char.equal c '`' then (
              Buffer.add_char buf 'X';
              loop (L.skip_backtick word (index + 1)) `Double false)
            else if Char.equal c '"' then loop (index + 1) `None false
            else (
              Buffer.add_char buf c;
              loop (index + 1) `Double false)
        | `None ->
            if escaped then (
              Buffer.add_char buf c;
              loop (index + 1) `None false)
            else if Char.equal c '\\' then loop (index + 1) `None true
            else if L.starts_at word ~pos:index "$'" then loop (index + 2) `Ansi_c false
            else if L.starts_at word ~pos:index "$(" then (
              Buffer.add_char buf 'X';
              loop (L.skip_command_substitution word (index + 2)) `None false)
            else if L.starts_at word ~pos:index "${" then (
              Buffer.add_char buf 'X';
              loop (L.skip_parameter_expansion word (index + 2)) `None false)
            else if Char.equal c '`' then (
              Buffer.add_char buf 'X';
              loop (L.skip_backtick word (index + 1)) `None false)
            else if Char.equal c '\'' then loop (index + 1) `Single false
            else if Char.equal c '"' then loop (index + 1) `Double false
            else (
              Buffer.add_char buf c;
              loop (index + 1) `None false)
    in
    Stdlib.Filename.basename (loop 0 `None false)

  let is_locale_var_lhs lhs =
    let name = Option.value (String.chop_suffix lhs ~suffix:"+") ~default:lhs in
    List.mem locale_vars name ~equal:String.equal

  let is_raw_locale_assignment word =
    match String.lsplit2 word ~on:'=' with Some (lhs, _) -> is_locale_var_lhs lhs | None -> false

  let is_decoded_locale_assignment word =
    match String.lsplit2 (L.literal_shell_word word) ~on:'=' with
    | Some (lhs, _) -> is_locale_var_lhs lhs
    | None -> false

  (* Classify a short-option bundle starting with ['-'] (not ["--"] or ["-"]): returns [`Next_word]
     when a flag in [arg_flags] ends the bundle and consumes the next argv word, [`Same_word] when
     all flags are handled within the word, or [`Other] if an unrecognized flag appears before any
     [arg_flags] letter. *)
  let short_option_bundle ~no_arg_flags ~arg_flags word =
    let len = String.length word in
    if len < 2 || (not (Char.equal word.[0] '-')) || Char.equal word.[1] '-' then `Other
    else
      let rec loop i =
        if i >= len then `Same_word
        else
          let ch = word.[i] in
          if List.mem arg_flags ch ~equal:Char.equal then
            if i + 1 = len then `Next_word else `Same_word
          else if List.mem no_arg_flags ch ~equal:Char.equal then loop (i + 1)
          else `Other
      in
      loop 1

  let simple_command_has_locale_assignment text =
    let words =
      L.strip_redirections (L.shell_words ~split_redirections:true ~preserve_arrays:true text)
    in
    let rec scan_prefix_assignments = function
      | word :: rest when L.syntactic_assignment word ->
          is_raw_locale_assignment word || scan_prefix_assignments rest
      | rest -> scan_command rest
    and scan_command = function
      | [] -> false
      | words -> (
          match unwrap_command words with
          | None -> false
          | Some (("export" | "local" | "declare" | "typeset" | "readonly"), args) ->
              decl_args_have_locale args
          | Some (name, args)
            when String.equal name "env" || String.equal (Shebang.basename name) "env" ->
              env_args_have_locale ~options:true args
          | Some _ -> false)
    and unwrap_command = function
      | [] -> None
      | word :: rest -> (
          match L.static_shell_word word with
          | Some "command" -> unwrap_command_builtin rest
          | Some "builtin" -> unwrap_builtin rest
          | Some "exec" -> unwrap_exec rest
          | Some name -> Some (name, rest)
          | None -> None)
    and unwrap_command_builtin = function
      | [] -> None
      | w :: rest -> (
          match L.static_shell_word w with
          | Some "--" -> unwrap_command rest
          | Some s
            when String.length s >= 2
                 && Char.equal s.[0] '-'
                 && (not (Char.equal s.[1] '-'))
                 && String.for_all (String.drop_prefix s 1) ~f:(fun c ->
                     List.mem [ 'p'; 'v'; 'V' ] c ~equal:Char.equal) ->
              if String.contains s 'v' || String.contains s 'V' then None
              else unwrap_command_builtin rest
          | _ -> unwrap_command (w :: rest))
    and unwrap_builtin = function
      | w :: rest when Option.equal String.equal (L.static_shell_word w) (Some "--") ->
          unwrap_command rest
      | rest -> unwrap_command rest
    and unwrap_exec = function
      | [] -> None
      | w :: rest -> (
          match L.static_shell_word w with
          | Some "--" -> unwrap_command rest
          | Some s -> (
              match short_option_bundle ~no_arg_flags:[ 'c'; 'l' ] ~arg_flags:[ 'a' ] s with
              | `Next_word -> unwrap_exec (List.drop rest 1)
              | `Same_word -> unwrap_exec rest
              | `Other -> unwrap_command (w :: rest))
          | None -> unwrap_command (w :: rest))
    and decl_args_have_locale = function
      | [] -> false
      | word :: rest ->
          let decoded = L.literal_shell_word word in
          if String.equal decoded "--" then List.exists rest ~f:is_decoded_locale_assignment
          else if
            String.length decoded > 1 && (Char.equal decoded.[0] '-' || Char.equal decoded.[0] '+')
          then decl_args_have_locale rest
          else is_decoded_locale_assignment word || decl_args_have_locale rest
    and env_args_have_locale ~options = function
      | [] -> false
      | word :: rest ->
          let decoded = L.literal_shell_word word in
          if options && String.equal decoded "--" then env_args_have_locale ~options:false rest
          else if options && String.equal decoded "-" then env_args_have_locale ~options rest
          else if
            options
            && List.mem
                 [ "--unset"; "--chdir"; "--split-string"; "--argv0" ]
                 decoded ~equal:String.equal
          then env_args_have_locale ~options (List.drop rest 1)
          else if options && String.is_prefix decoded ~prefix:"--" then
            env_args_have_locale ~options rest
          else if options && String.is_prefix decoded ~prefix:"-" then
            let env_short_arg_flags = [ 'u'; 'C'; 'S'; 'a'; 'P' ] in
            let rec scan_short i =
              if i >= String.length decoded then `Same_word
              else if List.mem env_short_arg_flags decoded.[i] ~equal:Char.equal then
                if i + 1 = String.length decoded then `Next_word else `Same_word
              else scan_short (i + 1)
            in
            match scan_short 1 with
            | `Next_word -> env_args_have_locale ~options (List.drop rest 1)
            | `Same_word -> env_args_have_locale ~options rest
          else if String.contains decoded '=' then
            is_decoded_locale_assignment word || env_args_have_locale ~options:false rest
          else false
    in
    scan_prefix_assignments (L.drop_pipeline_prefix words)

  let parse_nested ~nested_refusal ~first body =
    let top, lexical, structural = C.parse ~quoted_heredocs:false body in
    (match (!nested_refusal, lexical @ structural) with
    | None, (line, (reason : Refusals.refusal)) :: _ ->
        nested_refusal :=
          Some (Unread_structure { line = first + line - 1; reason = reason.message })
    | _ -> ());
    top

  let rec branch_has_locale_assignment ~nested_refusal (b : C.branch) =
    List.fold b.statements ~init:false ~f:(fun found stmt ->
        statement_has_locale_assignment ~nested_refusal stmt || found)

  and statement_has_locale_assignment ~nested_refusal (stmt : C.statement) =
    List.fold stmt.operands ~init:false ~f:(fun found operand ->
        operand_has_locale_assignment ~nested_refusal operand || found)

  and operand_has_locale_assignment ~nested_refusal (operand : C.operand) =
    let in_expansions =
      List.fold operand.expansions ~init:false ~f:(fun found (line, exp) ->
          expansion_has_locale_assignment ~nested_refusal ~first:line exp || found)
    in
    let in_body =
      match operand.compound with
      | None -> simple_command_has_locale_assignment operand.text
      | Some compound ->
          List.fold compound.branches ~init:false ~f:(fun found b ->
              branch_has_locale_assignment ~nested_refusal b || found)
    in
    in_expansions || in_body

  and expansion_has_locale_assignment ~nested_refusal ~first = function
    | L.Substitution body | L.Backtick body ->
        let top = parse_nested ~nested_refusal ~first body in
        branch_has_locale_assignment ~nested_refusal top
    | L.Heredoc { quoted = false; body } ->
        List.fold (L.heredoc_expansions ~first body) ~init:false ~f:(fun found (line, exp) ->
            expansion_has_locale_assignment ~nested_refusal ~first:line exp || found)
    | L.Heredoc { quoted = true; _ } -> false

  let is_guard_statement (stmt : C.statement) =
    (not stmt.async)
    &&
    match (stmt.operands, stmt.connectors) with
    | [ { text; compound = None; expansions = [] } ], [] -> (
        match L.shell_words text with [ "export"; ("LC_ALL=C" | "LANG=C") ] -> true | _ -> false)
    | ( [
          { text = t1; compound = None; expansions = [] };
          { text = t2; compound = None; expansions = [] };
          { text = t3; compound = None; expansions = [] };
        ],
        [ C.Or; C.Or ] ) ->
        List.equal String.equal (L.shell_words t1) [ "["; "-n"; {|"${LANG:-}"|}; "]" ]
        && List.equal String.equal (L.shell_words t2) [ "["; "-n"; {|"${LC_ALL:-}"|}; "]" ]
        && List.equal String.equal (L.shell_words t3) [ "export"; "LANG=C" ]
    | _ -> false

  let rec find_nested_guard_in_branch ~nested_refusal ~enclosing (b : C.branch) =
    List.find_map b.statements ~f:(fun stmt ->
        if is_guard_statement stmt then Some enclosing
        else find_nested_guard_in_statement ~nested_refusal ~enclosing:(Some enclosing) stmt)

  and find_nested_guard_in_statement ~nested_refusal ~enclosing (stmt : C.statement) =
    List.find_map stmt.operands ~f:(fun operand ->
        match
          List.find_map operand.expansions ~f:(fun (line, exp) ->
              find_nested_guard_in_expansion ~nested_refusal ~first:line exp)
        with
        | Some _ as hit -> hit
        | None -> (
            match operand.compound with
            | None -> None
            | Some { kind; branches } ->
                let reason =
                  match enclosing with
                  | Some r -> r
                  | None -> (
                      match kind with
                      | C.Function _ | C.Group `Brace -> Guard_in_block
                      | C.Group `Paren -> Guard_in_subshell
                      | C.If | C.Loop | C.Case -> Guard_after_conditional)
                in
                List.find_map branches
                  ~f:(find_nested_guard_in_branch ~nested_refusal ~enclosing:reason)))

  and find_nested_guard_in_expansion ~nested_refusal ~first = function
    | L.Substitution body | L.Backtick body ->
        let top = parse_nested ~nested_refusal ~first body in
        find_nested_guard_in_branch ~nested_refusal ~enclosing:Guard_in_subshell top
    | L.Heredoc { quoted = false; body } ->
        List.find_map (L.heredoc_expansions ~first body) ~f:(fun (line, exp) ->
            find_nested_guard_in_expansion ~nested_refusal ~first:line exp)
    | L.Heredoc { quoted = true; _ } -> None

  let expansion_has_subshell ~first = function
    | L.Substitution _ | L.Backtick _ -> true
    | L.Heredoc { quoted = false; body } -> not (List.is_empty (L.heredoc_expansions ~first body))
    | L.Heredoc { quoted = true; _ } -> false

  let rec branch_has_subshell (b : C.branch) = List.exists b.statements ~f:statement_has_subshell

  and statement_has_subshell (stmt : C.statement) =
    stmt.async
    || List.exists stmt.connectors ~f:C.is_pipe
    || List.exists stmt.operands ~f:(fun operand ->
        List.exists operand.expansions ~f:(fun (line, exp) ->
            expansion_has_subshell ~first:line exp)
        ||
        match operand.compound with
        | None -> false
        | Some { kind = C.Group `Paren | C.Function `Paren; _ } -> true
        | Some { branches; _ } -> List.exists branches ~f:branch_has_subshell)

  let rec branch_has_conditional (b : C.branch) =
    List.exists b.statements ~f:statement_has_conditional

  and statement_has_conditional (stmt : C.statement) =
    List.exists stmt.operands ~f:(fun operand ->
        match operand.compound with
        | None -> false
        | Some { kind = C.If | C.Loop | C.Case; _ } -> true
        | Some { kind = C.Function _ | C.Group _; branches } ->
            List.exists branches ~f:branch_has_conditional)

  (* Preserve the former audit's guard-line placement requirement: the top-level guard must begin at
     column 0 and occupy its complete physical line (no leading whitespace, no sibling statement
     sharing the line, no trailing semicolon or backslash line continuation). *)
  let is_column_zero_complete_guard_line ~raw_lines ~line_counts (stmt : C.statement) =
    stmt.line = stmt.end_line && stmt.line >= 1
    && stmt.line <= Array.length raw_lines
    && Option.equal Int.equal (Hashtbl.find line_counts stmt.line) (Some 1)
    &&
    let raw = String.chop_suffix_if_exists raw_lines.(stmt.line - 1) ~suffix:"\r" in
    (String.is_prefix raw ~prefix:"[" || String.is_prefix raw ~prefix:"export")
    &&
    let without_comment =
      let len = String.length raw in
      let rec find i quote escaped =
        if i >= len then raw
        else
          let c = raw.[i] in
          match quote with
          | `Single -> find (i + 1) (if Char.equal c '\'' then `None else `Single) false
          | `Double ->
              if escaped then find (i + 1) `Double false
              else if Char.equal c '\\' then find (i + 1) `Double true
              else find (i + 1) (if Char.equal c '"' then `None else `Double) false
          | `None ->
              if escaped then find (i + 1) `None false
              else if Char.equal c '\\' then find (i + 1) `None true
              else if Char.equal c '\'' then find (i + 1) `Single false
              else if Char.equal c '"' then find (i + 1) `Double false
              else if Char.equal c '#' && L.comment_starts raw i then String.prefix raw i
              else find (i + 1) `None false
      in
      String.rstrip (find 0 `None false)
    in
    (not (String.is_suffix without_comment ~suffix:";"))
    && not (String.is_suffix without_comment ~suffix:"\\")

  let top_level_harness_action (stmt : C.statement) =
    if stmt.async || not (List.is_empty stmt.connectors) then None
    else
      match stmt.operands with
      | [ { text; compound = None; _ } ] -> (
          match C.command_argv ~split_redirections:true text with
          | ("." | "source") :: target :: _ -> (
              match sourced_target_basename target with
              | "test-test-run-common.sh" | "test-affected-tests-common.sh"
              | "test-merge-build-check-common.sh" ->
                  Some `Common
              | "harness-support.sh" -> Some `Support
              | _ -> None)
          | "harness_args" :: _ -> Some `Harness_args
          | _ -> None)
      | _ -> None

  let check ~rel ~first_line ~text (context : C.t) =
    if not (in_scope ~rel ~first_line) then Out_of_scope
    else
      match context.lexical @ context.structure_refusals with
      | (line, reason) :: _ ->
          Violation (Unread_structure { line; reason = reason.Refusals.message })
      | [] -> (
          let raw_lines = Array.of_list (String.split ~on:'\n' text) in
          let line_counts = Hashtbl.create (module Int) in
          List.iter context.top.statements ~f:(fun stmt ->
              for line = stmt.line to Int.max stmt.line stmt.end_line do
                Hashtbl.incr line_counts line
              done);
          let sourced_hs = ref false
          and harness_init = ref false
          and has_locale = ref false
          and saw_guard = ref false
          and guarded_ok = ref false
          and cond_seen = ref false
          and barrier = ref None
          and guard_failure = ref None
          and nested_refusal = ref None in
          List.iter context.top.statements ~f:(fun stmt ->
              if
                is_guard_statement stmt
                && is_column_zero_complete_guard_line ~raw_lines ~line_counts stmt
              then (
                if not !saw_guard then (
                  saw_guard := true;
                  has_locale := true;
                  if (not !cond_seen) && Option.is_none !barrier then guarded_ok := true
                  else
                    guard_failure :=
                      Some
                        (match !barrier with
                        | Some reason -> reason
                        | None -> Guard_after_conditional)))
              else
                let has_loc = statement_has_locale_assignment ~nested_refusal stmt in
                (if (not !cond_seen) && (not !has_locale) && not has_loc then
                   match top_level_harness_action stmt with
                   | Some `Common -> harness_init := true
                   | Some `Support -> sourced_hs := true
                   | Some `Harness_args when !sourced_hs -> harness_init := true
                   | Some `Harness_args | None -> ());
                (if not !saw_guard then
                   match find_nested_guard_in_statement ~nested_refusal ~enclosing:None stmt with
                   | Some reason ->
                       saw_guard := true;
                       has_locale := true;
                       guard_failure := Some reason
                   | None -> ());
                if has_loc then (
                  has_locale := true;
                  if (not !saw_guard) && Option.is_none !barrier then
                    barrier := Some Guard_after_locale_assignment);
                if (not !saw_guard) || not !harness_init then (
                  if statement_has_conditional stmt then cond_seen := true;
                  if (not !saw_guard) && Option.is_none !barrier && statement_has_subshell stmt then
                    barrier := Some Guard_after_subshell));
          match !nested_refusal with
          | Some v -> Violation v
          | None ->
              if !harness_init then Harness
              else if not !has_locale then No_locale
              else if !guarded_ok then Guarded
              else Violation (Option.value !guard_failure ~default:Missing_guard))

  let report ~fail ~rel ~first_line ~text context =
    match check ~rel ~first_line ~text context with
    | Out_of_scope | Harness | No_locale -> ()
    | Guarded -> Int.incr checked_scripts
    | Violation v ->
        Int.incr checked_scripts;
        fail (refusal ~rel v).Refusals.message

  let first_line_of_text text =
    match String.lsplit2 text ~on:'\n' with Some (line, _) -> line | None -> text

  let controls () =
    let ok_cases =
      [
        ( "guarded standalone script",
          "tools/ok-guard.sh",
          "#!/usr/bin/env bash\n\
           set -u\n\
           [ -n \"${LANG:-}\" ] || [ -n \"${LC_ALL:-}\" ] || export LANG=C\n\
           root=$(pwd)\n\
           f() { local LC_ALL=C; :; }\n",
          Guarded );
        ( "top-level export after helper definition",
          "tools/ok-export.sh",
          "#!/usr/bin/env bash\n\
           set -u\n\
           die() { echo \"$*\" >&2; exit 2; }\n\
           export LC_ALL=C\n\
           root=$(pwd)\n",
          Guarded );
        ( "harness initialized via harness_args",
          "tools/ok-harness.sh",
          "#!/usr/bin/env bash\n\
           . \"$HERE/harness-support.sh\"\n\
           harness_args \"$@\"\n\
           LC_ALL=C sort /dev/null\n",
          Harness );
        ( "harness initialized via test-test-run-common.sh",
          "tools/ok-common.sh",
          "#!/usr/bin/env bash\n. \"$HERE/test-test-run-common.sh\"\nLC_ALL=C sort /dev/null\n",
          Harness );
        ( "harness initialized via test-affected-tests-common.sh",
          "tools/ok-affected-common.sh",
          "#!/usr/bin/env bash\n\
           . \"$HERE/test-affected-tests-common.sh\"\n\
           LC_ALL=C sort /dev/null\n",
          Harness );
        ( "locale-free bash script",
          "tools/ok-no-locale.sh",
          "#!/usr/bin/env bash\nset -u\necho ok\n",
          No_locale );
        ( "POSIX sh script is out of scope",
          "tools/ok-posix-sh.sh",
          "#!/bin/sh\nLC_ALL=C sort /dev/null\n",
          Out_of_scope );
        ( "script outside tools/ is out of scope",
          "scripts/ok-outside.sh",
          "#!/usr/bin/env bash\nLC_ALL=C sort /dev/null\n",
          Out_of_scope );
        ( "quoted heredoc body is data",
          "tools/ok-quoted-heredoc.sh",
          "#!/usr/bin/env bash\nset -u\ncat <<'EOF'\nLC_ALL=C sort /dev/null\nEOF\n",
          No_locale );
        ( "unquoted heredoc literal line is data",
          "tools/ok-unquoted-heredoc.sh",
          "#!/usr/bin/env bash\nset -u\ncat <<EOF\nLC_ALL=C sort /dev/null\nEOF\n",
          No_locale );
        ( "quoted string argument is not a locale assignment",
          "tools/ok-quoted-arg.sh",
          "#!/usr/bin/env bash\nset -u\necho \"LC_ALL=C\"\nprintf 'LANG=C\\n'\n",
          No_locale );
        ( "array literal and arithmetic before guard are not subshells",
          "tools/ok-array-arith.sh",
          "#!/usr/bin/env bash\n\
           set -u\n\
           arr=(a b)\n\
           n=$((1 + 2))\n\
           (( 1 <(2) ))\n\
           export LANG=C\n\
           LC_ALL=C sort /dev/null\n",
          Guarded );
        ( "env stops scanning assignments at the command word",
          "tools/ok-env-command-arg.sh",
          "#!/usr/bin/env bash\nset -u\nenv sort LC_ALL=C\n",
          No_locale );
      ]
    in
    List.iter ok_cases ~f:(fun (name, rel, text, expected) ->
        let actual = check ~rel ~first_line:(first_line_of_text text) ~text (C.read text) in
        Verdict.pf "locale-guard positive control (%s) is accepted" name
          (Poly.equal actual expected));
    let bad_cases =
      [
        ( "unguarded local assignment in function",
          "tools/bad-local.sh",
          "#!/usr/bin/env bash\nset -u\nf() { local LC_ALL=C; :; }\n",
          "%s: missing startup locale guard (gh-ocannl-2484)",
          "tools/bad-local.sh: missing startup locale guard (gh-ocannl-2484)" );
        ( "unguarded command-prefix assignment",
          "tools/bad-prefix.sh",
          "#!/usr/bin/env bash\nset -u\nLC_ALL=C sort /dev/null\n",
          "%s: missing startup locale guard (gh-ocannl-2484)",
          "tools/bad-prefix.sh: missing startup locale guard (gh-ocannl-2484)" );
        ( "commented-out guard",
          "tools/bad-comment.sh",
          "#!/usr/bin/env bash\n\
           set -u\n\
           # [ -n \"${LANG:-}\" ] || [ -n \"${LC_ALL:-}\" ] || export LANG=C\n\
           LC_ALL=C awk '{print}'\n",
          "%s: missing startup locale guard (gh-ocannl-2484)",
          "tools/bad-comment.sh: missing startup locale guard (gh-ocannl-2484)" );
        ( "subshell before guard",
          "tools/bad-after-subshell.sh",
          "#!/usr/bin/env bash\n\
           set -u\n\
           root=$(pwd)\n\
           [ -n \"${LANG:-}\" ] || [ -n \"${LC_ALL:-}\" ] || export LANG=C\n\
           LC_ALL=C sort /dev/null\n",
          "%s: subshell precedes startup locale guard (gh-ocannl-2484)",
          "tools/bad-after-subshell.sh: subshell precedes startup locale guard (gh-ocannl-2484)" );
        ( "pipeline before guard",
          "tools/bad-after-pipeline.sh",
          "#!/usr/bin/env bash\n\
           set -u\n\
           echo hi | cat >/dev/null\n\
           [ -n \"${LANG:-}\" ] || [ -n \"${LC_ALL:-}\" ] || export LANG=C\n",
          "%s: subshell precedes startup locale guard (gh-ocannl-2484)",
          "tools/bad-after-pipeline.sh: subshell precedes startup locale guard (gh-ocannl-2484)" );
        ( "guard inside function body",
          "tools/bad-in-func.sh",
          "#!/usr/bin/env bash\n\
           set -u\n\
           init() {\n\
           [ -n \"${LANG:-}\" ] || [ -n \"${LC_ALL:-}\" ] || export LANG=C\n\
           }\n\
           LC_ALL=C sort /dev/null\n",
          "%s: startup locale guard sits inside an open block (gh-ocannl-2484)",
          "tools/bad-in-func.sh: startup locale guard sits inside an open block (gh-ocannl-2484)" );
        ( "guard inside subshell",
          "tools/bad-in-subshell.sh",
          "#!/usr/bin/env bash\nset -u\n( export LANG=C )\nLC_ALL=C sort /dev/null\n",
          "%s: startup locale guard sits inside a subshell (gh-ocannl-2484)",
          "tools/bad-in-subshell.sh: startup locale guard sits inside a subshell (gh-ocannl-2484)"
        );
        ( "locale assignment before guard",
          "tools/bad-before-guard.sh",
          "#!/usr/bin/env bash\n\
           set -u\n\
           LC_ALL=C true\n\
           [ -n \"${LANG:-}\" ] || [ -n \"${LC_ALL:-}\" ] || export LANG=C\n",
          "%s: locale assignment precedes startup locale guard (gh-ocannl-2484)",
          "tools/bad-before-guard.sh: locale assignment precedes startup locale guard \
           (gh-ocannl-2484)" );
        ( "guard inside conditional",
          "tools/bad-in-if.sh",
          "#!/usr/bin/env bash\n\
           set -u\n\
           if false; then\n\
           export LANG=C\n\
           fi\n\
           f() { local LC_ALL=C; :; }\n",
          "%s: conditional or loop precedes startup locale guard (gh-ocannl-2484)",
          "tools/bad-in-if.sh: conditional or loop precedes startup locale guard (gh-ocannl-2484)"
        );
        ( "conditional before top-level guard",
          "tools/bad-after-if.sh",
          "#!/usr/bin/env bash\nset -u\nif false; then\n  :\nfi\nexport LANG=C\n",
          "%s: conditional or loop precedes startup locale guard (gh-ocannl-2484)",
          "tools/bad-after-if.sh: conditional or loop precedes startup locale guard \
           (gh-ocannl-2484)" );
        ( "unguarded env locale assignment",
          "tools/bad-env.sh",
          "#!/usr/bin/env bash\nset -u\nenv -u LANG LC_ALL=C sort /dev/null\n",
          "%s: missing startup locale guard (gh-ocannl-2484)",
          "tools/bad-env.sh: missing startup locale guard (gh-ocannl-2484)" );
        ( "unguarded env with long --unset option",
          "tools/bad-env-long-unset.sh",
          "#!/usr/bin/env bash\nset -u\nenv --unset LANG LC_ALL=C sort /dev/null\n",
          "%s: missing startup locale guard (gh-ocannl-2484)",
          "tools/bad-env-long-unset.sh: missing startup locale guard (gh-ocannl-2484)" );
        ( "locale assignment after compound array prefix assignment",
          "tools/bad-array-prefix.sh",
          "#!/usr/bin/env bash\nset -u\n( values=(a b) LC_ALL=C )\n",
          "%s: missing startup locale guard (gh-ocannl-2484)",
          "tools/bad-array-prefix.sh: missing startup locale guard (gh-ocannl-2484)" );
        ( "locale assignment inside arithmetic expansion",
          "tools/bad-arith-subst.sh",
          "#!/usr/bin/env bash\nset -u\nn=$(( $(LC_ALL=C printf 1) + 1 ))\n",
          "%s: missing startup locale guard (gh-ocannl-2484)",
          "tools/bad-arith-subst.sh: missing startup locale guard (gh-ocannl-2484)" );
        ( "locale assignment inside for-loop header process substitution",
          "tools/bad-for-procsub.sh",
          "#!/usr/bin/env bash\nset -u\nfor f in <(LC_ALL=C sort /dev/null); do cat \"$f\"; done\n",
          "%s: missing startup locale guard (gh-ocannl-2484)",
          "tools/bad-for-procsub.sh: missing startup locale guard (gh-ocannl-2484)" );
        ( "unreadable nested command substitution fails closed",
          "tools/bad-nested-unread.sh",
          "#!/usr/bin/env bash\nset -u\nx=$(cat <<$'EOF'\nEOF\nLC_ALL=C sort /dev/null)\n",
          "%s:%d: the locale-guard check cannot read this script's structure (%s) (gh-ocannl-2484)",
          "tools/bad-nested-unread.sh:3: the locale-guard check cannot read this script's \
           structure (dollar-quoted heredoc delimiter) (gh-ocannl-2484)" );
        ( "locale assignment inside array process substitution",
          "tools/bad-array-procsub.sh",
          "#!/usr/bin/env bash\nset -u\nfiles=(<(LC_ALL=C sort /dev/null))\n",
          "%s: missing startup locale guard (gh-ocannl-2484)",
          "tools/bad-array-procsub.sh: missing startup locale guard (gh-ocannl-2484)" );
        ( "locale assignment inside concatenated array process substitution",
          "tools/bad-array-concat-procsub.sh",
          "#!/usr/bin/env bash\nset -u\nfiles=(prefix<(LC_ALL=C printf x))\n",
          "%s: missing startup locale guard (gh-ocannl-2484)",
          "tools/bad-array-concat-procsub.sh: missing startup locale guard (gh-ocannl-2484)" );
        ( "concatenated array process substitution before guard",
          "tools/bad-array-concat-procsub-before-guard.sh",
          "#!/usr/bin/env bash\nset -u\nfiles=(prefix<(printf x))\nexport LANG=C\n",
          "%s: subshell precedes startup locale guard (gh-ocannl-2484)",
          "tools/bad-array-concat-procsub-before-guard.sh: subshell precedes startup locale guard \
           (gh-ocannl-2484)" );
        ( "locale assignment in single-quoted default inside double-quoted parameter expansion",
          "tools/bad-dquoted-param-squote.sh",
          "#!/usr/bin/env bash\nset -u\nvalue=\"${missing:-'$(LC_ALL=C printf x)'}\"\n",
          "%s: missing startup locale guard (gh-ocannl-2484)",
          "tools/bad-dquoted-param-squote.sh: missing startup locale guard (gh-ocannl-2484)" );
        ( "substitution in single-quoted default inside double-quoted parameter expansion before \
           guard",
          "tools/bad-dquoted-param-squote-before-guard.sh",
          "#!/usr/bin/env bash\nset -u\nvalue=\"${missing:-'$(printf x)'}\"\nexport LANG=C\n",
          "%s: subshell precedes startup locale guard (gh-ocannl-2484)",
          "tools/bad-dquoted-param-squote-before-guard.sh: subshell precedes startup locale guard \
           (gh-ocannl-2484)" );
        ( "locale assignment in process substitution inside unquoted parameter default",
          "tools/bad-param-procsub.sh",
          "#!/usr/bin/env bash\nset -u\nvalue=${missing:-<(LC_ALL=C printf x)}\n",
          "%s: missing startup locale guard (gh-ocannl-2484)",
          "tools/bad-param-procsub.sh: missing startup locale guard (gh-ocannl-2484)" );
        ( "process substitution inside unquoted parameter default before guard",
          "tools/bad-param-procsub-before-guard.sh",
          "#!/usr/bin/env bash\nset -u\nvalue=${missing:-<(printf x)}\nexport LANG=C\n",
          "%s: subshell precedes startup locale guard (gh-ocannl-2484)",
          "tools/bad-param-procsub-before-guard.sh: subshell precedes startup locale guard \
           (gh-ocannl-2484)" );
        ( "locale assignment inside case pattern process substitution",
          "tools/bad-case-pattern-procsub.sh",
          "#!/usr/bin/env bash\nset -u\ncase x in <(LC_ALL=C printf x)) :;; esac\n",
          "%s: missing startup locale guard (gh-ocannl-2484)",
          "tools/bad-case-pattern-procsub.sh: missing startup locale guard (gh-ocannl-2484)" );
        ( "locale assignment in escaped substitution inside backticks",
          "tools/bad-backtick-escaped-subst.sh",
          "#!/usr/bin/env bash\nset -u\nvalue=`echo \\$(LC_ALL=C printf x)`\n",
          "%s: missing startup locale guard (gh-ocannl-2484)",
          "tools/bad-backtick-escaped-subst.sh: missing startup locale guard (gh-ocannl-2484)" );
        ( "locale assignment after spaced array subscript prefix assignment",
          "tools/bad-spaced-subscript-prefix.sh",
          "#!/usr/bin/env bash\nset -u\nresult=$(arr[1 + 2]=x LC_ALL=C)\n",
          "%s: missing startup locale guard (gh-ocannl-2484)",
          "tools/bad-spaced-subscript-prefix.sh: missing startup locale guard (gh-ocannl-2484)" );
        ( "locale assignment inside double-bracket process substitution",
          "tools/bad-dbracket-procsub.sh",
          "#!/usr/bin/env bash\nset -u\n[[ -r <(LC_ALL=C printf x) ]]\n",
          "%s: missing startup locale guard (gh-ocannl-2484)",
          "tools/bad-dbracket-procsub.sh: missing startup locale guard (gh-ocannl-2484)" );
        ( "locale assignment inside unquoted heredoc arithmetic expansion",
          "tools/bad-heredoc-arith.sh",
          "#!/usr/bin/env bash\nset -u\ncat <<EOF\n$(( $(LC_ALL=C printf 1) + 1 ))\nEOF\n",
          "%s: missing startup locale guard (gh-ocannl-2484)",
          "tools/bad-heredoc-arith.sh: missing startup locale guard (gh-ocannl-2484)" );
        ( "array process substitution before guard",
          "tools/bad-array-procsub-before-guard.sh",
          "#!/usr/bin/env bash\nset -u\nfiles=(<(printf x))\nexport LANG=C\n",
          "%s: subshell precedes startup locale guard (gh-ocannl-2484)",
          "tools/bad-array-procsub-before-guard.sh: subshell precedes startup locale guard \
           (gh-ocannl-2484)" );
        ( "double-bracket process substitution before guard",
          "tools/bad-dbracket-procsub-before-guard.sh",
          "#!/usr/bin/env bash\nset -u\n[[ -r <(printf x) ]]\nexport LANG=C\n",
          "%s: subshell precedes startup locale guard (gh-ocannl-2484)",
          "tools/bad-dbracket-procsub-before-guard.sh: subshell precedes startup locale guard \
           (gh-ocannl-2484)" );
        ( "unquoted heredoc arithmetic substitution before guard",
          "tools/bad-heredoc-arith-before-guard.sh",
          "#!/usr/bin/env bash\nset -u\ncat <<EOF\n$(( $(printf 1) + 1 ))\nEOF\nexport LANG=C\n",
          "%s: subshell precedes startup locale guard (gh-ocannl-2484)",
          "tools/bad-heredoc-arith-before-guard.sh: subshell precedes startup locale guard \
           (gh-ocannl-2484)" );
        ( "absolute /usr/bin/env locale assignment",
          "tools/bad-abs-env.sh",
          "#!/usr/bin/env bash\nset -u\n/usr/bin/env LC_ALL=C sort /dev/null\n",
          "%s: missing startup locale guard (gh-ocannl-2484)",
          "tools/bad-abs-env.sh: missing startup locale guard (gh-ocannl-2484)" );
        ( "bundled env -iu option before locale assignment",
          "tools/bad-env-bundled.sh",
          "#!/usr/bin/env bash\nset -u\nenv -iu LANG LC_ALL=C sort /dev/null\n",
          "%s: missing startup locale guard (gh-ocannl-2484)",
          "tools/bad-env-bundled.sh: missing startup locale guard (gh-ocannl-2484)" );
        ( "bundled exec -cl wrapper before env locale assignment",
          "tools/bad-exec-bundled.sh",
          "#!/usr/bin/env bash\nset -u\nexec -cl env LC_ALL=C sort /dev/null\n",
          "%s: missing startup locale guard (gh-ocannl-2484)",
          "tools/bad-exec-bundled.sh: missing startup locale guard (gh-ocannl-2484)" );
        ( "indented top-level guard is refused",
          "tools/bad-indented-guard.sh",
          "#!/usr/bin/env bash\nset -u\n  export LANG=C\n",
          "%s: missing startup locale guard (gh-ocannl-2484)",
          "tools/bad-indented-guard.sh: missing startup locale guard (gh-ocannl-2484)" );
        ( "compound-line guard is refused",
          "tools/bad-compound-line-guard.sh",
          "#!/usr/bin/env bash\nset -u\n:; export LANG=C\n",
          "%s: missing startup locale guard (gh-ocannl-2484)",
          "tools/bad-compound-line-guard.sh: missing startup locale guard (gh-ocannl-2484)" );
        ( "continued guard statement across newline is refused",
          "tools/bad-continued-guard.sh",
          "#!/usr/bin/env bash\n\
           set -u\n\
           [ -n \"${LANG:-}\" ] || [ -n \"${LC_ALL:-}\" ] ||\n\
          \  export LANG=C; :\n",
          "%s: missing startup locale guard (gh-ocannl-2484)",
          "tools/bad-continued-guard.sh: missing startup locale guard (gh-ocannl-2484)" );
        ( "guard sharing a line with an earlier multi-line statement is refused",
          "tools/bad-shared-line-after-continuation.sh",
          "#!/usr/bin/env bash\nset -u\necho a ||\nexport; export LANG=C\n",
          "%s: missing startup locale guard (gh-ocannl-2484)",
          "tools/bad-shared-line-after-continuation.sh: missing startup locale guard \
           (gh-ocannl-2484)" );
        ( "here-string operand with open bracket does not swallow locale assignment",
          "tools/bad-herestring-bracket.sh",
          "#!/usr/bin/env bash\nset -u\nresult=$(<<<item[ LC_ALL=C sort)\n",
          "%s: missing startup locale guard (gh-ocannl-2484)",
          "tools/bad-herestring-bracket.sh: missing startup locale guard (gh-ocannl-2484)" );
        ( "array subscript containing equality operator precedes locale assignment",
          "tools/bad-subscript-eq.sh",
          "#!/usr/bin/env bash\nset -u\nresult=$(arr[1==2]=x LC_ALL=C)\n",
          "%s: missing startup locale guard (gh-ocannl-2484)",
          "tools/bad-subscript-eq.sh: missing startup locale guard (gh-ocannl-2484)" );
        ( "process substitution as append redirection target",
          "tools/bad-append-procsub.sh",
          "#!/usr/bin/env bash\nset -u\nprintf x >>>(LC_ALL=C sort)\n",
          "%s: missing startup locale guard (gh-ocannl-2484)",
          "tools/bad-append-procsub.sh: missing startup locale guard (gh-ocannl-2484)" );
        ( "process substitution after escaped redirect character",
          "tools/bad-escaped-redirect-procsub.sh",
          "#!/usr/bin/env bash\nset -u\nprintf '%s\\n' \\<<(LC_ALL=C printf x)\n",
          "%s: missing startup locale guard (gh-ocannl-2484)",
          "tools/bad-escaped-redirect-procsub.sh: missing startup locale guard (gh-ocannl-2484)" );
        ( "conditional inside function body before guard",
          "tools/bad-func-cond-before-guard.sh",
          "#!/bin/bash\nprepare() {\n  if true; then :; fi\n}\nprepare\nexport LANG=C\n",
          "%s: conditional or loop precedes startup locale guard (gh-ocannl-2484)",
          "tools/bad-func-cond-before-guard.sh: conditional or loop precedes startup locale guard \
           (gh-ocannl-2484)" );
        ( "harness_args after conditional",
          "tools/bad-harness-after-cond.sh",
          "#!/usr/bin/env bash\n\
           . \"$HERE/harness-support.sh\"\n\
           if false; then :; fi\n\
           harness_args \"$@\"\n\
           LC_ALL=C sort /dev/null\n",
          "%s: missing startup locale guard (gh-ocannl-2484)",
          "tools/bad-harness-after-cond.sh: missing startup locale guard (gh-ocannl-2484)" );
        ( "harness without harness_args",
          "tools/bad-harness-no-init.sh",
          "#!/usr/bin/env bash\n. \"$HERE/harness-support.sh\"\nLC_ALL=C sort /dev/null\n",
          "%s: missing startup locale guard (gh-ocannl-2484)",
          "tools/bad-harness-no-init.sh: missing startup locale guard (gh-ocannl-2484)" );
        ( "harness_args after locale assignment",
          "tools/bad-harness-after-locale.sh",
          "#!/usr/bin/env bash\n\
           . \"$HERE/harness-support.sh\"\n\
           LC_ALL=C true\n\
           harness_args \"$@\"\n",
          "%s: missing startup locale guard (gh-ocannl-2484)",
          "tools/bad-harness-after-locale.sh: missing startup locale guard (gh-ocannl-2484)" );
        ( "guard inside heredoc does not count",
          "tools/bad-guard-in-heredoc.sh",
          "#!/usr/bin/env bash\n\
           set -u\n\
           cat <<'EOF'\n\
           [ -n \"${LANG:-}\" ] || [ -n \"${LC_ALL:-}\" ] || export LANG=C\n\
           EOF\n\
           LC_ALL=C sort /dev/null\n",
          "%s: missing startup locale guard (gh-ocannl-2484)",
          "tools/bad-guard-in-heredoc.sh: missing startup locale guard (gh-ocannl-2484)" );
        ( "live locale assignment inside unquoted heredoc expansion",
          "tools/bad-heredoc-expansion.sh",
          "#!/usr/bin/env bash\nset -u\ncat <<EOF\n$(LC_ALL=C sort /dev/null)\nEOF\n",
          "%s: missing startup locale guard (gh-ocannl-2484)",
          "tools/bad-heredoc-expansion.sh: missing startup locale guard (gh-ocannl-2484)" );
        ( "quoted assignment argument to export",
          "tools/bad-quoted-export.sh",
          "#!/usr/bin/env bash\nset -u\nf() { export \"LC_ALL=C\"; }\n",
          "%s: missing startup locale guard (gh-ocannl-2484)",
          "tools/bad-quoted-export.sh: missing startup locale guard (gh-ocannl-2484)" );
        ( "unreadable script structure fails closed",
          "tools/bad-unread-structure.sh",
          "#!/usr/bin/env bash\nset -u\n}\nLC_ALL=C sort /dev/null\n",
          "%s:%d: the locale-guard check cannot read this script's structure (%s) (gh-ocannl-2484)",
          "tools/bad-unread-structure.sh:3: the locale-guard check cannot read this script's \
           structure (`}` does not close or continue the innermost open construct (the top level)) \
           (gh-ocannl-2484)" );
      ]
    in
    List.iter bad_cases ~f:(fun (name, rel, text, format, expected_message) ->
        let actual =
          match check ~rel ~first_line:(first_line_of_text text) ~text (C.read text) with
          | Violation v -> [ refusal ~rel v ]
          | Out_of_scope | Harness | No_locale | Guarded -> []
        in
        let ok =
          Refusals.check_failures ~source ~formats:[ format ] actual
          && List.equal String.equal
               (List.map actual ~f:(fun r -> r.Refusals.message))
               [ expected_message ]
        in
        if not ok then
          eprintf "locale-guard negative control %s: got [%s], want [%s]\n" name
            (String.concat ~sep:"; " (List.map actual ~f:(fun r -> r.Refusals.message)))
            expected_message;
        Verdict.pf "locale-guard negative control (%s) reaches its refusal" name ok)

  (* Negative control against a real standalone repository script: delete its startup guard line in
     memory and verify the arm names that file as missing its guard. *)
  let live_negative_control scripts =
    let target = "tools/ci-durations.sh" in
    let guard_line = {|[ -n "${LANG:-}" ] || [ -n "${LC_ALL:-}" ] || export LANG=C|} in
    let ok =
      match List.Assoc.find scripts target ~equal:String.equal with
      | None -> false
      | Some path ->
          let text = In_channel.read_all path in
          let lines = String.split_lines text in
          let stripped_lines =
            List.filter lines ~f:(fun line -> not (String.equal (String.strip line) guard_line))
          in
          let removed = List.length stripped_lines < List.length lines in
          let stripped = String.concat ~sep:"\n" stripped_lines ^ "\n" in
          let first_line = first_line_of_text stripped in
          let refused =
            match check ~rel:target ~first_line ~text:stripped (C.read stripped) with
            | Violation v ->
                let r = refusal ~rel:target v in
                Refusals.check_failures ~source
                  ~formats:[ "%s: missing startup locale guard (gh-ocannl-2484)" ]
                  [ r ]
                && String.equal r.Refusals.message
                     (target ^ ": missing startup locale guard (gh-ocannl-2484)")
            | Out_of_scope | Harness | No_locale | Guarded -> false
          in
          removed && refused
    in
    Verdict.pf "locale-guard live negative control on %s refuses when its guard is deleted" target
      ok
end

(* The fixture's probe_* assignments name substitution boundaries. Heredoc reports cover the paired
   readers' logical continuation handling before the body and its closing delimiter. *)
let dump_shell_fixture path =
  let module L = Shell_lexer in
  let text = In_channel.read_all path in
  printf "%s\n" (Stdlib.Filename.basename path);
  ignore
    (List.fold (String.split ~on:'\n' text) ~init:0 ~f:(fun line_start line ->
         (match String.lsplit2 line ~on:'=' with
         | Some (name, rhs) when String.is_prefix name ~prefix:"probe_" ->
             let rhs_start = line_start + String.length name + 1 in
             let start = if String.is_prefix rhs ~prefix:"\"" then rhs_start + 1 else rhs_start in
             if not (L.starts_at text ~pos:start "$(") then printf "%s has no substitution\n" name
             else
               let finish = L.skip_command_substitution text (start + 2) in
               if L.starts_at text ~pos:finish "; " || L.starts_at text ~pos:finish "\"; " then
                 let width =
                   String.count
                     (String.sub text ~pos:start ~len:(finish - start))
                     ~f:(Char.equal '\n')
                 in
                 printf "%s closes +%d\n" name width
               else printf "%s closed before its trailing command\n" name
         | _ -> ());
         line_start + String.length line + 1)
      : int);
  let heredocs = ref [] in
  let lines =
    L.numbered_spliced_lines text ~heredoc:(fun ~opener ~opener_end ~first ~last ~quoted _ ->
        heredocs := (opener, opener_end, first, last, quoted) :: !heredocs)
  in
  List.iter (List.rev !heredocs) ~f:(fun ((line, column), opener_end, first, last, quoted) ->
      let opener = List.Assoc.find_exn lines line ~equal:Int.equal in
      let spliced = opener_end > line && not (String.contains (String.prefix opener column) '\n') in
      printf "heredoc %d..%d %s %s\n" first last
        (if quoted then "quoted" else "unquoted")
        (if spliced then "spliced" else "unspliced"))

let scan_shell_scripts () =
  if Array.length argv < 2 then (
    eprintf "Usage: %s <workspace_root> <ocannl_config and shell scripts...>\n" argv.(0);
    Stdlib.exit 1);
  (* The shebang grammar, on lines built to break it rather than on the two shapes this repository's
     scripts happen to use. Each case reads as what the parser must make of the line, so the golden
     is the specification. *)
  List.iter Shebang.shebang_cases ~f:(fun (line, expected) ->
      let actual = Shebang.render (Shebang.parse line) in
      if not (String.equal actual expected) then eprintf "shebang %S read as `%s`\n" line actual;
      Verdict.pf "shebang %S reads as `%s`" line expected (String.equal actual expected));
  (* The scope predicate, pinned separately from the parse table: a line can be one this check must
     report on precisely BECAUSE its arguments are refused, so the two questions do not answer each
     other. Phrased so that `true` is the passing reading either way. *)
  List.iter Shebang.scope_cases ~f:(fun (line, expected) ->
      let actual = Shebang.mentions_a_shell line in
      Verdict.pf "shebang %S is %s" line
        (if expected then "a shell script this check reports on" else "outside this check's scope")
        (Bool.equal actual expected));
  Shell_context.controls ();
  Errexit_negation.controls ();
  Errexit_and_list.controls ();
  Errexit_execution_controls.controls ();
  Harness_contract.controls ();
  Real_dune_legs.controls ();
  Real_dune_legs.manifest_controls ();
  Trap_order.controls ();
  Locale_guard.controls ();
  (* The floors below count the repository's scripts, not the fixtures'. *)
  Trap_order.trap_sites := 0;
  Locale_guard.checked_scripts := 0;
  let base = base_dir argv.(1) in
  let output, paths =
    match List.drop (Array.to_list argv) 2 with
    | "--discovery-output" :: output :: paths -> (Some output, paths)
    | paths -> (None, paths)
  in
  (* Reported repository-relative, opened as dune handed them over: the working directory is deep in
     the build tree and the paths arrive relative to it. *)
  (* A `.sh` file is in scope by its name; anything else the globs hand over is in scope only if it
     actually starts with a shell shebang, which is how `tools/run-tests` gets covered without the
     rule depending on every file in the repository (round 6). Reading two bytes off each candidate
     is the price, over the few hundred files in `tools/` and `scripts/`. *)
  let in_scope path =
    String.is_suffix path ~suffix:".sh"
    || Shebang.mentions_a_shell (Option.value ~default:"" (first_line_of path))
  in
  let scripts =
    paths
    |> List.filter ~f:(fun path -> (not (Stdlib.Sys.is_directory path)) && in_scope path)
    |> List.map ~f:(fun path -> (repo_relative base path, path))
    (* The `*.sh` glob and the two directory globs overlap, so the same script arrives twice; one
       entry per repository-relative path, which is also what the golden is keyed by. *)
    |> List.dedup_and_sort ~compare:(fun (a, _) (b, _) -> String.compare a b)
  in
  Option.iter output ~f:(fun output -> Real_dune_legs.write output scripts);
  List.iter scripts ~f:(fun (rel, path) ->
      let text = In_channel.read_all path in
      (if Harness_contract.member rel text then
         let sibling name =
           (* [rel] and the [scripts] keys are '/'-separated on every host; [Filename.concat] would
              join with '\' on Windows and find no sibling (gh-ocannl-2096). *)
           let beside = Stdlib.Filename.dirname rel ^ "/" ^ name in
           List.Assoc.find scripts beside ~equal:String.equal |> Option.map ~f:In_channel.read_all
         in
         let outcome = Harness_contract.compliant (Harness_contract.with_sourced ~sibling text) in
         Verdict.pf
           ~detail:(fun () ->
             match outcome with
             | Ok () -> ""
             | Error violation -> Harness_contract.describe_violation violation)
           "%s uses the shared harness contract" rel (Result.is_ok outcome));
      let first_line = Option.value (first_line_of path) ~default:"" in
      let context = Shell_context.read text in
      Option.iter (Shell_context.note ~rel context) ~f:print_endline;
      List.iter (Shell_context.diagnostics ~rel context) ~f:(fun r -> Verdict.fail r.message);
      Errexit_negation.report ~fail:Verdict.fail ~rel context;
      Errexit_and_list.report ~fail:Verdict.fail ~rel context;
      Trap_order.report ~fail:Verdict.fail ~rel context;
      Locale_guard.report ~fail:Verdict.fail ~rel ~first_line ~text context;
      match Shebang.parse first_line with
      | Error reason -> Verdict.fail (Printf.sprintf "%s: %s" rel reason)
      | Ok parsed ->
          let ours = match parsed with Shebang.Sourced -> true | Shebang.Interp _ -> false in
          let wanted =
            match parsed with
            | Shebang.Sourced ->
                [
                  Shebang.Via_env { env_path = ""; command = "sh" };
                  Shebang.Via_env { env_path = ""; command = "bash" };
                ]
            | Shebang.Interp launch -> [ launch ]
          in
          let resolutions = List.map wanted ~f:(resolve ~rel ~ours) in
          let usable = List.filter_map resolutions ~f:Result.ok in
          (* EVERY wanted checker has to resolve, not merely one of them (round 10). A sourced file
             is required to parse under both `sh` and `bash`, and reporting only when the whole list
             failed meant that a host missing `sh` and its stand-ins checked `tools/opam-env.sh`
             under bash alone -- silently, since the surviving checker kept `usable` non-empty and
             the golden line still read `parses: true`. A skipped grammar is not a passing one. *)
          if List.exists resolutions ~f:Result.is_error then
            List.iter resolutions ~f:(function
              | Error reason -> Verdict.fail (Printf.sprintf "%s: %s" rel reason)
              | Ok _ -> ())
          else
            let complaints =
              List.filter_map usable ~f:(fun prog ->
                  match parse_check prog path with
                  | None ->
                      Some (Printf.sprintf "`%s` disappeared between the probe and the check" prog)
                  | Some (Unix.WEXITED 0, _) -> None
                  | Some (_, said) -> Some (Printf.sprintf "`%s -n` said: %s" prog said))
            in
            eprintf "%s: parsed with %s\n" rel (String.concat ~sep:", " usable);
            List.iter complaints ~f:(fun complaint -> eprintf "  %s: %s\n" rel complaint);
            Verdict.p_empty (Printf.sprintf "%s parses" rel) ~over:usable complaints);
  eprintf "shell scripts scanned: %d\n" (List.length scripts);
  eprintf "trap commands read: %d (not part of the golden)\n" !Trap_order.trap_sites;
  eprintf "standalone tools/*.sh scripts checked for locale guard: %d (not part of the golden)\n"
    !Locale_guard.checked_scripts;
  Locale_guard.live_negative_control scripts;
  Verdict.p
    "the trap-order check read no fewer trap commands than its floor, well below the repository's \
     count"
    (!Trap_order.trap_sites >= trap_floor);
  Verdict.p
    "the locale-guard check audited no fewer standalone tools/*.sh scripts than its floor, well \
     below the repository's count"
    (!Locale_guard.checked_scripts >= locale_guard_floor);
  Verdict.pf "the scan reached at least the %d shell scripts this repository is known to have"
    script_floor
    (List.length scripts >= script_floor);
  let scanned = Set.of_list (module String) (List.map scripts ~f:fst) in
  let missing = List.filter must_be_scanned ~f:(Fn.non (Set.mem scanned)) in
  List.iter missing ~f:(fun rel -> eprintf "not reached by the scan: %s\n" rel);
  Verdict.p_empty "the scan reached the session hook and the suite runner" ~over:must_be_scanned
    missing;
  Test_scan.Refusal_control_manifest.print "shell_scripts_parse.ml"

let () =
  match Array.to_list argv with
  | _ :: "--reader-dump" :: (_ :: _ as paths) ->
      Stdlib.set_binary_mode_out Stdlib.stdout true;
      List.iter paths ~f:dump_shell_fixture
  | _ -> scan_shell_scripts ()
