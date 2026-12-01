(* gh-ocannl-2118, gh-ocannl-2387: no stanza declares a compiler-reaching or test-support library it
   never uses.

   A library whose dependency closure holds [compiler-libs.common] forces the compiler archive's
   units into every executable that declares it, used or not (gh-ocannl-2010 found 1.4 GiB of build
   per checkout that nobody had asked for). [test_utils_linkage] guards one direction: the cheap
   runtime helpers it names never reach the compiler. This guards the other: a stanza that declares
   [test_scan], [ppxlib], [compiler-libs.*], [einsum_parser], ... must reference it from its own
   compiled modules. The same check covers libraries defined under [test/support], including
   non-compiler-reaching ones such as [ll_test] and [arrayjit.verdict].

   {1 Sources of truth}

   DECLARATIONS: each stanza's own [(libraries ...)] field, read from the dune files the rule hands
   over, through [Test_scan.Dune_stanza_scan]. Not [dune describe]: it omits [(test)] and [(tests)]
   stanzas, and its [requires] adds the ppx runtime libraries the stanza never wrote ([ppxlib.ast],
   from metaquot, is itself compiler-reaching).

   IDENTITY AND REACH: [dune describe workspace --format csexp], run by this program against the
   source root ([DUNE_SOURCEROOT]) with a private [--build-dir] under a per-process temporary root,
   so it never shares the running build's lock. It is dune's own resolution of public and private
   names and of external findlib libraries with their [requires]; an external library only a
   [(test)] stanza declares is absent there, and is resolved the same way through a throwaway probe
   project. A library is COMPILER-REACHING when its [requires] closure holds [compiler-libs.common],
   the library that owns [ocamlcommon] -- the definition of the property, not a list: every scanner
   library falls out of the walk. TEST-SUPPORT membership comes from the local library stanzas under
   [test/support], resolved to the same library identities as the declarations.

   OWNERSHIP: a library with its own include directory owns its [.cmi] units. For libraries in scope
   sharing an include directory, dune-resolved [ocamlfind query -predicates byte] supplies their own
   absolute archive paths and dune-resolved [ocamlobjinfo] supplies [Unit name:] definitions.
   Archive definitions take precedence over imports in a single known directory. If Dune's workspace
   and probe descriptions expose the same shared-directory [.cmi] name in multiple directories, a
   typed-tree unit name alone cannot distinguish them. In one directory, a shared-directory
   interface-only unit needs an importing archive with no other archive-bearing peer. A peer may
   define the interface even if it imports it and requires another importer. [Parsetree] in the
   compiler's own [compiler-libs] directory is attributed to [compiler-libs.common] because the
   compiler distribution ships it as part of the common library's parsing sources. [ocamlc -where]
   must exit 0 with an absolute path whose [compiler-libs] entry resolves to an existing directory;
   a failed query, relative or empty output, or unusable [compiler-libs] directory refuses directly
   with a lookup diagnostic and suppresses the secondary ambiguous-owner refusal on [Parsetree] in a
   directory containing [compiler-libs.common], while still refusing the referencing stanza.
   Ambiguous or absent ownership refuses the referencing stanza before it reports any unused
   library. Imports outside the library's include directories contribute nothing. Imported entries
   have two tab-separated fields (digest and unit); malformed entries refuse. Archive-less findlib
   packages own no units. No module inventory is inferred from [META] or [dune-package]. A failed
   query, unreadable archive or output without definitions refuses without directory fallback.
   Shared local libraries refuse: findlib cannot resolve their archives and [@check] does not build
   them.

   USE: the typed tree of every [.cmt]/[.cmti] in the stanza's byte object directory
   ([Cmt_references]): post-preprocessing, so generated modules, a [select]-chosen source and a
   ppx-produced reference count; resolved, so a wrapped or opened name reads as its library's unit,
   and a unit only another library's interface loads does not. The rule depends on the workspace's
   [@check], which writes those files.

   {1 Recognised forms (closed)}

   Stanzas: [library], [executable], [executables], [test], [tests], also inside [(subdir ...)]. An
   [include] or [dynamic_include] stanza is refused (its stanzas live in a file not read), as is any
   other stanza carrying a [libraries] field.

   [libraries] elements: a library name; [(re_export <name>)], exempt by form (the export serves the
   dependants, which this check reads in their own right); [(select <target> from (<libs> -> <file>)
   ... (-> <file>))], whose first arm dune can satisfy contributes its positive libraries. Anything
   else, and any [%{...}] in the field, is refused.

   Object directories: [<dir>/.<name>.objs/byte] for a library, [<dir>/.<first name>.eobjs/byte] for
   the executables kinds. A stanza without one is inactive in this build context only when it
   carries [enabled_if] or [optional]; otherwise it is refused, as is a directory holding no [.cmt],
   an unreadable [.cmt], a declared name nothing resolves, malformed describe output, and a describe
   entry or field outside [build_context], [root], [library], [executables] and the library fields
   read here.

   The reporting scope is limited to compiler-reaching and test-support libraries and active stanzas
   in this build context. A library declared only for a side effect -- a deriver linked so it
   registers -- takes an exact row in [exemptions], held earned on every run. A local [(kind
   ppx_rewriter)] or [(kind ppx_deriver)] library is exempt by form, since a rewriter in [libraries]
   is there to register with the driver.

   Every refusal path calls [fail] with a literal format (so the refusal catalogue extracts it) and
   runs in [controls] below against synthetic input, asserting that its own format -- and no other
   -- fired; the fixtures in [unused_compiler_deps_fixtures/] are its controls over compiled code:
   each fixture stanza's expected finding is pinned in [fixture_expectations], and that table must
   name exactly the fixture directory's stanzas. *)

open Base
open Stdio
open Verdict.Claims
module Scan = Test_scan.Dune_stanza_scan

let source = "unused_compiler_deps.ml"
let manifest_source = "test/operations/" ^ source
let fixture_dir = "test/operations/unused_compiler_deps_fixtures"

(* Each fixture stanza and the libraries the check must report for it, by declared spelling. *)
let compiler_fixture_expectations =
  [
    ("ucd_flag_unused_test_scan", [ "test_scan" ]);
    ("ucd_flag_ppxlib_beside_test_scan", [ "ppxlib" ]);
    ("ucd_flag_select_arm_unused", [ "test_scan" ]);
    ("ucd_flag_ppxlib_metaquot_only", [ "ppxlib" ]);
    ("ucd_pass_wrapped_name", []);
    ("ucd_pass_public_unwrapped", []);
    ("ucd_pass_toplevel", []);
    ("ucd_pass_interface_unit", []);
    ("ucd_flag_interface_unit_toplevel", [ "compiler-libs.toplevel" ]);
    ("ucd_pass_interface_only", []);
    ("ucd_pass_generated_module", []);
    ("ucd_pass_ppx_generated", []);
    ("ucd_pass_select_arm_used", []);
    ("ucd_pass_re_export", []);
    ("ucd_pass_rewriter_registration", []);
    ("ucd_gap_shared_directory", [ "compiler-libs.toplevel" ]);
  ]

let test_support_fixture_expectations =
  [
    ("ucd_flag_unused_test_support", [ "arrayjit.verdict"; "ll_test" ]);
    ("ucd_pass_used_test_support", []);
  ]

let fixture_expectations = compiler_fixture_expectations @ test_support_fixture_expectations
let compiler_root = "compiler-libs.common"

(* Declarations linked for a side effect nothing names: (directory, stanza, library, reason). Each
   row must still be earned -- the stanza declares the library and would otherwise be reported -- or
   the run fails, so a row cannot outlive its reason. *)
let exemptions =
  [
    ( "test/operations",
      "dead_export_scan_cases",
      "ppx_hash",
      "an external deriver linked so its archive registers the [@@deriving hash] expander the \
       fixture corpus is expanded with" );
  ]
  @ List.map
      [ "fresh_process"; "bounded_run"; "stderr_capture"; "gc_witness"; "integer_power_cases" ]
      ~f:(fun library ->
        ( "test/operations",
          "test_utils_linkage",
          library,
          "the linkage probe checks whether declaring this library forces in compiler units" ))

module Refusals = Test_scan.Refusal_control_manifest

module type FAIL = Refusals.FAIL

(* Raised after [fail] has recorded a parse or schema refusal, to stop walking corrupt input. *)
exception Abort

let abort () = raise Abort

(* {1 Canonical s-expressions} -- dune's machine format: [<length>:<bytes>] atoms and parentheses,
   no escapes, so there is nothing to approximate. *)

let parse_csexp ~fail:(module F : FAIL) text =
  let open F in
  let len = String.length text in
  let rec items pos acc =
    if pos >= len then (List.rev acc, pos)
    else
      match text.[pos] with
      | ')' -> (List.rev acc, pos)
      | _ ->
          let item, pos = one pos in
          items pos (item :: acc)
  and one pos =
    match text.[pos] with
    | '(' ->
        let inner, pos = items (pos + 1) [] in
        if pos >= len || not (Char.equal text.[pos] ')') then (
          fail "csexp: an unclosed list";
          abort ());
        (Sexp.List inner, pos + 1)
    | c when Char.is_digit c ->
        let colon =
          match String.index_from text pos ':' with
          | Some i when String.for_all (String.sub text ~pos ~len:(i - pos)) ~f:Char.is_digit -> i
          | _ ->
              fail "csexp: an atom length without its ':'";
              abort ()
        in
        let n = Int.of_string (String.sub text ~pos ~len:(colon - pos)) in
        if colon + 1 + n > len then (
          fail "csexp: an atom runs past the end";
          abort ());
        (Sexp.Atom (String.sub text ~pos:(colon + 1) ~len:n), colon + 1 + n)
    | c ->
        fail "csexp: unexpected byte %C at %d" c pos;
        abort ()
  in
  match items 0 [] with
  | exception Abort -> None
  | all, pos ->
      if pos <> len then (
        fail "csexp: an unbalanced ')'";
        None)
      else Some all

(* {1 The workspace description} *)

type library = {
  lib_name : string;
  uid : string;
  local : bool;
  requires : string list;
  include_dirs : string list;
}

(* Dune can give concurrent actions the same TMPDIR. Each invocation owns its nested builds and tool
   output. *)
let temp_root = lazy (Stdlib.Filename.temp_dir "unused-compiler-deps-" "")
let temp name = Stdlib.Filename.concat (Lazy.force temp_root) name

(* [dune describe workspace] of the project rooted at [root], in a build directory of its own. The
   nested dune must not believe it is an action of the running one; its stderr is discarded. *)
let run_describe ~fail:(module F : FAIL) ~dune ~env ~root ~tag =
  let open F in
  let build_dir = temp ("ucd-" ^ tag ^ "-build") in
  let status, out, _ =
    Fresh_process.run ~exe:dune ~env ~temp_dir:(Lazy.force temp_root) ~stderr:`Discard
      [
        "describe";
        "workspace";
        "--lang";
        "0.1";
        "--format";
        "csexp";
        "--root";
        root;
        "--build-dir";
        build_dir;
      ]
  in
  match status with
  | WEXITED 0 -> Some (out, build_dir)
  | _ ->
      fail "dune describe workspace of %s did not exit 0" tag;
      None

(* The workspace description lists external libraries only where a library or executable it
   describes requires them; a library only a [(test)] stanza declares is absent. Those are resolved
   by dune too: a throwaway project with one [optional] library per name, described the same way. An
   unavailable name drops out there as it would in the build. *)
let probe_project ~tag dune_text =
  let root = temp ("ucd-" ^ tag) in
  Unix.mkdir root 0o755;
  Out_channel.write_all (root ^ "/dune-project") ~data:"(lang dune 3.20)\n";
  Out_channel.write_all (root ^ "/dune") ~data:dune_text;
  root

let probe_name i = Printf.sprintf "ucd_probe_%d" i

let probe_stanzas names =
  List.mapi names ~f:(fun i name ->
      Printf.sprintf "(library (name %s) (optional) (modules) (libraries %s))\n" (probe_name i) name)
  |> String.concat

let library_fields = [ "name"; "uid"; "local"; "requires"; "source_dir"; "modules"; "include_dirs" ]

let read_library ~fail:(module F : FAIL) ~map_path fields =
  let open F in
  let get name =
    List.find_map fields ~f:(function
      | Sexp.List [ Sexp.Atom f; v ] when String.equal f name -> Some v
      | _ -> None)
  in
  List.iter fields ~f:(function
    | Sexp.List [ Sexp.Atom f; _ ] when List.mem library_fields f ~equal:String.equal -> ()
    | form ->
        fail "describe: a library field outside the recognised forms: %s" (Sexp.to_string form));
  let atom name =
    match get name with
    | Some (Sexp.Atom a) -> a
    | _ ->
        fail "describe: a library without an atom %s" name;
        abort ()
  in
  let atoms name =
    match get name with
    | Some (Sexp.List l) ->
        List.map l ~f:(function
          | Sexp.Atom a -> a
          | _ ->
              fail "describe: a library's %s holds a list" name;
              abort ())
    | _ ->
        fail "describe: a library without a %s list" name;
        abort ()
  in
  {
    lib_name = atom "name";
    uid = atom "uid";
    local = String.equal (atom "local") "true";
    requires = atoms "requires";
    include_dirs = List.map (atoms "include_dirs") ~f:map_path;
  }

(* The libraries of one description, local paths moved from the private build directory to the
   running build's. Malformed output or an unknown entry or field is refused through [fail]. *)
let read_description ~fail:sink ~workspace_root ~build_dir text =
  let (module F : FAIL) = sink in
  let open F in
  let prefix = build_dir ^ "/default/" in
  let map_path p =
    match String.chop_prefix p ~prefix with
    | Some rel -> workspace_root ^ "/" ^ rel
    | None ->
        if String.is_prefix p ~prefix:build_dir then (
          fail "describe: a path in a context other than default: %s" p;
          abort ());
        p
  in
  match parse_csexp ~fail:sink text with
  | None -> []
  | Some [ Sexp.List entries ] -> (
      try
        List.filter_map entries ~f:(function
          | Sexp.List [ Sexp.Atom "library"; Sexp.List fields ] ->
              Some (read_library ~fail:sink ~map_path fields)
          | Sexp.List (Sexp.Atom ("build_context" | "root" | "executables") :: _) -> None
          | form ->
              fail "describe: an entry outside the recognised forms: %s"
                (String.prefix (Sexp.to_string form) 120);
              None)
      with Abort -> [])
  | Some _ ->
      fail "describe: not one list of entries";
      []

(* {1 Ownership and reach} *)

let cmi_units dir =
  match Stdlib.Sys.readdir dir with
  | exception Sys_error _ -> None
  | files ->
      Some
        (Array.to_list files
        |> List.filter_map ~f:(fun f ->
            Option.map (String.chop_suffix f ~suffix:".cmi") ~f:String.capitalize))

(* These tools are action arguments resolved by dune, not shell commands found on PATH. Their stderr
   goes to the caller's [stderr], so archive diagnostics stay visible. *)
let capture ?env ~stderr tool args =
  match
    Fresh_process.run ~exe:tool ?env ~temp_dir:(Lazy.force temp_root) ~stderr:(`Into stderr) args
  with
  | WEXITED 0, out, _ -> Ok out
  | _ -> Error "tool did not exit 0"
  | exception Unix.Unix_error (e, _, _) -> Error (Unix.error_message e)

type archive_info = { definitions : string list; interfaces : string list }

let empty_archive = { definitions = []; interfaces = [] }

let read_archive ~fail:(module F : FAIL) ~archive text =
  let open F in
  let lines = String.split_lines text in
  let definitions =
    List.filter_map lines ~f:(fun line -> String.chop_prefix line ~prefix:"Unit name: ")
  in
  if List.is_empty definitions || List.exists definitions ~f:String.is_empty then (
    fail "archive %s: no recognised unit definitions" archive;
    empty_archive)
  else
    let _, interfaces =
      List.fold lines ~init:(false, []) ~f:(fun (reading, units) line ->
          if String.equal line "Interfaces imported:" then (true, units)
          else if reading && String.is_prefix line ~prefix:"\t" then (
            match String.split line ~on:'\t' |> List.filter ~f:(Fn.non String.is_empty) with
            | [ digest; unit ]
              when String.length digest = 32
                   && (String.equal digest (String.make 32 '-')
                      || String.for_all digest ~f:(String.mem "0123456789abcdef")) ->
                (true, unit :: units)
            | _ ->
                fail "archive %s: malformed interface import" archive;
                (true, units))
          else (false, units))
    in
    { definitions; interfaces }

let archive_units ~fail:sink ?(stderr = Unix.stderr) ~objinfo archive =
  let (module F : FAIL) = sink in
  let open F in
  match capture ~stderr objinfo [ archive ] with
  | Error e ->
      fail "archive %s: could not inspect (%s)" archive e;
      empty_archive
  | Ok text -> read_archive ~fail:sink ~archive text

let shared_units ~fail:sink ?env ?(stderr = Unix.stderr) ~findlib ~objinfo l =
  let (module F : FAIL) = sink in
  let open F in
  if l.local then (
    fail "shared include directory: cannot resolve local archives for %s" l.lib_name;
    empty_archive)
  else
    match
      capture ?env ~stderr findlib [ "query"; "-predicates"; "byte"; "-format"; "%+a"; l.lib_name ]
    with
    | Error e ->
        fail "archive query for %s: %s" l.lib_name e;
        empty_archive
    | Ok text ->
        String.split_lines text
        |> List.filter ~f:(fun line -> not (String.is_empty line))
        |> List.fold ~init:empty_archive ~f:(fun acc path ->
            let info = archive_units ~fail:sink ~stderr ~objinfo path in
            {
              definitions = info.definitions @ acc.definitions;
              interfaces = info.interfaces @ acc.interfaces;
            })

let refuse_interface_owner ~fail:(module F : FAIL) ~name unit peers =
  let open F in
  fail "interface-only unit %s: no unique archive owner among [%s]" unit
    (String.concat ~sep:", " (List.dedup_and_sort (List.map peers ~f:name) ~compare:String.compare));
  None

let realpath path =
  match Unix.realpath path with path -> Some path | exception Unix.Unix_error _ -> None

let is_directory path =
  match Unix.stat path with
  | { Unix.st_kind = Unix.S_DIR; _ } -> true
  | _ -> false
  | exception Unix.Unix_error _ -> false

let is_windows_sep c = Char.equal c '/' || Char.equal c '\\'

let is_absolute_compiler_dir ?(win32 = Stdlib.Sys.win32) dir =
  if not win32 then not (Stdlib.Filename.is_relative dir)
  else
    let len = String.length dir in
    (len >= 3 && Char.is_alpha dir.[0] && Char.equal dir.[1] ':' && is_windows_sep dir.[2])
    || (len >= 3 && is_windows_sep dir.[0] && is_windows_sep dir.[1] && not (is_windows_sep dir.[2]))

type compiler_libs = Unconfigured | Known of string | Lookup_failed

let resolve_compiler_libs_dir ~fail:(module F : FAIL) ?(win32 = Stdlib.Sys.win32) ~ocamlc raw =
  let open F in
  let dir = String.strip raw in
  if not (is_absolute_compiler_dir ~win32 dir) then (
    fail "relative or empty compiler directory from %s -where: %S" ocamlc dir;
    Lookup_failed)
  else
    let candidate = Stdlib.Filename.concat dir "compiler-libs" in
    match if is_directory candidate then realpath candidate else None with
    | Some canonical -> Known canonical
    | None ->
        fail "unusable compiler-libs directory from %s -where: %s" ocamlc candidate;
        Lookup_failed

let lookup_compiler_libs_dir ~fail:sink ?(stderr = Unix.stderr) ~ocamlc () =
  let (module F : FAIL) = sink in
  let open F in
  match capture ~stderr ocamlc [ "-where" ] with
  | Error e ->
      fail "failed compiler directory lookup (%s -where): %s" ocamlc e;
      Lookup_failed
  | Ok raw -> resolve_compiler_libs_dir ~fail:sink ~ocamlc raw

let depends_on by_uid uid target =
  let rec walk seen = function
    | [] -> false
    | u :: rest when Set.mem seen u -> walk seen rest
    | u :: rest ->
        if String.equal u target then true
        else
          let deps =
            Option.value_map (Hashtbl.find by_uid u) ~default:[] ~f:(fun l -> l.requires)
          in
          walk (Set.add seen u) (deps @ rest)
  in
  walk (Set.empty (module String)) [ uid ]

(* A shortest path from [uid] to the compiler root through [requires], if there is one. *)
let reach_path by_uid uid =
  let name u = match Hashtbl.find by_uid u with Some l -> l.lib_name | None -> u in
  let rec bfs seen = function
    | [] -> None
    | (u, path) :: rest ->
        if String.equal (name u) compiler_root then Some (List.rev path)
        else
          let next =
            match Hashtbl.find by_uid u with
            | Some l ->
                List.filter l.requires ~f:(fun r -> not (Set.mem seen r))
                |> List.dedup_and_sort ~compare:String.compare
            | None -> []
          in
          let seen = List.fold next ~init:seen ~f:Set.add in
          bfs seen (rest @ List.map next ~f:(fun r -> (r, name r :: path)))
  in
  bfs (Set.singleton (module String) uid) [ (uid, [ name uid ]) ]

let library_owners ~fail ?(compiler_libs_dir = Unconfigured) ~cmi_units ~archive_of ~tracked by_uid
    =
  let directories = Hashtbl.create (module String) in
  Hashtbl.iter by_uid ~f:(fun l ->
      List.iter l.include_dirs ~f:(fun d -> Hashtbl.add_multi directories ~key:d ~data:l.uid));
  let directory_units = Hashtbl.create (module String) in
  let cmis_in dir =
    Hashtbl.find_or_add directory_units dir ~default:(fun () ->
        Option.value (cmi_units dir) ~default:[] |> Set.of_list (module String))
  in
  let archives = Hashtbl.create (module String) in
  let archive uid =
    Hashtbl.find_or_add archives uid ~default:(fun () -> archive_of (Hashtbl.find_exn by_uid uid))
  in
  let owners = Hashtbl.create (module String) in
  let interface_candidates = Hashtbl.create (module String) in
  let cmi_dirs = Hashtbl.create (module String) in
  let shared_cmis = Hash_set.create (module String) in
  let name uid = (Hashtbl.find_exn by_uid uid).lib_name in
  Hashtbl.iter by_uid ~f:(fun l ->
      if tracked l.uid then
        let shared =
          List.exists l.include_dirs ~f:(fun d ->
              List.exists (Hashtbl.find_multi directories d) ~f:(fun uid ->
                  not (String.equal uid l.uid)))
        in
        let cmis =
          List.map l.include_dirs ~f:(fun dir ->
              let units = cmis_in dir in
              Set.iter units ~f:(fun unit ->
                  Hashtbl.add_multi cmi_dirs ~key:unit ~data:dir;
                  if shared then Hash_set.add shared_cmis unit);
              units)
          |> Set.union_list (module String)
        in
        let definitions =
          if shared then (
            let info = archive l.uid in
            List.iter info.interfaces ~f:(fun u ->
                if Set.mem cmis u then Hashtbl.add_multi interface_candidates ~key:u ~data:l.uid);
            info.definitions)
          else Set.to_list cmis
        in
        List.iter definitions ~f:(fun u -> Hashtbl.add_multi owners ~key:u ~data:l.uid));
  let known_owners unit dir =
    let peers =
      List.dedup_and_sort (Hashtbl.find_multi directories dir) ~compare:String.compare
      |> List.filter ~f:(fun uid -> not (List.is_empty (archive uid).definitions))
    in
    let definitions =
      List.filter peers ~f:(fun uid -> List.mem (archive uid).definitions unit ~equal:String.equal)
    in
    let importers = Hashtbl.find_multi interface_candidates unit in
    let compiler_peer = List.find peers ~f:(fun uid -> String.equal (name uid) compiler_root) in
    let compiler_owner =
      (* OCaml's Makefile includes [parsing/parsetree.mli] in [ocamlcommon_SOURCES]. *)
      if String.equal unit "Parsetree" then
        match (compiler_libs_dir, compiler_peer) with
        | Known canonical_dir, Some uid
          when Option.equal String.equal (Some canonical_dir) (realpath dir) ->
            `Owner uid
        | Lookup_failed, Some _ -> `Lookup_failed
        | (Unconfigured | Known _ | Lookup_failed), _ -> `None
      else `None
    in
    match (definitions, compiler_owner, peers) with
    | (_ :: _ as definitions), _, _ -> Some definitions
    | [], `Owner uid, _ -> Some [ uid ]
    | [], `Lookup_failed, _ -> None
    | [], `None, [ uid ] when List.mem importers uid ~equal:String.equal -> Some [ uid ]
    | [], `None, _ -> refuse_interface_owner ~fail ~name unit peers
  in
  let interface_cache = Hashtbl.create (module String) in
  fun unit ->
    if Hash_set.mem shared_cmis unit then
      Hashtbl.find_or_add interface_cache unit ~default:(fun () ->
          let dirs =
            List.dedup_and_sort (Hashtbl.find_multi cmi_dirs unit) ~compare:String.compare
          in
          match dirs with
          | [ dir ] -> known_owners unit dir
          | _ ->
              let peers = List.concat_map dirs ~f:(Hashtbl.find_multi directories) in
              refuse_interface_owner ~fail ~name unit peers)
    else Some (Hashtbl.find_multi owners unit)

(* {1 Stanzas} *)

type kind = Library | Executables

type stanza = {
  dir : string;
  kind : kind;
  name : string;  (** the library name, or the first executable name *)
  form : Sexp.t;
}

let declaring_heads = [ "library"; "executable"; "executables"; "test"; "tests" ]

let rec collect_stanzas ~fail:sink ~dir forms =
  let (module F : FAIL) = sink in
  let open F in
  List.concat_map forms ~f:(fun form ->
      match form with
      | Sexp.List (Sexp.Atom "subdir" :: Sexp.Atom sub :: body) ->
          collect_stanzas ~fail:sink ~dir:(Scan.in_subdir dir sub) body
      | Sexp.List (Sexp.Atom head :: _) when List.mem declaring_heads head ~equal:String.equal -> (
          let kind = if String.equal head "library" then Library else Executables in
          match Scan.names_of form with
          | name :: _ -> [ { dir; kind; name; form } ]
          | [] ->
              fail "%s/dune: a %s stanza without a name" dir head;
              [])
      | Sexp.List (Sexp.Atom (("include" | "dynamic_include") as head) :: _) ->
          (* The stanzas behind it live in a file this check does not read. *)
          fail "%s/dune: an %s stanza, whose stanzas this check cannot read" dir head;
          []
      | Sexp.List (Sexp.Atom head :: _) ->
          if Option.is_some (Scan.field form "libraries") then
            fail "%s/dune: a %s stanza carries a libraries field" dir head;
          []
      | _ -> [])

let object_dir ~workspace_root s =
  let leaf =
    match s.kind with Library -> "." ^ s.name ^ ".objs" | Executables -> "." ^ s.name ^ ".eobjs"
  in
  String.concat ~sep:"/" [ workspace_root; s.dir; leaf; "byte" ]

let conditional s =
  Option.is_some (Scan.field s.form "enabled_if") || Option.is_some (Scan.field s.form "optional")

let public_names s =
  match Scan.field s.form "public_name" with Some [ Sexp.Atom public ] -> [ public ] | _ -> []

type declared = Plain of string | Re_exported of string

(* The stanza's declarations, with [select] resolved: the first arm whose positive libraries all
   resolve and whose [!]-negated ones do not, as dune picks it. *)
let declarations ~fail:(module F : FAIL) ~available s =
  let open F in
  let where = Printf.sprintf "%s/dune (%s)" s.dir s.name in
  Option.value (Scan.field s.form "libraries") ~default:[]
  |> List.concat_map ~f:(function
    | Sexp.Atom a when String.is_substring a ~substring:"%{" ->
        fail "%s: a pform in libraries: %s" where a;
        []
    | Sexp.Atom a -> [ Plain a ]
    | Sexp.List [ Sexp.Atom "re_export"; Sexp.Atom a ] -> [ Re_exported a ]
    | Sexp.List (Sexp.Atom "select" :: Sexp.Atom _ :: Sexp.Atom "from" :: arms) as form -> (
        let parsed =
          List.map arms ~f:(function
            | Sexp.List terms -> (
                let condition, rest =
                  List.split_while terms ~f:(fun t -> not (Sexp.equal t (Sexp.Atom "->")))
                in
                match rest with
                | [ Sexp.Atom "->"; Sexp.Atom _ ]
                  when List.for_all condition ~f:(function Sexp.Atom _ -> true | _ -> false) ->
                    Some (List.concat_map condition ~f:Scan.atoms)
                | _ -> None)
            | _ -> None)
        in
        if List.exists parsed ~f:Option.is_none then (
          fail "%s: a select arm outside the recognised forms: %s" where (Sexp.to_string form);
          [])
        else
          let holds condition =
            List.for_all condition ~f:(fun l ->
                match String.chop_prefix l ~prefix:"!" with
                | Some negated -> not (available negated)
                | None -> available l)
          in
          match List.find (List.filter_opt parsed) ~f:holds with
          | Some condition ->
              List.filter_map condition ~f:(fun l ->
                  if String.is_prefix l ~prefix:"!" then None else Some (Plain l))
          | None ->
              fail "%s: no select arm holds" where;
              [])
    | form ->
        fail "%s: a libraries element outside the recognised forms: %s" where (Sexp.to_string form);
        [])

type references =
  | Missing_dir
  | No_typed_trees
  | Unreadable_typed_tree of string
  | Units of Set.M(String).t

let referenced_units dir =
  match Stdlib.Sys.readdir dir with
  | exception Sys_error _ -> Missing_dir
  | files -> (
      let annots =
        Array.to_list files
        |> List.filter ~f:(fun f ->
            String.is_suffix f ~suffix:".cmt" || String.is_suffix f ~suffix:".cmti")
        |> List.sort ~compare:String.compare
      in
      if List.is_empty annots then No_typed_trees
      else
        match
          List.fold_result annots
            ~init:(Set.empty (module String))
            ~f:(fun acc f ->
              match Cmt_references.referenced_units (dir ^ "/" ^ f) with
              | Ok units -> Ok (Set.union acc (Set.of_list (module String) units))
              | Error e -> Error e)
        with
        | Ok units -> Units units
        | Error e -> Unreadable_typed_tree e)

type population = Compiler_reaching of string list | Test_support
type finding = { stanza : stanza; library : string; population : population }

(* An exemption row is earned while the check would report its declaration without it. *)
let earned findings (dir, name, library, _reason) =
  List.exists findings ~f:(fun f ->
      String.equal f.stanza.dir dir && String.equal f.stanza.name name
      && String.equal f.library library)

(* What the check knows of the libraries, built from the descriptions and the dune files. *)
type world = {
  workspace_root : string;
  resolve : string -> library option;
  available : string -> bool;
  population_of : string -> population option;
  owners : string -> string list option;
  rewriters : Set.M(String).t;
}

type verdict = Inactive | Refused | Checked of finding list

(* One stanza's verdict. Refusals are recorded through [fail]. *)
let judge ~fail:sink ?(read_references = referenced_units) w s =
  let (module F : FAIL) = sink in
  let open F in
  let objdir = object_dir ~workspace_root:w.workspace_root s in
  let candidates =
    declarations ~fail:sink ~available:w.available s
    |> List.filter_map ~f:(function
      | Re_exported _ -> None
      | Plain name when Set.mem w.rewriters name -> None
      | Plain name -> (
          match w.resolve name with
          | None ->
              if not (conditional s) then
                fail "%s/dune (%s): the declared library %s resolves to nothing" s.dir s.name name;
              None
          | Some l ->
              Option.map (w.population_of l.uid) ~f:(fun population -> (name, l.uid, population))))
  in
  match read_references objdir with
  | Missing_dir ->
      if conditional s then Inactive
      else (
        fail "%s/dune (%s): no object directory %s" s.dir s.name objdir;
        Refused)
  | No_typed_trees ->
      fail "%s/dune (%s): object directory %s holds no .cmt or .cmti" s.dir s.name objdir;
      Refused
  | Unreadable_typed_tree e ->
      fail "%s/dune (%s): unreadable typed tree: %s" s.dir s.name e;
      Refused
  | Units units -> (
      if List.is_empty candidates then Checked []
      else
        match List.map (Set.to_list units) ~f:w.owners |> Option.all with
        | None -> Refused
        | Some owners ->
            let referenced_owners = Set.of_list (module String) (List.concat owners) in
            Checked
              (List.filter_map candidates ~f:(fun (name, uid, population) ->
                   if Set.mem referenced_owners uid then None
                   else Some { stanza = s; library = name; population })))

(* A findlib name dune resolves to a library of another name ([ctypes.foreign] is [ctypes-foreign])
   is bound to what its probe library requires. *)
let bind_probed ~fail:(module F : FAIL) ~by_uid ~by_name ~probed unresolved =
  let open F in
  List.iteri unresolved ~f:(fun i name ->
      if not (Hashtbl.mem by_name name) then
        match List.find probed ~f:(fun l -> String.equal l.lib_name (probe_name i)) with
        | None -> ()
        | Some probe -> (
            match List.filter_map probe.requires ~f:(Hashtbl.find by_uid) with
            | [ l ] -> Hashtbl.set by_name ~key:name ~data:l
            | _ -> fail "probe: %s resolves to no single library" name))

(* {1 Controls} -- each refusal format, run against synthetic input and asserted by exact format
   string. *)

let refused_with ?quiet ~format f = Refusals.refused_with ?quiet ~source:manifest_source ~format f

let shared_directory_control ~dune ~ocamlc ~findlib ~objinfo =
  let definer_name = "ucd_shared_fixture.definer" in
  let importer_name = "ucd_shared_fixture.importer" in
  let unit = "Ucd_shared_types" in
  let caller_name = "ucd_direct_use" in
  let tag = "shared-fixture" in
  let root =
    probe_project ~tag
      (Printf.sprintf "(library (name %s) (modules %s) (libraries %s))\n%s" caller_name caller_name
         definer_name (probe_stanzas [ importer_name ]))
  in
  let packages = root ^ "/findlib" in
  let shared = packages ^ "/ucd_shared_fixture" in
  List.iter [ packages; shared ] ~f:(fun dir -> Unix.mkdir dir 0o755);
  let write file data = Out_channel.write_all (shared ^ "/" ^ file) ~data in
  write "META"
    (Printf.sprintf
       {|package "definer" (
  requires = "%s"
  archive(byte) = "ucd_definer.cma"
)
package "importer" (
  requires = "%s"
  archive(byte) = "ucd_importer.cma"
)
|}
       compiler_root compiler_root);
  (* The definer ships the .cmi without an archive unit or any import of it. *)
  write "ucd_shared_types.mli" "type t\n";
  write "ucd_definer.ml" "let marker = ()\n";
  write "ucd_importer.ml" ("type t = " ^ unit ^ ".t\n");
  Out_channel.write_all (root ^ "/" ^ caller_name ^ ".ml") ~data:("type t = " ^ unit ^ ".t\n");
  let checked_command ~exe ?cwd ?env args =
    let ((status, _, _) as result) =
      Fresh_process.run ~exe ?cwd ?env ~temp_dir:(Lazy.force temp_root) args
    in
    match status with
    | WEXITED 0 -> ()
    | _ ->
        Fresh_process.report ~label:"shared-directory findlib fixture" result;
        failwith "could not build the shared-directory findlib fixture"
  in
  List.iter
    [
      [ "-c"; "ucd_shared_types.mli"; "ucd_definer.ml"; "ucd_importer.ml" ];
      [ "-a"; "-o"; "ucd_definer.cma"; "ucd_definer.cmo" ];
      [ "-a"; "-o"; "ucd_importer.cma"; "ucd_importer.cmo" ];
    ]
    ~f:(fun args -> checked_command ~exe:ocamlc ~cwd:shared args);
  let env =
    Fresh_process.nested_dune_environment ()
    |> Array.filter ~f:(fun binding -> not (String.is_prefix binding ~prefix:"OCAMLPATH="))
    |> Array.to_list
    |> List.cons ("OCAMLPATH=" ^ packages)
    |> Array.of_list
  in
  let description, messages =
    Refusals.collect_refusals (fun ~fail -> run_describe ~fail ~dune ~env ~root ~tag)
  in
  let text, build_dir =
    match (description, messages) with
    | Some result, [] -> result
    | _ -> failwith "could not describe the shared-directory findlib fixture"
  in
  checked_command ~exe:dune ~env
    [ "build"; "--root"; root; "--build-dir"; build_dir; "-j"; "1"; "@check" ];
  let workspace_root = build_dir ^ "/default" in
  let libraries, parse_refusals =
    Refusals.collect_refusals (fun ~fail -> read_description ~fail ~workspace_root ~build_dir text)
  in
  let resolve name = List.find libraries ~f:(fun l -> String.equal l.lib_name name) in
  let definer = Option.value_exn (resolve definer_name) in
  let importer = Option.value_exn (resolve importer_name) in
  let by_uid =
    List.map libraries ~f:(fun l -> (l.uid, l)) |> Hashtbl.of_alist_exn (module String)
  in
  let population_of uid =
    Option.map (reach_path by_uid uid) ~f:(fun path -> Compiler_reaching path)
  in
  let archive_of ~fail l = shared_units ~fail ~env ~findlib ~objinfo l in
  let (definer_archive, importer_archive), archive_refusals =
    Refusals.collect_refusals (fun ~fail -> (archive_of ~fail definer, archive_of ~fail importer))
  in
  let imports archive = List.mem archive.interfaces unit ~equal:String.equal in
  let fixture_metadata =
    match (parse_refusals, archive_refusals) with
    | [], [] ->
        (not (depends_on by_uid importer.uid definer.uid))
        && Option.is_some (population_of definer.uid)
        && Option.is_some (population_of importer.uid)
        && List.mem definer_archive.definitions "Ucd_definer" ~equal:String.equal
        && (not (List.mem definer_archive.definitions unit ~equal:String.equal))
        && (not (List.mem importer_archive.definitions unit ~equal:String.equal))
        && (not (imports definer_archive))
        && imports importer_archive
    | _ -> false
  in
  p_exists "the findlib importer reads a co-located interface with no requires path to its definer"
    importer.include_dirs ~f:(fun dir ->
      fixture_metadata
      && List.mem definer.include_dirs dir ~equal:String.equal
      && Option.value_map (cmi_units dir) ~default:false ~f:(fun units ->
          List.mem units unit ~equal:String.equal));
  let stanza =
    match
      Refusals.collect_refusals (fun ~fail ->
          collect_stanzas ~fail ~dir:"" (Scan.stanzas (In_channel.read_all (root ^ "/dune"))))
    with
    | stanzas, [] -> List.find_exn stanzas ~f:(fun s -> String.equal s.name caller_name)
    | _ -> failwith "could not read the shared-directory fixture stanzas"
  in
  let verdict = ref Inactive in
  let refused =
    refused_with ~format:"interface-only unit %s: no unique archive owner among [%s]" (fun ~fail ->
        let owners =
          library_owners ~fail ~cmi_units ~archive_of:(archive_of ~fail)
            ~tracked:(fun uid -> Option.is_some (population_of uid))
            by_uid
        in
        let w =
          {
            workspace_root;
            resolve;
            available = (fun name -> Option.is_some (resolve name));
            population_of;
            owners;
            rewriters = Set.empty (module String);
          }
        in
        verdict := judge ~fail w stanza)
  in
  let refused_stanza =
    match !verdict with
    | Refused -> true
    | Inactive -> false
    | Checked findings ->
        eprintf "shared-directory fixture reported unused: [%s]\n"
          (String.concat ~sep:", " (List.map findings ~f:(fun finding -> finding.library)));
        false
  in
  p "the findlib fixture refuses the stanza that declares the interface's possible definer"
    (refused && refused_stanza)

let controls ~dune ~objinfo ~tool_stderr =
  let stanza_of text =
    let stanzas, messages =
      Refusals.collect_refusals (fun ~fail ->
          collect_stanzas ~fail ~dir:"synthetic" (Scan.stanzas text))
    in
    match (stanzas, messages) with
    | [ s ], [] -> s
    | _ -> failwith "a control stanza must be one stanza"
  in
  let empty_dir = temp "ucd-control-empty" in
  let corrupt_dir = temp "ucd-control-corrupt" in
  let compiler_where_dir = temp "ucd-control-where" in
  let compiler_where_libs = compiler_where_dir ^ "/compiler-libs" in
  let file_where_dir = temp "ucd-control-where-file" in
  List.iter [ empty_dir; corrupt_dir; compiler_where_dir; compiler_where_libs; file_where_dir ]
    ~f:(fun d -> Unix.mkdir d 0o755);
  Out_channel.write_all (corrupt_dir ^ "/m.cmt") ~data:"not a cmt";
  Out_channel.write_all (file_where_dir ^ "/compiler-libs") ~data:"not a directory";
  p "an unreadable archive is refused"
    (refused_with ~format:"archive %s: could not inspect (%s)" (fun ~fail ->
         ignore
           (archive_units ~fail ~stderr:tool_stderr ~objinfo (empty_dir ^ "/missing.cma")
             : archive_info)));
  p "an archive tool producing no unit definitions is refused"
    (refused_with ~format:"archive %s: no recognised unit definitions" (fun ~fail ->
         ignore (archive_units ~fail ~stderr:tool_stderr ~objinfo:dune "--version" : archive_info)));
  p "malformed archive interface entries are refused"
    (refused_with ~format:"archive %s: malformed interface import" (fun ~fail ->
         ignore
           (read_archive ~fail ~archive:"control"
              "Unit name: Defined\nInterfaces imported:\n\tbad\tTypes_only\n"
             : archive_info)));
  let shared =
    { lib_name = "missing"; uid = "missing"; local = false; requires = []; include_dirs = [] }
  in
  p "a failed archive query is refused"
    (refused_with ~format:"archive query for %s: %s" (fun ~fail ->
         ignore
           (shared_units ~fail ~stderr:tool_stderr ~findlib:dune ~objinfo shared : archive_info)));
  p "a shared local library is refused"
    (refused_with ~format:"shared include directory: cannot resolve local archives for %s"
       (fun ~fail ->
         ignore
           (shared_units ~fail ~findlib:dune ~objinfo { shared with local = true } : archive_info)));
  let w =
    {
      workspace_root = temp "ucd-control-root";
      resolve = (fun _ -> None);
      available = (fun _ -> false);
      population_of = (fun _ -> None);
      owners = (fun _ -> Some []);
      rewriters = Set.empty (module String);
    }
  in
  (let library name requires dir =
     { lib_name = name; uid = name; local = false; requires; include_dirs = [ dir ] }
   in
   let unit = "Shared_types" in
   let fixture ~fail ?compiler_libs_dir cmi_units entries =
     let by_uid =
       List.map entries ~f:(fun (l, _) -> (l.uid, l)) |> Hashtbl.of_alist_exn (module String)
     in
     let archive_of l =
       List.find_exn entries ~f:(fun (peer, _) -> String.equal l.uid peer.uid) |> snd
     in
     let population_of uid =
       Option.map (reach_path by_uid uid) ~f:(fun path -> Compiler_reaching path)
     in
     {
       w with
       resolve = Hashtbl.find by_uid;
       population_of;
       owners =
         library_owners ~fail ?compiler_libs_dir ~cmi_units ~archive_of
           ~tracked:(fun uid -> Option.is_some (population_of uid))
           by_uid;
     }
   in
   let shared_fixture ~fail ~owner_requires ~owner_definitions ~downstream_owner =
     let owner = library "owner" owner_requires "/shared" in
     let bridge = library "bridge" [ owner.uid ] "/bridge" in
     let consumer_requires =
       if downstream_owner then [ compiler_root ] else [ bridge.uid; compiler_root ]
     in
     let consumer = library "consumer" consumer_requires "/shared" in
     let owner =
       if downstream_owner then { owner with requires = consumer.uid :: owner.requires } else owner
     in
     let cmi_units dir =
       if String.equal dir "/shared" then Some ("Consumer" :: unit :: owner_definitions) else None
     in
     fixture ~fail cmi_units
       [
         ( owner,
           {
             definitions = owner_definitions;
             interfaces = (if downstream_owner then [ unit ] else []);
           } );
         (bridge, empty_archive);
         (consumer, { definitions = [ "Consumer" ]; interfaces = [ unit ] });
       ]
   in
   let read_references _ = Units (Set.singleton (module String) unit) in
   let stanza = stanza_of "(library (name direct_use) (libraries owner))" in
   let refuses_stanza make_world =
     let verdict = ref Inactive in
     let refused =
       refused_with ~format:"interface-only unit %s: no unique archive owner among [%s]"
         (fun ~fail -> verdict := judge ~fail ~read_references (make_world ~fail) stanza)
     in
     refused && match !verdict with Refused -> true | _ -> false
   in
   p "a consumer-only interface import refuses the stanza that declares its possible owner"
     (refuses_stanza
        (shared_fixture ~owner_requires:[ compiler_root ] ~owner_definitions:[ "Owner" ]
           ~downstream_owner:false));
   p "a downstream importer could itself supply the shared interface"
     (refuses_stanza
        (shared_fixture ~owner_requires:[ compiler_root ] ~owner_definitions:[ "Owner" ]
           ~downstream_owner:true));
   let first =
     [
       (library "owner" [ compiler_root ] "/first", { definitions = [ "Owner" ]; interfaces = [] });
       ( library "first_use" [ compiler_root ] "/first",
         { definitions = [ "First_use" ]; interfaces = [ unit ] } );
     ]
   in
   p_all "an exact definition in another directory cannot settle a same-named interface"
     [
       [
         ( library "second_use" [ compiler_root ] "/second",
           { definitions = [ "Second_use" ]; interfaces = [ unit ] } );
         (library "other" [] "/second", { definitions = [ unit ]; interfaces = [] });
       ];
       [
         ( library "standalone" [ compiler_root ] "/second",
           { definitions = [ unit ]; interfaces = [] } );
       ];
     ]
     ~f:(fun second ->
       refuses_stanza (fun ~fail -> fixture ~fail (fun _ -> Some [ unit ]) (first @ second)));
   p "a sole archive that never imports the interface leaves ownership unresolved"
     (refuses_stanza (fun ~fail ->
          fixture ~fail
            (fun _ -> Some [ unit ])
            [
              ( library "owner" [ compiler_root ] "/shared",
                { definitions = [ "Owner" ]; interfaces = [] } );
              (library "archive_less" [] "/shared", empty_archive);
            ]));
   let compiler_world ~fail ~compiler_libs_dir dir =
     let parsetree = "Parsetree" in
     fixture ~fail ~compiler_libs_dir
       (fun _ -> Some [ parsetree ])
       [
         (library compiler_root [] dir, { definitions = [ "Common" ]; interfaces = [ parsetree ] });
         ( library "toplevel" [ compiler_root ] dir,
           { definitions = [ "Toplevel" ]; interfaces = [ parsetree ] } );
       ]
   in
   let compiler_fixture ~fail dir =
     let compiler_libs_dir =
       resolve_compiler_libs_dir ~fail ~ocamlc:"ocamlc" (compiler_where_dir ^ "\n")
     in
     (compiler_world ~fail ~compiler_libs_dir dir).owners "Parsetree"
   in
   p "the compiler's own Parsetree belongs to compiler-libs.common"
     (let owner, messages =
        Refusals.collect_refusals (fun ~fail -> compiler_fixture ~fail compiler_where_libs)
      in
      (match messages with [] -> true | _ :: _ -> false)
      && Option.equal (List.equal String.equal) owner (Some [ compiler_root ]));
   p "compiler-libs.common does not get Parsetree from a different directory"
     (refused_with ~format:"interface-only unit %s: no unique archive owner among [%s]"
        (fun ~fail -> ignore (compiler_fixture ~fail corrupt_dir : string list option)));
   let parsetree_stanza =
     stanza_of (Printf.sprintf "(library (name uses_parsetree) (libraries %s))" compiler_root)
   in
   let read_parsetree _ = Units (Set.singleton (module String) "Parsetree") in
   let refuses_compiler_lookup ~format lookup =
     let verdict = ref Inactive in
     let refused =
       refused_with ~format (fun ~fail ->
           let compiler_libs_dir = lookup ~fail in
           let w = compiler_world ~fail ~compiler_libs_dir compiler_where_libs in
           verdict := judge ~fail ~read_references:read_parsetree w parsetree_stanza)
     in
     refused && match !verdict with Refused -> true | _ -> false
   in
   p "a failing ocamlc -where lookup refuses Parsetree attribution as a lookup failure"
     (refuses_compiler_lookup ~format:"failed compiler directory lookup (%s -where): %s"
        (fun ~fail -> lookup_compiler_libs_dir ~fail ~stderr:tool_stderr ~ocamlc:dune ()));
   p_all
     "a relative or empty ocamlc -where result refuses Parsetree attribution as a lookup failure"
     [ (false, "relative/ocaml\n"); (false, "   \n"); (true, "C:ocaml\n"); (true, "\\ocaml\n") ]
     ~f:(fun (win32, raw) ->
       refuses_compiler_lookup ~format:"relative or empty compiler directory from %s -where: %S"
         (fun ~fail -> resolve_compiler_libs_dir ~fail ~win32 ~ocamlc:"ocamlc" raw));
   p_all
     "an unusable compiler-libs directory under ocamlc -where refuses Parsetree attribution as a \
      lookup failure"
     [ empty_dir ^ "\n"; file_where_dir ^ "\n" ]
     ~f:(fun raw ->
       refuses_compiler_lookup ~format:"unusable compiler-libs directory from %s -where: %s"
         (fun ~fail -> resolve_compiler_libs_dir ~fail ~ocamlc:"ocamlc" raw));
   let owner_is ~owner_requires ~owner_definitions expected =
     let known_owner, messages =
       Refusals.collect_refusals (fun ~fail ->
           let w =
             shared_fixture ~fail ~owner_requires ~owner_definitions ~downstream_owner:false
           in
           w.owners unit)
     in
     (match messages with [] -> true | _ :: _ -> false)
     && Option.equal (List.equal String.equal) known_owner (Some [ expected ])
   in
   p "a shared dependency's archive definition takes precedence over interface imports"
     (owner_is ~owner_requires:[] ~owner_definitions:[ "Owner"; unit ] "owner");
   p "a co-located archive-less dependency leaves the sole importer as owner"
     (owner_is ~owner_requires:[ compiler_root ] ~owner_definitions:[] "consumer"));
  let present_references _ = Units (Set.empty (module String)) in
  let judged ?read_references text ~fail =
    ignore (judge ~fail ?read_references w (stanza_of text) : verdict)
  in
  let csexp_cases =
    [
      ("(3:abc", "csexp: an unclosed list");
      ("12", "csexp: an atom length without its ':'");
      ("(5:ab)", "csexp: an atom runs past the end");
      ("(x)", "csexp: unexpected byte %C at %d");
      ("()3:abc)", "csexp: an unbalanced ')'");
    ]
  in
  p_all
    "the csexp reader refuses an unclosed list, a bare length, a short atom, a stray byte and a \
     stray ')'"
    csexp_cases ~f:(fun (text, format) ->
      refused_with ~format (fun ~fail -> ignore (parse_csexp ~fail text : Sexp.t list option)));
  p "a description that is not one list of entries is refused"
    (refused_with ~format:"describe: not one list of entries" (fun ~fail ->
         ignore (read_description ~fail ~workspace_root:"." ~build_dir:"/b" "4:atom" : library list)));
  p "a description entry of an unknown head is refused"
    (refused_with ~format:"describe: an entry outside the recognised forms: %s" (fun ~fail ->
         ignore
           (read_description ~fail ~workspace_root:"." ~build_dir:"/b" "((5:frobs))" : library list)));
  let library extra =
    Printf.sprintf
      "((7:library(%s(4:name1:x)(3:uid1:u)(5:local4:true)(8:requires())(12:include_dirs()))))" extra
  in
  p "the control library description itself is read"
    (Refusals.accepted (fun ~fail ->
         ignore
           (read_description ~fail ~workspace_root:"." ~build_dir:"/b" (library "") : library list)));
  p "a library field outside the recognised forms is refused"
    (refused_with ~format:"describe: a library field outside the recognised forms: %s" (fun ~fail ->
         ignore
           (read_description ~fail ~workspace_root:"." ~build_dir:"/b" (library "(4:kind3:ppx)")
             : library list)));
  p "a library path in a context other than default is refused"
    (refused_with ~format:"describe: a path in a context other than default: %s" (fun ~fail ->
         ignore
           (read_description ~fail ~workspace_root:"." ~build_dir:"/b"
              "((7:library((4:name1:x)(3:uid1:u)(5:local4:true)(8:requires())(12:include_dirs(7:/b/cc/x)))))"
             : library list)));
  p "a library without its uid is refused"
    (refused_with ~format:"describe: a library without an atom %s" (fun ~fail ->
         ignore
           (read_description ~fail ~workspace_root:"." ~build_dir:"/b"
              "((7:library((4:name1:x)(5:local4:true)(8:requires())(12:include_dirs()))))"
             : library list)));
  p "a library whose requires holds a list is refused"
    (refused_with ~format:"describe: a library's %s holds a list" (fun ~fail ->
         ignore
           (read_description ~fail ~workspace_root:"." ~build_dir:"/b"
              "((7:library((4:name1:x)(3:uid1:u)(5:local4:true)(8:requires((1:a)))(12:include_dirs()))))"
             : library list)));
  p "a library without its requires list is refused"
    (refused_with ~format:"describe: a library without a %s list" (fun ~fail ->
         ignore
           (read_description ~fail ~workspace_root:"." ~build_dir:"/b"
              "((7:library((4:name1:x)(3:uid1:u)(5:local4:true)(12:include_dirs()))))"
             : library list)));
  p "a stanza without a name is refused"
    (refused_with ~format:"%s/dune: a %s stanza without a name" (fun ~fail ->
         ignore
           (collect_stanzas ~fail ~dir:"synthetic" (Scan.stanzas "(library (modules a))")
             : stanza list)));
  p "another stanza carrying a libraries field is refused"
    (refused_with ~format:"%s/dune: a %s stanza carries a libraries field" (fun ~fail ->
         ignore
           (collect_stanzas ~fail ~dir:"synthetic" (Scan.stanzas "(frob (libraries a))")
             : stanza list)));
  p "an include stanza, hiding stanzas in a file not read, is refused"
    (refused_with ~format:"%s/dune: an %s stanza, whose stanzas this check cannot read"
       (fun ~fail ->
         ignore
           (collect_stanzas ~fail ~dir:"synthetic" (Scan.stanzas "(include dune.inc)")
             : stanza list)));
  (let stanza = stanza_of "(library (name a) (libraries b))" in
   let row = ("synthetic", "a", "b", "a control row") in
   let finding library = { stanza; library; population = Compiler_reaching [ library ] } in
   p "an exemption row is earned while its declaration would be reported"
     (earned [ finding "b" ] row);
   p_none "an exemption row whose declaration is used, or gone, is no longer earned"
     [ []; [ finding "c" ] ]
     ~f:(fun findings -> earned findings row));
  p "a pform in libraries is refused"
    (refused_with ~format:"%s: a pform in libraries: %s"
       (judged ~read_references:present_references "(library (name a) (libraries %{x}))"));
  p "a libraries element of another form is refused"
    (refused_with ~format:"%s: a libraries element outside the recognised forms: %s"
       (judged ~read_references:present_references "(library (name a) (libraries (frob x)))"));
  p "a select arm outside the recognised forms is refused"
    (refused_with ~format:"%s: a select arm outside the recognised forms: %s"
       (judged ~read_references:present_references
          "(library (name a) (libraries (select a.ml from (x -> a.x.ml y))))"));
  p "a select with no arm that holds is refused"
    (refused_with ~format:"%s: no select arm holds"
       (judged ~read_references:present_references
          "(library (name a) (libraries (select a.ml from (x -> a.x.ml))))"));
  p "a declared name nothing resolves is refused"
    (refused_with ~format:"%s/dune (%s): the declared library %s resolves to nothing"
       (judged ~read_references:present_references "(library (name a) (libraries nowhere))"));
  p "a stanza with no object directory and no enabled_if is refused"
    (refused_with ~format:"%s/dune (%s): no object directory %s" (judged "(library (name a))"));
  p "a stanza with no object directory under enabled_if is inactive, not refused"
    (Refusals.accepted (judged "(library (name a) (enabled_if false))"));
  p "an object directory holding no typed tree is refused"
    (refused_with ~format:"%s/dune (%s): object directory %s holds no .cmt or .cmti"
       (judged ~read_references:(fun _ -> referenced_units empty_dir) "(library (name a))"));
  p "an object directory holding an unreadable typed tree is refused"
    (refused_with ~format:"%s/dune (%s): unreadable typed tree: %s"
       (judged ~read_references:(fun _ -> referenced_units corrupt_dir) "(library (name a))"));
  p "a description dune refuses to produce is refused"
    (refused_with ~format:"dune describe workspace of %s did not exit 0" (fun ~fail ->
         ignore
           (run_describe ~fail ~dune
              ~env:(Fresh_process.nested_dune_environment ())
              ~root:(probe_project ~tag:"control-bad" "(library")
              ~tag:"control-bad"
             : (string * string) option)));
  (let lib uid = { lib_name = uid; uid; local = false; requires = []; include_dirs = [] } in
   p_all "a probe resolving to zero or multiple libraries is refused"
     [ []; [ "u1"; "u2" ] ]
     ~f:(fun requires ->
       let by_uid =
         List.map [ lib "u1"; lib "u2" ] ~f:(fun l -> (l.uid, l))
         |> Hashtbl.of_alist_exn (module String)
       in
       let by_name = Hashtbl.create (module String) in
       let probed =
         [ { lib_name = probe_name 0; uid = "probe"; local = true; requires; include_dirs = [] } ]
       in
       refused_with ~format:"probe: %s resolves to no single library" (fun ~fail ->
           bind_probed ~fail ~by_uid ~by_name ~probed [ "alias_lib" ])));
  p
    "a control asserting one refusal format rejects another refusal whose arguments contain its \
     text"
    (not
       (refused_with ~quiet:true ~format:"%s: no select arm holds"
          (judged ~read_references:present_references
             "(library (name a) (libraries (no select arm holds)))")))

let () =
  Test_utils.set_binary_stdout ();
  let argv = Array.to_list (Test_scan.Scan_argv.expand Stdlib.Sys.argv) in
  let workspace_root, dune, ocamlc, findlib, objinfo, deps =
    match argv with
    | _ :: root :: dune :: ocamlc :: findlib :: objinfo :: deps ->
        (root, dune, ocamlc, findlib, objinfo, deps)
    | _ ->
        failwith
          "usage: unused_compiler_deps WORKSPACE_ROOT DUNE OCAMLC OCAMLFIND OCAMLOBJINFO @DEPS"
  in
  let source_root =
    match Stdlib.Sys.getenv_opt "DUNE_SOURCEROOT" with
    | Some r -> r
    | None -> failwith "DUNE_SOURCEROOT is unset: run this through its dune rule"
  in
  let (), control_stderr =
    Stderr_capture.capture ~temp_dir:(Lazy.force temp_root) (fun () ->
        Out_channel.with_file Stdlib.Filename.null ~f:(fun sink ->
            controls ~dune ~objinfo ~tool_stderr:(Unix.descr_of_out_channel sink)))
  in
  p "the synthetic tool calls leave action stderr empty" (String.is_empty control_stderr);
  let refusals = ref [] in
  let fail : (module FAIL) =
    (module struct
      let fail fmt = Printf.ksprintf (fun msg -> refusals := msg :: !refusals) fmt
    end)
  in
  let compiler_libs_dir = lookup_compiler_libs_dir ~fail ~ocamlc () in
  (match compiler_libs_dir with
  | Known _ -> shared_directory_control ~dune ~ocamlc ~findlib ~objinfo
  | Lookup_failed | Unconfigured -> ());
  let describe ~root ~tag =
    match run_describe ~fail ~dune ~env:(Fresh_process.nested_dune_environment ()) ~root ~tag with
    | None -> []
    | Some (text, build_dir) -> read_description ~fail ~workspace_root ~build_dir text
  in
  let libraries = describe ~root:source_root ~tag:"workspace" in
  let by_uid = Hashtbl.create (module String) in
  let by_name = Hashtbl.create (module String) in
  List.iter libraries ~f:(fun l ->
      Hashtbl.set by_uid ~key:l.uid ~data:l;
      Hashtbl.set by_name ~key:l.lib_name ~data:l);
  p "the workspace description names compiler-libs.common" (Hashtbl.mem by_name compiler_root);
  (* Dune files: every stanza. *)
  let base = Scan.base_dir workspace_root in
  let stanzas =
    List.filter deps ~f:(fun d -> String.equal (Stdlib.Filename.basename d) "dune")
    |> List.sort ~compare:String.compare
    |> List.concat_map ~f:(fun path ->
        let dir = Stdlib.Filename.dirname (Scan.repo_relative base path) in
        let dir = if String.equal dir "." then "" else dir in
        collect_stanzas ~fail ~dir (Scan.stanzas (In_channel.read_all path)))
  in
  let local_libraries =
    List.filter stanzas ~f:(fun s -> match s.kind with Library -> true | Executables -> false)
  in
  let public_of =
    List.concat_map local_libraries ~f:(fun s ->
        List.map (public_names s) ~f:(fun p -> (s.name, p)))
    |> Map.of_alist_reduce (module String) ~f:(fun a _ -> a)
  in
  let local_names =
    List.concat_map local_libraries ~f:(fun s -> s.name :: public_names s)
    |> Set.of_list (module String)
  in
  (* External names no description lists yet, resolved through the probe project. *)
  let unresolved =
    List.concat_map stanzas ~f:(fun s ->
        Option.value_map (Scan.field s.form "libraries") ~default:[]
          ~f:(List.concat_map ~f:Scan.atoms))
    |> List.filter_map ~f:(fun a ->
        let a = Option.value (String.chop_prefix a ~prefix:"!") ~default:a in
        if
          List.mem [ "select"; "from"; "->"; "re_export" ] a ~equal:String.equal
          || String.is_suffix a ~suffix:".ml" || String.is_suffix a ~suffix:".mli"
          || String.is_substring a ~substring:"%{"
          || Set.mem local_names a || Hashtbl.mem by_name a
        then None
        else Some a)
    |> List.dedup_and_sort ~compare:String.compare
  in
  if not (List.is_empty unresolved) then (
    let probed =
      describe ~root:(probe_project ~tag:"probe" (probe_stanzas unresolved)) ~tag:"probe"
    in
    List.iter probed ~f:(fun l ->
        if not l.local then (
          if not (Hashtbl.mem by_uid l.uid) then Hashtbl.set by_uid ~key:l.uid ~data:l;
          if not (Hashtbl.mem by_name l.lib_name) then Hashtbl.set by_name ~key:l.lib_name ~data:l));
    bind_probed ~fail ~by_uid ~by_name ~probed unresolved);
  let resolve name =
    match Hashtbl.find by_name name with
    | Some l -> Some l
    | None -> Option.bind (Map.find public_of name) ~f:(Hashtbl.find by_name)
  in
  let support_uids =
    List.filter_map local_libraries ~f:(fun s ->
        if String.equal s.dir "test/support" || String.is_prefix s.dir ~prefix:"test/support/" then
          let name = Option.value (List.hd (public_names s)) ~default:s.name in
          match resolve name with Some l when l.local -> Some l.uid | _ -> None
        else None)
    |> Set.of_list (module String)
  in
  let reach = Hashtbl.create (module String) in
  let reach_of uid = Hashtbl.find_or_add reach uid ~default:(fun () -> reach_path by_uid uid) in
  let population_of uid =
    match reach_of uid with
    | Some path -> Some (Compiler_reaching path)
    | None -> if Set.mem support_uids uid then Some Test_support else None
  in
  let owners =
    library_owners ~fail ~compiler_libs_dir ~cmi_units
      ~archive_of:(shared_units ~fail ~findlib ~objinfo)
      ~tracked:(fun uid -> Option.is_some (population_of uid))
      by_uid
  in
  let w =
    {
      workspace_root;
      resolve;
      available =
        (fun name ->
          match resolve name with
          | None -> false
          | Some l -> (not l.local) || List.exists l.include_dirs ~f:Stdlib.Sys.file_exists);
      population_of;
      owners;
      (* A rewriter in [libraries] is linked for its registration with the driver -- nothing names
         it, by design -- so a declared local one is exempt by form. *)
      rewriters =
        List.filter local_libraries ~f:(fun s ->
            match Scan.field s.form "kind" with
            | Some (Sexp.Atom ("ppx_rewriter" | "ppx_deriver") :: _)
            | Some (Sexp.List (Sexp.Atom ("ppx_rewriter" | "ppx_deriver") :: _) :: _) ->
                true
            | _ -> false)
        |> List.concat_map ~f:(fun s -> s.name :: public_names s)
        |> Set.of_list (module String);
    }
  in
  let verdicts = List.map stanzas ~f:(fun s -> (s, judge ~fail w s)) in
  let checked =
    List.filter_map verdicts ~f:(fun (s, v) -> match v with Checked _ -> Some s | _ -> None)
  in
  let findings =
    List.concat_map verdicts ~f:(fun (_, v) -> match v with Checked f -> f | _ -> [])
  in
  let inactive =
    List.count verdicts ~f:(fun (_, v) -> match v with Inactive -> true | _ -> false)
  in
  let in_fixtures s = String.equal s.dir fixture_dir in
  let real, planted = List.partition_tf findings ~f:(fun f -> not (in_fixtures f.stanza)) in
  let real_checked = List.filter checked ~f:(Fn.non in_fixtures) in
  let exempted f =
    List.exists exemptions ~f:(fun (dir, name, library, _) ->
        String.equal f.stanza.dir dir && String.equal f.stanza.name name
        && String.equal f.library library)
  in
  eprintf
    "unused_compiler_deps: %d stanzas checked, %d inactive in this build context (not part of the \
     golden)\n"
    (List.length checked) inactive;
  List.iter (List.rev !refusals) ~f:(fun r -> eprintf "refused: %s\n" r);
  let reported = List.filter real ~f:(Fn.non exempted) in
  List.iter reported ~f:(fun f ->
      let reason =
        match f.population with
        | Compiler_reaching path ->
            ", reaching the compiler through " ^ String.concat ~sep:" -> " path
        | Test_support -> ", a test-support library"
      in
      eprintf "unused: %s/dune (%s) declares %s%s\n" f.stanza.dir f.stanza.name f.library reason);
  p_empty "every dune file and the workspace description lie within the recognised forms"
    ~over:stanzas (List.rev !refusals);
  p_all "every exemption row is still earned: its stanza declares the library and uses none of it"
    exemptions ~f:(earned real);
  p_empty
    "no stanza declares a compiler-reaching or test-support library its modules never reference"
    ~over:real_checked reported;
  (* The compiled controls. *)
  let fixture_stanzas =
    List.filter stanzas ~f:in_fixtures
    |> List.map ~f:(fun s -> s.name)
    |> List.sort ~compare:String.compare
  in
  p "the fixture table names exactly the fixture directory's stanzas"
    (List.equal String.equal fixture_stanzas
       (List.map fixture_expectations ~f:fst |> List.sort ~compare:String.compare));
  p_all "every fixture library the check must report is derived as compiler-reaching"
    (List.concat_map compiler_fixture_expectations ~f:snd
    |> List.dedup_and_sort ~compare:String.compare)
    ~f:(fun name -> Option.is_some (Option.bind (resolve name) ~f:(fun l -> reach_of l.uid)));
  p_all "every test-support fixture finding exercises the test-support population"
    (List.concat_map test_support_fixture_expectations ~f:snd) ~f:(fun name ->
      match Option.bind (resolve name) ~f:(fun l -> population_of l.uid) with
      | Some Test_support -> true
      | Some (Compiler_reaching _) | None -> false);
  p_all "every fixture stanza is read and reported for exactly its expected libraries"
    fixture_expectations ~f:(fun (name, expected) ->
      let got =
        List.filter_map planted ~f:(fun f ->
            if String.equal f.stanza.name name then Some f.library else None)
        |> List.sort ~compare:String.compare
      in
      let read = List.exists checked ~f:(fun s -> in_fixtures s && String.equal s.name name) in
      let holds =
        read && List.equal String.equal got (List.sort expected ~compare:String.compare)
      in
      printf "  %s: %s\n" name
        (if not read then "not read"
         else if List.is_empty got then "reported for nothing"
         else "reported for " ^ String.concat ~sep:", " got);
      holds);
  Test_scan.Refusal_control_manifest.print source
