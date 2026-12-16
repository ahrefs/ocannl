open Base
open Stdio

(* Failures go through [Verdict]: reported on both channels, and the run exits nonzero from its
   teardown. A golden-diff test that prints its failures and exits 0 can be `dune promote`d into
   passing, blessing the FAIL text as the expected output (Codex P2, round 10 of PR #343); since a
   nonzero exit means dune never writes the redirected stdout, the same lines go to stderr, where
   they survive to be read (gh-ocannl-601). *)
open Verdict.Claims

(* The dependency set arrives as a `@<path>` response file, because a list that grows with the
   repository does not belong on a Windows command line (gh-ocannl-1748); see
   [Test_scan.Scan_argv]. *)
let argv = Test_scan.Scan_argv.expand Stdlib.Sys.argv

module Config_key_scan = Test_scan.Config_key_scan

(* A lower bound on the config keys the call-site scan finds: a floor, not a count, so that adding a
   key moves nothing (gh-ocannl-1046). There were 120 on 2026-09-25; leave it well below that. *)
let call_site_key_floor = 60

(* The reference file ships with every setting COMMENTED OUT (gh-ocannl-559), so that copying it
   wholesale to an `ocannl_config` states no settings. A commented-out setting is spelled `#key=…`
   with no space after the `#`; prose comments (and the verbatim profile-payload blocks at the end
   of the file) always use `# `, so the two are told apart mechanically. *)
let uncomment line =
  match String.chop_prefix line ~prefix:"#" with
  | Some rest -> (
      match String.lsplit2 rest ~on:'=' with
      | Some (key, _)
        when (not (String.is_empty key))
             && String.for_all key ~f:(fun c ->
                 Char.is_alphanum c || Char.equal '_' c || Char.equal '-' c) ->
          rest
      | _ -> line)
  | None -> line

(* Each setting [lines] state or document, as [(key, value)]: the key as the configuration reader
   spells it, the value the text after its first [=] as written, blanks included -- a row copied
   into an [ocannl_config] keeps them, and which are significant is each reader's to say. *)
let settings_of_lines lines =
  lines
  |> List.map ~f:(fun line -> uncomment (String.lstrip line))
  |> List.filter_map ~f:(fun line ->
      if
        String.is_empty line || String.is_prefix ~prefix:"#" line
        || String.is_prefix ~prefix:"~~" line
      then None
      else
        match String.lsplit2 line ~on:'=' with
        | Some (key, value) ->
            let key =
              String.lowercase
              @@ String.strip ~drop:(fun c -> Char.equal '-' c || Char.equal ' ' c) key
            in
            let key =
              if String.is_prefix key ~prefix:"ocannl" then
                String.drop_prefix key 6 |> String.strip ~drop:(Char.equal '_')
              else key
            in
            if String.is_empty key then None else Some (key, value)
        | None -> None)

let reference_settings filename = settings_of_lines (In_channel.read_lines filename)

let extract_keys filename =
  reference_settings filename |> List.map ~f:fst |> Set.of_list (module String)

(* The wrong-value control of check 10 (its rule runs it beside the plain run and requires exit 1):
   every check runs over the same inputs, but check 10 reads the reference's lines followed by these
   raw rows, through the same [settings_of_lines], so each must be refused by name -- which
   [test_config_consistency_drifted.expected] pins. One wrong value per way a row can differ from
   its default: another literal, a case change, a trailing blank, a leading blank, and the unset
   default given a blank. *)
let drift_lines =
  [
    "#default_prec=double";
    "#cd_ident_style=HEURISTIC";
    "#cd_ident_style=heuristic ";
    "#ll_ident_style= heuristic";
    "#backend= ";
  ]

let drifted, argv =
  if Array.length argv > 1 && String.equal argv.(1) "--drifted" then
    (true, Array.append [| argv.(0) |] (Array.subo argv ~pos:2))
  else (false, argv)

let () =
  if Array.length argv < 3 then (
    eprintf "Usage: %s [--drifted] <reference_file> <source_file...>\n" argv.(0);
    Stdlib.exit 1);
  let reference_file = argv.(1) in
  (* The rest is the rule's whole dependency set, globbed over the library directories rather than
     enumerated by hand (gh-ocannl-592). *)
  let source_files = Config_key_scan.sources_among (Array.to_list (Array.subo argv ~pos:2)) in
  if List.is_empty source_files then (
    eprintf "%s: no sources among the arguments -- the rule's globs match nothing\n" argv.(0);
    Stdlib.exit 1);
  let file_keys = extract_keys reference_file in
  let code_keys = Utils.known_config_keys in
  let source_keys = Config_key_scan.keys_in_files source_files in
  (* 1. Source call-site keys must all appear in the reference file *)
  let missing_in_ref = Set.diff source_keys file_keys in
  if not (Set.is_empty missing_in_ref) then
    fail
      (Printf.sprintf "call-site keys missing from %s: %s" reference_file
         (String.concat ~sep:", " @@ Set.to_list missing_in_ref));
  (* 2. Source call-site keys must all appear in known_config_keys registry *)
  let missing_in_registry = Set.diff source_keys code_keys in
  if not (Set.is_empty missing_in_registry) then
    fail
      (Printf.sprintf "call-site keys missing from known_config_keys registry: %s"
         (String.concat ~sep:", " @@ Set.to_list missing_in_registry));
  (* 3. known_config_keys and reference file must agree (bidirectional) *)
  let extra_in_ref = Set.diff file_keys code_keys in
  let extra_in_registry = Set.diff code_keys file_keys in
  if not (Set.is_empty extra_in_ref) then
    fail
      (Printf.sprintf "reference file has keys not in known_config_keys: %s"
         (String.concat ~sep:", " @@ Set.to_list extra_in_ref));
  if not (Set.is_empty extra_in_registry) then
    fail
      (Printf.sprintf "known_config_keys has keys not in reference file: %s"
         (String.concat ~sep:", " @@ Set.to_list extra_in_registry));
  (* 4. Profile payloads (gh-ocannl-559) are partial config files: every key they set must be a
     known, documented setting -- a payload is not a place a new key can hide. *)
  let payload_keys =
    List.map Utils.profile_payloads ~f:(fun (name, text) ->
        let keys =
          Utils.parse_config_lines ~source:("profile " ^ name) (String.split_lines text)
          |> List.map ~f:fst
          |> Set.of_list (module String)
        in
        let unknown = Set.diff keys code_keys in
        if not (Set.is_empty unknown) then
          fail
            (Printf.sprintf "profile %S sets keys missing from known_config_keys registry: %s" name
               (String.concat ~sep:", " @@ Set.to_list unknown));
        let undocumented = Set.diff keys file_keys in
        if not (Set.is_empty undocumented) then
          fail
            (Printf.sprintf "profile %S sets keys missing from %s: %s" name reference_file
               (String.concat ~sep:", " @@ Set.to_list undocumented));
        (name, keys))
  in
  (* 5. The payload texts are reproduced in the reference file between BEGIN/END markers, each line
     prefixed with "# ". Documentation of a value that can drift from the value is worse than no
     documentation, so the copy is checked rather than trusted. *)
  let reference_lines = In_channel.read_lines reference_file in
  List.iter Utils.profile_payloads ~f:(fun (name, text) ->
      let marker kind = Printf.sprintf "# --- %s PROFILE PAYLOAD %s ---" kind name in
      let index_of m =
        List.findi reference_lines ~f:(fun _ l -> String.equal (String.strip l) m)
        |> Option.map ~f:fst
      in
      match (index_of (marker "BEGIN"), index_of (marker "END")) with
      | Some b, Some e when e > b ->
          let quoted =
            List.sub reference_lines ~pos:(b + 1) ~len:(e - b - 1)
            |> List.map ~f:(fun l ->
                let l = Option.value (String.chop_prefix l ~prefix:"#") ~default:l in
                Option.value (String.chop_prefix l ~prefix:" ") ~default:l)
          in
          let expected = String.split_lines text in
          if not (List.equal String.equal quoted expected) then
            fail
              (Printf.sprintf
                 "the %s payload quoted in %s differs from the embedded one in \
                  arrayjit/lib/utils.ml"
                 name reference_file)
      | _ ->
          fail
            (Printf.sprintf "%s has no '%s' … '%s' block" reference_file (marker "BEGIN")
               (marker "END")));
  (* 6. Both consistency tests (this one and digest_completeness) find a configuration read by
     scanning sources for the key spelled as a string literal at the call site
     (Test_scan.Config_key_scan). That convention is load-bearing: a helper that takes the key as a
     parameter hides every key routed through it from BOTH scanners -- on staging PR #337 one such
     helper hid three real keys, and a deliberately unregistered fake key stayed green until the
     helper was removed. So the label must carry a literal everywhere except in the functions that
     legitimately move a key around, named one by one below: - in utils.ml, the lookup plumbing
     itself, which forwards the name between get_global_arg, get_global_flag and
     get_global_arg_with_source and on into the boolean parser; - in tnode.ml, get_style, which
     takes the key as an optional parameter defaulting to a literal, re-passed by its callers with
     literals of their own. Naming the functions rather than exempting their files is the difference
     between "this forwarding is known" and "nothing in this file is ever checked" (Codex P2, round
     1): utils.ml and tnode.ml go on reading configuration in the ordinary way everywhere else, and
     a new forwarding helper in either of them fails like anywhere else. What counts as a use, and
     which function it sits in, are the parse tree's answers rather than a pattern's
     (Config_key_scan): every spelling of the label that OCaml accepts is one node, and prose about
     the convention -- including this comment's neighbours in the scanned files -- is not code at
     all. An exemption reaches a named TOP-LEVEL function and nothing nested inside it, so a local
     helper, however it is introduced, forwards keys on its own account. *)
  let forwarding_sites =
    Map.of_alist_exn
      (module String)
      [
        ( "utils.ml",
          Set.of_list
            (module String)
            [
              "bool_of_config_string";
              "resolve_config_value";
              "resolve_bootstrap_config";
              "get_global_arg_with_source";
              "get_global_arg";
              "get_global_flag";
              (* gh-ocannl-1332: the typed getters of the registered keys, the lookup they share,
                 and the unchecked lookup under get_global_arg_with_source. Check 7 below holds
                 every literal read of a registered key to its kind's getter. *)
              "unchecked_global_arg_with_source";
              "registered_canonical";
              "registered_flag";
              "registered_int";
              "registered_float";
              "registered_text";
              "registered_positive_float_or_unset";
              "registered_float_at_least";
              "registered_keyword";
              (* gh-ocannl-719: resolves one key of a profile payload with its source, for
                 profile_payload_sources, whose key list is the payload's own. Top-level, because an
                 exemption does not reach a lambda nested in an exempted function. *)
              "profile_key_source";
              (* gh-ocannl-2354: an in-process statement, then the precedence walk -- the full
                 resolution unchecked_global_arg_with_source and profile_key_source share. *)
              "resolve_global_arg";
            ] );
        ("tnode.ml", Set.of_list (module String) [ "get_style" ]);
      ]
  in
  (* Both halves of this check are the lexer's answer rather than a pattern's
     (Config_key_scan): which uses of the label are not literals -- covering every spelling OCaml
     accepts, including the optional forms a textual matcher missed (Codex P2, round 3) -- and
     which top-level definition an offset sits in, so that a documentation comment quoting a
     column-zero `let get_global_arg` cannot lend an exempt name to unrelated code (round 4). Only
     the line quoted back to the reader is sliced from the text, at the offset the lexer reported. *)
  (* Keying the exemptions by basename reads well and is what this list is written as -- but it is
     unambiguous only while no two scanned files share a name. Rather than let a future
     `tensor/utils.ml` inherit `arrayjit/lib/utils.ml`'s exemptions in silence (Codex P2, round 10),
     the ambiguity fails here, where the fix is either a rename or a switch to paths. Precautionary
     while the list was written by hand; load-bearing now that whole directories are globbed. *)
  let duplicate_basenames = Config_key_scan.duplicate_basenames source_files in
  if not (List.is_empty duplicate_basenames) then
    fail
      (Printf.sprintf
         "scanned files share a basename, which the exemption list is keyed by -- rename one or \
          key the list by path: %s"
         (String.concat ~sep:", " duplicate_basenames));
  let line_at original i =
    let line_start =
      match String.rfindi original ~pos:i ~f:(fun _ c -> Char.equal c '\n') with
      | Some k -> k + 1
      | None -> 0
    in
    let line_end =
      match String.lfindi original ~pos:i ~f:(fun _ c -> Char.equal c '\n') with
      | Some k -> k
      | None -> String.length original
    in
    String.strip (String.sub original ~pos:line_start ~len:(line_end - line_start))
  in
  let forwarding_hit = ref (Set.empty (module String)) in
  (* 6b. The OTHER spelling of a read -- a field of `Utils.settings` -- is recognised by that
     receiver, and a read spelled any other way (bare `settings.k` under an `open Utils`, or
     `U.settings.k` under an alias, at any depth) vanishes from the census: a key read only that way
     at codegen could then be classified code-borne and pass digest_completeness unchallenged (Codex
     P2, rounds 14 and 15). The READ is what is checked, not the scope, so a qualified record
     expression like row.ml's `Utils.{ value; unique_id }` is not a finding. utils.ml is where the
     record lives, so its own unqualified reads are the definition, not a hidden call site. *)
  List.iter source_files ~f:(fun fname ->
      let base = Stdlib.Filename.basename fname in
      if not (String.equal base "utils.ml") then
        let original = In_channel.read_all fname in
        List.iter (Config_key_scan.unqualified_settings_reads original) ~f:(fun offset ->
            fail
            @@ Printf.sprintf
                 "%s uses the settings record or one of its predicates somewhere the census cannot \
                  follow -- a read without the `Utils.settings` receiver, or either handed on to \
                  be read elsewhere: %s"
                 base (line_at original offset)));
  List.iter source_files ~f:(fun fname ->
      let base = Stdlib.Filename.basename fname in
      let known =
        Option.value (Map.find forwarding_sites base) ~default:(Set.empty (module String))
      in
      let original = In_channel.read_all fname in
      let definitions = Config_key_scan.definitions original in
      let enclosing offset = Config_key_scan.definition_at definitions offset in
      List.iter (Config_key_scan.label_uses original) ~f:(fun use ->
          match use.Config_key_scan.key with
          (* A literal, so the convention holds -- but no setting is named by the empty string, and
             the censuses drop it as not a key. Dropping and reporting are different things, and
             this is the one that reports (Codex P2, round 12). *)
          | Some "" ->
              fail
              @@ Printf.sprintf "%s names the empty string as a config key: %s" base
                   (line_at original use.Config_key_scan.offset)
          | Some _ -> ()
          | None -> (
              let offset = use.Config_key_scan.offset in
              let definition = enclosing offset in
              (* An exemption reaches a TOP-LEVEL binding of the file and nothing else: whatever
                 nesting a same-named binding hides in, it has to earn its own exemption. *)
              let exempt_name =
                match definition with
                | Some { Config_key_scan.name = Some name; top_level = true; _ }
                  when Set.mem known name ->
                    Some name
                | _ -> None
              in
              match exempt_name with
              | Some name -> forwarding_hit := Set.add !forwarding_hit (base ^ ":" ^ name)
              | None ->
                  let where =
                    match definition with
                    | None -> "<no enclosing definition>"
                    | Some { Config_key_scan.name; top_level; _ } ->
                        Option.value name ~default:"<anonymous function>"
                        ^ if top_level then "" else " (nested)"
                  in
                  fail
                  @@ Printf.sprintf
                       "%s does not spell the config key as a string literal, in %s: %s" base where
                       (line_at original offset))));
  (* An exemption is a claim that a named function forwards a key; a claim that stops being true is
     stale, not a free pass, so each one has to earn its place on every run. *)
  let exempted_sites =
    Map.to_alist forwarding_sites
    |> List.concat_map ~f:(fun (base, fns) ->
        List.map (Set.to_list fns) ~f:(fun fn -> base ^ ":" ^ fn))
    |> Set.of_list (module String)
  in
  let stale = Set.diff exempted_sites !forwarding_hit in
  if not (Set.is_empty stale) then
    fail
      (Printf.sprintf
         "exempted functions that no longer forward a config key -- drop them from the exemption \
          list: %s"
         (String.concat ~sep:", " @@ Set.to_list stale));
  (* 7. gh-ocannl-1332: a key with a [Utils.config_key_defaults] row is read only through the typed
     getter of its kind ([Utils.registered_getter_of_kind], the getters' own check), which takes the
     default from that row and refuses a value the kind does not parse. A read anywhere else -- a
     plain [get_global_arg ~default:…], a getter of another kind, a helper defaulting its
     [?arg_name] to the key -- is the per-site fallback and duplicated literal the registry
     replaced, so it fails here, in every scanned file, whether or not a test executes it.

     The library roots only, deliberately (gh-ocannl-1430): this check is the static half of a rule
     whose runtime half [Utils.get_global_arg_with_source] and the typed getters enforce on every
     EXECUTED read -- a plain read or another kind's getter raises [Invalid_argument] naming the
     getter to use -- and a test's reads are executed by the run that tests it. What the static half
     adds is the read no test reaches, which the test trees do not hold. Scanned all the same, they
     yield exactly the getters' own refusal tests in [config_class_fingerprint], reading the wrong
     way on purpose, so including them would buy an exemption list and nothing it guards. *)
  let registered_reads =
    List.concat_map source_files ~f:(fun fname ->
        let base = Stdlib.Filename.basename fname in
        let original = In_channel.read_all fname in
        List.filter_map (Config_key_scan.keyed_reads original) ~f:(fun read ->
            Option.map (Utils.registered_config_default read.Config_key_scan.read_key)
              ~f:(fun (kind, _) -> (base, original, read, Utils.registered_getter_of_kind kind))))
  in
  let through_getter (_, _, read, getter) =
    (not read.Config_key_scan.defaulted)
    && Option.equal String.equal (Option.bind read.reader ~f:List.last) (Some getter)
  in
  (* A read elsewhere is named on stderr, with the getter it should go through. *)
  p_all ~min:30
    "every read of a key with a registered default goes through its kind's typed getter, with no \
     ~default"
    registered_reads ~f:(fun ((base, original, read, getter) as r) ->
      let ok = through_getter r in
      if not ok then
        eprintf "%s reads the registered key %s other than through Utils.%s ~arg_name:%S: %s\n" base
          read.Config_key_scan.read_key getter read.read_key (line_at original read.at);
      ok);
  (* 9. gh-ocannl-1766: one key, one default. The resolved-configuration stream records a key again
     whenever its value or source changes, so two reads of an unset key under two defaults leave two
     [From_default] records, and [benchmarks/config_records.py] refuses the process as having
     resolved the key two ways -- a run whose treatment check fails on nothing it was given. A site
     that means something else by an unset key maps the one default itself ([Backends.get_backend]).
     Every scanned root, since a bench or a [bin/] executable runs in one process with the library.
     A default spelled as anything but a literal is not compared: what it evaluates to is the
     runtime's to say, and [benchmarks/config_records.py] says it on every stream a driver keeps.
     The runtime also refuses the second default itself (gh-ocannl-1861,
     [Utils.unchecked_global_arg_with_source]), in every process, test roots included; this check is
     what finds the pair in a library process that has not yet reached both reads. *)
  let literal_defaults =
    List.concat_map source_files ~f:(fun fname ->
        let base = Stdlib.Filename.basename fname in
        let original = In_channel.read_all fname in
        List.filter_map (Config_key_scan.keyed_reads original) ~f:(fun read ->
            Option.map read.Config_key_scan.default_value ~f:(fun default ->
                (read.read_key, (default, base ^ ": " ^ line_at original read.at)))))
    |> Map.of_alist_multi (module String)
  in
  p_all ~min:50 "every config key read under a literal default is read under one default"
    (Map.to_alist literal_defaults) ~f:(fun (key, reads) ->
      let defaults = List.dedup_and_sort ~compare:String.compare (List.map reads ~f:fst) in
      let one = List.length defaults <= 1 in
      if not one then
        List.iter reads ~f:(fun (default, site) ->
            eprintf "%s is read under the default %S at %s\n" key default site);
      one);
  (* 10. Every value the reference file shows for a key is the default the code reads the key under.
     The reference is the only owner of a default no program reads, so nothing else would notice it
     drift; hence every row is compared or fails naming its key. The code's default is the key's
     [Utils.config_key_defaults] row, compared through its kind as the typed getters canonicalize a
     value; else the one literal default its reads pass (check 9 refuses a second), the empty one --
     unset, shown as [#key=] -- included; else, for a default the scan cannot read at the read site,
     the constant that owns it, named below. *)
  (* Each with the parse its reader applies to a value, so two spellings are equal here exactly when
     the reader cannot tell them apart. *)
  let code_owned_defaults =
    let integer = Utils.canonical_config_value Utils.Integer in
    let float = Utils.canonical_config_value Utils.Float_number in
    [
      (* [C_syntax] passes these to the getter through [Int.to_string] and reads the value through
         [Int.of_string] of the stripped text. *)
      ("cc_grid_min_updates", (integer, Int.to_string Ir.C_syntax.default_grid_min_updates));
      ("cc_grid_private_bytes_cap", (integer, Int.to_string Ir.C_syntax.chunk_stack_locals_bytes));
      (* [Utils] passes these through [Float.to_string] and reads the value through
         [Float.of_string] of the stripped text. *)
      ("device_init_deadline", (float, Float.to_string Utils.default_device_init_deadline));
      ( "exit_stream_teardown_timeout",
        (float, Float.to_string Utils.default_exit_stream_teardown_timeout) );
      (* [Tnode.get_style] reads the key its caller forwards and matches the value exactly. *)
      ("cd_ident_style", (Option.some, Ir.Tnode.default_ident_style));
      ("ll_ident_style", (Option.some, Ir.Tnode.default_ident_style));
    ]
  in
  let reference_rows =
    let drifts = if drifted then drift_lines else [] in
    List.iter drifts ~f:(printf "drift %S\n");
    settings_of_lines (In_channel.read_lines reference_file @ drifts)
  in
  let code_default key =
    let literal =
      Option.map (Map.find literal_defaults key) ~f:(fun reads ->
          List.dedup_and_sort ~compare:String.compare (List.map reads ~f:fst))
    in
    let owned = List.Assoc.find code_owned_defaults key ~equal:String.equal in
    match (Utils.registered_config_default key, literal, owned) with
    | Some (kind, default), None, None -> Ok (default, Utils.canonical_config_value kind)
    | None, Some [ default ], None -> Ok (default, Option.some)
    | None, None, Some (canonical, default) -> Ok (default, canonical)
    | None, Some (_ :: _ :: _), _ -> Error "is read under several literal defaults (check 9)"
    | None, None, None ->
        Error
          "has no default this check can read: no registered row, no literal default, no owning \
           constant listed in check 10"
    | _ ->
        Error
          "has its default stated twice to this check: a registered row or a literal default, and \
           an owning constant listed in check 10; drop the listing"
  in
  let reference_keys = Set.of_list (module String) (List.map reference_rows ~f:fst) in
  let rows =
    List.map reference_rows ~f:(fun (key, shown) -> (key, Some shown))
    @ List.filter_map code_owned_defaults ~f:(fun (key, _) ->
        Option.some_if (not (Set.mem reference_keys key)) (key, None))
  in
  (* Each row is judged, and a disagreement named, before the claim counts them: below its floor the
     claim reports the shortfall without asking about the rows. *)
  (* The drifted run's refusals are its golden; a plain run's go to stderr beside its claims. *)
  let reference_name = Stdlib.Filename.basename reference_file in
  let report fmt = (if drifted then printf else eprintf) fmt in
  let judged =
    List.map rows ~f:(fun (key, shown) ->
        match (shown, code_default key) with
        | None, _ ->
            report "check 10 lists an owning constant for %s, which %s shows no row of\n" key
              reference_name;
            false
        | Some shown, Error why ->
            report "%s shows %s=%s, but %s %s\n" reference_name key shown key why;
            false
        | Some shown, Ok (default, canonical) ->
            let agree =
              match (canonical shown, canonical default) with
              | Some shown, Some default -> String.equal shown default
              | _ -> false
            in
            if not agree then
              report "%s shows %s=%s, but the code reads %s under the default %S\n" reference_name
                key shown key default;
            agree)
  in
  p_all ~min:100
    "every default the reference file shows is the default the code reads its key under" judged
    ~f:Fn.id;
  (* 8. gh-ocannl-1535: the settings a process keeps from their first read. A lazy created at module
     initialization is forced once, and its value -- or the exception a refused value raised, which
     every later force re-raises -- answers for the rest of the process, so a test that states one
     of these keys in-process after anything forced it states nothing. The agent note lists them per
     source file, where a test author looks one up; this holds the list to the code in both
     directions. What counts as such a read is [Config_key_scan.process_lifetime_reads]' closed list
     of forms; the lookup plumbing exempted above is not followed into, since it reads the key it is
     handed. *)
  let note_suffix = "docs/agent-notes/build-and-test.md" in
  let opaque_in base =
    Option.value (Map.find forwarding_sites base) ~default:(Set.empty (module String))
  in
  (* A lazy's call into another module of the libraries is followed, through that module's own
     reach, and a field of [Utils.settings] stands for every key [restore_settings] initializes it
     from (round 2 of PR #1366). Wrapper stripping uses [Config_key_scan.library_wrappers] centrally
     (gh-ocannl-2833). *)
  let library_roots = [ "arrayjit/lib"; "tensor"; "lib" ] in
  let in_library path =
    List.mem library_roots (Test_scan.Scan_floors.directory_of path) ~equal:String.equal
  in
  let library_modules =
    List.filter_map source_files ~f:(fun path ->
        if in_library path then
          Some
            ( String.capitalize (Stdlib.Filename.remove_extension (Stdlib.Filename.basename path)),
              path )
        else None)
  in
  let { Config_key_scan.external_keys; settings_field_keys; unknown_wrappers } =
    Config_key_scan.library_reach ~library_modules
      ~opaque:(fun module_name -> opaque_in (String.uncapitalize module_name ^ ".ml"))
      ()
  in
  (* The libraries' sources only: a test links the libraries, never an executable under [bin/],
     [tools/] or a benchmark runner, whose lazies hold their keys for that program alone. *)
  let held =
    List.concat_map (List.filter source_files ~f:in_library) ~f:(fun fname ->
        let base = Stdlib.Filename.basename fname in
        List.map
          (Config_key_scan.process_lifetime_reads ~opaque:(opaque_in base) ~external_keys
             ~settings_field_keys (In_channel.read_all fname))
          ~f:(fun read -> (base, read)))
  in
  let unknown_wrapper_paths = unknown_wrappers () in
  List.iter unknown_wrapper_paths ~f:(fun { Config_key_scan.wrapper; path } ->
      eprintf
        "unknown library wrapper %s in %s (add to Config_key_scan.library_wrappers if this is a \
         library wrapper)\n"
        wrapper (String.concat ~sep:"." path));
  Verdict.p_empty "no library path goes through an unknown library wrapper" ~over:library_modules
    unknown_wrapper_paths;
  (* gh-ocannl-2833: pin [Config_key_scan.library_wrappers] to the library dune files and main
     module surfaces (Dune-generated wrappers for libraries without a matching main module, plus
     wrapped libraries whose main [.mli] -- or [.ml] when no [.mli] exists -- re-exports an OCANNL
     module via a top-level name-preserving module alias). Closed to explicit [(modules ...)] lists
     without set operators; unrecognised forms and unresolvable OCANNL re-exports report as errors
     rather than silently passing. Compared as sorted lists so duplicates on either side fail. *)
  let wrapper_errors =
    let module Dune = Test_scan.Dune_stanza_scan in
    let declared_args = Array.to_list (Array.subo argv ~pos:2) in
    let declared_by_dir_base =
      List.fold declared_args
        ~init:(Map.empty (module String))
        ~f:(fun acc path ->
          let dir = Test_scan.Scan_floors.directory_of path in
          let base = Stdlib.Filename.basename path in
          if List.mem library_roots dir ~equal:String.equal then
            Map.set acc ~key:(dir ^ "/" ^ base) ~data:path
          else acc)
    in
    let errors = ref [] in
    let record_error msg =
      eprintf "%s\n" msg;
      errors := msg :: !errors
    in
    let library_module_names = Set.of_list (module String) (List.map library_modules ~f:fst) in
    let is_module_set_op atom = String.is_prefix atom ~prefix:":" || String.equal atom "\\" in
    let library_entries = ref (Set.empty (module String)) in
    let generated_wrappers_list = ref [] in
    (* Each wrapped library with a public main module, collected in pass 1 and validated in pass 2
       once [library_entries] and [generated_wrappers_list] cover all library dune files. *)
    let main_module_libs = ref [] in
    List.iter library_roots ~f:(fun root ->
        match Map.find declared_by_dir_base (root ^ "/dune") with
        | None -> record_error (Printf.sprintf "%s/dune is missing from rule deps" root)
        | Some dune_path ->
            List.iter
              (Dune.stanzas (In_channel.read_all dune_path))
              ~f:(fun stanza ->
                if Option.equal String.equal (Dune.head stanza) (Some "library") then
                  let wrapped =
                    match Dune.field stanza "wrapped" with
                    | None | Some [ Sexp.Atom "true" ] -> Ok true
                    | Some [ Sexp.Atom "false" ] -> Ok false
                    | Some _ -> Error "unsupported (wrapped ...) form"
                  in
                  match (wrapped, Dune.field stanza "name") with
                  | Error msg, _ -> record_error (Printf.sprintf "%s/dune: %s" root msg)
                  | Ok is_wrapped, Some [ Sexp.Atom lib_name ] -> (
                      let raw_modules =
                        Option.map (Dune.field stanza "modules") ~f:(List.concat_map ~f:Dune.atoms)
                      in
                      let raw_private =
                        Option.value_map
                          (Dune.field stanza "private_modules")
                          ~default:[] ~f:(List.concat_map ~f:Dune.atoms)
                      in
                      match raw_modules with
                      | None ->
                          record_error
                            (Printf.sprintf "%s/dune: library %s omits explicit (modules ...)" root
                               lib_name)
                      | Some mods
                        when List.is_empty mods
                             || List.exists mods ~f:is_module_set_op
                             || List.exists raw_private ~f:is_module_set_op ->
                          record_error
                            (Printf.sprintf "%s/dune: library %s uses unsupported module-set syntax"
                               root lib_name)
                      | Some mods ->
                          let all_modules = List.map mods ~f:String.capitalize in
                          let private_set =
                            Set.of_list (module String) (List.map raw_private ~f:String.capitalize)
                          in
                          let public_modules =
                            List.filter all_modules ~f:(Fn.non (Set.mem private_set))
                          in
                          let wrapper_name = String.capitalize lib_name in
                          if not is_wrapped then
                            List.iter public_modules ~f:(fun m ->
                                library_entries := Set.add !library_entries m)
                          else (
                            library_entries := Set.add !library_entries wrapper_name;
                            if not (List.mem all_modules wrapper_name ~equal:String.equal) then (
                              if not (List.is_empty public_modules) then
                                generated_wrappers_list := wrapper_name :: !generated_wrappers_list)
                            else if Set.mem private_set wrapper_name then
                              record_error
                                (Printf.sprintf "%s/dune: library %s marks its main module private"
                                   root lib_name)
                            else
                              let aliases =
                                match
                                  Map.find declared_by_dir_base (root ^ "/" ^ lib_name ^ ".mli")
                                with
                                | Some mli_path ->
                                    Some
                                      (Config_key_scan.interface_module_aliases
                                         (In_channel.read_all mli_path))
                                | None -> (
                                    match
                                      Map.find declared_by_dir_base (root ^ "/" ^ lib_name ^ ".ml")
                                    with
                                    | Some ml_path ->
                                        Some
                                          (Config_key_scan.structure_module_aliases
                                             (In_channel.read_all ml_path))
                                    | None ->
                                        record_error
                                          (Printf.sprintf
                                             "%s/dune: library %s main module file missing from \
                                              rule deps"
                                             root lib_name);
                                        None)
                              in
                              Option.iter aliases ~f:(fun aliases ->
                                  main_module_libs :=
                                    (root, lib_name, wrapper_name, all_modules, aliases)
                                    :: !main_module_libs)))
                  | Ok _, _ ->
                      record_error
                        (Printf.sprintf "%s/dune: library stanza lacks plain (name)" root)));
    let generated_wrappers_set = Set.of_list (module String) !generated_wrappers_list in
    let validate_for known_wrappers all_modules (exported, target_path) =
      let ocannl_roots = Set.union !library_entries (Set.of_list (module String) all_modules) in
      Config_key_scan.validate_module_alias ~ocannl_roots ~known_wrappers
        ~library_modules:library_module_names ~generated_wrappers:generated_wrappers_set ~exported
        ~target_path
    in
    let rec close_known_wrappers known =
      let next =
        List.fold !main_module_libs ~init:known
          ~f:(fun acc (_root, _lib_name, wrapper_name, all_modules, aliases) ->
            let has_valid =
              List.exists aliases ~f:(fun alias ->
                  match validate_for known all_modules alias with
                  | Config_key_scan.Valid_reexport -> true
                  | Config_key_scan.External_alias | Config_key_scan.Unresolvable_reexport _ ->
                      false)
            in
            if has_valid then Set.add acc wrapper_name else acc)
      in
      if Set.equal next known then known else close_known_wrappers next
    in
    let known_wrappers = close_known_wrappers generated_wrappers_set in
    let derived_wrappers = ref !generated_wrappers_list in
    List.iter !main_module_libs ~f:(fun (root, lib_name, wrapper_name, all_modules, aliases) ->
        let reexported = ref false in
        List.iter aliases ~f:(fun alias ->
            match validate_for known_wrappers all_modules alias with
            | Config_key_scan.External_alias -> ()
            | Config_key_scan.Valid_reexport -> reexported := true
            | Config_key_scan.Unresolvable_reexport reason ->
                record_error (Printf.sprintf "%s/dune: library %s %s" root lib_name reason));
        if !reexported then derived_wrappers := wrapper_name :: !derived_wrappers);
    let owned_sorted = List.sort Config_key_scan.library_wrappers ~compare:String.compare in
    let derived_sorted = List.sort !derived_wrappers ~compare:String.compare in
    eprintf "Library wrappers (not part of the golden): owned=[%s] derived=[%s]\n"
      (String.concat ~sep:", " owned_sorted)
      (String.concat ~sep:", " derived_sorted);
    if not (List.equal String.equal owned_sorted derived_sorted) then
      record_error
        (Printf.sprintf
           "Config_key_scan.library_wrappers [%s] does not match library wrappers derived from the \
            library dune files [%s]"
           (String.concat ~sep:", " owned_sorted)
           (String.concat ~sep:", " derived_sorted));
    List.rev !errors
  in
  Verdict.p_empty
    "Config_key_scan.library_wrappers matches the library wrappers derived from the library dune \
     files"
    ~over:Config_key_scan.library_wrappers wrapper_errors;
  List.iter held ~f:(fun (base, read) ->
      eprintf "Process-lifetime read (not part of the golden): %s, held by %s:%s\n"
        read.Config_key_scan.held_key base read.holder);
  let entry base key = base ^ ": " ^ key in
  let derived =
    Set.of_list
      (module String)
      (List.map held ~f:(fun (base, read) -> entry base read.Config_key_scan.held_key))
  in
  let listed =
    match List.find (Array.to_list argv) ~f:(String.is_suffix ~suffix:note_suffix) with
    | None -> Set.empty (module String)
    | Some note ->
        Config_key_scan.process_lifetime_entries (In_channel.read_lines note)
        |> List.concat_map ~f:(fun (base, keys) -> List.map keys ~f:(entry base))
        |> Set.of_list (module String)
  in
  p_all ~min:20
    "every config key a module-level lazy reads is listed under its source file in the \
     process-lifetime section of docs/agent-notes/build-and-test.md, and every entry there is one"
    (Set.to_list (Set.union derived listed))
    ~f:(fun e ->
      let in_code = Set.mem derived e and in_note = Set.mem listed e in
      if not in_note then eprintf "process-lifetime read missing from %s: %s\n" note_suffix e;
      if not in_code then eprintf "%s lists %s, which no module-level lazy reads\n" note_suffix e;
      in_code && in_note);
  (* What the census covers, as a floor per scan root rather than as an exact count: the count was a
     tally of the repository, and every correct addition anywhere under the globbed directories owed
     a promote round for it (gh-ocannl-701). A floor keeps what the count was for -- a glob that
     stops matching goes to zero -- and the exact numbers go to stderr, which a `(test)` stanza's
     golden does not see. *)
  Config_key_scan.report_counts source_files;
  let floor_violations = Config_key_scan.floor_violations source_files in
  List.iter floor_violations ~f:fail;
  Verdict.p_empty "every scanned root meets its source-count floor" ~over:source_files
    floor_violations;
  (* Checks 1-3 as one claim over the call-site census, with a floor under it. How many keys there
     are is a tally that every PR adding a key moved, and two such PRs merged cleanly to a wrong
     total (gh-ocannl-1046); the numbers go to stderr. What the count guarded -- a key scan that
     goes blind finds no call site, and every check above holds over nothing -- is the floor's. *)
  eprintf "Config keys (not part of the golden): %d at call sites, %d registered, %d documented.\n"
    (Set.length source_keys) (Set.length code_keys) (Set.length file_keys);
  let registry_matches_reference = Set.equal code_keys file_keys in
  p_all ~min:call_site_key_floor
    "every config key a call site reads is documented in the reference file and registered in \
     known_config_keys, and the registry and the reference file name the same keys"
    (Set.to_list source_keys) ~f:(fun key ->
      registry_matches_reference && Set.mem file_keys key && Set.mem code_keys key);
  List.iter payload_keys ~f:(fun (name, keys) ->
      eprintf "Profile payload %s sets %d keys (not part of the golden).\n" name (Set.length keys));
  Verdict.success_trailer
    [
      Printf.sprintf "profile payloads, documented and quoted verbatim: %s."
        (String.concat ~sep:", " @@ List.map payload_keys ~f:fst);
      (* Which functions, not how many: the count is a tally every exemption added moves, which
         census_total_ratchet refuses once it has two digits (gh-ocannl-1332 took it to 17). *)
      Printf.sprintf
        "every scanned file spells every config key as a string literal, outside the forwarding \
         functions %s."
        (String.concat ~sep:", " @@ Set.to_list exempted_sites);
      (* Which directories the census came from, so that the globs' reach is reviewable rather than
         implicit -- by name, since how many files each holds is a tally of the repository rather
         than a fact about it (gh-ocannl-701). The counts are on stderr, and the floors under them
         are asserted above. *)
      Printf.sprintf "scanned %s."
        (String.concat ~sep:", " (Config_key_scan.scan_roots source_files));
    ];
  (* The drifted run refuses check 10 on purpose; its manifest section would only say so again. *)
  if not drifted then Test_scan.Refusal_control_manifest.print "test_config_consistency.ml"
