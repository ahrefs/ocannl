(* The one relationship the dune-marker grammar rests on and nothing used to state (gh-ocannl-689).

   [Dune_stanza_scan.marker_backends] is the closed vocabulary of the [; ocannl-backend: <word> --
   <reason>] stanza marker, and its closedness is load-bearing: it is what makes [; ocannl-backend:
   metl -- ...] fail instead of reading as a truthful exemption. But the list is written out as
   text, deliberately -- the scanning tests link [arrayjit.utils] and the source scanners, and
   dragging the backend closure into a check that reads dune files would be a bad trade -- so
   nothing in the scanner relates it to the backends OCANNL actually has.

   Both drifts are silent, and the one that matters is not the one it looks like. Remove or rename a
   backend and markers naming the dead one keep passing. Add one, and the CORRECT marker for it is
   rejected as malformed; the author's fix is then to reach for [none], which is a lie the grammar
   accepts. So the failure mode is not a red build someone fixes by editing a list, it is pressure
   toward the least honest classification available.

   This test is where the two lists meet, and it exists as its own executable because that is the
   whole cost being managed: it links the backend closure so that no scanning test has to. It starts
   no context, opens no device and compiles nothing -- [Backends.all_of_backend] is a derived
   constant.

   It has since become the place for every relationship that needs the closure, for the same reason:
   the second one below relates the backends to the capability facts their modules state, the third
   to what the configuration reader writes for each of them, and the fourth holds the compiler's
   sources to asking those facts rather than a backend's name. *)

open Base
module Backends = Context.Backends
module Scan = Test_scan.Dune_stanza_scan

let () =
  let sorted l = List.sort l ~compare:String.compare in
  (* Plus [none], which is not a backend: it says the run does not depend on the configured backend
     at all. Every other word must name one. *)
  let expected = sorted ("none" :: List.map Backends.all_of_backend ~f:Backends.backend_name) in
  let admitted = sorted Scan.marker_backends in
  (* Compared as sorted lists rather than as sets, so a word repeated on either side is a mismatch
     too: a vocabulary with a duplicate in it is not the set it is standing in for. *)
  let agree = List.equal String.equal admitted expected in
  if not agree then
    (* The claim is a bare boolean so that the golden stays fixed as backends come and go; the two
       lists go to stderr, where a failing run shows which way they parted. *)
    Stdio.eprintf "the marker admits [%s]; the backends OCANNL has, plus none, are [%s]\n"
      (String.concat ~sep:"; " admitted)
      (String.concat ~sep:"; " expected);
  Verdict.p "the ocannl-backend marker vocabulary is exactly OCANNL's backends plus none" agree

(* The second relationship, gh-ocannl-706 and gh-ocannl-1723. What a compiler decision asks of a
   backend -- whether its [Grid] loops bind a hardware grid or render on the host pool, whether it
   seeds the untuned plan, how it times -- is the backend's [Ir.Backend_intf.backend_facts], stated
   by its module. It used to be read off the backend's NAME by substring ([backend_is_cpu] was
   "contains cc"), so a backend the substrings were never taught read as neither CPU nor GPU, and
   every caller phrased [if on_gpu then ... else ...] took the CPU branch for it; [hipcc] would have
   read as both. Exactly-one is now the type's ([grid_execution] has two constructors), so what is
   left to hold is that every backend's facts are reachable from its name, consistent with one
   another, and that a name is parsed, never classified. *)
let () =
  let module BI = Ir.Backend_intf in
  (* Every name [get_backend] accepts -- the canonical ones and the deprecated aliases -- reaches
     exactly the facts the module of the backend it parses to states. *)
  Verdict.p_all "every accepted backend name reaches the facts its backend's module states"
    Backends.accepted_names ~f:(fun (name, backend) ->
      BI.equal_backend_facts (Context.backend_facts_of_name name) (Backends.backend_facts backend));
  let inconsistent =
    List.filter_map Backends.all_of_backend ~f:(fun b ->
        match BI.facts_inconsistencies (Backends.backend_facts b) with
        | [] -> None
        | broken -> Some (Backends.backend_name b, broken))
  in
  List.iter inconsistent ~f:(fun (name, broken) ->
      Stdio.eprintf "%s states inconsistent facts: %s\n" name (String.concat ~sep:"; " broken));
  Verdict.p_empty "every backend OCANNL has states facts consistent with one another"
    ~over:Backends.all_of_backend inconsistent;
  (* Names the substring predicates classified: [hipcc] as CPU and GPU at once, [cuda_cc] and
     [metal_cc] likewise, [vulkan] as neither. Drawn from outside the corpus, because every backend
     name today parses: a control from the corpus would encode the absence of the violating
     shape. *)
  let refused name =
    match Context.backend_facts_of_name name with
    | (_ : BI.backend_facts) -> false
    | exception Invalid_argument _ -> true
  in
  Verdict.p_all "a name that is not a backend's is refused, never classified by what it contains"
    [ "hipcc"; "cuda_cc"; "metal_cc"; "vulkan" ]
    ~f:refused;
  (* The consistency check's own control: each relation, broken alone on a backend's facts, is
     reported. *)
  let breaks =
    [
      { BI.cc_facts with workgroup_shared_placement = true };
      { BI.cc_facts with seeds_untuned_default = true };
      { BI.cc_facts with sinks_untuned_reductions = true };
      { BI.cc_facts with splits_untuned_reductions = true };
      { BI.cc_facts with queued_timing = Queued_deep };
      { BI.cc_facts with retries_contended_window = true };
      { BI.cc_facts with node_ident_prefix = "t_" };
      { BI.metal_facts with node_ident_prefix = "" };
      { BI.cc_facts with disables_barrier_loop_unroll = true };
    ]
  in
  Verdict.p_none "and a record breaking any one relation is reported" breaks ~f:(fun facts ->
      List.is_empty (BI.facts_inconsistencies facts))

(* The third relationship, gh-ocannl-1581. [Config_reads] is what [ocannl_read_config] writes for a
   backend setting -- the canonical name a per-backend golden is named after, the extension an
   emitted-code artifact carries -- and [codegen_text_inventory] names the backend a golden's
   condition means by running it over every backend; [Test_utils.Generated] finds a routine's
   artifact through it. It links [base] alone, so its two tables restate what the backends state,
   and this is where each is held equal to its source rather than to a second copy of itself.

   Both drifts would be silent. An alias added to [Backends.accepted_names] alone resolves, in the
   reader, to itself -- a name no backend has -- so a log golden is named after a backend no run
   uses. And an extension the reader disagrees with the backend on files a backend's kernel
   snapshots under another dialect, and points [Generated] at a file the backend never writes. The
   extension's source is the backend's [source_extension] fact, which its artifact writer appends,
   so a backend renaming what it writes moves the fact this compares. *)
module BI = Ir.Backend_intf

(* The entries of a parse table that are not a backend's own name: the deprecated aliases, each with
   the canonical name of the backend it parses to. *)
let aliases_of accepted =
  List.filter_map accepted ~f:(fun (name, backend) ->
      let canonical = Backends.backend_name backend in
      Option.some_if (not (String.equal name canonical)) (name, canonical))

let spelled pairs =
  List.sort ~compare:String.compare
    (List.map pairs ~f:(fun (alias, canonical) -> alias ^ " -> " ^ canonical))

(* Compared as sorted lists, so a pair repeated on either side is a mismatch too. *)
let aliases_agree ~accepted ~reader =
  List.equal String.equal (spelled (aliases_of accepted)) (spelled reader)

(* The reader's extension for [backend], dot added, against the one its facts state. *)
let extension_agrees ~code_extension ~facts backend =
  Option.equal String.equal
    (Option.map (code_extension (Backends.backend_name backend)) ~f:(fun e -> "." ^ e))
    (Some facts.BI.source_extension)

let () =
  let names = List.map Backends.all_of_backend ~f:Backends.backend_name in
  let reader = Config_reads.deprecated_aliases in
  let agree = aliases_agree ~accepted:Backends.accepted_names ~reader in
  if not agree then
    Stdio.eprintf "the reader's aliases are [%s]; the parse table's are [%s]\n"
      (String.concat ~sep:"; " (spelled reader))
      (String.concat ~sep:"; " (spelled (aliases_of Backends.accepted_names)));
  Verdict.p
    "the reader's deprecated aliases are exactly the parse table's entries that are not a \
     backend's own name"
    agree;
  Verdict.p_all "the reader writes every backend OCANNL has under its own name" names
    ~f:(fun name ->
      Option.equal String.equal (Config_reads.written ~key:"backend" name) (Some name));
  Verdict.p_all "the reader's emitted-code extension is the one each backend's facts state"
    Backends.all_of_backend ~f:(fun b ->
      extension_agrees ~code_extension:Config_reads.code_extension ~facts:(Backends.backend_facts b)
        b);
  (* [Generated]'s extension, through every name the parse table accepts and in either case, is the
     facts' of the backend the name parses to; a name that is not one is refused. *)
  let generated_extension name =
    match Test_utils.Generated.extension_of_backend name with
    | ext -> Some ext
    | exception Invalid_argument _ -> None
  in
  Verdict.p_all
    "Generated reads every accepted backend name's artifacts under its backend's own extension"
    Backends.accepted_names ~f:(fun (name, backend) ->
      let ext = Some (Backends.backend_facts backend).source_extension in
      Option.equal String.equal (generated_extension name) ext
      && Option.equal String.equal (generated_extension (String.uppercase name)) ext);
  (* The controls. Names that contain a backend's name, which the substring test read as that
     backend, and one that contains none, which it read as C. *)
  Verdict.p_none "Generated refuses a name that is no backend's, whatever it contains"
    [ "xcuda"; "hipcc"; "metal_cc"; "vulkan" ] ~f:(fun name ->
      Option.is_some (generated_extension name));
  Verdict.p "control: a name that is no backend has no extension in the reader"
    (Option.is_none (Config_reads.code_extension "vulkan"));
  Verdict.p "control: an alias added to the parse table alone breaks the alias agreement"
    (not (aliases_agree ~accepted:(("xcc", Backends.Cc) :: Backends.accepted_names) ~reader));
  Verdict.p "control: and so does an alias the reader resolves to another backend"
    (not
       (aliases_agree ~accepted:Backends.accepted_names
          ~reader:(List.map reader ~f:(fun (alias, _) -> (alias, "cuda")))));
  Verdict.p "control: a reader disagreeing on one backend's extension breaks the agreement"
    (not
       (extension_agrees
          ~code_extension:(function "cuda" -> Some "c" | name -> Config_reads.code_extension name)
          ~facts:(Backends.backend_facts Backends.Cuda)
          Backends.Cuda));
  Verdict.p "control: and so does a backend writing under another extension"
    (not
       (extension_agrees ~code_extension:Config_reads.code_extension
          ~facts:{ BI.metal_facts with source_extension = ".msl" }
          Backends.Metal))

(* The fourth relationship, gh-ocannl-1723's ratchet: no compiler decision tests a backend NAME.
   Every string constant in the compiler's sources -- [arrayjit/lib], [lib], [tensor], in an
   expression or a pattern -- that spells a name [Backends.get_backend] accepts sits in an exemption
   below that counts it and says why it is not a decision. The vocabulary is
   [Backends.accepted_names], read, not restated, so a new backend or alias joins the check by
   joining the parse table.

   BOUNDARY. String constants only, by exact value. A name assembled at run time, compared through a
   variable, or spelled in another case is past it; so is a decision keyed on something else that
   stands for the name. The constant is the shape the substring predicates had, and the one a
   regression would most plausibly bring back.

   An exemption is a file and the innermost structure-level binding the constants sit in, with how
   many: one more constant there is refused as unlisted, one fewer as a stale count. A
   dune-[select]ed source ([x.ml] beside [x.missing.ml]) is a copy of one of its alternatives and is
   read through them. *)
module Literals = struct
  open Ppxlib

  type site = { file : string; binding : string; line : int; literal : string }

  let rec binding_name pat =
    match pat.ppat_desc with
    | Ppat_var { txt; _ } -> txt
    | Ppat_constraint (p, _) -> binding_name p
    | Ppat_construct ({ txt = Lident "()"; _ }, None) -> "()"
    | _ -> "<pattern>"

  let sites ~vocabulary ~file content =
    let found = ref [] in
    let record binding (loc : Location.t) s =
      if List.mem vocabulary s ~equal:String.equal then
        found := { file; binding; line = loc.loc_start.pos_lnum; literal = s } :: !found
    in
    let visitor binding =
      object
        inherit Ast_traverse.iter as super

        method! expression e =
          (match e.pexp_desc with
          | Pexp_constant (Pconst_string (s, _, _)) -> record binding e.pexp_loc s
          | _ -> ());
          super#expression e

        method! pattern p =
          (match p.ppat_desc with
          | Ppat_constant (Pconst_string (s, _, _)) -> record binding p.ppat_loc s
          | _ -> ());
          super#pattern p
      end
    in
    let rec items ~outer =
      List.iter ~f:(fun item ->
          match item.pstr_desc with
          | Pstr_value (_, vbs) ->
              List.iter vbs ~f:(fun vb -> (visitor (binding_name vb.pvb_pat))#value_binding vb)
          | Pstr_module mb -> module_expr ~outer mb.pmb_expr
          | Pstr_recmodule mbs -> List.iter mbs ~f:(fun mb -> module_expr ~outer mb.pmb_expr)
          | Pstr_include incl -> module_expr ~outer incl.pincl_mod
          | _ -> (visitor outer)#structure_item item)
    and module_expr ~outer me =
      match me.pmod_desc with
      | Pmod_structure s -> items ~outer s
      | Pmod_functor (_, body) -> module_expr ~outer body
      | Pmod_constraint (me, _) -> module_expr ~outer me
      | Pmod_apply (f, arg) ->
          module_expr ~outer f;
          module_expr ~outer arg
      | _ -> (visitor outer)#module_expr me
    in
    items ~outer:"<top>" (Test_scan.Ocaml_source.parse content);
    List.rev !found

  type exemption = { e_file : string; e_binding : string; e_count : int }

  (* The unlisted constants and the exemptions whose count no longer matches. *)
  let check ~exemptions sites =
    let key file binding = file ^ " " ^ binding in
    let counts =
      List.fold sites
        ~init:(Map.empty (module String))
        ~f:(fun m s ->
          Map.update m (key s.file s.binding) ~f:(fun c -> 1 + Option.value c ~default:0))
    in
    let exempt s =
      List.exists exemptions ~f:(fun e ->
          String.equal e.e_file s.file && String.equal e.e_binding s.binding)
    in
    let unlisted = List.filter sites ~f:(Fn.non exempt) in
    let stale =
      List.filter exemptions ~f:(fun e ->
          Option.value (Map.find counts (key e.e_file e.e_binding)) ~default:0 <> e.e_count)
    in
    (unlisted, stale)
end

(* Each entry: where, how many, and why the constant is not a compiler decision. *)
let exemptions =
  let e e_file e_binding e_count (_why : string) = { Literals.e_file; e_binding; e_count } in
  [
    e "arrayjit/lib/backends.ml" "accepted_names" 7
      "the parse table: the one place a backend name is tested, reading the backend setting";
    e "arrayjit/lib/backends.ml" "backend_name" 5
      "the variant's inverse, for messages and cache keys";
    e "arrayjit/lib/cc_toolchain.ml" "name" 1 "the backend's own name";
    e "arrayjit/lib/cc_toolchain.ml" "compiler_command" 1
      "not a backend name: the C compiler command [ocamlc -config] falls back to";
    e "arrayjit/lib/cuda_backend.ml" "name" 1 "the backend's own name";
    e "arrayjit/lib/cuda_backend_impl.missing.ml" "name" 1 "the placeholder's name";
    e "arrayjit/lib/hip_backend.ml" "name" 1 "the backend's own name";
    e "arrayjit/lib/hip_backend.ml" "()" 1
      "reads the backend setting at inline-test init, to open the driver only when HIP is selected";
    e "arrayjit/lib/hip_backend_impl.missing.ml" "name" 1 "the placeholder's name";
    e "arrayjit/lib/metal_backend.ml" "vendor_routine_idents" 1
      "not a backend name: [metal] is a name the Metal headers declare, which a node may not take";
    e "arrayjit/lib/metal_backend_impl.missing.ml" "name" 1 "the placeholder's name";
    e "arrayjit/lib/metal_runner.ml" "name" 1 "the backend's own name";
    e "arrayjit/lib/context.ml" "cuda" 1 "the named constructor of a CUDA context";
    e "arrayjit/lib/context.ml" "hip" 1 "the named constructor of a HIP context";
    e "arrayjit/lib/context.ml" "metal" 1 "the named constructor of a Metal context";
    e "arrayjit/lib/context.ml" "cpu" 2 "the named constructor of a cc / multidev_cc context";
  ]

let read_sources dirs =
  List.concat_map dirs ~f:(fun dir ->
      let on_disk = "../../" ^ dir in
      Stdlib.Sys.readdir on_disk |> Array.to_list |> Test_scan.Config_key_scan.sources_among
      |> List.filter ~f:(fun name -> not (String.is_suffix name ~suffix:".pp.ml"))
      |> List.map ~f:(fun name ->
          (dir ^ "/" ^ name, Stdio.In_channel.read_all (on_disk ^ "/" ^ name))))
  |> List.sort ~compare:(fun (a, _) (b, _) -> String.compare a b)

let () =
  let vocabulary = List.map Backends.accepted_names ~f:fst in
  let sources = read_sources [ "arrayjit/lib"; "lib"; "tensor" ] in
  let sites =
    List.concat_map sources ~f:(fun (file, content) -> Literals.sites ~vocabulary ~file content)
  in
  let unlisted, stale = Literals.check ~exemptions sites in
  List.iter unlisted ~f:(fun (s : Literals.site) ->
      Stdio.eprintf "%s:%d: the backend name %S, in [%s], is in no exemption\n" s.file s.line
        s.literal s.binding);
  List.iter stale ~f:(fun (e : Literals.exemption) ->
      Stdio.eprintf
        "%s [%s]: the exemption counts %d backend-name constants, the source has another number\n"
        e.e_file e.e_binding e.e_count);
  Verdict.p "the compiler's sources are read" (List.length sources > 50);
  Verdict.p_empty "every backend-name constant in the compiler's sources is a reasoned exemption"
    ~over:sites unlisted;
  Verdict.p_empty "and every exemption counts what its binding holds" ~over:exemptions stale;
  (* The check's own controls, on synthetic sources: a decision on a name in either syntactic
     position, an alias, a constant past an exemption's count, and the boundary -- a name compared
     through a variable is not seen. *)
  let control content = Literals.sites ~vocabulary ~file:"control.ml" content in
  let unlisted content = fst (Literals.check ~exemptions:[] (control content)) in
  let refused content = not (List.is_empty (unlisted content)) in
  Verdict.p "control: a decision on a name in an expression is refused"
    (refused {|let is_gpu b = String.equal b "cuda"|});
  Verdict.p "control: a decision on a name in a pattern is refused"
    (refused {|let cap = function "hip" -> 2048 | _ -> 200|});
  Verdict.p "control: a deprecated alias is a name too"
    (refused {|let cpu b = String.equal b "sync_cc"|});
  Verdict.p "control: a constant beyond an exemption's count makes it stale"
    (let sites = control {|let name = "metal" let name = "cuda"|} in
     let _, stale =
       Literals.check
         ~exemptions:[ { e_file = "control.ml"; e_binding = "name"; e_count = 1 } ]
         sites
     in
     not (List.is_empty stale));
  let boundary = {|let is_gpu b ~gpu = String.equal b gpu|} in
  Verdict.p_empty "control: past the boundary, a name held in a variable is not seen"
    ~over:[ boundary ] (unlisted boundary)

(* The fifth relationship, ahrefs/ocannl#2666 row T4 (TL-5): the shell-script copies of the backend
   vocabulary, pinned to the OCaml definitions ([Backends.all_of_backend], [Backends.accepted_names]
   and [Ir.Backend_intf.backend_facts]). Adding a backend on the OCaml side alone used to leave the
   tooling scripts silently refusing or misclassifying it.

   BOUNDARY (closed allowlist of sites and syntactic forms): - Reads only the six shell scripts
   declared in this test's Dune [deps]: 1. [tools/batch-backends.sh]: the unique top-level
   [BATCH_ALL_BACKENDS="..."] assignment (canonical backends), [batch_known_backend]'s [case] arms
   (accepted names), [batch_canonical]'s [<alias>) printf '<canonical>' ;;] arms (deprecated
   aliases), and [batch_resolve]'s [for ... in ...; do] loop whose body mentions [Context.auto] (GPU
   backends). 2. [tools/box-jobs.sh]: [box_jobs_gpu_backend]'s [case] arms (GPU backends minus the
   named Metal judgment exception below) and [box_jobs_cpu_backend]'s [case] arms (accepted CPU
   names). 3. [tools/machine-verify.sh]: the unique [case $backend in] block's non-wildcard arm
   ([""] plus canonical backends). 4. [tools/affected-tests.sh] (read-only): the unique
   [%valid_marker_backend ... qw(...)] line (["none"] plus canonical backends), the [unless $b =~
   /^(?:...)$/;] line following the [invalid backend ... ocannl-backend-default:] diagnostic
   (canonical backends), every line starting with [push @gpu_stanzas] or [has_gpu =>] (requiring a
   [/^(?:...)$/] literal with GPU backends, at least one site), [sub gpu_source]'s unique
   [\bon_(?:...)\b] and ["(?:...)"] literals (GPU backends), and the unique multiline [my
   $gpu_capability_pred_re = qr/\b(?: ... )\b/x;] block (the GPU-only [backend_facts] predicates
   derived from [BI.facts_inconsistencies] on [BI.cc_facts], plus the named [Autotune] wrappers;
   ahrefs/ocannl#2996). 5. [tools/machine-verify-far.sh]: two unique, single-line literals (GPU
   backends): the wildcard arm assigning [gpu_backends="..." ;;] when the Bash helper itself fails,
   and the [for other in ...; do] header for optional-library negative controls. Only these lines,
   not their enclosing blocks, are read. 6. [tools/vendor-idents-check.sh]: the unique [case ${1:-}
   in] block's non-wildcard arm (GPU backends). This wrapper also runs in the isolated sweep leg
   fixture without the batch helpers. - Closed shell [case] grammar (ahrefs/ocannl#2666 decision,
   issuecomment-7901876118): only two layouts are accepted — (a) single-line [case ... in <arms>
   esac] with no ['#'] after [in] and [esac] at end of line, or (b) multiline [case ... in] with an
   empty or comment-only header tail, standalone [esac] closing line, and no inline ['#'] on any
   non-comment arm line; both split on [";;"] and refuse [';&'] fallthrough or unmodeled layouts. -
   Deliberately does NOT read: leading-[#] comment lines, diagnostic/usage/help text, per-machine or
   per-driver policy tables ([box_jobs_sweep_cap], [box_jobs_local_hazard], sweep unit placement and
   the CUDA/HIP window-kind rule in [sweep.sh]), optional opam library names ([--expect-lib]'s
   [cudajit | hipjit | metal]), scripts outside those six files, quoted [";;"] inside a wildcard
   message, or shell expansions/dynamic lists. Any structural change outside these literal shapes
   fails closed as a parse error rather than silently passing. *)
module Shell_vocab = struct
  let lines_with_numbers content =
    String.split content ~on:'\n'
    |> List.mapi ~f:(fun i line ->
        let line = Option.value (String.chop_suffix line ~suffix:"\r") ~default:line in
        (i + 1, line))

  let is_comment_line line = String.is_prefix (String.lstrip line) ~prefix:"#"

  let is_ident s =
    (not (String.is_empty s))
    && String.for_all s ~f:(function 'a' .. 'z' | '0' .. '9' | '_' -> true | _ -> false)

  let split_ws s =
    String.split_on_chars s ~on:[ ' '; '\t' ] |> List.filter ~f:(Fn.non String.is_empty)

  let split_pipe s =
    String.split s ~on:'|'
    |> List.map ~f:(String.strip ~drop:(function ' ' | '\t' -> true | _ -> false))

  let validate_idents ~where words =
    if List.is_empty words then Error (where ^ ": empty backend list")
    else
      match List.find words ~f:(Fn.non is_ident) with
      | Some bad -> Error (Printf.sprintf "%s: invalid backend token %S" where bad)
      | None -> Ok words

  let extract_single ~what = function
    | [ x ] -> Ok x
    | [] -> Error (what ^ ": site not found")
    | _ -> Error (what ^ ": matched more than one site")

  let extract_between ~from ~prefix ~suffix s =
    match String.substr_index ~pos:from s ~pattern:prefix with
    | None -> None
    | Some p -> (
        let start = p + String.length prefix in
        match String.substr_index ~pos:start s ~pattern:suffix with
        | None -> None
        | Some stop ->
            Some (String.sub s ~pos:start ~len:(stop - start), stop + String.length suffix))

  let extract_all_between ~prefix ~suffix s =
    let rec loop from acc =
      match extract_between ~from ~prefix ~suffix s with
      | None -> List.rev acc
      | Some (m, next) -> loop next (m :: acc)
    in
    loop 0 []

  let extract_unique_between ~where ~prefix ~suffix s =
    extract_single ~what:where (extract_all_between ~prefix ~suffix s)

  let trailing_comment_or_empty s =
    let s = String.lstrip s in
    String.is_empty s || String.is_prefix s ~prefix:"#"

  let block_body ~where ~header content =
    let lines = lines_with_numbers content in
    let rec find_headers acc = function
      | [] -> List.rev acc
      | ((_, line) as cur) :: rest ->
          let acc =
            if (not (is_comment_line line)) && String.is_prefix (String.lstrip line) ~prefix:header
            then (cur, rest) :: acc
            else acc
          in
          find_headers acc rest
    in
    match extract_single ~what:where (find_headers [] lines) with
    | Error _ as err -> err
    | Ok (_, after_header) ->
        let rec collect acc = function
          | [] -> Error (where ^ ": unterminated block")
          | (_, line) :: _ when String.equal (String.strip line) "}" -> Ok (List.rev acc)
          | ((_, line) as entry) :: rest ->
              let acc = if is_comment_line line then acc else entry :: acc in
              collect acc rest
        in
        collect [] after_header

  let parse_var_words ~var content =
    let where = Printf.sprintf "variable %s" var in
    let prefix = var ^ "=" in
    let matches =
      lines_with_numbers content
      |> List.filter ~f:(fun (_, line) ->
          (not (is_comment_line line)) && String.is_prefix (String.lstrip line) ~prefix)
    in
    match extract_single ~what:where matches with
    | Error _ as err -> err
    | Ok (_, line) -> (
        let rhs = String.chop_prefix_exn (String.lstrip line) ~prefix in
        if not (String.is_prefix rhs ~prefix:"\"") then
          Error (where ^ ": expected double-quoted assignment")
        else
          match String.index_from rhs 1 '"' with
          | None -> Error (where ^ ": unclosed double quote")
          | Some close ->
              let rest = String.sub rhs ~pos:(close + 1) ~len:(String.length rhs - close - 1) in
              if not (trailing_comment_or_empty rest) then
                Error (where ^ ": unexpected trailing tokens after assignment")
              else
                let inner = String.sub rhs ~pos:1 ~len:(close - 1) in
                validate_idents ~where (split_ws inner))

  let after_case_in line =
    let len = String.length line in
    let rec find from =
      match String.substr_index ~pos:from line ~pattern:" in" with
      | None -> None
      | Some p ->
          let after = p + 3 in
          if after = len || Char.equal line.[after] ' ' || Char.equal line.[after] '\t' then
            Some (String.sub line ~pos:after ~len:(len - after))
          else find (p + 1)
    in
    find 0

  let split_double_semi s =
    let len = String.length s in
    let rec loop from acc =
      match String.substr_index ~pos:from s ~pattern:";;" with
      | None -> List.rev (String.sub s ~pos:from ~len:(len - from) :: acc)
      | Some idx -> loop (idx + 2) (String.sub s ~pos:from ~len:(idx - from) :: acc)
    in
    loop 0 []

  (* Closed two-shape [case ... in ... esac] reader (ahrefs/ocannl#2666 decision,
     issuecomment-7901876118): 1. Single-line: [case ... in <body...> esac] on one line, with no
     ['#'] anywhere after [in] and [esac] as the final word on the line (preceded by whitespace or
     [';']). 2. Multiline: [case ... in] with empty or comment-only header tail, terminated by a
     standalone [esac] line ([String.strip line = "esac"]), skipping leading-['#'] comment lines and
     refusing any inline ['#'] on any non-comment arm line. In both shapes, the body is split on
     [";;"] and every non-empty segment must carry [')'] with no [';&'] fallthrough. Any other
     layout fails closed with an error naming [where]. *)
  let extract_case_entries ~where case_line rest =
    let header_tail =
      let raw = String.strip (Option.value_exn (after_case_in (String.lstrip case_line))) in
      if String.is_prefix raw ~prefix:"#" then "" else raw
    in
    let body_result =
      if not (String.is_empty header_tail) then
        if String.contains header_tail '#' then
          Error (where ^ ": inline '#' is not supported in single-line case")
        else
          match String.chop_suffix header_tail ~suffix:"esac" with
          | Some before
            when (not (String.is_empty before))
                 &&
                 match before.[String.length before - 1] with
                 | ' ' | '\t' | ';' -> true
                 | _ -> false ->
              Ok before
          | _ ->
              Error
                (where
               ^ ": unsupported case header layout (expected single-line '... esac' or multiline \
                  'case ... in' with empty tail)")
      else
        let rec collect acc = function
          | [] -> Error (where ^ ": unterminated case block (expected standalone 'esac' line)")
          | (_, line) :: tl ->
              if is_comment_line line then collect acc tl
              else if String.equal (String.strip line) "esac" then
                Ok (String.concat ~sep:"\n" (List.rev acc))
              else if String.contains line '#' then
                Error (where ^ ": inline '#' is not supported inside multiline case block")
              else collect (line :: acc) tl
        in
        collect [] rest
    in
    match body_result with
    | Error _ as err -> err
    | Ok body ->
        let rec parse_segments acc = function
          | [] -> Ok (List.rev acc)
          | seg :: tl -> (
              let trimmed = String.strip seg in
              if String.is_empty trimmed then parse_segments acc tl
              else
                match String.index trimmed ')' with
                | None -> Error (Printf.sprintf "%s: malformed case arm %S" where trimmed)
                | Some idx ->
                    let lhs = String.strip (String.sub trimmed ~pos:0 ~len:idx) in
                    let rhs =
                      String.strip
                        (String.sub trimmed ~pos:(idx + 1) ~len:(String.length trimmed - idx - 1))
                    in
                    if String.is_substring rhs ~substring:";&" then
                      Error
                        (Printf.sprintf "%s: unsupported fallthrough in case arm %S" where trimmed)
                    else parse_segments ((lhs, rhs) :: acc) tl)
        in
        parse_segments [] (split_double_semi body)

  let find_unique_case ?(header = "case ") ~where lines =
    let rec find_cases acc = function
      | [] -> List.rev acc
      | ((_, line) as cur) :: rest ->
          let l = String.lstrip line in
          let acc =
            if
              (not (is_comment_line line))
              && String.is_prefix l ~prefix:header
              && Option.is_some (after_case_in l)
            then (cur, rest) :: acc
            else acc
          in
          find_cases acc rest
    in
    extract_single ~what:(where ^ " case") (find_cases [] lines)

  let parse_case_block ~where ~allow_empty_quotes case_line rest =
    match extract_case_entries ~where case_line rest with
    | Error _ as err -> err
    | Ok entries -> (
        let non_wildcard =
          List.filter_map entries ~f:(fun (lhs, _) ->
              if String.equal lhs "*" then None else Some lhs)
        in
        match extract_single ~what:(where ^ " non-wildcard arm") non_wildcard with
        | Error _ as err -> err
        | Ok pat ->
            let raw = split_pipe pat in
            if List.is_empty raw then Error (where ^ ": empty case arm")
            else
              let parsed =
                List.map raw ~f:(fun tok ->
                    if allow_empty_quotes && String.equal tok "''" then Ok ""
                    else if is_ident tok then Ok tok
                    else Error (Printf.sprintf "%s: invalid case token %S" where tok))
              in
              Result.all parsed)

  let parse_case_arms ~where ~allow_empty_quotes lines =
    match find_unique_case ~where lines with
    | Error _ as err -> err
    | Ok ((_, case_line), rest) -> parse_case_block ~where ~allow_empty_quotes case_line rest

  let parse_fn_case_arms ~fn content =
    let where = Printf.sprintf "function %s" fn in
    match block_body ~where ~header:(fn ^ "() {") content with
    | Error _ as err -> err
    | Ok body -> parse_case_arms ~where ~allow_empty_quotes:false body

  let parse_batch_canonical content =
    let where = "function batch_canonical" in
    match block_body ~where ~header:"batch_canonical() {" content with
    | Error _ as err -> err
    | Ok body -> (
        match find_unique_case ~where body with
        | Error _ as err -> err
        | Ok ((_, case_line), rest) -> (
            match extract_case_entries ~where case_line rest with
            | Error _ as err -> err
            | Ok entries ->
                let non_wildcard =
                  List.filter entries ~f:(fun (lhs, _) -> not (String.equal lhs "*"))
                in
                Result.all
                  (List.map non_wildcard ~f:(fun (lhs, rhs) ->
                       if not (is_ident lhs) then
                         Error (Printf.sprintf "%s: invalid alias %S" where lhs)
                       else
                         match extract_between ~from:0 ~prefix:"printf '" ~suffix:"'" rhs with
                         | Some (canon, after)
                           when String.is_prefix rhs ~prefix:"printf '"
                                && String.is_empty
                                     (String.strip
                                        (String.sub rhs ~pos:after ~len:(String.length rhs - after)))
                                && is_ident canon ->
                             Ok (lhs, canon)
                         | _ ->
                             Error
                               (Printf.sprintf "%s: unparseable alias arm %S -> %S" where lhs rhs)))
            ))

  let parse_batch_auto_gpus content =
    let where = "batch_resolve Context.auto GPU loop" in
    match block_body ~where ~header:"batch_resolve() {" content with
    | Error _ as err -> err
    | Ok body -> (
        let rec find_loops acc = function
          | (_, l1) :: ((_, l2) :: _ as tl) ->
              let acc =
                if
                  String.is_prefix (String.lstrip l1) ~prefix:"for "
                  && String.is_substring l2 ~substring:"Context.auto"
                then l1 :: acc
                else acc
              in
              find_loops acc tl
          | _ -> List.rev acc
        in
        match extract_single ~what:where (find_loops [] body) with
        | Error _ as err -> err
        | Ok line -> (
            match extract_between ~from:0 ~prefix:" in " ~suffix:"; do" line with
            | None -> Error (Printf.sprintf "%s: unparseable for-loop %S" where line)
            | Some (words, after) ->
                let rest = String.sub line ~pos:after ~len:(String.length line - after) in
                if not (trailing_comment_or_empty rest) then
                  Error (Printf.sprintf "%s: unexpected trailing tokens in %S" where line)
                else validate_idents ~where (split_ws words)))

  let parse_named_case ~header ~allow_empty_quotes content =
    match find_unique_case ~header ~where:header (lines_with_numbers content) with
    | Error _ as err -> err
    | Ok ((_, line), rest) -> parse_case_block ~where:header ~allow_empty_quotes line rest

  let parse_machine_verify_backend_case =
    parse_named_case ~header:"case $backend in" ~allow_empty_quotes:true

  let parse_vendor_case = parse_named_case ~header:"case ${1:-} in" ~allow_empty_quotes:false

  let parse_far_words ~prefix ~suffix content =
    let matches =
      lines_with_numbers content
      |> List.filter_map ~f:(fun (_, line) -> String.chop_prefix (String.strip line) ~prefix)
    in
    match extract_single ~what:prefix matches with
    | Error _ as err -> err
    | Ok rest -> (
        match String.chop_suffix rest ~suffix with
        | None -> Error (Printf.sprintf "%s: expected suffix %S" prefix suffix)
        | Some words -> validate_idents ~where:prefix (split_ws words))

  let parse_far_fallback = parse_far_words ~prefix:{|*) gpu_backends="|} ~suffix:{|" ;;|}
  let parse_far_others = parse_far_words ~prefix:"for other in " ~suffix:"; do"

  let parse_affected_marker_backends content =
    let where = "affected-tests.sh %valid_marker_backend" in
    let matches =
      lines_with_numbers content
      |> List.filter ~f:(fun (_, line) ->
          (not (is_comment_line line))
          && String.is_substring line ~substring:"%valid_marker_backend"
          && String.is_substring line ~substring:"qw(")
    in
    match extract_single ~what:where matches with
    | Error _ as err -> err
    | Ok (_, line) -> (
        match extract_unique_between ~where ~prefix:"qw(" ~suffix:")" line with
        | Error _ as err -> err
        | Ok words -> validate_idents ~where (split_ws words))

  let parse_affected_default_backends content =
    let where = "affected-tests.sh ocannl-backend-default validation" in
    let non_comments =
      lines_with_numbers content |> List.filter ~f:(fun (_, line) -> not (is_comment_line line))
    in
    let rec find_pairs acc = function
      | (_, l1) :: ((_, l2) :: _ as tl) ->
          let acc =
            if
              String.is_substring l1 ~substring:"invalid backend"
              && String.is_substring l1 ~substring:"ocannl-backend-default:"
            then l2 :: acc
            else acc
          in
          find_pairs acc tl
      | _ -> List.rev acc
    in
    match extract_single ~what:where (find_pairs [] non_comments) with
    | Error _ as err -> err
    | Ok line -> (
        match extract_unique_between ~where ~prefix:"/^(?:" ~suffix:")$/" line with
        | Error _ as err -> err
        | Ok alts -> validate_idents ~where (String.split alts ~on:'|'))

  let parse_affected_gpu_grep_sites content =
    let is_gpu_site_line line =
      let l = String.lstrip line in
      (not (is_comment_line line))
      && (String.is_prefix l ~prefix:"push @gpu_stanzas"
         || String.is_prefix l ~prefix:"has_gpu"
            && String.is_prefix
                 (String.lstrip (String.drop_prefix l (String.length "has_gpu")))
                 ~prefix:"=>")
    in
    let matches =
      lines_with_numbers content |> List.filter ~f:(fun (_, line) -> is_gpu_site_line line)
    in
    if List.is_empty matches then Error "affected-tests.sh: no GPU grep sites found"
    else
      Result.all
        (List.map matches ~f:(fun (line_no, line) ->
             let where = Printf.sprintf "affected-tests.sh:%d GPU grep" line_no in
             match extract_unique_between ~where ~prefix:"/^(?:" ~suffix:")$/" line with
             | Error _ as err -> err
             | Ok alts ->
                 Result.map
                   (validate_idents ~where (String.split alts ~on:'|'))
                   ~f:(fun words -> (line_no, words))))

  let parse_affected_gpu_source content =
    let where = "affected-tests.sh sub gpu_source" in
    match block_body ~where ~header:"sub gpu_source {" content with
    | Error _ as err -> err
    | Ok body -> (
        let text = String.concat ~sep:"\n" (List.map body ~f:snd) in
        match
          ( extract_unique_between ~where:(where ^ " on_ regex") ~prefix:"\\bon_(?:" ~suffix:")\\b"
              text,
            extract_unique_between ~where:(where ^ " quoted regex") ~prefix:"\"(?:" ~suffix:")\""
              text )
        with
        | Ok on_alts, Ok quoted_alts -> (
            match
              ( validate_idents ~where:(where ^ " on_ regex") (String.split on_alts ~on:'|'),
                validate_idents ~where:(where ^ " quoted regex") (String.split quoted_alts ~on:'|')
              )
            with
            | Ok on_words, Ok quoted_words -> Ok (on_words, quoted_words)
            | (Error _ as err), _ | _, (Error _ as err) -> err)
        | (Error _ as err), _ | _, (Error _ as err) -> err)

  let is_cap_ident s =
    (not (String.is_empty s))
    && (match s.[0] with 'A' .. 'Z' | 'a' .. 'z' | '_' -> true | _ -> false)
    && String.for_all s ~f:(function
      | 'A' .. 'Z' | 'a' .. 'z' | '0' .. '9' | '_' -> true
      | _ -> false)

  let parse_affected_gpu_capability_preds content =
    let where = "affected-tests.sh $gpu_capability_pred_re" in
    let open_prefix = "my $gpu_capability_pred_re = qr/\\b(?:" in
    let close_line = ")\\b/x;" in
    let lines = lines_with_numbers content in
    let rec find_headers acc = function
      | [] -> List.rev acc
      | ((_, line) as cur) :: rest ->
          let l = String.lstrip line in
          let acc =
            if (not (is_comment_line line)) && String.is_prefix l ~prefix:open_prefix then
              (cur, rest) :: acc
            else acc
          in
          find_headers acc rest
    in
    match extract_single ~what:where (find_headers [] lines) with
    | Error _ as err -> err
    | Ok ((_, header_line), after_header) -> (
        let header_tail = String.chop_prefix_exn (String.lstrip header_line) ~prefix:open_prefix in
        if not (trailing_comment_or_empty header_tail) then
          Error (where ^ ": unexpected tokens after opening qr/\\b(?:")
        else
          let rec collect acc = function
            | [] -> Error (where ^ ": unterminated regex")
            | (_, line) :: _ when String.equal (String.strip line) close_line ->
                Ok (String.concat ~sep:" " (List.rev acc))
            | (_, line) :: rest ->
                if is_comment_line line then collect acc rest
                else if String.contains line '#' then
                  Error (where ^ ": inline '#' is not supported inside regex")
                else collect (line :: acc) rest
          in
          match collect [] after_header with
          | Error _ as err -> err
          | Ok body -> (
              let tokens =
                String.split body ~on:'|'
                |> List.map ~f:(String.strip ~drop:(function ' ' | '\t' -> true | _ -> false))
              in
              if List.is_empty tokens then Error (where ^ ": empty capability list")
              else
                match List.find tokens ~f:(Fn.non is_cap_ident) with
                | Some bad -> Error (Printf.sprintf "%s: invalid capability token %S" where bad)
                | None -> Ok tokens))
end

(* Derive the GPU-only capability facts directly from [facts_inconsistencies] on [BI.cc_facts],
   never from a second list of names (ahrefs/ocannl#2996).

   Exhaustive destructuring of [BI.cc_facts] and exhaustive matching on [queued_timing] and
   [select_blend_policy] ensure a new [backend_facts] field or variant fails to compile here rather
   than silently escaping the probe. Two fields are excluded because they are not capability
   predicates: - [grid_execution]: the discriminator itself ([binds_hardware_grid] is matched
   directly by [gpu_source] outside [$gpu_capability_pred_re]). - [node_ident_prefix]: the dialect's
   C identifier prefix (["t_"] vs [""]), not a capability predicate (the eighth relation in
   [facts_inconsistencies]). *)
let derive_gpu_capability_facts ~facts_inconsistencies =
  let BI.
        {
          grid_execution = _;
          workgroup_shared_placement;
          seeds_untuned_default;
          sinks_untuned_reductions;
          splits_untuned_reductions;
          queued_timing;
          retries_contended_window;
          host_load_attributable;
          node_ident_prefix = _;
          source_extension = _;
          select_blend_policy;
          renders_lane_bounds_check;
          disables_barrier_loop_unroll;
        } =
    BI.cc_facts
  in
  let queued_timing_name = function
    | BI.Queued_legacy -> "Queued_legacy"
    | BI.Queued_deep -> "Queued_deep"
  in
  let queued_timing_probes =
    List.filter_map [ BI.Queued_legacy; BI.Queued_deep ] ~f:(fun qt ->
        Option.some_if
          (not (BI.equal_queued_timing qt queued_timing))
          (queued_timing_name qt, { BI.cc_facts with queued_timing = qt }))
  in
  let select_blend_name = function
    | BI.No_blend -> "No_blend"
    | BI.Blend_load_free -> "Blend_load_free"
    | BI.Blend_serial_loop -> "Blend_serial_loop"
    | BI.Blend_speculable -> "Blend_speculable"
  in
  let select_blend_probes =
    List.filter_map [ BI.No_blend; BI.Blend_load_free; BI.Blend_serial_loop; BI.Blend_speculable ]
      ~f:(fun policy ->
        Option.some_if
          (not (BI.equal_select_blend_policy policy select_blend_policy))
          (select_blend_name policy, { BI.cc_facts with select_blend_policy = policy }))
  in
  let probes =
    [
      ( "workgroup_shared_placement",
        { BI.cc_facts with workgroup_shared_placement = not workgroup_shared_placement } );
      ( "seeds_untuned_default",
        { BI.cc_facts with seeds_untuned_default = not seeds_untuned_default } );
      ( "sinks_untuned_reductions",
        { BI.cc_facts with sinks_untuned_reductions = not sinks_untuned_reductions } );
      ( "splits_untuned_reductions",
        { BI.cc_facts with splits_untuned_reductions = not splits_untuned_reductions } );
      ( "retries_contended_window",
        { BI.cc_facts with retries_contended_window = not retries_contended_window } );
      ( "host_load_attributable",
        { BI.cc_facts with host_load_attributable = not host_load_attributable } );
      ("source_extension", { BI.cc_facts with source_extension = ".cu" });
      ( "renders_lane_bounds_check",
        { BI.cc_facts with renders_lane_bounds_check = not renders_lane_bounds_check } );
      ( "disables_barrier_loop_unroll",
        { BI.cc_facts with disables_barrier_loop_unroll = not disables_barrier_loop_unroll } );
    ]
    @ queued_timing_probes @ select_blend_probes
  in
  List.filter_map probes ~f:(fun (name, tweaked) ->
      Option.some_if (not (List.is_empty (facts_inconsistencies tweaked))) name)

(* Functions of [Autotune] wrapping GPU-only [backend_facts] predicates, not fields of
   [backend_facts] itself; named apart from the [facts_inconsistencies] derivation with their
   reason. *)
let autotune_gpu_capability_wrappers =
  [
    ("seeded_default_backend", "Autotune.seeded_default_backend wraps seeds_untuned_default");
    ("seeded_split_backend", "Autotune.seeded_split_backend wraps splits_untuned_reductions");
  ]

type derived_shell_vocab = {
  canonical : string list;
  accepted : string list;
  gpu : string list;
  cpu_accepted : string list;
  aliases : (string * string) list;
}

let derive_shell_vocab () =
  let canonical = List.map Backends.all_of_backend ~f:Backends.backend_name in
  let accepted = List.map Backends.accepted_names ~f:fst in
  let gpu =
    List.filter_map Backends.all_of_backend ~f:(fun b ->
        Option.some_if (BI.binds_hardware_grid (Backends.backend_facts b)) (Backends.backend_name b))
  in
  let cpu_accepted =
    List.filter_map Backends.accepted_names ~f:(fun (name, b) ->
        Option.some_if (BI.renders_on_host_pool (Backends.backend_facts b)) name)
  in
  let aliases = aliases_of Backends.accepted_names in
  { canonical; accepted; gpu; cpu_accepted; aliases }

(* Judgment call, not a derivation (build-and-test.md#pinning-the-relationship):
   [box_jobs_gpu_backend] names the GPU backends subject to Linux/WSL width hazards (the /dev/dxg
   bridge or native Linux GPU-slot caps). Metal is excluded on purpose -- macOS has neither hazard,
   and [batch_kind] still classifies Metal as GPU via [!box_jobs_cpu_backend]. Checked against
   [vocab.gpu] below so a renamed or removed exclusion fails as stale, and any newly added GPU
   backend fails the pin unless added or explicitly excluded here. *)
let box_jobs_gpu_exclusions =
  [
    ( "metal",
      "macOS Metal has no WSL /dev/dxg bridge or Linux GPU-slot width cap; batch_kind still \
       classifies it as GPU by negating box_jobs_cpu_backend" );
  ]

let check_shell_words ?(quiet = false) ~site ~expected parsed =
  let sorted l = List.sort l ~compare:String.compare in
  match parsed with
  | Error msg ->
      if not quiet then Stdio.eprintf "%s: parse error: %s\n" site msg;
      false
  | Ok found ->
      let found_s = sorted found and expected_s = sorted expected in
      let agree = List.equal String.equal found_s expected_s in
      if (not agree) && not quiet then
        Stdio.eprintf "%s has [%s]; expected [%s]\n" site (String.concat ~sep:"; " found_s)
          (String.concat ~sep:"; " expected_s);
      agree

let check_shell_aliases ?(quiet = false) ~site ~expected parsed =
  match parsed with
  | Error msg ->
      if not quiet then Stdio.eprintf "%s: parse error: %s\n" site msg;
      false
  | Ok found ->
      let found_s = spelled found and expected_s = spelled expected in
      let agree = List.equal String.equal found_s expected_s in
      if (not agree) && not quiet then
        Stdio.eprintf "%s has [%s]; expected [%s]\n" site (String.concat ~sep:"; " found_s)
          (String.concat ~sep:"; " expected_s);
      agree

let () =
  let vocab = derive_shell_vocab () in
  let read_tool name = Stdio.In_channel.read_all ("../../tools/" ^ name) in
  let batch_backends = read_tool "batch-backends.sh" in
  let box_jobs = read_tool "box-jobs.sh" in
  let machine_verify = read_tool "machine-verify.sh" in
  let far = read_tool "machine-verify-far.sh" in
  let vendor = read_tool "vendor-idents-check.sh" in
  let affected_tests = read_tool "affected-tests.sh" in
  let batch_all = Shell_vocab.parse_var_words ~var:"BATCH_ALL_BACKENDS" batch_backends in
  let batch_known = Shell_vocab.parse_fn_case_arms ~fn:"batch_known_backend" batch_backends in
  let batch_canon = Shell_vocab.parse_batch_canonical batch_backends in
  let batch_auto_gpu = Shell_vocab.parse_batch_auto_gpus batch_backends in
  let box_gpu = Shell_vocab.parse_fn_case_arms ~fn:"box_jobs_gpu_backend" box_jobs in
  let box_cpu = Shell_vocab.parse_fn_case_arms ~fn:"box_jobs_cpu_backend" box_jobs in
  let mv_backend = Shell_vocab.parse_machine_verify_backend_case machine_verify in
  let gpu_lists =
    [
      ("tools/machine-verify-far.sh resolution fallback", Shell_vocab.parse_far_fallback far);
      ("tools/machine-verify-far.sh optional-library control", Shell_vocab.parse_far_others far);
      ("tools/vendor-idents-check.sh backend case", Shell_vocab.parse_vendor_case vendor);
    ]
  in
  let aff_marker = Shell_vocab.parse_affected_marker_backends affected_tests in
  let aff_default = Shell_vocab.parse_affected_default_backends affected_tests in
  let aff_gpu_greps = Shell_vocab.parse_affected_gpu_grep_sites affected_tests in
  let aff_gpu_source = Shell_vocab.parse_affected_gpu_source affected_tests in
  let aff_gpu_cap_preds = Shell_vocab.parse_affected_gpu_capability_preds affected_tests in
  Verdict.p "tools/batch-backends.sh BATCH_ALL_BACKENDS is exactly OCANNL's canonical backends"
    (check_shell_words ~site:"tools/batch-backends.sh (BATCH_ALL_BACKENDS)"
       ~expected:vocab.canonical batch_all);
  Verdict.p "tools/batch-backends.sh batch_known_backend is exactly OCANNL's accepted backend names"
    (check_shell_words ~site:"tools/batch-backends.sh (batch_known_backend)"
       ~expected:vocab.accepted batch_known);
  Verdict.p "tools/batch-backends.sh batch_canonical maps exactly OCANNL's deprecated aliases"
    (check_shell_aliases ~site:"tools/batch-backends.sh (batch_canonical)" ~expected:vocab.aliases
       batch_canon);
  Verdict.p
    "tools/batch-backends.sh batch_resolve Context.auto fallback is exactly OCANNL's GPU backends"
    (check_shell_words ~site:"tools/batch-backends.sh (batch_resolve Context.auto)"
       ~expected:vocab.gpu batch_auto_gpu);
  let excluded_gpu_names = List.map box_jobs_gpu_exclusions ~f:fst in
  let stale_gpu_exclusions ~gpu_backends exclusions =
    List.filter exclusions ~f:(fun name -> not (List.mem gpu_backends name ~equal:String.equal))
  in
  let stale_exclusions = stale_gpu_exclusions ~gpu_backends:vocab.gpu excluded_gpu_names in
  List.iter stale_exclusions ~f:(fun name ->
      Stdio.eprintf "box_jobs_gpu_exclusions: %S is not an OCANNL GPU backend ([%s])\n" name
        (String.concat ~sep:"; " vocab.gpu));
  Verdict.p_empty "every named box_jobs_gpu_backend exclusion is an OCANNL GPU backend"
    ~over:excluded_gpu_names stale_exclusions;
  let expected_box_jobs_gpu =
    List.filter vocab.gpu ~f:(fun b -> not (List.mem excluded_gpu_names b ~equal:String.equal))
  in
  Verdict.p
    "tools/box-jobs.sh box_jobs_gpu_backend is OCANNL's GPU backends minus its named Metal \
     exclusion"
    (check_shell_words ~site:"tools/box-jobs.sh (box_jobs_gpu_backend)"
       ~expected:expected_box_jobs_gpu box_gpu);
  Verdict.p "tools/box-jobs.sh box_jobs_cpu_backend is exactly OCANNL's accepted CPU backend names"
    (check_shell_words ~site:"tools/box-jobs.sh (box_jobs_cpu_backend)" ~expected:vocab.cpu_accepted
       box_cpu);
  Verdict.p
    "tools/machine-verify.sh --backend case is exactly empty plus OCANNL's canonical backends"
    (check_shell_words ~site:"tools/machine-verify.sh (case $backend)"
       ~expected:("" :: vocab.canonical) mv_backend);
  List.iter gpu_lists ~f:(fun (site, parsed) ->
      Verdict.p
        (site ^ " lists exactly OCANNL's GPU backends")
        (check_shell_words ~site ~expected:vocab.gpu parsed));
  Verdict.p
    "tools/affected-tests.sh valid_marker_backend is exactly OCANNL's canonical backends plus none"
    (check_shell_words ~site:"tools/affected-tests.sh (%valid_marker_backend)"
       ~expected:("none" :: vocab.canonical) aff_marker);
  Verdict.p
    "tools/affected-tests.sh ocannl-backend-default validation is OCANNL's canonical backends"
    (check_shell_words ~site:"tools/affected-tests.sh (ocannl-backend-default)"
       ~expected:vocab.canonical aff_default);
  let gpu_grep_sites =
    match aff_gpu_greps with
    | Ok sites -> sites
    | Error msg ->
        Stdio.eprintf "tools/affected-tests.sh (GPU grep sites): %s\n" msg;
        []
  in
  let bad_gpu_greps =
    List.filter gpu_grep_sites ~f:(fun (line, found) ->
        not
          (check_shell_words
             ~site:(Printf.sprintf "tools/affected-tests.sh:%d (GPU grep)" line)
             ~expected:vocab.gpu (Ok found)))
  in
  Verdict.p_empty
    "tools/affected-tests.sh GPU stanza/default regexes are each OCANNL's GPU backends"
    ~over:gpu_grep_sites bad_gpu_greps;
  let gpu_source_ok =
    match aff_gpu_source with
    | Error msg ->
        Stdio.eprintf "tools/affected-tests.sh (sub gpu_source): %s\n" msg;
        false
    | Ok (on_prefix, quoted) ->
        let ok1 =
          check_shell_words ~site:"tools/affected-tests.sh (sub gpu_source on_ regex)"
            ~expected:vocab.gpu (Ok on_prefix)
        in
        let ok2 =
          check_shell_words ~site:"tools/affected-tests.sh (sub gpu_source quoted regex)"
            ~expected:vocab.gpu (Ok quoted)
        in
        ok1 && ok2
  in
  Verdict.p "tools/affected-tests.sh gpu_source regexes are each OCANNL's GPU backends"
    gpu_source_ok;
  let derived_gpu_cap_facts =
    derive_gpu_capability_facts ~facts_inconsistencies:BI.facts_inconsistencies
  in
  let autotune_wrapper_names = List.map autotune_gpu_capability_wrappers ~f:fst in
  let expected_gpu_cap_preds = derived_gpu_cap_facts @ autotune_wrapper_names in
  Verdict.p
    "tools/affected-tests.sh gpu_capability_pred_re is exactly the facts_inconsistencies GPU-only \
     capability facts plus the named Autotune wrappers"
    (check_shell_words ~site:"tools/affected-tests.sh ($gpu_capability_pred_re)"
       ~expected:expected_gpu_cap_preds aff_gpu_cap_preds);
  let render_gpu_cap_re names =
    Printf.sprintf "my $gpu_capability_pred_re = qr/\\b(?:\n  %s\n)\\b/x;\n"
      (String.concat ~sep:" | " names)
  in
  let removed_gpu_cap =
    match derived_gpu_cap_facts with _ :: tl -> tl @ autotune_wrapper_names | [] -> []
  in
  Verdict.p "control: adding a name to gpu_capability_pred_re is reported"
    (not
       (check_shell_words ~quiet:true ~site:"ctl" ~expected:expected_gpu_cap_preds
          (Shell_vocab.parse_affected_gpu_capability_preds
             (render_gpu_cap_re ("host_load_attributable" :: expected_gpu_cap_preds)))));
  Verdict.p "control: removing a name from gpu_capability_pred_re is reported"
    (not
       (check_shell_words ~quiet:true ~site:"ctl" ~expected:expected_gpu_cap_preds
          (Shell_vocab.parse_affected_gpu_capability_preds (render_gpu_cap_re removed_gpu_cap))));
  Verdict.p
    "control: a new GPU-only fact in facts_inconsistencies fails gpu_capability_pred_re parity"
    (let extended_inconsistencies facts =
       BI.facts_inconsistencies facts
       @ Option.to_list
           (Option.some_if
              ((not facts.BI.host_load_attributable) && not (BI.binds_hardware_grid facts))
              "synthetic GPU-only host_load_attributable")
     in
     let extended_expected =
       derive_gpu_capability_facts ~facts_inconsistencies:extended_inconsistencies
       @ autotune_wrapper_names
     in
     not (check_shell_words ~quiet:true ~site:"ctl" ~expected:extended_expected aff_gpu_cap_preds));
  (* Synthetic controls for the shell vocabulary pins: a hypothetical backend fails every affected
     site, duplicates fail even when the set matches, stale exclusions are refused, unparseable
     sites fail closed, and comments are past the boundary. *)
  let gpu_with_vulkan = "vulkan" :: vocab.gpu in
  let canonical_with_vulkan = "vulkan" :: vocab.canonical in
  let accepted_with_vulkan = "vulkan" :: vocab.accepted in
  let gpu_site_checks =
    [
      check_shell_words ~quiet:true ~site:"ctl" ~expected:canonical_with_vulkan batch_all;
      check_shell_words ~quiet:true ~site:"ctl" ~expected:accepted_with_vulkan batch_known;
      check_shell_words ~quiet:true ~site:"ctl" ~expected:gpu_with_vulkan batch_auto_gpu;
      check_shell_words ~quiet:true ~site:"ctl"
        ~expected:
          (List.filter gpu_with_vulkan ~f:(fun b ->
               not (List.mem excluded_gpu_names b ~equal:String.equal)))
        box_gpu;
      check_shell_words ~quiet:true ~site:"ctl" ~expected:("" :: canonical_with_vulkan) mv_backend;
      check_shell_words ~quiet:true ~site:"ctl" ~expected:("none" :: canonical_with_vulkan)
        aff_marker;
      check_shell_words ~quiet:true ~site:"ctl" ~expected:canonical_with_vulkan aff_default;
    ]
    @ List.map gpu_lists ~f:(fun (site, parsed) ->
        check_shell_words ~quiet:true ~site ~expected:gpu_with_vulkan parsed)
    @ List.map gpu_grep_sites ~f:(fun (_, found) ->
        check_shell_words ~quiet:true ~site:"ctl" ~expected:gpu_with_vulkan (Ok found))
    @
    match aff_gpu_source with
    | Error _ -> [ true ]
    | Ok (on_prefix, quoted) ->
        [
          check_shell_words ~quiet:true ~site:"ctl" ~expected:gpu_with_vulkan (Ok on_prefix);
          check_shell_words ~quiet:true ~site:"ctl" ~expected:gpu_with_vulkan (Ok quoted);
        ]
  in
  Verdict.p_none
    "control: adding a hypothetical GPU backend fails every canonical, accepted and GPU shell site"
    gpu_site_checks ~f:Fn.id;
  Verdict.p
    "control: adding a hypothetical CPU backend fails box_jobs_cpu_backend and batch_canonical"
    ((not
        (check_shell_words ~quiet:true ~site:"ctl" ~expected:("wasm_cc" :: vocab.cpu_accepted)
           box_cpu))
    && not
         (check_shell_aliases ~quiet:true ~site:"ctl"
            ~expected:(("old_wasm_cc", "wasm_cc") :: vocab.aliases)
            batch_canon));
  let canonical_words = String.concat ~sep:" " vocab.canonical in
  let duplicate_words =
    match vocab.canonical with first :: _ -> canonical_words ^ " " ^ first | [] -> ""
  in
  Verdict.p "control: a duplicate name in a shell vocabulary list is refused"
    (not
       (check_shell_words ~quiet:true ~site:"ctl" ~expected:vocab.canonical
          (Shell_vocab.parse_var_words ~var:"BATCH_ALL_BACKENDS"
             (Printf.sprintf "BATCH_ALL_BACKENDS=\"%s\"" duplicate_words))));
  Verdict.p "control: a stale named exclusion on box_jobs_gpu_backend is refused"
    (not
       (List.is_empty
          (stale_gpu_exclusions ~gpu_backends:vocab.gpu ("__stale_backend__" :: excluded_gpu_names))));
  let gpu_alts = String.concat ~sep:"|" vocab.gpu in
  let box_gpu_pipe = String.concat ~sep:" | " expected_box_jobs_gpu in
  let canonical_pipe = String.concat ~sep:" | " vocab.canonical in
  let alias_arm_lines =
    List.map vocab.aliases ~f:(fun (alias, canon) ->
        Printf.sprintf "    %s) printf '%s' ;;" alias canon)
    |> String.concat ~sep:"\n"
  in
  let header_arm_batch_canonical =
    Printf.sprintf
      "batch_canonical() {\n\
      \  case $1 in cc) printf 'hip' ;;\n\
       %s\n\
      \    *) printf '%%s' \"$1\" ;;\n\
      \  esac\n\
       }\n"
      alias_arm_lines
  in
  Verdict.p "control: a missing or unparseable shell site fails closed"
    (Result.is_error (Shell_vocab.parse_var_words ~var:"BATCH_ALL_BACKENDS" "")
    && Result.is_error
         (Shell_vocab.parse_var_words ~var:"BATCH_ALL_BACKENDS"
            {|BATCH_ALL_BACKENDS="$DYNAMIC_LIST"|})
    && Result.is_error (Shell_vocab.parse_fn_case_arms ~fn:"box_jobs_gpu_backend" "")
    && Result.is_error
         (Shell_vocab.parse_fn_case_arms ~fn:"box_jobs_gpu_backend"
            (Printf.sprintf
               "box_jobs_gpu_backend() {\n\
               \  case ${1:-} in %s) return 0 ;; vulkan) return 0 ;; *) return 1 ;; esac\n\
                }\n"
               box_gpu_pipe))
    && Result.is_error (Shell_vocab.parse_machine_verify_backend_case "")
    && Result.is_error (Shell_vocab.parse_vendor_case "case ${1:-} in $dynamic) ;; esac")
    && Result.is_error (Shell_vocab.parse_far_fallback {|*) gpu_backends="$dynamic" ;;|})
    && Result.is_error (Shell_vocab.parse_far_others "for other in $dynamic; do")
    && Result.is_error
         (Shell_vocab.parse_machine_verify_backend_case
            (Printf.sprintf
               "case $backend in\n  '' | %s) ;; vulkan) ;;\n  *) die \"unknown\" ;;\nesac\n"
               canonical_pipe))
    && Result.is_error
         (Shell_vocab.parse_machine_verify_backend_case
            (Printf.sprintf
               "case $backend in\n\
               \  '' | %s) # esac\n\
               \    ;;\n\
               \  vulkan) ;;\n\
               \  *) die \"unknown\" ;;\n\
                esac\n"
               canonical_pipe))
    && Result.is_error (Shell_vocab.parse_batch_canonical header_arm_batch_canonical)
    && Result.is_error (Shell_vocab.parse_affected_gpu_grep_sites "")
    && Result.is_error (Shell_vocab.parse_affected_gpu_capability_preds "")
    && Result.is_error
         (Shell_vocab.parse_affected_gpu_capability_preds
            "my $gpu_capability_pred_re = qr/\\b(?:\n  foo bar\n)\\b/x;\n")
    && Result.is_error
         (Shell_vocab.parse_affected_gpu_capability_preds
            "my $gpu_capability_pred_re = qr/\\b(?:\n  | Queued_deep\n)\\b/x;\n")
    && Result.is_error
         (Shell_vocab.parse_affected_gpu_grep_sites
            (Printf.sprintf
               "  has_gpu => (grep { /^(?:%s)$/ } @bks) ? 1 : 0,\n\
               \  has_gpu => (grep { $_ eq \"cuda\" } @eff_bks) ? 1 : 0,\n"
               gpu_alts)));
  Verdict.p "control: past the boundary, a comment line restating a list is ignored"
    (check_shell_words ~quiet:true ~site:"ctl" ~expected:vocab.canonical
       (Shell_vocab.parse_var_words ~var:"BATCH_ALL_BACKENDS"
          (Printf.sprintf "# BATCH_ALL_BACKENDS=\"bogus\"\nBATCH_ALL_BACKENDS=\"%s\"\n"
             canonical_words)))
