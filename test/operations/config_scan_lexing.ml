(** How both configuration scanners read a source file, exercised directly.

    [Config_key_scan] decides what counts as code, so every one of its mistakes is silent by
    construction: keys that vanish from a scan look exactly like keys that were never read. Four
    rounds of review on PR #340 found such bugs one at a time -- prose read as a call site, a quoted
    string inside a comment read as a nested comment, a character literal opening a string, an
    escaped literal losing its value -- which is the argument for testing on hostile input rather
    than on the library sources that happen to exist today.

    The scanner parses, with the compiler's own parser behind ppxlib, so most of these are
    regression cases rather than live hazards. They are kept because that is the point: they are
    what says so. *)

open Base
module Scan = Test_scan.Config_key_scan
module Attempt = Test_scan.Scan_attempt

let printf = Stdio.printf

(* Failures go through [Verdict], so that a regression exits nonzero instead of being `dune
   promote`d into the golden as the expected output (gh-ocannl-601). *)
let fail fmt = Printf.ksprintf Verdict.fail fmt

(* A key that MUST be found is spelled with the marker; a key that must NOT be found sits in prose
   or in a blanked body. Each case pairs a snippet with the keys the scan should report. *)
let cases =
  [
    ("plain call site", {ocaml|let x = get ~arg_name:"alpha" ~default:""|ocaml}, [ "alpha" ]);
    ( "optional-parameter default",
      {ocaml|let f ?(arg_name = "beta") () = get ~arg_name ~default:""|ocaml},
      [ "beta" ] );
    ( "prose in a comment is not a call site",
      {ocaml|(* pass ~arg_name:"phantom" here *) let x = get ~arg_name:"gamma" ~default:""|ocaml},
      [ "gamma" ] );
    ( "nested comments close in the right order",
      {ocaml|(* outer (* inner ~arg_name:"phantom" *) still comment *) let x = get ~arg_name:"delta" ~default:""|ocaml},
      [ "delta" ] );
    ( "a string inside a comment does not swallow the file",
      {ocaml|(* the "(*" spelling *) let x = get ~arg_name:"epsilon" ~default:""|ocaml},
      [ "epsilon" ] );
    ( "a quoted string inside a comment is not a nested comment",
      {ocaml|(* example: {| (* text |} *) let x = get ~arg_name:"zeta" ~default:""|ocaml},
      [ "zeta" ] );
    ( "a tagged quoted string inside a comment",
      {ocaml|(* example: {sql| (* |sql} *) let x = get ~arg_name:"eta" ~default:""|ocaml},
      [ "eta" ] );
    ( "a double quote as a character literal does not open a string",
      {ocaml|let q = '"'
let x = get ~arg_name:"theta" ~default:""|ocaml},
      [ "theta" ] );
    ( "an escaped quote inside a string does not end it",
      {ocaml|let s = "a \" (* not a comment *)"
let x = get ~arg_name:"iota" ~default:""|ocaml},
      [ "iota" ] );
    ( "a backslash-backslash char literal does not eat the closing quote",
      {ocaml|let c = '\\'
let x = get ~arg_name:"kappa" ~default:""|ocaml},
      [ "kappa" ] );
    ( "a type variable is not a character literal",
      {ocaml|let f (x : 'a list) = x let y = get ~arg_name:"lambda" ~default:""|ocaml},
      [ "lambda" ] );
    ( "a record literal is not a quoted string",
      {ocaml|let r = { field } let x = get ~arg_name:"mu" ~default:""|ocaml},
      [ "mu" ] );
    (* Round 3. The first two are forms the compiler accepts that a textual scan mis-read; the third
       is one the review proposed which OCaml does not actually accept as a delimiter -- `{foo2|`
       lexes as `{`, `foo2`, `|`, so the tag rule is lowercase and underscore only. *)
    ( "a character literal inside a comment does not open a string",
      {ocaml|(* the quote character is '"' *) let x = get ~arg_name:"nu" ~default:""|ocaml},
      [ "nu" ] );
    ( "an extension quoted string inside a comment",
      {ocaml|(* example: {%ext| (* text |} *) let x = get ~arg_name:"xi" ~default:""|ocaml},
      [ "xi" ] );
    (* Optional-argument application, in every spelling: with a literal it IS a read, punned or
       applied to an expression it is not. *)
    ( "optional application with a literal is a read",
      {ocaml|let x = get_style ?arg_name:"pi" ()|ocaml},
      [ "pi" ] );
    ( "optional application of a variable reads no literal key",
      {ocaml|let g name = get_style ?arg_name:(Some name) () let x = get ~arg_name:"rho" ~default:""|ocaml},
      [ "rho" ] );
    ( "a punned optional argument reads no literal key",
      {ocaml|let g ?arg_name () = get_style ?arg_name () let x = get ~arg_name:"sigma" ~default:""|ocaml},
      [ "sigma" ] );
    (* A call site spelled inside a STRING is not a call site either -- the token stream never
       looks inside a literal, where the old textual scan happily found a phantom key. *)
    (* Round 4. The lexer's decoded value, not the source slice: a continuation line makes the two
       differ, and the slice would be dropped as malformed while the check still saw a literal --
       an unregistered key slipping past both scanners. *)
    ( "an escaped-newline continuation decodes to the real key",
      "let x = get ~arg_name:\"undocu\\\n   mented\" ~default:\"\"",
      [ "undocumented" ] );
    ( "an escape sequence decodes to the real key",
      {ocaml|let x = get ~arg_name:"tab	here" ~default:""|ocaml},
      [ "tab\there" ] );
    ( "a typed optional default is still a literal default",
      {ocaml|let get_style ?(arg_name : string = "typed_default") () = arg_name|ocaml},
      [ "typed_default" ] );
    ( "an empty literal names no key, so no key is read",
      {ocaml|let x = get ~arg_name:"" ~default:""|ocaml},
      [] );
    ( "a call site quoted inside a string literal is not a read",
      {ocaml|let doc = "pass ~arg_name:\"phantom\" here" let x = get ~arg_name:"tau" ~default:""|ocaml},
      [ "tau" ] );
  ]

(* The other half of what the check needs from the lexer: which uses are NOT literals. A helper
   forwarding the key -- in any spelling -- must show up here, or it hides every key routed through
   it. *)
let non_literal_cases =
  [
    ("labelled variable", {ocaml|let f name = get ~arg_name:name ~default:""|ocaml}, 1);
    (* An empty literal is a literal: it is NOT reported here, which is why the consistency test
       reports it separately rather than trusting the census to notice its absence. *)
    ("empty literal is still a literal", {ocaml|let x = get ~arg_name:"" ~default:""|ocaml}, 0);
    ("punned label", {ocaml|let f ~arg_name = get ~arg_name ~default:""|ocaml}, 2);
    ("optional application of an expression", {ocaml|let f name = g ?arg_name:(Some name)|ocaml}, 1);
    ("punned optional", {ocaml|let f ?arg_name () = g ?arg_name ()|ocaml}, 2);
    ("literals are not reported", {ocaml|let x = get ~arg_name:"k" ~default:""|ocaml}, 0);
    ("prose is not reported", {ocaml|(* ~arg_name and ?arg_name *) let x = 1|ocaml}, 0);
  ]

(* Where a use sits, which is what decides whether an exemption covers it. A documentation comment
   is not a definition, however much its text looks like one. *)
let definition_cases =
  [
    ( "a plain definition",
      {ocaml|let get_global_arg x = x
let other y = get ~arg_name:y|ocaml},
      Some "other" );
    ( "a rec definition",
      {ocaml|let rec loop x = loop x
let other y = get ~arg_name:y|ocaml},
      Some "other" );
    ( "a doc comment quoting a column-zero binding is not a definition",
      {ocaml|let real x = x
(** an example:
let get_global_arg
    is only prose *)
let other y = get ~arg_name:y|ocaml},
      Some "other" );
    ( "a nameless binding lends no name, so nothing can be exempt in it",
      {ocaml|let get_global_arg x = x
let () = ignore (get ~arg_name:name)|ocaml},
      None );
    ( "a named local helper is its own definition, not its host",
      {ocaml|let get_global_arg x =
  let hidden name = get ~arg_name:name in
  hidden x|ocaml},
      Some "hidden (nested)" );
    ( "an aliased local helper is still a helper",
      {ocaml|let get_global_arg x =
  let (hidden as alias) = fun name -> get ~arg_name:name in
  ignore alias;
  hidden x|ocaml},
      Some "hidden (nested)" );
    (* No binding at all, so no name, so exempt nowhere. Keying on the lambda is what makes this
       case exist; a rule about binding forms could not have reached it. *)
    ( "an inline anonymous function can be exempt nowhere",
      {ocaml|let get_global_arg x = List.map (fun name -> get ~arg_name:name) x|ocaml},
      Some "<anonymous function> (nested)" );
    ( "a nameless local binding is transparent, so its host keeps the use",
      {ocaml|let get_global_arg x =
  let a, b = (get ~arg_name:x ~default:"", x) in
  (a, b)|ocaml},
      Some "get_global_arg" );
    ( "a binding inside a module is qualified, so it cannot borrow an exemption",
      {ocaml|let get_global_arg x = x
module M = struct
  let inner () = get ~arg_name:name
end|ocaml},
      Some "M.inner (nested)" );
    ( "a nested binding reusing an exempt name stays qualified",
      {ocaml|let real x = x
module Sneaky = struct
  let get_global_arg name = get ~arg_name:name
end|ocaml},
      Some "Sneaky.get_global_arg (nested)" );
    ( "a binding inside open struct is not bare",
      {ocaml|let real x = x
open struct
  let get_global_arg name = get ~arg_name:name
end|ocaml},
      Some "_.get_global_arg (nested)" );
    ( "a binding inside include struct is not bare",
      {ocaml|let real x = x
include struct
  let get_global_arg name = get ~arg_name:name
end|ocaml},
      Some "_.get_global_arg (nested)" );
    ( "a binding inside a structure-level extension is not bare",
      {ocaml|let real x = x
[%%ext
let get_global_arg name = get ~arg_name:name]|ocaml},
      Some "_.get_global_arg (nested)" );
    (* The name here is NOT prefixed -- a packed module is not one of the forms the path machinery
       knows -- and that is the point: the exemption reads `top_level`, which is false because this
       binding is not one of the root structure's own. A form the reader-facing path misses still
       cannot widen an exemption. *)
    ( "a binding inside a first-class module expression is not bare",
      {ocaml|let real x = x
let m = (module struct
  let get_global_arg name = get ~arg_name:name
end : S)|ocaml},
      Some "get_global_arg (nested)" );
    ( "siblings of a let-and group are told apart",
      {ocaml|let get_global_arg x = x
and other name = get ~arg_name:name|ocaml},
      Some "other" );
    ( "an ordinary comment quoting a binding is not a definition",
      {ocaml|let real x = x
(* let get_global_arg *)
let other y = get ~arg_name:y|ocaml},
      Some "other" );
    (* `let module M = … in …` is `Pexp_letmodule`, which the path machinery does not descend, so
       the binding's name arrives without M's prefix. What the case pins is the second half: the
       binding is `(nested)`, and `top_level` is what an exemption reads, so a name introduced this
       way is exempt nowhere.

       That the first half is stable enough to pin at all is the scanner reading ppxlib's parse tree
       rather than the compiler's -- 5.5 spells this construct as a structure item inside an
       expression, and ppxlib migrates it back to the constructor matched here. *)
    ( "a local module's binding is nested, so it is exempt nowhere",
      {ocaml|let real x = x
let f () =
  let module M = struct let get_global_arg name = get ~arg_name:name end in
  M.get_global_arg|ocaml},
      Some "get_global_arg (nested)" );
  ]

(* The other spelling of a read: a field of the resolved settings record. Prose naming one is not a
   read of it. *)
let settings_cases =
  [
    ("a field read", {ocaml|let x = Utils.settings.large_models|ocaml}, [ "large_models" ]);
    ( "a field named in a doc comment is not a read",
      {ocaml|(** see Utils.settings.large_models *) let x = 1|ocaml},
      [] );
    ( "a module-qualified field label names the same read",
      {ocaml|let x = Utils.settings.Utils.large_models|ocaml},
      [ "large_models" ] );
    ( "a functor-application elsewhere does not crash the scan",
      {ocaml|let e = Set.Make(String).empty
let x = Utils.settings.large_models|ocaml},
      [ "large_models" ] );
    (* An applied path in expression position is NOT a settings read, for the parser's reason rather
       than the scanner's: OCaml reads `F(X)` as a constructor application, so this is a field
       access over an expression and its receiver is no identifier at all. Pinned because a review
       round asked the scanner to preserve a shape the language does not produce. *)
    ( "an applied path in expression position is not an identifier, so not a read",
      {ocaml|let x = F(X).Utils.settings.large_models|ocaml},
      [] );
    ( "an unqualified record of the same shape is not a read",
      {ocaml|let x = Low_level.virtualize_settings.max_visits|ocaml},
      [] );
    ( "a predicate call folds in its threshold",
      {ocaml|let x = Utils.debug_log_from_routines ()|ocaml},
      [ "debug_log_from_routines"; "log_level" ] );
    ( "a predicate merely mentioned in prose is not a call",
      {ocaml|(* debug_log_from_routines () decides *) let x = 1|ocaml},
      [] );
  ]

(* A predicate is named in two places -- the census that folds its keys out of a CALL, and the check
   that refuses it handed around as a VALUE -- and while those were two hand-written lists, a
   predicate reaching only the second lost its keys from the census in silence (gh-ocannl-750). One
   table names them now, so what is left to pin is that every entry of it is honoured at both
   positions. Generated from the table for that reason: a restated copy would check that the copy
   still says what it says, while a case per entry fails the moment a site stops consulting the
   table. The keys an entry carries are anchored by the literal case above; here they come from the
   table, since what is under test is the reach of the entries and not their contents. *)
let predicate_position_cases = Scan.settings_predicates

(* gh-ocannl-723: which sources call [Test_utils.Generated.init], the source side of the rule that
   keeps the initializer out of library modules.

   The hostile input here is the repository's own: [test/support/generated.ml] names its own
   [Generated.init] in half a dozen doc comments and error messages, and [generated_provenance.ml]
   asserts on a string literal quoting one of them -- so a text scan would read the module that
   DEFINES the initializer as its heaviest caller. The spellings on the other side are the three the
   tests actually use, and the alias is the one most of them take. *)
let generated_init_cases =
  [
    ( "written out",
      {ocaml|let () = Test_utils.Generated.init ~backend_name|ocaml},
      [ "Test_utils.Generated.init" ] );
    ( "through the module alias the tests use",
      {ocaml|module Generated = Test_utils.Generated
let () = Generated.init ~backend_name|ocaml},
      [ "Generated.init" ] );
    ( "through an alias of any other name",
      {ocaml|module G = Test_utils.Generated
let () = G.init ~backend_name|ocaml},
      [ "G.init" ] );
    ( "under an open of the module",
      {ocaml|open Test_utils.Generated
let () = init ~backend_name|ocaml},
      [ "init" ] );
    (* Each of those has an expression spelling, and a pass that knew only the structure ones read
       the bare `init` below as somebody else's function -- an unrecognised caller, which looks
       exactly like a stanza with nothing to declare (Codex P2, round 1). *)
    ( "under an expression-scoped open",
      {ocaml|let () = let open Test_utils.Generated in init ~backend_name|ocaml},
      [ "init" ] );
    ( "through a locally bound module",
      {ocaml|let () = let module G = Test_utils.Generated in G.init ~backend_name|ocaml},
      [ "G.init" ] );
    ( "under an include, which puts init in scope under no name of its own",
      {ocaml|include Test_utils.Generated
let () = init ~backend_name|ocaml},
      [ "init" ] );
    (* A bare `init` is one only under that open: nothing else makes it this function, and reading
       it as one would make a caller of every module with an initializer. *)
    ( "a bare init without the open is somebody else's function",
      {ocaml|let init () = () 
let () = init ()|ocaml},
      [] );
    (* The match is by NAME, and a module called `Generated` is read as the one wherever it was
       bound. Over-reading is the safe direction of the two: a declaration too many makes dune rerun
       a stanza it need not have, while one too few is the stale run this rule exists to prevent. *)
    ( "a module called Generated is read by its name, whatever it was bound to",
      {ocaml|module Generated = Somewhere.Else
let () = Generated.init ~backend_name|ocaml},
      [ "Generated.init" ] );
    (* The one this check exists for: the module that defines the initializer names it in prose and
       in the message it raises, and calls it nowhere. *)
    (* An alias of an alias reaches the same function, and a first pass that recorded `G` without
       consulting what it had recorded read `H.init` as somebody else's (Codex P2, round 2). *)
    ( "through a chain of aliases",
      {ocaml|module G = Test_utils.Generated
module H = G
let () = H.init ~backend_name|ocaml},
      [ "H.init" ] );
    (* A signature constraint wraps the path without changing which module it names (Codex P2, round
       4). *)
    ( "through an alias carrying a signature constraint",
      {ocaml|module G : module type of Test_utils.Generated = Test_utils.Generated
let () = G.init ~backend_name|ocaml},
      [ "G.init" ] );
    ( "a doc comment naming it is not a call",
      {ocaml|(** [Test_utils.Generated.init] must be called before any compile. *)
let uninitialized () = ()|ocaml},
      [] );
    ( "a string literal quoting it is not a call",
      {ocaml|let message = "Test_utils.Generated.init ~backend_name must be called before any compile"|ocaml},
      [] );
    ( "a different function of the module is not the initializer",
      {ocaml|module Generated = Test_utils.Generated
let src = Generated.read "nz_mma"|ocaml},
      [] );
    (* Two spellings in one file are two answers, and the census only needs one -- but a scan that
       reported the first and stopped would go quiet the day a file changed which one it opens
       with. *)
    ( "both spellings in one file",
      {ocaml|module Generated = Test_utils.Generated
let () = Test_utils.Generated.init ~backend_name
let () = Generated.init ~backend_name|ocaml},
      [ "Test_utils.Generated.init"; "Generated.init" ] );
  ]

(* And the textual filter the census narrows with, which is only safe while naming the module is a
   NECESSARY condition for calling it: a file the filter drops is never parsed, so a call it hid
   would be invisible rather than reported. *)
let could_call_cases =
  [
    ("names the module", {ocaml|let () = Test_utils.Generated.init ~backend_name|ocaml}, true);
    ("names it only to alias it", {ocaml|module G = Test_utils.Generated|ocaml}, true);
    ("does not name it at all", {ocaml|let () = print_string "hello"|ocaml}, false);
  ]

(* gh-ocannl-1430: [top_level_key_reach] resolves a top-level module alias in source order, as OCaml
   does. Each case names the value whose reach is asked; [external_keys] answers one key per module
   path, so the key found says which module the scan took [W.v] to mean. *)
let reach_alias_cases =
  [
    ("an alias expands the uses after it", "module W = Widths\nlet f () = W.v", "f", [ "k_widths" ]);
    ( "a use before the alias names the outer module",
      "let f () = W.v\nmodule W = Widths",
      "f",
      [ "k_w" ] );
    ( "a rebound alias keeps its first meaning before the rebinding",
      "module W = Widths\nlet f () = W.v\nmodule W = Other\nlet g () = W.v",
      "f",
      [ "k_widths" ] );
    ( "a rebound alias takes its second meaning after it",
      "module W = Widths\nlet f () = W.v\nmodule W = Other\nlet g () = W.v",
      "g",
      [ "k_other" ] );
    ( "an alias of an alias written before it expands through it",
      "module W = Widths\nmodule X = W\nlet f () = X.v",
      "f",
      [ "k_widths" ] );
    ( "an alias of a module aliased only later names the outer module",
      "module X = W\nmodule W = Widths\nlet f () = X.v",
      "f",
      [ "k_w" ] );
    (* [W.Inner] is a nested alias, which the scan does not follow (its scope note): what it must
       not do is read [W] as the alias the structure replaced. *)
    ( "a structure rebinding an alias ends it",
      "module W = Widths\nmodule W = struct module Inner = Foo end\nlet f () = W.Inner.v",
      "f",
      [ "k_unfollowed" ] );
    (* Inside the body of the structure that rebinds [W], [W] is still the alias. *)
    ( "the body of a structure rebinding an alias still sees the alias",
      "module W = Widths\nmodule W = struct let f () = W.v end",
      "W.f",
      [ "k_widths" ] );
    (* gh-ocannl-1754: [Autotune]'s shape -- a functor's body, included once at top level -- reads
       as top-level values ([Scan.inline_instantiation]); any other functor stays opaque. *)
    ( "a functor included once at top level reads as its body",
      "module Make (D : sig end) = struct let tune () = Widths.v end\ninclude Make (Arg)",
      "tune",
      [ "k_widths" ] );
    ( "a functor no top-level include applies stays opaque",
      "module Make (D : sig end) = struct let tune () = Widths.v end\nmodule M = Make (Arg)",
      "tune",
      [] );
    ( "a functor included twice is not read as one body",
      "module Make (D : sig end) = struct let tune () = Widths.v end\n\
       include Make (A)\n\
       include Make (B)",
      "tune",
      [] );
  ]

let reach_alias_external = function
  | [ "Widths"; "v" ] -> [ "k_widths" ]
  | [ "W"; "v" ] -> [ "k_w" ]
  | [ "Other"; "v" ] -> [ "k_other" ]
  | [ "W"; "Inner"; "v" ] -> [ "k_unfollowed" ]
  | [ "Widths"; "Inner"; "v" ] -> [ "k_stale_alias" ]
  | _ -> []

(* gh-ocannl-1535: [process_lifetime_reads], one case per member of its closed list of forms and per
   boundary it states. Each case names the plumbing it leaves opaque, and the keys a process keeps
   from their first read. *)
let process_lifetime_cases =
  [
    ("a top-level lazy", [], {ocaml|let v = lazy (get ~arg_name:"top" ~default:"")|ocaml}, [ "top" ]);
    ( "a lazy in a closure's environment",
      [],
      {ocaml|let f =
  let v = lazy (get ~arg_name:"closure" ~default:"") in
  fun () -> Lazy.force v|ocaml},
      [ "closure" ] );
    ( "a lazy argument at module level",
      [],
      {ocaml|let s = switch (lazy (get ~arg_name:"argument" ~default:""))|ocaml},
      [ "argument" ] );
    ( "Lazy.from_fun at module level",
      [],
      {ocaml|let v = Stdlib.Lazy.from_fun (fun () -> get ~arg_name:"from_fun" ~default:"")|ocaml},
      [ "from_fun" ] );
    ( "a functor body's lazy",
      [],
      {ocaml|module Make (X : sig end) = struct
  let v = lazy (get ~arg_name:"functor" ~default:"")
end|ocaml},
      [ "functor" ] );
    ( "a lambda inside the lazy runs on its force",
      [],
      {ocaml|let v = lazy (probe ~compute:(fun () -> get ~arg_name:"lambda" ~default:""))|ocaml},
      [ "lambda" ] );
    ( "a same-source top-level value the lazy names",
      [],
      {ocaml|let helper () = get ~arg_name:"helper" ~default:""
let v = lazy (helper ())|ocaml},
      [ "helper" ] );
    ( "a nested module's own value before the outer one",
      [],
      {ocaml|let helper () = get ~arg_name:"outer" ~default:""
module M = struct
  let helper () = get ~arg_name:"inner" ~default:""
  let v = lazy (helper ())
end|ocaml},
      [ "inner" ] );
    ( "the binding in scope at the lazy, not a later rebinding",
      [],
      {ocaml|let helper () = get ~arg_name:"captured" ~default:""
let v = lazy (helper ())
let helper () = get ~arg_name:"rebound" ~default:""|ocaml},
      [ "captured" ] );
    ( "a binding after the lazy names nothing it reads",
      [],
      {ocaml|let v = lazy (helper ())
let helper () = get ~arg_name:"later" ~default:""|ocaml},
      [] );
    ( "a helper inside the same functor body",
      [],
      {ocaml|module Make (X : sig end) = struct
  let helper () = get ~arg_name:"functor_helper" ~default:""
  let held = lazy (helper ())
end|ocaml},
      [ "functor_helper" ] );
    ( "a member of the lazy's own recursive group",
      [],
      {ocaml|let rec helper () = get ~arg_name:"rec_helper" ~default:""
and held = lazy (helper ())|ocaml},
      [ "rec_helper" ] );
    ( "the include in scope at the lazy, not a later one",
      [],
      {ocaml|module A = struct
  let helper () = get ~arg_name:"first_include" ~default:""
end
module B = struct
  let helper () = get ~arg_name:"second_include" ~default:""
end
include A
let held = lazy (helper ())
include B|ocaml},
      [ "first_include" ] );
    ( "a helper reached through a module alias",
      [],
      {ocaml|module Real = struct
  let helper () = get ~arg_name:"aliased" ~default:""
end
module Alias = Real
let held = lazy (Alias.helper ())|ocaml},
      [ "aliased" ] );
    ( "a helper local to the initializer",
      [],
      {ocaml|let held =
  let helper () = get ~arg_name:"local_helper" ~default:"" in
  lazy (helper ())|ocaml},
      [ "local_helper" ] );
    ( "Lazy.from_fun applied through @@",
      [],
      {ocaml|let held = Lazy.from_fun @@ fun () -> get ~arg_name:"at_at" ~default:""|ocaml},
      [ "at_at" ] );
    ( "Lazy.from_fun applied through |>",
      [],
      {ocaml|let held = (fun () -> get ~arg_name:"pipe" ~default:"") |> Lazy.from_fun|ocaml},
      [ "pipe" ] );
    ( "a call into another module, through that module's reach",
      [],
      {ocaml|let held = lazy (Other.fetch ())|ocaml},
      [ "other_module" ] );
    ( "a settings field stands for every key its initializer reads",
      [],
      {ocaml|let held = lazy Utils.settings.large_models|ocaml},
      [ "big_models"; "large_models" ] );
    ( "a recursive module's body",
      [],
      {ocaml|module rec M : sig
  val held : string Lazy.t
end = struct
  let held = lazy (get ~arg_name:"rec_module" ~default:"")
end|ocaml},
      [ "rec_module" ] );
    ( "a sibling of the same recursive module group",
      [],
      {ocaml|module rec A : sig
  val held : string Lazy.t
end = struct
  let held = lazy (B.helper ())
end

and B : sig
  val helper : unit -> string
end = struct
  let helper () = get ~arg_name:"rec_sibling" ~default:""
end|ocaml},
      [ "rec_sibling" ] );
    ( "a recursive member's own later binding is not in scope at its lazy",
      [],
      {ocaml|let helper () = get ~arg_name:"outer_helper" ~default:""

module rec A : sig
  val held : string Lazy.t
  val helper : unit -> string
end = struct
  let held = lazy (helper ())
  let helper () = get ~arg_name:"later_member_helper" ~default:""
end|ocaml},
      [ "outer_helper" ] );
    ( "an object's method creates its lazy per call; its val once",
      [],
      {ocaml|let o =
  object
    val v = lazy (get ~arg_name:"object_val" ~default:"")
    method m = lazy (get ~arg_name:"object_method" ~default:"")
  end|ocaml},
      [ "object_val" ] );
    ( "an enclosing module included in a functor body",
      [],
      {ocaml|module Helpers = struct
  let helper () = get ~arg_name:"enclosing_include" ~default:""
end
module Make (X : sig end) = struct
  include Helpers
  let held = lazy (helper ())
end|ocaml},
      [ "enclosing_include" ] );
    ( "a helper defined in an extension's structure payload",
      [],
      {ocaml|let%debug_sexp helper () = get ~arg_name:"extension_payload" ~default:""
let held = lazy (helper ())|ocaml},
      [ "extension_payload" ] );
    ( "a lazy in an extension's structure payload",
      [],
      {ocaml|let%debug_sexp held = lazy (get ~arg_name:"extension_lazy" ~default:"")|ocaml},
      [ "extension_lazy" ] );
    ( "opaque plumbing is not followed",
      [ "lookup" ],
      {ocaml|let lookup ~arg_name = resolve ~arg_name ~bootstrap:(get ~arg_name:"plumbing" ~default:"")
let v = lazy (lookup ~arg_name:"handed")|ocaml},
      [ "handed" ] );
    ( "a lazy created per call is not held",
      [],
      {ocaml|let f () = lazy (get ~arg_name:"per_call" ~default:"")|ocaml},
      [] );
    ( "a read beside a module-level lazy is fresh",
      [],
      {ocaml|let f =
  let v = lazy 1 in
  fun () -> Lazy.force v + String.length (get ~arg_name:"fresh" ~default:"")|ocaml},
      [] );
    ( "an eager read at initialization is another class",
      [],
      {ocaml|let v = get ~arg_name:"eager" ~default:""|ocaml},
      [] );
    ( "a value of another module is not followed",
      [],
      {ocaml|let v = lazy (Other.helper ())|ocaml},
      [] );
  ]

(* What the cases' other modules reach, standing in for a [library_reach]: [Other.fetch] reads one
   key, anything else nothing; [large_models] is initialized from two keys, as in [Utils]. *)
let process_lifetime_external = function [ "Other"; "fetch" ] -> [ "other_module" ] | _ -> []

let process_lifetime_field = function
  | "large_models" -> [ "large_models"; "big_models" ]
  | field -> [ field ]

(* gh-ocannl-2833: [library_reach] strips leading wrapper modules from [Scan.library_wrappers]
   alone, credits keys read through [Wrapper.Module.f], resolves main-module wrappers' own nested
   submodules without false positives, and reports paths through an unknown wrapper instead of
   silently returning an empty reach. *)
let library_reach_cases =
  [
    ( "key read through known wrapper Context is credited",
      [
        ("target.ml", "let f () = Utils.get_global_arg ~arg_name:\"wrapped_key\" ~default:\"\"\n");
        ("caller.ml", "let g () = Context.Target.f ()\n");
      ],
      [ "Caller"; "g" ],
      [ "wrapped_key" ],
      [] );
    ( "key read through known Dune wrapper Ir is credited",
      [
        ("target.ml", "let f () = Utils.get_global_arg ~arg_name:\"ir_key\" ~default:\"\"\n");
        ("caller.ml", "let g () = Ir.Target.f ()\n");
      ],
      [ "Caller"; "g" ],
      [ "ir_key" ],
      [] );
    ( "key read through nested known wrappers is credited",
      [
        ("target.ml", "let f () = Utils.get_global_arg ~arg_name:\"nested_wrap\" ~default:\"\"\n");
        ("caller.ml", "let g () = Ocannl.Ocannl_tensor.Target.f ()\n");
      ],
      [ "Caller"; "g" ],
      [ "nested_wrap" ],
      [] );
    ( "key read through an unknown wrapper is reported rather than silently dropped",
      [
        ("target.ml", "let f () = Utils.get_global_arg ~arg_name:\"hidden_key\" ~default:\"\"\n");
        ("caller.ml", "let g () = Unknown_wrapper.Target.f ()\n");
      ],
      [ "Caller"; "g" ],
      [],
      [ ("Unknown_wrapper", "Unknown_wrapper.Target.f") ] );
    ( "a pure value reached through an unknown wrapper is still reported",
      [
        ("target.ml", "let pure () = 1\n");
        ("caller.ml", "let g () = Unknown_wrapper.Target.pure ()\n");
      ],
      [ "Caller"; "g" ],
      [],
      [ ("Unknown_wrapper", "Unknown_wrapper.Target.pure") ] );
    ( "an unknown wrapper reached through a top-level module alias is reported",
      [
        ("target.ml", "let f () = Utils.get_global_arg ~arg_name:\"aliased_key\" ~default:\"\"\n");
        ("caller.ml", "module T = Unknown_wrapper.Target\nlet g () = T.f ()\n");
      ],
      [ "Caller"; "g" ],
      [],
      [ ("Unknown_wrapper", "Unknown_wrapper.Target.f") ] );
    ( "known wrapper followed by unknown wrapper reports the unknown wrapper",
      [
        ("target.ml", "let f () = Utils.get_global_arg ~arg_name:\"k\" ~default:\"\"\n");
        ("caller.ml", "let g () = Ir.Unknown_wrapper.Target.f ()\n");
      ],
      [ "Caller"; "g" ],
      [],
      [ ("Unknown_wrapper", "Ir.Unknown_wrapper.Target.f") ] );
    ( "main-module wrapper's own nested submodule resolves without false unknown-wrapper report",
      [
        ( "utils.ml",
          "module Nested = struct\n  let f () = get ~arg_name:\"nested_key\" ~default:\"\"\nend\n"
        );
        ("caller.ml", "let g () = Utils.Nested.f ()\n");
      ],
      [ "Caller"; "g" ],
      [ "nested_key" ],
      [] );
    ( "library module's own nested submodule colliding with another module name is not an unknown \
       wrapper",
      [
        ( "shape.ml",
          "module Checkpoint = struct\n\
          \  let rewind () = get ~arg_name:\"shape_key\" ~default:\"\"\n\
           end\n" );
        ("checkpoint.ml", "let save () = get ~arg_name:\"ckpt_key\" ~default:\"\"\n");
        ("caller.ml", "let g () = Shape.Checkpoint.rewind ()\n");
      ],
      [ "Caller"; "g" ],
      [ "shape_key" ],
      [] );
    ( "main-module wrapper's own nested submodule wins over a colliding compilation unit",
      [
        ( "utils.ml",
          "module Target = struct\n\
          \  let f () = get ~arg_name:\"wrapper_nested_key\" ~default:\"\"\n\
           end\n" );
        ("target.ml", "let f () = get ~arg_name:\"separate_unit_key\" ~default:\"\"\n");
        ("caller.ml", "let g () = Utils.Target.f ()\n");
      ],
      [ "Caller"; "g" ],
      [ "wrapper_nested_key" ],
      [] );
    ( "unreachable binding's unknown wrapper does not pollute another entry's reach",
      [
        ("target.ml", "let f () = Utils.get_global_arg ~arg_name:\"wrapped_key\" ~default:\"\"\n");
        ( "caller.ml",
          "let unreachable () = Unknown_wrapper.Target.f ()\nlet g () = Context.Target.f ()\n" );
      ],
      [ "Caller"; "g" ],
      [ "wrapped_key" ],
      [] );
    ( "unknown wrapper reached transitively through a helper is reported",
      [
        ("target.ml", "let f () = Utils.get_global_arg ~arg_name:\"hidden_key\" ~default:\"\"\n");
        ("helper.ml", "let h () = Unknown_wrapper.Target.f ()\n");
        ("caller.ml", "let g () = Helper.h ()\n");
      ],
      [ "Caller"; "g" ],
      [],
      [ ("Unknown_wrapper", "Unknown_wrapper.Target.f") ] );
    ( "external library path colliding with a library module name is not falsely reported",
      [
        ("context.ml", "let compile () = 1\n");
        ("caller.ml", "let g () = Cuda.Context.synchronize ()\n");
      ],
      [ "Caller"; "g" ],
      [],
      [] );
  ]

let reexport_cases =
  [
    ( "interface alias re-export",
      true,
      "module Cc_backend = Cc_backend\n",
      [ ("Cc_backend", "Cc_backend") ] );
    ( "interface renamed alias records exported name beside target",
      true,
      "module Short = Cc_backend\n",
      [ ("Short", "Cc_backend") ] );
    ( "interface signature submodule is not a re-export",
      true,
      "module Seam : sig val x : int end\n",
      [] );
    ( "structure alias re-export",
      false,
      "module Row = Ocannl_tensor.Row\nmodule Train = Train\n",
      [ ("Row", "Ocannl_tensor.Row"); ("Train", "Train") ] );
    ( "structure constrained alias re-export",
      false,
      "module Train : sig end = Train\n",
      [ ("Train", "Train") ] );
    ( "structure inline submodule is not a re-export",
      false,
      "module Local = struct let x = 1 end\n",
      [] );
  ]

(* Discriminating alias-validation cases (gh-ocannl-2833): qualified targets against OCANNL roots,
   generated wrappers and compilation units — nested targets, renamed generated wrappers, and
   external targets whose trailing segment collides with an OCANNL module name. *)
let alias_validation_cases =
  [
    ("name-preserving sibling compilation unit", "Cc_backend", [ "Cc_backend" ], `Valid);
    ("name-preserving wrapper-qualified unit", "Row", [ "Ocannl_tensor"; "Row" ], `Valid);
    ("name-preserving generated wrapper", "Ir", [ "Ir" ], `Valid);
    ("renamed compilation unit is refused", "Short", [ "Cc_backend" ], `Unresolvable);
    ("renamed generated wrapper is refused", "Short", [ "Ir" ], `Unresolvable);
    ( "nested submodule target under generated wrapper is refused",
      "Fp_licence",
      [ "Ir"; "Low_level"; "Fp_licence" ],
      `Unresolvable );
    ( "nested submodule target under compilation unit is refused",
      "Fp_licence",
      [ "Low_level"; "Fp_licence" ],
      `Unresolvable );
    ( "nested submodule target under main-module wrapper is refused",
      "Artifacts_lock",
      [ "Utils"; "Artifacts_lock" ],
      `Unresolvable );
    ( "external target colliding with an OCANNL unit name is external",
      "Driver_context",
      [ "Cuda"; "Context" ],
      `External );
    ("external stdlib target is external", "S", [ "Stdlib"; "String" ], `External);
  ]

(* gh-ocannl-1207: the two scanners' own refusals, executed rather than vouched for by the lexer
   cases above, which pass on input the scanners ACCEPT. Each scanner runs as a child process over
   one synthetic tree built to trip every refusal its input can reach: two sources sharing a
   basename, one of them reading an undocumented key, forwarding a key, naming the empty one and
   handing the settings record on; a codegen-stage module reading a code-borne key; and a reference
   file that documents nothing the registry knows and misquotes a profile payload. Without
   `utils.ml` and `tnode.ml` every forwarding exemption is stale too. What each child refused is
   recorded for the manifest, whose `raw_direct_evidence` maps each refusal to the claim below; the
   refusals the input cannot reach, over the library's own constants, are catalogue-only. *)
let malformed_tree =
  [
    ( "a/x.ml",
      {ocaml|let undocumented = get ~arg_name:"refusal_control_undocumented_key" ~default:""
let empty = get ~arg_name:"" ~default:""
let forwarded name = get ~arg_name:name ~default:""
let handed_on = Utils.settings|ocaml}
    );
    ("b/x.ml", "let unrelated = 1\n");
    ( "c/c_syntax.ml",
      {ocaml|let v = Utils.get_global_arg ~arg_name:"virtualize_max_visits" ~default:""|ocaml} );
    ( "reference",
      "#refusal_control_unregistered_key=1\n\
       # --- BEGIN PROFILE PAYLOAD reproducible ---\n\
       # not the payload\n\
       # --- END PROFILE PAYLOAD reproducible ---\n" );
  ]

let scanner_refusal_controls ~digest_exe ~consistency_exe =
  let module Manifest = Test_scan.Refusal_control_manifest in
  Manifest.with_tree malformed_tree (fun root ->
      let in_tree = Stdlib.Filename.concat root in
      let sources =
        List.filter_map malformed_tree ~f:(fun (path, _) ->
            Option.some_if (String.is_suffix path ~suffix:".ml") (in_tree path))
      in
      (* From this directory, where each scanner finds its own source for the manifest section it
         prints last. *)
      Verdict.p "digest_completeness refuses the malformed tree, exiting 1"
        (Manifest.refuses ~source:"test/operations/digest_completeness.ml"
           ~claim:"digest_completeness refuses the malformed tree, exiting 1" ~exe:digest_exe
           sources);
      Verdict.p "test_config_consistency refuses the malformed tree, exiting 1"
        (Manifest.refuses ~source:"test/operations/test_config_consistency.ml"
           ~claim:"test_config_consistency refuses the malformed tree, exiting 1"
           ~exe:consistency_exe (in_tree "reference" :: sources)))

let () =
  List.iter cases ~f:(fun (name, source, expected) ->
      let found =
        Attempt.attempted ~what:"keys" ~name ~default:[] (fun () ->
            List.sort ~compare:String.compare (Scan.keys_in_source source))
      in
      let expected = List.sort ~compare:String.compare expected in
      if List.equal String.equal found expected then printf "ok: %s\n" name
      else
        fail "%s -- expected [%s], found [%s]" name
          (String.concat ~sep:"; " expected)
          (String.concat ~sep:"; " found));
  List.iter non_literal_cases ~f:(fun (name, source, expected) ->
      let found = List.count (Scan.label_uses source) ~f:(fun u -> Option.is_none u.Scan.key) in
      if found = expected then printf "ok: non-literal uses -- %s\n" name
      else fail "non-literal uses -- %s: expected %d, found %d" name expected found);
  let enclosing_definition source =
    let definitions = Scan.definitions source in
    let render (d : Scan.definition) =
      Option.value d.Scan.name ~default:"<anonymous function>"
      ^ if d.Scan.top_level then "" else " (nested)"
    in
    List.filter_map (Scan.label_uses source) ~f:(fun u ->
        Option.map (Scan.definition_at definitions u.Scan.offset) ~f:render)
    |> List.hd
  in
  let show = Option.value ~default:"<none>" in
  List.iter definition_cases ~f:(fun (name, source, expected) ->
      let found = enclosing_definition source in
      if Option.equal String.equal found expected then
        printf "ok: enclosing definition -- %s\n" name
      else
        fail "enclosing definition -- %s: expected %s, found %s" name (show expected) (show found));
  List.iter settings_cases ~f:(fun (name, source, expected) ->
      let found = List.sort ~compare:String.compare (Scan.settings_keys_in_source source) in
      let expected = List.sort ~compare:String.compare expected in
      if List.equal String.equal found expected then printf "ok: settings read -- %s\n" name
      else
        fail "settings read -- %s: expected [%s], found [%s]" name
          (String.concat ~sep:"; " expected)
          (String.concat ~sep:"; " found));
  List.iter predicate_position_cases ~f:(fun (predicate, implied) ->
      let call = Printf.sprintf "let x = Utils.%s ()" predicate in
      let handed_on = Printf.sprintf "let f = Utils.%s" predicate in
      let found = List.sort ~compare:String.compare (Scan.settings_keys_in_source call) in
      let expected = List.sort ~compare:String.compare implied in
      if List.equal String.equal found expected then
        printf "ok: predicate call contributes its keys -- %s\n" predicate
      else
        fail "predicate call -- %s: expected [%s], found [%s]" predicate
          (String.concat ~sep:"; " expected)
          (String.concat ~sep:"; " found);
      (* The call is the position the census reads, so it is not a finding; the bare value is the
         position it cannot follow, so it is. Both directions, because a predicate the second site
         does not know is silently readable as a value, and one the first site blesses too eagerly
         would let a genuinely escaping read through. *)
      let at_call = List.length (Scan.unqualified_settings_reads call) in
      if at_call = 0 then printf "ok: predicate call is not an escaping read -- %s\n" predicate
      else fail "predicate call -- %s: expected no escaping read, found %d" predicate at_call;
      let handed_on_count = List.length (Scan.unqualified_settings_reads handed_on) in
      if handed_on_count = 1 then
        printf "ok: predicate handed on as a value is an escaping read -- %s\n" predicate
      else
        fail "predicate handed on -- %s: expected 1 escaping read, found %d" predicate
          handed_on_count);
  List.iter generated_init_cases ~f:(fun (name, source, expected) ->
      let found =
        Attempt.attempted ~what:"Generated.init" ~name ~default:[] (fun () ->
            Scan.generated_init_calls_in_source source)
      in
      if List.equal String.equal found expected then printf "ok: Generated.init -- %s\n" name
      else
        fail "Generated.init -- %s: expected [%s], found [%s]" name
          (String.concat ~sep:"; " expected)
          (String.concat ~sep:"; " found));
  List.iter could_call_cases ~f:(fun (name, source, expected) ->
      let found = Scan.could_call_generated_init source in
      if Bool.equal found expected then printf "ok: could call -- %s\n" name
      else fail "could call -- %s: expected %b, found %b" name expected found);
  List.iter reach_alias_cases ~f:(fun (name, source, value, expected) ->
      let found =
        Attempt.attempted ~what:"reach" ~name ~default:[] (fun () ->
            List.Assoc.find
              (Scan.top_level_key_reach ~external_keys:reach_alias_external source).Scan.reach value
              ~equal:String.equal
            |> Option.value ~default:[] |> List.sort ~compare:String.compare)
      in
      if List.equal String.equal found expected then printf "ok: alias reach -- %s\n" name
      else
        fail "alias reach -- %s: expected [%s], found [%s]" name
          (String.concat ~sep:"; " expected)
          (String.concat ~sep:"; " found));
  List.iter process_lifetime_cases ~f:(fun (name, opaque, source, expected) ->
      let found =
        Attempt.attempted ~what:"process-lifetime reads" ~name ~default:[] (fun () ->
            Scan.process_lifetime_reads
              ~opaque:(Set.of_list (module String) opaque)
              ~external_keys:process_lifetime_external ~settings_field_keys:process_lifetime_field
              source
            |> List.map ~f:(fun read -> read.Scan.held_key)
            |> List.dedup_and_sort ~compare:String.compare)
      in
      if List.equal String.equal found expected then printf "ok: process-lifetime -- %s\n" name
      else
        fail "process-lifetime -- %s: expected [%s], found [%s]" name
          (String.concat ~sep:"; " expected)
          (String.concat ~sep:"; " found));
  List.iter library_reach_cases ~f:(fun (name, files, entry, expected_keys, expected_unknown) ->
      let found_keys, found_unknown =
        Test_scan.Refusal_control_manifest.with_tree files (fun root ->
            let library_modules =
              List.map files ~f:(fun (rel, _) ->
                  let mod_name =
                    String.capitalize
                      (Stdlib.Filename.remove_extension (Stdlib.Filename.basename rel))
                  in
                  (mod_name, Stdlib.Filename.concat root rel))
            in
            let { Scan.external_keys; settings_field_keys = _; unknown_wrappers } =
              Scan.library_reach ~library_modules ()
            in
            let keys = List.sort ~compare:String.compare (external_keys entry) in
            let unknown =
              List.map (unknown_wrappers ()) ~f:(fun { Scan.wrapper; path } ->
                  (wrapper, String.concat ~sep:"." path))
            in
            (keys, unknown))
      in
      let expected_keys = List.sort ~compare:String.compare expected_keys in
      let eq_pair (w1, p1) (w2, p2) = String.equal w1 w2 && String.equal p1 p2 in
      let show_pairs ps = String.concat ~sep:"; " (List.map ps ~f:(fun (w, p) -> w ^ ":" ^ p)) in
      if
        List.equal String.equal found_keys expected_keys
        && List.equal eq_pair found_unknown expected_unknown
      then printf "ok: library_reach -- %s\n" name
      else
        fail "library_reach -- %s: expected keys [%s] unknown [%s], found keys [%s] unknown [%s]"
          name
          (String.concat ~sep:"; " expected_keys)
          (show_pairs expected_unknown)
          (String.concat ~sep:"; " found_keys)
          (show_pairs found_unknown));
  List.iter reexport_cases ~f:(fun (name, is_mli, source, expected) ->
      let found =
        (if is_mli then Scan.interface_module_aliases source
         else Scan.structure_module_aliases source)
        |> List.map ~f:(fun (exported, target) -> (exported, String.concat ~sep:"." target))
      in
      let eq_pair (e1, t1) (e2, t2) = String.equal e1 e2 && String.equal t1 t2 in
      let show_pairs ps = String.concat ~sep:"; " (List.map ps ~f:(fun (e, t) -> e ^ "=" ^ t)) in
      if List.equal eq_pair found expected then printf "ok: module re-export -- %s\n" name
      else
        fail "module re-export -- %s: expected [%s], found [%s]" name (show_pairs expected)
          (show_pairs found));
  let ocannl_roots =
    Set.of_list
      (module String)
      [ "Context"; "Cc_backend"; "Ir"; "Low_level"; "Ocannl_tensor"; "Row"; "Utils" ]
  in
  let known_wrappers = Set.of_list (module String) [ "Context"; "Ir"; "Ocannl_tensor"; "Utils" ] in
  let library_modules =
    Set.of_list (module String) [ "Context"; "Cc_backend"; "Low_level"; "Row"; "Utils" ]
  in
  let generated_wrappers = Set.of_list (module String) [ "Ir"; "Ocannl_tensor" ] in
  let show_validation = function
    | `External -> "external"
    | `Valid -> "valid"
    | `Unresolvable -> "unresolvable"
  in
  List.iter alias_validation_cases ~f:(fun (name, exported, target_path, expected) ->
      let found =
        match
          Scan.validate_module_alias ~ocannl_roots ~known_wrappers ~library_modules
            ~generated_wrappers ~exported ~target_path
        with
        | Scan.External_alias -> `External
        | Scan.Valid_reexport -> `Valid
        | Scan.Unresolvable_reexport _ -> `Unresolvable
      in
      if Poly.equal found expected then printf "ok: alias validation -- %s\n" name
      else
        fail "alias validation -- %s: expected %s, found %s" name (show_validation expected)
          (show_validation found));
  (match Stdlib.Sys.argv with
  | [| _; digest_exe; consistency_exe |] -> scanner_refusal_controls ~digest_exe ~consistency_exe
  | _ ->
      Verdict.fail
        "usage: config_scan_lexing <digest_completeness.exe> <test_config_consistency.exe>");
  List.iter [ "digest_completeness.ml"; "test_config_consistency.ml" ] ~f:(fun source ->
      Test_scan.Refusal_control_manifest.print source)
