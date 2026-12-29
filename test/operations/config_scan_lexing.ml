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

(* gh-ocannl-2833: [library_reach] strips leading wrappers from [Scan.library_wrappers], credits
   keys read through [Wrapper.Module.f], and reports unresolved wrapper paths (unknown wrappers, or
   a known wrapper without top-level [include] whose next module resolves to nothing known). *)
let library_reach_cases =
  [
    ( "key read through known wrapper Backends is credited",
      [
        ("target.ml", "let f () = Utils.get_global_arg ~arg_name:\"wrapped_key\" ~default:\"\"\n");
        ("caller.ml", "let g () = Backends.Target.f ()\n");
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
    ( "a facade's direct same-name re-export reaches the defining unit",
      [
        ("target.ml", "let f () = get ~arg_name:\"facade_key\" ~default:\"\"\n");
        ("facade.ml", "module Target = Target\n");
        ("caller.ml", "let g () = Facade.Target.f ()\n");
      ],
      [ "Caller"; "g" ],
      [ "facade_key" ],
      [] );
    ( "key read through an unknown wrapper is reported rather than silently dropped",
      [
        ("target.ml", "let f () = Utils.get_global_arg ~arg_name:\"hidden_key\" ~default:\"\"\n");
        ("caller.ml", "let g () = Unknown_wrapper.Target.f ()\n");
      ],
      [ "Caller"; "g" ],
      [],
      [
        Scan.Unknown_wrapper
          { wrapper = "Unknown_wrapper"; path = [ "Unknown_wrapper"; "Target"; "f" ] };
      ] );
    ( "path through a known wrapper without top-level include whose next module is unknown is \
       reported",
      [
        ("backends.ml", "module Short = Target\n");
        ("target.ml", "let f () = Utils.get_global_arg ~arg_name:\"renamed_key\" ~default:\"\"\n");
        ("caller.ml", "let g () = Backends.Short.f ()\n");
      ],
      [ "Caller"; "g" ],
      [],
      [
        Scan.Unresolved_submodule
          { wrapper = "Backends"; submodule = "Short"; path = [ "Backends"; "Short"; "f" ] };
      ] );
    ( "path through nested known wrappers whose next module is unknown reports the inner wrapper \
       and full path",
      [
        ("backends.ml", "module Ir = Ir\n");
        ("ir.ml", "module Short = Target\n");
        ("target.ml", "let f () = Utils.get_global_arg ~arg_name:\"nested_key\" ~default:\"\"\n");
        ("caller.ml", "let g () = Backends.Ir.Short.f ()\n");
      ],
      [ "Caller"; "g" ],
      [],
      [
        Scan.Unresolved_submodule
          { wrapper = "Ir"; submodule = "Short"; path = [ "Backends"; "Ir"; "Short"; "f" ] };
      ] );
    ( "path through known wrapper submodule with resolvable library suffix reports unresolved \
       submodule",
      [
        ( "backends.ml",
          "module Make () = struct\n  module Target = Target\nend\nmodule Short = Make ()\n" );
        ("target.ml", "let f () = Utils.get_global_arg ~arg_name:\"functor_key\" ~default:\"\"\n");
        ("caller.ml", "let g () = Backends.Short.Target.f ()\n");
      ],
      [ "Caller"; "g" ],
      [],
      [
        Scan.Unresolved_submodule
          {
            wrapper = "Backends";
            submodule = "Short";
            path = [ "Backends"; "Short"; "Target"; "f" ];
          };
      ] );
    ( "mixed unknown wrapper and unresolved submodule are sorted by (wrapper, path)",
      [
        ("backends.ml", "module Short = Target\n");
        ("target.ml", "let f () = Utils.get_global_arg ~arg_name:\"mixed_key\" ~default:\"\"\n");
        ("caller.ml", "let g () =\n  ignore (Z_unknown.Target.f ());\n  Backends.Short.f ()\n");
      ],
      [ "Caller"; "g" ],
      [],
      [
        Scan.Unresolved_submodule
          { wrapper = "Backends"; submodule = "Short"; path = [ "Backends"; "Short"; "f" ] };
        Scan.Unknown_wrapper { wrapper = "Z_unknown"; path = [ "Z_unknown"; "Target"; "f" ] };
      ] );
    ( "path through a known wrapper with a top-level include is not falsely reported",
      [ ("utils.ml", "include Datatypes\n"); ("caller.ml", "let g () = Utils.Tree_map.add ()\n") ],
      [ "Caller"; "g" ],
      [],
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
          "let unreachable () = Unknown_wrapper.Target.f ()\nlet g () = Backends.Target.f ()\n" );
      ],
      [ "Caller"; "g" ],
      [ "wrapped_key" ],
      [] );
    ( "external library path colliding with a library module name is not falsely reported",
      [
        ("context.ml", "let compile () = 1\n");
        ("caller.ml", "let g () = Cuda.Context.synchronize ()\n");
      ],
      [ "Caller"; "g" ],
      [],
      [] );
    (* gh-ocannl-2929: the public tuner in [context/autotune.ml] includes [Autotune_core] and
       instantiates [Make (Context_driver)]; [library_reach] follows the split across directories
       while keeping uninstantiated functors opaque. *)
    ( "key read through split public tuner instantiation is credited",
      [
        ("context/autotune.ml", "include Autotune_core\ninclude Make (Driver)\n");
        ("arrayjit/lib/autotune_core.ml", "include Autotune\n");
        ( "arrayjit/lib/autotune.ml",
          "module Make (D : sig end) = struct\n\
           let tune () = Utils.get_global_arg ~arg_name:\"tuner_key\" ~default:\"\"\n\
           end\n" );
        ("lib/calibrate.ml", "let stream () = Autotune.tune ()\n");
      ],
      [ "Calibrate"; "stream" ],
      [ "tuner_key" ],
      [] );
    ( "uninstantiated functor in included core stays opaque",
      [
        ("context/autotune.ml", "include Autotune_core\n");
        ("arrayjit/lib/autotune_core.ml", "include Autotune\n");
        ( "arrayjit/lib/autotune.ml",
          "module Make (D : sig end) = struct\n\
           let tune () = Utils.get_global_arg ~arg_name:\"tuner_key\" ~default:\"\"\n\
           end\n" );
        ("lib/calibrate.ml", "let stream () = Autotune.tune ()\n");
      ],
      [ "Calibrate"; "stream" ],
      [],
      [] );
  ]

(* Local [settings] variables vs escaping [Utils.settings] reads: bare [settings] bound lexically
   with no intervening [open]/[include] is accepted; any intervening [open]/[include], aliasing of
   [Utils.settings], or qualified [M.settings] other than [Utils.settings.field] is refused. *)
let unqualified_settings_cases =
  [
    ("local parameter named settings", {ocaml|let f settings = settings.field|ocaml}, 0);
    ( "local let binding named settings",
      {ocaml|let f () = let settings = { field = 1 } in settings.field|ocaml},
      0 );
    ( "top-level value named settings",
      {ocaml|let settings = { field = 1 }
let f () = settings.field|ocaml},
      0 );
    ( "local parameter shadows outer open Utils",
      {ocaml|open Utils
let f settings = settings.field|ocaml},
      0 );
    ( "match pattern binding named settings",
      {ocaml|type wrap = { settings : record }
let f x = match x with { settings } -> settings.field|ocaml},
      0 );
    ("qualified Utils.settings field read", {ocaml|let f () = Utils.settings.large_models|ocaml}, 0);
    ( "record field named settings",
      {ocaml|type wrap = { settings : record }
let f r = r.settings|ocaml},
      0 );
    ( "bare settings under open Utils is refused",
      {ocaml|open Utils
let f () = settings.large_models|ocaml},
      1 );
    ( "bare settings under let open Utils is refused",
      {ocaml|let f () = let open Utils in settings.large_models|ocaml},
      1 );
    ( "local settings shadowed by let open Utils is refused",
      {ocaml|let f settings = let open Utils in settings.large_models|ocaml},
      1 );
    ( "local settings shadowed by Utils.(...) is refused",
      {ocaml|let f settings = Utils.(settings.large_models)|ocaml},
      1 );
    ( "local settings shadowed by any open fails closed",
      {ocaml|let f settings = let open Other in settings.field|ocaml},
      1 );
    ( "binding local settings to Utils.settings flags the RHS",
      {ocaml|let f () = let settings = Utils.settings in settings.large_models|ocaml},
      1 );
    ( "non-recursive let settings = settings under open Utils flags the RHS",
      {ocaml|let f () = let open Utils in let settings = settings in settings.large_models|ocaml},
      1 );
    ( "optional default settings under open Utils flags the default",
      {ocaml|open Utils
let f ?(settings = settings) () = settings.large_models|ocaml},
      1 );
    ( "qualified alias U.settings is refused",
      {ocaml|module U = Utils
let f () = U.settings.large_models|ocaml},
      1 );
    ("handing on Utils.settings is refused", {ocaml|let f () = ignore Utils.settings|ocaml}, 1);
    ( "handing on bare settings under open Utils is refused",
      {ocaml|open Utils
let f () = ignore settings|ocaml},
      1 );
    ( "functor body reading open Utils settings before later local settings is refused",
      {ocaml|open Utils
module Make (_ : S) = struct
  let x = settings.large_models
end
let settings = { field = 1 }
module Arg = struct end
include Make (Arg)|ocaml},
      1 );
    ( "object val initializer reading open Utils settings is refused",
      {ocaml|open Utils
class c = object
  val settings = settings.large_models
  method enabled = settings
end|ocaml},
      1 );
    ( "object inherit expression reading open Utils settings is refused",
      {ocaml|open Utils
class parent (_ : bool) = object method x = 1 end
class c = object
  inherit parent settings.large_models as settings
  method enabled = settings#x
end|ocaml},
      1 );
    ( "object method before val settings reading open Utils settings is refused",
      {ocaml|open Utils
class c = object
  method before = settings.large_models
  val settings = { field = 1 }
  method after = settings.field
end|ocaml},
      1 );
    ( "object initializer before val settings reading open Utils settings is refused",
      {ocaml|open Utils
class c = object
  initializer ignore settings.large_models
  val settings = { field = 1 }
  initializer ignore settings.field
end|ocaml},
      1 );
    ( "object method reading its own val settings is allowed",
      {ocaml|open Utils
class c = object
  val settings = { field = 1 }
  method width = settings.field
end|ocaml},
      0 );
    ( "object method reading self named settings is allowed",
      {ocaml|open Utils
class c = object (settings)
  method width = 1
  method copy = settings#width
end|ocaml},
      0 );
    ( "object method reading inherit alias named settings is allowed",
      {ocaml|open Utils
class parent = object method width = 1 end
class c = object
  inherit parent as settings
  method width = settings#width
end|ocaml},
      0 );
    ( "attribute payload on a type local open reading open Utils settings is refused",
      {ocaml|open Utils
type r = { flag : (Bool.(t) [@sexp_drop_if fun _ -> settings.large_models]) }|ocaml},
      1 );
    ( "attribute payload on a pattern local open reading open Utils settings is refused",
      {ocaml|open Utils
let f x = match x with (Option.(Some _) [@attr fun _ -> settings.large_models]) -> 1 | _ -> 0|ocaml},
      1 );
  ]

(* End-to-end diagnostic checks for B4: - test_config_consistency names the holding lazy binding
   when a process-lifetime read is missing; - both test_config_consistency and digest_completeness
   report an unresolved submodule under a known wrapper without advising the user to add that
   wrapper to library_wrappers; - digest_completeness names a key's reader that no list places
   (gh-ocannl-3181). *)
let diagnostic_tree ~consistency_src ~digest_src =
  let filler_keys =
    List.init 20 ~f:(fun i -> Printf.sprintf "`filler_%02d`" i) |> String.concat ~sep:", "
  in
  [
    ("test_config_consistency.ml", consistency_src);
    ("digest_completeness.ml", digest_src);
    ("reference", "#backend=\n");
    ( "docs/agent-notes/build-and-test.md",
      Printf.sprintf "### Process-lifetime settings\n\n- `other.ml`: %s.\n" filler_keys );
    ("arrayjit/lib/backends.ml", "module Short = Target\n");
    ( "arrayjit/lib/target.ml",
      "let f () = Utils.get_global_arg ~arg_name:\"backend\" ~default:\"\"\n" );
    ( "arrayjit/lib/demo.ml",
      "let hardware_limits = lazy (ignore (Backends.Short.f ()); Utils.get_global_arg \
       ~arg_name:\"backend\" ~default:\"\")\n" );
    ("arrayjit/lib/autotune.ml", "let tune () = Backends.Short.f ()\n");
  ]

let split_tuner_lazy_tree ~consistency_src =
  let filler_keys =
    List.init 20 ~f:(fun i -> Printf.sprintf "`filler_%02d`" i) |> String.concat ~sep:", "
  in
  [
    ("test_config_consistency.ml", consistency_src);
    ("reference", "#autotune_beam_width=\n");
    ( "docs/agent-notes/build-and-test.md",
      Printf.sprintf "### Process-lifetime settings\n\n- `other.ml`: %s.\n" filler_keys );
    ("context/autotune.ml", "include Autotune_core\ninclude Make (Context_driver)\n");
    ("arrayjit/lib/autotune_core.ml", "include Autotune\n");
    ( "arrayjit/lib/autotune.ml",
      "let resolve_search_settings () = Utils.get_global_arg ~arg_name:\"autotune_beam_width\" \
       ~default:\"\"\n\
       module Make (D : sig end) = struct\n\
       let tune () = resolve_search_settings ()\n\
       end\n" );
    ("lib/calibrate.ml", "let stream () = Autotune.tune ()\n");
    ("lib/demo.ml", "let calibration = lazy (Calibrate.stream ())\n");
  ]

(* The split tuner as the shipping tree has it, for [digest_completeness]: [tune] is reachable by
   its public path only through the instantiation in [context/autotune.ml], and only when that file
   is the [Autotune] the scan takes (gh-ocannl-852). *)
let split_tuner_reach_tree ~digest_src ~instantiated =
  [
    ("digest_completeness.ml", digest_src);
    ( "context/autotune.ml",
      "include Autotune_core\n" ^ if instantiated then "include Make (Context_driver)\n" else "" );
    ("arrayjit/lib/autotune_core.ml", "include Autotune\n");
    ( "arrayjit/lib/autotune.ml",
      "module Make (D : sig end) = struct\n\
       let tune () = Autotune_search_state.enumerate_seeds ()\n\
       end\n" );
    ("arrayjit/lib/autotune_search_state.ml", "let enumerate_seeds () = ()\n");
  ]

let scanner_diagnostic_controls ~digest_exe ~consistency_exe =
  let module Manifest = Test_scan.Refusal_control_manifest in
  let consistency_src = Stdio.In_channel.read_all "test_config_consistency.ml" in
  let digest_src = Stdio.In_channel.read_all "digest_completeness.ml" in
  Manifest.with_tree (diagnostic_tree ~consistency_src ~digest_src) (fun root ->
      let _, _, consistency_err =
        Fresh_process.run ~cwd:root ~exe:consistency_exe
          [
            "reference";
            "docs/agent-notes/build-and-test.md";
            "arrayjit/lib/backends.ml";
            "arrayjit/lib/target.ml";
            "arrayjit/lib/demo.ml";
          ]
      in
      let _, _, digest_err =
        Fresh_process.run ~cwd:root ~exe:digest_exe
          [ "arrayjit/lib/backends.ml"; "arrayjit/lib/target.ml"; "arrayjit/lib/autotune.ml" ]
      in
      Verdict.p "test_config_consistency names the holding lazy in missing process-lifetime reads"
        (String.is_substring consistency_err
           ~substring:
             "process-lifetime read missing from docs/agent-notes/build-and-test.md: demo.ml: \
              backend (held by demo.ml:hardware_limits)");
      Verdict.p
        "test_config_consistency reports an unresolved submodule under a known wrapper without \
         suggesting adding it to library_wrappers"
        (String.is_substring consistency_err
           ~substring:
             "unresolved submodule Short under known library wrapper Backends in Backends.Short.f"
        && not (String.is_substring consistency_err ~substring:"unknown library wrapper Backends"));
      Verdict.p
        "digest_completeness reports an unresolved submodule under a known wrapper without \
         suggesting adding it to library_wrappers"
        (String.is_substring digest_err
           ~substring:
             "unresolved submodule Short under known library wrapper Backends in Backends.Short.f"
        && not (String.is_substring digest_err ~substring:"unknown library wrapper Backends"));
      Verdict.p "digest_completeness names a library module that reads a key and is on neither list"
        (String.is_substring digest_err ~substring:"target.ml reads backend and is listed 0 times"));
  Manifest.with_tree (split_tuner_lazy_tree ~consistency_src) (fun root ->
      let _, _, split_err =
        Fresh_process.run ~cwd:root ~exe:consistency_exe
          [
            "reference";
            "docs/agent-notes/build-and-test.md";
            "context/autotune.ml";
            "arrayjit/lib/autotune_core.ml";
            "arrayjit/lib/autotune.ml";
            "lib/calibrate.ml";
            "lib/demo.ml";
          ]
      in
      Verdict.p
        "test_config_consistency traces a process-lifetime lazy through public Autotune.tune"
        (String.is_substring split_err
           ~substring:
             "process-lifetime read missing from docs/agent-notes/build-and-test.md: demo.ml: \
              autotune_beam_width (held by demo.ml:calibration)"));
  let reach_claim = "Autotune.tune reaches Search_state_parts.enumerate_seeds: " in
  let reports ~instantiated verdict =
    Manifest.with_tree (split_tuner_reach_tree ~digest_src ~instantiated) (fun root ->
        let _, out, _ =
          Fresh_process.run ~cwd:root ~exe:digest_exe
            [
              "context/autotune.ml";
              "arrayjit/lib/autotune_core.ml";
              "arrayjit/lib/autotune.ml";
              "arrayjit/lib/autotune_search_state.ml";
            ]
        in
        List.mem (String.split_lines out) (reach_claim ^ Bool.to_string verdict) ~equal:String.equal)
  in
  Verdict.p "digest_completeness reaches the seeding through the tuner's instantiation in context/"
    (reports ~instantiated:true true);
  Verdict.p "digest_completeness reports the seeding unreached once that instantiation is gone"
    (reports ~instantiated:false false)

(* gh-ocannl-1207: the two scanners' own refusals, executed rather than vouched for by the lexer
   cases above, which pass on input the scanners ACCEPT. Each scanner runs as a child process over
   one synthetic tree built to trip every refusal its input can reach: two sources sharing a
   basename, one of them reading an undocumented key, forwarding a key, naming the empty one and
   handing the settings record on; a codegen-stage module reading a code-borne key; and a reference
   file that documents nothing the registry knows and misquotes a profile payload. Without the
   config sources and `tnode.ml` every forwarding exemption is stale too. What each child refused is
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
            (keys, unknown_wrappers ()))
      in
      let expected_keys = List.sort ~compare:String.compare expected_keys in
      let show_item = function
        | Scan.Unknown_wrapper { wrapper; path } ->
            "unknown:" ^ wrapper ^ ":" ^ String.concat ~sep:"." path
        | Scan.Unresolved_submodule { wrapper; submodule; path } ->
            "unresolved:" ^ wrapper ^ "." ^ submodule ^ ":" ^ String.concat ~sep:"." path
      in
      let show_items items = String.concat ~sep:"; " (List.map items ~f:show_item) in
      if
        List.equal String.equal found_keys expected_keys
        && List.equal Poly.equal found_unknown expected_unknown
      then printf "ok: library_reach -- %s\n" name
      else
        fail "library_reach -- %s: expected keys [%s] unknown [%s], found keys [%s] unknown [%s]"
          name
          (String.concat ~sep:"; " expected_keys)
          (show_items expected_unknown)
          (String.concat ~sep:"; " found_keys)
          (show_items found_unknown));
  Verdict.p "format_unknown_wrapper suggests registering a wrapper or naming a re-export directly"
    (let unknown_msg =
       Scan.format_unknown_wrapper
         (Scan.Unknown_wrapper
            { wrapper = "Unknown_wrapper"; path = [ "Unknown_wrapper"; "Target"; "f" ] })
     in
     let unresolved_msg =
       Scan.format_unknown_wrapper
         (Scan.Unresolved_submodule
            { wrapper = "Backends"; submodule = "Short"; path = [ "Backends"; "Short"; "f" ] })
     in
     String.is_substring unknown_msg ~substring:"Config_key_scan.library_wrappers"
     && String.is_substring unknown_msg
          ~substring:"Wrapper.Target instead of Wrapper.Intermediate.Target"
     && (not (String.is_substring unresolved_msg ~substring:"Config_key_scan.library_wrappers"))
     && String.is_substring unresolved_msg ~substring:"unresolved submodule Short");
  List.iter unqualified_settings_cases ~f:(fun (name, source, expected) ->
      let found = List.length (Scan.unqualified_settings_reads source) in
      if found = expected then printf "ok: unqualified_settings_reads -- %s\n" name
      else fail "unqualified_settings_reads -- %s: expected %d, found %d" name expected found);
  (match Stdlib.Sys.argv with
  | [| _; digest_exe; consistency_exe |] ->
      scanner_diagnostic_controls ~digest_exe ~consistency_exe;
      scanner_refusal_controls ~digest_exe ~consistency_exe
  | _ ->
      Verdict.fail
        "usage: config_scan_lexing <digest_completeness.exe> <test_config_consistency.exe>");
  List.iter [ "digest_completeness.ml"; "test_config_consistency.ml" ] ~f:(fun source ->
      Test_scan.Refusal_control_manifest.print source)
