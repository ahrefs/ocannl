(* gh-ocannl-964: parser, membership and shipping-executable negative controls. *)
open Base
open Stdio
module Scan = Test_scan.Ll_test_scan
open Verdict.Claims

let declaration =
  "type t = For_loop of { body : t } | Seq of t * t | Noop and scalar_t = Constant of float"

let constructors = Scan.constructors declaration
let record = "let x = Alias.For_loop { body = Alias.Noop }\n"

(* What a test that calls the harness's IR surface adds to its hand-built record: under
   gh-ocannl-1052 linking the harness is not adoption, calling into it is. *)
let use = "let _ = Ll_test.seq\n"
let adopted = record ^ use

(* A synthetic harness in the shipping layout: a builder tier with an [Ir] alias, and a harness that
   includes it and adds one builder caller and one operand helper that touches no IR. *)
let builders_source = "module LL = Ir.Low_level\nlet seq a b : LL.t = LL.Seq (a, b)\n"

let harness_source =
  "include Ll_builders\nlet twice x = seq x x\nlet cycle ~modulus i = i mod modulus\n"

let walker =
  "let rec walk = function Alias.Seq (a,b) -> walk a + walk b | Alias.For_loop {body} -> walk body \
   | _ -> 0\n"

(* The Assignments.t fixture: [Noop] and [Seq] share Low_level's names. [Fragment.t] and [other]
   carry themselves too, but are not [Assignments.t], so their constructors must not join the
   census. *)
let assignments_declaration =
  "type t = Noop | Seq of t * t | Block_comment of string * t | Accum_op of { lhs : int }\n\
   module Fragment = struct type t = Loop of t | Leaf end\n\
   type other = Wrap of other | Bare\n"

let recursive = Scan.recursive_constructors assignments_declaration

(* checkpoint_rewind's finder before gh-ocannl-1577 converted it: one constructor of either type. *)
let seq_finder =
  "let rec find = function Seq (a, b) -> (match find a with Some x -> Some x | None -> find b) | x \
   -> Some x\n"

let () =
  let counts source = Scan.census ~constructors source in
  let assignments source = Scan.assignments_census ~constructors ~recursive source in
  p "the constructors recursive in Assignments.t are derived from its declaration"
    (List.equal String.equal (Set.to_list recursive) [ "Block_comment"; "Seq" ]
    && List.equal String.equal
         (Set.to_list
            (Scan.recursive_constructors
               (String.substr_replace_all assignments_declaration ~pattern:"| Accum_op"
                  ~with_:"| Nested of t list | Accum_op")))
         [ "Block_comment"; "Nested"; "Seq" ]);
  p
    "a finder naming Seq alone is missed by the Low_level rule and counted as an Assignments.t \
     traversal"
    ((counts seq_finder).traversals = 0
    && (not (Scan.needs_harness (counts seq_finder)))
    && assignments seq_finder = 1);
  p "a finder naming Block_comment alone is an Assignments.t traversal"
    (assignments "let rec strip = function Block_comment (_, c) -> strip c | c -> c\n" = 1);
  p "a non-recursive fold over a leaf constructor is no traversal"
    (assignments
       "let accums = fold_leaves ~init:0 ~f:(fun n -> function Accum_op _ -> n + 1 | _ -> n)\n"
     = 0
    && assignments "let rec only = function Accum_op _ -> 1 | _ -> 0\n" = 0);
  p "a Low_level traversal stays in its own column and is not counted again"
    ((counts walker).traversals = 1 && assignments walker = 0);
  p "a finder with Noop and Seq arms stays the Low_level rule's, its column unchanged"
    (let finder = "let rec find = function Noop -> None | Seq (a, b) -> find b | x -> Some x\n" in
     (counts finder).traversals = 1 && assignments finder = 0);
  p "constructors of a nested t and of another recursive type do not widen the Assignments census"
    (assignments "let rec f = function Loop x -> f x | Wrap y -> f y | z -> z\n" = 0);
  p_all "a Seq qualified by Low_level, Ll_ir or their aliases is in neither column"
    [
      "module LL = Ir.Low_level\n\
       let rec flat = function LL.Seq (a, b) -> flat a @ flat b | s -> [ s ]\n";
      "let rec flat = function Ir.Low_level.Seq (a, b) -> flat a @ flat b | s -> [ s ]\n";
      "module LL = Ir.Ll_ir\n\
       let rec flat = function LL.Seq (a, b) -> flat a @ flat b | s -> [ s ]\n";
      "let rec flat = function Ir.Ll_ir.Seq (a, b) -> flat a @ flat b | s -> [ s ]\n";
      "module LL = Ir.Low_level\n\
       module L2 = (LL : S)\n\
       let rec flat = function L2.Seq (a, b) -> flat a @ flat b | s -> [ s ]\n";
      "let f x = let module L = Ir.Low_level in let rec flat = function L.Seq (a, b) -> flat a @ \
       flat b | s -> [ s ] in flat x\n";
    ] ~f:(fun source -> (counts source).traversals = 0 && assignments source = 0);
  p "a Seq qualified by Assignments or an alias of it is an Assignments.t traversal"
    (assignments
       "let rec flat = function Ir.Assignments.Seq (a, b) -> flat a @ flat b | s -> [ s ]\n"
     = 1
    && assignments
         "module LL = Ir.Low_level\n\
          module A = Ir.Assignments\n\
          let rec flat = function A.Seq (a, b) -> flat a @ flat b | s -> [ s ]\n"
       = 1);
  p "nested Assignments.t finders are counted once each"
    (assignments ("let rec outer x = " ^ seq_finder ^ " in find x") = 1);
  p "zero records stay below the adoption floor" (not (Scan.needs_harness (counts "let x = 0")));
  p "the first record requires harness adoption" (Scan.needs_harness (counts record));
  p "two records also require harness adoption" (Scan.needs_harness (counts (record ^ record)));
  p "a private recursive walker reaches the floor without any construction"
    (let c = counts walker in
     c.records = 0 && c.traversals = 1 && Scan.needs_harness c);
  p "comment and quoted fixture records are not constructions"
    ((counts ("(* " ^ record ^ " *)\nlet fixture = {|" ^ record ^ "|}")).records = 0);
  p "record match arms are not constructions"
    ((counts "let inspect = function Alias.For_loop {body} -> body | x -> x").records = 0);
  p "tuple constructors with foreign record payloads do not count"
    ((counts "let foreign = Other.Seq { arbitrary = 1 }").records = 0);
  p "derived constructor membership includes a new inline-record constructor"
    ((Scan.census
        ~constructors:
          (Scan.constructors
             (String.substr_replace_all declaration ~pattern:"| Noop"
                ~with_:"| Noop | Future_node of { body : t }"))
        "let x = Vendor.Future_node { body = Vendor.Noop }")
       .records = 1);
  p "constructors in unrelated nested type declarations do not widen the census"
    ((Scan.census
        ~constructors:
          (Scan.constructors
             (declaration ^ "\nmodule Foreign = struct type t = Alien of {body : int} end"))
        "let x = Foreign.Alien {body = 1}")
       .records = 0);
  p "nested private walkers are counted once, not again through their parent"
    ((counts ("let rec outer x = " ^ walker ^ " in walk x")).traversals = 1);
  p "a walker inside a local module is not counted through its recursive parent"
    ((counts ("let rec outer x = let module M = struct " ^ walker ^ " end in M.walk x")).traversals
   = 1);
  let harness ?(builders = builders_source) source =
    Scan.surface [ ("Ll_builders", builders); ("Ll_test", source) ]
  in
  let surface = harness harness_source in
  let members ?(of_ = surface) module_name ~ir = Scan.members of_ module_name ~ir in
  p "the IR surface is derived: builders and their callers are in it, an operand helper is not"
    (List.equal String.equal (members "Ll_test" ~ir:true) [ "seq"; "twice" ]
    && List.equal String.equal (members "Ll_test" ~ir:false) [ "cycle" ]
    && List.equal String.equal (members "Ll_builders" ~ir:true) [ "seq" ]
    && List.equal String.equal (members "Ll_builders" ~ir:false) []);
  p "a local binding that shadows a builder is not a call into the IR surface"
    (List.mem
       (members ~of_:(harness "include Ll_builders\nlet bump seq = seq + 1\n") "Ll_test" ~ir:false)
       "bump" ~equal:String.equal);
  p "a type annotation through an Ir alias, its own or included, puts a value in the IR surface"
    (Scan.is_ir (harness "module LL = Ir.Low_level\nlet id (x : LL.t) = x\n") "Ll_test" "id"
    && Scan.is_ir (harness "include Ll_builders\nlet id (x : LL.t) = x\n") "Ll_test" "id"
    && not (Scan.is_ir (harness "let id (x : LL.t) = x\n") "Ll_test" "id"));
  p "a qualified call into the builder tier puts a harness helper in the IR surface"
    (Scan.is_ir (harness "let twice x = Ll_builders.seq x x\n") "Ll_test" "twice"
    && Scan.is_ir (harness "module B = Ll_builders\nlet twice x = B.seq x x\n") "Ll_test" "twice");
  p "a rebound Ir alias no longer marks what uses it"
    (not
       (Scan.is_ir
          (harness "module LL = Ir.Low_level\nmodule LL = Other\nlet helper = LL.value\n")
          "Ll_test" "helper"));
  p "each binding of a non-recursive group is classified on its own"
    (let group = harness "include Ll_builders\nlet builder x = seq x x and cycle x = x + 1\n" in
     Scan.is_ir group "Ll_test" "builder" && not (Scan.is_ir group "Ll_test" "cycle"));
  p "a pattern binding several names credits none of them"
    (let destructured =
       harness "let seq, cycle = (Ll_builders.seq, fun x -> x + 1)\nlet solo = Ll_builders.seq\n"
     in
     (not (Scan.is_ir destructured "Ll_test" "cycle"))
     && (not (Scan.is_ir destructured "Ll_test" "seq"))
     && Scan.is_ir destructured "Ll_test" "solo");
  p "a binding operator's pattern annotation is IR evidence"
    (Scan.is_ir
       (harness "include Ll_builders\nlet helper m = let* (x : LL.t) = m in x\n")
       "Ll_test" "helper");
  p "a harness external is classified by its declared type"
    (let externals =
       harness
         "include Ll_builders\n\
          external id : LL.t -> LL.t = \"%identity\"\n\
          external raw : int -> int = \"%identity\"\n"
     in
     Scan.is_ir externals "Ll_test" "id"
     && List.mem (Scan.members externals "Ll_test" ~ir:false) "raw" ~equal:String.equal);
  p "a local binding shadows a builder only where it is in scope"
    (Scan.is_ir
       (harness
          "include Ll_builders\nlet helper x = let built = seq x x in let seq n = n in built\n")
       "Ll_test" "helper"
    && not (Scan.is_ir (harness "include Ll_builders\nlet helper seq = seq 1\n") "Ll_test" "helper")
    );
  let redefined =
    harness ~builders:"module LL = Ir.Low_level\nlet flat (x : LL.t) = x\n"
      "include Ll_builders\nlet flat ~dims i = i + dims\n"
  in
  p "a harness redefinition of an included builder takes the class of its own definition"
    ((not (Scan.is_ir redefined "Ll_test" "flat")) && Scan.is_ir redefined "Ll_builders" "flat");
  p "each qualifier and open reads the class its own module gives a name"
    ((not (Scan.uses_surface ~surface:redefined "let _ = Ll_test.flat"))
    && Scan.uses_surface ~surface:redefined "let _ = Ll_builders.flat"
    && (not (Scan.uses_surface ~surface:redefined "open Ll_test\nlet _ = flat"))
    && Scan.uses_surface ~surface:redefined "open Ll_builders\nlet _ = flat");
  let opened_only =
    Scan.surface
      [
        ("Ll_builders", builders_source);
        ("Ll_opener", "open Ll_builders\nlet wrap (x : LL.t) = x\n");
        ("Ll_consumer", "module LL = Other\nopen Ll_opener\nlet via_open (x : LL.t) = x\n");
        ( "Ll_includer_of_opener",
          "module LL = Other\ninclude Ll_opener\nlet via_include (x : LL.t) = x\n" );
      ]
  in
  let included_chain =
    Scan.surface
      [
        ("Ll_builders", builders_source);
        ("Ll_includer", "include Ll_builders\n");
        ("Ll_consumer", "module LL = Other\nopen Ll_includer\nlet via_open (x : LL.t) = x\n");
        ("Ll_re_includer", "include Ll_includer\nlet via_include (x : LL.t) = x\n");
      ]
  in
  p "an open-imported Ir alias stays internal while an included one is re-exported"
    (Scan.is_ir opened_only "Ll_opener" "wrap"
    && (not (Scan.is_ir opened_only "Ll_consumer" "via_open"))
    && (not (Scan.is_ir opened_only "Ll_includer_of_opener" "via_include"))
    && Scan.is_ir included_chain "Ll_consumer" "via_open"
    && Scan.is_ir included_chain "Ll_re_includer" "via_include");
  let reexported_from_open =
    Scan.surface
      [
        ("Ll_builders", builders_source);
        ("Ll_reexport", "open Ll_builders\nmodule My_LL = LL\n");
        ( "Ll_consumer",
          "module LL = Other\n\
           open Ll_reexport\n\
           let ok (x : My_LL.t) = x\n\
           let leaked (x : LL.t) = x\n" );
      ]
  in
  p "a top-level module binding over an opened Ir alias exports only the new binding"
    (Scan.is_ir reexported_from_open "Ll_consumer" "ok"
    && not (Scan.is_ir reexported_from_open "Ll_consumer" "leaked"));
  let shadowed_export =
    Scan.surface
      [
        ("Ll_builders", builders_source);
        ("Ll_shadow", "include Ll_builders\nmodule LL = Other\n");
        ( "Ll_rec_shadow",
          "include Ll_builders\nmodule rec LL : sig type t = int end = struct type t = int end\n" );
        ( "Ll_consumer",
          "module LL = Ir.Low_level\nopen Ll_shadow\nlet after_shadow (x : LL.t) = x\n" );
        ( "Ll_rec_consumer",
          "module LL = Ir.Low_level\nopen Ll_rec_shadow\nlet after_rec (x : LL.t) = x\n" );
      ]
  in
  p "rebinding or rec-declaring an exported Ir alias drops the export and shadows consumers"
    ((not (Scan.is_ir shadowed_export "Ll_consumer" "after_shadow"))
    && not (Scan.is_ir shadowed_export "Ll_rec_consumer" "after_rec"));
  let open_preserves_own_export =
    Scan.surface
      [
        ("Ll_builders", builders_source);
        ("Ll_shadow", "module LL = Other\n");
        ("Ll_own_other", "module LL = Other\nopen Ll_builders\nlet inner (x : LL.t) = x\n");
        ("Ll_own_ir", "module LL = Ir.Low_level\nopen Ll_shadow\nlet inner (x : LL.t) = x\n");
        ("Ll_uses_own_other", "open Ll_own_other\nlet f (x : LL.t) = x\n");
        ("Ll_uses_own_ir", "open Ll_own_ir\nlet f (x : LL.t) = x\n");
      ]
  in
  p "a top-level open updates internal scope without overwriting the module's own exports"
    (Scan.is_ir open_preserves_own_export "Ll_own_other" "inner"
    && (not (Scan.is_ir open_preserves_own_export "Ll_uses_own_other" "f"))
    && (not (Scan.is_ir open_preserves_own_export "Ll_own_ir" "inner"))
    && Scan.is_ir open_preserves_own_export "Ll_uses_own_ir" "f");
  let nested_and_harness_alias =
    Scan.surface
      [
        ("Ll_builders", builders_source);
        ( "Ll_nested",
          "module Sub = struct module LL = Ir.Low_level end\n\
           module _ = Ir.Low_level\n\
           let f () = let module LL = Ir.Low_level in ()\n" );
        ("Ll_nested_consumer", "module LL = Other\nopen Ll_nested\nlet f (x : LL.t) = x\n");
        ("Ll_own_other", "module LL = Other\nopen Ll_builders\n");
        ("Ll_includer", "include Ll_builders\n");
        ( "Ll_dotted_consumer",
          "let ok (x : Ll_includer.LL.t) = x\nlet via_open (x : Ll_own_other.LL.t) = x\n" );
        ("Ll_alias", "module B = Ll_builders\n");
        ("Ll_alias_opener", "module B = Other\nopen Ll_alias\n");
        ("Ll_alias_includer", "include Ll_alias\n");
        ("Ll_wrapper", "module Ll_builders = Ll_alias.B\n");
      ]
  in
  p
    "nested or anonymous module bindings export nothing and qualified or opened harness aliases \
     follow exports"
    ((not (Scan.is_ir nested_and_harness_alias "Ll_nested_consumer" "f"))
    && Scan.is_ir nested_and_harness_alias "Ll_dotted_consumer" "ok"
    && (not (Scan.is_ir nested_and_harness_alias "Ll_dotted_consumer" "via_open"))
    && Scan.uses_surface ~surface:nested_and_harness_alias "open Ll_alias\nlet _ = B.seq"
    && Scan.uses_surface ~surface:nested_and_harness_alias "let _ = Ll_alias.B.seq"
    && (not
          (Scan.uses_surface ~surface:nested_and_harness_alias "open Ll_alias_opener\nlet _ = B.seq"))
    && (not (Scan.uses_surface ~surface:nested_and_harness_alias "let _ = Ll_alias_opener.B.seq"))
    && Scan.uses_surface ~surface:nested_and_harness_alias "open Ll_alias_includer\nlet _ = B.seq"
    && Scan.uses_surface ~surface:nested_and_harness_alias
         "open Ll_wrapper\nlet _ = Ll_builders.seq");
  let ctor_vs_module =
    Scan.surface
      [
        ( "Ll_builders",
          "module LL = Ir.Low_level\ntype marker = LL\nlet seq a b : LL.t = LL.Seq (a, b)\n" );
        ( "Ll_test",
          "include Ll_builders\n\
           let marker = Ll_builders.LL\n\
           let is_marker = function Ll_builders.LL -> true\n\
           let is_pat_open_marker = function Ll_builders.(LL) -> true\n\
           let bare_ctor = let open Ll_builders in LL\n\
           let annotated (x : Ll_builders.LL.t) = x\n\
           let mod_ref () = let module _ = Ll_builders.LL in ()\n\
           let is_seq = function LL.(Seq (_, _)) -> true | _ -> false\n\
           let ty_open (x : LL.(t)) = x\n\
           module LL = Other\n\
           let outer_ll (x : LL.t) = x\n\
           let nested_ty_open (x : Ll_builders.(LL.t)) = x\n\
           let nested_pat_open = function Ll_builders.((x : LL.t)) -> x\n\
           let nested_pat_open_seq = function Ll_builders.(LL.(Seq (_, _))) -> true | _ -> false\n\
           let after_pat_open (x : LL.t) = x\n\
           let cty_open () =\n\
           let module M = struct\n\
           class type c = let open Ll_builders in object method m : LL.t end\n\
           end in ()\n\
           let sig_open () =\n\
           let module M : sig\n\
           open Ll_builders\n\
           val x : LL.t\n\
           end = struct let x = Obj.magic () end in ()\n\
           let sig_shadow () =\n\
           let module M : sig\n\
           open Ll_builders\n\
           module LL : sig type t end\n\
           val x : LL.t\n\
           end = struct module LL = struct type t = int end let x = 0 end in ()\n\
           let sig_alias_non_ir () =\n\
           let module M : sig\n\
           open Ll_builders\n\
           module LL = Other\n\
           val x : LL.t\n\
           end = struct module LL = Other let x = Obj.magic () end in ()\n\
           let sig_modsubst_non_ir () =\n\
           let module M : sig\n\
           open Ll_builders\n\
           module LL := Other\n\
           val x : LL.t\n\
           end = struct let x = Obj.magic () end in ()\n\
           let sig_alias_harness () =\n\
           let module M : sig\n\
           module B = Ll_builders\n\
           open B\n\
           val x : LL.t\n\
           end = struct module B = Ll_builders let x = Obj.magic () end in ()\n\
           let sig_modsubst_harness () =\n\
           let module M : sig\n\
           module B := Ll_builders\n\
           open B\n\
           val x : LL.t\n\
           end = struct let x = Obj.magic () end in ()\n\
           let sig_recmodule () =\n\
           let module M : sig\n\
           open Ll_builders\n\
           module rec LL : sig type t = int end\n\
           val x : LL.t\n\
           end = struct\n\
           module rec LL : sig type t = int end = struct type t = int end\n\
           let x = 0\n\
           end in ()\n\
           let mty_functor_shadow () =\n\
           let module M : sig\n\
           open Ll_builders\n\
           module type F = functor (LL : sig type t end) -> sig val x : LL.t end\n\
           end = struct\n\
           open Ll_builders\n\
           module type F = functor (LL : sig type t end) -> sig val x : LL.t end\n\
           end in ()\n\
           let asgns_ref (c : Assignments.comp) = ignore c\n" );
      ]
  in
  p "a qualified constructor sharing an Ir alias name stays outside the IR surface"
    ((not (Scan.is_ir ctor_vs_module "Ll_test" "marker"))
    && (not (Scan.is_ir ctor_vs_module "Ll_test" "is_marker"))
    && (not (Scan.is_ir ctor_vs_module "Ll_test" "is_pat_open_marker"))
    && (not (Scan.is_ir ctor_vs_module "Ll_test" "bare_ctor"))
    && Scan.is_ir ctor_vs_module "Ll_test" "annotated"
    && Scan.is_ir ctor_vs_module "Ll_test" "mod_ref");
  p "a value naming the IR only through Assignments is in the IR surface"
    (Scan.is_ir ctor_vs_module "Ll_test" "asgns_ref");
  p "pattern local opens resolve opened aliases and IR paths without leaking"
    (Scan.is_ir ctor_vs_module "Ll_test" "is_seq"
    && Scan.is_ir ctor_vs_module "Ll_test" "nested_pat_open"
    && Scan.is_ir ctor_vs_module "Ll_test" "nested_pat_open_seq"
    && not (Scan.is_ir ctor_vs_module "Ll_test" "after_pat_open"));
  p "type local opens resolve opened aliases and IR paths over outer shadowing"
    (Scan.is_ir ctor_vs_module "Ll_test" "ty_open"
    && (not (Scan.is_ir ctor_vs_module "Ll_test" "outer_ll"))
    && Scan.is_ir ctor_vs_module "Ll_test" "nested_ty_open");
  p "class-type local opens resolve opened aliases" (Scan.is_ir ctor_vs_module "Ll_test" "cty_open");
  p "signature opens resolve opened aliases" (Scan.is_ir ctor_vs_module "Ll_test" "sig_open");
  p "signature module declarations and aliases shadow or rebind outer aliases"
    ((not (Scan.is_ir ctor_vs_module "Ll_test" "sig_shadow"))
    && (not (Scan.is_ir ctor_vs_module "Ll_test" "sig_alias_non_ir"))
    && Scan.is_ir ctor_vs_module "Ll_test" "sig_alias_harness");
  p "signature module substitutions shadow or rebind outer aliases"
    ((not (Scan.is_ir ctor_vs_module "Ll_test" "sig_modsubst_non_ir"))
    && Scan.is_ir ctor_vs_module "Ll_test" "sig_modsubst_harness");
  p "signature recursive modules shadow outer aliases"
    (not (Scan.is_ir ctor_vs_module "Ll_test" "sig_recmodule"));
  p "module-type functor parameters shadow outer aliases"
    (not (Scan.is_ir ctor_vs_module "Ll_test" "mty_functor_shadow"));
  let uses source = Scan.uses_surface ~surface source in
  p "a qualified builder call uses the IR surface" (uses "let _ = Ll_test.seq");
  p "linking for an operand helper alone uses nothing of the IR surface"
    (not (uses "let _ = Ll_test.cycle ~modulus:3 1"));
  p "an alias of the harness reaches the IR surface"
    (uses "module L = Ll_test\nlet _ = L.twice" && not (uses "module L = Ll_test\nlet _ = L.cycle"));
  p "an alias of the public builder tier reaches the IR surface"
    (uses "module B = Ll_builders\nlet _ = B.seq");
  p "an unqualified builder counts only under an open of the harness"
    (uses "open Ll_test\nlet _ = seq"
    && (not (uses "let _ = seq"))
    && not (uses "let _ = seq\nopen Ll_test"));
  p "a local open covers its body alone"
    (uses "let _ = Ll_test.(seq)" && not (uses "let _ = Ll_test.(cycle)\nlet _ = seq"));
  p "a name the file binds for itself is not taken for the builder under an open"
    (not (uses "open Ll_test\nlet f seq = seq"));
  p "only an exact harness path is the harness, not a same-named nested module"
    ((not (uses "let _ = Outer.Ll_test.seq"))
    && (not (uses "module L = Outer.Ll_test\nlet _ = L.seq"))
    && not (uses "open Outer.Ll_test\nlet _ = seq"));
  p "a test's own binding shadows an open only where it is in scope, and a later open shadows it"
    (uses "open Ll_test\nlet f x = let y = seq x x in let seq = 1 in y + seq"
    && uses "let seq = 1\nopen Ll_test\nlet _ = seq"
    && not (uses "open Ll_test\nlet seq = 1\nlet _ = seq"));
  p "a constrained alias of the harness is still the harness"
    (uses "module B : S = Ll_builders\nlet _ = B.seq"
    && uses "module B = (Ll_builders : S)\nlet _ = B.seq");
  p "functor parameters, unpacks, externals, instance variables and ancestors shadow the harness"
    ((not (uses "module B = Ll_builders\nmodule F (B : S) = struct let _ = B.seq end"))
    && (not (uses "module B = Ll_builders\nlet f (module B : S) = B.seq"))
    && (not (uses "open Ll_test\nexternal seq : int -> int = \"x\"\nlet _ = seq"))
    && (not (uses "open Ll_test\nlet o = object val seq = 1 method m = seq end"))
    && (not (uses "open Ll_test\nclass c seq = object method m = seq end"))
    && not (uses "open Ll_test\nclass c = object inherit p as seq method m = seq#x end"));
  p "a class-expression open of the harness reaches its builders"
    (uses "class c = let open Ll_test in object method m = seq end");
  p "class val initializers, inherit expressions and earlier methods see the outer scope"
    (uses "open Ll_test\nlet o = object val seq = seq method m = seq end"
    && uses "open Ll_test\nclass c = object inherit p seq as seq method m = seq#x end"
    && uses "open Ll_test\nlet o = object method before = seq val seq = 1 method after = seq end");
  p "a binding operator the harness defines is a call into it"
    (Scan.uses_surface
       ~surface:(harness "include Ll_builders\nlet ( let* ) m f : LL.t = f m\n")
       "open Ll_test\nlet _ = let* x = 1 in x"
    && not
         (Scan.uses_surface
            ~surface:(harness "let ( let* ) m f = f m\n")
            "open Ll_test\nlet _ = let* x = 1 in x"));
  (* The deliberate boundary: an open the scan cannot read is not taken to shadow the harness, as
     the tree's [open Ll_test] then [open Verdict.Claims] requires. *)
  p "an unreadable open after the harness's does not hide its builders"
    (uses "open Ll_test\nopen Verdict.Claims\nlet _ = seq");
  p "an alias counts only where it is in scope and not rebound"
    ((not (uses "module L = Other\nlet _ = L.seq\nmodule L = Ll_test\nlet _ = L.cycle"))
    && (not (uses "module L = Ll_test\nmodule L = Other\nlet _ = L.seq"))
    && (not (uses "module M = struct module L = Ll_test end\nlet _ = L.seq"))
    && uses "let _ = let module L = Ll_test in L.seq"
    && not (uses "let _ = let module L = Ll_test in 0\nlet _ = L.seq"));
  let linked content =
    Scan.linked ~directory_modules:[ "new"; "other" ] ~module_name:"new"
      (Test_scan.Dune_stanza_scan.stanzas content)
  in
  p "a sibling stanza's harness does not cover this module"
    (not
       (linked
          "(test (name new) (modules new)) (test (name other) (modules other) (libraries ll_test))"));
  p "default module membership links the owning harness"
    (linked "(test (name new) (libraries ll_test)) (test (name other) (modules other))");
  p "ordered-set exclusion prevents harness membership"
    (not (linked "(library (name tests) (modules (:standard \\ new)) (libraries ll_test))"));
  p "a new subdirectory in either package is in scope"
    (Scan.test_source "test/future/new.ml" && Scan.test_source "arrayjit/test/future/new.ml");
  let exe = Stdlib.Sys.argv.(1) in
  let root = Stdlib.Filename.temp_dir "ll ratchet control " "" in
  let write path data = Out_channel.write_all (Stdlib.Filename.concat root path) ~data in
  List.iter [ "test"; "arrayjit"; "arrayjit/test"; "arrayjit/lib"; "context" ] ~f:(fun dir ->
      Unix.mkdir (Stdlib.Filename.concat root dir) 0o700);
  write "arrayjit/lib/ll_ir.ml" declaration;
  write "context/assignments.ml" assignments_declaration;
  Unix.mkdir (Stdlib.Filename.concat root "test/support") 0o700;
  write "test/support/ll_builders.ml" builders_source;
  write "test/support/ll_test.ml" harness_source;
  List.iter
    [ ("test", 200); ("arrayjit/test", 20) ]
    ~f:(fun (dir, count) ->
      for i = 1 to count do
        write (Printf.sprintf "%s/empty%d.ml" dir i) ""
      done);
  write "test/dune" "(test (name new) (modules new))";
  let run ?(exempt = false) ?(permanent = false) () =
    Fresh_process.run ~exe
      [
        (if permanent then "--fixture-permanent"
         else if exempt then "--fixture-exempt"
         else "--fixture");
        root;
      ]
  in
  let check label ~exit ~message child =
    let ok =
      Fresh_process.matches
        ~stream:(if exit = 0 then `Stdout else `Stderr)
        ~exit ~contains:[ message ] child
    in
    if not ok then Fresh_process.report ~label child;
    p label ok
  in
  write "test/new.ml" adopted;
  let unlinked = run () in
  check "shipping scanner refuses the first unlinked record builder" ~exit:1
    ~message:"test/new.ml: requires ll_test" unlinked;
  let _, refusal_stdout, _ = unlinked in
  p "migration diagnostics stay on stderr"
    (Fresh_process.matches ~stream:`Stderr ~exit:1
       ~contains:[ "test/new.ml records=1 traversals=0" ]
       unlinked
    && not (String.is_substring refusal_stdout ~substring:"test/new.ml records=1 traversals=0"));
  write "test/dune" "(test (name new) (modules new) (libraries ll_test))";
  let census = run () in
  check "shipping scanner reports remaining adopted records without refusing them" ~exit:0
    ~message:"test/new.ml -- records=1 traversals=0" census;
  let _, _, census_stderr = census in
  p "adopted census is confined to stdout"
    (not (String.is_substring census_stderr ~substring:"test/new.ml -- records=1 traversals=0"));
  write "test/new.ml" (record ^ record ^ walker ^ walker ^ use);
  check "growth of both adopted metrics stays visible and non-refusing" ~exit:0
    ~message:"test/new.ml -- records=2 traversals=2" (run ());
  write "test/new.ml" (walker ^ use);
  check "adopted private traversals appear without record construction" ~exit:0
    ~message:"test/new.ml -- records=0 traversals=1" (run ());
  write "test/new.ml" use;
  let status, text, _ = run () in
  p "adopted sources with no remaining hand-built IR have no census row"
    (Poly.equal status (Unix.WEXITED 0)
    && not (String.is_substring text ~substring:"test/new.ml -- records="));
  write "test/new.ml" adopted;
  check "shipping scanner prints the derived operand helpers that adopt nothing" ~exit:0
    ~message:
      "Ll_builders values outside the IR surface (adopt nothing): (none)\n\
       Ll_test values outside the IR surface (adopt nothing): cycle\n"
    (run ());
  (* The gh-ocannl-1052 negative control: the stanza links ll_test, and the source calls only an
     operand helper, so its hand-built record is still debt. *)
  write "test/new.ml" (record ^ "let _ = Ll_test.cycle ~modulus:3 1\n");
  check "linking ll_test for an operand helper alone retires nothing" ~exit:1
    ~message:"test/new.ml: links ll_test but calls none of its IR surface" (run ());
  check "a linked-but-unused file is held to its migration row" ~exit:0 ~message:"control exemption"
    (run ~exempt:true ());
  let status, text, _ = run ~exempt:true () in
  p "migration debt is not repeated in the adopted census"
    (Poly.equal status (Unix.WEXITED 0)
    && not (String.is_substring text ~substring:"test/new.ml -- records="));
  write "test/new.ml" adopted;
  let base_stanza = "(test (name new) (modules new) (libraries ll_test))" in
  let selection ?(modules = "(modules choice)") ?(harness = "ll_test") () =
    "(test (name choice) " ^ modules ^ " (libraries " ^ harness
    ^ " (select choice.ml from (backend -> choice.real.ml) (-> choice.missing.ml))))"
  in
  write "test/choice.real.ml" adopted;
  write "test/choice.missing.ml" adopted;
  write "test/dune" (base_stanza ^ selection ());
  check "both select arms inherit the generated target module's harness" ~exit:0
    ~message:"Adoption threshold:" (run ());
  write "test/dune" (base_stanza ^ selection ~modules:"" ());
  check "default module ownership includes select targets, not arm basenames" ~exit:0
    ~message:"Adoption threshold:" (run ());
  write "test/dune" (base_stanza ^ selection ~harness:"" ());
  let missing_select_harness = run () in
  check "a sibling harness cannot cover the selected real source" ~exit:1
    ~message:"test/choice.real.ml: requires ll_test" missing_select_harness;
  check "the off-platform select arm is checked independently too" ~exit:1
    ~message:"test/choice.missing.ml: requires ll_test" missing_select_harness;
  write "test/dune"
    (base_stanza ^ "(test (name choice) (modules choice) (libraries"
   ^ " (select choice.ml from (backend ll_test -> choice.real.ml)"
   ^ " (!ll_test -> choice.missing.ml))))");
  let ((_, _, arm_stderr) as arm_local_harness) = run () in
  check "the fallback still needs its own harness declaration" ~exit:1
    ~message:"test/choice.missing.ml: requires ll_test" arm_local_harness;
  p "a select arm can link its own harness"
    (not (String.is_substring arm_stderr ~substring:"test/choice.real.ml: requires ll_test"));
  write "test/dune" (base_stanza ^ selection ~modules:"(modules (:standard \\ choice))" ());
  check "select target exclusion prevents harness ownership" ~exit:1
    ~message:"test/choice.real.ml: requires ll_test" (run ());
  write "test/dune"
    (base_stanza ^ selection ()
   ^ "(test (name other) (modules other) (libraries (select other.ml from (-> choice.real.ml))))");
  check "every owning select stanza must link the harness for a shared arm" ~exit:1
    ~message:"test/choice.real.ml: requires ll_test" (run ());
  Unix.unlink (Stdlib.Filename.concat root "test/choice.real.ml");
  Unix.unlink (Stdlib.Filename.concat root "test/choice.missing.ml");
  write "test/dune" base_stanza;
  Unix.mkdir (Stdlib.Filename.concat root "test/shared") 0o700;
  write "test/shared/copied.ml" adopted;
  let copied_stanza ?(harness = "ll_test") ?(modules = "(modules copied)") () =
    "(test (name copied) " ^ modules ^ " (libraries " ^ harness ^ "))"
  in
  let copy = "(copy_files (files shared/copied.ml))" in
  write "test/dune" (base_stanza ^ copy ^ copied_stanza ());
  check "an unowned copy source inherits its destination harness" ~exit:0
    ~message:"Adoption threshold:" (run ());
  write "test/dune" (base_stanza ^ copy ^ copied_stanza ~modules:"" ());
  check "copied targets enter default module ownership" ~exit:0 ~message:"Adoption threshold:"
    (run ());
  write "test/shared/dune" "(library (name original) (modules copied) (libraries ll_test))";
  write "test/dune" (base_stanza ^ copy ^ copied_stanza ~harness:"" ());
  check "a linked original cannot hide an unlinked copied consumer" ~exit:1
    ~message:"test/shared/copied.ml: requires ll_test" (run ());
  write "test/dune" (base_stanza ^ "(copy_files# shared/copied.ml)" ^ copied_stanza ());
  check "short copy_files# retains source ownership" ~exit:0 ~message:"Adoption threshold:" (run ());
  write "arrayjit/test/dune"
    "(copy_files ../../test/copied.ml) (test (name copied) (modules copied) (libraries ll_test))";
  check "literal copy chains retain every consumer" ~exit:0 ~message:"Adoption threshold:" (run ());
  write "arrayjit/test/dune"
    "(copy_files ../../test/copied.ml) (test (name copied) (modules copied))";
  check "an unlinked consumer at the end of a copy chain is refused" ~exit:1
    ~message:"test/shared/copied.ml: requires ll_test" (run ());
  write "arrayjit/test/dune" "";
  write "test/dune" (base_stanza ^ "(copy_files shared/*.ml)" ^ copied_stanza ());
  check "unsupported copy globs are refused explicitly" ~exit:1
    ~message:"unsupported copy_files glob or dynamic source" (run ());
  write "test/dune" (base_stanza ^ "(copy_files ../outside.ml)" ^ copied_stanza ());
  check "copy inputs outside the declared corpus are refused explicitly" ~exit:1
    ~message:"source input outside declared test corpus" (run ());
  write "dune" "(subdir staging (copy_files ../outside.ml))";
  write "test/dune" (base_stanza ^ "(copy_files ../staging/outside.ml)" ^ copied_stanza ());
  check "copy chains cannot hide an origin outside the declared corpus" ~exit:1
    ~message:"source input outside declared test corpus" (run ());
  write "dune" "";
  Unix.unlink (Stdlib.Filename.concat root "test/shared/copied.ml");
  write "test/shared/dune" "";
  write "test/dune" base_stanza;
  Unix.mkdir (Stdlib.Filename.concat root "test/ppx") 0o700;
  write "test/ppx/fixture_expected.ml" record;
  check "PPX output goldens do not require a library-owning stanza" ~exit:0
    ~message:"Adoption threshold:" (run ());
  write "test/fixture_expected.ml" record;
  check "ordinary unowned sources cannot borrow the PPX golden exclusion" ~exit:1
    ~message:"test/fixture_expected.ml: requires ll_test" (run ());
  Unix.unlink (Stdlib.Filename.concat root "test/fixture_expected.ml");
  Unix.unlink (Stdlib.Filename.concat root "test/dune");
  write "dune" "(subdir test (test (name new) (modules new) (libraries ll_test)))";
  check "shipping scanner resolves a parent subdir owning the adopted test" ~exit:0
    ~message:"Adoption threshold:" (run ());
  write "test/dune" "(test (name other) (modules other))";
  write "dune" "(subdir test (test (name new) (libraries ll_test)))";
  check "parent subdir defaults share ownership with physical child stanzas" ~exit:0
    ~message:"Adoption threshold:" (run ());
  Unix.unlink (Stdlib.Filename.concat root "test/dune");
  write "dune" "(include_subdirs unqualified) (library (name parent) (libraries ll_test))";
  check "shipping scanner explicitly refuses include_subdirs ownership" ~exit:1
    ~message:"unsupported module ownership directive include_subdirs" (run ());
  write "dune" "(subdir test (include_subdirs qualified))";
  check "nested include_subdirs cannot escape the ownership refusal" ~exit:1
    ~message:"test: unsupported module ownership directive include_subdirs" (run ());
  write "dune" "(subdir test (include test_stanzas))";
  check "unresolved Dune includes are explicit ownership refusals" ~exit:1
    ~message:"test: unsupported module ownership directive include" (run ());
  write "dune" "(include_subdirs no)";
  write "test/dune" "(test (name new) (modules new) (libraries ll_test))";
  check "include_subdirs no keeps direct ownership valid" ~exit:0 ~message:"Adoption threshold:"
    (run ());
  write "dune" "(subdir unrelated (include_subdirs unqualified))";
  check "unrelated ownership directives do not widen scanner scope" ~exit:0
    ~message:"Adoption threshold:" (run ());
  check "shipping scanner refuses stale exemptions after adoption" ~exit:1
    ~message:"test/new.ml: stale ll_test exemption" (run ~exempt:true ());
  write "test/dune" "(test (name new) (modules new))";
  write "test/new.ml" walker;
  check "shipping scanner refuses a private traversal alone" ~exit:1
    ~message:"test/new.ml: requires ll_test" (run ());
  check "shipping scanner accepts an explicitly exempt migration" ~exit:0
    ~message:"control exemption" (run ~exempt:true ());
  write "test/new.ml" (record ^ record);
  check "migration debt at its recorded builder cap remains valid" ~exit:0
    ~message:"control exemption" (run ~exempt:true ());
  write "test/new.ml" record;
  check "decreased migration debt remains valid" ~exit:0 ~message:"control exemption"
    (run ~exempt:true ());
  write "test/new.ml" (record ^ record ^ record);
  check "new builders in an exempt file exceed its migration cap" ~exit:1
    ~message:"test/new.ml: migration debt grew beyond ll_test baseline (records 3/2"
    (run ~exempt:true ());
  check "an intentional permanent exception is not a migration quota" ~exit:0
    ~message:"control permanent exemption" (run ~permanent:true ());
  write "test/new.ml" (walker ^ walker);
  check "new private traversals in an exempt file exceed their independent cap" ~exit:1
    ~message:"traversals 2/1" (run ~exempt:true ());
  write "test/new.ml" (walker ^ walker ^ use);
  write "test/dune" "(test (name new) (modules new) (libraries ll_test))";
  check "permanent exemptions also become stale after harness adoption" ~exit:1
    ~message:"test/new.ml: stale ll_test exemption" (run ~permanent:true ());
  write "test/dune" "(test (name new) (modules new))";
  (* Census only: an unlinked file whose one traversal is of Assignments.t is reported, not
     refused. *)
  write "test/new.ml" seq_finder;
  check "an unlinked Assignments.t finder is reported in its census column without refusal" ~exit:0
    ~message:
      "recursive in Assignments.t: Block_comment, Seq):\ntest/new.ml -- assignments_traversals=1\n"
    (run ());
  write "arrayjit/lib/ll_ir.ml" "include Ll_ir\n";
  check "shipping scanner refuses an empty IR constructor set" ~exit:1
    ~message:"arrayjit/lib/ll_ir.ml: no IR constructors found" (run ());
  write "arrayjit/lib/ll_ir.ml" declaration;
  write "context/assignments.ml" "type t = Noop | Accum_op of { lhs : int }\n";
  check "an Assignments.t declaring no nesting constructor is refused, not read as an empty census"
    ~exit:1 ~message:"context/assignments.ml: its type t declares no constructor carrying a t"
    (run ());
  write "context/assignments.ml" assignments_declaration;
  write "test/new.ml" "";
  write "arrayjit/test/new.ml" (record ^ record ^ record ^ "module B = Ll_builders\nlet _ = B.seq\n");
  check "new arrayjit debt requires explicit adoption" ~exit:1
    ~message:"arrayjit/test/new.ml: requires ll_test" (run ());
  write "arrayjit/test/dune" "(test (name new) (modules new) (libraries arrayjit.ll_builders))";
  check "public arrayjit builders satisfy adoption and retain the remaining record census" ~exit:0
    ~message:"arrayjit/test/new.ml -- records=3 traversals=0" (run ());
  write "arrayjit/test/dune" "(test (name new) (modules new) (libraries ll_builders))";
  check "private builder spelling does not satisfy package adoption" ~exit:1
    ~message:"arrayjit/test/new.ml: requires ll_test" (run ());
  write "arrayjit/test/dune"
    "(test (name new) (modules new)) (library (name other) (modules other) (libraries \
     arrayjit.ll_builders))";
  check "public builders in another stanza do not cover this consumer" ~exit:1
    ~message:"arrayjit/test/new.ml: requires ll_test" (run ());
  write "arrayjit/test/dune" "";
  write "arrayjit/test/new.ml" "";
  for i = 1 to 20 do
    Unix.unlink (Stdlib.Filename.concat root (Printf.sprintf "arrayjit/test/empty%d.ml" i))
  done;
  check "shipping scanner refuses an emptied arrayjit source root" ~exit:1
    ~message:"arrayjit/test/: source inventory below floor" (run ());
  Test_utils.remove_tree root
