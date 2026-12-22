(* gh-ocannl-1323, gh-ocannl-1463: a schedule op refuses via [Result.t], or the raise is an
   invariant -- never a bare [invalid_arg] in between.

   [Schedule.apply_classified] returns [Result.t] directly for the refusals the ops return through
   [Schedule.refuse] ([Error (Illegal_schedule _)]); any exception escaping schedule application is
   a transform bug, fatal under [strict_failure_classification]. Because OCaml has no checked
   exceptions, a new op precondition written the old way, as a bare [invalid_arg], still type-checks
   inside a [Result.t]-returning transform and would end a search instead of declining one candidate
   -- loudly on the C backends, but on the GPU-only paths (Tensorize, cooperative Stage, Fold_mma)
   only on a GPU sweep. This scan makes the choice explicit where it is written: every untyped raise
   that schedule application can reach in [arrayjit/lib/schedule.ml] carries its own [(* invariant:
   ... *)] comment, saying why reaching it is a bug rather than a property of the candidate.

   What "can reach" means here: every binding strictly before the named bound ([s.line < limit] in
   [classify] — strictly before [apply_classified] in [arrayjit/lib/schedule.ml], and strictly
   before [sketch_schedule] in [arrayjit/lib/sketch_families.ml]). The bound function's own body and
   bindings after it (such as [apply] and [fission_segmented] in [schedule.ml]) are outside the
   scanned region; calls into other modules ([Low_level.simplify_llc] and the like) and category-3
   internal-invariant failures ([_exn] helpers, array/index bounds, [assert]) are intentionally out
   of scope and stay fatal during ordinary candidate search under [strict_failure_classification]
   (with [Schedule_outcome.classify_raw]'s narrow [Cache_replay] exception containing an unwrapped
   [Assert_failure] or [Stack_overflow] to evict a stale entry). An untyped raise is a [Pexp_ident]
   whose last component is in [untyped_idents] ([invalid_arg], [invalid_argf], [failwith],
   [failwithf], [failwiths]), however qualified, or a [Pexp_construct] whose last component is in
   [untyped_constructors] ([Invalid_argument], [Failure]) -- read on the parse tree, so a comment or
   string naming them is not a site. Other raise spellings ([raise_s], cross-module laundered raises
   such as [Schedule_outcome.raise_cause], and non-[Invalid_argument]/[Failure] constructors) are
   not matched by this list. The marker is the one textual part: a comment opening with the [marker]
   text on the site's line or within the [marker_window] lines above it, and each marker answers for
   one site only, so one comment cannot vouch for a neighbour it was not written about.

   gh-ocannl-1390 and gh-ocannl-1463 lift the same rule one level up, to the sketch builder:
   [Sketch_families]' applicability preconditions return [Error] through its own [refuse] (an
   [Illegal_schedule] at check ["Autotune.sketch"]) or [Unsupported] instead of raising, so every
   untyped raise bound strictly before [sketch_schedule] in [arrayjit/lib/sketch_families.ml]
   carries the same marker. Each scanned source is named on the command line with its bound and its
   typed alternative.

   Why this scan stays active (gh-ocannl-2923 stage b, [docs/design/gh-ocannl-1463.md] §§6.2–6.3):
   OCaml has no checked exceptions or typed effects; [-nopervasives -open] leaves qualified and
   compilation-unit raises reachable (and shadowing [Stdlib]/[Base] breaks PPX expansions), a
   monad/effect surface cannot stop raises inside continuations, and [-nostdlib] + [-H] requires
   splitting both [arrayjit.ir] and [arrayjit.autotune_core], maintaining a curated facade over
   [Base], [Stdlib], and lower [Ir] (plus either dropping PPXs from transform modules or
   re-exporting their generated-code dependencies), while still leaving [external "%raise"] and
   unwrapped [Ir] helpers reachable. Reopen retirement only if OCaml gains checked exceptions/typed
   effects or a future refactoring isolates transform libraries with a minimal dependency
   surface. *)

open Base
open Stdio
open Verdict.Claims
module Read = Test_scan.Config_key_scan
module Ast_traverse = Ppxlib.Ast_traverse

let marker = "(* invariant:"
let marker_window = 4
let untyped_idents = [ "invalid_arg"; "invalid_argf"; "failwith"; "failwithf"; "failwiths" ]
let untyped_constructors = [ "Invalid_argument"; "Failure" ]

type site = { line : int; what : string }

(* The line a top-level [name] is bound on, or [None] when the source binds no such value. *)
let binding_line structure name =
  List.find_map structure ~f:(fun (item : Ppxlib.structure_item) ->
      match item.pstr_desc with
      | Pstr_value (_, bindings) ->
          List.find_map bindings ~f:(fun (vb : Ppxlib.value_binding) ->
              match vb.pvb_pat.ppat_desc with
              | Ppat_var { txt; _ } when String.equal txt name ->
                  Some item.pstr_loc.loc_start.pos_lnum
              | _ -> None)
      | _ -> None)

let untyped_sites structure =
  let found = ref [] in
  let iterator =
    object
      inherit Ast_traverse.iter as super

      method! expression expression =
        let line = expression.pexp_loc.loc_start.pos_lnum in
        (match expression.pexp_desc with
        | Pexp_ident _ -> (
            match Option.bind (Read.longident_of expression) ~f:List.last with
            | Some name when List.mem untyped_idents name ~equal:String.equal ->
                found := { line; what = name } :: !found
            | _ -> ())
        | Pexp_construct ({ txt; _ }, _) -> (
            match List.last (Read.flatten_longident txt) with
            | Some name when List.mem untyped_constructors name ~equal:String.equal ->
                found := { line; what = name } :: !found
            | _ -> ())
        | _ -> ());
        super#expression expression
    end
  in
  iterator#structure structure;
  List.sort !found ~compare:(fun a b -> Int.compare a.line b.line)

(* [Ok sites_in_region] when the bound is found, each site paired with whether a marker of its own
   answers for it; markers are consumed nearest-first, in source order. *)
let classify ?(bound = "apply_classified") content =
  let structure = Read.structure_with_inlined_functors content in
  match binding_line structure bound with
  | None -> Error ("the source binds no " ^ bound)
  | Some limit ->
      let lines = Array.of_list (String.split_lines content) in
      let has_marker n =
        n >= 1 && n <= Array.length lines && String.is_substring lines.(n - 1) ~substring:marker
      in
      let used = Hash_set.create (module Int) in
      let sites = List.filter (untyped_sites structure) ~f:(fun s -> s.line < limit) in
      Ok
        (List.map sites ~f:(fun site ->
             let candidates =
               List.init (marker_window + 1) ~f:(fun d -> site.line - d)
               |> List.filter ~f:(fun n -> has_marker n && not (Hash_set.mem used n))
             in
             match candidates with
             | n :: _ ->
                 Hash_set.add used n;
                 (site, true)
             | [] -> (site, false)))

let unmarked content =
  match classify ~bound:"apply_classified" content with
  | Error e -> Error e
  | Ok sites -> Ok (List.filter_map sites ~f:(fun (s, ok) -> Option.some_if (not ok) s))

(* Synthetic controls, each a source whose verdict is known: every spelling the reader catches, the
   marker's reach and its one-site budget, and the region bound. *)
let control_cases =
  let tail = "\nlet apply_classified x = x\n" in
  [
    ("a bare invalid_arg before the bound", "let f () = invalid_arg \"x\"" ^ tail, 1);
    ("a qualified Stdlib.invalid_arg", "let f () = Stdlib.invalid_arg \"x\"" ^ tail, 1);
    ("a failwith", "let f () = failwith \"x\"" ^ tail, 1);
    ("a Printf.ksprintf failwith", "let f () = Printf.ksprintf failwith \"%d\" 1" ^ tail, 1);
    ("a raised Invalid_argument", "let f () = raise (Invalid_argument \"x\")" ^ tail, 1);
    ("a raised Failure", "let f () = raise (Failure \"x\")" ^ tail, 1);
    ("a marked site", "(* invariant: unreachable. *)\nlet f () = invalid_arg \"x\"" ^ tail, 0);
    ( "two sites under one marker",
      "(* invariant: one of them. *)\nlet f () = invalid_arg \"x\"\nlet g () = failwith \"y\""
      ^ tail,
      1 );
    ( "a marker beyond the window",
      "(* invariant: too far. *)\n\n\n\n\n\nlet f () = invalid_arg \"x\"" ^ tail,
      1 );
    ("a site after the bound", "let apply_classified x = x\nlet f () = invalid_arg \"x\"\n", 0);
    ("a comment naming invalid_arg", "(* invalid_arg \"x\" *)\nlet f () = ()" ^ tail, 0);
  ]

(* The scanned sources, as [(path, bound, typed alternative)] triples from the command line. *)
let rec triples = function
  | path :: bound :: typed :: rest ->
      Option.map (triples rest) ~f:(fun t -> (path, bound, typed) :: t)
  | [] -> Some []
  | _ -> None

let scan (source, bound, typed) =
  let name = Stdlib.Filename.basename source in
  let content = In_channel.read_all source in
  match classify ~bound content with
  | Error e -> fail (source ^ ": " ^ e)
  | Ok sites ->
      (* Emptiness passes: a source with no untyped raise before its bound needs no marker. *)
      p_all
        (Printf.sprintf "%s: every untyped raise bound before %s carries its own invariant marker"
           name bound) sites ~f:(fun (site, ok) ->
          if not ok then
            eprintf
              "%s:%d: a bare %s bound before %s: raise a typed refusal with [%s], or mark it (* \
               invariant: why reaching it is a bug *)\n"
              source site.line site.what bound typed;
          ok);
      let structure = Read.structure_with_inlined_functors ~file:source content in
      pf "%s binds %s, the typed alternative, before %s" name typed bound
        (match (binding_line structure typed, binding_line structure bound) with
        | Some r, Some b -> r < b
        | _ -> false)

let () =
  let sources =
    match triples (List.tl_exn (Array.to_list Stdlib.Sys.argv)) with
    | Some (_ :: _ as sources) -> sources
    | Some [] | None ->
        eprintf "usage: schedule_refusal_scan (<source.ml> <bound> <typed refusal>)...\n";
        Stdlib.exit 2
  in
  List.iter control_cases ~f:(fun (label, content, expected) ->
      pf "control: %s leaves %d unmarked site(s)" label expected
        (match unmarked content with Ok sites -> List.length sites = expected | Error _ -> false));
  p "control: a source without the bound is refused"
    (Result.is_error (unmarked "let f () = invalid_arg \"x\"\n"));
  List.iter sources ~f:scan
