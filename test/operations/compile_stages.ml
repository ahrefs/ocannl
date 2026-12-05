(* gh-ocannl-852: a compile is three explicit stages -- [Context.lower], [Context.compile_lowered],
   [Context.link] -- and [Context.compile] is their composition. Pinned here on the selected
   backend:

   - the stages called one by one compute what the composition computes; - code is linked as often
   as wanted: each link is a routine of its own, on buffers of its own, and only the first can
   compile anything; - a lowering belongs to the compilation lineage it was lowered from; - the
   lineage's refusals are decided where a program enters: at [lower], and for a hand-built lowering
   carrying a program ([Context.lowering_as_written ~program]) at [compile_lowered].

   The routine is [persistent_state]'s carried accumulator, [acc <- acc / 2 + x]: its two runs from
   a seed are exact by construction, and tell a routine's own buffer from a sibling's. *)

open Base
open Ocannl.Operation.DSL_modules
open Verdict.Claims
module Asgns = Ir.Assignments
module Tn = Ir.Tnode

let dims = 4
let empty = Ir.Indexing.Empty

let input () =
  NTDSL.init ~l:"x" ~prec:Ir.Ops.single ~o:[ dims ]
    ~f:(function [| i |] -> Float.of_int (i + 1) | _ -> assert false)
    ()

let carry () =
  Tensor.unsafe_reinitialize ();
  let x = input () in
  Ocannl.Train.set_materialized x.Tensor.value;
  let comp = [%cd { acc } =: (!.0.5 *. acc) + x] in
  let acc =
    Set.find_exn comp.Asgns.embedded_nodes ~f:(fun tn ->
        match tn.Tn.label with "acc" :: _ -> true | _ -> false)
  in
  (comp, acc)

(* Two runs of acc <- acc / 2 + x from [scale * seed]: scale * seed / 4 + 3x / 2, in dyadic
   arithmetic over small integers. *)
let seed ~scale = Array.init dims ~f:(fun i -> scale *. 16. *. Float.of_int (i + 1))

let expected ~scale =
  Array.init dims ~f:(fun i ->
      (scale *. 4. *. Float.of_int (i + 1)) +. (1.5 *. Float.of_int (i + 1)))

let two_runs ~scale (ctx, routine) acc =
  let ctx = Context.set_values ctx acc (seed ~scale) in
  let ctx = Context.run ctx routine in
  Context.run ctx routine

let refused_as ~f thunk = match thunk () with _ -> false | exception exn -> f exn

let () =
  let comp, acc = carry () in
  let composed = Context.compile ~name:"cst_composed" (Context.auto ()) comp empty in
  p_all2 "the composition runs the carried accumulator"
    (Context.get_values (two_runs ~scale:1. composed acc) acc)
    (expected ~scale:1.) ~f:Float.equal;

  let comp, acc = carry () in
  let root = Context.auto () in
  let lowering = Context.lower ~name:"cst_staged" root comp empty in
  let code = Context.compile_lowered root lowering in
  let first = Context.link code in
  let compiles = Context.backend_compiles () in
  let second = Context.link code in
  p "a second link of the same code compiles nothing" (Context.backend_compiles () = compiles);
  p "and gives a routine of its own"
    ((snd first).Context.routine_id <> (snd second).Context.routine_id);
  let ctx1 = two_runs ~scale:1. first acc in
  let ctx2 = two_runs ~scale:2. second acc in
  p_all2 "the stages called one by one compute what the composition computes"
    (Context.get_values ctx1 acc) (expected ~scale:1.) ~f:Float.equal;
  p_all2 "the second link's routine ran on buffers of its own" (Context.get_values ctx2 acc)
    (expected ~scale:2.) ~f:Float.equal;
  p_all2 "and left the first link's as they were" (Context.get_values ctx1 acc) (expected ~scale:1.)
    ~f:Float.equal;

  let comp, _ = carry () in
  let lowering = Context.lower ~name:"cst_foreign" (Context.auto ()) comp empty in
  p "a lowering is compiled on the compilation lineage it was lowered from"
    (refused_as
       ~f:(function
         | Invalid_argument msg -> String.is_substring msg ~substring:"compilation lineage"
         | _ -> false)
       (fun () -> Context.compile_lowered (Context.auto ()) lowering));

  Tensor.unsafe_reinitialize ();
  let x = input () in
  let%op y = x + x in
  let forward = Ocannl.Train.forward y in
  let root = Context.auto () in
  let sibling = Context.lower ~name:"cst_fwd_sibling" root forward empty in
  let owner, _ = Context.compile ~name:"cst_fwd" root forward empty in
  let user_error = function Utils.User_error _ -> true | _ -> false in
  p "lower refuses a program whose fragment the lineage already owns"
    (refused_as ~f:user_error (fun () -> Context.lower ~name:"cst_fwd_again" owner forward empty));
  p "a hand-built lowering carrying that program is refused where it is compiled"
    (refused_as ~f:user_error (fun () ->
         Context.compile_lowered owner
           (Context.lowering_as_written ~name:"cst_fwd_as_written" ~program:forward
              (Context.lowered sibling))));
  p_all2 "the sibling lowering of it, made before the owner linked, still compiles and runs"
    (let ctx, routine = Context.link (Context.compile_lowered root sibling) in
     Context.get_values (Context.run ctx routine) y.Tensor.value)
    (Array.init dims ~f:(fun i -> 2. *. Float.of_int (i + 1)))
    ~f:Float.equal
