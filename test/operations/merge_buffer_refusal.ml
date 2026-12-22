(* A routine reads at most one merge buffer, and a routine that reads two is refused with a
   [User_error] before any optimization (ahrefs/ocannl#2666 row A2, audit finding LL-31). The
   refusal is user-reachable -- a [%cd] reading the [.merge] of two different nodes -- yet nothing
   ran it, and its message named a module that does not exist ([Low_evel]) and a function far from
   the one that raises. This pins that the refusal fires through [analyze_proc], the analysis every
   backend's [optimize] starts with, and that it names the function raising it, as the other
   refusals of [trace_node_facts] do. *)

open Base
open Ll_builders
open Verdict.Claims

let () =
  let mk = node_factory ~first_id:9100 ~dims:[| 4 |] () in
  let out = mk "mbr_out" and a = mk "mbr_a" and b = mk "mbr_b" in
  let i = sym () in
  let reading_merge_of srcs =
    loop_n i 4
      (set out
         [| iter i |]
         (List.fold srcs ~init:(c 0.) ~f:(fun acc src ->
              add acc (LL.Get_merge_buffer (src, Idx.Index_vec.singleton (iter i))))))
  in
  let refusal srcs =
    match LL.analyze_proc [] (reading_merge_of srcs) with
    | _ -> None
    | exception Utils.User_error msg -> Some msg
  in
  p "a routine reading one node's merge buffer is analyzed" (Option.is_none (refusal [ a; a ]));
  match refusal [ a; b ] with
  | None -> p "a routine reading two nodes' merge buffers is refused" false
  | Some msg ->
      p "a routine reading two nodes' merge buffers is refused" true;
      Stdio.eprintf "the refusal (not part of the golden): %s\n" msg;
      p "the refusal names the function raising it"
        (String.is_prefix msg ~prefix:"Low_level.trace_node_facts: ");
      p_all "the refusal names both nodes" [ a; b ] ~f:(fun tn ->
          String.is_substring msg
            ~substring:(Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name tn)))
