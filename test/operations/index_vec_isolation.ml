(* ahrefs/ocannl#2923 (row Y3): runtime copy-isolation, functional-update, custom-equality, and sexp
   wire-format parity tests for [Ir.Indexing.Index_vec]. *)

open Base
open Verdict.Claims
module Idx = Ir.Indexing
module Iv = Idx.Index_vec

let () =
  let s0 = Idx.get_symbol () in
  let s1 = Idx.get_symbol () in
  let aff = Idx.affine ~symbols:[ (2, s0); (3, s1) ] ~offset:5 in
  (* Copy-in isolation: mutating the source array after [of_array] must not affect the vector. *)
  let src = [| Idx.Iterator s0; Idx.Fixed_idx 7 |] in
  let v = Iv.of_array src in
  src.(0) <- Idx.Fixed_idx 99;
  p "of_array isolates the vector from later caller mutations"
    (Idx.equal_axis_index (Iv.get v 0) (Idx.Iterator s0)
    && Idx.equal_axis_index (Iv.get v 1) (Idx.Fixed_idx 7));
  (* Copy-out isolation: mutating the exported array from [to_array] must not affect the vector. *)
  let out = Iv.to_array v in
  out.(1) <- Idx.Fixed_idx 42;
  p "to_array isolates the vector from mutations of the returned array"
    (Idx.equal_axis_index (Iv.get v 1) (Idx.Fixed_idx 7));
  (* Functional single-axis update leaves the original vector intact and rejects out-of-bounds. *)
  let v2 = Iv.with_axis v 0 (Idx.Fixed_idx 3) in
  p "with_axis returns an updated copy without altering the original"
    (Idx.equal_axis_index (Iv.get v 0) (Idx.Iterator s0)
    && Idx.equal_axis_index (Iv.get v2 0) (Idx.Fixed_idx 3)
    && Idx.equal_axis_index (Iv.get v2 1) (Idx.Fixed_idx 7));
  let oob_raises idx =
    match Iv.with_axis v idx (Idx.Fixed_idx 0) with
    | _ -> false
    | exception Invalid_argument _ -> true
  in
  p "with_axis raises Invalid_argument on negative and past-end indices"
    (oob_raises (-1) && oob_raises 2);
  (* Custom elementwise equality (for alpha-renaming comparators). *)
  let va = Iv.of_list [ Idx.Iterator s0; Idx.Fixed_idx 1 ] in
  let vb = Iv.of_list [ Idx.Iterator s1; Idx.Fixed_idx 1 ] in
  let swap_eq a b =
    match (a, b) with
    | Idx.Iterator a, Idx.Iterator b -> Idx.equal_symbol a s0 && Idx.equal_symbol b s1
    | _ -> Idx.equal_axis_index a b
  in
  p "equal_by applies the caller's element predicate and requires matching lengths"
    ((not (Iv.equal va vb))
    && Iv.equal_by swap_eq va vb
    && not (Iv.equal_by (fun _ _ -> true) va Iv.empty));
  (* Sexp wire format matches [sexp_of_array sexp_of_axis_index] across every constructor. *)
  let cases =
    [
      ("empty", [||]);
      ("fixed and iterator", [| Idx.Fixed_idx 0; Idx.Iterator s0 |]);
      ("affine inline record", [| aff |]);
      ("sub_axis and concat", [| Idx.Sub_axis; Idx.Concat [ s0; s1 ] |]);
    ]
  in
  p_all "sexp_of_t matches array sexp wire format across all axis_index forms" cases
    ~f:(fun (_name, arr) ->
      Sexp.equal (Iv.sexp_of_t (Iv.of_array arr)) (Array.sexp_of_t Idx.sexp_of_axis_index arr));
  (* Zero-copy affine_injective agrees with the array entry point. *)
  let ranges s = if Idx.equal_symbol s s0 then 4 else 3 in
  let inj_arr = [| Idx.affine ~symbols:[ (3, s0); (1, s1) ] ~offset:0 |] in
  let non_inj_arr = [| Idx.affine ~symbols:[ (2, s0); (1, s1) ] ~offset:0 |] in
  p "Index_vec.affine_injective agrees with Indexing.affine_injective"
    (Bool.equal
       (Iv.affine_injective ~symbol_range:ranges (Iv.of_array inj_arr))
       (Idx.affine_injective ~symbol_range:ranges inj_arr)
    && Bool.equal
         (Iv.affine_injective ~symbol_range:ranges (Iv.of_array non_inj_arr))
         (Idx.affine_injective ~symbol_range:ranges non_inj_arr))
