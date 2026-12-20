(* gh-ocannl-2984. Direct oracle for two ground results facing one pinned operand. Generate every
   result split, even though expansion ignores both of them. The actual marker returned for the
   pinned row matters for replay. *)

open Base
open Ocannl
open Verdict.Claims

type axis = Exact of int | Top

let axis_eq a b = match (a, b) with Exact i, Exact j -> i = j | Top, Top -> true | _ -> false

let fits (a, b) (l, r) =
  let result = a @ b in
  let gap = List.length result - List.length l - List.length r in
  gap >= 0
  && List.for_all2_exn result
       (l @ List.init gap ~f:(fun _ -> Top) @ r)
       ~f:(fun x y -> axis_eq x y || axis_eq y Top)

let rows alphabet max_rank =
  let rec words = function
    | 0 -> [ [] ]
    | n ->
        List.concat_map
          (words (n - 1))
          ~f:(fun tail -> List.map alphabet ~f:(fun axis -> axis :: tail))
  in
  List.concat_map
    (List.range 0 (max_rank + 1))
    ~f:(fun n ->
      List.concat_map (words n) ~f:(fun axes -> List.init (n + 1) ~f:(List.split_n axes)))

let check a b (l, r) =
  let v = Row.get_row_for_var Row.empty_provenance (Row.get_row_var ()) in
  let dims =
    List.map ~f:(function Exact d -> Row.get_default_dim ~d () | Top -> Row.get_bcast_dim ~d:1 ())
  in
  let row (left, right) =
    { v with bcast = Broadcastable; beg_dims = dims left; dims = dims right }
  in
  let cap x = Row.Row_ineq { res = row x; opnd = v; origin = [] } in
  let pin = Row.Row_eq { r1 = v; r2 = row (l, r); origin = [] } in
  let axis = function
    | Row.Dim { d = 1; basis; _ } when String.equal basis Row.bcast_if_1 -> Top
    | Row.Dim { d; basis; _ } when String.equal basis Row.default_basis -> Exact d
    | _ -> failwith "unexpected axis in ground pin"
  in
  match Row.solve_inequalities ~stage:Stage1 [ cap a; cap b; pin ] Row.empty_env with
  | exception Row.Shape_error _ -> `Rejected
  | [], env -> (
      let answer = Row.subst_row env v in
      let actual = (List.map answer.beg_dims ~f:axis, List.map answer.dims ~f:axis) in
      match answer.bcast with
      | Broadcastable
        when List.equal axis_eq (l @ r) (fst actual @ snd actual) && fits a actual && fits b actual
        ->
          `Valid
      | _ -> `Invalid)
  | _ -> `Pending

let show (l, r) =
  let axes xs =
    String.concat ~sep:"," (List.map xs ~f:(function Top -> "*" | Exact d -> Int.to_string d))
  in
  "[" ^ axes l ^ "|" ^ axes r ^ "]"

let () =
  let valid = ref 0 and rejected = ref 0 and invalid = ref 0 and lost = ref 0 and pending = ref 0 in
  let sweep results pins =
    List.iter results ~f:(fun a ->
        List.iter results ~f:(fun b ->
            List.iter pins ~f:(fun u ->
                let count category label =
                  if !category = 0 then
                    Stdlib.Printf.eprintf "first %s: %s, %s, pin %s\n%!" label (show a) (show b)
                      (show u);
                  Int.incr category
                in
                match check a b u with
                | `Valid -> Int.incr valid
                | `Invalid -> count invalid "invalid binding"
                | `Pending -> count pending "unfinished store"
                | `Rejected when fits a u && fits b u -> count lost "lost witness"
                | `Rejected -> Int.incr rejected)))
  in
  sweep (rows [ Exact 2; Exact 3 ] 3) (rows [ Exact 2; Exact 3; Top ] 2);
  let units = rows [ Exact 1; Exact 2; Top ] 2 in
  sweep units units;
  Stdlib.Printf.eprintf
    "(not part of the golden) valid=%d rejected=%d invalid=%d lost=%d pending=%d\n%!" !valid
    !rejected !invalid !lost !pending;
  p "the generated cases include successful and failed solves" (!valid > 0 && !rejected > 0);
  p "all returned bindings satisfy the flat pin and both original results" (!invalid = 0);
  p "every supplied placement satisfying both comparisons survives" (!lost = 0);
  p "ground pins leave no pending comparisons" (!pending = 0)
