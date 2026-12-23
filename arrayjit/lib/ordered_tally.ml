open Base

let tally tbl ~first ~combine =
  let order = ref [] in
  let add key x =
    Hashtbl.update tbl key ~f:(function
      | Some total -> combine total x
      | None ->
          order := key :: !order;
          first x)
  in
  let totals ~f = List.rev_map !order ~f:(fun key -> f key (Hashtbl.find_exn tbl key)) in
  (add, totals)

let groups tbl =
  let add, totals = tally tbl ~first:(fun x -> [ x ]) ~combine:(fun xs x -> x :: xs) in
  (add, fun ~f -> totals ~f:(fun key xs -> f key (List.rev xs)))
