open Base

let count = ref 0
let note_mutation () = Int.incr count
let serial () = !count

type kind = Counted | Fingerprinted

type 'a cell = {
  mutable value : 'a;
  kind : kind;
  name : string;
  id : 'a Stdlib.Type.Id.t;
  owner : layer;
}

and packed = Cell : 'a cell -> packed
and layer = { layer_name : string; mutable cells : packed list }

let layer layer_name = { layer_name; cells = [] }

(* The fingerprinted cells of every layer, for [fingerprint]. *)
let fingerprinted_cells : packed list ref = ref []

let make kind owner name value =
  let cell =
    { value; kind; name = owner.layer_name ^ "." ^ name; id = Stdlib.Type.Id.make (); owner }
  in
  owner.cells <- owner.cells @ [ Cell cell ];
  (match kind with
  | Fingerprinted -> fingerprinted_cells := !fingerprinted_cells @ [ Cell cell ]
  | Counted -> ());
  cell

let counted owner name value = make Counted owner name value
let fingerprinted owner name value = make Fingerprinted owner name value
let get cell = cell.value

let set cell value =
  (match cell.kind with Counted -> note_mutation () | Fingerprinted -> ());
  cell.value <- value

let set_at_boundary cell value = cell.value <- value

type entry = Entry : 'a cell * 'a -> entry
type fingerprint = { fp_serial : int; fp_values : entry list }

let entry (Cell cell) = Entry (cell, cell.value)
let fingerprint () = { fp_serial = !count; fp_values = List.map !fingerprinted_cells ~f:entry }
let unchanged (Entry (cell, value)) = phys_equal cell.value value
let mutated_since fp = fp.fp_serial <> !count || not (List.for_all fp.fp_values ~f:unchanged)

type snapshot = { of_layer : layer; values : entry list }

let capture owner = { of_layer = owner; values = List.map owner.cells ~f:entry }

let check_layer snapshot cell ~what =
  if not (phys_equal snapshot.of_layer cell.owner) then
    invalid_arg
      [%string "Session.%{what}: %{cell.name} is not a cell of %{snapshot.of_layer.layer_name}"]

let find (type a) snapshot (cell : a cell) : a =
  check_layer snapshot cell ~what:"find";
  match
    List.find_map snapshot.values ~f:(fun (Entry (c, v)) ->
        match Stdlib.Type.Id.provably_equal c.id cell.id with
        | Some Stdlib.Type.Equal -> Some (v : a)
        | None -> None)
  with
  | Some v -> v
  | None ->
      (* A snapshot captures every cell its layer had; a cell made after it was taken is not in
         it. *)
      invalid_arg [%string "Session.find: %{cell.name} was made after the snapshot"]

let replace snapshot cell value =
  check_layer snapshot cell ~what:"replace";
  let same (Entry (c, _)) = Stdlib.Type.Id.uid c.id = Stdlib.Type.Id.uid cell.id in
  if not (List.exists snapshot.values ~f:same) then
    invalid_arg [%string "Session.replace: %{cell.name} was made after the snapshot"];
  {
    snapshot with
    values = List.map snapshot.values ~f:(fun e -> if same e then Entry (cell, value) else e);
  }

let differences snapshot =
  List.filter_map snapshot.values ~f:(fun (Entry (cell, _) as e) ->
      if unchanged e then None else Some cell.name)

let restore snapshot = List.iter snapshot.values ~f:(fun (Entry (cell, v)) -> cell.value <- v)
