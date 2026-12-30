open Base
module Tn = Ir.Tnode

let stable_name tn = Stdlib.Format.asprintf "%a" Tn.pp_label_name tn
let code_name tn = Option.map tn.Tn.code_name ~f:(Stdlib.Format.asprintf "%a" Tn.Debug_name.pp)
let raw_label ?(sep = "_") tn = Stdlib.Format.asprintf "%a" (Tn.Label.pp ~sep) tn.Tn.label
let namespace tn = Stdlib.Format.asprintf "%a" Tn.Namespace.pp tn.Tn.namespace
let in_namespace tn name = String.equal (namespace tn) name

let components tn =
  match Tn.Label.sexp_of_t tn.Tn.label with
  | Sexp.List atoms ->
      List.map atoms ~f:(function Sexp.Atom s -> s | _ -> failwith "Node_lookup: malformed label")
  | Sexp.Atom _ -> failwith "Node_lookup: malformed label"

let find_unique ~what ~matches =
  match matches with
  | [] -> None
  | [ x ] -> Some x
  | _ ->
      failwith (Printf.sprintf "Node_lookup: ambiguous %s (%d matches)" what (List.length matches))

let has_name tn name = String.equal (stable_name tn) name
let has_name_prefix tn ~prefix = String.is_prefix (stable_name tn) ~prefix
let has_name_suffix tn ~suffix = String.is_suffix (stable_name tn) ~suffix
let has_name_substring tn ~substring = String.is_substring (stable_name tn) ~substring
let same_name a b = String.equal (stable_name a) (stable_name b)

let find_by_name_exn ~tnode items name =
  let matches = List.filter items ~f:(fun x -> has_name (tnode x) name) in
  match find_unique ~what:(Printf.sprintf "name %S" name) ~matches with
  | Some x -> x
  | None -> failwith (Printf.sprintf "Node_lookup: no node with name %S" name)

let find_by_name_prefix_exn ~tnode items ~prefix =
  let matches = List.filter items ~f:(fun x -> has_name_prefix (tnode x) ~prefix) in
  match find_unique ~what:(Printf.sprintf "prefix %S" prefix) ~matches with
  | Some x -> x
  | None -> failwith (Printf.sprintf "Node_lookup: no node with name prefix %S" prefix)

let has_raw_label tn expected = String.equal (raw_label tn) expected
let has_component tn comp = List.mem (components tn) comp ~equal:String.equal

let find_by_component_exn ~tnode items comp =
  let matches = List.filter items ~f:(fun x -> has_component (tnode x) comp) in
  match find_unique ~what:(Printf.sprintf "component %S" comp) ~matches with
  | Some x -> x
  | None -> failwith (Printf.sprintf "Node_lookup: no node with component %S" comp)

let has_component_substring tn ~substring =
  List.exists (components tn) ~f:(fun l -> String.is_substring l ~substring)

let has_head tn head = match components tn with h :: _ -> String.equal h head | [] -> false

let has_head_prefix tn ~prefix =
  match components tn with h :: _ -> String.is_prefix h ~prefix | [] -> false

let has_prefixed_label ~prefix ~of_ tn =
  List.equal String.equal (components tn) (prefix :: components of_)

let has_prefixed_label_in ~prefix ~of_ tn =
  match components tn with
  | h :: rest when String.equal h prefix ->
      List.exists of_ ~f:(fun target -> List.equal String.equal (components target) rest)
  | _ -> false

let same_label a b = List.equal String.equal (components a) (components b)
