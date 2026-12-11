open Base

let encode ~tag fields =
  String.concat ~sep:" " (tag :: List.map fields ~f:(fun (k, v) -> k ^ "=" ^ v))

type decoded = {
  owner : string;  (** The decoding function, named in every refusal. *)
  encoded : string;  (** The whole encoding, quoted in every refusal. *)
  fields : string list;
}

let fail d what = failwith (d.owner ^ ": " ^ what ^ " in the saved state: " ^ d.encoded)

let decode ~owner ~tag encoded =
  match String.split encoded ~on:' ' with
  | t :: fields when String.equal t tag -> { owner; encoded; fields }
  | _ -> fail { owner; encoded; fields = [] } ("not a " ^ tag ^ " encoding")

let field d key =
  match List.filter_map d.fields ~f:(fun f -> String.chop_prefix f ~prefix:(key ^ "=")) with
  | [ v ] -> v
  | _ -> fail d ("missing or repeated " ^ key)

let parsed_field of_string d key =
  match of_string (field d key) with Some v -> v | None -> fail d ("malformed " ^ key)

let int_field = parsed_field Int.of_string_opt
let float_field = parsed_field Float.of_string_opt
