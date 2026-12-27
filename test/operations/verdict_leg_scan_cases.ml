(* Keep the interfaces self-contained for the typing harness. The ratchet applies its own production
   comparison to each one and owns the corresponding mutation-manifest entries. *)
let case ~interface = Test_scan.Verdict_callee.declared_leg_constructors interface

let wrapped =
  case
    ~interface:
      {ocaml|type leg
module Claims : sig
  val p : string -> bool -> unit
  val in_leg : leg:leg -> string -> (string -> unit) -> unit
end
include module type of Claims
val leg :
  when_:bool ->
  on:string ->
  unit ->
  leg
val sub_leg : leg -> when_:bool Lazy.t -> on:string -> leg|ocaml}

let added =
  case
    ~interface:
      {ocaml|type leg
val leg : when_:bool -> on:string -> unit -> leg
val sub_leg : leg -> when_:bool Lazy.t -> on:string -> leg
val extra_leg_fixture : when_:bool -> on:string -> unit -> leg|ocaml}

let removed =
  case ~interface:{ocaml|type leg
val sub_leg : leg -> when_:bool Lazy.t -> on:string -> leg|ocaml}

let compound =
  case
    ~interface:
      {ocaml|type leg
val leg : when_:bool -> on:string -> unit -> leg
val sub_leg : leg -> when_:bool Lazy.t -> on:string -> leg
val maybe_leg_fixture : when_:bool -> leg option|ocaml}

let aliased =
  case
    ~interface:
      {ocaml|type leg
val leg : when_:bool -> on:string -> unit -> leg
val sub_leg : leg -> when_:bool Lazy.t -> on:string -> leg
val aliased_leg_fixture : ?parent:(leg as 'a) -> unit -> 'a|ocaml}

let type_alias =
  case
    ~interface:
      {ocaml|type leg
val leg : when_:bool -> on:string -> unit -> leg
val sub_leg : leg -> when_:bool Lazy.t -> on:string -> leg
type leg_alias_fixture = leg|ocaml}

let concrete =
  case
    ~interface:
      {ocaml|type leg = unit
val leg : when_:bool -> on:string -> unit -> leg
val sub_leg : leg -> when_:bool Lazy.t -> on:string -> leg|ocaml}

let unreadable_include =
  case
    ~interface:
      {ocaml|type leg
val leg : when_:bool -> on:string -> unit -> leg
val sub_leg : leg -> when_:bool Lazy.t -> on:string -> leg
include sig val hidden : leg end|ocaml}
