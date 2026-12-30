(** Test-only lookup and label/debug-name inspection over {!Ir.Tnode.t} (gh-ocannl-2846).

    Production code never reads a node's label or debug name back as a string: {!Ir.Tnode.Label.t}
    and {!Ir.Tnode.Debug_name.t} are abstract with no equality or string projection. Tests that
    locate a parameter or compiler-minted tile by the name a fixture gave it, or inspect a minted
    code name / diagnostic display name, go through this single owner, which reads through the
    public formatters and sexp encoding once. *)

val stable_name : Ir.Tnode.t -> string
(** Renders {!Ir.Tnode.pp_label_name} once (for diagnostic needles and display sorting). *)

val code_name : Ir.Tnode.t -> string option
(** Renders {!Ir.Tnode.t.field-code_name} once (for tests verifying emitted identifier names). *)

val raw_label : ?sep:string -> Ir.Tnode.t -> string
(** Renders {!Ir.Tnode.Label.pp} once (default [~sep:"_"]). *)

val namespace : Ir.Tnode.t -> string
(** Renders the node's {!Ir.Tnode.Namespace.t} once. *)

val in_namespace : Ir.Tnode.t -> string -> bool
(** Whether the node was created under the given namespace: how a test finds the nodes a pass minted
    (gh-ocannl-2665). *)

val find_by_name_exn : tnode:('a -> Ir.Tnode.t) -> 'a list -> string -> 'a
(** Finds the unique item whose node's stable name equals the given name; raises if absent or
    ambiguous. *)

val find_by_name_prefix_exn : tnode:('a -> Ir.Tnode.t) -> 'a list -> prefix:string -> 'a
(** Finds the unique item whose node's stable name starts with [prefix]; raises if absent or
    ambiguous. *)

val find_by_component_exn : tnode:('a -> Ir.Tnode.t) -> 'a list -> string -> 'a
(** Finds the unique item whose node's label contains the given component; raises if absent or
    ambiguous. *)

val has_name : Ir.Tnode.t -> string -> bool
val has_name_prefix : Ir.Tnode.t -> prefix:string -> bool
val has_name_suffix : Ir.Tnode.t -> suffix:string -> bool
val has_name_substring : Ir.Tnode.t -> substring:string -> bool
val same_name : Ir.Tnode.t -> Ir.Tnode.t -> bool
val has_raw_label : Ir.Tnode.t -> string -> bool
val has_component : Ir.Tnode.t -> string -> bool
val has_component_substring : Ir.Tnode.t -> substring:string -> bool
val has_head : Ir.Tnode.t -> string -> bool
val has_head_prefix : Ir.Tnode.t -> prefix:string -> bool
val has_prefixed_label : prefix:string -> of_:Ir.Tnode.t -> Ir.Tnode.t -> bool
val has_prefixed_label_in : prefix:string -> of_:Ir.Tnode.t list -> Ir.Tnode.t -> bool
val same_label : Ir.Tnode.t -> Ir.Tnode.t -> bool
