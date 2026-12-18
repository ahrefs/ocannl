(** Interfaces built to break the emitter derivation, rather than whatever the compiler libraries
    happen to export today (gh-ocannl-748).

    Every value here is a shape {!Emitter_frontier} has to answer for, and half of them are the NEAR
    MISSES: a document combinator, a sink that takes documents, a function of the same shape
    returning something else. Those decide the rule as much as the renderers do -- the frontier is
    matched by name behind any qualifier, so a rule that admits [combines_documents] admits every
    test calling something of that name.

    [emitter_frontier_cases] reads this library's own compiled interfaces and compares what it
    derives against what is declared here. *)

type ir
(** Stands for the code being rendered: a type this library defines, which is what tells a renderer
    from a combinator. *)

val renders_a_document : ir -> PPrint.document
(** The plain shape: given the code, hands back its text. *)

val renders_a_triple : name:string -> ir -> string list * PPrint.document * int
(** [C_syntax.compile_proc]'s shape: the document comes back inside a tuple. *)

val renders_through_an_option : ir -> PPrint.document option
(** [render_mma_fragment_scope]'s shape: through a type argument. *)

val writes_into_a_buffer : buf:Buffer.t -> ir -> unit
(** [Canonical_render.emit]'s shape: the text lands in the caller's buffer, and the label is what
    the scan taints. *)

type rendered = PPrint.document
(** A transparent alias of the document type. An interface records the path the declaration spells,
    not what it abbreviates, so a rule reading paths alone sees no document here. *)

type rendered_again = rendered
(** And an alias of the alias, since one abbreviation resolves nothing if the next does not. *)

type destination = Buffer.t
(** The same, for the buffer a serializer writes into. *)

type described = string
(** The control for all three: an alias that is not a document, so following abbreviations must not
    turn its function into a renderer. *)

val renders_through_an_alias : ir -> rendered
val renders_through_a_chain : ir -> rendered_again
val writes_into_an_aliased_buffer : buf:destination -> ir -> unit
val describes_through_an_alias : ir -> described

val writes_into_an_unlabelled_buffer : ir -> Buffer.t -> unit
(** A destination with no label, which a call site can only address by position. The position counts
    the arguments that carry no label, so an optional one the caller omits does not move it. *)

module type RENDERER = sig
  val renders_under_a_module_type : ir -> PPrint.document
  (** Declared in a named signature, and exported below under a module's own name -- which is the
      name a call site spells and an [open] would bring into scope. *)
end

module Named : RENDERER

(** A nested module type whose body references the outer signature of the same name: resolving
    [Inner]'s bare [RENDERER] by compiler identity reaches the outer [RENDERER] instead of looping
    unboundedly on [Box_nested.RENDERER]. *)
module Box_nested : sig
  module type RENDERER = sig
    module Inner : RENDERER
  end
end

(** A nested module-type alias carrying the same name as its outer target: resolving
    [Box.RENDERER]'s RHS by compiler identity rather than by name avoids self-capture and keeps
    origins for both {!Local} and sibling functors constrained by [Emitter_fixture_a.Box.RENDERER].
*)
module Box : sig
  module type RENDERER = RENDERER
end

module Local : Box.RENDERER

module type CROSS_MODULE_RENDERER = sig
  val renders_under_a_cross_module_type : ir -> PPrint.document
  (** Declared here and named through the wrapped library's alias from [Emitter_fixture_b]
      (gh-ocannl-2878): OCaml records [Mty_ident] as
      [Emitter_fixture.Emitter_fixture_a.CROSS_MODULE_RENDERER] while the frontier keys module types
      under [Emitter_fixture__Emitter_fixture_a.CROSS_MODULE_RENDERER]. *)

  val renders_aliased_under_a_cross_module_type : ir -> rendered
  (** Returns this module's transparent [rendered] alias, which [Emitter_fixture_b] shadows as [int]
      -- pinning that resolving [CROSS_MODULE_RENDERER] in [Emitter_fixture_b] keeps this module's
      defining scope for bare type names in its body ([C_syntax_config.mma_syntax]'s [mma_emission]
      shape, gh-ocannl-2878). *)
end

module type OUTER = sig
  module type NESTED = sig
    val renders_from_a_nested_module_type : ir -> PPrint.document
  end
end

module Outer : OUTER

module Uses_nested : Outer.NESTED
(** A module type that exists only once ANOTHER module has been resolved, and declared after the
    module whose resolution exposes it -- so an entry that finds nothing on the first pass must
    survive to the second. *)

module type SHADOWED_SELF = sig
  module type SHADOWED_SELF

  val renders_through_shadowing_alias : ir -> PPrint.document
end

module type SHADOWED_SELF_ALIAS = SHADOWED_SELF

module Uses_shadowed_alias : SHADOWED_SELF_ALIAS
(** A module-type alias whose target declares a nested module type of the same name: the alias's RHS
    must resolve in its enclosing lexical scope rather than inside the alias itself. *)

val combines_documents : int -> PPrint.document
(** [Doc_helpers.int]'s shape: a document out of a number. Given nothing of the library to render,
    so not on the frontier -- reported as a combinator instead of being dropped. *)

val joins_documents : PPrint.document -> PPrint.document -> PPrint.document
(** [(^^)]'s shape: documents in, document out, and no program anywhere. *)

val consumes_documents : ir -> (PPrint.document -> unit) option
(** [Utils.output_to_build_file]'s shape: it PRINTS documents its caller supplies. The document is
    in the result, but only as something the result accepts. *)

val describes_the_code : ir -> string
(** Given the code and hands back text that is not a document: not this scan's business, since
    nothing it can recognise pins it. *)
