(** The reading behind [test/operations/label_dispatch_scan] (gh-ocannl-1783, narrowed by
    gh-ocannl-2846): the compiler under [arrayjit/lib/] reads a tensor node's namespace or debug
    name, and a backend's name, only to show them or at a site that says why the read decides
    nothing.

    A node's [label] is now an abstract {!Ir.Tnode.Label.t} (gh-ocannl-2846), so matching on a
    node's label or calling a string projection on it fails at compile time (pinned by
    [shape_private_compile_control]). A node's [namespace], its [debug_name] (until Y4c-2 seals it),
    and a backend's name remain comparable strings, so this scan keeps enforcing the anti-dispatch
    rule on them: [Online_softmax.fold_tile_role] (gh-ocannl-1722), [Schedule.is_fragment] via
    [debug_name] (gh-ocannl-1721), and backend-kind tests by substrings of the backend name
    (gh-ocannl-1723). Each fix replaced the spelling with a membership the compiler fills, keyed by
    the node's uid, or with the [Backend_intf] capability facts a backend states.

    The walker is {!Debug_name_scan}'s, read fail-closed: a reference is refused unless it sits in
    an accepted position, so a decision form nobody listed is refused rather than missed. This
    module states the rule's references and its extra accepted positions; the walker's own forms
    (the printed, claim-label, needle, transparent and alias positions, the trust in sink names) are
    in that module's header.

    {1 What it reads}

    Every [.ml] under [arrayjit/lib/], parsed by ppxlib, a [[%string]]'s interpolations included.

    - {b References}: an application of [debug_name] (under any module path; a bare one a parameter
      or a pattern binds is the parameter's value, not the function); [namespace] spelled qualified
      ([Tn.namespace], [Tnode.namespace]), or bare where no binding of the source is in scope (an
      [open] brought it in) -- a bare local [namespace] is not read; a read of a record field named
      [namespace] under any type path ([tn.Tn.namespace], [r.namespace]) -- fields of other records
      are read too, the loud direction; and any identifier named [backend_name]
      ([Context.backend_name ctx], [Backends.backend_name b], a parameter or a pattern variable
      named so), read unapplied as the value itself.
    - {b Accepted}: the {!Debug_name_scan} positions (printed or raised, a claim label, a
      [~substring] needle, an alias's body), and:

    + {e composed into a message}: an operand of [^] or [sprintf], or a [[%string]] interpolation:
      the text it is composed into is a message, and the spelling no longer stands alone in it;
    + {e a log payload}: anywhere inside a [[%log...]] extension (ppx_minidebug), which is evaluated
      only to be shown;
    + {e raised}: the payload of a [User_error] constructor (under any path);
    + {e forwarded}: a [~backend_name] labelled argument of any call, whose callee binds the
      parameter under the same name and is judged there;
    + {e marked}: the reference carries [[\@message_only "<reason>"]] (a message by a road the
      walker does not follow, such as a local formatter) or [[\@label_read "<reason>"]] (a read that
      decides nothing a forged name could steer: [Tnode]'s own identity, the user's choice of a
      backend by name, an identity key compared for equality), each with a reason of at least two
      words.

    - {b Refused}: every other reference -- in a [match] or an [if], an argument of [String.equal],
      [String.is_prefix], [=] or any other function, bound by a [let], put in a tuple or a record; a
      reference field destructured in a pattern; a [~backend_name] parameter bound to another name.

    {1 What it deliberately does not read}

    - [Ir.Tnode.Label.t] reads and composition: held by the abstract type itself
      ([shape_private_compile_control]); residual escapes past the type are [Stdlib.(=)], capturing
      [Label.pp] / [pp_label_name] into a string via [Format.asprintf], and inspecting
      [Label.sexp_of_t].
    - A decision on composed text ([String.equal ("x" ^ Tn.debug_name tn) "xfragment"]): composition
      is read as display, and a dispatch spelled that way is beyond what this scan guards against.
    - Flow past the positions: a string a [let] binds from an accepted position, and a message built
      and then compared, are not followed. The rule is that a display or backend name reaches
      display or a marked site, not a data-flow proof.
    - A bare [namespace] a [let] of the source binds: inside [tnode.ml] the node's fields are read
      as fields, which this scan reads.
    - Backend names under other spellings: a backend module's [name], [Device.name], a string a
      [let] binds from [Context.backend_name] under another name (the [let] itself is refused), a
      callee that renames a [~backend_name] parameter is refused at the callee.
    - The [code_name] field (the renderer's minted name, deferred to Y4c-2). *)

let rule =
  {
    Debug_name_scan.references = [ "debug_name"; "backend_name" ];
    parameter_references = [ "backend_name" ];
    qualified_references = [ "namespace" ];
    values = [ "backend_name" ];
    fields = [ "namespace" ];
    rule_markers =
      [
        {
          attr = "message_only";
          position = Debug_name_scan.message_only;
          says = "which message the name reaches";
        };
        {
          attr = "label_read";
          position = Debug_name_scan.label_read;
          says = "why the read decides nothing a forged tensor or backend name could steer";
        };
      ];
    raised = [ "User_error" ];
    copy_slots = false;
    composed_is_display = true;
    log_regions = true;
    remedy =
      "a namespace, debug name or backend name is a display spelling a user's tensor or a backend \
       can forge (gh-ocannl-1783), so decide by uid membership or by the Backend_intf capability \
       facts; the accepted forms are in test/support/label_dispatch_scan.ml";
    node_argument = "the argument of a display-name reference";
    unparsed_mention = "a namespace, debug-name or backend-name reference";
    marker_targets =
      "a display-name or namespace reference: an application of debug_name, a namespace field \
       read, a backend name";
  }

let positions = Debug_name_scan.positions_of rule
let scan ~file source = Debug_name_scan.scan ~rule ~file source
