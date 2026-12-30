(** Planting schedule-cache entries by hand, and waiving the claims a cache operation rests on where
    the filesystem refused it.

    A test that needs an entry the tuner no longer writes (a corrupt or stale winner, a fissioned
    winner built from a chosen segmentation, a synthetic entry for a pure-filesystem exercise)
    builds it here rather than spelling out the {!Ir.Schedule_cache.entry} record, so a field added
    to the entry reaches every planted one through these defaults. Every entry built here records no
    final identity unless given one, and no default-pipeline measurement, tensorized best, default
    fingerprint, search trajectory or finals record. The measurements replay as "nothing is known";
    the identity does not ([Autotune.tune] refuses an entry that is
    {!Ir.Schedule_cache.unrecorded}), so an entry a replay is to accept is planted with its own
    ([Cache_plant_ctx.plant ~compiled]).

    The backend name is an explicit argument wherever a key or a codegen tag is derived (as
    {!Ir.Schedule_cache.codegen_tag} takes it), never read off the limits record. *)

open Base
module SC = Ir.Schedule_cache

(** [entry ~backend ~source_digest ()] is an entry of the current {!SC.entry_version} under the
    current numerics policy and timing objective, with an empty schedule, no segments, and zero
    times, each overridable. Its codegen tag defaults to ["synthetic"], which no {!SC.codegen_tag}
    spells: the codegen configuration is not derivable from [backend] alone, so [Autotune.tune]
    never replays such an entry. A test whose tune should replay one supplies the real tag, as
    {!plant} does. *)
let entry ?(numerics = SC.numerics_tag ()) ?(codegen = "synthetic")
    ?(objective = SC.objective_tag ()) ?(saved = []) ?segments ?(best_ms = 0.) ?(baseline_ms = 0.)
    ?mma_best_ms ?refusals ?(final_identity = SC.unrecorded) ~backend ~source_digest () : SC.entry =
  {
    version = SC.Version.number SC.entry_version;
    backend;
    numerics;
    codegen;
    objective;
    source_digest;
    saved;
    segments;
    final_identity;
    best_ms;
    baseline_ms;
    default_ms = None;
    mma_best_ms;
    best_spread = None;
    default_fingerprint = None;
    best_steps = None;
    budget_cut = false;
    finals = None;
    refusals;
  }

(** [key ~backend ~facts ~timing_identity ~limits ~capabilities canon] is the key [Autotune.tune]
    looks [canon]'s routine up under, from the compiling context's timing identity, limits and
    codegen capabilities; [None] without a concrete timing identity. *)
let key ~backend ~facts ~timing_identity ~limits ~capabilities canon =
  let regime = SC.resolve_regime ~facts ~limits ~capabilities ~backend () in
  SC.cache_key ~timing_identity ~regime canon

(** [plant ~cache_dir ~backend ~facts ~timing_identity ~limits ~capabilities canon] stores, under
    {!key}, an entry for [canon]'s routine self-described the way [Autotune.tune] describes one it
    stores (the codegen tag and timing objective of this process, [canon]'s digest), carrying
    [saved], [segments] and [final_identity]. Returns the store's cache I/O
    ({!SC.recording_cache_io}): what a claim resting on the planted entry is waived by
    ({!unless_refused}). Without a concrete timing identity the key is [None], nothing is stored,
    and the record is empty. *)
let plant ?saved ?segments ?best_ms ?baseline_ms ?refusals ?final_identity ~cache_dir ~backend
    ~facts ~timing_identity ~limits ~capabilities canon =
  let regime = SC.resolve_regime ~facts ~limits ~capabilities ~backend () in
  let stored =
    entry ?saved ?segments ?best_ms ?baseline_ms ?refusals ?final_identity
      ~backend:(SC.regime_backend regime) ~numerics:(SC.regime_numerics regime)
      ~codegen:(SC.regime_codegen regime) ~objective:(SC.regime_objective regime)
      ~source_digest:(SC.digest canon) ()
  in
  let (), io =
    SC.recording_cache_io (fun () ->
        SC.store ~dir:cache_dir ~key:(SC.cache_key ~timing_identity ~regime canon) stored)
  in
  io

(** {2 The cache-I/O refusal waiver}

    The cache absorbs a filesystem refusal by design (gh-ocannl-1040): a refused store or lookup
    leaves a claim about a store or a replay false for a reason none of its own predicates observes.
    Such a claim is waived, as an environment skip and never as a pass, where an operation it rests
    on was refused. A deterministic refusal (a rejected filename, a commit that always fails) would
    waive it on every run, so a test using the waiver also keeps one claim no refusal waives: not
    every store it attempted was refused ({!not_every_store_refused}). *)

(** Whether the filesystem refused the operation. *)
let refused (io : SC.cache_io) = Option.is_some io.refusal

(** The waiver's skip reason. *)
let refused_on = "refused cache I/O"

(** [refused_in ios label]: whether any of [ios] was refused, naming on stderr, for the claim
    [label] it waives, what refused and why. *)
let refused_in ios label =
  let refusals = List.filter ios ~f:refused in
  List.iter refusals ~f:(fun (io : SC.cache_io) ->
      Stdio.eprintf "%s (not part of the golden): cache I/O under %s refused: %s\n%!" label io.key
        (Option.value io.refusal ~default:""));
  not (List.is_empty refusals)

(** [unless_refused ios label b] claims [b] where none of [ios] was refused, and skips [label] as an
    environment skip ({!refused_on}) where one was. [?unless] is {!Verdict.gated}'s run-time hatch,
    judged where the gate is open. *)
let unless_refused ?unless ios label b =
  Verdict.gated ~aggregation:`Environment ?unless
    ~when_:(not (refused_in ios label))
    ~on:refused_on label b

(** {2 The claim no refusal waives}

    Over the stores a test attempted, per cache directory and per kind of entry (placement, under
    the ["placements-"] namespace, or schedule, every other key), not all were refused. Grouping
    keeps a refusal local to one leg -- one directory refused for its path or its ACL, or schedule
    entries refused while placement entries commit -- from hiding behind another's successes. A
    group with fewer than two attempts is outside the claim, so one transient refusal cannot fail
    it.

    The claim is gated, but never on the stores themselves (gh-ocannl-1115): a gate that closed when
    no store was attempted would turn a regression that stops attempting them into a skip. The
    caller states instead whether stores were bound to be attempted, from what the attempt rests on
    -- a timing identity to key them under, clean evidence to record -- and where they were, a run
    that judged no group fails the claim. *)

(** The kind of entry a cache operation is on, for the grouping above. *)
let store_kind (io : SC.cache_io) =
  if String.is_prefix io.key ~prefix:"placements-" then "placement" else "schedule"

(** [not_every_store_refused ~expected label ios]: the claim [label] that, of the stores among
    [ios], in each cache directory and kind with two or more attempts, not every one was refused --
    and that there is such a group. [expected] is whether the caller's run was bound to attempt two
    or more stores of a kind in one directory, derived from what the attempts rest on and never from
    [ios]; where it is [false] the claim is an environment skip. Each group's count goes to stderr.
*)
let not_every_store_refused ~expected label ios =
  let stores =
    List.filter ios ~f:(fun (io : SC.cache_io) ->
        match io.op with SC.Store -> true | SC.Lookup -> false)
  in
  let groups =
    List.sort_and_group stores ~compare:(fun (a : SC.cache_io) (b : SC.cache_io) ->
        match String.compare a.dir b.dir with
        | 0 -> String.compare (store_kind a) (store_kind b)
        | c -> c)
  in
  List.iter groups ~f:(fun group ->
      let io = List.hd_exn group in
      Stdio.eprintf "%s stores attempted in %s (not part of the golden): %d, %d refused\n%!"
        (store_kind io) io.dir (List.length group) (List.count group ~f:refused));
  let judged = List.filter groups ~f:(fun group -> List.length group >= 2) in
  Verdict.gated_all ~aggregation:`Environment ~when_:expected ~on:"no stores bound to be attempted"
    label judged ~f:(fun group -> List.exists group ~f:(Fn.non refused))

(** {2 The timing-identity gate}

    Without a concrete timing identity the cache key is [None]: nothing is stored or looked up, so a
    claim about a store or a replay is vacuous. Such a claim is skipped, as an environment skip on
    {!unkeyed_on}, where the identity of the context the store keys on -- the run's OWN context,
    never a reference context's -- is missing. The first such skip in a process says so on stderr.
*)

(** The identity gate's skip reason. *)
let unkeyed_on = "no-device-identity"

let announced_unkeyed = ref false

(** [unless_unkeyed ~identity label b] claims [b] where [identity] (whether the context the claim's
    cache operations key on has a concrete timing identity), and skips [label] as an environment
    skip ({!unkeyed_on}) where it is [false]. *)
let unless_unkeyed ?unless ~identity label b =
  if (not identity) && not !announced_unkeyed then (
    announced_unkeyed := true;
    Stdio.eprintf
      "timed-cache reuse unavailable (not part of the golden): concrete device identity missing\n%!");
  Verdict.gated ~aggregation:`Environment ?unless ~when_:identity ~on:unkeyed_on label b

(** [unless_unkeyed_or_refused ~identity ios label b] is {!unless_unkeyed} where [identity] is
    [false], and {!unless_refused} [ios] where it is [true]: a claim resting on the cache operations
    [ios] of a keyed run. *)
let unless_unkeyed_or_refused ?unless ~identity ios label b =
  if identity then unless_refused ?unless ios label b else unless_unkeyed ?unless ~identity label b

(** {2 Producers: the cache operations a claim rests on, across processes}

    A claim on a cache-backed result rests on the operations of whichever runs produced it: in a
    multi-process test, the stores of the child that recorded an entry and the lookups of the child
    that replayed it. A {!producer} carries one run's operations beside whether its context had a
    concrete timing identity, the two facts the waivers above read. A child reports its producer on
    stdout ({!print_producer}, one line per fact) and the parent reads it back
    ({!producer_of_output}), so the parent gates its claims on the children's own operations. *)

type producer = {
  keyed : bool;  (** Whether the run's context had a concrete timing identity. *)
  ios : SC.cache_io list;  (** The run's cache operations, in order. *)
}

let keyed_line = "cache-keyed="
let io_line = "cache-io="

(** [producer_lines p]: [p] as the lines {!print_producer} prints -- a [cache-keyed=] line, then a
    [cache-io=] line per operation: its op, directory, key and refusal, tab-separated. Each string
    field is [String.escaped], which leaves no tab or newline in it, so a record is one line and
    four fields whatever the directory or key holds; the refusal is typed, [none] or [some:] before
    the escaped text, so no refusal text reads as success. *)
let producer_lines { keyed; ios } =
  (keyed_line ^ Bool.to_string keyed)
  :: List.map ios ~f:(fun (io : SC.cache_io) ->
      String.concat ~sep:"\t"
        [
          (io_line ^ match io.op with SC.Store -> "store" | SC.Lookup -> "lookup");
          Stdlib.String.escaped io.dir;
          Stdlib.String.escaped io.key;
          Option.value_map io.refusal ~default:"none" ~f:(fun r ->
              "some:" ^ Stdlib.String.escaped r);
        ])

(** [print_producer p] reports [p] on stdout, as {!producer_lines}. *)
let print_producer p = List.iter (producer_lines p) ~f:Stdio.print_endline

(** [producer_of_output out]: the producer a child's stdout [out] reported with {!print_producer};
    other lines are the child's own. A [cache-keyed=] or [cache-io=] line that does not decode, or a
    second [cache-keyed=] line, raises [Failure] naming it: a record is refused, never dropped.
    Output without a [cache-keyed=] line reads as unkeyed, so the claims resting on a child that
    never reported skip; the caller's own claim that the child completed is what fails. *)
let producer_of_output out =
  let malformed line = failwith ("Cache_plant.producer_of_output: malformed record: " ^ line) in
  let unescaped line s =
    try Stdlib.Scanf.unescaped s
    with Stdlib.Scanf.Scan_failure _ | Failure _ | End_of_file -> malformed line
  in
  let lines = String.split_lines out in
  let keyed =
    match
      List.filter_map lines ~f:(fun line ->
          Option.map (String.chop_prefix line ~prefix:keyed_line) ~f:(function
            | "true" -> true
            | "false" -> false
            | _ -> malformed line))
    with
    | [] -> false
    | [ keyed ] -> keyed
    | _ :: _ :: _ -> failwith "Cache_plant.producer_of_output: more than one cache-keyed= line"
  in
  let ios =
    List.filter_map lines ~f:(fun line ->
        Option.map (String.chop_prefix line ~prefix:io_line) ~f:(fun record ->
            match String.split record ~on:'\t' with
            | [ op; dir; key; refusal ] ->
                {
                  SC.op =
                    (match op with
                    | "store" -> SC.Store
                    | "lookup" -> SC.Lookup
                    | _ -> malformed line);
                  dir = unescaped line dir;
                  key = unescaped line key;
                  refusal =
                    (match refusal with
                    | "none" -> None
                    | _ -> (
                        match String.chop_prefix refusal ~prefix:"some:" with
                        | Some r -> Some (unescaped line r)
                        | None -> malformed line));
                }
            | _ -> malformed line))
  in
  { keyed; ios }

(** [of_kind kind ios]: the operations among [ios] on entries of [kind] ({!store_kind}: [`Placement]
    under the ["placements-"] namespace, [`Schedule] every other key). *)
let of_kind kind ios =
  let name = match kind with `Placement -> "placement" | `Schedule -> "schedule" in
  List.filter ios ~f:(fun io -> String.equal (store_kind io) name)

(** [only kind p]: [p] with only its operations on entries of [kind] ({!of_kind}) -- for a claim
    that reads one kind of entry, which a refusal of the other kind does not waive. *)
let only kind p = { p with ios = of_kind kind p.ios }

(** A singleton writer falls below {!not_every_store_refused}'s minimum. Retry once only on an
    explicit refusal, so omitting the write cannot pass. Return the run whose store was judged for
    callers that verify it by reading the directory back. *)
let require_single_store ~dir ~kind ~producer ~retry ?(unreadable = fun _ -> false) label first =
  let writes run =
    List.filter (of_kind kind (producer run).ios) ~f:(fun io ->
        String.equal io.dir dir && match io.op with SC.Store -> true | SC.Lookup -> false)
  in
  let run = match writes first with [ io ] when refused io -> retry () | _ -> first in
  if not (producer run).keyed then
    Verdict.announce_skip ~aggregation:`Environment ~backend:unkeyed_on label
  else if unreadable run then
    Verdict.announce_skip ~aggregation:`Environment ~backend:"unreadable timing window" label
  else Verdict.claim label (match writes run with [ io ] -> not (refused io) | _ -> false);
  run

(** [rests_on producers label b] claims [b] under the waivers above, scoped to [producers]: skipped
    ({!unkeyed_on}) unless every producer was keyed, waived ({!refused_on}) where one of their
    operations was refused -- and only theirs. [?kind] keeps each producer's operations of that kind
    alone ({!only}). *)
let rests_on ?unless ?kind producers label b =
  let producers = match kind with Some k -> List.map producers ~f:(only k) | None -> producers in
  unless_unkeyed_or_refused ?unless
    ~identity:(List.for_all producers ~f:(fun p -> p.keyed))
    (List.concat_map producers ~f:(fun p -> p.ios))
    label b

(** {2 The stores a directory was bound to receive}

    {!not_every_store_refused}'s [expected] is derived from what the attempts rest on. Across
    producers, that is how many stores each keyed producer was bound to attempt in a directory: a
    {!val-store_ledger} accumulates both, producer by producer ({!charge}), and judges a directory
    where its keyed producers' bound stores come to two or more ({!judge_stores}). *)

type store_ledger = { mutable charged : SC.cache_io list; bound : (string, int) Hashtbl.t }

let store_ledger () = { charged = []; bound = Hashtbl.create (module String) }

(** [charge ledger ~dir ~bound p]: [p]'s operations join [ledger], and where [p] was keyed, the
    [bound] stores it was bound to attempt in [dir] count toward that directory's eligibility. *)
let charge ledger ~dir ~bound p =
  ledger.charged <- ledger.charged @ p.ios;
  if p.keyed then Hashtbl.update ledger.bound dir ~f:(fun n -> Option.value n ~default:0 + bound)

(** [bound_in ledger ~dir]: the stores [dir]'s keyed producers were bound to attempt. *)
let bound_in ledger ~dir = Option.value (Hashtbl.find ledger.bound dir) ~default:0

(** [charged_in ledger ~dir]: the operations charged to [ledger] in [dir]. *)
let charged_in ledger ~dir =
  List.filter ledger.charged ~f:(fun (io : SC.cache_io) -> String.equal io.dir dir)

(** [judge_stores ledger ~dir label]: {!not_every_store_refused} [label] over the charged stores in
    [dir], expected where [dir]'s keyed producers were bound to two or more. *)
let judge_stores ledger ~dir label =
  not_every_store_refused ~expected:(bound_in ledger ~dir >= 2) label (charged_in ledger ~dir)
