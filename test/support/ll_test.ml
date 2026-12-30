(** Hand-built {!Ir.Low_level} test harness: builders, exhaustive traversals, and the executed-leg
    machinery, shared by the tests that construct IR the [Assignments] pipeline never emits
    (gh-ocannl-600).

    Why hand-built IR at all: high-level lowering gives each assignment its own loop nest, so shapes
    like two tensors sharing one for-loop, a [Get] of a diagonal at two distinct call-site symbols,
    or sibling [Local_scope]s reading a node a later statement overwrites are unreachable through
    [Assignments] — yet they are exactly the shapes the virtualizer's guards exist for. Such a case
    is built as an {!Ir.Low_level.t}, run through {!optimize} (the same
    [analyze_proc]/[specialize_proc] pipeline the backends use), asserted on structurally, and then
    EXECUTED as written, through [Context.lowering_as_written] (gh-ocannl-562) — because
    virtualization rewrites what value a cell holds, which no structural pin can reach.

    Five doctrines are built into the helpers here, each learned from a leg that passed for the
    wrong reason:

    - The oracle must DISCRIMINATE. A producer value has to vary with every symbol of its iteration
      and stay off the init value, or a too-wide range guard replays an identical assignment, a
      wrong substitution stays invisible along the axis whose symbol the value omits, and a dropped
      first iteration hides in the zero-init. Hence {!tick} / {!tag} / {!ramp} rather than
      constants, and {!drift} where what has to discriminate is numeric (a narrow storage precision
      the running sums must leave behind) rather than which iteration wrote the cell.
    - Cells no writer covers must carry a {!sentinel}, so "wrote the wrong cells" fails the value
      check instead of reading whatever the buffer happened to hold.
    - Each {!Verdict.val-p} asserts a claim that must be able to fail. A false claim exits nonzero,
      so a regression cannot be [dune promote]d into the golden (gh-ocannl-601). Phrase each claim
      so [true] passes.
    - A run must not start from zero. A fresh device buffer is already zero, so a dropped zero
      computes the same values from it; {!run_linked} prefills every node the routine writes before
      reading unless the test seeds it or opts it out (gh-ocannl-1774).
    - For stored readback, pass {!stored} to the producer: [known_non_virtual] does NOT mean "has a
      context buffer" — a node written and read within one routine and never observed is placed
      [Local], routine-scoped scratch, and host access to it raises (gh-ocannl-599).

    A test-support helper added here joins [ll_test_ratchet.expected]'s outside-the-IR-surface list
    and adopts nothing, so keep internal helpers local to each test.

    This library links [ocannl], which is why it lives beside {!Test_utils} rather than inside it:
    [test_utils] deliberately depends on [arrayjit.ir] alone, for tests that link no more than that.
*)

open Base
include Ll_builders

(** Propose routine-local scratch or forbid virtualization for this computation only. The proposals
    stay revisable until sealing, including during fission. *)
let with_scratch_proposals ?(locals = []) ?(never_virtual = []) comp =
  let seeds mode nodes = List.map nodes ~f:(fun tn -> (tn, mode, Ir.Tnode.Site "99:test-setup")) in
  Assignments.For_tests.with_seed_proposals
    (seeds `Local locals @ seeds `Never_virtual never_virtual)
    comp

(** {1 Discriminating producer values}

    A producer that writes a constant makes an executed leg blind to WHICH iteration supplied a cell
    — and that is precisely what the guards under test decide. These three write values that
    identify the iteration and stay clear of the zero-init. *)

(** [tick s] is [1 + s]: identifies a one-symbol producer's iteration, and the [1 +] keeps even the
    [s = 0] write distinct from the zero-init, so a dropped first iteration is visible. *)
let tick s = add (c 1.) (embed s)

(** [tag outer inner] is [1 + 10*outer + inner]: identifies both symbols of a two-symbol producer,
    so a substitution wrong on either axis shows up. *)
let tag outer inner = add (c 1.) (add (mul (c 10.) (embed outer)) (embed inner))

(** [ramp base s] is [base + s]: a per-cell value for a sibling provider, distinguished from other
    providers by [base]. [Embed_index] is not an array access, so this does not make the provider
    [is_complex]. *)
let ramp base s = add (c base) (embed s)

(** {1 Discriminating storage values}

    The counterpart of {!tick} / {!tag} / {!ramp} for tests that seed real tensor nodes rather than
    build producers: host-side [~f] initializers for [NTDSL.init], indexed by the cell's
    multi-index.

    Narrow-storage accumulator tests (gh-ocannl-639) need a sharper property than "varies with every
    symbol": the cells must be EXACT in the storage precision while their running sums are not, or
    the leg passes for the wrong reason. A zero-mean operand random-walks small enough that every
    bf16 partial sum stays bf16-exact, so per-step narrowing is invisible and a schedule-dependent
    accumulator width reads as parity — the zero-mean trap that
    docs/agent-notes/backend-precision-and-simd.md's gh-ocannl-639 entry records (trap 2), found the
    hard way by this test's first draft. Hence a cycle whose cells are exact and whose running sums
    DRIFT out of the storage format's exactness range.

    Both halves of that are arithmetic, not rules of thumb, and {!cycle} states each as a condition
    a caller has to check rather than assume. *)

(** [flat ~dims idcs] is the row-major flat index of [idcs] in a [dims]-shaped array. The leading
    dimension does not enter, so [dims.(0)] may be any extent the caller finds convenient. *)
let flat ~dims idcs =
  Array.foldi idcs ~init:0 ~f:(fun ax acc i -> if ax = 0 then i else (acc * dims.(ax)) + i)

(** [unflat ~dims i] inverts {!flat}: the multi-index whose row-major offset is [i]. Like {!flat} it
    never reads [dims.(0)], so the leading index absorbs whatever the trailing extents leave. *)
let unflat ~dims i =
  let idcs = Array.create ~len:(Array.length dims) 0 and rest = ref i in
  for ax = Array.length dims - 1 downto 1 do
    idcs.(ax) <- !rest % dims.(ax);
    rest := !rest / dims.(ax)
  done;
  if Array.length dims > 0 then idcs.(0) <- !rest;
  idcs

(** [place_residues ?radix ~dims ~modulus ()] is the weight each axis's index carries in {!cycle}'s
    key, outermost first, reduced mod [modulus]: the row-major strides by default (so the key is
    {!flat}), and with [~radix:h] the powers [h^(n-1-ax)] — the multi-index read as a base-[h]
    numeral whatever the extents are. Reduced at every step rather than materialized, so a large
    radix or a high rank cannot overflow a power onto a false multiple of [modulus].

    That reduction is overflow-free only while a product of two residues fits an [int], so [modulus]
    is bounded by {!max_modulus}, and this raises above it. The bound costs nothing real: [modulus]
    is the number of distinct cell values, and a test operand wants a handful of them, exact in the
    storage precision — 2^30 is past even f32's exact-integer range. *)
let max_modulus = 1 lsl 30

let place_residues ?radix ~dims ~modulus () =
  if modulus < 1 || modulus > max_modulus then
    invalid_arg
      (Printf.sprintf "Ll_test.cycle: modulus %d is outside [1, 2^30] (Ll_test.max_modulus)" modulus);
  let n = Array.length dims in
  let w = Array.create ~len:n (1 % modulus) in
  for ax = n - 2 downto 0 do
    w.(ax) <- w.(ax + 1) * (Option.value radix ~default:dims.(ax + 1) % modulus) % modulus
  done;
  w

(** [blind_axis ?radix ~dims ~modulus ()] is the outermost axis whose index {!cycle} would ignore,
    if any: stepping along axis [ax] moves the key by the axis's place value, so the cycle is
    constant along [ax] exactly when [modulus] divides it ({!place_residues}). Without [~radix] the
    place values are the row-major strides, which the site's [dims] fix; with [~radix:h] coprime to
    [modulus] no place value is a multiple of it, whatever [dims] is. *)
let blind_axis ?radix ~dims ~modulus () =
  Array.find_mapi (place_residues ?radix ~dims ~modulus ()) ~f:(fun ax r ->
      if r = 0 then Some ax else None)

(** [uncovered_residues ~radix ~dims ~modulus] is how the residues the base-[radix] key reaches over
    [dims] differ from those the row-major key reaches, as [(reached, wanted)], or [None] when they
    agree. The row-major key sweeps [0 .. N - 1] for [N] the product of [dims] (so [dims.(0)] counts
    here), reaching [{0 .. min N modulus - 1}]; a radix reaches the sums of each axis's place
    residue times its index, which is a different set whenever some axis is too short to sweep its
    residues — [~radix:5] over [[|2; 2; 3|]] under modulus 6 reaches [{0, 1, 2, 3, 5}], dropping 4.
    Computed over sets bounded by [min N modulus], never by enumerating the cells. *)
let uncovered_residues ~radix ~dims ~modulus =
  let w = place_residues ~radix ~dims ~modulus () in
  let reached =
    Array.foldi dims
      ~init:(Set.singleton (module Int) 0)
      ~f:(fun ax reach extent ->
        let steps = List.init (Int.min extent modulus) ~f:(fun j -> j * w.(ax) % modulus) in
        Set.fold reach
          ~init:(Set.empty (module Int))
          ~f:(fun acc r ->
            List.fold steps ~init:acc ~f:(fun acc st -> Set.add acc ((r + st) % modulus))))
  in
  let n_wanted = Array.fold dims ~init:1 ~f:(fun acc d -> Int.min modulus (acc * d)) in
  let wanted = Set.of_list (module Int) (List.init n_wanted ~f:Fn.id) in
  if Set.equal reached wanted then None else Some (reached, wanted)

(* The last [(radix, dims, modulus)] whose coverage {!cycle_flat} verified: a caller mints an
   operand one cell at a time with the same arguments, so one entry makes the check once per
   operand. *)
let coverage_verified : (int * int array * int) option ref = ref None

(** [cycle ?radix ~dims ~modulus ~offset ~stride idcs] is
    [(key idcs mod modulus + offset) * stride]: the values [k * stride] for [k] cycling through
    [offset .. offset + modulus - 1]. The [key] is {!flat} by default — the row-major offset, so the
    period is [modulus] along the flat index and the arithmetic is byte-identical to the
    hand-written idiom a site converts from — and with [~radix:h] it is the multi-index read in base
    [h] ({!place_residues}).

    The two knobs are independent on purpose (ahrefs/ocannl#1024). [~modulus] (with [~offset] and
    [~stride]) chooses the VALUE SET: how many distinct cells there are, and the range an exactness
    argument like {!drift}'s rests on. Whether every index moves the value is a third property, and
    without [~radix] it is not the caller's to choose: the site's [dims] fix the row-major strides,
    and the only way off a blind axis would be a different modulus — a different value set, and at a
    site whose values are load-bearing a numeric re-derivation. [~radix] is the lever that moves
    blindness alone: any [h] coprime to [modulus] makes every place value coprime to it, so no axis
    can cancel and [~modulus] keeps whatever set the site needs. Coprime to the modulus, NOT to the
    dims: [~radix:5] against [~modulus:5] is blind at any extent. And avoid [h = 1 (mod modulus)] on
    a square operand, where the value depends on the index SUM and the operand equals its own
    transpose, which hides a transposition bug as thoroughly as a blind axis hides a row
    substitution.

    Coprimality stops blindness but does not by itself keep the value SET: an axis too short to
    sweep its residues can leave one unreached ({!uncovered_residues}), so under [~radix] this also
    raises unless the radix key reaches exactly the residues the row-major key reaches over the same
    [dims]. What a radix does NOT keep is the ORDER of the values, hence how many of each land in a
    given row or reduction and where a running sum crosses a threshold: a site whose argument rests
    on the partial sums, as {!drift}'s does, re-exhibits it for the new arrangement (as
    [test/operations/discriminating_values] does for [drift]) rather than inheriting it.

    Reusing it means checking two conditions, neither of which the obvious phrasings imply:

    - {b It must vary with every index.} Coprimality with the reduction EXTENT is not the condition
      — [dims = [|2; 4; 3|]] with [modulus = 3] has row-major strides [12; 3; 1], so despite 3 and 4
      being coprime the value depends on the innermost index alone and a wrong substitution on
      either other axis stays invisible. The condition is on the place values: none may be a
      multiple of [modulus] ({!blind_axis}, which this function raises on). Without [~radix] a
      [modulus] coprime to every [dims.(1 ..)] satisfies it, since the strides are their products; a
      [~radix] coprime to [modulus] satisfies it at any [dims].
    - {b The partial sums must actually leave exactness.} Count in units of [stride], which makes
      every cell and every partial sum an integer [k]: with [stride] a negative power of two, a
      format with [p] significand bits holds [k * stride] exactly for every [|k| <= 2^p], and above
      that only for the [k] whose trailing zeros make up the difference. So cells are exact when the
      whole range [offset .. offset + modulus - 1] fits within [2^p], and a reduction of [n] terms
      leaves exactness only once its running [k] clears [2^p] (and lands off the sparser multiples
      still representable above it) — a statement about the extent, not just about the mean being
      nonzero. A test relying on inexact partials has to EXHIBIT that crossing rather than infer it;
      [test/operations/discriminating_values] does so for {!drift}, and a nonzero mean over too few
      terms is the zero-mean trap wearing a different hat. *)

(** [cycle_flat ?radix ~dims ~modulus ~offset ~stride i] is {!cycle} over an already-FLATTENED
    offset — the form an [Array.init (rows * cols) ~f:…] operand is written in, which is most of
    them. With [~radix] the offset is first unflattened against [dims] ({!unflat}), so the two forms
    agree on every in-range index.

    The flat spelling is where this goes wrong in the field (gh-ocannl-640), and it goes wrong
    invisibly: [Array.init (m * k) ~f:(fun i -> Float.of_int (i % 13) *. 0.25)] LOOKS like it varies
    with both indices, and stops doing so at exactly the sizes where the modulus divides the row
    stride — the value collapses to [col mod p] and every row becomes identical. An operand constant
    along a row makes a whole class of bugs invisible: a transform that substitutes or repeats the
    wrong row, panel or K-block computes the correct output, so no whole-output check, checksum
    included, can see it. It was found four times across three review rounds of one PR.

    Passing the real [~dims] is what buys the guard, and the guard is the reason to convert a site:
    without [~radix] the arithmetic is identical to the idiom it replaces, so no golden moves, and
    the day someone widens a size onto a multiple of the modulus the run raises instead of quietly
    passing — and the fix is a [~radix], which keeps the site's values, not a new modulus.

    What this does NOT give is aperiodicity. The values repeat with period [modulus] in the flat
    offset, so a shift by [modulus] is a symmetry, and where the BLOCKING factors are searchable a
    packed panel can repeat under [k -> k + p] and hide a panel-substitution bug just as thoroughly.
    That needs a mixer with no shift symmetry at any lag; [bin/narrow_gebp_bench.ml]'s [mix] is the
    worked recipe, measured over lags 1..256 and over every block width from 1 to 64. *)
let cycle_flat ?radix ~dims ~modulus ~offset ~stride i =
  (match blind_axis ?radix ~dims ~modulus () with
  | Some ax ->
      let dims_s = Sexp.to_string (Array.sexp_of_t Int.sexp_of_t dims) in
      raise
        (Invalid_argument
           (match radix with
           | None ->
               Printf.sprintf
                 "Ll_test.cycle: modulus %d is blind to axis %d of %s (row-major stride %d is a \
                  multiple of it), so the value would not vary with that index; pass a ~radix \
                  coprime to the modulus to keep its value set"
                 modulus ax dims_s
                 (Array.fold (Array.subo dims ~pos:(ax + 1)) ~init:1 ~f:( * ))
           | Some h ->
               Printf.sprintf
                 "Ll_test.cycle: radix %d is blind to axis %d of %s under modulus %d (%d^%d is a \
                  multiple of it), so the value would not vary with that index; pick a radix \
                  coprime to the modulus"
                 h ax dims_s modulus h
                 (Array.length dims - 1 - ax)))
  | None -> ());
  (match radix with
  | Some h
    when not
           (match !coverage_verified with
           | Some (h', dims', modulus') ->
               h = h' && modulus = modulus' && Array.equal Int.equal dims dims'
           | None -> false) ->
      (match uncovered_residues ~radix:h ~dims ~modulus with
      | Some (reached, wanted) ->
          let show set = Sexp.to_string (Set.sexp_of_m__t (module Int) set) in
          invalid_arg
            (Printf.sprintf
               "Ll_test.cycle: radix %d over %s under modulus %d reaches the residues %s, not the \
                %s the row-major key reaches, so it would change the value set; pick another radix \
                coprime to the modulus"
               h
               (Sexp.to_string (Array.sexp_of_t Int.sexp_of_t dims))
               modulus (show reached) (show wanted))
      | None -> ());
      coverage_verified := Some (h, Array.copy dims, modulus)
  | _ -> ());
  let key =
    match radix with
    | None -> i
    | Some h ->
        let h = h % modulus in
        Array.fold (unflat ~dims i) ~init:0 ~f:(fun acc j -> ((acc * h) + j) % modulus)
  in
  (Float.of_int (key % modulus) +. offset) *. stride

let cycle ?radix ~dims ~modulus ~offset ~stride idcs =
  cycle_flat ?radix ~dims ~modulus ~offset ~stride (flat ~dims idcs)

(** [weighted ~weights ~modulus ~offset ~stride idcs] is {!cycle} with the place values written out:
    [((sum_ax weights.(ax) * idcs.(ax)) mod modulus + offset) * stride], with Base's [%], so a
    negative weight still lands in [0 .. modulus - 1]. It is the guarded form of the conv-shaped
    fixtures' [(idcs.(0) + idcs.(1) + (2 * idcs.(2)) + (3 * idcs.(3))) % 7], whose weights are
    neither row-major strides nor powers of one radix, so a conversion onto it moves no value
    (gh-ocannl-1018).

    The guard is {!blind_axis}'s condition read off the weights directly: the value ignores axis
    [ax] exactly when [modulus] divides [weights.(ax)], and this raises on that, and on a weight
    vector whose length is not the index's. What it does NOT refuse is equal weights, which make the
    value a function of the index SUM — on a square operand that is its own transpose, which
    {!cycle}'s doc warns hides a transposition bug; a site with a reason to be symmetric keeps it,
    and one without should pick distinct weights. *)
let weighted ~weights ~modulus ~offset ~stride idcs =
  if Array.length weights <> Array.length idcs then
    invalid_arg
      (Printf.sprintf "Ll_test.weighted: %d weights for a %d-axis index" (Array.length weights)
         (Array.length idcs));
  (match Array.findi weights ~f:(fun _ w -> w % modulus = 0) with
  | Some (ax, w) ->
      invalid_arg
        (Printf.sprintf
           "Ll_test.weighted: weight %d of axis %d is a multiple of modulus %d, so the value would \
            not vary with that index"
           w ax modulus)
  | None -> ());
  let key = Array.foldi idcs ~init:0 ~f:(fun ax acc i -> acc + (weights.(ax) * i)) in
  (Float.of_int (key % modulus) +. offset) *. stride

(** [operand ~b ~o ~i f] checks coordinates against [NTDSL.init]'s batch/output/input layout before
    calling [f]. Use the same reader for initialization and host-side premises. This checks rank and
    bounds, not permutations that remain within every axis's extent. *)
let operand ~b ~o ~i f =
  let dims = Array.of_list (b @ o @ i) in
  fun idcs ->
    if Array.length idcs <> Array.length dims then
      invalid_arg
        (Printf.sprintf "Ll_test.operand: expected rank %d, got %d" (Array.length dims)
           (Array.length idcs));
    Array.iteri idcs ~f:(fun axis index ->
        if index < 0 || index >= dims.(axis) then
          invalid_arg
            (Printf.sprintf "Ll_test.operand: axis %d index %d outside [0, %d)" axis index
               dims.(axis)));
    f idcs

(** [drift ~dims idcs] is {!cycle} at [13/20/(1/64)], the accumulator-width tests' operand: cells
    are the multiples of 1/64 between 0.3125 and 0.5, i.e. [k * (1/64)] for [k] in [20 .. 32], with
    mean [k = 26]. In {!cycle}'s units: cells are exact in bf16 ([p = 8], [32 < 256]) and stay exact
    in f32 ([p = 24]) along with every partial sum a test of this size can build, which is what lets
    an f64 host-side reference reproduce the widened kernel bitwise; while the running sum passes
    [2^8 = 256] units — the value 4, bf16's last guaranteed-exact multiple of 1/64 — at the eleventh
    term, landing on the bf16-unrepresentable [275/64], so a reduction longer than that visibly
    diverges if the accumulator narrows per step instead of once at the store (the legs using this
    reduce 16 and 36 terms). 13 is prime and divides none of those shapes' strides, so every index
    discriminates — and {!cycle} raises rather than let a later [~dims] silently break that.
    [test/operations/discriminating_values] pins each of those numbers. *)
let drift ~dims = cycle ~dims ~modulus:13 ~offset:20. ~stride:0.015625

(** {1 Exact reductions} *)

(** [grain_exponent x] is the [e] of the largest power of two [2^e] that divides the nonzero finite
    [x]: the weight of its lowest set significand bit, so [x] is an odd integer times [2^e]. [None]
    for zero, which every power divides, and for a non-finite [x]. *)
let grain_exponent x =
  if Float.(x = 0.) || not (Float.is_finite x) then None
  else
    let m, e = Float.frexp (Float.abs x) in
    (* [m] is in [0.5, 1), so [m * 2^53] is an integer below [2^53]: exact, and an OCaml [int]. *)
    let bits = Float.to_int (Float.ldexp m 53) in
    Some (e - 53 + Int.ctz bits)

(** [exact_partials ~sig_bits products] is whether a reduction summing [products] returns their
    EXACT sum whatever association it chooses, at an accumulator of [sig_bits] significant bits
    ([Ir.Ops.significand_bits] of its precision, which a site passes rather than a literal), on a
    tensor unit whose exactness also needs one sign: gfx11's WMMA returns the exact sum only when
    every product shares a sign (gh-ocannl-1420), and on an inexact sum it is not correctly rounded
    (gh-ocannl-1509), so a HIP bitwise claim rests on both conditions together
    (docs/agent-notes/backend-precision-and-simd.md). Derived from the products themselves — a site
    passes the products of its own init functions ({!matmul_products}) rather than restating their
    grid and range in prose (gh-ocannl-1693):

    - every nonzero product has the same sign; and
    - with [2^g] the finest grain of any product ({!grain_exponent}), the sum of their magnitudes is
      at most [2^sig_bits] grains.

    Then every partial sum, in any association (each is the sum of some subset of the products, a
    single product included), is a multiple of [2^g] no larger in magnitude than the whole sum: an
    integer count of grains at most [2^sig_bits], which [sig_bits] bits hold exactly.

    [~any_sign:true] drops the first condition, for a reduction no tensor unit runs — an f32 or f64
    one, which HIP declines to WMMA (docs/agent-notes/backend-precision-and-simd.md), on a scalar or
    SIMD path. An IEEE adder needs no sign condition: every subset of the products sums to a
    magnitude at most that of their magnitudes' sum, so the bound alone keeps it exact. A leg that
    can render tensorized on half or bf16 operands keeps the default.

    It is SUFFICIENT, not necessary: [false] does not exhibit an inexact partial sum (a cell can
    exceed the bound and still land only on representable values), so a claim that data DO leave
    exactness — a discrimination claim — exhibits the crossing instead, as {!cycle}'s doc says.
    Outside it: whether the operands are exact at their storage precision (an init value a narrow
    format rounds is not the value the host multiplied, so that is the site's own claim), and the
    exponent range (the grain has to be representable in the accumulator, which the small dyadic
    data of these tests always are). The host computes each product in f64, exactly whenever the
    operands' significant bits add up to at most 53, as two f32 values' do. [sig_bits] is at most
    52, so the f64 sum of the magnitudes cannot round past the bound and accept a cell beyond it. *)
let exact_partials ?(any_sign = false) ~sig_bits products =
  if sig_bits < 1 || sig_bits > 52 then
    invalid_arg (Printf.sprintf "Ll_test.exact_partials: ~sig_bits:%d is outside 1 .. 52" sig_bits);
  let nonzero = List.filter products ~f:(fun x -> Float.(x <> 0.)) in
  let grains = List.filter_map nonzero ~f:grain_exponent in
  let one_sign =
    any_sign
    || List.for_all nonzero ~f:Float.is_positive
    || List.for_all nonzero ~f:Float.is_negative
  in
  match List.min_elt grains ~compare:Int.compare with
  | None -> List.is_empty nonzero
  | Some g ->
      one_sign
      && List.length grains = List.length nonzero
      && Float.(ldexp (List.sum (module Float) nonzero ~f:abs) (Int.neg g) <= ldexp 1. sig_bits)

(** [matmul_products ~m ~n ~k a b] is the cells of the product of an [m x k] operand by a [k x n]
    one, row-major, each as the [k] products its reduction sums: [a [|i; kk|] *. b [|kk; j|]]. That
    is the index order of the init functions of an [~o:[m] ~i:[k]] by [~o:[k] ~i:[n]] matmul, so a
    site passes the [~f] it initialized its operands with, and a transposed or batched contraction
    builds its cells by hand. *)
let matmul_products ~m ~n ~k a b =
  List.init (m * n) ~f:(fun t ->
      let i = t / n and j = t % n in
      List.init k ~f:(fun kk -> a [| i; kk |] *. b [| kk; j |]))

(** [reduction_cells ~out ~over term] is the cells of a reduction of any shape, row-major over the
    output index space [out], each as the terms it sums: [term o r] for every index [r] of the
    reduced space [over]. The general form of {!matmul_products}, for a contraction whose operands
    index otherwise — [term] reads the operands' own init functions at [o] and [r]. *)
let reduction_cells ~out ~over term =
  let indices dims = List.init (Array.fold dims ~init:1 ~f:( * )) ~f:(unflat ~dims) in
  let reduced = indices over in
  List.map (indices out) ~f:(fun o -> List.map reduced ~f:(term o))

(** {1 CUDA device capability} *)

(** [cuda_compute_capability_of_fields fields] is a CUDA device's compute capability,
    [major * 10 + minor], from its [Ir.Backend_intf.parse_static_properties] fields; [None] where
    either field is missing or not a number. Pure, so a test's own claims can feed it synthetic
    fields. *)
let cuda_compute_capability_of_fields fields =
  let number key =
    Option.bind (List.Assoc.find fields key ~equal:String.equal) ~f:(function
      | Sexp.Atom value -> Int.of_string_opt value
      | Sexp.List _ -> None)
  in
  Option.map2 (number "compute_capability_major") (number "compute_capability_minor")
    ~f:(fun major minor -> (major * 10) + minor)

(** The attached devices' compute capabilities in ordinal order, each read by
    {!cuda_compute_capability_of_fields} from [Context.static_properties] on a fresh
    [Context.auto ()] root released after the query (ordinal 0 is the device [Context.auto] runs
    on); empty where none reads, as off CUDA. *)
let cuda_compute_capabilities () =
  let props = Context_test.with_auto_root Context.static_properties in
  match Ir.Backend_intf.parse_static_properties props with
  | Some { devices; _ } -> List.filter_map devices ~f:cuda_compute_capability_of_fields
  | None -> []

(** The minimum of {!cuda_compute_capabilities}: the capability CUDA's mma hooks render at. *)
let cuda_min_compute_capability () =
  List.min_elt (cuda_compute_capabilities ()) ~compare:Int.compare

(** [cuda_arm_leg leg arm] is [leg]'s sub-leg open only where {!cuda_min_compute_capability} meets
    [arm]'s floor ([Ir.Cuda_mma.arm_floor]): below it the hooks decline the arm, so its claims skip
    as an [`Environment] skip naming the arm. *)
let cuda_arm_leg leg arm =
  Verdict.sub_leg ~aggregation:`Environment leg
    ~when_:
      (lazy
        (Option.value_map (cuda_min_compute_capability ()) ~default:false ~f:(fun cc ->
             cc >= Ir.Cuda_mma.arm_floor arm)))
    ~on:(Printf.sprintf "a CUDA device below %s's floor" (Ir.Cuda_mma.arm_marker arm))

(** {1 Optimization} *)

(** [Ir.Low_level.virtualize_settings] as it stands, copied. Construction and destructuring name
    every field, so a field added to the record fails to compile here until it is copied and
    installed too. *)
let virtualize_settings_snapshot () : Ir.Low_level.virtualize_settings =
  let {
    Ir.Low_level.max_visits;
    max_inline_reduction;
    max_inline_fanin;
    inline_scalar_constexprs;
    inline_simple_computations;
    inline_complex_computations;
    footprint_materialization;
  } =
    Ir.Low_level.virtualize_settings ()
  in
  {
    max_visits;
    max_inline_reduction;
    max_inline_fanin;
    inline_scalar_constexprs;
    inline_simple_computations;
    inline_complex_computations;
    footprint_materialization;
  }

let install_virtualize_settings (src : Ir.Low_level.virtualize_settings) =
  let {
    Ir.Low_level.max_visits;
    max_inline_reduction;
    max_inline_fanin;
    inline_scalar_constexprs;
    inline_simple_computations;
    inline_complex_computations;
    footprint_materialization;
  } =
    src
  in
  let dst = Ir.Low_level.virtualize_settings () in
  dst.max_visits <- max_visits;
  dst.max_inline_reduction <- max_inline_reduction;
  dst.max_inline_fanin <- max_inline_fanin;
  dst.inline_scalar_constexprs <- inline_scalar_constexprs;
  dst.inline_simple_computations <- inline_simple_computations;
  dst.inline_complex_computations <- inline_complex_computations;
  dst.footprint_materialization <- footprint_materialization

(** [with_virtualize_settings settings f] runs [f] with [settings] installed in the process-wide
    [Ir.Low_level.virtualize_settings], restoring the values it found on every exit. A fixture
    overriding a few fields passes [{ (virtualize_settings_snapshot ()) with ... }]; one that pins
    every field writes the whole record, so a new field makes it choose a value; one that writes
    fields itself as it goes passes [virtualize_settings_snapshot ()], scoping those writes. *)
let with_virtualize_settings settings f =
  let saved = virtualize_settings_snapshot () in
  install_virtualize_settings settings;
  Exn.protect ~f ~finally:(fun () -> install_virtualize_settings saved)

(* Refuses a [~locals] node the seal would not leave [Local]. A node also in [~never_virtual] keeps
   only that seed, which leaves its storage to the default policy: on the device when the node is
   observed or exceeds the stack threshold. *)
let refuse_lost_local ~name (o : LL.optimized) tn =
  let placements = o.LL.optimize_ctx.placements in
  let decision = Tn.Placements.seal_node placements tn in
  if not (Tn.equal_decision decision Tn.Local) then
    let entry = Tn.Placements.get placements tn in
    let reason =
      match entry with
      | Some (Never_virtual, _) when Tn.Placements.is_observed_open placements tn ->
          ": ~never_virtual replaced the Local proposal, and the node is observed"
      | Some (Never_virtual, _) ->
          Printf.sprintf
            ": ~never_virtual replaced the Local proposal, and %d bytes exceed \
             stack_threshold_in_bytes=%d"
            (Tn.size_in_bytes_peek tn)
            (Utils.registered_int ~arg_name:"stack_threshold_in_bytes")
      | _ -> ""
    in
    invalid_arg
      (Stdlib.Format.asprintf
         "Ll_test.optimize: ~locals node %a of %s is placed %s, not Local (%s)%s" Tn.Debug_name.pp
         (Tn.debug_name tn) name
         (Sexp.to_string (Tn.sexp_of_decision decision))
         (Tn.debug_memory_mode entry) reason)

(** [optimize_in ctx ~name llc] runs the backends' own pipeline ([analyze_proc] ->
    [specialize_proc]: structural facts -> placements -> [virtual_llc] -> cleanup -> simplify -> CSE
    -> hoist) over hand-built code. Updated stored computations are returned functionally on the
    resulting [o.LL.optimize_ctx], and so are the placements: [ctx] is unchanged
    (ahrefs/ocannl#1000), so a follow-on routine in the same lineage must be given the successor
    state. {!optimize_chain} returns it beside the code; use that form when the case under test is a
    lineage transition, and this one for a routine nothing follows.

    [~materialized] pre-decides those nodes' placement in the lineage state the optimization reads,
    which is what {!Context.decide_materialized} does for the [Assignments] pipeline — and the only
    way to do it for this path, since an as-written lowering replaces the context's lineage with the
    optimized record's own [optimize_ctx], so a decision recorded on a context never reaches the
    optimization. Re-specializing the SAME [LL.t] with a virtualization candidate materialized gives
    a case its differential arm: the inlined and materialized readings of one program must agree
    cell for cell, which is what pins a guard.

    [~requests] carries per-compile requests such as {!stored} and {!inlined}. [~locals] proposes
    local scratch and [~never_virtual] leaves the storage choice open while forbidding inlining. A
    [~locals] node that would not be sealed [Local] is refused by name, so that a claim about
    scratch is never made of a kernel parameter. This judges the optimizer's result alone: what a
    later schedule, fission or {!place_all} does to the node is the test's to check
    ({!linked_local}), and {!admit} and {!with_scratch_proposals} judge nothing. Only one routine
    can seed an unlinked chain. Link before seeding a successor.

    [~static_indices] are the launch parameters the code may mention outside every loop: the bound
    symbols of the [Indexing.bindings] the routine will be compiled with. Hand-built IR carrying a
    gh-490 runtime-extent guard ([If (i < s)], as [Assignments.extent_guard] emits) needs them — the
    virtualization walk asserts that every [Embed_index (Iterator s)] it meets is in scope, and a
    launch parameter is in scope only because the caller declared it. Empty by default, which is
    right for every nest whose indices are all loop indices.

    [~blends_value_selects] optimizes as for a backend whose fact of that name holds
    (gh-ocannl-1775: the inline fan-in guard then charges a speculable select the union of its
    arms). Default [false], the short-circuiting reading, whatever backend later executes the
    result: a decision that moves with it is tested under both values explicitly.

    The IR goes where a backend's own lowering leaves it, under that lowering's gate: with
    [output_debug_files_in_build_directory] on (for one run,
    [OCANNL_OUTPUT_DEBUG_FILES_IN_BUILD_DIRECTORY=true dune build @test/operations/runtest-<name>])
    [build_files/<exe>/] gets [<name>-unoptimized.ll] and [<name>.ll], unless [~dump:false] is
    passed. Pass [~dump:false] for auxiliary hand-built fixtures inside a test that sets
    [output_debug_files_in_build_directory <- true] (e.g. for [Generated.read]) or lives in
    [codegen_text_inventory], so those fixtures emit no extra [.ll] files into [build_files/]. *)
let optimize_in ?requests ?(locals = []) ?never_virtual ?(materialized = []) ?(static_indices = [])
    ?blends_value_selects ?accum_prec ?(dump = true) (ctx : LL.optimize_ctx) ~name llc :
    LL.optimized =
  let ctx = admit ?requests ~locals ?never_virtual ctx in
  let ctx =
    LL.decide_materialized ~provenance:(Tn.Site "589:test-ll-materialize") ctx materialized
  in
  let unoptim_ll_source, ll_source =
    if dump then
      ( Utils.output_to_build_file ~suffix:"-unoptimized" ~extension:".ll" name,
        Utils.output_to_build_file ~extension:".ll" name )
    else (None, None)
  in
  let o =
    LL.optimize ?blends_value_selects ?accum_prec ctx ~unoptim_ll_source ~ll_source ~name
      static_indices llc
  in
  List.iter locals ~f:(refuse_lost_local ~name o);
  o

(** Lower a frontend computation before a test-specific rewrite. Resolving once keeps view
    redirections, requests and scratch proposals in agreement between lowering and optimization.
    [transform] can relocate or rewrite the lowered code without rebuilding the placement state. *)
let optimize_comp ?(ctx = LL.empty_optimize_ctx ()) ?(transform = Fn.id) ?materialized
    ?(static_indices = []) ?blends_value_selects ?accum_prec ?dump ~name computation =
  let open Assignments in
  let resolved = resolve_comp ctx computation in
  let placements = resolved_placements resolved in
  let llc = to_low_level ~placements ~static_indices (resolved_code resolved) in
  optimize_in ?materialized ~static_indices ?blends_value_selects ?accum_prec ?dump
    { ctx with placements } ~name (transform llc)

(** [optimize_chain ctx ~name llc] is {!optimize_in} for a routine another one follows: the code,
    and the lineage state the next routine starts from. A caller that drops the successor does not
    type. The state is as a compile leaves it, before any link: placements are revisable proposals,
    and a retained computation can still be undecided. After a link, the next routine starts from
    {!linked_state}. *)
let optimize_chain ?requests ?locals ?never_virtual ?materialized ?static_indices
    ?blends_value_selects ?accum_prec ?dump ctx ~name llc : LL.optimized * LL.optimize_ctx =
  let o =
    optimize_in ?requests ?locals ?never_virtual ?materialized ?static_indices ?blends_value_selects
      ?accum_prec ?dump ctx ~name llc
  in
  (o, o.LL.optimize_ctx)

(** The entry a placement value holds for [tn] (inherited or proposed), leaving out what [tn] only
    declares. *)
let placement_entry plc tn =
  if Set.mem (Tn.Placements.nodes plc) tn then Tn.Placements.get plc tn else None

(** [place_all ctx nodes mode] is [ctx] with every node of [nodes] placed [mode]: the seeded lineage
    states and hand-built records of the tests. *)
let place_all ?(provenance = Tn.Site "49:test-setup") ctx nodes mode =
  List.fold nodes ~init:ctx ~f:(fun ctx tn -> LL.place ctx tn mode provenance)

(** [optimize ~name llc] is {!optimize_in} in a fresh lineage. *)
let optimize ?requests ?locals ?never_virtual ?materialized ?static_indices ?blends_value_selects
    ?accum_prec ?dump ~name llc =
  optimize_in ?requests ?locals ?never_virtual ?materialized ?static_indices ?blends_value_selects
    ?accum_prec ?dump (LL.empty_optimize_ctx ()) ~name llc

(** [optimize_scoped ~name ~raw scoped] is the supported route for hand-built IR in the
    POST-optimize [Local_scope] form — a scope over a MATERIALIZED node, which
    {!Ir.Low_level.optimize} rejects (gh-ocannl-681) and which only [Schedule]'s materializing
    [Unroll] / [Partition] mints and [C_syntax.try_localize_serial_reduce] produce. [raw] is a twin
    spelling the same nodes, reads and writes WITHOUT the scope: optimizing it builds the traced
    store and the placements the record needs, and [scoped] then replaces the schedule wholesale,
    reaching the backend as an as-written lowering.

    [raw] need not be the unscoped twin of [scoped]: the two-statement program that computes the
    node into its materialized cell and then reads it serves as well, and is the only option when
    the value's operands cannot be annotated validly at both the scope's precision and the slot's
    ([run]'s [two_loops] in [test/operations/integer_scope_collapse.ml] is the pattern).

    Its [.ll] dumps (see {!optimize_in}, controlled by [?dump]) are therefore [raw]'s. The program
    that executes is [scoped]: the backend's source for the routine, under the same gate, is what
    shows it.

    Since [scoped] replaces the schedule AFTER {!Ir.Low_level.optimize}, most of the entry gate of
    [Low_level.optimize_proc] ([validate_scope_bodies], [validate_guarded_reads] and the other
    [validate_*] checks) never sees it: only [raw] passes that gate, and [scoped] meets only the
    checks downstream of it (schedule ops, codegen's exit gates). A validator author must not count
    a row routed through this seam, such as most of [test/operations/where_arm_scopes.ml]'s, as
    entry-gate coverage: an entry-gate claim needs a program that goes through [optimize] itself.

    The one entry check this seam DOES run on [scoped] is {!Ir.Low_level.validate_scan_loops}
    against [o.optimize_ctx.placements] (default [~validate_scans:true]), so a malformed [Scan_loop]
    test fixture fails here instead of slipping past silently. Negative tests that intentionally
    hand a malformed [Scan_loop] through this seam to pin codegen's exit gate or a downstream check
    pass [~validate_scans:false].

    The same bypass of the remaining entry checks is how a test hands a schedule op or the backend a
    program the entry gate would refuse, such as a [Local_scope] whose body writes a tensor:
    [test/operations/epilogue_fusion_scope_purity.ml] routes its impure-body program through this
    seam to pin [Fuse_epilogue]'s own purity check.

    Optimizing [scoped] itself is what used to collapse it into an identity copy of the accumulator
    — green for the wrong reason, which is how two [accum_width.ml] legs passed while executing
    [acc[0] = acc[0]]. This seam is what gh-ocannl-693's codegen accumulator peel will replace as
    the one localization route. *)
let optimize_scoped ?requests ?locals ?never_virtual ?materialized ?static_indices ?dump
    ?(validate_scans = true) ~name ~raw scoped : LL.optimized =
  let o = optimize ?requests ?locals ?never_virtual ?materialized ?static_indices ?dump ~name raw in
  if validate_scans then
    LL.validate_scan_loops
      ~is_virtual:(Tn.Placements.known_virtual o.LL.optimize_ctx.placements)
      scoped;
  { o with LL.llc = scoped }

(** The shipped segments of a compiled routine as open lowerings, for the readers of candidates:
    placed as they shipped, and no longer revisable. *)
let reopened (routine : Context.routine) : LL.optimized list =
  List.map routine.segments ~f:LL.reopen

(** [Context.link_delta] of a shipped routine, on [ctx]. [lowered] is the lowering its transform was
    given, which holds none of the decisions the compile sealed; it takes the shipped segments'
    placement, so that lowering and segments start from one lineage. *)
let link_delta_of_shipped ctx ~(lowered : LL.optimized) routine =
  let segments = reopened routine in
  let { LL.optimize_ctx = { LL.placements; _ }; _ } = List.hd_exn segments in
  let lowered = LL.with_placements lowered placements in
  Context.link_delta ctx lowered
    (LL.Scheduled.build_exn lowered.optimize_ctx segments ~f:(fun optimize_ctx _ seg ->
         { seg with LL.optimize_ctx }))

(** Post-optimization placement probes. Decisions live on the [optimize_ctx]'s placements
    (context-scoped memory modes), not on the tnode, which holds only declared intent. *)
let known_virtual (o : LL.optimized) tn =
  Tn.Placements.known_virtual o.LL.optimize_ctx.placements tn

let known_non_virtual (o : LL.optimized) tn =
  Tn.Placements.known_non_virtual o.LL.optimize_ctx.placements tn

(** Whether [o] already places [tn] as routine-scoped [Local] scratch: decided by a pass or a
    schedule, or by the link [o] was returned from ({!link_finalized}). Unlike
    {!Ir.Tnode.Placements.known_not_materialized}, this excludes [Virtual], so a test cannot
    accidentally pin the wrong arm of a guard shared by both placements. *)
let known_local (o : LL.optimized) tn =
  match placement_entry o.LL.optimize_ctx.placements tn with Some (Local, _) -> true | _ -> false

(** The lineage state a routine following [o] starts from once [o] is linked: [ctx] is the context
    its link or run returned, whose placements are the finalized ones. *)
let linked_state ctx (o : LL.optimized) : LL.optimize_ctx =
  { o.LL.optimize_ctx with placements = Context.placements ctx }

(** Whether the routine linked into [ctx] holds [tn] as [Local] scratch: {!known_local} of what the
    link settled, which the record handed to it does not show. *)
let linked_local ctx tn =
  match placement_entry (Context.placements ctx) tn with Some (Local, _) -> true | _ -> false

(** The [Non_virtual] tag the virtualizer recorded for [tn], as the LEADING component of its
    placement's provenance.

    Provenances COMPOSE: {!Ir.Tnode.Placements.seal} wraps the prior decision in a [Refined] when it
    resolves a [Never_virtual] into a concrete placement, so the rejection tag is the LEFT spine of
    that, not the whole value. [None] means no decision was recorded (the node is still undecided,
    which after a full {!optimize} means it was never a candidate).

    Compare the result with {!Ir.Tnode.equal_provenance} rather than on its rendering: a rejection
    the virtualizer records is a [Site], a heuristic cap is a constructor, and the two spell
    themselves the same way only by convention. *)
let rejection_code (o : LL.optimized) tn =
  Option.map (Tn.Placements.get o.LL.optimize_ctx.placements tn) ~f:(fun (_, prov) ->
      Tn.leading_provenance prov)

(** {1 The executed leg} *)

(* One root context per executable: [Context.compile] forks the lineage for each compile, so sibling
   executions do not observe each other's decisions. Lazily created once and intentionally retained
   for the process lifetime -- count it once in context-census checks rather than as a per-call
   leak. *)
let base_ctx = lazy (Context.auto ())

(** [debug_counter ctx field] is the integer [field] of the backend's global debug info
    ([Context.global_debug_info], a [Sexp.message] of [(field value)] pairs), [None] on a backend
    that does not report it: the counters the GPU backends keep (graph execs held, launch back-offs,
    local-memory resets) and the constants their gates read. *)
let debug_counter ctx field =
  match Context.global_debug_info ctx with
  | Sexp.List (_ :: fields) ->
      List.find_map fields ~f:(function
        | Sexp.List [ Sexp.Atom f; Sexp.Atom n ] when String.equal f field -> Int.of_string_opt n
        | _ -> None)
  | _ -> None

(** The backend's accumulator residency for a storage precision — the width a [Schedule.Privatize]
    tile is minted at ({!Ir.Schedule.privatize}'s [~accum_prec], gh-ocannl-1116) — read off the
    selected backend's {!Context.codegen_capabilities}, so a test asks code generation's own
    resolution rather than restating it. Lazy, so the backend is selected on first use rather than
    when the module initializes; each call resolves under the numerics policy current at that call
    (a [Test_utils.with_policy] around it applies). The one copy of what used to be pasted into
    every schedule test (gh-ocannl-1151). *)
let backend_accum_prec =
  let caps = lazy (Context.codegen_capabilities (Lazy.force base_ctx)) in
  fun p -> (Lazy.force caps).accum_prec p

(** Whether the selected backend's kernel compile pins contraction off
    ([Backend_intf.codegen_capabilities.compiler_contraction_off], gh-ocannl-1457): then a
    tensorized accumulation renders unfused, the serial loop's two roundings. *)
let backend_contraction_off () =
  (Context.codegen_capabilities (Lazy.force base_ctx)).compiler_contraction_off ()

(** The typed form of {!link}, for probes that distinguish a candidate rejection from a fatal
    compile failure. *)
let link_outcome ?ctx ?program ?(bindings = Idx.Empty) ?(default_schedule = false) ~name ~provenance
    ?candidate (o : LL.optimized) =
  let ctx = match ctx with Some ctx -> ctx | None -> Lazy.force base_ctx in
  let lowered_transform =
    if default_schedule then None else Some (fun x -> Ok (LL.Scheduled.whole x))
  in
  Result.bind
    (Context.compile_lowered_outcome ?lowered_transform ~provenance ?candidate ctx
       (Context.lowering_as_written ~name ?program ~bindings o))
    ~f:(Context.link_outcome ~provenance ?candidate)

(** [link ~name o] compiles the optimized record AS WRITTEN ([Context.lowering_as_written]),
    returning the advanced context and the compiled routine — so a test can assert on the
    [inputs]/[outputs] the link actually computed, read straight off the routine record, instead of
    re-deriving them via [input_and_output_nodes] (gh-ocannl-590).

    The identity [lowered_transform] takes the place of the default schedule annotator, which would
    otherwise parallelize or fission the hand-built loop nest — the point of the case is usually the
    nest's exact shape. [~default_schedule:true] leaves that annotator on, for code that is to be
    scheduled as a compile of its program would schedule it; only {!link_outcome} and [link] take
    it, the wrappers that also run the routine always keep the nest.

    [~program] is the program the code stands for, when it is a rewritten lowering of a real
    computation rather than a nest built from nothing (gh-ocannl-2598): the routine then carries
    that program's prior-context demand (its [embedded_nodes] included) and is admitted to the
    lineage where it is compiled, as [Context.lowering_as_written ~program] documents. Without one
    the routine demands nothing of a prior context and owns no fragment. A program this lineage
    compiles more than once is passed as its {!unowned_copy}.

    [~bindings] are the routine's launch parameters, for code that mentions a symbol no loop binds:
    a gh-490 symbolic extent, a batch-slice index. Pass the same [unit_bindings] whose bound symbols
    were declared as {!optimize}'s [~static_indices], and set each parameter's value through
    [Context.bindings] on the RETURNED routine — [Idx.find_exn routine.Context.bindings sym := v] —
    before {!run_linked}; the unit bindings themselves carry no cell to write. ({!run} and
    {!execute}, which return no routine, take those values as [~launch] instead.) Empty by default,
    which is right for every nest whose indices are all loop indices. *)
let link ?ctx ?program ?bindings ?default_schedule ~name o =
  match
    link_outcome ?ctx ?program ?bindings ?default_schedule ~name
      ~provenance:Ir.Schedule_outcome.User_schedule o
  with
  | Ok linked -> linked
  | Error failure -> Ir.Schedule_outcome.raise_failure failure

(** Build hand-written kernels in order. Independent analyses of shared nodes make fresh records, so
    reuse the routine's record at their next occurrence. Each builder optimizes in its supplied
    context as required by {!LL.Scheduled.build}. *)
let stitch_segments (first : LL.optimized) builders =
  LL.Scheduled.build_exn first.optimize_ctx
    ((fun _ -> first) :: builders)
    ~f:(fun ctx known make ->
      let seg : LL.optimized = make ctx in
      let traced_store =
        Map.mapi seg.traced_store ~f:(fun ~key ~data ->
            Option.value (Map.find known key) ~default:data)
      in
      { seg with traced_store })

(** [link_finalized ~placements ~name o] links through the real backend, then checks that every
    requested node has left the undecided placement classes. Backend code generation is the
    supported finalization step: it resolves a retained [Never_virtual] computation to [Local] (or
    [On_device]), and linking commits what the routine depends on. Returned with the linked pair,
    which can be passed to {!run_linked} when the producer itself also needs an executed leg, is [o]
    carrying the linked context's placements: its [optimize_ctx] is the lineage state a later
    {!optimize_in} call continues from. [o] itself still says what it said before the link.

    This deliberately does not place the nodes by hand, which would bypass the provenance/conflict
    checks whose behavior the lineage test is meant to cover.

    Ownership: on normal return the caller owns the returned linked context and is responsible for
    releasing it; if validation raises, the linked context is released before re-raising. *)
let link_finalized ?ctx ?program ~placements ~name (o : LL.optimized) =
  let ((linked_ctx, _) as linked) = link ?ctx ?program ~name o in
  Context_test.release_on_raise
    (fun () -> linked_ctx)
    (fun () ->
      let o = { o with LL.optimize_ctx = linked_state linked_ctx o } in
      List.iter placements ~f:(fun tn ->
          if Tn.Placements.mode_is_unspecified o.LL.optimize_ctx.placements tn then
            raise
              (Invalid_argument
                 (Stdlib.Format.asprintf "Ll_test.link_finalized: backend compile left %a undecided"
                    Tn.Debug_name.pp (Tn.debug_name tn))));
      (linked, o))

(** [unowned_copy ?name c] is [c]'s program without its tensor metadata (gh-ocannl-1741): the same
    assignments and embedded nodes, no [owned] or [requires] fragments, and with them none of the
    accumulation records ([zeroes], [accumulates], [accumulation_runs]) the gh-ocannl-1744 checks
    read. A lineage refuses a tensor fragment compiled twice (gh-ocannl-1724), so a test that
    compiles one program more than once along one lineage compiles this copy instead, opting out of
    those checks too. [?name] wraps the assignments in a [Block_comment], which names the routine.
*)
let unowned_copy ?name (c : Assignments.comp) =
  let asgns =
    match name with None -> c.asgns | Some n -> Assignments.Block_comment (n, c.asgns)
  in
  Assignments.comp ~embedded:c.embedded_nodes ~placement_requests:c.placement_requests
    ~seed_proposals:c.seed_proposals asgns

(** {2 Printing a schedule} *)

(** [schedule_op_lines sched] is [sched]'s op list, one line per op, for debugging which seed op
    order produced a shape (gh-ocannl-1741): each op's sexp with every tensor node collapsed to
    [label#id] in place of the full record [Tn.t]'s sexp dumps. Derived from
    [Ir.Schedule.sexp_of_optop], so a new constructor or field prints with no change here. A node's
    record is recognized as a list of [(field value)] pairs among which [id] and [label], two fields
    [Tn.t]'s derived sexp always prints. *)
let schedule_op_lines (sched : Ir.Schedule.schedule) =
  let tnode_record_name = function
    | Sexp.List fields -> (
        let field name =
          List.find_map fields ~f:(function
            | Sexp.List [ Sexp.Atom n; v ] when String.equal n name -> Some v
            | _ -> None)
        in
        let all_pairs =
          List.for_all fields ~f:(function Sexp.List [ Sexp.Atom _; _ ] -> true | _ -> false)
        in
        match (field "id", field "label") with
        | Some (Sexp.Atom id), Some (Sexp.List label) when all_pairs ->
            let words = List.filter_map label ~f:(function Sexp.Atom w -> Some w | _ -> None) in
            Some (String.concat ~sep:"_" words ^ "#" ^ id)
        | _ -> None)
    | Sexp.Atom _ -> None
  in
  let rec collapse s =
    match tnode_record_name s with
    | Some name -> Sexp.Atom name
    | None -> ( match s with Sexp.List l -> Sexp.List (List.map l ~f:collapse) | a -> a)
  in
  List.map sched ~f:(fun op -> Sexp.to_string (collapse (Ir.Schedule.sexp_of_optop op)))

(** {2 The default prefill}

    A fresh device buffer is already zero, so a routine that wrongly drops a zero — an elided
    initialization, a zero seed that reads the node instead, a [Zero_out] that never runs — computes
    the same values from it, and its parity check passes (gh-ocannl-1625). {!run_linked} therefore
    starts every node the routine writes before reading from per-cell values clear of zero, not from
    the fresh zero, unless the test said otherwise (gh-ocannl-1774). *)

(** [prefill_value prec i] is the default prefill of cell [i] of a node stored at [prec]: for a
    float storage [-(3 + i mod 13 / 4)], the quarters in [-6 .. -3], negative where the producers
    above ({!tick}, {!tag}, {!ramp}, {!cycle}) are positive, clear of the {!sentinel} [-1] that
    marks cells no writer covers, and varying with the cell so a read of the wrong cell differs too;
    for an integer storage [91 + i mod 13], which unsigned bytes hold. [None] for the packed RNG
    state and [Void_prec], which hold no scalar value to prefill. *)
let prefill_value prec i =
  match Ops.prec_family prec with
  | Ops.Scalar_float -> Some (-.(3. +. (0.25 *. Float.of_int (i % 13))))
  | Ops.Scalar_integer -> Some (Float.of_int (91 + (i % 13)))
  | Ops.Packed_integer | Ops.No_value -> None

(** [prefill tn] is {!prefill_value} over every cell of [tn], [None] where its storage holds no
    scalar value. *)
let prefill tn =
  let prec = Lazy.force tn.Tn.storage_prec in
  Option.map (prefill_value prec 0) ~f:(fun _ ->
      Array.init (Tn.num_elems tn) ~f:(fun i -> Option.value_exn (prefill_value prec i)))

(** The materialized nodes [routine] writes before reading them, if at all: its
    [Context.written_first], the set the [debug_fill_fresh_outputs] key fills too. *)
let written_before_read (routine : Context.routine) = routine.Context.written_first

(** A transform that removed a lowered [Zero_out] supplies the accumulator's initial zero
    explicitly. The pending list can also hold nodes from a compile that never ran, so seed only
    buffers of this routine that would otherwise start from the fresh-output fill. *)
let state_dropped_zeros dropped_zeros ctx routine =
  let nodes = !dropped_zeros in
  dropped_zeros := [];
  List.fold nodes ~init:ctx ~f:(fun ctx tn ->
      if Set.mem (written_before_read routine) tn && Context.mem ctx tn then
        Context.set_values ctx tn (Array.create ~len:(Tn.num_elems tn) 0.)
      else ctx)

(** [run_linked (ctx, routine) ~seed] drives the executed leg of an ALREADY-LINKED pair: uploads
    [seed], runs, and returns the context the values can be read from. It is the half of {!run} that
    survives keeping the routine — a test asserting on the [inputs]/[outputs] the link actually
    computed (gh-ocannl-590) holds the pair {!link} returned, so it needs the execution without
    compiling a second time. Request storage for [seed] nodes on the producer, using {!stored} for
    readback. Host access to a node the pipeline placed [Local] raises (gh-ocannl-599).

    Before running, it PREFILLS every node the routine writes before reading
    ({!written_before_read}) that [seed] does not name and that [ctx] holds no value for — no run,
    upload or seed of [ctx]'s lineage wrote it, so the routine would otherwise read whatever the
    buffer holds, a fresh zero on a fresh root — with {!prefill}. Its result must not depend on what
    those buffers held, so a correct routine computes the same values, and one that reads a dropped
    zero computes different ones. A node [ctx] already holds keeps its value: a second run on the
    context the first run returned (the run-twice legs of gh-ocannl-1625) starts from the first
    run's results, and a node an earlier routine wrote keeps what it wrote. The buffer, not the
    context value, is what persists: a second run on the SAME context the first run started from is
    prefilled again. Cells no writer covers are not written over by the routine, so a test reading
    them seeds them itself, with {!blank}, rather than relying on either fill.

    Each upload authorizes host reads independently of the producing compile. [Context.Stored]
    afterwards establishes that a buffer is readable, even if the producer omitted [Observe]. A
    caller checking the producer must do so before these uploads (gh-ocannl-3129).

    [~fresh_zero] opts nodes out, each with the reason the test relies on starting from zero, which
    it uploads for a node [ctx] holds no value for: under [debug_fill_fresh_outputs]
    (gh-ocannl-1873) the buffer would otherwise not start from zero. It raises on an empty reason,
    and on a node the routine does not write before reading, which a stale opt-out would otherwise
    pass through silently. *)
let prepare_run_uploads ?(fresh_zero : (Tn.t * string) list = []) (current : Context.t ref) routine
    ~(seed : (Tn.t * float array) list) =
  let candidates = written_before_read routine in
  List.iter fresh_zero ~f:(fun (tn, reason) ->
      if String.is_empty (String.strip reason) then
        invalid_arg
          (Stdlib.Format.asprintf "Ll_test.run_linked: ~fresh_zero %a carries no reason"
             Tn.Debug_name.pp (Tn.debug_name tn));
      if not (Set.mem candidates tn) then
        invalid_arg
          (Stdlib.Format.asprintf
             "Ll_test.run_linked: ~fresh_zero %a is not a node routine %s writes before reading, \
              so no prefill would have reached it"
             Tn.Debug_name.pp (Tn.debug_name tn) routine.Context.name));
  let named tns tn = List.exists tns ~f:(fun (tn', _) -> Tn.equal tn tn') in
  Set.iter candidates ~f:(fun tn ->
      if named seed tn || Context.is_initialized !current tn then ()
      else if named fresh_zero tn then
        (* Stated, not inherited: [debug_fill_fresh_outputs] may be on, and a run starts this buffer
           from its pattern unless something wrote it. *)
        current := Context.set_values !current tn (Array.create ~len:(Tn.num_elems tn) 0.)
      else
        match prefill tn with Some vs -> current := Context.set_values !current tn vs | None -> ());
  List.iter seed ~f:(fun (tn, vs) -> current := Context.set_values !current tn vs)

let run_linked ?fresh_zero (ctx, routine) ~seed =
  let current = ref ctx in
  prepare_run_uploads ?fresh_zero current routine ~seed;
  Context.run !current routine

(** Refuses a [launch] list that does not give EXACTLY ONE value to EACH bound symbol of [bindings].
    That invariant, not a list of the ways to break it, is what the check tests: it counts, so no
    entry can be silently absorbed. An uncovered symbol would be left unassigned, which
    [Context.run] refuses too (gh-ocannl-940), but only after a compile; a repeated symbol would
    launch at whichever value the assignment loop wrote last; a stray entry is a value that reaches
    no launch at all. All three are the wrong-value class the executed legs exist to catch, so all
    three raise rather than default, and they raise BEFORE the routine is compiled: a misuse costs
    no codegen, and a test can pin the refusal for the price of the check. *)
let check_launch ~bindings ~launch =
  let bound = Idx.bound_symbols bindings in
  let ident (sym : Idx.static_symbol) = Idx.symbol_ident sym.Idx.static_symbol in
  let refuse what syms =
    if not (List.is_empty syms) then
      raise
        (Invalid_argument
           (Printf.sprintf "Ll_test: ~launch %s: %s" what
              (String.concat ~sep:", " (List.map syms ~f:ident))))
  in
  let values sym = List.count launch ~f:(fun (s, _) -> Idx.equal_static_symbol s sym) in
  refuse "does not give exactly one value to the launch parameter(s)"
    (List.filter bound ~f:(fun sym -> values sym <> 1));
  refuse "names symbol(s) the bindings do not bind"
    (List.filter_map launch ~f:(fun (sym, _) ->
         Option.some_if (not (List.mem bound sym ~equal:Idx.equal_static_symbol)) sym))

(* {!run}, keeping the routine for the census {!execute_with_census} returns. Releases the linked
   child's latest handle if binding or execution raises; on normal return ownership transfers to the
   caller. *)
let run_routine ?ctx ?program ?(bindings = Idx.Empty) ?(launch = []) ?fresh_zero ?(read = []) ~name
    (o : LL.optimized) ~seed =
  check_launch ~bindings ~launch;
  let ctx, routine = link ?ctx ?program ~bindings ~name o in
  let current = ref ctx in
  Context_test.release_on_raise
    (fun () -> !current)
    (fun () ->
      List.iter launch ~f:(fun (sym, v) -> Idx.find_exn routine.Context.bindings sym := v);
      (* [outputs] also includes traced stores whose only write is dead or hidden in staged text.
         The seal publishes observation only for live IR writers, so accept the producing compile's
         own explicit request even when it could not publish a grant. *)
      List.iter read ~f:(fun tn ->
          if
            Set.mem routine.Context.outputs tn
            && (not (Tn.Placements.is_observed_lineage (Context.placements ctx) tn))
            && not (Tn.Placements.is_observed_requested o.optimize_ctx.placements tn)
          then
            invalid_arg
              (Stdlib.Format.asprintf
                 "Ll_test.execute_with_census: node %a is written by routine %s without \
                  observation. Add Ll_test.stored or Observe to the producing compile"
                 Tn.Debug_name.pp (Tn.debug_name tn) routine.Context.name));
      prepare_run_uploads ?fresh_zero current routine ~seed;
      current := Context.run !current routine;
      (!current, routine))

(** [run ~name o ~seed] is {!link} followed by {!run_linked}, for the tests that have no use for the
    routine itself. Same materialization requirement on [seed], and the same default prefill, with
    its [~fresh_zero] opt-out. [~program] is {!link}'s.

    [~launch] carries what a {!link} caller would write into the returned routine's
    [Context.bindings]: these wrappers never hand the routine back, so it is their only way to set a
    launch parameter, and {!check_launch} requires it to give each of [~bindings]' bound symbols
    exactly one value. A case that also needs [~static_indices] on the optimization, or the routine
    itself, calls {!link} directly. *)
let run ?ctx ?program ?bindings ?launch ?fresh_zero ~name o ~seed =
  fst (run_routine ?ctx ?program ?bindings ?launch ?fresh_zero ~name o ~seed)

(** {!execute}, handing [f] the executed context, the routine and the values read, before the
    context is released: for a test that also asks what the link settled ({!linked_local}) or chains
    another routine ({!linked_state}, a value that outlives the context). *)
let execute_then ?ctx ?program ?bindings ?launch ?fresh_zero ~name (o : LL.optimized) ~seed
    ~(read : Tn.t list) f =
  let ctx, routine = run_routine ?ctx ?program ?bindings ?launch ?fresh_zero ~name o ~seed ~read in
  Context_test.owning
    (fun () -> ctx)
    (fun () ->
      let check_stored tn =
        let obs = Context.observability ctx tn in
        match obs with
        | Context.Stored -> ()
        | Context.Recomputable ->
            invalid_arg
              (Stdlib.Format.asprintf
                 "Ll_test.execute_with_census: node %a is placed %s and recomputable on read in \
                  routine %s rather than stored; materialize it before optimization"
                 Tn.Debug_name.pp (Tn.debug_name tn)
                 (if Tn.Placements.known_virtual (Context.placements ctx) tn then "Virtual"
                  else "non-materialized")
                 routine.Context.name)
        | Context.Host_init ->
            invalid_arg
              (Stdlib.Format.asprintf
                 "Ll_test.execute_with_census: node %a has only host-init data and no stored \
                  device buffer in routine %s; materialize it before optimization"
                 Tn.Debug_name.pp (Tn.debug_name tn) routine.Context.name)
        | Context.Unobservable_local _ | Context.Unobservable_aliased _
        | Context.Unobservable_merge _ | Context.Launch_bound _ | Context.Needs_context _
        | Context.Slice_view _ | Context.Not_computed | Context.Not_observed ->
            (* Every remaining observability outcome is already refused by [Context.get_values] with
               its full [User_error] diagnostic (provenance, cap advice, dependency path, launch
               index). *)
            ignore (Context.get_values ctx tn : float array);
            invalid_arg
              (Stdlib.Format.asprintf
                 "Ll_test.execute_with_census: node %a is not Stored in routine %s (%s)"
                 Tn.Debug_name.pp (Tn.debug_name tn) routine.Context.name
                 (Option.value (Context.observability_tag obs) ~default:"unreadable"))
      in
      List.iter read ~f:check_stored;
      f ctx routine (List.map read ~f:(Context.get_values ctx)))

(** {!execute}, also returning the compiled routine's mma census ([Context.routine.mma],
    gh-ocannl-1283). A schedule that requests tensorization and declines at codegen renders its
    scalar fallback, which computes the same values: parity alone cannot tell the two apart, so a
    claim about an executed TENSORIZED candidate requires {!rendered_tensorized} of this census
    beside its values.

    Before uploading anything, require [Observe] on the producing compile or in the linked lineage
    for each routine output in [read], including read-before-write outputs. An uploaded input alone
    needs no request. After execution, [Context.Stored] establishes readable storage for every node
    in [read], but an upload can grant that without producer observation (gh-ocannl-2452,
    gh-ocannl-3129). [Recomputable] and [Host_init] raise [Invalid_argument]. Unobservable and
    missing outcomes ([Local], aliased, slice view, etc.) keep [Context.get_values]'s [User_error]
    diagnostics. *)
let execute_with_census ?ctx ?program ?bindings ?launch ?fresh_zero ~name o ~seed ~read =
  execute_then ?ctx ?program ?bindings ?launch ?fresh_zero ~name o ~seed ~read
    (fun _ routine values -> (values, routine.Context.mma))

(** {!run}, then read back [read] in order. Request {!stored} for outputs in [read].
    {!execute_with_census} checks observation before uploads and refuses [Virtual] and [Host_init]
    nodes after execution. The routine, and with it the mma census, is discarded: a test executing a
    tensorized candidate calls {!execute_with_census} instead. *)
let execute ?ctx ?program ?bindings ?launch ?fresh_zero ~name o ~seed ~read =
  fst (execute_with_census ?ctx ?program ?bindings ?launch ?fresh_zero ~name o ~seed ~read)

(** Whether a compile's mma census records at least one real tensor-core / SIMD-register-tile
    emission ([Ir.C_syntax.Tensorized]) — not a wholly declined [Tile_mma] ([Scalar_fallback]), nor
    a routine that emitted none ([Not_requested]). *)
let rendered_tensorized (census : Ir.C_syntax.mma_summary) =
  Ir.C_syntax.equal_tensorization census.Ir.C_syntax.tensorization Ir.C_syntax.Tensorized

(** Whether [f] was refused because the node it touched is placed [Local] — routine-scoped scratch
    whose values never reach a context buffer (gh-ocannl-599). *)
let refused_as_local f =
  try
    ignore (f ());
    false
  with Utils.User_error msg -> String.is_substring msg ~substring:"placed Local"

(** [optimize_and_execute] is {!optimize} followed by {!execute} under the same name, returning both
    the optimized record (for structural probes) and the values read back. Pass {!stored} in
    [~requests] for outputs in [~read], as for {!execute}. A case whose [~bindings] also have to be
    declared to the optimization as [~static_indices] calls {!optimize} and {!execute} separately:
    this helper's optimize half takes no [~static_indices]. *)
let optimize_and_execute ?ctx ?bindings ?launch ?fresh_zero ?requests ?locals ?never_virtual
    ?materialized ~name llc ~seed ~read =
  let o = optimize ?requests ?locals ?never_virtual ?materialized ~name llc in
  (o, execute ?ctx ?bindings ?launch ?fresh_zero ~name o ~seed ~read)

(** [execute_fp8 ~requests ~name ~raw ~out ~initial ?sched code] optimizes [code] against [raw]'s
    traced store, optionally applies [sched], links and runs on the selected backend with raw E5M2
    bytes seeded into [out] through [Ir.Ndarray.Fp8_nd] (bypassing host-codec canonicalization), and
    returns [(opt, bytes)]. The producer must grant observation before the seed upload can authorize
    [out] independently. *)
let execute_fp8 ~requests ~name ~raw ~out ~initial ?(sched = []) code =
  let seed =
    Bigarray.Array1.of_array Bigarray.Char Bigarray.C_layout (Array.map initial ~f:Char.of_int_exn)
    |> Bigarray.genarray_of_array1
  in
  let opt = optimize_scoped ~name ~requests ~raw code in
  let opt = if List.is_empty sched then opt else Ir.Schedule.apply sched opt in
  let ctx, routine = link ~name opt in
  let current = ref ctx in
  let result =
    Context_test.owning
      (fun () -> !current)
      (fun () ->
        if not (Tn.Placements.is_observed_lineage (Context.placements ctx) out) then
          invalid_arg "Ll_test.execute_fp8: the producing compile must observe out";
        current := Context.from_host !current out (Ir.Ndarray.Fp8_nd seed);
        current := Context.run !current routine;
        Context.to_host !current out)
  in
  let bytes =
    match result with
    | Ir.Ndarray.Fp8_nd arr ->
        let arr = Bigarray.array1_of_genarray arr in
        Array.init (Array.length initial) ~f:(fun j -> Char.to_int arr.{j})
    | _ -> failwith "Ll_test.execute_fp8: expected FP8 storage"
  in
  (opt, bytes)

(** [merge_buffer_ctx ~src values] is a fresh context on the selected backend whose merge buffer
    holds [values] for [src]: seeds [src] on a temporary source context via {!Context.set_values},
    copies it into a fresh destination context's merge buffer with [~into_merge_buffer:Copy],
    synchronizes the destination so the transfer finishes before releasing the temporary source
    context, and returns the destination context.

    Ownership: transfers ownership of the returned destination root context to the caller, which
    must release it via {!Context.release} (after releasing any children compiled from it). Prefer
    {!with_merge_buffer_ctx} for scoped use. *)
let merge_buffer_ctx ~(src : Tn.t) (values : float array) =
  let dst = ref None in
  let release_dst_quietly () = Option.iter !dst ~f:Context_test.release_quietly in
  try
    let src_ctx = ref (Context.auto ()) in
    Context_test.owning
      (fun () -> !src_ctx)
      (fun () ->
        src_ctx := Context.set_values !src_ctx src values;
        let d = Context.auto () in
        dst := Some d;
        let d = Context.copy ~into_merge_buffer:Copy ~src:!src_ctx ~dst:d src in
        dst := Some d;
        Context.sync d);
    Option.value_exn !dst
  with exn ->
    let bt = Stdlib.Printexc.get_raw_backtrace () in
    release_dst_quietly ();
    Stdlib.Printexc.raise_with_backtrace exn bt

(** Scoped {!merge_buffer_ctx}: creates a fresh context holding [values] in its merge buffer for
    [src], passes it to [f], and releases it on return or raise. *)
let with_merge_buffer_ctx ~(src : Tn.t) (values : float array) f =
  let dst = merge_buffer_ctx ~src values in
  Context_test.owning (fun () -> dst) (fun () -> f dst)

(** The value seeded into cells no writer is supposed to cover: distinct from every producer value
    the builders above generate, and from the zero-init. *)
let sentinel = -1.

(** [blank n] is [n] cells of {!sentinel}. *)
let blank n = Array.create ~len:n sentinel

(** Whether two value arrays match elementwise within [tol] (and have the same length). *)
let close ?(tol = 1e-5) ?what_ran values expected =
  (Array.is_empty values && Array.is_empty expected)
  || Verdict.within ~difference_only:true ?what_ran "Ll_test.close" values expected ~tol:(fun _ ->
      tol)

(** [same got expected] is {!close} over the list {!execute} returns. Raises if the lists differ in
    length — a mismatched [~read] is a test bug, not a failed assertion. Failures name the
    zero-based readback index. *)
let same ?tol got expected =
  List.for_alli (List.zip_exn got expected) ~f:(fun i (got, expected) ->
      close ?tol ~what_ran:(Printf.sprintf "readback %d" i) got expected)

(** {1 Interpreting}

    An evaluator of hand-built and optimized {!Ir.Low_level.t}, for a test that has to run far more
    programs than it could compile: a compiled routine costs on the order of a hundred milliseconds
    and an {!optimize} tens of microseconds (gh-ocannl-1964). It is a test instrument, never the
    system under test, so a test leaning on it holds it to a real backend on a sample of what it
    evaluates, and to a reference that does not go through it
    ([test/operations/virtual_inliner_oracle.ml] does both).

    Values are f64: nothing here narrows to a node's storage precision, so a program it evaluates
    keeps its values exact in that precision. Every {!Ir.Ops} operation goes through
    [Ops.interpret_*]; only [Where] is evaluated here, lazily, condition first, because a guarded
    replay's discarded arm can index outside the node ([Low_level.instantiate_computations]'s
    comment on the then-arm), and a projection evaluates only the operand it selects, the one
    codegen renders.

    Codegen renders a short-circuiting [Where]'s arm scopes under its condition
    ([C_syntax.pp_local_defs], gh-ocannl-2145), as the lazy evaluation skips them, but a backend
    blending a value select ([Low_level.speculable_select]: cc and HIP at a float precision)
    evaluates its discarded arm too; scope purity makes that unobservable in value, not in the
    addresses it touches. [~strict:true] models the addresses: where a [Where] the blend admits
    discards an arm, the arm runs as a PROBE, every access bounds-checked and nothing else -- a cell
    the probe reads unwritten, or a local it reads unassigned, is the garbage a backend discards,
    the probe writes no node, and the locals are restored after it, so the lazy run's values are
    unchanged. It does not model the ORDER [pp_local_defs] emits definitions in (purity makes it
    value-neutral, and a copy of it would be one more emitter to keep in step). A gate's operands
    are evaluated whole, as its hoisted definitions run.

    What a compiled run would answer with a garbage value, an undeclared identifier or a silent read
    of a neighbouring cell, this raises {!Interp_fault} on: an access outside the node, a read of a
    local with no assignment, a read of a cell of a node given no entries and not yet written, and a
    constructor it does not evaluate; under [~strict:true], also an access outside the node by the
    discarded arm of a select a backend may blend. *)

exception Interp_fault of string

let interp_fault fmt = Printf.ksprintf (fun msg -> raise (Interp_fault msg)) fmt

(** [interp_memory entries] is a store holding a copy of each array of [entries], the cells each
    node starts from. A node it does not name appears at its first write, with every other cell
    unwritten. *)
let interp_memory (entries : (Tn.t * float array) list) =
  let memory = Hashtbl.create (module Tn) in
  List.iter entries ~f:(fun (tn, cells) -> Hashtbl.set memory ~key:tn ~data:(Array.copy cells));
  memory

(** [interpret ?launch ?strict ?merge_inputs memory llc] runs [llc] over [memory], in place.
    [~launch] gives each launch parameter the code mentions its value, as {!run}'s does. A second
    call on the same [memory] sees what the first left in the nodes, and none of its locals: a
    routine's locals are its own. An unwritten cell is NaN, so a program computing a NaN reads as an
    unwritten cell; the callers' values stay finite by construction. [~strict] (default [false])
    adds the blended-arm probe above. [~merge_inputs] supplies separate read-only merge-buffer
    arrays keyed by node for [LL.Get_merge_buffer]: a merge read of a node not listed raises
    {!Interp_fault}, and a merge read of a node the program also writes reads the merge buffer
    rather than [memory].

    [LL.Scan_loop] evaluates all carried [init]s in the enclosing environment before binding any
    carried local, runs [body] for [index] over [from_ .. to_] ([Forward]) or [to_ .. from_]
    ([Backward]) with every [c.next] cleared before each iteration, rotates all [c.prev <- c.next]
    simultaneously after [body], and clears every carried id on exit. It raises {!Interp_fault} on
    an empty range ([to_ < from_]), duplicate or already-bound carried ids, a read of an unassigned
    [c.next], or a read of carried state after the scan; static well-formedness (virtual state node,
    read-only [prev], single top-level [next] write, no [Staged_compilation]) remains
    {!Ir.Low_level.validate_scan_loops}'s contract. *)
let interpret ?(launch = []) ?(strict = false) ?(merge_inputs = []) memory (llc : LL.t) =
  let cells tn =
    Hashtbl.find_or_add memory tn ~default:(fun () -> Array.create ~len:(Tn.num_elems tn) Float.nan)
  in
  let merge_memory = Hashtbl.create (module Tn) in
  List.iter merge_inputs ~f:(fun (tn, vs) ->
      if Hashtbl.mem merge_memory tn then
        invalid_arg
          (Stdlib.Format.asprintf "Ll_test.interpret: duplicate ~merge_inputs entry for %a"
             Tn.Debug_name.pp (Tn.debug_name tn));
      let expected = Tn.num_elems tn in
      if Array.length vs <> expected then
        invalid_arg
          (Stdlib.Format.asprintf
             "Ll_test.interpret: ~merge_inputs entry for %a has %d elements, expected %d"
             Tn.Debug_name.pp (Tn.debug_name tn) (Array.length vs) expected);
      Hashtbl.set merge_memory ~key:tn ~data:(Array.copy vs));
  let locals = Hashtbl.create (module LL.Scope_id) in
  (* Inside a probe: accesses are checked, values are whatever a backend would discard. *)
  let probing = ref false in
  let env_of launch =
    List.fold launch
      ~init:(Map.empty (module Idx.Symbol))
      ~f:(fun env ((sym : Idx.static_symbol), v) -> Map.set env ~key:sym.Idx.static_symbol ~data:v)
  in
  let index env (idx : Idx.axis_index) =
    let symbol s =
      match Map.find env s with
      | Some v -> v
      | None -> interp_fault "symbol %s is bound by no loop" (Idx.symbol_ident s)
    in
    match idx with
    | Idx.Fixed_idx i -> i
    | Idx.Iterator s -> symbol s
    | Idx.Affine { symbols; offset } ->
        List.fold symbols ~init:offset ~f:(fun acc (coeff, s) -> acc + (coeff * symbol s))
    | Idx.Sub_axis -> 0
    | Idx.Concat _ -> interp_fault "a Concat index"
  in
  let label_name tn = Stdlib.Format.asprintf "%a" Tn.pp_label_name tn in
  let offset env tn idcs =
    let dims = Tn.dims_array tn in
    if Idx.Index_vec.length idcs <> Array.length dims then
      interp_fault "%d indices of the %d-axis node %s" (Idx.Index_vec.length idcs)
        (Array.length dims) (label_name tn);
    let off, _ =
      Idx.Index_vec.foldi idcs
        ~init:(0, Tn.num_elems tn)
        ~f:(fun ax (off, stride) idx ->
          let stride = stride / dims.(ax) in
          (off + (index env idx * stride), stride))
    in
    if off < 0 || off >= Tn.num_elems tn then
      interp_fault "offset %d outside the %d cells of %s" off (Tn.num_elems tn) (label_name tn);
    off
  in
  let local id =
    match Hashtbl.find locals id with
    | Some (Some v) -> v
    | (None | Some None) when !probing -> 0.
    | None | Some None ->
        interp_fault "a read of a local of %s with no assignment" (label_name id.LL.tn)
  in
  let rec stmt env : LL.t -> unit = function
    | LL.Noop | LL.Comment _ -> ()
    | LL.Seq (a, b) ->
        stmt env a;
        stmt env b
    | LL.For_loop { index; from_; to_; body; axis = _ } ->
        for i = from_ to to_ do
          stmt (Map.set env ~key:index ~data:i) body
        done
    | LL.Zero_out tn ->
        if not !probing then
          let c = cells tn in
          Array.fill c ~pos:0 ~len:(Array.length c) 0.
    | LL.Set { tn; idcs; llsc; debug = _ } ->
        let v = scalar env llsc in
        let off = offset env tn idcs in
        if not !probing then (cells tn).(off) <- v
    | LL.Set_local (id, llsc) -> Hashtbl.set locals ~key:id ~data:(Some (scalar env llsc))
    | LL.Declare_local { id; needs_init } ->
        Hashtbl.set locals ~key:id ~data:(if needs_init then Some 0. else None)
    | LL.If { cond = cond, _; body } -> if Float.(scalar env cond <> 0.) then stmt env body
    | LL.Scan_loop { index; from_; to_; direction; carried; body } ->
        if to_ < from_ then
          interp_fault "Scan_loop over %s has empty range %d..%d" (Idx.symbol_ident index) from_ to_;
        let ids = List.concat_map carried ~f:(fun c -> [ c.LL.prev; c.LL.next ]) in
        List.iteri ids ~f:(fun k id ->
            if List.mem (List.take ids k) id ~equal:LL.equal_scope_id then
              interp_fault "Scan_loop over %s has duplicate carried id for %s"
                (Idx.symbol_ident index) (label_name id.LL.tn);
            if Hashtbl.mem locals id then
              interp_fault "Scan_loop over %s reuses already-bound local of %s"
                (Idx.symbol_ident index) (label_name id.LL.tn));
        let inits = List.map carried ~f:(fun c -> (c.LL.prev, scalar env c.LL.init)) in
        let clear_carried () = List.iter ids ~f:(Hashtbl.remove locals) in
        Exn.protect ~finally:clear_carried ~f:(fun () ->
            List.iter inits ~f:(fun (prev, v) -> Hashtbl.set locals ~key:prev ~data:(Some v));
            let step i =
              List.iter carried ~f:(fun c -> Hashtbl.set locals ~key:c.LL.next ~data:None);
              stmt (Map.set env ~key:index ~data:i) body;
              let nexts = List.map carried ~f:(fun c -> (c.LL.prev, local c.LL.next)) in
              List.iter nexts ~f:(fun (prev, v) -> Hashtbl.set locals ~key:prev ~data:(Some v))
            in
            match direction with
            | LL.Forward ->
                for i = from_ to to_ do
                  step i
                done
            | LL.Backward ->
                for i = to_ downto from_ do
                  step i
                done)
    | LL.Set_dynamic _ -> interp_fault "a Set_dynamic"
    | LL.Set_from_vec _ -> interp_fault "a Set_from_vec"
    | LL.Tile_mma _ -> interp_fault "a Tile_mma"
    | LL.Workgroup_barrier -> interp_fault "a Workgroup_barrier"
    | LL.Staged_compilation _ -> interp_fault "a Staged_compilation"
  and read env tn idcs =
    let off = offset env tn idcs in
    let v = (cells tn).(off) in
    if Float.is_nan v && not !probing then
      interp_fault "a read of unwritten cell %d of %s" off (label_name tn);
    if Float.is_nan v then 0. else v
  and read_merge env tn idcs =
    match Hashtbl.find merge_memory tn with
    | None -> interp_fault "a Get_merge_buffer of %s with no ~merge_inputs entry" (label_name tn)
    | Some vs ->
        let off = offset env tn idcs in
        let v = vs.(off) in
        if Float.is_nan v && not !probing then
          interp_fault "a merge-buffer read of NaN cell %d of %s" off (label_name tn);
        if Float.is_nan v then 0. else v
  and scalar env : LL.scalar_t -> float = function
    | LL.Constant v -> v
    | LL.Embed_index idx -> Float.of_int (index env idx)
    | LL.Get (tn, idcs) -> read env tn idcs
    | LL.Get_dynamic { tn; idcs; dyn_axis; dyn_value = v, _ } ->
        (* Codegen casts the value to the index type, truncating, and uses it as the [dyn_axis]
           row. *)
        let row = Float.to_int (scalar env v) in
        read env tn (Idx.Index_vec.with_axis idcs dyn_axis (Idx.Fixed_idx row))
    | LL.Get_local id -> local id
    | LL.Local_scope { id; body; orig_indices = _; mint = _ } ->
        Hashtbl.set locals ~key:id ~data:None;
        stmt env body;
        local id
    | LL.Ternop (Ops.Where, (cond, _), ((a, _) as arm_a), ((b, _) as arm_b)) ->
        let taken, discarded = if Float.(scalar env cond <> 0.) then (a, b) else (b, a) in
        if strict && LL.speculable_select ~cond ~arms:[ arm_a; arm_b ] then probe env discarded;
        scalar env taken
    | LL.Ternop (op, (a, _), (b, _), (d, _)) ->
        Ops.interpret_ternop op (scalar env a) (scalar env b) (scalar env d)
    | LL.Binop (op, (a, _), (b, _)) -> (
        match Ops.binop_conditionality op with
        | Ops.Only_first -> scalar env a
        | Ops.Only_second -> scalar env b
        | Ops.Both_operands | Ops.Gated_second ->
            Ops.interpret_binop op (scalar env a) (scalar env b))
    | LL.Unop (op, (a, _)) -> Ops.interpret_unop op (scalar env a)
    | LL.Round_read _ -> interp_fault "a Round_read"
    | LL.Constant_bits _ -> interp_fault "a Constant_bits"
    | LL.Get_merge_buffer (tn, idcs) -> read_merge env tn idcs
  (* Evaluates a discarded arm a blending backend evaluates too, for its addresses alone (see
     [~strict]). *)
  and probe env discarded =
    let saved = Hashtbl.copy locals and was_probing = !probing in
    probing := true;
    let restore () =
      probing := was_probing;
      Hashtbl.clear locals;
      Hashtbl.iteri saved ~f:(fun ~key ~data -> Hashtbl.set locals ~key ~data)
    in
    match scalar env discarded with
    | _ -> restore ()
    | exception Interp_fault msg ->
        restore ();
        if was_probing then raise (Interp_fault msg)
        else interp_fault "the discarded arm of a blendable Where: %s" msg
  in
  stmt (env_of launch) llc

(** [scalar_fallbacks llc] is [llc] with each [Tile_mma] replaced by its scalar fallback, which
    computes the same cells: the form {!interpret} and [optimize] take. *)
let rec scalar_fallbacks (llc : LL.t) : LL.t =
  match llc with
  | LL.Tile_mma { fallback; _ } -> scalar_fallbacks fallback
  | _ -> LL.map_stmt_bodies ~stmt:scalar_fallbacks llc

(** {1 Claims}

    A hand-built-IR test reaches the claim surface the same way every other test does, by
    [open Verdict.Claims]: [p] for a named boolean, the quantified forms for a claim over a
    collection the walk derived (over an empty one, [p] applied to a [for_all] reads as a pass while
    checking nothing — gh-ocannl-729), and [p_all2] for the executed-parity form, whose two
    readbacks a placement regression empties TOGETHER (gh-ocannl-746). This module re-exported six
    of those names when [Verdict] had no open-able surface; the copy could only go stale against the
    original, and it did (gh-ocannl-815). *)

(** {1 Structural probes}

    Derived from {!Ir.Low_level.Access_fold} under its structural policy (every operand, dead loops,
    and [Tile_mma] fallbacks visited; [Local_scope] bodies controlled by [~in_scopes]). Statement
    and scalar descent lives in {!Ir.Low_level.Access_fold}, and write classification in
    {!Ir.Low_level.classify_statement}, so a new IR constructor is handled in the library once. *)

(* Internal helper shared by [walk] and [walk_scalar]. *)
let walk_access_fold ?on_set ?on_get ?on_binop ?on_ternop ?on_scope ?on_if ?on_stmt ?on_scalar
    ?on_exit ?(in_scopes = true) () =
  let open LL.Access_fold in
  let policy = { structural with local_scopes = (if in_scopes then Visit else Skip) } in
  let base = hooks () in
  let statement _ () (stmt : LL.t) =
    Option.iter on_stmt ~f:(fun f -> f stmt);
    Option.iter on_set ~f:(fun f ->
        match LL.classify_statement stmt with
        | LL.Zero_write tn | LL.Indexed_write (tn, _) | LL.Dynamic_write tn -> f tn
        | LL.Cooperative_write _ ->
            (* [Access_fold] descends into [Tile_mma]'s scalar [fallback], which writes [d] and
               reads [a]/[b] over the same tensor nodes; reporting the tile header's [d] here too
               would count every write of a tensorized nest twice. *)
            ()
        | LL.Benign | LL.Structural | LL.Local_write | LL.Local_decl | LL.Guard | LL.Scan
        | LL.Sync_effect | LL.Opaque_effect ->
            ());
    Option.iter on_if ~f:(fun f -> match stmt with LL.If { cond = c, _; _ } -> f c | _ -> ());
    Continue ()
  in
  let scalar _ () (s : LL.scalar_t) =
    Option.iter on_scalar ~f:(fun f -> f s);
    Option.iter (LL.direct_read s) ~f:(fun (tn, _, _) -> Option.iter on_get ~f:(fun f -> f tn));
    (match s with
    | LL.Local_scope { id; _ } -> Option.iter on_scope ~f:(fun f -> f id)
    | LL.Ternop (op, _, _, _) -> Option.iter on_ternop ~f:(fun f -> f op)
    | LL.Binop (op, _, _) -> Option.iter on_binop ~f:(fun f -> f op)
    | LL.Get _ | LL.Get_dynamic _ | LL.Constant _ | LL.Constant_bits _ | LL.Get_local _
    | LL.Embed_index _ | LL.Get_merge_buffer _ | LL.Round_read _ | LL.Unop _ ->
        ());
    Continue ()
  in
  let after_statement =
    match on_exit with None -> base.after_statement | Some f -> fun _ () stmt -> f stmt
  in
  (policy, { base with statement; scalar; after_statement })

(** The nodes [llc] keeps values under: those its array writes store to, and those backing the
    scalar locals it declares, which no tensor-node access names. Without duplicates. *)
let held_nodes llc =
  let accesses, effects = LL.affine_relations llc in
  List.filter_map accesses ~f:(fun a -> Option.some_if a.Ir.Affine.a_write a.a_tn)
  @ List.filter_map effects ~f:(fun e ->
      match e.Ir.Affine.e_kind with Ir.Affine.Local_declare l -> Some l.local_tn | _ -> None)
  |> List.dedup_and_sort ~compare:Tn.compare

(** [walk] over a statement via {!Ir.Low_level.Access_fold.fold}, with only the callbacks the caller
    cares about. [~in_scopes] (default [true]) controls whether [Local_scope] bodies are entered. *)
let walk ?on_set ?on_get ?on_binop ?on_ternop ?on_scope ?on_if ?on_stmt ?on_scalar ?on_exit
    ?in_scopes llc =
  let policy, hooks =
    walk_access_fold ?on_set ?on_get ?on_binop ?on_ternop ?on_scope ?on_if ?on_stmt ?on_scalar
      ?on_exit ?in_scopes ()
  in
  LL.Access_fold.fold ~policy ~hooks ~init:() llc

(** [walk_scalar] over a scalar expression via {!Ir.Low_level.Access_fold.fold_scalar}, likewise. *)
let walk_scalar ?on_set ?on_get ?on_binop ?on_ternop ?on_scope ?on_if ?on_stmt ?on_scalar ?on_exit
    ?in_scopes s =
  let policy, hooks =
    walk_access_fold ?on_set ?on_get ?on_binop ?on_ternop ?on_scope ?on_if ?on_stmt ?on_scalar
      ?on_exit ?in_scopes ()
  in
  LL.Access_fold.fold_scalar ~policy ~hooks ~init:() s

(** {2 Node substitution}

    [substitute ~from ~to_ llc] is [llc] with the tensor node [to_] in place of [from] everywhere
    the IR names a node: the targets of [Set] / [Set_dynamic] / [Set_from_vec] / [Zero_out], the
    reads of [Get] / [Get_dynamic] / [Get_merge_buffer], the operands of a [Tile_mma] and its
    fallback, and every scope id ([Declare_local], [Set_local], [Get_local], [Local_scope], a
    [Scan_loop]'s carried pair) whose node is [from] -- the scope number is kept, so a scope over
    [from] becomes the same-numbered scope over [to_]. Everything else is rebuilt unchanged, debug
    strings included; [Staged_compilation] is opaque source text, so a node it spells is not
    reached.

    What it is for: an END-TO-END negative control for a recognizer that should know a node by its
    identity (gh-ocannl-1721, gh-ocannl-1722). Substituting a look-alike -- a node minted with the
    real one's namespace, label, precision and shape -- for the real node in lowered IR gives a
    program every public field of which still says "this is the tile", so a recognizer that reads
    those fields is fooled and one that checks identity is not. A classifier probed on the
    look-alike alone tests the predicate; this tests the transform that consults it. The records an
    {!Ir.Low_level.optimized} carries beside the code ([traced_store], the identity sets) are the
    caller's to carry over or not: leaving them naming [from] is the point of the control. *)
let substitute ~(from : Tn.t) ~(to_ : Tn.t) (llc : LL.t) : LL.t =
  let node tn = if Tn.equal tn from then to_ else tn in
  let scope (id : LL.scope_id) : LL.scope_id = { id with tn = node id.tn } in
  (* Each node renames what it names itself; the maps rename its children. *)
  let rec stmt (llc : LL.t) : LL.t =
    let llc =
      match llc with
      | LL.Zero_out tn -> LL.Zero_out (node tn)
      | LL.Set s -> LL.Set { s with tn = node s.tn }
      | LL.Set_dynamic s -> LL.Set_dynamic { s with tn = node s.tn }
      | LL.Set_from_vec s -> LL.Set_from_vec { s with tn = node s.tn }
      | LL.Set_local (id, v) -> LL.Set_local (scope id, v)
      | LL.Declare_local d -> LL.Declare_local { d with id = scope d.id }
      | LL.Scan_loop s ->
          let carried =
            List.map s.carried ~f:(fun (c : LL.carried) : LL.carried ->
                { c with prev = scope c.prev; next = scope c.next })
          in
          LL.Scan_loop { s with carried }
      | LL.Tile_mma t ->
          let operand (tn, idcs) = (node tn, idcs) in
          LL.Tile_mma { t with d = operand t.d; a = operand t.a; b = operand t.b }
      | LL.Noop | LL.Comment _ | LL.Staged_compilation _ | LL.Workgroup_barrier | LL.Seq _
      | LL.For_loop _ | LL.If _ ->
          llc
    in
    LL.map_stmt_children ~stmt ~scalar llc
  and read (r : LL.read) : LL.read =
    let r =
      match r with
      | LL.Read_local id -> LL.Read_local (scope id)
      | LL.Read_get (tn, idcs) -> LL.Read_get (node tn, idcs)
      | LL.Read_merge_buffer (tn, idcs) -> LL.Read_merge_buffer (node tn, idcs)
      | LL.Read_get_dynamic g -> LL.Read_get_dynamic { g with tn = node g.tn }
      | LL.Read_local_scope l -> LL.Read_local_scope { l with id = scope l.id }
      | LL.Read_constant _ | LL.Read_constant_bits _ | LL.Read_round _ -> r
    in
    LL.map_read_children ~stmt ~scalar ~read r
  and scalar (s : LL.scalar_t) : LL.scalar_t =
    let s =
      match s with
      | LL.Get_local id -> LL.Get_local (scope id)
      | LL.Get (tn, idcs) -> LL.Get (node tn, idcs)
      | LL.Get_merge_buffer (tn, idcs) -> LL.Get_merge_buffer (node tn, idcs)
      | LL.Get_dynamic g -> LL.Get_dynamic { g with tn = node g.tn }
      | LL.Local_scope l -> LL.Local_scope { l with id = scope l.id }
      | LL.Constant _ | LL.Constant_bits _ | LL.Embed_index _ | LL.Round_read _ | LL.Ternop _
      | LL.Binop _ | LL.Unop _ ->
          s
    in
    LL.map_scalar_children ~stmt ~scalar ~read s
  in
  stmt llc

(** [look_alike ~id tn] is a fresh node with [tn]'s namespace, label, storage precision, unpadded
    shape and padding, under the caller's [id]: every field a client can pass to [Tn.Create.node],
    so nothing but its identity (its [uid]) tells it from [tn]. The forgery {!substitute} plants. *)
let look_alike ~id (tn : Tn.t) =
  let padding = Tn.get_padding tn in
  let unpadded =
    match padding with
    | None -> Tn.dims_array tn
    | Some (margins, _) ->
        Array.map2_exn (Tn.dims_array tn) margins ~f:(fun d (m : Ops.axis_padding) ->
            d - m.left - m.right)
  in
  Tn.Create.node ~kind:(Tn.kind tn) ~zero_valid:tn.zero_valid ?slice_of:tn.slice_of
    ~namespace:tn.Tn.namespace
    (Tn.Specified (Lazy.force tn.Tn.storage_prec))
    ~id ~label:tn.Tn.label
    ~unpadded_dims:(lazy unpadded)
    ~padding:(lazy padding)
    ()

(** [substitute_optimized ~from ~to_ o] is [o] with {!substitute} applied to its code, and [from]'s
    per-node records carried over to [to_] as well: its traced-store entry and its placement ([o] is
    untouched). What a transform reads off those records about the node is then what it read about
    [from], and the program differs from [o] by the node's IDENTITY alone. The identity sets
    ([simdgroup_fragments], [masked_fragments], ...) are left naming [from]: they are the records an
    identity-keyed recognizer consults, so a control enrols [to_] in one explicitly when it wants
    the positive arm. *)
let substitute_optimized ~(from : Tn.t) ~(to_ : Tn.t) (o : LL.optimized) : LL.optimized =
  let traced_store =
    match Map.find o.LL.traced_store from with
    | Some traced -> Map.set o.LL.traced_store ~key:to_ ~data:traced
    | None -> o.LL.traced_store
  in
  let optimize_ctx =
    match Tn.Placements.get o.LL.optimize_ctx.placements from with
    | Some (mode, provenance) -> LL.place o.LL.optimize_ctx to_ mode provenance
    | None -> o.LL.optimize_ctx
  in
  { o with llc = substitute ~from ~to_ o.LL.llc; traced_store; optimize_ctx }

let count f =
  let n = ref 0 in
  f (fun () -> Int.incr n);
  !n

(** How many setters (including [Zero_out]) of [tn] survive in the optimized form. *)
let count_set (o : LL.optimized) tn =
  count (fun bump -> walk o.LL.llc ~on_set:(fun t -> if Tn.equal t tn then bump ()))

(** How many array READS of [tn] survive — [0] is what "the producer was inlined" means. *)
let count_get (o : LL.optimized) tn =
  count (fun bump -> walk o.LL.llc ~on_get:(fun t -> if Tn.equal t tn then bump ()))

(** How many guarded statements ({!Ir.Low_level.If}) survive in the optimized form. A guard whose
    condition an interval proves is erased by [simplify_llc], so this counts the ones that still
    decide something at run time. *)
let count_if (o : LL.optimized) = count (fun bump -> walk o.LL.llc ~on_if:(fun _ -> bump ()))

(** How many [Where] ternops survive: the shape a virtualization equality/range guard renders as. *)
let count_where (o : LL.optimized) =
  count (fun bump -> walk o.LL.llc ~on_ternop:(function Ops.Where -> bump () | _ -> ()))

(** [(wheres, cmples, cmplts)] in the optimized form. A range guard emitted by unit-coefficient
    solving renders as [Where (Mul (Cmple _, Cmplt _), value, Get_local)] — one comparison shape per
    role, a non-strict lower bound and a strict upper bound — whereas a pure structural affine match
    introduces none of the three. *)
let count_guard_ops (o : LL.optimized) =
  let wh = ref 0 and le = ref 0 and lt = ref 0 in
  walk o.LL.llc
    ~on_ternop:(function Ops.Where -> Int.incr wh | _ -> ())
    ~on_binop:(function Ops.Cmple -> Int.incr le | Ops.Cmplt -> Int.incr lt | _ -> ());
  (!wh, !le, !lt)

(** How many [Local_scope]s a RAW statement carries, nested ones included — [0] after
    [hoist_cross_statement_cse] lifted a shared body out of its users. Takes a statement rather than
    an [optimized] record, because the passes it observes are run directly. *)
let count_scopes (llc : LL.t) = count (fun bump -> walk llc ~on_scope:(fun _ -> bump ()))

(** {2 Counting a raw statement}

    The counters above take an [optimized] record, which is what a virtualization test holds. A test
    of a pass called directly ([simplify_llc], [Schedule.apply]) holds a bare {!Ir.Low_level.t}, and
    counts whatever shape its case is about — so these take a predicate rather than naming one
    construct, and both walk the same traversal above. *)

(** How many statements satisfy [f]. *)
let count_stmt ?in_scopes ~f (llc : LL.t) =
  count (fun bump -> walk ?in_scopes llc ~on_stmt:(fun s -> if f s then bump ()))

(** How many scalar expressions satisfy [f], including those inside statement positions. *)
let count_scalar ?in_scopes ~f (llc : LL.t) =
  count (fun bump -> walk ?in_scopes llc ~on_scalar:(fun s -> if f s then bump ()))

(** [census llc] is [(ifs, wheres, loops)] of a raw statement: guarded statements, [Where] ternops,
    and [For_loop]s. The three a schedule transform's structural pin is usually about. *)
let census (llc : LL.t) =
  let ifs = ref 0 and wheres = ref 0 and loops = ref 0 in
  walk llc
    ~on_stmt:(function LL.If _ -> Int.incr ifs | LL.For_loop _ -> Int.incr loops | _ -> ())
    ~on_ternop:(function Ops.Where -> Int.incr wheres | _ -> ());
  (!ifs, !wheres, !loops)

(** {1 Loop queries}

    Locating a loop in an optimized or scheduled nest is the other thing every such test writes for
    itself, and the two ways it goes wrong are not visible in the result: a walk that stops at
    statement positions misses the loops an accumulation mints inside a [Local_scope], and a
    first-match on extent alone silently picks an initialization loop that happens to share the
    extent of the reduction nest one axis out (gh-ocannl-608). Both are decided once here: the scope
    descent by {!walk}'s [~in_scopes] (forwarded to {!Ir.Low_level.Access_fold}'s [local_scopes]
    policy), the disambiguation by making the enclosing loops part of what a query sees. *)

type loop_site = {
  ls_index : Idx.symbol;  (** The symbol the loop binds. *)
  ls_extent : int;  (** [to_ - from_ + 1], the iteration count. *)
  ls_stmt : LL.t;  (** The [For_loop] statement itself, as a standalone routine. *)
  ls_ancestors : loop_site list;
      (** The loops enclosing it, innermost first — what tells a reduction nest from an
          initialization loop of the same extent. *)
}

(** Every [For_loop], in preorder, with its enclosing loops. Derived from {!walk} via its [~on_exit]
    hook, so a new IR constructor is still handled once in {!Ir.Low_level.Access_fold}. *)
let loop_sites ?in_scopes (llc : LL.t) : loop_site list =
  let stack = ref [] and found = ref [] in
  walk ?in_scopes llc
    ~on_stmt:(fun s ->
      match s with
      | LL.For_loop { index; from_; to_; _ } ->
          let site =
            { ls_index = index; ls_extent = to_ - from_ + 1; ls_stmt = s; ls_ancestors = !stack }
          in
          found := site :: !found;
          stack := site :: !stack
      | _ -> ())
    ~on_exit:(fun s -> match s with LL.For_loop _ -> stack := List.tl_exn !stack | _ -> ());
  List.rev !found

(** The first loop (in preorder) satisfying [f]. *)
let find_loop ?in_scopes ~f llc = List.find (loop_sites ?in_scopes llc) ~f

(** The first loop with the given iteration count, as the symbol it binds. Prefer {!find_nest} where
    an initialization loop can share the extent: this answers "some loop of that extent", which is
    the weaker question. *)
let find_loop_with_extent ?in_scopes ~n llc =
  Option.map (find_loop ?in_scopes ~f:(fun s -> s.ls_extent = n) llc) ~f:(fun s -> s.ls_index)

(** The first loop of extent [inner_n] enclosed by one of extent [outer_n], as the pair of symbols
    (outer, inner) — the reduction nest of a pooling forward, past the initialization loop over the
    same extent. The outer is the {e innermost} enclosing loop of that extent. *)
let find_nest ?in_scopes ~outer_n ~inner_n llc =
  List.find_map (loop_sites ?in_scopes llc) ~f:(fun site ->
      if site.ls_extent <> inner_n then None
      else
        Option.map
          (List.find site.ls_ancestors ~f:(fun a -> a.ls_extent = outer_n))
          ~f:(fun outer -> (outer.ls_index, site.ls_index)))

(** Whether any loop binds [sym]. With [~in_scopes:false], whether one does through statement
    positions alone. *)
let binds_loop ?in_scopes sym llc =
  List.exists (loop_sites ?in_scopes llc) ~f:(fun s -> Idx.equal_symbol s.ls_index sym)

(** How many loops bind [sym] — the copies a materializing [Unroll] leaves behind. *)
let count_loops ?in_scopes sym llc =
  List.count (loop_sites ?in_scopes llc) ~f:(fun s -> Idx.equal_symbol s.ls_index sym)

(** The first loop binding [sym], as a standalone routine: the slice of the code a first-match probe
    speaks for. *)
let first_binding ?in_scopes sym llc =
  Option.map
    (find_loop ?in_scopes ~f:(fun s -> Idx.equal_symbol s.ls_index sym) llc)
    ~f:(fun s -> s.ls_stmt)

(** The loop chain of each top-level statement of [llc], outermost first: the symbols of a
    [For_loop] and of each loop that is the {e only} statement of the body above it ([Noop]s and
    [Comment]s aside), seen through [If] guards. A body holding anything else ends the chain, and
    statements that open no loop contribute no chain. Each [Seq]-flattened top-level statement is
    its own nest, the shape a lowered routine has (gh-ocannl-1091).

    This is the question "which symbols bind the axes of the matmul nest" that schedule tests ask
    before writing a [Tile]/[Privatize] schedule: select the chain by its length
    ([List.length p = 3]). Unlike {!loop_sites} it answers only for perfect nests — an
    initialization loop sharing the nest's extent is a chain of its own, never an ancestor — and it
    does not descend into [Local_scope] bodies or a [Tile_mma]'s fallback. *)
let nest_paths (llc : LL.t) : Idx.symbol list list =
  let strip stmts = List.filter stmts ~f:(function LL.Noop | LL.Comment _ -> false | _ -> true) in
  let rec path (llc : LL.t) : Idx.symbol list =
    match llc with
    | LL.For_loop { index; body; _ } ->
        index :: (match strip (LL.flat_lines [ body ]) with [ single ] -> path single | _ -> [])
    | LL.If { body; _ } -> path body
    | _ -> []
  in
  List.filter_map (LL.flat_lines [ llc ]) ~f:(fun stmt ->
      match path stmt with [] -> None | p -> Some p)

(** The [is_complex] fact recorded for [tn] by the structural facts pass. *)
let is_complex (o : LL.optimized) tn = (Map.find_exn o.LL.traced_store tn).LL.is_complex

(** Whether the facts pass classified [tn] as read before written within the routine — hence a
    routine input whose incoming buffer contents must be preserved. *)
let read_before_write (o : LL.optimized) tn =
  (Map.find_exn o.LL.traced_store tn).LL.read_before_write

(** Whether [tn] carries no assignment in this routine. *)
let read_only (o : LL.optimized) tn = (Map.find_exn o.LL.traced_store tn).LL.read_only

(** {1 Tensorized-seed capability gates} *)

(** Whether the backend and configuration admit a tensorized matmul pipeline for a site with these
    operand and destination storage precisions (gh-ocannl-1115) — the gate a test puts on the
    PRESENCE of tensorized seeds, so that where the capability holds an absent seed is a failed
    claim, never a vacuous skip. A gate read off the seed list under test cannot fail on the seeding
    regression it exists to catch.

    The judgment is the seeder's own: {!Autotune.tensorized_capability_refutation}, the witness the
    family tree refutes its tensorized branch with (format tiles, lane width and routine logging on
    GPU; the register tiling's vector file, lanes, precision uniformity and routine logging on CPU).
    Nothing here restates it.

    [`Withheld] carries the skip's aggregation, derived rather than keyed on a backend name: when
    the refutation lifts under the permissive configuration — {!Ir.Numerics.t.tf32_matmuls} on,
    routine logging off — the missing capability is the run's choice ([`Environment]: CUDA at the
    repository default, any backend under routine logging), otherwise the backend's ([`Backend]:
    HIP's rocWMMA has no f32-input shape, cc no GPU tile). A vector file configured away
    ([cc_vector_bytes]) reads as [`Backend], since the permissive configuration cannot know the
    hardware's width.

    A test gated here declares the configuration the judgment reads beside [OCANNL_BACKEND] —
    [OCANNL_TF32_MATMULS], [OCANNL_PROFILE], [OCANNL_DEBUG_LOG_FROM_ROUTINES], [OCANNL_LOG_LEVEL],
    [OCANNL_CC_VECTOR_BYTES] — so a rerun under another configuration is not served a cached
    verdict. *)
let tensorized_capability ~is_gpu ~is_cpu ~(limits : Ir.Backend_intf.hardware_limits) ~a_prec
    ~b_prec ~d_prec =
  let refuted () =
    Option.is_some
      (Autotune.tensorized_capability_refutation ~is_gpu ~is_cpu ~limits ~a_prec ~b_prec ~d_prec)
  in
  if not (refuted ()) then `Advertised
  else
    let saved_policy = Ir.Numerics.get () in
    let saved_logging = Utils.settings.debug_log_from_routines in
    let lifted =
      Exn.protect
        ~finally:(fun () ->
          Ir.Numerics.set_policy saved_policy;
          Utils.settings.debug_log_from_routines <- saved_logging)
        ~f:(fun () ->
          Ir.Numerics.set_policy { saved_policy with Ir.Numerics.tf32_matmuls = true };
          Utils.settings.debug_log_from_routines <- false;
          not (refuted ()))
    in
    `Withheld (if lifted then `Environment else `Backend)

(** {!tensorized_capability} for a site whose operands are the nodes [a] and [b] and whose
    destination is [d], at their storage precisions. *)
let tensorized_matmul_capability ~is_gpu ~is_cpu ~limits ~a ~b ~d =
  let prec (tn : Tn.t) = Lazy.force tn.Tn.storage_prec in
  tensorized_capability ~is_gpu ~is_cpu ~limits ~a_prec:(prec a) ~b_prec:(prec b) ~d_prec:(prec d)

(** {1 Statement-level mma census claims}

    Which way each compiled [Tile_mma] went — a GPU intrinsic (either load path), the C backends'
    register tiling, or the lane-0 scalar fallback — is the routine's mma census to say
    ([Context.routine.mma], gh-ocannl-626), never the emitted text. The text cannot tell them apart:
    the fallback's [if (lane == 0)] guard also wraps the register tiling on the C backends, and a
    GPU source with no intrinsic spelling says nothing about a statement that rendered no guard for
    another reason (gh-ocannl-1283, gh-ocannl-1316). A structure claim reads the decision here and
    keeps a text pin only for what the text itself is about (a dialect's instruction, a geometry, a
    fence's placement), saying so at its site.

    {!rendered_tensorized} is the routine-level label ("did anything tensorize"); these are the
    statement-level forms over {!renderings}, each requiring at least one statement so a compile
    that emitted no [Tile_mma] cannot pass as "every statement did X" — except {!none_emitted},
    whose passing case IS the empty census. A failing claim names [what] and the census on stderr,
    where the golden does not look. *)

(** The census of one compile, in emission order. *)
let renderings (summary : Ir.C_syntax.mma_summary) = List.map summary.Ir.C_syntax.renderings ~f:snd

let census_string census = Sexp.to_string (List.sexp_of_t Ir.C_syntax.sexp_of_mma_rendering census)

(** The compile emitted at least one [Tile_mma] statement and [f] holds of every one of them. *)
let census_all ~what ~expected census ~f =
  let holds = (not (List.is_empty census)) && List.for_all census ~f in
  if not holds then
    Stdio.eprintf "%s: expected every Tile_mma statement to render %s, census %s\n%!" what expected
      (census_string census);
  holds

(** Every statement rendered as [rendering]. *)
let all_rendered ~what rendering census =
  census_all ~what
    ~expected:(Sexp.to_string (Ir.C_syntax.sexp_of_mma_rendering rendering))
    census
    ~f:(Ir.C_syntax.equal_mma_rendering rendering)

(** Every statement tensorized, by whichever emission the backend has: the GPU intrinsics (either
    load path) or the C backends' register tiling. *)
let all_tensorized ~what census =
  census_all ~what ~expected:"a tensorized emission" census ~f:Ir.C_syntax.is_tensorized_rendering

(** Every statement rendered the lane-0 scalar fallback. *)
let all_declined ~what census = all_rendered ~what Ir.C_syntax.Mma_scalar_fallback census

(** The compile emitted no [Tile_mma] statement at all: the schedule requested no tensorization (the
    GPU legs of a CPU-only [Tensorize] schedule). Emptiness is the passing case here. *)
let none_emitted ~what census =
  let holds = List.is_empty census in
  if not holds then
    Stdio.eprintf "%s: expected no Tile_mma statement, census %s\n%!" what (census_string census);
  holds

(** Whether [backend_name]'s backend, under [policy] (default: the ambient {!Ir.Numerics.get}
    policy), advertises a tensorized emission for these storage precisions:
    {!tensorized_capability}, the seeder's own judgment, so a structure claim gated here is gated on
    the backend's capability and never on the rendering under test. Pass [~policy] explicitly when
    evaluating a gate outside [Test_utils.with_policy] (gh-ocannl-2434) so the gate cannot silently
    read the wrong ambient policy. The stanza declares the configuration that judgment reads (see
    {!tensorized_capability}). *)
let advertised ?policy ~backend_name ~a_prec ~b_prec ~d_prec () =
  let check () =
    let is_gpu = Ir.Backend_intf.binds_hardware_grid (Context.backend_facts_of_name backend_name) in
    let limits = Context_test.with_auto_root Context.hardware_limits in
    match tensorized_capability ~is_gpu ~is_cpu:(not is_gpu) ~limits ~a_prec ~b_prec ~d_prec with
    | `Advertised -> true
    | `Withheld _ -> false
  in
  match policy with
  | None -> check ()
  | Some p ->
      let saved = Ir.Numerics.get () in
      Ir.Numerics.set_policy p;
      Exn.protect ~f:check ~finally:(fun () -> Ir.Numerics.set_policy saved)

(** Where a structure claim would accept either the intrinsic or the lane-0 fallback because the arm
    is device-dependent, a decline on a device that DOES advertise the tile used to pass as the
    "older device" alternative (gh-ocannl-1283). Read against the capability for the leg's storage
    precisions, the census takes that choice away: where the tile is advertised every statement must
    render tensorized, elsewhere every one the deliberate scalar fallback. *)
let census_agrees_with_capability ?policy ~backend_name ~what ~a_prec ~b_prec ~d_prec census =
  if advertised ?policy ~backend_name ~a_prec ~b_prec ~d_prec () then all_tensorized ~what census
  else all_declined ~what census

(** {1 The tuner's segmentation}

    A test that needs the autotuner's per-segment view — the fission segments its per-segment sketch
    candidates are seeded on and compile into — takes it from here (gh-ocannl-1483), never from a
    hand-rolled {!Ir.Schedule.fission_scheduled} call: every setting of the pipeline (promoted
    locals, the zero fold, the schedule-aware merge probes, the zero policy, the search's presets)
    is the tuner's own ({!Autotune.sketch_segmentation}, {!Autotune.tuner_fission}), so a setting
    the tuner changes reaches the test. A hand-rolled copy at no hardware limits and without
    promoted locals left [qkv_zero_init]'s routine-local product's folded zero a whole-node
    [Zero_out], and the leg passed on the code gh-ocannl-1453 fixed. *)

type tuner_target = { is_gpu : bool; is_cpu : bool; limits : Ir.Backend_intf.hardware_limits }
(** What the tuner reads off the compiling context to segment a routine. *)

(** The host's: the backend {!base_ctx} compiles on, classified as the tuner classifies it, and its
    hardware limits. *)
let host_target () =
  let ctx = Lazy.force base_ctx in
  let name = Context.backend_name ctx in
  {
    is_gpu = Ir.Backend_intf.binds_hardware_grid (Context.backend_facts_of_name name);
    is_cpu = Ir.Backend_intf.renders_on_host_pool (Context.backend_facts_of_name name);
    limits = Context.hardware_limits ctx;
  }

(** A GPU pipeline whatever the host, at [limits] (default {!Ir.Backend_intf.no_hardware_limits}):
    the cc-runnable premise of a GPU-gated mechanism's structural leg (gh-ocannl-1275). The zero
    policy still reads the configured [gpu_schedule_min_parallel]; a leg whose premise must not
    depend on it pins it for the process. *)
let synthetic_gpu ?(limits = Ir.Backend_intf.no_hardware_limits) () =
  { is_gpu = true; is_cpu = false; limits }

(** [tuner_segments o]: the segmentation the tuner's per-segment sketch candidates are enumerated
    under ({!Autotune.sketch_segmentation} at {!Autotune.tune}'s [`Search] presets), and its
    segments. [target] defaults to {!host_target}. *)
let tuner_segments ?target ?arity_cuts ?(static_indices = []) o =
  let t = match target with Some t -> t | None -> host_target () in
  Ir.Schedule.or_raise_transform
    (Autotune.sketch_segmentation ?arity_cuts ~presets:`Search ~is_gpu:t.is_gpu ~is_cpu:t.is_cpu
       ~limits:t.limits ~static_indices o)

(** {!tuner_segments} with the zero fold left out — the same pipeline and presets: the baseline a
    claim that the fold changes nothing else compares against. *)
let tuner_segments_unfolded ?target ?(static_indices = []) o =
  let t = match target with Some t -> t | None -> host_target () in
  Ir.Schedule.or_raise_transform
    (Autotune.tuner_fission ~fold_zeros:false ~is_gpu:t.is_gpu ~limits:t.limits
       ~preset:(fun seg ->
         Ok
           (Autotune.segment_preset ~presets:`Search ~is_gpu:t.is_gpu ~is_cpu:t.is_cpu
              ~limits:t.limits seg))
       ~static_indices o)

(** [tuner_replay ~plan ~schedule o]: [plan] applied to [o] in place as a per-segment sketch
    candidate compiles it ({!Autotune.tuner_fission_replay}): the [i]th segment gets
    [schedule i pre] where that is [Some], its kind's [`Search] preset otherwise. Raises
    {!Ir.Schedule_outcome.Cause_at} where [plan] does not fit [o] or a schedule does not apply. *)
let tuner_replay_result ?target ?(static_indices = []) ~plan ~schedule o =
  let t = match target with Some t -> t | None -> host_target () in
  Ir.Schedule.or_raise_transform
    (Autotune.tuner_replay_result ~plan
       ~schedule:(fun i pre -> Ok (schedule i pre))
       ~is_gpu:t.is_gpu ~limits:t.limits
       ~preset:(fun seg ->
         Ok
           (Autotune.segment_preset ~presets:`Search ~is_gpu:t.is_gpu ~is_cpu:t.is_cpu
              ~limits:t.limits seg))
       ~static_indices o)

let tuner_replay ?target ?static_indices ~plan ~schedule o =
  let r = tuner_replay_result ?target ?static_indices ~plan ~schedule o in
  (r.plan, r.tuples)

(** A [Context.compile ~kernels_transform] that compiles [o] as the tuner's per-segment candidates
    do: {!tuner_segments} derived from the routine the transform receives, then {!tuner_replay}ed on
    it under [schedule] (default: every segment its kind's preset), one kernel per segment. *)
let tuner_transform ?target ?arity_cuts ?static_indices ?(schedule = fun _ _ -> None) o =
  let plan, _ = tuner_segments ?target ?arity_cuts ?static_indices o in
  (tuner_replay_result ?target ?static_indices ~plan ~schedule o).scheduled

type seeded_census = {
  sketched : int;  (** Segments decided [Seeded_sketch]. *)
  sunk : int;  (** Segments decided [Seeded_sunk]. *)
  refined : int;  (** Default segments the plan replaced by finer pieces ([sp_refined]). *)
  split : (Ir.Tnode.t * int) list;  (** The split reductions' targets and block counts. *)
}
(** What a seeded untuned plan ({!Autotune.type-seeded_plan}) decides, counted. *)

(** [seeded_census plan], [None] where no plan was derived — the census a cc structural leg of a
    CUDA/HIP-gated seeding claim asserts (gh-ocannl-1626). The plan is host-side: derived with
    [~backend:"cuda"] on a lowering the host captured, it decides on every per-PR run what the
    device's untuned compile decides, where the executed claims are skipped off CUDA/HIP. *)
let seeded_census (plan : Autotune.seeded_plan option) =
  Option.map plan ~f:(fun (plan : Autotune.seeded_plan) ->
      let decisions = match plan.sp_segments with Some (_, ds) -> ds | None -> [] in
      let count f = List.count decisions ~f in
      {
        sketched = count (function Autotune.Seeded_sketch _ -> true | _ -> false);
        sunk = count (function Autotune.Seeded_sunk _ -> true | _ -> false);
        refined = plan.sp_refined;
        split = List.map plan.sp_split ~f:(fun (site, n) -> (site.Autotune.sr_target, n));
      })

(** [captured_lowering comp]: the optimized lowering a compile of [comp] on a fresh context hands
    its [lowered_transform], before any schedule -- what a structural leg segments or schedules
    under a synthetic target (gh-ocannl-1626). The compile itself ships the lowering unscheduled, so
    no GPU-scheduled code reaches the host's renderer. *)
let captured_lowering ?name comp =
  let captured = ref None in
  Context_test.with_auto_root (fun root ->
      let ctx, _routine =
        Context.compile ?name
          ~lowered_transform:(fun o ->
            captured := Some o;
            [ o ])
          root comp Ir.Indexing.Empty
      in
      Context.release ctx);
  Option.value_exn !captured

(** Every [If] of [llc] with the axis types of the loops enclosing it, outermost first, and the
    number of [Workgroup_barrier]s: the guards and barriers a shared-memory schedule leaves, read
    off the scheduled IR rather than a GPU dialect's spelling of it. *)
let guards_and_barriers llc =
  let open LL.Access_fold in
  let guards, barriers =
    fold ~policy:structural
      ~hooks:
        {
          (hooks ()) with
          statement =
            (fun ctx (guards, barriers) stmt ->
              match stmt with
              | LL.If _ ->
                  let axes = List.rev_filter_map ctx.loops ~f:(fun b -> b.axis) in
                  Continue (axes :: guards, barriers)
              | LL.Workgroup_barrier -> Continue (guards, barriers + 1)
              | _ -> Continue (guards, barriers));
        }
      ~init:([], 0) llc
  in
  (List.rev guards, barriers)

(** [tile_store_partitions ~tiles llc]: per store into a node of [tiles], in preorder, the number of
    [Workgroup] loops enclosing it and whether its index names every one of them -- a copy
    partitioned across the block's threads (gh-ocannl-1661), where a thread pinned to a
    representative value, or replicating the copy, leaves a workgroup symbol out of the index. *)
let tile_store_partitions ~tiles llc =
  let open LL.Access_fold in
  let names s (idx : Idx.axis_index) =
    match idx with
    | Idx.Iterator s' -> Idx.equal_symbol s s'
    | Idx.Affine { symbols; _ } -> List.exists symbols ~f:(fun (_, s') -> Idx.equal_symbol s s')
    | Idx.Concat _ | Idx.Fixed_idx _ | Idx.Sub_axis -> false
  in
  let stores =
    fold ~policy:structural
      ~hooks:
        {
          (hooks ()) with
          statement =
            (fun ctx stores stmt ->
              match stmt with
              | LL.Set { tn; idcs; _ } when Set.mem tiles tn ->
                  let wg =
                    List.filter_map ctx.loops ~f:(fun b ->
                        match b.axis with
                        | Some (LL.Workgroup | LL.Workgroup_reduce) -> Some b.index
                        | _ -> None)
                  in
                  Continue
                    (( List.length wg,
                       List.for_all wg ~f:(fun s -> Idx.Index_vec.exists idcs ~f:(names s)) )
                    :: stores)
              | _ -> Continue stores);
        }
      ~init:[] llc
  in
  List.rev stores

(* A shuffle-capable C dialect with barriers and shared declarations at 32-lane simdgroups. *)
module Gpu_like_config = struct
  include Ir.C_syntax.Pure_C_config (struct
    let procs = [||]
    let full_printf_support = true
  end)

  let warp_size = 32
  let barrier_syntax = Some "barrier();"
  let shared_decl_prefix = Some "shared "
end

(** The codegen capabilities [C_syntax.codegen_capabilities] derives for a shuffle-capable C dialect
    with barriers and workgroup-shared declarations at 32-lane simdgroups -- the premise of the lane
    all-reduce and warp-reduce partials estimates, derived by the code that derives the GPU
    backends' own. A structural leg judges a GPU schedule's workgroup-memory estimate and gate under
    them on every host (gh-ocannl-1626); nothing is rendered in this dialect. *)
let gpu_like_capabilities () = Ir.C_syntax.codegen_capabilities (module Gpu_like_config)

(** A stand-in 8x8x8 matrix unit with the given formats and no other hardware limits. *)
let mma_8x8x8_limits ?f16_wide_acc_scopes formats =
  let module BI = Ir.Backend_intf in
  let tile = (8, 8, 8) in
  let minimal = BI.minimal_mma_capability in
  {
    BI.no_hardware_limits with
    mma =
      Some
        {
          minimal with
          mma_tile = tile;
          mma_format_tiles = List.map formats ~f:(fun format -> (format, tile));
          mma_f16_wide_acc_scopes =
            Option.value f16_wide_acc_scopes ~default:minimal.mma_f16_wide_acc_scopes;
        };
  }

(** An f32 x f32 -> f32 tile for seeding tensorized GPU sketches on any host (gh-ocannl-1626). *)
let f32_mma_limits = mma_8x8x8_limits [ Ir.Backend_intf.(Mma_f32, Mma_f32, Mma_f32) ]

(** The f16 x f16 formats shared by the stand-ins with and without wide-accumulator scopes. *)
let f16_mma_formats =
  let open Ir.Backend_intf in
  [ (Mma_f16, Mma_f16, Mma_f16); (Mma_f16, Mma_f16, Mma_f32) ]

(** {!f32_mma_limits}' f16 twin: f16 x f16 tiles accumulating at f16 and at f32, 8x8x8, no wide-
    accumulator scope. The stand-in an f16 leg seeds its tensorized GPU sketches under on every host
    (gh-ocannl-1780): {!f32_mma_limits} advertises no f16 format, so under it an f16 site's
    tensorized capability is withheld and no tensorized seed is proposed. *)
let f16_mma_limits = mma_8x8x8_limits f16_mma_formats

(** The CUDA dialect without a device: {!Ir.Cuda_like_config}'s CUDA syntax, with no builtins and no
    extra identifier blacklist. It binds [blockIdx]/[threadIdx] registers and shuffles 32-lane
    warps, which is what makes a hardware-binding question answerable on a host. *)
module Cuda_like_syntax (Input : sig
  val procs : LL.t array
end) =
  Ir.Cuda_like_config.Make
    (struct
      include Ir.Cuda_like_config.Cuda

      let builtins = []
    end)
    (Input)

module Cuda_like_driver = Ir.C_syntax.Compile_driver (Cuda_like_syntax)

(** Stable legality facts for CUDA's binding dialect (binds [Grid]/[Workgroup], 32-lane warps,
    workgroup staging), derived once from {!Cuda_like_syntax} without a device. *)
let cuda_like_legality_facts () : Ir.Backend_intf.legality_facts =
  let module Syntax = Cuda_like_syntax (struct
    let procs = [||]
  end) in
  Ir.C_syntax.legality_facts (module Syntax)

(** Stable legality facts for pure-C CPU backends (no hardware bindings, [warp_size = 0]), derived
    once from {!Ir.C_syntax.Pure_C_config}. *)
let cc_legality_facts () : Ir.Backend_intf.legality_facts =
  let module Syntax = Ir.C_syntax.Pure_C_config (struct
    let procs = [||]
    let full_printf_support = true
  end) in
  Ir.C_syntax.legality_facts (module Syntax)

(** [cuda_like_binding_race ~name o]: the binding-race refusal {!Ir.Schedule.Validated.check} finds
    on [o] under {!cuda_like_legality_facts}, on any host -- without rendering or compiling
    (gh-ocannl-1780, gh-ocannl-1463). [None] where validation succeeds; any other violation raises
    [Invalid_argument] so a premise judged through this query cannot pass on an unrelated failure.
*)
let cuda_like_binding_race ?(bindings = Idx.Empty) ~name (o : LL.optimized) =
  let _ = (bindings, name) in
  match Ir.Schedule.Validated.check ~facts:(cuda_like_legality_facts ()) o with
  | Ok _ -> None
  | Error (Ir.Schedule.Hardware_binding_race _ as v) ->
      Some (Ir.Schedule.legality_violation_message v)
  | Error other -> invalid_arg (Ir.Schedule.legality_violation_message other)

(** Stand-in rated ceilings at no other hardware limit: 20 TFLOP/s and 900 GB/s. The envelope the
    analytic model ranks under ({!Autotune.model_default}'s early exit is a target without them), on
    a host whose own backend rates none (cc). *)
let rated_limits =
  {
    Ir.Backend_intf.no_hardware_limits with
    peak_flops = Some 2e13;
    peak_memory_bandwidth = Some 9e11;
  }

(** CUDA as the analytic model judges it, without a device: CUDA's backend facts, the codegen
    capabilities {!Cuda_like_syntax} derives, and [limits] (default {!rated_limits}). The target a
    structural leg hands {!Autotune.model_explain} and {!Autotune.model_pick} to check a CUDA/HIP
    model claim's premise on every host (gh-ocannl-1780). *)
let cuda_model_target ?(limits = rated_limits) () : Autotune.model_target =
  let module Syntax = Cuda_like_syntax (struct
    let procs = [||]
  end) in
  {
    mt_facts = Context.backend_facts_of_name "cuda";
    mt_limits = limits;
    mt_capabilities = Ir.C_syntax.codegen_capabilities (module Syntax);
  }

(** {1 Cross-reduction accumulator residency in emitted source}

    The persistent-fragment scopes a backend's fragment hook emits mark their reduction body with a
    begin/end comment pair, load the accumulator fragment once before it and store it once after it,
    and leave only update-only MMA steps inside (gh-ocannl-480). Parity cannot see the difference —
    the resident and the per-step forms are both correct — so these read the emitted source. The
    marker strings are the hooks' own emissions per dialect, in one table shared by every test that
    pins residency (gh-ocannl-1736 moved them here from [schedule_mma_matmul]). *)

type residency_markers = {
  frag_load : string;
  body_begin : string;
  body_end : string;
  frag_store : string;
  barrier : string;  (** The update step's trailing barrier, releasing the staged tiles. *)
}

(** The markers of [backend_name]'s fragment scope. [converted_d] names the wide-f16/wide-bf16 arms
    (HIP: gh-ocannl-789; Metal: gh-ocannl-837, staged through per-simdgroup scratch since
    gh-ocannl-2372; CUDA: gh-ocannl-925), where the accumulator array's element type is not the
    destination's. Metal keeps the fragment first in its store; the wmma backends put the
    destination pointer first. *)
let residency_markers ?(converted_d = false) ~backend_name () =
  let on name = String.is_substring backend_name ~substring:name in
  if on "metal" then
    {
      frag_load =
        (if converted_d then "__mma_dscr[__e] = (float)(__mma_dp"
         else "simdgroup_load(__mma_fragment_");
      body_begin = "/* simdgroup fragment reduction body begins */";
      body_end = "/* simdgroup fragment reduction body ends */";
      frag_store = (if converted_d then "(__e & 7)] = (" else "simdgroup_store(__mma_fragment_");
      barrier = "threadgroup_barrier(mem_flags::mem_threadgroup);";
    }
  else if on "hip" then
    {
      frag_load =
        (if converted_d then ".x[__ei] = (float)__mma_dp["
         else "rocwmma::load_matrix_sync(__mma_fragment_");
      body_begin = "/* rocwmma fragment reduction body begins */";
      body_end = "/* rocwmma fragment reduction body ends */";
      frag_store = (if converted_d then "] = (rocwmma::" else "rocwmma::store_matrix_sync(__mma_dp");
      barrier = "__syncthreads();";
    }
  else
    {
      frag_load =
        (if converted_d then ".x[__t] = __half2float(__mma_dp["
         else "nvcuda::wmma::load_matrix_sync(__mma_fragment_");
      body_begin = "/* wmma fragment reduction body begins */";
      body_end = "/* wmma fragment reduction body ends */";
      frag_store =
        (if converted_d then "= __float2half(__mma_fragment_"
         else "nvcuda::wmma::store_matrix_sync(__mma_dp");
      barrier = "__syncthreads();";
    }

(* One region's body, [beg, fin): update-only steps (the first one followed by the trailing
   barrier), and no fragment load or store of its own. *)
let residency_body_holds src m ~beg ~fin =
  let body = String.sub src ~pos:beg ~len:(fin - beg) in
  let update_has_trailing_barrier =
    match String.substr_index body ~pattern:"/* tile_mma fragment update" with
    | Some update_pos ->
        String.is_substring (String.drop_prefix body update_pos) ~substring:m.barrier
    | None -> false
  in
  (not (String.is_substring body ~substring:m.frag_load))
  && (not (String.is_substring body ~substring:m.frag_store))
  && update_has_trailing_barrier

(** [residency_holds src m]: the FIRST fragment scope of [src] is resident — its first fragment load
    precedes its body, its body holds update steps only, and its first store follows. *)
let residency_holds src m =
  match
    ( String.substr_index src ~pattern:m.frag_load,
      String.substr_index src ~pattern:m.body_begin,
      String.substr_index src ~pattern:m.body_end,
      String.substr_index src ~pattern:m.frag_store )
  with
  | Some load, Some beg, Some fin, Some store when load < beg && beg < fin && fin < store ->
      residency_body_holds src m ~beg ~fin
  | _ -> false

(** [resident_regions src m] is [Some r] when [src] holds [r >= 1] fragment scopes and EVERY one is
    resident with exactly one boundary load and one boundary store: the four markers occur [r] times
    each, interleaved as load < begin < end < store < next load, and each body holds update steps
    only. [None] otherwise — no scope, a marker count off, an extra boundary transfer, or a body
    that loads or stores the fragment. Stronger than {!residency_holds}, which reads the first
    occurrences only. *)
let resident_regions src m =
  let all pattern = String.substr_index_all src ~may_overlap:false ~pattern in
  let loads = all m.frag_load
  and begins = all m.body_begin
  and ends = all m.body_end
  and stores = all m.frag_store in
  let r = List.length begins in
  if r = 0 || List.length loads <> r || List.length ends <> r || List.length stores <> r then None
  else
    let rec ordered prev_store = function
      | [] -> true
      | (load, beg, fin, store) :: rest ->
          prev_store < load && load < beg && beg < fin && fin < store
          && residency_body_holds src m ~beg ~fin
          && ordered store rest
    in
    let regions =
      List.map3_exn (List.zip_exn loads begins) ends stores ~f:(fun (load, beg) fin store ->
          (load, beg, fin, store))
    in
    if ordered (-1) regions then Some r else None

(** [single_trip_loops ~loops llc]: [llc] with every [For_loop] whose index satisfies [loops] cut to
    its first iteration ([to_ = from_]), the rest of the code untouched. What it is for: code
    lowering never emits, such as a convolution whose every kernel-window loop is retained at one
    iteration (lowering drops extent-1 loops), where a recognizer or a transform must still be
    judged (gh-ocannl-1856). The cells the cut iterations wrote are no longer written; the caller
    owns what that means for its program. *)
let single_trip_loops ~(loops : Ir.Indexing.symbol -> bool) (llc : LL.t) : LL.t =
  let rec go (llc : LL.t) : LL.t =
    match llc with
    | For_loop ({ index; from_; _ } as fl) ->
        let to_ = if loops index then from_ else fl.to_ in
        LL.map_stmt_bodies ~stmt:go (For_loop { fl with to_ })
    (* Statement positions only: a tile's fallback and scope bodies inside scalars are kept. *)
    | Tile_mma _ -> llc
    | _ -> LL.map_stmt_bodies ~stmt:go llc
  in
  go llc

(** [pad_scratch_of ~base post]: the padded scratch tile [Schedule.contract_tensorized_accumulator]
    minted in [post] (an application of a schedule to [base]), if any — read structurally, never by
    label: a fresh member of [masked_fragments] in workgroup-shared memory beside a fresh persistent
    fragment ([simdgroup_fragments]); the statement site's single masked tile is shared too, but no
    persistent fragment wraps it (gh-ocannl-1736). Fresh means absent from [base]'s fragment sets.
    One reading for every test that pins the scratch tile (gh-ocannl-1856). *)
let pad_scratch_of ~(base : LL.optimized) (post : LL.optimized) : Tn.t option =
  let base_sets = Set.union base.LL.simdgroup_fragments base.LL.masked_fragments in
  let fresh set = Set.to_list (Set.diff set base_sets) in
  match
    ( fresh post.LL.simdgroup_fragments,
      List.filter (fresh post.LL.masked_fragments) ~f:(Set.mem post.LL.workgroup_shared) )
  with
  | _ :: _, [ tn ] -> Some tn
  | _ -> None

(** [charged_once summary tn ~m ~n]: whether {!Ir.Cost_model.analyze} charged [tn] exactly one whole
    [m x n] tile written and one read, at [tn]'s storage width — what a fresh accumulator fragment
    or scratch tile costs (gh-ocannl-1601, gh-ocannl-1856). [false] when [tn] is not charged at all.
*)
let charged_once (s : Ir.Cost_model.summary) (tn : Tn.t) ~m ~n =
  match List.Assoc.find s.Ir.Cost_model.per_node tn ~equal:Tn.equal with
  | Some fp ->
      fp.Ir.Cost_model.fp_read_bytes + fp.Ir.Cost_model.fp_write_bytes
      = 2 * m * n * Ir.Ops.prec_in_bytes (Lazy.force tn.Tn.storage_prec)
  | None -> false
