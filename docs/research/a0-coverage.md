# A0 · What the attention graph actually requires

The [workshop manuscript](../ocannl_workshop_article_human.md) gives two
attention contractions. Between them, softmax rewrites scores without
changing their conventional shape. Does adding those operations preserve
which shapes the *constraints* admit? The answer depends on the gap choices
of intermediate tensors.

Run `python3 -B docs/research/a0_coverage.py` at the repository root.
The [script](a0_coverage.py) constructs marked constraints and replays
certificates using the Python standard library. It uses the same input
family as the OCaml attention experiment. It does not call OCANNL.

## Translation

Each block has its own four parameter matrices and returns
`x + w_o * context`. The queries, keys and values come from three separate
matrix products sharing x, except in the controls with a separate value
source. The input has batch [3], [2,3] or [2,5,3], empty input row and
output [8]. The last batch axis is sequence length. Each parameter has
empty batch, as in `Tensor.param`. Its input and output are open. The next
block reads the previous residual directly, sharing all its variables.
There is **no output rank annotation**. Even the residual can grow.

| Operation | Generated comparisons per block |
|---|---:|
| Four compositions | 20 |
| Score and context contractions | 18 |
| Two heads, key width 4 and value width 3 | 3 |
| Residual addition | 6 |
| Raw total | 47 |
| Square root and division by the scale | 9 |
| Two reductions to a fixed index | 12 |
| Subtraction, exponential and final division | 15 |
| Full total | 83 |

The raw variant uses the scores directly. The full variant divides by
`sqrt (dim d)` and expands the default-temperature
[softmax](../../lib/nn_blocks.ml). The [generation rules](a0-generation.md)
give three port comparisons per pointwise operand and five per composition.
Both contractions use flat equations for every slot on all three ports.
For example, the pattern `... s | h d` denotes (ρ[s], ι, ◇[h,d]) with an
implicit input ellipsis ι shared with the key slot. The context contraction
uses fresh labels, including its own h. Sharing between contractions goes
through the intervening tensors. Each reduction gets fresh batch and output
row labels.

This translation targets a projection of the forward problem.

* Dimensions are positive default-basis atoms and the broadcast top.
  The three size setters become exact one-axis equations in that alphabet.
  The pinned sizes all exceed one. OCANNL's size-only constraint can also
  preserve a non-default basis outside this fragment.
* The embedded dimension has output [⊤] and otherwise empty rows. Fixed
  index 0 introduces a fresh axis with minimum width one, automatic in this
  alphabet. Its projection index is outside the shape problem.
* The graph starts with tensor ports. It omits random initialization,
  packed counters, gradient nodes, schemes, parameter diagnostics and
  closing actions. A pure witness certifies the given comparisons only.
  The experiment compares a hand translation with observed shapes. It
  does not establish equivalence with OCaml constraint generation.

## Two ways to close a shared graph

For each of the 24 combinations (raw or full, three batch shapes, depths
1, 2, 4 and 8), the script first takes the simultaneous least feasible
ranks and puts every marker at the start. It solves the resulting scalar
problem with [the bounded reference](a0_bounded.py). Independently, it
reconstructs the expected tensor shapes and supplies concrete slot
witnesses. Both certificates pass direct replay of the original graph.
Giving the score label h value 1 fails replay.

For one full block with batch [2,3], the second assignment has query and
key outputs [2,4], value and context outputs [2,3], scores and normalized
weights [2,3] | [3] → [2], and residual [2,3] | [] → [8]. All markers
are leading. The two reductions have input [⊤]. In the least-rank assignment
the query matrix can have **empty output**. The composition only requires
the query output [2,4] to refine the matrix output. A scalar can broadcast
there. This explains why the least-rank certificate alone says little
about the intended trainable parameters.

## Three changes to the value source

Hold x at batch [2,3]. Use a separate value source with the same feature
row [8].

* **[2,4]** changes the sequence length. The score contraction requires its
  key label to equal 3. The context contraction requires its key label
  to equal 4. Both contractions place that label on a rank-one input row.
  Along the intervening chain the input ranks can only increase, so every
  one must be one. The rigid 3 therefore propagates all the way to the 4.
  This is impossible even with unlimited rank in the other ports.
* **[7,3]** and **[2,5,3]** keep sequence length 3. In the raw graph the
  query and key force the penultimate score batch axis to 2. The context
  contraction shares that axis with the value, which demands 7 or 5.
  Neither choice works. In the full graph both admit a larger solution.

Write m = 7 or 5 respectively. Starting from the second certificate above,
change only the following batch rows and the corresponding local labels.

| Tensor | New batch |
|---|---|
| Exponential and sum | [2]◇[3] |
| Normalized weights, value and context | ◇[2,m,3] |
| Output projection | [2,m]◇[3] |
| Residual | ◇[2,m,2,3] |

The normalized weights insert the m axis into their two operands. At the
residual, the projection expands to [2,m,⊤,3] while x expands to [⊤,⊤,2,3].
Both fit. Returning just one of the exponential, sum or projection markers
to the start breaks replay while preserving every width. These placements
witness a difference between the declarative graphs. They require choices
that the production closing policy does not promise to find.

The negative test `suffix_conflict` keeps only scalar comparisons that every
placement must satisfy. Count k from the right, starting at one. A known
trailing axis is exact. The k-th axis inside a hole is shared across all
its occurrences whenever the rank lower bound guarantees that axis. For a
fixed hole rank we can also read through it to the leading flank. Skip
uncertain positions. Flat equality aligns these offsets in both directions.
A directional comparison aligns them only in the operand's explicit suffix
or when rank bounds force zero padding. Inconsistent scalar consequences
refute the store. Absence of a conflict proves nothing. The script checks
the wrong sequence length at every depth and batch shape too, always
obtaining the same rank bounds as the corresponding positive graph.

## Recovering a witness from a closing

For a generated store and a table of concrete tensor rows, `recover`
reconstructs the operation-local variables. It takes exactly the ports in
`visible_names(store)`, such as `0.scores.i` for the first score tensor's
input. Each supplied value is a pair of ground flanks in an
`a0_bounded.Row`. Literals, including the empty batch of each weight, are
already in the store. In the raw graph the normalization step is absent and
the context reads the scores directly.

Every local row variable occurs only in flat equations against visible
ports. Slice off the pattern's leading and trailing axes to recover the
middle word. Reject if a slot is too short or two uses demand different
words. Any marker realizes that word here, so choose a leading one.
With every row fixed, scalar saturation determines whether any label
assignment works. Finally replay against the original comparisons. The
script checks that this procedure recovers the concrete slot witnesses of
both the conventional and expanded solutions. It rejects a changed query
width and each independently reset marker in the expanded graphs.
