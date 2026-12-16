## The project: OCANNL

Read `AGENTS.md` in your worktree, then the notes matching your subsystem from
`docs/agent-notes.md` (your task section names the relevant notes). Those files own project rules
and backend facts; this part supplies OCANNL's commands to the shipped native-Claude common brief.
The common brief owns reservations, execution requests, waiting, review and hand-back. A refused
or failed batch is not readiness to commit or merge; follow its recovery path before continuing.

### Startup addition

Alongside the common brief's startup checks, run `command -v dune ocaml`, `dune --version` and
`ocaml -version`, and record the results in `@@SCR@@/startup.txt`. Check the versions against
`dune-project`'s Dune language and package dependency requirements, plus any toolchain constraint
in your task section. If the tools are missing from PATH, use `eval "$(opam env)"` in each shell
command and repeat the checks. Do not change the shared switch to satisfy a task: follow
AGENTS.md's dependency-pin guidance.

### Verification

- Treat an issue's premise as a claim to test at your base, particularly one filed from reading.
  Start with a reproducer; a finding that does not reproduce is a result to report with evidence.
  Follow AGENTS.md's testing rules for `Verdict`, discriminating producers and test placement.
- Scope runs with `tools/test-run.sh affected --since origin/@@MAIN@@`; `--referenced-only` is for
  mid-change iteration apart from the explicit first-tier prepush case below. Read the
  *Aliases and goldens* section of `docs/agent-notes/build-and-test.md` for the reach boundary,
  UNMAPPED/OFF-BUILD handling and variant aliases.
- Use the common brief's slot-and-wait wrapper for each batch. The runner command is
  `tools/test-run.sh run --targets-file <F> build -j 4`, or for one test,
  `tools/test-run.sh run build @test/operations/runtest-<name> -j 4`. Keep targets files in
  `@@SCR@@/`. Use `--cpu` on the slot only when the batch holds no GPU; AGENTS.md and the
  *GPU boxes: job caps and runtime refusals* notes own width limits and device-health refusals.
  Add `--short` on `fleet-worker.sh execution slot` before the `--` (never on
  `tools/test-run.sh`, which refuses it) for `dune fmt`, one-alias `runtest-*` runs,
  `@test/operations/scans` and a warm `dune build @check`; omit it for a worktree's first
  cold build, `slow-`/`train-` aliases and any full-suite or GPU-wide batch (short batches
  are ended at 1800 s).
- Before pushing, run `tools/test-run.sh prepush --since origin/@@MAIN@@ build -j 4`, then
  `dune build @check -j 4`, each slot-wrapped. If the default list is CROSS-CUTTING, run
  `tools/test-run.sh prepush --referenced-only --since origin/@@MAIN@@ build -j 4` for its first
  tier **only if narrow**, plus tests exercising the change, then inspect
  `tools/merge-build-check.sh --plan --base origin/@@MAIN@@` (re-plan after any head or base
  change). Automatic live-loop admission at the merge gate starts once this box's `ship-pr` sets
  both `SHIP_PR_MERGE_BASE_REF` and `SHIP_PR_MERGE_REFRESH` (lukstafi/ludics#1854); check which
  case holds from the plan's own line (`pr-review.sh merge-build --plan-only --base origin/@@MAIN@@
  --head HEAD` or `pr-review.sh merge`'s plan; `tools/merge-build-check.sh --plan --base` labels
  its loop line `--plan --base preview` so it never masks an older `ship-pr`):
  when `ship-pr` sets both and the `cc` loop is live and passing, the plan prints `live statement
  admits ...` and `ship-pr-merge-plan: admitted ... (loop=cc commit=... valid-until=...)`, so no
  full `cc` execution leg or manual waiver is needed (on a moved-base refresh, `SHIP_PR_MERGE_REFRESH=1`
  withholds the plan verdict so `ship-pr` runs the full build instead of `--compile-only`). Until
  the box's `ship-pr` sets both, the merge gate's plan prints `not admitting
  (SHIP_PR_MERGE_BASE_REF and SHIP_PR_MERGE_REFRESH not set (older ship-pr; requires owed-run
  record or waiver))` and `ship-pr-merge-plan: unadmitted ...`: follow the owed-record rule —
  within `wave-20261216-ocannl` (the wave authorized by the 2026-12-16 maintainer decision,
  https://github.com/ahrefs/ocannl/issues/2766#issuecomment-7765479374), when `--plan --base`
  confirms a complete, non-empty narrow first tier and a live passing loop, publish that waiver
  (`tools/owed-run.sh waive ...`), verified with `tools/owed-run.sh check <head sha> <need>...`;
  on any other wave with an older `ship-pr`, require the full `cc` owed-run record or a separately
  authorized waiver (build-and-test.md#the-owed-run-record).
  When the first tier is wide or empty, the list is INCOMPLETE, or no live passing `cc` loop
  qualifies (`--plan` prints `unadmitted` for `runtest`/`train-`), request the full suite as a cc
  execution leg on a CPU-only box (`env OCANNL_BACKEND=cc tools/test-run.sh run --expect-backend cc
  runtest -j 4`, or `build @runtest @train` / `build @test/training/train-<name>... -j 1` when
  `train-` aliases are reached; training targets take the two-hour default cap) on the final head. A fleet leg publishes
  the record on the execution box; verify with `tools/owed-run.sh check <head sha> <need>...` (for
  a local run or unpublished leg, see build-and-test.md#the-owed-run-record) and cite the run in
  the PR body.
  On a Mac, changes to `*.sh` reached by the harness census or a sweep-driver Dune rule always owe a
  [scoped Linux shell receipt](https://github.com/lukstafi/ocannl-staging/blob/master/docs/agent-notes/build-and-test.md#the-owed-run-record)
  independently of any live loop (`--plan` prints the leg command).
  If the first tier is itself CROSS-CUTTING, run the tests exercising the change and name them in
  the PR body beside that leg. Run applicable `slow-` aliases named from the full list: no per-PR
  job runs `@slow`. After your merge, `tools/owed-run.sh prune <the merged head sha>` deletes any
  record ref you published (build-and-test.md#the-owed-run-record).
  Follow the notes for `train-` members and shell harnesses; a long batch needs the common
  brief's execution request.
- Under the common brief's *Which green counts*, a comment edit to an OCANNL library `.ml` (or
  `.mli`) is an input of every test that links it.
- Select backend legs using AGENTS.md and the *Skip coverage* and *Codegen text inventory*
  sections of `docs/agent-notes/build-and-test.md`. A golden with a backend-skip branch needs
  a non-CPU leg before merge; value tests that run on every backend need those backend legs.
  Before changing code generation run the inventory alias named in AGENTS.md and follow both
  its text-golden and kernel-execution routes. When a task requires a base-vs-head corpus diff
  (`tools/codegen-corpus-diff.sh`, 20 to 50 minutes a leg, e.g. for a behaviour-preserving
  codegen refactor), launch it right after the common brief's pre-open rebase onto
  `origin/@@MAIN@@` and open the PR straight after. Use the task's assigned legs or request
  missing ones through the common brief; do not infer hardware coverage from a uniform golden.
  Pin the backend with `env OCANNL_BACKEND=<backend> tools/test-run.sh run --expect-backend
  <backend> ...` and record the backend and evidence for each leg in the PR body.
- For a change to `tensor/row.ml` or to constraint generation in `tensor/shape.ml`, run
  `tools/draw-pins-diff.sh --base origin/@@MAIN@@ --out @@SCR@@/<dir>` (a fresh directory) in a
  `--cpu` slot instead of hand-rolled probes, and paste its per-pin `SAME`/`DIFFERS` lines and
  closing `draw-pins-diff:` verdict in the PR body.
- Run `tools/test-run.sh run build @test/operations/scans -j 4` for the edit triggers listed in
  AGENTS.md. Keep one Dune process per worktree and library sources unchanged during a run.
  For measurements, read `benchmarks/README.md`'s *Measurement boxes* gate before requesting one.

### Formatting and committing

Follow AGENTS.md's *Format before the first push*: `dune fmt` as its own completed, slot-wrapped
step, then tests, then promotion using the project's promotion rules, and **last**
`tools/fmt-check.sh` in a CPU slot. Commit only after that batch's published status is zero, with
no edit between the check and commit, using the common brief's commit-gate form. Never pipe the
check or chain the commit after it with `;`. A failed gate requires a fix and another check.

AGENTS.md owns commit scope, per-commit compilation, co-author credit, ignored ppx expectations
and the changelog policy. For this native-Claude template the trailer is
`Co-Authored-By: <your own model name> <noreply@anthropic.com>`; credit your model, not the
coordinator's. Keep verification evidence in the PR body and issue comments as the common brief
requires.
