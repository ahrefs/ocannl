#!/usr/bin/env bash
# Evaluate ci.yml's actual matrix expressions and execute its commit guard, and
# read both workflows' triggers and guards: which jobs a pull request runs (two,
# the build matrix not among them), never a master push; ci-env.yml on every
# master push and per PR only for the opam inputs (gh-ocannl-1816).
# Also run the three depext-listing steps against hermetic opam/dpkg stubs.
# Requires only python3 and bash; run in CI's shell harness tier before opam setup.
# Boundary: read the current workflow expression/step dialect and tracked train
# aggregates; unsupported syntax fails closed. Execute only extracted step bodies
# with hermetic fixtures, not arbitrary YAML or commands hidden in actions/scripts.
# Step-order trace protection reads direct one-line dune commands only, including
# commands after the target build in its own step. Calls into scripts/actions
# (even scripts known to call dune) are outside this check; their bodies are not read.
# The harness shard check reads one literal JSON-list matrix axis with
# fail-fast disabled, and checks an unconditional step with direct env
# bindings and command. The harness-logs leg reads the three named steps of
# harness-legs-alone, their single-line if conditions and upload-artifact
# inputs, and executes the extracted checker and summary scripts against
# hermetic stubs. Expressions, extra axes, alternate YAML/command forms, and
# actions/upload-artifact's runtime implementation are outside this dialect.
# Step-key reading (`named_step` + `step_keys`) takes the complete step from
# `workflow_steps` through the next step or job, including intervening
# comments. In 4- or 6-space step lists it accepts only four line forms:
# blank or comment lines, values deeper than key indentation, unquoted
# `[A-Za-z_][A-Za-z0-9_-]*:` keys (colon at end of line or followed by a
# space) two spaces deeper than the list, and such a key after the first
# line's dash. Other lines (quoted keys, spaces before `:`, `? key`, flow
# mappings, extra list entries) fail closed with the offending line.
# Host-evidence comparisons ignore YAML comment lines outside literal run
# blocks. The depext comparison reads only the extracted run scripts.
# The census check reads the named steps in the build job and evaluates their
# single-line if conditions with explicit job status and baseline outcome.
# The census check excludes workflow scheduling and cache actions.
# The shard-balance job's closed guard is the first uncancelled scheduled attempt.
# The dispatch-schema, per_pr_only and windows_smoke_only checks read only
# `on.workflow_dispatch.inputs` (6-space input keys with 8-space
# `type:`/`default:`/`options:` fields), single-line job `if:` guards,
# `notify-triage-routine`'s folded `if: >-` guard, and every step of `run`
# (via `workflow_steps` + `step_keys` and single-line `if:` guards evaluated
# against the closed Windows step lists and named Dune providers' outcomes);
# other YAML shapes fail closed. Cache contents and opam are checked by
# the hosted Windows job.
# The shape-cross-check leg reads the shape-cross-check job's guard, its named
# test step's shell and OCANNL_SHAPE_SUBSTITUTION_CROSS_CHECK env binding, and
# executes the extracted script against hermetic opam/dune/test stubs in scratch
# (no real OCaml build or test binary is executed).
# The windows-helper leg reads the `run` job's `Check mingw64 curl DLL
# compatibility (Windows)` step (its literal Windows non-smoke guard,
# Git Bash `shell:`, and literal `run:` block; other step keys, alternate
# guard expressions, or unexpected `/usr/bin` / `/mingw64` paths fail closed),
# rewrites its `/usr/bin` and `/mingw64/bin` references to a scratch stub
# directory, and executes the extracted body against scratch git repos and
# hermetic opam/cygpath stubs (no Windows host, real opam/Cygwin root, or
# other Windows steps are executed).
# Named legs are independent; shared readers/setup run before each selected leg.
# The renamed-gate fixture reads only top-level literal `harness_leg_run 'name'
# run_contract` lines with lowercase, digit and hyphen names, and replaces one
# such gate and (in its control only) the literal Python refusal in a private copy.
# affected-reads: .github/workflows/ci-env.yml
# affected-reads: .github/workflows/gh-pages-api.yml --only '^depexts$'
# affected-reads: docs/agent-notes/build-and-test.md --only '^dispatch-guard$'
# affected-reads: tools/ci-failed-rules.sh --only '^host-evidence$'
# affected-reads: tools/ci-shard-shard.py tools/ci-shard-weigh.py tools/ci-shard-merge-weights.py tools/ci-shard-check-gap.py tools/dune_trace_csexp.py tools/dune_sexp.py
# ocannl-harness: standalone
# Usage: test/operations/ci_matrix.sh [--only REGEX|--list-legs|--keep|--help]
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
. "$root/scripts/harness-support.sh"
harness_args "$@"
harness_require python3
harness_scratch ci-matrix
cat >"$TMP/contracts.py" <<'PY'
import ast
import itertools
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time

source = Path(sys.argv[1]).read_text()


def field(text, name):
    match = re.search(r'^( +)' + re.escape(name) + r': >-\n', text, re.M)
    assert match, name
    indent = len(match[1])
    lines = text[match.end():].splitlines()
    content = list(itertools.takewhile(lambda line: len(line) - len(line.lstrip()) > indent, lines))
    return ' '.join(line.strip() for line in content)


def gh_format(template, *args):
    # GitHub's format(): {N} is the Nth argument, {{ and }} are literal braces.
    return re.sub(r'\{\{|\}\}|\{(\d+)\}',
                  lambda m: m[0][0] if m[1] is None else str(args[int(m[1])]), template)


def expression(value, event, windows=False, compiler='', *, expected_sha='', sha='',
               per_pr_only=False, windows_smoke_only=False, ref='', job_status='success',
               runner_os='', matrix_os='', matrix_compiler='', suite='', shard='',
               windows_opam_cache_hit='', windows_opam_cache_outcome='', opam_cache_hit='',
               windows_smoke_dune_outcome='', windows_full_dune_unpack='', windows_full_dune_install='',
               depexts_packages='', census_baseline='', census_save='',
               run_legs_outcome='', upload_artifact_url=''):
    # This is the workflow's small expression vocabulary, not a second matrix.
    # Parse and whitelist the translated AST so a new operator fails loudly.
    value = value.removeprefix('${{').removesuffix('}}').strip()
    tokens = re.findall(
        r"'(?:[^']*)'|github\.(?:event_name|sha|ref)|inputs\.[a-z_]+"
        r"|runner\.os|matrix\.(?:os|ocaml-compiler|suite|shard)"
        r"|steps\.windows-opam-cache\.(?:outputs\.cache-hit|outcome)"
        r"|steps\.(?:windows-smoke-dune|windows-opam-unpack|windows-opam-install)\.outcome"
        r"|steps\.opam-cache\.outputs\.cache-hit|steps\.depexts\.outputs\.packages"
        r"|steps\.census-baseline\.outcome|steps\.census-save\.outputs\.save"
        r"|steps\.run-legs\.outcome|steps\.upload-logs\.outputs\.artifact-url"
        r"|always\(\)|cancelled\(\)|failure\(\)|fromJSON|format|startsWith"
        r"|&&|\|\||!=|==|!|[(),]|\s+", value)
    assert ''.join(tokens) == value, value
    mapping = {'github.event_name': 'event', 'inputs.windows_only': 'windows',
               'inputs.windows_smoke_only': 'windows_smoke_only',
               'inputs.per_pr_only': 'per_pr_only',
               'inputs.ocaml_compiler': 'compiler', 'inputs.expected_sha': 'expected_sha',
               'github.sha': 'sha', 'github.ref': 'ref',
               'runner.os': 'runner_os', 'matrix.os': 'matrix_os',
               'matrix.ocaml-compiler': 'matrix_compiler', 'matrix.suite': 'suite',
               'matrix.shard': 'shard',
               'steps.windows-opam-cache.outputs.cache-hit': 'windows_opam_cache_hit',
               'steps.windows-opam-cache.outcome': 'windows_opam_cache_outcome',
               'steps.windows-smoke-dune.outcome': 'windows_smoke_dune_outcome',
               'steps.windows-opam-unpack.outcome': 'windows_full_dune_unpack',
               'steps.windows-opam-install.outcome': 'windows_full_dune_install',
               'steps.opam-cache.outputs.cache-hit': 'opam_cache_hit',
               'steps.depexts.outputs.packages': 'depexts_packages',
               'steps.census-baseline.outcome': 'census_baseline',
               'steps.census-save.outputs.save': 'census_save',
               'steps.run-legs.outcome': 'run_legs_outcome',
               'steps.upload-logs.outputs.artifact-url': 'upload_artifact_url',
               'always()': 'always', 'cancelled()': 'cancelled', 'failure()': 'failure',
               '&&': ' and ', '||': ' or ', '!': ' not '}
    translated = ''.join(mapping.get(token, token) for token in tokens).strip()
    tree = ast.parse(translated, mode='eval')
    permitted = (ast.Expression, ast.BoolOp, ast.And, ast.Or, ast.UnaryOp, ast.Not,
                 ast.Compare, ast.Eq, ast.NotEq, ast.Name, ast.Load, ast.Constant, ast.Call)
    assert all(isinstance(node, permitted) for node in ast.walk(tree)), translated
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            assert isinstance(node.func, ast.Name) and node.func.id in ('fromJSON', 'format', 'startsWith')
    # Actions supplies a success() check when no explicit status check is present.
    if job_status != 'success' and not any(fn in tokens for fn in ('always()', 'cancelled()', 'failure()')):
        return False
    return eval(compile(tree, '<workflow expression>', 'eval'), {'__builtins__': {}},
                dict(event=event, windows=windows, windows_smoke_only=windows_smoke_only,
                     per_pr_only=per_pr_only, compiler=compiler,
                     expected_sha=expected_sha, sha=sha, ref=ref,
                     runner_os=runner_os, matrix_os=matrix_os, matrix_compiler=matrix_compiler,
                     suite=suite, shard=shard,
                     windows_opam_cache_hit=windows_opam_cache_hit,
                     windows_opam_cache_outcome=windows_opam_cache_outcome,
                     windows_smoke_dune_outcome=windows_smoke_dune_outcome,
                     windows_full_dune_unpack=windows_full_dune_unpack,
                     windows_full_dune_install=windows_full_dune_install,
                     opam_cache_hit=opam_cache_hit, depexts_packages=depexts_packages,
                     census_baseline=census_baseline, census_save=census_save,
                     run_legs_outcome=run_legs_outcome, upload_artifact_url=upload_artifact_url,
                     always=True, cancelled=job_status == 'cancelled', failure=job_status == 'failure',
                     fromJSON=json.loads, format=gh_format,
                     startsWith=lambda s, p: str(s).startswith(str(p))))


def unfiltered_triggers(text, events, absent=()):
    # Documentation is compiler input now. Ask the actual workflow's event
    # blocks, rather than maintain a second list of selected documentation paths.
    trigger = text.split('\non:\n', 1)[1].split('\nconcurrency:', 1)[0]
    for event in absent:
        assert not re.search(r'^  ' + event + r':', trigger, re.M), event + ' trigger present'
    for event in events:
        blocks = re.findall(r'^  ' + event + r': *\n(.*?)(?=^  [a-z_]+:|\Z)',
                            trigger, re.M | re.S)
        assert len(blocks) == 1, event + ' trigger absent, repeated or unsupported'
        # Fail on unsupported fields/quoting rather than infer that an unread
        # paths filter is absent. The current trigger dialect is deliberately small.
        branches = None
        for line in blocks[0].splitlines():
            if not line.strip() or line.lstrip().startswith('#'):
                continue
            if event == 'push' and line == '    branches:':
                assert branches is None, 'repeated push branch selection'
                branches = []
            elif event == 'push' and branches is not None and re.fullmatch(r'      - .+', line):
                branches.append(line.strip().removeprefix('- '))
            else:
                raise AssertionError(event + ' trigger has an unsupported field: ' + line)
        assert event != 'push' or branches == ['master'], 'push selects %s, not master' % branches


def documentation_triggers(text):
    # The workflow runs per PR unfiltered (its two per-PR jobs are cheap, and
    # Markdown holds compiled examples) and never on a master push: a merge's
    # verdict is ci-env.yml's (gh-ocannl-1816).
    unfiltered_triggers(text, ('pull_request',), absent=('push',))



def job_keys(text):
    # Every line at the job-key indentation is a job ID GitHub accepts or a
    # refusal: a key this reader skipped would be a job it never compared.
    section = text.split('\njobs:\n', 1)[1]
    jobs = []
    for line in section.splitlines():
        if not line.strip() or line.lstrip().startswith('#') or line.startswith('   '):
            continue
        assert line.startswith('  '), 'a top-level key after jobs: is unsupported here: ' + line
        job = re.fullmatch(r'  ([A-Za-z_][A-Za-z0-9_-]*):', line)
        assert job, 'unsupported job key syntax: ' + line
        jobs.append(job[1])
    return jobs


def raw_jobs(text, event, windows=False, compiler='', windows_smoke_only=False):
    systems = expression(field(text, 'os'), event, windows, compiler,
                         windows_smoke_only=windows_smoke_only)
    compilers = expression(field(text, 'ocaml-compiler'), event, windows, compiler,
                           windows_smoke_only=windows_smoke_only)
    includes = expression(field(text, 'include'), event, windows, compiler,
                          windows_smoke_only=windows_smoke_only)
    match = re.search(r'^        suite:\n((?:          - .+\n)+)', text, re.M)
    assert match, 'suite'
    suites = [line.strip().removeprefix('- ') for line in match[1].splitlines()]
    jobs = [job + ('',) for job in itertools.product(systems, compilers, suites)]
    jobs += [(entry['os'], entry['ocaml-compiler'], entry['suite'], entry.get('shard', ''))
             for entry in includes]
    return jobs


def shard_balance_guard(guard):
    # This job waits on the matrix and still needs to see both build step records on a red run.
    expected = "${{ !cancelled() && github.event_name == 'schedule' && github.run_attempt == '1' }}"
    assert guard == expected, 'shard balance needs both jobs of the first scheduled attempt'


def matrix(text, event, windows=False, compiler='', per_pr_only=False, windows_smoke_only=False):
    jobs = raw_jobs(text, event, windows, compiler, windows_smoke_only=windows_smoke_only)
    # The build matrix carries a guard of its own: off the per-PR path, where
    # ship-pr's local merge build is the gate, and off a plain per_pr_only
    # dispatch. Where the guard does not select it, no job of the matrix runs,
    # whatever its expressions name.
    build = re.search(r'^  run:\n    if: (.*)$', text, re.M)
    assert build, 'the build matrix has no guard, so it runs per PR'
    if not expression(build[1], event, windows, compiler, per_pr_only=per_pr_only,
                      windows_smoke_only=windows_smoke_only):
        jobs = []
    # Every job but the matrix itself and the triage notifier (which runs
    # after all of them) is a side job the Windows fallback must skip: read
    # them from the workflow, so a new job that lacks the guard is refused.
    side = [job for job in job_keys(text) if job not in ('run', 'notify-triage-routine')]
    assert side, 'no side jobs found'
    selected, scheduled = {}, {}
    for job in side:
        guard = re.search(r'^  ' + re.escape(job) + r':\n    if: (.*)$', text, re.M)
        assert guard, job + ' selection missing'
        if job == 'shard-balance':
            shard_balance_guard(guard[1])
            continue
        # A guard opening with the schedule names a SCHEDULED side job, too
        # costly per PR (gh-ocannl-1367): it must select exactly where the
        # ordinary side jobs do AND the event is the schedule or a non-per-PR
        # dispatch.
        if guard[1].startswith(SCHEDULED_GUARD):
            scheduled[job] = bool(expression(guard[1], event, windows, compiler,
                                             per_pr_only=per_pr_only,
                                             windows_smoke_only=windows_smoke_only))
        else:
            selected[job] = bool(expression(guard[1], event, windows, compiler,
                                            per_pr_only=per_pr_only,
                                            windows_smoke_only=windows_smoke_only))
    assert selected, 'no ordinary side jobs found'
    assert len(set(selected.values())) == 1, 'side jobs select differently: %s' % selected
    ordinary = next(iter(selected.values()))
    want = ordinary and event in ('schedule', 'workflow_dispatch') and not (
        event == 'workflow_dispatch' and per_pr_only)
    assert all(value == want for value in scheduled.values()), \
        'scheduled side jobs select differently from the ordinary ones on %s: %s, ordinary %s' % (
            event, scheduled, ordinary)
    return unshard(sorted(jobs))[0], ordinary


SCHEDULED_GUARD = "github.event_name == 'schedule' || "


# The suites ubuntu's 5.5 jobs may shard: tools/ci-shard.sh knows how to cut
# exactly these, and a shard of anything else would be a job it cannot name.
SHARDABLE = {('ubuntu-latest', '5.5.x', 'main'), ('ubuntu-latest', '5.5.x', 'train')}


def unshard(jobs):
    # A suite as N shard jobs stands for ONE job, but only if its shards are
    # exactly 1/N..N/N: a missing K is coverage lost without a red, a duplicate
    # is a job run twice, and an unsharded twin beside them is the suite twice.
    # Returns the collapsed jobs and each sharded suite's N.
    groups = {}
    for job in jobs:
        groups.setdefault(job[:3], []).append(job[3])
    collapsed, counts = [], {}
    for group, shards in groups.items():
        collapsed.append(group)
        if shards == ['']:
            continue
        assert group in SHARDABLE, 'shard on a suite ci-shard.sh does not cut: %s' % (group,)
        assert '' not in shards, 'unsharded job beside the shards of %s' % (group,)
        ns = {shard.partition('/')[2] for shard in shards}
        assert len(ns) == 1 and ns.pop().isdigit(), 'shards disagree on N: %s' % shards
        n = int(shards[0].partition('/')[2])
        assert sorted(shards) == sorted('%d/%d' % (k, n) for k in range(1, n + 1)), \
            'shards are not exactly 1/%d..%d/%d: %s' % (n, n, n, shards)
        counts[group] = n
    return sorted(collapsed), counts


# An ordinary dispatch (the matrix's default; per PR too, until the matrix
# left `pull_request`): ubuntu carries both suites, macOS only `main` -- ONE
# job on the scarce runners (gh-ocannl-1422). The schedule adds macOS `train`.
normal = sorted([('ubuntu-latest', '5.5.x', 'main'), ('ubuntu-latest', '5.5.x', 'train'),
                 ('macos-latest', '5.5.x', 'main')])
full = sorted(normal + [('macos-latest', '5.5.x', 'train'), ('windows-latest', '5.5.x', 'main'),
                        ('windows-latest', '5.5.x', 'train'), ('ubuntu-latest', '5.3.x', 'main')])
windows = [('windows-latest', '5.5.x', 'main'), ('windows-latest', '5.5.x', 'train')]
windows_smoke = [('windows-latest', '5.5.x', 'main')]

WINDOWS_SMOKE_STEPS = [
    'Set git to use LF',
    'uses:actions/checkout@v7',
    'Verify dispatch commit',
    'uses:ocaml/setup-ocaml@v3',
    'Route archive fetches through the opam.ocaml.org cache',
    'Identify the Windows smoke Dune cache',
    'Cache Dune for Windows smoke',
    'Provide Dune for Windows smoke',
    'Check Windows opam cache round trip (Git Bash)',
    'Smoke tools/test-run.sh (Git Bash)',
]

WINDOWS_FULL_WARM_STEPS = [
    'Unpack opam dependencies (Windows)',
    'Check mingw64 curl DLL compatibility (Windows)',
]

WINDOWS_FULL_COLD_STEPS = [
    'Install system dependencies (Windows)',
    'Check cygwin pkgconf loads the mingw personality (Windows)',
    'Check mingw64 curl DLL compatibility (Windows)',
    'Install opam dependencies (Windows)',
    'Prune sources from the switch before caching',
    'Pack opam dependency archives (Windows)',
]


def windows_full_steps(event, archive_steps, suite):
    return [
        'Set git to use LF',
        'Exclude build directories from Defender (Windows)',
        'uses:actions/checkout@v7',
        *(['Verify dispatch commit'] if event == 'workflow_dispatch' else []),
        'uses:ocaml/setup-ocaml@v3',
        'Route archive fetches through the opam.ocaml.org cache',
        'run:opam pin -n printbox-text https://github.com/c-cube/printbox.git',
        'run:opam pin -n pcre https://github.com/mmottl/pcre-ocaml.git',
        'run:opam pin -n .',
        'Resolve opam dependency source revisions',
        'Restore opam dependency archives (Windows)',
        *archive_steps,
        *(['Check Windows opam cache round trip (Git Bash)'] if suite == 'main' else []),
        "Print the host's capabilities",
        'Verify the host probe saved a host line (Windows)',
        'unsharded Windows build',
        *(['Smoke tools/test-run.sh (Git Bash)'] if suite == 'main' else []),
    ]


def run_step_label(step):
    first = step.splitlines()[0]
    if first.startswith('    - name: '):
        return first.removeprefix('    - name: ')
    if first.startswith('    - uses: '):
        return 'uses:' + first.removeprefix('    - uses: ')
    if first.startswith('    - run: '):
        return 'run:' + first.removeprefix('    - run: ')
    if "@($env:SUITE_TARGETS -split ' ')" in step:
        return 'unsharded Windows build'
    if 'dune build $SUITE_TARGETS' in step:
        return 'unsharded non-Windows build'
    raise AssertionError('unlabelled run step: ' + first)


def run_step_if(step, label):
    keys = step_keys(step, label)
    if 'if' not in keys:
        return None
    matches = re.findall(r'^(?:    - |      )if: (.+)$', step, re.M)
    assert len(matches) == 1 and not matches[0].startswith(('>', '|')), \
        '%s needs a single-line if' % label
    return matches[0]


def enabled_run_steps(text, event, **ctx):
    enabled = []
    for step in workflow_steps(text, 'run'):
        label = run_step_label(step)
        cond = run_step_if(step, label)
        if cond is None:
            runs = ctx.get('job_status', 'success') == 'success'
        else:
            runs = bool(expression(cond, event, **ctx))
        if runs:
            enabled.append((label, step))
    return enabled


def windows_smoke_steps(text):
    # Bind each simulated Dune outcome to its producer and ordering.
    run_steps = workflow_steps(text, 'run')
    smoke_label = 'Smoke tools/test-run.sh (Git Bash)'
    smoke_step = named_step(text, 'run', smoke_label)
    producers = {
        'Provide Dune for Windows smoke': 'windows-smoke-dune',
        'Unpack opam dependencies (Windows)': 'windows-opam-unpack',
        'Install opam dependencies (Windows)': 'windows-opam-install',
    }
    restore_label = 'Restore opam dependency archives (Windows)'
    restore = named_step(text, 'run', restore_label)
    assert step_single_line(restore, 'id', restore_label) == 'windows-opam-cache', \
        '%s must carry id: windows-opam-cache' % restore_label
    for label, step_id in producers.items():
        step = named_step(text, 'run', label)
        assert step_single_line(step, 'id', label) == step_id, '%s must carry id: %s' % (label, step_id)
        assert run_steps.index(step) < run_steps.index(smoke_step), '%s must precede %s' % (label, smoke_label)
    # Verify dispatch commit must remain selected for every workflow_dispatch combination
    # (including refused pairs) and stay off pull_request and schedule.
    verify_step = named_step(text, 'run', 'Verify dispatch commit')
    verify_if = run_step_if(verify_step, 'Verify dispatch commit')
    assert verify_if == "github.event_name == 'workflow_dispatch'", \
        'Verify dispatch commit guard drifted: ' + repr(verify_if)
    compilers, _ = compiler_input(text)
    for ev in ('pull_request', 'schedule'):
        assert not expression(verify_if, ev), 'Verify dispatch commit must not run on ' + ev
    for win_opt in (False, True):
        for smoke_opt in (False, True):
            for per_pr_opt in (False, True):
                for comp in compilers:
                    for exp_sha in ('', 'a' * 40):
                        assert expression(verify_if, 'workflow_dispatch', win_opt, comp,
                                          per_pr_only=per_pr_opt, windows_smoke_only=smoke_opt,
                                          expected_sha=exp_sha, sha='a' * 40), \
                            'Verify dispatch commit bypassed for (%s, %s, %s, %s, %s)' % (
                                win_opt, smoke_opt, per_pr_opt, comp, exp_sha)
    base = dict(
        windows=False, compiler='5.5.x', windows_smoke_only=True,
        expected_sha='a' * 40, sha='a' * 40, runner_os='Windows',
        matrix_os='windows-latest', matrix_compiler='5.5.x', suite='main', shard='',
        windows_smoke_dune_outcome='success', opam_cache_hit='',
        depexts_packages='', census_baseline='skipped', census_save='',
    )
    smoke_steps = enabled_run_steps(text, 'workflow_dispatch', **base)
    assert [label for label, _ in smoke_steps] == WINDOWS_SMOKE_STEPS, \
        'windows_smoke_only steps drifted: %s' % [label for label, _ in smoke_steps]
    for label, step in smoke_steps:
        assert not dune_commands(step), 'windows_smoke_only runs a direct dune command: ' + label
        if 'run:' in step:
            script = workflow_script(step)
            for forbidden in ('@check', '@runtest', '@train'):
                assert forbidden not in script, 'windows_smoke_only references %s in %s' % (forbidden, label)
    # A refused dispatch skips provisioning. A failed provider (including a
    # successful cache lookup with no usable Dune) must also leave smoke off.
    for outcome in ('skipped', 'failure'):
        missing = enabled_run_steps(
            text, 'workflow_dispatch',
            **{**base, 'job_status': 'failure', 'windows_smoke_dune_outcome': outcome})
        assert not missing, 'windows_smoke_only with %s Dune provider ran extra steps: %s' % (
            outcome, [label for label, _ in missing])
    # Failure after setup (e.g. cache round trip) still runs the Git Bash smoke alone.
    post_setup_fail = enabled_run_steps(
        text, 'workflow_dispatch',
        **{**base, 'job_status': 'failure'})
    assert [label for label, _ in post_setup_fail] == [smoke_label], \
        'windows_smoke_only post-setup failure steps drifted: %s' % [label for label, _ in post_setup_fail]
    cancelled = enabled_run_steps(
        text, 'workflow_dispatch',
        **{**base, 'job_status': 'cancelled'})
    assert [label for label, _ in cancelled] == [], \
        'windows_smoke_only cancelled ran extra steps: %s' % [label for label, _ in cancelled]
    # Full-mode jobs keep their archive and build steps on both cache branches.
    for ev, win_opt, smoke_opt in (('schedule', False, True), ('schedule', False, False),
                                   ('workflow_dispatch', True, False)):
        full = dict(base, windows=win_opt, windows_smoke_only=smoke_opt,
                    windows_smoke_dune_outcome='skipped', windows_opam_cache_outcome='success')
        for hit, archive_steps, outcome_key in (
            ('true', WINDOWS_FULL_WARM_STEPS, 'windows_full_dune_unpack'),
            ('false', WINDOWS_FULL_COLD_STEPS, 'windows_full_dune_install'),
        ):
            cached = dict(full, windows_opam_cache_hit=hit)
            for suite in ('main', 'train'):
                non_smoke = [label for label, _ in enabled_run_steps(
                    text, ev, **dict(cached, suite=suite, **{outcome_key: 'success'}))]
                assert non_smoke == windows_full_steps(ev, archive_steps, suite), \
                    '%s %s full Windows steps drifted with cache hit %s: %s' % (ev, suite, hit, non_smoke)
            for outcome in ('success', 'failure', 'skipped'):
                non_smoke_fail = {label for label, _ in enabled_run_steps(
                    text, ev, **dict(cached, job_status='failure', **{outcome_key: outcome}))}
                assert (smoke_label in non_smoke_fail) == (outcome == 'success'), \
                    '%s with cache hit %s and Dune provider %s selected %s' % (
                        ev, hit, outcome, sorted(non_smoke_fail))
                for required in ('Keep the cc census table', 'List the failed dune rules (Windows)'):
                    assert required in non_smoke_fail, '%s failure dropped %s' % (ev, required)


def build_steps(text):
    # The steps of the `run` job, each as its text from `    - ` on.
    job = text.split('\n  run:\n', 1)[1].split('\n  fmt:\n', 1)[0]
    return ['    - ' + step for step in job.split('\n    - ')[1:]]


def suite_step(text):
    # The unsharded legs name the suite's aliases in ci.yml; the shards get
    # theirs from tools/ci-shard.sh. Drift between the two would let the shards
    # build a different suite than the job they replace, green either way.
    step = re.search(r"^      SUITE_TARGETS: \$\{\{ matrix.suite == 'train' "
                     r"&& '@train' \|\| '([^']*)' \}\}$", text, re.M)
    assert step, 'unsharded suite targets missing'
    named = [token.removeprefix('@') for token in step[1].split()]
    assert named == sys.argv[3].split(), 'ci.yml names %s, ci-shard.sh %s' % (named, sys.argv[3].split())
    steps = build_steps(text)
    # Both unsharded steps build those targets: bash word-splits them, and
    # PowerShell must split them into an array (gh-ocannl-1304's PowerShell
    # step), since a literal unquoted `@word` there is an empty splat.
    assert any('opam exec -- dune build $SUITE_TARGETS 2>&1 | tee -a "$RUNNER_TEMP/dune-build.log"' in step
               for step in steps), 'bash unsharded step does not build SUITE_TARGETS'
    windows = [step for step in steps if "@($env:SUITE_TARGETS -split ' ')" in step]
    assert len(windows) == 1, 'PowerShell unsharded step does not build SUITE_TARGETS'
    # Its pipe into Tee-Object ends in the cmdlet's status, not dune's.
    assert re.search(r'^        exit \$LASTEXITCODE$', windows[0], re.M), \
        "PowerShell build step does not exit with dune's status"
    # A bash step piping a build into tee reports tee's status unless the
    # shell runs with pipefail, which only an explicit `shell: bash` gives
    # (the implicit default is `bash -e`): a red build would read green.
    for step in steps:
        if re.search(r'\| tee\b', step):
            assert '\n      shell: bash\n' in step, 'a step pipes into tee without pipefail: ' + step.splitlines()[0]
    # The sharded step hands the script the job's suite: without it every
    # `train` shard would build a share of `main` instead, green either way.
    shard = named_step(text, 'run', 'Build the shard')
    assert '      if: ${{ matrix.shard }}\n' in shard, 'sharded suite step does not select shards'
    assert '        SUITE: ${{ matrix.suite }}\n' in shard, 'sharded step does not read matrix.suite'
    assert re.search(r'^        targets=\$\(opam exec -- tools/ci-shard\.sh targets "\$SHARD" "\$SUITE"\)$',
                     shard, re.M), 'sharded step does not pass its suite to ci-shard.sh'
    check_step_keys(shard, {'name', 'if', 'shell', 'env', 'run'})


def dispatch_inputs_section(text):
    trigger = text.split('\non:\n', 1)[1].split('\nconcurrency:', 1)[0]
    match = re.search(r'^  workflow_dispatch:\n    inputs:\n((?:      .*\n| *\n)*)', trigger, re.M)
    assert match, 'workflow_dispatch.inputs missing'
    return match[1]


def boolean_input(text, name):
    # A boolean dispatch input block in ci.yml: only the written shape is accepted.
    block = re.search(r'^      ' + re.escape(name) + r':\n((?:        .*\n)+)',
                      dispatch_inputs_section(text), re.M)
    assert block, name + ' dispatch input missing'
    body = block[1]
    assert re.search(r'^        type: boolean$', body, re.M), name + ' must be a boolean'
    defaults = re.findall(r'^        default: (.+)$', body, re.M)
    assert len(defaults) == 1, name + ' default unreadable'
    assert defaults[0] == 'false', name + ' must be opt-in'
    return block[0]


def compiler_input(text):
    # The dispatch schema's `ocaml_compiler` choice, read from ci.yml: its
    # options and its default. Only the shape written there is accepted.
    block = re.search(r'^      ocaml_compiler:\n((?:        .*\n)+)',
                      dispatch_inputs_section(text), re.M)
    assert block, 'ocaml_compiler dispatch input missing'
    body = block[1]
    assert re.search(r'^        type: choice$', body, re.M), 'ocaml_compiler must be a choice'
    options = re.search(r'^        options:\n((?:          - .+\n)+)', body, re.M)
    default = re.findall(r'^        default: (.+)$', body, re.M)
    assert options and len(default) == 1, 'ocaml_compiler options/default unreadable'
    options = [line.strip().removeprefix('- ') for line in options[1].splitlines()]
    assert len(set(options)) == len(options) and default[0] in options, options
    return options, default[0]


def notify_guard(text):
    return field(job_block(text, 'notify-triage-routine'), 'if')


def selected_job_ids(text, event, windows=False, compiler='', *, per_pr_only=False,
                     windows_smoke_only=False, expected_sha='', sha='',
                     ref='refs/heads/master', job_status='success'):
    selected = []
    for job in job_keys(text):
        if job == 'notify-triage-routine':
            if expression(notify_guard(text), event, windows, compiler, per_pr_only=per_pr_only,
                          windows_smoke_only=windows_smoke_only,
                          expected_sha=expected_sha, sha=sha, ref=ref, job_status=job_status):
                selected.append(job)
            continue
        guard = re.search(r'^  ' + re.escape(job) + r':\n    if: (.*)$', text, re.M)
        assert guard, job + ' selection missing'
        if job == 'shard-balance':
            shard_balance_guard(guard[1])
            if event == 'schedule' and job_status != 'cancelled':
                selected.append(job)
            continue
        if expression(guard[1], event, windows, compiler, per_pr_only=per_pr_only,
                      windows_smoke_only=windows_smoke_only,
                      expected_sha=expected_sha, sha=sha, ref=ref, job_status=job_status):
            selected.append(job)
    return sorted(selected)


# Which jobs a pull request runs is a decision, so it is a list: the Dune
# floor and a torch install are what a developer box does not have. Every
# other job reads on the schedule what ship-pr's merge build read at the merge.
def per_pr_jobs(text):
    return selected_job_ids(text, 'pull_request')


PER_PR = ['promotion-floor', 'torch-runner']


def controls(text, extra=()):
    documentation_triggers(text)
    # EXTRA: a job a control adds on purpose, carrying the per-PR guard.
    pr_jobs = per_pr_jobs(text)
    assert pr_jobs == sorted(PER_PR + list(extra)), 'a pull request runs %s' % pr_jobs
    # Opt-in stays false in the actual dispatch schema, not just this evaluator.
    boolean_input(text, 'windows_only')
    boolean_input(text, 'windows_smoke_only')
    boolean_input(text, 'per_pr_only')
    compilers, ordinary = compiler_input(text)
    # Inputs are empty on every other event; no value of any input may narrow them.
    for windows_opt in (False, True):
        for windows_smoke_opt in (False, True):
            for per_pr_opt in (False, True):
                for compiler in [''] + compilers:
                    assert matrix(text, 'pull_request', windows_opt, compiler, per_pr_opt,
                                  windows_smoke_opt) == ([], True), \
                        'pull_request: no build matrix, and the ordinary side jobs'
                    assert matrix(text, 'schedule', windows_opt, compiler, per_pr_opt,
                                  windows_smoke_opt) == (full, True), \
                        'scheduled full coverage'
    assert matrix(text, 'workflow_dispatch', False, ordinary, False, False) == (normal, True), 'ordinary manual run'
    assert matrix(text, 'workflow_dispatch', False, ordinary, True, False) == ([], True), 'per_pr_only dispatch'
    assert matrix(text, 'workflow_dispatch', False, ordinary, False, True) == (windows_smoke, False), \
        'windows_smoke_only dispatch'
    # Derive the expected per_pr_only job set from the pull_request guards above.
    for expected_sha in ('', 'a' * 40, 'b' * 40):
        assert selected_job_ids(text, 'workflow_dispatch', False, ordinary,
                                per_pr_only=True, expected_sha=expected_sha, sha='a' * 40) == pr_jobs, \
            'per_pr_only dispatch must run the same job set as pull_request'
        assert selected_job_ids(text, 'workflow_dispatch', False, ordinary,
                                per_pr_only=True, expected_sha=expected_sha, sha='a' * 40,
                                ref='refs/heads/master', job_status='failure') == [], \
            'per_pr_only dispatch must keep triage notification off on failure'
        assert selected_job_ids(text, 'workflow_dispatch', False, ordinary,
                                windows_smoke_only=True, expected_sha=expected_sha, sha='a' * 40) == ['run'], \
            'windows_smoke_only dispatch must run only the build job'
        assert selected_job_ids(text, 'workflow_dispatch', False, ordinary,
                                windows_smoke_only=True, expected_sha=expected_sha, sha='a' * 40,
                                ref='refs/heads/master', job_status='failure') == [], \
            'windows_smoke_only dispatch must keep triage notification off on failure'
    triage = notify_guard(text)
    assert expression(triage, 'schedule', ref='refs/heads/master', job_status='failure'), \
        'triage must fire on scheduled master failure'
    assert expression(triage, 'workflow_dispatch', compiler=ordinary,
                      ref='refs/heads/master', job_status='failure'), \
        'triage must fire on unpinned ordinary master dispatch failure'
    assert not expression(triage, 'pull_request', ref='refs/heads/master', job_status='failure'), \
        'triage must not fire on pull_request'
    assert not expression(triage, 'workflow_dispatch', compiler=ordinary, expected_sha='a' * 40,
                          ref='refs/heads/master', job_status='failure'), \
        'triage must not fire on pinned expected_sha dispatch'
    assert not expression(triage, 'workflow_dispatch', compiler=ordinary, per_pr_only=True,
                          ref='refs/heads/master', job_status='failure'), \
        'triage must not fire on per_pr_only dispatch'
    assert not expression(triage, 'workflow_dispatch', compiler=ordinary, windows_smoke_only=True,
                          ref='refs/heads/master', job_status='failure'), \
        'triage must not fire on windows_smoke_only dispatch'
    assert not expression(triage, 'workflow_dispatch', compiler=ordinary,
                          ref='refs/heads/topic', job_status='failure'), \
        'triage must not fire off master'
    assert not expression(triage, 'schedule', ref='refs/heads/master', job_status='success'), \
        'triage must not fire on success'
    assert not expression(triage, 'schedule', ref='refs/heads/master', job_status='cancelled'), \
        'triage must not fire on cancellation'
    # The input's default IS the compiler of the ordinary matrix, read from it.
    assert {job[1] for job in normal} == {ordinary}, 'default compiler is not the ordinary matrix'
    for per_pr_opt in (False, True):
        for compiler in compilers:
            assert matrix(text, 'workflow_dispatch', True, compiler, per_pr_opt, False) == (windows, False), \
                'explicit Windows fallback'
            for windows_opt in (False, True):
                assert matrix(text, 'workflow_dispatch', windows_opt, compiler, per_pr_opt, True) == \
                    (windows_smoke, False), 'windows_smoke_only dispatch matrix'
                assert selected_job_ids(text, 'workflow_dispatch', windows_opt, compiler,
                                        per_pr_only=per_pr_opt, windows_smoke_only=True) == ['run'], \
                    'windows_smoke_only combinations must reach run (never skip every job)'
            if compiler != ordinary:
                assert matrix(text, 'workflow_dispatch', False, compiler, per_pr_opt, False) == \
                    ([('ubuntu-latest', compiler, 'main')], False), 'compiler dispatch ' + compiler
    # Every compiler the schedule alone builds can be dispatched, and its
    # dispatch runs exactly the scheduled job (gh-ocannl-1267).
    floors = sorted({job[1] for job in full} - {ordinary})
    assert floors, 'the schedule builds no compiler beside the ordinary one'
    for compiler in floors:
        assert compiler in compilers, 'scheduled compiler %s cannot be dispatched' % compiler
        assert matrix(text, 'workflow_dispatch', False, compiler)[0] == \
            [job for job in full if job[1] == compiler], 'compiler dispatch is not the scheduled job'
    suite_step(text)
    windows_smoke_steps(text)


def extra_job(name, guard=''):
    block = ('  %s:\n%s    runs-on: ubuntu-latest\n    timeout-minutes: 5\n    steps:\n'
             '    - run: true\n\n' % (name, guard))
    return source.replace('  notify-triage-routine:\n', block + '  notify-triage-routine:\n', 1)


# ci-env.yml, master's per-merge verdict (gh-ocannl-1816): on every master
# push, unfiltered, never cancelling a push run; per PR only where the change
# is to what the clean room's switch is solved from, or to the workflow.
env_source = (Path(sys.argv[1]).parent / 'ci-env.yml').read_text()


ENV_PR_PATHS = ['*.opam', '*.opam.template', 'dune-project', '.github/workflows/ci-env.yml']

root = Path(sys.argv[1]).resolve().parents[2]
leg = sys.argv[4]

# Read named steps and literal run blocks from the workflows' current YAML
# dialect. This is deliberately not a YAML parser: fail on a missing/repeated
# name, unsupported scalar or indentation rather than execute a partial body.
def step_keys(step, label='step'):
    start = re.match(r'^( {4}| {6})- ', step)
    # Body-only inputs use the four-space list's key indentation.
    dash = start[1] if start else '    '
    key_indent = dash + '  '
    key_pattern = r'([A-Za-z_][A-Za-z0-9_-]*):(?: |$)'
    keys = set()
    for i, line in enumerate(step.splitlines()):
        if not line.strip(' ') or line.lstrip(' ').startswith('#') or line.startswith(key_indent + ' '):
            continue
        prefix = dash + '- ' if i == 0 and start else key_indent
        key = re.match(prefix + key_pattern, line)
        assert key, '%s has unsupported key syntax: %s' % (label, line)
        keys.add(key[1])
    return keys


def check_step_keys(step, expected):
    label = step.splitlines()[0].lstrip().removeprefix('- name: ')
    keys = step_keys(step, label)
    assert keys == expected, '%s has unexpected keys: %s (expected %s)' % (
        label, sorted(keys), sorted(expected))


def step_single_line(step, key, label):
    matches = re.findall(r'^      ' + re.escape(key) + r': (.+)$', step, re.M)
    assert len(matches) == 1, '%s needs a single-line %s' % (label, key)
    return matches[0]


def workflow_script(step):
    # A full list entry starts two columns before its keys. The order checks
    # also pass single body lines. Never normalize text inside the script.
    first = re.search(r'^( *)(\S.*)$', step, re.M)
    assert first, 'empty step'
    key_indent = len(first[1]) + (2 if first[2].startswith('- ') else 0)
    prefix = r'(?: {%d}| {%d}- )' % (key_indent, key_indent - 2)
    matches = list(re.finditer(r'^' + prefix + r'run: (.*)\n', step, re.M))
    assert len(matches) == 1, 'step needs one run command at key indentation'
    match = matches[0]
    if match[1] != '|':
        assert match[1] and not match[1].startswith(('>', '|')), 'unsupported run scalar'
        return match[1] + '\n'
    indent = key_indent + 2
    lines = list(itertools.takewhile(
        lambda line: not line.strip() or line.startswith(' ' * indent),
        step[match.end():].splitlines()))
    assert any(line.strip() for line in lines), 'empty run block'
    return '\n'.join(line[indent:] for line in lines).rstrip('\n') + '\n'


def job_block(text, job):
    block = re.search(r'^  ' + re.escape(job) + r':\n(.*?)(?=^  [A-Za-z_][A-Za-z0-9_-]*:|\Z)',
                      text, re.M | re.S)
    assert block, 'job missing: ' + job
    return block[1]


# Step-order checks (gh-ocannl-1919). Read four- or six-space step lists;
# workflow_script reads inline commands or literal blocks.
# Inspect direct dune commands, not commands hidden inside scripts/actions; the
# main check conservatively covers every preceding step in the matrix run job.
def workflow_steps(text, job):
    section = re.search(r'^    steps:\n(.*)', job_block(text, job), re.M | re.S)
    assert section, 'steps key missing: ' + job
    first = re.search(r'^( +)- ', section[1], re.M)
    assert first and len(first[1]) in (4, 6), 'unsupported step indentation: ' + job
    starts = list(re.finditer(r'^' + first[1] + '- ', section[1], re.M))
    return [section[1][start.start():end] for start, end in
            zip(starts, [m.start() for m in starts[1:]] + [len(section[1])])]


def named_step(text, job, name):
    header = '- name: ' + name
    matches = [step for step in workflow_steps(text, job)
               if step.splitlines()[0].lstrip(' ') == header]
    assert len(matches) == 1, 'step missing or repeated: ' + name
    return matches[0]


def dune_commands(step):
    if not re.search(r'^ +(?:- )?run:', step, re.M):
        return []
    commands = []
    # Direct one-line shell commands only: recognize dune (and the shared traced-build
    # wrapper `tools/traced-check.sh`, which runs dune build directly) at a command start,
    # after assignments/env, shell separators, or a wrapper's -- (opam exec).
    # This is not shell evaluation: continuations, dynamic commands, heredocs
    # and PowerShell assignment syntax need deliberate support if used here.
    for line in workflow_script(step).splitlines():
        if not re.search(r'\bdune\b|(?:\./)?tools/traced-check\.sh\b', line) or line.lstrip().startswith('#'):
            continue
        lexer = shlex.shlex(line, posix=True, punctuation_chars=';&|()')
        lexer.whitespace_split = True
        tokens = list(lexer)
        start = 0
        for i, token in enumerate(tokens):
            if token in (';', '&&', '||', '|', '(', ')'):
                start = i + 1
            elif token in ('dune', 'tools/traced-check.sh', './tools/traced-check.sh'):
                prefix = tokens[start:i]
                if (not prefix or prefix[-1] == '--' or
                    all(word == 'env' or re.match(r'[A-Za-z_][A-Za-z0-9_]*=', word)
                        for word in prefix)):
                    end = next((j for j in range(i + 1, len(tokens))
                                if tokens[j] in (';', '&&', '||', '|', ')')), len(tokens))
                    commands.append(tokens[i:end])
    return commands


def configured(step):
    # OCANNL_TOOL_* controls tooling, not the ambient OCANNL configuration.
    return bool(re.search(r'^ +OCANNL_(?!TOOL_)[A-Z0-9_]+:', step, re.M) or
                re.search(r'\bOCANNL_(?!TOOL_)[A-Z0-9_]+=', workflow_script(step)))


def unique_build(steps, predicate, label):
    matches = [i for i, step in enumerate(steps) if predicate(step)]
    assert len(matches) == 1, label + ' build missing or repeated'
    return matches[0]


def shard_build(steps):
    return unique_build(steps, lambda step: any(cmd[:2] == ['dune', 'build']
                        for cmd in dune_commands(step)) and
                        'tools/ci-shard.sh targets' in workflow_script(step), 'shard')


def shard_weighing(steps):
    return unique_build(steps, lambda step: re.search(r'^ +(?:- )?run:', step, re.M) and
                        'tools/ci-shard.sh weigh' in workflow_script(step), 'shard weighing')


def package_build(steps):
    return unique_build(steps, lambda step: any(cmd[:2] == ['dune', 'build'] and '-p' in cmd
                        for cmd in dune_commands(step)), 'package')


def main_config_order(text):
    steps = workflow_steps(text, 'run')
    for step in steps[:shard_build(steps)]:
        if dune_commands(step):
            assert not configured(step), 'OCANNL configuration dune step precedes shard build'


def shard_trace_order(text):
    steps = workflow_steps(text, 'run')
    build = shard_build(steps)
    weigh = shard_weighing(steps)
    assert build < weigh, 'shard weighing must follow shard build'
    commands = dune_commands(steps[build])
    targets = [i for i, command in enumerate(commands)
               if command[:2] == ['dune', 'build'] and '$targets' in command]
    assert len(targets) == 1, 'shard target build command missing or repeated'
    target, = targets
    reason = ('dune command overwrites shard trace before weighing '
              '(direct one-line commands only; script/action bodies are not inspected)')
    assert not commands[target + 1:], reason
    # Include the weighing step itself: dune there can clobber its input too.
    assert not any(dune_commands(step) for step in steps[build + 1:weigh + 1]), reason


def env_release_order(text):
    steps = workflow_steps(text, 'clean-room')
    for step in steps[package_build(steps) + 1:]:
        for command in dune_commands(step):
            assert '--release' in command, 'dune after package build lacks --release'


def rejects_order(check, text, label, reason):
    try:
        check(text)
    except AssertionError as error:
        assert reason in str(error), error
        print('PASS rejected mutant:', label)
    else:
        raise AssertionError('accepted mutant: ' + label)


def rejects_post_comment_key(check, text, job, name, key='continue-on-error: true', reason=None):
    step = named_step(text, job, name)
    block = job_block(text, job)
    start = text.index(block, text.index('\n  ' + job + ':\n')) + block.index(step)
    end = start + len(step)
    indent = step.index('- ')
    addition = '\n    # comment before the next step\n' + ' ' * (indent + 2) + key + '\n'
    rejects_order(check, text[:end] + addition + text[end:],
                  '%s / %s adds %s after a comment' % (job, name, key),
                  reason or name + ' has unexpected keys:')


def harness_shards(text):
    job = job_block(text, 'harness-legs-alone')
    axis = re.search(r'^    strategy:\n      fail-fast: false\n      matrix:\n'
                     r'        shard: (\[[^\n]*\])\n(?=    \S)', job, re.M)
    assert axis, 'harness matrix needs one literal shard axis and fail-fast: false'
    shards = json.loads(axis[1])
    n = len(shards)
    assert n > 1 and sorted(shards) == sorted('%d/%d' % (k, n) for k in range(1, n + 1)), \
        'harness shards must cover 1/N..N/N exactly once: %s' % shards
    step = named_step(text, 'harness-legs-alone', 'Run every gated leg and group alone')
    keys = step_keys(step, 'harness checker step')
    assert 'if' not in keys, \
        'every harness shard needs an unconditional checker step'
    assert 'continue-on-error' not in keys, \
        'harness checker step must not set continue-on-error'
    assert keys == {'name', 'id', 'env', 'run'}, \
        'harness checker step has unexpected keys: %s' % sorted(keys)
    assert re.findall(r'^      id: (.+)$', step, re.M) == ['run-legs'], \
        'harness checker step needs id: run-legs'
    assert '        HARNESS_SHARD: ${{ matrix.shard }}\n' in step, \
        'harness checker step must bind HARNESS_SHARD to matrix.shard'
    assert 'tools/harness-legs-alone.sh --shard "$HARNESS_SHARD" --logs "$HARNESS_LOGS_DIR"' in workflow_script(step), \
        'harness checker step must pass --shard and --logs to tools/harness-legs-alone.sh'
    return axis[1], shards


if leg == 'matrix':
    controls(source)
    rejects_post_comment_key(suite_step, source, 'run', 'Build the shard')
    # The side-job list is read, not restated: a new job carrying the fallback
    # guard joins the selection unremarked (its unguarded twin is a mutant below).
    fallback_guard = re.search(r'^  promotion-floor:\n(    if: .*\n)', source, re.M)[1]
    controls(extra_job('new-side-job', fallback_guard), extra=('new-side-job',))
    # A scheduled side job: the schedule, or a dispatch the fallback guard admits.
    scheduled_guard = re.search(r'^  harness-legs-alone:\n(    if: .*\n)', source, re.M)[1]
    assert scheduled_guard.startswith('    if: ' + SCHEDULED_GUARD), 'scheduled side-job guard moved'
    controls(extra_job('new-scheduled-job', scheduled_guard))
    audit_guard = job_block(source, 'harness-affected-self-check').splitlines()[0].removeprefix('    if: ')
    _, ordinary = compiler_input(source)
    head, ancestor = 'a' * 40, 'b' * 40
    assert expression(audit_guard, 'workflow_dispatch', compiler=ordinary, expected_sha=head, sha=head), \
        'an ordinary dispatch pinned to its own revision skips the affected reader audit'
    assert not expression(audit_guard, 'workflow_dispatch', compiler=ordinary, expected_sha=ancestor, sha=head), \
        'a dispatch of an older checkout runs the affected reader audit'
    assert not expression(audit_guard, 'workflow_dispatch', compiler=ordinary, per_pr_only=True,
                          expected_sha=head, sha=head), \
        'a per_pr_only dispatch runs the affected reader audit'
    axis, shards = harness_shards(source)
    rejects_order(harness_shards, source.replace('shard: ' + axis, 'shard: ' + json.dumps(shards[:-1]), 1),
                  'a missing harness shard', 'harness shards must cover')
    checker_step = '    - name: Run every gated leg and group alone\n'
    assert source.count(checker_step) == 1, 'harness checker step moved'
    skipped_shard = checker_step + "      if: matrix.shard != '%s'\n" % shards[0]
    rejects_order(harness_shards, source.replace(checker_step, skipped_shard, 1),
                  'a checker step skipped on one shard', 'needs an unconditional checker step')
    tolerated_failure = checker_step + '      continue-on-error: true\n'
    rejects_order(harness_shards, source.replace(checker_step, tolerated_failure, 1),
                  'a checker step with continue-on-error', 'must not set continue-on-error')
    rejects_post_comment_key(harness_shards, source, 'harness-legs-alone',
                             'Run every gated leg and group alone', reason='must not set continue-on-error')
    quoted_continue = checker_step + "      'continue-on-error': true\n"
    rejects_order(harness_shards, source.replace(checker_step, quoted_continue, 1),
                  'a checker step with quoted continue-on-error',
                  "unsupported key syntax:       'continue-on-error': true")
    quoted_if = checker_step + '      "if": false\n'
    rejects_order(harness_shards, source.replace(checker_step, quoted_if, 1),
                  'a checker step with quoted if',
                  'unsupported key syntax:       "if": false')
    upload_step_header = '    - name: Upload failed shell harness logs\n'
    assert source.count(upload_step_header) == 1, 'harness upload step moved'
    before_upload = source[:source.index(upload_step_header)].splitlines()[-1]
    assert before_upload.startswith('    #'), \
        'expected four-space comment before upload step: ' + before_upload
    rejects_order(harness_shards,
                  source.replace(upload_step_header, "      'continue-on-error': true\n" + upload_step_header, 1),
                  'a checker step with quoted continue-on-error after comments',
                  "unsupported key syntax:       'continue-on-error': true")
    rejects_order(harness_shards,
                  source.replace(upload_step_header, '      if: false\n' + upload_step_header, 1),
                  'a checker step with if after comments',
                  'needs an unconditional checker step')

    print('PASS per PR ci.yml runs the Dune-floor promotion harnesses and the CPU-torch tests, and nothing else')
    print('PASS per_pr_only dispatch runs the same job set as pull_request, turning off run, scheduled jobs, shard-balance and triage')
    print('PASS windows_smoke_only dispatch runs one windows-latest main job with only the closed smoke step list, no side jobs, and no triage')
    print('PASS nightly and windows_only retain the ordered Windows main and train steps on both archive cache branches')
    print('PASS ci.yml runs per PR, unfiltered, and has no push trigger')
    print('PASS normal, scheduled, explicit Windows fallback and windows_smoke_only matrix selections')
    print('PASS every ocaml_compiler option: the default is the ordinary matrix, another is one ubuntu job')
    print('PASS every scheduled-only compiler dispatches as exactly its scheduled job')
    print('PASS side jobs are read from ci.yml: a new guarded job joins the selection')
    print('PASS a scheduled side job runs on the schedule and an ordinary dispatch, never per PR, in per_pr_only, or in the Windows fallbacks')
    print('PASS the affected reader audit runs when dispatch pins its own head and skips an ancestor checkout, per_pr_only or windows_smoke_only')
    print('PASS ubuntu main and train shards are exactly 1/N..N/N, over the aliases ci-shard.sh shards')
    print('PASS an ordinary dispatch runs one macOS job, main; the schedule adds its train job')
    print('PASS every build step piping into tee has pipefail; the PowerShell one exits with dune\'s status')
    second = '{"os": "ubuntu-latest", "ocaml-compiler": "5.5.x", "suite": "main", "shard": "2/3"},'
    train_second = '{"os": "ubuntu-latest", "ocaml-compiler": "5.5.x", "suite": "train", "shard": "2/2"},'
    train_last = train_second.rstrip(',') + "]'"
    assert source.count(train_second) == 1 and source.count(',\n               ' + train_last) == 1, \
        'train 2/2 entries moved; update the mutants below'
    side_guard = "github.event_name != 'workflow_dispatch' || !inputs.windows_only && !inputs.windows_smoke_only && inputs.ocaml_compiler == '5.5.x'"
    assert source.count(side_guard) == 2, 'side-job guard text moved; update the mutants below'
    # Other scheduled jobs may share this guard. Each named replacement below
    # must change the source before it can count as a rejected mutant.
    scheduled_text = scheduled_guard.strip().removeprefix('if: ')
    build_guard = ("  run:\n    if: github.event_name != 'pull_request'"
                   " && !(github.event_name == 'workflow_dispatch' && inputs.per_pr_only"
                   " && !inputs.windows_only && !inputs.windows_smoke_only && inputs.ocaml_compiler == '5.5.x')\n")
    assert source.count(build_guard) == 1, 'build matrix guard moved; update the mutants below'
    windows_block = boolean_input(source, 'windows_only')
    windows_smoke_block = boolean_input(source, 'windows_smoke_only')
    per_pr_block = boolean_input(source, 'per_pr_only')
    compiler_axis = "&& format('[\"{0}\"]', inputs.ocaml_compiler)"
    assert compiler_axis in source, 'compiler axis text moved; update the mutants below'
    scheduled_mutants = []
    smoke_side_mutants = []
    for job in job_keys(source):
        if job in ('run', 'shard-balance', 'notify-triage-routine'):
            continue
        guard_match = re.search(r'^  ' + re.escape(job) + r':\n    if: (.*)$', source, re.M)
        assert guard_match, job
        old_line = guard_match[0]
        no_smoke = old_line.replace(' && !inputs.windows_smoke_only', '', 1)
        assert no_smoke != old_line, job + ' lacks !inputs.windows_smoke_only'
        smoke_side_mutants.append((job + ' left on in windows_smoke_only dispatch', source.replace(old_line, no_smoke, 1)))
        if guard_match[1].startswith(SCHEDULED_GUARD):
            new_line = old_line.replace(' && !inputs.per_pr_only', '', 1)
            assert new_line != old_line, job + ' lacks !inputs.per_pr_only'
            scheduled_mutants.append((job + ' left on in per_pr_only dispatch', source.replace(old_line, new_line, 1)))
    assert scheduled_mutants, 'no scheduled side jobs found for per_pr_only mutants'
    assert smoke_side_mutants, 'no side jobs found for windows_smoke_only mutants'
    per_pr_drop_mutants = []
    for job in per_pr_jobs(source):
        guard_match = re.search(r'^  ' + re.escape(job) + r':\n    if: (.*)$', source, re.M)
        assert guard_match, job
        old_line = guard_match[0]
        new_line = old_line + ' && !inputs.per_pr_only'
        per_pr_drop_mutants.append((job + ' skipped in per_pr_only dispatch', source.replace(old_line, new_line, 1)))
    defender_step = named_step(source, 'run', 'Exclude build directories from Defender (Windows)')
    defender_if = '      if: ' + run_step_if(defender_step, 'Windows Defender exclusion') + '\n'
    pack_step = named_step(source, 'run', 'Pack opam dependency archives (Windows)')
    pack_if = '      if: ' + run_step_if(pack_step, 'Pack opam dependency archives (Windows)')
    skips_nightly_pack = pack_step.replace(pack_if, pack_if + " && github.event_name != 'schedule'", 1)
    rejects_order(windows_smoke_steps, source.replace(pack_step, skips_nightly_pack, 1),
                  'full Windows archive pack skipped on the nightly',
                  'schedule main full Windows steps drifted with cache hit false')
    verify_dispatch_if = "    - name: Verify dispatch commit\n      if: github.event_name == 'workflow_dispatch'\n"
    cache_restore_id = "    - name: Restore opam dependency archives (Windows)\n      id: windows-opam-cache\n"
    win_build_if = "    - if: ${{ !matrix.shard && runner.os == 'Windows' && !(github.event_name == 'workflow_dispatch' && inputs.windows_smoke_only) }}\n"
    host_probe_step = named_step(source, 'run', "Print the host's capabilities")
    host_probe_if = '      if: ' + run_step_if(host_probe_step, 'host probe') + '\n'
    host_verify_win_if = "      if: ${{ runner.os == 'Windows' && !(github.event_name == 'workflow_dispatch' && inputs.windows_smoke_only) }}\n"
    census_upload_if = "      if: ${{ failure() && !(github.event_name == 'workflow_dispatch' && inputs.windows_smoke_only) }}\n"
    failed_rules_win_if = "      if: ${{ failure() && runner.os == 'Windows' && !(github.event_name == 'workflow_dispatch' && inputs.windows_smoke_only) }}\n"
    smoke_step = named_step(source, 'run', 'Smoke tools/test-run.sh (Git Bash)')
    smoke_step_if = '      if: ' + run_step_if(smoke_step, 'Git Bash smoke') + '\n'
    smoke_dune_ready = "steps.windows-smoke-dune.outcome == 'success'"
    full_dune_ready = "(steps.windows-opam-unpack.outcome == 'success' || steps.windows-opam-install.outcome == 'success')"
    assert smoke_dune_ready in smoke_step_if and full_dune_ready in smoke_step_if, \
        'Windows smoke Dune readiness control sites moved'
    for needle in (verify_dispatch_if, cache_restore_id, win_build_if,
                   host_verify_win_if, census_upload_if,
                   failed_rules_win_if, smoke_step_if):
        assert source.count(needle) == 1, 'windows_smoke_only step guard moved: ' + needle.strip()
    for label, mutant in (
        ('fallback enabled by default',
         source.replace(windows_block, windows_block.replace('default: false', 'default: true', 1), 1)),
        ('windows_smoke_only enabled by default',
         source.replace(windows_smoke_block, windows_smoke_block.replace('default: false', 'default: true', 1), 1)),
        ('windows_smoke_only input as free text',
         source.replace(windows_smoke_block, windows_smoke_block.replace('type: boolean', 'type: string', 1), 1)),
        ('per_pr_only enabled by default',
         source.replace(per_pr_block, per_pr_block.replace('default: false', 'default: true', 1), 1)),
        ('per_pr_only input as free text',
         source.replace(per_pr_block, per_pr_block.replace('type: boolean', 'type: string', 1), 1)),
        ('full matrix back on master push', source.replace('\non:\n', '\non:\n  push:\n    branches:\n      - master\n', 1)),
        ('PR skips documentation inputs', source.replace('  pull_request:\n', '  pull_request:\n    paths-ignore:\n      - "docs/**"\n', 1)),
        ('quoted PR documentation filter', source.replace('  pull_request:\n', '  pull_request:\n    "paths-ignore": ["docs/**"]\n', 1)),
        ('repeated PR trigger hides documentation filter', source.replace('  pull_request:\n', '  pull_request:\n  pull_request:\n    paths-ignore: ["docs/**"]\n', 1)),
        ('automatic Windows jobs', source.replace("github.event_name == 'schedule'", "github.event_name != 'workflow_dispatch'")),
        ('schedule loses coverage', source.replace("github.event_name == 'schedule'", "github.event_name == 'never'")),
        ('schedule narrowed by dispatch input', source.replace("github.event_name == 'workflow_dispatch' && (inputs.windows_only || inputs.windows_smoke_only)", '(inputs.windows_only || inputs.windows_smoke_only)')),
        ('schedule narrowed by windows_smoke_only input', source.replace("github.event_name == 'workflow_dispatch' && inputs.windows_smoke_only", 'inputs.windows_smoke_only')),
        ('schedule narrowed by per_pr_only input', source.replace("github.event_name == 'workflow_dispatch' && inputs.per_pr_only", 'inputs.per_pr_only')),
        ('schedule narrowed by compiler input', source.replace("github.event_name == 'workflow_dispatch' && inputs.ocaml_compiler", 'inputs.ocaml_compiler')),
        ('the build matrix back on pull requests', source.replace(build_guard, '  run:\n', 1)),
        ('the build matrix on pull requests through a guard that selects them',
         source.replace(build_guard, "  run:\n    if: github.event_name != 'never'\n", 1)),
        ('the build matrix off the schedule',
         source.replace(build_guard, "  run:\n    if: github.event_name == 'workflow_dispatch'\n", 1)),
        ('the build matrix left on in per_pr_only dispatch',
         source.replace(build_guard, "  run:\n    if: github.event_name != 'pull_request'\n", 1)),
        ('per_pr_only combined with windows_only skips the refusing build matrix',
         source.replace(build_guard, build_guard.replace(' && !inputs.windows_only', '', 1), 1)),
        ('per_pr_only combined with windows_smoke_only skips the refusing build matrix',
         source.replace(build_guard, build_guard.replace(' && !inputs.windows_smoke_only', '', 1), 1)),
        ('per_pr_only combined with compiler dispatch skips the refusing build matrix',
         source.replace(build_guard, build_guard.replace(" && inputs.ocaml_compiler == '5.5.x'", '', 1), 1)),
        ('triage notification left on in per_pr_only dispatch',
         source.replace('(inputs.expected_sha || inputs.per_pr_only || inputs.windows_smoke_only)',
                        '(inputs.expected_sha || inputs.windows_smoke_only)', 1)),
        ('triage notification left on in windows_smoke_only dispatch',
         source.replace('(inputs.expected_sha || inputs.per_pr_only || inputs.windows_smoke_only)',
                        '(inputs.expected_sha || inputs.per_pr_only)', 1)),
        ('triage notification left on in pinned expected_sha dispatch',
         source.replace('(inputs.expected_sha || inputs.per_pr_only || inputs.windows_smoke_only)',
                        '(inputs.per_pr_only || inputs.windows_smoke_only)', 1)),
        ('windows_smoke_only leaves train job in the matrix',
         source.replace("inputs.windows_smoke_only\n          && '[]'",
                        "inputs.windows_smoke_only\n          && '[{\"os\": \"windows-latest\", \"ocaml-compiler\": \"5.5.x\", \"suite\": \"train\"}]'", 1)),
        ('Defender exclusion left on in windows_smoke_only',
         source.replace(defender_step, defender_step.replace(defender_if, "      if: runner.os == 'Windows'\n", 1), 1)),
        ('Verify dispatch commit bypassed on per_pr_only combination',
         source.replace(verify_dispatch_if,
                        "    - name: Verify dispatch commit\n      if: github.event_name == 'workflow_dispatch' && !inputs.per_pr_only\n", 1)),
        ('Windows opam cache restore loses id',
         source.replace(cache_restore_id, "    - name: Restore opam dependency archives (Windows)\n", 1)),
        ('PowerShell build step left on in windows_smoke_only',
         source.replace(win_build_if, "    - if: ${{ !matrix.shard && runner.os == 'Windows' }}\n", 1)),
        ('host probe left on in windows_smoke_only',
         source.replace(host_probe_step, host_probe_step.replace(host_probe_if, '', 1), 1)),
        ('Windows host verification left on in windows_smoke_only',
         source.replace(host_verify_win_if, "      if: ${{ runner.os == 'Windows' }}\n", 1)),
        ('cc census upload left on in windows_smoke_only failure',
         source.replace(census_upload_if, '      if: ${{ failure() }}\n', 1)),
        ('Windows failed dune rules listing left on in windows_smoke_only failure',
         source.replace(failed_rules_win_if, "      if: ${{ failure() && runner.os == 'Windows' }}\n", 1)),
        ('Git Bash smoke runs after failed Verify dispatch commit',
         source.replace(smoke_step_if, "      if: ${{ !cancelled() && runner.os == 'Windows' && matrix.suite != 'train' }}\n", 1)),
        ('smoke dispatch runs without Dune',
         source.replace(smoke_step_if, smoke_step_if.replace(smoke_dune_ready, "'success' == 'success'"), 1)),
        ('nightly smoke uses cache lookup as Dune readiness',
         source.replace(smoke_step_if, smoke_step_if.replace(
             full_dune_ready, "(github.event_name == 'schedule' && steps.windows-opam-cache.outcome == 'success' || "
             "github.event_name != 'schedule' && " + full_dune_ready + ")"), 1)),
        ('windows_only smoke uses cache lookup as Dune readiness',
         source.replace(smoke_step_if, smoke_step_if.replace(
             full_dune_ready, "(inputs.windows_only && steps.windows-opam-cache.outcome == 'success' || "
             "!inputs.windows_only && " + full_dune_ready + ")"), 1)),
        ('Git Bash smoke skipped in windows_smoke_only',
         source.replace(smoke_step_if, "      if: ${{ !cancelled() && runner.os == 'Windows' && matrix.suite != 'train' && !inputs.windows_smoke_only }}\n", 1)),
        ('formatting in the Windows fallback', source.replace("  fmt:\n    if: " + scheduled_text, "  fmt:\n    if: github.event_name != 'never'")),
        ('harnesses in the Windows fallback', source.replace("  harnesses:\n    if: " + scheduled_text, "  harnesses:\n    if: github.event_name != 'never'")),
        ('real-dune shell harnesses in the Windows fallback', source.replace("  harness-real-dune:\n    if: " + scheduled_text, "  harness-real-dune:\n    if: github.event_name != 'never'")),
        ('Dune-floor promotion harnesses in the Windows fallback', source.replace("  promotion-floor:\n    if: " + side_guard, "  promotion-floor:\n    if: github.event_name != 'never'")),
        ('CPU-torch benchmark tests in the Windows fallback', source.replace("  torch-runner:\n    if: " + side_guard, "  torch-runner:\n    if: github.event_name != 'never'")),
        ('a per-PR side job in the compiler dispatch', source.replace(side_guard, "github.event_name != 'workflow_dispatch' || !inputs.windows_only && !inputs.windows_smoke_only", 1)),
        ('compiler dispatch builds the ordinary compiler', source.replace(compiler_axis, "&& '[\"5.5.x\"]'")),
        ('compiler dispatch keeps macOS', source.replace("&& '[\"ubuntu-latest\"]'", "&& '[\"ubuntu-latest\", \"macos-latest\"]'")),
        ('compiler dispatch keeps the 5.5 shards and train', source.replace("inputs.ocaml_compiler != '5.5.x'\n          && '[]'", "inputs.ocaml_compiler == 'never'\n          && '[]'")),
        ('compiler dispatch combined with the Windows fallback', source.replace("&& !inputs.windows_only && !inputs.windows_smoke_only\n", "&& !inputs.windows_smoke_only\n", 1)),
        ('compiler dispatch combined with windows_smoke_only', source.replace("&& !inputs.windows_only && !inputs.windows_smoke_only\n", "&& !inputs.windows_only\n", 1)),
        ('scheduled floor not dispatchable', source.replace('          - 5.5.x\n          - 5.3.x\n', '          - 5.5.x\n', 1)),
        ('compiler input defaults to the floor', source.replace('          - 5.3.x\n        default: 5.5.x\n', '          - 5.3.x\n        default: 5.3.x\n', 1)),
        ('compiler input as free text', source.replace('        type: choice\n', '        type: string\n', 1)),
        ('a new side job without the Windows-fallback guard', extra_job('new-side-job')),
        ('a new side job without the windows_smoke_only guard',
         extra_job('new-side-job', "    if: github.event_name != 'workflow_dispatch' || !inputs.windows_only && inputs.ocaml_compiler == '5.5.x'\n")),
        ('a scheduled side job in the Windows fallback',
         extra_job('new-scheduled-job', "    if: github.event_name == 'schedule' || github.event_name == 'workflow_dispatch'\n")),
        ('a scheduled side job in per_pr_only dispatch',
         extra_job('new-scheduled-job', "    if: github.event_name == 'schedule' || github.event_name == 'workflow_dispatch' && !inputs.windows_only && !inputs.windows_smoke_only && inputs.ocaml_compiler == '5.5.x'\n")),
        ('a scheduled side job in windows_smoke_only dispatch',
         extra_job('new-scheduled-job', "    if: github.event_name == 'schedule' || github.event_name == 'workflow_dispatch' && !inputs.windows_only && !inputs.per_pr_only && inputs.ocaml_compiler == '5.5.x'\n")),
        ('a scheduled side job per PR',
         extra_job('new-scheduled-job', "    if: github.event_name == 'schedule' || github.event_name != 'never'\n")),
        ('a scheduled side job off the schedule',
         extra_job('new-scheduled-job', "    if: github.event_name == 'schedule' || github.event_name == 'never'\n")),
        *scheduled_mutants,
        *smoke_side_mutants,
        *per_pr_drop_mutants,
        ('ordinary-dispatch shard dropped', source[:source.rindex(second)] + source[source.rindex(second) + len(second):]),
        ('scheduled shard dropped', source.replace(second, '', 1)),
        ('shard renumbered', source.replace(second, second.replace('2/3', '2/2'), 1)),
        ('floor job sharded', source.replace('"ocaml-compiler": "5.3.x", "suite": "main"}', '"ocaml-compiler": "5.3.x", "suite": "main", "shard": "1/1"}')),
        ('suite alias drift', source.replace("'@default @runtest @bin-smoke'", "'@default @runtest'")),
        ('unsharded bash build without pipefail',
         source.replace("    - if: ${{ !matrix.shard && runner.os != 'Windows' }}\n      shell: bash\n",
                        "    - if: ${{ !matrix.shard && runner.os != 'Windows' }}\n", 1)),
        ('shard balance on partial reruns', source.replace(" && github.run_attempt == '1'", "", 1)),
        ('sharded build without pipefail',
         source.replace('      if: ${{ matrix.shard }}\n      shell: bash\n',
                        '      if: ${{ matrix.shard }}\n', 1)),
        ('the timestamp step renamed', source.replace('Build the shard', 'Compile the shard', 1)),
        ('PowerShell build exits with the pipe status', source.replace('        exit $LASTEXITCODE\n', '', 1)),
        ('PowerShell build names its aliases as literals',
         source.replace("@($env:SUITE_TARGETS -split ' ')", '@default @runtest @bin-smoke', 1)),
        ('ordinary-dispatch train shard dropped', source.replace(',\n               ' + train_last, "]'", 1)),
        ('scheduled train shard dropped', source.replace(train_second, '', 1)),
        ('train back on macOS in the ordinary dispatch', source[:source.rindex(train_last)] + train_second
         + ' {"os": "macos-latest", "ocaml-compiler": "5.5.x", "suite": "train"}]\'' + source[source.rindex(train_last) + len(train_last):]),
        ('scheduled macOS train dropped', source.replace('               {"os": "macos-latest", "ocaml-compiler": "5.5.x", "suite": "train"},\n', '', 1)),
        ('an unsharded ubuntu train beside its shards', source.replace(train_second, train_second + ' {"os": "ubuntu-latest", "ocaml-compiler": "5.5.x", "suite": "train"},', 1)),
        ('a shard of a suite ci-shard.sh does not cut', source.replace('"suite": "train"}]\'', '"suite": "train", "shard": "1/1"}]\'', 1)),
        ('sharded step drops the suite', source.replace('targets "$SHARD" "$SUITE")', 'targets "$SHARD")')),
        ('sharded step reads no suite', source.replace('        SUITE: ${{ matrix.suite }}\n', '')),
    ):
        assert mutant != source, label
        try:
            controls(mutant)
        except AssertionError:
            print('PASS rejected mutant:', label)
        else:
            raise AssertionError('accepted mutant: ' + label)



elif leg == 'env-triggers':
    def env_controls(text):
        unfiltered_triggers(text, ('push',))
        trigger = text.split('\non:\n', 1)[1].split('\nconcurrency:', 1)[0]
        blocks = re.findall(r'^  pull_request: *\n(.*?)(?=^  [a-z_]+:|\Z)', trigger, re.M | re.S)
        assert len(blocks) == 1, 'pull_request trigger absent, repeated or unsupported'
        lines = [line for line in blocks[0].splitlines() if line.strip() and not line.lstrip().startswith('#')]
        # Only this shape is read: a `paths:` list of double-quoted patterns. Anything else (a
        # paths-ignore, an unquoted or negated pattern) fails rather than being taken for a filter.
        assert lines[:1] == ['    paths:'], 'ci-env.yml per PR is not filtered by a paths list: %s' % lines[:1]
        assert all(re.fullmatch(r'      - "[^"!]+"', line) for line in lines[1:]), 'unsupported paths entry'
        paths = [line.strip()[3:-1] for line in lines[1:]]
        assert paths == ENV_PR_PATHS, 'ci-env.yml runs per PR for %s' % paths
        concurrency = text.split('\nconcurrency:\n', 1)[1].split('\njobs:', 1)[0] + '\n'
        assert "  cancel-in-progress: ${{ github.event_name == 'pull_request' }}\n" in concurrency, \
            'ci-env.yml cancels more than superseded PR runs'


    env_controls(env_source)
    # GitHub's `*` does not cross `/`: the patterns reach the opam files only while
    # every one of them sits at the root.
    nested = subprocess.run(['git', '-C', str(root), 'ls-files', '--',
                             '*/*.opam', '*/*.opam.template', '*/dune-project'],
                            capture_output=True, text=True, check=True).stdout.split()
    assert not nested, 'opam inputs below the root, which the per-PR paths filter does not match: %s' % nested
    print('PASS ci-env.yml runs on every master push, and per PR only for the opam inputs and itself, cancelling only superseded PR runs')
    for label, mutant in (
        ('ci-env.yml without push', env_source.replace('  push:\n    branches:\n      - master\n', '', 1)),
        ('ci-env.yml push off master', env_source.replace('      - master\n', '      - main\n', 1)),
        ('ci-env.yml back on every PR', env_source.replace('  pull_request:\n    paths:\n' + ''.join('      - "%s"\n' % p for p in ENV_PR_PATHS), '  pull_request:\n', 1)),
        ('ci-env.yml per PR without dune-project', env_source.replace('      - "dune-project"\n', '', 1)),
        ('ci-env.yml per PR by a paths-ignore', env_source.replace('  pull_request:\n    paths:\n', '  pull_request:\n    paths-ignore:\n', 1)),
        ('ci-env.yml push filtered by paths', env_source.replace('    branches:\n      - master\n', '    branches:\n      - master\n    paths:\n      - "*.opam"\n', 1)),
        ('ci-env.yml cancels push runs', env_source.replace("cancel-in-progress: ${{ github.event_name == 'pull_request' }}", 'cancel-in-progress: true', 1)),
    ):
        assert mutant != env_source, label
        try:
            env_controls(mutant)
        except AssertionError:
            print('PASS rejected mutant:', label)
        else:
            raise AssertionError('accepted mutant: ' + label)



elif leg == 'train-shards':
    # The `train` shards together build exactly the tier `@train` builds. The tier
    # is read here on its own terms -- each tracked dune file's top-level `train`
    # aggregate, its `(alias train-<name>)` deps -- a reader deliberately simpler
    # than ci-shard.sh's, so a disagreement between the two is a red, not a shared
    # blind spot. ci-shard.sh's train mode runs no dune, so this needs none.
    listed = subprocess.run(['git', '-C', str(root), 'ls-files', '--', 'dune', '*/dune'],
                            capture_output=True, text=True, check=True).stdout.split()
    tier = set()
    for path in listed:
        prefix = '' if '/' not in path else path.rsplit('/', 1)[0] + '/'
        code = re.sub(r';[^\n]*', '', (root / path).read_text())
        for stanza in re.split(r'\n(?=\()', '\n' + code):
            if re.match(r'\(alias\s+\(name\s+train\)', stanza):
                tier |= {'@@' + prefix + name for name in re.findall(r'\(alias\s+(train-[^\s()]+)\s*\)', stanza)}
    assert len(tier) >= 2, 'no train tier found: %s' % sorted(tier)


    def train_shards(n):
        out = []
        for k in range(1, n + 1):
            run = subprocess.run([str(root / 'tools/ci-shard.sh'), 'targets', '%d/%d' % (k, n), 'train'],
                                 capture_output=True, text=True)
            assert run.returncode == 0, 'ci-shard.sh targets %d/%d train: %s' % (k, n, run.stderr)
            out.append(run.stdout.split())
        return out


    def partitions(shards, whole):
        # Every shard nonempty, none sharing a target, together exactly WHOLE.
        flat = [t for shard in shards for t in shard]
        return all(shards) and len(flat) == len(set(flat)) and set(flat) == whole


    group = ('ubuntu-latest', '5.5.x', 'train')
    for event in ('workflow_dispatch', 'schedule'):
        # The ordinary dispatch: the input's default compiler, not the empty input of another event.
        counts = unshard(sorted(raw_jobs(source, event, False, compiler_input(source)[1])))[1]
        assert group in counts, '%s runs no ubuntu train shards' % event
        shards = train_shards(counts[group])
        assert partitions(shards, tier), '%s: the %d train shards %s are not a partition of %s' % (
            event, counts[group], shards, sorted(tier))
        # The oracle discriminates: a lost shard, a member it does not carry.
        assert not partitions(shards[:-1], tier) and not partitions(shards, tier | {'@@x/train-ghost'})
    print('PASS the train shards partition the tier the train aggregates define, every shard nonempty')


elif leg == 'workflow-readers':
    # Reader regression: script payload can itself contain YAML-like keys and lists.
    payload = "cat <<'EOF'\n- keep this dash\nrun: keep this text\nEOF\n"
    for header in ('    - run: |\n', '      run: |\n'):
        assert workflow_script(header + ''.join('        ' + line + '\n'
                                               for line in payload.splitlines())) == payload
    print('PASS workflow_script preserves list dashes and run keys inside script bodies')


    # Block lists outside the step list or inside a step are not step boundaries.
    for indent in (4, 6):
        fixture = ('jobs:\n  fixture:\n    needs:\n      - dependency\n    steps:\n'
                   + ' ' * indent + '- uses: external/action@v1\n'
                   + ' ' * (indent + 2) + 'with:\n'
                   + ' ' * (indent + 4) + 'items:\n'
                   + ' ' * (indent + 4) + '- nested\n'
                   + ' ' * indent + '- run: true\n')
        entries = workflow_steps(fixture, 'fixture')
        assert len(entries) == 2 and '- nested' in entries[0]
        assert workflow_script(entries[1]) == 'true\n'
    print('PASS workflow_steps follows the steps list indentation, excluding other block lists')

    # Exercise both list indents, including a step key below a four-space comment.
    fixture = ('jobs:\n  fixture:\n    steps:\n'
               '      - name: Sample step\n'
               '        run: |\n'
               '          # script comment\n'
               '          echo hi\n'
               '    # YAML comment\n'
               '        if: false\n')
    step = named_step(fixture, 'fixture', 'Sample step')
    assert step_keys(step) == {'name', 'run', 'if'}
    assert workflow_script(step) == '# script comment\necho hi\n'
    assert step_keys(
        '    - name: Sample step\n'
        '      # comment inside step\n'
        '\n'
        '      env:\n'
        '        FOO: bar\n'
        '       seven-space-value\n'
        '      run: |\n'
        '        echo hi\n'
        '    # trailing step comment\n'
    ) == {'name', 'env', 'run'}
    assert step_keys(
        '      id: run-legs\n'
        '      run: true\n'
    ) == {'id', 'run'}
    for label, bad_step, bad_line in (
            ('single-quoted key', "      'continue-on-error': true\n      run: true\n",
             "      'continue-on-error': true"),
            ('double-quoted key', '      "if": false\n      run: true\n',
             '      "if": false'),
            ('space before colon', '      if : false\n      run: true\n',
             '      if : false'),
            ('missing space after colon', '      if:false\n      run: true\n',
             '      if:false'),
            ('explicit ? key', '      ? continue-on-error\n      run: true\n',
             '      ? continue-on-error'),
            ('flow mapping body line', '      {continue-on-error: true}\n      run: true\n',
             '      {continue-on-error: true}'),
            ('flow mapping first line', '    - {name: sample, run: true}\n',
             '    - {name: sample, run: true}'),
            ('quoted key on first line', "    - 'continue-on-error': true\n      run: true\n",
             "    - 'continue-on-error': true"),
            ('second list item line', '    - name: first\n    - run: second\n',
             '    - run: second'),
            ('five-space key indentation', '     id: bad\n      run: true\n',
             '     id: bad'),
            ('tab-indented comment', '\t# tab comment\n      run: true\n',
             '\t# tab comment'),
            ('quoted key in a six-space list', step.replace('if: false', '"if": false'),
             '        "if": false'),
    ):
        rejects_order(step_keys, bad_step, 'step_keys rejects ' + label,
                      'unsupported key syntax: ' + bad_line)
    print('PASS step_keys accepts only its four closed step line forms and refuses every other line')



elif leg == 'step-order':

    main_config_order(source)
    shard_trace_order(source)
    print('PASS shard trace survives direct dune commands until weighing (script/action bodies not inspected)')
    env_release_order(env_source)
    print('PASS OCANNL configuration dune steps follow the shard build')
    print('PASS ci-env dune steps after the package build use --release')
    steps = workflow_steps(source, 'run')
    shard = steps[shard_build(steps)]
    configured_steps = [step for step in steps[shard_build(steps) + 1:]
                        if dune_commands(step) and configured(step)]
    assert configured_steps, 'no configured dune step to exercise the order check'
    assert any(
        step.splitlines()[0] == '    - name: Check all-modules traced build and traced runtime tests'
        for step in configured_steps
    ), 'all-modules traced build step missing from configured dune steps'
    for step in configured_steps:
        mutant = source.replace(step, '', 1).replace(shard, step + shard, 1)
        rejects_order(main_config_order, mutant, 'configured step moved before shard build',
                      'configuration dune step precedes shard build')
    weigh = steps[shard_weighing(steps)]
    trace_reason = 'dune command overwrites shard trace before weighing'
    print('Refusal reason:', trace_reason,
          '(direct one-line commands only; script/action bodies are not inspected)')
    for step in configured_steps:
        mutant = source.replace(step, '', 1).replace(weigh, step + weigh, 1)
        rejects_order(shard_trace_order, mutant, 'dune step moved between shard build and weighing',
                      trace_reason)
    for label, extra in (
        ('inline dune between build and weighing', '    - run: dune build @check\n'),
        ('block dune between build and weighing',
         '    - run: |\n        opam exec -- dune build @check\n'),
    ):
        rejects_order(shard_trace_order, source.replace(weigh, extra + weigh, 1), label,
                      trace_reason)
    # Same-step commands and weighing-step commands share the trace hazard.
    build_line, = [line for line in shard.splitlines(keepends=True)
                   if 'dune build $targets' in line]
    for suffix in ('\n        dune build @check', ' && dune build @check'):
        mutant = source.replace(build_line, build_line.rstrip('\n') + suffix + '\n', 1)
        rejects_order(shard_trace_order, mutant, 'dune after targets in shard step', trace_reason)
    mutant = source.replace(weigh, weigh.replace('      run: |\n',
                            '      run: |\n        dune build @check\n', 1), 1)
    rejects_order(shard_trace_order, mutant, 'dune in weighing step', trace_reason)
    for label, mutant, reason in (
        ('missing target build command', source.replace('dune build $targets', 'dune build @check', 1),
         'shard target build command missing or repeated'),
        ('repeated target build command', source.replace(build_line, build_line + build_line, 1),
         'shard target build command missing or repeated'),
        ('missing weigh step', source.replace(weigh, '', 1), 'shard weighing build missing or repeated'),
        ('repeated weigh step', source.replace(weigh, weigh + weigh, 1), 'shard weighing build missing or repeated'),
        ('repeated weigh step with another name', source.replace(weigh, weigh +
         weigh.replace("Weigh the shard's units", 'Another weighing'), 1),
         'shard weighing build missing or repeated'),
        ('weigh before build', source.replace(weigh, '', 1).replace(shard, weigh + shard, 1),
         'weighing must follow shard build'),
    ):
        rejects_order(shard_trace_order, mutant, label, reason)
    shard_trace_order(source.replace("- name: Weigh the shard's units\n",
                                    '- name: Renamed weighing\n', 1))
    print('PASS weighing identity follows its command through a step rename')
    for harmless in ('    - run: echo dune build is done\n',
                     '    - run: echo "trace ready"\n'):
        shard_trace_order(source.replace(weigh, harmless + weigh, 1))
    print('PASS non-dune steps may separate shard build and weighing')
    # A known dune-calling script is still outside dune_commands' direct-command
    # boundary. Pin that limit rather than imply transitive script inspection.
    shard_trace_order(source.replace(weigh,
        '    - run: tools/test-typecheck-scan-cases.sh --only "#project"\n' + weigh, 1))
    print('PASS script calls remain outside direct-command trace protection')
    # Also exercise run-line configuration through both supported scalar forms.
    for label, early in (
        ('inline configured dune before shard build',
         '    - run: OCANNL_LOG_LEVEL_CC_BACKEND=3 opam exec -- dune build @check\n'),
        ('block configured dune before shard build',
         '    - run: |\n        export OCANNL_LOG_LEVEL_CC_BACKEND=3\n        opam exec -- dune build @check\n'),
    ):
        mutant = source.replace(shard, early + shard, 1)
        rejects_order(main_config_order, mutant, label, 'configuration dune step precedes shard build')
    # Non-dune steps may follow -p; an unconfigured dune may precede the shard.
    main_config_order(source.replace(shard, '    - run: opam exec -- dune build @check\n' + shard, 1))
    env_steps = workflow_steps(env_source, 'clean-room')
    package = env_steps[package_build(env_steps)]
    for label, later in (
        ('ci-env dev check moved after package build', '    - run: opam exec -- dune build @check\n'),
        ('ci-env dev check in a block after package build',
         '    - run: |\n        opam exec -- dune build @check\n'),
    ):
        # The same command before -p is allowed; moving it past -p must fail.
        env_release_order(env_source.replace(package, later + package, 1))
        rejects_order(env_release_order, env_source.replace(package, package + later, 1),
                      label, 'dune after package build lacks --release')
    for harmless in (
        '    - run: echo "dune build is done"\n',
        '    - run: echo dune build is done\n',
    ):
        env_release_order(env_source.replace(package, package + harmless, 1))
    main_config_order(source.replace(shard,
        '    - run: OCANNL_TOOL_HARNESS_STRICT=1 opam exec -- dune build @check\n' + shard, 1))
    main_config_order(source.replace(shard,
        '    - env:\n        OCANNL_TOOL_HARNESS_STRICT: 1\n'
        '      run: opam exec -- dune build @check\n' + shard, 1))
    rejects_order(env_release_order, env_source.replace(package, package +
        '    - run: dune build --release @check && dune build @check\n', 1),
        'a second dev command after a release command', 'dune after package build lacks --release')



elif leg == 'host-evidence':
    # Host evidence (gh-ocannl-1948, gh-ocannl-2120): pin the shared save path,
    # program, configuration directory, nonblocking probe verification, and
    # outcome-aware failure listing, not identical build-command text. ci-env
    # builds from the root then runs from test/config: --release and --root
    # cannot be combined.
    # The shared readers cover direct commands in the current inline/literal dialect.
    probe_name = "Print the host's capabilities"
    verify_name = 'Verify the host probe saved a host line'
    listing_name = 'List the failed dune rules'

    def host_step_body(step):
        # Exclude the name for comparisons between the Windows and Unix copies.
        lines = []
        in_run = False
        for line in step.splitlines()[1:]:
            if line.strip() and not line.startswith('        '):
                in_run = line == '      run: |'
            if in_run or not line.lstrip(' ').startswith('#'):
                lines.append(line)
        return '\n'.join(lines).rstrip()


    def host_evidence(main, clean):
        probe = named_step(main, 'run', probe_name)
        clean_probe = named_step(clean, 'clean-room', probe_name)
        verify = named_step(main, 'run', verify_name)
        verify_win = named_step(main, 'run', verify_name + ' (Windows)')
        clean_verify = named_step(clean, 'clean-room', verify_name)
        listing = named_step(main, 'run', listing_name)
        listing_win = named_step(main, 'run', listing_name + ' (Windows)')
        clean_listing = named_step(clean, 'clean-room', listing_name)
        main_args = shlex.split(workflow_script(probe))
        target, = [arg for arg in main_args if arg.endswith('/host_caps.exe')]
        save, = [arg for arg in main_args if arg.startswith('--save=')]
        assert '      working-directory: test/config\n' in probe, 'matrix probe configuration moved'
        assert '      continue-on-error: true\n' in probe and \
               '      continue-on-error: true\n' in clean_probe, 'host probe error policy drifted'
        assert re.findall(r'^      id: (.+)$', probe, re.M) == ['host-caps'] and \
               re.findall(r'^      id: (.+)$', clean_probe, re.M) == ['host-caps'], \
            'host probe step id missing or drifted'
        commands = dune_commands(clean_probe)
        assert commands and all(command[:2] == ['dune', 'build'] and '--release' in command and
                                '--root' not in command and target in command for command in commands), \
            'host probe needs a release build from the root'
        launches = [shlex.split(line) for line in workflow_script(clean_probe).splitlines()
                    if line.lstrip().startswith('cd ')]
        launch, = launches
        assert launch[:3] == ['cd', 'test/config', '&&'], 'host probe configuration directory drifted'
        executable = '../../_build/default/' + target.removeprefix('./')
        assert launch[3:] == ['opam', 'exec', '--', executable, save], 'host launch or save path drifted'
        # Probe verification follows the probe immediately and stays gated on default success(),
        # so it runs after the continue-on-error probe and skips on an earlier failure.
        clean_steps = workflow_steps(clean, 'clean-room')
        main_steps = workflow_steps(main, 'run')
        clean_probe_idx = clean_steps.index(clean_probe)
        clean_verify_idx = clean_steps.index(clean_verify)
        assert clean_verify_idx == clean_probe_idx + 1, 'ci-env host verification must immediately follow probe'
        main_probe_idx = main_steps.index(probe)
        main_verify_idx = main_steps.index(verify)
        main_verify_win_idx = main_steps.index(verify_win)
        assert (main_verify_idx, main_verify_win_idx) == (main_probe_idx + 1, main_probe_idx + 2), \
            'matrix host verification must immediately follow probe'
        assert not re.search(r'^      if:', clean_verify, re.M), \
            'ci-env host verification must rely on default success() so early failures skip it'
        for step, expected_os in ((verify, 'Linux'), (verify_win, 'Windows')):
            conds = re.findall(r'^      if: (.+)$', step, re.M)
            assert len(conds) == 1, 'matrix host verification needs a single-line if'
            other_os = 'Windows' if expected_os == 'Linux' else 'Linux'
            assert expression(conds[0], 'workflow_dispatch', job_status='success', runner_os=expected_os), \
                'host verification must run after probe on ' + expected_os
            assert not expression(conds[0], 'workflow_dispatch', job_status='success', runner_os=other_os), \
                'host verification must stay scoped to ' + expected_os
            assert not expression(conds[0], 'workflow_dispatch', job_status='failure', runner_os=expected_os), \
                'host verification must skip after an earlier failure'
            assert not expression(conds[0], 'workflow_dispatch', job_status='cancelled', runner_os=expected_os), \
                'host verification must skip when cancelled'
        assert '        HOST_PROBE_OUTCOME: ${{ steps.host-caps.outcome }}\n' in clean_verify, \
            'host verification must pass exact host-caps outcome without fallback'
        verify_cmd = shlex.split(workflow_script(clean_verify))
        assert '--github' in verify_cmd and '--check-host' in verify_cmd and \
               '--host' in verify_cmd and '--host-probe' in verify_cmd, \
            'host verification command flags drifted'
        probe_keys = {'name', 'id', 'continue-on-error', 'run'}
        check_step_keys(probe, probe_keys | {'if', 'working-directory'})
        check_step_keys(clean_probe, probe_keys | {'shell'})
        body_keys = {'name', 'shell', 'env', 'run'}
        check_step_keys(clean_verify, body_keys)
        for guarded_step in (verify, verify_win, listing, listing_win, clean_listing):
            check_step_keys(guarded_step, body_keys | {'if'})

        assert "      if: ${{ runner.os != 'Windows' }}\n" + host_step_body(clean_verify) == host_step_body(verify), \
            'host verification steps drifted between ci.yml and ci-env.yml'
        win_shell = "      shell: 'C:\\Progra~1\\Git\\bin\\bash.exe --noprofile --norc -eo pipefail {0}'\n"
        win_smoke_guard = " && !(github.event_name == 'workflow_dispatch' && inputs.windows_smoke_only)"
        assert host_step_body(verify).replace("runner.os != 'Windows'", "runner.os == 'Windows'" + win_smoke_guard).replace(
            '      shell: bash\n', win_shell) == host_step_body(verify_win), \
            'Windows host verification drifted'
        assert "        HOST_PROBE_OUTCOME: ${{ steps.host-caps.outcome || 'skipped' }}\n" in clean_listing, \
            'host failure listing must pass host-caps outcome with skipped fallback'
        assert '--host-probe "$HOST_PROBE_OUTCOME"' in workflow_script(clean_listing), \
            'host failure listing must forward --host-probe'
        assert host_step_body(clean_listing).replace(
            'failure() }}', "failure() && runner.os != 'Windows' }}") == host_step_body(listing), \
            'host failure listings drifted'
        assert host_step_body(listing).replace(
            "runner.os != 'Windows'", "runner.os == 'Windows'" + win_smoke_guard).replace(
            '      shell: bash\n', win_shell) == host_step_body(listing_win), \
            'Windows host failure listing drifted'
        for step in workflow_steps(clean, 'clean-room'):
            if dune_commands(step):
                assert '      shell: bash\n' in step, 'dune log pipe needs bash pipefail'
                for line in workflow_script(step).splitlines():
                    if dune_commands('      run: ' + line.strip() + '\n'):
                        assert '2>&1 | tee -a "$RUNNER_TEMP/dune-build.log"' in line, 'missing dune build log'


    host_evidence(source, env_source)
    print('PASS ci-env and ci.yml preserve the host probe contract, verification, release builds and failure listing')
    clean_probe_step = named_step(env_source, 'clean-room', probe_name)
    clean_verify_step = named_step(env_source, 'clean-room', verify_name)
    clean_listing_step = named_step(env_source, 'clean-room', listing_name)
    for text, job, check in (
            (source, 'run', lambda text: host_evidence(text, env_source)),
            (env_source, 'clean-room', lambda text: host_evidence(source, text)),
    ):
        rejects_post_comment_key(check, text, job, probe_name, 'timeout-minutes: 1')
        for name in (verify_name, listing_name):
            rejects_post_comment_key(check, text, job, name)
            if job == 'run':
                rejects_post_comment_key(check, text, job, name + ' (Windows)')
    host_evidence(source, env_source.replace(
        clean_listing_step, clean_listing_step + '    # YAML comment after the listing\n', 1))
    for label, mutant, reason in (
        ('host save path drift', env_source.replace(
            clean_probe_step, clean_probe_step.replace('/host-caps.txt', '/lost-host.txt'), 1), 'host launch or save path'),
        ('host probe dev profile', env_source.replace('dune build --release ./tools/host_caps.exe',
                                                     'dune build ./tools/host_caps.exe', 1), 'release build'),
        ('host probe wrong configuration', env_source.replace('cd test/config &&', 'cd test &&', 1), 'configuration directory'),
        ('host probe loses id', env_source.replace('      id: host-caps\n', '', 1), 'step id'),
        ('ci-env verification runs on always()', env_source.replace(
            '    - name: Verify the host probe saved a host line\n',
            '    - name: Verify the host probe saved a host line\n      if: always()\n', 1), 'default success()'),
        ('ci-env verification hides miswired id with skipped fallback', env_source.replace(
            '        HOST_PROBE_OUTCOME: ${{ steps.host-caps.outcome }}\n',
            "        HOST_PROBE_OUTCOME: ${{ steps.host-caps.outcome || 'skipped' }}\n", 1), 'exact host-caps outcome'),
        ('ci-env verification loses --github', env_source.replace('--github --check-host', '--check-host', 1),
         'command flags drifted'),
        ('failure listing loses host', env_source.replace(
            clean_listing_step, clean_listing_step.replace('--host "$RUNNER_TEMP/host-caps.txt" ', '', 1), 1), 'failure listings'),
        ('failure listing loses --host-probe', env_source.replace(
            clean_listing_step, clean_listing_step.replace(' --host-probe "$HOST_PROBE_OUTCOME"', '', 1), 1),
         'forward --host-probe'),
        ('failure listing gains a script comment', env_source.replace(
            clean_listing_step, clean_listing_step.replace('      run: |\n',
                                                          '      run: |\n        # script comment\n', 1), 1),
         'host failure listings drifted'),
        ('build log loses pipefail', env_source.replace('      shell: bash\n      run: opam exec -- dune build',
                                                       '      run: opam exec -- dune build', 1), 'bash pipefail'),
        ('a fourth build omits logging', env_source.replace('    - name: Smoke test',
            '    - name: Extra build\n      shell: bash\n      run: dune build --release @check\n    - name: Smoke test', 1),
         'missing dune build log'),
    ):
        assert mutant != env_source, label
        rejects_order(lambda text: host_evidence(source, text), mutant, label, reason)
    win_verify_step = named_step(source, 'run', verify_name + ' (Windows)')
    win_listing_step = named_step(source, 'run', listing_name + ' (Windows)')
    for label, mutant, reason in (
        ('ci.yml verification runs on failure', source.replace(
            "      if: ${{ runner.os != 'Windows' }}\n",
            "      if: ${{ !cancelled() && runner.os != 'Windows' }}\n", 1), 'earlier failure'),
        ('ci.yml Windows verification drifts', source.replace(
            win_verify_step, win_verify_step.replace('--github --check-host', '--check-host', 1), 1),
         'Windows host verification drifted'),
        ('ci.yml Windows failure listing drifts', source.replace(
            win_listing_step, win_listing_step.replace(' --host-probe "$HOST_PROBE_OUTCOME"', '', 1), 1),
         'Windows host failure listing drifted'),
    ):
        assert mutant != source, label
        rejects_order(lambda text: host_evidence(text, env_source), mutant, label, reason)


    # Execute the actual extracted probe, verification and failure-listing steps
    # across all reachable host-probe states:
    # 1. probe succeeded with a saved host line
    # 2. probe failed (e.g. gh-ocannl-1948 dune arg failure) -- nonblocking ::warning + failure record
    # 3. probe exited 0 without saving a valid host line -- nonblocking ::warning + failure record
    # 4. probe never ran (earlier build failure) -- no ::warning, distinct never-ran record
    # 5. miswired empty outcome -- fail closed (exit 2)
    probe_script = workflow_script(clean_probe_step)
    verify_script = workflow_script(clean_verify_step)
    listing_script = workflow_script(clean_listing_step)
    host_line = 'OCANNL host: cpu=fixture\n'
    warn_line = '::warning title=Host probe::no host line (probe failed)'

    # End-to-end simulation of gh-ocannl-1948: dune fails inside the ci-env probe step.
    sim = Path(sys.argv[2]) / 'host-evidence-sim-1948'
    sim_bin = sim / 'bin'
    sim_bin.mkdir(parents=True)
    stub_opam = sim_bin / 'opam'
    stub_opam.write_text('#!/bin/sh\necho "Error: dune arg parse failure" >&2\nexit 1\n')
    stub_opam.chmod(0o755)
    (sim / 'host-caps.txt').write_text(host_line)  # stale file must be cleared
    sim_env = dict(os.environ, RUNNER_TEMP=str(sim),
                   PATH=str(sim_bin) + os.pathsep + os.environ.get('PATH', ''))
    probe_run = subprocess.run(['bash', '-eo', 'pipefail', '-c', probe_script.replace('${{ runner.temp }}', str(sim))],
                               cwd=root, env=sim_env, capture_output=True, text=True)
    assert probe_run.returncode != 0 and not (sim / 'host-caps.txt').exists(), (probe_run.returncode, probe_run.stdout, probe_run.stderr)
    sim_verify = subprocess.run(['bash', '-eo', 'pipefail', '-c', verify_script], cwd=root,
                                env=dict(os.environ, RUNNER_TEMP=str(sim), HOST_PROBE_OUTCOME='failure'),
                                capture_output=True, text=True)
    assert sim_verify.returncode == 0 and 'no host line (probe failed)' in sim_verify.stdout and warn_line in sim_verify.stdout, \
        (sim_verify.returncode, sim_verify.stdout, sim_verify.stderr)
    sim_list = subprocess.run(['bash', '-eo', 'pipefail', '-c', listing_script], cwd=root,
                              env=dict(os.environ, RUNNER_TEMP=str(sim), HOST_PROBE_OUTCOME='failure'),
                              capture_output=True, text=True)
    assert sim_list.returncode == 1 and sim_list.stdout.startswith('no host line (probe failed)\n') and \
           'dune arg parse failure' in sim_list.stdout, (sim_list.returncode, sim_list.stdout, sim_list.stderr)

    for case, outcome, file_content, want_warn, want_prefix in (
        ('probe-succeeded', 'success', host_line, False, host_line),
        ('probe-failed-no-file', 'failure', None, True, 'no host line (probe failed)\n'),
        ('probe-failed-stale-file', 'failure', host_line, True, 'no host line (probe failed)\n'),
        ('probe-exit0-no-file', 'success', None, True, 'no host line (probe failed)\n'),
        ('probe-exit0-empty-file', 'success', '', True, 'no host line (probe failed)\n'),
        ('probe-never-ran', 'skipped', None, False, 'no host line (probe never ran)\n'),
        ('probe-never-ran-stale', 'skipped', host_line, False, 'no host line (probe never ran)\n'),
    ):
        fixture = Path(sys.argv[2]) / ('host-evidence-' + case)
        fixture.mkdir()
        (fixture / 'dune-build.log').write_text('File "fixture.ml", line 1, characters 0-1:\nError: fixture build failure\n')
        if file_content is not None:
            (fixture / 'host-caps.txt').write_text(file_content)
        env = dict(os.environ, RUNNER_TEMP=str(fixture), HOST_PROBE_OUTCOME=outcome)
        checked = subprocess.run(['bash', '-eo', 'pipefail', '-c', verify_script], cwd=root,
                                 env=env, capture_output=True, text=True)
        assert checked.returncode == 0, (case, checked.returncode, checked.stdout, checked.stderr)
        if want_warn:
            assert warn_line in checked.stdout and 'no host line (probe failed)' in checked.stdout, (case, checked.stdout)
        else:
            assert checked.stdout == '', (case, checked.stdout)
        listed = subprocess.run(['bash', '-eo', 'pipefail', '-c', listing_script], cwd=root,
                                env=env, capture_output=True, text=True)
        assert listed.returncode == 1 and 'fixture build failure' in listed.stdout, \
            (case, listed.returncode, listed.stdout, listed.stderr)
        assert listed.stdout.startswith(want_prefix), (case, listed.stdout)
        assert '::warning' not in listed.stdout, (case, listed.stdout)

    # Miswired empty outcome fails closed on the verification step.
    bad_env = dict(os.environ, RUNNER_TEMP=str(sim), HOST_PROBE_OUTCOME='')
    miswired = subprocess.run(['bash', '-eo', 'pipefail', '-c', verify_script], cwd=root,
                              env=bad_env, capture_output=True, text=True)
    assert miswired.returncode == 2, (miswired.returncode, miswired.stdout, miswired.stderr)
    print('PASS ci-env and ci.yml host verification and failure listing cover succeeded, failed, and never-ran separately')



elif leg == 'depexts':
    # Hermetic depext listing (gh-ocannl-1917): run all three actual scripts, with
    # only their external commands in PATH, no opam switch or Debian host required.
    def install_mode_flags(step):
        # The inline opam install dialect used by these system-dependency steps.
        # ci-env installs both system and opam dependencies in this one command;
        # the other workflows use a separate --depext-only install.
        commands = re.findall(r'^ +run: (opam install .+)$', step, re.M)
        assert len(commands) == 1, 'system-dependency install needs one inline opam install'
        args = shlex.split(commands[0])[2:]
        assert args.count('.') == 1 and '--deps-only' in args, commands[0]
        selected = set()
        for arg in args:
            if arg in ('.', '--deps-only', '--depext-only', '--yes'):
                continue
            if arg in ('--with-test', '--with-doc'):
                selected.add(arg)
            else:
                assert re.fullmatch(r'-[ydt]+', arg), 'unsupported install option: ' + arg
                selected.update({'d': '--with-doc', 't': '--with-test'}[char]
                                for char in arg[1:] if char != 'y')
        return [flag for flag in ('--with-test', '--with-doc') if flag in selected]


    def depext_workflow_steps(text, job, listing, install, *, linux):
        depext_step = named_step(text, job, listing)
        install_step = named_step(text, job, install)
        guard_keys = {'if'} if linux else set()
        check_step_keys(depext_step, {'name', 'id', 'shell', 'run'} | guard_keys)
        check_step_keys(install_step, {'name', 'run'} | guard_keys)
        return depext_step, install_step


    workflows = root / '.github/workflows'
    depext_steps, depext_flags, install_steps = {}, {}, {}
    for name, job, suffix, install in (
        ('ci.yml', 'run', ' (Linux)', 'Install system dependencies'),
        ('gh-pages-api.yml', 'build', '', 'Install system dependencies'),
        ('ci-env.yml', 'clean-room', '', 'Install dependencies from the opam files'),
    ):
        text = (workflows / name).read_text()
        listing = "List opam's missing system dependencies" + suffix
        def read_steps(text):
            return depext_workflow_steps(text, job, listing, install, linux=bool(suffix))
        depext_steps[name], install_steps[name] = read_steps(text)
        depext_flags[name] = install_mode_flags(install_steps[name])
        for step_name in (listing, install):
            rejects_post_comment_key(read_steps, text, job, step_name)
    depext_scripts = {name: workflow_script(step) for name, step in depext_steps.items()}


    def identical_depexts(scripts, flags=depext_flags):
        # Only the resolver's flags may differ; don't erase a flag elsewhere in
        # the script (or any other text) and accidentally hide semantic drift.
        normalized = []
        for name, script in scripts.items():
            options = ''.join(' ' + flag for flag in flags[name])
            pattern = r'^(    --resolve="\$request")' + re.escape(options) + r'(\); then)$'
            body, count = re.subn(pattern, r'\1\2', script, flags=re.M)
            assert count == 1, name + ': resolver flags moved or changed'
            normalized.append(body)
        assert len(set(normalized)) == 1, 'depext step copies drifted apart'


    identical_depexts(depext_scripts)
    # A changed install must change the resolver too, even if all resolver bodies
    # still agree. Derive this mutant's expectation from its changed command.
    mutant_flags = dict(depext_flags)
    mutant_flags['ci-env.yml'] = install_mode_flags(install_steps['ci-env.yml'].replace(
        'opam install ', 'opam install --with-doc ', 1))
    try:
        identical_depexts(depext_scripts, mutant_flags)
    except AssertionError as error:
        assert 'ci-env.yml: resolver flags' in str(error), error
        print('PASS rejected mutant: install enables docs but resolver does not')
    else:
        raise AssertionError('accepted install/resolver flag mismatch')
    mutant = dict(depext_scripts)
    mutant['ci-env.yml'] += 'echo drift\n'
    try:
        identical_depexts(mutant)
    except AssertionError as error:
        assert 'drifted apart' in str(error), error
        print('PASS rejected mutant: one depext copy drifts')
    else:
        raise AssertionError('accepted depext copy drift')
    commented = dict(depext_scripts)
    commented['gh-pages-api.yml'] = '# script comment\n' + commented['gh-pages-api.yml']
    rejects_order(identical_depexts, commented, 'one depext script gains a comment', 'drifted apart')


    depext_root = Path(sys.argv[2]) / 'depexts'
    depext_bin = depext_root / 'bin'
    depext_bin.mkdir(parents=True)
    for command in ('sed', 'paste', 'awk'):
        executable = shutil.which(command)
        assert executable, command + ' missing'
        (depext_bin / command).symlink_to(executable)
    for command in ('opam', 'dpkg-query'):
        stub = depext_bin / command
        stub.write_text('#!' + sys.executable + '\n' + '''import json, os, sys
from pathlib import Path
name = Path(sys.argv[0]).name
with open(os.environ['CALLS'], 'a') as log:
    log.write(json.dumps([name] + sys.argv[1:]) + '\\n')
sys.stdout.write(os.environ['LISTED' if name == 'opam' else 'PRESENT'])
sys.exit(int(os.environ['OPAM_RC' if name == 'opam' else 'DPKG_RC']))
''')
        stub.chmod(0o755)
    for package in ('alpha', 'beta'):
        (depext_root / (package + '.opam')).write_text('')


    def depext_case(name, script, case, listed, present, expected, opam_rc=0, dpkg_rc=0):
        output = depext_root / 'output'
        calls = depext_root / 'calls'
        output.write_text('')
        calls.write_text('')
        # GitHub's implicit bash uses -e; explicit shell: bash adds pipefail.
        step = depext_steps[name]
        shells = re.findall(r'^ +shell: (.+)$', step, re.M)
        assert shells in ([], ['bash']), name + ': unsupported step shell'
        options = ['-eo', 'pipefail'] if shells else ['-e']
        env = dict(PATH=str(depext_bin), HOME=str(depext_root), LANG='C',
                   GITHUB_OUTPUT=str(output), CALLS=str(calls), LISTED=listed,
                   PRESENT=present, OPAM_RC=str(opam_rc), DPKG_RC=str(dpkg_rc))
        run = subprocess.run(['/bin/bash'] + options + ['-u', '-c', script], cwd=depext_root,
                             env=env, capture_output=True, text=True, timeout=10)
        context = '%s %s: %s %s' % (name, case, run.stdout, run.stderr)
        assert run.returncode == 0, context
        assert output.read_text() == expected, context + ' output=' + repr(output.read_text())
        invocations = [json.loads(line) for line in calls.read_text().splitlines()]
        want = [['opam', '--cli=2.1', 'list', '--safe', '--color=never', '--external',
                 '--resolve=alpha,beta'] + depext_flags[name]]
        if not opam_rc:
            want.append(['dpkg-query', '-W', '-f=${db:Status-Abbrev}|${Package}|${Provides}\\n'])
        assert invocations == want, context + ' calls=' + repr(invocations)
        warning = ('could not list opam\'s system dependencies' if opam_rc else
                   'could not list the installed packages' if dpkg_rc else '')
        if warning:
            assert '::warning::' + warning in run.stdout, context
        else:
            assert '::warning::' not in run.stdout, context


    def depext_cases(name, script):
        for case, listed, present, expected, opam_rc, dpkg_rc in (
            ('installed', 'libfoo\nlibbar\n', 'ii |libfoo|\nii |libbar|\n', 'packages=\n', 0, 0),
            ('held', 'libheld', 'hi |libheld|\n', 'packages=\n', 0, 0),
            ('provided', 'pkg-config alias other',
             'ii |pkgconf|pkg-config (= 1.8), alias (>= 2), other\n', 'packages=\n', 0, 0),
            ('removed', 'gone virtual-gone unpacked absent',
             'rc |gone|virtual-gone\niU |unpacked|\n',
             'packages=gone virtual-gone unpacked absent\n', 0, 0),
            ('exact names and order', 'foo foobar bar', 'ii |foobar|\n', 'packages=foo bar\n', 0, 0),
            ('empty lists', '', '', 'packages=\n', 0, 0),
            ('empty installed set', 'missing', '', 'packages=missing\n', 0, 0),
            ('opam failure with partial output', 'partial', '', '', 17, 0),
            ('dpkg failure with partial output', 'libfoo absent', 'ii |libfoo|\n', '', 0, 23),
        ):
            depext_case(name, script, case, listed, present, expected, opam_rc, dpkg_rc)


    for name, script in depext_scripts.items():
        depext_cases(name, script)
        print('PASS %s depexts: installed, held, provided, removed, exact names, empty sets, failures' % name)
        # Undo the old provides fix in every copy. The same behavioral oracle must
        # reject it even if all copies drift together, defeating the identity check.
        marker = 'for (i = 1; i <= n; i++)'
        assert script.count(marker) == 1, name + ': provides loop moved'
        broken = script.replace(marker, 'for (i = 1; i <= 0; i++)')
        try:
            depext_cases(name, broken)
        except AssertionError as error:
            assert name + ' provided:' in str(error), error
            print('PASS rejected mutant: %s ignores provided package names' % name)
        else:
            raise AssertionError('accepted broken provides case: ' + name)
    print('PASS the three depext scripts are identical apart from their resolver flags')


elif leg == 'windows-helper':
    # Historical Windows dispatches (gh-ocannl-2613, gh-ocannl-2616): extract the
    # Windows curl DLL step from ci.yml and run it in a shallow old checkout lacking
    # scripts/windows-curl-dlls.sh while GITHUB_WORKFLOW_SHA carries the helper.
    win_shell = "'C:\\Progra~1\\Git\\bin\\bash.exe --noprofile --norc -eo pipefail {0}'"

    def check_windows_helper_step(text):
        step = named_step(text, 'run', 'Check mingw64 curl DLL compatibility (Windows)')
        check_step_keys(step, {'name', 'if', 'shell', 'run'})
        cond = step_single_line(step, 'if', 'Windows curl DLL step')
        assert cond == "runner.os == 'Windows' && !(github.event_name == 'workflow_dispatch' && inputs.windows_smoke_only)", \
            'Windows curl DLL step guard drifted: ' + cond
        shell = step_single_line(step, 'shell', 'Windows curl DLL step')
        assert shell == win_shell, 'Windows curl DLL step shell drifted: ' + shell
        script = workflow_script(step)
        path_line = 'export PATH="/usr/bin:/mingw64/bin:$PATH"\n'
        assert script.count(path_line) == 1, 'Windows curl DLL step PATH export moved or changed'
        rewritten = script.replace(path_line, 'export PATH="$STUB_USR_BIN:$PATH"\n', 1)
        rewritten, n_cygpath = re.subn(r'(?<![\w./-])/usr/bin/cygpath(?=\s)', '"$STUB_USR_BIN/cygpath"', rewritten)
        assert n_cygpath == 2, 'Windows curl DLL step cygpath count changed: %d' % n_cygpath
        rewritten, n_bash = re.subn(r'^/usr/bin/bash(?=\s)', '"$STUB_USR_BIN/bash"', rewritten, flags=re.M)
        assert n_bash == 1, 'Windows curl DLL step bash invocation changed: %d' % n_bash
        assert '/usr/bin' not in rewritten and '/mingw64' not in rewritten, \
            'Windows curl DLL step contains an unrewritten Windows/MSYS path'
        return step, script, rewritten

    win_step, win_script, rewritten_script = check_windows_helper_step(source)
    rejects_post_comment_key(check_windows_helper_step, source, 'run',
                             'Check mingw64 curl DLL compatibility (Windows)')
    win_header = '    - name: Check mingw64 curl DLL compatibility (Windows)\n'
    assert win_step.startswith(win_header), 'Windows curl DLL step header moved'
    for label, mutant, reason in (
            ('renamed step', source.replace(
                win_header,
                '    - name: Check mingw64 curl DLL compatibility (Renamed)\n', 1),
             'step missing or repeated'),
            ('runs on Linux', source.replace(
                win_step, win_step.replace("runner.os == 'Windows'", "runner.os != 'macOS'", 1), 1),
             'guard drifted'),
            ('skips windows_only dispatch', source.replace(
                win_step, win_step.replace("runner.os == 'Windows'",
                                           "runner.os == 'Windows' && !inputs.windows_only", 1), 1),
             'guard drifted'),
            ('skips historical expected_sha dispatch', source.replace(
                win_step, win_step.replace("runner.os == 'Windows'",
                                           "runner.os == 'Windows' && (!inputs.expected_sha || inputs.expected_sha == github.sha)", 1), 1),
             'guard drifted'),
            ('skips Windows train suite', source.replace(
                win_step, win_step.replace("runner.os == 'Windows'",
                                           "runner.os == 'Windows' && matrix.suite != 'train'", 1), 1),
             'guard drifted'),
            ('skips scheduled jobs via compiler input', source.replace(
                win_step, win_step.replace("runner.os == 'Windows'",
                                           "runner.os == 'Windows' && inputs.ocaml_compiler == '5.5.x'", 1), 1),
             'guard drifted'),
            ('skips branch-head dispatch via master ref', source.replace(
                win_step, win_step.replace("runner.os == 'Windows'",
                                           "runner.os == 'Windows' && github.ref == 'refs/heads/master'", 1), 1),
             'guard drifted'),
            ('runs on Linux compiler-floor dispatch', source.replace(
                win_step, win_step.replace("runner.os == 'Windows'",
                                           "runner.os == 'Windows' || (github.event_name == 'workflow_dispatch' && inputs.ocaml_compiler != '5.5.x')", 1), 1),
             'guard drifted'),
            ('wrong shell without pipefail', source.replace(
                win_step, win_step.replace('-eo pipefail', '-e', 1), 1),
             'shell drifted'),
            ('unexpected step key', source.replace(
                win_step, win_step.replace(win_header, win_header + '      continue-on-error: true\n', 1), 1),
             'unexpected keys'),
            ('quoted YAML step key', source.replace(
                win_step, win_step.replace(win_header, win_header + "      'continue-on-error': true\n", 1), 1),
             'unsupported key syntax'),
            ('quoted YAML step key after four-space comment', source.replace(
                win_step, win_step + "    # comment before next step\n      'continue-on-error': true\n", 1),
             "unsupported key syntax:       'continue-on-error': true"),
            ('unrecognized /usr/bin path', source.replace(
                win_step, win_step + '        /usr/bin/extra\n', 1),
             'unrewritten Windows/MSYS path'),
    ):
        assert mutant != source, label
        rejects_order(check_windows_helper_step, mutant, label, reason)

    work = Path(sys.argv[2]) / 'windows-helper'
    stub_bin = work / 'usr-bin'
    stub_bin.mkdir(parents=True)
    real_git = shutil.which('git')
    assert real_git, 'git missing'
    real_bash = shutil.which(sys.argv[5]) or sys.argv[5]
    assert Path(real_bash).exists(), 'bash missing: ' + real_bash
    (stub_bin / 'bash').symlink_to(real_bash)

    # Hermetic stubs for opam, /usr/bin/cygpath, and a logging wrapper around real git.
    stub_opam = stub_bin / 'opam'
    stub_opam.write_text(
        '#!/usr/bin/env bash\n'
        'set -eu\n'
        'printf "%s\\n" "$*" >> "$STUB_OPAM_LOG"\n'
        'if [ "$#" -ne 2 ] || [ "$1" != "var" ] || [ "$2" != "root" ]; then\n'
        '  printf "unexpected opam args: %s\\n" "$*" >&2\n'
        '  exit 2\n'
        'fi\n'
        'printf "%s\\n" "$STUB_OPAM_ROOT_WIN"\n'
    )
    stub_opam.chmod(0o755)

    stub_cygpath = stub_bin / 'cygpath'
    stub_cygpath.write_text(
        '#!/usr/bin/env bash\n'
        'set -eu\n'
        'printf "%s\\n" "$*" >> "$STUB_CYGPATH_LOG"\n'
        'if [ "$#" -ne 2 ] || [ "$1" != "-u" ]; then\n'
        '  printf "unexpected cygpath args: %s\\n" "$*" >&2\n'
        '  exit 2\n'
        'fi\n'
        'if [ "$2" = "$STUB_OPAM_ROOT_WIN" ]; then\n'
        '  printf "%s\\n" "$STUB_OPAM_ROOT_POSIX"\n'
        'elif [ "$2" = "$STUB_RUNNER_TEMP_WIN" ]; then\n'
        '  printf "%s\\n" "$STUB_RUNNER_TEMP_POSIX"\n'
        'else\n'
        '  printf "unexpected cygpath input: %s\\n" "$2" >&2\n'
        '  exit 2\n'
        'fi\n'
    )
    stub_cygpath.chmod(0o755)

    stub_git = stub_bin / 'git'
    stub_git.write_text(
        '#!/usr/bin/env bash\n'
        'printf "%s\\n" "$*" >> "$STUB_GIT_LOG"\n'
        'exec ' + shlex.quote(real_git) + ' "$@"\n'
    )
    stub_git.chmod(0o755)

    base_git_env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    base_git_env.update(
        HOME=str(work),
        XDG_CONFIG_HOME=str(work / 'xdg'),
        LC_ALL='C',
        GIT_CONFIG_NOSYSTEM='1',
        GIT_CONFIG_GLOBAL='/dev/null',
    )

    def git_run(repo, *args, check=True):
        return subprocess.run([real_git, *args], cwd=repo, env=base_git_env,
                              capture_output=True, text=True, check=check, timeout=15)

    # Origin has an old commit lacking scripts/windows-curl-dlls.sh and a newer
    # workflow commit carrying a stub helper that records $0 and its arguments.
    origin = work / 'origin'
    origin.mkdir()
    git_run(origin, '-c', 'init.defaultBranch=master', 'init')
    git_run(origin, 'config', 'user.email', 'ci-matrix@example.invalid')
    git_run(origin, 'config', 'user.name', 'ci-matrix')
    git_run(origin, 'config', 'uploadpack.allowReachableSHA1InWant', 'true')
    (origin / 'README.md').write_text('old-tree\n')
    git_run(origin, 'add', 'README.md')
    git_run(origin, 'commit', '-m', 'historical checkout without helper')
    old_sha = git_run(origin, 'rev-parse', 'HEAD').stdout.strip()

    (origin / 'scripts').mkdir()
    stub_helper_body = (
        '#!/usr/bin/env bash\n'
        'set -eu\n'
        '{\n'
        '  printf "marker=workflow-helper\\n"\n'
        '  printf "argv0=%s\\n" "$0"\n'
        '  for arg in "$@"; do\n'
        '    printf "arg=%s\\n" "$arg"\n'
        '  done\n'
        '} > "$STUB_HELPER_RECORD"\n'
    )
    (origin / 'scripts/windows-curl-dlls.sh').write_text(stub_helper_body)
    git_run(origin, 'add', 'scripts/windows-curl-dlls.sh')
    git_run(origin, 'commit', '-m', 'add windows curl DLL helper')
    workflow_sha = git_run(origin, 'rev-parse', 'HEAD').stdout.strip()
    git_run(origin, 'tag', 'workflow-tag')
    assert old_sha != workflow_sha

    def make_shallow_checkout(name, target_sha, prefetch_sha=None):
        checkout = work / name
        checkout.mkdir()
        git_run(checkout, '-c', 'init.defaultBranch=master', 'init')
        git_run(checkout, 'remote', 'add', 'origin', origin.resolve().as_uri())
        if prefetch_sha is not None:
            git_run(checkout, 'fetch', '--no-tags', '--depth=1', 'origin', prefetch_sha)
        git_run(checkout, 'fetch', '--no-tags', '--depth=1', 'origin', target_sha)
        git_run(checkout, 'checkout', '--detach', 'FETCH_HEAD')
        assert git_run(checkout, 'rev-parse', 'HEAD').stdout.strip() == target_sha
        assert git_run(checkout, 'rev-parse', '--is-shallow-repository').stdout.strip() == 'true'
        return checkout

    opam_root_win = r'C:\fixture\opam-root'
    runner_temp_win = r'C:\fixture\runner-temp'

    def run_windows_step(checkout, case_name, step_script=rewritten_script):
        case_dir = work / ('case-' + case_name)
        opam_root_posix = case_dir / 'opam-root'
        runner_temp_posix = case_dir / 'runner-temp'
        opam_root_posix.mkdir(parents=True)
        runner_temp_posix.mkdir(parents=True)
        helper_record = case_dir / 'helper-record.txt'
        git_log = case_dir / 'git.log'
        opam_log = case_dir / 'opam.log'
        cygpath_log = case_dir / 'cygpath.log'
        env = dict(
            base_git_env,
            PATH=str(stub_bin) + os.pathsep + base_git_env.get('PATH', ''),
            STUB_USR_BIN=str(stub_bin),
            STUB_OPAM_ROOT_WIN=opam_root_win,
            STUB_OPAM_ROOT_POSIX=str(opam_root_posix),
            STUB_RUNNER_TEMP_WIN=runner_temp_win,
            STUB_RUNNER_TEMP_POSIX=str(runner_temp_posix),
            RUNNER_TEMP=runner_temp_win,
            GITHUB_WORKFLOW_SHA=workflow_sha,
            STUB_HELPER_RECORD=str(helper_record),
            STUB_GIT_LOG=str(git_log),
            STUB_OPAM_LOG=str(opam_log),
            STUB_CYGPATH_LOG=str(cygpath_log),
        )
        res = subprocess.run([real_bash, '--noprofile', '--norc', '-eo', 'pipefail', '-c', step_script],
                             cwd=checkout, env=env, capture_output=True, text=True, timeout=15)
        record = helper_record.read_text().splitlines() if helper_record.exists() else None
        git_calls = git_log.read_text().splitlines() if git_log.exists() else []
        opam_calls = opam_log.read_text().splitlines() if opam_log.exists() else []
        cygpath_calls = cygpath_log.read_text().splitlines() if cygpath_log.exists() else []
        return res, record, git_calls, opam_calls, cygpath_calls, opam_root_posix, runner_temp_posix

    # Historical dispatch with workflow revision absent locally: fetch it without moving HEAD.
    old_checkout = make_shallow_checkout('checkout-old', old_sha)
    assert not (old_checkout / 'scripts/windows-curl-dlls.sh').exists()
    assert git_run(old_checkout, 'cat-file', '-e', workflow_sha + ':scripts/windows-curl-dlls.sh',
                   check=False).returncode != 0, 'workflow_sha unexpectedly present before fetch'
    res, record, git_calls, opam_calls, cygpath_calls, opam_posix, temp_posix = run_windows_step(
        old_checkout, 'historical-fetch')
    assert res.returncode == 0, (res.returncode, res.stdout, res.stderr)
    expected_temp_helper = str(temp_posix / 'windows-curl-dlls.sh')
    assert record == [
        'marker=workflow-helper',
        'argv0=' + expected_temp_helper,
        'arg=' + str(opam_posix / '.cygwin'),
        'arg=--repair',
    ], record
    assert (temp_posix / 'windows-curl-dlls.sh').read_text() == stub_helper_body
    assert opam_calls == ['var root'], opam_calls
    assert cygpath_calls == ['-u ' + opam_root_win, '-u ' + runner_temp_win], cygpath_calls
    assert ('fetch --no-tags --depth=1 origin ' + workflow_sha) in git_calls, git_calls
    assert git_run(old_checkout, 'cat-file', '-e', workflow_sha + ':scripts/windows-curl-dlls.sh',
                   check=False).returncode == 0, 'workflow_sha was not fetched'
    assert git_run(old_checkout, 'rev-parse', 'HEAD').stdout.strip() == old_sha
    assert git_run(old_checkout, 'symbolic-ref', '-q', 'HEAD', check=False).returncode != 0
    assert git_run(old_checkout, 'status', '--porcelain').stdout == ''
    assert git_run(old_checkout, 'diff', '--cached').stdout == ''
    assert git_run(old_checkout, 'tag').stdout == ''
    assert (old_checkout / 'README.md').read_text() == 'old-tree\n'
    assert not (old_checkout / 'scripts/windows-curl-dlls.sh').exists()
    print('PASS historical Windows dispatch fetches absent workflow helper, runs <cygwin> --repair, keeps HEAD and worktree unchanged')

    # Once the workflow revision is present locally, the step reuses it without fetching,
    # even when FETCH_HEAD points at the old checkout rather than workflow_sha.
    local_checkout = make_shallow_checkout('checkout-old-local', old_sha, prefetch_sha=workflow_sha)
    assert git_run(local_checkout, 'rev-parse', 'FETCH_HEAD').stdout.strip() == old_sha
    assert git_run(local_checkout, 'cat-file', '-e', workflow_sha + ':scripts/windows-curl-dlls.sh',
                   check=False).returncode == 0
    git_run(local_checkout, 'remote', 'set-url', 'origin', (work / 'absent-origin').resolve().as_uri())
    res, record, git_calls, _, _, opam_posix, temp_posix = run_windows_step(
        local_checkout, 'historical-local')
    assert res.returncode == 0, (res.returncode, res.stdout, res.stderr)
    assert record == [
        'marker=workflow-helper',
        'argv0=' + str(temp_posix / 'windows-curl-dlls.sh'),
        'arg=' + str(opam_posix / '.cygwin'),
        'arg=--repair',
    ], record
    assert not any(call.startswith('fetch ') for call in git_calls), git_calls
    assert git_run(local_checkout, 'rev-parse', 'HEAD').stdout.strip() == old_sha
    assert git_run(local_checkout, 'status', '--porcelain').stdout == ''
    assert not (local_checkout / 'scripts/windows-curl-dlls.sh').exists()
    print('PASS historical Windows dispatch skips git fetch and reads workflow_sha (not FETCH_HEAD) when already local')

    # Current-head checkout runs scripts/windows-curl-dlls.sh directly from the worktree.
    current_checkout = make_shallow_checkout('checkout-current', workflow_sha)
    git_run(current_checkout, 'remote', 'set-url', 'origin', (work / 'absent-origin').resolve().as_uri())
    res, record, git_calls, _, cygpath_calls, opam_posix, temp_posix = run_windows_step(
        current_checkout, 'current-head')
    assert res.returncode == 0, (res.returncode, res.stdout, res.stderr)
    assert record == [
        'marker=workflow-helper',
        'argv0=scripts/windows-curl-dlls.sh',
        'arg=' + str(opam_posix / '.cygwin'),
        'arg=--repair',
    ], record
    assert cygpath_calls == ['-u ' + opam_root_win], cygpath_calls
    assert not (temp_posix / 'windows-curl-dlls.sh').exists()
    assert not any(call.startswith(('cat-file ', 'fetch ', 'show ')) for call in git_calls), git_calls
    assert git_run(current_checkout, 'rev-parse', 'HEAD').stdout.strip() == workflow_sha
    assert git_run(current_checkout, 'status', '--porcelain').stdout == ''
    print('PASS current-head Windows dispatch runs checkout helper directly without fetching')

    # Negative control: removing the workflow-revision branch reproduces exit 127.
    branch_re = re.compile(
        r'^if \[ "\$\(git rev-parse HEAD\)" != "\$GITHUB_WORKFLOW_SHA" \]; then\n'
        r'(?:  .*\n)+'
        r'fi\n',
        re.M,
    )
    without_branch, removed = branch_re.subn('', rewritten_script, count=1)
    assert removed == 1, 'workflow-revision branch missing or reshaped'
    ctrl_checkout = make_shallow_checkout('checkout-control-direct', old_sha)
    res, record, _, _, _, _, _ = run_windows_step(ctrl_checkout, 'control-direct', step_script=without_branch)
    assert res.returncode == 127, (res.returncode, res.stdout, res.stderr)
    assert 'scripts/windows-curl-dlls.sh' in res.stderr, res.stderr
    assert record is None, record
    assert git_run(ctrl_checkout, 'rev-parse', 'HEAD').stdout.strip() == old_sha
    assert git_run(ctrl_checkout, 'status', '--porcelain').stdout == ''
    print('PASS negative control: removing workflow-revision branch fails with exit 127 on direct lookup')

    # Negative control: removing the fetch fallback fails when workflow_sha is absent locally.
    fetch_re = re.compile(
        r'^  git cat-file -e "\$GITHUB_WORKFLOW_SHA:\$helper" 2>/dev/null \|\|\n'
        r'    git fetch --no-tags --depth=1 origin "\$GITHUB_WORKFLOW_SHA"\n',
        re.M,
    )
    without_fetch, removed_fetch = fetch_re.subn('', rewritten_script, count=1)
    assert removed_fetch == 1, 'workflow-revision fetch fallback missing or reshaped'
    ctrl_nofetch = make_shallow_checkout('checkout-control-nofetch', old_sha)
    res, record, _, _, _, _, _ = run_windows_step(ctrl_nofetch, 'control-nofetch', step_script=without_fetch)
    assert res.returncode != 0, (res.returncode, res.stdout, res.stderr)
    assert record is None, record
    print('PASS negative control: removing git fetch fallback fails when workflow revision is absent locally')


elif leg == 'census-save':
    decision_name = 'Decide whether to save the cc census listings'
    baseline_name = 'List the restored cc census listings'

    def census_steps(text):
        decision = named_step(text, 'run', decision_name)
        baseline = named_step(text, 'run', baseline_name)
        keys = {'name', 'id', 'if', 'shell', 'env', 'run'}
        check_step_keys(decision, keys)
        check_step_keys(baseline, keys)
        return baseline, decision


    baseline, decision = census_steps(source)
    for name in (baseline_name, decision_name):
        rejects_post_comment_key(census_steps, source, 'run', name)
    assert re.findall(r'^      id: (.+)$', baseline, re.M) == ['census-baseline'], \
        'census-baseline must identify the baseline listing step'
    steps = workflow_steps(source, 'run')
    assert steps.index(baseline) < steps.index(decision), 'census save must follow the baseline listing'

    context = dict(runner_os='Linux', suite='main')
    baseline_if = step_single_line(baseline, 'if', 'census baseline')
    assert expression(baseline_if, 'workflow_dispatch', **context), \
        'census baseline must run after successful setup'
    assert not expression(baseline_if, 'workflow_dispatch', job_status='failure', **context), \
        'census baseline must skip after an early setup failure'
    decision_if = step_single_line(decision, 'if', 'census save')
    for case, status, outcome, expected in (
            ('setup fails before cache initialization', 'failure', 'skipped', False),
            ('baseline listing fails', 'failure', 'failure', False),
            ('build fails after baseline listing', 'failure', 'success', True),
            ('build succeeds after baseline listing', 'success', 'success', True),
            ('run is cancelled after baseline listing', 'cancelled', 'success', False),
    ):
        actual = expression(decision_if, 'workflow_dispatch', job_status=status,
                            census_baseline=outcome, **context)
        assert actual is expected, '%s: expected census save decision to %s' % (
            case, 'run' if expected else 'skip')

    print('PASS census decision requires a successful baseline and still runs after later failures')


elif leg == 'weigh':
    # The main shards' weigh step prints what `tools/ci-shard.sh merge-weights` reads back from a run's
    # log (gh-ocannl-1464): run the step's own script for each shard over a fixture trace, beside the
    # real tools, and merge the two jobs' output into the WEIGHTS block it stands for.
    weigh_name = "Weigh the shard's units"

    def weigh_body(text):
        step = named_step(text, 'run', weigh_name)
        assert "      if: ${{ matrix.shard && matrix.suite == 'main' && !cancelled() }}\n" in step, \
            'the weigh step does not run on every main shard that built'
        assert '      shell: bash\n' in step and '        SHARD: ${{ matrix.shard }}\n' in step
        check_step_keys(step, {'name', 'if', 'shell', 'env', 'run'})
        return workflow_script(step)


    weigh_script = weigh_body(source)
    rejects_post_comment_key(weigh_body, source, 'run', weigh_name)


    def csexp(x):
        if isinstance(x, list):
            return b'(' + b''.join(csexp(e) for e in x) + b')'
        x = str(x).encode()
        return str(len(x)).encode() + b':' + x


    def weigh_job(script, shard, units):
        # The step's stdout for SHARD, its trace holding UNITS: (directory, program, CPU seconds).
        work = Path(sys.argv[2]) / ('weigh-' + shard.replace('/', '-'))
        (work / '_build').mkdir(parents=True, exist_ok=True)
        if not (work / 'tools').exists():
            (work / 'tools').symlink_to(root / 'tools')
        (work / '_build' / 'trace.csexp').write_bytes(b''.join(
            csexp(['process', 'finish', ['1', str(int(s * 1e9))], ['prog', prog], ['dir', '/w/_build/default/' + d],
                   ['rusage', [['user_cpu_time', str(int(s * 1e9))], ['system_cpu_time', '0']]]])
            for d, prog, s in units))
        run = subprocess.run(['bash', '-eo', 'pipefail', '-c', script], cwd=work, capture_output=True,
                             text=True, env=dict(os.environ, SHARD=shard))
        assert run.returncode == 0, 'weigh step for %s: %s' % (shard, run.stderr)
        return run.stdout


    def merged(script):
        log = (weigh_job(script, '1/2', [('test/operations', 'heavy.exe', 100), ('lib', 'gen.exe', 300)])
               + weigh_job(script, '2/2', [('test/operations', 'light.exe', 50), ('lib', 'gen.exe', 20)]))
        run = subprocess.run([str(root / 'tools/ci-shard.sh'), 'merge-weights'], input=log,
                             capture_output=True, text=True)
        return run.returncode, run.stdout


    assert merged(weigh_script) == (0, '@rest 280\nheavy 100\nlight 50\n'), merged(weigh_script)
    marker = 'sed "s|^|ci-shard-weight $SHARD |"'
    assert weigh_script.count(marker) == 1, 'the weigh step marks its lines another way'
    for label, mutant in (('unmarked lines', weigh_script.replace(marker, 'cat')),
                          ('lines without their shard', weigh_script.replace('$SHARD |', '|'))):
        assert merged(mutant)[0] == 2, 'accepted mutant: ' + label
        print('PASS rejected mutant: weigh step with', label)
    print("PASS the weigh step's output, merged over one run's main shards, is the WEIGHTS block")


elif leg == 'dispatch-guard':
    # Run the exact bash guard from the workflow with git reporting a fixture HEAD
    # and gh answering the compare API for the one direction the guard must ask:
    # is the intended commit behind the dispatched head?
    dispatch_name = 'Verify dispatch commit'
    guard_keys = {'name', 'if', 'shell', 'env', 'run'}

    def dispatch_script(text):
        step = named_step(text, 'run', dispatch_name)
        check_step_keys(step, guard_keys)
        assert step_single_line(step, 'if', dispatch_name) == "github.event_name == 'workflow_dispatch'"
        for binding in (
            '        EXPECTED_SHA: ${{ inputs.expected_sha }}\n',
            '        WINDOWS_ONLY: ${{ inputs.windows_only }}\n',
            '        WINDOWS_SMOKE_ONLY: ${{ inputs.windows_smoke_only }}\n',
            '        PER_PR_ONLY: ${{ inputs.per_pr_only }}\n',
            '        OCAML_COMPILER: ${{ inputs.ocaml_compiler }}\n',
        ):
            assert binding in step, 'Verify dispatch commit missing env binding: ' + binding.strip()
        return workflow_script(step)


    script = dispatch_script(source)
    rejects_post_comment_key(dispatch_script, source, 'run', dispatch_name)
    sha, other = 'a' * 40, 'b' * 40
    master, branch = 'refs/heads/master', 'refs/heads/topic'
    scratch = sys.argv[2]
    git = Path(scratch) / 'git'
    git.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$CHECKOUT_SHA"\n')
    git.chmod(0o755)
    gh = Path(scratch) / 'gh'
    gh.write_text('#!/usr/bin/env bash\n'
                  'if [ "$1 $2" = "api repos/$GITHUB_REPOSITORY/contents/.github/workflows/ci.yml?ref=$GITHUB_WORKFLOW_SHA" ]; then\n'
                  '  cat "$WORKFLOW_FIXTURE"; exit\n'
                  'fi\n'
                  '[ "$1 $2" = "api repos/$GITHUB_REPOSITORY/compare/$EXPECTED_SHA...$GITHUB_SHA" ] || exit 1\n'
                  '[ -n "$RELATION" ] || exit 1\n'
                  'printf "%s\\n" "$RELATION"\n')
    gh.chmod(0o755)

    workflow_fixture = Path(scratch) / 'workflow.yml'
    workflow_fixture.write_text(source)
    checkout_root = Path(scratch) / 'checkout'
    checkout_root.mkdir()
    # workflow_job_timeouts holds this strict floor record equal to the workflows'
    # local-action set. Reuse that owner instead of a third YAML uses reader.
    note = (Path(sys.argv[1]).parents[2] / 'docs/agent-notes/build-and-test.md').read_text()
    floor_record = re.search(r'^### How far back a dispatch reaches\n(.*?)(?=^### |\Z)',
                             note, re.M | re.S)
    assert floor_record, 'dispatch-floor record missing'
    recorded_actions = re.findall(r'^- `(\./[^`]+)`: \d{4}-\d{2}-\d{2}, ',
                                  floor_record[1], re.M)
    assert recorded_actions and len(recorded_actions) == len(set(recorded_actions))
    expected_actions = set(recorded_actions)

    for action in expected_actions:
        manifest = checkout_root / action / 'action.yml'
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.touch()

    compilers, ordinary = compiler_input(source)
    floor = [compiler for compiler in compilers if compiler != ordinary][0]
    # The guard's literal for the ordinary compiler is the schema's default.
    assert '[ "$OCAML_COMPILER" != %s ]' % ordinary in script, 'guard names another ordinary compiler'

    def guard(code, expected, run, checkout, only=True, ref=master, relation='ahead',
              compiler=ordinary, per_pr_only=False, windows_smoke_only=False, output=False):
        env = dict(os.environ, PATH=scratch + os.pathsep + os.environ['PATH'],
                   EXPECTED_SHA=expected, GITHUB_SHA=run, CHECKOUT_SHA=checkout,
                   WINDOWS_ONLY=str(only).lower(),
                   WINDOWS_SMOKE_ONLY=str(windows_smoke_only).lower(),
                   PER_PR_ONLY=str(per_pr_only).lower(),
                   GITHUB_REF=ref, GITHUB_WORKFLOW_SHA=other, WORKFLOW_FIXTURE=str(workflow_fixture),
                   GITHUB_REPOSITORY='owner/repo', RELATION=relation, OCAML_COMPILER=compiler)
        result = subprocess.run(['bash', '-eo', 'pipefail', '-c', code], env=env,
                                capture_output=True, text=True, cwd=checkout_root)
        return result if output else result.returncode

    assert guard(script, sha, sha, sha) == 0
    assert guard(script, sha, sha, sha, ref=branch) == 0  # a branch's own head
    assert guard(script, '', sha, sha, False) == 0  # ordinary manual dispatch
    assert guard(script, sha, other, sha, False) == 0  # bisection probe: an ancestor of master's head
    assert guard(script, sha, sha, sha, False, ref=branch, compiler=floor) == 0  # floor at a PR head
    assert guard(script, sha, other, sha, False, compiler=floor) == 0  # floor probe inside a master span
    assert guard(script, sha, sha, sha, False, ref=branch, windows_smoke_only=True) == 0  # smoke at a PR head
    assert guard(script, sha, other, sha, False, windows_smoke_only=True) == 0  # smoke probe inside a master span
    print('PASS accepts the head, an ordinary dispatch, an ancestor of master, a floor dispatch, and a windows_smoke_only dispatch')
    for label, only, expected in (
        ('floor dispatch without an intended SHA', False, ''),
        ('floor dispatch combined with the Windows fallback', True, sha),
    ):
        assert guard(script, expected, sha, sha, only, ref=branch, compiler=floor) == 1, label
        print('PASS rejects', label)
    check = '[ "$OCAML_COMPILER" != %s ]' % ordinary
    assert guard(script.replace(check, 'false'), '', sha, sha, False, ref=branch, compiler=floor) == 0
    assert guard(script.replace(check, 'false'), sha, sha, sha, True, ref=branch, compiler=floor) == 0
    print('PASS negative control exposes removed floor-dispatch refusals')
    for label, expected, only, per_pr, comp in (
        ('windows_smoke_only without an intended SHA', '', False, False, ordinary),
        ('windows_smoke_only combined with windows_only', sha, True, False, ordinary),
        ('windows_smoke_only combined with per_pr_only', sha, False, True, ordinary),
        ('windows_smoke_only combined with a non-default compiler', sha, False, False, floor),
        ('windows_smoke_only combined with windows_only, per_pr_only and a non-default compiler', sha, True, True, floor),
    ):
        result = guard(script, expected, sha, sha, only, ref=branch, compiler=comp,
                       per_pr_only=per_pr, windows_smoke_only=True, output=True)
        assert result.returncode == 1 and '::error::' in result.stdout, (label, result.returncode, result.stdout)
        print('PASS rejects', label)
    smoke_mode_line = 'if [ "$WINDOWS_SMOKE_ONLY" = true ]; then modes+=("windows_smoke_only"); fi'
    assert smoke_mode_line in script, 'windows_smoke_only exclusivity check missing'
    no_smoke_mode = script.replace(smoke_mode_line, '')
    assert guard(no_smoke_mode, sha, sha, sha, True, ref=branch, windows_smoke_only=True) == 0
    assert guard(no_smoke_mode, sha, sha, sha, False, ref=branch, compiler=floor, windows_smoke_only=True) == 0
    smoke_sha_check = 'if [ "$WINDOWS_SMOKE_ONLY" = true ] && [ -z "$EXPECTED_SHA" ]; then'
    assert smoke_sha_check in script, 'windows_smoke_only expected_sha check missing'
    assert guard(script.replace(smoke_sha_check, 'if false; then'), '', sha, sha, False, ref=branch, windows_smoke_only=True) == 0
    print('PASS negative controls expose removed windows_smoke_only exclusivity and expected_sha refusals')
    for label, only, comp in (
        ('per_pr_only combined with the Windows fallback', True, ordinary),
        ('per_pr_only combined with a non-default compiler', False, floor),
        ('per_pr_only combined with both windows_only and a non-default compiler', True, floor),
        ('per_pr_only reaching the build matrix directly', False, ordinary),
    ):
        result = guard(script, sha, sha, sha, only, ref=branch, compiler=comp, per_pr_only=True, output=True)
        assert result.returncode == 1 and '::error::per_pr_only' in result.stdout, (label, result.returncode, result.stdout)
        print('PASS rejects', label)
    per_pr_check = '[ "$PER_PR_ONLY" = true ]'
    assert per_pr_check in script, 'per_pr_only guard missing'
    assert guard(script.replace(per_pr_check, 'false'), sha, sha, sha, True, ref=branch, compiler=ordinary, per_pr_only=True) == 0
    assert guard(script.replace(per_pr_check, 'false'), sha, sha, sha, False, ref=branch, compiler=floor, per_pr_only=True) == 0
    assert guard(script.replace(per_pr_check, 'false'), sha, sha, sha, False, ref=branch, compiler=ordinary, per_pr_only=True, windows_smoke_only=True) == 0
    print('PASS negative control exposes removed per_pr_only combination refusals')
    for label, expected, run, checkout, ref, relation in (
        ('missing intended SHA', '', sha, sha, master, 'ahead'),
        ('malformed SHA', 'abc', sha, sha, master, 'ahead'),
        ('wrong checkout', sha, sha, other, master, 'ahead'),
        ('obsolete branch head', sha, other, sha, branch, 'ahead'),
        ('commit not behind master', sha, other, sha, master, 'diverged'),
        ('commit ahead of master', sha, other, sha, master, 'behind'),
        ('unread ancestry', sha, other, sha, master, ''),
    ):
        assert guard(script, expected, run, checkout, ref=ref, relation=relation) == 1, label
        print('PASS rejects', label)
    for label, check, args in (
        ('master-only ancestry', '[ "$GITHUB_REF" = refs/heads/master ] &&', dict(ref=branch)),
        ('ancestry', '[ "$relation" = ahead ]', dict(relation='diverged')),
    ):
        assert check in script, label
        mutant = script.replace(check, 'true &&' if check.endswith('&&') else 'true')
        assert guard(mutant, sha, other, sha, **args) == 0, label  # proves the refusal owns this case
        print('PASS negative control exposes removed', label)
    check = '[ "$(git rev-parse HEAD)" = "$EXPECTED_SHA" ]'
    assert check in script
    assert guard(script.replace(check, 'true'), sha, sha, other) == 0, 'checkout identity'
    print('PASS negative control exposes removed checkout identity')

    # Execute the derivation against the dispatched workflow fixture, with each
    # distinct local action absent in turn. The checkout has no workflow file:
    # consulting expected_sha's tree instead of the executing revision cannot pass.
    def action_coverage(code, text, actions):
        workflow_fixture.write_text(text)
        for action in sorted(actions):
            manifest = checkout_root / action / 'action.yml'
            manifest.parent.mkdir(parents=True, exist_ok=True)
            manifest.touch()
            alternate = manifest.with_suffix('.yaml')
            manifest.rename(alternate)
            assert guard(code, sha, sha, sha) == 0, 'action.yaml refused: ' + action
            alternate.unlink()
            try:
                result = guard(code, sha, sha, sha, output=True)
                assert result.returncode == 1, 'missing local action accepted: ' + action
                for needle in ('::error::', action,
                               'build-and-test.md#how-far-back-a-dispatch-reaches',
                               'branch-dispatch', 'without expected_sha'):
                    assert needle in result.stdout, 'missing dispatch guidance: ' + needle
            finally:
                manifest.touch()
        workflow_fixture.write_text(source)

    # New actions in both step-key spellings must join the runtime derivation,
    # including actions owned by a job other than the guarded matrix job.
    expanded = extra_job('new-action-job').replace(
        '    - run: true\n', '    - uses: ./.github/actions/new-list-action\n'
        '    - name: Another local action\n      uses: ./.github/actions/new-named-action\n', 1)
    expanded_actions = expected_actions | {'./.github/actions/new-list-action',
                                           './.github/actions/new-named-action'}
    quoted = re.sub(r'(uses: )(\./[^\s#]+)', r'\1"\2" # quoted action', source)
    single_quoted = quoted.replace('"./', "'./").replace('" # quoted action', "' # quoted action")
    for text, actions in ((source, expected_actions), (expanded, expanded_actions),
                          (quoted, expected_actions), (single_quoted, expected_actions)):
        for action in actions:
            manifest = checkout_root / action / 'action.yml'
            manifest.parent.mkdir(parents=True, exist_ok=True)
            manifest.touch()
        action_coverage(script, text, actions)
    print('PASS dispatch derivation checks every local action, including new steps in another job')
    # The very same checker must reject a derivation silently dropping one action.
    mutant = script.replace('| sort -u)', "| sed '/pin-revisions/d' | sort -u)", 1)
    assert mutant != script
    try:
        action_coverage(mutant, source, expected_actions)
    except AssertionError as error:
        assert 'missing local action accepted' in str(error), error
        print('PASS rejected mutant: dispatch derivation omits a local action')
    else:
        raise AssertionError('accepted mutant: incomplete local-action derivation')
    for empty in ('', json.dumps({'content': 'not a raw workflow'})):
        workflow_fixture.write_text(empty)
        result = guard(script, sha, sha, sha, output=True)
        assert result.returncode == 1 and '::error::' in result.stdout
        assert 'ci.yml@' + other in result.stdout
    print('PASS dispatch refuses empty and non-raw local-action derivations')
    workflow_fixture.write_text(source)

    # Every per-PR job must validate expected_sha right after checkout so a
    # per_pr_only dispatch (which skips `run`) cannot certify a moved branch
    # head or unrelated commit as green. Derive the jobs from per_pr_jobs.
    per_pr_name = 'Verify dispatch expected_sha'

    def per_pr_guard(text, job):
        steps = workflow_steps(text, job)
        assert len(steps) >= 2 and '- uses: actions/checkout@v7\n' in steps[0], \
            job + ' must check out first'
        verify = named_step(text, job, per_pr_name)
        assert steps[1] == verify, \
            job + ' must verify expected_sha immediately after checkout'
        check_step_keys(verify, guard_keys)
        cond = step_single_line(verify, 'if', job + ' expected_sha guard')
        assert not expression(cond, 'pull_request', per_pr_only=True, expected_sha=sha), \
            job + ' runs expected_sha guard on PR'
        assert not expression(cond, 'schedule', per_pr_only=True, expected_sha=sha), \
            job + ' runs expected_sha guard on schedule'
        assert not expression(cond, 'workflow_dispatch', per_pr_only=True, expected_sha=''), \
            job + ' requires expected_sha on per_pr_only dispatch'
        assert expression(cond, 'workflow_dispatch', per_pr_only=True, expected_sha=sha), \
            job + ' skips expected_sha guard on pinned per_pr_only dispatch'
        assert not expression(cond, 'workflow_dispatch', per_pr_only=False, expected_sha=sha), \
            job + ' runs expected_sha guard on ordinary pinned dispatch (run already validates it)'
        assert '      shell: bash\n' in verify, job + ' expected_sha guard needs shell: bash'
        assert '        EXPECTED_SHA: ${{ inputs.expected_sha }}\n' in verify, \
            job + ' expected_sha guard missing EXPECTED_SHA binding'
        assert '        GH_TOKEN: ${{ github.token }}\n' in verify, \
            job + ' expected_sha guard missing GH_TOKEN binding'
        return workflow_script(verify)


    per_pr_scripts = {}
    for job in per_pr_jobs(source):
        per_pr_scripts[job] = per_pr_guard(source, job)
        rejects_post_comment_key(lambda text: per_pr_guard(text, job), source, job, per_pr_name)
    assert len(set(per_pr_scripts.values())) == 1, 'per-PR expected_sha guards drifted apart'
    per_pr_script = next(iter(per_pr_scripts.values()))
    assert guard(per_pr_script, sha, sha, sha, False) == 0
    assert guard(per_pr_script, sha, sha, sha, False, ref=branch) == 0
    assert guard(per_pr_script, sha, other, sha, False) == 0
    for label, expected, run, checkout, ref, relation in (
        ('per-PR malformed SHA', 'abc', sha, sha, master, 'ahead'),
        ('per-PR wrong checkout', sha, sha, other, master, 'ahead'),
        ('per-PR obsolete branch head', sha, other, sha, branch, 'ahead'),
        ('per-PR commit not behind master', sha, other, sha, master, 'diverged'),
        ('per-PR commit ahead of master', sha, other, sha, master, 'behind'),
        ('per-PR unread ancestry', sha, other, sha, master, ''),
    ):
        assert guard(per_pr_script, expected, run, checkout, False, ref=ref, relation=relation) == 1, label
        print('PASS rejects', label)
    for label, check, args in (
        ('per-PR master-only ancestry', '[ "$GITHUB_REF" = refs/heads/master ] &&', dict(ref=branch)),
        ('per-PR ancestry', '[ "$relation" = ahead ]', dict(relation='diverged')),
    ):
        assert check in per_pr_script, label
        mutant = per_pr_script.replace(check, 'true &&' if check.endswith('&&') else 'true')
        assert guard(mutant, sha, other, sha, False, **args) == 0, label
        print('PASS negative control exposes removed', label)
    check = '[ "$(git rev-parse HEAD)" = "$EXPECTED_SHA" ]'
    assert check in per_pr_script
    assert guard(per_pr_script.replace(check, 'true'), sha, sha, other, False) == 0, 'per-PR checkout identity'
    print('PASS negative control exposes removed per-PR checkout identity')
    print('PASS every per-PR job validates expected_sha immediately after checkout')

    # A bisection probe judges the commit it names only if EVERY job builds that
    # commit: a job checking out the event's commit would test master's head and
    # report it under the probe's name. And a probe's red must not fire triage.
    checkouts = re.findall(r'^    - uses: actions/checkout@v7\n(      with:\n        ref: \$\{\{ inputs\.expected_sha \}\}\n)?',
                           source, re.M)
    assert len(checkouts) >= 3 and all(checkouts), 'a job checks out the event commit, not the dispatched one'
    triage = notify_guard(source)
    assert not expression(triage, 'workflow_dispatch', compiler=ordinary, expected_sha=sha,
                          ref=master, job_status='failure'), \
        'a pinned dispatch fires the triage routine'
    assert not expression(triage, 'workflow_dispatch', compiler=ordinary, per_pr_only=True,
                          ref=master, job_status='failure'), \
        'a per_pr_only dispatch fires the triage routine'
    assert not expression(triage, 'workflow_dispatch', compiler=ordinary, windows_smoke_only=True,
                          ref=master, job_status='failure'), \
        'a windows_smoke_only dispatch fires the triage routine'
    print('PASS every job builds the dispatched commit, and a pinned, per_pr_only or windows_smoke_only dispatch fires no triage')
    # A job missing from the triage job's `needs` can go red on master without
    # firing it: `failure()` there reads only the jobs it waits for. Derive the
    # job list from the workflow rather than keep a second copy of it here.
    def triage_waits_for_every_job(text):
        jobs = job_keys(text)
        needs = re.search(r'^  notify-triage-routine:\n(?:    .*\n)*?    needs: \[([^]]*)\]\n', text, re.M)
        assert needs, 'triage job has no inline needs list'
        others = sorted(job for job in jobs if job != 'notify-triage-routine')
        assert len(others) >= 2, 'found too few jobs: %s' % jobs
        assert sorted(name.strip() for name in needs[1].split(',')) == others, \
            'triage needs [%s], the other jobs are %s' % (needs[1], others)


    triage_waits_for_every_job(source)
    last = re.search(r'^    needs: \[.*(, [A-Za-z0-9_-]+)\]$', source, re.M)
    assert last, 'triage needs list unreadable'
    for label, mutant, needle in (
        ('a job dropped from the triage needs', source.replace(last[0], last[0].replace(last[1], ''), 1),
         last[1].lstrip(', ')),
        ('an underscore-named job the triage omits', extra_job('extra_job'), 'extra_job'),
        ('a quoted job key', extra_job('"extra job"'), 'unsupported job key syntax'),
    ):
        assert mutant != source, label
        try:
            triage_waits_for_every_job(mutant)
        except AssertionError as e:
            assert needle in str(e), '%s: rejected for another reason: %s' % (label, e)
            print('PASS rejected mutant:', label)
        else:
            raise AssertionError('accepted mutant: ' + label)
    print('PASS the triage job waits for every other job')



elif leg == 'disk-watchdog':
    # The disk watchdog (gh-ocannl-1771): run the start step's and the report step's own scripts with
    # stub df/sudo/pkill and the polls shortened, the free space moved under the watchdog's feet.
    def step_script(text, name):
        step = named_step(text, 'run', name)
        check_step_keys(step, {'name', 'if', 'run'})
        assert "runner.os == 'Linux'" in step.split('      run: |\n', 1)[0], name + ' is not Linux-only'
        return workflow_script(step)


    start_name = 'Free disk space and start the disk watchdog (Linux)'
    report_name = 'Report the disk headroom (Linux)'
    watch_start = step_script(source, start_name)
    watch_report = step_script(source, report_name)
    for name in (start_name, report_name):
        rejects_post_comment_key(lambda text: step_script(text, name), source, 'run', name)
    assert 'always()' in source.split('    - name: Report the disk headroom (Linux)\n', 1)[1].split('\n', 1)[0], \
        'the headroom report does not run on a cancelled or red job'
    state_dir = '/dev/shm/ocannl-disk-watch'
    timing = 'floor_mb=1024 poll=5 grace=15 min= tripped='
    assert watch_start.count(state_dir) == 1 and watch_report.count(state_dir) == 1, 'watchdog state moved'
    assert watch_start.count(timing) == 1, 'watchdog timings moved'
    watch_root = Path(sys.argv[2]) / 'disk-watch'
    watch_bin = watch_root / 'bin'
    watch_bin.mkdir(parents=True)
    for name, body in (
            # df: one line per path argument, every filesystem with $DF_AVAIL MB free; each call logged.
            ('df', 'echo "$*" >> "$WATCH_LOG/df"\n'
                   'echo "Filesystem 1M-blocks Used Available Capacity Mounted on"\n'
                   'for a in "$@"; do case $a in -*) ;; *) echo "stub 99999 1 $(cat "$DF_AVAIL") 1% $a" ;; esac; done\n'),
            # sudo: the cleanup, held until the test releases it, then freeing space (atomically, as below,
            # through its own temp name) and failing, as an rm -rf that could not delete everything does.
            ('sudo', 'echo "$*" >> "$WATCH_LOG/sudo"\n'
                     'while [ ! -e "$WATCH_LOG/release" ]; do sleep 0.02; done\n'
                     'echo 50000 > "$DF_AVAIL.stub" && mv "$DF_AVAIL.stub" "$DF_AVAIL"\nexit 1\n'),
            ('pkill', 'echo "$*" >> "$WATCH_LOG/pkill"\n')):
        (watch_bin / name).write_text('#!/usr/bin/env bash\n' + body)
        (watch_bin / name).chmod(0o755)


    def watch_run(start, report):
        # (tripped before the floor, report exit and output while healthy, report exit and output after
        # the trip, pkill's calls, sudo's calls); the watchdog is killed however this ends.
        run = watch_root / ('run%d' % len(list(watch_root.glob('run*'))))
        state, log = run / 'state', run / 'log'
        log.mkdir(parents=True)
        avail = run / 'avail'
        avail.write_text('20000\n')
        env = dict(os.environ, PATH=str(watch_bin) + os.pathsep + os.environ['PATH'], DF_AVAIL=str(avail),
                   WATCH_LOG=str(log), GITHUB_WORKSPACE=str(run))
        start = start.replace(state_dir, str(state)).replace(timing, 'floor_mb=1024 poll=0.05 grace=0 min= tripped=')
        report = report.replace(state_dir, str(state))

        def wait_for(path):
            for _ in range(100):
                if path.exists() and path.read_text().strip():
                    return True
                time.sleep(0.05)
            return False

        def report_run():
            r = subprocess.run(['bash', '-e', '-c', report], env=env, capture_output=True, text=True, timeout=30)
            return r.returncode, r.stdout

        # A new session: its group is the watchdog's too, killed at the end. The step must return at
        # once, its output closed to the watchdog (on GitHub a held pipe keeps the step running).
        proc = subprocess.Popen(['bash', '-e', '-c', start], env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, start_new_session=True)
        try:
            out, _ = proc.communicate(timeout=5)
            assert proc.returncode == 0, 'watchdog start step: ' + out
            # Polls while the cleanup still runs (the step's own two df calls, then the watchdog's), and
            # only then the cleanup ends: a low counted before its end reads 20000.
            for _ in range(100):
                if (log / 'df').exists() and len((log / 'df').read_text().splitlines()) >= 4:
                    break
                time.sleep(0.05)
            (log / 'release').touch()
            wait_for(state / 'min')
            healthy = report_run()
            early = (state / 'tripped').exists()
            # Atomically: a df reading the file mid-truncation would report 1 MB free. The cleanup's own
            # write is over by now: state/min follows state/cleaned, which follows the stub. Only the mutant
            # counting a low before the cleanup's end comes here sooner, and its 20000 fails it either way.
            (run / 'avail.new').write_text('600\n')
            os.replace(run / 'avail.new', avail)
            wait_for(state / 'tripped')
            time.sleep(0.3)
            after = report_run()
            read = lambda path: path.read_text() if path.exists() else ''
            return early, healthy, after, read(log / 'pkill'), read(log / 'sudo'), read(state / 'min')
        finally:
            try:
                os.killpg(proc.pid, 9)
            except ProcessLookupError:
                pass


    def watch_ok(start, report):
        early, healthy, after, pkill, sudo, low = watch_run(start, report)
        return (not early and healthy[0] == 0 and 'watchdog saw after the cleanup: 50000 MB at ' in healthy[1]
                and '; before the cleanup: 20000 MB, after it: 50000 MB\n' in healthy[1]
                and '::error' not in healthy[1] and after[0] == 1
                and '::error title=disk space::Free disk space fell to 600 MB' in after[1]
                and pkill.startswith('-TERM -x dune\n-KILL -x dune\n-TERM -x dune\n') and low.startswith('600 MB at ')
                and sudo.startswith('rm -rf /usr/local/lib/android '))


    assert watch_ok(watch_start, watch_report), watch_run(watch_start, watch_report)
    print('PASS the disk watchdog stops dune under its floor and the report names disk space, red')
    for label, start, report in (
            ('a floor never reached', watch_start.replace('-lt "$floor_mb"', '-lt 0'), watch_report),
            ('a low counted before the cleanup ends', watch_start.replace('[ -n "$cleaned" ] && ', ''), watch_report),
            ('a failed cleanup that never marks its end',
             watch_start.replace('/opt/hostedtoolcache/CodeQL || true;', '/opt/hostedtoolcache/CodeQL;'), watch_report),
            ('a watchdog that stops dune only once',
             watch_start.replace('pkill -KILL -x dune || true\n', 'pkill -KILL -x dune || true\n  return 0\n'),
             watch_report),
            ('a watchdog that only asks dune to stop', watch_start.replace('pkill -KILL -x dune', 'true'), watch_report),
            ('a watchdog holding the step\'s output', watch_start.replace('disk_watch </dev/null >/dev/null 2>&1 &', 'disk_watch &'),
             watch_report),
            ('a report that stays green on a trip', watch_start, watch_report.replace('  exit 1\n', '', 1)),
            ('no cleanup', watch_start.replace('sudo rm -rf', 'true'), watch_report)):
        assert (start, report) != (watch_start, watch_report), label
        try:
            ok = watch_ok(start, report)
        except (AssertionError, subprocess.TimeoutExpired):
            ok = False
        assert not ok, 'accepted mutant: ' + label
        print('PASS rejected mutant: disk watchdog with', label)
elif leg == 'harness-logs':
    job_name = 'harness-legs-alone'
    upload_name = 'Upload failed shell harness logs'
    summary_name = 'Link shell harness logs in job summary'

    def check_harness_logs(text):
        _, shards = harness_shards(text)
        run_step = named_step(text, job_name, 'Run every gated leg and group alone')
        upload_step = named_step(text, job_name, upload_name)
        summary_step = named_step(text, job_name, summary_name)
        steps = workflow_steps(text, job_name)
        assert steps.index(run_step) < steps.index(upload_step) < steps.index(summary_step), \
            'harness log steps must run in order: checker, upload, summary'
        check_step_keys(upload_step, {'name', 'id', 'if', 'uses', 'with'})
        check_step_keys(summary_step, {'name', 'if', 'env', 'run'})
        logs_dirs = re.findall(r'^        HARNESS_LOGS_DIR: (.+)$', run_step, re.M)
        assert len(logs_dirs) == 1 and logs_dirs[0].startswith('${{ runner.temp }}/'), \
            'HARNESS_LOGS_DIR must live under runner.temp'
        logs_dir_expr = logs_dirs[0]
        assert '        RUN_ATTEMPT: ${{ github.run_attempt }}\n' in run_step, \
            'checker step must bind RUN_ATTEMPT to github.run_attempt'

        assert step_single_line(upload_step, 'id', 'upload step') == 'upload-logs', \
            'upload step needs id: upload-logs'
        assert step_single_line(upload_step, 'uses', 'upload step') == 'actions/upload-artifact@v4', \
            'upload step must use actions/upload-artifact@v4'
        assert '        name: ${{ steps.run-legs.outputs.artifact_name }}\n' in upload_step, \
            'upload step must read artifact_name from run-legs'
        upload_paths = re.findall(r'^        path: (.+)$', upload_step, re.M)
        assert upload_paths == [logs_dir_expr], \
            'upload path must match HARNESS_LOGS_DIR (%s != %s)' % (upload_paths, logs_dir_expr)
        assert '        if-no-files-found: warn\n' in upload_step, \
            'upload step must set if-no-files-found: warn'
        upload_if = step_single_line(upload_step, 'if', 'upload step')
        for case, status, outcome, expected in (
                ('checker succeeds', 'success', 'success', False),
                ('setup fails before checker', 'failure', 'skipped', False),
                ('checker fails', 'failure', 'failure', True),
                ('job cancelled', 'cancelled', 'cancelled', False),
        ):
            actual = expression(upload_if, 'schedule', job_status=status, run_legs_outcome=outcome)
            assert actual is expected, 'upload %s: expected %s' % (case, expected)

        summary_if = step_single_line(summary_step, 'if', 'summary step')
        sample_url = 'https://github.com/lukstafi/ocannl-staging/actions/runs/1/artifacts/2'
        for case, status, url, expected in (
                ('checker succeeds', 'success', '', False),
                ('upload skipped or no artifact', 'failure', '', False),
                ('upload succeeded after failure', 'failure', sample_url, True),
                ('job cancelled', 'cancelled', sample_url, False),
        ):
            actual = expression(summary_if, 'schedule', job_status=status, upload_artifact_url=url)
            assert actual is expected, 'summary %s: expected %s' % (case, expected)
        for binding in (
                '        HARNESS_SHARD: ${{ matrix.shard }}\n',
                '        ARTIFACT_NAME: ${{ steps.run-legs.outputs.artifact_name }}\n',
                '        ARTIFACT_URL: ${{ steps.upload-logs.outputs.artifact-url }}\n',
        ):
            assert binding in summary_step, 'summary step missing env binding: ' + binding.strip()
        return (shards, workflow_script(run_step), workflow_script(summary_step),
                upload_step, summary_step, upload_if, summary_if, logs_dir_expr)

    (shards, run_script, summary_script,
     upload_step, summary_step, upload_if, summary_if, logs_dir_expr) = check_harness_logs(source)
    for name in (upload_name, summary_name):
        rejects_post_comment_key(check_harness_logs, source, job_name, name)
    for label, step, old, new, reason in (
            ('upload without failure()', upload_step,
             '      if: ' + upload_if + '\n',
             "      if: ${{ steps.run-legs.outcome == 'failure' }}\n",
             'upload checker fails'),
            ('upload without run-legs outcome check', upload_step,
             '      if: ' + upload_if + '\n',
             '      if: ${{ failure() }}\n',
             'upload setup fails before checker'),
            ('summary without failure()', summary_step,
             '      if: ' + summary_if + '\n',
             "      if: ${{ steps.upload-logs.outputs.artifact-url != '' }}\n",
             'summary upload succeeded after failure'),
            ('summary without artifact-url check', summary_step,
             '      if: ' + summary_if + '\n',
             '      if: ${{ failure() }}\n',
             'summary upload skipped or no artifact'),
            ('mismatched upload path', upload_step,
             '        path: ' + logs_dir_expr + '\n',
             '        path: ' + logs_dir_expr + '-other\n',
             'upload path must match HARNESS_LOGS_DIR'),
    ):
        assert step.count(old) == 1 and source.count(step) == 1, label
        mutant_step = step.replace(old, new, 1)
        assert mutant_step != step, label
        rejects_order(check_harness_logs, source.replace(step, mutant_step, 1), label, reason)

    checker_step = '    - name: Run every gated leg and group alone\n'
    assert source.count(checker_step) == 1, 'harness checker step moved'
    rejects_order(check_harness_logs,
                  source.replace(checker_step, checker_step + "      'continue-on-error': true\n", 1),
                  'checker step with quoted continue-on-error',
                  "unsupported key syntax:       'continue-on-error': true")
    upload_step_header = '    - name: Upload failed shell harness logs\n'
    assert source.count(upload_step_header) == 1, 'harness upload step moved'
    before_upload = source[:source.index(upload_step_header)].splitlines()[-1]
    assert before_upload.startswith('    #'), \
        'expected four-space comment before upload step: ' + before_upload
    rejects_order(check_harness_logs,
                  source.replace(upload_step_header, "      'continue-on-error': true\n" + upload_step_header, 1),
                  'checker step with quoted continue-on-error after comments',
                  "unsupported key syntax:       'continue-on-error': true")

    # Execute the extracted checker and summary scripts with hermetic stubs.
    work = Path(sys.argv[2]) / 'harness-logs'
    (work / 'tools').mkdir(parents=True)
    stub = work / 'tools/harness-legs-alone.sh'
    stub.write_text(
        '#!/usr/bin/env bash\n'
        'printf "%s\\n" "$@" > "$STUB_ARGS"\n'
        'if [ -e "$HARNESS_LOGS_DIR/stale" ]; then echo stale-file-survived >&2; exit 9; fi\n'
        'mkdir -p "$HARNESS_LOGS_DIR/fixture"\n'
        'echo "complete failure log" > "$HARNESS_LOGS_DIR/fixture/alone-1"\n'
        'exit "${STUB_EXIT:-0}"\n'
    )
    stub.chmod(0o755)
    seen_names = set()
    for shard in shards:
        for attempt, stub_exit in (('1', 0), ('1', 1), ('2', 1)):
            tag = '%s-a%s-e%d' % (shard.replace('/', '-'), attempt, stub_exit)
            logs_dir = work / ('logs-' + tag)
            logs_dir.mkdir(parents=True)
            (logs_dir / 'stale').write_text('old\n')
            gh_output = work / ('output-' + tag)
            gh_output.write_text('')
            stub_args = work / ('args-' + tag)
            env = dict(os.environ, HARNESS_SHARD=shard, HARNESS_LOGS_DIR=str(logs_dir),
                       RUN_ATTEMPT=attempt, GITHUB_OUTPUT=str(gh_output),
                       STUB_ARGS=str(stub_args), STUB_EXIT=str(stub_exit))
            res = subprocess.run([sys.argv[5], '-eo', 'pipefail', '-c', run_script],
                                 cwd=work, env=env, capture_output=True, text=True, timeout=15)
            assert res.returncode == stub_exit, (shard, attempt, stub_exit, res.returncode, res.stderr)
            assert stub_args.read_text().splitlines() == ['--shard', shard, '--logs', str(logs_dir)]
            out_lines = gh_output.read_text().splitlines()
            assert len(out_lines) == 1 and out_lines[0].startswith('artifact_name='), out_lines
            name = out_lines[0].split('=', 1)[1]
            assert '/' not in name and ('attempt' + attempt) in name, name
            if stub_exit == 1:
                seen_names.add(name)
                assert (logs_dir / 'fixture/alone-1').read_text() == 'complete failure log\n'
    assert len(seen_names) == len(shards) * 2, \
        'artifact names collided across shards or attempts: %s' % seen_names

    summary_file = work / 'step-summary.md'
    summary_file.write_text('')
    sample_name = sorted(seen_names)[-1]
    sample_url = 'https://github.com/lukstafi/ocannl-staging/actions/runs/42/artifacts/99'
    res = subprocess.run(
        [sys.argv[5], '-eo', 'pipefail', '-c', summary_script],
        cwd=work,
        env=dict(os.environ, HARNESS_SHARD=shards[-1], ARTIFACT_NAME=sample_name,
                 ARTIFACT_URL=sample_url, GITHUB_STEP_SUMMARY=str(summary_file)),
        capture_output=True, text=True, timeout=15,
    )
    assert res.returncode == 0, res.stderr
    summary_text = summary_file.read_text()
    assert shards[-1] in summary_text and ('[%s](%s)' % (sample_name, sample_url)) in summary_text, summary_text
    print('PASS failed shell harness shards capture logs under runner.temp, upload an artifact, and link it in the job summary')
elif leg == 'unknown-contract':
    original = (root / 'test/operations/ci_matrix.sh').read_text()
    gates = list(re.finditer(r"^harness_leg_run '([a-z][a-z0-9-]*)' run_contract$", original, re.M))
    gate = next((gate for gate in gates if gate[1] != leg), None)
    assert gate is not None, 'no contract gate in the supported literal form'
    name = gate[1] + '-missing-contract'
    assert all(other[1] != name for other in gates), 'renamed contract gate already exists: ' + name
    renamed = original[:gate.start(1)] + name + original[gate.end(1):]

    private = Path(sys.argv[2]) / 'renamed-gate'
    copy = private / 'test/operations/ci_matrix.sh'
    copy.parent.mkdir(parents=True)
    for dependency in ('.github', 'scripts', 'tools'):
        (private / dependency).symlink_to(root / dependency, target_is_directory=True)

    diagnostic = 'AssertionError: unknown CI contract leg: ' + name

    def observe(body):
        copy.write_text(body)
        result = subprocess.run([sys.argv[5], str(copy), '--only', f'^{name}$'],
                                env=dict(os.environ, PYTHON_COLORS='0'),
                                capture_output=True, text=True, timeout=15)
        ran = [line for line in result.stdout.splitlines() if line.startswith('  RAN   ')]
        assert ran == ['  RAN   ' + name], (result.returncode, result.stdout, result.stderr)
        refused = result.returncode == 1 and diagnostic in result.stderr.splitlines()
        return refused, result

    refused, result = observe(renamed)
    assert refused, (result.returncode, result.stdout, result.stderr)
    print(f'PASS renamed gate: exit {result.returncode}, {diagnostic}')

    guard = "    raise AssertionError('unknown CI contract leg: ' + leg)"
    assert renamed.splitlines().count(guard) == 1, 'unknown-contract guard missing or duplicated'
    refused, result = observe(renamed.replace(guard + '\n', '    pass\n', 1))
    assert not refused and result.returncode == 0 and diagnostic not in result.stderr.splitlines(), (
        result.returncode, result.stdout, result.stderr)
    print(f'PASS rejected guard removal for {name}: exit {result.returncode}, diagnostic absent')
elif leg == 'shape-cross-check':
    step_name = 'Run shape-touching tests under shape_substitution_cross_check'

    def check_shape_cross_check(text):
        job = job_block(text, 'shape-cross-check')
        guard_line = job.splitlines()[0]
        assert guard_line.startswith('    if: ' + SCHEDULED_GUARD), \
            'shape-cross-check must be a scheduled side job: ' + guard_line
        guard = guard_line.removeprefix('    if: ')
        _, ordinary = compiler_input(text)
        head, ancestor = 'a' * 40, 'b' * 40
        assert expression(guard, 'schedule', compiler=ordinary), \
            'shape-cross-check must run on schedule'
        assert expression(guard, 'workflow_dispatch', compiler=ordinary), \
            'shape-cross-check must run on ordinary dispatch'
        assert expression(guard, 'workflow_dispatch', compiler=ordinary, expected_sha=head, sha=head), \
            'shape-cross-check must run when dispatch pins its own head'
        assert not expression(guard, 'workflow_dispatch', compiler=ordinary, expected_sha=ancestor, sha=head), \
            'shape-cross-check must skip an ancestor expected_sha dispatch'
        assert not expression(guard, 'pull_request', compiler=ordinary), \
            'shape-cross-check must not run on pull_request'
        assert not expression(guard, 'workflow_dispatch', windows=True, compiler=ordinary), \
            'shape-cross-check must not run in windows_only fallback'
        assert not expression(guard, 'workflow_dispatch', windows_smoke_only=True, compiler=ordinary), \
            'shape-cross-check must not run in windows_smoke_only dispatch'
        assert not expression(guard, 'workflow_dispatch', per_pr_only=True, compiler=ordinary), \
            'shape-cross-check must not run in per_pr_only dispatch'
        step = named_step(text, 'shape-cross-check', step_name)
        assert '      shell: bash\n' in step, \
            'shape-cross-check step needs shell: bash for pipefail'
        assert '        OCANNL_SHAPE_SUBSTITUTION_CROSS_CHECK: "true"\n' in step, \
            'shape-cross-check step must set OCANNL_SHAPE_SUBSTITUTION_CROSS_CHECK: "true"'
        check_step_keys(step, {'name', 'shell', 'env', 'run'})
        return workflow_script(step), job, step

    script, job_text, step_text = check_shape_cross_check(source)
    rejects_post_comment_key(check_shape_cross_check, source, 'shape-cross-check', step_name)
    for label, old, new, reason in (
            ('missing pipefail shell', '      shell: bash\n', '', 'shell: bash for pipefail'),
            ('cross-check disabled in env',
             '        OCANNL_SHAPE_SUBSTITUTION_CROSS_CHECK: "true"\n',
             '        OCANNL_SHAPE_SUBSTITUTION_CROSS_CHECK: "false"\n',
             'OCANNL_SHAPE_SUBSTITUTION_CROSS_CHECK: "true"'),
            ('runs on ancestor expected_sha dispatch',
             ' && (!inputs.expected_sha || inputs.expected_sha == github.sha)',
             '',
             'skip an ancestor expected_sha dispatch'),
            ('runs on per_pr_only dispatch',
             ' && !inputs.per_pr_only',
             '',
             'must not run in per_pr_only dispatch'),
            ('runs on windows_smoke_only dispatch',
             ' && !inputs.windows_smoke_only',
             '',
             'must not run in windows_smoke_only dispatch'),
    ):
        on_job = label.startswith('runs on ')
        assert old in (job_text if on_job else step_text), label
        if not on_job:
            mutant_step = step_text.replace(old, new, 1)
            mutant = source.replace(step_text, mutant_step, 1)
        else:
            mutant_job = job_text.replace(old, new, 1)
            mutant = source.replace(job_text, mutant_job, 1)
        assert mutant != source, label
        rejects_order(check_shape_cross_check, mutant, label, reason)

    work = Path(sys.argv[2]) / 'shape-cross-check'
    bin_dir = work / 'bin'
    ops_dir = work / 'test' / 'operations'
    built_ops = work / '_build' / 'default' / 'test' / 'operations'
    runner_temp = work / 'runner-temp'
    for d in (bin_dir, ops_dir, built_ops, runner_temp):
        d.mkdir(parents=True)

    # Synthetic operations sources covering Row., Shape., non-shape, prefix-sharing,
    # and helper (no runtest- alias) files.
    (ops_dir / 'shape_substitution_chains.ml').write_text('let _ = Row.substitution_cross_checked ()\n')
    (ops_dir / 'shape_program_sweep.ml').write_text('let _ = Shape.make\n')
    (ops_dir / 'row_probe.ml').write_text('let _ = Row.solve_inequalities\n')
    (ops_dir / 'row_probe_other.ml').write_text('let _ = 42\n')
    (ops_dir / 'unrelated.ml').write_text('let _ = 1\n')
    (ops_dir / 'row_helper_only.ml').write_text('let _ = Row.solve_inequalities\n')

    stub_opam = bin_dir / 'opam'
    stub_opam.write_text('#!/usr/bin/env bash\nshift\nshift\nexec "$@"\n')
    stub_opam.chmod(0o755)

    stub_dune = bin_dir / 'dune'
    stub_dune.write_text(
        '#!/usr/bin/env bash\n'
        'if [ "$1 $2 $3" = "show aliases --display=quiet" ]; then\n'
        '  if [ "${STUB_ALIASES_RC:-0}" -ne 0 ]; then\n'
        '    echo "synthetic dune alias discovery failure" >&2\n'
        '    exit "$STUB_ALIASES_RC"\n'
        '  fi\n'
        '  if [ "${STUB_ALIASES_STREAM:-stderr}" = "stderr" ]; then\n'
        '    printf "%s\\n" "$STUB_ALIASES" >&2\n'
        '  else\n'
        '    printf "%s\\n" "$STUB_ALIASES"\n'
        '  fi\n'
        '  exit 0\n'
        'fi\n'
        'if [ "$1" = "build" ]; then\n'
        '  shift\n'
        '  printf "%s\\n" "$@" > "$STUB_BUILD_ARGS"\n'
        '  if [ "${OCANNL_SHAPE_SUBSTITUTION_CROSS_CHECK:-}" = "true" ] && [ "${STUB_EMIT_SKIP:-1}" = "1" ]; then\n'
        '    echo "SKIPPED on shape_substitution_cross_check=true (vacuous): synthetic claim" >&2\n'
        '  fi\n'
        '  exit "${STUB_BUILD_RC:-0}"\n'
        'fi\n'
        'exit 2\n'
    )
    stub_dune.chmod(0o755)

    stub_exe = built_ops / 'shape_substitution_chains.exe'
    stub_exe.write_text(
        '#!/usr/bin/env bash\n'
        'if [ "${STUB_SOURCING_RC:-0}" -ne 0 ]; then\n'
        '  echo "synthetic sourcing probe failure" >&2\n'
        '  exit "$STUB_SOURCING_RC"\n'
        'fi\n'
        'has_flag=0\n'
        'for arg in "$@"; do\n'
        '  [ "$arg" = "--ocannl_log_config_sourcing=true" ] && has_flag=1\n'
        'done\n'
        'if [ "$has_flag" -eq 1 ]; then\n'
        '  if [ "${OCANNL_SHAPE_SUBSTITUTION_CROSS_CHECK:-}" = "true" ] && [ "${STUB_SOURCING_TRUE:-1}" = "1" ]; then\n'
        '    printf "Retrieving commandline, environment, or config file variable ocannl_shape_substitution_cross_check\\nFound true, environment OCANNL_SHAPE_SUBSTITUTION_CROSS_CHECK\\n" >&2\n'
        '  else\n'
        '    printf "Retrieving commandline, environment, or config file variable ocannl_shape_substitution_cross_check\\nNot found, using default false\\n" >&2\n'
        '  fi\n'
        'fi\n'
    )
    stub_exe.chmod(0o755)

    default_aliases = '\n'.join([
        'all',
        'runtest',
        'runtest-env_spelling_gate',
        'runtest-row_probe',
        'runtest-row_probe-variant',
        'runtest-row_probe_other',
        'runtest-shape_program_sweep',
        'runtest-shape_program_sweep-list-known',
        'runtest-shape_substitution_chains',
        'runtest-unrelated',
    ])

    def run_step(step_script=script, **overrides):
        args_file = work / 'build-args.txt'
        if args_file.exists():
            args_file.unlink()
        env = dict(
            os.environ,
            PATH=str(bin_dir) + os.pathsep + os.environ.get('PATH', ''),
            RUNNER_TEMP=str(runner_temp),
            OCANNL_SHAPE_SUBSTITUTION_CROSS_CHECK='true',
            STUB_ALIASES=default_aliases,
            STUB_ALIASES_STREAM='stderr',
            STUB_BUILD_ARGS=str(args_file),
            STUB_ALIASES_RC='0',
            STUB_BUILD_RC='0',
            STUB_EMIT_SKIP='1',
            STUB_SOURCING_RC='0',
            STUB_SOURCING_TRUE='1',
        )
        env.update(overrides)
        res = subprocess.run([sys.argv[5], '-eo', 'pipefail', '-c', step_script],
                             cwd=work, env=env, capture_output=True, text=True, timeout=15)
        built = args_file.read_text().splitlines() if args_file.exists() else []
        return res, built

    want_targets = [
        '@test/einsum/runtest',
        '@test/operations/runtest-env_spelling_gate',
        '@test/operations/runtest-row_probe',
        '@test/operations/runtest-row_probe-variant',
        '@test/operations/runtest-shape_program_sweep',
        '@test/operations/runtest-shape_program_sweep-list-known',
        '@test/operations/runtest-shape_substitution_chains',
    ]
    for stream in ('stderr', 'stdout'):
        res, built = run_step(STUB_ALIASES_STREAM=stream)
        assert res.returncode == 0, (stream, res.returncode, res.stdout, res.stderr)
        assert built == want_targets, (stream, built, want_targets)
        assert 'Found true, environment OCANNL_SHAPE_SUBSTITUTION_CROSS_CHECK' in res.stdout, res.stdout
    print('PASS shape-cross-check derives Row./Shape. operations aliases + test/einsum from stderr/stdout and verifies cross-check activation')

    for label, overrides, expected_rc, needle in (
            ('dune alias discovery failure preserves diagnostics and exit code',
             dict(STUB_ALIASES_RC='7'), 7, 'synthetic dune alias discovery failure'),
            ('empty dune alias listing', dict(STUB_ALIASES='all\nruntest'), None, 'returned no runtest-* aliases'),
            ('exit-0 dune load error diagnostic on stderr',
             dict(STUB_ALIASES=default_aliases + '\nFile "test/operations/dune", line 1:\nError: syntax error'),
             None, 'unexpected line in dune show aliases output'),
            ('missing canary alias',
             dict(STUB_ALIASES=default_aliases.replace('runtest-shape_substitution_chains\n', '')),
             None, 'expected canary @test/operations/runtest-shape_substitution_chains missing'),
            ('dune build failure through tee', dict(STUB_BUILD_RC='1'), 1, ''),
            ('cross-check missing from dune build stderr', dict(STUB_EMIT_SKIP='0'), None,
             "lacked 'SKIPPED on shape_substitution_cross_check=true'"),
            ('sourcing probe failure preserves diagnostics and exit code',
             dict(STUB_SOURCING_RC='9'), 9, 'synthetic sourcing probe failure'),
            ('cross-check missing from config-sourcing probe', dict(STUB_SOURCING_TRUE='0'), None,
             "did not report 'Found true, environment OCANNL_SHAPE_SUBSTITUTION_CROSS_CHECK'"),
            ('cross-check env unset', dict(OCANNL_SHAPE_SUBSTITUTION_CROSS_CHECK=''), None,
             "lacked 'SKIPPED on shape_substitution_cross_check=true'"),
    ):
        r, _ = run_step(**overrides)
        if expected_rc is not None:
            assert r.returncode == expected_rc, (label, r.returncode, expected_rc, r.stdout, r.stderr)
        else:
            assert r.returncode != 0, label + ' unexpectedly passed'
        if needle:
            assert needle in (r.stdout + r.stderr), (label, r.stdout, r.stderr)
        print('PASS rejected negative control:', label)

    missing_flag_script = script.replace(' --ocannl_log_config_sourcing=true', '', 1)
    assert missing_flag_script != script, 'config-sourcing flag missing from extracted script'
    r, _ = run_step(step_script=missing_flag_script)
    assert r.returncode != 0 and "did not report 'Found true, environment OCANNL_SHAPE_SUBSTITUTION_CROSS_CHECK'" in (r.stdout + r.stderr), (
        r.returncode, r.stdout, r.stderr)
    print('PASS rejected mutant: sourcing probe drops --ocannl_log_config_sourcing=true')
else:
    raise AssertionError('unknown CI contract leg: ' + leg)
PY

run_contract() {
  local rc=0
  python3 "$TMP/contracts.py" "$root/.github/workflows/ci.yml" "$TMP" \
    "$("$root/tools/ci-shard.sh" aliases)" "${harness_leg_current}" "$BASH" || rc=$?
  report "$rc" "${harness_leg_current} controls"
}

harness_leg_run 'matrix' run_contract
harness_leg_run 'env-triggers' run_contract
harness_leg_run 'train-shards' run_contract
harness_leg_run 'workflow-readers' run_contract
harness_leg_run 'step-order' run_contract
harness_leg_run 'host-evidence' run_contract
harness_leg_run 'depexts' run_contract
harness_leg_run 'windows-helper' run_contract
harness_leg_run 'census-save' run_contract
harness_leg_run 'weigh' run_contract
harness_leg_run 'dispatch-guard' run_contract
harness_leg_run 'disk-watchdog' run_contract
harness_leg_run 'harness-logs' run_contract
harness_leg_run 'unknown-contract' run_contract
harness_leg_run 'shape-cross-check' run_contract
finish
