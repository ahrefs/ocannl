import collections
import os
import re
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dune_trace_csexp import Bad, CLOSE, OPEN, Reader, Short

path, split_dir, measure = sys.argv[1:4]
data = open(path, 'rb').read()
n = len(data)
reader = Reader(data)
FINISH = (b'process', b'finish')
# The fields decoded as text, per event kind; no other kind is opened.
TEXT = {FINISH: {b'prog', b'dir', b'target_files'}}


def event(i):
    # One top-level event -> (kind, fields) for a kind in TEXT, else None.
    if data[i] != OPEN:
        raise Bad(i)
    cat, i = reader.head_atom(i + 1)
    name, i = reader.head_atom(i) if cat is not None else (None, i)
    kind = (cat, name)
    text = TEXT.get(kind)
    if text is None:
        return None, reader.skip_to_close(i)
    if i >= n:
        raise Short(i)
    if data[i] == CLOSE:
        return (kind, {}), i + 1
    fields = {}
    if kind == FINISH:
        fields['ns'], i = reader.duration_ns(i)
    else:
        i = reader.skip(i)  # the time slot
    while True:
        if i >= n:
            raise Short(i)
        if data[i] == CLOSE:
            return (kind, fields), i + 1
        if data[i] != OPEN:
            i = reader.skip(i)
            continue
        key, j = reader.head_atom(i + 1)
        if key in text:
            fields[key.decode()], j = reader.value(j)
        elif kind == FINISH and key == b'rusage':
            fields['cpu_ns'], j = reader.cpu_ns(j)
        i = reader.skip_to_close(j)


events, i = [], 0
try:
    while i < n:
        if data[i] in b' \t\r\n':
            i += 1
            continue
        ev, i = event(i)
        if ev is not None:
            events.append(ev)
except (Short, Bad) as e:
    sys.exit('ci-shard.sh: %s is not a canonical-S-expression dune trace (dune >= 3.24): '
             'malformed or cut short at byte %d' % (path, e.args[0]))
toolchain = {'ppx.exe', 'menhir', 'cc', 'gcc', 'clang', 'ar', 'as', 'ld'}
# An alias action's target: `<build>/.actions/<context>/<dir>/<alias>-<digest>`, or from dune 3.25
# on `<build>/.actions/<context>/<dir>/<digest>`, naming no alias (gh-ocannl-2216).
ACTION = re.compile(r'(?:^|/)\.actions/[^/]+/(?:(.*)/)?(?:([^/]+)-)?[0-9a-f]{32}$')


def in_context(path):
    # A path relative to the build context, whose root is the last `default`
    # component: `_build/default`, a sandbox's `.sandbox/<hash>/default`, or a
    # --build-dir's `<dir>/default`.
    return re.sub(r'^(?:.*/)?default(?:/|$)', '', path) or '.'


def unit_of(fields, prog):
    # The unit a process ran for, from its first target: an alias action of the
    # split directory's `runtest-<name>` is unit <name>, any other of its
    # aliases (bin-smoke) belongs to @rest; a file target <name>.<ext...> there
    # is unit <name>; anything elsewhere is @rest. A process without a target,
    # or an alias action whose target names no alias (dune >= 3.25), is placed
    # by its directory and named after its program.
    targets = fields.get('target_files')
    for t in targets if isinstance(targets, list) else []:
        if not isinstance(t, str):
            continue
        m = ACTION.search(t)
        if m and m.group(2) is None:
            break   # an alias action dune no longer names: placed as one without a target
        if m:
            if (m.group(1) or '.') != split_dir or not m.group(2).startswith('runtest-'):
                return '@rest'
            return m.group(2)[len('runtest-'):]
        directory, base = os.path.split(in_context(t))
        return base.split('.', 1)[0] if (directory or '.') == split_dir else '@rest'
    directory = fields.get('dir')
    if in_context(directory if isinstance(directory, str) else '') != split_dir:
        return '@rest'
    return prog.removesuffix('.exe')


cost = collections.Counter()
seen = untimed = 0
for kind, fields in events:
    if kind != FINISH:
        continue
    seen += 1
    prog = fields.get('prog')
    prog = os.path.basename(prog) if isinstance(prog, str) else ''
    if prog.startswith('ocaml') or prog in toolchain:
        continue
    if measure == 'wall':
        cost[unit_of(fields, prog)] += fields.get('ns', 0) / 1e9
        continue
    if 'cpu_ns' not in fields:
        untimed += 1
    cost[unit_of(fields, prog)] += fields.get('cpu_ns', 0) / 1e9
if not seen:
    sys.exit('ci-shard.sh: no finished processes in %s (cached build?)' % path)
if untimed:
    print('ci-shard.sh: warning: %d finished processes carry no rusage; each weighs 0' % untimed,
          file=sys.stderr)
for name, seconds in cost.most_common():
    print('%s %.0f' % (name, seconds))
