import collections
import os
import re
import sys

path, split_dir, measure = sys.argv[1:4]
data = open(path, 'rb').read()
n = len(data)
OPEN, CLOSE, COLON = 40, 41, 58
FINISH = (b'process', b'finish')
# The fields decoded as text, per event kind; no other kind is opened.
TEXT = {FINISH: {b'prog', b'dir', b'target_files'}}


class Bad(Exception):
    """Not a complete canonical-S-expression trace; carries an offset, never trace bytes."""


def atom(i):
    # `N:bytes` -> (start, end) of the bytes, which is also the next offset.
    j = i
    while j < n and 48 <= data[j] <= 57:
        j += 1
    if j == i or j >= n or data[j] != COLON:
        raise Bad(i)
    start = j + 1
    end = start + int(data[i:j])
    if end > n:
        raise Bad(i)
    return start, end


def skip(i):
    # Step over one element, atom or list, without decoding any of it.
    depth = 0
    while True:
        if i >= n:
            raise Bad(i)
        if data[i] == OPEN:
            depth += 1
            i += 1
        elif data[i] == CLOSE:
            if depth == 0:
                raise Bad(i)
            depth -= 1
            i += 1
        else:
            i = atom(i)[1]
        if depth == 0:
            return i


def skip_to_close(i):
    while True:
        if i >= n:
            raise Bad(i)
        if data[i] == CLOSE:
            return i + 1
        i = skip(i)


def head(i):
    # The atom at I as bytes, or None at a list or a close; and the offset after it.
    if i >= n:
        raise Bad(i)
    if data[i] in (OPEN, CLOSE):
        return None, i
    s, e = atom(i)
    return data[s:e], e


def value(i):
    # Decode one element: an atom as str, a list as a list.
    if i >= n:
        raise Bad(i)
    if data[i] != OPEN:
        s, e = atom(i)
        return data[s:e].decode('utf8', 'replace'), e
    out, i = [], i + 1
    while True:
        if i >= n:
            raise Bad(i)
        if data[i] == CLOSE:
            return out, i + 1
        v, i = value(i)
        out.append(v)


def duration_ns(i):
    # The time slot at I, `(start duration)` in nanoseconds: the duration, its
    # atoms checked as bytes and decoded only when all decimal digits; any other
    # shape is a refusal at its offset (a finish event dune always times).
    if i >= n or data[i] != OPEN:
        raise Bad(i)
    spans, j = [], i + 1
    while j < n and data[j] not in (OPEN, CLOSE):
        s, e = atom(j)
        spans.append((s, e))
        j = e
    if j >= n or data[j] != CLOSE or len(spans) != 2 or not all(data[s:e].isdigit() for s, e in spans):
        raise Bad(i)
    s, e = spans[1]
    return int(data[s:e]), j + 1


CPU = (b'user_cpu_time', b'system_cpu_time')


def cpu_ns(i):
    # The rusage at I, `((KEY VALUE) ...)`: the sum of its user and system CPU
    # times in nanoseconds, each checked as bytes and decoded only when all
    # decimal digits; every other entry (maxrss, faults, ...) is skipped by its
    # length prefixes, never decoded.
    if i >= n or data[i] != OPEN:
        raise Bad(i)
    total, j = 0, i + 1
    while True:
        if j >= n:
            raise Bad(j)
        if data[j] == CLOSE:
            return total, j + 1
        if data[j] != OPEN:
            raise Bad(j)
        key, k = head(j + 1)
        if key in CPU:
            if k >= n or data[k] in (OPEN, CLOSE):
                raise Bad(k)
            s, e = atom(k)
            if not data[s:e].isdigit():
                raise Bad(k)
            total += int(data[s:e])
            k = e
        j = skip_to_close(k)


def event(i):
    # One top-level event -> (kind, fields) for a kind in TEXT, else None.
    if data[i] != OPEN:
        raise Bad(i)
    cat, i = head(i + 1)
    name, i = head(i) if cat is not None else (None, i)
    kind = (cat, name)
    text = TEXT.get(kind)
    if text is None:
        return None, skip_to_close(i)
    if data[i] == CLOSE:
        return (kind, {}), i + 1
    fields = {}
    if kind == FINISH:
        fields['ns'], i = duration_ns(i)
    else:
        i = skip(i)  # the time slot
    while True:
        if i >= n:
            raise Bad(i)
        if data[i] == CLOSE:
            return (kind, fields), i + 1
        if data[i] != OPEN:
            i = skip(i)
            continue
        key, j = head(i + 1)
        if key in text:
            fields[key.decode()], j = value(j)
        elif kind == FINISH and key == b'rusage':
            fields['cpu_ns'], j = cpu_ns(j)
        i = skip_to_close(j)


events, i = [], 0
try:
    while i < n:
        if data[i] in b' \t\r\n':
            i += 1
            continue
        ev, i = event(i)
        if ev is not None:
            events.append(ev)
except Bad as e:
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
