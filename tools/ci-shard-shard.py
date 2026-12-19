import os
import re
import sys

mode, k, n, kind, suite, split_dir, default_weight, table, train_table, root, wall_table, min_weight \
    = sys.argv[1:13]
# The here-string ends the text with one newline of its own.
text = open(3, encoding='utf-8', errors='surrogateescape').read()[:-1]
k, n, default_weight = int(k), int(n), float(default_weight)
suite = suite.split()


def die(message):
    print('ci-shard.sh: ' + message, file=sys.stderr)
    sys.exit(2)


def dune_file(d):
    return root + '/' + ('' if d == '.' else d + '/') + 'dune'


def main_units():
    listing, _, dirs = text.partition('\n--dirs--\n')
    listing, _, targets = listing.partition('\n--targets--\n')
    dirs = dirs.split()
    for line in listing.splitlines():
        if line.startswith('Error'):
            die('dune show aliases refused:\n' + listing)
    for line in targets.splitlines():
        if line.startswith('Error'):
            die('dune show targets refused:\n' + targets)

    # One block per directory: a `DIR:` header (dune omits it when asked about a
    # single directory, which this never does), then one alias per line. Anything
    # before the first header is dune's own chatter (a warning shares the stream):
    # passed through, not parsed.
    blocks, current = {}, None
    for line in listing.splitlines():
        if not line.strip():
            continue
        if line.endswith(':') and line[:-1] in dirs:
            current = blocks.setdefault(line[:-1], set())
        elif current is None:
            print(line, file=sys.stderr)
        else:
            current.add(line.strip())
    for d in dirs:
        # `default` is defined in every directory dune sees: its absence means
        # dune did not report on the directory at all.
        if 'default' not in blocks.get(d, ()):
            die('dune show aliases reported nothing for %s:\n%s' % (d, listing))
    if split_dir not in blocks:
        die('%s holds no tracked dune file' % split_dir)
    split_aliases = blocks[split_dir]
    tests = sorted(a[len('runtest-'):] for a in split_aliases if a.startswith('runtest-'))
    if 'runtest' not in split_aliases or not tests:
        die('%s lists no runtest-<name> aliases; refusing to shard it' % split_dir)

    # A dune file defining `default` itself (the alias stanza's name, an alias or
    # aliases field): comments stripped first, so this prose's own kind is safe.
    explicit = re.compile(r'\(\s*name\s+default\s*\)|\(\s*alias(?:es)?\b[^()]*\bdefault\b')
    for d in dirs:
        path = dune_file(d)
        code = re.sub(r';[^\n]*', '', open(path).read())
        if explicit.search(code):
            die('%s defines the default alias; @@dir/all no longer stands for its '
                'share of the suite, so teach this script what does' % path)

    rest = []
    for d in sorted(blocks):
        prefix = '' if d == '.' else d + '/'
        for a in suite:
            # The split directory's runtest and default ARE its per-test aliases.
            if d == split_dir and a in ('runtest', 'default'):
                continue
            # Implicit default is (alias_rec all): its non-recursive share is all.
            share = 'all' if a == 'default' else a
            if a in blocks[d]:
                if share not in blocks[d]:
                    die('dune lists no %s alias in %s' % (share, d))
                rest.append('@@' + prefix + share)
    executables = sorted(t[:-len('.exe')] for t in targets.split() if t.endswith('.exe'))
    if not executables:
        die('dune show targets lists no executables in %s:\n%s' % (split_dir, targets))
    rest += ['%s/%s.exe' % (split_dir, e) for e in executables if e not in tests]
    units = {'@rest': rest}
    units.update({t: ['@@%s/runtest-%s' % (split_dir, t)] for t in tests})
    return units


def sexps(path):
    # A dune file as nested lists of strings: atoms and quoted strings alike
    # (dune reads `"train"` as `train`), `;` comments dropped.
    code, i, stack = open(path).read(), 0, [[]]
    atom = re.compile(r'[^\s()";]+')
    while i < len(code):
        c = code[i]
        if c.isspace():
            i += 1
        elif c == ';':
            j = code.find('\n', i)
            i = len(code) if j < 0 else j
        elif code.startswith('#|', i) or code.startswith('#;', i):
            die('%s uses a %s comment, which this reader does not skip; teach it' % (path, code[i:i + 2]))
        elif c == '(':
            stack.append([])
            i += 1
        elif c == ')':
            if len(stack) == 1:
                die('%s: unbalanced )' % path)
            done = stack.pop()
            stack[-1].append(done)
            i += 1
        elif c == '"':
            j, value = i + 1, []
            while j < len(code) and code[j] != '"':
                if code[j] == '\\':
                    j += 1
                value.append(code[j:j + 1])
                j += 1
            if j >= len(code):
                die('%s: unterminated string' % path)
            stack[-1].append(''.join(value))
            i = j + 1
        else:
            m = atom.match(code, i)
            stack[-1].append(m[0])
            i = m.end()
    if len(stack) != 1:
        die('%s: unbalanced (' % path)
    return stack[0]


def train_stanzas(stanzas, d, path, seen):
    # Record, for directory D, the train-<name> aliases its stanzas define and
    # its train aggregate's deps; a `subdir` stanza's stanzas belong to D/NAME.
    defined, aggregates = seen.setdefault(d, (set(), []))
    for stanza in stanzas:
        if not (isinstance(stanza, list) and stanza and isinstance(stanza[0], str)):
            die('%s: a form that is not a stanza' % path)
        kind_ = stanza[0]
        fields = [f for f in stanza[1:] if isinstance(f, list) and f and isinstance(f[0], str)]
        if kind_ == 'subdir':
            if len(stanza) < 2 or not isinstance(stanza[1], str):
                die('%s: a subdir stanza without a directory name' % path)
            sub = stanza[1] if d == '.' else d + '/' + stanza[1]
            train_stanzas(stanza[2:], sub.removeprefix('./'), path, seen)
            continue
        if kind_ in ('include', 'dynamic_include'):
            die('%s has an %s stanza, whose aliases this reader cannot see; teach it' % (path, kind_))
        if kind_ == 'alias':
            names = [f[1:] for f in fields if f[0] == 'name']
            name = names[0][0] if len(names) == 1 and len(names[0]) == 1 else None
            if name == 'train':
                extra = sorted({f[0] for f in fields} - {'name', 'deps', 'package'})
                if extra:
                    die('%s: the train aggregate has %s, which may change what @train '
                        'builds; teach this script' % (path, ', '.join(extra)))
                aggregates.append([x for f in fields if f[0] == 'deps' for x in f[1:]])
            elif name is not None and name.startswith('train-'):
                defined.add(name)
            continue
        # A definition is a stanza's OWN alias/aliases field; the same form
        # inside its deps is a dependency.
        for f in fields:
            if f[0] in ('alias', 'aliases'):
                for a in f[1:]:
                    if a == 'train':
                        die('%s attaches a %s stanza to the train alias itself; give it a '
                            'train-<name> alias in the aggregate' % (path, kind_))
                    if isinstance(a, str) and a.startswith('train-'):
                        defined.add(a)


def train_units():
    seen = {}
    for d in text.split():
        path = dune_file(d)
        train_stanzas(sexps(path), d, path, seen)
    units = {}
    for d in sorted(seen):
        defined, aggregates = seen[d]
        if not aggregates:
            continue
        if len(aggregates) > 1:
            die('%s defines the train alias %d times' % (d, len(aggregates)))
        if not aggregates[0]:
            die('%s: the train aggregate has no members' % d)
        prefix = '' if d == '.' else d + '/'
        for dep in aggregates[0]:
            if not (isinstance(dep, list) and len(dep) == 2 and dep[0] == 'alias'
                    and isinstance(dep[1], str) and dep[1].startswith('train-')):
                die('%s: the train aggregate depends on %r, not an (alias train-<name>); '
                    'teach this script' % (d, dep))
            if dep[1] not in defined:
                die('%s: the train aggregate names %s, which no stanza there defines' % (d, dep[1]))
            unit = prefix + dep[1]
            if unit in units:
                die('%s: the train aggregate names %s twice' % (d, dep[1]))
            units[unit] = ['@@' + unit]
    if not units:
        die('no tracked dune file defines a train aggregate')
    return units


def parse(block):
    out = {}
    for line in block.splitlines():
        if line.strip():
            name, value = line.split()
            out[name] = float(value)
    return out


def own_fields(stanza, names):
    return [f for f in stanza[1:] if isinstance(f, list) and f and f[0] in names]


def strings(x):
    if isinstance(x, str):
        yield x
    else:
        for y in x:
            yield from strings(y)


def own_aliases(stanza):
    # The runtest-<name> units a stanza of the split directory defines: its
    # own alias/aliases field, an alias stanza's name, a test's implicit alias.
    out = {a[len('runtest-'):] for f in own_fields(stanza, ('alias', 'aliases')) for a in f[1:]
           if isinstance(a, str) and a.startswith('runtest-')}
    if stanza[0] == 'alias':
        out |= {a[len('runtest-'):] for f in own_fields(stanza, ('name',)) for a in f[1:]
                if isinstance(a, str) and a.startswith('runtest-')}
    if stanza[0] in ('test', 'tests'):
        out |= {a for f in own_fields(stanza, ('name', 'names')) for a in f[1:] if isinstance(a, str)}
    if stanza[0] == 'library' and own_fields(stanza, ('inline_tests',)):
        out |= {a for f in own_fields(stanza, ('name',)) for a in f[1:] if isinstance(a, str)}
    return out


def split_stanzas():
    path = dune_file(split_dir)
    if not os.path.exists(path):
        return []
    return [s for s in sexps(path) if isinstance(s, list) and s and isinstance(s[0], str)]


def fold(weights, units, label):
    # `weigh` keys a file target by its stem; a rule whose output is named
    # after no unit (`backend-0-0.log.actual`, which runtest-micrograd_demo_logging
    # diffs) is credited to the one unit whose stanza in the split directory's
    # dune file names that target. A key that names no unit and no single
    # owner is reported loudly and kept, so the mismatch is seen, not dealt.
    stanzas = split_stanzas()
    targets = {os.path.basename(a) for s in stanzas for f in own_fields(s, ('target', 'targets'))
               for a in strings(f[1:])}
    owners = {}
    for s in stanzas:
        own = own_aliases(s)
        for a in strings(s[1:]) if own else ():
            b = os.path.basename(a)
            if b in targets and b.split('.', 1)[0] not in units:
                owners.setdefault(b.split('.', 1)[0], set()).update(own)
    out = {}
    for name, value in weights.items():
        if name in units:
            out[name] = out.get(name, 0.0) + value
        elif len(owners.get(name, ())) == 1:
            unit, = owners[name]
            print('ci-shard.sh: %s: %s is a target of %s; its weight goes there' % (label, name, unit),
                  file=sys.stderr)
            out[unit] = out.get(unit, 0.0) + value
        else:
            print('ci-shard.sh: %s: WEIGHT NAMES NO UNIT: %s %g -- a renamed or removed test, or a rule '
                  'output this script cannot trace to its alias; fix the key' % (label, name, value),
                  file=sys.stderr)
            out[name] = value
    return out


if mode == 'resolve':
    # merge-weights' table, folded over the units the split directory's dune
    # file defines (read from the file: merge-weights runs where dune need not).
    units = set().union(*(own_aliases(s) for s in split_stanzas())) | {'@rest'}
    if len(units) == 1:
        print('ci-shard.sh: merge-weights: no %s to check the keys against' % dune_file(split_dir),
              file=sys.stderr)
        units = set(parse(text))
    folded = fold(parse(text), units, 'merge-weights')
    for name, value in sorted(folded.items(), key=lambda x: (-x[1], x[0])):
        if value >= float(min_weight):
            print('%s %.0f' % (name, value))
    sys.exit(0)

units = train_units() if kind == 'train' else main_units()
if kind == 'train':
    weights = parse(train_table)
    for name in sorted(set(weights) - set(units)):
        print('ci-shard.sh: warning: weight for %s, which is no unit any more; '
              'refresh the weights' % name, file=sys.stderr)
else:
    weights = fold(parse(table), set(units), 'warning')
walls = {} if kind == 'train' else parse(wall_table)

def weight(u):
    return weights.get(u, default_weight)

loads = [0.0] * n
members = [[] for _ in range(n)]
for u in sorted(units, key=lambda u: (-weight(u), u)):
    i = loads.index(min(loads))
    loads[i] += weight(u)
    members[i].append(u)
assert sorted(u for m in members for u in m) == sorted(units), 'units lost or duplicated'

if mode == 'targets':
    for u in members[k - 1]:
        for target in units[u]:
            print(target)
else:
    total = sum(loads)
    for i, m in enumerate(members):
        # The critical-path check: the unit whose own wall-clock is longest
        # (WALL_WEIGHTS), which no CPU load shows. The train suite's weights
        # are wall-clock already.
        clock = walls if walls else {u: weight(u) for u in m}
        timed = [u for u in m if u in clock]
        longest = max(timed, key=lambda u: (clock[u], u)) if timed else None
        print('shard %d/%d: %d units, load %.0f (%.0f%%), longest by wall-clock %s'
              % (i + 1, n, len(m), loads[i], 100 * loads[i] / total,
                 '%s %gs' % (longest, clock[longest]) if longest else 'unknown'))
        for u in m:
            print('  %-40s %g' % (u, weight(u)))
