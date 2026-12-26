import collections
import sys

min_weight = float(sys.argv[1])
texts = open(3, encoding='utf-8', errors='surrogateescape').read().split('\n--run--\n')[:-1]


def die(message):
    print('ci-shard.sh: merge-weights: ' + message, file=sys.stderr)
    sys.exit(2)


def merge_run(r, text):
    # One run's shards -> {unit: seconds}.
    where = 'run %d: ' % r if len(texts) > 1 else ''
    rows = [line.split()[1:] for line in text.splitlines()]
    ns = {int(shard.split('/')[1]) for shard, _, _ in rows}
    if len(ns) != 1:
        die('%sthe lines mix shard counts %s' % (where, sorted(ns)))
    n = ns.pop()
    shards = collections.defaultdict(dict)
    for shard, unit, seconds in rows:
        k = int(shard.split('/')[0])
        if unit in shards[k]:
            die('%sshard %s names %s twice: one run, one attempt, at a time' % (where, shard, unit))
        shards[k][unit] = float(seconds)
    missing = [k for k in range(1, n + 1) if k not in shards]
    if missing or len(shards) != n:
        die('%sno lines for shard(s) %s of %d: a job that failed before weighing, or another run'
            % (where, ', '.join('%d/%d' % (k, n) for k in missing) or '?', n))
    rest = sorted((shards[k].get('@rest', 0.0), k) for k in shards)
    holder = rest[-1][1]
    others = [s for s, k in rest[:-1]]
    overhead = sum(others) / len(others) if others else 0.0
    samples = collections.defaultdict(list)
    for table in shards.values():
        for unit, seconds in table.items():
            if unit != '@rest':
                samples[unit].append(seconds)
    weights, shared = {}, set()
    for unit, copies in sorted(samples.items()):
        peak = max(copies)
        other_total = sum(copies) - peak
        if len(copies) == 1:
            weights[unit] = peak
        elif peak > 2 * other_total:
            other_mean = other_total / (len(shards) - 1)
            weights[unit] = peak - other_mean
        else:
            shared.add(unit)
            print('ci-shard.sh: merge-weights: %s%s ran in %d shards, a shared dependency: fixed overhead '
                  'of up to %.0fs in each, left out of the table'
                  % (where, unit, len(copies), peak), file=sys.stderr)
    weights['@rest'] = max(0.0, shards[holder].get('@rest', 0.0) - overhead)
    print('ci-shard.sh: merge-weights: %s%d shards; @rest overhead per shard %.0fs' % (where, n, overhead),
          file=sys.stderr)
    return weights, shared


merged = [merge_run(r, text) for r, text in enumerate(texts, 1)]
runs = [w for w, _ in merged]
shared = set().union(*(s for _, s in merged))
weights = {}
for u in set().union(*runs) - shared:
    measured = [w[u] for w in runs if u in w]
    weights[u] = sum(measured) / len(measured)
kept = sorted(((w, u) for u, w in weights.items() if w >= min_weight), key=lambda x: (-x[0], x[1]))
small = [w for u, w in weights.items() if w < min_weight]
for w, u in kept:
    print('%s %.0f' % (u, w))
print('ci-shard.sh: merge-weights: %d run(s); %d units under %gs, mean %.1fs'
      % (len(runs), len(small), min_weight, sum(small) / len(small) if small else 0.0), file=sys.stderr)
