"""Shared canonical S-expression (csexp) reader for Dune >= 3.24 traces.

Used by tools/action-durations.py and tools/ci-shard-weigh.py.

Security boundary (gh-ocannl-1287): a Dune trace records dune's environment,
argv, process arguments and captured stdout/stderr, any of which can hold a
credential. This module decodes only explicitly requested atoms/lists and
decimal-digit time/rusage counters; every other event kind and field is skipped
by its csexp length prefix without decoding, and parse errors carry only a byte
offset, never trace bytes. Assumes producer-framed csexp (tampered length
prefixes are defended by producer-side scrubbing, gh-ocannl-1280).
"""

OPEN, CLOSE, COLON = 40, 41, 58
CPU_KEYS = (b'user_cpu_time', b'system_cpu_time')


class Short(Exception):
    """The trace ends inside an event; carries the byte offset, never trace bytes."""


class Bad(Exception):
    """Not canonical S-expressions; carries a byte offset, never trace bytes."""


class Reader:
    """Zero-copy cursor helpers over a csexp bytes buffer."""

    def __init__(self, data):
        self.data = data
        self.n = len(data)

    def atom(self, i):
        """Read `N:bytes` at I -> (start, end); end is also the next offset."""
        data, n = self.data, self.n
        j = i
        while j < n and 48 <= data[j] <= 57:
            j += 1
        if j >= n:
            raise Short(i)
        if j == i or data[j] != COLON:
            raise Bad(i)
        start = j + 1
        end = start + int(data[i:j])
        if end > n:
            raise Short(i)
        return start, end

    def skip(self, i):
        """Step over one element (atom or list) without decoding any of it."""
        data, n = self.data, self.n
        depth = 0
        while True:
            if i >= n:
                raise Short(i)
            if data[i] == OPEN:
                depth += 1
                i += 1
            elif data[i] == CLOSE:
                if depth == 0:
                    raise Bad(i)
                depth -= 1
                i += 1
            else:
                i = self.atom(i)[1]
            if depth == 0:
                return i

    def skip_to_close(self, i):
        """Skip elements until the enclosing `)` and return the offset after it."""
        data, n = self.data, self.n
        while True:
            if i >= n:
                raise Short(i)
            if data[i] == CLOSE:
                return i + 1
            i = self.skip(i)

    def head_atom(self, i):
        """Read an atom at I as bytes, or None at `(` or `)`; return (atom, next_i)."""
        data, n = self.data, self.n
        if i >= n:
            raise Short(i)
        if data[i] == OPEN or data[i] == CLOSE:
            return None, i
        s, e = self.atom(i)
        return data[s:e], e

    def value(self, i):
        """Decode one element: an atom as UTF-8 str, a list as a Python list."""
        data, n = self.data, self.n
        if i >= n:
            raise Short(i)
        if data[i] != OPEN:
            s, e = self.atom(i)
            return data[s:e].decode('utf8', 'replace'), e
        out, i = [], i + 1
        while True:
            if i >= n:
                raise Short(i)
            if data[i] == CLOSE:
                return out, i + 1
            v, i = self.value(i)
            out.append(v)

    def time_slot(self, i):
        """Decode `ts` or `(ts duration)` in ns when every atom is decimal digits."""
        data, n = self.data, self.n
        if i >= n:
            raise Short(i)
        if data[i] != OPEN:
            s, e = self.atom(i)
            spans, j = [(s, e)], e
        else:
            spans, j = [], i + 1
            while True:
                if j >= n:
                    raise Short(j)
                if data[j] == CLOSE:
                    j += 1
                    break
                if data[j] == OPEN:
                    return None, self.skip(i)
                s, e = self.atom(j)
                spans.append((s, e))
                j = e
        if spans and all(data[s:e].isdigit() for s, e in spans):
            return [int(data[s:e]) for s, e in spans], j
        return None, j

    def duration_ns(self, i):
        """Decode strict `(start duration)` in ns, refusing any other shape at I."""
        data, n = self.data, self.n
        if i >= n or data[i] != OPEN:
            raise Bad(i)
        spans, j = [], i + 1
        while j < n and data[j] not in (OPEN, CLOSE):
            s, e = self.atom(j)
            spans.append((s, e))
            j = e
        if (
            j >= n
            or data[j] != CLOSE
            or len(spans) != 2
            or not all(data[s:e].isdigit() for s, e in spans)
        ):
            raise Bad(i)
        s, e = spans[1]
        return int(data[s:e]), j + 1

    def cpu_ns(self, i):
        """Sum `user_cpu_time` and `system_cpu_time` (ns) from an rusage alist."""
        data, n = self.data, self.n
        if i >= n or data[i] != OPEN:
            raise Bad(i)
        total, j = 0, i + 1
        while True:
            if j >= n:
                raise Short(j)
            if data[j] == CLOSE:
                return total, j + 1
            if data[j] != OPEN:
                raise Bad(j)
            key, k = self.head_atom(j + 1)
            if key in CPU_KEYS:
                if k >= n or data[k] in (OPEN, CLOSE):
                    raise Bad(k)
                s, e = self.atom(k)
                if not data[s:e].isdigit():
                    raise Bad(k)
                total += int(data[s:e])
                k = e
            j = self.skip_to_close(k)
