"""Shared Dune s-expression reader (src/dune_sexp/lexer.mll dialect).

Used by tools/ci-shard-shard.py and tools/replay-rules.py (TL-4, gh-ocannl-2940).

Dialect (closed, matching Dune's own lexer rather than OCaml's sexplib):
- Only `;` starts a comment (end-of-line, up to `\\n` or EOF).
- `#|` is an ordinary atom; `#;` is the atom `#` followed by a `;` end-of-line
  comment (neither is a block or sexp comment in Dune).
- Quoted strings decode Dune's escape set: `\\n`, `\\t`, `\\r`, `\\b`, `\\\\`,
  `\\"`, `\\'`, `\\%`, 3-digit decimal `\\ddd` (000..255), 2-digit hex `\\xHH`,
  and line continuations `\\<CR>?<LF>[ \\t]*`.
- Multiline block strings (`"\\|` / `"\\>`), unknown escape sequences,
  out-of-range decimal escapes, malformed hex escapes, unterminated strings,
  and unbalanced parentheses raise ParseError (fail closed).
"""

import re

_ATOM_RE = re.compile(r'[^\s()";]+')
_SIMPLE_ESCAPES = {
    'n': '\n',
    't': '\t',
    'r': '\r',
    'b': '\b',
    '\\': '\\',
    '"': '"',
    "'": "'",
    '%': '%',
}


class ParseError(ValueError):
    """Malformed or unsupported Dune s-expression text."""


def _read_quoted(text, start, label):
    """Decode one Dune quoted string starting at text[start] == '\"'."""
    n = len(text)
    if start + 2 < n and text[start + 1] == '\\' and text[start + 2] in '|>':
        raise ParseError('%s: multiline block string (%s) is not supported'
                         % (label, text[start:start + 3]))
    # Accumulate bytes so Dune's numeric escapes (\ddd, \xHH) contribute raw
    # bytes (matching Dune's lexer) rather than Latin-1 code points, then decode
    # the completed string with UTF-8 + surrogateescape so valid UTF-8 sequences
    # decode cleanly and arbitrary raw bytes round-trip through replay-rules.
    buf = bytearray()
    i = start + 1
    while i < n:
        c = text[i]
        if c == '"':
            return buf.decode('utf-8', 'surrogateescape'), i + 1
        if c != '\\':
            buf.extend(c.encode('utf-8', 'surrogateescape'))
            i += 1
            continue
        if i + 1 >= n:
            raise ParseError('%s: unterminated string' % label)
        esc = text[i + 1]
        if esc in _SIMPLE_ESCAPES:
            buf.extend(_SIMPLE_ESCAPES[esc].encode('utf-8'))
            i += 2
        elif esc == '\n' or (esc == '\r' and i + 2 < n and text[i + 2] == '\n'):
            i += 3 if esc == '\r' else 2
            while i < n and text[i] in ' \t':
                i += 1
        elif '0' <= esc <= '9':
            digits = text[i + 1:i + 4]
            if len(digits) != 3 or not all('0' <= d <= '9' for d in digits):
                raise ParseError('%s: invalid decimal escape sequence' % label)
            code = int(digits)
            if code > 255:
                raise ParseError('%s: decimal escape sequence out of range: \\%s' % (label, digits))
            buf.append(code)
            i += 4
        elif esc == 'x':
            hex_digits = text[i + 2:i + 4]
            if len(hex_digits) != 2 or not all(d in '0123456789abcdefABCDEF' for d in hex_digits):
                raise ParseError('%s: invalid hex escape sequence' % label)
            buf.append(int(hex_digits, 16))
            i += 4
        else:
            raise ParseError('%s: unknown escape sequence \\%s' % (label, esc))
    raise ParseError('%s: unterminated string' % label)


def parse(text, label='<dune>'):
    """Parse Dune s-expression text into nested lists of strings."""
    n = len(text)
    i = 0
    stack = [[]]
    while i < n:
        c = text[i]
        if c.isspace():
            i += 1
        elif c == ';':
            j = text.find('\n', i)
            i = n if j < 0 else j + 1
        elif c == '(':
            stack.append([])
            i += 1
        elif c == ')':
            if len(stack) == 1:
                raise ParseError('%s: unbalanced )' % label)
            done = stack.pop()
            stack[-1].append(done)
            i += 1
        elif c == '"':
            value, i = _read_quoted(text, i, label)
            stack[-1].append(value)
        else:
            m = _ATOM_RE.match(text, i)
            stack[-1].append(m.group(0))
            i = m.end()
    if len(stack) != 1:
        raise ParseError('%s: unbalanced (' % label)
    return stack[0]
