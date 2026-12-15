"""Render incomplete read_file JSON for a trace using the context visible on the page."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass

WITHHELD = "[withheld: incomplete JSON context]"
_WHITESPACE = " \t\n\r"
_SPACE = re.compile(r"[ \t\r\n]*")
# Keep numeric lexemes verbatim, including large integers and scientific notation.
_SCALAR = json.JSONDecoder(parse_int=lambda _: None, parse_float=lambda _: None)
_OPEN = {"}": "{", "]": "["}


@dataclass(slots=True)
class _Token:
    start: int
    end: int
    raw: str
    string: str | None = None


@dataclass(slots=True)
class _Container:
    kind: str
    complete: bool = False
    name: str | None = None
    block_type: str | None = None


def _tokens(body: str) -> tuple[list[_Token], int]:
    """Read JSON scalars with the standard decoder, stopping at an incomplete token."""
    tokens = []
    pos = 0
    while (pos := _SPACE.match(body, pos).end()) < len(body):
        if body[pos] in "{}[],:":
            tokens.append(_Token(pos, pos + 1, body[pos]))
            pos += 1
            continue
        try:
            value, end = _SCALAR.raw_decode(body, pos)
        except ValueError:
            break
        tokens.append(_Token(pos, end, body[pos:end], value if isinstance(value, str) else None))
        pos = end
    return tokens, pos


def render_json_page(
    body: str, *, first: bool, last: bool, clipped: bool,
    field_mask: Callable[[str, str | None, str | None, bool], str | None],
    clean_string: Callable[[str], str],
) -> str | None:
    """Keep JSON syntax and known values. Return None for ordinary non-JSON text.

    A string value needs a known path from the document root. Index containers
    first because a header's name or an image's type may follow its value.
    """
    # Deep Agents also splits on Unicode line separators, which can occur
    # inside JSON strings. A page may start with the tail of a quoted value.
    prefix = ""
    if not first:
        row = body.partition("\n")[0]
        try:
            _, stop = _SCALAR.raw_decode('"' + row)
        except json.JSONDecodeError as error:
            if not last and row == body.rstrip("\n") and (clipped or error.msg.startswith("Unterminated string")):
                return WITHHELD if row.strip() else body
        else:
            rest = body[stop - 1:]
            if not rest.strip(_WHITESPACE) or rest.lstrip(_WHITESPACE)[0] in ",]}:":
                prefix, body = json.dumps(WITHHELD), rest
    tokens, end = _tokens(body)
    tail = ""
    if end < len(body):
        if first and not tokens and body[end] not in '"-0123456789tfnNI':
            return None  # The first source line establishes this is ordinary text.
        if not clipped and (last or body[end] != '"'):
            return None
        # The reader stopped inside a token. Its unfinished text is not evidence.
        tail = WITHHELD
    if clipped and tokens and tokens[-1].raw[0] in "-0123456789" and tokens[-1].end == end:
        # A clipped number could still be missing digits or an exponent.
        end = tokens.pop().start
        tail = WITHHELD

    opened: dict[int, _Container] = {}
    missing: list[_Container] = []
    stack: list[_Container] = []
    for i, token in enumerate(tokens):
        if token.raw in ("{", "["):
            opened[i] = _Container(token.raw)
            stack.append(opened[i])
        elif token.raw in _OPEN:
            if not stack:
                missing.append(_Container(_OPEN[token.raw]))
            else:
                scope = stack.pop()
                if scope.kind != _OPEN[token.raw]:
                    return None
                scope.complete = True
        elif token.raw == ":" and stack and 0 < i < len(tokens) - 1:
            if tokens[i - 1].string == "name":
                stack[-1].name = tokens[i + 1].string
            elif tokens[i - 1].string == "type":
                stack[-1].block_type = tokens[i + 1].string

    # On a last page the outermost missing opener is the document root. A
    # container nested inside it whose own parent key is off-page stays unknown.
    root_mask = None if first or (last and missing and not stack) else WITHHELD
    frames = [(scope, WITHHELD if depth else root_mask) for depth, scope in enumerate(reversed(missing))]
    output = [prefix]
    cursor = 0
    for i, token in enumerate(tokens):
        scope, mask = frames[-1] if frames else (None, root_mask)
        is_key = i + 1 < len(tokens) and tokens[i + 1].raw == ":"
        if scope and scope.kind == "{" and not is_key and mask is None:
            key = tokens[i - 2].string if i >= 2 and tokens[i - 1].raw == ":" else None
            mask = WITHHELD if key is None else field_mask(key, scope.name, scope.block_type, scope.complete)
        rendered = token.raw
        if i in opened:
            frames.append((opened[i], mask))
        elif token.raw in _OPEN:
            frames.pop()
        elif token.string is not None:
            text = clean_string(token.string) if is_key or mask is None else mask
            if text != token.string:
                rendered = json.dumps(text, ensure_ascii=False)
        output.extend((body[cursor:token.start], rendered))
        cursor = token.end
    output.append(body[cursor:end] + tail)
    return "".join(output)
