"""Minimal stdlib-only JSONC parsing.

Strips ``//`` line comments and ``/* */`` block comments (string-aware:
markers inside string literals are preserved), removes trailing commas,
then defers to :func:`json.loads`. Malformed input raises
:class:`JsoncError` (a :class:`ValueError`) naming the line. No new
runtime dependency: the runtime stays FastAPI/Uvicorn/HTTPX only.
"""

from __future__ import annotations

import json


class JsoncError(ValueError):
    """Malformed JSONC input (unterminated comment or string literal)."""


def _line(text: str, position: int) -> int:
    return text.count("\n", 0, position) + 1


def loads(text: str):  # noqa: PLR0912 -- the branches ARE the JSONC grammar cases
    """Parse JSONC ``text``; raises :class:`JsoncError` or
    :class:`json.JSONDecodeError` on malformed input."""
    out = []
    quoted = False
    open_line = 0
    trailing = None  # index in out of a maybe-trailing ","
    i = 0
    while i < len(text):
        char = text[i]
        if quoted:
            out.append(char)
            if char == "\\" and i + 1 < len(text):
                i += 1
                out.append(text[i])
            elif char == '"':
                quoted = False
            i += 1
            continue
        if char == '"':
            quoted, open_line, trailing = True, _line(text, i), None
            out.append(char)
            i += 1
        elif text.startswith("//", i):
            while i < len(text) and text[i] != "\n":
                i += 1
        elif text.startswith("/*", i):
            end = text.find("*/", i + 2)
            if end < 0:
                raise JsoncError(
                    f"unterminated block comment starting at line {_line(text, i)}"
                )
            i = end + 2
        elif char == ",":
            trailing = len(out)
            out.append(char)
            i += 1
        elif char in "]}":
            if trailing is not None:
                del out[trailing]
                trailing = None
            out.append(char)
            i += 1
        else:
            if char not in " \t\r\n":
                trailing = None
            out.append(char)
            i += 1
    if quoted:
        raise JsoncError(f"unterminated string literal opened at line {open_line}")
    return json.loads("".join(out))
