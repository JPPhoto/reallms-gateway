"""Minimal stdlib-only JSONC parsing.

Strips ``//`` line comments and ``/* */`` block comments (string-aware:
markers inside string literals are preserved) by replacing them with
whitespace that keeps line boundaries, removes a trailing comma only
after a completed value, then defers to :func:`json.loads`. Malformed
input (including constructs the parser must NOT silently repair, like
an object holding only a comma or a comment fusing two numbers) raises
:class:`JsoncError` or :class:`json.JSONDecodeError` naming the line.
No new runtime dependency: the runtime stays FastAPI/Uvicorn/HTTPX
only.
"""

from __future__ import annotations

import json


class JsoncError(ValueError):
    """Malformed JSONC input (unterminated comment or string literal)."""


def _line(text: str, position: int) -> int:
    return text.count("\n", 0, position) + 1


def loads(text: str):  # noqa: PLR0912, PLR0915 -- the branches ARE the JSONC grammar cases
    """Parse JSONC ``text``; raises :class:`JsoncError` or
    :class:`json.JSONDecodeError` on malformed input."""
    out = []
    quoted = False
    open_line = 0
    trailing = None  # index in out of a maybe-trailing ","
    trailing_ok = False  # that comma followed a completed value
    prev_value = False  # the last non-space token was a completed value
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
                prev_value = True  # a closed string is a completed value
            i += 1
            continue
        if char == '"':
            quoted, open_line, trailing = True, _line(text, i), None
            out.append(char)
            i += 1
        elif text.startswith("//", i):
            # Line comment -> one space per character; the terminating
            # newline is appended by the main loop, so the line
            # boundary (and the token separation) survive.
            while i < len(text) and text[i] != "\n":
                out.append(" ")
                i += 1
        elif text.startswith("/*", i):
            end = text.find("*/", i + 2)
            if end < 0:
                raise JsoncError(
                    f"unterminated block comment starting at line {_line(text, i)}"
                )
            # Block comment -> whitespace preserving newlines: line
            # boundaries stay truthful and a comment between two
            # values can NOT fuse them into one token.
            for j in range(i, end + 2):
                out.append("\n" if text[j] == "\n" else " ")
            i = end + 2
        elif char == ",":
            trailing = len(out)
            # A comma is a removable trailing comma ONLY after a
            # completed value; a comma right after "{", "[", ":" or
            # another comma is malformed and stays for json.loads.
            trailing_ok = prev_value
            out.append(char)
            prev_value = False
            i += 1
        elif char in "]}":
            if trailing is not None and trailing_ok:
                del out[trailing]
            trailing = None
            out.append(char)
            prev_value = True  # a closed container is a completed value
            i += 1
        else:
            if char not in " \t\r\n":
                trailing = None
                prev_value = char not in "{[:"
            out.append(char)
            i += 1
    if quoted:
        raise JsoncError(f"unterminated string literal opened at line {open_line}")
    return json.loads("".join(out))
