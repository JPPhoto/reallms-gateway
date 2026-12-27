r"""Model-group mapping.

Config declares ``presented-name = pattern`` pairs. The default is a
GLOB: regex metacharacters are escaped except ``*``, which becomes
``.*``, anchored to the full string (exact end via ``\Z``), matched
case-insensitively. A ``regex:`` prefix switches to the raw
operator-controlled pattern (no re-anchoring; matched with ``search``).
First match wins in declaration order; unmapped destination model IDs
pass through under their own ID.

Pinned example: glob ``qwen4*`` matches ``Qwen4-35B-A3B`` but NOT
``qwe``: ``4*`` is a literal 4 then anything, not the naive-regex
misreading "zero-or-more 4s".
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from functools import lru_cache


@lru_cache(maxsize=1024)
def _compile(pattern: str) -> re.Pattern:
    if pattern.startswith("regex:"):
        return re.compile(pattern[6:], re.IGNORECASE)
    # `\Z`, not `$`: `$` would also match just before a trailing newline.
    return re.compile(re.escape(pattern).replace(r"\*", ".*") + r"\Z", re.IGNORECASE)


def map_model(model_id: str, groups: Mapping[str, str]) -> str:
    """Presented name for ``model_id``: first matching group wins,
    else the ID passes through unchanged."""
    for name, pattern in groups.items():
        compiled = _compile(pattern)
        if (
            compiled.search(model_id)
            if pattern.startswith("regex:")
            else compiled.match(model_id)
        ):
            return name
    return model_id


def append_presented(
    order: list[str], model_ids: Iterable[str], groups: Mapping[str, str]
) -> None:
    """Append each ``model_ids`` entry's presented name to ``order``,
    skipping names already present: first-appearance order (stable).
    Shared by the CLI disclosure inputs and the gateway presented view
    so enumeration order stays a single source."""
    present = set(order)
    for model_id in model_ids:
        name = map_model(model_id, groups)
        if name not in present:
            present.add(name)
            order.append(name)
